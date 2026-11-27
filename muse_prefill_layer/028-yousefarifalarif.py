# okc: problem=muse_prefill_layer
"""Muse Spark decoder layer at prefill shapes: cuBLAS for the dense projections, FA3 for the
attention, and fused CUDA kernels for everything else, with the routed experts as two grouped
NVFP4 x BF16 GEMMs on wgmma.

  qkv projection        cuBLAS (BF16 out, as SGLang)
  qk prep               one kernel: per-head RMSNorm of q and k, interleaved RoPE on sliding layers,
                        q to E4M3 (FA3's FP8 path, qk_scale_factor folded into the softmax scale),
                        k / k_scale and v / v_scale to E4M3 written to the step's cache rows
  attention             FA3 (sgl_kernel flash_attn_with_kvcache), the same call as SGLang's
  norm x gate           one kernel: per-head RMSNorm x sigmoid(gate), BF16
  o projection          cuBLAS
  attention boundary    one kernel: post-norm, residual gate, pre-FFN norm (BF16 h); the FP32 stream1
                        is not stored: the FFN boundary recomputes it (same arithmetic, same bits) from
                        the stream, the attention branch and its per-token norm factor
  router                BF16 hi + lo pair of the FP32 weight with FP32 accumulation, one cuBLAS GEMM
                        (TASK.md: "The router's FP32 weights may run as a BF16 hi + lo pair with
                        FP32 accumulation, as SGLang does above 8 tokens")
  routing               one warp per token: sigmoid, biased top 8, renormalized weights; local
                        routes counted per expert
  pooler                cuBLAS (up to 4096 tokens fused with the router into one FP32-output GEMM);
                        then the pre-expert RMSNorm, written to each local route's row of an
                        expert-sorted buffer
  experts               W13 then W2 as persistent grouped GEMMs: 256 weight rows x up to 128 tokens per
                        tile, the NVFP4 weights dequantized in registers (exactly: e2m1 * e4m3 fits
                        BF16) as wgmma's A operand, the tokens' BF16 rows as B through TMA; SwiGLU in
                        W13's epilogue; then the post-expert norm and the weighted sum per token
  unpooler              cuBLAS
  FFN boundary          one kernel: post-FFN norm, residual gate, next layer's pre-attention norm

prepare() repacks the expert weights losslessly (the same E2M1 codes and E4M3 scales, reordered
into the kernel's fragment order; TASK.md: "Repack them in prepare() ... NVFP4 weights stay
NVFP4"), and precomputes the norm gains and residual coefficients."""

import math
import os
from typing import TypedDict

import torch

from nvfp4 import dequantize


class Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    attn_residual_gate: torch.Tensor
    pre_ffn_norm: torch.Tensor
    router: torch.Tensor
    router_bias: torch.Tensor
    pooler: torch.Tensor
    pre_expert_norm: torch.Tensor
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_expert_norm: torch.Tensor
    unpooler: torch.Tensor
    post_ffn_norm: torch.Tensor
    ffn_residual_gate: torch.Tensor
    next_pre_attn_norm: torch.Tensor


HIDDEN = 8192
D_EXPERT = 4096
LOCAL_EXPERTS = 32
FUSE_T = 2048  # pooler + router as one GEMM up to this many tokens (above it the FP32 p costs as much as it saves)
UNPOOL_SLICE = 1024
NKT = D_EXPERT // 64
WCHUNK = 9216

CUDA_SRC = r"""#define GDW_WAIT() asm volatile("griddepcontrol.wait;\n" ::: "memory")
#define GDW_TRIG() asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory")
#define PF_PP 0
#define PF_STAG 1
#define PF_DBL 2
#define PDL_MAX_T 16384
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
// Prefill glue: the QK-norm / RoPE / FP8 cache store, the attention output norm x gate, and the
// two residual boundaries. All memory-bound, one pass each.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace gl {

constexpr int HID = 8192;
constexpr int QKV = 2304;  // q 16x64, k 2x64, v 2x64, gate 16x64
constexpr unsigned FULL = 0xffffffffu;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
  return v;
}

__device__ __forceinline__ uint16_t e4m3x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}

// One warp per (token, head row): rows 0-15 the query heads, 16-17 the key heads, 18-19 the value
// heads. Each lane holds the pair (2 lane, 2 lane + 1). Queries and keys: RMSNorm (eps 1e-5), then
// on sliding layers the interleaved RoPE (pair i rotates by pos * inv_freq[i]); queries to E4M3 (the
// qk scale factor is folded into the softmax scale, as FA3's FP8 path); keys / k_scale and values /
// v_scale to E4M3 at the token's cache row.
// sl1: one warp per token. The q, k, v heads are columns 0-1279 of the token's qkv row; lane l covers 8
// columns (16 bytes) of each 256-column group i, i.e. head row r = 4 i + l / 8, columns 8 (l % 8) .. + 7.
// All 5 loads go out first. A head's RMS sum is over its 8 lanes. The RoPE angles depend only on
// (token, pair), so each lane takes its 4 pairs' sincosf once for the 18 q/k heads.
__global__ void __launch_bounds__(128) qk_prep_kernel(const __nv_bfloat16* __restrict__ qkv, const long long* __restrict__ pos,
                                                      const long long* __restrict__ loc, const float* __restrict__ inv_freq,
                                                      int rope, const float* __restrict__ k_scale,
                                                      const float* __restrict__ v_scale, uint8_t* __restrict__ q8,
                                                      uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, int T,
                                                      int* __restrict__ zc, int nz) {
  GDW_WAIT();
  if (zc)
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nz; i += gridDim.x * blockDim.x) zc[i] = 0;
  const int t = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (t >= T) return;
  const int c0 = (lane & 7) * 8;
  const uint4* src = reinterpret_cast<const uint4*>(qkv + (size_t)t * QKV + lane * 8);
  uint4 raw[5];
#pragma unroll
  for (int i = 0; i < 5; ++i) raw[i] = src[i * 32];
  float cs[4], sn[4];
  if (rope) {
    const float p = (float)pos[t];
#pragma unroll
    for (int j = 0; j < 4; ++j) sincosf(p * inv_freq[c0 / 2 + j], &sn[j], &cs[j]);
  }
  const long long lt = loc[t];
  const float kinv = 1.f / *k_scale, vinv = 1.f / *v_scale;
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const int r = i * 4 + (lane >> 3);
    const uint32_t u[4] = {raw[i].x, raw[i].y, raw[i].z, raw[i].w};
    float x[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      x[2 * j] = __uint_as_float(u[j] << 16);
      x[2 * j + 1] = __uint_as_float(u[j] & 0xffff0000u);
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) ss += x[j] * x[j];
    ss += __shfl_xor_sync(FULL, ss, 1);
    ss += __shfl_xor_sync(FULL, ss, 2);
    ss += __shfl_xor_sync(FULL, ss, 4);
    if (r < 18) {
      const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int j = 0; j < 8; ++j) x[j] *= rs;
      if (rope) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float x0 = x[2 * j], x1 = x[2 * j + 1];
          x[2 * j] = x0 * cs[j] - x1 * sn[j];
          x[2 * j + 1] = x0 * sn[j] + x1 * cs[j];
        }
      }
    }
    uint8_t* dst;
    if (r < 16) {
      dst = q8 + (size_t)t * 1024 + r * 64 + c0;
    } else {
      const bool key = r < 18;
      const float inv = key ? kinv : vinv;
#pragma unroll
      for (int j = 0; j < 8; ++j) x[j] *= inv;
      dst = (key ? kc : vc) + (size_t)lt * 128 + (key ? r - 16 : r - 18) * 64 + c0;
    }
    uint2 o;
    o.x = (uint32_t)e4m3x2(x[0], x[1]) | ((uint32_t)e4m3x2(x[2], x[3]) << 16);
    o.y = (uint32_t)e4m3x2(x[4], x[5]) | ((uint32_t)e4m3x2(x[6], x[7]) << 16);
    *reinterpret_cast<uint2*>(dst) = o;
  }
}

// One warp per (token, head): out = rmsnorm(attn, 1e-5) * sigmoid(gate), BF16 [T, 1024].
// sl1: one warp per token: lane l covers 8 columns of each 256-column group i of the attention row and of
// the gate row (head 4 i + l / 8); all 8 loads go out first, the head's RMS sum over its 8 lanes.
// WPT warps per token (4 for small T: more warps in flight), each taking 4 / WPT of the 256-column groups.
template <int WPT>
__global__ void __launch_bounds__(128) norm_gate_kernel(const __nv_bfloat16* __restrict__ attn,
                                                        const __nv_bfloat16* __restrict__ qkv,
                                                        __nv_bfloat16* __restrict__ out, int T) {
  GDW_WAIT();
  constexpr int NI = 4 / WPT;
  const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  const int t = w / WPT, part = w % WPT;
  if (t >= T) return;
  const int col = part * NI * 256 + lane * 8;
  const uint4* ap = reinterpret_cast<const uint4*>(attn + (size_t)t * 1024 + col);
  const uint4* gp = reinterpret_cast<const uint4*>(qkv + (size_t)t * QKV + 1280 + col);
  uint4 ra[NI], rg[NI];
#pragma unroll
  for (int i = 0; i < NI; ++i) ra[i] = ap[i * 32];
#pragma unroll
  for (int i = 0; i < NI; ++i) rg[i] = gp[i * 32];
  uint4* op = reinterpret_cast<uint4*>(out + (size_t)t * 1024 + col);
#pragma unroll
  for (int i = 0; i < NI; ++i) {
    const uint32_t ua[4] = {ra[i].x, ra[i].y, ra[i].z, ra[i].w}, ug[4] = {rg[i].x, rg[i].y, rg[i].z, rg[i].w};
    float a[8], g[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      a[2 * j] = __uint_as_float(ua[j] << 16);
      a[2 * j + 1] = __uint_as_float(ua[j] & 0xffff0000u);
      g[2 * j] = __uint_as_float(ug[j] << 16);
      g[2 * j + 1] = __uint_as_float(ug[j] & 0xffff0000u);
    }
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) ss += a[j] * a[j];
    ss += __shfl_xor_sync(FULL, ss, 1);
    ss += __shfl_xor_sync(FULL, ss, 2);
    ss += __shfl_xor_sync(FULL, ss, 4);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    uint32_t o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const __nv_bfloat162 v = __floats2bfloat162_rn(a[2 * j] * rs / (1.f + __expf(-g[2 * j])),
                                                     a[2 * j + 1] * rs / (1.f + __expf(-g[2 * j + 1])));
      o[j] = *reinterpret_cast<const uint32_t*>(&v);
    }
    op[i * 32] = make_uint4(o[0], o[1], o[2], o[3]);
  }
}

template <int NTHR>
__device__ __forceinline__ float block_sum(float v, float* red) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  v = warp_sum(v);
  __syncthreads();  // red is reused by consecutive calls
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < NTHR / 32; ++i) t += red[i];
  return t;
}

// The two residual boundaries, one CTA per token. Attention boundary (FFN = false): stream1 =
// alpha1 s + beta1 rmsnorm(a, 1e-8), h = rmsnorm(stream1, 1e-5) * g as BF16. It writes h and the token's
// rmsnorm factor r[t], not stream1: the FFN boundary (FFN = true) recomputes stream1 from s, a and r
// with the same arithmetic (the same bits) instead of re-reading a stored FP32 copy, then stream2 =
// alpha2 stream1 + beta2 rmsnorm(f * gain2, 1e-8) and hidden = rmsnorm(stream2, 1e-5) * g.
constexpr int BT = 512, BPER = HID / BT;

__device__ __forceinline__ float residual(float al, float sv, float be, float b, float r) {
  return __fmaf_rn(al, sv, __fmul_rn(be, __fmul_rn(b, r)));
}

#ifndef PF_BCS
#define PF_BCS 1
#endif
// The token rows stream (read once): evict-first, so that L1 keeps the per-column vectors every
// token of the SM re-reads.
template <typename V>
__device__ __forceinline__ V ld_stream(const V* p) {
#if PF_BCS
  return __ldcs(p);
#else
  return *p;
#endif
}

__device__ __forceinline__ void load_bf16x4(const __nv_bfloat16* p, float (&v)[4]) {
  const uint2 raw = ld_stream(reinterpret_cast<const uint2*>(p));
  const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
  const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
  v[0] = __low2float(lo); v[1] = __high2float(lo); v[2] = __low2float(hi); v[3] = __high2float(hi);
}

template <bool FFN>
__global__ void __launch_bounds__(BT) boundary_kernel(const float* __restrict__ s, const __nv_bfloat16* __restrict__ a,
                                                      float* __restrict__ r1, const float* __restrict__ alpha1,
                                                      const float* __restrict__ beta1, const __nv_bfloat16* __restrict__ f,
                                                      const float* __restrict__ gain2, const float* __restrict__ alpha2,
                                                      const float* __restrict__ beta2, const float* __restrict__ next_gain,
                                                      float* __restrict__ s_out, __nv_bfloat16* __restrict__ h) {
  __shared__ float red[BT / 32];
  const int t = blockIdx.x, tid = threadIdx.x;
  const size_t row = (size_t)t * HID;
  float b[BPER], x[BPER];
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < BPER / 4; ++i) {  // the branch: a, or f * gain2
    const int c = (i * BT + tid) * 4;
    float v[4];
    load_bf16x4((FFN ? f : a) + row + c, v);
    if (FFN) {
      const float4 g = *reinterpret_cast<const float4*>(gain2 + c);
      v[0] *= g.x; v[1] *= g.y; v[2] *= g.z; v[3] *= g.w;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) { b[i * 4 + j] = v[j]; ss += v[j] * v[j]; }
  }
  const float rb = rsqrtf(block_sum<BT>(ss, red) * (1.f / HID) + 1e-8f);
  if (!FFN && tid == 0) r1[t] = rb;
  const float ra = FFN ? r1[t] : rb;
  float s2 = 0.f;
#pragma unroll
  for (int i = 0; i < BPER / 4; ++i) {
    const int c = (i * BT + tid) * 4;
    const float4 sv = ld_stream(reinterpret_cast<const float4*>(s + row + c));
    const float4 al = *reinterpret_cast<const float4*>(alpha1 + c);
    const float4 be = *reinterpret_cast<const float4*>(beta1 + c);
    const float sa[4] = {sv.x, sv.y, sv.z, sv.w}, aa[4] = {al.x, al.y, al.z, al.w}, bb[4] = {be.x, be.y, be.z, be.w};
    float av[4];
    if (FFN) load_bf16x4(a + row + c, av);
    float a2[4] = {0.f, 0.f, 0.f, 0.f}, b2[4] = {0.f, 0.f, 0.f, 0.f};
    if (FFN) {
      const float4 al2 = *reinterpret_cast<const float4*>(alpha2 + c);
      const float4 be2 = *reinterpret_cast<const float4*>(beta2 + c);
      a2[0] = al2.x; a2[1] = al2.y; a2[2] = al2.z; a2[3] = al2.w;
      b2[0] = be2.x; b2[1] = be2.y; b2[2] = be2.z; b2[3] = be2.w;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float v = residual(aa[j], sa[j], bb[j], FFN ? av[j] : b[i * 4 + j], ra);  // stream1
      if (FFN) v = residual(a2[j], v, b2[j], b[i * 4 + j], rb);                 // stream2
      x[i * 4 + j] = v;
      s2 += v * v;
    }
    if (FFN) __stcs(reinterpret_cast<float4*>(s_out + row + c), make_float4(x[i * 4], x[i * 4 + 1], x[i * 4 + 2], x[i * 4 + 3]));
  }
  const float r2 = rsqrtf(block_sum<BT>(s2, red) * (1.f / HID) + 1e-5f);
#pragma unroll
  for (int i = 0; i < BPER / 4; ++i) {
    const int c = (i * BT + tid) * 4;
    const float4 g = *reinterpret_cast<const float4*>(next_gain + c);
    const __nv_bfloat162 lo = __floats2bfloat162_rn(x[i * 4] * r2 * g.x, x[i * 4 + 1] * r2 * g.y);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(x[i * 4 + 2] * r2 * g.z, x[i * 4 + 3] * r2 * g.w);
    uint2 raw;
    raw.x = *reinterpret_cast<const uint32_t*>(&lo);
    raw.y = *reinterpret_cast<const uint32_t*>(&hi);
    if (FFN)  // the layer's output; the attention boundary's h is read again right away (router, pooler)
      __stcs(reinterpret_cast<uint2*>(h + row + c), raw);
    else
      *reinterpret_cast<uint2*>(h + row + c) = raw;
  }
}

// sl1: persistent boundaries. One CTA per SM walks tokens blockIdx.x + j gridDim.x; thread 0 streams each
// token's rows (the stream s, the branch a or f, and for FFN also a) into a PK_ST-stage smem ring with one
// cp.async.bulk per row, PK_ST - 1 tokens ahead. The per-column vectors stay in registers. Same arithmetic.
constexpr int PK_ST = 3;
__device__ __forceinline__ uint32_t pk_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void pk_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nPK_WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra PK_WAIT_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void pk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
template <bool FFN>
__device__ __forceinline__ void pk_issue(uint32_t sm, uint32_t bar, int t, const float* s, const __nv_bfloat16* a,
                                         const __nv_bfloat16* f) {
  constexpr uint32_t SB = HID * 4, XB = HID * 2, STB = SB + XB + (FFN ? XB : 0);
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(STB) : "memory");
  const size_t row = (size_t)t * HID;
  pk_g2s(sm, s + row, SB, bar);
  pk_g2s(sm + SB, (FFN ? f : a) + row, XB, bar);
  if (FFN) pk_g2s(sm + SB + XB, a + row, XB, bar);
}
template <bool FFN>
__global__ void __launch_bounds__(BT, 1) boundary_pk(const float* __restrict__ s, const __nv_bfloat16* __restrict__ a,
                                                    float* __restrict__ r1, const float* __restrict__ alpha1,
                                                    const float* __restrict__ beta1, const __nv_bfloat16* __restrict__ f,
                                                    const float* __restrict__ gain2, const float* __restrict__ alpha2,
                                                    const float* __restrict__ beta2, const float* __restrict__ next_gain,
                                                    float* __restrict__ s_out, __nv_bfloat16* __restrict__ h, int T) {
  GDW_WAIT();
  constexpr uint32_t SB = HID * 4, XB = HID * 2, STB = SB + XB + (FFN ? XB : 0);
  extern __shared__ __align__(1024) uint8_t pk_sm[];
  __shared__ __align__(8) uint64_t bar[PK_ST];
  __shared__ float red[BT / 32];
  const int tid = threadIdx.x;
  const uint32_t sm0 = pk_u32(pk_sm), bar0 = pk_u32(bar);
  const int nt = T > (int)blockIdx.x ? (T - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x : 0;
  if (tid == 0) {
    for (int i = 0; i < PK_ST; ++i)
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar0 + 8 * i), "r"(1) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    for (int j = 0; j < PK_ST - 1 && j < nt; ++j)
      pk_issue<FFN>(sm0 + j * STB, bar0 + 8 * j, blockIdx.x + j * gridDim.x, s, a, f);
  }
  float al1[BPER], be1[BPER], g2v[FFN ? BPER : 1], al2[FFN ? BPER : 1], be2[FFN ? BPER : 1];
#pragma unroll
  for (int i = 0; i < BPER / 4; ++i) {
    const int c = (i * BT + tid) * 4;
    const float4 x1 = *reinterpret_cast<const float4*>(alpha1 + c), y1 = *reinterpret_cast<const float4*>(beta1 + c);
    al1[4 * i] = x1.x, al1[4 * i + 1] = x1.y, al1[4 * i + 2] = x1.z, al1[4 * i + 3] = x1.w;
    be1[4 * i] = y1.x, be1[4 * i + 1] = y1.y, be1[4 * i + 2] = y1.z, be1[4 * i + 3] = y1.w;
    if (FFN) {
      const float4 x2 = *reinterpret_cast<const float4*>(gain2 + c), y2 = *reinterpret_cast<const float4*>(alpha2 + c),
                   z2 = *reinterpret_cast<const float4*>(beta2 + c);
      g2v[FFN ? 4 * i : 0] = x2.x, g2v[FFN ? 4 * i + 1 : 0] = x2.y, g2v[FFN ? 4 * i + 2 : 0] = x2.z, g2v[FFN ? 4 * i + 3 : 0] = x2.w;
      al2[FFN ? 4 * i : 0] = y2.x, al2[FFN ? 4 * i + 1 : 0] = y2.y, al2[FFN ? 4 * i + 2 : 0] = y2.z, al2[FFN ? 4 * i + 3 : 0] = y2.w;
      be2[FFN ? 4 * i : 0] = z2.x, be2[FFN ? 4 * i + 1 : 0] = z2.y, be2[FFN ? 4 * i + 2 : 0] = z2.z, be2[FFN ? 4 * i + 3 : 0] = z2.w;
    }
  }
  __syncthreads();  // barrier inits visible
#pragma unroll 1
  for (int j = 0; j < nt; ++j) {
    const int t = blockIdx.x + j * gridDim.x;
    const int st = j % PK_ST;
    const size_t row = (size_t)t * HID;
    if (tid == 0 && j + PK_ST - 1 < nt) {  // the slot freed by token j - 1 (its readers passed the last barrier)
      const int jn = j + PK_ST - 1;
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      pk_issue<FFN>(sm0 + (jn % PK_ST) * STB, bar0 + 8 * (jn % PK_ST), blockIdx.x + jn * gridDim.x, s, a, f);
    }
    const float ra_in = FFN ? r1[t] : 0.f;
    pk_wait(bar0 + 8 * st, (j / PK_ST) & 1);
    const uint8_t* stp = pk_sm + st * STB;
    const float* srow = reinterpret_cast<const float*>(stp);
    const __nv_bfloat16* xrow = reinterpret_cast<const __nv_bfloat16*>(stp + SB);
    const __nv_bfloat16* arow = reinterpret_cast<const __nv_bfloat16*>(stp + SB + XB);
    float b[BPER];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < BPER / 4; ++i) {
      const int c = (i * BT + tid) * 4;
      const uint2 raw = *reinterpret_cast<const uint2*>(xrow + c);
      const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
      const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
      float v[4] = {__low2float(lo), __high2float(lo), __low2float(hi), __high2float(hi)};
      if (FFN) {
        v[0] *= g2v[FFN ? 4 * i : 0]; v[1] *= g2v[FFN ? 4 * i + 1 : 0]; v[2] *= g2v[FFN ? 4 * i + 2 : 0]; v[3] *= g2v[FFN ? 4 * i + 3 : 0];
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) { b[i * 4 + k] = v[k]; ss += v[k] * v[k]; }
    }
    const float rb = rsqrtf(block_sum<BT>(ss, red) * (1.f / HID) + 1e-8f);
    if (!FFN && tid == 0) r1[t] = rb;
    const float ra = FFN ? ra_in : rb;
    float s2 = 0.f;
#pragma unroll
    for (int i = 0; i < BPER / 4; ++i) {
      const int c = (i * BT + tid) * 4;
      const float4 sv = *reinterpret_cast<const float4*>(srow + c);
      const float sa[4] = {sv.x, sv.y, sv.z, sv.w};
      float av[4];
      if (FFN) {
        const uint2 raw = *reinterpret_cast<const uint2*>(arow + c);
        const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        av[0] = __low2float(lo); av[1] = __high2float(lo); av[2] = __low2float(hi); av[3] = __high2float(hi);
      }
      float x4[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float v = residual(al1[i * 4 + k], sa[k], be1[i * 4 + k], FFN ? av[k] : b[i * 4 + k], ra);  // stream1
        if (FFN) v = residual(al2[FFN ? i * 4 + k : 0], v, be2[FFN ? i * 4 + k : 0], b[i * 4 + k], rb);  // stream2
        x4[k] = v;
        b[i * 4 + k] = v;
        s2 += v * v;
      }
      if (FFN) __stcs(reinterpret_cast<float4*>(s_out + row + c), make_float4(x4[0], x4[1], x4[2], x4[3]));
    }
    const float r2 = rsqrtf(block_sum<BT>(s2, red) * (1.f / HID) + 1e-5f);
#pragma unroll
    for (int i = 0; i < BPER / 4; ++i) {
      const int c = (i * BT + tid) * 4;
      const float4 g = *reinterpret_cast<const float4*>(next_gain + c);
      const __nv_bfloat162 lo = __floats2bfloat162_rn(b[i * 4] * r2 * g.x, b[i * 4 + 1] * r2 * g.y);
      const __nv_bfloat162 hi = __floats2bfloat162_rn(b[i * 4 + 2] * r2 * g.z, b[i * 4 + 3] * r2 * g.w);
      uint2 raw;
      raw.x = *reinterpret_cast<const uint32_t*>(&lo);
      raw.y = *reinterpret_cast<const uint32_t*>(&hi);
      if (FFN)
        __stcs(reinterpret_cast<uint2*>(h + row + c), raw);
      else
        *reinterpret_cast<uint2*>(h + row + c) = raw;
    }
  }
}

}  // namespace gl

#ifndef PF_NO_HOST
static int g_pdl = 0, g_order = 0;
void set_pdl(int64_t v) { g_pdl = (int)(v & 1); g_order = (int)((v >> 1) & 1); }
template <typename... KA, typename... A>
static void glaunch(void (*k)(KA...), dim3 grid, dim3 block, int smem, cudaStream_t st, A&&... args) {
  if (!g_pdl) {
    k<<<grid, block, smem, st>>>(std::forward<A>(args)...);
    return;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, k, std::forward<A>(args)...);
}
void qk_prep(torch::Tensor qkv, torch::Tensor pos, torch::Tensor loc, torch::Tensor inv_freq, int64_t rope,
             torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor zero) {
  const int T = (int)qkv.size(0);
  int* zc = zero.numel() ? zero.data_ptr<int>() : nullptr;
  const int nz = (int)zero.numel();
  glaunch(gl::qk_prep_kernel, dim3((T + 3) / 4), dim3(128), 0, at::cuda::getCurrentCUDAStream(),
      reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), reinterpret_cast<const long long*>(pos.data_ptr<int64_t>()), reinterpret_cast<const long long*>(loc.data_ptr<int64_t>()),
      inv_freq.data_ptr<float>(), (int)rope, k_scale.data_ptr<float>(), v_scale.data_ptr<float>(),
      reinterpret_cast<uint8_t*>(q8.data_ptr()), reinterpret_cast<uint8_t*>(kc.data_ptr()),
      reinterpret_cast<uint8_t*>(vc.data_ptr()), T, zc, nz);
}

void norm_gate(torch::Tensor attn, torch::Tensor qkv, torch::Tensor out) {
  const int T = (int)qkv.size(0);
  glaunch(T <= 2048 ? gl::norm_gate_kernel<4> : gl::norm_gate_kernel<1>, dim3(T <= 2048 ? T : (T + 3) / 4), dim3(128), 0, at::cuda::getCurrentCUDAStream(),
      reinterpret_cast<const __nv_bfloat16*>(attn.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), T);
}

static int pk_grid(int T) {
  static int sms = 0;
  if (!sms) {
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  }
  return T < sms ? T : sms;
}
template <bool FFN>
static int pk_smem() {
  constexpr int STB = gl::HID * 4 + gl::HID * 2 + (FFN ? gl::HID * 2 : 0);
  static bool done = false;
  if (!done) {
    cudaFuncSetAttribute(gl::boundary_pk<FFN>, cudaFuncAttributeMaxDynamicSharedMemorySize, gl::PK_ST * STB);
    done = true;
  }
  return gl::PK_ST * STB;
}

void boundary_attn(torch::Tensor s, torch::Tensor a, torch::Tensor alpha1, torch::Tensor beta1, torch::Tensor g,
                   torch::Tensor h, torch::Tensor r1) {
  const int T = (int)s.size(0);
  if (T == 0) return;
  const int sm = pk_smem<false>();
  glaunch(gl::boundary_pk<false>, dim3(pk_grid(T)), dim3(gl::BT), sm, at::cuda::getCurrentCUDAStream(),
      s.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()), r1.data_ptr<float>(),
      alpha1.data_ptr<float>(), beta1.data_ptr<float>(), nullptr, nullptr, nullptr, nullptr, g.data_ptr<float>(),
      nullptr, reinterpret_cast<__nv_bfloat16*>(h.data_ptr()), T);
}

void boundary_ffn(torch::Tensor s, torch::Tensor a, torch::Tensor r1, torch::Tensor alpha1, torch::Tensor beta1,
                  torch::Tensor f, torch::Tensor gain2, torch::Tensor alpha2, torch::Tensor beta2, torch::Tensor g,
                  torch::Tensor s_out, torch::Tensor h) {
  const int T = (int)s.size(0);
  if (T == 0) return;
  const int sm = pk_smem<true>();
  glaunch(gl::boundary_pk<true>, dim3(pk_grid(T)), dim3(gl::BT), sm, at::cuda::getCurrentCUDAStream(),
      s.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()), r1.data_ptr<float>(),
      alpha1.data_ptr<float>(), beta1.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(f.data_ptr()),
      gain2.data_ptr<float>(), alpha2.data_ptr<float>(), beta2.data_ptr<float>(), g.data_ptr<float>(),
      s_out.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(h.data_ptr()), T);
}
#endif  // PF_NO_HOST

// Routed experts for prefill: top-8 routing, the pre-expert norm scattered into expert-sorted
// rows, two grouped NVFP4 x BF16 GEMMs on wgmma (weights dequantized in registers as the A
// operand, tokens from shared memory as B), and the post-expert norm + weighted combine.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace pf {

constexpr int KD = 4096;            // K of both expert GEMMs
constexpr int NKT = KD / 64;        // 64-wide k-tiles
#ifndef PF_NCW
#define PF_NCW 2
#endif
constexpr int NCW = PF_NCW;         // consumer warpgroups
constexpr int NB = 4 / NCW;         // m64 blocks of the 256-row tile per warpgroup
#ifndef PF_TN
#define PF_TN 144
#endif
constexpr int TNMAX = PF_TN;        // tokens per tile
constexpr int NCLASS = TNMAX / 16;  // tile classes: N = TNMAX - 16 k
constexpr int BSTAGE = TNMAX * 128; // a k-tile of tokens: TNMAX rows x 64 bf16, 128B-swizzled
constexpr int WCHUNK = 9216;        // a (row tile, k-tile) chunk of repacked weights
#ifndef PF_STAGEPAD
#define PF_STAGEPAD 0
#endif
constexpr int STAGE = (BSTAGE + WCHUNK + 1023) / 1024 * 1024 + PF_STAGEPAD;
// PF_DBL: the last PF_DBL classes (N <= 16 PF_DBL tokens) load two k-tiles per stage: tokens of k-tiles
// kt and kt + 1 at 0 and DBL_B, both weight chunks at DBL_W (fewer barrier rounds per weight byte,
// twice the weight bytes in flight).
#ifndef PF_DBL
#define PF_DBL 0
#endif
constexpr int DBL_B = (16 * PF_DBL * 128 + 1023) / 1024 * 1024;
constexpr int DBL_W = 2 * DBL_B;
static_assert(PF_DBL == 0 || DBL_W + 2 * WCHUNK <= STAGE, "PF_DBL: two k-tiles per stage");
#ifndef PF_R8
#define PF_R8 1
#endif
// PF_R8: 8 stages, each tile's 64 k-tiles walk the ring 8 times from stage 0, so the k-loop unrolled
// over the ring has constant stage addresses; the epilogue stores straight from registers (no
// staging buffer, which is what makes room for 8 stages).
#ifndef PF_NSTAGE
#define PF_NSTAGE (PF_R8 ? 8 : 6)
#endif
constexpr int NSTAGE = PF_NSTAGE;
constexpr int OUTBUF = TNMAX * 128; // per consumer warpgroup: N tokens x 64 bf16 columns
constexpr int OFF_OUT = NSTAGE * STAGE;
#ifndef PF_EDIR
#define PF_EDIR PF_R8  // epilogue straight from registers
#endif
constexpr int OFF_BAR = OFF_OUT + (PF_EDIR ? 0 : 4 * OUTBUF);
#ifndef PF_PW
#define PF_PW 1
#endif
// PF_PW: a dedicated producer warpgroup after the consumer warpgroups issues every load (one
// sub-partition's register file holds 2-5 warps' registers, so it is a whole warpgroup, shrunk by
// setmaxnreg); else thread 0 also issues them between its k-tiles.
constexpr int GEMM_THREADS = 128 * NCW + (PF_PW ? 128 : 0);
// The launch's register pool (threads x the per-thread limit ptxas derives) split as NCW x CREG + PREG.
#if PF_NCW == 2
#ifndef PF_CREG
#define PF_CREG 240  // 2 x 240 + 24 = 3 x 168 (TNMAX 144's accumulators and two A-fragment buffers)
#endif
#define PF_PREG (504 - 2 * PF_CREG)
#else
#ifndef PF_CREG
#define PF_CREG 112  // 4 x 112 + 32 = 5 x 96
#endif
#define PF_PREG (480 - 4 * PF_CREG)
#endif
#define PF_GEMM_BOUNDS __launch_bounds__(GEMM_THREADS, 1)
constexpr int OFF_TAB = OFF_BAR + 2 * NSTAGE * 8;
constexpr int NLOC = 32;            // local experts
constexpr unsigned FULL = 0xffffffffu;
#ifndef PF_SINGLE
#define PF_SINGLE 0
#endif
#ifndef PF_ABL
#define PF_ABL 0
#endif
#ifndef PF_PP
#define PF_PP 1
#endif
// PF_PP: the two consumer warpgroups take turns issuing their k-tile's wgmmas (named barriers 3 and
// 4), so one dequantizes while the other's register-sourced wgmmas run.
#ifndef PF_AA1
#define PF_AA1 0
#endif
constexpr bool PINGPONG = PF_PP && NCW == 2 && !PF_AA1;
#ifndef PF_PPMIN
#define PF_PPMIN 0
#endif
#ifndef PF_STAG
#define PF_STAG 0
#endif
static_assert(!PF_STAG || (!PF_PP && NCW == 2), "PF_STAG: two warpgroups, no ping-pong");
// PF_PPMIN: only tiles of at least this many tokens take turns. Those classes come first, so the
// hand-over is set up once at the start and drained once after the last of them (a named barrier
// counts arrivals, so a per-class set-up could let warpgroup 1 complete one alone).
template <int N>
__host__ __device__ constexpr bool pp_of() { return PINGPONG && N >= PF_PPMIN; }
constexpr int AAB = PF_AA1 ? 1 : 2;  // PF_AA1 (R8): one A-fragment buffer per warp (fewer registers)
constexpr bool SINGLE = PF_SINGLE;  // one A-fragment buffer per warp (wait for each k-tile's group)
#ifndef PF_PROF
#define PF_PROF 0
#endif
#if PF_PROF
// Per-warp cycle counters (lane 0): 0 full-barrier waits, 1 wgmma waits, 2 producer issue (thread 0),
// 3 epilogues, 4 whole kernel, 5 k-tiles. Summed over CTAs into pf_prof by each warp at exit.
__shared__ unsigned long long pf_prof_s[16][12];
__device__ unsigned long long pf_prof[16][12];
__device__ unsigned long long pf_cta[2][2][160];  // [W2, W13][start, end][CTA] globaltimer of the last launch
#define PROF_T0(v) const long long v = clock64()
#define PROF_ADD(slot, v) do { if ((threadIdx.x & 31) == 0) pf_prof_s[threadIdx.x >> 5][slot] += clock64() - (v); } while (0)
#else
#define PROF_T0(v)
#define PROF_ADD(slot, v)
#endif

struct GP {
  CUtensorMap maps[NCLASS];   // B operand (sorted rows): box 64 x 16(i+1)
  const uint8_t* w;           // [32][rt_per_e][NKT][WCHUNK]
  const float* gs;            // [32] global scales
  const int* cnt;             // [32] tokens per local expert
  __nv_bfloat16* out;         // [rows, KD]
  int rt_per_e;               // 32 (W13) or 16 (W2)
  int swiglu;                 // 1: W13 with gate/up interleaved, output silu(gate) * up
  uint32_t m16, m64;          // 16 and 64: dequantization multipliers ptxas can't see, so its
                              // shifts and scale stay IMADs on the FMA pipe
  int pdl;                    // PF_PDL pair (moe_gemm_pair): W13 counts its finished tiles per expert, W2 waits on them
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mb_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mb_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nMB_WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra MB_WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}
__device__ __forceinline__ void sts16(uint32_t a, float v) {
  const __nv_bfloat16 h = __float2bfloat16(v);
  asm volatile("st.shared.u16 [%0], %1;\n" ::"r"(a), "h"(*reinterpret_cast<const unsigned short*>(&h)) : "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
template <int N>
__device__ __forceinline__ void fence_regs(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }

// wgmma descriptor of a K-major operand in the 128B-swizzled layout: 8-row atoms 1024 bytes apart.
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  return static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4) | (1ull << 16) | (static_cast<uint64_t>(1024 >> 4) << 32) |
         (1ull << 62);
}

__device__ __forceinline__ uint32_t rotr(uint32_t x, uint32_t s) { return __funnelshift_r(x, x, s); }
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t prmt0(uint32_t a, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(0u), "r"(sel));
  return d;
}
// a * (s's low or high bf16 broadcast); ptxas folds the broadcast into HMUL2's .H0_H0 / .H1_H1.
__device__ __forceinline__ uint32_t bmul2_lo(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 t;\nmov.b32 {l, h}, %2;\nmov.b32 t, {l, l};\nmul.rn.bf16x2 %0, %1, t;\n}\n"
      : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t bmul2_hi(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 t;\nmov.b32 {l, h}, %2;\nmov.b32 t, {h, h};\nmul.rn.bf16x2 %0, %1, t;\n}\n"
      : "=r"(d) : "r"(a), "r"(s));
  return d;
}
#ifndef PF_DQ
#define PF_DQ 2
#endif
// One k16 step of a thread's A fragment: 8 E2M1 codes (bits placed by the repack) times the
// E4M3 block scales of rows g and g + 8 (bytes 2 odd, 2 odd + 1 of swd), as bf16x2 equal to
// w * 2^-62 (exact).
#if PF_DQ == 2
// Extractions w & M, (w << 4) & M, rotr(w, 6) & M, (w << 6) & 0x80C080C0 | (w >> 2) & 0x01000100
// (M = 0x81C081C0): 5 LOP3 + 2 SHF + 1 PRMT on the ALU pipe; the left shifts and the scale's
// x 16 multiply by m16 = 16 and m64 = 64 (kernel parameters), so they stay IMADs on the FMA pipe.
__device__ __forceinline__ void dq_step(uint32_t w, uint32_t swd, int odd, uint32_t m16, uint32_t m64,
                                        uint32_t (&a)[4]) {
  const uint32_t sc = prmt0(swd, odd ? 0x4342u : 0x4140u) * m16 + 0x5C005C00u;  // (row g, row g + 8)
  a[0] = bmul2_lo(w & 0x81C081C0u, sc);
  a[1] = bmul2_hi((w * m16) & 0x81C081C0u, sc);
  a[2] = bmul2_lo(rotr(w, 6) & 0x81C081C0u, sc);
  a[3] = bmul2_hi(((w * m64) & 0x80C080C0u) | ((w >> 2) & 0x01000100u), sc);
}
#else
__device__ __forceinline__ void dq_step(uint32_t w, uint32_t swd, int odd, uint32_t, uint32_t, uint32_t (&a)[4]) {
  const uint32_t sc = prmt0(swd, odd ? 0x4342u : 0x4140u) * 16u + 0x5C005C00u;  // (row g, row g + 8)
  a[0] = bmul2_lo(w & 0x81C081C0u, sc);
  a[1] = bmul2_hi(rotr(w, 4) & 0x81C081C0u, sc);
  a[2] = bmul2_lo(rotr(w, 10) & 0x81C081C0u, sc);
  a[3] = bmul2_hi((rotr(w, 14) & 0x00400040u) | (rotr(w, 6) & 0x81808180u), sc);
}
#endif

// Generated below: wgmma_n<N>(float (&d)[N/2], const uint32_t (&a)[4], uint64_t desc, int scale_d)
template <int N> __device__ __forceinline__ void wgmma_n(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t desc, int sd);
template <> __device__ __forceinline__ void wgmma_n<16>(float (&d)[8], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<32>(float (&d)[16], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<48>(float (&d)[24], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<64>(float (&d)[32], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<80>(float (&d)[40], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %45, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<96>(float (&d)[48], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<112>(float (&d)[56], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %61, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, {%56, %57, %58, %59}, %60, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<128>(float (&d)[64], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<144>(float (&d)[72], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %77, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, {%72, %73, %74, %75}, %76, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<160>(float (&d)[80], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %85, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, {%80, %81, %82, %83}, %84, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<176>(float (&d)[88], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %93, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87}, {%88, %89, %90, %91}, %92, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<192>(float (&d)[96], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<208>(float (&d)[104], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %109, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n208k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103}, {%104, %105, %106, %107}, %108, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<224>(float (&d)[112], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %117, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111}, {%112, %113, %114, %115}, %116, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<240>(float (&d)[120], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %125, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n240k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119}, {%120, %121, %122, %123}, %124, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<256>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}

__device__ __forceinline__ float silu(float x) { return __fdividef(x, 1.f + __expf(-x)); }

// Tiles by class k = 0..NCLASS-1 (N = TNMAX - 16 k tokens): class 0 holds every expert's full
// TNMAX-token tiles (and a last tile of TNMAX - 15 .. TNMAX - 1 tokens); class k >= 1 the last tiles
// of TNMAX - 16 k - 15 .. TNMAX - 16 k tokens. Each (expert, token tile) is rt_per_e tiles (row tiles), token tiles innermost.
// The classes are concatenated into one sequence [S[k], S[k+1]) that CTAs stride through.
struct Tab {
  int S[NCLASS + 1];
  int start[NCLASS][NLOC + 1];  // per class: the expert's first tile, relative to S[k]
  int n0[NLOC];            // token tiles of the expert in class 0
  int full[NLOC];          // full 128-token tiles of the expert
  int off[NLOC];           // first sorted row of each expert
  int cnt[NLOC];
  int rec[5];              // PF_DYN: the producer's latest tile (class, e, rt, row0, nvalid), with its first load
  int rpe;                 // row tiles per expert
  int g;                   // 1: W13, 0: W2 (its scheduler pf_sched[g])
};
constexpr int GEMM_SMEM = OFF_TAB + (int)sizeof(Tab) + 1024;

#ifndef PF_L2PD
#define PF_L2PD 0
#endif
#ifndef PF_DYN
#define PF_DYN 1
#endif
#ifndef PF_RTIN
#define PF_RTIN 16  // class 0's tile order flips above this many token tiles per expert
#endif
#if PF_DYN
static_assert(PF_R8 && PF_PW && !PF_L2PD && !(PF_ABL & 16), "PF_DYN: the producer warp hands out the tiles");
// Dynamic tile order: each CTA's producer takes the next tile of the class-ordered sequence from
// pf_sched[0]; the last producer to run out (pf_sched[1] counts them) resets both for the next launch.
__device__ int pf_sched[2][2];  // [W2, W13]: next tile, producers done
#ifndef PF_PDL
#define PF_PDL 1
#endif
// PF_PDL: moe_gemm_pair (up to PDL_MAX_T tokens) launches W2 as a programmatic dependent of W13, so
// its CTAs take the SMs W13's tail frees. Each W13 consumer warp counts its finished tiles in
// pf_done13[expert] (after its stores); W2's producer waits for an expert's full count before
// loading its rows (W2 writes its output over W13's input rows, but only an expert's whose W13 tiles
// are all done). W2's last producer resets the counts. (Per token tile counts, letting W2 start
// sooner, measured slower: W2's loads then crowd W13's last, latency-bound tiles.)
#ifndef PDL_MAX_T
#define PDL_MAX_T 2048  // above it W2 can't start much sooner (each expert's last W13 tile comes last)
#endif
__device__ int pf_done13[NLOC];
#ifndef PF_KSPLIT
#define PF_KSPLIT 6
#endif
// probes: PF_ABL & 128 runs only the classes below PF_KSPLIT, & 256 only those from it (wrong results)
#ifndef PF_ANY
#define PF_ANY 0
#endif
#ifndef PF_MIX
#define PF_MIX 0
#endif
// PF_ANY: the consumers take each tile's class from the producer's record (any class order).
// PF_MIX (needs PF_ANY): the classes from PF_KSPLIT on (small tiles, bound by their weight stream)
// are spread evenly through the others (bound by the tensor cores) instead of following them.
static_assert(!PF_MIX || PF_ANY, "PF_MIX needs PF_ANY");
__device__ __forceinline__ int mix_order(const int* S, int t) {
  const int n = S[NCLASS], nb = S[PF_KSPLIT], ns = n - nb;
  if (t >= n) return n;
  const int c0 = (int)((long long)t * ns / n), c1 = (int)((long long)(t + 1) * ns / n);
  return c1 > c0 ? nb + c0 : t - c0;
}
#if PF_ABL & 256
#define DYN_TAKE() (atomicAdd(&pf_sched[tb.g][0], 1) + tb.S[PF_KSPLIT])
#elif PF_MIX
#define DYN_TAKE() mix_order(tb.S, atomicAdd(&pf_sched[tb.g][0], 1))
#else
#define DYN_TAKE() atomicAdd(&pf_sched[tb.g][0], 1)
#endif
#endif

struct TileInfo {
  int e, rt, row0, nvalid;
};

__device__ __forceinline__ TileInfo decode_tile(const Tab& tb, int k, int i) {
  int lo = 0;
#pragma unroll
  for (int s = 16; s >= 1; s >>= 1)
    if (lo + s < NLOC && tb.start[k][lo + s] <= i) lo += s;
  TileInfo ti;
  ti.e = lo;
  const int local = i - tb.start[k][lo];
  int tt;
  if (k == 0) {
    if (tb.n0[lo] > PF_RTIN) {  // many token tiles: row tiles innermost (the expert's weights stay in L2)
      tt = local / tb.rpe;
      ti.rt = local - tt * tb.rpe;
    } else {  // token tiles innermost (they stay in L2)
      ti.rt = local / tb.n0[lo];
      tt = local - ti.rt * tb.n0[lo];
    }
  } else {
    ti.rt = local;
    tt = tb.full[lo];
  }
  ti.row0 = tb.off[lo] + tt * TNMAX;
  ti.nvalid = min(TNMAX, tb.cnt[lo] - tt * TNMAX);
  return ti;
}

// The first tile >= s0 of this CTA's residue class.
__device__ __forceinline__ int first_tile(int s0) {
  const int G = gridDim.x, c = blockIdx.x;
  return s0 + ((c - s0) % G + G) % G;
}

// Thread 0's load cursor: load number L fills stage L % NSTAGE with k-tile kt of global tile j
// (class k), in the same order the CTA consumes them.
struct Cursor {
  int k, j, kt, L;
  int pend;  // PF_PDL, consumers: the expert of a finished W13 tile not yet counted (-1: none)
  int e, rt, row0, nb, nvalid;
};
struct Loader : Cursor {
#if PF_L2PD
  Cursor pf;
#endif
};

__device__ __forceinline__ void loader_seek(const Tab& tb, Cursor& ld) {
#if PF_DYN
  if (PF_ANY) ld.k = 0;  // tiles in any class order
  while (ld.k < NCLASS && ld.j >= tb.S[ld.k + 1]) ++ld.k;
#if PF_ABL & 128
  if (ld.k >= PF_KSPLIT) ld.k = NCLASS;
#endif
#else
  while (ld.k < NCLASS && ld.j >= tb.S[ld.k + 1]) {
    ++ld.k;
    if (ld.k < NCLASS) ld.j = first_tile(tb.S[ld.k]);
  }
#endif
  if (ld.k < NCLASS) {
    const TileInfo ti = decode_tile(tb, ld.k, ld.j - tb.S[ld.k]);
    ld.e = ti.e;
    ld.rt = ti.rt;
    ld.row0 = ti.row0;
    ld.nvalid = ti.nvalid;
    ld.nb = (ti.nvalid + 15) >> 4;
  }
}

__device__ __forceinline__ void loader_advance(const Tab& tb, Cursor& ld) {
  ++ld.L;
  if ((ld.kt += ld.k >= NCLASS - PF_DBL ? 2 : 1) == NKT) {
    ld.kt = 0;
#if PF_DYN
    ld.j = DYN_TAKE();
#else
    ld.j += gridDim.x;
#endif
    loader_seek(tb, ld);
  }
}

// L2 prefetch of the weight chunk PF_L2PD loads ahead (a second cursor, thread 0 only).
__device__ __forceinline__ void l2_prefetch(const GP& p, const Tab& tb, Cursor& pf) {
  if (pf.k >= 8) return;
  const uint8_t* src = p.w + ((size_t)(pf.e * p.rt_per_e + pf.rt) * NKT + pf.kt) * WCHUNK;
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(src), "r"(WCHUNK) : "memory");
  loader_advance(tb, pf);
}

// Issue loads up to number `upto` while any are left; waits until a load's stage is released.
__device__ __forceinline__ void loader_issue(const GP& p, const Tab& tb, Loader& ld, uint32_t sbase, int upto) {
  if (ld.k >= NCLASS || ld.L > upto) return;
#if PF_PDL
  if (ld.kt == 0 && p.pdl && !p.swiglu) {  // W2: every W13 tile of the expert is stored (8 warps each)
    const int need = 4 * NCW * 2 * p.rt_per_e * (tb.full[ld.e] + (tb.cnt[ld.e] > tb.full[ld.e] * TNMAX ? 1 : 0));
    const int* c = &pf_done13[ld.e];
    int done;
    for (;;) {
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(done) : "l"(c) : "memory");
      if (done >= need) break;
      __nanosleep(200);
    }
    asm volatile("fence.proxy.async.global;\n" ::: "memory");  // the TMA loads below see those stores
  }
#endif
  const int stage = ld.L % NSTAGE;
  if (ld.L >= NSTAGE) mb_wait(sbase + OFF_BAR + (NSTAGE + stage) * 8, ((ld.L / NSTAGE) - 1) & 1);
  const uint32_t full = sbase + OFF_BAR + stage * 8;
  const uint32_t st = sbase + stage * STAGE;
#if PF_DYN
  if (ld.kt == 0) {  // published before the arrive below (release; the consumers' wait acquires)
    volatile int* rec = const_cast<volatile int*>(tb.rec);
    rec[0] = ld.k;
    rec[1] = ld.e;
    rec[2] = ld.rt;
    rec[3] = ld.row0;
    rec[4] = ld.nvalid;
  }
#endif
#if PF_ABL & 4
  mb_arrive(full);
#else
#if PF_ABL & 32  // probe: half the token rows (L2 traffic test; wrong results)
  const int nbl = ld.nb > 1 ? ld.nb / 2 : 1;
#else
  const int nbl = ld.nb;
#endif
  if (ld.k >= NCLASS - PF_DBL) {
    mb_expect_tx(full, 2 * (nbl * 16 * 128 + WCHUNK));
    tma2d(st, &p.maps[nbl - 1], ld.kt * 64, ld.row0, full);
    tma2d(st + DBL_B, &p.maps[nbl - 1], ld.kt * 64 + 64, ld.row0, full);
#ifdef PF_EALIAS
    bulk_g2s(st + DBL_W, p.w + ((size_t)ld.rt * NKT + ld.kt) * WCHUNK, 2 * WCHUNK, full);
#else
    bulk_g2s(st + DBL_W, p.w + ((size_t)(ld.e * p.rt_per_e + ld.rt) * NKT + ld.kt) * WCHUNK, 2 * WCHUNK, full);
#endif
    loader_advance(tb, ld);
    return;
  }
  mb_expect_tx(full, nbl * 16 * 128 + WCHUNK);
  tma2d(st, &p.maps[nbl - 1], ld.kt * 64, ld.row0, full);
#ifdef PF_EALIAS  // probe: every expert reads expert 0's weights (L2-resident, an HBM-bound-free proxy)
  bulk_g2s(st + BSTAGE, p.w + ((size_t)ld.rt * NKT + ld.kt) * WCHUNK, WCHUNK, full);
#else
  bulk_g2s(st + BSTAGE, p.w + ((size_t)(ld.e * p.rt_per_e + ld.rt) * NKT + ld.kt) * WCHUNK, WCHUNK, full);
#endif
#endif
  loader_advance(tb, ld);
#if PF_L2PD
  l2_prefetch(p, tb, ld.pf);
#endif
}

// The consumers' position in the stage ring, kept incrementally (no % NSTAGE): load / k-tile number
// i, its stage's base address and full barrier, that barrier's parity, and the previous k-tile's
// full barrier (its stage is released once that k-tile's wgmma group retires).
struct Ring {
  int i, s;
  uint32_t st, fb, ph, prev_fb;
};
__device__ __forceinline__ void ring_init(Ring& r, uint32_t sbase) {
  r.i = 0;
  r.s = 0;
  r.st = sbase;
  r.fb = sbase + OFF_BAR;
  r.ph = 0;
  r.prev_fb = sbase + OFF_BAR + (NSTAGE - 1) * 8;
}
__device__ __forceinline__ void ring_next(Ring& r, uint32_t sbase) {
  ++r.i;
  r.prev_fb = r.fb;
  if (++r.s == NSTAGE) {
    r.s = 0;
    r.st = sbase;
    r.fb = sbase + OFF_BAR;
    r.ph ^= 1;
  } else {
    r.st += STAGE;
    r.fb += 8;
  }
}
// The low word of a stage's wgmma B descriptor (desc_sw128); k16 step s adds 2 s to it (no carry
// into the high word, a constant).
__device__ __forceinline__ uint32_t desc_lo(uint32_t st) { return (st >> 4) | (1u << 16); }
__device__ __forceinline__ uint64_t desc_of(uint32_t lo) { return static_cast<uint64_t>(lo) | (0x40000040ull << 32); }
// mbarrier arrive by lane 0 only, predicated rather than branched (callers are converged).
__device__ __forceinline__ void mb_arrive_lane0(uint32_t bar, int lane) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %1, 0;\n@p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar),
               "r"(lane) : "memory");
}

// One k-tile of a warpgroup's tile: dequantize its NB blocks x 4 k16 steps into aa, issue them as
// one wgmma group, then (double-buffered) retire the previous group and release / refill its stage.
// Single-buffered, the previous group is retired before aa is overwritten.
template <int N>
__device__ __forceinline__ void ktile(const GP& p, const Tab& tb, uint32_t sbase, const Ring& rg, int kt, Loader& ld,
                                      bool producer, float (&acc)[NB][N / 2], uint32_t (&aa)[NB][4][4], int wg, int q,
                                      int lane) {
  const int g = lane >> 2;
  const int it = rg.i;
  if (SINGLE) {
    wg_wait<0>();
    if (kt > 0) {
      __syncwarp();
      if (lane == 0) mb_arrive(rg.prev_fb + NSTAGE * 8);
      if (producer) loader_issue(p, tb, ld, sbase, it + NSTAGE - 2);
    }
  }
  PROF_T0(pt0);
#if !(PF_ABL & 16)
  mb_wait(rg.fb, rg.ph);
#endif
  PROF_ADD(0, pt0);
  PROF_T0(pt7);
  const uint32_t st = rg.st, dlo = desc_lo(st);
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    const uint32_t wb = st + BSTAGE + ((NB * wg + b) * 4 + q) * 576;
#if PF_ABL & 8
    // no shared loads: codes and scales from the stage address (wrong values, same instruction mix)
    const uint4 cw = make_uint4(wb * 0x9E3779B1u, wb ^ 0x5bd1e995u, wb + lane, wb * lane);
    const uint2 sw = make_uint2(0x30303030u ^ (wb & 0x0f0f0f0fu), 0x30303030u ^ (lane * 0x01010101u));
#else
    const uint4 cw = lds128(wb + lane * 16);
    uint2 sw;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(sw.x), "=r"(sw.y) : "r"(wb + 512 + g * 8));
#endif
#pragma unroll
    for (int s = 0; s < 4; ++s) {
#if PF_ABL & 1
      aa[b][s][0] = (&cw.x)[s]; aa[b][s][1] = sw.x; aa[b][s][2] = sw.y; aa[b][s][3] = (&cw.x)[s] ^ sw.x;
#else
      dq_step((&cw.x)[s], s < 2 ? sw.x : sw.y, s & 1, p.m16, p.m64, aa[b][s]);
#endif
    }
  }
  PROF_ADD(7, pt7);
  PROF_T0(pt8);
  if (PINGPONG) bar_sync(3 + wg, 256);  // my turn
  wg_fence();
#pragma unroll
  for (int s = 0; s < 4; ++s)
#pragma unroll
    for (int b = 0; b < NB; ++b) {
#if PF_ABL & 2
      asm volatile("" ::"r"(aa[b][s][0]), "r"(aa[b][s][1]), "r"(aa[b][s][2]), "r"(aa[b][s][3]), "l"(desc_of(dlo + 2 * s)));
#else
      wgmma_n<N>(acc[b], aa[b][s], desc_of(dlo + 2 * s), 1);
#endif
    }
  wg_commit();
  if (PINGPONG) bar_arrive(4 - wg, 256);  // the other warpgroup's turn
  PROF_ADD(8, pt8);
  if (SINGLE) return;
  PROF_T0(pt1);
  wg_wait<1>();
  PROF_ADD(1, pt1);
  if (kt > 0) {
#if !(PF_ABL & 16)
    mb_arrive_lane0(rg.prev_fb + NSTAGE * 8, lane);  // wgmma.wait_group left the warp converged
#endif
    PROF_T0(pt2);
    if (producer) loader_issue(p, tb, ld, sbase, it + NSTAGE - 2);
    if (producer) PROF_ADD(2, pt2);
  }
#if PF_PROF
  if (lane == 0) pf_prof_s[threadIdx.x >> 5][5] += 1;
#endif
}

#ifndef PF_EMOV
#define PF_EMOV 1
#endif
__device__ __forceinline__ uint32_t movt(uint32_t x) {
  uint32_t y;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
// A warp's 16 output columns x 8 tokens: x = (column g: tokens 2 c, 2 c + 1), y = (column 8 + g: the
// same tokens). Transposed (movmatrix) and paired across lanes c, c ^ 1: token g's columns
// (0x4C80 >> 4 c) & 15 .. + 3 for one 8-byte store; a store instruction writes 8 full 32-byte sectors.
__device__ __forceinline__ uint2 tok_piece(uint32_t x, uint32_t y, int c) {
  const uint32_t xt = movt(x), yt = movt(y);
  const bool k0 = c == 0 || c == 3;
  const uint32_t r = __shfl_xor_sync(FULL, k0 ? yt : xt, 1);
  const uint32_t keep = k0 ? xt : yt;
  return (c & 1) ? make_uint2(r, keep) : make_uint2(keep, r);
}

#if PF_EMOV
// Epilogue straight from registers: scale, (SwiGLU,) bf16, 8-byte global stores of token rows. Warp q
// of m64 block blk = NB wg + b holds rows 16 q + g (+ 8) of the block's 64; the thread's token
// n = 8 j + 2 c + u. W2: output column 64 blk + 16 q + (row); W13 (SwiGLU of rows g, g + 8): column
// 64 wg + 16 q + 8 b + g of the tile's 128 (pack_expert's row order).
template <int N>
__device__ __forceinline__ void epilogue_direct(const GP& p, float (&acc)[NB][N / 2], int e, int rt, int row0,
                                                int nvalid, int wg, int q, int lane) {
  const int g = lane >> 2, c = lane & 3;
  const float scale = p.gs[e] * 4.611686018427388e18f;  // 2^62 undoes the dequantization bias
  const int coff = (0x4C80 >> (4 * c)) & 15;
  __nv_bfloat16* out = p.out + (size_t)(row0 + g) * KD + coff;
  if (NB == 1 && p.swiglu) {
    // one block (blk = wg): its 8 columns 8 cg .. 8 cg + 7, cg = 16 rt + 8 (wg >> 1) + 2 q + (wg & 1);
    // transposed, token g's columns 2 c, 2 c + 1 for one 4-byte store
    __nv_bfloat16* o1 = p.out + (size_t)(row0 + g) * KD + 128 * rt + 64 * (wg >> 1) + 16 * q + 8 * (wg & 1) + 2 * c;
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
      const float g0 = acc[0][4 * j] * scale, g1 = acc[0][4 * j + 1] * scale;
      const float u0 = acc[0][4 * j + 2] * scale, u1 = acc[0][4 * j + 3] * scale;
      const uint32_t zt = movt(pack_bf2(silu(g0) * u0, silu(g1) * u1));
      if (8 * j + g < nvalid) *reinterpret_cast<uint32_t*>(o1 + (size_t)(8 * j) * KD) = zt;
    }
  } else if (p.swiglu) {
    static_assert(NB <= 2, "the W13 column order pairs a warpgroup's two blocks");
    const int col = 128 * rt + 64 * wg + 16 * q;
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
      uint32_t z[2];
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        const int bb = NB == 2 ? b : 0;
        const float g0 = acc[bb][4 * j] * scale, g1 = acc[bb][4 * j + 1] * scale;
        const float u0 = acc[bb][4 * j + 2] * scale, u1 = acc[bb][4 * j + 3] * scale;
        z[b] = pack_bf2(silu(g0) * u0, silu(g1) * u1);
      }
      const uint2 v = tok_piece(z[0], z[1], c);
#if PF_ABL & 2048  // probe: shared stores in place of the global ones (wrong results)
      if (8 * j + g < nvalid) asm volatile("st.shared.v2.u32 [%0], {%1, %2};\n" ::"r"(OFF_BAR - 4096 + (threadIdx.x & 255) * 8), "r"(v.x), "r"(v.y) : "memory");
#else
      if (8 * j + g < nvalid) *reinterpret_cast<uint2*>(out + (size_t)(8 * j) * KD + col) = v;
#endif
    }
  } else {
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int col = 256 * rt + 64 * (NB * wg + b) + 16 * q;
#pragma unroll
      for (int j = 0; j < N / 8; ++j) {
        const uint2 v = tok_piece(pack_bf2(acc[b][4 * j] * scale, acc[b][4 * j + 1] * scale),
                                  pack_bf2(acc[b][4 * j + 2] * scale, acc[b][4 * j + 3] * scale), c);
#if PF_ABL & 2048
        if (8 * j + g < nvalid) asm volatile("st.shared.v2.u32 [%0], {%1, %2};\n" ::"r"(OFF_BAR - 4096 + (threadIdx.x & 255) * 8), "r"(v.x), "r"(v.y) : "memory");
#else
        if (8 * j + g < nvalid) *reinterpret_cast<uint2*>(out + (size_t)(8 * j) * KD + col) = v;
#endif
      }
    }
  }
}
#else
// Epilogue straight from registers: scale, (SwiGLU,) bf16, global stores. Block blk = NB wg + b is
// slice 4 blk + q of the 256-row tile; the thread's token n = 8 j + 2 c + u. (Timing only: the W13
// columns follow pack_expert's earlier row order.)
template <int N>
__device__ __forceinline__ void epilogue_direct(const GP& p, float (&acc)[NB][N / 2], int e, int rt, int row0,
                                                int nvalid, int wg, int q, int lane) {
  const int g = lane >> 2, c = lane & 3;
  const float scale = p.gs[e] * 4.611686018427388e18f;  // 2^62 undoes the dequantization bias
  __nv_bfloat16* out = p.out + (size_t)(row0 + 2 * c) * KD;
  if (p.swiglu) {
    // rows g (gate) and g + 8 (up) -> intermediate column 32 blk + 8 q + g of the tile's 128
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int col = 128 * rt + 32 * (NB * wg + b) + 8 * q + g;
#pragma unroll
      for (int j = 0; j < N / 8; ++j)
#pragma unroll
        for (int u = 0; u < 2; ++u)
          if (8 * j + 2 * c + u < nvalid) {
            const float gt = acc[b][4 * j + u] * scale, up = acc[b][4 * j + 2 + u] * scale;
            out[(8 * j + u) * KD + col] = __float2bfloat16(silu(gt) * up);
          }
    }
  } else {
    // rows 16 q + g (+ 8) of block blk's 64 -> output column 64 blk + 16 q + g (+ 8)
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int col = 256 * rt + 64 * (NB * wg + b) + 16 * q + g;
#pragma unroll
      for (int j = 0; j < N / 8; ++j)
#pragma unroll
        for (int u = 0; u < 2; ++u)
          if (8 * j + 2 * c + u < nvalid) {
            out[(8 * j + u) * KD + col] = __float2bfloat16(acc[b][4 * j + u] * scale);
            out[(8 * j + u) * KD + col + 8] = __float2bfloat16(acc[b][4 * j + 2 + u] * scale);
          }
    }
  }
}
#endif

#if PF_R8
static_assert(NKT % NSTAGE == 0 && (NKT / 2) % NSTAGE == 0 && PF_PW && !PF_SINGLE,
              "PF_R8: the ring restarts at stage 0 each tile");
// One k-tile in stage u (a constant once the ring loop is unrolled) with full-barrier parity ph:
// dequantize, issue the wgmma group, retire the previous group and release its stage (unless it
// is the first k-tile of the tile: the previous tile released its last stage itself).
template <int N>
__device__ __forceinline__ void ktile8(const GP& p, uint32_t sbase, int u, uint32_t ph, bool release,
                                       float (&acc)[NB][N / 2], uint32_t (&aa)[NB][4][4], int wg, int q, int lane) {
  const int g = lane >> 2;
  const uint32_t st = sbase + u * STAGE;
  PROF_T0(pt0);
#if !(PF_ABL & 16)
  mb_wait(sbase + OFF_BAR + u * 8, ph);
#endif
  PROF_ADD(0, pt0);
  if constexpr (AAB == 1) {  // one A-fragment buffer: its loads, then the previous group retired, then dequantized
    uint4 cw[NB];
    uint2 sw[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const uint32_t wb = st + BSTAGE + ((NB * wg + b) * 4 + q) * 576;
      cw[b] = lds128(wb + lane * 16);
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(sw[b].x), "=r"(sw[b].y) : "r"(wb + 512 + g * 8));
    }
    PROF_T0(pt1);
    wg_wait<0>();
    PROF_ADD(1, pt1);
    if (release) mb_arrive_lane0(sbase + OFF_BAR + (NSTAGE + (u + NSTAGE - 1) % NSTAGE) * 8, lane);
#pragma unroll
    for (int b = 0; b < NB; ++b)
#pragma unroll
      for (int s = 0; s < 4; ++s) dq_step((&cw[b].x)[s], s < 2 ? sw[b].x : sw[b].y, s & 1, p.m16, p.m64, aa[b][s]);
    const uint32_t dlo = desc_lo(st);
    wg_fence();
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
      for (int b = 0; b < NB; ++b) wgmma_n<N>(acc[b], aa[b][s], desc_of(dlo + 2 * s), 1);
    wg_commit();
    return;
  }
  PROF_T0(pt7);
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    const uint32_t wb = st + BSTAGE + ((NB * wg + b) * 4 + q) * 576;
#if PF_ABL & 8
    const uint4 cw = make_uint4(wb * 0x9E3779B1u, wb ^ 0x5bd1e995u, wb + lane, wb * lane);
    const uint2 sw = make_uint2(0x30303030u ^ (wb & 0x0f0f0f0fu), 0x30303030u ^ (lane * 0x01010101u));
#else
    const uint4 cw = lds128(wb + lane * 16);
    uint2 sw;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(sw.x), "=r"(sw.y) : "r"(wb + 512 + g * 8));
#endif
#pragma unroll
    for (int s = 0; s < 4; ++s) {
#if PF_ABL & 1
      aa[b][s][0] = (&cw.x)[s]; aa[b][s][1] = sw.x; aa[b][s][2] = sw.y; aa[b][s][3] = (&cw.x)[s] ^ sw.x;
#else
      dq_step((&cw.x)[s], s < 2 ? sw.x : sw.y, s & 1, p.m16, p.m64, aa[b][s]);
#endif
    }
  }
  PROF_ADD(7, pt7);
  PROF_T0(pt8);
  const uint32_t dlo = desc_lo(st);
  if (pp_of<N>()) bar_sync(3 + wg, 256);  // my turn
#if !(PF_ABL & 512)  // probe: no wgmma fence / commit / wait (with PF_ABL & 2)
  wg_fence();
#endif
#pragma unroll
  for (int s = 0; s < 4; ++s)
#pragma unroll
    for (int b = 0; b < NB; ++b) {
#if PF_ABL & 2
      asm volatile("" ::"r"(aa[b][s][0]), "r"(aa[b][s][1]), "r"(aa[b][s][2]), "r"(aa[b][s][3]), "l"(desc_of(dlo + 2 * s)));
#else
      wgmma_n<N>(acc[b], aa[b][s], desc_of(dlo + 2 * s), 1);
#endif
    }
#if !(PF_ABL & 512)
  wg_commit();
#endif
  if (pp_of<N>()) bar_arrive(4 - wg, 256);  // the other warpgroup's turn
  PROF_ADD(8, pt8);
  PROF_T0(pt1);
#if !(PF_ABL & 512)
  wg_wait<1>();
#endif
  PROF_ADD(1, pt1);
#if PF_PROF
  if (lane == 0) pf_prof_s[threadIdx.x >> 5][5] += 1;
#endif
#if !(PF_ABL & 16)
  if (release) mb_arrive_lane0(sbase + OFF_BAR + (NSTAGE + (u + NSTAGE - 1) % NSTAGE) * 8, lane);
#endif
}

// PF_DBL's two k-tiles in stage u: both dequantized into aa[0] and aa[1], issued as one wgmma group.
template <int N>
__device__ __forceinline__ void ktile16(const GP& p, uint32_t sbase, int u, uint32_t ph, bool release,
                                        float (&acc)[NB][N / 2], uint32_t (&aa)[2][NB][4][4], int wg, int q,
                                        int lane) {
  const int g = lane >> 2;
  const uint32_t st = sbase + u * STAGE;
  PROF_T0(pt0);
  mb_wait(sbase + OFF_BAR + u * 8, ph);
  PROF_ADD(0, pt0);
  PROF_T0(pt7);
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const uint32_t wb = st + DBL_W + h * WCHUNK + ((NB * wg + b) * 4 + q) * 576;
      const uint4 cw = lds128(wb + lane * 16);
      uint2 sw;
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(sw.x), "=r"(sw.y) : "r"(wb + 512 + g * 8));
#pragma unroll
      for (int s = 0; s < 4; ++s) {
#if PF_ABL & 1
        aa[h][b][s][0] = (&cw.x)[s]; aa[h][b][s][1] = sw.x; aa[h][b][s][2] = sw.y; aa[h][b][s][3] = (&cw.x)[s] ^ sw.x;
#else
        dq_step((&cw.x)[s], s < 2 ? sw.x : sw.y, s & 1, p.m16, p.m64, aa[h][b][s]);
#endif
      }
    }
  PROF_ADD(7, pt7);
  PROF_T0(pt8);
  if (PINGPONG) bar_sync(3 + wg, 256);  // my turn
  wg_fence();
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t dlo = desc_lo(st + h * DBL_B);
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
      for (int b = 0; b < NB; ++b) {
#if PF_ABL & 2
        asm volatile("" ::"r"(aa[h][b][s][0]), "r"(aa[h][b][s][1]), "r"(aa[h][b][s][2]), "r"(aa[h][b][s][3]), "l"(desc_of(dlo + 2 * s)));
#else
        wgmma_n<N>(acc[b], aa[h][b][s], desc_of(dlo + 2 * s), 1);
#endif
      }
  }
  wg_commit();
  if (PINGPONG) bar_arrive(4 - wg, 256);  // the other warpgroup's turn
  PROF_ADD(8, pt8);
  PROF_T0(pt1);
  wg_wait<1>();
  PROF_ADD(1, pt1);
#if PF_PROF
  if (lane == 0) pf_prof_s[threadIdx.x >> 5][5] += 2;
#endif
  if (release) mb_arrive_lane0(sbase + OFF_BAR + (NSTAGE + (u + NSTAGE - 1) % NSTAGE) * 8, lane);
}

#if PF_PDL
// A consumer warp's count of its finished W13 tile: its stores, then pf_done13[expert] + 1.
__device__ __forceinline__ void pdl_count(Loader& ld, int lane) {
  __threadfence();
  __syncwarp();
  if (lane == 0) atomicAdd(&pf_done13[ld.pend], 1);
  ld.pend = -1;
}
#endif

template <int N>
__device__ __forceinline__ void consume_tile(const GP& p, const Tab& tb, uint8_t* smem, Ring& rg, Loader& ld,
                                             bool producer, int e, int rt, int row0, int nvalid, int wg, int q,
                                             int lane) {
  float acc[NB][N / 2];
#pragma unroll
  for (int b = 0; b < NB; ++b)
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[b][i] = 0.f;
  const int g = lane >> 2, c = lane & 3;
  const uint32_t sbase = smem_u32(smem);
  if constexpr (N <= 16 * PF_DBL) {
    uint32_t aa[2][2][NB][4][4];
#pragma unroll 1
    for (int i = 0; i < NKT / 2; i += NSTAGE) {
#if PF_PDL
      if (i == NSTAGE && ld.pend >= 0) pdl_count(ld, lane);
#endif
      const uint32_t ph = (i / NSTAGE) & 1;
#pragma unroll
      for (int u = 0; u < NSTAGE; ++u) ktile16<N>(p, sbase, u, ph, u > 0 || i > 0, acc, aa[u & 1], wg, q, lane);
    }
  } else {
  uint32_t aa[AAB][NB][4][4];
#ifndef PF_R8U
#define PF_R8U NSTAGE
#endif
  // PF_R8U k-tiles per loop iteration: the ring's stage is (kt % NSTAGE) + u, its parity (kt / NSTAGE) & 1
  constexpr int UN = PF_R8U;
  static_assert(NSTAGE % UN == 0 && UN % 2 == 0, "unroll");
#pragma unroll 1
  for (int kt = 0; kt < NKT; kt += UN) {
#if PF_PDL
    if (kt == 8 && ld.pend >= 0) pdl_count(ld, lane);
#endif
    const uint32_t ph = (kt / NSTAGE) & 1;
    const int s0 = kt % NSTAGE;
#pragma unroll
    for (int u = 0; u < UN; ++u) ktile8<N>(p, sbase, s0 + u, ph, u > 0 || kt > 0, acc, aa[u % AAB], wg, q, lane);
  }
  }
  PROF_T0(pt1);
  wg_wait<0>();
#pragma unroll
  for (int b = 0; b < NB; ++b) fence_regs(acc[b]);
  PROF_ADD(1, pt1);
#if !(PF_ABL & 16)
  mb_arrive_lane0(sbase + OFF_BAR + (2 * NSTAGE - 1) * 8, lane);
#endif
  PROF_T0(pt3);
  // PF_STAG: warpgroup 1's epilogue waits for warpgroup 0's, so each overlaps the other's k-loop
  if (PF_STAG && wg == 1) bar_sync(5, 256);
#if PF_ABL & 64  // probe: no epilogue stores (only a token's worth, so the accumulators stay live)
  if (nvalid < 0) epilogue_direct<N>(p, acc, e, rt, row0, nvalid, wg, q, lane);
#else
  epilogue_direct<N>(p, acc, e, rt, row0, nvalid, wg, q, lane);
#endif
  if (PF_STAG && wg == 0) bar_arrive(5, 256);
#if PF_PDL
  if (p.pdl && p.swiglu) ld.pend = e;  // counted 8 k-tiles into the next tile, once the stores have drained
#endif
  PROF_ADD(3, pt3);
}
#else
static_assert(PF_DBL == 0, "PF_DBL needs PF_R8");

template <int N>
__device__ __forceinline__ void consume_tile(const GP& p, const Tab& tb, uint8_t* smem, Ring& rg, Loader& ld,
                                             bool producer, int e, int rt, int row0, int nvalid, int wg, int q,
                                             int lane) {
  float acc[NB][N / 2];
#pragma unroll
  for (int b = 0; b < NB; ++b)
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[b][i] = 0.f;
  const int g = lane >> 2, c = lane & 3;
  const uint32_t sbase = smem_u32(smem);
  uint32_t aa[SINGLE ? 1 : 2][NB][4][4];
#pragma unroll 1
  for (int kt = 0; kt < NKT; kt += 2) {
    ktile<N>(p, tb, sbase, rg, kt, ld, producer, acc, aa[0], wg, q, lane);
    ring_next(rg, sbase);
    ktile<N>(p, tb, sbase, rg, kt + 1, ld, producer, acc, aa[SINGLE ? 0 : 1], wg, q, lane);
    ring_next(rg, sbase);
  }
  PROF_T0(pt3);
  wg_wait<0>();
#pragma unroll
  for (int b = 0; b < NB; ++b) fence_regs(acc[b]);
  __syncwarp();
#if !(PF_ABL & 16)
  if (lane == 0) mb_arrive(rg.prev_fb + NSTAGE * 8);
#endif
  if (producer) loader_issue(p, tb, ld, sbase, rg.i + NSTAGE - 2);
#if PF_EDIR
  epilogue_direct<N>(p, acc, e, rt, row0, nvalid, wg, q, lane);
  return;
#endif
  // Epilogue: scale, (SwiGLU,) bf16, stage [token][col] in shared memory per m64 block, then
  // coalesced stores. Block blk = NB wg + b is slice 4 blk + q of the 256-row tile.
  const float scale = p.gs[e] * 4.611686018427388e18f;  // 2^62 undoes the dequantization bias
  const int tid = q * 32 + lane;
  bar_sync(1 + wg, 128);  // the previous tile's copy-out is done
  const uint32_t obs = sbase + OFF_OUT + NB * wg * OUTBUF;
  if (p.swiglu) {
    // rows g (gate) and g + 8 (up) -> intermediate column 32 blk + 8 q + g of the tile's 128
    // token n = 8 j + 2 c + u's row of 64 bytes; its 16-byte chunks swizzled by (n >> 1) & 3 = c
    const uint32_t ob0 = obs + (2 * c) * 64 + (q ^ c) * 16 + g * 2;
#pragma unroll
    for (int b = 0; b < NB; ++b)
#pragma unroll
      for (int j = 0; j < N / 8; ++j)
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const float gt = acc[b][4 * j + u] * scale, up = acc[b][4 * j + 2 + u] * scale;
          sts16(ob0 + b * OUTBUF + (8 * j + u) * 64, silu(gt) * up);
        }
    bar_sync(1 + wg, 128);
    const int col0 = 128 * rt + 32 * NB * wg;
#pragma unroll 1
    for (int ch = tid; ch < N * 4 * NB; ch += 128) {
      const int r = ch / (4 * NB), part = ch % (4 * NB), b = part >> 2;
      if (r < nvalid)
        *reinterpret_cast<uint4*>(p.out + (size_t)(row0 + r) * KD + col0 + part * 8) =
            lds128(obs + b * OUTBUF + r * 64 + (((part & 3) ^ ((r >> 1) & 3)) << 4));
    }
  } else {
    // rows 16 q + g (+ 8) of block blk's 64 -> output column 64 blk + 16 q + g (+ 8)
    // token n = 8 j + 2 c + u's row of 128 bytes; its 16-byte chunks swizzled by (n >> 1) & 3 = c
    const uint32_t ob0 = obs + (2 * c) * 128 + ((2 * q) ^ c) * 16 + g * 2;
    const uint32_t ob1 = obs + (2 * c) * 128 + ((2 * q + 1) ^ c) * 16 + g * 2;
#pragma unroll
    for (int b = 0; b < NB; ++b)
#pragma unroll
      for (int j = 0; j < N / 8; ++j)
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          sts16(ob0 + b * OUTBUF + (8 * j + u) * 128, acc[b][4 * j + u] * scale);
          sts16(ob1 + b * OUTBUF + (8 * j + u) * 128, acc[b][4 * j + 2 + u] * scale);
        }
    bar_sync(1 + wg, 128);
    const int col0 = 256 * rt + 64 * NB * wg;
#pragma unroll 1
    for (int ch = tid; ch < N * 8 * NB; ch += 128) {
      const int r = ch / (8 * NB), part = ch % (8 * NB), b = part >> 3;
      if (r < nvalid)
        *reinterpret_cast<uint4*>(p.out + (size_t)(row0 + r) * KD + col0 + part * 8) =
            lds128(obs + b * OUTBUF + r * 128 + (((part & 7) ^ ((r >> 1) & 3)) << 4));
    }
  }
  PROF_ADD(3, pt3);
}
#endif  // PF_R8

template <int K>
__device__ __forceinline__ void run_class(const GP& p, const Tab& tb, uint8_t* smem, Ring& it, Loader& ld, bool producer,
                                          int wg, int q, int lane) {
  if constexpr (K < NCLASS) {
    constexpr int N = TNMAX - 16 * K;
#if PF_DYN
    const uint32_t sbase = smem_u32(smem);
    const volatile int* rec = const_cast<const volatile int*>(tb.rec);
#pragma unroll 1
    for (;;) {
      mb_wait(sbase + OFF_BAR, 0);  // stage 0's next fill: the next tile's first k-tile, or the end
      if (rec[0] != K) break;  // a later class (the next run_class takes it), or the end
      const int e = rec[1], rt = rec[2], row0 = rec[3], nvalid = rec[4];
      consume_tile<N>(p, tb, smem, it, ld, producer, e, rt, row0, nvalid, wg, q, lane);
    }
#else
    const int s1 = tb.S[K + 1];
#pragma unroll 1
    for (int j = first_tile(tb.S[K]); j < s1; j += gridDim.x) {
      const TileInfo ti = decode_tile(tb, K, j - tb.S[K]);
      consume_tile<N>(p, tb, smem, it, ld, producer, ti.e, ti.rt, ti.row0, ti.nvalid, wg, q, lane);
    }
#endif
    if (pp_of<N>() && (N == 16 || !pp_of<N - 16>()) && wg == 0) bar_sync(3, 256);  // warpgroup 1's last hand-over
  }
}

// PF_ANY: one tile of class k >= K.
template <int K>
__device__ __forceinline__ void consume_any(int k, const GP& p, const Tab& tb, uint8_t* smem, Ring& it, Loader& ld,
                                            bool producer, int e, int rt, int row0, int nvalid, int wg, int q,
                                            int lane) {
  if constexpr (K < NCLASS) {
    if (k == K) consume_tile<TNMAX - 16 * K>(p, tb, smem, it, ld, producer, e, rt, row0, nvalid, wg, q, lane);
    else consume_any<K + 1>(k, p, tb, smem, it, ld, producer, e, rt, row0, nvalid, wg, q, lane);
  }
}

__global__ void PF_GEMM_BOUNDS moe_gemm_kernel(const __grid_constant__ GP p) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  Tab& tb = *reinterpret_cast<Tab*>(smem + OFF_TAB);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t sbase = smem_u32(smem);
#if PF_PROF
  if (lane < 12) pf_prof_s[warp][lane] = 0;
  PROF_T0(pt4);
  unsigned long long gt0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt0));
  if (tid == 0) pf_cta[p.swiglu][0][blockIdx.x] = gt0;
#endif
  if (warp == 0) {
    const int cn = p.cnt[lane];
    const int full = cn / TNMAX, rem = cn - full * TNMAX;
    const int rk = rem > 0 ? (TNMAX - ((rem + 15) & ~15)) / 16 : -1;  // the last tile's class
    const int n0 = full + (rk == 0 ? 1 : 0);
    int incl_r = cn;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int vr = __shfl_up_sync(FULL, incl_r, o);
      if (lane >= o) incl_r += vr;
    }
    tb.off[lane] = incl_r - cn;
    tb.cnt[lane] = cn;
    tb.full[lane] = full;
    tb.n0[lane] = n0 > 0 ? n0 : 1;
    if (lane == 0) {
      tb.rpe = p.rt_per_e;
      tb.g = p.swiglu;
    }
    int base = 0;
#pragma unroll 1
    for (int k = 0; k < NCLASS; ++k) {
      const int nt = (k == 0 ? n0 : (rk == k ? 1 : 0)) * p.rt_per_e;
      int incl = nt;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(FULL, incl, o);
        if (lane >= o) incl += v;
      }
      tb.start[k][lane] = incl - nt;
      const int tot = __shfl_sync(FULL, incl, 31);
      if (lane == 0) {
        tb.start[k][NLOC] = tot;
        tb.S[k] = base;
      }
      base += tot;
    }
    if (lane == 0) {
      tb.S[NCLASS] = base;
      for (int s = 0; s < NSTAGE; ++s) {
        mb_init(sbase + OFF_BAR + s * 8, 1);
        mb_init(sbase + OFF_BAR + (NSTAGE + s) * 8, 4 * NCW);
      }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
  }
  __syncthreads();
#if PF_PDL
  // W2 may launch at once: its CTAs only get the SMs W13's CTAs leave (the grid fills every SM)
  if (p.pdl && p.swiglu) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
  Loader ld;
  ld.k = 0;
  ld.pend = -1;
#if PF_DYN
  ld.j = 0;  // the producer takes its first tile below
#else
  ld.j = first_tile(0);
#endif
  ld.kt = 0;
  ld.L = 0;
#if PF_PW
  constexpr bool producer = false;
  if (warp >= 4 * NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(PF_PREG) : "memory");
    if (warp == 4 * NCW && lane == 0) {
#if PF_DYN
      ld.j = DYN_TAKE();
#endif
      loader_seek(tb, ld);
#if !(PF_ABL & 16)
      while (ld.k < NCLASS) loader_issue(p, tb, ld, sbase, 1 << 30);
#endif
#if PF_DYN
      // the end, as a tile of class NCLASS: published with an arrive on stage 0's full barrier
      // (every tile starts at stage 0), once its consumers have released it
      if (ld.L >= NSTAGE) mb_wait(sbase + OFF_BAR + NSTAGE * 8, ((ld.L / NSTAGE) - 1) & 1);
      *const_cast<volatile int*>(tb.rec) = NCLASS;
      mb_arrive(sbase + OFF_BAR);
      if (atomicAdd(&pf_sched[tb.g][1], 1) == (int)gridDim.x - 1) {  // every producer is done with pf_sched[g][0]
        pf_sched[tb.g][0] = 0;
        pf_sched[tb.g][1] = 0;
#if PF_PDL
        if (p.pdl && !p.swiglu)  // every W2 producer is past its waits
          for (int e = 0; e < NLOC; ++e) pf_done13[e] = 0;
#endif
      }
#endif
    }
#if PF_PROF
    PROF_ADD(4, pt4);
    __syncwarp();
    if (lane < 12) atomicAdd(&pf_prof[warp][lane], pf_prof_s[warp][lane]);
#endif
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(PF_CREG) : "memory");
  if (pp_of<TNMAX>() && warp >= 4) bar_arrive(3, 256);  // warpgroup 0 issues first
  if (false) {
#else
  const bool producer = tid == 0;
  if (producer) {
#endif
    loader_seek(tb, ld);
#if PF_L2PD
    ld.pf = ld;
    for (int s = 0; s < PF_L2PD; ++s) l2_prefetch(p, tb, ld.pf);
#endif
    for (int s = 0; s < NSTAGE; ++s) loader_issue(p, tb, ld, sbase, NSTAGE - 1);
  }
  const int wg = warp >> 2, q = warp & 3;
  Ring it;
  ring_init(it, sbase);
#if PF_ANY
  {
    const volatile int* rec = const_cast<const volatile int*>(tb.rec);
#pragma unroll 1
    for (;;) {
      mb_wait(sbase + OFF_BAR, 0);  // stage 0's next fill: the next tile's first k-tile, or the end
      const int k = rec[0];
      if (k >= NCLASS) break;
      consume_any<0>(k, p, tb, smem, it, ld, producer, rec[1], rec[2], rec[3], rec[4], wg, q, lane);
    }
  }
#else
  run_class<0>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<1>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<2>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<3>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<4>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<5>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<6>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<7>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<8>(p, tb, smem, it, ld, producer, wg, q, lane);
#endif
#if PF_PDL
  if (ld.pend >= 0) pdl_count(ld, lane);  // the CTA's last W13 tile
#endif

#if PF_PROF
  PROF_ADD(4, pt4);
  unsigned long long gt1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt1));
  if (lane == 0) pf_prof_s[warp][6] += gt1 - gt0;
  if (lane == 0 && q == 0) atomicMax(&pf_cta[p.swiglu][1][blockIdx.x], gt1);
  __syncwarp();
  if (lane < 12) atomicAdd(&pf_prof[warp][lane], pf_prof_s[warp][lane]);
#endif
}

// Router: logits [T, 512] FP32 (the BF16 hi and lo halves of the weight), one warp per token.
// Sigmoid scores, the biased top 8 (lowest index on ties), renormalized weights; local routes
// counted per local expert (rank by atomics).
__global__ void route_kernel(const float* __restrict__ logits, int ld, const float* __restrict__ bias, int T,
                             const int* __restrict__ local_start_p,
                             float mult, int* __restrict__ ids, float* __restrict__ tw, int* __restrict__ slot,
                             int* __restrict__ cnt) {
  GDW_WAIT();
  GDW_TRIG();
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (warp >= T) return;
  const float* lg = logits + (size_t)warp * ld;
  const int local_start = *local_start_p;
  float sc[8], bs[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int ex = lane + 32 * i;
    const float l = lg[ex] + lg[256 + ex];
    sc[i] = 1.f / (1.f + __expf(-l * mult));
    bs[i] = sc[i] + bias[ex];
  }
  int my_id = 0;
  float my_s = 0.f, sum = 0.f;
#pragma unroll 1
  for (int k = 0; k < 8; ++k) {
    float bv = -INFINITY;
    int bi = 1 << 30;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      if (bs[i] > bv) bv = bs[i], bi = lane + 32 * i;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
      const float ov = __shfl_xor_sync(FULL, bv, o);
      const int oi = __shfl_xor_sync(FULL, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      if (lane + 32 * i == bi) s = sc[i], bs[i] = -INFINITY;
    s = __shfl_sync(FULL, s, bi & 31);
    sum += s;
    if (lane == k) my_id = bi, my_s = s;
  }
  if (lane < 8) {
    ids[warp * 8 + lane] = my_id;
    tw[warp * 8 + lane] = my_s / (sum + 1e-15f);
    const int le = (my_id - local_start) & 255;
    int v = -1;
    if (le < NLOC) v = (le << 24) | atomicAdd(&cnt[le], 1);
    slot[warp * 8 + lane] = v;
  }
}

__device__ __forceinline__ float block_sum256(float v, float* red) {
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) t += red[i];
  return t;
}

// 16 BF16 (or FP32) values of a row read once: evict-first.
__device__ __forceinline__ void load16(const __nv_bfloat16* p, float (&x)[16]) {
  const uint4 a = __ldcs(reinterpret_cast<const uint4*>(p)), b = __ldcs(reinterpret_cast<const uint4*>(p + 8));
  const uint32_t u[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    x[2 * i] = __uint_as_float(u[i] << 16);
    x[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
  }
}
// Each local expert's first sorted row (exclusive scan of cnt) into off; by warp 0.
__device__ __forceinline__ void expert_offsets(const int* __restrict__ cnt, int* off) {
  const int tid = threadIdx.x;
  if (tid < 32) {
    const int cn = cnt[tid];
    int incl = cn;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(FULL, incl, o);
      if (tid >= o) incl += v;
    }
    off[tid] = incl - cn;
  }
}
__device__ __forceinline__ void load_gain16(const float* __restrict__ gain, float (&g)[16]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 v = *reinterpret_cast<const float4*>(gain + 4 * i);
    g[4 * i] = v.x, g[4 * i + 1] = v.y, g[4 * i + 2] = v.z, g[4 * i + 3] = v.w;
  }
}

// The pre-expert norm of the pooler output (BF16, or FP32 rows ld apart: the fused pooler + router
// GEMM's), written to each local route's sorted row. 256 threads per token, 16 columns each. Every
// load is issued up front (the kernel is latency-bound).
template <bool F32>
__global__ void __launch_bounds__(256) norm_scatter_kernel(const void* __restrict__ pin, int ld,
                                                           const float* __restrict__ gain, int* __restrict__ slot,
                                                           const int* __restrict__ cnt, __nv_bfloat16* __restrict__ xs) {
  GDW_WAIT();
  GDW_TRIG();
  __shared__ float red[8];
  __shared__ int off[NLOC];
  const int t = blockIdx.x, tid = threadIdx.x;
  const int4 sa = *reinterpret_cast<const int4*>(slot + t * 8), sb = *reinterpret_cast<const int4*>(slot + t * 8 + 4);
  const int sv[8] = {sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w};
  float x[16], g[16];
  if (F32) {
    const float4* q = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(pin) + (size_t)t * ld + tid * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 v = __ldcs(q + i);
      x[4 * i] = v.x, x[4 * i + 1] = v.y, x[4 * i + 2] = v.z, x[4 * i + 3] = v.w;
    }
  } else
    load16(reinterpret_cast<const __nv_bfloat16*>(pin) + (size_t)t * ld + tid * 16, x);
  load_gain16(gain + tid * 16, g);
  expert_offsets(cnt, off);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
  ss = block_sum256(ss, red);  // its __syncthreads also publishes off
  const float r = rsqrtf(ss * (1.f / KD) + 1e-5f);
  uint32_t o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = pack_bf2(x[2 * i] * r * g[2 * i], x[2 * i + 1] * r * g[2 * i + 1]);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int v = sv[k];
    if (v < 0) continue;
    const int row = off[v >> 24] + (v & 0xffffff);
    if (tid == 0) slot[t * 8 + k] = row;  // for combine: the route's sorted row
    uint4* d = reinterpret_cast<uint4*>(xs + (size_t)row * KD + tid * 16);
    d[0] = make_uint4(o[0], o[1], o[2], o[3]);
    d[1] = make_uint4(o[4], o[5], o[6], o[7]);
  }
}

// The post-expert norm of each local route's output, weighted and summed per token. 256 threads per
// token, 16 columns each; the token's slots (sorted rows, from norm_scatter) go in pairs (both rows
// loaded, their norms reduced together). Rows stay packed BF16 in registers (4 CTAs per SM).
// sl1: the token's local routes (slots >= 0, uniform across the CTA) are compacted two at a time by static
// selects, so a token with 1-2 local routes takes one load phase and one barrier. The pair's tw entries load
// with its rows; the gains are re-read from L1 (registers for 4 CTAs per SM). Same per-route arithmetic.
__global__ void __launch_bounds__(256, 4) combine_kernel(const __nv_bfloat16* __restrict__ y, const float* __restrict__ gain,
                                                         const int* __restrict__ rows, const float* __restrict__ tw,
                                                         __nv_bfloat16* __restrict__ out) {
  GDW_WAIT();
  __shared__ float2 red[2][8];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int4 sa = *reinterpret_cast<const int4*>(rows + t * 8), sb = *reinterpret_cast<const int4*>(rows + t * 8 + 4);
  const int sv[8] = {sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w};
  const float4* gp = reinterpret_cast<const float4*>(gain + tid * 16);
  int n = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) n += sv[k] >= 0;
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll 1
  for (int base = 0; base < n; base += 2) {
    int c[2] = {-1, -1}, kk[2] = {0, 0};
    int m = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (sv[k] >= 0) {
        if (m == base) c[0] = sv[k], kk[0] = k;
        if (m == base + 1) c[1] = sv[k], kk[1] = k;
        ++m;
      }
    }
    uint32_t u[2][8];
    float w[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (c[h] >= 0) {
        const uint4* q = reinterpret_cast<const uint4*>(y + (size_t)c[h] * KD + tid * 16);
        const uint4 a = __ldcs(q), b = __ldcs(q + 1);
        u[h][0] = a.x, u[h][1] = a.y, u[h][2] = a.z, u[h][3] = a.w;
        u[h][4] = b.x, u[h][5] = b.y, u[h][6] = b.z, u[h][7] = b.w;
        w[h] = tw[t * 8 + kk[h]];
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) u[h][i] = 0u;
        w[h] = 0.f;
      }
    }
    float ss[2] = {0.f, 0.f};
#pragma unroll
    for (int i4 = 0; i4 < 4; ++i4) {
      const float4 g4 = gp[i4];
      const float gg[4] = {g4.x, g4.y, g4.z, g4.w};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const uint32_t v = u[h][i4 * 2 + j];
          const float x0 = __uint_as_float(v << 16) * gg[2 * j];
          const float x1 = __uint_as_float(v & 0xffff0000u) * gg[2 * j + 1];
          ss[h] += x0 * x0;
          ss[h] += x1 * x1;
        }
      }
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
      ss[0] += __shfl_xor_sync(FULL, ss[0], o);
      ss[1] += __shfl_xor_sync(FULL, ss[1], o);
    }
    float2* rb = red[(base >> 1) & 1];
    if (lane == 0) rb[warp] = make_float2(ss[0], ss[1]);
    __syncthreads();
    float t0 = 0.f, t1 = 0.f;
#pragma unroll
    for (int wi = 0; wi < 8; ++wi) {
      const float2 r = rb[wi];
      t0 += r.x;
      t1 += r.y;
    }
    const float w0 = w[0] * rsqrtf(t0 * (1.f / KD) + 1e-8f);
    const float w1 = w[1] * rsqrtf(t1 * (1.f / KD) + 1e-8f);
#pragma unroll
    for (int i4 = 0; i4 < 4; ++i4) {
      const float4 g4 = gp[i4];
      const float gg[4] = {g4.x, g4.y, g4.z, g4.w};
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int i = i4 * 2 + j;
        if (c[0] >= 0) {
          acc[2 * i] += w0 * (__uint_as_float(u[0][i] << 16) * gg[2 * j]);
          acc[2 * i + 1] += w0 * (__uint_as_float(u[0][i] & 0xffff0000u) * gg[2 * j + 1]);
        }
        if (c[1] >= 0) {
          acc[2 * i] += w1 * (__uint_as_float(u[1][i] << 16) * gg[2 * j]);
          acc[2 * i + 1] += w1 * (__uint_as_float(u[1][i] & 0xffff0000u) * gg[2 * j + 1]);
        }
      }
    }
  }
  uint32_t o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = pack_bf2(acc[2 * i], acc[2 * i + 1]);
  uint4* d = reinterpret_cast<uint4*>(out + (size_t)t * KD + tid * 16);
  d[0] = make_uint4(o[0], o[1], o[2], o[3]);
  d[1] = make_uint4(o[4], o[5], o[6], o[7]);
}

}  // namespace pf

#ifndef PF_NO_HOST
static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;

static void make_map(CUtensorMap* m, void* base, int64_t rows, int box_rows) {
  if (!g_encode) {
    cudaDriverEntryPointQueryResult qr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_encode, cudaEnableDefault, &qr);
    TORCH_CHECK(g_encode != nullptr, "cuTensorMapEncodeTiled not found");
  }
  cuuint64_t dims[2] = {(cuuint64_t)pf::KD, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)pf::KD * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_encode(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
}

void moe_route(torch::Tensor logits, torch::Tensor bias, torch::Tensor local_start, torch::Tensor ids, torch::Tensor tw,
               torch::Tensor slot, torch::Tensor cnt) {
  const int T = (int)logits.size(0);
  auto stream = at::cuda::getCurrentCUDAStream();
  glaunch(pf::route_kernel, dim3((T * 32 + 255) / 256), dim3(256), 0, stream,
      logits.data_ptr<float>(), (int)logits.stride(0), bias.data_ptr<float>(), T, local_start.data_ptr<int>(), 0.1767766952966369f,
      ids.data_ptr<int>(), tw.data_ptr<float>(), slot.data_ptr<int>(), cnt.data_ptr<int>());
}

void moe_norm_scatter(torch::Tensor p, torch::Tensor gain, torch::Tensor slot, torch::Tensor cnt, torch::Tensor xs) {
  const int T = (int)p.size(0);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (p.scalar_type() == at::kFloat)
    glaunch(pf::norm_scatter_kernel<true>, dim3(T), dim3(256), 0, stream,p.data_ptr(), (int)p.stride(0), gain.data_ptr<float>(),
                                                         slot.data_ptr<int>(), cnt.data_ptr<int>(),
                                                         reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()));
  else
    glaunch(pf::norm_scatter_kernel<false>, dim3(T), dim3(256), 0, stream,p.data_ptr(), (int)p.stride(0), gain.data_ptr<float>(),
                                                          slot.data_ptr<int>(), cnt.data_ptr<int>(),
                                                          reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()));
}

void moe_combine(torch::Tensor y, torch::Tensor gain, torch::Tensor slot, torch::Tensor cnt, torch::Tensor tw,
                 torch::Tensor out) {
  const int T = (int)out.size(0);
  auto stream = at::cuda::getCurrentCUDAStream();
  glaunch(pf::combine_kernel, dim3(T), dim3(256), 0, stream,
      reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()), gain.data_ptr<float>(), slot.data_ptr<int>(),
      tw.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
}

static pf::GP fill_gp(torch::Tensor xs, torch::Tensor w, torch::Tensor gs, torch::Tensor cnt, torch::Tensor out,
                      int64_t rt_per_e, int64_t swiglu, int pdl) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(pf::moe_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, pf::GEMM_SMEM);
    attr = true;
  }
  pf::GP p;
  for (int i = 0; i < pf::NCLASS; ++i) make_map(&p.maps[i], xs.data_ptr(), xs.size(0), 16 * (i + 1));
  p.w = w.data_ptr<uint8_t>();
  p.gs = gs.data_ptr<float>();
  p.cnt = cnt.data_ptr<int>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.rt_per_e = (int)rt_per_e;
  p.swiglu = (int)swiglu;
  p.m16 = 16;
  p.m64 = 64;
  p.pdl = pdl;
  return p;
}

void moe_gemm(torch::Tensor xs, torch::Tensor w, torch::Tensor gs, torch::Tensor cnt, torch::Tensor out,
              int64_t rt_per_e, int64_t swiglu, int64_t grid) {
  const pf::GP p = fill_gp(xs, w, gs, cnt, out, rt_per_e, swiglu, 0);
  pf::moe_gemm_kernel<<<(int)grid, pf::GEMM_THREADS, pf::GEMM_SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
}

// Both expert GEMMs: W13 (xs -> inter), then W2 (inter -> y); with PF_PDL, W2 launched as W13's
// programmatic dependent (it starts in W13's tail, gated per expert).
void moe_gemm_pair(torch::Tensor xs, torch::Tensor inter, torch::Tensor y, torch::Tensor w13, torch::Tensor gs13,
                   torch::Tensor w2, torch::Tensor gs2, torch::Tensor cnt, int64_t grid) {
  auto stream = at::cuda::getCurrentCUDAStream();
  const int pdl = PF_PDL && xs.size(0) <= 8 * PDL_MAX_T;  // xs: T x 8 rows
  const pf::GP p13 = fill_gp(xs, w13, gs13, cnt, inter, 32, 1, pdl);
  const pf::GP p2 = fill_gp(inter, w2, gs2, cnt, y, 16, 0, pdl);
  pf::moe_gemm_kernel<<<(int)grid, pf::GEMM_THREADS, pf::GEMM_SMEM, stream>>>(p13);
  if (pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)grid);
    cfg.blockDim = dim3(pf::GEMM_THREADS);
    cfg.dynamicSmemBytes = pf::GEMM_SMEM;
    cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, pf::moe_gemm_kernel, p2);
  } else {
    pf::moe_gemm_kernel<<<(int)grid, pf::GEMM_THREADS, pf::GEMM_SMEM, stream>>>(p2);
  }
}
#if PF_PROF
void moe_prof(torch::Tensor out) {  // [16, 8] int64; resets the counters (more room: also pf_cta)
  cudaMemcpyFromSymbol(out.data_ptr<int64_t>(), pf::pf_prof, sizeof(pf::pf_prof));
  if (out.numel() * 8 >= (int64_t)(sizeof(pf::pf_prof) + sizeof(pf::pf_cta))) {
    cudaMemcpyFromSymbol(out.data_ptr<int64_t>() + sizeof(pf::pf_prof) / 8, pf::pf_cta, sizeof(pf::pf_cta));
    static unsigned long long zc[2][2][160];
    cudaMemcpyToSymbol(pf::pf_cta, zc, sizeof(zc));
  }
  static unsigned long long zero[16][12];
  cudaMemcpyToSymbol(pf::pf_prof, zero, sizeof(zero));
}
#endif
#endif  // PF_NO_HOST

#undef DYN_TAKE
#undef PDL_MAX_T
#undef PF_AA1
#undef PF_ABL
#undef PF_ANY
#undef PF_CREG
#undef PF_DBL
#undef PF_DK
#undef PF_DQ
#undef PF_DYN
#undef PF_EALIAS
#undef PF_EDIR
#undef PF_EMOV
#undef PF_GEMM_BOUNDS
#undef PF_KMIN
#undef PF_KSPLIT
#undef PF_L2PD
#undef PF_MIX
#undef PF_MSYNC
#undef PF_NCW
#undef PF_NSTAGE
#undef PF_PDL
#undef PF_PP
#undef PF_PPMIN
#undef PF_PREG
#undef PF_PROF
#undef PF_PTT
#undef PF_PW
#undef PF_R8
#undef PF_R8U
#undef PF_REORD
#undef PF_RTIN
#undef PF_SINGLE
#undef PF_SPLIT
#undef PF_STAG
#undef PF_STAGEPAD
#undef PF_STAGMIN
#undef PF_TANH
#undef PF_TN
#undef PROF_ADD
#undef PROF_T0
#define PF_PP 0
#define PF_STAG 1
#define PF_SPLIT 1
#define PF_ABL 128
#define PF_KSPLIT 7
#define PF_PTT 1
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>
namespace pfb {
constexpr int KD = 4096;
constexpr int NKT = KD / 64;
#ifndef PF_NCW
#define PF_NCW 2
#endif
constexpr int NCW = PF_NCW;
constexpr int NB = 4 / NCW;
#ifndef PF_TN
#define PF_TN 144
#endif
constexpr int TNMAX = PF_TN;
constexpr int NCLASS = TNMAX / 16;
constexpr int BSTAGE = TNMAX * 128;
constexpr int WCHUNK = 9216;
#ifndef PF_STAGEPAD
#define PF_STAGEPAD 0
#endif
constexpr int STAGE = (BSTAGE + WCHUNK + 1023) / 1024 * 1024 + PF_STAGEPAD;
#ifndef PF_DBL
#define PF_DBL 0
#endif
constexpr int DBL_B = (16 * PF_DBL * 128 + 1023) / 1024 * 1024;
#ifndef PF_DK
#define PF_DK 2
#endif
constexpr int DBL_W = PF_DK * DBL_B;
static_assert(PF_DBL == 0 || DBL_W + PF_DK * WCHUNK <= STAGE, "PF_DBL: PF_DK k-tiles per stage");
static_assert(PF_DK == 2 || PF_DK == 4, "PF_DK");
#ifndef PF_R8
#define PF_R8 1
#endif
#ifndef PF_NSTAGE
#define PF_NSTAGE (PF_R8 ? 8 : 6)
#endif
constexpr int NSTAGE = PF_NSTAGE;
constexpr int OUTBUF = TNMAX * 128;
constexpr int OFF_OUT = NSTAGE * STAGE;
#ifndef PF_EDIR
#define PF_EDIR PF_R8
#endif
constexpr int OFF_BAR = OFF_OUT + (PF_EDIR ? 0 : 4 * OUTBUF);
#ifndef PF_PW
#define PF_PW 1
#endif
constexpr int GEMM_THREADS = 128 * NCW + (PF_PW ? 128 : 0);
#if PF_NCW == 2
#ifndef PF_CREG
#define PF_CREG 240
#endif
#define PF_PREG (504 - 2 * PF_CREG)
#else
#ifndef PF_CREG
#define PF_CREG 112
#endif
#define PF_PREG (480 - 4 * PF_CREG)
#endif
#define PF_GEMM_BOUNDS __launch_bounds__(GEMM_THREADS, 1)
constexpr int OFF_TAB = OFF_BAR + 2 * NSTAGE * 8;
constexpr int NLOC = 32;
constexpr unsigned FULL = 0xffffffffu;
#ifndef PF_SINGLE
#define PF_SINGLE 0
#endif
#ifndef PF_ABL
#define PF_ABL 0
#endif
#ifndef PF_PP
#define PF_PP 1
#endif
#ifndef PF_AA1
#define PF_AA1 0
#endif
constexpr bool PINGPONG = PF_PP && NCW == 2 && !PF_AA1;
#ifndef PF_PPMIN
#define PF_PPMIN 0
#endif
#ifndef PF_MSYNC
#define PF_MSYNC 0
#endif
#ifndef PF_STAG
#define PF_STAG 0
#endif
#ifndef PF_STAGMIN
#define PF_STAGMIN 0
#endif
static_assert(!PF_STAG || (!PF_PP && NCW == 2 && !PF_MSYNC), "PF_STAG: two warpgroups, no ping-pong");
static_assert(PF_MSYNC % 16 == 0 && !(PF_MSYNC && PF_DBL), "PF_MSYNC: whole classes, not with PF_DBL");
template <int N>
__host__ __device__ constexpr bool pp_of() { return PINGPONG && N >= PF_PPMIN && N > PF_MSYNC; }
constexpr int AAB = PF_AA1 ? 1 : 2;
constexpr bool SINGLE = PF_SINGLE;
#ifndef PF_PROF
#define PF_PROF 0
#endif
#if PF_PROF
__shared__ unsigned long long pf_prof_s[16][12];
__device__ unsigned long long pf_prof[16][12];
__device__ unsigned long long pf_cta[2][2][160];
__device__ unsigned long long pf_tl[2][4096][3];
__device__ int pf_tln[2];
#define PROF_T0(v) const long long v = clock64()
#define PROF_ADD(slot, v) do { if ((threadIdx.x & 31) == 0) pf_prof_s[threadIdx.x >> 5][slot] += clock64() - (v); } while (0)
#else
#define PROF_T0(v)
#define PROF_ADD(slot, v)
#endif
struct GP {
  CUtensorMap maps[NCLASS];
  const uint8_t* w;
  const float* gs;
  const int* cnt;
  __nv_bfloat16* out;
  int rt_per_e;
  int swiglu;
  uint32_t m16, m64;
  int* done13;
  int waitprev;
  int gdw;
  int pdl;
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mb_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mb_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nMB_WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra MB_WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}
__device__ __forceinline__ void sts16(uint32_t a, float v) {
  const __nv_bfloat16 h = __float2bfloat16(v);
  asm volatile("st.shared.u16 [%0], %1;\n" ::"r"(a), "h"(*reinterpret_cast<const unsigned short*>(&h)) : "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
template <int N>
__device__ __forceinline__ void fence_regs(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  return static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4) | (1ull << 16) | (static_cast<uint64_t>(1024 >> 4) << 32) |
         (1ull << 62);
}
__device__ __forceinline__ uint32_t rotr(uint32_t x, uint32_t s) { return __funnelshift_r(x, x, s); }
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t prmt0(uint32_t a, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(0u), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t bmul2_lo(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 t;\nmov.b32 {l, h}, %2;\nmov.b32 t, {l, l};\nmul.rn.bf16x2 %0, %1, t;\n}\n"
      : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t bmul2_hi(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 t;\nmov.b32 {l, h}, %2;\nmov.b32 t, {h, h};\nmul.rn.bf16x2 %0, %1, t;\n}\n"
      : "=r"(d) : "r"(a), "r"(s));
  return d;
}
#ifndef PF_DQ
#define PF_DQ 2
#endif
#if PF_DQ == 2
__device__ __forceinline__ void dq_step(uint32_t w, uint32_t swd, int odd, uint32_t m16, uint32_t m64,
                                        uint32_t (&a)[4]) {
  const uint32_t sc = prmt0(swd, odd ? 0x4342u : 0x4140u) * m16 + 0x5C005C00u;
  a[0] = bmul2_lo(w & 0x81C081C0u, sc);
  a[1] = bmul2_hi((w * m16) & 0x81C081C0u, sc);
  a[2] = bmul2_lo(rotr(w, 6) & 0x81C081C0u, sc);
  a[3] = bmul2_hi(((w * m64) & 0x80C080C0u) | ((w >> 2) & 0x01000100u), sc);
}
#else
__device__ __forceinline__ void dq_step(uint32_t w, uint32_t swd, int odd, uint32_t, uint32_t, uint32_t (&a)[4]) {
  const uint32_t sc = prmt0(swd, odd ? 0x4342u : 0x4140u) * 16u + 0x5C005C00u;
  a[0] = bmul2_lo(w & 0x81C081C0u, sc);
  a[1] = bmul2_hi(rotr(w, 4) & 0x81C081C0u, sc);
  a[2] = bmul2_lo(rotr(w, 10) & 0x81C081C0u, sc);
  a[3] = bmul2_hi((rotr(w, 14) & 0x00400040u) | (rotr(w, 6) & 0x81808180u), sc);
}
#endif
template <int N> __device__ __forceinline__ void wgmma_n(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t desc, int sd);
template <> __device__ __forceinline__ void wgmma_n<16>(float (&d)[8], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<32>(float (&d)[16], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<48>(float (&d)[24], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<64>(float (&d)[32], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<80>(float (&d)[40], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %45, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<96>(float (&d)[48], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<112>(float (&d)[56], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %61, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, {%56, %57, %58, %59}, %60, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<128>(float (&d)[64], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<144>(float (&d)[72], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %77, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, {%72, %73, %74, %75}, %76, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<160>(float (&d)[80], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %85, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, {%80, %81, %82, %83}, %84, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<176>(float (&d)[88], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %93, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87}, {%88, %89, %90, %91}, %92, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<192>(float (&d)[96], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<208>(float (&d)[104], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %109, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n208k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103}, {%104, %105, %106, %107}, %108, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<224>(float (&d)[112], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %117, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111}, {%112, %113, %114, %115}, %116, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<240>(float (&d)[120], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %125, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n240k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119}, {%120, %121, %122, %123}, %124, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<256>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
#ifndef PF_TANH
#define PF_TANH 0
#endif
#if PF_TANH
__device__ __forceinline__ float silu(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return x * fmaf(0.5f, t, 0.5f);
}
#else
__device__ __forceinline__ float silu(float x) { return __fdividef(x, 1.f + __expf(-x)); }
#endif
struct Tab {
  int S[NCLASS + 1];
  int start[NCLASS][NLOC + 1];
  int n0[NLOC];
  int full[NLOC];
  int off[NLOC];
  int cnt[NLOC];
  int perm[NLOC];
  int rec[5];
  int rpe;
  int g;
};
constexpr int GEMM_SMEM = OFF_TAB + (int)sizeof(Tab) + 1024;
#ifndef PF_L2PD
#define PF_L2PD 0
#endif
#ifndef PF_DYN
#define PF_DYN 1
#endif
#ifndef PF_REORD
#define PF_REORD 0
#endif
#ifndef PF_SPLIT
#define PF_SPLIT 0
#endif
#ifndef PF_KMIN
#define PF_KMIN 0
#endif
#ifndef PF_PTT
#define PF_PTT 0
#endif
#ifndef PF_RTIN
#define PF_RTIN 16
#endif
#if PF_DYN
static_assert(PF_R8 && PF_PW && !PF_L2PD && !(PF_ABL & 16), "PF_DYN: the producer warp hands out the tiles");
__device__ int pf_sched[2][2];
#ifndef PF_PDL
#define PF_PDL 1
#endif
#ifndef PDL_MAX_T
#define PDL_MAX_T 2048
#endif
__device__ int pf_done13[NLOC];
#ifndef PF_KSPLIT
#define PF_KSPLIT 6
#endif
#ifndef PF_ANY
#define PF_ANY 0
#endif
#ifndef PF_MIX
#define PF_MIX 0
#endif
static_assert(!PF_MIX || PF_ANY, "PF_MIX needs PF_ANY");
__device__ __forceinline__ int mix_order(const int* S, int t) {
  const int n = S[NCLASS], nb = S[PF_KSPLIT], ns = n - nb;
  if (t >= n) return n;
  const int c0 = (int)((long long)t * ns / n), c1 = (int)((long long)(t + 1) * ns / n);
  return c1 > c0 ? nb + c0 : t - c0;
}
#if PF_ABL & 256
#define DYN_TAKE() (atomicAdd(&pf_sched[tb.g][0], 1) + tb.S[PF_KSPLIT])
#elif PF_MIX
#define DYN_TAKE() mix_order(tb.S, atomicAdd(&pf_sched[tb.g][0], 1))
#else
#define DYN_TAKE() atomicAdd(&pf_sched[tb.g][0], 1)
#endif
#endif
struct TileInfo {
  int e, rt, row0, nvalid;
};
__device__ __forceinline__ TileInfo decode_tile(const Tab& tb, int k, int i) {
  int lo = 0;
#pragma unroll
  for (int s = 16; s >= 1; s >>= 1)
    if (lo + s < NLOC && tb.start[k][lo + s] <= i) lo += s;
  TileInfo ti;
  const int local = i - tb.start[k][lo];
#if PF_REORD
  lo = tb.perm[lo];
#endif
  ti.e = lo;
  int tt;
  if (k == 0) {
    if (tb.n0[lo] > PF_RTIN) {
      tt = local / tb.rpe;
      ti.rt = local - tt * tb.rpe;
    } else {
      ti.rt = local / tb.n0[lo];
      tt = local - ti.rt * tb.n0[lo];
    }
  } else {
    ti.rt = local;
    tt = tb.full[lo];
  }
  ti.row0 = tb.off[lo] + tt * TNMAX;
  ti.nvalid = min(TNMAX, tb.cnt[lo] - tt * TNMAX);
  return ti;
}
__device__ __forceinline__ int first_tile(int s0) {
  const int G = gridDim.x, c = blockIdx.x;
  return s0 + ((c - s0) % G + G) % G;
}
struct Cursor {
  int k, j, kt, L;
  int pend;
  int e, rt, row0, nb, nvalid;
};
struct Loader : Cursor {
#if PF_L2PD
  Cursor pf;
#endif
};
__device__ __forceinline__ void loader_seek(const Tab& tb, Cursor& ld) {
#if PF_DYN
  if (PF_ANY) ld.k = 0;
  while (ld.k < NCLASS && ld.j >= tb.S[ld.k + 1]) ++ld.k;
#if PF_ABL & 128
  if (ld.k >= PF_KSPLIT) ld.k = NCLASS;
#endif
#else
  while (ld.k < NCLASS && ld.j >= tb.S[ld.k + 1]) {
    ++ld.k;
    if (ld.k < NCLASS) ld.j = first_tile(tb.S[ld.k]);
  }
#endif
  if (ld.k < NCLASS) {
    const TileInfo ti = decode_tile(tb, ld.k, ld.j - tb.S[ld.k]);
    ld.e = ti.e;
    ld.rt = ti.rt;
    ld.row0 = ti.row0;
    ld.nvalid = ti.nvalid;
    ld.nb = (ti.nvalid + 15) >> 4;
  }
}
__device__ __forceinline__ void loader_advance(const Tab& tb, Cursor& ld) {
  ++ld.L;
  if ((ld.kt += ld.k >= NCLASS - PF_DBL ? PF_DK : 1) == NKT) {
    ld.kt = 0;
#if PF_DYN
    ld.j = DYN_TAKE();
#else
    ld.j += gridDim.x;
#endif
    loader_seek(tb, ld);
  }
}
__device__ __forceinline__ void l2_prefetch(const GP& p, const Tab& tb, Cursor& pf) {
  if (pf.k >= 8) return;
  const uint8_t* src = p.w + ((size_t)(pf.e * p.rt_per_e + pf.rt) * NKT + pf.kt) * WCHUNK;
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(src), "r"(WCHUNK) : "memory");
  loader_advance(tb, pf);
}
__device__ __forceinline__ void loader_issue(const GP& p, const Tab& tb, Loader& ld, uint32_t sbase, int upto) {
  if (ld.k >= NCLASS || ld.L > upto) return;
#if PF_PDL
  if (ld.kt == 0 && p.pdl && !p.swiglu) {
#if PF_SPLIT
#if PF_PTT
    const int need = 16 * 2 * p.rt_per_e;
    const int* c = &p.done13[ld.e * 128 + (ld.row0 - tb.off[ld.e]) / TNMAX];
#else
    const int need = 16 * 2 * p.rt_per_e * (tb.full[ld.e] + (tb.cnt[ld.e] > tb.full[ld.e] * TNMAX ? 1 : 0));
    const int* c = &p.done13[ld.e];
#endif
#else
    const int need = 4 * NCW * 2 * p.rt_per_e * (tb.full[ld.e] + (tb.cnt[ld.e] > tb.full[ld.e] * TNMAX ? 1 : 0));
    const int* c = &pf_done13[ld.e];
#endif
    int done;
    for (;;) {
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(done) : "l"(c) : "memory");
      if (done >= need) break;
      __nanosleep(200);
    }
    asm volatile("fence.proxy.async.global;\n" ::: "memory");  // the TMA loads below see those stores
  }
#endif
  const int stage = ld.L % NSTAGE;
  if (ld.L >= NSTAGE) mb_wait(sbase + OFF_BAR + (NSTAGE + stage) * 8, ((ld.L / NSTAGE) - 1) & 1);
  const uint32_t full = sbase + OFF_BAR + stage * 8;
  const uint32_t st = sbase + stage * STAGE;
#if PF_DYN
  if (ld.kt == 0) {
    volatile int* rec = const_cast<volatile int*>(tb.rec);
    rec[0] = ld.k;
    rec[1] = ld.e;
    rec[2] = ld.rt;
    rec[3] = ld.row0;
    rec[4] = ld.nvalid;
  }
#endif
#if PF_ABL & 4
  mb_arrive(full);
#else
#if PF_ABL & 32
  const int nbl = ld.nb > 1 ? ld.nb / 2 : 1;
#else
  const int nbl = ld.nb;
#endif
  if (ld.k >= NCLASS - PF_DBL) {
    mb_expect_tx(full, PF_DK * (nbl * 16 * 128 + WCHUNK));
#pragma unroll
    for (int h = 0; h < PF_DK; ++h) tma2d(st + h * DBL_B, &p.maps[nbl - 1], ld.kt * 64 + 64 * h, ld.row0, full);
#ifdef PF_EALIAS
    bulk_g2s(st + DBL_W, p.w + ((size_t)ld.rt * NKT + ld.kt) * WCHUNK, 2 * WCHUNK, full);
#else
    bulk_g2s(st + DBL_W, p.w + ((size_t)(ld.e * p.rt_per_e + ld.rt) * NKT + ld.kt) * WCHUNK, PF_DK * WCHUNK, full);
#endif
    loader_advance(tb, ld);
    return;
  }
  mb_expect_tx(full, nbl * 16 * 128 + WCHUNK);
  tma2d(st, &p.maps[nbl - 1], ld.kt * 64, ld.row0, full);
#ifdef PF_EALIAS
  bulk_g2s(st + BSTAGE, p.w + ((size_t)ld.rt * NKT + ld.kt) * WCHUNK, WCHUNK, full);
#else
  bulk_g2s(st + BSTAGE, p.w + ((size_t)(ld.e * p.rt_per_e + ld.rt) * NKT + ld.kt) * WCHUNK, WCHUNK, full);
#endif
#endif
  loader_advance(tb, ld);
#if PF_L2PD
  l2_prefetch(p, tb, ld.pf);
#endif
}
struct Ring {
  int i, s;
  uint32_t st, fb, ph, prev_fb;
};
__device__ __forceinline__ void ring_init(Ring& r, uint32_t sbase) {
  r.i = 0;
  r.s = 0;
  r.st = sbase;
  r.fb = sbase + OFF_BAR;
  r.ph = 0;
  r.prev_fb = sbase + OFF_BAR + (NSTAGE - 1) * 8;
}
__device__ __forceinline__ void ring_next(Ring& r, uint32_t sbase) {
  ++r.i;
  r.prev_fb = r.fb;
  if (++r.s == NSTAGE) {
    r.s = 0;
    r.st = sbase;
    r.fb = sbase + OFF_BAR;
    r.ph ^= 1;
  } else {
    r.st += STAGE;
    r.fb += 8;
  }
}
__device__ __forceinline__ uint32_t desc_lo(uint32_t st) { return (st >> 4) | (1u << 16); }
__device__ __forceinline__ uint64_t desc_of(uint32_t lo) { return static_cast<uint64_t>(lo) | (0x40000040ull << 32); }
__device__ __forceinline__ void mma16816(float* d, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mb_arrive_lane0(uint32_t bar, int lane) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %1, 0;\n@p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar),
               "r"(lane) : "memory");
}
template <int N>
__device__ __forceinline__ void ktile(const GP& p, const Tab& tb, uint32_t sbase, const Ring& rg, int kt, Loader& ld,
                                      bool producer, float (&acc)[NB][N / 2], uint32_t (&aa)[NB][4][4], int wg, int q,
                                      int lane) {
  const int g = lane >> 2;
  const int it = rg.i;
  if (SINGLE) {
    wg_wait<0>();
    if (kt > 0) {
      __syncwarp();
      if (lane == 0) mb_arrive(rg.prev_fb + NSTAGE * 8);
      if (producer) loader_issue(p, tb, ld, sbase, it + NSTAGE - 2);
    }
  }
  PROF_T0(pt0);
#if !(PF_ABL & 16)
  mb_wait(rg.fb, rg.ph);
#endif
  PROF_ADD(0, pt0);
  PROF_T0(pt7);
  const uint32_t st = rg.st, dlo = desc_lo(st);
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    const uint32_t wb = st + BSTAGE + ((NB * wg + b) * 4 + q) * 576;
#if PF_ABL & 8
    const uint4 cw = make_uint4(wb * 0x9E3779B1u, wb ^ 0x5bd1e995u, wb + lane, wb * lane);
    const uint2 sw = make_uint2(0x30303030u ^ (wb & 0x0f0f0f0fu), 0x30303030u ^ (lane * 0x01010101u));
#else
    const uint4 cw = lds128(wb + lane * 16);
    uint2 sw;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(sw.x), "=r"(sw.y) : "r"(wb + 512 + g * 8));
#endif
#pragma unroll
    for (int s = 0; s < 4; ++s) {
#if PF_ABL & 1
      aa[b][s][0] = (&cw.x)[s]; aa[b][s][1] = sw.x; aa[b][s][2] = sw.y; aa[b][s][3] = (&cw.x)[s] ^ sw.x;
#else
      dq_step((&cw.x)[s], s < 2 ? sw.x : sw.y, s & 1, p.m16, p.m64, aa[b][s]);
#endif
    }
  }
  PROF_ADD(7, pt7);
  PROF_T0(pt8);
  if (PINGPONG) bar_sync(3 + wg, 256);
  wg_fence();
#pragma unroll
  for (int s = 0; s < 4; ++s)
#pragma unroll
    for (int b = 0; b < NB; ++b) {
#if PF_ABL & 2
      asm volatile("" ::"r"(aa[b][s][0]), "r"(aa[b][s][1]), "r"(aa[b][s][2]), "r"(aa[b][s][3]), "l"(desc_of(dlo + 2 * s)));
#else
      wgmma_n<N>(acc[b], aa[b][s], desc_of(dlo + 2 * s), 1);
#endif
    }
  wg_commit();
  if (PINGPONG) bar_arrive(4 - wg, 256);
  PROF_ADD(8, pt8);
  if (SINGLE) return;
  PROF_T0(pt1);
  wg_wait<1>();
  PROF_ADD(1, pt1);
  if (kt > 0) {
#if !(PF_ABL & 16)
    mb_arrive_lane0(rg.prev_fb + NSTAGE * 8, lane);
#endif
    PROF_T0(pt2);
    if (producer) loader_issue(p, tb, ld, sbase, it + NSTAGE - 2);
    if (producer) PROF_ADD(2, pt2);
  }
#if PF_PROF
  if (lane == 0) pf_prof_s[threadIdx.x >> 5][5] += 1;
#endif
}
#ifndef PF_EMOV
#define PF_EMOV 1
#endif
__device__ __forceinline__ uint32_t movt(uint32_t x) {
  uint32_t y;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint2 tok_piece(uint32_t x, uint32_t y, int c) {
  const uint32_t xt = movt(x), yt = movt(y);
  const bool k0 = c == 0 || c == 3;
  const uint32_t r = __shfl_xor_sync(FULL, k0 ? yt : xt, 1);
  const uint32_t keep = k0 ? xt : yt;
  return (c & 1) ? make_uint2(r, keep) : make_uint2(keep, r);
}
#if PF_EMOV
template <int N>
__device__ __forceinline__ void epilogue_direct(const GP& p, float (&acc)[NB][N / 2], int e, int rt, int row0,
                                                int nvalid, int wg, int q, int lane) {
  const int g = lane >> 2, c = lane & 3;
  const float scale = p.gs[e] * 4.611686018427388e18f;
  const int coff = (0x4C80 >> (4 * c)) & 15;
  __nv_bfloat16* out = p.out + (size_t)(row0 + g) * KD + coff;
  if (NB == 1 && p.swiglu) {
    __nv_bfloat16* o1 = p.out + (size_t)(row0 + g) * KD + 128 * rt + 64 * (wg >> 1) + 16 * q + 8 * (wg & 1) + 2 * c;
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
      const float g0 = acc[0][4 * j] * scale, g1 = acc[0][4 * j + 1] * scale;
      const float u0 = acc[0][4 * j + 2] * scale, u1 = acc[0][4 * j + 3] * scale;
      const uint32_t zt = movt(pack_bf2(silu(g0) * u0, silu(g1) * u1));
      if (8 * j + g < nvalid) *reinterpret_cast<uint32_t*>(o1 + (size_t)(8 * j) * KD) = zt;
    }
  } else if (p.swiglu) {
    static_assert(NB <= 2, "the W13 column order pairs a warpgroup's two blocks");
    const int col = 128 * rt + 64 * wg + 16 * q;
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
      uint32_t z[2];
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        const int bb = NB == 2 ? b : 0;
        const float g0 = acc[bb][4 * j] * scale, g1 = acc[bb][4 * j + 1] * scale;
        const float u0 = acc[bb][4 * j + 2] * scale, u1 = acc[bb][4 * j + 3] * scale;
        z[b] = pack_bf2(silu(g0) * u0, silu(g1) * u1);
      }
      const uint2 v = tok_piece(z[0], z[1], c);
#if PF_ABL & 2048
      if (8 * j + g < nvalid) asm volatile("st.shared.v2.u32 [%0], {%1, %2};\n" ::"r"(OFF_BAR - 4096 + (threadIdx.x & 255) * 8), "r"(v.x), "r"(v.y) : "memory");
#else
      if (8 * j + g < nvalid) *reinterpret_cast<uint2*>(out + (size_t)(8 * j) * KD + col) = v;
#endif
    }
  } else {
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int col = 256 * rt + 64 * (NB * wg + b) + 16 * q;
#pragma unroll
      for (int j = 0; j < N / 8; ++j) {
        const uint2 v = tok_piece(pack_bf2(acc[b][4 * j] * scale, acc[b][4 * j + 1] * scale),
                                  pack_bf2(acc[b][4 * j + 2] * scale, acc[b][4 * j + 3] * scale), c);
#if PF_ABL & 2048
        if (8 * j + g < nvalid) asm volatile("st.shared.v2.u32 [%0], {%1, %2};\n" ::"r"(OFF_BAR - 4096 + (threadIdx.x & 255) * 8), "r"(v.x), "r"(v.y) : "memory");
#else
        if (8 * j + g < nvalid) *reinterpret_cast<uint2*>(out + (size_t)(8 * j) * KD + col) = v;
#endif
      }
    }
  }
}
#else
template <int N>
__device__ __forceinline__ void epilogue_direct(const GP& p, float (&acc)[NB][N / 2], int e, int rt, int row0,
                                                int nvalid, int wg, int q, int lane) {
  const int g = lane >> 2, c = lane & 3;
  const float scale = p.gs[e] * 4.611686018427388e18f;
  __nv_bfloat16* out = p.out + (size_t)(row0 + 2 * c) * KD;
  if (p.swiglu) {
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int col = 128 * rt + 32 * (NB * wg + b) + 8 * q + g;
#pragma unroll
      for (int j = 0; j < N / 8; ++j)
#pragma unroll
        for (int u = 0; u < 2; ++u)
          if (8 * j + 2 * c + u < nvalid) {
            const float gt = acc[b][4 * j + u] * scale, up = acc[b][4 * j + 2 + u] * scale;
            out[(8 * j + u) * KD + col] = __float2bfloat16(silu(gt) * up);
          }
    }
  } else {
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int col = 256 * rt + 64 * (NB * wg + b) + 16 * q + g;
#pragma unroll
      for (int j = 0; j < N / 8; ++j)
#pragma unroll
        for (int u = 0; u < 2; ++u)
          if (8 * j + 2 * c + u < nvalid) {
            out[(8 * j + u) * KD + col] = __float2bfloat16(acc[b][4 * j + u] * scale);
            out[(8 * j + u) * KD + col + 8] = __float2bfloat16(acc[b][4 * j + 2 + u] * scale);
          }
    }
  }
}
#endif
#if PF_R8
static_assert(NKT % NSTAGE == 0 && (NKT / 2) % NSTAGE == 0 && PF_PW && !PF_SINGLE,
              "PF_R8: the ring restarts at stage 0 each tile");
template <int N>
__device__ __forceinline__ void ktile8(const GP& p, uint32_t sbase, int u, uint32_t ph, bool release,
                                       float (&acc)[NB][N / 2], uint32_t (&aa)[NB][4][4], int wg, int q, int lane) {
  const int g = lane >> 2;
  const uint32_t st = sbase + u * STAGE;
  PROF_T0(pt0);
#if !(PF_ABL & 16)
  mb_wait(sbase + OFF_BAR + u * 8, ph);
#endif
  PROF_ADD(0, pt0);
  if constexpr (AAB == 1) {
    uint4 cw[NB];
    uint2 sw[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const uint32_t wb = st + BSTAGE + ((NB * wg + b) * 4 + q) * 576;
      cw[b] = lds128(wb + lane * 16);
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(sw[b].x), "=r"(sw[b].y) : "r"(wb + 512 + g * 8));
    }
    PROF_T0(pt1);
    wg_wait<0>();
    PROF_ADD(1, pt1);
    if (release) mb_arrive_lane0(sbase + OFF_BAR + (NSTAGE + (u + NSTAGE - 1) % NSTAGE) * 8, lane);
#pragma unroll
    for (int b = 0; b < NB; ++b)
#pragma unroll
      for (int s = 0; s < 4; ++s) dq_step((&cw[b].x)[s], s < 2 ? sw[b].x : sw[b].y, s & 1, p.m16, p.m64, aa[b][s]);
    const uint32_t dlo = desc_lo(st);
    wg_fence();
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
      for (int b = 0; b < NB; ++b) wgmma_n<N>(acc[b], aa[b][s], desc_of(dlo + 2 * s), 1);
    wg_commit();
    return;
  }
  PROF_T0(pt7);
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    const uint32_t wb = st + BSTAGE + ((NB * wg + b) * 4 + q) * 576;
#if PF_ABL & 8
    const uint4 cw = make_uint4(wb * 0x9E3779B1u, wb ^ 0x5bd1e995u, wb + lane, wb * lane);
    const uint2 sw = make_uint2(0x30303030u ^ (wb & 0x0f0f0f0fu), 0x30303030u ^ (lane * 0x01010101u));
#else
    const uint4 cw = lds128(wb + lane * 16);
    uint2 sw;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(sw.x), "=r"(sw.y) : "r"(wb + 512 + g * 8));
#endif
#pragma unroll
    for (int s = 0; s < 4; ++s) {
#if PF_ABL & 1
      aa[b][s][0] = (&cw.x)[s]; aa[b][s][1] = sw.x; aa[b][s][2] = sw.y; aa[b][s][3] = (&cw.x)[s] ^ sw.x;
#else
      dq_step((&cw.x)[s], s < 2 ? sw.x : sw.y, s & 1, p.m16, p.m64, aa[b][s]);
#endif
    }
  }
  PROF_ADD(7, pt7);
  PROF_T0(pt8);
  const uint32_t dlo = desc_lo(st);
  if (pp_of<N>()) bar_sync(3 + wg, 256);
#if !(PF_ABL & 512)
  wg_fence();
#endif
#pragma unroll
  for (int s = 0; s < 4; ++s)
#pragma unroll
    for (int b = 0; b < NB; ++b) {
#if PF_ABL & 2
      asm volatile("" ::"r"(aa[b][s][0]), "r"(aa[b][s][1]), "r"(aa[b][s][2]), "r"(aa[b][s][3]), "l"(desc_of(dlo + 2 * s)));
#else
      wgmma_n<N>(acc[b], aa[b][s], desc_of(dlo + 2 * s), 1);
#endif
    }
#if !(PF_ABL & 512)
  wg_commit();
#endif
  if (pp_of<N>()) bar_arrive(4 - wg, 256);
  PROF_ADD(8, pt8);
  PROF_T0(pt1);
#if !(PF_ABL & 512)
  wg_wait<1>();
#endif
  PROF_ADD(1, pt1);
#if PF_PROF
  if (lane == 0) pf_prof_s[threadIdx.x >> 5][5] += 1;
#endif
#if !(PF_ABL & 16)
  if (release) mb_arrive_lane0(sbase + OFF_BAR + (NSTAGE + (u + NSTAGE - 1) % NSTAGE) * 8, lane);
#endif
}
template <int N>
__device__ __forceinline__ void ktile16(const GP& p, uint32_t sbase, int u, uint32_t ph, bool release,
                                        float (&acc)[NB][N / 2], uint32_t (&aa)[2][NB][4][4], int wg, int q,
                                        int lane, int hp = 0) {
  const int g = lane >> 2;
  const uint32_t st = sbase + u * STAGE;
  PROF_T0(pt0);
  if (hp == 0) mb_wait(sbase + OFF_BAR + u * 8, ph);
  PROF_ADD(0, pt0);
  PROF_T0(pt7);
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const uint32_t wb = st + DBL_W + (2 * hp + h) * WCHUNK + ((NB * wg + b) * 4 + q) * 576;
      const uint4 cw = lds128(wb + lane * 16);
      uint2 sw;
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(sw.x), "=r"(sw.y) : "r"(wb + 512 + g * 8));
#pragma unroll
      for (int s = 0; s < 4; ++s) {
#if PF_ABL & 1
        aa[h][b][s][0] = (&cw.x)[s]; aa[h][b][s][1] = sw.x; aa[h][b][s][2] = sw.y; aa[h][b][s][3] = (&cw.x)[s] ^ sw.x;
#else
        dq_step((&cw.x)[s], s < 2 ? sw.x : sw.y, s & 1, p.m16, p.m64, aa[h][b][s]);
#endif
      }
    }
  PROF_ADD(7, pt7);
  PROF_T0(pt8);
  if (PINGPONG) bar_sync(3 + wg, 256);
  wg_fence();
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t dlo = desc_lo(st + (2 * hp + h) * DBL_B);
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
      for (int b = 0; b < NB; ++b) {
#if PF_ABL & 2
        asm volatile("" ::"r"(aa[h][b][s][0]), "r"(aa[h][b][s][1]), "r"(aa[h][b][s][2]), "r"(aa[h][b][s][3]), "l"(desc_of(dlo + 2 * s)));
#else
        wgmma_n<N>(acc[b], aa[h][b][s], desc_of(dlo + 2 * s), 1);
#endif
      }
  }
  wg_commit();
  if (PINGPONG) bar_arrive(4 - wg, 256);
  PROF_ADD(8, pt8);
  PROF_T0(pt1);
  wg_wait<1>();
  PROF_ADD(1, pt1);
#if PF_PROF
  if (lane == 0) pf_prof_s[threadIdx.x >> 5][5] += 2;
#endif
  if (release) mb_arrive_lane0(sbase + OFF_BAR + (NSTAGE + (u + NSTAGE - 1) % NSTAGE) * 8, lane);
}
#if PF_PDL
__device__ __forceinline__ void pdl_count(const GP& p, Loader& ld, int lane) {
  __threadfence();
  __syncwarp();
#if PF_SPLIT
  if (lane == 0) atomicAdd(&p.done13[ld.pend], 4 / NCW);
#else
  if (lane == 0) atomicAdd(&pf_done13[ld.pend], 1);
#endif
  ld.pend = -1;
}
#endif
template <int N>
__device__ __forceinline__ void consume_tile(const GP& p, const Tab& tb, uint8_t* smem, Ring& rg, Loader& ld,
                                             bool producer, int e, int rt, int row0, int nvalid, int wg, int q,
                                             int lane) {
  float acc[NB][N / 2];
#pragma unroll
  for (int b = 0; b < NB; ++b)
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[b][i] = 0.f;
  const int g = lane >> 2, c = lane & 3;
  const uint32_t sbase = smem_u32(smem);
  if constexpr (N <= PF_MSYNC) {
    const int lrow = (lane & 7) + ((lane >> 4) << 3), lchunk = (lane >> 3) & 1;
#pragma unroll 1
    for (int kt = 0; kt < NKT; ++kt) {
#if PF_PDL
      if (kt == 8 && ld.pend >= 0) pdl_count(p, ld, lane);
#endif
      const int u = kt % NSTAGE;
      const uint32_t st = sbase + u * STAGE;
      mb_wait(sbase + OFF_BAR + u * 8, (kt / NSTAGE) & 1);
      uint32_t aa[NB][4][4];
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        const uint32_t wb = st + BSTAGE + ((NB * wg + b) * 4 + q) * 576;
        const uint4 cw = lds128(wb + lane * 16);
        uint2 sw;
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(sw.x), "=r"(sw.y) : "r"(wb + 512 + g * 8));
#pragma unroll
        for (int s = 0; s < 4; ++s) dq_step((&cw.x)[s], s < 2 ? sw.x : sw.y, s & 1, p.m16, p.m64, aa[b][s]);
      }
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        uint32_t bf[N / 16][4];
#pragma unroll
        for (int j = 0; j < N / 16; ++j) {
          const int row = 16 * j + lrow, chunk = 2 * s + lchunk;
          ldsm4(st + row * 128 + ((chunk ^ (row & 7)) << 4), bf[j]);
        }
#pragma unroll
        for (int b = 0; b < NB; ++b)
#pragma unroll
          for (int j = 0; j < N / 8; ++j)
            mma16816(&acc[b][4 * j], aa[b][s], bf[j >> 1][(j & 1) * 2], bf[j >> 1][(j & 1) * 2 + 1]);
      }
      mb_arrive_lane0(sbase + OFF_BAR + (NSTAGE + u) * 8, lane);
    }
    epilogue_direct<N>(p, acc, e, rt, row0, nvalid, wg, q, lane);
#if PF_PDL
    if (p.pdl && p.swiglu) ld.pend = e;
#endif
    return;
  }
  if constexpr (N <= 16 * PF_DBL) {
    uint32_t aa[2][2][NB][4][4];
#pragma unroll 1
    for (int i = 0; i < NKT / PF_DK; i += NSTAGE) {
#if PF_PDL
      if (i == NSTAGE && ld.pend >= 0) pdl_count(p, ld, lane);
#endif
      const uint32_t ph = (i / NSTAGE) & 1;
#pragma unroll
      for (int u = 0; u < NSTAGE; ++u)
#pragma unroll
        for (int hp = 0; hp < PF_DK / 2; ++hp)
          ktile16<N>(p, sbase, u, ph, hp == 0 && (u > 0 || i > 0), acc, aa[(u * (PF_DK / 2) + hp) & 1], wg, q, lane, hp);
    }
  } else {
  uint32_t aa[AAB][NB][4][4];
#ifndef PF_R8U
#define PF_R8U NSTAGE
#endif
  constexpr int UN = PF_R8U;
  static_assert(NSTAGE % UN == 0 && UN % 2 == 0, "unroll");
#pragma unroll 1
  for (int kt = 0; kt < NKT; kt += UN) {
#if PF_PDL
    if (kt == 8 && ld.pend >= 0) pdl_count(p, ld, lane);
#endif
    const uint32_t ph = (kt / NSTAGE) & 1;
    const int s0 = kt % NSTAGE;
#pragma unroll
    for (int u = 0; u < UN; ++u) ktile8<N>(p, sbase, s0 + u, ph, u > 0 || kt > 0, acc, aa[u % AAB], wg, q, lane);
  }
  }
  PROF_T0(pt1);
  wg_wait<0>();
#pragma unroll
  for (int b = 0; b < NB; ++b) fence_regs(acc[b]);
  PROF_ADD(1, pt1);
#if !(PF_ABL & 16)
  mb_arrive_lane0(sbase + OFF_BAR + (2 * NSTAGE - 1) * 8, lane);
#endif
  PROF_T0(pt3);
  constexpr bool STAG = PF_STAG && N >= PF_STAGMIN;
  if (STAG && wg == 1) bar_sync(5, 256);
#if PF_ABL & 64
  if (nvalid < 0) epilogue_direct<N>(p, acc, e, rt, row0, nvalid, wg, q, lane);
#else
  epilogue_direct<N>(p, acc, e, rt, row0, nvalid, wg, q, lane);
#endif
  if (STAG && wg == 0) bar_arrive(5, 256);
#if PF_PDL
#if PF_PTT
  if (p.waitprev == 2) {
    __threadfence();
    __syncwarp();
    if (lane == 0) atomicAdd(&p.done13[4095], 4 / NCW);
  }
#endif
  if (p.pdl && p.swiglu) ld.pend = PF_PTT ? e * 128 + (row0 - tb.off[e]) / TNMAX : e;
#endif
  PROF_ADD(3, pt3);
}
#else
static_assert(PF_DBL == 0, "PF_DBL needs PF_R8");
template <int N>
__device__ __forceinline__ void consume_tile(const GP& p, const Tab& tb, uint8_t* smem, Ring& rg, Loader& ld,
                                             bool producer, int e, int rt, int row0, int nvalid, int wg, int q,
                                             int lane) {
  float acc[NB][N / 2];
#pragma unroll
  for (int b = 0; b < NB; ++b)
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[b][i] = 0.f;
  const int g = lane >> 2, c = lane & 3;
  const uint32_t sbase = smem_u32(smem);
  uint32_t aa[SINGLE ? 1 : 2][NB][4][4];
#pragma unroll 1
  for (int kt = 0; kt < NKT; kt += 2) {
    ktile<N>(p, tb, sbase, rg, kt, ld, producer, acc, aa[0], wg, q, lane);
    ring_next(rg, sbase);
    ktile<N>(p, tb, sbase, rg, kt + 1, ld, producer, acc, aa[SINGLE ? 0 : 1], wg, q, lane);
    ring_next(rg, sbase);
  }
  PROF_T0(pt3);
  wg_wait<0>();
#pragma unroll
  for (int b = 0; b < NB; ++b) fence_regs(acc[b]);
  __syncwarp();
#if !(PF_ABL & 16)
  if (lane == 0) mb_arrive(rg.prev_fb + NSTAGE * 8);
#endif
  if (producer) loader_issue(p, tb, ld, sbase, rg.i + NSTAGE - 2);
#if PF_EDIR
  epilogue_direct<N>(p, acc, e, rt, row0, nvalid, wg, q, lane);
  return;
#endif
  const float scale = p.gs[e] * 4.611686018427388e18f;
  const int tid = q * 32 + lane;
  bar_sync(1 + wg, 128);
  const uint32_t obs = sbase + OFF_OUT + NB * wg * OUTBUF;
  if (p.swiglu) {
    const uint32_t ob0 = obs + (2 * c) * 64 + (q ^ c) * 16 + g * 2;
#pragma unroll
    for (int b = 0; b < NB; ++b)
#pragma unroll
      for (int j = 0; j < N / 8; ++j)
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const float gt = acc[b][4 * j + u] * scale, up = acc[b][4 * j + 2 + u] * scale;
          sts16(ob0 + b * OUTBUF + (8 * j + u) * 64, silu(gt) * up);
        }
    bar_sync(1 + wg, 128);
    const int col0 = 128 * rt + 32 * NB * wg;
#pragma unroll 1
    for (int ch = tid; ch < N * 4 * NB; ch += 128) {
      const int r = ch / (4 * NB), part = ch % (4 * NB), b = part >> 2;
      if (r < nvalid)
        *reinterpret_cast<uint4*>(p.out + (size_t)(row0 + r) * KD + col0 + part * 8) =
            lds128(obs + b * OUTBUF + r * 64 + (((part & 3) ^ ((r >> 1) & 3)) << 4));
    }
  } else {
    const uint32_t ob0 = obs + (2 * c) * 128 + ((2 * q) ^ c) * 16 + g * 2;
    const uint32_t ob1 = obs + (2 * c) * 128 + ((2 * q + 1) ^ c) * 16 + g * 2;
#pragma unroll
    for (int b = 0; b < NB; ++b)
#pragma unroll
      for (int j = 0; j < N / 8; ++j)
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          sts16(ob0 + b * OUTBUF + (8 * j + u) * 128, acc[b][4 * j + u] * scale);
          sts16(ob1 + b * OUTBUF + (8 * j + u) * 128, acc[b][4 * j + 2 + u] * scale);
        }
    bar_sync(1 + wg, 128);
    const int col0 = 256 * rt + 64 * NB * wg;
#pragma unroll 1
    for (int ch = tid; ch < N * 8 * NB; ch += 128) {
      const int r = ch / (8 * NB), part = ch % (8 * NB), b = part >> 3;
      if (r < nvalid)
        *reinterpret_cast<uint4*>(p.out + (size_t)(row0 + r) * KD + col0 + part * 8) =
            lds128(obs + b * OUTBUF + r * 128 + (((part & 7) ^ ((r >> 1) & 3)) << 4));
    }
  }
  PROF_ADD(3, pt3);
}
#endif
template <int K>
__device__ __forceinline__ void run_class(const GP& p, const Tab& tb, uint8_t* smem, Ring& it, Loader& ld, bool producer,
                                          int wg, int q, int lane) {
  if constexpr (K < NCLASS && K >= PF_KMIN) {
    constexpr int N = TNMAX - 16 * K;
#if PF_DYN
    const uint32_t sbase = smem_u32(smem);
    const volatile int* rec = const_cast<const volatile int*>(tb.rec);
#pragma unroll 1
    for (;;) {
      mb_wait(sbase + OFF_BAR, 0);
      if (rec[0] != K) break;
      const int e = rec[1], rt = rec[2], row0 = rec[3], nvalid = rec[4];
#if PF_PROF
      unsigned long long tl0;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tl0));
#endif
      consume_tile<N>(p, tb, smem, it, ld, producer, e, rt, row0, nvalid, wg, q, lane);
#if PF_PROF
      if (threadIdx.x == 0) {
        unsigned long long tl1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tl1));
        const int slot = atomicAdd(&pf_tln[p.swiglu], 1);
        if (slot < 4096) {
          pf_tl[p.swiglu][slot][0] = tl0;
          pf_tl[p.swiglu][slot][1] = tl1;
          pf_tl[p.swiglu][slot][2] = (static_cast<unsigned long long>(N) << 32) | (e << 16) | blockIdx.x;
        }
      }
#endif
    }
#else
    const int s1 = tb.S[K + 1];
#pragma unroll 1
    for (int j = first_tile(tb.S[K]); j < s1; j += gridDim.x) {
      const TileInfo ti = decode_tile(tb, K, j - tb.S[K]);
      consume_tile<N>(p, tb, smem, it, ld, producer, ti.e, ti.rt, ti.row0, ti.nvalid, wg, q, lane);
    }
#endif
    if (pp_of<N>() && (N == 16 || !pp_of<N - 16>()) && wg == 0) bar_sync(3, 256);
  }
}
template <int K>
__device__ __forceinline__ void consume_any(int k, const GP& p, const Tab& tb, uint8_t* smem, Ring& it, Loader& ld,
                                            bool producer, int e, int rt, int row0, int nvalid, int wg, int q,
                                            int lane) {
  if constexpr (K < NCLASS) {
    if (k == K) consume_tile<TNMAX - 16 * K>(p, tb, smem, it, ld, producer, e, rt, row0, nvalid, wg, q, lane);
    else consume_any<K + 1>(k, p, tb, smem, it, ld, producer, e, rt, row0, nvalid, wg, q, lane);
  }
}
__global__ void PF_GEMM_BOUNDS moe_gemm_kernel(const __grid_constant__ GP p) {
  if (p.gdw) GDW_WAIT();
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  Tab& tb = *reinterpret_cast<Tab*>(smem + OFF_TAB);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t sbase = smem_u32(smem);
#if PF_PROF
  if (lane < 12) pf_prof_s[warp][lane] = 0;
  PROF_T0(pt4);
  unsigned long long gt0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt0));
  if (tid == 0) pf_cta[p.swiglu][0][blockIdx.x] = gt0;
#endif
  if (warp == 0) {
    const int cn = p.cnt[lane];
    const int full = cn / TNMAX, rem = cn - full * TNMAX;
    const int rk = rem > 0 ? (TNMAX - ((rem + 15) & ~15)) / 16 : -1;
    const int n0 = full + (rk == 0 ? 1 : 0);
    int incl_r = cn;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int vr = __shfl_up_sync(FULL, incl_r, o);
      if (lane >= o) incl_r += vr;
    }
    tb.off[lane] = incl_r - cn;
    tb.cnt[lane] = cn;
    tb.full[lane] = full;
    tb.n0[lane] = n0 > 0 ? n0 : 1;
    if (lane == 0) {
      tb.rpe = p.rt_per_e;
      tb.g = p.swiglu;
    }
    int base = 0;
#if PF_REORD
    const int key = rk < 0 ? 0 : rk;
    int pos = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int kj = __shfl_sync(FULL, key, j);
      pos += (kj < key || (kj == key && j < lane)) ? 1 : 0;
    }
    tb.perm[pos] = lane;
    __syncwarp();
    const int me = tb.perm[lane];
    const int n0p = __shfl_sync(FULL, n0, me), rkp = __shfl_sync(FULL, rk, me);
#else
    const int n0p = n0, rkp = rk;
#endif
#pragma unroll 1
    for (int k = 0; k < NCLASS; ++k) {
      const int nt = (k == 0 ? n0p : (rkp == k ? 1 : 0)) * p.rt_per_e;
      int incl = nt;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(FULL, incl, o);
        if (lane >= o) incl += v;
      }
      tb.start[k][lane] = incl - nt;
      const int tot = __shfl_sync(FULL, incl, 31);
      if (lane == 0) {
        tb.start[k][NLOC] = tot;
        tb.S[k] = base;
      }
      base += tot;
    }
    if (lane == 0) {
      tb.S[NCLASS] = base;
      for (int s = 0; s < NSTAGE; ++s) {
        mb_init(sbase + OFF_BAR + s * 8, 1);
        mb_init(sbase + OFF_BAR + (NSTAGE + s) * 8, 4 * NCW);
      }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
  }
  __syncthreads();
#if PF_PDL
#if PF_SPLIT
  if (p.pdl) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#else
  if (p.pdl && p.swiglu) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
#endif
  Loader ld;
  ld.k = 0;
  ld.pend = -1;
#if PF_DYN
  ld.j = 0;
#else
  ld.j = first_tile(0);
#endif
  ld.kt = 0;
  ld.L = 0;
#if PF_PW
  constexpr bool producer = false;
  if (warp >= 4 * NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(PF_PREG) : "memory");
    if (warp == 4 * NCW && lane == 0) {
#if PF_DYN
      ld.j = DYN_TAKE();
#endif
      loader_seek(tb, ld);
#if !(PF_ABL & 16)
      while (ld.k < NCLASS) loader_issue(p, tb, ld, sbase, 1 << 30);
#endif
#if PF_DYN
      if (ld.L >= NSTAGE) mb_wait(sbase + OFF_BAR + NSTAGE * 8, ((ld.L / NSTAGE) - 1) & 1);
      *const_cast<volatile int*>(tb.rec) = NCLASS;
      mb_arrive(sbase + OFF_BAR);
      if (atomicAdd(&pf_sched[tb.g][1], 1) == (int)gridDim.x - 1) {
        pf_sched[tb.g][0] = 0;
        pf_sched[tb.g][1] = 0;
#if PF_PDL
        if (p.pdl && !p.swiglu && !PF_SPLIT)
          for (int e = 0; e < NLOC; ++e) pf_done13[e] = 0;
#endif
      }
#endif
    }
#if PF_PROF
    PROF_ADD(4, pt4);
    __syncwarp();
    if (lane < 12) atomicAdd(&pf_prof[warp][lane], pf_prof_s[warp][lane]);
#endif
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(PF_CREG) : "memory");
  if (pp_of<TNMAX>() && warp >= 4) bar_arrive(3, 256);
  if (false) {
#else
  const bool producer = tid == 0;
  if (producer) {
#endif
    loader_seek(tb, ld);
#if PF_L2PD
    ld.pf = ld;
    for (int s = 0; s < PF_L2PD; ++s) l2_prefetch(p, tb, ld.pf);
#endif
    for (int s = 0; s < NSTAGE; ++s) loader_issue(p, tb, ld, sbase, NSTAGE - 1);
  }
  const int wg = warp >> 2, q = warp & 3;
  Ring it;
  ring_init(it, sbase);
#if PF_ANY
  {
    const volatile int* rec = const_cast<const volatile int*>(tb.rec);
#pragma unroll 1
    for (;;) {
      mb_wait(sbase + OFF_BAR, 0);
      const int k = rec[0];
      if (k >= NCLASS) break;
      consume_any<0>(k, p, tb, smem, it, ld, producer, rec[1], rec[2], rec[3], rec[4], wg, q, lane);
    }
  }
#else
  run_class<0>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<1>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<2>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<3>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<4>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<5>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<6>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<7>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<8>(p, tb, smem, it, ld, producer, wg, q, lane);
#endif
#if PF_PDL
  if (ld.pend >= 0) pdl_count(p, ld, lane);
#endif
#if PF_SPLIT
  if (p.waitprev == 1 && threadIdx.x == 0) asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if PF_PTT
  if (p.waitprev == 3 && threadIdx.x == 0) {
    const int need = 16 * tb.S[PF_KSPLIT];
    int done;
    for (;;) {
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(done) : "l"(p.done13 + 4095) : "memory");
      if (done >= need) break;
      __nanosleep(500);
    }
  }
#endif
#endif
#if PF_PROF
  PROF_ADD(4, pt4);
  unsigned long long gt1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt1));
  if (lane == 0) pf_prof_s[warp][6] += gt1 - gt0;
  if (lane == 0 && q == 0) atomicMax(&pf_cta[p.swiglu][1][blockIdx.x], gt1);
  __syncwarp();
  if (lane < 12) atomicAdd(&pf_prof[warp][lane], pf_prof_s[warp][lane]);
#endif
}
__global__ void route_kernel(const float* __restrict__ logits, int ld, const float* __restrict__ bias, int T,
                             const int* __restrict__ local_start_p,
                             float mult, int* __restrict__ ids, float* __restrict__ tw, int* __restrict__ slot,
                             int* __restrict__ cnt) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (warp >= T) return;
  const float* lg = logits + (size_t)warp * ld;
  const int local_start = *local_start_p;
  float sc[8], bs[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int ex = lane + 32 * i;
    const float l = lg[ex] + lg[256 + ex];
    sc[i] = 1.f / (1.f + __expf(-l * mult));
    bs[i] = sc[i] + bias[ex];
  }
  int my_id = 0;
  float my_s = 0.f, sum = 0.f;
#pragma unroll 1
  for (int k = 0; k < 8; ++k) {
    float bv = -INFINITY;
    int bi = 1 << 30;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      if (bs[i] > bv) bv = bs[i], bi = lane + 32 * i;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
      const float ov = __shfl_xor_sync(FULL, bv, o);
      const int oi = __shfl_xor_sync(FULL, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      if (lane + 32 * i == bi) s = sc[i], bs[i] = -INFINITY;
    s = __shfl_sync(FULL, s, bi & 31);
    sum += s;
    if (lane == k) my_id = bi, my_s = s;
  }
  if (lane < 8) {
    ids[warp * 8 + lane] = my_id;
    tw[warp * 8 + lane] = my_s / (sum + 1e-15f);
    const int le = (my_id - local_start) & 255;
    int v = -1;
    if (le < NLOC) v = (le << 24) | atomicAdd(&cnt[le], 1);
    slot[warp * 8 + lane] = v;
  }
}
__device__ __forceinline__ float block_sum256(float v, float* red) {
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) t += red[i];
  return t;
}
__device__ __forceinline__ void load16(const __nv_bfloat16* p, float (&x)[16]) {
  const uint4 a = __ldcs(reinterpret_cast<const uint4*>(p)), b = __ldcs(reinterpret_cast<const uint4*>(p + 8));
  const uint32_t u[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    x[2 * i] = __uint_as_float(u[i] << 16);
    x[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
  }
}
__device__ __forceinline__ void expert_offsets(const int* __restrict__ cnt, int* off) {
  const int tid = threadIdx.x;
  if (tid < 32) {
    const int cn = cnt[tid];
    int incl = cn;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(FULL, incl, o);
      if (tid >= o) incl += v;
    }
    off[tid] = incl - cn;
  }
}
__device__ __forceinline__ void load_gain16(const float* __restrict__ gain, float (&g)[16]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 v = *reinterpret_cast<const float4*>(gain + 4 * i);
    g[4 * i] = v.x, g[4 * i + 1] = v.y, g[4 * i + 2] = v.z, g[4 * i + 3] = v.w;
  }
}
template <bool F32>
__global__ void __launch_bounds__(256) norm_scatter_kernel(const void* __restrict__ pin, int ld,
                                                           const float* __restrict__ gain, int* __restrict__ slot,
                                                           const int* __restrict__ cnt, __nv_bfloat16* __restrict__ xs) {
  __shared__ float red[8];
  __shared__ int off[NLOC];
  const int t = blockIdx.x, tid = threadIdx.x;
  const int4 sa = *reinterpret_cast<const int4*>(slot + t * 8), sb = *reinterpret_cast<const int4*>(slot + t * 8 + 4);
  const int sv[8] = {sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w};
  float x[16], g[16];
  if (F32) {
    const float4* q = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(pin) + (size_t)t * ld + tid * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 v = __ldcs(q + i);
      x[4 * i] = v.x, x[4 * i + 1] = v.y, x[4 * i + 2] = v.z, x[4 * i + 3] = v.w;
    }
  } else
    load16(reinterpret_cast<const __nv_bfloat16*>(pin) + (size_t)t * ld + tid * 16, x);
  load_gain16(gain + tid * 16, g);
  expert_offsets(cnt, off);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
  ss = block_sum256(ss, red);
  const float r = rsqrtf(ss * (1.f / KD) + 1e-5f);
  uint32_t o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = pack_bf2(x[2 * i] * r * g[2 * i], x[2 * i + 1] * r * g[2 * i + 1]);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int v = sv[k];
    if (v < 0) continue;
    const int row = off[v >> 24] + (v & 0xffffff);
    if (tid == 0) slot[t * 8 + k] = row;
    uint4* d = reinterpret_cast<uint4*>(xs + (size_t)row * KD + tid * 16);
    d[0] = make_uint4(o[0], o[1], o[2], o[3]);
    d[1] = make_uint4(o[4], o[5], o[6], o[7]);
  }
}
__global__ void __launch_bounds__(256, 4) combine_kernel(const __nv_bfloat16* __restrict__ y, const float* __restrict__ gain,
                                                         const int* __restrict__ rows, const float* __restrict__ tw,
                                                         __nv_bfloat16* __restrict__ out) {
  __shared__ float2 red[2][8];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int4 sa = *reinterpret_cast<const int4*>(rows + t * 8), sb = *reinterpret_cast<const int4*>(rows + t * 8 + 4);
  const int sv[8] = {sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w};
  float g[16], acc[16];
  load_gain16(gain + tid * 16, g);
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; k += 2) {
    if (sv[k] < 0 && sv[k + 1] < 0) continue;
    uint32_t u[2][8];
    float ss[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int v = sv[k + h];
      if (v >= 0) {
        const uint4* q = reinterpret_cast<const uint4*>(y + (size_t)v * KD + tid * 16);
        const uint4 a = __ldcs(q), b = __ldcs(q + 1);
        u[h][0] = a.x, u[h][1] = a.y, u[h][2] = a.z, u[h][3] = a.w;
        u[h][4] = b.x, u[h][5] = b.y, u[h][6] = b.z, u[h][7] = b.w;
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) u[h][i] = 0u;
      }
      float a = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float x0 = __uint_as_float(u[h][i] << 16) * g[2 * i];
        const float x1 = __uint_as_float(u[h][i] & 0xffff0000u) * g[2 * i + 1];
        a += x0 * x0;
        a += x1 * x1;
      }
      ss[h] = a;
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
      ss[0] += __shfl_xor_sync(FULL, ss[0], o);
      ss[1] += __shfl_xor_sync(FULL, ss[1], o);
    }
    float2* rb = red[(k >> 1) & 1];
    if (lane == 0) rb[warp] = make_float2(ss[0], ss[1]);
    __syncthreads();
    float t0 = 0.f, t1 = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float2 r = rb[w];
      t0 += r.x;
      t1 += r.y;
    }
    const float w0 = tw[t * 8 + k] * rsqrtf(t0 * (1.f / KD) + 1e-8f);
    const float w1 = tw[t * 8 + k + 1] * rsqrtf(t1 * (1.f / KD) + 1e-8f);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (sv[k] >= 0) {
        acc[2 * i] += w0 * (__uint_as_float(u[0][i] << 16) * g[2 * i]);
        acc[2 * i + 1] += w0 * (__uint_as_float(u[0][i] & 0xffff0000u) * g[2 * i + 1]);
      }
      if (sv[k + 1] >= 0) {
        acc[2 * i] += w1 * (__uint_as_float(u[1][i] << 16) * g[2 * i]);
        acc[2 * i + 1] += w1 * (__uint_as_float(u[1][i] & 0xffff0000u) * g[2 * i + 1]);
      }
    }
  }
  uint32_t o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = pack_bf2(acc[2 * i], acc[2 * i + 1]);
  uint4* d = reinterpret_cast<uint4*>(out + (size_t)t * KD + tid * 16);
  d[0] = make_uint4(o[0], o[1], o[2], o[3]);
  d[1] = make_uint4(o[4], o[5], o[6], o[7]);
}
}
#ifndef PF_NO_HOST
namespace hpfb {
static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static void make_map_s(CUtensorMap* m, void* base, int64_t rows, int box_rows) {
  if (!g_encode) {
    cudaDriverEntryPointQueryResult qr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_encode, cudaEnableDefault, &qr);
    TORCH_CHECK(g_encode != nullptr, "cuTensorMapEncodeTiled not found");
  }
  cuuint64_t dims[2] = {(cuuint64_t)pfb::KD, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)pfb::KD * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_encode(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
}
static pfb::GP fill_gp(torch::Tensor xs, torch::Tensor w, torch::Tensor gs, torch::Tensor cnt, torch::Tensor out,
                      int64_t rt_per_e, int64_t swiglu, int pdl) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(pfb::moe_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, pfb::GEMM_SMEM);
    attr = true;
  }
  pfb::GP p;
  for (int i = 0; i < pfb::NCLASS; ++i) make_map_s(&p.maps[i], xs.data_ptr(), xs.size(0), 16 * (i + 1));
  p.w = w.data_ptr<uint8_t>();
  p.gs = gs.data_ptr<float>();
  p.cnt = cnt.data_ptr<int>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.rt_per_e = (int)rt_per_e;
  p.swiglu = (int)swiglu;
  p.m16 = 16;
  p.m64 = 64;
  p.pdl = pdl;
  p.done13 = nullptr;
  p.waitprev = 0;
  return p;
}

}
#endif
#undef DYN_TAKE
#undef PDL_MAX_T
#undef PF_AA1
#undef PF_ABL
#undef PF_ANY
#undef PF_CREG
#undef PF_DBL
#undef PF_DK
#undef PF_DQ
#undef PF_DYN
#undef PF_EALIAS
#undef PF_EDIR
#undef PF_EMOV
#undef PF_GEMM_BOUNDS
#undef PF_KMIN
#undef PF_KSPLIT
#undef PF_L2PD
#undef PF_MIX
#undef PF_MSYNC
#undef PF_NCW
#undef PF_NSTAGE
#undef PF_PDL
#undef PF_PP
#undef PF_PPMIN
#undef PF_PREG
#undef PF_PROF
#undef PF_PTT
#undef PF_PW
#undef PF_R8
#undef PF_R8U
#undef PF_REORD
#undef PF_RTIN
#undef PF_SINGLE
#undef PF_SPLIT
#undef PF_STAG
#undef PF_STAGEPAD
#undef PF_STAGMIN
#undef PF_TANH
#undef PF_TN
#undef PROF_ADD
#undef PROF_T0
#define PF_SPLIT 1
#define PF_ABL 256
#define PF_NCW 4
#define PF_KSPLIT 7
#define PF_KMIN 7
#define PF_DBL 2
#define PF_DK 4
#define PF_NSTAGE 4
#define PF_STAGEPAD 25600
#define PF_PTT 1
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cudaTypedefs.h>
#include <stdint.h>
namespace pfs {
constexpr int KD = 4096;
constexpr int NKT = KD / 64;
#ifndef PF_NCW
#define PF_NCW 2
#endif
constexpr int NCW = PF_NCW;
constexpr int NB = 4 / NCW;
#ifndef PF_TN
#define PF_TN 144
#endif
constexpr int TNMAX = PF_TN;
constexpr int NCLASS = TNMAX / 16;
constexpr int BSTAGE = TNMAX * 128;
constexpr int WCHUNK = 9216;
#ifndef PF_STAGEPAD
#define PF_STAGEPAD 0
#endif
constexpr int STAGE = (BSTAGE + WCHUNK + 1023) / 1024 * 1024 + PF_STAGEPAD;
#ifndef PF_DBL
#define PF_DBL 0
#endif
constexpr int DBL_B = (16 * PF_DBL * 128 + 1023) / 1024 * 1024;
#ifndef PF_DK
#define PF_DK 2
#endif
constexpr int DBL_W = PF_DK * DBL_B;
static_assert(PF_DBL == 0 || DBL_W + PF_DK * WCHUNK <= STAGE, "PF_DBL: PF_DK k-tiles per stage");
static_assert(PF_DK == 2 || PF_DK == 4, "PF_DK");
#ifndef PF_R8
#define PF_R8 1
#endif
#ifndef PF_NSTAGE
#define PF_NSTAGE (PF_R8 ? 8 : 6)
#endif
constexpr int NSTAGE = PF_NSTAGE;
constexpr int OUTBUF = TNMAX * 128;
constexpr int OFF_OUT = NSTAGE * STAGE;
#ifndef PF_EDIR
#define PF_EDIR PF_R8
#endif
constexpr int OFF_BAR = OFF_OUT + (PF_EDIR ? 0 : 4 * OUTBUF);
#ifndef PF_PW
#define PF_PW 1
#endif
constexpr int GEMM_THREADS = 128 * NCW + (PF_PW ? 128 : 0);
#if PF_NCW == 2
#ifndef PF_CREG
#define PF_CREG 240
#endif
#define PF_PREG (504 - 2 * PF_CREG)
#else
#ifndef PF_CREG
#define PF_CREG 112
#endif
#define PF_PREG (480 - 4 * PF_CREG)
#endif
#define PF_GEMM_BOUNDS __launch_bounds__(GEMM_THREADS, 1)
constexpr int OFF_TAB = OFF_BAR + 2 * NSTAGE * 8;
constexpr int NLOC = 32;
constexpr unsigned FULL = 0xffffffffu;
#ifndef PF_SINGLE
#define PF_SINGLE 0
#endif
#ifndef PF_ABL
#define PF_ABL 0
#endif
#ifndef PF_PP
#define PF_PP 1
#endif
#ifndef PF_AA1
#define PF_AA1 0
#endif
constexpr bool PINGPONG = PF_PP && NCW == 2 && !PF_AA1;
#ifndef PF_PPMIN
#define PF_PPMIN 0
#endif
#ifndef PF_MSYNC
#define PF_MSYNC 0
#endif
#ifndef PF_STAG
#define PF_STAG 0
#endif
#ifndef PF_STAGMIN
#define PF_STAGMIN 0
#endif
static_assert(!PF_STAG || (!PF_PP && NCW == 2 && !PF_MSYNC), "PF_STAG: two warpgroups, no ping-pong");
static_assert(PF_MSYNC % 16 == 0 && !(PF_MSYNC && PF_DBL), "PF_MSYNC: whole classes, not with PF_DBL");
template <int N>
__host__ __device__ constexpr bool pp_of() { return PINGPONG && N >= PF_PPMIN && N > PF_MSYNC; }
constexpr int AAB = PF_AA1 ? 1 : 2;
constexpr bool SINGLE = PF_SINGLE;
#ifndef PF_PROF
#define PF_PROF 0
#endif
#if PF_PROF
__shared__ unsigned long long pf_prof_s[16][12];
__device__ unsigned long long pf_prof[16][12];
__device__ unsigned long long pf_cta[2][2][160];
__device__ unsigned long long pf_tl[2][4096][3];
__device__ int pf_tln[2];
#define PROF_T0(v) const long long v = clock64()
#define PROF_ADD(slot, v) do { if ((threadIdx.x & 31) == 0) pf_prof_s[threadIdx.x >> 5][slot] += clock64() - (v); } while (0)
#else
#define PROF_T0(v)
#define PROF_ADD(slot, v)
#endif
struct GP {
  CUtensorMap maps[NCLASS];
  const uint8_t* w;
  const float* gs;
  const int* cnt;
  __nv_bfloat16* out;
  int rt_per_e;
  int swiglu;
  uint32_t m16, m64;
  int* done13;
  int waitprev;
  int gdw;
  int pdl;
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mb_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mb_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred p;\nMB_WAIT_%=:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra MB_WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               ::"r"(dst), "l"(map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}
__device__ __forceinline__ void sts16(uint32_t a, float v) {
  const __nv_bfloat16 h = __float2bfloat16(v);
  asm volatile("st.shared.u16 [%0], %1;\n" ::"r"(a), "h"(*reinterpret_cast<const unsigned short*>(&h)) : "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
template <int N>
__device__ __forceinline__ void fence_regs(float (&r)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
  return static_cast<uint64_t>((saddr & 0x3FFFFu) >> 4) | (1ull << 16) | (static_cast<uint64_t>(1024 >> 4) << 32) |
         (1ull << 62);
}
__device__ __forceinline__ uint32_t rotr(uint32_t x, uint32_t s) { return __funnelshift_r(x, x, s); }
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t prmt0(uint32_t a, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(0u), "r"(sel));
  return d;
}
__device__ __forceinline__ uint32_t bmul2_lo(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 t;\nmov.b32 {l, h}, %2;\nmov.b32 t, {l, l};\nmul.rn.bf16x2 %0, %1, t;\n}\n"
      : "=r"(d) : "r"(a), "r"(s));
  return d;
}
__device__ __forceinline__ uint32_t bmul2_hi(uint32_t a, uint32_t s) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\n.reg .b32 t;\nmov.b32 {l, h}, %2;\nmov.b32 t, {h, h};\nmul.rn.bf16x2 %0, %1, t;\n}\n"
      : "=r"(d) : "r"(a), "r"(s));
  return d;
}
#ifndef PF_DQ
#define PF_DQ 2
#endif
#if PF_DQ == 2
__device__ __forceinline__ void dq_step(uint32_t w, uint32_t swd, int odd, uint32_t m16, uint32_t m64,
                                        uint32_t (&a)[4]) {
  const uint32_t sc = prmt0(swd, odd ? 0x4342u : 0x4140u) * m16 + 0x5C005C00u;
  a[0] = bmul2_lo(w & 0x81C081C0u, sc);
  a[1] = bmul2_hi((w * m16) & 0x81C081C0u, sc);
  a[2] = bmul2_lo(rotr(w, 6) & 0x81C081C0u, sc);
  a[3] = bmul2_hi(((w * m64) & 0x80C080C0u) | ((w >> 2) & 0x01000100u), sc);
}
#else
__device__ __forceinline__ void dq_step(uint32_t w, uint32_t swd, int odd, uint32_t, uint32_t, uint32_t (&a)[4]) {
  const uint32_t sc = prmt0(swd, odd ? 0x4342u : 0x4140u) * 16u + 0x5C005C00u;
  a[0] = bmul2_lo(w & 0x81C081C0u, sc);
  a[1] = bmul2_hi(rotr(w, 4) & 0x81C081C0u, sc);
  a[2] = bmul2_lo(rotr(w, 10) & 0x81C081C0u, sc);
  a[3] = bmul2_hi((rotr(w, 14) & 0x00400040u) | (rotr(w, 6) & 0x81808180u), sc);
}
#endif
template <int N> __device__ __forceinline__ void wgmma_n(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t desc, int sd);
template <> __device__ __forceinline__ void wgmma_n<16>(float (&d)[8], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<32>(float (&d)[16], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<48>(float (&d)[24], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<64>(float (&d)[32], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<80>(float (&d)[40], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %45, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<96>(float (&d)[48], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<112>(float (&d)[56], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %61, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, {%56, %57, %58, %59}, %60, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<128>(float (&d)[64], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<144>(float (&d)[72], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %77, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, {%72, %73, %74, %75}, %76, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<160>(float (&d)[80], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %85, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n160k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79}, {%80, %81, %82, %83}, %84, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<176>(float (&d)[88], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %93, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87}, {%88, %89, %90, %91}, %92, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<192>(float (&d)[96], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<208>(float (&d)[104], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %109, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n208k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103}, {%104, %105, %106, %107}, %108, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<224>(float (&d)[112], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %117, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n224k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111}, {%112, %113, %114, %115}, %116, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<240>(float (&d)[120], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %125, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n240k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119}, {%120, %121, %122, %123}, %124, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
template <> __device__ __forceinline__ void wgmma_n<256>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc, int sd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(sd));
}
#ifndef PF_TANH
#define PF_TANH 0
#endif
#if PF_TANH
__device__ __forceinline__ float silu(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return x * fmaf(0.5f, t, 0.5f);
}
#else
__device__ __forceinline__ float silu(float x) { return __fdividef(x, 1.f + __expf(-x)); }
#endif
struct Tab {
  int S[NCLASS + 1];
  int start[NCLASS][NLOC + 1];
  int n0[NLOC];
  int full[NLOC];
  int off[NLOC];
  int cnt[NLOC];
  int perm[NLOC];
  int rec[5];
  int rpe;
  int g;
};
constexpr int GEMM_SMEM = OFF_TAB + (int)sizeof(Tab) + 1024;
#ifndef PF_L2PD
#define PF_L2PD 0
#endif
#ifndef PF_DYN
#define PF_DYN 1
#endif
#ifndef PF_REORD
#define PF_REORD 0
#endif
#ifndef PF_SPLIT
#define PF_SPLIT 0
#endif
#ifndef PF_KMIN
#define PF_KMIN 0
#endif
#ifndef PF_PTT
#define PF_PTT 0
#endif
#ifndef PF_RTIN
#define PF_RTIN 16
#endif
#if PF_DYN
static_assert(PF_R8 && PF_PW && !PF_L2PD && !(PF_ABL & 16), "PF_DYN: the producer warp hands out the tiles");
__device__ int pf_sched[2][2];
#ifndef PF_PDL
#define PF_PDL 1
#endif
#ifndef PDL_MAX_T
#define PDL_MAX_T 2048
#endif
__device__ int pf_done13[NLOC];
#ifndef PF_KSPLIT
#define PF_KSPLIT 6
#endif
#ifndef PF_ANY
#define PF_ANY 0
#endif
#ifndef PF_MIX
#define PF_MIX 0
#endif
static_assert(!PF_MIX || PF_ANY, "PF_MIX needs PF_ANY");
__device__ __forceinline__ int mix_order(const int* S, int t) {
  const int n = S[NCLASS], nb = S[PF_KSPLIT], ns = n - nb;
  if (t >= n) return n;
  const int c0 = (int)((long long)t * ns / n), c1 = (int)((long long)(t + 1) * ns / n);
  return c1 > c0 ? nb + c0 : t - c0;
}
#if PF_ABL & 256
#define DYN_TAKE() (atomicAdd(&pf_sched[tb.g][0], 1) + tb.S[PF_KSPLIT])
#elif PF_MIX
#define DYN_TAKE() mix_order(tb.S, atomicAdd(&pf_sched[tb.g][0], 1))
#else
#define DYN_TAKE() atomicAdd(&pf_sched[tb.g][0], 1)
#endif
#endif
struct TileInfo {
  int e, rt, row0, nvalid;
};
__device__ __forceinline__ TileInfo decode_tile(const Tab& tb, int k, int i) {
  int lo = 0;
#pragma unroll
  for (int s = 16; s >= 1; s >>= 1)
    if (lo + s < NLOC && tb.start[k][lo + s] <= i) lo += s;
  TileInfo ti;
  const int local = i - tb.start[k][lo];
#if PF_REORD
  lo = tb.perm[lo];
#endif
  ti.e = lo;
  int tt;
  if (k == 0) {
    if (tb.n0[lo] > PF_RTIN) {
      tt = local / tb.rpe;
      ti.rt = local - tt * tb.rpe;
    } else {
      ti.rt = local / tb.n0[lo];
      tt = local - ti.rt * tb.n0[lo];
    }
  } else {
    ti.rt = local;
    tt = tb.full[lo];
  }
  ti.row0 = tb.off[lo] + tt * TNMAX;
  ti.nvalid = min(TNMAX, tb.cnt[lo] - tt * TNMAX);
  return ti;
}
__device__ __forceinline__ int first_tile(int s0) {
  const int G = gridDim.x, c = blockIdx.x;
  return s0 + ((c - s0) % G + G) % G;
}
struct Cursor {
  int k, j, kt, L;
  int pend;
  int e, rt, row0, nb, nvalid;
};
struct Loader : Cursor {
#if PF_L2PD
  Cursor pf;
#endif
};
__device__ __forceinline__ void loader_seek(const Tab& tb, Cursor& ld) {
#if PF_DYN
  if (PF_ANY) ld.k = 0;
  while (ld.k < NCLASS && ld.j >= tb.S[ld.k + 1]) ++ld.k;
#if PF_ABL & 128
  if (ld.k >= PF_KSPLIT) ld.k = NCLASS;
#endif
#else
  while (ld.k < NCLASS && ld.j >= tb.S[ld.k + 1]) {
    ++ld.k;
    if (ld.k < NCLASS) ld.j = first_tile(tb.S[ld.k]);
  }
#endif
  if (ld.k < NCLASS) {
    const TileInfo ti = decode_tile(tb, ld.k, ld.j - tb.S[ld.k]);
    ld.e = ti.e;
    ld.rt = ti.rt;
    ld.row0 = ti.row0;
    ld.nvalid = ti.nvalid;
    ld.nb = (ti.nvalid + 15) >> 4;
  }
}
__device__ __forceinline__ void loader_advance(const Tab& tb, Cursor& ld) {
  ++ld.L;
  if ((ld.kt += ld.k >= NCLASS - PF_DBL ? PF_DK : 1) == NKT) {
    ld.kt = 0;
#if PF_DYN
    ld.j = DYN_TAKE();
#else
    ld.j += gridDim.x;
#endif
    loader_seek(tb, ld);
  }
}
__device__ __forceinline__ void l2_prefetch(const GP& p, const Tab& tb, Cursor& pf) {
  if (pf.k >= 8) return;
  const uint8_t* src = p.w + ((size_t)(pf.e * p.rt_per_e + pf.rt) * NKT + pf.kt) * WCHUNK;
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(src), "r"(WCHUNK) : "memory");
  loader_advance(tb, pf);
}
__device__ __forceinline__ void loader_issue(const GP& p, const Tab& tb, Loader& ld, uint32_t sbase, int upto) {
  if (ld.k >= NCLASS || ld.L > upto) return;
#if PF_PDL
  if (ld.kt == 0 && p.pdl && !p.swiglu) {
#if PF_SPLIT
#if PF_PTT
    const int need = 16 * 2 * p.rt_per_e;
    const int* c = &p.done13[ld.e * 128 + (ld.row0 - tb.off[ld.e]) / TNMAX];
#else
    const int need = 16 * 2 * p.rt_per_e * (tb.full[ld.e] + (tb.cnt[ld.e] > tb.full[ld.e] * TNMAX ? 1 : 0));
    const int* c = &p.done13[ld.e];
#endif
#else
    const int need = 4 * NCW * 2 * p.rt_per_e * (tb.full[ld.e] + (tb.cnt[ld.e] > tb.full[ld.e] * TNMAX ? 1 : 0));
    const int* c = &pf_done13[ld.e];
#endif
    int done;
    for (;;) {
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(done) : "l"(c) : "memory");
      if (done >= need) break;
      __nanosleep(200);
    }
    asm volatile("fence.proxy.async.global;\n" ::: "memory");  // the TMA loads below see those stores
  }
#endif
  const int stage = ld.L % NSTAGE;
  if (ld.L >= NSTAGE) mb_wait(sbase + OFF_BAR + (NSTAGE + stage) * 8, ((ld.L / NSTAGE) - 1) & 1);
  const uint32_t full = sbase + OFF_BAR + stage * 8;
  const uint32_t st = sbase + stage * STAGE;
#if PF_DYN
  if (ld.kt == 0) {
    volatile int* rec = const_cast<volatile int*>(tb.rec);
    rec[0] = ld.k;
    rec[1] = ld.e;
    rec[2] = ld.rt;
    rec[3] = ld.row0;
    rec[4] = ld.nvalid;
  }
#endif
#if PF_ABL & 4
  mb_arrive(full);
#else
#if PF_ABL & 32
  const int nbl = ld.nb > 1 ? ld.nb / 2 : 1;
#else
  const int nbl = ld.nb;
#endif
  if (ld.k >= NCLASS - PF_DBL) {
    mb_expect_tx(full, PF_DK * (nbl * 16 * 128 + WCHUNK));
#pragma unroll
    for (int h = 0; h < PF_DK; ++h) tma2d(st + h * DBL_B, &p.maps[nbl - 1], ld.kt * 64 + 64 * h, ld.row0, full);
#ifdef PF_EALIAS
    bulk_g2s(st + DBL_W, p.w + ((size_t)ld.rt * NKT + ld.kt) * WCHUNK, 2 * WCHUNK, full);
#else
    bulk_g2s(st + DBL_W, p.w + ((size_t)(ld.e * p.rt_per_e + ld.rt) * NKT + ld.kt) * WCHUNK, PF_DK * WCHUNK, full);
#endif
    loader_advance(tb, ld);
    return;
  }
  mb_expect_tx(full, nbl * 16 * 128 + WCHUNK);
  tma2d(st, &p.maps[nbl - 1], ld.kt * 64, ld.row0, full);
#ifdef PF_EALIAS
  bulk_g2s(st + BSTAGE, p.w + ((size_t)ld.rt * NKT + ld.kt) * WCHUNK, WCHUNK, full);
#else
  bulk_g2s(st + BSTAGE, p.w + ((size_t)(ld.e * p.rt_per_e + ld.rt) * NKT + ld.kt) * WCHUNK, WCHUNK, full);
#endif
#endif
  loader_advance(tb, ld);
#if PF_L2PD
  l2_prefetch(p, tb, ld.pf);
#endif
}
struct Ring {
  int i, s;
  uint32_t st, fb, ph, prev_fb;
};
__device__ __forceinline__ void ring_init(Ring& r, uint32_t sbase) {
  r.i = 0;
  r.s = 0;
  r.st = sbase;
  r.fb = sbase + OFF_BAR;
  r.ph = 0;
  r.prev_fb = sbase + OFF_BAR + (NSTAGE - 1) * 8;
}
__device__ __forceinline__ void ring_next(Ring& r, uint32_t sbase) {
  ++r.i;
  r.prev_fb = r.fb;
  if (++r.s == NSTAGE) {
    r.s = 0;
    r.st = sbase;
    r.fb = sbase + OFF_BAR;
    r.ph ^= 1;
  } else {
    r.st += STAGE;
    r.fb += 8;
  }
}
__device__ __forceinline__ uint32_t desc_lo(uint32_t st) { return (st >> 4) | (1u << 16); }
__device__ __forceinline__ uint64_t desc_of(uint32_t lo) { return static_cast<uint64_t>(lo) | (0x40000040ull << 32); }
__device__ __forceinline__ void mma16816(float* d, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mb_arrive_lane0(uint32_t bar, int lane) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %1, 0;\n@p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar),
               "r"(lane) : "memory");
}
template <int N>
__device__ __forceinline__ void ktile(const GP& p, const Tab& tb, uint32_t sbase, const Ring& rg, int kt, Loader& ld,
                                      bool producer, float (&acc)[NB][N / 2], uint32_t (&aa)[NB][4][4], int wg, int q,
                                      int lane) {
  const int g = lane >> 2;
  const int it = rg.i;
  if (SINGLE) {
    wg_wait<0>();
    if (kt > 0) {
      __syncwarp();
      if (lane == 0) mb_arrive(rg.prev_fb + NSTAGE * 8);
      if (producer) loader_issue(p, tb, ld, sbase, it + NSTAGE - 2);
    }
  }
  PROF_T0(pt0);
#if !(PF_ABL & 16)
  mb_wait(rg.fb, rg.ph);
#endif
  PROF_ADD(0, pt0);
  PROF_T0(pt7);
  const uint32_t st = rg.st, dlo = desc_lo(st);
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    const uint32_t wb = st + BSTAGE + ((NB * wg + b) * 4 + q) * 576;
#if PF_ABL & 8
    const uint4 cw = make_uint4(wb * 0x9E3779B1u, wb ^ 0x5bd1e995u, wb + lane, wb * lane);
    const uint2 sw = make_uint2(0x30303030u ^ (wb & 0x0f0f0f0fu), 0x30303030u ^ (lane * 0x01010101u));
#else
    const uint4 cw = lds128(wb + lane * 16);
    uint2 sw;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(sw.x), "=r"(sw.y) : "r"(wb + 512 + g * 8));
#endif
#pragma unroll
    for (int s = 0; s < 4; ++s) {
#if PF_ABL & 1
      aa[b][s][0] = (&cw.x)[s]; aa[b][s][1] = sw.x; aa[b][s][2] = sw.y; aa[b][s][3] = (&cw.x)[s] ^ sw.x;
#else
      dq_step((&cw.x)[s], s < 2 ? sw.x : sw.y, s & 1, p.m16, p.m64, aa[b][s]);
#endif
    }
  }
  PROF_ADD(7, pt7);
  PROF_T0(pt8);
  if (PINGPONG) bar_sync(3 + wg, 256);
  wg_fence();
#pragma unroll
  for (int s = 0; s < 4; ++s)
#pragma unroll
    for (int b = 0; b < NB; ++b) {
#if PF_ABL & 2
      asm volatile("" ::"r"(aa[b][s][0]), "r"(aa[b][s][1]), "r"(aa[b][s][2]), "r"(aa[b][s][3]), "l"(desc_of(dlo + 2 * s)));
#else
      wgmma_n<N>(acc[b], aa[b][s], desc_of(dlo + 2 * s), 1);
#endif
    }
  wg_commit();
  if (PINGPONG) bar_arrive(4 - wg, 256);
  PROF_ADD(8, pt8);
  if (SINGLE) return;
  PROF_T0(pt1);
  wg_wait<1>();
  PROF_ADD(1, pt1);
  if (kt > 0) {
#if !(PF_ABL & 16)
    mb_arrive_lane0(rg.prev_fb + NSTAGE * 8, lane);
#endif
    PROF_T0(pt2);
    if (producer) loader_issue(p, tb, ld, sbase, it + NSTAGE - 2);
    if (producer) PROF_ADD(2, pt2);
  }
#if PF_PROF
  if (lane == 0) pf_prof_s[threadIdx.x >> 5][5] += 1;
#endif
}
#ifndef PF_EMOV
#define PF_EMOV 1
#endif
__device__ __forceinline__ uint32_t movt(uint32_t x) {
  uint32_t y;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
  return y;
}
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint2 tok_piece(uint32_t x, uint32_t y, int c) {
  const uint32_t xt = movt(x), yt = movt(y);
  const bool k0 = c == 0 || c == 3;
  const uint32_t r = __shfl_xor_sync(FULL, k0 ? yt : xt, 1);
  const uint32_t keep = k0 ? xt : yt;
  return (c & 1) ? make_uint2(r, keep) : make_uint2(keep, r);
}
#if PF_EMOV
template <int N>
__device__ __forceinline__ void epilogue_direct(const GP& p, float (&acc)[NB][N / 2], int e, int rt, int row0,
                                                int nvalid, int wg, int q, int lane) {
  const int g = lane >> 2, c = lane & 3;
  const float scale = p.gs[e] * 4.611686018427388e18f;
  const int coff = (0x4C80 >> (4 * c)) & 15;
  __nv_bfloat16* out = p.out + (size_t)(row0 + g) * KD + coff;
  if (NB == 1 && p.swiglu) {
    __nv_bfloat16* o1 = p.out + (size_t)(row0 + g) * KD + 128 * rt + 64 * (wg >> 1) + 16 * q + 8 * (wg & 1) + 2 * c;
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
      const float g0 = acc[0][4 * j] * scale, g1 = acc[0][4 * j + 1] * scale;
      const float u0 = acc[0][4 * j + 2] * scale, u1 = acc[0][4 * j + 3] * scale;
      const uint32_t zt = movt(pack_bf2(silu(g0) * u0, silu(g1) * u1));
      if (8 * j + g < nvalid) *reinterpret_cast<uint32_t*>(o1 + (size_t)(8 * j) * KD) = zt;
    }
  } else if (p.swiglu) {
    static_assert(NB <= 2, "the W13 column order pairs a warpgroup's two blocks");
    const int col = 128 * rt + 64 * wg + 16 * q;
#pragma unroll
    for (int j = 0; j < N / 8; ++j) {
      uint32_t z[2];
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        const int bb = NB == 2 ? b : 0;
        const float g0 = acc[bb][4 * j] * scale, g1 = acc[bb][4 * j + 1] * scale;
        const float u0 = acc[bb][4 * j + 2] * scale, u1 = acc[bb][4 * j + 3] * scale;
        z[b] = pack_bf2(silu(g0) * u0, silu(g1) * u1);
      }
      const uint2 v = tok_piece(z[0], z[1], c);
#if PF_ABL & 2048
      if (8 * j + g < nvalid) asm volatile("st.shared.v2.u32 [%0], {%1, %2};\n" ::"r"(OFF_BAR - 4096 + (threadIdx.x & 255) * 8), "r"(v.x), "r"(v.y) : "memory");
#else
      if (8 * j + g < nvalid) *reinterpret_cast<uint2*>(out + (size_t)(8 * j) * KD + col) = v;
#endif
    }
  } else {
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int col = 256 * rt + 64 * (NB * wg + b) + 16 * q;
#pragma unroll
      for (int j = 0; j < N / 8; ++j) {
        const uint2 v = tok_piece(pack_bf2(acc[b][4 * j] * scale, acc[b][4 * j + 1] * scale),
                                  pack_bf2(acc[b][4 * j + 2] * scale, acc[b][4 * j + 3] * scale), c);
#if PF_ABL & 2048
        if (8 * j + g < nvalid) asm volatile("st.shared.v2.u32 [%0], {%1, %2};\n" ::"r"(OFF_BAR - 4096 + (threadIdx.x & 255) * 8), "r"(v.x), "r"(v.y) : "memory");
#else
        if (8 * j + g < nvalid) *reinterpret_cast<uint2*>(out + (size_t)(8 * j) * KD + col) = v;
#endif
      }
    }
  }
}
#else
template <int N>
__device__ __forceinline__ void epilogue_direct(const GP& p, float (&acc)[NB][N / 2], int e, int rt, int row0,
                                                int nvalid, int wg, int q, int lane) {
  const int g = lane >> 2, c = lane & 3;
  const float scale = p.gs[e] * 4.611686018427388e18f;
  __nv_bfloat16* out = p.out + (size_t)(row0 + 2 * c) * KD;
  if (p.swiglu) {
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int col = 128 * rt + 32 * (NB * wg + b) + 8 * q + g;
#pragma unroll
      for (int j = 0; j < N / 8; ++j)
#pragma unroll
        for (int u = 0; u < 2; ++u)
          if (8 * j + 2 * c + u < nvalid) {
            const float gt = acc[b][4 * j + u] * scale, up = acc[b][4 * j + 2 + u] * scale;
            out[(8 * j + u) * KD + col] = __float2bfloat16(silu(gt) * up);
          }
    }
  } else {
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const int col = 256 * rt + 64 * (NB * wg + b) + 16 * q + g;
#pragma unroll
      for (int j = 0; j < N / 8; ++j)
#pragma unroll
        for (int u = 0; u < 2; ++u)
          if (8 * j + 2 * c + u < nvalid) {
            out[(8 * j + u) * KD + col] = __float2bfloat16(acc[b][4 * j + u] * scale);
            out[(8 * j + u) * KD + col + 8] = __float2bfloat16(acc[b][4 * j + 2 + u] * scale);
          }
    }
  }
}
#endif
#if PF_R8
static_assert(NKT % NSTAGE == 0 && (NKT / 2) % NSTAGE == 0 && PF_PW && !PF_SINGLE,
              "PF_R8: the ring restarts at stage 0 each tile");
template <int N>
__device__ __forceinline__ void ktile8(const GP& p, uint32_t sbase, int u, uint32_t ph, bool release,
                                       float (&acc)[NB][N / 2], uint32_t (&aa)[NB][4][4], int wg, int q, int lane) {
  const int g = lane >> 2;
  const uint32_t st = sbase + u * STAGE;
  PROF_T0(pt0);
#if !(PF_ABL & 16)
  mb_wait(sbase + OFF_BAR + u * 8, ph);
#endif
  PROF_ADD(0, pt0);
  if constexpr (AAB == 1) {
    uint4 cw[NB];
    uint2 sw[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const uint32_t wb = st + BSTAGE + ((NB * wg + b) * 4 + q) * 576;
      cw[b] = lds128(wb + lane * 16);
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(sw[b].x), "=r"(sw[b].y) : "r"(wb + 512 + g * 8));
    }
    PROF_T0(pt1);
    wg_wait<0>();
    PROF_ADD(1, pt1);
    if (release) mb_arrive_lane0(sbase + OFF_BAR + (NSTAGE + (u + NSTAGE - 1) % NSTAGE) * 8, lane);
#pragma unroll
    for (int b = 0; b < NB; ++b)
#pragma unroll
      for (int s = 0; s < 4; ++s) dq_step((&cw[b].x)[s], s < 2 ? sw[b].x : sw[b].y, s & 1, p.m16, p.m64, aa[b][s]);
    const uint32_t dlo = desc_lo(st);
    wg_fence();
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
      for (int b = 0; b < NB; ++b) wgmma_n<N>(acc[b], aa[b][s], desc_of(dlo + 2 * s), 1);
    wg_commit();
    return;
  }
  PROF_T0(pt7);
#pragma unroll
  for (int b = 0; b < NB; ++b) {
    const uint32_t wb = st + BSTAGE + ((NB * wg + b) * 4 + q) * 576;
#if PF_ABL & 8
    const uint4 cw = make_uint4(wb * 0x9E3779B1u, wb ^ 0x5bd1e995u, wb + lane, wb * lane);
    const uint2 sw = make_uint2(0x30303030u ^ (wb & 0x0f0f0f0fu), 0x30303030u ^ (lane * 0x01010101u));
#else
    const uint4 cw = lds128(wb + lane * 16);
    uint2 sw;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(sw.x), "=r"(sw.y) : "r"(wb + 512 + g * 8));
#endif
#pragma unroll
    for (int s = 0; s < 4; ++s) {
#if PF_ABL & 1
      aa[b][s][0] = (&cw.x)[s]; aa[b][s][1] = sw.x; aa[b][s][2] = sw.y; aa[b][s][3] = (&cw.x)[s] ^ sw.x;
#else
      dq_step((&cw.x)[s], s < 2 ? sw.x : sw.y, s & 1, p.m16, p.m64, aa[b][s]);
#endif
    }
  }
  PROF_ADD(7, pt7);
  PROF_T0(pt8);
  const uint32_t dlo = desc_lo(st);
  if (pp_of<N>()) bar_sync(3 + wg, 256);
#if !(PF_ABL & 512)
  wg_fence();
#endif
#pragma unroll
  for (int s = 0; s < 4; ++s)
#pragma unroll
    for (int b = 0; b < NB; ++b) {
#if PF_ABL & 2
      asm volatile("" ::"r"(aa[b][s][0]), "r"(aa[b][s][1]), "r"(aa[b][s][2]), "r"(aa[b][s][3]), "l"(desc_of(dlo + 2 * s)));
#else
      wgmma_n<N>(acc[b], aa[b][s], desc_of(dlo + 2 * s), 1);
#endif
    }
#if !(PF_ABL & 512)
  wg_commit();
#endif
  if (pp_of<N>()) bar_arrive(4 - wg, 256);
  PROF_ADD(8, pt8);
  PROF_T0(pt1);
#if !(PF_ABL & 512)
  wg_wait<1>();
#endif
  PROF_ADD(1, pt1);
#if PF_PROF
  if (lane == 0) pf_prof_s[threadIdx.x >> 5][5] += 1;
#endif
#if !(PF_ABL & 16)
  if (release) mb_arrive_lane0(sbase + OFF_BAR + (NSTAGE + (u + NSTAGE - 1) % NSTAGE) * 8, lane);
#endif
}
template <int N>
__device__ __forceinline__ void ktile16(const GP& p, uint32_t sbase, int u, uint32_t ph, bool release,
                                        float (&acc)[NB][N / 2], uint32_t (&aa)[2][NB][4][4], int wg, int q,
                                        int lane, int hp = 0) {
  const int g = lane >> 2;
  const uint32_t st = sbase + u * STAGE;
  PROF_T0(pt0);
  if (hp == 0) mb_wait(sbase + OFF_BAR + u * 8, ph);
  PROF_ADD(0, pt0);
  PROF_T0(pt7);
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      const uint32_t wb = st + DBL_W + (2 * hp + h) * WCHUNK + ((NB * wg + b) * 4 + q) * 576;
      const uint4 cw = lds128(wb + lane * 16);
      uint2 sw;
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(sw.x), "=r"(sw.y) : "r"(wb + 512 + g * 8));
#pragma unroll
      for (int s = 0; s < 4; ++s) {
#if PF_ABL & 1
        aa[h][b][s][0] = (&cw.x)[s]; aa[h][b][s][1] = sw.x; aa[h][b][s][2] = sw.y; aa[h][b][s][3] = (&cw.x)[s] ^ sw.x;
#else
        dq_step((&cw.x)[s], s < 2 ? sw.x : sw.y, s & 1, p.m16, p.m64, aa[h][b][s]);
#endif
      }
    }
  PROF_ADD(7, pt7);
  PROF_T0(pt8);
  if (PINGPONG) bar_sync(3 + wg, 256);
  wg_fence();
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t dlo = desc_lo(st + (2 * hp + h) * DBL_B);
#pragma unroll
    for (int s = 0; s < 4; ++s)
#pragma unroll
      for (int b = 0; b < NB; ++b) {
#if PF_ABL & 2
        asm volatile("" ::"r"(aa[h][b][s][0]), "r"(aa[h][b][s][1]), "r"(aa[h][b][s][2]), "r"(aa[h][b][s][3]), "l"(desc_of(dlo + 2 * s)));
#else
        wgmma_n<N>(acc[b], aa[h][b][s], desc_of(dlo + 2 * s), 1);
#endif
      }
  }
  wg_commit();
  if (PINGPONG) bar_arrive(4 - wg, 256);
  PROF_ADD(8, pt8);
  PROF_T0(pt1);
  wg_wait<1>();
  PROF_ADD(1, pt1);
#if PF_PROF
  if (lane == 0) pf_prof_s[threadIdx.x >> 5][5] += 2;
#endif
  if (release) mb_arrive_lane0(sbase + OFF_BAR + (NSTAGE + (u + NSTAGE - 1) % NSTAGE) * 8, lane);
}
#if PF_PDL
__device__ __forceinline__ void pdl_count(const GP& p, Loader& ld, int lane) {
  __threadfence();
  __syncwarp();
#if PF_SPLIT
  if (lane == 0) atomicAdd(&p.done13[ld.pend], 4 / NCW);
#else
  if (lane == 0) atomicAdd(&pf_done13[ld.pend], 1);
#endif
  ld.pend = -1;
}
#endif
template <int N>
__device__ __forceinline__ void consume_tile(const GP& p, const Tab& tb, uint8_t* smem, Ring& rg, Loader& ld,
                                             bool producer, int e, int rt, int row0, int nvalid, int wg, int q,
                                             int lane) {
  float acc[NB][N / 2];
#pragma unroll
  for (int b = 0; b < NB; ++b)
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[b][i] = 0.f;
  const int g = lane >> 2, c = lane & 3;
  const uint32_t sbase = smem_u32(smem);
  if constexpr (N <= PF_MSYNC) {
    const int lrow = (lane & 7) + ((lane >> 4) << 3), lchunk = (lane >> 3) & 1;
#pragma unroll 1
    for (int kt = 0; kt < NKT; ++kt) {
#if PF_PDL
      if (kt == 8 && ld.pend >= 0) pdl_count(p, ld, lane);
#endif
      const int u = kt % NSTAGE;
      const uint32_t st = sbase + u * STAGE;
      mb_wait(sbase + OFF_BAR + u * 8, (kt / NSTAGE) & 1);
      uint32_t aa[NB][4][4];
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        const uint32_t wb = st + BSTAGE + ((NB * wg + b) * 4 + q) * 576;
        const uint4 cw = lds128(wb + lane * 16);
        uint2 sw;
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(sw.x), "=r"(sw.y) : "r"(wb + 512 + g * 8));
#pragma unroll
        for (int s = 0; s < 4; ++s) dq_step((&cw.x)[s], s < 2 ? sw.x : sw.y, s & 1, p.m16, p.m64, aa[b][s]);
      }
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        uint32_t bf[N / 16][4];
#pragma unroll
        for (int j = 0; j < N / 16; ++j) {
          const int row = 16 * j + lrow, chunk = 2 * s + lchunk;
          ldsm4(st + row * 128 + ((chunk ^ (row & 7)) << 4), bf[j]);
        }
#pragma unroll
        for (int b = 0; b < NB; ++b)
#pragma unroll
          for (int j = 0; j < N / 8; ++j)
            mma16816(&acc[b][4 * j], aa[b][s], bf[j >> 1][(j & 1) * 2], bf[j >> 1][(j & 1) * 2 + 1]);
      }
      mb_arrive_lane0(sbase + OFF_BAR + (NSTAGE + u) * 8, lane);
    }
    epilogue_direct<N>(p, acc, e, rt, row0, nvalid, wg, q, lane);
#if PF_PDL
    if (p.pdl && p.swiglu) ld.pend = e;
#endif
    return;
  }
  if constexpr (N <= 16 * PF_DBL) {
    uint32_t aa[2][2][NB][4][4];
#pragma unroll 1
    for (int i = 0; i < NKT / PF_DK; i += NSTAGE) {
#if PF_PDL
      if (i == NSTAGE && ld.pend >= 0) pdl_count(p, ld, lane);
#endif
      const uint32_t ph = (i / NSTAGE) & 1;
#pragma unroll
      for (int u = 0; u < NSTAGE; ++u)
#pragma unroll
        for (int hp = 0; hp < PF_DK / 2; ++hp)
          ktile16<N>(p, sbase, u, ph, hp == 0 && (u > 0 || i > 0), acc, aa[(u * (PF_DK / 2) + hp) & 1], wg, q, lane, hp);
    }
  } else {
  uint32_t aa[AAB][NB][4][4];
#ifndef PF_R8U
#define PF_R8U NSTAGE
#endif
  constexpr int UN = PF_R8U;
  static_assert(NSTAGE % UN == 0 && UN % 2 == 0, "unroll");
#pragma unroll 1
  for (int kt = 0; kt < NKT; kt += UN) {
#if PF_PDL
    if (kt == 8 && ld.pend >= 0) pdl_count(p, ld, lane);
#endif
    const uint32_t ph = (kt / NSTAGE) & 1;
    const int s0 = kt % NSTAGE;
#pragma unroll
    for (int u = 0; u < UN; ++u) ktile8<N>(p, sbase, s0 + u, ph, u > 0 || kt > 0, acc, aa[u % AAB], wg, q, lane);
  }
  }
  PROF_T0(pt1);
  wg_wait<0>();
#pragma unroll
  for (int b = 0; b < NB; ++b) fence_regs(acc[b]);
  PROF_ADD(1, pt1);
#if !(PF_ABL & 16)
  mb_arrive_lane0(sbase + OFF_BAR + (2 * NSTAGE - 1) * 8, lane);
#endif
  PROF_T0(pt3);
  constexpr bool STAG = PF_STAG && N >= PF_STAGMIN;
  if (STAG && wg == 1) bar_sync(5, 256);
#if PF_ABL & 64
  if (nvalid < 0) epilogue_direct<N>(p, acc, e, rt, row0, nvalid, wg, q, lane);
#else
  epilogue_direct<N>(p, acc, e, rt, row0, nvalid, wg, q, lane);
#endif
  if (STAG && wg == 0) bar_arrive(5, 256);
#if PF_PDL
#if PF_PTT
  if (p.waitprev == 2) {
    __threadfence();
    __syncwarp();
    if (lane == 0) atomicAdd(&p.done13[4095], 4 / NCW);
  }
#endif
  if (p.pdl && p.swiglu) ld.pend = PF_PTT ? e * 128 + (row0 - tb.off[e]) / TNMAX : e;
#endif
  PROF_ADD(3, pt3);
}
#else
static_assert(PF_DBL == 0, "PF_DBL needs PF_R8");
template <int N>
__device__ __forceinline__ void consume_tile(const GP& p, const Tab& tb, uint8_t* smem, Ring& rg, Loader& ld,
                                             bool producer, int e, int rt, int row0, int nvalid, int wg, int q,
                                             int lane) {
  float acc[NB][N / 2];
#pragma unroll
  for (int b = 0; b < NB; ++b)
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[b][i] = 0.f;
  const int g = lane >> 2, c = lane & 3;
  const uint32_t sbase = smem_u32(smem);
  uint32_t aa[SINGLE ? 1 : 2][NB][4][4];
#pragma unroll 1
  for (int kt = 0; kt < NKT; kt += 2) {
    ktile<N>(p, tb, sbase, rg, kt, ld, producer, acc, aa[0], wg, q, lane);
    ring_next(rg, sbase);
    ktile<N>(p, tb, sbase, rg, kt + 1, ld, producer, acc, aa[SINGLE ? 0 : 1], wg, q, lane);
    ring_next(rg, sbase);
  }
  PROF_T0(pt3);
  wg_wait<0>();
#pragma unroll
  for (int b = 0; b < NB; ++b) fence_regs(acc[b]);
  __syncwarp();
#if !(PF_ABL & 16)
  if (lane == 0) mb_arrive(rg.prev_fb + NSTAGE * 8);
#endif
  if (producer) loader_issue(p, tb, ld, sbase, rg.i + NSTAGE - 2);
#if PF_EDIR
  epilogue_direct<N>(p, acc, e, rt, row0, nvalid, wg, q, lane);
  return;
#endif
  const float scale = p.gs[e] * 4.611686018427388e18f;
  const int tid = q * 32 + lane;
  bar_sync(1 + wg, 128);
  const uint32_t obs = sbase + OFF_OUT + NB * wg * OUTBUF;
  if (p.swiglu) {
    const uint32_t ob0 = obs + (2 * c) * 64 + (q ^ c) * 16 + g * 2;
#pragma unroll
    for (int b = 0; b < NB; ++b)
#pragma unroll
      for (int j = 0; j < N / 8; ++j)
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const float gt = acc[b][4 * j + u] * scale, up = acc[b][4 * j + 2 + u] * scale;
          sts16(ob0 + b * OUTBUF + (8 * j + u) * 64, silu(gt) * up);
        }
    bar_sync(1 + wg, 128);
    const int col0 = 128 * rt + 32 * NB * wg;
#pragma unroll 1
    for (int ch = tid; ch < N * 4 * NB; ch += 128) {
      const int r = ch / (4 * NB), part = ch % (4 * NB), b = part >> 2;
      if (r < nvalid)
        *reinterpret_cast<uint4*>(p.out + (size_t)(row0 + r) * KD + col0 + part * 8) =
            lds128(obs + b * OUTBUF + r * 64 + (((part & 3) ^ ((r >> 1) & 3)) << 4));
    }
  } else {
    const uint32_t ob0 = obs + (2 * c) * 128 + ((2 * q) ^ c) * 16 + g * 2;
    const uint32_t ob1 = obs + (2 * c) * 128 + ((2 * q + 1) ^ c) * 16 + g * 2;
#pragma unroll
    for (int b = 0; b < NB; ++b)
#pragma unroll
      for (int j = 0; j < N / 8; ++j)
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          sts16(ob0 + b * OUTBUF + (8 * j + u) * 128, acc[b][4 * j + u] * scale);
          sts16(ob1 + b * OUTBUF + (8 * j + u) * 128, acc[b][4 * j + 2 + u] * scale);
        }
    bar_sync(1 + wg, 128);
    const int col0 = 256 * rt + 64 * NB * wg;
#pragma unroll 1
    for (int ch = tid; ch < N * 8 * NB; ch += 128) {
      const int r = ch / (8 * NB), part = ch % (8 * NB), b = part >> 3;
      if (r < nvalid)
        *reinterpret_cast<uint4*>(p.out + (size_t)(row0 + r) * KD + col0 + part * 8) =
            lds128(obs + b * OUTBUF + r * 128 + (((part & 7) ^ ((r >> 1) & 3)) << 4));
    }
  }
  PROF_ADD(3, pt3);
}
#endif
template <int K>
__device__ __forceinline__ void run_class(const GP& p, const Tab& tb, uint8_t* smem, Ring& it, Loader& ld, bool producer,
                                          int wg, int q, int lane) {
  if constexpr (K < NCLASS && K >= PF_KMIN) {
    constexpr int N = TNMAX - 16 * K;
#if PF_DYN
    const uint32_t sbase = smem_u32(smem);
    const volatile int* rec = const_cast<const volatile int*>(tb.rec);
#pragma unroll 1
    for (;;) {
      mb_wait(sbase + OFF_BAR, 0);
      if (rec[0] != K) break;
      const int e = rec[1], rt = rec[2], row0 = rec[3], nvalid = rec[4];
#if PF_PROF
      unsigned long long tl0;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tl0));
#endif
      consume_tile<N>(p, tb, smem, it, ld, producer, e, rt, row0, nvalid, wg, q, lane);
#if PF_PROF
      if (threadIdx.x == 0) {
        unsigned long long tl1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tl1));
        const int slot = atomicAdd(&pf_tln[p.swiglu], 1);
        if (slot < 4096) {
          pf_tl[p.swiglu][slot][0] = tl0;
          pf_tl[p.swiglu][slot][1] = tl1;
          pf_tl[p.swiglu][slot][2] = (static_cast<unsigned long long>(N) << 32) | (e << 16) | blockIdx.x;
        }
      }
#endif
    }
#else
    const int s1 = tb.S[K + 1];
#pragma unroll 1
    for (int j = first_tile(tb.S[K]); j < s1; j += gridDim.x) {
      const TileInfo ti = decode_tile(tb, K, j - tb.S[K]);
      consume_tile<N>(p, tb, smem, it, ld, producer, ti.e, ti.rt, ti.row0, ti.nvalid, wg, q, lane);
    }
#endif
    if (pp_of<N>() && (N == 16 || !pp_of<N - 16>()) && wg == 0) bar_sync(3, 256);
  }
}
template <int K>
__device__ __forceinline__ void consume_any(int k, const GP& p, const Tab& tb, uint8_t* smem, Ring& it, Loader& ld,
                                            bool producer, int e, int rt, int row0, int nvalid, int wg, int q,
                                            int lane) {
  if constexpr (K < NCLASS) {
    if (k == K) consume_tile<TNMAX - 16 * K>(p, tb, smem, it, ld, producer, e, rt, row0, nvalid, wg, q, lane);
    else consume_any<K + 1>(k, p, tb, smem, it, ld, producer, e, rt, row0, nvalid, wg, q, lane);
  }
}
__global__ void PF_GEMM_BOUNDS moe_gemm_kernel(const __grid_constant__ GP p) {
  if (p.gdw) GDW_WAIT();
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  Tab& tb = *reinterpret_cast<Tab*>(smem + OFF_TAB);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t sbase = smem_u32(smem);
#if PF_PROF
  if (lane < 12) pf_prof_s[warp][lane] = 0;
  PROF_T0(pt4);
  unsigned long long gt0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt0));
  if (tid == 0) pf_cta[p.swiglu][0][blockIdx.x] = gt0;
#endif
  if (warp == 0) {
    const int cn = p.cnt[lane];
    const int full = cn / TNMAX, rem = cn - full * TNMAX;
    const int rk = rem > 0 ? (TNMAX - ((rem + 15) & ~15)) / 16 : -1;
    const int n0 = full + (rk == 0 ? 1 : 0);
    int incl_r = cn;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int vr = __shfl_up_sync(FULL, incl_r, o);
      if (lane >= o) incl_r += vr;
    }
    tb.off[lane] = incl_r - cn;
    tb.cnt[lane] = cn;
    tb.full[lane] = full;
    tb.n0[lane] = n0 > 0 ? n0 : 1;
    if (lane == 0) {
      tb.rpe = p.rt_per_e;
      tb.g = p.swiglu;
    }
    int base = 0;
#if PF_REORD
    const int key = rk < 0 ? 0 : rk;
    int pos = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      const int kj = __shfl_sync(FULL, key, j);
      pos += (kj < key || (kj == key && j < lane)) ? 1 : 0;
    }
    tb.perm[pos] = lane;
    __syncwarp();
    const int me = tb.perm[lane];
    const int n0p = __shfl_sync(FULL, n0, me), rkp = __shfl_sync(FULL, rk, me);
#else
    const int n0p = n0, rkp = rk;
#endif
#pragma unroll 1
    for (int k = 0; k < NCLASS; ++k) {
      const int nt = (k == 0 ? n0p : (rkp == k ? 1 : 0)) * p.rt_per_e;
      int incl = nt;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(FULL, incl, o);
        if (lane >= o) incl += v;
      }
      tb.start[k][lane] = incl - nt;
      const int tot = __shfl_sync(FULL, incl, 31);
      if (lane == 0) {
        tb.start[k][NLOC] = tot;
        tb.S[k] = base;
      }
      base += tot;
    }
    if (lane == 0) {
      tb.S[NCLASS] = base;
      for (int s = 0; s < NSTAGE; ++s) {
        mb_init(sbase + OFF_BAR + s * 8, 1);
        mb_init(sbase + OFF_BAR + (NSTAGE + s) * 8, 4 * NCW);
      }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
  }
  __syncthreads();
#if PF_PDL
#if PF_SPLIT
  if (p.pdl) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#else
  if (p.pdl && p.swiglu) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
#endif
  Loader ld;
  ld.k = 0;
  ld.pend = -1;
#if PF_DYN
  ld.j = 0;
#else
  ld.j = first_tile(0);
#endif
  ld.kt = 0;
  ld.L = 0;
#if PF_PW
  constexpr bool producer = false;
  if (warp >= 4 * NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(PF_PREG) : "memory");
    if (warp == 4 * NCW && lane == 0) {
#if PF_DYN
      ld.j = DYN_TAKE();
#endif
      loader_seek(tb, ld);
#if !(PF_ABL & 16)
      while (ld.k < NCLASS) loader_issue(p, tb, ld, sbase, 1 << 30);
#endif
#if PF_DYN
      if (ld.L >= NSTAGE) mb_wait(sbase + OFF_BAR + NSTAGE * 8, ((ld.L / NSTAGE) - 1) & 1);
      *const_cast<volatile int*>(tb.rec) = NCLASS;
      mb_arrive(sbase + OFF_BAR);
      if (atomicAdd(&pf_sched[tb.g][1], 1) == (int)gridDim.x - 1) {
        pf_sched[tb.g][0] = 0;
        pf_sched[tb.g][1] = 0;
#if PF_PDL
        if (p.pdl && !p.swiglu && !PF_SPLIT)
          for (int e = 0; e < NLOC; ++e) pf_done13[e] = 0;
#endif
      }
#endif
    }
#if PF_PROF
    PROF_ADD(4, pt4);
    __syncwarp();
    if (lane < 12) atomicAdd(&pf_prof[warp][lane], pf_prof_s[warp][lane]);
#endif
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(PF_CREG) : "memory");
  if (pp_of<TNMAX>() && warp >= 4) bar_arrive(3, 256);
  if (false) {
#else
  const bool producer = tid == 0;
  if (producer) {
#endif
    loader_seek(tb, ld);
#if PF_L2PD
    ld.pf = ld;
    for (int s = 0; s < PF_L2PD; ++s) l2_prefetch(p, tb, ld.pf);
#endif
    for (int s = 0; s < NSTAGE; ++s) loader_issue(p, tb, ld, sbase, NSTAGE - 1);
  }
  const int wg = warp >> 2, q = warp & 3;
  Ring it;
  ring_init(it, sbase);
#if PF_ANY
  {
    const volatile int* rec = const_cast<const volatile int*>(tb.rec);
#pragma unroll 1
    for (;;) {
      mb_wait(sbase + OFF_BAR, 0);
      const int k = rec[0];
      if (k >= NCLASS) break;
      consume_any<0>(k, p, tb, smem, it, ld, producer, rec[1], rec[2], rec[3], rec[4], wg, q, lane);
    }
  }
#else
  run_class<0>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<1>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<2>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<3>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<4>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<5>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<6>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<7>(p, tb, smem, it, ld, producer, wg, q, lane);
  run_class<8>(p, tb, smem, it, ld, producer, wg, q, lane);
#endif
#if PF_PDL
  if (ld.pend >= 0) pdl_count(p, ld, lane);
#endif
#if PF_SPLIT
  if (p.waitprev == 1 && threadIdx.x == 0) asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if PF_PTT
  if (p.waitprev == 3 && threadIdx.x == 0) {
    const int need = 16 * tb.S[PF_KSPLIT];
    int done;
    for (;;) {
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(done) : "l"(p.done13 + 4095) : "memory");
      if (done >= need) break;
      __nanosleep(500);
    }
  }
#endif
#endif
#if PF_PROF
  PROF_ADD(4, pt4);
  unsigned long long gt1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gt1));
  if (lane == 0) pf_prof_s[warp][6] += gt1 - gt0;
  if (lane == 0 && q == 0) atomicMax(&pf_cta[p.swiglu][1][blockIdx.x], gt1);
  __syncwarp();
  if (lane < 12) atomicAdd(&pf_prof[warp][lane], pf_prof_s[warp][lane]);
#endif
}
__global__ void route_kernel(const float* __restrict__ logits, int ld, const float* __restrict__ bias, int T,
                             const int* __restrict__ local_start_p,
                             float mult, int* __restrict__ ids, float* __restrict__ tw, int* __restrict__ slot,
                             int* __restrict__ cnt) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (warp >= T) return;
  const float* lg = logits + (size_t)warp * ld;
  const int local_start = *local_start_p;
  float sc[8], bs[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int ex = lane + 32 * i;
    const float l = lg[ex] + lg[256 + ex];
    sc[i] = 1.f / (1.f + __expf(-l * mult));
    bs[i] = sc[i] + bias[ex];
  }
  int my_id = 0;
  float my_s = 0.f, sum = 0.f;
#pragma unroll 1
  for (int k = 0; k < 8; ++k) {
    float bv = -INFINITY;
    int bi = 1 << 30;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      if (bs[i] > bv) bv = bs[i], bi = lane + 32 * i;
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
      const float ov = __shfl_xor_sync(FULL, bv, o);
      const int oi = __shfl_xor_sync(FULL, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      if (lane + 32 * i == bi) s = sc[i], bs[i] = -INFINITY;
    s = __shfl_sync(FULL, s, bi & 31);
    sum += s;
    if (lane == k) my_id = bi, my_s = s;
  }
  if (lane < 8) {
    ids[warp * 8 + lane] = my_id;
    tw[warp * 8 + lane] = my_s / (sum + 1e-15f);
    const int le = (my_id - local_start) & 255;
    int v = -1;
    if (le < NLOC) v = (le << 24) | atomicAdd(&cnt[le], 1);
    slot[warp * 8 + lane] = v;
  }
}
__device__ __forceinline__ float block_sum256(float v, float* red) {
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) t += red[i];
  return t;
}
__device__ __forceinline__ void load16(const __nv_bfloat16* p, float (&x)[16]) {
  const uint4 a = __ldcs(reinterpret_cast<const uint4*>(p)), b = __ldcs(reinterpret_cast<const uint4*>(p + 8));
  const uint32_t u[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    x[2 * i] = __uint_as_float(u[i] << 16);
    x[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
  }
}
__device__ __forceinline__ void expert_offsets(const int* __restrict__ cnt, int* off) {
  const int tid = threadIdx.x;
  if (tid < 32) {
    const int cn = cnt[tid];
    int incl = cn;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(FULL, incl, o);
      if (tid >= o) incl += v;
    }
    off[tid] = incl - cn;
  }
}
__device__ __forceinline__ void load_gain16(const float* __restrict__ gain, float (&g)[16]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 v = *reinterpret_cast<const float4*>(gain + 4 * i);
    g[4 * i] = v.x, g[4 * i + 1] = v.y, g[4 * i + 2] = v.z, g[4 * i + 3] = v.w;
  }
}
template <bool F32>
__global__ void __launch_bounds__(256) norm_scatter_kernel(const void* __restrict__ pin, int ld,
                                                           const float* __restrict__ gain, int* __restrict__ slot,
                                                           const int* __restrict__ cnt, __nv_bfloat16* __restrict__ xs) {
  __shared__ float red[8];
  __shared__ int off[NLOC];
  const int t = blockIdx.x, tid = threadIdx.x;
  const int4 sa = *reinterpret_cast<const int4*>(slot + t * 8), sb = *reinterpret_cast<const int4*>(slot + t * 8 + 4);
  const int sv[8] = {sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w};
  float x[16], g[16];
  if (F32) {
    const float4* q = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(pin) + (size_t)t * ld + tid * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 v = __ldcs(q + i);
      x[4 * i] = v.x, x[4 * i + 1] = v.y, x[4 * i + 2] = v.z, x[4 * i + 3] = v.w;
    }
  } else
    load16(reinterpret_cast<const __nv_bfloat16*>(pin) + (size_t)t * ld + tid * 16, x);
  load_gain16(gain + tid * 16, g);
  expert_offsets(cnt, off);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss += x[i] * x[i];
  ss = block_sum256(ss, red);
  const float r = rsqrtf(ss * (1.f / KD) + 1e-5f);
  uint32_t o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = pack_bf2(x[2 * i] * r * g[2 * i], x[2 * i + 1] * r * g[2 * i + 1]);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int v = sv[k];
    if (v < 0) continue;
    const int row = off[v >> 24] + (v & 0xffffff);
    if (tid == 0) slot[t * 8 + k] = row;
    uint4* d = reinterpret_cast<uint4*>(xs + (size_t)row * KD + tid * 16);
    d[0] = make_uint4(o[0], o[1], o[2], o[3]);
    d[1] = make_uint4(o[4], o[5], o[6], o[7]);
  }
}
__global__ void __launch_bounds__(256, 4) combine_kernel(const __nv_bfloat16* __restrict__ y, const float* __restrict__ gain,
                                                         const int* __restrict__ rows, const float* __restrict__ tw,
                                                         __nv_bfloat16* __restrict__ out) {
  __shared__ float2 red[2][8];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int4 sa = *reinterpret_cast<const int4*>(rows + t * 8), sb = *reinterpret_cast<const int4*>(rows + t * 8 + 4);
  const int sv[8] = {sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w};
  float g[16], acc[16];
  load_gain16(gain + tid * 16, g);
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; k += 2) {
    if (sv[k] < 0 && sv[k + 1] < 0) continue;
    uint32_t u[2][8];
    float ss[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int v = sv[k + h];
      if (v >= 0) {
        const uint4* q = reinterpret_cast<const uint4*>(y + (size_t)v * KD + tid * 16);
        const uint4 a = __ldcs(q), b = __ldcs(q + 1);
        u[h][0] = a.x, u[h][1] = a.y, u[h][2] = a.z, u[h][3] = a.w;
        u[h][4] = b.x, u[h][5] = b.y, u[h][6] = b.z, u[h][7] = b.w;
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) u[h][i] = 0u;
      }
      float a = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float x0 = __uint_as_float(u[h][i] << 16) * g[2 * i];
        const float x1 = __uint_as_float(u[h][i] & 0xffff0000u) * g[2 * i + 1];
        a += x0 * x0;
        a += x1 * x1;
      }
      ss[h] = a;
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
      ss[0] += __shfl_xor_sync(FULL, ss[0], o);
      ss[1] += __shfl_xor_sync(FULL, ss[1], o);
    }
    float2* rb = red[(k >> 1) & 1];
    if (lane == 0) rb[warp] = make_float2(ss[0], ss[1]);
    __syncthreads();
    float t0 = 0.f, t1 = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float2 r = rb[w];
      t0 += r.x;
      t1 += r.y;
    }
    const float w0 = tw[t * 8 + k] * rsqrtf(t0 * (1.f / KD) + 1e-8f);
    const float w1 = tw[t * 8 + k + 1] * rsqrtf(t1 * (1.f / KD) + 1e-8f);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (sv[k] >= 0) {
        acc[2 * i] += w0 * (__uint_as_float(u[0][i] << 16) * g[2 * i]);
        acc[2 * i + 1] += w0 * (__uint_as_float(u[0][i] & 0xffff0000u) * g[2 * i + 1]);
      }
      if (sv[k + 1] >= 0) {
        acc[2 * i] += w1 * (__uint_as_float(u[1][i] << 16) * g[2 * i]);
        acc[2 * i + 1] += w1 * (__uint_as_float(u[1][i] & 0xffff0000u) * g[2 * i + 1]);
      }
    }
  }
  uint32_t o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = pack_bf2(acc[2 * i], acc[2 * i + 1]);
  uint4* d = reinterpret_cast<uint4*>(out + (size_t)t * KD + tid * 16);
  d[0] = make_uint4(o[0], o[1], o[2], o[3]);
  d[1] = make_uint4(o[4], o[5], o[6], o[7]);
}
}
#ifndef PF_NO_HOST
namespace hpfs {
static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static void make_map_s(CUtensorMap* m, void* base, int64_t rows, int box_rows) {
  if (!g_encode) {
    cudaDriverEntryPointQueryResult qr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_encode, cudaEnableDefault, &qr);
    TORCH_CHECK(g_encode != nullptr, "cuTensorMapEncodeTiled not found");
  }
  cuuint64_t dims[2] = {(cuuint64_t)pfs::KD, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)pfs::KD * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_encode(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
}
static pfs::GP fill_gp(torch::Tensor xs, torch::Tensor w, torch::Tensor gs, torch::Tensor cnt, torch::Tensor out,
                      int64_t rt_per_e, int64_t swiglu, int pdl) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(pfs::moe_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, pfs::GEMM_SMEM);
    attr = true;
  }
  pfs::GP p;
  for (int i = 0; i < pfs::NCLASS; ++i) make_map_s(&p.maps[i], xs.data_ptr(), xs.size(0), 16 * (i + 1));
  p.w = w.data_ptr<uint8_t>();
  p.gs = gs.data_ptr<float>();
  p.cnt = cnt.data_ptr<int>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.rt_per_e = (int)rt_per_e;
  p.swiglu = (int)swiglu;
  p.m16 = 16;
  p.m64 = 64;
  p.pdl = pdl;
  p.done13 = nullptr;
  p.waitprev = 0;
  return p;
}

}
#endif
#define SPLIT_ORDER 1
#ifndef PF_NO_HOST
template <typename K, typename G>
static void pdl_launch(K kern, const G& g, int grid, int threads, int smem, cudaStream_t stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, g);
}
// The expert pair as 4 kernels, each a PDL primary of the next: W13 big classes (2 consumer warpgroups),
// W13 small classes (4), W2 big, W2 small (which waits for W2 big before exiting). W13 counts per
// expert in cnt[32:64] (zeroed with cnt), W2's producers wait on them.
void moe_gemm_split(torch::Tensor xs, torch::Tensor inter, torch::Tensor y, torch::Tensor w13, torch::Tensor gs13,
                    torch::Tensor w2, torch::Tensor gs2, torch::Tensor cnt, int64_t grid) {
  auto stream = at::cuda::getCurrentCUDAStream();
  int* done = cnt.data_ptr<int>() + 32;
  pfb::GP a13 = hpfb::fill_gp(xs, w13, gs13, cnt, inter, 32, 1, 1);
  pfs::GP b13 = hpfs::fill_gp(xs, w13, gs13, cnt, inter, 32, 1, 1);
  pfb::GP a2 = hpfb::fill_gp(inter, w2, gs2, cnt, y, 16, 0, 1);
  pfs::GP b2 = hpfs::fill_gp(inter, w2, gs2, cnt, y, 16, 0, 1);
  a13.done13 = b13.done13 = a2.done13 = b2.done13 = done;
  a13.gdw = g_order ? 0 : g_pdl;
  b13.gdw = g_order ? g_pdl : 0;
  a2.gdw = b2.gdw = 0;
#if SPLIT_ORDER
  // W13 big, W2 big, W13 small, W2 small: per (expert, token tile) W13 counts, so W2 big never waits on small
  // classes; W2 big counts its finished tiles in done[4095] and W2 small's CTAs wait for all of them at exit
  a2.waitprev = 2;
  b2.waitprev = 3;
  if (g_order) {  // W13 small first (q order)
    if (g_pdl)
      pdl_launch(pfs::moe_gemm_kernel, b13, (int)grid, pfs::GEMM_THREADS, pfs::GEMM_SMEM, stream);
    else
      pfs::moe_gemm_kernel<<<(int)grid, pfs::GEMM_THREADS, pfs::GEMM_SMEM, stream>>>(b13);
    pdl_launch(pfb::moe_gemm_kernel, a13, (int)grid, pfb::GEMM_THREADS, pfb::GEMM_SMEM, stream);
    pdl_launch(pfb::moe_gemm_kernel, a2, (int)grid, pfb::GEMM_THREADS, pfb::GEMM_SMEM, stream);
  } else {
    if (g_pdl)
      pdl_launch(pfb::moe_gemm_kernel, a13, (int)grid, pfb::GEMM_THREADS, pfb::GEMM_SMEM, stream);
    else
      pfb::moe_gemm_kernel<<<(int)grid, pfb::GEMM_THREADS, pfb::GEMM_SMEM, stream>>>(a13);
    pdl_launch(pfb::moe_gemm_kernel, a2, (int)grid, pfb::GEMM_THREADS, pfb::GEMM_SMEM, stream);
    pdl_launch(pfs::moe_gemm_kernel, b13, (int)grid, pfs::GEMM_THREADS, pfs::GEMM_SMEM, stream);
  }
  pdl_launch(pfs::moe_gemm_kernel, b2, (int)grid, pfs::GEMM_THREADS, pfs::GEMM_SMEM, stream);
#else
  b2.waitprev = 1;
  pfb::moe_gemm_kernel<<<(int)grid, pfb::GEMM_THREADS, pfb::GEMM_SMEM, stream>>>(a13);
  pdl_launch(pfs::moe_gemm_kernel, b13, (int)grid, pfs::GEMM_THREADS, pfs::GEMM_SMEM, stream);
  pdl_launch(pfb::moe_gemm_kernel, a2, (int)grid, pfb::GEMM_THREADS, pfb::GEMM_SMEM, stream);
  pdl_launch(pfs::moe_gemm_kernel, b2, (int)grid, pfs::GEMM_THREADS, pfs::GEMM_SMEM, stream);
#endif
}
#endif
"""

CPP_SRC = r"""void moe_gemm_split(torch::Tensor xs, torch::Tensor inter, torch::Tensor y, torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor gs2, torch::Tensor cnt, int64_t grid);

void qk_prep(torch::Tensor qkv, torch::Tensor pos, torch::Tensor loc, torch::Tensor inv_freq, int64_t rope,
             torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, torch::Tensor zero);
void set_pdl(int64_t v);
void norm_gate(torch::Tensor attn, torch::Tensor qkv, torch::Tensor out);
void boundary_attn(torch::Tensor s, torch::Tensor a, torch::Tensor alpha1, torch::Tensor beta1, torch::Tensor g,
                   torch::Tensor h, torch::Tensor r1);
void boundary_ffn(torch::Tensor s, torch::Tensor a, torch::Tensor r1, torch::Tensor alpha1, torch::Tensor beta1,
                  torch::Tensor f, torch::Tensor gain2, torch::Tensor alpha2, torch::Tensor beta2, torch::Tensor g,
                  torch::Tensor s_out, torch::Tensor h);
void moe_route(torch::Tensor logits, torch::Tensor bias, torch::Tensor local_start, torch::Tensor ids, torch::Tensor tw,
               torch::Tensor slot, torch::Tensor cnt);
void moe_norm_scatter(torch::Tensor p, torch::Tensor gain, torch::Tensor slot, torch::Tensor cnt, torch::Tensor xs);
void moe_combine(torch::Tensor y, torch::Tensor gain, torch::Tensor slot, torch::Tensor cnt, torch::Tensor tw,
                 torch::Tensor out);
void moe_gemm(torch::Tensor xs, torch::Tensor w, torch::Tensor gs, torch::Tensor cnt, torch::Tensor out,
              int64_t rt_per_e, int64_t swiglu, int64_t grid);
void moe_gemm_pair(torch::Tensor xs, torch::Tensor inter, torch::Tensor y, torch::Tensor w13, torch::Tensor gs13,
                   torch::Tensor w2, torch::Tensor gs2, torch::Tensor cnt, int64_t grid);
"""
FUNCS = ["set_pdl", "moe_gemm_split", "qk_prep", "norm_gate", "boundary_attn", "boundary_ffn", "moe_route", "moe_norm_scatter", "moe_combine", "moe_gemm", "moe_gemm_pair"]

_EXT = None


def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        _EXT = load_inline(name="muse_prefill_v15_sl1p15_c1_c3_c4h", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=FUNCS,
                           extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
                           verbose=False)
    return _EXT


LT_SRC = r"""// cuBLASLt with an explicit algorithm configuration for the dense projections: out[m, n] = x[m, k] @ W[n, k]^T,
// BF16 in, FP32 compute, BF16 or FP32 out (the same GEMM torch.mm runs; only cuBLAS's tile, stage, swizzle and
// cluster choice changes). libcublasLt is the copy torch already loaded.
#include <torch/extension.h>
#include <cstdint>
#include <vector>
#include <dlfcn.h>
#include <cuda_runtime.h>
#include <cublasLt.h>

namespace {
struct Api {
  decltype(&cublasLtCreate) create = nullptr;
  decltype(&cublasLtMatmulDescCreate) dcreate = nullptr;
  decltype(&cublasLtMatmulDescSetAttribute) dset = nullptr;
  decltype(&cublasLtMatrixLayoutCreate) lcreate = nullptr;
  decltype(&cublasLtMatmulAlgoInit) init = nullptr;
  decltype(&cublasLtMatmulAlgoConfigSetAttribute) cset = nullptr;
  decltype(&cublasLtMatmulAlgoCheck) check = nullptr;
  decltype(&cublasLtMatmul) mm = nullptr;
};
Api g;
cublasLtHandle_t h = nullptr;
struct Plan {
  cublasLtMatmulDesc_t d;
  cublasLtMatrixLayout_t a, b, c;
  cublasLtMatmulAlgo_t algo;
};
std::vector<Plan> plans;
template <class F> bool sym(void* lib, const char* n, F& f) {
  f = reinterpret_cast<F>(dlsym(lib, n));
  return f != nullptr;
}
}  // namespace

int64_t lt_init() {
  if (h) return 0;
  void* lib = dlopen("libcublasLt.so.13", RTLD_NOW | RTLD_NOLOAD);
  if (!lib) lib = dlopen("libcublasLt.so.13", RTLD_NOW);
  if (!lib) return -1;
  const bool ok = sym(lib, "cublasLtCreate", g.create) && sym(lib, "cublasLtMatmulDescCreate", g.dcreate) &&
                  sym(lib, "cublasLtMatmulDescSetAttribute", g.dset) &&
                  sym(lib, "cublasLtMatrixLayoutCreate", g.lcreate) && sym(lib, "cublasLtMatmulAlgoInit", g.init) &&
                  sym(lib, "cublasLtMatmulAlgoConfigSetAttribute", g.cset) &&
                  sym(lib, "cublasLtMatmulAlgoCheck", g.check) && sym(lib, "cublasLtMatmul", g.mm);
  if (!ok) return -2;
  return g.create(&h) == CUBLAS_STATUS_SUCCESS ? 0 : -3;
}

// A plan for this exact shape with configuration cfg = (algo id, tile, stages, split-K, reduction scheme, swizzle,
// custom option, cluster shape, inner shape) if cuBLASLt accepts it with at most wsmax bytes of workspace; else < 0.
int64_t lt_make(int64_t n, int64_t m, int64_t k, int64_t cf32, std::vector<int64_t> cfg, int64_t wsmax) {
  if (lt_init() != 0 || cfg.size() < 9) return -1;
  Plan p;
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  const cudaDataType_t ct = cf32 ? CUDA_R_32F : CUDA_R_16BF;
  if (g.dcreate(&p.d, CUBLAS_COMPUTE_32F, CUDA_R_32F) || g.dset(p.d, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) ||
      g.dset(p.d, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) || g.lcreate(&p.a, CUDA_R_16BF, k, n, k) ||
      g.lcreate(&p.b, CUDA_R_16BF, k, m, k) || g.lcreate(&p.c, ct, n, m, n))
    return -2;
  if (g.init(h, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, ct, ct, (int)cfg[0], &p.algo)) return -3;
  const uint32_t tile = (uint32_t)cfg[1], stages = (uint32_t)cfg[2], split = (uint32_t)cfg[3],
                 red = (uint32_t)cfg[4], swz = (uint32_t)cfg[5], opt = (uint32_t)cfg[6];
  const uint16_t cl = (uint16_t)cfg[7], inner = (uint16_t)cfg[8];
  if (g.cset(&p.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof tile) ||
      g.cset(&p.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof stages) ||
      g.cset(&p.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split, sizeof split) ||
      g.cset(&p.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof red) ||
      g.cset(&p.algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swz, sizeof swz) ||
      g.cset(&p.algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &opt, sizeof opt) ||
      g.cset(&p.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl, sizeof cl) ||
      g.cset(&p.algo, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &inner, sizeof inner))
    return -4;
  cublasLtMatmulHeuristicResult_t r;
  if (g.check(h, p.d, p.a, p.b, p.c, p.c, &p.algo, &r) != CUBLAS_STATUS_SUCCESS || (int64_t)r.workspaceSize > wsmax)
    return -5;
  plans.push_back(p);
  return (int64_t)plans.size() - 1;
}

int64_t lt_run(int64_t pid, int64_t w, int64_t x, int64_t out, int64_t ws, int64_t wsz, int64_t stream) {
  if (pid < 0 || pid >= (int64_t)plans.size()) return -1;
  Plan& p = plans[pid];
  const float one = 1.f, zero = 0.f;
  return (int64_t)g.mm(h, p.d, &one, (const void*)w, p.a, (const void*)x, p.b, &zero, (void*)out, p.c, (void*)out, p.c,
                       &p.algo, (void*)ws, (size_t)wsz, (cudaStream_t)stream);
}
"""
LT_WS = 32 << 20
# cuBLASLt configurations per (projection, token bucket): (algo id, tile, stages, split-K, reduction scheme, swizzle,
# custom option, cluster shape, inner shape), the fastest few of a local sweep (probes/lt_pf.py). prepare() times
# them on this GPU against torch.mm at the bucket's token count and keeps the fastest when it is clearly faster;
# kernel_fn runs it (or torch.mm) at whatever token count it gets in that bucket.
LT_CANDS = {('qkv', 753): [(66, 165, 35, 1, 0, 1, 2, 5, 0), (66, 126, 35, 1, 0, 0, 0, 2, 0), (66, 126, 35, 1, 0, 1, 0, 2, 0), (66, 126, 35, 1, 0, 0, 0, 5, 0)], ('qkv', 3012): [(66, 496, 35, 1, 0, 1, 5, 2, 0), (66, 496, 35, 1, 0, 0, 5, 2, 0), (66, 496, 35, 1, 0, 0, 7, 2, 0), (66, 496, 35, 1, 0, 1, 7, 2, 0)], ('qkv', 16384): [(66, 240, 35, 1, 0, 1, 6, 5, 0), (66, 240, 35, 1, 0, 0, 6, 5, 0), (66, 24, 35, 1, 0, 1, 6, 5, 0), (66, 425, 35, 1, 0, 0, 7, 3, 0)], ('o', 753): [(66, 20, 35, 1, 0, 1, 2, 5, 0), (66, 20, 35, 1, 0, 0, 3, 5, 0), (66, 20, 35, 1, 0, 1, 3, 5, 0), (66, 20, 35, 1, 0, 0, 1, 2, 0)], ('o', 3012): [(66, 408, 35, 1, 0, 0, 1, 3, 0), (66, 408, 35, 1, 0, 1, 1, 3, 0), (66, 408, 35, 1, 0, 0, 3, 2, 0), (66, 408, 35, 1, 0, 1, 1, 2, 0)], ('o', 16384): [(66, 407, 35, 1, 0, 0, 1, 3, 0), (66, 407, 35, 1, 0, 1, 1, 3, 0), (66, 408, 35, 1, 0, 0, 1, 3, 0), (66, 408, 35, 1, 0, 1, 1, 3, 0)], ('poolrouter', 753): [(66, 218, 35, 1, 0, 1, 6, 5, 0), (66, 218, 35, 1, 0, 1, 4, 5, 0), (66, 218, 35, 1, 0, 0, 6, 5, 0), (66, 218, 35, 1, 0, 0, 4, 5, 0)], ('unpooler', 753): [(66, 32, 35, 1, 0, 0, 5, 3, 0), (66, 31, 35, 1, 0, 0, 4, 5, 0), (66, 32, 35, 1, 0, 0, 5, 5, 0), (66, 32, 35, 1, 0, 0, 5, 2, 0)], ('unpooler', 3012): [(66, 408, 35, 1, 0, 1, 1, 3, 0), (66, 408, 35, 1, 0, 0, 1, 3, 0), (66, 501, 35, 1, 0, 0, 7, 5, 0), (66, 423, 35, 1, 0, 0, 5, 3, 0)], ('unpooler', 16384): [(66, 409, 35, 1, 0, 0, 1, 3, 0), (66, 420, 35, 1, 0, 0, 7, 3, 0), (66, 419, 35, 1, 0, 0, 5, 3, 0), (66, 410, 35, 1, 0, 0, 5, 3, 0)], ('pooler', 3012): [(66, 24, 35, 1, 0, 1, 6, 5, 0), (66, 24, 35, 1, 0, 0, 6, 5, 0), (66, 24, 35, 1, 0, 0, 7, 5, 0)], ('pooler', 16384): [(66, 503, 35, 1, 0, 0, 5, 3, 0), (66, 503, 35, 1, 0, 0, 7, 3, 0), (66, 24, 35, 1, 0, 0, 6, 5, 0), (66, 24, 35, 1, 0, 1, 6, 5, 0)], ('router', 3012): [(66, 402, 35, 1, 0, 0, 7, 2, 0), (66, 402, 35, 1, 0, 1, 5, 3, 0), (66, 402, 35, 1, 0, 0, 3, 2, 0), (66, 402, 35, 1, 0, 1, 1, 3, 0)], ('router', 16384): [(66, 24, 35, 1, 0, 0, 6, 5, 0), (66, 24, 35, 1, 0, 1, 6, 5, 0), (66, 408, 35, 1, 0, 0, 3, 3, 0), (66, 24, 35, 1, 0, 0, 7, 5, 0)]}
LT_BUCKETS = ((512, 1024, 753), (2048, 4096, 3012), (8192, 1 << 20, 16384))  # (lo, hi]: tuned at
LT_BUDGET_S = 90
_LT = None


def _lt():
    global _LT
    if _LT is None:
        from torch.utils.cpp_extension import load_inline
        inc = []
        try:
            import nvidia.cu13
            from os import path as _p
            d = _p.join(list(nvidia.cu13.__path__)[0], "include")
            if _p.isdir(d):
                inc.append(d)
        except Exception:
            pass
        _LT = load_inline(name="muse_prefill_lt_v15", cpp_sources=LT_SRC, with_cuda=True, extra_include_paths=inc,
                          functions=["lt_init", "lt_make", "lt_run"], extra_cflags=["-O2"], verbose=False)
    return _LT


def _lt_bucket(m):
    for lo, hi, mt in LT_BUCKETS:
        if lo < m <= hi:
            return mt
    return None


def _lt_graph(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return g


def _lt_prepare(st):
    """Per projection and bucket, the fastest correct candidate when it beats torch.mm by 1% (cold-L2 replays)."""
    import time
    st["lt_cfg"], st["lt_plan"] = {}, {}
    try:
        ext = _lt()
        if ext.lt_init() != 0:
            return
    except Exception:
        return
    dev = st["sms_dev"]
    st["lt_ws"] = torch.empty(LT_WS, dtype=torch.uint8, device=dev)
    flush = torch.empty(64 << 20, dtype=torch.int32, device=dev)
    gen = torch.Generator(device=dev).manual_seed(1234)
    t_start = time.time()
    for (name, mt), cands in LT_CANDS.items():
        if time.time() - t_start > LT_BUDGET_S:
            break
        w, f32 = st["lt_w"][name]
        n, k = w.shape
        x = torch.randn((mt, k), generator=gen, device=dev).to(torch.bfloat16)
        odt = torch.float32 if f32 else torch.bfloat16
        ref = torch.mm(x, w.t(), out_dtype=torch.float32)
        tol = (1e-4 if f32 else 1e-2) * ref.abs().max().item()
        out = torch.empty((mt, n), dtype=odt, device=dev)
        ok = []
        for cfg in cands:
            pid = ext.lt_make(n, mt, k, f32, list(cfg), LT_WS)
            if pid < 0:
                continue
            out.fill_(float("nan"))
            if ext.lt_run(pid, w.data_ptr(), x.data_ptr(), out.data_ptr(), st["lt_ws"].data_ptr(), LT_WS,
                          torch.cuda.current_stream().cuda_stream) != 0:
                continue
            torch.cuda.synchronize()
            if bool(torch.isfinite(out).all()) and (out.float() - ref).abs().max().item() <= tol:
                ok.append((cfg, pid))
        if not ok:
            continue
        base = (lambda: torch.mm(x, w.t(), out_dtype=torch.float32)) if f32 else (lambda: torch.mm(x, w.t()))
        gs = [_lt_graph(base)] + [_lt_graph(lambda pid=pid: ext.lt_run(
            pid, w.data_ptr(), x.data_ptr(), out.data_ptr(), st["lt_ws"].data_ptr(), LT_WS,
            torch.cuda.current_stream().cuda_stream)) for _, pid in ok]
        reps = 15 if mt * n * k < 2**36 else 7
        ts = [[] for _ in gs]
        for r in range(reps + 2):
            for i, g in enumerate(gs):
                flush.sum()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                g.replay()
                e1.record()
                e1.synchronize()
                if r >= 2:
                    ts[i].append(e0.elapsed_time(e1))
        med = [sorted(t)[len(t) // 2] for t in ts]
        best = min(range(1, len(gs)), key=lambda i: med[i])
        if med[best] < 0.99 * med[0]:
            st["lt_cfg"][(name, mt)] = ok[best - 1][0]
        del gs
    del flush
    torch.cuda.empty_cache()


def _dense(st, name, x):
    """x [m, k] @ W[n, k]^T through the bucket's cuBLASLt configuration, else torch.mm (FP32 out for the router)."""
    w, f32 = st["lt_w"][name]
    m = x.shape[0]
    key = (name, m)
    pid = st["lt_plan"].get(key)
    if pid is None:
        cfg = st["lt_cfg"].get((name, _lt_bucket(m)))
        pid = -1
        if cfg is not None and x.is_contiguous():
            pid = _lt().lt_make(w.shape[0], m, w.shape[1], f32, list(cfg), LT_WS)
        st["lt_plan"][key] = pid
    if pid >= 0 and x.is_contiguous() and x.data_ptr() % 16 == 0:
        out = torch.empty((m, w.shape[0]), dtype=torch.float32 if f32 else torch.bfloat16, device=x.device)
        if _lt().lt_run(pid, w.data_ptr(), x.data_ptr(), out.data_ptr(), st["lt_ws"].data_ptr(), LT_WS,
                        torch.cuda.current_stream().cuda_stream) == 0:
            return out
    return torch.mm(x, w.t(), out_dtype=torch.float32) if f32 else torch.mm(x, w.t())


try:
    from sgl_kernel.flash_attn import flash_attn_with_kvcache as _fa3
except Exception:  # not installed (local runs): a slow, graph-safe PyTorch attention instead
    _fa3 = None


# Where each E2M1 bit goes in a thread's 32-bit word: the bit at position x = (6, 7, 8, 15)[b] + 16 h of
# the kernel's extraction j (w & M, (w << 4) & M, rotr(w, 6) & M, (w << 6) & 0x80C080C0 | (w >> 2) &
# 0x01000100, M = 0x81C081C0) leaves bf16x2 registers whose halves are e2m1 * 2^-126.
def _src_bits():
    src = {}
    for j in range(4):
        for h in range(2):
            for b in range(4):
                x = (6, 7, 8, 15)[b] + 16 * h
                src[(j, h, b)] = (x, x - 4, (x + 6) % 32, x + 2 if x in (8, 24) else x - 6)[j]
    assert len(set(src.values())) == 32 and min(src.values()) >= 0 and max(src.values()) < 32
    return src


_SRC = _src_bits()


def _pack_expert(codes, sf, interleave):
    """codes uint8 [R, 2048] (two E2M1 per byte, low nibble first), sf uint8 [R, 256] ->
    uint8 [R/256, NKT, 9216]: per (256-row tile, 64-wide k-tile) and per 16-row slice (warp q of
    m64 block wg): its A fragments (codes [lane][k16 step], 512 B), then its block scales
    ([g][step pair], 64 B). The same bits, reordered."""
    dev = codes.device
    R = codes.shape[0]
    nib = torch.stack((codes & 15, codes >> 4), -1).view(R, 2 * codes.shape[1])
    if interleave:  # 16-row slice 4 blk + q of tile rt: gate rows 8 cg..8 cg+7, then up rows 8 cg..8 cg+7
        # with cg = 16 rt + 8 (blk >> 1) + 2 q + (blk & 1): warp q's two blocks give it 16 adjacent columns
        a = lambda n, d: torch.arange(n, device=dev).view([n if i == d else 1 for i in range(5)])
        cg = 16 * a(R // 256, 0) + 8 * (a(4, 1) >> 1) + 2 * a(4, 2) + (a(4, 1) & 1)
        perm = (a(2, 3) * (R // 2) + 8 * cg + a(8, 4)).reshape(R)
        nib, sf = nib[perm], sf[perm]
    RT = R // 256
    # rows: rt | wg(4) | q(4) | jr(2) | g(8); k: kt | s(4) | jc(2) | c(4) | h(2)
    n = nib.view(RT, 4, 4, 2, 8, NKT, 4, 2, 4, 2)
    n = n.permute(0, 5, 1, 2, 4, 8, 6, 3, 7, 9).to(torch.int64)  # [rt, kt, wg, q, g, c, s, jr, jc, h]
    word = torch.zeros(n.shape[:7], dtype=torch.int64, device=dev)
    for (j, h, b), pos in _SRC.items():
        word |= ((n[..., j % 2, j // 2, h] >> b) & 1) << pos
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32).contiguous()
    cb = word.view(torch.uint8).view(RT, NKT, 4, 4, 512)
    # scales: rows as above, k16 blocks: kt | sp(2) | so(2) -> [rt, kt, wg, q, g, sp, so, jr]
    s = sf.reshape(RT, 4, 4, 2, 8, NKT, 2, 2).permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous()
    sb = s.view(RT, NKT, 4, 4, 64)
    return torch.cat((cb, sb), dim=4).reshape(RT, NKT, WCHUNK).contiguous()


def _scales_fast_ok(sf):
    """The kernel's E4M3 -> BF16 scale conversion takes positive normal scales."""
    b = sf.view(torch.uint8)
    return not bool(((b & 0x80) != 0).any()) and not bool(((b & 0x78) == 0).any())


def _residual(gate):
    w = gate.float() / 0.3
    beta = torch.sigmoid(w)
    return torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3)).contiguous(), beta.contiguous()


def prepare(weights):
    ext = _ext()
    dev = weights["qkv_gate"].device
    st = {"w": weights}
    st["dense"] = {k: weights[k].contiguous() for k in ("qkv_gate", "o", "pooler", "unpooler")}
    router = weights["router"].float()
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    # up to FUSE_T tokens, the pooler and the router as one GEMM: rows pooler | router hi | router lo
    st["pool_router"] = torch.cat([weights["pooler"], hi, lo], 0).contiguous()  # [4608, 8192]
    st["router_bias"] = weights["router_bias"].float().contiguous()
    st["a1"], st["b1"] = _residual(weights["attn_residual_gate"])
    st["a2"], st["b2"] = _residual(weights["ffn_residual_gate"])
    for k in ("pre_ffn_norm", "pre_expert_norm", "post_ffn_norm", "next_pre_attn_norm", "post_expert_norm"):
        st["g_" + k] = (1.0 + weights[k].float()).contiguous()
    st["inv_freq"] = (1.0 / (500000.0 ** (torch.arange(0, 64, 2, device=dev).float() / 64))).contiguous()
    st["fast"] = _scales_fast_ok(weights["w13_sf"]) and _scales_fast_ok(weights["w2_sf"])
    if st["fast"]:
        E = weights["w13"].shape[0]
        st["w13p"] = torch.stack([_pack_expert(weights["w13"][e], weights["w13_sf"][e].view(torch.uint8), True)
                                  for e in range(E)]).contiguous()
        st["w2p"] = torch.stack([_pack_expert(weights["w2"][e], weights["w2_sf"][e].view(torch.uint8), False)
                                 for e in range(E)]).contiguous()
    st["gs13"] = weights["w13_gs"].float().contiguous()
    st["gs2"] = weights["w2_gs"].float().contiguous()
    st["sms"] = torch.cuda.get_device_properties(dev).multi_processor_count
    st["router_hilo"] = torch.cat([hi, lo], 0).contiguous()  # [512, 8192]
    st["lt_w"] = {"qkv": (st["dense"]["qkv_gate"], 0), "o": (st["dense"]["o"], 0), "poolrouter": (st["pool_router"], 1),
                  "pooler": (st["dense"]["pooler"], 0), "router": (st["router_hilo"], 1),
                  "unpooler": (st["dense"]["unpooler"], 0)}
    st["sms_dev"] = dev
    torch.cuda.synchronize()
    _lt_prepare(st)
    torch.cuda.synchronize()
    return st


def _attention_torch(q8, data, cfg):
    """FP8 queries (x qk_scale_factor) against the FP8 cache, through every position the page table
    can hold, masked (graph-safe, no host reads; slow: for local runs without sgl_kernel)."""
    B, L = cfg["batch"], cfg["q_len"]
    page, W = cfg["page_size"], cfg["window"]
    table = data["page_table"].long()
    S = table.shape[1] * page
    t = torch.arange(S, device=q8.device)
    pos = data["positions"].view(B, L)
    kf = data["k_cache"].view(-1, 2, 64)
    vf = data["v_cache"].view(-1, 2, 64)
    out = torch.empty((B * L, 16, 64), dtype=torch.bfloat16, device=q8.device)
    scale = cfg["sm_scale"]
    for b in range(B):
        rows = table[b].clamp(min=0)[t // page] * page + t % page
        k = (kf[rows].float() * data["k_scale"]).to(torch.bfloat16).transpose(0, 1)  # [2, S, 64]
        v = (vf[rows].float() * data["v_scale"]).to(torch.bfloat16).transpose(0, 1)
        for c in range(0, L, 256):
            j = slice(c, min(c + 256, L))
            q = (q8[b * L + c: b * L + j.stop].float() * cfg["qk_scale_factor"]).to(torch.bfloat16)
            q = q.view(-1, 2, 8, 64).permute(1, 2, 0, 3)  # [2, 8, n, 64]
            vis = t[None, :] <= pos[b, j][:, None]
            if W:
                vis &= t[None, :] > pos[b, j][:, None] - W
            o = torch.nn.functional.scaled_dot_product_attention(
                q, k[:, None], v[:, None], attn_mask=vis[None, None], scale=scale)  # [2, 8, n, 64]
            out[b * L + c: b * L + j.stop] = o.permute(2, 0, 1, 3).reshape(-1, 16, 64)
    return out


def _attention(q8, data, cfg):
    if os.environ.get("PF_ATTN") == "skip":  # local timing of everything else only
        return torch.zeros((cfg["tokens"], 16, 64), dtype=torch.bfloat16, device=q8.device)
    if _fa3 is None or os.environ.get("PF_ATTN") == "torch":
        return _attention_torch(q8, data, cfg)
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    window = cfg["window"]
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, 2),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, 2))
    out = _fa3(q=q8.view(tokens, 16, 64), k_cache=data["k_cache"], v_cache=data["v_cache"],
               page_table=data["page_table"], cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"],
               max_seqlen_q=length, softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
               window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data["scheduler_metadata"],
               **descale, **({"num_splits": 2} if not window and length >= 8192 and data["scheduler_metadata"] is None else {}))
    if isinstance(out, tuple):
        out = out[0]
    return out.reshape(tokens, 16, 64).to(torch.bfloat16).contiguous()


def _experts_ref(p, ids, tw, local_start, w, g_pre, g_post):
    """Plain PyTorch experts (weights the kernel's fast scale path doesn't take)."""
    x = p.float()
    x = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * g_pre).to(torch.bfloat16)
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    local = (ids.long() - local_start.long()) % 256
    for e in range(LOCAL_EXPERTS):
        g = (tw * (local == e)).sum(-1)
        w13 = dequantize(w["w13"][e], w["w13_sf"][e], w["w13_gs"][e]).to(torch.bfloat16)
        hh = (x @ w13.T).float()
        inter = (torch.nn.functional.silu(hh[:, :D_EXPERT]) * hh[:, D_EXPERT:]).to(torch.bfloat16)
        w2 = dequantize(w["w2"][e], w["w2_sf"][e], w["w2_gs"][e]).to(torch.bfloat16)
        y = (inter @ w2.T).float() * g_post
        out += g[:, None] * y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8)
    return out.to(torch.bfloat16)


_PDL = 1
_PDL_T = 2048  # PDL glue launches up to this many tokens
_QORD_T = 1 << 30  # W13 small first above this many tokens


def kernel_fn(data, st):
    cfg = data["config"]
    T = cfg["tokens"]
    dev = data["stream"].device
    ext = _ext()
    pdl = _PDL if T <= _PDL_T else 0
    ext.set_pdl(pdl | (2 if T > _QORD_T else 0))
    if pdl:  # zeroed by qk_prep
        cnt = torch.empty(LOCAL_EXPERTS + 4096, dtype=torch.int32, device=dev)
        zero = cnt
    else:
        zero = torch.empty(0, dtype=torch.int32, device=dev)
    # attention
    qkv = _dense(st, "qkv", data["attn_input"])
    q8 = torch.empty((T, 16, 64), dtype=torch.float8_e4m3fn, device=dev)
    ext.qk_prep(qkv, data["positions"], data["cache_loc"], st["inv_freq"], 1 if cfg["rope_theta"] else 0,
                data["k_scale"], data["v_scale"], q8, data["k_cache"], data["v_cache"], zero)
    attn = _attention(q8, data, cfg)
    o_in = torch.empty((T, 1024), dtype=torch.bfloat16, device=dev)
    ext.norm_gate(attn, qkv, o_in)
    a = _dense(st, "o", o_in)
    h = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    r1 = torch.empty((T,), dtype=torch.float32, device=dev)  # stream1 is recomputed from these by boundary_ffn
    ext.boundary_attn(data["stream"], a, st["a1"], st["b1"], st["g_pre_ffn_norm"], h, r1)
    # router and routing
    if T <= FUSE_T:  # one FP32-output GEMM for both (p kept in FP32: the scatter normalizes it)
        pr = _dense(st, "poolrouter", h)
        p, logits = pr[:, :D_EXPERT], pr[:, D_EXPERT:]
    else:
        logits = _dense(st, "router", h)  # [T, 512] FP32: hi | lo
    ids = torch.empty((T, 8), dtype=torch.int32, device=dev)
    tw = torch.empty((T, 8), dtype=torch.float32, device=dev)
    slot = torch.empty((T, 8), dtype=torch.int32, device=dev)
    if not pdl:
        cnt = torch.zeros(LOCAL_EXPERTS + 4096, dtype=torch.int32, device=dev)  # counts | W13 tiles done per (expert, token tile) | W2 big tiles done
    ext.moe_route(logits, st["router_bias"], data["local_start"], ids, tw, slot, cnt)
    if T > FUSE_T:
        p = _dense(st, "pooler", h)
    if st["fast"]:
        xs = torch.empty((T * 8, D_EXPERT), dtype=torch.bfloat16, device=dev)
        ext.moe_norm_scatter(p, st["g_pre_expert_norm"], slot, cnt, xs)
        inter = torch.empty((T * 8, D_EXPERT), dtype=torch.bfloat16, device=dev)
        y = xs  # W2's output reuses the sorted input buffer (an expert's rows once its W13 tiles are done)
        ext.moe_gemm_split(xs, inter, y, st["w13p"], st["gs13"], st["w2p"], st["gs2"], cnt, st["sms"])
        moe = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
        ext.moe_combine(y, st["g_post_expert_norm"], slot, cnt, tw, moe)
    else:
        moe = _experts_ref(p, ids, tw, data["local_start"], st["w"], st["g_pre_expert_norm"], st["g_post_expert_norm"])
    f = _dense(st, "unpooler", moe)
    stream2 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    hidden = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    ext.boundary_ffn(data["stream"], a, r1, st["a1"], st["b1"], f, st["g_post_ffn_norm"], st["a2"], st["b2"],
                     st["g_next_pre_attn_norm"], stream2, hidden)
    return hidden, stream2, ids
