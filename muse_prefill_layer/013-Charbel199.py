# okc: problem=muse_prefill_layer
# Portions adapted from https://github.com/keell0renz/muse-open-kernel-challenge (Apache-2.0, (c) 2026 team keell0renz
# (Bohdan Agarkov)), which carries ZhimaoL/sglang okc_patch _cuda_src_fmha.py (fmha7, N72; Apache-2.0); modified.
"""Muse Spark decoder layer at prefill shapes (T = B x q_len tokens, T > 32; scored: 753, 3012, 16384) on one H200.

Design
  * Projections on cuBLAS / cuBLASLt with shape-picked algorithms (no workspace where possible, so the CUDA graph has no
    memset nodes) and a CUTLASS sm90 pingpong GEMM for the o / unpooler projections at two T ranges.
  * qk_prep: QK-norm, RoPE, FP8 q and the FP8 K / V cache store in one kernel.
  * Attention: fmha7 (ZhimaoL's FP8 flash attention, ported via keell0renz; see ZH_SRC) on K / V gathered from the paged
    cache into 128-key blocks, with o_norm * sigmoid(gate) fused into its epilogue (or into the split-KV merge).
    Numerics: QK in an F16 wgmma accumulator, softmax max / sums in FP32, exp2 on MUFU ex2.approx.f16x2 except a per-kernel
    set of 3-6 of the 16 column groups, which run a Cody-Waite + degree-3 f16x2 polynomial on the FMA pipe (FA4-style
    MUFU offload; max rel error 5.6e-4, below MUFU's 9.8e-4; no piecewise-linear exp), P in E4M3, PV and the row sums
    in FP32, split-KV partials in FP32.
  * Residual boundaries as row kernels; from T 2048 the FP32 stream1 never goes through DRAM (bnd1 stores h and one
    rsqrt per row, bnd2 recomputes stream1 bit-identically). Dead rows are discarded from L2 (no write-back).
  * Pooler + router (BF16 hi + lo rows) as one GEMM with FP32 output, then routing + the pre-expert RMSNorm, written
    straight into the expert GEMM's swizzled input layout from T 256 (with the per-expert route count folded in).
  * Experts: two persistent warp-specialized grouped GEMMs (pf_gemm) dequantizing NVFP4 in registers (exact), wgmma with
    the dequantized weights as the register A operand; GEMM2 launches as a PDL secondary of GEMM1 and, up to T 4096,
    starts each token group as soon as GEMM1's tiles for it are done.
  * Every kernel launch is shape-only (CUDA-graph capturable); glue kernels chain with PDL.

Dispatch (T = tokens)
  qkv GEMM        cuBLAS; T >= 1024: cuBLASLt heuristic #0 without workspace
  qk_prep         T <= 512: one 640-thread block per token; above: one warp per token
  attention       gather_kp + fmha7 (3 or 4 consumer warpgroups, S key splits: _zh_pick); S > 1: + combine_ng
  o GEMM          T 720-768, 2944-3100: CUTLASS; T 2048-32768: a recorded cuBLASLt winner if offered; else as qkv
  attn boundary   T < 2048: boundary_row (stream1 + h); T >= 2048: bnd1 (h + r1)
  pooler+router   one GEMM, FP32 out, as qkv
  routing         T < 256: route_norm_comb, count_kernel, pf_scatter; T >= 256: route_norm_comb2 + norm_scatter
  experts         pf_gemm G1 (silu * mul epilogue) -> pf_gemm G2 -> post6 (post-expert norm + weighted sum)
  unpooler GEMM   T 720-768: CUTLASS; T 4096-20000: a recorded cuBLASLt winner if offered; else as qkv
  FFN boundary    T < 2048: SGLang's FusedPostNormResidualPreNorm; T >= 2048: bnd2
"""

import os
from concurrent.futures import ThreadPoolExecutor
from typing import TypedDict

import torch
from torch import nn
from torch.utils.cpp_extension import load_inline

from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.srt.layers.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl


class Weights(TypedDict):
    qkv_gate: torch.Tensor            # bfloat16 [2304, 8192]: q 16x64, k 2x64, v 2x64, output gate 16x64
    o: torch.Tensor                   # bfloat16 [8192, 1024]
    attn_residual_gate: torch.Tensor  # bfloat16 [8192], the post-attention residual gate's weight
    pre_ffn_norm: torch.Tensor        # bfloat16 [8192] (applied as 1 + w)
    router: torch.Tensor              # float32 [256, 8192]
    router_bias: torch.Tensor         # float32 [256], added to the scores only to choose experts
    pooler: torch.Tensor              # bfloat16 [4096, 8192]
    pre_expert_norm: torch.Tensor     # bfloat16 [4096] (applied as 1 + w)
    w13: torch.Tensor                 # uint8 [32, 8192, 2048]: this GPU's experts, gate then up rows, packed E2M1
    w13_sf: torch.Tensor              # float8_e4m3fn [32, 8192, 256]
    w13_gs: torch.Tensor              # float32 [32]
    w2: torch.Tensor                  # uint8 [32, 4096, 2048]
    w2_sf: torch.Tensor               # float8_e4m3fn [32, 4096, 256]
    w2_gs: torch.Tensor               # float32 [32]
    post_expert_norm: torch.Tensor    # bfloat16 [4096] (applied as 1 + w, before normalizing)
    unpooler: torch.Tensor            # bfloat16 [8192, 4096]
    post_ffn_norm: torch.Tensor       # bfloat16 [8192] (applied as 1 + w, before normalizing)
    ffn_residual_gate: torch.Tensor   # bfloat16 [8192]
    next_pre_attn_norm: torch.Tensor  # bfloat16 [8192], the next layer's input norm (applied as 1 + w)


class Config(TypedDict):
    batch: int            # B sequences
    q_len: int            # L new tokens per sequence (causal inside the block)
    tokens: int           # T = B * L, request-major
    hidden: int           # 8192
    num_q_heads: int      # 16 per GPU under TP8
    num_kv_heads: int     # 2
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases, 64 in one test
    window: int           # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
    rope_theta: float     # 500000 on sliding-window layers (interleaved RoPE); 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value
    n_experts: int        # 256
    top_k: int            # 8
    local_experts: int    # 32: this GPU computes experts local_start .. local_start + 31


class Inputs(TypedDict):
    stream: torch.Tensor      # float32 [T, 8192], the residual stream
    attn_input: torch.Tensor  # bfloat16 [T, 8192], the normalized stream (the previous layer's boundary wrote it)
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    positions: torch.Tensor   # int64 [T], each new token's position
    cache_loc: torch.Tensor   # int64 [T], each new token's flat cache row
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor   # int32 [B+1], 0, L, 2L, ...
    scheduler_metadata: torch.Tensor | None
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor     # float32 []
    page_table: torch.Tensor  # int32 [B, max_pages], physical page of each logical page (-1 unused)
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
    local_start: torch.Tensor # int32 [1], this GPU's first expert (a multiple of 32; its weights are w13[0], ...)
    config: Config


HIDDEN = 8192
D_EXPERT = 4096
TOP_K = 8
LOCAL_EXPERTS = 32
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0
ROUTER_MULTIPLIER = 0.1767766952966369
ROUTE_EPS = 1e-15
CFLAGS = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]


# ---------------------------------------------------------------------------------------------------------------------
# Glue kernels: qk_prep, routing, residual boundaries (+ the cuBLASLt algorithm picker, host only)
# ---------------------------------------------------------------------------------------------------------------------
GLUE_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <c10/cuda/CUDAException.h>
#include <stdint.h>
#include <tuple>

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// block-wide sum (every thread gets the total); red: 32 floats of shared memory
template <int NT>
__device__ __forceinline__ float block_sum(float v, float* red) {
  v = warp_sum(v);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  if (l == 0) red[w] = v;
  __syncthreads();
  float r = (l < NT / 32) ? red[l] : 0.f;
  r = warp_sum(r);
  __syncthreads();
  return r;
}

__device__ __forceinline__ void bf16x8_to_f(const uint4& u, float* f) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) { float2 t = __bfloat1622float2(h[i]); f[2 * i] = t.x; f[2 * i + 1] = t.y; }
}

__device__ __forceinline__ uint4 f_to_bf16x8(const float* f) {
  uint4 u;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) h[i] = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
  return u;
}

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
// drop dead intermediates from L2 (no DRAM write-back of their dirty lines, which otherwise steals bandwidth from
// the DRAM-bound MoE GEMMs when they evict them); the data must never be read again; base 128-B aligned
__device__ __forceinline__ void l2_discard_lines(const void* base, int nlines, int tid, int nthr) {
  const char* b = reinterpret_cast<const char*>(base);
  for (int i = tid; i < nlines; i += nthr) asm volatile("discard.global.L2 [%0], 128;" :: "l"(b + (size_t)i * 128) : "memory");
}

// ---- QK-norm + RoPE + FP8 q + K/V cache store ------------------------------------------------------------------
// grid T, block 640 (20 warps): warps 0-15 the q heads, 16-17 the k heads, 18-19 the v heads; lane l owns the
// interleaved pair (2l, 2l+1) of its head. Per-head RMSNorm (no weight, eps) on q and k, interleaved RoPE (sliding
// layers) from the [P, 64] cos | sin table, all in FP32; q -> FP8 (the qk scale factor is folded into the
// softmax scale), k / k_scale and v / v_scale -> FP8 into the cache rows cache_loc[t] (2 heads x 64 each).
__global__ void __launch_bounds__(640) qk_prep_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int64_t* __restrict__ pos, const float* __restrict__ cos_sin,
    const int64_t* __restrict__ loc, const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    __nv_fp8x2_storage_t* __restrict__ q8, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, int rope, float eps) {
  const int t = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31;
  float c = 1.f, sn = 0.f, sc = 1.f;
  int64_t row = 0;
  if (rope && w < 18) {
    const float* cs = cos_sin + (size_t)pos[t] * 64;
    c = cs[l];
    sn = cs[32 + l];
  }
  if (w >= 16) {
    row = loc[t];
    sc = w < 18 ? k_scale[0] : v_scale[0];
  }
  const int col = w < 16 ? w * 64 : (w < 18 ? 1024 + (w - 16) * 64 : 1152 + (w - 18) * 64);
  pdl_wait();  // the qkv projection
  pdl_trigger();   // gather_kp's cached-key blocks need nothing from this kernel
  const __nv_bfloat162 xv = __ldcg(reinterpret_cast<const __nv_bfloat162*>(qkv + (size_t)t * 2304 + col) + l);
  float x0 = __low2float(xv), x1 = __high2float(xv);
  if (w < 18) {
    const float r = rsqrtf(warp_sum(x0 * x0 + x1 * x1) * (1.f / 64.f) + eps);
    x0 *= r;
    x1 *= r;
    if (rope) {
      const float y0 = x0 * c - x1 * sn, y1 = x0 * sn + x1 * c;
      x0 = y0;
      x1 = y1;
    }
  }
  if (w < 16) {
    q8[(size_t)t * 512 + w * 32 + l] = __nv_cvt_float2_to_fp8x2(make_float2(x0, x1), __NV_SATFINITE, __NV_E4M3);
  } else {
    uint8_t* dst = (w < 18 ? kc : vc) + row * 128 + ((w - 16) & 1) * 64;
    reinterpret_cast<__nv_fp8x2_storage_t*>(dst)[l] =
        __nv_cvt_float2_to_fp8x2(make_float2(x0 / sc, x1 / sc), __NV_SATFINITE, __NV_E4M3);
  }
}

// ---- qk_prep for T > 512: one warp per token --------------------------------------------------------------------
// block 256 (8 tokens). Lane l loads the 16-byte chunks c = 32 i + l (i 0..3: q, 8 elements of head c / 8 at offset
// 8 (l % 8)) and chunk 128 + l (lanes 0-15: k heads 0-1, lanes 16-31: v heads 0-1). Every chunk of a lane sits at the
// same offset in its head, so the lane's RoPE pairs j = 4 (l % 8) + 0..3 (one float4 of cos, one of sin) serve all
// its chunks. Per-head RMS: 8-element partial sums + xor-shuffles over the head's 8 lanes. FP32 math as qk_prep_kernel.
__device__ __forceinline__ void bf16x8_to_f2(const uint4& u, float* f) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 v = __bfloat1622float2(h[i]);
    f[2 * i] = v.x;
    f[2 * i + 1] = v.y;
  }
}

__device__ __forceinline__ uint2 f8_to_e4m3x8(const float* f, float div) {
  uint2 o;
  uint16_t* h = reinterpret_cast<uint16_t*>(&o);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    h[i] = __nv_cvt_float2_to_fp8x2(make_float2(f[2 * i] / div, f[2 * i + 1] / div), __NV_SATFINITE, __NV_E4M3);
  return o;
}

__device__ __forceinline__ uint2 f8_to_e4m3x8(const float* f) {
  uint2 o;
  uint16_t* h = reinterpret_cast<uint16_t*>(&o);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    h[i] = __nv_cvt_float2_to_fp8x2(make_float2(f[2 * i], f[2 * i + 1]), __NV_SATFINITE, __NV_E4M3);
  return o;
}

// x[8] of one head chunk: RMS over the head (8 lanes) then interleaved RoPE with this lane's 4 (cos, sin) pairs
__device__ __forceinline__ void head_norm_rope(float* x, float eps, int rope, const float4& c4, const float4& s4) {
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float r = rsqrtf(ss * (1.f / 64.f) + eps);
#pragma unroll
  for (int k = 0; k < 8; ++k) x[k] *= r;
  if (rope) {
    const float cc[4] = {c4.x, c4.y, c4.z, c4.w}, sn[4] = {s4.x, s4.y, s4.z, s4.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float x0 = x[2 * j], x1 = x[2 * j + 1];
      x[2 * j] = x0 * cc[j] - x1 * sn[j];
      x[2 * j + 1] = x0 * sn[j] + x1 * cc[j];
    }
  }
}

__global__ void __launch_bounds__(256) qk_prep_pf_kernel(
    const __nv_bfloat16* __restrict__ qkv, const int64_t* __restrict__ pos, const float* __restrict__ cos_sin,
    const int64_t* __restrict__ loc, const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    uint8_t* __restrict__ q8, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, int T, int rope, float eps) {
  const int t = blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
  if (t >= T) return;
  // step inputs no kernel of this step writes: before the wait
  float4 c4 = make_float4(1.f, 1.f, 1.f, 1.f), s4 = make_float4(0.f, 0.f, 0.f, 0.f);
  if (rope) {
    const float* cs = cos_sin + (size_t)pos[t] * 64 + 4 * (l & 7);
    c4 = *reinterpret_cast<const float4*>(cs);
    s4 = *reinterpret_cast<const float4*>(cs + 32);
  }
  const int64_t row = loc[t];
  const float sc = l < 16 ? k_scale[0] : v_scale[0];
  pdl_wait();  // the qkv projection
  pdl_trigger();   // gather_kp's cached-key blocks need nothing from this kernel
  const uint4* src = reinterpret_cast<const uint4*>(qkv + (size_t)t * 2304);
  uint4 raw[5];
#pragma unroll
  for (int i = 0; i < 4; ++i) raw[i] = __ldcg(src + i * 32 + l);
  raw[4] = __ldcg(src + 128 + l);
  uint2* qo = reinterpret_cast<uint2*>(q8 + (size_t)t * 1024);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float x[8];
    bf16x8_to_f2(raw[i], x);
    head_norm_rope(x, eps, rope, c4, s4);
    qo[i * 32 + l] = f8_to_e4m3x8(x);
  }
  float x[8];
  bf16x8_to_f2(raw[4], x);
  if (l < 16) head_norm_rope(x, eps, rope, c4, s4);  // k (the 16 lanes of a half-warp: xor 1 / 2 / 4 stay inside)
  uint8_t* dst = (l < 16 ? kc : vc) + row * 128 + (l & 15) * 8;
  *reinterpret_cast<uint2*>(dst) = f8_to_e4m3x8(x, sc);
}

// order-preserving float -> uint key (larger float, larger key; every finite float > 0)
__device__ __forceinline__ unsigned fkey(float x) {
  const unsigned u = __float_as_uint(x);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}


// ---- T < 256: routing + local ids + pre-expert norm from the combined FP32 GEMM output ----------------------------
// comb [T, 4608] FP32 = pooler (4096) | router hi (256) | router lo (256); logit = hi + lo (FP32). blockIdx.y 0: the
// pre-expert RMSNorm of the (FP32) pooler row, BF16 out; blockIdx.y 1, warp 0: scores = sigmoid(mult * logit), top 8
// of scores + bias (redux.sync.max per pick; exact ties: lowest lane), weights = picked scores / (sum + route_eps),
// local ids = (id - local_start) mod 256.
__global__ void __launch_bounds__(512) route_norm_comb_kernel(
    const float* __restrict__ comb, const float* __restrict__ bias, const int* __restrict__ ls_ptr,
    const __nv_bfloat16* __restrict__ wraw, int* __restrict__ ids_out, int* __restrict__ lids_out,
    float* __restrict__ tw_out, __nv_bfloat16* __restrict__ x_out, float mult, float route_eps, float eps,
    const void* hdead, int h_rb, int disc_comb) {
  __shared__ float red[32];
  const int t = blockIdx.x, tid = threadIdx.x;
  const float* row = comb + (size_t)t * 4608;
  if (blockIdx.y == 0) {
    const uint4 wv = reinterpret_cast<const uint4*>(wraw)[tid];
    pdl_wait();
    const float4 p0 = __ldcg(reinterpret_cast<const float4*>(row) + 2 * tid), p1 = __ldcg(reinterpret_cast<const float4*>(row) + 2 * tid + 1);
    float v[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w}, w[8];
    bf16x8_to_f(wv, w);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
    const float r = rsqrtf(block_sum<512>(ss, red) * (1.f / 4096.f) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = v[i] * r * (1.f + w[i]);
    reinterpret_cast<uint4*>(x_out + (size_t)t * 4096)[tid] = f_to_bf16x8(v);
    // the pooler part of this comb row is consumed (block_sum synchronized the CTA); h is dead since the GEMM
    if (disc_comb) l2_discard_lines(row, 4096 * 4 / 128, tid, 512);
    if (hdead) l2_discard_lines(reinterpret_cast<const char*>(hdead) + (size_t)t * h_rb, h_rb / 128, tid, 512);
    return;
  }
  if (tid >= 32) return;
  const int l = tid;
  float bs[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) bs[j] = bias[l + 32 * j];
  const int ls = ls_ptr[0];
  pdl_wait();
  float s[8];
  unsigned key[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float lg = __ldcg(row + 4096 + l + 32 * j) + __ldcg(row + 4352 + l + 32 * j);
    s[j] = 1.f / (1.f + expf(-lg * mult));
    key[j] = fkey(s[j] + bs[j]);
  }
  int my_id = 0;
  float my_s = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    unsigned best = 0u;
    int bj = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      if (key[j] > best) { best = key[j]; bj = j; }
    const unsigned m = __reduce_max_sync(0xffffffffu, best);
    const int owner = __ffs(__ballot_sync(0xffffffffu, best == m)) - 1;
    float sv = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) if (j == bj) sv = s[j];
    const int oj = __shfl_sync(0xffffffffu, bj, owner);
    sv = __shfl_sync(0xffffffffu, sv, owner);
    if (l == owner) {
#pragma unroll
      for (int j = 0; j < 8; ++j) if (j == bj) key[j] = 0u;
    }
    if (l == k) { my_id = owner + 32 * oj; my_s = sv; }
  }
  const float tot = warp_sum(l < 8 ? my_s : 0.f);
  if (l < 8) {
    ids_out[t * 8 + l] = my_id;
    lids_out[t * 8 + l] = (my_id - ls) & 255;
    tw_out[t * 8 + l] = my_s / (tot + route_eps);
  }
  if (disc_comb) l2_discard_lines(row + 4096, 512 * 4 / 128, l, 32);   // the router part, consumed
}

// ---- route_norm_comb2: route_norm_comb's two roles without the idle CTA slots -------------------------------------
// route_norm_comb's routing CTA holds a 512-thread slot for one working warp. Here CTAs 0 .. R - 1 route tpc tokens
// each (one warp per token) and CTAs R .. R + T - 1 normalize one row each (per warp / per row the code and every
// result are route_norm_comb's). With cnt, the routing CTAs also count the local routes (shared-memory atomics, then
// one global atomicAdd per expert per CTA): cnt and rank come out in count_kernel's format (ranks are a different but
// still unique assignment; the MoE output does not depend on the row order inside an expert). Launched with the
// routing CTAs only (grid R); norm_scatter does the norm.
__global__ void __launch_bounds__(512, 4) route_norm_comb2_kernel(
    const float* __restrict__ comb, const float* __restrict__ bias, const int* __restrict__ ls_ptr,
    const __nv_bfloat16* __restrict__ wraw, int* __restrict__ ids_out, int* __restrict__ lids_out,
    float* __restrict__ tw_out, __nv_bfloat16* __restrict__ x_out, float mult, float route_eps, float eps,
    const void* hdead, int h_rb, int disc_comb, int T, int R, int tpc, int* __restrict__ cnt,
    int* __restrict__ rank_out, int early_trig) {
  __shared__ float red[32];
  __shared__ int scnt[32], sbase[32];   // per-routing-CTA local expert counts and their global bases
  const int tid = threadIdx.x;
  if ((int)blockIdx.x >= R) {   // the norm role: row t
    const int t = blockIdx.x - R;
    const float* row = comb + (size_t)t * 4608;
    const uint4 wv = reinterpret_cast<const uint4*>(wraw)[tid];
    pdl_wait();
    const float4 p0 = __ldcg(reinterpret_cast<const float4*>(row) + 2 * tid), p1 = __ldcg(reinterpret_cast<const float4*>(row) + 2 * tid + 1);
    float v[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w}, w[8];
    bf16x8_to_f(wv, w);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
    const float r = rsqrtf(block_sum<512>(ss, red) * (1.f / 4096.f) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = v[i] * r * (1.f + w[i]);
    reinterpret_cast<uint4*>(x_out + (size_t)t * 4096)[tid] = f_to_bf16x8(v);
    if (disc_comb) l2_discard_lines(row, 4096 * 4 / 128, tid, 512);
    if (hdead) l2_discard_lines(reinterpret_cast<const char*>(hdead) + (size_t)t * h_rb, h_rb / 128, tid, 512);
    return;
  }
  // the routing role: token t = tpc blockIdx.x + warp (warps >= tpc idle)
  const int l = tid & 31, wq = tid >> 5, t = tpc * blockIdx.x + wq;
  const bool cnt_on = cnt != nullptr;
  if (early_trig) {   // the comb GEMM is complete once this wait returns: norm_scatter may start (its norm
    pdl_wait();       // reads only comb and the weights before its own wait)
    pdl_trigger();
  }
  if (cnt_on) {   // the MoE's per-expert route counts, folded in (count_kernel's cnt / rank format)
    if (tid < 32) scnt[tid] = 0;
    __syncthreads();
  } else if (wq >= tpc || t >= T) {
    return;   // nothing to route (loads nothing)
  }
  int my_lid = 32, my_lrank = -1;   // this lane's route: local expert id (32: not local) and rank within this CTA
  if (wq < tpc && t < T) {   // with the count fold, idle warps skip the routing but stay for the count barriers
  const float* row = comb + (size_t)t * 4608;
  float bs[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) bs[j] = bias[l + 32 * j];
  const int ls = ls_ptr[0];
  pdl_wait();
  float s[8];
  unsigned key[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float lg = __ldcg(row + 4096 + l + 32 * j) + __ldcg(row + 4352 + l + 32 * j);
    s[j] = 1.f / (1.f + expf(-lg * mult));
    key[j] = fkey(s[j] + bs[j]);
  }
  int my_id = 0;
  float my_s = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    unsigned best = 0u;
    int bj = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      if (key[j] > best) { best = key[j]; bj = j; }
    const unsigned m = __reduce_max_sync(0xffffffffu, best);
    const int owner = __ffs(__ballot_sync(0xffffffffu, best == m)) - 1;
    float sv = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) if (j == bj) sv = s[j];
    const int oj = __shfl_sync(0xffffffffu, bj, owner);
    sv = __shfl_sync(0xffffffffu, sv, owner);
    if (l == owner) {
#pragma unroll
      for (int j = 0; j < 8; ++j) if (j == bj) key[j] = 0u;
    }
    if (l == k) { my_id = owner + 32 * oj; my_s = sv; }
  }
  const float tot = warp_sum(l < 8 ? my_s : 0.f);
  if (l < 8) {
    const int lid = (my_id - ls) & 255;
    ids_out[t * 8 + l] = my_id;
    lids_out[t * 8 + l] = lid;
    tw_out[t * 8 + l] = my_s / (tot + route_eps);
    if (cnt_on && lid < 32) { my_lid = lid; my_lrank = atomicAdd(&scnt[lid], 1); }   // shared-memory atomic
  }
  if (disc_comb) l2_discard_lines(row + 4096, 512 * 4 / 128, l, 32);
  }
  if (cnt_on) {
    __syncthreads();
    if (tid < 32) {   // one global atomic per expert per routing CTA
      const int c = scnt[tid];
      sbase[tid] = c ? atomicAdd(&cnt[tid], c) : 0;
    }
    __syncthreads();
    if (wq < tpc && t < T && l < 8) rank_out[t * 8 + l] = my_lid < 32 ? sbase[my_lid] + my_lrank : -1;
  }
}

// ---- norm_scatter: route_norm_comb's pre-expert RMSNorm written straight into the MoE's xs slots ------------
// One CTA (512 threads) per token, after the routing launch (route_norm_comb2's routing CTAs with the count fold). The
// norm is route_norm_comb's norm role verbatim (thread tid: elements 8 tid .. 8 tid + 7, the same fmaf chain and
// block_sum<512>, the same v * r * (1 + w) and BF16 packing) into a shared-memory row; then thread j writes pf_scatter's
// chunk j (K-group G = j >> 3, 16-byte chunk c = j & 7 = the row's uint32 words 32 G + c + {0, 8, 16, 24}) into
// xs[G][p][c ^ (p & 7)] for every local route (p = padded expert base + rank), as pf_scatter does from x. pos, groups
// and ctl as pf_scatter (CTA 0 writes groups / ctl). x itself is never written: -134 MB of stores and -134 MB of loads
// at T 16384, and one launch less. Used from T 256, after route_norm_comb2's routing-only launch.
#define NSC_ALIGN 8
#define NSC_NB 128
__device__ __forceinline__ int nsc_width(int n) { return n <= 16 ? 16 : n <= 64 ? 64 : 128; }   // = pf_width

#define NSC_ARGS const float* __restrict__ comb, const __nv_bfloat16* __restrict__ wraw, const int* __restrict__ lids, \
    const int* __restrict__ rank, const int* __restrict__ cnt, uint4* __restrict__ xs, int Rs, int* __restrict__ pos, \
    int4* __restrict__ groups, int* __restrict__ ctl, float eps, const void* hdead, int h_rb, int disc_comb
__device__ __forceinline__ void norm_scatter(NSC_ARGS) {
  __shared__ float red[32];
  __shared__ __align__(16) uint32_t xrow[2048];
  __shared__ int sbase[32], sl[8], sr[8];
  const int t = blockIdx.x, tid = threadIdx.x;
  const float* row = comb + (size_t)t * 4608;
  // the pooler output and the weights were written before the routing launch began: loaded before the PDL wait
  const uint4 wv = reinterpret_cast<const uint4*>(wraw)[tid];
  const float4 p0 = __ldcg(reinterpret_cast<const float4*>(row) + 2 * tid), p1 = __ldcg(reinterpret_cast<const float4*>(row) + 2 * tid + 1);
  // route_norm_comb's norm role (bit-identical x), into the shared row, before the PDL wait: it reads only
  // comb (complete before the routing kernel's own wait returned, which is when that kernel triggers us) and weights
  {
    float v[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w}, w[8];
    bf16x8_to_f(wv, w);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
    const float r = rsqrtf(block_sum<512>(ss, red) * (1.f / 4096.f) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = v[i] * r * (1.f + w[i]);
    reinterpret_cast<uint4*>(xrow)[tid] = f_to_bf16x8(v);
    if (disc_comb) l2_discard_lines(row, 4096 * 4 / 128, tid, 512);
    if (hdead) l2_discard_lines(reinterpret_cast<const char*>(hdead) + (size_t)t * h_rb, h_rb / 128, tid, 512);
  }
  pdl_wait();   // the routing launch: lids / rank / cnt (its outputs: L2 loads, never the non-coherent path)
  if (tid < 8) {
    sl[tid] = __ldcg(lids + t * 8 + tid);
    sr[tid] = __ldcg(rank + t * 8 + tid);
  }
  if (tid >= 32 && tid < 64) {   // pf_scatter's padded prefix (and, in CTA 0, its groups / ctl)
    const int l = tid - 32;
    const int c = __ldcg(cnt + l);
    const int pp = (c + NSC_ALIGN - 1) & ~(NSC_ALIGN - 1);
    int incl = pp;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int vv = __shfl_up_sync(0xffffffffu, incl, o);
      if (l >= o) incl += vv;
    }
    const int base = incl - pp;
    sbase[l] = base;
    if (t == 0) {
      const int fb = c / NSC_NB, tail = c - fb * NSC_NB;
      int fincl = fb;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int vv = __shfl_up_sync(0xffffffffu, fincl, o);
        if (l >= o) fincl += vv;
      }
      const int nfull = __shfl_sync(0xffffffffu, fincl, 31);
      for (int b = 0; b < fb; ++b) groups[fincl - fb + b] = make_int4(l, base + b * NSC_NB, NSC_NB, NSC_NB);
      const int wd = tail ? nsc_width(tail) : 0;
      int tb = nfull;
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        const int wk = k == 0 ? 128 : k == 1 ? 96 : k == 2 ? 64 : k == 3 ? 32 : 16;
        const unsigned m = __ballot_sync(0xffffffffu, wd == wk);
        if (wd == wk) groups[tb + __popc(m & ((1u << l) - 1u))] = make_int4(l, base + fb * NSC_NB, tail, wk);
        tb += __popc(m);
      }
      if (l == 0) { ctl[0] = tb; ctl[1] = 0; ctl[2] = 0; }
    }
  }
  __syncthreads();   // sbase, sl / sr (the row was written before the wait)
  const int G = tid >> 3, c = tid & 7;
  const uint4 ch = make_uint4(xrow[G * 32 + c], xrow[G * 32 + c + 8], xrow[G * 32 + c + 16], xrow[G * 32 + c + 24]);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int e = sl[k];
    if (e < 0 || e >= 32) {
      if (tid == 0) pos[t * 8 + k] = -1;
      continue;
    }
    const int pr = sbase[e] + sr[k];
    if (tid == 0) pos[t * 8 + k] = pr;
    xs[((size_t)G * Rs + pr) * 8 + (c ^ (pr & 7))] = ch;
  }
}

__global__ void __launch_bounds__(512) norm_scatter_kernel(NSC_ARGS) {
  norm_scatter(comb, wraw, lids, rank, cnt, xs, Rs, pos, groups, ctl, eps, hdead, h_rb, disc_comb);
}
// from T 1024: 32 registers (4 CTAs / SM)
__global__ void __launch_bounds__(512, 4) norm_scatter4_kernel(NSC_ARGS) {
  norm_scatter(comb, wraw, lids, rank, cnt, xs, Rs, pos, groups, ctl, eps, hdead, h_rb, disc_comb);
}


// two rows per CTA: rows t0 = 2 blockIdx.x and t0 + 1 (absent when t0 + 1 == T); per row exactly norm_scatter
__global__ void __launch_bounds__(512, 3) norm_scatter2r_kernel(NSC_ARGS, int T) {
  __shared__ float2 red2[16];
  __shared__ __align__(16) uint32_t xrow[2][2048];
  __shared__ int sbase[32], sl[16], sr[16];
  const int t0 = 2 * blockIdx.x, tid = threadIdx.x, wq = tid >> 5, ln = tid & 31;
  const bool two = t0 + 1 < T;
  const float* row0 = comb + (size_t)t0 * 4608;
  const float* row1 = two ? row0 + 4608 : row0;
  const uint4 wv = reinterpret_cast<const uint4*>(wraw)[tid];
  const float4 p0 = __ldcg(reinterpret_cast<const float4*>(row0) + 2 * tid), p1 = __ldcg(reinterpret_cast<const float4*>(row0) + 2 * tid + 1);
  const float4 q0 = __ldcg(reinterpret_cast<const float4*>(row1) + 2 * tid), q1 = __ldcg(reinterpret_cast<const float4*>(row1) + 2 * tid + 1);
  {
    float v[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w}, u[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w}, w[8];
    bf16x8_to_f(wv, w);
    float ss = 0.f, su = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { ss = fmaf(v[i], v[i], ss); su = fmaf(u[i], u[i], su); }
    ss = warp_sum(ss);
    su = warp_sum(su);
    if (ln == 0) red2[wq] = make_float2(ss, su);
    __syncthreads();
    float2 rr = ln < 16 ? red2[ln] : make_float2(0.f, 0.f);
    rr.x = warp_sum(rr.x);
    rr.y = warp_sum(rr.y);
    const float ra = rsqrtf(rr.x * (1.f / 4096.f) + eps), rb = rsqrtf(rr.y * (1.f / 4096.f) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = v[i] * ra * (1.f + w[i]); u[i] = u[i] * rb * (1.f + w[i]); }
    reinterpret_cast<uint4*>(xrow[0])[tid] = f_to_bf16x8(v);
    reinterpret_cast<uint4*>(xrow[1])[tid] = f_to_bf16x8(u);
    if (disc_comb) {
      l2_discard_lines(row0, 4096 * 4 / 128, tid, 512);
      if (two) l2_discard_lines(row1, 4096 * 4 / 128, tid, 512);
    }
    if (hdead) {
      l2_discard_lines(reinterpret_cast<const char*>(hdead) + (size_t)t0 * h_rb, h_rb / 128, tid, 512);
      if (two) l2_discard_lines(reinterpret_cast<const char*>(hdead) + (size_t)(t0 + 1) * h_rb, h_rb / 128, tid, 512);
    }
  }
  pdl_wait();
  if (tid < 16) {
    const bool ok = tid < 8 || two;
    sl[tid] = ok ? __ldcg(lids + t0 * 8 + tid) : -1;
    sr[tid] = ok ? __ldcg(rank + t0 * 8 + tid) : 0;
  }
  if (tid >= 32 && tid < 64) {
    const int l = tid - 32;
    const int c = __ldcg(cnt + l);
    const int pp = (c + NSC_ALIGN - 1) & ~(NSC_ALIGN - 1);
    int incl = pp;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int vv = __shfl_up_sync(0xffffffffu, incl, o);
      if (l >= o) incl += vv;
    }
    const int base = incl - pp;
    sbase[l] = base;
    if (t0 == 0) {
      const int fb = c / NSC_NB, tail = c - fb * NSC_NB;
      int fincl = fb;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int vv = __shfl_up_sync(0xffffffffu, fincl, o);
        if (l >= o) fincl += vv;
      }
      const int nfull = __shfl_sync(0xffffffffu, fincl, 31);
      for (int b = 0; b < fb; ++b) groups[fincl - fb + b] = make_int4(l, base + b * NSC_NB, NSC_NB, NSC_NB);
      const int wd = tail ? nsc_width(tail) : 0;
      int tb = nfull;
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        const int wk = k == 0 ? 128 : k == 1 ? 96 : k == 2 ? 64 : k == 3 ? 32 : 16;
        const unsigned m = __ballot_sync(0xffffffffu, wd == wk);
        if (wd == wk) groups[tb + __popc(m & ((1u << l) - 1u))] = make_int4(l, base + fb * NSC_NB, tail, wk);
        tb += __popc(m);
      }
      if (l == 0) { ctl[0] = tb; ctl[1] = 0; ctl[2] = 0; }
    }
  }
  __syncthreads();
  const int G = tid >> 3, c = tid & 7;
#pragma unroll
  for (int rI = 0; rI < 2; ++rI) {
    if (rI == 1 && !two) break;
    const uint32_t* xr = xrow[rI];
    const uint4 ch = make_uint4(xr[G * 32 + c], xr[G * 32 + c + 8], xr[G * 32 + c + 16], xr[G * 32 + c + 24]);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int e = sl[rI * 8 + k];
      if (e < 0 || e >= 32) {
        if (tid == 0) pos[(t0 + rI) * 8 + k] = -1;
        continue;
      }
      const int pr = sbase[e] + sr[rI * 8 + k];
      if (tid == 0) pos[(t0 + rI) * 8 + k] = pr;
      xs[((size_t)G * Rs + pr) * 8 + (c ^ (pr & 7))] = ch;
    }
  }
}

// ---- attention boundary for T < 2048: post-norm + gated residual + pre-norm --------------------------------------
// FP32 math: b = branch; s' = alpha s + beta b r1, r1 = rsqrt(mean(b^2) + post_eps);
// out = BF16(s' * r2 * (1 + pre_w)), r2 = rsqrt(mean(s'^2) + pre_eps). One row reduction: with A = alpha s, B = beta b,
// sum(s'^2) = sum(A^2) + 2 r1 sum(A B) + r1^2 sum(B^2), so sum(b^2), sum(A^2), sum(AB), sum(B^2) are taken together.
// branch [T, bstride] BF16. (bw, post_w, out2 and outf are unused here: bw = 8192, the pointers null.)
struct BRow {
  float A[8], B[8];
  float4 part;  // sum b^2, sum A^2, sum AB, sum B^2
};

// the stream half of a row chunk (no kernel of the step is still writing it: loaded before griddepcontrol.wait)
__device__ __forceinline__ void stream_load(float* sv, const float* stream_in, int t, int c0) {
  const float4* sp = reinterpret_cast<const float4*>(stream_in + (size_t)t * 8192 + c0);
  const float4 s0 = __ldcg(sp), s1 = __ldcg(sp + 1);
  sv[0] = s0.x; sv[1] = s0.y; sv[2] = s0.z; sv[3] = s0.w; sv[4] = s1.x; sv[5] = s1.y; sv[6] = s1.z; sv[7] = s1.w;
}

__device__ __forceinline__ void brow_load(BRow& r, const __nv_bfloat16* branch, int bw, int bstride, const float* sv,
                                          const float4& a0, const float4& a1, const float4& e0,
                                          const float4& e1, int t, int c0) {
  uint4 braw = make_uint4(0u, 0u, 0u, 0u);
  if (c0 < bw) braw = __ldcg(reinterpret_cast<const uint4*>(branch + (size_t)t * bstride + c0));   // L2: PDL
  float b[8];
  bf16x8_to_f(braw, b);
  const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  const float ev[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
  float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    r.A[k] = av[k] * sv[k];
    r.B[k] = ev[k] * b[k];
    p0 = fmaf(b[k], b[k], p0);
    p1 = fmaf(r.A[k], r.A[k], p1);
    p2 = fmaf(r.A[k], r.B[k], p2);
    p3 = fmaf(r.B[k], r.B[k], p3);
  }
  r.part = make_float4(p0, p1, p2, p3);
}

__device__ __forceinline__ void st_f4_pol(float* p, float a, float b, float c, float d, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(p), "f"(a), "f"(b), "f"(c), "f"(d),
               "l"(pol) : "memory");
}

__device__ __forceinline__ void brow_store(const BRow& r, const float4& tot, const uint4& qwr, float post_eps,
                                           float pre_eps, float* stream_out, __nv_bfloat16* out,
                                           __nv_bfloat16* out2, float* outf, int t, int c0, uint64_t spol = 0) {
  const float r1 = rsqrtf(tot.x * (1.f / 8192.f) + post_eps);
  const float ss2 = tot.y + 2.f * r1 * tot.z + r1 * r1 * tot.w;
  const float r2 = rsqrtf(ss2 * (1.f / 8192.f) + pre_eps);
  float n[8], q[8];
  bf16x8_to_f(qwr, q);
#pragma unroll
  for (int k = 0; k < 8; ++k) n[k] = r.A[k] + r.B[k] * r1;
  if (spol) {   // stream_out with an L2 eviction-priority hint
    st_f4_pol(stream_out + (size_t)t * 8192 + c0, n[0], n[1], n[2], n[3], spol);
    st_f4_pol(stream_out + (size_t)t * 8192 + c0 + 4, n[4], n[5], n[6], n[7], spol);
  } else {
    float4* so = reinterpret_cast<float4*>(stream_out + (size_t)t * 8192 + c0);
    so[0] = make_float4(n[0], n[1], n[2], n[3]);
    so[1] = make_float4(n[4], n[5], n[6], n[7]);
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) n[k] = n[k] * r2 * (1.f + q[k]);
  if (outf != nullptr) {  // the unrounded FP32 next input
    float4* fo = reinterpret_cast<float4*>(outf + (size_t)t * 8192 + c0);
    fo[0] = make_float4(n[0], n[1], n[2], n[3]);
    fo[1] = make_float4(n[4], n[5], n[6], n[7]);
  }
  const uint4 o = f_to_bf16x8(n);
  *reinterpret_cast<uint4*>(out + (size_t)t * 8192 + c0) = o;
  if (out2 != nullptr) {
    *reinterpret_cast<uint4*>(out2 + (size_t)t * 16384 + c0) = o;
    *reinterpret_cast<uint4*>(out2 + (size_t)t * 16384 + 8192 + c0) = o;
  }
}

__device__ __forceinline__ float4 warp_sum4(float4 v) {
  v.x = warp_sum(v.x);
  v.y = warp_sum(v.y);
  v.z = warp_sum(v.z);
  v.w = warp_sum(v.w);
  return v;
}

__device__ __forceinline__ float4 add4(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }

// grid T, block 512 (thread i: column chunks 8i and 4096 + 8i), one block reduction of the 4 partial sums. SEF (T > 128):
// stream_out stored evict-first.
template <bool SEF>
__global__ void __launch_bounds__(512, 2) boundary_row_kernel(
    const __nv_bfloat16* __restrict__ branch, int bw, int bstride, const float* __restrict__ stream_in,
    const __nv_bfloat16* __restrict__ post_w, const float* __restrict__ alpha, const float* __restrict__ beta,
    const __nv_bfloat16* __restrict__ pre_w, float* __restrict__ stream_out, __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ out2, float* __restrict__ outf, float post_eps, float pre_eps, const void* dead0, int dead0_rb,
    const void* dead1, int dead1_rb, int disc_branch, int* __restrict__ zc) {
  __shared__ float4 wpart[16];
  const int t = blockIdx.x, i = threadIdx.x, w = i >> 5, l = i & 31;
  if (zc != nullptr && t == 0 && i < 32) zc[i] = 0;   // zero the MoE's count buffer (for the routing kernel)
  BRow r[2];
  uint4 qwr[2];
  float4 part = make_float4(0.f, 0.f, 0.f, 0.f);
  float sv[2][8];
#pragma unroll
  for (int h = 0; h < 2; ++h) stream_load(sv[h], stream_in, t, 8 * i + 4096 * h);
  bool waited = false;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int c0 = 8 * i + 4096 * h;
    qwr[h] = *reinterpret_cast<const uint4*>(pre_w + c0);
    const float4 a0 = reinterpret_cast<const float4*>(alpha + c0)[0], a1 = reinterpret_cast<const float4*>(alpha + c0)[1];
    const float4 e0 = reinterpret_cast<const float4*>(beta + c0)[0], e1 = reinterpret_cast<const float4*>(beta + c0)[1];
    if (!waited) { pdl_wait(); waited = true; }
    brow_load(r[h], branch, bw, bstride, sv[h], a0, a1, e0, e1, t, c0);
    part = add4(part, r[h].part);
  }
  const float4 ws = warp_sum4(part);
  if (l == 0) wpart[w] = ws;
  __syncthreads();
  // every thread's branch loads are consumed: this row of the branch, and of the dead buffers, leave L2 unwritten
  if (disc_branch) l2_discard_lines(branch + (size_t)t * bstride, bstride * 2 / 128, i, 512);
  if (dead0) l2_discard_lines(reinterpret_cast<const char*>(dead0) + (size_t)t * dead0_rb, dead0_rb / 128, i, 512);
  if (dead1) l2_discard_lines(reinterpret_cast<const char*>(dead1) + (size_t)t * dead1_rb, dead1_rb / 128, i, 512);
  float4 tot = l < 16 ? wpart[l] : make_float4(0.f, 0.f, 0.f, 0.f);
  tot = warp_sum4(tot);
  pdl_trigger();
  uint64_t spol = 0;   // SEF: the stream rows stored evict_first (written back during the next GEMM, not the MoE)
  if (SEF) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(spol));
#pragma unroll
  for (int h = 0; h < 2; ++h)
    brow_store(r[h], tot, qwr[h], post_eps, pre_eps, stream_out, out, out2, outf, t, 8 * i + 4096 * h, spol);
}

// ---- T >= 2048: the two boundaries without the stream1 round trip through DRAM -----------------------------------
// bnd1 (attention boundary, no post weight): s1 = alpha1 s + beta1 a r1, r1 = rsqrt(mean(a^2) + post_eps); h = BF16(s1 r2
// (1 + pre_w)), r2 from the 4-sum identity as boundary_row_kernel; stores h and r1 only. bnd2 (FFN boundary) recomputes
// s1 with the same fp32 operations (s1_of: explicit __fmul_rn / __fmaf_rn, so no contraction can differ between the two
// kernels), then b = f (1 + post_w), stream2 = alpha2 s1 + beta2 b r3, hidden = BF16(stream2 r4 (1 + next_w)).
// Grid T, block BND_NT = 512: thread i owns columns 8 i .. 8 i + 7 and 4096 + 8 i .. 4096 + 8 i + 7, 2 CTAs per SM. bnd2
// stores its outputs evict-first (nothing in the layer reads them again; write-back lines would evict the not yet read
// unpooler output and stream rows).
// Weight vectors through the read-only path (__ldg: written in prepare only); in-step data with __ldcg.
__device__ __forceinline__ float s1_of(float alpha, float s, float beta, float a, float r1) {
  return __fmaf_rn(__fmul_rn(beta, a), r1, __fmul_rn(alpha, s));
}

template <int NT>
__device__ __forceinline__ float4 block_sum4(float4 part, float4* wpart) {
  const int i = threadIdx.x, w = i >> 5, l = i & 31;
  const float4 ws = warp_sum4(part);
  if (l == 0) wpart[w] = ws;
  __syncthreads();
  float4 tot = l < NT / 32 ? wpart[l] : make_float4(0.f, 0.f, 0.f, 0.f);
  return warp_sum4(tot);
}

__device__ __forceinline__ void ldg8f(float* v, const float* p) {   // 8 fp32 of a weight vector (read-only path)
  const float4 x = __ldg(reinterpret_cast<const float4*>(p)), y = __ldg(reinterpret_cast<const float4*>(p) + 1);
  v[0] = x.x; v[1] = x.y; v[2] = x.z; v[3] = x.w; v[4] = y.x; v[5] = y.y; v[6] = y.z; v[7] = y.w;
}

constexpr int BND_NT = 512;

__global__ void __launch_bounds__(BND_NT, 1024 / BND_NT) bnd1_kernel(
    const __nv_bfloat16* __restrict__ a_in, const float* __restrict__ stream_in, const float* __restrict__ alpha,
    const float* __restrict__ beta, const __nv_bfloat16* __restrict__ pre_w, __nv_bfloat16* __restrict__ out,
    float* __restrict__ r1_out, float post_eps, float pre_eps, const void* dead0, int dead0_rb, const void* dead1,
    int dead1_rb, int* __restrict__ zc) {
  constexpr int NH = 8192 / (8 * BND_NT);
  __shared__ float4 wpart[BND_NT / 32];
  const int t = blockIdx.x, i = threadIdx.x;
  if (zc != nullptr && t == 0 && i < 32) zc[i] = 0;   // zero the MoE's count buffer (for the routing kernel)
  float A[NH][8], B[NH][8];
  uint4 qwr[NH];
  float4 part = make_float4(0.f, 0.f, 0.f, 0.f);
  float sv[NH][8];
#pragma unroll
  for (int h = 0; h < NH; ++h) stream_load(sv[h], stream_in, t, 8 * i + 8 * BND_NT * h);   // the layer input
#pragma unroll
  for (int h = 0; h < NH; ++h) {
    const int c0 = 8 * i + 8 * BND_NT * h;
    qwr[h] = __ldg(reinterpret_cast<const uint4*>(pre_w + c0));
    float av[8], ev[8], b[8];
    ldg8f(av, alpha + c0);
    ldg8f(ev, beta + c0);
    if (h == 0) pdl_wait();   // the o projection
    bf16x8_to_f(__ldcg(reinterpret_cast<const uint4*>(a_in + (size_t)t * 8192 + c0)), b);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      A[h][k] = __fmul_rn(av[k], sv[h][k]);
      B[h][k] = __fmul_rn(ev[k], b[k]);
      part.x = fmaf(b[k], b[k], part.x);
      part.y = fmaf(A[h][k], A[h][k], part.y);
      part.z = fmaf(A[h][k], B[h][k], part.z);
      part.w = fmaf(B[h][k], B[h][k], part.w);
    }
  }
  const float4 tot = block_sum4<BND_NT>(part, wpart);
  // the dead qkv / o rows leave L2 unwritten (the attention output itself is read again by bnd2: kept)
  if (dead0) l2_discard_lines(reinterpret_cast<const char*>(dead0) + (size_t)t * dead0_rb, dead0_rb / 128, i, BND_NT);
  if (dead1) l2_discard_lines(reinterpret_cast<const char*>(dead1) + (size_t)t * dead1_rb, dead1_rb / 128, i, BND_NT);
  pdl_trigger();
  const float r1 = rsqrtf(tot.x * (1.f / 8192.f) + post_eps);
  const float ss2 = tot.y + 2.f * r1 * tot.z + r1 * r1 * tot.w;
  const float r2 = rsqrtf(ss2 * (1.f / 8192.f) + pre_eps);
  if (i == 0) r1_out[t] = r1;
#pragma unroll
  for (int h = 0; h < NH; ++h) {
    float n[8], q[8];
    bf16x8_to_f(qwr[h], q);
#pragma unroll
    for (int k = 0; k < 8; ++k) n[k] = __fmaf_rn(B[h][k], r1, A[h][k]) * r2 * (1.f + q[k]);
    *reinterpret_cast<uint4*>(out + (size_t)t * 8192 + 8 * i + 8 * BND_NT * h) = f_to_bf16x8(n);
  }
}

__global__ void __launch_bounds__(BND_NT, 1024 / BND_NT) bnd2_kernel(
    const __nv_bfloat16* __restrict__ f_in, const float* __restrict__ stream_in, const __nv_bfloat16* __restrict__ a_in,
    const float* __restrict__ r1_in, const float* __restrict__ alpha1, const float* __restrict__ beta1,
    const __nv_bfloat16* __restrict__ post_w, const float* __restrict__ alpha2, const float* __restrict__ beta2,
    const __nv_bfloat16* __restrict__ pre_w, float* __restrict__ stream_out, __nv_bfloat16* __restrict__ out,
    float post_eps, float pre_eps) {
  constexpr int NH = 8192 / (8 * BND_NT);
  __shared__ float4 wpart[BND_NT / 32];
  const int t = blockIdx.x, i = threadIdx.x;
  float A[NH][8], B[NH][8];
  uint4 qwr[NH];
  float4 part = make_float4(0.f, 0.f, 0.f, 0.f);
  // stream1's inputs: written by kernels that all finished before the unpooler GEMM began, so loaded before the wait
  const float r1 = __ldcg(r1_in + t);
  float sv[NH][8];
  uint4 araw[NH];
#pragma unroll
  for (int h = 0; h < NH; ++h) {
    stream_load(sv[h], stream_in, t, 8 * i + 8 * BND_NT * h);
    araw[h] = __ldcg(reinterpret_cast<const uint4*>(a_in + (size_t)t * 8192 + 8 * i + 8 * BND_NT * h));
  }
#pragma unroll
  for (int h = 0; h < NH; ++h) {
    const int c0 = 8 * i + 8 * BND_NT * h;
    float a[8], al[8], be[8], a2[8];
    bf16x8_to_f(araw[h], a);
    ldg8f(al, alpha1 + c0);
    ldg8f(be, beta1 + c0);
    ldg8f(a2, alpha2 + c0);
#pragma unroll
    for (int k = 0; k < 8; ++k) A[h][k] = a2[k] * s1_of(al[k], sv[h][k], be[k], a[k], r1);
  }
  uint4 fraw[NH], pwr[NH];
#pragma unroll
  for (int h = 0; h < NH; ++h) {
    const int c0 = 8 * i + 8 * BND_NT * h;
    qwr[h] = __ldg(reinterpret_cast<const uint4*>(pre_w + c0));
    pwr[h] = __ldg(reinterpret_cast<const uint4*>(post_w + c0));
  }
  pdl_wait();   // the unpooler GEMM
#pragma unroll
  for (int h = 0; h < NH; ++h) fraw[h] = __ldcg(reinterpret_cast<const uint4*>(f_in + (size_t)t * 8192 + 8 * i + 8 * BND_NT * h));
#pragma unroll
  for (int h = 0; h < NH; ++h) {
    const int c0 = 8 * i + 8 * BND_NT * h;
    float pw[8], e2[8], b[8];
    bf16x8_to_f(pwr[h], pw);
    ldg8f(e2, beta2 + c0);
    bf16x8_to_f(fraw[h], b);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      b[k] *= 1.f + pw[k];
      B[h][k] = e2[k] * b[k];
      part.x = fmaf(b[k], b[k], part.x);
      part.y = fmaf(A[h][k], A[h][k], part.y);
      part.z = fmaf(A[h][k], B[h][k], part.z);
      part.w = fmaf(B[h][k], B[h][k], part.w);
    }
  }
  const float4 tot = block_sum4<BND_NT>(part, wpart);
  pdl_trigger();
  const float r3 = rsqrtf(tot.x * (1.f / 8192.f) + post_eps);
  const float ss = tot.y + 2.f * r3 * tot.z + r3 * r3 * tot.w;
  const float r4 = rsqrtf(ss * (1.f / 8192.f) + pre_eps);
#pragma unroll
  for (int h = 0; h < NH; ++h) {
    const int c0 = 8 * i + 8 * BND_NT * h;
    float n[8], q[8];
    bf16x8_to_f(qwr[h], q);
#pragma unroll
    for (int k = 0; k < 8; ++k) n[k] = A[h][k] + B[h][k] * r3;
    float4* so = reinterpret_cast<float4*>(stream_out + (size_t)t * 8192 + c0);
    __stcs(so, make_float4(n[0], n[1], n[2], n[3]));
    __stcs(so + 1, make_float4(n[4], n[5], n[6], n[7]));
#pragma unroll
    for (int k = 0; k < 8; ++k) n[k] = n[k] * r4 * (1.f + q[k]);
    __stcs(reinterpret_cast<uint4*>(out + (size_t)t * 8192 + c0), f_to_bf16x8(n));
  }
}

static inline cudaStream_t cur_stream() { return at::cuda::getCurrentCUDAStream().stream(); }

// every glue kernel is a PDL secondary of the kernel before it (it calls griddepcontrol.wait before reading its output)
template <typename K, typename... Args>
static void launch_pdl(K kernel, dim3 grid, dim3 block, Args... args) {
  cudaLaunchConfig_t c = {};
  c.gridDim = grid;
  c.blockDim = block;
  c.dynamicSmemBytes = 0;
  c.stream = cur_stream();
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  a[0].val.programmaticStreamSerializationAllowed = 1;
  c.attrs = a;
  c.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&c, kernel, args...));
}

static const void* opt_ptr(const torch::Tensor& t) { return t.numel() ? t.data_ptr() : nullptr; }
static int row_bytes(const torch::Tensor& t) { return t.numel() ? (int)(t.stride(0) * t.element_size()) : 0; }

void qk_prep(torch::Tensor qkv, torch::Tensor pos, torch::Tensor cos_sin, torch::Tensor loc, torch::Tensor k_scale,
             torch::Tensor v_scale, torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, int64_t rope, double eps) {
  const int T = qkv.size(0);
  auto args = std::make_tuple((const __nv_bfloat16*)qkv.data_ptr(), (const int64_t*)pos.data_ptr(),
                              (const float*)cos_sin.data_ptr(), (const int64_t*)loc.data_ptr(),
                              (const float*)k_scale.data_ptr(), (const float*)v_scale.data_ptr());
  if (T > 512) {
    // the cache is [pages, page, 2, 64] FP8 (any page size): row r = cache_loc of a token sits at byte 128 r
    TORCH_CHECK(qkv.stride(0) == 2304 && qkv.stride(1) == 1 && q8.is_contiguous() && kc.is_contiguous() &&
                vc.is_contiguous() && kc.size(-1) * kc.size(-2) == 128 && vc.size(-1) * vc.size(-2) == 128,
                "qk_prep: contiguous [T, 2304] qkv, [T, 1024] q8, contiguous caches of 128-byte rows");
    std::apply([&](auto... a) {
      launch_pdl(qk_prep_pf_kernel, dim3((T + 7) / 8), dim3(256), a..., (uint8_t*)q8.data_ptr(),
                 (uint8_t*)kc.data_ptr(), (uint8_t*)vc.data_ptr(), T, (int)rope, (float)eps);
    }, args);
  } else {
    std::apply([&](auto... a) {
      launch_pdl(qk_prep_kernel, dim3(T), dim3(640), a..., (__nv_fp8x2_storage_t*)q8.data_ptr(),
                 (uint8_t*)kc.data_ptr(), (uint8_t*)vc.data_ptr(), (int)rope, (float)eps);
    }, args);
  }
}

// T < 256: routing + pre-expert norm into x (the MoE then counts and scatters)
void route_norm_comb(torch::Tensor comb, torch::Tensor bias, torch::Tensor ls, torch::Tensor wraw, torch::Tensor ids,
                     torch::Tensor lids, torch::Tensor tw, torch::Tensor x, double mult, double route_eps, double eps,
                     torch::Tensor hdead) {
  const int T = comb.size(0);
  const int h_rb = row_bytes(hdead);
  TORCH_CHECK(h_rb % 128 == 0 && comb.stride(0) == 4608, "route_norm_comb: discarded rows must be 128-B multiples");
  launch_pdl(route_norm_comb_kernel, dim3(T, 2), dim3(512), (const float*)comb.data_ptr(), (const float*)bias.data_ptr(),
             (const int*)ls.data_ptr(), (const __nv_bfloat16*)wraw.data_ptr(), (int*)ids.data_ptr(), (int*)lids.data_ptr(),
             (float*)tw.data_ptr(), (__nv_bfloat16*)x.data_ptr(), (float)mult, (float)route_eps, (float)eps,
             opt_ptr(hdead), h_rb, 1);
}

// T >= 256: the routing (route_norm_comb2's routing CTAs only: 8 tokens per CTA, 16 from T 1024) with the MoE's route
// count folded in (cnt zeroed by the attention boundary), then norm_scatter: x is never written; xs / pos / groups / ctl
// come out as pf_scatter's
void route_norm_scat(torch::Tensor comb, torch::Tensor bias, torch::Tensor ls, torch::Tensor wraw, torch::Tensor ids,
                     torch::Tensor lids, torch::Tensor tw, torch::Tensor cnt, torch::Tensor rank, torch::Tensor xs,
                     int64_t Rs, torch::Tensor pos, torch::Tensor groups, torch::Tensor ctl, double mult,
                     double route_eps, double eps, torch::Tensor hdead) {
  const int T = comb.size(0);
  const int h_rb = row_bytes(hdead);
  TORCH_CHECK(h_rb % 128 == 0 && comb.stride(0) == 4608 && cnt.numel() == 32 && rank.numel() == (int64_t)T * 8 &&
              pos.numel() == (int64_t)T * 8, "route_norm_scat: layouts");
  const int tpc = T >= 1024 ? 16 : 8;
  const int R = (T + tpc - 1) / tpc;
  const void* hd = opt_ptr(hdead);
  launch_pdl(route_norm_comb2_kernel, dim3(R), dim3(512), (const float*)comb.data_ptr(), (const float*)bias.data_ptr(),
             (const int*)ls.data_ptr(), (const __nv_bfloat16*)wraw.data_ptr(), (int*)ids.data_ptr(), (int*)lids.data_ptr(),
             (float*)tw.data_ptr(), (__nv_bfloat16*)nullptr, (float)mult, (float)route_eps, (float)eps, (const void*)nullptr,
             0, 1, T, R, tpc, (int*)cnt.data_ptr(), (int*)rank.data_ptr(), 1);
  if (T >= 1024)
    launch_pdl(norm_scatter2r_kernel, dim3((T + 1) / 2), dim3(512), (const float*)comb.data_ptr(),
               (const __nv_bfloat16*)wraw.data_ptr(), (const int*)lids.data_ptr(), (const int*)rank.data_ptr(),
               (const int*)cnt.data_ptr(), (uint4*)xs.data_ptr(), (int)Rs, (int*)pos.data_ptr(), (int4*)groups.data_ptr(),
               (int*)ctl.data_ptr(), (float)eps, hd, h_rb, 1, T);
  else
    launch_pdl(norm_scatter_kernel, dim3(T), dim3(512), (const float*)comb.data_ptr(),
               (const __nv_bfloat16*)wraw.data_ptr(), (const int*)lids.data_ptr(), (const int*)rank.data_ptr(),
               (const int*)cnt.data_ptr(), (uint4*)xs.data_ptr(), (int)Rs, (int*)pos.data_ptr(), (int4*)groups.data_ptr(),
               (int*)ctl.data_ptr(), (float)eps, hd, h_rb, 1);
}

// T < 2048: the attention boundary (stream1 and h); the attention output and the dead qkv / o rows leave L2 unwritten
void boundary(torch::Tensor branch, torch::Tensor stream_in, torch::Tensor alpha, torch::Tensor beta,
              torch::Tensor pre_w, torch::Tensor stream_out, torch::Tensor out, double post_eps, double pre_eps,
              torch::Tensor dead0, torch::Tensor dead1, torch::Tensor zc) {
  const int T = stream_in.size(0);
  TORCH_CHECK(!zc.numel() || (zc.numel() == 32 && zc.scalar_type() == at::kInt), "boundary: zc is int32[32]");
  const int bstride = branch.size(1);
  TORCH_CHECK(row_bytes(dead0) % 128 == 0 && row_bytes(dead1) % 128 == 0 && (bstride * 2) % 128 == 0,
              "boundary: discarded rows must be 128-B multiples");
  auto args = std::make_tuple((const __nv_bfloat16*)branch.data_ptr(), 8192, bstride, (const float*)stream_in.data_ptr(),
                              (const __nv_bfloat16*)nullptr, (const float*)alpha.data_ptr(),
                              (const float*)beta.data_ptr(), (const __nv_bfloat16*)pre_w.data_ptr(),
                              (float*)stream_out.data_ptr(), (__nv_bfloat16*)out.data_ptr(), (__nv_bfloat16*)nullptr,
                              (float*)nullptr, (float)post_eps, (float)pre_eps, opt_ptr(dead0), row_bytes(dead0),
                              opt_ptr(dead1), row_bytes(dead1), 1, zc.numel() ? (int*)zc.data_ptr() : (int*)nullptr);
  std::apply([&](auto... a) {
    if (T > 128) launch_pdl(boundary_row_kernel<true>, dim3(T), dim3(512), a...);
    else launch_pdl(boundary_row_kernel<false>, dim3(T), dim3(512), a...);
  }, args);
}

void bnd1(torch::Tensor a, torch::Tensor stream_in, torch::Tensor alpha, torch::Tensor beta, torch::Tensor pre_w,
          torch::Tensor out, torch::Tensor r1, double post_eps, double pre_eps, torch::Tensor dead0, torch::Tensor dead1,
          torch::Tensor zc) {
  const int T = a.size(0);
  TORCH_CHECK(zc.numel() == 32 && zc.scalar_type() == at::kInt, "bnd1: zc is int32[32]");
  TORCH_CHECK(a.stride(0) == 8192 && stream_in.stride(0) == 8192 && out.stride(0) == 8192 && a.size(1) == 8192 &&
              row_bytes(dead0) % 128 == 0 && row_bytes(dead1) % 128 == 0, "bnd1: [T, 8192] rows");
  launch_pdl(bnd1_kernel, dim3(T), dim3(BND_NT), (const __nv_bfloat16*)a.data_ptr(), (const float*)stream_in.data_ptr(),
             (const float*)alpha.data_ptr(), (const float*)beta.data_ptr(), (const __nv_bfloat16*)pre_w.data_ptr(),
             (__nv_bfloat16*)out.data_ptr(), (float*)r1.data_ptr(), (float)post_eps, (float)pre_eps,
             opt_ptr(dead0), row_bytes(dead0), opt_ptr(dead1), row_bytes(dead1), (int*)zc.data_ptr());
}

void bnd2(torch::Tensor f, torch::Tensor stream_in, torch::Tensor a, torch::Tensor r1, torch::Tensor alpha1,
          torch::Tensor beta1, torch::Tensor post_w, torch::Tensor alpha2, torch::Tensor beta2, torch::Tensor pre_w,
          torch::Tensor stream_out, torch::Tensor out, double post_eps, double pre_eps) {
  const int T = f.size(0);
  TORCH_CHECK(f.stride(0) == 8192 && f.size(1) == 8192 && a.stride(0) == 8192 && stream_in.stride(0) == 8192 &&
              stream_out.stride(0) == 8192 && out.stride(0) == 8192 && r1.numel() >= T, "bnd2: [T, 8192] rows");
  launch_pdl(bnd2_kernel, dim3(T), dim3(BND_NT), (const __nv_bfloat16*)f.data_ptr(), (const float*)stream_in.data_ptr(),
             (const __nv_bfloat16*)a.data_ptr(), (const float*)r1.data_ptr(), (const float*)alpha1.data_ptr(),
             (const float*)beta1.data_ptr(), (const __nv_bfloat16*)post_w.data_ptr(), (const float*)alpha2.data_ptr(),
             (const float*)beta2.data_ptr(), (const __nv_bfloat16*)pre_w.data_ptr(), (float*)stream_out.data_ptr(),
             (__nv_bfloat16*)out.data_ptr(), (float)post_eps, (float)pre_eps);
}
"""
GLUE_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <tuple>
#include <vector>

// cuBLASLt picks for out [m, n] (BF16, or FP32) = x [m, k] (BF16) @ w [n, k]^T, FP32 compute, cached per (m, n, k, rule)
namespace {
cublasLtHandle_t g_h = nullptr;
struct Pick { bool ok = false; cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulAlgo_t algo; int idx = -1;
             bool f32 = false; };
std::map<std::tuple<int64_t, int64_t, int64_t, int64_t>, Pick> g_pick;

#define LT_OK(x) ((x) == CUBLAS_STATUS_SUCCESS)

// descriptors + cuBLASLt's heuristic list (workspace cap ws_cap, REDUCTION_SCHEME_MASK = COMPUTE_TYPE: no split-K
// partials reduced in BF16)
bool heuristic(Pick& p, int64_t m, int64_t n, int64_t k, uint64_t ws_cap, int want, cublasLtMatmulHeuristicResult_t* res,
               int* got) {
  bool ok = LT_OK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
  ok = ok && LT_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  ok = ok && LT_OK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  ok = ok && LT_OK(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, k, n, k));   // W [n, k], op T
  ok = ok && LT_OK(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, k, m, k));   // x [m, k]
  ok = ok && LT_OK(cublasLtMatrixLayoutCreate(&p.c, p.f32 ? CUDA_R_32F : CUDA_R_16BF, n, m, n));   // out [m, n]
  cublasLtMatmulPreference_t pref = nullptr;
  ok = ok && LT_OK(cublasLtMatmulPreferenceCreate(&pref));
  uint32_t rmask = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
  ok = ok && LT_OK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_cap,
                                                         sizeof(ws_cap)));
  ok = ok && LT_OK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &rmask,
                                                         sizeof(rmask)));
  ok = ok && LT_OK(cublasLtMatmulAlgoGetHeuristic(g_h, p.op, p.a, p.b, p.c, p.c, pref, want, res, got));
  if (pref) cublasLtMatmulPreferenceDestroy(pref);
  return ok;
}
}  // namespace

bool lt_init() {
  if (!g_h && cublasLtCreate(&g_h) != CUBLAS_STATUS_SUCCESS) { g_h = nullptr; return false; }
  return true;
}

// First call per (shape, rule): the heuristic's 8 results under a 64 MB cap; the first recorded winner (8 algorithm
// words each, in preference order) that the list contains and AlgoCheck accepts is cached (the struct the heuristic
// returned on this machine: a stored algorithm never runs unless cuBLASLt offered it). Returns its index, -1 for none.
int64_t lt_choose(int64_t m, int64_t n, int64_t k, int64_t rule, std::vector<int64_t> wins, int64_t ws_bytes) {
  auto key = std::make_tuple(m, n, k, rule);
  auto it = g_pick.find(key);
  if (it != g_pick.end()) return it->second.ok ? it->second.idx : -1;
  Pick p;
  if (lt_init() && wins.size() % 8 == 0) {
    cublasLtMatmulHeuristicResult_t res[8];
    int got = 0;
    const bool ok = heuristic(p, m, n, k, 64ull << 20, 8, res, &got);
    const int nw = (int)(wins.size() / 8);
    for (int wi = 0; ok && wi < nw && p.idx < 0; ++wi) {
      for (int i = 0; i < got; ++i) {
        if (res[i].state != CUBLAS_STATUS_SUCCESS || res[i].workspaceSize > (size_t)ws_bytes) continue;
        bool same = true;
        for (int j = 0; j < 8; ++j) same = same && ((int64_t)res[i].algo.data[j] == wins[wi * 8 + j]);
        if (!same) continue;
        cublasLtMatmulHeuristicResult_t chk;
        if (cublasLtMatmulAlgoCheck(g_h, p.op, p.a, p.b, p.c, p.c, &res[i].algo, &chk) != CUBLAS_STATUS_SUCCESS ||
            chk.state != CUBLAS_STATUS_SUCCESS || chk.workspaceSize > (size_t)ws_bytes) continue;
        p.algo = res[i].algo;
        p.idx = wi;
        break;
      }
    }
    p.ok = ok && p.idx >= 0;
  }
  g_pick.emplace(key, p);
  return p.ok ? p.idx : -1;
}

// The heuristic's #0 under a 0-byte workspace cap: run without a workspace, cuBLASLt takes the static-scheduler variant
// of the kernel torch's default call runs (no 4-byte memset node before it in the graph, bit-identical output).
// false: the caller makes its default call.
bool lt0_choose(int64_t m, int64_t n, int64_t k, int64_t f32, int64_t rule) {
  auto key = std::make_tuple(m, n, k, rule);
  auto it = g_pick.find(key);
  if (it != g_pick.end()) return it->second.ok;
  Pick p;
  p.f32 = f32 != 0;
  if (lt_init()) {
    cublasLtMatmulHeuristicResult_t res[1];
    int got = 0;
    bool ok = heuristic(p, m, n, k, 0, 1, res, &got);
    ok = ok && got >= 1 && res[0].state == CUBLAS_STATUS_SUCCESS && res[0].workspaceSize == 0;
    if (ok) {
      cublasLtMatmulHeuristicResult_t chk;
      ok = cublasLtMatmulAlgoCheck(g_h, p.op, p.a, p.b, p.c, p.c, &res[0].algo, &chk) == CUBLAS_STATUS_SUCCESS &&
           chk.state == CUBLAS_STATUS_SUCCESS;
    }
    if (ok) { p.algo = res[0].algo; p.idx = 0; }
    p.ok = ok;
  }
  g_pick.emplace(key, p);
  return p.ok;
}

// out = x @ w^T with the cached choice for (shape, rule); false (nothing launched) when there is none or cuBLASLt
// refuses the call (e.g. an empty workspace for an algorithm that needs one)
bool lt_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t rule, torch::Tensor ws) {
  const int64_t m = x.size(0), k = x.size(1), n = w.size(0);
  auto it = g_pick.find(std::make_tuple(m, n, k, rule));
  if (it == g_pick.end() || !it->second.ok) return false;
  Pick& p = it->second;
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && out.is_contiguous() && w.size(1) == k && out.size(0) == m &&
              out.size(1) == n && x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16 &&
              out.scalar_type() == (p.f32 ? at::kFloat : at::kBFloat16), "lt_run: bad operands");
  const float one = 1.f, zero = 0.f;
  return cublasLtMatmul(g_h, p.op, &one, w.data_ptr(), p.a, x.data_ptr(), p.b, &zero, out.data_ptr(), p.c,
                        out.data_ptr(), p.c, &p.algo, ws.numel() ? ws.data_ptr() : nullptr, (size_t)ws.numel(),
                        at::cuda::getCurrentCUDAStream()) == CUBLAS_STATUS_SUCCESS;
}

void qk_prep(torch::Tensor qkv, torch::Tensor pos, torch::Tensor cos_sin, torch::Tensor loc, torch::Tensor k_scale,
             torch::Tensor v_scale, torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, int64_t rope, double eps);
void route_norm_comb(torch::Tensor comb, torch::Tensor bias, torch::Tensor ls, torch::Tensor wraw, torch::Tensor ids,
                     torch::Tensor lids, torch::Tensor tw, torch::Tensor x, double mult, double route_eps, double eps,
                     torch::Tensor hdead);
void route_norm_scat(torch::Tensor comb, torch::Tensor bias, torch::Tensor ls, torch::Tensor wraw, torch::Tensor ids,
                     torch::Tensor lids, torch::Tensor tw, torch::Tensor cnt, torch::Tensor rank, torch::Tensor xs,
                     int64_t Rs, torch::Tensor pos, torch::Tensor groups, torch::Tensor ctl, double mult,
                     double route_eps, double eps, torch::Tensor hdead);
void boundary(torch::Tensor branch, torch::Tensor stream_in, torch::Tensor alpha, torch::Tensor beta,
              torch::Tensor pre_w, torch::Tensor stream_out, torch::Tensor out, double post_eps, double pre_eps,
              torch::Tensor dead0, torch::Tensor dead1, torch::Tensor zc);
void bnd1(torch::Tensor a, torch::Tensor stream_in, torch::Tensor alpha, torch::Tensor beta, torch::Tensor pre_w,
          torch::Tensor out, torch::Tensor r1, double post_eps, double pre_eps, torch::Tensor dead0, torch::Tensor dead1,
          torch::Tensor zc);
void bnd2(torch::Tensor f, torch::Tensor stream_in, torch::Tensor a, torch::Tensor r1, torch::Tensor alpha1,
          torch::Tensor beta1, torch::Tensor post_w, torch::Tensor alpha2, torch::Tensor beta2, torch::Tensor pre_w,
          torch::Tensor stream_out, torch::Tensor out, double post_eps, double pre_eps);
"""

# ---------------------------------------------------------------------------------------------------------------------
# Experts: fused NVFP4-dequant wgmma grouped GEMMs (+ route count and the post-expert norm / weighted sum).
# Routes are sorted by expert into xs[64 K-groups][Rs rows][128 B] (K permuted to the weights' lossless order, 16-byte
# chunks swizzled by row & 7; expert regions 8-row aligned), with an item table: groups of <= 128 rows (full blocks
# expert-major, then the tails widest first). pf_gemm is persistent and warp-specialized (1 CTA / SM: a producer
# warpgroup + 2 consumer warpgroups); items = (group, 256-row weight tile) over full K from a dynamic queue (one
# atomicAdd per item); a pipeline stage = 2 K-groups: 18 KB of weights (codes bit-placed for the m64nNk16 register-A
# fragment, 8-bit block scales) + the group's activation rows (N <= 128). Consumers dequantize in registers (8 int + 4
# HMUL2 per 8 codes, exact) and issue RS wgmma m64nNk16 (N in {16, 64, 128}). G1's epilogue writes
# silu(gs * gate) * (gs * up) in BF16 straight into G2's activation layout; G2's writes y [Rs, 4096] (BF16, unscaled).
# ---------------------------------------------------------------------------------------------------------------------
PF_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

#include <c10/cuda/CUDAException.h>

namespace pf {

static inline cudaStream_t cur_stream() { return at::cuda::getCurrentCUDAStream().stream(); }

#define PF_S 4                     // ring stages (a stage = one unit of 2 K-groups)
#define PF_ALIGN 8                 // expert regions start at multiples of 8 rows (the 128B swizzle period)
#define PF_NB 128                  // rows per token block (the widest wgmma N)
#define PF_WU 18432                // weight unit: codes 2 x 8 KB + scales 2 x 1 KB
#define PF_AK 16384                // a K-group's activation slot in a stage (128 rows x 128 B)
#define PF_STG (2 * PF_AK + PF_WU) // 51200 B
#define PF_SMEM (PF_S * PF_STG + 1024)
#define PF_UNITS 32                // units per item (K = 4096 = 64 K-groups)
#define PF_G1_TILES 32             // GEMM1 weight tiles (8192 W13 rows / 256)

// wgmma widths built: 16, 64, 128 (more widths make ptxas serialize the wgmmas, C7512; so do {16, 128} and {64, 128})
__device__ __forceinline__ float tanh_apx(float x) { float y; asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ int pf_width(int n) { return n <= 16 ? 16 : n <= 64 ? 64 : 128; }
__device__ __forceinline__ uint32_t pf_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint64_t pf_desc(uint32_t saddr) {   // K-major, 128B swizzle, SBO 1024 B
  uint64_t d;
  asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "r"(((saddr & 0x3FFFFu) >> 4) | 0x10000u), "r"(0x40000040u));
  return d;
}
__device__ __forceinline__ void pf_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
// wgmma.fence taking a half's 16 A registers and 2 descriptors as inputs: they are all formed before the fence, so no
// non-wgmma instruction defines a wgmma input inside the pipeline stage (ptxas C7513 would serialize every wgmma)
__device__ __forceinline__ void pf_fence_in(const uint32_t (&A)[2][8], uint64_t d0, uint64_t d1) {
  asm volatile("wgmma.fence.sync.aligned;" :: "r"(A[0][0]), "r"(A[0][1]), "r"(A[0][2]), "r"(A[0][3]), "r"(A[0][4]),
               "r"(A[0][5]), "r"(A[0][6]), "r"(A[0][7]), "r"(A[1][0]), "r"(A[1][1]), "r"(A[1][2]), "r"(A[1][3]),
               "r"(A[1][4]), "r"(A[1][5]), "r"(A[1][6]), "r"(A[1][7]), "l"(d0), "l"(d1) : "memory");
}
// every lane arrives on the stage's empty barrier (count 256), predicated (no branch inside the wgmma pipeline)
__device__ __forceinline__ void pf_release(uint32_t emptyb, int sprev) {
  asm volatile("{\n .reg .pred p;\n setp.ge.s32 p, %1, 0;\n @p mbarrier.arrive.shared::cta.b64 _, [%0];\n}"
               :: "r"(emptyb + sprev * 8), "r"(sprev) : "memory");
}
__device__ __forceinline__ void pf_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K> __device__ __forceinline__ void pf_waitg() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(K) : "memory"); }
__device__ __forceinline__ void pf_mb_init(uint32_t a, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(a), "r"(c) : "memory"); }
__device__ __forceinline__ void pf_mb_wait(uint32_t a, int par) {
  asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}"
               :: "r"(a), "r"(par) : "memory");
}
__device__ __forceinline__ void pf_mb_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory"); }
__device__ __forceinline__ void pf_mb_expect(uint32_t a, uint32_t b) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(a), "r"(b) : "memory");
}
__device__ __forceinline__ void pf_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ uint4 pf_lds128(uint32_t a) {
  uint4 r; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a)); return r;
}
__device__ __forceinline__ uint32_t pf_lds32(uint32_t a) { uint32_t r; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a)); return r; }
__device__ __forceinline__ uint32_t pf_bmul_lo(uint32_t a, uint32_t s2) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s2)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t pf_bmul_hi(uint32_t a, uint32_t s2) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s2)));
  return *reinterpret_cast<uint32_t*>(&r);
}
template <int N> __device__ __forceinline__ void pf_wg(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc);
PF_WRAPPERS


// grid T x 256: each token's local routes -> rows pos = start[e] + rank of the gather layout xs[64][Rs][128 B]
// (16-byte chunk c of K-group G holds words G * 32 + c + 8u, u = 0..3, i.e. the weights' lossless K order; chunks
// swizzled by row & 7). Block 0's warp 0 also writes the item groups and resets the queue counters (ctl).
__global__ void __launch_bounds__(256) pf_scatter_kernel(const uint32_t* __restrict__ x, const int* __restrict__ lids,
                                                         const int* __restrict__ cnt, const int* __restrict__ rank,
                                                         uint4* __restrict__ xs, int Rs, int* __restrict__ pos,
                                                         int4* __restrict__ groups, int* __restrict__ ctl) {
  __shared__ int sbase[32];
  const int t = blockIdx.x, tid = threadIdx.x;
  if (tid < 32) {
    const int c = cnt[tid];
    const int p = (c + PF_ALIGN - 1) & ~(PF_ALIGN - 1);
    int incl = p;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (tid >= o) incl += v;
    }
    const int base = incl - p;
    sbase[tid] = base;
    if (t == 0) {
      const int fb = c / PF_NB, tail = c - fb * PF_NB;
      int fincl = fb;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, fincl, o);
        if (tid >= o) fincl += v;
      }
      const int nfull = __shfl_sync(0xffffffffu, fincl, 31);
      for (int b = 0; b < fb; ++b) groups[fincl - fb + b] = make_int4(tid, base + b * PF_NB, PF_NB, PF_NB);
      const int wd = tail ? pf_width(tail) : 0;
      int tb = nfull;
#pragma unroll
      for (int k = 0; k < 5; ++k) {
        const int wk = k == 0 ? 128 : k == 1 ? 96 : k == 2 ? 64 : k == 3 ? 32 : 16;
        const unsigned m = __ballot_sync(0xffffffffu, wd == wk);
        if (wd == wk) groups[tb + __popc(m & ((1u << tid) - 1u))] = make_int4(tid, base + fb * PF_NB, tail, wk);
        tb += __popc(m);
      }
      if (tid == 0) { ctl[0] = tb; ctl[1] = 0; ctl[2] = 0; }
    }
  }
  __syncthreads();
  const uint32_t* src = x + (size_t)t * 2048;
  uint4 v[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int j = tid + 256 * h;
    const uint32_t* s = src + (j >> 3) * 32 + (j & 7);
    v[h] = make_uint4(s[0], s[8], s[16], s[24]);
  }
#pragma unroll 1
  for (int k = 0; k < 8; ++k) {
    const int i = t * 8 + k;
    const int e = lids[i];
    if (e < 0 || e >= 32) {
      if (tid == 0) pos[i] = -1;
      continue;
    }
    const int p = sbase[e] + rank[i];
    if (tid == 0) pos[i] = p;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int j = tid + 256 * h, G = j >> 3, c = j & 7;
      xs[((size_t)G * Rs + p) * 8 + (c ^ (p & 7))] = v[h];
    }
  }
}

// One item (group of nrows <= N rows, weight tile) for this consumer warp: 32 units of the ring, then the epilogue.
template <int N, bool G1>
__device__ __forceinline__ void pf_item(uint32_t sbase, uint32_t fullb, uint32_t emptyb, int& s, int& ph, int4 info,
                                        const float* __restrict__ gs, __nv_bfloat16* __restrict__ out, int Rs) {
  const int ct = threadIdx.x - 128, cw = ct >> 5, lane = ct & 31;
  const int v = cw >> 2, w = cw & 3, g = lane >> 2, t4 = lane & 3;
  float acc[2][N / 2];
#pragma unroll
  for (int b = 0; b < 2; ++b)
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[b][i] = 0.f;
  uint32_t H0[2][8], H1[2][8];
  const int e = info.x & 0xff, tile = info.x >> 8, row0 = info.y, nrows = info.z;
  const uint32_t oc0 = ((v * 8 + w) * 32 + lane) * 16, oc1 = ((v * 8 + 4 + w) * 32 + lane) * 16;
  const uint32_t osc = 2 * 8192 + ((v * 4 + w) * 32 + lane) * 4;
  int sprev = -1;
  // the stage base, its wgmma descriptor and the barrier addresses formed once and pinned in registers: ptxas
  // otherwise re-derived them from the generic pointer every unit (S2UR SR_CgaCtaId / SR_SWINHI + ~10 uniform ops)
  uint32_t sb_ = sbase;
  uint64_t db_ = pf_desc(sbase);
  asm volatile("" : "+r"(sb_), "+l"(db_), "+r"(fullb), "+r"(emptyb));
#pragma unroll 1
  for (int u = 0; u < PF_UNITS; ++u) {
    const int cs = s, par = ph;
    if (++s == PF_S) { s = 0; ph ^= 1; }
    pf_mb_wait(fullb + cs * 8, par);   // unit 0 too (the caller's wait on the same phase passed): no branch
    const uint32_t st = sb_ + cs * PF_STG, sa = st + 2 * PF_AK;
    uint4 cc0[2], cc1[2];
    uint32_t ccs[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      cc0[q] = pf_lds128(sa + q * 8192 + oc0);
      cc1[q] = pf_lds128(sa + q * 8192 + oc1);
      ccs[q] = pf_lds32(sa + osc + q * 1024);
    }
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const uint4 c0 = cc0[q], c1 = cc1[q];
      const uint32_t s20 = __byte_perm(ccs[q], 0u, 0x4140u) * 16u + 0x76807680u;
      const uint32_t s21 = __byte_perm(ccs[q], 0u, 0x4342u) * 16u + 0x76807680u;
      const uint64_t dq = db_ + (uint64_t)(cs * (PF_STG >> 4) + q * (PF_AK >> 4));   // (smem < 256 KB: no carry out)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t (&A)[2][8] = h ? H1 : H0;
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const int j = 2 * h + jj;
          const uint32_t q0 = j == 0 ? c0.x : j == 1 ? c0.y : j == 2 ? c0.z : c0.w;
          const uint32_t q1 = j == 0 ? c1.x : j == 1 ? c1.y : j == 2 ? c1.z : c1.w;
          A[0][4 * jj + 0] = pf_bmul_lo(q0 & 0x81C081C0u, s20);
          A[0][4 * jj + 1] = pf_bmul_hi(__funnelshift_l(q0, q0, 10) & 0x81C081C0u, s20);
          A[0][4 * jj + 2] = pf_bmul_lo(__funnelshift_l(q0, q0, 13) & 0x81C081C0u, s20);
          A[0][4 * jj + 3] = pf_bmul_hi(((q0 & 0x001B001Bu) * 0x4108u) & 0x81C081C0u, s20);
          A[1][4 * jj + 0] = pf_bmul_lo(q1 & 0x81C081C0u, s21);
          A[1][4 * jj + 1] = pf_bmul_hi(__funnelshift_l(q1, q1, 10) & 0x81C081C0u, s21);
          A[1][4 * jj + 2] = pf_bmul_lo(__funnelshift_l(q1, q1, 13) & 0x81C081C0u, s21);
          A[1][4 * jj + 3] = pf_bmul_hi(((q1 & 0x001B001Bu) * 0x4108u) & 0x81C081C0u, s21);
        }
        const uint64_t d0 = dq + 2 * (2 * h), d1 = dq + 2 * (2 * h + 1);
        pf_fence_in(A, d0, d1);
        pf_wg<N>(acc[0], A[0][0], A[0][1], A[0][2], A[0][3], d0);
        pf_wg<N>(acc[1], A[1][0], A[1][1], A[1][2], A[1][3], d0);
        pf_wg<N>(acc[0], A[0][4], A[0][5], A[0][6], A[0][7], d1);
        pf_wg<N>(acc[1], A[1][4], A[1][5], A[1][6], A[1][7], d1);
        pf_commit();
        pf_waitg<1>();   // the other half's group is done: its A registers and (first half) the previous stage are free
        if (q == 0 && h == 0) pf_release(emptyb, sprev);
      }
    }
    sprev = cs;
  }
  pf_waitg<0>();
  pf_release(emptyb, sprev);
  if (G1) {
    const float sc = gs[e] * 128.f;   // 8-bit WS multipliers are scale * 2^119: the products carry 2^-7
    const int G2 = 2 * tile + v;      // GEMM2's K-group of this warpgroup's 64 intermediate columns
    // straight-line: every pair's math unconditional, only the stores predicated (a per-pair branch would make
    // each pair's ex2 / rcp chain its own basic block); the store address of step i is the cc base + 8 i rows, as
    // slot & 7 = (row0 + 2 t4 + cc + 8 i) & 7 does not depend on i
    __nv_bfloat162* pc[2];
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
      const int s0 = row0 + 2 * t4 + cc;
      pc[cc] = reinterpret_cast<__nv_bfloat162*>(out + ((size_t)G2 * Rs + s0) * 64 + (((2 * w + (g & 1)) ^ (s0 & 7)) << 3) +
                                                 2 * (g >> 1));
    }
#pragma unroll
    for (int i = 0; i < N / 8; ++i)
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        const float g0 = acc[0][4 * i + cc] * sc, g1 = acc[0][4 * i + 2 + cc] * sc;
        const float u0 = acc[1][4 * i + cc] * sc, u1 = acc[1][4 * i + 2 + cc] * sc;
        const float hg0 = 0.5f * g0, hg1 = 0.5f * g1;
        const float h0 = fmaf(hg0, tanh_apx(hg0), hg0) * u0, h1 = fmaf(hg1, tanh_apx(hg1), hg1) * u1;
        const __nv_bfloat162 hv = __floats2bfloat162_rn(h0, h1);
        if (8 * i + 2 * t4 + cc < nrows) pc[cc][i * 256] = hv;   // 8 rows x 64 BF16 = 256 BF16 pairs per step
      }
  } else {
    // as G1: two base pointers per (b, cc), straight-line conversions, predicated stores
    __nv_bfloat162* pb[2][2];
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
      for (int cc = 0; cc < 2; ++cc)
        pb[b][cc] = reinterpret_cast<__nv_bfloat162*>(out + (size_t)(row0 + 2 * t4 + cc) * 4096 + tile * 256 +
                                                      (v * 8 + b * 4 + w) * 16 + 2 * g);
#pragma unroll
    for (int i = 0; i < N / 8; ++i)
#pragma unroll
      for (int cc = 0; cc < 2; ++cc) {
        const __nv_bfloat162 y0 = __floats2bfloat162_rn(acc[0][4 * i + cc] * 128.f, acc[0][4 * i + 2 + cc] * 128.f);
        const __nv_bfloat162 y1 = __floats2bfloat162_rn(acc[1][4 * i + cc] * 128.f, acc[1][4 * i + 2 + cc] * 128.f);
        if (8 * i + 2 * t4 + cc < nrows) {   // 8 rows x 4096 BF16 = 16384 BF16 pairs per step
          pb[0][cc][i * 16384] = y0;
          pb[1][cc][i * 16384] = y1;
        }
      }
  }
}

// Persistent grouped GEMM: G1 = W13 (32 tiles of 256 rows), G2 = W2 (16 tiles). wunits [32 experts][NT][32][18432].
template <bool G1>
__global__ void __launch_bounds__(384, 1) pf_gemm_kernel(const uint8_t* __restrict__ wunits, const int4* __restrict__ groups,
                                                          int* __restrict__ ctl, const uint8_t* __restrict__ act, int Rs,
                                                          const float* __restrict__ gs, __nv_bfloat16* __restrict__ out,
                                                          int* __restrict__ done, int dep) {
  constexpr int NT = G1 ? PF_G1_TILES : 16;   // GEMM1's tiles per item group: also GEMM2's poll target
  extern __shared__ uint8_t pf_raw[];
  uint8_t* sm = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(pf_raw) + 1023) & ~(uintptr_t)1023);
  __shared__ __align__(8) uint64_t bar_full[PF_S], bar_empty[PF_S];
  __shared__ __align__(16) int4 s_info[PF_S];
  const int tid = threadIdx.x, warp = tid >> 5;
  if (G1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // GEMM2 may launch (it waits)
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < PF_S; ++i) { pf_mb_init(pf_u32(&bar_full[i]), 1); pf_mb_init(pf_u32(&bar_empty[i]), 256); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const uint32_t sbase = pf_u32(sm), fullb = pf_u32(bar_full), emptyb = pf_u32(bar_empty), infob = pf_u32(s_info);
  if (warp < 4) {   // producer warpgroup: one thread streams the items' units through the ring
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 0) {
      const int nitems = ctl[0] * NT;
      int s = 0, ph = 0;
      int pre = -1;   // G2: the item whose first PF_S weight units were issued before griddepcontrol.wait
      if (!G1) {
        pre = atomicAdd(&ctl[2], 1);
        if (pre < nitems) {
          const int gi = pre / NT, tile = pre - gi * NT;
          const int4 gr = groups[gi];
          const uint8_t* wsrc = wunits + (size_t)(gr.x * NT + tile) * PF_UNITS * PF_WU;
          const uint32_t ab = (uint32_t)gr.w * 128u;
#pragma unroll 1
          for (int u = 0; u < PF_S; ++u) {   // the ring is empty: no empty-barrier wait
            asm volatile("st.shared.v4.s32 [%0], {%1, %2, %3, %4};" :: "r"(infob + u * 16), "r"(gr.x | (tile << 8)),
                         "r"(gr.y), "r"(gr.z), "r"(gr.w | (gi << 8)) : "memory");
            const uint32_t fb = fullb + u * 8, st = sbase + u * PF_STG;
            pf_mb_expect(fb, PF_WU + 2 * ab);
            pf_bulk(st + 2 * PF_AK, wsrc + (size_t)u * PF_WU, PF_WU, fb);
          }
        }
        if (!dep) asm volatile("griddepcontrol.wait;" ::: "memory");   // GEMM1 complete: its output (act) is visible
      }
      for (;;) {
        const int it = pre >= 0 ? pre : atomicAdd(&ctl[G1 ? 1 : 2], 1);
        const bool prefilled = pre >= 0;
        pre = -1;
        if (it >= nitems) break;
        const int gi = it / NT, tile = it - gi * NT;
        const int4 gr = groups[gi];
        const uint8_t* wsrc = wunits + (size_t)(gr.x * NT + tile) * PF_UNITS * PF_WU;
        const uint8_t* asrc = act + (size_t)gr.y * 128;
        const uint32_t ab = (uint32_t)gr.w * 128u;
        if (!G1 && dep) {   // GEMM1's 32 tiles of this group stored and released
          int v;
          for (;;) {
            asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(done + gi) : "memory");
            if (v >= PF_G1_TILES) break;
            __nanosleep(256);
          }
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
#pragma unroll 1
        for (int u = 0; u < PF_UNITS; ++u) {
          if (prefilled && u < PF_S) {   // weights already in flight: the activations only
            const uint32_t fb = fullb + s * 8, st = sbase + s * PF_STG;
            pf_bulk(st, asrc + (size_t)(2 * u) * Rs * 128, ab, fb);
            pf_bulk(st + PF_AK, asrc + (size_t)(2 * u + 1) * Rs * 128, ab, fb);
            if (++s == PF_S) { s = 0; ph ^= 1; }
            continue;
          }
          pf_mb_wait(emptyb + s * 8, ph ^ 1);
          asm volatile("st.shared.v4.s32 [%0], {%1, %2, %3, %4};" :: "r"(infob + s * 16), "r"(gr.x | (tile << 8)),
                       "r"(gr.y), "r"(gr.z), "r"(gr.w | (gi << 8)) : "memory");
          const uint32_t fb = fullb + s * 8, st = sbase + s * PF_STG;
          pf_mb_expect(fb, PF_WU + 2 * ab);
          pf_bulk(st + 2 * PF_AK, wsrc + (size_t)u * PF_WU, PF_WU, fb);
          pf_bulk(st, asrc + (size_t)(2 * u) * Rs * 128, ab, fb);
          pf_bulk(st + PF_AK, asrc + (size_t)(2 * u + 1) * Rs * 128, ab, fb);
          if (++s == PF_S) { s = 0; ph ^= 1; }
        }
      }
      if (!G1 && dep) {   // the last GEMM2 producer: every poll is over; zero the counters for the next call
        if (atomicAdd(&ctl[3], 1) == (int)gridDim.x - 1) {
          for (int g = 0; g < ctl[0]; ++g) done[g] = 0;
          ctl[3] = 0;
        }
      }
      pf_mb_wait(emptyb + s * 8, ph ^ 1);   // end of the queue: a sentinel stage
      asm volatile("st.shared.s32 [%0], %1;" :: "r"(infob + s * 16), "r"(-1) : "memory");
      pf_mb_arrive(fullb + s * 8);
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  int s = 0, ph = 0;
  for (;;) {
    pf_mb_wait(fullb + s * 8, ph);
    const uint4 r = pf_lds128(infob + s * 16);
    const int4 info = make_int4((int)r.x, (int)r.y, (int)r.z, (int)r.w);
    if (info.x < 0) break;
    const int wd = info.w & 0xff;
    if (wd == 128) pf_item<128, G1>(sbase, fullb, emptyb, s, ph, info, gs, out, Rs);
    else if (wd == 64) pf_item<64, G1>(sbase, fullb, emptyb, s, ph, info, gs, out, Rs);
    else pf_item<16, G1>(sbase, fullb, emptyb, s, ph, info, gs, out, Rs);
    if (G1 && dep) {   // this item's 256 x N outputs are stored: count it for its group
      asm volatile("bar.sync 1, 256;" ::: "memory");
      if (threadIdx.x == 128) {
        __threadfence();
        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(done + (info.w >> 8)) : "memory");
      }
    }
  }
}

// per-expert route counts and each local route's rank within its expert (warp-aggregated atomics)
__global__ void __launch_bounds__(256) count_kernel(const int* __restrict__ lids, int n, int* __restrict__ cnt,
                                                    int* __restrict__ rank) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  int e = 32;
  if (i < n) {
    const int v = lids[i];
    e = (v >= 0 && v < 32) ? v : 32;
  }
  const bool loc = i < n && e < 32;
  const unsigned act = __ballot_sync(0xffffffffu, loc);
  if (loc) {
    const int lane = threadIdx.x & 31;
    const unsigned grp = __match_any_sync(act, e);
    const int leader = __ffs(grp) - 1;
    int base = 0;
    if (lane == leader) base = atomicAdd(&cnt[e], __popc(grp));
    base = __shfl_sync(grp, base, leader);
    rank[i] = base + __popc(grp & ((1u << lane) - 1u));
  } else if (i < n) {
    rank[i] = -1;
  }
}


template <bool CS>
__device__ __forceinline__ uint4 ldy(const __nv_bfloat16* p) {
  return CS ? __ldcs(reinterpret_cast<const uint4*>(p)) : *reinterpret_cast<const uint4*>(p);
}

// out[t] = sum over t's local routes (in route order) of tw * rmsnorm(gs2[e] * y[pos] * (1 + w)), BF16.
// 256 threads per token, thread i owns columns 8 i and 2048 + 8 i; the next valid route's rows are prefetched
// during the current one's reduction. CS: y loaded evict-first (y is dead after this kernel).
template <bool CS>
__device__ __forceinline__ void post6(const __nv_bfloat16* __restrict__ y, const int* __restrict__ pos, const int* __restrict__ lids,
                                      const float* __restrict__ tw, const float* __restrict__ gs2,
                                      const __nv_bfloat16* __restrict__ wpost, __nv_bfloat16* __restrict__ out,
                                      float eps) {
  __shared__ float red[16];
  const int t = blockIdx.x, i = threadIdx.x, w = i >> 5, l = i & 31;
  const int4 pa = *reinterpret_cast<const int4*>(pos + (size_t)t * 8);
  const int4 pb = *reinterpret_cast<const int4*>(pos + (size_t)t * 8 + 4);
  const int pk[8] = {pa.x, pa.y, pa.z, pa.w, pb.x, pb.y, pb.z, pb.w};
  unsigned vm = 0;
#pragma unroll
  for (int q = 0; q < 8; ++q) vm |= (pk[q] >= 0 ? 1u : 0u) << q;
  float wv[2][8], acc[2][8];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 wr = *reinterpret_cast<const uint4*>(wpost + 8 * i + 2048 * h);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wr);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(wb[j]);
      wv[h][2 * j] = 1.f + f.x;
      wv[h][2 * j + 1] = 1.f + f.y;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[h][j] = 0.f;
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");   // GEMM2: y
  // routes in order; the current and next valid route's rows (pk indexed with compile-time q only)
  uint4 yc[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  bool have = false;
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    if (!(vm & (1u << q))) continue;
    if (!have) {   // the first valid route: its rows were not prefetched
#pragma unroll
      for (int h = 0; h < 2; ++h)
        yc[h] = ldy<CS>(y + (size_t)pk[q] * 4096 + 8 * i + 2048 * h);
      have = true;
    }
    // prefetch the next valid route's rows (q' > q)
    uint4 yn[2] = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
    bool nxt = false;
#pragma unroll
    for (int q2 = q + 1; q2 < 8; ++q2) {
      if (!nxt && (vm & (1u << q2))) {
#pragma unroll
        for (int h = 0; h < 2; ++h)
          yn[h] = ldy<CS>(y + (size_t)pk[q2] * 4096 + 8 * i + 2048 * h);
        nxt = true;
      }
    }
    const float sc = gs2[lids[t * 8 + q]], wt = tw[t * 8 + q];
    float v[2][8], ssh[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(&yc[h]);
      float ss = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(yb[j]);
        v[h][2 * j] = f.x * sc * wv[h][2 * j];
        v[h][2 * j + 1] = f.y * sc * wv[h][2 * j + 1];
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) ss = fmaf(v[h][j], v[h][j], ss);
#pragma unroll
      for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      ssh[h] = ss;
    }
    if (l == 0) { red[w] = ssh[0]; red[w + 8] = ssh[1]; }
    __syncthreads();
    float tot = l < 16 ? red[l] : 0.f;
#pragma unroll
    for (int o = 16; o; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
    __syncthreads();
    const float r = rsqrtf(tot * (1.f / 4096.f) + eps) * wt;
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int j = 0; j < 8; ++j) acc[h][j] = fmaf(v[h][j], r, acc[h][j]);
    yc[0] = yn[0];
    yc[1] = yn[1];
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint4 o;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int j = 0; j < 4; ++j) ob[j] = __floats2bfloat162_rn(acc[h][2 * j], acc[h][2 * j + 1]);
    *reinterpret_cast<uint4*>(out + (size_t)t * 4096 + 8 * i + 2048 * h) = o;
  }
}


#define POST6_ARGS const __nv_bfloat16* __restrict__ y, const int* __restrict__ pos, const int* __restrict__ lids, \
    const float* __restrict__ tw, const float* __restrict__ gs2, const __nv_bfloat16* __restrict__ wpost, \
    __nv_bfloat16* __restrict__ out, float eps
__global__ void __launch_bounds__(256) post6_kernel(POST6_ARGS) { post6<false>(y, pos, lids, tw, gs2, wpost, out, eps); }
// from T 1024: 64 registers (4 CTAs / SM) and evict-first y loads
__global__ void __launch_bounds__(256, 4) post6b_kernel(POST6_ARGS) { post6<true>(y, pos, lids, tw, gs2, wpost, out, eps); }

}  // namespace pf

void pf_scatter(torch::Tensor x, torch::Tensor lids, torch::Tensor cnt, torch::Tensor rank, torch::Tensor xs,
                int64_t Rs, torch::Tensor pos, torch::Tensor groups, torch::Tensor ctl) {
  const int T = x.size(0);
  pf::pf_scatter_kernel<<<T, 256, 0, pf::cur_stream()>>>(
      (const uint32_t*)x.data_ptr(), (const int*)lids.data_ptr(), (const int*)cnt.data_ptr(),
      (const int*)rank.data_ptr(), (uint4*)xs.data_ptr(), (int)Rs, (int*)pos.data_ptr(), (int4*)groups.data_ptr(),
      (int*)ctl.data_ptr());
}

void pf_gemm(torch::Tensor wunits, torch::Tensor groups, torch::Tensor ctl, torch::Tensor act, int64_t Rs,
             torch::Tensor gs, torch::Tensor out, int64_t g1, int64_t ctas, torch::Tensor done, int64_t dep) {
  static bool attr[2] = {false, false};
  auto k = g1 ? pf::pf_gemm_kernel<true> : pf::pf_gemm_kernel<false>;
  if (!attr[g1 ? 1 : 0]) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, PF_SMEM);
    attr[g1 ? 1 : 0] = true;
  }
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3((unsigned)ctas);
  c.blockDim = dim3(384);
  c.dynamicSmemBytes = PF_SMEM;
  c.stream = pf::cur_stream();
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  a[0].val.programmaticStreamSerializationAllowed = 1;
  c.attrs = a;
  c.numAttrs = g1 ? 0 : 1;   // GEMM2: a PDL secondary of GEMM1
  C10_CUDA_CHECK(cudaLaunchKernelEx(&c, k, (const uint8_t*)wunits.data_ptr(), (const int4*)groups.data_ptr(),
                                    (int*)ctl.data_ptr(), (const uint8_t*)act.data_ptr(), (int)Rs,
                                    (const float*)gs.data_ptr(), (__nv_bfloat16*)out.data_ptr(),
                                    (int*)done.data_ptr(), (int)dep));
}

void moe_count(torch::Tensor lids, torch::Tensor cnt, torch::Tensor rank) {
  const int n = lids.numel();
  pf::count_kernel<<<(n + 255) / 256, 256, 0, pf::cur_stream()>>>(
      (const int*)lids.data_ptr(), n, (int*)cnt.data_ptr(), (int*)rank.data_ptr());
}

void moe_post(torch::Tensor y, torch::Tensor pos, torch::Tensor lids, torch::Tensor tw, torch::Tensor gs2,
              torch::Tensor wpost, torch::Tensor out, double eps) {
  const int T = out.size(0);
  TORCH_CHECK(pos.is_contiguous() && lids.is_contiguous() && tw.is_contiguous() && out.is_contiguous() &&
              y.is_contiguous() && y.size(1) == 4096 && pos.numel() == (int64_t)T * 8, "moe_post: layouts");
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(T);
  c.blockDim = dim3(256);
  c.stream = pf::cur_stream();
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  a[0].val.programmaticStreamSerializationAllowed = 1;
  c.attrs = a;
  c.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&c, T >= 1024 ? pf::post6b_kernel : pf::post6_kernel,
      (const __nv_bfloat16*)y.data_ptr(), (const int*)pos.data_ptr(), (const int*)lids.data_ptr(),
      (const float*)tw.data_ptr(), (const float*)gs2.data_ptr(), (const __nv_bfloat16*)wpost.data_ptr(),
      (__nv_bfloat16*)out.data_ptr(), (float)eps));
}
"""
PF_CPP = """
void pf_scatter(torch::Tensor x, torch::Tensor lids, torch::Tensor cnt, torch::Tensor rank, torch::Tensor xs,
                int64_t Rs, torch::Tensor pos, torch::Tensor groups, torch::Tensor ctl);
void pf_gemm(torch::Tensor wunits, torch::Tensor groups, torch::Tensor ctl, torch::Tensor act, int64_t Rs,
             torch::Tensor gs, torch::Tensor out, int64_t g1, int64_t ctas, torch::Tensor done, int64_t dep);
void moe_count(torch::Tensor lids, torch::Tensor cnt, torch::Tensor rank);
void moe_post(torch::Tensor y, torch::Tensor pos, torch::Tensor lids, torch::Tensor tw, torch::Tensor gs2,
              torch::Tensor wpost, torch::Tensor out, double eps);
"""


def _pf_wrappers():
    """wgmma m64nNk16 (BF16, A from registers) wrappers for the built widths."""
    out = []
    for n in (16, 64, 128):
        nr = n // 2
        regs = ",".join(f"%{i}" for i in range(nr))
        a = ",".join(f"%{nr + i}" for i in range(4))
        outs = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
        out.append(
            f"template <> __device__ __forceinline__ void pf_wg<{n}>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {{\n"
            f'  asm volatile("wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{{a}}}, %{nr + 4}, 1, 1, 1, 0;\\n"\n'
            f"    : {outs}\n"
            f'    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n'
            "}")
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------------------------------
# CUTLASS 3.x sm90 GEMM for the o / unpooler projections at CUT_RULES' T ranges (the image's CUTLASS headers, shipped
# with flashinfer): TMA warp-specialized pingpong, 128 x 192 x 64 tile, cluster 1x1, persistent, BF16 in / out, FP32
# accumulate (same K order as cuBLAS's nvjet: bit-identical output). Built WITHOUT CUTLASS's grid-dependency control:
# with it the PDL followers launch mid-GEMM and run slower. Headers missing or the build failing: cuBLAS(Lt) instead.
# ---------------------------------------------------------------------------------------------------------------------
CUT_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler.hpp"
#include "cutlass/util/packed_stride.hpp"
using namespace cute;
namespace cut {
using EA = cutlass::bfloat16_t;
using ED = cutlass::bfloat16_t;
using LA = cutlass::layout::RowMajor;      // x [T, k]
using LB = cutlass::layout::ColumnMajor;   // w [n, k] as k x n
using LD = cutlass::layout::RowMajor;      // out [T, n]
using Tile = Shape<_128, _192, _64>;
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
}  // namespace cut

// out [T, n] (BF16) = x [T, k] @ w [n, k]^T, FP32 accumulate; false: nothing launched (the caller falls back)
bool cut_run(torch::Tensor x, torch::Tensor w, torch::Tensor out) {
  using namespace cut;
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && out.is_contiguous() && x.scalar_type() == at::kBFloat16 &&
              w.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16 && x.size(1) == w.size(1) &&
              out.size(0) == x.size(0) && out.size(1) == w.size(0), "cut_run: bad operands");
  const int M = x.size(0), k = x.size(1), N = w.size(0);
  auto sA = cutlass::make_cute_packed_stride(typename K::StrideA{}, make_shape(M, k, 1));
  auto sB = cutlass::make_cute_packed_stride(typename K::StrideB{}, make_shape(N, k, 1));
  auto sD = cutlass::make_cute_packed_stride(typename K::StrideD{}, make_shape(M, N, 1));
  typename G::Arguments a{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, k, 1},
                          {(const EA*)x.data_ptr(), sA, (const EA*)w.data_ptr(), sB},
                          {{1.f, 0.f}, nullptr, sD, (ED*)out.data_ptr(), sD}};
  G g;
  if (G::get_workspace_size(a) != 0 || g.can_implement(a) != cutlass::Status::kSuccess) return false;
  auto st = at::cuda::getCurrentCUDAStream().stream();
  if (g.initialize(a, nullptr, st) != cutlass::Status::kSuccess) return false;
  return g.run(st, nullptr, false) == cutlass::Status::kSuccess;
}
"""
CUT_RULES = {"o": [(720, 768), (2944, 3100)], "unpooler": [(720, 768)]}

# ---------------------------------------------------------------------------------------------------------------------
# Attention: fmha7 + gather_kp + combine_ng, adapted from https://github.com/keell0renz/muse-open-kernel-challenge
# kernels/muse_prefill_layer.py (Apache-2.0, (c) 2026 team keell0renz), CUDA from ZhimaoL/sglang okc/cand12pre +
# okc/x-n72-naw okc_patch/_cuda_src_fmha.py (Apache-2.0). Modified: specialized to the all-MUFU exp2 configuration
# (their PFMHA_EXACT=1; the piecewise-linear exp2 paths removed) and FP32 split-KV partials.
# coder-pfexp: a polynomial exp2 arm (written from scratch, FA4 technique) on a tuned subset of column groups.
# ---------------------------------------------------------------------------------------------------------------------
ZH_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define DINL __device__ __forceinline__

namespace fmha {

DINL void wgmma_fence()  { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DINL void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DINL void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N)); }

DINL void mbar_init(unsigned bar, unsigned count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DINL void mbar_arrive(unsigned bar) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar) : "memory");
}
DINL void mbar_expect_tx(unsigned bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "r"(bytes) : "memory");
}
DINL void bulk_g2s(void* smem_dst, const void* gsrc, unsigned bytes, unsigned bar) {
    unsigned sd = (unsigned)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(sd), "l"(gsrc), "r"(bytes), "r"(bar) : "memory");
}
DINL void mbar_wait(unsigned bar, unsigned phase) {
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n"
        "@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DINL void mbar_wait_sleep(unsigned bar, unsigned phase) {
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n"
        "@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase), "r"(0x989680) : "memory");
}
// non-blocking mbarrier phase test (1 if the phase with this parity has completed)
DINL unsigned mbar_test(unsigned bar, unsigned phase) {
    unsigned r;
    asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(r) : "r"(bar), "r"(phase) : "memory");
    return r;
}

// empty asm "uses": pin values in registers so ptxas does not move their definitions into a wgmma pipeline stage
DINL void fence_u(unsigned& x) { asm volatile("" : "+r"(x)); }
DINL void fence_f(float& x)    { asm volatile("" : "+f"(x)); }
template <int N> DINL void fence_ubank(unsigned (&b)[N]) {
#pragma unroll
    for (int i = 0; i < N; i++) fence_u(b[i]);
}
template <int N> DINL void fence_fbank(float (&b)[N]) {
#pragma unroll
    for (int i = 0; i < N; i++) fence_f(b[i]);
}

DINL unsigned long long desc_lo(unsigned lo) { return (unsigned long long)lo | (8ull << 32); }
DINL unsigned long long desc_lo_s(unsigned lo) { return (unsigned long long)lo | (64ull << 32); }   // SBO 1024 B

// S (F16 accumulator, 64 x 128) += Q (registers) K^T, FP8 operands
template <int ACC>
DINL void wgmma_qk(unsigned* d, unsigned* a, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
          "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
          "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
          "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "n"(ACC));
}

// the same with Q from shared memory
template <int ACC>
DINL void wgmma_qk_ss(unsigned* d, unsigned long long da, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        " %32, %33, p, 1, 1;\n}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
          "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
          "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
          "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
        : "l"(da), "l"(db), "n"(ACC));
}

DINL __half2 u32h2(unsigned v) { return *reinterpret_cast<__half2*>(&v); }
DINL unsigned h2u32(__half2 v) { return *reinterpret_cast<unsigned*>(&v); }
DINL unsigned ex2_f16x2(unsigned x) {
    unsigned r;
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x));
    return r;
}

// exp2 on the FMA / ALU pipes for a pair of f16 arguments (FA4-style offload of MUFU): x clamped at -15 (2^-15 is 0
// in E4M3 anyway), n = rint(x) by a magic add (t = x + 1551: in [1024, 2048) f16 has unit spacing, so t's mantissa
// holds 527 + n, whose low 5 bits are 15 + n for n in [-15, 16]), f = x - n exact in [-0.5, 0.5], 2^f by a degree-3
// polynomial in f16 (coefficients tuned in f16; max rel error 5.6e-4 = 2^-10.8 over every f16 x in [-14, 8], below
// ex2.approx.f16x2's measured 9.8e-4), times 2^n = the f16 with exponent field 15 + n (n = -15 -> +0). Every step is
// explicit PTX f16x2 (no fast-math reassociation of the Cody-Waite split).
// coder-pfexp2 (1112-im): 1100's arm with 2^n by one IMAD instead of SHL + LOP3 (t's bits per half are 0x6600 + 15 + n:
// identical values); used by the NC = 4 instances
DINL unsigned ex2_poly_im(unsigned x) {
    unsigned t, rf, f, p, r;
    asm("max.f16x2 %0, %1, %2;" : "=r"(x) : "r"(x), "r"(0xCB80CB80u));          // -15
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(t) : "r"(x), "r"(0x660F660Fu));       // + 1551
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(rf) : "r"(t), "r"(0x660F660Fu));      // n
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(f) : "r"(x), "r"(rf));                 // f = x - n
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(f), "r"(0x2B0F2B0Fu), "r"(0x33C133C1u));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(p), "r"(f), "r"(0x398C398Cu));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(p), "r"(f), "r"(0x3C003C00u));
    const unsigned e = t * 1024u + 0xFE680000u;                                  // ((t - 0x6600) << 10) per half = 2^n
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(p), "r"(e));
    return r;
}
DINL unsigned ex2_poly_f16x2(unsigned x) {
    unsigned t, rf, f, p, r;
    asm("max.f16x2 %0, %1, %2;" : "=r"(x) : "r"(x), "r"(0xCB80CB80u));          // -15
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(t) : "r"(x), "r"(0x660F660Fu));       // + 1551
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(rf) : "r"(t), "r"(0x660F660Fu));      // n
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(f) : "r"(x), "r"(rf));                 // f = x - n
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(f), "r"(0x2B0F2B0Fu), "r"(0x33C133C1u));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(p), "r"(f), "r"(0x398C398Cu));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(p) : "r"(p), "r"(f), "r"(0x3C003C00u));
    const unsigned e = (t << 10) & 0x7C007C00u;                                  // 2^n per half
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(p), "r"(e));
    return r;
}
DINL unsigned short cvt_e4m3x2(unsigned h2) {
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2));
    return r;
}
// the key permutation of the V^T image (matches the P register fragment of the PV wgmma)
DINL int pi_lane(int lam) {
    return (lam & 1) | (((lam >> 2) & 3) << 1) | (((lam >> 1) & 1) << 3) | (lam & 16);
}

constexpr int SB = 16384;    // one 128-key block of K | V^T in global memory
constexpr int SBS = 17408;   // its shared-memory slot: K | V^T image + a 1 KB group of ones (the row-sum column)
// slot s (s < 8) offsets without a multiply: 17408 s = 16384 s | 1024 s, 1088 s = 1024 s | 64 s (no carries)
#define LCP_SS(s) ((((unsigned)(s)) << 14) | (((unsigned)(s)) << 10))
#define LCP_SL(s) ((((unsigned)(s)) << 10) | (((unsigned)(s)) << 6))
constexpr unsigned NEG = 0xFC00;   // f16 -inf
#define M_INIT (-30000.0f)

DINL void reg_dealloc_24() { asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory"); }
DINL void reg_alloc_160() { asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory"); }
DINL void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DINL void named_bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }

// Softmax of one 128-key block, in place on the F16 scores s: causal / window masks, lazy running max (the max moves
// only when some score exceeds it by more than 0.75 in log2 units; then al = 2^(m_old - m_new) rescales the
// accumulators), and P = 2^(s * qk2 + 7 - m) on MUFU ex2.approx.f16x2 (the +7 offset keeps P in E4M3's
// range: P <= 2^7.75 < 448); the column groups in PM use ex2_poly_f16x2 instead. Returns whether the max moved (resc).
template <int WIN, unsigned PM, int FL = 0>
DINL int softmax7(unsigned (&s)[32], float (&m)[2], float (&al)[2], __half2 (&nmc)[2], float qk2f, __half2 qk2h2,
                  int diag, int j0, int lim0, int t, int lowm = 0, int lo0 = 0) {
    if (WIN && lowm) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
            int k0 = j0 + 2 * t + 8 * j;
            if (k0 < lo0)         s[2 * j]     = (s[2 * j]     & 0xFFFF0000u) | NEG;
            if (k0 + 1 < lo0)     s[2 * j]     = (s[2 * j]     & 0x0000FFFFu) | (NEG << 16);
            if (k0 < lo0 + 1)     s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | NEG;
            if (k0 + 1 < lo0 + 1) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (NEG << 16);
        }
    }
    if (diag) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
            int k0 = j0 + 2 * t + 8 * j;
            if (k0 > lim0)     s[2 * j]     = (s[2 * j]     & 0xFFFF0000u) | NEG;
            if (k0 + 1 > lim0) s[2 * j]     = (s[2 * j]     & 0x0000FFFFu) | (NEG << 16);
            if (k0 > lim0 + 1)     s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | NEG;
            if (k0 + 1 > lim0 + 1) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (NEG << 16);
        }
    }
    al[0] = 1.0f; al[1] = 1.0f;
    int resc = 0;
    {
        __half2 t0v[8], t1v[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            t0v[j] = __hmax2(u32h2(s[4 * j]), u32h2(s[4 * j + 2]));
            t1v[j] = __hmax2(u32h2(s[4 * j + 1]), u32h2(s[4 * j + 3]));
        }
#pragma unroll
        for (int st = 4; st > 0; st >>= 1)
#pragma unroll
            for (int j = 0; j < 8; j++) if (j < st) {
                t0v[j] = __hmax2(t0v[j], t0v[j + st]);
                t1v[j] = __hmax2(t1v[j], t1v[j + st]);
            }
        bool ok;
        {
            const float f0 = fmaxf(__half2float(__low2half(t0v[0])), __half2float(__high2half(t0v[0])));
            const float f1 = fmaxf(__half2float(__low2half(t1v[0])), __half2float(__high2half(t1v[0])));
            ok = (f0 * qk2f <= m[0] + 0.75f) & (f1 * qk2f <= m[1] + 0.75f);
        }
        resc = !__all_sync(0xFFFFFFFFu, ok);
        if (resc) {
            const float f0 = fmaxf(__half2float(__low2half(t0v[0])), __half2float(__high2half(t0v[0])));
            const float f1 = fmaxf(__half2float(__low2half(t1v[0])), __half2float(__high2half(t1v[0])));
            float r0 = f0, r1 = f1;
            r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 1));
            r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 2));
            r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 1));
            r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 2));
            const float mn0 = fmaxf(m[0], r0 * qk2f);
            const float mn1 = fmaxf(m[1], r1 * qk2f);
            al[0] = exp2f(m[0] - mn0);
            al[1] = exp2f(m[1] - mn1);
            m[0] = mn0; m[1] = mn1;
            nmc[0] = __float2half2_rn(7.0f - mn0);
            nmc[1] = __float2half2_rn(7.0f - mn1);
        }
    }
#pragma unroll
    for (int j = 0; j < 32; j++) {
        const unsigned x = h2u32(__hfma2(u32h2(s[j]), qk2h2, nmc[j & 1]));
        s[j] = ((PM >> (j >> 1)) & 1u) ? ((FL & 8) ? ex2_poly_im(x) : ex2_poly_f16x2(x)) : ex2_f16x2(x);
    }
    return resc;
}

// P (f16x2 pairs) -> E4M3 in the PV wgmma's A-fragment order
DINL void softmax_cvt(const unsigned (&s)[32], unsigned (&pk)[16]) {
#pragma unroll
    for (int js = 0; js < 4; js++) {
        pk[4 * js]     = (unsigned)cvt_e4m3x2(s[8 * js])     | ((unsigned)cvt_e4m3x2(s[8 * js + 2]) << 16);
        pk[4 * js + 1] = (unsigned)cvt_e4m3x2(s[8 * js + 1]) | ((unsigned)cvt_e4m3x2(s[8 * js + 3]) << 16);
        pk[4 * js + 2] = (unsigned)cvt_e4m3x2(s[8 * js + 4]) | ((unsigned)cvt_e4m3x2(s[8 * js + 6]) << 16);
        pk[4 * js + 3] = (unsigned)cvt_e4m3x2(s[8 * js + 5]) | ((unsigned)cvt_e4m3x2(s[8 * js + 7]) << 16);
    }
}

// QK of one key block: Q from registers (3 consumer warpgroups) or from shared memory (4: no room for Q registers)
template <int NC>
DINL void issue_qk(unsigned (&s)[32], unsigned (&qf)[8], unsigned dqa, unsigned dlo) {
    wgmma_fence();
    if (NC == 4) {
        wgmma_qk_ss<0>(s, desc_lo(dqa), desc_lo(dlo));
        wgmma_qk_ss<1>(s, desc_lo(dqa + 128), desc_lo(dlo + 256));
    } else {
        wgmma_qk<0>(s, qf, desc_lo(dlo));
        wgmma_qk<1>(s, qf + 4, desc_lo(dlo + 256));
    }
    wgmma_commit();
}

// O (FP32, 64 x 72) += P V^T: columns 0-63 the output, 64-71 the row sums (V^T's ninth N group is all ones). The row
// sums are taken in FP32 here, never in the F16 S accumulator.
DINL void wgmma_pv72(float* d, unsigned* a, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},"
        "{%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
          "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
          "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
          "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
          "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "n"(1));
}
DINL void issue_pv(float (&acc)[36], unsigned (&pk)[16], unsigned dlo) {
    fence_fbank(acc);
    fence_ubank(pk);
    wgmma_fence();
#pragma unroll
    for (int js = 0; js < 4; js++) wgmma_pv72(acc, pk + 4 * js, desc_lo_s(dlo + js * 16));
    wgmma_commit();
}
DINL void rescale_acc72(float (&acc)[36], const float (&al)[2]) {   // the 32 PV entries only
#pragma unroll
    for (int j = 0; j < 8; j++) {
        acc[4 * j] *= al[0]; acc[4 * j + 1] *= al[0];
        acc[4 * j + 2] *= al[1]; acc[4 * j + 3] *= al[1];
    }
}
// The row-sum columns acc[32..35] hold ONE block's sums (restarted after each fold) and are folded into l in FP32
// registers: accumulating them in the wgmma would drop the low bits of small addends against a grown sum.
DINL void fold_l72(float (&acc)[36], float (&l)[2], const float (&al)[2], int resc) {
    if (resc) {
        rescale_acc72(acc, al);
        l[0] = (l[0] + acc[32]) * al[0];
        l[1] = (l[1] + acc[34]) * al[1];
    } else {
        l[0] += acc[32];
        l[1] += acc[34];
    }
    // restart the l columns IN PLACE (x * an opaque +0): a plain "= 0.f" (or x -= x) makes ptxas serialize every
    // wgmma (C7511, insufficient register resources); l columns are finite and >= 0, so x * +0 = +0 exactly
    float z0;
    asm("mov.b32 %0, 0;" : "=f"(z0));
    acc[32] *= z0; acc[33] *= z0; acc[34] *= z0; acc[35] *= z0;
}

// One key block kt >= 1 of a consumer warpgroup: QK(kt) and PV(kt - 1) (P from pk) in flight together, then the
// softmax of block kt into pk. Consumer warpgroups take turns issuing (named barriers 1 + cw), and the next stage's
// full barrier is tested early so its latency hides under the QK wait.
template <int NST, int WIN, int NC, unsigned PM>
DINL void block7(int kt, unsigned (&pk)[16], float (&acc)[36], float (&l)[2], float (&m)[2], float (&al)[2],
                 __half2 (&nmc)[2], unsigned (&qf)[8], unsigned mb, int cw, unsigned dqk, unsigned dpv, int kb0,
                 int dgt, int lim, int t, int win, float qk2f, __half2 qk2h2, unsigned& rdy, unsigned dqa,
                   int nb) {
    unsigned s[32];
    const unsigned sl = (unsigned)kt & (NST - 1);
    const unsigned slp = (unsigned)(kt - 1) & (NST - 1);
    if (!rdy) mbar_wait(mb + sl * 8, ((unsigned)kt / NST) & 1);
    named_bar_sync(nb + cw, 256);
    issue_qk<NC>(s, qf, dqa, dqk + LCP_SL(sl));
    issue_pv(acc, pk, dpv + LCP_SL(slp));
    named_bar_arrive(nb + (cw + 1) % NC, 256);
    rdy = mbar_test(mb + ((unsigned)(kt + 1) & (NST - 1)) * 8, ((unsigned)(kt + 1) / NST) & 1);
    wgmma_wait<1>();
    fence_ubank(s);
    const int j0 = (kb0 + kt) << 7;
    const int resc = softmax7<WIN, PM, (NC == 4 ? 8 : 0)>(s, m, al, nmc, qk2f, qk2h2, (j0 + 127 > dgt), j0, lim, t,
                                   WIN ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1));
    wgmma_wait<0>();
    fence_fbank(acc);
    fence_ubank(pk);
    mbar_arrive(mb + NST * 8 + slp * 8);
    fold_l72(acc, l, al, resc);
    softmax_cvt(s, pk);
    fence_ubank(pk);
}

// FP8 flash attention for 16 q heads / 2 kv heads / head dim 64. Grid (q blocks of 8 NC tokens, B x 2 kv heads,
// SPLIT key ranges); block = 1 producer warpgroup (one thread streams 16 KB K | V^T blocks into an NST-slot ring with
// bulk copies) + NC consumer warpgroups (8 tokens x 8 q heads each = 64 rows). SPLIT: FP32 partial outputs + (m, l)
// for combine_ng; else the epilogue applies o_norm * sigmoid(gate) and writes BF16. q blocks run longest-first.
// PS: persistent grid. Each CTA walks the items (q block, b x kv head, split) it, it + gridDim.x, ... (ordered as the
// non-persistent grid's blockIdx, x fastest) with ONE producer stream over all its items' key blocks: the ring slots /
// phases run on a per-CTA global block counter, so the producer prefetches the next item's first blocks while the
// consumers finish the current one, and the CTA setup (barriers, ones, setmaxnreg) is paid once. The consumer turn
// barriers alternate between two id sets per item (1.. / 12..) so a warpgroup that runs ahead into the next item can
// never meet the current item's barrier. Per item the math is exactly the non-persistent kernel's.
template <int NST, int SPLIT, int WIN, int NC, int PS>
__global__ void __launch_bounds__(128 * (NC + 1), 1) fmha7(
    const unsigned char* __restrict__ q, const unsigned char* __restrict__ kvt,
    __nv_bfloat16* __restrict__ out, float* __restrict__ po, float2* __restrict__ pml,
    const int* __restrict__ lens,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    float smqk_log2e, int B, int L, int capblks, int win,
    const __nv_bfloat16* __restrict__ gate, int gstride, float ng_eps, int nx, int ny, int nz)
{
    constexpr int QB = 8 * NC;
    // column groups (of 16) whose exp2 runs on the FMA-pipe polynomial instead of MUFU, per instance (NC, SPLIT, WIN);
    // tuned by separate-process sweeps (the best split depends on each instance's ptxas schedule)
    constexpr unsigned PMT[8] = {0x0000u, 0x0000u, 0x0841u, 0x1313u, 0x2CB1u, 0xFC00u, 0xFC40u, 0x0000u};
    constexpr unsigned PM = PMT[(NC - 3) * 4 + (SPLIT ? 2 : 0) + WIN];
    const int tid = threadIdx.x;
    const int nitems = PS ? nx * ny * nz : 1;
    const int it0 = PS ? (int)blockIdx.x : 0;
    const int itstep = PS ? (int)gridDim.x : 1;

    extern __shared__ __align__(1024) char smem[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned mb = sbase + NST * SBS;
    if (tid < NST) {
        mbar_init(mb + tid * 8, 1);
        mbar_init(mb + NST * 8 + tid * 8, 128 * NC);
    }
    if (tid >= 64 && tid < 128)
        reinterpret_cast<unsigned*>(smem + NST * SBS + 256)[tid - 64] = 0x38383838u;   // e4m3 1.0
    for (int i = tid; i < NST * 256; i += blockDim.x)   // each slot's 1 KB group of ones (PV's ninth N group)
        reinterpret_cast<unsigned*>(smem + (i >> 8) * SBS + 16384)[i & 255] = 0x38383838u;
    if (SPLIT == 2 && tid == NST) {   // the split pair's exchange barrier (the partner's 128 NC consumers arrive)
        mbar_init(mb + 2 * NST * 8, 128 * NC);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (SPLIT == 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    const int wg = tid >> 7;
    if (wg == 0) {   // producer
        reg_dealloc_24();
        if (tid == 0) {
            unsigned gp = 0;
            for (int it = it0; it < nitems; it += itstep) {
                const int bx = PS ? it % nx : (int)blockIdx.x;
                const int by = PS ? (it / nx) % ny : (int)blockIdx.y;
                const int bz = PS ? it / (nx * ny) : (int)blockIdx.z;
                const int gx = PS ? nx : (int)gridDim.x, gz = PS ? nz : (int)gridDim.z;
                const int b = by >> 1, kvh = by & 1;
                const int qs = (gx - 1 - bx) * QB;
                const int len = lens[b];
                const int ctx = len - L;
                const int NTF = min(capblks, (min(ctx + qs + QB, len) + 127) >> 7);
                const int KLO = WIN ? (max(0, ctx + qs - (win - 1)) >> 7) : 0;
                int kb0 = KLO, kb1 = NTF;
                if (SPLIT) {
                    kb0 = KLO + (int)(((long long)(NTF - KLO) * bz) / gz);
                    kb1 = KLO + (int)(((long long)(NTF - KLO) * (bz + 1)) / gz);
                }
                const int NT = kb1 - kb0;
                const char* src = reinterpret_cast<const char*>(kvt) + ((size_t)(b * 2 + kvh) * capblks + kb0) * SB;
                for (int kt = 0; kt < NT; kt++, gp++) {
                    const int ps = gp % NST, pr = gp / NST;
                    if (pr > 0) mbar_wait_sleep(mb + NST * 8 + ps * 8, (pr - 1) & 1);
                    mbar_expect_tx(mb + ps * 8, SB);
                    bulk_g2s(smem + LCP_SS(ps), src + (size_t)kt * SB, SB, mb + ps * 8);
                }
            }
        }
        return;
    }
    // NC 4: consumers at 112 registers (launch 96: 128 * 24 + 512 * 112 <= 640 * 96 + 128 * 72); NC 3: 160
    if (NC == 4) asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
    else reg_alloc_160();
    const int cw = __shfl_sync(0xFFFFFFFFu, wg - 1, 0);   // warp-uniform (kept in a uniform register)
    const int wiw = __shfl_sync(0xFFFFFFFFu, (tid >> 5) & 3, 0);
    const int lane = tid & 31;
    const int t = lane & 3;
    const int h = lane >> 2;

    const float qk2f = k_scale[0] * smqk_log2e;
    const __half2 qk2h2 = __float2half2_rn(qk2f);
    const float vs = v_scale[0];
    const unsigned dqk = ((sbase >> 4) & 0x3FFF) | (128u << 16);
    const unsigned dpv = (((sbase + 8192) >> 4) & 0x3FFF) | (8u << 16);   // LBO 128 B
    const unsigned qsm = sbase + NST * SBS + 512 + cw * 4096;
    const unsigned dqa = ((qsm >> 4) & 0x3FFF) | (64u << 16);

    unsigned g0 = 0;   // this CTA's key blocks consumed before the current item (ring slot / phase base)
    int nb = 1;        // turn-barrier id base: 1 / 12 alternating per item
    for (int it = it0; it < nitems; it += itstep) {
    const int bx = PS ? it % nx : (int)blockIdx.x;
    const int by = PS ? (it / nx) % ny : (int)blockIdx.y;
    const int bz = PS ? it / (nx * ny) : (int)blockIdx.z;
    const int gx = PS ? nx : (int)gridDim.x, gz = PS ? nz : (int)gridDim.z;
    const int b = by >> 1, kvh = by & 1;
    const int qs = (gx - 1 - bx) * QB;
    const int len = lens[b];
    const int ctx = len - L;
    const int NTF = min(capblks, (min(ctx + qs + QB, len) + 127) >> 7);
    const int KLO = WIN ? (max(0, ctx + qs - (win - 1)) >> 7) : 0;
    int kb0 = KLO, kb1 = NTF;
    if (SPLIT) {
        kb0 = KLO + (int)(((long long)(NTF - KLO) * bz) / gz);
        kb1 = KLO + (int)(((long long)(NTF - KLO) * (bz + 1)) / gz);
    }
    const int NT = kb1 - kb0;

    unsigned qf[8];
    const int tok0 = qs + 8 * cw + 2 * wiw;
#pragma unroll
    for (int sl2 = 0; sl2 < 2; sl2++)
#pragma unroll
        for (int rr = 0; rr < 2; rr++) {
            const int tok = tok0 + rr;
            const unsigned char* qp = q + ((size_t)(b * L + tok) * 16 + kvh * 8 + h) * 64
                                    + sl2 * 32 + 4 * t;
            qf[4 * sl2 + rr]     = (tok < L) ? *reinterpret_cast<const unsigned*>(qp) : 0u;
            qf[4 * sl2 + rr + 2] = (tok < L) ? *reinterpret_cast<const unsigned*>(qp + 16) : 0u;
        }

    float m[2] = {M_INIT, M_INIT}, l[2] = {0.f, 0.f}, al[2];
    __half2 nmc[2] = {__float2half2_rn(7.0f - M_INIT), __float2half2_rn(7.0f - M_INIT)};
    float acc[36];
#pragma unroll
    for (int i = 0; i < 36; i++) acc[i] = 0.f;
    unsigned pk[16];
    if (NC == 4) {   // Q into shared memory for the SS QK wgmma (this warpgroup's previous QKs have retired)
#pragma unroll
        for (int sl2 = 0; sl2 < 2; sl2++)
#pragma unroll
            for (int rr = 0; rr < 2; rr++)
#pragma unroll
                for (int hk = 0; hk < 2; hk++) {
                    const unsigned a = qsm + (2 * sl2 + hk) * 1024 + (wiw * 2 + rr) * 128 + h * 16 + 4 * t;
                    asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(qf[4 * sl2 + rr + 2 * hk]) : "memory");
                }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        named_bar_sync(8 + cw, 128);
    }
    const int lim = __shfl_sync(0xFFFFFFFFu, ctx + qs + 8 * cw + 2 * wiw, 0);   // warp-uniform (lens[b] is a load)
    const int dgt = __shfl_sync(0xFFFFFFFFu, ctx + qs + 8 * cw, 0);
    unsigned rdy = 0;

    if (NT > 0) {
        {
            unsigned s[32];
            const unsigned sl0 = g0 & (NST - 1);
            mbar_wait(mb + sl0 * 8, (g0 / NST) & 1);
            issue_qk<NC>(s, qf, dqa, dqk + LCP_SL(sl0));
            wgmma_wait<0>();
            fence_ubank(s);
            const int j0 = kb0 << 7;
            softmax7<WIN, PM, (NC == 4 ? 8 : 0)>(s, m, al, nmc, qk2f, qk2h2, (j0 + 127 > dgt), j0, lim, t,
                          WIN ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1));
            softmax_cvt(s, pk);
        }
        if (NT > 1 && cw == NC - 1) named_bar_arrive(nb, 256);
        for (int kt = 1; kt < NT; kt++)
            block7<NST, WIN, NC, PM>((int)g0 + kt, pk, acc, l, m, al, nmc, qf, mb, cw, dqk, dpv, kb0 - (int)g0, dgt, lim,
                                 t, win, qk2f, qk2h2, rdy, dqa, nb);
        if (NT > 1 && cw == 0) named_bar_sync(nb, 256);
        const unsigned sll = (g0 + NT - 1) & (NST - 1);
        issue_pv(acc, pk, dpv + LCP_SL(sll));
        wgmma_wait<0>();
        fence_fbank(acc);
        if (PS) mbar_arrive(mb + NST * 8 + sll * 8);   // the last slot back to the producer (next item)
        l[0] += acc[32];
        l[1] += acc[34];
    }

    const float inv0 = vs / fmaxf(l[0], 1e-37f);
    const float inv1 = vs / fmaxf(l[1], 1e-37f);
    if (SPLIT == 2) {
        // the 2-CTA cluster's key splits merged in shared memory (combine_ng's arithmetic, in its order): CTA rank r
        // keeps row rr = r of each thread's 2 rows and sends the other row's FP32 partial (acc * inv, m, l) to the
        // partner, which holds the same rows in the same thread / register layout.
        constexpr int NCT = 128 * NC;
        const int ct = tid - 128;
        unsigned me;
        asm("mov.u32 %0, %%cluster_ctarank;" : "=r"(me));
        const bool r1 = me != 0u;   // keep row 1, send row 0 (rank 1); keep row 0, send row 1 (rank 0)
        const int rk = r1 ? 1 : 0;
        const float invs = r1 ? inv0 : inv1, invk = r1 ? inv1 : inv0;
        const float ms = r1 ? m[0] : m[1], ls = r1 ? l[0] : l[1];
        const float mk = r1 ? m[1] : m[0], lk = r1 ? l[1] : l[0];
        const unsigned xl = sbase + NST * SBS + 512 + (NC == 4 ? 4 * 4096 : 0) + ct * 4;
        unsigned xr, br;
        asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(xr) : "r"(xl), "r"(me ^ 1u));
        asm("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(br) : "r"(mb + 2 * NST * 8), "r"(me ^ 1u));
        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");   // the partner's exchange barrier is initialized
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float s0 = (r1 ? acc[4 * j] : acc[4 * j + 2]) * invs;
            const float s1 = (r1 ? acc[4 * j + 1] : acc[4 * j + 3]) * invs;
            asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(xr + (2 * j) * NCT * 4), "f"(s0) : "memory");
            asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(xr + (2 * j + 1) * NCT * 4), "f"(s1) : "memory");
        }
        asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(xr + 16 * NCT * 4), "f"(ms) : "memory");
        asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(xr + 17 * NCT * 4), "f"(ls) : "memory");
        asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(br) : "memory");
        {
            const unsigned xb = mb + 2 * NST * 8;
            asm volatile(
                "{\n.reg .pred p;\nXW_%=:\n"
                "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
                "@!p bra XW_%=;\n}\n" :: "r"(xb), "r"(0) : "memory");
        }
        const int tok = tok0 + rk;
        if (tok < L) {
            float vp[16], mp, lp;
#pragma unroll
            for (int k = 0; k < 16; k++)
                asm volatile("ld.shared.f32 %0, [%1];" : "=f"(vp[k]) : "r"(xl + k * NCT * 4) : "memory");
            asm volatile("ld.shared.f32 %0, [%1];" : "=f"(mp) : "r"(xl + 16 * NCT * 4) : "memory");
            asm volatile("ld.shared.f32 %0, [%1];" : "=f"(lp) : "r"(xl + 17 * NCT * 4) : "memory");
            float vo[16];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                vo[2 * j] = (r1 ? acc[4 * j + 2] : acc[4 * j]) * invk;
                vo[2 * j + 1] = (r1 ? acc[4 * j + 3] : acc[4 * j + 1]) * invk;
            }
            // split 0 / split 1 = cluster rank 0 / 1
            const float m0 = r1 ? mp : mk, l0 = r1 ? lp : lk;
            const float m1 = r1 ? mk : mp, l1 = r1 ? lk : lp;
            float M = M_INIT;
            M = fmaxf(M, m0);
            M = fmaxf(M, m1);
            const float w0 = l0 * exp2f(m0 - M);
            const float w1 = l1 * exp2f(m1 - M);
            float wsum = 0.f;
            wsum += w0;
            wsum += w1;
            const float invw = 1.0f / fmaxf(wsum, 1e-37f);
            float xv[16];
#pragma unroll
            for (int k = 0; k < 16; k++) {
                const float v0 = r1 ? vp[k] : vo[k], v1 = r1 ? vo[k] : vp[k];
                float a = 0.f;
                a += w0 * v0;
                a += w1 * v1;
                xv[k] = a;
            }
            float r8[8];
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float2 x2 = __bfloat1622float2(__floats2bfloat162_rn(xv[2 * j] * invw, xv[2 * j + 1] * invw));
                xv[2 * j] = x2.x;
                xv[2 * j + 1] = x2.y;
                r8[j] = fmaf(x2.y, x2.y, fmaf(x2.x, x2.x, 0.f));
            }
            // combine_ng's sum of squares: per 8-dim chunk sequentially over the dims (lanes t = 0..3 hold 2 each),
            // then the xor-1/2/4 tree over the 8 chunk sums
#pragma unroll
            for (int k = 1; k < 4; k++)
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float pv = __shfl_up_sync(0xFFFFFFFFu, r8[j], 1, 4);
                    if (t == k) r8[j] = fmaf(xv[2 * j + 1], xv[2 * j + 1], fmaf(xv[2 * j], xv[2 * j], pv));
                }
            float ss = ((r8[0] + r8[1]) + (r8[2] + r8[3])) + ((r8[4] + r8[5]) + (r8[6] + r8[7]));
            ss = __shfl_sync(0xFFFFFFFFu, ss, lane | 3);
            const float rstd = rsqrtf(fmaf(ss, 1.0f / 64.0f, ng_eps));
            const __nv_bfloat16* gp = gate + (size_t)(b * L + tok) * gstride + (kvh * 8 + h) * 64 + 2 * t;
            __nv_bfloat16* op = out + ((size_t)(b * L + tok) * 16 + kvh * 8 + h) * 64 + 2 * t;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + 8 * j));
                __nv_bfloat162 o2 = __floats2bfloat162_rn(xv[2 * j] * rstd * (1.0f / (1.0f + __expf(-g2.x))),
                                                          xv[2 * j + 1] * rstd * (1.0f / (1.0f + __expf(-g2.y))));
                *reinterpret_cast<unsigned*>(op + 8 * j) = *reinterpret_cast<unsigned*>(&o2);
            }
        }
    }
#pragma unroll
    for (int rr = 0; rr < 2; rr++) {
        if (SPLIT == 2) break;
        const int tok = tok0 + rr;
        if (tok >= L) continue;
        const float inv = rr ? inv1 : inv0;
        if (!SPLIT && gate != nullptr) {
            // fused o_norm_gate: y = bf16(x * rsqrt(mean(x^2) + eps) * sigmoid(g)) over the head's 64 dims, x = the
            // bf16 attention output; the row is spread over the 4 lanes with this h
            const size_t r = (size_t)(b * L + tok) * 16 + kvh * 8 + h;
            float xv[16];
            float ss = 0.f;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float2 x2 = __bfloat1622float2(__floats2bfloat162_rn(acc[4 * j + 2 * rr] * inv,
                                                                           acc[4 * j + 2 * rr + 1] * inv));
                xv[2 * j] = x2.x;
                xv[2 * j + 1] = x2.y;
                ss = fmaf(x2.x, x2.x, ss);
                ss = fmaf(x2.y, x2.y, ss);
            }
            ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
            ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
            const float rstd = rsqrtf(fmaf(ss, 1.0f / 64.0f, ng_eps));
            const __nv_bfloat16* gp = gate + (size_t)(b * L + tok) * gstride + (kvh * 8 + h) * 64 + 2 * t;
            __nv_bfloat16* op = out + r * 64 + 2 * t;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + 8 * j));
                const float y0 = xv[2 * j] * rstd * (1.0f / (1.0f + __expf(-g2.x)));
                const float y1 = xv[2 * j + 1] * rstd * (1.0f / (1.0f + __expf(-g2.y)));
                __nv_bfloat162 o2 = __floats2bfloat162_rn(y0, y1);
                *reinterpret_cast<unsigned*>(op + 8 * j) = *reinterpret_cast<unsigned*>(&o2);
            }
        } else if (!SPLIT) {
            __nv_bfloat16* op = out + ((size_t)(b * L + tok) * 16 + kvh * 8 + h) * 64 + 2 * t;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[4 * j + 2 * rr] * inv,
                                                          acc[4 * j + 2 * rr + 1] * inv);
                *reinterpret_cast<unsigned*>(op + 8 * j) = *reinterpret_cast<unsigned*>(&o2);
            }
        } else {
            const size_t row = ((size_t)bz * B * L + (size_t)b * L + tok) * 16 + kvh * 8 + h;
            float* op = po + row * 64 + 2 * t;
#pragma unroll
            for (int j = 0; j < 8; j++)
                *reinterpret_cast<float2*>(op + 8 * j) = make_float2(acc[4 * j + 2 * rr] * inv, acc[4 * j + 2 * rr + 1] * inv);
            if (t == 0) pml[row] = make_float2(m[rr], l[rr]);
        }
    }
    g0 += (unsigned)max(NT, 0);
    nb = 13 - nb;
    }
}

// split-KV merge (FP32 partials) with the fused o_norm_gate: 8 threads per (token, head) row, 8 dims each
__global__ void __launch_bounds__(256) combine_ng(
    const float* __restrict__ po, const float2* __restrict__ pml,
    __nv_bfloat16* __restrict__ out, int rows, int S,
    const __nv_bfloat16* __restrict__ gate, int gstride, float ng_eps)
{
    const int gid = blockIdx.x * 256 + threadIdx.x;
    const int row = gid >> 3, c = gid & 7;
    const bool live = row < rows;
    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float wsum = 0.f;
    if (live) {
        float M = M_INIT;
        for (int s = 0; s < S; s++) M = fmaxf(M, pml[(size_t)s * rows + row].x);
        for (int s = 0; s < S; s++) {
            const float2 ml = pml[(size_t)s * rows + row];
            const float w = ml.y * exp2f(ml.x - M);
            wsum += w;
            const float4 v0 = *reinterpret_cast<const float4*>(po + ((size_t)s * rows + row) * 64 + c * 8);
            const float4 v1 = *reinterpret_cast<const float4*>(po + ((size_t)s * rows + row) * 64 + c * 8 + 4);
            const float vf[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
            for (int i = 0; i < 8; i++) a[i] += w * vf[i];
        }
    }
    const float inv = 1.0f / fmaxf(wsum, 1e-37f);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float2 x2 = __bfloat1622float2(__floats2bfloat162_rn(a[i] * inv, a[i + 1] * inv));
        a[i] = x2.x;
        a[i + 1] = x2.y;
        ss = fmaf(x2.x, x2.x, ss);
        ss = fmaf(x2.y, x2.y, ss);
    }
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4);
    if (!live) return;
    const float rstd = rsqrtf(fmaf(ss, 1.0f / 64.0f, ng_eps));
    const int tok = row >> 4, head = row & 15;
    const uint4 gv = *reinterpret_cast<const uint4*>(gate + (size_t)tok * gstride + head * 64 + c * 8);
    const unsigned gg[4] = {gv.x, gv.y, gv.z, gv.w};
    unsigned o[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gg[i]));
        __nv_bfloat162 b2 = __floats2bfloat162_rn(a[2 * i] * rstd * (1.0f / (1.0f + __expf(-g2.x))),
                                                  a[2 * i + 1] * rstd * (1.0f / (1.0f + __expf(-g2.y))));
        o[i] = *reinterpret_cast<unsigned*>(&b2);
    }
    *reinterpret_cast<uint4*>(out + (size_t)row * 64 + c * 8) = make_uint4(o[0], o[1], o[2], o[3]);
}

// Gather the paged FP8 K / V rows of (request b, kv head) into contiguous 16 KB blocks of 128 keys: K as is (4 chunks
// of 2 KB), V transposed (V^T, keys permuted by pi_lane, 8 N groups of 1 KB). Sliding layers start at the window of the
// first query (lens_out = keys gathered). Rows past the length are zero. Blocks of cached keys only (old_blk) do not
// depend on qk_prep and wait for it (PDL) only at the end; blocks with new keys wait before loading.
__global__ void __launch_bounds__(256) gather_kp(
    const unsigned char* __restrict__ kc, const unsigned char* __restrict__ vc,
    unsigned char* __restrict__ kvt,
    const int* __restrict__ pt, const int* __restrict__ lens,
    int* __restrict__ lens_out, int pt_stride, int pagelog, int capblks, int L, int win)
{
    __shared__ __align__(16) unsigned char sv[128 * 68];
    const int b = blockIdx.y >> 1, kvh = blockIdx.y & 1;
    const int blk = blockIdx.x;
    const int len = lens[b];
    const int kst = win ? max(len - L - (win - 1), 0) : 0;   // sliding: the first query's window start
    const bool old_blk = kst + (blk << 7) + 127 < len - L;
    const int tid = threadIdx.x;
    if (lens_out && blk == 0 && kvh == 0 && tid == 0) lens_out[b] = len - kst;
    if (kst + (blk << 7) >= len) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        return;
    }
    unsigned char* tile = kvt + ((size_t)(b * 2 + kvh) * capblks + blk) * SB;

    long rowb[2]; bool val[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = i * 256 + tid;
        const int key = c >> 2;
        const int pos = kst + (blk << 7) + key;
        val[i] = pos < len;
        if (val[i]) {
            const int page = pt[b * pt_stride + (pos >> pagelog)];
            rowb[i] = ((long)page << pagelog) + (pos & ((1 << pagelog) - 1));
        } else rowb[i] = 0;
    }
    if (!old_blk) asm volatile("griddepcontrol.wait;" ::: "memory");   // the new tokens' cache rows come from qk_prep
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = i * 256 + tid;
        const int key = c >> 2, kc4 = c & 3;
        const long off = rowb[i] * 128 + kvh * 64 + kc4 * 16;
        uint4 kw = val[i] ? *reinterpret_cast<const uint4*>(kc + off) : make_uint4(0, 0, 0, 0);
        uint4 vw = val[i] ? *reinterpret_cast<const uint4*>(vc + off) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(tile + kc4 * 2048 + key * 16) = kw;
        unsigned* sp = reinterpret_cast<unsigned*>(sv + key * 68 + kc4 * 16);
        sp[0] = vw.x; sp[1] = vw.y; sp[2] = vw.z; sp[3] = vw.w;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = i * 256 + tid;
        const int kcv = c >> 6, d = c & 63;
        unsigned w[4];
#pragma unroll
        for (int ww = 0; ww < 4; ww++) {
            unsigned r = 0;
#pragma unroll
            for (int bb = 0; bb < 4; bb++) {
                const int lam = kcv * 16 + ww * 4 + bb;
                const int kk = (lam & ~31) | pi_lane(lam & 31);
                r |= (unsigned)sv[kk * 68 + d] << (8 * bb);
            }
            w[ww] = r;
        }
        uint4* dp = reinterpret_cast<uint4*>(tile + 8192 + (d >> 3) * 1024 + kcv * 128 + (d & 7) * 16);
        *dp = make_uint4(w[0], w[1], w[2], w[3]);
    }
    if (old_blk) asm volatile("griddepcontrol.wait;" ::: "memory");   // our completion must imply qk_prep's
}

static int fmha_nsm() {
    static int n = 0;
    if (!n) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        if (n <= 0) n = 132;
    }
    return n;
}

template <int NST, int SPLIT, int WIN, int NC, int PS>
static void launch_fmha7(dim3 grid, cudaStream_t stream, const unsigned char* qp, const unsigned char* kp,
                         __nv_bfloat16* op, float* pop, float2* pmp, const int* lens, const float* ks, const float* vs,
                         float smqk, int B, int L, int capblks, int win, const __nv_bfloat16* gate, int gstride,
                         float ng_eps) {
    auto fn = fmha7<NST, SPLIT, WIN, NC, PS>;
    const int smem = NST * SBS + 512 + (NC == 4 ? 4 * 4096 : 0) + (SPLIT == 2 ? 18 * 128 * NC * 4 : 0);
    static bool set = false;
    if (!set) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        set = true;
    }
    if (SPLIT == 2) {   // the key-split pair as a 2-CTA cluster along z
        cudaLaunchConfig_t c = {};
        c.gridDim = grid;
        c.blockDim = dim3(128 * (NC + 1));
        c.dynamicSmemBytes = smem;
        c.stream = stream;
        cudaLaunchAttribute a[1];
        a[0].id = cudaLaunchAttributeClusterDimension;
        a[0].val.clusterDim.x = 1;
        a[0].val.clusterDim.y = 1;
        a[0].val.clusterDim.z = 2;
        c.attrs = a;
        c.numAttrs = 1;
        C10_CUDA_CHECK(cudaLaunchKernelEx(&c, fn, qp, kp, op, pop, pmp, lens, ks, vs, smqk, B, L, capblks, win, gate,
                                          gstride, ng_eps, (int)grid.x, (int)grid.y, (int)grid.z));
        return;
    }
    const int nx = (int)grid.x, ny = (int)grid.y, nz = (int)grid.z;
    dim3 g = grid;
    if (PS) {   // persistent: the fewest CTAs that keep the per-CTA item count at ceil(items / SMs)
        const int items = nx * ny * nz, nsm = fmha_nsm();
        const int per = (items + nsm - 1) / nsm;
        g = dim3((unsigned)((items + per - 1) / per));
    }
    fn<<<g, 128 * (NC + 1), smem, stream>>>(
        qp, kp, op, pop, pmp, lens, ks, vs, smqk, B, L, capblks, win, gate, gstride, ng_eps, nx, ny, nz);
}

template <int NC>
static void run_fmha7(dim3 grid, cudaStream_t st, const unsigned char* qp, const unsigned char* kp,
                      __nv_bfloat16* op, float* pop, float2* pmp, const int* lp, const float* ks,
                      const float* vsp, float smqk, int B, int L, int capblks, int S, int win,
                      const __nv_bfloat16* gate, int gstride, float ng_eps) {
    // sliding layers: a persistent grid once the items exceed one wave (every item has the same ~window of keys)
    const bool ps = win > 0 && (long long)grid.x * grid.y * grid.z > fmha_nsm();
    if (S <= 1) {
        if (win > 0) {
            if (ps) launch_fmha7<8, 0, 1, NC, 1>(grid, st, qp, kp, op, nullptr, nullptr, lp, ks, vsp, smqk, B, L, capblks, win, gate, gstride, ng_eps);
            else launch_fmha7<8, 0, 1, NC, 0>(grid, st, qp, kp, op, nullptr, nullptr, lp, ks, vsp, smqk, B, L, capblks, win, gate, gstride, ng_eps);
        }
        else launch_fmha7<8, 0, 0, NC, 0>(grid, st, qp, kp, op, nullptr, nullptr, lp, ks, vsp, smqk, B, L, capblks, 0, gate, gstride, ng_eps);
    } else if (S == 2 && !ps) {   // the split pair merged in a cluster (no partials, no combine_ng)
        if (win > 0) launch_fmha7<8, 2, 1, NC, 0>(grid, st, qp, kp, op, nullptr, nullptr, lp, ks, vsp, smqk, B, L, capblks, win, gate, gstride, ng_eps);
        else launch_fmha7<8, 2, 0, NC, 0>(grid, st, qp, kp, op, nullptr, nullptr, lp, ks, vsp, smqk, B, L, capblks, 0, gate, gstride, ng_eps);
    } else {
        if (win > 0) {
            if (ps) launch_fmha7<8, 1, 1, NC, 1>(grid, st, qp, kp, nullptr, pop, pmp, lp, ks, vsp, smqk, B, L, capblks, win, nullptr, 0, 0.f);
            else launch_fmha7<8, 1, 1, NC, 0>(grid, st, qp, kp, nullptr, pop, pmp, lp, ks, vsp, smqk, B, L, capblks, win, nullptr, 0, 0.f);
        }
        else launch_fmha7<8, 1, 0, NC, 0>(grid, st, qp, kp, nullptr, pop, pmp, lp, ks, vsp, smqk, B, L, capblks, 0, nullptr, 0, 0.f);
    }
}

}  // namespace fmha

// out [T, 16 * 64] BF16 = o_norm(attention(q, K, V)) * sigmoid(gate); S > 1: S key splits merged by combine_ng
void zh_fmha_ng(torch::Tensor q, torch::Tensor kvt, torch::Tensor out, torch::Tensor po, torch::Tensor pml,
                torch::Tensor lens, torch::Tensor k_scale, torch::Tensor v_scale, double smqk_log2e,
                int64_t B, int64_t L, int64_t capblks, int64_t S, int64_t win, int64_t nc,
                torch::Tensor gate, int64_t gstride, double ng_eps) {
  const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr());
  dim3 grid3((L + 23) / 24, B * 2, S), grid4((L + 31) / 32, B * 2, S);
  auto st = at::cuda::getCurrentCUDAStream();
  auto qp = reinterpret_cast<const unsigned char*>(q.data_ptr());
  auto kp = reinterpret_cast<const unsigned char*>(kvt.data_ptr());
  auto op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  auto pop = reinterpret_cast<float*>(po.data_ptr());
  auto pmp = reinterpret_cast<float2*>(pml.data_ptr());
  const int* lp = lens.data_ptr<int>();
  const float *ks = k_scale.data_ptr<float>(), *vsp = v_scale.data_ptr<float>();
  const bool cm = S == 2 && !(win > 0 && (long long)(nc == 4 ? grid4.x : grid3.x) * B * 2 * S > fmha::fmha_nsm());
  const __nv_bfloat16* g = (S <= 1 || cm) ? gp : nullptr;
  const int gs = (S <= 1 || cm) ? (int)gstride : 0;
  const float eps = (S <= 1 || cm) ? (float)ng_eps : 0.f;
  if (nc == 4)
    fmha::run_fmha7<4>(grid4, st, qp, kp, op, pop, pmp, lp, ks, vsp, (float)smqk_log2e, (int)B, (int)L, (int)capblks,
                       (int)S, (int)win, g, gs, eps);
  else
    fmha::run_fmha7<3>(grid3, st, qp, kp, op, pop, pmp, lp, ks, vsp, (float)smqk_log2e, (int)B, (int)L, (int)capblks,
                       (int)S, (int)win, g, gs, eps);
  if (S > 1 && !cm) {
    const int rows = (int)(B * L * 16);
    fmha::combine_ng<<<(rows * 8 + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float*>(po.data_ptr()), reinterpret_cast<const float2*>(pml.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), rows, (int)S, gp, (int)gstride, (float)ng_eps);
  }
}

void gatherp(torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor kvt, torch::Tensor page_table,
             torch::Tensor lens, torch::Tensor lens_out, int64_t pt_stride, int64_t pagelog,
             int64_t capblks, int64_t B, int64_t L, int64_t win) {
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3((unsigned)capblks, (unsigned)(B * 2));
  c.blockDim = dim3(256);
  c.stream = at::cuda::getCurrentCUDAStream().stream();
  cudaLaunchAttribute a[1];
  a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  a[0].val.programmaticStreamSerializationAllowed = 1;
  c.attrs = a;
  c.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&c, fmha::gather_kp,
      reinterpret_cast<const unsigned char*>(k_cache.data_ptr()),
      reinterpret_cast<const unsigned char*>(v_cache.data_ptr()),
      reinterpret_cast<unsigned char*>(kvt.data_ptr()),
      (const int*)page_table.data_ptr<int>(), (const int*)lens.data_ptr<int>(),
      lens_out.numel() ? lens_out.data_ptr<int>() : (int*)nullptr,
      (int)pt_stride, (int)pagelog, (int)capblks, (int)L, (int)win));
}
"""
ZH_CPP = r"""
void zh_fmha_ng(torch::Tensor q, torch::Tensor kvt, torch::Tensor out, torch::Tensor po, torch::Tensor pml,
                torch::Tensor lens, torch::Tensor k_scale, torch::Tensor v_scale, double smqk_log2e,
                int64_t B, int64_t L, int64_t capblks, int64_t S, int64_t win, int64_t nc,
                torch::Tensor gate, int64_t gstride, double ng_eps);
void gatherp(torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor kvt, torch::Tensor page_table,
             torch::Tensor lens, torch::Tensor lens_out, int64_t pt_stride, int64_t pagelog,
             int64_t capblks, int64_t B, int64_t L, int64_t win);
"""


def _cutlass_dir():
    import importlib.util
    spec = importlib.util.find_spec("flashinfer")
    for loc in (spec.submodule_search_locations or []) if spec else []:
        base = os.path.join(loc, "data", "cutlass")
        if os.path.isfile(os.path.join(base, "include", "cutlass", "gemm", "kernel",
                                       "sm90_gemm_tma_warpspecialized_pingpong.hpp")) and \
                os.path.isfile(os.path.join(base, "tools", "util", "include", "cutlass", "util", "packed_stride.hpp")):
            return base
    return None


def _build(which):
    if which == "glue":
        return load_inline(name="okc_pf_1350g", cpp_sources=GLUE_CPP, cuda_sources=GLUE_SRC,
                           functions=["qk_prep", "route_norm_comb", "route_norm_scat", "boundary", "bnd1", "bnd2",
                                      "lt_init", "lt_choose", "lt0_choose", "lt_run"],
                           extra_cuda_cflags=CFLAGS + ["-lineinfo"], extra_ldflags=["-lcublasLt"], verbose=False)
    if which == "pf":
        return load_inline(name="okc_pf_1350m", cpp_sources=PF_CPP,
                           cuda_sources=PF_SRC.replace("PF_WRAPPERS", _pf_wrappers()),
                           functions=["pf_scatter", "pf_gemm", "moe_count", "moe_post"],
                           extra_cuda_cflags=CFLAGS + ["-lineinfo"], verbose=False)
    if which == "zh":
        return load_inline(name="okc_pf_1390a", cpp_sources=[ZH_CPP], cuda_sources=[ZH_SRC],
                           functions=["zh_fmha_ng", "gatherp"], extra_cuda_cflags=["-O3", "--use_fast_math"] + CFLAGS[1:],
                           verbose=False)
    try:   # which == "cut": optional
        base = _cutlass_dir()
        if base is None:
            return None
        return load_inline(name="okc_pf_1350c", cpp_sources="bool cut_run(torch::Tensor x, torch::Tensor w, torch::Tensor out);",
                           cuda_sources=CUT_SRC, functions=["cut_run"],
                           extra_include_paths=[os.path.join(base, "include"), os.path.join(base, "tools", "util", "include")],
                           extra_cuda_cflags=CFLAGS + ["--expt-relaxed-constexpr", "-DNDEBUG"], verbose=False)
    except Exception:   # noqa: any build / import failure -> cuBLAS(Lt)
        return None


_EXT = {}


def _extensions():
    """The four extensions, built concurrently (one load_inline per thread)."""
    if not _EXT:
        names = ("glue", "pf", "cut", "zh")
        with ThreadPoolExecutor(len(names)) as ex:
            _EXT.update(zip(names, ex.map(_build, names)))
    return _EXT


# ---------------------------------------------------------------------------------------------------------------------
# Expert weights -> pf_gemm's weight units (lossless repack of the NVFP4 codes and E4M3 block scales)
# ---------------------------------------------------------------------------------------------------------------------
_PF_BITPOS = {
    (0, 0): ([6, 7, 8, 15], [22, 23, 24, 31]),
    (1, 0): ([28, 29, 30, 5], [12, 13, 14, 21]),
    (0, 1): ([25, 26, 27, 2], [9, 10, 11, 18]),
    (1, 1): ([3, 4, 0, 1], [19, 20, 16, 17]),
}


def _pf_codes_z(w, sf):
    """_pf_codes with the codes of every zero-scale block (E4M3 +-0) zeroed: the block dequantizes to zero either way, and
    _pf_encode_scales accepts zero scales on all-zero blocks only."""
    codes = _pf_codes(w)
    zero = (sf.contiguous().view(torch.uint8) & 0x7F) == 0
    if bool(zero.any()):
        codes = codes.view(*zero.shape, 16).masked_fill(zero.unsqueeze(-1), 0).view(codes.shape)
    return codes


def _pf_codes(packed):
    """uint8 [R, K/2] -> uint8 codes [R, K], element 2i in the low nibble."""
    return torch.stack((packed & 0x0F, packed >> 4), dim=-1).flatten(-2)


def _pf_pack_words(codes):
    """codes uint8 [R, K] -> int32 [R/16, K/64, 32 lanes, 4 kb] in mma-fragment order (bit layout: _PF_BITPOS)."""
    R, K = codes.shape
    c = codes.view(R // 16, 2, 8, K // 64, 4, 4, 2, 2).to(torch.int64)  # [mt, h, g, G, t, j, cp, cl]
    c = c.permute(0, 3, 2, 4, 5, 1, 6, 7)                                  # [mt, G, g, t, j, h, cp, cl]
    words = torch.zeros(c.shape[:-3], dtype=torch.int64, device=codes.device)
    for (h, cp), (lo, hi) in _PF_BITPOS.items():
        for cl, p in ((0, lo), (1, hi)):
            code = c[..., h, cp, cl]
            for b in range(4):
                words |= ((code >> b) & 1) << p[b]
    w = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
    return w.reshape(R // 16, K // 64, 32, 4).contiguous()


def _pf_encode_scales(sf, codes):
    """E4M3 block scales [R, K/16] -> exact unsigned e5m3 bytes (exponent + 9, 3-bit mantissa); raises if any scale
    does not fit (never for scales an NVFP4 quantizer produces: E4M3 values >= 0, zero only on all-zero blocks)."""
    f = sf.float()
    if not torch.isfinite(f).all() or (f < 0).any():
        raise ValueError("unsupported block scales")
    nz = f > 0
    e = torch.floor(torch.log2(torch.where(nz, f, torch.ones_like(f))))
    mant = torch.where(nz, f / torch.exp2(e) - 1.0, torch.zeros_like(f))
    m8 = torch.round(mant * 8)
    E = e + 9
    if ((m8 - mant * 8).abs() > 0).any() or (E < 0).any() or (E > 31).any() or (m8 > 7).any():
        raise ValueError("block scale not representable")
    if (~nz).any():
        blk = codes.view(codes.shape[0], -1, 16)
        if ((blk & 7) != 0).any(-1)[~nz].any():
            raise ValueError("zero scale on a nonzero block")
    byte = torch.where(nz, E * 8 + m8, torch.zeros_like(f)).to(torch.uint8)
    dec = torch.exp2(E + 110 - 119) * (1 + m8 / 8)
    if not torch.equal(torch.where(nz, dec, torch.zeros_like(f)), f):
        raise ValueError("scale encoding not exact")
    return byte


def _pf_pack_scales(byte):
    """bytes [R, K/16] -> uint8 [R/16, K/64, 32 lanes, 2 (row g, row g+8)]: lane (g, t) owns K-block G*4 + t."""
    R, KB = byte.shape
    b = byte.view(R // 16, 2, 8, KB // 4, 4).permute(0, 3, 2, 4, 1)
    return b.reshape(R // 16, KB // 4, 32, 2).contiguous()


def _pf_perm_g1(I, dev):
    """GEMM1 row order: tile T (256 rows) = m-tiles mi = v*8 + b*4 + w (v: warpgroup, b: 0 gate / 1 up, w: warp), each
    16 rows rho of intermediate columns T*128 + v*64 + q, q = 16(g>>1) + 4w + 2(g&1) + (rho >= 8), g = rho & 7: in
    GEMM2's activation row (position 16j + 8cp + 2t + cl holds column 16t + 4j + 2cp + cl) warp w's 16 columns fill
    chunks 2w, 2w + 1 (one 32-byte sector after the swizzle), lane g writes 4 bytes of chunk 2w + (g&1) at 2(g>>1)."""
    T = torch.arange(I // 128, device=dev).view(-1, 1, 1, 1, 1)
    v = torch.arange(2, device=dev).view(1, -1, 1, 1, 1)
    b = torch.arange(2, device=dev).view(1, 1, -1, 1, 1)
    w = torch.arange(4, device=dev).view(1, 1, 1, -1, 1)
    rho = torch.arange(16, device=dev).view(1, 1, 1, 1, -1)
    g = rho & 7
    q = 16 * (g >> 1) + 4 * w + 2 * (g & 1) + (rho >= 8).long()
    return (T * 128 + v * 64 + q + b * I).reshape(-1)


def _pf_perm_g2(H, dev):
    """GEMM2 row order: within each m16 tile, rows rho and rho+8 are outputs 2rho and 2rho+1 (one BF16x2 store)."""
    rho = torch.arange(16, device=dev)
    src = torch.where(rho < 8, 2 * rho, 2 * (rho - 8) + 1)
    return (torch.arange(H // 16, device=dev).view(-1, 1) * 16 + src.view(1, -1)).reshape(-1)


def _pf_units(w, sf, perm):
    """One expert's NVFP4 matrix -> WS units [R/256 tiles, K/128 units, 18432 B] (codes 2 x 8 KB, scales 2 x 1 KB)."""
    codes = _pf_codes_z(w, sf)[perm]
    sfp = sf[perm]
    words = _pf_pack_words(codes)                                # [R/16, G, 32, 4]
    R, G = codes.shape[0], words.shape[1]
    Tn = R // 256
    words = words.view(Tn, 16, G, 32, 4).permute(0, 2, 1, 3, 4).contiguous()   # [T, G, 16, 32, 4]
    sc = _pf_pack_scales(_pf_encode_scales(sfp, codes))         # [R/16, G, 32, 2]
    sc = sc.view(Tn, 2, 2, 4, G, 32, 2).permute(0, 4, 1, 3, 5, 2, 6).contiguous()   # [T, G, v, w, lane, b, h]
    cb = words.view(torch.uint8).reshape(Tn, G // 2, 2 * 8192)
    sb = sc.view(torch.uint8).reshape(Tn, G // 2, 2 * 1024)
    return torch.cat((cb, sb), dim=-1).contiguous()


def _pf_state(weights):
    """The WS units of this GPU's 32 experts (W13 rows in GEMM1's gate / up order, W2 rows in GEMM2's output-pair
    order) and the GEMMs' persistent queue / dependency counters."""
    dev = weights["w13"].device
    I = weights["w13"].shape[1] // 2
    p1, p2 = _pf_perm_g1(I, dev), _pf_perm_g2(weights["w2"].shape[1], dev)
    return {"pf_w13": torch.stack([_pf_units(weights["w13"][e], weights["w13_sf"][e], p1) for e in range(LOCAL_EXPERTS)]),
            "pf_w2": torch.stack([_pf_units(weights["w2"][e], weights["w2_sf"][e], p2) for e in range(LOCAL_EXPERTS)]),
            "pf_ctl": torch.zeros((4,), dtype=torch.int32, device=dev),     # queue counters (reset by the scatter)
            "pf_done": torch.zeros((4096,), dtype=torch.int32, device=dev),  # per-group GEMM1 tile counters
            "pf_sms": torch.cuda.get_device_properties(dev).multi_processor_count}


# ---------------------------------------------------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------------------------------------------------
def _norm(cls, w, size, eps, **kw):
    """A Muse norm module holding w (applied as 1 + w), as the checkpoint loads it."""
    norm = cls(size, eps=eps, has_weight=w is not None, zero_centered_gamma=True, **kw)
    if w is not None:
        norm.weight = nn.Parameter(w.contiguous(), requires_grad=False)
        norm.precompute_effective_weight()
    return norm


def _residual_coefficients(gate):
    """MuseSpark1xNormPreservingResidualConnection (temperature 0.3, eps 1e-3): new = alpha * stream + beta * branch."""
    w = gate.float() / 0.3
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3))
    return alpha.contiguous(), beta.contiguous()


def prepare(weights):
    ext = _extensions()
    dev = weights["qkv_gate"].device
    # [2^21, 64] float32 cos | sin, as SGLang's RotaryEmbedding builds it
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=dev) / 64))
    freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=dev), inv_freq)
    # SGLang's post-FFN boundary (used for T < 2048)
    post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
                     is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    next_pre_attn = _norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS)
    ffn_gate = MuseSpark1xNormPreservingResidualConnection(HIDDEN, temperature=0.3)
    ffn_gate.gate = nn.Parameter(weights["ffn_residual_gate"].contiguous(), requires_grad=False)
    ffn_gate.precompute_coefficients()
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    a1, b1 = _residual_coefficients(weights["attn_residual_gate"])
    a2, b2 = _residual_coefficients(weights["ffn_residual_gate"])
    state = {
        **ext,
        **{name: weights[name].contiguous() for name in ("qkv_gate", "o", "unpooler")},
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, ffn_gate, next_pre_attn),
        "_modules": (post_ffn, next_pre_attn, ffn_gate),
        # [pooler ; router hi ; router lo] (4608 x 8192 BF16): one GEMM with FP32 output
        "pool_router": torch.cat((weights["pooler"], hi, lo), dim=0).contiguous(),
        "router_bias": weights["router_bias"].float().contiguous(),
        "alpha1": a1, "beta1": b1, "alpha2": a2, "beta2": b2,
        # zero-centered gains as stored (BF16 w; the kernels apply 1 + w in FP32)
        "pre_ffn_w": weights["pre_ffn_norm"].contiguous(),
        "post_ffn_w": weights["post_ffn_norm"].contiguous(),
        "next_pre_attn_w": weights["next_pre_attn_norm"].contiguous(),
        "pre_expert_w": weights["pre_expert_norm"].contiguous(),
        "post_expert_w": weights["post_expert_norm"].contiguous(),
        "w13_gs": weights["w13_gs"].float().contiguous(), "w2_gs": weights["w2_gs"].float().contiguous(),
        "no_i": torch.zeros((0,), dtype=torch.int32, device=dev),
    }
    del freqs
    state.update(_pf_state(weights))
    if ext["glue"].lt_init():
        state["lt"] = ext["glue"]
        state["lt_ws"] = torch.empty((64 << 20,), dtype=torch.uint8, device=dev)
        state["lt_ws0"] = torch.empty((0,), dtype=torch.uint8, device=dev)
    torch.cuda.synchronize()
    return state


# ---------------------------------------------------------------------------------------------------------------------
# GEMMs: out = x @ w.T (BF16 in, FP32 accumulate)
# ---------------------------------------------------------------------------------------------------------------------
def _w(*hexes):
    return [int(h, 16) - (1 << 64) if int(h, 16) >= (1 << 63) else int(h, 16) for h in hexes]


# cuBLASLt algorithms (8 words each, as cuBLASLt's heuristic returns them) that beat torch's pick, cold L2:
#   o: T 2048 / 2560 / 4096 / 6144 / 8192 / 12288 / 16384 / 24576 / 32768 -> b8 -6.8 / 1d -8.2 / b8 -8.0 / c5 -7.3 /
#      c9 -11.2 / c5 -6.8 / c9 -10.4 / c9 -8.3 / c9 -14.4 %;  unpooler: T 4096 / 8192 / 12288 / 16384 -> c5 -3.2 / -5.0 /
#      -3.5 / -6.7 % (none at 3584: the range starts at 4096).
# A rule uses the first winner the heuristic offers for the shape (and AlgoCheck accepts); none: the default path.
LTB_ALGOS = {
    "b8": _w("0xb800000042", "0x100000023", "0x0", "0x5000000000002", "0x1fc3500000001", "0xe0000000e", "0x44000e000e", "0x0"),
    "c9": _w("0xc900000042", "0x100000023", "0x0", "0x5000000000002", "0x1fc3500000001", "0xe0000000e", "0x44000e000e", "0x0"),
    "c5": _w("0xc500000042", "0x100000023", "0x0", "0x5000000000002", "0x1fc3500000001", "0xe0000000e", "0x44000e000e", "0x0"),
    "1d": _w("0x1d00000042", "0x100000023", "0x0", "0x3000000000001", "0x1fc3500000001", "0xe0000000e", "0x44000e000e", "0x0"),
}
LTB_RULES = {"o": (2048, 32768, ("b8", "c9", "c5", "1d"), 64), "unpooler": (4096, 20000, ("c5", "c9"), 128)}
WS0_RULE = {"qkv": 1001, "o": 1002, "comb": 1003, "unpooler": 1004}


def _gemm(x, w, name, state, out_dtype=torch.bfloat16):
    """CUTLASS (CUT_RULES) -> a recorded cuBLASLt winner (LTB_RULES; run without a workspace if it can) -> from T 1024
    cuBLASLt's heuristic #0 without a workspace (no memset node in the graph) -> the default call."""
    T, n = x.shape[0], w.shape[0]
    if state["cut"] is not None and any(lo <= T <= hi for lo, hi in CUT_RULES.get(name, ())):
        out = torch.empty((T, n), dtype=torch.bfloat16, device=x.device)
        if state["cut"].cut_run(x.contiguous(), w, out):
            return out
    lt = state.get("lt")
    if lt is not None:
        if name in LTB_RULES and LTB_RULES[name][0] <= T <= LTB_RULES[name][1]:
            _, _, names, rid = LTB_RULES[name]
            wins = [v for nm in names for v in LTB_ALGOS[nm]]
            if lt.lt_choose(T, n, w.shape[1], rid, wins, state["lt_ws"].numel()) >= 0:
                xc = x.contiguous()
                out = torch.empty((T, n), dtype=torch.bfloat16, device=x.device)
                if lt.lt_run(xc, w, out, rid, state["lt_ws0"]) or lt.lt_run(xc, w, out, rid, state["lt_ws"]):
                    return out
        f32 = out_dtype == torch.float32
        if T >= 1024 and lt.lt0_choose(T, n, w.shape[1], 1 if f32 else 0, WS0_RULE[name]):
            out = torch.empty((T, n), dtype=out_dtype, device=x.device)
            if lt.lt_run(x.contiguous(), w, out, WS0_RULE[name], state["lt_ws0"]):
                return out
    if out_dtype == torch.float32:
        return torch.mm(x, w.t(), out_dtype=torch.float32)
    return _bf16_gemm_dispatch_impl(x, w, None)


# ---------------------------------------------------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------------------------------------------------
def _zh_pick(L, ntf, B, nsm=132):
    """(consumer warpgroups, key splits) from shapes only (the third-party pick_cfg4 cost model)."""
    rows = B * L * 16
    best = (float("inf"), 3, 1)
    for nc in (3, 4):
        units = ((L + 8 * nc - 1) // (8 * nc)) * 2 * B
        for s in range(1, 17):
            waves = -(-units * s // nsm)
            cost = waves * (ntf / s + 20.0) * 1.41 * 0.75 * (nc / 3) * (0.9 if nc == 4 else 1.0)
            if s > 1:
                cost += s * rows * 136 * 2 / 3e12 * 1e6 + 3.0
            if cost < best[0] - 1e-9:
                best = (cost, nc, s)
    return best[1], best[2]


def _attention(ext, q8, qkv, data, cfg):
    """[T, 1024] BF16 = o_norm(attention(q8, cache)) * sigmoid(gate): gather_kp, fmha7 (+ combine_ng)."""
    batch, length, window = cfg["batch"], cfg["q_len"], cfg["window"]
    tokens = q8.shape[0]
    dev = q8.device
    pt = data["page_table"]
    pagelog = cfg["page_size"].bit_length() - 1
    max_len = pt.shape[1] * cfg["page_size"]
    lens_full = data["cache_seqlens"]
    cap = ((min(window - 1 + length, max_len) if window else max_len) + 255) & ~255
    capblks = cap // 128
    kvt = torch.empty((batch * 2 * capblks, 16384), dtype=torch.uint8, device=dev)
    kc = data["k_cache"].view(torch.uint8)
    vc = data["v_cache"].view(torch.uint8)
    if window:   # the gather starts at the first query's window: lens = keys gathered
        lens = torch.empty_like(lens_full)
        ext.gatherp(kc, vc, kvt, pt, lens_full, lens, pt.stride(0), pagelog, capblks, batch, length, window)
        ntf = min(capblks, (window + 23) // 128 + 2)
    else:
        lens = lens_full
        none = lens_full[:0]
        ext.gatherp(kc, vc, kvt, pt, lens_full, none, pt.stride(0), pagelog, capblks, batch, length, 0)
        ntf = capblks
    nc, split = _zh_pick(length, ntf, batch)
    out = torch.empty((tokens, 1024), dtype=torch.bfloat16, device=dev)
    if split > 1:
        po = torch.empty((split, tokens * 16, 64), dtype=torch.float32, device=dev)
        pml = torch.empty((split, tokens * 16, 2), dtype=torch.float32, device=dev)
    else:
        po = pml = out
    smqk = cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634
    ks = data["k_scale"].reshape(-1).float()
    vs = data["v_scale"].reshape(-1).float()
    ext.zh_fmha_ng(q8.view(torch.uint8).reshape(tokens, 1024), kvt, out, po, pml, lens, ks, vs, smqk, batch, length,
                   capblks, split, window, nc, qkv[:, 1280:], qkv.stride(0), RMS_EPS)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# The layer
# ---------------------------------------------------------------------------------------------------------------------
def kernel_fn(data, state):
    cfg = data["config"]
    tokens, dev = cfg["tokens"], data["attn_input"].device
    page = cfg["page_size"]
    assert tokens > 32 and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 \
        and page & (page - 1) == 0, "prefill shapes only (T > 32, 16 / 2 heads of 64, power-of-two pages)"
    glue, pf = state["glue"], state["pf"]
    s1r = tokens >= 2048   # no FP32 stream1 in DRAM (bnd1 / bnd2)
    fold = tokens >= 256   # routing + count + norm_scatter (no x)

    # attention
    qkv = _gemm(data["attn_input"], state["qkv_gate"], "qkv", state)
    q8 = torch.empty((tokens, 16, 64), dtype=FP8, device=dev)
    glue.qk_prep(qkv, data["positions"], state["cos_sin"], data["cache_loc"], data["k_scale"], data["v_scale"], q8,
                 data["k_cache"], data["v_cache"], 1 if cfg["rope_theta"] else 0, RMS_EPS)
    o = _attention(state["zh"], q8, qkv, data, cfg)
    attn_output = _gemm(o, state["o"], "o", state)   # all-reduce: identity

    # post-attention boundary: stream1 = alpha1 * stream + beta1 * rmsnorm(a); h = rmsnorm(stream1) * (1 + w). It also
    # zeroes the MoE's route counts (fold) and drops the dead qkv / o rows from L2.
    cnt = torch.empty((LOCAL_EXPERTS,), dtype=torch.int32, device=dev) if fold else state["no_i"]
    if s1r:
        h = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
        r1 = torch.empty((tokens,), dtype=torch.float32, device=dev)
        glue.bnd1(attn_output, data["stream"], state["alpha1"], state["beta1"], state["pre_ffn_w"], h, r1,
                  POST_NORM_EPS, RMS_EPS, qkv, o, cnt)
    else:
        stream1 = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=dev)
        h = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
        glue.boundary(attn_output, data["stream"], state["alpha1"], state["beta1"], state["pre_ffn_w"], stream1, h,
                      POST_NORM_EPS, RMS_EPS, qkv, o, cnt)

    # pooler + router (FP32 out), routing (sigmoid, biased top-8, renormalized weights, local ids), pre-expert RMSNorm
    comb = _gemm(h, state["pool_router"], "comb", state, torch.float32)
    topk_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
    local_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
    topk_weights = torch.empty((tokens, TOP_K), dtype=torch.float32, device=dev)
    n = tokens * TOP_K
    Rs = n + LOCAL_EXPERTS * 8 + 128   # every route local + region alignment + the last group's width overrun
    route = (comb, state["router_bias"], data["local_start"], state["pre_expert_w"], topk_ids, local_ids, topk_weights)
    if fold:
        rank = torch.empty((n,), dtype=torch.int32, device=dev)
        xs = torch.empty((64 * Rs * 64,), dtype=torch.bfloat16, device=dev)
        pos = torch.empty((n,), dtype=torch.int32, device=dev)
        groups = torch.empty((n // 128 + LOCAL_EXPERTS + 1, 4), dtype=torch.int32, device=dev)
        glue.route_norm_scat(*route, cnt, rank, xs, Rs, pos, groups, state["pf_ctl"], ROUTER_MULTIPLIER, ROUTE_EPS,
                             RMS_EPS, h)
    else:
        x = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
        glue.route_norm_comb(*route, x, ROUTER_MULTIPLIER, ROUTE_EPS, RMS_EPS, h)
        cnt = torch.zeros((LOCAL_EXPERTS,), dtype=torch.int32, device=dev)
        rank = torch.empty((n,), dtype=torch.int32, device=dev)
        pos = torch.empty((n,), dtype=torch.int32, device=dev)
        groups = torch.empty((n // 128 + LOCAL_EXPERTS + 1, 4), dtype=torch.int32, device=dev)
        pf.moe_count(local_ids, cnt, rank)
        xs = torch.empty((64 * Rs * 64,), dtype=torch.bfloat16, device=dev)
        pf.pf_scatter(x, local_ids, cnt, rank, xs, Rs, pos, groups, state["pf_ctl"])

    # experts (all-reduce: identity)
    inter = torch.empty((64 * Rs * 64,), dtype=torch.bfloat16, device=dev)
    dep = 1 if tokens <= 4096 else 0   # GEMM2 polls GEMM1's per-group tile counters (else: waits for all of GEMM1)
    pf.pf_gemm(state["pf_w13"], groups, state["pf_ctl"], xs, Rs, state["w13_gs"], inter, 1, state["pf_sms"],
               state["pf_done"], dep)
    y = torch.empty((Rs, D_EXPERT), dtype=torch.bfloat16, device=dev)
    pf.pf_gemm(state["pf_w2"], groups, state["pf_ctl"], inter, Rs, state["w2_gs"], y, 0, state["pf_sms"],
               state["pf_done"], dep)
    del inter
    expert_output = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
    pf.moe_post(y, pos, local_ids, topk_weights, state["w2_gs"], state["post_expert_w"], expert_output, POST_NORM_EPS)
    ffn_output = _gemm(expert_output, state["unpooler"], "unpooler", state)   # all-reduce: identity

    # post-FFN boundary with the next layer's pre-attention norm
    if s1r:
        stream2 = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=dev)
        hidden = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
        glue.bnd2(ffn_output, data["stream"], attn_output, r1, state["alpha1"], state["beta1"], state["post_ffn_w"],
                  state["alpha2"], state["beta2"], state["next_pre_attn_w"], stream2, hidden, POST_NORM_EPS, RMS_EPS)
    else:
        hidden, stream2, _ = state["ffn_boundary"](stream1, ffn_output, branch_dtype=torch.bfloat16)
    return hidden, stream2, topk_ids

# rerun 3
