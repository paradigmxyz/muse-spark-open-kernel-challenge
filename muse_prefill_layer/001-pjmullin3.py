# okc: problem=muse_prefill_layer
"""Muse Spark prefill decoder layer for muse_prefill_layer: fused CUDA kernels (pf_attn, pf_moe, pf_gemm, pf_front,
pf_glue, pf_bnd6) with DeepGEMM and cuBLAS GEMMs. prepare() repacks the weights losslessly (the expert weights'
E2M1 codes and E4M3 block scales are re-encoded without loss) and builds the extensions; kernel_fn runs the STAGES
entries. Dispatch depends on shapes and config only, and every path is CUDA-graph capturable.
- Dense GEMMs (qkv, o, router, pooler, unpooler): BF16 operands, FP32 accumulation, BF16 output (FP32 for the router,
  whose FP32 weight runs as a BF16 hi + lo pair). By T range: cuBLAS, DeepGEMM (pooler 1025..16383, unpooler
  6144..16384), pf_gemm (also the pooler at T = 16384), or a fixed cuBLASLt algorithm (PF3Y_LTS_*). T <= 8
  uses the unpooler's first 1/8 + zeros.
  pf_gemm also runs o T 641..768 (128 x 192 ping-pong tiles); unpooler T 641..768 (128 x 192 ping-pong tiles) (one
  warpgroup per tile in ping-pong: its epilogue runs under the other's MMAs).
  The qkv GEMM runs on pf_gemm for T 16129..16384.
  In a CUDA graph, the 4-byte workspace memset node some of those cuBLASLt calls add is made a graph root (each
  configuration has its own workspace); the GEMM kernel keeps its data dependencies.
- Attention: pf_attn for power-of-two page sizes (other page sizes run qkv_post, then FA3 (torch SDPA when sgl_kernel
  is absent), then norm_gate):
  - prep: per-head RMSNorm of the new keys (eps 1e-5), RoPE on sliding layers; k / k_scale and v / v_scale rounded
    to E4M3 and written to the cache at cache_loc; each request's K/V rows gathered into tile images.
  - main_k: Q from qkv with the same RMSNorm and RoPE (positions seq_len + i), multiplied by beta = alpha / 2^E in
    [1, 2) (alpha = 8 * sm_scale * qk_scale_factor * log2(e) * k_scale) and rounded to E4M3.
  - S = Q K^T on wgmma m64n128k32 E4M3 with an F16 accumulator (|S| < 61K < 65504).
  - P is a piecewise-linear exp2 encoded directly as E4M3: one F16 FMA per score pair (fma.rn.relu.f16x2; two when
    alpha < 1) gives round(8 * log2 P) + c for an integer per-row offset c, and that integer is P's E4M3 code
    (exponent exact, mantissa linear in the fractional part of log2 P), clamped at code 0. When a row maximum
    rises, c drops and O is rescaled by ex2.approx.
  - O = P [V | 1] on wgmma m64n72k32 E4M3 with an F32 accumulator; the ones column sums the same P codes.
  - Masking is positional only (causal; the 2,048-token window on sliding layers); every key in range enters P V.
  - Long requests split over CTAs by a shape-only plan; the F32 partials merge with exp2 weights.
  - Epilogue: per-head RMSNorm of O times sigmoid(gate) (ex2.approx, rcp.approx), BF16.
- Residual boundaries (pf_glue, pf_bnd6), FP32: s1 = al1 * s + be1 * rms(a), h = rms(s1) * (1 + w);
  s2 = al2 * s1 + be2 * rms(f * (1 + w)), output rms(s2) * (1 + w) in BF16.
- Routing (pf_front): logits = the sum of the hi and lo partials; score = sigmoid(0.177 * logits) in FP32 (expf);
  exact top 8 of score + bias, ties to the lower index; weights = score / (their sum + 1e-15). The pre-expert
  RMSNorm runs in FP32 and writes BF16. At T = 16384 it is folded: the pooler epilogue writes
  BF16(BF16(p) * (1 + w)) and FP32 sums of squares of BF16(p); r = rsqrt(mean + 1e-5) per token multiplies
  the FP32 w13 accumulators of g and u (with the global scale) before SiLU.
- Experts (pf_moe, 32 local experts): routes are sorted per expert and tiled; the NVFP4 weights are expanded exactly
  to BF16 in registers (E2M1 x E4M3 scale x 2^-7) for wgmma m64nNk16 (mma.sync for 16- and 32-route tiles) with
  FP32 accumulation; the global scale multiplies the FP32 accumulators.
  SiLU: h * (1 + tanh h), h = g / 2, with the hardware tanh (tanh.approx.f32); silu(g) * u is rounded to BF16.
  Expert pad rows are zero and their outputs are never read. The combine sums tw * rms(y * (1 + w)) over a token's
  local routes in FP32 (from the BF16 y) and writes BF16.
- Cross-CTA hand-offs (stream-K partials, split merges, ready flags) spin on acquire loads or mbarrier try_wait
  (some flag polls back off with __nanosleep).
"""
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
import torch.nn.functional as F
import types

# ====================================================================================================
# pf_glue: pf_glue.py  pf_glue (lane pf-glue, team pjmullin3): the memory-bound glue of the Muse Spark prefill layer, as CUDA C++ kernels
# ====================================================================================================


GLUE_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace pg {

constexpr int HID = 8192;

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" :::); }

__device__ __forceinline__ void bf8(const uint4 v, float* f) {
  f[0] = __uint_as_float(v.x << 16); f[1] = __uint_as_float(v.x & 0xFFFF0000u);
  f[2] = __uint_as_float(v.y << 16); f[3] = __uint_as_float(v.y & 0xFFFF0000u);
  f[4] = __uint_as_float(v.z << 16); f[5] = __uint_as_float(v.z & 0xFFFF0000u);
  f[6] = __uint_as_float(v.w << 16); f[7] = __uint_as_float(v.w & 0xFFFF0000u);
}
__device__ __forceinline__ uint32_t pk2(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *(uint32_t*)&h;
}
__device__ __forceinline__ uint4 pk8(const float* f) {
  return make_uint4(pk2(f[0], f[1]), pk2(f[2], f[3]), pk2(f[4], f[5]), pk2(f[6], f[7]));
}
// two floats -> two e4m3 bytes (round to nearest even, satfinite): lo in the low byte
__device__ __forceinline__ uint32_t e4x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return (uint32_t)r;
}
__device__ __forceinline__ uint2 e4x8(const float* f) {
  return make_uint2(e4x2(f[0], f[1]) | (e4x2(f[2], f[3]) << 16), e4x2(f[4], f[5]) | (e4x2(f[6], f[7]) << 16));
}

// ------------------------------------------------------------------ qkv_post
// block (160, 4): 4 tokens, 20 "heads" (16 q, 2 k, 2 v) x 8 lanes of 8 elements.
template <bool ROPE>
__global__ void __launch_bounds__(640) qkv_post_k(const __nv_bfloat16* __restrict__ qkv, const int64_t* __restrict__ pos,
                                                  const int64_t* __restrict__ loc, const float* __restrict__ inv_freq,
                                                  const float* __restrict__ ksc, const float* __restrict__ vsc,
                                                  uint8_t* __restrict__ q8, uint8_t* __restrict__ kc,
                                                  uint8_t* __restrict__ vc, int T) {
  __shared__ float cs[4][32], sn[4][32];
  const int tl = threadIdx.y;
  const int t = blockIdx.x * 4 + tl;
  const int x = threadIdx.x;
  pdl_wait();
  if (ROPE) {
    if (x < 32 && t < T) {
      const float ang = __fmul_rn((float)pos[t], inv_freq[x]);
      float s, c;
      sincosf(ang, &s, &c);
      cs[tl][x] = c;
      sn[tl][x] = s;
    }
    __syncthreads();
  }
  if (t >= T) return;
  const int head = x >> 3, l8 = x & 7;
  float v[8];
  bf8(*(const uint4*)(qkv + (size_t)t * 2304 + head * 64 + l8 * 8), v);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  pdl_launch();
  if (head < 18) {
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= r;
    if (ROPE) {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float c = cs[tl][l8 * 4 + p], s = sn[tl][l8 * 4 + p];
        const float e = v[2 * p], o = v[2 * p + 1];
        v[2 * p] = __fsub_rn(__fmul_rn(e, c), __fmul_rn(o, s));
        v[2 * p + 1] = __fadd_rn(__fmul_rn(e, s), __fmul_rn(o, c));
      }
    }
  }
  if (head < 16) {
    *(uint2*)(q8 + (size_t)t * 1024 + head * 64 + l8 * 8) = e4x8(v);
  } else {
    const bool isk = head < 18;
    const float sc = isk ? *ksc : *vsc;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = __fdiv_rn(v[i], sc);
    uint8_t* dst = (isk ? kc : vc) + (size_t)loc[t] * 128 + (isk ? head - 16 : head - 18) * 64 + l8 * 8;
    *(uint2*)dst = e4x8(v);
  }
}

// ------------------------------------------------------------------ norm_gate
// block (128, 4): 4 tokens x 16 heads x 8 lanes of 8 elements
__global__ void __launch_bounds__(512) norm_gate_k(const __nv_bfloat16* __restrict__ o, const __nv_bfloat16* __restrict__ qkv,
                                                   __nv_bfloat16* __restrict__ out, int T) {
  const int t = blockIdx.x * 4 + threadIdx.y;
  const int x = threadIdx.x;
  float v[8], g[8];
  if (t < T) bf8(*(const uint4*)(qkv + (size_t)t * 2304 + 1280 + x * 8), g);   // the gate: from the qkv GEMM
  pdl_wait();
  if (t >= T) return;
  bf8(*(const uint4*)(o + (size_t)t * 1024 + x * 8), v);
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss = fmaf(v[i], v[i], ss);
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  pdl_launch();
  const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = (v[i] * r) * (1.f / (1.f + expf(-g[i])));
  *(uint4*)(out + (size_t)t * 1024 + x * 8) = pk8(v);
}

// ------------------------------------------------------------------ boundaries (one row of 8192 per CTA, 256 threads x 32)
struct BP {
  const float* s;            // input stream (fp32)
  const __nv_bfloat16* a;    // o-proj output (bf16)
  const float* ra_in;        // boundary2: r_a per row
  const float* s1_in;        // boundary2: stream1 (fp32) or null (recompute)
  const __nv_bfloat16* f;    // boundary2: unpooler output (bf16)
  const float* al1; const float* be1; const float* w1;
  const float* pf; const float* al2; const float* be2; const float* w2;
  __nv_bfloat16* hout;       // h (boundary1) or hidden (boundary2)
  float* s_out;              // stream1 (boundary1, may be null) or stream2 (boundary2)
  float* ra_out;             // boundary1: r_a per row
};


__device__ __forceinline__ float4 ldnc4(const float* p) {
  float4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void bf4(const uint2 v, float* f) {
  f[0] = __uint_as_float(v.x << 16); f[1] = __uint_as_float(v.x & 0xFFFF0000u);
  f[2] = __uint_as_float(v.y << 16); f[3] = __uint_as_float(v.y & 0xFFFF0000u);
}
__device__ __forceinline__ uint2 pk4(const float* f) { return make_uint2(pk2(f[0], f[1]), pk2(f[2], f[3])); }

// ------------------------------------------------------------------ boundaries: one row per CTA (NT threads), every
// load of the row issued up front (boundary2: s, a, ra before the PDL wait, f right after it), ONE block reduction of 4
// sums per row, coefficients via the read-only path.
template <int NT>
__device__ __forceinline__ float4 bsum4n(float4 v, float* red) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v.x += __shfl_xor_sync(0xffffffffu, v.x, o);
    v.y += __shfl_xor_sync(0xffffffffu, v.y, o);
    v.z += __shfl_xor_sync(0xffffffffu, v.z, o);
    v.w += __shfl_xor_sync(0xffffffffu, v.w, o);
  }
  if ((threadIdx.x & 31) == 0) *(float4*)(red + 4 * (threadIdx.x >> 5)) = v;
  __syncthreads();
  float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int w = 0; w < NT / 32; ++w) {
    const float4 q = *(const float4*)(red + 4 * w);
    t.x += q.x; t.y += q.y; t.z += q.z; t.w += q.w;
  }
  return t;
}




// ------------------------------------------------------------------ v5 boundaries: every coefficient vector is read
// once per row and the per-element products stay in registers between the two passes; 4-element chunks, so every
// warp load / store instruction covers one contiguous span (fp32: 512 B, bf16: 256 B) -- no half-sector accesses;
// CS = evict-first stores for the output stream (0: default write-back stores).
__device__ __forceinline__ uint2 ldnc2u(const void* p) {
  uint2 v;
  asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ void g4(const float* v, int e, float* o) {
  const float4 x = __ldg((const float4*)(v + e));
  o[0] = x.x; o[1] = x.y; o[2] = x.z; o[3] = x.w;
}

template <int NT, int MINB, bool CS>
__global__ void __launch_bounds__(NT, MINB) b1v5_k(const BP p) {
  constexpr int NJ = HID / (NT * 4);
  __shared__ __align__(16) float red[NT / 32 * 4];
  const int t = blockIdx.x, tid = threadIdx.x;
  const float* sr = p.s + (size_t)t * HID;
  const __nv_bfloat16* ar = p.a + (size_t)t * HID;
  float u[NJ][4], v[NJ][4];
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const float4 x = ldnc4(sr + (j * NT + tid) * 4);
    u[j][0] = x.x; u[j][1] = x.y; u[j][2] = x.z; u[j][3] = x.w;
  }
  pdl_wait();
  uint2 av[NJ];
#pragma unroll
  for (int j = 0; j < NJ; ++j) av[j] = ldnc2u(ar + (j * NT + tid) * 4);
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const int e = (j * NT + tid) * 4;
    float al[4], be[4];
    bf4(av[j], v[j]);
    g4(p.al1, e, al); g4(p.be1, e, be);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float a = v[j][i];
      u[j][i] *= al[i];
      v[j][i] = be[i] * a;
      acc.x = fmaf(a, a, acc.x);
      acc.y = fmaf(u[j][i], u[j][i], acc.y);
      acc.z = fmaf(u[j][i], v[j][i], acc.z);
      acc.w = fmaf(v[j][i], v[j][i], acc.w);
    }
  }
  const float4 tot = bsum4n<NT>(acc, red);
  const float ra = rsqrtf(tot.x * (1.f / HID) + 1e-8f);
  const float rs = rsqrtf((tot.y + 2.f * ra * tot.z + ra * ra * tot.w) * (1.f / HID) + 1e-5f);
  pdl_launch();
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const int e = (j * NT + tid) * 4;
    float w[4], h[4], s1[4];
    g4(p.w1, e, w);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      s1[i] = fmaf(ra, v[j][i], u[j][i]);
      h[i] = (s1[i] * rs) * w[i];
    }
    *(uint2*)(p.hout + (size_t)t * HID + e) = pk4(h);
    if (p.s_out) {
      const float4 o = make_float4(s1[0], s1[1], s1[2], s1[3]);
      if (CS) __stcs((float4*)(p.s_out + (size_t)t * HID + e), o);
      else *(float4*)(p.s_out + (size_t)t * HID + e) = o;
    }
  }
  if (tid == 0) p.ra_out[t] = ra;
}

template <int NT, int MINB, bool RECOMP, bool CS>
__global__ void __launch_bounds__(NT, MINB) b2v5_k(const BP p) {
  constexpr int NJ = HID / (NT * 4);
  __shared__ __align__(16) float red[NT / 32 * 4];
  const int t = blockIdx.x, tid = threadIdx.x;
  const float* sr = (RECOMP ? p.s : p.s1_in) + (size_t)t * HID;
  const __nv_bfloat16* ar = p.a + (size_t)t * HID;
  const __nv_bfloat16* fr = p.f + (size_t)t * HID;
  float y[NJ][4], z[NJ][4];
  uint2 av[NJ], fv[NJ];
  float ra = 0.f;
  if (!RECOMP) pdl_wait();
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const int e = (j * NT + tid) * 4;
    const float4 x = ldnc4(sr + e);
    y[j][0] = x.x; y[j][1] = x.y; y[j][2] = x.z; y[j][3] = x.w;
    if (RECOMP) av[j] = ldnc2u(ar + e);
  }
  if (RECOMP) {
    ra = p.ra_in[t];
    pdl_wait();
  }
#pragma unroll
  for (int j = 0; j < NJ; ++j) fv[j] = ldnc2u(fr + (j * NT + tid) * 4);
  if (RECOMP) {
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
      const int e = (j * NT + tid) * 4;
      float a[4], al[4], be[4];
      bf4(av[j], a);
      g4(p.al1, e, al); g4(p.be1, e, be);
#pragma unroll
      for (int i = 0; i < 4; ++i) y[j][i] = fmaf(ra, be[i] * a[i], al[i] * y[j][i]);
    }
  }
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const int e = (j * NT + tid) * 4;
    float pf[4], al2[4], be2[4];
    bf4(fv[j], z[j]);
    g4(p.pf, e, pf); g4(p.al2, e, al2); g4(p.be2, e, be2);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float f2 = z[j][i] * pf[i];
      y[j][i] *= al2[i];
      z[j][i] = be2[i] * f2;
      acc.x = fmaf(f2, f2, acc.x);
      acc.y = fmaf(y[j][i], y[j][i], acc.y);
      acc.z = fmaf(y[j][i], z[j][i], acc.z);
      acc.w = fmaf(z[j][i], z[j][i], acc.w);
    }
  }
  const float4 tot = bsum4n<NT>(acc, red);
  const float rf = rsqrtf(tot.x * (1.f / HID) + 1e-8f);
  const float rs = rsqrtf((tot.y + 2.f * rf * tot.z + rf * rf * tot.w) * (1.f / HID) + 1e-5f);
  pdl_launch();
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const int e = (j * NT + tid) * 4;
    float w[4], h[4], o[4];
    g4(p.w2, e, w);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      o[i] = fmaf(rf, z[j][i], y[j][i]);
      h[i] = (o[i] * rs) * w[i];
    }
    *(uint2*)(p.hout + (size_t)t * HID + e) = pk4(h);
    const float4 ov = make_float4(o[0], o[1], o[2], o[3]);
    if (CS) __stcs((float4*)(p.s_out + (size_t)t * HID + e), ov);
    else *(float4*)(p.s_out + (size_t)t * HID + e) = ov;
  }
}


}  // namespace pg (device code ends)

// every kernel template instantiated here, ahead of the host code (so the offline ptxas check sees them all)
static const void* const g_pg_kernels[] = {
    (const void*)pg::qkv_post_k<true>, (const void*)pg::qkv_post_k<false>,
    (const void*)pg::b1v5_k<256, 2, false>, (const void*)pg::b1v5_k<256, 2, true>, (const void*)pg::b1v5_k<512, 1, false>,
    (const void*)pg::b2v5_k<256, 2, true, false>, (const void*)pg::b2v5_k<256, 2, true, true>,
    (const void*)pg::b2v5_k<256, 2, false, false>, (const void*)pg::b2v5_k<512, 1, true, false>,
};
static bool g_attr_host_code = true;  // host code below (the VM ptxas checker cuts here)

namespace pg {

template <typename K, typename... Args>
static void launch(K k, dim3 grid, dim3 block, cudaStream_t st, bool pdl, Args... args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, args...));
}

}  // namespace pg

void qkv_post(torch::Tensor qkv, torch::Tensor pos, torch::Tensor loc, torch::Tensor inv_freq, torch::Tensor ksc,
              torch::Tensor vsc, torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, int64_t rope, int64_t pdl) {
  const int T = (int)qkv.size(0);
  auto st = at::cuda::getCurrentCUDAStream();
  dim3 grid((T + 3) / 4), block(160, 4);
  auto k = rope ? pg::qkv_post_k<true> : pg::qkv_post_k<false>;
  pg::launch(k, grid, block, st, pdl != 0, (const __nv_bfloat16*)qkv.data_ptr(), (const int64_t*)pos.data_ptr(),
             (const int64_t*)loc.data_ptr(), (const float*)inv_freq.data_ptr(), (const float*)ksc.data_ptr(),
             (const float*)vsc.data_ptr(), (uint8_t*)q8.data_ptr(), (uint8_t*)kc.data_ptr(), (uint8_t*)vc.data_ptr(), T);
}

void norm_gate(torch::Tensor o, torch::Tensor qkv, torch::Tensor out, int64_t pdl) {
  const int T = (int)out.size(0);
  auto st = at::cuda::getCurrentCUDAStream();
  pg::launch(pg::norm_gate_k, dim3((T + 3) / 4), dim3(128, 4), st, pdl != 0, (const __nv_bfloat16*)o.data_ptr(),
             (const __nv_bfloat16*)qkv.data_ptr(), (__nv_bfloat16*)out.data_ptr(), T);
}

// boundary launchers (v5 kernels, 4-element chunks): cfg 6: 256 threads, plain stores; 7: 256 threads, .cs
// stream stores; 8: 512 threads (min 1 CTA/SM), plain stores
void boundary1v3(torch::Tensor s, torch::Tensor a, torch::Tensor al1, torch::Tensor be1, torch::Tensor w1,
                 torch::Tensor h, torch::Tensor s1, torch::Tensor ra, int64_t cfg, int64_t pdl) {
  pg::BP p = {};
  p.s = s.data_ptr<float>();
  p.a = (const __nv_bfloat16*)a.data_ptr();
  p.al1 = al1.data_ptr<float>(); p.be1 = be1.data_ptr<float>(); p.w1 = w1.data_ptr<float>();
  p.hout = (__nv_bfloat16*)h.data_ptr();
  p.s_out = s1.numel() ? s1.data_ptr<float>() : nullptr;
  p.ra_out = ra.data_ptr<float>();
  const int T = (int)s.size(0);
  auto st = at::cuda::getCurrentCUDAStream();
  const bool d = pdl != 0;
  switch (cfg) {
    case 6: pg::launch(pg::b1v5_k<256, 2, false>, dim3(T), dim3(256), st, d, p); break;
    case 7: pg::launch(pg::b1v5_k<256, 2, true>, dim3(T), dim3(256), st, d, p); break;
    case 8: pg::launch(pg::b1v5_k<512, 1, false>, dim3(T), dim3(512), st, d, p); break;
    default: TORCH_CHECK(false, "boundary1v3: cfg ", cfg, " not built");
  }
}

void boundary2v3(torch::Tensor s, torch::Tensor a, torch::Tensor ra, torch::Tensor s1, torch::Tensor f,
                 torch::Tensor al1, torch::Tensor be1, torch::Tensor pf, torch::Tensor al2, torch::Tensor be2,
                 torch::Tensor w2, torch::Tensor hidden, torch::Tensor s2, int64_t cfg, int64_t pdl) {
  pg::BP p = {};
  p.s = s.data_ptr<float>();
  p.a = (const __nv_bfloat16*)a.data_ptr();
  p.ra_in = ra.data_ptr<float>();
  p.s1_in = s1.numel() ? s1.data_ptr<float>() : nullptr;
  p.f = (const __nv_bfloat16*)f.data_ptr();
  p.al1 = al1.data_ptr<float>(); p.be1 = be1.data_ptr<float>();
  p.pf = pf.data_ptr<float>(); p.al2 = al2.data_ptr<float>(); p.be2 = be2.data_ptr<float>(); p.w2 = w2.data_ptr<float>();
  p.hout = (__nv_bfloat16*)hidden.data_ptr();
  p.s_out = s2.data_ptr<float>();
  const int T = (int)s.size(0);
  auto st = at::cuda::getCurrentCUDAStream();
  const bool d = pdl != 0;
  const bool rc = p.s1_in == nullptr;
  switch (cfg) {
    case 6: rc ? pg::launch(pg::b2v5_k<256, 2, true, false>, dim3(T), dim3(256), st, d, p)
               : pg::launch(pg::b2v5_k<256, 2, false, false>, dim3(T), dim3(256), st, d, p); break;
    case 7: rc ? pg::launch(pg::b2v5_k<256, 2, true, true>, dim3(T), dim3(256), st, d, p)
               : pg::launch(pg::b2v5_k<256, 2, false, false>, dim3(T), dim3(256), st, d, p); break;
    case 8: rc ? pg::launch(pg::b2v5_k<512, 1, true, false>, dim3(T), dim3(512), st, d, p)
               : pg::launch(pg::b2v5_k<256, 2, false, false>, dim3(T), dim3(256), st, d, p); break;
    default: TORCH_CHECK(false, "boundary2v3: cfg ", cfg, " not built");
  }
}

"""

GLUE_CPP = (
    "void qkv_post(torch::Tensor qkv, torch::Tensor pos, torch::Tensor loc, torch::Tensor inv_freq, torch::Tensor ksc, "
    "torch::Tensor vsc, torch::Tensor q8, torch::Tensor kc, torch::Tensor vc, int64_t rope, int64_t pdl);\n"
    "void norm_gate(torch::Tensor o, torch::Tensor qkv, torch::Tensor out, int64_t pdl);\n"
    "void boundary1v3(torch::Tensor s, torch::Tensor a, torch::Tensor al1, torch::Tensor be1, torch::Tensor w1, "
    "torch::Tensor h, torch::Tensor s1, torch::Tensor ra, int64_t cfg, int64_t pdl);\n"
    "void boundary2v3(torch::Tensor s, torch::Tensor a, torch::Tensor ra, torch::Tensor s1, torch::Tensor f, "
    "torch::Tensor al1, torch::Tensor be1, torch::Tensor pf, torch::Tensor al2, torch::Tensor be2, torch::Tensor w2, "
    "torch::Tensor hidden, torch::Tensor s2, int64_t cfg, int64_t pdl);\n")
GLUE_FUNCS = ["qkv_post", "norm_gate", "boundary1v3", "boundary2v3"]

_GLUE_EXT = None


def glue_ext():
    global _GLUE_EXT
    if _GLUE_EXT is None:
        h = hashlib.sha256((GLUE_SRC + GLUE_CPP).encode()).hexdigest()[:16]
        _GLUE_EXT = load_inline(
            name="okc_pf_glue_" + h, cpp_sources=GLUE_CPP, cuda_sources=GLUE_SRC, functions=GLUE_FUNCS,
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
            extra_cflags=["-O3", "-std=c++20"], verbose=False)
    return _GLUE_EXT

pf_glue = types.SimpleNamespace(glue_ext=glue_ext)

# (pf6-integ: the base MoE section (r11 + PDL) was removed; the MoE module is appended below)

# ====================================================================================================
# pf_layer
# ====================================================================================================



HIDDEN = 8192
HQ, HD = 16, 64
ROPE_THETA = 500_000.0
RES_TEMP = 0.3
RES_EPS = 1e-3

PDL = 1
B1_STORE_S1 = 0
B3CFG = 6
B2CFG_LARGE = 8


def _residual(gate):
    w = gate.float() / RES_TEMP
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=RES_EPS))
    return alpha.contiguous(), beta.contiguous()


def _router_state(weights):
    router = weights["router"].float()
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    st = {"router_hi_t": hi.t().contiguous(), "router_lo_t": lo.t().contiguous(),
          "router_bias": weights["router_bias"].float().contiguous()}
    return st


def prepare(weights):
    dev = weights["qkv_gate"].device
    al1, be1 = _residual(weights["attn_residual_gate"])
    al2, be2 = _residual(weights["ffn_residual_gate"])
    inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, HD, 2, device=dev).float() / HD))
    st = {
        "qkv_gate": weights["qkv_gate"].contiguous(),
        "o": weights["o"].contiguous(),
        "pooler": weights["pooler"].contiguous(),
        "unpooler": weights["unpooler"].contiguous(),
        "unpooler_slice": weights["unpooler"][: HIDDEN // 8].contiguous(),
        "al1": al1, "be1": be1, "al2": al2, "be2": be2,
        "w_pre_ffn": (1.0 + weights["pre_ffn_norm"].float()).contiguous(),
        "w_pre_expert": (1.0 + weights["pre_expert_norm"].float()).contiguous(),
        "w_post_ffn": (1.0 + weights["post_ffn_norm"].float()).contiguous(),
        "w_next": (1.0 + weights["next_pre_attn_norm"].float()).contiguous(),
        "inv_freq": inv_freq.contiguous(),
        "pf": pf_moe.prep(weights),
        "side_stream": torch.cuda.Stream(dev),
        "side_stream_alt": torch.cuda.Stream(dev),
        "empty_f32": torch.empty((0,), dtype=torch.float32, device=dev),
        "route_ctl": torch.zeros((256,), dtype=torch.int32, device=dev),   # fused routing counters (self-resetting)
    }
    st.update(_router_state(weights))
    pf_glue.glue_ext()
    torch.cuda.synchronize()
    return st


# ------------------------------------------------------------------ stages


def attn_prologue(qkv, data, cfg, st):
    """-> q e4m3 [T, 16, 64]; writes the new k / v rows into the caches at cache_loc."""
    T = qkv.shape[0]
    q8 = torch.empty((T, HQ, HD), dtype=torch.float8_e4m3fn, device=qkv.device)
    pf_glue.glue_ext().qkv_post(qkv, data["positions"], data["cache_loc"], st["inv_freq"], data["k_scale"],
                                data["v_scale"], q8, data["k_cache"], data["v_cache"], 1 if cfg["rope_theta"] else 0, PDL)
    return q8


def attn_core_sdpa(q8, data, cfg, st):
    """Exact fallback when sgl_kernel is missing (e.g. the torch 2.14 venv): every visible key of each request gathered
    from the paged FP8 cache (static shapes, device-side masks: graph-capturable), dequantized to BF16 (exact for e4m3
    and power-of-2 scales), torch SDPA with GQA. Slow; it runs only when sgl_kernel cannot be imported (the
    lmsysorg/sglang image ships sgl_kernel, so attn_core takes FA3 there)."""
    B, L = cfg["batch"], cfg["q_len"]
    page, window = cfg["page_size"], cfg["window"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dev = q8.device
    pt = data["page_table"].long()
    seq = data["seq_lens"].long()                                   # [B]
    if window:
        S = window - 1 + L
        kpos = (seq - (window - 1))[:, None] + torch.arange(S, device=dev)[None, :]          # [B, S]
    else:
        S = pt.shape[1] * page
        kpos = torch.arange(S, device=dev)[None, :].expand(B, S)
    valid = (kpos >= 0) & (kpos < (seq + L)[:, None])
    kp = kpos.clamp(min=0, max=pt.shape[1] * page - 1)
    rows = (torch.gather(pt, 1, kp // page).clamp(min=0) * page + kp % page)              # [B, S]
    kf = data["k_cache"].view(-1, hkv, d)[rows.reshape(-1)].to(torch.bfloat16).view(B, S, hkv, d)
    vf = data["v_cache"].view(-1, hkv, d)[rows.reshape(-1)].to(torch.bfloat16).view(B, S, hkv, d)
    if cfg["kv_scale"] != 1.0:
        kf = (kf.float() * data["k_scale"]).to(torch.bfloat16)
        vf = (vf.float() * data["v_scale"]).to(torch.bfloat16)
    q = q8.to(torch.bfloat16).view(B, L, hq, d).transpose(1, 2)                         # [B, hq, L, d]
    qpos = seq[:, None] + torch.arange(L, device=dev)[None, :]                          # [B, L]
    m = valid[:, None, :] & (kpos[:, None, :] <= qpos[:, :, None])
    if window:
        m &= kpos[:, None, :] > (qpos[:, :, None] - window)
    out = torch.nn.functional.scaled_dot_product_attention(
        q, kf.transpose(1, 2), vf.transpose(1, 2), attn_mask=m[:, None], scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
        enable_gqa=True)
    return out.transpose(1, 2).reshape(B * L, hq, d)


def attn_core(q8, data, cfg, st):
    """FA3 (sgl_kernel 0.3.9.post2), as SGLang calls it; pack_gqa on full layers (as p07)."""
    try:
        from sgl_kernel.flash_attn import flash_attn_with_kvcache
    except ImportError:
        return attn_core_sdpa(q8, data, cfg, st)
    batch, hkv = cfg["batch"], cfg["num_kv_heads"]
    window = cfg["window"]
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out = flash_attn_with_kvcache(
        q=q8, k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=cfg["q_len"],
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
        window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data["scheduler_metadata"],
        pack_gqa=(True if not window else None), **descale)
    if isinstance(out, tuple):
        out = out[0]
    return out


def attn_epilogue(o, qkv, st):
    T = qkv.shape[0]
    o = o.reshape(T, HQ * HD)
    if not o.is_contiguous():
        o = o.contiguous()
    out = torch.empty((T, HQ * HD), dtype=torch.bfloat16, device=qkv.device)
    pf_glue.glue_ext().norm_gate(o, qkv, out, PDL)
    return out


def stage_attention(qkv, data, cfg, st):
    if isinstance(qkv, tuple):   # (qkv, q8): the qkv stage already ran the prologue in its GEMM epilogue
        qkv, q8 = qkv
    else:
        q8 = STAGES["attn_prologue"](qkv, data, cfg, st)
    o = STAGES["attn_core"](q8, data, cfg, st)
    return STAGES["attn_epilogue"](o, qkv, st)


def stage_boundary1(stream, a, st):
    T = stream.shape[0]
    dev = stream.device
    h = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    ra = torch.empty((T,), dtype=torch.float32, device=dev)
    s1 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev) if B1_STORE_S1 else st["empty_f32"]
    ext = pf_glue.glue_ext()
    ext.boundary1v3(stream, a, st["al1"], st["be1"], st["w_pre_ffn"], h, s1, ra, B3CFG, PDL)
    return h, (a, ra, s1)


def stage_boundary2(stream, b1, f, st):
    a, ra, s1 = b1
    T = stream.shape[0]
    dev = stream.device
    hidden = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    s2 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    ext = pf_glue.glue_ext()
    cfg2 = B2CFG_LARGE if (B2CFG_LARGE >= 0 and T > 1024) else B3CFG
    ext.boundary2v3(stream, a, ra, s1, f, st["al1"], st["be1"], st["w_post_ffn"], st["al2"], st["be2"], st["w_next"],
                    hidden, s2, cfg2, PDL)
    return hidden, s2


def stage_moe(x, rb, tw, st):
    return pf_moe.experts(x, rb, tw, st["pf"])


def stage_unpooler(y, st):
    T = y.shape[0]
    if T <= 8:   # this GPU's 1/8 slice, then the all-gather (identity: zeros elsewhere), exactly as reference.py /
        #          baseline.py do for <= SLICED_MAX_TOKENS = 8 tokens
        return F.pad(F.linear(y, st["unpooler_slice"]), (0, HIDDEN - HIDDEN // 8))
    return F.linear(y, st["unpooler"])


def stage_attn_out(o_in, stream, st):
    return STAGES["boundary1"](stream, STAGES["oproj"](o_in, st), st)


def stage_ffn_out(y, stream, b1, st):
    return STAGES["boundary2"](stream, b1, STAGES["unpooler"](y, st), st)


STAGES = {
    "attention": stage_attention,
    "attn_prologue": attn_prologue,
    "attn_core": attn_core,
    "attn_epilogue": attn_epilogue,
    "attn_out": stage_attn_out,
    "boundary1": stage_boundary1,
    "moe": stage_moe,
    "ffn_out": stage_ffn_out,
    "unpooler": stage_unpooler,
    "boundary2": stage_boundary2,
}


def kernel_fn(data, state):
    cfg = data["config"]
    S = STAGES
    qkv = S["qkv"](data["attn_input"], state)
    o_in = S["attention"](qkv, data, cfg, state)
    h, b1 = S["attn_out"](o_in, data["stream"], state)
    x, tw, ids, rb = S["ffn_front"](h, data, state)
    y = S["moe"](x, rb, tw, state)
    hidden, stream = S["ffn_out"](y, data["stream"], b1, state)
    return hidden, stream, ids


# ====================================================================================================
# [pf-integ append] pf_gemm: dense BF16 prefill GEMMs y = x @ W^T (x [M, K], W [N, K], bf16 row-major; FP32 accumulation)
# ====================================================================================================


CFG = {
 "o@large": [
  "pfg",
  192,
  1,
  1,
  8
 ],
 "o@medium": [
  "pfg",
  192,
  1,
  1,
  24
 ],
 "o@small": [
  "pfg",
  128,
  1,
  1,
  64
 ],
 "pooler@large": [
  "cublas"
 ],
 "pooler@medium": [
  "cublas"
 ],
 "pooler@small": [
  "cublas"
 ],
 "qkv@large": [
  "cublas"
 ],
 "qkv@medium": [
  "cublas"
 ],
 "qkv@small": [
  "cublas"
 ],
 "unpooler@large": [
  "cublas"
 ],
 "unpooler@medium": [
  "pfg",
  256,
  1,
  1,
  8,
  -4,
  1536
 ],
 "unpooler@small": [
  "pfg",
  192,
  1,
  1,
  8
 ]
}

CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>

namespace pfg3cpept13456 {

constexpr int BM = 128;
constexpr int NTH = 384;
constexpr bool kSS = false;   // cpm_dense ept: S10 never requests pfg3cpept13456's ss output (gemm3 rejects it)

template <int BN, int EPI, int CL> struct Cfg {
  static constexpr int AB = BM * 128;                       // A (x) tile bytes per stage
  static constexpr int BB = BN * 128;                       // B (W) tile bytes per stage
  static constexpr int STAGE = AB + BB;
  // EPI 1: per-WG staging of all BN/64 sub-tiles (64 x 64 bf16 each). EPI 2: SUBS sub-tiles per WG per round.
  static constexpr int SUBS = EPI == 2 ? (BN == 192 ? 1 : 2) : BN / 64;
  static constexpr int STG = EPI >= 1 ? 2 * SUBS * 8192 : 0;
  static constexpr int NST = EPI == 1 ? (BN >= 256 ? 3 : (BN >= 192 ? 4 : 6)) : (BN >= 256 ? 4 : (BN >= 192 ? 5 : 6));
  static constexpr int SMEM = NST * STAGE + STG + 2 * NST * 8 + 1024 + 64;
  static_assert(SMEM <= 232448, "smem");
};

struct GP {
  int M, N, ks, ntm, ntn, nwork, npm, gm, ldo, pdl;
  __nv_bfloat16* out;
  float* ss;
};

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ uint32_t mbar_try(uint32_t bar, uint32_t ph) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(ph) : "memory");
  return ok;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t ph) {
  if (mbar_try(bar, ph)) return;
  while (!mbar_try(bar, ph)) {
  }
}
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_store_2d(const CUtensorMap* map, uint32_t src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];"
               :: "l"((uint64_t)map), "r"(src), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void prefetch_map(const CUtensorMap* map) {
  asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)map) : "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void bar_wg(int id) { asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory"); }
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {   // K-major, 128B swizzle, 8-row atoms 1024 B apart
  uint64_t d = (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *(uint32_t*)&h;
}
__device__ __forceinline__ float sq2(uint32_t v, float s) {     // s + lo^2 + hi^2 of a bf16x2 word
  const float a = __uint_as_float(v << 16), b = __uint_as_float(v & 0xFFFF0000u);
  return fmaf(a, a, fmaf(b, b, s));
}
__device__ __forceinline__ void stsm4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
// work item t -> (m "block" pm, n-tile tn): grouped raster, gm m-blocks per group, n-major inside a group.
// CL == 1: m-block = m-tile. CL == 2: m-block = pair of m-tiles (2 pm, 2 pm + 1) sharing the W tile.
__device__ __forceinline__ void work_coords(const GP& p, int t, int& pm, int& tn) {
  const int per = p.gm * p.ntn;
  const int g = t / per;
  const int r = t - g * per;
  const int m0 = g * p.gm;
  const int gs = min(p.gm, p.npm - m0);
  tn = r / gs;
  pm = m0 + (r - tn * gs);
}
__device__ __forceinline__ uint32_t cta_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
__device__ __forceinline__ void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.release;\nbarrier.cluster.wait.acquire;" ::: "memory");
}
__device__ __forceinline__ void mbar_arrive_peer(uint32_t bar, uint32_t cta) {
  asm volatile("{\n.reg .b32 ra;\nmapa.shared::cluster.u32 ra, %0, %1;\nmbarrier.arrive.shared::cluster.b64 _, [ra];\n}\n"
               :: "r"(bar), "r"(cta) : "memory");
}
__device__ __forceinline__ void tma_2d_mc(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar,
                                          uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               " [%0], [%1, {%4, %5}], [%2], %3;"
               :: "r"(dst), "l"((uint64_t)map), "r"(bar), "h"(mask), "r"(c0), "r"(c1) : "memory");
}

template <int N> __device__ __forceinline__ void wgmma_ss(float* d, uint64_t da, uint64_t db, uint32_t sc);
template <> __device__ __forceinline__ void wgmma_ss<128>(float* d, uint64_t da, uint64_t db, uint32_t sc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "l"(da), "l"(db), "r"(sc));
}
template <> __device__ __forceinline__ void wgmma_ss<192>(float* d, uint64_t da, uint64_t db, uint32_t sc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %98, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, %96, %97, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
    : "l"(da), "l"(db), "r"(sc));
}
template <> __device__ __forceinline__ void wgmma_ss<256>(float* d, uint64_t da, uint64_t db, uint32_t sc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
    : "l"(da), "l"(db), "r"(sc));
}


// Per-row partial sums of squares of the BF16-rounded values: reduce over the 4 t4 lanes, lane t4 == 0 writes.
__device__ __forceinline__ void ss_store(const GP& p, float s0, float s1, int tn, int r0, int t4) {
  s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
  s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
  s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
  s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
  if (t4 == 0) {
    if (r0 < p.M) p.ss[(size_t)tn * p.M + r0] = s0;
    if (r0 + 8 < p.M) p.ss[(size_t)tn * p.M + r0 + 8] = s1;
  }
}

template <int BN>
__device__ __forceinline__ void epi_direct(const GP& p, const float* acc, int tm, int tn, int cw, int lt) {
  const int w = lt >> 5, lane = lt & 31, g = lane >> 2, t4 = lane & 3;
  const int r0 = tm * BM + cw * 64 + w * 16 + g, r1 = r0 + 8;
  const bool v0 = r0 < p.M, v1 = r1 < p.M;
  const int cb = tn * BN + 2 * t4;
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int j = 0; j < BN / 8; ++j) {
    if (tn * BN + 8 * j < p.N) {
      const uint32_t a = pack_bf2(acc[4 * j], acc[4 * j + 1]);
      const uint32_t b = pack_bf2(acc[4 * j + 2], acc[4 * j + 3]);
      if (v0) *(uint32_t*)(p.out + (size_t)r0 * p.ldo + cb + 8 * j) = a;
      if (v1) *(uint32_t*)(p.out + (size_t)r1 * p.ldo + cb + 8 * j) = b;
      if (p.ss) { s0 = sq2(a, s0); s1 = sq2(b, s1); }
    }
  }
  if (p.ss) ss_store(p, s0, s1, tn, r0, t4);
}

// stmatrix into the WG's staging (sub-tiles of 64 rows x 128 B, 128B-swizzled), then TMA stores (one thread).
// SUBS sub-tiles per round; a round reuses the staging after the previous round's stores finished reading it.
template <int BN, int SUBS, bool PRE = false>
__device__ __forceinline__ void epi_tma(const GP& p, const float* acc, int tm, int tn, int cw, int lt, uint32_t stg,
                                        const CUtensorMap* ymap, bool& pending) {
  const int w = lt >> 5, lane = lt & 31, g = lane >> 2, t4 = lane & 3;
  const int mi = lane >> 3, ri = lane & 7;
  const int srow = w * 16 + (mi & 1) * 8 + ri;         // this lane's stmatrix row inside the WG's 64 rows
  constexpr int NSUB = BN / 64;
  constexpr int ROUNDS = (NSUB + SUBS - 1) / SUBS;
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int rd = 0; rd < ROUNDS; ++rd) {
    if (!PRE || rd > 0) {
      if (lt == 0 && pending) bulk_wait_read0();      // staging free: previous stores finished reading it
      bar_wg(1 + cw);
    }
#pragma unroll
    for (int j = rd * SUBS * 8; j < (rd + 1) * SUBS * 8 && j < BN / 8; j += 2) {
      const uint32_t a0 = pack_bf2(acc[4 * j], acc[4 * j + 1]);
      const uint32_t a1 = pack_bf2(acc[4 * j + 2], acc[4 * j + 3]);
      const uint32_t a2 = pack_bf2(acc[4 * j + 4], acc[4 * j + 5]);
      const uint32_t a3 = pack_bf2(acc[4 * j + 6], acc[4 * j + 7]);
      if (kSS && p.ss) { s0 = sq2(a2, sq2(a0, s0)); s1 = sq2(a3, sq2(a1, s1)); }
      const int blk = j + (mi >> 1);                    // n8 block of this lane's matrix
      const int sub = (blk >> 3) - rd * SUBS;
      const uint32_t addr = stg + (uint32_t)(sub * 8192 + srow * 128 + (((blk & 7) ^ (srow & 7)) << 4));
      stsm4(addr, a0, a1, a2, a3);
    }
    fence_async_smem();
    bar_wg(1 + cw);
    if (lt == 0) {
#pragma unroll
      for (int q = rd * SUBS; q < (rd + 1) * SUBS && q < NSUB; ++q)
        if (tn * BN + 64 * q < p.N) tma_store_2d(ymap, stg + (q - rd * SUBS) * 8192, tn * BN + 64 * q, tm * BM + cw * 64);
      bulk_commit();
      pending = true;
    }
  }
  if (kSS && p.ss) ss_store(p, s0, s1, tn, tm * BM + cw * 64 + w * 16 + g, t4);
}

template <int BN, int EPI, int CL>
__global__ void __launch_bounds__(NTH, 1) gemm_k(const GP p, const __grid_constant__ CUtensorMap amap,
                                                 const __grid_constant__ CUtensorMap bmap,
                                                 const __grid_constant__ CUtensorMap ymap) {
  using C = Cfg<BN, EPI, CL>;
  extern __shared__ uint8_t smraw[];
  uint8_t* sm = (uint8_t*)(((uintptr_t)smraw + 1023) & ~(uintptr_t)1023);
  const uint32_t sbase = su32(sm);
  const uint32_t stg0 = sbase + C::NST * C::STAGE;            // staging (EPI 1): WG0 then WG1
  const uint32_t bar0 = stg0 + C::STG;                       // full[s] = bar0 + 8 s, empty[s] = bar0 + 8 (NST + s)
  const int tid = threadIdx.x;
  if (tid == 0) {
    for (int s = 0; s < C::NST; ++s) {
      mbar_init(bar0 + 8 * s, 1);
      mbar_init(bar0 + 8 * (C::NST + s), 8 * CL);       // 8 consumer warps per CTA of the multicast group
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (CL == 2) cluster_sync_all();                    // peer barriers initialized before any multicast lands
  const uint32_t rank = CL == 2 ? cta_rank() : 0u;
  const int wid = CL == 2 ? (int)(blockIdx.x >> 1) : (int)blockIdx.x;
  const int nwid = CL == 2 ? (int)(gridDim.x >> 1) : (int)gridDim.x;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 0) {
      prefetch_map(&amap);
      prefetch_map(&bmap);
      constexpr int BH = BN / CL;                          // W rows this CTA loads (and multicasts) per stage
      const int t0 = wid;
      int pre = 0, tm0 = 0, tn0 = 0;
      if (t0 < p.nwork) {
        int pm0;
        work_coords(p, t0, pm0, tn0);
        tm0 = CL * pm0 + (int)rank;
        pre = min(C::NST, p.ks);
        for (int kb = 0; kb < pre; ++kb) {               // W tiles first: independent of the previous kernel
          mbar_expect_tx(bar0 + 8 * kb, C::STAGE);
          const uint32_t dst = sbase + kb * C::STAGE + C::AB + rank * BH * 128;
          if (CL == 2) tma_2d_mc(dst, &bmap, kb * 64, tn0 * BN + (int)rank * BH, bar0 + 8 * kb, (uint16_t)3);
          else tma_2d(dst, &bmap, kb * 64, tn0 * BN, bar0 + 8 * kb);
        }
      }
      if (p.pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int kb = 0; kb < pre; ++kb) tma_2d(sbase + kb * C::STAGE, &amap, kb * 64, tm0 * BM, bar0 + 8 * kb);
      int s = pre % C::NST;
      uint32_t ph = pre == C::NST ? 1u : 0u;
      bool first = true;
#pragma unroll 1
      for (int t = t0; t < p.nwork; t += nwid) {
        int pm, tn;
        work_coords(p, t, pm, tn);
        const int tm = CL * pm + (int)rank;
#pragma unroll 1
        for (int kb = first ? pre : 0; kb < p.ks; ++kb) {
          mbar_wait(bar0 + 8 * (C::NST + s), ph ^ 1u);
          const uint32_t st = sbase + s * C::STAGE;
          mbar_expect_tx(bar0 + 8 * s, C::STAGE);
          tma_2d(st, &amap, kb * 64, tm * BM, bar0 + 8 * s);
          const uint32_t dst = st + C::AB + rank * BH * 128;
          if (CL == 2) tma_2d_mc(dst, &bmap, kb * 64, tn * BN + (int)rank * BH, bar0 + 8 * s, (uint16_t)3);
          else tma_2d(dst, &bmap, kb * 64, tn * BN, bar0 + 8 * s);
          if (++s == C::NST) { s = 0; ph ^= 1u; }
        }
        first = false;
      }
      if (p.pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
    const int cw = wg - 1;
    const int lt = tid & 127, lane = tid & 31;
    const uint32_t stg = stg0 + cw * C::SUBS * 8192;
    bool pending = false;
    int s = 0;
    uint32_t ph = 0;
    float acc[BN / 2];
#pragma unroll
    for (int i = 0; i < BN / 2; ++i) acc[i] = 0.f;
    int pmN = 0, tnN = 0;
    if (wid < p.nwork) work_coords(p, wid, pmN, tnN);
#pragma unroll 1
    for (int t = wid; t < p.nwork; t += nwid) {
      const int pm = pmN, tn = tnN;
      const int tm = CL * pm + (int)rank;
      int prev = -1;
#pragma unroll 1
      for (int kb = 0; kb < p.ks; ++kb) {
        mbar_wait(bar0 + 8 * s, ph);
        {
          const uint32_t st = sbase + s * C::STAGE;
          const uint64_t da = make_desc(st + cw * 8192);
          const uint64_t db = make_desc(st + C::AB);
          wg_fence();
#pragma unroll
          for (int j = 0; j < 4; ++j) wgmma_ss<BN>(acc, da + 2 * j, db + 2 * j, (kb | j) ? 1u : 0u);
          wg_commit();
          wg_wait<1>();
          if (prev >= 0 && lane == 0) {
            mbar_arrive(bar0 + 8 * (C::NST + prev));
            if (CL == 2) mbar_arrive_peer(bar0 + 8 * (C::NST + prev), rank ^ 1u);
          }
        }
        prev = s;
        if (++s == C::NST) { s = 0; ph ^= 1u; }
      }
      {
        work_coords(p, min(t + nwid, p.nwork - 1), pmN, tnN);   // next item, under the last k-block's wgmma
        asm volatile("" :: "r"(pmN), "r"(tnN));   // cpm_dense ept5 pin: computed before the wait
        if (EPI == 1) {   // cpm_dense ept6: staging-free wait + WG barrier under the in-flight last wgmma group
          if (lt == 0 && pending) bulk_wait_read0();
          bar_wg(1 + cw);
        }
        wg_wait<0>();
        if (lane == 0) {
          mbar_arrive(bar0 + 8 * (C::NST + prev));
          if (CL == 2) mbar_arrive_peer(bar0 + 8 * (C::NST + prev), rank ^ 1u);
        }
      }
      if (EPI >= 1) epi_tma<BN, C::SUBS, EPI == 1>(p, acc, tm, tn, cw, lt, stg, &ymap, pending);
      else epi_direct<BN>(p, acc, tm, tn, cw, lt);
    }
    if (EPI >= 1 && lt == 0 && pending) bulk_wait0();
  }
  if (CL == 2) {
    __syncwarp();
    cluster_sync_all();
  }
}

template __global__ void gemm_k<128, 1, 1>(const GP, const __grid_constant__ CUtensorMap, const __grid_constant__ CUtensorMap, const __grid_constant__ CUtensorMap);
template __global__ void gemm_k<192, 1, 1>(const GP, const __grid_constant__ CUtensorMap, const __grid_constant__ CUtensorMap, const __grid_constant__ CUtensorMap);
template __global__ void gemm_k<256, 1, 1>(const GP, const __grid_constant__ CUtensorMap, const __grid_constant__ CUtensorMap, const __grid_constant__ CUtensorMap);

}  // namespace pfg3cpept13456

static bool g_attr_set[64] = {false};

namespace pfg3cpept13456 {
template <int BN, int EPI, int CL>
static void launch(const GP& p, const CUtensorMap& am, const CUtensorMap& bm, const CUtensorMap& ym, int grid,
                   cudaStream_t st, int slot) {
  using C = Cfg<BN, EPI, CL>;
  if (!g_attr_set[slot]) {
    cudaFuncSetAttribute(gemm_k<BN, EPI, CL>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
    if (CL == 2) cudaFuncSetAttribute(gemm_k<BN, EPI, CL>, cudaFuncAttributeNonPortableClusterSizeAllowed, 0);
    g_attr_set[slot] = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(NTH);
  cfg.dynamicSmemBytes = C::SMEM;
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  int na = 0;
  if (CL == 2) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = 2;
    at[na].val.clusterDim.y = 1;
    at[na].val.clusterDim.z = 1;
    ++na;
  }
  if (p.pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  cudaError_t e = cudaLaunchKernelEx(&cfg, gemm_k<BN, EPI, CL>, p, am, bm, ym);
  TORCH_CHECK(e == cudaSuccess, "pfg3cpept13456 gemm launch failed: ", cudaGetErrorString(e));
}

static CUtensorMap make_map(const void* base, uint64_t rows, uint64_t cols, uint64_t ld, int box_cols, int box_rows) {
  static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&enc, cudaEnableDefault, &q);
    TORCH_CHECK(enc != nullptr, "cuTensorMapEncodeTiled unavailable");
  }
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)ld * 2};
  cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = enc(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, estr,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
  return m;
}
}  // namespace pfg3cpept13456

// [pf4-dense] namespace pfw: 128 x bn ping-pong tiles (pf_gemm.gemmp)
namespace pfw {

constexpr int BM = 256;
constexpr int NTH = 384;

struct GP {
  int M, N, ks, ntm, ntn, nwork, gm, ldo;
};

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
               :: "r"(bar), "r"(ph) : "memory");
}
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_store_2d(const CUtensorMap* map, uint32_t src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];"
               :: "l"((uint64_t)map), "r"(src), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void prefetch_map(const CUtensorMap* map) {
  asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)map) : "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void bar_wg(int id) { asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory"); }
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {   // K-major, 128B swizzle, 8-row atoms 1024 B apart
  uint64_t d = (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *(uint32_t*)&h;
}
__device__ __forceinline__ void stsm4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void work_coords(const GP& p, int t, int& tm, int& tn) {
  const int per = p.gm * p.ntn;
  const int g = t / per;
  const int r = t - g * per;
  const int m0 = g * p.gm;
  const int gs = min(p.gm, p.ntm - m0);
  tn = r / gs;
  tm = m0 + (r - tn * gs);
}

template <int N> __device__ __forceinline__ void wgmma_ss(float* d, uint64_t da, uint64_t db, uint32_t sc);
template <> __device__ __forceinline__ void wgmma_ss<128>(float* d, uint64_t da, uint64_t db, uint32_t sc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "l"(da), "l"(db), "r"(sc));
}
template <> __device__ __forceinline__ void wgmma_ss<192>(float* d, uint64_t da, uint64_t db, uint32_t sc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %98, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, %96, %97, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
    : "l"(da), "l"(db), "r"(sc));
}

// one m64 x BN slab (acc: BN/2 floats per thread) -> staging (SUBS sub-tiles of 64 rows x 128 B, 128B-swizzled) ->
// TMA stores by one thread. The staging is reused only after the previous stores finished reading it.
template <int BN>
__device__ __forceinline__ void epi_slab(const float* acc, int row0, int col0, int N, int lt, uint32_t stg,
                                         const CUtensorMap* ymap, bool& pending, int barid) {
  const int w = lt >> 5, lane = lt & 31;
  const int mi = lane >> 3, ri = lane & 7;
  const int srow = w * 16 + (mi & 1) * 8 + ri;
  constexpr int NSUB = BN / 64;
  if (lt == 0 && pending) bulk_wait_read0();
  bar_wg(barid);
#pragma unroll
  for (int j = 0; j < BN / 8; j += 2) {
    const uint32_t a0 = pack_bf2(acc[4 * j], acc[4 * j + 1]);
    const uint32_t a1 = pack_bf2(acc[4 * j + 2], acc[4 * j + 3]);
    const uint32_t a2 = pack_bf2(acc[4 * j + 4], acc[4 * j + 5]);
    const uint32_t a3 = pack_bf2(acc[4 * j + 6], acc[4 * j + 7]);
    const int blk = j + (mi >> 1);
    const int sub = blk >> 3;
    const uint32_t addr = stg + (uint32_t)(sub * 8192 + srow * 128 + (((blk & 7) ^ (srow & 7)) << 4));
    stsm4(addr, a0, a1, a2, a3);
  }
  fence_async_smem();
  bar_wg(barid);
  if (lt == 0) {
#pragma unroll
    for (int q = 0; q < NSUB; ++q)
      if (col0 + 64 * q < N) tma_store_2d(ymap, stg + q * 8192, col0 + 64 * q, row0);
    bulk_commit();
    pending = true;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// pfp: ping-pong variant. Each consumer warpgroup computes a whole 128 x BN tile (2 m64 sub-tiles); the CTA's tiles
// alternate between the two warpgroups and their mainloops are serialized by two order barriers, so one warpgroup's
// epilogue runs under the other's mainloop. Stages hold one tile's k64 slice (A 16 KB + W BN*128 B); the ring is
// consumed in global stage order (tile j of this CTA owns stages j*ks .. j*ks+ks-1). Same per-element K order as pfg3.
constexpr int PBM = 128;
template <int BN> struct PCfg {
  static constexpr int AB = PBM * 128;
  static constexpr int BB = BN * 128;
  static constexpr int STAGE = AB + BB;
  static constexpr int NST = BN >= 192 ? 4 : 6;
  static constexpr int SUBS = BN / 64;
  static constexpr int STG = 2 * SUBS * 8192;
  static constexpr int SMEM = NST * STAGE + STG + 2 * NST * 8 + 2 * 8 + 1024 + 64;
  static_assert(SMEM <= 232448, "smem");
};

template <int BN>
__global__ void __launch_bounds__(NTH, 1) gemm_p(const GP p, const __grid_constant__ CUtensorMap amap,
                                                 const __grid_constant__ CUtensorMap bmap,
                                                 const __grid_constant__ CUtensorMap ymap) {
  using C = PCfg<BN>;
  extern __shared__ uint8_t smraw[];
  uint8_t* sm = (uint8_t*)(((uintptr_t)smraw + 1023) & ~(uintptr_t)1023);
  const uint32_t sbase = su32(sm);
  const uint32_t stg0 = sbase + C::NST * C::STAGE;
  const uint32_t bar0 = stg0 + C::STG;                // full[s] = bar0 + 8 s, empty[s] = bar0 + 8 (NST + s)
  const uint32_t ord0 = bar0 + 16 * C::NST;           // order[c] = ord0 + 8 c: "warpgroup c may start its mainloop"
  const int tid = threadIdx.x;
  if (tid == 0) {
    for (int s = 0; s < C::NST; ++s) {
      mbar_init(bar0 + 8 * s, 1);
      mbar_init(bar0 + 8 * (C::NST + s), 4);           // the 4 warps of the consuming warpgroup
    }
    mbar_init(ord0, 1);
    mbar_init(ord0 + 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int wid = (int)blockIdx.x, nwid = (int)gridDim.x;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 0) {
      prefetch_map(&amap);
      prefetch_map(&bmap);
      int s = 0;
      uint32_t ph = 0;
      int it = 0;
#pragma unroll 1
      for (int t = wid; t < p.nwork; t += nwid) {
        int tm, tn;
        work_coords(p, t, tm, tn);
#pragma unroll 1
        for (int kb = 0; kb < p.ks; ++kb, ++it) {
          if (it >= C::NST) mbar_wait(bar0 + 8 * (C::NST + s), ph ^ 1u);
          const uint32_t st = sbase + s * C::STAGE;
          mbar_expect_tx(bar0 + 8 * s, C::STAGE);
          tma_2d(st + C::AB, &bmap, kb * 64, tn * BN, bar0 + 8 * s);
          tma_2d(st, &amap, kb * 64, tm * PBM, bar0 + 8 * s);
          if (++s == C::NST) { s = 0; ph ^= 1u; }
        }
      }
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
    const int cw = wg - 1;
    const int lt = tid & 127, lane = tid & 31;
    const uint32_t stg = stg0 + cw * C::SUBS * 8192;
    bool pending = false;
    uint32_t oph = 0;                                    // parity of this warpgroup's next order wait
    float acc0[BN / 2], acc1[BN / 2];
#pragma unroll 1
    for (int j = cw; wid + j * nwid < p.nwork; j += 2) {
      const int t = wid + j * nwid;
      int tm, tn;
      work_coords(p, t, tm, tn);
      if (j > 0) { mbar_wait(ord0 + 8 * cw, oph); oph ^= 1u; }
      int prev = -1;
      int g = j * p.ks;
#pragma unroll 1
      for (int kb = 0; kb < p.ks; ++kb, ++g) {
        const int s = g % C::NST;
        const uint32_t ph = (uint32_t)((g / C::NST) & 1);
        mbar_wait(bar0 + 8 * s, ph);
        const uint32_t st = sbase + s * C::STAGE;
        const uint64_t da0 = make_desc(st);
        const uint64_t da1 = make_desc(st + 8192);
        const uint64_t db = make_desc(st + C::AB);
        wg_fence();
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          wgmma_ss<BN>(acc0, da0 + 2 * q, db + 2 * q, (kb | q) ? 1u : 0u);
          wgmma_ss<BN>(acc1, da1 + 2 * q, db + 2 * q, (kb | q) ? 1u : 0u);
        }
        wg_commit();
        wg_wait<1>();
        if (prev >= 0 && lane == 0) mbar_arrive(bar0 + 8 * (C::NST + prev));
        prev = s;
      }
      if (lt == 0) mbar_arrive(ord0 + 8 * (cw ^ 1));      // the other warpgroup may start its mainloop
      wg_wait<0>();
      if (lane == 0) mbar_arrive(bar0 + 8 * (C::NST + prev));
      const int row0 = tm * PBM;
      epi_slab<BN>(acc0, row0, tn * BN, p.N, lt, stg, &ymap, pending, 1 + cw);
      epi_slab<BN>(acc1, row0 + 64, tn * BN, p.N, lt, stg, &ymap, pending, 1 + cw);
    }
    if (lt == 0 && pending) bulk_wait0();
  }
}

template __global__ void gemm_p<192>(const GP, const __grid_constant__ CUtensorMap, const __grid_constant__ CUtensorMap, const __grid_constant__ CUtensorMap);
template __global__ void gemm_p<128>(const GP, const __grid_constant__ CUtensorMap, const __grid_constant__ CUtensorMap, const __grid_constant__ CUtensorMap);

static CUtensorMap make_map(const void* base, uint64_t rows, uint64_t cols, uint64_t ld, int box_cols, int box_rows) {
  static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&enc, cudaEnableDefault, &q);
    TORCH_CHECK(enc != nullptr, "cuTensorMapEncodeTiled unavailable");
  }
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)ld * 2};
  cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = enc(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, estr,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
  return m;
}

static bool g_setp[4] = {false, false, false, false};
template <int BN>
static void launchp(const GP& p, const CUtensorMap& am, const CUtensorMap& bm, const CUtensorMap& ym, int grid,
                    cudaStream_t st, int slot) {
  using C = PCfg<BN>;
  if (!g_setp[slot]) {
    cudaFuncSetAttribute(gemm_p<BN>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
    g_setp[slot] = true;
  }
  gemm_p<BN><<<grid, NTH, C::SMEM, st>>>(p, am, bm, ym);
  cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "pfp launch failed: ", cudaGetErrorString(e));
}
}  // namespace pfw

// pfp (ping-pong): y (bf16 [M, >= N]) = x @ w^T with 128-row tiles owned by one warpgroup each
void gemmp(torch::Tensor x, torch::Tensor w, torch::Tensor y, int64_t bn, int64_t grid, int64_t gm) {
  TORCH_CHECK(x.dtype() == torch::kBFloat16 && w.dtype() == torch::kBFloat16 && y.dtype() == torch::kBFloat16);
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && y.stride(1) == 1, "layout");
  const int64_t M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(w.size(1) == K && K % 64 == 0 && N % 64 == 0 && y.size(0) == M && y.size(1) >= N, "shape");
  pfw::GP p;
  p.M = (int)M;
  p.N = (int)N;
  p.ks = (int)(K / 64);
  p.ntm = (int)((M + pfw::PBM - 1) / pfw::PBM);
  p.ntn = (int)((N + bn - 1) / bn);
  p.nwork = p.ntm * p.ntn;
  p.gm = (int)gm;
  p.ldo = (int)y.stride(0);
  const CUtensorMap am = pfw::make_map(x.data_ptr(), M, K, K, 64, pfw::PBM);
  const CUtensorMap bm = pfw::make_map(w.data_ptr(), N, K, K, 64, (int)bn);
  const CUtensorMap ym = pfw::make_map(y.data_ptr(), M, N, y.stride(0), 64, 64);
  auto st = at::cuda::getCurrentCUDAStream();
  const int g = (int)std::min<int64_t>(grid, p.nwork);
  if (bn == 192) pfw::launchp<192>(p, am, bm, ym, g, st, 0);
  else if (bn == 128) pfw::launchp<128>(p, am, bm, ym, g, st, 1);
  else TORCH_CHECK(false, "pfp: bn not built: ", bn);
}


// y (bf16 [M, >= N], row stride y.stride(0)) = x @ w^T; ss (fp32 [ceil(N/bn), M]) optional (numel 0 = off).
void gemm3(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor ss, int64_t bn,
           int64_t epi, int64_t cl, int64_t grid, int64_t gm, int64_t pdl) {
  TORCH_CHECK(x.dtype() == torch::kBFloat16 && w.dtype() == torch::kBFloat16 && y.dtype() == torch::kBFloat16);
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && y.stride(1) == 1, "layout");
  const int64_t M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(w.size(1) == K && K % 64 == 0 && N % 64 == 0 && y.size(0) == M && y.size(1) >= N, "shape");
  pfg3cpept13456::GP p;
  p.M = (int)M;
  p.N = (int)N;
  p.ks = (int)(K / 64);
  p.ntm = (int)((M + 127) / 128);
  p.ntn = (int)((N + bn - 1) / bn);
  p.npm = cl == 2 ? (p.ntm + 1) / 2 : p.ntm;
  p.nwork = p.npm * p.ntn;
  p.gm = (int)gm;
  p.ldo = (int)y.stride(0);
  p.pdl = (int)pdl;
  p.out = (__nv_bfloat16*)y.data_ptr();
  TORCH_CHECK(ss.numel() == 0, "pfg3cpept13456 (ept build): ss output not compiled in");
  p.ss = nullptr;
  const CUtensorMap am = pfg3cpept13456::make_map(x.data_ptr(), M, K, K, 64, 128);
  const CUtensorMap bm = pfg3cpept13456::make_map(w.data_ptr(), N, K, K, 64, (int)(bn / cl));
  const CUtensorMap ym = pfg3cpept13456::make_map(y.data_ptr(), M, N, y.stride(0), 64, 64);
  auto st = at::cuda::getCurrentCUDAStream();
  const int g = (int)(cl * std::min<int64_t>(grid / cl, p.nwork));
  const int64_t key = bn * 1000 + epi * 100 + cl;
  switch (key) {
    case 128101: pfg3cpept13456::launch<128, 1, 1>(p, am, bm, ym, g, st, 0); break;
    case 192101: pfg3cpept13456::launch<192, 1, 1>(p, am, bm, ym, g, st, 1); break;
    case 256101: pfg3cpept13456::launch<256, 1, 1>(p, am, bm, ym, g, st, 2); break;

    default: TORCH_CHECK(false, "pfg3cpept13456: variant not built: bn ", bn, " epi ", epi, " cl ", cl);
  }
}
"""

_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        import hashlib
        h = hashlib.sha256(CUDA_SRC.encode()).hexdigest()[:12]
        _EXT = load_inline(
            name="pf_gemm_" + h,
            cpp_sources=("void gemm3(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor ss, "
                         "int64_t bn, int64_t epi, int64_t cl, int64_t grid, "
                         "int64_t gm, int64_t pdl);\n"
                         "void gemmp(torch::Tensor x, torch::Tensor w, torch::Tensor y, int64_t bn, "
                         "int64_t grid, int64_t gm);\n"),
            cuda_sources=CUDA_SRC, functions=["gemm3", "gemmp"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a",
                               "--expt-relaxed-constexpr"],
            extra_cflags=["-O3", "-std=c++20"])
    return _EXT


_E = {}


def _empty(dev, dt):
    k = (dev, dt)
    if k not in _E:
        _E[k] = torch.empty(0, dtype=dt, device=dev)
    return _E[k]


def gemm(x, w, bn=192, epi=1, cl=1, grid=132, gm=8, y=None, ss=None, pdl=0):
    """y[M, N] = x @ w^T (bf16, fp32 accumulation). ss: fp32 [ceil(N / bn), M] partial row sums of squares."""
    M, N = x.shape[0], w.shape[0]
    if y is None:
        y = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    ext().gemm3(x, w, y, ss if ss is not None else _empty(x.device, torch.float32), bn, epi, cl, grid, gm, pdl)
    return y


def gemmp(x, w, bn=192, grid=132, gm=8, y=None):
    """pfp: y[M, N] = x @ w^T (bf16, fp32 accumulation), ping-pong: one warpgroup per 128 x BN tile, alternating."""
    M, N = x.shape[0], w.shape[0]
    if y is None:
        y = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    ext().gemmp(x, w, y, bn, grid, gm)
    return y


NK = {"qkv": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096)}
WKEY = {"qkv": "qkv_gate", "o": "o", "pooler": "pooler", "unpooler": "unpooler"}


def _bucket(M):
    """Shape class (a function of M alone) of the per-projection configs in CFG. Each config was measured against
    cuBLAS at M = 753 / 3012 / 16384, the problem's listed token counts:
    "small" = exactly 6 m-tiles of 128 rows (641..768: with 5 or 8 m-tiles cuBLAS measured faster, so those and
    all other small M stay on cuBLAS), "medium" = 1025..8064 rows, "large" = >= 8065 rows; None -> cuBLAS
    (F.linear, SGLang's own call). Checked in the layer at T = 600 .. 8192 (pf6-integ nearby A/B)."""
    t = (M + 127) // 128
    if t == 6:
        return "small"
    if 9 <= t < 64:
        return "medium"
    return "large" if t >= 64 else None


def config(name, M):
    b = _bucket(M)
    return CFG.get(f"{name}@{b}", ["cublas"]) if b is not None else ["cublas"]


def prep(weights):
    dev = weights["o"].device
    st = {"w": {n: weights[WKEY[n]].contiguous() for n in NK},
          "ss_parts": {}, "grid": torch.cuda.get_device_properties(dev).multi_processor_count}
    ext()
    return st


def _run(name, x, st, ss=False, y=None, ssbuf=None, pdl=0):
    w = st["w"][name]
    M, N = x.shape[0], w.shape[0]
    c = config(name, M)
    if c[0] == "pfg" and len(c) > 6 and M < c[6]:   # cpm_dense up: optional per-config minimum M
        c = ["cublas"]
    if c[0] == "cublas" and not ss:
        return F.linear(x, w) if y is None else torch.mm(x, w.t(), out=y)
    bn, epi, cl, gm = (c[1], c[2], c[3], c[4]) if c[0] == "pfg" else (192, 1, 1, 8)
    if y is None:
        y = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    if ss and ssbuf is None:
        ssbuf = torch.empty(((N + bn - 1) // bn, M), dtype=torch.float32, device=x.device)
    grid = st["grid"] + (c[5] if c[0] == "pfg" and len(c) > 5 else 0)   # cpm_dense up: optional per-config grid delta
    gemm(x, w, bn=bn, epi=epi, cl=cl, gm=gm, grid=grid, y=y, ss=ssbuf if ss else None, pdl=pdl)
    if ss:
        st["ss_parts"][(name, M)] = ssbuf.shape[0]
        return y, ssbuf
    return y


def qkv(x, st, **kw):
    return _run("qkv", x, st, **kw)


def o(x, st, **kw):
    return _run("o", x, st, **kw)


def pooler(h, st, **kw):
    return _run("pooler", h, st, **kw)


def unpooler(y, st, **kw):
    return _run("unpooler", y, st, **kw)

pf_gemm = types.SimpleNamespace(ext=ext, _empty=_empty, gemm=gemm, gemmp=gemmp, _bucket=_bucket, config=config, prep=prep, _run=_run, qkv=qkv, o=o, pooler=pooler, unpooler=unpooler)


# ====================================================================================================
# [pf-integ append] pfg_adapt: pfg_stage.py  pf-integ adapter (single-file builds only): pf_gemm (lane pf-gemm) as pf_layer's o-proj and unpooler stages.
# ====================================================================================================

_pfi_layer_prepare = prepare  # noqa: F821  (the base's prepare, captured before the override below)


def prepare(weights):
    st = _pfi_layer_prepare(weights)
    st["pfg"] = pf_gemm.prep(weights)  # noqa: F821
    return st


def pfi_oproj(o_in, st):
    return pf_gemm.o(o_in, st["pfg"])  # noqa: F821


def pfi_unpooler(y, st):
    if y.shape[0] <= 8:
        return stage_unpooler(y, st)  # noqa: F821
    return pf_gemm.unpooler(y, st["pfg"])  # noqa: F821

pfg_adapt = types.SimpleNamespace(prepare=prepare, pfi_oproj=pfi_oproj, pfi_unpooler=pfi_unpooler)


# ====================================================================================================
# [pf-integ append] pf_moe: pf_moe_g29.py  pf_moe pf7g29 (pf lead, 2026-10-26) = pf7g24 (7002a7fa) + pf7-moeS s6c (kind 5) + pf7-moeM m9 (kind 6); 3-way merge, regions disjoint.
# ====================================================================================================


D = 4096
NLOC = 32
# (pair P, lane L) -> bit positions of (m, e0, e1, sign) inside the 32-bit word (P = A register 0..3)
POS = {
    (0, 0): (6, 7, 8, 15), (0, 1): (22, 23, 24, 31),
    (1, 0): (28, 29, 30, 5), (1, 1): (12, 13, 14, 21),
    (2, 0): (25, 26, 27, 2), (2, 1): (9, 10, 11, 18),
    (3, 0): (3, 4, 0, 1), (3, 1): (19, 20, 16, 17),
}
E5_BIAS = 16          # E5 = e + 16 for scale = (1 + m/8) * 2^e, e in [-9, 8]
# Schedule cost model (pod timings at T=753, routing from random reference.py-style weights, H200 at the 700 W cap).
# It only orders and sizes the expert work list; every local route is computed whatever these numbers are.
# Entries: ns per k64 stage of a 256-row
# tile for piece sizes 128, 96, 64, 32, 16, then ns per tile; w13 then w2; then the stream-K wave limit. The per-stage
# time is ~350-420 ns of dequant + issue (paid by every tile whatever its N) plus ~3 ns per route.
COST = [617, 524, 496, 449, 528, 480, 1630, 1780, 970, 10, 3500, 830, 739, 589, 503, 489, 659, 546, 1200, 1200, 1200, 1200, 1200, 1200, 1000, 4, 0, 1080]   # pf4-k5s wt: sc13[6] ot13[6] sc2[6] ot2[6] skw wtmin ws gpm (ns)
NS = (64, 96, 128)   # wgmma shapes (N = 16, 32 run on mma.sync)


def _wgmma_src(n):
    nacc = n // 2
    regs = ", ".join(f"%{i}" for i in range(nacc))
    a0 = nacc
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nacc))
    return (
        f"template <> __device__ __forceinline__ void wgmma<{n}>(float* d, const uint32_t* a, uint64_t desc) {{\n"
        f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{a0 + 5}, 0;\\n"\n'
        f'    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, '
        f'{{%{a0}, %{a0 + 1}, %{a0 + 2}, %{a0 + 3}}}, %{a0 + 4}, p, 1, 1, 0;\\n}}\\n"\n'
        f"    : {outs}\n"
        f'    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));\n'
        f"}}\n")


_pf_moe__CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>

namespace pf8s_k5sxwtApls {

constexpr int KD = 4096;
constexpr int NKB = 64;            // k64 stages
constexpr int WCH = 10240;         // weight bytes per (256-row m-block, k64): 4 m64 tiles x 2560 (SF2 pairs)
constexpr int TB = 2560;           // per m64 tile per k64: fp4 [128 thr][16 B] + bf16x2 scale pairs [32 (wq,g)][16 B]
constexpr int NTH = 384;
constexpr int BN = 128;            // max piece size (routes)
constexpr int SLOT = BN * 256;     // fp32 partial slot per CTA (N <= 128 accumulators x 256 consumer threads)
constexpr int TWOFF = 2048;        // tiny tiles: the 2 weight chunks follow the 16-row activation tile in the stage
constexpr int PFD = PF_PFD;        // weight L2 prefetch distance (k-stages ahead of the TMA load)
constexpr int MAXIT = 1200;        // work-list capacity per CTA (data-parallel waves + stream-K tail items)
constexpr int MAXL = 64;           // pf4-k5s pl: prebuilt work-list capacity per CTA (route_k traps beyond it)
constexpr int WLR = 4 + 5 * MAXL;  // pf4-k5s pl: ints per (GEMM, CTA) record: (nwl, skpf, 0, 0), MAXL pinfo int4, MAXL items
constexpr int MAXG1 = 160;         // pf4-k5s pl: route_k's shared copy of seg (G + 1 <= MAXG1)
constexpr int MAXP = 160;          // pf4-k5s pls: route_k's shared piece-table copy (NP <= npmax = 136 at T <= 1536)

struct Cfg {
  static constexpr int XB = BN * 128;                 // activation tile per stage (SW128, BN rows x 128 B)
  static constexpr int STAGE = XB + WCH;
  static constexpr int NST = 5;
  static constexpr int STG = BN * 528;                // epilogue staging: BN rows x (256 + 8) bf16
  static constexpr int RED = 8 * BN * 4;             // w2 epilogue: per-warp column partials of the sum of squares
  static constexpr int SMEM = NST * STAGE + STG + 2 * NST * 8 + 64 + RED + 1024;
};

struct GP {
  const uint8_t* W;
  const float* gs;
  const __nv_bfloat16* X;
  const int* rows;           // MODE 0: token per padded position (-1 = pad)
  const int4* pinfo;         // per piece: (expert, first position, N, 0)
  const int2* seg;           // per CTA: segment start (tile, k-stage); seg[G] = (NT, 0)
  float* part;               // [G][SLOT] fp32 partial accumulators (stream-K)
  int* flags;                // [G] partial-ready flags (zeroed by route_k)
  const int* kdp;            // from route_k: data-parallel waves K, small tiles n2, tiles NT, large pieces P1
  __nv_bfloat16* out;
  float* ss;                 // MODE 1: per padded route, sum over outputs of (y * (1 + w))^2 (atomic)
  const float* postw;        // MODE 1: 1 + post_expert_norm (fp32 [4096])
  int* cnt13;                // per piece: completed w13 tiles (zeroed by route_k; MODE 0 adds, MODE 1 waits)
  int* cnt2e;                // c6q4 cg: MODE 1: per-expert finished w2 tiles (combine gate), else nullptr
  int MB;
  int pdlw;                  // 1: griddepcontrol.wait before reading any input (PDL launch after a producer kernel)
  int gate;                  // MODE 1: wait per piece on cnt13 (PDL launch after w13, no grid-wide wait)
  int xtma;                  // MODE 0: activations = route-sorted xs (TMA boxes at pos0) instead of row gathers
  uint32_t k16;              // = 16 (runtime: keeps the mma.sync paths' scale shift-add on the FMA pipe, IMAD)
  const int* wlg;            // pf4-k5s pl: this GEMM's [G][WLR] prebuilt work-list records (route_k)
};

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ uint32_t mbar_try(uint32_t bar, uint32_t ph) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(ph) : "memory");
  return ok;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t ph) {
  if (mbar_try(bar, ph)) return;
  while (!mbar_try(bar, ph)) {
  }
}
__device__ __forceinline__ bool elect1() {   // c6u1 u5: elect.sync one lane of the converged warp
  uint32_t pr;
  asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\nselp.u32 %0, 1, 0, P;\n}\n" : "=r"(pr));
  return pr != 0;
}
// c6p5 ps: producer slot wait with a try_wait suspend-time hint
__device__ __forceinline__ void mbar_wait_s(uint32_t bar, uint32_t ph) {
  uint32_t ok;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(ph), "r"(0x989680u) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, uint32_t srcsz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(srcsz) : "memory");
}
__device__ __forceinline__ void cp_async_arrive_noinc(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void stsm4t(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void stsm2t(uint32_t addr, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
               :: "r"(addr), "r"(r0), "r"(r1) : "memory");
}
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *(uint32_t*)&h;
}
__device__ __forceinline__ float tanh_fast(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void bar_cons() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
// s5 sig: w13 tile-completion handoff consumers (256, bar.arrive: no wait) -> producer warp 1 (32, bar.sync)
__device__ __forceinline__ void bar_sig_arrive(int id) { asm volatile("bar.arrive %0, 288;" :: "r"(id) : "memory"); }
__device__ __forceinline__ void bar_sig_sync(int id) { asm volatile("bar.sync %0, 288;" :: "r"(id) : "memory"); }
__device__ __forceinline__ int cta_id() {   // re-read at the point of use (keeps it out of the k-loop's registers)
  int v;
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(v));
  return v;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_release(int* p, int v) {
  asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

// K-major, 128B-swizzled B tile: rows of 128 B, 8-row atoms 1024 B apart.
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {
  uint64_t d = (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

template <int N> __device__ __forceinline__ void wgmma(float* d, const uint32_t* a, uint64_t desc);
WGMMA_DEFS

// s5 sfp: bf16x2 {lo, lo} / {hi, hi} of a scale pair word (row g, row g + 8): ptxas folds these moves into the
// HMUL2's .H0_H0 / .H1_H1 operand selectors (no instruction).
__device__ __forceinline__ uint32_t bc_lo(uint32_t v) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\nmov.b32 %0, {l, l};\n}" : "=r"(d) : "r"(v));
  return d;
}
__device__ __forceinline__ uint32_t bc_hi(uint32_t v) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\nmov.b32 %0, {h, h};\n}" : "=r"(d) : "r"(v));
  return d;
}

// 8 E2M1 codes -> 4 bf16x2 A registers (e2m1 * 2^-126 exact), then x block scale (bf16x2 pair, exact).
__device__ __forceinline__ void dq(uint32_t w, uint32_t pg, uint32_t pg8, uint32_t* a) {
  const uint32_t M = 0x81C081C0u;
  const uint32_t r0 = w & M;
  const uint32_t r1 = __funnelshift_l(w, w, 10) & M;
  const uint32_t r2 = __funnelshift_l(w, w, 13) & M;
  const uint32_t r3 = ((w & 0x001B001Bu) * 0x4108u) & M;
  a[0] = hmul2(r0, pg);
  a[1] = hmul2(r1, pg8);
  a[2] = hmul2(r2, pg);
  a[3] = hmul2(r3, pg8);
}

// p2k2: a per-thread smem offset that NVVM may not re-associate with the per-stage base (keeps the stage base
// warp-uniform: one IADD3 with the uniform base per distinct offset, instead of MOV + IMAD + LEA chains per stage)
__device__ __forceinline__ uint32_t p2k2_inv(uint32_t v) {
  uint32_t r;
  asm("mov.b32 %0, %1;" : "=r"(r) : "r"(v));
  return r;
}

// One tile part (piece of N <= 128 routes starting at position pos0, m-block of 256 rows, k-stages [ks, ke)) on the
// two consumer WGs: K loop, then (ks > 0) partial write + flag, or (ks == 0) fixup of the later parts + epilogue.
// MS = true (small pieces, N <= 32): per-warp mma.sync m16n8k16 instead of wgmma. The dequantized weight registers
// are exactly mma.sync's A fragment (= the wgmma RS per-warp fragment), the routes come in by ldmatrix from the same
// SW128 tile, and the accumulators land in the wgmma layout, so the epilogue is shared. No wgmma pipeline: the
// dequant does not contend with in-flight RS HGMMAs, which dominates small-N tiles.
// Q = m64 tiles per consumer WG: 2 (256-row tile) or 4 (tiny 512-row tile of a <= 16-route piece: each WG dequantizes
// a whole 256-row m-block per stage, twice the independent work per warp; the stage holds 2 weight chunks at TWOFF).
template <int MODE, int N, bool MS, int Q, bool HALF = false>
__device__ __forceinline__ void consume_tile(const GP& p, uint8_t* sm, uint32_t sbase, uint32_t bar0, int cw, int tid,
                                             int pos0, int mb, int e, int ks, int ke, int& s, uint32_t& ph, int na,
                                             uint32_t skpa_) {   // cpm_k5 skP: smem flag address (0 = off)
  using C = Cfg;
  static_assert(Q == 2 || (Q == 4 && MS && N == 16), "tiny tiles: N = 16 on mma.sync");
  constexpr int FPT = 64 * Q;           // MODE 0: intermediate features per tile (gate / up rows interleaved)
  constexpr int OPT = 128 * Q;          // MODE 1: outputs per tile
  const int ct = tid - 128;
  const int lt = tid & 127;
  const int wq = lt >> 5, lane = lt & 31, g = lane >> 2, t4 = lane & 3;
  float acc[Q][N / 2];
  const float sc = __ldg(p.gs + e);     // issued at tile start: off the epilogue's critical path
#pragma unroll
  for (int q = 0; q < Q; ++q)
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[q][i] = 0.f;
  if constexpr (MS) {
    const int rr = (lane & 7) + ((lane >> 4) << 3), ch = (lane >> 3) & 1;   // ldmatrix row (route) / k-chunk parity
    const bool half = N == 16 && HALF;   // tiny expert with <= 8 routes: the second n8 block is all padding (p2k2 hs:
    // HALF = (na <= 8) is chosen per piece at dispatch, so no per-stage predicate and no predicated-off HMMAs)
    // p2k2: loop-invariant per-thread offsets inside a stage (same addresses as S10): weights, scale pairs, and the
    // 4 swizzled ldmatrix row offsets (j = 0..3; route block g16 adds 2048, since (16 g16 + rr) & 7 == rr & 7)
    const uint32_t wo_ = p2k2_inv((Q == 4 ? TWOFF + cw * WCH : C::XB + (2 * cw) * TB) + lt * 16);
    const uint32_t so_ = p2k2_inv((Q == 4 ? TWOFF + cw * WCH : C::XB + (2 * cw) * TB) + 2048 + (wq * 8 + g) * 16);
    uint32_t lo_[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) lo_[j] = p2k2_inv((uint32_t)(rr * 128 + (((2 * j + ch) ^ (rr & 7)) << 4)));
    uint32_t xs = sbase + s * C::STAGE, fb = bar0 + 8 * s;   // p2k2 al: loop-carried stage / full-barrier addresses
#pragma unroll 1
    for (int kb = ks; kb < ke; ++kb) {
      mbar_wait(fb, ph);
      uint4 wv[Q], sp[Q];
#pragma unroll
      for (int q = 0; q < Q; ++q) {
        wv[q] = lds128(xs + wo_ + q * TB);
        sp[q] = lds128(xs + so_ + q * TB);   // scale pairs (row g, row g + 8), k16 j = 0..3
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t af[Q][4];
#pragma unroll
        for (int q = 0; q < Q; ++q) {
          const uint32_t w = j == 0 ? wv[q].x : j == 1 ? wv[q].y : j == 2 ? wv[q].z : wv[q].w;
          const uint32_t pv = j == 0 ? sp[q].x : j == 1 ? sp[q].y : j == 2 ? sp[q].z : sp[q].w;
          dq(w, bc_lo(pv), bc_hi(pv), af[q]);
        }
        uint32_t bfr[N / 16][4];
#pragma unroll
        for (int g16 = 0; g16 < N / 16; ++g16) {
          ldsm4(xs + lo_[j] + 2048u * g16, bfr[g16]);   // p2k2: = S10's address (r = 16 g16 + rr)
        }
#pragma unroll
        for (int q = 0; q < Q; ++q)
#pragma unroll
          for (int nb = 0; nb < N / 8; ++nb)
            if (nb == 0 || !half)
              mma16816(&acc[q][4 * nb], af[q], bfr[nb >> 1][2 * (nb & 1)], bfr[nb >> 1][2 * (nb & 1) + 1]);
      }
      if (lane == 0) mbar_arrive(fb + 8 * C::NST);   // this warp's reads of the stage are complete (p2k2 al: = bar0 + 8 (NST + s))
      if (++s == C::NST) { s = 0; ph ^= 1u; xs -= (C::NST - 1) * C::STAGE; fb -= 8 * (C::NST - 1); }
      else { xs += C::STAGE; fb += 8; }
    }
  } else if constexpr (Q == 2) {
  uint32_t a[4][2][4];   // c6p6 wd2: 4 A buffers (fixed per j), wait_group<2>
  uint32_t pe = 0u;   // p2k2 al: the previous stage's empty barrier (0 = none yet; = bar0 + 8 (NST + prev))
  const uint32_t wo_ = p2k2_inv(C::XB + (2 * cw) * TB + lt * 16);   // p2k2: loop-invariant per-thread offsets
  const uint32_t so_ = p2k2_inv(C::XB + (2 * cw) * TB + 2048 + (wq * 8 + g) * 16);
  uint32_t xs = sbase + s * C::STAGE, fb = bar0 + 8 * s;   // p2k2 al: loop-carried stage / full-barrier addresses
#pragma unroll 1
  for (int kb = ks; kb < ke; ++kb) {
    mbar_wait(fb, ph);
    uint4 wv[2], sp[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      wv[q] = lds128(xs + wo_ + q * TB);
      sp[q] = lds128(xs + so_ + q * TB);   // scale pairs (row g, row g + 8), k16 j = 0..3
    }
    const uint64_t d0 = make_desc(xs);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const uint32_t w = j == 0 ? wv[q].x : j == 1 ? wv[q].y : j == 2 ? wv[q].z : wv[q].w;
        const uint32_t pv = j == 0 ? sp[q].x : j == 1 ? sp[q].y : j == 2 ? sp[q].z : sp[q].w;
        dq(w, bc_lo(pv), bc_hi(pv), a[j][q]);
      }
      wg_fence();
      wgmma<N>(acc[0], a[j][0], d0 + 2 * j);
      wgmma<N>(acc[1], a[j][1], d0 + 2 * j);
      wg_commit();
      wg_wait<2>();
      if (j == 1 && pe != 0u && lane == 0) mbar_arrive(pe);
    }
    pe = fb + 8 * C::NST;
    if (++s == C::NST) { s = 0; ph ^= 1u; xs -= (C::NST - 1) * C::STAGE; fb -= 8 * (C::NST - 1); }
    else { xs += C::STAGE; fb += 8; }
  }
  wg_wait<0>();
  if (lane == 0) mbar_arrive(pe);
  }

  const int b = cta_id();
  if (ks > 0) {
    // ---------------- later part of a split tile: fp32 partial -> slot b, then the flag (release)
    float4* dst = (float4*)(p.part + (size_t)b * SLOT);
#pragma unroll
    for (int q = 0; q < Q; ++q)
#pragma unroll
      for (int m = 0; m < N / 8; ++m)
        __stcg(dst + (q * (N / 8) + m) * 256 + ct,
               make_float4(acc[q][4 * m], acc[q][4 * m + 1], acc[q][4 * m + 2], acc[q][4 * m + 3]));
    bar_cons();
    if (ct == 0) st_release(p.flags + b, 1);   // c6s3 fen: bar_cons + gpu-scope release (cumulative), no extra fence.sc
    return;
  }
  if (ke < NKB) {
    // ---------------- first part of a split tile: add the later parts (CTAs b+1, ... that start inside tile t)
    const int t = p.seg[b + 1].x;   // linear position of this CTA's last (split) tile
    uint32_t skv_ = 0u;   // cpm_k5 skP: the TMA lane staged the single later part's partial into the ring
    if (skpa_ != 0u) asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(skv_) : "r"(skpa_) : "memory");
    if (skv_ != 0u) {
      constexpr int R_ = Q * (N / 8), NCH_ = (R_ + 5) / 6;
#pragma unroll
      for (int v_ = 0; v_ < NCH_; ++v_) {
        mbar_wait(bar0 + 8 * s, ph);
        const uint32_t cb_ = sbase + s * C::STAGE + (uint32_t)ct * 16u;
#pragma unroll
        for (int rr_ = 0; rr_ < 6; ++rr_) {
          const int r_ = 6 * v_ + rr_;
          if (r_ < R_) {
            const uint4 u_ = lds128(cb_ + (uint32_t)rr_ * 4096u);
            const int q_ = r_ / (N / 8), m_ = r_ % (N / 8);
            acc[q_][4 * m_] += __uint_as_float(u_.x);
            acc[q_][4 * m_ + 1] += __uint_as_float(u_.y);
            acc[q_][4 * m_ + 2] += __uint_as_float(u_.z);
            acc[q_][4 * m_ + 3] += __uint_as_float(u_.w);
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(bar0 + 8 * (C::NST + s));   // this warp's reads of the chunk are complete
        if (++s == C::NST) { s = 0; ph ^= 1u; }
      }
    } else {
#pragma unroll 1
    for (int sp = b + 1;; ++sp) {
      const int2 st0 = p.seg[sp], st1 = p.seg[sp + 1];
      if (st0.x != t) break;                                   // (defensive) sp does not start inside tile t
      if (!(st0.x == st1.x && st0.y == st1.y)) {               // empty segments write nothing
        if (ct == 0) {
          while (ld_acquire(p.flags + sp) == 0) {
          }
        }
        bar_cons();
        const float4* src = (const float4*)(p.part + (size_t)sp * SLOT);
#pragma unroll
        for (int m0 = 0; m0 < N / 8; m0 += 4) {          // 8 loads in flight per group: bounded registers
          float4 v[Q][4];
#pragma unroll
          for (int q = 0; q < Q; ++q)
#pragma unroll
            for (int mm = 0; mm < 4; ++mm)
              if (m0 + mm < N / 8) v[q][mm] = __ldcg(src + (q * (N / 8) + m0 + mm) * 256 + ct);
#pragma unroll
          for (int q = 0; q < Q; ++q)
#pragma unroll
            for (int mm = 0; mm < 4; ++mm)
              if (m0 + mm < N / 8) {
                acc[q][4 * (m0 + mm)] += v[q][mm].x;
                acc[q][4 * (m0 + mm) + 1] += v[q][mm].y;
                acc[q][4 * (m0 + mm) + 2] += v[q][mm].z;
                acc[q][4 * (m0 + mm) + 3] += v[q][mm].w;
              }
          asm volatile("" ::: "memory");
        }
      }
      if (st1.x != t) break;                                   // sp ends after tile t: no further parts
    }
    }   // cpm_k5 skP
  }

  // ---------------- epilogue (N valid columns; pad rows inside a piece are never read downstream)
  // Staging via stmatrix.trans: thread (g, t4) holds (row g, routes 8 jj + 2 t4, +1) of each 8x8 block, which the
  // transposed store writes as smem rows = routes, 8 features (16 B) per row: one STSM.x4 per 4 route chunks.
  __nv_bfloat16* stg = (__nv_bfloat16*)(sm + C::NST * C::STAGE);
  const uint32_t stg_s = sbase + C::NST * C::STAGE;
  bar_cons();
  if (MODE == 0) {
    const float hs = 0.5f * sc;
#pragma unroll
    for (int q = 0; q < Q; ++q) {
      const int fb = 32 * (Q * cw + q) + 8 * wq;   // 8 features of this warp's m16 slab (gate rows g, up rows g + 8)
#pragma unroll
      for (int i = 0; i < (N + 16) / 32; ++i) {
        uint32_t r[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int jj = 4 * i + k;
          if (jj < N / 8) {
            // silu(g) * u with g = acc * sc: h = g / 2, silu(g) = h * (1 + tanh(h))
            const float h0 = acc[q][4 * jj] * hs, h1 = acc[q][4 * jj + 1] * hs;
            const float s0 = fmaf(h0, tanh_fast(h0), h0) * acc[q][4 * jj + 2] * sc;
            const float s1 = fmaf(h1, tanh_fast(h1), h1) * acc[q][4 * jj + 3] * sc;
            r[k] = pack_bf2(s0, s1);
          } else {
            r[k] = 0u;
          }
        }
        const int n = 8 * (4 * i + (lane >> 3)) + (lane & 7);
        if (4 * i + 4 <= N / 8) stsm4t(stg_s + (uint32_t)(n * (FPT + 8) + fb) * 2u, r[0], r[1], r[2], r[3]);
        else stsm2t(stg_s + (uint32_t)((n & 15) + 32 * i) * (2u * (FPT + 8)) + (uint32_t)fb * 2u, r[0], r[1]);
      }
    }
    bar_cons();
#pragma unroll 1
    for (int idx = ct; idx < N * (FPT / 8); idx += 256) {
      const int row = idx / (FPT / 8), ch = idx % (FPT / 8);
      const uint4 v = *(const uint4*)(stg + row * (FPT + 8) + ch * 8);
      *(uint4*)(p.out + (size_t)(pos0 + row) * KD + 128 * mb + ch * 8) = v;
    }
  } else {
#pragma unroll
    for (int q = 0; q < Q; ++q) {
#pragma unroll
      for (int hi = 0; hi < 2; ++hi) {
        const int ob = 64 * (Q * cw + q) + 16 * wq + 8 * hi;
#pragma unroll
        for (int i = 0; i < (N + 16) / 32; ++i) {
          uint32_t r[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int jj = 4 * i + k;
            r[k] = jj < N / 8 ? pack_bf2(acc[q][4 * jj + 2 * hi] * sc, acc[q][4 * jj + 2 * hi + 1] * sc) : 0u;
          }
          const int n = 8 * (4 * i + (lane >> 3)) + (lane & 7);
          if (4 * i + 4 <= N / 8) stsm4t(stg_s + (uint32_t)(n * (OPT + 8) + ob) * 2u, r[0], r[1], r[2], r[3]);
          else stsm2t(stg_s + (uint32_t)((n & 15) + 32 * i) * (2u * (OPT + 8)) + (uint32_t)ob * 2u, r[0], r[1]);
        }
      }
    }
    // Sum of squares is computed once per route from the stored BF16 row in combine.
    bar_cons();
#pragma unroll 1
    for (int idx = ct; idx < N * (OPT / 8); idx += 256) {
      const int row = idx / (OPT / 8), ch = idx % (OPT / 8);
      const uint4 v = *(const uint4*)(stg + row * (OPT + 8) + ch * 8);
      *(uint4*)(p.out + (size_t)(pos0 + row) * KD + 256 * mb + ch * 8) = v;
    }
    if (p.cnt2e != nullptr) {   // c6q4 cg: this w2 tile is stored -> count it for its expert (combine gate)
      bar_cons();
      if (ct == 0) red_release_add(p.cnt2e + e, 1);   // c6s3 fen: cumulative gpu-scope release
    }
  }
}

template <int MODE, bool XT>
__global__ void __launch_bounds__(NTH, 1) gemm_k(const GP p, const __grid_constant__ CUtensorMap xmap,
                                               const __grid_constant__ CUtensorMap xmap16) {
  // w2 (and w13 on route-sorted xs, XT): activation rows are contiguous in sorted order: one TMA tile per stage
  constexpr bool XTMA = XT;
  using C = Cfg;
  extern __shared__ uint8_t smraw[];
  uint8_t* sm = (uint8_t*)(((uintptr_t)smraw + 1023) & ~(uintptr_t)1023);
  const uint32_t sbase = (su32(smraw) + 1023u) & ~1023u;   // p2k2 as: == su32(sm) (the shared window is >= 1 KB aligned, as c6u1's producer sb_): a link-time constant, so ptxas does not re-derive it per stage (S2UR SR_CgaCtaId / SR_SWINHI + 10 uniform ops) once the loads use [R + UR + imm]
  const uint32_t bar0 = sbase + C::NST * C::STAGE + C::STG;
  const int tid = threadIdx.x;
  // this CTA's work list (built once by thread 0): (tile, k-stage begin, k-stage end) per item
  __shared__ int wl[MAXIT];   // item = tile << 13 | ks << 7 | ke (static smem: the dynamic ring uses ~226 KB)
  __shared__ int nwl;
  __shared__ int skpf;   // cpm_k5 skP: the head part's tile has exactly one non-empty later part
  __shared__ int4 wpf[MAXIT];   // s6c: pinfo of each work item (warp 0 fills it once; item loops read smem)
  pdl_launch();               // the dependent grid (w2 / combine) may launch now; it gets SMs as our CTAs exit
  if (tid < 32) {   // pf4-k5s pl: warp 0 loads this CTA's prebuilt work-list record (route_k) in ONE L2 round trip:
    // header + the first 32 (item, pinfo) slots, independent loads (slots >= nwl are never used)
    // (lane and CTA re-read by asm: keeps a 64-bit tid out of the item loops' live set, where ptxas would spill it)
    uint32_t ln_, cb_;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(ln_));
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(cb_));
    const char* rec = (const char*)p.wlg + (size_t)(cb_ * (uint32_t)(WLR * 4));
    const int4 h4 = __ldcg((const int4*)rec);
    const int4 f0 = __ldcg((const int4*)(rec + 16u + 16u * ln_));
    const int w0 = __ldcg((const int*)(rec + (uint32_t)(4 * (4 + 4 * MAXL)) + 4u * ln_));
    if (tid == 0) {
      for (int s = 0; s < C::NST; ++s) {
        mbar_init(bar0 + 8 * s, XTMA ? 1 : 129);
        mbar_init(bar0 + 8 * (C::NST + s), 8);
      }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    const int n = h4.x;
    if (tid < n) { wl[tid] = w0; wpf[tid] = f0; }
#pragma unroll 1
    for (int i = tid + 32; i < n; i += 32) { wl[i] = __ldcg((const int*)rec + 4 + 4 * MAXL + i); wpf[i] = __ldcg((const int4*)rec + 1 + i); }
    if (tid == 0) { nwl = n; skpf = h4.y; }
    __syncwarp();
  }
  __syncthreads();
  if (p.pdlw) pdl_wait();     // cp_seams3 k5pw: prologue (mbarrier init, route tables, work list, pinfo) before the
                              // wait; the previous kernel's output is read and global memory written only after it
  const int wg = tid >> 7;
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    const uint32_t sb_ = (su32(smraw) + 1023u) & ~1023u;   // c6u1: == sbase (1 KB-aligned window), no S2UR
    const uint32_t b0_ = sb_ + C::NST * C::STAGE + C::STG;   // == bar0
    const int lt = tid;
    const int c = lt & 7, r0 = lt >> 3;
    constexpr int RPT = BN / 16;
    const uint32_t dsw = (uint32_t)((c ^ (r0 & 7)) << 4);
    int s = 0, nsig = 0;
    uint32_t ph = 0;
#pragma unroll 1
    for (int it = 0; it < nwl; ++it) {
      const int w = wl[it];
      const int pi = w >> 18, mb = (w >> 13) & 31, ks = (w >> 7) & 63, ke = w & 127;
      const int4 pf = wpf[it];   // s6c (= pinfo[pi])
      const int e = pf.x, pos0 = pf.y, N = pf.z;
      const uint8_t* wsrc = p.W + (size_t)(e * p.MB + mb) * (size_t)(NKB * WCH);
      if (XTMA) {
        if (lt < 32) {   // c6u1 u5: the whole warp 0 runs the TMA lane. Item fields broadcast from lane 0 (warp-uniform for
                         // ptxas: uniform-datapath copy operands, no per-copy ELECT / R2UR waterfall); the issue operands
                         // are computed before the empty-slot wait; one elected lane issues. Same copies, same order.
          const int ku = __shfl_sync(0xffffffffu, ks, 0), keu = __shfl_sync(0xffffffffu, ke, 0);
          const int p0u = __shfl_sync(0xffffffffu, pos0, 0), Nu = __shfl_sync(0xffffffffu, N, 0);
          const uint8_t* wsu = (const uint8_t*)__shfl_sync(0xffffffffu, (unsigned long long)wsrc, 0);
          if (p.gate) {   // this piece's w13 tiles (32 m-blocks; tiny pieces: 16 m-block pairs) must be complete
            if (lt == 0) {
              const int need = Nu == 16 ? 16 : 32;
              if (ld_acquire(p.cnt13 + pi) < need) {
                while (ld_acquire(p.cnt13 + pi) < need) {
                  __nanosleep(64);
                }
              }
            }
            __syncwarp();
            fence_proxy_async_global();   // every lane (the elected issuer included), after lane 0's acquire
          }
#pragma unroll 1
          for (int kb = ku; kb < min(keu, ku + PFD); ++kb) if (lt == 0) prefetch_l2(wsu + (size_t)kb * WCH, WCH);
#pragma unroll 1
          for (int kb = ku; kb < keu; ++kb) {
            if (PFD > 0 && kb + PFD < keu && lt == 0) prefetch_l2(wsu + (size_t)(kb + PFD) * WCH, WCH);
            const uint32_t xs = sb_ + s * C::STAGE, fb_ = b0_ + 8 * s;
            const uint8_t* wk_ = wsu + (size_t)kb * WCH;
            const int kx_ = kb * 64;
            asm volatile("" :: "r"(xs), "r"(fb_), "l"(wk_), "r"(kx_));
            mbar_wait_s(b0_ + 8 * (C::NST + s), ph ^ 1u);
            if (elect1()) {
              if (Nu == 16) {   // tiny tile: 16 activation rows + the weight chunks of m-blocks mb, mb + 1
                mbar_expect_tx(fb_, 2 * WCH + 16 * 128);
                bulk_g2s(xs + TWOFF, wk_, WCH, fb_);
                bulk_g2s(xs + TWOFF + WCH, wk_ + (size_t)NKB * WCH, WCH, fb_);
                tma_2d(xs, &xmap16, kx_, p0u, fb_);
              } else {
                mbar_expect_tx(fb_, WCH + C::XB);
                bulk_g2s(xs + C::XB, wk_, WCH, fb_);
                tma_2d(xs, &xmap, kx_, p0u, fb_);
              }
            }
            __syncwarp();
            if (++s == C::NST) { s = 0; ph ^= 1u; }
          }
          if (ku == 0 && keu < NKB) {   // cpm_k5 skP: head part of a split tile (this CTA's last item)
            const int bq_ = cta_id();
            if (skpf) {   // exactly one non-empty later part (thread 0, prologue)
              if (lt == 0) {
                while (ld_acquire(p.flags + bq_ + 1) == 0) {
                }
              }
              __syncwarp();
              fence_proxy_async_global();   // every lane (the elected issuer included), after lane 0's acquire
              const int R_ = Nu == 16 ? 8 : Nu / 4;   // Q * N / 8 partial rows of 256 x 16 B
              const float* pp_ = p.part + (size_t)(bq_ + 1) * SLOT;
#pragma unroll 1
              for (int r0_ = 0; r0_ < R_; r0_ += 6) {
                const uint32_t by_ = (uint32_t)min(6, R_ - r0_) * 4096u;
                const uint32_t xs = sb_ + s * C::STAGE, fb_ = b0_ + 8 * s;
                mbar_wait_s(b0_ + 8 * (C::NST + s), ph ^ 1u);
                if (elect1()) {
                  mbar_expect_tx(fb_, by_);
                  bulk_g2s(xs, pp_ + (size_t)r0_ * 1024, by_, fb_);
                }
                __syncwarp();
                if (++s == C::NST) { s = 0; ph ^= 1u; }
              }
            }
          }
        } else if (MODE == 0 && (lt >> 5) == 1 && ks == 0) {
          // s5 sig: this w13 tile's completion count for the w2 gate, off the consumers' path. Rotating barriers 2..5:
          // the consumers may run up to 4 finished tiles ahead of this warp without reusing a pending barrier.
          bar_sig_sync(2 + (nsig & 3));
          ++nsig;
          if (lt == 32) {
            __threadfence();   // the tile's stores (all 256 consumer threads, ordered by the barrier) before the count
            red_release_add(p.cnt13 + pi, 1);
          }
        }
        continue;
      }
      const char* xb = (const char*)p.X + c * 16;
      uint32_t ro[RPT];
      uint32_t padm = 0, usem = 0;
#pragma unroll
      for (int i = 0; i < RPT; ++i) {
        const int r = r0 + 16 * i;
        int row = 0;
        if (r < N) {
          usem |= 1u << i;
          row = p.rows[pos0 + r];
          if (row < 0) { padm |= 1u << i; row = 0; }
        }
        ro[i] = (uint32_t)row * (uint32_t)(KD * 2);
      }
      if (lt == 0) {
#pragma unroll 1
        for (int kb = ks; kb < min(ke, ks + PFD); ++kb) prefetch_l2(wsrc + (size_t)kb * WCH, WCH);
      }
#pragma unroll 1
      for (int kb = ks; kb < ke; ++kb) {
        if (PFD > 0 && lt == 0 && kb + PFD < ke) prefetch_l2(wsrc + (size_t)(kb + PFD) * WCH, WCH);
        mbar_wait(bar0 + 8 * (C::NST + s), ph ^ 1u);
        const uint32_t xs = sbase + s * C::STAGE;
        if (lt == 0) {
          if (N == 16) {   // tiny tile: the weight chunks of m-blocks mb, mb + 1 after the 16-row activation tile
            mbar_expect_tx(bar0 + 8 * s, 2 * WCH);
            bulk_g2s(xs + TWOFF, wsrc + (size_t)kb * WCH, WCH, bar0 + 8 * s);
            bulk_g2s(xs + TWOFF + WCH, wsrc + (size_t)(NKB + kb) * WCH, WCH, bar0 + 8 * s);
          } else {
            mbar_expect_tx(bar0 + 8 * s, WCH);
            bulk_g2s(xs + C::XB, wsrc + (size_t)kb * WCH, WCH, bar0 + 8 * s);
          }
        }
#pragma unroll
        for (int i = 0; i < RPT; ++i)
          if ((usem >> i) & 1u)
            cp_async16(xs + (r0 + 16 * i) * 128 + dsw, xb + ro[i] + kb * 128, ((padm >> i) & 1u) ? 0u : 16u);
        cp_async_arrive_noinc(bar0 + 8 * s);
        if (++s == C::NST) { s = 0; ph ^= 1u; }
      }
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
    const int cw = wg - 1;
    int s = 0, nsig = 0;
    uint32_t ph = 0;
#pragma unroll 1
    for (int it = 0; it < nwl; ++it) {
      const int w = wl[it];
      const int pi = w >> 18, mb = (w >> 13) & 31, ks = (w >> 7) & 63, ke = w & 127;
      const int4 pf = wpf[it];   // s6c (= pinfo[pi])
      const int e = pf.x, pos0 = pf.y, N = pf.z, na = pf.w;
      switch (N >> 4) {   // menu of 5 piece sizes: more instantiations degrade ptxas's k-loop schedule
        case 1:   // p2k2 hs: tiny pieces split by na <= 8 (half: only the first n8 block carries routes)
          if (na <= 8) consume_tile<MODE, 16, true, 4, true>(p, sm, sbase, bar0, cw, tid, pos0, mb, e, ks, ke, s, ph, na, XTMA ? su32(&skpf) : 0u);
          else consume_tile<MODE, 16, true, 4, false>(p, sm, sbase, bar0, cw, tid, pos0, mb, e, ks, ke, s, ph, na, XTMA ? su32(&skpf) : 0u);
          break;
        case 2: consume_tile<MODE, 32, true, 2>(p, sm, sbase, bar0, cw, tid, pos0, mb, e, ks, ke, s, ph, na, XTMA ? su32(&skpf) : 0u); break;
        case 4: consume_tile<MODE, 64, false, 2>(p, sm, sbase, bar0, cw, tid, pos0, mb, e, ks, ke, s, ph, na, XTMA ? su32(&skpf) : 0u); break;
        case 6: consume_tile<MODE, 96, false, 2>(p, sm, sbase, bar0, cw, tid, pos0, mb, e, ks, ke, s, ph, na, XTMA ? su32(&skpf) : 0u); break;
        default: consume_tile<MODE, 128, false, 2>(p, sm, sbase, bar0, cw, tid, pos0, mb, e, ks, ke, s, ph, na, XTMA ? su32(&skpf) : 0u); break;
      }
      if (MODE == 0) {   // a finished w13 tile (the stage-0 part runs the epilogue): count it for its piece
        const int w2i = wl[it];
        if (((w2i >> 7) & 63) == 0) {
          if (XTMA) {     // s5 sig: producer warp 1 counts the tile after this barrier; no wait here
            bar_sig_arrive(2 + (nsig & 3));
            ++nsig;
          } else {
            bar_cons();     // all 256 consumer threads' stores of the tile are done
            if (tid == 128) {
              __threadfence();
              red_release_add(p.cnt13 + (w2i >> 18), 1);
            }
          }
        }
      }
    }
  }
}

// One CTA: sort the local routes into per-expert position ranges, split each expert into pieces from the menu
// {128, 96, 64, 32, 16}, order the pieces by size (largest first; the GEMM tiles are piece-major, m-block minor), and
// build both GEMMs' schedules: K data-parallel waves (tile k G + b, serpentine) and a stream-K tail that gives every CTA
// the same total modelled cost (water-filling over the waves' per-CTA costs; per tile 64 * sc[N] + ot, sc measured).
// Also zeroes the sum-of-squares buffer and the stream-K flags.
struct RouteArgs {
  const int* ids;
  const int* lstart;
  int n;
  int* rows;
  int* rpos;
  int4* pinfo;
  int2* seg13;
  int2* seg2;
  int* flags;     // [2 G] stream-K flags, then [2] data-parallel wave counts
  float* ss;
  int* cnt;       // [ncnt] per-piece w13 completion counters (zeroed here)
  int ncnt;
  int* cnt2e;    // c6q4 cg: [32] per-expert finished w2 tiles (zeroed here), then [32] need2 (written here)
  int* zpos;     // pf3b7 k5pz3: per route, the pad position whose row the prenorm zeroes with it (-1: none); may be null
  int G;
  int sc[2][6];   // modelled ns per k64 stage for piece sizes 128, 96, 64, 32, 16 (9..16 routes), 16 (<= 8 routes) (w13, w2)
  int ot[2];      // modelled ns per tile on top of the stages
  int skw;        // stream-K tail only when the schedule has <= skw waves (else pure data-parallel waves)
  int* wlg;       // pf4-k5s pl: [2][G][WLR] per-(GEMM, CTA) work-list records (written here, read by gemm_k)
  int ws;         // pf4-moe c6: w2 start-aware term (ns): w2 CTA lt is the lt-th to get an SM (PDL dispatch in
                  // blockIdx order as w13 CTAs exit), so its target end cost is lowered by ws * z(lt), z = the
                  // expected standard-normal order statistic of the w13 exit times (0 = off)
  int ot6[2][6];   // pf4-k5s wt: per-class per-tile overhead (ns) (replaces ot)
  int wtmin;       // pf4-k5s wt: w13 runs pure whole-tile waves when it has >= wtmin waves (0 = never)
  int gpm;         // pf4-k5s wt: w2 start-aware term from the predicted w13 exit curve, gain per mille (0 = off)
};
__device__ __forceinline__ int size_class(int n) { return n >= 128 ? 0 : n >= 96 ? 1 : n >= 64 ? 2 : n >= 32 ? 3 : 4; }
__device__ __forceinline__ int class_size(int c) { return c == 0 ? 128 : c == 1 ? 96 : c == 2 ? 64 : c == 3 ? 32 : 16; }

// sum / exclusive prefix of v over a 512-thread half of the block (all threads of the half get the result)
__device__ __forceinline__ long long half_sum(long long v, long long* red) {
  const int tid = threadIdx.x, lane = tid & 31, w = (tid >> 5) & 15, h = tid >> 9;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  __syncthreads();
  if (lane == 0) red[h * 16 + w] = v;
  __syncthreads();
  long long t = lane < 16 ? red[h * 16 + lane] : 0ll;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
  return t;
}
__device__ __forceinline__ long long half_excl(long long v, long long* red, long long& total) {
  const int tid = threadIdx.x, lane = tid & 31, w = (tid >> 5) & 15, h = tid >> 9;
  long long x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const long long y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  __syncthreads();
  if (lane == 31) red[h * 16 + w] = x;
  __syncthreads();
  const long long wt = lane < 16 ? red[h * 16 + lane] : 0ll;
  long long base = lane < w ? wt : 0ll;   // lanes < w hold the totals of the earlier warps
  long long tt = wt;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    base += __shfl_xor_sync(0xffffffffu, base, o);
    tt += __shfl_xor_sync(0xffffffffu, tt, o);
  }
  total = tt;
  return base + x - v;
}

__global__ void __launch_bounds__(1024) route_k(const RouteArgs a) {
  __shared__ int cnt[32], fill[32], mbase[33], pbase[33], pq[32], pr[32], pu[32], ptl[32];
  __shared__ long long sE13[160], sS13[160], sTot13;   // pf4-k5s wt: w13 modelled CTA ends, sorted; w13 total
  __shared__ int coff[6][32], ccnt[6];          // sorted-piece offsets per (size class, expert); pieces per class (pf4-moe c6: tiny split tinyF / tinyH)
  __shared__ long long red[32];   // 2 halves x 16 warps
  __shared__ int2 sres[2][MAXG1];   // pf4-k5s pl: seg of both GEMMs (the per-CTA list builders read lt, lt+1, lt+2)
  __shared__ int4 spi[MAXP];        // pf4-k5s pls: shared copy of the piece table (the list builders read it)
  constexpr int ECAP = 32768;
  __shared__ uint8_t ecode[ECAP];
  const int tid = threadIdx.x, lane = tid & 31;
  const int ls = a.lstart[0];
  if (tid < 32) { cnt[tid] = 0; fill[tid] = 0; }
  // the local expert of the first ECAP ids (T <= 4096) is kept in shared memory between the two passes
  __syncthreads();
#pragma unroll 1
  for (int i0 = 0; i0 < a.n; i0 += 8 * 1024) {   // 8 independent loads in flight per thread, then the atomics
    int ev[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = i0 + tid + 1024 * k;
      ev[k] = i < a.n ? (a.ids[i] - ls) & 255 : 255;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = i0 + tid + 1024 * k;
      if (i < ECAP) ecode[i] = (uint8_t)ev[k];
      if (ev[k] < 32) atomicAdd(&cnt[ev[k]], 1);   // (warp-aggregated __match_any_sync measured 4x slower here)
    }
  }
  __syncthreads();
  if (tid < 32) {
    const int c = cnt[tid];
    // piece menu: one 16-route piece for <= 16 routes; 128 k + r (k >= 1, 1 <= r <= 16): k x 128 + one tiny piece
    // (tail split); else balanced multiples of 32 (<= 128)
    const int kf = c >> 7, rem = c & 127;
    const int tl = (kf >= 1 && rem >= 1 && rem <= 16) ? rem : 0;
    const int U = c <= 16 ? 16 : 32;
    const int u = tl ? 4 * kf : (c + U - 1) / U;            // units (tail split: of the 128-route pieces only)
    const int np = tl ? kf + 1 : (u * U + 127) >> 7;         // pieces
    const int q = tl ? 4 : (np ? u / np : 0), r = tl ? 0 : (np ? u - q * np : 0);
    pq[tid] = q;
    pr[tid] = r;
    pu[tid] = U;
    ptl[tid] = tl;
    if (a.cnt2e != nullptr) a.cnt2e[32 + tid] = c == 0 ? 0 : (tl ? 16 * kf + 8 : (U == 16 ? 8 : 16 * np));   // c6q4 cg
    int vm = tl ? 128 * kf + 16 : U * u, vp = np;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int um = __shfl_up_sync(0xffffffffu, vm, o), up = __shfl_up_sync(0xffffffffu, vp, o);
      if (tid >= o) { vm += um; vp += up; }
    }
    mbase[tid + 1] = vm;
    pbase[tid + 1] = vp;
    if (tid == 0) { mbase[0] = 0; pbase[0] = 0; }
    // pieces per size class: j < r have U (q + 1) routes, the others U q
    // pf4-moe c6: the expert's tiny piece (tail split of tl routes, or the whole expert when c <= 16) is class 4
    // (tinyF, 9..16 routes) or class 5 (tinyH, <= 8 routes: consume_tile's HALF path)
    const int tcl = (tl ? tl : c) <= 8 ? 5 : 4;
    const int chs0 = np ? size_class(U * (q + 1)) : -1, cls0 = np ? size_class(U * q) : -1;
    const int chs = chs0 == 4 ? tcl : chs0, cls = cls0 == 4 ? tcl : cls0;
    int run = 0;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      int v = tl ? (k == 0 ? kf : 0) + (k == tcl ? 1 : 0) : (chs == k ? r : 0) + (cls == k && q > 0 ? np - r : 0);
      int x = v;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (tid >= o) x += y;
      }
      const int tot = __shfl_sync(0xffffffffu, x, 31);
      coff[k][tid] = run + x - v;
      if (tid == 0) ccnt[k] = tot;
      run += tot;
    }
  }
  __syncthreads();
  const int NP = pbase[32];
  if (NP > MAXP) __trap();   // pf4-k5s pls: > the shared piece-table copy (not reachable at T <= 1536: npmax 136)
  // piece table in size order
  for (int i = tid; i < NP; i += 1024) {
    int e = 0;                                     // last e with pbase[e] <= i < pbase[e + 1]
#pragma unroll
    for (int st = 16; st > 0; st >>= 1)
      if (pbase[e + st] <= i) e += st;
    const int j = i - pbase[e], q = pq[e], r = pr[e], U = pu[e], tl = ptl[e];
    if (tl) {   // tail split: pieces 0..k-1 = 128 routes, piece k = the tiny remainder (tl routes)
      const int kf = pbase[e + 1] - pbase[e] - 1;
      if (j < kf) { const int4 v_ = make_int4(e, mbase[e] + 128 * j, 128, 128); a.pinfo[coff[0][e] + j] = v_; spi[coff[0][e] + j] = v_; }
      else { const int4 v_ = make_int4(e, mbase[e] + 128 * kf, 16, tl); a.pinfo[coff[tl <= 8 ? 5 : 4][e]] = v_; spi[coff[tl <= 8 ? 5 : 4][e]] = v_; }
    } else {
      const int N = U * (q + (j < r ? 1 : 0));
      const int sc0 = size_class(N);
      const int idx = coff[sc0 == 4 && cnt[e] <= 8 ? 5 : sc0][e] + (j < r ? j : j - r);
      { const int4 v_ = make_int4(e, mbase[e] + U * (j * q + min(j, r)), N, U == 16 ? cnt[e] : N); a.pinfo[idx] = v_; spi[idx] = v_; }
    }
  }
  // schedules for both GEMMs (block half h builds mode h). Linear tile order: list L1 = pieces with N >= 64 (size
  // order), list L2 = pieces with N <= 32, merged uniformly (position i is an L2 tile iff floor((i+1) n2 / NT) >
  // floor(i n2 / NT)), so every wave mixes the dequant-bound small tiles with MMA-bound large ones.
  {
    const int mode = tid >> 9, lt = tid & 511;
    const int MB = mode ? 16 : 32, G = a.G;
    long long tc[6];
    uint32_t cn[6];
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      tc[k] = 64ll * a.sc[mode][k] + a.ot6[mode][k];   // pf4-k5s wt: per-class tile overhead
      cn[k] = (uint32_t)((k >= 4 ? MB / 2 : MB) * ccnt[k]);   // N = 16 pieces: tiny 512-row tiles (m-block pairs)
    }
    const uint32_t n2 = cn[3] + cn[4] + cn[5], NT = cn[0] + cn[1] + cn[2] + n2;
    const int P1 = ccnt[0] + ccnt[1] + ccnt[2];
    const float fr = NT ? (float)n2 / (float)NT : 0.f;
    auto cpre = [&](uint32_t i) {     // modelled cost of linear positions [0, i) (approximate L2 count: a cost model)
      const uint32_t q2 = min(n2, (uint32_t)((float)i * fr));
      uint32_t r1 = i - q2, r2 = q2;
      long long c = 0;
#pragma unroll
      for (int k = 0; k < 3; ++k) { const uint32_t x = min(r1, cn[k]); c += (long long)x * tc[k]; r1 -= x; }
#pragma unroll
      for (int k = 3; k < 6; ++k) { const uint32_t x = min(r2, cn[k]); c += (long long)x * tc[k]; r2 -= x; }
      return c;
    };
    auto ccl = [&](uint32_t i) {      // pf4-k5s wt: class of linear position i (approximate, as cpre)
      const uint32_t q2 = min(n2, (uint32_t)((float)i * fr)), q2n = min(n2, (uint32_t)((float)(i + 1) * fr));
      if (q2n > q2) return q2 < cn[3] ? 3 : (q2 < cn[3] + cn[4] ? 4 : 5);
      const uint32_t j = i - q2;
      return j < cn[0] ? 0 : j < cn[0] + cn[1] ? 1 : 2;
    };
    auto ccls = [&](uint32_t i) { return tc[ccl(i)]; };   // modelled tile cost of linear position i
    const int waves = (int)((NT + G - 1) / G);
    const bool sk = waves <= a.skw && !(mode == 0 && a.wtmin > 0 && waves >= a.wtmin);   // pf4-k5s wt: w13 whole tiles
    const int K = !sk ? waves : (NT >= 2u * G ? (int)(NT / G) - 1 : 0);
    long long A = 0;
    if (lt < G) {
#pragma unroll 1
      for (int k = 0; k < K; ++k) {
        const uint32_t pos = (uint32_t)(k * G + ((k & 1) ? G - 1 - lt : lt));
        if (pos < NT) A += ccls(pos);
      }
    }
    const uint32_t KG = sk ? (uint32_t)K * G : NT;
    const long long pre = cpre(KG), tot = cpre(NT);   // the waves cover positions [0, KG): their total cost is pre
    const long long S = tot - pre;
    const long long X = (tot + G - 1) / G;            // every CTA's target end cost
    // pf4-k5s wt: w13's modelled CTA ends (waves + pro-rata tail share) -> sorted (rank) -> w2's start-aware term
    if (G > 160) __trap();
    long long D0;
    const long long d0 = (mode == 0 && lt < G) ? max(0ll, X - A) : 0ll;
    (void)half_excl(d0, red, D0);   // half 0: D0 = the w13 tail-share total (half 1: unused)
    if (mode == 0 && lt < G) sE13[lt] = A + (D0 > 0 ? (long long)((double)S * (double)d0 / (double)D0) : 0ll);
    if (mode == 0 && lt == 0) sTot13 = tot;
    __syncthreads();
    if (mode == 0 && lt < G) {
      const long long v = sE13[lt];
      int r = 0;
#pragma unroll 4
      for (int i = 0; i < G; ++i) { const long long u = sE13[i]; r += (u < v || (u == v && i < lt)) ? 1 : 0; }
      sS13[r] = v;
    }
    __syncthreads();
    long long zws = (mode && a.ws != 0 && lt < G) ? (long long)((float)a.ws * normcdfinvf(((float)lt + 0.5f) / (float)G)) : 0ll;
    if (mode && a.gpm != 0 && lt < G)
      zws += (long long)((double)a.gpm * 1e-3 * ((double)sS13[lt] - (double)sTot13 / (double)G));
    const long long d = lt < G ? max(0ll, X - zws - A) : 0ll;
    long long D;
    const long long P = half_excl(d, red, D);
    if (lt <= G) {
      int2 res = make_int2((int)NT, 0);
      if (lt < G && S > 0 && D > 0) {
        const long long target = pre + (long long)((double)S * (double)P / (double)D);
        uint32_t lo = KG, hi = NT;                  // cpre(lo) <= target < cpre(hi)
        while (hi - lo > 1) {
          const uint32_t mid = (lo + hi) >> 1;
          if (cpre(mid) <= target) lo = mid; else hi = mid;
        }
        int kb = (int)((uint32_t)(target - cpre(lo)) / (uint32_t)a.sc[mode][ccl(lo)]);   // pf4-k5s wt: class stage cost
        uint32_t tile = lo;
        if (kb >= 64) { ++tile; kb = 0; }
        res = make_int2((int)tile, kb);
      }
      (mode ? a.seg2 : a.seg13)[lt] = res;
      sres[mode][lt] = res;   // pf4-k5s pl
    }
    if (lt == 0) {
      a.flags[2 * G + 8 * mode + 0] = K;
      a.flags[2 * G + 8 * mode + 1] = (int)n2;
      a.flags[2 * G + 8 * mode + 2] = (int)NT;
      a.flags[2 * G + 8 * mode + 3] = P1;
      a.flags[2 * G + 8 * mode + 4] = (int)cn[3];
      a.flags[2 * G + 8 * mode + 5] = P1 + ccnt[3];
    }
    // pf4-k5s pl: thread lt of half `mode` builds CTA lt's work list exactly as gemm_k's thread 0 did (same item()
    // mapping, same K waves (serpentine) + stream-K segment [seg[lt], seg[lt + 1]), same skP rule) and writes it with
    // the items' pinfo (written above; visible after the __syncthreads) into the CTA's record.
    if (G + 1 > MAXG1) __trap();
    __syncthreads();
    if (lt < G) {
      const uint32_t MBu = (uint32_t)MB, MBH = MBu / 2, cn3u = cn[3], P1u = (uint32_t)P1, P3u = (uint32_t)(P1 + ccnt[3]);
      auto itemf = [&](uint32_t pos, int ks, int ke) {
        const uint32_t c2 = pos * n2 / NT, c2n = (pos + 1) * n2 / NT;
        uint32_t pi, mb;
        if (c2n > c2) {
          if (c2 < cn3u) { pi = P1u + c2 / MBu; mb = c2 - (pi - P1u) * MBu; }
          else { const uint32_t c4 = c2 - cn3u; pi = P3u + c4 / MBH; mb = 2 * (c4 - (pi - P3u) * MBH); }
        } else {
          const uint32_t i1 = pos - c2;
          pi = i1 / MBu;
          mb = i1 - pi * MBu;
        }
        return (int)((pi << 18) | (mb << 13) | ((uint32_t)ks << 7) | (uint32_t)ke);
      };
      int* rec = a.wlg + ((size_t)mode * G + lt) * WLR;
      int nw = 0;
      auto put = [&](int w) {
        if (nw >= MAXL) __trap();   // longer than the record (not reachable at T <= 1536)
        rec[4 + 4 * MAXL + nw] = w;
        ((int4*)rec)[1 + nw] = spi[w >> 18];   // pf4-k5s pls: shared copy (no L2 round trip per item)
        ++nw;
      };
#pragma unroll 1
      for (int k = 0; k < K; ++k) {
        const uint32_t pos = (uint32_t)(k * G + ((k & 1) ? G - 1 - lt : lt));
        if (pos < NT) put(itemf(pos, 0, NKB));
      }
      const int2 s0 = sres[mode][lt], s1 = sres[mode][lt + 1];
#pragma unroll 1
      for (int t = s0.x; t <= s1.x; ++t) {
        const int ks = t == s0.x ? s0.y : 0, ke = t == s1.x ? s1.y : NKB;
        if (ks < ke) put(itemf((uint32_t)t, ks, ke));
      }
      int sk = 0;   // cpm_k5 skP: CTA lt's head part has exactly one non-empty later part (CTA lt + 1's first tail item)
      if (lt + 2 <= G && s1.y > 0) {
        const int2 s2 = sres[mode][lt + 2];
        sk = (!(s1.x == s2.x && s1.y == s2.y) && s2.x != s1.x) ? 1 : 0;
      }
      ((int4*)rec)[0] = make_int4(nw, sk, 0, 0);
    }
  }
  for (int i = tid; i < a.n; i += 1024) {
    const int e = i < ECAP ? (int)ecode[i] : (a.ids[i] - ls) & 255;
    int pos = -1;
    if (e < 32) {
      pos = mbase[e] + atomicAdd(&fill[e], 1);
      a.rows[pos] = i >> 3;
    }
    a.rpos[i] = pos;
    if (a.zpos != nullptr) {   // pf3b7 k5pz3: real position k of expert e carries pad row k (if the expert has one)
      int z = -1;
      if (pos >= 0) {
        const int k = pos - mbase[e], np = mbase[e + 1] - mbase[e] - cnt[e];
        if (k < np) z = mbase[e] + cnt[e] + k;
      }
      a.zpos[i] = z;
    }
  }
  {   // pad rows: expert e = tid / 32 has < 32 of them
    const int e = tid >> 5, q = mbase[e] + cnt[e] + lane;
    if (q < mbase[e + 1]) a.rows[q] = -1;
  }
  const int npos = mbase[32];
  for (int q = tid; q < 2 * a.G; q += 1024) a.flags[q] = 0;
  for (int q = tid; q < a.ncnt; q += 1024) a.cnt[q] = 0;
  if (a.cnt2e != nullptr && tid < 32) a.cnt2e[tid] = 0;   // c6q4 cg
}

__device__ __forceinline__ void bf8_to_f(const uint4 v, float* f) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[2 * i] = __uint_as_float(w[i] << 16);
    f[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
  }
}

// Per token: sum over local routes of tw * rms(y * (1 + w)); norm from stored BF16 y.
__global__ void __launch_bounds__(256) combine_k(const __nv_bfloat16* __restrict__ Y, const int* __restrict__ rpos,
                                                 const float* __restrict__ ss, const float* __restrict__ tw, const float* __restrict__ postw,
                                                 __nv_bfloat16* __restrict__ out, int pdlw, const int* __restrict__ ids,
                                                 const int* __restrict__ lsp, const int* cnt2e) {
  __shared__ float red[8][8];   // [route slot k][warp]
  __shared__ float stw[8];      // c6s1 r1: tw of this token's 8 slots
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
  if (cnt2e == nullptr && pdlw) pdl_wait();   // non-cg PDL path: wait before any load, as before
  // c6s1 r1: postw and rpos (written before w13) are loaded before the gate, off the post-w2 critical path
  const float4* p4 = (const float4*)(postw + tid * 8);
  const float4* q4 = (const float4*)(postw + 2048 + tid * 8);
  const float4 a0 = p4[0], a1 = p4[1], b0 = q4[0], b1 = q4[1];
  const float pw[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w, b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
  int pos[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) pos[k] = rpos[t * 8 + k];
  if (cnt2e != nullptr) {   // c6q4 cg: wait only for the w2 tiles of this token's local experts (no grid-wide wait)
    if (threadIdx.x < 8) {   // c6s1 r1: rpos, ids, lsp and tw issued together, before the spin
      const int k = threadIdx.x;
      const int rp = rpos[blockIdx.x * 8 + k], id = ids[blockIdx.x * 8 + k], l0 = lsp[0];
      stw[k] = tw[blockIdx.x * 8 + k];
      if (rp >= 0) {
        const int e = (id - l0) & 255;
        const int need = __ldcg(cnt2e + 32 + e);
        if (ld_acquire(cnt2e + e) < need) {
          while (ld_acquire(cnt2e + e) < need) {
            __nanosleep(128);
          }
        }
      }
    }
  } else if (threadIdx.x < 8) {
    stw[threadIdx.x] = tw[blockIdx.x * 8 + threadIdx.x];
  }
  __syncthreads();
  pdl_launch();
  int local_count = 0, only_slot = -1;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (pos[k] >= 0) { ++local_count; only_slot = k; }
  }
  if (local_count == 1) {
    // Exact one-route case: same BF16 y, reduction order, epsilon and tw.
    // No cancellation of tw/epsilon and no FP32 activation approximation.
    const __nv_bfloat16* yr = Y + (size_t)pos[only_slot] * 4096;
    float f[16];
    bf8_to_f(__ldcg((const uint4*)(yr + tid * 8)), f);
    bf8_to_f(__ldcg((const uint4*)(yr + 2048 + tid * 8)), f + 8);
    float s2 = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float z = f[i] * pw[i];
      s2 = fmaf(z, z, s2);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
    if (lane == 0) red[0][wp] = s2;
    __syncthreads();
    float ssum = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) ssum += red[0][w];
    const float scl = stw[only_slot] * rsqrtf(ssum * (1.f / 4096.f) + 1e-8f);
#pragma unroll
    for (int i = 0; i < 16; ++i) f[i] = fmaf(scl, f[i], 0.f);
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      __nv_bfloat162 h = __floats2bfloat162_rn(f[2 * i] * pw[2 * i], f[2 * i + 1] * pw[2 * i + 1]);
      o[i] = *(uint32_t*)&h;
    }
    __nv_bfloat16* orow = out + (size_t)t * 4096;
    *(uint4*)(orow + tid * 8) = make_uint4(o[0], o[1], o[2], o[3]);
    *(uint4*)(orow + 2048 + tid * 8) = make_uint4(o[4], o[5], o[6], o[7]);
    return;
  }
  if (local_count == 2) {
    // only_slot is the last local slot. Exactly one valid slot precedes it.
    int first_slot = -1;
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (k < only_slot && pos[k] >= 0) first_slot = k;
    const int slot[2] = {first_slot, only_slot};
    float saved[2][16];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const __nv_bfloat16* yr = Y + (size_t)pos[slot[r]] * 4096;
      float* f = saved[r];
      bf8_to_f(__ldcg((const uint4*)(yr + tid * 8)), f);
      bf8_to_f(__ldcg((const uint4*)(yr + 2048 + tid * 8)), f + 8);
      float s2 = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float z = f[i] * pw[i];
        s2 = fmaf(z, z, s2);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
      if (lane == 0) red[r][wp] = s2;
    }
    __syncthreads();
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float ssum = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) ssum += red[r][w];
      const float scl = stw[slot[r]] * rsqrtf(ssum * (1.f / 4096.f) + 1e-8f);
      const float* f = saved[r];
#pragma unroll
      for (int i = 0; i < 16; ++i) acc[i] = fmaf(scl, f[i], acc[i]);
    }
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      __nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * i] * pw[2 * i], acc[2 * i + 1] * pw[2 * i + 1]);
      o[i] = *(uint32_t*)&h;
    }
    __nv_bfloat16* orow = out + (size_t)t * 4096;
    *(uint4*)(orow + tid * 8) = make_uint4(o[0], o[1], o[2], o[3]);
    *(uint4*)(orow + 2048 + tid * 8) = make_uint4(o[4], o[5], o[6], o[7]);
    return;
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (pos[k] < 0) continue;   // uniform over the block (one token per block)
    const __nv_bfloat16* yr = Y + (size_t)pos[k] * 4096;
    float f[16];
    bf8_to_f(__ldcg((const uint4*)(yr + tid * 8)), f);
    bf8_to_f(__ldcg((const uint4*)(yr + 2048 + tid * 8)), f + 8);
    float s2 = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float z = f[i] * pw[i];
      s2 = fmaf(z, z, s2);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
    if (lane == 0) red[k][wp] = s2;
  }
  __syncthreads();
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (pos[k] < 0) continue;
    float ssum = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) ssum += red[k][w];
    const float scl = stw[k] * rsqrtf(ssum * (1.f / 4096.f) + 1e-8f);
    const __nv_bfloat16* yr = Y + (size_t)pos[k] * 4096;
    float f[16];
    bf8_to_f(__ldcg((const uint4*)(yr + tid * 8)), f);
    bf8_to_f(__ldcg((const uint4*)(yr + 2048 + tid * 8)), f + 8);
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] += scl * f[i];
  }
  uint32_t o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    __nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * i] * pw[2 * i], acc[2 * i + 1] * pw[2 * i + 1]);
    o[i] = *(uint32_t*)&h;
  }
  __nv_bfloat16* orow = out + (size_t)t * 4096;
  *(uint4*)(orow + tid * 8) = make_uint4(o[0], o[1], o[2], o[3]);
  *(uint4*)(orow + 2048 + tid * 8) = make_uint4(o[4], o[5], o[6], o[7]);
}

// Pre-expert RMSNorm (= the stack's prenorm_k numerics: fp32 sum of squares, block_sum over 8 warps, rsqrt(mean + 1e-5),
// (v * r) * (1 + w), round to bf16) of one token per CTA; the row goes to every local route position of the token
// (xs, route-sorted: rpos from route_k) and/or to the plain [T, 4096] output (xplain).
template <int NW>
__device__ __forceinline__ float block_sum(float v, float* red) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) red[w] = v;
  __syncthreads();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < NW; ++i) t += red[i];
  return t;
}
template <typename TIN>
__global__ void __launch_bounds__(256, 6) prenorm_k(const TIN* __restrict__ P, int ld, const float* __restrict__ w,
                                                 __nv_bfloat16* __restrict__ xs, const int* __restrict__ rpos,
                                                 __nv_bfloat16* __restrict__ xplain, int pdlw,
                                                 const int* __restrict__ zpos) {
  __shared__ float red[8];
  __shared__ int spos[8];
  __shared__ int szp[8];   // pf3b7 k5pz3: pad rows this CTA zeroes (one per assigned route, -1 none)
  const int t = blockIdx.x, tid = threadIdx.x;
  if (pdlw) pdl_wait();
  if (xs != nullptr && tid < 8) {
    spos[tid] = rpos[t * 8 + tid];
    szp[tid] = zpos != nullptr ? zpos[t * 8 + tid] : -1;
  }
  float v[16];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int e = (j * 256 + tid) * 8;
    if constexpr (sizeof(TIN) == 2) {
      bf8_to_f(*(const uint4*)((const __nv_bfloat16*)P + (size_t)t * ld + e), v + 8 * j);
    } else {
      const float4 a0 = *(const float4*)((const float*)P + (size_t)t * ld + e);
      const float4 a1 = *(const float4*)((const float*)P + (size_t)t * ld + e + 4);
      v[8 * j + 0] = a0.x; v[8 * j + 1] = a0.y; v[8 * j + 2] = a0.z; v[8 * j + 3] = a0.w;
      v[8 * j + 4] = a1.x; v[8 * j + 5] = a1.y; v[8 * j + 6] = a1.z; v[8 * j + 7] = a1.w;
    }
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss = fmaf(v[i], v[i], ss);
  const float r = rsqrtf(block_sum<8>(ss, red) * (1.f / 4096.f) + 1e-5f);   // block_sum syncs: spos visible
  pdl_launch();
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int e = (j * 256 + tid) * 8;
    const float4 w0 = *(const float4*)(w + e), w1 = *(const float4*)(w + e + 4);
    const float ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = pack_bf2((v[8 * j + 2 * i] * r) * ww[2 * i], (v[8 * j + 2 * i + 1] * r) * ww[2 * i + 1]);
    const uint4 ov = make_uint4(o[0], o[1], o[2], o[3]);
    if (xplain != nullptr) *(uint4*)(xplain + (size_t)t * 4096 + e) = ov;
    if (xs != nullptr) {   // b5p: positions re-read from smem (broadcast) instead of 8 live registers
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int pk = spos[k];
        if (pk >= 0) *(uint4*)(xs + (size_t)pk * 4096 + e) = ov;
        const int zk = szp[k];
        if (zk >= 0) *(uint4*)(xs + (size_t)zk * 4096 + e) = make_uint4(0u, 0u, 0u, 0u);   // pf3b7 k5pz3
      }
    }
  }
}

template <int MODE, bool XT>
static void launch_gemm(const GP& p, const CUtensorMap& xmap, const CUtensorMap& xmap16, int grid, cudaStream_t st,
                        bool pdl) {
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(gemm_k<MODE, XT>, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg::SMEM);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(NTH);
  cfg.dynamicSmemBytes = Cfg::SMEM;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, gemm_k<MODE, XT>, p, xmap, xmap16) == cudaSuccess, "pf_moe gemm_k launch");
}

// [rows, 4096] bf16 activation map: boxes of 64 columns (128 B) x BN rows, 128B swizzle (= the SW128 B tile).
static CUtensorMap make_xmap(const void* base, uint64_t rows, uint32_t boxrows) {
  static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&enc, cudaEnableDefault, &q);
    TORCH_CHECK(enc != nullptr, "cuTensorMapEncodeTiled unavailable");
  }
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)KD, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)KD * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)boxrows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = enc(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, estr,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
  return m;
}

}  // namespace pf

void route(torch::Tensor ids, torch::Tensor ls, torch::Tensor rows, torch::Tensor rpos, torch::Tensor pinfo,
           torch::Tensor seg, torch::Tensor flags, torch::Tensor ss, torch::Tensor cnt, int64_t G,
           std::vector<int64_t> cost, torch::Tensor cg, torch::Tensor zpos, torch::Tensor wlg) {
  auto st = at::cuda::getCurrentCUDAStream();
  pf8s_k5sxwtApls::RouteArgs a;
  a.zpos = zpos.numel() ? zpos.data_ptr<int>() : nullptr;   // pf3b7 k5pz3
  TORCH_CHECK(wlg.numel() >= 2 * G * pf8s_k5sxwtApls::WLR, "route: work-list records");   // pf4-k5s pl
  a.wlg = wlg.data_ptr<int>();
  a.cnt = cnt.data_ptr<int>();
  a.ncnt = (int)cnt.numel();
  a.cnt2e = cg.numel() ? cg.data_ptr<int>() : nullptr;   // c6q4 cg
  a.ids = ids.data_ptr<int>();
  a.lstart = ls.data_ptr<int>();
  a.n = (int)ids.numel();
  a.rows = rows.data_ptr<int>();
  a.rpos = rpos.data_ptr<int>();
  a.pinfo = (int4*)pinfo.data_ptr<int>();
  a.seg13 = (int2*)seg.data_ptr<int>();
  a.seg2 = (int2*)seg.data_ptr<int>() + (G + 1);
  a.flags = flags.data_ptr<int>();
  a.ss = ss.data_ptr<float>();
  a.G = (int)G;
  TORCH_CHECK(cost.size() == 28, "route: cost table (pf4-k5s wt: 28 ints)");
  for (int m = 0; m < 2; ++m)   // pf4-k5s wt: sc13[6] ot13[6] sc2[6] ot2[6] skw wtmin ws gpm
    for (int k = 0; k < 6; ++k) {
      a.sc[m][k] = (int)cost[12 * m + k];
      a.ot6[m][k] = (int)cost[12 * m + 6 + k];
    }
  a.ot[0] = a.ot6[0][0];
  a.ot[1] = a.ot6[1][0];
  a.skw = (int)cost[24];
  a.wtmin = (int)cost[25];
  a.ws = (int)cost[26];
  a.gpm = (int)cost[27];
  pf8s_k5sxwtApls::route_k<<<1, 1024, 0, st>>>(a);
}

void gemm(int64_t mode, torch::Tensor W, torch::Tensor gs, torch::Tensor X, torch::Tensor rows, torch::Tensor pinfo,
          torch::Tensor seg, torch::Tensor part, torch::Tensor flags, torch::Tensor out, torch::Tensor ss,
          torch::Tensor postw, torch::Tensor cnt, int64_t grid, int64_t pdl, torch::Tensor cg, torch::Tensor wlg) {
  pf8s_k5sxwtApls::GP p;
  p.cnt13 = cnt.data_ptr<int>();
  // pdl bit 0: PDL launch; bit 1: griddepcontrol.wait before reading inputs; bit 2 (w2): per-piece counter gate
  p.pdlw = (pdl & 2) ? 1 : 0;
  p.gate = (pdl & 4) ? 1 : 0;
  p.xtma = (pdl & 8) ? 1 : 0;   // bit 3 (w13): activations = route-sorted xs (X), TMA boxes
  p.k16 = 16u;
  p.cnt2e = (mode == 1 && cg.numel()) ? cg.data_ptr<int>() : nullptr;   // c6q4 cg
  p.W = (const uint8_t*)W.data_ptr();
  p.gs = gs.data_ptr<float>();
  p.X = (const __nv_bfloat16*)X.data_ptr();
  p.rows = rows.data_ptr<int>();
  p.pinfo = (const int4*)pinfo.data_ptr<int>();
  p.seg = (const int2*)seg.data_ptr<int>() + (mode == 1 ? (grid + 1) : 0);
  p.part = part.data_ptr<float>();
  p.flags = flags.data_ptr<int>() + (mode == 1 ? grid : 0);
  p.kdp = flags.data_ptr<int>() + 2 * grid + (mode == 1 ? 8 : 0);
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.ss = ss.data_ptr<float>();
  p.postw = postw.data_ptr<float>();
  p.MB = mode == 1 ? 16 : 32;
  TORCH_CHECK(wlg.numel() >= 2 * grid * pf8s_k5sxwtApls::WLR, "gemm: work-list records");   // pf4-k5s pl
  p.wlg = wlg.data_ptr<int>() + (size_t)(mode == 1 ? 1 : 0) * (size_t)grid * pf8s_k5sxwtApls::WLR;
  auto st = at::cuda::getCurrentCUDAStream();
  CUtensorMap xmap, xmap16;
  memset(&xmap, 0, sizeof(xmap));
  memset(&xmap16, 0, sizeof(xmap16));
  if (mode == 1 || p.xtma) {   // built per call (copy-safe)
    xmap = pf8s_k5sxwtApls::make_xmap(X.data_ptr(), (uint64_t)X.size(0), pf8s_k5sxwtApls::BN);
    xmap16 = pf8s_k5sxwtApls::make_xmap(X.data_ptr(), (uint64_t)X.size(0), 16);
  }
  if (mode == 0 && p.xtma) pf8s_k5sxwtApls::launch_gemm<0, true>(p, xmap, xmap16, (int)grid, st, (pdl & 1) != 0);
  else if (mode == 0) pf8s_k5sxwtApls::launch_gemm<0, false>(p, xmap, xmap16, (int)grid, st, (pdl & 1) != 0);
  else pf8s_k5sxwtApls::launch_gemm<1, true>(p, xmap, xmap16, (int)grid, st, (pdl & 1) != 0);
}

void combine(torch::Tensor Y, torch::Tensor rpos, torch::Tensor ss, torch::Tensor tw, torch::Tensor postw,
             torch::Tensor out, int64_t pdl, torch::Tensor ids, torch::Tensor ls, torch::Tensor cg) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int T = (int)out.size(0);
  const bool gate = cg.numel() > 0;   // c6q4 cg
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(T);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, pf8s_k5sxwtApls::combine_k, (const __nv_bfloat16*)Y.data_ptr(), (const int*)rpos.data_ptr<int>(),
                                 (const float*)ss.data_ptr<float>(), (const float*)tw.data_ptr<float>(),
                                 (const float*)postw.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(),
                                 (int)(pdl ? 1 : 0), gate ? (const int*)ids.data_ptr<int>() : nullptr,
                                 gate ? (const int*)ls.data_ptr<int>() : nullptr, gate ? (const int*)cg.data_ptr<int>() : nullptr)
                == cudaSuccess, "pf_moe combine launch");
}

// pre-expert RMSNorm: xs (route-sorted, may be empty) and/or xplain ([T, 4096], may be empty); P fp32 or bf16 [T, ld]
void prenorm(torch::Tensor P, torch::Tensor w, torch::Tensor xs, torch::Tensor rpos, torch::Tensor xplain,
             int64_t pdl, torch::Tensor zpos) {
  const int* zp = (xs.numel() && zpos.numel()) ? (const int*)zpos.data_ptr<int>() : nullptr;   // pf3b7 k5pz3
  auto st = at::cuda::getCurrentCUDAStream();
  const int T = (int)P.size(0), ld = (int)P.stride(0);
  TORCH_CHECK(P.size(1) == 4096 && P.stride(1) == 1 && w.numel() == 4096, "prenorm: shapes");
  __nv_bfloat16* xsp = xs.numel() ? (__nv_bfloat16*)xs.data_ptr() : nullptr;
  __nv_bfloat16* xpp = xplain.numel() ? (__nv_bfloat16*)xplain.data_ptr() : nullptr;
  const int* rp = rpos.numel() ? (const int*)rpos.data_ptr<int>() : nullptr;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(T);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  const float* wp = w.data_ptr<float>();
  const int pw = pdl ? 1 : 0;
  if (P.scalar_type() == at::kFloat) {
    TORCH_CHECK(cudaLaunchKernelEx(&cfg, pf8s_k5sxwtApls::prenorm_k<float>, (const float*)P.data_ptr(), ld, wp, xsp, rp, xpp, pw,
                                   zp) == cudaSuccess, "prenorm launch");
  } else {
    TORCH_CHECK(P.scalar_type() == at::kBFloat16, "prenorm: P fp32 or bf16");
    TORCH_CHECK(cudaLaunchKernelEx(&cfg, pf8s_k5sxwtApls::prenorm_k<__nv_bfloat16>, (const __nv_bfloat16*)P.data_ptr(), ld, wp, xsp,
                                   rp, xpp, pw, zp) == cudaSuccess, "prenorm launch");
  }
}
"""

# PDL chain (T <= SMALL_T6 path). gemm pdl bits: 1 = PDL launch, 2 = griddepcontrol.wait before reading inputs,
# 4 = w2 waits per piece on the w13 completion counters (no grid-wide wait). combine: 1 = PDL launch + wait.
_PDL = 1
PDL13 = 3
PDL2 = 5 if _PDL else 0
PDLC = 1 if _PDL else 0
_pf_moe___EXT = None


PFD = 0   # weight L2 prefetch distance in k-stages (0: off; 12/24 measured slower)


def _src():
    return _pf_moe__CUDA_SRC.replace("WGMMA_DEFS", "".join(_wgmma_src(n) for n in NS)).replace("PF_PFD", str(PFD))


def _ext():
    global _pf_moe___EXT
    if _pf_moe___EXT is None:
        src = _src()
        h = hashlib.sha256(src.encode()).hexdigest()[:16]
        _pf_moe___EXT = load_inline(
            name="okc_pf8s_norm_two_" + h,
            cpp_sources=(
                "void route(torch::Tensor ids, torch::Tensor ls, torch::Tensor rows, torch::Tensor rpos, "
                "torch::Tensor pinfo, torch::Tensor seg, torch::Tensor flags, torch::Tensor ss, torch::Tensor cnt, "
                "int64_t G, std::vector<int64_t> cost, torch::Tensor cg, torch::Tensor zpos, torch::Tensor wlg);\n"
                "void gemm(int64_t mode, torch::Tensor W, torch::Tensor gs, torch::Tensor X, torch::Tensor rows, "
                "torch::Tensor pinfo, torch::Tensor seg, torch::Tensor part, torch::Tensor flags, torch::Tensor out, "
                "torch::Tensor ss, torch::Tensor postw, torch::Tensor cnt, int64_t grid, int64_t pdl, torch::Tensor cg, torch::Tensor wlg);\n"
                "void combine(torch::Tensor Y, torch::Tensor rpos, torch::Tensor ss, torch::Tensor tw, "
                "torch::Tensor postw, torch::Tensor out, int64_t pdl, torch::Tensor ids, torch::Tensor ls, torch::Tensor cg);\n"
                "void prenorm(torch::Tensor P, torch::Tensor w, torch::Tensor xs, torch::Tensor rpos, "
                "torch::Tensor xplain, int64_t pdl, torch::Tensor zpos);\n"),
            cuda_sources=src, functions=["route", "gemm", "combine", "prenorm"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
            extra_cflags=["-O3", "-std=c++20"], verbose=False)
    return _pf_moe___EXT



# ------------------------------------------------------------------ prep (lossless repack)


def _encode(wq, sf, src, sf2=False):
    """wq uint8 [R, 2048] (e2m1 pairs), sf e4m3 [R, 256] -> uint8 [R/256, 64, 9216]: per (256-row m-block, k64),
    4 m64 tiles x (fp4 [thread 128][word j 4] + scales [warp 4][g 8][j 4][hi 2]). Tile row = 16 wq + 8 hi + g;
    thread (wq, g, t) word j holds A registers P = 2 kh + hi at k = 64 kb + 16 j + 8 kh + 2 t + L."""
    if src is not None:
        wq = wq[src]
        sf = sf[src]
    R = wq.shape[0]
    codes = torch.stack((wq & 15, wq >> 4), -1).view(R, 256, 16)
    v = sf.float()
    if not torch.isfinite(v).all():
        raise ValueError("non-finite block scale")
    neg, zero = v < 0, v == 0
    codes = torch.where(neg[..., None], codes ^ 8, codes)
    codes = torch.where(zero[..., None], torch.zeros_like(codes), codes)
    a = torch.where(zero, torch.ones_like(v), v.abs())
    m, ex = torch.frexp(a)
    E = ex - 1
    M3f = (m * 2 - 1) * 8
    M3 = M3f.round().to(torch.int32)
    if not torch.equal(M3.float(), M3f) or int(E.min()) + E5_BIAS < 0 or int(E.max()) + E5_BIAS > 31:
        raise ValueError("scale outside the E5M3 re-encoding")
    sb = (((E + E5_BIAS) << 3) | M3).to(torch.uint8)
    MB = R // 256
    C = codes.view(MB, 4, 4, 2, 8, 64, 4, 2, 4, 2)                 # mb, T, wq, hi, g, kb, j, kh, t, L
    C = C.permute(0, 5, 1, 2, 4, 8, 6, 7, 3, 9).contiguous()       # mb, kb, T, wq, g, t, j, kh, hi, L
    C = C.view(MB, 64, 4, 4, 8, 4, 4, 4, 2).to(torch.int64)        # ..., j, P, L
    words = torch.zeros(C.shape[:7], dtype=torch.int64, device=C.device)
    for P in range(4):
        for L in range(2):
            x = C[..., P, L]
            for bit, pos in enumerate(POS[(P, L)]):
                words |= ((x >> bit) & 1) << pos
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
    fp4 = words.contiguous().view(MB, 64, 4, 512).view(torch.uint8)                       # [MB, 64, 4, 2048]
    S = sb.view(MB, 4, 4, 2, 8, 64, 4).permute(0, 5, 1, 2, 4, 6, 3).contiguous().view(MB, 64, 4, 256)
    if sf2:   # s5 sfp: bf16x2 scale PAIR words (lo = row g, hi = row g + 8) of h = (sb << 4) + 0x7300, per (wq, g, j)
        h16 = ((S.to(torch.int64) << 4) + 0x7300).view(MB, 64, 4, 128, 2)                   # [.., (wq, g, j), hi]
        w32 = h16[..., 0] | (h16[..., 1] << 16)
        w32 = torch.where(w32 >= 2 ** 31, w32 - 2 ** 32, w32).to(torch.int32)
        S2 = w32.contiguous().view(MB, 64, 4, 128).view(torch.uint8)                         # [MB, 64, 4, 512]
        return torch.cat((fp4, S2), dim=3).contiguous().view(MB, 64, 10240)
    return torch.cat((fp4, S), dim=3).contiguous().view(MB, 64, 9216)


def _b2s_alloc_route(T, dev):
    n = T * 8
    rpad = n + NLOC * 32
    npmax = (rpad + 127) // 128 + NLOC
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    return {
        "kind": 5, "G": G,
        "rows": torch.empty((rpad,), dtype=torch.int32, device=dev),
        "rpos": torch.empty((n,), dtype=torch.int32, device=dev),
        "pinfo": torch.empty((npmax, 4), dtype=torch.int32, device=dev),
        "seg": torch.empty((2 * (G + 1), 2), dtype=torch.int32, device=dev),
        "flags": torch.empty((2 * G + 16,), dtype=torch.int32, device=dev),
        "ss": torch.empty((rpad,), dtype=torch.float32, device=dev),
        "cnt": torch.empty((npmax,), dtype=torch.int32, device=dev),
        "xs": torch.empty((rpad, D), dtype=torch.bfloat16, device=dev),   # route-sorted activations (prenorm_into)
        "cg": torch.empty((64,), dtype=torch.int32, device=dev),   # c6q4 cg: per-expert w2 tile counts + need
        "zpos": torch.empty((n,), dtype=torch.int32, device=dev),   # pf3b7 k5pz3: per route, the pad row it zeroes
        "wlg": torch.empty((2 * G * 324,), dtype=torch.int32, device=dev),   # pf4-k5s pl: per-(GEMM, CTA) work-list records
    }


def _b2s_route_into(topk_ids, local_start, rb):
    ids = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
    ls = local_start if local_start.dtype == torch.int32 else local_start.to(torch.int32)
    idc = ids.contiguous()
    cg = rb.get("cg")
    if cg is not None:   # c6q4 cg: the combine gate reads this call's ids / local_start
        rb["ids_c"], rb["ls_c"] = idc, ls
    _ext().route(idc, ls, rb["rows"], rb["rpos"], rb["pinfo"], rb["seg"], rb["flags"], rb["ss"],
                 rb["cnt"], rb["G"], COST, cg if cg is not None else _pf_moe___empty(idc.device, torch.int32),
                 rb["zpos"] if "zpos" in rb else _pf_moe___empty(idc.device, torch.int32), rb["wlg"])   # pf3b7 k5pz3; pf4-k5s pl
    return rb


_EMPTY = {}


def _pf_moe___empty(dev, dtype):
    k = (str(dev), dtype)
    if k not in _EMPTY:
        _EMPTY[k] = torch.empty((0,), dtype=dtype, device=dev)
    return _EMPTY[k]


def prenorm(p, w_pre, pdl=0):
    """Pre-expert RMSNorm into a plain [T, 4096] bf16 tensor (= the stack's prenorm numerics)."""
    x = torch.empty((p.shape[0], D), dtype=torch.bfloat16, device=p.device)
    _ext().prenorm(p, w_pre, _pf_moe___empty(p.device, torch.bfloat16), _pf_moe___empty(p.device, torch.int32), x, int(pdl),
                   _pf_moe___empty(p.device, torch.int32))
    return x


def _b2s_prenorm_into(p, w_pre, rb, pdl=0, also_plain=False):
    """Pre-expert RMSNorm written in route-sorted order: rb['xs'][pos] = BF16(rms(p[t]) * w_pre) for every local route
    position pos of token t (T <= SMALL_T6 path). w_pre = (1 + pre_expert_norm) fp32 [4096]. Returns the plain x too
    when also_plain (else None)."""
    x = torch.empty((p.shape[0], D), dtype=torch.bfloat16, device=p.device) if also_plain else \
        _pf_moe___empty(p.device, torch.bfloat16)
    _ext().prenorm(p, w_pre, rb["xs"], rb["rpos"], x, int(pdl),
                   rb["zpos"] if "zpos" in rb else _pf_moe___empty(p.device, torch.int32))   # pf3b7 k5pz3
    return x if also_plain else None


def _b2s_experts(x, rb, tw, st, xscale=None, pdl13=None):
    """pdl13: None = module default (PDL13); 3 = w13 PDL-launched after its predecessor (waits before reading)."""
    assert xscale is None, "pf_moe b2: the folded-prenorm xscale path is not supported (use prenorm_into)"
    p13 = PDL13 if pdl13 is None else int(pdl13)
    if x is None:
        T = tw.shape[0]
        dev = tw.device
    else:
        T = x.shape[0]
        dev = x.device
    rpad = rb["rows"].shape[0]
    inter = torch.empty((rpad, D), dtype=torch.bfloat16, device=dev)
    y = torch.empty((rpad, D), dtype=torch.bfloat16, device=dev)
    out = torch.empty((T, D), dtype=torch.bfloat16, device=dev)
    xc = None if x is None else (x if x.is_contiguous() else x.contiguous())
    twc = tw if (tw.dtype == torch.float32 and tw.is_contiguous()) else tw.float().contiguous()
    ext = _ext()
    G = rb["G"]
    # separate stream-K partial buffers: with the PDL chain, w2 CTAs run while w13 CTAs still finish their tails
    part13 = torch.empty((G, 128 * 256), dtype=torch.float32, device=dev)
    part2 = torch.empty((G, 128 * 256), dtype=torch.float32, device=dev)
    e32 = _pf_moe___empty(dev, torch.int32)
    cgt = rb["cg"] if ("cg" in rb and "ids_c" in rb) else e32   # c6q4 cg: gate only with this module's route_into
    if xc is None:   # route-sorted activations (prenorm_into): TMA boxes
        ext.gemm(0, st["w13s"], st["gs13"], rb["xs"], rb["rows"], rb["pinfo"], rb["seg"], part13, rb["flags"], inter,
                 rb["ss"], st["postw"], rb["cnt"], G, p13 | 8, e32, rb["wlg"])
    else:
        ext.gemm(0, st["w13s"], st["gs13"], xc, rb["rows"], rb["pinfo"], rb["seg"], part13, rb["flags"], inter,
                 rb["ss"], st["postw"], rb["cnt"], G, p13, e32, rb["wlg"])
    ext.gemm(1, st["w2s"], st["gs2"], inter, rb["rows"], rb["pinfo"], rb["seg"], part2, rb["flags"], y, rb["ss"],
             st["postw"], rb["cnt"], G, PDL2, cgt, rb["wlg"])
    ext.combine(y, rb["rpos"], rb["ss"], twc, st["postw"], out, PDLC, rb.get("ids_c", e32), rb.get("ls_c", e32), cgt)
    return out


# ===================== pf6-moeA r6n (T > SMALL_T6) =====================


_r6_D = 4096
_r6_NLOC = 32
_r6_MSK = 0x81C081C0
# (pair P, lane L) -> bit positions of (m, e0, e1, sign) inside the 32-bit word (P = A register 0..3)
_r6_POS = {
    (0, 0): (6, 7, 8, 15), (0, 1): (22, 23, 24, 31),
    (1, 0): (28, 29, 30, 5), (1, 1): (12, 13, 14, 21),
    (2, 0): (25, 26, 27, 2), (2, 1): (9, 10, 11, 18),
    (3, 0): (3, 4, 0, 1), (3, 1): (19, 20, 16, 17),
}
_r6_IMAD_P, _r6_IMAD_K = 0x001B001B, (1 << 3) + (1 << 8) + (1 << 14)
_r6_E5_BIAS = 16          # E5 = e + 16 for scale = (1 + m/8) * 2^e, e in [-9, 8]
_r6_GS_FIX = 128.0        # A operand = e2m1 * scale * 2^-7
# Schedule cost model (pf7-moeM j2b: pod timings at T=3012, routing from random reference.py-style weights, H200 at
# the 700 W cap; it only orders and sizes the work list, every local route is computed; kind 6 serves
# T > 1536 only): full-tile ns per k64 stage (epilogue amortized) of the classes _r6_CLS (wide 128-row tiles, then
# 256-row tiles, then the tiny 512-row tiles), then ns per tile; w13 then w2; then the stream-K wave limit.
_r6_COST = [677, 615, 559, 460, 799, 676, 619, 751, 2500, 692, 631, 595, 543, 729, 621, 527, 650, 3000, 1000]
# p2cm: per-T cost tables, refit from per-tile-class pod timings (k-loop + epilogue) at T = 3012 with random
# reference.py-style inputs. Like _r6_COST they only order and size the work list; every local route is computed:
# 64 sc + ot = f x measured tile time, f keeping the 256W class at its old model cost. T <= 4096 from the
# T=3012 tile timings (the old table over-costed the 64 / 16 classes ~20% after u6)
_r6_COST_T4 = [677, 599, 541, 462, 770, 629, 490, 633, 2500, 692, 608, 521, 479, 773, 644, 526, 660, 3000, 1000]
_r6_COST_T4_MAX_T = 4096
_r6_NS = (16, 64, 96, 128, 144, 192, 224, 256)   # wgmma shapes (N = 32 and, by default, the tiny N = 16 tiles run on mma.sync)


def _r6__wgmma_src(n):
    nacc = n // 2
    regs = ", ".join(f"%{i}" for i in range(nacc))
    a0 = nacc
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nacc))
    return (
        f"template <> __device__ __forceinline__ void wgmma<{n}>(float* d, const uint32_t* a, uint64_t desc) {{\n"
        f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{a0 + 5}, 0;\\n"\n'
        f'    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, '
        f'{{%{a0}, %{a0 + 1}, %{a0 + 2}, %{a0 + 3}}}, %{a0 + 4}, p, 1, 1, 0;\\n}}\\n"\n'
        f"    : {outs}\n"
        f'    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));\n'
        f"}}\n")


_r6_CUDA_SRC = r"""
#define pf pf7cs0snxz0   // unique C++ namespace: GNU-unique template statics are shared by DSOs with identical symbols
#define PF6_SX PF6_SX_DEF   // w13 on route-sorted activations compiled in
#define PF6_XS PF6_XS_DEF   // folded pre-expert RMSNorm (per-position scale) compiled in
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>

namespace pf {
__device__ __forceinline__ bool elect1() {   // c6u1 u6x: elect.sync one lane of the converged warp
  uint32_t pr;
  asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\nselp.u32 %0, 1, 0, P;\n}\n" : "=r"(pr));
  return pr != 0;
}

constexpr int KD = 4096;
constexpr int NKB = 64;            // k64 stages
constexpr int WCH = 9216;          // weight bytes per (256-row m-block, k64): 4 m64 tiles x 2304
constexpr int TB = 2304;           // per m64 tile per k64: fp4 [128 thr][16 B] + scales [32 row pairs][8 B]
constexpr int NTH = 384;
constexpr int BN = 128;            // max normal piece size (routes): 256-row tiles, 2 m64 tiles per consumer WG
constexpr int BNW = 256;           // max wide piece size (routes): 128-row tiles, 1 m64 tile per consumer WG
constexpr int SLOT = BN * 256;     // fp32 partial slot per CTA (<= 128 accumulators x 256 consumer threads)
constexpr bool TINY_MS = PF_TINYMS;   // tiny 512-row tiles on mma.sync (true) or RS wgmma (false)
constexpr int KSNAP = PF_KSNAP;     // stream-K boundaries never leave a fragment shorter than this (k-stages)
constexpr int TWOFF = 2048;        // tiny tiles: the 2 weight chunks follow the 16-row activation tile in the stage
constexpr int PFD = PF_PFD;        // weight L2 prefetch distance (k-stages ahead of the TMA load)
constexpr int MAXIT = 400;         // work-list capacity per CTA (data-parallel waves + stream-K tail items)
constexpr bool MC2 = PF_MC2;       // w2 on 2-CTA clusters: the pair's shared activation tile is TMA-multicast

// Stage layouts (one ring, slot = the wide layout): normal 256-row tiles [acts 128 x 128 B][weights 9216 B at XB];
// wide 128-row tiles [acts 256 x 128 B][2 m64 weight tiles 4608 B at XBW]; tiny 512-row tiles [acts 16 x 128 B]
// [2 weight chunks at TWOFF].
template <int MODE> struct Cfg {
  static constexpr int XB = BN * 128;
  static constexpr int XBW = BNW * 128;
  static constexpr int STAGE = (XBW + 2 * TB + 1023) / 1024 * 1024;      // 37888: SW128 tiles need 1024-B alignment
  static constexpr int NST = MODE == 1 ? 4 : 5;
  // staging, max over the geometries; w2 stages <= 128 routes per pass (2 passes for N > 64), so it fits 5 stages
  static constexpr int STG = MODE == 0 ? BNW * 72 * 2 : 256 * 128 * 2;
  static constexpr int RED = MODE == 0 ? BNW * 4 : 0;                     // MODE 0: route scales (XS)
  static constexpr int SMEM = NST * STAGE + STG + 2 * NST * 8 + 64 + RED + 1024;
};

struct GP {
  const uint8_t* W;
  const float* gs;
  const __nv_bfloat16* X;
  const int* rows;           // MODE 0: token per padded position (-1 = pad)
  const int4* pinfo;         // per piece: (expert, first position, N, 0)
  const int2* seg;           // per CTA: segment start (tile, k-stage); seg[G] = (NT, 0)
  float* part;               // [G][SLOT] fp32 partial accumulators (stream-K)
  int* flags;                // [G] partial-ready flags (zeroed by route_k)
  const int* kdp;            // from route_k: data-parallel waves K, small tiles n2, tiles NT, large pieces P1
  __nv_bfloat16* out;
  const float* xs;           // MODE 0, XS builds: per-POSITION scale (pre-expert RMSNorm folded: g, u *= xs[pos])
  int MB;
  int hyb;                   // c6q3: MODE 0 gather kernels: narrow / tiny pieces from the route-sorted copy (xmap)
  int zrow;                  // pf3b3 pz0: first of 128 zero rows appended to X (wide pad slots read them); -1 off
};

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ uint32_t mbar_try(uint32_t bar, uint32_t ph) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(ph) : "memory");
  return ok;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t ph) {
  if (mbar_try(bar, ph)) return;
  while (!mbar_try(bar, ph)) {
  }
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, uint32_t srcsz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(srcsz) : "memory");
}
__device__ __forceinline__ void cp_async16f(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;" ::: "memory"); }
__device__ __forceinline__ void cp_async_arrive_noinc(uint32_t bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_2d_mc(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar,
                                          uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               " [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "h"(mask) : "memory");
}
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
// arrive on the barrier at the same CTA-relative smem offset in cluster CTA `peer`
__device__ __forceinline__ void mbar_arrive_peer(uint32_t bar, uint32_t peer) {
  asm volatile("{\n.reg .b32 ra;\nmapa.shared::cluster.u32 ra, %0, %1;\n"
               "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [ra];\n}" :: "r"(bar), "r"(peer) : "memory");
}

__device__ __forceinline__ void w2_tma_store(const CUtensorMap* map, uint32_t src, int col, int row) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];"
               :: "l"((uint64_t)map), "r"(src), "r"(col), "r"(row) : "memory");
}
__device__ __forceinline__ void w2_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
__device__ __forceinline__ void w2_wait_read() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
__device__ __forceinline__ void w2_wait_all() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void w2_fence() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

// tensor maps of the [rows, 4096] bf16 activations with half-tile boxes (8, 16, 32, 48, 64, 96, 128 rows) for MC2
struct XMaps { CUtensorMap m[7]; };
// W2 output maps: 64 features x {8,16,32,48,64,96,128} routes.
struct YMaps { CUtensorMap m[8]; };
__device__ __forceinline__ int half_map(int N) {   // N = 16, 32, 64, 96, 128, 192, 256 -> 0..6
  return N == 16 ? 0 : N == 32 ? 1 : N == 64 ? 2 : N == 96 ? 3 : N == 128 ? 4 : N == 192 ? 5 : 6;
}
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void stsm4t(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void stsm2t(uint32_t addr, uint32_t r0, uint32_t r1) {
  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
               :: "r"(addr), "r"(r0), "r"(r1) : "memory");
}
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *(uint32_t*)&h;
}
__device__ __forceinline__ float tanh_fast(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
// bf16x2 {lo, lo} / {hi, hi} of a scale pair: ptxas folds these into HMUL2's .H0_H0 / .H1_H1 operand selectors
__device__ __forceinline__ uint32_t bc_lo(uint32_t v) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\nmov.b32 %0, {l, l};\n}" : "=r"(d) : "r"(v));
  return d;
}
__device__ __forceinline__ uint32_t bc_hi(uint32_t v) {
  uint32_t d;
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %1;\nmov.b32 %0, {h, h};\n}" : "=r"(d) : "r"(v));
  return d;
}
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
}
// s1p: programmatic dependent launch (w13 -> w2)
__device__ __forceinline__ void pdl_wait6() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_launch6() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void bar_cons() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
__device__ __forceinline__ int cta_id() {   // re-read at the point of use (keeps it out of the k-loop's registers)
  int v;
  asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(v));
  return v;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
// m9: piece-info prefetch (read-only for the kernel's lifetime: written by route_k before the launch)
__device__ __forceinline__ int4 ldnc4(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.v4.s32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void st_release(int* p, int v) {
  asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

// K-major, 128B-swizzled B tile: rows of 128 B, 8-row atoms 1024 B apart.
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {
  uint64_t d = (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}

template <int N> __device__ __forceinline__ void wgmma(float* d, const uint32_t* a, uint64_t desc);
WGMMA_DEFS

// 8 E2M1 codes -> 4 bf16x2 A registers (e2m1 * 2^-126 exact), then x block scale (bf16x2 pair, exact).
__device__ __forceinline__ void dq(uint32_t w, uint32_t pg, uint32_t pg8, uint32_t* a) {
  const uint32_t M = 0x81C081C0u;
  const uint32_t r0 = w & M;
  const uint32_t r1 = __funnelshift_l(w, w, 10) & M;
  const uint32_t r2 = __funnelshift_l(w, w, 13) & M;
  const uint32_t r3 = ((w & 0x001B001Bu) * 0x4108u) & M;
  a[0] = hmul2(r0, pg);
  a[1] = hmul2(r1, pg8);
  a[2] = hmul2(r2, pg);
  a[3] = hmul2(r3, pg8);
}

// One tile part (piece of N <= 128 routes starting at position pos0, m-block of 256 rows, k-stages [ks, ke)) on the
// two consumer WGs: K loop, then (ks > 0) partial write + flag, or (ks == 0) fixup of the later parts + epilogue.
// MS = true (small pieces, N <= 32): per-warp mma.sync m16n8k16 instead of wgmma. The dequantized weight registers
// are exactly mma.sync's A fragment (= the wgmma RS per-warp fragment), the routes come in by ldmatrix from the same
// SW128 tile, and the accumulators land in the wgmma layout, so the epilogue is shared. No wgmma pipeline: the
// dequant does not contend with in-flight RS HGMMAs, which dominates small-N tiles.
// Q = m64 tiles per consumer WG: 2 (256-row tile) or 4 (tiny 512-row tile of a <= 16-route piece: each WG dequantizes
// a whole 256-row m-block per stage, twice the independent work per warp; the stage holds 2 weight chunks at TWOFF).
template <int MODE, int N, bool MS, int Q, bool XS, bool SX>
__device__ __forceinline__ void consume_tile(const GP& p, uint8_t* sm, uint32_t sbase, uint32_t bar0, int cw, int tid,
                                             int pos0, int mb, int h, int e, int ks, int ke, int& s, uint32_t& ph,
                                             int na, const YMaps& ymap) {
  using C = Cfg<MODE>;
  static_assert(Q == 2 || (Q == 1 && !MS) || (Q == 4 && N == 16), "tile geometry");
  constexpr bool MCK = (MODE == 1 || SX) && MC2;   // this kernel runs on 2-CTA clusters (activation multicast)
  constexpr int FPT = 64 * Q;           // MODE 0: intermediate features per tile (gate / up rows interleaved)
  constexpr int OPT = 128 * Q;          // MODE 1: outputs per tile
  const int ct = tid - 128;
  const int lt = tid & 127;
  const int wq = lt >> 5, lane = lt & 31, g = lane >> 2, t4 = lane & 3;
  float acc[Q][N / 2];
  const float sc = __ldg(p.gs + e);     // issued at tile start: off the epilogue's critical path
  // XS (folded pre-expert RMSNorm): the per-POSITION scale p.xs[pos] is copied into smem by cp.async at tile start
  // (only items that run the epilogue), so no register is held across the k-loop; waited for before the epilogue.
  float* sxs0 = (float*)(sm + C::NST * C::STAGE + C::STG + 2 * C::NST * 8 + 64);   // MODE 0: the w2 RED area is free
  if (MODE == 0 && XS && ks == 0 && ct < N) cp_async4(su32(sxs0 + ct), p.xs + pos0 + ct);
#pragma unroll
  for (int q = 0; q < Q; ++q)
#pragma unroll
    for (int i = 0; i < N / 2; ++i) acc[q][i] = 0.f;
  if constexpr (MS) {
    const int rr = (lane & 7) + ((lane >> 4) << 3), ch = (lane >> 3) & 1;   // ldmatrix row (route) / k-chunk parity
    const bool half = N == 16 && na <= 8;   // tiny expert with <= 8 routes: its second n8 block is all padding
#pragma unroll 1
    for (int kb = ks; kb < ke; ++kb) {
      mbar_wait(bar0 + 8 * s, ph);
      const uint32_t xs = sbase + s * C::STAGE;
      const uint32_t wb = Q == 4 ? xs + TWOFF + cw * WCH : xs + C::XB + (2 * cw) * TB;
      uint4 wv[Q];
      uint2 sv[Q];
#pragma unroll
      for (int q = 0; q < Q; ++q) {
        wv[q] = lds128(wb + q * TB + lt * 16);
        sv[q] = lds64(wb + q * TB + 2048 + (wq * 8 + g) * 8);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t af[Q][4];
#pragma unroll
        for (int q = 0; q < Q; ++q) {
          const uint32_t w = j == 0 ? wv[q].x : j == 1 ? wv[q].y : j == 2 ? wv[q].z : wv[q].w;
          const uint32_t sw = j < 2 ? sv[q].x : sv[q].y;
          const uint32_t pv = __byte_perm(sw, 0, (j & 1) ? 0x4342 : 0x4140) * 16u + 0x73007300u;   // (row g, row g + 8)
          dq(w, bc_lo(pv), bc_hi(pv), af[q]);
        }
        uint32_t bfr[N / 16][4];
#pragma unroll
        for (int g16 = 0; g16 < N / 16; ++g16) {
          const int r = 16 * g16 + rr;
          ldsm4(xs + (uint32_t)(r * 128 + (((2 * j + ch) ^ (r & 7)) << 4)), bfr[g16]);
        }
#pragma unroll
        for (int q = 0; q < Q; ++q)
#pragma unroll
          for (int nb = 0; nb < N / 8; ++nb)
            if (nb == 0 || !half)
              mma16816(&acc[q][4 * nb], af[q], bfr[nb >> 1][2 * (nb & 1)], bfr[nb >> 1][2 * (nb & 1) + 1]);
      }
      if (lane == 0) {   // this warp's reads of the stage are complete
        mbar_arrive(bar0 + 8 * (C::NST + s));
        if (MCK) mbar_arrive_peer(bar0 + 8 * (C::NST + s), cluster_rank() ^ 1u);
      }
      if (++s == C::NST) { s = 0; ph ^= 1u; }
    }
  } else {
  uint32_t a[2][Q][4];
  int prev = -1;
#pragma unroll 1
  for (int kb = ks; kb < ke; ++kb) {
    mbar_wait(bar0 + 8 * s, ph);
    const uint32_t xs = sbase + s * C::STAGE;
    const uint32_t wb = Q == 4 ? xs + TWOFF + cw * WCH : Q == 1 ? xs + C::XBW + cw * TB : xs + C::XB + (2 * cw) * TB;
    uint4 wv[Q];
    uint2 sv[Q];
#pragma unroll
    for (int q = 0; q < Q; ++q) {
      wv[q] = lds128(wb + q * TB + lt * 16);
      sv[q] = lds64(wb + q * TB + 2048 + (wq * 8 + g) * 8);
    }
    const uint64_t d0 = make_desc(xs);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
#pragma unroll
      for (int q = 0; q < Q; ++q) {
        const uint32_t w = j == 0 ? wv[q].x : j == 1 ? wv[q].y : j == 2 ? wv[q].z : wv[q].w;
        const uint32_t sw = j < 2 ? sv[q].x : sv[q].y;
        const uint32_t pv = __byte_perm(sw, 0, (j & 1) ? 0x4342 : 0x4140) * 16u + 0x73007300u;   // (row g, row g + 8)
        dq(w, bc_lo(pv), bc_hi(pv), a[j & 1][q]);
      }
      wg_fence();
#pragma unroll
      for (int q = 0; q < Q; ++q) wgmma<N>(acc[q], a[j & 1][q], d0 + 2 * j);
      wg_commit();
      wg_wait<1>();
      if (j == 0 && prev >= 0 && lane == 0) {
        mbar_arrive(bar0 + 8 * (C::NST + prev));
        if (MCK) mbar_arrive_peer(bar0 + 8 * (C::NST + prev), cluster_rank() ^ 1u);
      }
    }
    prev = s;
    if (++s == C::NST) { s = 0; ph ^= 1u; }
  }
  wg_wait<0>();
  if (lane == 0) {
    mbar_arrive(bar0 + 8 * (C::NST + prev));
    if (MCK) mbar_arrive_peer(bar0 + 8 * (C::NST + prev), cluster_rank() ^ 1u);
  }
  }

  const int b = cta_id();
  // MC2 (w2): the schedule is per cluster (pairs of CTAs, same segments); CTA (c, r) adds the parts of CTAs (c', r)
  const int sb = MCK ? (b >> 1) : b, sr = MCK ? (b & 1) : 0;
  const int sm2 = MCK ? 2 : 1;
  if (ks > 0) {
    // ---------------- later part of a split tile: fp32 partial -> slot b, then the flag (release)
    float4* dst = (float4*)(p.part + (size_t)b * SLOT);
#pragma unroll
    for (int q = 0; q < Q; ++q)
#pragma unroll
      for (int m = 0; m < N / 8; ++m)
        __stcg(dst + (q * (N / 8) + m) * 256 + ct,
               make_float4(acc[q][4 * m], acc[q][4 * m + 1], acc[q][4 * m + 2], acc[q][4 * m + 3]));
    bar_cons();
    if (ct == 0) st_release(p.flags + b, 1);   // c6s3 fen: bar_cons + gpu-scope release (cumulative), no extra fence.sc
    return;
  }
  if (ke < NKB) {
    // ---------------- first part of a split tile: add the later parts (CTAs b+1, ... that start inside tile t)
    const int t = p.seg[sb + 1].x;   // linear position of this CTA's last (split) tile
#pragma unroll 1
    for (int sp = sb + 1;; ++sp) {
      const int2 st0 = p.seg[sp], st1 = p.seg[sp + 1];
      if (st0.x != t) break;                                   // (defensive) sp does not start inside tile t
      if (!(st0.x == st1.x && st0.y == st1.y)) {               // empty segments write nothing
        if (ct == 0) {
          while (ld_acquire(p.flags + sp * sm2 + sr) == 0) {
          }
        }
        bar_cons();
        const float4* src = (const float4*)(p.part + (size_t)(sp * sm2 + sr) * SLOT);
        constexpr int GM = Q == 4 ? 4 : Q == 2 ? 8 : 16;  // 16 float4 loads in flight per group (64 registers)
#pragma unroll
        for (int m0 = 0; m0 < N / 8; m0 += GM) {
          float4 v[Q][GM];
#pragma unroll
          for (int q = 0; q < Q; ++q)
#pragma unroll
            for (int mm = 0; mm < GM; ++mm)
              if (m0 + mm < N / 8) v[q][mm] = __ldcg(src + (q * (N / 8) + m0 + mm) * 256 + ct);
#pragma unroll
          for (int q = 0; q < Q; ++q)
#pragma unroll
            for (int mm = 0; mm < GM; ++mm)
              if (m0 + mm < N / 8) {
                acc[q][4 * (m0 + mm)] += v[q][mm].x;
                acc[q][4 * (m0 + mm) + 1] += v[q][mm].y;
                acc[q][4 * (m0 + mm) + 2] += v[q][mm].z;
                acc[q][4 * (m0 + mm) + 3] += v[q][mm].w;
              }
          asm volatile("" ::: "memory");
        }
      }
      if (st1.x != t) break;                                   // sp ends after tile t: no further parts
    }
  }

  // ---------------- epilogue (N valid columns; pad rows inside a piece are never read downstream)
  // Staging via stmatrix.trans: thread (g, t4) holds (row g, routes 8 jj + 2 t4, +1) of each 8x8 block, which the
  // transposed store writes as smem rows = routes, 8 features (16 B) per row: one STSM.x4 per 4 route chunks.
  __nv_bfloat16* stg = (__nv_bfloat16*)(sm + C::NST * C::STAGE);
  const uint32_t stg_s = sbase + C::NST * C::STAGE;
  float* sxs = (float*)(sm + C::NST * C::STAGE + C::STG + 2 * C::NST * 8 + 64);   // MODE 0: the w2 RED area is free
  if (MODE == 0 && XS) {   // g16 XSV: this thread's per-position scale landed; v = gs * r in place, once per tile
    cp_async_wait_all();
    if (ct < N) sxs[ct] = sc * sxs[ct];
  }
  if (ct == 0) w2_wait_read();   // g16 TSE: MODE 0 tiles are TMA-stored too (staging free again)
  bar_cons();
  if (MODE == 0) {
    const float hs = 0.5f * sc;
#pragma unroll
    for (int q = 0; q < Q; ++q) {
      const int fb = 32 * (Q * cw + q) + 8 * wq;   // 8 features of this warp's m16 slab (gate rows g, up rows g + 8)
#pragma unroll
      for (int i = 0; i < (N + 16) / 32; ++i) {
        uint32_t r[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int jj = 4 * i + k;
          if (jj < N / 8) {
            // silu(g) * u with g = acc * sc (* xs[token]): h = g / 2, silu(g) = h * (1 + tanh(h))
            float hs0 = hs, hs1 = hs, sc0 = sc, sc1 = sc;
            if (XS) {   // g16 XSV: v = gs * r per column (in smem): hs * r = 0.5 v, gs * r = v
              const float v0 = sxs[8 * jj + 2 * t4], v1 = sxs[8 * jj + 2 * t4 + 1];
              hs0 = 0.5f * v0; hs1 = 0.5f * v1; sc0 = v0; sc1 = v1;
            }
            const float h0 = acc[q][4 * jj] * hs0, h1 = acc[q][4 * jj + 1] * hs1;
            const float s0 = fmaf(h0, tanh_fast(h0), h0) * acc[q][4 * jj + 2] * sc0;
            const float s1 = fmaf(h1, tanh_fast(h1), h1) * acc[q][4 * jj + 3] * sc1;
            r[k] = pack_bf2(s0, s1);
          } else {
            r[k] = 0u;
          }
        }
        const int n = 8 * (4 * i + (lane >> 3)) + (lane & 7);
        if (4 * i + 4 <= N / 8) {   // g16 TSE: 128B-swizzled rectangles [fb / 64][route][128 B]
          stsm4t(stg_s + (uint32_t)(((fb >> 6) * N + n) * 128 + ((((fb & 63) >> 3) ^ (n & 7)) << 4)), r[0], r[1],
                 r[2], r[3]);
        } else {
          const int n2 = (n & 15) + 32 * i;
          stsm2t(stg_s + (uint32_t)(((fb >> 6) * N + n2) * 128 + ((((fb & 63) >> 3) ^ (n2 & 7)) << 4)), r[0], r[1]);
        }
      }
    }
    w2_fence();   // g16 TSE: generic-proxy staging writes -> async proxy
    bar_cons();
    if (ct == 0) {
      constexpr int mi = N == 16 ? 0 : N == 64 ? 1 : N == 96 ? 2 : N == 128 ? 3 : N == 144 ? 4 : N == 192 ? 5 : N == 224 ? 6 : 7;
      const int col0 = 128 * mb + (Q == 1 ? 64 * h : 0);
#pragma unroll
      for (int rr = 0; rr < FPT / 64; ++rr) w2_tma_store(&ymap.m[mi], stg_s + (uint32_t)(rr * N * 128), col0 + 64 * rr, pos0);
      w2_commit();
    }
  } else {
    // Exact same FP32 scale and BF16 rounding as the scalar-store epilogue.
    // Each pass is split into 64-feature rectangles, each SW128 in shared memory.
    constexpr int NCH = (N + 31) / 32;
    constexpr int NPASS = 1;
    constexpr int H0 = NPASS == 2 ? (NCH + 1) / 2 : NCH;
#pragma unroll
    for (int pass = 0; pass < NPASS; ++pass) {
      const int c0 = pass == 0 ? 0 : H0, c1 = pass == 0 ? H0 : NCH;
      const int rb = 32 * c0;
      const int nr = (32 * c1 < N ? 32 * c1 : N) - rb;
      if (pass > 0) { if (ct == 0) w2_wait_read(); bar_cons(); }
#pragma unroll
      for (int q = 0; q < Q; ++q) {
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
          const int ob = 64 * (Q * cw + q) + 16 * wq + 8 * hi;
#pragma unroll
          for (int i = c0; i < c1; ++i) {
            uint32_t r[4];
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
              const int jj = 4 * i + kk;
              r[kk] = jj < N / 8 ? pack_bf2(acc[q][4 * jj + 2 * hi] * sc, acc[q][4 * jj + 2 * hi + 1] * sc) : 0u;
            }
            const int n = 8 * (4 * i + (lane >> 3)) + (lane & 7) - rb;
            const int row = 4 * i + 4 <= N / 8 ? n : ((n & 15) + 32 * i - rb);
            const uint32_t addr = stg_s + (uint32_t)((ob >> 6) * nr * 128 + row * 128 +
                                                   (((ob & 63) ^ ((row & 7) * 8)) * 2));
            if (4 * i + 4 <= N / 8) stsm4t(addr, r[0], r[1], r[2], r[3]);
            else stsm2t(addr, r[0], r[1]);
          }
        }
      }
      w2_fence();
      bar_cons();
      if (ct == 0) {
        const int mi = nr == 16 ? 0 : nr == 64 ? 1 : nr == 96 ? 2 : nr == 128 ? 3 : nr == 144 ? 4 : nr == 192 ? 5 : nr == 224 ? 6 : 7;
#pragma unroll
        for (int col = 0; col < OPT; col += 64)
          w2_tma_store(&ymap.m[mi], stg_s + (uint32_t)((col / 64) * nr * 128),
                       256 * mb + (Q == 1 ? 128 * h : 0) + col, pos0 + rb);
        w2_commit();
      }
    }
  }
}

template <int MODE, bool XS, bool SX>
__global__ void __launch_bounds__(NTH, 1) gemm_k(const GP p, const __grid_constant__ CUtensorMap xmap,
                                               const __grid_constant__ CUtensorMap xmap16,
                                               const __grid_constant__ CUtensorMap xmap256,
                                               const __grid_constant__ XMaps hmap, const __grid_constant__ YMaps ymap) {
  // w2 (and w13 on route-sorted activations, SX): activation rows are contiguous: one TMA box per stage
  constexpr bool XTMA = MODE == 1 || SX;
  constexpr bool MC = XTMA && MC2;   // this launch is on 2-CTA clusters (pairs share the activation tile)
  using C = Cfg<MODE>;
  extern __shared__ uint8_t smraw[];
  uint8_t* sm = (uint8_t*)(((uintptr_t)smraw + 1023) & ~(uintptr_t)1023);
  const uint32_t sbase = su32(sm);
  const uint32_t bar0 = sbase + C::NST * C::STAGE + C::STG;
  const int tid = threadIdx.x;
  // this CTA's work list (built once by thread 0): (tile, k-stage begin, k-stage end) per item
  __shared__ int wl[MAXIT];   // item = h << 29 | piece << 18 | m-block << 13 | ks << 7 | ke
  __shared__ int nwl;
  if constexpr (MODE == 0) pdl_launch6();   // s1p: w2 may launch now (it gets SMs as our CTAs exit)
  const uint32_t rk = MC ? cluster_rank() : 0u;   // MC: rank in the 2-CTA cluster
  if (tid < 32) {   // warp 0 builds the work list in parallel (the same list as a serial thread-0 loop)
    if (tid == 0) {
    for (int s = 0; s < C::NST; ++s) {
      mbar_init(bar0 + 8 * s, XTMA ? 1 : 129);
      mbar_init(bar0 + 8 * (C::NST + s), MC ? 16 : 8);   // MC: both CTAs' consumers release a slot
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    // MC: the schedule unit is a cluster (G / 2 of them) and a position is a PAIR of tiles of one piece (wide: both
    // 128-row halves of an m-block; normal / small: m-blocks 2 m, 2 m + 1; tiny: tiny tiles 2 m, 2 m + 1); rank r takes
    // tile r of the pair. Both CTAs build the same list, so their rings stay in lockstep.
    const int G = MC ? (int)gridDim.x / 2 : (int)gridDim.x, b = MC ? (int)blockIdx.x / 2 : (int)blockIdx.x;
    const int2 a0 = p.seg[b], a1 = p.seg[b + 1];
    const int K = p.kdp[0];
    const uint32_t n2 = (uint32_t)p.kdp[1], NT = (uint32_t)p.kdp[2], MB = (uint32_t)p.MB;
    // linear position -> (sorted piece, m-block, half): classes 0..6 = sizes 256W, 192W, 128, 96, 64, 32, 16 (pieces
    // sorted by class). List L1 = classes 0-4, list L2 = classes 5-6, merged uniformly (Bresenham) so every wave mixes
    // dequant-bound small tiles with MMA-bound large ones. Tiles per piece: wide 2 MB (128-row halves), tiny MB / 2
    // (m-block pairs), else MB.
    auto item = [&](uint32_t pos, int ks, int ke) {
      const uint32_t c2 = pos * n2 / NT, c2n = (pos + 1) * n2 / NT;
      int k;
      uint32_t j;
      constexpr int NC = 8, NW = 4;   // classes (the last = tiny), wide classes 0 .. NW - 1
      if (c2n > c2) {
        k = NC - 1;
        j = c2;
      } else {
        j = pos - c2;
        k = 0;
        while (k < NC - 2 && j >= (uint32_t)p.kdp[3 + k]) { j -= (uint32_t)p.kdp[3 + k]; ++k; }
      }
      uint32_t tpp = k < NW ? 2 * MB : k == NC - 1 ? MB / 2 : MB;
      if (MC) tpp >>= 1;
      const uint32_t pi = (uint32_t)p.kdp[3 + NC + k] + j / tpp, sub0 = j % tpp;
      const uint32_t sub = MC ? 2 * sub0 + rk : sub0;   // MC: this CTA's tile of the pair
      const uint32_t mb = k < NW ? sub >> 1 : k == NC - 1 ? 2 * sub : sub, h = k < NW ? sub & 1 : 0;
      return (int)((h << 29) | (pi << 18) | (mb << 13) | ((uint32_t)ks << 7) | (uint32_t)ke);
    };
    const uint32_t lmask = (1u << tid) - 1u;
    int n = 0;
    for (int k0 = 0; k0 < K; k0 += 32) {   // data-parallel waves: pos(k) rises with k, the valid k are a prefix
      const int k = k0 + tid;
      const uint32_t pos = (uint32_t)(k * G + ((k & 1) ? G - 1 - b : b));
      const bool v = k < K && pos < NT;
      const unsigned m = __ballot_sync(0xffffffffu, v);
      const int i = n + __popc(m & lmask);
      if (v && i < MAXIT) wl[i] = item(pos, 0, NKB);
      n += __popc(m);
    }
    for (int t0 = a0.x; t0 <= a1.x; t0 += 32) {   // stream-K tail segment, compacted in t order
      const int t = t0 + tid;
      const int ks = t == a0.x ? a0.y : 0, ke = t == a1.x ? a1.y : NKB;
      const bool v = t <= a1.x && ks < ke;
      const unsigned m = __ballot_sync(0xffffffffu, v);
      const int i = n + __popc(m & lmask);
      if (v && i < MAXIT) wl[i] = item((uint32_t)t, ks, ke);
      n += __popc(m);
    }
    if (n >= MAXIT) __trap();   // schedule longer than the work-list capacity
    if (tid == 0) nwl = n;
  }
  if constexpr (MC) cluster_sync();   // both CTAs' barriers are initialized before any multicast / remote arrive
  else __syncthreads();
  // s1p: w2 is PDL-launched after w13: every thread waits for w13's completion (its inter rows and its use of
  // `part`) here; only the prologue above (smem + route_k's tables) ran during the w13 tail
  if constexpr (MODE == 1) pdl_wait6();
  else if (p.hyb) pdl_wait6();   // cp_seams0 snx: w13 is PDL-launched right after prenorm_k (x + xsrt; no sortn_k)
  const int wg = tid >> 7;
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    const uint32_t sb_ = (su32(smraw) + 1023u) & ~1023u;   // c6u1: == sbase (1 KB-aligned window), no S2UR
    const uint32_t b0_ = sb_ + C::NST * C::STAGE + C::STG;   // == bar0
    const int lt = tid;
    const int c = lt & 7, r0 = lt >> 3;
    constexpr int RPT = BNW / 16;   // rows per thread (wide tiles: 16; normal: 8; tiny: 1)
    const uint32_t dsw = (uint32_t)((c ^ (r0 & 7)) << 4);
    int s = 0;
    uint32_t ph = 0;
    bool hw = false;   // c6q3 hp: griddepcontrol.wait done
#pragma unroll 1
    for (int it = 0; it < nwl; ++it) {
      const int w = wl[it];
      const int h = (w >> 29) & 1, pi = (w >> 18) & 2047, mb = (w >> 13) & 31, ks = (w >> 7) & 63, ke = w & 127;
      const int4 pf = p.pinfo[pi];
      const int e = pf.x, pos0 = pf.y, N = pf.z;
      const bool wide = N > BN;
      const uint8_t* wsrc = p.W + (size_t)(e * p.MB + mb) * (size_t)(NKB * WCH) + (wide ? h * 2 * TB : 0);
      if (XTMA) {
        if (lt < 32) {   // c6u1 u6x: the whole warp 0 runs the TMA lane with shfl-uniform operands; one elected lane issues
          const int ku = __shfl_sync(0xffffffffu, ks, 0), keu = __shfl_sync(0xffffffffu, ke, 0);
          const int p0u = __shfl_sync(0xffffffffu, pos0, 0), Nu = __shfl_sync(0xffffffffu, N, 0);
          const bool wdu = Nu > BN;
          const uint8_t* wsu = (const uint8_t*)__shfl_sync(0xffffffffu, (unsigned long long)wsrc, 0);
#pragma unroll 1
          for (int kb = ku; kb < min(keu, ku + PFD); ++kb) if (lt == 0) prefetch_l2(wsu + (size_t)kb * WCH, WCH);
#pragma unroll 1
          for (int kb = ku; kb < keu; ++kb) {
            if (PFD > 0 && kb + PFD < keu && lt == 0) prefetch_l2(wsu + (size_t)(kb + PFD) * WCH, WCH);
            const uint32_t xs = sb_ + s * C::STAGE, fb_ = b0_ + 8 * s;   // c6u1 h6x: issue operands before the slot wait
            const uint8_t* wk_ = wsu + (size_t)kb * WCH;
            const int kx_ = kb * 64;
            asm volatile("" :: "r"(xs), "r"(fb_), "l"(wk_), "r"(kx_));
            mbar_wait(b0_ + 8 * (C::NST + s), ph ^ 1u);
            if (elect1()) {
            if (MC) {   // pair tile: this CTA loads its half of the Nu activation rows into BOTH CTAs
              const uint32_t wbytes = Nu == 16 ? 2 * WCH : wdu ? 2 * TB : WCH;
              mbar_expect_tx(fb_, wbytes + (uint32_t)Nu * 128u);
              if (Nu == 16) {
                bulk_g2s(xs + TWOFF, wk_, WCH, fb_);
                bulk_g2s(xs + TWOFF + WCH, (wk_ + (size_t)NKB * WCH), WCH, fb_);
              } else {
                bulk_g2s(xs + (wdu ? C::XBW : C::XB), wk_, wdu ? 2 * TB : WCH, fb_);
              }
              const int hr = Nu >> 1;
              tma_2d_mc(xs + rk * (uint32_t)hr * 128u, &hmap.m[half_map(Nu)], kx_, p0u + (int)rk * hr, fb_,
                        (uint16_t)3);
            } else if (Nu == 16) {   // tiny tile: 16 activation rows + the weight chunks of m-blocks mb, mb + 1
              mbar_expect_tx(fb_, 2 * WCH + 16 * 128);
              bulk_g2s(xs + TWOFF, wk_, WCH, fb_);
              bulk_g2s(xs + TWOFF + WCH, (wk_ + (size_t)NKB * WCH), WCH, fb_);
              tma_2d(xs, &xmap16, kx_, p0u, fb_);
            } else if (wdu) {   // wdu tile: 256 activation rows + m64 weight tiles 2h, 2h + 1
              mbar_expect_tx(fb_, 2 * TB + (uint32_t)Nu * 128u);
              bulk_g2s(xs + C::XBW, wk_, 2 * TB, fb_);
              if (Nu == 256) {
                tma_2d(xs, &xmap256, kx_, p0u, fb_);
              } else {   // rows 0..127, then the rest (16 / 64 / 96 rows; boxes hmap.m[1 / 4 / 5]) at smem row 128
                tma_2d(xs, &xmap, kx_, p0u, fb_);
                tma_2d(xs + 128u * 128u, &hmap.m[Nu == 144 ? 1 : Nu == 192 ? 4 : 5], kx_, p0u + 128, fb_);
              }
            } else {
              mbar_expect_tx(fb_, WCH + C::XB);
              bulk_g2s(xs + C::XB, wk_, WCH, fb_);
              tma_2d(xs, &xmap, kx_, p0u, fb_);
            }
            }
            __syncwarp();
            if (++s == C::NST) { s = 0; ph ^= 1u; }
          }
        }
        continue;
      }
      if (!wide && p.hyb) {   // c6q3 hybrid: narrow / tiny pieces read route-sorted rows (sortn_k) by TMA at pos0
        if (lt == 0 && !hw) {   // hp: the sorted copy is complete (w13 is PDL-launched after sortn_k)
          pdl_wait6();
          hw = true;
        }
#pragma unroll 1
        for (int kb = ks; kb < ke; ++kb) {
          const uint32_t xs = sbase + s * C::STAGE, fb_ = bar0 + 8 * s;   // c6u1 h6g: issue operands before the slot wait
          const uint8_t* wk_ = wsrc + (size_t)kb * WCH;
          const int kx_ = kb * 64;
          asm volatile("" :: "r"(xs), "r"(fb_), "l"(wk_), "r"(kx_));
          mbar_wait(bar0 + 8 * (C::NST + s), ph ^ 1u);
          if (lt == 0) {
            if (N == 16) {
              mbar_expect_tx(fb_, 2 * WCH + 16 * 128);
              bulk_g2s(xs + TWOFF, wk_, WCH, fb_);
              bulk_g2s(xs + TWOFF + WCH, wk_ + (size_t)NKB * WCH, WCH, fb_);
              tma_2d(xs, &xmap16, kx_, pos0, fb_);
            } else {
              mbar_expect_tx(fb_, WCH + C::XB);
              bulk_g2s(xs + C::XB, wk_, WCH, fb_);
              tma_2d(xs, &xmap, kx_, pos0, fb_);
            }
          }
          cp_async_arrive_noinc(fb_);   // 128 arrivals + the expect_tx one: the gather path's count (129)
          if (++s == C::NST) { s = 0; ph ^= 1u; }
        }
        continue;
      }
      const char* xb = (const char*)p.X + c * 16;
      if (!wide) {   // normal / tiny tiles: r5a's gather (<= 8 rows per thread, byte offsets kept in registers)
        uint32_t ro[8];
        uint32_t padm = 0, usem = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int r = r0 + 16 * i;
          int row = 0;
          if (r < N) {
            usem |= 1u << i;
            row = p.rows[pos0 + r];
            if (row < 0) { padm |= 1u << i; row = 0; }
          }
          ro[i] = (uint32_t)row * (uint32_t)(KD * 2);
        }
#pragma unroll 1
        for (int kb = ks; kb < ke; ++kb) {
          const uint32_t xs = sbase + s * C::STAGE, fb_ = bar0 + 8 * s;   // c6u1 h6g: issue operands before the slot wait
          const uint8_t* wk_ = wsrc + (size_t)kb * WCH;
          const char* xk_ = xb + kb * 128;
          const uint32_t d_ = xs + (uint32_t)(r0 * 128) + dsw;
          asm volatile("" :: "r"(xs), "r"(fb_), "l"(wk_), "l"(xk_), "r"(d_));
          mbar_wait(bar0 + 8 * (C::NST + s), ph ^ 1u);
          if (lt == 0) {
            if (N == 16) {   // tiny tile: the weight chunks of m-blocks mb, mb + 1 after the 16-row activation tile
              mbar_expect_tx(fb_, 2 * WCH);
              bulk_g2s(xs + TWOFF, wk_, WCH, fb_);
              bulk_g2s(xs + TWOFF + WCH, wk_ + (size_t)NKB * WCH, WCH, fb_);
            } else {
              mbar_expect_tx(fb_, WCH);
              bulk_g2s(xs + C::XB, wk_, WCH, fb_);
            }
          }
#pragma unroll
          for (int i = 0; i < 8; ++i)
            if ((usem >> i) & 1u)
              cp_async16(d_ + i * 2048, xk_ + ro[i], ((padm >> i) & 1u) ? 0u : 16u);
          cp_async_arrive_noinc(fb_);
          if (++s == C::NST) { s = 0; ph ^= 1u; }
        }
        continue;
      }
      // wide tiles (N = 192 / 256): up to 16 rows per thread. The rows' 32-bit byte offsets stay in registers (pad
      // rows -> token row 0: pad columns are computed but never read downstream, so no zero-fill predicates); per
      // row and stage one 64-bit add + one LDGSTS with an immediate smem offset (rows r0 + 16 i share the swizzle).
      uint32_t ro[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int r = r0 + 16 * i;
        const int row = r < N ? p.rows[pos0 + r] : 0;
        // pad rows gather a DISTINCT valid row of this piece: a wide piece has >= 129 routes, so pads only occur at
        // r >= 128 (i >= 8) and row r - 128 (i - 8) is real; pointing every pad at token 0 made an L2 hot spot
        // (57 pads -> one 192W tile 45% slower at T = 753)
        ro[i] = (i >= 8 && row < 0)   // pf3b3 pz0: pad slot r -> zero row zrow + r - 128 (else: a real row)
                    ? (p.zrow >= 0 ? (uint32_t)(p.zrow + r - 128) * (uint32_t)(KD * 2) : ro[i >= 8 ? i - 8 : 0])
                    : (uint32_t)max(row, 0) * (uint32_t)(KD * 2);
      }
      const int nrt = N >> 4;   // warp-uniform rows per thread: 9 (144W), 12 (192W), 14 (224W), 16 (256W)
      const uint32_t dst0 = (uint32_t)(r0 * 128) + dsw;
#pragma unroll 1
      for (int kb = ks; kb < ke; ++kb) {
        const uint32_t xs = sbase + s * C::STAGE, fb_ = bar0 + 8 * s;   // c6u1 h6g: issue operands before the slot wait
        const uint8_t* wk_ = wsrc + (size_t)kb * WCH;
        const char* xk = xb + (uint32_t)kb * 128u;
        const uint32_t d = xs + dst0;
        asm volatile("" :: "r"(fb_), "l"(wk_), "l"(xk), "r"(d));
        mbar_wait(bar0 + 8 * (C::NST + s), ph ^ 1u);
        if (lt == 0) {   // m64 weight tiles 2h, 2h + 1 after the 256-row activation tile
          mbar_expect_tx(fb_, 2 * TB);
          bulk_g2s(xs + C::XBW, wk_, 2 * TB, fb_);
        }
        if (nrt == 16) {   // 256W: one straight run of 16 LDGSTS
#pragma unroll
          for (int i = 0; i < 16; ++i) cp_async16f(d + i * 2048, xk + ro[i]);
        } else {
#pragma unroll
          for (int i = 0; i < 9; ++i) cp_async16f(d + i * 2048, xk + ro[i]);
          if (nrt > 9) {
#pragma unroll
            for (int i = 9; i < 12; ++i) cp_async16f(d + i * 2048, xk + ro[i]);
          }
          if (nrt > 12) {
#pragma unroll
            for (int i = 12; i < 14; ++i) cp_async16f(d + i * 2048, xk + ro[i]);
          }
        }
        cp_async_arrive_noinc(fb_);
        if (++s == C::NST) { s = 0; ph ^= 1u; }
      }
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
    const int cw = wg - 1;
    int s = 0;
    uint32_t ph = 0;
    int4 pfn = make_int4(0, 0, 0, 0);   // m9: the next item's piece info, loaded one item ahead
    if (nwl > 0) pfn = ldnc4(p.pinfo + ((wl[0] >> 18) & 2047));
#pragma unroll 1
    for (int it = 0; it < nwl; ++it) {
      const int w = wl[it];
      const int h = (w >> 29) & 1, pi = (w >> 18) & 2047, mb = (w >> 13) & 31, ks = (w >> 7) & 63, ke = w & 127;
      const int4 pf = pfn;
      if (it + 1 < nwl) pfn = ldnc4(p.pinfo + ((wl[it + 1] >> 18) & 2047));
      const int e = pf.x, pos0 = pf.y, N = pf.z, na = pf.w;
      switch (N >> 4) {   // 5 wgmma shapes + 2 mma.sync tiles: more wgmma instantiations degrade ptxas's k-loops
        case 1: consume_tile<MODE, 16, TINY_MS, 4, XS, SX>(p, sm, sbase, bar0, cw, tid, pos0, mb, h, e, ks, ke, s, ph, na, ymap); break;
        case 4: consume_tile<MODE, 64, false, 2, XS, SX>(p, sm, sbase, bar0, cw, tid, pos0, mb, h, e, ks, ke, s, ph, na, ymap); break;
        case 6: consume_tile<MODE, 96, false, 2, XS, SX>(p, sm, sbase, bar0, cw, tid, pos0, mb, h, e, ks, ke, s, ph, na, ymap); break;
        case 8: consume_tile<MODE, 128, false, 2, XS, SX>(p, sm, sbase, bar0, cw, tid, pos0, mb, h, e, ks, ke, s, ph, na, ymap); break;
        case 9: consume_tile<MODE, 144, false, 1, XS, SX>(p, sm, sbase, bar0, cw, tid, pos0, mb, h, e, ks, ke, s, ph, na, ymap); break;
        case 12: consume_tile<MODE, 192, false, 1, XS, SX>(p, sm, sbase, bar0, cw, tid, pos0, mb, h, e, ks, ke, s, ph, na, ymap); break;
        case 14: consume_tile<MODE, 224, false, 1, XS, SX>(p, sm, sbase, bar0, cw, tid, pos0, mb, h, e, ks, ke, s, ph, na, ymap); break;
        default: consume_tile<MODE, 256, false, 1, XS, SX>(p, sm, sbase, bar0, cw, tid, pos0, mb, h, e, ks, ke, s, ph, na, ymap); break;
      }
    }
  }
  if (tid == 128) w2_wait_all();   // g16 TSE: every bulk store of this CTA complete (both modes)
  // MC: neither CTA exits while its peer may still multicast into it or arrive on its barriers
  if constexpr (MC) cluster_sync();
}

// One CTA: sort the local routes into per-expert position ranges, split each expert into pieces from the menu
// {128, 96, 64, 32, 16}, order the pieces by size (largest first; the GEMM tiles are piece-major, m-block minor), and
// build both GEMMs' schedules: K data-parallel waves (tile k G + b, serpentine) and a stream-K tail that gives every CTA
// the same total modelled cost (water-filling over the waves' per-CTA costs; per tile 64 * sc[N] + ot, sc measured).
// Also zeroes the stream-K flags.
struct RouteArgs {
  const int* ids;
  const int* lstart;
  int n;
  int* rows;
  int* rpos;
  int4* pinfo;
  int2* seg13;
  int2* seg2;
  int* flags;     // [2 G] stream-K flags, then [2] data-parallel wave counts
  int G;
  int sc[2][8];   // modelled ns per k64 stage of a tile of piece size 256W, 224W, 192W, 144W, 128, 96, 64, 16 (w13, w2)
  int ot[2];      // modelled ns per tile on top of the stages
  int skw;        // stream-K tail only when the schedule has <= skw waves (else pure data-parallel waves)
  int mc;         // bit m: GEMM m runs on 2-CTA clusters (schedule in pairs of tiles for G / 2 clusters)
  int wide;       // 1: k x 256W + remainder pieces from {192W, 128, ...}; 0: r5a's balanced split (<= 128 routes)
};
__device__ __forceinline__ int size_class(int n) {
  return n >= 256 ? 0 : n >= 224 ? 1 : n >= 192 ? 2 : n >= 144 ? 3 : n >= 128 ? 4 : n >= 96 ? 5 : n >= 64 ? 6 : 7;
}
__device__ __forceinline__ int menu_size(int x) {   // smallest menu size >= x (1 <= x <= 256)
  return x <= 16 ? 16 : x <= 64 ? 64 : x <= 96 ? 96 : x <= 128 ? 128 : x <= 144 ? 144 : x <= 192 ? 192 : x <= 224 ? 224 : 256;
}

// sum / exclusive prefix of v over a 512-thread half of the block (all threads of the half get the result)
__device__ __forceinline__ long long half_sum(long long v, long long* red) {
  const int tid = threadIdx.x, lane = tid & 31, w = (tid >> 5) & 15, h = tid >> 9;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  __syncthreads();
  if (lane == 0) red[h * 16 + w] = v;
  __syncthreads();
  long long t = lane < 16 ? red[h * 16 + lane] : 0ll;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
  return t;
}
__device__ __forceinline__ long long half_excl(long long v, long long* red, long long& total) {
  const int tid = threadIdx.x, lane = tid & 31, w = (tid >> 5) & 15, h = tid >> 9;
  long long x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const long long y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  __syncthreads();
  if (lane == 31) red[h * 16 + w] = x;
  __syncthreads();
  const long long wt = lane < 16 ? red[h * 16 + lane] : 0ll;
  long long base = lane < w ? wt : 0ll;   // lanes < w hold the totals of the earlier warps
  long long tt = wt;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    base += __shfl_xor_sync(0xffffffffu, base, o);
    tt += __shfl_xor_sync(0xffffffffu, tt, o);
  }
  total = tt;
  return base + x - v;
}

__global__ void __launch_bounds__(1024) route_k(const RouteArgs a) {
  __shared__ int cnt[32], fill[32], mbase[33], pbase[33];
  __shared__ int gn[3][32], gs[3][32];          // per expert: piece groups (count, size) A, B, C in that order
  __shared__ int coff[8][32], ccnt[8];          // sorted-piece offsets per (size class, expert); pieces per class
  __shared__ long long red[32];   // 2 halves x 16 warps
  constexpr int ECAP = 32768;
  __shared__ uint8_t ecode[ECAP];
  const int tid = threadIdx.x, lane = tid & 31;
  const int ls = a.lstart[0];
  if (tid < 32) { cnt[tid] = 0; fill[tid] = 0; }
  // the local expert of the first ECAP ids (T <= 4096) is kept in shared memory between the two passes
  __syncthreads();
#pragma unroll 1
  for (int i0 = 0; i0 < a.n; i0 += 8 * 1024) {   // 8 independent loads in flight per thread, then the atomics
    int ev[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = i0 + tid + 1024 * k;
      ev[k] = i < a.n ? (a.ids[i] - ls) & 255 : 255;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = i0 + tid + 1024 * k;
      if (i < ECAP) ecode[i] = (uint8_t)ev[k];
      if (ev[k] < 32) atomicAdd(&cnt[ev[k]], 1);   // (warp-aggregated __match_any_sync measured 4x slower here)
    }
  }
  __syncthreads();
  if (tid < 32) {
    const int c = cnt[tid];
    // pieces as up to 3 groups (count n_g of size s_g, in order A, B, C):
    //  wide: k wide 256-route pieces, then up to two remainder pieces from the menu {192W, 128, 96, 64, 32, 16};
    //        a remainder <= 32 after 256s becomes 192W + 96 instead (no tiny tail piece on a big expert)
    //  else (r5a): <= 16 routes -> one 16-route piece; else padded to 32 and split into ceil(m / 128) balanced pieces
    int nA = 0, sA = 0, nB = 0, sB = 0, nC = 0, sC = 0;
    if (c > 0) {   // kind 6 always splits wide (the r5a balanced split of r6s is removed: its 32-route pieces have no class)
      int k = 0, cr = c, r1 = 0, r2 = 0;
      while (cr > 256) { ++k; cr -= 256; }
      if (k >= 1 && cr <= 32) { --k; r1 = 192; r2 = 96; }
      else r1 = menu_size(cr);
      nA = k; sA = 256; nB = 1; sB = r1; nC = r2 ? 1 : 0; sC = r2;
    }
    gn[0][tid] = nA; gs[0][tid] = sA; gn[1][tid] = nB; gs[1][tid] = sB; gn[2][tid] = nC; gs[2][tid] = sC;
    int vm = nA * sA + nB * sB + nC * sC, vp = nA + nB + nC;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int um = __shfl_up_sync(0xffffffffu, vm, o), up = __shfl_up_sync(0xffffffffu, vp, o);
      if (tid >= o) { vm += um; vp += up; }
    }
    mbase[tid + 1] = vm;
    pbase[tid + 1] = vp;
    if (tid == 0) { mbase[0] = 0; pbase[0] = 0; }
    const int cA = nA ? size_class(sA) : -1, cB = nB ? size_class(sB) : -1, cC = nC ? size_class(sC) : -1;
    int run = 0;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const int v = (cA == q ? nA : 0) + (cB == q ? nB : 0) + (cC == q ? nC : 0);
      int x = v;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (tid >= o) x += y;
      }
      const int tot = __shfl_sync(0xffffffffu, x, 31);
      coff[q][tid] = run + x - v;
      if (tid == 0) ccnt[q] = tot;
      run += tot;
    }
  }
  __syncthreads();
  const int NP = pbase[32];
  // piece table in size order
  for (int i = tid; i < NP; i += 1024) {
    int e = 0;                                     // last e with pbase[e] <= i < pbase[e + 1]
#pragma unroll
    for (int st = 16; st > 0; st >>= 1)
      if (pbase[e + st] <= i) e += st;
    const int j = i - pbase[e];
    const int nA = gn[0][e], sA = gs[0][e], nB = gn[1][e], sB = gs[1][e], sC = gs[2][e];
    const int grp = j < nA ? 0 : j < nA + nB ? 1 : 2;
    const int N = grp == 0 ? sA : grp == 1 ? sB : sC;
    const int pos0 = mbase[e] + (grp == 0 ? sA * j : grp == 1 ? nA * sA + sB * (j - nA) : nA * sA + nB * sB);
    const int c = size_class(N);
    // index among this expert's pieces of class c (the groups are in order A, B, C)
    int ic = 0;
    if (nA && size_class(sA) == c) ic += min(j, nA);
    if (nB && size_class(sB) == c && j >= nA) ic += min(j - nA, nB);
    if (grp == 2 && size_class(sC) == c) ic += j - nA - nB;
    const int idx = coff[c][e] + ic;
    a.pinfo[idx] = make_int4(e, pos0, N, N == 16 ? cnt[e] : N);   // w: real routes of a tiny piece (half-N)
  }
  // schedules for both GEMMs (block half h builds mode h). Linear tile order: list L1 = pieces with N >= 64 (size
  // order), list L2 = pieces with N <= 32, merged uniformly (position i is an L2 tile iff floor((i+1) n2 / NT) >
  // floor(i n2 / NT)), so every wave mixes the dequant-bound small tiles with MMA-bound large ones.
  {
    const int mode = tid >> 9, lt = tid & 511;
    const bool mc = (a.mc >> mode) & 1;   // GEMM on clusters: G / 2 schedule units, positions = pairs of tiles
    const int MB = mode ? 16 : 32, ot = a.ot[mode], G = mc ? a.G / 2 : a.G;
    constexpr int NC = 8, NW = 4;   // classes (size order; the last = tiny); wide classes 0 .. NW - 1
    long long tc[NC];
    uint32_t cn[NC];
#pragma unroll
    for (int k = 0; k < NC; ++k) {
      tc[k] = 64ll * a.sc[mode][k] + ot;
      // tiles per piece: wide pieces 2 MB 128-row halves, tiny N = 16 pieces MB / 2 m-block pairs, else MB
      cn[k] = (uint32_t)((k < NW ? 2 * MB : k == NC - 1 ? MB / 2 : MB) * ccnt[k]);
      if (mc) cn[k] >>= 1;   // every piece has an even number of tiles: pairs never straddle pieces
    }
    const uint32_t n2 = cn[NC - 1];
    uint32_t NT = n2;
#pragma unroll
    for (int k = 0; k < NC - 1; ++k) NT += cn[k];
    const float fr = NT ? (float)n2 / (float)NT : 0.f;
    auto cpre = [&](uint32_t i) {     // modelled cost of linear positions [0, i) (approximate L2 count: a cost model)
      const uint32_t q2 = min(n2, (uint32_t)((float)i * fr));
      uint32_t r1 = i - q2, r2 = q2;
      long long c = 0;
#pragma unroll
      for (int k = 0; k < NC - 1; ++k) { const uint32_t x = min(r1, cn[k]); c += (long long)x * tc[k]; r1 -= x; }
      c += (long long)min(r2, cn[NC - 1]) * tc[NC - 1];
      return c;
    };
    auto ccls = [&](uint32_t i) {     // modelled tile cost of linear position i (approximate, as cpre)
      const uint32_t q2 = min(n2, (uint32_t)((float)i * fr)), q2n = min(n2, (uint32_t)((float)(i + 1) * fr));
      if (q2n > q2) return tc[NC - 1];
      uint32_t j = i - q2;
      int k = 0;
      while (k < NC - 2 && j >= cn[k]) { j -= cn[k]; ++k; }
      return tc[k];
    };
    const int waves = (int)((NT + G - 1) / G);
    const bool sk = waves <= a.skw;
    const int K = !sk ? waves : (NT >= 2u * G ? (int)(NT / G) - 1 : 0);
    long long A = 0;
    if (lt < G) {
#pragma unroll 1
      for (int k = 0; k < K; ++k) {
        const uint32_t pos = (uint32_t)(k * G + ((k & 1) ? G - 1 - lt : lt));
        if (pos < NT) A += ccls(pos);
      }
    }
    const uint32_t KG = sk ? (uint32_t)K * G : NT;
    const long long pre = cpre(KG), tot = cpre(NT);   // the waves cover positions [0, KG): their total cost is pre
    const long long S = tot - pre;
    const long long X = (tot + G - 1) / G;            // every CTA's target end cost
    const long long d = lt < G ? max(0ll, X - A) : 0ll;
    long long D;
    const long long P = half_excl(d, red, D);
    if (lt <= G) {
      int2 res = make_int2((int)NT, 0);
      if (lt < G && S > 0 && D > 0) {
        const long long target = pre + (long long)((double)S * (double)P / (double)D);
        uint32_t lo = KG, hi = NT;                  // cpre(lo) <= target < cpre(hi)
        while (hi - lo > 1) {
          const uint32_t mid = (lo + hi) >> 1;
          if (cpre(mid) <= target) lo = mid; else hi = mid;
        }
        const long long tcl = ccls(lo);
        int kb = (int)((uint32_t)(target - cpre(lo)) / (uint32_t)((tcl - ot) / 64));
        uint32_t tile = lo;
        // snap boundaries that would leave a fragment of < KSNAP stages: a split part costs ~3-4 us of fixed overhead
        // (partial write / fixup + epilogue), more than the imbalance the snap introduces
        if (kb < KSNAP) kb = 0;
        if (kb > 64 - KSNAP) { ++tile; kb = 0; }
        res = make_int2((int)tile, kb);
      }
      (mode ? a.seg2 : a.seg13)[lt] = res;
    }
    if (lt == 0) {   // kdp block (32 ints per mode): K, n2, NT, tiles per class [NC], first sorted piece per class [NC]
      int* kd = a.flags + 2 * a.G + 32 * mode;
      kd[0] = K;
      kd[1] = (int)n2;
      kd[2] = (int)NT;
      int pc = 0;
#pragma unroll
      for (int k = 0; k < NC; ++k) {
        kd[3 + k] = (int)cn[k];
        kd[3 + NC + k] = pc;
        pc += ccnt[k];
      }
    }
  }
  for (int i = tid; i < a.n; i += 1024) {
    const int e = i < ECAP ? (int)ecode[i] : (a.ids[i] - ls) & 255;
    int pos = -1;
    if (e < 32) {
      pos = mbase[e] + atomicAdd(&fill[e], 1);
      a.rows[pos] = i >> 3;
    }
    a.rpos[i] = pos;
  }
  {   // pad rows: expert e = tid / 32 has < 64 of them
    const int e = tid >> 5;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int q = mbase[e] + cnt[e] + lane + 32 * k;
      if (q < mbase[e + 1]) a.rows[q] = -1;
    }
  }
  for (int q = tid; q < 2 * a.G; q += 1024) a.flags[q] = 0;
}

__device__ __forceinline__ void bf8_to_f(const uint4 v, float* f) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[2 * i] = __uint_as_float(w[i] << 16);
    f[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
  }
}

// c6q3: persistent combine (grid = 4 x SMs CTAs loop over tokens; the next token's rpos is prefetched; the token's
// local routes are compacted in slot order and the first CB_NR held raw in registers: one y read for them). Per token
// the math and its order are k2's combine_k (below, kept unused).
constexpr int CB_NR = 3;
__global__ void __launch_bounds__(256, 4) combine_p(const __nv_bfloat16* __restrict__ Y, const int* __restrict__ rpos,
                                                    const float* __restrict__ tw, const float* __restrict__ postw,
                                                    __nv_bfloat16* __restrict__ out, int T) {
  __shared__ float red[8][8];
  const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
  const float4* p4 = (const float4*)(postw + tid * 8);
  const float4* q4 = (const float4*)(postw + 2048 + tid * 8);
  const float4 a0 = p4[0], a1 = p4[1], b0 = q4[0], b1 = q4[1];
  const float pw[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w, b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
  int4 n0 = make_int4(-1, -1, -1, -1), n1 = n0;
  if ((int)blockIdx.x < T) {
    n0 = __ldg((const int4*)(rpos + blockIdx.x * 8));
    n1 = __ldg((const int4*)(rpos + blockIdx.x * 8 + 4));
  }
#pragma unroll 1
  for (int t = blockIdx.x; t < T; t += gridDim.x) {
    const int pos[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
    int ps[8], ks[8], nv = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) { ps[k] = -1; ks[k] = 0; }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      if (pos[k] >= 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
          if (j == nv) { ps[j] = pos[k]; ks[j] = k; }
        ++nv;
      }
    }
    uint4 v[CB_NR][2];
#pragma unroll
    for (int j = 0; j < CB_NR; ++j) {
      if (j < nv) {
        const __nv_bfloat16* yr = Y + (size_t)ps[j] * 4096;
        v[j][0] = __ldg((const uint4*)(yr + tid * 8));
        v[j][1] = __ldg((const uint4*)(yr + 2048 + tid * 8));
      } else {
        v[j][0] = make_uint4(0, 0, 0, 0);
        v[j][1] = v[j][0];
      }
    }
    {
      const int tn = t + gridDim.x;
      if (tn < T) {
        n0 = __ldg((const int4*)(rpos + tn * 8));
        n1 = __ldg((const int4*)(rpos + tn * 8 + 4));
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (j >= nv) break;   // uniform over the block (one token per iteration)
      float f[16];
      if (j < CB_NR) {
        bf8_to_f(v[j][0], f);
        bf8_to_f(v[j][1], f + 8);
      } else {
        const __nv_bfloat16* yr = Y + (size_t)ps[j] * 4096;
        bf8_to_f(__ldg((const uint4*)(yr + tid * 8)), f);
        bf8_to_f(__ldg((const uint4*)(yr + 2048 + tid * 8)), f + 8);
      }
      float s2 = 0.f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float z = f[i] * pw[i];
        s2 = fmaf(z, z, s2);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
      if (lane == 0) red[j][wp] = s2;
    }
    __syncthreads();
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (j >= nv) break;
      float ssum = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) ssum += red[j][w];
      const float scl = tw[t * 8 + ks[j]] * rsqrtf(ssum * (1.f / 4096.f) + 1e-8f);
      float f[16];
      if (j < CB_NR) {
        bf8_to_f(v[j][0], f);
        bf8_to_f(v[j][1], f + 8);
      } else {
        const __nv_bfloat16* yr = Y + (size_t)ps[j] * 4096;
        bf8_to_f(__ldg((const uint4*)(yr + tid * 8)), f);
        bf8_to_f(__ldg((const uint4*)(yr + 2048 + tid * 8)), f + 8);
      }
#pragma unroll
      for (int i = 0; i < 16; ++i) acc[i] += scl * f[i];
    }
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      __nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * i] * pw[2 * i], acc[2 * i + 1] * pw[2 * i + 1]);
      o[i] = *(uint32_t*)&h;
    }
    __nv_bfloat16* orow = out + (size_t)t * 4096;
    *(uint4*)(orow + tid * 8) = make_uint4(o[0], o[1], o[2], o[3]);
    *(uint4*)(orow + 2048 + tid * 8) = make_uint4(o[4], o[5], o[6], o[7]);
    __syncthreads();   // red is rewritten by the next token
  }
}

// Per token: sum over its local routes of tw * rms(y * (1 + w)). The per-route sum of squares of y * (1 + w) is
// computed here from the bf16 y row (each thread 16 outputs, then a block reduction per route), not in the w2
// epilogue. Pass 1 reads each local route's row and reduces; pass 2 re-reads it (L1 / L2 hit) and accumulates.
__global__ void __launch_bounds__(256) combine_k(const __nv_bfloat16* __restrict__ Y, const int* __restrict__ rpos,
                                                 const float* __restrict__ tw, const float* __restrict__ postw,
                                                 __nv_bfloat16* __restrict__ out) {
  __shared__ float red[8][8];   // [route slot k][warp]
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
  const float4* p4 = (const float4*)(postw + tid * 8);
  const float4* q4 = (const float4*)(postw + 2048 + tid * 8);
  const float4 a0 = p4[0], a1 = p4[1], b0 = q4[0], b1 = q4[1];
  const float pw[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w, b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
  int pos[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) pos[k] = rpos[t * 8 + k];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (pos[k] < 0) continue;   // uniform over the block (one token per block)
    const __nv_bfloat16* yr = Y + (size_t)pos[k] * 4096;
    float f[16];
    bf8_to_f(__ldg((const uint4*)(yr + tid * 8)), f);
    bf8_to_f(__ldg((const uint4*)(yr + 2048 + tid * 8)), f + 8);
    float s2 = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float z = f[i] * pw[i];
      s2 = fmaf(z, z, s2);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
    if (lane == 0) red[k][wp] = s2;
  }
  __syncthreads();
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (pos[k] < 0) continue;
    float ssum = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) ssum += red[k][w];
    const float scl = tw[t * 8 + k] * rsqrtf(ssum * (1.f / 4096.f) + 1e-8f);
    const __nv_bfloat16* yr = Y + (size_t)pos[k] * 4096;
    float f[16];
    bf8_to_f(__ldg((const uint4*)(yr + tid * 8)), f);
    bf8_to_f(__ldg((const uint4*)(yr + 2048 + tid * 8)), f + 8);
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] += scl * f[i];
  }
  uint32_t o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    __nv_bfloat162 h = __floats2bfloat162_rn(acc[2 * i] * pw[2 * i], acc[2 * i + 1] * pw[2 * i + 1]);
    o[i] = *(uint32_t*)&h;
  }
  __nv_bfloat16* orow = out + (size_t)t * 4096;
  *(uint4*)(orow + tid * 8) = make_uint4(o[0], o[1], o[2], o[3]);
  *(uint4*)(orow + 2048 + tid * 8) = make_uint4(o[4], o[5], o[6], o[7]);
}

template <int MODE, bool XS, bool SX>
static void launch_gemm(const GP& p, const CUtensorMap& xmap, const CUtensorMap& xmap16, const CUtensorMap& xmap256,
                        const XMaps& hmap, const YMaps& ymap, int grid, cudaStream_t st) {
  static bool init = false;
  constexpr bool MC = (MODE == 1 || SX) && MC2;
  if (!init) {
    cudaFuncSetAttribute(gemm_k<MODE, XS, SX>, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg<MODE>::SMEM);
    if (MC) {   // the persistent schedule needs every cluster co-resident (stream-K flags are waited on)
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = dim3(grid);
      cfg.blockDim = dim3(NTH);
      cfg.dynamicSmemBytes = Cfg<MODE>::SMEM;
      cudaLaunchAttribute at[1];
      at[0].id = cudaLaunchAttributeClusterDimension;
      at[0].val.clusterDim.x = 2;
      at[0].val.clusterDim.y = 1;
      at[0].val.clusterDim.z = 1;
      cfg.attrs = at;
      cfg.numAttrs = 1;
      int ncl = 0;
      cudaOccupancyMaxActiveClusters(&ncl, gemm_k<MODE, XS, SX>, &cfg);
      TORCH_CHECK(2 * ncl >= grid, "pf_moe MC2: only ", ncl, " co-resident 2-CTA clusters for a grid of ", grid);
    }
    init = true;
  }
  if constexpr (MC) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(NTH);
    cfg.dynamicSmemBytes = Cfg<MODE>::SMEM;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 2;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, gemm_k<MODE, XS, SX>, p, xmap, xmap16, xmap256, hmap, ymap);
  } else if (MODE == 1 || p.hyb) {   // s1p: programmatic stream serialization after w13 (c6q3 hp: w13 after sortn_k)
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid);
    cfg.blockDim = dim3(NTH);
    cfg.dynamicSmemBytes = Cfg<MODE>::SMEM;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    TORCH_CHECK(cudaLaunchKernelEx(&cfg, gemm_k<MODE, XS, SX>, p, xmap, xmap16, xmap256, hmap, ymap) == cudaSuccess,
                "pf_moe PDL launch");
  } else {
    gemm_k<MODE, XS, SX><<<grid, NTH, Cfg<MODE>::SMEM, st>>>(p, xmap, xmap16, xmap256, hmap, ymap);
  }
}

// [rows, 4096] bf16 activation map: boxes of 64 columns (128 B) x BN rows, 128B swizzle (= the SW128 B tile).
static CUtensorMap make_xmap(const void* base, uint64_t rows, uint32_t boxrows) {
  static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&enc, cudaEnableDefault, &q);
    TORCH_CHECK(enc != nullptr, "cuTensorMapEncodeTiled unavailable");
  }
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)KD, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)KD * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)boxrows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = enc(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, estr,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
  return m;
}

// Per-position fold scale: xss[pos] = xscale[rows[pos]] (pads 0), when the caller passes the per-token scale.
__global__ void __launch_bounds__(256) xspos_k(const float* __restrict__ xt, const int* __restrict__ rows, int npos,
                                               int T, float* __restrict__ xss) {
  const int pos = blockIdx.x * 256 + threadIdx.x;
  if (pos >= npos) return;
  const int row = rows[pos];   // positions past the routed ones hold stale values: never used, clamp the read
  xss[pos] = (row >= 0 && row < T) ? xt[row] : 0.f;
}

// c6q3 hybrid: route-sorted copy of the rows of the narrow (N <= 128) and tiny pieces only (w13 kdp: first sorted
// piece per class), xs[pos] = x[rows[pos]] (pads: zeros); one warp per (piece, row), grid-stride over all CTAs
__global__ void __launch_bounds__(256) sortn_k(const uint4* __restrict__ X, const int* __restrict__ rows,
                                               const int4* __restrict__ pinfo, const int* __restrict__ kd, int T,
                                               uint4* __restrict__ XS) {
  constexpr int NC = 8;
  pdl_launch6();   // c6q3 hp: w13 (PDL) may start its prologue + wide tiles now
  const int p0 = kd[3 + NC + 4], p1 = kd[3 + NC + 7] + kd[3 + 7] / 16;
  const int lane = threadIdx.x & 31, nw = gridDim.x * 8;
#pragma unroll 1
  for (int id = blockIdx.x * 8 + (threadIdx.x >> 5); id < (p1 - p0) * 128; id += nw) {
    const int4 pf = pinfo[p0 + (id >> 7)];
    const int r = id & 127;
    if (r >= pf.z) continue;
    const int pos = pf.y + r;
    int row = rows[pos];
    if (row >= T) row = -1;
    uint4 v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = row >= 0 ? X[(size_t)row * 512 + i * 32 + lane] : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int i = 0; i < 16; ++i) XS[(size_t)pos * 512 + i * 32 + lane] = v[i];
  }
}


// cp_seams0 snx: the c6q3 hybrid's sorted-copy feed without sortn_k (T <= _r6_HYB_MAX_T). Launched right after route_k
// (the routing side stream: off the critical path). (a) rposn[i] = rpos[i] when that position lies in a narrow / tiny
// w13 piece (sortn_k's pieces p0 .. p1 of the sorted piece table, kdp), else -1: the pre-expert RMSNorm (kind5
// prenorm_k with xs = xsrt, rpos = rposn, xplain = x) then writes exactly sortn_k's real rows, with x's bf16 bits.
// (b) the pad rows of those pieces (rows[pos] < 0 or >= T) are zero-filled, as sortn_k did. Grid 32 x 256.
__global__ void __launch_bounds__(256) nmask_k(const int* __restrict__ rpos, const int* __restrict__ rows,
                                               const int4* __restrict__ pinfo, const int* __restrict__ kd, int n,
                                               int T, int* __restrict__ rposn, uint4* __restrict__ XS) {
  constexpr int NC = 8, NS = 64;
  __shared__ int2 rg[NS];   // narrow piece q: positions [x, y)
  const int tid = threadIdx.x, lane = tid & 31;
  const int p0 = kd[3 + NC + 4], np = kd[3 + NC + 7] + kd[3 + 7] / 16 - p0;
  for (int q = tid; q < min(np, NS); q += 256) {
    const int4 pf = pinfo[p0 + q];
    rg[q] = make_int2(pf.y, pf.y + pf.z);
  }
  __syncthreads();
#pragma unroll 1
  for (int i0 = blockIdx.x * 1024; i0 < n; i0 += gridDim.x * 1024) {   // (a): 4 independent loads per thread first
    int pv[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int i = i0 + k * 256 + tid;
      pv[k] = i < n ? rpos[i] : -1;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int i = i0 + k * 256 + tid;
      const int pos = pv[k];
      int o = -1;
      if (pos >= 0) {
#pragma unroll 1
        for (int q = 0; q < np; ++q) {
          int2 g;
          if (q < NS) {
            g = rg[q];
          } else {
            const int4 pf = pinfo[p0 + q];
            g = make_int2(pf.y, pf.y + pf.z);
          }
          if (pos >= g.x && pos < g.y) { o = pos; break; }
        }
      }
      if (i < n) rposn[i] = o;
    }
  }
#pragma unroll 1
  for (int q = blockIdx.x * 8 + (tid >> 5); q < np; q += gridDim.x * 8) {   // (b): one warp per narrow piece
    const int4 pf = pinfo[p0 + q];
#pragma unroll 1
    for (int r0 = 0; r0 < pf.z; r0 += 32) {
      const int r = r0 + lane;
      bool pad = false;
      if (r < pf.z) {
        const int row = rows[pf.y + r];
        pad = row < 0 || row >= T;
      }
      unsigned m = __ballot_sync(0xffffffffu, pad);
      while (m) {
        const int b = __ffs(m) - 1;
        m &= m - 1;
        const size_t pos = (size_t)(pf.y + r0 + b);
#pragma unroll
        for (int i = 0; i < 16; ++i) XS[pos * 512 + i * 32 + lane] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
}

}  // namespace pf

void nmask(torch::Tensor rpos, torch::Tensor rows, torch::Tensor pinfo, torch::Tensor flags, int64_t G,
           torch::Tensor rposn, torch::Tensor XS) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int n = (int)rpos.numel();
  TORCH_CHECK(rposn.numel() == n && XS.size(1) == 4096 && XS.is_contiguous(), "nmask: shapes");
  pf::nmask_k<<<32, 256, 0, st>>>(rpos.data_ptr<int>(), rows.data_ptr<int>(), (const int4*)pinfo.data_ptr<int>(),
                                  flags.data_ptr<int>() + 2 * G, n, n / 8, rposn.data_ptr<int>(),
                                  (uint4*)XS.data_ptr());
}

void sortn(torch::Tensor X, torch::Tensor rows, torch::Tensor pinfo, torch::Tensor flags, int64_t G, torch::Tensor XS) {
  auto st = at::cuda::getCurrentCUDAStream();
  pf::sortn_k<<<2 * (int)G, 256, 0, st>>>((const uint4*)X.data_ptr(), rows.data_ptr<int>(),
                                          (const int4*)pinfo.data_ptr<int>(), flags.data_ptr<int>() + 2 * G,
                                          (int)X.size(0), (uint4*)XS.data_ptr());
}

void route(torch::Tensor ids, torch::Tensor ls, torch::Tensor rows, torch::Tensor rpos, torch::Tensor pinfo,
           torch::Tensor seg, torch::Tensor flags, int64_t G, std::vector<int64_t> cost) {
  auto st = at::cuda::getCurrentCUDAStream();
  pf::RouteArgs a;
  a.ids = ids.data_ptr<int>();
  a.lstart = ls.data_ptr<int>();
  a.n = (int)ids.numel();
  a.rows = rows.data_ptr<int>();
  a.rpos = rpos.data_ptr<int>();
  a.pinfo = (int4*)pinfo.data_ptr<int>();
  a.seg13 = (int2*)seg.data_ptr<int>();
  a.seg2 = (int2*)seg.data_ptr<int>() + (G + 1);
  a.flags = flags.data_ptr<int>();
  a.G = (int)G;
  TORCH_CHECK(cost.size() == 21, "route: cost table");
  a.mc = (int)cost[19];
  a.wide = (int)cost[20];
  for (int m = 0; m < 2; ++m) {
    for (int k = 0; k < 8; ++k) a.sc[m][k] = (int)cost[9 * m + k];
    a.ot[m] = (int)cost[9 * m + 8];
  }
  a.skw = (int)cost[18];
  pf::route_k<<<1, 1024, 0, st>>>(a);
}

void gemm(int64_t mode, torch::Tensor W, torch::Tensor gs, torch::Tensor X, torch::Tensor rows, torch::Tensor pinfo,
          torch::Tensor seg, torch::Tensor part, torch::Tensor flags, torch::Tensor out, torch::Tensor xs,
          int64_t grid, int64_t sx, torch::Tensor xsrt, int64_t zrow) {
  pf::GP p;
  p.hyb = 0;
  p.zrow = (int)zrow;   // pf3b3 pz0
  p.W = (const uint8_t*)W.data_ptr();
  p.gs = gs.data_ptr<float>();
  p.X = (const __nv_bfloat16*)X.data_ptr();
  p.rows = rows.data_ptr<int>();
  p.pinfo = (const int4*)pinfo.data_ptr<int>();
  p.seg = (const int2*)seg.data_ptr<int>() + (mode == 1 ? (grid + 1) : 0);
  p.part = part.data_ptr<float>();
  p.flags = flags.data_ptr<int>() + (mode == 1 ? grid : 0);
  p.kdp = flags.data_ptr<int>() + 2 * grid + (mode == 1 ? 32 : 0);
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.MB = mode == 1 ? 16 : 32;
  auto st = at::cuda::getCurrentCUDAStream();
  CUtensorMap xmap, xmap16, xmap256;
  pf::XMaps hmap;
  pf::YMaps ymap;
  memset(&xmap, 0, sizeof(xmap));
  memset(&xmap16, 0, sizeof(xmap16));
  memset(&xmap256, 0, sizeof(xmap256));
  memset(&hmap, 0, sizeof(hmap));
  memset(&ymap, 0, sizeof(ymap));
  {   // g16 TSE: the output maps for w13 (inter) too
    const uint32_t hb[8] = {16, 64, 96, 128, 144, 192, 224, 256};
    for (int i = 0; i < 8; ++i) ymap.m[i] = pf::make_xmap(out.data_ptr(), (uint64_t)out.size(0), hb[i]);
  }
  if (mode == 1 || sx) {   // built per call (copy-safe); w13 on route-sorted activations uses the w2 TMA path
    xmap = pf::make_xmap(X.data_ptr(), (uint64_t)X.size(0), pf::BN);
    xmap16 = pf::make_xmap(X.data_ptr(), (uint64_t)X.size(0), 16);
    xmap256 = pf::make_xmap(X.data_ptr(), (uint64_t)X.size(0), pf::BNW);
    {   // half boxes: MC2 multicast halves, and the 16 / 64 / 96-row tails of wide (144W / 192W / 224W) tiles
      const uint32_t hb[7] = {8, 16, 32, 48, 64, 96, 128};
      for (int i = 0; i < 7; ++i) hmap.m[i] = pf::make_xmap(X.data_ptr(), (uint64_t)X.size(0), hb[i]);
    }
  }
  if (mode == 0 && !sx && xsrt.numel() > 0) {   // c6q3 hybrid: narrow / tiny w13 tiles read the route-sorted copy
    xmap = pf::make_xmap(xsrt.data_ptr(), (uint64_t)xsrt.size(0), pf::BN);
    xmap16 = pf::make_xmap(xsrt.data_ptr(), (uint64_t)xsrt.size(0), 16);
    p.hyb = 1;
  }
  p.xs = xs.numel() > 0 ? xs.data_ptr<float>() : nullptr;
  // only the configured variants are instantiated (keeps compile time well inside prepare()'s 300 s)
#if PF6_SX && PF6_XS
  if (mode == 0 && sx && p.xs) { pf::launch_gemm<0, true, true>(p, xmap, xmap16, xmap256, hmap, ymap, (int)grid, st); return; }
#endif
#if PF6_SX
  if (mode == 0 && sx && !p.xs) { pf::launch_gemm<0, false, true>(p, xmap, xmap16, xmap256, hmap, ymap, (int)grid, st); return; }
#endif
#if PF6_XS
  if (mode == 0 && !sx && p.xs) { pf::launch_gemm<0, true, false>(p, xmap, xmap16, xmap256, hmap, ymap, (int)grid, st); return; }
#endif
  TORCH_CHECK(mode == 1 || (!p.xs || PF6_XS) && (!sx || PF6_SX), "pf_moe: variant not compiled (PF6_SX / PF6_XS)");
  if (mode == 0) pf::launch_gemm<0, false, false>(p, xmap, xmap16, xmap256, hmap, ymap, (int)grid, st);
  else pf::launch_gemm<1, false, false>(p, xmap, xmap16, xmap256, hmap, ymap, (int)grid, st);
}

void xspos(torch::Tensor xt, torch::Tensor rows, torch::Tensor xss) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int npos = (int)xss.size(0);
  pf::xspos_k<<<(npos + 255) / 256, 256, 0, st>>>(xt.data_ptr<float>(), rows.data_ptr<int>(), npos, (int)xt.numel(),
                                                  xss.data_ptr<float>());
}

void combine(torch::Tensor Y, torch::Tensor rpos, torch::Tensor tw, torch::Tensor postw, torch::Tensor out) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int T = (int)out.size(0);
  static int nsm = 0;
  if (!nsm) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  }
  pf::combine_p<<<min(T, 4 * nsm), 256, 0, st>>>((const __nv_bfloat16*)Y.data_ptr(), rpos.data_ptr<int>(),
                                                 tw.data_ptr<float>(), postw.data_ptr<float>(),
                                                 (__nv_bfloat16*)out.data_ptr(), T);
}
"""

_r6__EXT = None


_r6_PFD = 0   # weight L2 prefetch distance in k-stages (0: off; 12/24 measured slower)
_r6_TINYMS = True   # tiny tiles on mma.sync (1) or wgmma (0)
_r6_MC2 = False   # w2 (and w13 on sorted activations) on 2-CTA clusters, act multicast
_r6_WIDE_MIN_T = 0   # below this many tokens: r5a's pieces (no wide tiles)
_r6_SX_DEFAULT = False   # moe() / alloc_route default: route-sorted w13 activations
_r6_SX_KERNELS = False   # compile the sorted-activation w13 variants
_r6_XS_KERNELS = True   # compile the folded-norm (xscale) w13 variants
_r6_HYB_MAX_T = 4096   # c6q3: up to this many tokens, narrow / tiny w13 pieces read a route-sorted copy
_r6_KSNAP = 1   # minimum stream-K fragment (k-stages); 6 / 12 measured no better


def _r6__src():
    return (_r6_CUDA_SRC.replace("WGMMA_DEFS", "".join(_r6__wgmma_src(n) for n in _r6_NS)).replace("PF_PFD", str(_r6_PFD))
            .replace("PF_KSNAP", str(_r6_KSNAP)).replace("PF_TINYMS", "true" if _r6_TINYMS else "false")
            .replace("PF_MC2", "true" if _r6_MC2 else "false")
            .replace("PF6_SX_DEF", "1" if _r6_SX_KERNELS else "0").replace("PF6_XS_DEF", "1" if _r6_XS_KERNELS else "0"))


def _r6__ext():
    global _r6__EXT
    if _r6__EXT is None:
        src = _r6__src()
        h = hashlib.sha256(src.encode()).hexdigest()[:16]
        _r6__EXT = load_inline(
            name="okc_pf7s1pm_moe_" + h,
            cpp_sources=(
                "void route(torch::Tensor ids, torch::Tensor ls, torch::Tensor rows, torch::Tensor rpos, "
                "torch::Tensor pinfo, torch::Tensor seg, torch::Tensor flags, int64_t G, "
                "std::vector<int64_t> cost);\n"
                "void gemm(int64_t mode, torch::Tensor W, torch::Tensor gs, torch::Tensor X, torch::Tensor rows, "
                "torch::Tensor pinfo, torch::Tensor seg, torch::Tensor part, torch::Tensor flags, torch::Tensor out, "
                "torch::Tensor xs, int64_t grid, int64_t sx, torch::Tensor xsrt, int64_t zrow);\n"
                "void nmask(torch::Tensor rpos, torch::Tensor rows, torch::Tensor pinfo, torch::Tensor flags, int64_t G, "
                "torch::Tensor rposn, torch::Tensor XS);\n"
                "void sortn(torch::Tensor X, torch::Tensor rows, torch::Tensor pinfo, torch::Tensor flags, int64_t G, "
                "torch::Tensor XS);\n"
                "void xspos(torch::Tensor xt, torch::Tensor rows, torch::Tensor xss);\n"
                "void combine(torch::Tensor Y, torch::Tensor rpos, torch::Tensor tw, torch::Tensor postw, "
                "torch::Tensor out);\n"),
            cuda_sources=src, functions=["route", "gemm", "combine", "xspos", "sortn", "nmask"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
            extra_cflags=["-O3", "-std=c++20"], verbose=False)
    return _r6__EXT


# ------------------------------------------------------------------ prep (lossless repack)


def _r6__check_tables():
    import random
    rnd = random.Random(1)
    rot = lambda x, s: ((x << s) | (x >> (32 - s))) & 0xFFFFFFFF  # noqa: E731
    for _ in range(200):
        w = rnd.getrandbits(32)
        outs = [w & _r6_MSK, rot(w, 10) & _r6_MSK, rot(w, 13) & _r6_MSK, (((w & _r6_IMAD_P) * _r6_IMAD_K) & 0xFFFFFFFF) & _r6_MSK]
        for P in range(4):
            for L in range(2):
                tgt = (6 + 16 * L, 7 + 16 * L, 8 + 16 * L, 15 + 16 * L)
                for bit in range(4):
                    assert ((outs[P] >> tgt[bit]) & 1) == ((w >> _r6_POS[(P, L)][bit]) & 1)
    used = sorted(b for v in _r6_POS.values() for b in v)
    assert used == list(range(32))


def _r6__encode(wq, sf, src):
    """wq uint8 [R, 2048] (e2m1 pairs), sf e4m3 [R, 256] -> uint8 [R/256, 64, 9216]: per (256-row m-block, k64),
    4 m64 tiles x (fp4 [thread 128][word j 4] + scales [warp 4][g 8][j 4][hi 2]). Tile row = 16 wq + 8 hi + g;
    thread (wq, g, t) word j holds A registers P = 2 kh + hi at k = 64 kb + 16 j + 8 kh + 2 t + L."""
    if src is not None:
        wq = wq[src]
        sf = sf[src]
    R = wq.shape[0]
    codes = torch.stack((wq & 15, wq >> 4), -1).view(R, 256, 16)
    v = sf.float()
    if not torch.isfinite(v).all():
        raise ValueError("non-finite block scale")
    neg, zero = v < 0, v == 0
    codes = torch.where(neg[..., None], codes ^ 8, codes)
    codes = torch.where(zero[..., None], torch.zeros_like(codes), codes)
    a = torch.where(zero, torch.ones_like(v), v.abs())
    m, ex = torch.frexp(a)
    E = ex - 1
    M3f = (m * 2 - 1) * 8
    M3 = M3f.round().to(torch.int32)
    if not torch.equal(M3.float(), M3f) or int(E.min()) + _r6_E5_BIAS < 0 or int(E.max()) + _r6_E5_BIAS > 31:
        raise ValueError("scale outside the E5M3 re-encoding")
    sb = (((E + _r6_E5_BIAS) << 3) | M3).to(torch.uint8)
    MB = R // 256
    C = codes.view(MB, 4, 4, 2, 8, 64, 4, 2, 4, 2)                 # mb, T, wq, hi, g, kb, j, kh, t, L
    C = C.permute(0, 5, 1, 2, 4, 8, 6, 7, 3, 9).contiguous()       # mb, kb, T, wq, g, t, j, kh, hi, L
    C = C.view(MB, 64, 4, 4, 8, 4, 4, 4, 2).to(torch.int64)        # ..., j, P, L
    words = torch.zeros(C.shape[:7], dtype=torch.int64, device=C.device)
    for P in range(4):
        for L in range(2):
            x = C[..., P, L]
            for bit, pos in enumerate(_r6_POS[(P, L)]):
                words |= ((x >> bit) & 1) << pos
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
    fp4 = words.contiguous().view(MB, 64, 4, 512).view(torch.uint8)                       # [MB, 64, 4, 2048]
    S = sb.view(MB, 4, 4, 2, 8, 64, 4).permute(0, 5, 1, 2, 4, 6, 3).contiguous().view(MB, 64, 4, 256)
    return torch.cat((fp4, S), dim=3).contiguous().view(MB, 64, 9216)


def _r6_prep(weights):
    _r6__check_tables()
    dev = weights["w13"].device
    r = torch.arange(8192, device=dev)
    mb, T, wq, hi, g = r // 256, (r % 256) // 64, (r % 64) // 16, (r % 16) // 8, r % 8
    src13 = 128 * mb + 32 * T + 8 * wq + g + 4096 * hi
    w13 = torch.empty((_r6_NLOC, 32, 64, 9216), dtype=torch.uint8, device=dev)
    w2 = torch.empty((_r6_NLOC, 16, 64, 9216), dtype=torch.uint8, device=dev)
    for e in range(_r6_NLOC):
        w13[e] = _r6__encode(weights["w13"][e], weights["w13_sf"][e], src13)
        w2[e] = _r6__encode(weights["w2"][e], weights["w2_sf"][e], None)
    st = {
        "w13": w13, "w2": w2,
        "gs13": (weights["w13_gs"].float() * _r6_GS_FIX).contiguous(),
        "gs2": (weights["w2_gs"].float() * _r6_GS_FIX).contiguous(),
        "postw": (1.0 + weights["post_expert_norm"].float()).contiguous(),
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
    }
    _r6__ext()
    torch.cuda.synchronize()
    return st


def _r6_alloc_route(T, dev, sorted_x=None):
    """sorted_x: experts() will get route-sorted activations (w13 then runs the TMA (+multicast) path). The GEMM
    schedules depend on it (2-CTA cluster pairs), so it is fixed when the route buffers are allocated."""
    sx = _r6_SX_DEFAULT if sorted_x is None else bool(sorted_x)
    n = T * 8
    rpad = n + _r6_NLOC * 64
    npmax = (rpad + 255) // 256 + 2 * _r6_NLOC
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    return {
        "kind": 6, "G": G, "sx": sx, "mc": (2 if _r6_MC2 else 0) | (1 if (_r6_MC2 and sx) else 0),
        "wide": 1 if T >= _r6_WIDE_MIN_T else 0,
        "cost": _r6_COST_T4 if T <= _r6_COST_T4_MAX_T else _r6_COST,
        "rows": torch.empty((rpad,), dtype=torch.int32, device=dev),
        "rpos": torch.empty((n,), dtype=torch.int32, device=dev),
        "pinfo": torch.empty((npmax, 4), dtype=torch.int32, device=dev),
        "seg": torch.empty((2 * (G + 1), 2), dtype=torch.int32, device=dev),
        "flags": torch.empty((2 * G + 96,), dtype=torch.int32, device=dev),
        "xsrt": torch.empty(((rpad if (T <= _r6_HYB_MAX_T and not sx) else 0), _r6_D), dtype=torch.bfloat16, device=dev),
        "rposn": torch.empty(((n if (T <= _r6_HYB_MAX_T and not sx) else 0),), dtype=torch.int32, device=dev),   # cp_seams0 snx
    }


def _r6_route_into(topk_ids, local_start, rb):
    ids = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
    ls = local_start if local_start.dtype == torch.int32 else local_start.to(torch.int32)
    _r6__ext().route(ids.contiguous(), ls, rb["rows"], rb["rpos"], rb["pinfo"], rb["seg"], rb["flags"], rb["G"],
                 rb.get("cost", _r6_COST) + [rb["mc"], rb["wide"]])
    if rb["xsrt"].numel() > 0 and rb.get("rposn") is not None and rb["rposn"].numel() > 0:   # cp_seams0 snx
        _r6__ext().nmask(rb["rpos"], rb["rows"], rb["pinfo"], rb["flags"], rb["G"], rb["rposn"], rb["xsrt"])
    return rb


def _r6_experts(x, rb, tw, st, xscale=None):
    """x: token-order [T, 4096] bf16, or (rb['sx']) route-sorted [rpad, 4096] (row pos = token rows[pos]).
    xscale (optional, fp32): folded pre-expert RMSNorm, per token [T] (or per position [rpad] when sorted); then x
    holds BF16(p * (1 + pre_expert_norm)) and the w13 epilogue scales g and u by it before silu."""
    rpad = rb["rows"].shape[0]
    T = tw.shape[0]
    dev = x.device
    ext = _r6__ext()
    G = rb["G"]
    sx = 1 if rb["sx"] else 0
    if sx:
        assert x.shape[0] == rpad, "route-sorted activations expected"
    inter = torch.empty((rpad, _r6_D), dtype=torch.bfloat16, device=dev)
    y = torch.empty((rpad, _r6_D), dtype=torch.bfloat16, device=dev)
    out = torch.empty((T, _r6_D), dtype=torch.bfloat16, device=dev)
    part = torch.empty((G, 128 * 256), dtype=torch.float32, device=dev)
    xc = x if x.is_contiguous() else x.contiguous()
    if xscale is None:
        xs = st["postw"][:0]
    else:
        xt = xscale if (xscale.dtype == torch.float32 and xscale.is_contiguous()) else xscale.float().contiguous()
        if xt.numel() == rpad and rpad != T:   # already per position
            xs = xt
        else:                                  # per token -> per position (one tiny kernel)
            xs = torch.empty((rpad,), dtype=torch.float32, device=dev)
            ext.xspos(xt, rb["rows"], xs)
    xsrt = rb.get("xsrt", st["postw"][:0])
    if not sx and xsrt.numel() > 0 and not rb.get("xsrt_pre", False):   # cp_seams0 snx: prenorm wrote it
        ext.sortn(xc, rb["rows"], rb["pinfo"], rb["flags"], G, xsrt)
    ext.gemm(0, st["w13"], st["gs13"], xc, rb["rows"], rb["pinfo"], rb["seg"], part, rb["flags"], inter, xs, G, sx,
             xsrt, rb.get("zrow", -1))
    ext.gemm(1, st["w2"], st["gs2"], inter, rb["rows"], rb["pinfo"], rb["seg"], part, rb["flags"], y, st["postw"][:0],
             G, 0, st["postw"][:0], -1)
    twc = tw if (tw.dtype == torch.float32 and tw.is_contiguous()) else tw.float().contiguous()
    ext.combine(y, rb["rpos"], twc, st["postw"], out)
    return out


# =====================================================================================================================
# pf6-moeA merged API: T <= SMALL_T6 -> moeB's b2s path above (kind 5: route-sorted xs from prenorm_into, TMA-fed w13,
# PDL w13 -> w2 -> combine); T > SMALL_T6 -> pf6-moeA's r6n kernels (_r6_*, kind 6: wide 128-row x {192, 256}-route
# m64nN tiles, lean w13 gather of the plain prenorm output, 5-stage w2 ring, xscale fold). One prep() state serves
# both (identical lossless repack); _ext11 builds the r6n extension so par_build compiles both in parallel.
# =====================================================================================================================
SMALL_T6 = 1536
BASE_SF2 = True


def _pf_moe__prep(weights):
    st = _r6_prep(weights)   # same repack as the base's compact layout (identical _encode); builds the r6 extension
    if BASE_SF2:             # the base's T <= SMALL_T6 path reads SF2 copies (bf16x2 scale words)
        dev = weights["w13"].device
        r = torch.arange(8192, device=dev)
        mb, T, wq, hi, g = r // 256, (r % 256) // 64, (r % 64) // 16, (r % 16) // 8, r % 8
        src13 = 128 * mb + 32 * T + 8 * wq + g + 4096 * hi
        w13s = torch.empty((NLOC, 32, 64, 10240), dtype=torch.uint8, device=dev)
        w2s = torch.empty((NLOC, 16, 64, 10240), dtype=torch.uint8, device=dev)
        for e in range(NLOC):
            w13s[e] = _encode(weights["w13"][e], weights["w13_sf"][e], src13, True)
            w2s[e] = _encode(weights["w2"][e], weights["w2_sf"][e], None, True)
        st["w13s"], st["w2s"] = w13s, w2s
    _ext()                   # the T <= SMALL_T6 extension
    torch.cuda.synchronize()
    return st


def _ext11():
    """the r6n (T > SMALL_T6) extension; named _ext11 so builders listing pf_moe._ext / pf_moe._ext11 compile both"""
    return _r6__ext()


def alloc_route(T, dev):
    return _b2s_alloc_route(T, dev) if T <= SMALL_T6 else _r6_alloc_route(T, dev)


def route_into(topk_ids, local_start, rb):
    if rb["kind"] == 6:
        return _r6_route_into(topk_ids, local_start, rb)
    return _b2s_route_into(topk_ids, local_start, rb)


def prenorm_into(p, w_pre, rb, pdl=0, also_plain=False):
    """kind 5: b2s's route-sorted prenorm (returns None unless also_plain); kind 6: the plain prenorm (r6n's w13
    gathers the token rows itself), returned."""
    if rb["kind"] == 6:
        xsrt, rposn = rb.get("xsrt"), rb.get("rposn")
        if (xsrt is not None and xsrt.numel() > 0 and rposn is not None and rposn.numel() > 0
                and p.shape[1] == _r6_D and p.stride(1) == 1):   # cp_seams0 snx: x + the hybrid's sorted copy
            xz = rb.get("xz")   # pf3b3 pz0: the front's zero-tailed buffer
            x = xz[:p.shape[0]] if xz is not None else torch.empty((p.shape[0], _r6_D), dtype=torch.bfloat16,
                                                                   device=p.device)
            if xz is not None:
                rb["zrow"] = p.shape[0]
            _ext().prenorm(p, w_pre, xsrt, rposn, x, int(pdl), _pf_moe___empty(p.device, torch.int32))   # pf3j compose: K5PZ3's zpos (none)
            rb["xsrt_pre"] = True
            return x
        xz = rb.get("xz")
        if xz is not None:   # pf3b3 pz0: x = the front's zero-tailed buffer [:T]; kind6 pads read rows T..T+127
            x = xz[:p.shape[0]]
            _ext().prenorm(p, w_pre, _pf_moe___empty(p.device, torch.bfloat16), _pf_moe___empty(p.device, torch.int32),
                           x, int(pdl), _pf_moe___empty(p.device, torch.int32))   # pf3j compose: K5PZ3's zpos (none)
            rb["zrow"] = p.shape[0]
            return x
        return prenorm(p, w_pre, pdl)
    return _b2s_prenorm_into(p, w_pre, rb, pdl, also_plain)


def experts(x, rb, tw, st, xscale=None, pdl13=None):
    if rb["kind"] == 6:
        assert x is not None, "pf_moe r6q: the T > SMALL_T6 path takes the plain prenorm output (prenorm_into returns it)"
        return _r6_experts(x, rb, tw, st, xscale)
    return _b2s_experts(x, rb, tw, st, xscale, pdl13)


pf_moe = types.SimpleNamespace(_wgmma_src=_wgmma_src, _src=_src, _ext=_ext, _encode=_encode, _b2s_alloc_route=_b2s_alloc_route, _b2s_route_into=_b2s_route_into, _empty=_pf_moe___empty, prenorm=prenorm, _b2s_prenorm_into=_b2s_prenorm_into, _b2s_experts=_b2s_experts, _r6__wgmma_src=_r6__wgmma_src, _r6__src=_r6__src, _r6__ext=_r6__ext, _r6__check_tables=_r6__check_tables, _r6__encode=_r6__encode, _r6_prep=_r6_prep, _r6_alloc_route=_r6_alloc_route, _r6_route_into=_r6_route_into, _r6_experts=_r6_experts, prep=_pf_moe__prep, _ext11=_ext11, alloc_route=alloc_route, route_into=route_into, prenorm_into=prenorm_into, experts=experts)


# ====================================================================================================
# [pf-integ append] pf_front: the FFN front (router GEMM, pooler, side-stream routing, pre-expert RMSNorm), base stage contract
# ====================================================================================================




_pf_front__D_EXPERT = 4096
_pf_front__TOP_K = 8
DG_MIN_T = 1025
DG_MAX_T = 16384   # (= the serving config's --chunked-prefill-size) up to this many: prepare() JIT-warms DeepGEMM
#                     for EVERY T in [DG_MIN_T, DG_MAX_T], so no
#                     kernel_fn call ever compiles; outside the range the pooler is cuBLAS (decided by shape)
DG_FREE_SMS = 4
_pf_front__PDL = 0

_pf_front__CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace pff {
constexpr int CTL_TICKET = 32;
// ------------------------------------------------------------------ top8_redux: exact top 8 (redux.sync)
// Inputs: logits = Lh[t] (+ Ll[t]) with row strides, plus the other K-batch partials; outputs ids and tw.
__device__ __forceinline__ uint32_t okey(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ void top8_redux(const float* __restrict__ rh, const float* __restrict__ rl,
                                           const float* __restrict__ bias, int lane, bool zero_after,
                                           float* __restrict__ zrow, int& myid, float& myw, int S = 1,
                                           size_t bs = 0) {
  float sc[8];
  uint32_t key[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) sc[i] = __ldcg(rh + i * 32 + lane);
  if (rl) {
#pragma unroll
    for (int i = 0; i < 8; ++i) sc[i] += __ldcg(rl + i * 32 + lane);
  }
#pragma unroll 1
  for (int b = 1; b < S; ++b) {   // K-batched router: the other partial pairs
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = __ldcg(rh + b * bs + i * 32 + lane) + __ldcg(rl + b * bs + i * 32 + lane);
#pragma unroll
    for (int i = 0; i < 8; ++i) sc[i] += v[i];
  }
  if (zero_after) {
#pragma unroll
    for (int i = 0; i < 8; ++i) zrow[i * 32 + lane] = 0.f;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    sc[i] = 1.f / (1.f + expf(-(sc[i] * 0.1767766952966369f)));
    key[i] = okey(sc[i] + __ldg(bias + i * 32 + lane));
  }
  float wsum = 0.f;
  myid = 0;
  myw = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    uint32_t bk = key[0];
    int bi = 0;
#pragma unroll
    for (int i = 1; i < 8; ++i)
      if (key[i] > bk) { bk = key[i]; bi = i; }
    float bs = sc[0];
#pragma unroll
    for (int i = 1; i < 8; ++i)
      if (bi == i) bs = sc[i];
    const uint32_t m = __reduce_max_sync(0xffffffffu, bk);
    const uint32_t e = __reduce_min_sync(0xffffffffu, bk == m ? (uint32_t)(bi * 32 + lane) : 0xFFFFFFFFu);
    const int owner = e & 31, slot = e >> 5;
    if (lane == owner) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (i == slot) key[i] = 0u;
    }
    const float s_w = __shfl_sync(0xffffffffu, bs, owner);
    wsum += s_w;
    if (lane == k) { myid = (int)e; myw = s_w; }
  }
  myw = myw / (wsum + 1e-15f);
}

constexpr int CTL_FOFF_G = 40, CTL_HOFF_G = 80, CTL_NFULL_G = 120, CTL_NF_G = 152, CTL_NB_G = 153;

// routing only (ids, tw), one warp per token, the redux top 8 (for MoEs that sort the routes themselves)
__global__ void __launch_bounds__(256) routing_rx_k(const float* __restrict__ Lh, int ldh, const float* __restrict__ Ll,
                                                    int ldl, const float* __restrict__ bias, int* __restrict__ ids,
                                                    float* __restrict__ tw, int T, int S, long long bs) {
  const int lane = threadIdx.x & 31;
  const int t = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (t >= T) return;
  int id;
  float w;
  top8_redux(Lh + (size_t)t * ldh, Ll ? Ll + (size_t)t * ldl : nullptr, bias, lane, false, nullptr, id, w, S,
             (size_t)bs);
  if (lane < 8) {
    ids[t * 8 + lane] = id;
    tw[t * 8 + lane] = w;
  }
}

}  // namespace pff

void routing_rx(torch::Tensor Lh, torch::Tensor Ll, torch::Tensor bias, torch::Tensor ids, torch::Tensor tw, int64_t S,
                int64_t bs) {
  const int T = (int)ids.size(0);
  if (T == 0) return;
  TORCH_CHECK(Lh.stride(1) == 1 && Ll.stride(1) == 1, "routing_rx: unit column stride");
  pff::routing_rx_k<<<(T + 7) / 8, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const float*)Lh.data_ptr(), (int)Lh.stride(0), (const float*)Ll.data_ptr(), (int)Ll.stride(0),
      (const float*)bias.data_ptr(), ids.data_ptr<int>(), tw.data_ptr<float>(), T, (int)S, (long long)bs);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

"""

CPP_SRC = ("void routing_rx(torch::Tensor Lh, torch::Tensor Ll, torch::Tensor bias, torch::Tensor ids, torch::Tensor tw, "
           "int64_t S, int64_t bs);\n")
_pf_front___EXT = None


def front_ext():
    global _pf_front___EXT
    if _pf_front___EXT is None:
        h = hashlib.sha256((_pf_front__CUDA_SRC + CPP_SRC).encode()).hexdigest()[:16]
        _pf_front___EXT = load_inline(
            name="okc_pf_front3_" + h, cpp_sources=CPP_SRC, cuda_sources=_pf_front__CUDA_SRC, functions=["routing_rx"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
            extra_cflags=["-O3", "-std=c++20"], verbose=False)
    return _pf_front___EXT


_DG = None


def _dg():
    """deep_gemm if importable and working (bf16_gemm_nt + set_num_sms), else None (cuBLAS fallback)."""
    global _DG
    if _DG is None:
        _DG = False
        try:
            import deep_gemm
            if all(hasattr(deep_gemm, n) for n in ("bf16_gemm_nt", "set_num_sms", "get_num_sms")):
                _DG = deep_gemm
        except Exception:  # noqa: BLE001
            pass
    return _DG or None


def _dg_pooler(h, pooler, nsm):
    dg = _dg()
    p = torch.empty((h.shape[0], _pf_front__D_EXPERT), dtype=torch.bfloat16, device=h.device)
    old = dg.get_num_sms()
    dg.set_num_sms(nsm)
    try:
        dg.bf16_gemm_nt(h, pooler, p)
    finally:
        dg.set_num_sms(old)
    return p


def _dg_ok(fs):
    """One-time DeepGEMM check: JIT warm-up plus a sanity comparison against cuBLAS (rel-L2 < 1e-2; both are BF16
    GEMMs with FP32 accumulation that differ only in summation order) on synthetic M = 1536 / 2048 inputs. Called
    from prepare() (outside graph capture) only."""
    if "dg_ok" not in fs:
        ok = False
        dg = _dg()
        if dg is not None and not torch.cuda.is_current_stream_capturing():
            try:   # JIT-warms both configs the stage uses (M < 2048: 128 x 208; M >= 2048: 128 x 256) and checks them
                ok = True
                for m in (1536, 2048):
                    h = torch.randn((m, 8192), device=fs["pooler"].device).to(torch.bfloat16)
                    p = _dg_pooler(h, fs["pooler"], fs["nsm"] - DG_FREE_SMS)
                    ref = F.linear(h, fs["pooler"])
                    torch.cuda.synchronize()
                    ok = ok and bool(((p.float() - ref.float()).norm() / ref.float().norm()) < 1e-2)
            except Exception:  # noqa: BLE001
                ok = False
        fs["dg_ok"] = ok
    return fs["dg_ok"]


def _build(hi, lo, pooler, w_pre_expert, router_bias, dev):
    return {
        "router_cat": torch.cat([hi, lo], 0).contiguous(),         # [512, 8192] = [hi; lo] (lossless)
        "pooler": pooler.contiguous(),
        "w_pre_expert": w_pre_expert.float().contiguous(),
        "router_bias": router_bias.float().contiguous(),
        "ctl": torch.zeros((256,), dtype=torch.int32, device=dev),  # route counters (self-resetting) + layout
        "side": torch.cuda.Stream(dev),
        "side_alt": torch.cuda.Stream(dev),
        "nsm": torch.cuda.get_device_properties(dev).multi_processor_count,
    }


def _pf_front__prep(weights):
    """Untimed: the front's state (put it at st["front"])."""
    router = weights["router"].float()
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    st = _build(hi, lo, weights["pooler"], 1.0 + weights["pre_expert_norm"].float(), weights["router_bias"],
                weights["pooler"].device)
    front_ext()
    pf_glue.glue_ext()
    _dg_ok(st)
    torch.cuda.synchronize()
    return st


def _front_state(st):
    fs = st.get("front")
    if fs is not None and ("_src" not in fs or fs["_src"] is st.get("router_hi_t")):
        return fs
    fs = _build(st["router_hi_t"].t(), st["router_lo_t"].t(), st["pooler"], st["w_pre_expert"], st["router_bias"],
                st["pooler"].device)
    fs["_src"] = st["router_hi_t"]
    st["front"] = fs
    front_ext()
    return fs


def router_parts(h, fs):
    """-> (P, S): the router as S K-batched partial GEMMs, P fp32 [S, T, 512] (cols 0..255 = hi, 256..511 = lo):
    logits = sum over the S batches of hi + lo. T <= 1024: S = 4, <= 2048: S = 2 (no cuBLAS split-K reduce kernel:
    -3..-4 us), else one N = 512 GEMM (S = 1)."""
    T = h.shape[0]
    S = 4 if T <= 1024 else (2 if T <= 2048 else 1)
    if S == 1:
        return torch.mm(h, fs["router_cat"].t(), out_dtype=torch.float32).unsqueeze(0), 1
    K = h.shape[1]
    a = h.view(T, S, K // S).transpose(0, 1)
    b = fs["router_cat"].view(512, S, K // S).transpose(0, 1)
    return torch.bmm(a, b.transpose(1, 2), out_dtype=torch.float32), S


def _pf_front__stage_ffn_front(h, data, st):
    T = h.shape[0]
    dev = h.device
    fs = _front_state(st)
    ext = front_ext()
    ids = torch.empty((T, _pf_front__TOP_K), dtype=torch.int32, device=dev)
    tw = torch.empty((T, _pf_front__TOP_K), dtype=torch.float32, device=dev)
    rb = pf_moe.alloc_route(T, dev)
    ls = data["local_start"]
    if ls.dtype != torch.int32:
        ls = ls.to(torch.int32)

    if rb["kind"] == 6:   # pf3b3 pz0: x buffer with 128 zero rows after it (kind6 wide pads)
        rb["xz"] = torch.empty((T + 128, _pf_front__D_EXPERT), dtype=torch.bfloat16, device=dev)

    def route(Lc, NS):
        ext.routing_rx(Lc[0, :, :256], Lc[0, :, 256:], fs["router_bias"], ids, tw, NS, Lc.stride(0))
        pf_moe.route_into(ids, ls, rb)

    use_dg = DG_MIN_T <= T <= DG_MAX_T and _dg_ok(fs) and not _pf3y_pooler_own(T)
    Lc, NS = _pf3y_router_parts(h, fs)
    main = torch.cuda.current_stream()
    side = fs["side"]
    if side.cuda_stream == main.cuda_stream:
        side = fs["side_alt"]
    assert side.cuda_stream != main.cuda_stream
    side.wait_stream(main)
    p = None
    if use_dg:    # captured first: DG on #SMs - 4 SMs, the routing runs on the other 4
        try:
            p = _dg_pooler(h, fs["pooler"], fs["nsm"] - DG_FREE_SMS)
        except Exception:  # noqa: BLE001   (any runtime failure: cuBLAS from now on)
            fs["dg_ok"] = False
    if p is None:  # captured first: cuBLAS takes the SMs, the routing runs on SMs its short tiles free early
        p = _pf3y_front_pooler(h, fs)
    with torch.cuda.stream(side):
        if rb.get("xz") is not None:
            rb["xz"][T:].zero_()   # pf3b3 pz0: the 128 zero rows, every call (off the critical path)
        route(Lc, NS)
    main.wait_stream(side)
    x = pf_moe.prenorm_into(p, fs["w_pre_expert"], rb, _pf_front__PDL)
    return x, tw, ids, rb

pf_front = types.SimpleNamespace(front_ext=front_ext, _dg=_dg, _dg_pooler=_dg_pooler, _dg_ok=_dg_ok, _build=_build, prep=_pf_front__prep, _front_state=_front_state, router_parts=router_parts, stage_ffn_front=_pf_front__stage_ffn_front)


# ====================================================================================================
# [pf-integ append] front_adapt: pf_front as the FFN front; prepare() JIT-warms and checks the DeepGEMM pooler for T in [1025, 16384]
# ====================================================================================================

PFI_DG_MIN_T = 1025
PFI_DG_MAX_T = 16384
PFI_DG_CHECK_T = (1025, 1506, 2000, 3012, 4096, 4097, 6000, 8192, 12345, 16384)
_pfi_dg_swept = [False]   # the sweep compiles + loads every configuration once per process (DeepGEMM keeps them)

_pfi_v3_prev_prepare = prepare  # noqa: F821


def _pfi_front_v3_state(weights):
    fs = pf_front.prep(weights)  # noqa: F821   (its own import / M=1536 + 2048 exactness warm-up -> fs["dg_ok"])
    if fs.get("dg_ok") and not _pfi_dg_swept[0]:
        h = out = None
        try:
            dg = pf_front._dg()  # noqa: F821
            w = fs["pooler"]
            h = torch.randn((PFI_DG_MAX_T, w.shape[1]), device=w.device).to(torch.bfloat16)
            out = torch.empty((PFI_DG_MAX_T, w.shape[0]), dtype=torch.bfloat16, device=w.device)
            old = dg.get_num_sms()
            dg.set_num_sms(fs["nsm"] - 4)
            try:
                for T in range(PFI_DG_MAX_T, PFI_DG_MIN_T - 1, -1):
                    dg.bf16_gemm_nt(h[:T], w, out[:T])
                torch.cuda.synchronize()
                for T in PFI_DG_CHECK_T:
                    dg.bf16_gemm_nt(h[:T], w, out[:T])
                    ref = torch.nn.functional.linear(h[:T], w)
                    torch.cuda.synchronize()
                    rel = float((out[:T].float() - ref.float()).norm() / ref.float().norm())
                    if not rel < 1e-2:
                        raise RuntimeError(f"T={T} rel {rel:.2e}")
                    del ref
            finally:
                dg.set_num_sms(old)
            _pfi_dg_swept[0] = True
        except Exception:  # noqa: BLE001
            fs["dg_ok"] = False
        del h, out
        torch.cuda.empty_cache()
    return fs


def prepare(weights):
    st = _pfi_v3_prev_prepare(weights)
    st["front"] = _pfi_front_v3_state(weights)
    return st




# ====================================================================================================
# [pf-integ append] pf_attn: pf_attn_r7e.py  pfa (team pjmullin3): fused FP8 prefill attention for muse_prefill_layer.
# ====================================================================================================
import functools


# Main-kernel configurations compiled into the module: (NWG consumer warpgroups, STAGES, MG query groups of 8 queries x
# 8 heads per warpgroup, CL cluster size). Rows per CTA = NWG * MG * 64; K/V bytes per score = 128 / rows.
def _cfg(c):
    """NWG, STAGES, MG, CL[, PIPE=1[, TPS=1[, PERS=0]]]"""
    v = [int(x) for x in c.split(",")]
    return tuple(v + [1, 1, 0][len(v) - 4:])


# r6: PIPE field = loop unroll mode (1: UNR = STAGES, 2: UNR = 2). 0 full layers, 1 small sliding (t1s), 2 sliding.
CONFIGS = [_cfg(c) for c in '3,4,1,1,1,1,0;2,4,1,1,2,1,0;3,4,1,1,2,1,0;3,4,1,1,2,1,1'.split(";")]
BN = 128
PREP_SPLIT_MIN = 1024   # x87: sub-tiles (B * NT * 4); shape-only
LOG2E = 1.4426950408889634


# Numerics (pf_attn): S = Q K^T accumulates in F16. q is RMS-normalized per head with no weight (|q|_2 = 8) and
# multiplied by beta = alpha / 2^E in [1, 2) (1.974 at k_scale 1) before its E4M3 cast, so
# |q' . k| <= 2 * 8 * (1 + 2^-4) * (448 * 8) < 61K < 65504. P is a piecewise-linear exp2 written directly as an E4M3
# code by one F16 FMA per score pair (two when alpha < 1); the running row maximum sits at E4M3 16..416 (codes
# 88..125), so weights below 2^-11..2^-15.6 of it become 0. O = P [V | 1] accumulates in F32 (m64n72k32.f32).
def _gen_wgmma():
    # S (f16x2 x 32) += Q K^T : m64n128k32 e4m3 SS, scale-d from a predicate
    qk_regs = ",".join(f"%{i}" for i in range(32))
    qk_outs = ",".join(f'"+r"(s[{i}])' for i in range(32))
    qk = f"""
DEV void wg_qk(uint32_t* s, uint64_t da, uint64_t db, int acc) {{
  asm volatile("{{ .reg .pred p; setp.ne.b32 p, %34, 0;\\n"
    "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {{{qk_regs}}}, %32, %33, p, 1, 1; }}\\n"
    : {qk_outs} : "l"(da), "l"(db), "r"(acc));
}}
"""
    pv_regs = ",".join(f"%{i}" for i in range(36))
    pv_outs = ",".join(f'"+f"(o[{i}])' for i in range(36))
    pv = f"""
DEV void wg_pv(float* o, const uint32_t* a, uint64_t db) {{
  asm volatile("wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {{{pv_regs}}}, {{%36,%37,%38,%39}}, %40, 1, 1, 1;\\n"
    : {pv_outs} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}}
"""
    return qk + pv


_pf_attn__CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#define DEV __device__ __forceinline__

namespace pfa7x87afc1wf2q2pug {

// cpm_attn2: one thread's acquire poll of a gpu-scope counter (split merge)
DEV void cpm2_wait_ge(const int* f, int target, int shift) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(f) : "memory");
  if ((v >> shift) < target) {
    do {
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(f) : "memory");
    } while ((v >> shift) < target);
  }
}
DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(c)); }
DEV void mbar_expect(uint32_t b, uint32_t n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
DEV void mbar_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
DEV bool mbar_try(uint32_t b, uint32_t ph) {
  uint32_t ok;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0,1,0,p; }"
               : "=r"(ok) : "r"(b), "r"(ph) : "memory");
  return ok != 0;
}
DEV void mbar_wait(uint32_t b, uint32_t ph) { while (!mbar_try(b, ph)) { } }
// pf7 x30: a truly non-blocking phase test (mbarrier.try_wait may suspend the thread for a system-dependent time when
// the phase is incomplete: J1 x22/x23 t4f +49 us, clock 1046 -> 1118 clk/tile, with try_wait as the early test)
DEV bool mbar_test(uint32_t b, uint32_t ph) {
  uint32_t ok;
  asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0,1,0,p; }"
               : "=r"(ok) : "r"(b), "r"(ph) : "memory");
  return ok != 0;
}
// x76: elect one lane of the (converged) warp and arrive: ELECT + a predicated arrive (the lane == 0 test re-read
// SR_TID every step)
DEV void mbar_arrive_one(uint32_t b) {
  asm volatile("{ .reg .pred P; elect.sync _|P, 0xffffffff; @P mbarrier.arrive.shared::cta.b64 _, [%0]; }" :: "r"(b) : "memory");
}
// producer-side wait (same fast path as mbar_wait)
DEV void mbar_wait_wd(uint32_t b, uint32_t ph) {
  if (mbar_try(b, ph)) return;
  while (!mbar_try(b, ph)) {
  }
}
// consumer-side wait for persistent configs: same fast path as mbar_wait
DEV void mbar_wait_c(uint32_t b, uint32_t ph) {
  if (mbar_try(b, ph)) return;
  while (!mbar_try(b, ph)) {
  }
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t n, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(n), "r"(bar) : "memory");
}
DEV void mbar_arrive_remote(uint32_t b, uint32_t cta) {
  asm volatile("{ .reg .b32 ra; mapa.shared::cluster.u32 ra, %0, %1; mbarrier.arrive.release.cluster.shared::cluster.b64 _, [ra]; }"
               :: "r"(b), "r"(cta) : "memory");
}
DEV bool mbar_try_cl(uint32_t b, uint32_t ph) {
  uint32_t ok;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2; selp.u32 %0,1,0,p; }"
               : "=r"(ok) : "r"(b), "r"(ph) : "memory");
  return ok != 0;
}
DEV void bulk_g2s_mc(uint32_t dst, const void* src, uint32_t n, uint32_t bar, uint16_t mask) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(n), "r"(bar), "h"(mask) : "memory");
}
DEV uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEV void cluster_sync_all() { asm volatile("barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;" ::: "memory"); }
DEV void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
// c6s4 T4-PO: ready flags. Writers: every thread fences its image stores into the async proxy, bar.sync, then one
// thread release-increments. Reader (main_k producer): acquire spin, then an async-proxy fence before
// the bulk copies of the images.
DEV void po_release(int* f) { asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(f) : "memory"); }
DEV void po_wait(const int* f, int target) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(f) : "memory");
  if (v < target) {
    do {
      __nanosleep(32);
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(f) : "memory");
    } while (v < target);
  }
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
// x71: the same wait with a different asm text (the compiler must not merge the two branches' waits above the branch)
template <int N> DEV void wg_wait_m() { asm volatile("{ wgmma.wait_group.sync.aligned %0; }" :: "n"(N) : "memory"); }
DEV void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEV void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
template <int R> DEV void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(R)); }
template <int R> DEV void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(R)); }

// K-major wgmma smem descriptors. SW64: 64-B rows, 8-row groups 512 B apart. SW128: 128-B rows, groups 1024 B apart.
DEV uint64_t desc_sw64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
DEV uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}

__WGMMA__

// Four E4M3 bytes of P (bit-linear 2^t, scaled by 2^8) from two f16x2 score registers.
// y = s * 8 * scale + bias lands in [1024, 2048) (f16 ulp 1) with y - 1024 = the E4M3 code. The underflow clamp is
// relu(y * 2^-24 - 2^-14): exact, it maps [1024, 2048) onto the f16 subnormals whose bit pattern IS y - 1024, and sends
// everything below 1024 to +0 - bitwise the same bytes as max(y, 1024), but on the full-rate FMA pipe instead of the
// half-rate ALU pipe (HMNMX2).
DEV uint32_t bitlin4(uint32_t a, uint32_t b, uint32_t sc, uint32_t bias) {
  uint32_t r;
  asm("{ .reg .b32 ya,yb; fma.rn.f16x2 ya,%1,%3,%4; fma.rn.f16x2 yb,%2,%3,%4; "
      "fma.rn.relu.f16x2 ya,ya,%5,%6; fma.rn.relu.f16x2 yb,yb,%5,%6; prmt.b32 %0,ya,yb,0x6420; }"
      : "=r"(r) : "r"(a), "r"(b), "r"(sc), "r"(bias), "r"(0x00010001u), "r"(0x84008400u));
  return r;
}
// FOLD P: four E4M3 codes from two f16x2 score registers already in code units / 2^E: relu(s * 2^(E-24) + c) is the
// f16 subnormal whose bit pattern is the code (or +0 below code 0); the low bytes of the four halves are the codes.
DEV uint32_t bitlin1(uint32_t a, uint32_t b, uint32_t mul, uint32_t c) {
  uint32_t r;
  asm("{ .reg .b32 ya,yb; fma.rn.relu.f16x2 ya,%1,%3,%4; fma.rn.relu.f16x2 yb,%2,%3,%4; prmt.b32 %0,ya,yb,0x6420; }"
      : "=r"(r) : "r"(a), "r"(b), "r"(mul), "r"(c));
  return r;
}
DEV uint32_t hfma2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t r; asm("fma.rn.f16x2 %0,%1,%2,%3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r;
}
DEV uint32_t hmin2(uint32_t a, uint32_t b) {
  uint32_t r; asm("min.f16x2 %0,%1,%2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
DEV uint32_t hadd2(uint32_t a, uint32_t b) {
  uint32_t r; asm("add.rn.f16x2 %0,%1,%2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
DEV uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t r; asm("mul.rn.f16x2 %0,%1,%2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
DEV uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h);
}
// compile-time f16 bits (both halves) of an integer constant |v| < 2048 (exact)
__host__ __device__ constexpr uint32_t h16i(int v) {
  if (v == 0) return 0u;
  const uint32_t s = v < 0 ? 0x8000u : 0u;
  const int a = v < 0 ? -v : v;
  int e = 0;
  while ((a >> (e + 1)) != 0) ++e;
  return s | ((uint32_t)(e + 15) << 10) | (((uint32_t)a << (10 - e)) & 0x3FFu);
}
__host__ __device__ constexpr uint32_t pack_h2i(int v) { return h16i(v) | (h16i(v) << 16); }
static_assert(h16i(8) == 0x4800u && h16i(-120) == 0xD780u && h16i(1) == 0x3C00u, "f16 constant encoding");
DEV float h2f_lo(uint32_t a) { return __half2float(__ushort_as_half((unsigned short)(a & 0xFFFFu))); }
DEV float h2f_hi(uint32_t a) { return __half2float(__ushort_as_half((unsigned short)(a >> 16))); }
DEV uint32_t hmax2(uint32_t a, uint32_t b) {
  __half2 m = __hmax2(*reinterpret_cast<__half2*>(&a), *reinterpret_cast<__half2*>(&b));
  return *reinterpret_cast<uint32_t*>(&m);
}
DEV float hmax_f(uint32_t a) {
  __half2 h = *reinterpret_cast<__half2*>(&a);
  return fmaxf(__low2float(h), __high2float(h));
}
DEV float ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(r) : "f"(x)); return r; }
DEV float rcpa(float x) { float r; asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(r) : "f"(x)); return r; }
// sigmoid(x) = 1 / (1 + 2^(-x log2 e)): two MUFU ops, ~1e-7 relative error (bf16 output rounding is 2^-9)
DEV float sigm(float x) { return rcpa(1.f + ex2(x * -1.4426950408889634f)); }
DEV uint32_t pack_e4m3x4(float a, float b, float c, float d) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;" : "=h"(lo) : "f"(a), "f"(b));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;" : "=h"(hi) : "f"(c), "f"(d));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}

// ------------------------------------------------------------------------------------------------ prep kernel
struct PrepP {
  const __nv_bfloat16* qkv;   // [T, 2304]
  const int64_t* cache_loc;   // [T]
  const int* seq_lens;        // [B]
  const int* page_table;      // [B, pt_stride]
  uint8_t* kc; uint8_t* vc;   // caches, rows of [2][64] bytes
  const float* k_scale; const float* v_scale;
  const float* inv_freq;      // [32]
  uint8_t* kimg; uint8_t* vimg; uint8_t* qimg;
  int* counters; int ncounters;
  int B, L, pt_stride, ps, ps_shift, window, rope, NT, NQ8, ntile_ctas;   // ps = 1 << ps_shift
  // sel 3: every sub-tile (grid B x NT x 4). sel 1: only sub-tiles made of old keys (no dependence on qkv: may run on
  // a side stream before the qkv GEMM). sel 2: the sub-tiles from the old/new boundary on (grid B x nsub2, located on
  // device from seq_lens): boundary old keys, new keys, zero tail. 1 and 2 together cover exactly what 3 covers.
  int sel, nsub2;
  int wait_end;               // x87: 1 = new keys read qkv without waiting; griddepcontrol.wait at the CTA's end
  // c6s4 T4-PO: flags[b * NG + G] = ready flag of request b's 16-tile group G (prep_p), flags[B * NG] = prep_t<0> done
  // counter; tlim = image tiles covered by a sel-1 grid (NT; t0 for the serial head); ovl = overlap mode
  // x1 / y1: the serial head's second interval [x1, y1) (split 1's first tiles when main_k splits 2 ways; x1 == y1 else)
  int* flags; int NG, tlim, ovl, t0, x1, y1;
};

// V^T image column c (within a 32-key k-step) holds key PI(c): the A-fragment order of P from the f16 accumulators.
DEV int perm_key(int c) {   // c in [0, 32)
  int hi = c >> 4, tt = (c >> 2) & 3, i = c & 3;
  return 16 * hi + 8 * (i >> 1) + 2 * tt + (i & 1);
}

constexpr int PKT = 32;   // keys per prep CTA: a quarter of a 128-key image tile = one 32-key permutation group

// x87: OLD = 1: old-key sub-tiles only (sel 1), no new-key path -> <= 32 regs, 8 CTAs per SM
template <int OLD, int OVLP = 0>   // c6s4: OVLP = T4-PO overlap instantiation
__global__ void __launch_bounds__(256, OLD ? 8 : 1) prep_t(const PrepP p) {
  __shared__ __align__(16) uint8_t Ks[PKT][128];
  __shared__ __align__(16) uint8_t Vs[PKT][128];
  if (OLD && OVLP && p.ovl && blockIdx.x == 0) {   // c6s4: flags + done counter, before the trigger (prep_p adds to them)
    for (int i = threadIdx.x; i <= p.B * p.NG + 1; i += 256) p.flags[i] = 0;   // + pf4-attnF hs: the head flag
    __threadfence();
    __syncthreads();
  }
  griddep_launch();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (blockIdx.x == 0 && p.sel != 1) {
    for (int i = tid; i < p.ncounters; i += 256) p.counters[i] = 0;
  }
  if (!OLD && OVLP && p.ovl == 1 && blockIdx.x == 0) {   // pf4-attnF hs: release the head flag (main_k's start gate)
    __threadfence();                                      // the split-counter zeroing above precedes the release
    __syncthreads();
    griddep_wait();                                       // the serial head (this grid's PDL primary) is complete
    if (tid == 0) po_release(p.flags + p.B * p.NG + 1);
  }
  // CTA = 32 consecutive keys (of one 128-key image tile) of one request, both KV heads
  constexpr int SUB = 128 / PKT;
  const int nsub = (p.sel == 2) ? p.nsub2 : (OVLP ? p.tlim + p.y1 - p.x1 : p.NT) * SUB;   // c6s4: the serial head's tiles
  const int b = blockIdx.x / nsub;
  const int seq = p.seq_lens[b];
  const int kstart = p.window ? max(0, seq - p.window + 1) : 0;
  const int S = seq + p.L - kstart;
  const int sbound = (seq - kstart) / PKT;            // first sub-tile holding a key >= seq
  int sti = (p.sel == 2) ? sbound + blockIdx.x % nsub : blockIdx.x % nsub;
  if (OVLP && p.sel == 1 && sti >= p.tlim * SUB) sti += (p.x1 - p.tlim) * SUB;   // c6s4: the head's second interval [x1, y1)
  if (p.sel == 1 && sti >= sbound) return;
  if (sti >= p.NT * SUB) { if (!OLD && OVLP && p.ovl == 1 && tid == 0) po_release(p.flags + p.B * p.NG); return; }
  const int tt = sti / SUB, q4 = sti % SUB;
  // every sub-tile of an image tile holding any key runs (and zero-fills keys >= S): image bytes past the end would
  // otherwise stay uninitialized, and an E4M3 NaN byte there makes 0 x NaN = NaN in PV
  if (tt * 128 >= S) { if (!OLD && OVLP && p.ovl == 1 && tid == 0) po_release(p.flags + p.B * p.NG); return; }
  const int rel0 = sti * PKT;
  const int pos0 = kstart + rel0;
  // old keys: 32 keys x {K, V} x 8 chunks of 16 B = 512 chunks, 2 per thread (page-table loads first, then the rows)
  {
    int slot[2], kk[2], c[2], isv[2];
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int q = tid + 256 * it;
      kk[it] = q >> 4; c[it] = q & 7; isv[it] = (q >> 3) & 1;
      const int pos = pos0 + kk[it];
      const int pc = min(pos, seq - 1);
      slot[it] = (pos < seq) ? __ldg(p.page_table + (size_t)b * p.pt_stride + (pc >> p.ps_shift)) : 0;
    }
    uint4 val[2];
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int pos = pos0 + kk[it];
      val[it] = make_uint4(0, 0, 0, 0);
      if (pos < seq)
        val[it] = __ldg(reinterpret_cast<const uint4*>((isv[it] ? p.vc : p.kc) + c[it] * 16 +
                                                       (((size_t)slot[it] << p.ps_shift) + (pos & (p.ps - 1))) * 128));
    }
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int pos = pos0 + kk[it];
      if (pos < seq || pos >= seq + p.L)
        *reinterpret_cast<uint4*>(isv[it] ? &Vs[kk[it]][c[it] * 16] : &Ks[kk[it]][c[it] * 16]) = val[it];
    }
  }
  // new keys [nfirst, nlast) of this sub-tile, from qkv: warp w takes keys nfirst + w + 8*it (<= 4 per warp); all
  // loads first, then RMSNorm (eps 1e-5) + RoPE + E4M3 (k / k_scale, v / v_scale) + cache store
  const int nfirst = max(seq - pos0, 0), nlast = min(seq + p.L - pos0, PKT);
  if (!OLD && nfirst < nlast) {
    if (!p.wait_end) griddep_wait();
    const float ks = p.k_scale[0], vs = p.v_scale[0];
    const bool kdiv = ks != 1.f, vdiv = vs != 1.f;           // x / 1 == x exactly: skip the IEEE divides
    const int hh = lane >> 4, d0 = (lane & 15) * 4;
    float fr0 = 0.f, fr1 = 0.f;
    if (p.rope) { fr0 = p.inv_freq[d0 / 2]; fr1 = p.inv_freq[d0 / 2 + 1]; }
    uint2 kr[4], vr[4];
    int slot[4];
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int kk = nfirst + warp + 8 * it;
      kr[it] = make_uint2(0, 0); vr[it] = make_uint2(0, 0); slot[it] = 0;
      if (kk < nlast) {
        const int tok = b * p.L + (pos0 + kk - seq);
        const __nv_bfloat16* row = p.qkv + (size_t)tok * 2304;
        kr[it] = *reinterpret_cast<const uint2*>(row + 1024 + hh * 64 + d0);
        vr[it] = *reinterpret_cast<const uint2*>(row + 1152 + hh * 64 + d0);
        slot[it] = (int)p.cache_loc[tok];
      }
    }
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int kk = nfirst + warp + 8 * it;
      if (kk >= nlast) break;                    // warp-uniform
      const int pos = pos0 + kk;
      float k[4], v[4];
      {
        __nv_bfloat162 a = *reinterpret_cast<__nv_bfloat162*>(&kr[it].x), c2 = *reinterpret_cast<__nv_bfloat162*>(&kr[it].y);
        k[0] = __low2float(a); k[1] = __high2float(a); k[2] = __low2float(c2); k[3] = __high2float(c2);
        __nv_bfloat162 e = *reinterpret_cast<__nv_bfloat162*>(&vr[it].x), f = *reinterpret_cast<__nv_bfloat162*>(&vr[it].y);
        v[0] = __low2float(e); v[1] = __high2float(e); v[2] = __low2float(f); v[3] = __high2float(f);
      }
      float ss = k[0] * k[0] + k[1] * k[1] + k[2] * k[2] + k[3] * k[3];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      const float inv = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
      #pragma unroll
      for (int j = 0; j < 4; ++j) k[j] *= inv;
      if (p.rope) {
        float s0, c0, s1, c1;
        sincosf((float)pos * fr0, &s0, &c0);
        sincosf((float)pos * fr1, &s1, &c1);
        float e0 = k[0], o0 = k[1], e1 = k[2], o1 = k[3];
        k[0] = e0 * c0 - o0 * s0; k[1] = e0 * s0 + o0 * c0;
        k[2] = e1 * c1 - o1 * s1; k[3] = e1 * s1 + o1 * c1;
      }
      if (kdiv) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) k[j] = __fdiv_rn(k[j], ks);
      }
      if (vdiv) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __fdiv_rn(v[j], vs);
      }
      const uint32_t kq = pack_e4m3x4(k[0], k[1], k[2], k[3]);
      const uint32_t vq = pack_e4m3x4(v[0], v[1], v[2], v[3]);
      *reinterpret_cast<uint32_t*>(&Ks[kk][hh * 64 + d0]) = kq;
      *reinterpret_cast<uint32_t*>(&Vs[kk][hh * 64 + d0]) = vq;
      *reinterpret_cast<uint32_t*>(p.kc + (size_t)slot[it] * 128 + hh * 64 + d0) = kq;
      *reinterpret_cast<uint32_t*>(p.vc + (size_t)slot[it] * 128 + hh * 64 + d0) = vq;
    }
  }
  __syncthreads();
  // K image rows q4*32 .. +31 of tile tt (SW64: 16-B chunk c of row r at physical chunk c ^ ((r >> 1) & 3))
  {
    const int h = tid >> 7, kk = (tid >> 2) & 31, c = tid & 3;
    const int r = q4 * PKT + kk;
    const uint4 val = *reinterpret_cast<const uint4*>(&Ks[kk][h * 64 + c * 16]);
    uint8_t* dst = p.kimg + ((size_t)(b * 2 + h) * p.NT + tt) * 8192 + r * 64 + 16 * (c ^ ((r >> 1) & 3));
    *reinterpret_cast<uint4*>(dst) = val;
  }
  // V^T image chunks 2*q4, 2*q4+1 of every row d of tile tt (SW128: chunk cq of row d at cq ^ (d & 7)); A-column c of
  // a 32-key group holds key PI(c), so the 32 keys of this sub-tile fill exactly these two chunks
  {
    const int h = tid >> 7, d = tid & 63, hf = (tid >> 6) & 1;
    const int cq = 2 * q4 + hf;
    uint32_t w[4];
    #pragma unroll
    for (int e4 = 0; e4 < 4; ++e4) {
      uint32_t x = 0;
      #pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int kk = perm_key(hf * 16 + e4 * 4 + e);
        x |= (uint32_t)Vs[kk][h * 64 + d] << (8 * e);
      }
      w[e4] = x;
    }
    uint8_t* dst = p.vimg + ((size_t)(b * 2 + h) * p.NT + tt) * 8192 + d * 128 + 16 * (cq ^ (d & 7));
    *reinterpret_cast<uint4*>(dst) = make_uint4(w[0], w[1], w[2], w[3]);
  }
  if (!OLD && p.wait_end && !(OVLP && p.ovl == 1)) griddep_wait();   // x87: this grid completes after the old-key grid; pf4-attnF hs2: not on the T4-PO path (head flag)
  if (!OLD && OVLP && p.ovl == 1) {   // c6s4: publish (after the head is complete: wait_end) on the done counter
    asm volatile("fence.proxy.async.global;" ::: "memory");
    __syncthreads();
    if (tid == 0) po_release(p.flags + p.B * p.NG);
  }
}


// c6s4 T4-PO: persistent old-key prep on the SMs main_k's last wave leaves idle (P = waves * nsm - nitems CTAs of 1024
// threads x <= 64 regs: one CTA fills an SM's register file, so no main_k CTA shares its SM). Units = (16-tile group G,
// request b) from G = t0 / 16 on, tile-major (main_k's first wave streams every request's tiles in lockstep).
// pf4-attnF pp2: the whole CTA builds one 128-key image tile (both KV heads) per step. A ring of P2_D raw tile slots
// (K rows 128 x 128 B, then V rows at 144 k + 16 * bit4(k)) is filled by cp.async P2_D - 1 tiles ahead of the step that
// reads it; each thread's page-table entries are loaded P2_PTD steps before their copies are issued, and one barrier
// per step separates a slot's readers from its refill. K image = a 16-B chunk permutation of the K rows (SW64), each
// warp writing 4 full 64-B rows per head. V^T image = 4x4 byte blocks (4 keys x 4 dims: 4 LDS.32, bank-conflict free
// thanks to the V row padding, then 8 PRMT), each store instruction writing 4 full 32-B sectors. Byte layout = prep_t's
// (K: SW64 rows; V^T: SW128 + perm_key); only the sub-tiles below the old-key bound are written (the boundary sub-tile
// and the new keys are prep_t<0>'s). After its unit, every thread fences its stores into the async proxy, then one
// thread release-increments the group flag. No griddepcontrol.wait: it reads only old cache rows and the page table
// (complete before this layer call).
constexpr int P2_D = 6;                  // raw tile slots (P2_D - 1 tiles in flight)
constexpr int P2_PTD = 3;                      // page-table prefetch distance (steps)
constexpr int P2_KS = 128 * 128;               // K rows of a tile: 128 keys x 128 B (both heads)
constexpr int P2_VS = 144 * 127 + 16 + 128;    // V rows: key k at 144 k + 16 * bit4(k)
constexpr int P2_SLOT = P2_KS + P2_VS;
constexpr int PO_SMEM = P2_D * P2_SLOT;
static_assert(PO_SMEM <= 232448, "prep_p ring exceeds the opt-in shared memory");
DEV int p2_vrow(int k) { return 144 * k + 16 * ((k >> 4) & 1); }
DEV void po_cpa16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
DEV void po_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void po_cpa_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
struct P2Cur { int u, tt, tend, b, shi, G; };   // a position in this CTA's tile stream (unit u >= nunits = end)
__global__ void __launch_bounds__(1024, 1) prep_p(const PrepP p) {
  extern __shared__ __align__(16) uint8_t po_sm[];
  griddep_launch();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t ring_s = smem_u32(po_sm);
  // unit order: 16-tile group sequences A = groups of [t0, x1) (split 0; all old tiles without splits) and B = groups
  // of [y1, NG * 16) (split 1), interleaved A0 B0 A1 B1 ... then the longer one's rest (main_k's consumption order)
  const int gA0 = p.t0 >> 4, nA = ((p.x1 + 15) >> 4) - gA0, gB0 = p.y1 >> 4, nB = p.NG - gB0;
  const int mn = min(nA, nB), nunits = (nA + nB) * p.B;
  auto open = [&](P2Cur& c) {                   // unit c.u -> request, group, tiles [tt, tend), sub-tile bound
    const int v = c.u / p.B;
    c.b = c.u - v * p.B;
    const bool sb = (v < 2 * mn) ? (v & 1) != 0 : nB > nA;
    c.G = (sb ? gB0 : gA0) + ((v < 2 * mn) ? (v >> 1) : v - mn);
    const int tlo = sb ? max(16 * c.G, p.y1) : max(16 * c.G, p.t0), thi = sb ? 16 * c.G + 16 : min(16 * c.G + 16, p.x1);
    c.shi = min(min(4 * thi, p.NT * 4), p.seq_lens[c.b] / PKT);   // full layers (kstart 0): old-key sub-tiles only
    c.tt = tlo;
    c.tend = (c.shi > 4 * tlo) ? (c.shi + 3) >> 2 : tlo;
  };
  auto adv = [&](P2Cur& c) {                    // next tile of the stream (units without tiles are skipped)
    ++c.tt;
    while (c.tt >= c.tend && c.u < nunits) {
      c.u += gridDim.x;
      if (c.u < nunits) open(c);
    }
  };
  // this thread's two 16-B chunks of a tile's 2048: chunk tid and tid + 1024 = key gk and gk + 64, K or V, column gc
  const int gk = tid >> 4, gv = (tid >> 3) & 1, gc = tid & 7;
  const uint32_t gd0 = ring_s + (gv ? P2_KS + p2_vrow(gk) : gk * 128) + gc * 16;
  const uint32_t gd1 = ring_s + (gv ? P2_KS + p2_vrow(gk + 64) : (gk + 64) * 128) + gc * 16;
  const uint8_t* gsrc = (gv ? p.vc : p.kc) + gc * 16;
  auto ldpt = [&](const P2Cur& c, int* o) {     // page-table entries of this thread's two keys of the cursor's tile
    o[0] = 0; o[1] = 0;
    if (c.u < nunits) {
      const int* ptb = p.page_table + (size_t)c.b * p.pt_stride;
      const int pos = c.tt * 128 + gk, nsv = min(4, c.shi - 4 * c.tt);
      if ((gk >> 5) < nsv) o[0] = __ldg(ptb + (pos >> p.ps_shift));
      if (((gk + 64) >> 5) < nsv) o[1] = __ldg(ptb + ((pos + 64) >> p.ps_shift));
    }
  };
  auto issue = [&](const P2Cur& c, const int* sl, int slot) {
    if (c.u < nunits) {
      const int pos = c.tt * 128 + gk, nsv = min(4, c.shi - 4 * c.tt);
      const uint32_t so = (uint32_t)(slot * P2_SLOT);
      if ((gk >> 5) < nsv)
        po_cpa16(gd0 + so, gsrc + (((size_t)sl[0] << p.ps_shift) + (pos & (p.ps - 1))) * 128);
      if (((gk + 64) >> 5) < nsv)
        po_cpa16(gd1 + so, gsrc + (((size_t)sl[1] << p.ps_shift) + ((pos + 64) & (p.ps - 1))) * 128);
    }
    po_commit();                                  // one group per step (empty past the stream's end)
  };
  P2Cur cp, ci;                                   // page-table cursor (P2_PTD tiles ahead of ci), issue cursor
  cp.u = ci.u = (int)blockIdx.x - (int)gridDim.x;
  cp.tt = ci.tt = 0; cp.tend = ci.tend = 0; cp.b = ci.b = 0; cp.shi = ci.shi = 0; cp.G = ci.G = 0;
  int q[P2_PTD][2];
  #pragma unroll
  for (int s = 0; s < P2_PTD; ++s) { adv(cp); ldpt(cp, q[s]); }
  #pragma unroll 1
  for (int s = 0; s < P2_D - 1; ++s) {
    adv(ci);
    issue(ci, q[0], s);
    #pragma unroll
    for (int x = 0; x < P2_PTD - 1; ++x) { q[x][0] = q[x + 1][0]; q[x][1] = q[x + 1][1]; }
    adv(cp);
    ldpt(cp, q[P2_PTD - 1]);
  }
  int slot = 0, islot = P2_D - 1;                 // consumed slot (step f % P2_D), refilled slot ((f + P2_D - 1) % P2_D)
  for (int u = blockIdx.x; u < nunits; u += gridDim.x) {
    P2Cur cc;
    cc.u = u;
    open(cc);
    for (int tt = cc.tt; tt < cc.tend; ++tt) {
      po_cpa_wait<P2_D - 2>();                      // this step's tile has landed (this thread's copies) ...
      __syncthreads();                              // ... for every thread; the previous step's slot is free
      adv(ci);
      issue(ci, q[0], islot);
      #pragma unroll
      for (int x = 0; x < P2_PTD - 1; ++x) { q[x][0] = q[x + 1][0]; q[x][1] = q[x + 1][1]; }
      adv(cp);
      ldpt(cp, q[P2_PTD - 1]);
      islot = (islot + 1 == P2_D) ? 0 : islot + 1;
      const int nsv = min(4, cc.shi - 4 * tt);      // valid 32-key sub-tiles of this tile
      const uint8_t* Kr = po_sm + slot * P2_SLOT;
      const uint8_t* Vr = Kr + P2_KS;
      {   // K image: warp w = rows 4w..4w+3; lane = (row 4w + (lane >> 3), head (lane >> 2) & 1, 16-B chunk lane & 3)
        const int r = 4 * warp + (lane >> 3), h = (lane >> 2) & 1, c = lane & 3;
        if ((r >> 5) < nsv)
          *reinterpret_cast<uint4*>(p.kimg + ((size_t)(cc.b * 2 + h) * p.NT + tt) * 8192 + r * 64 + 16 * (c ^ ((r >> 1) & 3))) =
              *reinterpret_cast<const uint4*>(Kr + r * 128 + (lane & 7) * 16);
      }
      {   // V^T image: warp = (head, dims 16a..16a+15, sub-tile g); lane = (dims 4n..4n+3, 4-column word m): the word's
          // columns 4m..4m+3 hold keys k0, k0+1, k0+8, k0+9 (perm_key of the 32-key group g)
        const int h = warp >> 4, n = 4 * ((warp >> 2) & 3) + (lane & 3), g = warp & 3, m = 8 * g + (lane >> 2);
        if (g < nsv) {
          const int k0 = 32 * g + 16 * ((m >> 2) & 1) + 2 * (m & 3);
          const uint8_t* vr = Vr + h * 64 + 4 * n;
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(vr + p2_vrow(k0));
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(vr + p2_vrow(k0 + 1));
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(vr + p2_vrow(k0 + 8));
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(vr + p2_vrow(k0 + 9));
          const uint32_t t0 = __byte_perm(a0, a1, 0x5140), t1 = __byte_perm(a0, a1, 0x7362);
          const uint32_t t2 = __byte_perm(a2, a3, 0x5140), t3 = __byte_perm(a2, a3, 0x7362);
          const uint32_t w[4] = {__byte_perm(t0, t2, 0x5410), __byte_perm(t0, t2, 0x7632),
                                 __byte_perm(t1, t3, 0x5410), __byte_perm(t1, t3, 0x7632)};
          uint8_t* vb = p.vimg + ((size_t)(cc.b * 2 + h) * p.NT + tt) * 8192 + 4 * (m & 3);
          const int cq = m >> 2;
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int d = 4 * n + j;
            *reinterpret_cast<uint32_t*>(vb + d * 128 + 16 * (cq ^ (d & 7))) = w[j];
          }
        }
      }
      slot = (slot + 1 == P2_D) ? 0 : slot + 1;
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");   // fix c: writer-side proxy fence, every writer thread
    __syncthreads();
    if (tid == 0) {   // pf4-attnF hs: groups from the one holding the first boundary / new-key tile wait for prep_t<0>
      if (cc.G >= (p.seq_lens[cc.b] >> 7) >> 4) po_wait(p.flags + p.B * p.NG, p.B * p.nsub2);
      po_release(p.flags + cc.b * p.NG + cc.G);
    }
  }
}


// pf4-attnF hd2: the serial T4-PO head ([0, t0) + [x1, y1) of every request): one 256-thread CTA per 128-key image tile
// (both KV heads): the tile's 2048 16-B row chunks in flight at once (8 page-table loads, then 8 cp.async per thread
// into a 34 KB slot: K rows 128 x 128 B, V rows at 144 k + 16 * bit4(k)), then the K image (full 64-B rows per warp)
// and the V^T image (4x4 byte blocks: 4 conflict-free LDS.32 + 8 PRMT, full 32-B sector stores), 4 virtual warps per
// warp. Only sub-tiles below the old-key bound are written (prep_t<0>'s from the boundary on). CTA 0 zeroes the T4-PO
// flags (and done counter) before its launch_dependents trigger (prep_t<0> and prep_p add to them).
constexpr int HD_KS = 128 * 128;
constexpr int HD_SMEM = HD_KS + 144 * 127 + 16 + 128;
DEV int hd_vrow(int k) { return 144 * k + 16 * ((k >> 4) & 1); }
__global__ void __launch_bounds__(256, 6) prep_hd(const PrepP p) {
  extern __shared__ __align__(16) uint8_t hd_sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (blockIdx.x == 0) {
    for (int i = tid; i < p.B * p.NG + 2; i += 256) p.flags[i] = 0;
    __threadfence();
    __syncthreads();
  }
  griddep_launch();
  const int j = blockIdx.x / p.B, b = blockIdx.x - j * p.B;     // head tile j of request b (tile-major)
  const int tt = (j < p.t0) ? j : p.x1 + (j - p.t0);
  const int nsv = min(4, p.seq_lens[b] / PKT - 4 * tt);          // full layers (kstart 0): old-key sub-tiles only
  if (nsv <= 0) return;
  const uint32_t sm_s = smem_u32(hd_sm);
  const int gk = tid >> 4, gv = (tid >> 3) & 1, gc = tid & 7;    // chunks tid + 256 i: key gk + 16 i, K or V, column gc
  const int* ptb = p.page_table + (size_t)b * p.pt_stride;
  int sl[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int kk = gk + 16 * i;
    sl[i] = ((kk >> 5) < nsv) ? __ldg(ptb + ((tt * 128 + kk) >> p.ps_shift)) : 0;
  }
  const uint8_t* gsrc = (gv ? p.vc : p.kc) + gc * 16;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int kk = gk + 16 * i, pos = tt * 128 + kk;
    if ((kk >> 5) < nsv)
      po_cpa16(sm_s + (gv ? HD_KS + hd_vrow(kk) : kk * 128) + gc * 16,
               gsrc + (((size_t)sl[i] << p.ps_shift) + (pos & (p.ps - 1))) * 128);
  }
  po_commit();
  po_cpa_wait<0>();
  __syncthreads();
  const uint8_t* Kr = hd_sm;
  const uint8_t* Vr = hd_sm + HD_KS;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int vw = warp + 8 * i;                                  // virtual warp (prep_p v2's 1024-thread layout)
    {   // K image rows 4vw..4vw+3 (lane = row 4vw + (lane >> 3), head (lane >> 2) & 1, 16-B chunk lane & 3)
      const int r = 4 * vw + (lane >> 3), h = (lane >> 2) & 1, c = lane & 3;
      if ((r >> 5) < nsv)
        *reinterpret_cast<uint4*>(p.kimg + ((size_t)(b * 2 + h) * p.NT + tt) * 8192 + r * 64 + 16 * (c ^ ((r >> 1) & 3))) =
            *reinterpret_cast<const uint4*>(Kr + r * 128 + (lane & 7) * 16);
    }
    {   // V^T: (head, dims 16a..16a+15, sub-tile g) per virtual warp; lane = (dims 4n..4n+3, 4-column word m)
      const int h = vw >> 4, n = 4 * ((vw >> 2) & 3) + (lane & 3), g = vw & 3, m = 8 * g + (lane >> 2);
      if (g < nsv) {
        const int k0 = 32 * g + 16 * ((m >> 2) & 1) + 2 * (m & 3);
        const uint8_t* vr = Vr + h * 64 + 4 * n;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(vr + hd_vrow(k0));
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(vr + hd_vrow(k0 + 1));
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(vr + hd_vrow(k0 + 8));
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(vr + hd_vrow(k0 + 9));
        const uint32_t t0 = __byte_perm(a0, a1, 0x5140), t1 = __byte_perm(a0, a1, 0x7362);
        const uint32_t t2 = __byte_perm(a2, a3, 0x5140), t3 = __byte_perm(a2, a3, 0x7362);
        const uint32_t w[4] = {__byte_perm(t0, t2, 0x5410), __byte_perm(t0, t2, 0x7632),
                               __byte_perm(t1, t3, 0x5410), __byte_perm(t1, t3, 0x7632)};
        uint8_t* vb = p.vimg + ((size_t)(b * 2 + h) * p.NT + tt) * 8192 + 4 * (m & 3);
        const int cq = m >> 2;
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          const int d = 4 * n + jj;
          *reinterpret_cast<uint32_t*>(vb + d * 128 + 16 * (cq ^ (d & 7))) = w[jj];
        }
      }
    }
  }
}

// ------------------------------------------------------------------------------------------------ main kernel
struct MainP {
  const uint8_t* kimg; const uint8_t* vimg; const uint8_t* qimg;
  const int* seq_lens;
  const __nv_bfloat16* qkv;      // gate at column 1280
  const float* k_scale; const float* v_scale;
  __nv_bfloat16* out;            // [T, 1024]
  float* ws;                     // split partials [units][ns][NWG*64][68]
  int* counters;                 // [units]
  const float* inv_freq;         // [32] RoPE frequencies (sliding layers)
  int B, L, window, NT, NQ8, nqb, ns, rope;
  int nh, ns2, nsmax;            // x63: units [0, nh) split ns ways, units [nh, units) ns2 ways (shape-only plan)
  int qkv_early;                 // 1: qkv is complete when this grid starts (prep launched without PDL)
  int nitems;                    // work items (unit x split); persistent CTAs loop over them
  float scale_log2;              // sm_scale * qk_scale_factor * log2(e)
  const int* flags;              // c6s4 T4-PO: group ready flags [B * NG], then the prep_t<0> done counter
  int ovl, t0, NG, ndone;        // ovl 1: overlap (done counter replaces griddepcontrol.wait); tiles >= t0 gated
  int x1, y1;                    // ... except the head's second interval [x1, y1)
};

constexpr int BN = 128;
constexpr int WSROW = 68;

template <int NWG_, int STAGES_, int MG_, int TPS_, int PERS_ = 0>
struct Smem {
  // a stage holds TPS consecutive 128-key image tiles: TPS V^T panels (8 KB image + 1 KB ones rows each), TPS K tiles
  static constexpr int VST = TPS_ * 9216, KST = TPS_ * 8192;
  static constexpr int V_OFF = 0;
  static constexpr int K_OFF = STAGES_ * VST;
  static constexpr int Q_OFF = K_OFF + STAGES_ * KST;     // NWG x MG x 4096
  static constexpr int CS_OFF = Q_OFF + NWG_ * MG_ * 4096;    // NWG x 2048: RoPE cos/sin of 8 queries x 32 pairs
  static constexpr int BAR_OFF = CS_OFF + NWG_ * 2048;        // full[STAGES], empty[STAGES], qbar
  static constexpr int FLAG_OFF = BAR_OFF + (2 * STAGES_ + 1) * 8;
  // persistent CTAs: q rows of the item (QB tokens x 8 heads x 64 bf16 = 1 KB each) prefetched by the producer's
  // bulk copies into one of two buffers, with qfull[2] / qempty[2] barriers
  static constexpr int QIN_OFF = (FLAG_OFF + 16 + 1023) / 1024 * 1024;
  static constexpr int QIN_BYTES = PERS_ ? 2 * NWG_ * MG_ * 8 * 1024 : 0;
  static constexpr int QBAR_OFF = QIN_OFF + QIN_BYTES;
  static constexpr int BYTES = PERS_ ? QBAR_OFF + 32 + 1024 : FLAG_OFF + 16 + 1024;      // + alignment slack
};

struct Unit { int b, h, qb, split, u, seq, kstart, begin, n, ntv, nsu, wsb; };   // begin / n in steps of TPS image tiles

// CTA -> (request b, KV head h, query block qb, split). A query block is QB = NWG*MG*8 queries; with clusters (CL=2)
// the two CTAs of a cluster take adjacent query blocks and stream the union of their key tiles.
template <int QB, int CL_, int TPS_>
DEV Unit unit_of(const MainP& p, const int item) {
  Unit U;
  const int rank = (CL_ == 2) ? (int)(item & 1) : 0;
  const int idx = item / CL_;
  // x63: head units (heavy, launched first) split p.ns ways, tail units (the lightest, launched last) p.ns2 ways
  int up;
  // split-partial slots: head units ns each (none when ns == 1), then the tail units ns2 each (CL 1 only)
  if (idx < p.nh * p.ns) { up = idx / p.ns; U.split = idx % p.ns; U.nsu = p.ns; U.wsb = up * p.ns; }
  else {
    const int r = idx - p.nh * p.ns;
    up = p.nh + r / p.ns2; U.split = r % p.ns2; U.nsu = p.ns2;
    U.wsb = (p.ns > 1 ? p.nh * p.ns : 0) + (up - p.nh) * p.ns2;
  }
  const int bh = up % (p.B * 2);
  const int nqp = p.nqb / CL_;               // nqb is a multiple of CL_
  const int qp = nqp - 1 - up / (p.B * 2);   // heavy (late) query blocks first
  U.qb = qp * CL_ + rank;
  U.u = up * CL_ + rank;
  U.b = bh >> 1; U.h = bh & 1;
  U.seq = p.seq_lens[U.b];
  U.kstart = p.window ? max(0, U.seq - p.window + 1) : 0;
  const int qf = qp * CL_ * QB;
  const int ql = min(qf + CL_ * QB - 1, p.L - 1);
  const int lo = p.window ? max(0, U.seq + qf - p.window + 1 - U.kstart) : 0;
  const int hi = U.seq + ql - U.kstart;
  // super-tiles of TPS image tiles; keys of a super-tile outside [lo, hi] are masked (window / causal) for every row
  const int t0 = lo / (BN * TPS_), t1 = hi / (BN * TPS_);
  const int nt = t1 - t0 + 1;
  const int per = (nt + U.nsu - 1) / U.nsu;
  U.begin = t0 + U.split * per;
  U.n = max(0, min(U.begin + per, t1 + 1) - U.begin);
  U.ntv = (U.seq + p.L - U.kstart + BN - 1) / BN;   // image tiles prep wrote for this request (never load past them)
  return U;
}

// persistent CTAs: CTA c takes items c, 2G-1-c, 2G+c, 4G-1-c, ... (G = gridDim.x); items are heavy-first, so the snake
// balances the causal workloads. Non-persistent: one item per CTA (item = blockIdx.x).
template <int PERS_>
DEV int item_of(const int j, const int nitems) {
  if (!PERS_) return j == 0 ? (int)blockIdx.x : -1;
  const int G = gridDim.x, c = blockIdx.x;
  const int w = j * G + ((j & 1) ? (G - 1 - c) : c);
  return w < nitems ? w : -1;
}

template <int NWG_, int STAGES_, int MG_, int CL_, int PIPE_, int TPS_, int PERS_, int OVL_ = 0>   // c6s4: OVL_ = T4-PO
__global__ void __launch_bounds__((NWG_ + 1) * 128, 1) main_k(const MainP p) {
  using SM = Smem<NWG_, STAGES_, MG_, TPS_, PERS_>;
  constexpr int TPS = TPS_;
  constexpr int BNS = BN * TPS;                     // keys per step
  constexpr int MG = MG_;
  constexpr int QB = NWG_ * MG * 8;                 // queries per CTA
  constexpr int ROWS = NWG_ * MG * 64;              // (query, head) rows per CTA
  constexpr int UNR = (MG % 2 == 0) ? MG : 2 * MG;  // steps per unrolled block: lcm(MG, 2)
  constexpr int ULA = UNR * ((PFA_LA_UNROLL + UNR - 1) / UNR);   // lookahead-2 block (>= PFA_LA_UNROLL steps)
  extern __shared__ uint8_t smem_raw[];
  uint8_t* sm = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  const int tid = threadIdx.x;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);   // x71: warp-uniform for the compiler (Q descriptor in URs)
  const uint32_t bar_full = smem_u32(sm + SM::BAR_OFF);
  const uint32_t bar_empty = bar_full + 8 * STAGES_;
  const uint32_t bar_q = bar_full + 16 * STAGES_;
  volatile int* flag = reinterpret_cast<volatile int*>(sm + SM::FLAG_OFF);
  const uint32_t bar_qf = smem_u32(sm + SM::QBAR_OFF), bar_qe = bar_qf + 16;   // persistent: q-row full[2] / empty[2]
  if (tid == 0) {
    for (int s = 0; s < STAGES_; ++s) { mbar_init(bar_full + 8 * s, 1); mbar_init(bar_empty + 8 * s, CL_ * NWG_ * 4); }
    mbar_init(bar_q, 1);
    if (PERS_) { mbar_init(bar_qf, 1); mbar_init(bar_qf + 8, 1); mbar_init(bar_qe, NWG_); mbar_init(bar_qe + 8, NWG_); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // zero every K / V^T stage (no path may ever read uninitialized smem: E4M3 0x7F is NaN), then the 8 ones-channels
  // (rows 64..71 of every V^T stage): E4M3 1.0 = 0x38
  for (int i = tid; i < (SM::Q_OFF - SM::V_OFF) / 16; i += (NWG_ + 1) * 128) {
    const int byte = 16 * i;
    if (byte >= SM::K_OFF || byte % 9216 < 8192)          // V^T image part or K stages; never the ones rows
      reinterpret_cast<uint4*>(sm + SM::V_OFF)[i] = make_uint4(0, 0, 0, 0);
  }
  __syncthreads();                                        // zeroing and the ones fill must not race
  for (int i = tid; i < STAGES_ * TPS * 256; i += (NWG_ + 1) * 128) {
    const int pnl = i >> 8, w = i & 255;                  // panel = stage * TPS + tile
    reinterpret_cast<uint32_t*>(sm + SM::V_OFF + pnl * 9216 + 8192)[w] = 0x38383838u;
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (CL_ == 2) cluster_sync_all();   // both CTAs' barriers exist before any multicast / remote arrive
  griddep_launch();
  const uint32_t crank = (CL_ == 2) ? cluster_rank() : 0;
  const int nitems = p.nitems;

  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (tid == 0) {
      // c6s4 pr: stage / barrier addresses from the shared-window base (== smem_u32(sm)), used by the full-layer path
      const uint32_t sm_s = (smem_u32(smem_raw) + 1023u) & ~1023u;
      const uint32_t pbar_full = sm_s + SM::BAR_OFF, pbar_empty = pbar_full + 8 * STAGES_;
      // persistent: the item's q rows (1 KB per token: 8 heads x 64 bf16, contiguous in qkv) -> qin[jt & 1]
      auto load_q = [&](const int jt, const Unit& U) {
        const int buf = jt & 1;
        if (jt >= 2) mbar_wait_wd(bar_qe + 8 * buf, ((jt >> 1) - 1) & 1);
        const int q0 = U.qb * QB;
        const int nv = max(0, min(QB, p.L - q0));
        mbar_expect(bar_qf + 8 * buf, 1024 * nv);
        for (int t = 0; t < nv; ++t)
          bulk_g2s(smem_u32(sm + SM::QIN_OFF + (buf * QB + t) * 1024),
                   p.qkv + ((size_t)U.b * p.L + q0 + t) * 2304 + U.h * 512, 1024, bar_qf + 8 * buf);
      };
      if (PERS_) {
        if (!p.qkv_early) griddep_wait();
        const int item0 = item_of<PERS_>(0, nitems);
        if (item0 >= 0) load_q(0, unit_of<QB, CL_, TPS>(p, item0));
      }
      Unit pu_u0 = {};   // pf4-t1 pu (= cpm_attn pu): the first item's Unit (seq_lens load, tile range; U.n / U.ntv size the
      //                 first expect) before the dependency wait; seq_lens is a layer input the prep kernels never write
      const int pu_i0 = item_of<PERS_>(0, nitems);
      if ((!PERS_ && NWG_ == 2) && pu_i0 >= 0) {   // pf4-t1 g1
        pu_u0 = unit_of<QB, CL_, TPS>(p, pu_i0);
        asm volatile("" :: "r"(pu_u0.n), "r"(pu_u0.ntv), "r"(pu_u0.begin), "r"(pu_u0.b), "r"(pu_u0.h));
      }
      if ((OVL_ && PIPE_ == 1 && PERS_ == 0 && CL_ == 1 && TPS_ == 1) && p.ovl) po_wait(p.flags + p.B * p.NG + 1, 1);   // pf4-attnF hs: the serial head is complete (boundary / new-key tiles: their groups' flags)
      else griddep_wait();
      int g = 0;                                       // global tile counter (stage ring position) across items
      int po_next = ((OVL_ && PIPE_ == 1 && PERS_ == 0 && CL_ == 1 && TPS_ == 1) && p.ovl) ? p.t0 : 0x7fffffff;   // c6s4: next tile whose group flag is checked
      for (int jt = 0; ; ++jt) {
      const int item = item_of<PERS_>(jt, nitems);
      if (item < 0) break;
      const Unit U = ((!PERS_ && NWG_ == 2) && jt == 0) ? pu_u0 : unit_of<QB, CL_, TPS>(p, item);   // pf4-t1 pu g1
      if ((OVL_ && PIPE_ == 1 && PERS_ == 0 && CL_ == 1 && TPS_ == 1) && p.ovl) {
        // pf4-attnF hs: an item whose tiles from its request's first boundary / new-key tile (seq >> 7) on reach
        // a range no group flag gates (the serial head's [0, t0) and [x1, y1): a short request of a mixed batch)
        // waits for prep_t<0>'s done counter before its first tile, as before hs
        const int a = max(U.begin, U.seq >> 7), hi = U.begin + U.n;
        if (a < min(hi, p.t0) || max(a, p.x1) < min(hi, p.y1)) po_wait(p.flags + p.B * p.NG, p.ndone);
      }
      if (PERS_ && jt > 0) load_q(jt, U);
      const size_t bh = (size_t)(U.b * 2 + U.h);
      const uint8_t* kb = p.kimg + bh * p.NT * 8192;
      const uint8_t* vb = p.vimg + bh * p.NT * 8192;
      // x79: PIPE 1 also completes the full barriers of the phantom tiles U.n .. NPAD + 1 (no bytes: the consumers'
      // dummy steps read stale, finite stage data fully masked), so their per-step tests / waits / arrives need no guards
      const int nphan = (PIPE_ == 1 && U.n > 0) ? ((U.n + STAGES_ - 1) / STAGES_) * STAGES_ + 2 - U.n : 0;
      const uint8_t* kp = kb + (size_t)U.begin * TPS * 8192;   // c6s4 pr: K / V sources of the next step
      const uint8_t* vp = vb + (size_t)U.begin * TPS * 8192;
      for (int i = 0; i < U.n + nphan; ++i, ++g) {
        const int st = g % STAGES_;
        if (CL_ == 1 && PERS_ == 0 && PIPE_ == 1) {
          // c6s4 pr: the issue's operands (and the T4-PO flag check) are computed BEFORE the empty-slot wait, where the
          // producer idles; the empty asm pins the shared-window values there (after the wait they would be rebuilt from
          // SR_CgaCtaId). From "slot free" to the bulk copies: the expect + the copies. K/V sources advance incrementally.
          const int t = (U.begin + i) * TPS;
          const bool phantom = PIPE_ == 1 && i >= U.n;
          const int nld = max(1, min(TPS, U.ntv - t));       // never past the tiles prep wrote (stale smem is finite)
          const uint32_t fb = pbar_full + 8 * st;
          const uint32_t ks = sm_s + (uint32_t)(SM::K_OFF + st * SM::KST), vs = sm_s + (uint32_t)(SM::V_OFF + st * SM::VST);
          if ((OVL_ && PIPE_ == 1 && PERS_ == 0 && CL_ == 1 && TPS_ == 1) && !phantom && t >= po_next) {   // c6s4: prep_p's group flag, before the empty-slot wait
            if (t < p.x1 || t >= p.y1) {
              po_wait(p.flags + U.b * p.NG + (t >> 4), 1);
              const int nx = (t | 15) + 1;
              po_next = (t < p.x1 && nx >= p.x1) ? max(nx, p.y1) : nx;   // skip the head's interval [x1, y1)
            } else po_next = p.y1;
          }
          asm volatile("" :: "r"(fb), "r"(ks), "r"(vs), "r"(nld));
          if (g >= STAGES_) mbar_wait_wd(pbar_empty + 8 * st, ((g / STAGES_) - 1) & 1);
          if (phantom) { mbar_arrive(fb); continue; }   // x79: phantom tile
          mbar_expect(fb, 16384 * nld);
          for (int q = 0; q < nld; ++q) {
            bulk_g2s(ks + q * 8192, kp + (size_t)q * 8192, 8192, fb);
            bulk_g2s(vs + q * 9216, vp + (size_t)q * 8192, 8192, fb);
          }
          kp += TPS * 8192; vp += TPS * 8192;
          continue;
        }
        if (g >= STAGES_) {
          if (CL_ == 2) { while (!mbar_try_cl(bar_empty + 8 * st, ((g / STAGES_) - 1) & 1)) { } }
          else mbar_wait_wd(bar_empty + 8 * st, ((g / STAGES_) - 1) & 1);
        }
        if (PIPE_ == 1 && i >= U.n) { mbar_arrive(bar_full + 8 * st); continue; }   // x79: phantom tile
        const int t = (U.begin + i) * TPS;               // first image tile of the step
        const int nld = max(1, min(TPS, U.ntv - t));       // never past the tiles prep wrote (stale smem is finite)
        mbar_expect(bar_full + 8 * st, 16384 * nld);
        if (CL_ == 2) {
          if (crank == 0) bulk_g2s_mc(smem_u32(sm + SM::K_OFF + st * SM::KST), kb + (size_t)t * 8192, 8192, bar_full + 8 * st, 3);
          else bulk_g2s_mc(smem_u32(sm + SM::V_OFF + st * SM::VST), vb + (size_t)t * 8192, 8192, bar_full + 8 * st, 3);
        } else {
          for (int q = 0; q < nld; ++q) {
            bulk_g2s(smem_u32(sm + SM::K_OFF + st * SM::KST + q * 8192), kb + (size_t)(t + q) * 8192, 8192, bar_full + 8 * st);
            bulk_g2s(smem_u32(sm + SM::V_OFF + st * SM::VST + q * 9216), vb + (size_t)(t + q) * 8192, 8192, bar_full + 8 * st);
          }
        }
      }
      }
      if (CL_ == 2) {
        // drain: the partner's consumers arrive on our empty barriers until its last tile; stay alive until then
        for (int i = max(0, g - STAGES_); i < g; ++i) {
          const int st = i % STAGES_;
          while (!mbar_try_cl(bar_empty + 8 * st, (i / STAGES_) & 1)) { }
        }
      }
    }
    return;
  }
  // setmaxnreg draws from the CTA's launch allocation: NWG 4: 640 x 96 >= 128 x 24 + 512 x 112; NWG 3: 512 x 128 >=
  // 128 x 24 + 384 x 160; NWG 2: 384 x 168 >= 128 x 24 + 256 x 232 (asking for more deadlocks the CTA)
  if (NWG_ == 4) setmaxnreg_inc<112>(); else if (NWG_ == 3) setmaxnreg_inc<160>(); else setmaxnreg_inc<232>();
  if (!p.qkv_early) griddep_wait();
  const int cw = wg - 1;
  const int wt = tid & 127, warp = wt >> 5, lane = wt & 31, g = lane >> 2, t4 = lane & 3;
  // pf4-t1 qhp: non-persistent configs issue the first item's independent global loads together, up front: seq_lens
  // (unit_of), k_scale, v_scale, the thread's RoPE frequency and its two q-row pairs (E6's order made them a 5-deep
  // dependent chain: k_scale -> seq_lens -> inv_freq + sincos + bar -> q rows). Same loads and values, same
  // arithmetic in the same order: bitwise.
  Unit qhp_u = {};
  uint4 qhp_q[2][2];
  uint32_t qhp_g[2][8];
  float qhp_ks = 1.f, qhp_vs = 1.f, qhp_if = 0.f;
  if (!PERS_ && NWG_ == 2) {   // pf4-t1 g1
    qhp_u = unit_of<QB, CL_, TPS>(p, item_of<PERS_>(0, p.nitems));
    qhp_ks = p.k_scale[0];
    qhp_vs = p.v_scale[0];
    if (p.rope) qhp_if = p.inv_freq[wt & 31];
    const int qhp_q0 = qhp_u.qb * QB + cw * MG * 8;
    #pragma unroll
    for (int ii = 0; ii < 2; ++ii) {
      const int qi = qhp_q0 + 2 * warp + ii;
      qhp_q[ii][0] = make_uint4(0, 0, 0, 0); qhp_q[ii][1] = make_uint4(0, 0, 0, 0);
      if (qi < p.L) {
        const uint4* src = reinterpret_cast<const uint4*>(p.qkv + ((size_t)qhp_u.b * p.L + qi) * 2304 +
                                                          (qhp_u.h * 8 + (lane >> 2)) * 64 + (lane & 3) * 16);
        qhp_q[ii][0] = src[0]; qhp_q[ii][1] = src[1];
      }
    }
    // pf4-t1 qhp2: the epilogue's gate words too (same addresses and order as the gpre block below)
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int qi = min(qhp_q0 + 2 * warp + r, p.L - 1);
      const uint32_t* gp = reinterpret_cast<const uint32_t*>(p.qkv + ((size_t)qhp_u.b * p.L + qi) * 2304 + 1280 +
                                                             (qhp_u.h * 8 + g) * 64 + 2 * t4);
      #pragma unroll
      for (int q = 0; q < 8; ++q) qhp_g[r][q] = __ldg(gp + 4 * q);
    }
  }
  // P codes (bit-linear E4M3): code = round(S * alpha + k) per row; k is an integer offset per row (the row "state").
  // alpha = 8 * sm_scale * qk_scale_factor * log2(e) * k_scale (8 codes per log2 unit).
  // FOLD (alpha >= 1): Q is pre-scaled by beta = alpha / 2^E in [1, 2) before its E4M3 cast (E4M3 with a per-tensor
  //   scale: same relative precision), so S' = Q'K is in code units / 2^E and ONE fma.relu per score pair gives the
  //   code: relu(S' * 2^(E-24) + k * 2^-24) is the f16 subnormal whose bit pattern IS the code (exact power-of-2
  //   multiply, one rounding onto the subnormal integer grid). State c = k * 2^-24 (f16).
  // else (alpha < 1, e.g. kv_scale 1/64): the r5 two-fma path y = S * alpha16 + b in [1024, 2048), then
  //   relu(y * 2^-24 - 2^-14). State b = 1024 + k (f16).
  // Both: state_new = min(state_old, fma(rowmax, -mul, cst)); O correction = 2^((state_new - state_old) * kap).
  const float alpha = p.scale_log2 * ((PERS_ || NWG_ != 2) ? p.k_scale[0] : qhp_ks) * 8.0f;   // pf4-t1 qhp
  int Eexp = 0;
  (void)frexpf(alpha, &Eexp);                         // alpha = f * 2^Eexp, f in [0.5, 1)
  Eexp -= 1;                                          // alpha = beta * 2^Eexp, beta in [1, 2)
  // x75: warp-uniform for the compiler (lane-0 broadcast) so the per-step FOLD test can live in a uniform predicate
  const bool fold = __shfl_sync(0xffffffffu, (int)((alpha >= 1.0f) && (Eexp <= 30)), 0) != 0;
  const float qmul = fold ? ldexpf(alpha, -Eexp) : 1.0f;
  const __half mulh = fold ? __float2half_rn(ldexpf(1.0f, Eexp - 24)) : __float2half_rn(alpha);
  const uint32_t mul2 = (uint32_t)__half_as_ushort(mulh) * 0x10001u;
  const uint32_t nmul2 = mul2 ^ 0x80008000u;
  const uint32_t cst2 = fold ? 0x00780078u : (uint32_t)__half_as_ushort(__float2half_rn(1144.0f)) * 0x10001u;
  const uint32_t cstT2 = fold ? 0x007D007Du : (uint32_t)__half_as_ushort(__float2half_rn(1149.0f)) * 0x10001u;   // p2a1 hz: move test at code 125
  const uint32_t cstU2 = fold ? 0x00580058u : (uint32_t)__half_as_ushort(__float2half_rn(1112.0f)) * 0x10001u;   // p2a1 hz: (re-)target code 88
  const uint32_t cstTz2 = fold ? 0x007D007Du : (uint32_t)__half_as_ushort(__float2half_rn(1149.0f)) * 0x10001u;   // p2a3 zx: PIPE-2 move test at code 125
  const uint32_t cstUz2 = fold ? 0x00580058u : (uint32_t)__half_as_ushort(__float2half_rn(1112.0f)) * 0x10001u;   // p2a3 zx: PIPE-2 (re-)target code 88
  const uint32_t init2 = fold ? (uint32_t)__half_as_ushort(__float2half_rn(1.0f / 1024.0f)) * 0x10001u
                              : (uint32_t)__half_as_ushort(__float2half_rn(30000.0f)) * 0x10001u;
  const float kap = fold ? 2097152.0f : 0.125f;       // state units -> log2 units (2^24 / 8, or 1 / 8)
  const float vsc = (PERS_ || NWG_ != 2) ? p.v_scale[0] : qhp_vs;   // pf4-t1 qhp
  int gb = 0;                                         // global tile counter at the start of the current item
  for (int jt = 0; ; ++jt) {
  const int item = item_of<PERS_>(jt, nitems);
  if (item < 0) break;
  const Unit U = ((!PERS_ && NWG_ == 2) && jt == 0) ? qhp_u : unit_of<QB, CL_, TPS>(p, item);   // pf4-t1 qhp g1
  // group gi of this warpgroup: queries qbase + 8*gi .. +7 (x 8 heads = 64 rows). Thread rows: r=0 -> row 16*warp+g
  // (query +2*warp), r=1 -> row +8 (query +2*warp+1); head = g.
  const int qbase = U.qb * QB + cw * MG * 8;
  // ---- this warpgroup's Q tiles (rows (query i, head hh) = 8*i + hh, E4M3, SW64) straight from qkv:
  //      per-head RMSNorm (eps 1e-5), interleaved RoPE on sliding layers, RN E4M3 (qk_scale_factor is in the softmax scale)
  {
    if (PERS_) mbar_wait_c(bar_qf + 8 * (jt & 1), (jt >> 1) & 1);   // this item's q rows are in smem
    float2* cs = reinterpret_cast<float2*>(sm + SM::CS_OFF + cw * 2048);
    const int hh = lane >> 2, sub = lane & 3;
    for (int gi = 0; gi < MG; ++gi) {
      const int q0 = qbase + 8 * gi;
      if (p.rope) {
        for (int e = wt; e < 256; e += 128) {
          float sn, cn;
          sincosf((float)(U.seq + q0 + (e >> 5)) * ((PERS_ || NWG_ != 2) ? p.inv_freq[e & 31] : qhp_if), &sn, &cn);   // pf4-t1 qhp: e & 31 == wt & 31
          cs[e] = make_float2(cn, sn);
        }
        named_bar(2 + cw, 128);
      }
      uint8_t* qt = sm + SM::Q_OFF + (cw * MG + gi) * 4096;
      #pragma unroll
      for (int ii = 0; ii < 2; ++ii) {
        const int i = 2 * warp + ii, qi = q0 + i, row = 8 * i + hh;
        float x[16];
        #pragma unroll
        for (int e = 0; e < 16; ++e) x[e] = 0.f;
        if (qi < p.L) {
          const uint4* src = PERS_
              ? reinterpret_cast<const uint4*>(sm + SM::QIN_OFF + ((jt & 1) * QB + cw * MG * 8 + 8 * gi + i) * 1024 + hh * 128 + sub * 32)
              : reinterpret_cast<const uint4*>(p.qkv + ((size_t)U.b * p.L + qi) * 2304 + (U.h * 8 + hh) * 64 + sub * 16);
          #pragma unroll
          for (int u2 = 0; u2 < 2; ++u2) {
            const uint4 r4 = (PERS_ || NWG_ != 2) ? src[u2] : qhp_q[ii][u2];   // pf4-t1 qhp
            const uint32_t wv[4] = {r4.x, r4.y, r4.z, r4.w};
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
              __nv_bfloat162 t2 = *reinterpret_cast<const __nv_bfloat162*>(&wv[e]);
              x[8 * u2 + 2 * e] = __low2float(t2);
              x[8 * u2 + 2 * e + 1] = __high2float(t2);
            }
          }
        }
        float ss = 0.f;
        #pragma unroll
        for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        const float inv = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
        #pragma unroll
        for (int e = 0; e < 16; ++e) x[e] *= inv;
        if (p.rope) {
          #pragma unroll
          for (int jj = 0; jj < 8; ++jj) {
            const float2 c2 = cs[i * 32 + sub * 8 + jj];
            const float e0 = x[2 * jj], o0 = x[2 * jj + 1];
            x[2 * jj] = e0 * c2.x - o0 * c2.y;
            x[2 * jj + 1] = e0 * c2.y + o0 * c2.x;
          }
        }
        #pragma unroll
        for (int e = 0; e < 16; ++e) x[e] *= qmul;    // FOLD: the per-tensor query scale beta (1 otherwise)
        const uint4 v = make_uint4(pack_e4m3x4(x[0], x[1], x[2], x[3]), pack_e4m3x4(x[4], x[5], x[6], x[7]),
                                   pack_e4m3x4(x[8], x[9], x[10], x[11]), pack_e4m3x4(x[12], x[13], x[14], x[15]));
        *reinterpret_cast<uint4*>(qt + row * 64 + 16 * (sub ^ ((row >> 1) & 3))) = v;
      }
      if (p.rope) named_bar(2 + cw, 128);    // cs is rewritten for the next group
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // generic smem writes -> wgmma (async proxy) reads
    named_bar(2 + cw, 128);
    if (PERS_ && wt == 0) mbar_arrive(bar_qe + 8 * (jt & 1));      // this warpgroup is done with the q rows
  }
  if (jt == 0 && (OVL_ ? p.qkv_early > 0 : p.qkv_early != 0)) griddep_wait();   // c6s4: qkv_early -1 = overlap mode (prep_p is the PDL primary; overlap instantiation only)
  const int kq0 = U.seq + qbase - U.kstart;         // relative key index of the group-0 first query
  const int kqt = kq0 + 2 * warp;                   // this thread's r=0 query, group 0

  static_assert(MG == 1 && TPS == 1 && (PIPE_ == 1 || PIPE_ == 2) && CL_ == 1 && (PERS_ == 0 || PIPE_ == 2) &&
                (STAGES_ & (STAGES_ - 1)) == 0,
                "r6 main loop: MG 1, TPS 1, PIPE 1, no clusters, one item per CTA, even STAGES");
  float o[MG][36];
  uint32_t stt[MG];                                   // row state per group (f16x2: r = 0 low, r = 1 high)
  #pragma unroll
  for (int gi = 0; gi < MG; ++gi) {
    #pragma unroll
    for (int i = 0; i < 36; ++i) o[gi][i] = 0.f;
    stt[gi] = init2;
  }
  uint32_t bst[2] = {init2, init2};                   // x76: per-row state broadcasts (P operands), kept in registers
  uint32_t sb[32];                                    // S accumulators
  uint32_t pb[2][16];                                 // P (E4M3 codes), double-buffered across PV

  const uint64_t dq0 = desc_sw64(smem_u32(sm + SM::Q_OFF + cw * MG * 4096));
  const uint64_t dk0 = desc_sw64(smem_u32(sm + SM::K_OFF));   // stage s: + s * KST / 16 (no carry: smem < 256 KB)
  const uint64_t dv0 = desc_sw128(smem_u32(sm + SM::V_OFF));

  // S (in sv) of group gi for the tile at relative key k0 -> P bytes (pv); returns true when the row state moved
  // (then O must be multiplied by corr[0..1] before the next PV)
  auto softmax = [&](uint32_t* sv, uint32_t* pv, const int gi, const int k0, float* corr) -> bool {
    const int hi_min = kq0 + 8 * gi;                          // first query of the group (warpgroup-uniform)
    const int lo_max = p.window ? kq0 + 8 * gi + 7 - p.window + 1 : -2147483647;
    if constexpr (PIPE_ == 2) {
    const bool need_hi = k0 + BN - 1 > hi_min, need_lo = k0 < lo_max;     // warp-uniform
    if (__any_sync(0xffffffffu, need_hi || need_lo)) {                    // vote: no divergence bookkeeping
      // Masked keys get min(x, g) with g = (t + 0.5) * 65504 where t is the signed distance (in keys) inside the
      // valid range: valid -> g >= 32752 > |x| (x unchanged), invalid -> g <= -32752 (P = 0 on both P paths; the row
      // max of valid keys is unaffected). f16 integers are exact near the boundary; far away only the sign matters.
      // Per register: 2 ops per active bound + 1 min (r5: ~10 integer ops per register).
      #pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int hk = kqt + 8 * gi + r;                      // last valid key of row r (causal)
        const int cb = k0 + 2 * t4;                           // column of half 0 of register j = 0
        const float uh = (float)(hk - cb);                    // half e valid_hi iff uh - 8j - e >= 0
        const uint32_t u2 = pack_h2(uh + 0.5f, uh - 0.5f);
        uint32_t l2 = 0;
        if (need_lo) {
          const float ul = (float)(cb - (hk - p.window + 1)); // half e valid_lo iff ul + 8j + e >= 0
          l2 = pack_h2(ul + 0.5f, ul + 1.5f);
        }
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
          uint32_t x = sv[2 * j + r];
          if (need_hi) x = hmin2(x, hmul2(hadd2(u2, pack_h2i(-8 * j)), 0x7BFF7BFFu));
          if (need_lo) x = hmin2(x, hmul2(hadd2(l2, pack_h2i(8 * j)), 0x7BFF7BFFu));
          sv[2 * j + r] = x;
        }
      }
    }
    } else {
    if (__any_sync(0xffffffffu, k0 + BN - 1 > hi_min || k0 < lo_max)) {   // uniform: vote, no divergence
      #pragma unroll
      for (int j = 0; j < 16; ++j) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int hk = kqt + 8 * gi + r;
          const int lk = p.window ? hk - p.window + 1 : -2147483647;
          const int c = k0 + 8 * j + 2 * t4;
          uint32_t x = sv[2 * j + r];
          if (c > hk || c < lk) x = (x & 0xFFFF0000u) | 0xFC00u;
          if (c + 1 > hk || c + 1 < lk) x = (x & 0x0000FFFFu) | 0xFC000000u;
          sv[2 * j + r] = x;
        }
      }
    }
    }
    if constexpr (PIPE_ == 2) {
      // p2a3 zx (sliding layers): x74 thread-local move test at code 125, x76 P after the vote (from bst)
      const uint32_t old = stt[gi];
      uint32_t m;
      uint32_t m2[2];
      #pragma unroll
      for (int r = 0; r < 2; ++r) {                         // balanced max tree (16 regs -> 1)
        uint32_t a[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = hmax2(sv[2 * (2 * j) + r], sv[2 * (2 * j + 1) + r]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) a[j] = hmax2(a[2 * j], a[2 * j + 1]);
        a[0] = hmax2(a[0], a[1]); a[2] = hmax2(a[2], a[3]);
        m2[r] = hmax2(a[0], a[2]);
      }
      m = hmax2(__byte_perm(m2[0], m2[1], 0x5410), __byte_perm(m2[0], m2[1], 0x7632));
      const bool moved = __any_sync(0xffffffffu, hmin2(old, hfma2(m, nmul2, cstTz2)) != old);   // warp-uniform
      if (moved) {
        m = hmax2(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = hmax2(m, __shfl_xor_sync(0xffffffffu, m, 2));
        const uint32_t nw = hmin2(old, hfma2(m, nmul2, cstUz2));   // fully masked rows: cand = +inf, unchanged
        stt[gi] = nw;
        corr[0] = ex2((h2f_lo(nw) - h2f_lo(old)) * kap);
        corr[1] = ex2((h2f_hi(nw) - h2f_hi(old)) * kap);
        bst[0] = __byte_perm(nw, nw, 0x1010); bst[1] = __byte_perm(nw, nw, 0x3232);
      }
      if (fold) {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          pv[4 * ks + 0] = bitlin1(sv[2 * (4 * ks) + 0], sv[2 * (4 * ks + 1) + 0], mul2, bst[0]);
          pv[4 * ks + 1] = bitlin1(sv[2 * (4 * ks) + 1], sv[2 * (4 * ks + 1) + 1], mul2, bst[1]);
          pv[4 * ks + 2] = bitlin1(sv[2 * (4 * ks + 2) + 0], sv[2 * (4 * ks + 3) + 0], mul2, bst[0]);
          pv[4 * ks + 3] = bitlin1(sv[2 * (4 * ks + 2) + 1], sv[2 * (4 * ks + 3) + 1], mul2, bst[1]);
        }
      } else {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          pv[4 * ks + 0] = bitlin4(sv[2 * (4 * ks) + 0], sv[2 * (4 * ks + 1) + 0], mul2, bst[0]);
          pv[4 * ks + 1] = bitlin4(sv[2 * (4 * ks) + 1], sv[2 * (4 * ks + 1) + 1], mul2, bst[1]);
          pv[4 * ks + 2] = bitlin4(sv[2 * (4 * ks + 2) + 0], sv[2 * (4 * ks + 3) + 0], mul2, bst[0]);
          pv[4 * ks + 3] = bitlin4(sv[2 * (4 * ks + 2) + 1], sv[2 * (4 * ks + 3) + 1], mul2, bst[1]);
        }
      }
      return moved;
    } else {
      uint32_t m2[2];
      #pragma unroll
      for (int r = 0; r < 2; ++r) {                             // balanced max tree (16 regs -> 1)
        uint32_t a[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = hmax2(sv[2 * (2 * j) + r], sv[2 * (2 * j + 1) + r]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) a[j] = hmax2(a[2 * j], a[2 * j + 1]);
        a[0] = hmax2(a[0], a[1]); a[2] = hmax2(a[2], a[3]);
        m2[r] = hmax2(a[0], a[2]);
      }
      // both rows in one f16x2 (low: r = 0, high: r = 1), then the quad (4 threads per row) reduction
      uint32_t m = hmax2(__byte_perm(m2[0], m2[1], 0x5410), __byte_perm(m2[0], m2[1], 0x7632));
      m = hmax2(m, __shfl_xor_sync(0xffffffffu, m, 1));
      m = hmax2(m, __shfl_xor_sync(0xffffffffu, m, 2));
      const uint32_t old = stt[gi];
      const uint32_t nw = hmin2(old, hfma2(m, nmul2, PIPE_ == 1 ? cstU2 : cst2));   // p2a1 hz: PIPE-1 first-tile target (fully masked rows: +inf)
      stt[gi] = nw;
      uint32_t b0, b1;                                          // per-row broadcasts (low half, high half): the
      {                                                         // compiler folds them into HFMA2 .H0_H0 / .H1_H1 selectors
        const __half2 h = *reinterpret_cast<const __half2*>(&nw);
        const __half2 l2 = __low2half2(h), u2 = __high2half2(h);
        b0 = *reinterpret_cast<const uint32_t*>(&l2); b1 = *reinterpret_cast<const uint32_t*>(&u2);
      }
      if (fold) {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          pv[4 * ks + 0] = bitlin1(sv[2 * (4 * ks) + 0], sv[2 * (4 * ks + 1) + 0], mul2, b0);
          pv[4 * ks + 1] = bitlin1(sv[2 * (4 * ks) + 1], sv[2 * (4 * ks + 1) + 1], mul2, b1);
          pv[4 * ks + 2] = bitlin1(sv[2 * (4 * ks + 2) + 0], sv[2 * (4 * ks + 3) + 0], mul2, b0);
          pv[4 * ks + 3] = bitlin1(sv[2 * (4 * ks + 2) + 1], sv[2 * (4 * ks + 3) + 1], mul2, b1);
        }
      } else {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          pv[4 * ks + 0] = bitlin4(sv[2 * (4 * ks) + 0], sv[2 * (4 * ks + 1) + 0], mul2, b0);
          pv[4 * ks + 1] = bitlin4(sv[2 * (4 * ks) + 1], sv[2 * (4 * ks + 1) + 1], mul2, b1);
          pv[4 * ks + 2] = bitlin4(sv[2 * (4 * ks + 2) + 0], sv[2 * (4 * ks + 3) + 0], mul2, b0);
          pv[4 * ks + 3] = bitlin4(sv[2 * (4 * ks + 2) + 1], sv[2 * (4 * ks + 3) + 1], mul2, b1);
        }
      }
      const bool moved = __any_sync(0xffffffffu, nw != old);   // warp-uniform; unmoved rows get ex2(0) = 1
      if (moved) {
        corr[0] = ex2((h2f_lo(nw) - h2f_lo(old)) * kap);
        corr[1] = ex2((h2f_hi(nw) - h2f_hi(old)) * kap);
      }
      return moved;
    }
  };
  // x70 (PIPE 1 = full layers): speculative P. The P bytes are first computed from the OLD row state, in the basic
  // block of the row-max tree and its quad shuffles (ptxas fills their latency with them; r7b ran them after the state
  // update, on the chain to the next QK issue). After the state update one warp vote decides: no row of the warp moved
  // -> the speculative bytes ARE the final bytes (P depends on S and the state only); otherwise they are recomputed from
  // the new state. Outputs are bitwise those of softmax(). Long CTAs move rarely (a row moves at step k with
  // probability ~1/k: ~12-20% of the steps of a 300-600-tile CTA have a moved row in the warp). The non-FOLD path
  // (alpha < 1, e.g. kv_scale 1/64) always recomputes with its two-fma P. need_mask = the warp-uniform causal / window
  // test, voted by the caller BEFORE the QK wait (it does not depend on S).
  auto mask1 = [&](uint32_t* sv, const int k0) {
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      #pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int hk = kqt + r;
        const int lk = p.window ? hk - p.window + 1 : -2147483647;
        const int c = k0 + 8 * j + 2 * t4;
        uint32_t x = sv[2 * j + r];
        if (c > hk || c < lk) x = (x & 0xFFFF0000u) | 0xFC00u;
        if (c + 1 > hk || c + 1 < lk) x = (x & 0x0000FFFFu) | 0xFC000000u;
        sv[2 * j + r] = x;
      }
    }
  };
  // x74 (PIPE 1): the moved test needs no quad shuffles: cand(m) = fma(m, -mul, cst) is monotone non-increasing in m
  // (RN rounding is monotone), so cand(quad max) = min over the quad of the thread-local cand, and a row state moves iff
  // some thread's local candidate is below it. The quad reduction runs only when the warp moved; P is then computed
  // from the final state (= old when nothing moved): outputs bitwise = r7b. The mask runs in the caller's branch.
  auto softmax1 = [&](uint32_t* sv, uint32_t* pv, const int k0, const bool need_mask, float* corr) -> bool {
    if (need_mask) mask1(sv, k0);
    const uint32_t old = stt[0];
    uint32_t m2[2];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {                             // balanced max tree (16 regs -> 1)
      uint32_t a[8];
      #pragma unroll
      for (int j = 0; j < 8; ++j) a[j] = hmax2(sv[2 * (2 * j) + r], sv[2 * (2 * j + 1) + r]);
      #pragma unroll
      for (int j = 0; j < 4; ++j) a[j] = hmax2(a[2 * j], a[2 * j + 1]);
      a[0] = hmax2(a[0], a[1]); a[2] = hmax2(a[2], a[3]);
      m2[r] = hmax2(a[0], a[2]);
    }
    uint32_t m = hmax2(__byte_perm(m2[0], m2[1], 0x5410), __byte_perm(m2[0], m2[1], 0x7632));
    const bool moved = __any_sync(0xffffffffu, hmin2(old, hfma2(m, nmul2, cstT2)) != old);   // p2a1 hz: warp-uniform
    uint32_t nw = old;
    if (moved) {
      m = hmax2(m, __shfl_xor_sync(0xffffffffu, m, 1));
      m = hmax2(m, __shfl_xor_sync(0xffffffffu, m, 2));
      nw = hmin2(old, hfma2(m, nmul2, cstU2));                // p2a1 hz: re-target (fully masked rows: +inf, unchanged)
      stt[0] = nw;
      corr[0] = ex2((h2f_lo(nw) - h2f_lo(old)) * kap);
      corr[1] = ex2((h2f_hi(nw) - h2f_hi(old)) * kap);
      bst[0] = __byte_perm(nw, nw, 0x1010); bst[1] = __byte_perm(nw, nw, 0x3232);   // x76: only when moved
    }
    (void)nw;
    const uint32_t b0 = bst[0], b1 = bst[1];                  // x76: = broadcasts of the final state
    if (fold) {
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        pv[4 * ks + 0] = bitlin1(sv[2 * (4 * ks) + 0], sv[2 * (4 * ks + 1) + 0], mul2, b0);
        pv[4 * ks + 1] = bitlin1(sv[2 * (4 * ks) + 1], sv[2 * (4 * ks + 1) + 1], mul2, b1);
        pv[4 * ks + 2] = bitlin1(sv[2 * (4 * ks + 2) + 0], sv[2 * (4 * ks + 3) + 0], mul2, b0);
        pv[4 * ks + 3] = bitlin1(sv[2 * (4 * ks + 2) + 1], sv[2 * (4 * ks + 3) + 1], mul2, b1);
      }
    } else {
      #pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        pv[4 * ks + 0] = bitlin4(sv[2 * (4 * ks) + 0], sv[2 * (4 * ks + 1) + 0], mul2, b0);
        pv[4 * ks + 1] = bitlin4(sv[2 * (4 * ks) + 1], sv[2 * (4 * ks + 1) + 1], mul2, b1);
        pv[4 * ks + 2] = bitlin4(sv[2 * (4 * ks + 2) + 0], sv[2 * (4 * ks + 3) + 0], mul2, b0);
        pv[4 * ks + 3] = bitlin4(sv[2 * (4 * ks + 2) + 1], sv[2 * (4 * ks + 3) + 1], mul2, b1);
      }
    }
    return moved;
  };
  const int lo_max1 = p.window ? kq0 + 7 - p.window + 1 : -2147483647;   // x70: group 0 (MG 1) mask bounds
  auto issue_qk = [&](uint32_t* sv, const uint64_t dk) {
    wg_fence();
    wg_qk(sv, dq0, dk, 0);
    wg_qk(sv, dq0 + 2, dk + 2, 1);
    wg_commit();
  };
  auto issue_pv = [&](float* ov, const uint32_t* pv, const uint64_t dv) {
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) wg_pv(ov, pv + 4 * ks, dv + 2 * ks);
    wg_commit();
  };

  // the epilogue's gate values (bf16 pairs of this thread's rows and columns) are loaded now, so their global-memory
  // latency hides under the main loop instead of sitting in the epilogue
  uint32_t gpre[MG][2][8];
  #pragma unroll
  for (int gi = 0; gi < MG; ++gi) {
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int qi = min(qbase + 8 * gi + 2 * warp + r, p.L - 1);
      const uint32_t* gp = reinterpret_cast<const uint32_t*>(p.qkv + ((size_t)U.b * p.L + qi) * 2304 + 1280 + (U.h * 8 + g) * 64 + 2 * t4);
      #pragma unroll
      for (int q = 0; q < 8; ++q) gpre[gi][r][q] = ((!PERS_ && NWG_ == 2) && jt == 0 && gi == 0) ? qhp_g[r][q] : __ldg(gp + 4 * q);   // pf4-t1 qhp2
    }
  }
  if (U.n > 0) {
    // Steps k = tiles. One unrolled step per stage (UNR = STAGES): stage indices, descriptors and barrier addresses
    // are compile-time; the full-barrier parity is one loop-carried bit. The wgmma sequence is identical on every path
    // (C7514): every step issues QK of the next step (a dummy, fully masked one past the end: it reads a stage that
    // holds stale but finite data - all stages are zero-filled at CTA start and only ever hold image bytes), then PV of
    // this step, waits for QK, runs softmax, waits for PV. Dummy steps are exact no-ops (P = 0, state unchanged).
    // PIPE 1: UNR = STAGES (compile-time stages; long full-layer CTAs). PIPE 2: UNR = 2 (<= 1 dummy step per CTA:
    // short sliding CTAs of ~17 tiles), stage = tile & (STAGES - 1).
    constexpr int UNR = (PIPE_ == 1) ? STAGES_ : 2;
    constexpr unsigned SMASK = STAGES_ - 1;           // stage of tile t = t & SMASK (one item per CTA: gb = 0)
    const int NSTEP = U.n;
    const int NPAD = ((NSTEP + UNR - 1) / UNR) * UNR;
    constexpr int KDUMMY = 1 << 29;
    const unsigned g0 = PERS_ ? (unsigned)gb : 0u;  // persistent: this item's first global tile (ring position)
    if (PERS_) mbar_wait_c(bar_full + 8 * (g0 & SMASK), (g0 / STAGES_) & 1u); else mbar_wait(bar_full, 0);
    issue_qk(sb, dk0 + (uint64_t)((g0 & SMASK) * (unsigned)(SM::KST >> 4)));
    wg_wait<0>();
    {
      float c0[2];
      softmax(sb, pb[0], 0, U.begin * BN, c0);         // O is zero: no rescale
    }
    bst[0] = __byte_perm(stt[0], stt[0], 0x1010); bst[1] = __byte_perm(stt[0], stt[0], 0x3232);   // x76 (PIPE 1 loop)
    if (1 < NSTEP) {
      if (PERS_) mbar_wait_c(bar_full + 8 * ((g0 + 1) & SMASK), ((g0 + 1) / STAGES_) & 1u); else mbar_wait(bar_full + 8, 0);
    }
    if constexpr (PIPE_ == 1) {          // x63: the x60 order on full layers only (it cost s16 +3.7 us on UNR-2 blocks)
      // x60: within an unrolled block, step k issues QK(k+1) BEFORE retiring PV(k-1): the PV(k-1) retire, the empty
      // arrive and the (rare) O rescale run while QK(k+1) is in the tensor pipe, then PV(k) is issued. Only the block's
      // last step retires its PV at the end (no wgmma group crosses the loop back-edge: C7514), as every r7a step did.
      // x79: no per-step tile guards (phantom tiles, see the producer).
      // x76: per-step bookkeeping trimmed (outputs bitwise = x74): the mask need is one warp-uniform compare of the
      // step against bounds computed once (klo: window, khi: causal diagonal and dummy steps; no vote, no per-step key
      // arithmetic); the block parity is loop-carried; the empty arrive elects its lane; the k+2 guard is evaluated only
      // when the early test missed; the row-state broadcasts live in registers (refreshed only when the state moved).
      const int khi = __shfl_sync(0xffffffffu, min(NSTEP, ((kq0 - (BN - 1)) >> 7) + 1 - U.begin), 0);
      const int klo = __shfl_sync(0xffffffffu, p.window ? -((-lo_max1) >> 7) - U.begin : -(1 << 30), 0);
      bool mvp = false;                                 // softmax(k) moved the row state: rescale O after PV(k-1)
      float cp[2] = {1.f, 1.f};
      unsigned parb = 0u;
      for (int j = 0; j < NPAD; j += UNR) {
        const unsigned par = parb;
        #pragma unroll
        for (int u = 0; u < UNR; ++u) {
          const int k = j + u;
          constexpr bool CT = (UNR == STAGES_);         // compile-time stages (j is a multiple of STAGES)
          const unsigned gk = g0 + (unsigned)k;         // global tile of step k
          const unsigned s0 = CT ? (unsigned)u : (gk & SMASK);
          const unsigned s1 = CT ? (unsigned)((u + 1) % UNR) : ((gk + 1) & SMASK);
          const unsigned s2 = CT ? (unsigned)((u + 2) % UNR) : ((gk + 2) & SMASK);
          const unsigned sp = CT ? (unsigned)((u + UNR - 1) % UNR) : ((gk - 1u) & SMASK);   // stage of tile k-1
          const unsigned ph2 = CT ? (par ^ (unsigned)((u + 2) / UNR)) : (((gk + 2) / STAGES_) & 1u);
          issue_qk(sb, dk0 + (uint64_t)(s1 * (unsigned)(SM::KST >> 4)));
          if (u > 0) {                                  // the block's first step finds PV(k-1) retired by the drain
            wg_wait<1>();                               // PV(k-1) done; QK(k+1) may still run
            mbar_arrive_one(bar_empty + 8 * sp);          // x79: phantom tiles make every arrive valid
            if (mvp) {                                  // the row state moved in softmax(k): rescale O (and its denominator)
              #pragma unroll
              for (int q = 0; q < 9; ++q) {
                o[0][4 * q] *= cp[0]; o[0][4 * q + 1] *= cp[0]; o[0][4 * q + 2] *= cp[1]; o[0][4 * q + 3] *= cp[1];
              }
            }
          }
          wg_fence();                                   // the rescaled O
          issue_pv(o[0], pb[u & 1], dv0 + (uint64_t)(s0 * (unsigned)(SM::VST >> 4)));
          // early, non-blocking test of the step-(k+2) tile: its barrier round trip overlaps the softmax instead of
          // sitting on the chain after it (diag2: NOWAIT2 989 vs 1070 clk/tile); the blocking wait below only runs if
          // the tile had not landed yet
          // x75: the early test as a 0/1 word, issued unconditionally (test_wait never blocks; past the last tile the
          // result is ORed away), consumed after the softmax
          // x76: past the last tile the test reads a phase that never completes (false) or an older phase (true): both
          // are ignored by the k+2 guard, which runs only on a miss
          const bool rdy2 = mbar_test(bar_full + 8 * s2, ph2);
          float c2[2];
          const int k1 = k + 1;                         // the tile softmaxed in this step
          // x71: the (warpgroup-uniform) mask branch is taken BEFORE the QK wait, so the row-max block starts right at it
          if (k1 < klo || k1 >= khi) {                  // x76: warp-uniform bounds (= x70's vote on k0n)
            const int k0n = (k1 < NSTEP) ? (U.begin + k1) * BN : KDUMMY;
            wg_wait_m<1>(); mask1(sb, k0n);             // QK(k+1) done; PV(k) may still run
          } else wg_wait<1>();
          const bool mv = softmax1(sb, pb[(u + 1) & 1], 0, false, c2);
          // the tile of step k+2 (if the early test missed it)
          if (!rdy2) {                                  // x79: phantom tiles complete too
            if (PERS_) mbar_wait_c(bar_full + 8 * s2, ph2); else mbar_wait(bar_full + 8 * s2, ph2); }
          if (u == UNR - 1) {                           // block end: drain
            wg_wait<0>();                               // PV(k) done
            mbar_arrive_one(bar_empty + 8 * s0);
            if (mv) {
              #pragma unroll
              for (int q = 0; q < 9; ++q) {
                o[0][4 * q] *= c2[0]; o[0][4 * q + 1] *= c2[0]; o[0][4 * q + 2] *= c2[1]; o[0][4 * q + 3] *= c2[1];
              }
            }
          } else {
            mvp = mv; cp[0] = c2[0]; cp[1] = c2[1];
          }
        }
        parb ^= 1u;
      }
    } else {
      for (int j = 0; j < NPAD; j += UNR) {
        const unsigned par = (unsigned)(j / UNR) & 1u;
        #pragma unroll
        for (int u = 0; u < UNR; ++u) {
          const int k = j + u;
          if (k >= NSTEP) break;                        // c6q1: no dummy step
          const bool real = k < NSTEP;
          const bool real_next = k + 1 < NSTEP;
          constexpr bool CT = (UNR == STAGES_);         // compile-time stages (j is a multiple of STAGES)
          const unsigned gk = g0 + (unsigned)k;         // global tile of step k
          const unsigned s0 = CT ? (unsigned)u : (gk & SMASK);
          const unsigned s1 = CT ? (unsigned)((u + 1) % UNR) : ((gk + 1) & SMASK);
          const unsigned s2 = CT ? (unsigned)((u + 2) % UNR) : ((gk + 2) & SMASK);
          const unsigned ph2 = CT ? (par ^ (unsigned)((u + 2) / UNR)) : (((gk + 2) / STAGES_) & 1u);
          issue_qk(sb, dk0 + (uint64_t)(s1 * (unsigned)(SM::KST >> 4)));
          issue_pv(o[0], pb[u & 1], dv0 + (uint64_t)(s0 * (unsigned)(SM::VST >> 4)));
          // early, non-blocking test of the step-(k+2) tile: its barrier round trip overlaps the softmax instead of
          // sitting on the chain after it (diag2: NOWAIT2 989 vs 1070 clk/tile); the blocking wait below only runs if
          // the tile had not landed yet
          const bool rdy2 = (k + 2 < NSTEP) ? mbar_test(bar_full + 8 * s2, ph2) : true;
          float c2[2];
          wg_wait<1>();                                 // QK(k+1) done; PV(k) may still run
          const bool mv = softmax(sb, pb[(u + 1) & 1], 0, real_next ? (U.begin + k + 1) * BN : KDUMMY, c2);
          // the tile of step k+2 (if the early test missed it)
          if (!rdy2) { if (PERS_) mbar_wait_c(bar_full + 8 * s2, ph2); else mbar_wait(bar_full + 8 * s2, ph2); }
          wg_wait<0>();                                 // PV(k) done
          if (real && lane == 0) mbar_arrive(bar_empty + 8 * s0);
          if (mv) {                                     // the row state moved: rescale O (and its denominator)
            #pragma unroll
            for (int q = 0; q < 9; ++q) {
              o[0][4 * q] *= c2[0]; o[0][4 * q + 1] *= c2[0]; o[0][4 * q + 2] *= c2[1]; o[0][4 * q + 3] *= c2[1];
            }
          }
        }
      }
    }
  }
  float mu[MG][2];                                    // log2-unit row references (common offset cancels in merges)
  #pragma unroll
  for (int gi = 0; gi < MG; ++gi) { mu[gi][0] = -h2f_lo(stt[gi]) * kap; mu[gi][1] = -h2f_hi(stt[gi]) * kap; }

  // ------------------------------------------------------------------ epilogue
  bool emit = true;
  float* wsu = p.ws + (size_t)(CL_ == 1 ? U.wsb : U.u * p.nsmax) * ROWS * WSROW;
  constexpr bool SMG_ = (PERS_ == 0 && CL_ == 1 && PIPE_ == 1);   // cpm_attn2 sm: static merger = the unit's highest split
  if (U.nsu > 1 && !(SMG_ && U.split == U.nsu - 1)) {
    float* mine = wsu + (size_t)U.split * ROWS * WSROW;
    #pragma unroll
    for (int gi = 0; gi < MG; ++gi) {
      #pragma unroll
      for (int r = 0; r < 2; ++r) {
        float* rowp = mine + (size_t)((cw * MG + gi) * 64 + 16 * warp + g + 8 * r) * WSROW;
        #pragma unroll
        for (int q = 0; q < 8; ++q)
          *reinterpret_cast<float2*>(rowp + 8 * q + 2 * t4) = make_float2(o[gi][4 * q + 2 * r], o[gi][4 * q + 2 * r + 1]);
        if (t4 == 0) { rowp[64] = o[gi][32 + 2 * r]; rowp[65] = mu[gi][r]; }
      }
    }
    // release: the barrier orders every consumer thread's partial stores before thread 0's gpu-scope fence
    // (cumulative), which precedes its arrival on the unit counter; the last arriver's fence acquires the others'
    named_bar(1, NWG_ * 128);
    if (wt == 0 && cw == 0) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      const int old = atomicAdd(p.counters + U.u, 1);
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      *flag = (!SMG_ && old == U.nsu - 1) ? 1 : 0;   // cpm_attn2 sm: lower splits only publish
    }
    named_bar(1, NWG_ * 128);
    emit = (*flag != 0);
  } else if (U.nsu > 1) {   // cpm_attn2 sm: the static merger waits for the nsu - 1 lower splits (acquire)
    if (wt == 0 && cw == 0) cpm2_wait_ge(p.counters + U.u, U.nsu - 1, 0);
    named_bar(1, NWG_ * 128);
  }
  if (SMG_ && U.nsu == 2 && emit) {   // cpm_attn2: 2-way unit, partner split 0: all partner loads first
    #pragma unroll
    for (int gi = 0; gi < MG; ++gi) {
      float msx[2], lsx[2];
      float2 pvx[2][8];
      #pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int row = (cw * MG + gi) * 64 + 16 * warp + g + 8 * r;
        const float* rowp = wsu + ((size_t)(0) * ROWS + row) * WSROW;
        msx[r] = __ldcg(rowp + 65);
        lsx[r] = __ldcg(rowp + 64);
        #pragma unroll
        for (int q = 0; q < 8; ++q) pvx[r][q] = __ldcg(reinterpret_cast<const float2*>(rowp + 8 * q + 2 * t4));
      }
      #pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float M = fmaxf(mu[gi][r], msx[r]);
        const float fself = (mu[gi][r] == -INFINITY) ? 0.f : ex2(mu[gi][r] - M);
        float l = o[gi][32 + 2 * r] * fself;
        #pragma unroll
        for (int q = 0; q < 8; ++q) { o[gi][4 * q + 2 * r] *= fself; o[gi][4 * q + 2 * r + 1] *= fself; }
        const float f = (msx[r] == -INFINITY) ? 0.f : ex2(msx[r] - M);
        l += lsx[r] * f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
          o[gi][4 * q + 2 * r] += pvx[r][q].x * f;
          o[gi][4 * q + 2 * r + 1] += pvx[r][q].y * f;
        }
        o[gi][32 + 2 * r] = l;
      }
    }
  } else
  if (U.nsu > 1 && emit) {
    // last CTA of the unit: merge all splits into registers
    #pragma unroll
    for (int gi = 0; gi < MG; ++gi) {
      #pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int row = (cw * MG + gi) * 64 + 16 * warp + g + 8 * r;
        float M = mu[gi][r];
        for (int sp = 0; sp < U.nsu; ++sp) {
          if (sp == U.split) continue;
          M = fmaxf(M, __ldcg(wsu + ((size_t)sp * ROWS + row) * WSROW + 65));
        }
        const float fself = (mu[gi][r] == -INFINITY) ? 0.f : ex2(mu[gi][r] - M);
        float l = o[gi][32 + 2 * r] * fself;
        #pragma unroll
        for (int q = 0; q < 8; ++q) { o[gi][4 * q + 2 * r] *= fself; o[gi][4 * q + 2 * r + 1] *= fself; }
        for (int sp = 0; sp < U.nsu; ++sp) {
          if (sp == U.split) continue;
          const float* rowp = wsu + ((size_t)sp * ROWS + row) * WSROW;
          const float ms = __ldcg(rowp + 65);
          const float f = (ms == -INFINITY) ? 0.f : ex2(ms - M);
          l += __ldcg(rowp + 64) * f;
          #pragma unroll
          for (int q = 0; q < 8; ++q) {
            const float2 v2 = __ldcg(reinterpret_cast<const float2*>(rowp + 8 * q + 2 * t4));
            o[gi][4 * q + 2 * r] += v2.x * f;
            o[gi][4 * q + 2 * r + 1] += v2.y * f;
          }
        }
        o[gi][32 + 2 * r] = l;
      }
    }
  }
  if (emit) {
  if constexpr (PIPE_ == 2) {   // p2a3 vs: staged, coalesced output stores (bitwise)
    uint8_t* stg = sm + SM::Q_OFF + cw * MG * 4096;   // this WG's Q tile: free after its last QK (all retired)
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float l = o[0][32 + 2 * r];
      const float sc = vsc * rcpa(l);
      float ss = 0.f;
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float a = o[0][4 * q + 2 * r] * sc, c = o[0][4 * q + 2 * r + 1] * sc;
        ss += a * a + c * c;
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float inv = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f) * sc;
      if (r == 1) named_bar(2 + cw, 128);           // pass 0's reads are done before pass 1 overwrites
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(&gpre[0][r][q]);
        const float s0 = sigm(__low2float(g2));
        const float s1 = sigm(__high2float(g2));
        *reinterpret_cast<__nv_bfloat162*>(stg + warp * 1024 + g * 128 + ((q ^ g) << 4) + t4 * 4) =
            __floats2bfloat162_rn(o[0][4 * q + 2 * r] * inv * s0, o[0][4 * q + 2 * r + 1] * inv * s1);
      }
      named_bar(2 + cw, 128);
      #pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
        const int ch = wt + 128 * h2;                 // 256 chunks of 16 B: query slot, head, column chunk
        const int w2 = ch >> 6, hd = (ch >> 3) & 7, c2 = ch & 7;
        const uint4 val = *reinterpret_cast<const uint4*>(stg + w2 * 1024 + hd * 128 + ((c2 ^ hd) << 4));
        const int qi = qbase + 2 * w2 + r;
        if (qi < p.L)
          *reinterpret_cast<uint4*>(p.out + ((size_t)U.b * p.L + qi) * 1024 + U.h * 512 + hd * 64 + c2 * 8) = val;
      }
    }
    if (PERS_) named_bar(2 + cw, 128);                // the next item's Q build rewrites the tile
  } else {
  #pragma unroll
  for (int gi = 0; gi < MG; ++gi) {
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int qi = qbase + 8 * gi + 2 * warp + r;
      const float l = o[gi][32 + 2 * r];
      const float sc = vsc * rcpa(l);
      float ss = 0.f;
      #pragma unroll
      for (int q = 0; q < 8; ++q) {
        const float a = o[gi][4 * q + 2 * r] * sc, c = o[gi][4 * q + 2 * r + 1] * sc;
        ss += a * a + c * c;
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float inv = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f) * sc;
      if (qi < p.L) {
        const size_t tok = (size_t)U.b * p.L + qi;
        const int head = U.h * 8 + g;
        (void)head;
        __nv_bfloat16* op = p.out + tok * 1024 + head * 64 + 2 * t4;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
          const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(&gpre[gi][r][q]);
          const float s0 = sigm(__low2float(g2));
          const float s1 = sigm(__high2float(g2));
          *reinterpret_cast<__nv_bfloat162*>(op + 8 * q) =
              __floats2bfloat162_rn(o[gi][4 * q + 2 * r] * inv * s0, o[gi][4 * q + 2 * r + 1] * inv * s1);
        }
      }
    }
  }
  }
  }   // emit
  gb += U.n;
  }   // work items
}

template <typename K, typename P>
static void launch_pdl(K kern, dim3 grid, dim3 block, size_t smem, cudaStream_t st, const P& prm, bool pdl, int cluster = 1) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  int na = 1;
  if (cluster > 1) {
    at[1].id = cudaLaunchAttributeClusterDimension;
    at[1].val.clusterDim.x = cluster; at[1].val.clusterDim.y = 1; at[1].val.clusterDim.z = 1;
    na = 2;
  }
  cfg.attrs = at; cfg.numAttrs = na;
  cudaError_t e = cudaLaunchKernelEx(&cfg, kern, prm);
  TORCH_CHECK(e == cudaSuccess, "pfa launch: ", cudaGetErrorString(e));
}

}  // namespace pfa7x87afc1wf2q2pug

void pfa7x87afc1wf2q2pug_run(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
             torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
             torch::Tensor inv_freq, torch::Tensor kimg, torch::Tensor vimg, torch::Tensor qimg,
             torch::Tensor ws, torch::Tensor counters, torch::Tensor out,
             int64_t B, int64_t L, int64_t ps, int64_t window, int64_t rope, int64_t NT, int64_t NQ8, int64_t nqb,
             int64_t ns, double scale_log2, int64_t pdl, int64_t cfg_id, int64_t mode,
             int64_t prep_sel, int64_t nh, int64_t ns2, int64_t po_t0, int64_t po_P,
             int64_t po_x1, int64_t po_y1) {
  using namespace pfa7x87afc1wf2q2pug;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  PrepP pp;
  pp.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  pp.cache_loc = cache_loc.data_ptr<int64_t>();
  pp.seq_lens = seq_lens.data_ptr<int>();
  pp.page_table = page_table.data_ptr<int>();
  pp.kc = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  pp.vc = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  pp.k_scale = k_scale.data_ptr<float>();
  pp.v_scale = v_scale.data_ptr<float>();
  pp.inv_freq = inv_freq.data_ptr<float>();
  pp.kimg = kimg.data_ptr<uint8_t>(); pp.vimg = vimg.data_ptr<uint8_t>(); pp.qimg = qimg.data_ptr<uint8_t>();
  pp.counters = counters.data_ptr<int>();
  const int units = (int)(B * 2 * nqb);
  pp.ncounters = units;
  TORCH_CHECK(ps >= 1 && (ps & (ps - 1)) == 0, "pfa: page_size must be a power of two");
  int ps_shift = 0;
  while ((1 << ps_shift) < ps) ++ps_shift;
  pp.B = (int)B; pp.L = (int)L; pp.pt_stride = (int)page_table.size(1); pp.ps = (int)ps; pp.ps_shift = ps_shift;
  pp.window = (int)window;
  pp.rope = (int)rope; pp.NT = (int)NT; pp.NQ8 = (int)NQ8; pp.ntile_ctas = (int)(B * NT);
  pp.sel = (int)prep_sel;
  pp.nsub2 = (int)((L + PKT - 1) / PKT + 4);           // boundary sub-tile + new keys + zero tail of the last tile
  const int prep_grid = (prep_sel == 2) ? (int)(B * pp.nsub2) : (int)(B * NT * (128 / PKT));   // Q: built by main
  pp.wait_end = 0;
  // c6s4: flags live after the split counters (counters holds units + B * NG + 1 ints when po_P > 0)
  pp.NG = (int)((NT + 15) / 16); pp.tlim = (int)NT; pp.t0 = po_P > 0 ? (int)po_t0 : (int)NT;
  pp.x1 = po_P > 0 ? (int)po_x1 : (int)NT; pp.y1 = po_P > 0 ? (int)po_y1 : (int)NT;
  pp.flags = po_P > 0 ? counters.data_ptr<int>() + units : nullptr;
  pp.ovl = (prep_sel == 5) ? 1 : 0;
  if (mode & 1) {
    if (prep_sel == 5) {      // c6s4 T4-PO: serial head [0, t0) -> sel 2 (PDL, done counter) -> prep_p on the idle SMs (PDL)
      pp.sel = 1; pp.tlim = pp.t0;
      launch_pdl(prep_hd, dim3((int)(B * (pp.t0 + pp.y1 - pp.x1))), dim3(256), HD_SMEM, st, pp, false);   // pf4-attnF hd2: one CTA per head tile
      pp.sel = 2; pp.wait_end = 1; pp.tlim = (int)NT;
      launch_pdl(prep_t<0, 1>, dim3((int)(B * pp.nsub2)), dim3(256), 0, st, pp, true);
      static bool pattr = false;
      if (!pattr) { cudaFuncSetAttribute(prep_p, cudaFuncAttributeMaxDynamicSharedMemorySize, PO_SMEM); pattr = true; }
      launch_pdl(prep_p, dim3((int)po_P), dim3(1024), PO_SMEM, st, pp, true);
    } else if (prep_sel == 4) {      // x87: old keys at 8 CTAs / SM, then boundary + new keys (PDL; waits for the old keys at its end)
      pp.sel = 1;
      launch_pdl(prep_t<1>, dim3((int)(B * NT * (128 / PKT))), dim3(256), 0, st, pp, false);
      pp.sel = 2; pp.wait_end = 1;
      launch_pdl(prep_t<0>, dim3((int)(B * pp.nsub2)), dim3(256), 0, st, pp, true);
    } else {
      launch_pdl(prep_t<0>, dim3(prep_grid), dim3(256), 0, st, pp, pdl != 0);
    }
  }
  if (!(mode & 2)) return;

  MainP mp;
  mp.kimg = pp.kimg; mp.vimg = pp.vimg; mp.qimg = pp.qimg;
  mp.seq_lens = pp.seq_lens;
  mp.qkv = pp.qkv;
  mp.k_scale = pp.k_scale; mp.v_scale = pp.v_scale;
  mp.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  mp.ws = ws.data_ptr<float>();
  mp.counters = pp.counters;
  mp.B = (int)B; mp.L = (int)L; mp.window = (int)window; mp.NT = (int)NT; mp.NQ8 = (int)NQ8; mp.nqb = (int)nqb;
  mp.ns = (int)ns; mp.scale_log2 = (float)scale_log2;
  mp.inv_freq = pp.inv_freq; mp.rope = (int)rope; mp.qkv_early = pdl ? 0 : 1;
  mp.nh = (int)nh; mp.ns2 = (int)ns2; mp.nsmax = (int)(ns > ns2 ? ns : ns2);
  mp.nitems = (int)(nh * ns + ((int64_t)units - nh) * ns2);
  mp.flags = pp.flags; mp.ovl = (mode & 1) ? pp.ovl : 0; mp.t0 = pp.t0; mp.NG = pp.NG; mp.ndone = (int)(B * pp.nsub2);
  mp.x1 = pp.x1; mp.y1 = pp.y1;
  if (mp.ovl == 1) mp.qkv_early = -1;   // c6s4: consumers skip their PDL waits (main_k's primary is prep_p)
  static int nsm = 0;
  if (!nsm) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev); }
  const int c = (int)cfg_id;
  PFA_DISPATCH
  TORCH_CHECK(false, "pfa: unknown main config ", c);
}
"""

_pf_attn__CPP_SRC = r"""
#include <torch/extension.h>
void pfa7x87afc1wf2q2pug_run(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
             torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
             torch::Tensor inv_freq, torch::Tensor kimg, torch::Tensor vimg, torch::Tensor qimg,
             torch::Tensor ws, torch::Tensor counters, torch::Tensor out,
             int64_t B, int64_t L, int64_t ps, int64_t window, int64_t rope, int64_t NT, int64_t NQ8, int64_t nqb,
             int64_t ns, double scale_log2, int64_t pdl, int64_t cfg_id, int64_t mode,
             int64_t prep_sel, int64_t nh, int64_t ns2, int64_t po_t0, int64_t po_P,
             int64_t po_x1, int64_t po_y1);
"""


def _dispatch():
    out = []
    for i, (nw, st, mg, cl, pp, tps, pers) in enumerate(CONFIGS):
        grid = "min(mp.nitems, nsm)" if pers else "mp.nitems"
        if i == 0:   # c6s4: T4-PO overlap instantiation of config 0 (mp.ovl != 0 only inside the shape gate)
            out.append(f"""  if (c == 0 && mp.ovl) {{
    auto kern = main_k<{nw}, {st}, {mg}, {cl}, {pp}, {tps}, {pers}, 1>;
    const int smem = Smem<{nw}, {st}, {mg}, {tps}, {pers}>::BYTES;
    static bool attr = false;
    if (!attr) {{ cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true; }}
    launch_pdl(kern, dim3({grid}), dim3({(nw + 1) * 128}), smem, st, mp, true, {cl});
    return;
  }}""")
        out.append(f"""  if (c == {i}) {{
    auto kern = main_k<{nw}, {st}, {mg}, {cl}, {pp}, {tps}, {pers}>;
    const int smem = Smem<{nw}, {st}, {mg}, {tps}, {pers}>::BYTES;
    static bool attr = false;
    if (!attr) {{ cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true; }}
    launch_pdl(kern, dim3({grid}), dim3({(nw + 1) * 128}), smem, st, mp, true, {cl});
    return;
  }}""")
    return "\n".join(out)


def cuda_source():
    src = _pf_attn__CUDA_SRC.replace("__WGMMA__", _gen_wgmma()).replace("PFA_DISPATCH", _dispatch())
    defs = f"#define PFA_LA_UNROLL {8}\n"
    return defs + src


_pf_attn___EXT = None


def _pf_attn__ext():
    global _pf_attn___EXT
    if _pf_attn___EXT is None:
        src = cuda_source()
        h = hashlib.sha256((src + _pf_attn__CPP_SRC).encode()).hexdigest()[:12]
        _pf_attn___EXT = load_inline(
            name="okc_pfa7x87afc1wf2q2pug_" + h, cpp_sources=_pf_attn__CPP_SRC, cuda_sources=src, functions=["pfa7x87afc1wf2q2pug_run"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
            extra_cflags=["-O3", "-std=c++20"], verbose=False)
    return _pf_attn___EXT


_INV_FREQ = {}


def _inv_freq(theta, device):
    key = (float(theta), str(device))
    if key not in _INV_FREQ:   # a model constant (same expression as reference._rope), not input-derived
        _INV_FREQ[key] = (1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()
    return _INV_FREQ[key]


def _list_schedule(durations, nsm=132):
    """greedy list scheduling in launch order (the hardware hands the next CTA to the first free SM): makespan."""
    import heapq
    free = [0.0] * min(nsm, len(durations))
    heapq.heapify(free)
    end = 0.0
    for d in durations:
        t = heapq.heappop(free) + d
        end = max(end, t)
        heapq.heappush(free, t)
    return end


# The split count is a function of the problem shape only (batch, q_len, window, page-table capacity); it never reads
# input values, and the per-shape cache holds no data-derived state.
@functools.lru_cache(maxsize=None)
def choose_splits_sim(unit_tiles, B2, ns_max=8):
    """Split count from a simulated schedule. unit_tiles: K/V tiles per query block (shape-derived, heavy first);
    every query block appears B2 = B * 2 times (batch entries x KV heads), in this launch order. Costs in tiles: ~2 per CTA
    (launch, Q build, pipeline fill, epilogue), ~15 for a split merge (r6: partial store + fence + atomic + the last
    CTA's merge; f64k ns 1 beat ns 2 by 89 us on d6a, f32k ns 2 lost 108 us)."""
    best, best_ns = None, 1
    for ns in range(1, ns_max + 1):
        # r6: a merge costs ~5 tiles while the split partials (192 rows x 68 floats per CTA) stay L2-resident and ~15
        # once they spill to HBM (f64k: ns 1 beat ns 2 by 89 us on d6a; f32k ns 2 lost 108 us)
        merge = 5.0 if len(unit_tiles) * B2 * ns * 192 * 68 * 4 <= 24 * 2**20 else 15.0
        durs = []
        for t in unit_tiles:
            per = -(-t // ns)
            for _ in range(B2):
                durs.extend([per + 2.0 + (merge if ns > 1 else 0.0)] * ns)
        cost = _list_schedule(durs)
        if best is None or cost < best - 1e-9:
            best, best_ns = cost, ns
    return best_ns


@functools.lru_cache(maxsize=None)
def choose_tail_sim(unit_tiles, B2, ns, ns_max=8):
    """x63 (shape-only): split the lightest units (launched last) ns2 > ns ways so the schedule's tail is fine-grained.
    Units come B2 per query block, heavy first; returns (nh, ns2) = (number of head units, tail split count); (units,
    ns) when no candidate beats the uniform plan by >= 1% in the list-scheduling model (merge 5 / 15 tiles, 2 per CTA)."""
    units = len(unit_tiles) * B2
    def cost(nh, ns2):
        part = 192 * 68 * 4 * ((nh * ns if ns > 1 else 0) + (units - nh) * ns2)   # split partials (L2-resident or not)
        merge = 5.0 if part <= 24 * 2**20 else 15.0
        durs = []
        for qi, t in enumerate(unit_tiles):
            for _ in range(B2):
                n = ns if len(durs) < nh * ns else ns2
                per = -(-t // n)
                durs.extend([per + 2.0 + (merge if n > 1 else 0.0)] * n)
        return _list_schedule(durs)
    base = cost(units, ns)
    best, arg = base, (units, ns)
    for ns2 in range(ns + 1, ns_max + 1):
        for m in range(1, len(unit_tiles) + 1):          # tail = the last m query blocks (m * B2 units)
            c = cost(units - m * B2, ns2)
            if c < best - 1e-9:
                best, arg = c, (units - m * B2, ns2)
    return arg if best <= 0.99 * base else (units, ns)


def pick_config(cfg, pt_cols=None):
    """Config 0 (3 consumer WGs, 24 queries per CTA, UNR 4) for full layers; config 1 (2 WGs, 16 queries per CTA) for
    small sliding blocks (t1s: B*L <= 1024: 26.3 vs 29.3 us in r5; 3 WGs + 2 splits measured worse in r6); config 2 (3 WGs,
    UNR 2, persistent) for other sliding blocks and for full layers whose CTAs are short (< 48 tiles after splitting:
    UNR 4 pads up to 3 dummy steps per CTA; n:1,100,5000,full ran 36.4 -> 44.5 us on d6a). Shape-only."""
    if len(CONFIGS) > 1 and cfg["window"] and cfg["batch"] * cfg["q_len"] <= 1024:
        return 1
    if len(CONFIGS) > 3 and cfg["window"] and cfg["batch"] * 2 * -(-cfg["q_len"] // 24) >= 4 * 132:
        # persistent, producer-prefetched q rows: only with >= 4 items per SM (s16: 10); with ~2 per SM (t4s) the static
        # item schedule cannot absorb SMs that start late behind prep (t4s +7 us in one run)
        return 3
    if len(CONFIGS) > 2 and cfg["window"]:
        return 2
    if len(CONFIGS) > 2 and pt_cols is not None:
        ns = plan(cfg, pt_cols, 0)[4]
        tiles = -(-(pt_cols * cfg["page_size"]) // BN)            # heaviest unit (page-table capacity, shape-only)
        if -(-tiles // ns) < 48:
            return 2
    return 0


def plan(cfg, pt_cols, ci):
    nw, _, mg, cl, _, tps, pers = CONFIGS[ci]
    B, L = cfg["batch"], cfg["q_len"]
    W, ps = cfg["window"], cfg["page_size"]
    cap = pt_cols * ps
    smax = min(cap, W - 1 + L) if W else cap
    NT = -(-smax // BN)
    qb = 8 * nw * mg
    nqb = -(-L // qb)
    nqb = -(-nqb // cl) * cl
    NQ8 = nqb * nw * mg
    units = B * 2 * nqb
    # per-query-block tile counts (heavy first, the launch order): shapes only - the cached context is estimated as the
    # page-table capacity minus the block (exact for fixed-length batches)
    ctx = max(0, cap - L)
    tl = []
    for qbi in range(nqb // cl - 1, -1, -1):
        qf, ql = qbi * cl * qb, min(qbi * cl * qb + cl * qb, L) - 1
        lo = max(0, ctx + qf - W + 1) if W else 0
        kstart = max(0, ctx - W + 1) if W else 0
        hi = ctx + ql
        tl.append(max(1, (hi - kstart) // (BN * tps) - (lo - kstart) // (BN * tps) + 1))
    ns = choose_splits_sim(tuple(tl), B * 2 * cl)
    nh, ns2 = units, ns
    if pers == 0 and not W and cl == 1:
        nh, ns2 = choose_tail_sim(tuple(tl), B * 2, ns)
    return NT, nqb, NQ8, units, ns, nh, ns2




# c6s4 T4-PO plan constants (model constants, not input-derived): prep_p's in-situ gather rate per SM (bytes/us of
# cache read + image write; tw1 in-situ R8 / P), the planning margin (fix a: 0.8 x the in-situ rate), and main_k cfg 0's
# first-wave time per 128-key tile (scout C0 at t4f: 335.4 us loop / 631 tiles).
PO_RSM = 30000.0
PO_MARGIN = 0.9   # p2ca: measured in-situ prep_p rate 31-35 GB/s per SM (S10 tl0: t4f 964 tiles / 8 SMs / 252 us; t1f 202 / 4 / 120) vs PO_RSM 30000 B/us
PO_CTILE = 0.53
PO_RSM_P = {4: 35000.0, 8: 45000.0}   # pf4-attnF: measured planning rate (bytes/us per SM, read + write) by idle-SM count P; else PO_RSM
_PO_NSM = {}


def _po_plan(cfg, pt_cols, NT, nqb, units, ns, nh, ns2, dev):
    """c6s4 T4-PO (shape-only): (t0, P, x1, y1) for the overlapped old-key prep, or zeros. P = SMs main_k's last wave
    leaves idle (cfg 0: 1 CTA per SM). Without splits the serial head keeps tiles [0, t0); with 2 splits it keeps the
    first tiles of both halves, [0, t0) and [x1, y1) (x1 = the earliest split-1 start, y1 = the latest + t0, rounded up
    to 16). The head length is set so that prep_p on P SMs at PO_MARGIN x its in-situ rate (serving ns streams) finishes
    every 16-tile group before main_k (all requests in lockstep) reaches it."""
    if ns not in (1, 2) or (ns2 != ns and nh != units):
        return 0, 0, 0, 0
    key = str(dev)
    if key not in _PO_NSM:
        _PO_NSM[key] = torch.cuda.get_device_properties(dev).multi_processor_count
    nsm = _PO_NSM[key]
    nitems = units * ns
    P = -(-nitems // nsm) * nsm - nitems
    if not (4 <= P <= 8):
        return 0, 0, 0, 0
    B, L = cfg["batch"], cfg["q_len"]
    ctx = max(0, pt_cols * cfg["page_size"] - L)
    nold = ctx // BN                                                  # old-key tiles (shape-only, as plan())
    qb = 8 * CONFIGS[0][0] * CONFIGS[0][2]
    pers = [-(-((ctx + min(qbi * qb + qb, L) - 1) // BN + 1) // ns) for qbi in range(nqb)]   # tiles per split, per block
    rho = PO_MARGIN * P * PO_RSM_P.get(P, PO_RSM) / (B * BN * 512.0)  # tile levels per us (B requests, read + write)
    span = nold if ns == 1 else max(pers)
    t0 = max(16, -(-int(max(0.0, span * (1.0 - rho * PO_CTILE / ns))) // 16) * 16)
    NG16 = -(-NT // 16) * 16
    if ns == 1:
        x1 = y1 = NG16
        if t0 + 16 > nold:
            return 0, 0, 0, 0
    else:
        x1, y1 = min(pers), -(-(max(pers) + t0) // 16) * 16
        if t0 + 16 > x1 or y1 + 16 > nold:
            return 0, 0, 0, 0
    return t0, P, x1, y1


def pf_attention(qkv, data, cfg, st=None, pdl=False, mode=3):
    B, L = cfg["batch"], cfg["q_len"]
    T = B * L
    dev = qkv.device
    pt = data["page_table"]
    ci = pick_config(cfg, data["page_table"].shape[1])
    nw, _, mg, cl, _, _, _ = CONFIGS[ci]
    NT, nqb, NQ8, units, ns, nh, ns2 = plan(cfg, pt.shape[1], ci)
    nsmax = max(ns, ns2)
    # split-partial slots (x63): head units ns each when ns > 1, tail units ns2 each (CL 2: units x nsmax)
    slots = units * nsmax if cl == 2 else ((nh * ns if ns > 1 else 0) + ((units - nh) * ns2 if ns2 > 1 else 0))
    rope = 1 if cfg["rope_theta"] else 0
    if isinstance(st, dict) and st.get("inv_freq") is not None:   # the layer state's model constant (pf_layer.prepare)
        inv_freq = st["inv_freq"]
    else:
        inv_freq = _inv_freq(cfg["rope_theta"] if rope else 10000.0, dev)
    kimg = torch.empty((B * 2 * NT * 8192,), dtype=torch.uint8, device=dev)
    vimg = torch.empty((B * 2 * NT * 8192,), dtype=torch.uint8, device=dev)
    qimg = torch.empty((4,), dtype=torch.uint8, device=dev)   # unused (Q is built by the main kernel)
    ws = torch.empty((slots * nw * mg * 64 * 68 if nsmax > 1 else 4,), dtype=torch.float32, device=dev)
    po_t0, po_P, po_x1, po_y1 = 0, 0, 0, 0
    if not pdl and ci == 0 and not cfg["window"] and B * NT * 4 >= PREP_SPLIT_MIN:
        po_t0, po_P, po_x1, po_y1 = _po_plan(cfg, pt.shape[1], NT, nqb, units, ns, nh, ns2, dev)
    counters = torch.empty((units + (B * ((NT + 15) // 16) + 2 if po_P else 0),), dtype=torch.int32, device=dev)   # pf4-attnF hs: + the head flag
    out = torch.empty((T, 1024), dtype=torch.bfloat16, device=dev)
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
    # x87: prep split (old keys in a high-occupancy kernel) for long cached contexts; shape-only
    psel = 4 if (not pdl and B * NT * 4 >= PREP_SPLIT_MIN) else 3
    if po_P:
        psel = 5                        # c6s4 T4-PO overlap (shape-only gate in _po_plan)
    _pf_attn__ext().pfa7x87afc1wf2q2pug_run(qkv, data["cache_loc"], data["seq_lens"], pt, data["k_cache"], data["v_cache"],
                  data["k_scale"], data["v_scale"], inv_freq, kimg, vimg, qimg, ws, counters, out,
                  B, L, cfg["page_size"], cfg["window"], rope, NT, NQ8, nqb, ns, scale_log2, 1 if pdl else 0, ci, mode,
                  psel, nh, ns2, po_t0, po_P, po_x1, po_y1)
    return out

pf_attn = types.SimpleNamespace(_cfg=_cfg, _gen_wgmma=_gen_wgmma, _dispatch=_dispatch, cuda_source=cuda_source, ext=_pf_attn__ext, _inv_freq=_inv_freq, _list_schedule=_list_schedule, choose_splits_sim=choose_splits_sim, choose_tail_sim=choose_tail_sim, pick_config=pick_config, plan=plan, pf_attention=pf_attention)


# ====================================================================================================
# [pf-integ append] pfa_adapt: attention dispatch: pf_attn (fused FP8 attention) for power-of-two page sizes, else the FA3 stage
# ====================================================================================================

_pfi_pfa5_prev_prepare = prepare  # noqa: F821


def prepare(weights):
    st = _pfi_pfa5_prev_prepare(weights)
    pf_attn.ext()  # noqa: F821
    return st


def pfi_use_pfa(cfg):
    ps = int(cfg["page_size"])
    return ps >= 1 and (ps & (ps - 1)) == 0


def pfi_attention5(qkv, data, cfg, st):
    if pfi_use_pfa(cfg):
        return pf_attn.pf_attention(qkv, data, cfg, st)  # noqa: F821
    return stage_attention(qkv, data, cfg, st)  # noqa: F821

pfa_adapt = types.SimpleNamespace(prepare=prepare, pfi_use_pfa=pfi_use_pfa, pfi_attention5=pfi_attention5)


# ====================================================================================================
# [pf-integ append] par_adapt: prepare() builds every CUDA extension in parallel threads (joined) before the serial prepare chain
# ====================================================================================================

PFI_BUILDERS = 'pf_glue.glue_ext,pf_moe._ext,pf_moe._ext11,pf_gemm.ext,pf_front.front_ext,pf_attn.ext,pf_bnd6.ext'
PFI_PAR_BUILD = 1

_pfi_par_prev_prepare = prepare  # noqa: F821


# _pfi_resolve maps the builder names in PFI_BUILDERS to this file's own extension-builder functions (module
# globals of this file only); prepare() runs them in threads so the nvcc builds overlap.
def _pfi_resolve(spec):
    g = globals()
    out = []
    for name in filter(None, (s.strip() for s in spec.split(","))):
        ns, _, attr = name.partition(".")
        obj = g.get(ns)
        f = getattr(obj, attr, None) if obj is not None else None
        if callable(f):
            out.append((name, f))
    return out


def prepare(weights):
    if PFI_PAR_BUILD:
        import threading
        builders = _pfi_resolve(PFI_BUILDERS)

        def run(f):
            try:
                f()
            except Exception:  # noqa: BLE001   (the serial prepare below builds it again and raises)
                pass

        ths = [threading.Thread(target=run, args=(f,), daemon=True) for _, f in builders]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
    return _pfi_par_prev_prepare(weights)



# ====================================================================================================
# [pf-integ append] unp_adapt: the unpooler GEMM f = y @ unpooler^T on DeepGEMM for T in [6144, 16384] (JIT-warmed and checked in prepare())
# ====================================================================================================

PFI_UNP_DG_MIN_T = 6144
PFI_UNP_DG_MAX_T = 16384
PFI_UNP_DG_NSM = 128
PFI_UNP_DG_CHECK_T = (6144, 7000, 8192, 10000, 12288, 16384)
_pfi_unp_swept = [False]   # DeepGEMM keeps compiled configurations for the process: sweep once per process

_pfi_unpdg_prev_prepare = prepare  # noqa: F821


def _pfi_unpdg_mod():
    try:
        import deep_gemm
        if all(hasattr(deep_gemm, n) for n in ("bf16_gemm_nt", "set_num_sms", "get_num_sms")):
            return deep_gemm
    except Exception:  # noqa: BLE001
        pass
    return None


def _pfi_unpdg_gemm(dg, y, w, out=None):
    f = out if out is not None else torch.empty((y.shape[0], w.shape[0]), dtype=torch.bfloat16, device=y.device)  # noqa: F821
    old = dg.get_num_sms()
    dg.set_num_sms(min(PFI_UNP_DG_NSM, old))
    try:
        dg.bf16_gemm_nt(y, w, f)
    finally:
        dg.set_num_sms(old)
    return f


def _pfi_unpdg_state(st):
    dg = _pfi_unpdg_mod()
    ok = dg is not None
    if ok and not _pfi_unp_swept[0]:
        y = f = None
        try:
            w = st["unpooler"]
            y = (torch.randn((PFI_UNP_DG_MAX_T, w.shape[1]), device=w.device) * 0.5).to(torch.bfloat16)  # noqa: F821
            f = torch.empty((PFI_UNP_DG_MAX_T, w.shape[0]), dtype=torch.bfloat16, device=w.device)  # noqa: F821
            for T in range(PFI_UNP_DG_MAX_T, PFI_UNP_DG_MIN_T - 1, -1):
                _pfi_unpdg_gemm(dg, y[:T], w, f[:T])
            torch.cuda.synchronize()  # noqa: F821  (prepare only)
            for T in PFI_UNP_DG_CHECK_T:
                _pfi_unpdg_gemm(dg, y[:T], w, f[:T])
                ref = torch.nn.functional.linear(y[:T], w)  # noqa: F821
                torch.cuda.synchronize()  # noqa: F821
                rel = float((f[:T].float() - ref.float()).norm() / ref.float().norm())
                if not rel < 1e-2:
                    raise RuntimeError(f"T={T} rel {rel:.2e}")
                del ref
            _pfi_unp_swept[0] = True
        except Exception:  # noqa: BLE001
            ok = False
        del y, f
        torch.cuda.empty_cache()  # noqa: F821
    return ok


def prepare(weights):
    st = _pfi_unpdg_prev_prepare(weights)
    st["unp_dg"] = _pfi_unpdg_state(st)
    return st


def pfi_unpooler_dg(y, st):
    if st.get("unp_dg") and PFI_UNP_DG_MIN_T <= y.shape[0] <= PFI_UNP_DG_MAX_T:
        return _pfi_unpdg_gemm(_pfi_unpdg_mod(), y, st["unpooler"])
    return pfg_adapt.pfi_unpooler(y, st)  # noqa: F821  (the stack's previous unpooler stage)

unp_adapt = types.SimpleNamespace(_pfi_unpdg_mod=_pfi_unpdg_mod, _pfi_unpdg_gemm=_pfi_unpdg_gemm, _pfi_unpdg_state=_pfi_unpdg_state, prepare=prepare, pfi_unpooler_dg=pfi_unpooler_dg)


# ====================================================================================================
# [pf-integ append] pf_bnd6: pf_bnd6w.py  pf_bnd6w (lane pf6-glue, r6; = pf_bnd6 + host layout checks): residual boundaries of the Muse Spark prefill layer as persistent TMA-streaming kernels.
# ====================================================================================================


_pf_bnd6__CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace pb6w {

constexpr int HID = 8192;
constexpr int NT = 512;                 // threads per CTA (16 warps), 1 CTA per SM
constexpr int NW = NT / 32;
constexpr int CPT = HID / (NT * 4);     // 4-column chunks per thread (= 4): columns (k * NT + tid) * 4 + 0..3

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ uint32_t mbar_try(uint32_t bar, uint32_t ph) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(ph) : "memory");
  return ok;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t ph) {
  if (mbar_try(bar, ph)) return;
  while (!mbar_try(bar, ph)) {
  }
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(dst), "r"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" :::); }

__device__ __forceinline__ void bf4(const uint2 v, float* f) {
  f[0] = __uint_as_float(v.x << 16); f[1] = __uint_as_float(v.x & 0xFFFF0000u);
  f[2] = __uint_as_float(v.y << 16); f[3] = __uint_as_float(v.y & 0xFFFF0000u);
}
__device__ __forceinline__ uint32_t pk2(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *(uint32_t*)&h;
}
__device__ __forceinline__ float4 ldg4(const float* p) { return __ldg((const float4*)p); }

template <int NWARP>
__device__ __forceinline__ float4 bsum4(float4 v, float4* red) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v.x += __shfl_xor_sync(0xffffffffu, v.x, o);
    v.y += __shfl_xor_sync(0xffffffffu, v.y, o);
    v.z += __shfl_xor_sync(0xffffffffu, v.z, o);
    v.w += __shfl_xor_sync(0xffffffffu, v.w, o);
  }
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int i = 0; i < NWARP; ++i) {
    const float4 r = red[i];
    t.x += r.x; t.y += r.y; t.z += r.z; t.w += r.w;
  }
  return t;
}

struct BP6 {
  const float* s; const __nv_bfloat16* a; const float* ra_in; const __nv_bfloat16* f;
  const float* c0; const float* c1; const float* c2; const float* c3; const float* c4;   // per-kernel coefficients
  __nv_bfloat16* hout; float* s_out; float* ra_out;
  int T, G;
};

// ------------------------------------------------------------------ boundary2: slot = s (32 KB) | a (16 KB) | f (16 KB)
// c0 = cs = al2*al1, c1 = ca = al2*be1, c2 = pf (1 + post_ffn_norm), c3 = be2, c4 = w2 (1 + next_pre_attn_norm).
// s2 written in place over s, hidden over a; both stored by TMA.
template <int R, bool MATH>
__global__ void __launch_bounds__(NT, 1) b2t_k(const BP6 p) {
  constexpr uint32_t SB = HID * 4, AB = HID * 2, FB = HID * 2, SLOT = SB + AB + FB;
  extern __shared__ __align__(1024) uint8_t sm[];
  __shared__ float4 red[NW];
  __shared__ __align__(8) uint64_t bars[R];
  const int tid = threadIdx.x;
  const int c = blockIdx.x, G = p.G;
  const int nrows = c < p.T ? (p.T - 1 - c) / G + 1 : 0;
  const uint32_t sbase = su32(sm);
  if (tid == 0) {
    for (int r = 0; r < R; ++r) mbar_init(su32(&bars[r]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid == 0) {   // prologue: s and a (independent of the unpooler) before the PDL wait, then f
    const int pre = min(R, nrows);
    for (int i = 0; i < pre; ++i) {
      const int row = c + i * G;
      const uint32_t bar = su32(&bars[i]);
      mbar_expect_tx(bar, SLOT);
      bulk_g2s(sbase + i * SLOT, p.s + (size_t)row * HID, SB, bar);
      bulk_g2s(sbase + i * SLOT + SB, p.a + (size_t)row * HID, AB, bar);
    }
    pdl_wait();
    for (int i = 0; i < pre; ++i) {
      const int row = c + i * G;
      bulk_g2s(sbase + i * SLOT + SB + AB, p.f + (size_t)row * HID, FB, su32(&bars[i]));
    }
  }
  // cs, ca, pf, be2 stay in registers for the whole kernel; w2 (pass 2 only) is re-read through L1 every row
  float cs[CPT][4], ca[CPT][4], pf[CPT][4], be2[CPT][4];
#pragma unroll
  for (int k = 0; k < CPT; ++k) {
    const int e = (k * NT + tid) * 4;
    const float4 x0 = ldg4(p.c0 + e), x1 = ldg4(p.c1 + e), x2 = ldg4(p.c2 + e), x3 = ldg4(p.c3 + e);
    cs[k][0] = x0.x; cs[k][1] = x0.y; cs[k][2] = x0.z; cs[k][3] = x0.w;
    ca[k][0] = x1.x; ca[k][1] = x1.y; ca[k][2] = x1.z; ca[k][3] = x1.w;
    pf[k][0] = x2.x; pf[k][1] = x2.y; pf[k][2] = x2.z; pf[k][3] = x2.w;
    be2[k][0] = x3.x; be2[k][1] = x3.y; be2[k][2] = x3.z; be2[k][3] = x3.w;
  }
#pragma unroll 1
  for (int i = 0; i < nrows; ++i) {
    const int slot = i % R, row = c + i * G;
    float* ss = (float*)(sm + slot * SLOT);
    __nv_bfloat16* as = (__nv_bfloat16*)(sm + slot * SLOT + SB);
    const __nv_bfloat16* fs = (const __nv_bfloat16*)(sm + slot * SLOT + SB + AB);
    const float ra = p.ra_in[row];
    mbar_wait(su32(&bars[slot]), (uint32_t)((i / R) & 1));
    float rf = 1.f, rs = 1.f;
    if (MATH) {
      float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k = 0; k < CPT; ++k) {
        const int e = (k * NT + tid) * 4;
        const float4 sv = *(const float4*)(ss + e);
        float av[4], fv[4];
        bf4(*(const uint2*)(as + e), av);
        bf4(*(const uint2*)(fs + e), fv);
        const float s4[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float y = fmaf(ca[k][j], ra * av[j], cs[k][j] * s4[j]);
          const float f2 = fv[j] * pf[k][j];
          const float z = be2[k][j] * f2;
          acc.x = fmaf(f2, f2, acc.x);
          acc.y = fmaf(y, y, acc.y);
          acc.z = fmaf(y, z, acc.z);
          acc.w = fmaf(z, z, acc.w);
        }
      }
      const float4 tot = bsum4<NW>(acc, red);
      rf = rsqrtf(tot.x * (1.f / HID) + 1e-8f);
      rs = rsqrtf((tot.y + 2.f * rf * tot.z + rf * rf * tot.w) * (1.f / HID) + 1e-5f);
    }
    if (tid == 0) {   // refill the slot of the previous row (its stores were issued one row ago)
      const int pi = i - 1, ni = pi + R;
      if (pi >= 0 && ni < nrows) {
        const int ps = pi % R, nrow = c + ni * G;
        bulk_wait_read0();
        const uint32_t bar = su32(&bars[ps]);
        mbar_expect_tx(bar, SLOT);
        bulk_g2s(sbase + ps * SLOT, p.s + (size_t)nrow * HID, SB, bar);
        bulk_g2s(sbase + ps * SLOT + SB, p.a + (size_t)nrow * HID, AB, bar);
        bulk_g2s(sbase + ps * SLOT + SB + AB, p.f + (size_t)nrow * HID, FB, bar);
      }
    }
#pragma unroll
    for (int k = 0; k < CPT; ++k) {
      const int e = (k * NT + tid) * 4;
      const float4 sv = *(const float4*)(ss + e);
      float av[4], fv[4];
      bf4(*(const uint2*)(as + e), av);
      bf4(*(const uint2*)(fs + e), fv);
      const float s4[4] = {sv.x, sv.y, sv.z, sv.w};
      const float4 w4 = ldg4(p.c4 + e);
      const float w2[4] = {w4.x, w4.y, w4.z, w4.w};
      float o[4], h[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (MATH) {
          const float y = fmaf(ca[k][j], ra * av[j], cs[k][j] * s4[j]);
          const float z = be2[k][j] * (fv[j] * pf[k][j]);
          o[j] = fmaf(rf, z, y);
          h[j] = (o[j] * rs) * w2[j];
        } else {
          o[j] = s4[j];
          h[j] = fv[j];
        }
      }
      *(float4*)(ss + e) = make_float4(o[0], o[1], o[2], o[3]);
      *(uint2*)(as + e) = make_uint2(pk2(h[0], h[1]), pk2(h[2], h[3]));
    }
    fence_async_smem();
    __syncthreads();
    if (tid == 0) {
      bulk_s2g(p.s_out + (size_t)row * HID, sbase + slot * SLOT, SB);
      bulk_s2g(p.hout + (size_t)row * HID, sbase + slot * SLOT + SB, AB);
      bulk_commit();
    }
  }
  if (tid == 0) bulk_wait0();
}

template __global__ void b2t_k<3, true>(const BP6);
template __global__ void b2t_k<2, true>(const BP6);

}  // namespace pb6w

static bool g_attr_pb6w = false;   // host code below (the offline ptxas check cuts here)

namespace pb6w {
template <typename K>
static void launch(K k, int grid, size_t smem, cudaStream_t st, bool pdl, const BP6& p) {
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(NT);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, p));
}

static int grid_for(int T, int nsm) {
  if (T <= 0) return 0;
  const int per = (T + nsm - 1) / nsm;          // rows per CTA
  return (T + per - 1) / per;                   // fewest CTAs giving that many rows each (balanced tail)
}

}  // namespace pb6w

static int g_nsm6w = 0;
static int nsm() {
  if (!g_nsm6w) {
    int d;
    cudaGetDevice(&d);
    cudaDeviceGetAttribute(&g_nsm6w, cudaDevAttrMultiProcessorCount, d);
  }
  return g_nsm6w;
}

// hidden (out bf16), s2 (out f32); cs = al2*al1, ca = al2*be1 (precombined), pf, be2, w2; cfg: 0 = ring depth 3,
// else ring depth 2
void b2t(torch::Tensor s, torch::Tensor a, torch::Tensor ra, torch::Tensor f, torch::Tensor cs, torch::Tensor ca,
         torch::Tensor pf, torch::Tensor be2, torch::Tensor w2, torch::Tensor hidden, torch::Tensor s2, int64_t cfg,
         int64_t pdl) {
  TORCH_CHECK(s.dim() == 2 && s.size(1) == pb6w::HID && s.is_contiguous() && a.is_contiguous() && f.is_contiguous() &&
              hidden.is_contiguous() && s2.is_contiguous() && f.size(0) == s.size(0) && a.size(0) == s.size(0) &&
              f.dtype() == torch::kBFloat16, "b2t: layout");
  TORCH_CHECK(((uintptr_t)s.data_ptr() | (uintptr_t)a.data_ptr() | (uintptr_t)f.data_ptr() |
               (uintptr_t)hidden.data_ptr() | (uintptr_t)s2.data_ptr()) % 16 == 0, "b2t: align");
  pb6w::BP6 p = {};
  p.s = s.data_ptr<float>(); p.a = (const __nv_bfloat16*)a.data_ptr(); p.ra_in = ra.data_ptr<float>();
  p.f = (const __nv_bfloat16*)f.data_ptr();
  p.c0 = cs.data_ptr<float>(); p.c1 = ca.data_ptr<float>(); p.c2 = pf.data_ptr<float>(); p.c3 = be2.data_ptr<float>();
  p.c4 = w2.data_ptr<float>();
  p.hout = (__nv_bfloat16*)hidden.data_ptr(); p.s_out = s2.data_ptr<float>();
  p.T = (int)s.size(0);
  p.G = pb6w::grid_for(p.T, nsm());
  if (!p.G) return;
  auto st = at::cuda::getCurrentCUDAStream();
  constexpr size_t SLOT = pb6w::HID * 8;
  if (cfg == 0) pb6w::launch(pb6w::b2t_k<3, true>, p.G, 3 * SLOT, st, pdl != 0, p);
  else pb6w::launch(pb6w::b2t_k<2, true>, p.G, 2 * SLOT, st, pdl != 0, p);
}
"""

_pf_bnd6__CPP_SRC = (
    "void b2t(torch::Tensor s, torch::Tensor a, torch::Tensor ra, torch::Tensor f, torch::Tensor cs, torch::Tensor ca, "
    "torch::Tensor pf, torch::Tensor be2, torch::Tensor w2, torch::Tensor hidden, torch::Tensor s2, int64_t cfg, "
    "int64_t pdl);\n")

_pf_bnd6___EXT = None


def _pf_bnd6__ext():
    global _pf_bnd6___EXT
    if _pf_bnd6___EXT is None:
        h = hashlib.sha256((_pf_bnd6__CUDA_SRC + _pf_bnd6__CPP_SRC).encode()).hexdigest()[:16]
        _pf_bnd6___EXT = load_inline(
            name="okc_pf_bnd6w_" + h, cpp_sources=_pf_bnd6__CPP_SRC, cuda_sources=_pf_bnd6__CUDA_SRC, functions=["b2t"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
            extra_cflags=["-O3", "-std=c++20"], verbose=False)
    return _pf_bnd6___EXT


def coeffs2(al1, be1, al2, be2):
    """prepare-time precombination for boundary2: cs = al2*al1, ca = al2*be1 (FP32)."""
    return (al2 * al1).contiguous(), (al2 * be1).contiguous()


pf_bnd6 = types.SimpleNamespace(ext=_pf_bnd6__ext, coeffs2=coeffs2)


# ====================================================================================================
# [pf-integ append] bnd6_adapt: pf_bnd6's TMA-streaming boundary 2 (b2t) for T >= 1025
# ====================================================================================================

G6_B2_MIN_T = 1025     # b2t from this many tokens
G6_B2_R2_T = 8192      # ring depth 2 (cfg 2) from this many tokens, ring depth 3 (cfg 0) below

_pfi_g6_prepare = prepare  # noqa: F821  (the base's prepare, captured before the override below)


def prepare(weights):
    st = _pfi_g6_prepare(weights)
    st["b6_cs"], st["b6_ca"] = pf_bnd6.coeffs2(st["al1"], st["be1"], st["al2"], st["be2"])  # noqa: F821
    pf_bnd6.ext()  # noqa: F821
    return st


def g6_boundary2(stream, b1, f, st):
    a, ra, s1 = b1
    T = stream.shape[0]
    if T < G6_B2_MIN_T or s1.numel():
        return stage_boundary2(stream, b1, f, st)  # noqa: F821
    hidden = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=stream.device)  # noqa: F821
    s2 = torch.empty((T, HIDDEN), dtype=torch.float32, device=stream.device)  # noqa: F821
    pf_bnd6.ext().b2t(stream, a, ra, f, st["b6_cs"], st["b6_ca"], st["w_post_ffn"], st["be2"], st["w_next"],  # noqa: F821
                      hidden, s2, 2 if T >= G6_B2_R2_T else 0, PDL)  # noqa: F821
    return hidden, s2

bnd6_adapt = types.SimpleNamespace(prepare=prepare, g6_boundary2=g6_boundary2)


# ====================================================================================================
# [pf-integ append] ffnp_adapt: two-chunk pipelined ffn_out (unpooler GEMM -> boundary 2) for T in [8192, 16384], checked in prepare()
# ====================================================================================================

PFI_PIPE_MIN_T = 8192
PFI_PIPE_MAX_T = 16384
PFI_PIPE_N0 = 128
PFI_PIPE_N1 = 104        # chunk-2 SMs for T >= PFI_PIPE_N1_BIG_T (measured: 16384 -> 104 best)
PFI_PIPE_N1_SMALL = 108  # chunk-2 SMs below it (measured: 12288 -> 108 best, 8192 104 / 108 within 1 us)
PFI_PIPE_N1_BIG_T = 14336
PFI_PIPE_SIDE_CFG = 6
PFI_PIPE_SIDE = "v5"   # side chunk: "v5" = pf_glue b2v5 cfg PFI_PIPE_SIDE_CFG (measured best); "b2t" = the stack's b2t
PFI_PIPE_CHECK_T = (8192, 11000, 16384)
_pfi_pipe_swept = [False]

_pfi_pipe_prev_prepare = prepare  # noqa: F821


def _pfi_pipe_dg():
    try:
        import deep_gemm
        if all(hasattr(deep_gemm, n) for n in ("bf16_gemm_nt", "set_num_sms", "get_num_sms")):
            return deep_gemm
    except Exception:  # noqa: BLE001
        pass
    return None


def _pfi_pipe_h0(T):
    return min(T, ((T // 2) + 127) // 128 * 128)


def _pfi_pipe_n1(T):
    return PFI_PIPE_N1 if T >= PFI_PIPE_N1_BIG_T else PFI_PIPE_N1_SMALL


def _pfi_pipe_gemm(dg, y, w, f, n):
    old = dg.get_num_sms()
    dg.set_num_sms(min(n, old))
    try:
        dg.bf16_gemm_nt(y, w, f)
    finally:
        dg.set_num_sms(old)


def _pfi_pipe_b2t(st):
    """pf6-glue's TMA-streaming b2t when the stack embeds it (g20b: pf_bnd6 + st["b6_cs"]), else None."""
    ns = globals().get("pf_bnd6")
    return ns.ext() if (ns is not None and "b6_cs" in st) else None


def _pfi_pipe_run(dg, y, stream, b1, st):
    a, ra, s1 = b1
    T = y.shape[0]
    W = st["unpooler"]
    dev = y.device
    f = torch.empty((T, W.shape[0]), dtype=torch.bfloat16, device=dev)  # noqa: F821
    hidden = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)  # noqa: F821
    s2 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)  # noqa: F821
    gl = pf_glue.glue_ext()  # noqa: F821
    h0 = _pfi_pipe_h0(T)

    bt = _pfi_pipe_b2t(st)

    def B(r0, r1, cfg):
        if cfg == "t":   # the stack's b2t on the row range (its own ring-depth rule: 2 from 8192 rows)
            bt.b2t(stream[r0:r1], a[r0:r1], ra[r0:r1], f[r0:r1], st["b6_cs"], st["b6_ca"], st["w_post_ffn"],
                   st["be2"], st["w_next"], hidden[r0:r1], s2[r0:r1], 2 if r1 - r0 >= 8192 else 0, 0)
            return
        gl.boundary2v3(stream[r0:r1], a[r0:r1], ra[r0:r1], s1, f[r0:r1], st["al1"], st["be1"], st["w_post_ffn"],
                       st["al2"], st["be2"], st["w_next"], hidden[r0:r1], s2[r0:r1], cfg, 0)
    side_cfg = "t" if (PFI_PIPE_SIDE == "b2t" and bt is not None) else PFI_PIPE_SIDE_CFG
    final_cfg = "t" if bt is not None else 8
    main = torch.cuda.current_stream()  # noqa: F821
    side = st["side_stream"]
    if side.cuda_stream == main.cuda_stream:
        side = st["side_stream_alt"]
    assert side.cuda_stream != main.cuda_stream
    _pfi_pipe_gemm(dg, y[:h0], W, f[:h0], PFI_PIPE_N0)
    side.wait_stream(main)
    _pfi_pipe_gemm(dg, y[h0:], W, f[h0:], _pfi_pipe_n1(T))
    with torch.cuda.stream(side):  # noqa: F821
        B(0, h0, side_cfg)
    main.wait_stream(side)
    B(h0, T, final_cfg)
    return hidden, s2


def _pfi_pipe_state(st):
    dg = _pfi_pipe_dg()
    ok = dg is not None and bool(st.get("unp_dg"))
    if ok and not _pfi_pipe_swept[0]:
        bufs = None
        try:
            W = st["unpooler"]
            dev = W.device
            TM = PFI_PIPE_MAX_T
            y = (torch.randn((TM, W.shape[1]), device=dev) * 0.5).to(torch.bfloat16)  # noqa: F821
            f = torch.empty((TM, W.shape[0]), dtype=torch.bfloat16, device=dev)  # noqa: F821
            bufs = (y, f)
            for T in range(PFI_PIPE_MAX_T, PFI_PIPE_MIN_T - 1, -1):
                h0 = _pfi_pipe_h0(T)
                _pfi_pipe_gemm(dg, y[:h0], W, f[:h0], PFI_PIPE_N0)
                _pfi_pipe_gemm(dg, y[h0:T], W, f[h0:T], _pfi_pipe_n1(T))
            torch.cuda.synchronize()  # noqa: F821  (prepare only)
            gen = torch.Generator(device=dev).manual_seed(4242)  # noqa: F821  (synthetic self-check data, prepare only)
            for T in PFI_PIPE_CHECK_T:
                s = torch.randn((T, HIDDEN), generator=gen, device=dev)  # noqa: F821
                a = (torch.randn((T, HIDDEN), generator=gen, device=dev) * 0.7).to(torch.bfloat16)  # noqa: F821
                ra = torch.rsqrt(a.float().pow(2).mean(-1) + 1e-8).contiguous()  # noqa: F821
                yy = (torch.randn((T, W.shape[1]), generator=gen, device=dev) * 0.5).to(torch.bfloat16)  # noqa: F821
                b1 = (a, ra, st["empty_f32"])
                h_ref, s_ref = stage_ffn_out(yy, s, b1, st)  # noqa: F821  (the serial path)
                h_new, s_new = _pfi_pipe_run(dg, yy, s, b1, st)
                torch.cuda.synchronize()  # noqa: F821
                eh = float((h_new.float() - h_ref.float()).norm() / h_ref.float().norm())
                es = float((s_new - s_ref).norm() / s_ref.norm())
                if not (eh < 1e-2 and es < 1e-5 and bool(torch.isfinite(s_new).all())):  # noqa: F821
                    raise RuntimeError(f"T={T} hidden rel {eh:.1e} s2 rel {es:.1e}")
                del s, a, ra, yy, h_ref, s_ref, h_new, s_new
            _pfi_pipe_swept[0] = True
        except Exception:  # noqa: BLE001
            ok = False
        del bufs
        torch.cuda.empty_cache()
    return ok


def prepare(weights):
    st = _pfi_pipe_prev_prepare(weights)
    st["ffn_pipe"] = _pfi_pipe_state(st)
    return st


def pfi_ffn_out_pipe(y, stream, b1, st):
    if (st.get("ffn_pipe") and PFI_PIPE_MIN_T <= y.shape[0] <= PFI_PIPE_MAX_T and b1[2].numel() == 0):
        return _pfi_pipe_run(_pfi_pipe_dg(), y, stream, b1, st)
    return stage_ffn_out(y, stream, b1, st)  # noqa: F821  (the stack's own: unpooler -> boundary2)

ffnp_adapt = types.SimpleNamespace(_pfi_pipe_dg=_pfi_pipe_dg, _pfi_pipe_h0=_pfi_pipe_h0, _pfi_pipe_n1=_pfi_pipe_n1, _pfi_pipe_gemm=_pfi_pipe_gemm, _pfi_pipe_b2t=_pfi_pipe_b2t, _pfi_pipe_run=_pfi_pipe_run, _pfi_pipe_state=_pfi_pipe_state, prepare=prepare, pfi_ffn_out_pipe=pfi_ffn_out_pipe)

STAGES["attention"] = pfa_adapt.pfi_attention5
STAGES["oproj"] = pfg_adapt.pfi_oproj
STAGES["unpooler"] = unp_adapt.pfi_unpooler_dg
STAGES["ffn_front"] = pf_front.stage_ffn_front
STAGES["boundary2"] = bnd6_adapt.g6_boundary2
STAGES["ffn_out"] = ffnp_adapt.pfi_ffn_out_pipe


# ====================================================================================================
# [pf3y append] pf3y_lts: explicit per-shape configurations of the dense GEMMs (F9-H7 configuration sweep, lane pf3y)
# ====================================================================================================
# For the token ranges [lo, hi] (T = batch * q_len rows) in PF3Y_LTS_TABLE the listed dense GEMMs run an explicit
# cuBLASLt algorithm instead of the library heuristic's pick (or instead of pf_gemm / DeepGEMM). Each configuration was
# timed against the path it replaces (CUDA-graph replays, cold L2, rested and back-to-back) at its target T (753 or
# 3012 rows) and at points across its range (never slower there), is bitwise-stable across replays and gives
# the same output bits as the call it replaces, and its range ends before the configuration's tile count crosses a
# wave boundary (outside the range the replaced path runs). The algorithm is built from its attributes (algo id, tile, stages,
# split-K, reduction scheme, CTA swizzle, custom option, inner shape, cluster shape) and validated once with
# cublasLtMatmulAlgoCheck; nothing is timed or searched at runtime. Precision is that of torch's call: BF16 operands,
# FP32 accumulation and scale, BF16 output (FP32 for the router); split-K partials are FP32 (COMPUTE_TYPE reduction).
# If the library rejects a configuration, or the operands are not plain row-major, the base call runs.
# PF3Y_LTS_ROUTER_S: [lo, hi, S] = the router's K-batch count (FP32 partial logits summed by the routing kernel);
# PF3Y_LTS_POOLER_PFG: [lo, hi, bn, group-M, grid delta] = the front's pooler on pf_gemm instead of DeepGEMM.

PF3Y_LTS_TABLE = {
    "o": [[2900, 3024, [66, 408, 35, 1, 0, 0, 1, 0, 3]], [16129, 16384, [66, 201, 35, 1, 0, 0, 2, 0, 5]]],
    "pooler": [[737, 768, [66, 32, 35, 1, 0, 0, 5, 0, 3]]],
    "qkv": [[2945, 3016, [66, 496, 35, 1, 0, 0, 5, 0, 2]]],
    "router": [[2945, 3072, [66, 33, 35, 1, 0, 0, 3, 0, 5]]],
    "unpooler": [[2900, 3024, [66, 408, 35, 1, 0, 0, 1, 0, 3]]]
}
PF3Y_LTS_ROUTER_S = []
PF3Y_LTS_POOLER_PFG = [[2945, 3072, 256, 4, -4]]
PF3Y_LTS_WS_BYTES = 32 << 20
_pf3y_lts_cpp = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <stdint.h>
#include <string.h>
#include <vector>
#include <algorithm>
#include <utility>

namespace pf3y_ltsh {
typedef int st_t;
typedef void* H;
struct Algo { uint64_t data[8]; };
struct HRes { Algo algo; size_t workspaceSize; st_t state; float wavesCount; int reserved[4]; };
typedef st_t (*fCreate)(H*);
typedef st_t (*fDescCreate)(H*, int, int);
typedef st_t (*fDescSet)(H, int, const void*, size_t);
typedef st_t (*fLayCreate)(H*, int, uint64_t, uint64_t, int64_t);
typedef st_t (*fLaySet)(H, int, const void*, size_t);
typedef st_t (*fMatmul)(H, H, const void*, const void*, H, const void*, H, const void*, const void*, H, void*, H,
                        const Algo*, void*, size_t, cudaStream_t);
typedef st_t (*fCfgSet)(Algo*, int, const void*, size_t);
typedef st_t (*fAlgoInit)(H, int, int, int, int, int, int, int, Algo*);
typedef st_t (*fAlgoCheck)(H, H, H, H, H, H, const Algo*, HRes*);
static fCreate pCreate; static fDescCreate pDescCreate; static fDescSet pDescSet; static fLayCreate pLayCreate;
static fLaySet pLaySet; static fMatmul pMatmul; static fCfgSet pCfgSet; static fAlgoInit pAlgoInit;
static fAlgoCheck pAlgoCheck;
static H handle = nullptr;
static bool tried = false;
struct P { H desc, la, lb, lc; Algo algo; size_t ws; };
static std::vector<P> ps;
static const int COMPUTE_32F = 68, R32F = 0, R16BF = 14;

// libcublasLt: the copy torch already loaded (same library torch's own F.linear / torch.mm use)
static bool init() {
  if (handle) return true;
  if (tried) return false;
  tried = true;
  void* lib = dlopen("libcublasLt.so.13", RTLD_NOW | RTLD_NOLOAD);
  if (!lib) lib = dlopen("libcublasLt.so.13", RTLD_NOW | RTLD_GLOBAL);
  if (!lib) return false;
  pCreate = (fCreate)dlsym(lib, "cublasLtCreate");
  pDescCreate = (fDescCreate)dlsym(lib, "cublasLtMatmulDescCreate");
  pDescSet = (fDescSet)dlsym(lib, "cublasLtMatmulDescSetAttribute");
  pLayCreate = (fLayCreate)dlsym(lib, "cublasLtMatrixLayoutCreate");
  pLaySet = (fLaySet)dlsym(lib, "cublasLtMatrixLayoutSetAttribute");
  pMatmul = (fMatmul)dlsym(lib, "cublasLtMatmul");
  pCfgSet = (fCfgSet)dlsym(lib, "cublasLtMatmulAlgoConfigSetAttribute");
  pAlgoInit = (fAlgoInit)dlsym(lib, "cublasLtMatmulAlgoInit");
  pAlgoCheck = (fAlgoCheck)dlsym(lib, "cublasLtMatmulAlgoCheck");
  if (!(pCreate && pDescCreate && pDescSet && pLayCreate && pLaySet && pMatmul && pCfgSet && pAlgoInit && pAlgoCheck))
    return false;
  if (pCreate(&handle) != 0) { handle = nullptr; return false; }
  return true;
}
}  // namespace pf3y_ltsh

// row-major y[M, N] (fp32 or bf16) = x[M, K] @ w[N, K]^T (bf16), FP32 compute and scale; batch > 1: K-batched
// (x / w batch b = columns b*sA.., y batch b = rows b*M..). cfg = [algo id, tile, stages, split-K, reduction,
// swizzle, custom, inner shape, cluster shape]. Returns an index, or -1 if cuBLASLt rejects the configuration.
int64_t make(int64_t M, int64_t N, int64_t K, bool out_f32, int64_t batch, int64_t lda, int64_t ldb, int64_t ldc,
             int64_t sA, int64_t sB, int64_t sC, std::vector<int64_t> cfg) {
  using namespace pf3y_ltsh;
  if (!init() || cfg.size() != 9) return -1;
  P p;
  const int cdt = out_f32 ? R32F : R16BF;
  if (pDescCreate(&p.desc, COMPUTE_32F, R32F) != 0) return -1;
  int ta = 1, tb = 0;
  if (pDescSet(p.desc, 3, &ta, sizeof(ta)) != 0 || pDescSet(p.desc, 4, &tb, sizeof(tb)) != 0) return -1;
  if (pLayCreate(&p.la, R16BF, K, N, lda) != 0 || pLayCreate(&p.lb, R16BF, K, M, ldb) != 0 ||
      pLayCreate(&p.lc, cdt, N, M, ldc) != 0) return -1;
  if (batch > 1) {
    int32_t bc = (int32_t)batch;
    H ls[3] = {p.la, p.lb, p.lc};
    int64_t ss[3] = {sA, sB, sC};
    for (int i = 0; i < 3; ++i)
      if (pLaySet(ls[i], 5, &bc, sizeof(bc)) != 0 || pLaySet(ls[i], 6, &ss[i], sizeof(int64_t)) != 0) return -1;
  }
  memset(&p.algo, 0, sizeof(p.algo));
  if (pAlgoInit(handle, COMPUTE_32F, R32F, R16BF, R16BF, cdt, cdt, (int)cfg[0], &p.algo) != 0) return -1;
  uint32_t tile = (uint32_t)cfg[1], stages = (uint32_t)cfg[2], red = (uint32_t)cfg[4], swz = (uint32_t)cfg[5];
  uint32_t custom = (uint32_t)cfg[6];
  int32_t splitk = (int32_t)cfg[3];
  uint16_t inner = (uint16_t)cfg[7], cluster = (uint16_t)cfg[8];
  if (splitk > 1 && red != 2 && !(out_f32 && (red == 1 || red == 4))) return -1;   // never reduce in BF16
  if (pCfgSet(&p.algo, 1, &tile, sizeof(tile)) != 0 || pCfgSet(&p.algo, 6, &stages, sizeof(stages)) != 0 ||
      pCfgSet(&p.algo, 2, &splitk, sizeof(splitk)) != 0 || pCfgSet(&p.algo, 3, &red, sizeof(red)) != 0 ||
      pCfgSet(&p.algo, 4, &swz, sizeof(swz)) != 0 || pCfgSet(&p.algo, 5, &custom, sizeof(custom)) != 0 ||
      pCfgSet(&p.algo, 7, &inner, sizeof(inner)) != 0 || pCfgSet(&p.algo, 8, &cluster, sizeof(cluster)) != 0)
    return -1;
  HRes r;
  memset(&r, 0, sizeof(r));
  if (pAlgoCheck(handle, p.desc, p.la, p.lb, p.lc, p.lc, &p.algo, &r) != 0) return -1;
  p.ws = r.workspaceSize;
  ps.push_back(p);
  return (int64_t)ps.size() - 1;
}

int64_t ws_bytes(int64_t i) { return (int64_t)pf3y_ltsh::ps[i].ws; }

// hoist = 1 (the configuration's own workspace): while the stream is capturing, the nodes this call adds are captured as
// graph roots, then every added node that is not a memset and has no added non-memset predecessor gets the stream's
// previous dependencies (plain edges). The added memset nodes (this configuration's workspace only) stay roots, so they
// run at the start of the replay; the GEMM kernel waits for its data producers and for them. Same call, same kernel.
static std::vector<std::pair<unsigned long long, int64_t>> hoisted;   // (capture id, configuration) already hoisted
void run(int64_t i, torch::Tensor w, torch::Tensor x, torch::Tensor y, torch::Tensor ws, int64_t hoist) {
  using namespace pf3y_ltsh;
  const P& p = ps[i];
  const float one = 1.f, zero = 0.f;
  TORCH_CHECK((size_t)ws.numel() >= p.ws, "workspace too small");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  unsigned long long cid = 0;
  cudaGraph_t g = nullptr;
  const cudaGraphNode_t* d = nullptr;
  const cudaGraphEdgeData* ed = nullptr;
  size_t nd = 0;
  bool hz = false;
  std::vector<cudaGraphNode_t> prev, before;
  if (hoist && cudaStreamGetCaptureInfo(st, &cs, &cid, &g, &d, &ed, &nd) == cudaSuccess &&
      cs == cudaStreamCaptureStatusActive && g != nullptr) {
    hz = true;
    for (size_t k = 0; k < nd && ed; ++k)
      if (ed[k].type != cudaGraphDependencyTypeDefault || ed[k].from_port != 0 || ed[k].to_port != 0) hz = false;
    for (auto& h : hoisted)
      if (h.first == cid && h.second == i) hz = false;
    if (hz) {
      prev.assign(d, d + nd);
      size_t n = 0;
      cudaGraphGetNodes(g, nullptr, &n);
      before.resize(n);
      if (n) cudaGraphGetNodes(g, before.data(), &n);
      TORCH_CHECK(cudaStreamUpdateCaptureDependencies(st, nullptr, nullptr, 0, cudaStreamSetCaptureDependencies) ==
                  cudaSuccess, "pf3y_lts hoist: set capture dependencies");
      hoisted.emplace_back(cid, i);
    }
  }
  st_t s = pMatmul(handle, p.desc, &one, w.data_ptr(), p.la, x.data_ptr(), p.lb, &zero, y.data_ptr(), p.lc,
                   y.data_ptr(), p.lc, &p.algo, ws.data_ptr(), (size_t)ws.numel(), st);
  TORCH_CHECK(s == 0, "cublasLtMatmul failed ", s);
  if (hz) {
    size_t n = 0;
    cudaGraphGetNodes(g, nullptr, &n);
    std::vector<cudaGraphNode_t> all(n);
    if (n) cudaGraphGetNodes(g, all.data(), &n);
    std::vector<cudaGraphNode_t> fresh;
    for (auto q : all)
      if (std::find(before.begin(), before.end(), q) == before.end()) fresh.push_back(q);
    auto is_ms = [](cudaGraphNode_t q) {
      cudaGraphNodeType t;
      return cudaGraphNodeGetType(q, &t) == cudaSuccess && t == cudaGraphNodeTypeMemset;
    };
    for (auto q : fresh) {
      if (is_ms(q)) continue;
      size_t np = 0;
      cudaGraphNodeGetDependencies(q, nullptr, nullptr, &np);
      std::vector<cudaGraphNode_t> pr(np);
      if (np) cudaGraphNodeGetDependencies(q, pr.data(), nullptr, &np);
      bool head = true;
      for (auto r : pr)
        if (!is_ms(r) && std::find(fresh.begin(), fresh.end(), r) != fresh.end()) head = false;
      if (!head) continue;
      for (auto r : prev)
        TORCH_CHECK(cudaGraphAddDependencies(g, &r, &q, nullptr, 1) == cudaSuccess, "pf3y_lts hoist: add edge");
    }
  }
}
"""
_pf3y_lts_ext_mod = None
_pf3y_lts_idx = {}
_pf3y_lts_ws = {}
_pf3y_lts_wsi = {}   # configuration index -> its own workspace (allocated in prepare(); hoistable)
PF3Y_LTS_HOIST = 1   # captured workspace memsets as graph roots (see run() in _pf3y_lts_cpp)


def _pf3y_lts_runx(i, w, x, y, dev):
    wsi = _pf3y_lts_wsi.get(i)
    if wsi is not None:
        _pf3y_lts_ext().run(i, w, x, y, wsi, PF3Y_LTS_HOIST)
    else:
        _pf3y_lts_ext().run(i, w, x, y, _pf3y_lts_ws[dev], 0)


def _pf3y_lts_ext():
    global _pf3y_lts_ext_mod
    if _pf3y_lts_ext_mod is None:
        import hashlib as _h
        _pf3y_lts_ext_mod = load_inline(  # noqa: F821
            name="okc_pf3y_lts_" + _h.sha256(_pf3y_lts_cpp.encode()).hexdigest()[:16], cpp_sources=_pf3y_lts_cpp,
            functions=["make", "ws_bytes", "run"], with_cuda=True, extra_cflags=["-O2", "-std=c++20"],
            extra_ldflags=["-ldl"])
    return _pf3y_lts_ext_mod


def _pf3y_lts_cfg(name, T):
    for lo, hi, cfg in PF3Y_LTS_TABLE.get(name, ()):
        if lo <= T <= hi:
            return cfg
    return None


def _pf3y_lts_has(name, T):
    return _pf3y_lts_cfg(name, T) is not None


def _pf3y_lts_rng(table, T):
    for r in table:
        if r[0] <= T <= r[1]:
            return r[2:]
    return None


def _pf3y_lts_get(name, M, N, K, out_f32, S, dev):
    """index of the explicit configuration for (name, M), built once (host-side descriptors only), else -1."""
    key = (name, M, S)
    if key not in _pf3y_lts_idx:
        cfg = _pf3y_lts_cfg(name, M)
        i = -1
        if cfg is not None:
            try:
                Kp = K // S
                i = int(_pf3y_lts_ext().make(M, N, Kp, out_f32, S, K, K, N, Kp if S > 1 else 0, Kp if S > 1 else 0,
                                         M * N if S > 1 else 0, cfg))
            except Exception:  # noqa: BLE001
                i = -1
            ws = _pf3y_lts_ws.get(dev)
            if i >= 0 and (ws is None or ws.numel() < int(_pf3y_lts_ext().ws_bytes(i))):
                i = -1   # one fixed workspace, allocated in prepare(); never re-allocated
        _pf3y_lts_idx[key] = i
    return _pf3y_lts_idx[key]


def _pf3y_lts_try(name, x, w):
    """y = x @ w^T (BF16, FP32 accumulation) with the class's explicit cuBLASLt configuration, or None."""
    M, K = x.shape
    N = w.shape[0]
    if (_pf3y_lts_has(name, M) and x.dtype == torch.bfloat16 and x.stride() == (K, 1)  # noqa: F821
            and w.stride() == (K, 1)):
        i = _pf3y_lts_get(name, M, N, K, False, 1, x.device)
        if i >= 0:
            y = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)  # noqa: F821
            _pf3y_lts_runx(i, w, x, y, x.device)
            return y
    return None


def _pf3y_lts_linear(name, x, w):
    """the class's explicit cuBLASLt configuration, else SGLang's F.linear."""
    y = _pf3y_lts_try(name, x, w)
    return y if y is not None else F.linear(x, w)  # noqa: F821


def _pf3y_router_parts(h, fs):
    """router_parts with the range's K-batch count S (default: router_parts' own rule, 4 / 2 / 1 for T <= 1024 /
    <= 2048 / above) and the range's explicit cuBLASLt configuration; else the base's router_parts."""
    T, K = h.shape
    r = _pf3y_lts_rng(PF3Y_LTS_ROUTER_S, T)
    if r is None and not _pf3y_lts_has("router", T):
        return router_parts(h, fs)  # noqa: F821
    S = r[0] if r is not None else (4 if T <= 1024 else (2 if T <= 2048 else 1))
    rc = fs["router_cat"]
    i = _pf3y_lts_get("router", T, 512, K, True, S, h.device) if _pf3y_lts_has("router", T) else -1
    if h.stride() == (K, 1) and rc.stride() == (K, 1) and i >= 0:
        y = torch.empty((S, T, 512), dtype=torch.float32, device=h.device)  # noqa: F821
        _pf3y_lts_runx(i, rc, h, y, h.device)
        return y, S
    if S == 1:
        return torch.mm(h, rc.t(), out_dtype=torch.float32).unsqueeze(0), 1  # noqa: F821
    a = h.view(T, S, K // S).transpose(0, 1)
    b = rc.view(512, S, K // S).transpose(0, 1)
    return torch.bmm(a, b.transpose(1, 2), out_dtype=torch.float32), S  # noqa: F821


# [pf4-dense] token ranges: name -> [[lo, hi, bn, group-M, grid delta, kind]]; kind "p" = pf_gemm.gemmp (128 x bn
# ping-pong tiles), "w" = pf_gemm.gemmw (256 x bn cooperative tiles; built only when listed)
PF4_PFW = {"o": [[641, 768, 192, 8, 0, "p"]], "unpooler": [[641, 768, 192, 8, 0, "p"]]}


def _pf4_pfw(name, x, w):
    r = _pf3y_lts_rng(PF4_PFW.get(name, ()), x.shape[0])
    if r is None or x.dtype != torch.bfloat16 or x.stride() != (x.shape[1], 1):  # noqa: F821
        return None
    f = getattr(pf_gemm, "gemmp" if (len(r) > 3 and r[3] == "p") else "gemmw")  # noqa: F821
    return f(x, w, bn=r[0], grid=torch.cuda.get_device_properties(x.device).multi_processor_count + r[2], gm=r[1])  # noqa: F821


def _pf3y_pooler_own(T):
    """True if the class has its own measured pooler configuration (then the front does not use DeepGEMM)."""
    return (_pf3y_lts_rng(PF3Y_LTS_POOLER_PFG, T) is not None or _pf3y_lts_has("pooler", T)
            or _pf3y_lts_rng(PF4_PFW.get("pooler", ()), T) is not None)


def _pf3y_front_pooler(h, fs):
    """the front's pooler GEMM: the class's pfg3 configuration (bn, group-M, grid = #SMs + delta) if measured, else
    its cuBLASLt configuration, else F.linear."""
    y = _pf4_pfw("pooler", h, fs["pooler"])
    if y is not None:
        return y
    pp = _pf3y_lts_rng(PF3Y_LTS_POOLER_PFG, h.shape[0])
    if pp is not None and h.stride() == (h.shape[1], 1):
        return pf_gemm.gemm(h, fs["pooler"], bn=pp[0], epi=1, cl=1, grid=fs["nsm"] + pp[2], gm=pp[1])  # noqa: F821
    return _pf3y_lts_linear("pooler", h, fs["pooler"])


# [pf4-dense] qkv on pf_gemm for these token ranges: [[lo, hi, bn, group-M, grid delta]] (measured: 16K)
PF4_QKV_PFG = [[16129, 16384, 256, 4, -4]]


def _pf3y_stage_qkv(x, st):
    r = _pf3y_lts_rng(PF4_QKV_PFG, x.shape[0])
    if r is not None and x.dtype == torch.bfloat16 and x.stride() == (x.shape[1], 1):  # noqa: F821
        return pf_gemm.gemm(x, st["qkv_gate"], bn=r[0], epi=1, cl=1, gm=r[1],  # noqa: F821
                            grid=torch.cuda.get_device_properties(x.device).multi_processor_count + r[2])  # noqa: F821
    return _pf3y_lts_linear("qkv", x, st["qkv_gate"])


_pf3y_prev_oproj = STAGES["oproj"]  # noqa: F821
_pf3y_prev_unpooler = STAGES["unpooler"]  # noqa: F821


def _pf3y_stage_oproj(o_in, st):
    """o-proj: the class's explicit cuBLASLt configuration, else the stack's o-proj stage (pf_gemm)."""
    y = _pf4_pfw("o", o_in, st["o"])
    if y is None:
        y = _pf3y_lts_try("o", o_in, st["o"])
    return y if y is not None else _pf3y_prev_oproj(o_in, st)


def _pf3y_stage_unpooler(y_in, st):
    """unpooler: the class's explicit cuBLASLt configuration, else the stack's unpooler stage (pf_gemm / DeepGEMM)."""
    y = _pf4_pfw("unpooler", y_in, st["unpooler"]) if y_in.shape[0] > 8 else None
    if y is None:
        y = _pf3y_lts_try("unpooler", y_in, st["unpooler"]) if y_in.shape[0] > 8 else None
    return y if y is not None else _pf3y_prev_unpooler(y_in, st)


_pf3y_lts_prev_prepare = prepare  # noqa: F821


def prepare(weights):
    st = _pf3y_lts_prev_prepare(weights)
    dev = weights["o"].device
    if PF3Y_LTS_TABLE:   # the workspace + the target classes' configurations, now (outside graph capture)
        if dev not in _pf3y_lts_ws:
            _pf3y_lts_ws[dev] = torch.empty((PF3Y_LTS_WS_BYTES,), dtype=torch.uint8, device=dev)  # noqa: F821
        for name, (N, K, f32) in {"qkv": (2304, 8192, False), "pooler": (4096, 8192, False),
                                  "router": (512, 8192, True), "o": (8192, 1024, False),
                                  "unpooler": (8192, 4096, False)}.items():
            for M in (753, 3012, 16384):
                if _pf3y_lts_has(name, M):
                    r = _pf3y_lts_rng(PF3Y_LTS_ROUTER_S, M) if name == "router" else None
                    S = r[0] if r is not None else ((4 if M <= 1024 else (2 if M <= 2048 else 1)) if name == "router"
                                                    else 1)
                    i = _pf3y_lts_get(name, M, N, K, f32, S, dev)
                    if i >= 0 and i not in _pf3y_lts_wsi:   # its own workspace (>= 1 MB), for graph-root memsets
                        nb = max(1 << 20, int(_pf3y_lts_ext().ws_bytes(i)))
                        _pf3y_lts_wsi[i] = torch.zeros((nb,), dtype=torch.uint8, device=dev)  # noqa: F821
        torch.cuda.synchronize()  # noqa: F821
    return st


STAGES["qkv"] = _pf3y_stage_qkv  # noqa: F821
STAGES["oproj"] = _pf3y_stage_oproj  # noqa: F821
STAGES["unpooler"] = _pf3y_stage_unpooler  # noqa: F821


# ======================================================================================================================
# [pf4-g16 append] g16 fold: the pre-expert RMSNorm at T = 16384 folded into the pooler GEMM's epilogue and the w13
# epilogue (exact algebra: W (r x) = r (W x)); the stack's prenorm_k pass (read p, write x) is gone at that T.
#   pooler: pf_gemm bn 256 on #SMs - 4 (the routing keeps its 4 side SMs, as with DeepGEMM), epilogue
#           x = BF16(BF16(p) * (1 + pre_expert_norm)) into the kind6 zero-tailed buffer + per-row FP32 sums of squares
#           of BF16(p) per 256-column tile ([T][16]); xsfold_k: r = rsqrt(sum / 4096 + 1e-5) per padded route
#           position (pads 0);
#   w13:    the kind6 XS variant (g, u *= r before SiLU).
#   XS epilogue on v = gs * r per column, once per tile (hs * r = 0.5 v, gs * r = v; bitwise = gs, r applied
#           separately).
#   kind6 (every T > 1536): w13 tiles staged 128B-swizzled and written by TMA tensor stores.
# Other T: the stack's front (DeepGEMM pooler + prenorm_k). Shape-only dispatch; no data-dependent branching.
# ======================================================================================================================
G16_MODE = "fold"   # "fold" at T = 16384 (after the prepare-time exactness check), else the stack
G16_GM = 8
G16_SR = 0
G16_T = 16384
_G16_SRC = r'''#define G16_SR 0
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cudaTypedefs.h>

namespace pfg3fold16 {

constexpr int BM = 128;
constexpr int NTH = 384;
constexpr bool kSS = false;   // cpm_dense ept: S10 never requests pfg3fold16's ss output (gemm3 rejects it)

template <int BN, int EPI, int CL> struct Cfg {
  static constexpr int AB = BM * 128;                       // A (x) tile bytes per stage
  static constexpr int BB = BN * 128;                       // B (W) tile bytes per stage
  static constexpr int STAGE = AB + BB;
  // EPI 1: per-WG staging of all BN/64 sub-tiles (64 x 64 bf16 each). EPI 2: SUBS sub-tiles per WG per round.
  static constexpr int SUBS = EPI == 2 ? (BN == 192 ? 1 : 2) : BN / 64;
  static constexpr int STG = EPI >= 1 ? 2 * SUBS * 8192 : 0;
  static constexpr int NST = EPI == 1 ? (BN >= 256 ? 3 : (BN >= 192 ? 4 : 6)) : (BN >= 256 ? 4 : (BN >= 192 ? 5 : 6));
  static constexpr int SMEM = NST * STAGE + STG + 2 * NST * 8 + 1024 + 64;
  static_assert(SMEM <= 232448, "smem");
};

struct GP {
  int M, N, ks, ntm, ntn, nwork, npm, gm, ldo, pdl;
  __nv_bfloat16* out;
  float* ss;
  const float* colw;   // g16 fold: per-column scale (1 + w), fp32 [N]
};

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
__device__ __forceinline__ uint32_t mbar_try(uint32_t bar, uint32_t ph) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(ph) : "memory");
  return ok;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t ph) {
  if (mbar_try(bar, ph)) return;
  while (!mbar_try(bar, ph)) {
  }
}
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_store_2d(const CUtensorMap* map, uint32_t src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];"
               :: "l"((uint64_t)map), "r"(src), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void prefetch_map(const CUtensorMap* map) {
  asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)map) : "memory");
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void bar_wg(int id) { asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory"); }
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {   // K-major, 128B swizzle, 8-row atoms 1024 B apart
  uint64_t d = (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *(uint32_t*)&h;
}
__device__ __forceinline__ float sq2(uint32_t v, float s) {     // s + lo^2 + hi^2 of a bf16x2 word
  const float a = __uint_as_float(v << 16), b = __uint_as_float(v & 0xFFFF0000u);
  return fmaf(a, a, fmaf(b, b, s));
}
__device__ __forceinline__ uint32_t scale_bf2(uint32_t v, float2 w) {   // BF16(BF16 lo * w.x), BF16(BF16 hi * w.y)
  return pack_bf2(__uint_as_float(v << 16) * w.x, __uint_as_float(v & 0xFFFF0000u) * w.y);
}
__device__ __forceinline__ void stsm4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
               :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
// work item t -> (m "block" pm, n-tile tn): grouped raster, gm m-blocks per group, n-major inside a group.
// CL == 1: m-block = m-tile. CL == 2: m-block = pair of m-tiles (2 pm, 2 pm + 1) sharing the W tile.
__device__ __forceinline__ void work_coords(const GP& p, int t, int& pm, int& tn) {
  const int per = p.gm * p.ntn;
  const int g = t / per;
  const int r = t - g * per;
  const int m0 = g * p.gm;
  const int gs = min(p.gm, p.npm - m0);
  tn = r / gs;
  pm = m0 + (r - tn * gs);
}
__device__ __forceinline__ uint32_t cta_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
__device__ __forceinline__ void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.release;\nbarrier.cluster.wait.acquire;" ::: "memory");
}
__device__ __forceinline__ void mbar_arrive_peer(uint32_t bar, uint32_t cta) {
  asm volatile("{\n.reg .b32 ra;\nmapa.shared::cluster.u32 ra, %0, %1;\nmbarrier.arrive.shared::cluster.b64 _, [ra];\n}\n"
               :: "r"(bar), "r"(cta) : "memory");
}
__device__ __forceinline__ void tma_2d_mc(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar,
                                          uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               " [%0], [%1, {%4, %5}], [%2], %3;"
               :: "r"(dst), "l"((uint64_t)map), "r"(bar), "h"(mask), "r"(c0), "r"(c1) : "memory");
}

template <int N> __device__ __forceinline__ void wgmma_ss(float* d, uint64_t da, uint64_t db, uint32_t sc);
template <> __device__ __forceinline__ void wgmma_ss<128>(float* d, uint64_t da, uint64_t db, uint32_t sc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
    : "l"(da), "l"(db), "r"(sc));
}
template <> __device__ __forceinline__ void wgmma_ss<192>(float* d, uint64_t da, uint64_t db, uint32_t sc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %98, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, %96, %97, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
    : "l"(da), "l"(db), "r"(sc));
}
template <> __device__ __forceinline__ void wgmma_ss<256>(float* d, uint64_t da, uint64_t db, uint32_t sc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
    : "l"(da), "l"(db), "r"(sc));
}


// Per-row partial sums of squares of the BF16-rounded values: reduce over the 4 t4 lanes, lane t4 == 0 writes.
__device__ __forceinline__ void ss_store(const GP& p, float s0, float s1, int tn, int r0, int t4) {
  s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
  s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
  s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
  s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
  if (t4 == 0) {
    if (r0 < p.M) p.ss[(size_t)r0 * p.ntn + tn] = s0;   // g16 v2: token-major [M][ntn]
    if (r0 + 8 < p.M) p.ss[(size_t)(r0 + 8) * p.ntn + tn] = s1;
  }
}

template <int BN>
__device__ __forceinline__ void epi_direct(const GP& p, const float* acc, int tm, int tn, int cw, int lt) {
  const int w = lt >> 5, lane = lt & 31, g = lane >> 2, t4 = lane & 3;
  const int r0 = tm * BM + cw * 64 + w * 16 + g, r1 = r0 + 8;
  const bool v0 = r0 < p.M, v1 = r1 < p.M;
  const int cb = tn * BN + 2 * t4;
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int j = 0; j < BN / 8; ++j) {
    if (tn * BN + 8 * j < p.N) {
      const uint32_t a = pack_bf2(acc[4 * j], acc[4 * j + 1]);
      const uint32_t b = pack_bf2(acc[4 * j + 2], acc[4 * j + 3]);
      if (v0) *(uint32_t*)(p.out + (size_t)r0 * p.ldo + cb + 8 * j) = a;
      if (v1) *(uint32_t*)(p.out + (size_t)r1 * p.ldo + cb + 8 * j) = b;
      if (p.ss) { s0 = sq2(a, s0); s1 = sq2(b, s1); }
    }
  }
  if (p.ss) ss_store(p, s0, s1, tn, r0, t4);
}

// stmatrix into the WG's staging (sub-tiles of 64 rows x 128 B, 128B-swizzled), then TMA stores (one thread).
// SUBS sub-tiles per round; a round reuses the staging after the previous round's stores finished reading it.
template <int BN, int SUBS, bool PRE = false, bool FOLD = false>
__device__ __forceinline__ void epi_tma(const GP& p, const float* acc, int tm, int tn, int cw, int lt, uint32_t stg,
                                        const CUtensorMap* ymap, bool& pending) {
  const int w = lt >> 5, lane = lt & 31, g = lane >> 2, t4 = lane & 3;
  const int mi = lane >> 3, ri = lane & 7;
  const int srow = w * 16 + (mi & 1) * 8 + ri;         // this lane's stmatrix row inside the WG's 64 rows
  constexpr int NSUB = BN / 64;
  constexpr int ROUNDS = (NSUB + SUBS - 1) / SUBS;
  float s0 = 0.f, s1 = 0.f;
#pragma unroll
  for (int rd = 0; rd < ROUNDS; ++rd) {
    if (!PRE || rd > 0) {
      if (lt == 0 && pending) bulk_wait_read0();      // staging free: previous stores finished reading it
      bar_wg(1 + cw);
    }
#pragma unroll
    for (int j = rd * SUBS * 8; j < (rd + 1) * SUBS * 8 && j < BN / 8; j += 2) {
      uint32_t a0 = pack_bf2(acc[4 * j], acc[4 * j + 1]);
      uint32_t a1 = pack_bf2(acc[4 * j + 2], acc[4 * j + 3]);
      uint32_t a2 = pack_bf2(acc[4 * j + 4], acc[4 * j + 5]);
      uint32_t a3 = pack_bf2(acc[4 * j + 6], acc[4 * j + 7]);
      if (kSS && p.ss) { s0 = sq2(a2, sq2(a0, s0)); s1 = sq2(a3, sq2(a1, s1)); }
      if constexpr (FOLD) {   // g16: row sums of squares of BF16(p), then BF16(BF16(p) * (1 + w[col]))
        const int c0 = tn * BN + 8 * j + 2 * t4;   // a0 / a1: n8 block j, a2 / a3: block j + 1
        const float2 wa = __ldg((const float2*)(p.colw + c0));
        const float2 wb = __ldg((const float2*)(p.colw + c0 + 8));
#if G16_SR   // single rounding: x = BF16(p_fp32 * w), sums of squares of the FP32 p
        const float* q = acc + 4 * j;
        s0 = fmaf(q[0], q[0], fmaf(q[1], q[1], fmaf(q[4], q[4], fmaf(q[5], q[5], s0))));
        s1 = fmaf(q[2], q[2], fmaf(q[3], q[3], fmaf(q[6], q[6], fmaf(q[7], q[7], s1))));
        a0 = pack_bf2(q[0] * wa.x, q[1] * wa.y);
        a1 = pack_bf2(q[2] * wa.x, q[3] * wa.y);
        a2 = pack_bf2(q[4] * wb.x, q[5] * wb.y);
        a3 = pack_bf2(q[6] * wb.x, q[7] * wb.y);
#else
        s0 = sq2(a2, sq2(a0, s0));
        s1 = sq2(a3, sq2(a1, s1));
        a0 = scale_bf2(a0, wa);
        a1 = scale_bf2(a1, wa);
        a2 = scale_bf2(a2, wb);
        a3 = scale_bf2(a3, wb);
#endif
      }
      const int blk = j + (mi >> 1);                    // n8 block of this lane's matrix
      const int sub = (blk >> 3) - rd * SUBS;
      const uint32_t addr = stg + (uint32_t)(sub * 8192 + srow * 128 + (((blk & 7) ^ (srow & 7)) << 4));
      stsm4(addr, a0, a1, a2, a3);
    }
    fence_async_smem();
    bar_wg(1 + cw);
    if (lt == 0) {
#pragma unroll
      for (int q = rd * SUBS; q < (rd + 1) * SUBS && q < NSUB; ++q)
        if (tn * BN + 64 * q < p.N) tma_store_2d(ymap, stg + (q - rd * SUBS) * 8192, tn * BN + 64 * q, tm * BM + cw * 64);
      bulk_commit();
      pending = true;
    }
  }
  if (FOLD || (kSS && p.ss)) ss_store(p, s0, s1, tn, tm * BM + cw * 64 + w * 16 + g, t4);
}

template <int BN, int EPI, int CL, bool FOLD>
__global__ void __launch_bounds__(NTH, 1) gemm_k(const GP p, const __grid_constant__ CUtensorMap amap,
                                                 const __grid_constant__ CUtensorMap bmap,
                                                 const __grid_constant__ CUtensorMap ymap) {
  using C = Cfg<BN, EPI, CL>;
  extern __shared__ uint8_t smraw[];
  uint8_t* sm = (uint8_t*)(((uintptr_t)smraw + 1023) & ~(uintptr_t)1023);
  const uint32_t sbase = su32(sm);
  const uint32_t stg0 = sbase + C::NST * C::STAGE;            // staging (EPI 1): WG0 then WG1
  const uint32_t bar0 = stg0 + C::STG;                       // full[s] = bar0 + 8 s, empty[s] = bar0 + 8 (NST + s)
  const int tid = threadIdx.x;
  if (tid == 0) {
    for (int s = 0; s < C::NST; ++s) {
      mbar_init(bar0 + 8 * s, 1);
      mbar_init(bar0 + 8 * (C::NST + s), 8 * CL);       // 8 consumer warps per CTA of the multicast group
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (CL == 2) cluster_sync_all();                    // peer barriers initialized before any multicast lands
  const uint32_t rank = CL == 2 ? cta_rank() : 0u;
  const int wid = CL == 2 ? (int)(blockIdx.x >> 1) : (int)blockIdx.x;
  const int nwid = CL == 2 ? (int)(gridDim.x >> 1) : (int)gridDim.x;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 0) {
      prefetch_map(&amap);
      prefetch_map(&bmap);
      constexpr int BH = BN / CL;                          // W rows this CTA loads (and multicasts) per stage
      const int t0 = wid;
      int pre = 0, tm0 = 0, tn0 = 0;
      if (t0 < p.nwork) {
        int pm0;
        work_coords(p, t0, pm0, tn0);
        tm0 = CL * pm0 + (int)rank;
        pre = min(C::NST, p.ks);
        for (int kb = 0; kb < pre; ++kb) {               // W tiles first: independent of the previous kernel
          mbar_expect_tx(bar0 + 8 * kb, C::STAGE);
          const uint32_t dst = sbase + kb * C::STAGE + C::AB + rank * BH * 128;
          if (CL == 2) tma_2d_mc(dst, &bmap, kb * 64, tn0 * BN + (int)rank * BH, bar0 + 8 * kb, (uint16_t)3);
          else tma_2d(dst, &bmap, kb * 64, tn0 * BN, bar0 + 8 * kb);
        }
      }
      if (p.pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int kb = 0; kb < pre; ++kb) tma_2d(sbase + kb * C::STAGE, &amap, kb * 64, tm0 * BM, bar0 + 8 * kb);
      int s = pre % C::NST;
      uint32_t ph = pre == C::NST ? 1u : 0u;
      bool first = true;
#pragma unroll 1
      for (int t = t0; t < p.nwork; t += nwid) {
        int pm, tn;
        work_coords(p, t, pm, tn);
        const int tm = CL * pm + (int)rank;
#pragma unroll 1
        for (int kb = first ? pre : 0; kb < p.ks; ++kb) {
          mbar_wait(bar0 + 8 * (C::NST + s), ph ^ 1u);
          const uint32_t st = sbase + s * C::STAGE;
          mbar_expect_tx(bar0 + 8 * s, C::STAGE);
          tma_2d(st, &amap, kb * 64, tm * BM, bar0 + 8 * s);
          const uint32_t dst = st + C::AB + rank * BH * 128;
          if (CL == 2) tma_2d_mc(dst, &bmap, kb * 64, tn * BN + (int)rank * BH, bar0 + 8 * s, (uint16_t)3);
          else tma_2d(dst, &bmap, kb * 64, tn * BN, bar0 + 8 * s);
          if (++s == C::NST) { s = 0; ph ^= 1u; }
        }
        first = false;
      }
      if (p.pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
    const int cw = wg - 1;
    const int lt = tid & 127, lane = tid & 31;
    const uint32_t stg = stg0 + cw * C::SUBS * 8192;
    bool pending = false;
    int s = 0;
    uint32_t ph = 0;
    float acc[BN / 2];
#pragma unroll
    for (int i = 0; i < BN / 2; ++i) acc[i] = 0.f;
    int pmN = 0, tnN = 0;
    if (wid < p.nwork) work_coords(p, wid, pmN, tnN);
#pragma unroll 1
    for (int t = wid; t < p.nwork; t += nwid) {
      const int pm = pmN, tn = tnN;
      const int tm = CL * pm + (int)rank;
      int prev = -1;
#pragma unroll 1
      for (int kb = 0; kb < p.ks; ++kb) {
        mbar_wait(bar0 + 8 * s, ph);
        {
          const uint32_t st = sbase + s * C::STAGE;
          const uint64_t da = make_desc(st + cw * 8192);
          const uint64_t db = make_desc(st + C::AB);
          wg_fence();
#pragma unroll
          for (int j = 0; j < 4; ++j) wgmma_ss<BN>(acc, da + 2 * j, db + 2 * j, (kb | j) ? 1u : 0u);
          wg_commit();
          wg_wait<1>();
          if (prev >= 0 && lane == 0) {
            mbar_arrive(bar0 + 8 * (C::NST + prev));
            if (CL == 2) mbar_arrive_peer(bar0 + 8 * (C::NST + prev), rank ^ 1u);
          }
        }
        prev = s;
        if (++s == C::NST) { s = 0; ph ^= 1u; }
      }
      {
        work_coords(p, min(t + nwid, p.nwork - 1), pmN, tnN);   // next item, under the last k-block's wgmma
        asm volatile("" :: "r"(pmN), "r"(tnN));   // cpm_dense ept5 pin: computed before the wait
        if (EPI == 1) {   // cpm_dense ept6: staging-free wait + WG barrier under the in-flight last wgmma group
          if (lt == 0 && pending) bulk_wait_read0();
          bar_wg(1 + cw);
        }
        wg_wait<0>();
        if (lane == 0) {
          mbar_arrive(bar0 + 8 * (C::NST + prev));
          if (CL == 2) mbar_arrive_peer(bar0 + 8 * (C::NST + prev), rank ^ 1u);
        }
      }
      if (EPI >= 1) epi_tma<BN, C::SUBS, EPI == 1, FOLD>(p, acc, tm, tn, cw, lt, stg, &ymap, pending);
      else epi_direct<BN>(p, acc, tm, tn, cw, lt);
    }
    if (EPI >= 1 && lt == 0 && pending) bulk_wait0();
  }
  if (CL == 2) {
    __syncwarp();
    cluster_sync_all();
  }
}

template __global__ void gemm_k<256, 1, 1, true>(const GP, const __grid_constant__ CUtensorMap, const __grid_constant__ CUtensorMap, const __grid_constant__ CUtensorMap);

}  // namespace pfg3fold16

static bool g_attr_set[64] = {false};

namespace pfg3fold16 {
template <int BN, int EPI, int CL, bool FOLD>
static void launch(const GP& p, const CUtensorMap& am, const CUtensorMap& bm, const CUtensorMap& ym, int grid,
                   cudaStream_t st, int slot) {
  using C = Cfg<BN, EPI, CL>;
  if (!g_attr_set[slot]) {
    cudaFuncSetAttribute(gemm_k<BN, EPI, CL, FOLD>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
    if (CL == 2) cudaFuncSetAttribute(gemm_k<BN, EPI, CL, FOLD>, cudaFuncAttributeNonPortableClusterSizeAllowed, 0);
    g_attr_set[slot] = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(NTH);
  cfg.dynamicSmemBytes = C::SMEM;
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  int na = 0;
  if (CL == 2) {
    at[na].id = cudaLaunchAttributeClusterDimension;
    at[na].val.clusterDim.x = 2;
    at[na].val.clusterDim.y = 1;
    at[na].val.clusterDim.z = 1;
    ++na;
  }
  if (p.pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
  }
  cfg.attrs = at;
  cfg.numAttrs = na;
  cudaError_t e = cudaLaunchKernelEx(&cfg, gemm_k<BN, EPI, CL, FOLD>, p, am, bm, ym);
  TORCH_CHECK(e == cudaSuccess, "pfg3fold16 gemm launch failed: ", cudaGetErrorString(e));
}

static CUtensorMap make_map(const void* base, uint64_t rows, uint64_t cols, uint64_t ld, int box_cols, int box_rows) {
  static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&enc, cudaEnableDefault, &q);
    TORCH_CHECK(enc != nullptr, "cuTensorMapEncodeTiled unavailable");
  }
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)ld * 2};
  cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = enc(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, estr,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed");
  return m;
}
}  // namespace pfg3fold16


namespace pfg3fold16 {
// per padded position: r = rsqrt(sum of the 16 tile partials of its token / 4096 + 1e-5) (fixed order); pads 0
__global__ void __launch_bounds__(256) xsfold_k(const float* __restrict__ ss, const int* __restrict__ rows, int npos,
                                                int T, float* __restrict__ xs) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= npos) return;
  const int t = rows[i];
  float r = 0.f;
  if (t >= 0 && t < T) {
    const float4* q = (const float4*)(ss + (size_t)t * 16);   // v2: token-major [T][16], 64 contiguous bytes
    const float4 a = __ldg(q), b = __ldg(q + 1), c = __ldg(q + 2), d = __ldg(q + 3);
    float s = 0.f;   // the same fixed order as v1: tile partials 0 .. 15
    s += a.x; s += a.y; s += a.z; s += a.w; s += b.x; s += b.y; s += b.z; s += b.w;
    s += c.x; s += c.y; s += c.z; s += c.w; s += d.x; s += d.y; s += d.z; s += d.w;
    r = rsqrtf(s * (1.f / 4096.f) + 1e-5f);
  }
  xs[i] = r;
}
}  // namespace pfg3fold16

// x (bf16 [M, 8192]) @ w (bf16 [4096, 8192])^T -> y (bf16 [M, 4096], row stride y.stride(0)) = BF16(BF16(p) * colw),
// ss (fp32 [M, 16], token-major) = per-row partial sums of squares of BF16(p) over each 256-column tile. bn 256,
// epi 1, cl 1.
void gemmfold(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor ss, torch::Tensor colw, int64_t grid,
              int64_t gm) {
  TORCH_CHECK(x.dtype() == torch::kBFloat16 && w.dtype() == torch::kBFloat16 && y.dtype() == torch::kBFloat16);
  TORCH_CHECK(ss.dtype() == torch::kFloat32 && colw.dtype() == torch::kFloat32 && ss.is_contiguous() && colw.is_contiguous());
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && y.stride(1) == 1, "layout");
  const int64_t M = x.size(0), K = x.size(1), N = w.size(0);
  TORCH_CHECK(w.size(1) == K && K % 64 == 0 && N % 256 == 0 && y.size(0) == M && y.size(1) >= N, "shape");
  TORCH_CHECK(colw.numel() == N && ss.numel() == (N / 256) * M, "fold buffers");
  pfg3fold16::GP p;
  p.M = (int)M;
  p.N = (int)N;
  p.ks = (int)(K / 64);
  p.ntm = (int)((M + 127) / 128);
  p.ntn = (int)(N / 256);
  p.npm = p.ntm;
  p.nwork = p.npm * p.ntn;
  p.gm = (int)gm;
  p.ldo = (int)y.stride(0);
  p.pdl = 0;
  p.out = (__nv_bfloat16*)y.data_ptr();
  p.ss = ss.data_ptr<float>();
  p.colw = colw.data_ptr<float>();
  const CUtensorMap am = pfg3fold16::make_map(x.data_ptr(), M, K, K, 64, 128);
  const CUtensorMap bm = pfg3fold16::make_map(w.data_ptr(), N, K, K, 64, 256);
  const CUtensorMap ym = pfg3fold16::make_map(y.data_ptr(), M, N, y.stride(0), 64, 64);
  auto st = at::cuda::getCurrentCUDAStream();
  const int g = (int)std::min<int64_t>(grid, p.nwork);
  pfg3fold16::launch<256, 1, 1, true>(p, am, bm, ym, g, st, 0);
}

void xsfold(torch::Tensor ss, torch::Tensor rows, torch::Tensor xs, int64_t T) {
  TORCH_CHECK(ss.dtype() == torch::kFloat32 && rows.dtype() == torch::kInt32 && xs.dtype() == torch::kFloat32);
  TORCH_CHECK(ss.numel() == 16 * T && xs.numel() == rows.numel(), "xsfold shapes");
  const int n = (int)rows.numel();
  pfg3fold16::xsfold_k<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      ss.data_ptr<float>(), rows.data_ptr<int>(), n, (int)T, xs.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
'''
_g16_EXT = None


def _g16_src():
    return _G16_SRC.replace("#define G16_SR 0\n", "#define G16_SR 1\n", 1) if G16_SR else _G16_SRC


def _g16_ext():
    global _g16_EXT
    if _g16_EXT is None:
        src = _g16_src()
        h = hashlib.sha256(src.encode()).hexdigest()[:16]
        _g16_EXT = load_inline(  # noqa: F821
            name="okc_g16_fold_" + h,
            cpp_sources=("void gemmfold(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor ss, "
                         "torch::Tensor colw, int64_t grid, int64_t gm);\n"
                         "void xsfold(torch::Tensor ss, torch::Tensor rows, torch::Tensor xs, int64_t T);\n"),
            cuda_sources=src, functions=["gemmfold", "xsfold"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"],
            extra_cflags=["-O3", "-std=c++20"], verbose=False)
    return _g16_EXT


g16 = types.SimpleNamespace(fold_ext=_g16_ext)  # noqa: F821   (precompile: builders list *_ext attributes)

_g16_prev_front = STAGES["ffn_front"]  # noqa: F821
_g16_prev_moe = STAGES["moe"]  # noqa: F821


def _g16_stage_ffn_front(h, data, st):
    T = h.shape[0]
    mode = G16_MODE if (T == G16_T and st.get("g16_ok")) else "off"
    if mode == "off":
        return _g16_prev_front(h, data, st)
    dev = h.device
    fs = _front_state(st)  # noqa: F821
    ext = front_ext()  # noqa: F821
    ids = torch.empty((T, 8), dtype=torch.int32, device=dev)  # noqa: F821
    tw = torch.empty((T, 8), dtype=torch.float32, device=dev)  # noqa: F821
    rb = pf_moe.alloc_route(T, dev)  # noqa: F821
    assert rb["kind"] == 6
    rb["xz"] = torch.empty((T + 128, 4096), dtype=torch.bfloat16, device=dev)  # noqa: F821  (pz0 zero-tailed buffer)
    ls = data["local_start"]
    if ls.dtype != torch.int32:  # noqa: F821
        ls = ls.to(torch.int32)  # noqa: F821
    Lc, NS = _pf3y_router_parts(h, fs)  # noqa: F821
    main = torch.cuda.current_stream()  # noqa: F821
    side = fs["side"]
    if side.cuda_stream == main.cuda_stream:
        side = fs["side_alt"]
    assert side.cuda_stream != main.cuda_stream
    side.wait_stream(main)
    nsm = fs["nsm"] - DG_FREE_SMS  # noqa: F821
    x = rb["xz"][:T]   # captured first: the pooler takes #SMs - 4, the routing runs on the other 4
    ss = torch.empty((T, 16), dtype=torch.float32, device=dev)  # noqa: F821   (token-major)
    _g16_ext().gemmfold(h, fs["pooler"], x, ss, fs["w_pre_expert"], nsm, G16_GM)
    with torch.cuda.stream(side):  # noqa: F821
        rb["xz"][T:].zero_()
        ext.routing_rx(Lc[0, :, :256], Lc[0, :, 256:], fs["router_bias"], ids, tw, NS, Lc.stride(0))
        pf_moe.route_into(ids, ls, rb)  # noqa: F821
    main.wait_stream(side)
    xs = torch.empty((rb["rows"].shape[0],), dtype=torch.float32, device=dev)  # noqa: F821
    _g16_ext().xsfold(ss, rb["rows"], xs, T)
    rb["zrow"] = T   # pz0: kind6 wide pads read the zero rows T .. T + 127
    rb["g16_xs"] = xs
    return x, tw, ids, rb


def _g16_stage_moe(x, rb, tw, st):
    xs = rb.get("g16_xs") if isinstance(rb, dict) else None
    if xs is not None:
        return pf_moe.experts(x, rb, tw, st["pf"], xscale=xs)  # noqa: F821
    return _g16_prev_moe(x, rb, tw, st)


def _g16_check(st, dev):
    """prepare-time exactness check of the fold pooler (synthetic inputs, outside capture): x == BF16(BF16(p) * w)
    against pf_gemm's own bn 256 GEMM with the same raster (same FP32 sums), and the row sums of squares."""
    fs = st["front"]
    g = torch.Generator(device=dev).manual_seed(1601)  # noqa: F821
    h = (torch.randn((2048, 8192), generator=g, device=dev) * 0.5).to(torch.bfloat16)  # noqa: F821
    w = fs["w_pre_expert"]
    p = pf_gemm.gemm(h, fs["pooler"], bn=256, epi=1, cl=1, grid=fs["nsm"] - DG_FREE_SMS, gm=G16_GM)  # noqa: F821
    x = torch.empty_like(p)  # noqa: F821
    ss = torch.empty((2048, 16), dtype=torch.float32, device=dev)  # noqa: F821
    _g16_ext().gemmfold(h, fs["pooler"], x, ss, w, fs["nsm"] - DG_FREE_SMS, G16_GM)
    pf = p.float()
    if G16_SR:   # p_fp32 is not observable: x within one BF16 rounding of BF16(p) * w, sums within 1e-2 (BF16 p)
        xr = (pf * w)
        ok = bool(((x.float() - xr).abs() <= 2 ** -7 * xr.abs() + 1e-30).all())
        tol = 1e-2
    else:
        ok = bool(torch.equal(x, (pf * w).to(torch.bfloat16)))  # noqa: F821
        tol = 1e-5
    ref = pf.pow(2).view(2048, 16, 256).sum(-1)   # v2: token-major [T][16]
    ok = ok and bool(((ss - ref).abs() <= tol * ref.abs() + 1e-6).all())
    rows = torch.arange(-8, 2048 + 8, device=dev, dtype=torch.int32)  # noqa: F821
    xs = torch.empty((rows.numel(),), dtype=torch.float32, device=dev)  # noqa: F821
    _g16_ext().xsfold(ss, rows, xs, 2048)
    rr = torch.rsqrt(ss.sum(1) / 4096 + 1e-5)  # noqa: F821
    ok = ok and bool(((xs[8:-8] - rr).abs() <= 1e-6 * rr).all()) and bool((xs[:8] == 0).all() and (xs[-8:] == 0).all())
    torch.cuda.synchronize()  # noqa: F821
    return ok


_g16_prev_prepare = prepare  # noqa: F821


def prepare(weights):
    st = _g16_prev_prepare(weights)
    st["g16_ok"] = False
    if G16_MODE != "off":
        dev = weights["pooler"].device
        try:
            _g16_ext()
            st["g16_ok"] = _g16_check(st, dev)
        except Exception:  # noqa: BLE001
            st["g16_ok"] = False
    return st


STAGES["ffn_front"] = _g16_stage_ffn_front  # noqa: F821
STAGES["moe"] = _g16_stage_moe  # noqa: F821

# Both side-stream choices are created during preparation.
# GPU math is unchanged; selecting a distinct side stream restores the intended fork.
