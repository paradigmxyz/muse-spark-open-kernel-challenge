# okc: problem=muse_decode_layer
"""One Muse Spark Open decoder layer on one H200 (TP8/EP8, communication as the identity).

Kernels, in order (all hand-written; three of them come from this team's component problems):
  qkv_gate projection      muse_bf16_proj kernels (lossless 12-bit weights; GEMV / mma.sync / wgmma by token count)
  attention                muse_attention_decode kernels: QK-norm, RoPE, FP8 cache write, split-KV FP8 attention,
                           merge, rmsnorm(attn) * sigmoid(gate)
  o projection             muse_bf16_proj
  post-attention boundary  glue boundary_kernel: rms post-norm, residual gate, pre-FFN norm (FP32 stream, BF16 h)
  pooler, router           muse_bf16_proj (router: FP32 weight as a lossless BF16 hi + lo pair, FP32 accumulation)
  routing + pre-expert norm  glue route_norm_kernel: sigmoid, biased top-8, renormalized weights; rmsnorm(p)*(1+w)
  experts                  muse_moe_w4a16 kernels (NVFP4 dequant in registers + mma.sync, post-expert norm, combine)
  unpooler                 muse_bf16_proj (up to 8 tokens: this GPU's 1024-row slice; zeros elsewhere)
  post-FFN boundary        glue boundary_kernel (reads only the slice's columns up to 8 tokens)
"""

from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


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
    unpooler: torch.Tensor            # bfloat16 [8192, 4096]; up to 8 tokens only rows 0-1023 (this GPU's slice)
    post_ffn_norm: torch.Tensor       # bfloat16 [8192] (applied as 1 + w, before normalizing)
    ffn_residual_gate: torch.Tensor   # bfloat16 [8192]
    next_pre_attn_norm: torch.Tensor  # bfloat16 [8192], the next layer's input norm (applied as 1 + w)


HIDDEN = 8192
D_EXPERT = 4096
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
RESIDUAL_TEMPERATURE = 0.3

GLUE_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cooperative_groups.h>

#define DEVI __device__ __forceinline__

template <int NT>
DEVI float block_sum(float v, float* red) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  float t = (l < NT / 32) ? red[l] : 0.f;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
  return t;
}

// sum of 4 values over the block (one barrier pair)
template <int NT>
DEVI float4 block_sum4(float4 v, float4* red) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v.x += __shfl_xor_sync(0xffffffffu, v.x, o); v.y += __shfl_xor_sync(0xffffffffu, v.y, o);
    v.z += __shfl_xor_sync(0xffffffffu, v.z, o); v.w += __shfl_xor_sync(0xffffffffu, v.w, o);
  }
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  if (l == 0) red[w] = v;
  __syncthreads();
  float4 t = (l < NT / 32) ? red[l] : make_float4(0.f, 0.f, 0.f, 0.f);
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    t.x += __shfl_xor_sync(0xffffffffu, t.x, o); t.y += __shfl_xor_sync(0xffffffffu, t.y, o);
    t.z += __shfl_xor_sync(0xffffffffu, t.z, o); t.w += __shfl_xor_sync(0xffffffffu, t.w, o);
  }
  return t;
}

DEVI void bf16x8_to_f(const uint4 u, float* f) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
  #pragma unroll
  for (int i = 0; i < 4; ++i) { float2 t = __bfloat1622float2(p[i]); f[2 * i] = t.x; f[2 * i + 1] = t.y; }
}
DEVI uint4 f_to_bf16x8(const float* f) {
  uint4 u; __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&u);
  #pragma unroll
  for (int i = 0; i < 4; ++i) p[i] = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
  return u;
}

// One CTA (1024 threads x 8 elements) per token row of 8192.
// stream_out = alpha * stream + beta * rms(branch * bgain, eps_post);  h = rms(stream_out) * hgain  (bf16)
// branch: bf16 [T, NB] (columns >= NB are zero), bgain may be null (1).
__global__ void __launch_bounds__(1024) boundary_kernel(
    const float* __restrict__ stream, const __nv_bfloat16* __restrict__ branch, int NB,
    const float* __restrict__ bgain, const float* __restrict__ alpha, const float* __restrict__ beta,
    const float* __restrict__ hgain, float* __restrict__ stream_out, __nv_bfloat16* __restrict__ h_out,
    float* __restrict__ zb, int nz) {
  __shared__ float red[32];
  const int t = blockIdx.x;
  if (zb != nullptr && t == 0) for (int i = threadIdx.x; i < nz; i += blockDim.x) zb[i] = 0.f;
  const int c0 = threadIdx.x * 8;
  // weights first (independent of the previous kernel): their cold-miss latency overlaps its tail
  const float4 a0 = __ldg(reinterpret_cast<const float4*>(alpha + c0)), a1 = __ldg(reinterpret_cast<const float4*>(alpha + c0 + 4));
  const float4 e0 = __ldg(reinterpret_cast<const float4*>(beta + c0)), e1 = __ldg(reinterpret_cast<const float4*>(beta + c0 + 4));
  const float4 g0 = __ldg(reinterpret_cast<const float4*>(hgain + c0)), g1 = __ldg(reinterpret_cast<const float4*>(hgain + c0 + 4));
  float4 q0 = make_float4(1.f, 1.f, 1.f, 1.f), q1 = q0;
  if (bgain && c0 < NB) { q0 = __ldg(reinterpret_cast<const float4*>(bgain + c0)); q1 = __ldg(reinterpret_cast<const float4*>(bgain + c0 + 4)); }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  float b[8];
  uint4 u = make_uint4(0u, 0u, 0u, 0u);
  if (c0 < NB) u = __ldcg(reinterpret_cast<const uint4*>(branch + (size_t)t * NB + c0));
  const float4 s0 = __ldcg(reinterpret_cast<const float4*>(stream + (size_t)t * 8192 + c0));
  const float4 s1 = __ldcg(reinterpret_cast<const float4*>(stream + (size_t)t * 8192 + c0 + 4));
  bf16x8_to_f(u, b);
  b[0] *= q0.x; b[1] *= q0.y; b[2] *= q0.z; b[3] *= q0.w; b[4] *= q1.x; b[5] *= q1.y; b[6] *= q1.z; b[7] *= q1.w;
  float ss = 0.f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) ss += b[i] * b[i];
  ss = block_sum<1024>(ss, red);
  const float rb = rsqrtf(ss * (1.f / 8192.f) + 1e-8f);
  const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
  const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  const float ev[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
  float o[8];
  float s2 = 0.f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) { o[i] = av[i] * sv[i] + ev[i] * (b[i] * rb); s2 += o[i] * o[i]; }
  float4* so = reinterpret_cast<float4*>(stream_out + (size_t)t * 8192 + c0);
  so[0] = make_float4(o[0], o[1], o[2], o[3]);
  so[1] = make_float4(o[4], o[5], o[6], o[7]);
  s2 = block_sum<1024>(s2, red);
  const float rs = rsqrtf(s2 * (1.f / 8192.f) + 1e-5f);
  const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
  float hv[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) hv[i] = o[i] * rs * gv[i];
  *reinterpret_cast<uint4*>(h_out + (size_t)t * 8192 + c0) = f_to_bf16x8(hv);
}

// R rows per CTA, concurrent (T > 132: one wave, weights loaded once per CTA)
template <int R>
__global__ void __launch_bounds__(1024) bnd_rk(
    const float* __restrict__ stream, const __nv_bfloat16* __restrict__ branch, int NB,
    const float* __restrict__ bgain, const float* __restrict__ alpha, const float* __restrict__ beta,
    const float* __restrict__ hgain, float* __restrict__ stream_out, __nv_bfloat16* __restrict__ h_out, float* __restrict__ zb, int nz) {
  __shared__ float4 red4[32];
  if (zb != nullptr && blockIdx.x == 0) for (int i = threadIdx.x; i < nz; i += blockDim.x) zb[i] = 0.f;
  const int c0 = threadIdx.x * 8;
  const float4 a0 = __ldg(reinterpret_cast<const float4*>(alpha + c0)), a1 = __ldg(reinterpret_cast<const float4*>(alpha + c0 + 4));
  const float4 e0 = __ldg(reinterpret_cast<const float4*>(beta + c0)), e1 = __ldg(reinterpret_cast<const float4*>(beta + c0 + 4));
  const float4 g0 = __ldg(reinterpret_cast<const float4*>(hgain + c0)), g1 = __ldg(reinterpret_cast<const float4*>(hgain + c0 + 4));
  float4 q0 = make_float4(1.f, 1.f, 1.f, 1.f), q1 = q0;
  if (bgain && c0 < NB) { q0 = __ldg(reinterpret_cast<const float4*>(bgain + c0)); q1 = __ldg(reinterpret_cast<const float4*>(bgain + c0 + 4)); }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  const float ev[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
  const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
  const float qv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
  uint4 u[R]; float4 s0[R], s1[R];
  #pragma unroll
  for (int r = 0; r < R; r++) {
    const int t = blockIdx.x * R + r;
    u[r] = make_uint4(0u, 0u, 0u, 0u);
    if (c0 < NB) u[r] = __ldcg(reinterpret_cast<const uint4*>(branch + (size_t)t * NB + c0));
    s0[r] = __ldcg(reinterpret_cast<const float4*>(stream + (size_t)t * 8192 + c0));
    s1[r] = __ldcg(reinterpret_cast<const float4*>(stream + (size_t)t * 8192 + c0 + 4));
  }
  float b[R][8]; float ssr[4] = {0.f, 0.f, 0.f, 0.f};
  #pragma unroll
  for (int r = 0; r < R; r++) {
    bf16x8_to_f(u[r], b[r]);
    #pragma unroll
    for (int i = 0; i < 8; ++i) { b[r][i] *= qv[i]; ssr[r] += b[r][i] * b[r][i]; }
  }
  float4 t4 = block_sum4<1024>(make_float4(ssr[0], ssr[1], ssr[2], ssr[3]), red4);
  const float ss4[4] = {t4.x, t4.y, t4.z, t4.w};
  float o[R][8]; float s2r[4] = {0.f, 0.f, 0.f, 0.f};
  #pragma unroll
  for (int r = 0; r < R; r++) {
    const int t = blockIdx.x * R + r;
    const float rb = rsqrtf(ss4[r] * (1.f / 8192.f) + 1e-8f);
    const float sv[8] = {s0[r].x, s0[r].y, s0[r].z, s0[r].w, s1[r].x, s1[r].y, s1[r].z, s1[r].w};
    #pragma unroll
    for (int i = 0; i < 8; ++i) { o[r][i] = av[i] * sv[i] + ev[i] * (b[r][i] * rb); s2r[r] += o[r][i] * o[r][i]; }
    float4* so = reinterpret_cast<float4*>(stream_out + (size_t)t * 8192 + c0);
    so[0] = make_float4(o[r][0], o[r][1], o[r][2], o[r][3]);
    so[1] = make_float4(o[r][4], o[r][5], o[r][6], o[r][7]);
  }
  __syncthreads();
  t4 = block_sum4<1024>(make_float4(s2r[0], s2r[1], s2r[2], s2r[3]), red4);
  const float s24[4] = {t4.x, t4.y, t4.z, t4.w};
  #pragma unroll
  for (int r = 0; r < R; r++) {
    const int t = blockIdx.x * R + r;
    const float rs = rsqrtf(s24[r] * (1.f / 8192.f) + 1e-5f);
    float hv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) hv[i] = o[r][i] * rs * gv[i];
    *reinterpret_cast<uint4*>(h_out + (size_t)t * 8192 + c0) = f_to_bf16x8(hv);
  }
}

// Cluster of 8 CTAs (128 threads x 8 elements) per token row of 8192; row reductions through DSMEM.
__global__ void __launch_bounds__(128) boundary_cl_kernel(
    const float* __restrict__ stream, const __nv_bfloat16* __restrict__ branch, int NB,
    const float* __restrict__ bgain, const float* __restrict__ alpha, const float* __restrict__ beta,
    const float* __restrict__ hgain, float* __restrict__ stream_out, __nv_bfloat16* __restrict__ h_out,
    float* __restrict__ zb, int nz) {
  namespace cgr = cooperative_groups;
  cgr::cluster_group cl = cgr::this_cluster();
  __shared__ float4 part[8], red[4];
  const int rank = (int)cl.block_rank();
  const int t = blockIdx.x >> 3;
  if (zb != nullptr && blockIdx.x == 0) for (int i = threadIdx.x; i < nz; i += blockDim.x) zb[i] = 0.f;
  const int c0 = rank * 1024 + threadIdx.x * 8;
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  const float4 a0 = __ldg(reinterpret_cast<const float4*>(alpha + c0)), a1 = __ldg(reinterpret_cast<const float4*>(alpha + c0 + 4));
  const float4 e0 = __ldg(reinterpret_cast<const float4*>(beta + c0)), e1 = __ldg(reinterpret_cast<const float4*>(beta + c0 + 4));
  const float4 g0 = __ldg(reinterpret_cast<const float4*>(hgain + c0)), g1 = __ldg(reinterpret_cast<const float4*>(hgain + c0 + 4));
  float4 q0 = make_float4(1.f, 1.f, 1.f, 1.f), q1 = q0;
  if (bgain && c0 < NB) { q0 = __ldg(reinterpret_cast<const float4*>(bgain + c0)); q1 = __ldg(reinterpret_cast<const float4*>(bgain + c0 + 4)); }
  const float4 s0 = __ldcg(reinterpret_cast<const float4*>(stream + (size_t)t * 8192 + c0));
  const float4 s1 = __ldcg(reinterpret_cast<const float4*>(stream + (size_t)t * 8192 + c0 + 4));
  const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
  const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  const float ev[8] = {e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
  float as[8], sA = 0.f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) { as[i] = av[i] * sv[i]; sA += as[i] * as[i]; }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  float b[8];
  uint4 u = make_uint4(0u, 0u, 0u, 0u);
  if (c0 < NB) u = __ldcg(reinterpret_cast<const uint4*>(branch + (size_t)t * NB + c0));
  bf16x8_to_f(u, b);
  b[0] *= q0.x; b[1] *= q0.y; b[2] *= q0.z; b[3] *= q0.w; b[4] *= q1.x; b[5] *= q1.y; b[6] *= q1.z; b[7] *= q1.w;
  float4 r = make_float4(0.f, 0.f, 0.f, sA);
  #pragma unroll
  for (int i = 0; i < 8; ++i) { const float eb = ev[i] * b[i]; r.x += b[i] * b[i]; r.y += as[i] * eb; r.z += eb * eb; }
  #pragma unroll
  for (int o_ = 16; o_ > 0; o_ >>= 1) {
    r.x += __shfl_xor_sync(0xffffffffu, r.x, o_); r.y += __shfl_xor_sync(0xffffffffu, r.y, o_);
    r.z += __shfl_xor_sync(0xffffffffu, r.z, o_); r.w += __shfl_xor_sync(0xffffffffu, r.w, o_);
  }
  if (l == 0) red[w] = r;
  __syncthreads();
  if (threadIdx.x < 8) {
    const float4 v = make_float4(red[0].x + red[1].x + red[2].x + red[3].x, red[0].y + red[1].y + red[2].y + red[3].y,
                                 red[0].z + red[1].z + red[2].z + red[3].z, red[0].w + red[1].w + red[2].w + red[3].w);
    *cl.map_shared_rank(&part[rank], threadIdx.x) = v;
  }
  cl.sync();
  float4 tt = make_float4(0.f, 0.f, 0.f, 0.f);
  #pragma unroll
  for (int i = 0; i < 8; ++i) { tt.x += part[i].x; tt.y += part[i].y; tt.z += part[i].z; tt.w += part[i].w; }
  const float rb = rsqrtf(tt.x * (1.f / 8192.f) + 1e-8f);
  const float s2 = fmaxf(tt.w + rb * (2.f * tt.y + rb * tt.z), 0.f);
  const float rs = rsqrtf(s2 * (1.f / 8192.f) + 1e-5f);
  float o[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = as[i] + ev[i] * (b[i] * rb);
  float4* so = reinterpret_cast<float4*>(stream_out + (size_t)t * 8192 + c0);
  so[0] = make_float4(o[0], o[1], o[2], o[3]);
  so[1] = make_float4(o[4], o[5], o[6], o[7]);
  const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
  float hv[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) hv[i] = o[i] * rs * gv[i];
  *reinterpret_cast<uint4*>(h_out + (size_t)t * 8192 + c0) = f_to_bf16x8(hv);
}

// Routing + pre-expert norm. Blocks [0, T): pre-expert rmsnorm of row t of p (4096) with gain;
// blocks [T, T + ceil(T/4)): 4 warps, one token each: sigmoid scores, biased top-8, renormalized weights.
__global__ void __launch_bounds__(512) route_norm_kernel(
    const __nv_bfloat16* __restrict__ p, const float* __restrict__ pgain, __nv_bfloat16* __restrict__ x_out,
    const float* __restrict__ logits, const float* __restrict__ bias, const int* __restrict__ local_start,
    int* __restrict__ ids_out, int* __restrict__ lids_out, float* __restrict__ w_out, int T, int TN) {
  __shared__ float red[32];
  if ((int)blockIdx.x < TN) {
    const int t = blockIdx.x, c0 = threadIdx.x * 8;
    const float4 g0 = __ldg(reinterpret_cast<const float4*>(pgain + c0)), g1 = __ldg(reinterpret_cast<const float4*>(pgain + c0 + 4));
    asm volatile("griddepcontrol.wait;" ::: "memory");
    float v[8];
    bf16x8_to_f(__ldcg(reinterpret_cast<const uint4*>(p + (size_t)t * 4096 + c0)), v);
    float ss = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ss += v[i] * v[i];
    ss = block_sum<512>(ss, red);
    const float r = rsqrtf(ss * (1.f / 4096.f) + 1e-5f);
    const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = v[i] * r * gv[i];
    *reinterpret_cast<uint4*>(x_out + (size_t)t * 4096 + c0) = f_to_bf16x8(v);
  } else {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t = ((int)blockIdx.x - TN) * 16 + warp;
    const int ls = __ldg(local_start);
    float bsv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) bsv[i] = __ldg(bias + lane + 32 * i);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (t >= T) return;
    float lgv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) lgv[i] = __ldcg(logits + (size_t)t * 256 + lane + 32 * i);
    float sc[8], bs[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      sc[i] = 1.f / (1.f + __expf(-lgv[i] * 0.1767766952966369f));
      bs[i] = sc[i] + bsv[i];
    }
    float wsel = 0.f; int esel = 0; float tot = 0.f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      float bv = bs[0]; int bi = 0;
      #pragma unroll
      for (int i = 1; i < 8; ++i) if (bs[i] > bv) { bv = bs[i]; bi = i; }
      // pack (value, expert) so one max-reduction finds the arg-max: value bits are monotone for value > 0
      // biased scores can be negative (bias), so shift by +4 (sigmoid in (0,1), |bias| << 4)
      const unsigned key = __float_as_uint(bv + 4.f);
      unsigned long long kk = ((unsigned long long)key << 32) | (unsigned)(255 - (lane + 32 * bi));
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const unsigned long long ok = __shfl_xor_sync(0xffffffffu, kk, o);
        kk = ok > kk ? ok : kk;
      }
      const int be = 255 - (int)(kk & 0xffffffffu);
      const float bsc = __shfl_sync(0xffffffffu, (be >> 5) == 0 ? sc[0] : 0.f, be & 31);
      float mysc = 0.f;
      #pragma unroll
      for (int i = 0; i < 8; ++i) if (i == (be >> 5)) mysc = sc[i];
      const float scb = __shfl_sync(0xffffffffu, mysc, be & 31);
      (void)bsc;
      if ((be & 31) == lane) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) if (i == (be >> 5)) bs[i] = -1e30f;
      }
      tot += scb;
      if (lane == k) { wsel = scb; esel = be; }
    }
    if (lane < 8) {
      ids_out[t * 8 + lane] = esel;
      lids_out[t * 8 + lane] = (esel - ls) & 255;
      w_out[t * 8 + lane] = wsel / (tot + 1e-15f);
    }
  }
  // the MoE GEMM reads the routes before its griddepcontrol.wait: make them visible before the trigger
  __threadfence();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

struct PfArgs { const char* p[8]; long long n[8]; int cnt; };
// L2 prefetch of up to 8 byte ranges (64 KB bulk prefetches, spread over the grid's threads)
__global__ void l2_prefetch_kernel(PfArgs a) {
  const long long CH = 65536;
  const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x, nth = (long long)gridDim.x * blockDim.x;
  long long base = 0;
  for (int r = 0; r < a.cnt; ++r) {
    const long long nch = (a.n[r] + CH - 1) / CH;
    for (long long c = (tid - base % nth + nth) % nth; c < nch; c += nth) {
      const long long off = c * CH;
      long long sz = a.n[r] - off; if (sz > CH) sz = CH;
      sz &= ~15LL;
      if (sz > 0) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(a.p[r] + off), "r"((unsigned)sz) : "memory");
    }
    base += nch;
  }
}

void l2_prefetch(std::vector<torch::Tensor> ts) {
  PfArgs a = {};
  a.cnt = (int)std::min<size_t>(ts.size(), 8);
  for (int i = 0; i < a.cnt; ++i) { a.p[i] = (const char*)ts[i].data_ptr(); a.n[i] = ts[i].numel() * ts[i].element_size(); }
  l2_prefetch_kernel<<<8, 128, 0, at::cuda::getCurrentCUDAStream()>>>(a);
}

static void launch_pdl(const void* fn, dim3 grid, dim3 block, void** args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cudaLaunchKernelExC(&cfg, fn, args);
}

void boundary(torch::Tensor stream, torch::Tensor branch, c10::optional<torch::Tensor> bgain, torch::Tensor alpha,
              torch::Tensor beta, torch::Tensor hgain, torch::Tensor stream_out, torch::Tensor h_out,
              c10::optional<torch::Tensor> zbuf) {
  float* zb = zbuf.has_value() ? zbuf->data_ptr<float>() : nullptr;
  int nz = zbuf.has_value() ? (int)zbuf->numel() : 0;
  const int T = stream.size(0);
  const float* s = stream.data_ptr<float>();
  const __nv_bfloat16* b = (const __nv_bfloat16*)branch.data_ptr();
  int NB = branch.size(1);
  const float* bg = bgain.has_value() ? bgain->data_ptr<float>() : nullptr;
  const float* a = alpha.data_ptr<float>(); const float* be = beta.data_ptr<float>(); const float* hg = hgain.data_ptr<float>();
  float* so = stream_out.data_ptr<float>(); __nv_bfloat16* ho = (__nv_bfloat16*)h_out.data_ptr();
  void* args[] = {&s, &b, &NB, &bg, &a, &be, &hg, &so, &ho, &zb, &nz};
  // cluster-of-8 rows win at T = 1 and 17..32 (LOCAL A/B); 1-CTA rows elsewhere
  if (T > 132 && T % 2 == 0) { launch_pdl((const void*)bnd_rk<2>, dim3(T / 2), dim3(1024), args); return; }
  if (!(T == 1 || (T > 16 && T <= 32))) { launch_pdl((const void*)boundary_kernel, dim3(T), dim3(1024), args); return; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(T * 8); cfg.blockDim = dim3(128); cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = 8; attr[1].val.clusterDim.y = 1; attr[1].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = 2;
  cudaLaunchKernelExC(&cfg, (const void*)boundary_cl_kernel, args);
}

void route_norm(torch::Tensor p, torch::Tensor pgain, torch::Tensor x_out, torch::Tensor logits, torch::Tensor bias,
                torch::Tensor local_start, torch::Tensor ids, torch::Tensor lids, torch::Tensor w) {
  int T = p.size(0);
  const __nv_bfloat16* pp = (const __nv_bfloat16*)p.data_ptr(); const float* pg = pgain.data_ptr<float>();
  __nv_bfloat16* xo = (__nv_bfloat16*)x_out.data_ptr(); const float* lg = logits.data_ptr<float>();
  const float* bi = bias.data_ptr<float>(); const int* ls = local_start.data_ptr<int>();
  int* io = ids.data_ptr<int>(); int* lo = lids.data_ptr<int>(); float* wo = w.data_ptr<float>();
  int TN = T;
  void* args[] = {&pp, &pg, &xo, &lg, &bi, &ls, &io, &lo, &wo, &T, &TN};
  launch_pdl((const void*)route_norm_kernel, dim3(T + (T + 15) / 16), dim3(512), args);
}

// routing only (the pre-expert norm runs in the MoE's prep kernel)
void route(torch::Tensor logits, torch::Tensor bias, torch::Tensor local_start, torch::Tensor ids, torch::Tensor lids, torch::Tensor w) {
  int T = logits.size(0), TN = 0;
  const __nv_bfloat16* pp = nullptr; const float* pg = nullptr; __nv_bfloat16* xo = nullptr;
  const float* lg = logits.data_ptr<float>();
  const float* bi = bias.data_ptr<float>(); const int* ls = local_start.data_ptr<int>();
  int* io = ids.data_ptr<int>(); int* lo = lids.data_ptr<int>(); float* wo = w.data_ptr<float>();
  void* args[] = {&pp, &pg, &xo, &lg, &bi, &ls, &io, &lo, &wo, &T, &TN};
  launch_pdl((const void*)route_norm_kernel, dim3((T + 15) / 16), dim3(512), args);
}

// ---- C11 T=1 pooler GEMV (RW 8, NKB 8, WKS 4: 128 CTAs x (16 + 1) warps) ----
DEVI float c11_bl(uint32_t v) { return __uint_as_float(v << 16); }
DEVI float c11_bh(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }
DEVI float c11_dot8(uint4 w, uint4 x, float a) {
  a = fmaf(c11_bl(w.x), c11_bl(x.x), a); a = fmaf(c11_bh(w.x), c11_bh(x.x), a);
  a = fmaf(c11_bl(w.y), c11_bl(x.y), a); a = fmaf(c11_bh(w.y), c11_bh(x.y), a);
  a = fmaf(c11_bl(w.z), c11_bl(x.z), a); a = fmaf(c11_bh(w.z), c11_bh(x.z), a);
  a = fmaf(c11_bl(w.w), c11_bl(x.w), a); a = fmaf(c11_bh(w.w), c11_bh(x.w), a);
  return a;
}
DEVI uint4 c11_dec(uint2 lo, uint32_t cwv, uint32_t swv, int t, uint32_t B4) {
  const uint32_t c = cwv >> (4 * (t & 1)), s = swv >> (2 * (t & 3));
  const uint32_t H0 = ((s & 0x01010101u) << 7) | ((c & 0x03030303u) + B4);
  const uint32_t H1 = (((s >> 1) & 0x01010101u) << 7) | (((c >> 2) & 0x03030303u) + B4);
  uint4 r;
  r.x = __byte_perm(lo.x, H0, 0x5140); r.y = __byte_perm(lo.x, H0, 0x7362);
  r.z = __byte_perm(lo.y, H1, 0x5140); r.w = __byte_perm(lo.y, H1, 0x7362);
  return r;
}
template <int RW, int NKB, int WKS, int NEW>
__global__ void __launch_bounds__(512 + 32 * NEW, 1) c11_kernel(const uint2* __restrict__ lo, const uint32_t* __restrict__ cw,
    const uint32_t* __restrict__ sw, const uint32_t* __restrict__ ent, const int* __restrict__ roff,
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, uint32_t base) {
  const uint32_t B4 = base * 0x01010101u;
  constexpr int WR = 16 / WKS, R = WR * RW, IT = NKB * RW, PF = 8, KX = WKS * NKB * 256, P = 32 * NEW / R;
  static_assert(P >= 1, "escape threads");
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  __shared__ float s_corr[R * P];
  __shared__ float red[16][RW];
  if (w >= 16) {
    // escape warp, lane = CTA row: exact fp32 corrections (true - coded) * x of the row's out-of-window weights
    __shared__ __align__(16) __nv_bfloat16 s_x[KX];
    __shared__ __align__(16) uint32_t s_e[4608];
    const int c0 = roff[(size_t)blockIdx.x * R], c1 = roff[(size_t)blockIdx.x * R + R];
    const int ca = c0 & ~3, nv = min((c1 - ca + 3) >> 2, 4608 / 4);
    const uint32_t se = (uint32_t)__cvta_generic_to_shared(s_e), sx = (uint32_t)__cvta_generic_to_shared(s_x);
    for (int j = threadIdx.x - 512; j < nv; j += 32 * NEW)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(se + 16 * j), "l"(ent + ca + 4 * j) : "memory");
    const int et = threadIdx.x - 512, erow = et % R, epart = et / R;
    const bool eon = epart < P;
    const int r0 = eon ? roff[(size_t)blockIdx.x * R + erow] - ca : 0, r1 = eon ? roff[(size_t)blockIdx.x * R + erow + 1] - ca : 0;
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int j = threadIdx.x - 512; j < KX / 8; j += 32 * NEW)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sx + 16 * j), "l"(x + 8 * j) : "memory");
    asm volatile("cp.async.wait_all;" ::: "memory");
    if constexpr (NEW > 1) asm volatile("bar.sync 1, %0;" :: "n"(32 * NEW) : "memory"); else __syncwarp();
    float cs = 0.f;
#pragma unroll 8
    for (int j = r0 + epart; j < r1; j += P) {
      const uint32_t e = s_e[j];
      const uint32_t tv = e & 0xFFFFu, e7 = (tv >> 8) & 0x7F;
      const uint32_t cv = (tv & 0x80FFu) | ((e7 < base ? base : (e7 > base + 3 ? base + 3 : e7)) << 8);
      cs = fmaf(__uint_as_float(tv << 16) - __uint_as_float(cv << 16), __bfloat162float(s_x[e >> 16]), cs);
    }
    if (eon) s_corr[epart * R + erow] = cs;
    __syncthreads();
    return;
  }
  const int wr = w / WKS, wk = w % WKS;
  const int xk0 = wk * (NKB * 256);
  const size_t gw = (size_t)blockIdx.x * 16 + w;
  const uint2* lp = lo + gw * IT * 32 + lane;
  const uint32_t* cp = cw + gw * (IT / 2) * 32 + lane;
  const uint32_t* sp = sw + gw * (IT / 4) * 32 + lane;
  uint2 pl[PF]; uint32_t pc[PF / 2], pS[PF / 4];
#pragma unroll
  for (int i = 0; i < PF; i++) pl[i] = __ldcs(lp + i * 32);
#pragma unroll
  for (int i = 0; i < PF / 2; i++) pc[i] = __ldcs(cp + i * 32);
#pragma unroll
  for (int i = 0; i < PF / 4; i++) pS[i] = __ldcs(sp + i * 32);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  uint4 xv[NKB];
#pragma unroll
  for (int kb = 0; kb < NKB; kb++) xv[kb] = __ldg(reinterpret_cast<const uint4*>(x + xk0 + kb * 256 + lane * 8));
  float acc[RW];
#pragma unroll
  for (int r = 0; r < RW; r++) acc[r] = 0.f;
  uint32_t cwv = 0, swv = 0;
#pragma unroll
  for (int kb = 0; kb < NKB; kb++) {
#pragma unroll
    for (int r = 0; r < RW; r++) {
      const int it = kb * RW + r;
      if ((it & 1) == 0) cwv = it < PF ? pc[(it < PF ? it : 0) / 2] : __ldcs(cp + (it / 2) * 32);
      if ((it & 3) == 0) swv = it < PF ? pS[(it < PF ? it : 0) / 4] : __ldcs(sp + (it / 4) * 32);
      const uint2 l = it < PF ? pl[it < PF ? it : 0] : __ldcs(lp + it * 32);
      acc[r] = c11_dot8(c11_dec(l, cwv, swv, it, B4), xv[kb], acc[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < RW; r++) {
    float v = acc[r];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    if (lane == 0) red[w][r] = v;
  }
  __syncthreads();
  if (threadIdx.x < R) {
    const int g = threadIdx.x / RW, r = threadIdx.x % RW;
    float t = 0.f;
#pragma unroll
    for (int q = 0; q < WKS; q++) t += red[g * WKS + q][r];
#pragma unroll
    for (int p = 0; p < P; p++) t += s_corr[p * R + threadIdx.x];
    out[blockIdx.x * R + threadIdx.x] = __float2bfloat16(t);
  }
}
void c11run(torch::Tensor lo, torch::Tensor cw, torch::Tensor sw, torch::Tensor ent, torch::Tensor roff, torch::Tensor x,
            torch::Tensor out, int64_t RW, int64_t WKS, int64_t base) {
  const uint2* a = (const uint2*)lo.data_ptr(); const uint32_t* b = (const uint32_t*)cw.data_ptr();
  const uint32_t* c = (const uint32_t*)sw.data_ptr(); const uint32_t* d = (const uint32_t*)ent.data_ptr();
  const int* e = roff.data_ptr<int>(); const __nv_bfloat16* f = (const __nv_bfloat16*)x.data_ptr();
  __nv_bfloat16* g = (__nv_bfloat16*)out.data_ptr();
  uint32_t bs = (uint32_t)base;
  void* args[] = {&a, &b, &c, &d, &e, &f, &g, &bs};
  const int N = out.size(1), K = x.size(1);
  TORCH_CHECK(x.size(0) == 1, "c11: T=1 only");
  if (RW == 8 && WKS == 4 && K == 8192) { launch_pdl((const void*)c11_kernel<8, 8, 4, 1>, dim3(N / 32), dim3(544), args); return; }
  if (RW == 9 && WKS == 8 && K == 8192) { launch_pdl((const void*)c11_kernel<9, 4, 8, 4>, dim3(N / 18), dim3(640), args); return; }
  if (RW == 2 && WKS == 8 && K == 4096) { launch_pdl((const void*)c11_kernel<2, 2, 8, 1>, dim3(N / 4), dim3(544), args); return; }
  if (RW == 4 && WKS == 1 && K == 1024) { launch_pdl((const void*)c11_kernel<4, 4, 1, 2>, dim3(N / 64), dim3(576), args); return; }
  TORCH_CHECK(false, "no c11 instance");
}
"""

GLUE_CPP = r"""
void l2_prefetch(std::vector<torch::Tensor> ts);
void boundary(torch::Tensor stream, torch::Tensor branch, c10::optional<torch::Tensor> bgain, torch::Tensor alpha,
              torch::Tensor beta, torch::Tensor hgain, torch::Tensor stream_out, torch::Tensor h_out,
              c10::optional<torch::Tensor> zbuf);
void route_norm(torch::Tensor p, torch::Tensor pgain, torch::Tensor x_out, torch::Tensor logits, torch::Tensor bias,
                torch::Tensor local_start, torch::Tensor ids, torch::Tensor lids, torch::Tensor w);
void route(torch::Tensor logits, torch::Tensor bias, torch::Tensor local_start, torch::Tensor ids, torch::Tensor lids, torch::Tensor w);
void c11run(torch::Tensor lo, torch::Tensor cw, torch::Tensor sw, torch::Tensor ent, torch::Tensor roff, torch::Tensor x,
            torch::Tensor out, int64_t RW, int64_t WKS, int64_t base);
"""


def _residual_coefficients(gate):
    w = gate.float() / RESIDUAL_TEMPERATURE
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3))
    return alpha.contiguous(), beta.contiguous()


def _gain(w):
    return (1.0 + w.float()).contiguous()


def _c11_pack(W, RW, WKS):
    """Lossless 11.43-bit pack of a BF16 [N, K] weight for c11_kernel (cg<RW, NKB, WKS> element order)."""
    N, K = W.shape
    WR, NKB = 16 // WKS, K // WKS // 256
    R, IT = WR * RW, NKB * RW
    C = N // R
    v = W.contiguous().view(C, WR, RW, WKS, NKB, 32, 8).permute(0, 1, 3, 4, 2, 5, 6).reshape(C, 16, IT, 32, 8).contiguous()
    bb = v.view(torch.int16).int() & 0xFFFF
    sgn, e7 = bb >> 15, (bb >> 8) & 0x7F
    hist = torch.bincount(e7.reshape(-1), minlength=128)
    base = int(max(range(0, 125), key=lambda b0: int(hist[b0:b0 + 4].sum())))
    code = (e7 - base).clamp(0, 3)
    escm = (e7 < base) | (e7 > base + 3)
    lo = (bb & 0xFF).to(torch.uint8).reshape(-1).contiguous()

    def u32(t):
        t = t.long()
        return torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32).contiguous()

    c2 = code.view(C, 16, IT // 2, 2, 32, 8)
    byte = c2[:, :, :, 0, :, :4] | (c2[:, :, :, 0, :, 4:] << 2) | (c2[:, :, :, 1, :, :4] << 4) | (c2[:, :, :, 1, :, 4:] << 6)
    cw = u32(byte[..., 0] | (byte[..., 1] << 8) | (byte[..., 2] << 16) | (byte[..., 3].long() << 24))
    s4 = sgn.view(C, 16, IT // 4, 4, 32, 8)
    sb = torch.zeros(C, 16, IT // 4, 32, 4, dtype=torch.int32, device=W.device)
    for t in range(4):
        sb |= (s4[:, :, :, t, :, :4] << (2 * t)) | (s4[:, :, :, t, :, 4:] << (2 * t + 1))
    sw = u32(sb[..., 0] | (sb[..., 1] << 8) | (sb[..., 2] << 16) | (sb[..., 3].long() << 24))
    ei = escm.nonzero()
    cta, warp, it, ln, i = ei.unbind(1)
    rowl = (warp // WKS) * RW + it % RW
    kk = (warp % WKS) * NKB * 256 + (it // RW) * 256 + ln * 8 + i
    key = cta * R + rowl
    order = torch.argsort(key, stable=True)
    ent = u32((kk[order].long() << 16) | bb[cta, warp, it, ln, i][order].long())
    rcnt = torch.bincount(key, minlength=C * R)
    assert int(rcnt.view(C, R).sum(1).max()) <= 4608, "c11: escape staging overflow"
    roff = torch.zeros(C * R + 1, dtype=torch.int32, device=W.device)
    roff[1:] = rcnt.cumsum(0).int()
    # bit-exact reconstruction check: planes + escapes == the original weights
    cd = (cw.view(C, 16, IT // 2, 32).long() & 0xFFFFFFFF)
    sd = (sw.view(C, 16, IT // 4, 32).long() & 0xFFFFFFFF)
    its = torch.arange(IT, device=W.device)
    cwi = cd[:, :, its // 2] >> (4 * (its % 2)).view(1, 1, IT, 1)
    swi = sd[:, :, its // 4] >> (2 * (its % 4)).view(1, 1, IT, 1)
    ii = torch.arange(8, device=W.device)
    cdec = (cwi.unsqueeze(-1) >> (8 * (ii % 4) + 2 * (ii // 4)).view(1, 1, 1, 1, 8)) & 3
    sdec = (swi.unsqueeze(-1) >> (8 * (ii % 4) + (ii // 4)).view(1, 1, 1, 1, 8)) & 1
    rec = (sdec << 15) | ((cdec + base) << 8) | (bb & 0xFF)
    ekk = (ent.long() >> 16) & 0xFFFF
    etv = ent.long() & 0xFFFF
    rec[cta[order], warp[order], it[order], ln[order], i[order]] = etv
    assert torch.equal(rec, bb.long()), "c11 pack is not lossless"
    assert torch.equal(ekk, kk[order].long())
    return (lo, cw, sw, ent, roff), base


def prepare(weights):
    # compile the independent CUDA extensions concurrently (each nvcc runs in its own thread)
    import os as _os
    from concurrent.futures import ThreadPoolExecutor
    _os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    moe = _component_moe()
    proj = _component_proj()
    _pool = ThreadPoolExecutor(10)
    _fatt = _pool.submit(_component_attention)
    _futs = [_pool.submit(proj["_get_all"]), _pool.submit(moe["_build_ext"])] + [
        _pool.submit(proj[k]) for k in ("_get_ext", "_get_wg", "_get_rg", "_get_cg", "_get_fk")]
    glue = load_inline(name="muse_layer_glue_" + __import__("hashlib").sha1(GLUE_SRC.encode()).hexdigest()[:10], cpp_sources=GLUE_CPP, cuda_sources=GLUE_SRC,
                       functions=["boundary", "route_norm", "route", "c11run"],
                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    a1, b1 = _residual_coefficients(weights["attn_residual_gate"])
    a2, b2 = _residual_coefficients(weights["ffn_residual_gate"])
    state = {
        "glue": glue, "alpha1": a1, "beta1": b1, "alpha2": a2, "beta2": b2,
        "g_pre_ffn": _gain(weights["pre_ffn_norm"]), "g_pre_expert": _gain(weights["pre_expert_norm"]),
        "g_post_ffn": _gain(weights["post_ffn_norm"]), "g_next": _gain(weights["next_pre_attn_norm"]),
        "router_bias": weights["router_bias"].float().contiguous(),
    }
    att = _fatt.result()
    for _f in _futs:
        _f.result()
    _pool.shutdown()
    state["att"], state["moe"], state["proj"] = att, moe, proj
    state["proj_state"] = proj["prepare"]({name: weights[name] for name in ("qkv_gate", "o", "pooler", "unpooler", "router")})
    state["c11"] = {name: _c11_pack(weights[name][:UNPOOL_SLICE if name == "unpooler" else None].to(torch.bfloat16), rw, wks) + (rw, wks)
                    for name, (rw, wks) in C11_LAYERS.items()}
    state["moe_state"] = moe["prepare"]({"w13": weights["w13"], "w13_sf": weights["w13_sf"], "w13_gs": weights["w13_gs"],
                                         "w2": weights["w2"], "w2_sf": weights["w2_sf"], "w2_gs": weights["w2_gs"],
                                         "post_norm_w": weights["post_expert_norm"]})
    # the router runs on a side stream next to the pooler: give it its own split-K workspaces and counters
    ps = state["proj_state"]
    pr = dict(ps)
    for key in ("ws", "wg_ws", "cnt", "fkr_cnt"):
        pr[key] = torch.zeros_like(ps[key])
    pr["wg_cnt"] = {k: torch.zeros_like(v) for k, v in ps["wg_cnt"].items()}
    pr["wgc_cnt"] = {k: torch.zeros_like(v) for k, v in ps["wgc_cnt"].items()}
    pr["wgc_cnt128"] = {k: torch.zeros_like(v) for k, v in ps["wgc_cnt128"].items()}
    state["proj_state_router"] = pr
    state["side"] = torch.cuda.Stream(weights["qkv_gate"].device)
    # the pre-expert norm runs in the MoE's prep kernel (its fast path); otherwise in the glue route_norm kernel
    ms = state["moe_state"]
    state["prep_norm"] = bool(ms.get("fast"))
    ms["pgain"] = state["g_pre_expert"] if state["prep_norm"] else torch.empty(0, device=weights["qkv_gate"].device)
    _e = torch.empty(0, dtype=torch.int32, device=weights["qkv_gate"].device)
    _f = torch.empty(0, dtype=torch.float32, device=_e.device)
    ms["xsb0"] = (_e, _f, _e, _f)
    state["xs_off"] = (torch.empty(0, dtype=torch.bfloat16, device=_e.device), _f, _f)
    torch.cuda.synchronize()
    return state


XS_MIN, XS_MAX = 9, 16   # fk2 pooler + MoE nt 1608: GEMM1 reads the pooler's permuted x, route-id prep on the side stream


C11_LAYERS = {"pooler": (8, 4), "o": (4, 1), "unpooler": (2, 8)}


def _proj(state, x, layer, n, key="proj_state"):
    if x.shape[0] == 1 and key == "proj_state" and layer in state.get("c11", {}) and layer != "pooler":
        out = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
        _cp, _bs, _rw, _wk = state["c11"][layer]
        state["glue"].c11run(*_cp, x.contiguous(), out, _rw, _wk, _bs)
        return out
    return state["proj"]["kernel_fn"]({"x": x, "config": {"m": x.shape[0], "n": n, "k": x.shape[1], "layer": layer}},
                                      state[key])


_ATT_KEYS = ("batch", "q_len", "num_q_heads", "num_kv_heads", "head_dim", "page_size", "window", "rope_theta",
             "qk_scale_factor", "sm_scale", "kv_scale")


def kernel_fn(data, state):
    cfg = data["config"]
    tokens = cfg["tokens"]
    dev = data["stream"].device
    glue = state["glue"]
    main, side = torch.cuda.current_stream(), state["side"]
    qkv = _proj(state, data["attn_input"], "qkv_gate", 2304)
    att_data = {"qkv": qkv, "positions": data["positions"], "cache_loc": data["cache_loc"],
                "cache_seqlens": data["cache_seqlens"], "cu_seqlens_q": data["cu_seqlens_q"],
                "scheduler_metadata": data["scheduler_metadata"], "k_cache": data["k_cache"], "v_cache": data["v_cache"],
                "k_scale": data["k_scale"], "v_scale": data["v_scale"], "page_table": data["page_table"],
                "seq_lens": data["seq_lens"], "config": {k: cfg[k] for k in _ATT_KEYS}}
    o = state["att"]["kernel_fn"](att_data).reshape(tokens, 1024)
    a = _proj(state, o, "o", HIDDEN)  # all-reduce: identity
    stream1 = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=dev)
    h = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
    xsb = xp = None
    if state["prep_norm"] and XS_MIN <= tokens <= XS_MAX:
        xsb = (torch.empty(tokens * TOP_K, dtype=torch.int32, device=dev),
               torch.empty(tokens * TOP_K, dtype=torch.float32, device=dev),
               torch.empty(34, dtype=torch.int32, device=dev),
               torch.empty(tokens, dtype=torch.float32, device=dev))
        xp = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
    glue.boundary(data["stream"], a, None, state["alpha1"], state["beta1"], state["g_pre_ffn"], stream1, h,
                  xsb[3] if xsb is not None else None)
    ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
    lids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
    tw = torch.empty((tokens, TOP_K), dtype=torch.float32, device=dev)
    if state["prep_norm"]:
        # router + routing on a side stream, next to the pooler; the pre-expert norm runs in the MoE's prep
        side.wait_stream(main)
        with torch.cuda.stream(side):
            logits = _proj(state, h, "router", N_EXPERTS, "proj_state_router")
            glue.route(logits, state["router_bias"], data["local_start"], ids, lids, tw)
            if xsb is not None:
                state["moe_state"]["ext"].moe_idsprep(lids, xsb[0], xsb[1], xsb[2])
        if xsb is not None:
            state["proj"]["_get_all"]().fk2_xs(xp, xsb[3], state["g_pre_expert"])
        if tokens == 1 and "pooler" in state["c11"]:
            x = torch.empty((1, D_EXPERT), dtype=torch.bfloat16, device=dev)
            _cp, _bs, _rw, _wk = state["c11"]["pooler"]
            glue.c11run(*_cp, h, x, _rw, _wk, _bs)
        else:
            x = _proj(state, h, "pooler", D_EXPERT)
        if xsb is not None:
            state["proj"]["_get_all"]().fk2_xs(*state["xs_off"])
            x = xp
        main.wait_stream(side)
        if not torch.cuda.is_current_stream_capturing():
            h.record_stream(side)
            for t_ in (ids, lids, tw) + (xsb or ()):
                t_.record_stream(side)
    else:
        p = _proj(state, h, "pooler", D_EXPERT)
        logits = _proj(state, h, "router", N_EXPERTS)
        x = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
        glue.route_norm(p, state["g_pre_expert"], x, logits, state["router_bias"], data["local_start"], ids, lids, tw)
    moe_data = {"hidden_states": x, "topk_ids": lids, "topk_weights": tw,
                "config": {"bs": tokens, "d_hidden": D_EXPERT, "d_expert": D_EXPERT, "n_experts": N_EXPERTS,
                           "local_start": 0, "local_count": LOCAL_EXPERTS, "top_k": TOP_K, "sharding": "ep8"}}
    if xsb is not None:
        moe_data["xsb"] = xsb
    y = state["moe"]["kernel_fn"](moe_data, state["moe_state"])  # all-reduce: identity
    # up to 8 tokens: this GPU's slice of the unpooler; the all-gather's other columns are zero
    f = _proj(state, y, "unpooler", UNPOOL_SLICE if tokens <= SLICED_UNPOOL_MAX_TOKENS else HIDDEN)
    stream2 = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=dev)
    hidden = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
    glue.boundary(stream1, f, state["g_post_ffn"], state["alpha2"], state["beta2"], state["g_next"], stream2, hidden, None)
    return hidden, stream2, ids


def _component_attention():
    """Fused gated attention decode for a paged FP8 KV cache (H200).

    One split-KV kernel does QK-norm (+RoPE), the new tokens' FP8 cache write, and the attention
    with FP8 mma.sync (m16n8k32, E4M3 queries/keys, E4M3 probabilities like FA3 with a 2^8 offset);
    a second kernel merges the split partials and applies rmsnorm(attn) * sigmoid(gate)."""

    from typing import TypedDict

    import torch
    from torch.utils.cpp_extension import load_inline


    class Config(TypedDict):
        batch: int
        q_len: int
        num_q_heads: int
        num_kv_heads: int
        head_dim: int
        page_size: int
        window: int
        rope_theta: float
        qk_scale_factor: float
        sm_scale: float
        kv_scale: float


    class Inputs(TypedDict):
        qkv: torch.Tensor
        positions: torch.Tensor
        cache_loc: torch.Tensor
        cache_seqlens: torch.Tensor
        cu_seqlens_q: torch.Tensor
        scheduler_metadata: torch.Tensor | None
        k_cache: torch.Tensor
        v_cache: torch.Tensor
        k_scale: torch.Tensor
        v_scale: torch.Tensor
        page_table: torch.Tensor
        seq_lens: torch.Tensor
        config: Config


    CUDA_SRC = r"""
    #include <torch/extension.h>
    #include <ATen/cuda/CUDAContext.h>
    #include <cuda_bf16.h>
    #include <cuda_fp8.h>
    #include <cuda_fp16.h>
    #include <stdint.h>

    #define DEVI __device__ __forceinline__

    DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

    DEVI void cp_async16(uint32_t dst, const void* src, int src_size) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_size));
    }
    DEVI void cp_async4(uint32_t dst, const void* src, int src_size) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(src), "r"(src_size));
    }
    DEVI void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
    template <int N> DEVI void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

    DEVI float ex2(float x) { float y; asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }

    DEVI uint32_t pack_e4m3x4(float a0, float a1, float a2, float a3) {
        // byte0=a0, byte1=a1, byte2=a2, byte3=a3
        uint16_t lo, hi;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(a1), "f"(a0));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(a3), "f"(a2));
        return (uint32_t)lo | ((uint32_t)hi << 16);
    }
    DEVI uint16_t pack_e4m3x2(float a0, float a1) {
        uint16_t r;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(a1), "f"(a0));
        return r;
    }

    DEVI void mma_fp8(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }

    DEVI void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
    }

    DEVI uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
    DEVI void cluster_sync() {
        asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    }
    DEVI uint32_t mapa(uint32_t a, uint32_t rank) {
        uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r;
    }
    DEVI void st_dsmem4(uint32_t a, float4 v) {
        asm volatile("st.shared::cluster.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
    DEVI void st_dsmem4u(uint32_t a, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
        asm volatile("st.shared::cluster.v4.b32 [%0], {%1,%2,%3,%4};" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
    }
    DEVI float2 ld_dsmem2(uint32_t a) {
        float2 v; asm volatile("ld.shared::cluster.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "r"(a) : "memory"); return v;
    }

    DEVI void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
    DEVI void cl_wait() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }
    DEVI void cmb_init(uint32_t a) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(a) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    DEVI void cmb_expect(uint32_t a, uint32_t bytes) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(bytes) : "memory");
    }
    DEVI void cmb_wait0(uint32_t a) {
        uint32_t done = 0;
        while (!done)
            asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                         : "=r"(done) : "r"(a), "r"(0) : "memory");
    }
    DEVI void st_async4f(uint32_t a, uint32_t mb, float4 v) {
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];"
                     :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(mb) : "memory");
    }
    DEVI void st_async4u(uint32_t a, uint32_t mb, uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];"
                     :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w), "r"(mb) : "memory");
    }
    DEVI uint32_t pack_bf2(float a, float b) { __nv_bfloat162 h = __floats2bfloat162_rn(a, b); return *reinterpret_cast<uint32_t*>(&h); }

    struct Params {   // fields read first (prologue chains) share the first 64 bytes of the parameter bank
        int pt_stride;
        int page_size;
        int window;
        int hq, hkv;
        int nsplit;
        float score_scale;       // sm_scale * qk_factor * log2(e)
        int pad_;
        const int* seq_lens;
        const int* page_table;
        const __nv_bfloat16* qkv;
        const float* k_scale;
        const float* v_scale;
        const int64_t* positions;
        const int64_t* cache_loc;
        uint8_t* k_cache;
        uint8_t* v_cache;
        const float* inv_freq;   // nullptr: no rope
        float* ws_o;             // [R][NSP][64]
        float2* ws_ml;           // [R][NSP]
    };

    // Partials of this CTA are in smem part[ROWS][68] = {m, l, -, -, o[64]} (row = token*16 + head-in-pair).
    // The cluster (csize CTAs along the split axis) merges them through DSMEM: rank k merges rows
    // k, k+C, ... (one warp per row).  If the cluster spans every split the final output is written, else
    // one merged partial per cluster goes to the workspace for the combine kernel.
    // gate of this warp's first output row, prefetched at kernel start
    template <int ROWS, int L>
    DEVI __nv_bfloat162 load_gate(const Params& p, int C, int b, int hp, int warp, int lane) {
        __nv_bfloat162 g2 = __floats2bfloat162_rn(0.f, 0.f);
        if (C > 1 && p.nsplit == C) {
            const int r = (int)cluster_rank() + C * warp;
            if (r < ROWS)
                g2 = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)(b * L + r / 16) * (2 * p.hq + 2 * p.hkv) * 64 +
                                                             (p.hq + 2 * p.hkv) * 64 + (hp * 16 + (r & 15)) * 64 + 2 * lane);
        }
        return g2;
    }

    template <int ROWS, int L>
    DEVI void cluster_epilogue(const Params& p, int C, __nv_bfloat16* outp, const float* part, float* recv, int b, int hp, int s, int warp, int lane, __nv_bfloat162 g2, float vsc) {
        // push model: every CTA stores its partial of row r into recv[(r / C) * C + rank] of the CTA owning r
        // (rank r % C); after the cluster barrier each owner merges from its own smem.
        const int rank = (int)cluster_rank();
        const bool final_out = (p.nsplit == C);
        const int qkv_stride = (2 * p.hq + 2 * p.hkv) * 64;
        __syncthreads();
        const uint32_t rbase = smem_u32(recv);
        for (int i = threadIdx.x; i < ROWS * 17; i += 256) {
            const int r = i / 17, q = i - r * 17;
            const float4 v = reinterpret_cast<const float4*>(part + r * 68)[q];
            const int owner = r % C, slot = (r / C) * C + rank;
            st_dsmem4(mapa(rbase + (slot * 68 + q * 4) * 4, owner), v);
        }
        cluster_sync();
        for (int it = warp; rank + C * it < ROWS; it += 8) {
            const int r = rank + C * it;
            const float* rv = recv + it * C * 68;
            float2 ml[16], ov[16];
    #pragma unroll
            for (int c = 0; c < 16; ++c) {
                if (c < C) {
                    ml[c] = *reinterpret_cast<const float2*>(rv + c * 68);
                    ov[c] = *reinterpret_cast<const float2*>(rv + c * 68 + 4 + 2 * lane);
                }
            }
            float M = -INFINITY;
    #pragma unroll
            for (int c = 0; c < 16; ++c) if (c < C) M = fmaxf(M, ml[c].x);
            float l = 0.f, a0 = 0.f, a1 = 0.f;
    #pragma unroll
            for (int c = 0; c < 16; ++c) {
                if (c < C) {
                    float w = (ml[c].x == -INFINITY) ? 0.f : ex2(ml[c].x - M);
                    l += w * ml[c].y; a0 += w * ov[c].x; a1 += w * ov[c].y;
                }
            }
            const int R = (b * L + r / 16) * p.hq + hp * 16 + (r & 15);
            if (final_out) {
                __nv_bfloat162 gg = g2;
                if (it != warp)
                    gg = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)(b * L + r / 16) * qkv_stride +
                                                                 (p.hq + 2 * p.hkv) * 64 + (hp * 16 + (r & 15)) * 64 + 2 * lane);
                float inv = vsc / l;
                a0 *= inv; a1 *= inv;
                float ss = a0 * a0 + a1 * a1;
    #pragma unroll
                for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
                float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
                float g0 = 1.f / (1.f + __expf(-__bfloat162float(gg.x)));
                float g1 = 1.f / (1.f + __expf(-__bfloat162float(gg.y)));
                __nv_bfloat162 res;
                res.x = __float2bfloat16(a0 * rn * g0);
                res.y = __float2bfloat16(a1 * rn * g1);
                *reinterpret_cast<__nv_bfloat162*>(outp + (size_t)R * 64 + 2 * lane) = res;
            } else {
                const int NSPc = p.nsplit / C;
                const int cid = s / C;
                *reinterpret_cast<float2*>(p.ws_o + ((size_t)R * NSPc + cid) * 64 + 2 * lane) = make_float2(a0, a1);
                if (lane == 0) p.ws_ml[(size_t)R * NSPc + cid] = make_float2(M, l);
            }
        }
    }

    template <int ROWS, int L, int NW>
    DEVI void cluster_epi_n(const Params& p, int C, __nv_bfloat16* outp, const float* part, float* recv, int b, int hp, int s, int warp, int lane, __nv_bfloat162 g2, float vsc, uint32_t cmb, const float* part1 = nullptr, int redoff = 0) {
        // push model: every CTA stores its partial of row r into recv[(r / C) * C + rank] of the CTA owning r
        // (rank r % C); after the cluster barrier each owner merges from its own smem.
        const int rank = (int)cluster_rank();
        const bool final_out = (p.nsplit == C);
        const int qkv_stride = (2 * p.hq + 2 * p.hkv) * 64;
        if (part1 == nullptr) __syncthreads();
        const uint32_t rbase = smem_u32(recv);
        if (threadIdx.x == 0) cmb_expect(cmb, (uint32_t)((ROWS - rank + C - 1) / C) * C * 144u);
        cl_wait();   // every CTA's mbarrier is initialised
        for (int i = threadIdx.x; i < ROWS * 9; i += NW * 32) {
            const int r = i / 9, q = i - r * 9;
            const int owner = r % C, slot = (r / C) * C + rank;
            const uint32_t ra = mapa(rbase + (slot * 36 + q * 4) * 4, owner);
            const uint32_t mb = mapa(cmb, owner);
            if (part1 != nullptr) {
            const float* pr0 = part + r * 68;
            const float* pr1 = part1 + r * 68;
            const float* rd0 = part + redoff + r;
            const float* rd1 = part1 + redoff + r;
            const float m0 = pr0[0], m1 = pr1[0];
            const float l0 = (rd0[0] + rd0[16]) + (rd0[32] + rd0[48]);
            const float l1 = (rd1[0] + rd1[16]) + (rd1[32] + rd1[48]);
            const float M = fmaxf(m0, m1);
            const float w0 = (m0 == -INFINITY) ? 0.f : ex2(m0 - M), w1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - M);
            if (q == 0) {
                st_async4f(ra, mb, make_float4(M, w0 * l0 + w1 * l1, 0.f, 0.f));
            } else {
                const float4 a0 = reinterpret_cast<const float4*>(pr0 + 4)[2 * q - 2], a1 = reinterpret_cast<const float4*>(pr0 + 4)[2 * q - 1];
                const float4 b0 = reinterpret_cast<const float4*>(pr1 + 4)[2 * q - 2], b1 = reinterpret_cast<const float4*>(pr1 + 4)[2 * q - 1];
                st_async4u(ra, mb, pack_bf2(w0 * a0.x + w1 * b0.x, w0 * a0.y + w1 * b0.y), pack_bf2(w0 * a0.z + w1 * b0.z, w0 * a0.w + w1 * b0.w),
                           pack_bf2(w0 * a1.x + w1 * b1.x, w0 * a1.y + w1 * b1.y), pack_bf2(w0 * a1.z + w1 * b1.z, w0 * a1.w + w1 * b1.w));
            }
            } else
            if (q == 0) {
                st_async4f(ra, mb, reinterpret_cast<const float4*>(part + r * 68)[0]);
            } else {
                const float4 x0 = reinterpret_cast<const float4*>(part + r * 68 + 4)[2 * q - 2];
                const float4 x1 = reinterpret_cast<const float4*>(part + r * 68 + 4)[2 * q - 1];
                st_async4u(ra, mb, pack_bf2(x0.x, x0.y), pack_bf2(x0.z, x0.w), pack_bf2(x1.x, x1.y), pack_bf2(x1.z, x1.w));
            }
        }
        __syncthreads();   // part is reused below
        cmb_wait0(cmb);
        if (final_out && C == ROWS && NW == 8) {   // one row per CTA: all 8 warps merge 2 partials each
            const float* rv = recv;
            float M = -INFINITY;
    #pragma unroll
            for (int c = 0; c < ROWS; ++c) M = fmaxf(M, rv[c * 36]);
            float l = 0.f, a0 = 0.f, a1 = 0.f;
    #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int c = 2 * warp + k;
                const float mc = rv[c * 36];
                const float w = (mc == -INFINITY) ? 0.f : ex2(mc - M);
                const float2 ov = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(rv + c * 36 + 4 + lane));
                l += w * rv[c * 36 + 1]; a0 += w * ov.x; a1 += w * ov.y;
            }
            float* tmp = const_cast<float*>(part);
            *reinterpret_cast<float2*>(tmp + warp * 68 + 4 + 2 * lane) = make_float2(a0, a1);
            if (lane == 0) tmp[warp * 68] = l;
            __syncthreads();
            if (warp == 0) {
                float A0 = 0.f, A1 = 0.f, Ls = 0.f;
    #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const float2 v = *reinterpret_cast<const float2*>(tmp + w * 68 + 4 + 2 * lane);
                    A0 += v.x; A1 += v.y; Ls += tmp[w * 68];
                }
                const int r = rank;
                const int R = (b * L + r / 16) * p.hq + hp * 16 + (r & 15);
                const float inv = __fdividef(vsc, Ls);
                A0 *= inv; A1 *= inv;
                float ss = A0 * A0 + A1 * A1;
    #pragma unroll
                for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
                const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
                const float g0 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.x)));
                const float g1 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.y)));
                __nv_bfloat162 res;
                res.x = __float2bfloat16(A0 * rn * g0);
                res.y = __float2bfloat16(A1 * rn * g1);
                *reinterpret_cast<__nv_bfloat162*>(outp + (size_t)R * 64 + 2 * lane) = res;
            }
            return;
        }
        for (int it = warp; rank + C * it < ROWS; it += NW) {
            const int r = rank + C * it;
            const float* rv = recv + it * C * 36;
            float2 ml[16], ov[16];
    #pragma unroll
            for (int c = 0; c < 16; ++c) {
                if (c < C) {
                    ml[c] = *reinterpret_cast<const float2*>(rv + c * 36);
                    ov[c] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(rv + c * 36 + 4 + lane));
                }
            }
            float M = -INFINITY;
    #pragma unroll
            for (int c = 0; c < 16; ++c) if (c < C) M = fmaxf(M, ml[c].x);
            float l = 0.f, a0 = 0.f, a1 = 0.f;
    #pragma unroll
            for (int c = 0; c < 16; ++c) {
                if (c < C) {
                    float w = (ml[c].x == -INFINITY) ? 0.f : ex2(ml[c].x - M);
                    l += w * ml[c].y; a0 += w * ov[c].x; a1 += w * ov[c].y;
                }
            }
            const int R = (b * L + r / 16) * p.hq + hp * 16 + (r & 15);
            if (final_out) {
                __nv_bfloat162 gg = g2;
                if (it != warp)
                    gg = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)(b * L + r / 16) * qkv_stride +
                                                                 (p.hq + 2 * p.hkv) * 64 + (hp * 16 + (r & 15)) * 64 + 2 * lane);
                float inv = __fdividef(vsc, l);
                a0 *= inv; a1 *= inv;
                float ss = a0 * a0 + a1 * a1;
    #pragma unroll
                for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
                float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
                float g0 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(gg.x)));
                float g1 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(gg.y)));
                __nv_bfloat162 res;
                res.x = __float2bfloat16(a0 * rn * g0);
                res.y = __float2bfloat16(a1 * rn * g1);
                *reinterpret_cast<__nv_bfloat162*>(outp + (size_t)R * 64 + 2 * lane) = res;
            } else {
                const int NSPc = p.nsplit / C;
                const int cid = s / C;
                *reinterpret_cast<float2*>(p.ws_o + ((size_t)R * NSPc + cid) * 64 + 2 * lane) = make_float2(a0, a1);
                if (lane == 0) p.ws_ml[(size_t)R * NSPc + cid] = make_float2(M, l);
            }
        }
    }

    constexpr int SMEM_RECV = 3 * 128 * 128 * 2 + 16 * 64 + 32 * 2 * 4 + 2 * 128;   // decode: cluster receive buffer [31][68] f32

    // L: q_len. MT m-tiles per kv head. KG key groups. KPW keys per warp per tile.
    template <int L, int KG, int KPW, int STAGES>
    __global__ void __launch_bounds__(256, 2) attn_kernel(Params p, int csize, __nv_bfloat16* outp) {
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
        constexpr int MT = (L * 8 + 15) / 16;
        constexpr int NW = 2 * MT * KG;
        static_assert(NW == 8, "8 warps");
        constexpr int TK = KPW * KG;
        constexpr int KW = TK / 8;          // keys loaded per warp per tile
        constexpr int NT = KPW / 8;         // n-tiles per warp
        constexpr int NSTEP = KPW / 32;     // PV k-steps
        constexpr int ROWS = L * 16;

        extern __shared__ __align__(128) uint8_t smem[];
        uint8_t* Ks = smem;                               // [STAGES][TK][128]
        uint8_t* Vs = smem + STAGES * TK * 128;           // [STAGES][TK][128]
        uint8_t* Qs = Vs + STAGES * TK * 128;             // [ROWS][64]
        float* cs_tab = (float*)(Qs + ROWS * 64);         // [L][32] cos
        float* sn_tab = cs_tab + L * 32;                  // [L][32] sin
        uint8_t* stage = (uint8_t*)(sn_tab + L * 32);     // new tokens' fp8 rows: K [L][128], V [L][128]

        const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
        const int s = blockIdx.x, hp = blockIdx.y, b = blockIdx.z;
        const int hq = p.hq, hkv = p.hkv;
        const int qkv_stride = (2 * hq + 2 * hkv) * 64;
        const int row_bytes = hkv * 64;

        const int seq = p.seq_lens[b];
        const int lo = p.window ? max(0, seq - p.window + 1) : 0;
        const int ncached = seq - lo;
        const int chunk = (ncached + p.nsplit - 1) / p.nsplit;
        const bool last = (s == p.nsplit - 1);
        const int kstart = min(lo + s * chunk, seq);
        const int kend = last ? seq + L : min(lo + (s + 1) * chunk, seq);
        const int nkeys = max(kend - kstart, 0);
        const int ntiles = (nkeys + TK - 1) / TK;
        // issue every query-row load up front (one DRAM round trip instead of ROWS/8)
        __nv_bfloat162 qpre[ROWS / 8];
    #pragma unroll
        for (int k = 0; k < ROWS / 8; ++k) {
            const int r = warp + 8 * k;
            qpre[k] = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)(b * L + (r >> 4)) * qkv_stride + (hp * 16 + (r & 15)) * 64 + 2 * lane);
        }
        const __nv_bfloat162 gate = load_gate<16, L>(p, csize, b, hp, warp, lane);
        // rope angle of this thread's (token, frequency) entry, loaded up front
        float ang_pre = 0.f;
        if (p.inv_freq && tid < L * 32) ang_pre = (float)p.positions[b * L + (tid >> 5)] * p.inv_freq[tid & 31];
        // last split: the new tokens' k / v rows and cache slots, loaded up front too
        constexpr int NKV = (2 * L + 7) / 8;
        __nv_bfloat162 kpre[NKV], vpre[NKV];
        int64_t locpre[NKV];
        if (last) {
    #pragma unroll
            for (int k = 0; k < NKV; ++k) {
                const int r = warp + 8 * k;
                if (r < 2 * L) {
                    const int j = r >> 1, hh = hp * 2 + (r & 1);
                    const __nv_bfloat16* base = p.qkv + (size_t)(b * L + j) * qkv_stride;
                    kpre[k] = *reinterpret_cast<const __nv_bfloat162*>(base + hq * 64 + hh * 64 + 2 * lane);
                    vpre[k] = *reinterpret_cast<const __nv_bfloat162*>(base + (hq + hkv) * 64 + hh * 64 + 2 * lane);
                    locpre[k] = p.cache_loc[b * L + j];
                }
            }
        }

        // ---- loader ----
        const int* ptab = p.page_table + (size_t)b * p.pt_stride;
        // raw page-table entry (int32, no dependent math so the load stays in flight); -1 = no key
        auto load_idx = [&](int tile) -> int {
            int idx = -1;
            if (lane < KW && tile < ntiles) {
                int pos = kstart + tile * TK + warp * KW + lane;
                if (pos < kend) idx = ptab[p.page_size == 1 ? pos : pos / p.page_size];
            }
            return idx;
        };
        auto issue = [&](int tile, int pidx, bool staged) {
            if (tile < ntiles) {
                int64_t idx = pidx;
                if (p.page_size != 1 && pidx >= 0) {
                    int pos = kstart + tile * TK + warp * KW + lane;
                    idx = (int64_t)pidx * p.page_size + pos % p.page_size;
                }
                int slot = tile % STAGES;
                const int c = lane & 7;
                if (kstart + (tile + 1) * TK <= seq) {   // no new token in this tile (all but the last split's end)
    #pragma unroll
                    for (int i = 0; i < KW / 2; ++i) {
                    int r = 4 * i + (lane >> 3);
                    int key = r % KW;
                    bool isv = r >= KW;
                    int64_t row = __shfl_sync(0xffffffff, idx, key);
                    int kk = warp * KW + key;
                    int swz = isv ? (kk & 7) : ((kk & 1) << 2);
                    uint8_t* dst = (isv ? Vs : Ks) + (slot * TK + kk) * 128 + ((c ^ swz) << 4);
                        const uint8_t* src = (isv ? p.v_cache : p.k_cache) + (row >= 0 ? row : 0) * row_bytes + hp * 128 + c * 16;
                        cp_async16(smem_u32(dst), src, row >= 0 ? 16 : 0);
                    }
                } else {
    #pragma unroll
                    for (int i = 0; i < KW / 2; ++i) {
                    int r = 4 * i + (lane >> 3);
                    int key = r % KW;
                    bool isv = r >= KW;
                    int64_t row = __shfl_sync(0xffffffff, idx, key);
                    int kk = warp * KW + key;
                    int swz = isv ? (kk & 7) : ((kk & 1) << 2);
                    uint8_t* dst = (isv ? Vs : Ks) + (slot * TK + kk) * 128 + ((c ^ swz) << 4);
                        const int pos = kstart + tile * TK + kk;
                        if (pos >= seq && pos < kend) {
                            if (staged) *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(stage + (isv ? L * 128 : 0) + (pos - seq) * 128 + c * 16);
                        } else {
                            const uint8_t* src = (isv ? p.v_cache : p.k_cache) + (row >= 0 ? row : 0) * row_bytes + hp * 128 + c * 16;
                            cp_async16(smem_u32(dst), src, row >= 0 ? 16 : 0);
                        }
                    }
                }
            }
            cp_commit();
        };

        int idx = load_idx(0);
    #pragma unroll
        for (int st = 0; st < STAGES - 1; ++st) {
            int nidx = load_idx(st + 1);
            issue(st, idx, false);
            idx = nidx;
        }
        // ---- rope table ----
        if (p.inv_freq) {
            static_assert(L * 32 <= 256, "one rope entry per thread");
            if (tid < L * 32) {
                float sv, cv;
                sincosf(ang_pre, &sv, &cv);
                cs_tab[tid] = cv; sn_tab[tid] = sv;
            }
            __syncthreads();
        }
        // ---- queries: rmsnorm (+rope) -> fp8 ----
    #pragma unroll
        for (int k = 0; k < ROWS / 8; ++k) {
            const int r = warp + 8 * k;
            int j = r >> 4, hl = r & 15;
            __nv_bfloat162 v2 = qpre[k];
            float x0 = __bfloat162float(v2.x), x1 = __bfloat162float(v2.y);
            float ss = x0 * x0 + x1 * x1;
    #pragma unroll
            for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
            float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            x0 *= rn; x1 *= rn;
            if (p.inv_freq) {
                float c = cs_tab[j * 32 + lane], sn = sn_tab[j * 32 + lane];
                float y0 = x0 * c - x1 * sn, y1 = x0 * sn + x1 * c;
                x0 = y0; x1 = y1;
            }
            *reinterpret_cast<uint16_t*>(Qs + r * 64 + 2 * lane) = pack_e4m3x2(x0, x1);
        }
        // ---- new keys / values (last split only) ----
        if (last) {
            const float ks = 1.f / *p.k_scale, vs = 1.f / *p.v_scale;
    #pragma unroll
            for (int k = 0; k < NKV; ++k) {
                const int r = warp + 8 * k;
                if (r >= 2 * L) break;
                int j = r >> 1, hh = hp * 2 + (r & 1);
                __nv_bfloat162 k2 = kpre[k];
                __nv_bfloat162 v2 = vpre[k];
                float x0 = __bfloat162float(k2.x), x1 = __bfloat162float(k2.y);
                float ss = x0 * x0 + x1 * x1;
    #pragma unroll
                for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
                float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
                x0 *= rn; x1 *= rn;
                if (p.inv_freq) {
                    float c = cs_tab[j * 32 + lane], sn = sn_tab[j * 32 + lane];
                    float y0 = x0 * c - x1 * sn, y1 = x0 * sn + x1 * c;
                    x0 = y0; x1 = y1;
                }
                int64_t row = locpre[k];
                const uint16_t kq = pack_e4m3x2(x0 * ks, x1 * ks);
                const uint16_t vq = pack_e4m3x2(__bfloat162float(v2.x) * vs, __bfloat162float(v2.y) * vs);
                *reinterpret_cast<uint16_t*>(p.k_cache + row * row_bytes + hh * 64 + 2 * lane) = kq;
                *reinterpret_cast<uint16_t*>(p.v_cache + row * row_bytes + hh * 64 + 2 * lane) = vq;
                *reinterpret_cast<uint16_t*>(stage + j * 128 + (r & 1) * 64 + 2 * lane) = kq;
                *reinterpret_cast<uint16_t*>(stage + L * 128 + j * 128 + (r & 1) * 64 + 2 * lane) = vq;
            }
        }
        __syncthreads();

        if (last) {
            // new tokens of tiles already issued: copy from the staging area (visible after the loop's barrier)
            for (int q = tid; q < L * 16; q += 256) {
                const int j = q >> 4, ch = q & 15, c = ch & 7;
                const bool isv = ch >= 8;
                const int rel = seq + j - kstart, tile = rel / TK, kk = rel % TK;
                if (tile < STAGES - 1) {
                    const int swz = isv ? (kk & 7) : ((kk & 1) << 2);
                    uint8_t* dst = (isv ? Vs : Ks) + ((tile % STAGES) * TK + kk) * 128 + ((c ^ swz) << 4);
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(stage + (isv ? L * 128 : 0) + j * 128 + c * 16);
                }
            }
        }
        // ---- warp roles ----
        const int kg = warp / (2 * MT);
        const int rem = warp % (2 * MT);
        const int h = rem / MT;          // kv head within pair
        const int mt = rem % MT;
        const int g = lane >> 2, t = lane & 3;
        // rows: g -> (token tokA, head h*8+g), g+8 -> (token tokB) (L==1: invalid)
        const int tokA = (L == 1) ? 0 : 2 * mt;
        const int tokB = (L == 1) ? -1 : 2 * mt + 1;

        uint4 qa = *reinterpret_cast<const uint4*>(Qs + (tokA * 16 + h * 8 + g) * 64 + t * 16);
        uint4 qb = make_uint4(0, 0, 0, 0);
        if (tokB >= 0) qb = *reinterpret_cast<const uint4*>(Qs + (tokB * 16 + h * 8 + g) * 64 + t * 16);

        const int posA = seq + tokA;
        const int posB = seq + (tokB >= 0 ? tokB : 0);
        const int win = p.window;
        const float sc = p.score_scale * (*p.k_scale);

        float o[8][4];
    #pragma unroll
        for (int i = 0; i < 8; ++i) { o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f; }
        float mA = -INFINITY, mB = -INFINITY, lA = 0.f, lB = 0.f;


        for (int it = 0; it < ntiles; ++it) {
            cp_wait<STAGES - 2>();
            __syncthreads();
            {
                int nidx = load_idx(it + STAGES);
                issue(it + STAGES - 1, idx, true);
                idx = nidx;
            }
            const int slot = it % STAGES;
            const uint8_t* Kt = Ks + slot * TK * 128;
            const uint8_t* Vt = Vs + slot * TK * 128;
            const int tb = kstart + it * TK + kg * KPW;   // position of warp's first key

            float sfr[NT][4];
    #pragma unroll
            for (int n = 0; n < NT; ++n) {
                sfr[n][0] = sfr[n][1] = sfr[n][2] = sfr[n][3] = 0.f;
                int kk = kg * KPW + n * 8 + g;
                uint4 kr = *reinterpret_cast<const uint4*>(Kt + kk * 128 + (((h * 4 + t) ^ ((kk & 1) << 2)) << 4));
                mma_fp8(sfr[n], qa.x, qb.x, qa.y, qb.y, kr.x, kr.y);
                mma_fp8(sfr[n], qa.z, qb.z, qa.w, qb.w, kr.z, kr.w);
            }
            // mask needed?
            const int tlast = tb + KPW - 1;
            bool need_mask = (tlast >= kend) || (tlast > seq) || (win && tb <= seq + (L - 1) - win);
            float mxA = -INFINITY, mxB = -INFINITY;
    #pragma unroll
            for (int n = 0; n < NT; ++n) {
    #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float v = sfr[n][e] * sc;
                    if (need_mask) {
                        int kp = tb + n * 8 + 2 * t + (e & 1);
                        int pr = (e < 2) ? posA : posB;
                        bool ok = (kp < kend) && (kp <= pr) && (!win || kp > pr - win);
                        v = ok ? v : -INFINITY;
                    }
                    sfr[n][e] = v;
                }
                mxA = fmaxf(mxA, fmaxf(sfr[n][0], sfr[n][1]));
                mxB = fmaxf(mxB, fmaxf(sfr[n][2], sfr[n][3]));
            }
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 1));
            mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 2));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 1));
            mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 2));
            float mnA = fmaxf(mA, mxA), mnB = fmaxf(mB, mxB);
            float muA = (mnA == -INFINITY) ? 0.f : mnA - 8.f;
            float muB = (mnB == -INFINITY) ? 0.f : mnB - 8.f;
            float alA = ex2(mA - 8.f - muA), alB = ex2(mB - 8.f - muB);
            mA = mnA; mB = mnB;
            lA *= alA; lB *= alB;
    #pragma unroll
            for (int i = 0; i < 8; ++i) { o[i][0] *= alA; o[i][1] *= alA; o[i][2] *= alB; o[i][3] *= alB; }
    #pragma unroll
            for (int n = 0; n < NT; ++n) {
                sfr[n][0] = ex2(sfr[n][0] - muA);
                sfr[n][1] = ex2(sfr[n][1] - muA);
                sfr[n][2] = ex2(sfr[n][2] - muB);
                sfr[n][3] = ex2(sfr[n][3] - muB);
                lA += sfr[n][0] + sfr[n][1];
                lB += sfr[n][2] + sfr[n][3];
            }
    #pragma unroll
            for (int m = 0; m < NSTEP; ++m) {
                uint32_t a0 = pack_e4m3x4(sfr[4 * m][0], sfr[4 * m][1], sfr[4 * m + 1][0], sfr[4 * m + 1][1]);
                uint32_t a1 = pack_e4m3x4(sfr[4 * m][2], sfr[4 * m][3], sfr[4 * m + 1][2], sfr[4 * m + 1][3]);
                uint32_t a2 = pack_e4m3x4(sfr[4 * m + 2][0], sfr[4 * m + 2][1], sfr[4 * m + 3][0], sfr[4 * m + 3][1]);
                uint32_t a3 = pack_e4m3x4(sfr[4 * m + 2][2], sfr[4 * m + 2][3], sfr[4 * m + 3][2], sfr[4 * m + 3][3]);
                const int kbase = kg * KPW + m * 32 + (lane >> 3) * 8 + (lane & 7);   // this lane's row address
                const uint32_t vrow = smem_u32(Vt + kbase * 128);
    #pragma unroll
                for (int db = 0; db < 4; ++db) {
                    uint32_t r0, r1, r2, r3;
                    ldsm_x4_t(vrow + (((h * 4 + db) ^ (lane & 7)) << 4), r0, r1, r2, r3);
                    uint32_t b0e = __byte_perm(r0, r1, 0x6420), b0o = __byte_perm(r0, r1, 0x7531);
                    uint32_t b1e = __byte_perm(r2, r3, 0x6420), b1o = __byte_perm(r2, r3, 0x7531);
                    mma_fp8(o[2 * db], a0, a1, a2, a3, b0e, b1e);
                    mma_fp8(o[2 * db + 1], a0, a1, a2, a3, b0o, b1o);
                }
            }
        }
        cp_wait<0>();
        const float vsc_e = *p.v_scale;   // for the cluster epilogue: issued before the key-group merge

        lA += __shfl_xor_sync(0xffffffff, lA, 1);
        lA += __shfl_xor_sync(0xffffffff, lA, 2);
        lB += __shfl_xor_sync(0xffffffff, lB, 1);
        lB += __shfl_xor_sync(0xffffffff, lB, 2);

        if (KG > 1) {
            // merge the key groups inside the CTA (register-layout dump, kg 0 merges)
            __syncthreads();
            float* red = reinterpret_cast<float*>(smem);
            if (kg > 0) {
                float* d = red + ((kg * (2 * MT) + rem) * 36) * 32 + lane;
    #pragma unroll
                for (int i = 0; i < 8; ++i)
    #pragma unroll
                    for (int e = 0; e < 4; ++e) d[(i * 4 + e) * 32] = o[i][e];
                d[32 * 32] = mA; d[33 * 32] = mB; d[34 * 32] = lA; d[35 * 32] = lB;
            }
            __syncthreads();
            if (kg == 0) {
    #pragma unroll
            for (int k = 1; k < KG; ++k) {
                const float* d = red + ((k * (2 * MT) + rem) * 36) * 32 + lane;
                float mA2 = d[32 * 32], mB2 = d[33 * 32];
                float nA = fmaxf(mA, mA2), nB = fmaxf(mB, mB2);
                float w1A = (mA == -INFINITY) ? 0.f : ex2(mA - nA), w2A = (mA2 == -INFINITY) ? 0.f : ex2(mA2 - nA);
                float w1B = (mB == -INFINITY) ? 0.f : ex2(mB - nB), w2B = (mB2 == -INFINITY) ? 0.f : ex2(mB2 - nB);
    #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    o[i][0] = o[i][0] * w1A + d[(i * 4 + 0) * 32] * w2A;
                    o[i][1] = o[i][1] * w1A + d[(i * 4 + 1) * 32] * w2A;
                    o[i][2] = o[i][2] * w1B + d[(i * 4 + 2) * 32] * w2B;
                    o[i][3] = o[i][3] * w1B + d[(i * 4 + 3) * 32] * w2B;
                }
                lA = lA * w1A + d[34 * 32] * w2A;
                lB = lB * w1B + d[35 * 32] * w2B;
                mA = nA; mB = nB;
            }
            }
        }
        static_assert(L == 1, "decode kernel epilogue assumes one token");
        if (csize == 1) {
            if (kg == 0) {
                const int NSP = p.nsplit;
                int R = (b * L + tokA) * hq + hp * 16 + h * 8 + g;
                float4* dst = reinterpret_cast<float4*>(p.ws_o + ((size_t)R * NSP + s) * 64 + 4 * t);
    #pragma unroll
                for (int db = 0; db < 4; ++db) dst[4 * db] = make_float4(o[2 * db][0], o[2 * db + 1][0], o[2 * db][1], o[2 * db + 1][1]);
                if (t == 0) p.ws_ml[(size_t)R * NSP + s] = make_float2(mA, lA);
            }
            return;
        }
        float* part = reinterpret_cast<float*>(smem + 40960);   // [16][68], clear of the KG-merge area
        if (kg == 0) {
            const int r = h * 8 + g;
            float4* dst = reinterpret_cast<float4*>(part + r * 68 + 4 + 4 * t);
    #pragma unroll
            for (int db = 0; db < 4; ++db) dst[4 * db] = make_float4(o[2 * db][0], o[2 * db + 1][0], o[2 * db][1], o[2 * db + 1][1]);
            if (t == 0) *reinterpret_cast<float2*>(part + r * 68) = make_float2(mA, lA);
        }
        cluster_epilogue<16, L>(p, csize, outp, part, reinterpret_cast<float*>(smem + SMEM_RECV), b, hp, s, warp, lane, gate, vsc_e);
    }

    // ---- wgmma helpers ----
    DEVI uint64_t make_desc(uint32_t saddr, uint32_t sbo, uint32_t swz) {
        uint64_t d = (uint64_t)((saddr & 0x3FFFF) >> 4);
        d |= (uint64_t)1 << 16;
        d |= (uint64_t)((sbo & 0x3FFFF) >> 4) << 32;
        d |= (uint64_t)swz << 62;
        return d;
    }
    DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
    DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
    template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
    DEVI void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
    DEVI void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
    DEVI void reg_fence(float* d) {
    #pragma unroll
        for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
    }

    DEVI void wgmma_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
        asm volatile(
            "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
            "%32, %33, p, 1, 1;\n}\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
              "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
              "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
              "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
            : "l"(da), "l"(db), "r"(scale_d));
    }
    DEVI void wgmma_rs(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
            "{%32,%33,%34,%35}, %36, 1, 1, 1;\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
              "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
              "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
              "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
    }

    // One CTA = (split, kv-head pair, request). Warpgroup h handles kv head h of the pair:
    // 64 rows = (token j, head hg) at row j*8+hg (L=1: rows 0..7 valid).
    // S = Q K^T (wgmma SS, fp8), softmax in registers, O += P V (wgmma RS, V transposed to K-major).
    template <int L, int STAGES>
    __global__ void __launch_bounds__(256, 2) attn_wg(Params p) {
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
        constexpr int TK = 64;
        constexpr int ROWS = L * 16;
        extern __shared__ uint8_t smem_raw[];
        const uint32_t raw_u32 = smem_u32(smem_raw);
        uint8_t* smem = smem_raw + (((raw_u32 + 1023) & ~1023u) - raw_u32);
        uint8_t* Ks = smem;                          // [STAGES][64][128]  SW128
        uint8_t* Vs = Ks + STAGES * 8192;            // [STAGES][64][128]  SW128
        uint8_t* Vt = Vs + STAGES * 8192;            // [2][64 dims][64 keys] SW64
        uint8_t* Qs = Vt + 8192;                     // [64 rows][128] SW128
        float* cs_tab = (float*)(Qs + 8192);
        float* sn_tab = cs_tab + L * 32;

        const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
        const int s = blockIdx.x, hp = blockIdx.y, b = blockIdx.z;
        const int hq = p.hq, hkv = p.hkv;
        const int qkv_stride = (2 * hq + 2 * hkv) * 64;
        const int row_bytes = hkv * 64;

        const int seq = p.seq_lens[b];
        const int lo = p.window ? max(0, seq - p.window + 1) : 0;
        const int ncached = seq - lo;
        const int chunk = (ncached + p.nsplit - 1) / p.nsplit;
        const bool last = (s == p.nsplit - 1);
        const int kstart = min(lo + s * chunk, seq);
        const int kend = last ? seq + L : min(lo + (s + 1) * chunk, seq);
        const int nkeys = max(kend - kstart, 0);
        const int ntiles = (nkeys + TK - 1) / TK;
        // issue every query-row load up front (one DRAM round trip instead of ROWS/8)
        __nv_bfloat162 qpre[ROWS / 8];
    #pragma unroll
        for (int k = 0; k < ROWS / 8; ++k) {
            const int r = warp + 8 * k;
            qpre[k] = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)(b * L + (r >> 4)) * qkv_stride + (hp * 16 + (r & 15)) * 64 + 2 * lane);
        }

        // ---- loader: warp w loads keys [w*8, w*8+8) of a tile, K and V rows (16 rows x 128B) ----
        constexpr int KW = TK / 8;
        const int* ptab = p.page_table + (size_t)b * p.pt_stride;
        // raw page-table entry (int32, no dependent math so the load stays in flight); -1 = no key
        auto load_idx = [&](int tile) -> int {
            int idx = -1;
            if (lane < KW && tile < ntiles) {
                int pos = kstart + tile * TK + warp * KW + lane;
                if (pos < kend) idx = ptab[p.page_size == 1 ? pos : pos / p.page_size];
            }
            return idx;
        };
        auto issue = [&](int tile, int pidx) {
            if (tile < ntiles) {
                int64_t idx = pidx;
                if (p.page_size != 1 && pidx >= 0) {
                    int pos = kstart + tile * TK + warp * KW + lane;
                    idx = (int64_t)pidx * p.page_size + pos % p.page_size;
                }
                int slot = tile % STAGES;
                const int c = lane & 7;
    #pragma unroll
                for (int i = 0; i < KW / 2; ++i) {
                    int r = 4 * i + (lane >> 3);
                    int key = r % KW;
                    bool isv = r >= KW;
                    int64_t row = __shfl_sync(0xffffffff, idx, key);
                    int kk = warp * KW + key;
                    uint8_t* dst = (isv ? Vs : Ks) + slot * 8192 + kk * 128 + ((c ^ (kk & 7)) << 4);
                    const uint8_t* src = (isv ? p.v_cache : p.k_cache) + (row >= 0 ? row : 0) * row_bytes + hp * 128 + c * 16;
                    cp_async16(smem_u32(dst), src, row >= 0 ? 16 : 0);
                }
            }
            cp_commit();
        };

        int idx = -1;
        if (!last) {
            idx = load_idx(0);
    #pragma unroll
            for (int st = 0; st < STAGES - 1; ++st) {
                int nidx = load_idx(st + 1);
                issue(st, idx);
                idx = nidx;
            }
        }
        // zero Q (rows beyond L*8 stay zero)
        reinterpret_cast<uint4*>(Qs)[tid * 2] = make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(Qs)[tid * 2 + 1] = make_uint4(0, 0, 0, 0);
        if (p.inv_freq) {
            for (int i = tid; i < L * 32; i += 256) {
                int j = i >> 5, f = i & 31;
                float ang = (float)p.positions[b * L + j] * p.inv_freq[f];
                float sv, cv;
                sincosf(ang, &sv, &cv);
                cs_tab[i] = cv; sn_tab[i] = sv;
            }
        }
        __syncthreads();
    #pragma unroll
        for (int k = 0; k < ROWS / 8; ++k) {
            const int r = warp + 8 * k;
            int j = r >> 4, hl = r & 15;
            __nv_bfloat162 v2 = qpre[k];
            float x0 = __bfloat162float(v2.x), x1 = __bfloat162float(v2.y);
            float ss = x0 * x0 + x1 * x1;
    #pragma unroll
            for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
            float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            x0 *= rn; x1 *= rn;
            if (p.inv_freq) {
                float c = cs_tab[j * 32 + lane], sn = sn_tab[j * 32 + lane];
                float y0 = x0 * c - x1 * sn, y1 = x0 * sn + x1 * c;
                x0 = y0; x1 = y1;
            }
            int h = hl >> 3, qr = j * 8 + (hl & 7);
            int off = qr * 128 + ((((h * 4 + (lane >> 3)) ^ (qr & 7))) << 4) + (lane & 7) * 2;
            *reinterpret_cast<uint16_t*>(Qs + off) = pack_e4m3x2(x0, x1);
        }
        if (last) {
            const float ks = 1.f / *p.k_scale, vs = 1.f / *p.v_scale;
            for (int r = warp; r < L * 2; r += 8) {
                int j = r >> 1, hh = hp * 2 + (r & 1);
                const __nv_bfloat16* base = p.qkv + (size_t)(b * L + j) * qkv_stride;
                __nv_bfloat162 k2 = *reinterpret_cast<const __nv_bfloat162*>(base + hq * 64 + hh * 64 + 2 * lane);
                __nv_bfloat162 v2 = *reinterpret_cast<const __nv_bfloat162*>(base + (hq + hkv) * 64 + hh * 64 + 2 * lane);
                float x0 = __bfloat162float(k2.x), x1 = __bfloat162float(k2.y);
                float ss = x0 * x0 + x1 * x1;
    #pragma unroll
                for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
                float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
                x0 *= rn; x1 *= rn;
                if (p.inv_freq) {
                    float c = cs_tab[j * 32 + lane], sn = sn_tab[j * 32 + lane];
                    float y0 = x0 * c - x1 * sn, y1 = x0 * sn + x1 * c;
                    x0 = y0; x1 = y1;
                }
                int64_t row = p.cache_loc[b * L + j];
                *reinterpret_cast<uint16_t*>(p.k_cache + row * row_bytes + hh * 64 + 2 * lane) = pack_e4m3x2(x0 * ks, x1 * ks);
                *reinterpret_cast<uint16_t*>(p.v_cache + row * row_bytes + hh * 64 + 2 * lane) =
                    pack_e4m3x2(__bfloat162float(v2.x) * vs, __bfloat162float(v2.y) * vs);
            }
            __threadfence();
        }
        fence_async_smem();
        __syncthreads();

        if (last) {
            idx = load_idx(0);
    #pragma unroll
            for (int st = 0; st < STAGES - 1; ++st) {
                int nidx = load_idx(st + 1);
                issue(st, idx);
                idx = nidx;
            }
        }
        const int h = warp >> 2;      // kv head in pair == warpgroup
        const int wq = warp & 3;      // warp in warpgroup: rows 16wq..16wq+15
        const int g = lane >> 2, t = lane & 3;
        const int tokA = (L == 1) ? 0 : 2 * wq;
        const int tokB = (L == 1) ? 0 : 2 * wq + 1;
        const bool active = (L == 8) || (wq == 0);
        const int posA = seq + tokA, posB = seq + tokB;
        const int win = p.window;
        const float sc = p.score_scale * (*p.k_scale);

        const uint32_t qs_u = smem_u32(Qs);
        const uint32_t ks_u = smem_u32(Ks);
        const uint32_t vt_u = smem_u32(Vt) + h * 4096;
        uint8_t* vt_h = Vt + h * 4096;

        float o[32];
    #pragma unroll
        for (int i = 0; i < 32; ++i) o[i] = 0.f;
        float sfr[32];
        float mA = -INFINITY, mB = -INFINITY, lA = 0.f, lB = 0.f;


        for (int it = 0; it < ntiles; ++it) {
            cp_wait<STAGES - 2>();
            fence_async_smem();
            __syncthreads();
            {
                int nidx = load_idx(it + STAGES);
                issue(it + STAGES - 1, idx);
                idx = nidx;
            }
            const int slot = it % STAGES;
            // S = Q K^T
            wg_fence();
            {
                uint64_t da0 = make_desc(qs_u + h * 64, 1024, 1);
                uint64_t db0 = make_desc(ks_u + slot * 8192 + h * 64, 1024, 1);
                wgmma_ss(sfr, da0, db0, 0);
                uint64_t da1 = make_desc(qs_u + h * 64 + 32, 1024, 1);
                uint64_t db1 = make_desc(ks_u + slot * 8192 + h * 64 + 32, 1024, 1);
                wgmma_ss(sfr, da1, db1, 1);
            }
            wg_commit();
            // V^T for this tile (head h): warp wq handles dims 16wq..16wq+15
            {
                const uint8_t* vtile = Vs + slot * 8192;
    #pragma unroll
                for (int blk = 0; blk < 2; ++blk) {
                    int key = blk * 32 + lane;   // (lane>>3)*8 + (lane&7)
                    uint32_t addr = smem_u32(vtile + key * 128 + ((((h * 4 + wq) ^ (lane & 7))) << 4));
                    uint32_t r0, r1, r2, r3;
                    ldsm_x4_t(addr, r0, r1, r2, r3);
                    uint32_t w[4] = {__byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531),
                                     __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531)};
    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        int d = 16 * wq + 2 * g + (q & 1);
                        int kb = blk * 32 + (q >> 1) * 16 + 4 * t;
                        *reinterpret_cast<uint32_t*>(vt_h + d * 64 + ((((kb >> 4) ^ ((d >> 1) & 3))) << 4) + (kb & 15)) = w[q];
                    }
                }
            }
            fence_async_smem();
            named_bar(1 + h, 128);
            wg_wait<0>();
            reg_fence(sfr);

            uint32_t pa[2][4];
            if (active) {
                const int tb = kstart + it * TK;
                const bool need_mask = (tb + TK - 1 >= kend) || (tb + TK - 1 > seq) || (win && tb <= seq + (L - 1) - win);
                if (need_mask) {
    #pragma unroll
                    for (int n = 0; n < 8; ++n) {
    #pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            int kp = tb + n * 8 + 2 * t + (e & 1);
                            int pr = (e < 2) ? posA : posB;
                            bool ok = (kp < kend) && (kp <= pr) && (!win || kp > pr - win);
                            sfr[4 * n + e] = ok ? sfr[4 * n + e] : -INFINITY;
                        }
                    }
                }
                float mxA = fmaxf(sfr[0], sfr[1]), mxB = fmaxf(sfr[2], sfr[3]);
    #pragma unroll
                for (int n = 1; n < 8; ++n) {
                    mxA = fmaxf(mxA, fmaxf(sfr[4 * n], sfr[4 * n + 1]));
                    mxB = fmaxf(mxB, fmaxf(sfr[4 * n + 2], sfr[4 * n + 3]));
                }
                mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 1));
                mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 2));
                mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 1));
                mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 2));
                const float mnA = fmaxf(mA, mxA * sc), mnB = fmaxf(mB, mxB * sc);
                const float alA = (mA == -INFINITY) ? 0.f : ex2(mA - mnA);
                const float alB = (mB == -INFINITY) ? 0.f : ex2(mB - mnB);
                mA = mnA; mB = mnB;
                const float bA = (mA == -INFINITY) ? 0.f : 8.f - mA;
                const float bB = (mB == -INFINITY) ? 0.f : 8.f - mB;
    #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    o[4 * n] *= alA; o[4 * n + 1] *= alA; o[4 * n + 2] *= alB; o[4 * n + 3] *= alB;
                }
                float sA = 0.f, sB = 0.f;
    #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    sfr[4 * n] = ex2(fmaf(sfr[4 * n], sc, bA));
                    sfr[4 * n + 1] = ex2(fmaf(sfr[4 * n + 1], sc, bA));
                    sfr[4 * n + 2] = ex2(fmaf(sfr[4 * n + 2], sc, bB));
                    sfr[4 * n + 3] = ex2(fmaf(sfr[4 * n + 3], sc, bB));
                    sA += sfr[4 * n] + sfr[4 * n + 1];
                    sB += sfr[4 * n + 2] + sfr[4 * n + 3];
                }
                lA = lA * alA + sA; lB = lB * alB + sB;
    #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const float* s0 = sfr + 16 * m;
                    pa[m][0] = pack_e4m3x4(s0[0], s0[1], s0[4], s0[5]);
                    pa[m][1] = pack_e4m3x4(s0[2], s0[3], s0[6], s0[7]);
                    pa[m][2] = pack_e4m3x4(s0[8], s0[9], s0[12], s0[13]);
                    pa[m][3] = pack_e4m3x4(s0[10], s0[11], s0[14], s0[15]);
                }
            } else {
    #pragma unroll
                for (int m = 0; m < 2; ++m) pa[m][0] = pa[m][1] = pa[m][2] = pa[m][3] = 0u;
            }
            // O += P V
            wg_fence();
            wgmma_rs(o, pa[0][0], pa[0][1], pa[0][2], pa[0][3], make_desc(vt_u, 512, 2));
            wgmma_rs(o, pa[1][0], pa[1][1], pa[1][2], pa[1][3], make_desc(vt_u + 32, 512, 2));
            wg_commit();
            wg_wait<0>();
            reg_fence(o);
        }
        cp_wait<0>();
        if (!active) return;

        lA += __shfl_xor_sync(0xffffffff, lA, 1);
        lA += __shfl_xor_sync(0xffffffff, lA, 2);
        lB += __shfl_xor_sync(0xffffffff, lB, 1);
        lB += __shfl_xor_sync(0xffffffff, lB, 2);

        const int NSP = p.nsplit;
        const int head = hp * 16 + h * 8 + g;
        {
            int R = (b * L + tokA) * hq + head;
            float* dst = p.ws_o + ((size_t)R * NSP + s) * 64 + 2 * t;
    #pragma unroll
            for (int n = 0; n < 8; ++n) *reinterpret_cast<float2*>(dst + 8 * n) = make_float2(o[4 * n], o[4 * n + 1]);
            if (t == 0) p.ws_ml[(size_t)R * NSP + s] = make_float2(mA, lA);
        }
        if (L == 8) {
            int R = (b * L + tokB) * hq + head;
            float* dst = p.ws_o + ((size_t)R * NSP + s) * 64 + 2 * t;
    #pragma unroll
            for (int n = 0; n < 8; ++n) *reinterpret_cast<float2*>(dst + 8 * n) = make_float2(o[4 * n + 2], o[4 * n + 3]);
            if (t == 0) p.ws_ml[(size_t)R * NSP + s] = make_float2(mB, lB);
        }
    }


    DEVI void wgmma_ss16(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {
        asm volatile(
            "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1;\n}\n"
            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
              "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
            : "l"(da), "l"(db), "r"(scale_d));
    }
    DEVI void reg_fence16(uint32_t* d) {
    #pragma unroll
        for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(d[i]) :: "memory");
    }
    DEVI void wgmma_ss18(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {
        asm volatile(
            "{\n.reg .pred p;\nsetp.ne.b32 p, %20, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n72k32.f16.e4m3.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17}, %18, %19, p, 1, 1;\n}\n"
            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
              "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17])
            : "l"(da), "l"(db), "r"(scale_d));
    }
    DEVI void reg_fence18(uint32_t* d) {
    #pragma unroll
        for (int i = 0; i < 18; ++i) asm volatile("" : "+r"(d[i]) :: "memory");
    }
    DEVI uint32_t h2ex2(uint32_t x) { uint32_t y; asm volatile("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x)); return y; }
    DEVI uint32_t hfma2u(uint32_t a, uint32_t b, uint32_t c) { uint32_t d; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
    DEVI uint32_t hmax2u(uint32_t a, uint32_t b) { uint32_t d; asm("max.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
    DEVI uint32_t hadd2u(uint32_t a, uint32_t b) { uint32_t d; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
    DEVI uint32_t f2h2(float lo, float hi) { uint32_t d; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo)); return d; }
    DEVI float2 h22f(uint32_t x) { __half2 h = *reinterpret_cast<__half2*>(&x); return __half22float2(h); }
    DEVI uint32_t e8x2(uint32_t h2) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2)); return r; }

    // ---- mbarrier helpers ----
    DEVI void mbar_init(uint32_t a, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(count) : "memory"); }
    DEVI void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory"); }
    DEVI void mbar_cp_arrive(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(a) : "memory"); }
    DEVI void mbar_wait(uint32_t a, uint32_t parity) {
        asm volatile(
            "{\n.reg .pred P;\nWAIT_%=:\n"
            "mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1, 1000000;\n"
            "@!P bra WAIT_%=;\n}\n" :: "r"(a), "r"(parity) : "memory");
    }
    DEVI void cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
    DEVI void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }

    // ---- full-layer verify kernel, warp specialized: one CTA per (split, kv-head pair, request) ----
    // warps 0-3 / 4-7: consumer warpgroup of kv head 0 / 1 (64 rows = token j * 8 + q head); warp 8: producer.
    // The producer gathers whole 128-byte K and V rows (both heads) with cp.async into a STAGES-deep ring
    // (full / empty mbarriers); page-table entries reach smem VPD tiles ahead.  No RoPE (full layers), page 1.

    // 2^x for packed f16 x (x <= ~8), on the FMA/ALU pipes: x clamped to >= -14 (smaller values round to 0 in e4m3),
    // x = n + f with n = round(x), 2^f by a degree-2 polynomial (max rel. error 0.35%), 2^n built in the exponent bits.
    DEVI uint32_t hmul2u(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
    DEVI uint32_t hsub2u(uint32_t a, uint32_t b) { uint32_t d; asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
    DEVI uint32_t ex2_poly(uint32_t x) {
        x = hmax2u(x, 0xCB00CB00u);                  // -14
        const uint32_t t = hadd2u(x, 0x66006600u);   // x + 1536: rounds x to an integer n, bits 0x6600 + n
        const uint32_t n = hadd2u(t, 0xE600E600u);   // n
        const uint32_t f = hsub2u(x, n);             // [-0.5, 0.5]
        const uint32_t q = hfma2u(f, 0x33983398u, 0x399C399Cu);
        const uint32_t pp = hfma2u(q, f, 0x3C003C00u);
        const uint32_t pw = (t << 10) + 0x3A683C00u; // per half (n + 15) << 10 = 2^n
        return hmul2u(pp, pw);
    }
    #ifndef VPOLY
    #define VPOLY 0x0
    #endif

    // O (64 dims) plus 8 columns of fp8 ones in V^T: columns 64-71 accumulate the row sum of P
    DEVI void reg_fence36(float* d) {
    #pragma unroll
        for (int i = 0; i < 36; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
    }
    DEVI void wgmma_rs72(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
            "{%36,%37,%38,%39}, %40, 1, 1, 1;\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
    }
    DEVI void wgmma_rs16q(uint32_t* d, const uint32_t* a, uint64_t db) {
        asm volatile(
            "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
    }
    DEVI void wgmma_rs16qz(uint32_t* d, const uint32_t* a, uint64_t db) {
        asm volatile(
            "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1;\n}\n"
            : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(0));
    }
    constexpr int VPD = 6, VIR = 8;
    constexpr int VP_STAGES = 4, NUM_SMS_C = 132;
    constexpr int VNT = 2, VTD = 3;   // XP: V^T ring slots; the producer transposes tile T - VTD at iteration T
    template <int STAGES>
    constexpr size_t smem_v_bytes() { return 1024 + (size_t)STAGES * 16384 + 9216 + 8192 + 2048 + VIR * 256 + 2 * STAGES * 8 + 2048; }

    __device__ unsigned g_cnt[2][4096];
    DEVI unsigned ld_acq_gpu(const unsigned* a) { unsigned v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory"); return v; }
    DEVI void group_signal(unsigned gid) { __threadfence(); atomicAdd(&g_cnt[0][gid], 1u); }
    // full layers: relabel blockIdx.z -> request so that CTAs sharing an SM (block ids k, k + #SMs) get complementary
    // lengths: positions 0.. take the longer-than-mean ones (index order), the rest the shorter ones (O(log) cost)
    DEVI int cls_perm_(const int* seq_lens, int z, int Bn, int lane) {
        const int sv = lane < Bn ? seq_lens[lane] : 0;
        int sum = sv;
    #pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
        const bool lg = lane < Bn && sv * Bn > sum;
        const unsigned Lm = __ballot_sync(0xffffffff, lg), Sm = __ballot_sync(0xffffffff, lane < Bn && !lg);
        const int nL = __popc(Lm);
        const unsigned M = z < nL ? Lm : Sm;
        const int n = z < nL ? z : z - nL;
        const unsigned lt = (1u << lane) - 1u;
        return __ffs(__ballot_sync(0xffffffff, ((M >> lane) & 1u) && __popc(M & lt) == n)) - 1;
    }
    // rank by length (16-bit keys, two per shuffle): z < B/2 takes the z-th longest, z >= B/2 the (z - B/2)-th shortest
    DEVI int pair_perm16_(const int* seq_lens, int z, int Bn, int lane) {
        const int sv = lane < Bn ? seq_lens[lane] : -1;
        const unsigned key = lane < Bn ? ((unsigned)min(sv >> 6, 2047) << 5) | (unsigned)(31 - lane) : 0u;   // larger = earlier
        const unsigned w = key | (__shfl_xor_sync(0xffffffff, key, 16) << 16);   // lanes 0..15: keys of lane and lane + 16
        int rk = 0;
    #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const unsigned x = __shfl_sync(0xffffffff, w, i);
            rk += ((x & 0xffffu) > key) + ((x >> 16) > key);
        }
        const int h = Bn >> 1;
        const int t = z < h ? z : Bn - 1 - (z - h);
        return __ffs(__ballot_sync(0xffffffff, lane < Bn && rk == t)) - 1;
    }
    // length rank of the batch entries through a per-warp smem copy of the keys (8 broadcast vector reads; no shuffle chain):
    // z < B/2 takes the z-th longest entry, z >= B/2 the (z - B/2)-th shortest.  Blocks k and ~k + 128 share an SM.
    DEVI int pair_perm_s_(const int* seq_lens, int z, int Bn, int lane, unsigned* scr) {
        const int sv = lane < Bn ? seq_lens[lane] : -1;
        const unsigned key = lane < Bn ? ((unsigned)max(sv, 0) << 5) | (unsigned)(31 - lane) : 0u;   // larger = earlier
        scr[lane] = key;
        __syncwarp();
        const uint32_t sa = smem_u32(scr);
        int rk = 0;
    #pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned x0, x1, x2, x3;
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3) : "r"(sa + 16 * i));
            rk += (x0 > key) + (x1 > key) + (x2 > key) + (x3 > key);
        }
        const int h = Bn >> 1;
        const int t = z < h ? z : Bn - 1 - (z - h);
        return __ffs(__ballot_sync(0xffffffff, lane < Bn && rk == t)) - 1;
    }
    template <int STAGES, int U, bool WIN, bool SEM = false, bool PP = false>
    __global__ void __launch_bounds__(320, PP ? 1 : 2) attn_v(Params p) {
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
        constexpr int TK = 64, L = 8;
        extern __shared__ uint8_t smem_raw[];
        const uint32_t raw_u32 = smem_u32(smem_raw);
        uint8_t* smem = smem_raw + (((raw_u32 + 1023) & ~1023u) - raw_u32);
        uint8_t* Ks = smem;                          // [STAGES][64 keys][128B] SW128
        uint8_t* Vs = Ks + STAGES * 8192;            // [STAGES][64 keys][128B] SW128
        uint8_t* Vt = Vs + STAGES * 8192;            // [2 heads][72 dims][64 keys] SW64, dims 64-71 = 1.0
        uint8_t* Qs = Vt + 9216;                     // [64 rows][128B] SW128 (head h at byte 64h)
        uint8_t* stK = Qs + 8192;                    // [L][128B] new-token K (both heads), then V
        uint8_t* stV = stK + L * 128;
        int* idx_ring = reinterpret_cast<int*>(stV + L * 128);   // [VIR][64]
        uint64_t* bars = reinterpret_cast<uint64_t*>(idx_ring + VIR * 64);   // full[STAGES], empty[STAGES]
        const uint32_t bar_u = smem_u32(bars);
        float* rtab = reinterpret_cast<float*>(bars + 2 * STAGES);   // WIN: cos [L][32], sin [L][32]
        uint8_t* Vt2 = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(rtab + 512) + 1023) & ~(uintptr_t)1023);   // PP: 2nd V^T buffer
        const uint32_t vtdl = smem_u32(Vt2) - smem_u32(Vt);
        constexpr bool XP = (WIN && !PP) || (U == 1 && !WIN && !PP && !SEM);   // producer warps transpose V
        constexpr bool TWO = !WIN && !PP && U == STAGES && (STAGES % 2) == 0;   // 128 keys per consumer step
        constexpr int VPDk = TWO ? 4 : VPD;   // page-table prefetch distance (tiles)
        const uint32_t vfb = smem_u32(rtab + 512);   // XP: vfull[VNT][2] (count 1), vempty[VNT][2] (count 4)
        uint8_t* VtX = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(rtab + 512 + 16) + 1023) & ~(uintptr_t)1023);   // XP: V^T slot 1
        const uint32_t vtxl = smem_u32(VtX) - smem_u32(Vt);

        const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
        const int s = blockIdx.x, hp = blockIdx.y;
        const int b = (!WIN && !PP && U == STAGES && gridDim.z <= 32) ? pair_perm_s_(p.seq_lens, blockIdx.z, gridDim.z, lane, reinterpret_cast<unsigned*>(Ks) + 32 * warp) : blockIdx.z;
        const int hq = p.hq, hkv = p.hkv;
        const int qkv_stride = (2 * hq + 2 * hkv) * 64;
        const int row_bytes = hkv * 64;

        const int seq = p.seq_lens[b];
        const bool last = (s == p.nsplit - 1);
        const int lo = WIN ? max(0, seq - p.window + 1) : 0;
        // WIN: the last split holds only the newest TK - L cached keys + the L new tokens (one staged tile)
        const int ncl = (WIN && p.nsplit > 1) ? min(seq - lo, TK - L) : 0;
        const int nsr = (WIN && p.nsplit > 1) ? p.nsplit - 1 : p.nsplit;
        const int chunk = ((((seq - lo - ncl) + nsr - 1) / nsr) + TK - 1) / TK * TK;
        const int kstart = (last && WIN && p.nsplit > 1) ? seq - ncl : min(lo + s * chunk, seq - ncl);
        const int kend = last ? seq + L : min(lo + (s + 1) * chunk, seq - ncl);
        float angv = 0.f;
        if (WIN && tid < 256) angv = (float)p.positions[b * L + (tid >> 5)] * p.inv_freq[tid & 31];
        const int nkeys = max(kend - kstart, 0);
        const int ntiles = (nkeys + TK - 1) / TK;
        constexpr int SP_ = 4, SCAP_ = 3072;
        const int nfullv = (min(kend, seq) - kstart) / TK;
        const int nsv = (TWO && p.page_size == 1 && (p.pt_stride & 3) == 0 && nfullv > SP_) ? min(nfullv - SP_, SCAP_ / TK) : 0;
        uint32_t dsz_;
        asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(dsz_));
        int* soff = reinterpret_cast<int*>(smem_raw + dsz_ - 12816);   // [65] bucket starts, then cursors [64], flag
        int* scur = soff + 65;
        int* sflag = scur + 64;
        int* slist = reinterpret_cast<int*>(smem_raw + dsz_ - 12816 + 528);

        if (tid == 256) {
            for (int i = 0; i < STAGES; ++i) { mbar_init(bar_u + 8 * i, 64); mbar_init(bar_u + 8 * (STAGES + i), XP ? 8 : 2); }
            if constexpr (XP) for (int i = 0; i < 2 * VNT; ++i) { mbar_init(vfb + 8 * i, 1); mbar_init(vfb + 8 * (2 * VNT + i), 4); }
            asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        }
        if (tid < 256) {  // the ones rows of both heads' V^T (4 bytes each)
            *reinterpret_cast<uint32_t*>(Vt + (tid >> 7) * 4608 + 4096 + (tid & 127) * 4) = 0x38383838u;
            if constexpr (PP || TWO) *reinterpret_cast<uint32_t*>(Vt2 + (tid >> 7) * 4608 + 4096 + (tid & 127) * 4) = 0x38383838u;
            if constexpr (XP) *reinterpret_cast<uint32_t*>(VtX + (tid >> 7) * 4608 + 4096 + (tid & 127) * 4) = 0x38383838u;
        }
        __syncthreads();

        if (warp >= 8) {
            const int pw = warp - 8;   // producer warp: keys 32pw .. 32pw+31 of each tile
            // ---------------- producer ----------------
            const int* ptab = p.page_table + (size_t)b * p.pt_stride + kstart;
            const uint32_t ring_u = smem_u32(idx_ring);
            bool srt_ok = false;
            auto issue_idx = [&](int tile) {   // 64 page-table entries of a tile -> ring slot (zero beyond the keys)
                if (tile < ntiles && !(srt_ok && tile >= SP_ && tile < SP_ + nsv)) {
                    const int k0 = tile * TK + pw * 32 + lane;
                    const uint32_t d = ring_u + ((tile % VIR) * 64 + pw * 32 + lane) * 4;
                    cp_async4(d, ptab + (k0 < nkeys ? k0 : 0), k0 < nkeys ? 4 : 0);
                }
            };
    #pragma unroll
            for (int t = 0; t < VPDk; ++t) { issue_idx(t); cp_commit(); }
            const int c = lane & 7, rsub = pw * 4 + (lane >> 3);   // lane: 16B chunk c of keys rsub*8 + i
            const uint64_t kb_u = reinterpret_cast<uint64_t>(p.k_cache + hp * 128 + c * 16);
            const uint64_t vb_u = reinterpret_cast<uint64_t>(p.v_cache + hp * 128 + c * 16);
            const uint32_t rbu = (uint32_t)row_bytes;
            const uint32_t ks_u = smem_u32(Ks) + rsub * 1024, vs_u = smem_u32(Vs) + rsub * 1024;
            const int cache_end = min(kend, seq);   // keys below come from the cache
            uint32_t dsw[8];   // smem offset of row rsub*16 + j (j < 8) of a slot, chunk c, 128B swizzle
    #pragma unroll
            for (int j = 0; j < 8; ++j) dsw[j] = j * 128 + ((c ^ j) << 4);
            uint32_t rbu2;
            asm volatile("mov.u32 %0, %1;" : "=r"(rbu2) : "r"(rbu));
            bool staged_ready = false;
            const uint32_t xg = lane >> 2, xt = lane & 3;
            const uint32_t xvt = smem_u32(Vt) + pw * 4608 + 2 * xg * 64 + 4 * xt;
            auto xpose = [&](int tt) {   // XP: V^T of head pw (the work of the 4 consumer warps)
                const int xs = tt % STAGES, xv = tt % VNT;
                if (tt >= VNT) mbar_wait(vfb + 8 * (2 * VNT + 2 * xv + pw), ((tt / VNT) - 1) & 1);
                mbar_wait(bar_u + 8 * xs, (tt / STAGES) & 1);
                const uint32_t vo = xv ? vtxl : 0u;
    #pragma unroll
                for (int wq = 0; wq < 4; ++wq) {
                    const uint32_t lb = smem_u32(Vs) + lane * 128 + (((pw * 4 + wq) ^ (lane & 7)) << 4) + xs * 8192;
    #pragma unroll
                    for (int blk = 0; blk < 2; ++blk) {
                        uint32_t r0, r1, r2, r3;
                        ldsm_x4_t(lb + blk * 4096, r0, r1, r2, r3);
                        const uint32_t w[4] = {__byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531),
                                               __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531)};
    #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const uint32_t m = blk * 2 + (q >> 1);
                            asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(xvt + wq * 1024 + ((m ^ (xg & 3)) << 4) + (q & 1) * 64 + vo), "r"(w[q]) : "memory");
                        }
                    }
                }
                fence_async_smem();
                __syncwarp();
                if (lane == 0) mbar_arrive(vfb + 8 * (2 * xv + pw));
            };
            for (int T = 0; T < ntiles; ++T) {
                if (T == max(0, ntiles - (TWO ? 4 : 8))) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
                const int slot = T % STAGES;
                if (TWO && nsv > 0 && T == SP_) { named_bar(10, 320); srt_ok = (*reinterpret_cast<volatile int*>(sflag) == 0); }
                if ((WIN || U == 1) && T == 1) named_bar(5, 320);
                if (TWO && !WIN && U != 1 && T == 2) named_bar(5, 320);   // queries first: later tiles wait for the prologue
                if (T >= STAGES) mbar_wait(bar_u + 8 * (STAGES + slot), ((T / STAGES) - 1) & 1);
                issue_idx(T + VPDk);
                cp_wait<VPDk - 1>();   // this tile's page-table entries have landed
                __syncwarp();
                const uint32_t ir = ring_u + ((T % VIR) * 64 + rsub * 8) * 4;
                int rows[8];
                if (srt_ok && T >= SP_ && T < SP_ + nsv) {
                    const uint32_t la = smem_u32(slist + (T - SP_) * TK + rsub * 8);
    #pragma unroll
                    for (int q = 0; q < 2; ++q)
                        asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(rows[4 * q]), "=r"(rows[4 * q + 1]), "=r"(rows[4 * q + 2]), "=r"(rows[4 * q + 3]) : "r"(la + 16 * q));
                } else {
    #pragma unroll
                for (int q = 0; q < 2; ++q)
                    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(rows[4 * q]), "=r"(rows[4 * q + 1]), "=r"(rows[4 * q + 2]), "=r"(rows[4 * q + 3]) : "r"(ir + 16 * q));
                }
                const int kpos0 = kstart + T * TK + rsub * 8;
                const uint32_t kso = ks_u + slot * 8192, vso = vs_u + slot * 8192;
                const bool staged = last && kstart + T * TK + TK > seq;   // warp-uniform
                if (!staged && kpos0 + 8 <= cache_end) {   // all 8 rows of this lane come from the cache
    #define VROW(I, OFF) { uint64_t ka, va; \
                        asm volatile("mad.wide.u32 %0, %1, %2, %3;" : "=l"(ka) : "r"(rows[I]), "r"(rbu), "l"(kb_u)); \
                        asm volatile("mad.wide.u32 %0, %1, %2, %3;" : "=l"(va) : "r"(rows[I]), "r"(rbu2), "l"(vb_u)); \
                        const uint32_t d = kso + dsw[(I) & 7]; \
                        asm volatile("cp.async.cg.shared.global.L2::128B [%0+" #OFF "], [%1], 16;\n" :: "r"(d), "l"(ka)); \
                        asm volatile("cp.async.cg.shared.global.L2::128B [%0+%2], [%1], 16;\n" :: "r"(d + STAGES * 8192), "l"(va), "n"(OFF)); }
                    VROW(0, 0) VROW(1, 0) VROW(2, 0) VROW(3, 0) VROW(4, 0) VROW(5, 0) VROW(6, 0) VROW(7, 0)
    #undef VROW
                    mbar_cp_arrive(bar_u + 8 * slot);
                } else if (!staged) {
    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int z = (kpos0 + i < cache_end) ? 16 : 0;
                        const uint64_t off = (uint64_t)(uint32_t)rows[i] * rbu;
                        const uint32_t dof = i * 128 + ((c ^ (i & 7)) << 4);
                        cp_async16(kso + dof, reinterpret_cast<const void*>(kb_u + off), z);
                        cp_async16(vso + dof, reinterpret_cast<const void*>(vb_u + off), z);
                    }
                    mbar_cp_arrive(bar_u + 8 * slot);
                } else {
                    if (!staged_ready) { named_bar(3, 320); staged_ready = true; }
    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int pos = kpos0 + i;
                        const uint32_t dof = i * 128 + ((c ^ (i & 7)) << 4);
                        if (pos >= seq && pos < kend) {
                            const int j = pos - seq;
                            *reinterpret_cast<uint4*>(Ks + slot * 8192 + rsub * 1024 + dof) = *reinterpret_cast<const uint4*>(stK + j * 128 + c * 16);
                            *reinterpret_cast<uint4*>(Vs + slot * 8192 + rsub * 1024 + dof) = *reinterpret_cast<const uint4*>(stV + j * 128 + c * 16);
                        } else {
                            const int z = (pos < cache_end) ? 16 : 0;
                            const uint64_t off = (uint64_t)(uint32_t)rows[i] * rbu;
                            cp_async16(kso + dof, reinterpret_cast<const void*>(kb_u + off), z);
                            cp_async16(vso + dof, reinterpret_cast<const void*>(vb_u + off), z);
                        }
                    }
                    cp_wait_all();
                    fence_async_smem();
                    mbar_arrive(bar_u + 8 * slot);
                }
                cp_commit();
                if constexpr (XP) {
                    if (T >= VTD) xpose(T - VTD);
                    named_bar(7, 64);   // both producer warps done with tile T - VTD before either reuses its slot
                }
            }
            if ((WIN || U == 1) && ntiles <= 1) named_bar(5, 320);
            if (TWO && !WIN && U != 1 && ntiles <= 2) named_bar(5, 320);
            if constexpr (XP) for (int tt = max(0, ntiles - VTD); tt < ntiles; ++tt) xpose(tt);
            cp_wait<0>();
            return;
        }

        // ---------------- consumers ----------------
        const int h = __shfl_sync(0xffffffff, warp >> 2, 0);    // kv head in pair == warpgroup (warp-uniform)
        const int wq = __shfl_sync(0xffffffff, warp & 3, 0);    // rows 16wq..16wq+15 = tokens 2wq, 2wq+1
        const int hl = lane & 15, hr = lane >> 4;
        const int hw = warp * 2 + hr;   // half-warp 0..15 = q head in pair
        // query rows: half-warp hw = q head hw of the pair, token k; 4 dims per lane
        uint2 qpre8[L];
    #pragma unroll
        for (int k = 0; k < L; ++k)
            qpre8[k] = *reinterpret_cast<const uint2*>(p.qkv + (size_t)(b * L + k) * qkv_stride + (hp * 16 + hw) * 64 + 4 * hl);
        uint2 kpre8 = make_uint2(0, 0), vpre8 = make_uint2(0, 0);
        int64_t loc = 0;
        const int jn = hw >> 1, hn = hw & 1;   // new token jn, kv head hn
        if (last) {
            const __nv_bfloat16* base = p.qkv + (size_t)(b * L + jn) * qkv_stride;
            kpre8 = *reinterpret_cast<const uint2*>(base + hq * 64 + (hp * 2 + hn) * 64 + 4 * hl);
            vpre8 = *reinterpret_cast<const uint2*>(base + (hq + hkv) * 64 + (hp * 2 + hn) * 64 + 4 * hl);
            loc = p.cache_loc[b * L + jn];
        }
        if constexpr (TWO) {
            if (nsv > 0) {
                if (tid < 64) scur[tid] = 0;
                if (tid == 0) *sflag = 0;
                named_bar(4, 256);
                const int n4 = nsv * (TK / 4);
                const int* srcv = p.page_table + (size_t)b * p.pt_stride + kstart + SP_ * TK;
                int vv4[3][4];
    #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    const int i = tid + 256 * j;
                    vv4[j][0] = vv4[j][1] = vv4[j][2] = vv4[j][3] = -1;
                    if (i < n4) asm volatile("ld.global.nc.v4.s32 {%0,%1,%2,%3}, [%4];\n" : "=r"(vv4[j][0]), "=r"(vv4[j][1]), "=r"(vv4[j][2]), "=r"(vv4[j][3]) : "l"(srcv + 4 * i));
                }
                int bad = 0;
    #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    const int* c4 = vv4[j];
    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int r = c4[q];
                        if (r >= 0) { if (r >= (1 << 22)) bad = 1; else atomicAdd(&scur[r >> 16], 1); }
                    }
                }
                if (bad) atomicOr(sflag, 1);
                named_bar(4, 256);
                if (warp == 0) {
                    const int h0 = scur[2 * lane], h1 = scur[2 * lane + 1];
                    int x = h0 + h1;
    #pragma unroll
                    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffff, x, o); if (lane >= o) x += y; }
                    const int ex = x - h0 - h1;
                    soff[2 * lane] = ex; soff[2 * lane + 1] = ex + h0;
                    if (lane == 31) soff[64] = x;
                }
                named_bar(4, 256);
                if (tid < 64) scur[tid] = soff[tid];
                named_bar(4, 256);
    #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    const int* c4 = vv4[j];
    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int r = c4[q];
                        if (r >= 0 && r < (1 << 22)) slist[atomicAdd(&scur[r >> 16], 1)] = r;
                    }
                }
                named_arrive(10, 320);
            }
        }
        if (WIN) {
            float sv, cv;
            sincosf(angv, &sv, &cv);
            rtab[tid] = cv; rtab[256 + tid] = sv;
            named_bar(4, 256);
        }
        {
            const int qh = hw >> 3;   // kv head of this q head
    #pragma unroll
            for (int k = 0; k < L; ++k) {
                const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qpre8[k].x));
                const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qpre8[k].y));
                float x0 = a01.x, x1 = a01.y, x2 = a23.x, x3 = a23.y;
                float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    #pragma unroll
                for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
                const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
                const int qr = k * 8 + (hw & 7);
                const int off = qr * 128 + ((((qh * 4 + (hl >> 2)) ^ (qr & 7))) << 4) + (hl & 3) * 4;
                x0 *= rn; x1 *= rn; x2 *= rn; x3 *= rn;
                if (WIN) {
                    const float2 cc = *reinterpret_cast<const float2*>(rtab + k * 32 + 2 * hl);
                    const float2 sn = *reinterpret_cast<const float2*>(rtab + 256 + k * 32 + 2 * hl);
                    const float y0 = x0 * cc.x - x1 * sn.x, y1 = x0 * sn.x + x1 * cc.x;
                    const float y2 = x2 * cc.y - x3 * sn.y, y3 = x2 * sn.y + x3 * cc.y;
                    x0 = y0; x1 = y1; x2 = y2; x3 = y3;
                }
                *reinterpret_cast<uint32_t*>(Qs + off) = (uint32_t)pack_e4m3x2(x0, x1) | ((uint32_t)pack_e4m3x2(x2, x3) << 16);
            }
            if (last) {
                const float ksc = 1.f / *p.k_scale, vsc = 1.f / *p.v_scale;
                const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kpre8.x));
                const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kpre8.y));
                float x0 = a01.x, x1 = a01.y, x2 = a23.x, x3 = a23.y;
                float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    #pragma unroll
                for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
                const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * ksc;
                x0 *= rn; x1 *= rn; x2 *= rn; x3 *= rn;
                if (WIN) {
                    const float2 cc = *reinterpret_cast<const float2*>(rtab + jn * 32 + 2 * hl);
                    const float2 sn = *reinterpret_cast<const float2*>(rtab + 256 + jn * 32 + 2 * hl);
                    const float y0 = x0 * cc.x - x1 * sn.x, y1 = x0 * sn.x + x1 * cc.x;
                    const float y2 = x2 * cc.y - x3 * sn.y, y3 = x2 * sn.y + x3 * cc.y;
                    x0 = y0; x1 = y1; x2 = y2; x3 = y3;
                }
                const uint32_t k8 = (uint32_t)pack_e4m3x2(x0, x1) | ((uint32_t)pack_e4m3x2(x2, x3) << 16);
                const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vpre8.x));
                const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vpre8.y));
                const uint32_t v8 = (uint32_t)pack_e4m3x2(v01.x * vsc, v01.y * vsc) | ((uint32_t)pack_e4m3x2(v23.x * vsc, v23.y * vsc) << 16);
                *reinterpret_cast<uint32_t*>(p.k_cache + loc * row_bytes + (hp * 2 + hn) * 64 + 4 * hl) = k8;
                *reinterpret_cast<uint32_t*>(p.v_cache + loc * row_bytes + (hp * 2 + hn) * 64 + 4 * hl) = v8;
                *reinterpret_cast<uint32_t*>(stK + jn * 128 + hn * 64 + 4 * hl) = k8;
                *reinterpret_cast<uint32_t*>(stV + jn * 128 + hn * 64 + 4 * hl) = v8;
                named_arrive(3, 320);
            }
        }
        if (WIN || U == 1 || TWO) named_arrive(5, 320);
        fence_async_smem();
        named_bar(4, 256);

        const int g = lane >> 2, t = lane & 3;
        const int tokA = 2 * wq, tokB = 2 * wq + 1;
        const int posA = seq + tokA, posB = seq + tokB;
        const float sc = p.score_scale * (*p.k_scale);
        const uint32_t qs_u = smem_u32(Qs), ks_u = smem_u32(Ks);
        const uint32_t vt_u = smem_u32(Vt) + h * 4608;
        const uint64_t dq0 = make_desc(qs_u + h * 64, 1024, 1);
        const uint64_t dk0 = make_desc(ks_u + h * 64, 1024, 1);
        const uint64_t dv = make_desc(vt_u, 512, 2);
        uint32_t qa[2][4];   // Q as the A operand of QK: rows 16wq+g (+8), dims 32kk + 4t (+16)
        {
            const int r = 16 * wq + g;
    #pragma unroll
            for (int kk = 0; kk < 2; ++kk)
    #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int rr = r + 8 * (i & 1), ch = h * 4 + 2 * kk + (i >> 1);
                    qa[kk][i] = *reinterpret_cast<const uint32_t*>(Qs + rr * 128 + ((ch ^ (rr & 7)) << 4) + 4 * t);
                }
        }

        float o[36];
    #pragma unroll
        for (int i = 0; i < 36; ++i) o[i] = 0.f;
        uint32_t sfr[16];
        float mA = -INFINITY, mB = -INFINITY;

        // transpose addresses (loop invariant): ldmatrix source rows, and the 4 swizzled Vt destinations of this lane
        const uint32_t ldsm_base = smem_u32(Vs) + lane * 128 + (((h * 4 + wq) ^ (lane & 7)) << 4);
        uint32_t vtd[4];
    #pragma unroll
        for (int m = 0; m < 4; ++m) vtd[m] = vt_u + (16 * wq + 2 * g) * 64 + 4 * t + ((m ^ (g & 3)) << 4);

        if constexpr (PP && false) {
        auto xpose = [&](int tt) {   // V^T of tile tt (head h, dims 16wq..) into buffer tt & 1
            const int sl = tt % STAGES;
            const uint32_t vo = (tt & 1) ? vtdl : 0u;
    #pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                uint32_t r0, r1, r2, r3;
                ldsm_x4_t(ldsm_base + sl * 8192 + blk * 4096, r0, r1, r2, r3);
                const uint32_t w[4] = {__byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531),
                                       __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531)};
    #pragma unroll
                for (int q = 0; q < 4; ++q)
                    asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(vtd[blk * 2 + (q >> 1)] + (q & 1) * 64 + vo), "r"(w[q]) : "memory");
            }
        };
        if (ntiles > 0) {
            mbar_wait(bar_u, 0u);
            wg_fence();
            wgmma_rs16qz(sfr, qa[0], dk0);
            wgmma_rs16q(sfr, qa[1], dk0 + 2);
            wg_commit();
            xpose(0);
            fence_async_smem();
            named_bar(1 + h, 128);
            wg_wait<0>();
            reg_fence16(sfr);
            if (wq == 0 && lane == 0) mbar_arrive(bar_u + 8 * STAGES);
        }
    #pragma unroll 1
        for (int it = 0; it < ntiles; ++it) {
            const bool nx = it + 1 < ntiles;
            const int sn = (it + 1) % STAGES;
            uint32_t sfn[16];
    #pragma unroll
            for (int i = 0; i < 16; ++i) sfn[i] = 0u;
            if (nx) {
                mbar_wait(bar_u + 8 * sn, (uint32_t)((it + 1) / STAGES) & 1u);
                const uint64_t db = dk0 + (uint64_t)(sn * 512);
                wg_fence();
                wgmma_rs16qz(sfn, qa[0], db);
                wgmma_rs16q(sfn, qa[1], db + 2);
                wg_commit();
            }
            uint32_t pa[2][4];
            float alA, alB;
            bool grow;
            {
                const int tb = kstart + it * TK;
                const bool need_mask = (tb + TK - 1 >= kend) || (tb + TK - 1 > seq) || (WIN && tb <= seq + L - 1 - p.window);
                if (need_mask) {
    #pragma unroll
                    for (int n = 0; n < 8; ++n) {
    #pragma unroll
                        for (int rr = 0; rr < 2; ++rr) {
                            const int pr = rr ? posB : posA;
                            const int kp = tb + n * 8 + 2 * t;
                            const bool ok0 = (kp < kend) && (kp <= pr) && (!WIN || kp > pr - p.window);
                            const bool ok1 = (kp + 1 < kend) && (kp + 1 <= pr) && (!WIN || kp + 1 > pr - p.window);
                            uint32_t v = sfr[2 * n + rr];
                            v = ok0 ? v : ((v & 0xFFFF0000u) | 0xFC00u);
                            v = ok1 ? v : ((v & 0x0000FFFFu) | 0xFC000000u);
                            sfr[2 * n + rr] = v;
                        }
                    }
                }
                uint32_t xa = hmax2u(sfr[0], sfr[2]), xb = hmax2u(sfr[1], sfr[3]);
    #pragma unroll
                for (int n = 2; n < 8; ++n) { xa = hmax2u(xa, sfr[2 * n]); xb = hmax2u(xb, sfr[2 * n + 1]); }
                float2 fa = h22f(xa), fb = h22f(xb);
                float mxA = fmaxf(fa.x, fa.y), mxB = fmaxf(fb.x, fb.y);
                grow = __any_sync(0xffffffff, mxA * sc > mA + 0.5f || mxB * sc > mB + 0.5f);
                alA = 1.f; alB = 1.f;
                if (grow) {
                    mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 1));
                    mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 2));
                    mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 1));
                    mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 2));
                    const float mnA = ceilf(fmaxf(mA, mxA * sc) * 8.f) * 0.125f, mnB = ceilf(fmaxf(mB, mxB * sc) * 8.f) * 0.125f;
                    alA = (mA == -INFINITY) ? 0.f : ex2(mA - mnA);
                    alB = (mB == -INFINITY) ? 0.f : ex2(mB - mnB);
                    mA = mnA; mB = mnB;
                }
                const float bA = (mA == -INFINITY) ? 1144.f : 1144.f - 8.f * mA;
                const float bB = (mB == -INFINITY) ? 1144.f : 1144.f - 8.f * mB;
                const uint32_t sc2 = f2h2(8.f * sc, 8.f * sc), bA2 = f2h2(bA, bA), bB2 = f2h2(bB, bB);
                const uint32_t lo2 = 0x64006400u;
    #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    if ((VPOLY >> n) & 1) {
                        sfr[2 * n] = ex2_poly(hfma2u(sfr[2 * n], sc2, bA2));
                        sfr[2 * n + 1] = ex2_poly(hfma2u(sfr[2 * n + 1], sc2, bB2));
                    } else {
                        sfr[2 * n] = hmax2u(hfma2u(sfr[2 * n], sc2, bA2), lo2);
                        sfr[2 * n + 1] = hmax2u(hfma2u(sfr[2 * n + 1], sc2, bB2), lo2);
                    }
                }
    #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const uint32_t* q8 = sfr + 8 * m;
                    pa[m][0] = __byte_perm(q8[0], q8[2], 0x6420);
                    pa[m][1] = __byte_perm(q8[1], q8[3], 0x6420);
                    pa[m][2] = __byte_perm(q8[4], q8[6], 0x6420);
                    pa[m][3] = __byte_perm(q8[5], q8[7], 0x6420);
                }
            }
            if (grow) {
    #pragma unroll
                for (int n = 0; n < 9; ++n) {
                    o[4 * n] *= alA; o[4 * n + 1] *= alA; o[4 * n + 2] *= alB; o[4 * n + 3] *= alB;
                }
            }
            wg_fence();
            const uint64_t dvb = dv + (uint64_t)(((it & 1) ? vtdl : 0u) >> 4);
            wgmma_rs72(o, pa[0][0], pa[0][1], pa[0][2], pa[0][3], dvb);
            wgmma_rs72(o, pa[1][0], pa[1][1], pa[1][2], pa[1][3], dvb + 2);
            wg_commit();
            if (nx) xpose(it + 1);
            fence_async_smem();
            named_bar(1 + h, 128);
            wg_wait<0>();
            reg_fence36(o);
            reg_fence16(sfn);
            if (nx && wq == 0 && lane == 0) mbar_arrive(bar_u + 8 * (STAGES + sn));
    #pragma unroll
            for (int i = 0; i < 16; ++i) sfr[i] = sfn[i];
        }
        } else if constexpr (TWO) {
        const uint32_t sc2 = f2h2(8.f * sc, 8.f * sc);
        const uint32_t lo2 = 0x64006400u;
        auto maskt = [&](uint32_t* sf, int tb) {
            if ((tb + TK - 1 >= kend) || (tb + TK - 1 > seq)) {
    #pragma unroll
                for (int n = 0; n < 8; ++n) {
    #pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const int pr = rr ? posB : posA;
                        const int kp = tb + n * 8 + 2 * t;
                        const bool ok0 = (kp < kend) && (kp <= pr);
                        const bool ok1 = (kp + 1 < kend) && (kp + 1 <= pr);
                        uint32_t v = sf[2 * n + rr];
                        v = ok0 ? v : ((v & 0xFFFF0000u) | 0xFC00u);
                        v = ok1 ? v : ((v & 0x0000FFFFu) | 0xFC000000u);
                        sf[2 * n + rr] = v;
                    }
                }
            }
        };
        auto xposeT = [&](int slot, uint32_t off) {
    #pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                uint32_t r0, r1, r2, r3;
                ldsm_x4_t(ldsm_base + slot * 8192 + blk * 4096, r0, r1, r2, r3);
                const uint32_t w[4] = {__byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531),
                                       __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531)};
    #pragma unroll
                for (int q = 0; q < 4; ++q)
                    asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(vtd[blk * 2 + (q >> 1)] + (q & 1) * 64 + off), "r"(w[q]) : "memory");
            }
        };
        // running max update from the tile max (packed f16 xa / xb of rows A / B): returns the rescale factors
        auto mupd = [&](uint32_t xa, uint32_t xb, float& alA, float& alB) -> bool {
            float2 fa = h22f(xa), fb = h22f(xb);
            float mxA = fmaxf(fa.x, fa.y), mxB = fmaxf(fb.x, fb.y);
            const bool grow = __any_sync(0xffffffff, mxA * sc > mA + 0.5f || mxB * sc > mB + 0.5f);
            alA = 1.f; alB = 1.f;
            if (grow) {
                mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 1));
                mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 2));
                mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 1));
                mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 2));
                const float mnA = ceilf(fmaxf(mA, mxA * sc) * 8.f) * 0.125f, mnB = ceilf(fmaxf(mB, mxB * sc) * 8.f) * 0.125f;
                alA = (mA == -INFINITY) ? 0.f : ex2(mA - mnA);
                alB = (mB == -INFINITY) ? 0.f : ex2(mB - mnB);
                mA = mnA; mB = mnB;
            }
            return grow;
        };
        auto cvtp = [&](uint32_t* sf, uint32_t (*pa)[4], uint32_t bA2, uint32_t bB2) {
    #pragma unroll
            for (int n = 0; n < 8; ++n) {
                sf[2 * n] = hmax2u(hfma2u(sf[2 * n], sc2, bA2), lo2);
                sf[2 * n + 1] = hmax2u(hfma2u(sf[2 * n + 1], sc2, bB2), lo2);
            }
    #pragma unroll
            for (int m = 0; m < 2; ++m) {
                const uint32_t* q8 = sf + 8 * m;
                pa[m][0] = __byte_perm(q8[0], q8[2], 0x6420);
                pa[m][1] = __byte_perm(q8[1], q8[3], 0x6420);
                pa[m][2] = __byte_perm(q8[4], q8[6], 0x6420);
                pa[m][3] = __byte_perm(q8[5], q8[7], 0x6420);
            }
        };
        auto rescale = [&](bool grow, float alA, float alB) {
            if (grow) {
    #pragma unroll
                for (int n = 0; n < 9; ++n) {
                    o[4 * n] *= alA; o[4 * n + 1] *= alA; o[4 * n + 2] *= alB; o[4 * n + 3] *= alB;
                }
            }
        };
        auto tile1 = [&](int it, int slot) {
            mbar_wait(bar_u + 8 * slot, (uint32_t)(it / STAGES) & 1u);
            wg_fence();
            wgmma_ss16(sfr, dq0, dk0 + (uint64_t)(slot * 512), 0);
            wgmma_ss16(sfr, dq0 + 2, dk0 + (uint64_t)(slot * 512) + 2, 1);
            wg_commit();
            xposeT(slot, 0u);
            fence_async_smem();
            named_bar(1 + h, 128);
            wg_wait<0>();
            reg_fence16(sfr);
            if (wq == 0 && lane == 0) mbar_arrive(bar_u + 8 * (STAGES + slot));
            maskt(sfr, kstart + it * TK);
            uint32_t xa = hmax2u(sfr[0], sfr[2]), xb = hmax2u(sfr[1], sfr[3]);
    #pragma unroll
            for (int n = 2; n < 8; ++n) { xa = hmax2u(xa, sfr[2 * n]); xb = hmax2u(xb, sfr[2 * n + 1]); }
            float alA, alB;
            const bool grow = mupd(xa, xb, alA, alB);
            const float bA = (mA == -INFINITY) ? 1144.f : 1144.f - 8.f * mA;
            const float bB = (mB == -INFINITY) ? 1144.f : 1144.f - 8.f * mB;
            uint32_t pa[2][4];
            cvtp(sfr, pa, f2h2(bA, bA), f2h2(bB, bB));
            rescale(grow, alA, alB);
            wg_fence();
            wgmma_rs72(o, pa[0][0], pa[0][1], pa[0][2], pa[0][3], dv);
            wgmma_rs72(o, pa[1][0], pa[1][1], pa[1][2], pa[1][3], dv + 2);
            wg_commit();
            wg_wait<0>();
            reg_fence36(o);
        };
        auto tile2 = [&](int it, int sa) {   // tiles it (slot sa) and it + 1 (slot sa + 1), same ring phase
            const int sb = sa + 1;
            const uint32_t ph = (uint32_t)(it / STAGES) & 1u;
            uint32_t s1[16];
            mbar_wait(bar_u + 8 * sa, ph);
            wg_fence();
            wgmma_ss16(sfr, dq0, dk0 + (uint64_t)(sa * 512), 0);
            wgmma_ss16(sfr, dq0 + 2, dk0 + (uint64_t)(sa * 512) + 2, 1);
            wg_commit();
            xposeT(sa, 0u);
            mbar_wait(bar_u + 8 * sb, ph);
            wg_fence();
            wgmma_ss16(s1, dq0, dk0 + (uint64_t)(sb * 512), 0);
            wgmma_ss16(s1, dq0 + 2, dk0 + (uint64_t)(sb * 512) + 2, 1);
            wg_commit();
            xposeT(sb, vtdl);
            fence_async_smem();
            named_bar(1 + h, 128);
            wg_wait<0>();
            reg_fence16(sfr);
            reg_fence16(s1);
            if (wq == 0 && lane == 0) { mbar_arrive(bar_u + 8 * (STAGES + sa)); mbar_arrive(bar_u + 8 * (STAGES + sb)); }
            maskt(sfr, kstart + it * TK);
            maskt(s1, kstart + (it + 1) * TK);
            uint32_t xa = hmax2u(sfr[0], s1[0]), xb = hmax2u(sfr[1], s1[1]);
    #pragma unroll
            for (int n = 1; n < 8; ++n) { xa = hmax2u(xa, hmax2u(sfr[2 * n], s1[2 * n])); xb = hmax2u(xb, hmax2u(sfr[2 * n + 1], s1[2 * n + 1])); }
            float alA, alB;
            const bool grow = mupd(xa, xb, alA, alB);
            const float bA = (mA == -INFINITY) ? 1144.f : 1144.f - 8.f * mA;
            const float bB = (mB == -INFINITY) ? 1144.f : 1144.f - 8.f * mB;
            const uint32_t bA2 = f2h2(bA, bA), bB2 = f2h2(bB, bB);
            uint32_t pa[2][4], pb[2][4];
            cvtp(sfr, pa, bA2, bB2);
            cvtp(s1, pb, bA2, bB2);
            rescale(grow, alA, alB);
            const uint64_t dv2 = dv + (uint64_t)(vtdl >> 4);
            wg_fence();
            wgmma_rs72(o, pa[0][0], pa[0][1], pa[0][2], pa[0][3], dv);
            wgmma_rs72(o, pa[1][0], pa[1][1], pa[1][2], pa[1][3], dv + 2);
            wgmma_rs72(o, pb[0][0], pb[0][1], pb[0][2], pb[0][3], dv2);
            wgmma_rs72(o, pb[1][0], pb[1][1], pb[1][2], pb[1][3], dv2 + 2);
            wg_commit();
            wg_wait<0>();
            reg_fence36(o);
        };
        int it = 0;
        for (; it + 4 <= ntiles; it += 4) { tile2(it, 0); tile2(it + 2, 2); }
        {
            const int rem = ntiles - it;
            if (rem >= 2) tile2(it, 0);
            if (rem == 3) tile1(it + 2, 2);
            if (rem == 1) tile1(it, 0);
        }
        } else {
        // U == STAGES: the loop is unrolled over the ring so slots, descriptors and addresses are constants
        for (int it0 = 0; it0 < ntiles; it0 += U) {
    #pragma unroll
        for (int k = 0; k < U; ++k) {
            const int it = it0 + k;
            if (it >= ntiles) break;
            const int slot = (U == STAGES) ? k : it % STAGES;
            const uint32_t ph = (uint32_t)(it / STAGES) & 1u;
            mbar_wait(bar_u + 8 * slot, ph);
            {
                const uint64_t db = dk0 + (uint64_t)(slot * 512);   // 8192 B >> 4
                wg_fence();
                wgmma_rs16qz(sfr, qa[0], db);
                wgmma_rs16q(sfr, qa[1], db + 2);
                wg_commit();
            }
            const int vs = (U == STAGES) ? (k % VNT) : (it % VNT);
            if constexpr (!XP) {
            // V^T for this tile (head h): warp wq handles dims 16wq..16wq+15
        #pragma unroll
                for (int blk = 0; blk < 2; ++blk) {
                    uint32_t r0, r1, r2, r3;
                    ldsm_x4_t(ldsm_base + slot * 8192 + blk * 4096, r0, r1, r2, r3);
                    const uint32_t w[4] = {__byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531),
                                           __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531)};
        #pragma unroll
                    for (int q = 0; q < 4; ++q)
                        asm volatile("st.shared.b32 [%0], %1;\n" :: "r"(vtd[blk * 2 + (q >> 1)] + (q & 1) * 64), "r"(w[q]) : "memory");
                }
                fence_async_smem();
                named_bar(1 + h, 128);
                wg_wait<0>();
                reg_fence16(sfr);
                if (wq == 0 && lane == 0) mbar_arrive(bar_u + 8 * (STAGES + slot));   // K and V of the slot consumed
            } else {
                wg_wait<0>();
                reg_fence16(sfr);
                if (lane == 0) mbar_arrive(bar_u + 8 * (STAGES + slot));   // K read
            }

            uint32_t pa[2][4];
            float alA, alB;
            bool grow;
            {
                const int tb = kstart + it * TK;
                const bool need_mask = (tb + TK - 1 >= kend) || (tb + TK - 1 > seq) || (WIN && tb <= seq + L - 1 - p.window);
                if (need_mask) {
    #pragma unroll
                    for (int n = 0; n < 8; ++n) {
    #pragma unroll
                        for (int rr = 0; rr < 2; ++rr) {
                            const int pr = rr ? posB : posA;
                            const int kp = tb + n * 8 + 2 * t;
                            const bool ok0 = (kp < kend) && (kp <= pr) && (!WIN || kp > pr - p.window);
                            const bool ok1 = (kp + 1 < kend) && (kp + 1 <= pr) && (!WIN || kp + 1 > pr - p.window);
                            uint32_t v = sfr[2 * n + rr];
                            v = ok0 ? v : ((v & 0xFFFF0000u) | 0xFC00u);
                            v = ok1 ? v : ((v & 0x0000FFFFu) | 0xFC000000u);
                            sfr[2 * n + rr] = v;
                        }
                    }
                }
                uint32_t xa = hmax2u(sfr[0], sfr[2]), xb = hmax2u(sfr[1], sfr[3]);
    #pragma unroll
                for (int n = 2; n < 8; ++n) { xa = hmax2u(xa, sfr[2 * n]); xb = hmax2u(xb, sfr[2 * n + 1]); }
                float2 fa = h22f(xa), fb = h22f(xb);
                float mxA = fmaxf(fa.x, fa.y), mxB = fmaxf(fb.x, fb.y);
                grow = __any_sync(0xffffffff, mxA * sc > mA + 0.5f || mxB * sc > mB + 0.5f);
                alA = 1.f; alB = 1.f;
                if (grow) {
                    mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 1));
                    mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 2));
                    mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 1));
                    mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 2));
                    const float mnA = ceilf(fmaxf(mA, mxA * sc) * 8.f) * 0.125f, mnB = ceilf(fmaxf(mB, mxB * sc) * 8.f) * 0.125f;
                    alA = (mA == -INFINITY) ? 0.f : ex2(mA - mnA);
                    alB = (mB == -INFINITY) ? 0.f : ex2(mB - mnB);
                    mA = mnA; mB = mnB;
                }
                const float bA = (mA == -INFINITY) ? 1144.f : 1144.f - 8.f * mA;
                const float bB = (mB == -INFINITY) ? 1144.f : 1144.f - 8.f * mB;
                const uint32_t sc2 = f2h2(8.f * sc, 8.f * sc), bA2 = f2h2(bA, bA), bB2 = f2h2(bB, bB);
                const uint32_t lo2 = 0x64006400u;
    #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    if ((VPOLY >> n) & 1) {
                        sfr[2 * n] = ex2_poly(hfma2u(sfr[2 * n], sc2, bA2));
                        sfr[2 * n + 1] = ex2_poly(hfma2u(sfr[2 * n + 1], sc2, bB2));
                    } else {
                        sfr[2 * n] = hmax2u(hfma2u(sfr[2 * n], sc2, bA2), lo2);
                        sfr[2 * n + 1] = hmax2u(hfma2u(sfr[2 * n + 1], sc2, bB2), lo2);
                    }
                }
    #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const uint32_t* q8 = sfr + 8 * m;
                    pa[m][0] = __byte_perm(q8[0], q8[2], 0x6420);
                    pa[m][1] = __byte_perm(q8[1], q8[3], 0x6420);
                    pa[m][2] = __byte_perm(q8[4], q8[6], 0x6420);
                    pa[m][3] = __byte_perm(q8[5], q8[7], 0x6420);
                }
            }
            if (grow) {
    #pragma unroll
                for (int n = 0; n < 9; ++n) {
                    o[4 * n] *= alA; o[4 * n + 1] *= alA; o[4 * n + 2] *= alB; o[4 * n + 3] *= alB;
                }
            }
            uint64_t dvb = dv;
            if constexpr (XP) {
                mbar_wait(vfb + 8 * (2 * vs + h), (uint32_t)(it / VNT) & 1u);   // V^T of this tile ready
                dvb = dv + (uint64_t)((vs ? vtxl : 0u) >> 4);
            }
            wg_fence();
            wgmma_rs72(o, pa[0][0], pa[0][1], pa[0][2], pa[0][3], dvb);
            wgmma_rs72(o, pa[1][0], pa[1][1], pa[1][2], pa[1][3], dvb + 2);
            wg_commit();
            wg_wait<0>();
            reg_fence36(o);
            if constexpr (XP) { if (lane == 0) mbar_arrive(vfb + 8 * (2 * VNT + 2 * vs + h)); }   // V^T slot free
        }
        }
        }

        const float lA = o[32], lB = o[34];

        const int NSP = p.nsplit;
        const int head = hp * 16 + h * 8 + g;
        {
            const int R = (b * L + tokA) * hq + head;
            // bf16, full 32B sectors: lane t of a quad gathers dims 16m + 4t .. +3 from its quad (shfl)
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(p.ws_o) + ((size_t)R * NSP + s) * 64 + 4 * t;
            const int sa = (lane & ~3) | ((2 * t) & 3), sb = (lane & ~3) | ((2 * t + 1) & 3);
    #pragma unroll
            for (int m = 0; m < 4; ++m) {
                uint32_t q[2];
    #pragma unroll
                for (int u = 0; u < 2; ++u) q[u] = pack_bf2(o[4 * (2 * m + u)], o[4 * (2 * m + u) + 1]);
                const uint32_t a0 = __shfl_sync(0xffffffff, q[0], sa), a1 = __shfl_sync(0xffffffff, q[1], sa);
                const uint32_t b0 = __shfl_sync(0xffffffff, q[0], sb), b1 = __shfl_sync(0xffffffff, q[1], sb);
                *reinterpret_cast<uint2*>(dst + 16 * m) = t < 2 ? make_uint2(a0, b0) : make_uint2(a1, b1);
            }
            if (t == 0) p.ws_ml[((size_t)(R >> 3) * NSP + s) * 8 + (R & 7)] = make_float2(mA, lA);
        }
        {
            const int R = (b * L + tokB) * hq + head;
            // bf16, full 32B sectors: lane t of a quad gathers dims 16m + 4t .. +3 from its quad (shfl)
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(p.ws_o) + ((size_t)R * NSP + s) * 64 + 4 * t;
            const int sa = (lane & ~3) | ((2 * t) & 3), sb = (lane & ~3) | ((2 * t + 1) & 3);
    #pragma unroll
            for (int m = 0; m < 4; ++m) {
                uint32_t q[2];
    #pragma unroll
                for (int u = 0; u < 2; ++u) q[u] = pack_bf2(o[4 * (2 * m + u) + 2], o[4 * (2 * m + u) + 3]);
                const uint32_t a0 = __shfl_sync(0xffffffff, q[0], sa), a1 = __shfl_sync(0xffffffff, q[1], sa);
                const uint32_t b0 = __shfl_sync(0xffffffff, q[0], sb), b1 = __shfl_sync(0xffffffff, q[1], sb);
                *reinterpret_cast<uint2*>(dst + 16 * m) = t < 2 ? make_uint2(a0, b0) : make_uint2(a1, b1);
            }
            if (t == 0) p.ws_ml[((size_t)(R >> 3) * NSP + s) * 8 + (R & 7)] = make_float2(mB, lB);
        }
        if constexpr (SEM) {
            named_bar(6, 256);
            if (threadIdx.x == 0) group_signal((unsigned)(b * (hkv / 2) + hp));
        }
    }


    // ---- verify kernel, one warpgroup per (split, kv head, request) ----
    // 64 rows = (token j, q head hl of this kv head) at row j*8+hl.  K/V rows are this head's 64 bytes, kept in
    // smem with the 64B swizzle; S = Q K^T (wgmma SS, f16 accumulators), softmax in f16x2, O += P V (wgmma RS,
    // V transposed to K-major).
    template <int L, int STAGES, int MINB, bool PS1, bool QH>
    __global__ void __launch_bounds__(128, MINB) attn_h(Params p) {
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
        const float kscl = *p.k_scale, vscl = *p.v_scale;
        constexpr int TK = 64;
        constexpr int ROWS = L * 8;
        static_assert(L == 8, "verify block");
        extern __shared__ uint8_t smem_raw[];
        const uint32_t raw_u32 = smem_u32(smem_raw);
        uint8_t* smem = smem_raw + (((raw_u32 + 1023) & ~1023u) - raw_u32);
        uint8_t* Ks = smem;                          // [STAGES][64 keys][64B]  SW64
        uint8_t* Vs = Ks + STAGES * 4096;            // [STAGES][64 keys][64B]  SW64
        uint8_t* Vt = Vs + STAGES * 4096;            // [64 dims][64 keys] SW64
        uint8_t* Qs = Vt + 4608;                     // [64 rows][64B] SW64 (Vt rows 64-71 = fp8 ones)
        float* cs_tab = (float*)Vt;                  // rope tables: prologue only, aliased with Vt
        float* sn_tab = cs_tab + L * 32;
        uint8_t* stK = Qs + 4096;                    // [L][64B] new-token K, then V
        uint8_t* stV = stK + L * 64;
        int* idx_sm = (int*)(stV + L * 64);          // [IR][64] page-table entries, loaded DI tiles ahead
        constexpr int IR = 4, DI = STAGES - 1;
        static_assert(IR >= DI + 1, "index ring");
        *reinterpret_cast<uint32_t*>(Vt + 4096 + (threadIdx.x & 127) * 4) = 0x38383838u;

        const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
        const int s = blockIdx.x, hh = blockIdx.y, b = blockIdx.z;
        const int hq = p.hq, hkv = p.hkv;
        const int qkv_stride = (2 * hq + 2 * hkv) * 64;
        const int row_bytes = hkv * 64;
        const int gq = hq / hkv;   // q heads per kv head (8)

        const int seq = p.seq_lens[b];
        const bool last = (s == p.nsplit - 1);
        // independent loads first: query rows, rope angles, and (last split) the new tokens' K/V and cache rows
        __nv_bfloat162 qpre[QH ? 1 : ROWS / 4];
    #pragma unroll
        for (int k = 0; k < (QH ? 0 : ROWS / 4); ++k) {
            const int r = warp + 4 * k;
            qpre[k] = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)(b * L + (r >> 3)) * qkv_stride + (hh * gq + (r & 7)) * 64 + 2 * lane);
        }
        // query rows: a half-warp per row, 4 dims per lane (lane & 15)
        const int hl = lane & 15, hr = lane >> 4;
        uint2 qpre8[QH ? ROWS / 8 : 1];
    #pragma unroll
        for (int k = 0; k < (QH ? ROWS / 8 : 0); ++k) {
            const int r = warp + 4 * (2 * k + hr);
            qpre8[k] = *reinterpret_cast<const uint2*>(p.qkv + (size_t)(b * L + (r >> 3)) * qkv_stride + (hh * gq + (r & 7)) * 64 + 4 * hl);
        }
        float angp[L * 32 / 128];
        if (p.inv_freq) {
    #pragma unroll
            for (int k = 0; k < L * 32 / 128; ++k) {
                const int i = tid + 128 * k;
                angp[k] = (float)p.positions[b * L + (i >> 5)] * p.inv_freq[i & 31];
            }
        }
        constexpr int NJ = (L + 3) / 4;
        __nv_bfloat162 kpre[NJ], vpre[NJ];
        int64_t locpre[NJ];
        constexpr int NJ8 = (L + 7) / 8;
        uint2 kpre8[NJ8], vpre8[NJ8];
        int64_t locpre8[NJ8];
        if (QH && last) {
    #pragma unroll
            for (int k = 0; k < NJ8; ++k) {
                const int j = warp + 4 * (2 * k + hr);
                if (j < L) {
                    const __nv_bfloat16* base = p.qkv + (size_t)(b * L + j) * qkv_stride;
                    kpre8[k] = *reinterpret_cast<const uint2*>(base + hq * 64 + hh * 64 + 4 * hl);
                    vpre8[k] = *reinterpret_cast<const uint2*>(base + (hq + hkv) * 64 + hh * 64 + 4 * hl);
                    locpre8[k] = p.cache_loc[b * L + j];
                }
            }
        }
        if (!QH && last) {
    #pragma unroll
            for (int k = 0; k < NJ; ++k) {
                const int j = warp + 4 * k;
                if (j < L) {
                    const __nv_bfloat16* base = p.qkv + (size_t)(b * L + j) * qkv_stride;
                    kpre[k] = *reinterpret_cast<const __nv_bfloat162*>(base + hq * 64 + hh * 64 + 2 * lane);
                    vpre[k] = *reinterpret_cast<const __nv_bfloat162*>(base + (hq + hkv) * 64 + hh * 64 + 2 * lane);
                    locpre[k] = p.cache_loc[b * L + j];
                }
            }
        }
        const int lo = p.window ? max(0, seq - p.window + 1) : 0;
        const int ncached = seq - lo;
        // whole tiles per split; the last split also takes the L new tokens
        const int chunk = (((ncached + p.nsplit - 1) / p.nsplit) + TK - 1) / TK * TK;
        const int kstart = min(lo + s * chunk, seq);
        const int kend = last ? seq + L : min(lo + (s + 1) * chunk, seq);
        const int nkeys = max(kend - kstart, 0);
        const int ntiles = (nkeys + TK - 1) / TK;
        // positions >= stage_from are the new tokens: their K/V come from smem (stage), not the cache
        const int stage_from = last ? seq : 0x7fffffff;

        // ---- loader: thread covers chunk (tid & 3) of keys (tid >> 2) and 32 + (tid >> 2), K and V ----
        const int* ptab = p.page_table + (size_t)b * p.pt_stride;
        const int kq = tid >> 2, c = tid & 3;
        // cache row of key k of a tile (page_size 1: the raw page-table entry, no dependent math); -1 = none
        const int rem0 = nkeys - kq, rem1 = nkeys - kq - 32;
        const int* pp = ptab + kstart + kq;
        auto load_idx = [&](int tile, int k) -> int {
            const int t64 = tile * TK;
            if (p.page_size == 1) {
                if (k == 0) return t64 < rem0 ? __ldg(pp + t64) : -1;
                return t64 < rem1 ? __ldg(pp + t64 + 32) : -1;
            }
            const int kk = k == 0 ? 0 : 32;
            const int pos = kstart + t64 + kq + kk;
            if (t64 >= (k == 0 ? rem0 : rem1)) return -1;
            const int pg = ptab[pos / p.page_size];
            return pg < 0 ? -1 : pg * p.page_size + pos % p.page_size;
        };
        const uint32_t idx_u = smem_u32(idx_sm);
        auto issue_idx = [&](int tile) {   // page_size 1: page-table entries of a tile -> ring (no wait)
            if (PS1 && tid < 64 && tile < ntiles) {
                const int t = tile * TK + tid;
                cp_async4(idx_u + ((tile % IR) * 64 + tid) * 4, ptab + kstart + (t < nkeys ? t : 0), t < nkeys ? 4 : 0);
            }
        };
        const uint8_t* kbase = p.k_cache + hh * 64 + c * 16;
        const uint8_t* vbase = p.v_cache + hh * 64 + c * 16;
        const uint32_t ks_u = smem_u32(Ks), vs_u = smem_u32(Vs);
        const uint32_t d0 = kq * 64 + ((c ^ ((kq >> 1) & 3)) << 4);
        const uint32_t d1 = (kq + 32) * 64 + ((c ^ (((kq + 32) >> 1) & 3)) << 4);
        const uint32_t rbu = (uint32_t)row_bytes;
        const ptrdiff_t vdiff = p.v_cache - p.k_cache;
        const uint32_t kd0 = ks_u + d0, kd1 = ks_u + d1, vd0 = vs_u + d0, vd1 = vs_u + d1;
        // staged: false in the prologue (stage not yet built: new-token rows are skipped and patched later)
        auto issue = [&](int tile, int r0, int r1, bool staged) {
            if (tile < ntiles) {
                const uint32_t so = (tile % STAGES) * 4096;
                const uint32_t u0 = (uint32_t)max(r0, 0), u1 = (uint32_t)max(r1, 0);
                const int z0 = r0 >= 0 ? 16 : 0, z1 = r1 >= 0 ? 16 : 0;
                if (kstart + (tile + 1) * TK <= stage_from) {
                    cp_async16(ks_u + so + d0, kbase + (size_t)u0 * rbu, z0);
                    cp_async16(ks_u + so + d1, kbase + (size_t)u1 * rbu, z1);
                    cp_async16(vs_u + so + d0, vbase + (size_t)u0 * rbu, z0);
                    cp_async16(vs_u + so + d1, vbase + (size_t)u1 * rbu, z1);
                } else {
                    const int pos0 = kstart + tile * TK + kq, pos1 = pos0 + 32;
                    if (pos0 >= stage_from && pos0 < kend) {
                        if (staged) {
                            *reinterpret_cast<uint4*>(Ks + so + d0) = *reinterpret_cast<const uint4*>(stK + (pos0 - seq) * 64 + c * 16);
                            *reinterpret_cast<uint4*>(Vs + so + d0) = *reinterpret_cast<const uint4*>(stV + (pos0 - seq) * 64 + c * 16);
                        }
                    } else {
                        cp_async16(ks_u + so + d0, kbase + (size_t)u0 * rbu, z0);
                        cp_async16(vs_u + so + d0, vbase + (size_t)u0 * rbu, z0);
                    }
                    if (pos1 >= stage_from && pos1 < kend) {
                        if (staged) {
                            *reinterpret_cast<uint4*>(Ks + so + d1) = *reinterpret_cast<const uint4*>(stK + (pos1 - seq) * 64 + c * 16);
                            *reinterpret_cast<uint4*>(Vs + so + d1) = *reinterpret_cast<const uint4*>(stV + (pos1 - seq) * 64 + c * 16);
                        }
                    } else {
                        cp_async16(ks_u + so + d1, kbase + (size_t)u1 * rbu, z1);
                        cp_async16(vs_u + so + d1, vbase + (size_t)u1 * rbu, z1);
                    }
                }
            }
        };

        int ia = load_idx(0, 0), ib = load_idx(0, 1);
    #pragma unroll
        for (int st = 0; st < (QH ? 1 : STAGES - 1); ++st) {
            const int na = load_idx(st + 1, 0), nb = load_idx(st + 1, 1);
            issue(st, ia, ib, false);
            cp_commit();
            ia = na; ib = nb;
        }
        if (p.inv_freq) {
    #pragma unroll
            for (int k = 0; k < L * 32 / 128; ++k) {
                const int i = tid + 128 * k;
                float sv, cv;
                sincosf(angp[k], &sv, &cv);
                cs_tab[i] = cv; sn_tab[i] = sv;
            }
        }
        __syncthreads();
    if constexpr (QH) {
    #pragma unroll
        for (int k = 0; k < ROWS / 8; ++k) {
            const int r = warp + 4 * (2 * k + hr);     // = token*8 + head
            const int j = r >> 3;
            const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qpre8[k].x));
            const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qpre8[k].y));
            float x0 = a01.x, x1 = a01.y, x2 = a23.x, x3 = a23.y;
            float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    #pragma unroll
            for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
            float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            x0 *= rn; x1 *= rn; x2 *= rn; x3 *= rn;
            if (p.inv_freq) {
                const float2 cc = *reinterpret_cast<const float2*>(cs_tab + j * 32 + 2 * hl);
                const float2 sn = *reinterpret_cast<const float2*>(sn_tab + j * 32 + 2 * hl);
                const float y0 = x0 * cc.x - x1 * sn.x, y1 = x0 * sn.x + x1 * cc.x;
                const float y2 = x2 * cc.y - x3 * sn.y, y3 = x2 * sn.y + x3 * cc.y;
                x0 = y0; x1 = y1; x2 = y2; x3 = y3;
            }
            const int off = r * 64 + ((((hl >> 2) ^ ((r >> 1) & 3))) << 4) + (hl & 3) * 4;
            *reinterpret_cast<uint32_t*>(Qs + off) = (uint32_t)pack_e4m3x2(x0, x1) | ((uint32_t)pack_e4m3x2(x2, x3) << 16);
        }
        } else {
    #pragma unroll
        for (int k = 0; k < ROWS / 4; ++k) {
            const int r = warp + 4 * k;     // = token*8 + head
            const int j = r >> 3;
            __nv_bfloat162 v2 = qpre[k];
            float x0 = __bfloat162float(v2.x), x1 = __bfloat162float(v2.y);
            float ss = x0 * x0 + x1 * x1;
    #pragma unroll
            for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
            float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            x0 *= rn; x1 *= rn;
            if (p.inv_freq) {
                float cc = cs_tab[j * 32 + lane], sn = sn_tab[j * 32 + lane];
                float y0 = x0 * cc - x1 * sn, y1 = x0 * sn + x1 * cc;
                x0 = y0; x1 = y1;
            }
            const int off = r * 64 + ((((lane >> 3) ^ ((r >> 1) & 3))) << 4) + (lane & 7) * 2;
            *reinterpret_cast<uint16_t*>(Qs + off) = pack_e4m3x2(x0, x1);
        }
        }
        if (last) {
            const float ksc = __frcp_rn(kscl), vsc = __frcp_rn(vscl);
            if constexpr (QH) {
    #pragma unroll
            for (int k = 0; k < NJ8; ++k) {
                const int j = warp + 4 * (2 * k + hr);
                if (j < L) {
                    const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kpre8[k].x));
                    const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kpre8[k].y));
                    float x0 = a01.x, x1 = a01.y, x2 = a23.x, x3 = a23.y;
                    float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    #pragma unroll
                    for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
                    float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
                    x0 *= rn; x1 *= rn; x2 *= rn; x3 *= rn;
                    if (p.inv_freq) {
                        const float2 cc = *reinterpret_cast<const float2*>(cs_tab + j * 32 + 2 * hl);
                        const float2 sn = *reinterpret_cast<const float2*>(sn_tab + j * 32 + 2 * hl);
                        const float y0 = x0 * cc.x - x1 * sn.x, y1 = x0 * sn.x + x1 * cc.x;
                        const float y2 = x2 * cc.y - x3 * sn.y, y3 = x2 * sn.y + x3 * cc.y;
                        x0 = y0; x1 = y1; x2 = y2; x3 = y3;
                    }
                    const uint32_t k8 = (uint32_t)pack_e4m3x2(x0 * ksc, x1 * ksc) | ((uint32_t)pack_e4m3x2(x2 * ksc, x3 * ksc) << 16);
                    const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vpre8[k].x));
                    const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vpre8[k].y));
                    const uint32_t v8 = (uint32_t)pack_e4m3x2(v01.x * vsc, v01.y * vsc) | ((uint32_t)pack_e4m3x2(v23.x * vsc, v23.y * vsc) << 16);
                    const int64_t row = locpre8[k];
                    *reinterpret_cast<uint32_t*>(p.k_cache + row * row_bytes + hh * 64 + 4 * hl) = k8;
                    *reinterpret_cast<uint32_t*>(p.v_cache + row * row_bytes + hh * 64 + 4 * hl) = v8;
                    *reinterpret_cast<uint32_t*>(stK + j * 64 + 4 * hl) = k8;
                    *reinterpret_cast<uint32_t*>(stV + j * 64 + 4 * hl) = v8;
                }
            }
            } else
    #pragma unroll
            for (int k = 0; k < NJ; ++k) {
                const int j = warp + 4 * k;
                if (j < L) {
                    float x0 = __bfloat162float(kpre[k].x), x1 = __bfloat162float(kpre[k].y);
                    float ss = x0 * x0 + x1 * x1;
    #pragma unroll
                    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
                    float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
                    x0 *= rn; x1 *= rn;
                    if (p.inv_freq) {
                        float cc = cs_tab[j * 32 + lane], sn = sn_tab[j * 32 + lane];
                        float y0 = x0 * cc - x1 * sn, y1 = x0 * sn + x1 * cc;
                        x0 = y0; x1 = y1;
                    }
                    const uint16_t k8 = pack_e4m3x2(x0 * ksc, x1 * ksc);
                    const uint16_t v8 = pack_e4m3x2(__bfloat162float(vpre[k].x) * vsc, __bfloat162float(vpre[k].y) * vsc);
                    const int64_t row = locpre[k];
                    *reinterpret_cast<uint16_t*>(p.k_cache + row * row_bytes + hh * 64 + 2 * lane) = k8;
                    *reinterpret_cast<uint16_t*>(p.v_cache + row * row_bytes + hh * 64 + 2 * lane) = v8;
                    *reinterpret_cast<uint16_t*>(stK + j * 64 + 2 * lane) = k8;
                    *reinterpret_cast<uint16_t*>(stV + j * 64 + 2 * lane) = v8;
                }
            }
            __syncthreads();
            // new-token rows of the tiles issued in the prologue
            for (int i = tid; i < L * 8; i += 128) {
                const int j = i >> 3, c2 = (i >> 1) & 3, isv = i & 1;
                const int rel = seq + j - kstart;
                const int tile = rel >> 6;
                if (tile < STAGES - 1 && tile < ntiles) {
                    const int key = rel & 63;
                    uint8_t* dst = (isv ? Vs : Ks) + (tile % STAGES) * 4096 + key * 64 + ((c2 ^ ((key >> 1) & 3)) << 4);
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>((isv ? stV : stK) + j * 64 + c2 * 16);
                }
            }
        }
        if constexpr (QH) {
    #pragma unroll
            for (int st = 1; st < STAGES - 1; ++st) {
                const int na = load_idx(st + 1, 0), nb = load_idx(st + 1, 1);
                issue(st, ia, ib, false);
                cp_commit();
                ia = na; ib = nb;
            }
        }
        fence_async_smem();
        __syncthreads();

        const int wq = warp;          // rows 16wq..16wq+15
        const int g = lane >> 2, t = lane & 3;
        const int tokA = 2 * wq, tokB = 2 * wq + 1;
        const int posA = seq + tokA, posB = seq + tokB;
        const int win = p.window;
        const float sc = p.score_scale * (kscl);
        const uint64_t dq0 = make_desc(smem_u32(Qs), 512, 2);
        const uint64_t dk0 = make_desc(ks_u, 512, 2);
        const uint64_t dv = make_desc(smem_u32(Vt), 512, 2);

        float o[36];
    #pragma unroll
        for (int i = 0; i < 36; ++i) o[i] = 0.f;
        uint32_t sfr[16];
        float mA = -INFINITY, mB = -INFINITY;

        for (int it = 0; it < ntiles; ++it) {
            cp_wait<STAGES - 2>();
            fence_async_smem();
            __syncthreads();
            if (PS1) {
                const int T = it + STAGES - 1;
                const int na = load_idx(it + STAGES, 0), nb = load_idx(it + STAGES, 1);
                if (T < ntiles) {
                    int ra = ia, rb = ib;
                    if (kstart + (T + 1) * TK <= stage_from) {
                        const uint32_t so = ((uint32_t)T % STAGES) * 4096;
                        const uint8_t* ka = kbase + (size_t)(uint32_t)max(ra, 0) * rbu;
                        const uint8_t* kb2 = kbase + (size_t)(uint32_t)max(rb, 0) * rbu;
                        const int za = ra >= 0 ? 16 : 0, zb = rb >= 0 ? 16 : 0;
                        cp_async16(kd0 + so, ka, za);
                        cp_async16(kd1 + so, kb2, zb);
                        cp_async16(vd0 + so, ka + vdiff, za);
                        cp_async16(vd1 + so, kb2 + vdiff, zb);
                    } else {
                        issue(T, ra, rb, true);
                    }
                }
                cp_commit();
                ia = na; ib = nb;
            } else {
                const int na = load_idx(it + STAGES, 0), nb = load_idx(it + STAGES, 1);
                issue(it + STAGES - 1, ia, ib, true);
                cp_commit();
                ia = na; ib = nb;
            }
            const int slot = it % STAGES;
            {
                const uint64_t db = dk0 + (uint64_t)(slot * 256);
                wg_fence();
                wgmma_ss16(sfr, dq0, db, 0);
                wgmma_ss16(sfr, dq0 + 2, db + 2, 1);
                wg_commit();
            }
            // V^T for this tile: warp wq handles dims 16wq..16wq+15 (= 16B chunk wq of each 64B row)
            {
                const uint8_t* vtile = Vs + slot * 4096;
    #pragma unroll
                for (int blk = 0; blk < 2; ++blk) {
                    const int key = blk * 32 + lane;
                    const uint32_t addr = smem_u32(vtile + key * 64 + (((wq ^ ((key >> 1) & 3))) << 4));
                    uint32_t r0, r1, r2, r3;
                    ldsm_x4_t(addr, r0, r1, r2, r3);
                    uint32_t w[4] = {__byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531),
                                     __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531)};
    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        int d = 16 * wq + 2 * g + (q & 1);
                        int kb = blk * 32 + (q >> 1) * 16 + 4 * t;
                        *reinterpret_cast<uint32_t*>(Vt + d * 64 + ((((kb >> 4) ^ ((d >> 1) & 3))) << 4) + (kb & 15)) = w[q];
                    }
                }
            }
            fence_async_smem();
            __syncwarp();
            named_bar(1, 128);
            wg_wait<0>();
            reg_fence16(sfr);

            uint32_t pa[2][4];
            float alA, alB;
            bool grow;
            {
                const int tb = kstart + it * TK;
                const bool need_mask = (tb + TK - 1 >= kend) || (tb + TK - 1 > seq) || (win && tb <= seq + (L - 1) - win);
                if (need_mask) {
    #pragma unroll
                    for (int n = 0; n < 8; ++n) {
    #pragma unroll
                        for (int rr = 0; rr < 2; ++rr) {
                            const int pr = rr ? posB : posA;
                            const int kp = tb + n * 8 + 2 * t;
                            const bool ok0 = (kp < kend) && (kp <= pr) && (!win || kp > pr - win);
                            const bool ok1 = (kp + 1 < kend) && (kp + 1 <= pr) && (!win || kp + 1 > pr - win);
                            uint32_t v = sfr[2 * n + rr];
                            v = ok0 ? v : ((v & 0xFFFF0000u) | 0xFC00u);
                            v = ok1 ? v : ((v & 0x0000FFFFu) | 0xFC000000u);
                            sfr[2 * n + rr] = v;
                        }
                    }
                }
                uint32_t xa = hmax2u(sfr[0], sfr[2]), xb = hmax2u(sfr[1], sfr[3]);
    #pragma unroll
                for (int n = 2; n < 8; ++n) { xa = hmax2u(xa, sfr[2 * n]); xb = hmax2u(xb, sfr[2 * n + 1]); }
                float2 fa = h22f(xa), fb = h22f(xb);
                float mxA = fmaxf(fa.x, fa.y), mxB = fmaxf(fb.x, fb.y);
                mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 1));
                mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 2));
                mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 1));
                mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 2));
                const float mnA = ceilf(fmaxf(mA, mxA * sc) * 8.f) * 0.125f, mnB = ceilf(fmaxf(mB, mxB * sc) * 8.f) * 0.125f;
                grow = __any_sync(0xffffffff, mnA > mA || mnB > mB);
                alA = (mA == -INFINITY) ? 0.f : ex2(mA - mnA);
                alB = (mB == -INFINITY) ? 0.f : ex2(mB - mnB);
                mA = mnA; mB = mnB;
                const float bA = (mA == -INFINITY) ? 1144.f : 1144.f - 8.f * mA;
                const float bB = (mB == -INFINITY) ? 1144.f : 1144.f - 8.f * mB;
                const uint32_t sc2 = f2h2(8.f * sc, 8.f * sc), bA2 = f2h2(bA, bA), bB2 = f2h2(bB, bB), lo2 = 0x64006400u;
    #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    sfr[2 * n] = hmax2u(hfma2u(sfr[2 * n], sc2, bA2), lo2);
                    sfr[2 * n + 1] = hmax2u(hfma2u(sfr[2 * n + 1], sc2, bB2), lo2);
                }
    #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const uint32_t* q8 = sfr + 8 * m;
                    pa[m][0] = __byte_perm(q8[0], q8[2], 0x6420);
                    pa[m][1] = __byte_perm(q8[1], q8[3], 0x6420);
                    pa[m][2] = __byte_perm(q8[4], q8[6], 0x6420);
                    pa[m][3] = __byte_perm(q8[5], q8[7], 0x6420);
                }
            }
            if (grow) {
    #pragma unroll
                for (int n = 0; n < 9; ++n) {
                    o[4 * n] *= alA; o[4 * n + 1] *= alA; o[4 * n + 2] *= alB; o[4 * n + 3] *= alB;
                }
            }
            wg_fence();
            wgmma_rs72(o, pa[0][0], pa[0][1], pa[0][2], pa[0][3], dv);
            wgmma_rs72(o, pa[1][0], pa[1][1], pa[1][2], pa[1][3], dv + 2);
            wg_commit();
            wg_wait<0>();
            reg_fence36(o);
        }
        cp_wait<0>();

        const float lA = o[32], lB = o[34];

        const int NSP = p.nsplit;
        const int head = hh * gq + g;
        {
            int R = (b * L + tokA) * hq + head;
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(p.ws_o) + ((size_t)R * NSP + s) * 64 + 4 * t;
            const int sa = (lane & ~3) | ((2 * t) & 3), sb = (lane & ~3) | ((2 * t + 1) & 3);
    #pragma unroll
            for (int m = 0; m < 4; ++m) {
                uint32_t q[2];
    #pragma unroll
                for (int u = 0; u < 2; ++u) q[u] = pack_bf2(o[4 * (2 * m + u)], o[4 * (2 * m + u) + 1]);
                const uint32_t a0 = __shfl_sync(0xffffffff, q[0], sa), a1 = __shfl_sync(0xffffffff, q[1], sa);
                const uint32_t b0 = __shfl_sync(0xffffffff, q[0], sb), b1 = __shfl_sync(0xffffffff, q[1], sb);
                *reinterpret_cast<uint2*>(dst + 16 * m) = t < 2 ? make_uint2(a0, b0) : make_uint2(a1, b1);
            }
            if (t == 0) p.ws_ml[((size_t)(R >> 3) * NSP + s) * 8 + (R & 7)] = make_float2(mA, lA);
        }
        {
            int R = (b * L + tokB) * hq + head;
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(p.ws_o) + ((size_t)R * NSP + s) * 64 + 4 * t;
            const int sa = (lane & ~3) | ((2 * t) & 3), sb = (lane & ~3) | ((2 * t + 1) & 3);
    #pragma unroll
            for (int m = 0; m < 4; ++m) {
                uint32_t q[2];
    #pragma unroll
                for (int u = 0; u < 2; ++u) q[u] = pack_bf2(o[4 * (2 * m + u) + 2], o[4 * (2 * m + u) + 3]);
                const uint32_t a0 = __shfl_sync(0xffffffff, q[0], sa), a1 = __shfl_sync(0xffffffff, q[1], sa);
                const uint32_t b0 = __shfl_sync(0xffffffff, q[0], sb), b1 = __shfl_sync(0xffffffff, q[1], sb);
                *reinterpret_cast<uint2*>(dst + 16 * m) = t < 2 ? make_uint2(a0, b0) : make_uint2(a1, b1);
            }
            if (t == 0) p.ws_ml[((size_t)(R >> 3) * NSP + s) * 8 + (R & 7)] = make_float2(mB, lB);
        }
    }

    template <int L, int STAGES, int MINB, bool PS1, bool QH, int NTS = 1>
    __global__ void __launch_bounds__(256, MINB) attn_hc2(Params p, int csize, __nv_bfloat16* outp) {
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
        __shared__ __align__(8) unsigned long long c_mbar_;
        const uint32_t cmb_ = smem_u32(&c_mbar_);
        if (threadIdx.x == 0) cmb_init(cmb_);
        cl_arrive_relaxed();
        const float kscl = *p.k_scale, vscl = *p.v_scale;
        constexpr int TK = 64;
        constexpr int ROWS = L * 8;
        static_assert(L == 8, "verify block");
        extern __shared__ uint8_t smem_raw[];
        const uint32_t raw_u32 = smem_u32(smem_raw);
        uint8_t* smem0 = smem_raw + (((raw_u32 + 1023) & ~1023u) - raw_u32);
        constexpr size_t WGB = ((size_t)STAGES * 9216 + 13312 + L * 128 + 1024 + 1023) / 1024 * 1024;
        const int wg = threadIdx.x >> 7;
        float* recv = reinterpret_cast<float*>(smem0 + 2 * WGB);
        uint8_t* smem = smem0 + wg * WGB;
        uint8_t* Ks = smem;                          // [STAGES][64 keys][64B]  SW64
        uint8_t* Vs = Ks + STAGES * 4608;            // [STAGES][64 keys][64B]  SW64
        uint8_t* Vt = Vs + STAGES * 4608;            // [64 dims][64 keys] SW64
        uint8_t* Vt2 = Vt + 4608;                   // keys 64..71 of a 72-key tile
        uint8_t* Qs = Vt2 + 4608;                     // [64 rows][64B] SW64 (Vt rows 64-71 = fp8 ones)
        float* cs_tab = (float*)Vt;                  // rope tables: prologue only, aliased with Vt
        float* sn_tab = cs_tab + L * 32;
        uint8_t* stK = Qs + 4096;                    // [L][64B] new-token K, then V
        uint8_t* stV = stK + L * 64;
        int* idx_sm = (int*)(stV + L * 64);          // [IR][64] page-table entries, loaded DI tiles ahead
        constexpr int IR = 4, DI = STAGES - 1;
        static_assert(IR >= DI + 1, "index ring");
        *reinterpret_cast<uint32_t*>(Vt + 4096 + (threadIdx.x & 127) * 4) = 0x38383838u;
        reinterpret_cast<uint4*>(Vt2)[threadIdx.x & 127] = make_uint4(0u, 0u, 0u, 0u);
        reinterpret_cast<uint4*>(Vt2)[(threadIdx.x & 127) + 128] = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint32_t*>(Vt2 + 4096 + (threadIdx.x & 127) * 4) = 0x38383838u;

        const int tid = threadIdx.x & 127, warp = tid >> 5, lane = tid & 31, gwarp = threadIdx.x >> 5;
        constexpr bool TS = NTS > 1; constexpr int TP = 8 / NTS;
        const int s = 2 * blockIdx.x + wg, hh = (int)blockIdx.y / NTS, b = blockIdx.z;
        const int th = (int)blockIdx.y % NTS;   // token part (TS)
        auto jg = [&](int j) { return TS ? th * TP + (j % TP) : j; };   // local row token -> request token
        const int NSV = TS ? 32 : 2 * p.nsplit;
        const int hq = TS ? 16 : p.hq, hkv = TS ? 2 : p.hkv;
        const int qkv_stride = (2 * hq + 2 * hkv) * 64;
        const int row_bytes = hkv * 64;
        const int gq = hq / hkv;   // q heads per kv head (8)

        const int seq = p.seq_lens[b];

        if (TS || gridDim.z == 1) {   // speculative L2 prefetch of this request's page-table row
            const int nthr_ = gridDim.x * gridDim.y * blockDim.x;
            const int gt_ = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
            const uintptr_t r0_ = (uintptr_t)(p.page_table + (size_t)b * p.pt_stride);
            const uintptr_t ra_ = r0_ & ~(uintptr_t)127;
            const int nl_ = (int)((r0_ + (uintptr_t)p.pt_stride * 4 - ra_ + 127) >> 7);
            for (int i_ = gt_; i_ < nl_; i_ += nthr_) asm volatile("prefetch.global.L2 [%0];" :: "l"(ra_ + ((uintptr_t)i_ << 7)));
        }
        const bool last = (s == NSV - 1);
        // independent loads first: query rows, rope angles, and (last split) the new tokens' K/V and cache rows
        __nv_bfloat162 qpre[QH ? 1 : ROWS / 4];
    #pragma unroll
        for (int k = 0; k < (QH ? 0 : ROWS / 4); ++k) {
            const int r = warp + 4 * k;
            qpre[k] = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)(b * L + (r >> 3)) * qkv_stride + (hh * gq + (r & 7)) * 64 + 2 * lane);
        }
        // query rows: a half-warp per row, 4 dims per lane (lane & 15)
        const int hl = lane & 15, hr = lane >> 4;
        uint2 qpre8[QH ? ROWS / 8 : 1];
    #pragma unroll
        for (int k = 0; k < (QH ? (ROWS / 8 / NTS) : 0); ++k) {
            const int r = warp + 4 * (2 * k + hr);
            qpre8[k] = *reinterpret_cast<const uint2*>(p.qkv + (size_t)(b * L + jg(r >> 3)) * qkv_stride + (hh * gq + (r & 7)) * 64 + 4 * hl);
        }
        float angp[L * 32 / 128];
        if (TS || p.inv_freq) {
    #pragma unroll
            for (int k = 0; k < L * 32 / 128; ++k) {
                const int i = tid + 128 * k;
                angp[k] = (float)p.positions[b * L + (i >> 5)] * p.inv_freq[i & 31];
            }
        }
        constexpr int NJ = (L + 3) / 4;
        __nv_bfloat162 kpre[NJ], vpre[NJ];
        int64_t locpre[NJ];
        constexpr int NJ8 = (L + 7) / 8;
        uint2 kpre8[NJ8], vpre8[NJ8];
        int64_t locpre8[NJ8];
        if (QH && last) {
    #pragma unroll
            for (int k = 0; k < NJ8; ++k) {
                const int j = warp + 4 * (2 * k + hr);
                if (j < L) {
                    const __nv_bfloat16* base = p.qkv + (size_t)(b * L + j) * qkv_stride;
                    kpre8[k] = *reinterpret_cast<const uint2*>(base + hq * 64 + hh * 64 + 4 * hl);
                    vpre8[k] = *reinterpret_cast<const uint2*>(base + (hq + hkv) * 64 + hh * 64 + 4 * hl);
                    locpre8[k] = p.cache_loc[b * L + j];
                }
            }
        }
        if (!QH && last) {
    #pragma unroll
            for (int k = 0; k < NJ; ++k) {
                const int j = warp + 4 * k;
                if (j < L) {
                    const __nv_bfloat16* base = p.qkv + (size_t)(b * L + j) * qkv_stride;
                    kpre[k] = *reinterpret_cast<const __nv_bfloat162*>(base + hq * 64 + hh * 64 + 2 * lane);
                    vpre[k] = *reinterpret_cast<const __nv_bfloat162*>(base + (hq + hkv) * 64 + hh * 64 + 2 * lane);
                    locpre[k] = p.cache_loc[b * L + j];
                }
            }
        }
        const int lo = TS ? max(0, seq - 2047) : (p.window ? max(0, seq - p.window + 1) : 0);
        const int ncached = seq - lo;
        // whole tiles per split; the last split also takes the L new tokens
        const int chunk = TS ? TK : (((ncached + NSV - 1) / NSV) + TK - 1) / TK * TK;   // TS: window <= 2048, 32 splits
        const int kstart = min(lo + s * chunk, seq);
        const int kend = last ? seq + L : min(lo + (s + 1) * chunk, seq);
        const int nkeys = max(kend - kstart, 0);
        // the last split's final tile may take up to TK + L keys (its rows TK.. are new tokens)
        const int ntiles0_ = last ? (nkeys <= 0 ? 0 : max(1, (nkeys - L + TK - 1) / TK)) : (nkeys + TK - 1) / TK;
        const int ntiles = TS ? min(ntiles0_, 1) : ntiles0_;   // TS: one tile per split
        // positions >= stage_from are the new tokens: their K/V come from smem (stage), not the cache
        const int stage_from = last ? seq : 0x7fffffff;

        // ---- loader: thread covers chunk (tid & 3) of keys (tid >> 2) and 32 + (tid >> 2), K and V ----
        const int* ptab = p.page_table + (size_t)b * p.pt_stride;
        const int kq = tid >> 2, c = tid & 3;
        // cache row of key k of a tile (page_size 1: the raw page-table entry, no dependent math); -1 = none
        const int rem0 = nkeys - kq, rem1 = nkeys - kq - 32;
        const int* pp = ptab + kstart + kq;
        auto load_idx = [&](int tile, int k) -> int {
            const int t64 = tile * TK;
            if (PS1 || p.page_size == 1) {
                if (k == 0) return t64 < rem0 ? __ldg(pp + t64) : -1;
                return t64 < rem1 ? __ldg(pp + t64 + 32) : -1;
            }
            const int kk = k == 0 ? 0 : 32;
            const int pos = kstart + t64 + kq + kk;
            if (t64 >= (k == 0 ? rem0 : rem1)) return -1;
            const int pg = ptab[pos / p.page_size];
            return pg < 0 ? -1 : pg * p.page_size + pos % p.page_size;
        };
        const uint32_t idx_u = smem_u32(idx_sm);
        auto issue_idx = [&](int tile) {   // page_size 1: page-table entries of a tile -> ring (no wait)
            if (PS1 && tid < 64 && tile < ntiles) {
                const int t = tile * TK + tid;
                cp_async4(idx_u + ((tile % IR) * 64 + tid) * 4, ptab + kstart + (t < nkeys ? t : 0), t < nkeys ? 4 : 0);
            }
        };
        const uint8_t* kbase = p.k_cache + hh * 64 + c * 16;
        const uint8_t* vbase = p.v_cache + hh * 64 + c * 16;
        const uint32_t ks_u = smem_u32(Ks), vs_u = smem_u32(Vs);
        const uint32_t d0 = kq * 64 + ((c ^ ((kq >> 1) & 3)) << 4);
        const uint32_t d1 = (kq + 32) * 64 + ((c ^ (((kq + 32) >> 1) & 3)) << 4);
        const uint32_t rbu = (uint32_t)row_bytes;
        const ptrdiff_t vdiff = p.v_cache - p.k_cache;
        const uint32_t kd0 = ks_u + d0, kd1 = ks_u + d1, vd0 = vs_u + d0, vd1 = vs_u + d1;
        // staged: false in the prologue (stage not yet built: new-token rows are skipped and patched later)
        auto issue = [&](int tile, int r0, int r1, bool staged) {
            if (tile < ntiles) {
                const uint32_t so = (tile % STAGES) * 4608;
                const uint32_t u0 = (uint32_t)max(r0, 0), u1 = (uint32_t)max(r1, 0);
                const int z0 = r0 >= 0 ? 16 : 0, z1 = r1 >= 0 ? 16 : 0;
                if (kstart + (tile + 1) * TK <= stage_from) {
                    cp_async16(ks_u + so + d0, kbase + (size_t)u0 * rbu, z0);
                    cp_async16(ks_u + so + d1, kbase + (size_t)u1 * rbu, z1);
                    cp_async16(vs_u + so + d0, vbase + (size_t)u0 * rbu, z0);
                    cp_async16(vs_u + so + d1, vbase + (size_t)u1 * rbu, z1);
                } else {
                    const int pos0 = kstart + tile * TK + kq, pos1 = pos0 + 32;
                    if (pos0 >= stage_from && pos0 < kend) {
                        if (staged) {
                            *reinterpret_cast<uint4*>(Ks + so + d0) = *reinterpret_cast<const uint4*>(stK + (pos0 - seq) * 64 + c * 16);
                            *reinterpret_cast<uint4*>(Vs + so + d0) = *reinterpret_cast<const uint4*>(stV + (pos0 - seq) * 64 + c * 16);
                        }
                    } else {
                        cp_async16(ks_u + so + d0, kbase + (size_t)u0 * rbu, z0);
                        cp_async16(vs_u + so + d0, vbase + (size_t)u0 * rbu, z0);
                    }
                    if (pos1 >= stage_from && pos1 < kend) {
                        if (staged) {
                            *reinterpret_cast<uint4*>(Ks + so + d1) = *reinterpret_cast<const uint4*>(stK + (pos1 - seq) * 64 + c * 16);
                            *reinterpret_cast<uint4*>(Vs + so + d1) = *reinterpret_cast<const uint4*>(stV + (pos1 - seq) * 64 + c * 16);
                        }
                    } else {
                        cp_async16(ks_u + so + d1, kbase + (size_t)u1 * rbu, z1);
                        cp_async16(vs_u + so + d1, vbase + (size_t)u1 * rbu, z1);
                    }
                    if (staged && last && tile == ntiles - 1 && tid < 32) {
                        const int key = TK + (tid >> 2), pos = kstart + tile * TK + key;
                        if (pos < kend) {
                            const uint32_t dd = key * 64 + ((c ^ ((key >> 1) & 3)) << 4);
                            *reinterpret_cast<uint4*>(Ks + so + dd) = *reinterpret_cast<const uint4*>(stK + (pos - seq) * 64 + c * 16);
                            *reinterpret_cast<uint4*>(Vs + so + dd) = *reinterpret_cast<const uint4*>(stV + (pos - seq) * 64 + c * 16);
                        }
                    }
                }
            }
        };

        int ia = load_idx(0, 0), ib = load_idx(0, 1);
    #pragma unroll
        for (int st = 0; st < STAGES - 1; ++st) {
            const int na = load_idx(st + 1, 0), nb = load_idx(st + 1, 1);
            issue(st, ia, ib, false);
            cp_commit();
            ia = na; ib = nb;
        }
        if (TS || p.inv_freq) {
    #pragma unroll
            for (int k = 0; k < L * 32 / 128; ++k) {
                const int i = tid + 128 * k;
                float sv, cv;
                sincosf(angp[k], &sv, &cv);
                cs_tab[i] = cv; sn_tab[i] = sv;
            }
        }
        named_bar(2 + wg, 128);
    if constexpr (QH) {
    #pragma unroll
        for (int k = 0; k < (ROWS / 8 / NTS); ++k) {
            const int r = warp + 4 * (2 * k + hr);     // = token*8 + head
            const int j = jg(r >> 3);
            const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qpre8[k].x));
            const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qpre8[k].y));
            float x0 = a01.x, x1 = a01.y, x2 = a23.x, x3 = a23.y;
            float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    #pragma unroll
            for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
            float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            x0 *= rn; x1 *= rn; x2 *= rn; x3 *= rn;
            if (TS || p.inv_freq) {
                const float2 cc = *reinterpret_cast<const float2*>(cs_tab + j * 32 + 2 * hl);
                const float2 sn = *reinterpret_cast<const float2*>(sn_tab + j * 32 + 2 * hl);
                const float y0 = x0 * cc.x - x1 * sn.x, y1 = x0 * sn.x + x1 * cc.x;
                const float y2 = x2 * cc.y - x3 * sn.y, y3 = x2 * sn.y + x3 * cc.y;
                x0 = y0; x1 = y1; x2 = y2; x3 = y3;
            }
            const int off = r * 64 + ((((hl >> 2) ^ ((r >> 1) & 3))) << 4) + (hl & 3) * 4;
            const uint32_t qw_ = (uint32_t)pack_e4m3x2(x0, x1) | ((uint32_t)pack_e4m3x2(x2, x3) << 16);
            *reinterpret_cast<uint32_t*>(Qs + off) = qw_;
            #pragma unroll
            for (int m_ = 1; m_ < NTS; ++m_) *reinterpret_cast<uint32_t*>(Qs + off + m_ * TP * 8 * 64) = qw_;   // rows repeat
        }
        } else {
    #pragma unroll
        for (int k = 0; k < ROWS / 4; ++k) {
            const int r = warp + 4 * k;     // = token*8 + head
            const int j = r >> 3;
            __nv_bfloat162 v2 = qpre[k];
            float x0 = __bfloat162float(v2.x), x1 = __bfloat162float(v2.y);
            float ss = x0 * x0 + x1 * x1;
    #pragma unroll
            for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
            float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            x0 *= rn; x1 *= rn;
            if (TS || p.inv_freq) {
                float cc = cs_tab[j * 32 + lane], sn = sn_tab[j * 32 + lane];
                float y0 = x0 * cc - x1 * sn, y1 = x0 * sn + x1 * cc;
                x0 = y0; x1 = y1;
            }
            const int off = r * 64 + ((((lane >> 3) ^ ((r >> 1) & 3))) << 4) + (lane & 7) * 2;
            *reinterpret_cast<uint16_t*>(Qs + off) = pack_e4m3x2(x0, x1);
        }
        }
        if (last) {
            const float ksc = __frcp_rn(kscl), vsc = __frcp_rn(vscl);
            if constexpr (QH) {
    #pragma unroll
            for (int k = 0; k < NJ8; ++k) {
                const int j = warp + 4 * (2 * k + hr);
                if (j < L) {
                    const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kpre8[k].x));
                    const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kpre8[k].y));
                    float x0 = a01.x, x1 = a01.y, x2 = a23.x, x3 = a23.y;
                    float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    #pragma unroll
                    for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
                    float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
                    x0 *= rn; x1 *= rn; x2 *= rn; x3 *= rn;
                    if (TS || p.inv_freq) {
                        const float2 cc = *reinterpret_cast<const float2*>(cs_tab + j * 32 + 2 * hl);
                        const float2 sn = *reinterpret_cast<const float2*>(sn_tab + j * 32 + 2 * hl);
                        const float y0 = x0 * cc.x - x1 * sn.x, y1 = x0 * sn.x + x1 * cc.x;
                        const float y2 = x2 * cc.y - x3 * sn.y, y3 = x2 * sn.y + x3 * cc.y;
                        x0 = y0; x1 = y1; x2 = y2; x3 = y3;
                    }
                    const uint32_t k8 = (uint32_t)pack_e4m3x2(x0 * ksc, x1 * ksc) | ((uint32_t)pack_e4m3x2(x2 * ksc, x3 * ksc) << 16);
                    const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vpre8[k].x));
                    const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vpre8[k].y));
                    const uint32_t v8 = (uint32_t)pack_e4m3x2(v01.x * vsc, v01.y * vsc) | ((uint32_t)pack_e4m3x2(v23.x * vsc, v23.y * vsc) << 16);
                    const int64_t row = locpre8[k];
                    *reinterpret_cast<uint32_t*>(p.k_cache + row * row_bytes + hh * 64 + 4 * hl) = k8;
                    *reinterpret_cast<uint32_t*>(p.v_cache + row * row_bytes + hh * 64 + 4 * hl) = v8;
                    *reinterpret_cast<uint32_t*>(stK + j * 64 + 4 * hl) = k8;
                    *reinterpret_cast<uint32_t*>(stV + j * 64 + 4 * hl) = v8;
                    const int rel = seq + j - kstart;
                    const int tile = min(rel >> 6, ntiles - 1);
                    if (tile < STAGES - 1 && tile >= 0) {
                        const int key = rel - TK * tile;
                        const int dd = (tile % STAGES) * 4608 + key * 64 + ((((hl >> 2) ^ ((key >> 1) & 3))) << 4) + (hl & 3) * 4;
                        *reinterpret_cast<uint32_t*>(Ks + dd) = k8;
                        *reinterpret_cast<uint32_t*>(Vs + dd) = v8;
                    }
                }
            }
            } else
    #pragma unroll
            for (int k = 0; k < NJ; ++k) {
                const int j = warp + 4 * k;
                if (j < L) {
                    float x0 = __bfloat162float(kpre[k].x), x1 = __bfloat162float(kpre[k].y);
                    float ss = x0 * x0 + x1 * x1;
    #pragma unroll
                    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
                    float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
                    x0 *= rn; x1 *= rn;
                    if (TS || p.inv_freq) {
                        float cc = cs_tab[j * 32 + lane], sn = sn_tab[j * 32 + lane];
                        float y0 = x0 * cc - x1 * sn, y1 = x0 * sn + x1 * cc;
                        x0 = y0; x1 = y1;
                    }
                    const uint16_t k8 = pack_e4m3x2(x0 * ksc, x1 * ksc);
                    const uint16_t v8 = pack_e4m3x2(__bfloat162float(vpre[k].x) * vsc, __bfloat162float(vpre[k].y) * vsc);
                    const int64_t row = locpre[k];
                    *reinterpret_cast<uint16_t*>(p.k_cache + row * row_bytes + hh * 64 + 2 * lane) = k8;
                    *reinterpret_cast<uint16_t*>(p.v_cache + row * row_bytes + hh * 64 + 2 * lane) = v8;
                    *reinterpret_cast<uint16_t*>(stK + j * 64 + 2 * lane) = k8;
                    *reinterpret_cast<uint16_t*>(stV + j * 64 + 2 * lane) = v8;
                }
            }
            if constexpr (!QH) named_bar(2 + wg, 128);
            // new-token rows of the tiles issued in the prologue
            for (int i = tid; i < (QH ? 0 : L * 8); i += 128) {
                const int j = i >> 3, c2 = (i >> 1) & 3, isv = i & 1;
                const int rel = seq + j - kstart;
                const int tile = min(rel >> 6, ntiles - 1);
                if (tile < STAGES - 1 && tile >= 0) {
                    const int key = rel - TK * tile;
                    uint8_t* dst = (isv ? Vs : Ks) + (tile % STAGES) * 4608 + key * 64 + ((c2 ^ ((key >> 1) & 3)) << 4);
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>((isv ? stV : stK) + j * 64 + c2 * 16);
                }
            }
        }
        fence_async_smem();
        named_bar(2 + wg, 128);

        const int wq = warp;          // rows 16wq..16wq+15
        const int g = lane >> 2, t = lane & 3;
        const int tokA = 2 * wq, tokB = 2 * wq + 1;
        const int posA = seq + jg(tokA), posB = seq + jg(tokB);
        const int win = TS ? 2048 : p.window;
        const float sc = p.score_scale * (kscl);
        const uint64_t dq0 = make_desc(smem_u32(Qs), 512, 2);
        const uint64_t dk0 = make_desc(ks_u, 512, 2);
        const uint64_t dv = make_desc(smem_u32(Vt), 512, 2);
        const uint64_t dv2 = make_desc(smem_u32(Vt2), 512, 2);

        float o[36];
    #pragma unroll
        for (int i = 0; i < 36; ++i) o[i] = 0.f;
        uint32_t sfr[18];
        float mA = -INFINITY, mB = -INFINITY;

        for (int it = 0; it < ntiles && (!TS || it < 1); ++it) {
            cp_wait<STAGES - 2>();
            fence_async_smem();
            named_bar(2 + wg, 128);
            if (TS) {
            } else if (PS1) {
                const int T = it + STAGES - 1;
                const int na = load_idx(it + STAGES, 0), nb = load_idx(it + STAGES, 1);
                if (T < ntiles) {
                    int ra = ia, rb = ib;
                    if (kstart + (T + 1) * TK <= stage_from) {
                        const uint32_t so = ((uint32_t)T % STAGES) * 4608;
                        const uint8_t* ka = kbase + (size_t)(uint32_t)max(ra, 0) * rbu;
                        const uint8_t* kb2 = kbase + (size_t)(uint32_t)max(rb, 0) * rbu;
                        const int za = ra >= 0 ? 16 : 0, zb = rb >= 0 ? 16 : 0;
                        cp_async16(kd0 + so, ka, za);
                        cp_async16(kd1 + so, kb2, zb);
                        cp_async16(vd0 + so, ka + vdiff, za);
                        cp_async16(vd1 + so, kb2 + vdiff, zb);
                    } else {
                        issue(T, ra, rb, true);
                    }
                }
                cp_commit();
                ia = na; ib = nb;
            } else {
                const int na = load_idx(it + STAGES, 0), nb = load_idx(it + STAGES, 1);
                issue(it + STAGES - 1, ia, ib, true);
                cp_commit();
                ia = na; ib = nb;
            }
            const int slot = it % STAGES;
            const bool ext = last && it == ntiles - 1 && nkeys - it * TK > TK;
            {
                const uint64_t db = dk0 + (uint64_t)(slot * 288);
                wg_fence();
                wgmma_ss18(sfr, dq0, db, 0);
                wgmma_ss18(sfr, dq0 + 2, db + 2, 1);
                wg_commit();
            }
            // V^T for this tile: warp wq handles dims 16wq..16wq+15 (= 16B chunk wq of each 64B row)
            {
                const uint8_t* vtile = Vs + slot * 4608;
    #pragma unroll
                for (int blk = 0; blk < 2; ++blk) {
                    const int key = blk * 32 + lane;
                    const uint32_t addr = smem_u32(vtile + key * 64 + (((wq ^ ((key >> 1) & 3))) << 4));
                    uint32_t r0, r1, r2, r3;
                    ldsm_x4_t(addr, r0, r1, r2, r3);
                    uint32_t w[4] = {__byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531),
                                     __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531)};
    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        int d = 16 * wq + 2 * g + (q & 1);
                        int kb = blk * 32 + (q >> 1) * 16 + 4 * t;
                        *reinterpret_cast<uint32_t*>(Vt + d * 64 + ((((kb >> 4) ^ ((d >> 1) & 3))) << 4) + (kb & 15)) = w[q];
                    }
                }
            }
            if (ext) {   // keys 64..71 -> Vt2 at logical k 4t', 4t'+1 (key 64 + 2t' + i), zero when past kend
                const int d = tid >> 1, hf = tid & 1;
                const int tbx = kstart + it * TK + TK;
                const uint8_t* vtile = Vs + slot * 4608;
    #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    const int tq = 2 * hf + u, ka = TK + 2 * tq;
                    const int off = (((d >> 4) ^ (tq & 3)) << 4) + (d & 15);
                    const uint32_t va = (tbx + 2 * tq < kend) ? vtile[ka * 64 + off] : 0u;
                    const uint32_t vb = (tbx + 2 * tq + 1 < kend) ? vtile[(ka + 1) * 64 + off] : 0u;
                    *reinterpret_cast<uint16_t*>(Vt2 + d * 64 + (((d >> 1) & 3) << 4) + 4 * tq) = (uint16_t)(va | (vb << 8));
                }
            }
            fence_async_smem();
            __syncwarp();
            named_bar(4 + wg, 128);
            wg_wait<0>();
            reg_fence18(sfr);

            uint32_t pa[2][4];
            float alA, alB;
            bool grow;
            {
                const int tb = kstart + it * TK;
                const bool need_mask = (tb + TK - 1 >= kend) || (tb + TK - 1 > seq) || (win && tb <= seq + (L - 1) - win);
                if (need_mask || ext) {
    #pragma unroll
                    for (int n = 0; n < 9; ++n) {
                        if (n == 8 && !ext) break;
    #pragma unroll
                        for (int rr = 0; rr < 2; ++rr) {
                            const int pr = rr ? posB : posA;
                            const int kp = tb + n * 8 + 2 * t;
                            const bool ok0 = (kp < kend) && (kp <= pr) && (!win || kp > pr - win);
                            const bool ok1 = (kp + 1 < kend) && (kp + 1 <= pr) && (!win || kp + 1 > pr - win);
                            uint32_t v = sfr[2 * n + rr];
                            v = ok0 ? v : ((v & 0xFFFF0000u) | 0xFC00u);
                            v = ok1 ? v : ((v & 0x0000FFFFu) | 0xFC000000u);
                            sfr[2 * n + rr] = v;
                        }
                    }
                }
                if (!ext) { sfr[16] = 0xFC00FC00u; sfr[17] = 0xFC00FC00u; }
                uint32_t xa = hmax2u(sfr[0], sfr[2]), xb = hmax2u(sfr[1], sfr[3]);
    #pragma unroll
                for (int n = 2; n < 9; ++n) { xa = hmax2u(xa, sfr[2 * n]); xb = hmax2u(xb, sfr[2 * n + 1]); }
                float2 fa = h22f(xa), fb = h22f(xb);
                float mxA = fmaxf(fa.x, fa.y), mxB = fmaxf(fb.x, fb.y);
                mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 1));
                mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 2));
                mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 1));
                mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 2));
                const float mnA = ceilf(fmaxf(mA, mxA * sc) * 8.f) * 0.125f, mnB = ceilf(fmaxf(mB, mxB * sc) * 8.f) * 0.125f;
                grow = __any_sync(0xffffffff, mnA > mA || mnB > mB);
                alA = (mA == -INFINITY) ? 0.f : ex2(mA - mnA);
                alB = (mB == -INFINITY) ? 0.f : ex2(mB - mnB);
                mA = mnA; mB = mnB;
                const float bA = (mA == -INFINITY) ? 1144.f : 1144.f - 8.f * mA;
                const float bB = (mB == -INFINITY) ? 1144.f : 1144.f - 8.f * mB;
                const uint32_t sc2 = f2h2(8.f * sc, 8.f * sc), bA2 = f2h2(bA, bA), bB2 = f2h2(bB, bB), lo2 = 0x64006400u;
    #pragma unroll
                for (int n = 0; n < 9; ++n) {
                    sfr[2 * n] = hmax2u(hfma2u(sfr[2 * n], sc2, bA2), lo2);
                    sfr[2 * n + 1] = hmax2u(hfma2u(sfr[2 * n + 1], sc2, bB2), lo2);
                }
    #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const uint32_t* q8 = sfr + 8 * m;
                    pa[m][0] = __byte_perm(q8[0], q8[2], 0x6420);
                    pa[m][1] = __byte_perm(q8[1], q8[3], 0x6420);
                    pa[m][2] = __byte_perm(q8[4], q8[6], 0x6420);
                    pa[m][3] = __byte_perm(q8[5], q8[7], 0x6420);
                }
            }
            if (grow) {
    #pragma unroll
                for (int n = 0; n < 9; ++n) {
                    o[4 * n] *= alA; o[4 * n + 1] *= alA; o[4 * n + 2] *= alB; o[4 * n + 3] *= alB;
                }
            }
            wg_fence();
            wgmma_rs72(o, pa[0][0], pa[0][1], pa[0][2], pa[0][3], dv);
            wgmma_rs72(o, pa[1][0], pa[1][1], pa[1][2], pa[1][3], dv + 2);
            wgmma_rs72(o, __byte_perm(sfr[16], 0u, 0x4420), __byte_perm(sfr[17], 0u, 0x4420), 0u, 0u, dv2);   // A = 0 when !ext (no divergent wgmma)
            wg_commit();
            wg_wait<0>();
            reg_fence36(o);
        }
        cp_wait<0>();

        const float lA = o[32], lB = o[34];

        const int head = hh * gq + g;
        named_bar(2 + wg, 128);
        {
            float* part = reinterpret_cast<float*>(Ks);   // [64 rows j = tok * 8 + g][68] = {m, l, -, -, o[64]}
            float* pa = part + (tokA * 8 + g) * 68;
            float* pb = part + (tokB * 8 + g) * 68;
    #pragma unroll
            for (int n = 0; n < 8; ++n) {
                *reinterpret_cast<float2*>(pa + 4 + 8 * n + 2 * t) = make_float2(o[4 * n], o[4 * n + 1]);
                *reinterpret_cast<float2*>(pb + 4 + 8 * n + 2 * t) = make_float2(o[4 * n + 2], o[4 * n + 3]);
            }
            if (t == 0) { pa[0] = mA; pa[1] = lA; pb[0] = mB; pb[1] = lB; }
        }
        // owner rows of this CTA: j = rank + 16 * kq, kq = gwarp >> 1 (C = 16, 64 rows); prefetch their gates
        const int rank = (int)cluster_rank();
        const int C = TS ? 16 : csize;
        const int jo = rank + C * (gwarp >> 1);
        const int Ro = (b * L + jg(jo / 8)) * hq + hh * gq + (jo % 8);
        const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)(Ro / hq) * qkv_stride + (hq + 2 * hkv) * 64 + (Ro % hq) * 64 + 2 * lane);
        __syncthreads();
        float* part0 = reinterpret_cast<float*>(smem0);
        const float* part1 = reinterpret_cast<const float*>(smem0 + WGB);
        // push row r's partial into owner (r % C), slot (r / C) * C + rank of its recv [64][68]
        const uint32_t rbase = smem_u32(recv);
        if (threadIdx.x == 0) cmb_expect(cmb_, (uint32_t)(((64 / NTS) - rank + C - 1) / C) * C * 144u);
        cl_wait();   // every CTA's mbarrier is initialised
        for (int i = threadIdx.x; i < (64 / NTS) * 9; i += 256) {
            const int r = i / 9, q = i - r * 9;
            const uint32_t ra = mapa(rbase + (((r / C) * C + rank) * 36 + q * 4) * 4, r % C);
            const uint32_t mb = mapa(cmb_, r % C);
            const float* pr0 = part0 + r * 68;
            const float* pr1 = part1 + r * 68;
            const float m0 = pr0[0], l0 = pr0[1], m1 = pr1[0], l1 = pr1[1];
            const float M = fmaxf(m0, m1);
            const float w0 = (m0 == -INFINITY) ? 0.f : ex2(m0 - M), w1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - M);
            if (q == 0) {
                st_async4f(ra, mb, make_float4(M, w0 * l0 + w1 * l1, 0.f, 0.f));
            } else {
                const float4 a0 = reinterpret_cast<const float4*>(pr0 + 4)[2 * q - 2], a1 = reinterpret_cast<const float4*>(pr0 + 4)[2 * q - 1];
                const float4 b0 = reinterpret_cast<const float4*>(pr1 + 4)[2 * q - 2], b1 = reinterpret_cast<const float4*>(pr1 + 4)[2 * q - 1];
                st_async4u(ra, mb, pack_bf2(w0 * a0.x + w1 * b0.x, w0 * a0.y + w1 * b0.y), pack_bf2(w0 * a0.z + w1 * b0.z, w0 * a0.w + w1 * b0.w),
                           pack_bf2(w0 * a1.x + w1 * b1.x, w0 * a1.y + w1 * b1.y), pack_bf2(w0 * a1.z + w1 * b1.z, w0 * a1.w + w1 * b1.w));
            }
        }
        __syncthreads();   // part0 is reused below
        cmb_wait0(cmb_);
        {
            const int kq = gwarp >> 1, half = gwarp & 1;
            const float* rv = recv + kq * C * 36;
            float M = -INFINITY;
    #pragma unroll
            for (int c = 0; c < 16; ++c) M = fmaxf(M, rv[c * 36]);
            float l = 0.f, a0 = 0.f, a1 = 0.f;
    #pragma unroll
            for (int c8 = 0; c8 < 8; ++c8) {
                const int c = half * 8 + c8;
                const float mc = rv[c * 36];
                const float w = (mc == -INFINITY) ? 0.f : ex2(mc - M);
                const float2 ov = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(rv + c * 36 + 4 + lane));
                l += w * rv[c * 36 + 1]; a0 += w * ov.x; a1 += w * ov.y;
            }
            float* tmp = part0;   // pushed already: reuse as [8 warps][68]
            *reinterpret_cast<float2*>(tmp + gwarp * 68 + 4 + 2 * lane) = make_float2(a0, a1);
            if (lane == 0) tmp[gwarp * 68] = l;
            __syncthreads();
            if (half == 0 && (kq < 4 / NTS)) {
                const float2 v = *reinterpret_cast<const float2*>(tmp + (gwarp + 1) * 68 + 4 + 2 * lane);
                a0 += v.x; a1 += v.y; l += tmp[(gwarp + 1) * 68];
                const float inv = __fdividef(vscl, l);
                a0 *= inv; a1 *= inv;
                float ss = a0 * a0 + a1 * a1;
    #pragma unroll
                for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
                const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
                const float s0 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.x)));
                const float s1 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.y)));
                __nv_bfloat162 res;
                res.x = __float2bfloat16(a0 * rn * s0);
                res.y = __float2bfloat16(a1 * rn * s1);
                *reinterpret_cast<__nv_bfloat162*>(outp + (size_t)Ro * 64 + 2 * lane) = res;
            }
        }
    }


    DEVI void wgmma_ss16n128(uint32_t* d, uint64_t da, uint64_t db, int scale_d) {
        asm volatile(
            "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]), "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]), "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
            : "l"(da), "l"(db), "r"(scale_d));
    }
    DEVI void reg_fence32u(uint32_t* d) {
    #pragma unroll
        for (int i = 0; i < 32; ++i) asm volatile("" : "+r"(d[i]) :: "memory");
    }
    // ---- verify kernel for long contexts: as attn_h with 128-key tiles (half the per-tile syncs per key) ----
    template <int L, int STAGES, int MINB>
    __global__ void __launch_bounds__(128, MINB) attn_h2(Params p) {
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
        const float kscl = *p.k_scale, vscl = *p.v_scale;
        constexpr int TK = 128, NR = TK / 32, TB = TK * 64;
        constexpr int ROWS = L * 8;
        static_assert(L == 8, "verify block");
        extern __shared__ uint8_t smem_raw[];
        const uint32_t raw_u32 = smem_u32(smem_raw);
        uint8_t* smem = smem_raw + (((raw_u32 + 1023) & ~1023u) - raw_u32);
        uint8_t* Ks = smem;                          // [STAGES][128 keys][64B]  SW64
        uint8_t* Vs = Ks + STAGES * TB;              // [STAGES][128 keys][64B]  SW64
        uint8_t* Vt = Vs + STAGES * TB;              // 2 x [64 dims][64 keys] SW64
        uint8_t* Qs = Vt + 8192;                     // [64 rows][64B] SW64
        float* cs_tab = (float*)Vt;                  // rope tables: prologue only, aliased with Vt
        float* sn_tab = cs_tab + L * 32;
        uint8_t* stK = Qs + 4096;                    // [L][64B] new-token K, then V
        uint8_t* stV = stK + L * 64;

        const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
        const int s = blockIdx.x, hh = blockIdx.y, b = blockIdx.z;
        const int hq = p.hq, hkv = p.hkv;
        const int qkv_stride = (2 * hq + 2 * hkv) * 64;
        const int row_bytes = hkv * 64;
        const int gq = hq / hkv;

        const int seq = p.seq_lens[b];
        const bool last = (s == p.nsplit - 1);
        __nv_bfloat162 qpre[ROWS / 4];
    #pragma unroll
        for (int k = 0; k < ROWS / 4; ++k) {
            const int r = warp + 4 * k;
            qpre[k] = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)(b * L + (r >> 3)) * qkv_stride + (hh * gq + (r & 7)) * 64 + 2 * lane);
        }
        float angp[L * 32 / 128];
        if (p.inv_freq) {
    #pragma unroll
            for (int k = 0; k < L * 32 / 128; ++k) {
                const int i = tid + 128 * k;
                angp[k] = (float)p.positions[b * L + (i >> 5)] * p.inv_freq[i & 31];
            }
        }
        constexpr int NJ = (L + 3) / 4;
        __nv_bfloat162 kpre[NJ], vpre[NJ];
        int64_t locpre[NJ];
        if (last) {
    #pragma unroll
            for (int k = 0; k < NJ; ++k) {
                const int j = warp + 4 * k;
                if (j < L) {
                    const __nv_bfloat16* base = p.qkv + (size_t)(b * L + j) * qkv_stride;
                    kpre[k] = *reinterpret_cast<const __nv_bfloat162*>(base + hq * 64 + hh * 64 + 2 * lane);
                    vpre[k] = *reinterpret_cast<const __nv_bfloat162*>(base + (hq + hkv) * 64 + hh * 64 + 2 * lane);
                    locpre[k] = p.cache_loc[b * L + j];
                }
            }
        }
        const int lo = p.window ? max(0, seq - p.window + 1) : 0;
        const int ncached = seq - lo;
        const int chunk = (ncached + p.nsplit - 1) / p.nsplit;
        const int kstart = min(lo + s * chunk, seq);
        const int kend = last ? seq + L : min(lo + (s + 1) * chunk, seq);
        const int nkeys = max(kend - kstart, 0);
        const int ntiles = (nkeys + TK - 1) / TK;
        const int stage_from = last ? seq : 0x7fffffff;

        // ---- loader: thread covers chunk (tid & 3) of keys (tid >> 2) + 32j, j < NR, K and V ----
        const int* ptab = p.page_table + (size_t)b * p.pt_stride;
        const int kq = tid >> 2, c = tid & 3;
        const int rem = nkeys - kq;
        const int* pp = ptab + kstart + kq;
        auto load_idx = [&](int tile, int j) -> int {
            const int t0 = tile * TK + 32 * j;
            if (t0 >= rem) return -1;
            if (p.page_size == 1) return __ldg(pp + t0);
            const int pos = kstart + t0 + kq;
            const int pg = ptab[pos / p.page_size];
            return pg < 0 ? -1 : pg * p.page_size + pos % p.page_size;
        };
        const uint8_t* kbase = p.k_cache + hh * 64 + c * 16;
        const ptrdiff_t vdiff = p.v_cache - p.k_cache;
        const uint32_t ks_u = smem_u32(Ks), vs_u = smem_u32(Vs);
        const uint32_t d0 = kq * 64 + ((c ^ ((kq >> 1) & 3)) << 4);   // + 2048 j (same swizzle for kq + 32j)
        const uint32_t rbu = (uint32_t)row_bytes;
        auto issue = [&](int tile, const int* r, bool staged) {
            if (tile < ntiles) {
                const uint32_t so = ((uint32_t)tile % STAGES) * TB + d0;
                if (kstart + (tile + 1) * TK <= stage_from) {
    #pragma unroll
                    for (int j = 0; j < NR; ++j) {
                        const uint8_t* ka = kbase + (size_t)(uint32_t)max(r[j], 0) * rbu;
                        const int z = r[j] >= 0 ? 16 : 0;
                        cp_async16(ks_u + so + 2048 * j, ka, z);
                        cp_async16(vs_u + so + 2048 * j, ka + vdiff, z);
                    }
                } else {
    #pragma unroll
                    for (int j = 0; j < NR; ++j) {
                        const int pos = kstart + tile * TK + kq + 32 * j;
                        if (pos >= stage_from && pos < kend) {
                            if (staged) {
                                *reinterpret_cast<uint4*>(Ks + so + 2048 * j) = *reinterpret_cast<const uint4*>(stK + (pos - seq) * 64 + c * 16);
                                *reinterpret_cast<uint4*>(Vs + so + 2048 * j) = *reinterpret_cast<const uint4*>(stV + (pos - seq) * 64 + c * 16);
                            }
                        } else {
                            const uint8_t* ka = kbase + (size_t)(uint32_t)max(r[j], 0) * rbu;
                            const int z = r[j] >= 0 ? 16 : 0;
                            cp_async16(ks_u + so + 2048 * j, ka, z);
                            cp_async16(vs_u + so + 2048 * j, ka + vdiff, z);
                        }
                    }
                }
            }
        };

        int ix[NR];
    #pragma unroll
        for (int j = 0; j < NR; ++j) ix[j] = load_idx(0, j);
    #pragma unroll
        for (int st = 0; st < STAGES - 1; ++st) {
            int nx[NR];
    #pragma unroll
            for (int j = 0; j < NR; ++j) nx[j] = load_idx(st + 1, j);
            issue(st, ix, false);
            cp_commit();
    #pragma unroll
            for (int j = 0; j < NR; ++j) ix[j] = nx[j];
        }
        if (p.inv_freq) {
    #pragma unroll
            for (int k = 0; k < L * 32 / 128; ++k) {
                const int i = tid + 128 * k;
                float sv, cv;
                sincosf(angp[k], &sv, &cv);
                cs_tab[i] = cv; sn_tab[i] = sv;
            }
        }
        __syncthreads();
    #pragma unroll
        for (int k = 0; k < ROWS / 4; ++k) {
            const int r = warp + 4 * k;
            const int j = r >> 3;
            __nv_bfloat162 v2 = qpre[k];
            float x0 = __bfloat162float(v2.x), x1 = __bfloat162float(v2.y);
            float ss = x0 * x0 + x1 * x1;
    #pragma unroll
            for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
            float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            x0 *= rn; x1 *= rn;
            if (p.inv_freq) {
                float cc = cs_tab[j * 32 + lane], sn = sn_tab[j * 32 + lane];
                float y0 = x0 * cc - x1 * sn, y1 = x0 * sn + x1 * cc;
                x0 = y0; x1 = y1;
            }
            const int off = r * 64 + ((((lane >> 3) ^ ((r >> 1) & 3))) << 4) + (lane & 7) * 2;
            *reinterpret_cast<uint16_t*>(Qs + off) = pack_e4m3x2(x0, x1);
        }
        if (last) {
            const float ksc = 1.f / kscl, vsc = 1.f / vscl;
    #pragma unroll
            for (int k = 0; k < NJ; ++k) {
                const int j = warp + 4 * k;
                if (j < L) {
                    float x0 = __bfloat162float(kpre[k].x), x1 = __bfloat162float(kpre[k].y);
                    float ss = x0 * x0 + x1 * x1;
    #pragma unroll
                    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
                    float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
                    x0 *= rn; x1 *= rn;
                    if (p.inv_freq) {
                        float cc = cs_tab[j * 32 + lane], sn = sn_tab[j * 32 + lane];
                        float y0 = x0 * cc - x1 * sn, y1 = x0 * sn + x1 * cc;
                        x0 = y0; x1 = y1;
                    }
                    const uint16_t k8 = pack_e4m3x2(x0 * ksc, x1 * ksc);
                    const uint16_t v8 = pack_e4m3x2(__bfloat162float(vpre[k].x) * vsc, __bfloat162float(vpre[k].y) * vsc);
                    const int64_t row = locpre[k];
                    *reinterpret_cast<uint16_t*>(p.k_cache + row * row_bytes + hh * 64 + 2 * lane) = k8;
                    *reinterpret_cast<uint16_t*>(p.v_cache + row * row_bytes + hh * 64 + 2 * lane) = v8;
                    *reinterpret_cast<uint16_t*>(stK + j * 64 + 2 * lane) = k8;
                    *reinterpret_cast<uint16_t*>(stV + j * 64 + 2 * lane) = v8;
                }
            }
            __syncthreads();
            for (int i = tid; i < L * 8; i += 128) {
                const int j = i >> 3, c2 = (i >> 1) & 3, isv = i & 1;
                const int rel = seq + j - kstart;
                const int tile = rel / TK;
                if (tile < STAGES - 1 && tile < ntiles) {
                    const int key = rel % TK;
                    uint8_t* dst = (isv ? Vs : Ks) + (tile % STAGES) * TB + key * 64 + ((c2 ^ ((key >> 1) & 3)) << 4);
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>((isv ? stV : stK) + j * 64 + c2 * 16);
                }
            }
        }
        fence_async_smem();
        __syncthreads();

        const int wq = warp;
        const int g = lane >> 2, t = lane & 3;
        const int tokA = 2 * wq, tokB = 2 * wq + 1;
        const int posA = seq + tokA, posB = seq + tokB;
        const int win = p.window;
        const float sc = p.score_scale * (kscl);
        const uint64_t dq0 = make_desc(smem_u32(Qs), 512, 2);
        const uint64_t dk0 = make_desc(ks_u, 512, 2);
        const uint64_t dv = make_desc(smem_u32(Vt), 512, 2);

        float o[32];
    #pragma unroll
        for (int i = 0; i < 32; ++i) o[i] = 0.f;
        uint32_t sfr[32];
        float mA = -INFINITY, mB = -INFINITY, lA = 0.f, lB = 0.f;

        for (int it = 0; it < ntiles; ++it) {
            cp_wait<STAGES - 2>();
            fence_async_smem();
            __syncthreads();
            {
                int nx[NR];
    #pragma unroll
                for (int j = 0; j < NR; ++j) nx[j] = load_idx(it + STAGES, j);
                issue(it + STAGES - 1, ix, true);
                cp_commit();
    #pragma unroll
                for (int j = 0; j < NR; ++j) ix[j] = nx[j];
            }
            const int slot = it % STAGES;
            {
                const uint64_t db = dk0 + (uint64_t)(slot * (TB >> 4));
                wg_fence();
                wgmma_ss16n128(sfr, dq0, db, 0);
                wgmma_ss16n128(sfr, dq0 + 2, db + 2, 1);
                wg_commit();
            }
            {
                const uint8_t* vtile = Vs + slot * TB;
    #pragma unroll
                for (int blk = 0; blk < 4; ++blk) {
                    const int key = blk * 32 + lane;
                    const uint32_t addr = smem_u32(vtile + key * 64 + (((wq ^ ((key >> 1) & 3))) << 4));
                    uint32_t r0, r1, r2, r3;
                    ldsm_x4_t(addr, r0, r1, r2, r3);
                    uint32_t w[4] = {__byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531),
                                     __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531)};
                    uint8_t* vh = Vt + (blk >> 1) * 4096;
    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        int d = 16 * wq + 2 * g + (q & 1);
                        int kb = (blk & 1) * 32 + (q >> 1) * 16 + 4 * t;
                        *reinterpret_cast<uint32_t*>(vh + d * 64 + ((((kb >> 4) ^ ((d >> 1) & 3))) << 4) + (kb & 15)) = w[q];
                    }
                }
            }
            fence_async_smem();
            __syncwarp();
            named_bar(1, 128);
            wg_wait<0>();
            reg_fence32u(sfr);

            uint32_t pa[4][4];
            float alA, alB;
            bool grow;
            {
                const int tb = kstart + it * TK;
                const bool need_mask = (tb + TK - 1 >= kend) || (tb + TK - 1 > seq) || (win && tb <= seq + (L - 1) - win);
                if (need_mask) {
    #pragma unroll
                    for (int n = 0; n < 16; ++n) {
    #pragma unroll
                        for (int rr = 0; rr < 2; ++rr) {
                            const int pr = rr ? posB : posA;
                            const int kp = tb + n * 8 + 2 * t;
                            const bool ok0 = (kp < kend) && (kp <= pr) && (!win || kp > pr - win);
                            const bool ok1 = (kp + 1 < kend) && (kp + 1 <= pr) && (!win || kp + 1 > pr - win);
                            uint32_t v = sfr[2 * n + rr];
                            v = ok0 ? v : ((v & 0xFFFF0000u) | 0xFC00u);
                            v = ok1 ? v : ((v & 0x0000FFFFu) | 0xFC000000u);
                            sfr[2 * n + rr] = v;
                        }
                    }
                }
                uint32_t xa = hmax2u(sfr[0], sfr[2]), xb = hmax2u(sfr[1], sfr[3]);
                uint32_t ya = hmax2u(sfr[4], sfr[6]), yb = hmax2u(sfr[5], sfr[7]);
    #pragma unroll
                for (int n = 4; n < 16; n += 2) {
                    xa = hmax2u(xa, sfr[2 * n]); xb = hmax2u(xb, sfr[2 * n + 1]);
                    ya = hmax2u(ya, sfr[2 * n + 2]); yb = hmax2u(yb, sfr[2 * n + 3]);
                }
                xa = hmax2u(xa, ya); xb = hmax2u(xb, yb);
                float2 fa = h22f(xa), fb = h22f(xb);
                float mxA = fmaxf(fa.x, fa.y), mxB = fmaxf(fb.x, fb.y);
                mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 1));
                mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffff, mxA, 2));
                mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 1));
                mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffff, mxB, 2));
                const float mnA = fmaxf(mA, mxA * sc), mnB = fmaxf(mB, mxB * sc);
                grow = __any_sync(0xffffffff, mnA > mA || mnB > mB);
                alA = (mA == -INFINITY) ? 0.f : ex2(mA - mnA);
                alB = (mB == -INFINITY) ? 0.f : ex2(mB - mnB);
                mA = mnA; mB = mnB;
                const float bA = (mA == -INFINITY) ? 0.f : 8.f - mA;
                const float bB = (mB == -INFINITY) ? 0.f : 8.f - mB;
                const uint32_t sc2 = f2h2(sc, sc), bA2 = f2h2(bA, bA), bB2 = f2h2(bB, bB);
                uint32_t suA = 0u, suB = 0u, suA2 = 0u, suB2 = 0u;
    #pragma unroll
                for (int n = 0; n < 16; n += 2) {
                    sfr[2 * n] = h2ex2(hfma2u(sfr[2 * n], sc2, bA2));
                    sfr[2 * n + 1] = h2ex2(hfma2u(sfr[2 * n + 1], sc2, bB2));
                    sfr[2 * n + 2] = h2ex2(hfma2u(sfr[2 * n + 2], sc2, bA2));
                    sfr[2 * n + 3] = h2ex2(hfma2u(sfr[2 * n + 3], sc2, bB2));
                    suA = hadd2u(suA, sfr[2 * n]);
                    suB = hadd2u(suB, sfr[2 * n + 1]);
                    suA2 = hadd2u(suA2, sfr[2 * n + 2]);
                    suB2 = hadd2u(suB2, sfr[2 * n + 3]);
                }
                const float2 sa2 = h22f(suA), sb2 = h22f(suB), sa3 = h22f(suA2), sb3 = h22f(suB2);
                lA = lA * alA + ((sa2.x + sa2.y) + (sa3.x + sa3.y));
                lB = lB * alB + ((sb2.x + sb2.y) + (sb3.x + sb3.y));
    #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const uint32_t* q8 = sfr + 8 * m;
                    pa[m][0] = e8x2(q8[0]) | (e8x2(q8[2]) << 16);
                    pa[m][1] = e8x2(q8[1]) | (e8x2(q8[3]) << 16);
                    pa[m][2] = e8x2(q8[4]) | (e8x2(q8[6]) << 16);
                    pa[m][3] = e8x2(q8[5]) | (e8x2(q8[7]) << 16);
                }
            }
            if (grow) {
    #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    o[4 * n] *= alA; o[4 * n + 1] *= alA; o[4 * n + 2] *= alB; o[4 * n + 3] *= alB;
                }
            }
            wg_fence();
            wgmma_rs(o, pa[0][0], pa[0][1], pa[0][2], pa[0][3], dv);
            wgmma_rs(o, pa[1][0], pa[1][1], pa[1][2], pa[1][3], dv + 2);
            wgmma_rs(o, pa[2][0], pa[2][1], pa[2][2], pa[2][3], dv + 256);
            wgmma_rs(o, pa[3][0], pa[3][1], pa[3][2], pa[3][3], dv + 258);
            wg_commit();
            wg_wait<0>();
            reg_fence(o);
        }
        cp_wait<0>();

        lA += __shfl_xor_sync(0xffffffff, lA, 1);
        lA += __shfl_xor_sync(0xffffffff, lA, 2);
        lB += __shfl_xor_sync(0xffffffff, lB, 1);
        lB += __shfl_xor_sync(0xffffffff, lB, 2);

        const int NSP = p.nsplit;
        const int head = hh * gq + g;
        {
            int R = (b * L + tokA) * hq + head;
            float* dst = p.ws_o + ((size_t)R * NSP + s) * 64 + 2 * t;
    #pragma unroll
            for (int n = 0; n < 8; ++n) *reinterpret_cast<float2*>(dst + 8 * n) = make_float2(o[4 * n], o[4 * n + 1]);
            if (t == 0) p.ws_ml[(size_t)R * NSP + s] = make_float2(mA, lA);
        }
        {
            int R = (b * L + tokB) * hq + head;
            float* dst = p.ws_o + ((size_t)R * NSP + s) * 64 + 2 * t;
    #pragma unroll
            for (int n = 0; n < 8; ++n) *reinterpret_cast<float2*>(dst + 8 * n) = make_float2(o[4 * n + 2], o[4 * n + 3]);
            if (t == 0) p.ws_ml[(size_t)R * NSP + s] = make_float2(mB, lB);
        }
    }


    // ---- decode kernel (q_len 1), wgmma: one warpgroup per (split, kv-head pair, request) ----
    // Transposed scores S^T = K Q^T (wgmma m64n8k32, A = K tile [64 keys][128B] SW128, B = Q_h [8 q heads][64B] SW64):
    // rows = keys, cols = the 8 q heads of kv head h.  P^T goes to smem as [q head][key] (B of the PV wgmma),
    // V^T [dims][keys] (A of the PV wgmma) is transposed from the V tile; O^T [64 dims][8 q heads] per kv head.
    DEVI void wgmma_n8rs(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t db) {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1;\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(db));
    }
    DEVI void wgmma_n8(float* d, uint64_t da, uint64_t db, int scale_d) {
        asm volatile(
            "{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "l"(da), "l"(db), "r"(scale_d));
    }
    DEVI void reg_fence4(float* d) {
    #pragma unroll
        for (int i = 0; i < 4; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
    }

    template <int STAGES>
    constexpr size_t smem_d_bytes() { return 1024 + (size_t)STAGES * 16384 + 8192 + 1024 + 1024 + 256 + 256 + 256; }

    template <int STAGES, int MINB, bool SRT = false, int SP = 0>
    __global__ void __launch_bounds__(128, MINB) attn_d(Params p) {
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
        constexpr bool SPW_ = SP == 1, SPF_ = SP == 2 || SP == 4;   // 4: B=1 full, 256 splits, tp8
        if ((SPW_ || (!SPF_ && p.window))) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // sliding: dependents early
        const float kscl = *p.k_scale, vscl = *p.v_scale;
        constexpr int TK = 64;
        extern __shared__ uint8_t smem_raw[];
        const uint32_t raw_u32 = smem_u32(smem_raw);
        uint8_t* smem = smem_raw + (((raw_u32 + 1023) & ~1023u) - raw_u32);
        uint8_t* Ks = smem;                       // [STAGES][64 keys][128B] SW128
        uint8_t* Vs = Ks + STAGES * 8192;         // [STAGES][64 keys][128B] SW128
        uint8_t* Vt = Vs + STAGES * 8192;         // [2 heads][64 dims][64 keys] SW64
        uint8_t* Qs = Vt + 8192;                  // [2 heads][8 q heads][64B] SW64
        uint8_t* Pt = Qs + 1024;                  // [2 heads][8 q heads][64 keys] SW64
        float* red = (float*)(Pt + 1024);         // [4 warps][16 cols]
        float* cs_tab = red + 64;                 // [32]
        float* sn_tab = cs_tab + 32;              // [32]
        uint8_t* stg = (uint8_t*)(sn_tab + 32);   // new token: K row [128], V row [128]

        const int tid = threadIdx.x, warp = __shfl_sync(0xffffffff, tid >> 5, 0), lane = tid & 31;
        const int s = blockIdx.x, hp = blockIdx.y;
        const int b = (SRT && gridDim.z <= 32) ? pair_perm_s_(p.seq_lens, blockIdx.z, gridDim.z, lane, reinterpret_cast<unsigned*>(Qs) + 32 * warp) : blockIdx.z;
        const int hq = SP == 4 ? 16 : p.hq, hkv = SP == 4 ? 2 : p.hkv;
        const int NSPC_ = SP == 4 ? 256 : p.nsplit;
        const int qkv_stride = (2 * hq + 2 * hkv) * 64;
        const int row_bytes = hkv * 64;

        const int seq = p.seq_lens[b];
        const bool last = (s == NSPC_ - 1);
        // independent loads first
        __nv_bfloat162 qpre[4];
    #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r = warp + 4 * k;   // q head within the pair (0..15)
            qpre[k] = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)b * qkv_stride + (hp * 16 + r) * 64 + 2 * lane);
        }
        float angp = 0.f;
        if ((SPW_ || (!SPF_ && p.inv_freq)) && tid < 32) angp = (float)p.positions[b] * p.inv_freq[tid];
        __nv_bfloat162 kpre, vpre;
        int64_t locpre = 0;
        if (last && warp < 2) {
            const __nv_bfloat16* base = p.qkv + (size_t)b * qkv_stride;
            kpre = *reinterpret_cast<const __nv_bfloat162*>(base + hq * 64 + (hp * 2 + warp) * 64 + 2 * lane);
            vpre = *reinterpret_cast<const __nv_bfloat162*>(base + (hq + hkv) * 64 + (hp * 2 + warp) * 64 + 2 * lane);
            locpre = p.cache_loc[b];
        }
        const int lo = (SPW_ || (!SPF_ && p.window)) ? max(0, seq - p.window + 1) : 0;
        const int ncached = seq - lo;
        const int chunk = (((ncached + NSPC_ - 1) / NSPC_) + TK - 1) / TK * TK;
        const int kstart = min(lo + s * chunk, seq);
        const int kend = last ? seq + 1 : min(lo + (s + 1) * chunk, seq);
        const int nkeys = max(kend - kstart, 0);
        const int ntiles = (nkeys + TK - 1) / TK;
        const int stage_from = last ? seq : 0x7fffffff;

        // ---- loader: each cp.async of a warp covers 4 whole 128B rows (8 lanes per row): lane chunk c = lane & 7,
        // keys 4*warp + (lane >> 3) + 16*j (j < 4); lanes 0..15 hold the page-table entries of the warp's 16 keys ----
        const int* ptab = p.page_table + (size_t)b * p.pt_stride;
        const int kl = 4 * warp + (lane & 3) + 16 * (lane >> 2);   // key whose entry this lane loads (lane < 16)
        const int nfull_ = (min(kend, seq) - kstart) / TK;   // full tiles of cached keys (no masking)
        const int nsrt_t = (SRT && (SP != 0 || p.page_size == 1) && nfull_ > STAGES) ? min(nfull_ - STAGES, 2048 / TK) : 0;
        int* slist = reinterpret_cast<int*>(Vt);   // Vt is unused by the register-fed PV
        bool srt_ok = false;
        auto load_idx = [&](int tile) -> int {
            const int t64 = tile * TK;
            if (lane >= 16 || t64 + kl >= nkeys) return -1;
            if constexpr (SRT) { if (srt_ok && tile >= STAGES && tile < STAGES + nsrt_t) return slist[t64 - STAGES * TK + kl]; }
            const int pos = kstart + t64 + kl;
            if ((SP != 0 || p.page_size == 1)) return __ldg(ptab + pos);
            const int pg = ptab[pos / p.page_size];
            return pg < 0 ? -1 : pg * p.page_size + pos % p.page_size;
        };
        const uint32_t ks_u = smem_u32(Ks), vs_u = smem_u32(Vs);
        const int cch = lane & 7, kr = 4 * warp + (lane >> 3);
        const uint8_t* kbase = p.k_cache + hp * 128 + cch * 16;
        const ptrdiff_t vdiff = p.v_cache - p.k_cache;
        const uint32_t dfo = kr * 128 + ((cch ^ (kr & 7)) << 4);   // key kr + 16j: + 2048 j (same swizzle)
        const uint8_t* kbase_f = p.k_cache + hp * 128 + cch * 16;
        const uint8_t* vbase_f = p.v_cache + hp * 128 + cch * 16;
        const uint32_t rbu_ = (uint32_t)row_bytes;
        const int fast_end = min(kend, stage_from);
        const bool ps1 = (SP != 0 || p.page_size == 1);
        auto issue = [&](int tile, int r, bool staged) {
            if (tile < ntiles && ps1 && kstart + tile * TK + TK <= fast_end) {
                const uint32_t kd = ks_u + (tile % STAGES) * 8192 + dfo, vd = vs_u + (tile % STAGES) * 8192 + dfo;
    #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t row = (uint32_t)max(__shfl_sync(0xffffffff, r, (lane >> 3) + 4 * j), 0);
                    const size_t off = (size_t)row * rbu_;
                    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(kd + 2048 * j), "l"(kbase_f + off) : "memory");
                    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(vd + 2048 * j), "l"(vbase_f + off) : "memory");
                }
            } else if (tile < ntiles) {
    #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int key = kr + 16 * j;
                    const int row = __shfl_sync(0xffffffff, r, (lane >> 3) + 4 * j);
                    const uint32_t d = (tile % STAGES) * 8192 + key * 128 + ((cch ^ (key & 7)) << 4);
                    const int pos = kstart + tile * TK + key;
                    if (pos >= stage_from && pos < kend) {
                        if (staged) {
                            *reinterpret_cast<uint4*>(Ks + d) = *reinterpret_cast<const uint4*>(stg + cch * 16);
                            *reinterpret_cast<uint4*>(Vs + d) = *reinterpret_cast<const uint4*>(stg + 128 + cch * 16);
                        }
                    } else {
                        const uint8_t* src = kbase + (size_t)(uint32_t)max(row, 0) * row_bytes;
                        const int z = row >= 0 ? 16 : 0;
                        cp_async16(ks_u + d, src, z);
                        cp_async16(vs_u + d, src + vdiff, z);
                    }
                }
            }
        };

        int rv_[SRT ? 16 : 1];
        if constexpr (SRT) {
            const int nsr = nsrt_t * TK;
            const int* srcp = ptab + kstart + STAGES * TK;
    #pragma unroll
            for (int j = 0; j < 16; ++j) { const int i = j * 128 + tid; rv_[j] = i < nsr ? __ldg(srcp + i) : -1; }
        }
        int ia_[STAGES];
    #pragma unroll
        for (int st = 0; st < STAGES; ++st) ia_[st] = load_idx(st);
    #pragma unroll
        constexpr int PRO_ = (STAGES == 3 && !SRT) ? 1 : STAGES - 1;   // d1f: tile 1 is issued after the prologue
        for (int st = 0; st < PRO_; ++st) {
            issue(st, ia_[st], false);
            cp_commit();
        }
        int ia = ia_[STAGES - 1];
        if constexpr (SRT) {
            if (nsrt_t > 0) {   // counting partition by physical row bucket (row >> 16), per-warp histograms
                int* hist = reinterpret_cast<int*>(Pt);   // [4 warps][64]
                int* flag = reinterpret_cast<int*>(red);
    #pragma unroll
                for (int q = 0; q < 2; ++q) hist[tid + 128 * q] = 0;
                if (tid == 0) *flag = 0;
                __syncthreads();
                int bad = 0;
    #pragma unroll
                for (int j = 0; j < 16; ++j) if (rv_[j] >= 0) { if (rv_[j] >= (1 << 22)) bad = 1; else atomicAdd(&hist[warp * 64 + (rv_[j] >> 16)], 1); }
                if (bad) atomicOr(flag, 1);
                __syncthreads();
                if (warp == 0) {
                    int c[2][4], tot[2];
    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        tot[u] = 0;
    #pragma unroll
                        for (int w = 0; w < 4; ++w) { c[u][w] = hist[w * 64 + 2 * lane + u]; tot[u] += c[u][w]; }
                    }
                    int x = tot[0] + tot[1];
    #pragma unroll
                    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffff, x, o); if (lane >= o) x += y; }
                    int base = x - tot[0] - tot[1];
    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        int run = base;
    #pragma unroll
                        for (int w = 0; w < 4; ++w) { hist[w * 64 + 2 * lane + u] = run; run += c[u][w]; }
                        base += tot[u];
                    }
                }
                __syncthreads();
    #pragma unroll
                for (int j = 0; j < 16; ++j) if (rv_[j] >= 0 && rv_[j] < (1 << 22)) slist[atomicAdd(&hist[warp * 64 + (rv_[j] >> 16)], 1)] = rv_[j];
                __syncthreads();
                srt_ok = (*flag == 0);
            }
        }
        if ((SPW_ || (!SPF_ && p.inv_freq)) && tid < 32) {
            float sv, cv;
            sincosf(angp, &sv, &cv);
            cs_tab[tid] = cv; sn_tab[tid] = sv;
        }
        __syncthreads();
    #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r = warp + 4 * k;
            const int h = r >> 3, qh = r & 7;
            float x0 = __bfloat162float(qpre[k].x), x1 = __bfloat162float(qpre[k].y);
            float ss = x0 * x0 + x1 * x1;
    #pragma unroll
            for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
            const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            x0 *= rn; x1 *= rn;
            if ((SPW_ || (!SPF_ && p.inv_freq))) {
                const float cc = cs_tab[lane], sn = sn_tab[lane];
                const float y0 = x0 * cc - x1 * sn, y1 = x0 * sn + x1 * cc;
                x0 = y0; x1 = y1;
            }
            *reinterpret_cast<uint16_t*>(Qs + h * 512 + qh * 64 + ((((lane >> 3) ^ ((qh >> 1) & 3))) << 4) + (lane & 7) * 2) = pack_e4m3x2(x0, x1);
        }
        if (last) {
            if (warp < 2) {
                float x0 = __bfloat162float(kpre.x), x1 = __bfloat162float(kpre.y);
                float ss = x0 * x0 + x1 * x1;
    #pragma unroll
                for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
                const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
                x0 *= rn; x1 *= rn;
                if ((SPW_ || (!SPF_ && p.inv_freq))) {
                    const float cc = cs_tab[lane], sn = sn_tab[lane];
                    const float y0 = x0 * cc - x1 * sn, y1 = x0 * sn + x1 * cc;
                    x0 = y0; x1 = y1;
                }
                const float ksc = 1.f / kscl, vsc = 1.f / vscl;
                const uint16_t k8 = pack_e4m3x2(x0 * ksc, x1 * ksc);
                const uint16_t v8 = pack_e4m3x2(__bfloat162float(vpre.x) * vsc, __bfloat162float(vpre.y) * vsc);
                const int hh = hp * 2 + warp;
                *reinterpret_cast<uint16_t*>(p.k_cache + locpre * row_bytes + hh * 64 + 2 * lane) = k8;
                *reinterpret_cast<uint16_t*>(p.v_cache + locpre * row_bytes + hh * 64 + 2 * lane) = v8;
                *reinterpret_cast<uint16_t*>(stg + warp * 64 + 2 * lane) = k8;
                *reinterpret_cast<uint16_t*>(stg + 128 + warp * 64 + 2 * lane) = v8;
            }
            __syncthreads();
            // the new token's rows in tiles already issued
            if (tid < 16) {
                const int c = tid & 7, isv = tid >> 3;
                const int rel = seq - kstart, tile = rel >> 6;
                if (tile < PRO_ && tile < ntiles) {
                    const int key = rel & 63;
                    uint8_t* dst = (isv ? Vs : Ks) + (tile % STAGES) * 8192 + key * 128 + ((c ^ (key & 7)) << 4);
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(stg + isv * 128 + c * 16);
                }
            }
        }
        fence_async_smem();
        __syncthreads();
    #pragma unroll
        for (int st = PRO_; st < STAGES - 1; ++st) { issue(st, ia_[st], true); cp_commit(); }

        const int g = lane >> 2, t = lane & 3;
        const int win = SPF_ ? 0 : p.window;
        const float sc = p.score_scale * kscl;
        const uint64_t dq = make_desc(smem_u32(Qs), 512, 2);
        const uint64_t dvt = make_desc(smem_u32(Vt), 512, 2);
        const uint64_t dpt = make_desc(smem_u32(Pt), 512, 2);
        float o[2][4];
    #pragma unroll
        for (int h = 0; h < 2; ++h)
    #pragma unroll
            for (int i = 0; i < 4; ++i) o[h][i] = 0.f;
        float m[2][2], l[2][2];
    #pragma unroll
        for (int h = 0; h < 2; ++h) { m[h][0] = m[h][1] = -INFINITY; l[h][0] = l[h][1] = 0.f; }
        const int r0 = 16 * warp + g;   // this thread's rows (keys of S^T, dims of O^T): r0, r0 + 8

        for (int it = 0; it < ntiles; ++it) {
            if (!(SPW_ || (!SPF_ && p.window)) && it == max(0, ntiles - 2)) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // full: near the end
            cp_wait<STAGES - 2>();
            fence_async_smem();
            __syncthreads();
            const int slot = it % STAGES;
            float sacc[2][4];
            wg_fence();
    #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t kb = ks_u + slot * 8192 + h * 64;
                wgmma_n8(sacc[h], make_desc(kb, 1024, 1), dq + h * 32, 0);
                wgmma_n8(sacc[h], make_desc(kb + 32, 1024, 1), dq + h * 32 + 2, 1);
            }
            wg_commit();
            // next loads after the wgmma issue: wgmma.fence would wait for an in-flight page-table load
            issue(it + STAGES - 1, ia, true);
            cp_commit();
            ia = load_idx(it + STAGES);
            // V^T: warp handles 16B chunk (4*hv + warp) of each 128B row = dims 16*warp .. +15 of kv head hv
            // A fragments of V^T (RS form): fragment row g = dim 16*warp + 2g, row g + 8 = dim 16*warp + 2g + 1
            uint32_t wv[2][2][4];
            {
                const uint8_t* vtile = Vs + slot * 8192;
    #pragma unroll
                for (int hv = 0; hv < 2; ++hv) {
                    const int c = 4 * hv + warp;
    #pragma unroll
                    for (int blk = 0; blk < 2; ++blk) {
                        const int key = blk * 32 + lane;
                        uint32_t r0_, r1_, r2_, r3_;
                        ldsm_x4_t(smem_u32(vtile + key * 128 + ((c ^ (key & 7)) << 4)), r0_, r1_, r2_, r3_);
                        wv[hv][blk][0] = __byte_perm(r0_, r1_, 0x6420); wv[hv][blk][1] = __byte_perm(r0_, r1_, 0x7531);
                        wv[hv][blk][2] = __byte_perm(r2_, r3_, 0x6420); wv[hv][blk][3] = __byte_perm(r2_, r3_, 0x7531);
                    }
                }
            }
            wg_wait<0>();
            reg_fence4(sacc[0]);
            reg_fence4(sacc[1]);
            // mask (keys of this tile at rows r0, r0 + 8)
            const int tb = kstart + it * TK;
            const bool need_mask = (tb + TK > kend) || (win && tb <= seq - win);
            if (need_mask) {
    #pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    const int kp = tb + r0 + 8 * rr;
                    const bool ok = (kp < kend) && (!win || kp > seq - win);
                    if (!ok) {
    #pragma unroll
                        for (int h = 0; h < 2; ++h) { sacc[h][2 * rr] = -INFINITY; sacc[h][2 * rr + 1] = -INFINITY; }
                    }
                }
            }
            // column (q head) max over the tile's 64 keys: 2 rows, 8 lanes (g), 4 warps
            float mx[2][2];
    #pragma unroll
            for (int h = 0; h < 2; ++h)
    #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float v = fmaxf(sacc[h][j], sacc[h][2 + j]);
                    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 4));
                    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 8));
                    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 16));
                    mx[h][j] = v;
                }
            if (g == 0) {
    #pragma unroll
                for (int h = 0; h < 2; ++h)
    #pragma unroll
                    for (int j = 0; j < 2; ++j) red[warp * 16 + h * 8 + 2 * t + j] = mx[h][j];
            }
            named_bar(1, 128);
            float al[2][2];
            uint32_t pkv[2][2];
    #pragma unroll
            for (int h = 0; h < 2; ++h)
    #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int cidx = h * 8 + 2 * t + j;
                    const float tm = fmaxf(fmaxf(red[cidx], red[16 + cidx]), fmaxf(red[32 + cidx], red[48 + cidx]));
                    const float mn = fmaxf(m[h][j], tm * sc);
                    al[h][j] = (m[h][j] == -INFINITY) ? 0.f : ex2(m[h][j] - mn);
                    m[h][j] = mn;
                    const float bias = (mn == -INFINITY) ? 0.f : 8.f - mn;
                    const float p0 = ex2(fmaf(sacc[h][j], sc, bias));
                    const float p1 = ex2(fmaf(sacc[h][2 + j], sc, bias));
                    l[h][j] = l[h][j] * al[h][j] + p0 + p1;
                    pkv[h][j] = pack_e4m3x2(p0, p1);   // low byte: key r0, high byte: key r0 + 8
                }
            // V^T holds the keys of each 16-key group in the ldmatrix.trans order: key kk -> 4*((kk&7)>>1) + (kk&1) + 2*(kk>>3)
            // lanes g = 2u, 2u + 1 fill the word at positions 4u .. 4u + 3: even lane column 2t (j 0), odd lane 2t + 1 (j 1)
    #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t odd = g & 1;
                const uint32_t snd = odd ? pkv[h][0] : pkv[h][1];
                const uint32_t rcv = __shfl_xor_sync(0xffffffff, snd, 4);
                const uint32_t word = odd ? __byte_perm(rcv, pkv[h][1], 0x5140) : __byte_perm(pkv[h][0], rcv, 0x5140);
                const int col = 2 * t + (int)odd;
                const int sw = (col >> 1) & 3;
                *reinterpret_cast<uint32_t*>(Pt + h * 512 + col * 64 + (((r0 >> 4) ^ sw) << 4) + 4 * (g >> 1)) = word;
            }
    #pragma unroll
            for (int h = 0; h < 2; ++h) {
                o[h][0] *= al[h][0]; o[h][1] *= al[h][1]; o[h][2] *= al[h][0]; o[h][3] *= al[h][1];
            }
            fence_async_smem();
            named_bar(1, 128);
            wg_fence();
    #pragma unroll
            for (int h = 0; h < 2; ++h) {
                wgmma_n8rs(o[h], wv[h][0][0], wv[h][0][1], wv[h][0][2], wv[h][0][3], dpt + h * 32);
                wgmma_n8rs(o[h], wv[h][1][0], wv[h][1][1], wv[h][1][2], wv[h][1][3], dpt + h * 32 + 2);
            }
            wg_commit();
            wg_wait<0>();
            reg_fence4(o[0]);
            reg_fence4(o[1]);
        }
        cp_wait<0>();
        // l: sum over the 8 lanes of a column and the 4 warps
    #pragma unroll
        for (int h = 0; h < 2; ++h)
    #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float v = l[h][j];
                v += __shfl_xor_sync(0xffffffff, v, 4);
                v += __shfl_xor_sync(0xffffffff, v, 8);
                v += __shfl_xor_sync(0xffffffff, v, 16);
                l[h][j] = v;
            }
        __syncthreads();
        if (g == 0) {
    #pragma unroll
            for (int h = 0; h < 2; ++h)
    #pragma unroll
                for (int j = 0; j < 2; ++j) red[warp * 16 + h * 8 + 2 * t + j] = l[h][j];
        }
        __syncthreads();
        const int NSP = NSPC_;
    #pragma unroll
        for (int h = 0; h < 2; ++h)
    #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int col = 2 * t + j;
                const int R = b * hq + hp * 16 + h * 8 + col;
                __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(p.ws_o) + ((size_t)R * NSP + s) * 64;
                *reinterpret_cast<uint32_t*>(dst + 16 * warp + 2 * g) = pack_bf2(o[h][j], o[h][2 + j]);
                if (warp == 0 && g == 0) {
                    const int cidx = h * 8 + col;
                    p.ws_ml[((size_t)(R >> 3) * NSP + s) * 8 + (R & 7)] = make_float2(m[h][j], red[cidx] + red[16 + cidx] + red[32 + cidx] + red[48 + cidx]);
                }
            }
    }


    // d1sl (C == 16, one row per owner): each warpgroup pushes its own partial (slot 2*rank + wg), no CTA barrier first
    DEVI void cluster_epi_w(const Params& p, __nv_bfloat16* outp, const float* part, float* recv, int b, int hp, int gwarp, int lane,
                            int tid, int wg, __nv_bfloat162 g2, float vsc, uint32_t cmb, int redoff) {
        const int rank = (int)cluster_rank();
        const uint32_t rbase = smem_u32(recv);
        if (threadIdx.x == 0) cmb_expect(cmb, 32u * 144u);
        cl_wait();
        for (int i = tid; i < 16 * 9; i += 128) {
            const int r = i / 9, q = i - r * 9;
            const int slot = 2 * rank + wg;
            const uint32_t ra = mapa(rbase + (slot * 36 + q * 4) * 4, r);
            const uint32_t mb = mapa(cmb, r);
            const float* pr = part + r * 68;
            if (q == 0) {
                const float* rd = part + redoff + r;
                st_async4f(ra, mb, make_float4(pr[0], (rd[0] + rd[16]) + (rd[32] + rd[48]), 0.f, 0.f));
            } else {
                const float4 x0 = reinterpret_cast<const float4*>(pr + 4)[2 * q - 2];
                const float4 x1 = reinterpret_cast<const float4*>(pr + 4)[2 * q - 1];
                st_async4u(ra, mb, pack_bf2(x0.x, x0.y), pack_bf2(x0.z, x0.w), pack_bf2(x1.x, x1.y), pack_bf2(x1.z, x1.w));
            }
        }
        cmb_wait0(cmb);
        const float* rv = recv;
        float* tmp = recv + 32 * 36;
        float M = -INFINITY;
    #pragma unroll
        for (int c = 0; c < 32; ++c) M = fmaxf(M, rv[c * 36]);
        float l = 0.f, a0 = 0.f, a1 = 0.f;
    #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int c = 4 * gwarp + k;
            const float mc = rv[c * 36];
            const float w = (mc == -INFINITY) ? 0.f : ex2(mc - M);
            const float2 ov = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(rv + c * 36 + 4 + lane));
            l += w * rv[c * 36 + 1]; a0 += w * ov.x; a1 += w * ov.y;
        }
        *reinterpret_cast<float2*>(tmp + gwarp * 68 + 4 + 2 * lane) = make_float2(a0, a1);
        if (lane == 0) tmp[gwarp * 68] = l;
        __syncthreads();
        if (gwarp == 0) {
            float A0 = 0.f, A1 = 0.f, Ls = 0.f;
    #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const float2 v = *reinterpret_cast<const float2*>(tmp + w * 68 + 4 + 2 * lane);
                A0 += v.x; A1 += v.y; Ls += tmp[w * 68];
            }
            const int R = b * p.hq + hp * 16 + rank;
            const float inv = __fdividef(vsc, Ls);
            A0 *= inv; A1 *= inv;
            float ss = A0 * A0 + A1 * A1;
    #pragma unroll
            for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
            const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            const float g0 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.x)));
            const float g1 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.y)));
            __nv_bfloat162 res;
            res.x = __float2bfloat16(A0 * rn * g0);
            res.y = __float2bfloat16(A1 * rn * g1);
            *reinterpret_cast<__nv_bfloat162*>(outp + (size_t)R * 64 + 2 * lane) = res;
        }
    }

    DEVI void cluster_epi_h(const Params& p, __nv_bfloat16* outp, const float* part, float* recv, int b, int hp, int gwarp, int lane,
                            int tid, int wg, __nv_bfloat162 g2, float vsc, uint32_t cmb, int redoff, int hs) {
        const int rank = (int)cluster_rank();
        const uint32_t rbase = smem_u32(recv);
        if (threadIdx.x < 8 && rank < 8) cmb_expect(cmb + 8 * threadIdx.x, 4u * 144u);   // one barrier per owner warp (its 2 senders)
        cl_wait();
        for (int i = tid; i < 8 * 9; i += 128) {
            const int r = i / 9, q = i - r * 9;
            const int slot = 2 * rank + wg;
            const uint32_t ra = mapa(rbase + (slot * 36 + q * 4) * 4, r);
            const uint32_t mb = mapa(cmb + 8 * (slot >> 2), r);
            const float* pr = part + r * 68;
            if (q == 0) {
                const float* rd = part + redoff + r;
                st_async4f(ra, mb, make_float4(pr[0], (rd[0] + rd[16]) + (rd[32] + rd[48]), 0.f, 0.f));
            } else {
                const float4 x0 = reinterpret_cast<const float4*>(pr + 4)[2 * q - 2];
                const float4 x1 = reinterpret_cast<const float4*>(pr + 4)[2 * q - 1];
                st_async4u(ra, mb, pack_bf2(x0.x, x0.y), pack_bf2(x0.z, x0.w), pack_bf2(x1.x, x1.y), pack_bf2(x1.z, x1.w));
            }
        }
        if (rank >= 8) return;
        cmb_wait0(cmb + 8 * gwarp);   // landing order: each warp merges its own senders as soon as they land
        const float* rv = recv;
        float* tmp = recv + 32 * 36;
        float M = -INFINITY;
    #pragma unroll
        for (int k = 0; k < 4; ++k) M = fmaxf(M, rv[(4 * gwarp + k) * 36]);
        float l = 0.f, a0 = 0.f, a1 = 0.f;
    #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int c = 4 * gwarp + k;
            const float mc = rv[c * 36];
            const float w = (mc == -INFINITY) ? 0.f : ex2(mc - M);
            const float2 ov = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(rv + c * 36 + 4 + lane));
            l += w * rv[c * 36 + 1]; a0 += w * ov.x; a1 += w * ov.y;
        }
        *reinterpret_cast<float2*>(tmp + gwarp * 68 + 4 + 2 * lane) = make_float2(a0, a1);
        if (lane == 0) { tmp[gwarp * 68] = l; tmp[gwarp * 68 + 1] = M; }
        __syncthreads();
        if (gwarp == 0) {
            float A0 = 0.f, A1 = 0.f, Ls = 0.f, MM = -INFINITY;
    #pragma unroll
            for (int w = 0; w < 8; ++w) MM = fmaxf(MM, tmp[w * 68 + 1]);
    #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const float mw = tmp[w * 68 + 1];
                const float sw = (mw == -INFINITY) ? 0.f : ex2(mw - MM);
                const float2 v = *reinterpret_cast<const float2*>(tmp + w * 68 + 4 + 2 * lane);
                A0 += sw * v.x; A1 += sw * v.y; Ls += sw * tmp[w * 68];
            }
            const int R = b * p.hq + hp * 16 + hs * 8 + rank;
            const float inv = __fdividef(vsc, Ls);
            A0 *= inv; A1 *= inv;
            float ss = A0 * A0 + A1 * A1;
    #pragma unroll
            for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
            const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            const float g0 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.x)));
            const float g1 = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g2.y)));
            __nv_bfloat162 res;
            res.x = __float2bfloat16(A0 * rn * g0);
            res.y = __float2bfloat16(A1 * rn * g1);
            *reinterpret_cast<__nv_bfloat162*>(outp + (size_t)R * 64 + 2 * lane) = res;
        }
    }

    template <int STAGES, int MINB, bool HS = false>
    __global__ void __launch_bounds__(256, MINB) attn_dc2(Params p, int csize, __nv_bfloat16* outp) {
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
        __shared__ __align__(8) unsigned long long c_mbar_[8];
        const uint32_t cmb_ = smem_u32(&c_mbar_[0]);
        if (threadIdx.x < (HS ? 8 : 1)) cmb_init(cmb_ + 8 * threadIdx.x);
        cl_arrive_relaxed();
        const float kscl = *p.k_scale, vscl = *p.v_scale;
        constexpr int TK = 64;
        extern __shared__ uint8_t smem_raw[];
        const uint32_t raw_u32 = smem_u32(smem_raw);
        uint8_t* smem0 = smem_raw + (((raw_u32 + 1023) & ~1023u) - raw_u32);
        constexpr size_t WGB = ((smem_d_bytes<STAGES>() - 1024) + 1023) / 1024 * 1024;
        const int wg = __shfl_sync(0xffffffff, (int)threadIdx.x >> 7, 0);
        float* recv2 = reinterpret_cast<float*>(smem0 + 2 * WGB);
        uint8_t* smem = smem0 + wg * WGB;
        uint8_t* Ks = smem;                       // [STAGES][64 keys][128B] SW128
        uint8_t* Vs = Ks + STAGES * 8192;         // [STAGES][64 keys][128B] SW128
        uint8_t* Vt = Vs + STAGES * 8192;         // [2 heads][64 dims][64 keys] SW64
        uint8_t* Qs = Vt + 8192;                  // [2 heads][8 q heads][64B] SW64
        uint8_t* Pt = Qs + 1024;                  // [2 heads][8 q heads][64 keys] SW64
        float* red = (float*)(Pt + 1024);         // [4 warps][16 cols]
        float* cs_tab = red + 64;                 // [32]
        float* sn_tab = cs_tab + 32;              // [32]
        uint8_t* stg = (uint8_t*)(sn_tab + 32);   // new token: K row [128], V row [128]

        const int tid = threadIdx.x & 127, warp = __shfl_sync(0xffffffff, tid >> 5, 0), lane = tid & 31, gwarp = __shfl_sync(0xffffffff, (int)threadIdx.x >> 5, 0);
        const int s = 2 * blockIdx.x + wg, hp = HS ? (int)(blockIdx.y >> 1) : (int)blockIdx.y, b = blockIdx.z;
        const int hs = HS ? (int)(blockIdx.y & 1) : 0;
        constexpr int NH = HS ? 1 : 2;
        const int NSV = 2 * p.nsplit;
        const int hq = p.hq, hkv = p.hkv;
        const int qkv_stride = (2 * hq + 2 * hkv) * 64;
        const int row_bytes = hkv * 64;

        __nv_bfloat162 gate;
        if constexpr (HS) {
            gate = __floats2bfloat162_rn(0.f, 0.f);
            const int rk_ = (int)cluster_rank();
            if (gwarp == 0 && rk_ < 8)
                gate = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)b * (2 * p.hq + 2 * p.hkv) * 64 + (p.hq + 2 * p.hkv) * 64 + (hp * 16 + hs * 8 + rk_) * 64 + 2 * lane);
        } else {
            gate = load_gate<16, 1>(p, csize, b, hp, gwarp, lane);
        }
        const int seq = p.seq_lens[b];

        if (gridDim.z == 1) {   // speculative L2 prefetch of this request's page-table row
            const int nthr_ = gridDim.x * gridDim.y * blockDim.x;
            const int gt_ = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
            const uintptr_t r0_ = (uintptr_t)(p.page_table + (size_t)b * p.pt_stride);
            const uintptr_t ra_ = r0_ & ~(uintptr_t)127;
            const int nl_ = (int)((r0_ + (uintptr_t)p.pt_stride * 4 - ra_ + 127) >> 7);
            for (int i_ = gt_; i_ < nl_; i_ += nthr_) asm volatile("prefetch.global.L2 [%0];" :: "l"(ra_ + ((uintptr_t)i_ << 7)));
        }
        const bool last = (s == NSV - 1);
        // independent loads first
        __nv_bfloat162 qpre[4];
    #pragma unroll
        for (int k = 0; k < 2 * NH; ++k) {
            const int r = warp + 4 * k;   // q head within the pair (0..15)
            qpre[k] = *reinterpret_cast<const __nv_bfloat162*>(p.qkv + (size_t)b * qkv_stride + (hp * 16 + hs * 8 + r) * 64 + 2 * lane);
        }
        float angp = 0.f;
        if (p.inv_freq && tid < 32) angp = (float)p.positions[b] * p.inv_freq[tid];
        __nv_bfloat162 kpre, vpre;
        int64_t locpre = 0;
        if (last && warp < 2) {
            const __nv_bfloat16* base = p.qkv + (size_t)b * qkv_stride;
            kpre = *reinterpret_cast<const __nv_bfloat162*>(base + hq * 64 + (hp * 2 + warp) * 64 + 2 * lane);
            vpre = *reinterpret_cast<const __nv_bfloat162*>(base + (hq + hkv) * 64 + (hp * 2 + warp) * 64 + 2 * lane);
            locpre = p.cache_loc[b];
        }
        const int lo = HS ? max(0, seq - 2047) : (p.window ? max(0, seq - p.window + 1) : 0);
        const int ncached = seq - lo;
        const int chunk = HS ? TK : (((ncached + NSV - 1) / NSV) + TK - 1) / TK * TK;   // HS: window 2048, 32 splits
        const int kstart = min(lo + s * chunk, seq);
        const int kend = last ? seq + 1 : min(lo + (s + 1) * chunk, seq);
        const int nkeys = max(kend - kstart, 0);
        const int ntiles0_ = (nkeys + TK - 1) / TK;
        const int ntiles = HS ? min(ntiles0_, 1) : ntiles0_;
        const int stage_from = last ? seq : 0x7fffffff;

        // ---- loader: each cp.async of a warp covers 4 whole 128B rows (8 lanes per row): lane chunk c = lane & 7,
        // keys 4*warp + (lane >> 3) + 16*j (j < 4); lanes 0..15 hold the page-table entries of the warp's 16 keys ----
        const int* ptab = p.page_table + (size_t)b * p.pt_stride;
        const int kl = 4 * warp + (lane & 3) + 16 * (lane >> 2);   // key whose entry this lane loads (lane < 16)
        auto load_idx = [&](int tile) -> int {
            const int t64 = tile * TK;
            if (lane >= 16 || t64 + kl >= nkeys) return -1;
            const int pos = kstart + t64 + kl;
            if (p.page_size == 1) return __ldg(ptab + pos);
            const int pg = ptab[pos / p.page_size];
            return pg < 0 ? -1 : pg * p.page_size + pos % p.page_size;
        };
        const uint32_t ks_u = smem_u32(Ks), vs_u = smem_u32(Vs);
        const int cch = lane & 7, kr = 4 * warp + (lane >> 3);
        const uint8_t* kbase = p.k_cache + hp * 128 + cch * 16;
        const ptrdiff_t vdiff = p.v_cache - p.k_cache;
        auto issue = [&](int tile, int r, bool staged) {
            if (tile < ntiles) {
    #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int key = kr + 16 * j;
                    const int row = __shfl_sync(0xffffffff, r, (lane >> 3) + 4 * j);
                    const uint32_t d = (tile % STAGES) * 8192 + key * 128 + ((cch ^ (key & 7)) << 4);
                    const int pos = kstart + tile * TK + key;
                    if (pos >= stage_from && pos < kend) {
                        if (staged) {
                            *reinterpret_cast<uint4*>(Ks + d) = *reinterpret_cast<const uint4*>(stg + cch * 16);
                            *reinterpret_cast<uint4*>(Vs + d) = *reinterpret_cast<const uint4*>(stg + 128 + cch * 16);
                        }
                    } else {
                        const uint8_t* src = kbase + (size_t)(uint32_t)max(row, 0) * row_bytes;
                        const int z = row >= 0 ? 16 : 0;
                        cp_async16(ks_u + d, src, z);
                        cp_async16(vs_u + d, src + vdiff, z);
                    }
                }
            }
        };

        int ia_[STAGES];
    #pragma unroll
        for (int st = 0; st < STAGES; ++st) ia_[st] = load_idx(st);
    #pragma unroll
        for (int st = 0; st < STAGES - 1; ++st) {
            issue(st, ia_[st], false);
            cp_commit();
        }
        int ia = ia_[STAGES - 1];
        if (p.inv_freq && tid < 32) {
            float sv, cv;
            sincosf(angp, &sv, &cv);
            cs_tab[tid] = cv; sn_tab[tid] = sv;
        }
        named_bar(2 + wg, 128);
    #pragma unroll
        for (int k = 0; k < 2 * NH; ++k) {
            const int r = warp + 4 * k;
            const int h = r >> 3, qh = r & 7;
            float x0 = __bfloat162float(qpre[k].x), x1 = __bfloat162float(qpre[k].y);
            float ss = x0 * x0 + x1 * x1;
    #pragma unroll
            for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
            const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
            x0 *= rn; x1 *= rn;
            if (p.inv_freq) {
                const float cc = cs_tab[lane], sn = sn_tab[lane];
                const float y0 = x0 * cc - x1 * sn, y1 = x0 * sn + x1 * cc;
                x0 = y0; x1 = y1;
            }
            *reinterpret_cast<uint16_t*>(Qs + h * 512 + qh * 64 + ((((lane >> 3) ^ ((qh >> 1) & 3))) << 4) + (lane & 7) * 2) = pack_e4m3x2(x0, x1);
        }
        if (last) {
            if (warp < 2) {
                float x0 = __bfloat162float(kpre.x), x1 = __bfloat162float(kpre.y);
                float ss = x0 * x0 + x1 * x1;
    #pragma unroll
                for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
                const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
                x0 *= rn; x1 *= rn;
                if (p.inv_freq) {
                    const float cc = cs_tab[lane], sn = sn_tab[lane];
                    const float y0 = x0 * cc - x1 * sn, y1 = x0 * sn + x1 * cc;
                    x0 = y0; x1 = y1;
                }
                const float ksc = __frcp_rn(kscl), vsc = __frcp_rn(vscl);
                const uint16_t k8 = pack_e4m3x2(x0 * ksc, x1 * ksc);
                const uint16_t v8 = pack_e4m3x2(__bfloat162float(vpre.x) * vsc, __bfloat162float(vpre.y) * vsc);
                const int hh = hp * 2 + warp;
                *reinterpret_cast<uint16_t*>(p.k_cache + locpre * row_bytes + hh * 64 + 2 * lane) = k8;
                *reinterpret_cast<uint16_t*>(p.v_cache + locpre * row_bytes + hh * 64 + 2 * lane) = v8;
                *reinterpret_cast<uint16_t*>(stg + warp * 64 + 2 * lane) = k8;
                *reinterpret_cast<uint16_t*>(stg + 128 + warp * 64 + 2 * lane) = v8;
            }
            named_bar(2 + wg, 128);
            // the new token's rows in tiles already issued
            if (tid < 16) {
                const int c = tid & 7, isv = tid >> 3;
                const int rel = seq - kstart, tile = rel >> 6;
                if (tile < STAGES - 1 && tile < ntiles) {
                    const int key = rel & 63;
                    uint8_t* dst = (isv ? Vs : Ks) + (tile % STAGES) * 8192 + key * 128 + ((c ^ (key & 7)) << 4);
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(stg + isv * 128 + c * 16);
                }
            }
        }
        fence_async_smem();
        named_bar(2 + wg, 128);

        const int g = lane >> 2, t = lane & 3;
        const int win = HS ? 2048 : p.window;
        const float sc = p.score_scale * kscl;
        const uint64_t dq = make_desc(smem_u32(Qs), 512, 2);
        const uint64_t dvt = make_desc(smem_u32(Vt), 512, 2);
        const uint64_t dpt = make_desc(smem_u32(Pt), 512, 2);
        float o[2][4];
    #pragma unroll
        for (int h = 0; h < NH; ++h)
    #pragma unroll
            for (int i = 0; i < 4; ++i) o[h][i] = 0.f;
        float m[2][2], l[2][2];
    #pragma unroll
        for (int h = 0; h < NH; ++h) { m[h][0] = m[h][1] = -INFINITY; l[h][0] = l[h][1] = 0.f; }
        const int r0 = 16 * warp + g;   // this thread's rows (keys of S^T, dims of O^T): r0, r0 + 8

        for (int it = 0; it < ntiles && (!HS || it < 1); ++it) {
            cp_wait<STAGES - 2>();
            fence_async_smem();
            named_bar(2 + wg, 128);
            const int slot = it % STAGES;
            float sacc[2][4];
            wg_fence();
    #pragma unroll
            for (int h = 0; h < NH; ++h) {
                const uint32_t kb = ks_u + slot * 8192 + (HS ? hs : h) * 64;
                wgmma_n8(sacc[h], make_desc(kb, 1024, 1), dq + h * 32, 0);
                wgmma_n8(sacc[h], make_desc(kb + 32, 1024, 1), dq + h * 32 + 2, 1);
            }
            wg_commit();
            // next loads after the wgmma issue: wgmma.fence would wait for an in-flight page-table load
            if constexpr (!HS) {
            issue(it + STAGES - 1, ia, true);
            cp_commit();
            ia = load_idx(it + STAGES);
            }
            // V^T: warp handles 16B chunk (4*hv + warp) of each 128B row = dims 16*warp .. +15 of kv head hv
            // A fragments of V^T (RS form): fragment row g = dim 16*warp + 2g, row g + 8 = dim 16*warp + 2g + 1
            uint32_t wv[2][2][4];
            {
                const uint8_t* vtile = Vs + slot * 8192;
    #pragma unroll
                for (int hv = 0; hv < NH; ++hv) {
                    const int c = 4 * (HS ? hs : hv) + warp;
    #pragma unroll
                    for (int blk = 0; blk < 2; ++blk) {
                        const int key = blk * 32 + lane;
                        uint32_t r0_, r1_, r2_, r3_;
                        ldsm_x4_t(smem_u32(vtile + key * 128 + ((c ^ (key & 7)) << 4)), r0_, r1_, r2_, r3_);
                        wv[hv][blk][0] = __byte_perm(r0_, r1_, 0x6420); wv[hv][blk][1] = __byte_perm(r0_, r1_, 0x7531);
                        wv[hv][blk][2] = __byte_perm(r2_, r3_, 0x6420); wv[hv][blk][3] = __byte_perm(r2_, r3_, 0x7531);
                    }
                }
            }
            wg_wait<0>();
            reg_fence4(sacc[0]);
            reg_fence4(sacc[1]);
            // mask (keys of this tile at rows r0, r0 + 8)
            const int tb = kstart + it * TK;
            const bool need_mask = (tb + TK > kend) || (win && tb <= seq - win);
            if (need_mask) {
    #pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    const int kp = tb + r0 + 8 * rr;
                    const bool ok = (kp < kend) && (!win || kp > seq - win);
                    if (!ok) {
    #pragma unroll
                        for (int h = 0; h < NH; ++h) { sacc[h][2 * rr] = -INFINITY; sacc[h][2 * rr + 1] = -INFINITY; }
                    }
                }
            }
            // column (q head) max over the tile's 64 keys: 2 rows, 8 lanes (g), 4 warps
            float mx[2][2];
    #pragma unroll
            for (int h = 0; h < NH; ++h)
    #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float v = fmaxf(sacc[h][j], sacc[h][2 + j]);
                    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 4));
                    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 8));
                    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 16));
                    mx[h][j] = v;
                }
            if (g == 0) {
    #pragma unroll
                for (int h = 0; h < NH; ++h)
    #pragma unroll
                    for (int j = 0; j < 2; ++j) red[warp * 16 + h * 8 + 2 * t + j] = mx[h][j];
            }
            named_bar(4 + wg, 128);
            float al[2][2];
            uint32_t pkv[2][2];
    #pragma unroll
            for (int h = 0; h < NH; ++h)
    #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int cidx = h * 8 + 2 * t + j;
                    const float tm = fmaxf(fmaxf(red[cidx], red[16 + cidx]), fmaxf(red[32 + cidx], red[48 + cidx]));
                    const float mn = fmaxf(m[h][j], tm * sc);
                    al[h][j] = (m[h][j] == -INFINITY) ? 0.f : ex2(m[h][j] - mn);
                    m[h][j] = mn;
                    const float bias = (mn == -INFINITY) ? 0.f : 8.f - mn;
                    const float p0 = ex2(fmaf(sacc[h][j], sc, bias));
                    const float p1 = ex2(fmaf(sacc[h][2 + j], sc, bias));
                    l[h][j] = l[h][j] * al[h][j] + p0 + p1;
                    pkv[h][j] = pack_e4m3x2(p0, p1);   // low byte: key r0, high byte: key r0 + 8
                }
            // V^T holds the keys of each 16-key group in the ldmatrix.trans order: key kk -> 4*((kk&7)>>1) + (kk&1) + 2*(kk>>3)
            // lanes g = 2u, 2u + 1 fill the word at positions 4u .. 4u + 3: even lane column 2t (j 0), odd lane 2t + 1 (j 1)
    #pragma unroll
            for (int h = 0; h < NH; ++h) {
                const uint32_t odd = g & 1;
                const uint32_t snd = odd ? pkv[h][0] : pkv[h][1];
                const uint32_t rcv = __shfl_xor_sync(0xffffffff, snd, 4);
                const uint32_t word = odd ? __byte_perm(rcv, pkv[h][1], 0x5140) : __byte_perm(pkv[h][0], rcv, 0x5140);
                const int col = 2 * t + (int)odd;
                const int sw = (col >> 1) & 3;
                *reinterpret_cast<uint32_t*>(Pt + h * 512 + col * 64 + (((r0 >> 4) ^ sw) << 4) + 4 * (g >> 1)) = word;
            }
    #pragma unroll
            for (int h = 0; h < NH; ++h) {
                o[h][0] *= al[h][0]; o[h][1] *= al[h][1]; o[h][2] *= al[h][0]; o[h][3] *= al[h][1];
            }
            fence_async_smem();
            named_bar(4 + wg, 128);
            wg_fence();
    #pragma unroll
            for (int h = 0; h < NH; ++h) {
                wgmma_n8rs(o[h], wv[h][0][0], wv[h][0][1], wv[h][0][2], wv[h][0][3], dpt + h * 32);
                wgmma_n8rs(o[h], wv[h][1][0], wv[h][1][1], wv[h][1][2], wv[h][1][3], dpt + h * 32 + 2);
            }
            wg_commit();
            wg_wait<0>();
            reg_fence4(o[0]);
            reg_fence4(o[1]);
        }
        cp_wait<0>();
        // l: sum over the 8 lanes of a column and the 4 warps
    #pragma unroll
        for (int h = 0; h < NH; ++h)
    #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float v = l[h][j];
                v += __shfl_xor_sync(0xffffffff, v, 4);
                v += __shfl_xor_sync(0xffffffff, v, 8);
                v += __shfl_xor_sync(0xffffffff, v, 16);
                l[h][j] = v;
            }
        if (g == 0) {
    #pragma unroll
            for (int h = 0; h < NH; ++h)
    #pragma unroll
                for (int j = 0; j < 2; ++j) red[warp * 16 + h * 8 + 2 * t + j] = l[h][j];
        }
        // partial of this CTA -> part[16][68] = {m, l, -, -, o[64]} (row = h * 8 + q head), aliased on the K stages
        float* part = reinterpret_cast<float*>(Ks);
    #pragma unroll
        for (int h = 0; h < NH; ++h)
    #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int col = 2 * t + j;
                float* pr = part + (h * 8 + col) * 68;
                pr[4 + 16 * warp + 2 * g] = o[h][j];
                pr[4 + 16 * warp + 2 * g + 1] = o[h][2 + j];
                if (warp == 0 && g == 0) pr[0] = m[h][j];
            }
        if (csize == 16 && p.nsplit == 16) {
            named_bar(2 + wg, 128);
            if constexpr (HS) cluster_epi_h(p, outp, part, recv2, b, hp, gwarp, lane, tid, wg, gate, vscl, cmb_, (int)((red - reinterpret_cast<float*>(Ks))), hs);
            else cluster_epi_w(p, outp, part, recv2, b, hp, gwarp, lane, tid, wg, gate, vscl, cmb_, (int)((red - reinterpret_cast<float*>(Ks))));
            return;
        }
        __syncthreads();
        cluster_epi_n<16, 1, 8>(p, csize, outp, reinterpret_cast<const float*>(smem0), recv2, b, hp, blockIdx.x, gwarp, lane, gate, vscl, cmb_, reinterpret_cast<const float*>(smem0 + WGB), (int)((red - reinterpret_cast<float*>(Ks))));
    }

    // WPR warps per output row (token, head): merge split partials, rmsnorm, gate
    __global__ void __launch_bounds__(256) combine_kernel(const float* __restrict__ ws_o, const float2* __restrict__ ws_ml,
                                                          const __nv_bfloat16* __restrict__ qkv, const float* v_scale,
                                                          __nv_bfloat16* __restrict__ out, int nrows, int NSP, int hq, int hkv,
                                                          int WPR) {
        __shared__ float red[8][66];
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int rpb = 8 / WPR;
        const int R = blockIdx.x * rpb + warp / WPR;
        const int sub = warp % WPR;
        const bool valid = R < nrows;
        const int Rv = valid ? R : 0;
        const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(
            qkv + (size_t)(Rv / hq) * (2 * hq + 2 * hkv) * 64 + (hq + 2 * hkv) * 64 + (Rv % hq) * 64 + 2 * lane);
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
        const float2* ml = ws_ml + (size_t)(valid ? R : 0) * NSP;
        float M = -INFINITY;
        for (int i = lane; i < NSP; i += 32) M = fmaxf(M, ml[i].x);
    #pragma unroll
        for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, o));
        float l = 0.f, a0 = 0.f, a1 = 0.f;
        const float* op = ws_o + (size_t)(valid ? R : 0) * NSP * 64 + 2 * lane;
    #pragma unroll 4
        for (int i = sub; i < NSP; i += WPR) {
            float2 v = ml[i];
            float w = (v.x == -INFINITY) ? 0.f : ex2(v.x - M);
            float2 x = *reinterpret_cast<const float2*>(op + (size_t)i * 64);
            l += w * v.y;
            a0 += w * x.x; a1 += w * x.y;
        }
        if (WPR > 1) {
            red[warp][2 * lane] = a0; red[warp][2 * lane + 1] = a1;
            if (lane == 0) red[warp][64] = l;
            __syncthreads();
            if (sub != 0) return;
            for (int k = 1; k < WPR; ++k) {
                a0 += red[warp + k][2 * lane]; a1 += red[warp + k][2 * lane + 1]; l += red[warp + k][64];
            }
        }
        if (!valid) return;
        float inv = *v_scale / l;
        a0 *= inv; a1 *= inv;
        float ss = a0 * a0 + a1 * a1;
    #pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
        float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        int token = R / hq, head = R % hq;
        (void)token; (void)head;
        float g0 = 1.f / (1.f + __expf(-__bfloat162float(g2.x)));
        float g1 = 1.f / (1.f + __expf(-__bfloat162float(g2.y)));
        __nv_bfloat162 r;
        r.x = __float2bfloat16(a0 * rn * g0);
        r.y = __float2bfloat16(a1 * rn * g1);
        *reinterpret_cast<__nv_bfloat162*>(out + (size_t)R * 64 + 2 * lane) = r;
    }

    // 16 threads per (row, partial group): each thread owns 4 dims, PG partial groups per row; every load of a
    // chunk of CH partials is issued before any is used (online max per group), then groups merge in smem.

    DEVI uint2 ldv_u2nc(const void* p) { uint2 r; asm volatile("ld.volatile.global.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p)); return r; }
    DEVI float ldv_f1nc(const void* p) { float r; asm volatile("ld.volatile.global.f32 %0, [%1];" : "=f"(r) : "l"(p)); return r; }
    DEVI float2 ldv_f2(const void* p) { float2 r; asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];" : "=f"(r.x), "=f"(r.y) : "l"(p)); return r; }
    DEVI uint2 ldv_u2(const void* p) { uint2 r; asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p)); return r; }
    DEVI float4 ldv_f4(const void* p) { float4 r; asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p)); return r; }
    template <int PG, int CH, bool BF = false, bool SEM = false, int NT = 256>
    __global__ void __launch_bounds__(NT) combine2_kernel(const float* __restrict__ ws_o, const float2* __restrict__ ws_ml,
                                                           const __nv_bfloat16* __restrict__ qkv, const float* v_scale,
                                                           __nv_bfloat16* __restrict__ out, int nrows, int NSP, int hq, int hkv) {
        constexpr int RPB = NT / (16 * PG);
        static_assert(RPB >= 1, "rows per block");
        __shared__ float4 red[RPB][PG][16];
        __shared__ float2 sml[RPB][PG];
        const int tid = threadIdx.x;
        const int c = tid & 15, pg = (tid >> 4) % PG, rl = tid / (16 * PG);
        const int R = blockIdx.x * RPB + rl;
        const bool valid = R < nrows;
        const int Rv = valid ? R : 0;
        const uint2 graw = ldv_u2nc(
            qkv + (size_t)(Rv / hq) * (2 * hq + 2 * hkv) * 64 + (hq + 2 * hkv) * 64 + (Rv % hq) * 64 + 4 * c);
        const float vsc = ldv_f1nc(v_scale);
        float sg0_, sg1_, sg2_, sg3_;
        {
            const __nv_bfloat162 g01 = *reinterpret_cast<const __nv_bfloat162*>(&graw.x);
            const __nv_bfloat162 g23 = *reinterpret_cast<const __nv_bfloat162*>(&graw.y);
            sg0_ = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g01.x)));
            sg1_ = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g01.y)));
            sg2_ = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g23.x)));
            sg3_ = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g23.y)));
        }
        __shared__ float4 sgs_[RPB][16];
        if (pg == 0) sgs_[rl][c] = make_float4(sg0_, sg1_, sg2_, sg3_);
        unsigned gid = 0, sold_ = 0;
        if constexpr (SEM) {   // verify full only: rows (b*8+tok)*hq + hp*16 + .., group (b, hp)
            const int R0 = blockIdx.x * RPB;
            gid = (unsigned)((R0 / (8 * hq)) * (hkv / 2) + (R0 % hq) / 16);
            if (tid == 0) { while (ld_acq_gpu(&g_cnt[0][gid]) < (unsigned)NSP) __nanosleep(128); }
            __syncthreads();
            if (tid == 0) sold_ = atomicAdd(&g_cnt[1][gid], 1u);   // all blocks of the group passed the poll before the last increment
        } else {
            asm volatile("griddepcontrol.wait;\n" ::: "memory");
        }
        const float2* ml = BF ? ws_ml + (size_t)(Rv >> 3) * NSP * 8 + (Rv & 7) : ws_ml + (size_t)Rv * NSP;
        constexpr int MLS = BF ? 8 : 1;
        const float* op = ws_o + (size_t)Rv * NSP * 64 + 4 * c;
        float m = -INFINITY, l = 0.f;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int base = pg; base < NSP; base += PG * CH) {
            float2 v[CH];
            float4 x[CH];
            uint2 xb[CH];
    #pragma unroll
            for (int j = 0; j < CH; ++j) {
                const int i = base + j * PG;
                if (i < NSP) {
                    v[j] = ldv_f2(ml + (size_t)i * MLS);
                    if constexpr (BF && PG > 1) xb[j] = ldv_u2(reinterpret_cast<const __nv_bfloat16*>(ws_o) + ((size_t)Rv * NSP + i) * 64 + 4 * c);
                    else if constexpr (BF) {
                        const uint2 u = ldv_u2(reinterpret_cast<const __nv_bfloat16*>(ws_o) + ((size_t)Rv * NSP + i) * 64 + 4 * c);
                        const float2 lo2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                        const float2 hi2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                        x[j] = make_float4(lo2.x, lo2.y, hi2.x, hi2.y);
                    }
                    else x[j] = ldv_f4(op + (size_t)i * 64);
                } else {
                    v[j] = make_float2(-INFINITY, 0.f);
                    if constexpr (BF && PG > 1) xb[j] = make_uint2(0u, 0u);
                    else x[j] = make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
            if constexpr (BF && PG > 1) {
    #pragma unroll
                for (int j = 0; j < CH; ++j) {
                    const float2 lo2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb[j].x));
                    const float2 hi2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb[j].y));
                    x[j] = make_float4(lo2.x, lo2.y, hi2.x, hi2.y);
                }
            }
            float mc = m;
    #pragma unroll
            for (int j = 0; j < CH; ++j) mc = fmaxf(mc, fmaf(0.f, x[j].x, v[j].x));   // the max waits for the O loads: all loads issue first
            const float sc = (m == -INFINITY) ? 0.f : ex2(m - mc);
            l *= sc; acc.x *= sc; acc.y *= sc; acc.z *= sc; acc.w *= sc;
    #pragma unroll
            for (int j = 0; j < CH; ++j) {
                if (v[j].x != -INFINITY) {
                    const float w = ex2(v[j].x - mc);
                    l += w * v[j].y;
                    acc.x += w * x[j].x; acc.y += w * x[j].y; acc.z += w * x[j].z; acc.w += w * x[j].w;
                }
            }
            m = mc;
        }
        float L;
        float4 a;
        if constexpr (PG == 1) {
            L = l; a = acc;
        } else {
        if (c == 0) sml[rl][pg] = make_float2(m, l);
        red[rl][pg][c] = acc;
        __syncthreads();
        float M = -INFINITY;
    #pragma unroll
        for (int g = 0; g < PG; ++g) M = fmaxf(M, sml[rl][g].x);
        L = 0.f;
        a = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
        for (int g = 0; g < PG; ++g) {
            const float2 q = sml[rl][g];
            if (q.x != -INFINITY) {
                const float f = ex2(q.x - M);
                const float4 r = red[rl][g][c];
                L += f * q.y;
                a.x += f * r.x; a.y += f * r.y; a.z += f * r.z; a.w += f * r.w;
            }
        }
        }
        const float inv = __fdividef(vsc, L);
        a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
        float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    #pragma unroll
        for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
        const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const float4 sgv_ = sgs_[rl][c];
        const float s0 = sgv_.x, s1 = sgv_.y, s2 = sgv_.z, s3 = sgv_.w;
        __nv_bfloat162 r01, r23;
        r01.x = __float2bfloat16(a.x * rn * s0); r01.y = __float2bfloat16(a.y * rn * s1);
        r23.x = __float2bfloat16(a.z * rn * s2); r23.y = __float2bfloat16(a.w * rn * s3);
        if (valid && pg == 0) {
            uint2 w;
            w.x = *reinterpret_cast<uint32_t*>(&r01); w.y = *reinterpret_cast<uint32_t*>(&r23);
            *reinterpret_cast<uint2*>(out + (size_t)R * 64 + 4 * c) = w;
        }
        if constexpr (SEM) {
            if (tid == 0 && sold_ == (unsigned)(8 * 16 / RPB) - 1) { g_cnt[0][gid] = 0u; g_cnt[1][gid] = 0u; }
        }
    }

    template <int PG, int CH, bool BF = false>
    __global__ void __launch_bounds__(PG * 16) combine3_kernel(const float* __restrict__ ws_o, const float2* __restrict__ ws_ml,
                                                           const __nv_bfloat16* __restrict__ qkv, const float* v_scale,
                                                           __nv_bfloat16* __restrict__ out, int nrows, int NSP, int hq, int hkv) {
        if (nrows <= 16) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
        constexpr int RPB = 1;
        __shared__ float4 red[RPB][PG][16];
        __shared__ float2 sml[RPB][PG];
        const int tid = threadIdx.x;
        const int c = tid & 15, pg = (tid >> 4) % PG, rl = tid / (16 * PG);
        const int R = blockIdx.x * RPB + rl;
        const bool valid = R < nrows;
        const int Rv = valid ? R : 0;
        const uint2 graw = ldv_u2nc(
            qkv + (size_t)(Rv / hq) * (2 * hq + 2 * hkv) * 64 + (hq + 2 * hkv) * 64 + (Rv % hq) * 64 + 4 * c);
        const float vsc = ldv_f1nc(v_scale);
        float sg0_, sg1_, sg2_, sg3_;
        {
            const __nv_bfloat162 g01 = *reinterpret_cast<const __nv_bfloat162*>(&graw.x);
            const __nv_bfloat162 g23 = *reinterpret_cast<const __nv_bfloat162*>(&graw.y);
            sg0_ = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g01.x)));
            sg1_ = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g01.y)));
            sg2_ = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g23.x)));
            sg3_ = __fdividef(1.f, 1.f + __expf(-__bfloat162float(g23.y)));
        }
        __shared__ float4 sgs_[RPB][16];
        if (pg == 0) sgs_[rl][c] = make_float4(sg0_, sg1_, sg2_, sg3_);
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
        const float2* ml = BF ? ws_ml + (size_t)(Rv >> 3) * NSP * 8 + (Rv & 7) : ws_ml + (size_t)Rv * NSP;
        constexpr int MLS = BF ? 8 : 1;
        const float* op = ws_o + (size_t)Rv * NSP * 64 + 4 * c;
        float m = -INFINITY, l = 0.f;
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int base = pg; base < NSP; base += PG * CH) {
            float2 v[CH];
            float4 x[CH];
            uint2 xb[CH];
    #pragma unroll
            for (int j = 0; j < CH; ++j) {
                const int i = base + j * PG;
                if (i < NSP) {
                    v[j] = ldv_f2(ml + (size_t)i * MLS);
                    if constexpr (BF && PG > 1) xb[j] = ldv_u2(reinterpret_cast<const __nv_bfloat16*>(ws_o) + ((size_t)Rv * NSP + i) * 64 + 4 * c);
                    else if constexpr (BF) {
                        const uint2 u = ldv_u2(reinterpret_cast<const __nv_bfloat16*>(ws_o) + ((size_t)Rv * NSP + i) * 64 + 4 * c);
                        const float2 lo2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
                        const float2 hi2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
                        x[j] = make_float4(lo2.x, lo2.y, hi2.x, hi2.y);
                    }
                    else x[j] = ldv_f4(op + (size_t)i * 64);
                } else {
                    v[j] = make_float2(-INFINITY, 0.f);
                    if constexpr (BF && PG > 1) xb[j] = make_uint2(0u, 0u);
                    else x[j] = make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
            if constexpr (BF && PG > 1) {
    #pragma unroll
                for (int j = 0; j < CH; ++j) {
                    const float2 lo2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb[j].x));
                    const float2 hi2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb[j].y));
                    x[j] = make_float4(lo2.x, lo2.y, hi2.x, hi2.y);
                }
            }
            float mc = m;
    #pragma unroll
            for (int j = 0; j < CH; ++j) mc = fmaxf(mc, fmaf(0.f, x[j].x, v[j].x));   // the max waits for the O loads: all loads issue first
            const float sc = (m == -INFINITY) ? 0.f : ex2(m - mc);
            l *= sc; acc.x *= sc; acc.y *= sc; acc.z *= sc; acc.w *= sc;
    #pragma unroll
            for (int j = 0; j < CH; ++j) {
                if (v[j].x != -INFINITY) {
                    const float w = ex2(v[j].x - mc);
                    l += w * v[j].y;
                    acc.x += w * x[j].x; acc.y += w * x[j].y; acc.z += w * x[j].z; acc.w += w * x[j].w;
                }
            }
            m = mc;
        }
        static_assert(PG == 32 && RPB == 1, "combine3 layout");
        __shared__ float4 red2[16][16];
        __shared__ float2 sml2[16];
        {
            const float mo = __shfl_xor_sync(0xffffffff, m, 16);
            const float mp = fmaxf(m, mo);
            const float f = (m == -INFINITY) ? 0.f : ex2(m - mp);
            l *= f; acc.x *= f; acc.y *= f; acc.z *= f; acc.w *= f;
            l += __shfl_xor_sync(0xffffffff, l, 16);
            acc.x += __shfl_xor_sync(0xffffffff, acc.x, 16); acc.y += __shfl_xor_sync(0xffffffff, acc.y, 16);
            acc.z += __shfl_xor_sync(0xffffffff, acc.z, 16); acc.w += __shfl_xor_sync(0xffffffff, acc.w, 16);
            if ((tid & 31) < 16) { red2[tid >> 5][c] = acc; if (c == 0) sml2[tid >> 5] = make_float2(mp, l); }
        }
        __syncthreads();
        if (tid >= 32) return;
        const int half = tid >> 4;
        float M = -INFINITY;
    #pragma unroll
        for (int k = 0; k < 16; ++k) M = fmaxf(M, sml2[k].x);
        float L = 0.f;
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float2 q = sml2[half * 8 + k];
            if (q.x != -INFINITY) {
                const float f = ex2(q.x - M);
                const float4 r = red2[half * 8 + k][c];
                L += f * q.y;
                a.x += f * r.x; a.y += f * r.y; a.z += f * r.z; a.w += f * r.w;
            }
        }
        L += __shfl_xor_sync(0xffffffff, L, 16);
        a.x += __shfl_xor_sync(0xffffffff, a.x, 16); a.y += __shfl_xor_sync(0xffffffff, a.y, 16);
        a.z += __shfl_xor_sync(0xffffffff, a.z, 16); a.w += __shfl_xor_sync(0xffffffff, a.w, 16);
        const float inv = BF ? __fdividef(vsc, L) : vsc / L;
        a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
        float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    #pragma unroll
        for (int o = 8; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
        const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const float4 sgv_ = sgs_[rl][c];
        const float s0 = sgv_.x, s1 = sgv_.y, s2 = sgv_.z, s3 = sgv_.w;
        __nv_bfloat162 r01, r23;
        r01.x = __float2bfloat16(a.x * rn * s0); r01.y = __float2bfloat16(a.y * rn * s1);
        r23.x = __float2bfloat16(a.z * rn * s2); r23.y = __float2bfloat16(a.w * rn * s3);
        if (valid && pg == 0) {
            uint2 w;
            w.x = *reinterpret_cast<uint32_t*>(&r01); w.y = *reinterpret_cast<uint32_t*>(&r23);
            *reinterpret_cast<uint2*>(out + (size_t)R * 64 + 4 * c) = w;
        }
    }

    template <typename K, typename... A>
    static void apdl(K kern, dim3 grid, int block, size_t smem, cudaStream_t stream, A... args) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid; cfg.blockDim = dim3(block); cfg.dynamicSmemBytes = smem; cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr; cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, kern, args...);
    }

    template <typename K, typename... A>
    void launch_cluster(K kern, dim3 grid, int csize, size_t smem, cudaStream_t stream, A... args) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        if (csize == 1) {   // plain launch: no cluster scheduling constraints
            apdl(kern, grid, 256, smem, stream, args...);
            return;
        }
        cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = dim3(256);
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cudaLaunchAttribute attr[2];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = csize; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
        attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; attr[1].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 2;
        cudaLaunchKernelEx(&cfg, kern, args...);
    }
    constexpr size_t SMEM_T = SMEM_RECV + 31 * 68 * 4;
    constexpr size_t SMEM_WG = 1024 + (size_t)4 * 8192 * 2 + 8192 + 8192 + 8 * 32 * 2 * 4;
    constexpr int H_STAGES = 4, H_MINB = 5;
    constexpr int HS_STAGES = 2;
    constexpr size_t SMEM_HC2S = 1024 + 2 * (((size_t)HS_STAGES * 9216 + 13312 + 8 * 128 + 1024 + 1023) / 1024 * 1024) + 64 * 68 * 4;
    constexpr size_t SMEM_HC2 = 1024 + 2 * (((size_t)H_STAGES * 9216 + 13312 + 8 * 128 + 1024 + 1023) / 1024 * 1024) + 64 * 68 * 4;
    constexpr int V_STAGES = 4;
    constexpr int H2_STAGES = 2, H2_MINB = 4;
    constexpr size_t SMEM_H2 = 1024 + (size_t)H2_STAGES * 16384 + 8192 + 4096 + 8 * 64 * 2;
    constexpr int D_STAGES = 2, D_MINB = 5;
    constexpr size_t SMEM_DC2 = 1024 + 2 * (((smem_d_bytes<D_STAGES>() - 1024) + 1023) / 1024 * 1024) + 31 * 68 * 4;
    constexpr size_t SMEM_H = 1024 + (size_t)H_STAGES * 8192 + 4096 + 512 + 4096 + 8 * 64 * 2 + 4 * 64 * 4;

    int64_t max_clusters(int64_t L, int64_t C) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(C * 64, 1, 1);
        cfg.blockDim = dim3(256);
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = C; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        int n = -1;
        if (L == 1) {
            auto kern = attn_kernel<1, 4, 32, 3>;
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_T);
            cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
            cfg.dynamicSmemBytes = SMEM_T;
            cudaOccupancyMaxActiveClusters(&n, kern, &cfg);
        } else {
            auto kern = attn_wg<8, 4>;
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_WG);
            cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
            cfg.dynamicSmemBytes = SMEM_WG;
            cudaOccupancyMaxActiveClusters(&n, kern, &cfg);
        }
        return n;
    }

    void run(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens,
             torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
             torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor ws_o, torch::Tensor ws_ml, torch::Tensor out,
             int64_t B, int64_t L, int64_t hq, int64_t hkv, int64_t page_size, int64_t window, int64_t nsplit,
             int64_t csize, double score_scale, bool rope, bool vh, bool dk, bool vv) {
        Params p;
        p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
        p.positions = positions.data_ptr<int64_t>();
        p.cache_loc = cache_loc.data_ptr<int64_t>();
        p.seq_lens = seq_lens.data_ptr<int>();
        p.page_table = page_table.data_ptr<int>();
        p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
        p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
        p.k_scale = k_scale.data_ptr<float>();
        p.v_scale = v_scale.data_ptr<float>();
        p.inv_freq = rope ? inv_freq.data_ptr<float>() : nullptr;
        p.ws_o = ws_o.data_ptr<float>();
        p.ws_ml = reinterpret_cast<float2*>(ws_ml.data_ptr<float>());
        p.pt_stride = page_table.size(1);
        p.page_size = page_size;
        p.window = window;
        p.hq = hq; p.hkv = hkv;
        p.nsplit = nsplit;
        p.score_scale = (float)score_scale;
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        const dim3 grid(nsplit, hkv / 2, B);
        const bool sem_on = vv && L == 8 && window == 0 && csize == 1 && nsplit < 128 && page_size == 1 && hq == 16 && hkv == 2 && B >= 16 && B * (hkv / 2) <= 4096;
        bool bfp = vv;   // the partials are bf16 (attn_v, attn_h)
        if (L == 1 && dk && csize > 1) {   // one cluster spans the splits: 2 warpgroups per CTA, DSMEM merge, direct output
            const bool hs_ = (csize == 16 && nsplit == 16 && window == 2048);
            auto kern = hs_ ? attn_dc2<D_STAGES, 2, true> : attn_dc2<D_STAGES, 2>;
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_DC2);
            cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
            cudaLaunchConfig_t cfg = {};
            cfg.gridDim = hs_ ? dim3(grid.x, 2 * grid.y, grid.z) : grid;
            cfg.blockDim = dim3(256);
            cfg.dynamicSmemBytes = SMEM_DC2;
            cfg.stream = stream;
            cudaLaunchAttribute attr[2];
            attr[0].id = cudaLaunchAttributeClusterDimension;
            attr[0].val.clusterDim.x = csize; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
            attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; attr[1].val.programmaticStreamSerializationAllowed = 1;
            cfg.attrs = attr;
            cfg.numAttrs = 2;
            cudaLaunchKernelEx(&cfg, kern, p, (int)csize, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
        }
        else if (L == 1 && dk) {
            TORCH_CHECK(csize == 1, "attn_d: no clusters");
            bfp = true;
            if (B * (hkv / 2) == 1 && window == 0) {
                auto kq = (page_size == 1 && !rope && nsplit == 256 && hq == 16 && hkv == 2) ? attn_d<3, 2, false, 4> : (page_size == 1 && !rope) ? attn_d<3, 2, false, 2> : attn_d<3, 2>;
                constexpr size_t SQ = smem_d_bytes<3>();
                cudaFuncSetAttribute(kq, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SQ);
                apdl(kq, grid, 128, SQ, stream, p);
            } else {
            auto kern = (page_size == 1 && rope && window != 0) ? attn_d<D_STAGES, D_MINB, false, 1> : ((page_size == 1 && !rope && window == 0) ? attn_d<D_STAGES, D_MINB, false, 2> : attn_d<D_STAGES, D_MINB>);
            constexpr size_t SMEM_D = smem_d_bytes<D_STAGES>();
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_D);
            if (window == 0 && B * (hkv / 2) >= 2 && page_size == 1) {
                auto ks = !rope ? attn_d<D_STAGES, D_MINB, true, 2> : attn_d<D_STAGES, D_MINB, true>;
                cudaFuncSetAttribute(ks, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_D);
                apdl(ks, grid, 128, SMEM_D, stream, p);
            } else
            apdl(kern, grid, 128, SMEM_D, stream, p);
            }
        }
        else if (L == 1) launch_cluster(attn_kernel<1, 4, 32, 3>, grid, (int)csize, SMEM_T, stream, p, (int)csize,
                                   reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
        else if (L == 8) {
            TORCH_CHECK(csize == 1 || vh, "verify: no clusters");
            if (vv) {   // full verify, page 1, no rope: warp-specialized pair kernel
                TORCH_CHECK(csize == 1 && page_size == 1 && (window == 0) == !rope && hq == 8 * hkv, "attn_v config");
                if (window && (int64_t)grid.x * grid.y * grid.z <= NUM_SMS_C) {   // one CTA per SM: pipelined consumer
                    auto kp = attn_v<VP_STAGES, 1, true, false, true>;
                    constexpr size_t SMEM_VP = smem_v_bytes<VP_STAGES>() + 1024 + 9216;
                    cudaFuncSetAttribute(kp, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_VP);
                    apdl(kp, grid, 320, SMEM_VP, stream, p);
                } else {
                auto kern = window ? (B >= 4 ? attn_v<V_STAGES, V_STAGES, true> : attn_v<V_STAGES, 1, true>)
                                   : sem_on ? attn_v<V_STAGES, V_STAGES, false, true> : (B >= 4 ? attn_v<V_STAGES, V_STAGES, false> : attn_v<V_STAGES, 1, false>);   // unrolled loop for long splits
                const size_t SMEM_V = smem_v_bytes<V_STAGES>() + (window ? 64 + 1024 + (VNT - 1) * 9216 : (B >= 4 ? 1024 + 9216 + 12816 : 64 + 1024 + (VNT - 1) * 9216));   // XP: V^T ring; TWO: sorted list
                cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_V);
                apdl(kern, grid, 320, SMEM_V, stream, p);
                }
            } else
            if (vh && csize > 1) {   // sliding verify, few groups: one 16-CTA cluster per (request, kv head)
                constexpr int NTS_ = 2;
                const bool ts_ = (page_size == 1 && B == 1 && rope && window == 2048 && csize == 16 && nsplit == 16 && hq == 16 && hkv == 2);
                auto kern = ts_ ? attn_hc2<8, HS_STAGES, 2, true, true, NTS_> : (page_size == 1 ? attn_hc2<8, H_STAGES, 2, true, true> : attn_hc2<8, H_STAGES, 2, false, true>);
                const size_t smh_ = ts_ ? SMEM_HC2S : SMEM_HC2;
                cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smh_);
                cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
                cudaLaunchConfig_t cfg = {};
                cfg.gridDim = dim3(nsplit, ts_ ? NTS_ * hkv : hkv, B);
                cfg.blockDim = dim3(256);
                cfg.dynamicSmemBytes = smh_;
                cfg.stream = stream;
                cudaLaunchAttribute attr[2];
                attr[0].id = cudaLaunchAttributeClusterDimension;
                attr[0].val.clusterDim.x = csize; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
                attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; attr[1].val.programmaticStreamSerializationAllowed = 1;
                cfg.attrs = attr;
                cfg.numAttrs = 2;
                cudaLaunchKernelEx(&cfg, kern, p, (int)csize, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()));
            } else if (vh && window == 0 && B >= 2 && B <= 24) {   // mid batch full verify: 128-key tiles
                auto kern = attn_h2<8, H2_STAGES, H2_MINB>;
                cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_H2);
                apdl(kern, dim3(nsplit, hkv, B), 128, SMEM_H2, stream, p);
            } else if (vh) {
                bfp = true;
                auto kern = window ? (page_size == 1 ? attn_h<8, H_STAGES, H_MINB, true, true> : attn_h<8, H_STAGES, H_MINB, false, true>)
                                   : (page_size == 1 ? attn_h<8, H_STAGES, H_MINB, true, false> : attn_h<8, H_STAGES, H_MINB, false, false>);
                cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_H);
                apdl(kern, dim3(nsplit, hkv, B), 128, SMEM_H, stream, p);
            } else {
                auto kern = attn_wg<8, 4>;
                cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_WG);
                apdl(kern, grid, 256, SMEM_WG, stream, p);
            }
        }
        else TORCH_CHECK(false, "unsupported q_len");
        if (nsplit == csize && csize > 1) return;
        const int nsp = nsplit / csize;
        int nrows = B * L * hq;
        int pg = 1;
        while (pg < 16 && pg * 8 < nsp) pg *= 2;
        const bool big = nsp >= 128;
        if (big) pg = 32;
        const int cnt_ = (L == 8 && window != 0) ? 256 : (pg <= 4 ? 64 : ( (pg == 8 ? 128 : 256)));   // threads per combine2 block (non-semaphore path)
        const int rpb = big ? 1 : ((sem_on && pg == 2) ? 16 : (sem_on ? 16 / pg : cnt_ / (16 * pg)));
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3((nrows + rpb - 1) / rpb);
        cfg.blockDim = dim3(big ? 16 * pg : (sem_on ? 256 : cnt_));
        cfg.dynamicSmemBytes = 0;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        const float* wo = p.ws_o;
        const float2* wml = p.ws_ml;
        __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
        const int nr = nrows, ns2 = nsp, h1 = hq, h2 = hkv;
        const int spr_ = (L == 8 && window != 0) ? ((int64_t)nsplit * (hkv / 2) * B <= NUM_SMS_C ? 120000 : 100000) : (sem_on ? 0 : (L == 1 ? 0 : 0));
        if (sem_on) {
            switch (pg) {
                case 1: { auto k_ = combine2_kernel<1, 8, true, true>; if (spr_) { cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, spr_); cfg.dynamicSmemBytes = spr_; } cudaLaunchKernelEx(&cfg, k_, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2); } break;
                case 2: { auto k_ = combine2_kernel<1, 16, true, true>; if (spr_) { cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, spr_); cfg.dynamicSmemBytes = spr_; } cudaLaunchKernelEx(&cfg, k_, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2); } break;
                case 4: { auto k_ = combine2_kernel<4, 8, true, true>; if (spr_) { cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, spr_); cfg.dynamicSmemBytes = spr_; } cudaLaunchKernelEx(&cfg, k_, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2); } break;
                case 8: { auto k_ = combine2_kernel<8, 8, true, true>; if (spr_) { cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, spr_); cfg.dynamicSmemBytes = spr_; } cudaLaunchKernelEx(&cfg, k_, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2); } break;
                default: { auto k_ = combine2_kernel<16, 8, true, true>; if (spr_) { cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, spr_); cfg.dynamicSmemBytes = spr_; } cudaLaunchKernelEx(&cfg, k_, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2); }
            }
            return;
        }
        if (big) {
            const int ch = (nsp + pg - 1) / pg;
            cudaFuncSetAttribute(combine3_kernel<32, 8, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 120000);
            cudaFuncSetAttribute(combine3_kernel<32, 8, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 120000);
            cfg.dynamicSmemBytes = (ch <= 8) ? 120000 : 0;
            if (ch <= 8) cudaLaunchKernelEx(&cfg, bfp ? combine3_kernel<32, 8, true> : combine3_kernel<32, 8, false>, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2);
            else cudaLaunchKernelEx(&cfg, bfp ? combine3_kernel<32, 12, true> : combine3_kernel<32, 12, false>, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2);
        } else
        switch (pg) {
            case 1: { auto k_ = bfp ? (cnt_ == 256 ? combine2_kernel<1, 8, true, false, 256> : combine2_kernel<1, 8, true, false, 64>) : (cnt_ == 256 ? combine2_kernel<1, 8, false, false, 256> : combine2_kernel<1, 8, false, false, 64>); if (spr_) { cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, spr_); cfg.dynamicSmemBytes = spr_; } cudaLaunchKernelEx(&cfg, k_, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2); } break;
            case 2: { auto k_ = bfp ? (cnt_ == 256 ? combine2_kernel<2, 8, true, false, 256> : combine2_kernel<2, 8, true, false, 64>) : (cnt_ == 256 ? combine2_kernel<2, 8, false, false, 256> : combine2_kernel<2, 8, false, false, 64>); if (spr_) { cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, spr_); cfg.dynamicSmemBytes = spr_; } cudaLaunchKernelEx(&cfg, k_, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2); } break;
            case 4: { auto k_ = bfp ? (cnt_ == 256 ? combine2_kernel<4, 8, true, false, 256> : combine2_kernel<4, 8, true, false, 64>) : (cnt_ == 256 ? combine2_kernel<4, 8, false, false, 256> : combine2_kernel<4, 8, false, false, 64>); if (spr_) { cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, spr_); cfg.dynamicSmemBytes = spr_; } cudaLaunchKernelEx(&cfg, k_, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2); } break;
            case 8: { auto k_ = bfp ? (cnt_ == 256 ? combine2_kernel<8, 8, true, false, 256> : combine2_kernel<8, 8, true, false, 128>) : (cnt_ == 256 ? combine2_kernel<8, 8, false, false, 256> : combine2_kernel<8, 8, false, false, 128>); if (spr_) { cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, spr_); cfg.dynamicSmemBytes = spr_; } cudaLaunchKernelEx(&cfg, k_, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2); } break;
            default:
                if (nsp > 128) { auto k_ = bfp ? combine2_kernel<16, 12, true> : combine2_kernel<16, 12, false>; if (spr_) { cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, spr_); cfg.dynamicSmemBytes = spr_; } cudaLaunchKernelEx(&cfg, k_, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2); }
                else { auto k_ = bfp ? combine2_kernel<16, 8, true> : combine2_kernel<16, 8, false>; if (spr_) { cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, spr_); cfg.dynamicSmemBytes = spr_; } cudaLaunchKernelEx(&cfg, k_, wo, wml, p.qkv, p.v_scale, o, nr, ns2, h1, h2); }
        }
    }
    """

    CPP_SRC = r"""
    void run(torch::Tensor qkv, torch::Tensor positions, torch::Tensor cache_loc, torch::Tensor seq_lens,
             torch::Tensor page_table, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale,
             torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor ws_o, torch::Tensor ws_ml, torch::Tensor out,
             int64_t B, int64_t L, int64_t hq, int64_t hkv, int64_t page_size, int64_t window, int64_t nsplit,
             int64_t csize, double score_scale, bool rope, bool vh, bool dk, bool vv);
    int64_t max_clusters(int64_t L, int64_t C);
    """

    _mod = load_inline(
        name="muse_attn_vs24_64270da542",
        cpp_sources=CPP_SRC,
        cuda_sources=CUDA_SRC,
        functions=["run", "max_clusters"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
        verbose=False,
    )

    LOG2E = 1.4426950408889634
    _D_MINB = 5


    def _use_d(q_len, window):
        return q_len == 1


    def _nsplit_d(batch, hkv, cap, window):
        """splits per (request, kv-head pair) for attn_d: one wave of _D_MINB CTAs/SM; short (sliding) ranges a bit
        fewer so each split keeps 2+ tiles at large batch; a single long request at most 2 CTAs/SM (combine size)."""
        keys = min(window, cap) if window else cap   # window: window - 1 cached keys + the new token
        tiles = max(1, -(-keys // 64))
        wave = max(1, _D_MINB * NUM_SMS // (batch * (hkv // 2)))
        if window:
            return max(1, min(tiles, wave * 4 // 5))
        if batch * (hkv // 2) == 1:
            return min(tiles, 256)
        return max(1, min(tiles, wave, 2 * NUM_SMS))
    NUM_SMS = 132
    # The problem's RoPE frequencies (theta 5e5, head dim 64), built once at import from constants -- nothing from
    # any call's data; other configs compute theirs per call.
    _ROPE_THETA, _ROPE_D = 500000.0, 64
    _INV_FREQ_CONST = ((1.0 / (_ROPE_THETA ** (torch.arange(0, _ROPE_D, 2, device="cuda").float() / _ROPE_D))).contiguous()
                       if torch.cuda.is_available() else None)


    def _inv_freq(theta, d, device):
        if _INV_FREQ_CONST is not None and theta == _ROPE_THETA and d == _ROPE_D and device == _INV_FREQ_CONST.device:
            return _INV_FREQ_CONST
        return (1.0 / (theta ** (torch.arange(0, d, 2, device=device).float() / d))).contiguous()


    # how many clusters of each size (1..16) fit on the GPU at once, per kernel (a property of the hardware)
    _MAXC = {L: [0] + [int(_mod.max_clusters(L, c)) for c in range(1, 17)] for L in (1, 8)}


    def _use_v(batch, q_len, window, rope, page, hq, hkv):
        if q_len != 8 or page != 1 or hq != 8 * hkv or hkv % 2:
            return False
        if window:   # sliding: window + RoPE in the same kernel; a single request keeps the cluster path
            return bool(rope) and batch * hkv >= 32   # (measured) B 16 / 32 tp8; smaller batches keep attn_h
        return not rope and batch >= 1


    def _nsplit(batch, q_len, hkv, cap, window, rope=False, page=1, hq=16):
        """(nsplit, cluster size).  A cluster merges its splits through DSMEM: spanning every split it writes
        the final output (no combine kernel); clusters of 8 cut the combine's partials 8x."""
        keys = min(window + q_len, cap) if window else cap
        tk = 128 if q_len == 1 else 64
        ctas = batch * (hkv // 2)
        ns = max(1, 2 * NUM_SMS // ctas)
        ns = min(ns, max(1, -(-keys // tk)))
        maxc = _MAXC[q_len]
        if q_len != 1:   # verify kernel: one CTA per (split, kv head, request), up to 5 CTAs/SM
            tiles = max(1, -(-keys // tk))
            if window and _use_v(batch, q_len, window, rope, page, hq, hkv):
                # last split: one tile (newest cached keys + new tokens); the rest in balanced whole tiles
                k = max(1, 2 * NUM_SMS // (batch * (hkv // 2)) - 1)
                trest = max(1, -(-(keys - 64) // 64))
                per = -(-trest // k)
                if batch * hkv == 32:   # (measured) 1 CTA per SM: 7 x 5 tiles + the last split
                    per = 5
                ns = -(-trest // per) + 1
            elif window:   # short ranges: fewer, longer splits (prologue and merge dominate)
                ns = min((tiles + 1) // 2, 3 * NUM_SMS // (batch * hkv))
                if 16 < batch * hkv <= 32:   # (measured) 7 longer splits beat 12 here: fewer partials, less SM sharing
                    ns = min(ns, 7)
            elif _use_v(batch, q_len, window, rope, page, hq, hkv):   # attn_v: 2 CTAs/SM per kv-head pair
                ns = min(tiles, 2 * NUM_SMS // (batch * (hkv // 2)), 256)
            elif 2 <= batch <= 24:   # attn_h2: 128-key tiles, 4 CTAs/SM
                ns = min(-(-keys // 128), 4 * NUM_SMS // (batch * hkv))
            else:
                ns = min(tiles, 5 * NUM_SMS // (batch * hkv), 256)
            return max(1, ns), 1
        if window and q_len == 1 and ctas <= 16:
            # one cluster spans the splits: fewest tiles on the slowest split, then the fewest CTAs to merge
            ncached = keys - q_len - 1   # the kernel covers seq - window + 1 .. seq - 1 from the cache
            best = None
            for c in range(min(ns, 16), 1, -1):
                if ctas <= maxc[c]:
                    chunk = -(-ncached // c)
                    last = max(ncached - (c - 1) * chunk, 0) + q_len
                    t = max(-(-chunk // tk), -(-last // tk))
                    if best is None or t <= best[0]:
                        best = (t, c)
            if best:
                return best[1], best[1]
        if ns > 16 and not window:
            n8 = min(ns // 8, maxc[8] // ctas)
            if n8 >= 2:
                return n8 * 8, 8
        return ns, 1


    def kernel_fn(data: Inputs) -> torch.Tensor:
        cfg = data["config"]
        batch, length = cfg["batch"], cfg["q_len"]
        hq, hkv, d, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
        qkv = data["qkv"]
        device = qkv.device
        window = cfg["window"]
        rope = bool(cfg["rope_theta"])
        inv_freq = _inv_freq(cfg["rope_theta"], d, device) if rope else data["k_scale"]
        cap = data["page_table"].shape[1] * page
        ns, cs = _nsplit(batch, length, hkv, cap, window, rope, page, hq)
        if length == 8 and window and batch * hkv <= 2 and hq // hkv == 8:   # one 16-CTA cluster per kv head
            ns, cs = 16, 16
        dk = _use_d(length, window)
        if dk:   # wgmma decode kernel: one warpgroup per (split, kv-head pair, request), _D_MINB CTAs/SM
            ns, cs = _nsplit_d(batch, hkv, cap, window), 1
            if window and batch * (hkv // 2) == 1:   # a single (request, kv pair): one 16-CTA cluster, 32 warpgroup splits
                ns, cs = 16, 16
        nsp = max(1, ns // cs)
        rows = batch * length * hq
        ws_o = torch.empty((rows, nsp, 64), dtype=torch.float32, device=device)
        ws_ml = torch.empty((rows, nsp, 2), dtype=torch.float32, device=device)
        out = torch.empty((batch, length, hq * d), dtype=torch.bfloat16, device=device)
        _mod.run(qkv, data["positions"], data["cache_loc"], data["seq_lens"], data["page_table"],
                 data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"], inv_freq, ws_o, ws_ml, out,
                 batch, length, hq, hkv, page, window, ns, cs, cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E, rope, length != 1, dk, _use_v(batch, length, window, rope, page, hq, hkv))
        return out

    return dict(locals())


def _component_moe():
    """W4A16 (NVFP4 weights, BF16 activations) routed-expert MoE for H200.

    Four hand-written CUDA kernels, chained with programmatic dependent launch (PDL):
      0. prep: copies hidden_states into a K-interleaved order (see below) and zeroes the
         per-pair sum-of-squares buffer.
      1. gemm<1>: per (local expert, tile of intermediate columns, token chunk) streams the gate+up
         NVFP4 rows once (warp-specialized: one producer thread issues cp.async.bulk copies into
         an S-deep shared-memory ring, 8 consumer warps dequantize in registers and run
         mma.sync m16n8k16 with the expert's tokens as N), and writes silu(gate)*up as bf16.
      2. gemm<2>: same streaming GEMM over W2; writes y (fp32) and accumulates each pair's sum of
         squares of y*(1+w) for the post-expert RMSNorm.
      3. combine: out[t] = sum over local slots of g * rmsnorm(y*(1+w)), bf16.
    Routing (tokens per local expert) is rebuilt inside every CTA from topk_ids, deterministically.

    Dequantization: prepare() repacks codes/scales losslessly into per-lane mma fragment order.
    Codes are bit-permuted so each bf16x2 A register is (w << a) & mask (| one more masked shift),
    giving bf16(e2m1 * 2^-126); one bf16x2 multiply by the block scale (built from the e4m3 byte as
    bf16(sf * 2^104)) makes it exact e2m1*sf*2^-22. The K index is permuted inside each 32-wide
    group so the two halves of every A register belong to the two different 16-wide scale blocks:
    one scale register then serves a whole row of a k-pair, and the activations are stored with the
    matching interleave (prep kernel for x, GEMM1 epilogue for the intermediate)."""

    import os
    from typing import TypedDict

    import torch

    from nvfp4 import dequantize


    class Weights(TypedDict):
        w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
        w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
        w13_gs: torch.Tensor       # float32 [256]
        w2: torch.Tensor           # uint8 [256, H, I/2]
        w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
        w2_gs: torch.Tensor        # float32 [256]
        post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


    class Config(TypedDict):
        bs: int
        d_hidden: int
        d_expert: int
        n_experts: int
        local_start: int
        local_count: int
        top_k: int
        sharding: str


    class Inputs(TypedDict):
        hidden_states: torch.Tensor  # bfloat16 [M, H]
        topk_ids: torch.Tensor       # int32 [M, 8]
        topk_weights: torch.Tensor   # float32 [M, 8]
        config: Config


    H = 4096
    I = 4096
    NLOC = 32
    # packed layouts (WM, WK, STEPS): WM m-tiles of 16 rows x WK K-splits = 8 consumer warps,
    # STEPS 64-wide k sub-steps per pipeline stage.

    CUDA_SRC = r"""
    #include <torch/extension.h>
    #include <ATen/cuda/CUDAContext.h>
    #include <cuda_bf16.h>
    #include <stdint.h>
    #include <type_traits>

    #define DEVI __device__ __forceinline__

    DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
    DEVI void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                   : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
    }
    DEVI void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                   : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
    DEVI uint32_t bmul2(uint32_t a, uint32_t b) {
      uint32_t d;
      asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
      return d;
    }
    DEVI void griddep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
    DEVI void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

    // Scale word (bytes: row g blk 0 | row g+8 blk 0 | row g blk 1 | row g+8 blk 1) -> two bf16x2
    // registers sf*2^104 per half: (byte << 4) + 0x7000. One LOP + one IMAD each (the IMADs run on
    // the FMA pipe, which has spare issue capacity, the LOP3/shift ALU pipe does not).
    DEVI uint32_t scale_lo(uint32_t w) {
      uint32_t d;
      asm("mad.lo.u32 %0, %1, 16, 0x70007000;\n" : "=r"(d) : "r"(w & 0x00FF00FFu));
      return d;
    }
    DEVI uint32_t scale_lo_r(uint32_t w, uint32_t k16) {
      uint32_t d;
      asm("mad.lo.u32 %0, %1, %2, 0x70007000;\n" : "=r"(d) : "r"(w & 0x00FF00FFu), "r"(k16));
      return d;
    }
    DEVI uint32_t and_or(uint32_t a, uint32_t c) {  // (a & 0x0FF00FF0) | c in one LOP3
      uint32_t d;
      asm("lop3.b32 %0, %1, 0x0FF00FF0, %2, 0xEA;\n" : "=r"(d) : "r"(a), "r"(c));
      return d;
    }
    DEVI uint32_t scale_hi_p(uint32_t w, uint32_t k16) {
      uint32_t d;
      asm("mad.lo.u32 %0, %1, %2, 0x70007000;\n" : "=r"(d) : "r"(__byte_perm(w, 0u, 0x4341)), "r"(k16));
      return d;
    }
    // 5-bit scale fields f = e4m3 code - 96: bf16 pair = (f_lo << 4 | f_hi << 20) | 0x76007600 (x 2^104 like scale_lo)
    DEVI uint32_t c5_s0(uint32_t w, uint32_t k16, uint32_t c) {
      uint32_t d;
      asm("mad.lo.u32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(w & 0x001F001Fu), "r"(k16), "r"(c));
      return d;
    }
    DEVI uint32_t c5_s1(uint32_t w, uint32_t c) {
      uint32_t d;
      asm("mad.hi.u32 %0, %1, 0x80000000, %2;\n" : "=r"(d) : "r"(w & 0x03E003E0u), "r"(c));
      return d;
    }
    DEVI uint32_t c5_s2(uint32_t w, uint32_t c) {
      uint32_t d;
      asm("mad.hi.u32 %0, %1, 0x04000000, %2;\n" : "=r"(d) : "r"(w & 0x7C007C00u), "r"(c));
      return d;
    }
    DEVI uint32_t c5_r(uint32_t w, uint32_t r, uint32_t one, uint32_t c) {
      uint32_t d;
      asm("mad.lo.u32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(__funnelshift_r(w, w, r) & 0x01F001F0u), "r"(one), "r"(c));
      return d;
    }
    template <int P> DEVI float g5(uint32_t w, uint32_t c) {  // 5-bit field at bit P -> fp32 scale (x 2^?), c = addend
      uint32_t d;
      if constexpr (P <= 20) {
        asm("mad.lo.u32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(w & (0x1Fu << P)), "n"(1u << (20 - P)), "r"(c));
      } else {
        asm("mad.hi.u32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(w & (0x1Fu << P)), "n"(1u << (52 - P)), "r"(c));
      }
      return __uint_as_float(d);
    }
    DEVI uint32_t scale_hi(uint32_t w) {
      uint32_t d;
      asm("mad.hi.u32 %0, %1, 0x10000000, 0x70007000;\n" : "=r"(d) : "r"(w & 0xFF00FF00u));
      return d;
    }

    // One 32-bit word = 8 E2M1 codes of an m16n8k16 A fragment (bit-permuted at prepare time so that
    // the four bf16x2 registers take 9 integer ops: shift / rotate / shift / masked shift-add).
    template <bool D8>
    DEVI void dequant_word(uint32_t w, uint32_t s0, uint32_t s1, uint32_t* a) {
      const uint32_t M = 0x81C081C0u;
      uint32_t r0, r1, r2, r3;
      if constexpr (D8) {  // 8 ops: mask / rotate / rotate / masked multiply-spread (carry-free)
        r0 = w & M;
        { const uint32_t t = __funnelshift_l(w, w, 10); r1 = t & M; r2 = (t << 3) & M; }
        asm("mul.lo.u32 %0, %1, 0x4108;\n" : "=r"(r3) : "r"(w & 0x001B001Bu));
        r3 &= M;
      } else {  // 9 ops: shift / rotate / shift / masked shift-add
        r0 = (w << 6) & M;
        r1 = __funnelshift_l(w, w, 12) & M;
        r2 = (w << 2) & M;
        asm("mad.hi.u32 %0, %1, 0x01000000, %2;\n" : "=r"(r3) : "r"(w & 0x40004000u), "r"(w & 0x81808180u));
      }
      a[0] = bmul2(r0, s0);
      a[1] = bmul2(r1, s1);
      a[2] = bmul2(r2, s0);
      a[3] = bmul2(r3, s1);
    }

    DEVI void gv_deq(uint32_t w, uint32_t (&r)[4]) {
      const uint32_t M = 0x81C081C0u;
      r[0] = w & M;
      { const uint32_t t = __funnelshift_l(w, w, 10); r[1] = t & M; r[2] = (t << 3) & M; }
      asm("mul.lo.u32 %0, %1, 0x4108;\n" : "=r"(r[3]) : "r"(w & 0x001B001Bu));
      r[3] &= M;
    }
    DEVI void gv_fma(const uint32_t (&r)[4], const uint4& X, uint32_t& h) {
      asm("fma.rn.bf16x2 %0, %1, %2, %0;\n" : "+r"(h) : "r"(r[0]), "r"(X.x));
      asm("fma.rn.bf16x2 %0, %1, %2, %0;\n" : "+r"(h) : "r"(r[1]), "r"(X.y));
      asm("fma.rn.bf16x2 %0, %1, %2, %0;\n" : "+r"(h) : "r"(r[2]), "r"(X.z));
      asm("fma.rn.bf16x2 %0, %1, %2, %0;\n" : "+r"(h) : "r"(r[3]), "r"(X.w));
    }
    DEVI void gv_word(uint32_t w, const uint4& X, uint32_t& h) {
      const uint32_t M = 0x81C081C0u;
      uint32_t r[4];
      r[0] = w & M;
      { const uint32_t t = __funnelshift_l(w, w, 10); r[1] = t & M; r[2] = (t << 3) & M; }
      asm("mul.lo.u32 %0, %1, 0x4108;\n" : "=r"(r[3]) : "r"(w & 0x001B001Bu));
      r[3] &= M;
      asm("fma.rn.bf16x2 %0, %1, %2, %0;\n" : "+r"(h) : "r"(r[0]), "r"(X.x));
      asm("fma.rn.bf16x2 %0, %1, %2, %0;\n" : "+r"(h) : "r"(r[1]), "r"(X.y));
      asm("fma.rn.bf16x2 %0, %1, %2, %0;\n" : "+r"(h) : "r"(r[2]), "r"(X.z));
      asm("fma.rn.bf16x2 %0, %1, %2, %0;\n" : "+r"(h) : "r"(r[3]), "r"(X.w));
    }

    DEVI void mbar_init(uint32_t bar, int count) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count));
    }
    DEVI void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
    }
    DEVI void mbar_expect_only(uint32_t bar, uint32_t bytes) {
      asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
    }
    DEVI void mbar_arrive(uint32_t bar) {
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory");
    }
    DEVI void mbar_wait(uint32_t bar, uint32_t parity) {
      asm volatile(
          "{\n"
          ".reg .pred p;\n"
          "WAIT_%=:\n"
          "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
          "@!p bra WAIT_%=;\n"
          "}\n" :: "r"(bar), "r"(parity) : "memory");
    }
    DEVI void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
    }
    DEVI void bulk_g2s_h(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                   :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
    }
    DEVI uint64_t pol_evict_first() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p)); return p; }
    DEVI uint64_t pol_evict_last() { uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p)); return p; }
    DEVI int ld_acquire(const int* p) {
      int v;
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
      return v;
    }
    DEVI void red_relaxed1(int* p) {
      asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;\n" :: "l"(p) : "memory");
    }
    DEVI void red_relaxed_n(int* p, int v) {
      asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
    }
    DEVI void red_release(int* p, int v) {
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
    }
    DEVI int atom_add_acqrel_cta(int* p, int v) {
      int old;
      asm volatile("atom.acq_rel.cta.shared::cta.add.s32 %0, [%1], %2;\n" : "=r"(old) : "r"(smem_u32(p)), "r"(v) : "memory");
      return old;
    }
    DEVI int ld_acquire_cta(const int* p) {
      int v;
      asm volatile("ld.acquire.cta.shared::cta.b32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(p)) : "memory");
      return v;
    }
    DEVI void st_release_cta(int* p, int v) {
      asm volatile("st.release.cta.shared::cta.b32 [%0], %1;\n" :: "r"(smem_u32(p)), "r"(v) : "memory");
    }
    DEVI void fence_proxy_async() { asm volatile("fence.proxy.async.global;\n" ::: "memory"); }
    DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
    DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
    template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
    template <int G> DEVI void wgmma_rs(float (&d)[G][4], const uint32_t (&a)[4], uint64_t desc, int acc_in);
    template <> DEVI void wgmma_rs<1>(float (&d)[1][4], const uint32_t (&a)[4], uint64_t desc, int acc_in) {
      asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
                   "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}\n"
                   : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3])
                   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc_in));
    }
    template <> DEVI void wgmma_rs<2>(float (&d)[2][4], const uint32_t (&a)[4], uint64_t desc, int acc_in) {
      asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
                   "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}\n"
                   : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3])
                   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc_in));
    }
    template <> DEVI void wgmma_rs<3>(float (&d)[3][4], const uint32_t (&a)[4], uint64_t desc, int acc_in) {
      asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\n"
                   "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0;\n}\n"
                   : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3])
                   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc_in));
    }
    template <> DEVI void wgmma_rs<4>(float (&d)[4][4], const uint32_t (&a)[4], uint64_t desc, int acc_in) {
      asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
                   "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
                   : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3])
                   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc_in));
    }
    template <> DEVI void wgmma_rs<5>(float (&d)[5][4], const uint32_t (&a)[4], uint64_t desc, int acc_in) {
      asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %25, 0;\n"
                   "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, p, 1, 1, 0;\n}\n"
                   : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3])
                   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc_in));
    }
    template <> DEVI void wgmma_rs<6>(float (&d)[6][4], const uint32_t (&a)[4], uint64_t desc, int acc_in) {
      asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
                   "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0;\n}\n"
                   : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3])
                   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc_in));
    }
    template <> DEVI void wgmma_rs<7>(float (&d)[7][4], const uint32_t (&a)[4], uint64_t desc, int acc_in) {
      asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %33, 0;\n"
                   "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, p, 1, 1, 0;\n}\n"
                   : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3])
                   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc_in));
    }
    template <> DEVI void wgmma_rs<8>(float (&d)[8][4], const uint32_t (&a)[4], uint64_t desc, int acc_in) {
      asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
                   "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
                   : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
                   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc_in));
    }
    // SW128 K-major descriptor high bits: layout 1 (128B swizzle), 8-row group stride 4096 B, LBO 1 (unused)
    constexpr uint64_t WG_DESC_HI = (1ull << 62) | ((uint64_t)(4096 >> 4) << 32) | (1ull << 16);
    DEVI void consumer_bar() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }

    constexpr int KDIM = 4096;
    constexpr int NTHR = 256;
    constexpr int NCW = 8;  // consumer warps
    constexpr int NPRO = 1;  // weight stages issued before the previous kernel finishes (one keeps the start-up burst small)

    // position of logical column j inside its 32-wide group after the K interleave
    DEVI int kperm(int j) { return (j & ~31) | ((j & 15) << 1) | ((j >> 4) & 1); }
    // logical column -> physical position in a GEMM whose stages are KSC wide with WKC K-split warps
    template <int KSC, int WKC> DEVI int kperm4(int col) {
      constexpr int SW = KSC / 64;
      const int C = col >> 6, l = col & 63;
      const int s = C / SW, c = C % SW, stl = c / WKC, kw = c % WKC;
      const int u = stl >> 1, t1 = stl & 1;
      const int t0 = l >> 5, h = (l >> 4) & 1, v = (l >> 3) & 1, p = (l >> 2) & 1, jq = (l >> 1) & 1, kh = l & 1;
      const int Cp = s * SW + (2 * u + v) * WKC + kw;
      return 64 * Cp + 16 * (2 * p + jq) + 8 * kh + 2 * (2 * t1 + t0) + h;
    }

    struct RouteSmem {
      int cnt[32];
      int off[33];
      int ibase[33];
      int order[32];   // local experts by decreasing token count (heaviest work items first)
    };

    // Tokens per local expert and their exclusive prefix (every CTA computes the same thing).
    // The pair list sorted by (expert, token) is implicit: pair q = off[e] + rank of the token among
    // the tokens routed to e. The prep kernel writes q -> pair id (token*8+slot) to qpid.
    DEVI void count_routes(RouteSmem& rs, const int* __restrict__ ids, int M, int lstart, bool pad = false) {
      const int tid = threadIdx.x, lane = tid & 31;
      if (tid < 32) rs.cnt[tid] = 0;
      __syncthreads();
      // M * 8 ids, read 4 at a time (the ids tensor is a fresh contiguous int32 allocation)
      const uint4* ids4 = reinterpret_cast<const uint4*>(ids);
      for (int i = tid; i < M * 2; i += blockDim.x) {
        const uint4 v = ids4[i];
        const int e0 = (int)v.x - lstart, e1 = (int)v.y - lstart, e2 = (int)v.z - lstart, e3 = (int)v.w - lstart;
        if ((unsigned)e0 < 32u) atomicAdd(&rs.cnt[e0], 1);
        if ((unsigned)e1 < 32u) atomicAdd(&rs.cnt[e1], 1);
        if ((unsigned)e2 < 32u) atomicAdd(&rs.cnt[e2], 1);
        if ((unsigned)e3 < 32u) atomicAdd(&rs.cnt[e3], 1);
      }
      __syncthreads();
      if (tid < 32) {
        int v = rs.cnt[lane];
        if (pad) v = (v + 7) & ~7;
    #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { int t = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += t; }
        rs.off[lane + 1] = v;
        if (lane == 0) rs.off[0] = 0;
      }
      __syncthreads();
    }

    // Activation layout shared by GEMM inputs: [stage][q][KS] bf16 with the 16-byte chunks of each
    // row XOR-swizzled by (q & 7), so one bulk copy per stage brings a chunk of consecutive pairs and
    // ldmatrix stays conflict-free. Within each 32-wide K group the order is interleaved (kperm).
    template <int KS, bool CAN = false>
    DEVI size_t act_index(int q, int k, int PST) {
      const int s = k / KS, kk = k % KS;
      if constexpr (CAN)  // [stage][q/8][kk/64][q%8][64]: 8-row x 128 B SW128 atoms (wgmma K-major B)
        return ((size_t)s * PST + (q & ~7)) * KS + (kk >> 6) * 512 + (q & 7) * 64 + (((((kk >> 3) & 7) ^ (q & 7))) << 3) + (kk & 7);
      return ((size_t)s * PST + q) * KS + ((((kk >> 3) ^ (q & 7))) << 3) + (kk & 7);
    }

    struct Item { int e, T, cnt, pbase, pr; };

    // x -> sorted/staged/swizzled copy per local pair (K-interleaved: out[2q+h] = in[16h+q] per 32
    // group), q -> pair map, zero ssq. One block per token.
    template <int KS, bool CAN = false, int PWK = 1>
    __global__ void __launch_bounds__(128) moe_prep(const __nv_bfloat16* __restrict__ x, const int* __restrict__ ids,
                                                    __nv_bfloat16* __restrict__ xg, int* __restrict__ qpid,
                                                    float* __restrict__ ssq, int* __restrict__ wctr, int M, int lstart,
                                                    const float* __restrict__ pg) {
      griddep_launch();
      const int t = blockIdx.x, gi = threadIdx.x;
      int nb0[4], nb1[4];
      __shared__ __align__(16) float gsm[4096];
      if (pg != nullptr) {
    #pragma unroll
        for (int i = 0; i < 8; ++i) reinterpret_cast<float4*>(gsm)[gi + 128 * i] = __ldg(reinterpret_cast<const float4*>(pg) + gi + 128 * i);
      }
      griddep_wait();
      // thread gi builds output chunks j = gi + 128 r: out[8j + 2m + h] = x[32 (j >> 2) + 16 h + 4 (j & 3) + m]
      const uint2* xr = reinterpret_cast<const uint2*>(x + (size_t)t * KDIM);
      uint2 lo[4], hi[4];
      if (M == 1) {
    #pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int j = gi + 128 * r;
          lo[r] = xr[8 * (j >> 2) + (j & 3)];
          hi[r] = xr[8 * (j >> 2) + 4 + (j & 3)];
          nb0[r] = 4 * (8 * (j >> 2) + (j & 3)); nb1[r] = 0;
        }
      } else {  // pair-shared scale blocks: element (t, h) of chunk j <- x[B(t >> 1) + 32 (t & 1) + 16 h]
        const unsigned short* xh = reinterpret_cast<const unsigned short*>(xr);
        constexpr int SW = KS / 64;
    #pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int j = gi + 128 * r;
          const int C = j >> 3, jj = j & 7;
          const int sg = C / SW, c = C % SW, st = c / PWK, kw = c % PWK;
          const int b8 = 8 * (st & 1) + 2 * jj;  // 8v + 4p + 2j + kh with jj = 4p + 2j + kh... (2*jj = 8p+4j+2kh) halved below
          const int bb = 8 * (st & 1) + (jj >> 2) * 4 + ((jj >> 1) & 1) * 2 + (jj & 1);
          const int B0 = 64 * (sg * SW + (st & ~1) * PWK + kw) + bb;
          const int B1 = 64 * (sg * SW + ((st & ~1) + 1) * PWK + kw) + bb;
          (void)b8;
          auto pk = [&](int a, int b) { return (uint32_t)xh[a] | ((uint32_t)xh[b] << 16); };
          lo[r] = make_uint2(pk(B0, B0 + 32), pk(B1, B1 + 32));
          hi[r] = make_uint2(pk(B0 + 16, B0 + 48), pk(B1 + 16, B1 + 48));
          nb0[r] = B0; nb1[r] = B1;
        }
      }
      if (pg != nullptr) {   // pre-expert RMSNorm (eps 1e-5) * gain, in FP32, rounded back to BF16
        __shared__ float nred[4];
        float ss = 0.f;
        auto sq2 = [&](uint32_t w) { const float a = __uint_as_float(w << 16), b = __uint_as_float(w & 0xFFFF0000u); ss = fmaf(a, a, fmaf(b, b, ss)); };
    #pragma unroll
        for (int r = 0; r < 4; ++r) { sq2(lo[r].x); sq2(lo[r].y); sq2(hi[r].x); sq2(hi[r].y); }
    #pragma unroll
        for (int o_ = 16; o_ > 0; o_ >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o_);
        if ((gi & 31) == 0) nred[gi >> 5] = ss;
        __syncthreads();
        const float rn = rsqrtf((nred[0] + nred[1] + nred[2] + nred[3]) * (1.f / 4096.f) + 1e-5f);
        auto sc2 = [&](uint32_t w, int ia, int ib) -> uint32_t {
          const float a = __uint_as_float(w << 16) * rn * gsm[ia], b = __uint_as_float(w & 0xFFFF0000u) * rn * gsm[ib];
          const __nv_bfloat162 h2 = __floats2bfloat162_rn(a, b);
          return *reinterpret_cast<const uint32_t*>(&h2);
        };
    #pragma unroll
        for (int r = 0; r < 4; ++r) {
          if (M == 1) {
            const int b = nb0[r];
            lo[r].x = sc2(lo[r].x, b, b + 1); lo[r].y = sc2(lo[r].y, b + 2, b + 3);
            hi[r].x = sc2(hi[r].x, b + 16, b + 17); hi[r].y = sc2(hi[r].y, b + 18, b + 19);
          } else {
            const int B0 = nb0[r], B1 = nb1[r];
            lo[r].x = sc2(lo[r].x, B0, B0 + 32); lo[r].y = sc2(lo[r].y, B1, B1 + 32);
            hi[r].x = sc2(hi[r].x, B0 + 16, B0 + 48); hi[r].y = sc2(hi[r].y, B1 + 16, B1 + 48);
          }
        }
      }
      __shared__ int cnt[32], cb[32], off[33], qs[8];
      if (gi < 32) { cnt[gi] = 0; cb[gi] = 0; }
      __syncthreads();
      const uint4* ids4 = reinterpret_cast<const uint4*>(ids);
      for (int i = gi; i < M * 2; i += 128) {
        const uint4 v = ids4[i];
        const bool before = i < t * 2;  // these 4 ids belong to earlier tokens
        const int ev[4] = {(int)v.x - lstart, (int)v.y - lstart, (int)v.z - lstart, (int)v.w - lstart};
    #pragma unroll
        for (int u = 0; u < 4; ++u) {
          if ((unsigned)ev[u] < 32u) {
            atomicAdd(&cnt[ev[u]], 1);
            if (before) atomicAdd(&cb[ev[u]], 1);
          }
        }
      }
      __syncthreads();
      if (gi < 32) {
        int v = cnt[gi];
        if (CAN) v = (v + 7) & ~7;
    #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { int u = __shfl_up_sync(0xffffffffu, v, o); if (gi >= o) v += u; }
        off[gi + 1] = v;
        if (gi == 0) off[0] = 0;
      }
      __syncthreads();
      if (gi < 8) {
        int e = ids[t * 8 + gi] - lstart;
        int q = -1;
        if ((unsigned)e < 32u) { q = off[e] + cb[e]; qpid[q] = t * 8 + gi; }
        qs[gi] = q;
      }
      __syncthreads();
      uint4 o[4];
    #pragma unroll
      for (int r = 0; r < 4; ++r)
        o[r] = make_uint4(__byte_perm(lo[r].x, hi[r].x, 0x5410), __byte_perm(lo[r].x, hi[r].x, 0x7632),
                          __byte_perm(lo[r].y, hi[r].y, 0x5410), __byte_perm(lo[r].y, hi[r].y, 0x7632));
      if (M == 1) {  // GEMV path: activations prescaled by 2^100 (exact)
    #pragma unroll
        for (int r = 0; r < 4; ++r) {
          o[r].x = bmul2(o[r].x, 0x71807180u); o[r].y = bmul2(o[r].y, 0x71807180u);
          o[r].z = bmul2(o[r].z, 0x71807180u); o[r].w = bmul2(o[r].w, 0x71807180u);
        }
      }
      const int PST = M * 8 + (CAN ? 224 : 0);
      for (int s = 0; s < 8; ++s) {
        const int q = qs[s];
        if (q < 0) continue;
    #pragma unroll
        for (int r = 0; r < 4; ++r) {
          uint4* dst = reinterpret_cast<uint4*>(xg + act_index<KS, CAN>(q, 8 * (gi + 128 * r), PST));
          *dst = o[r];
        }
      }
      if (t == 0) {
        for (int i = gi; i < M * 8; i += 128) ssq[i] = 0.f;
        if (gi < 34) wctr[gi] = 0;
      }
    }

    // MODE 1: X = staged x (act_index<KS>), W = W13 tiles (each m-tile: 8 gate + 8 up rows),
    //         out = staged inter (act_index<KSO>, the next GEMM's stage width).
    // MODE 2: X = staged inter, W = W2 tiles, out = y fp32 [M*8, 4096] (by pair id) and ssq.
    // A stage = STEPS sub-steps; in sub-step st, warp (mt, kw) handles 64-wide k chunk st*WK + kw.
    template <int MODE, int WM, int WK, int NT, int S, int STEPS, int KSO, int WKO = 1, int CMPA = 0, int XF = 0>
    __global__ void __launch_bounds__((MODE == 1 && NT == 64) ? 320 : 288, (NT == 8) ? (S == 3 ? 2 : 3) : (NT == 32 ? (MODE == 1 ? 3 : 2) : (NT == 64 ? 2 : 0))) moe_gemm(
        const uint8_t* __restrict__ wq, const float* __restrict__ gsc,
        const __nv_bfloat16* __restrict__ X, const int* __restrict__ ids, const int* __restrict__ qpid,
        int M, int lstart,
        __nv_bfloat16* __restrict__ out_inter, __nv_bfloat16* __restrict__ out_y, float* __restrict__ ssq,
        const float* __restrict__ normw1, int* __restrict__ wctr, int dep_tiles, const float* __restrict__ npg) {
      static_assert(WM * WK == NCW, "8 consumer warps");
      constexpr int KS = STEPS * WK * 64;            // k per stage
      constexpr int NSTG = KDIM / KS;                // stages per item
      constexpr int ROWS = WM * 16;                  // weight rows per tile
      constexpr int OUTC = (MODE == 1) ? ROWS / 2 : ROWS;
      constexpr int TILES = 4096 / OUTC;
      constexpr bool CMP = CMPA && !(NT == 8 && S == 3);  // 5-bit scale stream after the codes
      constexpr bool GVC = CMPA && (NT == 8 && S == 3);               // same for the GEMV kernels
      constexpr int SUB = (CMP || GVC) ? NCW * 512 : NCW * 576;  // bytes per sub-step: codes 4096 | scales 512
      constexpr int SCW = (STEPS / 4) * 176;           // CMP: scale bytes per warp per stage
      constexpr int WB = (CMP || GVC) ? STEPS * SUB + NCW * SCW : STEPS * SUB;
      constexpr int XROWB = KS * 2;                  // activation bytes per row per stage
      constexpr int WBS = (NT >= 32) ? ((WB + 1023) & ~1023) : WB;  // smem weight region (X tile 1024-aligned)
      constexpr int ST = WBS + NT * XROWB;
      constexpr int NG = NT / 8;
      constexpr int NTP = NT + 1;
      constexpr int RED = (WK > 1) ? WK * ROWS * NTP * 4 : 0;

      extern __shared__ __align__(128) uint8_t smem_raw[];
      constexpr bool CAN = (NT >= 32);  // canonical (wgmma) activation layout, 1024-aligned stage ring
      uint8_t* const smem = smem_raw + (CAN ? ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u) : 0u);  // keeps the shared address space
      __shared__ RouteSmem rs;
      __shared__ __align__(8) uint64_t bars[2 * S];
      __shared__ __align__(8) uint64_t wbars[2];
      __shared__ int s_spec;
      constexpr bool EARLY = NT >= 16 || (MODE == 2 && (XF & 1));  // GEMM2 starts per expert as soon as its GEMM1 items are done
      constexpr bool MT2K = (NT == 64 && MODE == 1) && WM == 8 && WK == 1 && S == 2 && !(NT == 8 && S == 3);  // pair items: 2 tiles, <=8 tokens
      __shared__ int s_item[S];
      __shared__ uint4 s_dec[S];   // decoded item of the slot's first stage (e, T, cnt, pbase)
      __shared__ float s_gs[32];   // global scales of the local experts (x 2^22)
      __shared__ int s_fin, s_fe[16], s_pend, s_nit;  // GEMM1 items finished by this CTA and their experts
      __shared__ float s_xrn[2][16];  // XS: per item parity, row rsqrt norm factor
      __shared__ int s_done[2];   // warps finished with the current item (by item parity)   // work item whose first stage sits in this slot (-1: no more work)
      float* red = reinterpret_cast<float*>(smem + S * ST);
      const int PST = M * 8 + (CAN ? 224 : 0);

      const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
      constexpr bool OV = (NT == 8 && S == 3) || NT == 16;
      constexpr bool GV = (NT == 8 && S == 3);
      constexpr bool PDQ = GV && MODE == 2;
      constexpr int NPD = 2;
      constexpr bool NP1 = GV && MODE == 1;  // GEMV GEMM1 without the prep kernel  // M == 1: CUDA-core GEMV (no tensor cores)  // M == 1 kernels: keep loop constants in registers
      uint32_t k16 = 16u + (blockDim.x >> 12);
      uint32_t c7 = 0x70007000u + (blockDim.x >> 12);
      if constexpr (OV) asm volatile("" : "+r"(k16), "+r"(c7));
      if (tid == 0 && !(MODE == 1 && NT >= 16)) griddep_launch();
      const float gs_r = ((NT >= 16 || (MODE == 2 && (XF & 1))) && tid < 32) ? gsc[tid] : 0.f;
      const uint32_t bar0 = smem_u32(bars);
      bool spec = false;  // first weight stage already issued (producer thread only)
      if (tid == NCW * 32) {
        for (int i = 0; i < S; ++i) { mbar_init(bar0 + 8 * i, (MODE == 1 && NT == 16 && npg != nullptr) ? 33 : 1); mbar_init(bar0 + 8 * (S + i), NCW); }
        if constexpr (PDQ) { mbar_init(smem_u32(wbars), 1); mbar_init(smem_u32(wbars) + 8, 1); s_spec = 0; }
        s_done[0] = 0; s_done[1] = 0; s_fin = 0; s_pend = 0; s_nit = 0;
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        if constexpr (NT == 8) {
          if (M == 1) {
            // one token: every local expert has count 1, so the item order is expert index order
            const uint4* ids4 = reinterpret_cast<const uint4*>(ids);
            const uint4 v0 = ids4[0], v1 = ids4[1];
            const int ev[8] = {(int)v0.x, (int)v0.y, (int)v0.z, (int)v0.w, (int)v1.x, (int)v1.y, (int)v1.z, (int)v1.w};
            uint32_t mask = 0;
    #pragma unroll
            for (int u = 0; u < 8; ++u) { const int e = ev[u] - lstart; if ((unsigned)e < 32u) mask |= 1u << e; }
            const int p = (int)blockIdx.x / TILES;
            if (p < __popc(mask)) {
              for (int r = 0; r < p; ++r) mask &= mask - 1;
              const int e = __ffs(mask) - 1, T = (int)blockIdx.x % TILES;
              constexpr int NSP = (MODE == 1) ? 1 : ((NT == 8 && S == 3) ? 2 : S);  // GEMM2 prologue fills the whole ring
    #pragma unroll
              for (int jj = 0; jj < NSP; ++jj) {
                const uint32_t wbj = PDQ ? (smem_u32(wbars) + 8 * jj) : (bar0 + 8 * jj);
                if constexpr (PDQ) mbar_expect_tx(wbj, WB); else mbar_expect_only(wbj, WB);
                bulk_g2s_h(smem_u32(smem) + jj * ST, wq + (((size_t)e * TILES + T) * NSTG + jj) * WB, WB, wbj, pol_evict_first());
              }
              spec = true;
              if constexpr (PDQ) s_spec = 1;
            }
          }
        }
      }

      count_routes(rs, ids, M, lstart, CAN);
      if (tid < 32) {
        const int c = rs.cnt[tid];
        int rank = 0;
    #pragma unroll
        for (int o = 0; o < 32; ++o) {
          const int co = __shfl_sync(0xffffffffu, c, o);
          rank += (co > c) || (co == c && o < tid);
        }
        {
          const int nz = __popc(__ballot_sync(0xffffffffu, c > 0));
          int pos = rank;
          if (NT >= 32 && rank < nz) pos = (rank < (nz + 1) / 2) ? 2 * rank : 2 * (nz - 1 - rank) + 1;
          rs.order[pos] = tid;
        }
        __syncwarp();
        const int ce = rs.cnt[rs.order[tid]];
        int v = (MT2K && ce > 0 && ce <= 16) ? TILES / 2 : ((ce + NT - 1) / NT) * TILES;
    #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { int t = __shfl_up_sync(0xffffffffu, v, o); if (tid >= o) v += t; }
        rs.ibase[tid + 1] = v;
        if (tid == 0) rs.ibase[0] = 0;
      }
      if ((NT >= 16 || (MODE == 2 && (XF & 1))) && tid < 32) s_gs[tid] = gs_r * 4194304.f;
      __syncthreads();
      const int total = rs.ibase[32];
      if constexpr (NP1) {
        if (blockIdx.x == 0) {
          if (tid < 8) { const int e = ids[tid] - lstart; if ((unsigned)e < 32u) const_cast<int*>(qpid)[rs.off[e]] = tid; ssq[tid] = 0.f; }
          if (tid >= 1 && tid < 34) wctr[tid] = 0;
        }
      }
      static_assert(NSTG >= S, "an item spans at least S stages");

      // work items: the first one per CTA is static (blockIdx.x), the rest come from an atomic
      // counter (zeroed by the prep kernel) so faster CTAs take more items
      int phint = 0;
      auto decode = [&](int it) {
        Item r;
        int p = phint;
        while (rs.ibase[p + 1] <= it) ++p;
        phint = p;
        const int e = rs.order[p];
        const int loc = it - rs.ibase[p];
        const int cnt_e = rs.cnt[e];
        r.pr = 0;
        if constexpr (MT2K) if (cnt_e <= 16) { r.e = e; r.T = 2 * loc; r.cnt = cnt_e; r.pbase = rs.off[e]; r.pr = 1; return r; }
        const int nch = (cnt_e + NT - 1) / NT;
        const int ch = loc % nch;
        r.e = e; r.T = loc / nch; r.cnt = min(NT, cnt_e - ch * NT); r.pbase = rs.off[e] + ch * NT;
        return r;
      };
      const uint32_t sbase = smem_u32(smem);
      constexpr bool PW9 = MODE == 1 && EARLY && NT == 64;  // 10th warp publishes GEMM1 items

      if (warp == NCW) {
        if constexpr (MODE == 1 && NT == 16 && !CAN && !MT2K && !PW9) {
          if (npg != nullptr) {
            // ---------------- XS producer warp: lane 0 drives the weight TMA and the barriers; every lane
            // cp.asyncs 16-byte chunks of the item's (permuted, gained) x rows into the slot, swizzled, and
            // arrives on the full barrier when they land (full barriers count 1 + 32 arrivals in this mode)
            int it = blockIdx.x;
            int npro = 0;
            if (it < total) {
              const Item ci = decode(it);
              if (lane == 0) {
                s_item[0] = it;
                s_dec[0] = make_uint4(ci.e, ci.T, ci.cnt, ci.pbase);
                mbar_expect_only(bar0, WB);
                bulk_g2s_h(sbase, wq + (((size_t)ci.e * TILES + ci.T) * NSTG + 0) * WB, WB, bar0, pol_evict_first());
              }
              npro = 1;
            }
            griddep_wait();
            // token of each pair and each token's norm factor, once per CTA (M <= 16 on this path)
            __shared__ int s_qtok[16 * 8];
            __shared__ float s_rnt[16];
            for (int i = lane; i < M * 8 && i < 16 * 8; i += 32) s_qtok[i] = qpid[i] >> 3;
            if (lane < M && lane < 16) s_rnt[lane] = rsqrtf(__ldcg(npg + lane) * (1.f / 4096.f) + 1e-5f);
            __syncwarp();
            int* done1 = wctr + 2;
            int pub = 0, nit = 0;
            auto publish = [&]() {
              const int fin = ld_acquire_cta(&s_fin);
              if (pub < fin) {
                fence_proxy_async();
                while (pub < fin) { red_release(done1 + s_fe[pub & 15], 1); ++pub; }
              }
            };
            int j = 0;
            while (true) {
              if (it >= total) {
                if (lane == 0) {
                  const int slot = j % S;
                  if (j >= S) mbar_wait(bar0 + 8 * (S + slot), ((j / S) & 1) ^ 1);
                  s_item[slot] = -1;
                  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0], 33;\n" :: "r"(bar0 + 8 * slot) : "memory");
                  while (pub < nit) { publish(); if (pub < nit) __nanosleep(32); }
                }
                break;
              }
              const Item ci = decode(it);
              const int par = nit & 1;
              ++nit;
              const int tok = (lane < ci.cnt) ? s_qtok[ci.pbase + lane] : 0;
              for (int st = 0; st < NSTG; ++st, ++j) {
                const int slot = j % S;
                const uint32_t fb = bar0 + 8 * slot;
                if (lane == 0) publish();
                if (j >= S) mbar_wait(bar0 + 8 * (S + slot), ((j / S) & 1) ^ 1);
                if (lane == 0 && j >= npro) {
                  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                  if (st == 0) { s_item[slot] = it; s_dec[slot] = make_uint4(ci.e, ci.T, ci.cnt, ci.pbase); }
                  mbar_expect_only(fb, WB);
                  bulk_g2s_h(sbase + slot * ST, wq + (((size_t)ci.e * TILES + ci.T) * NSTG + st) * WB, WB, fb, pol_evict_first());
                }
                if (st == 0 && lane < ci.cnt) s_xrn[par][lane] = s_rnt[tok];
                const uint32_t xd = sbase + slot * ST + WBS;
                for (int n = 0; n < ci.cnt; ++n) {
                  const int t = __shfl_sync(0xffffffffu, tok, n);
                  const __nv_bfloat16* srow = X + (size_t)t * 4096 + 512 * st;
                  const int key = (ci.pbase + n) & 7;
#pragma unroll
                  for (int h = 0; h < 2; ++h) {
                    const int c = lane + 32 * h;
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(xd + n * XROWB + ((c ^ key) << 4)), "l"(srow + 8 * c) : "memory");
                  }
                }
                asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(fb) : "memory");
                __syncwarp();
                if (lane == 0) mbar_arrive(fb);
              }
              int nx = 0;
              if (lane == 0) nx = atomicAdd(wctr, 1);
              it = __shfl_sync(0xffffffffu, nx, 0) + (int)gridDim.x;
            }
            return;
          }
        }
        // ---------------- producer (one thread) ----------------
        if (lane == 0) {
          int it = blockIdx.x;
          // prologue: weights of the first S stages do not depend on the previous kernel
          int npro = 0;
          if (it < total) {
            const Item ci = decode(it);
            s_item[0] = it;
            s_dec[0] = make_uint4(ci.e, ci.T, (MT2K ? (ci.cnt | (ci.pr << 16)) : ci.cnt), ci.pbase);
            constexpr int NP = (MODE == 1) ? ((NT == 8 && S == 3) ? 1 : NPRO) : ((NT == 8 && S == 3) ? 2 : S);
            npro = NP;
            for (int j = 0; j < NP; ++j) {
              const uint32_t fb = bar0 + 8 * j;
              if ((j == 0 || MODE == 2) && spec) { mbar_expect_tx(fb, (NP1 ? 0 : (CAN ? ((ci.cnt + 7) & ~7) : ci.cnt)) * XROWB); continue; }  // weights already in flight
              mbar_expect_tx(fb, (ci.pr ? 2 * WB : WB) + (NP1 ? 0 : (CAN ? ((ci.cnt + 7) & ~7) : ci.cnt)) * XROWB);
              bulk_g2s_h(sbase + j * ST, wq + (((size_t)ci.e * TILES + ci.T) * NSTG + j) * WB, WB, fb, pol_evict_first());
              if (MT2K && ci.pr) bulk_g2s_h(sbase + j * ST + WBS, wq + (((size_t)ci.e * TILES + ci.T + 1) * NSTG + j) * WB, WB, fb, pol_evict_first());
            }
          }
          if constexpr (MODE == 1 || !EARLY) griddep_wait();
          int* done1 = wctr + (MODE == 1 ? 2 : 1);  // per-expert count of finished GEMM1 items
          constexpr bool PUB = MODE == 1 && EARLY && NT == 16;
          int pub = 0, nit = 0;
          auto publish = [&]() {
            if constexpr (PUB) {
              const int fin = ld_acquire_cta(&s_fin);
              if (pub < fin) {
                fence_proxy_async();
                while (pub < fin) { red_release(done1 + s_fe[pub & 15], 1); ++pub; }
              }
            }
          };
          int j = 0;
          while (true) {
            if (it >= total) {
              const int slot = j % S;
              if (j >= S) mbar_wait(bar0 + 8 * (S + slot), ((j / S) & 1) ^ 1);
              s_item[slot] = -1;
              mbar_arrive(bar0 + 8 * slot);
              if constexpr (PUB) while (pub < nit) { publish(); if (pub < nit) __nanosleep(32); }
              if constexpr (PW9) { s_nit = nit; st_release_cta(&s_pend, 1); }
              break;
            }
            const Item ci = decode(it);
            ++nit;
            for (int st = 0; st < NSTG; ++st, ++j) {
              const int slot = j % S;
              const uint32_t fb = bar0 + 8 * slot;
              publish();
              if (j >= npro) {
                if (j >= S) { mbar_wait(bar0 + 8 * (S + slot), ((j / S) & 1) ^ 1); asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }  // consumers' generic reads before the async-proxy refill
                if (st == 0) { s_item[slot] = it; s_dec[slot] = make_uint4(ci.e, ci.T, (MT2K ? (ci.cnt | (ci.pr << 16)) : ci.cnt), ci.pbase); }
                mbar_expect_tx(fb, (ci.pr ? 2 * WB : WB) + (NP1 ? 0 : (CAN ? ((ci.cnt + 7) & ~7) : ci.cnt)) * XROWB);
                bulk_g2s_h(sbase + slot * ST, wq + (((size_t)ci.e * TILES + ci.T) * NSTG + st) * WB, WB, fb, pol_evict_first());
                if (MT2K && ci.pr) bulk_g2s_h(sbase + slot * ST + WBS, wq + (((size_t)ci.e * TILES + ci.T + 1) * NSTG + st) * WB, WB, fb, pol_evict_first());
              }
              if constexpr (MODE == 2 && EARLY) {
                if (st == 0) {  // the expert's intermediate must be complete before its first X copy
                  const int n1t = (dep_tiles >> 16) ? (dep_tiles >> 16) : NT;
                  const int tgt = (dep_tiles & 0xFFFF) * ((rs.cnt[ci.e] + n1t - 1) / n1t);
                  while (ld_acquire(done1 + ci.e) < tgt) __nanosleep(64);
                  fence_proxy_async();
                }
              }
              if constexpr (!NP1) bulk_g2s(sbase + slot * ST + WBS + ((MT2K && ci.pr) ? WBS : 0), X + ((size_t)st * PST + ci.pbase) * KS, (CAN ? ((ci.cnt + 7) & ~7) : ci.cnt) * XROWB, fb);
            }
            it = NP1 ? it + (int)gridDim.x : atomicAdd(wctr, 1) + (int)gridDim.x;
          }
        }
        return;
      }
      if (warp == NCW + 1) {  // ---------------- publisher (NT64 GEMM1) ----------------
        if constexpr (PW9) {
          if (lane == 0) {
            int* done1 = wctr + 2;
            int pub = 0;
            while (true) {
              const int fin = ld_acquire_cta(&s_fin);
              if (pub < fin) {
                fence_proxy_async();
                asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
                while (pub < fin) { const int fv = s_fe[pub & 15]; if (fv >> 8) red_relaxed_n(done1 + (fv & 255), 1 + (fv >> 8)); else red_relaxed1(done1 + fv); ++pub; }
              } else {
                if (ld_acquire_cta(&s_pend) && pub >= *(volatile int*)&s_nit) break;
                __nanosleep(64);
              }
            }
          }
        }
        return;
      }

      // ---------------- consumers ----------------
      uint32_t pd[PDQ ? NPD : 1][4][4];
      bool pdv = false;
      if constexpr (PDQ) {
        if (s_spec) {
          mbar_wait(smem_u32(wbars), 0);
          pdv = true;
    #pragma unroll
          for (int st = 0; st < NPD; ++st) {
            const uint4 q = *reinterpret_cast<const uint4*>(smem + st * SUB + warp * 512 + lane * 16);
            gv_deq(q.x, pd[st][0]); gv_deq(q.y, pd[st][1]); gv_deq(q.z, pd[st][2]); gv_deq(q.w, pd[st][3]);
          }
        }
      }
      float4 npgv[2][2];
      if constexpr (NP1) { if (npg != nullptr) {   // pre-expert gains are weights: load them before the wait
    #pragma unroll
        for (int r = 0; r < 2; ++r) { const int jj = tid + 256 * r; const int b = 4 * (8 * (jj >> 2) + (jj & 3));
          npgv[r][0] = __ldg(reinterpret_cast<const float4*>(npg + b)); npgv[r][1] = __ldg(reinterpret_cast<const float4*>(npg + b + 16)); } } }
      if constexpr (MODE == 1 || !EARLY) griddep_wait();
      if constexpr (MODE == 1 && EARLY) { if (tid == 0) griddep_launch(); }  // prep (counter zeroing) is done
      if constexpr (NP1) {  // x row: K-interleaved (out[8j+2m+h] = x[32(j>>2)+16h+4(j&3)+m]) and x 2^100, into slot 0's X area
        const uint2* xr = reinterpret_cast<const uint2*>(X);
        uint4* xb = reinterpret_cast<uint4*>(smem + WB);
        uint2 lov[2], hiv[2];
    #pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int jj = tid + 256 * r;
          lov[r] = xr[8 * (jj >> 2) + (jj & 3)]; hiv[r] = xr[8 * (jj >> 2) + 4 + (jj & 3)];
        }
        if (npg != nullptr) {   // pre-expert RMSNorm (eps 1e-5) * gain in FP32, rounded to BF16 -- as moe_prep does
          __shared__ float np_red[8];
          float ss = 0.f;
          auto sq2 = [&](uint32_t w) { const float a = __uint_as_float(w << 16), b = __uint_as_float(w & 0xFFFF0000u); ss = fmaf(a, a, fmaf(b, b, ss)); };
    #pragma unroll
          for (int r = 0; r < 2; ++r) { sq2(lov[r].x); sq2(lov[r].y); sq2(hiv[r].x); sq2(hiv[r].y); }
    #pragma unroll
          for (int o_ = 16; o_ > 0; o_ >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o_);
          if ((tid & 31) == 0) np_red[tid >> 5] = ss;
          consumer_bar();
          const float rn = rsqrtf((np_red[0] + np_red[1] + np_red[2] + np_red[3] + np_red[4] + np_red[5] + np_red[6] + np_red[7]) * (1.f / 4096.f) + 1e-5f);
          auto sc2 = [&](uint32_t w, float ga, float gb) -> uint32_t {
            const float a = __uint_as_float(w << 16) * rn * ga, b = __uint_as_float(w & 0xFFFF0000u) * rn * gb;
            const __nv_bfloat162 h2 = __floats2bfloat162_rn(a, b);
            return *reinterpret_cast<const uint32_t*>(&h2);
          };
    #pragma unroll
          for (int r = 0; r < 2; ++r) {
            const int jj = tid + 256 * r;
            const int b = 4 * (8 * (jj >> 2) + (jj & 3));
            lov[r].x = sc2(lov[r].x, npgv[r][0].x, npgv[r][0].y); lov[r].y = sc2(lov[r].y, npgv[r][0].z, npgv[r][0].w);
            hiv[r].x = sc2(hiv[r].x, npgv[r][1].x, npgv[r][1].y); hiv[r].y = sc2(hiv[r].y, npgv[r][1].z, npgv[r][1].w);
          }
        }
    #pragma unroll
        for (int r = 0; r < 2; ++r) {
          const int jj = tid + 256 * r;
          const uint2 lo = lov[r], hi = hiv[r];
          uint4 o = make_uint4(__byte_perm(lo.x, hi.x, 0x5410), __byte_perm(lo.x, hi.x, 0x7632), __byte_perm(lo.y, hi.y, 0x5410), __byte_perm(lo.y, hi.y, 0x7632));
          o.x = bmul2(o.x, 0x71807180u); o.y = bmul2(o.y, 0x71807180u); o.z = bmul2(o.z, 0x71807180u); o.w = bmul2(o.w, 0x71807180u);
          xb[jj] = o;
        }
        consumer_bar();
      }
      int nitem = 0;
      const int g = lane >> 2, t4 = lane & 3;
      const int mt = warp % WM, kw = warp / WM;
      const int mi = lane >> 3, rr = lane & 7;
      uint32_t q_off = warp * 512 + lane * 16;
      uint32_t s_off = 4096 + warp * 64 + g * 8;
      uint32_t s_off1 = s_off + (lane & 1) * 4 + ((lane & 3) >> 1) * SUB;  // pair-shared scale word of this lane
      if constexpr (OV) asm volatile("" : "+r"(q_off), "+r"(s_off), "+r"(s_off1));
      uint32_t c_off = STEPS * SUB + warp * SCW + (lane / 3) * 16 + (lane % 3) * 4;  // CMP: own scale word
      uint32_t c_off2 = STEPS * SUB + warp * SCW + (lane / 3) * 16 + 12;             // CMP: triple-shared word
      uint32_t c_rot = (5u * (lane % 3) + 28u) & 31u;
      const uint32_t c_gsh = 10u * (lane % 3);
      uint32_t c_offb = STEPS * SUB + warp * SCW + 168;  // CMP: group addend word (base code)
      uint32_t c_one = 1u + (blockDim.x >> 12);
      const int m0 = (mi >> 1) * 2 + (mi & 1);
      int j = 0;
      while (true) {
        {
          const int slot = j % S;
          mbar_wait(bar0 + 8 * slot, (j / S) & 1);
        }
        const int itx = s_item[j % S];
        if (itx < 0) break;
        Item ci;
        int prq = 0;
        { const uint4 dd = s_dec[j % S]; ci.e = (int)dd.x; ci.T = (int)dd.y; ci.cnt = MT2K ? (int)(dd.z & 0xFFFFu) : (int)dd.z; ci.pbase = (int)dd.w; if constexpr (MT2K) prq = (int)(dd.z >> 16); }
        const int key = (ci.pbase + rr) & 7;
        uint32_t x_off = CAN ? (WBS + rr * 128 + kw * 1024 + ((m0 ^ key) << 4)) : (WBS + rr * XROWB + kw * 128 + ((m0 ^ key) << 4));
        uint32_t x_off2 = (((m0 + 4) ^ key) - (m0 ^ key)) * 16;
        if (MT2K && prq) x_off += WBS;
        float acc2[3][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        if constexpr (OV) asm volatile("" : "+r"(x_off), "+r"(x_off2));
        const int ngr = (ci.cnt + 7) >> 3;
        float acc[NG][4];
    #pragma unroll
        for (int i = 0; i < NG; ++i) { acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f; }
        // epilogue scale factors, read before the main loop to hide their latency
        float scl = (NT >= 16 || (MODE == 2 && (XF & 1))) ? s_gs[ci.e] : gsc[ci.e];
        float nw0 = 0.f, nw1 = 0.f;
        if constexpr (MODE == 2 && WK == 1 && NT != 32) {
          const int r0 = ci.T * ROWS + mt * 16 + g;
          nw0 = normw1[r0]; nw1 = normw1[r0 + 8];
        }
        int ep_pid = 0;
        float ep_nw = 0.f;
        if constexpr (MODE == 2 && WK > 1) {
          if (tid < ci.cnt * OUTC) { ep_pid = qpid[ci.pbase + tid / OUTC]; ep_nw = normw1[ci.T * OUTC + tid % OUTC]; }
        }
        // main loop, specialized on the number of 8-token groups that hold valid tokens
        auto mainloop = [&](auto ngr_c) {
          constexpr int NGR = decltype(ngr_c)::value;
          // independent accumulator sets (A register i -> set i*NS/4): shorter dependent mma chains
          constexpr int NS = (NT == 32 && MODE == 1) ? 2 : ((NGR == 1) ? ((NT == 8 && MODE == 1) ? 4 : 2) : ((NGR == 2 || (NGR == 3 && NT == 32)) ? 2 : 1));
          if constexpr ((NT == 64 || (NT == 32 && S == 2)) && WM == 8 && WK == 1 && NGR >= (NT == 32 ? 2 : 3)) {
            float (&d)[NGR][4] = *reinterpret_cast<float (*)[NGR][4]>(&acc[0][0]);
            static_assert(NGR < 0 || (S == 2 && NSTG % 2 == 0), "slot = stage parity");
            uint32_t ph_h = (uint32_t)(j / S) & 1u;  // both stages of an s2 iteration share the ring phase
            for (int s2 = 0; s2 < NSTG; s2 += 2, ph_h ^= 1u)
    #pragma unroll
            for (int u = 0; u < 2; ++u, ++j) {
              const int slot = u;  // every item spans an even number of stages, so items start on slot 0
              mbar_wait(bar0 + 8 * slot, ph_h);
              const uint8_t* sp = smem + slot * ST;
              const int s = s2 + u;
              const uint64_t dbase = WG_DESC_HI | (uint64_t)(((sbase + slot * ST + WBS) >> 4) & 0x3FFFu);
              constexpr int PB = (MODE == 2) ? 2 : 1;
              uint32_t sa0 = 0u, sb0 = 0u, cwo = 0u, cws = 0u, cb = 0u;
    #pragma unroll
              for (int st0 = 0; st0 < STEPS; st0 += PB) {
                uint32_t a[PB][4][4];
    #pragma unroll
                for (int p = 0; p < PB; ++p) {
                  const int st = st0 + p;
                  const uint4 q = *reinterpret_cast<const uint4*>(sp + st * SUB + q_off);
                  if constexpr (CMP) {
                    if ((st & 3) == 0) {
                      cwo = *reinterpret_cast<const uint32_t*>(sp + c_off + (st >> 2) * 176);
                      cws = *reinterpret_cast<const uint32_t*>(sp + c_off2 + (st >> 2) * 176);
                      if (st == 0) cb = *reinterpret_cast<const uint32_t*>(sp + c_offb);
                      sa0 = c5_s0(cwo, k16, cb); sb0 = c5_s1(cwo, cb);
                    } else if ((st & 3) == 2) {
                      sa0 = c5_s2(cwo, cb); sb0 = c5_r(cws, c_rot, c_one, cb);
                    }
                  } else if ((st & 1) == 0) {
                    const uint32_t scw = *reinterpret_cast<const uint32_t*>(sp + st * SUB + s_off1);
                    sa0 = and_or(scw, c7); sb0 = and_or(__funnelshift_l(scw, scw, 8), c7);
                  }
                  dequant_word<true>(q.x, sa0, sb0, a[p][0]);
                  dequant_word<true>(q.y, sa0, sb0, a[p][1]);
                  dequant_word<true>(q.z, sa0, sb0, a[p][2]);
                  dequant_word<true>(q.w, sa0, sb0, a[p][3]);
                }
                const int ain = (s | st0) != 0;
                wg_fence();
    #pragma unroll
                for (int p = 0; p < PB; ++p)
    #pragma unroll
                  for (int i = 0; i < 4; ++i) wgmma_rs<NGR>(d, a[p][i], dbase + (uint64_t)((st0 + p) * 64 + i * 2), (p | i) ? 1 : ain);
                wg_commit();
                wg_wait<0>();
              }
              __syncwarp();
              if (lane == 0) mbar_arrive(bar0 + 8 * (S + slot));
            }
            return;
          }
          float ax[NS][NGR][4];
    #pragma unroll
          for (int u = 0; u < NS; ++u)
    #pragma unroll
            for (int i = 0; i < NGR; ++i) { ax[u][i][0] = ax[u][i][1] = ax[u][i][2] = ax[u][i][3] = 0.f; }
          int slot_i = j % S;
          uint32_t ph_i = (uint32_t)(j / S) & 1u;
          constexpr bool LU = (S == 2 && NSTG % 2 == 0 && !OV);
          uint32_t ph_l = ph_i;  // LU: both stages of an s2 iteration share the ring phase
          for (int s2 = 0; s2 < NSTG; s2 += (LU ? 2 : 1), ph_l ^= (LU ? 1u : 0u))
    #pragma unroll
          for (int u = 0; u < (LU ? 2 : 1); ++u, ++j) {
            const int slot = LU ? u : (OV ? slot_i : j % S);
            mbar_wait(bar0 + 8 * slot, LU ? ph_l : (OV ? ph_i : ((j / S) & 1)));
            const uint8_t* sp = smem + slot * ST;
            const uint32_t xs = sbase + slot * ST + x_off;
            uint32_t sa0 = 0u, sb0 = 0u, cwo = 0u, cws = 0u, cb = 0u;
    #pragma unroll
            for (int st = 0; st < STEPS; ++st) {
              const uint4 q = *reinterpret_cast<const uint4*>(sp + st * SUB + q_off);
              if constexpr (CMP) {
                if ((st & 3) == 0) {
                  cwo = *reinterpret_cast<const uint32_t*>(sp + c_off + (st >> 2) * 176);
                  cws = *reinterpret_cast<const uint32_t*>(sp + c_off2 + (st >> 2) * 176);
                  if (st == 0) cb = *reinterpret_cast<const uint32_t*>(sp + c_offb);
                  sa0 = c5_s0(cwo, k16, cb); sb0 = c5_s1(cwo, cb);
                } else if ((st & 3) == 2) {
                  sa0 = c5_s2(cwo, cb); sb0 = c5_r(cws, c_rot, c_one, cb);
                }
              } else if ((st & 1) == 0) {
                const uint32_t scw = *reinterpret_cast<const uint32_t*>(sp + st * SUB + s_off1);
                if constexpr (WM == 8 || NT == 8) {  // rotated scale word layout (see _place_scales)
                  sa0 = and_or(scw, c7); sb0 = and_or(__funnelshift_l(scw, scw, 8), c7);
                } else {
                  sa0 = scale_lo_r(scw, k16); sb0 = scale_hi_p(scw, k16);
                }
              }
              uint32_t a[4][4];
              dequant_word<true>(q.x, sa0, sb0, a[0]);
              dequant_word<true>(q.y, sa0, sb0, a[1]);
              dequant_word<true>(q.z, sa0, sb0, a[2]);
              dequant_word<true>(q.w, sa0, sb0, a[3]);
              const uint32_t xst = xs + st * WK * (CAN ? 1024 : 128);
              // two k-halves: B fragments of all token groups for one half, then its mmas
    #pragma unroll
              if constexpr (NGR <= 4) {
    #pragma unroll
              for (int hf = 0; hf < 2; ++hf) {
                uint32_t b[NGR][4];
    #pragma unroll
                for (int ng = 0; ng < NGR; ++ng)
                  ldsm_x4(xst + ng * 8 * XROWB + (hf ? x_off2 : 0u), b[ng][0], b[ng][1], b[ng][2], b[ng][3]);
    #pragma unroll
                for (int i = 2 * hf; i < 2 * hf + 2; ++i)
    #pragma unroll
                  for (int ng = 0; ng < NGR; ++ng)
                    mma_bf16(ax[i * NS / 4][ng], a[i], b[ng][(i & 1) * 2], b[ng][(i & 1) * 2 + 1]);
              }
              } else {
    #pragma unroll
              for (int hf = 0; hf < 2; ++hf) {
                constexpr int GC = (NGR > 4) ? (NGR + 1) / 2 : NGR;  // token groups per B-fragment batch
    #pragma unroll
                for (int g0 = 0; g0 < NGR; g0 += GC) {
                  uint32_t b[GC][4];
    #pragma unroll
                  for (int u = 0; u < GC; ++u)
                    if (g0 + u < NGR)
                      ldsm_x4(xst + (g0 + u) * 8 * XROWB + (hf ? x_off2 : 0u), b[u][0], b[u][1], b[u][2], b[u][3]);
    #pragma unroll
                  for (int i = 2 * hf; i < 2 * hf + 2; ++i)
    #pragma unroll
                    for (int u = 0; u < GC; ++u)
                      if (g0 + u < NGR)
                        mma_bf16(ax[i * NS / 4][g0 + u], a[i], b[u][(i & 1) * 2], b[u][(i & 1) * 2 + 1]);
                }
              }
              }
            }
            __syncwarp();
            if (lane == 0) mbar_arrive(bar0 + 8 * (S + slot));
            if constexpr (OV) { if (++slot_i == S) { slot_i = 0; ph_i ^= 1u; } }
          }
    #pragma unroll
          for (int ng = 0; ng < NGR; ++ng)
    #pragma unroll
            for (int i = 0; i < 4; ++i) {
              float v = ax[0][ng][i];
    #pragma unroll
              for (int u = 1; u < NS; ++u) v += ax[u][ng][i];
              acc[ng][i] = v;
            }
        };
        auto mainloop_pair = [&](auto ngr_c) {
          constexpr int NGR = decltype(ngr_c)::value;
          if constexpr (MT2K) {
            float ax[NGR][4], bx[NGR][4];
    #pragma unroll
            for (int u = 0; u < NGR; ++u)
    #pragma unroll
              for (int i = 0; i < 4; ++i) { ax[u][i] = 0.f; bx[u][i] = 0.f; }
            uint32_t ph_l = (uint32_t)(j / S) & 1u;
            for (int s2 = 0; s2 < NSTG; s2 += 2, ph_l ^= 1u)
    #pragma unroll
            for (int u = 0; u < 2; ++u, ++j) {
              const int slot = u;
              mbar_wait(bar0 + 8 * slot, ph_l);
              const uint8_t* sp = smem + slot * ST;
              const uint8_t* sq = sp + WBS;
              const uint32_t xs = sbase + slot * ST + x_off;
              uint32_t sa0 = 0u, sb0 = 0u, sa1 = 0u, sb1 = 0u, cwo = 0u, cws = 0u, cb = 0u, cwo1 = 0u, cws1 = 0u, cb1 = 0u;
    #pragma unroll
              for (int st = 0; st < STEPS; ++st) {
                const uint4 q = *reinterpret_cast<const uint4*>(sp + st * SUB + q_off);
                const uint4 q1 = *reinterpret_cast<const uint4*>(sq + st * SUB + q_off);
                if constexpr (CMP) {
                  if ((st & 3) == 0) {
                    cwo = *reinterpret_cast<const uint32_t*>(sp + c_off + (st >> 2) * 176);
                    cws = *reinterpret_cast<const uint32_t*>(sp + c_off2 + (st >> 2) * 176);
                    cwo1 = *reinterpret_cast<const uint32_t*>(sq + c_off + (st >> 2) * 176);
                    cws1 = *reinterpret_cast<const uint32_t*>(sq + c_off2 + (st >> 2) * 176);
                    if (st == 0) { cb = *reinterpret_cast<const uint32_t*>(sp + c_offb); cb1 = *reinterpret_cast<const uint32_t*>(sq + c_offb); }
                    sa0 = c5_s0(cwo, k16, cb); sb0 = c5_s1(cwo, cb);
                    sa1 = c5_s0(cwo1, k16, cb1); sb1 = c5_s1(cwo1, cb1);
                  } else if ((st & 3) == 2) {
                    sa0 = c5_s2(cwo, cb); sb0 = c5_r(cws, c_rot, c_one, cb);
                    sa1 = c5_s2(cwo1, cb1); sb1 = c5_r(cws1, c_rot, c_one, cb1);
                  }
                } else if ((st & 1) == 0) {
                  const uint32_t scw = *reinterpret_cast<const uint32_t*>(sp + st * SUB + s_off1);
                  const uint32_t scw1 = *reinterpret_cast<const uint32_t*>(sq + st * SUB + s_off1);
                  sa0 = and_or(scw, c7); sb0 = and_or(__funnelshift_l(scw, scw, 8), c7);
                  sa1 = and_or(scw1, c7); sb1 = and_or(__funnelshift_l(scw1, scw1, 8), c7);
                }
                const uint32_t xst = xs + st * 1024;
                uint32_t b[NGR][2][4];
    #pragma unroll
                for (int ng = 0; ng < NGR; ++ng) {
                  ldsm_x4(xst + ng * 8 * XROWB, b[ng][0][0], b[ng][0][1], b[ng][0][2], b[ng][0][3]);
                  ldsm_x4(xst + ng * 8 * XROWB + x_off2, b[ng][1][0], b[ng][1][1], b[ng][1][2], b[ng][1][3]);
                }
                uint32_t a[4][4];
                dequant_word<true>(q.x, sa0, sb0, a[0]);
                dequant_word<true>(q.y, sa0, sb0, a[1]);
                dequant_word<true>(q.z, sa0, sb0, a[2]);
                dequant_word<true>(q.w, sa0, sb0, a[3]);
    #pragma unroll
                for (int i = 0; i < 4; ++i)
    #pragma unroll
                  for (int ng = 0; ng < NGR; ++ng) mma_bf16(ax[ng], a[i], b[ng][i >> 1][(i & 1) * 2], b[ng][i >> 1][(i & 1) * 2 + 1]);
                dequant_word<true>(q1.x, sa1, sb1, a[0]);
                dequant_word<true>(q1.y, sa1, sb1, a[1]);
                dequant_word<true>(q1.z, sa1, sb1, a[2]);
                dequant_word<true>(q1.w, sa1, sb1, a[3]);
    #pragma unroll
                for (int i = 0; i < 4; ++i)
    #pragma unroll
                  for (int ng = 0; ng < NGR; ++ng) mma_bf16(bx[ng], a[i], b[ng][i >> 1][(i & 1) * 2], b[ng][i >> 1][(i & 1) * 2 + 1]);
              }
              __syncwarp();
              if (lane == 0) mbar_arrive(bar0 + 8 * (S + slot));
            }
    #pragma unroll
            for (int ng = 0; ng < NGR; ++ng)
    #pragma unroll
              for (int i = 0; i < 4; ++i) { acc[ng][i] = ax[ng][i]; acc2[ng][i] = bx[ng][i]; }
          }
        };
        [[maybe_unused]] int pf_pid = 0; [[maybe_unused]] float pf_nw = 0.f;
        if constexpr (GV && MODE == 2) if (warp == 0) { pf_pid = qpid[ci.pbase]; pf_nw = normw1[ci.T * OUTC + lane]; }
        if constexpr (GV) {
          float gacc = 0.f;
          const int key = ci.pbase & 7;
          uint32_t xo2[4];
          if constexpr (MODE == 2) {
    #pragma unroll
            for (int k = 0; k < 4; ++k) xo2[k] = (uint32_t)(((warp * 4 + k) ^ key) << 4);
          }
          int slot_i = j % S;
          uint32_t ph_i = (uint32_t)(j / S) & 1u;
          uint32_t gw = 0u, gs = 0u, gc = 0u;
          auto gvst = [&](auto pre_c, int s) {
            constexpr bool PRE = decltype(pre_c)::value;
            const int slot = slot_i;
            mbar_wait(bar0 + 8 * slot, ph_i);
            if constexpr (PDQ) if (pdv && s == 1) mbar_wait(smem_u32(wbars) + 8, 0);
            const uint8_t* sp = smem + slot * ST;
    #pragma unroll
            for (int st = 0; st < STEPS; ++st) {
              uint4 q = make_uint4(0u, 0u, 0u, 0u);
              if (!(PRE && st < NPD)) q = *reinterpret_cast<const uint4*>(sp + st * SUB + q_off);
              uint32_t sc = 0u;
              if constexpr (GVC) {
                if (st == 0) {
                  gw = *reinterpret_cast<const uint32_t*>(sp + c_off);
                  gs = *reinterpret_cast<const uint32_t*>(sp + c_off2) >> c_gsh;
                  gc = *reinterpret_cast<const uint32_t*>(sp + c_offb);
                }
              } else {
                sc = *reinterpret_cast<const uint16_t*>(sp + st * SUB + 4096 + warp * 64 + lane * 2);
              }
              const int c0 = (st * NCW + warp) * 4;
              const uint8_t* xp = sp + WB;
              uint4 x0;
              if constexpr (MODE == 2) x0 = *reinterpret_cast<const uint4*>(xp + st * (NCW * 64) + xo2[0]);
              else x0 = *reinterpret_cast<const uint4*>(NP1 ? (smem + WB + ((s * (KS / 8) + c0 + 0) << 4)) : (xp + (((c0 + 0) ^ key) << 4)));
              uint4 x1;
              if constexpr (MODE == 2) x1 = *reinterpret_cast<const uint4*>(xp + st * (NCW * 64) + xo2[1]);
              else x1 = *reinterpret_cast<const uint4*>(NP1 ? (smem + WB + ((s * (KS / 8) + c0 + 1) << 4)) : (xp + (((c0 + 1) ^ key) << 4)));
              uint4 x2;
              if constexpr (MODE == 2) x2 = *reinterpret_cast<const uint4*>(xp + st * (NCW * 64) + xo2[2]);
              else x2 = *reinterpret_cast<const uint4*>(NP1 ? (smem + WB + ((s * (KS / 8) + c0 + 2) << 4)) : (xp + (((c0 + 2) ^ key) << 4)));
              uint4 x3;
              if constexpr (MODE == 2) x3 = *reinterpret_cast<const uint4*>(xp + st * (NCW * 64) + xo2[3]);
              else x3 = *reinterpret_cast<const uint4*>(NP1 ? (smem + WB + ((s * (KS / 8) + c0 + 3) << 4)) : (xp + (((c0 + 3) ^ key) << 4)));
              uint32_t hA = 0u, hB = 0u;
              if constexpr (PRE) { if (st < NPD) { gv_fma(pd[st < NPD ? st : 0][0], x0, hA); gv_fma(pd[st < NPD ? st : 0][1], x1, hA); gv_fma(pd[st < NPD ? st : 0][2], x2, hB); gv_fma(pd[st < NPD ? st : 0][3], x3, hB); }
                else { gv_word(q.x, x0, hA); gv_word(q.y, x1, hA); gv_word(q.z, x2, hB); gv_word(q.w, x3, hB); } }
              else { gv_word(q.x, x0, hA); gv_word(q.y, x1, hA); gv_word(q.z, x2, hB); gv_word(q.w, x3, hB); }
              float sA, sB;
              if constexpr (GVC) {
                if (st == 0) { sA = g5<0>(gw, gc); sB = g5<5>(gw, gc); }
                else if (st == 1) { sA = g5<10>(gw, gc); sB = g5<15>(gw, gc); }
                else if (st == 2) { sA = g5<20>(gw, gc); sB = g5<25>(gw, gc); }
                else { sA = g5<0>(gs, gc); sB = g5<5>(gs, gc); }
              } else {
                sA = __uint_as_float(((sc & 0xFFu) << 20) + 0x49000000u);
                sB = __uint_as_float(((sc & 0xFF00u) << 12) + 0x49000000u);
              }
              float lo, hi;
              if constexpr (MODE == 2) {
                uint32_t h; asm("add.rn.bf16x2 %0, %1, %2;\n" : "=r"(h) : "r"(hA), "r"(hB));
                lo = __uint_as_float(h << 16); hi = __uint_as_float(h & 0xFFFF0000u);
              } else {
                lo = __uint_as_float(hA << 16) + __uint_as_float(hB << 16);
                hi = __uint_as_float(hA & 0xFFFF0000u) + __uint_as_float(hB & 0xFFFF0000u);
              }
              gacc = fmaf(lo, sA, fmaf(hi, sB, gacc));
            }
            __syncwarp();
            if (lane == 0) mbar_arrive(bar0 + 8 * (S + slot));
            if (++slot_i == S) { slot_i = 0; ph_i ^= 1u; }
          };
          int s0 = 0;
          if constexpr (PDQ) if (pdv) { gvst(std::true_type{}, 0); ++j; s0 = 1; }
          for (int s = s0; s < NSTG; ++s, ++j) gvst(std::false_type{}, s);
          pdv = false;
          red[warp * 32 + lane] = gacc;
        } else if constexpr (NG <= 4) {
          switch (ngr) {
            case 1: mainloop(std::integral_constant<int, 1>{}); break;
            case 2: if constexpr (NG >= 2) mainloop(std::integral_constant<int, 2>{}); break;
            case 3: if constexpr (NG >= 3) mainloop(std::integral_constant<int, 3>{}); break;
            default: if constexpr (NG >= 4) mainloop(std::integral_constant<int, NG>{}); break;
          }
        } else {
          switch (ngr) {
            case 1: if (MT2K && prq) { mainloop_pair(std::integral_constant<int, 1>{}); break; } mainloop(std::integral_constant<int, 1>{}); break;
            case 2: if (MT2K && prq) { mainloop_pair(std::integral_constant<int, 2>{}); break; } mainloop(std::integral_constant<int, 2>{}); break;
            case 3: mainloop(std::integral_constant<int, 3>{}); break;
            case 4: if constexpr (NG >= 4) mainloop(std::integral_constant<int, 4>{}); break;
            case 5: if constexpr (NG >= 5) mainloop(std::integral_constant<int, 5>{}); break;
            case 6: if constexpr (NG >= 6) mainloop(std::integral_constant<int, 6>{}); break;
            case 7: if constexpr (NG >= 7) mainloop(std::integral_constant<int, 7>{}); break;
            default: mainloop(std::integral_constant<int, NG>{}); break;
          }
        }
        if constexpr (!(NT >= 16 || (MODE == 2 && (XF & 1)))) { asm volatile("" : "+f"(scl)); scl *= 4194304.f; }
        if constexpr (GV) {
          consumer_bar();
          const float gsr = scl * (1.f / 4194304.f);
          if constexpr (MODE == 1) {
            if (tid < OUTC) {
              const int jr = tid, gr = (jr >> 3) * 16 + (jr & 7);
              float gt = 0.f, up = 0.f;
    #pragma unroll
              for (int w = 0; w < NCW; ++w) { gt += red[w * 32 + gr]; up += red[w * 32 + gr + 8]; }
              gt *= gsr; up *= gsr;
              const float v = __fdividef(gt, 1.f + __expf(-gt)) * up;
              out_inter[act_index<KSO, CAN>(ci.pbase, kperm(ci.T * OUTC + jr), PST)] = __float2bfloat16(v * 0x1p100f);
            }
          } else {
            if (warp == 0) {
              float y = 0.f;
    #pragma unroll
              for (int w = 0; w < NCW; ++w) y += red[w * 32 + lane];
              y *= gsr;
              const int col = ci.T * OUTC + lane;
              asm volatile("" : "+r"(pf_pid), "+f"(pf_nw));
              const int pid = pf_pid;
              out_y[(size_t)pid * KDIM + col] = __float2bfloat16(y);
              const float z = y * pf_nw;
              float v2 = z * z;
    #pragma unroll
              for (int o = 16; o > 0; o >>= 1) v2 += __shfl_xor_sync(0xffffffffu, v2, o);
              if (lane == 0) atomicAdd(&ssq[pid], v2);
            }
          }
          consumer_bar();
        } else if constexpr (WK == 1) {
         for (int pt = 0; pt <= prq; ++pt) {
          if (MT2K && pt) {
            ci.T += 1;
    #pragma unroll
            for (int i = 0; i < 4; ++i) { acc[0][i] = acc2[0][i]; acc[1][i] = acc2[1][i]; acc[2][i] = acc2[2][i]; }
            if constexpr (MODE == 2 && NT != 32) { const int r0 = ci.T * ROWS + mt * 16 + g; nw0 = normw1[r0]; nw1 = normw1[r0 + 8]; }
          }
          // ---- epilogue straight from registers: rows g / g+8 of this warp's m-tile
          [[maybe_unused]] __nv_bfloat16* iab = nullptr;
          if constexpr (MODE == 1)
            iab = out_inter + act_index<KSO, CAN>(ci.pbase + 2 * t4 + (g & 1), ci.T * OUTC + mt * 8 + (g & ~1), PST);
    #pragma unroll
          for (int ng = 0; ng < NG; ++ng) {
            if (ng < ngr) {
              const int n0 = ng * 8 + 2 * t4;
              const bool v0 = n0 < ci.cnt, v1 = n0 + 1 < ci.cnt;
              const int q0 = ci.pbase + n0;
              if constexpr (MODE == 1) {
                float sc0 = scl, sc1 = scl;
                if constexpr (NT == 16) if (npg != nullptr) { sc0 *= s_xrn[nitem & 1][n0]; sc1 *= s_xrn[nitem & 1][n0 + 1]; }
                const float g0 = acc[ng][0] * sc0, g1 = acc[ng][1] * sc1;
                const float u0 = acc[ng][2] * sc0, u1 = acc[ng][3] * sc1;
                float t0, t1;
                asm("tanh.approx.f32 %0, %1;" : "=f"(t0) : "f"(0.5f * g0));
                asm("tanh.approx.f32 %0, %1;" : "=f"(t1) : "f"(0.5f * g1));
                const float h0 = fmaf(0.5f * g0, t0, 0.5f * g0) * u0, h1 = fmaf(0.5f * g1, t1, 0.5f * g1) * u1;
                const bool od = (g & 1) != 0;
                const float rcv = __shfl_xor_sync(0xffffffffu, od ? h0 : h1, 4);
                const float lo = od ? rcv : h0, hi = od ? h1 : rcv;
                if (od ? v1 : v0)
                  *reinterpret_cast<__nv_bfloat162*>(iab + (size_t)ng * 8 * KSO) = __floats2bfloat162_rn(lo, hi);
              } else {
                const int p0 = v0 ? qpid[q0] : 0;
                const int p1 = v1 ? qpid[q0 + 1] : 0;
                const int r0 = ci.T * ROWS + mt * 16 + g;
                const float y00 = acc[ng][0] * scl, y01 = acc[ng][1] * scl;
                const float y10 = acc[ng][2] * scl, y11 = acc[ng][3] * scl;
                {
                  const bool od = (g & 1) != 0;
                  const float ra = __shfl_xor_sync(0xffffffffu, od ? y00 : y01, 4);
                  const float rb = __shfl_xor_sync(0xffffffffu, od ? y10 : y11, 4);
                  // even lane: token n0 rows (g, g+1) and (g+8, g+9); odd lane: token n0+1 rows (g-1, g), (g+7, g+8)
                  const float a0 = od ? ra : y00, a1 = od ? y01 : ra, b0 = od ? rb : y10, b1 = od ? y11 : rb;
                  if (od ? v1 : v0) {
                    __nv_bfloat16* yp = out_y + (size_t)(od ? p1 : p0) * KDIM + (r0 & ~1);
                    *reinterpret_cast<__nv_bfloat162*>(yp) = __floats2bfloat162_rn(a0, a1);
                    *reinterpret_cast<__nv_bfloat162*>(yp + 8) = __floats2bfloat162_rn(b0, b1);
                  }
                }
                const float w0 = (NT == 32) ? normw1[ci.T * ROWS + mt * 16 + g] : nw0;
                const float w1 = (NT == 32) ? normw1[ci.T * ROWS + mt * 16 + g + 8] : nw1;
                float q0 = y00 * y00 * w0 * w0 + y10 * y10 * w1 * w1;
                float q1 = y01 * y01 * w0 * w0 + y11 * y11 * w1 * w1;
                {  // even g lanes reduce token n0, odd g lanes token n0+1 (one exchange, then two)
                  const bool odq = (g & 1) != 0;
                  float kq = odq ? q1 : q0;
                  kq += __shfl_xor_sync(0xffffffffu, odq ? q0 : q1, 4);
                  kq += __shfl_xor_sync(0xffffffffu, kq, 8);
                  kq += __shfl_xor_sync(0xffffffffu, kq, 16);
                  if (g < 2 && (odq ? v1 : v0)) atomicAdd(&ssq[odq ? p1 : p0], kq);
                }
              }
            }
          }
         }
        } else {
          // ---- epilogue: cross-warp (K-split) reduction through shared memory
    #pragma unroll
          for (int ng = 0; ng < NG; ++ng) {
            if (ng < ngr) {
              const int r = mt * 16 + g, n = ng * 8 + 2 * t4;
              float* base = red + kw * ROWS * NTP;
              base[r * NTP + n] = acc[ng][0];
              base[r * NTP + n + 1] = acc[ng][1];
              base[(r + 8) * NTP + n] = acc[ng][2];
              base[(r + 8) * NTP + n + 1] = acc[ng][3];
            }
          }
          consumer_bar();
          if constexpr (MODE == 1) {
            for (int idx = tid; idx < ci.cnt * OUTC; idx += NTHR) {
              const int n = idx / OUTC, jr = idx % OUTC;
              const int gr = (jr >> 3) * 16 + (jr & 7);
              float gt = 0.f, up = 0.f;
    #pragma unroll
              for (int kk = 0; kk < WK; ++kk) {
                gt += red[(kk * ROWS + gr) * NTP + n];
                up += red[(kk * ROWS + gr + 8) * NTP + n];
              }
              gt *= scl; up *= scl;
              const float v = gt / (1.f + __expf(-gt)) * up;
              out_inter[act_index<KSO, CAN>(ci.pbase + n, kperm4<KSO, WKO>(ci.T * OUTC + jr), PST)] = __float2bfloat16(v);
            }
          } else {
            static_assert(OUTC % 32 == 0, "warp per token row segment");
            for (int idx = tid; idx < ci.cnt * OUTC; idx += NTHR) {
              const int n = idx / OUTC, jr = idx % OUTC;
              float y = 0.f;
    #pragma unroll
              for (int kk = 0; kk < WK; ++kk) y += red[(kk * ROWS + jr) * NTP + n];
              y *= scl;
              const int col = ci.T * OUTC + jr;
              const int pid = (idx == tid) ? ep_pid : qpid[ci.pbase + n];
              out_y[(size_t)pid * KDIM + col] = __float2bfloat16(y);
              const float z = y * ((idx == tid) ? ep_nw : normw1[col]);
              float v2 = z * z;
    #pragma unroll
              for (int o = 16; o > 0; o >>= 1) v2 += __shfl_xor_sync(0xffffffffu, v2, o);
              if (lane == 0) atomicAdd(&ssq[pid], v2);
            }
          }
          consumer_bar();
        }
        if constexpr (MODE == 1 && EARLY) {
          // the last warp done with this item publishes it (cumulative release covers all warps)
          __syncwarp();
          if (lane == 0) {
            int* c = &s_done[nitem & 1];
            if (atom_add_acqrel_cta(c, 1) == NCW - 1) {
              *c = 0;
              if constexpr (NT == 16 || NT == 64) {  // the producer thread (NT16) / publisher warp (NT64) publishes it
                s_fe[nitem & 15] = ci.e | (prq << 8);
                st_release_cta(&s_fin, nitem + 1);
              } else {
                fence_proxy_async();
                red_release(wctr + 2 + ci.e, 1);
              }
            }
          }
          __syncwarp();
          ++nitem;
        }
      }
    }

    __global__ void __launch_bounds__(512) moe_combine(
        const __nv_bfloat16* __restrict__ y, const float* __restrict__ ssq, const int* __restrict__ ids,
        const float* __restrict__ tw, const float* __restrict__ normw1, __nv_bfloat16* __restrict__ out,
        int lstart) {
      if (gridDim.x <= 32) griddep_launch();  // M <= 8 (4 CTAs per token): the unpooler GEMV prefetches early
      // routing, gate weights and the norm weight do not depend on the GEMMs: read them before the wait
      const int cs = 512 / blockDim.x;
      const int t = blockIdx.x / cs;
      const int c0 = ((blockIdx.x % cs) * blockDim.x + threadIdx.x) * 8;
      bool loc[8];
      float g[8];
    #pragma unroll
      for (int s = 0; s < 8; ++s) {
        loc[s] = (unsigned)(__ldcg(ids + t * 8 + s) - lstart) < 32u;
        g[s] = __ldcg(tw + t * 8 + s);
      }
      const float4* wp = reinterpret_cast<const float4*>(normw1 + c0);
      const float4 w0 = __ldcg(wp), w1 = __ldcg(wp + 1);
      griddep_wait();
      float acc[8];
    #pragma unroll
      for (int j = 0; j < 8; ++j) acc[j] = 0.f;
      uint4 qv[8];
      float sv[8];
    #pragma unroll
      for (int s = 0; s < 8; ++s) {  // issue every slot's loads before any use
        qv[s] = loc[s] ? __ldcg(reinterpret_cast<const uint4*>(y + (size_t)(t * 8 + s) * 4096 + c0)) : make_uint4(0u, 0u, 0u, 0u);
        sv[s] = loc[s] ? __ldcg(ssq + t * 8 + s) : 0.f;
      }
    #pragma unroll
      for (int s = 0; s < 8; ++s) {
        if (loc[s]) {
          const uint4 q = qv[s];
          const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
          const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
          const float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
          const float2 b23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
          const float4 a = make_float4(a01.x, a01.y, a23.x, a23.y), b = make_float4(b01.x, b01.y, b23.x, b23.y);
          const float cf = g[s] * rsqrtf(sv[s] * (1.f / 4096.f) + 1e-8f);
          acc[0] += cf * a.x; acc[1] += cf * a.y; acc[2] += cf * a.z; acc[3] += cf * a.w;
          acc[4] += cf * b.x; acc[5] += cf * b.y; acc[6] += cf * b.z; acc[7] += cf * b.w;
        }
      }
      acc[0] *= w0.x; acc[1] *= w0.y; acc[2] *= w0.z; acc[3] *= w0.w;
      acc[4] *= w1.x; acc[5] *= w1.y; acc[6] *= w1.z; acc[7] *= w1.w;
      uint4 o;
      __nv_bfloat162 h0 = __floats2bfloat162_rn(acc[0], acc[1]);
      __nv_bfloat162 h1 = __floats2bfloat162_rn(acc[2], acc[3]);
      __nv_bfloat162 h2 = __floats2bfloat162_rn(acc[4], acc[5]);
      __nv_bfloat162 h3 = __floats2bfloat162_rn(acc[6], acc[7]);
      o.x = *reinterpret_cast<uint32_t*>(&h0); o.y = *reinterpret_cast<uint32_t*>(&h1);
      o.z = *reinterpret_cast<uint32_t*>(&h2); o.w = *reinterpret_cast<uint32_t*>(&h3);
      *reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0) = o;
    }

    __device__ __forceinline__ void cb_acc(float* acc, const uint4 q, const float cf) {
      const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.x));
      const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.y));
      const float2 b01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.z));
      const float2 b23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q.w));
      acc[0] += cf * a01.x; acc[1] += cf * a01.y; acc[2] += cf * a23.x; acc[3] += cf * a23.y;
      acc[4] += cf * b01.x; acc[5] += cf * b01.y; acc[6] += cf * b23.x; acc[7] += cf * b23.y;
    }

    __global__ void __launch_bounds__(512) moe_combine_c(
        const __nv_bfloat16* __restrict__ y, const float* __restrict__ ssq, const int* __restrict__ ids,
        const float* __restrict__ tw, const float* __restrict__ normw1, __nv_bfloat16* __restrict__ out,
        int lstart) {
      if (gridDim.x <= 32) griddep_launch();
      const int cs = 512 / blockDim.x;
      const int t = blockIdx.x / cs;
      const int c0 = ((blockIdx.x % cs) * blockDim.x + threadIdx.x) * 8;
      const int4 i0 = __ldcg(reinterpret_cast<const int4*>(ids + t * 8));
      const int4 i1 = __ldcg(reinterpret_cast<const int4*>(ids + t * 8) + 1);
      uint32_t lm = 0;
      lm |= (uint32_t)((unsigned)(i0.x - lstart) < 32u) << 0; lm |= (uint32_t)((unsigned)(i0.y - lstart) < 32u) << 1;
      lm |= (uint32_t)((unsigned)(i0.z - lstart) < 32u) << 2; lm |= (uint32_t)((unsigned)(i0.w - lstart) < 32u) << 3;
      lm |= (uint32_t)((unsigned)(i1.x - lstart) < 32u) << 4; lm |= (uint32_t)((unsigned)(i1.y - lstart) < 32u) << 5;
      lm |= (uint32_t)((unsigned)(i1.z - lstart) < 32u) << 6; lm |= (uint32_t)((unsigned)(i1.w - lstart) < 32u) << 7;
      const float4* wp = reinterpret_cast<const float4*>(normw1 + c0);
      const float4 w0 = __ldcg(wp), w1 = __ldcg(wp + 1);
      const float4 ta = __ldcg(reinterpret_cast<const float4*>(tw + t * 8)), tb = __ldcg(reinterpret_cast<const float4*>(tw + t * 8) + 1);
      const float tg[8] = {ta.x, ta.y, ta.z, ta.w, tb.x, tb.y, tb.z, tb.w};
      griddep_wait();
      float acc[8];
    #pragma unroll
      for (int j = 0; j < 8; ++j) acc[j] = 0.f;
      while (lm) {
        int sx[4]; bool vx[4];
    #pragma unroll
        for (int u = 0; u < 4; ++u) { vx[u] = lm != 0u; sx[u] = vx[u] ? __ffs(lm) - 1 : 0; if (vx[u]) lm &= lm - 1; }
        uint4 qx[4]; float vv[4], gg[4];
    #pragma unroll
        for (int u = 0; u < 4; ++u) {
          const int p = t * 8 + sx[u];
          qx[u] = vx[u] ? __ldcg(reinterpret_cast<const uint4*>(y + (size_t)p * 4096 + c0)) : make_uint4(0u, 0u, 0u, 0u);
          vv[u] = vx[u] ? __ldcg(ssq + p) : 1.f;
          gg[u] = 0.f;
    #pragma unroll
          for (int w = 0; w < 8; ++w) if (vx[u] && sx[u] == w) gg[u] = tg[w];
        }
    #pragma unroll
        for (int u = 0; u < 4; ++u) cb_acc(acc, qx[u], gg[u] * rsqrtf(vv[u] * (1.f / 4096.f) + 1e-8f));
      }
      acc[0] *= w0.x; acc[1] *= w0.y; acc[2] *= w0.z; acc[3] *= w0.w;
      acc[4] *= w1.x; acc[5] *= w1.y; acc[6] *= w1.z; acc[7] *= w1.w;
      uint4 o;
      __nv_bfloat162 h0 = __floats2bfloat162_rn(acc[0], acc[1]);
      __nv_bfloat162 h1 = __floats2bfloat162_rn(acc[2], acc[3]);
      __nv_bfloat162 h2 = __floats2bfloat162_rn(acc[4], acc[5]);
      __nv_bfloat162 h3 = __floats2bfloat162_rn(acc[6], acc[7]);
      o.x = *reinterpret_cast<uint32_t*>(&h0); o.y = *reinterpret_cast<uint32_t*>(&h1);
      o.z = *reinterpret_cast<uint32_t*>(&h2); o.w = *reinterpret_cast<uint32_t*>(&h3);
      *reinterpret_cast<uint4*>(out + (size_t)t * 4096 + c0) = o;
    }

    template <typename... KArgs, typename... Args>
    static void launch_pdl(void (*kern)(KArgs...), dim3 grid, dim3 block, int smem, cudaStream_t stream, Args... args) {
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = grid;
      cfg.blockDim = block;
      cfg.dynamicSmemBytes = smem;
      cfg.stream = stream;
      cudaLaunchAttribute attr[1];
      attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr[0].val.programmaticStreamSerializationAllowed = 1;
      cfg.attrs = attr;
      cfg.numAttrs = 1;
      cudaLaunchKernelEx(&cfg, kern, args...);
    }

    static const float* g_np1_pg = nullptr;   // pre-expert gain for the NP1 GEMM1 (M == 1)
    template <int MODE, int WM, int WK, int NT, int S, int STEPS, int KSO, int WKO = 1, int CMPA = 0, int XF = 0>
    static void launch_gemm(const torch::Tensor& wq, const torch::Tensor& gsc,
                            const torch::Tensor& X, const torch::Tensor& ids, const torch::Tensor& qpid,
                            int M, int lstart,
                            torch::Tensor& inter, torch::Tensor& y, torch::Tensor& ssq, const torch::Tensor& normw1,
                            int* wctr, int dep_tiles, cudaStream_t stream) {
      constexpr int KS = STEPS * WK * 64;
      constexpr bool CMP = CMPA;
      constexpr int WB = CMP ? STEPS * NCW * 512 + NCW * (STEPS / 4) * 176 : STEPS * NCW * 576;
      constexpr int ST = ((NT >= 32) ? ((WB + 1023) & ~1023) : WB) + NT * KS * 2;
      constexpr int RED = (WK > 1) ? WK * WM * 16 * (NT + 1) * 4 : 0;
      const int smem = S * ST + RED + (NT >= 32 ? 1024 : 0);
      auto kern = moe_gemm<MODE, WM, WK, NT, S, STEPS, KSO, WKO, CMPA, XF>;
      static bool attr = false;
      if (!attr) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 220 * 1024);
        cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100);  // same smem carveout for every GEMM: no reconfiguration drain at the GEMM1->GEMM2 handover
        attr = true;
      }
      int dev; cudaGetDevice(&dev);
      int nsm; cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
      int occ = 1;
      constexpr int NTH = (MODE == 1 && NT == 64) ? 320 : 288;
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, NTH, smem);
      if (occ < 1) occ = 1;
      launch_pdl(kern, dim3(nsm * occ), dim3(NTH), smem, stream,
                 (const uint8_t*)wq.data_ptr(), (const float*)gsc.data_ptr<float>(),
                 (const __nv_bfloat16*)X.data_ptr(), (const int*)ids.data_ptr<int>(),
                 (const int*)qpid.data_ptr<int>(), M, lstart,
                 (__nv_bfloat16*)inter.data_ptr(), (__nv_bfloat16*)y.data_ptr(), ssq.data_ptr<float>(),
                 (const float*)normw1.data_ptr<float>(), wctr, dep_tiles, g_np1_pg);
    }

    // per-NT configuration: (WM, WK, S stages, STEPS sub-steps per stage) for GEMM1 and GEMM2
    template <int NT> struct Cfg;
    #define CFG_DEF(NT) template <> struct Cfg<NT> { static constexpr int \
        W1M = CFG##NT##_W1M, W1K = 8 / CFG##NT##_W1M, S1 = CFG##NT##_S1, T1 = CFG##NT##_T1, \
        W2M = CFG##NT##_W2M, W2K = 8 / CFG##NT##_W2M, S2 = CFG##NT##_S2, T2 = CFG##NT##_T2; };
    CFG_DEF(8)
    CFG_DEF(16)
    CFG_DEF(32)
    CFG_DEF(64)

    // XS: route-id part of moe_prep (pair map, zeroed ssq and work counters); one warp, ids local (lstart 0)
    __global__ void __launch_bounds__(32) moe_idsprep_k(const int* __restrict__ ids, int* __restrict__ qpid,
                                                       float* __restrict__ ssq, int* __restrict__ wctr, int M) {
      __shared__ int cnt[32], off[32], run[32];
      const int lane = threadIdx.x, R = M * 8;
      cnt[lane] = 0; run[lane] = 0;
      __syncwarp();
      for (int i = lane; i < R; i += 32) { const int e = ids[i]; if ((unsigned)e < 32u) atomicAdd(&cnt[e], 1); }
      __syncwarp();
      int v = cnt[lane];
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int u = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += u; }
      off[lane] = v - cnt[lane];
      __syncwarp();
      for (int b = 0; b < R; b += 32) {
        const int i = b + lane;
        const int e = (i < R) ? ids[i] : -1;
        const bool ok = (unsigned)e < 32u;
        const unsigned mm = __match_any_sync(0xffffffffu, ok ? e : 32 + lane);
        const int rank = __popc(mm & ((1u << lane) - 1u));
        if (ok) qpid[off[e] + run[e] + rank] = i;
        __syncwarp();
        if (ok && rank == 0) run[e] += __popc(mm);
        __syncwarp();
      }
      for (int i = lane; i < R; i += 32) ssq[i] = 0.f;
      for (int i = lane; i < 34; i += 32) wctr[i] = 0;
    }

    void moe_idsprep(torch::Tensor ids, torch::Tensor qpid, torch::Tensor ssq, torch::Tensor wctr) {
      moe_idsprep_k<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>(ids.data_ptr<int>(), qpid.data_ptr<int>(),
                                                                   ssq.data_ptr<float>(), wctr.data_ptr<int>(), (int)ids.size(0));
    }

    static torch::Tensor g_xq, g_xw, g_xn;   // XS: caller-provided pair map / work counters / row sums of squares
    static bool g_xs = false;
    static const float* g_pgain = nullptr;   // pre-expert norm gain for moe_prep (set per call by moe_forward)
    template <int NT, int S2X = 0, int S1X = 0, int CM = 0, int NT2 = 0>  // S2X: GEMM2 ring depth override (M == 1 path)
    static void run_nt(const torch::Tensor& x, const torch::Tensor& ids, const torch::Tensor& tw,
                       const torch::Tensor& w13q, const torch::Tensor& gs13,
                       const torch::Tensor& w2q, const torch::Tensor& gs2,
                       const torch::Tensor& normw1, torch::Tensor& xs, torch::Tensor& inter, torch::Tensor& y,
                       torch::Tensor& ssq, torch::Tensor& out, int lstart) {
      using C = Cfg<NT>;
      constexpr int KS1 = C::T1 * C::W1K * 64, KS2 = C::T2 * C::W2K * 64;
      const int M = x.size(0);
      cudaStream_t stream = at::cuda::getCurrentCUDAStream();
      const bool XSM = (NT == 16 && NT2 == 8) && g_xs;
      auto qpid = XSM ? g_xq : torch::empty({(int64_t)M * 8 + (NT >= 32 ? 224 : 0)}, ids.options());
      auto wctr = XSM ? g_xw : torch::empty({34}, ids.options());
      constexpr bool NP1 = NT == 8 && S1X == 3 && S2X == 3;
      g_np1_pg = XSM ? g_xn.data_ptr<float>() : (NP1 ? g_pgain : nullptr);
      if constexpr (NT >= 32) cudaFuncSetAttribute(moe_prep<KS1, NT >= 32, C::W1K>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);  // avoid an L1/smem reconfiguration drain before GEMM1
      if (!NP1 && !XSM) launch_pdl(moe_prep<KS1, NT >= 32, C::W1K>, dim3(M), dim3(128), 0, stream, (const __nv_bfloat16*)x.data_ptr(), (const int*)ids.data_ptr<int>(),
                                           (__nv_bfloat16*)xs.data_ptr(), qpid.data_ptr<int>(), ssq.data_ptr<float>(),
                                           wctr.data_ptr<int>(), M, lstart, g_pgain);
      launch_gemm<1, C::W1M, C::W1K, NT, (S1X ? S1X : C::S1), C::T1, KS2, C::W2K, (CM ? 1 : 0)>(w13q, gs13, (NP1 || XSM) ? x : xs, ids, qpid, M, lstart, inter, y, ssq, normw1,
                                                            wctr.data_ptr<int>(), 0, stream);
      if constexpr (NT2 != 0) {
        using C2 = Cfg<(NT2 ? NT2 : NT)>;
        static_assert(C2::T2 * C2::W2K == C::T2 * C::W2K, "same GEMM2 stage K");
        launch_gemm<2, C2::W2M, C2::W2K, (NT2 ? NT2 : NT), C2::S2, C2::T2, KS2, 1, ((NT2 >= 64) ? 0 : (CM == 1 ? 1 : 0)), ((NT2 < 16) ? 1 : 0)>(w2q, gs2, inter, ids, qpid, M, lstart, inter, y, ssq, normw1,
                                                            wctr.data_ptr<int>() + 1, (4096 / (C::W1M * 8)) | (NT << 16), stream);
      } else {
      launch_gemm<2, C::W2M, C::W2K, NT, (S2X ? S2X : C::S2), C::T2, KS2, 1, (CM == 1 ? 1 : 0)>(w2q, gs2, inter, ids, qpid, M, lstart, inter, y, ssq, normw1,
                                                            wctr.data_ptr<int>() + 1, 4096 / (C::W1M * 8), stream);
      }
      const int ccs = (M <= 32) ? 4 : 8;
      launch_pdl((M > 128) ? moe_combine_c : moe_combine, dim3(M * ccs), dim3(512 / ccs), 0, stream,
                 (const __nv_bfloat16*)y.data_ptr(), (const float*)ssq.data_ptr<float>(), (const int*)ids.data_ptr<int>(),
                 (const float*)tw.data_ptr<float>(), (const float*)normw1.data_ptr<float>(),
                 (__nv_bfloat16*)out.data_ptr(), lstart);
    }

    torch::Tensor moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw,
                              torch::Tensor w13q, torch::Tensor gs13,
                              torch::Tensor w2q, torch::Tensor gs2,
                              torch::Tensor normw1, int64_t nt, int64_t lstart, int64_t cmp, torch::Tensor pgain,
                              torch::Tensor xq, torch::Tensor xssq, torch::Tensor xw, torch::Tensor xn) {
      const int M = x.size(0);
      g_pgain = pgain.numel() ? pgain.data_ptr<float>() : nullptr;
      g_xs = xq.numel() > 0 && nt == 1608 && lstart == 0;
      g_xq = g_xs ? xq : torch::Tensor();
      g_xw = g_xs ? xw : torch::Tensor();
      g_xn = g_xs ? xn : torch::Tensor();
      auto opts = x.options();
      const int64_t PR = (int64_t)M * 8 + (nt >= 32 ? 224 : 0);  // padded pair rows (NT48 canonical layout)
      auto xs = torch::empty({PR, 4096}, opts);
      auto inter = torch::empty({PR, 4096}, opts);
      auto y = torch::empty({(int64_t)M * 8, 4096}, opts.dtype(torch::kBFloat16));
      auto ssq = g_xs ? xssq : torch::empty({(int64_t)M * 8}, opts.dtype(torch::kFloat32));
      auto out = torch::empty({(int64_t)M, 4096}, opts);
      if (nt == 1 && !cmp) run_nt<8, 3, 3>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
      else if (nt == 1 && cmp) run_nt<8, 3, 3, 1>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
      else if (nt == 8 && cmp) run_nt<8, 0, 0, 1>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
      else if (nt == 16 && cmp) run_nt<16, 0, 0, 1>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
      else if (nt == 8) run_nt<8>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
      else if (nt == 16) run_nt<16>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
      else if (nt == 1608 && cmp) run_nt<16, 0, 0, 1, 8>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
      else if (nt == 1608) run_nt<16, 0, 0, 0, 8>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
      else if (nt == 3264 && cmp) run_nt<32, 0, 0, 1, 64>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
      else if (nt == 3264) run_nt<32, 0, 0, 0, 64>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
      else if (nt == 64 && cmp) run_nt<64, 0, 0, 2>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
      else if (cmp && nt == 32) run_nt<32, 0, 0, 1>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
      else if (nt == 64) run_nt<64>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
      else run_nt<32>(x, ids, tw, w13q, gs13, w2q, gs2, normw1, xs, inter, y, ssq, out, (int)lstart);
      g_xs = false; g_xq = torch::Tensor(); g_xw = torch::Tensor(); g_xn = torch::Tensor();
      return out;
    }
    """

    CPP_SRC = r"""
    torch::Tensor moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor tw,
                              torch::Tensor w13q, torch::Tensor gs13,
                              torch::Tensor w2q, torch::Tensor gs2,
                              torch::Tensor normw1, int64_t nt, int64_t lstart, int64_t cmp, torch::Tensor pgain,
                              torch::Tensor xq, torch::Tensor xssq, torch::Tensor xw, torch::Tensor xn);
    void moe_idsprep(torch::Tensor ids, torch::Tensor qpid, torch::Tensor ssq, torch::Tensor wctr);
    """

    # per-NT pipeline of GEMM1 and GEMM2: (WM m-tiles per CTA tile, stages, sub-steps per stage) each;
    # WK = 8 / WM K-split warps. Compiled into Cfg<NT> in CUDA_SRC.
    NT_PIPE = {8: (2, 2, 4, 2, 2, 4), 16: (8, 2, 8, 2, 2, 4), 32: (8, 2, 4, 8, 2, 4), 64: (8, 2, 4, 8, 2, 4)}
    NT_CFG = {nt: ((p[0], 8 // p[0], p[2], p[0] == 8 or nt == 8), (p[3], 8 // p[3], p[5], p[3] == 8 or nt == 8))
              for nt, p in NT_PIPE.items()}  # (WM, WK, STEPS, rotated scale layout)
    W13_LAYOUTS = sorted({c[0] for c in NT_CFG.values()})
    W2_LAYOUTS = sorted({c[1] for c in NT_CFG.values()})


    @__import__("functools").lru_cache(None)
    def _build_ext():
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
        from torch.utils.cpp_extension import load_inline
        return load_inline(
            name="muse_gpq2_xs2_" + __import__("hashlib").sha1(CUDA_SRC.encode()).hexdigest()[:10],
            cpp_sources=CPP_SRC,
            cuda_sources=CUDA_SRC,
            functions=["moe_forward", "moe_idsprep"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"] + [
                f"-DCFG{nt}_{k}={v}" for nt, p in NT_PIPE.items() for k, v in zip(("W1M", "S1", "T1", "W2M", "S2", "T2"), p)],
            verbose=False,
        )


    # ---------------------------------------------------------------------------------------------
    # Lossless repack of NVFP4 codes / scales into per-lane mma fragment order.

    def _place_bits(c, d8=False):
        """c: int64 [..., 8] codes in order (reg = rb + 2*kh, half h) -> int32 words (see dequant_word)."""
        # source bit of (m, e0, e1, sign) for (low half, high half) of each register
        src = ((0, 1, 2, 9, 16, 17, 18, 25),
               (26, 27, 28, 3, 10, 11, 12, 19),
               (4, 5, 6, 13, 20, 21, 22, 29),
               (14, 7, 8, 15, 30, 23, 24, 31))
        if d8:  # 8-op layout (mask / rot10 / rot13 / multiply by 0x4108)
            src = ((6, 7, 8, 15, 22, 23, 24, 31),
                   (28, 29, 30, 5, 12, 13, 14, 21),
                   (25, 26, 27, 2, 9, 10, 11, 18),
                   (3, 4, 0, 1, 19, 20, 16, 17))
        w = torch.zeros(c.shape[:-1], dtype=torch.int64, device=c.device)
        for r in range(4):
            for h in range(2):
                code = c[..., 2 * r + h]
                for b in range(4):
                    w |= ((code >> b) & 1) << src[r][4 * h + b]
        w = torch.where(w >= 2 ** 31, w - 2 ** 32, w)
        return w.to(torch.int32)


    def _place_scales(b, rot=False):
        """b: int64 [..., 2(rb), 2(h)] scale bytes -> int32 word (see scale_lo / scale_hi)."""
        b00, b01, b10, b11 = b[..., 0, 0], b[..., 0, 1], b[..., 1, 0], b[..., 1, 1]
        if rot:
            w = (b00 << 4) | (b01 << 20) | ((b10 & 0xF) << 28) | (b10 >> 4) | (b11 << 12)
        else:
            w = b00 | (b10 << 8) | (b01 << 16) | (b11 << 24)
        w = torch.where(w >= 2 ** 31, w - 2 ** 32, w)
        return w.to(torch.int32)


    def _pack_scales_c5(sc, TT, WM, WK, NSTG, STEPS):
        """sc int64 scale bytes view (T, mt, rb, g, s, u, t1, kw, t0, h) -> per stage [warp][half][44 words] (see c5_*)."""
        HH = STEPS // 4
        f = sc.view(TT, WM, 2, 8, NSTG, HH, 2, 2, WK, 2, 2)      # T, mt, rb, g, s, hh, u', t1, kw, t0, h
        f = f.permute(0, 4, 8, 1, 5, 3, 7, 9, 6, 2, 10).reshape(TT, NSTG, WK * WM, HH, 32, 4, 2)  # .., lane, q = 2u'+rb, h
        base = f.amin(dim=(3, 4, 5, 6))
        f = f - base[..., None, None, None, None]
        if int(f.max()) > 31:
            raise ValueError('c5 window')
        f = torch.cat((f, torch.zeros_like(f[:, :, :, :, :1])), dim=4).view(TT, NSTG, WK * WM, HH, 11, 3, 4, 2)
        own = torch.zeros(f.shape[:6], dtype=torch.int64, device=f.device)
        for k in range(3):
            own |= (f[..., k, 0] << (5 * k)) | (f[..., k, 1] << (16 + 5 * k))
        shr = torch.zeros(f.shape[:5], dtype=torch.int64, device=f.device)
        for j in range(3):
            shr |= (f[..., j, 3, 0] << (5 * j)) | (f[..., j, 3, 1] << (16 + 5 * j))
        own[..., 10, 2] = (0x70007000 + base * 0x00100010)[..., None]        # word 42: (warp, stage) addend
        w = torch.cat((own, shr[..., None]), dim=-1)                          # T, s, warp, hh, 11, 4
        w = torch.where(w >= 2 ** 31, w - 2 ** 32, w).to(torch.int32)
        return w.contiguous().view(torch.uint8).view(TT, NSTG, -1)


    def _pack_expert(codes, sf, row_order, WM, WK, STEPS, d8=None, rot=False, cmp=False):
        """codes uint8 [N, K/2], sf e4m3 [N, K/16] of one expert -> uint8 stream
        [tile][stage][sub-step][codes (8 warps x 32 lanes x 16 B) | scales (8 warps x 8 g x 8 B)].
        Sub-step st of stage s, warp (mt, kw) covers the 64-wide k chunk (s*STEPS + st)*WK + kw; inside
        it k = 32p + 16h + 8j + 4kh + t for mma (p, j), register (kh, rb), half h."""
        N = codes.shape[0]
        K = codes.shape[1] * 2
        TT = N // (WM * 16)
        NSTG = K // (64 * WK * STEPS)
        cb = codes[row_order]
        c = torch.stack(((cb & 0xF), (cb >> 4)), dim=-1).reshape(N, K).to(torch.int64)
        # two-block K permutation: k = 32 t1 + 16 h + 8 p + 4 j + 2 kh + t0 (lane t = 2 t1 + t0)
        # pair-shared blocks: logical k = 64 chunk(2u + t1, kw) + 32 t0 + 16 h + 8 v + 4 p + 2 j + kh, sub-step 2u + v
        c = c.view(TT, WM, 2, 8, NSTG, STEPS // 2, 2, WK, 2, 2, 2, 2, 2, 2)  # T, mt, rb, g, s, u, t1, kw, t0, h, v, p, j, kh
        c = c.permute(0, 4, 5, 10, 7, 1, 3, 6, 8, 11, 12, 13, 2, 9)          # T, s, u, v, kw, mt, g, t1, t0, p, j, kh, rb, h
        c = c.reshape(TT, NSTG, STEPS, 8 * 32 * 4, 8)
        words = _place_bits(c, True).contiguous().view(torch.uint8).view(TT, NSTG, STEPS, -1)
        sc = sf[row_order].view(torch.uint8).to(torch.int64).view(TT, WM, 2, 8, NSTG, STEPS // 2, 2, WK, 2, 2)  # T, mt, rb, g, s, u, t1, kw, t0, h
        if cmp:
            return torch.cat((words.reshape(TT, NSTG, -1), _pack_scales_c5(sc, TT, WM, WK, NSTG, STEPS)), dim=-1).contiguous().reshape(-1)
        sc = sc.permute(0, 4, 5, 6, 7, 1, 3, 8, 2, 9)              # T, s, u, t1 (stored in sub-step 2u + t1), kw, mt, g, t0, rb, h
        swords = _place_scales(sc, rot).contiguous().view(torch.uint8).view(TT, NSTG, STEPS, -1)
        return torch.cat((words, swords), dim=-1).contiguous().reshape(-1)


    def _pack_gv(codes, sf, row_order, cmp=False):
        """GEMV layout for the M == 1 kernels (32-row tiles, KS 1024, 4 stages x 4 sub-steps x 8 warps):
        lane = row, warp w / sub-step st / stage s -> 32-k group G = 32 s + 8 st + w; word i, reg j, half h
        -> k = 32 G + 16 h + 4 i + j (matching the K-interleaved activation chunks); scales u16 per lane =
        blocks (2G, 2G+1)."""
        N = codes.shape[0]
        K = codes.shape[1] * 2
        TT = N // 32
        cb = codes[row_order]
        c = torch.stack(((cb & 0xF), (cb >> 4)), dim=-1).reshape(N, K).to(torch.int64)
        c = c.view(TT, 32, 4, 4, 8, 2, 4, 4)                 # T, lane, s, st, w, h, i, j
        c = c.permute(0, 2, 3, 4, 1, 6, 7, 5).reshape(TT, 4, 4, 8 * 32 * 4, 8)   # T, s, st, (w, lane, i), (j, h)
        words = _place_bits(c, True).contiguous().view(torch.uint8).view(TT, 4, 4, -1)
        sc = sf[row_order].view(torch.uint8).to(torch.int64).view(TT, 32, 4, 4, 8, 2)   # T, lane, s, st, w, h
        if cmp:
            f = sc.permute(0, 2, 4, 1, 3, 5).reshape(TT, 4, 8, 32, 8)      # T, s, w, lane, q = 2 st + h
            base = f.amin(dim=(3, 4))
            f = f - base[..., None, None]
            if int(f.max()) > 31:
                raise ValueError('c5 window')
            f = torch.cat((f, torch.zeros_like(f[:, :, :, :1])), dim=3).view(TT, 4, 8, 11, 3, 8)
            own = torch.zeros(f.shape[:5], dtype=torch.int64, device=f.device)
            for k in range(6):
                own |= f[..., k] << (5 * k)
            shr = torch.zeros(f.shape[:4], dtype=torch.int64, device=f.device)
            for jj in range(3):
                shr |= (f[..., jj, 6] << (10 * jj)) | (f[..., jj, 7] << (10 * jj + 5))
            own[..., 10, 2] = 0x49000000 + (base << 20)
            w = torch.cat((own, shr[..., None]), dim=-1)
            w = torch.where(w >= 2 ** 31, w - 2 ** 32, w).to(torch.int32).contiguous().view(torch.uint8).view(TT, 4, -1)
            return torch.cat((words.reshape(TT, 4, -1), w), dim=-1).contiguous().reshape(-1)
        sc = sc.permute(0, 2, 3, 4, 1, 5).contiguous().to(torch.uint8).view(TT, 4, 4, -1)
        return torch.cat((words, sc), dim=-1).contiguous().reshape(-1)


    def _kperm4(col, KSC=256, WKC=1):
        SW = KSC // 64
        C, l = col >> 6, col & 63
        s_, c = C // SW, C % SW
        stl, kw = c // WKC, c % WKC
        u, t1 = stl >> 1, stl & 1
        t0, h, v, p, jq, kh = l >> 5, (l >> 4) & 1, (l >> 3) & 1, (l >> 2) & 1, (l >> 1) & 1, l & 1
        Cp = s_ * SW + (2 * u + v) * WKC + kw
        return 64 * Cp + 16 * (2 * p + jq) + 8 * kh + 2 * (2 * t1 + t0) + h


    def _row_order_w13(WM, WK=0, ST=0):
        """Tile of WM m-tiles; each m-tile = 8 gate rows then the 8 matching up rows. For the register-epilogue
        layouts (WM 8, WK 1) row g of m-tile mt in tile T holds channel kperm4^-1(T*64 + mt*8 + g)."""
        ch = list(range(I))
        if WM == 8 and WK == 1:
            inv = [0] * I
            for c in range(I):
                inv[_kperm4(c, *((256, 1) if ST == 4 else (1024, 4)))] = c  # consumer: GEMM2 NT64/NT32 (KS 256, WK 1) or NT8 (KS 1024, WK 4)
            ch = inv
        ch = torch.tensor(ch)
        rows = []
        for j0 in range(0, I, 8):
            rows.append(ch[j0:j0 + 8])
            rows.append(I + ch[j0:j0 + 8])
        return torch.cat(rows)


    def _scales_fast_ok(sf):
        b = sf.view(torch.uint8)
        e = (b >> 3) & 0xF
        return bool(((b & 0x80) == 0).all()) and bool((e >= 1).all()) and bool((b != 0x7F).all())


    def prepare(weights: Weights):
        dev = weights["w13"].device
        sl = slice(0, NLOC)
        fast = _scales_fast_ok(weights["w13_sf"][sl]) and _scales_fast_ok(weights["w2_sf"][sl])
        state = {"weights": weights, "fast": fast}
        if not fast:
            return state
        ro2 = torch.arange(H, device=dev)
        cmp = True
        c13 = {NT_CFG[8][0], NT_CFG[16][0]}; c2 = {NT_CFG[8][1], NT_CFG[16][1]}
        def _packall(cmp):
            w13 = {}
            for WM, WK, ST, RT in W13_LAYOUTS:
                ro13 = _row_order_w13(WM, WK, ST).to(dev)
                w13[(WM, WK, ST, RT)] = torch.cat([_pack_expert(weights["w13"][e], weights["w13_sf"][e], ro13, WM, WK, ST, None, RT, cmp)
                                               for e in range(NLOC)])
            w2 = {}
            for WM, WK, ST, RT in W2_LAYOUTS:
                w2[(WM, WK, ST, RT)] = torch.cat([_pack_expert(weights["w2"][e], weights["w2_sf"][e], ro2, WM, WK, ST, True, RT, cmp)
                                              for e in range(NLOC)])
            ro13g = _row_order_w13(2).to(dev)
            if cmp:
                for k in []:
                    ro13 = _row_order_w13(k[0]).to(dev)
                    w13[k + ('u',)] = torch.cat([_pack_expert(weights["w13"][e], weights["w13_sf"][e], ro13, k[0], k[1], k[2], None, k[3], False)
                                                 for e in range(NLOC)])
                for k in [NT_CFG[64][1]]:
                    w2[k + ('u',)] = torch.cat([_pack_expert(weights["w2"][e], weights["w2_sf"][e], ro2, k[0], k[1], k[2], True, k[3], False)
                                                for e in range(NLOC)])
            w13gv = torch.cat([_pack_gv(weights["w13"][e], weights["w13_sf"][e], ro13g, cmp) for e in range(NLOC)])
            w2gv = torch.cat([_pack_gv(weights["w2"][e], weights["w2_sf"][e], ro2, cmp) for e in range(NLOC)])
            return w13, w2, w13gv, w2gv
        try:
            w13, w2, w13gv, w2gv = _packall(True)
        except ValueError:
            cmp = False
            w13, w2, w13gv, w2gv = _packall(False)
        state.update(
            w13=w13, w2=w2, w13gv=w13gv, w2gv=w2gv, cmp=cmp,
            gs13=weights["w13_gs"][sl].float().contiguous(), gs2=weights["w2_gs"][sl].float().contiguous(),
            normw1=(1.0 + weights["post_norm_w"].float()).contiguous(),
            ext=_build_ext(),
        )
        torch.cuda.synchronize()
        return state


    def _post_expert_norm(y, w, eps=1e-8):
        y = y.float() * (1.0 + w.float())
        return y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)


    def _slow_path(data, weights):
        cfg = data["config"]
        x = data["hidden_states"]
        ids = data["topk_ids"].long()
        out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        for e in range(cfg["local_start"], cfg["local_start"] + cfg["local_count"]):
            g = (data["topk_weights"] * (ids == e)).sum(-1)
            w13 = dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]).to(torch.bfloat16)
            h = x @ w13.T
            inter = torch.nn.functional.silu(h[:, :cfg["d_expert"]]) * h[:, cfg["d_expert"]:]
            w2 = dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]).to(torch.bfloat16)
            out += g[:, None] * _post_expert_norm(inter @ w2.T, weights["post_norm_w"])
        return out.to(torch.bfloat16)


    def kernel_fn(data: Inputs, state) -> torch.Tensor:
        cfg = data["config"]
        if not state["fast"] or cfg["local_start"] != 0 or cfg["local_count"] != NLOC:
            return _slow_path(data, state["weights"])
        x = data["hidden_states"].contiguous()
        ids = data["topk_ids"].to(torch.int32).contiguous()
        tw = data["topk_weights"].to(torch.float32).contiguous()
        M = x.shape[0]
        nt = (1 if M == 1 else (1608 if M >= 6 else 8)) if M <= 8 else ((16 if 16 < M <= 32 else 1608) if M <= 56 else (32 if M <= 64 else (3264 if M <= 128 else 64)))
        l13, l2 = NT_CFG[8 if nt == 1 else (32 if nt == 3264 else (16 if nt == 1608 else nt))]  # nt 1 = the NT8 tiles with a 3-stage GEMM2 ring
        if nt == 3264:
            l2 = NT_CFG[64][1]
        if nt == 1608:
            l2 = NT_CFG[8][1]
        if nt in (64, 3264) and state["cmp"]:
            l2 = l2 + ('u',)
        w13q, w2q = (state["w13gv"], state["w2gv"]) if nt == 1 else (state["w13"][l13], state["w2"][l2])
        return state["ext"].moe_forward(x, ids, tw, w13q, state["gs13"],
                                        w2q, state["gs2"], state["normw1"], nt, cfg["local_start"], int(state["cmp"]),
                                        state["pgain"], *data.get("xsb", state["xsb0"]))

    return dict(locals())


def _component_proj():
    """Dense projections out = x @ W[:n].T on H200.

    m <= 32: swap-AB mma.sync (weights as MMA-M), weights repacked in prepare() into the m16n8k16
    A-fragment order so each warp streams 512 contiguous bytes per 16x16 tile straight into registers.
    Work is split stream-K over one CTA per SM along the linear tile stream; partial output tiles are
    reduced in-kernel (fp32 atomics into a self-resetting workspace + per-tile unit counter).
    The router runs on a BF16 hi + lo split of its FP32 weight with FP32 accumulation.
    """

    from typing import TypedDict

    import torch
    from torch.utils.cpp_extension import load_inline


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


    CUDA_SRC = r"""
    #include <torch/extension.h>
    #include <ATen/cuda/CUDAContext.h>
    #include <cuda_bf16.h>
    #include <stdint.h>

    #define NWARPS 16
    #define NTHREADS (NWARPS * 32)

    __device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
      uint4 r;
      asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                   : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
      return r;
    }

    __device__ __forceinline__ uint2 ldg_lo(const uint2* p) {
      uint2 r;
      asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
      return r;
    }
    __device__ __forceinline__ uint32_t ldg_nb(const uint32_t* p) {
      uint32_t r;
      asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
      return r;
    }
    // 12-bit weights: lo = the 8 low bf16 bytes of a lane's 8 weights (exponent lsb + mantissa); nb = 8 nibbles
    // (sign << 3 | (exponent >> 1) - base), byte i holding weights i and i + 4. Rebuilds the 16-byte A fragment.
    __device__ __forceinline__ uint4 decode12(uint2 lo, uint32_t nb, uint32_t B4) {
      uint32_t X0 = nb & 0x0F0F0F0Fu, X1 = (nb >> 4) & 0x0F0F0F0Fu;
      uint32_t H0 = ((X0 << 4) & 0x80808080u) | ((X0 & 0x07070707u) + B4);
      uint32_t H1 = ((X1 << 4) & 0x80808080u) | ((X1 & 0x07070707u) + B4);
      uint4 r;
      r.x = __byte_perm(lo.x, H0, 0x5140); r.y = __byte_perm(lo.x, H0, 0x7362);
      r.z = __byte_perm(lo.y, H1, 0x5140); r.w = __byte_perm(lo.y, H1, 0x7362);
      return r;
    }

    __device__ __forceinline__ void mma16816(float4& c, const uint4& a, uint32_t b0, uint32_t b1) {
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
          : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
    }

    __device__ __forceinline__ void f4add(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

    // Fragment-order entry e = f*32 + lane of a 16-row tile holds (row g / g+8, token 8f+2t / +1).
    template <bool OUTF32>
    __device__ __forceinline__ void write_tile(void* out, int N, int m, int T, int e, float4 v) {
      int f = e >> 5, ln = e & 31, gg = ln >> 2, tt = ln & 3;
      float vv[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
      for (int r = 0; r < 4; r++) {
        int row = gg + 8 * (r >> 1), tok = 8 * f + 2 * tt + (r & 1);
        if (tok < m) {
          size_t o = (size_t)tok * N + T * 16 + row;
          if (OUTF32) reinterpret_cast<float*>(out)[o] = vv[r];
          else reinterpret_cast<__nv_bfloat16*>(out)[o] = __float2bfloat16(vv[r]);
        }
      }
    }

    // Block decomposition: CTA (g, p) = n-tiles [g*NTC, +NTC) x k-tiles [p*Kt/SK, (p+1)*Kt/SK).
    // Warp (wn, wk): n-tiles [wn*NTW, +NTW) of the CTA x its wk-th share of the CTA's k-tiles.
    // W is packed [g][p][wn][wk][kt][nt] in 512-byte (TPU x 512 for hi+lo) mma A-fragment tiles.
    template <int MF, int NTW, int DK, int TPU, bool OUTF32>
    __global__ void __launch_bounds__(NTHREADS, 1)
    bgemv_kernel(const uint2* __restrict__ Wlo, const uint32_t* __restrict__ Wnb, uint32_t B4a, uint32_t B4b,
                 const int* __restrict__ eoff, const int2* __restrict__ esc,
                 const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
                 float4* __restrict__ ws, int* __restrict__ cnt, int m, int N, int K, int NTC, int SK, int WK) {
      constexpr int PER = MF * 32;
      constexpr int D = NTW * DK;
      extern __shared__ __align__(16) unsigned char smem[];
      const int Kt = K >> 4;
      const int g = blockIdx.x / SK, p = blockIdx.x - g * SK;
      const int kb = (p * Kt) / SK, KTC = ((p + 1) * Kt) / SK - kb;
      const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
      const int wn = warp / WK, wk = warp - wn * WK;
      const int kw0 = (wk * KTC) / WK, KW = ((wk + 1) * KTC) / WK - kw0;
      const int xstride = KTC * 16 + 8;
      __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);

      // 1) x[:, kb*16 : (kb+KTC)*16] -> smem (cp.async), issued before the weight stream.
      {
        const int cpr = KTC * 2;
        const int items = m * cpr;
        const __nv_bfloat16* xb = x + kb * 16;
        for (int it = tid; it < items; it += NTHREADS) {
          int row = it / cpr, ch = it - row * cpr;
          uint32_t dst = (uint32_t)__cvta_generic_to_shared(xs + row * xstride + ch * 8);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(xb + (size_t)row * K + ch * 8) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
      }

      // 2) weight stream: D tiles in flight; loads unconditional (clamped) so they land in place.
      const int n = KW * NTW;
      const size_t t0 = ((size_t)(g * Kt + kb) * NTC + (size_t)(wn * KTC + kw0) * NTW) * TPU;  // first tile
      const uint2* wlp = Wlo + t0 * 32 + lane;
      const uint32_t* wnp = Wnb + t0 * 32 + lane;
      const int last = n - 1;
      uint2 blo[D][TPU];
      uint32_t bnb[D][TPU];
    #pragma unroll
      for (int d = 0; d < D; d++)
    #pragma unroll
        for (int q = 0; q < TPU; q++) {
          const size_t o = ((size_t)min(d, last) * TPU + q) * 32;
          blo[d][q] = ldg_lo(wlp + o);
          bnb[d][q] = ldg_nb(wnp + o);
        }
      // this warp's escape list (weights outside the exponent window), consumed after the main loop
      const int wid = blockIdx.x * NWARPS + warp;
      const int e0 = __ldg(eoff + wid), ne = __ldg(eoff + wid + 1) - e0;
      int2 ent = make_int2(0, 0);
      if (lane < ne) ent = __ldg(esc + e0 + lane);

      asm volatile("cp.async.wait_all;" ::: "memory");
      __syncthreads();

      float4 acc[NTW][MF];
    #pragma unroll
      for (int i = 0; i < NTW; i++)
    #pragma unroll
        for (int f = 0; f < MF; f++) acc[i][f] = make_float4(0.f, 0.f, 0.f, 0.f);

      const int gq = lane >> 2, tq = lane & 3;
      const __nv_bfloat16* xl = xs + gq * xstride + kw0 * 16 + 2 * tq;
      auto bfrag = [&](int kt, uint32_t* b0, uint32_t* b1) {
    #pragma unroll
        for (int f = 0; f < MF; f++) {
          b0[f] = 0u; b1[f] = 0u;
          if (f * 8 + gq < m) {
            const __nv_bfloat16* px = xl + f * 8 * xstride + kt * 16;
            b0[f] = *reinterpret_cast<const uint32_t*>(px);
            b1[f] = *reinterpret_cast<const uint32_t*>(px + 8);
          }
        }
      };

      auto bfrag1 = [&](int kt, int f, uint32_t& b0, uint32_t& b1) {
        b0 = 0u; b1 = 0u;
        if (f * 8 + gq < m) {
          const __nv_bfloat16* px = xl + f * 8 * xstride + kt * 16;
          b0 = *reinterpret_cast<const uint32_t*>(px);
          b1 = *reinterpret_cast<const uint32_t*>(px + 8);
        }
      };
      int kt = 0;
    #pragma unroll 1
      for (; kt + DK <= KW; kt += DK) {
    #pragma unroll
        for (int dk = 0; dk < DK; dk++) {
          uint4 wt[NTW][TPU];
    #pragma unroll
          for (int i = 0; i < NTW; i++) {
            const int d = dk * NTW + i;
    #pragma unroll
            for (int q = 0; q < TPU; q++) {
              wt[i][q] = decode12(blo[d][q], bnb[d][q], q == 0 ? B4a : B4b);
              const size_t o = ((size_t)min((kt + DK) * NTW + d, last) * TPU + q) * 32;
              blo[d][q] = ldg_lo(wlp + o);
              bnb[d][q] = ldg_nb(wnp + o);
            }
          }
    #pragma unroll
          for (int f = 0; f < MF; f++) {
            uint32_t b0, b1;
            bfrag1(kt + dk, f, b0, b1);
    #pragma unroll
            for (int i = 0; i < NTW; i++)
    #pragma unroll
              for (int q = 0; q < TPU; q++) mma16816(acc[i][f], wt[i][q], b0, b1);
          }
        }
      }
    #pragma unroll
      for (int dk = 0; dk < DK - 1; dk++) {
        if (kt + dk < KW) {
          uint4 wt[NTW][TPU];
    #pragma unroll
          for (int i = 0; i < NTW; i++)
    #pragma unroll
            for (int q = 0; q < TPU; q++) wt[i][q] = decode12(blo[dk * NTW + i][q], bnb[dk * NTW + i][q], q == 0 ? B4a : B4b);
    #pragma unroll
          for (int f = 0; f < MF; f++) {
            uint32_t b0, b1;
            bfrag1(kt + dk, f, b0, b1);
    #pragma unroll
            for (int i = 0; i < NTW; i++)
    #pragma unroll
              for (int q = 0; q < TPU; q++) mma16816(acc[i][f], wt[i][q], b0, b1);
          }
        }
      }
      // escapes: acc += (w - coded) * x for each weight outside the window (exact products, fp32 adds)
    #pragma unroll 1
      for (int bi = 0; bi < ne; bi += 32) {
        if (bi > 0) ent = (bi + lane < ne) ? __ldg(esc + e0 + bi + lane) : make_int2(0, 0);
        const int cb = min(32, ne - bi);
    #pragma unroll 1
        for (int q2 = 0; q2 < cb; q2++) {
          const int pos = __shfl_sync(0xffffffffu, ent.x, q2);
          const float dl = __int_as_float(__shfl_sync(0xffffffffu, ent.y, q2));
          const int ti = pos >> 8, pe = pos & 255;
          const int u = ti / TPU, jj = u / NTW, nt = u - jj * NTW;
          const int le = pe >> 3, el = pe & 7;
          const int rh = (el >> 1) & 1, kcol = 8 * (el >> 2) + 2 * (le & 3) + (el & 1);
          if ((le >> 2) == gq) {
            const __nv_bfloat16* xc = xs + (kw0 + jj) * 16 + kcol;
    #pragma unroll
            for (int f = 0; f < MF; f++) {
              const int tk = 8 * f + 2 * tq;
              const float x0 = tk < m ? __bfloat162float(xc[tk * xstride]) : 0.f;
              const float x1 = tk + 1 < m ? __bfloat162float(xc[(tk + 1) * xstride]) : 0.f;
    #pragma unroll
              for (int i = 0; i < NTW; i++) {
                if (i == nt) {
                  if (rh == 0) { acc[i][f].x += dl * x0; acc[i][f].y += dl * x1; }
                  else { acc[i][f].z += dl * x0; acc[i][f].w += dl * x1; }
                }
              }
            }
          }
        }
      }
      __syncthreads();                                   // x no longer needed: reuse smem for the reduce

      // 3) reduce over the WK warps sharing each n-tile (fixed order)
      float4* red = reinterpret_cast<float4*>(smem);     // [WK][NTC][PER]
    #pragma unroll
      for (int i = 0; i < NTW; i++)
    #pragma unroll
        for (int f = 0; f < MF; f++) red[(wk * NTC + wn * NTW + i) * PER + f * 32 + lane] = acc[i][f];
      __syncthreads();
      const int tot = NTC * PER;
      for (int e = tid; e < tot; e += NTHREADS) {
        float4 s = red[e];
        for (int w = 1; w < WK; w++) f4add(s, red[w * tot + e]);
        if (SK == 1) write_tile<OUTF32>(out, N, m, g * NTC + e / PER, e % PER, s);
        else __stcg(ws + (size_t)blockIdx.x * tot + e, s);
      }
      if (SK == 1) return;

      // 4) split-K across the SK CTAs of group g (co-resident: cooperative launch). Each arrives on an epoch
      //    counter (never reset: every call adds exactly SK), waits for the rest, then reduces its 1/SK share
      //    of the group's partials in a fixed order.
      __syncthreads();
      if (tid == 0) {
        int old, v;
        asm volatile("fence.acq_rel.gpu;\n\tatom.add.relaxed.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + g) : "memory");
        const int target = (old / SK + 1) * SK;
        do {
          asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(cnt + g) : "memory");
        } while (v - target < 0);
      }
      __syncthreads();
      const float4* src = ws + (size_t)g * SK * tot;
      const int ebeg = (p * tot) / SK, eend = ((p + 1) * tot) / SK;
      for (int e = ebeg + tid; e < eend; e += NTHREADS) {
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll 1
        for (int q0 = 0; q0 < SK; q0 += 16) {
          float4 v[16];
    #pragma unroll
          for (int q = 0; q < 16; q++)
            if (q0 + q < SK) v[q] = __ldcg(src + (size_t)(q0 + q) * tot + e);
    #pragma unroll
          for (int q = 0; q < 16; q++)
            if (q0 + q < SK) f4add(s, v[q]);
        }
        write_tile<OUTF32>(out, N, m, g * NTC + e / PER, e % PER, s);
      }
    }

    template <int MF, int NTW, int DK, int TPU, bool OUTF32>
    void launch_b(const torch::Tensor& Wlo, const torch::Tensor& Wnb, int64_t B4a, int64_t B4b, const torch::Tensor& eoff,
                  const torch::Tensor& esc, const torch::Tensor& x, torch::Tensor& out, torch::Tensor& ws,
                  torch::Tensor& cnt, int N, int K, int NTC, int SK, int WN, int WK) {
      int m = x.size(0);
      int NT = N / 16, Kt = K / 16, G = (NT / NTC) * SK;
      int maxktc = (Kt + SK - 1) / SK;
      size_t xbytes = (size_t)m * (maxktc * 16 + 8) * 2;
      size_t rbytes = (size_t)WK * NTC * MF * 32 * 16;
      size_t smem = std::max(xbytes, rbytes);
      TORCH_CHECK(smem <= 200 * 1024, "smem too large");
      TORCH_CHECK(WN * WK == NWARPS && NTC == WN * NTW && NT % NTC == 0 && SK <= 64, "bad config");
      TORCH_CHECK(SK == 1 || (size_t)G * NTC * MF * 32 * 4 <= (size_t)ws.numel(), "workspace too small");
      auto kern = bgemv_kernel<MF, NTW, DK, TPU, OUTF32>;
      static bool attr_set = false;
      if (!attr_set) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024);
        attr_set = true;
      }
      cudaLaunchConfig_t lc = {};
      lc.gridDim = dim3(G);
      lc.blockDim = dim3(NTHREADS);
      lc.dynamicSmemBytes = smem;
      lc.stream = at::cuda::getCurrentCUDAStream();
      cudaLaunchAttribute la[1];
      la[0].id = cudaLaunchAttributeCooperative;
      la[0].val.cooperative = 1;
      lc.attrs = la;
      lc.numAttrs = SK > 1 ? 1 : 0;
      cudaError_t err = cudaLaunchKernelEx(&lc, kern,
          reinterpret_cast<const uint2*>(Wlo.data_ptr()), reinterpret_cast<const uint32_t*>(Wnb.data_ptr()),
          (uint32_t)B4a, (uint32_t)B4b, eoff.data_ptr<int>(), reinterpret_cast<const int2*>(esc.data_ptr<int>()),
          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
          out.data_ptr(), reinterpret_cast<float4*>(ws.data_ptr<float>()), cnt.data_ptr<int>(), m, N, K, NTC, SK, WK);
      TORCH_CHECK(err == cudaSuccess, "launch failed: ", cudaGetErrorString(err));
    }

    void bgemv(torch::Tensor Wlo, torch::Tensor Wnb, int64_t B4a, int64_t B4b, torch::Tensor eoff, torch::Tensor esc, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt,
               int64_t N, int64_t K, int64_t NTC, int64_t SK, int64_t WN, int64_t WK, int64_t tpu) {
      int m = x.size(0);
      int MF = m <= 8 ? 1 : (m <= 16 ? 2 : (m <= 32 ? 4 : 16));
      int NTW = NTC / WN;
    #define B_CASE(MFV, NTWV, DKV, TPUV, F32)                                                     \
      if (MF == MFV && NTW == NTWV && tpu == TPUV && (out.scalar_type() == torch::kFloat32) == F32) { \
        launch_b<MFV, NTWV, DKV, TPUV, F32>(Wlo, Wnb, B4a, B4b, eoff, esc, x, out, ws, cnt, N, K, NTC, SK, WN, WK);            \
        return;                                                                                   \
      }
      B_CASE(1, 1, 8, 1, false) B_CASE(1, 2, 4, 1, false) B_CASE(1, 3, 3, 1, false) B_CASE(1, 4, 2, 1, false)
      B_CASE(2, 1, 8, 1, false) B_CASE(2, 2, 4, 1, false) B_CASE(2, 3, 3, 1, false) B_CASE(2, 4, 2, 1, false)
      B_CASE(4, 1, 8, 1, false) B_CASE(4, 2, 4, 1, false) B_CASE(4, 3, 3, 1, false) B_CASE(4, 4, 2, 1, false)
      B_CASE(1, 1, 4, 2, true) B_CASE(2, 1, 4, 2, true) B_CASE(4, 1, 4, 2, true) B_CASE(16, 1, 2, 2, true)
      TORCH_CHECK(false, "no kernel instance for this config");
    }
    """

    CPP_SRC = "void bgemv(torch::Tensor Wlo, torch::Tensor Wnb, int64_t B4a, int64_t B4b, torch::Tensor eoff, torch::Tensor esc, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t N, int64_t K, int64_t NTC, int64_t SK, int64_t WN, int64_t WK, int64_t tpu);"

    _ext = None
    _wg = None


    def _get_ext():
        nonlocal _ext
        if _ext is None:
            _ext = load_inline(
                name="muse_bf16_proj_bgemv_v21",
                cpp_sources=CPP_SRC,
                cuda_sources=CUDA_SRC,
                functions=["bgemv"],
                extra_cuda_cflags=["-O3", "-lineinfo", "-gencode", "arch=compute_90a,code=sm_90a", "-std=c++20"],
                verbose=False,
            )
        return _ext


    def _wgmma_fn(n):
        nr = n // 2
        regs = ", ".join(f"%{i}" for i in range(nr))
        cons = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
        return f"""
    __device__ __forceinline__ void wgmma_n{n}(float* d, uint64_t da, uint64_t db) {{
      asm volatile("{{\\n"
        "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 "
        "{{{regs}}}, %{nr}, %{nr + 1}, 1, 1, 1, 0, 0;\\n"
        "}}\\n"
        : {cons}
        : "l"(da), "l"(db));
    }}
    """


    def _wgmma_rs_fn(n):
        nr = n // 2
        regs = ", ".join(f"%{i}" for i in range(nr))
        cons = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
        return f"""
    __device__ __forceinline__ void wgmma_rs_n{n}(float* d, const uint4& a, uint64_t db) {{
      asm volatile("{{\\n"
        "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 "
        "{{{regs}}}, {{%{nr}, %{nr + 1}, %{nr + 2}, %{nr + 3}}}, %{nr + 4}, 1, 1, 1, 0;\\n"
        "}}\\n"
        : {cons}
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db));
    }}
    """


    WG_SRC = r"""
    #ifndef WG_ZP0
    #define WG_ZP0 0
    #endif
    #ifndef WG_ZSL
    #define WG_ZSL 0
    #endif

    #include <torch/extension.h>
    #include <ATen/cuda/CUDAContext.h>
    #include <cuda.h>
    #include <cuda_bf16.h>
    #include <cstdint>
    #include <type_traits>
    #ifndef WG_FB
    #define WG_FB 16
    #endif
    #ifndef WG_WARM
    #define WG_WARM 0
    #endif
    #ifndef WG_NOMC
    #define WG_NOMC 0
    #endif
    #ifndef WG_COOP
    #define WG_COOP 1
    #endif

    __device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
    __device__ __forceinline__ void mbar_init(uint64_t* b, int c) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(c));
    }
    __device__ __forceinline__ void mbar_expect(uint64_t* b, int bytes) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
    }
    __device__ __forceinline__ void mbar_arrive(uint64_t* b) {
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
    }
    __device__ __forceinline__ void mbar_wait(uint64_t* b, int par) {
      asm volatile("{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
                   "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
                   "@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}" :: "r"(smem_u32(b)), "r"(par) : "memory");
    }
    __device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* tm, uint64_t* bar, int c0, int c1, uint64_t pol) {
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                   " [%0], [%1, {%3, %4}], [%2], %5;"
                   :: "r"(smem_u32(dst)), "l"((uint64_t)tm), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "l"(pol) : "memory");
    }
    __device__ __forceinline__ void tma2d_mc(void* dst, const CUtensorMap* tm, uint64_t* bar, int c0, int c1, uint64_t pol) {
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint"
                   " [%0], [%1, {%4, %5}], [%2], %3, %6;"
                   :: "r"(smem_u32(dst)), "l"((uint64_t)tm), "r"(smem_u32(bar)), "h"((uint16_t)3), "r"(c0), "r"(c1), "l"(pol)
                   : "memory");
    }
    __device__ __forceinline__ void mbar_arrive_remote(uint32_t a) {
      asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(a) : "memory");
    }
    __device__ __forceinline__ uint64_t gdesc(const void* p) {
      return (uint64_t)((smem_u32(p) & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
             ((uint64_t)1 << 62);
    }
    __device__ __forceinline__ void cluster_sync() {
      asm volatile("barrier.cluster.arrive.release;\n\tbarrier.cluster.wait.acquire;" ::: "memory");
    }
    __device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release;" ::: "memory"); }
    __device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire;" ::: "memory"); }
    __device__ __forceinline__ void cluster_arrive_rx() { asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory"); }
    __device__ __forceinline__ void cluster_wait_al() { asm volatile("barrier.cluster.wait;" ::: "memory"); }
    __device__ __forceinline__ uint32_t mapa(uint32_t a, int r) {
      uint32_t o;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(o) : "r"(a), "r"(r));
      return o;
    }
    __device__ __forceinline__ void st_dsmem(uint32_t a, float4 v) {
      asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
    __device__ __forceinline__ float4 ld_dsmem(uint32_t a) {
      float4 v;
      asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory");
      return v;
    }
    __device__ __forceinline__ uint32_t pack_bf2(float a, float b) {
      __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
      return *reinterpret_cast<uint32_t*>(&h);
    }
    __device__ __forceinline__ float4 upk(float4 v) { return v; }
    __device__ __forceinline__ float4 upk(uint2 v) {
      float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.x));
      float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.y));
      return make_float4(a.x, a.y, b.x, b.y);
    }
    __device__ __forceinline__ void st_cg(float4* p, float4 v) { __stcg(p, v); }
    __device__ __forceinline__ void st_cg(uint2* p, uint2 v) { __stcg(p, v); }
    __device__ __forceinline__ void f4add(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

    WGMMA_FNS

    template <int BN>
    __device__ __forceinline__ void wgmma_rs_bn(float* d, const uint4& a, uint64_t db) {
      if constexpr (BN == 256) wgmma_rs_n256(d, a, db);
      else if constexpr (BN == 128) wgmma_rs_n128(d, a, db);
      else if constexpr (BN == 64) wgmma_rs_n64(d, a, db);
      else wgmma_rs_n32(d, a, db);
    }
    // 12-bit weights: lo = the 8 low bf16 bytes of a lane's 8 weights (exponent lsb + mantissa); nb = 8 nibbles
    // (sign << 3 | (exponent >> 1) - base), byte i holding weights i and i + 4. Rebuilds the 16-byte A fragment.
    __device__ __forceinline__ uint4 decode12(uint2 lo, uint32_t nb, uint32_t B4) {
      uint32_t X0 = nb & 0x0F0F0F0Fu, X1 = (nb >> 4) & 0x0F0F0F0Fu;
      uint32_t H0 = ((X0 << 4) & 0x80808080u) | ((X0 & 0x07070707u) + B4);
      uint32_t H1 = ((X1 << 4) & 0x80808080u) | ((X1 & 0x07070707u) + B4);
      uint4 r;
      r.x = __byte_perm(lo.x, H0, 0x5140); r.y = __byte_perm(lo.x, H0, 0x7362);
      r.z = __byte_perm(lo.y, H1, 0x5140); r.w = __byte_perm(lo.y, H1, 0x7362);
      return r;
    }
    __device__ __forceinline__ void bulk_g2s(void* dst, const void* src, int bytes, uint64_t* bar, uint64_t pol) {
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
    }
    __device__ __forceinline__ void bulk_g2s_mc(void* dst, const void* src, int bytes, uint64_t* bar, uint64_t pol) {
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint [%0], [%1], %2, [%3], %4, %5;"
                   :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "h"((uint16_t)3), "l"(pol) : "memory");
    }
    struct CP {
      const uint8_t* wlo; const uint8_t* wnb; const uint2* esc; const int* eoff; uint32_t B4;
    };
    constexpr int ESC_CAP = 64;

    template <int BN>
    __device__ __forceinline__ void wgmma_bn(float* d, uint64_t da, uint64_t db) {
      if constexpr (BN == 256) wgmma_n256(d, da, db);
      else if constexpr (BN == 128) wgmma_n128(d, da, db);
      else if constexpr (BN == 64) wgmma_n64(d, da, db);
      else wgmma_n32(d, da, db);
    }

    __device__ __forceinline__ int fdivi(int a, int b) {
      int q = __float2int_rz(__fdividef((float)a, (float)b));
      if ((q + 1) * b <= a) q++;
      if (q * b > a) q--;
      return q;
    }
    template <int BN, int ST, bool OUTF32, int CL, bool CMP, int BM>
    __global__ void __launch_bounds__(384, 1)
    wg_kernel(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB, void* __restrict__ out,
              float4* __restrict__ ws, int* __restrict__ cnt, int m, int N, int KA, int Kx, int NTN, int SK, long long* tsb,
              const CP cp, int la_arg) {
      const int la = 2; (void)la_arg;   // every split-K config runs the RA epilogue (SK 1 / CL 2 pairs need no finalize)
    #ifdef WG_DBG
    #define STAMP(k) do { if (threadIdx.x == 128) { long long t_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_)); tsb[blockIdx.x * 8 + (k)] = t_; } } while (0)
    #else
    #define STAMP(k) do {} while (0)
    #endif
      STAMP(0);
      // BM = weight rows per CTA: 128 (warpgroup wg owns rows 64*wg..) or 64 (both warpgroups share the rows and take
      // alternate k tiles; their partial tiles are added through smem after the main loop)
      static_assert(BM == 128 || (BM == 64 && CL == 1 && !CMP), "BM 64 only without clusters / compression");
      constexpr int ABYTES = CMP ? 12288 : BM * 128, BBYTES = BN * 128, STB = ABYTES + BBYTES;
      constexpr int NR = BN / 2;          // accumulator regs per thread
      constexpr int NJ = BN / 8;          // float4 groups per thread
      extern __shared__ __align__(1024) unsigned char smraw[];
      unsigned char* sm = (unsigned char*)(((uintptr_t)smraw + 1023) & ~(uintptr_t)1023);
      __shared__ uint64_t full[ST], empty[ST], rbar, zbar;
      const int SKz = CL == 2 ? SK / 2 : SK;
      const bool raz = la == 2 && SKz > 1;   // reduce-add split-K: the group zeroes its output tile in-kernel
      const int tid = threadIdx.x;
      // CL: 1 = no cluster, 2 = cluster pair over K (DSMEM reduce), 3 = cluster pair over n tiles (x multicast)
      int g, p, nt, tt;
      if constexpr (CL == 3) {
        nt = blockIdx.x % NTN; const int r_ = blockIdx.x / NTN; p = r_ % SK; tt = r_ / SK; g = tt * NTN + nt;
      } else if constexpr (CL == 6) {
        // cluster pair = two token blocks of one weight tile (the weight tile is multicast, half by each rank)
        const int pr = blockIdx.x >> 1; nt = pr % NTN; const int r_ = pr / NTN; p = r_ % SK; tt = (r_ / SK) * 2 + (blockIdx.x & 1);
        g = tt * NTN + nt;
      } else {
        g = fdivi(blockIdx.x, SK); p = blockIdx.x - g * SK; tt = fdivi(g, NTN); nt = g - tt * NTN;
      }
      const int KT = KA >> 6;
      const int kb = fdivi(p * KT, SK), ke = fdivi((p + 1) * KT, SK), nk = ke - kb;
      // stage i -> slot s: expect the bytes, then A (bulk copy of the pre-swizzled tile) and B (x tile, TMA)
      auto issue = [&](int i, int s, uint64_t pa, uint64_t pb) {
        mbar_expect(&full[s], STB);
        const int k = (kb + i) * 64;
        if constexpr (CMP) {
          const size_t blk = (size_t)nt * KT + kb + i;
          bulk_g2s(sm + s * STB, cp.wlo + blk * 8192, 8192, &full[s], pa);
          bulk_g2s(sm + s * STB + 8192, cp.wnb + blk * 4096, 4096, &full[s], pa);
        } else {
          // weights pre-swizzled in prepare(): [n tile][k tile][BM rows][8 chunks, chunk c at c ^ (row & 7)], one bulk copy
          const uint8_t* ab = cp.wlo + ((size_t)nt * KT + kb + i) * (BM * 128);
          if constexpr (CL == 6) {
            const int h = (blockIdx.x & 1) * (BM / 2);
            bulk_g2s_mc(sm + s * STB + h * 128, ab + h * 128, BM / 2 * 128, &full[s], pa);
          } else {
            bulk_g2s(sm + s * STB, ab, BM * 128, &full[s], pa);
          }
        }
        if constexpr (CL == 3 && !WG_NOMC) {
          const int h = (nt & 1) * (BN / 2);
          tma2d_mc(sm + s * STB + ABYTES + h * 128, &tmB, &full[s], k % Kx, tt * BN + h, pb);
        } else {
          tma2d(sm + s * STB + ABYTES, &tmB, &full[s], k % Kx, tt * BN, pb);
        }
      };
      // CL 1/2 (no multicast): thread 0 initialised the barriers itself, so it issues the first ring of stages before the
      // CTA-wide sync (saves the sync on the cold-start critical path)
      constexpr bool EARLY = (CL == 1 || CL == 2) && (OUTF32 || BN == 256);
      if (tid == 0) {
        asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmA) : "memory");
        asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmB) : "memory");
        for (int s = 0; s < ST; s++) { mbar_init(&full[s], 1); mbar_init(&empty[s], BM == 64 ? 4 : ((CL == 3 || CL == 6) ? 16 : 8)); }
        mbar_init(&rbar, 1);
        mbar_init(&zbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        if constexpr (EARLY) {
          uint64_t pa, pb;
          asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pa));
          asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pb));
          for (int i = 0; i < min(ST, nk); i++) issue(i, i, pa, pb);
        }
      }
      if constexpr (CL == 3 || CL == 6) { cluster_arrive_rx(); cluster_wait_al(); } else __syncthreads();
      if (tid < 128) {
        // register reallocation: the producer warpgroup gives registers to the two consumer warpgroups
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (tid == 0) {
          uint64_t pa, pb;
          asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pa));
          asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pb));
          for (int i = EARLY ? min(ST, nk) : 0; i < nk; i++) {
            const int s = i % ST, r = i / ST;
            if (r > 0) mbar_wait(&empty[s], (r - 1) & 1);
            issue(i, s, pa, pb);
          }
        }
        if (raz && tid >= 32) {
          // producer warps 1-3 zero 1/SK of the group's output tile (tokens [tt*BN, +BN) < m, features [nt*BM, +BM)),
          // arrive on the group counter and wait for the whole group (the consumers wait on zbar before adding)
          constexpr int ESZ = OUTF32 ? 4 : 2, CPZ = BM * ESZ / 16;
          const int tb0 = tt * BN, nrow = min(BN, m - tb0), tot = nrow * CPZ;
          const int e1 = WG_ZP0 ? (p == 0 ? tot : 0) : ((p + 1) * tot) / SK;
          for (int e = (p * tot) / SK + tid - 32; e < e1; e += 96) {
            const int c = e / CPZ, q = e - c * CPZ;
            *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(out) + ((size_t)(tb0 + c) * N + nt * BM) * ESZ + q * 16) =
                make_uint4(0u, 0u, 0u, 0u);
          }
          asm volatile("bar.sync 2, 96;" ::: "memory");
          if (tid == 32) {
            int old, v;
            asm volatile("fence.acq_rel.gpu;\n\tatom.add.relaxed.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + g) : "memory");
    #if WG_ZP0
            const int ep = old / SK + 1;
            if (p == 0) asm volatile("st.release.gpu.s32 [%0], %1;" :: "l"(cnt + 512 + g), "r"(ep) : "memory");
            else while (true) {
              asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(cnt + 512 + g) : "memory");
              if (v - ep >= 0) break;
              if (WG_ZSL) __nanosleep(WG_ZSL);
            }
    #else
            const int target = (old / SK + 1) * SK;
            while (true) {
              asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(cnt + g) : "memory");
              if (v - target >= 0) break;
              if (WG_ZSL) __nanosleep(WG_ZSL);
            }
    #endif
            mbar_arrive(&zbar);
          }
        }
        if constexpr (CL == 2) { cluster_sync(); cluster_arrive(); cluster_wait(); }
        if constexpr (CL == 3 || CL == 6) { cluster_arrive_rx(); cluster_wait_al(); }
        return;
      }
      asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
      const int ct = tid - 128, wg = ct >> 7, w = ct >> 5, lane = ct & 31;
    #if WG_WARM
      // warm the address translation of the split-K workspace and the output early (cold TLB after an L2 flush)
      if (SK > 1 && ct < 32) {
        const unsigned char* wsb = reinterpret_cast<const unsigned char*>(ws);
        const size_t gb = (size_t)g * SK * BN * 128 * (OUTF32 ? 4 : 2);
        asm volatile("prefetch.global.L2 [%0];" :: "l"(wsb + gb + (size_t)ct * (SK * BN * 128 * (OUTF32 ? 4 : 2) / 32)));
      }
      if (ct == 32) asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const unsigned char*>(out) + ((size_t)min(tt * BN, m - 1) * N + nt * 128) * (OUTF32 ? 4 : 2)));
      if (ct == 33) asm volatile("prefetch.global.L2 [%0];" :: "l"(cnt + g));
    #endif
      float d[NR];
    #pragma unroll
      for (int i = 0; i < NR; i++) d[i] = 0.f;
      if constexpr (CMP) {
        // this warp's escapes (weights outside the 12-bit window) in its k range, patched into the decoded fragments
        // fixed 64-entry list per (n tile, warp), sorted by key, padded with key 0xFFFFFFFF; two entries per lane
        const uint2* eg = cp.esc + (size_t)(nt * 8 + w) * ESC_CAP;
        const uint2 E0 = __ldg(eg + lane), E1 = __ldg(eg + 32 + lane);
        int ep = 0;
        uint32_t key = 0xFFFFFFFFu;
        auto ekey = [&](int e) -> uint32_t {
          const uint32_t k0 = __shfl_sync(0xFFFFFFFFu, e < 32 ? E0.x : E1.x, e & 31);
          return e < ESC_CAP ? k0 : 0xFFFFFFFFu;
        };
        uint4 aA[4], aB[4];
        auto step = [&](int i, uint4 (&a)[4], uint4 (&ap)[4]) {
          const int s = i % ST;
          mbar_wait(&full[s], (i / ST) & 1);
          if (i == 0) STAMP(1);
          const unsigned char* As = sm + s * STB;
    #pragma unroll
          for (int kk = 0; kk < 4; kk++) {
            const int o = (w * 4 + kk) * 32 + lane;
            a[kk] = decode12(*reinterpret_cast<const uint2*>(As + o * 8), *reinterpret_cast<const uint32_t*>(As + 8192 + o * 4), cp.B4);
          }
          const uint32_t kt = kb + i;
          if (i == 0) {
            ep = __popc(__ballot_sync(0xFFFFFFFFu, (E0.x >> 10) < (uint32_t)kb)) +
                 __popc(__ballot_sync(0xFFFFFFFFu, (E1.x >> 10) < (uint32_t)kb));
            key = ekey(ep);
          }
          while ((key >> 10) == kt) {
            const uint32_t val = __shfl_sync(0xFFFFFFFFu, ep < 32 ? E0.y : E1.y, ep & 31);
            if (((key >> 3) & 31) == (uint32_t)lane) {
              const int q = ((key >> 8) & 3) * 4 + ((key >> 1) & 3), hi = key & 1;
    #pragma unroll
              for (int qq = 0; qq < 16; qq++) {
                if (qq == q) {
                  uint32_t& r = (qq & 3) == 0 ? a[qq >> 2].x : (qq & 3) == 1 ? a[qq >> 2].y : (qq & 3) == 2 ? a[qq >> 2].z : a[qq >> 2].w;
                  r = hi ? ((r & 0xFFFFu) | (val << 16)) : ((r & 0xFFFF0000u) | val);
                }
              }
            }
            ep++;
            key = ekey(ep);
          }
          const uint64_t db = gdesc(sm + s * STB + ABYTES);
    #pragma unroll
          for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
          asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    #pragma unroll
          for (int kk = 0; kk < 4; kk++) wgmma_rs_bn<BN>(d, a[kk], db + 2 * kk);
          asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    #pragma unroll
          for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
          if (i > 0) {
            asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    #pragma unroll
            for (int kk = 0; kk < 4; kk++) asm volatile("" : "+r"(ap[kk].x), "+r"(ap[kk].y), "+r"(ap[kk].z), "+r"(ap[kk].w) :: "memory");
            if (lane == 0) mbar_arrive(&empty[(i - 1) % ST]);
          }
        };
        for (int i = 0; i < nk; i += 2) {
          step(i, aA, aB);
          if (i + 1 < nk) step(i + 1, aB, aA);
        }
      } else if constexpr (BM == 64) {
        for (int i = wg; i < nk; i += 2) {
          const int s = i % ST;
          mbar_wait(&full[s], (i / ST) & 1);
          if (i == 0) STAMP(1);
          const uint64_t da = gdesc(sm + s * STB), db = gdesc(sm + s * STB + ABYTES);
    #pragma unroll
          for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
          asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    #pragma unroll
          for (int k = 0; k < 4; k++) wgmma_bn<BN>(d, da + 2 * k, db + 2 * k);
          asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    #pragma unroll
          for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
          if (i >= 2) {
            asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
            if (lane == 0) mbar_arrive(&empty[(i - 2) % ST]);
          }
        }
      } else
      for (int i = 0; i < nk; i++) {
        const int s = i % ST;
        mbar_wait(&full[s], (i / ST) & 1);
        if (i == 0) STAMP(1);
        const uint64_t da = gdesc(sm + s * STB + wg * 8192), db = gdesc(sm + s * STB + ABYTES);
    #pragma unroll
        for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    #pragma unroll
        for (int k = 0; k < 4; k++) wgmma_bn<BN>(d, da + 2 * k, db + 2 * k);
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    #pragma unroll
        for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
        // keep DW wgmma groups in flight (small per-stage groups are latency-bound); release the stage DW back
        constexpr int DW = BN <= 32 ? 4 : (ST >= 6 ? 2 : 1);
        static_assert(DW <= ST - 2, "DW");
        if (i >= DW) {
          asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(DW) : "memory");
          if (lane == 0) {
            mbar_arrive(&empty[(i - DW) % ST]);
            if constexpr (CL == 3) mbar_arrive_remote(mapa(smem_u32(&empty[(i - DW) % ST]), (nt & 1) ^ 1));
            if constexpr (CL == 6) mbar_arrive_remote(mapa(smem_u32(&empty[(i - DW) % ST]), (blockIdx.x & 1) ^ 1));
          }
        }
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
      for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
      STAMP(2);
      if constexpr (CL == 3 || CL == 6) cluster_arrive_rx();          // no more remote traffic from me (wait before exit)
      asm volatile("bar.sync 1, 256;" ::: "memory");   // all consumers done with the pipeline smem

      // epilogue tile in smem: T[token][row], row stride RS elements
      constexpr int RS = BM + (OUTF32 ? 4 : 8);
      constexpr int TOFF = (CL == 2 || BM == 64) ? NJ * 256 * 16 : 0;
      constexpr int NJS = BM == 64 ? NJ / 2 : NJ;     // j groups per thread after the BM 64 exchange
      const int wr = BM == 64 ? (w & 3) : (w & 7);    // 16-row slab of this warp
      const int r0 = wr * 16 + (lane >> 2), c0 = (lane & 3) * 2;
      auto jmap = [&](int jl) { return BM == 64 ? jl + wg * NJS : jl; };
      auto put = [&](int j, float4 v) {
        const int c = j * 8 + c0;
        if constexpr (OUTF32) {
          float* T = reinterpret_cast<float*>(sm + TOFF);
          T[c * RS + r0] = v.x; T[(c + 1) * RS + r0] = v.y; T[c * RS + r0 + 8] = v.z; T[(c + 1) * RS + r0 + 8] = v.w;
        } else {
          // stmatrix .trans: 8x8 blocks (features x tokens) land as token rows of 8 features
          __nv_bfloat16* T = reinterpret_cast<__nv_bfloat16*>(sm + TOFF);
          const uint32_t addr = smem_u32(T + (j * 8 + (lane & 7)) * RS + wr * 16 + ((lane >> 3) & 1) * 8);
          asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                       :: "r"(addr), "r"(pack_bf2(v.x, v.y)), "r"(pack_bf2(v.z, v.w)) : "memory");
        }
      };
      // split-K partials: fp32 for the fp32 (router) output, bf16 (4 per thread per j) for bf16 outputs
      using PT = typename std::conditional<OUTF32, float4, uint2>::type;
      auto pk = [](float4 v) -> PT {
        if constexpr (OUTF32) return v;
        else return make_uint2(pack_bf2(v.x, v.y), pack_bf2(v.z, v.w));
      };
      constexpr int PSZ = sizeof(PT);
      PT* wsp = reinterpret_cast<PT*>(ws);
      const int SKg = CL == 2 ? SK / 2 : SK, pg = CL == 2 ? p / 2 : p;
      int jb = 0, je = NJS;
      if constexpr (BM == 64) {
        // WG0 keeps j in [0, NJ/2), WG1 keeps [NJ/2, NJ); the other half goes through smem. Sum = WG0 part + WG1 part.
        float4* X = reinterpret_cast<float4*>(sm);
        const int lt = ct & 127;
    #pragma unroll
        for (int u = 0; u < NJS; u++) {
          const int j = wg == 0 ? NJS + u : u;
          X[(u * 2 + (wg ^ 1)) * 128 + lt] = make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3]);
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");
        PT* slot = wsp + (size_t)(g * SK + p) * NJS * 256 + ct;
    #pragma unroll
        for (int u = 0; u < NJS; u++) {
          const int j = wg == 0 ? u : NJS + u;
          const float4 o = X[(u * 2 + wg) * 128 + lt];
          float4 a = make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3]);
          if (wg == 0) f4add(a, o); else { float4 t = o; f4add(t, a); a = t; }
          if (SK == 1) put(j, a); else st_cg(slot + u * 256, pk(a));
        }
      } else if constexpr (CL == 2) {
        // cluster pair = the two K-halves of one split: reduce through DSMEM, rank r owns j in [r*NJ/2, (r+1)*NJ/2)
        // each rank pushes the half of the tile its peer owns straight into the peer's smem (remote stores),
        // then adds the received half to its own registers: p0 + p1 in a fixed order.
        constexpr int H = NJ / 2;
        PT* S = reinterpret_cast<PT*>(sm);                         // my partial of the peer's half
        PT* R = reinterpret_cast<PT*>(sm + H * 256 * PSZ);         // the peer's partial of my half
        const int rank = p & 1;
        PT* slot = wsp + ((size_t)(g * SKg + pg) * NJ) * 256 + ct;
        jb = rank * H; je = jb + H;
        if (ct == 0) mbar_expect(&rbar, H * 256 * PSZ);
        cluster_sync();   // the peer is out of its main loop (its smem is free) and expects my bytes
        STAMP(3);
        if (rank == 0) {
    #pragma unroll
          for (int u = 0; u < H; u++) S[u * 256 + ct] = pk(make_float4(d[4 * (H + u)], d[4 * (H + u) + 1], d[4 * (H + u) + 2], d[4 * (H + u) + 3]));
        } else {
    #pragma unroll
          for (int u = 0; u < H; u++) S[u * 256 + ct] = pk(make_float4(d[4 * u], d[4 * u + 1], d[4 * u + 2], d[4 * u + 3]));
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("bar.sync 1, 256;" ::: "memory");
        if (ct == 0)
          asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                       :: "r"(mapa(smem_u32(R), rank ^ 1)), "r"(smem_u32(S)), "r"(H * 256 * PSZ), "r"(mapa(smem_u32(&rbar), rank ^ 1))
                       : "memory");
        mbar_wait(&rbar, 0);
        cluster_arrive();  // my peer's copy into me is done; (wait before exit: my copy into the peer is done)
        STAMP(4);
        if (rank == 0) {
    #pragma unroll
          for (int u = 0; u < H; u++) {
            float4 a = make_float4(d[4 * u], d[4 * u + 1], d[4 * u + 2], d[4 * u + 3]);
            f4add(a, upk(R[u * 256 + ct]));
            if (SKg == 1 || la == 2) put(u, a); else st_cg(slot + u * 256, pk(a));
          }
        } else {
    #pragma unroll
          for (int u = 0; u < H; u++) {
            float4 a = upk(R[u * 256 + ct]);
            f4add(a, make_float4(d[4 * (H + u)], d[4 * (H + u) + 1], d[4 * (H + u) + 2], d[4 * (H + u) + 3]));
            if (SKg == 1 || la == 2) put(H + u, a); else st_cg(slot + (H + u) * 256, pk(a));
          }
        }
      } else if (SK == 1 || la == 2) {
    #pragma unroll
        for (int j = 0; j < NJ; j++) put(j, make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3]));
      } else {
        PT* slot = wsp + (size_t)(g * SK + p) * NJS * 256;
    #pragma unroll
        for (int j = 0; j < NJ; j++) st_cg(slot + j * 256 + ct, pk(make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3])));
      }
      if (SKg > 1 && la != 2) {
        asm volatile("bar.sync 1, 256;" ::: "memory");
        STAMP(3);
        if (ct == 0) {
          int old, v;
          asm volatile("fence.acq_rel.gpu;\n\tatom.add.relaxed.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + g) : "memory");
          const int target = (old / SK + 1) * SK;
          do {
            asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(cnt + g) : "memory");
          } while (v - target < 0);
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");
        STAMP(4);
        jb = (p * NJS) / SK; je = ((p + 1) * NJS) / SK;
        const PT* src = wsp + (size_t)g * SKg * NJS * 256 + ct;
        const int tot = (je - jb) * SKg;   // items (j-major, split-minor): fixed summation order
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
        constexpr int FB = WG_FB;
    #pragma unroll 1
        for (int b0 = 0; b0 < tot; b0 += FB) {
          PT v[FB];
    #pragma unroll
          for (int u = 0; u < FB; u++) {
            const int idx = min(b0 + u, tot - 1);
            const int j = jb + idx / SKg, q = idx - (idx / SKg) * SKg;
            v[u] = __ldcg(src + (q * NJS + j) * 256);
          }
    #pragma unroll
          for (int u = 0; u < FB; u++) {
            const int idx = b0 + u;
            if (idx < tot) {
              f4add(s, upk(v[u]));
              if (idx % SKg == SKg - 1) { put(jmap(jb + idx / SKg), s); s = make_float4(0.f, 0.f, 0.f, 0.f); }
            }
          }
          if (b0 == 0) STAMP(6);
        }
      }
      const bool ra = la == 2 && SKg > 1;
      asm volatile("bar.sync 1, 256;" ::: "memory");
      STAMP(7);
      if (ra) {
        // split-K by reduction into the zeroed output (generic-proxy reds: no proxy fences needed)
        mbar_wait(&zbar, 0);
        const int tb0 = tt * BN;
        {
          // thread-issued 16-byte vector reductions: faster than per-row TMA bulk reduce ops (the per-SM bulk path is slow)
          constexpr int ESZ = OUTF32 ? 4 : 2, CPR = BM * ESZ / 16;
          const int c0r = jb * 8, nrow = min(je * 8, m - tb0) - c0r;
          for (int e = ct; e < nrow * CPR; e += 256) {
            const int c = c0r + e / CPR, q = e % CPR;
            const uint4 v = *reinterpret_cast<const uint4*>(sm + TOFF + (size_t)c * RS * ESZ + q * 16);
            unsigned char* o = reinterpret_cast<unsigned char*>(out) + ((size_t)(tb0 + c) * N + nt * BM) * ESZ + q * 16;
            if constexpr (OUTF32)
              asm volatile("red.global.v4.f32.add [%0], {%1, %2, %3, %4};" :: "l"(o), "f"(__uint_as_float(v.x)), "f"(__uint_as_float(v.y)),
                           "f"(__uint_as_float(v.z)), "f"(__uint_as_float(v.w)) : "memory");
            else
              asm volatile("red.global.v4.bf16x2.add.noftz [%0], {%1, %2, %3, %4};" :: "l"(o), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
          }
          if constexpr (CL >= 2) cluster_wait();
          return;
        }
        for (int c = jb * 8 + ct; c < je * 8; c += 256) {
          if (tb0 + c >= m) continue;
          unsigned char* o = reinterpret_cast<unsigned char*>(out) + ((size_t)(tb0 + c) * N + nt * BM) * (OUTF32 ? 4 : 2);
          const uint32_t s_ = smem_u32(sm + TOFF + (size_t)c * RS * (OUTF32 ? 4 : 2));
          if constexpr (OUTF32)
            asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" :: "l"(o), "r"(s_), "n"(BM * 4) : "memory");
          else
            asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 [%0], [%1], %2;" :: "l"(o), "r"(s_), "n"(BM * 2) : "memory");
        }
        asm volatile("cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group.read 0;" ::: "memory");
        if constexpr (CL >= 2) cluster_wait();
        return;
      }
      // coalesced copy of the tokens of j groups [jb, je) (both halves for BM 64): BM rows per token
      constexpr int CPT = BM * (OUTF32 ? 4 : 2) / 16;  // 16-byte chunks per token
      constexpr int JW = BM == 64 ? 2 : 1;
      const int tbase = tt * BN;
      for (int e = ct; e < (je - jb) * JW * 8 * CPT; e += 256) {
        const int q = e % CPT, tk = (e / CPT) % 8, r = e / (CPT * 8);
        const int c = (jb + r / JW + (r % JW) * NJS) * 8 + tk;
        if (tbase + c >= m) continue;
        uint4 v = *reinterpret_cast<const uint4*>(sm + TOFF + (size_t)c * RS * (OUTF32 ? 4 : 2) + q * 16);
        unsigned char* o = reinterpret_cast<unsigned char*>(out) + ((size_t)(tbase + c) * N + nt * BM) * (OUTF32 ? 4 : 2) + q * 16;
        *reinterpret_cast<uint4*>(o) = v;
      }
      STAMP(5);
      if constexpr (CL >= 2) cluster_wait();
    }

    typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                 CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
    static EncodeFn get_encode() {
      static EncodeFn fn = nullptr;
      if (!fn) {
        cudaDriverEntryPointQueryResult q;
        void* p = nullptr;
        TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) == cudaSuccess && p,
                    "no cuTensorMapEncodeTiled");
        fn = (EncodeFn)p;
      }
      return fn;
    }
    static CUtensorMap make_map(const void* ptr, int rows, int cols, int box_rows) {
      CUtensorMap tm;
      cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
      cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
      cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
      cuuint32_t es[2] = {1, 1};
      CUresult r = get_encode()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed ", (int)r);
      return tm;
    }

    template <int BN, int ST, bool OUTF32, int CL, bool CMP = false, int BM = 128>
    void launch_wg(const torch::Tensor& A, const torch::Tensor& x, torch::Tensor& out, torch::Tensor& ws, torch::Tensor& cnt,
                   int N, int SK, CP cp = CP{}, int KAc = 0, int LA_ARG = 0) {
      const int m = x.size(0), Kx = x.size(1), KA = CMP ? KAc : A.size(1);
      const int NTN = N / BM, TT = (m + BN - 1) / BN, G = NTN * TT * SK;
      if (!CMP) cp.wlo = reinterpret_cast<const uint8_t*>(A.data_ptr());
      TORCH_CHECK(N % BM == 0 && KA % 64 == 0 && Kx % 64 == 0 && KA % Kx == 0, "bad shape");
      TORCH_CHECK(SK == 1 || (G <= 132 && (size_t)G * BN * 128 * 4 <= (size_t)ws.numel() * 4 && NTN * TT <= cnt.numel()), "bad split");
      CUtensorMap tb = make_map(x.data_ptr(), m, Kx, (CL == 3 && !WG_NOMC) ? BN / 2 : BN);
      CUtensorMap ta = CMP ? tb : make_map(A.data_ptr(), A.size(0), KA, CL == 6 ? BM / 2 : BM);
      TORCH_CHECK(CL != 6 || TT % 2 == 0, "weight multicast needs an even number of token blocks");
      TORCH_CHECK(CL != 3 || NTN % 2 == 0, "multicast needs an even number of n tiles");
      constexpr int STB = (CMP ? 96 + BN : BM + BN) * 128;
      constexpr int EPI = BN * (BM + (OUTF32 ? 4 : 8)) * (OUTF32 ? 4 : 2);
      constexpr int EPI2 = EPI + ((CL == 2 || BM == 64) ? BN / 8 * 256 * 16 : 0);
      constexpr int SMEM = (ST * STB > EPI2 ? ST * STB : EPI2) + 1024;
      static_assert(SMEM <= 227 * 1024, "smem");
      TORCH_CHECK(CL != 2 || SK % 2 == 0, "SK % CL");
      auto kern = wg_kernel<BN, ST, OUTF32, CL, CMP, BM>;
      static bool attr = false;
      if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); attr = true; }
      cudaLaunchConfig_t lc = {};
      lc.gridDim = dim3(G);
      lc.blockDim = dim3(384);
      lc.dynamicSmemBytes = SMEM;
      lc.stream = at::cuda::getCurrentCUDAStream();
      cudaLaunchAttribute la[2];
      int na = 0;
      if (CL > 1) {
        la[na].id = cudaLaunchAttributeClusterDimension;
        la[na].val.clusterDim.x = 2; la[na].val.clusterDim.y = 1; la[na].val.clusterDim.z = 1;
        na++;
      }
      if (SK > (CL == 2 ? 2 : 1) && WG_COOP && LA_ARG != 1) { la[na].id = cudaLaunchAttributeCooperative; la[na].val.cooperative = 1; na++; }
      lc.attrs = la;
      lc.numAttrs = na;
      cudaError_t err = cudaLaunchKernelEx(&lc, kern, ta, tb, out.data_ptr(), reinterpret_cast<float4*>(ws.data_ptr<float>()),
                                           cnt.data_ptr<int>(), m, N, KA, Kx, NTN, SK,
                                           reinterpret_cast<long long*>(ws.data_ptr<float>() + ws.numel() - 4096), cp, LA_ARG);
      TORCH_CHECK(err == cudaSuccess, "wg launch failed: ", cudaGetErrorString(err));
    }

    void wg_gemm(torch::Tensor A, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t N, int64_t SK,
                 int64_t BN, int64_t CLa) {
      const bool f32 = out.scalar_type() == torch::kFloat32;
      const int CL = CLa & 15, la = CLa >> 4;
      if (CL == 6) {   // weight tile multicast over a token-block pair
        if (BN == 64 && !f32) return launch_wg<64, 8, false, 6>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
        if (BN == 64 && f32) return launch_wg<64, 8, true, 6>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
      }
      if (CL == 2) {
        if (BN == 256 && !f32) return launch_wg<256, 4, false, 2>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
        if (BN == 128 && !f32) return launch_wg<128, 6, false, 2>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
        if (BN == 128 && f32) return launch_wg<128, 6, true, 2>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
        if (BN == 32 && !f32) return launch_wg<32, 10, false, 2>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
        if (BN == 64 && !f32) return launch_wg<64, 8, false, 2>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
      }
      if (BN == 256 && !f32) return launch_wg<256, 4, false, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
      if (BN == 128 && !f32) return launch_wg<128, 6, false, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
      if (BN == 64 && !f32) return launch_wg<64, 8, false, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
      if (BN == 32 && !f32) return launch_wg<32, 10, false, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
      if (BN == 32 && f32) return launch_wg<32, 10, true, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
      if (BN == 256 && f32) return launch_wg<256, 4, true, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
      if (BN == 128 && f32) return launch_wg<128, 6, true, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
      if (BN == 64 && f32) return launch_wg<64, 8, true, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
      TORCH_CHECK(false, "no wg instance");
    }


    """.replace("WGMMA_FNS", "".join(_wgmma_fn(n) + _wgmma_rs_fn(n) for n in (32, 64, 128, 256)))

    WG_CPP = "void wg_gemm(torch::Tensor A, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t N, int64_t SK, int64_t BN, int64_t CL);"


    # router at m = 1: exact fp32 GEMV on the CUDA cores straight from the FP32 weights (no hi/lo split)
    RG_SRC = r"""
    #include <torch/extension.h>
    #include <ATen/cuda/CUDAContext.h>
    #include <cuda_bf16.h>
    __device__ __forceinline__ float4 ldg_f4(const float* p) {
      float4 r;
      asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
      return r;
    }
    __device__ __forceinline__ float bl(uint32_t v) { return __uint_as_float(v << 16); }
    __device__ __forceinline__ float bh(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }
    // out[t][r] = sum_k x[t][k] * W[r][k] in fp32; CTA = RPC rows, 16 warps split K, lane = 16 consecutive k
    template <int MT, int RPC>
    __global__ void __launch_bounds__(512, 1) rgemv(const float* __restrict__ W, const __nv_bfloat16* __restrict__ x,
                                                    float* __restrict__ out, int m, int N, int K) {
      const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
      const int r0 = blockIdx.x * RPC;
      const int kw = K / 16, k0 = w * kw + lane * 16;
      float acc[RPC][MT];
    #pragma unroll
      for (int r = 0; r < RPC; r++)
    #pragma unroll
        for (int t = 0; t < MT; t++) acc[r][t] = 0.f;
      for (int kc = 0; kc < kw; kc += 512) {
        float4 wv[RPC][4];
    #pragma unroll
        for (int r = 0; r < RPC; r++)
    #pragma unroll
          for (int q = 0; q < 4; q++) wv[r][q] = ldg_f4(W + (size_t)(r0 + r) * K + k0 + kc + 4 * q);
        uint4 xv[MT][2];
    #pragma unroll
        for (int t = 0; t < MT; t++) {
          const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)min(t, m - 1) * K + k0 + kc);
          xv[t][0] = __ldg(xp); xv[t][1] = __ldg(xp + 1);
        }
    #pragma unroll
        for (int t = 0; t < MT; t++) {
          const uint32_t u[8] = {xv[t][0].x, xv[t][0].y, xv[t][0].z, xv[t][0].w, xv[t][1].x, xv[t][1].y, xv[t][1].z, xv[t][1].w};
    #pragma unroll
          for (int r = 0; r < RPC; r++) {
            const float* wf = reinterpret_cast<const float*>(&wv[r][0]);
            float a = acc[r][t];
    #pragma unroll
            for (int e = 0; e < 8; e++) { a = fmaf(bl(u[e]), wf[2 * e], a); a = fmaf(bh(u[e]), wf[2 * e + 1], a); }
            acc[r][t] = a;
          }
        }
      }
      __shared__ float red[16][RPC * MT];
    #pragma unroll
      for (int r = 0; r < RPC; r++)
    #pragma unroll
        for (int t = 0; t < MT; t++) {
          float v = acc[r][t];
    #pragma unroll
          for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
          if (lane == 0) red[w][r * MT + t] = v;
        }
      __syncthreads();
      if (threadIdx.x < RPC * MT) {
        const int r = threadIdx.x / MT, t = threadIdx.x % MT;
        float s = 0.f;
    #pragma unroll
        for (int q = 0; q < 16; q++) s += red[q][threadIdx.x];
        if (t < m) out[(size_t)t * N + r0 + r] = s;
      }
    }
    void rg(torch::Tensor W, torch::Tensor x, torch::Tensor out) {
      const int m = x.size(0), K = x.size(1), N = W.size(0);
      auto st = at::cuda::getCurrentCUDAStream();
      auto* wp = W.data_ptr<float>(); auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()); auto* op = out.data_ptr<float>();
      TORCH_CHECK(m == 1 && N % 2 == 0 && K % 8192 == 0, "rg: m == 1 only");
      rgemv<1, 1><<<N, 512, 0, st>>>(wp, xp, op, m, N, K);
    }
    """
    _rg = None
    _cg = None
    _fk = None

    # 2 <= m <= 16 BF16 layers: full-K mma.sync GEMV from the 12-bit weights (no split-K across CTAs).
    # (layer, m class) -> tiles of 16 rows per CTA; 16 warps split K
    # router 2 <= m <= 32: hi + lo 12-bit streams, CTA = 16 rows x 1/_FKR_SK of K, atomics into a zeroed fp32 output
    _FKR_SK = 8
    FKR_SRC = r"""
    #include <torch/extension.h>
    #include <ATen/cuda/CUDAContext.h>
    #include <cuda_bf16.h>
    #include <stdint.h>
    __device__ __forceinline__ uint4 dec12(uint2 lo, uint32_t nb, uint32_t B4) {
      uint32_t X0 = nb & 0x0F0F0F0Fu, X1 = (nb >> 4) & 0x0F0F0F0Fu;
      uint32_t H0 = ((X0 << 4) & 0x80808080u) | ((X0 & 0x07070707u) + B4);
      uint32_t H1 = ((X1 << 4) & 0x80808080u) | ((X1 & 0x07070707u) + B4);
      uint4 r;
      r.x = __byte_perm(lo.x, H0, 0x5140); r.y = __byte_perm(lo.x, H0, 0x7362);
      r.z = __byte_perm(lo.y, H1, 0x5140); r.w = __byte_perm(lo.y, H1, 0x7362);
      return r;
    }
    __device__ __forceinline__ void mma2(float4& c, const uint4& a, uint32_t b0, uint32_t b1) {
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
    }
    // router (fp32 W as bf16 hi + lo, both 12-bit): CTA (tile, p) = 16 rows x k range p of SK; virtual warp vw = p*16 + w
    // streams [tile][vw][step][lane] for hi and lo; partial sums are atomically added into a zeroed fp32 output.
    template <int MF, int NS>
    __global__ void __launch_bounds__(544, 1) fkr(const uint2* __restrict__ loh, const uint32_t* __restrict__ nbh,
                                                  const uint2* __restrict__ lol, const uint32_t* __restrict__ nbl,
                                                  const int2* __restrict__ esch, const int2* __restrict__ escl,
                                                  uint32_t B4h, uint32_t B4l, const __nv_bfloat16* __restrict__ x,
                                                  float* __restrict__ out, int* __restrict__ cnt, int m, int N, int K, int SK) {
      const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
      const int tile = blockIdx.x / SK, p = blockIdx.x % SK;
      __shared__ float4 red[16][MF][32];
      if (w == 16) {
        // service warp: zero 1/SK of the tile's output, then wait until the whole group has zeroed (epoch counter)
        const int tot = m * 4, e1 = ((p + 1) * tot) / SK;
        for (int e = (p * tot) / SK + lane; e < e1; e += 32)
          reinterpret_cast<float4*>(out + (size_t)(e >> 2) * N + tile * 16)[e & 3] = make_float4(0.f, 0.f, 0.f, 0.f);
        __threadfence();
        __syncwarp();
        if (lane == 0) {
          int old, v;
          asm volatile("fence.acq_rel.gpu;\n\tatom.add.relaxed.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + tile) : "memory");
          const int target = (old / SK + 1) * SK;
          while (true) {
            asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(cnt + tile) : "memory");
            if (v - target >= 0) break;
            __nanosleep(128);
          }
        }
        __syncwarp();
      } else {
      const int vw = p * 16 + w, NVW = SK * 16;
      const int g = lane >> 2, t = lane & 3;
      const size_t wb = ((size_t)tile * NVW + vw) * NS * 32 + lane;
      const int k0 = vw * NS * 16;
      const int2 eh = esch[((size_t)tile * NVW + vw) * 32 + lane];
      const int2 el = escl[((size_t)tile * NVW + vw) * 32 + lane];
      const uint4* xr[MF];
    #pragma unroll
      for (int f = 0; f < MF; f++)
        xr[f] = reinterpret_cast<const uint4*>(x + (size_t)min(f * 8 + g, m - 1) * K + k0 + 8 * t);
      float4 acc[MF];
    #pragma unroll
      for (int f = 0; f < MF; f++) acc[f] = make_float4(0.f, 0.f, 0.f, 0.f);
      // escapes of the hi and lo lists: one extra 16-slot mma block each (entry {r << 20 | k, exact | -clamped << 16});
      // lane t takes slots 2t, 2t+1, 2t+8, 2t+9 by shuffles, builds A itself, B = x at the slot's k
      auto ebuild = [&](const int2 e, int ob, uint4& AE, uint4& AC, int* kc) {
        uint32_t ye[4];
        int rc[4];
    #pragma unroll
        for (int c = 0; c < 4; c++) {
          const int sl = ob + 2 * t + (c & 1) + (c >> 1) * 8;
          const int ex = __shfl_sync(0xFFFFFFFFu, e.x, sl);
          ye[c] = (uint32_t)__shfl_sync(0xFFFFFFFFu, e.y, sl);
          rc[c] = (int)((uint32_t)ex >> 20);
          kc[c] = ex & 0xFFFFF;
        }
        auto pk = [&](int c0, int row, int sh) -> uint32_t {
          const uint32_t l0 = rc[c0] == row ? ((ye[c0] >> sh) & 0xFFFFu) : 0u;
          const uint32_t h0 = rc[c0 + 1] == row ? ((ye[c0 + 1] >> sh) & 0xFFFFu) : 0u;
          return l0 | (h0 << 16);
        };
        AE = make_uint4(pk(0, g, 0), pk(0, g + 8, 0), pk(2, g, 0), pk(2, g + 8, 0));
        AC = make_uint4(pk(0, g, 16), pk(0, g + 8, 16), pk(2, g, 16), pk(2, g + 8, 16));
      };
      const unsigned short* xu = reinterpret_cast<const unsigned short*>(x);
      auto eapply = [&](const int2 e, int ob, const unsigned short* xs) {
        uint4 aE, aC;
        int kc[4];
        ebuild(e, ob, aE, aC, kc);
    #pragma unroll
        for (int f = 0; f < MF; f++) {
          const unsigned short* xb = xu + (size_t)min(f * 8 + g, m - 1) * K;
          uint32_t b0, b1;
          if (xs) {
            b0 = (uint32_t)xs[4 * f] | ((uint32_t)xs[4 * f + 1] << 16);
            b1 = (uint32_t)xs[4 * f + 2] | ((uint32_t)xs[4 * f + 3] << 16);
          } else {
            b0 = (uint32_t)__ldg(xb + kc[0]) | ((uint32_t)__ldg(xb + kc[1]) << 16);
            b1 = (uint32_t)__ldg(xb + kc[2]) | ((uint32_t)__ldg(xb + kc[3]) << 16);
          }
          mma2(acc[f], aE, b0, b1);
          mma2(acc[f], aC, b0, b1);
        }
      };
      unsigned short xsh[MF * 4], xsl[MF * 4];
      auto epf = [&]() {
        int kh_[4], kl_[4];
        uint4 d0, d1;
        ebuild(eh, 0, d0, d1, kh_);
        ebuild(el, 0, d0, d1, kl_);
    #pragma unroll
        for (int f = 0; f < MF; f++) {
          const unsigned short* xb = xu + (size_t)min(f * 8 + g, m - 1) * K;
    #pragma unroll
          for (int c = 0; c < 4; c++) { xsh[4 * f + c] = __ldg(xb + kh_[c]); xsl[4 * f + c] = __ldg(xb + kl_[c]); }
        }
      };
    #pragma unroll
      for (int j = 0; j < NS / 2; j++) {
        if (j == NS / 2 - 1) epf();
        uint4 xv[MF];
    #pragma unroll
        for (int f = 0; f < MF; f++) xv[f] = __ldg(xr[f] + j * 4);
    #pragma unroll
        for (int h = 0; h < 2; h++) {
          const int s = 2 * j + h;
          const uint4 ah = dec12(__ldcs(loh + wb + s * 32), __ldcs(nbh + wb + s * 32), B4h);
          const uint4 al = dec12(__ldcs(lol + wb + s * 32), __ldcs(nbl + wb + s * 32), B4l);
    #pragma unroll
          for (int f = 0; f < MF; f++) {
            mma2(acc[f], ah, h ? xv[f].z : xv[f].x, h ? xv[f].w : xv[f].y);
            mma2(acc[f], al, h ? xv[f].z : xv[f].x, h ? xv[f].w : xv[f].y);
          }
        }
      }
      eapply(eh, 0, xsh);
      eapply(el, 0, xsl);
      if (((uint32_t)__shfl_sync(0xFFFFFFFFu, eh.x, 16) >> 20) < 16) eapply(eh, 16, nullptr);   // rare: > 16 escapes
      if (((uint32_t)__shfl_sync(0xFFFFFFFFu, el.x, 16) >> 20) < 16) eapply(el, 16, nullptr);
    #pragma unroll
      for (int f = 0; f < MF; f++) red[w][f][lane] = acc[f];
      }
      __syncthreads();
      for (int i = threadIdx.x; i < MF * 32; i += 512) {
        const int f = i / 32, l = i % 32;
        float4 s = red[0][f][l];
    #pragma unroll
        for (int q = 1; q < 16; q++) { const float4 v = red[q][f][l]; s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w; }
        const int row = tile * 16 + (l >> 2), t0 = f * 8 + 2 * (l & 3);
        if (t0 < m) { atomicAdd(out + (size_t)t0 * N + row, s.x); atomicAdd(out + (size_t)t0 * N + row + 8, s.z); }
        if (t0 + 1 < m) { atomicAdd(out + (size_t)(t0 + 1) * N + row, s.y); atomicAdd(out + (size_t)(t0 + 1) * N + row + 8, s.w); }
      }
    }
    void fkr_run(torch::Tensor loh, torch::Tensor nbh, torch::Tensor lol, torch::Tensor nbl, torch::Tensor esch, torch::Tensor escl,
                 int64_t B4h, int64_t B4l, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, int64_t SK) {
      const int K = x.size(1), m = x.size(0), N = out.size(1);
      TORCH_CHECK(N / 16 <= cnt.numel() && N / 16 * SK <= 132, "fkr: bad split");
      const int MF = (m + 7) / 8;
      const int NS = K / 16 / (16 * SK);
      auto st = at::cuda::getCurrentCUDAStream();
    #define FKR_CASE(MFV, NSV) \
      if (MF == MFV && NS == NSV) { \
          cudaLaunchConfig_t lc = {}; lc.gridDim = dim3(N / 16 * SK); lc.blockDim = dim3(544); lc.stream = st; \
          lc.attrs = nullptr; lc.numAttrs = 0;  /* 128 CTAs of 544 threads on 132 SMs are all co-resident */ \
          cudaError_t err = cudaLaunchKernelEx(&lc, fkr<MFV, NSV>, \
          reinterpret_cast<const uint2*>(loh.data_ptr()), reinterpret_cast<const uint32_t*>(nbh.data_ptr()), \
          reinterpret_cast<const uint2*>(lol.data_ptr()), reinterpret_cast<const uint32_t*>(nbl.data_ptr()), \
          reinterpret_cast<const int2*>(esch.data_ptr()), reinterpret_cast<const int2*>(escl.data_ptr()), (uint32_t)B4h, (uint32_t)B4l, \
          reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), out.data_ptr<float>(), cnt.data_ptr<int>(), m, N, K, (int)SK); \
          TORCH_CHECK(err == cudaSuccess, "fkr launch failed: ", cudaGetErrorString(err)); return; }
      FKR_CASE(1, 4) FKR_CASE(2, 4) FKR_CASE(4, 4) FKR_CASE(1, 8) FKR_CASE(2, 8) FKR_CASE(4, 8) FKR_CASE(1, 2) FKR_CASE(2, 2) FKR_CASE(4, 2)
      TORCH_CHECK(false, "no fkr instance");
    }
    """



    # (TPC, NW, KSP): CTA = TPC 16-row tiles x K/KSP, NW warps; KSP = 2 runs the two K halves as a cluster pair (DSMEM reduce)
    _FKCFG = {("qkv_gate", 8): (3, 24, 2), ("o", 8): (4, 16, 1), ("pooler", 8): (2, 16, 1), ("unpooler", 8): (1, 16, 2),
              ("qkv_gate", 16): (3, 12, 2), ("o", 16): (4, 16, 1), ("pooler", 16): (2, 16, 1), ("unpooler", 16): (4, 16, 1)}
    FKXS_SRC = r"""
    #include <torch/extension.h>
    #include <cuda_bf16.h>
    __nv_bfloat16* g_p = nullptr;   // XS: permuted, gained BF16 copy of the fk2 output (nullptr: off)
    float* g_s = nullptr;           // XS: per-token sum of squares of the BF16 output (atomic adds)
    const float* g_g = nullptr;     // XS: gain
    void fk2_xs(torch::Tensor p, torch::Tensor s, torch::Tensor g) {
      g_p = p.numel() ? (__nv_bfloat16*)p.data_ptr() : nullptr;
      g_s = s.numel() ? s.data_ptr<float>() : nullptr;
      g_g = g.numel() ? g.data_ptr<float>() : nullptr;
    }
    """

    FK2_SRC = r"""
    #ifndef FK_SVCNS
    #define FK_SVCNS 64
    #endif
    #include <torch/extension.h>
    #include <ATen/cuda/CUDAContext.h>
    #include <cuda_bf16.h>
    #include <stdint.h>

    template <typename... ExpT, typename... ActT>
    static void pdl_launch(void (*kern)(ExpT...), dim3 g, dim3 b, size_t smem, cudaStream_t st, ActT&&... args) {
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = g; cfg.blockDim = b; cfg.dynamicSmemBytes = smem; cfg.stream = st;
      cudaLaunchAttribute at[1];
      at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      at[0].val.programmaticStreamSerializationAllowed = 1;
      cfg.attrs = at; cfg.numAttrs = 1;
      cudaLaunchKernelEx(&cfg, kern, std::forward<ActT>(args)...);
    }
    #ifndef FK_PF
    #define FK_PF 8
    #endif
    __device__ __forceinline__ uint4 dec12(uint2 lo, uint32_t nb, uint32_t B4) {
      uint32_t X0 = nb & 0x0F0F0F0Fu, X1 = (nb >> 4) & 0x0F0F0F0Fu;
      uint32_t H0 = ((X0 << 4) & 0x80808080u) | ((X0 & 0x07070707u) + B4);
      uint32_t H1 = ((X1 << 4) & 0x80808080u) | ((X1 & 0x07070707u) + B4);
      uint4 r;
      r.x = __byte_perm(lo.x, H0, 0x5140); r.y = __byte_perm(lo.x, H0, 0x7362);
      r.z = __byte_perm(lo.y, H1, 0x5140); r.w = __byte_perm(lo.y, H1, 0x7362);
      return r;
    }
    __device__ __forceinline__ void mma2(float4& c, const uint4& a, uint32_t b0, uint32_t b1) {
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
    }
    // streams [cta][warp][step][lane]; esc [cta][warp][32] int2 {r << 20 | k, exact bits | -clamped bits << 16}, r = 0xFFF unused
    // RT (router): W = [hi | lo * 2^S] along K (Kc = 2K); K parts in the lo half read x at k - K and scale by lsc = 2^-S;
    // fp32 output
    template <int MF, int TPC, int NW, int NS, int KSP, bool RT = false>
    __global__ void __launch_bounds__(NW * 32 + (NS >= FK_SVCNS ? 32 : 0), NW <= 8 ? 2 : 1) fk2(const uint2* __restrict__ lo, const uint32_t* __restrict__ nb,
                                                      const int2* __restrict__ esc, uint32_t B4,
                                                      const __nv_bfloat16* __restrict__ x, void* __restrict__ outv,
                                                      int m, int N, int K, float lsc,
                                                      __nv_bfloat16* __restrict__ xsp, float* __restrict__ xss, const float* __restrict__ xsg) {
      __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(outv);
      constexpr int WKS = NW / TPC;
      static_assert(KSP == 1 || TPC * MF * 32 <= NW * 32, "one reduced element per thread");
      const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
      const int tile = w % TPC, ks = w / TPC;
      const int g = lane >> 2, t = lane & 3;
      // KSP > 1: cluster of KSP CTAs = the K parts of tile group blockIdx.x / KSP; streams are packed per CTA
      const int half = KSP > 1 ? (int)(blockIdx.x % KSP) : 0, grp = KSP > 1 ? (int)(blockIdx.x / KSP) : (int)blockIdx.x;
      const int Kc = RT ? 2 * K : K;
      const int kh0 = half * (Kc / KSP), kh = RT ? half * (K / KSP) : kh0;   // kh: x column of this K part (RT: virtual k interleaves hi/lo per 32)
      __shared__ __align__(8) uint64_t xbar_;
      if constexpr (KSP > 1) {
        if (threadIdx.x == 0) {
          constexpr int TOT_ = TPC * MF * 32;
          const int own_ = (TOT_ - half + KSP - 1) / KSP;   // elements i < TOT_ with i % KSP == half
          const uint32_t xb_ = (uint32_t)__cvta_generic_to_shared(&xbar_);
          asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(xb_) : "memory");
          asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(xb_), "r"((KSP - 1) * own_ * 16) : "memory");
        }
        asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
      }
      constexpr bool SVC = NS >= FK_SVCNS;
      const size_t wb = ((size_t)blockIdx.x * NW + w) * NS * 32 + lane;
      const int k0 = kh + ks * NS * 16 / (RT ? 2 : 1);
      constexpr int ECAP = 256;
      __shared__ float4 red[NW][MF][32];
      __shared__ float4 xch[KSP > 1 ? KSP : 1][KSP > 1 ? TPC * MF * 32 : 1];
      __shared__ float corr[TPC][16][MF * 8];
      __shared__ int2 elist[ECAP];
      if constexpr (!SVC) {
      const size_t wb = ((size_t)blockIdx.x * NW + w) * NS * 32 + lane;
      const int k0 = kh + ks * NS * 16 / (RT ? 2 : 1);
      const int2 e = esc[((size_t)blockIdx.x * NW + w) * 32 + lane];
      constexpr int PF = ((MF == 1 && NW == 16 && NS == 16 && KSP == 1 && !RT) || (MF == 1 && TPC == 2 && NW == 16 && NS == 64 && KSP == 1 && !RT)) ? 16 : (NS < FK_PF ? NS : FK_PF);
      uint2 pl[PF]; uint32_t pn[PF];
    #pragma unroll
      for (int i = 0; i < PF; i++) { pl[i] = __ldcs(lo + wb + i * 32); pn[i] = __ldcs(nb + wb + i * 32); }
      asm volatile("griddepcontrol.wait;" ::: "memory");
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      const uint4* xr[MF];
    #pragma unroll
      for (int f = 0; f < MF; f++)
        xr[f] = reinterpret_cast<const uint4*>(x + (size_t)min(f * 8 + g, m - 1) * K + k0 + 8 * t);
      float4 acc[MF], accl[MF];
    #pragma unroll
      for (int f = 0; f < MF; f++) { acc[f] = make_float4(0.f, 0.f, 0.f, 0.f); accl[f] = acc[f]; }
      // escapes: one extra 16-slot mma block per warp. esc entry {r << 20 | k, exact bits | (-clamped bits) << 16};
      // lane t takes slots 2t, 2t+1, 2t+8, 2t+9 by shuffles and builds the A fragments (exact, -clamped) itself; B = x at
      // the slot's k, gathered mid-loop and not consumed until after the loop
      unsigned short xs0[MF * 4];
      uint4 aE, aC;
      auto ebuild = [&](int ob, uint4& AE, uint4& AC, int* kc) {
        uint32_t ye[4];
        int rc[4];
    #pragma unroll
        for (int c = 0; c < 4; c++) {
          const int sl = ob + 2 * t + (c & 1) + (c >> 1) * 8;
          const int ex = __shfl_sync(0xFFFFFFFFu, e.x, sl);
          ye[c] = (uint32_t)__shfl_sync(0xFFFFFFFFu, e.y, sl);
          rc[c] = (int)((uint32_t)ex >> 20);
          kc[c] = (ex & 0xFFFFF) + kh;
        }
        auto pk = [&](int c0, int row, int sh) -> uint32_t {
          const uint32_t l0 = rc[c0] == row ? ((ye[c0] >> sh) & 0xFFFFu) : 0u;
          const uint32_t h0 = rc[c0 + 1] == row ? ((ye[c0 + 1] >> sh) & 0xFFFFu) : 0u;
          return l0 | (h0 << 16);
        };
        AE = make_uint4(pk(0, g, 0), pk(0, g + 8, 0), pk(2, g, 0), pk(2, g + 8, 0));
        AC = make_uint4(pk(0, g, 16), pk(0, g + 8, 16), pk(2, g, 16), pk(2, g + 8, 16));
      };
      auto epf = [&]() {
        int kc[4];
        ebuild(0, aE, aC, kc);
        // slots 8..15 (lane components 2, 3) exist only if the warp has more than 8 escapes (warp-uniform)
        const bool hi8 = ((uint32_t)__shfl_sync(0xFFFFFFFFu, e.x, 8) >> 20) < 16;
        const unsigned short* xu = reinterpret_cast<const unsigned short*>(x);
    #pragma unroll
        for (int f = 0; f < MF; f++) {
          const unsigned short* xb = xu + (size_t)min(f * 8 + g, m - 1) * K;
    #pragma unroll
          for (int c = 0; c < 4; c++) xs0[4 * f + c] = (c < 2 || hi8) ? __ldg(xb + kc[c]) : (unsigned short)0;
        }
      };
      uint4 xv[MF];
    #pragma unroll
      for (int j = 0; j < NS / 2; j++) {
        if (j == (NS / 2 > 8 ? 8 : 0)) epf();
        if (!RT || (j & 1) == 0) {
    #pragma unroll
          for (int f = 0; f < MF; f++) xv[f] = __ldg(xr[f] + (RT ? j / 2 : j) * 4);       // 32 k per j: lane t holds k 8t..8t+7
        }
    #pragma unroll
        for (int h = 0; h < 2; h++) {
          const int s = 2 * j + h;
          const uint4 a = s < PF ? dec12(pl[s < PF ? s : 0], pn[s < PF ? s : 0], B4)
                                 : dec12(__ldcs(lo + wb + s * 32), __ldcs(nb + wb + s * 32), B4);
    #pragma unroll
          for (int f = 0; f < MF; f++) {
            if (RT && (j & 1)) mma2(accl[f], a, h ? xv[f].z : xv[f].x, h ? xv[f].w : xv[f].y);
            else mma2(acc[f], a, h ? xv[f].z : xv[f].x, h ? xv[f].w : xv[f].y);
          }
        }
      }
      {
    #pragma unroll
        for (int f = 0; f < MF; f++) {
          const uint32_t b0 = (uint32_t)xs0[4 * f] | ((uint32_t)xs0[4 * f + 1] << 16);
          const uint32_t b1 = (uint32_t)xs0[4 * f + 2] | ((uint32_t)xs0[4 * f + 3] << 16);
          mma2(acc[f], aE, b0, b1);
          mma2(acc[f], aC, b0, b1);
        }
        if (((uint32_t)__shfl_sync(0xFFFFFFFFu, e.x, 16) >> 20) < 16) {   // rare: more than 16 escapes in this warp
          uint4 a1, c1;
          int kc[4];
          ebuild(16, a1, c1, kc);
          const unsigned short* xu = reinterpret_cast<const unsigned short*>(x);
    #pragma unroll
          for (int f = 0; f < MF; f++) {
            const unsigned short* xb = xu + (size_t)min(f * 8 + g, m - 1) * K;
            const uint32_t b0 = (uint32_t)__ldg(xb + kc[0]) | ((uint32_t)__ldg(xb + kc[1]) << 16);
            const uint32_t b1 = (uint32_t)__ldg(xb + kc[2]) | ((uint32_t)__ldg(xb + kc[3]) << 16);
            mma2(acc[f], a1, b0, b1);
            mma2(acc[f], c1, b0, b1);
          }
        }
      }
      if (RT) {
    #pragma unroll
        for (int f = 0; f < MF; f++) { acc[f].x += lsc * accl[f].x; acc[f].y += lsc * accl[f].y; acc[f].z += lsc * accl[f].z; acc[f].w += lsc * accl[f].w; }
      }
    #pragma unroll
      for (int f = 0; f < MF; f++) red[w][f][lane] = acc[f];
      } else
      if (w < NW) {
        constexpr int PF = ((MF == 1 && NW == 16 && NS == 16 && KSP == 1 && !RT) || (MF == 1 && TPC == 2 && NW == 16 && NS == 64 && KSP == 1 && !RT)) ? 16 : (NS < FK_PF ? NS : FK_PF);
        uint2 pl[PF]; uint32_t pn[PF];
    #pragma unroll
        for (int i = 0; i < PF; i++) { pl[i] = __ldcs(lo + wb + i * 32); pn[i] = __ldcs(nb + wb + i * 32); }
        asm volatile("griddepcontrol.wait;" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        const uint4* xr[MF];
    #pragma unroll
        for (int f = 0; f < MF; f++)
          xr[f] = reinterpret_cast<const uint4*>(x + (size_t)min(f * 8 + g, m - 1) * K + k0 + 8 * t);
        float4 acc[MF];
    #pragma unroll
        for (int f = 0; f < MF; f++) acc[f] = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
        for (int j = 0; j < NS / 2; j++) {
          uint4 xv[MF];
    #pragma unroll
          for (int f = 0; f < MF; f++) xv[f] = __ldg(xr[f] + j * 4);       // 32 k per j: lane t holds k 8t..8t+7
    #pragma unroll
          for (int h = 0; h < 2; h++) {
            const int s = 2 * j + h;
            const uint4 a = s < PF ? dec12(pl[s < PF ? s : 0], pn[s < PF ? s : 0], B4)
                                 : dec12(__ldcs(lo + wb + s * 32), __ldcs(nb + wb + s * 32), B4);
    #pragma unroll
            for (int f = 0; f < MF; f++) mma2(acc[f], a, h ? xv[f].z : xv[f].x, h ? xv[f].w : xv[f].y);
          }
        }
        static_assert(!RT, "RT (router) uses the in-warp escape path");
    #pragma unroll
        for (int f = 0; f < MF; f++) red[w][f][lane] = acc[f];
      } else {
        // service warp: exact escape corrections (exact - clamped) * x into corr[tile][row][token]
        float* cz = &corr[0][0][0];
        for (int i = lane; i < TPC * 16 * MF * 8; i += 32) cz[i] = 0.f;
        int2 ev[NW];
    #pragma unroll
        for (int q = 0; q < NW; q++) ev[q] = __ldg(esc + ((size_t)blockIdx.x * NW + q) * 32 + lane);
        int n = 0;
    #pragma unroll
        for (int q = 0; q < NW; q++) {
          const bool v = ((uint32_t)ev[q].x >> 20) < 16;
          const unsigned msk = __ballot_sync(0xFFFFFFFFu, v);
          if (v) {
            const int pos = n + __popc(msk & ((1u << lane) - 1u));
            const uint32_t ye = (uint32_t)ev[q].y;
            float d = __uint_as_float(ye << 16) + __uint_as_float(ye & 0xFFFF0000u);
            if (pos < ECAP) elist[pos] = make_int2(((q % TPC) << 24) | (ev[q].x & 0xF00000) | ((ev[q].x & 0xFFFFF) + kh), __float_as_int(d));
          }
          n += __popc(msk);
        }
        n = min(n, ECAP);
        __syncwarp();
        asm volatile("griddepcontrol.wait;" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        const unsigned short* xu = reinterpret_cast<const unsigned short*>(x);
        const int tot = n * m;
        for (int p0 = 0; p0 < tot; p0 += 32 * 8) {
          float xs[8], ds[8];
          int ix[8];
    #pragma unroll
          for (int u = 0; u < 8; u++) {
            const int p = p0 + u * 32 + lane;
            const int pc = p < tot ? p : tot - 1;
            const int ei = pc / m, tk = pc - ei * m;
            const int2 en = elist[ei];
            const int kc = en.x & 0xFFFFF;
            ix[u] = p < tot ? ((((en.x >> 24) * 16 + ((en.x >> 20) & 15)) * (MF * 8)) + tk) : -1;
            ds[u] = __int_as_float(en.y);
            xs[u] = __uint_as_float((uint32_t)__ldg(xu + (size_t)tk * K + kc) << 16);
          }
    #pragma unroll
          for (int u = 0; u < 8; u++) if (ix[u] >= 0) atomicAdd(cz + ix[u], ds[u] * xs[u]);
        }
      }
      __syncthreads();
      if constexpr (KSP > 1) {
        // reduce the CTA's partial, send the elements other ranks own (owner i % KSP) into their smem, sum the received ones
        const int i = threadIdx.x;
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
        const int ti = i / (MF * 32), f = (i / 32) % MF, l = i % 32;
        if (i < TPC * MF * 32) {
          s = red[ti][f][l];
    #pragma unroll
          for (int q = 1; q < WKS; q++) { const float4 v = red[q * TPC + ti][f][l]; s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w; }
          const int gr = l >> 2, tc = f * 8 + 2 * (l & 3);
          if constexpr (SVC) { s.x += corr[ti][gr][tc]; s.y += corr[ti][gr][tc + 1]; s.z += corr[ti][gr + 8][tc]; s.w += corr[ti][gr + 8][tc + 1]; }
        }
        asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        if (i < TPC * MF * 32 && (i % KSP) != half) {
          uint32_t ra;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"((uint32_t)__cvta_generic_to_shared(&xch[half][i])), "r"(i % KSP));
          uint32_t rb_;
          asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb_) : "r"((uint32_t)__cvta_generic_to_shared(&xbar_)), "r"(i % KSP));
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                       :: "r"(ra), "f"(s.x), "f"(s.y), "f"(s.z), "f"(s.w), "r"(rb_) : "memory");
        }
        if (i < TPC * MF * 32 && (i % KSP) == half) {
          asm volatile("{\n\t.reg .pred P1;\n\tXW_LAB:\n\t"
                       "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], 0;\n\t"
                       "@P1 bra XW_DONE;\n\tbra XW_LAB;\n\tXW_DONE:\n\t}" :: "r"((uint32_t)__cvta_generic_to_shared(&xbar_)) : "memory");
    #pragma unroll
          for (int q = 0; q < KSP; q++) {
            if (q == half) continue;
            const float4 v = xch[q][i];
            s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
          }
          const int row = (grp * TPC + ti) * 16 + (l >> 2), t0 = f * 8 + 2 * (l & 3);
          if constexpr (RT) {
            float* of = reinterpret_cast<float*>(outv);
            if (t0 < m) { of[(size_t)t0 * N + row] = s.x; of[(size_t)t0 * N + row + 8] = s.z; }
            if (t0 + 1 < m) { of[(size_t)(t0 + 1) * N + row] = s.y; of[(size_t)(t0 + 1) * N + row + 8] = s.w; }
          } else {
            if (t0 < m) { out[(size_t)t0 * N + row] = __float2bfloat16(s.x); out[(size_t)t0 * N + row + 8] = __float2bfloat16(s.z); }
            if (t0 + 1 < m) { out[(size_t)(t0 + 1) * N + row] = __float2bfloat16(s.y); out[(size_t)(t0 + 1) * N + row + 8] = __float2bfloat16(s.w); }
          }
        }
        return;
      }
      for (int i = threadIdx.x; i < TPC * MF * 32 && threadIdx.x < NW * 32; i += NW * 32) {
        const int ti = i / (MF * 32), f = (i / 32) % MF, l = i % 32;
        float4 s = red[ti][f][l];
    #pragma unroll
        for (int q = 1; q < WKS; q++) { const float4 v = red[q * TPC + ti][f][l]; s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w; }
        if constexpr (SVC) {
          const int gr = l >> 2, tc = f * 8 + 2 * (l & 3);
          s.x += corr[ti][gr][tc]; s.y += corr[ti][gr][tc + 1]; s.z += corr[ti][gr + 8][tc]; s.w += corr[ti][gr + 8][tc + 1];
        }
        const int row = (grp * TPC + ti) * 16 + (l >> 2), t0 = f * 8 + 2 * (l & 3);
        if (t0 < m) { out[(size_t)t0 * N + row] = __float2bfloat16(s.x); out[(size_t)t0 * N + row + 8] = __float2bfloat16(s.z); }
        if (t0 + 1 < m) { out[(size_t)(t0 + 1) * N + row] = __float2bfloat16(s.y); out[(size_t)(t0 + 1) * N + row + 8] = __float2bfloat16(s.w); }
        if (xsp != nullptr) {   // XS: GEMM1's K-interleaved order, x gain, BF16; per-token sum of squares
          auto pos = [](int k) { const int n = k & 511; return (k & ~511) + 64 * (2 * (n >> 7) + ((n >> 3) & 1)) + 8 * (n & 7) + 4 * ((n >> 6) & 1) + ((n >> 4) & 3); };
          const float ga = xsg[row], gb = xsg[row + 8];
          const float x00 = __bfloat162float(__float2bfloat16(s.x)), x01 = __bfloat162float(__float2bfloat16(s.z));
          const float x10 = __bfloat162float(__float2bfloat16(s.y)), x11 = __bfloat162float(__float2bfloat16(s.w));
          const int pa = pos(row), pb = pos(row + 8);
          if (t0 < m) { xsp[(size_t)t0 * N + pa] = __float2bfloat16(x00 * ga); xsp[(size_t)t0 * N + pb] = __float2bfloat16(x01 * gb); }
          if (t0 + 1 < m) { xsp[(size_t)(t0 + 1) * N + pa] = __float2bfloat16(x10 * ga); xsp[(size_t)(t0 + 1) * N + pb] = __float2bfloat16(x11 * gb); }
          float q0 = x00 * x00 + x01 * x01, q1 = x10 * x10 + x11 * x11;
    #pragma unroll
          for (int o = 4; o < 32; o <<= 1) { q0 += __shfl_xor_sync(0xFFFFFFFFu, q0, o); q1 += __shfl_xor_sync(0xFFFFFFFFu, q1, o); }
          if ((l >> 2) == 0) { if (t0 < m) atomicAdd(xss + t0, q0); if (t0 + 1 < m) atomicAdd(xss + t0 + 1, q1); }
        }
      }
    }
    void fk2_run(torch::Tensor lo, torch::Tensor nb, torch::Tensor esc, int64_t B4, torch::Tensor x, torch::Tensor out,
                 int64_t N, int64_t TPC, int64_t NW, int64_t KSP, double lsc) {
      const int K = x.size(1), m = x.size(0);
      const bool RT = lsc > 0;
      const int MF = (m + 7) / 8;
      const int NS = (RT ? 2 * K : K) / KSP / 16 / (NW / TPC);
      auto st = at::cuda::getCurrentCUDAStream();
      auto* lp = reinterpret_cast<const uint2*>(lo.data_ptr());
      auto* np = reinterpret_cast<const uint32_t*>(nb.data_ptr());
      auto* ep = reinterpret_cast<const int2*>(esc.data_ptr());
      auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
      void* op = out.data_ptr();
    #define FK2_CASE(MFV, TPCV, NWV, NSV) \
      if (KSP == 1 && MF == MFV && TPC == TPCV && NW == NWV && NS == NSV) { pdl_launch(fk2<MFV, TPCV, NWV, NSV, 1>, dim3(N / 16 / TPCV), dim3(NWV * 32 + (NSV >= FK_SVCNS ? 32 : 0)), 0, st, lp, np, ep, (uint32_t)B4, xp, op, m, N, K, 1.f, fkxs::g_p, fkxs::g_s, fkxs::g_g); return; }
    #define FK2X_CASE(MFV, TPCV, NWV, NSV, KSPV, RTV) \
      if (KSP == KSPV && RT == RTV && MF == MFV && TPC == TPCV && NW == NWV && NS == NSV) { \
        cudaLaunchConfig_t lc = {}; lc.gridDim = dim3(N / 16 / TPCV * KSPV); lc.blockDim = dim3(NWV * 32 + (NSV >= FK_SVCNS ? 32 : 0)); lc.stream = st; \
        cudaLaunchAttribute la[2]; la[0].id = cudaLaunchAttributeClusterDimension; \
        la[0].val.clusterDim.x = KSPV; la[0].val.clusterDim.y = 1; la[0].val.clusterDim.z = 1; \
        la[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; la[1].val.programmaticStreamSerializationAllowed = 1; \
        lc.attrs = la; lc.numAttrs = 2; \
        cudaError_t err = cudaLaunchKernelEx(&lc, fk2<MFV, TPCV, NWV, NSV, KSPV, RTV>, lp, np, ep, (uint32_t)B4, xp, op, m, N, K, (float)lsc, (__nv_bfloat16*)nullptr, (float*)nullptr, (const float*)nullptr); \
        TORCH_CHECK(err == cudaSuccess, "fk2c launch failed: ", cudaGetErrorString(err)); return; }
    #define FK2_ALL(MFV) FK2_CASE(MFV, 2, 16, 64) FK2_CASE(MFV, 4, 16, 16) FK2_CASE(MFV, 1, 16, 16) FK2_CASE(MFV, 4, 16, 64) \
      FK2C_CASE(MFV, 3, 12, 64) FK2C_CASE(MFV, 3, 24, 32) FK2C_CASE(MFV, 4, 16, 64) FK2C_CASE(MFV, 8, 16, 64) \
      FK2X_CASE(MFV, 1, 16, 16, 4, true) FK2X_CASE(MFV, 1, 16, 32, 2, true) FK2X_CASE(MFV, 1, 16, 8, 8, true) FK2X_CASE(MFV, 1, 8, 16, 8, true) FK2X_CASE(MFV, 1, 8, 32, 4, true)
    #define FK2C_CASE(MFV, TPCV, NWV, NSV) FK2X_CASE(MFV, TPCV, NWV, NSV, 2, false)
      FK2_ALL(1) FK2_ALL(2)
      FK2X_CASE(1, 1, 16, 8, 2, false)
      FK2X_CASE(4, 1, 8, 16, 8, true) FK2X_CASE(4, 1, 16, 8, 8, true) FK2X_CASE(4, 1, 16, 16, 4, true) FK2X_CASE(4, 1, 8, 32, 4, true) FK2X_CASE(4, 1, 16, 32, 2, true)
      TORCH_CHECK(false, "no fk2 instance");
    }
    """


    def _rt_interleave(wcat: torch.Tensor) -> torch.Tensor:
        """[hi | lo*2^S] (K = 2 Kx) -> virtual K interleaving 32-k chunks: [hi c0, lo c0, hi c1, lo c1, ...]."""
        n, K2 = wcat.shape
        Kx = K2 // 2
        hi, lo = wcat[:, :Kx].reshape(n, Kx // 32, 1, 32), wcat[:, Kx:].reshape(n, Kx // 32, 1, 32)
        return torch.cat([hi, lo], 2).reshape(n, K2).contiguous()


    def _rt_fix(packed, S: int):
        """escape entries of an interleaved router pack: virtual k -> real x column (part-relative), lo entries'
        exact / -clamped bf16 values back to the unscaled lo (exact: power-of-two scale)."""
        lo, nb, esc = packed
        e = esc.clone()
        x = e[:, 0]
        valid = ((x.view(torch.int32).long() & 0xFFFFFFFF) >> 20) < 16
        k = x & 0xFFFFF
        islo = valid & (((k // 32) % 2) == 1)
        kr = (k // 64) * 32 + (k % 32)
        e[:, 0] = torch.where(valid, (x & ~0xFFFFF) | kr, x)
        y = e[:, 1].long() & 0xFFFFFFFF
        ex = (y & 0xFFFF).to(torch.int32).to(torch.int16).view(torch.bfloat16).float()
        cl = (y >> 16).to(torch.int32).to(torch.int16).view(torch.bfloat16).float()
        ex2 = (ex * 2.0 ** -S).bfloat16()
        cl2 = (cl * 2.0 ** -S).bfloat16()
        assert torch.equal(ex2.float(), ex * 2.0 ** -S) and torch.equal(cl2.float(), cl * 2.0 ** -S)
        ny = (ex2.view(torch.int16).int() & 0xFFFF) | ((cl2.view(torch.int16).int() & 0xFFFF) << 16)
        e[:, 1] = torch.where(islo, ny, e[:, 1])
        return lo, nb, e.contiguous()


    def fk2c_pack(w: torch.Tensor, n: int, TPC: int, NW: int, base: int, KSP: int, em: bool = True):
        """fk2_pack per K part (KSP parts), interleaved per CTA: CTA c*KSP + h holds K part h of tile group c."""
        if KSP == 1:
            return fk2_pack(w, n, TPC, NW, base, em)
        K = w.shape[1]
        C = n // 16 // TPC
        parts = [fk2_pack(w[:, h * K // KSP:(h + 1) * K // KSP], n, TPC, NW, base, em) for h in range(KSP)]
        out = []
        for q in range(3):
            a = torch.stack([pp[q].view(C, -1) for pp in parts], 1)    # [C, KSP, per-CTA]
            out.append(a.reshape(-1, 2) if q == 2 else a.reshape(-1))
        return out[0].contiguous(), out[1].contiguous(), out[2].contiguous()


    def fk2_pack(w: torch.Tensor, n: int, TPC: int, NW: int, base: int, em: bool = False):
        """[N, K] bf16 (first n rows) -> 12-bit A-fragment streams [cta][warp][step][lane] (k permuted per 32-chunk)."""
        w = w[:n].contiguous()
        K = w.shape[1]
        WKS = NW // TPC
        NS = K // 16 // WKS
        C = n // 16 // TPC
        dev = w.device
        # fragment element (lane = g*4+t, i = ch*4 + rh*2 + e) of step s = 2j+h -> row g + 8rh, k = 32j + 8t + 4h + 2ch + e
        ln = torch.arange(32, device=dev)
        i = torch.arange(8, device=dev)
        gq, tq = (ln // 4)[:, None], (ln % 4)[:, None]
        ch, rh, ee = (i // 4)[None, :], ((i // 2) % 2)[None, :], (i % 2)[None, :]
        s = torch.arange(NS, device=dev)
        j, h = s // 2, s % 2
        rowi = (gq + 8 * rh).expand(32, 8)                                                   # [32, 8]
        kin = (32 * j[:, None, None] + 4 * h[:, None, None] + 8 * tq[None] + 2 * ch[None] + ee[None])  # [NS, 32, 8]
        # warp (cta, ks*TPC + tile): rows (cta*TPC + tile)*16 + rowi, k = ks*NS*16 + kin
        cta = torch.arange(C, device=dev)[:, None, None, None, None]
        wi = torch.arange(NW, device=dev)[None, :, None, None, None]
        tile, ks = wi % TPC, wi // TPC
        rows = (cta * TPC + tile) * 16 + rowi[None, None, None]
        ks_k = ks * NS * 16 + kin[None, None]
        v = w[rows.expand(C, NW, NS, 32, 8), ks_k.expand(C, NW, NS, 32, 8)].contiguous()   # [C, NW, NS, 32, 8]
        b = v.view(torch.int16).int() & 0xFFFF
        sgn, eh = b >> 15, (b >> 8) & 0x7F
        idx = eh - base
        escm = (idx < 0) | (idx > 7)
        idxc = idx.clamp(0, 7)
        nib = (sgn << 3) | idxc
        lo = (b & 0xFF).to(torch.uint8).reshape(-1).contiguous()
        nbw = (nib[..., :4] | (nib[..., 4:] << 4)).to(torch.uint8).reshape(-1).contiguous()
        coded = (sgn << 15) | ((base + idxc) << 8) | (b & 0xFF)
        coded = torch.where(coded >= 32768, coded - 65536, coded).to(torch.int16).view(torch.bfloat16)
        delta = (v.double() - coded.double()).float()
        ei = escm.nonzero()                                        # cta, warp, step, lane, i
        c_, w_, s_, l_, i_ = ei.unbind(1)
        r = rowi[l_, i_]
        k = (w_ // TPC) * NS * 16 + kin[s_, l_, i_]
        grp = c_ * NW + w_
        cnt = torch.bincount(grp, minlength=C * NW)
        assert int(cnt.max()) <= 32, "too many escapes for one warp"
        assert int(cnt.view(C, NW).sum(1).max()) <= 256, "too many escapes for one CTA"
        order = torch.argsort(grp)
        dv = delta[c_, w_, s_, l_, i_][order]
        grp, r, k = grp[order], r[order], k[order]
        gstart = torch.zeros(C * NW, dtype=torch.int64, device=dev)
        gstart[1:] = cnt.cumsum(0)[:-1]
        slot = torch.arange(len(grp), device=dev) - gstart[grp]
        esc = torch.zeros(C * NW, 32, 2, dtype=torch.int32, device=dev)
        esc[..., 0] = -(1 << 20)
        esc[grp, slot, 0] = ((r << 20) | k).int()
        if em:
            vex = v[c_, w_, s_, l_, i_][order].view(torch.int16).int() & 0xFFFF
            vcl = (-coded[c_, w_, s_, l_, i_][order].float()).bfloat16().view(torch.int16).int() & 0xFFFF
            esc[grp, slot, 1] = (vex | (vcl << 16)).int()
        else:
            esc[grp, slot, 1] = dv.view(torch.int32)
        return lo, nbw, esc.reshape(-1, 2).contiguous()




    def _get_fk():
        nonlocal _fk
        if _fk is None:
            _fk = load_inline(name="muse_bf16_proj_fk_v21",
                              cpp_sources="void fk2_run(torch::Tensor lo, torch::Tensor nb, torch::Tensor esc, int64_t B4, torch::Tensor x, torch::Tensor out, int64_t N, int64_t TPC, int64_t NW);",
                              cuda_sources=FK2_SRC, functions=["fk2_run"],
                              extra_cuda_cflags=["-O3", "-gencode", "arch=compute_90a,code=sm_90a", "-std=c++20"], verbose=False)
        return _fk

    # m = 1 BF16 layers: CUDA-core GEMV from the 12-bit weights, full K per CTA, (rows per warp, k splits)
    _CGR = (1, 16)
    _FKX_KSP = 4
    _FKXR = {16: (8, 8), 32: (16, 2)}
    _CGCFG = {"qkv_gate": (9, 8), "o": (4, 1), "pooler": (8, 4), "unpooler": (2, 8)}
    CG_SRC = r"""
    #include <torch/extension.h>
    #include <ATen/cuda/CUDAContext.h>
    #include <cuda_bf16.h>
    #include <stdint.h>

    template <typename... ExpT, typename... ActT>
    static void pdl_launch(void (*kern)(ExpT...), dim3 g, dim3 b, size_t smem, cudaStream_t st, ActT&&... args) {
      cudaLaunchConfig_t cfg = {};
      cfg.gridDim = g; cfg.blockDim = b; cfg.dynamicSmemBytes = smem; cfg.stream = st;
      cudaLaunchAttribute at[1];
      at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      at[0].val.programmaticStreamSerializationAllowed = 1;
      cfg.attrs = at; cfg.numAttrs = 1;
      cudaLaunchKernelEx(&cfg, kern, std::forward<ActT>(args)...);
    }
    __device__ __forceinline__ uint4 decode12(uint2 lo, uint32_t nb, uint32_t B4) {
      uint32_t X0 = nb & 0x0F0F0F0Fu, X1 = (nb >> 4) & 0x0F0F0F0Fu;
      uint32_t H0 = ((X0 << 4) & 0x80808080u) | ((X0 & 0x07070707u) + B4);
      uint32_t H1 = ((X1 << 4) & 0x80808080u) | ((X1 & 0x07070707u) + B4);
      uint4 r;
      r.x = __byte_perm(lo.x, H0, 0x5140); r.y = __byte_perm(lo.x, H0, 0x7362);
      r.z = __byte_perm(lo.y, H1, 0x5140); r.w = __byte_perm(lo.y, H1, 0x7362);
      return r;
    }
    __device__ __forceinline__ float bl(uint32_t v) { return __uint_as_float(v << 16); }
    __device__ __forceinline__ float bh(uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }
    __device__ __forceinline__ float dot8(uint4 w, uint4 x, float a) {
      a = fmaf(bl(w.x), bl(x.x), a); a = fmaf(bh(w.x), bh(x.x), a);
      a = fmaf(bl(w.y), bl(x.y), a); a = fmaf(bh(w.y), bh(x.y), a);
      a = fmaf(bl(w.z), bl(x.z), a); a = fmaf(bh(w.z), bh(x.z), a);
      a = fmaf(bl(w.w), bl(x.w), a); a = fmaf(bh(w.w), bh(x.w), a);
      return a;
    }
    // lo/nb streams: [cta][warp][it = kb * RW + r][lane]; esc: [cta][warp][32] int2 {r << 20 | k, delta bits}, r = 0xFFF unused
    // RT (router): W = [hi | lo * 2^S] along K (K = 2 * Kx); lo warps read x at k - Kx and scale their sum by lsc = 2^-S
    #ifndef CG_PF
    #define CG_PF 8
    #endif
    template <int RW, int NKB, int WKS, bool RT = false>
    __global__ void __launch_bounds__(512, 1) cgemv1(const uint2* __restrict__ lo, const uint32_t* __restrict__ nb,
                                                     const int2* __restrict__ esc, uint32_t B4,
                                                     const __nv_bfloat16* __restrict__ x, void* __restrict__ outv,
                                                     int Kx, float lsc) {
      constexpr int WR = 16 / WKS, R = WR * RW, IT = NKB * RW;
      const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
      const int wr = w / WKS, wk = w % WKS;
      const int kw0 = wk * (NKB * 256);
      const int xk0 = RT ? (kw0 & (Kx - 1)) : kw0;
      const float sc = (RT && kw0 >= Kx) ? lsc : 1.f;
      const size_t wbase = ((size_t)blockIdx.x * 16 + w) * IT * 32 + lane;
      const int2 e = esc[((size_t)blockIdx.x * 16 + w) * 32 + lane];
      // PDL: the first CG_PF weight words go to registers before waiting for the previous kernel (x)
      constexpr int PF = IT < CG_PF ? IT : CG_PF;
      uint2 pl[PF]; uint32_t pn[PF];
    #pragma unroll
      for (int i = 0; i < PF; i++) { pl[i] = __ldcs(lo + wbase + i * 32); pn[i] = __ldcs(nb + wbase + i * 32); }
      asm volatile("griddepcontrol.wait;" ::: "memory");
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      uint4 xv[NKB];
    #pragma unroll
      for (int kb = 0; kb < NKB; kb++) xv[kb] = __ldg(reinterpret_cast<const uint4*>(x + xk0 + kb * 256 + lane * 8));
      float acc[RW];
    #pragma unroll
      for (int r = 0; r < RW; r++) acc[r] = 0.f;
    #pragma unroll
      for (int kb = 0; kb < NKB; kb++) {
    #pragma unroll
        for (int r = 0; r < RW; r++) {
          const int it = kb * RW + r;
          const uint4 wv = it < PF ? decode12(pl[it < PF ? it : 0], pn[it < PF ? it : 0], B4)
                                   : decode12(__ldcs(lo + wbase + it * 32), __ldcs(nb + wbase + it * 32), B4);
          acc[r] = dot8(wv, xv[kb], acc[r]);
        }
      }
      // escapes (weights outside the 12-bit window): exact fp32 corrections delta * x
      const int er = (uint32_t)e.x >> 20;
      float ec = 0.f;
      if (er < RW) ec = __int_as_float(e.y) * __bfloat162float(x[RT ? (e.x & (Kx - 1)) : (e.x & 0xFFFFF)]);
      __shared__ float red[16][RW];
    #pragma unroll
      for (int r = 0; r < RW; r++) {
        float v = (acc[r] + (er == r ? ec : 0.f)) * sc;
    #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
        if (lane == 0) red[w][r] = v;
      }
      __syncthreads();
      if (threadIdx.x < R) {
        const int g = threadIdx.x / RW, r = threadIdx.x % RW;
        float s = 0.f;
    #pragma unroll
        for (int q = 0; q < WKS; q++) s += red[g * WKS + q][r];
        if (RT) reinterpret_cast<float*>(outv)[blockIdx.x * R + threadIdx.x] = s;
        else reinterpret_cast<__nv_bfloat16*>(outv)[blockIdx.x * R + threadIdx.x] = __float2bfloat16(s);
      }
    }
    void cg(torch::Tensor lo, torch::Tensor nb, torch::Tensor esc, int64_t B4, torch::Tensor x, torch::Tensor out,
            int64_t N, int64_t RW, int64_t WKS, double lsc) {
      const int Kx = x.size(1), K = lsc > 0 ? 2 * Kx : Kx;
      auto st = at::cuda::getCurrentCUDAStream();
      auto* lp = reinterpret_cast<const uint2*>(lo.data_ptr());
      auto* np = reinterpret_cast<const uint32_t*>(nb.data_ptr());
      auto* ep = reinterpret_cast<const int2*>(esc.data_ptr());
      auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
      void* op = out.data_ptr();
      const int NKB = K / WKS / 256;
    #define CG_CASE(RWV, NKBV, WKSV) \
      if (RW == RWV && NKB == NKBV && WKS == WKSV) { pdl_launch(cgemv1<RWV, NKBV, WKSV>, dim3(N / (16 / WKSV * RWV)), dim3(512), 0, st, lp, np, ep, (uint32_t)B4, xp, op, Kx, 1.f); return; }
    #define CGR_CASE(RWV, NKBV, WKSV) \
      if (RW == RWV && NKB == NKBV && WKS == WKSV) { pdl_launch(cgemv1<RWV, NKBV, WKSV, true>, dim3(N / (16 / WKSV * RWV)), dim3(512), 0, st, lp, np, ep, (uint32_t)B4, xp, op, Kx, (float)lsc); return; }
      if (lsc > 0) {
        CGR_CASE(1, 4, 16) CGR_CASE(2, 4, 16) CGR_CASE(1, 8, 8) CGR_CASE(2, 8, 8)
        TORCH_CHECK(false, "no cg router instance");
      }
      CG_CASE(9, 4, 8) CG_CASE(4, 4, 1) CG_CASE(8, 8, 4) CG_CASE(2, 2, 8)
      TORCH_CHECK(false, "no cg instance");
    }
    """


    def cg_pack(w: torch.Tensor, n: int, RW: int, WKS: int, base: int):
        """w [N, K] bf16 (first n rows) -> lo uint8 [n*K], nb uint8 [n*K/2], esc int32 [CTAs*16*32, 2]."""
        w = w[:n].contiguous()
        K = w.shape[1]
        WR = 16 // WKS
        R = WR * RW
        C = n // R
        NKB = K // WKS // 256
        # element (cta, wr, r, wk, kb, lane, i) -> row = cta*R + wr*RW + r, k = wk*NKB*256 + kb*256 + lane*8 + i
        v = w.view(C, WR, RW, WKS, NKB, 32, 8).permute(0, 1, 3, 4, 2, 5, 6)     # cta wr wk kb r lane i
        v = v.reshape(C, 16, NKB * RW, 32, 8).contiguous()                       # [cta][warp][it][lane][i]
        b = v.view(torch.int16).int() & 0xFFFF
        sgn, eh = b >> 15, (b >> 8) & 0x7F
        idx = eh - base
        escm = (idx < 0) | (idx > 7)
        idxc = idx.clamp(0, 7)
        nib = (sgn << 3) | idxc
        lo = (b & 0xFF).to(torch.uint8).reshape(-1).contiguous()
        nbw = (nib[..., :4] | (nib[..., 4:] << 4)).to(torch.uint8).reshape(-1).contiguous()
        coded = (sgn << 15) | ((base + idxc) << 8) | (b & 0xFF)
        coded = torch.where(coded >= 32768, coded - 65536, coded).to(torch.int16).view(torch.bfloat16)
        delta = (v.double() - coded.double()).float()
        ei = escm.nonzero()                                                     # cta, warp, it, lane, i
        cta, warp, it, ln, i = ei.unbind(1)
        r = it % RW
        kb = it // RW
        wk = warp % WKS
        k = wk * NKB * 256 + kb * 256 + ln * 8 + i
        grp = cta * 16 + warp
        cnt = torch.bincount(grp, minlength=C * 16)
        assert int(cnt.max()) <= 32, "too many escapes for one warp"
        order = torch.argsort(grp)
        grp, r, k = grp[order], r[order], k[order]
        dv = delta[cta, warp, it, ln, i][order]
        gstart = torch.zeros(C * 16, dtype=torch.int64, device=w.device)
        gstart[1:] = cnt.cumsum(0)[:-1]
        slot = torch.arange(len(grp), device=w.device) - gstart[grp]
        esc = torch.zeros(C * 16, 32, 2, dtype=torch.int32, device=w.device)
        esc[..., 0] = -(1 << 20)  # 0xFFF00000: r = 0xFFF, unused
        esc[grp, slot, 0] = ((r << 20) | k).int()
        esc[grp, slot, 1] = dv.view(torch.int32)
        return lo, nbw, esc.reshape(-1, 2).contiguous()




    def _get_cg():
        nonlocal _cg
        if _cg is None:
            _cg = load_inline(name="muse_bf16_proj_cg_v21",
                              cpp_sources="void cg(torch::Tensor lo, torch::Tensor nb, torch::Tensor esc, int64_t B4, torch::Tensor x, torch::Tensor out, int64_t N, int64_t RW, int64_t WKS);",
                              cuda_sources=CG_SRC, functions=["cg"],
                              extra_cuda_cflags=["-O3", "-gencode", "arch=compute_90a,code=sm_90a", "-std=c++20"], verbose=False)
        return _cg


    def _get_rg():
        nonlocal _rg
        if _rg is None:
            _rg = load_inline(name="muse_bf16_proj_rg_v21", cpp_sources="void rg(torch::Tensor W, torch::Tensor x, torch::Tensor out);",
                              cuda_sources=RG_SRC, functions=["rg"],
                              extra_cuda_cflags=["-O3", "-gencode", "arch=compute_90a,code=sm_90a", "-std=c++20"], verbose=False)
        return _rg


    def _get_wg():
        nonlocal _wg
        if _wg is None:
            _wg = load_inline(name="muse_bf16_proj_wg_v21", cpp_sources=WG_CPP, cuda_sources=WG_SRC, functions=["wg_gemm"],
                              extra_cuda_cflags=["-O3", "-lineinfo", "-gencode", "arch=compute_90a,code=sm_90a", "-std=c++20"],
                              verbose=False)
        return _wg


    # m > 32: TMA + wgmma GEMM. (layer, m class) -> (BN tokens per CTA, split-K, cluster mode 1 none / 2 K-pair DSMEM)
    _WGCFG = {
        ("o", 8): (32, 1, 1), ("o", 16): (32, 1, 1), ("o", 32): (32, 1, 1), ("router", 32): (32, 32, 34), ("unpooler", 16): (32, 2, 2),
        ("qkv_gate", 32): (32, 7, 33), ("pooler", 32): (32, 4, 33), ("unpooler", 32): (32, 1, 1),
        ("qkv_gate", 128): (128, 6, 33), ("o", 128): (64, 1, 6), ("pooler", 128): (128, 4, 33),
        ("unpooler", 128): (128, 2, 33), ("router", 128): (64, 8, 33),
        ("qkv_gate", 256): (256, 7, 33), ("o", 256): (128, 1, 1), ("pooler", 256): (256, 4, 33),
        ("unpooler", 256): (128, 1, 1), ("router", 256): (64, 14, 38),
    }


    def _wg_cfg(layer: str, n: int, m: int, K: int):
        mc = _mclass(m) if m <= 32 else (128 if m <= 128 else (256 if m <= 256 else 0))
        if mc:
            BN, SK, CL = _WGCFG[(layer, mc)]
        else:
            BN, SK, CL = (128 if layer == "router" else 256), 64, 33
        ntn, tt = n // 128, (m + BN - 1) // BN
        SK = max(1, min(SK, 132 // (ntn * tt), K // 64))
        if (CL & 15) == 2 and SK % 2:
            CL -= 1
        if (CL & 15) == 6 and tt % 2:
            CL -= 5
        return BN, SK, CL


    # (layer -> m classes) run on cuBLAS (torch.matmul): measured faster than the hand-written path there
    _CUBLAS = {"o": (128, 256), "unpooler": (256,), "pooler": (256,)}


    def _bclass(m: int) -> int:
        return 1 if m <= 1 else (8 if m <= 8 else (16 if m <= 16 else (32 if m <= 32 else (128 if m <= 128 else (256 if m <= 256 else 0)))))


    def _mclass(m: int) -> int:
        return 8 if m <= 8 else (16 if m <= 16 else (32 if m <= 32 else 128))


    # (layer, n, m class) -> (NTC, SK, WN, WK): CTA = NTC n-tiles x 1/SK of K; G = (n/16/NTC) * SK CTAs.
    _CFG = {
        ("o", 8192, 8): (4, 1, 2, 8), ("pooler", 4096, 8): (2, 1, 1, 16), ("pooler", 4096, 16): (8, 4, 4, 4),
        ("unpooler", 1024, 8): (2, 4, 2, 8),
        ("unpooler", 8192, 8): (4, 2, 1, 16), 
        ("qkv_gate", 2304, 8): (12, 11, 4, 4), ("qkv_gate", 2304, 16): (12, 11, 4, 4),
        ("router", 256, 8): (2, 16, 2, 8), ("router", 256, 16): (2, 16, 2, 8), ("router", 256, 32): (2, 16, 2, 8),
    }


    def _tiles(w: torch.Tensor) -> torch.Tensor:
        """[N, K] bf16 -> [NT, Kt, 256]: each 16x16 tile in mma.sync m16n8k16 A-fragment lane order."""
        N, K = w.shape
        v = w.reshape(N // 16, 2, 8, K // 16, 2, 4, 2)      # [T, rh, g, j, ch, t, e]
        return v.permute(0, 3, 2, 5, 4, 1, 6).reshape(N // 16, K // 16, 256)


    def _pack(tiles: torch.Tensor, NTC: int, SK: int, WN: int, WK: int):
        """Order tiles as [g][p][wn][wk][kt][nt] (see bgemv_kernel); also return each warp's tile count."""
        NT, Kt = tiles.shape[0], tiles.shape[1]
        NTW = NTC // WN
        nidx, kidx, counts = [], [], []
        for g in range(NT // NTC):
            for p in range(SK):
                kb, ke = p * Kt // SK, (p + 1) * Kt // SK
                ktc = ke - kb
                for wn in range(WN):
                    for wk in range(WK):
                        k0, k1 = kb + wk * ktc // WK, kb + (wk + 1) * ktc // WK
                        kidx.append(torch.arange(k0, k1).repeat_interleave(NTW))
                        nidx.append((g * NTC + wn * NTW + torch.arange(NTW)).repeat(k1 - k0))
                        counts.append((k1 - k0) * NTW)
        nidx = torch.cat(nidx).to(tiles.device)
        kidx = torch.cat(kidx).to(tiles.device)
        return tiles[nidx, kidx].contiguous(), counts


    def _window_base(w: torch.Tensor) -> int:
        """The 8 consecutive values of (bf16 exponent >> 1) covering the most weights."""
        eh = (w.contiguous().view(torch.int16).int() >> 8) & 0x7F
        h = torch.bincount(eh.flatten(), minlength=128).cpu()
        return max(range(121), key=lambda s: int(h[s:s + 8].sum()))


    def _compress(stream: torch.Tensor, bases, counts, tpu: int):
        """Lossless 12-bit form of a packed stream [units, tpu*256] bf16 (sub-tile q uses bases[q]).
        Returns lo bytes [subtiles*256] u8, nibble words [subtiles*128] u8, per-warp escape offsets and entries."""
        dev = stream.device
        t = stream.reshape(-1, 256)                                   # sub-tiles in stream order
        nsub = t.shape[0]
        b = t.view(torch.int16).int() & 0xFFFF
        base = torch.tensor(bases, dtype=torch.int32, device=dev).repeat(nsub // tpu)[:, None]
        sgn = b >> 15
        eh = (b >> 8) & 0x7F
        idx = eh - base
        escm = (idx < 0) | (idx > 7)
        idxc = idx.clamp(0, 7)
        lo = b & 0xFF
        nib = ((sgn << 3) | idxc).reshape(nsub, 32, 8)
        nbw = (nib[..., :4] | (nib[..., 4:] << 4)).to(torch.uint8).reshape(-1)
        coded = ((sgn << 15) | ((base + idxc) << 8) | lo)
        coded = torch.where(coded >= 32768, coded - 65536, coded).to(torch.int16).view(torch.bfloat16)
        delta = (t.double() - coded.double()).float()                 # exact: both are bf16
        assert torch.equal((coded.double() + delta.double()).to(torch.bfloat16).view(torch.int16), t.view(torch.int16))
        # per-warp escape lists: position = (sub-tile index within the warp's stream) * 256 + element
        cs = torch.tensor([0] + counts, dtype=torch.int64).cumsum(0) * tpu
        ei = escm.reshape(-1).nonzero().flatten()
        sub = ei // 256
        warp = torch.searchsorted(cs.to(dev), sub, right=True) - 1
        pos = (sub - cs.to(dev)[warp]) * 256 + ei % 256
        eoff = torch.zeros(len(counts) + 1, dtype=torch.int64, device=dev)
        eoff[1:] = torch.bincount(warp, minlength=len(counts)).cumsum(0)
        ent = torch.stack([pos.int(), delta.reshape(-1)[ei].view(torch.int32)], 1)
        ent = torch.cat([ent, torch.zeros(1, 2, dtype=torch.int32, device=dev)])
        return lo.to(torch.uint8).reshape(-1).contiguous(), nbw.contiguous(), eoff.int().contiguous(), ent.contiguous()



    def _wgc_wgmma_fn(n):
        nr = n // 2
        regs = ", ".join(f"%{i}" for i in range(nr))
        cons = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
        return f"""
    __device__ __forceinline__ void wgmma_n{n}(float* d, uint64_t da, uint64_t db) {{
      asm volatile("{{\\n"
        "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 "
        "{{{regs}}}, %{nr}, %{nr + 1}, 1, 1, 1, 0, 0;\\n"
        "}}\\n"
        : {cons}
        : "l"(da), "l"(db));
    }}
    """


    def _wgc_wgmma_rs_fn(n):
        nr = n // 2
        regs = ", ".join(f"%{i}" for i in range(nr))
        cons = ", ".join(f'"+f"(d[{i}])' for i in range(nr))
        return f"""
    __device__ __forceinline__ void wgmma_rs_n{n}(float* d, const uint4& a, uint64_t db) {{
      asm volatile("{{\\n"
        "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 "
        "{{{regs}}}, {{%{nr}, %{nr + 1}, %{nr + 2}, %{nr + 3}}}, %{nr + 4}, 1, 1, 1, 0;\\n"
        "}}\\n"
        : {cons}
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db));
    }}
    """


    WGC_SRC = r"""
    #ifndef WG_ZP0
    #define WG_ZP0 0
    #endif
    #ifndef WG_ZSL
    #define WG_ZSL 0
    #endif

    #ifndef WG_C13
    #define WG_C13 0
    #endif

    #include <torch/extension.h>
    #include <ATen/cuda/CUDAContext.h>
    #include <cuda.h>
    #include <cuda_bf16.h>
    #include <cstdint>
    #include <type_traits>
    #ifndef WG_TRACE
    #define WG_TRACE 0
    #endif
    #define TRACE(slot) do { if (WG_TRACE && blockIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); tsb[1100 + (slot)] = t_; } } while (0)
    #ifndef WG_DR32
    #define WG_DR32 6
    #endif
    #ifndef WG_CR32
    #define WG_CR32 5
    #endif
    #ifndef WG_DR128
    #define WG_DR128 3
    #endif
    #ifndef WG_CR128
    #define WG_CR128 3
    #endif
    #ifndef WG_DECDW
    #define WG_DECDW 1
    #endif
    #ifndef WG_DECX
    #define WG_DECX 0
    #endif
    #ifndef WG_ST6C
    #define WG_ST6C 6
    #endif
    #ifndef WG_ST1C
    #define WG_ST1C 6
    #endif
    #ifndef WG_BSPLIT
    #define WG_BSPLIT 1
    #endif
    #ifndef WG_PROMO
    #define WG_PROMO CU_TENSOR_MAP_L2_PROMOTION_L2_256B
    #endif
    #ifndef WG_SMRD
    #define WG_SMRD 40
    #endif
    #ifndef WG_SMRI
    #define WG_SMRI 232
    #endif
    #ifndef WG_ARR1
    #define WG_ARR1 0
    #endif
    #ifndef WG_SMR
    #define WG_SMR 0
    #endif
    #ifndef WG_DUAL
    #define WG_DUAL 0
    #endif
    #ifndef WG_NOLOAD
    #define WG_NOLOAD 0
    #endif
    #ifndef WG_NOMMA
    #define WG_NOMMA 0
    #endif
    #ifndef WG_ROT
    #define WG_ROT 0
    #endif
    #ifndef WG_DW32
    #define WG_DW32 4
    #endif
    #ifndef WG_HOG
    #define WG_HOG 0
    #endif
    #ifndef WG_TWHINT
    #define WG_TWHINT 0
    #endif
    #ifndef WG_NOWAIT
    #define WG_NOWAIT 0
    #endif
    #ifndef WG_BPRE
    #define WG_BPRE 0
    #endif
    #ifndef WG_CDEC
    #define WG_CDEC 0
    #endif
    #ifndef WG_CDW
    #define WG_CDW 1
    #endif
    #ifndef WG_CST32
    #define WG_CST32 12
    #endif
    #ifndef WG_CST128
    #define WG_CST128 10
    #endif
    #ifndef WG_CSB
    #define WG_CSB 4
    #endif
    #ifndef WG_NDEC
    #define WG_NDEC 6
    #endif
    #ifndef WG_DEC
    #define WG_DEC 0
    #endif
    #ifndef WG_ACUT
    #define WG_ACUT 0
    #endif
    #ifndef WG_POL
    #define WG_POL 0
    #endif
    #ifndef WG_DW6
    #define WG_DW6 2
    #endif
    #ifndef WG_BULKST
    #define WG_BULKST 0
    #endif
    #ifndef WG_RT2
    #define WG_RT2 0
    #endif
    #ifndef WG_SLOW0
    #define WG_SLOW0 0
    #endif
    #ifndef WG_PF0
    #define WG_PF0 0
    #endif
    #ifndef WG_RARED
    #define WG_RARED 0
    #endif
    #ifndef WG_RATM
    #define WG_RATM 0
    #endif
    #ifndef WG_RAX
    #define WG_RAX 0
    #endif
    #ifndef WG_CMPNODEC
    #define WG_CMPNODEC 0
    #endif
    // RWA: compressed (CMP) instances take the 12-bit A fragments straight from device memory into registers
    // (WG_RWP k tiles prefetched in registers; the producer bulk-prefetches A WG_RWPD k tiles ahead into L2)
    #ifndef WG_RSNB
    #define WG_RSNB 2
    #endif
    #ifndef WG_ESCX
    #define WG_ESCX 0
    #endif
    #ifndef WG_CSTN
    #define WG_CSTN 12
    #endif
    #ifndef WG_ESCT
    #define WG_ESCT 0
    #endif
    #ifndef WG_ESCTI
    #define WG_ESCTI 0
    #endif
    #ifndef WG_ESCTQ
    #define WG_ESCTQ 16
    #endif
    #ifndef WG_ESCC
    #define WG_ESCC 0
    #endif
    #ifndef WG_MMAS
    #define WG_MMAS 0
    #endif
    #ifndef WG_RWA
    #define WG_RWA 0
    #endif
    #ifndef WG_RWP
    #define WG_RWP 2
    #endif
    #ifndef WG_RWPD
    #define WG_RWPD 4
    #endif
    #ifndef WG_CPA
    #define WG_CPA 0
    #endif
    #ifndef WG_BULKA
    #define WG_BULKA 0
    #endif
    #ifndef WG_NOB
    #define WG_NOB 0
    #endif
    #ifndef WG_FB
    #define WG_FB 16
    #endif
    #ifndef WG_WARM
    #define WG_WARM 0
    #endif
    #ifndef WG_NOMC
    #define WG_NOMC 0
    #endif
    #ifndef WG_COOP
    #define WG_COOP 1
    #endif

    __device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
    __device__ __forceinline__ void mbar_init(uint64_t* b, int c) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(c));
    }
    __device__ __forceinline__ void mbar_expect(uint64_t* b, int bytes) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
    }
    __device__ __forceinline__ void mbar_arrive(uint64_t* b) {
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
    }
    __device__ __forceinline__ void mbar_wait(uint64_t* b, int par) {
    #if WG_TWHINT
      asm volatile("{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
                   "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n\t"
                   "@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}" :: "r"(smem_u32(b)), "r"(par), "n"(WG_TWHINT) : "memory");
      return;
    #endif
      asm volatile("{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
                   "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
                   "@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}" :: "r"(smem_u32(b)), "r"(par) : "memory");
    }
    __device__ __forceinline__ void mbar_spin(uint64_t* b, int par) {
      asm volatile("{\n\t.reg .pred P1;\n\tLAB_SPIN:\n\t"
                   "mbarrier.test_wait.parity.shared::cta.b64 P1, [%0], %1;\n\t"
                   "@!P1 bra LAB_SPIN;\n\t}" :: "r"(smem_u32(b)), "r"(par) : "memory");
    }
    __device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* tm, uint64_t* bar, int c0, int c1, uint64_t pol) {
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                   " [%0], [%1, {%3, %4}], [%2], %5;"
                   :: "r"(smem_u32(dst)), "l"((uint64_t)tm), "r"(smem_u32(bar)), "r"(c0), "r"(c1), "l"(pol) : "memory");
    }
    __device__ __forceinline__ void tma2d_mc(void* dst, const CUtensorMap* tm, uint64_t* bar, int c0, int c1, uint64_t pol) {
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint"
                   " [%0], [%1, {%4, %5}], [%2], %3, %6;"
                   :: "r"(smem_u32(dst)), "l"((uint64_t)tm), "r"(smem_u32(bar)), "h"((uint16_t)3), "r"(c0), "r"(c1), "l"(pol)
                   : "memory");
    }
    __device__ __forceinline__ void mbar_arrive_remote(uint32_t a) {
      asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(a) : "memory");
    }
    __device__ __forceinline__ uint64_t gdesc(const void* p) {
      return (uint64_t)((smem_u32(p) & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
             ((uint64_t)1 << 62);
    }
    __device__ __forceinline__ void cluster_sync() {
      asm volatile("barrier.cluster.arrive.release;\n\tbarrier.cluster.wait.acquire;" ::: "memory");
    }
    __device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release;" ::: "memory"); }
    __device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire;" ::: "memory"); }
    __device__ __forceinline__ uint32_t mapa(uint32_t a, int r) {
      uint32_t o;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(o) : "r"(a), "r"(r));
      return o;
    }
    __device__ __forceinline__ void st_dsmem(uint32_t a, float4 v) {
      asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
    }
    __device__ __forceinline__ float4 ld_dsmem(uint32_t a) {
      float4 v;
      asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a) : "memory");
      return v;
    }
    __device__ __forceinline__ uint32_t pack_bf2(float a, float b) {
      __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
      return *reinterpret_cast<uint32_t*>(&h);
    }
    __device__ __forceinline__ float4 upk(float4 v) { return v; }
    __device__ __forceinline__ float4 upk(uint2 v) {
      float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.x));
      float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v.y));
      return make_float4(a.x, a.y, b.x, b.y);
    }
    __device__ __forceinline__ void st_cg(float4* p, float4 v) { __stcg(p, v); }
    __device__ __forceinline__ void st_cg(uint2* p, uint2 v) { __stcg(p, v); }
    __device__ __forceinline__ void f4add(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }

    WGMMA_FNS

    template <int BN>
    __device__ __forceinline__ void wgmma_rs_bn(float* d, const uint4& a, uint64_t db) {
      if constexpr (BN == 256) wgmma_rs_n256(d, a, db);
      else if constexpr (BN == 128) wgmma_rs_n128(d, a, db);
      else if constexpr (BN == 64) wgmma_rs_n64(d, a, db);
      else wgmma_rs_n32(d, a, db);
    }
    // 12-bit weights: lo = the 8 low bf16 bytes of a lane's 8 weights (exponent lsb + mantissa); nb = 8 nibbles
    // (sign << 3 | (exponent >> 1) - base), byte i holding weights i and i + 4. Rebuilds the 16-byte A fragment.
    __device__ __forceinline__ uint4 decode12(uint2 lo, uint32_t nb, uint32_t B4) {
      uint32_t X0 = nb & 0x0F0F0F0Fu, X1 = (nb >> 4) & 0x0F0F0F0Fu;
      uint32_t H0 = ((X0 << 4) & 0x80808080u) | ((X0 & 0x07070707u) + B4);
      uint32_t H1 = ((X1 << 4) & 0x80808080u) | ((X1 & 0x07070707u) + B4);
      uint4 r;
      r.x = __byte_perm(lo.x, H0, 0x5140); r.y = __byte_perm(lo.x, H0, 0x7362);
      r.z = __byte_perm(lo.y, H1, 0x5140); r.w = __byte_perm(lo.y, H1, 0x7362);
      return r;
    }
    // 13-bit (sign plane): nibble = c = exp_hi - base; sign of weight i of half g at bit 8*i + 7 - g of the lane's sign word
    __device__ __forceinline__ uint4 decode13s(uint2 lo, uint32_t nb, uint32_t sw, int kk, uint32_t B4) {
      const uint32_t X0 = nb & 0x0F0F0F0Fu, X1 = (nb >> 4) & 0x0F0F0F0Fu;
      const uint32_t H0 = ((sw << (2 * kk)) & 0x80808080u) | X0 | B4;
      const uint32_t H1 = ((sw << (2 * kk + 1)) & 0x80808080u) | X1 | B4;
      uint4 r;
      r.x = __byte_perm(lo.x, H0, 0x5140); r.y = __byte_perm(lo.x, H0, 0x7362);
      r.z = __byte_perm(lo.y, H1, 0x5140); r.w = __byte_perm(lo.y, H1, 0x7362);
      return r;
    }
    __device__ __forceinline__ void bulk_g2s(void* dst, const void* src, int bytes, uint64_t* bar, uint64_t pol) {
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
    }
    struct CP {
      const uint8_t* wlo; const uint8_t* wnb; const uint2* esc; const int* eoff; uint32_t B4;
      const __nv_bfloat16* ap; const __nv_bfloat16* xp;
    };
    constexpr int ESC_CAP = 64;

    template <int BN>
    __device__ __forceinline__ void wgmma_bn(float* d, uint64_t da, uint64_t db) {
      if constexpr (BN == 256) wgmma_n256(d, da, db);
      else if constexpr (BN == 128) wgmma_n128(d, da, db);
      else if constexpr (BN == 64) wgmma_n64(d, da, db);
      else if constexpr (BN == 16) wgmma_n16(d, da, db);
      else wgmma_n32(d, da, db);
    }

    // a / b for 0 <= a < 2^20, 0 < b < 2^12: float estimate, then an exact +-1 fix-up
    __device__ __forceinline__ int fdivi(int a, int b) {
      int q = __float2int_rz(__fdividef((float)a, (float)b));
      if ((q + 1) * b <= a) q++;
      if (q * b > a) q--;
      return q;
    }
    template <int BN, int ST, bool OUTF32, int CL, bool CMP, int BM>
    __global__ void __launch_bounds__((CMP && WG_DEC) ? 512 : 384, 1)
    wg_kernel(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB, void* __restrict__ out,
              float4* __restrict__ ws, int* __restrict__ cnt, int m, int N, int KA, int Kx, int NTN, int SK, long long* tsb,
              const CP cp, int la_arg) {
      const int la = CMP ? 2 : la_arg;   // compressed instances always run the RA split-K epilogue (smaller code)
    #ifdef WG_DBG
    #ifdef WG_GT
    #define STAMP(k) do { if (threadIdx.x == 128) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); tsb[blockIdx.x * 8 + (k)] = t_; } } while (0)
    #else
    #define STAMP(k) do { if (threadIdx.x == 128) { long long t_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_)); tsb[blockIdx.x * 8 + (k)] = t_; } } while (0)
    #endif
    #else
    #define STAMP(k) do {} while (0)
    #endif
      STAMP(0);
      // BM = weight rows per CTA: 128 (warpgroup wg owns rows 64*wg..) or 64 (both warpgroups share the rows and take
      // alternate k tiles; their partial tiles are added through smem after the main loop)
      static_assert(BM == 128 || ((BM == 64 || BM == 256) && CL == 1 && (!CMP || (BM == 64 && WG_ESCT && !WG_DEC && !WG_CDEC && !WG_RWA && !WG_MMAS))), "BM 64/256 only without clusters / compression");
      // DEC (CMP with WG_DEC): stage = [decoded A, BM rows x 64 k bf16, swizzled][B][compressed A 12 KB]; a 4th warpgroup decodes
      constexpr bool DEC = CMP && WG_DEC;
      // CDEC (CMP with WG_CDEC): each consumer warpgroup decodes its own 64 rows of the 12-bit block into a small
      // swizzled bf16 buffer (CDS slots per warpgroup) and runs SS wgmma on it; B is read from the compressed stage
      constexpr bool CDEC = CMP && WG_CDEC && !WG_DEC;
      constexpr bool ARR1 = WG_ARR1 && !DEC && !CDEC && BM != 64;
      constexpr bool RWA = CMP && WG_RWA && !DEC && !CDEC;
      // RT2 (router, [hi | lo] along K): one stage = the hi block and the lo block of one k tile + ONE x tile (x read once for both)
      constexpr bool RT2 = WG_RT2 && OUTF32 && !CMP && WG_BULKA && BM == 128 && BN <= 128 && (CL == 1 || CL == 2);
      constexpr int ABYTES = RWA ? 0 : (CMP && !DEC) ? (BM == 64 ? 6144 : (WG_C13 ? 13312 : 12288)) : (RT2 ? 2 : 1) * BM * 128, BBYTES = BN * 128, STB = ABYTES + BBYTES;
      // DEC rings: decoded [DR][A | B] at 0, compressed [ST][12 KB A | B] at DRB (decoder copies B across)
      constexpr int DR = DEC ? (BN <= 32 ? WG_DR32 : WG_DR128) : 1, DSTB = BM * 128, CBLK = 12544, CBOFF = 13312, CSTB = CBOFF + BN * 128, DRB = DEC ? DR * DSTB : 0;
      // CDEC rings: compressed A [ST][12544] at 0, B [WG_CSB][BN x 64] at CBB (own barriers), decoded slots at CDOFF
      constexpr int CDW = WG_CDW, CDS = CDW + 1, CASTR = 12544, CBB = (ST * CASTR + 1023) / 1024 * 1024, CDOFF = CBB + WG_CSB * BN * 128;
      constexpr int NR = BN / 2;          // accumulator regs per thread
      constexpr int NJ = BN / 8;          // float4 groups per thread
      extern __shared__ __align__(1024) unsigned char smraw[];
      unsigned char* sm = (unsigned char*)(((uintptr_t)smraw + 1023) & ~(uintptr_t)1023);
      __shared__ uint64_t full[ST], empty[ST], rbar, zbar, dfull[8], dempty[8], fullB[8], emptyB[8];
      __shared__ int eo_s[DEC ? 132 : 1];
      __shared__ uint2 es_s[DEC ? 512 : 1];
      const int SKz = CL == 2 ? SK / 2 : SK;
      const bool raz = la == 2 && SKz > 1;   // reduce-add split-K: the group zeroes its output tile in-kernel
      const int tid = threadIdx.x;
      // CL: 1 = no cluster, 2 = cluster pair over K (DSMEM reduce), 3 = cluster pair over n tiles (x multicast)
      int g, p, nt, tt;
      if constexpr (CL == 3) {
        nt = blockIdx.x % NTN; const int r_ = blockIdx.x / NTN; p = r_ % SK; tt = r_ / SK; g = tt * NTN + nt;
      } else if constexpr (CL == 6) {
        // cluster pair = two token blocks of one weight tile (the weight tile is multicast, half by each rank)
        const int pr = blockIdx.x >> 1; nt = pr % NTN; const int r_ = pr / NTN; p = r_ % SK; tt = (r_ / SK) * 2 + (blockIdx.x & 1);
        g = tt * NTN + nt;
      } else {
        g = fdivi(blockIdx.x, SK); p = blockIdx.x - g * SK; tt = fdivi(g, NTN); nt = g - tt * NTN;
      }
      const int KTA = KA >> 6, KT = RT2 ? Kx >> 6 : KTA;
      const int kb = fdivi(p * KT, SK), ke = fdivi((p + 1) * KT, SK), nk = ke - kb;
      if constexpr (WG_PF0 > 0 && !CMP && WG_BULKA && (BM == 128)) {
        // pull the first stages (A blocks + x rows) toward L2 through the LSU path, whose cold first access is faster than TMA's
        const int npf = min(WG_PF0, nk), per = 128 + BN;
        for (int e = tid; e < npf * per; e += blockDim.x) {
          const int i = e / per, l = e % per;
          const unsigned char* a;
          if (l < 128) a = cp.wlo + ((size_t)nt * KT + kb + i) * (BM * 128) + l * 128;
          else {
            const int t = min(tt * BN + (l - 128), m - 1);
            a = reinterpret_cast<const unsigned char*>(cp.xp + (size_t)t * Kx + ((kb + i) * 64) % Kx);
          }
          asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
        }
      }
      // CMP: this warp's escape list is fetched before any pipeline traffic is queued (a load issued after the ring fill
      // waits behind it in the memory system for several us)
      uint2 E0p = make_uint2(0xFFFFFFFFu, 0u), E1p = E0p;
      if constexpr (CMP && !DEC && !CDEC && !((WG_DECX & 1) && C86BN)) if (tid >= 128) {
        const int eg8_ = BM == 64 ? (nt >> 1) * 8 + (nt & 1) * 4 + (((tid - 128) >> 5) & 3) : nt * 8 + ((tid - 128) >> 5);
        const uint2* eg_ = cp.esc + (size_t)eg8_ * ESC_CAP + (tid & 31);
        asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(E0p.x), "=r"(E0p.y) : "l"(eg_));
        asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(E1p.x), "=r"(E1p.y) : "l"(eg_ + 32));
      }
      constexpr bool EARLYC = CMP && WG_C13 && BM == 128 && CL == 1 && !DEC && !CDEC && !RWA && !WG_NOB && !WG_NOLOAD;
      if (tid == 0) {
        asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmA) : "memory");
        asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&tmB) : "memory");
        if constexpr (EARLYC) {
          for (int s = 0; s < ST; s++) mbar_init(&full[s], 1);
        } else {
        for (int s = 0; s < ST; s++) { mbar_init(&full[s], (WG_CPA && !CMP && CL != 3) ? 128 : 1); mbar_init(&empty[s], DEC ? 9 : (BM == 64 ? 4 : (ARR1 ? ((CL == 3 || CL == 6) ? 4 : 2) : ((CL == 3 || CL == 6) ? 16 : 8)))); }
          mbar_init(&rbar, 1);
          mbar_init(&zbar, 1);
        }
        if constexpr (DEC) for (int s = 0; s < DR; s++) { mbar_init(&dfull[s], 1); mbar_init(&dempty[s], 8); }
        if constexpr (CDEC) for (int s = 0; s < WG_CSB; s++) { mbar_init(&fullB[s], 1); mbar_init(&emptyB[s], 8); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        if constexpr (EARLYC) {
          uint64_t pa_, pb_;
          asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pa_));
          asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pb_));
          const int ne_ = min(ST, nk);
          for (int i = 0; i < ne_; i++) {
            mbar_expect(&full[i], STB);
            bulk_g2s(sm + i * STB, cp.wlo + ((size_t)nt * KT + kb + i) * 13312, 13312, &full[i], pa_);
            tma2d(sm + i * STB + ABYTES, &tmB, &full[i], (kb + i) * 64, tt * BN, pb_);
          }
          for (int s = 0; s < ST; s++) mbar_init(&empty[s], 8);
          mbar_init(&rbar, 1);
          mbar_init(&zbar, 1);
        }
      }
      if constexpr (CL == 3 || CL == 6) cluster_sync(); else __syncthreads();
      // decoder warps (DEC): 12-bit blocks -> bf16 128B-swizzled tiles; warp dw owns stages i % WG_NDEC == dw
      auto dec_loop = [&](int dw) {
        const int lr = (tid & 31) >> 3, lc = tid & 7;
        const uint32_t oe = lr * 128 + ((lc ^ lr) << 4), oo = lr * 128 + ((lc ^ (lr + 4)) << 4);
          // each decoder warp owns whole stages (i % 4 == warp): four stages decode concurrently (one warp is latency-bound)
        const int ln = tid & 31;
        for (int i = dw; i < nk; i += WG_NDEC) {
          const int s = i % ST, dd = i % DR;
          mbar_wait(&full[s], (i / ST) & 1);
          if (i >= DR) mbar_wait(&dempty[dd], ((i / DR) - 1) & 1);
          if (ln == 0 && i < 128) TRACE(128 + i);
          unsigned char* D = sm + dd * DSTB;
          const uint32_t dbase = smem_u32(D);
          const unsigned char* C = sm + DRB + s * CSTB;
    #pragma unroll 1
          for (int qb = 0; qb < 32; qb += 8) {
            uint2 Lq[8]; uint32_t Nq[8];
    #pragma unroll
            for (int q = 0; q < 8; q++) {
              Lq[q] = reinterpret_cast<const uint2*>(C)[(qb + q) * 32 + ln];
              Nq[q] = reinterpret_cast<const uint32_t*>(C + 8192)[(qb + q) * 32 + ln];
            }
    #pragma unroll
            for (int q = 0; q < 8; q++) {
    #if WG_DECX & 2
              const uint4 v = make_uint4(Lq[q].x, Lq[q].y, Nq[q], 0u);
    #else
              const uint4 v = decode12(Lq[q], Nq[q], cp.B4);
    #endif
              asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(dbase + (qb + q) * 512 + ((q & 1) ? oo : oe)),
                           "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
            }
          }
          // escapes travel inline with the block ({count, overflow offset} + 31 entries); the lane that wrote a chunk patches it
          if (!(WG_DECX & 1)) {
            const uint2* EA = reinterpret_cast<const uint2*>(C + 12288);
            const uint2 h = EA[0];
            const int n1 = min((int)h.x, 31);
            for (int j = 0; j < n1; j++) {
              const uint2 ev = EA[1 + j];
              if (((ev.x >> 3) & 31) == (uint32_t)ln) {
                const int r = ev.x >> 6, k = ev.x & 63, c = k >> 3;
                *reinterpret_cast<uint16_t*>(D + r * 128 + ((c ^ (r & 7)) << 4) + (k & 7) * 2) = (uint16_t)ev.y;
              }
            }
            for (int j = 31; j < (int)h.x; j++) {   // rare overflow: the block's list in device memory
              const uint2 ev = cp.esc[h.y + j];
              if (((ev.x >> 3) & 31) == (uint32_t)ln) {
                const int r = ev.x >> 6, k = ev.x & 63, c = k >> 3;
                *reinterpret_cast<uint16_t*>(D + r * 128 + ((c ^ (r & 7)) << 4) + (k & 7) * 2) = (uint16_t)ev.y;
              }
            }
          }
          if (!(WG_DECX & 8)) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          __syncwarp();
          if (ln == 0) { mbar_arrive(&dfull[dd]); mbar_arrive(&empty[s]); }
          if (ln == 0 && i < 128) TRACE(256 + i);
        }
      };
      if (tid < 128) {
        if constexpr (WG_SMR && !DEC) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(WG_SMRD) : "memory");
        if constexpr (WG_CPA && !CMP && CL != 3) {
          // producer warp: A and B tiles by 16-byte cp.async into the 128B-swizzled layout (no tensor-map fetch on the
          // first access); each lane arrives on full[s] when its copies land.
          {
            for (int i = 0; i < nk; i++) {
              const int s = i % ST, r = i / ST;
              if (r > 0) mbar_wait(&empty[s], (r - 1) & 1);
              const int k = (kb + i) * 64;
              unsigned char* sa = sm + s * STB;
    #pragma unroll
              for (int u = 0; u < BM * 8 / 128; u++) {
                const int q = tid + 128 * u, rr = q >> 3, c = q & 7;
                const __nv_bfloat16* src = cp.ap + (size_t)(nt * BM + rr) * KA + k + c * 8;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_u32(sa + rr * 128 + ((c ^ (rr & 7)) << 4))), "l"(src) : "memory");
              }
              unsigned char* sb = sa + ABYTES;
              const int kx = k % Kx;
    #pragma unroll
              for (int u = 0; u < (BN * 8 + 127) / 128; u++) {
                const int q = tid + 128 * u, rr = q >> 3, c = q & 7;
                if (q >= BN * 8) break;
                const int row = tt * BN + rr;
                const __nv_bfloat16* src = cp.xp + (size_t)min(row, m - 1) * Kx + kx + c * 8;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem_u32(sb + rr * 128 + ((c ^ (rr & 7)) << 4))), "l"(src), "r"(row < m ? 16 : 0) : "memory");
              }
              asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(smem_u32(&full[s])) : "memory");
            }
          }
          if constexpr (CL == 2) { cluster_sync(); cluster_arrive(); cluster_wait(); }
          return;
        }
        if constexpr (WG_BPRE > 0 && !CMP && CL != 3) {
          // first stages' B (x) tiles by 16-byte cp.async from warp 0 (no tensor-map fetch on the cold first access);
          // each lane's arrive bumps the pending count first, so full[s] still completes only after these copies land
          if (tid < 32) {
            const int np = min(WG_BPRE, nk);
            for (int i = 0; i < np; i++) {
              const int kx = ((kb + i) * 64) % Kx;
              unsigned char* sb = sm + i * STB + ABYTES;
    #pragma unroll
              for (int u = 0; u < (BN * 8 + 31) / 32; u++) {
                const int q = tid + 32 * u, rr = q >> 3, c = q & 7;
                if (q >= BN * 8) break;
                const int row = tt * BN + rr;
                const __nv_bfloat16* src = cp.xp + (size_t)min(row, m - 1) * Kx + kx + c * 8;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem_u32(sb + rr * 128 + ((c ^ (rr & 7)) << 4))), "l"(src), "r"(row < m ? 16 : 0) : "memory");
              }
              asm volatile("cp.async.mbarrier.arrive.shared::cta.b64 [%0];" :: "r"(smem_u32(&full[i])) : "memory");
            }
            __syncwarp();
          }
        }
        if (tid == 0) {
          uint64_t pa, pb;
          const int rot = (((CL == 3) ? (nt >> 1) : nt) * WG_ROT) % nk;
    #if WG_POL == 1
          asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pa));
          asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pb));
    #elif WG_POL == 2
          asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pa));
          asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pb));
    #elif WG_POL == 3
          asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pa));
          asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pb));
    #elif WG_POL == 4
          asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pa));
          asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pb));
    #else
          asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pa));
          asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pb));
    #endif
          for (int i = EARLYC ? min(ST, nk) : 0; i < nk; i++) {
            const int ii = WG_ROT ? (i + rot) % nk : i;   // rotated k order: CTAs read different x slices at a time
            const int s = i % ST, r = i / ST;
            if (r > 0) mbar_wait(&empty[s], (r - 1) & 1);
            if (WG_SLOW0 > 0 && i == WG_SLOW0) mbar_wait(&full[0], 0);   // let the first stage(s) land before the rest of the ring
            if (WG_NOLOAD) { mbar_expect(&full[s], 0); continue; }
            const bool bpre = WG_BPRE > 0 && !CMP && CL != 3 && i < WG_BPRE;
            mbar_expect(&full[s], CDEC ? CBLK : DEC ? CBLK + BN * 128 : (((WG_NOB || bpre) ? ABYTES : STB) - (CMP ? 0 : WG_ACUT * 128)));
            const int k = (kb + ii) * 64;
            if constexpr (CDEC) {
              bulk_g2s(sm + s * CASTR, cp.wlo + ((size_t)nt * KT + kb + ii) * CBLK, CBLK, &full[s], pa);
            } else if constexpr (DEC) {
              const size_t blk = (size_t)nt * KT + kb + ii;
              bulk_g2s(sm + DRB + s * CSTB, cp.wlo + blk * CBLK, CBLK, &full[s], pa);
              if (i < 128) TRACE(i);
            } else if constexpr (RWA) {
              if (WG_RWPD > 0 && (i == 0 || ii + WG_RWPD < nk)) {
                for (int q = (i == 0 ? 0 : WG_RWPD); q <= WG_RWPD && ii + q < nk; q++) {
                  const size_t blk = (size_t)nt * KT + kb + ii + q;
                  asm volatile("cp.async.bulk.prefetch.L2.global [%0], 8192;" :: "l"(cp.wlo + blk * 8192) : "memory");
                  asm volatile("cp.async.bulk.prefetch.L2.global [%0], 4096;" :: "l"(cp.wnb + blk * 4096) : "memory");
                }
              }
            } else if constexpr (CMP && BM == 64) {
              const size_t blk = (size_t)(nt >> 1) * KT + kb + ii;
              bulk_g2s(sm + s * STB, cp.wlo + blk * 8192 + (nt & 1) * 4096, 4096, &full[s], pa);
              bulk_g2s(sm + s * STB + 4096, cp.wnb + blk * 4096 + (nt & 1) * 2048, 2048, &full[s], pa);
            } else if constexpr (CMP && WG_C13) {
              bulk_g2s(sm + s * STB, cp.wlo + ((size_t)nt * KT + kb + ii) * 13312, 13312, &full[s], pa);
            } else if constexpr (CMP) {
              const size_t blk = (size_t)nt * KT + kb + ii;
              bulk_g2s(sm + s * STB, cp.wlo + blk * 8192, 8192, &full[s], pa);
              bulk_g2s(sm + s * STB + 8192, cp.wnb + blk * 4096, 4096, &full[s], pa);
            } else if constexpr (WG_BULKA && BM == 64) {
              bulk_g2s(sm + s * STB, cp.wlo + ((size_t)(nt >> 1) * KT + kb + ii) * 16384 + (nt & 1) * 8192, 8192, &full[s], pa);
            } else if constexpr (WG_BULKA && BM == 256) {
              bulk_g2s(sm + s * STB, cp.wlo + ((size_t)(2 * nt) * KT + kb + ii) * 16384, 16384, &full[s], pa);
              bulk_g2s(sm + s * STB + 16384, cp.wlo + ((size_t)(2 * nt + 1) * KT + kb + ii) * 16384, 16384, &full[s], pa);
            } else if constexpr (RT2) {
              bulk_g2s(sm + s * STB, cp.wlo + ((size_t)nt * KTA + kb + ii) * (BM * 128), BM * 128, &full[s], pa);
              bulk_g2s(sm + s * STB + BM * 128, cp.wlo + ((size_t)nt * KTA + KT + kb + ii) * (BM * 128), BM * 128, &full[s], pa);
            } else if constexpr (WG_BULKA) {
              bulk_g2s(sm + s * STB, cp.wlo + ((size_t)nt * KT + kb + ii) * (BM * 128), BM * 128, &full[s], pa);
            } else if constexpr (CL == 6) {
              const int h = (blockIdx.x & 1) * (BM / 2);
              tma2d_mc(sm + s * STB + h * 128, &tmA, &full[s], k, nt * BM + h, pa);
            } else {
              tma2d(sm + s * STB, &tmA, &full[s], k, nt * BM, pa);
            }
            if (WG_NOB || CDEC || bpre) {
            } else if constexpr (DEC) {
              tma2d(sm + DRB + s * CSTB + CBOFF, &tmB, &full[s], k % Kx, tt * BN, pb);
            } else if constexpr (CL == 3 && !WG_NOMC) {
              const int h = (nt & 1) * (BN / 2);
              tma2d_mc(sm + s * STB + ABYTES + h * 128, &tmB, &full[s], k % Kx, tt * BN + h, pb);
            } else if constexpr (WG_BSPLIT > 1) {
    #pragma unroll
              for (int h = 0; h < WG_BSPLIT; h++)
                tma2d(sm + s * STB + ABYTES + h * (BN / WG_BSPLIT) * 128, &tmB, &full[s], k % Kx, tt * BN + h * (BN / WG_BSPLIT), pb);
            } else {
              tma2d(sm + s * STB + ABYTES, &tmB, &full[s], (CMP ? k : k % Kx), tt * BN, pb);
            }
            if (!DEC && i < 128) TRACE(i);
          }
        }
        if (CDEC && tid == 96) {
          // CDEC: B (x) tiles on their own shallow ring
          uint64_t pb;
          asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pb));
          for (int i = 0; i < nk; i++) {
            const int sb = i % WG_CSB, rb = i / WG_CSB;
            if (rb > 0) mbar_wait(&emptyB[sb], (rb - 1) & 1);
            mbar_expect(&fullB[sb], BN * 128);
            tma2d(sm + CBB + sb * BN * 128, &tmB, &fullB[sb], ((kb + i) * 64) % Kx, tt * BN, pb);
          }
        }
    #if WG_HOG
        if (tid >= 32 && !raz) {
          // smem bandwidth probe: warps 1-3 re-read WG_HOG bytes of each landed stage (results discarded)
          float hs = 0.f;
          for (int i = 0; i < nk; i++) {
            const float4* q = reinterpret_cast<const float4*>(sm + (i % ST) * STB);
            for (int u = tid - 32; u < WG_HOG / 16; u += 96) { float4 v; asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(smem_u32(q + u))); hs += v.x; }
          }
          if (hs == 12345.f) reinterpret_cast<int*>(out)[0] = 0;
        }
    #endif
        if (raz && tid >= 32 && (!CDEC || tid < 96)) {
          // producer warps 1-3 zero 1/SK of the group's output tile (tokens [tt*BN, +BN) < m, features [nt*BM, +BM)),
          // arrive on the group counter and wait for the whole group (the consumers wait on zbar before adding)
          constexpr int ESZ = OUTF32 ? 4 : 2, CPZ = BM * ESZ / 16;
          const int tb0 = tt * BN, nrow = min(BN, m - tb0), tot = nrow * CPZ;
          const int e1 = WG_ZP0 ? (p == 0 ? tot : 0) : ((p + 1) * tot) / SK;
          for (int e = (p * tot) / SK + tid - 32; e < e1; e += CDEC ? 64 : 96) {
            const int c = e / CPZ, q = e - c * CPZ;
            *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(out) + ((size_t)(tb0 + c) * N + nt * BM) * ESZ + q * 16) =
                make_uint4(0u, 0u, 0u, 0u);
          }
          constexpr bool C86N = CMP && !OUTF32 && (WG_DECX & 1) && C86BN && !CDEC && BN < 128;
          if constexpr (!C86N) {
          float c86v[4] = {0.f, 0.f, 0.f, 0.f};
          int c86o[4] = {-1, -1, -1, -1};
          if constexpr (CMP && !OUTF32 && (WG_DECX & 1) && C86BN) {
            // this split's share of its row tile's (escape, token) pairs: delta * x, loaded before the zero epoch
            const int e0 = cp.eoff[nt], npt = (cp.eoff[nt + 1] - e0) * BN;
            const int qa = (p * npt) / SK, qe = ((p + 1) * npt) / SK;
            const int* L = cp.eoff + NTN + 1;
    #pragma unroll
            for (int u = 0; u < 4; u++) {
              const int q = qa + tid - 32 + 96 * u, j = e0 + q / BN, tok = tt * BN + q % BN;
              if (q < qe && tok < m) { c86o[u] = tok * N + L[3 * j]; c86v[u] = __int_as_float(L[3 * j + 2]) * __bfloat162float(cp.xp[(size_t)tok * Kx + L[3 * j + 1]]); }
            }
          }
          if constexpr (CDEC) asm volatile("bar.sync 2, 64;" ::: "memory"); else asm volatile("bar.sync 2, 96;" ::: "memory");
          if (tid == 32) {
            int old, v;
            asm volatile("fence.acq_rel.gpu;\n\tatom.add.relaxed.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + g) : "memory");
    #if WG_ZP0
            const int ep = old / SK + 1;
            if (p == 0) asm volatile("st.release.gpu.s32 [%0], %1;" :: "l"(cnt + 512 + g), "r"(ep) : "memory");
            else while (true) {
              asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(cnt + 512 + g) : "memory");
              if (v - ep >= 0) break;
              if (WG_ZSL) __nanosleep(WG_ZSL);
            }
    #else
            const int target = (old / SK + 1) * SK;
            while (true) {
              asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(cnt + g) : "memory");
              if (v - target >= 0) break;
              if (WG_ZSL) __nanosleep(WG_ZSL);
            }
    #endif
            mbar_arrive(&zbar);
          }
          if constexpr (CMP && !OUTF32 && (WG_DECX & 1) && C86BN) {
            // warps 1-3: wait until lane 0 of warp 1 has seen the group's zeroing, then add the prefetched corrections
            if constexpr (CDEC) asm volatile("bar.sync 2, 64;" ::: "memory"); else asm volatile("bar.sync 2, 96;" ::: "memory");
            __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(out);
    #pragma unroll
            for (int u = 0; u < 4; u++) if (c86o[u] >= 0) {
              const __nv_bfloat16 b_ = __float2bfloat16(c86v[u]);
              asm volatile("red.global.add.noftz.bf16 [%0], %1;" :: "l"(ob + c86o[u]), "h"(*reinterpret_cast<const unsigned short*>(&b_)) : "memory");
            }
          }
          } else if (tid < 64) {
            // warp 1: wait for warps 2-3 zero stores, publish the zeroing, then release warps 2-3
            asm volatile("bar.sync 2, 96;" ::: "memory");
          if (tid == 32) {
            int old, v;
            asm volatile("fence.acq_rel.gpu;\n\tatom.add.relaxed.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + g) : "memory");
    #if WG_ZP0
            const int ep = old / SK + 1;
            if (p == 0) asm volatile("st.release.gpu.s32 [%0], %1;" :: "l"(cnt + 512 + g), "r"(ep) : "memory");
            else while (true) {
              asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(cnt + 512 + g) : "memory");
              if (v - ep >= 0) break;
              if (WG_ZSL) __nanosleep(WG_ZSL);
            }
    #else
            const int target = (old / SK + 1) * SK;
            while (true) {
              asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(cnt + g) : "memory");
              if (v - target >= 0) break;
              if (WG_ZSL) __nanosleep(WG_ZSL);
            }
    #endif
            mbar_arrive(&zbar);
          }
            __syncwarp();
            asm volatile("bar.arrive 5, 96;" ::: "memory");
          } else {
            asm volatile("bar.arrive 2, 96;" ::: "memory");
            // this split's share of its row tile's (escape, token) pairs: delta * x; loads overlap the epoch
            const int e0 = cp.eoff[nt], npt = (cp.eoff[nt + 1] - e0) * BN;
            const int qa = (p * npt) / SK, qe = ((p + 1) * npt) / SK;
            const int* L = cp.eoff + NTN + 1;
            int co[6]; float cd[6]; __nv_bfloat16 cx[6];
    #pragma unroll
            for (int u = 0; u < 6; u++) {
              const int q = qa + tid - 64 + 64 * u, j = e0 + q / BN, tok = tt * BN + q % BN;
              co[u] = -1; cd[u] = 0.f; cx[u] = __float2bfloat16(0.f);
              if (q < qe && tok < m) { co[u] = tok * N + L[3 * j]; cd[u] = __int_as_float(L[3 * j + 2]); cx[u] = cp.xp[(size_t)tok * Kx + L[3 * j + 1]]; }
            }
            asm volatile("bar.sync 5, 96;" ::: "memory");
            __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(out);
    #pragma unroll
            for (int u = 0; u < 6; u++) if (co[u] >= 0) {
              const __nv_bfloat16 b_ = __float2bfloat16(cd[u] * __bfloat162float(cx[u]));
              asm volatile("red.global.add.noftz.bf16 [%0], %1;" :: "l"(ob + co[u]), "h"(*reinterpret_cast<const unsigned short*>(&b_)) : "memory");
            }
          }
        }
        if constexpr (DEC) { if (WG_NDEC > 4 && tid >= 128 - 32 * (WG_NDEC - 4)) dec_loop(4 + ((tid >> 5) - (4 - (WG_NDEC - 4)))); }
        if constexpr (CL == 2) { cluster_sync(); cluster_arrive(); cluster_wait(); }
        if constexpr (CL == 3 || CL == 6) { cluster_arrive(); cluster_wait(); }
        return;
      }
      if constexpr (DEC) {
        static_assert(!DEC || CL == 1, "DEC: no clusters");
        if (tid >= 384) {
          // decoder warpgroup: 12-bit block [lo 64 B per row][nibbles 32 B per row] -> bf16 swizzled tile, then exact escapes
          const int dt = tid - 384;
          dec_loop((tid - 384) >> 5);
          return;
        }
      }
      if constexpr (WG_SMR && !DEC) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(WG_SMRI) : "memory");
      const int ct = tid - 128, wg = ct >> 7, w = ct >> 5, lane = ct & 31;
    #if WG_WARM
      // warm the address translation of the split-K workspace and the output early (cold TLB after an L2 flush)
      if (SK > 1 && ct < 32) {
        const unsigned char* wsb = reinterpret_cast<const unsigned char*>(ws);
        const size_t gb = (size_t)g * SK * BN * 128 * (OUTF32 ? 4 : 2);
        asm volatile("prefetch.global.L2 [%0];" :: "l"(wsb + gb + (size_t)ct * (SK * BN * 128 * (OUTF32 ? 4 : 2) / 32)));
      }
      if (ct == 32) asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const unsigned char*>(out) + ((size_t)min(tt * BN, m - 1) * N + nt * 128) * (OUTF32 ? 4 : 2)));
      if (ct == 33) asm volatile("prefetch.global.L2 [%0];" :: "l"(cnt + g));
    #endif
      float d[NR];
    #pragma unroll
      for (int i = 0; i < NR; i++) d[i] = 0.f;
      // BM 256: each consumer warpgroup also owns rows 128 + 64*wg.. (second accumulator)
      // DUAL: alternate two accumulators across k tiles (independent wgmma chains, like cuBLAS), summed at the end
      constexpr bool DUAL = WG_DUAL && BM == 128 && !CMP && BN <= 128;
      constexpr int NR2 = (BM == 256 || DUAL) ? NR : 1;
      float d2[NR2];
    #pragma unroll
      for (int i = 0; i < NR2; i++) d2[i] = 0.f;
      // ESCT (CMP): escapes are not patched into the fragments; their corrections (exact - decoded) * x[t][k] are added to
      // the epilogue tile. x values for the first PQT escapes of this warp's k range are fetched now (lane = token).
      constexpr bool ESCT = CMP && !DEC && !CDEC && WG_ESCT && CL != 2;
      constexpr int TUT = BN >= 32 ? BN / 32 : 1, PQT = ESCT ? WG_ESCTQ : 1;
      unsigned short xT[PQT][TUT];
      int te0 = 0, te1 = 0;
      auto tkey = [&](int e) -> uint32_t {
        const uint32_t k0 = __shfl_sync(0xFFFFFFFFu, e < 32 ? E0p.x : E1p.x, e & 31);
        return e < ESC_CAP ? k0 : 0xFFFFFFFFu;
      };
      auto tkg = [&](uint32_t k0) -> int {
        const int L = (k0 >> 3) & 31, ri = (k0 >> 1) & 3, kk = (k0 >> 8) & 3;
        return (int)((k0 >> 10) & 0x3FFFFF) * 64 + kk * 16 + 2 * (L & 3) + (k0 & 1) + 8 * (ri >> 1);
      };
      auto tload = [&](int e, unsigned short (&h)[TUT]) {
        const int kg = tkg(tkey(min(e, ESC_CAP - 1)));
    #pragma unroll
        for (int u = 0; u < TUT; u++) {
          const int t = tt * BN + lane + 32 * u;
          h[u] = 0;
          if (e < te1 && t < m && lane + 32 * u < BN)
            asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(h[u]) : "l"(cp.xp + (size_t)t * Kx + kg));
        }
      };
      auto tpref = [&]() {
        te0 = __popc(__ballot_sync(0xFFFFFFFFu, (E0p.x >> 10) < (uint32_t)kb)) +
              __popc(__ballot_sync(0xFFFFFFFFu, (E1p.x >> 10) < (uint32_t)kb));
        te1 = __popc(__ballot_sync(0xFFFFFFFFu, (E0p.x >> 10) < (uint32_t)(kb + nk))) +
              __popc(__ballot_sync(0xFFFFFFFFu, (E1p.x >> 10) < (uint32_t)(kb + nk)));
    #pragma unroll
        for (int q = 0; q < PQT; q++) {
          if (te0 + q >= te1) break;   // warp-uniform
          tload(te0 + q, xT[q]);
        }
      };
      if constexpr (ESCT && WG_ESCTI == 0) tpref();
      if constexpr (CMP && !DEC && !CDEC) {
        // this warp's escapes (weights outside the 12-bit window) in its k range, patched into the decoded fragments
        // fixed 64-entry list per (n tile, warp), sorted by key, padded with key 0xFFFFFFFF; two entries per lane
        const uint2* eg = cp.esc + (size_t)(nt * 8 + w) * ESC_CAP;
        const uint2 E0 = E0p, E1 = E1p;
        (void)eg;
        int ep = 0;
        uint32_t key = 0xFFFFFFFFu;
        auto ekey = [&](int e) -> uint32_t {
          const uint32_t k0 = __shfl_sync(0xFFFFFFFFu, e < 32 ? E0.x : E1.x, e & 31);
          return e < ESC_CAP ? k0 : 0xFFFFFFFFu;
        };
        uint4 aA[4], aB[4];
        auto patch = [&](int i, uint4 (&a)[4]) {
          const uint32_t kt = kb + i;
          if (i == 0) {
            ep = __popc(__ballot_sync(0xFFFFFFFFu, (E0.x >> 10) < (uint32_t)kb)) +
                 __popc(__ballot_sync(0xFFFFFFFFu, (E1.x >> 10) < (uint32_t)kb));
            key = ekey(ep);
          }
          while (!((WG_DECX & 1) && C86BN) && !ESCT && (key >> 10) == kt) {
            const uint32_t val = __shfl_sync(0xFFFFFFFFu, ep < 32 ? E0.y : E1.y, ep & 31);
            if (((key >> 3) & 31) == (uint32_t)lane) {
              const int q = ((key >> 8) & 3) * 4 + ((key >> 1) & 3), hi = key & 1;
    #pragma unroll
              for (int qq = 0; qq < 16; qq++) {
                if (qq == q) {
                  uint32_t& r = (qq & 3) == 0 ? a[qq >> 2].x : (qq & 3) == 1 ? a[qq >> 2].y : (qq & 3) == 2 ? a[qq >> 2].z : a[qq >> 2].w;
                  r = hi ? ((r & 0xFFFFu) | (val << 16)) : ((r & 0xFFFF0000u) | val);
                }
              }
            }
            ep++;
            key = ekey(ep);
          }
        };
        if constexpr (RWA) {
          constexpr int RP = WG_RWP;
          static_assert(RP % 2 == 0, "WG_RWP even");
          uint2 L[RP][4];
          uint32_t Q[RP][4];
          const uint2* lbase = reinterpret_cast<const uint2*>(cp.wlo) + (size_t)w * 128 + lane;
          const uint32_t* qbase = reinterpret_cast<const uint32_t*>(cp.wnb) + (size_t)w * 128 + lane;
          auto ldt = [&](int i, uint2 (&l)[4], uint32_t (&q)[4]) {
            const size_t blk = (size_t)nt * KT + kb + min(i, nk - 1);
    #pragma unroll
            for (int kk = 0; kk < 4; kk++) { l[kk] = __ldcs(lbase + blk * 1024 + kk * 32); q[kk] = __ldcs(qbase + blk * 1024 + kk * 32); }
          };
    #pragma unroll
          for (int r = 0; r < RP; r++) ldt(r, L[r], Q[r]);
          auto stepr = [&](int i, uint2 (&l)[4], uint32_t (&q)[4], uint4 (&a)[4], uint4 (&ap)[4]) {
    #pragma unroll
            for (int kk = 0; kk < 4; kk++) a[kk] = decode12(l[kk], q[kk], cp.B4);
            ldt(i + RP, l, q);
            patch(i, a);
            const int s = i % ST;
            mbar_wait(&full[s], (i / ST) & 1);
            if (i == 0) STAMP(1);
            const uint64_t db = gdesc(sm + s * STB);
    #pragma unroll
            for (int q2 = 0; q2 < NR; q2++) asm volatile("" : "+f"(d[q2]) :: "memory");
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    #pragma unroll
            for (int kk = 0; kk < 4; kk++) wgmma_rs_bn<BN>(d, a[kk], db + 2 * kk);
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    #pragma unroll
            for (int q2 = 0; q2 < NR; q2++) asm volatile("" : "+f"(d[q2]) :: "memory");
            if (i > 0) {
              asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    #pragma unroll
              for (int kk = 0; kk < 4; kk++) asm volatile("" : "+r"(ap[kk].x), "+r"(ap[kk].y), "+r"(ap[kk].z), "+r"(ap[kk].w) :: "memory");
              if (lane == 0) mbar_arrive(&empty[(i - 1) % ST]);
            }
          };
          for (int i = 0; i < nk; i += RP) {
    #pragma unroll
            for (int r = 0; r < RP; r++) {
              if (i + r < nk) {
                if (r & 1) stepr(i + r, L[r], Q[r], aB, aA);
                else stepr(i + r, L[r], Q[r], aA, aB);
              }
            }
          }
        } else {
        // ESCC: escapes (weights outside the 12-bit window) as fp32 corrections of the accumulators after the loop:
        // d[row][t] += (exact - decoded) * x[t][k]. x values of the first PQ escapes are loaded now (lane = token), so
        // their latency hides behind the main loop; any further escapes (rare) are loaded after the loop.
        constexpr bool ESCC = (WG_DECX & 1) && WG_ESCC;
        constexpr int TU = BN >= 32 ? BN / 32 : 1, PQ = ESCC ? (BN <= 32 ? 16 : 8) : 1;
        int e0 = 0, e1 = 0;
        unsigned short xh[PQ][TU];
        auto ekg = [&](uint32_t k0) -> int {
          const int L = (k0 >> 3) & 31, ri = (k0 >> 1) & 3, kk = (k0 >> 8) & 3;
          return (int)((k0 >> 10) & 0x3FFFFF) * 64 + kk * 16 + 2 * (L & 3) + (k0 & 1) + 8 * (ri >> 1);
        };
        auto xload = [&](int e, unsigned short (&h)[TU]) {
          const uint32_t k0 = ekey(min(e, ESC_CAP - 1));
          const int kg = ekg(k0);
    #pragma unroll
          for (int u = 0; u < TU; u++) {
            const int t = tt * BN + lane + 32 * u;
            h[u] = 0;
            if (e < e1 && t < m && lane + 32 * u < BN)
              asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(h[u]) : "l"(cp.xp + (size_t)t * Kx + kg));
          }
        };
        auto eapply = [&](int e, const unsigned short (&h)[TU]) {
          const uint32_t base = cp.B4 & 0xFFu;
          const uint32_t k0 = ekey(e);
          const uint32_t ex = __shfl_sync(0xFFFFFFFFu, e < 32 ? E0.y : E1.y, e & 31) & 0xFFFFu;
          const int L = (k0 >> 3) & 31, ri = (k0 >> 1) & 3;
          const int r16 = (L >> 2) + 8 * (ri & 1);
          const uint32_t eh = (ex >> 8) & 0x7Fu, ec = min(max(eh, base), base + 7u);
          const uint32_t dec = (ex & 0x80FFu) | (ec << 8);
          const float dl = __uint_as_float(ex << 16) - __uint_as_float(dec << 16);
          const bool own = (lane >> 2) == (r16 & 7), hf = r16 >> 3;
    #pragma unroll
          for (int j = 0; j < BN / 8; j++)
    #pragma unroll
            for (int e2 = 0; e2 < 2; e2++) {
              const int tok = 8 * j + 2 * (lane & 3) + e2;
              float v = 0.f;
    #pragma unroll
              for (int u = 0; u < TU; u++) {
                const float vu = __shfl_sync(0xFFFFFFFFu, __uint_as_float((uint32_t)h[u] << 16), tok & 31);
                if ((tok >> 5) == u) v = vu;
              }
              if (own) { if (hf) d[4 * j + 2 + e2] += dl * v; else d[4 * j + e2] += dl * v; }
            }
        };
        if constexpr (ESCC) {
          e0 = __popc(__ballot_sync(0xFFFFFFFFu, (E0.x >> 10) < (uint32_t)kb)) +
               __popc(__ballot_sync(0xFFFFFFFFu, (E1.x >> 10) < (uint32_t)kb));
          e1 = __popc(__ballot_sync(0xFFFFFFFFu, (E0.x >> 10) < (uint32_t)(kb + nk))) +
               __popc(__ballot_sync(0xFFFFFFFFu, (E1.x >> 10) < (uint32_t)(kb + nk)));
          if (WG_ESCX & 4) e1 = e0;
          if (WG_ESCX & 8) e1 = min(e1, e0 + 1);
          if (WG_ESCX & 16) e1 = min(e1, e0 + 4);
    #pragma unroll
          for (int q = 0; q < PQ; q++) if (!(WG_ESCX & 1)) xload(e0 + q, xh[q]); else for (int u = 0; u < TU; u++) xh[q][u] = 0;
        }
        constexpr int RNB = (WG_RSNB >= 4 && ST >= 5) ? 4 : (WG_RSNB >= 3 && ST >= 4 && BN >= 128) ? 3 : 2;
        auto step = [&](int i, uint4 (&a)[4], uint4 (&ap)[4]) {
          const int s = i % ST;
          if constexpr (ESCT && WG_ESCTI > 0) if (i == min(WG_ESCTI, nk - 1)) tpref();
          mbar_wait(&full[s], (i / ST) & 1);
          if (i == 0) STAMP(1);
          const unsigned char* As = sm + s * STB;
          uint32_t xe13 = 0;
          if constexpr (WG_C13 && BM != 64) asm volatile("ld.shared.u32 %0, [%1];" : "=r"(xe13) : "r"(smem_u32(As + 12288 + (w * 32 + lane) * 4)));
    #pragma unroll
          for (int kk = 0; kk < 4; kk++) {
            const int o = ((BM == 64 ? (w & 3) : w) * 4 + kk) * 32 + lane;
    #if WG_CMPNODEC == 1
            { const uint2 l_ = *reinterpret_cast<const uint2*>(As + o * 8); a[kk] = make_uint4(l_.x, l_.y, l_.x, l_.y); }
    #elif WG_CMPNODEC == 2
            a[kk] = make_uint4(0x3F803F80u + kk, 0x3F803F80u, 0x3F803F80u, 0x3F803F80u + i);
    #else
            {
              uint2 l_; uint32_t n_;
              asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(l_.x), "=r"(l_.y) : "r"(smem_u32(As + o * 8)));
              asm volatile("ld.shared.u32 %0, [%1];" : "=r"(n_) : "r"(smem_u32(As + (BM == 64 ? 4096 : 8192) + o * 4)));
              a[kk] = WG_C13 ? decode13s(l_, n_, xe13, kk, cp.B4) : decode12(l_, n_, cp.B4);
            }
    #endif
          }
          const uint32_t kt = kb + i;
          if (i == 0) {
            ep = __popc(__ballot_sync(0xFFFFFFFFu, (E0.x >> 10) < (uint32_t)kb)) +
                 __popc(__ballot_sync(0xFFFFFFFFu, (E1.x >> 10) < (uint32_t)kb));
            key = ekey(ep);
          }
          while (!((WG_DECX & 1) && C86BN) && !ESCT && (key >> 10) == kt) {
            const uint32_t val = __shfl_sync(0xFFFFFFFFu, ep < 32 ? E0.y : E1.y, ep & 31);
            if (((key >> 3) & 31) == (uint32_t)lane) {
              const int q = ((key >> 8) & 3) * 4 + ((key >> 1) & 3), hi = key & 1;
    #pragma unroll
              for (int qq = 0; qq < 16; qq++) {
                if (qq == q) {
                  uint32_t& r = (qq & 3) == 0 ? a[qq >> 2].x : (qq & 3) == 1 ? a[qq >> 2].y : (qq & 3) == 2 ? a[qq >> 2].z : a[qq >> 2].w;
                  r = hi ? ((r & 0xFFFFu) | (val << 16)) : ((r & 0xFFFF0000u) | val);
                }
              }
            }
            ep++;
            key = ekey(ep);
          }
          if constexpr (WG_MMAS) {
            // mma.sync per warp: A = this warp's decoded 16-row fragments, B = x tile (128B-swizzled) via ldmatrix
            const uint32_t xb = smem_u32(sm + s * STB + ABYTES);
            constexpr int NPB = BN / 16 * 4 <= 16 ? BN / 16 : 1;   // batch all x fragments of the stage when few
            uint32_t bf[4][NPB][4];
            if constexpr (NPB == BN / 16) {
    #pragma unroll
              for (int kk = 0; kk < 4; kk++)
    #pragma unroll
                for (int np = 0; np < NPB; np++) {
                  const int t = (lane & 7) + ((lane >> 4) << 3) + 16 * np;
                  const int c = 2 * kk + ((lane >> 3) & 1);
                  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                               : "=r"(bf[kk][np][0]), "=r"(bf[kk][np][1]), "=r"(bf[kk][np][2]), "=r"(bf[kk][np][3])
                               : "r"(xb + t * 128 + ((c ^ (t & 7)) << 4)));
                }
            }
    #pragma unroll
            for (int kk = 0; kk < 4; kk++) {
    #pragma unroll
              for (int np = 0; np < BN / 16; np++) {
                const int t = (lane & 7) + ((lane >> 4) << 3) + 16 * np;
                const int c = 2 * kk + ((lane >> 3) & 1);
                uint32_t b0, b1, b2, b3;
                if constexpr (NPB == BN / 16) { b0 = bf[kk][np][0]; b1 = bf[kk][np][1]; b2 = bf[kk][np][2]; b3 = bf[kk][np][3]; }
                else
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(xb + t * 128 + ((c ^ (t & 7)) << 4)));
                if (!WG_NOMMA) {
                  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                               : "+f"(d[8 * np]), "+f"(d[8 * np + 1]), "+f"(d[8 * np + 2]), "+f"(d[8 * np + 3])
                               : "r"(a[kk].x), "r"(a[kk].y), "r"(a[kk].z), "r"(a[kk].w), "r"(b0), "r"(b1));
                  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                               : "+f"(d[8 * np + 4]), "+f"(d[8 * np + 5]), "+f"(d[8 * np + 6]), "+f"(d[8 * np + 7])
                               : "r"(a[kk].x), "r"(a[kk].y), "r"(a[kk].z), "r"(a[kk].w), "r"(b2), "r"(b3));
                }
              }
            }
            __syncwarp();
            if (lane == 0) mbar_arrive(&empty[s]);
            if constexpr (CL == 3) if (lane == 0) mbar_arrive_remote(mapa(smem_u32(&empty[s]), (nt & 1) ^ 1));
            return;
          }
          const uint64_t db = gdesc(sm + s * STB + ABYTES);
    #pragma unroll
          for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
          asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    #pragma unroll
          for (int kk = 0; kk < 4; kk++) if (!WG_NOMMA) wgmma_rs_bn<BN>(d, a[kk], db + 2 * kk);
          asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    #pragma unroll
          for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
          constexpr int SD = BM == 64 ? 2 : 1;      // BM 64: this warpgroup's stages are i = wg, wg + 2, ...
          if (i >= (BM == 64 ? wg : 0) + SD * (RNB - 1)) {
            asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(RNB - 1) : "memory");
    #pragma unroll
            for (int kk = 0; kk < 4; kk++) asm volatile("" : "+r"(ap[kk].x), "+r"(ap[kk].y), "+r"(ap[kk].z), "+r"(ap[kk].w) :: "memory");
            if (lane == 0) mbar_arrive(&empty[(i - SD * (RNB - 1)) % ST]);
            if constexpr (CL == 3) if (lane == 0) mbar_arrive_remote(mapa(smem_u32(&empty[(i - RNB + 1) % ST]), (nt & 1) ^ 1));
          }
        };
        if constexpr (RNB == 4) {
          uint4 aC[4], aD[4];
          for (int i = 0; i < nk; i += 4) {
            step(i, aA, aB);
            if (i + 1 < nk) step(i + 1, aB, aC);
            if (i + 2 < nk) step(i + 2, aC, aD);
            if (i + 3 < nk) step(i + 3, aD, aA);
          }
        } else if constexpr (RNB == 3) {
          uint4 aC[4];
          for (int i = 0; i < nk; i += 3) {
            step(i, aA, aB);
            if (i + 1 < nk) step(i + 1, aB, aC);
            if (i + 2 < nk) step(i + 2, aC, aA);
          }
        } else if constexpr (BM == 64) {
          static_assert(BM != 64 || RNB == 2, "BM 64 compressed: RSNB 2 only");
          for (int i = wg; i < nk; i += 4) {
            step(i, aA, aB);
            if (i + 2 < nk) step(i + 2, aB, aA);
          }
        } else {
          for (int i = 0; i < nk; i += 2) {
            step(i, aA, aB);
            if (i + 1 < nk) step(i + 1, aB, aA);
          }
        }
        if constexpr (ESCC) {
          asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
          for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
    #pragma unroll
          if (!(WG_ESCX & 2)) {
    #pragma unroll
          for (int q = 0; q < PQ; q++) if (e0 + q < e1) eapply(e0 + q, xh[q]);
          for (int e = e0 + PQ; e < e1; e++) { unsigned short h[TU]; xload(e, h); eapply(e, h); }
          }
        }

        }
      } else if constexpr (BM == 64) {
        for (int i = wg; i < nk; i += 2) {
          const int s = i % ST;
          mbar_wait(&full[s], (i / ST) & 1);
          if (i == 0) STAMP(1);
          if constexpr (WG_CPA) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          const uint64_t da = gdesc(sm + s * STB), db = gdesc(sm + s * STB + ABYTES);
    #pragma unroll
          for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
          asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    #pragma unroll
          for (int k = 0; k < 4; k++) wgmma_bn<BN>(d, da + 2 * k, db + 2 * k);
          asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    #pragma unroll
          for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
          if (i >= 2) {
            asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
            if (lane == 0) mbar_arrive(&empty[(i - 2) % ST]);
          }
        }
      } else
      for (int i = 0; i < nk; i++) {
        const int s = DEC ? i % DR : i % ST;
        if constexpr (DEC) mbar_wait(&dfull[s], (i / DR) & 1); else if (!WG_NOWAIT) mbar_wait(&full[s], (i / ST) & 1); else if (i >= 2) mbar_wait(&full[(i - 2) % ST], ((i - 2) / ST) & 1);
        if (ct == 0 && i < 128) TRACE(384 + i);
        if constexpr (WG_CPA) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if (WG_BPRE > 0 && !CMP && CL != 3 && i < WG_BPRE) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if (i == 0) STAMP(1);
        unsigned char* const SB = DEC ? sm + s * DSTB : sm + s * STB;
        unsigned char* const DS = sm + CDOFF + (wg * CDS + i % CDS) * 8192;   // CDEC: this warpgroup's decoded slot
        if constexpr (CDEC) {
          const unsigned char* C = sm + s * CASTR;
          const int t = ct & 127;
          const uint32_t dsb = smem_u32(DS) + (t >> 3) * 128 + (((t & 7) ^ ((t >> 3) & 7)) << 4);
          uint2 Lq[4]; uint32_t Nq[4];
    #pragma unroll
          for (int q = 0; q < 4; q++) {
            Lq[q] = reinterpret_cast<const uint2*>(C)[wg * 512 + q * 128 + t];
            Nq[q] = reinterpret_cast<const uint32_t*>(C + 8192)[wg * 512 + q * 128 + t];
          }
    #pragma unroll
          for (int q = 0; q < 4; q++) {
            const uint4 v = (WG_DECX & 2) ? make_uint4(Lq[q].x, Lq[q].y, Nq[q], 0u) : decode12(Lq[q], Nq[q], cp.B4);
            asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(dsb + q * 2048), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
          }
          // exact escapes, patched by the thread that wrote the chunk (inline list of the block, rare global overflow)
          const uint2* EA = reinterpret_cast<const uint2*>(C + 12288);
          const uint2 h = EA[0];
          const int n1 = min((int)h.x, 31);
          auto patch = [&](uint2 ev) {
            const int e = ev.x >> 3;
            if ((e >> 9) == wg && (e & 127) == t) {
              const int r = (ev.x >> 6) - wg * 64, k = ev.x & 63, c = k >> 3;
              *reinterpret_cast<uint16_t*>(DS + r * 128 + ((c ^ (r & 7)) << 4) + (k & 7) * 2) = (uint16_t)ev.y;
            }
          };
          if (!(WG_DECX & 1)) {
            for (int j = 0; j < n1; j++) patch(EA[1 + j]);
            for (int j = 31; j < (int)h.x; j++) patch(cp.esc[h.y + j]);
          }
          __syncwarp();
          if (lane == 0) mbar_arrive(&empty[s]);    // the compressed block is consumed: release it now
          if (!(WG_DECX & 8)) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          asm volatile("bar.sync %0, 128;" :: "r"(4 + wg) : "memory");
          mbar_wait(&fullB[i % WG_CSB], (i / WG_CSB) & 1);
        }
        const uint64_t da = gdesc(CDEC ? DS : SB + wg * 8192), db = gdesc(CDEC ? sm + CBB + (i % WG_CSB) * BN * 128 : DEC ? sm + DRB + (i % ST) * CSTB + CBOFF : SB + ABYTES);
    #pragma unroll
        for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
    #pragma unroll
        for (int q = 0; q < NR2; q++) asm volatile("" : "+f"(d2[q]) :: "memory");
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        if (DUAL && (i & 1)) {
    #pragma unroll
          for (int k = 0; k < 4; k++) if (!WG_NOMMA) wgmma_bn<BN>(d2, da + 2 * k, db + 2 * k);
        } else {
    #pragma unroll
          for (int k = 0; k < 4; k++) if (!WG_NOMMA) wgmma_bn<BN>(d, da + 2 * k, db + 2 * k);
        }
        if constexpr (RT2) {
          const uint64_t dl = gdesc(SB + BM * 128 + wg * 8192);
    #pragma unroll
          for (int k = 0; k < 4; k++) wgmma_bn<BN>(d, dl + 2 * k, db + 2 * k);
        }
        if constexpr (BM == 256) {
          const uint64_t da2 = gdesc(sm + s * STB + 16384 + wg * 8192);
    #pragma unroll
          for (int q = 0; q < NR2; q++) asm volatile("" : "+f"(d2[q]) :: "memory");
    #pragma unroll
          for (int k = 0; k < 4; k++) wgmma_bn<BN>(d2, da2 + 2 * k, db + 2 * k);
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    #pragma unroll
        for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
    #pragma unroll
        for (int q = 0; q < NR2; q++) asm volatile("" : "+f"(d2[q]) :: "memory");
        // keep DW wgmma groups in flight (small per-stage groups are latency-bound); release the stage DW back
        constexpr int DW = DEC ? WG_DECDW : CDEC ? CDW : (BN <= 32 ? WG_DW32 : (ST >= 6 ? WG_DW6 : 1));
        static_assert(DEC ? DW <= DR - 1 : CDEC ? DW <= WG_CSB - 2 : DW <= ST - 2, "DW");
        if (i >= DW) {
          asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(DW) : "memory");
          if (ARR1) {
            // one signalling thread per consumer warpgroup and destination CTA (wgmma completion is warpgroup-wide)
            const int wq = (ct >> 5) & 3;
            if (lane == 0 && wq == 0) mbar_arrive(&empty[(i - DW) % ST]);
            if constexpr (CL == 3) if (lane == 0 && wq == 1) mbar_arrive_remote(mapa(smem_u32(&empty[(i - DW) % ST]), (nt & 1) ^ 1));
            if constexpr (CL == 6) if (lane == 0 && wq == 1) mbar_arrive_remote(mapa(smem_u32(&empty[(i - DW) % ST]), (blockIdx.x & 1) ^ 1));
          } else
          if (lane == 0) {
            if constexpr (DEC) mbar_arrive(&dempty[(i - DW) % DR]);
            if constexpr (CDEC) mbar_arrive(&emptyB[(i - DW) % WG_CSB]); else
            mbar_arrive(&empty[(i - DW) % ST]);
            if (!DEC && ct == 0 && i - DW < 128) TRACE(128 + i - DW);
            if constexpr (CL == 3) mbar_arrive_remote(mapa(smem_u32(&empty[(i - DW) % ST]), (nt & 1) ^ 1));
            if constexpr (CL == 6) mbar_arrive_remote(mapa(smem_u32(&empty[(i - DW) % ST]), (blockIdx.x & 1) ^ 1));
          }
        }
      }
      if (WG_NOWAIT) for (int i = max(nk - 2, 0); i < nk; i++) mbar_wait(&full[i % ST], (i / ST) & 1);
      asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    #pragma unroll
      for (int q = 0; q < NR; q++) asm volatile("" : "+f"(d[q]) :: "memory");
    #pragma unroll
      for (int q = 0; q < NR2; q++) asm volatile("" : "+f"(d2[q]) :: "memory");
      if constexpr (DUAL) {
    #pragma unroll
        for (int q = 0; q < NR; q++) d[q] += d2[q];
      }
      STAMP(2);
      if constexpr (CL == 3 || CL == 6) cluster_arrive();          // no more remote traffic from me (wait before exit)
      asm volatile("bar.sync 1, 256;" ::: "memory");   // all consumers done with the pipeline smem

      // epilogue tile in smem: T[token][row], row stride RS elements
      constexpr bool RATM = WG_RATM && WG_BULKA && CL == 1 && !CMP && BM == 128;
      constexpr int RS = RATM ? BM : BM + (OUTF32 ? 4 : 8);
      constexpr int TOFF = (CL == 2 || BM == 64) ? NJ * 256 * 16 : 0;
      constexpr int NJS = BM == 64 ? NJ / 2 : NJ;     // j groups per thread after the BM 64 exchange
      const int wr = BM == 64 ? (w & 3) : (w & 7);    // 16-row slab of this warp
      const int r0 = wr * 16 + (lane >> 2), c0 = (lane & 3) * 2;
      auto jmap = [&](int jl) { return BM == 64 ? jl + wg * NJS : jl; };
      auto put = [&](int j, float4 v, int ro = 0) {
        const int c = j * 8 + c0;
        if constexpr (OUTF32) {
          float* T = reinterpret_cast<float*>(sm + TOFF);
          T[c * RS + r0 + ro] = v.x; T[(c + 1) * RS + r0 + ro] = v.y; T[c * RS + r0 + ro + 8] = v.z; T[(c + 1) * RS + r0 + ro + 8] = v.w;
        } else {
          // stmatrix .trans: 8x8 blocks (features x tokens) land as token rows of 8 features
          __nv_bfloat16* T = reinterpret_cast<__nv_bfloat16*>(sm + TOFF);
          const uint32_t addr = smem_u32(T + (j * 8 + (lane & 7)) * RS + wr * 16 + ro + ((lane >> 3) & 1) * 8);
          asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};"
                       :: "r"(addr), "r"(pack_bf2(v.x, v.y)), "r"(pack_bf2(v.z, v.w)) : "memory");
        }
      };
      // split-K partials: fp32 for the fp32 (router) output, bf16 (4 per thread per j) for bf16 outputs
      using PT = typename std::conditional<OUTF32, float4, uint2>::type;
      auto pk = [](float4 v) -> PT {
        if constexpr (OUTF32) return v;
        else return make_uint2(pack_bf2(v.x, v.y), pack_bf2(v.z, v.w));
      };
      constexpr int PSZ = sizeof(PT);
      PT* wsp = reinterpret_cast<PT*>(ws);
      const int SKg = CL == 2 ? SK / 2 : SK, pg = CL == 2 ? p / 2 : p;
      int jb = 0, je = NJS;
      if constexpr (BM == 64) {
        // WG0 keeps j in [0, NJ/2), WG1 keeps [NJ/2, NJ); the other half goes through smem. Sum = WG0 part + WG1 part.
        float4* X = reinterpret_cast<float4*>(sm);
        const int lt = ct & 127;
    #pragma unroll
        for (int u = 0; u < NJS; u++) {
          const int j = wg == 0 ? NJS + u : u;
          X[(u * 2 + (wg ^ 1)) * 128 + lt] = make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3]);
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");
        PT* slot = wsp + (size_t)(g * SK + p) * NJS * 256 + ct;
    #pragma unroll
        for (int u = 0; u < NJS; u++) {
          const int j = wg == 0 ? u : NJS + u;
          const float4 o = X[(u * 2 + wg) * 128 + lt];
          float4 a = make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3]);
          if (wg == 0) f4add(a, o); else { float4 t = o; f4add(t, a); a = t; }
          if (SK == 1 || la == 2) put(j, a); else st_cg(slot + u * 256, pk(a));
        }
        if (la == 2) je = NJ;   // RA: every token group of the tile is in T now
      } else if constexpr (CL == 2) {
        // cluster pair = the two K-halves of one split: reduce through DSMEM, rank r owns j in [r*NJ/2, (r+1)*NJ/2)
        // each rank pushes the half of the tile its peer owns straight into the peer's smem (remote stores),
        // then adds the received half to its own registers: p0 + p1 in a fixed order.
        constexpr int H = NJ / 2;
        PT* S = reinterpret_cast<PT*>(sm);                         // my partial of the peer's half
        PT* R = reinterpret_cast<PT*>(sm + H * 256 * PSZ);         // the peer's partial of my half
        const int rank = p & 1;
        PT* slot = wsp + ((size_t)(g * SKg + pg) * NJ) * 256 + ct;
        jb = rank * H; je = jb + H;
        if (ct == 0) mbar_expect(&rbar, H * 256 * PSZ);
        cluster_sync();   // the peer is out of its main loop (its smem is free) and expects my bytes
        STAMP(3);
        if (rank == 0) {
    #pragma unroll
          for (int u = 0; u < H; u++) S[u * 256 + ct] = pk(make_float4(d[4 * (H + u)], d[4 * (H + u) + 1], d[4 * (H + u) + 2], d[4 * (H + u) + 3]));
        } else {
    #pragma unroll
          for (int u = 0; u < H; u++) S[u * 256 + ct] = pk(make_float4(d[4 * u], d[4 * u + 1], d[4 * u + 2], d[4 * u + 3]));
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("bar.sync 1, 256;" ::: "memory");
        if (ct == 0)
          asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                       :: "r"(mapa(smem_u32(R), rank ^ 1)), "r"(smem_u32(S)), "r"(H * 256 * PSZ), "r"(mapa(smem_u32(&rbar), rank ^ 1))
                       : "memory");
        mbar_wait(&rbar, 0);
        cluster_arrive();  // my peer's copy into me is done; (wait before exit: my copy into the peer is done)
        STAMP(4);
        if (rank == 0) {
    #pragma unroll
          for (int u = 0; u < H; u++) {
            float4 a = make_float4(d[4 * u], d[4 * u + 1], d[4 * u + 2], d[4 * u + 3]);
            f4add(a, upk(R[u * 256 + ct]));
            if (SKg == 1 || la == 2) put(u, a); else st_cg(slot + u * 256, pk(a));
          }
        } else {
    #pragma unroll
          for (int u = 0; u < H; u++) {
            float4 a = upk(R[u * 256 + ct]);
            f4add(a, make_float4(d[4 * (H + u)], d[4 * (H + u) + 1], d[4 * (H + u) + 2], d[4 * (H + u) + 3]));
            if (SKg == 1 || la == 2) put(H + u, a); else st_cg(slot + (H + u) * 256, pk(a));
          }
        }
      } else if (SK == 1 || la == 2) {
    #pragma unroll
        for (int j = 0; j < NJ; j++) put(j, make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3]));
        if constexpr (BM == 256) {
    #pragma unroll
          for (int j = 0; j < NJ; j++) put(j, make_float4(d2[4 * j], d2[4 * j + 1], d2[4 * j + 2], d2[4 * j + 3]), 128);
        }
      } else if constexpr (BM != 256) {
        PT* slot = wsp + (size_t)(g * SK + p) * NJS * 256;
    #pragma unroll
        for (int j = 0; j < NJ; j++) st_cg(slot + j * 256 + ct, pk(make_float4(d[4 * j], d[4 * j + 1], d[4 * j + 2], d[4 * j + 3])));
      }
      if (SKg > 1 && la != 2) {
        asm volatile("bar.sync 1, 256;" ::: "memory");
        STAMP(3);
        __shared__ int la_last;
        if (ct == 0) {
          int old, v;
          asm volatile("fence.acq_rel.gpu;\n\tatom.add.relaxed.gpu.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + g) : "memory");
          if (la) {
            // last arriver of the group reduces the whole tile; the others are done
            la_last = (old % SK) == SK - 1;
            asm volatile("fence.acq_rel.gpu;" ::: "memory");
          } else {
            const int target = (old / SK + 1) * SK;
            do {
              asm volatile("ld.acquire.gpu.s32 %0, [%1];" : "=r"(v) : "l"(cnt + g) : "memory");
            } while (v - target < 0);
          }
        }
        asm volatile("bar.sync 1, 256;" ::: "memory");
        STAMP(4);
        if (la) {
          if (!la_last) {
            if constexpr (CL >= 2) cluster_wait();
            return;
          }
          jb = 0; je = NJS;
        } else {
          jb = (p * NJS) / SK; je = ((p + 1) * NJS) / SK;
        }
        const PT* src = wsp + (size_t)g * SKg * NJS * 256 + ct;
        const int tot = (je - jb) * SKg;   // items (j-major, split-minor): fixed summation order
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
        constexpr int FB = WG_FB;
    #pragma unroll 1
        for (int b0 = 0; b0 < tot; b0 += FB) {
          PT v[FB];
    #pragma unroll
          for (int u = 0; u < FB; u++) {
            const int idx = min(b0 + u, tot - 1);
            const int j = jb + idx / SKg, q = idx - (idx / SKg) * SKg;
            v[u] = __ldcg(src + (q * NJS + j) * 256);
          }
    #pragma unroll
          for (int u = 0; u < FB; u++) {
            const int idx = b0 + u;
            if (idx < tot) {
              f4add(s, upk(v[u]));
              if (idx % SKg == SKg - 1) { put(jmap(jb + idx / SKg), s); s = make_float4(0.f, 0.f, 0.f, 0.f); }
            }
          }
          if (b0 == 0) STAMP(6);
        }
      }
      const bool ra = la == 2 && SKg > 1;
      if ((ra && !WG_RARED) || (WG_BULKST && BM != 64)) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync 1, 256;" ::: "memory");
      if constexpr (ESCT) {
        // add the escape corrections of this warp's rows (its own 16-row slab: no other warp touches them)
        __nv_bfloat16* T = reinterpret_cast<__nv_bfloat16*>(sm + TOFF);
        const uint32_t base = cp.B4 & 0xFFu;
        auto tapply = [&](int e, const unsigned short (&h)[TUT], bool v) {
          const int ec_ = min(e, ESC_CAP - 1);
          const uint32_t k0 = tkey(ec_);
          const uint32_t ex = __shfl_sync(0xFFFFFFFFu, ec_ < 32 ? E0p.y : E1p.y, ec_ & 31) & 0xFFFFu;
          const int L = (k0 >> 3) & 31, ri = (k0 >> 1) & 3;
          const int R = wr * 16 + (L >> 2) + 8 * (ri & 1);
          const uint32_t eh = (ex >> 8) & 0x7Fu, ecl = min(max(eh, base), base + (WG_C13 ? 15u : 7u));
          const uint32_t dec = (ex & 0x80FFu) | (ecl << 8);
          const float dl = v ? __uint_as_float(ex << 16) - __uint_as_float(dec << 16) : 0.f;
    #pragma unroll
          for (int u = 0; u < TUT; u++) {
            const int t = lane + 32 * u;
            if (v && t < BN) {
              __nv_bfloat16* q = T + (size_t)t * RS + R;
              *q = __float2bfloat16(__bfloat162float(*q) + dl * __uint_as_float((uint32_t)h[u] << 16));
            }
          }
        };
    #pragma unroll
        for (int q = 0; q < PQT; q++) {
          if (te0 + q >= te1) break;   // warp-uniform: only this warp's actual escapes
          tapply(te0 + q, xT[q], BM != 64 || wg == 0);
        }
        if (BM != 64 || wg == 0) for (int e = te0 + PQT; e < te1; e++) { unsigned short h[TUT]; tload(e, h); tapply(e, h, true); }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("bar.sync 1, 256;" ::: "memory");
      }
      STAMP(7);
      if (ra) {
        // split-K by reduction into the zeroed output: one bulk add per token row of BM features
        mbar_wait(&zbar, 0);
        if constexpr (!WG_RARED) asm volatile("fence.proxy.async.global;" ::: "memory");
        if constexpr (RATM) {
          // the whole partial tile [BN tokens][BM features] in one tensor reduce-add (rows past m are clipped)
          if (ct == 0) {
            if constexpr (OUTF32)
              asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                           :: "l"((uint64_t)&tmA), "r"(nt * BM), "r"(tt * BN), "r"(smem_u32(sm + TOFF)) : "memory");
            else
              asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                           :: "l"((uint64_t)&tmA), "r"(nt * BM), "r"(tt * BN), "r"(smem_u32(sm + TOFF)) : "memory");
            asm volatile("cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group.read 0;" ::: "memory");
          }
          return;
        }
        const int tb0 = tt * BN;
        if constexpr (WG_RARED) {
          // thread-issued vector reductions (16 B each) instead of TMA bulk ops: the per-SM bulk write path is slow
          constexpr int ESZ = OUTF32 ? 4 : 2, CPR = BM * ESZ / 16;
          const int c0r = jb * 8, nrow = min(je * 8, m - tb0) - c0r;
          for (int e = ct; e < nrow * CPR; e += 256) {
            const int c = c0r + e / CPR, q = e % CPR;
            const uint4 v = *reinterpret_cast<const uint4*>(sm + TOFF + (size_t)c * RS * ESZ + q * 16);
            unsigned char* o = reinterpret_cast<unsigned char*>(out) + ((size_t)(tb0 + c) * N + nt * BM) * ESZ + q * 16;
            if constexpr (OUTF32)
              asm volatile("red.global.v4.f32.add [%0], {%1, %2, %3, %4};" :: "l"(o), "f"(__uint_as_float(v.x)), "f"(__uint_as_float(v.y)),
                           "f"(__uint_as_float(v.z)), "f"(__uint_as_float(v.w)) : "memory");
            else
              asm volatile("red.global.v4.bf16x2.add.noftz [%0], {%1, %2, %3, %4};" :: "l"(o), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
          }
          if constexpr (CL >= 2) cluster_wait();
          return;
        }
        for (int c = jb * 8 + ct; c < je * 8; c += 256) {
          if (tb0 + c >= m) continue;
          unsigned char* o = reinterpret_cast<unsigned char*>(out) + ((size_t)(tb0 + c) * N + nt * BM) * (OUTF32 ? 4 : 2);
          const uint32_t s_ = smem_u32(sm + TOFF + (size_t)c * RS * (OUTF32 ? 4 : 2));
          if (WG_RAX == 2) continue;
          if (WG_RAX == 1)
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"(o), "r"(s_), "n"(BM * (OUTF32 ? 4 : 2)) : "memory");
          else if constexpr (OUTF32)
            asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" :: "l"(o), "r"(s_), "n"(BM * 4) : "memory");
          else
            asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 [%0], [%1], %2;" :: "l"(o), "r"(s_), "n"(BM * 2) : "memory");
        }
        asm volatile("cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group.read 0;" ::: "memory");
        if constexpr (CL >= 2) cluster_wait();
        return;
      }
    #if WG_BULKST
      if constexpr (BM != 64) {
        // one bulk store per token row of BM features
        const int tb0 = tt * BN;
        if constexpr (WG_RARED && !CMP) {
          // thread-issued vector reductions (16 B each) instead of TMA bulk ops: the per-SM bulk write path is slow
          constexpr int ESZ = OUTF32 ? 4 : 2, CPR = BM * ESZ / 16;
          const int c0r = jb * 8, nrow = min(je * 8, m - tb0) - c0r;
          for (int e = ct; e < nrow * CPR; e += 256) {
            const int c = c0r + e / CPR, q = e % CPR;
            const uint4 v = *reinterpret_cast<const uint4*>(sm + TOFF + (size_t)c * RS * ESZ + q * 16);
            unsigned char* o = reinterpret_cast<unsigned char*>(out) + ((size_t)(tb0 + c) * N + nt * BM) * ESZ + q * 16;
            if constexpr (OUTF32)
              asm volatile("red.global.v4.f32.add [%0], {%1, %2, %3, %4};" :: "l"(o), "f"(__uint_as_float(v.x)), "f"(__uint_as_float(v.y)),
                           "f"(__uint_as_float(v.z)), "f"(__uint_as_float(v.w)) : "memory");
            else
              asm volatile("red.global.v4.bf16x2.add.noftz [%0], {%1, %2, %3, %4};" :: "l"(o), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
          }
          if constexpr (CL >= 2) cluster_wait();
          return;
        }
        for (int c = jb * 8 + ct; c < je * 8; c += 256) {
          if (tb0 + c >= m) continue;
          unsigned char* o = reinterpret_cast<unsigned char*>(out) + ((size_t)(tb0 + c) * N + nt * BM) * (OUTF32 ? 4 : 2);
          asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                       :: "l"(o), "r"(smem_u32(sm + TOFF + (size_t)c * RS * (OUTF32 ? 4 : 2))), "n"(BM * (OUTF32 ? 4 : 2)) : "memory");
        }
        asm volatile("cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group.read 0;" ::: "memory");
        STAMP(5);
        if constexpr (CL >= 2) cluster_wait();
        return;
      }
    #endif
      // coalesced copy of the tokens of j groups [jb, je) (both halves for BM 64): BM rows per token
      constexpr int CPT = BM * (OUTF32 ? 4 : 2) / 16;  // 16-byte chunks per token
      constexpr int JW = BM == 64 ? 2 : 1;
      const int tbase = tt * BN;
      for (int e = ct; e < (je - jb) * JW * 8 * CPT; e += 256) {
        const int q = e % CPT, tk = (e / CPT) % 8, r = e / (CPT * 8);
        const int c = (jb + r / JW + (r % JW) * NJS) * 8 + tk;
        if (tbase + c >= m) continue;
        uint4 v = *reinterpret_cast<const uint4*>(sm + TOFF + (size_t)c * RS * (OUTF32 ? 4 : 2) + q * 16);
        unsigned char* o = reinterpret_cast<unsigned char*>(out) + ((size_t)(tbase + c) * N + nt * BM) * (OUTF32 ? 4 : 2) + q * 16;
        *reinterpret_cast<uint4*>(o) = v;
      }
      STAMP(5);
      if constexpr (CL >= 2) cluster_wait();
    }

    typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                 CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
    static EncodeFn get_encode() {
      static EncodeFn fn = nullptr;
      if (!fn) {
        cudaDriverEntryPointQueryResult q;
        void* p = nullptr;
        TORCH_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) == cudaSuccess && p,
                    "no cuTensorMapEncodeTiled");
        fn = (EncodeFn)p;
      }
      return fn;
    }
    static CUtensorMap make_omap(const void* ptr, int rows, int cols, int box_cols, int box_rows, bool f32) {
      CUtensorMap tm;
      const int es = f32 ? 4 : 2;
      cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
      cuuint64_t strides[1] = {(cuuint64_t)cols * es};
      cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows};
      cuuint32_t ess[2] = {1, 1};
      CUresult r = get_encode()(&tm, f32 ? CU_TENSOR_MAP_DATA_TYPE_FLOAT32 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims,
                                strides, box, ess, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      TORCH_CHECK(r == CUDA_SUCCESS, "out tensor map encode failed ", (int)r);
      return tm;
    }
    static CUtensorMap make_map(const void* ptr, int rows, int cols, int box_rows) {
      CUtensorMap tm;
      cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
      cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
      cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
      cuuint32_t es[2] = {1, 1};
      CUresult r = get_encode()(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, WG_PROMO,
                                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
      TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed ", (int)r);
      return tm;
    }

    template <int BN, int ST, bool OUTF32, int CL, bool CMP = false, int BM = 128>
    void launch_wg(const torch::Tensor& A, const torch::Tensor& x, torch::Tensor& out, torch::Tensor& ws, torch::Tensor& cnt,
                   int N, int SK, CP cp = CP{}, int KAc = 0, int LA_ARG = 0) {
      if (!CMP && WG_BULKA) cp.wlo = reinterpret_cast<const uint8_t*>(A.data_ptr());
      if (!CMP) cp.ap = reinterpret_cast<const __nv_bfloat16*>(A.data_ptr());
      cp.xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
      const int m = x.size(0), Kx = x.size(1), KA = CMP ? KAc : A.size(1);
      const int NTN = N / BM, TT = (m + BN - 1) / BN, G = NTN * TT * SK;
      TORCH_CHECK(N % BM == 0 && KA % 64 == 0 && Kx % 64 == 0 && KA % Kx == 0, "bad shape");
      TORCH_CHECK(SK == 1 || (G <= 132 && (size_t)G * BN * 128 * 4 <= (size_t)ws.numel() * 4 && NTN * TT <= cnt.numel()), "bad split");
      CUtensorMap tb = make_map(x.data_ptr(), m, Kx, ((CL == 3 && !WG_NOMC) || (WG_BSPLIT > 1 && CL != 3)) ? BN / (CL == 3 ? 2 : WG_BSPLIT) : BN);
      CUtensorMap ta = CMP ? tb : (WG_RATM && WG_BULKA && CL == 1 && BM == 128 && LA_ARG == 2 && SK > 1)
          ? make_omap(out.data_ptr(), m, N, BM, BN, OUTF32) : make_map(A.data_ptr(), A.size(0), KA, CL == 6 ? BM / 2 : BM - WG_ACUT);
      TORCH_CHECK(CL != 6 || TT % 2 == 0, "weight multicast needs an even number of token blocks");
      TORCH_CHECK(CL != 3 || NTN % 2 == 0, "multicast needs an even number of n tiles");
      constexpr bool RT2H = WG_RT2 && OUTF32 && !CMP && WG_BULKA && BM == 128 && BN <= 128 && (CL == 1 || CL == 2);
      constexpr int STB = (CMP ? (WG_RWA ? BN : ((WG_DEC || WG_CDEC || (WG_C13 && BM != 64)) ? 104 + BN : (BM == 64 ? 48 : 96) + BN)) : (RT2H ? 2 : 1) * BM + BN) * 128;
      constexpr int EPI = BN * (BM + (OUTF32 ? 4 : 8)) * (OUTF32 ? 4 : 2);
      constexpr int EPI2 = EPI + ((CL == 2 || BM == 64) ? BN / 8 * 256 * 16 : 0);
      constexpr int RINGS = (CMP && WG_DEC) ? (BN <= 32 ? WG_DR32 : WG_DR128) * BM * 128 + ST * STB : (CMP && WG_CDEC) ? (ST * 12544 + 1023) / 1024 * 1024 + WG_CSB * BN * 128 + 2 * (WG_CDW + 1) * 8192 : ST * STB;
      constexpr int SMEM = (RINGS > EPI2 ? RINGS : EPI2) + 1024;
      static_assert(SMEM <= 227 * 1024, "smem");
      TORCH_CHECK(CL != 2 || SK % 2 == 0, "SK % CL");
      auto kern = wg_kernel<BN, ST, OUTF32, CL, CMP, BM>;
      static bool attr = false;
      if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); attr = true; }
      cudaLaunchConfig_t lc = {};
      lc.gridDim = dim3(G);
      lc.blockDim = dim3((CMP && WG_DEC) ? 512 : 384);
      lc.dynamicSmemBytes = SMEM;
      lc.stream = at::cuda::getCurrentCUDAStream();
      cudaLaunchAttribute la[2];
      int na = 0;
      if (CL > 1) {
        la[na].id = cudaLaunchAttributeClusterDimension;
        la[na].val.clusterDim.x = 2; la[na].val.clusterDim.y = 1; la[na].val.clusterDim.z = 1;
        na++;
      }
      if (SK > (CL == 2 ? 2 : 1) && WG_COOP && LA_ARG != 1) { la[na].id = cudaLaunchAttributeCooperative; la[na].val.cooperative = 1; na++; }
      lc.attrs = la;
      lc.numAttrs = na;
      cudaError_t err = cudaLaunchKernelEx(&lc, kern, ta, tb, out.data_ptr(), reinterpret_cast<float4*>(ws.data_ptr<float>()),
                                           cnt.data_ptr<int>(), m, N, KA, Kx, NTN, SK,
                                           reinterpret_cast<long long*>(ws.data_ptr<float>() + ws.numel() - 4096), cp, LA_ARG);
      TORCH_CHECK(err == cudaSuccess, "wg launch failed: ", cudaGetErrorString(err));
    }

    void wg_gemm(torch::Tensor A, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t N, int64_t SK,
                 int64_t BN, int64_t CLa) {
      const bool f32 = out.scalar_type() == torch::kFloat32;
      const int CL = CLa & 15, la = CLa >> 4;
      if (CL == 3) {
        if (BN == 128 && !f32) return launch_wg<128, 6, false, 3>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
      }
      if (CL == 6) {
        if (BN == 128 && !f32) return launch_wg<128, WG_ST6C, false, 6>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
        if (BN == 64 && !f32) return launch_wg<64, 8, false, 6>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
        if (BN == 64 && f32) return launch_wg<64, 8, true, 6>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
        if (BN == 32 && f32) return launch_wg<32, 10, true, 6>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
        if (BN == 16 && !f32) return launch_wg<16, 12, false, 6>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
        if (BN == 32 && !f32) return launch_wg<32, 10, false, 6>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
      }
      if (CL == 5) {   // BM = 256 (split-K only by reduce-add)
        TORCH_CHECK(SK == 1 || la == 2, "BM 256 needs SK 1 or reduce-add");
        if (BN == 128 && !f32) return launch_wg<128, 4, false, 1, false, 256>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
        if (BN == 64 && !f32) return launch_wg<64, 5, false, 1, false, 256>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
      }
      if (CL == 4) {   // BM = 64
        if (BN == 32 && !f32) return launch_wg<32, 12, false, 1, false, 64>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
        if (BN == 128 && !f32) return launch_wg<128, 7, false, 1, false, 64>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
        if (BN == 256 && !f32) return launch_wg<256, 4, false, 1, false, 64>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
      }
      if (CL == 2) {
        if (BN == 256 && !f32) return launch_wg<256, 4, false, 2>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
        if (BN == 128 && !f32) return launch_wg<128, 6, false, 2>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
        if (BN == 128 && f32) return launch_wg<128, WG_RT2 ? 4 : 6, true, 2>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
        if (BN == 32 && !f32) return launch_wg<32, 10, false, 2>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
        if (BN == 64 && !f32) return launch_wg<64, 8, false, 2>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
      }
      if (BN == 256 && !f32) return launch_wg<256, 4, false, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
      if (BN == 128 && !f32) return launch_wg<128, WG_ST1C, false, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
      if (BN == 64 && !f32) return launch_wg<64, 8, false, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
      if (BN == 32 && !f32) return launch_wg<32, 10, false, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
      if (BN == 32 && f32) return launch_wg<32, WG_RT2 ? 6 : 10, true, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
      if (BN == 256 && f32) return launch_wg<256, 4, true, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
      if (BN == 128 && f32) return launch_wg<128, WG_RT2 ? 4 : 6, true, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
      if (BN == 64 && f32) return launch_wg<64, WG_RT2 ? 5 : 8, true, 1>(A, x, out, ws, cnt, N, SK, CP{}, 0, la);
      TORCH_CHECK(false, "no wg instance");
    }

    void wgc_gemm(torch::Tensor wlo, torch::Tensor wnb, torch::Tensor esc, torch::Tensor eoff, int64_t B4, int64_t KA,
                  torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t N, int64_t SK, int64_t BN, int64_t CLa) {
      const int CL = CLa & 15, la = (CLa >> 4) & 3;
      CP cp{wlo.data_ptr<uint8_t>(), wnb.data_ptr<uint8_t>(), reinterpret_cast<const uint2*>(esc.data_ptr<int>()), eoff.data_ptr<int>(),
            (uint32_t)B4};
      TORCH_CHECK(out.scalar_type() == torch::kBFloat16, "wgc: bf16 out only");
    #if WG_CDEC
      if (CL == 2 && BN == 32) return launch_wg<32, WG_CST32, false, 2, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
      if (CL == 1 && BN == 32) return launch_wg<32, WG_CST32, false, 1, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
      if (CL == 1 && BN == 128) return launch_wg<128, WG_CST128, false, 1, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
      TORCH_CHECK(false, "no CDEC instance");
    #else
    #if !WG_DEC
    #if WG_ESCT
      if (CL == 4 && BN == 32) return launch_wg<32, 16, false, 1, true, 64>(x, x, out, ws, cnt, N, SK, cp, KA, la);
    #endif
      if (CL == 3 && BN == 128) return launch_wg<128, 7, false, 3, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
      if (CL == 2) {
        if (BN == 256) return launch_wg<256, 4, false, 2, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
        if (BN == 128) return launch_wg<128, 7, false, 2, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
        if (BN == 32) return launch_wg<32, 12, false, 2, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
      }
    #endif
    #if WG_DEC
      TORCH_CHECK(CL == 1, "DEC: CL 1 only");
      if (BN == 128) return launch_wg<128, WG_CR128, false, 1, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
      if (BN == 32) return launch_wg<32, WG_CR32, false, 1, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
    #else
      if (BN == 256) return launch_wg<256, 4, false, 1, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
      if (BN == 128) return launch_wg<128, 6, false, 1, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
      if (BN == 32 && (CLa & 64)) return launch_wg<32, 5, false, 1, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
      if (BN == 32) return launch_wg<32, WG_CSTN, false, 1, true>(x, x, out, ws, cnt, N, SK, cp, KA, la);
    #endif
    #endif
      TORCH_CHECK(false, "no wgc instance");
    }
    """.replace("WGMMA_FNS", _wgc_wgmma_fn(16) + "".join(_wgc_wgmma_fn(n) + _wgc_wgmma_rs_fn(n) for n in (32, 64, 128, 256)))
    WGC_SRC = '#undef WG_ACUT\n#undef WG_ARR1\n#undef WG_BPRE\n#undef WG_BSPLIT\n#undef WG_BULKA\n#undef WG_BULKST\n#undef WG_CDEC\n#undef WG_CDW\n#undef WG_CMPNODEC\n#undef WG_COOP\n#define WG_COOP 0\n#undef WG_CPA\n#undef WG_CR128\n#undef WG_CR32\n#undef WG_CSB\n#undef WG_CST128\n#undef WG_CST32\n#undef WG_CSTN\n#undef WG_DEC\n#undef WG_DECDW\n#undef WG_DECX\n#undef WG_DR128\n#undef WG_DR32\n#undef WG_DUAL\n#undef WG_DW32\n#undef WG_DW6\n#undef WG_ESCC\n#undef WG_ESCT\n#undef WG_ESCTI\n#undef WG_ESCTQ\n#undef WG_ESCX\n#undef WG_FB\n#undef WG_HOG\n#undef WG_MMAS\n#undef WG_NDEC\n#undef WG_NOB\n#undef WG_NOLOAD\n#undef WG_NOMC\n#undef WG_NOMMA\n#undef WG_NOWAIT\n#undef WG_PF0\n#undef WG_POL\n#undef WG_PROMO\n#undef WG_RARED\n#undef WG_RATM\n#undef WG_RAX\n#undef WG_ROT\n#undef WG_RSNB\n#undef WG_RT2\n#undef WG_RWA\n#undef WG_RWP\n#undef WG_RWPD\n#undef WG_SLOW0\n#undef WG_SMR\n#undef WG_SMRD\n#undef WG_SMRI\n#undef WG_ST1C\n#undef WG_ST6C\n#undef WG_TRACE\n#undef WG_TWHINT\n#undef WG_WARM\n#define WG_BULKA 1\n#define WG_SMR 1\n#define WG_RARED 1\n#define WG_CSTN 6\n#undef WG_C13\n#define WG_C13 2\n#define WG_RSNB 3\n#define WG_DECX 1\n#define C86BN (BN >= 128 || ST != 6)\n' + WGC_SRC


    def _wgc13s_pack(w: torch.Tensor, base: int):
        """13-bit sign-plane variant: [lo 8 KB][4-bit codes 4 KB][sign words 1 KB] per (128-row, 64-k) block."""
        N, K = w.shape
        NT, KT = N // 128, K // 64
        v = w.reshape(N // 16, 2, 8, K // 16, 2, 4, 2).permute(0, 3, 2, 5, 4, 1, 6).reshape(N // 16, K // 16, 256)
        t = v.reshape(NT, 8, KT, 4, 256).permute(0, 2, 1, 3, 4).contiguous()      # [nt][kt][w][kk][lane*8+i]
        b = t.view(torch.int16).int() & 0xFFFF
        sgn, eh = b >> 15, (b >> 8) & 0x7F
        c = eh - base
        escm = (c < 0) | (c > 15)
        cc = c.clamp(0, 15).reshape(NT, KT, 8, 4, 32, 8)
        lo = (b & 0xFF).to(torch.uint8).reshape(NT, KT, 8192)
        nb = (cc[..., :4] | (cc[..., 4:] << 4)).to(torch.uint8).reshape(NT, KT, 4096)
        sg = sgn.reshape(NT, KT, 8, 4, 32, 2, 4).long()                            # [..][kk][lane][h][i]
        kk = torch.arange(4, device=w.device).view(4, 1, 1, 1)
        h = torch.arange(2, device=w.device).view(1, 1, 2, 1)
        i = torch.arange(4, device=w.device).view(1, 1, 1, 4)
        pos = 8 * i + 7 - (2 * kk + h)                                             # [4][1][2][4]
        sw = (sg << pos).sum(dim=(3, 5, 6))                                        # [nt][kt][w][lane]
        sw = torch.where(sw >= 2 ** 31, sw - 2 ** 32, sw).int().contiguous().view(torch.uint8).reshape(NT, KT, 1024)
        blk = torch.cat([lo, nb, sw], dim=2).reshape(-1).contiguous()
        ei = escm.reshape(NT, KT, 8, 4, 256).nonzero()
        grp = ei[:, 0] * 8 + ei[:, 2]
        key = (ei[:, 1] << 10) | (ei[:, 3] << 8) | ((ei[:, 4] // 8) << 3) | (ei[:, 4] % 8)
        val = b[ei[:, 0], ei[:, 1], ei[:, 2], ei[:, 3], ei[:, 4]]
        order = torch.argsort(grp * (1 << 20) + key)
        grp, key, val = grp[order], key[order], val[order]
        gcnt = torch.bincount(grp, minlength=NT * 8)
        assert int(gcnt.max()) <= 64, "too many escapes for one warp"
        gbase = torch.zeros(NT * 8, dtype=torch.int64, device=w.device)
        gbase[1:] = gcnt.cumsum(0)[:-1]
        slot = torch.arange(len(grp), device=w.device) - gbase[grp]
        esc = torch.zeros(NT * 8, 64, 2, dtype=torch.int64, device=w.device)
        esc[..., 0] = 0xFFFFFFFF
        esc[grp, slot, 0] = key.long()
        esc[grp, slot, 1] = val.long()
        esc = torch.where(esc >= 2 ** 31, esc - 2 ** 32, esc).int().reshape(-1, 2).contiguous()
        eoff = torch.zeros(1, dtype=torch.int32, device=w.device)
        return blk, blk, esc, eoff


    def _wgc_corr(w: torch.Tensor, base: int):
        """[NT + 1 offsets][(row, k, delta) per escape] int32, escapes sorted by row; delta = exact - coded (fp32) for
        weights whose exponent is outside the 16-value window of the 13-bit format (decoded clamped to it)."""
        N = w.shape[0]
        b = w.contiguous().view(torch.int16).int() & 0xFFFF
        eh = (b >> 8) & 0x7F
        rows, ks = ((eh < base) | (eh > base + 15)).nonzero(as_tuple=True)
        bb = b[rows, ks]
        coded = (bb & 0x80FF) | (((bb >> 8) & 0x7F).clamp(base, base + 15) << 8)
        tof = lambda q: torch.where(q >= 2 ** 15, q - 2 ** 16, q).to(torch.int16).view(torch.bfloat16).float()
        dl = (tof(bb) - tof(coded)).view(torch.int32)
        cnt = torch.bincount(rows // 128, minlength=N // 128)
        assert len(rows) == 0 or int(cnt.max()) <= 3, "more than 3 escapes in one 128-row tile"
        off = torch.zeros(N // 128 + 1, dtype=torch.int64, device=w.device)
        off[1:] = cnt.cumsum(0)
        lst = torch.stack([rows.int(), ks.int(), dl], 1).reshape(-1)
        return torch.cat([off.int(), lst]).contiguous()


    def _wgc_pack(w: torch.Tensor, base: int):
        """[N, K] bf16 -> per (128-row, 64-k) block: 8 KB low bytes + 4 KB nibbles in wgmma RS fragment order
        [warp][k16][lane][8], plus per-(n tile, warp) escape lists sorted by k tile, with offsets per k tile."""
        N, K = w.shape
        NT, KT = N // 128, K // 64
        v = w.reshape(N // 16, 2, 8, K // 16, 2, 4, 2).permute(0, 3, 2, 5, 4, 1, 6).reshape(N // 16, K // 16, 256)
        t = v.reshape(NT, 8, KT, 4, 256).permute(0, 2, 1, 3, 4).contiguous()      # [nt][kt][w][kk][lane*8+i]
        b = t.view(torch.int16).int() & 0xFFFF
        sgn, eh = b >> 15, (b >> 8) & 0x7F
        idx = eh - base
        escm = (idx < 0) | (idx > 7)
        nib = ((sgn << 3) | idx.clamp(0, 7)).reshape(NT, KT, 8, 4, 32, 8)
        lo = (b & 0xFF).to(torch.uint8).reshape(-1).contiguous()
        nb = (nib[..., :4] | (nib[..., 4:] << 4)).to(torch.uint8).reshape(-1).contiguous()
        ei = escm.reshape(NT, KT, 8, 4, 256).nonzero()                               # [E, 5]: nt, kt, w, kk, e
        grp = ei[:, 0] * 8 + ei[:, 2]
        key = (ei[:, 1] << 10) | (ei[:, 3] << 8) | ((ei[:, 4] // 8) << 3) | (ei[:, 4] % 8)
        val = b[ei[:, 0], ei[:, 1], ei[:, 2], ei[:, 3], ei[:, 4]]
        order = torch.argsort(grp * (1 << 20) + key)
        grp, key, val, ktv = grp[order], key[order], val[order], ei[order, 1]
        cnt = torch.zeros(NT * 8, KT, dtype=torch.int64, device=w.device)
        cnt.index_put_((grp, ktv), torch.ones_like(grp), accumulate=True)
        assert int(cnt.sum(1).max()) <= 64, "too many escapes for one warp"
        gcnt = cnt.sum(1)
        gbase = torch.zeros(NT * 8, dtype=torch.int64, device=w.device)
        gbase[1:] = gcnt.cumsum(0)[:-1]
        slot = torch.arange(len(grp), device=w.device) - gbase[grp]
        esc = torch.zeros(NT * 8, 64, 2, dtype=torch.int64, device=w.device)
        esc[..., 0] = 0xFFFFFFFF
        esc[grp, slot, 0] = key.long()
        esc[grp, slot, 1] = val.long()
        esc = torch.where(esc >= 2 ** 31, esc - 2 ** 32, esc).int().reshape(-1, 2).contiguous()
        eoff = torch.zeros(1, dtype=torch.int32, device=w.device)
        return lo, nb, esc, eoff


    # ---- one extension for all kernels (each source in its own namespace; global forwarders for the bindings) ----
    _DECLS = {
        "fkxs": ("void fk2_xs(torch::Tensor p, torch::Tensor s, torch::Tensor g);", "FKXS_SRC"),
        "bg": (CPP_SRC, "CUDA_SRC"),
        "wgk": (WG_CPP, "WG_SRC"),
        "rgk": ("void rg(torch::Tensor W, torch::Tensor x, torch::Tensor out);", "RG_SRC"),
        "cgk": ("void cg(torch::Tensor lo, torch::Tensor nb, torch::Tensor esc, int64_t B4, torch::Tensor x, torch::Tensor out, int64_t N, int64_t RW, int64_t WKS, double lsc);", "CG_SRC"),
        "fkrk": ("void fkr_run(torch::Tensor loh, torch::Tensor nbh, torch::Tensor lol, torch::Tensor nbl, torch::Tensor esch, torch::Tensor escl, int64_t B4h, int64_t B4l, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, int64_t SK);", "FKR_SRC"),
        "fkk": ("void fk2_run(torch::Tensor lo, torch::Tensor nb, torch::Tensor esc, int64_t B4, torch::Tensor x, torch::Tensor out, int64_t N, int64_t TPC, int64_t NW, int64_t KSP, double lsc);", "FK2_SRC"),
        "wgck": ("void wgc_gemm(torch::Tensor wlo, torch::Tensor wnb, torch::Tensor esc, torch::Tensor eoff, int64_t B4, int64_t KA, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t N, int64_t SK, int64_t BN, int64_t CLa);", "WGC_SRC"),
    }
    # m = 17..32: 12-bit weights on the compressed wg path (BN, SK, CL); CL 33 = reduce-add split-K
    _WGC = {"pooler": (32, 3, 97), "unpooler": (32, 2, 97), "qkv_gate": (32, 7, 97), "o": (32, 2, 33)}
    _WGC128 = {"pooler": (128, 3, 33), "unpooler": (128, 2, 33), "qkv_gate": (128, 7, 33)}
    _all = None


    def _merged_sources():
        incs, bodies, fwds, decls, names = [], [], [], [], []
        for ns, (decl, srcname) in _DECLS.items():
            src = {'CUDA_SRC': CUDA_SRC, 'WG_SRC': WG_SRC, 'RG_SRC': RG_SRC, 'CG_SRC': CG_SRC, 'FKR_SRC': FKR_SRC, 'FK2_SRC': FK2_SRC, 'WGC_SRC': WGC_SRC, 'FKXS_SRC': FKXS_SRC}[srcname]
            keep = []
            for line in src.split("\n"):
                if line.strip().startswith("#include"):
                    if line.strip() not in incs:
                        incs.append(line.strip())
                else:
                    keep.append(line)
            bodies.append("namespace " + ns + " {\n" + "\n".join(keep) + "\n}  // namespace " + ns + "\n")
            sig = decl.strip().rstrip(";")
            fname = sig.split("(")[0].split()[-1]
            args = sig[sig.index("(") + 1:sig.rindex(")")]
            anames = [a.strip().split()[-1] for a in args.split(",")]
            fwds.append(sig + " { " + ns + "::" + fname + "(" + ", ".join(anames) + "); }")
            decls.append(decl)
            names.append(fname)
        cuda = "\n".join(incs) + "\n" + "\n".join(bodies) + "\n" + "\n".join(fwds) + "\n"
        return "\n".join(decls), cuda, names


    def _get_all():
        nonlocal _all
        if _all is None:
            cpp, cuda, names = _merged_sources()
            _all = load_inline(name="muse_bf16_proj_all_d86_" + __import__("hashlib").sha1(cuda.encode()).hexdigest()[:10], cpp_sources=cpp, cuda_sources=cuda, functions=names,
                               extra_cuda_cflags=["-O3", "-gencode", "arch=compute_90a,code=sm_90a", "-std=c++20"],
                               verbose=False)
        return _all


    _get_ext = _get_wg = _get_rg = _get_cg = _get_fk = _get_all

    def _swz_pack(A: torch.Tensor) -> torch.Tensor:
        """[N, K] bf16 -> wg's smem image, lossless reorder: [N/128][K/64][128 rows][8 16-byte chunks], chunk c at c ^ (row & 7)."""
        N, K = A.shape
        v = A.contiguous().view(N // 128, 128, K // 64, 8, 8).permute(0, 2, 1, 3, 4)
        r = torch.arange(128, device=A.device)[:, None]
        c = torch.arange(8, device=A.device)[None, :]
        idx = (c ^ (r & 7))[None, None, :, :, None].expand(N // 128, K // 64, 128, 8, 8)
        return torch.gather(v, 3, idx).contiguous().view(N, K)


    def prepare(weights: Weights):
        _get_ext()
        dev = weights["qkv_gate"].device
        state = {"raw": {}, "packed": {}}
        for name in ("qkv_gate", "o", "pooler", "unpooler"):
            state["raw"][name] = _swz_pack(weights[name])
        r = weights["router"].float()
        hi = r.to(torch.bfloat16)
        lo = (r - hi.float()).to(torch.bfloat16)
        tiles = {name: _tiles(weights[name].contiguous()) for name in ("qkv_gate", "o", "pooler", "unpooler")}
        tiles["router"] = torch.stack([_tiles(hi), _tiles(lo)], 2).reshape(16, 512, 512)
        bases = {name: [_window_base(weights[name])] for name in ("qkv_gate", "o", "pooler", "unpooler")}
        bases["router"] = [_window_base(hi), _window_base(lo)]
        for (name, n, mc), cfg in _CFG.items():
            stream, counts = _pack(tiles[name][: n // 16], *cfg)
            tpu = 2 if name == "router" else 1
            wl, wn_, eoff, ent = _compress(stream, bases[name], counts, tpu)
            b4 = [bb * 0x01010101 for bb in bases[name]] + [0]
            state["packed"][(name, n, mc)] = (wl, wn_, b4[0], b4[1], eoff, ent,
                                              torch.zeros(256, dtype=torch.int32, device=dev))
            del stream
        state["ws"] = torch.zeros(4 * 1024 * 1024, dtype=torch.float32, device=dev)
        _get_wg()
        state["router_cat"] = _swz_pack(torch.cat([hi, lo], 1))
        state["router_f32"] = weights["router"].float().contiguous()
        _get_rg()
        _get_cg()
        state["cg"] = {}
        _get_fk()
        state["fk"] = {}
        for (name, mc), (tpc, nw, ksp) in _FKCFG.items():
            nf = 1024 if (name == "unpooler" and mc == 8) else weights[name].shape[0]
            bse = bases[name][0]
            try:
                state["fk"][(name, mc)] = tuple(fk2c_pack(weights[name], nf, tpc, nw, bse, ksp)) + (bse * 0x01010101, (tpc, nw, ksp))
            except AssertionError:   # escape list overflow: keep the other paths
                pass
        try:
            ph = fk2_pack(hi, 256, 1, 16 * _FKR_SK, bases["router"][0], True)
            pl = fk2_pack(lo, 256, 1, 16 * _FKR_SK, bases["router"][1], True)
            state["fkr"] = (ph[0], ph[1], pl[0], pl[1], ph[2], pl[2], bases["router"][0] * 0x01010101, bases["router"][1] * 0x01010101)
        except AssertionError:   # escape list overflow: keep bgemv
            state["fkr"] = None
        for name, (rw, wks) in _CGCFG.items():
            n1 = 1024 if name == "unpooler" else weights[name].shape[0]
            bse = bases[name][0]
            try:
                state["cg"][name] = cg_pack(weights[name], n1, rw, wks, bse) + (bse * 0x01010101,)
            except AssertionError:   # escape list overflow (not seen with this weight distribution): use bgemv
                pass
        # router m = 1: [hi | lo * 2^S] as one 12-bit matrix (S aligns lo's exponent window with hi's; exact power-of-two scale)
        bh, bl_ = bases["router"]
        S = 2 * (bh - bl_)
        try:
            assert 0 <= S <= 40
            wcat = torch.cat([hi, (lo.float() * 2.0 ** S).to(torch.bfloat16)], 1)
            assert torch.equal(wcat[:, 8192:].float() * 2.0 ** -S, lo.float())
            state["cgr"] = cg_pack(wcat, 256, _CGR[0], _CGR[1], bh) + (bh * 0x01010101, 2.0 ** -S)
        except AssertionError:
            state["cgr"] = None
        # router 2 <= m <= 16: fk2 on the same [hi | lo * 2^S] matrix, cluster of _FKX_KSP CTAs over K, DSMEM reduce
        try:
            assert 0 <= S <= 40
            wvi = _rt_interleave(wcat)
            state["fkx"] = _rt_fix(fk2c_pack(wvi, 256, 1, 16, bh, _FKX_KSP), S) + (bh * 0x01010101, 2.0 ** -S)
            state["fkxr"] = {c: _rt_fix(fk2c_pack(wvi, 256, 1, c[0], bh, c[1]), S) + (bh * 0x01010101, 2.0 ** -S)
                             for c in set(_FKXR.values())}
        except (AssertionError, NameError):
            state["fkx"] = None
        state["plain"] = {name: weights[name].contiguous() for name in _CUBLAS}
        state["wgc"] = {}
        for name in _WGC:
            try:
                eh_ = ((weights[name].contiguous().view(torch.int16).int() >> 8) & 0x7F).flatten()
                h_ = torch.bincount(eh_, minlength=128).cpu()
                b16 = max(range(1, 113), key=lambda s_: int(h_[s_:s_ + 16].sum()))
                # decode13s ORs the base into the 4-bit code: base must be a multiple of 16 covering the same weights
                assert int(h_[48:64].sum()) >= int(h_[b16:b16 + 16].sum()) - 16, "window 48..63 loses coverage"
                b16 = 48
                pk_ = _wgc13s_pack(weights[name], b16)
                state["wgc"][name] = (pk_[0], pk_[1], pk_[2], _wgc_corr(weights[name], b16), b16 * 0x01010101)
            except AssertionError:   # escape list overflow: keep the bf16 path
                pass
        state["wgc_cnt"] = {name: torch.zeros(1024, dtype=torch.int32, device=dev) for name in _WGC}
        state["wgc_cnt128"] = {name: torch.zeros(1024, dtype=torch.int32, device=dev) for name in _WGC128}
        state["wg_ws"] = torch.zeros(5 * 1024 * 1024, dtype=torch.float32, device=dev)
        state["wg_cnt"] = {}
        for (name, mc) in _WGCFG:
            n = 256 if name == "router" else weights[name].shape[0]
            state["wg_cnt"][_wg_cfg(name, n, mc, (16384 if name == "router" else weights[name].shape[1]))] = \
                torch.zeros(1024, dtype=torch.int32, device=dev)
        state["cnt"] = torch.zeros(1024, dtype=torch.int32, device=dev)
        state["fkr_cnt"] = torch.zeros(64, dtype=torch.int32, device=dev)
        torch.cuda.synchronize()
        return state


    _WGC_LO = 8
    _WGC_L8 = ()
    _WGC_L16 = ("qkv_gate",)


    def _wgc_small(layer, m, state):
        # m <= 16 on the 13-bit compressed wgmma kernel (BN 32 token tile): above _WGC_LO for all compressed layers,
        # 5..8 only for the listed ones (unpooler at m <= 8 is the 1024-row slice: keep fk2)
        if layer not in state["wgc"]:
            return False
        return (_WGC_LO < m <= 16 and layer in _WGC_L16) or (4 < m <= 8 and layer in _WGC_L8)


    def kernel_fn(data: Inputs, state) -> torch.Tensor:
        x = data["x"]
        cfg = data["config"]
        layer, n, m, K = cfg["layer"], cfg["n"], x.shape[0], x.shape[1]
        if m == 1 and layer in state["cg"]:
            lo, nb, esc, b4 = state["cg"][layer]
            rw, wks = _CGCFG[layer]
            out = torch.empty((1, n), dtype=torch.bfloat16, device=x.device)
            _get_cg().cg(lo, nb, esc, b4, x.contiguous(), out, n, rw, wks, 0.0)
            return out
        if 2 <= m <= 16 and (layer, _mclass(m)) in state["fk"] and not _wgc_small(layer, m, state):
            lo, nb, esc, b4, (tpc, nw, ksp) = state["fk"][(layer, _mclass(m))]
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            _get_fk().fk2_run(lo, nb, esc, b4, x.contiguous(), out, n, tpc, nw, ksp, 0.0)
            return out
        if layer == "router" and 8 < m <= 32 and (m <= 16 or m > 24) and _mclass(m) in _FKXR and state.get("fkxr"):
            nw_, ksp_ = _FKXR[_mclass(m)]
            lo, nb, esc, b4, lsc = state["fkxr"][(nw_, ksp_)]
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            _get_fk().fk2_run(lo, nb, esc, b4, x.contiguous(), out, n, 1, nw_, ksp_, lsc)
            return out
        if layer == "router" and 2 <= m <= 8 and state["fkx"] is not None:
            lo, nb, esc, b4, lsc = state["fkx"]
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            _get_fk().fk2_run(lo, nb, esc, b4, x.contiguous(), out, n, 1, 16, _FKX_KSP, lsc)
            return out
        if layer == "router" and 2 <= m <= 16 and state["fkr"] is not None:
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            _get_all().fkr_run(*state["fkr"][:6], state["fkr"][6], state["fkr"][7], x.contiguous(), out, state["fkr_cnt"], _FKR_SK)
            return out
        if layer == "router" and m == 1 and state["cgr"] is not None:
            lo, nb, esc, b4, lsc = state["cgr"]
            rw, wks = _CGR
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            _get_cg().cg(lo, nb, esc, b4, x.contiguous(), out, n, rw, wks, lsc)
            return out
        if layer == "router" and m == 1:
            out = torch.empty((m, n), dtype=torch.float32, device=x.device)
            _get_rg().rg(state["router_f32"], x.contiguous(), out)
            return out
        if layer in state["plain"] and _bclass(m) in _CUBLAS[layer]:
            # shapes where cuBLAS's tiling beats ours: use it (same library call the baseline makes)
            return torch.matmul(x, state["plain"][layer][:n].T)
        if (16 < m <= 32 or _wgc_small(layer, m, state)) and layer in state["wgc"]:
            lo, nb, esc, eoff, b4 = state["wgc"][layer]
            BN, SK, CL = _WGC[layer]
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            _get_all().wgc_gemm(lo, nb, esc, eoff, b4, K, x.contiguous(), out, state["wg_ws"], state["wgc_cnt"][layer], n, SK, BN, CL)
            return out
        if 96 < m <= 128 and layer in _WGC128 and layer in state["wgc"]:
            lo, nb, esc, eoff, b4 = state["wgc"][layer]
            BN, SK, CL = _WGC128[layer]
            out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
            _get_all().wgc_gemm(lo, nb, esc, eoff, b4, K, x.contiguous(), out, state["wg_ws"], state["wgc_cnt128"][layer], n, SK, BN, CL)
            return out
        if m <= 32 and ((layer, _mclass(m)) not in _WGCFG or (layer == "o" and m < 4)):
            key = (layer, n, _mclass(m))
            NTC, SK, WN, WK = _CFG[key]
            out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
            wl, wnb, b4a, b4b, eoff, ent, cnt = state["packed"][key]
            _get_ext().bgemv(wl, wnb, b4a, b4b, eoff, ent, x.contiguous(), out, state["ws"], cnt, n, K, NTC, SK, WN, WK,
                             2 if layer == "router" else 1)
            return out
        A = state["router_cat"] if layer == "router" else state["raw"][layer]
        BN, SK, CL = _wg_cfg(layer, n, m, A.shape[1])
        key = (BN, SK, CL)
        cnt = state["wg_cnt"].get(key)
        if cnt is None:
            cnt = state["wg_cnt"][key] = torch.zeros(1024, dtype=torch.int32, device=x.device)
        # CL >= 32: split-K partials are bulk-added into the output, zeroed in-kernel
        out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
        _get_wg().wg_gemm(A, x.contiguous(), out, state["wg_ws"], cnt, n, SK, BN, CL)
        return out

    return dict(locals())
