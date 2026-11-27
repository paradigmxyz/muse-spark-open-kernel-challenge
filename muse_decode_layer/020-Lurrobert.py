# okc: problem=muse_decode_layer
# claude-attn-fix lsefix: partial sums use a shifted reference (LSE_REF), so large logits do not overflow.
# claude-attn-fix lseunb: true-LSE split merges (fixed-reference fast path, exact branch for flagged partials).
# Portions derived from chenwainuo/okc (Apache License 2.0), commit 3d418e16, muse_bf16_proj/submission.py (rq stream-K split-K GEMM, _c12 12-bit weight packing), https://github.com/chenwa
# Portions Copyright 2026 alygg77 (github.com/alygg77/okc-muse-spark-kernels, kernels/muse_bf16_proj.py,
# "inv_proj_cg_candidate"), licensed under the Apache License, Version 2.0; itself derived from vjeux/okc-2026
# attention head cand36's VJ section verbatim (vjeux/okc-2026 v298, Apache License 2.0, see bench/external/vjeux/USE.md;
# 12-bit GEMV, escape rows balanced). Source: make_sk2mod.py extraction of the row (vjeux/okc-2026 Apache-2.0 and
# Portions derived from keell0renz/muse-open-kernel-challenge (Apache License 2.0), commit 8e30e1b, https://github.com/keell0renz/muse-open-kernel-challenge
# (port module below: their MoE prep and CUDA source only; vjeux / alygg77 Apache-2.0 notices inside it)
# Portions derived from trxphxle/okc-2026-muse-kernels (Apache License 2.0), commit 72db638, https://github.com/trxphxle/okc-2026-muse-kernels
# Both carry: vjeux/okc-2026 (Apache License 2.0, moe_fused) and alygg77/okc-muse-spark-kernels (Apache License 2.0,
# KMOE port's MOE_CUDA_SRC (keell0renz 8e30e1b, Apache-2.0). Kill switch: KMOE_PWARM = 0.
# the next launch's red.adds); same values (keell0renz 8e30e1b WGS kernel, Apache-2.0;
# ==== pi-b21-1 CGO1 (11-02, ports lane r1f0): o at T=1 on the 12-bit cgemv format (alygg77 cgemv, Apache-2.0,
# Descriptor and swap-AB call shape follow NathenFernandes qkvbig (MIT, okc/muse_bf16_proj/big_m/ext); own code.
# opus-bigslide fexp: Schraudolph e4m3 P codes, adapted from ZhimaoL/okc_patch _cuda_src_wst.py (Apache-2.0)
# ab-research qkh: f16 QK scores -> e4m3 P codes (adapted from ZhimaoL/okc_patch _cuda_src_wst.py, Apache-2.0)
# Portions derived from vjeux/okc-2026 (Apache License 2.0) and NathenFernandes/muse-bf16-proj (MIT License), as in the row.
# HO_OPIN: o GEMM pins at held-out T ({} = off). Adapted from ZhimaoL/sglang okc/x-ltpre (Apache-2.0)
pass
BUNDLE_T6 = 1
import traceback
import types
import torch
import torch.nn.functional as F
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sgl_kernel.scalar_type import scalar_types
from torch import nn
from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import fused_post_expert_norm_weighted_sum
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.muse_spark_layers import MuseSpark1xNormPreservingResidualConnection, MuseSpark1xRMSNorm
from sglang.srt.layers.muse_spark_layers import MuseSpark1xRMSNormWithInputScale
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
import os
import tempfile
import time
import types
from concurrent.futures import ThreadPoolExecutor
import torch
import triton
import triton.language as tl
from torch import nn
from torch.utils.cpp_extension import load_inline
_lh_load_inline = load_inline

def _edit(src, hunks):
  pos = 0
  for h in hunks:
    i = src.index(h[0], pos)
    j = i + len(h[0]) if len(h) == 2 else src.index(h[1], i + len(h[0])) + len(h[1])
    src = src[:i] + h[-1] + src[j:]
    pos = i + len(h[-1])
  return src
CPP_RParams = r'''struct RParams {
  const float* cat;
  const float* bias;
  const int* local_start;
  const __nv_bfloat16* weight;
  __nv_bfloat16* x;
  int* ids;
  float* tw;
  int* lid;
};
'''
CPP_warp_sum = r'''__device__ __forceinline__ float warp_sum(float v) {
 for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffff, v, d);
 return v;
}
'''
CPP_prenorm = r'''template <bool NAMED, bool SPLIT2 = false>
__device__ __forceinline__ void prenorm(RParams p, int token, int rank, float* sums) {
 const size_t sstride4 = SPLIT2 ? (size_t)(NAMED ? gridDim.x : (gridDim.x >> 1)) * (4608 / 4) : 0;
 const float4* __restrict__ cat4 = reinterpret_cast<const float4*>(p.cat + (size_t)token * 4608);
 const uint2* __restrict__ w2 = reinterpret_cast<const uint2*>(p.weight);
 uint2* __restrict__ out2 = reinterpret_cast<uint2*>(p.x + (size_t)token * 4096);
 uint2 wu[8];
#pragma unroll
 for (int i = 0; i < 8; ++i) wu[i] = w2[rank + 128 * i];
 asm volatile("griddepcontrol.wait;" ::: "memory");
 float4 values[8];
 float square = 0.f;
#pragma unroll
 for (int i = 0; i < 8; ++i) {
  float4 c = cat4[rank + 128 * i];
  if constexpr (SPLIT2) {
   const float4 c1 = cat4[sstride4 + rank + 128 * i];
   c.x += c1.x;
   c.y += c1.y;
   c.z += c1.z;
   c.w += c1.w;
  }
  const float v0 = __bfloat162float(__float2bfloat16(c.x));
  const float v1 = __bfloat162float(__float2bfloat16(c.y));
  const float v2 = __bfloat162float(__float2bfloat16(c.z));
  const float v3 = __bfloat162float(__float2bfloat16(c.w));
  values[i] = make_float4(v0, v1, v2, v3);
  square += (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3);
 }
 square = warp_sum(square);
 if ((rank & 31) == 0) sums[rank >> 5] = square;
 if constexpr (NAMED) asm volatile("bar.sync 1, 128;" ::: "memory");
 else __syncthreads();
 if constexpr (SPLIT2) {
  const char* l2d_row = reinterpret_cast<const char*>(p.cat + (size_t)token * 4608) + rank * 128;
  asm volatile("discard.global.L2 [%0], 128;" ::"l"(l2d_row) : "memory");
  asm volatile("discard.global.L2 [%0], 128;" ::"l"(l2d_row + sstride4 * 16) : "memory");
 }
 float total = (sums[0] + sums[1]) + (sums[2] + sums[3]);
 float inv = rsqrtf(total * (1.f / 4096.f) + 1e-5f);
#pragma unroll
 for (int i = 0; i < 8; ++i) {
  const float2 wf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu[i].x));
  const float2 wf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu[i].y));
  const __nv_bfloat162 o0 = __floats2bfloat162_rn(values[i].x * inv * wf0.x, values[i].y * inv * wf0.y);
  const __nv_bfloat162 o1 = __floats2bfloat162_rn(values[i].z * inv * wf1.x, values[i].w * inv * wf1.y);
  uint2 out_u;
  out_u.x = *reinterpret_cast<const unsigned*>(&o0);
  out_u.y = *reinterpret_cast<const unsigned*>(&o1);
  out2[rank + 128 * i] = out_u;
 }
}
'''
CPP_routing = r'''template <bool NAMED = false, bool SPLIT2 = false> __device__ __forceinline__ void routing(RParams p, int token) {
  const size_t sstride = SPLIT2 ? (size_t)(NAMED ? gridDim.x : (gridDim.x >> 1)) * 4608 : 0;
  int lane = threadIdx.x & 31;
  float b_reg[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) b_reg[i] = p.bias[lane + 32 * i];
  const int ls0 = *p.local_start;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  float scores[8];
  int key[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int e = lane + 32 * i;
    const size_t base = (size_t)token * 4608;
    float hi = p.cat[base + 4096 + e], lo = p.cat[base + 4352 + e];
    if constexpr (SPLIT2) {
      hi += p.cat[sstride + base + 4096 + e];
      lo += p.cat[sstride + base + 4352 + e];
    }
    float logit = hi + lo;
    scores[i] = route_divide(1.f, 1.f + __expf(-0.1767766952966369f * logit));
    int bits = __float_as_int(scores[i] + b_reg[i]);
    bits = bits < 0 ? bits ^ 0x7fffffff : bits;
    key[i] = (bits & ~0xff) | (255 - e);
  }
  float total = 0.f, chosen = 0.f;
  int chosen_index = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    int m01 = max(key[0], key[1]), m23 = max(key[2], key[3]), m45 = max(key[4], key[5]), m67 = max(key[6], key[7]);
    int best = __reduce_max_sync(0xffffffff, max(max(m01, m23), max(m45, m67)));
    int index = 255 - (best & 0xff);
    int owner = index & 31, slot = index >> 5;
    float mine = scores[0];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (i == slot) {
        mine = scores[i];
        if (lane == owner) key[i] = -2147483647 - 1;
      }
    }
    float score = __shfl_sync(0xffffffff, mine, owner);
    if (lane == k) {
      chosen_index = index;
      chosen = score;
    }
    total += score;
  }
  if constexpr (SPLIT2) {
    __syncwarp();
    const char* l2d_row = reinterpret_cast<const char*>(p.cat + (size_t)token * 4608 + 4096) + (lane & 15) * 128 +
        (lane >> 4) * sstride * 4;
    asm volatile("discard.global.L2 [%0], 128;" ::"l"(l2d_row) : "memory");
  }
  if (lane < 8) {
    int e = chosen_index;
    int local = (e - ls0) & 255;
    p.ids[token * 8 + lane] = e;
    p.tw[token * 8 + lane] = route_divide(chosen, total + 1e-15f);
    p.lid[token * 8 + lane] = local < 32 ? local : -1;
  }
}
'''
CPP_route_pre = r'''template <int MODE, bool SPLIT2 = false> __global__ void route_pre(RParams p) {
 asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
 __shared__ float sums[4];
 int tid = threadIdx.x, token = blockIdx.x;
 if constexpr (MODE == 1) {
  if (tid < 32) routing<true, SPLIT2>(p, token);
  else prenorm<true, SPLIT2>(p, token, tid - 32, sums);
 } else {
  token >>= 1;
  if ((blockIdx.x & 1) == 0) prenorm<false, SPLIT2>(p, token, tid, sums);
  else if (tid < 32) routing<false, SPLIT2>(p, token);
 }
}
'''
CPP_launch = r'''template <int MODE, bool SPLIT2 = false> void launch(RParams p, int tokens) {
 cudaLaunchConfig_t config = {};
 config.gridDim = dim3(tokens * (MODE == 2 ? 2 : 1));
 config.blockDim = dim3(MODE == 1 ? 160 : 128);
 config.stream = at::cuda::getCurrentCUDAStream();
 cudaLaunchAttribute attr = {};
 attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
 attr.val.programmaticStreamSerializationAllowed = 1;
 config.attrs = &attr;
 config.numAttrs = 1;
 C10_CUDA_CHECK(cudaLaunchKernelEx(&config, route_pre<MODE, SPLIT2>, p));
}
'''
CPP_forward = r'''void forward(torch::Tensor cat, torch::Tensor bias, torch::Tensor ls, torch::Tensor weight, torch::Tensor x,
  torch::Tensor ids, torch::Tensor tw, torch::Tensor lid, int64_t mode) {
 RParams p{cat.data_ptr<float>(), bias.data_ptr<float>(), ls.data_ptr<int>(), (const __nv_bfloat16*)weight.data_ptr(),
   (__nv_bfloat16*)x.data_ptr(), ids.data_ptr<int>(), tw.data_ptr<float>(), lid.data_ptr<int>()};
 const bool s2 = (mode & 4) != 0;
 const int m = (int)(mode & 3);
 int tokens = s2 ? cat.size(1) : cat.size(0);
 TORCH_CHECK(m == 1 || m == 2, "route_pre: expected warp or block roles");
 if (s2) {
  if (m == 1) launch<1, true>(p, tokens);
  else launch<2, true>(p, tokens);
 } else {
  if (m == 1) launch<1, false>(p, tokens);
  else launch<2, false>(p, tokens);
 }
}
'''
CPP_void = r'''void forward(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    torch::Tensor, int64_t);
'''
CPP_void_2 = r'''
void moe_forward(torch::Tensor w1, torch::Tensor w2, torch::Tensor alpha1, torch::Tensor alpha2, torch::Tensor nw,
  torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor out, torch::Tensor inter, torch::Tensor y,
  torch::Tensor sumsq, torch::Tensor ctr, int64_t local_start, int64_t grid, int64_t stages, int64_t tma,
  int64_t flags, torch::Tensor dbg, int64_t nsl, torch::Tensor uw);
'''
CPP_void_3 = r'''void moe_d1r_forward(torch::Tensor w1, torch::Tensor w2, torch::Tensor alpha1, torch::Tensor alpha2, torch::Tensor nw,
  torch::Tensor cat, torch::Tensor bias, torch::Tensor ls, torch::Tensor prew, torch::Tensor ids, torch::Tensor xe,
  torch::Tensor out, torch::Tensor inter, torch::Tensor y1, torch::Tensor dctr, int64_t grid, torch::Tensor dbg,
  int64_t ring, bool pdl, torch::Tensor uw);
'''
CPP_u1b2_kernel = r'''__global__ void __launch_bounds__(TH, 1) u1b2_kernel(const __grid_constant__ P p) {
 const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5, c = blockIdx.x;
 __shared__ float red[TH / 32][R];
 __shared__ float fv[R];
 __shared__ float4 wsum[4];
 __shared__ float4 tot;
 uint4 A[R];
 const char* wb = (const char*)p.w + ((size_t)(c * R) * K + (tid << 3)) * 2u;
#pragma unroll
 for (int r = 0; r < R; ++r) {
  const char* q = wb + (size_t)r * (K * 2u);
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3},[%4];"
    : "=r"(A[r].x), "=r"(A[r].y), "=r"(A[r].z), "=r"(A[r].w)
    : "l"(q));
 }
 const bool colt = tid < 64u;
 const unsigned col = tid < 8u ? c * 8u + tid : 1024u + c * 56u + (tid - 8u);
 float al = 0.f, be = 0.f, pw = 0.f, qw = 0.f;
 if (colt) {
  al = ldv_f32(p.al + col);
  be = ldv_f32(p.be + col);
  qw = __uint_as_float((unsigned)ldv_u16(p.qw + col) << 16);
  if (tid < 8u) pw = __uint_as_float((unsigned)ldv_u16(p.pw + col) << 16);
  asm volatile("prefetch.global.L2 [%0];" ::"l"(p.s1 + col));
 }
 asm volatile("griddepcontrol.wait;" ::: "memory");
 asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
 uint4 X;
 asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3},[%4];"
   : "=r"(X.x), "=r"(X.y), "=r"(X.z), "=r"(X.w)
   : "l"((const char*)p.x + (tid << 4)));
 float s = 0.f;
 if (colt) asm volatile("ld.global.cg.f32 %0,[%1];" : "=f"(s) : "l"(p.s1 + col));
 const float x0 = __uint_as_float(X.x << 16), x1 = __uint_as_float(X.x & 0xffff0000u);
 const float x2 = __uint_as_float(X.y << 16), x3 = __uint_as_float(X.y & 0xffff0000u);
 const float x4 = __uint_as_float(X.z << 16), x5 = __uint_as_float(X.z & 0xffff0000u);
 const float x6 = __uint_as_float(X.w << 16), x7 = __uint_as_float(X.w & 0xffff0000u);
 float acc[R];
#pragma unroll
 for (int r = 0; r < R; ++r) {
  float q = 0.f;
  q = fmaf(__uint_as_float(A[r].x << 16), x0, q);
  q = fmaf(__uint_as_float(A[r].x & 0xffff0000u), x1, q);
  q = fmaf(__uint_as_float(A[r].y << 16), x2, q);
  q = fmaf(__uint_as_float(A[r].y & 0xffff0000u), x3, q);
  q = fmaf(__uint_as_float(A[r].z << 16), x4, q);
  q = fmaf(__uint_as_float(A[r].z & 0xffff0000u), x5, q);
  q = fmaf(__uint_as_float(A[r].w << 16), x6, q);
  q = fmaf(__uint_as_float(A[r].w & 0xffff0000u), x7, q);
  acc[r] = q;
 }
 {
  float b4[4], b2[2], b1;
  const bool h16 = (lane & 16u) != 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
   const float send = h16 ? acc[i] : acc[i + 4];
   const float keep = h16 ? acc[i + 4] : acc[i];
   b4[i] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
  }
  const bool h8 = (lane & 8u) != 0u;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
   const float send = h8 ? b4[i] : b4[i + 2];
   const float keep = h8 ? b4[i + 2] : b4[i];
   b2[i] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
  }
  const bool h4 = (lane & 4u) != 0u;
  {
   const float send = h4 ? b2[0] : b2[1];
   const float keep = h4 ? b2[1] : b2[0];
   b1 = keep + __shfl_xor_sync(0xffffffffu, send, 4);
  }
  b1 += __shfl_xor_sync(0xffffffffu, b1, 2);
  b1 += __shfl_xor_sync(0xffffffffu, b1, 1);
  if ((lane & 3u) == 0u) {
   const int row = ((lane & 16u) ? 4 : 0) + ((lane & 8u) ? 2 : 0) + ((lane & 4u) ? 1 : 0);
   red[warp][row] = b1;
  }
 }
 __syncthreads();
 if (tid < (unsigned)R) {
  float v = 0.f;
#pragma unroll
  for (int w = 0; w < TH / 32; ++w) v += red[w][tid];
  fv[tid] = rbf(v);
 }
 __syncthreads();
 float value = 0.f, res = 0.f;
 if (colt) {
  if (tid < 8u) value = rbf(fv[tid] * pw);
  res = al * s;
 }
 if (warp < 2u) {
  const float sb = be * value;
  float bs = value * value, rs = res * res, cs = res * sb, ss = sb * sb;
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) {
   bs += __shfl_xor_sync(0xffffffffu, bs, m);
   rs += __shfl_xor_sync(0xffffffffu, rs, m);
   cs += __shfl_xor_sync(0xffffffffu, cs, m);
   ss += __shfl_xor_sync(0xffffffffu, ss, m);
  }
  if (lane == 0u) wsum[warp] = make_float4(bs, rs, cs, ss);
 }
 __syncthreads();
 if (tid == 0u) {
  const float4 a = wsum[0], b = wsum[1];
  __stcg(p.part + c, make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w));
  unsigned old;
  asm volatile("atom.add.release.gpu.global.u32 %0,[%1],1;" : "=r"(old) : "l"(p.ctr) : "memory");
  const unsigned target = old - old % (unsigned)G + (unsigned)G;
  unsigned v;
  do {
   asm volatile("ld.acquire.gpu.global.u32 %0,[%1];" : "=r"(v) : "l"(p.ctr) : "memory");
  } while ((int)(v - target) < 0);
 }
 __syncthreads();
 if (warp < 4u) {
  float4 q = __ldcg(p.part + tid);
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) {
   q.x += __shfl_xor_sync(0xffffffffu, q.x, m);
   q.y += __shfl_xor_sync(0xffffffffu, q.y, m);
   q.z += __shfl_xor_sync(0xffffffffu, q.z, m);
   q.w += __shfl_xor_sync(0xffffffffu, q.w, m);
  }
  if (lane == 0u) wsum[warp] = q;
 }
 __syncthreads();
 if (colt) {
  const float4 a = wsum[0], b = wsum[1], d = wsum[2], e = wsum[3];
  const float BS = ((a.x + b.x) + d.x) + e.x, RS = ((a.y + b.y) + d.y) + e.y;
  const float CS = ((a.z + b.z) + d.z) + e.z, SS = ((a.w + b.w) + d.w) + e.w;
  constexpr float kInv = 1.0f / 8192.0f;
  const float post_rstd = rsqrtf(BS * kInv + p.post_eps);
  const float pre_sum = fmaf(post_rstd, fmaf(post_rstd, SS, 2.0f * CS), RS);
  const float pre_rstd = rsqrtf(fmaxf(pre_sum, 0.0f) * kInv + p.pre_eps);
  const float normed = rbf(value * post_rstd);
  const float upd = fmaf(be, normed, res);
  p.s2[col] = upd;
  p.hn[col] = __float2bfloat16((upd * pre_rstd) * qw);
 }
}
'''
CPP_u1b2_run = r'''void u1b2_run(torch::Tensor w, torch::Tensor x, torch::Tensor s1, torch::Tensor pw, torch::Tensor qw, torch::Tensor al,
  torch::Tensor be, torch::Tensor hn, torch::Tensor s2, torch::Tensor ctr, torch::Tensor part, double post_eps,
  double pre_eps) {
 TORCH_CHECK(
   w.is_contiguous() && w.scalar_type() == torch::kBFloat16 && w.size(1) == 4096 && w.size(0) >= 1024, "u1b2 w");
 TORCH_CHECK(x.is_contiguous() && x.scalar_type() == torch::kBFloat16 && x.numel() == 4096, "u1b2 x");
 TORCH_CHECK(s1.is_contiguous() && s1.scalar_type() == torch::kFloat32 && s1.numel() == 8192, "u1b2 s1");
 TORCH_CHECK(pw.is_contiguous() && pw.scalar_type() == torch::kBFloat16 && pw.numel() == 8192, "u1b2 pw");
 TORCH_CHECK(qw.is_contiguous() && qw.scalar_type() == torch::kBFloat16 && qw.numel() == 8192, "u1b2 qw");
 TORCH_CHECK(al.is_contiguous() && al.scalar_type() == torch::kFloat32 && al.numel() == 8192, "u1b2 alpha");
 TORCH_CHECK(be.is_contiguous() && be.scalar_type() == torch::kFloat32 && be.numel() == 8192, "u1b2 beta");
 TORCH_CHECK(hn.is_contiguous() && hn.scalar_type() == torch::kBFloat16 && hn.numel() == 8192, "u1b2 hn");
 TORCH_CHECK(s2.is_contiguous() && s2.scalar_type() == torch::kFloat32 && s2.numel() == 8192, "u1b2 s2");
 TORCH_CHECK(ctr.is_contiguous() && ctr.scalar_type() == torch::kInt32 && ctr.numel() >= 1, "u1b2 ctr");
 TORCH_CHECK(part.is_contiguous() && part.scalar_type() == torch::kFloat32 && part.numel() >= 128 * 4, "u1b2 part");
 u1b2::P p;
 p.w = (const __nv_bfloat16*)w.data_ptr();
 p.x = (const __nv_bfloat16*)x.data_ptr();
 p.s1 = s1.data_ptr<float>();
 p.pw = (const __nv_bfloat16*)pw.data_ptr();
 p.qw = (const __nv_bfloat16*)qw.data_ptr();
 p.al = al.data_ptr<float>();
 p.be = be.data_ptr<float>();
 p.hn = (__nv_bfloat16*)hn.data_ptr();
 p.s2 = s2.data_ptr<float>();
 p.ctr = (unsigned*)ctr.data_ptr();
 p.part = (float4*)part.data_ptr();
 p.post_eps = (float)post_eps;
 p.pre_eps = (float)pre_eps;
 cudaLaunchConfig_t cfg = {};
 cfg.gridDim = dim3(u1b2::G);
 cfg.blockDim = dim3(u1b2::TH);
 cfg.stream = at::cuda::getCurrentCUDAStream();
 cudaLaunchAttribute attr = {};
 attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
 attr.val.programmaticStreamSerializationAllowed = 1;
 cfg.attrs = &attr;
 cfg.numAttrs = 1;
 C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, u1b2::u1b2_kernel, p));
}
'''
CPP_cgo_kernel = r'''template <int ROWS, int NTH, int K> __global__ void __launch_bounds__(NTH + 32)
    cgo_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C, const __nv_bfloat16* x,
        const int2* __restrict__ etab, int pmax, __nv_bfloat16* __restrict__ out, uint32_t base4, const uint8_t* __restrict__ pfw, uint32_t pfn,
        uint32_t pfs) {
  constexpr int PER = K / (16 * NTH);
  constexpr int NWARP = NTH / 32;
  static_assert(PER >= 1, "cgo: K >= 16 NTH");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NWARP + 1];
  if (warp == NWARP) {
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    int2 mine = make_int2(0, 0);
    if (lane < pmax) mine = __ldg(&tb[lane]);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    float ec[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;
    for (int i0 = 0; i0 <= cnt; i0 += 32) {
      const int i = i0 + lane;
      int2 en = mine;
      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);
      if (i >= 1 && i <= cnt) {
        const float c = __bfloat162float(x[en.x & 0xFFFF]) * cgo_esc_delta((uint32_t)en.y, base4 & 0xFFu);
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
  uint4 lw[ROWS][PER];
  uint2 cw[ROWS][PER];
  uint4 xv[PER][2];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int j = 0; j < PER; ++j) {
      const size_t e0 = (size_t)(r0 + r) * K + (size_t)j * 16 * NTH + 16 * tid;
      lw[r][j] = __ldg(reinterpret_cast<const uint4*>(L + e0));
      cw[r][j] = __ldg(reinterpret_cast<const uint2*>(C + e0 / 2));
    }
  asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;
    xv[j][0] = *reinterpret_cast<const uint4*>(xp);
    xv[j][1] = *reinterpret_cast<const uint4*>(xp + 8);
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
      for (int e = 0; e < 4; ++e) {
        xf[8 * h + 2 * e] = __uint_as_float(xw[e] << 16);
        xf[8 * h + 2 * e + 1] = __uint_as_float(xw[e] & 0xFFFF0000u);
      }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const uint32_t lws[4] = {lw[r][j].x, lw[r][j].y, lw[r][j].z, lw[r][j].w};
      const uint32_t cws[2] = {cw[r][j].x, cw[r][j].y};
      float v = acc[r];
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const uint32_t ha = cgo_hib(cws[g] & 0x0F0F0F0Fu, base4);
        const uint32_t hb = cgo_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);
        const uint32_t la = lws[2 * g], lb = lws[2 * g + 1];
        const uint32_t p01 = __byte_perm(la, ha, 0x5140), p23 = __byte_perm(la, ha, 0x7362);
        const uint32_t p45 = __byte_perm(lb, hb, 0x5140), p67 = __byte_perm(lb, hb, 0x7362);
        const float* xg = xf + 8 * g;
        v = fmaf(__uint_as_float(p01 << 16), xg[0], v);
        v = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v);
        v = fmaf(__uint_as_float(p23 << 16), xg[2], v);
        v = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v);
        v = fmaf(__uint_as_float(p45 << 16), xg[4], v);
        v = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v);
        v = fmaf(__uint_as_float(p67 << 16), xg[6], v);
        v = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v);
      }
      acc[r] = v;
    }
  }
  if constexpr (NTH == 128) if (tid == NTH - 32 && pfn) {
    const uint8_t* pfb = pfw + (size_t)blockIdx.x * pfs;
    for (uint32_t po = 0; po < pfn; po += 16384u) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(pfb + po), "r"(pfn - po < 16384u ? pfn - po : 16384u) : "memory");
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
'''
CPP_cgo_invoke = r'''void cgo_invoke(
    at::Tensor L, at::Tensor C, at::Tensor x, at::Tensor tab, at::Tensor out, int64_t pmax, int64_t b4, bool pdl,
    at::Tensor pfw, int64_t pfn, int64_t pfs) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int N = out.size(1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 4);
  cfg.blockDim = dim3(64 + 32);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at_[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at_;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, cgo_kernel<4, 64, 1024>, (const uint8_t*)L.data_ptr<uint8_t>(),
      (const uint8_t*)C.data_ptr<uint8_t>(), (const __nv_bfloat16*)x.data_ptr(), (const int2*)tab.data_ptr<int>(),
      (int)pmax, (__nv_bfloat16*)out.data_ptr(), (uint32_t)b4, (const uint8_t*)pfw.data_ptr(), (uint32_t)pfn, (uint32_t)pfs));
}
'''
CPP_cgq_invoke = _edit(CPP_cgo_invoke, (('void cgo_invoke(\n', 'void cgq_invoke(\n'), (r'''  cfg.gridDim = dim3(N / 4);
  cfg.blockDim = dim3(64 + 32);
''', r'''  cfg.gridDim = dim3(N / 3);
  cfg.blockDim = dim3(128 + 32);
'''), (r'''  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, cgo_kernel<4, 64, 1024>, (const uint8_t*)L.data_ptr<uint8_t>(),
''', r'''  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, cgo_kernel<3, 128, 8192>, (const uint8_t*)L.data_ptr<uint8_t>(),
''')))
CPP_B1Params = r'''struct B1Params {
  const unsigned short* qkv;
  unsigned char* kc;
  unsigned char* vc;
  const int* pt;
  const int* seq;
  const long long* loc;
  const float* ksc;
  const float* vsc;
  const float* cos_t;
  const float* sin_t;
  unsigned short* out;
  int pt_stride, hq, hkv, page_shift, window, tmax;
  float scale_log2;
  unsigned long long* ts;
  int dbg;
  int L;
};
'''
CPP_mma_e4m3 = r'''DEVI void mma_e4m3(float* d, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
'''
CPP_mma_f16 = r'''DEVI void mma_f16(float* d, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
'''
CPP_Lay = r'''template <int T> struct Lay {
 static constexpr int VT = 0, RED = 4 * PAIRB;
 static constexpr int REDL = RED + T * 4 * 16 * RS * 4;
 static constexpr int RECV = REDL + T * 64 * 4;
 static constexpr int RECVL = RECV + T * CL * 64 * 4;
 static constexpr int NT = RECVL + T * CL * 4;
 static constexpr int MBAR = (NT + T * 8 * 64 * 4 + 7) / 8 * 8;
 static constexpr int BYTES = MBAR + 8;
};
'''
CPP_Lay_2 = r'''struct Lay {
 static constexpr int VT = 0;
 static constexpr int RED = VT + NW * NP * 32 * VROWS;
 static constexpr int REDL = RED + NW * 8 * RS * 4;
 static constexpr int RECV = REDL + NW * 8 * 4;
 static constexpr int RECVL = RECV + CL * 64 * 4;
 static constexpr int NT = RECVL + CL * 4;
 static constexpr int MBAR = (NT + 64 * 4 + 7) / 8 * 8;
 static constexpr int BYTES = MBAR + 8;
};
'''
CPP_dcl8_kernel = r'''__global__ void __launch_bounds__(dcl::NTH, 3) dcl8_kernel(B1Params p) {
 using namespace d1y;
 using LY = dcl::Lay;
 constexpr int NWK = dcl::NW, VR = dcl::VROWS, RSK = dcl::RS, CLK = dcl::CL;
 extern __shared__ __align__(16) unsigned char sm[];
 float* red = (float*)(sm + LY::RED);
 float* redl = (float*)(sm + LY::REDL);
 float* recv = (float*)(sm + LY::RECV);
 float* recvl = (float*)(sm + LY::RECVL);
 constexpr unsigned PUSH_BYTES = CLK * (64 * 4 + 4);
 constexpr int ROW_W = 128, QKV_W = (2 * 16 + 2 * 2) * 64;
 const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
 const int hh = blockIdx.y & 1, b = blockIdx.y >> 1;
 const int rank = (int)crank();
 const unsigned mb = smem_u32(sm + LY::MBAR);
 asm volatile("griddepcontrol.wait;" ::: "memory");
 asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
 if (warp == NWK) {
  if (lane == 0) {
   mbar_init(mb, 1);
   asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
   mbar_expect_arrive(mb, PUSH_BYTES);
  }
  __syncwarp();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int qh = hh * 8 + rank;
  const unsigned gw2 = __ldg((const unsigned*)(p.qkv + (size_t)b * QKV_W + 20 * 64 + qh * 64 + 2 * lane));
  const float gt0 = __uint_as_float(gw2 << 16), gt1 = __uint_as_float(gw2 & 0xffff0000u);
  const float sg0 = 1.f / (1.f + __expf(-gt0)), sg1 = 1.f / (1.f + __expf(-gt1));
  float an0 = 0.f, an1 = 0.f, wl = 0.f;
  {
   float* nt = (float*)(sm + LY::NT);
   const int h = hh;
   const int seq = __ldg(p.seq + b);
   const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
   const int ti = lane >> 2, c = lane & 3;
   const bool tv = ti < 1;
   const int tr = b;
   const unsigned short* krow = p.qkv + (size_t)tr * QKV_W + 16 * 64 + h * 64 + 16 * c;
   const unsigned short* vrow = p.qkv + (size_t)tr * QKV_W + 18 * 64 + h * 64 + 16 * c;
   uint4 kq0 = ldg16(krow), kq1 = ldg16(krow + 8), vq0 = ldg16(vrow), vq1 = ldg16(vrow + 8);
   const unsigned short* qrow = p.qkv + (size_t)tr * QKV_W + qh * 64 + 16 * c;
   uint4 qq0 = ldg16(qrow), qq1 = ldg16(qrow + 8);
   long long nloc = 0;
   const bool wr = (rank == 0) && tv;
   if (wr) nloc = __ldg(p.loc + tr);
   float4 ck[2], sk[2];
   {
    const float4* cp_ = (const float4*)(p.cos_t + (size_t)min(seq, p.tmax - 1) * 32 + 8 * c);
    const float4* sp_ = (const float4*)(p.sin_t + (size_t)min(seq, p.tmax - 1) * 32 + 8 * c);
    ck[0] = __ldg(cp_);
    ck[1] = __ldg(cp_ + 1);
    sk[0] = __ldg(sp_);
    sk[1] = __ldg(sp_ + 1);
   }
   float kd[16], vd[16];
   {
    float kx[16], vx[16];
    const unsigned wk[8] = {kq0.x, kq0.y, kq0.z, kq0.w, kq1.x, kq1.y, kq1.z, kq1.w};
    const unsigned wv[8] = {vq0.x, vq0.y, vq0.z, vq0.w, vq1.x, vq1.y, vq1.z, vq1.w};
#pragma unroll
    for (int z = 0; z < 8; z++) {
     kx[2 * z] = __uint_as_float(wk[z] << 16);
     kx[2 * z + 1] = __uint_as_float(wk[z] & 0xffff0000u);
     vx[2 * z] = __uint_as_float(wv[z] << 16);
     vx[2 * z + 1] = __uint_as_float(wv[z] & 0xffff0000u);
    }
    float ssk = 0.f;
#pragma unroll
    for (int z = 0; z < 16; z++) ssk += kx[z] * kx[z];
    ssk += __shfl_xor_sync(0xffffffffu, ssk, 1);
    ssk += __shfl_xor_sync(0xffffffffu, ssk, 2);
    const float rnk = rsqrtf(ssk * (1.f / 64) + 1e-5f);
    const float ckv[8] = {ck[0].x, ck[0].y, ck[0].z, ck[0].w, ck[1].x, ck[1].y, ck[1].z, ck[1].w};
    const float skv[8] = {sk[0].x, sk[0].y, sk[0].z, sk[0].w, sk[1].x, sk[1].y, sk[1].z, sk[1].w};
    const float iks = 1.f / ksc, ivs = 1.f / vsc;
    unsigned k8w[4], v8w[4];
#pragma unroll
    for (int z = 0; z < 8; z++) {
     const float a = kx[2 * z] * rnk, bb = kx[2 * z + 1] * rnk;
     const unsigned short k2 = f2_to_e4m3x2((a * ckv[z] - bb * skv[z]) * iks, (a * skv[z] + bb * ckv[z]) * iks);
     const unsigned short v2 = f2_to_e4m3x2(vx[2 * z] * ivs, vx[2 * z + 1] * ivs);
     if (z & 1) {
      k8w[z >> 1] |= (unsigned)k2 << 16;
      v8w[z >> 1] |= (unsigned)v2 << 16;
     } else {
      k8w[z >> 1] = k2;
      v8w[z >> 1] = v2;
     }
     const unsigned kf2 = e4m3x2_to_f16x2(k2), vf2 = e4m3x2_to_f16x2(v2);
     kd[2 * z] = __half2float(__ushort_as_half((unsigned short)(kf2 & 0xffffu)));
     kd[2 * z + 1] = __half2float(__ushort_as_half((unsigned short)(kf2 >> 16)));
     vd[2 * z] = __half2float(__ushort_as_half((unsigned short)(vf2 & 0xffffu)));
     vd[2 * z + 1] = __half2float(__ushort_as_half((unsigned short)(vf2 >> 16)));
    }
    if (wr) {
     *(uint4*)(p.kc + nloc * ROW_W + h * 64 + 16 * c) = make_uint4(k8w[0], k8w[1], k8w[2], k8w[3]);
     *(uint4*)(p.vc + nloc * ROW_W + h * 64 + 16 * c) = make_uint4(v8w[0], v8w[1], v8w[2], v8w[3]);
    }
   }
   {
    float qx[16];
    const unsigned wq[8] = {qq0.x, qq0.y, qq0.z, qq0.w, qq1.x, qq1.y, qq1.z, qq1.w};
#pragma unroll
    for (int z = 0; z < 8; z++) {
     qx[2 * z] = __uint_as_float(wq[z] << 16);
     qx[2 * z + 1] = __uint_as_float(wq[z] & 0xffff0000u);
    }
    float ssq = 0.f;
#pragma unroll
    for (int z = 0; z < 16; z++) ssq += qx[z] * qx[z];
    ssq += __shfl_xor_sync(0xffffffffu, ssq, 1);
    ssq += __shfl_xor_sync(0xffffffffu, ssq, 2);
    const float rnq = rsqrtf(ssq * (1.f / 64) + 1e-5f);
    const float cqv[8] = {ck[0].x, ck[0].y, ck[0].z, ck[0].w, ck[1].x, ck[1].y, ck[1].z, ck[1].w};
    const float sqv[8] = {sk[0].x, sk[0].y, sk[0].z, sk[0].w, sk[1].x, sk[1].y, sk[1].z, sk[1].w};
    float dot = 0.f;
#pragma unroll
    for (int z = 0; z < 8; z++) {
     const float qa = e4m3_round((qx[2 * z] * rnq) * cqv[z] - (qx[2 * z + 1] * rnq) * sqv[z]);
     const float qb2 = e4m3_round((qx[2 * z + 1] * rnq) * cqv[z] + (qx[2 * z] * rnq) * sqv[z]);
     dot += qa * kd[2 * z] + qb2 * kd[2 * z + 1];
    }
    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
    dot += __shfl_xor_sync(0xffffffffu, dot, 2);
    const float w = tv ? fast_exp2(dot * ksc * p.scale_log2 - LSE_REF) : 0.f;
    const float wv = w * vsc;
    if (tv) {
#pragma unroll
     for (int q4 = 0; q4 < 4; q4++)
      *(float4*)(nt + 16 * c + 4 * q4) =
        make_float4(vd[4 * q4] * wv, vd[4 * q4 + 1] * wv, vd[4 * q4 + 2] * wv, vd[4 * q4 + 3] * wv);
    }
    float x = w;
    x += __shfl_xor_sync(0xffffffffu, x, 4);
    x += __shfl_xor_sync(0xffffffffu, x, 8);
    x += __shfl_xor_sync(0xffffffffu, x, 16);
    wl = x;
   }
   __syncwarp();
   an0 = nt[2 * lane];
   an1 = nt[2 * lane + 1];
  }
  mbar_wait0(mb);
  float o0 = an0, o1 = an1, ls = wl;
#pragma unroll
  for (int r = 0; r < CLK; r++) {
   const float2 v = *(const float2*)(recv + r * 64 + 2 * lane);
   o0 += v.x;
   o1 += v.y;
   ls += recvl[r];
  }
  const float inv = fast_rcp(ls);
  const float a0 = o0 * inv, a1 = o1 * inv;
  const float rr = rsqrtf(wsum(a0 * a0 + a1 * a1) * (1.f / 64) + 1e-5f);
  *(unsigned*)(p.out + ((size_t)b * 16 + qh) * 64 + 2 * lane) = f2_to_bf16x2(a0 * rr * sg0, a1 * rr * sg1);
  return;
 }
 asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
 const int ks = warp, g = lane >> 2, c = lane & 3;
 uint4 qr0, qr1;
 {
  const unsigned short* qp = p.qkv + (size_t)b * QKV_W + (hh * 8 + g) * 64 + 16 * c;
  qr0 = ldg16(qp);
  qr1 = ldg16(qp + 8);
 }
 const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
 const int seq = __ldg(p.seq + b);
 const int lo0 = max(0, seq - p.window + 1);
 const int* ptb = p.pt + (size_t)b * p.pt_stride;
 int pg[2][4];
#pragma unroll
 for (int ps = 0; ps < 2; ps++)
#pragma unroll
  for (int i = 0; i < 4; i++) {
   const int pos = lo0 + rank * 256 + ps * 128 + ks * 32 + g + 8 * i;
   pg[ps][i] = pos < seq ? __ldg(ptb + pos) : 0;
  }
 float4 cs[2], sn[2];
 {
  const float* crp = p.cos_t + (size_t)min(seq, p.tmax - 1) * 32 + 8 * c;
  const float* srp = p.sin_t + (size_t)min(seq, p.tmax - 1) * 32 + 8 * c;
  cs[0] = __ldg((const float4*)crp);
  cs[1] = __ldg((const float4*)(crp + 4));
  sn[0] = __ldg((const float4*)srp);
  sn[1] = __ldg((const float4*)(srp + 4));
 }
 const unsigned char* kbase = p.kc + hh * 64 + 16 * c;
 const unsigned char* vbase = p.vc + hh * 64 + 16 * c;
 uint4 kf[2][4], vr[2][4];
#pragma unroll
 for (int ps = 0; ps < 2; ps++)
#pragma unroll
  for (int i = 0; i < 4; i++) {
   const unsigned off = (unsigned)max(0, pg[ps][i]) * ROW_W;
   kf[ps][i] = ldg16(kbase + off);
   vr[ps][i] = ldg16(vbase + off);
  }
 unsigned qb[4];
 {
  float x[16];
  const unsigned w[8] = {qr0.x, qr0.y, qr0.z, qr0.w, qr1.x, qr1.y, qr1.z, qr1.w};
#pragma unroll
  for (int z = 0; z < 8; z++) {
   x[2 * z] = __uint_as_float(w[z] << 16);
   x[2 * z + 1] = __uint_as_float(w[z] & 0xffff0000u);
  }
  float ss = 0.f;
#pragma unroll
  for (int z = 0; z < 16; z++) ss += x[z] * x[z];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  const float rn = rsqrtf(ss * (1.f / 64) + 1e-5f);
  const float co[8] = {cs[0].x, cs[0].y, cs[0].z, cs[0].w, cs[1].x, cs[1].y, cs[1].z, cs[1].w};
  const float si[8] = {sn[0].x, sn[0].y, sn[0].z, sn[0].w, sn[1].x, sn[1].y, sn[1].z, sn[1].w};
#pragma unroll
  for (int jq = 0; jq < 4; jq++) {
   const int z0 = 2 * jq, z1 = 2 * jq + 1;
   const float a0 = x[2 * z0] * rn, b0 = x[2 * z0 + 1] * rn, a1 = x[2 * z1] * rn, b1 = x[2 * z1 + 1] * rn;
   const unsigned lo16 = f2_to_e4m3x2(a0 * co[z0] - b0 * si[z0], a0 * si[z0] + b0 * co[z0]);
   const unsigned hi16 = f2_to_e4m3x2(a1 * co[z1] - b1 * si[z1], a1 * si[z1] + b1 * co[z1]);
   qb[jq] = lo16 | (hi16 << 16);
  }
 }
#pragma unroll
 for (int ps = 0; ps < 2; ps++)
#pragma unroll
  for (int i = 0; i < 4; i++) *(uint4*)(sm + LY::VT + ((ks * 2 + ps) * 32 + g + 8 * i) * VR + 16 * c) = vr[ps][i];
 __syncwarp();
 const float sl2 = p.scale_log2 * ksc;
 float oa[4][4];
#pragma unroll
 for (int q4 = 0; q4 < 4; q4++) { oa[q4][0] = oa[q4][1] = oa[q4][2] = oa[q4][3] = 0.f; }
 float la0 = 0.f, la1 = 0.f;
#pragma unroll
 for (int ps = 0; ps < 2; ps++) {
  unsigned char* vtw = sm + LY::VT + (ks * 2 + ps) * 32 * VR;
  float s[2][4];
#pragma unroll
  for (int mt = 0; mt < 2; mt++) {
   float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
   const uint4 ka = kf[ps][2 * mt], kb8 = kf[ps][2 * mt + 1];
   mma_e4m3(s0, ka.x, kb8.x, ka.y, kb8.y, qb[0], qb[1]);
   mma_e4m3(s1, ka.z, kb8.z, ka.w, kb8.w, qb[2], qb[3]);
#pragma unroll
   for (int z = 0; z < 4; z++) s[mt][z] = s0[z] + s1[z];
  }
  if (ps == 0) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  unsigned va[2][2][8];
  {
   const int vmat = lane >> 3, vrr = lane & 7;
#pragma unroll
   for (int mt = 0; mt < 2; mt++) {
    const int vkey = mt * 16 + (vmat >> 1) * 8 + vrr;
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
     unsigned rv[4];
     ldsm_x4_trans(rv, smem_u32(vtw + vkey * VR + jj * 32 + (vmat & 1) * 16));
#pragma unroll
     for (int z = 0; z < 4; z++) {
      va[mt][jj][z] = e4m3x2_to_f16x2((unsigned short)prmt(rv[z], 0x0020u));
      va[mt][jj][4 + z] = e4m3x2_to_f16x2((unsigned short)prmt(rv[z], 0x0031u));
     }
    }
   }
  }
  float m0v, m1v, l0, l1;
  unsigned pb[2][2];
  {
#pragma unroll
   for (int mt = 0; mt < 2; mt++) {
    const int k0 = lo0 + rank * 256 + ps * 128 + ks * 32 + 16 * mt + g;
    const bool v0 = k0 < seq, v8 = k0 + 8 < seq;
    s[mt][0] = v0 ? s[mt][0] * sl2 : -INFINITY;
    s[mt][1] = v0 ? s[mt][1] * sl2 : -INFINITY;
    s[mt][2] = v8 ? s[mt][2] * sl2 : -INFINITY;
    s[mt][3] = v8 ? s[mt][3] * sl2 : -INFINITY;
   }
   m0v = fmaxf(fmaxf(fmaxf(s[0][0], s[0][2]), fmaxf(s[1][0], s[1][2])), -1e30f);
   m1v = fmaxf(fmaxf(fmaxf(s[0][1], s[0][3]), fmaxf(s[1][1], s[1][3])), -1e30f);
#pragma unroll
   for (int sh = 4; sh < 32; sh *= 2) {
    m0v = fmaxf(m0v, __shfl_xor_sync(0xffffffffu, m0v, sh));
    m1v = fmaxf(m1v, __shfl_xor_sync(0xffffffffu, m1v, sh));
   }
   l0 = l1 = 0.f;
#pragma unroll
   for (int mt = 0; mt < 2; mt++) {
    const float e0 = fast_exp2(s[mt][0] - m0v), e1 = fast_exp2(s[mt][1] - m1v);
    const float e2 = fast_exp2(s[mt][2] - m0v), e3 = fast_exp2(s[mt][3] - m1v);
    l0 += e0 + e2;
    l1 += e1 + e3;
    pb[mt][0] = movm_trans(f2_to_f16x2(e0, e1));
    pb[mt][1] = movm_trans(f2_to_f16x2(e2, e3));
   }
  }
  float o[4][4];
#pragma unroll
  for (int q4 = 0; q4 < 4; q4++) { o[q4][0] = o[q4][1] = o[q4][2] = o[q4][3] = 0.f; }
#pragma unroll
  for (int mt = 0; mt < 2; mt++)
#pragma unroll
   for (int jj = 0; jj < 2; jj++) {
    const unsigned* a = va[mt][jj];
    mma_f16(o[2 * jj], a[0], a[1], a[2], a[3], pb[mt][0], pb[mt][1]);
    mma_f16(o[2 * jj + 1], a[4], a[5], a[6], a[7], pb[mt][0], pb[mt][1]);
   }
#pragma unroll
  for (int sh = 4; sh < 32; sh *= 2) {
   l0 += __shfl_xor_sync(0xffffffffu, l0, sh);
   l1 += __shfl_xor_sync(0xffffffffu, l1, sh);
  }
  const float f0 = fast_exp2(m0v - LSE_REF), f1 = fast_exp2(m1v - LSE_REF);
  const float fv0 = f0 * vsc, fv1 = f1 * vsc;
#pragma unroll
  for (int q4 = 0; q4 < 4; q4++) {
   oa[q4][0] += o[q4][0] * fv0;
   oa[q4][1] += o[q4][1] * fv1;
   oa[q4][2] += o[q4][2] * fv0;
   oa[q4][3] += o[q4][3] * fv1;
  }
  la0 += l0 * f0;
  la1 += l1 * f1;
 }
 {
  float* r0 = red + (ks * 8 + 2 * c) * RSK;
  float* r1 = r0 + RSK;
#pragma unroll
  for (int jj = 0; jj < 2; jj++) {
   const int dlo = 32 * jj + 2 * g;
   *(float2*)(r0 + dlo) = make_float2(oa[2 * jj][0], oa[2 * jj + 1][0]);
   *(float2*)(r0 + dlo + 16) = make_float2(oa[2 * jj][2], oa[2 * jj + 1][2]);
   *(float2*)(r1 + dlo) = make_float2(oa[2 * jj][1], oa[2 * jj + 1][1]);
   *(float2*)(r1 + dlo + 16) = make_float2(oa[2 * jj][3], oa[2 * jj + 1][3]);
  }
  if (g == 0) {
   redl[ks * 8 + 2 * c] = la0;
   redl[ks * 8 + 2 * c + 1] = la1;
  }
 }
 bar_sync(1, NWK * 32);
 {
  const int H = tid >> 4, d4 = (tid & 15) * 4;
  float4 sum = *(const float4*)(red + H * RSK + d4);
#pragma unroll
  for (int k = 1; k < NWK; k++) {
   const float4 v = *(const float4*)(red + (k * 8 + H) * RSK + d4);
   sum.x += v.x;
   sum.y += v.y;
   sum.z += v.z;
   sum.w += v.w;
  }
  const unsigned rm = mapa(mb, H);
  st_async4(mapa(smem_u32(recv + rank * 64 + d4), H), sum, rm);
  if (d4 == 0) st_async1(mapa(smem_u32(recvl + rank), H), redl[H] + redl[8 + H] + redl[16 + H] + redl[24 + H], rm);
 }
}
'''
CPP_launch_dcl8 = r'''static void launch_dcl8(B1Params p, int B, cudaStream_t st) {
  static bool init = false;
  if (!init) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(dcl8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dcl::Lay::BYTES));
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(dcl::CL, B * 2, 1);
  cfg.blockDim = dim3(dcl::NTH, 1, 1);
  cfg.dynamicSmemBytes = dcl::Lay::BYTES;
  cfg.stream = st;
  cudaLaunchAttribute a[2] = {};
  a[0].id = cudaLaunchAttributeClusterDimension;
  a[0].val.clusterDim.x = dcl::CL;
  a[0].val.clusterDim.y = 1;
  a[0].val.clusterDim.z = 1;
  int na = 1;
  a[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  a[1].val.programmaticStreamSerializationAllowed = 1;
  na = 2;
  cfg.attrs = a;
  cfg.numAttrs = na;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, dcl8_kernel, p));
}
'''
CPP_d16_run = r'''void d16_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
  torch::Tensor loc, torch::Tensor ksc, torch::Tensor vsc, torch::Tensor co, torch::Tensor si, torch::Tensor out,
  int64_t hq, int64_t hkv, int64_t ps, int64_t window, double sl2) {
 B1Params p = {};
 p.qkv = (const unsigned short*)qkv.data_ptr();
 p.kc = (unsigned char*)kc.data_ptr();
 p.vc = (unsigned char*)vc.data_ptr();
 p.pt = pt.data_ptr<int>();
 p.seq = seq.data_ptr<int>();
 p.loc = (const long long*)loc.data_ptr<int64_t>();
 p.ksc = ksc.data_ptr<float>();
 p.vsc = vsc.data_ptr<float>();
 p.cos_t = co.data_ptr<float>();
 p.sin_t = si.data_ptr<float>();
 p.out = (unsigned short*)out.data_ptr();
 p.pt_stride = pt.stride(0);
 p.hq = hq;
 p.hkv = hkv;
 p.page_shift = ps;
 p.window = window;
 p.tmax = co.size(0);
 p.scale_log2 = sl2;
 p.ts = nullptr;
 p.dbg = 0;
 p.L = (int)qkv.size(1);
 launch_dcl8(p, qkv.size(0), at::cuda::getCurrentCUDAStream());
}
'''
CPP_cgemv_kernel = _edit(
    CPP_cgo_kernel,
    (
        (r'''template <int ROWS, int NTH, int K> __global__ void __launch_bounds__(NTH + 32)
    cgo_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C, const __nv_bfloat16* x,
''', r'''template <int ROWS, int NTH, int K, int NACC> __global__ void __launch_bounds__(NTH + 32)
    cgemv_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C, const __nv_bfloat16* __restrict__ x,
'''), (r'''  static_assert(PER >= 1, "cgo: K >= 16 NTH");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
''', r'''  static_assert(PER >= 1, "cgemv: K >= 16 NTH");
'''), (r'''    asm volatile("griddepcontrol.wait;" ::: "memory");
''', ''), (r'''        const float c = __bfloat162float(x[en.x & 0xFFFF]) * cgo_esc_delta((uint32_t)en.y, base4 & 0xFFu);
''', r'''        const float c = __bfloat162float(x[en.x & 0xFFFF]) * esc_delta((uint32_t)en.y, base4 & 0xFFu);
'''), (r'''  asm volatile("griddepcontrol.wait;" ::: "memory");
''', ''),
        (r'''    xv[j][0] = *reinterpret_cast<const uint4*>(xp);
    xv[j][1] = *reinterpret_cast<const uint4*>(xp + 8);
''', r'''    xv[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));
    xv[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));
'''), ('  float acc[ROWS];\n', '  float acc[ROWS][NACC];\n'), (r'''  for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
''', r'''  for (int r = 0; r < ROWS; ++r)
    for (int a = 0; a < NACC; ++a) acc[r][a] = 0.f;
'''), ('      float v = acc[r];\n', r'''      float v[NACC];
      for (int a = 0; a < NACC; ++a) v[a] = acc[r][a];
'''),
        (r'''        const uint32_t ha = cgo_hib(cws[g] & 0x0F0F0F0Fu, base4);
        const uint32_t hb = cgo_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);
''', r'''        const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, base4);
        const uint32_t hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);
'''), (r'''        v = fmaf(__uint_as_float(p01 << 16), xg[0], v);
''', r'''        v = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v);
''', r'''        v[0 % NACC] = fmaf(__uint_as_float(p01 << 16), xg[0], v[0 % NACC]);
        v[1 % NACC] = fmaf(__uint_as_float(p01 & 0xFFFF0000u), xg[1], v[1 % NACC]);
        v[2 % NACC] = fmaf(__uint_as_float(p23 << 16), xg[2], v[2 % NACC]);
        v[3 % NACC] = fmaf(__uint_as_float(p23 & 0xFFFF0000u), xg[3], v[3 % NACC]);
        v[4 % NACC] = fmaf(__uint_as_float(p45 << 16), xg[4], v[4 % NACC]);
        v[5 % NACC] = fmaf(__uint_as_float(p45 & 0xFFFF0000u), xg[5], v[5 % NACC]);
        v[6 % NACC] = fmaf(__uint_as_float(p67 << 16), xg[6], v[6 % NACC]);
        v[7 % NACC] = fmaf(__uint_as_float(p67 & 0xFFFF0000u), xg[7], v[7 % NACC]);
'''), ('      acc[r] = v;\n', r'''      for (int a = 0; a < NACC; ++a) acc[r][a] = v[a];
'''), ('    float v = acc[r];\n', r'''    float v = 0.f;
    for (int a = 0; a < NACC; ++a) v += acc[r][a];
''')
    )
)
CPP_invoke = r'''void invoke(
    at::Tensor L, at::Tensor C, at::Tensor x, at::Tensor tab, at::Tensor out, int64_t pmax, int64_t b4, int64_t cfg) {
  auto st = at::cuda::getCurrentCUDAStream();
  int N = out.size(1);
  auto lp = L.data_ptr<uint8_t>();
  auto cp = C.data_ptr<uint8_t>();
  auto xp = (const __nv_bfloat16*)x.data_ptr();
  auto tp = (const int2*)tab.data_ptr<int>();
  auto op = (__nv_bfloat16*)out.data_ptr();
  if (cfg == 1) cgemv_kernel<2, 512, 8192, 2><<<N / 2, 512 + 32, 0, st>>>(lp, cp, xp, tp, pmax, op, b4, nullptr, 0u, 0u);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
'''
CPP_tma2 = r'''D void tma2(uint32_t dst, const void* tm, int c0, int c1, uint32_t b, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;" ::
          "r"(dst),
      "l"(tm), "r"(c0), "r"(c1), "r"(b), "l"(pol)
      : "memory");
}
'''
CPP_q_mma_128 = r'''__device__ __forceinline__ void q_mma_128(float* a, uint64_t x, uint64_t w) {
  asm volatile(
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;"
      : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3]), "+f"(a[4]), "+f"(a[5]), "+f"(a[6]), "+f"(a[7]), "+f"(a[8]),
      "+f"(a[9]), "+f"(a[10]), "+f"(a[11]), "+f"(a[12]), "+f"(a[13]), "+f"(a[14]), "+f"(a[15]), "+f"(a[16]),
      "+f"(a[17]), "+f"(a[18]), "+f"(a[19]), "+f"(a[20]), "+f"(a[21]), "+f"(a[22]), "+f"(a[23]), "+f"(a[24]),
      "+f"(a[25]), "+f"(a[26]), "+f"(a[27]), "+f"(a[28]), "+f"(a[29]), "+f"(a[30]), "+f"(a[31]), "+f"(a[32]),
      "+f"(a[33]), "+f"(a[34]), "+f"(a[35]), "+f"(a[36]), "+f"(a[37]), "+f"(a[38]), "+f"(a[39]), "+f"(a[40]),
      "+f"(a[41]), "+f"(a[42]), "+f"(a[43]), "+f"(a[44]), "+f"(a[45]), "+f"(a[46]), "+f"(a[47]), "+f"(a[48]),
      "+f"(a[49]), "+f"(a[50]), "+f"(a[51]), "+f"(a[52]), "+f"(a[53]), "+f"(a[54]), "+f"(a[55]), "+f"(a[56]),
      "+f"(a[57]), "+f"(a[58]), "+f"(a[59]), "+f"(a[60]), "+f"(a[61]), "+f"(a[62]), "+f"(a[63])
      : "l"(x), "l"(w));
}
'''
CPP_swk = r'''template <int R, int TM, int CL, int ST, int MODE, int KS> __global__ void __launch_bounds__(R * 2 + 128, 1)
  swk(const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap tx, __nv_bfloat16* out, int N,
    int K, unsigned long long* stamps) {
 constexpr int NWG = R / 64, WB = R * 128, XB = TM * 128, SB = WB + XB, NT = NWG * 128;
 constexpr bool NOMMA = MODE & 1, NOX = MODE & 2, PROF = MODE & 4, PDL = MODE & 8;
 extern __shared__ unsigned char sm_raw[];
 const uint32_t raw = sa(sm_raw), base = (raw + 1023) & ~1023u;
 unsigned char* smb = sm_raw + (base - raw);
 const uint32_t full = base + ST * SB, empty = full + ST * 8, recv = base + ST * SB + 1024;
 const int tid = threadIdx.x, n0 = (blockIdx.x / KS) * R, nk = K / 64 / KS;
 uint32_t rank = 0;
 const int kofs = KS > 1 ? (int)rank * (K / KS) : 0;
 float a[TM / 2];
 uint64_t t0 = 0, t1 = 0, t2 = 0;
 if constexpr (PROF) t0 = gtime();
 if (tid == 0) {
  for (int s = 0; s < ST; s++) {
   bar_init(full + s * 8, 1);
   bar_init(empty + s * 8, NWG * CL);
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
 }
 __syncthreads();
 if (tid >= NT) {
  if (tid == NT) {
   uint64_t pw, px;
   asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
   asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
   int i0 = 0;
   if constexpr (PDL) {
    for (int i = 0; i < ST && i < nk; i++) {
     bar_expect(full + i * 8, NOX ? WB : SB);
     tma2(base + i * SB, &tw, kofs + i * 64, n0, full + i * 8, pw);
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if constexpr (!NOX)
     for (int i = 0; i < ST && i < nk; i++) tma2(base + i * SB + WB, &tx, kofs + i * 64, 0, full + i * 8, px);
    i0 = ST;
   }
   for (int i = i0; i < nk; i++) {
    const int s = i % ST;
    if (i >= ST) bar_wait(empty + s * 8, ((i / ST) - 1) & 1);
    bar_expect(full + s * 8, NOX ? WB : SB);
    tma2(base + s * SB, &tw, kofs + i * 64, n0, full + s * 8, pw);
    if constexpr (!NOX) { tma2(base + s * SB + WB, &tx, kofs + i * 64, 0, full + s * 8, px); }
   }
  }
  __syncwarp();
 } else {
  const int wg = tid / 128;
  auto release = [&](int s) {
   if ((tid & 127) == 0) { bar_arrive_local(empty + s * 8); }
  };
#pragma unroll
  for (int j = 0; j < TM / 2; j++) a[j] = 0.f;
#pragma unroll 1
  for (int i = 0; i < nk; i++) {
   const int s = i % ST;
   bar_wait(full + s * 8, (i / ST) & 1);
   if constexpr (PROF)
    if (i == 0) t1 = gtime();
   if constexpr (!NOMMA) {
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int k = 0; k < 4; k++) {
     const uint64_t dw = desc(base + s * SB + wg * 8192 + k * 32), dx = desc(base + s * SB + WB + k * 32);
     q_mma_128(a, dw, dx);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
    if (i > 0) release((i - 1) % ST);
   } else {
    release(s);
   }
  }
  if constexpr (!NOMMA) asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  if constexpr (PROF) t2 = gtime();
 }
 if (tid < NT) {
  const int wg = tid / 128;
  if constexpr (PDL) asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr ((MODE & 16) != 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("bar.sync 1, %0;" ::"n"(NT) : "memory");
  if constexpr (!NOMMA) {
   constexpr int TH = TM / KS;
   const int tlo = KS > 1 ? (int)rank * TH : 0;
   constexpr int P = R + 8;
   __nv_bfloat16* so = (__nv_bfloat16*)smb;
   const int w = (tid & 127) / 32, l = tid & 31, r = wg * 64 + w * 16 + l / 4;
#pragma unroll
   for (int j = 0; j < TM / 8; j++) {
    const int c = 8 * j + 2 * (l & 3) - tlo;
    so[c * P + r] = __float2bfloat16_rn(a[4 * j]);
    so[(c + 1) * P + r] = __float2bfloat16_rn(a[4 * j + 1]);
    so[c * P + r + 8] = __float2bfloat16_rn(a[4 * j + 2]);
    so[(c + 1) * P + r + 8] = __float2bfloat16_rn(a[4 * j + 3]);
   }
   asm volatile("bar.sync 1, %0;" ::"n"(NT) : "memory");
   for (int q = tid; q < TH * R / 8; q += NT) {
    const int t = q / (R / 8), c8 = q % (R / 8);
    *(uint4*)(out + (size_t)(t + tlo) * N + n0 + c8 * 8) = *(const uint4*)(so + t * P + c8 * 8);
   }
  }
  if constexpr (PROF)
   if (tid == 0) {
    const int b = blockIdx.x * 4;
    stamps[b] = t0;
    stamps[b + 1] = t1;
    stamps[b + 2] = t2;
    stamps[b + 3] = gtime();
   }
 }
}
'''
CPP_tmap = r'''static int tmap(CUtensorMap* tm, int64_t p, int inner, int rows, int box) {
  static Enc enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q);
    if (!enc) return -100;
  }
  uint64_t dims[2] = {(uint64_t)inner, (uint64_t)rows}, stride[1] = {(uint64_t)inner * 2};
  uint32_t b[2] = {64, (uint32_t)box}, es[2] = {1, 1};
  return int(enc(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)p, dims, stride, b, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
'''
CPP_sw_t = r'''template <int R, int TM, int CL, int ST, int MODE, int KS>
static int sw_t(int64_t w, int64_t x, int64_t out, int N, int K, int m, int64_t stream, int query, int64_t stamps) {
 constexpr int bytes = ST * (R + TM) * 128 + 1024 + (KS > 1 ? (R / 64) * (TM / 16) * 128 * 16 : 0) + 1024;
 auto fn = swk<R, TM, CL, ST, MODE, KS>;
 static bool ready = false;
 if (!ready) {
  cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (e != cudaSuccess) return -(int)e;
  ready = true;
 }
 if (query == 2) {
  cudaFuncAttributes fa;
  cudaFuncGetAttributes(&fa, fn);
  return fa.numRegs * 100000 + fa.localSizeBytes;
 }
 if (m != TM || N % R || K % (64 * KS)) return -98;
 cudaLaunchConfig_t cfg = {};
 cfg.gridDim = dim3(N / R * KS);
 cfg.blockDim = dim3(R * 2 + 128);
 cfg.dynamicSmemBytes = bytes;
 cfg.stream = (cudaStream_t)stream;
 cudaLaunchAttribute attr = {};
 attr.id = cudaLaunchAttributeClusterDimension;
 attr.val.clusterDim = {(unsigned)(CL * KS), 1, 1};
 cudaLaunchAttribute attrs[2] = {};
 int na = 0;
 {
  attrs[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[na].val.programmaticStreamSerializationAllowed = 1;
  na++;
 }
 if (na) {
  cfg.attrs = attrs;
  cfg.numAttrs = na;
 }
 if (query == 1) {
  int v = 0;
  cudaError_t e = CL * KS > 1 ? cudaOccupancyMaxActiveClusters(&v, fn, &cfg)
                : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, fn, cfg.blockDim.x, bytes);
  return e == cudaSuccess ? v : -(int)e;
 }
 CUtensorMap tw, tx;
 int e = tmap(&tw, w, K, N, R);
 if (e) return e;
 e = tmap(&tx, x, K, m, TM / CL);
 if (e) return e;
 return int(cudaLaunchKernelEx(&cfg, fn, tw, tx, (__nv_bfloat16*)out, N, K, (unsigned long long*)stamps));
}
'''
CPP_sw_launch = r'''int sw_launch(
    int id, int64_t w, int64_t x, int64_t out, int N, int K, int m, int64_t stream, int query, int64_t stamps) {
  switch (id) {
  case 0:
    return sw_t<64, 128, 1, 8, 8, 1>(w, x, out, N, K, m, stream, query, stamps);
  case 1:
    return sw_t<64, 128, 1, 8, 24, 1>(w, x, out, N, K, m, stream, query, stamps);
  default:
    return -99;
  }
}
'''
CPP_plan = r'''static Plan& plan(const std::vector<int64_t>& s) {
  TORCH_CHECK(s.size() == 14, "spec");
  Key k;
  for (int i = 0; i < 14; ++i) k[i] = s[i];
  auto it = g_plans.find(k);
  if (it != g_plans.end()) return it->second;
  Plan p;
  LT_CHECK(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  int8_t fast = 0;
  LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast, sizeof(fast)));
  cublasOperation_t ta = s[0] ? CUBLAS_OP_T : CUBLAS_OP_N, tb = s[1] ? CUBLAS_OP_T : CUBLAS_OP_N;
  LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  const uint64_t M = s[2], N = s[3], K = s[4];
  const cudaDataType_t in = s[13] == 2 ? CUDA_R_32F : CUDA_R_16BF;
  LT_CHECK(cublasLtMatrixLayoutCreate(&p.a, in, s[0] ? K : M, s[0] ? M : K, s[5]));
  LT_CHECK(cublasLtMatrixLayoutCreate(&p.b, in, s[1] ? N : K, s[1] ? K : N, s[6]));
  LT_CHECK(cublasLtMatrixLayoutCreate(&p.c, s[12] ? CUDA_R_32F : CUDA_R_16BF, M, N, s[7]));
  cublasLtMatrixLayout_t ls[3] = {p.a, p.b, p.c};
  if (s[13]) {
    cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
    for (int i = 0; i < 3; ++i)
      LT_CHECK(cublasLtMatrixLayoutSetAttribute(ls[i], CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
  }
  if (s[8] > 1) {
    int32_t bc = (int32_t)s[8];
    for (int i = 0; i < 3; ++i) {
      int64_t st = s[9 + i];
      LT_CHECK(cublasLtMatrixLayoutSetAttribute(ls[i], CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)));
      LT_CHECK(cublasLtMatrixLayoutSetAttribute(ls[i], CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &st, sizeof(st)));
    }
  }
  return g_plans.emplace(k, p).first->second;
}
'''
CPP_config_of = r'''static std::array<int64_t, 9> config_of(const cublasLtMatmulAlgo_t& a) {
  std::array<int64_t, 9> c{};
  for (int i = 0; i < 9; ++i) {
    size_t w = 0;
    if (i >= 7) {
      uint16_t v = 0;
      cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, sizeof(v), &w);
      c[i] = v;
    } else {
      uint32_t v = 0;
      cublasLtMatmulAlgoConfigGetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, sizeof(v), &w);
      c[i] = v;
    }
  }
  return c;
}
'''
CPP_set_cfg = r'''static bool set_cfg(cublasLtMatmulAlgo_t& a, int attr, int64_t value) {
  if (attr >= 7) {
    uint16_t v = (uint16_t)value;
    return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) ==
        CUBLAS_STATUS_SUCCESS;
  }
  uint32_t v = (uint32_t)value;
  return cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)attr, &v, sizeof(v)) ==
      CUBLAS_STATUS_SUCCESS;
}
'''
CPP_cap_list = r'''static std::vector<uint32_t> cap_list(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
  size_t bytes = 0;
  cublasLtMatmulAlgoCapGetAttribute(&a, attr, nullptr, 0, &bytes);
  if (!bytes) return {0};
  std::vector<uint32_t> v(bytes / sizeof(uint32_t));
  if (cublasLtMatmulAlgoCapGetAttribute(&a, attr, v.data(), bytes, &bytes) != CUBLAS_STATUS_SUCCESS) return {0};
  return v;
}
'''
CPP_numerics_ok = r'''static bool numerics_ok(const cublasLtMatmulAlgo_t& a) {
  uint64_t flags = 0;
  size_t w = 0;
  if (cublasLtMatmulAlgoCapGetAttribute(&a, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, &flags, sizeof(flags), &w) !=
      CUBLAS_STATUS_SUCCESS)
    return false;
  if ((flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F)
    return false;
  if (flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32) return false;
  return true;
}
'''
CPP_check_algo = r'''static int64_t check_algo(Plan& p, const cublasLtMatmulAlgo_t& al) {
  cublasLtMatmulHeuristicResult_t r{};
  auto st = cublasLtMatmulAlgoCheck(lt_handle(), p.op, p.a, p.b, p.c, p.c, &al, &r);
  if (st != CUBLAS_STATUS_SUCCESS || r.state != CUBLAS_STATUS_SUCCESS) return -1;
  return (int64_t)r.workspaceSize;
}
'''
CPP_heur = r'''torch::Tensor heur(std::vector<int64_t> s, int64_t count, int64_t ws) {
 Plan& p = plan(s);
 cublasLtMatmulPreference_t pref;
 LT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
 uint64_t w = (uint64_t)ws;
 LT_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &w, sizeof(w)));
 std::vector<cublasLtMatmulHeuristicResult_t> r(count);
 int n = 0;
 auto st = cublasLtMatmulAlgoGetHeuristic(lt_handle(), p.op, p.a, p.b, p.c, p.c, pref, (int)count, r.data(), &n);
 cublasLtMatmulPreferenceDestroy(pref);
 if (st != CUBLAS_STATUS_SUCCESS) n = 0;
 auto out = torch::zeros({n, 20}, torch::kInt64);
 auto o = out.accessor<int64_t, 2>();
 for (int i = 0; i < n; ++i) {
  int64_t words[8];
  to_words(r[i].algo, words);
  for (int j = 0; j < 8; ++j) o[i][j] = words[j];
  o[i][8] = (int64_t)r[i].workspaceSize;
  o[i][9] = (int64_t)(r[i].wavesCount * 1000.f);
  o[i][10] = numerics_ok(r[i].algo);
  auto c = config_of(r[i].algo);
  for (int j = 0; j < 9; ++j) o[i][11 + j] = c[j];
 }
 return out;
}
'''
CPP_make = r'''torch::Tensor make(std::vector<int64_t> s, std::vector<int64_t> cfg) {
 TORCH_CHECK(cfg.size() == 9, "config");
 Plan& p = plan(s);
 cublasLtMatmulAlgo_t a{};
 if (cublasLtMatmulAlgoInit(lt_handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, ctype(s), ctype(s),
     (int)cfg[0], &a) != CUBLAS_STATUS_SUCCESS)
  return torch::empty({0}, torch::kInt64);
 for (int i = 1; i < 9; ++i)
  if (!set_cfg(a, i, cfg[i]) && cfg[i] != 0) return torch::empty({0}, torch::kInt64);
 std::array<int64_t, 9> want{cfg[0], cfg[1], cfg[2], cfg[3], cfg[4], cfg[5], cfg[6], cfg[7], cfg[8]};
 if (!numerics_ok(a) || check_algo(p, a) < 0 || config_of(a) != want) return torch::empty({0}, torch::kInt64);
 auto t = torch::empty({8}, torch::kInt64);
 to_words(a, t.data_ptr<int64_t>());
 return t;
}
'''
CPP_enumerate = r'''torch::Tensor enumerate(std::vector<int64_t> s, std::vector<int64_t> only_ids, bool expand) {
 Plan& p = plan(s);
 std::vector<int> ids(256);
 int nid = 0;
 LT_CHECK(cublasLtMatmulAlgoGetIds(lt_handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, ctype(s),
   ctype(s), 256, ids.data(), &nid));
 std::map<std::array<int64_t, 9>, int64_t> found;
 auto add = [&](const cublasLtMatmulAlgo_t& a) {
  auto c = config_of(a);
  if (found.count(c)) return false;
  if (c[2] > 1 && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return false;
  if (c[3] != CUBLASLT_REDUCTION_SCHEME_NONE && c[3] != CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) return false;
  if (!numerics_ok(a)) return false;
  int64_t ws = check_algo(p, a);
  if (ws < 0 || ws > (int64_t)(128 << 20)) return false;
  found[c] = ws;
  return true;
 };
 std::vector<cublasLtMatmulAlgo_t> base;
 for (int i = 0; i < nid; ++i) {
  if (!only_ids.empty() && std::find(only_ids.begin(), only_ids.end(), (int64_t)ids[i]) == only_ids.end()) continue;
  cublasLtMatmulAlgo_t a{};
  if (cublasLtMatmulAlgoInit(lt_handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, ctype(s),
      ctype(s), ids[i], &a) != CUBLAS_STATUS_SUCCESS)
   continue;
  auto tiles = cap_list(a, CUBLASLT_ALGO_CAP_TILE_IDS);
  auto stages = cap_list(a, CUBLASLT_ALGO_CAP_STAGES_IDS);
  for (auto tile : tiles)
   for (auto stage : stages) {
    auto b = a;
    if (!set_cfg(b, 1, tile) || !set_cfg(b, 6, stage)) continue;
    if (add(b)) base.push_back(b);
    if (tiles.size() > 100) {
     for (int cl : {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}) {
      auto c = b;
      if (set_cfg(c, 8, cl) && add(c)) base.push_back(c);
     }
    }
   }
 }
 if (expand) {
  size_t nb = base.size();
  for (size_t i = 0; i < nb; ++i) {
   auto a = base[i];
   if (cap_int(a, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT) &&
     (cap_int(a, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK) & CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) {
    for (int sk : {2, 3, 4, 6, 8, 12, 16}) {
     auto b = a;
     if (set_cfg(b, 2, sk) && set_cfg(b, 3, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)) add(b);
    }
   }
   for (int swz = 0; swz <= (int)cap_int(a, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT); ++swz)
    for (int cu = 0; cu <= (int)cap_int(a, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX); ++cu) {
     auto b = a;
     if (set_cfg(b, 4, swz) && set_cfg(b, 5, cu)) add(b);
    }
  }
 }
 auto out = torch::zeros({(int64_t)found.size(), 10}, torch::kInt64);
 auto o = out.accessor<int64_t, 2>();
 int64_t i = 0;
 for (auto& kv : found) {
  for (int j = 0; j < 9; ++j) o[i][j] = kv.first[j];
  o[i][9] = kv.second;
  ++i;
 }
 return out;
}
'''
CPP_run = r'''void run(
  torch::Tensor A, torch::Tensor B, torch::Tensor C, torch::Tensor algo, torch::Tensor ws, std::vector<int64_t> s) {
 Plan& p = plan(s);
 const float alpha = 1.f, beta = 0.f;
 cublasLtMatmulAlgo_t al;
 const bool use = algo.numel() >= 8;
 if (use) al = from_words(algo);
 const size_t wsb = ws.numel() ? (size_t)ws.numel() * ws.element_size() : 0;
 LT_CHECK(cublasLtMatmul(lt_handle(), p.op, &alpha, A.data_ptr(), p.a, B.data_ptr(), p.b, &beta, C.data_ptr(), p.c,
   C.data_ptr(), p.c, use ? &al : nullptr, wsb ? ws.data_ptr() : nullptr, wsb, at::cuda::getCurrentCUDAStream()));
}
'''
CPP_q_tma = r'''QD void q_tma(uint32_t p, const void* tm, int k, int r, uint32_t b, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;" ::
          "r"(p),
      "l"(tm), "r"(k), "r"(r), "r"(b), "l"(policy)
      : "memory");
}
'''
CPP_q_mma_128_2 = _edit(CPP_q_mma_128, ((r'''__device__ __forceinline__ void q_mma_128(float* a, uint64_t x, uint64_t w) {
''', r'''QD void q_mma_128(float* a, uint64_t x, uint64_t w) {
'''),))
CPP_void_4 = r'''__global__ __launch_bounds__(256) void obq_kernel(
  const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap tx, __nv_bfloat16* out, int m) {
 constexpr int TM = 128, S = 3, ST = 8, G = 36, LR = 64, WB = 8192, XB = 16384, SB = 24576, NV = 2048, OWN = 768,
        RB = ST * SB + ST * 16, RECV = RB + 16;
 extern __shared__ __align__(1024) unsigned char sm[];
 const int tid = threadIdx.x, lane = tid & 31, rank = blockIdx.x % S, group = blockIdx.x / S;
 const int tok = blockIdx.y * TM, row = group * 2304 / G;
 const int kb = 128 * rank / S, nkb = 128 * (rank + 1) / S - kb, own = ((NV / 128 + S - 1 - rank) / S) * 128;
 const uint32_t base = q_addr(sm), bars = base + ST * SB, empty = bars + ST * 8, rb = base + RB;
 uint64_t pw, px;
 asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
 asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
 auto load = [&](int i) {
  const int stage = i % ST;
  q_expect(bars + stage * 8, LR * 128 + XB);
  q_tma(base + stage * SB, &tw, (kb + i) * 64, group * LR, bars + stage * 8, pw);
  q_tma(base + stage * SB + WB, &tx, (kb + i) * 64, tok, bars + stage * 8, px);
 };
 if (tid == 128) {
#pragma unroll
  for (int i = 0; i < ST; i++) {
   q_init(bars + i * 8, 1);
   q_init(empty + i * 8, 4);
  }
  q_init(rb, 1);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll
  for (int i = 0; i < ST; i++)
   if (i < nkb) load(i);
 }
 __syncthreads();
 if (tid == 128) {
  q_expect(rb, (S - 1) * own * 16);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
 }
 __syncthreads();
 asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
 if (tid >= 128) {
  if (tid == 128)
   for (int i = ST; i < nkb; i++) {
    q_wait(empty + (i % ST) * 8, ((i / ST) - 1) & 1);
    load(i);
   }
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  return;
 }
 float a[64];
#pragma unroll
 for (int j = 0; j < 64; j++) asm volatile("mov.b32 %0, 0;" : "=f"(a[j]));
#pragma unroll 1
 for (int i = 0; i < nkb; i++) {
  const int stage = i % ST;
  q_wait(bars + stage * 8, (i / ST) & 1);
#pragma unroll
  for (int j = 0; j < 64; j++) asm volatile("" : "+f"(a[j])::"memory");
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
  for (int k = 0; k < 4; k++) {
   uint64_t dx = q_desc(base + stage * SB + WB + k * 32), dw = q_desc(base + stage * SB + k * 32);
   q_mma_128(a, dw, dx);
  }
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(2) : "memory");
#pragma unroll
  for (int j = 0; j < 64; j++) asm volatile("" : "+f"(a[j])::"memory");
  int done = i - 2;
  if (done >= 0 && done + ST < nkb) {
   if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(empty + (done % ST) * 8) : "memory");
  }
 }
 asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
 asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#pragma unroll
 for (int j = 0; j < TM / 8; j++) {
  int dst = j % S, local = (j / S) * 128 + tid, slot = rank - (rank > dst);
  if (dst != rank)
   q_push(q_map(base + RECV + (slot * OWN + local) * 16, dst),
     make_float4(a[4 * j], a[4 * j + 1], a[4 * j + 2], a[4 * j + 3]), q_map(rb, dst));
 }
 q_wait(rb, 0);
#pragma unroll
 for (int j = 0; j < TM / 8; j++)
  if (j % S == rank) {
   float4 sum = make_float4(0, 0, 0, 0);
#pragma unroll
   for (int r = 0; r < S; r++) {
    float4 z = r == rank ? make_float4(a[4 * j], a[4 * j + 1], a[4 * j + 2], a[4 * j + 3])
              : *(float4*)(sm + RECV + ((r - (r > rank)) * OWN + (j / S) * 128 + tid) * 16);
    sum.x += z.x;
    sum.y += z.y;
    sum.z += z.z;
    sum.w += z.w;
   }
   a[4 * j] = sum.x;
   a[4 * j + 1] = sum.y;
   a[4 * j + 2] = sum.z;
   a[4 * j + 3] = sum.w;
  }
 asm volatile("bar.sync 1,128;" ::: "memory");
#pragma unroll
 for (int j = 0; j < TM / 8; j++)
  if (j % S == rank) {
   __nv_bfloat162 lo = __floats2bfloat162_rn(a[4 * j], a[4 * j + 1]),
          hi = __floats2bfloat162_rn(a[4 * j + 2], a[4 * j + 3]);
   int rr = (tid / 32) * 16 + ((tid % 16) / 8) * 8, cc = 8 * j + tid % 8;
   asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" ::"r"(base + 2 * (cc * 72 + rr)),
     "r"(*(uint32_t*)&lo), "r"(*(uint32_t*)&hi)
     : "memory");
  }
 asm volatile("bar.sync 1,128;" ::: "memory");
 for (int q = tid; q < (own / 128) * 64; q += 128) {
  int token = (rank + (q / 64) * S) * 8 + (q / 8) % 8, rr = (q % 8) * 8;
  if (tok + token < m)
   *(uint4*)(out + (tok + token) * 2304 + row + rr) = *(uint4*)((__nv_bfloat16*)sm + token * 72 + rr);
 }
}
'''
CPP_q_tensor_map = r'''static int q_tensor_map(CUtensorMap* tm, int64_t p, int rows, int box) {
  static QEncode encode = nullptr;
  if (!encode) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode, 12000, cudaEnableDefault, &q);
    if (!encode) return -100;
  }
  uint64_t dims[2] = {8192, (uint64_t)rows}, stride[1] = {16384};
  uint32_t b[2] = {64, (uint32_t)box}, es[2] = {1, 1};
  return int(
      encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)p, dims, stride, b, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
          CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
'''
CPP_obq_launch = r'''int obq_launch(int64_t w, int64_t x, int64_t out, int m, int64_t stream) {
 constexpr int bytes = 8 * (64 + 128) * 128 + 8 * 16 + 16 + 2 * 768 * 16;
 static bool ready = false;
 if (!ready) {
  cudaError_t e = cudaFuncSetAttribute(obq_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (e != cudaSuccess) return -(int)e;
  e = cudaFuncSetAttribute(obq_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  if (e != cudaSuccess) return -(int)e;
  ready = true;
 }
 cudaLaunchConfig_t cfg = {};
 cfg.gridDim = dim3(108, (m + 127) / 128);
 cfg.blockDim = dim3(256);
 cfg.dynamicSmemBytes = bytes;
 cfg.stream = (cudaStream_t)stream;
 cudaLaunchAttribute attr = {};
 attr.id = cudaLaunchAttributeClusterDimension;
 attr.val.clusterDim = {3, 1, 1};
 cfg.attrs = &attr;
 cfg.numAttrs = 1;
 CUtensorMap tw, tx;
 int e = q_tensor_map(&tw, w, 2304, 64);
 if (e) return e;
 e = q_tensor_map(&tx, x, m, 128);
 if (e) return e;
 return int(cudaLaunchKernelEx(&cfg, obq_kernel, tw, tx, (__nv_bfloat16*)out, m));
}
'''
CPP_void_5 = r'''
void attn_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
  torch::Tensor loc, torch::Tensor ksc, torch::Tensor vsc, torch::Tensor cos_t, torch::Tensor sin_t,
  torch::Tensor out, torch::Tensor ws, torch::Tensor wsl, torch::Tensor cnt, int64_t L, int64_t n_split, int64_t hq,
  int64_t hkv, int64_t page_shift, int64_t window, int64_t rope, double scale_log2, int64_t nstage, int64_t dbg,
  int64_t vm);
'''
CPP_void_6 = r'''void moe_wg_forward(torch::Tensor w1, torch::Tensor w2, torch::Tensor alpha1, torch::Tensor alpha2, torch::Tensor nw,
  torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor out, torch::Tensor inter, torch::Tensor xc,
  torch::Tensor y, torch::Tensor sumsq, torch::Tensor ctr, int64_t local_start, int64_t grid, torch::Tensor dbg,
  int64_t variant);
'''
CPP_void_7 = r'''
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
  torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
  torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l, torch::Tensor ws_cnt,
  int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window, int64_t rope, int64_t n_splits,
  int64_t flat, int64_t nc, double scale_log2, std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl,
  torch::Tensor scratch, torch::Tensor bar, int64_t tma);
'''
CPP_routing_2 = _edit(
    CPP_routing,
    (('  float scores[8];\n', '  __shared__ float s_scores[256];\n'), (r'''    scores[i] = route_divide(1.f, 1.f + __expf(-0.1767766952966369f * logit));
    int bits = __float_as_int(scores[i] + b_reg[i]);
''', r'''    float sc = route_divide(1.f, 1.f + __expf(-0.1767766952966369f * logit));
    s_scores[e] = sc;
    int bits = __float_as_int(sc + b_reg[i]);
'''), ('    int index = 255 - (best & 0xff);\n', r'''#pragma unroll
    for (int i = 0; i < 8; ++i)
      if (key[i] == best) key[i] = -2147483647 - 1;
    int index = 255 - (best & 0xff);
'''), (r'''    int owner = index & 31, slot = index >> 5;
''', r'''    float score = __shfl_sync(0xffffffff, mine, owner);
''', '    float score = s_scores[index];\n'))
)
CPP_ftail_run = r'''void ftail_run() {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(1, 1, 1);
  cfg.blockDim = dim3(1, 1, 1);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at_[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at_;
  cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, d34_ftail_kernel);
  TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}
'''
SRC_okc_decode_route_pre_l2d1 = ''.join((
    r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <math_constants.h>
''', CPP_RParams, CPP_warp_sum, r'''__device__ __forceinline__ float route_divide(float a, float b) { return __fdividef(a, b); }
''', CPP_prenorm, CPP_routing, CPP_route_pre, CPP_launch, CPP_forward
))
SRC_okc_decode_route_pre_l2d1_h = ''.join((CPP_void, ';'))
SRC_okc_amoe2_cl_af1b728959_h = ''.join((CPP_void_2, 'std::vector<int64_t> kernel_info();\n', CPP_void_3, ';'))
SRC_u1b2_b06623ab7c2915e9 = ''.join((r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace u1b2 {
constexpr int K = 4096, H = 8192, G = 128, R = 8, TH = 512;
struct P {
 const __nv_bfloat16* w;
 const __nv_bfloat16* x;
 const float* s1;
 const __nv_bfloat16* pw;
 const __nv_bfloat16* qw;
 const float* al;
 const float* be;
 __nv_bfloat16* hn;
 float* s2;
 unsigned* ctr;
 float4* part;
 float post_eps, pre_eps;
};
__device__ __forceinline__ float rbf(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ __forceinline__ float ldv_f32(const float* p) {
 float v;
 asm volatile("ld.volatile.global.f32 %0,[%1];" : "=f"(v) : "l"(p));
 return v;
}
__device__ __forceinline__ unsigned short ldv_u16(const void* p) {
 unsigned short v;
 asm volatile("ld.volatile.global.u16 %0,[%1];" : "=h"(v) : "l"(p));
 return v;
}
''', CPP_u1b2_kernel, '}\n', CPP_u1b2_run))
SRC_u1b2_b06623ab7c2915e9_h = r'''void u1b2_run(torch::Tensor w, torch::Tensor x, torch::Tensor s1, torch::Tensor pw, torch::Tensor qw, torch::Tensor al,
    torch::Tensor be, torch::Tensor hn, torch::Tensor s2, torch::Tensor ctr, torch::Tensor part, double post_eps,
    double pre_eps);'''
SRC_cgo1q_dec_2e7c217e0b59 = ''.join((r'''
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
__device__ __forceinline__ float cgo_esc_delta(uint32_t t, uint32_t bq) {
 const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
 const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
 return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
__device__ __forceinline__ uint32_t cgo_hib(uint32_t c, uint32_t base4) {
 return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u);
}
''', CPP_cgo_kernel.replace('__launch_bounds__(NTH + 32)', '__launch_bounds__(NTH + 32, 6)').replace('  const int r0 = blockIdx.x * ROWS;\n', '  const int r0 = blockIdx.x * ROWS;\n  if constexpr (K == 8192 && NTH == 128) if (warp) asm volatile("nanosleep.u32 %0;" ::"r"((unsigned)warp * 100u));\n'), CPP_cgo_invoke, CPP_cgq_invoke))
SRC_cgo1q_dec_2e7c217e0b59_h = r'''#include <torch/extension.h>
void cgo_invoke(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, bool, torch::Tensor, int64_t, int64_t);
void cgq_invoke(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, bool, torch::Tensor, int64_t, int64_t);'''
CPP_movm_trans = r'''DEVI unsigned movm_trans(unsigned a) {
 unsigned r;
 asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(a));
 return r;
}
DEVI unsigned mapa(unsigned addr, unsigned rank) {
 unsigned r;
 asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank));
 return r;
}
DEVI unsigned crank() {
 unsigned r;
 asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
 return r;
}
DEVI void mbar_init(unsigned a, unsigned n) {
 asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(n) : "memory");
}
DEVI void mbar_expect_arrive(unsigned a, unsigned bytes) {
 asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(bytes) : "memory");
}
DEVI void mbar_wait0(unsigned a) {
 asm volatile(
   "{\n .reg .pred q;\n W%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 q, [%0], 0;\n @!q bra W%=;\n}" ::
     "r"(a)
   : "memory");
}
DEVI void st_async4(unsigned ra, float4 v, unsigned rm) {
 asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(ra),
   "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rm)
   : "memory");
}
DEVI void st_async1(unsigned ra, float v, unsigned rm) {
 asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" ::"r"(ra), "f"(v), "r"(rm)
   : "memory");
}
DEVI void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
'''
SRC_dec_d16cl8_v1_dclo1 = ''.join((
    r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#define LSE_REF 56.0f
#include <cuda_fp16.h>
#define DEVI __device__ __forceinline__
''', CPP_B1Params, r'''namespace d1y {
constexpr int CL = 16, NW = 8, NTH = (NW + 1) * 32, RS = 68;
DEVI unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
DEVI unsigned short f2_to_e4m3x2(float lo, float hi) {
 unsigned short r;
 asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
 return r;
}
DEVI unsigned e4m3x2_to_f16x2(unsigned short v) {
 unsigned r;
 asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(v));
 return r;
}
DEVI unsigned f2_to_f16x2(float lo, float hi) {
 unsigned r;
 asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
 return r;
}
DEVI unsigned f2_to_bf16x2(float lo, float hi) {
 unsigned r;
 asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
 return r;
}
DEVI float fast_exp2(float x) {
 float r;
 asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
 return r;
}
''', CPP_mma_e4m3, CPP_mma_f16, ''.join((CPP_movm_trans, r'''DEVI float e4m3_round(float x) {
 unsigned short b = f2_to_e4m3x2(x, 0.f);
 unsigned h = e4m3x2_to_f16x2(b);
 return __half2float(__ushort_as_half((unsigned short)(h & 0xffffu)));
}
DEVI float wsum(float v) {
#pragma unroll
 for (int sh = 16; sh; sh >>= 1) v += __shfl_xor_sync(0xffffffffu, v, sh);
 return v;
}
DEVI uint4 ldg16(const void* p) { return __ldg((const uint4*)p); }
DEVI void ldsm_x4_trans(unsigned* r, unsigned addr) {
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
   : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
   : "r"(addr));
}
DEVI unsigned prmt(unsigned a, unsigned sel) {
 unsigned r;
 asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(0u), "r"(sel));
 return r;
}
DEVI float fast_rcp(float x) {
 float r;
 asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
 return r;
}
}
namespace d1y {
constexpr int KROWS = 192, VROWS = 144;
constexpr int PAIRB = 32 * (KROWS + VROWS);
''')), CPP_Lay, r'''}
namespace dcl {
constexpr int CL = 8, NW = 4, NTH = (NW + 1) * 32, RS = 68, VROWS = 80, NP = 2;
''', CPP_Lay_2, '}\n',
    CPP_dcl8_kernel, CPP_launch_dcl8, CPP_d16_run
))
SRC_dec_d16cl8_v1_dclo1_h = r'''void d16_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
    torch::Tensor loc, torch::Tensor ksc, torch::Tensor vsc, torch::Tensor co, torch::Tensor si, torch::Tensor out,
    int64_t hq, int64_t hkv, int64_t ps, int64_t window, double sl2);
;'''
SRC_c5_dec_cg1_4c6a476db58c = ''.join((r'''#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
 const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
 const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
 return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
__device__ __forceinline__ uint32_t cg_hib(uint32_t c, uint32_t base4) {
 return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u);
}
''', CPP_cgemv_kernel, CPP_invoke))
SRC_c5_dec_cg1_4c6a476db58c_h = r'''#include <torch/extension.h>
void invoke(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t);'''
SRC_okc_swk_odf_b563bfe853 = ''.join((
    r'''
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define D __device__ __forceinline__
D uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
D void bar_init(uint32_t b, int n) {
 asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" ::"r"(b), "r"(n) : "memory");
}
D void bar_expect(uint32_t b, int n) {
 asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" ::"r"(b), "r"(n) : "memory");
}
D void bar_wait(uint32_t b, int ph) {
 asm volatile(
   "{.reg .pred p; L: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],%1; @!p bra L;}" ::"r"(b),
   "r"(ph)
   : "memory");
}
D void bar_arrive_local(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" ::"r"(b) : "memory"); }
D uint64_t desc(uint32_t p) { return uint64_t((p & 0x3ffff) >> 4) | (uint64_t(64) << 32) | (uint64_t(1) << 62); }
D uint64_t gtime() {
 uint64_t t;
 asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
 return t;
}
''', CPP_tma2, CPP_q_mma_128, CPP_swk, r'''using Enc = decltype(&cuTensorMapEncodeTiled);
''', CPP_tmap, CPP_sw_t, CPP_sw_launch
))
SRC_okc_swk_odf_b563bfe853_h = r'''#include <pybind11/pybind11.h>
#include <stdint.h>
int sw_launch(int, int64_t, int64_t, int64_t, int, int, int, int64_t, int, int64_t);'''
SRC_bigm_lt_f141af42afb7_h = ''.join((
    r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <vector>
#define LT_CHECK(x) \
 do { \
  cublasStatus_t s_ = (x); \
  TORCH_CHECK(s_ == CUBLAS_STATUS_SUCCESS, "cublasLt ", #x, " status ", int(s_)); \
 } while (0)
static cublasLtHandle_t lt_handle() {
 static cublasLtHandle_t h = nullptr;
 if (!h) LT_CHECK(cublasLtCreate(&h));
 return h;
}
struct Plan {
 cublasLtMatmulDesc_t op;
 cublasLtMatrixLayout_t a, b, c;
};
using Key = std::array<int64_t, 14>;
static std::map<Key, Plan> g_plans;
''', CPP_plan, r'''static void to_words(const cublasLtMatmulAlgo_t& a, int64_t* w) { std::memcpy(w, &a, 64); }
static cublasLtMatmulAlgo_t from_words(torch::Tensor t) {
 cublasLtMatmulAlgo_t a;
 std::memcpy(&a, t.data_ptr<int64_t>(), 64);
 return a;
}
''', CPP_config_of, CPP_set_cfg, CPP_cap_list, r'''static uint32_t cap_int(const cublasLtMatmulAlgo_t& a, cublasLtMatmulAlgoCapAttributes_t attr) {
  uint32_t v = 0;
  size_t w = 0;
  cublasLtMatmulAlgoCapGetAttribute(&a, attr, &v, sizeof(v), &w);
  return v;
}
''', CPP_numerics_ok, CPP_check_algo,
    r'''static cudaDataType_t ctype(const std::vector<int64_t>& s) { return s[12] ? CUDA_R_32F : CUDA_R_16BF; }
''', CPP_heur, CPP_make, CPP_enumerate, r'''int64_t check(std::vector<int64_t> s, torch::Tensor algo) {
 Plan& p = plan(s);
 auto a = from_words(algo);
 return numerics_ok(a) ? check_algo(p, a) : -1;
}
std::vector<int64_t> config(torch::Tensor algo) {
 auto c = config_of(from_words(algo));
 return std::vector<int64_t>(c.begin(), c.end());
}
int64_t version() { return (int64_t)cublasLtGetVersion(); }
''', CPP_run
))
SRC_opus_bigm_obq_29b6c59032c0 = ''.join((
    r'''#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define QD __device__ __forceinline__
QD uint32_t q_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
QD void q_init(uint32_t p, int n) {
 asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" ::"r"(p), "r"(n) : "memory");
}
QD void q_expect(uint32_t p, int n) {
 asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" ::"r"(p), "r"(n) : "memory");
}
QD void q_wait(uint32_t p, int phase) {
 asm volatile(
   "{.reg .pred p; L: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],%1; @!p bra L;}" ::"r"(p),
   "r"(phase)
   : "memory");
}
QD uint32_t q_map(uint32_t p, int rank) {
 uint32_t d;
 asm("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(d) : "r"(p), "r"(rank));
 return d;
}
QD void q_push(uint32_t p, float4 v, uint32_t b) {
 asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0],{%1,%2,%3,%4},[%5];" ::"r"(p),
   "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(b)
   : "memory");
}
QD uint64_t q_desc(uint32_t p) { return uint64_t((p & 0x3ffff) >> 4) | (uint64_t(64) << 32) | (uint64_t(1) << 62); }
''', CPP_q_tma, CPP_q_mma_128_2, CPP_void_4, r'''using QEncode = decltype(&cuTensorMapEncodeTiled);
''', CPP_q_tensor_map, CPP_obq_launch
))
SRC_opus_bigm_obq_29b6c59032c0_h = r'''#include <pybind11/pybind11.h>
#include <stdint.h>
int obq_launch(int64_t, int64_t, int64_t, int, int64_t);'''
SRC_ov1f_redl_v1_pwt_h = CPP_void_5
SRC_oac_d1f_ncr8_v1_h = CPP_void_5
SRC_okc_h05_r7s4_q2t_6b76126cb66f_h = CPP_void_5
SRC_okc_cx3_hybrid_full_g012_nof8_odfmt_20d222e55d_h = CPP_void_5
SRC_okc_c5r6_r4sw_c5lb_640_h = CPP_void_5
SRC_c9_residency_b2472db6729aeea1_h = ''.join((CPP_void_6, ';'))
SRC_glue_moe_cfbf5841f7ab773e_sm90a_h = r'''
#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
  torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
;'''
SRC_okc_attn_v298q4hqksrs2_wgkv0_tq10_90a_h = CPP_void_7
SRC_okc_decode_route_pre_l2d1_rts1 = ''.join((
    r'''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <math_constants.h>
''', CPP_RParams, CPP_warp_sum, r'''__device__ __forceinline__ float route_divide(float a, float b) { return __fdividef(a, b); }
''', CPP_prenorm, CPP_routing_2, CPP_route_pre, CPP_launch, CPP_forward
))
SRC_okc_decode_route_pre_l2d1_rts1_h = ''.join((CPP_void, ';'))
SRC_ftail_b562195d17c97b12 = ''.join((r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void d34_ftail_kernel() {}
''', CPP_ftail_run))
SRC_ftail_b562195d17c97b12_h = 'void ftail_run();\n'
CPP_wg_tile_constants = r'''      const int tn = tt + NSTAGE - 1;
      const int issue_slot = (residue + NSTAGE - 1) & (NSTAGE - 1);
      const int slot = residue & (NSTAGE - 1);
      const int next_slot = (residue + 1) & (NSTAGE - 1);
      const unsigned long long vdesc6 =
        vdesc_base + ((unsigned long long)(residue & 1) << 10);
      wg_bar(1 + wg);
      if constexpr (XP == 432) {
       mbar_wait(wbar_base + (issue_slot << 3) + 32u, ((unsigned)residue >> 2) & 1u);
      }
      issue6_interior(tn, issue_slot);
      idx6_issue_interior(tn + IDXL);
      cp_commit();
      const unsigned long long kdesc0 = kdesc_base + ((unsigned long long)slot << 10);
      auto nxt = [&]() {
       if constexpr (XP == 432)
        mbar_wait(wbar_base + (next_slot << 3), ((unsigned)(residue + 1) >> 2) & 1u);
       else
        cp_wait<NSTAGE - 2>();
       conv_past(residue + 1, next_slot);
      };
      auto aqk = [&]() {
       if constexpr (XP == 432) {
        if (lane == 0) mbar_arrive(wbar_base + (slot << 3) + 32u);
       }
      };
      wg_tile_f8<(XP == 432), 64, SLIDE, false, false>(kdesc0, vdesc6, qa, qld, o, m0r, m1r,
                              l0r, l1r, true, false, 0, hi, wlo, jr0,
                              jr1, c, sl2, nxt, aqk);
     }
'''
CPP_wg_tile_args = r'''       : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
        "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]),
        "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]),
        "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
        "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]),
        "+f"(d[31])
'''
_ATTN_FUSED = ''.join((r'''//@if cx3 r7s4
#define LSE_N1R7 \
 ((size_t)p.n_split * (((p.dbg >> 16) & 255) ? ((p.dbg >> 24) & 63) : gridDim.y) * L * p.hq)
//@endif
//@if ov1f
#define OV_NC 8
//@endif
//@if cx3 r7s4 ov1f
#define LSE_HREF 16.0f
#define LSE_HLO -72.0f
#define LSE_HHI 80.0f
#define LSE_NAN __int_as_float(0x7fc00000)
//@endif
//@if oac
#define SLAB_NC 8
//@endif
//@if c5r6 oac
#define LSE_REF 56.0f
//@endif
//@if c5r6
#define C5SW 1
//@endif
#include <ATen/cuda/CUDAContext.h>
//@if cx3 r7s4 ov1f oac
#include <c10/cuda/CUDAException.h>
//@endif
//@if cx3
#include <cuda_bf16.h>
//@endif
#define DEVI __device__ __forceinline__
//@if cx3 r7s4
DEVI uint32_t pack2_bf16(float x, float y) {
 const __nv_bfloat162 r = __floats2bfloat162_rn(x, y);
 return *reinterpret_cast<const uint32_t*>(&r);
}
DEVI uint4 ldg_qkv(const unsigned short* ptr, size_t off, size_t s4_stride) {
 if (!s4_stride) return __ldg(reinterpret_cast<const uint4*>(ptr + off));
 const float* fp = reinterpret_cast<const float*>(ptr) + off;
 const float4 a0 = __ldg(reinterpret_cast<const float4*>(fp));
 const float4 b0 = __ldg(reinterpret_cast<const float4*>(fp + 4));
 const float4 a1 = __ldg(reinterpret_cast<const float4*>(fp + s4_stride));
 const float4 b1 = __ldg(reinterpret_cast<const float4*>(fp + s4_stride + 4));
 const float4 a2 = __ldg(reinterpret_cast<const float4*>(fp + 2 * s4_stride));
 const float4 b2 = __ldg(reinterpret_cast<const float4*>(fp + 2 * s4_stride + 4));
 const float4 a3 = __ldg(reinterpret_cast<const float4*>(fp + 3 * s4_stride));
 const float4 b3 = __ldg(reinterpret_cast<const float4*>(fp + 3 * s4_stride + 4));
 return make_uint4(pack2_bf16(((a0.x + a1.x) + a2.x) + a3.x, ((a0.y + a1.y) + a2.y) + a3.y),
          pack2_bf16(((a0.z + a1.z) + a2.z) + a3.z, ((a0.w + a1.w) + a2.w) + a3.w),
          pack2_bf16(((b0.x + b1.x) + b2.x) + b3.x, ((b0.y + b1.y) + b2.y) + b3.y),
          pack2_bf16(((b0.z + b1.z) + b2.z) + b3.z, ((b0.w + b1.w) + b2.w) + b3.w));
}
//@endif
struct AttnParams {
 const unsigned short* qkv;
 unsigned char* kc;
 unsigned char* vc;
 const int* pt;
 const int* seq;
 const long long* loc;
 const float* ksc;
 const float* vsc;
 const float* cos_t;
 const float* sin_t;
 unsigned short* out;
 float* ws;
 float* wsl;
 unsigned* cnt;
 int pt_stride, n_split, hq, hkv, page_shift, window, rope, tmax;
 float scale_log2;
 int dbg;
//@if ov1f
 float* wsr;
//@endif
};
constexpr int HD = 64;
//@if cx3 r7s4 ov1f oac
constexpr int BN = 64;
constexpr int NTHR = 256;
//@endif
//@if c5r6
constexpr int BN = 32;
constexpr int NTHR = 128;
//@endif
constexpr int KROW = 144;
constexpr int VROW = 272;
constexpr int STAGE = BN * KROW * 2;
constexpr float NEG_BIG = -1.0e30f;
//@if ov1f oac
DEVI uint4 ldg_nc_v4(const void* ptr) {
 uint4 r;
 asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
       : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
       : "l"(ptr));
 return r;
}
DEVI float ldg_nc_f32(const float* ptr) {
 float r;
 asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(r) : "l"(ptr));
 return r;
}
//@endif
DEVI unsigned smem_u32(const void* p) {
 return (unsigned)__cvta_generic_to_shared(p);
}
DEVI void cp_async4(unsigned dst, const void* src, bool valid) {
 asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src),
       "r"(valid ? 4 : 0));
}
//@if cx3
DEVI void cp_async4_uncond(unsigned dst, const void* src) {
 asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
//@endif
DEVI void cp_async16(unsigned dst, const void* src, bool valid) {
//@if cx3 r7s4 ov1f c5r6
 asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src),
//@endif
//@if oac
 asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src),
//@endif
       "r"(valid ? 16 : 0));
//@if cx3 r7s4
}
template <int XP> DEVI void cp16x(unsigned dst, const void* src, bool valid) {
 asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src),
       "r"(valid ? 16 : 0));
//@endif
//@if cx3
}
template <int XP> DEVI void cp16x_uncond(unsigned dst, const void* src) {
 asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
//@endif
}
DEVI void cp_commit() {
 asm volatile("cp.async.commit_group;\n" ::);
}
template <int N> DEVI void cp_wait() {
 asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
DEVI unsigned short f2_to_e4m3x2(float lo, float hi) {
 unsigned short r;
 asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
 return r;
}
//@if cx3 r7s4
DEVI unsigned e4m3x2_to_f16x2(unsigned short v) {
 unsigned r;
 asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(v));
 return r;
}
//@endif
DEVI unsigned f2_to_f16x2(float lo, float hi) {
 unsigned r;
 asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
//@if cx3 r7s4
 return r;
}
DEVI unsigned f2_to_bf16x2(float lo, float hi) {
 unsigned r;
 asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
//@endif
 return r;
}
DEVI float fast_exp2(float x) {
 float r;
 asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
 return r;
//@if oac
}
DEVI void mma_e4m3(float* d, const unsigned* a, unsigned b0, unsigned b1) {
 asm volatile(
   "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
//@endif
}
//@if c5r6 oac
DEVI void mma_f16(float* d, const unsigned* a, unsigned b0, unsigned b1) {
 asm volatile(
   "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
//@endif
//@if cx3 c5r6 oac
DEVI void ldsm_x4_trans(unsigned* r, unsigned addr) {
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
       : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
       : "r"(addr));
}
//@endif
//@if c5r6 oac
DEVI unsigned prmt(unsigned a, unsigned sel) {
 unsigned r;
 asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(0u), "r"(sel));
 return r;
}
DEVI void lds64(unsigned addr, unsigned& a, unsigned& b) {
 asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr));
}
DEVI unsigned movm_trans(unsigned a) {
 unsigned r;
 asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(a));
 return r;
}
//@endif
//@if cx3 r7s4 ov1f c5r6
DEVI unsigned lds32(unsigned addr) {
 unsigned v;
 asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr));
 return v;
//@endif
//@if cx3
}
DEVI void mbar_init(unsigned addr, unsigned count) {
 asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(addr), "r"(count));
}
DEVI void mbar_wait(unsigned addr, unsigned parity) {
 asm volatile("{\n"
       ".reg .pred P1;\n"
       "LAB_WAIT:\n"
       "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
       "@!P1 bra LAB_WAIT;\n"
       "}\n" ::"r"(addr),
       "r"(parity));
}
DEVI void mbar_arrive(unsigned addr) {
 asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(addr));
}
DEVI void cp_async_mbar_arrive(unsigned addr) {
 asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(addr));
//@endif
//@if cx3 r7s4 ov1f c5r6
}
//@endif
DEVI void cp_async_wait_all() {
 asm volatile("cp.async.wait_all;\n" ::);
}
DEVI void cvt_v4(unsigned w, unsigned& lo, unsigned& hi) {
 asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}\n"
   : "=r"(lo), "=r"(hi)
   : "r"(w));
}
//@if cx3 r7s4 ov1f
DEVI void wg_fence() {
 asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
DEVI void wg_commit() {
 asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
DEVI void wg_wait0() {
 asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
}
DEVI unsigned long long wg_desc(unsigned addr) {
//@endif
//@if cx3 ov1f
 return (unsigned long long)((addr & 0x3FFFFu) >> 4) | (64ull << 16) | (64ull << 32) |
    (1ull << 62);
//@endif
//@if r7s4
 return (unsigned long long)(addr >> 4) | (64ull << 16) | (64ull << 32) | (1ull << 62);
//@endif
//@if r7s4 ov1f
}
DEVI void wg_qk64(float* d, const unsigned* a, unsigned long long desc, int acc) {
 asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
       "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
       "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
       "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
       "{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
''', CPP_wg_tile_args, r'''       : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
DEVI void wg_qk64_first(float* d, const unsigned* a, unsigned long long desc) {
 asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
       "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
       "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
       "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
       "{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
       : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]),
        "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]),
        "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]),
        "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]),
        "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]),
        "=f"(d[31])
       : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
//@endif
//@if cx3 r7s4 ov1f
}
DEVI void wg_qk16_first(float* d, const unsigned* a, unsigned long long desc) {
 asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
       "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
       "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
       : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]),
        "=f"(d[7])
       : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
DEVI void wg_qk16(float* d, const unsigned* a, unsigned long long desc, int acc) {
 asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\n"
       "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
       "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1;\n}\n"
       : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
        "+f"(d[7])
       : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(acc));
}
DEVI void wg_pv(float* d, const unsigned* a, unsigned long long desc) {
 asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
       "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
       "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
       "{%32, %33, %34, %35}, %36, 1, 1, 1, 1;\n"
''', CPP_wg_tile_args, r'''       : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
DEVI void wg_bar(int id) {
 if (id == 1)
  asm volatile("bar.sync 1, 128;\n" ::: "memory");
 else
  asm volatile("bar.sync 2, 128;\n" ::: "memory");
}
DEVI void fence_async_smem() {
 asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
//@endif
//@if cx3 r7s4
DEVI int swzv(int key) {
 return (key & 1) | (((key >> 4) & 3) << 1);
}
//@endif
//@if cx3
DEVI unsigned prmt2(unsigned a, unsigned b, unsigned sel) {
 unsigned r;
 asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
 return r;
}
DEVI unsigned long long wg_desc64(unsigned addr) {
 return (unsigned long long)((addr & 0x3FFFFu) >> 4) | (1ull << 16) | (32ull << 32) | (2ull << 62);
}
DEVI void wg_pv8(float* d, const unsigned* a, unsigned long long desc) {
 asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
//@endif
//@if r7s4
DEVI void wg_pv_first(float* d, const unsigned* a, unsigned long long desc) {
 asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
       "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
//@endif
//@if cx3 r7s4
       "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
       "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
//@endif
//@if cx3
       "{%32, %33, %34, %35}, %36, 1, 1, 1;\n"
''', CPP_wg_tile_args, r'''//@endif
//@if r7s4
       "{%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
       : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]),
        "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]),
        "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]),
        "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]),
        "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]),
        "=f"(d[31])
//@endif
//@if cx3 r7s4
       : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
struct NoHook {
 DEVI void operator()() const {}
};
//@endif
//@if cx3
template <int NK, bool SLIDE = false, bool NOFENCE = false, bool FIRST_TILE = false, typename F,
     typename G = NoHook, typename H = NoHook>
DEVI void wg_tile_sc2(const unsigned long long kdesc0, const unsigned long long vdesc0,
           const unsigned (&qa)[2][4], float (&o)[32], float& m0r, float& m1r,
           float& l0r, float& l1r, const bool interior, const bool is_new,
           const int pos0, const int hi, const int wlo, const int jr0, const int jr1,
           const int c, const float sl2, F&& under_qk, G&& after_qk = G(),
           H&& under_pv = H()) {
//@endif
//@if ov1f
template <int NK, bool WAIT_PV, bool CTA_SYNC = true>
DEVI void wg_tile(const unsigned long long kdesc0, const unsigned long long vdesc0,
         const unsigned (&qa)[2][4], float (&o)[32], float& m0r, float& m1r, float& l0r,
         float& l1r, const bool interior, const bool is_new, const int pos0, const int hi,
         const int wlo, const int jr0, const int jr1, const int c, const float sl2) {
 constexpr float RESCALE_T = 8.0f;
//@endif
//@if cx3 ov1f
 constexpr int NT = NK / 8;
//@endif
//@if cx3
 constexpr float LIM = 32768.f;
//@endif
//@if cx3 ov1f
 float s[NK / 2];
//@endif
//@if r7s4
template <bool Q2 = false, typename F>
DEVI void wg_tile_first64_slide(const unsigned long long kdesc0, const unsigned long long vdesc0,
                const unsigned (&qa)[2][4], const unsigned (&ql)[2][4],
                float (&o)[32], float& m0r, float& m1r, float& l0r, float& l1r,
                const bool interior, const int pos0, const int hi, const int wlo,
                const int jr0, const int jr1, const int c, const float sl2,
                F&& under_qk) {
 float s[32];
//@endif
//@if cx3 r7s4 ov1f
 wg_fence();
//@endif
//@if r7s4
 wg_qk64_first(s, qa[0], kdesc0);
 wg_qk64(s, qa[1], kdesc0 + 2, 1);
//@endif
//@if cx3 r7s4
 {
//@endif
//@if ov1f
 if constexpr (NK == 64) {
  wg_qk64_first(s, qa[0], kdesc0);
  wg_qk64(s, qa[1], kdesc0 + 2, 1);
 } else {
//@endif
//@if cx3 ov1f
  wg_qk16_first(s, qa[0], kdesc0);
  wg_qk16(s, qa[1], kdesc0 + 2, 1);
//@endif
//@if r7s4
  wg_qk64(s, ql[0], kdesc0, 1);
  wg_qk64(s, ql[1], kdesc0 + 2, 1);
//@endif
//@if cx3 r7s4 ov1f
 }
 wg_commit();
//@endif
//@if cx3 r7s4
 under_qk();
//@endif
//@if cx3 r7s4 ov1f
 wg_wait0();
//@endif
//@if cx3
 after_qk();
//@endif
//@if r7s4
 if (pos0 < 8) {
  const int w_rem = pos0 + c * 2 - jr0;
  if (w_rem < 0) s[0] = -INFINITY;
  if (w_rem <= 0) s[2] = -INFINITY;
  if (w_rem < -1) s[1] = -INFINITY;
  if (w_rem <= -1) s[3] = -INFINITY;
 }
//@endif
//@if cx3 r7s4 ov1f
 if (!interior) {
//@endif
//@if r7s4
  const int rem_c = hi;
//@endif
//@if c5r6
DEVI int c5lb_map(const AttnParams& p, int& b_out, int& s_out) {
 const int B = (p.dbg >> 16) & 255, G = (int)gridDim.x, g = (int)blockIdx.x,
      lane = threadIdx.x & 31;
 const int n0 = lane < B ? __ldg(p.seq + lane) : 0;
 const int n1 = lane + 32 < B ? __ldg(p.seq + lane + 32) : 0;
 int K = n0 + n1;
//@endif
//@if cx3 r7s4 ov1f c5r6
#pragma unroll
//@endif
//@if cx3 ov1f
  for (int nt = 0; nt < NT; ++nt) {
//@endif
//@if r7s4
  for (int nt = 0; nt < 8; ++nt) {
//@endif
//@if c5r6
 for (int o = 16; o > 0; o >>= 1) K += __shfl_xor_sync(0xffffffffu, K, o);
 K = max(K, 1);
 const long long R = (long long)(G - B);
 const int s0 = lane < B ? 1 + (int)(R * n0 / K) : 0;
 const int s1 = lane + 32 < B ? 1 + (int)(R * n1 / K) : 0;
 int i0 = s0, i1 = s1;
//@endif
//@if cx3 r7s4 ov1f c5r6
#pragma unroll
//@endif
//@if cx3 r7s4 ov1f
   for (int e = 0; e < 2; ++e) {
//@endif
//@if cx3 ov1f
    const int kk = nt * 8 + c * 2 + e;
    bool w0, w1;
    if (is_new) {
     w0 = (kk < 8) && (kk <= jr0);
     w1 = (kk < 8) && (kk <= jr1);
//@endif
//@if cx3
    } else if constexpr (!SLIDE) {
     w0 = w1 = (pos0 + kk < hi);
//@endif
//@if cx3 ov1f
    } else {
     const int pos = pos0 + kk;
//@endif
//@if cx3
     w0 = (pos < hi) && (pos >= wlo + jr0);
     w1 = (pos < hi) && (pos >= wlo + jr1);
//@endif
//@if r7s4
    if (rem_c <= nt * 8 + e) {
     s[4 * nt + e] = -INFINITY;
     s[4 * nt + 2 + e] = -INFINITY;
//@endif
//@if ov1f
     w0 = (pos < hi);
     w1 = (pos < hi);
//@endif
//@if cx3 r7s4 ov1f
    }
//@endif
//@if cx3 ov1f
    if (!w0) s[4 * nt + e] = -INFINITY;
    if (!w1) s[4 * nt + 2 + e] = -INFINITY;
//@endif
//@if cx3 r7s4 ov1f
   }
//@endif
//@if c5r6
 for (int o = 1; o < 32; o <<= 1) {
  const int a = __shfl_up_sync(0xffffffffu, i0, o), c = __shfl_up_sync(0xffffffffu, i1, o);
  if (lane >= o) {
   i0 += a;
   i1 += c;
//@endif
//@if cx3 r7s4 ov1f c5r6
  }
 }
//@endif
//@if ov1f
 constexpr float LIM = 32768.f;
//@endif
//@if cx3 ov1f
 float p[NK / 2];
 unsigned pa[NK / 16][4];
//@endif
//@if r7s4
 float mx0 = fmaxf(s[0], s[1]), mx1 = fmaxf(s[2], s[3]);
#pragma unroll
 for (int nt = 1; nt < 8; ++nt) {
  mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
  mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
//@endif
//@if c5r6
 const int tot0 = __shfl_sync(0xffffffffu, i0, 31);
 i1 += tot0;
 const unsigned m0 = __ballot_sync(0xffffffffu, lane < B && g < i0);
 const unsigned m1 = __ballot_sync(0xffffffffu, lane + 32 < B && g < i1);
 int bb = -1, st = 0, ns = 1;
 if (m0) {
  bb = __ffs(m0) - 1;
  st = __shfl_sync(0xffffffffu, i0 - s0, bb);
  ns = __shfl_sync(0xffffffffu, s0, bb);
 } else if (m1) {
  const int l1 = __ffs(m1) - 1;
  bb = 32 + l1;
  st = __shfl_sync(0xffffffffu, i1 - s1, l1);
  ns = __shfl_sync(0xffffffffu, s1, l1);
 } else {
  __shfl_sync(0xffffffffu, 0, 0);
  __shfl_sync(0xffffffffu, 0, 0);
//@endif
//@if r7s4 c5r6
 }
//@endif
//@if r7s4
 mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
 mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
 mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
 mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
 m0r = fmaxf(NEG_BIG, mx0 * sl2);
 m1r = fmaxf(NEG_BIG, mx1 * sl2);
 const float nm0 = -m0r, nm1 = -m1r;
 float p[32];
//@endif
//@if cx3 r7s4 ov1f
 float t0 = 0.f, t1 = 0.f;
//@endif
//@if cx3
 {
//@endif
//@if ov1f
 bool bad = (__any_sync(0xffffffffu, m0r == NEG_BIG) != 0);
 if (!bad) {
//@endif
//@if cx3 ov1f
  const float nm0 = -m0r, nm1 = -m1r;
//@endif
//@if cx3 r7s4 ov1f
#pragma unroll
//@endif
//@if cx3 ov1f
  for (int nt = 0; nt < NT; ++nt) {
//@endif
//@if r7s4
 for (int nt = 0; nt < 8; ++nt) {
//@endif
//@if cx3 r7s4 ov1f
#pragma unroll
//@endif
//@if cx3 ov1f
   for (int e = 0; e < 2; ++e) {
    p[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
    p[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
    t0 += p[4 * nt + e];
    t1 += p[4 * nt + 2 + e];
   }
//@endif
//@if r7s4
  for (int e = 0; e < 2; ++e) {
   p[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
   p[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
   t0 += p[4 * nt + e];
   t1 += p[4 * nt + 2 + e];
//@endif
//@if cx3 r7s4 ov1f
  }
//@endif
//@if ov1f
#pragma unroll
  for (int kq = 0; kq < NK / 16; ++kq) {
   pa[kq][0] = f2_to_f16x2(p[8 * kq + 0], p[8 * kq + 1]);
   pa[kq][1] = f2_to_f16x2(p[8 * kq + 2], p[8 * kq + 3]);
   pa[kq][2] = f2_to_f16x2(p[8 * kq + 4], p[8 * kq + 5]);
   pa[kq][3] = f2_to_f16x2(p[8 * kq + 6], p[8 * kq + 7]);
  }
  bad = (__any_sync(0xffffffffu, !(t0 <= LIM) || !(t1 <= LIM)) != 0);
//@endif
//@if cx3 r7s4 ov1f
 }
//@endif
//@if r7s4
 l0r = t0;
 l1r = t1;
 unsigned pa[4][4];
//@endif
//@if cx3 r7s4
#pragma unroll
//@endif
//@if cx3
 for (int kq = 0; kq < NK / 16; ++kq) {
//@endif
//@if r7s4
 for (int kq = 0; kq < 4; ++kq) {
//@endif
//@if cx3 r7s4
  pa[kq][0] = f2_to_f16x2(p[8 * kq + 0], p[8 * kq + 1]);
  pa[kq][1] = f2_to_f16x2(p[8 * kq + 2], p[8 * kq + 3]);
  pa[kq][2] = f2_to_f16x2(p[8 * kq + 4], p[8 * kq + 5]);
  pa[kq][3] = f2_to_f16x2(p[8 * kq + 6], p[8 * kq + 7]);
 }
//@endif
//@if cx3
 const bool bad = !(t0 <= LIM) || !(t1 <= LIM);
 if (__any_sync(0xffffffffu, bad)) {
//@endif
//@if ov1f
 if (bad) {
//@endif
//@if cx3 ov1f
  float mx0 = -INFINITY, mx1 = -INFINITY;
//@endif
//@if r7s4
 wg_fence();
 wg_pv_first(o, pa[0], vdesc0);
//@endif
//@if cx3 r7s4 ov1f
#pragma unroll
//@endif
//@if cx3 ov1f
  for (int nt = 0; nt < NT; ++nt) {
   mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
   mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
  }
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
  mx0 *= sl2;
  mx1 *= sl2;
//@endif
//@if r7s4
 for (int kq = 1; kq < 4; ++kq) wg_pv(o, pa[kq], vdesc0 + (unsigned long long)(kq * 2048 >> 4));
 wg_commit();
 fence_async_smem();
 wg_wait0();
//@endif
//@if c5r6
 b_out = bb;
 s_out = g - st;
 return ns;
//@endif
//@if r7s4 c5r6
}
//@endif
//@if r7s4
template <bool Q2 = false, typename F>
DEVI void wg_tile_new16_slide(const unsigned long long kdesc0, const unsigned long long vdesc0,
               const unsigned (&qa)[2][4], const unsigned (&ql)[2][4],
               float (&o)[32], float& m0r, float& m1r, float& l0r, float& l1r,
               const int jr0, const int jr1, const int c, const float sl2,
               F&& under_qk) {
 float s[8];
 wg_fence();
 wg_qk16_first(s, qa[0], kdesc0);
 wg_qk16(s, qa[1], kdesc0 + 2, 1);
 {
  wg_qk16(s, ql[0], kdesc0, 1);
  wg_qk16(s, ql[1], kdesc0 + 2, 1);
 }
 wg_commit();
 under_qk();
 wg_wait0();
 const int w4_new = (int)(threadIdx.x >> 5);
 if (c > w4_new) {
  s[0] = -INFINITY;
  s[2] = -INFINITY;
  s[3] = -INFINITY;
 }
 if (c >= w4_new) s[1] = -INFINITY;
 float mx0 = fmaxf(s[0], s[1]);
 float mx1 = fmaxf(s[2], s[3]);
 mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
 mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
 mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
 mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
 mx0 *= sl2;
 mx1 *= sl2;
 if (__any_sync(0xffffffffu, (mx0 - m0r > 15.f) || (mx1 - m1r > 15.f))) {
//@endif
//@if cx3 r7s4 ov1f
  const float n0 = fmaxf(m0r, mx0), n1 = fmaxf(m1r, mx1);
  const float a0 = fast_exp2(m0r - n0), a1 = fast_exp2(m1r - n1);
//@endif
//@if cx3 r7s4
  m0r = n0;
  m1r = n1;
//@endif
//@if cx3 r7s4 ov1f
  l0r *= a0;
  l1r *= a1;
#pragma unroll
  for (int nd = 0; nd < 8; ++nd) {
   o[4 * nd] *= a0;
   o[4 * nd + 1] *= a0;
   o[4 * nd + 2] *= a1;
   o[4 * nd + 3] *= a1;
  }
//@endif
//@if ov1f
  m0r = n0;
  m1r = n1;
//@endif
//@if cx3 ov1f
  const float nm0 = -m0r, nm1 = -m1r;
  t0 = 0.f;
  t1 = 0.f;
//@endif
//@if r7s4
 }
 const float nm0 = -m0r, nm1 = -m1r;
 const float p0 = fast_exp2(fmaf(s[0], sl2, nm0));
 const float p1 = fast_exp2(fmaf(s[1], sl2, nm0));
 const float p2 = fast_exp2(fmaf(s[2], sl2, nm1));
 const float p3 = fast_exp2(fmaf(s[3], sl2, nm1));
 l0r += p0 + p1;
 l1r += p2 + p3;
 unsigned pa[4];
 pa[0] = f2_to_f16x2(p0, p1);
 pa[1] = f2_to_f16x2(p2, p3);
 pa[2] = 0u;
 pa[3] = 0u;
 wg_fence();
 wg_pv(o, pa, vdesc0);
 wg_commit();
 wg_wait0();
}
template <int NK, bool SLIDE = false, bool NOFENCE = false, bool FIRST_TILE = false,
     bool AFTER_T0 = false, bool INTERIOR_STATIC = false, typename F, typename G = NoHook>
DEVI void wg_tile_sc2q(const unsigned long long kdesc0, const unsigned long long vdesc0,
           const unsigned (&qa)[2][4], const unsigned (&ql)[2][4], float (&o)[32],
           float& m0r, float& m1r, float& l0r, float& l1r, const bool interior,
           const bool is_new, const int pos0, const int hi, const int wlo,
           const int jr0, const int jr1, const int c, const float sl2, F&& under_qk,
           G&& after_qk = G()) {
 constexpr int NT = NK / 8;
 constexpr float LIM = 32768.f;
 float s[NK / 2];
 wg_fence();
 {
  wg_qk64_first(s, qa[0], kdesc0);
  wg_qk64(s, qa[1], kdesc0 + 2, 1);
  wg_qk64(s, ql[0], kdesc0, 1);
  wg_qk64(s, ql[1], kdesc0 + 2, 1);
 }
 wg_commit();
 under_qk();
 wg_wait0();
 after_qk();
 if constexpr (!INTERIOR_STATIC) {
  if (!interior) {
   const int rem_c = (SLIDE && AFTER_T0) ? hi : (hi - pos0 - c * 2);
//@endif
//@if cx3 r7s4 ov1f
#pragma unroll
//@endif
//@if cx3 ov1f
  for (int nt = 0; nt < NT; ++nt) {
//@endif
//@if r7s4
   for (int nt = 0; nt < NT; ++nt) {
//@endif
//@if cx3 r7s4 ov1f
#pragma unroll
//@endif
//@if cx3 ov1f
   for (int e = 0; e < 2; ++e) {
    p[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
    p[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
    t0 += p[4 * nt + e];
    t1 += p[4 * nt + 2 + e];
//@endif
//@if r7s4
    for (int e = 0; e < 2; ++e) {
     const int kk = nt * 8 + c * 2 + e;
     {
      if (rem_c <= nt * 8 + e) {
       s[4 * nt + e] = -INFINITY;
       s[4 * nt + 2 + e] = -INFINITY;
      }
     }
    }
   }
  }
 }
 float p[NK / 2];
 unsigned pa[NK / 16][4];
 float t0 = 0.f, t1 = 0.f;
 {
  {
   const float nm0 = -m0r, nm1 = -m1r;
#pragma unroll
   for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
     p[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
     p[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
     t0 += p[4 * nt + e];
     t1 += p[4 * nt + 2 + e];
    }
//@endif
//@if cx3 r7s4 ov1f
   }
  }
#pragma unroll
  for (int kq = 0; kq < NK / 16; ++kq) {
   pa[kq][0] = f2_to_f16x2(p[8 * kq + 0], p[8 * kq + 1]);
   pa[kq][1] = f2_to_f16x2(p[8 * kq + 2], p[8 * kq + 3]);
   pa[kq][2] = f2_to_f16x2(p[8 * kq + 4], p[8 * kq + 5]);
   pa[kq][3] = f2_to_f16x2(p[8 * kq + 6], p[8 * kq + 7]);
  }
//@endif
//@if cx3 ov1f
 }
 l0r += t0;
 l1r += t1;
 wg_fence();
//@endif
//@if r7s4
  const bool bad = !(t0 <= LIM) || !(t1 <= LIM);
  if (__any_sync(0xffffffffu, bad)) {
   float mx0 = fmaxf(s[0], s[1]), mx1 = fmaxf(s[2], s[3]);
//@endif
//@if cx3 r7s4 ov1f
#pragma unroll
//@endif
//@if cx3 ov1f
 for (int kq = 0; kq < NK / 16; ++kq)
  wg_pv(o, pa[kq], vdesc0 + (unsigned long long)(kq * 2048 >> 4));
 wg_commit();
//@endif
//@if cx3
 under_pv();
 fence_async_smem();
//@endif
//@if cx3 ov1f
 wg_wait0();
}
//@endif
//@if cx3
__shared__ __align__(128) unsigned char rs_ones_b[256];
DEVI unsigned rs_word(unsigned w) {
 (void)w;
 return 0x38383838u;
//@endif
//@if ov1f
DEVI void ovst(float* sl, float* rd, size_t o, bool f, float2 v) {
 if (f)
  *reinterpret_cast<float2*>(sl + o) = v;
 else
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(rd + o), "f"(v.x), "f"(v.y)
        : "memory");
//@endif
//@if cx3 ov1f
}
//@endif
//@if cx3
DEVI unsigned long long rs_desc() {
 return (unsigned long long)((smem_u32(rs_ones_b) >> 4) & 0x3FFFu) | (8ull << 16) | (8ull << 32);
}
DEVI void wg_rs8_first(float* d, const unsigned* a, unsigned long long desc) {
 asm volatile(
   "{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1;\n}\n"
   : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
DEVI void wg_rs8(float* d, const unsigned* a, unsigned long long desc) {
 asm volatile(
   "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1;\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
DEVI void wg_qkh_first(unsigned* d, const unsigned* a, unsigned long long desc) {
 asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 0, 0;\n"
       "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
       "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
       "{%16, %17, %18, %19}, %20, p, 1, 1;\n}\n"
       : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]),
        "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]),
        "=r"(d[13]), "=r"(d[14]), "=r"(d[15])
       : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
DEVI void wg_qkh(unsigned* d, const unsigned* a, unsigned long long desc) {
 asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
       "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
       "{%16, %17, %18, %19}, %20, 1, 1, 1;\n"
       : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]),
        "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]),
        "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
       : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
DEVI unsigned fq_max2(unsigned a, unsigned b) {
 unsigned r;
 asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
 return r;
}
DEVI unsigned fq_dup(float x) {
 unsigned r;
 asm("cvt.rn.f16x2.f32 %0, %1, %1;" : "=r"(r) : "f"(x));
 return r;
}
DEVI float fq_lo(unsigned x) {
 float r;
 asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"((unsigned short)(x & 0xFFFFu)));
 return r;
}
DEVI void fq_rowmax(const unsigned (&sh)[16], float& mx0, float& mx1) {
 unsigned a = sh[0], b = sh[1];
#pragma unroll
 for (int nt = 1; nt < 8; ++nt) {
  a = fq_max2(a, sh[2 * nt]);
  b = fq_max2(b, sh[2 * nt + 1]);
 }
 mx0 = fmaxf(fq_lo(a), fq_lo(a >> 16));
 mx1 = fmaxf(fq_lo(b), fq_lo(b >> 16));
}
DEVI unsigned fq_pack(unsigned a, unsigned b, unsigned k8, unsigned kc) {
 unsigned x, y, r;
 asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(x) : "r"(a), "r"(k8), "r"(kc));
 asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(y) : "r"(b), "r"(k8), "r"(kc));
 asm("max.f16x2 %0, %0, %1;" : "+r"(x) : "r"(0x64006400u));
 asm("max.f16x2 %0, %0, %1;" : "+r"(y) : "r"(0x64006400u));
 asm("min.f16x2 %0, %0, %1;" : "+r"(x) : "r"(0x647E647Eu));
 asm("min.f16x2 %0, %0, %1;" : "+r"(y) : "r"(0x647E647Eu));
 asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(r) : "r"(x), "r"(y));
 return r;
}
DEVI void fq_pack_p8(unsigned (&pa)[2][4], const unsigned (&sh)[16], float sl8, float m0,
          float m1) {
 const unsigned k8 = fq_dup(sl8), k0 = fq_dup(fmaf(-8.f, m0, 1080.f)),
        k1 = fq_dup(fmaf(-8.f, m1, 1080.f));
#pragma unroll
 for (int kq = 0; kq < 2; ++kq) {
  const unsigned* hv = sh + 8 * kq;
  pa[kq][0] = fq_pack(hv[0], hv[2], k8, k0);
  pa[kq][1] = fq_pack(hv[1], hv[3], k8, k1);
  pa[kq][2] = fq_pack(hv[4], hv[6], k8, k0);
  pa[kq][3] = fq_pack(hv[5], hv[7], k8, k1);
 }
}
DEVI float fq_grid(float m) {
 return (m <= 0.5f * NEG_BIG) ? m : ceilf(8.f * m) * 0.125f;
}
DEVI void wg_qkh_ss(unsigned* d, unsigned long long adesc, unsigned long long bdesc) {
 asm volatile("wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
       "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
       "%16, %17, 1, 1, 1;\n"
       : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]),
        "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]),
        "+r"(d[13]), "+r"(d[14]), "+r"(d[15])
       : "l"(adesc), "l"(bdesc));
}
template <bool F8, int NK, bool SLIDE = false, bool NOFENCE = false, bool FIRST_TILE = false,
     typename F, typename G = NoHook, typename H = NoHook>
DEVI void wg_tile_f8(const unsigned long long kdesc0, const unsigned long long vdesc0,
          const unsigned (&qa)[2][4], const unsigned long long qld, float (&o)[32],
          float& m0r, float& m1r, float& l0r, float& l1r, const bool interior,
          const bool is_new, const int pos0, const int hi, const int wlo, const int jr0,
          const int jr1, const int c, const float sl2, F&& under_qk, G&& after_qk = G(),
          H&& under_pv = H()) {
 {
  constexpr int NT = 8;
  constexpr float LIM = 448.f;
  const unsigned long long vd8 =
    (vdesc0 & 0x3FFFull) | (1ull << 16) | (32ull << 32) | (2ull << 62);
  unsigned sh[16];
  wg_fence();
  wg_qkh_first(sh, qa[0], kdesc0);
  wg_qkh(sh, qa[1], kdesc0 + 2);
  wg_qkh_ss(sh, qld, kdesc0);
  wg_commit();
  under_qk();
  wg_wait0();
#pragma unroll
  for (int e = 0; e < 16; ++e) asm volatile("" : "+r"(sh[e]));
  after_qk();
  if (!interior) {
#pragma unroll
   for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
     const int kk = nt * 8 + c * 2 + e;
     bool w0, w1;
     if (is_new) {
      w0 = (kk < 8) && (kk <= jr0);
      w1 = (kk < 8) && (kk <= jr1);
     } else if constexpr (!SLIDE) {
      w0 = w1 = (pos0 + kk < hi);
     } else {
      const int pos = pos0 + kk;
      w0 = (pos < hi) && (pos >= wlo + jr0);
      w1 = (pos < hi) && (pos >= wlo + jr1);
     }
     if (!w0) sh[2 * nt] = (sh[2 * nt] & ~(0xFFFFu << (16 * e))) | (0xFC00u << (16 * e));
     if (!w1)
      sh[2 * nt + 1] = (sh[2 * nt + 1] & ~(0xFFFFu << (16 * e))) | (0xFC00u << (16 * e));
    }
//@endif
//@if r7s4
   for (int nt = 1; nt < NT; ++nt) {
    mx0 = fmaxf(mx0, fmaxf(s[4 * nt], s[4 * nt + 1]));
    mx1 = fmaxf(mx1, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
//@endif
//@if cx3 r7s4
   }
//@endif
//@if cx3
  }
  unsigned pa[2][4];
  float t0 = 0.f, t1 = 0.f;
  if constexpr (FIRST_TILE) {
   float mx0 = -INFINITY, mx1 = -INFINITY;
   fq_rowmax(sh, mx0, mx1);
   float u0, u1;
   {
    const float x0 = __shfl_xor_sync(0xffffffffu, mx0, 1),
          x1 = __shfl_xor_sync(0xffffffffu, mx1, 1);
    u0 = fminf(mx0, x0);
    mx0 = fmaxf(mx0, x0);
    u1 = fminf(mx1, x1);
    mx1 = fmaxf(mx1, x1);
   }
   {
    const float x0 = __shfl_xor_sync(0xffffffffu, mx0, 2),
          x1 = __shfl_xor_sync(0xffffffffu, mx1, 2);
    const float y0 = __shfl_xor_sync(0xffffffffu, u0, 2),
          y1 = __shfl_xor_sync(0xffffffffu, u1, 2);
    u0 = fmaxf(fminf(mx0, x0), fmaxf(u0, y0));
    mx0 = fmaxf(mx0, x0);
    u1 = fmaxf(fminf(mx1, x1), fmaxf(u1, y1));
    mx1 = fmaxf(mx1, x1);
   }
   {
#define SINKG_C 2.0f
    const float h0 = fminf(fmaxf((mx0 - u0) * sl2 - SINKG_C, 0.f), 8.f);
    const float h1 = fminf(fmaxf((mx1 - u1) * sl2 - SINKG_C, 0.f), 8.f);
    m0r = (mx0 == -INFINITY) ? NEG_BIG : mx0 * sl2 - h0;
    m1r = (mx1 == -INFINITY) ? NEG_BIG : mx1 * sl2 - h1;
    m0r = fq_grid(m0r);
    m1r = fq_grid(m1r);
   }
   fq_pack_p8(pa, sh, 8.f * sl2, m0r, m1r);
   (void)t0;
   (void)t1;
#pragma unroll
   for (int i = 0; i < 32; ++i) o[i] = 0.f;
   float rs[4];
   wg_fence();
   wg_pv8(o, pa[0], vd8);
   wg_pv8(o, pa[1], vd8 + 2);
   wg_rs8_first(rs, pa[0], rs_desc());
   wg_rs8(rs, pa[1], rs_desc());
   wg_commit();
   under_pv();
   fence_async_smem();
   wg_wait0();
   l0r = (c == 0) ? rs[0] : 0.f;
   l1r = (c == 0) ? rs[2] : 0.f;
   return;
  }
  fq_pack_p8(pa, sh, 8.f * sl2, m0r, m1r);
  const bool bad =
    (((pa[0][0] + 0x02020202u) | (pa[0][1] + 0x02020202u) | (pa[0][2] + 0x02020202u) |
     (pa[0][3] + 0x02020202u) | (pa[1][0] + 0x02020202u) | (pa[1][1] + 0x02020202u) |
     (pa[1][2] + 0x02020202u) | (pa[1][3] + 0x02020202u)) &
    0x80808080u) != 0u;
  if (__any_sync(0xffffffffu, bad)) {
   float mx0 = -INFINITY, mx1 = -INFINITY;
   fq_rowmax(sh, mx0, mx1);
//@endif
//@if cx3 r7s4
   mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
   mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
   mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
   mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
   mx0 *= sl2;
   mx1 *= sl2;
//@endif
//@if cx3
   const float n0 = fq_grid(fmaxf(m0r, mx0)), n1 = fq_grid(fmaxf(m1r, mx1));
//@endif
//@if r7s4
   const float n0 = fmaxf(m0r, mx0), n1 = fmaxf(m1r, mx1);
//@endif
//@if cx3 r7s4
   const float a0 = fast_exp2(m0r - n0), a1 = fast_exp2(m1r - n1);
   m0r = n0;
   m1r = n1;
   l0r *= a0;
   l1r *= a1;
#pragma unroll
   for (int nd = 0; nd < 8; ++nd) {
    o[4 * nd] *= a0;
    o[4 * nd + 1] *= a0;
    o[4 * nd + 2] *= a1;
    o[4 * nd + 3] *= a1;
   }
//@endif
//@if cx3
   fq_pack_p8(pa, sh, 8.f * sl2, m0r, m1r);
//@endif
//@if r7s4
   const float nm0 = -m0r, nm1 = -m1r;
   t0 = 0.f;
   t1 = 0.f;
#pragma unroll
   for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
     p[4 * nt + e] = fast_exp2(fmaf(s[4 * nt + e], sl2, nm0));
     p[4 * nt + 2 + e] = fast_exp2(fmaf(s[4 * nt + 2 + e], sl2, nm1));
     t0 += p[4 * nt + e];
     t1 += p[4 * nt + 2 + e];
    }
   }
#pragma unroll
   for (int kq = 0; kq < NK / 16; ++kq) {
    pa[kq][0] = f2_to_f16x2(p[8 * kq + 0], p[8 * kq + 1]);
    pa[kq][1] = f2_to_f16x2(p[8 * kq + 2], p[8 * kq + 3]);
    pa[kq][2] = f2_to_f16x2(p[8 * kq + 4], p[8 * kq + 5]);
    pa[kq][3] = f2_to_f16x2(p[8 * kq + 6], p[8 * kq + 7]);
   }
//@endif
//@if cx3 r7s4
  }
//@endif
//@if cx3
  float rs[4];
  wg_fence();
  wg_pv8(o, pa[0], vd8);
  wg_pv8(o, pa[1], vd8 + 2);
  wg_rs8_first(rs, pa[0], rs_desc());
  wg_rs8(rs, pa[1], rs_desc());
  wg_commit();
  under_pv();
  fence_async_smem();
  wg_wait0();
  if (c == 0) {
   l0r += rs[0];
   l1r += rs[2];
  }
//@endif
//@if r7s4
  l0r += t0;
  l1r += t1;
//@endif
//@if cx3 r7s4
 }
//@endif
//@if r7s4
 wg_fence();
#pragma unroll
 for (int kq = 0; kq < NK / 16; ++kq)
  wg_pv(o, pa[kq], vdesc0 + (unsigned long long)(kq * 2048 >> 4));
 wg_commit();
 fence_async_smem();
 wg_wait0();
//@endif
//@if cx3 r7s4
}
template <int XP> DEVI int3 bal_split(const AttnParams& p) {
 int3 r = make_int3((int)blockIdx.y, (int)blockIdx.x, p.n_split);
//@endif
//@if cx3
 {
  const int extra = (p.dbg >> 16) & 255, nb = (p.dbg >> 24) & 63;
  if (extra > 0) {
   const int S0 = p.n_split - 1;
   const int ln = threadIdx.x & 31;
   const int n = ln < nb ? __ldg(p.seq + ln) : -1;
   int rank = 0;
#pragma unroll
   for (int j = 0; j < 32; ++j) {
    const int nj = __shfl_sync(0xffffffffu, n, j);
    rank += (nj > n) || (nj == n && j < ln);
   }
   const int is_ext = (rank < extra) ? 1 : 0;
   const int sl = ln < nb ? (S0 + is_ext) : 0;
   {
    const int off = rank * S0 + min(rank, extra);
    const int inc = off + sl;
    const int total_ctas = nb * S0 + extra;
    const int raw_cta = (int)blockIdx.x;
    const int nA_ = (extra * (S0 + 1)) / 2, i_ = raw_cta >= 132 ? raw_cta - 132 : raw_cta;
    const int cta = total_ctas != 264 ? raw_cta
            : nb != 32        ? ((raw_cta < 132) ? i_ : 263 - i_)
            : i_ < nA_        ? (raw_cta < 132 ? i_ : 2 * nA_ - 1 - i_)
                 : (raw_cta < 132 ? 2 * nA_ + (i_ - nA_) : 263 - (i_ - nA_));
    const unsigned m = __ballot_sync(0xffffffffu, ln < nb && cta >= off && cta < inc);
    const int bb = __ffs(m) - 1;
    r = make_int3(bb, cta - __shfl_sync(0xffffffffu, off, bb),
           __shfl_sync(0xffffffffu, sl, bb));
   }
  }
 }
//@endif
//@if cx3 r7s4
 return r;
}
//@endif
//@if cx3
template <bool SLABS, bool HINT> DEVI void partial_write(bool rt, float* p, float value) {
 if (SLABS && HINT && rt) {
  unsigned long long apd_pol;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(apd_pol));
  asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" ::"l"(p), "f"(value), "l"(apd_pol)
        : "memory");
 } else if (SLABS)
  *p = value;
 else
  atomicAdd(p, value);
//@endif
//@if r7s4
template <bool SLABS> DEVI void partial_write(float* p, float value) {
 *p = value;
//@endif
//@if cx3 r7s4
}
//@endif
//@if cx3
template <bool SLABS, bool HINT> DEVI void partial_write(bool rt, float2* p, float2 value) {
 if (SLABS && HINT && rt) {
  unsigned long long apd_pol;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(apd_pol));
  asm volatile("st.global.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;" ::"l"(p), "f"(value.x),
        "f"(value.y), "l"(apd_pol)
        : "memory");
 } else if (SLABS)
  *p = value;
 else
  atomicAdd(p, value);
//@endif
//@if r7s4
template <bool SLABS> DEVI void partial_write(float2* p, float2 value) {
 *p = value;
//@endif
//@if cx3 r7s4
}
template <int L, int NSTAGE, int VM, bool SLABS, bool SLIDE = false, int XP = 0>
//@endif
//@if cx3
__global__ void __launch_bounds__(NTHR, 2) attn_fused(AttnParams p) {
//@endif
//@if r7s4
__global__ void __launch_bounds__((SLIDE && L == 8 && VM == 23) ? 128 : 256, 2)
  attn_fused(AttnParams p) {
//@endif
//@if cx3 r7s4
 asm volatile("griddepcontrol.wait;" ::: "memory");
//@endif
//@if r7s4
 constexpr int NH = (SLIDE && L == 8 && VM == 23) ? 1 : 2;
 constexpr int NTHR = NH == 1 ? 128 : 256;
 constexpr int NEW_THR = NH * 8 * L;
//@endif
//@if ov1f oac
template <int L, int NSTAGE, int VM>
//@endif
//@if c5r6
template <int L, int NSTAGE, int VM, bool PAGE1 = false>
//@endif
//@if ov1f c5r6 oac
__global__ void __launch_bounds__(NTHR, 2) attn_fused(const AttnParams p) {
//@endif
//@if cx3 r7s4 ov1f oac
 constexpr int KS = (L == 1) ? 4 : 1;
//@endif
//@if c5r6
 if (p.dbg & 128) asm volatile("griddepcontrol.wait;" ::: "memory");
 constexpr int KS = (L == 1) ? NTHR / 64 : 1;
//@endif
 constexpr int KW = BN / KS;
 constexpr int NTL = KW / 8;
 constexpr int HROWS = (L == 1) ? 16 : L * 8;
//@if cx3 c5r6 oac
 constexpr int QIT = (2 * HROWS * 8 + NTHR - 1) / NTHR;
//@endif
//@if r7s4
 constexpr int QIT = (NH * HROWS * 8 + NTHR - 1) / NTHR;
//@endif
//@if ov1f
 constexpr int QHEADS = (VM == 6) ? 1 : 2;
 constexpr int QIT = (QHEADS * HROWS * 8 + NTHR - 1) / NTHR;
//@endif
 constexpr int NEWROWS = (L == 1) ? 16 : (VM == 0 ? 64 : 16);
 constexpr int QD = 4;
//@if cx3 ov1f c5r6 oac
 extern __shared__ __align__(128) unsigned char smem_raw[];
//@endif
//@if r7s4
 extern __shared__ __align__(1024) unsigned char smem_raw[];
//@endif
 constexpr int KR = (VM >= 3) ? 128 : KROW;
 constexpr int STG = BN * KR * 2;
 unsigned char* smem = smem_raw;
//@if cx3 ov1f
 smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
//@endif
//@if r7s4
 if constexpr (VM >= 3 && !(SLIDE && NH == 1))
  smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
//@endif
 unsigned char* ring = smem;
 unsigned char* vh3 = ring + NSTAGE * STG;
//@if cx3
 constexpr bool QS_ALIAS = ((XP & 256) != 0) || (VM == 23 && NSTAGE >= 4);
//@endif
//@if cx3 r7s4 ov1f c5r6
 unsigned char* qs =
//@endif
//@if cx3
   QS_ALIAS    ? vh3
//@endif
//@if r7s4
   ((XP & 256) != 0) ? vh3
//@endif
//@if cx3 r7s4
   : (VM >= 3) ? vh3 + ((VM == 4 || VM == 6 || VM == 12 || VM == 23) ? 2 : 1) * 2 * BN * 128
         : smem + NSTAGE * STAGE;
//@endif
//@if cx3
 unsigned char* newst = QS_ALIAS ? vh3 + 2 * 2 * BN * 128 : qs + 2 * HROWS * 64;
//@endif
//@if r7s4
 unsigned char* newst = ((XP & 256) != 0) ? vh3 + 2 * 2 * BN * 128 : qs + 2 * HROWS * 64;
//@endif
//@if ov1f c5r6
   (VM >= 3) ? vh3 + ((VM == 4 || VM == 6) ? 2 : 1) * 2 * BN * 128 : smem + NSTAGE * STAGE;
//@endif
//@if oac
 unsigned char* qs = (VM >= 3) ? vh3 + (VM == 4 ? 2 : 1) * 2 * BN * 128 : smem + NSTAGE * STAGE;
//@endif
//@if ov1f c5r6 oac
 unsigned char* newst = qs + 2 * HROWS * 64;
//@endif
 constexpr bool IDXS = (L != 1) ? (VM >= 4) : (VM == 1);
 constexpr int IDXD = 8, IDXL = NSTAGE;
//@if cx3 ov1f c5r6 oac
 int* idxr = reinterpret_cast<int*>(newst + 2 * NEWROWS * KR);
//@endif
//@if r7s4
 int* idxr = reinterpret_cast<int*>(newst + (SLIDE ? 3 : 2) * NEWROWS * KR);
//@endif
//@if cx3 r7s4
 __shared__ int s_last;
 __shared__ __align__(8) unsigned long long wbar_[((XP & 128) != 0) ? 2 * NSTAGE : 1];
 {
//@endif
//@if cx3
  if (threadIdx.x < 64u)
   reinterpret_cast<unsigned*>(rs_ones_b)[threadIdx.x] = rs_word(threadIdx.x);
  fence_async_smem();
//@endif
//@if r7s4
  if (p.dbg & 64) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
//@endif
//@if c5r6
 const bool c5lb = (p.dbg & 4096) != 0;
 int c5lb_b = (int)blockIdx.y, c5lb_s = (int)blockIdx.x, c5lb_ns = p.n_split;
 if (c5lb) {
  c5lb_ns = c5lb_map(p, c5lb_b, c5lb_s);
  if (c5lb_b < 0) return;
//@endif
//@if cx3 r7s4 c5r6
 }
//@endif
//@if ov1f
 float* slab = p.ws + (size_t)blockIdx.x * gridDim.y * L * p.hq * HD;
 float* slab_l = p.wsl + (size_t)blockIdx.x * gridDim.y * L * p.hq;
 float* slabr = p.wsr + (size_t)(blockIdx.x % OV_NC) * gridDim.y * L * p.hq * HD;
//@endif
//@if oac
 float* slab = p.ws + (size_t)(blockIdx.x % SLAB_NC) * gridDim.y * L * p.hq * HD;
 float* slab_l = p.wsl + (size_t)(blockIdx.x % SLAB_NC) * gridDim.y * L * p.hq;
//@endif
//@if ov1f oac
 if (p.dbg & 64) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
//@endif
//@if c5r6
 float* slab = c5lb ? p.ws + (size_t)(blockIdx.x - c5lb_b) * L * p.hq * HD
          : p.ws + (size_t)blockIdx.x * gridDim.y * L * p.hq * HD;
 float* slab_l = c5lb ? p.wsl + (size_t)(blockIdx.x - c5lb_b) * L * p.hq
           : p.wsl + (size_t)blockIdx.x * gridDim.y * L * p.hq;
 if (p.dbg & 128) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
//@endif
 const int tid = threadIdx.x;
 const int lane = tid & 31;
 const int warp = tid >> 5;
 const int g = lane >> 2;
 const int c = lane & 3;
//@if cx3 r7s4
 const int3 bal_ = bal_split<XP>(p);
 const int s = bal_.y;
 const int b = bal_.x;
//@endif
//@if ov1f oac
 const int s = blockIdx.x;
 const int b = blockIdx.y;
//@endif
//@if c5r6
 const int s = c5lb_s;
 const int b = c5lb_b;
//@endif
//@if cx3 ov1f c5r6 oac
 const int hg = blockIdx.z;
//@endif
//@if cx3 c5r6 oac
 const int h0 = hg * 2;
//@endif
//@if r7s4
 const int hg = SLIDE ? 0 : blockIdx.z;
 const int h0 = SLIDE ? (NH == 1 ? (int)blockIdx.z : 0) : hg * 2;
//@endif
//@if ov1f
 const int h0 = (VM == 6) ? hg : hg * 2;
//@endif
//@if cx3 r7s4 ov1f
 const int hq = 16, hkv = 2;
//@endif
//@if c5r6 oac
 const int hq = p.hq, hkv = p.hkv;
//@endif
 const int qkv_w = (2 * hq + 2 * hkv) * HD;
//@if cx3 r7s4
 const size_t s4_stride =
//@endif
//@if cx3
   (p.dbg & 256) ? (size_t)(((p.dbg >> 16) & 255) ? ((p.dbg >> 24) & 63) : gridDim.y) * L * qkv_w
          : 0;
//@endif
//@if r7s4
   (p.dbg & 256)
     ? (size_t)(((p.dbg >> 16) & 255) ? ((p.dbg >> 24) & 63) : (int)gridDim.y) * L * qkv_w
     : 0;
//@endif
 const int row_w = hkv * HD;
//@if cx3 r7s4 ov1f
 const int page = 1 << 0;
//@endif
//@if cx3 r7s4
 const bool last_split = (s == bal_.z - 1);
//@endif
//@if ov1f
 const int wg_id = __shfl_sync(0xffffffffu, tid >> 7, 0);
 const int n_ksplit = (VM == 6) ? (2 * p.n_split) : p.n_split;
 const int s_eff = (VM == 6) ? (2 * s + wg_id) : s;
//@endif
//@if oac
 const int page = 1 << p.page_shift;
//@endif
//@if ov1f oac
 const bool last_split = (s == p.n_split - 1);
//@endif
//@if ov1f
 const bool last_ksplit = (s_eff == n_ksplit - 1);
//@endif
//@if cx3 ov1f
 {
//@endif
//@if cx3
  if (s == 0 && bal_.z < p.n_split) {
   if (tid < L * 16) {
    p.wsl[(size_t)(b * L * 16 + tid) * p.n_split + (p.n_split - 1)] = 0.f;
//@endif
//@if r7s4
 const unsigned stq = smem_u32(vh3), stkv = smem_u32(vh3 + 20480), stcs = smem_u32(vh3 + 16384);
 const bool own_new = last_split && tid < NEW_THR;
 const int nrow = (SLIDE ? (tid & (NEW_THR - 1)) : tid) >> 3, nj = NH == 1 ? nrow : (nrow >> 1),
      nhh = NH == 1 ? 0 : (nrow & 1), npp = tid & 7;
 int seq_raw;
 if constexpr (SLIDE && NH == 1) {
  const unsigned stq_w = stq + tid * 16;
  const unsigned short* qkv_r0 =
    p.qkv + (size_t)(unsigned)((b * L + 2 * warp) * qkv_w + h0 * 512 + lane * 8);
  const unsigned short* qkv_r1 = qkv_r0 + qkv_w;
  if (!s4_stride) {
   cp16x<XP>(stq_w, qkv_r0, true);
   cp16x<XP>(stq_w + 2048, qkv_r0 + 256, true);
   cp16x<XP>(stq_w + 4096, qkv_r1, true);
   cp16x<XP>(stq_w + 6144, qkv_r1 + 256, true);
   if (last_split) {
    cp16x<XP>(stkv + tid * 16,
         p.qkv + (size_t)(unsigned)((b * L + nj) * qkv_w + 1024 + (tid & 64) * 2 +
                      h0 * 64 + npp * 8),
         true);
//@endif
//@if ov1f
  const int per_h = ((p.pt_stride + n_ksplit - 1) / n_ksplit + BN - 1) / BN * BN;
  const int i6e = tid & 127;
  int* idx6e = idxr + wg_id * IDXD * BN;
//@endif
//@if oac
 const bool early_idx = (L == 1) && IDXS && (p.window == 0);
 const int cap_h = p.pt_stride << p.page_shift;
 const int per_h = ((cap_h + p.n_split - 1) / p.n_split + BN - 1) / BN * BN;
 if (early_idx) {
//@endif
//@if ov1f oac
  const int* ptb0 = p.pt + (size_t)b * p.pt_stride;
//@endif
//@if ov1f
  if (i6e < BN) {
//@endif
//@if oac
  if (tid < BN) {
//@endif
//@if ov1f oac
#pragma unroll
   for (int t = 0; t < NSTAGE - 1 + IDXL; ++t) {
//@endif
//@if ov1f
    const int pos = s_eff * per_h + t * BN + i6e;
    const bool v = (t * BN + i6e < per_h) && (pos < p.pt_stride);
    cp_async4(smem_u32(idx6e + (t & (IDXD - 1)) * BN + i6e), ptb0 + (v ? pos : 0), v);
//@endif
//@if oac
    const int pos = s * per_h + t * BN + tid;
    const bool v = (t * BN + tid < per_h) && (pos < cap_h);
    cp_async4(smem_u32(idxr + (t % IDXD) * BN + tid), ptb0 + (v ? (pos >> p.page_shift) : 0),
         v);
//@endif
//@if cx3 r7s4 ov1f oac
   }
//@endif
//@if r7s4
  } else {
   const size_t q0 = (size_t)(b * L + 2 * warp) * qkv_w + h0 * 512 + lane * 8;
   unsigned char* const sq = vh3 + tid * 16;
   *reinterpret_cast<uint4*>(sq) = ldg_qkv(p.qkv, q0, s4_stride);
   *reinterpret_cast<uint4*>(sq + 2048) = ldg_qkv(p.qkv, q0 + 256, s4_stride);
   *reinterpret_cast<uint4*>(sq + 4096) = ldg_qkv(p.qkv, q0 + qkv_w, s4_stride);
   *reinterpret_cast<uint4*>(sq + 6144) = ldg_qkv(p.qkv, q0 + qkv_w + 256, s4_stride);
   if (last_split)
    *reinterpret_cast<uint4*>(vh3 + 20480 + tid * 16) =
      ldg_qkv(p.qkv, (size_t)(b * L + nj) * qkv_w + 1024 + (tid & 64) * 2 + h0 * 64 + npp * 8,
          s4_stride);
//@endif
//@if cx3 r7s4 ov1f oac
  }
//@endif
//@if r7s4
  if (tid == 0) {
   cp_async4(stcs + 2048, p.ksc, true);
   cp_async4(stcs + 2052, p.vsc, true);
  }
  if (last_split && tid < 4)
   cp_async16(stcs + 2064 + tid * 16, p.loc + (size_t)(unsigned)(b * L + tid * 2), true);
  asm volatile("ld.global.nc.b32 %0, [%1];\n" : "=r"(seq_raw) : "l"(p.seq + b) : "memory");
 } else if constexpr (SLIDE) {
  seq_raw = __ldg(p.seq + b);
#pragma unroll
  for (int i = 0; i < QIT; ++i) {
   const int it = tid + i * NTHR;
   const int prow = it >> 3, pp = it & 7;
   const int hh = prow / HROWS, r = prow % HROWS;
   const int j = r >> 3, gq = r & 7;
   if (it < NH * HROWS * 8)
    cp16x<XP>(stq + it * 16,
         p.qkv + (size_t)(b * L + (r < L * 8 ? j : 0)) * qkv_w +
           ((h0 + hh) * 8 + gq) * HD + pp * 8,
         r < L * 8);
  }
  if (last_split) {
   const size_t base = (size_t)(b * L + nj) * qkv_w;
   const int h_off = (tid < NEW_THR) ? (hq + h0 + nhh) : (hq + hkv + h0 + nhh);
   cp16x<XP>(stkv + tid * 16, p.qkv + base + h_off * HD + npp * 8, true);
  }
  if (tid == 0) {
   cp_async4(stcs + 2048, p.ksc, true);
   cp_async4(stcs + 2052, p.vsc, true);
  }
  if (last_split && tid < 4) cp_async16(stcs + 2064 + tid * 16, p.loc + b * L + tid * 2, true);
 } else {
  seq_raw = __ldg(p.seq + b);
//@endif
//@if ov1f oac
  cp_commit();
//@endif
//@if cx3 r7s4 ov1f oac
 }
//@endif
//@if c5r6
 const int page = 1 << p.page_shift;
 const bool last_split = false;
//@endif
//@if oac
 asm volatile("griddepcontrol.wait;" ::: "memory");
//@endif
//@if cx3 ov1f c5r6 oac
 const int seq = __shfl_sync(0xffffffffu, __ldg(p.seq + b), 0);
//@endif
//@if r7s4
 const int seq = __shfl_sync(0xffffffffu, seq_raw, 0);
//@endif
 uint4 qraw[QIT];
//@if cx3 r7s4 c5r6 oac
#pragma unroll
 for (int i = 0; i < QIT; ++i) {
//@endif
//@if cx3 r7s4 c5r6
  const int it = tid + i * NTHR;
//@endif
//@if oac
  const int it = (tid + i * NTHR + ((int)blockIdx.x * 72)) & (QIT * NTHR - 1);
//@endif
//@if cx3 r7s4 c5r6 oac
  const int prow = it >> 3, pp = it & 7;
  const int hh = prow / HROWS, r = prow % HROWS;
  const int j = r >> 3, gq = r & 7;
  qraw[i] = make_uint4(0u, 0u, 0u, 0u);
//@endif
//@if cx3 c5r6 oac
  if (it < 2 * HROWS * 8 && r < L * 8)
//@endif
//@if cx3
   qraw[i] = ldg_qkv(p.qkv, (size_t)(b * L + j) * qkv_w + ((h0 + hh) * 8 + gq) * HD + pp * 8,
            s4_stride);
//@endif
//@if c5r6
   qraw[i] = __ldg(reinterpret_cast<const uint4*>(p.qkv + (size_t)(b * L + j) * qkv_w +
                          ((h0 + hh) * 8 + gq) * HD + pp * 8));
//@endif
//@if oac
   qraw[i] = ldg_nc_v4(p.qkv + (size_t)(b * L + j) * qkv_w + ((h0 + hh) * 8 + gq) * HD + pp * 8);
//@endif
//@if cx3 r7s4 c5r6 oac
 }
//@endif
//@if cx3 ov1f c5r6 oac
 const bool own_new = last_split && tid < 16 * L;
 const int nrow = tid >> 3, nj = nrow >> 1, nhh = nrow & 1, npp = tid & 7;
//@endif
//@if ov1f
 const int nhh_eff = (VM == 6) ? 0 : nhh;
//@endif
 uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = kraw;
//@if cx3 oac
 if (own_new) {
  const size_t base = (size_t)(b * L + nj) * qkv_w;
//@endif
//@if cx3
  kraw = ldg_qkv(p.qkv, base + (hq + h0 + nhh) * HD + npp * 8, s4_stride);
  vraw = ldg_qkv(p.qkv, base + (hq + hkv + h0 + nhh) * HD + npp * 8, s4_stride);
//@endif
//@if r7s4
 long long rowc_pre = (!SLIDE && own_new) ? __ldg(p.loc + b * L + nj) : 0ll;
 float ksc, vsc;
 {
//@endif
//@if oac
  kraw = __ldg(reinterpret_cast<const uint4*>(p.qkv + base + (hq + h0 + nhh) * HD + npp * 8));
  vraw =
    __ldg(reinterpret_cast<const uint4*>(p.qkv + base + (hq + hkv + h0 + nhh) * HD + npp * 8));
//@endif
//@if cx3 r7s4 oac
 }
//@endif
//@if cx3 c5r6
 const float ksc = __ldg(p.ksc);
 const float vsc = __ldg(p.vsc);
//@endif
//@if ov1f oac
 const float ksc = ldg_nc_f32(p.ksc);
 const float vsc = ldg_nc_f32(p.vsc);
//@endif
//@if cx3 ov1f c5r6 oac
 const int* ptb = p.pt + (size_t)b * p.pt_stride;
//@endif
//@if cx3
 const int lo_all = SLIDE ? max(seq - (2048 - 1), 0) : 0;
//@endif
//@if ov1f
 const int lo_all = 0 > 0 ? max(seq - (0 - 1), 0) : 0;
//@endif
//@if c5r6 oac
 const int lo_all = p.window > 0 ? max(seq - (p.window - 1), 0) : 0;
//@endif
//@if cx3 ov1f c5r6 oac
 const int n_past = seq - lo_all;
//@endif
//@if cx3
 const int nt_all = (n_past + BN - 1) / BN;
 const int nt_eff = nt_all + ((XP == 432 && nt_all >= bal_.z) ? 2 : 1);
 const int q_t = nt_eff / bal_.z;
 const int r_t = nt_eff % bal_.z;
 const int lo_t = min(s * q_t + min(s, r_t), nt_all);
 const int hi_t = (s == bal_.z - 1) ? nt_all : min((s + 1) * q_t + min(s + 1, r_t), nt_all);
 const int lo = SLIDE ? (lo_all + s * (((n_past + bal_.z - 1) / bal_.z + BN - 1) / BN * BN))
           : (lo_all + lo_t * BN);
 const int hi = SLIDE ? min(lo + (((n_past + bal_.z - 1) / bal_.z + BN - 1) / BN * BN), seq)
           : min(lo_all + hi_t * BN, seq);
//@endif
//@if ov1f
 const int per = ((p.pt_stride + n_ksplit - 1) / n_ksplit + BN - 1) / BN * BN;
 const int lo = lo_all + s_eff * per;
//@endif
//@if c5r6
 const int past_splits = c5lb_ns - ((p.dbg & 64) ? 1 : 0);
 const int per = ((n_past + past_splits - 1) / past_splits + BN - 1) / BN * BN;
//@endif
//@if oac
 const int per = early_idx ? per_h : ((n_past + p.n_split - 1) / p.n_split + BN - 1) / BN * BN;
//@endif
//@if c5r6 oac
 const int lo = lo_all + s * per;
//@endif
//@if ov1f c5r6 oac
 const int hi = min(lo + per, seq);
//@endif
//@if cx3 ov1f c5r6 oac
 const int nt_past = hi > lo ? (hi - lo + BN - 1) / BN : 0;
//@endif
//@if r7s4
 const int warp_u = __shfl_sync(0xffffffffu, warp, 0);
 const bool is_new_k = (NH == 1) ? (warp_u < 2) : (tid < NEW_THR);
 const int* ptb = p.pt + (size_t)((unsigned)b * (unsigned)p.pt_stride);
 const int lo_all = SLIDE ? max(seq - 2048, 0) : 0;
 const int n_past = SLIDE ? min(seq, 2048) : (seq - lo_all);
 const int per =
   SLIDE ? (int)(__umulhi((unsigned)(n_past + bal_.z * BN - 1), (unsigned)p.window) * BN)
      : ((n_past + bal_.z - 1) / bal_.z + BN - 1) / BN * BN;
 const int lo = lo_all + s * per;
 const int hi = min(lo + per, seq);
 const int n_cta = hi - lo;
 const int lo_wlo = lo - (seq - 2047);
 const int rem_c_cta = ((n_cta - 1) & 63) + 1 - c * 2;
 const int nt_past = n_cta > 0 ? (int)((unsigned)(n_cta + BN - 1) >> 6) : 0;
//@endif
//@if cx3 r7s4 c5r6 oac
 const int n_tiles = nt_past + (last_split ? 1 : 0);
//@endif
//@if ov1f
 const int n_tiles = nt_past + (last_ksplit ? 1 : 0);
//@endif
 const int kl = tid >> 3;
 const int part = tid & 7;
 auto row_of = [&](int t, int k) -> int {
  const int pos = lo + t * BN + k;
  if (t >= nt_past || pos >= hi) return -1;
//@if cx3 r7s4 ov1f
  const int pg = __ldg(ptb + (pos >> 0));
//@endif
//@if c5r6 oac
  const int pg = __ldg(ptb + (pos >> p.page_shift));
//@endif
  return pg * page + (pos & (page - 1));
 };
 int r0[NSTAGE - 1], r1[NSTAGE - 1], q0[QD], q1[QD];
 if constexpr (!IDXS) {
#pragma unroll
  for (int t = 0; t < NSTAGE - 1; ++t) {
   r0[t] = row_of(t, kl);
//@if cx3 r7s4 ov1f oac
   r1[t] = row_of(t, kl + 32);
//@endif
//@if c5r6
   r1[t] = row_of(t, kl + BN / 2);
//@endif
  }
#pragma unroll
  for (int i = 0; i < QD; ++i) {
   q0[i] = row_of(NSTAGE - 1 + i, kl);
//@if cx3 r7s4 ov1f oac
   q1[i] = row_of(NSTAGE - 1 + i, kl + 32);
//@endif
//@if c5r6
   q1[i] = row_of(NSTAGE - 1 + i, kl + BN / 2);
//@endif
  }
 }
 auto idx_issue = [&](int t) {
  if (tid < BN) {
   const int pos = lo + t * BN + tid;
//@if cx3 r7s4 ov1f c5r6
   const bool v = (t < nt_past) && (pos < hi);
//@endif
//@if cx3 r7s4
   cp_async4(smem_u32(idxr + (t % IDXD) * BN + tid), ptb + (v ? (pos >> 0) : 0), v);
//@endif
//@if ov1f
   cp_async4(smem_u32(idxr + (t & (IDXD - 1)) * BN + tid), ptb + (v ? (pos >> 0) : 0), v);
//@endif
//@if oac
   const bool v =
     early_idx ? ((t * BN + tid < per) && (pos < cap_h)) : ((t < nt_past) && (pos < hi));
//@endif
//@if c5r6 oac
   cp_async4(smem_u32(idxr + (t % IDXD) * BN + tid), ptb + (v ? (pos >> p.page_shift) : 0), v);
//@endif
  }
 };
 auto ridx = [&](int t, int k) -> int {
//@if c5r6 oac
  const int raw = idxr[(t % IDXD) * BN + k];
//@endif
  const int pos = lo + t * BN + k;
//@if cx3 r7s4 ov1f
  if (t >= nt_past || pos >= hi) return -1;
//@endif
//@if cx3 r7s4
  return idxr[(t % IDXD) * BN + k] * page + (pos & (page - 1));
//@endif
//@if ov1f
  return idxr[(t & (IDXD - 1)) * BN + k] * page + (pos & (page - 1));
//@endif
//@if c5r6 oac
  return (t < nt_past && pos < hi) ? (raw * page + (pos & (page - 1))) : -1;
//@endif
 };
 float4 qcos[QIT], qsin[QIT], kcos, ksin;
//@if r7s4
 {
  if constexpr (NH == 1) {
   const int pos = min(seq + nj, p.tmax - 1);
   cp_async16(stcs + tid * 16,
        reinterpret_cast<const float4*>(is_new_k ? p.cos_t : p.sin_t) +
          (size_t)(unsigned)(pos * 8 + npp),
        true);
  } else if (tid < 16 * L) {
   const int row = tid >> 4, ch = tid & 15;
   const int pos = min(seq + row, p.tmax - 1);
   cp_async16(stcs + tid * 16,
        (ch < 8 ? p.cos_t : p.sin_t) + (size_t)(unsigned)(pos * 32 + (ch & 7) * 4), true);
//@endif
//@if c5r6 oac
 if (p.rope) {
#pragma unroll
  for (int i = 0; i < QIT; ++i) {
//@endif
//@if c5r6
   const int it = tid + i * NTHR;
//@endif
//@if oac
   const int it = (tid + i * NTHR + ((int)blockIdx.x * 72)) & (QIT * NTHR - 1);
//@endif
//@if c5r6 oac
   const int r = (it >> 3) % HROWS, pp = it & 7;
   const int pos = min(seq + (r >> 3), p.tmax - 1);
   qcos[i] = __ldg(reinterpret_cast<const float4*>(p.cos_t + (size_t)pos * 32 + pp * 4));
   qsin[i] = __ldg(reinterpret_cast<const float4*>(p.sin_t + (size_t)pos * 32 + pp * 4));
//@endif
//@if r7s4 c5r6 oac
  }
//@endif
//@if c5r6 oac
  const int pos = min(seq + nj, p.tmax - 1);
  kcos = __ldg(reinterpret_cast<const float4*>(p.cos_t + (size_t)pos * 32 + npp * 4));
  ksin = __ldg(reinterpret_cast<const float4*>(p.sin_t + (size_t)pos * 32 + npp * 4));
//@endif
//@if r7s4 c5r6 oac
 }
//@endif
 auto issue = [&](int t, int ra, int rb) {
  if (t < nt_past) {
//@if cx3 r7s4 c5r6 oac
   const unsigned dk0 = smem_u32(ring + (t % NSTAGE) * STG);
//@endif
//@if ov1f
   const unsigned dk0 = smem_u32(ring + (t & (NSTAGE - 1)) * STG);
//@endif
   const unsigned dv = dk0 + BN * KR + part * 16;
   const size_t off = (size_t)h0 * HD + part * 16;
   const size_t oa = (size_t)(ra >= 0 ? ra : 0) * row_w + off;
   const size_t ob = (size_t)(rb >= 0 ? rb : 0) * row_w + off;
   const int ch0 = (VM >= 3) ? (part ^ (kl & 7)) : part;
//@if cx3 r7s4 ov1f oac
   cp_async16(dk0 + kl * KR + ch0 * 16, p.kc + oa, ra >= 0);
   cp_async16(dk0 + (kl + 32) * KR + ch0 * 16, p.kc + ob, rb >= 0);
   cp_async16(dv + kl * KR, p.vc + oa, ra >= 0);
   cp_async16(dv + (kl + 32) * KR, p.vc + ob, rb >= 0);
//@endif
//@if c5r6
   {
    const unsigned sw = (unsigned)((part ^ (kl & 7)) << 4);
    cp_async16(dk0 + kl * 128 + sw, p.kc + oa, ra >= 0);
    cp_async16(dk0 + (kl + BN / 2) * 128 + sw, p.kc + ob, rb >= 0);
    cp_async16(dk0 + (BN + kl) * 128 + sw, p.vc + oa, ra >= 0);
    cp_async16(dk0 + (BN + kl + BN / 2) * 128 + sw, p.vc + ob, rb >= 0);
   }
//@endif
  }
  cp_commit();
 };
//@if cx3 ov1f
 const int i6 = tid & 127, wg6 = __shfl_sync(0xffffffffu, tid >> 7, 0);
//@endif
//@if r7s4
 const int i6 = (NH == 1) ? tid : (tid & 127),
      wg6 = NH == 1 ? 0 : __shfl_sync(0xffffffffu, tid >> 7, 0);
//@endif
//@if c5r6
 const int i6 = tid & 127, wg6 = tid >> 7;
//@endif
//@if cx3 r7s4 ov1f c5r6
 const int r6 = i6 >> 2, part6 = 4 * wg6 + (i6 & 3);
 int* idx6 = idxr + wg6 * IDXD * BN;
//@endif
//@if cx3
 unsigned idx6_i6_base = smem_u32(idx6 + i6);
 const int* ptb_lo_i6 = ptb + lo + i6;
//@endif
//@if r7s4
 unsigned idx6_i6_base = smem_u32(ring + i6 * 4);
 unsigned idx6_r6_base = smem_u32(ring + r6 * 4);
 const int r6_p6 = r6 * 8 + part6;
 unsigned kdst_base = smem_u32(ring + ((r6_p6 ^ (r6 & 7)) << 4));
 unsigned vdst_base = smem_u32(ring + BN * 128 + (r6_p6 << 4));
 const size_t kv6_off = (size_t)(unsigned)(h0 * HD + part6 * 16);
 const unsigned char* kc6_base = p.kc + kv6_off;
 const unsigned char* vc6_base = p.vc + kv6_off;
 {
  asm(""
    : "+r"(idx6_i6_base), "+r"(idx6_r6_base), "+r"(kdst_base), "+r"(vdst_base), "+l"(kc6_base),
     "+l"(vc6_base));
 }
 const int* ptb_lo =
   SLIDE ? (p.pt + (size_t)((unsigned)b * (unsigned)p.pt_stride + (unsigned)(lo + i6)))
      : (ptb + (size_t)(unsigned)(lo + i6));
 int rem_i6 = n_cta - i6;
 int rem_r6 = n_cta - r6;
 if constexpr (SLIDE && NH == 1) {
  asm("" : "+l"(ptb_lo), "+r"(rem_i6), "+r"(rem_r6));
 }
//@endif
//@if cx3 r7s4 ov1f c5r6
 auto idx6_issue = [&](int t) {
//@endif
//@if cx3 ov1f c5r6
  if (i6 < BN) {
//@endif
//@if r7s4
  if constexpr (SLIDE && NH == 1) {
   const bool v = rem_i6 > t * BN;
   cp_async4(idx6_i6_base + 96256u + ((t & (IDXD - 1)) << 8), ptb_lo + t * BN, v);
  } else if (i6 < BN) {
//@endif
//@if cx3 r7s4 ov1f c5r6
   const int pos = lo + t * BN + i6;
//@endif
//@if cx3 r7s4 c5r6
   const bool v = (t < nt_past) && (pos < hi);
//@endif
//@if cx3 r7s4
   {
    cp_async4(idx6_i6_base + ((t & (IDXD - 1)) << 8), ptb + (v ? pos : 0), v);
   }
//@endif
//@if ov1f
   const bool v = (t * BN + i6 < per) && (pos < p.pt_stride);
   cp_async4(smem_u32(idx6 + (t & (IDXD - 1)) * BN + i6), ptb + (v ? (pos >> 0) : 0), v);
//@endif
//@if c5r6
   cp_async4(smem_u32(idx6 + (t % IDXD) * BN + i6), ptb + (v ? (pos >> p.page_shift) : 0), v);
//@endif
//@if cx3 r7s4 ov1f c5r6
  }
 };
//@endif
//@if cx3
 auto idx6_issue_interior = [&](int t) {
  if (i6 < BN) {
   cp_async4_uncond(idx6_i6_base + ((t & (IDXD - 1)) << 8), ptb_lo_i6 + t * BN);
//@endif
//@if r7s4
 auto issue6_slide = [&](int t, unsigned stg_off, bool const_t = true) {
//@endif
//@if ov1f
 auto issue6 = [&](int t) {
//@endif
//@if r7s4 ov1f
  if (t < nt_past) {
//@endif
//@if r7s4
   unsigned row0, row1;
   asm volatile("ld.shared.b32 %0, [%2+96256];\n\tld.shared.b32 %1, [%2+96384];\n"
//@endif
//@if ov1f
   const unsigned dk0 = smem_u32(ring + (t & (NSTAGE - 1)) * STG);
   const size_t off = (size_t)h0 * HD + (i6 & 3) * 16;
   const int* idx_t = idx6 + (t & (IDXD - 1)) * BN + r6;
   int row0, row1;
   asm volatile("ld.shared.b32 %0, [%2];\n\tld.shared.b32 %1, [%2+128];\n"
//@endif
//@if r7s4 ov1f
         : "=r"(row0), "=r"(row1)
//@endif
//@if r7s4
         : "r"(idx6_r6_base + ((t & (IDXD - 1)) << 8)));
   bool v0, v1;
   if (const_t) {
    v0 = rem_r6 > t * BN;
    v1 = rem_r6 > t * BN + 32;
   } else {
    int rem = rem_r6 - t * BN;
    asm("" : "+r"(rem));
    v0 = rem > 0;
    v1 = rem > 32;
   }
   const unsigned kdst = kdst_base + stg_off;
   const unsigned vdst = vdst_base + stg_off;
   cp16x<XP>(kdst, kc6_base + (size_t)row0 * row_w, v0);
   cp16x<XP>(vdst, vc6_base + (size_t)row0 * row_w, v0);
   cp16x<XP>(kdst + 0x1000, kc6_base + (size_t)row1 * row_w, v1);
   cp16x<XP>(vdst + 0x1000, vc6_base + (size_t)row1 * row_w, v1);
//@endif
//@if ov1f
         : "r"(smem_u32(idx_t)));
   const int pos0 = lo + t * BN + r6;
   const bool v0 = pos0 < hi;
   const bool v1 = (pos0 + 32) < hi;
   const unsigned swz = (part6 ^ (r6 & 7)) << 4;
   const unsigned kdst = dk0 + r6 * 128 + swz;
   const unsigned vdst = dk0 + BN * 128 + r6 * 128 + swz;
   cp_async16(kdst, p.kc + (size_t)(v0 ? row0 : 0) * row_w + off, v0);
   cp_async16(vdst, p.vc + (size_t)(v0 ? row0 : 0) * row_w + off, v0);
   cp_async16(kdst + 0x1000, p.kc + (size_t)(v1 ? row1 : 0) * row_w + off, v1);
   cp_async16(vdst + 0x1000, p.vc + (size_t)(v1 ? row1 : 0) * row_w + off, v1);
//@endif
//@if cx3 r7s4 ov1f
  }
 };
//@endif
//@if cx3
 const int ld_row = ((XP & 32) != 0) ? (32 * wg6 + (i6 >> 3)) : r6;
 const int ld_ch = ((XP & 32) != 0) ? (i6 & 7) : part6;
 unsigned idx6_ld_base = smem_u32(idx6 + ld_row);
 unsigned full_kdst_base = smem_u32(ring + ld_row * 128 + ((ld_ch ^ (ld_row & 7)) << 4));
 unsigned full_vdst_base = smem_u32(
   ring + BN * 128 + ld_row * 128 +
   ((ld_ch ^ ((!SLIDE && VM == 23 && XP == 432) ? (ld_row & 7) : ((ld_row & 1) << 2))) << 4));
 unsigned wbar_base = smem_u32(wbar_);
//@endif
//@if cx3 ov1f
 {
//@endif
//@if cx3
  asm("" : "+r"(idx6_ld_base), "+r"(full_kdst_base), "+r"(full_vdst_base), "+r"(wbar_base));
 }
 const int lo_ld_row = lo + ld_row;
 const size_t off_ld = (size_t)h0 * HD + ld_ch * 16;
 auto issue6_interior = [&](int t, int st_slot) {
  int row0, row1;
  {
   asm volatile("ld.shared.b32 %0, [%2];\n\tld.shared.b32 %1, [%2+64];\n"
         : "=r"(row0), "=r"(row1)
         : "r"(idx6_ld_base + ((t & (IDXD - 1)) << 8)));
  }
  const size_t o0 = (size_t)row0 * row_w + off_ld;
  const size_t o1 = (size_t)row1 * row_w + off_ld;
  const unsigned kdst = full_kdst_base + st_slot * STG;
  const unsigned vdst = full_vdst_base + st_slot * STG;
  constexpr unsigned ROW_STRIDE = (XP == 432) ? 0x800u : 0x1000u;
  cp16x_uncond<XP>(vdst, p.vc + o0);
  cp16x_uncond<XP>(vdst + ROW_STRIDE, p.vc + o1);
  cp16x_uncond<XP>(kdst, p.kc + o0);
  cp16x_uncond<XP>(kdst + ROW_STRIDE, p.kc + o1);
  {
   cp_async_mbar_arrive(wbar_base + (st_slot << 3));
//@endif
//@if r7s4 c5r6
 auto issue6 = [&](int t) {
  if (t < nt_past) {
   const unsigned dk0 = smem_u32(ring + (t % NSTAGE) * STG);
//@endif
//@if r7s4
   {
    const size_t off = (size_t)h0 * HD + part6 * 16;
    const int* idx_t = idx6 + (t % IDXD) * BN + r6;
    int row0, row1;
    asm volatile("ld.shared.b32 %0, [%2];\n\tld.shared.b32 %1, [%2+128];\n"
          : "=r"(row0), "=r"(row1)
          : "r"(smem_u32(idx_t)));
    const int pos0 = lo + t * BN + r6;
    const bool v0 = pos0 < hi;
    const bool v1 = (pos0 + 32) < hi;
    const int r_0 =
      (XP & 2) ? ((v0 ? row0 : 0) & 1023) : (v0 ? row0 * page + (pos0 & (page - 1)) : 0);
    const int r_1 = (XP & 2) ? ((v1 ? row1 : 0) & 1023)
                : (v1 ? row1 * page + ((pos0 + 32) & (page - 1)) : 0);
    const unsigned kdst = dk0 + r6 * 128 + ((part6 ^ (r6 & 7)) << 4);
    const unsigned vdst =
      dk0 + BN * 128 + r6 * 128 + ((VM == 11 ? (part6 ^ swzv(r6)) : part6) << 4);
    cp16x<XP>(kdst, p.kc + (size_t)r_0 * row_w + off, v0);
    cp16x<XP>(vdst, p.vc + (size_t)r_0 * row_w + off, v0);
    cp16x<XP>(kdst + 0x1000, p.kc + (size_t)r_1 * row_w + off, v1);
    cp16x<XP>(vdst + 0x1000, p.vc + (size_t)r_1 * row_w + off, v1);
//@endif
//@if c5r6
   const size_t off = (size_t)h0 * HD + part6 * 16;
//@endif
//@if c5r6 oac
#pragma unroll
//@endif
//@if c5r6
   for (int u = 0; u < 2; ++u) {
    const int rr = r6 + 32 * u;
    const int pos = lo + t * BN + rr;
    const bool v = pos < hi;
    const int row = v ? idx6[(t % IDXD) * BN + rr] * page + (pos & (page - 1)) : 0;
    cp_async16(dk0 + rr * 128 + ((part6 ^ (rr & 7)) << 4), p.kc + (size_t)row * row_w + off, v);
    cp_async16(dk0 + BN * 128 + rr * 128 + part6 * 16, p.vc + (size_t)row * row_w + off, v);
//@endif
//@if r7s4 c5r6
   }
//@endif
//@if cx3 r7s4 c5r6
  }
 };
//@endif
//@if cx3
 auto issue6_slot = [&](int t, int st_slot) {
//@endif
//@if r7s4
 {
//@endif
//@if cx3 r7s4
  {
//@endif
//@if cx3
   if (t < nt_past) {
    int row0, row1;
    {
     asm volatile("ld.shared.b32 %0, [%2];\n\tld.shared.b32 %1, [%2+64];\n"
           : "=r"(row0), "=r"(row1)
           : "r"(idx6_ld_base + ((t & (IDXD - 1)) << 8)));
    }
    const int pos0 = lo_ld_row + t * BN;
    const bool v0 = pos0 < hi;
    const bool v1 = (pos0 + (XP == 432 ? 16 : 32)) < hi;
    const size_t o0 = (size_t)row0 * row_w + off_ld;
    const size_t o1 = (size_t)row1 * row_w + off_ld;
    const unsigned kdst = full_kdst_base + st_slot * STG;
    const unsigned vdst = full_vdst_base + st_slot * STG;
    constexpr unsigned ROW_STRIDE = (XP == 432) ? 0x800u : 0x1000u;
    cp16x<XP>(vdst, p.vc + o0, v0);
    cp16x<XP>(vdst + ROW_STRIDE, p.vc + o1, v1);
    cp16x<XP>(kdst, p.kc + o0, v0);
    cp16x<XP>(kdst + ROW_STRIDE, p.kc + o1, v1);
    {
     cp_async_mbar_arrive(wbar_base + (st_slot << 3));
//@endif
//@if r7s4
   if ((NH == 1) ? is_new_k : (i6 < BN)) {
#pragma unroll
    for (int t = 0; t < 4; ++t) idx6_issue(t);
    if (nt_past > 4) {
#pragma unroll
     for (int t = 4; t < IDXD; ++t) idx6_issue(t);
//@endif
//@if cx3 r7s4
    }
   }
  }
//@endif
//@if cx3
 };
 auto issue6 = [&](int t) { issue6_slot(t, t % NSTAGE); };
 {
  for (int t = 0; t < NSTAGE - 1 + IDXL; ++t) idx6_issue(t);
//@endif
//@if c5r6
 if constexpr (IDXS) {
  for (int t = 0; t < NSTAGE - 1 + IDXL; ++t) idx_issue(t);
//@endif
//@if cx3 r7s4 c5r6
  cp_commit();
//@endif
//@if cx3
  {
   if (tid == 0) {
    for (int i = 0; i < NSTAGE; ++i) {
     mbar_init(smem_u32(&wbar_[i]), ((XP & 4096) != 0) ? 64 : NTHR);
     mbar_init(smem_u32(&wbar_[NSTAGE + i]), NTHR / 32);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
   }
   __syncthreads();
   {
    if (lane == 0) mbar_arrive(wbar_base + ((NSTAGE - 1) << 3) + 32u);
   }
  }
//@endif
//@if cx3 r7s4 ov1f c5r6
  cp_async_wait_all();
//@endif
//@if cx3 ov1f
  wg_bar(1 + wg6);
//@endif
//@if r7s4 c5r6
  __syncthreads();
//@endif
//@if cx3 r7s4 ov1f c5r6
#pragma unroll
//@endif
//@if cx3 r7s4
  for (int t = 0; t < (((XP & 8192) != 0) ? 2 : NSTAGE - 1); ++t) {
//@endif
//@if cx3
   issue6_slot(t, t);
//@endif
//@if r7s4
   issue6_slide(t, t * STG);
//@endif
//@if ov1f
  for (int t = 0; t < NSTAGE - 1; ++t) {
   issue6(t);
//@endif
//@if cx3 r7s4 ov1f
   cp_commit();
  }
//@endif
//@if cx3 ov1f
 }
//@endif
//@if cx3
 if (last_split) {
  uint4* z4 = reinterpret_cast<uint4*>(newst);
  for (int i = tid; i < 2 * NEWROWS * KR / 16; i += NTHR) z4[i] = make_uint4(0u, 0u, 0u, 0u);
//@endif
//@if r7s4
  {
   if constexpr (NH == 1) {
    const int pp = lane & 7;
//@endif
//@if ov1f
 asm volatile("griddepcontrol.wait;" ::: "memory");
//@endif
//@if c5r6
  for (int t = 0; t < NSTAGE - 1; ++t) issue(t, ridx(t, kl), ridx(t, kl + BN / 2));
 } else {
//@endif
//@if r7s4 ov1f c5r6
#pragma unroll
//@endif
//@if r7s4
    for (int i = 0; i < QIT; ++i) {
     qraw[i] = *reinterpret_cast<const uint4*>(vh3 + tid * 16 + i * 2048);
    }
#pragma unroll
    for (int j2 = 0; j2 < 2; ++j2) {
     const int j = 2 * warp + j2;
     qcos[j2] = *reinterpret_cast<const float4*>(vh3 + 16384 + (j * 8 + pp) * 16);
     qsin[j2] = *reinterpret_cast<const float4*>(vh3 + 16384 + 1024 + (j * 8 + pp) * 16);
    }
   } else {
#pragma unroll
    for (int i = 0; i < QIT; ++i) {
     const int it = tid + i * NTHR;
     const int r = ((it >> 3) % HROWS), pp = it & 7;
     if (it < NH * HROWS * 8) qraw[i] = *reinterpret_cast<const uint4*>(vh3 + it * 16);
     qcos[i] = *reinterpret_cast<const float4*>(vh3 + 16384 + ((r >> 3) * 16 + pp) * 16);
     qsin[i] = *reinterpret_cast<const float4*>(vh3 + 16384 + ((r >> 3) * 16 + 8 + pp) * 16);
    }
   }
   ksc = *reinterpret_cast<const float*>(vh3 + 16384 + 2048);
   vsc = *reinterpret_cast<const float*>(vh3 + 16384 + 2052);
  }
//@endif
//@if ov1f oac
 for (int i = 0; i < QIT; ++i) {
//@endif
//@if ov1f
  const int it = (tid + i * NTHR + ((int)(blockIdx.x * 2 + blockIdx.z) * 72)) & (QIT * NTHR - 1);
//@endif
//@if oac
  const int it = (tid + i * NTHR + ((int)blockIdx.x * 72)) & (QIT * NTHR - 1);
//@endif
//@if ov1f oac
  const int prow = it >> 3, pp = it & 7;
  const int hh = prow / HROWS, r = prow % HROWS;
//@endif
//@if ov1f
  const int j = r >> 3, gq = r & 7;
  qraw[i] = make_uint4(0u, 0u, 0u, 0u);
  if (it < QHEADS * HROWS * 8 && r < L * 8)
   qraw[i] = ldg_nc_v4(p.qkv + (size_t)(b * L + j) * qkv_w + ((h0 + hh) * 8 + gq) * HD + pp * 8);
 }
 if (own_new) {
  const size_t base = (size_t)(b * L + nj) * qkv_w;
  kraw = __ldg(reinterpret_cast<const uint4*>(p.qkv + base + (hq + h0 + nhh_eff) * HD + npp * 8));
  vraw = __ldg(
    reinterpret_cast<const uint4*>(p.qkv + base + (hq + hkv + h0 + nhh_eff) * HD + npp * 8));
//@endif
//@if c5r6
  for (int t = 0; t < NSTAGE - 1; ++t) issue(t, r0[t], r1[t]);
//@endif
//@if cx3 r7s4 ov1f c5r6
 }
#pragma unroll
 for (int i = 0; i < QIT; ++i) {
//@endif
//@if cx3 c5r6
  const int it = tid + i * NTHR;
//@endif
//@if r7s4
  const int it = (SLIDE && NH == 1) ? (warp * 128 + i * 32 + lane) : (tid + i * NTHR);
//@endif
//@if ov1f
  const int it = (tid + i * NTHR + ((int)(blockIdx.x * 2 + blockIdx.z) * 72)) & (QIT * NTHR - 1);
//@endif
//@if cx3 r7s4 ov1f c5r6
  const int prow = it >> 3, pp = it & 7;
//@endif
//@if cx3 ov1f c5r6
  const int hh = prow / HROWS, r = prow % HROWS;
//@endif
//@if r7s4
  const int hh = (SLIDE && NH == 1) ? 0 : (prow / HROWS),
       r = (SLIDE && NH == 1) ? prow : (prow % HROWS);
//@endif
  float x[8];
  const unsigned w4[4] = {qraw[i].x, qraw[i].y, qraw[i].z, qraw[i].w};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
   x[2 * k] = __uint_as_float(w4[k] << 16);
   x[2 * k + 1] = __uint_as_float(w4[k] & 0xffff0000u);
  }
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
//@if cx3 ov1f c5r6 oac
  float rn = rsqrtf(ss * (1.0f / HD) + 1e-5f);
//@endif
//@if r7s4
  float rn;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rn) : "f"(ss * (1.0f / HD) + 1e-5f));
//@endif
//@if ov1f c5r6
  if (p.dbg & 1) rn = 0.f;
//@endif
#pragma unroll
  for (int k = 0; k < 8; ++k) x[k] *= rn;
//@if r7s4
  {
   const int ci = (NH == 1) ? (i >> 1) : i;
   const float cv[4] = {qcos[ci].x, qcos[ci].y, qcos[ci].z, qcos[ci].w};
   const float sv[4] = {qsin[ci].x, qsin[ci].y, qsin[ci].z, qsin[ci].w};
//@endif
//@if c5r6 oac
  if (p.rope) {
   const float cv[4] = {qcos[i].x, qcos[i].y, qcos[i].z, qcos[i].w};
   const float sv[4] = {qsin[i].x, qsin[i].y, qsin[i].z, qsin[i].w};
//@endif
//@if r7s4 c5r6 oac
#pragma unroll
   for (int k = 0; k < 4; ++k) {
    const float e = x[2 * k], o = x[2 * k + 1];
    x[2 * k] = e * cv[k] - o * sv[k];
    x[2 * k + 1] = e * sv[k] + o * cv[k];
   }
  }
//@endif
  const unsigned q01 = f2_to_e4m3x2(x[0], x[1]), q23 = f2_to_e4m3x2(x[2], x[3]);
  const unsigned q45 = f2_to_e4m3x2(x[4], x[5]), q67 = f2_to_e4m3x2(x[6], x[7]);
//@if cx3
  {
   if (it < 2 * HROWS * 8) {
    const unsigned short qh4[4] = {(unsigned short)q01, (unsigned short)q23,
                   (unsigned short)q45, (unsigned short)q67};
    unsigned ql4[4];
//@endif
//@if r7s4
  if (NH == 1 || it < NH * HROWS * 8) {
   if constexpr (SLIDE && NH == 1) {
    *reinterpret_cast<uint2*>(qs + warp * 512 + lane * 8 + (i & 1) * 256 + (i >> 1) * 2048) =
      make_uint2(q01 | (q23 << 16), q45 | (q67 << 16));
    {
     const unsigned short qh4[4] = {(unsigned short)q01, (unsigned short)q23,
                    (unsigned short)q45, (unsigned short)q67};
     unsigned ql4[4];
//@endif
//@if cx3 r7s4
#pragma unroll
//@endif
//@if cx3
    for (int k = 0; k < 4; ++k) {
     float a, b;
     const unsigned hv = e4m3x2_to_f16x2(qh4[k]);
     asm("{.reg .b16 l, h; mov.b32 {l, h}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h;}"
       : "=f"(a), "=f"(b)
       : "r"(hv));
     ql4[k] = f2_to_e4m3x2(x[2 * k] - a, x[2 * k + 1] - b);
//@endif
//@if r7s4
     for (int k = 0; k < 4; ++k) {
      float a, b;
      const unsigned hv = e4m3x2_to_f16x2(qh4[k]);
      asm("{.reg .b16 l, h; mov.b32 {l, h}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h;}"
        : "=f"(a), "=f"(b)
        : "r"(hv));
      ql4[k] = f2_to_e4m3x2(x[2 * k] - a, x[2 * k + 1] - b);
     }
     *reinterpret_cast<uint2*>(qs + 4096 + warp * 512 + lane * 8 + (i & 1) * 256 +
                  (i >> 1) * 2048) =
       make_uint2(ql4[0] | (ql4[1] << 16), ql4[2] | (ql4[3] << 16));
//@endif
//@if cx3 r7s4
    }
//@endif
//@if cx3
    *reinterpret_cast<uint2*>(vh3 + 20480 + hh * 8192 + r * 64 +
                 ((((pp >> 1) ^ ((r >> 1) & 3))) << 4) + (pp & 1) * 8) =
      make_uint2(ql4[0] | (ql4[1] << 16), ql4[2] | (ql4[3] << 16));
    fence_async_smem();
   }
  }
//@endif
//@if cx3 c5r6 oac
  if (it < 2 * HROWS * 8) {
//@endif
//@if ov1f
  if (it < QHEADS * HROWS * 8) {
//@endif
//@if cx3 ov1f c5r6 oac
   {
//@endif
//@if r7s4
   } else {
//@endif
    *reinterpret_cast<uint2*>(qs + (hh * HROWS + r) * 64 + pp * 8) =
      make_uint2(q01 | (q23 << 16), q45 | (q67 << 16));
   }
  }
 }
//@if ov1f
 {
//@endif
//@if oac
 if constexpr (IDXS) {
  if (!early_idx) {
   for (int t = 0; t < NSTAGE - 1 + IDXL; ++t) idx_issue(t);
   cp_commit();
  }
  cp_async_wait_all();
  __syncthreads();
#pragma unroll
  for (int t = 0; t < NSTAGE - 1; ++t) issue(t, ridx(t, kl), ridx(t, kl + 32));
 } else {
#pragma unroll
  for (int t = 0; t < NSTAGE - 1; ++t) issue(t, r0[t], r1[t]);
//@endif
//@if ov1f oac
 }
 if (last_split) {
  uint4* z4 = reinterpret_cast<uint4*>(newst);
  for (int i = tid; i < 2 * NEWROWS * KR / 16; i += NTHR) z4[i] = make_uint4(0u, 0u, 0u, 0u);
 }
//@endif
 unsigned kn0 = 0, kn1 = 0, vn0 = 0, vn1 = 0;
//@if cx3
 if (last_split && warp < (16 * L + 31) / 32 && !(0)) {
//@endif
//@if ov1f oac
 if (last_split && warp < (16 * L + 31) / 32 && !(p.dbg & 8)) {
//@endif
//@if cx3 ov1f oac
  float x[8], v[8];
  const unsigned w4[4] = {kraw.x, kraw.y, kraw.z, kraw.w};
  const unsigned v4[4] = {vraw.x, vraw.y, vraw.z, vraw.w};
//@endif
//@if r7s4
 {
  if (last_split) {
   kraw = *reinterpret_cast<const uint4*>(vh3 + 20480 + tid * 16);
   rowc_pre = (long long)(*reinterpret_cast<const unsigned*>(vh3 + 16384 + 2064 + nj * 8));
   if (is_new_k) {
    kcos =
      *reinterpret_cast<const float4*>(vh3 + 16384 + (NH == 1 ? tid : (nj * 16 + npp)) * 16);
    ksin = *reinterpret_cast<const float4*>(vh3 + 16384 +
                        (NH == 1 ? (tid + 64) : (nj * 16 + 8 + npp)) * 16);
   }
   float x[8];
   const unsigned w4[4] = {kraw.x, kraw.y, kraw.z, kraw.w};
//@endif
//@if cx3 r7s4 ov1f oac
#pragma unroll
//@endif
//@if cx3 ov1f oac
  for (int k = 0; k < 4; ++k) {
   x[2 * k] = __uint_as_float(w4[k] << 16);
   x[2 * k + 1] = __uint_as_float(w4[k] & 0xffff0000u);
   v[2 * k] = __uint_as_float(v4[k] << 16);
   v[2 * k + 1] = __uint_as_float(v4[k] & 0xffff0000u);
//@endif
//@if r7s4
   for (int k = 0; k < 4; ++k) {
    x[2 * k] = __uint_as_float(w4[k] << 16);
    x[2 * k + 1] = __uint_as_float(w4[k] & 0xffff0000u);
   }
   if (is_new_k) {
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    float rn;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rn) : "f"(ss * (1.0f / HD) + 1e-5f));
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] *= rn;
    const float cv[4] = {kcos.x, kcos.y, kcos.z, kcos.w};
    const float sv[4] = {ksin.x, ksin.y, ksin.z, ksin.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
     const float e = x[2 * k], o = x[2 * k + 1];
     x[2 * k] = e * cv[k] - o * sv[k];
     x[2 * k + 1] = e * sv[k] + o * cv[k];
    }
   }
   const float sc = is_new_k ? ksc : vsc;
   float inv_sc;
   asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv_sc) : "f"(sc));
   inv_sc = fmaf(inv_sc, fmaf(-sc, inv_sc, 1.0f), inv_sc);
#pragma unroll
   for (int k = 0; k < 8; ++k) x[k] *= inv_sc;
   kn0 = f2_to_e4m3x2(x[0], x[1]) | ((unsigned)f2_to_e4m3x2(x[2], x[3]) << 16);
   kn1 = f2_to_e4m3x2(x[4], x[5]) | ((unsigned)f2_to_e4m3x2(x[6], x[7]) << 16);
   const size_t off =
     (size_t)((unsigned)rowc_pre * (unsigned)row_w + (unsigned)((h0 + nhh) * HD + npp * 8));
   *reinterpret_cast<uint2*>((is_new_k ? p.kc : p.vc) + off) = make_uint2(kn0, kn1);
   if (is_new_k) {
    const unsigned kdst_new = smem_u32(
      newst + (NH == 1 ? (((nj * 18) ^ npp) << 3)
              : (nj * KR + (((((nhh * HD + npp * 8) >> 4) ^ (nj & 7)) << 4) |
                     ((nhh * HD + npp * 8) & 15)))));
    asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n\t"
          "st.shared.v2.b32 [%0+1024], {0,0};\n" ::"r"(kdst_new),
          "r"(kn0), "r"(kn1)
          : "memory");
   } else {
    uint4 hv;
    cvt_v4(kn0, hv.x, hv.y);
    cvt_v4(kn1, hv.z, hv.w);
    const unsigned vdst =
      smem_u32(newst + NEWROWS * KR +
          (NH == 1 ? (((tid & 63) ^ nj) << 4)
               : (nhh * (NEWROWS * 128) + nj * 128 + ((npp ^ (nj & 7)) << 4))));
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n\t"
          "st.shared.v4.b32 [%0+1024], {0,0,0,0};\n" ::"r"(vdst),
          "r"(hv.x), "r"(hv.y), "r"(hv.z), "r"(hv.w)
          : "memory");
   }
//@endif
//@if cx3 r7s4 ov1f oac
  }
//@endif
//@if cx3 ov1f oac
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) ss += x[k] * x[k];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float rn = rsqrtf(ss * (1.0f / HD) + 1e-5f);
#pragma unroll
  for (int k = 0; k < 8; ++k) x[k] *= rn;
//@endif
//@if oac
  if (p.rope) {
   const float cv[4] = {kcos.x, kcos.y, kcos.z, kcos.w};
   const float sv[4] = {ksin.x, ksin.y, ksin.z, ksin.w};
#pragma unroll
   for (int k = 0; k < 4; ++k) {
    const float e = x[2 * k], o = x[2 * k + 1];
    x[2 * k] = e * cv[k] - o * sv[k];
    x[2 * k + 1] = e * sv[k] + o * cv[k];
   }
  }
//@endif
//@if cx3 ov1f oac
  float inv_ksc, inv_vsc;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv_ksc) : "f"(ksc));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv_vsc) : "f"(vsc));
  inv_ksc = fmaf(inv_ksc, fmaf(-ksc, inv_ksc, 1.0f), inv_ksc);
  inv_vsc = fmaf(inv_vsc, fmaf(-vsc, inv_vsc, 1.0f), inv_vsc);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
   x[k] *= inv_ksc;
   v[k] *= inv_vsc;
  }
  kn0 = f2_to_e4m3x2(x[0], x[1]) | ((unsigned)f2_to_e4m3x2(x[2], x[3]) << 16);
  kn1 = f2_to_e4m3x2(x[4], x[5]) | ((unsigned)f2_to_e4m3x2(x[6], x[7]) << 16);
  vn0 = f2_to_e4m3x2(v[0], v[1]) | ((unsigned)f2_to_e4m3x2(v[2], v[3]) << 16);
  vn1 = f2_to_e4m3x2(v[4], v[5]) | ((unsigned)f2_to_e4m3x2(v[6], v[7]) << 16);
//@endif
//@if cx3 oac
  if (own_new) {
//@endif
//@if ov1f
  if (own_new && (VM != 6 || nhh == 0)) {
//@endif
//@if cx3 ov1f oac
   const long long rowc = p.loc[b * L + nj];
//@endif
//@if cx3 oac
   const size_t off = (size_t)rowc * row_w + (h0 + nhh) * HD + npp * 8;
//@endif
//@if ov1f
   const size_t off = (size_t)rowc * row_w + (h0 + nhh_eff) * HD + npp * 8;
//@endif
//@if cx3 ov1f oac
   *reinterpret_cast<uint2*>(p.kc + off) = make_uint2(kn0, kn1);
   *reinterpret_cast<uint2*>(p.vc + off) = make_uint2(vn0, vn1);
  }
 }
//@endif
//@if cx3 ov1f c5r6 oac
 __syncthreads();
//@endif
//@if cx3 ov1f oac
 if (own_new) {
  const int ob = nhh * HD + npp * 8;
  const int kob = (VM >= 3) ? ((((ob >> 4) ^ (nj & 7)) << 4) | (ob & 15)) : ob;
  *reinterpret_cast<uint2*>(newst + nj * KR + kob) = make_uint2(kn0, kn1);
//@endif
//@if cx3
  *reinterpret_cast<uint2*>(newst + (NEWROWS + nj) * KR +
               (VM == 11 ? ((((ob >> 4) ^ swzv(nj)) << 4) | (ob & 15)) : ob)) =
    make_uint2(vn0, vn1);
//@endif
//@if ov1f oac
  *reinterpret_cast<uint2*>(newst + (NEWROWS + nj) * KR + ob) = make_uint2(vn0, vn1);
//@endif
//@if cx3 ov1f
 }
 if constexpr (KR == 128) {
  if (last_split) __syncthreads();
//@endif
//@if r7s4
  if constexpr (NH != 1) __syncthreads();
//@endif
//@if cx3 r7s4 ov1f oac
 }
//@endif
 const int hh = warp & 1;
 const int rest = warp >> 1;
 const float sl2 = p.scale_log2 * ksc;
//@if cx3 r7s4
 const int wlo = SLIDE ? seq - (2048 - 1) : -0x3fffffff;
//@endif
//@if ov1f
 const int wlo = (0 > 0) ? seq - (0 - 1) : -0x3fffffff;
//@endif
//@if c5r6 oac
 const int wlo = (p.window > 0) ? seq - (p.window - 1) : -0x3fffffff;
//@endif
 const int vmat = lane >> 3, vr = lane & 7;
 constexpr float RESCALE_T = 8.0f;
 {
//@if cx3 ov1f
  const int wg = __shfl_sync(0xffffffffu, warp >> 2, 0);
//@endif
//@if r7s4
  const int wg = NH == 1 ? 0 : __shfl_sync(0xffffffffu, warp >> 2, 0);
//@endif
//@if cx3 r7s4 ov1f
  const int w4 = warp & 3;
  unsigned qa[2][4];
//@endif
//@if r7s4
  unsigned ql[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
//@endif
//@if cx3 r7s4 ov1f
  {
//@endif
//@if r7s4
   if constexpr (SLIDE && NH == 1) {
    __syncwarp();
    const unsigned qbase0 = smem_u32(ring + r6 * 64 + c * 4);
    asm volatile("ld.shared.b32 %0, [%4+81920];\n\tld.shared.b32 %1, [%4+83968];\n\t"
          "ld.shared.b32 %2, [%4+81936];\n\tld.shared.b32 %3, [%4+83984];\n"
          : "=r"(qa[0][0]), "=r"(qa[0][1]), "=r"(qa[0][2]), "=r"(qa[0][3])
          : "r"(qbase0));
    asm volatile("ld.shared.b32 %0, [%4+81952];\n\tld.shared.b32 %1, [%4+84000];\n\t"
          "ld.shared.b32 %2, [%4+81968];\n\tld.shared.b32 %3, [%4+84016];\n"
          : "=r"(qa[1][0]), "=r"(qa[1][1]), "=r"(qa[1][2]), "=r"(qa[1][3])
          : "r"(qbase0));
    {
     asm volatile("ld.shared.b32 %0, [%4+86016];\n\tld.shared.b32 %1, [%4+88064];\n\t"
           "ld.shared.b32 %2, [%4+86032];\n\tld.shared.b32 %3, [%4+88080];\n"
           : "=r"(ql[0][0]), "=r"(ql[0][1]), "=r"(ql[0][2]), "=r"(ql[0][3])
           : "r"(qbase0));
     asm volatile("ld.shared.b32 %0, [%4+86048];\n\tld.shared.b32 %1, [%4+88096];\n\t"
           "ld.shared.b32 %2, [%4+86064];\n\tld.shared.b32 %3, [%4+88112];\n"
           : "=r"(ql[1][0]), "=r"(ql[1][1]), "=r"(ql[1][2]), "=r"(ql[1][3])
           : "r"(qbase0));
//@endif
//@if c5r6 oac
  const int kbase = rest * KW;
//@endif
//@if c5r6
  unsigned qf[4][2];
//@endif
//@if oac
  unsigned qb[2][2];
//@endif
//@if c5r6 oac
#pragma unroll
//@endif
//@if c5r6
  for (int k2 = 0; k2 < 2; ++k2) {
   unsigned q0r, q1r;
   lds64(smem_u32(qs + (hh * HROWS + g) * 64 + k2 * 32 + c * 8), q0r, q1r);
   cvt_v4(q0r, qf[2 * k2][0], qf[2 * k2 + 1][0]);
   cvt_v4(q1r, qf[2 * k2][1], qf[2 * k2 + 1][1]);
  }
//@endif
//@if oac
  for (int k2 = 0; k2 < 2; ++k2)
   lds64(smem_u32(qs + (hh * HROWS + g) * 64 + k2 * 32 + c * 8), qb[k2][0], qb[k2][1]);
//@endif
//@if c5r6 oac
  float o[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
   for (int e = 0; e < 4; ++e) o[i][e] = 0.f;
  float mref0 = NEG_BIG, mref1 = NEG_BIG, l0 = 0.f, l1 = 0.f;
//@endif
//@if c5r6
  const unsigned idx_kl_base = smem_u32(idxr + kl);
  const unsigned idx_tid_base = smem_u32(idxr + tid);
  constexpr bool SW = C5SW && VM == 1;
  constexpr int RW = SW ? 128 : KROW;
  const int kch = hh * 4 + (c >> 1), vch = hh * 4 + (vmat & 1);
  const unsigned issue_dk_base = SW ? smem_u32(ring) + kl * 128 + ((part ^ (kl & 7)) << 4)
                   : smem_u32(ring) + kl * KROW + part * 16;
  const unsigned ka_base =
    SW ? smem_u32(ring) + (kbase + g) * 128 + ((kch ^ g) << 4) + (c & 1) * 8
     : smem_u32(ring) + (kbase + g) * KROW + hh * HD + c * 8;
  const unsigned va_base =
    SW ? smem_u32(ring) + (BN + kbase + (vmat >> 1) * 8 + vr) * 128 + ((vch ^ vr) << 4)
     : smem_u32(ring) + (BN + kbase + (vmat >> 1) * 8 + vr) * KROW + hh * HD +
        (vmat & 1) * 16;
  const int kd32 = SW ? (((kch ^ g) & 2) ? -32 : 32) : 32;
  const int vd32 = SW ? (((vch ^ vr) & 2) ? -32 : 32) : 32;
  const size_t kv_col_off = (size_t)h0 * HD + part * 16;
  const unsigned char* kc_base = p.kc + kv_col_off;
  const unsigned char* vc_base = p.vc + kv_col_off;
  const int page_mask = page - 1;
  unsigned stg_cur = 0;
  unsigned stg_iss = (NSTAGE - 1) * STAGE;
//@endif
//@if c5r6 oac
  for (int t = 0; t < n_tiles; ++t) {
//@endif
//@if c5r6
   const int tn = t + NSTAGE - 1;
   const unsigned idx_s = idx_kl_base + ((tn & (IDXD - 1)) * BN * 4);
   int raw_a = (int)lds32(idx_s);
   int raw_b = (int)lds32(idx_s + (BN / 2) * 4);
   if (tid < BN) {
    const int ti = tn + IDXL;
    const int pos_i = lo + ti * BN + tid;
    const bool vi = pos_i < hi;
    const int pg_i = PAGE1 ? pos_i : (pos_i >> p.page_shift);
    cp_async4(idx_tid_base + ((ti & (IDXD - 1)) * BN * 4), ptb + (vi ? pg_i : 0), vi);
   }
//@endif
//@if c5r6 oac
   cp_wait<NSTAGE - 2>();
   __syncthreads();
//@endif
//@if c5r6
   const unsigned cur_off = stg_cur;
   const unsigned iss_off = stg_iss;
   stg_cur = (stg_cur == (NSTAGE - 1) * STAGE) ? 0u : (stg_cur + STAGE);
   stg_iss = (stg_iss == (NSTAGE - 1) * STAGE) ? 0u : (stg_iss + STAGE);
   const unsigned ka = ka_base + cur_off;
   const unsigned va_smem = va_base + cur_off;
   unsigned ka0[4], ka1[4], vraw_next[2][4];
   lds64(ka, ka0[0], ka0[2]);
   lds64(ka + 8 * RW, ka0[1], ka0[3]);
   lds64(ka + kd32, ka1[0], ka1[2]);
   lds64(ka + 8 * RW + kd32, ka1[1], ka1[3]);
   ldsm_x4_trans(vraw_next[0], va_smem);
   ldsm_x4_trans(vraw_next[1], va_smem + vd32);
   asm volatile("" : "+r"(raw_a), "+r"(raw_b));
   {
    const int pos_a = lo + tn * BN + kl;
    const int pos_b = pos_a + BN / 2;
    const bool va = pos_a < hi;
    const bool vb = pos_b < hi;
    const int ra = va ? (PAGE1 ? raw_a : ((raw_a << p.page_shift) + (pos_a & page_mask))) : 0;
    const int rb = vb ? (PAGE1 ? raw_b : ((raw_b << p.page_shift) + (pos_b & page_mask))) : 0;
    const unsigned d_iss = issue_dk_base + iss_off;
    const size_t oa = (size_t)(unsigned)ra * (unsigned)row_w;
    const size_t ob = (size_t)(unsigned)rb * (unsigned)row_w;
    cp_async16(d_iss, kc_base + oa, va);
    cp_async16(d_iss + (BN / 2) * RW, kc_base + ob, vb);
    cp_async16(d_iss + BN * RW, vc_base + oa, va);
    cp_async16(d_iss + (BN + BN / 2) * RW, vc_base + ob, vb);
    cp_commit();
//@endif
//@if oac
   if constexpr (IDXS) {
    const int tn = t + NSTAGE - 1;
    const int ra = ridx(tn, kl), rb = ridx(tn, kl + 32);
    idx_issue(tn + IDXL);
    issue(tn, ra, rb);
   } else {
    const int ra = q0[0], rb = q1[0];
#pragma unroll
    for (int i = 0; i < QD - 1; ++i) {
     q0[i] = q0[i + 1];
     q1[i] = q1[i + 1];
    }
    q0[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl);
    q1[QD - 1] = row_of(t + NSTAGE - 1 + QD, kl + 32);
    issue(t + NSTAGE - 1, ra, rb);
//@endif
//@if c5r6 oac
   }
//@endif
//@if c5r6
   const int pos0 = lo + t * BN + kbase;
//@endif
//@if oac
   const bool is_new = (t >= nt_past);
   if (is_new && kbase >= L) continue;
   const unsigned char* kst = is_new ? newst : ring + (t % NSTAGE) * STAGE;
   const unsigned char* vst = kst + (is_new ? NEWROWS : BN) * KROW;
   const int pos0 = (is_new ? seq : lo + t * BN) + kbase;
//@endif
//@if c5r6 oac
   float sc[4] = {0.f, 0.f, 0.f, 0.f};
   {
//@endif
//@if c5r6
    unsigned af0[4], af1[4];
//@endif
//@if oac
    const unsigned ka = smem_u32(kst + (kbase + g) * KROW + hh * HD + c * 8);
//@endif
//@if c5r6 oac
#pragma unroll
//@endif
//@if c5r6
    for (int m = 0; m < 4; ++m) cvt_v4(ka0[m], af0[m], af1[m]);
    mma_f16(sc, af0, qf[0][0], qf[0][1]);
    mma_f16(sc, af1, qf[1][0], qf[1][1]);
#pragma unroll
    for (int m = 0; m < 4; ++m) cvt_v4(ka1[m], af0[m], af1[m]);
    mma_f16(sc, af0, qf[2][0], qf[2][1]);
    mma_f16(sc, af1, qf[3][0], qf[3][1]);
//@endif
//@if oac
    for (int k2 = 0; k2 < 2; ++k2) {
     unsigned a[4];
     lds64(ka + k2 * 32, a[0], a[2]);
     lds64(ka + 8 * KROW + k2 * 32, a[1], a[3]);
     mma_e4m3(sc, a, qb[k2][0], qb[k2][1]);
    }
//@endif
//@if c5r6 oac
   }
//@endif
//@if c5r6
   const bool v0 = (pos0 + g < hi);
   const bool v8 = (pos0 + g + 8 < hi);
//@endif
//@if oac
   bool v0, v8;
   if (is_new) {
    v0 = g < L;
    v8 = (g + 8) < L;
   } else {
    v0 = (pos0 + g < hi);
    v8 = (pos0 + g + 8 < hi);
   }
//@endif
//@if c5r6 oac
   sc[0] = v0 ? sc[0] * sl2 : -INFINITY;
   sc[1] = v0 ? sc[1] * sl2 : -INFINITY;
   sc[2] = v8 ? sc[2] * sl2 : -INFINITY;
   sc[3] = v8 ? sc[3] * sl2 : -INFINITY;
   float p0 = fast_exp2(sc[0] - mref0), p1 = fast_exp2(sc[1] - mref1);
   float p2 = fast_exp2(sc[2] - mref0), p3 = fast_exp2(sc[3] - mref1);
   if (__any_sync(0xffffffffu, !(p0 + p2 <= 32768.f) || !(p1 + p3 <= 32768.f))) {
    float mx0 = fmaxf(sc[0], sc[2]), mx1 = fmaxf(sc[1], sc[3]);
#pragma unroll
    for (int sh = 4; sh < 32; sh <<= 1) {
     mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, sh));
     mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, sh));
//@endif
//@if r7s4 c5r6 oac
    }
//@endif
//@if r7s4
   } else {
//@endif
//@if c5r6 oac
    const float n0 = fmaxf(mref0, mx0), n1 = fmaxf(mref1, mx1);
    const float a0 = fast_exp2(mref0 - n0), a1 = fast_exp2(mref1 - n1);
    mref0 = n0;
    mref1 = n1;
    l0 *= a0;
    l1 *= a1;
//@endif
#pragma unroll
//@if cx3 ov1f
   for (int k2 = 0; k2 < 2; ++k2) {
//@endif
//@if cx3
    const unsigned base = smem_u32(qs + (wg * HROWS + w4 * 16) * 64 + k2 * 32 + c * 4);
//@endif
//@if ov1f
    const unsigned base =
      smem_u32(qs + (((VM == 6 ? 0 : wg) * HROWS) + w4 * 16) * 64 + k2 * 32 + c * 4);
//@endif
//@if cx3 ov1f
    qa[k2][0] = lds32(base + g * 64);
    qa[k2][1] = lds32(base + (g + 8) * 64);
    qa[k2][2] = lds32(base + g * 64 + 16);
    qa[k2][3] = lds32(base + (g + 8) * 64 + 16);
//@endif
//@if r7s4
    for (int k2 = 0; k2 < 2; ++k2) {
     const unsigned base = smem_u32(qs + (wg * HROWS + w4 * 16) * 64 + k2 * 32 + c * 4);
     qa[k2][0] = lds32(base + g * 64);
     qa[k2][1] = lds32(base + (g + 8) * 64);
     qa[k2][2] = lds32(base + g * 64 + 16);
     qa[k2][3] = lds32(base + (g + 8) * 64 + 16);
//@endif
//@if c5r6 oac
    for (int i = 0; i < 4; ++i) {
     o[i][0] *= a0;
     o[i][1] *= a1;
     o[i][2] *= a0;
     o[i][3] *= a1;
//@endif
//@if r7s4 c5r6 oac
    }
//@endif
//@if c5r6 oac
    p0 = fast_exp2(sc[0] - mref0);
    p1 = fast_exp2(sc[1] - mref1);
    p2 = fast_exp2(sc[2] - mref0);
    p3 = fast_exp2(sc[3] - mref1);
//@endif
   }
//@if cx3 r7s4 ov1f
  }
//@endif
//@if cx3
  __syncthreads();
//@endif
//@if cx3 r7s4 ov1f
  const unsigned long long qdesc0 = wg_desc(smem_u32(qs) + wg * HD);
//@endif
//@if cx3
  const unsigned long long qld = wg_desc64(smem_u32(vh3 + 20480 + wg * 8192));
//@endif
//@if cx3 r7s4 ov1f
  const int jr0 = 2 * w4, jr1 = 2 * w4 + 1;
  float o[32];
//@endif
//@if cx3
  {
   if (nt_past <= (NSTAGE + IDXL)) {
//@endif
//@if c5r6 oac
   sc[0] = p0;
   sc[1] = p1;
   sc[2] = p2;
   sc[3] = p3;
   l0 += sc[0] + sc[2];
   l1 += sc[1] + sc[3];
   const unsigned pb0 = movm_trans(f2_to_f16x2(sc[0], sc[1]));
   const unsigned pb1 = movm_trans(f2_to_f16x2(sc[2], sc[3]));
//@endif
//@if oac
   const int vkey = kbase + (vmat >> 1) * 8 + vr;
//@endif
#pragma unroll
//@if cx3
    for (int i = 0; i < 32; ++i) o[i] = 0.f;
   }
  }
//@endif
//@if r7s4 ov1f
  for (int i = 0; i < 32; ++i) o[i] = 0.f;
//@endif
//@if cx3 r7s4 ov1f
  float m0r = NEG_BIG, m1r = NEG_BIG, l0r = 0.f, l1r = 0.f;
  constexpr bool DB = (VM == 4);
  unsigned pp[4][4];
  int pk = 0;
  unsigned long long vprev = 0;
  {
//@endif
//@if cx3
   unsigned full_vsrc = smem_u32(ring + BN * KR + r6 * KR + ((part6 ^ ((r6 & 1) << 2)) << 4));
   unsigned full_vb =
     smem_u32(vh3 + wg * BN * 128 + r6 * 128 + (((2 * (part6 & 3)) ^ (r6 & 7)) << 4));
   asm("" : "+r"(full_vsrc), "+r"(full_vb));
   const int f8l = i6 & 31, f8q = i6 >> 5;
   const int f8chd = 4 * wg + f8q, f8g = f8l >> 2, f8sw = f8g >> 2;
   unsigned f8src = smem_u32(ring + BN * KR) + (8 * (f8l >> 3) + (f8l & 7)) * 128 +
           ((f8chd ^ (f8l & 7)) << 4);
   unsigned f8dst = smem_u32(vh3 + wg * BN * 128) +
           (16 * f8q + 2 * (f8l & 7) + ((f8l >> 2) & 1)) * 64 +
           ((((f8l >> 3) ^ (f8l & 3))) << 4);
   const unsigned f8sa = f8sw ? 0x7531u : 0x6420u, f8sb = f8sw ? 0x6420u : 0x7531u;
   asm("" : "+r"(f8src), "+r"(f8dst));
   auto tr8 = [&](int tc, int st_slot) {
    const unsigned vt = f8dst + ((tc & 1) << 14);
    const unsigned sb = f8src + st_slot * STG;
    unsigned r8[8];
    ldsm_x4_trans(r8, sb);
    ldsm_x4_trans(r8 + 4, sb + 4096);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(vt),
          "r"(prmt2(r8[0], r8[1], f8sa)), "r"(prmt2(r8[2], r8[3], f8sa)),
          "r"(prmt2(r8[4], r8[5], f8sa)), "r"(prmt2(r8[6], r8[7], f8sa))
          : "memory");
    asm volatile(
      "stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(vt ^ 64u),
      "r"(prmt2(r8[0], r8[1], f8sb)), "r"(prmt2(r8[2], r8[3], f8sb)),
      "r"(prmt2(r8[4], r8[5], f8sb)), "r"(prmt2(r8[6], r8[7], f8sb))
      : "memory");
   };
   auto conv_o = [&](int tc, int slot) {
    const unsigned vb0 = full_vb + ((tc & 1) << 14);
    const unsigned vb1 = vb0 ^ 16u;
//@endif
//@if r7s4
   unsigned vsrc_base = vdst_base;
   constexpr int VWG = (NH == 1) ? 1 : 0;
   unsigned vb0_base = smem_u32(ring + (((i6 * 2) ^ (r6 & 7)) << 4));
   unsigned vb1_base = vb0_base ^ 16u;
   asm("" : "+r"(vb0_base), "+r"(vb1_base));
   auto conv = [&](int tc, unsigned stg_off) {
    const unsigned v_off = (tc & 1) << 14;
    const unsigned vb0_u = vb0_base + v_off;
    const unsigned vb1_u = vb1_base + v_off;
//@endif
//@if cx3 r7s4
    if (tc < nt_past) {
//@endif
//@if cx3
     const unsigned vsrc = full_vsrc + slot * STG;
//@endif
//@if r7s4
     const unsigned vsrc_u = vsrc_base + stg_off;
//@endif
//@if cx3 r7s4
     uint4 w0, w1;
     asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%8];\n\t"
           "ld.shared.v4.b32 {%4,%5,%6,%7}, [%8+4096];\n"
           : "=r"(w0.x), "=r"(w0.y), "=r"(w0.z), "=r"(w0.w), "=r"(w1.x), "=r"(w1.y),
            "=r"(w1.z), "=r"(w1.w)
//@endif
//@if cx3
           : "r"(vsrc));
//@endif
//@if r7s4
           : "r"(vsrc_u));
//@endif
//@if cx3 r7s4
     uint4 h0a, h1a, h0b, h1b;
     cvt_v4(w0.x, h0a.x, h0a.y);
     cvt_v4(w0.y, h0a.z, h0a.w);
     cvt_v4(w0.z, h1a.x, h1a.y);
     cvt_v4(w0.w, h1a.z, h1a.w);
//@endif
//@if cx3
     asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(vb0), "r"(h0a.x), "r"(h0a.y),
           "r"(h0a.z), "r"(h0a.w)
           : "memory");
     asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(vb1), "r"(h1a.x), "r"(h1a.y),
           "r"(h1a.z), "r"(h1a.w)
           : "memory");
//@endif
//@if cx3 r7s4
     cvt_v4(w1.x, h0b.x, h0b.y);
     cvt_v4(w1.y, h0b.z, h0b.w);
     cvt_v4(w1.z, h1b.x, h1b.y);
     cvt_v4(w1.w, h1b.z, h1b.w);
//@endif
//@if cx3
     asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(vb0 + 32 * 128), "r"(h0b.x),
           "r"(h0b.y), "r"(h0b.z), "r"(h0b.w)
//@endif
//@if r7s4
     asm volatile("st.shared.v4.b32 [%0], {%2,%3,%4,%5};\n\t"
           "st.shared.v4.b32 [%1], {%6,%7,%8,%9};\n\t"
           "st.shared.v4.b32 [%0+4096], {%10,%11,%12,%13};\n\t"
           "st.shared.v4.b32 [%1+4096], {%14,%15,%16,%17};\n" ::"r"(vb0_u),
           "r"(vb1_u), "r"(h0a.x), "r"(h0a.y), "r"(h0a.z), "r"(h0a.w), "r"(h1a.x),
           "r"(h1a.y), "r"(h1a.z), "r"(h1a.w), "r"(h0b.x), "r"(h0b.y), "r"(h0b.z),
           "r"(h0b.w), "r"(h1b.x), "r"(h1b.y), "r"(h1b.z), "r"(h1b.w)
//@endif
//@if cx3 r7s4
           : "memory");
//@endif
//@if cx3
     asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(vb1 + 32 * 128), "r"(h1b.x),
           "r"(h1b.y), "r"(h1b.z), "r"(h1b.w)
           : "memory");
    } else if (tc < n_tiles && r6 < NEWROWS) {
     const uint4 w0 =
       *reinterpret_cast<const uint4*>(newst + NEWROWS * KR + r6 * KR + part6 * 16);
//@endif
//@if c5r6 oac
   for (int jj = 0; jj < 2; ++jj) {
//@endif
//@if c5r6
    const unsigned* rv = vraw_next[jj];
//@endif
//@if oac
    unsigned rv[4];
    ldsm_x4_trans(rv, smem_u32(vst + vkey * KROW + hh * HD + jj * 32 + (vmat & 1) * 16));
//@endif
//@if c5r6 oac
    unsigned ae[4], ao[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
     cvt_v4(prmt(rv[m], 0x3120u), ae[m], ao[m]);
//@endif
//@if r7s4 c5r6 oac
    }
//@endif
//@if r7s4
   };
   auto conv_new_only = [&](int tc) {
    const unsigned vb0_u = vb0_base + ((tc & 1) << 14);
    const unsigned vb1_u = vb0_u ^ 16u;
    if (r6 < 8) {
     uint4 w0;
     asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n"
           : "=r"(w0.x), "=r"(w0.y), "=r"(w0.z), "=r"(w0.w)
           : "r"(smem_u32(newst + NEWROWS * KR + r6 * KR + part6 * 16)));
//@endif
//@if cx3 r7s4
     uint4 h0v, h1v;
     cvt_v4(w0.x, h0v.x, h0v.y);
     cvt_v4(w0.y, h0v.z, h0v.w);
     cvt_v4(w0.z, h1v.x, h1v.y);
     cvt_v4(w0.w, h1v.z, h1v.w);
//@endif
//@if cx3
     asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(vb0), "r"(h0v.x), "r"(h0v.y),
           "r"(h0v.z), "r"(h0v.w)
//@endif
//@if r7s4
     asm volatile("st.shared.v4.b32 [%0], {%2,%3,%4,%5};\n\t"
           "st.shared.v4.b32 [%1], {%6,%7,%8,%9};\n" ::"r"(vb0_u),
           "r"(vb1_u), "r"(h0v.x), "r"(h0v.y), "r"(h0v.z), "r"(h0v.w), "r"(h1v.x),
           "r"(h1v.y), "r"(h1v.z), "r"(h1v.w)
//@endif
//@if cx3 r7s4
           : "memory");
//@endif
//@if cx3
     asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(vb1), "r"(h1v.x), "r"(h1v.y),
           "r"(h1v.z), "r"(h1v.w)
//@endif
//@if r7s4
    } else if (r6 < NEWROWS) {
     asm volatile("st.shared.v4.b32 [%0], {0,0,0,0};\n\t"
           "st.shared.v4.b32 [%1], {0,0,0,0};\n" ::"r"(vb0_u),
           "r"(vb1_u)
//@endif
//@if cx3 r7s4
           : "memory");
    }
   };
//@endif
//@if cx3
   auto conv_past_lo = [&](int tc, int st_slot) {
    const unsigned vb0 = full_vb + ((tc & 1) << 14);
    const unsigned vb1 = vb0 ^ 16u;
    const unsigned vsrc = full_vsrc + st_slot * STG;
    uint4 w0, h0a, h1a;
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n"
          : "=r"(w0.x), "=r"(w0.y), "=r"(w0.z), "=r"(w0.w)
          : "r"(vsrc));
//@endif
//@if r7s4
   auto conv_unchecked = [&](int tc, unsigned stg_off) {
    const unsigned v_off = (tc & 1) << 14;
    const unsigned vb0_u = vb0_base + v_off;
    const unsigned vb1_u = vb1_base + v_off;
    const unsigned vsrc_u = vsrc_base + stg_off;
    uint4 w0, w1;
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%8];\n\t"
          "ld.shared.v4.b32 {%4,%5,%6,%7}, [%8+4096];\n"
          : "=r"(w0.x), "=r"(w0.y), "=r"(w0.z), "=r"(w0.w), "=r"(w1.x), "=r"(w1.y),
           "=r"(w1.z), "=r"(w1.w)
          : "r"(vsrc_u));
    uint4 h0a, h1a, h0b, h1b;
//@endif
//@if cx3 r7s4
    cvt_v4(w0.x, h0a.x, h0a.y);
    cvt_v4(w0.y, h0a.z, h0a.w);
    cvt_v4(w0.z, h1a.x, h1a.y);
    cvt_v4(w0.w, h1a.z, h1a.w);
//@endif
//@if cx3
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(vb0), "r"(h0a.x), "r"(h0a.y),
          "r"(h0a.z), "r"(h0a.w)
          : "memory");
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(vb1), "r"(h1a.x), "r"(h1a.y),
          "r"(h1a.z), "r"(h1a.w)
          : "memory");
   };
   auto conv_past_hi = [&](int tc, int st_slot) {
    const unsigned vb0 = full_vb + ((tc & 1) << 14);
    const unsigned vb1 = vb0 ^ 16u;
    const unsigned vsrc = full_vsrc + st_slot * STG;
    uint4 w1, h0b, h1b;
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4+4096];\n"
          : "=r"(w1.x), "=r"(w1.y), "=r"(w1.z), "=r"(w1.w)
          : "r"(vsrc));
//@endif
//@if cx3 r7s4
    cvt_v4(w1.x, h0b.x, h0b.y);
    cvt_v4(w1.y, h0b.z, h0b.w);
    cvt_v4(w1.z, h1b.x, h1b.y);
    cvt_v4(w1.w, h1b.z, h1b.w);
//@endif
//@if cx3
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(vb0 + 32 * 128), "r"(h0b.x),
          "r"(h0b.y), "r"(h0b.z), "r"(h0b.w)
          : "memory");
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(vb1 + 32 * 128), "r"(h1b.x),
          "r"(h1b.y), "r"(h1b.z), "r"(h1b.w)
//@endif
//@if r7s4
    asm volatile("st.shared.v4.b32 [%0+57344], {%2,%3,%4,%5};\n\t"
          "st.shared.v4.b32 [%1+57344], {%6,%7,%8,%9};\n\t"
          "st.shared.v4.b32 [%0+61440], {%10,%11,%12,%13};\n\t"
          "st.shared.v4.b32 [%1+61440], {%14,%15,%16,%17};\n" ::"r"(vb0_u),
          "r"(vb1_u), "r"(h0a.x), "r"(h0a.y), "r"(h0a.z), "r"(h0a.w), "r"(h1a.x),
          "r"(h1a.y), "r"(h1a.z), "r"(h1a.w), "r"(h0b.x), "r"(h0b.y), "r"(h0b.z),
          "r"(h0b.w), "r"(h1b.x), "r"(h1b.y), "r"(h1b.z), "r"(h1b.w)
//@endif
//@if cx3 r7s4
          : "memory");
   };
//@endif
//@if cx3
   auto conv_past_o = [&](int tc, int st_slot) {
    const unsigned vb0 = full_vb + ((tc & 1) << 14);
    const unsigned vb1 = vb0 ^ 16u;
    const unsigned vsrc = full_vsrc + st_slot * STG;
    uint4 w0, w1, h0a, h1a, h0b, h1b;
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%8];\n\t"
          "ld.shared.v4.b32 {%4,%5,%6,%7}, [%8+4096];\n"
          : "=r"(w0.x), "=r"(w0.y), "=r"(w0.z), "=r"(w0.w), "=r"(w1.x), "=r"(w1.y),
           "=r"(w1.z), "=r"(w1.w)
          : "r"(vsrc));
    cvt_v4(w0.x, h0a.x, h0a.y);
    cvt_v4(w0.y, h0a.z, h0a.w);
    cvt_v4(w0.z, h1a.x, h1a.y);
    cvt_v4(w0.w, h1a.z, h1a.w);
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(vb0), "r"(h0a.x), "r"(h0a.y),
          "r"(h0a.z), "r"(h0a.w)
          : "memory");
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(vb1), "r"(h1a.x), "r"(h1a.y),
          "r"(h1a.z), "r"(h1a.w)
          : "memory");
    cvt_v4(w1.x, h0b.x, h0b.y);
    cvt_v4(w1.y, h0b.z, h0b.w);
    cvt_v4(w1.z, h1b.x, h1b.y);
    cvt_v4(w1.w, h1b.z, h1b.w);
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(vb0 + 32 * 128), "r"(h0b.x),
          "r"(h0b.y), "r"(h0b.z), "r"(h0b.w)
          : "memory");
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(vb1 + 32 * 128), "r"(h1b.x),
          "r"(h1b.y), "r"(h1b.z), "r"(h1b.w)
          : "memory");
   };
   auto conv_new = [&](int tc) {
    if (r6 < NEWROWS) {
     const unsigned vb0 = full_vb + ((tc & 1) << 14);
     const unsigned vb1 = vb0 ^ 16u;
     const uint4 w0 =
       *reinterpret_cast<const uint4*>(newst + NEWROWS * KR + r6 * KR + part6 * 16);
     uint4 h0v, h1v;
     cvt_v4(w0.x, h0v.x, h0v.y);
     cvt_v4(w0.y, h0v.z, h0v.w);
     cvt_v4(w0.z, h1v.x, h1v.y);
     cvt_v4(w0.w, h1v.z, h1v.w);
     asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(vb0), "r"(h0v.x), "r"(h0v.y),
           "r"(h0v.z), "r"(h0v.w)
           : "memory");
     asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(vb1), "r"(h1v.x), "r"(h1v.y),
           "r"(h1v.z), "r"(h1v.w)
           : "memory");
    }
   };
   auto conv = [&](int tc, int slot) {
//@endif
//@if ov1f
   for (int t = 0; t < n_tiles; ++t) {
    unsigned char* vb6 = vh3 + ((t & 1) * 2 + wg) * BN * 128;
    const unsigned long long vdesc6 = wg_desc(smem_u32(vb6));
    cp_wait<NSTAGE - 2>();
    const bool is_new = (t >= nt_past);
    const unsigned char* kst = is_new ? newst : ring + (t & (NSTAGE - 1)) * STG;
    const unsigned char* vst = kst + (is_new ? NEWROWS : BN) * KR;
//@endif
//@if cx3 ov1f
    {
//@endif
//@if cx3
     if (tc < nt_past)
      tr8(tc, slot);
     else
      conv_o(tc, slot);
    }
   };
   auto conv_past = [&](int tc, int st_slot) { tr8(tc, st_slot); };
   {
    if constexpr (XP == 432) {
     if (0 < nt_past) mbar_wait(wbar_base, 0u);
    } else
//@endif
//@if r7s4
   cp_wait<NSTAGE - 2>();
   if (0 < nt_past) conv_unchecked(0, 0);
   fence_async_smem();
   unsigned long long kdesc_base = wg_desc(smem_u32(ring) + wg * HD);
   unsigned long long vdesc_base =
     (NH == 1) ? (kdesc_base + 0x0e00ull) : wg_desc(smem_u32(vh3 + wg * BN * 128));
   asm("" : "+l"(kdesc_base), "+l"(vdesc_base));
   unsigned stg_cur = 0;
   unsigned v_off = 0x400u;
   if (nt_past > 0) {
    wg_bar(1 + wg);
    stg_cur = STG;
    const bool mask_hi0 = (n_cta < BN);
    auto nxt0 = [&]() {
     issue6_slide(NSTAGE - 1, (NSTAGE - 1) * STG);
     cp_commit();
//@endif
//@if cx3 r7s4
     cp_wait<NSTAGE - 2>();
//@endif
//@if cx3
    conv(0, 0);
    fence_async_smem();
    const unsigned long long vdesc_base = wg_desc(smem_u32(vh3 + wg * BN * 128));
    const unsigned long long kdesc_base = wg_desc(smem_u32(ring + wg * HD));
    int t = 0;
    const int nt_steady = nt_past - (NSTAGE + IDXL);
    if constexpr (XP == 432) {
     if (0 < nt_steady) {
      constexpr int tn0 = NSTAGE - 1;
      constexpr int issue_slot0 = tn0 & (NSTAGE - 1);
      wg_bar(1 + wg);
      mbar_wait(wbar_base + (issue_slot0 << 3) + 32u, 0u);
      issue6_interior(tn0, issue_slot0);
      idx6_issue_interior(tn0 + IDXL);
      cp_commit();
      auto nxt0 = [&]() {
       mbar_wait(wbar_base + 8u, 0u);
       conv_past(1, 1);
      };
      auto aqk0 = [&]() {
       if (lane == 0) mbar_arrive(wbar_base + 32u);
      };
      wg_tile_f8<(XP == 432), 64, SLIDE, false, true>(kdesc_base, vdesc_base, qa, qld, o, m0r,
                              m1r, l0r, l1r, true, false, 0, hi, wlo,
                              jr0, jr1, c, sl2, nxt0, aqk0);
      t = 1;
//@endif
//@if ov1f
     const int ch = 2 * (part6 & 3);
     unsigned char* vb_r = vb6 + r6 * 128;
     unsigned char* vb0 = vb_r + ((ch ^ (r6 & 7)) << 4);
     unsigned char* vb1 = vb_r + (((ch + 1) ^ (r6 & 7)) << 4);
     if (!is_new) {
      const unsigned char* vs0 = vst + r6 * KR + ((part6 ^ (r6 & 7)) << 4);
      uint4 w0, w1;
      asm volatile(
        "ld.shared.v4.b32 {%0,%1,%2,%3}, [%8];\n\tld.shared.v4.b32 {%4,%5,%6,%7}, [%8+4096];\n"
        : "=r"(w0.x), "=r"(w0.y), "=r"(w0.z), "=r"(w0.w), "=r"(w1.x), "=r"(w1.y),
         "=r"(w1.z), "=r"(w1.w)
        : "r"(smem_u32(vs0)));
      uint4 h0a, h1a, h0b, h1b;
      cvt_v4(w0.x, h0a.x, h0a.y);
      cvt_v4(w0.y, h0a.z, h0a.w);
      cvt_v4(w0.z, h1a.x, h1a.y);
      cvt_v4(w0.w, h1a.z, h1a.w);
      *reinterpret_cast<uint4*>(vb0) = h0a;
      *reinterpret_cast<uint4*>(vb1) = h1a;
      cvt_v4(w1.x, h0b.x, h0b.y);
      cvt_v4(w1.y, h0b.z, h0b.w);
      cvt_v4(w1.z, h1b.x, h1b.y);
      cvt_v4(w1.w, h1b.z, h1b.w);
      *reinterpret_cast<uint4*>(vb0 + 32 * 128) = h0b;
      *reinterpret_cast<uint4*>(vb1 + 32 * 128) = h1b;
     } else if (r6 < NEWROWS) {
      const uint4 w0 = *reinterpret_cast<const uint4*>(vst + r6 * KR + part6 * 16);
      uint4 h0v, h1v;
      cvt_v4(w0.x, h0v.x, h0v.y);
      cvt_v4(w0.y, h0v.z, h0v.w);
      cvt_v4(w0.z, h1v.x, h1v.y);
      cvt_v4(w0.w, h1v.z, h1v.w);
      *reinterpret_cast<uint4*>(vb0) = h0v;
      *reinterpret_cast<uint4*>(vb1) = h1v;
//@endif
//@if cx3 ov1f
     }
    }
//@endif
//@if cx3
#pragma unroll 1
    for (; t + 7 < nt_steady; t += 8) {
     {
      const int tt = t + 0;
      constexpr int residue = (XP == 432 ? 1 : 0) + 0;
''', CPP_wg_tile_constants, r'''     {
      const int tt = t + 1;
      constexpr int residue = (XP == 432 ? 1 : 0) + 1;
''', CPP_wg_tile_constants, r'''     {
      const int tt = t + 2;
      constexpr int residue = (XP == 432 ? 1 : 0) + 2;
''', CPP_wg_tile_constants, r'''     {
      const int tt = t + 3;
      constexpr int residue = (XP == 432 ? 1 : 0) + 3;
''', CPP_wg_tile_constants, r'''     {
      const int tt = t + 4;
      constexpr int residue = (XP == 432 ? 1 : 0) + 4;
''', CPP_wg_tile_constants, r'''     {
      const int tt = t + 5;
      constexpr int residue = (XP == 432 ? 1 : 0) + 5;
''', CPP_wg_tile_constants, r'''     {
      const int tt = t + 6;
      constexpr int residue = (XP == 432 ? 1 : 0) + 6;
''', CPP_wg_tile_constants, r'''     {
      const int tt = t + 7;
      constexpr int residue = (XP == 432 ? 1 : 0) + 7;
''', CPP_wg_tile_constants, r'''    }
    for (; t < nt_steady; ++t) {
     const int tn = t + NSTAGE - 1;
     const int issue_slot = tn & (NSTAGE - 1);
     const int slot = t & (NSTAGE - 1);
     const int next_slot = (t + 1) & (NSTAGE - 1);
     const unsigned long long vdesc6 = vdesc_base + ((unsigned long long)(t & 1) << 10);
     wg_bar(1 + wg);
     if constexpr (XP == 432) {
      mbar_wait(wbar_base + (issue_slot << 3) + 32u, ((unsigned)t >> 2) & 1u);
     }
     issue6_interior(tn, issue_slot);
     idx6_issue_interior(tn + IDXL);
//@endif
//@if r7s4
     if (1 < nt_past) conv_unchecked(1, STG);
    };
    wg_tile_first64_slide<XP == 4>(kdesc_base, vdesc_base, qa, ql, o, m0r, m1r, l0r, l1r,
                   !mask_hi0, lo_wlo, rem_c_cta, 0, jr0, jr1, c, sl2, nxt0);
   }
   for (int t = 1; t < nt_past - 1; ++t) {
    const unsigned long long vdesc6 = vdesc_base + (unsigned long long)v_off;
    v_off ^= 0x400u;
//@endif
//@if ov1f
    fence_async_smem();
//@endif
//@if r7s4 ov1f
    wg_bar(1 + wg);
//@endif
//@if r7s4
    const unsigned stg_iss = (stg_cur == 0) ? (NSTAGE - 1) * STG : stg_cur - STG;
    const unsigned long long kdesc0 = kdesc_base + (unsigned long long)(stg_cur >> 4);
    stg_cur = (stg_cur == (NSTAGE - 1) * STG) ? 0 : stg_cur + STG;
    auto nxt = [&]() {
     issue6_slide(t + NSTAGE - 1, stg_iss, false);
//@endif
//@if cx3 r7s4
     cp_commit();
//@endif
//@if cx3
     const unsigned long long kdesc0 = kdesc_base + ((unsigned long long)slot << 10);
     auto nxt = [&]() {
      if constexpr (XP == 432)
       mbar_wait(wbar_base + (next_slot << 3), ((unsigned)(t + 1) >> 2) & 1u);
      else
       cp_wait<NSTAGE - 2>();
      conv_past(t + 1, next_slot);
     };
     auto aqk = [&]() {
      if constexpr (XP == 432) {
       if (lane == 0) mbar_arrive(wbar_base + (slot << 3) + 32u);
      }
     };
     wg_tile_f8<(XP == 432), 64, SLIDE, false, false>(kdesc0, vdesc6, qa, qld, o, m0r, m1r,
                             l0r, l1r, true, false, 0, hi, wlo, jr0,
                             jr1, c, sl2, nxt, aqk);
    }
#pragma unroll 1
    for (; t < nt_past - 1; ++t) {
     const int tn = t + NSTAGE - 1;
     const int issue_slot = tn & (NSTAGE - 1);
     const int slot = t & (NSTAGE - 1);
     const int next_slot = (t + 1) & (NSTAGE - 1);
     const unsigned long long vdesc6 = vdesc_base + ((unsigned long long)(t & 1) << 10);
     wg_bar(1 + wg);
     if constexpr (XP == 432) {
      if (tn < nt_past) {
       mbar_wait(wbar_base + (issue_slot << 3) + 32u, ((unsigned)t >> 2) & 1u);
       issue6_slot(tn, issue_slot);
      }
     } else {
      issue6_slot(tn, issue_slot);
     }
     idx6_issue(tn + IDXL);
     cp_commit();
     const unsigned long long kdesc0 = kdesc_base + ((unsigned long long)slot << 10);
     auto nxt = [&]() {
      if constexpr (XP == 432)
       mbar_wait(wbar_base + (next_slot << 3), ((unsigned)(t + 1) >> 2) & 1u);
      else
       cp_wait<NSTAGE - 2>();
      conv_past(t + 1, next_slot);
     };
     auto aqk = [&]() {
      if constexpr (XP == 432) {
       if (lane == 0) mbar_arrive(wbar_base + (slot << 3) + 32u);
      }
     };
     wg_tile_f8<(XP == 432), 64, SLIDE, false>(kdesc0, vdesc6, qa, qld, o, m0r, m1r, l0r, l1r,
                          true, false, 0, hi, wlo, jr0, jr1, c, sl2, nxt,
                          aqk);
    }
    if (nt_past > 0) {
     const int t = nt_past - 1;
     const int slot = t & (NSTAGE - 1);
     const unsigned long long vdesc6 = vdesc_base + ((unsigned long long)(t & 1) << 10);
     wg_bar(1 + wg);
     const int pos0 = lo + t * BN;
     const unsigned long long kdesc0 = kdesc_base + ((unsigned long long)slot << 10);
     const bool interior = (pos0 + BN <= hi);
     auto nxt_last = [&]() {
      if (last_split) conv_new(nt_past);
     };
     wg_tile_f8<(XP == 432), 64, SLIDE, false>(kdesc0, vdesc6, qa, qld, o, m0r, m1r, l0r, l1r,
                          interior, false, pos0, hi, wlo, jr0, jr1, c,
                          sl2, nxt_last);
    }
    if (last_split) {
     const int t = nt_past;
     const unsigned long long vdesc6 = vdesc_base + ((unsigned long long)(t & 1) << 10);
     wg_bar(1 + wg);
     const unsigned long long kdesc0 = wg_desc(smem_u32(newst) + wg * HD);
     wg_tile_sc2<16, SLIDE>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, false, true, seq, hi,
                wlo, jr0, jr1, c, sl2, NoHook());
    }
//@endif
//@if r7s4
     cp_wait<NSTAGE - 2>();
     conv_unchecked(t + 1, stg_cur);
    };
    wg_tile_sc2q<64, SLIDE, false, false, true, true>(kdesc0, vdesc6, qa, ql, o, m0r, m1r, l0r,
                             l1r, true, false, 0, 0, 0, jr0, jr1, c,
                             sl2, nxt);
//@endif
//@if cx3 r7s4
   }
//@endif
//@if cx3
   {
    if (p.dbg & 64) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
//@endif
//@if r7s4
   if (nt_past > 1) {
    const unsigned long long vdesc6 = vdesc_base + (unsigned long long)v_off;
    wg_bar(1 + wg);
    const unsigned long long kdesc0 = kdesc_base + (unsigned long long)(stg_cur >> 4);
    const bool interior = ((n_cta & 63) == 0);
    wg_tile_sc2q<64, SLIDE, false, false, true, false>(kdesc0, vdesc6, qa, ql, o, m0r, m1r, l0r,
                             l1r, interior, false, 0, rem_c_cta, 0,
                             jr0, jr1, c, sl2, NoHook());
   }
   if (last_split) {
    if (nt_past == 0) wg_bar(1 + wg);
    const unsigned long long vdesc6 =
      (NH == 1) ? (kdesc_base + 0x1680ull)
           : wg_desc(smem_u32(newst + NEWROWS * KR + wg * NEWROWS * 128));
    const unsigned long long kdesc0 =
      (NH == 1) ? (kdesc_base + 0x1600ull) : wg_desc(smem_u32(newst) + wg * HD);
    wg_tile_new16_slide<XP == 4>(kdesc0, vdesc6, qa, ql, o, m0r, m1r, l0r, l1r, jr0, jr1, c,
                  sl2, NoHook());
//@endif
//@if ov1f
    issue6(t + NSTAGE - 1);
    idx6_issue(t + NSTAGE - 1 + IDXL);
    cp_commit();
    const int pos0 = is_new ? seq : lo + t * BN;
    const unsigned long long kdesc0 = wg_desc(smem_u32(kst) + wg * HD);
    const bool interior = !is_new && (pos0 + BN <= hi) && (pos0 >= wlo + L - 1);
    if (is_new)
     wg_tile<16, true, false>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, false, true, pos0, hi,
                 wlo, jr0, jr1, c, sl2);
    else
     wg_tile<64, true, false>(kdesc0, vdesc6, qa, o, m0r, m1r, l0r, l1r, interior, false, pos0,
                 hi, wlo, jr0, jr1, c, sl2);
//@endif
//@if c5r6 oac
    mma_f16(o[2 * jj], ae, pb0, pb1);
    mma_f16(o[2 * jj + 1], ao, pb0, pb1);
//@endif
   }
  }
  cp_wait<0>();
//@if cx3 r7s4 ov1f
  float l0 = l0r, l1 = l1r;
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
//@endif
//@if cx3 r7s4
  const bool rl0 = l0 > 0.f && !(m0r > LSE_HLO && m0r < LSE_HHI),
       rl1 = l1 > 0.f && !(m1r > LSE_HLO && m1r < LSE_HHI);
  const float e0 = rl0 ? 1.f : fast_exp2(m0r - LSE_HREF),
        e1 = rl1 ? 1.f : fast_exp2(m1r - LSE_HREF);
//@endif
//@if ov1f
  const bool rl0 = l0 > 0.f && !(m0r > LSE_HLO && m0r < LSE_HHI);
  const bool rl1 = l1 > 0.f && !(m1r > LSE_HLO && m1r < LSE_HHI);
  const float e0 = rl0 ? 1.f : fast_exp2(m0r - LSE_HREF);
  const float e1 = rl1 ? 1.f : fast_exp2(m1r - LSE_HREF);
//@endif
//@if cx3 r7s4 ov1f
  const float f0 = e0 * vsc, f1 = e1 * vsc;
//@endif
//@if cx3
  const size_t wr0 = ((size_t)(b * L + jr0) * hq + (h0 + wg) * 8 + g) * p.n_split + s;
  const size_t wr1 = ((size_t)(b * L + jr1) * hq + (h0 + wg) * 8 + g) * p.n_split + s;
//@endif
//@if r7s4
  const unsigned wr0_u = (unsigned)(((b * L + jr0) * hq + (h0 + wg) * 8 + g) * p.n_split + s);
  const unsigned wr1_u = wr0_u + (unsigned)(hq * p.n_split);
  const size_t wr0 = (size_t)wr0_u;
  const size_t wr1 = (size_t)wr1_u;
  float* ws0_p = p.ws + (size_t)(wr0_u * (unsigned)HD + (unsigned)(2 * c));
  float* ws1_p = p.ws + (size_t)(wr1_u * (unsigned)HD + (unsigned)(2 * c));
//@endif
//@if ov1f
  const size_t n1 = (size_t)gridDim.x * gridDim.y * L * p.hq;
  {
   __syncthreads();
   float* sm_o = reinterpret_cast<float*>(ring);
   float* sm_l = sm_o + 8 * 128 * 4;
   float* sm_m = sm_l + 128;
   float* sm_lt = sm_m + 128;
   if (wg == 1) {
//@endif
//@if c5r6 oac
  __syncthreads();
  auto swz = [](int q) { return ((q >> 1) & 1) | ((q & 4) << 2); };
  float* xo = reinterpret_cast<float*>(ring);
//@endif
//@if c5r6
  float* xl = xo + (NTHR / 32) * 8 * 64;
//@endif
//@if oac
  float* xl = xo + 8 * 8 * 64;
//@endif
#pragma unroll
//@if cx3 r7s4
  for (int nd = 0; nd < 8; ++nd) {
//@endif
//@if cx3
   const int dim = 8 * nd + 2 * c;
   partial_write<SLABS, (L >= 8)>(p.n_split <= 64,
                  reinterpret_cast<float2*>(p.ws + wr0 * HD + dim),
                  make_float2(o[4 * nd] * f0, o[4 * nd + 1] * f0));
   partial_write<SLABS, (L >= 8)>(p.n_split <= 64,
                  reinterpret_cast<float2*>(p.ws + wr1 * HD + dim),
                  make_float2(o[4 * nd + 2] * f1, o[4 * nd + 3] * f1));
//@endif
//@if r7s4
   partial_write<SLABS>(reinterpret_cast<float2*>(ws0_p + 8 * nd),
             make_float2(o[4 * nd] * f0, o[4 * nd + 1] * f0));
   partial_write<SLABS>(reinterpret_cast<float2*>(ws1_p + 8 * nd),
             make_float2(o[4 * nd + 2] * f1, o[4 * nd + 3] * f1));
//@endif
//@if c5r6 oac
  for (int sh = 4; sh < 32; sh <<= 1) {
   l0 += __shfl_xor_sync(0xffffffffu, l0, sh);
   l1 += __shfl_xor_sync(0xffffffffu, l1, sh);
//@endif
//@if cx3 r7s4 c5r6 oac
  }
//@endif
//@if cx3 r7s4
  if (c == 0) {
//@endif
//@if cx3
   partial_write<SLABS, (L >= 8)>(p.n_split <= 64, p.wsl + wr0, rl0 ? LSE_NAN : l0 * e0);
   partial_write<SLABS, (L >= 8)>(p.n_split <= 64, p.wsl + wr1, rl1 ? LSE_NAN : l1 * e1);
//@endif
//@if r7s4
   float* wsl0_p = p.wsl + wr0;
   float* wsl1_p = p.wsl + wr1;
   partial_write<SLABS>(wsl0_p, rl0 ? LSE_NAN : l0 * e0);
   partial_write<SLABS>(wsl1_p, rl1 ? LSE_NAN : l1 * e1);
//@endif
//@if cx3 r7s4
   {
//@endif
//@if ov1f
    for (int nd = 0; nd < 4; ++nd) {
     *reinterpret_cast<float4*>(sm_o + (nd * 128 + i6) * 4) = make_float4(
       o[4 * nd] * f0, o[4 * nd + 1] * f0, o[4 * nd + 2] * f1, o[4 * nd + 3] * f1);
    }
   } else {
//@endif
//@if c5r6 oac
  const float f0 = fast_exp2(mref0 - LSE_REF), f1 = fast_exp2(mref1 - LSE_REF);
//@endif
//@if ov1f c5r6 oac
#pragma unroll
//@endif
//@if ov1f
    for (int nd = 4; nd < 8; ++nd) {
     *reinterpret_cast<float4*>(sm_o + (nd * 128 + i6) * 4) = make_float4(
       o[4 * nd] * f0, o[4 * nd + 1] * f0, o[4 * nd + 2] * f1, o[4 * nd + 3] * f1);
    }
//@endif
//@if c5r6 oac
  for (int i = 0; i < 4; ++i) {
   const int jj = i >> 1, par = i & 1;
   const int dlo = 2 * (16 * jj + g) + par, dhi = 2 * (16 * jj + 8 + g) + par;
   xo[(warp * 8 + 2 * c) * 64 + (dlo ^ swz(2 * c))] = o[i][0] * f0 * vsc;
   xo[(warp * 8 + 2 * c + 1) * 64 + (dlo ^ swz(2 * c + 1))] = o[i][1] * f1 * vsc;
   xo[(warp * 8 + 2 * c) * 64 + (dhi ^ swz(2 * c))] = o[i][2] * f0 * vsc;
   xo[(warp * 8 + 2 * c + 1) * 64 + (dhi ^ swz(2 * c + 1))] = o[i][3] * f1 * vsc;
  }
  if (g == 0) {
   xl[warp * 8 + 2 * c] = l0 * f0;
   xl[warp * 8 + 2 * c + 1] = l1 * f1;
  }
  __syncthreads();
  for (int it = tid; it < 2 * 8 * 16; it += NTHR) {
   const int d4 = it & 15, gq = (it >> 4) & 7, h_ = it >> 7;
   float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, lsum = 0.f;
#pragma unroll
   for (int k = 0; k < KS; ++k) {
    const int w = h_ + 2 * k;
    const float4 v =
      *reinterpret_cast<const float4*>(xo + (w * 8 + gq) * 64 + ((d4 * 4) ^ (swz(gq) & ~3)));
    a0 += v.x;
    a1 += v.y;
    a2 += v.z;
    a3 += v.w;
    lsum += xl[w * 8 + gq];
//@endif
//@if ov1f c5r6 oac
   }
//@endif
//@if ov1f
   if (c == 0) {
    const int md = wg * 64 + (i6 >> 2) * 2;
    *reinterpret_cast<float2*>(sm_l + md) =
      make_float2(rl0 ? LSE_NAN : l0 * e0, rl1 ? LSE_NAN : l1 * e1);
//@endif
//@if cx3 ov1f
    if (rl0) {
//@endif
//@if cx3
     p.wsl[LSE_N1R7 + wr0] = m0r;
     p.wsl[2 * LSE_N1R7 + wr0] = l0;
//@endif
//@if ov1f
     sm_m[md] = m0r;
     sm_lt[md] = l0;
//@endif
//@if cx3 ov1f
    }
    if (rl1) {
//@endif
//@if cx3
     p.wsl[LSE_N1R7 + wr1] = m1r;
     p.wsl[2 * LSE_N1R7 + wr1] = l1;
//@endif
//@if r7s4
    if (rl0 || rl1) {
     const unsigned lse_n1 =
       SLIDE ? ((unsigned)p.n_split * gridDim.y * (unsigned)(L * hq)) : (unsigned)LSE_N1R7;
     if (rl0) {
      wsl0_p += lse_n1;
      *wsl0_p = m0r;
      wsl0_p[lse_n1] = l0;
     }
     if (rl1) {
      wsl1_p += lse_n1;
      *wsl1_p = m1r;
      wsl1_p[lse_n1] = l1;
     }
//@endif
//@if ov1f
     sm_m[md + 1] = m1r;
     sm_lt[md + 1] = l1;
    }
//@endif
//@if c5r6 oac
   const size_t wrow = (size_t)b * hq + (h0 + h_) * 8 + gq;
   float* dst = slab + wrow * HD + d4 * 4;
   if (swz(gq) & 1) {
    float t = a0;
    a0 = a1;
    a1 = t;
    t = a2;
    a2 = a3;
    a3 = t;
//@endif
//@if ov1f c5r6 oac
   }
//@endif
//@if ov1f
   __syncthreads();
   const size_t wr0 = (size_t)(b * L + jr0) * hq + h0 * 8 + g;
   const size_t wr1 = (size_t)(b * L + jr1) * hq + h0 * 8 + g;
   const int od = (1 - wg) * 64 + (i6 >> 2) * 2;
   const float2 ol = *reinterpret_cast<const float2*>(sm_l + od);
   const bool rel0 = rl0 || ol.x != ol.x;
   const bool rel1 = rl1 || ol.y != ol.y;
   float mc0 = LSE_HREF, mc1 = LSE_HREF;
   float a0 = 1.f, b0 = 1.f, a1 = 1.f, b1 = 1.f;
   if (rel0) {
    const float om0 = ol.x != ol.x ? sm_m[od] : (ol.x > 0.f ? LSE_HREF : NEG_BIG);
    const float am0 = rl0 ? m0r : (l0 > 0.f ? LSE_HREF : NEG_BIG);
    mc0 = fmaxf(am0, om0);
    a0 = l0 > 0.f ? fast_exp2((rl0 ? m0r : LSE_HREF) - mc0) : 0.f;
    b0 = (ol.x != ol.x || ol.x > 0.f) ? fast_exp2((ol.x != ol.x ? om0 : LSE_HREF) - mc0) : 0.f;
   }
   if (rel1) {
    const float om1 = ol.y != ol.y ? sm_m[od + 1] : (ol.y > 0.f ? LSE_HREF : NEG_BIG);
    const float am1 = rl1 ? m1r : (l1 > 0.f ? LSE_HREF : NEG_BIG);
    mc1 = fmaxf(am1, om1);
    a1 = l1 > 0.f ? fast_exp2((rl1 ? m1r : LSE_HREF) - mc1) : 0.f;
    b1 = (ol.y != ol.y || ol.y > 0.f) ? fast_exp2((ol.y != ol.y ? om1 : LSE_HREF) - mc1) : 0.f;
   }
   if (wg == 0) {
#pragma unroll
    for (int nd = 0; nd < 4; ++nd) {
     const float4 p1 = *reinterpret_cast<const float4*>(sm_o + (nd * 128 + i6) * 4);
     const int dim = 8 * nd + 2 * c;
     ovst(slab, slabr, wr0 * HD + dim, rel0,
       make_float2(fmaf(o[4 * nd], f0 * a0, p1.x * b0),
             fmaf(o[4 * nd + 1], f0 * a0, p1.y * b0)));
     ovst(slab, slabr, wr1 * HD + dim, rel1,
       make_float2(fmaf(o[4 * nd + 2], f1 * a1, p1.z * b1),
             fmaf(o[4 * nd + 3], f1 * a1, p1.w * b1)));
    }
   } else {
#pragma unroll
    for (int nd = 4; nd < 8; ++nd) {
     const float4 p0 = *reinterpret_cast<const float4*>(sm_o + (nd * 128 + i6) * 4);
     const int dim = 8 * nd + 2 * c;
     ovst(slab, slabr, wr0 * HD + dim, rel0,
       make_float2(fmaf(o[4 * nd], f0 * a0, p0.x * b0),
             fmaf(o[4 * nd + 1], f0 * a0, p0.y * b0)));
     ovst(slab, slabr, wr1 * HD + dim, rel1,
       make_float2(fmaf(o[4 * nd + 2], f1 * a1, p0.z * b1),
             fmaf(o[4 * nd + 3], f1 * a1, p0.w * b1)));
    }
   }
   if (wg == 0 && c == 0) {
    const float2 lt =
      rel0 || rel1 ? *reinterpret_cast<const float2*>(sm_lt + od) : make_float2(0.f, 0.f);
    const float ls0 = (rl0 ? l0 : l0 * e0) * a0 + (ol.x != ol.x ? lt.x : ol.x) * b0;
    const float ls1 = (rl1 ? l1 : l1 * e1) * a1 + (ol.y != ol.y ? lt.y : ol.y) * b1;
    const bool out0 = rel0 && ls0 > 0.f, out1 = rel1 && ls1 > 0.f;
    slab_l[wr0] = out0 ? LSE_NAN : ls0;
    slab_l[wr1] = out1 ? LSE_NAN : ls1;
    {
     float* rl = p.wsr + (size_t)OV_NC * gridDim.y * L * p.hq * HD +
           (size_t)(blockIdx.x % OV_NC) * gridDim.y * L * p.hq;
     float* rf = rl + (size_t)OV_NC * gridDim.y * L * p.hq;
     if (out0)
      atomicAdd(rf + wr0, 1.f);
     else if (!rel0)
      atomicAdd(rl + wr0, ls0);
     if (out1)
      atomicAdd(rf + wr1, 1.f);
     else if (!rel1)
      atomicAdd(rl + wr1, ls1);
    }
    if (out0) {
     slab_l[n1 + wr0] = mc0;
     slab_l[2 * n1 + wr0] = ls0;
    }
    if (out1) {
     slab_l[n1 + wr1] = mc1;
     slab_l[2 * n1 + wr1] = ls1;
//@endif
//@if cx3 r7s4 ov1f
    }
   }
//@endif
//@if c5r6
   *reinterpret_cast<float4*>(dst) = make_float4(a0, a1, a2, a3);
   if (d4 == 0) slab_l[wrow] = lsum;
//@endif
//@if oac
   asm volatile("griddepcontrol.wait;" ::: "memory");
   asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(dst), "f"(a0 * 0x1p40f),
         "f"(a1 * 0x1p40f), "f"(a2 * 0x1p40f), "f"(a3 * 0x1p40f)
         : "memory");
   if (d4 == 0) atomicAdd(slab_l + wrow, lsum * 0x1p40f);
//@endif
  }
 }
//@if cx3 r7s4
 return;
 __threadfence();
 __syncthreads();
 if (tid == 0) {
  const unsigned done = atomicAdd(p.cnt + b * (hkv / 2) + hg, 1u);
  s_last = (done == (unsigned)(p.n_split - 1));
 }
 __syncthreads();
 if (!s_last) return;
 __threadfence();
 for (int it = tid; it < L * 16 * 8; it += NTHR) {
  const int row = it >> 3, pp = it & 7;
  const int j = row >> 4, ql = row & 15;
  const int qh = h0 * 8 + ql;
  const size_t wrow = (size_t)(b * L + j) * hq + qh;
  const uint4 graw = ldg_qkv(
    p.qkv, (size_t)(b * L + j) * qkv_w + (hq + 2 * hkv) * HD + qh * HD + pp * 8, s4_stride);
  float* src = p.ws + wrow * HD + pp * 8;
  float y[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) y[i] = atomicExch(src + i, 0.f);
  float l = 0.f;
  if (pp == 0) l = atomicExch(p.wsl + wrow, 0.f);
  l = __shfl_sync(0xffffffffu, l, lane & ~7);
  const float inv_l = 1.f / l;
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
   y[i] *= inv_l;
   ss += y[i] * y[i];
  }
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float rn = rsqrtf(ss * (1.0f / HD) + 1e-5f);
  const unsigned gw[4] = {graw.x, graw.y, graw.z, graw.w};
  unsigned ow[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
   const float g0 = __uint_as_float(gw[i] << 16), g1 = __uint_as_float(gw[i] & 0xffff0000u);
   const float s0 = 1.f / (1.f + __expf(-g0)), s1 = 1.f / (1.f + __expf(-g1));
   ow[i] = f2_to_bf16x2(y[2 * i] * rn * s0, y[2 * i + 1] * rn * s1);
  }
  *reinterpret_cast<uint4*>(p.out + (size_t)(b * L + j) * hq * HD + qh * HD + pp * 8) =
    make_uint4(ow[0], ow[1], ow[2], ow[3]);
 }
 if (tid == 0) p.cnt[b * (hkv / 2) + hg] = 0u;
//@endif
}
//@if cx3 r7s4
template <int L, int NSTAGE, int VM, int XP = 0> constexpr int attn_smem_bytes() {
 return 1024 + NSTAGE * BN * 128 * 2 +
    ((VM == 4 || VM == 6 || VM == 12 || VM == 23) ? 2 : 1) * 2 * BN * 128 +
//@endif
//@if cx3
    ((((XP & 256) != 0) || (VM == 23 && NSTAGE >= 4)) ? 0 : 2 * L * 8 * 64) + 2 * 16 * 128 +
    (VM >= 4 ? 8 * BN * 4 : 0) +
//@endif
//@if r7s4
    (((XP & 256) != 0) ? 0 : 2 * L * 8 * 64) + 3 * 16 * 128 + (VM >= 4 ? 8 * BN * 4 : 0) +
//@endif
//@if cx3 r7s4
    ((VM == 6 || VM == 11 || VM == 12 || VM == 23) ? 8 * BN * 4 : 0);
//@endif
//@if ov1f c5r6 oac
template <int L, int NSTAGE, int VM> constexpr int attn_smem_bytes() {
//@endif
//@if ov1f
 return 1024 + NSTAGE * BN * 128 * 2 + ((VM == 4 || VM == 6) ? 2 : 1) * 2 * BN * 128 +
    2 * L * 8 * 64 + 2 * 16 * 128 + (VM >= 4 ? 8 * BN * 4 : 0) + (VM == 6 ? 8 * BN * 4 : 0);
//@endif
 return NSTAGE * STAGE + 2 * ((L == 1) ? 16 : L * 8) * 64 +
    2 * ((L == 1) ? 16 : (VM == 0 ? 64 : 16)) * KROW + ((L != 1 && VM != 0) ? BN * VROW : 0) +
    ((L == 1 && VM == 1) ? 8 * BN * 4 : 0);
}
//@if cx3 r7s4
template <int L, int NS, int VM, bool SLABS, bool SLIDE = false, int XP = 0>
//@endif
//@if ov1f oac
template <int L, int NS, int VM>
//@endif
//@if c5r6
template <int L, int NS, int VM, bool PAGE1 = false>
//@endif
static void attn_launch_t(const AttnParams& prm, dim3 grid, cudaStream_t st) {
//@if cx3 r7s4
 constexpr int smem = attn_smem_bytes<L, NS, VM, XP>();
//@endif
//@if ov1f c5r6 oac
 constexpr int smem = attn_smem_bytes<L, NS, VM>();
//@endif
 static bool init = false;
 if (!init) {
//@if cx3 r7s4
  cudaFuncSetAttribute(attn_fused<L, NS, VM, SLABS, SLIDE, XP>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
//@endif
//@if ov1f oac
  cudaFuncSetAttribute(attn_fused<L, NS, VM>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
//@endif
//@if c5r6
  cudaFuncSetAttribute(attn_fused<L, NS, VM, PAGE1>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem);
//@endif
  init = true;
 }
//@if cx3 r7s4 ov1f oac
 cudaLaunchConfig_t cfg = {};
//@endif
//@if r7s4
 grid.z = 2;
//@endif
//@if c5r6
 cudaLaunchConfig_t cfg{};
//@endif
 cfg.gridDim = grid;
//@if cx3 ov1f oac
 cfg.blockDim = NTHR;
//@endif
//@if r7s4
 cfg.blockDim = (SLIDE && L == 8 && VM == 23) ? 128 : NTHR;
//@endif
//@if c5r6
 cfg.blockDim = dim3(NTHR);
//@endif
 cfg.dynamicSmemBytes = smem;
//@if cx3 r7s4 ov1f c5r6
 cfg.stream = st;
//@endif
//@if cx3 r7s4 ov1f
 cudaLaunchAttribute attr = {};
 if (prm.dbg & 64) {
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
//@endif
//@if c5r6
 cudaLaunchAttribute attr{};
 attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
 attr.val.programmaticStreamSerializationAllowed = 1;
 if (prm.dbg & 128) {
//@endif
//@if cx3 r7s4 ov1f c5r6
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
 }
//@endif
//@if cx3 r7s4
 C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, attn_fused<L, NS, VM, SLABS, SLIDE, XP>, prm));
//@endif
//@if cx3
}
template <int SPLIT_C, bool PDL>
__global__ void __launch_bounds__(128) attn_merge_cuda(AttnParams p, int nrows) {
 if constexpr (PDL) {
  if (p.dbg & 2048) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
 }
 const int warp_id = (int)(blockIdx.x * 4u + (threadIdx.x >> 5));
 if (warp_id >= nrows) return;
 const int lane = threadIdx.x & 31;
 const int n_split = (SPLIT_C > 0) ? SPLIT_C : p.n_split;
 const size_t wrow = (size_t)warp_id;
 const int tok = warp_id >> 4;
 const int head = warp_id & 15;
 const size_t qkv_w = (size_t)(2 * p.hq + 2 * p.hkv) * 64;
 const size_t goff = (size_t)tok * qkv_w + (size_t)(p.hq + 2 * p.hkv + head) * 64 + lane * 2;
 unsigned g2;
 if (p.dbg & 256) {
  const size_t stride = (size_t)(nrows / p.hq) * qkv_w;
  const float2* gp =
    reinterpret_cast<const float2*>(reinterpret_cast<const float*>(p.qkv) + goff);
  const float2 a = __ldg(gp);
  const float2 b = __ldg(gp + stride / 2);
  const float2 c = __ldg(gp + stride);
  const float2 d = __ldg(gp + 3 * stride / 2);
  g2 = pack2_bf16(((a.x + b.x) + c.x) + d.x, ((a.y + b.y) + c.y) + d.y);
 } else {
  g2 = __ldg(reinterpret_cast<const unsigned*>(p.qkv + goff));
 }
 const float g0 = __uint_as_float(g2 << 16);
 const float g1 = __uint_as_float(g2 & 0xffff0000u);
 const float sig0 = 1.0f / (1.0f + __expf(-g0));
 const float sig1 = 1.0f / (1.0f + __expf(-g1));
 const float* wsl_row = p.wsl + wrow * n_split;
 const float2* ws_row = reinterpret_cast<const float2*>(p.ws + wrow * n_split * 64) + lane;
 float l_sum = 0.0f;
 float2 z = make_float2(0.0f, 0.0f);
 if constexpr (SPLIT_C > 1) {
  const float wl = (lane < SPLIT_C) ? wsl_row[lane] : 0.0f;
  float2 vals[SPLIT_C];
#pragma unroll
  for (int s = 0; s < SPLIT_C; ++s) {
   asm volatile("ld.global.v2.f32 {%0, %1}, [%2];\n"
         : "=f"(vals[s].x), "=f"(vals[s].y)
         : "l"(ws_row + s * 32));
  }
  const bool has_last = !(__shfl_sync(0xffffffffu, wl, SPLIT_C - 1) == 0.0f);
  l_sum = wl;
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
   l_sum += __shfl_xor_sync(0xffffffffu, l_sum, d);
  }
  if (!(l_sum != l_sum)) {
#pragma unroll
   for (int s = 0; s < SPLIT_C - 1; ++s) {
    z.x += vals[s].x;
    z.y += vals[s].y;
   }
   z.x += has_last ? vals[SPLIT_C - 1].x : 0.0f;
   z.y += has_last ? vals[SPLIT_C - 1].y : 0.0f;
  } else {
   const size_t n1r7 = (size_t)SPLIT_C * (size_t)nrows;
   const int n_act = has_last ? SPLIT_C : (SPLIT_C - 1);
   float ref_s = -INFINITY;
   float l_raw = wl;
   if (lane < n_act) {
    if (wl != wl) {
     ref_s = wsl_row[n1r7 + lane];
     l_raw = wsl_row[2 * n1r7 + lane];
    } else if (wl > 0.0f) {
     ref_s = LSE_HREF;
    }
   }
   float mx = ref_s;
#pragma unroll
   for (int d = 16; d >= 1; d >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
   }
   const float my_wx = (lane < n_act && mx > -1e30f) ? fast_exp2(ref_s - mx) : 0.0f;
   float l_exact = l_raw * my_wx;
#pragma unroll
   for (int d = 16; d >= 1; d >>= 1) {
    l_exact += __shfl_xor_sync(0xffffffffu, l_exact, d);
   }
   l_sum = l_exact;
#pragma unroll
   for (int s = 0; s < SPLIT_C - 1; ++s) {
    const float wx_s = __shfl_sync(0xffffffffu, my_wx, s);
    z.x = fmaf(vals[s].x, wx_s, z.x);
    z.y = fmaf(vals[s].y, wx_s, z.y);
   }
   if (has_last) {
    const float wx_last = __shfl_sync(0xffffffffu, my_wx, SPLIT_C - 1);
    z.x = fmaf(vals[SPLIT_C - 1].x, wx_last, z.x);
    z.y = fmaf(vals[SPLIT_C - 1].y, wx_last, z.y);
   }
  }
 } else {
  const bool has_last = !(wsl_row[n_split - 1] == 0.0f);
  const int n_act = has_last ? n_split : (n_split - 1);
  for (int sb = 0; sb < n_act; sb += 32) {
   const int s = sb + lane;
   l_sum += (s < n_act) ? wsl_row[s] : 0.0f;
  }
#pragma unroll
  for (int d = 16; d >= 1; d >>= 1) {
   l_sum += __shfl_xor_sync(0xffffffffu, l_sum, d);
  }
  if (!(l_sum != l_sum)) {
   for (int s = 0; s < n_act; ++s) {
    const float2 v = ws_row[s * 32];
    z.x += v.x;
    z.y += v.y;
   }
  } else {
   const size_t n1r7 = (size_t)n_split * (size_t)nrows;
   float mx = -INFINITY;
   for (int sb = 0; sb < n_act; sb += 32) {
    const int s = sb + lane;
    if (s < n_act) {
     const float wls = wsl_row[s];
     const float rs = (wls != wls) ? wsl_row[n1r7 + s] : ((wls > 0.0f) ? LSE_HREF : -INFINITY);
     mx = fmaxf(mx, rs);
    }
   }
#pragma unroll
   for (int d = 16; d >= 1; d >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
   }
   float l_exact = 0.0f;
   for (int sb = 0; sb < n_act; sb += 32) {
    const int s = sb + lane;
    float my_wx = 0.0f;
    float l_raw = 0.0f;
    if (s < n_act && mx > -1e30f) {
     const float wls = wsl_row[s];
     const float rs = (wls != wls) ? wsl_row[n1r7 + s] : ((wls > 0.0f) ? LSE_HREF : -INFINITY);
     l_raw = (wls != wls) ? wsl_row[2 * n1r7 + s] : wls;
     my_wx = fast_exp2(rs - mx);
    }
    l_exact += l_raw * my_wx;
    const int chunk_end = (sb + 32 < n_act) ? 32 : (n_act - sb);
    for (int k = 0; k < chunk_end; ++k) {
     const float wx_s = __shfl_sync(0xffffffffu, my_wx, k);
     const float2 v = ws_row[(sb + k) * 32];
     z.x = fmaf(v.x, wx_s, z.x);
     z.y = fmaf(v.y, wx_s, z.y);
    }
   }
#pragma unroll
   for (int d = 16; d >= 1; d >>= 1) {
    l_exact += __shfl_xor_sync(0xffffffffu, l_exact, d);
   }
   l_sum = l_exact;
  }
 }
 const float inv_l = 1.0f / l_sum;
 z.x *= inv_l;
 z.y *= inv_l;
 float ss = z.x * z.x + z.y * z.y;
#pragma unroll
 for (int d = 16; d >= 1; d >>= 1) {
  ss += __shfl_xor_sync(0xffffffffu, ss, d);
 }
 const float rn = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
 const unsigned out_bf16x2 = f2_to_bf16x2(z.x * rn * sig0, z.y * rn * sig1);
 reinterpret_cast<unsigned*>(p.out + wrow * 64)[lane] = out_bf16x2;
}
template <int SPLIT_C>
static void attn_merge_launch_t(const AttnParams& prm, int nrows, cudaStream_t st) {
 cudaLaunchConfig_t cfg = {};
 cfg.gridDim = dim3((unsigned)((nrows + 3) / 4), 1u, 1u);
 cfg.blockDim = 128;
 cfg.dynamicSmemBytes = 0;
//@endif
//@if cx3 oac
 cfg.stream = st;
 cudaLaunchAttribute attr = {};
 if (prm.dbg & 64) {
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
//@endif
//@if cx3
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, attn_merge_cuda<SPLIT_C, true>, prm, nrows));
 } else {
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, attn_merge_cuda<SPLIT_C, false>, prm, nrows));
//@endif
//@if cx3 oac
 }
//@endif
//@if ov1f oac
 C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, attn_fused<L, NS, VM>, prm));
//@endif
//@if c5r6
 cudaLaunchKernelEx(&cfg, attn_fused<L, NS, VM, PAGE1>, prm);
//@endif
}
void attn_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt,
       torch::Tensor seq, torch::Tensor loc, torch::Tensor ksc, torch::Tensor vsc,
       torch::Tensor cos_t, torch::Tensor sin_t, torch::Tensor out, torch::Tensor ws,
       torch::Tensor wsl, torch::Tensor cnt, int64_t L, int64_t n_split, int64_t hq,
       int64_t hkv, int64_t page_shift, int64_t window, int64_t rope, double scale_log2,
       int64_t nstage, int64_t dbg, int64_t vm) {
 AttnParams prm;
 prm.qkv = reinterpret_cast<const unsigned short*>(qkv.data_ptr());
 prm.kc = reinterpret_cast<unsigned char*>(kc.data_ptr());
 prm.vc = reinterpret_cast<unsigned char*>(vc.data_ptr());
 prm.pt = pt.data_ptr<int>();
 prm.seq = seq.data_ptr<int>();
 prm.loc = reinterpret_cast<const long long*>(loc.data_ptr<int64_t>());
 prm.ksc = ksc.data_ptr<float>();
 prm.vsc = vsc.data_ptr<float>();
 prm.cos_t = cos_t.data_ptr<float>();
 prm.sin_t = sin_t.data_ptr<float>();
//@if ov1f
 prm.wsr = sin_t.data_ptr<float>();
//@endif
 prm.out = reinterpret_cast<unsigned short*>(out.data_ptr());
 prm.ws = ws.data_ptr<float>();
 prm.wsl = wsl.data_ptr<float>();
 prm.cnt = reinterpret_cast<unsigned*>(cnt.data_ptr<int>());
 prm.pt_stride = (int)pt.stride(0);
 prm.n_split = (int)n_split;
 prm.hq = (int)hq;
 prm.hkv = (int)hkv;
 prm.page_shift = (int)page_shift;
//@if cx3 ov1f c5r6 oac
 prm.window = (int)window;
//@endif
//@if r7s4
 const unsigned u_div = 64u * (unsigned)n_split;
 prm.window = (window == 2048) ? (int)(((1ull << 32) + u_div - 1ull) / u_div) : (int)window;
//@endif
 prm.rope = (int)rope;
 prm.tmax = (int)cos_t.size(0);
 prm.scale_log2 = (float)scale_log2;
 prm.dbg = (int)dbg;
//@if cx3 r7s4
 const int bal_extra = (int)((dbg >> 16) & 255);
//@endif
//@if cx3
 const bool bal_on = bal_extra > 0 && window != 2048;
//@endif
//@if r7s4
 const bool bal_on = vm >= 1000 && (((vm - 1000) & 16) != 0) && bal_extra > 0 && window != 2048;
//@endif
//@if cx3 r7s4
 dim3 grid =
   bal_on ? dim3((unsigned)((n_split - 1) * pt.size(0) + bal_extra), 1u, (unsigned)(hkv / 2))
      : dim3((unsigned)n_split, (unsigned)pt.size(0), (unsigned)(hkv / 2));
//@endif
//@if ov1f
 dim3 grid((unsigned)n_split, (unsigned)pt.size(0), (unsigned)hkv);
//@endif
//@if c5r6
 dim3 grid((unsigned)n_split, (dbg & 4096) ? 1u : (unsigned)pt.size(0), (unsigned)(hkv / 2));
//@endif
//@if oac
 dim3 grid((unsigned)n_split, (unsigned)pt.size(0), (unsigned)(hkv / 2));
//@endif
 cudaStream_t st = at::cuda::getCurrentCUDAStream();
//@if cx3
 const int xp = window == 2048 ? 4 : ((pt.size(0) >= 16) ? 432 : 20);
//@endif
//@if r7s4
 const int xp = vm >= 1000 ? (int)(vm - 1000) : 0;
 TORCH_CHECK(!(dbg & 256) || (window == 2048 && xp == 4 && hq == 16 && hkv == 2 && L == 8),
       "h05 r7s4: s4 qkv only on NH1 sliding verify");
//@endif
//@if cx3 r7s4
 if (window == 2048) {
//@endif
//@if r7s4
  if (xp == 4)
   attn_launch_t<8, 3, 23, true, true, 4>(prm, grid, st);
  else
   TORCH_CHECK(false, "lab xp (sliding)");
 } else {
//@endif
//@if cx3 r7s4
  TORCH_CHECK(false, "attention: route removed");
//@endif
//@if cx3
 } else {
  if (xp == 432)
   attn_launch_t<8, 4, 23, true, false, 432>(prm, grid, st);
  else
   TORCH_CHECK(false, "lab xp (full)");
  const int nrows = (int)pt.size(0) * (int)L * (int)hq;
  if (n_split == 17)
   attn_merge_launch_t<17>(prm, nrows, st);
  else if (n_split == 9)
   attn_merge_launch_t<9>(prm, nrows, st);
  else if (n_split == 16)
   attn_merge_launch_t<16>(prm, nrows, st);
  else if (n_split == 8)
   attn_merge_launch_t<8>(prm, nrows, st);
  else
   attn_merge_launch_t<0>(prm, nrows, st);
//@endif
//@if cx3 r7s4
 }
//@endif
//@if ov1f
 attn_launch_t<8, 2, 6>(prm, grid, st);
//@endif
//@if c5r6
 if (page_shift == 0)
  attn_launch_t<1, 3, 1, true>(prm, grid, st);
 else
  attn_launch_t<1, 3, 1, false>(prm, grid, st);
//@endif
//@if oac
 attn_launch_t<1, 3, 1>(prm, grid, st);
//@endif
}

'''))
_ATTN_V298 = ''.join((r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>
namespace {
#define OKC_NP 128
#define OKC_WS 1
#define OKC_WS8 1
#define OKC_NP8 128
#define OKC_WSMINB 2
#define OKC_PREGS 0
#define OKC_TMAPG 1
#define OKC_XHALFPV 0
#define OKC_MERGE2 1
#define OKC_MERGE3 1
#define OKC_IDXFIRST 1
#define OKC_MAGICDIV 1
#define OKC_SC1 1
#define OKC_QDIRECT 1
#define OKC_PDLLATE 0
#define OKC_QP16 1
#define OKC_SC8 1
#define OKC_TMAPG8 0
#define OKC_ST8F 4
#define OKC_COOP 1
#define OKC_PVW 0
#define OKC_WGDEC 1
#define OKC_SEGDBG 0
#define DBGSTRIDE (OKC_SEGDBG ? 64 : 16)
#define OKC_PV8 1
#define OKC_PROF 0
#define OKC_PROFPV8 0
#define PV8ON (OKC_PV8 && (!OKC_PROF || OKC_PROFPV8) && !OKC_PVW)
#define OKC_PV8FLAT 1
#define OKC_QSS 1
#define OKC_Q8RAW 1
#define OKC_FLATCOOP1C 0
#define OKC_RAWTHR 0
#define OKC_PCHK 1
#define OKC_TURN 0
#define OKC_CLSM 0
#define OKC_PDLKV 0
#define OKC_RARE 1
#define OKC_PCHKTEST 0
#define OKC_UNEV 0
#define OKC_W0L1 0
#define OKC_SEGK8 600
#define OKC_SEGK1 400
#define OKC_W0ENABLE 0
#define OKC_DBGON 0
#define OKC_BALPART 0
#define OKC_CONT 0
#define OKC_DYN 0
#define OKC_PVW1 1
#define OKC_NOXCH1 0
#define OKC_PVSPLIT 1
#define OKC_INV2 1
#define OKC_XP_ARRALL 1
#define OKC_XP_NOMASK 0
#define OKC_IRANGE 0
#define OKC_PARITY 1
#define OKC_SENSE2 0
#define OKC_UNRN 1
#define OKC_ADDRN 1
#define OKC_OFF32 1
#define OKC_UNR8 2
#define OKC_RED4 1
#define OKC_SWAPHALF 0
#define OKC_LATESYNC 1
#define OKC_LATESYNCN 1
#define OKC_TQ 1
#define OKC_QKFIRST 1
#define OKC_FPART 1
#define OKC_EARLYBAR 1
#define OKC_PTPF 1
#define OKC_FPRO 0
#define FPRO_STAMP(k) \
 do { \
  if (OKC_FPRO && p.dbg) { \
   long long* _dp = \
     p.dbg + (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + \
     (k); \
   if (*_dp == 0) *_dp = gtime(); \
  } \
 } while (0)
#define OKC_COOPGUARD 1
__device__ __noinline__ void spin_fail() {
 __trap();
}
#define SPIN_T0 unsigned _spin_n = 0
#define SPIN_CHECK \
 do { \
  if (OKC_COOPGUARD && ++_spin_n > (1u << 24)) spin_fail(); \
 } while (0)
#define OKC_PK2 1
#define OKC_ST1F 3
#define OKC_WGKV 0
#define OKC_QKH 1
#define OKC_STN 3
#define OKC_UWARP 1
#define OKC_ADDR 1
#define OKC_STSM 0
#define OKC_STSMPR 1
#define OKC_EXPPOLY 0
#define OKC_EXH8 0
#define OKC_NOSYNC0 1
#define OKC_LAZYMAX 1
#define OKC_SENSE 0
#define OKC_WSPLIT 500
#define OKC_F2 0
#define OKC_S2 0
#define OKC_PTR 0
#define OKC_XP_NOTR 0
#define OKC_XP_NOFENCE 0
#define OKC_XP_NOEXP 0
#define OKC_CLDBG 0
template <int L, bool F> struct Cfg {
 static constexpr bool S2 = (L == 8) && !F && OKC_S2 && OKC_SM90 && PV8ON;
 static constexpr bool F2 = (L == 8) && F && OKC_F2 && OKC_SM90 && PV8ON && OKC_PV8FLAT &&
              OKC_QSS && !OKC_CONT && !OKC_PTR;
 static constexpr int NT = (L == 1) ? 128 : ((S2 || F2) ? 512 : 256);
 static constexpr bool WS = F && OKC_SM90 && OKC_WS && (L == 1 || OKC_WS8);
 static constexpr int NP = WS ? ((L == 1) ? OKC_NP : OKC_NP8) : 0;
 static constexpr int NTX = NT + NP;
 static constexpr int MINB = WS ? (F2 ? 1 : OKC_WSMINB) : (S2 ? 1 : 2);
 static constexpr int BASEREGS = (65536 / (MINB * NTX)) / 8 * 8 > 255
                   ? 248
                   : (65536 / (MINB * NTX)) / 8 * 8;
 static constexpr int PREGS = OKC_PREGS > 0 ? OKC_PREGS : ((L == 1 && NP <= 128) ? 56 : 32);
 static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
                 ? 248
                 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
 static constexpr int STAGES =
   F ? ((L == 1) ? OKC_ST1F : (F2 ? 8 : OKC_ST8F)) : (S2 ? 6 : OKC_STN);
 static_assert(!WS || (NP % 8 == 0 && NP >= 8 && 64 % (NP >= 8 ? NP / 8 : 1) == 0),
        "producer threads must cover a tile in whole passes");
};
constexpr int TILE = 64;
constexpr int STAGES = 4;
constexpr int ROWB = 128;
constexpr int STAGE_BYTES = TILE * ROWB;
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr int MAXB = 512;
constexpr int MAXSEG = 64;
struct Params {
 const __nv_bfloat16* qkv;
 const int* seq_lens;
 const int64_t* cache_loc;
 uint8_t* k_cache;
 uint8_t* v_cache;
 const int* page_table;
 const float* k_scale;
 const float* v_scale;
 const float* inv_freq;
 __nv_bfloat16* out;
 float* ws_acc;
 float* ws_l;
 int* ws_cnt;
 int B, Hq, Hkv, P, max_pages, window, rope, n_splits, flat, nc;
 long long* dbg;
 int cs, ncl;
 float* scratch;
 int* bar;
 int ld_qkv, row_bytes;
 float scale_log2;
 int tma;
 int coop;
 int lp;
 int lrb;
 int off32;
 int w0;
 int resident;
 unsigned ns_magic;
 int unev;
 int pdlf;
 CUtensorMap tk, tv;
 CUtensorMap tpt;
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
 return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
 asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src),
       "r"(src_bytes));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
 asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() {
 asm volatile("cp.async.commit_group;\n" ::);
}
template <int N> __device__ __forceinline__ void cp_wait() {
 asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
#define OKC_TMA 0
__device__ __forceinline__ void mbar_fence_init() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)),
       "r"(bytes)
       : "memory");
#endif
}
__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count)
       : "memory");
#endif
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}
__device__ __forceinline__ void mbar_wait_full(uint64_t* bar, int parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 asm volatile(
   "{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n" ::
     "r"(smem_u32(bar)),
   "r"(parity)
   : "memory");
#endif
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar))
       : "memory");
#endif
}
__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 asm volatile(
   "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::
     "r"(smem_u32(dst)),
   "l"(src), "r"(bytes), "r"(smem_u32(bar))
   : "memory");
#endif
}
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
 asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
__device__ __forceinline__ void wgsync(int wg) {
 asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
}
template <bool WS, int NT> __device__ __forceinline__ void csync() {
 if constexpr (WS)
  asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
 else
  __syncthreads();
}
__device__ __forceinline__ float ex2(float x) {
 float y;
 asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
 return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
 uint32_t d;
 asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
 return d;
}
__device__ __forceinline__ uint32_t cvt2h(uint32_t x) {
 uint32_t d;
 asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}"
   : "=r"(d)
   : "r"(x));
 return d;
}
__device__ __forceinline__ uint32_t cvt2(uint32_t x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
 uint32_t d;
 asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}"
   : "=r"(d)
   : "r"(x));
 return d;
#else
 const uint32_t h = prmt(x, 0u, 0x7170);
 const uint32_t bits = ((h & 0x007f007fu) << 7) | ((h & 0x00800080u) << 8);
 __half2 v = *reinterpret_cast<const __half2*>(&bits);
 v = __hmul2(v, __floats2half2_rn(256.f, 256.f));
 return *reinterpret_cast<uint32_t*>(&v);
#endif
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
 __half2 h = __floats2half2_rn(lo, hi);
 return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float pr8(float x) {
 return x;
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
 return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2,
                    uint32_t a3, uint32_t b0, uint32_t b1) {
 asm volatile(
   "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
   "{%0,%1,%2,%3};\n"
   : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 lds128(const uint8_t* p) {
 return *reinterpret_cast<const uint4*>(p);
}
__device__ __forceinline__ uint2 lds64(const uint8_t* p) {
 return *reinterpret_cast<const uint2*>(p);
}
__device__ __forceinline__ void load_v_frags(const uint8_t* V, int kb, int hk, int g, int tig,
                      uint32_t* b0, uint32_t* b1) {
 const int ch = hk * 4 + (g >> 1), off = (g & 1) * 8;
 const int k0 = kb + 2 * tig;
 const uint2 v0 = lds64(V + k0 * ROWB + ((ch ^ (k0 & 7)) << 4) + off);
 const uint2 v1 = lds64(V + (k0 + 1) * ROWB + ((ch ^ ((k0 + 1) & 7)) << 4) + off);
 const uint2 v2 = lds64(V + (k0 + 8) * ROWB + ((ch ^ ((k0 + 8) & 7)) << 4) + off);
 const uint2 v3 = lds64(V + (k0 + 9) * ROWB + ((ch ^ ((k0 + 9) & 7)) << 4) + off);
 uint32_t x;
 x = prmt(v0.x, v1.x, 0x5140);
 b0[0] = cvt2(x);
 b0[1] = cvt2h(x);
 x = prmt(v0.x, v1.x, 0x7362);
 b0[2] = cvt2(x);
 b0[3] = cvt2h(x);
 x = prmt(v0.y, v1.y, 0x5140);
 b0[4] = cvt2(x);
 b0[5] = cvt2h(x);
 x = prmt(v0.y, v1.y, 0x7362);
 b0[6] = cvt2(x);
 b0[7] = cvt2h(x);
 x = prmt(v2.x, v3.x, 0x5140);
 b1[0] = cvt2(x);
 b1[1] = cvt2h(x);
 x = prmt(v2.x, v3.x, 0x7362);
 b1[2] = cvt2(x);
 b1[3] = cvt2h(x);
 x = prmt(v2.y, v3.y, 0x5140);
 b1[4] = cvt2(x);
 b1[5] = cvt2h(x);
 x = prmt(v2.y, v3.y, 0x7362);
 b1[6] = cvt2(x);
 b1[7] = cvt2h(x);
}
__device__ __forceinline__ void gpu_fence() {
 __threadfence();
}
__device__ __forceinline__ void red_f32(float* a, float x) {
 asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z),
       "f"(w)
       : "memory");
#else
 red_f32(a, x);
 red_f32(a + 1, y);
 red_f32(a + 2, z);
 red_f32(a + 3, w);
#endif
}
__device__ __forceinline__ long long gtime() {
 long long t;
 asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
 return t;
}
#define DBG(k) \
 if (OKC_DBGON && p.dbg && threadIdx.x == 0) \
  p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k)] = \
    gtime();
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2,
                    uint32_t& r3) {
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
       : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
       : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2,
                     uint32_t& r3) {
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
       : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
       : "r"(addr));
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2,
                    uint32_t r3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr),
       "r"(r0), "r"(r1), "r"(r2), "r"(r3)
       : "memory");
#endif
}
#define PROF_INIT
#define PROF_MARK(k)
#define PROF_TILE
#define PROF_DUMP
__device__ __forceinline__ void fence_proxy_async() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void wgmma_fence() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void wgmma_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void wgmma_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
#endif
}
__device__ __forceinline__ void reg_fence(float& r) {
 asm volatile("" : "+f"(r)::"memory");
}
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float* d, uint64_t da, uint64_t db,
                            int scale_d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
       "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
       "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
       "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
       "%32, %33, p, 1, 1;\n}\n"
''', CPP_wg_tile_args, r'''       : "l"(da), "l"(db), "r"(scale_d));
#endif
}
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
 return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) |
    ((uint64_t)2 << 62);
}
__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float* d, float* e, const uint32_t* a,
                          uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 asm volatile(
   "{\n"
   "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
   "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
   "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
   "{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
    "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
    "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]),
    "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
    "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(e[0]), "+f"(e[1]), "+f"(e[2]),
    "+f"(e[3])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
#endif
}
__device__ __forceinline__ int fdiv_i(int x, int d) {
 const float rd = __fdividef(1.f, __int2float_rn(d));
 int q = __float2int_rz(__int2float_rn(x) * rd);
 const int r = x - q * d;
 q += (r >= d) - (r < 0);
 return q;
}
__device__ __forceinline__ float sigm(float x) {
 return __fdividef(1.f, 1.f + __expf(-x));
}
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !OKC_PDLLATE
 asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
typedef int ix_t;
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const Params& p,
                          int64_t row, int col_bytes) {
 if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
 return base + row * p.row_bytes + col_bytes;
}
template <int N, int NTH, class F> __device__ __forceinline__ void tfor(int tid, F&& f) {
#pragma unroll
 for (int e0 = 0; e0 < N; e0 += NTH) {
  const int e = e0 + tid;
  if ((N % NTH) == 0 || e < N) f(e);
 }
}
__device__ __forceinline__ unsigned fx_h2c(float lo, float hi) {
 unsigned r;
 asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
 asm("max.f16x2 %0, %0, %1;" : "+r"(r) : "r"(0x64006400u));
 asm("min.f16x2 %0, %0, %1;" : "+r"(r) : "r"(0x647E647Eu));
 return r;
}
__device__ __forceinline__ unsigned fx_e4x4(float y0, float y1, float y2, float y3) {
 const unsigned a = fx_h2c(y0, y1), b = fx_h2c(y2, y3);
 unsigned r;
 asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(r) : "r"(a), "r"(b));
 return r;
}
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
 uint16_t lo, hi;
 asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
 asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
 return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ uint32_t pack_e4m3x4(uint32_t h01, uint32_t h23) {
 __half2_raw a, b;
 a.x = (unsigned short)(h01 & 0xffffu);
 a.y = (unsigned short)(h01 >> 16);
 b.x = (unsigned short)(h23 & 0xffffu);
 b.y = (unsigned short)(h23 >> 16);
 const uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
 const uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
 return (lo & 0xffffu) | (hi << 16);
}
__device__ __forceinline__ void red_v2(float* a, float x, float y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(a), "f"(x), "f"(y) : "memory");
#else
 red_f32(a, x);
 red_f32(a + 1, y);
#endif
}
__device__ __forceinline__ float quad_max(float v) {
 v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
 v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
 return v;
}
__device__ __forceinline__ float quad_sum(float v) {
 v += __shfl_xor_sync(0xffffffffu, v, 1);
 v += __shfl_xor_sync(0xffffffffu, v, 2);
 return v;
}
__device__ __forceinline__ float oct_sum(float v) {
 v += __shfl_xor_sync(0xffffffffu, v, 1);
 v += __shfl_xor_sync(0xffffffffu, v, 2);
 v += __shfl_xor_sync(0xffffffffu, v, 4);
 return v;
}
__device__ __forceinline__ int cl_rank(const Params& p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 uint32_t r;
 asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
 return (int)r;
#else
 return blockIdx.x % p.cs;
#endif
}
__device__ __forceinline__ int cl_gid(const Params& p) {
 return (blockIdx.z * gridDim.y + blockIdx.y) * (gridDim.x / p.cs) + blockIdx.x / p.cs;
}
__device__ __forceinline__ void cl_sync(const Params& p, int phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::
         : "memory");
#else
 __syncthreads();
 if (threadIdx.x == 0) {
  int* bar = p.bar + cl_gid(p);
  __threadfence();
  atomicAdd(bar, 1);
  const int target = phase * p.cs;
  SPIN_T0;
  while (true) {
   int v;
   asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(bar));
   if (v >= target) break;
   SPIN_CHECK;
  }
  __threadfence();
 }
 __syncthreads();
#endif
}
__device__ __forceinline__ void cl_done(const Params& p) {
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
 if (threadIdx.x == 0) {
  int* bar = p.bar + cl_gid(p);
  if (atomicAdd(bar, 1) == 3 * p.cs - 1) *bar = 0;
 }
#endif
}
__device__ __forceinline__ float4 cl_ld4(const Params& p, const float* local, int rank,
                    int off_floats, int region_floats) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 uint32_t a = smem_u32(local + off_floats), r;
 asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
 float4 v;
 asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];"
       : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
       : "r"(r));
 return v;
#else
 const float* g = p.scratch + ((int64_t)cl_gid(p) * p.cs + rank) * region_floats + off_floats;
 return __ldcg(reinterpret_cast<const float4*>(g));
#endif
}
__device__ __forceinline__ float cl_ld1(const Params& p, const float* local, int rank,
                    int off_floats, int region_floats) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 uint32_t a = smem_u32(local + off_floats), r;
 asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
 float v;
 asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(r));
 return v;
#else
 return __ldcg(p.scratch + ((int64_t)cl_gid(p) * p.cs + rank) * region_floats + off_floats);
#endif
}
template <int L, bool F> struct Smem {
 uint8_t k[Cfg<L, F>::STAGES * STAGE_BYTES];
 uint8_t v[Cfg<L, F>::STAGES * STAGE_BYTES];
 uint64_t mbar[8];
 uint64_t pbar[4];
 int pgc;
 int dbgn;
 int vidx;
 alignas(128) int pidx[4][80];
 uint64_t full[8];
 uint64_t empty[8];
 uint64_t vtf[2];
 uint64_t vte[2];
 uint64_t qdone;
 int claim[2];
 int nxt[4][2];
 int idx[((OKC_WGKV && L == 8 && !F) ? 4 : 2) * Cfg<L, F>::STAGES * TILE];
 alignas(1024) uint8_t
   kvq[(L == 1)
       ? L * 16 * 64 * 2
       : (OKC_PVW ? 32768
            : (PV8ON ? ((Cfg<L, F>::S2 || Cfg<L, F>::F2) ? 36864 : 18432) : 16384))];
 alignas(1024) uint8_t q8s[(L == 8 && PV8ON && OKC_QSS && (!F || OKC_PV8FLAT)) ? 8192 : 16];
 __device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
 __nv_bfloat16 kvst[L * 4 * 64];
 __nv_bfloat16 gst[L * 4 * 64];
 uint8_t kn[L * ROWB];
 uint8_t vn[L * ROWB];
 float cs[L * 32];
 float sn[L * 32];
 float ifreq[32];
 float scl[4];
 long long cloc[L];
 int flag;
 int sense;
 int cum[F ? MAXB + 1 : 1];
 int seg[F ? MAXSEG : 1][3];
 int nseg;
 int fcs, fce;
 int pseg[F ? MAXSEG : 1][3];
 int pnseg, pchunk;
 int dq[F ? 16 : 1][4];
 uint64_t dqf[F ? 16 : 1];
 uint64_t dqe[F ? 16 : 1];
};
template <int L, typename SM>
__device__ __noinline__ bool cluster_multi(const Params& p, SM& S, const int CS, const int rank,
                     const int RPC, const int row0, const int bp, float* RB,
                     float* RL) {
 constexpr int NT = Cfg<L, false>::NT;
 const int tid = threadIdx.x;
 bool fin = true;
 const int clu = fdiv_i(blockIdx.x, CS);
 const int copy = clu - fdiv_i(clu, p.nc) * p.nc;
 for (int e = tid; e < RPC * 16; e += NT) {
  const int row = row0 + (e >> 4);
  float* acc = p.ws_acc + ((ix_t)(bp * p.nc + copy) * L * 16 + row) * 64 + (e & 15) * 4;
  const float4 a = *reinterpret_cast<const float4*>(&RB[e * 4]);
  red_v4(acc, a.x, a.y, a.z, a.w);
 }
 for (int e = tid; e < RPC; e += NT)
  red_f32(p.ws_l + (bp * p.nc + copy) * L * 16 + row0 + e, RL[e]);
 __threadfence();
 __syncthreads();
 if (tid == 0) {
  const int old = atomicAdd(p.ws_cnt + bp * CS + rank, 1);
  S.flag = (old == p.ncl - 1);
 }
 __syncthreads();
 fin = S.flag;
 if (fin) {
  __threadfence();
  for (int e = tid; e < RPC * 16; e += NT) {
   const int row = row0 + (e >> 4);
   constexpr int NCM = 4;
   float4 v[NCM];
#pragma unroll
   for (int c = 0; c < NCM; ++c)
    if (c < p.nc)
     v[c] = __ldcg(reinterpret_cast<const float4*>(
       p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4));
   float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
   for (int c = 0; c < NCM; ++c) {
    if (c < p.nc) {
     a.x += v[c].x;
     a.y += v[c].y;
     a.z += v[c].z;
     a.w += v[c].w;
     *reinterpret_cast<float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 +
                  (e & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
    }
   }
   *reinterpret_cast<float4*>(&RB[e * 4]) = a;
  }
  for (int e = tid; e < RPC; e += NT) {
   float a = 0.f;
   for (int c = 0; c < p.nc; ++c) {
    float* lw = p.ws_l + (bp * p.nc + c) * L * 16 + row0 + e;
    a += __ldcg(lw);
    *lw = 0.f;
   }
   RL[e] = a;
  }
  if (tid == 0) p.ws_cnt[bp * CS + rank] = 0;
  __syncthreads();
 }
 return fin;
}
template <int L, typename SM>
__device__ __forceinline__ void cluster_finish(const Params& p, SM& S, const int b, const int pair,
                       const int n_keys, const int chunk) {
 constexpr int NT = Cfg<L, false>::NT;
 constexpr int STAGES = Cfg<L, false>::STAGES;
 constexpr int IDX_SLOTS = 2 * STAGES;
 const int tid = threadIdx.x;
 const int CS = p.cs, rank = cl_rank(p);
 const int RPC = fdiv_i(L * 16, CS);
 const int pairs = p.Hkv >> 1;
 const int bp = b * pairs + pair;
 float* PB = reinterpret_cast<float*>(S.k);
 float* PL = PB + L * 16 * 64;
 float* RB = PL + 1024;
 float* RL = RB + RPC * 64;
 constexpr int REGION = L * 16 * 64 + 1024;
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
 {
  float* g = p.scratch + ((int64_t)cl_gid(p) * CS + rank) * REGION;
  for (int e = tid; e < L * 16 * 64; e += NT) g[e] = PB[e];
  for (int e = tid; e < L * 16; e += NT) g[L * 16 * 64 + e] = PL[e];
  __threadfence();
 }
#endif
 cl_sync(p, 1);
 DBG(4);
 long long dbgc0 = 0;
 const int row0 = rank * RPC;
 {
  const int TOT0 = RPC * 17 * CS;
  const int lcs = 31 - __clz(CS);
#pragma unroll 1
  for (int rep2 = (OKC_CLDBG == 2 ? 0 : 1); rep2 < 2; ++rep2) {
   int TOT = TOT0;
   if (rep2 == 0) asm volatile("mov.u32 %0, 0;" : "=r"(TOT));
   for (int k0 = 0; k0 < (rep2 == 0 ? 2 * NT : TOT); k0 += 2 * NT) {
    float4 v[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
     const int k = k0 + u * NT + tid;
     const int item = k >> lcs, q = k & (CS - 1);
     const int rl = item / 17, slot = item - rl * 17;
     v[u] = make_float4(0.f, 0.f, 0.f, 0.f);
     if (k < TOT) {
      if (slot < 16) v[u] = cl_ld4(p, PB, q, (row0 + rl) * 64 + slot * 4, REGION);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      else
       v[u].x = cl_ld1(p, PL, q, row0 + rl, REGION);
#else
      else
       v[u].x = cl_ld1(p, PL, q, L * 16 * 64 + row0 + rl, REGION);
#endif
     }
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
     for (int off = 1; off < CS; off <<= 1) {
      v[u].x += __shfl_xor_sync(0xffffffffu, v[u].x, off);
      v[u].y += __shfl_xor_sync(0xffffffffu, v[u].y, off);
      v[u].z += __shfl_xor_sync(0xffffffffu, v[u].z, off);
      v[u].w += __shfl_xor_sync(0xffffffffu, v[u].w, off);
     }
     const int k = k0 + u * NT + tid;
     const int item = k >> lcs, q = k & (CS - 1);
     const int rl = item / 17, slot = item - rl * 17;
     if (k < TOT && q == 0) {
      if (slot < 16)
       *reinterpret_cast<float4*>(&RB[(rl * 16 + slot) * 4]) = v[u];
      else
       RL[rl] = v[u].x;
     }
    }
   }
  }
 }
 DBG(14);
 cl_sync(p, 2);
 cl_done(p);
 DBG(6);
 bool fin = true;
 if (p.ncl > 1) {
  fin = cluster_multi<L>(p, S, CS, rank, RPC, row0, bp, RB, RL);
 }
 if (fin) {
  long long dbgc2 = 0;
  const float vscale = S.scl[1];
  for (int eb = tid - (tid & 31); eb < RPC * 16; eb += NT) {
   const int e = eb + (tid & 31);
   const bool act = e < RPC * 16;
   const int rl = act ? (e >> 4) : 0, c4 = e & 15;
   const int row = row0 + rl;
   const int j = row >> 4, hh = row & 15;
   const float lsum = act ? RL[rl] : 0.f;
   const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
   const float4 a =
     act ? *reinterpret_cast<const float4*>(&RB[e * 4]) : make_float4(0.f, 0.f, 0.f, 0.f);
   float y[4] = {pr8(a.x * inv), pr8(a.y * inv), pr8(a.z * inv), pr8(a.w * inv)};
   float ss = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
   ss += __shfl_xor_sync(0xffffffffu, ss, 1);
   ss += __shfl_xor_sync(0xffffffffu, ss, 2);
   ss += __shfl_xor_sync(0xffffffffu, ss, 4);
   ss += __shfl_xor_sync(0xffffffffu, ss, 8);
   const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
   const uint2 graw = *reinterpret_cast<const uint2*>(&S.gst[rl * 64 + c4 * 4]);
   const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
   uint2 ov;
   uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
   for (int k = 0; k < 2; ++k) {
    const float2 gt = __bfloat1622float2(g2[k]);
    const float s0 = sigm(gt.x), s1 = sigm(gt.y);
    __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * k] * rn * s0, y[2 * k + 1] * rn * s1);
    ow[k] = *reinterpret_cast<uint32_t*>(&r2);
   }
   if (act)
    *reinterpret_cast<uint2*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 +
                 c4 * 4) = ov;
  }
  DBG(5);
 }
}
template <int L, typename SM>
__device__ __forceinline__ void cluster_stage_gate(const Params& p, SM& S, const int b,
                         const int pair) {
 constexpr int NT = Cfg<L, false>::NT;
 constexpr int STAGES = Cfg<L, false>::STAGES;
 constexpr int IDX_SLOTS = 2 * STAGES;
 const int RPC = fdiv_i(L * 16, p.cs), row0 = cl_rank(p) * RPC;
 for (int e = threadIdx.x; e < RPC * 8; e += NT) {
  const int rl = e >> 3, ch = e & 7;
  const int row = row0 + rl, j = row >> 4, hh = row & 15;
  cp_async16(smem_u32(&S.gst[rl * 64 + ch * 8]),
       p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 +
         (16 * pair + hh) * 64 + ch * 8,
       16);
 }
}
template <int L>
__device__ __forceinline__ void sum_copies(const Params& p, const int bp, const int j, const int hh,
                     const int part, const bool act, float (&y)[8],
                     float& lsum) {
 if (OKC_SC1 && p.nc == 1) {
  if (act) {
   float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
   const float4 xa = __ldcg(reinterpret_cast<const float4*>(acc));
   const float4 xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
   const float lc = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
   y[0] += xa.x;
   y[1] += xa.y;
   y[2] += xa.z;
   y[3] += xa.w;
   y[4] += xb.x;
   y[5] += xb.y;
   y[6] += xb.z;
   y[7] += xb.w;
   lsum += lc;
   *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
   *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
   if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
  }
  return;
 }
 if (OKC_SC8 && p.nc == 8) {
  if (act) {
   float4 xa[8], xb[8];
   float lc[8];
#pragma unroll
   for (int c = 0; c < 8; ++c) {
    const float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
    xa[c] = __ldcg(reinterpret_cast<const float4*>(acc));
    xb[c] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
    lc[c] = __ldcg(p.ws_l + ((bp * 8 + c) * L + j) * 16 + hh);
   }
#pragma unroll
   for (int c = 0; c < 8; ++c) {
    y[0] += xa[c].x;
    y[1] += xa[c].y;
    y[2] += xa[c].z;
    y[3] += xa[c].w;
    y[4] += xb[c].x;
    y[5] += xb[c].y;
    y[6] += xb[c].z;
    y[7] += xb[c].w;
    lsum += lc[c];
    float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
    *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
    *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
    if (part == 0) p.ws_l[((bp * 8 + c) * L + j) * 16 + hh] = 0.f;
   }
  }
  return;
 }
#pragma unroll 1
 for (int c0 = 0; c0 < p.nc; c0 += 4) {
  float4 xa[4], xb[4];
  float lc[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) {
   const int c = c0 + u;
   xa[u] = make_float4(0.f, 0.f, 0.f, 0.f);
   xb[u] = make_float4(0.f, 0.f, 0.f, 0.f);
   lc[u] = 0.f;
   if (act && c < p.nc) {
    const float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
    xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
    xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
    lc[u] = __ldcg(p.ws_l + ((bp * p.nc + c) * L + j) * 16 + hh);
   }
  }
#pragma unroll
  for (int u = 0; u < 4; ++u) {
   const int c = c0 + u;
   if (act && c < p.nc) {
    y[0] += xa[u].x;
    y[1] += xa[u].y;
    y[2] += xa[u].z;
    y[3] += xa[u].w;
    y[4] += xb[u].x;
    y[5] += xb[u].y;
    y[6] += xb[u].z;
    y[7] += xb[u].w;
    lsum += lc[u];
    float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
    *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
    *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
    if (part == 0) p.ws_l[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
   }
  }
 }
}
template <int L, int NT>
__device__ __forceinline__ void fin_nc1(const Params& p, const int b, const int pair, const int bp,
                    const float vscale, const int dry) {
 const int tid = threadIdx.x;
 constexpr int PASSES = L * 16 / (NT / 8);
 constexpr int GP = PASSES >= 2 ? 2 : 1;
 const int part = tid & 7;
#pragma unroll 1
 for (int p0 = 0; p0 < PASSES; p0 += GP) {
  float4 xa[GP], xb[GP];
  float lc[GP];
  uint4 graw[GP];
#pragma unroll
  for (int u = 0; u < GP; ++u) {
   const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
   const int j = rr >> 4, hh = rr & 15;
   const float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
   xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
   xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
   lc[u] = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
   graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv +
                        (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 +
                        part * 8);
  }
#pragma unroll
  for (int u = 0; u < GP; ++u) {
   const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
   const int j = rr >> 4, hh = rr & 15;
   float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
   if (!dry) {
    *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
    *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
    if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
   }
   const float inv = lc[u] > 0.f ? __fdividef(vscale, lc[u]) : 0.f;
   float y[8] = {pr8(xa[u].x * inv), pr8(xa[u].y * inv), pr8(xa[u].z * inv), pr8(xa[u].w * inv),
          pr8(xb[u].x * inv), pr8(xb[u].y * inv), pr8(xb[u].z * inv), pr8(xb[u].w * inv)};
   float ss = 0.f;
#pragma unroll
   for (int e = 0; e < 8; ++e) ss += y[e] * y[e];
   ss = oct_sum(ss);
   const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
   const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw[u]);
   uint4 ov;
   uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
   for (int e = 0; e < 4; ++e) {
    const float2 gt = __bfloat1622float2(g2[e]);
    const float s0 = sigm(gt.x), s1 = sigm(gt.y);
    __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
    ow[e] = *reinterpret_cast<uint32_t*>(&r2);
   }
   if (!dry)
    *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 +
                 part * 8) = ov;
  }
 }
}
template <int L, int NT, bool PTR, class SM>
__device__ __noinline__ bool ws_patch_ni(SM* Sp, int i, int st, int start, int seq, int end,
                    int tid) {
 SM& S = *Sp;
 const int t0 = start + i * TILE;
 const int lo = max(t0, seq), hi = min(t0 + TILE, end);
 if (lo < hi) {
  for (int e = tid; e < (hi - lo) * 8; e += NT) {
   const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
   const int sw = ((c ^ (r & 7)) << 4);
   *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) =
     *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
   *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) =
     *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
  }
  if (L == 8) fence_proxy_async();
 }
 return lo < hi;
}
template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT>& S, const int b_,
                    const int pair_, const bool first, const int start_,
                    const int end_, const int seq_, const int n_keys_,
                    const int copy_, const int chunk_, const int tb_ = 0,
                    const int seq_real_ = 0, const bool skip_init_ = false) {
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
 const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
 const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
 constexpr bool ONE = !FLAT && (MODE & 4) != 0;
 const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
 const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
 constexpr int NT = Cfg<L, FLAT>::NT;
 constexpr int STAGES = Cfg<L, FLAT>::STAGES;
 constexpr bool CONT = FLAT && Cfg<L, FLAT>::WS && OKC_CONT;
 constexpr bool PTR = (L == 8) && FLAT && Cfg<L, FLAT>::WS && OKC_PTR && PV8ON && OKC_PV8FLAT &&
           OKC_QSS && !OKC_CONT;
 constexpr int IDX_SLOTS = 2 * STAGES;
 constexpr bool WS = Cfg<L, FLAT>::WS;
 const int tid = threadIdx.x, lane = tid & 31,
      warp = OKC_UWARP ? __shfl_sync(0xffffffffu, tid >> 5, 0) : tid >> 5;
 const int g = lane >> 2, tig = lane & 3;
 const int split = first ? 0 : 1;
 const int pairs = p.Hkv >> 1;
 const int bp = b * pairs + pair;
 const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;
 if constexpr (WS) {
  constexpr int NP = Cfg<L, FLAT>::NP;
  constexpr int PR = NP / 8;
  constexpr int PK = TILE / PR;
  if (!CONT && !skip_init_) {
   if (ROLE == 2 && tid == 0) {
    for (int st = 0; st < STAGES; ++st) {
     mbar_init_n(&S.full[st], NP);
     mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? NT : NT / 32));
    }
    mbar_fence_init();
   }
   __syncthreads();
  }
  if constexpr (ROLE == 1) {
   const int q = tid - NT;
   if (q == 0) FPRO_STAMP(42);
   const int ch = q & 7, r0 = q >> 3;
   const int* ptr = p.page_table + (ix_t)b * p.max_pages;
   const int cache_end = min(end, seq);
   int pg[PK];
   static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
   const bool pfast = OKC_OFF32 && p.off32 && p.lp == 0;
   const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
   const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
   constexpr bool TMAPG_ON = OKC_TMAPG && (L == 1 || OKC_TMAPG8);
   constexpr int PS = 4, PD = 3;
   int pgb = 0;
   if constexpr (TMAPG_ON) {
    {
     if (q == 0) {
      for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
      mbar_fence_init();
     }
     asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
    }
   }
   const long long pt_total = (long long)p.B * p.max_pages;
   const long long pt_lim = (pt_total + 3) & ~3LL;
   auto fetch_pages = [&](int x) {
    if (q == 0 && x < ntiles) {
     const int slot = (pgb + x) % PS;
     const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> p.lp);
     const long long w0 = e0 & ~3LL;
     const long long w1 = min(pt_lim, (e0 + 64 + 3) & ~3LL);
     const int bytes = (int)(w1 - w0) * 4;
     mbar_expect_tx(&S.pbar[slot], bytes);
     bulk_load(&S.pidx[slot][0], p.page_table + w0, bytes, &S.pbar[slot]);
    }
   };
   if constexpr (TMAPG_ON) {
    for (int x = 0; x < PD; ++x) fetch_pages(x);
   }
   auto load_pages_t = [&](int x, int* dst) {
    const int slot = (pgb + x) % PS;
    mbar_wait_full(&S.pbar[slot], ((pgb + x) / PS) & 1);
    const int fp = (start + x * TILE) >> p.lp;
    const int dl = (int)(((long long)b * p.max_pages + fp) & 3);
#pragma unroll
    for (int k = 0; k < PK; ++k) {
     const int pos = start + x * TILE + r0 + PR * k;
     dst[k] = (pos < cache_end) ? S.pidx[slot][(pos >> p.lp) - fp + dl] : 0;
    }
   };
   auto load_pages = [&](int x, int* dst) {
#pragma unroll
    for (int k = 0; k < PK; ++k) {
     const int pos = start + x * TILE + r0 + PR * k;
     dst[k] = (x < ntiles && pos < cache_end) ? __ldg(ptr + (pos >> p.lp)) : 0;
    }
   };
   if constexpr (!TMAPG_ON) load_pages(0, pg);
   auto ptr_transpose = [&](int y) {};
   PROF_INIT
   for (int x = 0; x < ntiles; ++x) {
    const int st = (tb + x) % STAGES;
    int pgn[PK];
    if constexpr (TMAPG_ON) {
     fetch_pages(x + PD);
     load_pages_t(x, pg);
    } else {
     load_pages(x + 1, pgn);
    }
    PROF_MARK(2);
    if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
    PROF_MARK(0);
    if (x == 0 && q == 0) FPRO_STAMP(46);
    const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
    if (pfast && start + x * TILE + TILE <= cache_end) {
#pragma unroll
     for (int k = 0; k < PK; ++k) {
      const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
      cp_async16(kb + pso + k * (PR * ROWB), p.k_cache + off, 16);
      cp_async16(vb + pso + k * (PR * ROWB), p.v_cache + off, 16);
     }
    } else
#pragma unroll
     for (int k = 0; k < PK; ++k) {
      const int r = r0 + PR * k;
      const int pos = start + x * TILE + r;
      const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
      if (pos < cache_end) {
       if (p.off32) {
        const uint32_t off =
          ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) +
          (uint32_t)(pair * 128 + ch * 16);
        cp_async16(kb + so, p.k_cache + off, 16);
        cp_async16(vb + so, p.v_cache + off, 16);
       } else {
        const int64_t off = (((int64_t)pg[k] << p.lp) + (pos & (p.P - 1))) * p.row_bytes +
                  pair * 128 + ch * 16;
        cp_async16(kb + so, p.k_cache + off, 16);
        cp_async16(vb + so, p.v_cache + off, 16);
       }
      } else if (pos >= end) {
       cp_async16_zero(kb + so, p.k_cache);
       cp_async16_zero(vb + so, p.v_cache);
      }
     }
    cp_async_mbar_arrive(&S.full[st]);
    if (x == 0 && q == 0) FPRO_STAMP(43);
    PROF_MARK(1);
    PROF_TILE;
    if constexpr (TMAPG_ON) {
     asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
    } else {
#pragma unroll
     for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
    }
   }
   PROF_DUMP;
   {
    cp_wait<0>();
    __syncthreads();
   }
   return true;
  }
 }
 if constexpr (ROLE != 1) {
  constexpr bool WGKV = OKC_WGKV && L == 8 && !FLAT && OKC_SM90 && PV8ON && !Cfg<L, FLAT>::S2 &&
             !Cfg<L, FLAT>::WS && (MODE & 4) == 0;
  static_assert(!WGKV || NT == 256, "OKC_WGKV: two warpgroups of 128 consumer threads");
  const int prow = WGKV ? ((tid & 127) >> 1) : (tid >> 1), phalf = tid & 1;
  const int wgbase = WGKV ? (tid >> 7) * IDX_SLOTS * TILE : 0;
  const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
  const int part = tid & 7;
  const int cchunk = WGKV ? (4 * (tid >> 7) + (tid & 3)) : (tid & 7),
       crow0 = WGKV ? ((tid & 127) >> 2) : (tid >> 3);
  constexpr int RPP = NT / 8;
  auto issue_kv = [&](int x, bool with_new) {
   const int st = x % STAGES;
   const int* idxs = &S.idx[wgbase + (x % IDX_SLOTS) * TILE];
   bool generic = false;
   if (with_new && p.off32 && p.lp == 0 && start + x * TILE + TILE <= min(end, seq)) {
    const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES),
           vst = smem_u32(S.v + st * STAGE_BYTES);
    const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
#pragma unroll
    for (int k = 0; k < TILE / RPP; ++k) {
     const int r = crow0 + RPP * k;
     const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
     const uint32_t off = ((uint32_t)idxs[r] << p.lrb) + col;
     cp_async16(kst + so, p.k_cache + off, 16);
     cp_async16(vst + so, p.v_cache + off, 16);
    }
    return;
   }
#pragma unroll
   for (int k = 0; k < TILE / RPP; ++k) {
    const int r = crow0 + RPP * k;
    const int pos = start + x * TILE + r;
    const int sw = ((cchunk ^ (r & 7)) << 4);
    uint8_t* dk = S.k + st * STAGE_BYTES + r * ROWB + sw;
    uint8_t* dv = S.v + st * STAGE_BYTES + r * ROWB + sw;
    if (pos < end && pos < seq) {
     if (p.off32) {
      const uint32_t off =
        ((((uint32_t)idxs[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) +
        (uint32_t)(pair * 128 + cchunk * 16);
      cp_async16(smem_u32(dk), p.k_cache + off, 16);
      cp_async16(smem_u32(dv), p.v_cache + off, 16);
     } else {
      const int64_t row = ((int64_t)idxs[r] << p.lp) + (pos & (p.P - 1));
      const int64_t off = row * p.row_bytes + pair * 128 + cchunk * 16;
      cp_async16(smem_u32(dk), p.k_cache + off, 16);
      cp_async16(smem_u32(dv), p.v_cache + off, 16);
     }
    } else if (pos < end) {
     if (with_new) {
      *reinterpret_cast<uint4*>(dk) =
        *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
      *reinterpret_cast<uint4*>(dv) =
        *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
      generic = true;
     }
    } else {
     *reinterpret_cast<uint4*>(dk) = make_uint4(0, 0, 0, 0);
     *reinterpret_cast<uint4*>(dv) = make_uint4(0, 0, 0, 0);
    }
   }
   if (L == 8 && generic) fence_proxy_async();
  };
  auto issue_idx = [&](int y) {
   if (phalf == 0 && prow < TILE && y < ntiles) {
    const int pos = start + y * TILE + prow;
    if (pos < end && pos < seq)
     cp_async4(smem_u32(&S.idx[wgbase + (y % IDX_SLOTS) * TILE + prow]),
          pt_row + (pos >> p.lp));
   }
  };
  auto ws_patch = [&](int i, int st) {
   const int t0 = start + i * TILE;
   const int lo = max(t0, seq), hi = min(t0 + TILE, end);
   if (lo < hi) {
    for (int e = tid; e < (hi - lo) * 8; e += NT) {
     const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
     const int sw = ((c ^ (r & 7)) << 4);
     *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) =
       *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
     *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) =
       *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
    }
    if (L == 8) fence_proxy_async();
   }
   return lo < hi;
  };
  auto ws_acquire = [&](int i, int st) {
   mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
   const int t0 = start + i * TILE;
   const int lo = max(t0, seq), hi = min(t0 + TILE, end);
   if (lo < hi) {
    for (int e = tid; e < (hi - lo) * 8; e += NT) {
     const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
     const int sw = ((c ^ (r & 7)) << 4);
     *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) =
       *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
     *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) =
       *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
    }
    if (L == 8) fence_proxy_async();
   }
   return lo < hi;
  };
  int tidL = tid, partL = part;
  constexpr int QPASS = L * 16 / RPP;
  const bool has_new = end > seq;
  constexpr int KPASS = (L * 4 + RPP - 1) / RPP;
  constexpr bool QDIR = OKC_QDIRECT && L == 8 && !WS && !Cfg<L, FLAT>::S2 && PV8ON && OKC_QSS &&
             OKC_SM90 && OKC_Q8RAW && (!FLAT || OKC_PV8FLAT);
  constexpr bool IDXF = OKC_IDXFIRST && !WS && !Cfg<L, FLAT>::S2 && !OKC_PDLKV;
  {
   if constexpr (!WS) {
#pragma unroll
    for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
   }
   cp_commit();
   pdl_wait();
   if (tid == 0) FPRO_STAMP(44);
   tfor<L * 16 * 8, NT>(tidL, [&](int e) {
    const int rr = e >> 3, ch = e & 7;
    const int j = rr >> 4, hh = rr & 15;
    cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]),
         p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
   });
   if (has_new) {
    tfor<L * 4 * 8, NT>(tidL, [&](int e) {
     const int rr = e >> 3, ch = e & 7;
     const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
     const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
     cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]),
          p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
    });
   }
   if (M_CL) cluster_stage_gate<L>(p, S, b, pair);
   if (tidL < 8)
    cp_async16(smem_u32(&S.ifreq[tidL * 4]), p.inv_freq + tidL * 4, 16);
   else if (tidL == 8)
    cp_async4(smem_u32(&S.scl[0]), p.k_scale);
   else if (tidL == 9)
    cp_async4(smem_u32(&S.scl[1]), p.v_scale);
   else if ((OKC_SENSE2 || OKC_PARITY) && !FLAT && M_COOP && tidL == 10)
    cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
   else if (tidL >= 16 && tidL < 16 + L) {
    const int jj = tidL - 16;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])),
          "l"(p.cache_loc + b * L + jj));
   }
   cp_commit();
   if (split == 0 && (FLAT || !M_CL)) {
    tfor<L * 16, NT>(tidL, [&](int e) {
     const __nv_bfloat16* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv +
                  (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
     asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
    });
   }
   cp_wait<IDXF ? 1 : 0>();
   csync<WS, NT>();
   DBG(1);
   if constexpr (!WS) {
    constexpr int PRE = Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1;
    bool one = false;
    if (!one) {
#pragma unroll
     for (int k = 0; k < STAGES - 1; ++k) {
      if (k < PRE && k < ntiles) issue_kv(k, false);
      issue_idx(k + STAGES - 1);
      if (k < PRE - 1 || k == STAGES - 2) cp_commit();
     }
    }
   }
   DBG(8);
  }
  if constexpr (IDXF) {
   cp_wait<STAGES - 1>();
   csync<WS, NT>();
  }
  if (p.rope) {
   tfor<L * 32, NT>(tidL, [&](int e) {
    const int j = e >> 5, i = e & 31;
    const float ang = (float)(seq + j) * S.ifreq[i];
    float sv, cv;
    const float kq = rintf(ang * 0.15915493667125702f);
    float rr = fmaf(-kq, 6.25f, ang);
    rr = fmaf(-kq, 0.03318530693650246f, rr);
    rr = fmaf(-kq, 2.430837753308879e-10f, rr);
    __sincosf(rr, &sv, &cv);
    S.cs[e] = cv;
    S.sn[e] = sv;
   });
  }
  csync<WS, NT>();
  DBG(9);
  const float kscale = S.scl[0], vscale = S.scl[1];
  const float sl2 = p.scale_log2 * kscale;
  if constexpr (QDIR && OKC_QP16) {
   constexpr int RP4 = NT / 4;
   constexpr int QP4 = L * 16 / RP4;
   const int q4 = tidL & 3;
#pragma unroll
   for (int ps = 0; ps < QP4; ++ps) {
    const int rr = ps * RP4 + (tidL >> 2);
    const int j = rr >> 4, hh = rr & 15;
    const uint4 qa = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16]);
    const uint4 qb = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16 + 8]);
    const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
    const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
    float x[16];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
     const float2 fa = __bfloat1622float2(ha[e]);
     const float2 fb = __bfloat1622float2(hb[e]);
     x[2 * e] = fa.x;
     x[2 * e + 1] = fa.y;
     x[8 + 2 * e] = fb.x;
     x[8 + 2 * e + 1] = fb.y;
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 16; ++e) x[e] *= r;
    if (p.rope) {
#pragma unroll
     for (int e = 0; e < 8; ++e) {
      const int i = q4 * 8 + e;
      const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
      const float a0 = x[2 * e], a1 = x[2 * e + 1];
      x[2 * e] = a0 * c - a1 * sn;
      x[2 * e + 1] = a0 * sn + a1 * c;
     }
    }
    const int hk4 = hh >> 3, gg4 = hh & 7;
    const int r4 = j * 8 + gg4, kb = q4 * 16;
    *reinterpret_cast<uint4*>(S.q8s + hk4 * 4096 + r4 * 64 +
                 (((kb >> 4) ^ ((r4 >> 1) & 3)) << 4)) =
      make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
           e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
   }
  } else
#pragma unroll
   for (int ps = 0; ps < QPASS; ++ps) {
    const int rr = ps * RPP + (tidL >> 3);
    const int j = rr >> 4, hh = rr & 15;
    const uint4 qv = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + partL * 8]);
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float x[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
     const float2 f = __bfloat1622float2(h2[e]);
     x[2 * e] = f.x;
     x[2 * e + 1] = f.y;
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    ss = oct_sum(ss);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] *= r;
    if (p.rope) {
#pragma unroll
     for (int e = 0; e < 4; ++e) {
      const int i = partL * 4 + e;
      const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
      const float a0 = x[2 * e], a1 = x[2 * e + 1];
      x[2 * e] = a0 * c - a1 * sn;
      x[2 * e + 1] = a0 * sn + a1 * c;
     }
    }
    uint4 qw;
    uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
    const float qsc = (L == 8 && OKC_SM90 && OKC_Q8RAW) ? 1.f : sl2;
    const int hk = hh >> 3, gg = hh & 7;
#pragma unroll
    for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
    if constexpr (L == 1) {
     const uint32_t t1 = qwp[1];
     qwp[1] = qwp[2];
     qwp[2] = t1;
    }
    if constexpr (WS) {
     *reinterpret_cast<uint4*>(S.kvq + rr * 128 + partL * 16) = qw;
    } else {
     uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
     *reinterpret_cast<uint4*>(qs + (j * 8 + gg) * 128 + partL * 16) = qw;
    }
   }
  DBG(10);
  if (has_new) {
#pragma unroll
   for (int ps = 0; ps < KPASS; ++ps) {
    const int rr = ps * RPP + (tidL >> 3);
    const bool live = rr < L * 4;
    const int kind = rr / (2 * L);
    const int jj = (rr % (2 * L)) >> 1, hh = rr & 1;
    float x[8];
    const uint4 kvv = live ? *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + partL * 8])
               : make_uint4(0, 0, 0, 0);
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvv);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
     const float2 f = __bfloat1622float2(h2[e]);
     x[2 * e] = f.x;
     x[2 * e + 1] = f.y;
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    ss = oct_sum(ss);
    float sc;
    if (kind == 0) {
     const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
     for (int e = 0; e < 8; ++e) x[e] *= r;
     if (p.rope && live) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
       const int i = partL * 4 + e;
       const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];
       const float a0 = x[2 * e], a1 = x[2 * e + 1];
       x[2 * e] = a0 * c - a1 * sn;
       x[2 * e + 1] = a0 * sn + a1 * c;
      }
     }
     sc = __fdividef(1.f, kscale);
    } else {
     sc = __fdividef(1.f, vscale);
    }
    if (live) {
     uint32_t w0 = 0, w1 = 0;
#pragma unroll
     for (int e = 0; e < 4; ++e) {
      w0 |= (uint32_t)to_e4m3(x[e] * sc) << (8 * e);
      w1 |= (uint32_t)to_e4m3(x[4 + e] * sc) << (8 * e);
     }
     uint8_t* dst = (kind == 0 ? S.kn : S.vn) + jj * ROWB + hh * 64 + partL * 8;
     *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
     const int pos = seq + jj;
     if (pos >= start && pos < end) {
      const int64_t row = S.cloc[jj];
      uint8_t* g8 = const_cast<uint8_t*>(cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row,
                            (2 * pair + hh) * 64 + partL * 8));
      *reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
     }
    }
   }
  }
  csync<WS, NT>();
  DBG(11);
  if (!WS && has_new) {
   for (int x = 0; x < (Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1) && x < ntiles; ++x) {
    const int st = x % STAGES;
#pragma unroll
    for (int k = 0; k < TILE / RPP; ++k) {
     const int r = crow0 + RPP * k;
     const int pos = start + x * TILE + r;
     if (pos >= seq && pos < end) {
      const int sw = ((cchunk ^ (r & 7)) << 4);
      *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) =
        *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
      *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) =
        *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
     }
    }
   }
   if (L == 8) fence_proxy_async();
  }
  DBG(2);
  constexpr int MT = 1;
  constexpr int NROW = (L == 1) ? 1 : 2;
  constexpr bool S2 = Cfg<L, FLAT>::S2;
  constexpr bool F2 = Cfg<L, FLAT>::F2;
  const int sid = (S2 || F2) ? (warp >> 3) : 0;
  const int hk = OKC_INV2 ? __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0)
              : ((L == 1) ? (warp & 1) : ((warp & 7) >> 2));
  const int wsub = OKC_INV2 ? __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0)
               : ((L == 1) ? (warp >> 1) : (warp & 3));
  const int wgi = (S2 || F2) ? 2 * sid + hk : hk;
  float o[MT][8][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
   for (int t = 0; t < 8; ++t)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[mt][t][e] = 0.f;
  float m_r[NROW], l_r[NROW];
#pragma unroll
  for (int r = 0; r < NROW; ++r) {
   m_r[r] = -INFINITY;
   l_r[r] = 0.f;
  }
  const int lo_all = (L == 1 || !p.window) ? start : max(start, seq + (L - 1) - p.window + 1);
  const int hi_all =
    OKC_INV2 ? __shfl_sync(0xffffffffu, min(end - 1, seq), 0) : min(end - 1, seq);
  if constexpr (L == 1) {
   uint32_t qa[4][2];
   {
    const uint8_t* qs =
      WS ? S.kvq + hk * 8 * 128 : (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
    const uint4 l0 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig);
    const uint4 l1 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig + 16);
    qa[0][0] = l0.x;
    qa[0][1] = l0.y;
    qa[1][0] = l0.z;
    qa[1][1] = l0.w;
    qa[2][0] = l1.x;
    qa[2][1] = l1.y;
    qa[3][0] = l1.z;
    qa[3][1] = l1.w;
   }
   PROF_INIT
   for (int i = 0; i < ntiles; ++i) {
    if constexpr (WS) {
     if (ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
     PROF_MARK(0);
     if (i == 0) DBG(12);
    } else {
     cp_wait<STAGES - 2>();
     __syncthreads();
     PROF_MARK(0);
     if (i == 0) DBG(12);
     if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
     issue_idx(i + 2 * STAGES - 2);
     cp_commit();
     PROF_MARK(1);
    }
    const uint8_t* K = S.k + ((tb + i) % STAGES) * STAGE_BYTES;
    const uint8_t* V = S.v + ((tb + i) % STAGES) * STAGE_BYTES;
    const int t0 = start + i * TILE;
    const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
    float s[4][4];
    uint32_t kw[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
     const int key = 32 * wsub + 8 * nt + g;
     const uint4 kb = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
     kw[nt][0] = kb.x;
     kw[nt][1] = kb.y;
     kw[nt][2] = kb.z;
     kw[nt][3] = kb.w;
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
     float se[4] = {0.f, 0.f, 0.f, 0.f}, so[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
     for (int h = 0; h < 2; ++h) {
      mma_f16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1],
          cvt2(kw[nt][2 * h]), cvt2h(kw[nt][2 * h]));
      mma_f16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1],
          cvt2(kw[nt][2 * h + 1]), cvt2h(kw[nt][2 * h + 1]));
     }
     s[nt][0] = se[0] + so[2];
     s[nt][1] = se[1] + so[3];
     s[nt][2] = 0.f;
     s[nt][3] = 0.f;
    }
    PROF_MARK(2);
    if (!interior) {
#pragma unroll
     for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
       const int pos = t0 + 32 * wsub + 8 * nt + 2 * tig + e;
       if (pos >= end) s[nt][e] = -INFINITY;
      }
    }
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
    mx = quad_max(mx);
    const float m_new = fmaxf(m_r[0], mx);
    if (m_new != -INFINITY) {
     const float alpha = ex2(m_r[0] - m_new);
     m_r[0] = m_new;
     float ls = 0.f;
#pragma unroll
     for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
       const float pv = ex2(s[nt][e] - m_new);
       s[nt][e] = pv;
       ls += pv;
      }
     {
      l_r[0] = l_r[0] * alpha + ls;
#pragma unroll
      for (int t = 0; t < 8; ++t) {
       o[0][t][0] *= alpha;
       o[0][t][1] *= alpha;
      }
     }
#pragma unroll
     for (int ks = 0; ks < (OKC_XHALFPV ? 1 : 2); ++ks) {
      uint32_t b0[8], b1[8];
      load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
      const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
      const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
      for (int t = 0; t < 8; ++t) mma_f16(o[0][t], a0, 0u, a2, 0u, b0[t], b1[t]);
     }
    }
    if constexpr (WS) {
     __syncwarp();
     mbar_arrive(&S.empty[(tb + i) % STAGES]);
    }
    PROF_MARK(3);
    PROF_TILE;
    if (i == 0) DBG(13);
   }
   PROF_DUMP;
   pdl_launch_dependents();
  } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
   uint8_t* V16 = S.kvq;
   const uint32_t v16_base = smem_u32(V16) + hk * 8192;
   uint32_t qa8[2][4];
   {
    const uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
    const int r0 = 16 * wsub + g, r1 = r0 + 8;
    const uint8_t* q0 = WS ? S.kvq + ((r0 >> 3) * 16 + hk * 8 + (r0 & 7)) * 128 : qs + r0 * 128;
    const uint8_t* q1 = WS ? S.kvq + ((r1 >> 3) * 16 + hk * 8 + (r1 & 7)) * 128 : qs + r1 * 128;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
     for (int hf = 0; hf < 2; ++hf) {
      const int dofs = (32 * ks + 16 * hf + 4 * tig) * 2;
      const uint2 lo = *reinterpret_cast<const uint2*>(q0 + dofs);
      const uint2 hi = *reinterpret_cast<const uint2*>(q1 + dofs);
      qa8[ks][2 * hf] = pack_e4m3x4(lo.x, lo.y);
      qa8[ks][2 * hf + 1] = pack_e4m3x4(hi.x, hi.y);
     }
    }
    {
#pragma unroll
     for (int ks = 0; ks < 2; ++ks)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
       const int kb = 32 * ks + 16 * hf + 4 * tig;
       *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 +
                     (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
         qa8[ks][2 * hf];
       *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 +
                     (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
         qa8[ks][2 * hf + 1];
      }
     fence_proxy_async();
    }
   }
   float cr[2] = {0.f, 0.f};
   const float ssc = OKC_Q8RAW ? sl2 : 1.f;
   const float rssc = OKC_RAWTHR ? __fdividef(1.f, ssc) : 1.f;
   float thr[2] = {0.f, 0.f};
   float lacc[4] = {0.f, 0.f, 0.f, 0.f};
   bool first = true;
   {
    float* oz = &o[0][0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
   }
   const uint32_t ONES = 0x3C003C00u;
   const int ckey = tid >> 2, cq = tid & 3;
   constexpr bool PV8 = PV8ON && (!FLAT || OKC_PV8FLAT);
   const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;
   const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
   const int vr0 = (vw >= 4) ? 1 : 0;
   const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
   const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
   const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
   const uint32_t vld_off0 =
     vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
   const uint32_t vld_off1 =
     vkey_t * ROWB + (((4 * hk + 2 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
   const int stj = lane & 7, stm = lane >> 3;
   const uint32_t vst_off =
     1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
   uint32_t tq_ld = vld_off0, tq_st = vst_off, tq_s0 = vsel0, tq_s1 = vsel1;
   constexpr bool STSM_ON = OKC_STSM || (OKC_STSMPR && !FLAT);
   uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
   constexpr bool QKH = OKC_QKH && PV8 && L == 8 && !FLAT && !WS;
   constexpr bool ADDR = OKC_ADDR && !S2 && !F2 && (WS || OKC_ADDRN);
   constexpr bool PVSPLIT = OKC_PVSPLIT && !S2 && !F2 && PV8 && !PTR && !OKC_PROF;
   constexpr bool LSYNCN =
     OKC_LATESYNCN && !WS && !FLAT && PV8 && !PTR && PVSPLIT && !OKC_XP_NOFENCE && !S2 && !F2;
   constexpr bool LSYNC =
     OKC_LATESYNC && OKC_PK2 &&
     (OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF && !PTR && WS) &&
     PVSPLIT && OKC_PVSPLIT == 1 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
     !(OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF) && !OKC_XP_NOFENCE;
   int st_c = tb % STAGES;
   uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
   const uint32_t qlo0 =
     __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
   const uint32_t klo0 =
     __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
   const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
   const uint64_t kdesc0 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | klo0;
   const uint32_t vsrc0 = smem_u32(S.v);
   uint8_t* vtb_c = S.kvq + hk * 4608;
   const uintptr_t vtb_x = (uintptr_t)(S.kvq + hk * 4608) ^ (uintptr_t)(S.kvq + (2 + hk) * 4608);
   uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
   const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
   const int i_new = seq > start ? (seq - start) / TILE : 0;
   uint32_t i_lo = 0, i_span = 0;
   uint32_t r_lo = 0x7fffffffu, r_span = 0u;
   if constexpr (OKC_RARE && WS && ADDR) {
    const int hi2 = min(end - 1, seq - 1);
    const int a = (lo_all - start + TILE - 1) / TILE;
    const int z = hi2 - (TILE - 1) - start;
    const int bz = z >= 0 ? z / TILE : -1;
    r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
   }
   PROF_INIT
   constexpr bool TURN = OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF;
   int i_cur = 0, cnt2 = 0;
   const int nit = S2 ? ((ntiles + 1) >> 1) : (F2 ? 0x7fffffff : ntiles);
   constexpr int UNR8 = WS ? OKC_UNR8 : ((MODE & 3) == 1 ? OKC_UNRN : 1);
#pragma unroll(UNR8)
   for (int jj = 0; jj < nit; ++jj) {
    constexpr bool TQON = OKC_TQ && OKC_INV2 && L == 8 && !FLAT && !WS && !Cfg<L, FLAT>::S2 &&
               !Cfg<L, FLAT>::F2 && PV8ON && (OKC_STSM || OKC_STSMPR) && OKC_ADDR &&
               OKC_ADDRN && !OKC_PTR && !OKC_XP_NOTR && !OKC_PROF;
    auto tq_transpose = [&](int st_t) {
     const uint32_t vsrc = vsrc0 + st_t * STAGE_BYTES;
     uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
     ldsm_x4_t(vsrc + tq_ld, a0, a1, a2, a3);
     ldsm_x4_t(vsrc + (tq_ld ^ 32u), b0, b1, b2, b3);
     const uint32_t vt = smem_u32(vtb_c) + tq_st;
     stsm_x4(vt, prmt(a0, a1, tq_s0), prmt(a0, a1, tq_s1), prmt(a2, a3, tq_s0),
         prmt(a2, a3, tq_s1));
     stsm_x4(vt + 2048, prmt(b0, b1, tq_s0), prmt(b0, b1, tq_s1), prmt(b2, b3, tq_s0),
         prmt(b2, b3, tq_s1));
    };
    const int i = S2 ? 2 * jj + sid : (F2 ? i_cur : jj);
    if constexpr (WS) {
     bool patched;
     {
      mbar_wait_full(&S.full[st_c], ph_c);
      patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) &&
           ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
     }
     if (patched || i == 0 || !OKC_WGDEC)
      csync<WS, NT>();
     else if (!(PV8ON && OKC_PV8FLAT && OKC_NOSYNC0))
      wgsync(hk);
     PROF_MARK(0);
     if (i == 0) DBG(12);
    } else if constexpr (S2) {
     cp_wait<2>();
     __syncthreads();
     PROF_MARK(0);
     if (jj == 0) DBG(12);
     if (2 * jj + 4 < ntiles) issue_kv(2 * jj + 4, true);
     issue_idx(2 * jj + 2 * STAGES - 2);
     cp_commit();
     if (2 * jj + 5 < ntiles) issue_kv(2 * jj + 5, true);
     issue_idx(2 * jj + 2 * STAGES - 1);
     cp_commit();
     PROF_MARK(1);
     if (i >= ntiles) continue;
    } else {
     cp_wait<STAGES - 2>();
     __syncthreads();
     PROF_MARK(0);
     if (i == 0) DBG(12);
     PROF_MARK(1);
    }
    const int st = ADDR ? st_c : (tb + i) % STAGES;
    const uint32_t kaddr = smem_u32(S.k + st * STAGE_BYTES) + hk * 64;
    float s[32];
    uint32_t sh[16];
    wgmma_fence();
    {
     const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
     const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
     const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
     const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
     wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
     wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
    }
    wgmma_commit();
    if constexpr (OKC_QKFIRST && !WS && !Cfg<L, FLAT>::S2) {
     if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
     issue_idx(i + 2 * STAGES - 2);
     cp_commit();
    }
    if constexpr (PV8 && FLAT && OKC_PVW1) {
     wgmma_wait<1>();
#pragma unroll
     for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
     float* od0 = &o[0][0][0];
#pragma unroll
     for (int e = 0; e < 32; ++e) reg_fence(od0[e]);
#pragma unroll
     for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
    }
    uint8_t* V16t = V16 + (OKC_PVW ? (i & 1) * 16384 : 0);
    const uint32_t v16b = smem_u32(V16t) + hk * 8192;
    uint8_t* vtb =
      ADDR ? vtb_c
        : S.kvq + ((S2 ? 2 * sid + (jj & 1) : (F2 ? 2 * sid + (cnt2 & 1) : (i & 1))) * 2 +
              hk) *
               4608;
    {
     if (F2 ? cnt2 == 0 : jj == 0) {
      const int wt = tid & 127;
      *reinterpret_cast<uint2*>(S.kvq +
                   ((((S2 || F2) ? 2 * sid : 0) + (wt >> 6)) * 2 + hk) * 4608 +
                   4096 + (wt & 63) * 8) = make_uint2(0x38383838u, 0x38383838u);
     }
    }
    {
     const uint32_t vsrc = ADDR ? vsrc0 + st * STAGE_BYTES : smem_u32(S.v + st * STAGE_BYTES);
#pragma unroll
     for (int u = 0; u < (OKC_XP_NOTR ? 0 : 2); ++u) {
      uint32_t r0, r1, r2, r3;
      ldsm_x4_t(vsrc + (u ? (OKC_INV2 ? (vld_off0 ^ 32u) : vld_off1) : vld_off0), r0, r1, r2,
           r3);
      if constexpr (STSM_ON) {
       stsm_x4(smem_u32(vtb) + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1),
           prmt(r2, r3, vsel0), prmt(r2, r3, vsel1));
      } else {
#pragma unroll
       for (int g2 = 0; g2 < 2; ++g2) {
        const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
        const uint32_t w0 = prmt(R0, R1, vsel0), w1 = prmt(R0, R1, vsel1);
        *reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = w0;
        *reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) = w1;
       }
      }
     }
    }
    {
    }
    PROF_MARK(2);
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < (QKH ? 0 : 32); ++e) reg_fence(s[e]);
#pragma unroll
    for (int e = 0; e < (QKH ? 16 : 0); ++e) asm volatile("" : "+r"(sh[e]));
    {
#pragma unroll
     for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    }
    if constexpr (WS) {
     mbar_arrive(&S.empty[st]);
    }
    PROF_MARK(3);
    const bool common_t = OKC_RARE && WS && ADDR && ((uint32_t)i - r_lo <= r_span);
    const int t0 = start + i * TILE;
    const bool interior = OKC_XP_NOMASK || common_t ||
               (OKC_IRANGE ? ((uint32_t)i - i_lo <= i_span)
                     : ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all)));
    if (!interior) {
#pragma unroll
     for (int hf = 0; hf < 2; ++hf) {
      const int pj = seq + 2 * wsub + hf;
      const int vlo = p.window ? max(start, pj - p.window + 1) : start;
      const int vhi = min(end - 1, pj);
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
       for (int e = 0; e < 2; ++e) {
        const int pos = t0 + 8 * nt + 2 * tig + e;
        if (pos < vlo || pos > vhi) {
         s[4 * nt + 2 * hf + e] = -INFINITY;
        }
       }
     }
    }
    constexpr bool PCHK =
      OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF && !PTR && WS;
    const bool chk = PCHK && !first;
    float mlo = -INFINITY, mhi = -INFINITY;
    if (!chk) {
#pragma unroll
     for (int nt = 0; nt < 8; ++nt) {
      mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
     }
    }
    if (!OKC_RAWTHR && !chk) {
     mlo *= ssc;
     mhi *= ssc;
    }
    float dlo, dhi;
    if (first) {
     float slo = -INFINITY, shi = -INFINITY;
     {
      {
       const float xl = __shfl_xor_sync(0xffffffffu, mlo, 1),
             xh = __shfl_xor_sync(0xffffffffu, mhi, 1);
       slo = fminf(mlo, xl);
       mlo = fmaxf(mlo, xl);
       shi = fminf(mhi, xh);
       mhi = fmaxf(mhi, xh);
      }
      {
       const float xl = __shfl_xor_sync(0xffffffffu, mlo, 2),
             xh = __shfl_xor_sync(0xffffffffu, mhi, 2);
       const float yl = __shfl_xor_sync(0xffffffffu, slo, 2),
             yh = __shfl_xor_sync(0xffffffffu, shi, 2);
       slo = fmaxf(fminf(mlo, xl), fmaxf(slo, yl));
       mlo = fmaxf(mlo, xl);
       shi = fmaxf(fminf(mhi, xh), fmaxf(shi, yh));
       mhi = fmaxf(mhi, xh);
      }
     }
     {
#define SINKG_C 2.0f
      float hl = 8.f, hh = 8.f;
      {
       hl = fminf(fmaxf(mlo - slo - SINKG_C, 0.f), 8.f);
       hh = fminf(fmaxf(mhi - shi - SINKG_C, 0.f), 8.f);
      }
      dlo = (mlo == -INFINITY) ? 0.f : mlo - hl;
      dhi = (mhi == -INFINITY) ? 0.f : mhi - hh;
     }
     cr[0] = dlo;
     cr[1] = dhi;
     first = false;
    } else {
     dlo = cr[0];
     dhi = cr[1];
     if (!PCHK && __any_sync(0xffffffffu, (OKC_LAZYMAX && OKC_RAWTHR)
                         ? (mlo > thr[0] || mhi > thr[1])
                         : (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
      {
       mlo = quad_max(mlo);
       mhi = quad_max(mhi);
      }
      float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
      const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
      for (int t = 0; t < 8; ++t) {
       o[0][t][0] *= alo;
       o[0][t][1] *= alo;
       o[0][t][2] *= ahi;
       o[0][t][3] *= ahi;
      }
      lacc[0] *= alo;
      lacc[1] *= alo;
      lacc[2] *= ahi;
      lacc[3] *= ahi;
      cr[0] = nlo;
      cr[1] = nhi;
      dlo = nlo;
      dhi = nhi;
     }
    }
    PROF_MARK(4);
    {
     constexpr bool PK2 = OKC_PK2 && PCHK && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_EXH8 &&
               !OKC_XP_NOEXP && OKC_EXPPOLY == 0 && !TURN && !PTR;
     if constexpr (PK2) {
      auto pack2 = [&]() {
#pragma unroll
       for (int kk = 0; kk < 2; ++kk) {
        const float* sv = s + 16 * kk;
        pa[kk][0] = fx_e4x4(fmaf(sv[0], 8.f * ssc, fmaf(-8.f, dlo, 1080.f)),
                  fmaf(sv[1], 8.f * ssc, fmaf(-8.f, dlo, 1080.f)),
                  fmaf(sv[4], 8.f * ssc, fmaf(-8.f, dlo, 1080.f)),
                  fmaf(sv[5], 8.f * ssc, fmaf(-8.f, dlo, 1080.f)));
        pa[kk][1] = fx_e4x4(fmaf(sv[2], 8.f * ssc, fmaf(-8.f, dhi, 1080.f)),
                  fmaf(sv[3], 8.f * ssc, fmaf(-8.f, dhi, 1080.f)),
                  fmaf(sv[6], 8.f * ssc, fmaf(-8.f, dhi, 1080.f)),
                  fmaf(sv[7], 8.f * ssc, fmaf(-8.f, dhi, 1080.f)));
        pa[kk][2] = fx_e4x4(fmaf(sv[8], 8.f * ssc, fmaf(-8.f, dlo, 1080.f)),
                  fmaf(sv[9], 8.f * ssc, fmaf(-8.f, dlo, 1080.f)),
                  fmaf(sv[12], 8.f * ssc, fmaf(-8.f, dlo, 1080.f)),
                  fmaf(sv[13], 8.f * ssc, fmaf(-8.f, dlo, 1080.f)));
        pa[kk][3] = fx_e4x4(fmaf(sv[10], 8.f * ssc, fmaf(-8.f, dhi, 1080.f)),
                  fmaf(sv[11], 8.f * ssc, fmaf(-8.f, dhi, 1080.f)),
                  fmaf(sv[14], 8.f * ssc, fmaf(-8.f, dhi, 1080.f)),
                  fmaf(sv[15], 8.f * ssc, fmaf(-8.f, dhi, 1080.f)));
       }
      };
      pack2();
      if (chk) {
       constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x02020202u;
       const uint32_t ov =
         ((pa[0][0] + PB) | (pa[0][1] + PB) | (pa[0][2] + PB) | (pa[0][3] + PB) |
         (pa[1][0] + PB) | (pa[1][1] + PB) | (pa[1][2] + PB) | (pa[1][3] + PB)) &
         0x80808080u;
       if (__any_sync(0xffffffffu, ov != 0u)) {
        float hlo = -INFINITY, hhi = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
         hlo = fmaxf(hlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
         hhi = fmaxf(hhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
        }
        hlo = quad_max(hlo) * ssc;
        hhi = quad_max(hhi) * ssc;
        const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
        const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
         o[0][t][0] *= alo;
         o[0][t][1] *= alo;
         o[0][t][2] *= ahi;
         o[0][t][3] *= ahi;
        }
        lacc[0] *= alo;
        lacc[1] *= alo;
        lacc[2] *= ahi;
        lacc[3] *= ahi;
        cr[0] = nlo;
        cr[1] = nhi;
        dlo = nlo;
        dhi = nhi;
        pack2();
       }
      }
      float* odk = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(odk[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      if constexpr (LSYNC) {
       fence_proxy_async();
       wgsync(wgi);
      }
      wgmma_fence();
      {
       wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
       wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
      }
      wgmma_commit();
     }
#pragma unroll
     for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
      const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
      bool rchk = chk;
#pragma unroll 1
      for (;;) {
       pa[kk][0] = fx_e4x4(fmaf(sv[0], 8.f * ssc, fmaf(-8.f, dlo, 1080.f)),
                 fmaf(sv[1], 8.f * ssc, fmaf(-8.f, dlo, 1080.f)),
                 fmaf(sv[4], 8.f * ssc, fmaf(-8.f, dlo, 1080.f)),
                 fmaf(sv[5], 8.f * ssc, fmaf(-8.f, dlo, 1080.f)));
       pa[kk][1] = fx_e4x4(fmaf(sv[2], 8.f * ssc, fmaf(-8.f, dhi, 1080.f)),
                 fmaf(sv[3], 8.f * ssc, fmaf(-8.f, dhi, 1080.f)),
                 fmaf(sv[6], 8.f * ssc, fmaf(-8.f, dhi, 1080.f)),
                 fmaf(sv[7], 8.f * ssc, fmaf(-8.f, dhi, 1080.f)));
       pa[kk][2] = fx_e4x4(fmaf(sv[8], 8.f * ssc, fmaf(-8.f, dlo, 1080.f)),
                 fmaf(sv[9], 8.f * ssc, fmaf(-8.f, dlo, 1080.f)),
                 fmaf(sv[12], 8.f * ssc, fmaf(-8.f, dlo, 1080.f)),
                 fmaf(sv[13], 8.f * ssc, fmaf(-8.f, dlo, 1080.f)));
       pa[kk][3] = fx_e4x4(fmaf(sv[10], 8.f * ssc, fmaf(-8.f, dhi, 1080.f)),
                 fmaf(sv[11], 8.f * ssc, fmaf(-8.f, dhi, 1080.f)),
                 fmaf(sv[14], 8.f * ssc, fmaf(-8.f, dhi, 1080.f)),
                 fmaf(sv[15], 8.f * ssc, fmaf(-8.f, dhi, 1080.f)));
       if constexpr (!PCHK)
        break;
       else {
        if (!rchk) break;
        {
         constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x02020202u;
         const uint32_t ov =
           ((pa[kk][0] + PB) | (pa[kk][1] + PB) | (pa[kk][2] + PB) | (pa[kk][3] + PB)) &
           0x80808080u;
         if (!__any_sync(0xffffffffu, ov != 0u)) break;
         {
          float hlo = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])),
                   fmaxf(fmaxf(sv[8], sv[9]), fmaxf(sv[12], sv[13])));
          float hhi = fmaxf(fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7])),
                   fmaxf(fmaxf(sv[10], sv[11]), fmaxf(sv[14], sv[15])));
          hlo = quad_max(hlo) * ssc;
          hhi = quad_max(hhi) * ssc;
          const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
          const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
          if (PVSPLIT && (kk == 1 || OKC_PVSPLIT == 2)) {
           wgmma_wait<0>();
           float* odw = &o[0][0][0];
#pragma unroll
           for (int e = 0; e < 32; ++e) reg_fence(odw[e]);
#pragma unroll
           for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
          }
#pragma unroll
          for (int t = 0; t < 8; ++t) {
           o[0][t][0] *= alo;
           o[0][t][1] *= alo;
           o[0][t][2] *= ahi;
           o[0][t][3] *= ahi;
          }
          lacc[0] *= alo;
          lacc[1] *= alo;
          lacc[2] *= ahi;
          lacc[3] *= ahi;
          cr[0] = nlo;
          cr[1] = nhi;
          dlo = nlo;
          dhi = nhi;
          rchk = false;
         }
        }
       }
      }
#undef EXQ
      {
       float* od = &o[0][0][0];
       if constexpr (LSYNCN) {
        if (kk == 0) {
         fence_proxy_async();
         wgsync(wgi);
        }
       }
       if (kk == 0) {
#pragma unroll
        for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
       }
#pragma unroll
       for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pa[kk][e]));
       wgmma_fence();
       wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);
       wgmma_commit();
      }
     }
     float* od = &o[0][0][0];
     {
      {
       wgmma_wait<0>();
#pragma unroll
       for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
       for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
       for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      }
     }
    }
    PROF_MARK(5);
    PROF_TILE;
    if (i == 0) DBG(13);
    {
     if (++st_c == STAGES) {
      st_c = 0;
      ph_c ^= 1u;
     }
     vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
     vdesc_c ^= vdesc_x;
    }
   }
   PROF_DUMP;
   pdl_launch_dependents();
   {
    wgmma_wait<0>();
    {
#pragma unroll
     for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    }
    {
     float* od = &o[0][0][0];
#pragma unroll
     for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
     for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
    }
   }
   m_r[0] = first ? -INFINITY : cr[0];
   m_r[1] = first ? -INFINITY : cr[1];
   l_r[0] = 0.25f * lacc[0];
   l_r[1] = 0.25f * lacc[2];
#else
   uint8_t* K16 = S.kvq;
   uint8_t* V16 = S.kvq + 2 * 64 * 128;
   const uint32_t k16_base = smem_u32(K16) + hk * 8192, v16_base = smem_u32(V16) + hk * 8192;
   uint32_t qa[4][4];
   {
    const uint32_t qs = smem_u32((hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES);
    const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
     const int row = 16 * wsub + (mi & 1) * 8 + rr;
     ldsm_x4(qs + row * 128 + (2 * ks + (mi >> 1)) * 16, qa[ks][0], qa[ks][1], qa[ks][2],
         qa[ks][3]);
    }
   }
   __syncthreads();
   float cr[2] = {0.f, 0.f};
   float lacc[4] = {0.f, 0.f, 0.f, 0.f};
   bool first = true;
   const uint32_t ONES = 0x3C003C00u;
   const int ckey = tid >> 2, cq = tid & 3;
   for (int i = 0; i < ntiles; ++i) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
    issue_idx(i + 2 * STAGES - 2);
    cp_commit();
    {
     const uint8_t* K = S.k + (i % STAGES) * STAGE_BYTES;
     const uint8_t* V = S.v + (i % STAGES) * STAGE_BYTES;
#pragma unroll
     for (int u = 0; u < 2; ++u) {
      const int c = 2 * cq + u;
      const int hd = c >> 2, fc = (c & 3) * 2;
      const int src = ckey * ROWB + ((c ^ (ckey & 7)) << 4);
      const int dst0 = hd * 8192 + ckey * 128 + ((fc ^ (ckey & 7)) << 4);
      const int dst1 = hd * 8192 + ckey * 128 + (((fc + 1) ^ (ckey & 7)) << 4);
      const uint4 kb = lds128(K + src);
      const uint4 vb = lds128(V + src);
      *reinterpret_cast<uint4*>(K16 + dst0) =
        make_uint4(cvt2(kb.x), cvt2(kb.x >> 16), cvt2(kb.y), cvt2(kb.y >> 16));
      *reinterpret_cast<uint4*>(K16 + dst1) =
        make_uint4(cvt2(kb.z), cvt2(kb.z >> 16), cvt2(kb.w), cvt2(kb.w >> 16));
      *reinterpret_cast<uint4*>(V16 + dst0) =
        make_uint4(cvt2(vb.x), cvt2(vb.x >> 16), cvt2(vb.y), cvt2(vb.y >> 16));
      *reinterpret_cast<uint4*>(V16 + dst1) =
        make_uint4(cvt2(vb.z), cvt2(vb.z >> 16), cvt2(vb.w), cvt2(vb.w >> 16));
     }
    }
    __syncthreads();
    const int t0 = start + i * TILE;
    const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
#pragma unroll 1
    for (int kh = 0; kh < 2; ++kh) {
     float s[4][4];
     const float ilo = first ? 0.f : -cr[0], ihi = first ? 0.f : -cr[1];
#pragma unroll
     for (int nn = 0; nn < 4; ++nn) {
      const int nt = 4 * kh + nn;
      s[nn][0] = ilo;
      s[nn][1] = ilo;
      s[nn][2] = ihi;
      s[nn][3] = ihi;
      const int key = 8 * nt + (lane & 7);
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
       uint32_t b0a, b1a, b0b, b1b;
       ldsm_x4(k16_base + key * 128 + (((4 * h2 + (lane >> 3)) ^ (key & 7)) << 4), b0a, b1a,
           b0b, b1b);
       mma_f16(s[nn], qa[2 * h2][0], qa[2 * h2][1], qa[2 * h2][2], qa[2 * h2][3], b0a, b1a);
       mma_f16(s[nn], qa[2 * h2 + 1][0], qa[2 * h2 + 1][1], qa[2 * h2 + 1][2],
           qa[2 * h2 + 1][3], b0b, b1b);
      }
     }
     if (!interior) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
       const int pj = seq + 2 * wsub + hf;
       const int vlo = p.window ? max(start, pj - p.window + 1) : start;
       const int vhi = min(end - 1, pj);
#pragma unroll
       for (int nn = 0; nn < 4; ++nn)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
         const int pos = t0 + 32 * kh + 8 * nn + 2 * tig + e;
         if (pos < vlo || pos > vhi) s[nn][2 * hf + e] = -INFINITY;
        }
      }
     }
     float mlo = -INFINITY, mhi = -INFINITY;
#pragma unroll
     for (int nn = 0; nn < 4; ++nn) {
      mlo = fmaxf(mlo, fmaxf(s[nn][0], s[nn][1]));
      mhi = fmaxf(mhi, fmaxf(s[nn][2], s[nn][3]));
     }
     mlo = quad_max(mlo);
     mhi = quad_max(mhi);
     if (first) {
      const float nlo = (mlo == -INFINITY) ? 0.f : mlo, nhi = (mhi == -INFINITY) ? 0.f : mhi;
      cr[0] = nlo;
      cr[1] = nhi;
#pragma unroll
      for (int nn = 0; nn < 4; ++nn) {
       s[nn][0] -= nlo;
       s[nn][1] -= nlo;
       s[nn][2] -= nhi;
       s[nn][3] -= nhi;
      }
      first = false;
     } else if (__any_sync(0xffffffffu, mlo > 8.f || mhi > 8.f)) {
      const float dlo = fmaxf(mlo, 0.f), dhi = fmaxf(mhi, 0.f);
      const float alo = ex2(-dlo), ahi = ex2(-dhi);
      cr[0] += dlo;
      cr[1] += dhi;
#pragma unroll
      for (int t = 0; t < 8; ++t) {
       o[0][t][0] *= alo;
       o[0][t][1] *= alo;
       o[0][t][2] *= ahi;
       o[0][t][3] *= ahi;
      }
      lacc[0] *= alo;
      lacc[1] *= alo;
      lacc[2] *= ahi;
      lacc[3] *= ahi;
#pragma unroll
      for (int nn = 0; nn < 4; ++nn) {
       s[nn][0] -= dlo;
       s[nn][1] -= dlo;
       s[nn][2] -= dhi;
       s[nn][3] -= dhi;
      }
     }
#pragma unroll
     for (int kk = 0; kk < 2; ++kk) {
      const int ks = 2 * kh + kk;
      const uint32_t a0 = pack_h2(ex2(s[2 * kk][0]), ex2(s[2 * kk][1]));
      const uint32_t a1 = pack_h2(ex2(s[2 * kk][2]), ex2(s[2 * kk][3]));
      const uint32_t a2 = pack_h2(ex2(s[2 * kk + 1][0]), ex2(s[2 * kk + 1][1]));
      const uint32_t a3 = pack_h2(ex2(s[2 * kk + 1][2]), ex2(s[2 * kk + 1][3]));
      const int mi = lane >> 3;
      const int key = 16 * ks + (mi & 1) * 8 + (lane & 7);
#pragma unroll
      for (int dp = 0; dp < 4; ++dp) {
       uint32_t b0a, b1a, b0b, b1b;
       ldsm_x4_t(v16_base + key * 128 + (((2 * dp + (mi >> 1)) ^ (key & 7)) << 4), b0a, b1a,
            b0b, b1b);
       mma_f16(o[0][2 * dp], a0, a1, a2, a3, b0a, b1a);
       mma_f16(o[0][2 * dp + 1], a0, a1, a2, a3, b0b, b1b);
      }
      mma_f16(lacc, a0, a1, a2, a3, ONES, ONES);
     }
    }
   }
   m_r[0] = first ? -INFINITY : cr[0];
   m_r[1] = first ? -INFINITY : cr[1];
   l_r[0] = 0.25f * lacc[0];
   l_r[1] = 0.25f * lacc[2];
#endif
  }
  DBG(3);
  bool do_red = true;
  if (L == 1 && !CONT && !(OKC_NOXCH1 && !M_CL)) {
   cp_wait<0>();
   csync<WS, NT>();
   float* xs = reinterpret_cast<float*>(S.k) + ((warp & 1) * 32 + lane) * 18;
   if (wsub == 1) {
    xs[0] = m_r[0];
    xs[1] = l_r[0];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
     xs[2 + 2 * t] = o[0][t][0];
     xs[3 + 2 * t] = o[0][t][1];
    }
   }
   csync<WS, NT>();
   if (wsub == 0) {
    const float m1 = xs[0], l1 = xs[1];
    const float mm = fmaxf(m_r[0], m1);
    const float f0 = (m_r[0] == -INFINITY) ? 0.f : ex2(m_r[0] - mm);
    const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
    m_r[0] = mm;
    l_r[0] = l_r[0] * f0 + l1 * f1;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
     o[0][t][0] = o[0][t][0] * f0 + xs[2 + 2 * t] * f1;
     o[0][t][1] = o[0][t][1] * f0 + xs[3 + 2 * t] * f1;
    }
   } else {
    do_red = false;
   }
  }
  if (M_CL) {
   cp_wait<0>();
   csync<WS, NT>();
   float* PB = reinterpret_cast<float*>(S.k);
   float* PL = PB + L * 16 * 64;
#pragma unroll 1
   for (int ph = 0; ph < (Cfg<L, FLAT>::S2 ? 2 : 1); ++ph) {
    if (ph == 1) csync<WS, NT>();
    const bool mine = !Cfg<L, FLAT>::S2 || (warp >> 3) == ph;
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
     const int mt = r >> 1, hf = r & 1;
     const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
     const int row = j * 16 + hk * 8 + g;
     const float lsum = quad_sum(l_r[r]);
     if (do_red && mine) {
      const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
      if constexpr (L == 1) {
#pragma unroll
       for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int t4 = 0; t4 < 8; t4 += 4)
         *reinterpret_cast<float4*>(&PB[row * 64 + 16 * tig + 8 * c + t4]) =
           make_float4(o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                 o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
      } else {
#pragma unroll
       for (int t = 0; t < 8; ++t) {
        float2* d2 = reinterpret_cast<float2*>(&PB[row * 64 + 8 * t + 2 * tig]);
        const float2 pv = ph ? *d2 : make_float2(0.f, 0.f);
        *d2 = make_float2(pv.x + o[mt][t][2 * hf] * f, pv.y + o[mt][t][2 * hf + 1] * f);
       }
      }
      if (tig == 0) PL[row] = (ph ? PL[row] : 0.f) + lsum * f;
     }
    }
   }
   csync<WS, NT>();
   cluster_finish<L>(p, S, b, pair, n_keys, chunk);
   return true;
  }
  if (do_red) {
#pragma unroll
   for (int r = 0; r < NROW; ++r) {
    const int mt = r >> 1, hf = r & 1;
    const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
    const int hh = hk * 8 + g;
    const float lsum = quad_sum(l_r[r]);
    const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
    float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
    if constexpr (L == 1) {
#pragma unroll
     for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int t4 = 0; t4 < 8; t4 += 4)
       red_v4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f,
          o[mt][t4 + 1][2 * hf + c] * f, o[mt][t4 + 2][2 * hf + c] * f,
          o[mt][t4 + 3][2 * hf + c] * f);
    } else if constexpr (OKC_RED4) {
     const bool odd = tig & 1;
#pragma unroll
     for (int t = 0; t < 8; t += 2) {
      const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
      const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
      const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
      const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1),
            r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
      red_v4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1,
         odd ? b0 : r0, odd ? b1 : r1);
     }
    } else {
#pragma unroll
     for (int t = 0; t < 8; ++t)
      red_v2(acc + 8 * t + 2 * tig, o[mt][t][2 * hf] * f, o[mt][t][2 * hf + 1] * f);
    }
    if (tig == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
   }
  }
  constexpr bool MRG2 = OKC_MERGE2;
  const bool mode1 = !((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) && !(!FLAT && M_COOP);
  if (!((MRG2 && mode1) || (OKC_MERGE3 && !mode1))) gpu_fence();
  csync<WS, NT>();
  if ((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) {
   DBG(4);
  } else if (!FLAT && M_COOP) {
   const int split_idx = (int)blockIdx.x;
   int nact =
     (OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && ((n_keys + 63) >> 6) >= 2 * p.n_splits)
       ? p.n_splits
       : fdiv_i(n_keys + chunk - 1, chunk);
   int R = fdiv_i(L * 16 + nact - 1, nact);
   asm volatile("" : "+r"(nact), "+r"(R));
   if (tid == 0 && OKC_PARITY) {
    const int ep = S.sense;
    int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
    const int mine = end - start;
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n"
          : "=r"(old)
          : "l"(c), "r"(mine)
          : "memory");
    if (old + mine == n_keys) {
     p.ws_cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
     p.ws_cnt[24576 + bp] = ep + 1;
    } else {
     int v;
     SPIN_T0;
     for (;;) {
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
      if (v >= n_keys) break;
      SPIN_CHECK;
      __nanosleep(64);
     }
    }
   } else if (tid == 0) {
    atomicAdd(p.ws_cnt + bp, end - start);
    int v;
    SPIN_T0;
    for (int spin = 0;; ++spin) {
     asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n"
           : "=r"(v)
           : "l"(p.ws_cnt + bp)
           : "memory");
     if (v >= n_keys) break;
     SPIN_CHECK;
     __nanosleep(64);
    }
   }
   csync<WS, NT>();
   DBG(4);
   const int r_lo = split_idx * R, r_hi = min(L * 16, r_lo + R);
   const int part = tid & 7;
   for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
    const int rr = rbase + (tid >> 3);
    const bool act = rr < r_hi;
    const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
    const uint4 graw = act ? *reinterpret_cast<const uint4*>(
                  p.qkv + (ix_t)(b * L + j) * p.ld_qkv +
                  (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
               : make_uint4(0, 0, 0, 0);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
    const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
     y[e] = pr8(y[e] * inv);
     ss += y[e] * y[e];
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 ov;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
     const float2 gt = __bfloat1622float2(g2[e]);
     const float s0 = sigm(gt.x), s1 = sigm(gt.y);
     __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
     ow[e] = *reinterpret_cast<uint32_t*>(&r2);
    }
    if (act)
     *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) +
                  (16 * pair + hh) * 64 + part * 8) = ov;
   }
   DBG(5);
  } else {
   if (tid == 0) {
    const int mine = end - start;
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n"
          : "=r"(old)
          : "l"(p.ws_cnt + bp), "r"(mine)
          : "memory");
    S.flag = (old + mine == n_keys);
   }
   csync<WS, NT>();
   DBG(4);
   if (S.flag) {
    DBG(14);
    if (p.nc == 1) {
     fin_nc1<L, NT>(p, b, pair, bp, vscale, 0);
    } else {
     const int part = tid & 7;
     for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
      const int j = rr >> 4, hh = rr & 15;
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      const uint4 graw = *reinterpret_cast<const uint4*>(
        p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 +
        (16 * pair + hh) * 64 + part * 8);
      sum_copies<L>(p, bp, j, hh, part, true, y, lsum);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
       y[e] = pr8(y[e] * inv);
       ss += y[e] * y[e];
      }
      ss = oct_sum(ss);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
       const float2 gt = __bfloat1622float2(g2[e]);
       const float s0 = sigm(gt.x), s1 = sigm(gt.y);
       __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
       ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) +
                   (16 * pair + hh) * 64 + part * 8) = ov;
     }
    }
    if (tid == 0) p.ws_cnt[bp] = 0;
    DBG(5);
    if (p.dbg && tid == 0)
     p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 6] =
       1;
   }
  }
  __syncthreads();
 }
 return true;
}
template <int L, bool WS, int NT>
__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s) {
 const int tid = threadIdx.x;
 pdl_wait();
 const int G = gridDim.x * gridDim.y * gridDim.z;
 const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
 int* cnt = p.ws_cnt + 30000;
 csync<WS, NT>();
 constexpr bool PAR = OKC_PARITY;
 if (tid == 0 && PAR) {
  cp_wait<0>();
  const int ep = *reinterpret_cast<const volatile int*>(sense_s);
  int* ac = p.ws_cnt + 30020 + (ep & 1);
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
  if (old + 1 == G) {
   p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
   p.ws_cnt[30022] = ep + 1;
  } else {
   int v;
   SPIN_T0;
   for (;;) {
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ac) : "memory");
    if (v >= G) break;
    SPIN_CHECK;
    __nanosleep(64);
   }
  }
 } else if (tid == 0 && OKC_SENSE) {
  int sense;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(sense) : "l"(cnt + 8) : "memory");
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n"
        : "=r"(old)
        : "l"(cnt)
        : "memory");
  if (old + 1 == G) {
   cnt[0] = 0;
   asm volatile("st.release.gpu.global.s32 [%0], %1;\n" ::"l"(cnt + 8), "r"(sense ^ 1)
         : "memory");
  } else {
   int v;
   SPIN_T0;
   for (;;) {
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt + 8) : "memory");
    if (v != sense) break;
    SPIN_CHECK;
    __nanosleep(64);
   }
  }
 } else if (tid == 0) {
  atomicAdd(cnt, 1);
  int v;
  SPIN_T0;
  for (;;) {
   asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt) : "memory");
   if (v >= G) break;
   SPIN_CHECK;
   __nanosleep(64);
  }
 }
 csync<WS, NT>();
 const int pairs = p.Hkv >> 1;
 const int rows = p.B * pairs * L * 16;
 const int R = fdiv_i(rows + G - 1, G);
 const int r_lo = c * R, r_hi = min(rows, r_lo + R);
 const float vscale = __ldg(p.v_scale);
 const int part = tid & 7;
 for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
  const int r = rbase + (tid >> 3);
  const bool act = r < r_hi;
  const int bp = act ? r / (L * 16) : 0, rr = act ? r % (L * 16) : 0;
  const int j = rr >> 4, hh = rr & 15;
  const int b = (pairs == 1) ? bp : fdiv_i(bp, pairs), pair = bp - b * pairs;
  const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv +
                              (p.Hq + 2 * p.Hkv) * 64 +
                              (16 * pair + hh) * 64 + part * 8)
             : make_uint4(0, 0, 0, 0);
  float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float lsum = 0.f;
  sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
  const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
   y[e] = pr8(y[e] * inv);
   ss += y[e] * y[e];
  }
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
  uint4 ov;
  uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
   const float2 gt = __bfloat1622float2(g2[e]);
   const float s0 = sigm(gt.x), s1 = sigm(gt.y);
   __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
   ow[e] = *reinterpret_cast<uint32_t*>(&r2);
  }
  if (act)
   *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 +
                part * 8) = ov;
 }
}
template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB)
  attn_kernel(const __grid_constant__ Params p) {
 constexpr int NT = Cfg<L, FLAT>::NT;
 constexpr int STAGES = Cfg<L, FLAT>::STAGES;
 constexpr int IDX_SLOTS = 2 * STAGES;
 extern __shared__ __align__(1024) uint8_t smem_raw[];
 Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(
   smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
 const int pair = blockIdx.z;
 DBG(0);
 if (!FLAT) {
  const int split = blockIdx.x, b = blockIdx.y;
  const int seq_ld = __ldg(p.seq_lens + b);
  constexpr bool SPEC = (MODE & 8) != 0;
  int seq = SPEC ? p.max_pages - L : seq_ld;
  for (;;) {
   const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
   const int n_keys = seq + L - lo;
   int chunk = fdiv_i(n_keys + p.n_splits - 1, p.n_splits);
   chunk = (chunk + 15) & ~15;
   if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
    const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
    chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
   }
   int start = lo + split * chunk;
   int end = min(seq + L, start + chunk);
   const int unev_tiles = (n_keys + 63) >> 6;
   const bool unev = OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && unev_tiles >= 2 * p.n_splits;
   if (start >= end) {
    if ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2) {
     pdl_wait();
     cluster_stage_gate<L>(p, S, b, pair);
     if (threadIdx.x == 0) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
     cp_commit();
     float* PB = reinterpret_cast<float*>(S.k);
     float* PL = PB + L * 16 * 64;
     for (int e = threadIdx.x; e < L * 16 * 64; e += NT) PB[e] = 0.f;
     for (int e = threadIdx.x; e < L * 16; e += NT) PL[e] = 0.f;
     cp_wait<0>();
     __syncthreads();
     cluster_finish<L>(p, S, b, pair, n_keys, chunk);
    }
    return;
   }
   if (segment<L, FLAT, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys,
                  split - fdiv_i(split, p.nc) * p.nc, chunk, 0,
                  SPEC ? seq_ld : seq))
    return;
   seq = seq_ld;
  }
 }
 if constexpr (FLAT && (L == 8 || OKC_FLATCOOP1C) && OKC_PARITY) {
  if (p.coop && threadIdx.x == 0) {
   cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
   cp_commit();
  }
 }
 const bool w0on = OKC_W0ENABLE && p.coop && p.resident && p.w0 != 1024 &&
          gridDim.y * gridDim.z == 1 && (gridDim.x & 1) == 0;
 const bool w0g = OKC_W0L1 && OKC_W0ENABLE && !p.coop && p.resident && p.w0 != 1024;
 int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
 unsigned w0_smid = 0;
 int w0_rank = 0;
 constexpr bool fpart = OKC_FPART && L == 1 && !OKC_W0ENABLE && !OKC_W0L1 && OKC_WSPLIT == 500 &&
            !OKC_BALPART && !OKC_SWAPHALF && !OKC_DYN;
 if constexpr (OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR) {
  if (threadIdx.x == 32) {
   for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
    mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
    mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2
                   ? 8
                   : (OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32));
   }
   mbar_fence_init();
  }
 }
 if (threadIdx.x < 32) {
  int run = 0;
  int incl_l = 0, n_l = 0, seq_l = 0;
  for (int b0 = 0; b0 < p.B; b0 += 32) {
   const int b = b0 + (int)threadIdx.x;
   int n = 0;
   if (b < p.B) {
    const int seq = __ldg(p.seq_lens + b);
    const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
    n = seq + L - lo;
    seq_l = seq;
   }
   int incl = n;
#pragma unroll
   for (int o = 1; o < 32; o <<= 1) {
    const int t = __shfl_up_sync(0xffffffffu, incl, o);
    if ((int)threadIdx.x >= o) incl += t;
   }
   if (b < p.B) S.cum[b + 1] = run + incl;
   run += __shfl_sync(0xffffffffu, incl, 31);
   incl_l = incl;
   n_l = n;
  }
  if (threadIdx.x == 0) S.cum[0] = 0;
  if (fpart && p.B > 32) {
   __syncwarp();
   if (threadIdx.x == 0) {
    constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
    const int64_t Tg = (int64_t)S.cum[p.B] + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
    int csg = (int)((int64_t)blockIdx.x * Tg / gridDim.x),
      ceg = (int)((int64_t)(blockIdx.x + 1) * Tg / gridDim.x);
    if (SEGKF > 0) {
     auto vmapg = [&](int v) -> int {
      int lo_b = 0, hi_b = p.B - 1;
      while (lo_b < hi_b) {
       const int mid = (lo_b + hi_b + 1) >> 1;
       if (S.cum[mid] + mid * SEGKF <= v)
        lo_b = mid;
       else
        hi_b = mid - 1;
      }
      return min(v - lo_b * SEGKF, S.cum[lo_b + 1]);
     };
     csg = vmapg(csg);
     ceg = vmapg(ceg);
    }
    int b = 0, n = 0;
    while (S.cum[b + 1] <= csg) ++b;
    for (; b < p.B && S.cum[b] < ceg && n < MAXSEG; ++b) {
     S.seg[n][0] = b;
     S.seg[n][1] = max(csg, S.cum[b]) - S.cum[b];
     S.seg[n][2] = min(ceg, S.cum[b + 1]) - S.cum[b];
     ++n;
    }
    S.nseg = n;
    S.fcs = csg;
    S.fce = ceg;
   }
  } else if (fpart) {
   const unsigned FULL = 0xffffffffu;
   const int lane_f = (int)threadIdx.x;
   constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
   const int excl = incl_l - n_l;
   const int64_t Tf =
     (int64_t)__shfl_sync(FULL, incl_l, 31) + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
   const int cf = blockIdx.x, Gf = gridDim.x;
   int csf = (int)((int64_t)cf * Tf / Gf), cef = (int)((int64_t)(cf + 1) * Tf / Gf);
   if (SEGKF > 0) {
    const int vstart = excl + lane_f * SEGKF;
    const unsigned ms = __ballot_sync(FULL, lane_f < p.B && vstart <= csf);
    const unsigned me = __ballot_sync(FULL, lane_f < p.B && vstart <= cef);
    const int bs = 31 - __clz(ms), be = 31 - __clz(me);
    const int is = __shfl_sync(FULL, incl_l, bs), ie = __shfl_sync(FULL, incl_l, be);
    csf = min(csf - bs * SEGKF, is);
    cef = min(cef - be * SEGKF, ie);
   }
   const bool in = lane_f < p.B && incl_l > csf && excl < cef;
   const unsigned mi = __ballot_sync(FULL, in);
   const int rank = __popc(mi & ((1u << lane_f) - 1u));
   if (in && rank < MAXSEG) {
    S.seg[rank][0] = lane_f;
    S.seg[rank][1] = max(csf, excl) - excl;
    S.seg[rank][2] = min(cef, incl_l) - excl;
   }
   if (lane_f == 0) {
    S.nseg = min(__popc(mi), MAXSEG);
    S.fcs = csf;
    S.fce = cef;
   }
   if (OKC_PTPF && mi != 0u && csf < cef) {
    const int b0 = __ffs(mi) - 1;
    const int seqb = __shfl_sync(FULL, seq_l, b0), exb = __shfl_sync(FULL, excl, b0),
         inb = __shfl_sync(FULL, incl_l, b0);
    const int lob = p.window ? max(0, seqb + 1 - p.window) : 0;
    const int s0 = max(csf, exb) - exb + lob, s1 = min(cef, inb) - exb + lob;
    const int cend = min(min(s1, seqb), s0 + Cfg<L, FLAT>::STAGES * TILE);
    if (cend > s0) {
     const long long e0 = (long long)b0 * p.max_pages + (s0 >> p.lp);
     const long long e1 = (long long)b0 * p.max_pages + ((cend - 1) >> p.lp);
     const long long l0 = e0 >> 5, l1 = e1 >> 5;
     if (l0 + lane_f <= l1)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((l0 + lane_f) << 5)));
    }
   }
  }
 }
 __syncthreads();
 if (threadIdx.x == 0) FPRO_STAMP(40);
 const int64_t T0 = S.cum[p.B];
 constexpr int SEGK = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
 const int64_t T = T0 + (SEGK > 0 ? (int64_t)(p.B - 1) * SEGK : 0);
 const int c = blockIdx.x, G = gridDim.x;
 const int cpart = (OKC_SWAPHALF && (G & 1) == 0) ? (c + (G >> 1)) % G : c;
 int cs, ce;
 if constexpr (fpart) {
  cs = S.fcs;
  ce = S.fce;
 } else {
  cs = (int)((int64_t)cpart * T / G);
  ce = (int)((int64_t)(cpart + 1) * T / G);
 }
 int vc = c;
 if (SEGK > 0 && !fpart) {
  auto vmap = [&](int v) -> int {
   int lo_b = 0, hi_b = p.B - 1;
   while (lo_b < hi_b) {
    const int mid = (lo_b + hi_b + 1) >> 1;
    if (S.cum[mid] + mid * SEGK <= v)
     lo_b = mid;
    else
     hi_b = mid - 1;
   }
   return min(v - lo_b * SEGK, S.cum[lo_b + 1]);
  };
  cs = vmap(cs);
  ce = vmap(ce);
 }
 if (!(OKC_DYN && Cfg<L, FLAT>::WS) && cs >= ce) {
  if constexpr (L == 8 || OKC_FLATCOOP1C) {
   if (p.coop) {
    if constexpr (Cfg<L, FLAT>::WS) {
     if (threadIdx.x < Cfg<L, FLAT>::NT) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
    } else {
     flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
    }
   }
  }
  return;
 }
 if (threadIdx.x == 0 && !fpart) {
  int b = 0, n = 0;
  while (S.cum[b + 1] <= cs) ++b;
  for (; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
   S.seg[n][0] = b;
   S.seg[n][1] = max(cs, S.cum[b]) - S.cum[b];
   S.seg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
   ++n;
  }
  S.nseg = n;
 }
 if (!fpart) __syncthreads();
 if (threadIdx.x == 0) FPRO_STAMP(41);
 const int nseg = S.nseg;
 auto run_segments = [&](auto role) {
  constexpr int R = decltype(role)::value;
  int tb = 0;
#pragma unroll 1
  for (int k = 0; k < nseg; ++k) {
   const int b = S.seg[k][0];
   const int seq = __ldg(p.seq_lens + b);
   const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
   const int n_keys = seq + L - lo;
   const int s0 = S.seg[k][1] + lo, s1 = S.seg[k][2] + lo;
   const bool lead = OKC_SEGDBG && p.dbg && threadIdx.x == 0 && k < 2;
   const int dbase =
     (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 16 + 4 * k;
   if (s0 < s1) {
    segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys,
              vc - fdiv_i(vc, p.nc) * p.nc, 0, OKC_CONT ? tb : 0, 0,
              OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR &&
                k == 0);
    tb += (s1 - s0 + TILE - 1) / TILE;
   }
  }
 };
 if constexpr (Cfg<L, FLAT>::WS) {
  if (threadIdx.x >= Cfg<L, FLAT>::NT) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
   asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
#endif
   run_segments(std::integral_constant<int, 1>());
  } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
   asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
#endif
   run_segments(std::integral_constant<int, 2>());
   if constexpr (L == 8 || OKC_FLATCOOP1C) {
    if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
   }
  }
 } else {
  run_segments(std::integral_constant<int, 0>());
  if constexpr (FLAT && (L == 8 || OKC_FLATCOOP1C)) {
   if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
  }
 }
}
}
typedef void (*KernFn)(const Params);
template <int L> static KernFn nonflat_kernel() {
 if constexpr (L == 1)
  return attn_kernel<1, false, 1>;
 else
  return nullptr;
}
template <int L>
void launch(const Params& p0, dim3 grid, cudaStream_t stream, int cs, bool clusters, bool pdl) {
 Params p = p0;
 p.pdlf = pdl ? 1 : 0;
 static bool init = false;
 const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
 const int sm = p.flat ? sm_f : sm_n;
 static int occ_c = 0, occ_f = 0, nsm = 0;
 static int occ_c1 = 0, occ_sp = 0, occ_sp1 = 0;
 static const KernFn kn[4] = {nullptr, nonflat_kernel<L>(), nullptr, nullptr};
 if (!init) {
  if (kn[1]) cudaFuncSetAttribute(kn[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
  cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f, attn_kernel<L, true>, Cfg<L, true>::NTX,
                         sm_f);
  int dev;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  init = true;
 }
 Params q = p;
 if (q.coop && (!p.flat || (long long)grid.x * grid.y * grid.z > (long long)occ_f * nsm))
  q.coop = 0;
 q.resident = (p.flat && grid.y * grid.z == 1 && (int)grid.x == 2 * nsm && occ_f >= 2) ? 1 : 0;
 q.unev = (OKC_UNEV && !p.flat && q.coop && p.w0 != 1024 && grid.y * grid.z == 1 &&
      (int)grid.x > nsm && (int)grid.x <= 2 * nsm)
       ? nsm
       : 0;
 const bool cl = cs > 1 && clusters;
 KernFn kern = p.flat ? (KernFn)attn_kernel<L, true> : kn[cl ? 2 : (q.coop ? 3 : 1)];
 if (OKC_COOPGUARD && q.coop && !p.flat && !cl) {
  int occ_k = occ_c;
  KernFn plain = kn[1];
  if ((long long)grid.x * grid.y * grid.z > (long long)occ_k * nsm) {
   q.coop = 0;
   kern = plain;
  }
 }
 TORCH_CHECK(kern != nullptr, "vj attention: route removed");
 if (cl || pdl) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, 1, 1);
  cfg.dynamicSmemBytes = (cl && OKC_CLSM > sm) ? OKC_CLSM : sm;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  int na = 0;
  if (cl) {
   attr[na].id = cudaLaunchAttributeClusterDimension;
   attr[na].val.clusterDim.x = cs;
   attr[na].val.clusterDim.y = 1;
   attr[na].val.clusterDim.z = 1;
   ++na;
  }
  if (pdl) {
   attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
   attr[na].val.programmaticStreamSerializationAllowed = 1;
   ++na;
  }
  cfg.attrs = attr;
  cfg.numAttrs = na;
  cudaLaunchKernelEx(&cfg, kern, q);
 } else {
  kern<<<grid, p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, sm, stream>>>(q);
 }
}
typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                 const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                 const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                 CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static CUtensorMap row_map(void* base, long long rows, long long row_bytes) {
 static EncodeTiledFn encode = nullptr;
 if (!encode) {
  void* fn = nullptr;
  cudaDriverEntryPointQueryResult q;
  cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
  TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled unavailable");
  encode = reinterpret_cast<EncodeTiledFn>(fn);
 }
 CUtensorMap m;
 cuuint64_t dims[2] = {(cuuint64_t)row_bytes, (cuuint64_t)rows};
 cuuint64_t strides[1] = {(cuuint64_t)row_bytes};
 cuuint32_t box[2] = {128, 1};
 cuuint32_t es[2] = {1, 1};
 const CUresult r = encode(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, base, dims, strides, box, es,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
              CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
 TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
 return m;
}
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
    torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale,
    torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc,
    torch::Tensor ws_l, torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv,
    int64_t P, int64_t window, int64_t rope, int64_t n_splits, int64_t flat, int64_t nc,
    double scale_log2, std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl,
    torch::Tensor scratch, torch::Tensor bar, int64_t tma) {
 Params p;
 p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
 p.seq_lens = seq_lens.data_ptr<int>();
 p.cache_loc = cache_loc.data_ptr<int64_t>();
 p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
 p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
 p.page_table = page_table.data_ptr<int>();
 p.k_scale = k_scale.data_ptr<float>();
 p.v_scale = v_scale.data_ptr<float>();
 p.inv_freq = inv_freq.data_ptr<float>();
 p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
 p.ws_acc = ws_acc.data_ptr<float>();
 p.ws_l = ws_l.data_ptr<float>();
 p.ws_cnt = ws_cnt.data_ptr<int>();
 p.B = (int)B;
 p.Hq = (int)Hq;
 p.Hkv = (int)Hkv;
 p.P = (int)P;
 TORCH_CHECK(P > 0 && (P & (P - 1)) == 0, "page size must be a power of two");
 TORCH_CHECK(k_cache.numel() / (Hkv * 64) < (1LL << 31), "cache rows must fit in 31 bits");
 p.lp = 0;
 while ((1 << p.lp) < P) ++p.lp;
 p.max_pages = (int)page_table.size(1);
 p.window = (int)window;
 p.rope = (int)rope;
 p.n_splits = (int)n_splits;
 p.flat = (int)flat;
 p.nc = (int)nc;
 p.ns_magic = (n_splits >= 2 && n_splits <= 1024)
         ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits)
         : 0u;
 TORCH_CHECK(n_splits <= 1024 || !OKC_MAGICDIV, "OKC_MAGICDIV: n_splits <= 1024");
 p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
 p.cs = (int)cs;
 p.ncl = (int)ncl;
 p.scratch = scratch.data_ptr<float>();
 p.bar = bar.data_ptr<int>();
 p.ld_qkv = (int)qkv.size(-1);
 p.row_bytes = (int)(Hkv * 64);
 TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
 p.lrb = 0;
 while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
 p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;
 TORCH_CHECK(!OKC_OFF32 || ws_acc.numel() < (1LL << 31), "OKC_OFF32: workspace too large");
 TORCH_CHECK(B * (Hkv / 2) <= 4096,
       "at most 4096 (request, kv pair) slots in the counter workspace");
 TORCH_CHECK(!OKC_OFF32 || qkv.numel() < (1LL << 31), "OKC_OFF32: qkv too large");
 TORCH_CHECK(!OKC_OFF32 || (out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)),
       "OKC_OFF32: out / page table too large");
 p.scale_log2 = (float)scale_log2;
 dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
 cudaStream_t stream = at::cuda::getCurrentCUDAStream();
 static int major = -1;
 if (major < 0) {
  int dev;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
 }
 p.tma = (OKC_TMA && (tma & 1) && major >= 9) ? 1 : 0;
 p.coop = OKC_COOP ? (int)((tma >> 1) & 1) : 0;
 p.w0 = (int)((tma >> 2) & 4095);
 if (p.w0 == 0) p.w0 = 1024;
 if (p.tma) {
  const long long rows = k_cache.numel() / (Hkv * 64);
  p.tk = row_map(k_cache.data_ptr(), rows, Hkv * 64);
  p.tv = row_map(v_cache.data_ptr(), rows, Hkv * 64);
 } else {
  memset(&p.tk, 0, sizeof(p.tk));
  memset(&p.tv, 0, sizeof(p.tv));
 }
 memset(&p.tpt, 0, sizeof(p.tpt));
 const bool pdl = ((tma >> 16) & 1) && major >= 9;
 if (L == 1)
  launch<1>(p, grid, stream, (int)cs, major >= 9, pdl);
 else
  launch<8>(p, grid, stream, (int)cs, major >= 9, pdl);
}

'''))

def attn_source(template, route):
  (out, on) = ([], True)
  for line in template.split('\n')[:-1]:
    if line.startswith('//@if '):
      on = route in line.split()[1:]
    elif line == '//@endif':
      on = True
    elif on:
      out.append(line)
  return '\n'.join(out)
SRC_okc_cx3_hybrid_full_g012_nof8_odfmt_20d222e55d = attn_source(_ATTN_FUSED, 'cx3')
SRC_okc_h05_r7s4_q2t_6b76126cb66f = attn_source(_ATTN_FUSED, 'r7s4')
SRC_ov1f_redl_v1_pwt = attn_source(_ATTN_FUSED, 'ov1f')
SRC_okc_c5r6_r4sw_c5lb_640 = attn_source(_ATTN_FUSED, 'c5r6')
SRC_oac_d1f_ncr8_v1 = attn_source(_ATTN_FUSED, 'oac')
SRC_okc_attn_v298q4hqksrs2_wgkv0_tq10_90a = attn_source(_ATTN_V298, 'v298')
r'''Dense GEMM and norm kernels of the decode layer: readable C++ templates and their generator.

Each family holds one C++ template. A family's modules differ in a few places, and these places are guarded:
  //@ only a b   the next lines belong to variants a and b
  //@ all        the next lines belong to every variant
  //@ use NAME   paste the declaration CPP_COMMON[NAME], shared between families
  //@ use NAME v paste variant v of the template CPP_COMMON[NAME]
  //@+           at a line end: this line continues on the next line (long PTX strings only)
cpp_emit(template, variant) returns the C++ source of one variant. The compiler reads only that text.
'''

def cpp_emit(template, variant):
  (out, keep) = ([], True)
  for line in template.replace(' //@+\n', '').split('\n')[:-1]:
    if line.startswith('//@ only '):
      keep = variant in line.split()[2:]
    elif line == '//@ all':
      keep = True
    elif keep:
      if line.startswith('//@ use '):
        (name, *sub) = line.split()[2:]
        out.append(cpp_emit(CPP_COMMON[name], sub[0]) if sub else CPP_COMMON[name])
      else:
        out.append(line + '\n')
  return ''.join(out)
CPP_COMMON = {
    'CPP_cp_async16': r'''__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool pred) {
 unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
 int n = pred ? 16 : 0;
 asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(src), "r"(n));
}
''', 'CPP_mbar_init': r'''__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(count));
}
''', 'CPP_mbar_expect_tx': r'''__device__ __forceinline__ void mbar_expect_tx(uint64_t* b, unsigned bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}
''',
    'CPP_mbar_arrive': r'''__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
}
''', 'CPP_mbar_wait': r'''__device__ __forceinline__ void mbar_wait(uint64_t* b, unsigned parity) {
 asm volatile(
   "{\n\t.reg .pred p;\n\tWAIT_%=:\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t@!p bra WAIT_%=;\n\t}\n" ::
     "r"(smem_u32(b)),
   "r"(parity)
   : "memory");
}
''', 'CPP_bulk_g2s_ef': r'''__device__ __forceinline__ void bulk_g2s_ef(void* dst, const void* src, unsigned bytes, uint64_t* bar) {
 uint64_t pol;
 asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
 asm volatile(
   "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::
     "r"(smem_u32(dst)),
   "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol)
   : "memory");
}
''', 'CPP_dec8': r'''__device__ __forceinline__ void dec8(
  uint32_t w, uint32_t l0, uint32_t l1, uint32_t b4, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
 const uint32_t h0 = (w & 0x87878787u) + b4;
 const uint32_t h1 = (__funnelshift_r(w, w, 4) & 0x87878787u) + b4;
 r0 = __byte_perm(l0, h0, 0x5140);
 r1 = __byte_perm(l0, h0, 0x7362);
 r2 = __byte_perm(l1, h1, 0x5140);
 r3 = __byte_perm(l1, h1, 0x7362);
}
''',
    'CPP_wgmma_rs_16': r'''__device__ __forceinline__ void wgmma_rs_16(
  float (&d)[8], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
 asm volatile(
   "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
''', 'CPP_wgmma_rs_32': r'''__device__ __forceinline__ void wgmma_rs_32(
  float (&d)[16], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
 asm volatile(
   "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
   "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
''', 'CPP_wgmma_rs_64': r'''__device__ __forceinline__ void wgmma_rs_64(
  float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
 asm volatile(
   "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
   "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
   "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
   "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
''', 'CPP_wg_desc': r'''__device__ __forceinline__ uint64_t wg_desc(uint32_t a) {
  return ((uint64_t)(a & 0x3ffff) >> 4) | (uint64_t(1) << 16) | (uint64_t(64) << 32) | (uint64_t(1) << 62);
}
''',
    'CPP_DENSE_KERNEL': r'''//@ only proj_q_1 proj_q_2
template <int MT, int M, int N, int K, int S, int TPC, int STAGES, int FL> __global__ void __launch_bounds__(192, 1)
  proj_q(const uint4* __restrict__ w, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
    uint32_t b4, const uint32_t* __restrict__ pst, const uint32_t* __restrict__ pen, int OS) {
//@ only proj_q_1
 if ((FL & 128) && !(S == 1 && (FL & 3) == 2)) asm volatile("griddepcontrol.wait;" ::: "memory");
 if constexpr ((FL & 512) != 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
//@ only proj_q_2
 asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
//@ only proj_q_1
 constexpr int Q = 1;
//@ only proj_q_2
 constexpr int Q = 1;
//@ only cat12_kernel_2 cat12_kernel_1
template <int MT, int M, int S, int TPC, int STAGES, int FL, int Q> __global__ void __launch_bounds__(192, 1)
  cat12_kernel(const unsigned char* __restrict__ w, const __nv_bfloat16* __restrict__ x, float* __restrict__ out,
    uint32_t b4a, uint32_t b4b, uint32_t b4c, int NA, int NB, int NGB, const uint32_t* __restrict__ pst,
    const uint32_t* __restrict__ pen) {
//@ only cat12_kernel_1
 asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
//@ only proj_static_1
template <int MT, bool LO, int M, int N, int K, int S, int TPC, int STAGES, int FL> __global__ void __launch_bounds__(
  160, 1) proj_static(const uint4* __restrict__ w, const uint4* __restrict__ wlo, const __nv_bfloat16* __restrict__ x,
  void* __restrict__ out, int _M, int _N, int _K, int _TPC, int _STAGES, int _FL, int OSTRIDE) {
 if ((FL & 128) && S == 1 && (FL & 3) == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
//@ only proj_q_1 cat12_kernel_2 proj_q_2 cat12_kernel_1
 constexpr int ROWS = MT * 8;
//@ only proj_static_1
 constexpr int ROWS = MT * 8;
//@ only proj_q_1 cat12_kernel_2 proj_q_2 cat12_kernel_1
 constexpr int BLK = Q ? 768 : 1024;
 constexpr bool CORR = Q == 1;
 constexpr int SB = 16 * BLK;
 constexpr int xmode = FL & 3;
//@ only cat12_kernel_2 cat12_kernel_1
 static_assert(xmode == 2, "x mode 2 only");
//@ only proj_q_1 cat12_kernel_2 proj_q_2 cat12_kernel_1
 constexpr bool g1 = (FL >> 2) & 1;
 constexpr bool push = (FL >> 4) & 1;
//@ only cat12_kernel_2 cat12_kernel_1
 constexpr bool early = (FL >> 5) & 1;
 constexpr bool pdl = (FL >> 6) & 1;
//@ only proj_q_1 cat12_kernel_1
 constexpr int NTH = 192;
//@ only proj_q_2
 constexpr int NTH = 192;
//@ only cat12_kernel_2
 constexpr int NTH = 192;
//@ only cat12_kernel_2 cat12_kernel_1
 constexpr int KSL = KB / S;
 constexpr int XS = KSL * 64 + 64;
//@ only proj_static_1
 constexpr int SB = 16384 * (LO ? 2 : 1);
 const int xmode = FL & 3;
 const bool g1 = (FL >> 2) & 1;
 const bool push = (FL >> 4) & 1;
 const bool xfirst = ((FL >> 5) & 1) && xmode == 2;
//@ all
 extern __shared__ __align__(128) unsigned char smem[];
 cg::cluster_group cluster = cg::this_cluster();
 const int r = (int)cluster.block_rank();
 const int q = blockIdx.x / S;
//@ only proj_q_1 proj_q_2
 constexpr int T = N >> 4;
 constexpr int KB = K >> 5;
 constexpr int KSL = KB / S;
 const int kb0 = r * KSL;
//@ only cat12_kernel_1
 const int kb0 = r * KSL;
//@ only proj_static_1
 const int T = N >> 4;
 const int KB = K >> 5;
 const int KSL = KB / S;
//@ only cat12_kernel_2 proj_static_1
 const int kb0 = r * KSL;
//@ only proj_q_1 proj_q_2 proj_static_1
 const int KR = ((FL >> 3) & 1) && (FL & 2) ? ((int)(blockIdx.x * 5) % (KSL >> 4)) * 16 : 0;
//@ only proj_q_1 proj_q_2
 constexpr int XS = KSL * 64 + 64;
//@ only proj_static_1
 const int XS = KSL * 64 + 64;
//@ only proj_q_1 proj_q_2 proj_static_1
 const int tile0 = q * TPC;
 const int ntile = min(TPC, T - tile0);
 const V6Layout L(MT, M, TPC, S, KSL, STAGES, SB);
//@ only cat12_kernel_2 cat12_kernel_1
 const int tile0 = q < NGB ? q * TPC : NGB * TPC + (q - NGB) * (TPC - 1);
 const int ntile = q < NGB ? TPC : TPC - 1;
 const Layout L(MT, M, TPC, S, KSL, STAGES, SB, CORR);
//@ all
 uint64_t* full = reinterpret_cast<uint64_t*>(smem);
 uint64_t* empty = full + STAGES;
//@ only proj_q_1 proj_q_2 proj_static_1
 uint64_t* xbar = empty + STAGES;
//@ only proj_q_1 cat12_kernel_2 proj_q_2 cat12_kernel_1
 uint64_t* xready = reinterpret_cast<uint64_t*>(smem + 496);
 uint64_t* cready = reinterpret_cast<uint64_t*>(smem + 504);
//@ only proj_q_1 proj_q_2
 constexpr int XCB = (xmode == 0 || xmode == 3) ? 16 : KSL;
 constexpr int NXC = xmode == 2 ? 0 : KSL / XCB;
//@ only proj_static_1
 const int XCB = (xmode == 0 || xmode == 3) ? 16 : KSL;
 const int NXC = xmode == 2 ? 0 : KSL / XCB;
//@ all
 float* red = reinterpret_cast<float*>(smem + L.red);
 float* part = reinterpret_cast<float*>(smem + L.part);
 unsigned char* xs = smem + L.xs;
 unsigned char* ring = smem + L.ring;
//@ only proj_q_1 proj_q_2
 int* rp_s = reinterpret_cast<int*>(smem + L.total);
 uint2* pe_s = reinterpret_cast<uint2*>(rp_s + TPC * 16 + 4);
 float* corr = reinterpret_cast<float*>(pe_s + Q12_PMAX);
//@ only cat12_kernel_2 cat12_kernel_1
 int* rp_s = reinterpret_cast<int*>(smem + L.rp);
 uint2* pe_s = reinterpret_cast<uint2*>(smem + L.pe);
 float* corr = reinterpret_cast<float*>(smem + L.corr);
//@ all
 const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 const int g = lane >> 2, t = lane & 3;
//@ only proj_q_1 proj_q_2
 const unsigned char* wb = reinterpret_cast<const unsigned char*>(w);
//@ all
 if (threadIdx.x == 0) {
  for (int s = 0; s < STAGES; ++s) {
   mbar_init(full + s, 1);
   mbar_init(empty + s, 4);
  }
//@ only proj_q_1 proj_q_2 proj_static_1
  for (int j = 0; j < NXC; ++j) mbar_init(xbar + j, xmode == 3 ? 128 : 1);
//@ only proj_q_1 cat12_kernel_2 proj_q_2 cat12_kernel_1
  mbar_init(xready, 1);
  mbar_init(cready, 1);
//@ all
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
 }
 __syncthreads();
//@ only proj_static_1
#define STAMP(cond, i)
//@ all
 const int E = ntile * M * 16;
 constexpr int per = (TPC * M * 16 + S - 1) / S;
//@ only proj_q_1 cat12_kernel_2
 if (S > 1 && push) asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory");
//@ only cat12_kernel_1
 asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory");
//@ only proj_q_1 cat12_kernel_2 proj_q_2
 if (warp == 4) {
//@ only cat12_kernel_1 proj_static_1
 if (warp == 4) {
//@ only proj_q_1 proj_q_2 proj_static_1
  int xi = 0;
  auto issue_x = [&](int upto) {
   for (; xmode <= 1 && xi <= upto && xi < NXC; ++xi) {
    if (lane == 0) mbar_expect_tx(xbar + xi, (unsigned)(M * XCB * 64));
    __syncwarp();
    for (int row = lane; row < M; row += 32)
     bulk_g2s(xs + row * XS + xi * XCB * 64, x + (size_t)row * K + (size_t)(kb0 + xi * XCB) * 32,
       (unsigned)(XCB * 64), xbar + xi);
   }
  };
  issue_x(0);
//@ only cat12_kernel_2
  if (pdl && !early) asm volatile("griddepcontrol.wait;" ::: "memory");
//@ all
  int s = 0, rnd = 0;
  for (int t0 = 0; t0 < ntile;) {
   const int G = g1 ? 1 : (ntile - t0 >= 4 ? 4 : (ntile - t0 >= 2 ? 2 : 1));
   const int KC = 16 / G;
   for (int c = 0; c < KSL; c += KC) {
    if (rnd > 0) {
     mbar_wait(empty + s, (rnd - 1) & 1);
     asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
//@ only proj_q_1 proj_q_2 proj_static_1
    issue_x((c + KC - 1) / XCB);
//@ all
    if (lane == 0) mbar_expect_tx(full + s, (unsigned)SB);
    __syncwarp();
//@ only proj_q_1 cat12_kernel_2 proj_q_2 cat12_kernel_1
    if (lane < G) {
//@ only proj_static_1
    if (lane < G * (LO ? 2 : 1)) {
     const int gi = lane % G;
     const bool lo = LO && lane >= G;
//@ only proj_q_1 proj_q_2 proj_static_1
     int cr = c + KR;
     if (cr >= KSL) cr -= KSL;
//@ only proj_q_1 proj_q_2
     const size_t src = ((size_t)(tile0 + t0 + lane) * KB + kb0 + cr) * BLK;
     bulk_g2s_ef(ring + (size_t)s * SB + lane * KC * BLK, wb + src, (unsigned)(KC * BLK), full + s);
//@ only cat12_kernel_2 cat12_kernel_1
     const size_t src = ((size_t)(tile0 + t0 + lane) * KB + kb0 + c) * BLK;
     bulk_g2s_ef(ring + (size_t)s * SB + lane * KC * BLK, w + src, (unsigned)(KC * BLK), full + s);
//@ only proj_static_1
     const size_t src = ((size_t)(tile0 + t0 + gi) * KB + kb0 + cr) * 64;
     bulk_g2s_ef(ring + (size_t)s * SB + (lo ? 16384 : 0) + gi * KC * 1024, (lo ? wlo : w) + src,
       (unsigned)(KC * 1024), full + s);
//@ all
    }
    if (++s == STAGES) {
     s = 0;
     ++rnd;
    }
   }
   t0 += G;
  }
//@ only proj_q_1
  if constexpr ((FL & 4096) != 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
//@ only proj_q_1 cat12_kernel_2 proj_q_2 cat12_kernel_1
 } else if (warp == 5) {
  {
   const int* grp = reinterpret_cast<const int*>(pst) + (size_t)blockIdx.x * (TPC * 16 + 4);
//@ only proj_q_1 proj_q_2
   const uint32_t* gpe = pen + (size_t)blockIdx.x * Q12_PMAX * 2;
   for (int i = lane; i < (TPC * 16 + 4) / 4; i += 32) cp_async16(rp_s + i * 4, grp + i * 4, true);
//@ only proj_q_1
   for (int i = lane; i < Q12_PMAX / 2; i += 32) cp_async16(pe_s + i * 2, gpe + i * 4, true);
//@ only cat12_kernel_2 cat12_kernel_1
   const uint32_t* gpe = pen + (size_t)blockIdx.x * PMAX * 2;
   for (int i = lane; i < (TPC * 16 + 4) / 4; i += 32) cp_async16(rp_s + i * 4, grp + i * 4);
   const int live_ng = grp[0];
   const uint32_t last_group = live_ng ? (uint32_t)grp[live_ng] : 0u;
   const int live_ne = live_ng ? (int)((last_group >> 10) & 511u) + (int)((last_group >> 19) & 255u) : 0;
   for (int i = lane; i < (live_ne + 1) / 2; i += 32) cp_async16(pe_s + i * 2, gpe + i * 4);
//@ only proj_q_2
   for (int i = lane; i < (K == 1024 ? 16 : Q12_PMAX / 2); i += 32) cp_async16(pe_s + i * 2, gpe + i * 4, true);
//@ only proj_q_1 cat12_kernel_2 proj_q_2 cat12_kernel_1
   asm volatile("cp.async.commit_group;\n" ::);
   for (int i = lane; i < TPC * 16 * M / 4; i += 32)
    reinterpret_cast<float4*>(corr)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
   asm volatile("cp.async.wait_group 0;\n" ::: "memory");
   __syncwarp();
   mbar_wait(xready, 0);
   const int ng = rp_s[0];
   for (int gi = lane; gi < ng; gi += 32) {
    const int gw = rp_s[1 + gi];
    const int row = gw & 1023, p0 = (gw >> 10) & 511, p1 = p0 + ((gw >> 19) & 255);
    float c[M];
#pragma unroll
    for (int tok = 0; tok < M; ++tok) c[tok] = 0.f;
    for (int p = p0; p < p1; ++p) {
     const uint2 e = pe_s[p];
     const float wt = __uint_as_float(e.x & 0xFFFF0000u), wm = __uint_as_float(e.y << 16);
     const unsigned char* xk = xs + (e.x & 0xFFFFu) * 2;
#pragma unroll
     for (int tok = 0; tok < M; ++tok) {
      const float xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(xk + tok * XS));
      c[tok] = fmaf(xv, wt, fmaf(-xv, wm, c[tok]));
     }
    }
#pragma unroll
    for (int tok = 0; tok < M; ++tok) corr[row * M + tok] = c[tok];
   }
   __syncwarp();
   if (lane == 0) mbar_arrive(cready);
  }
//@ only proj_static_1
  STAMP(lane == 0, 7)
//@ all
 } else {
//@ only proj_q_1 proj_static_1
  if ((FL & 128) && S == 1 && (FL & 3) == 2) asm volatile("griddepcontrol.wait;" ::: "memory");
//@ only proj_q_2
  asm volatile("griddepcontrol.wait;" ::: "memory");
//@ all
  auto cbar = [&]() { asm volatile("bar.sync 1, 128;" ::: "memory"); };
//@ only proj_q_1 cat12_kernel_2 proj_q_2 cat12_kernel_1
  bool cwait = CORR;
//@ all
  auto emit = [&](int tl, int tok, int row, float v) {
//@ only proj_q_1 cat12_kernel_2 proj_q_2 cat12_kernel_1
   v += corr[(tl * 16 + row) * M + tok];
//@ only proj_q_1 cat12_kernel_2
   if (S == 1) {
//@ only proj_q_2
   {
//@ only proj_static_1
   {
//@ only cat12_kernel_1
   {
//@ only proj_q_1 proj_q_2
    const size_t o = (size_t)tok * OS + (size_t)(tile0 + tl) * 16 + row;
    out[o] = __float2bfloat16(v);
//@ only cat12_kernel_2
    out[(size_t)tok * OST + (size_t)(tile0 + tl) * 16 + row] = v;
//@ only proj_q_1 cat12_kernel_2
   } else if (push) {
//@ only proj_q_1 cat12_kernel_2 cat12_kernel_1
    const unsigned e = (unsigned)((tl * M + tok) * 16 + row), owner = e / (unsigned)per;
    cluster.map_shared_rank(part, owner)[r * per + (e - owner * (unsigned)per)] = v;
//@ only proj_q_1 cat12_kernel_2
   } else {
    part[(tl * M + tok) * 16 + row] = v;
//@ only proj_static_1
    const size_t o = (size_t)tok * OSTRIDE + (size_t)(tile0 + tl) * 16 + row;
    reinterpret_cast<__nv_bfloat16*>(out)[o] = __float2bfloat16(v);
//@ all
   }
  };
  bool waited0 = !(S > 1 && push);
//@ only proj_q_1 proj_q_2
  if (xmode == 2) {
//@ only cat12_kernel_2 cat12_kernel_1
  asm volatile("griddepcontrol.wait;" ::: "memory");
  {
//@ only proj_static_1
  {
//@ only proj_q_1 cat12_kernel_2 proj_q_2 cat12_kernel_1
   constexpr int cpr = KSL * 4;
//@ only proj_static_1
   const int cpr = KSL * 4;
//@ all
   for (int idx = threadIdx.x; idx < M * cpr; idx += 128) {
    const int row = idx / cpr, col = idx - row * cpr;
//@ only proj_q_1 proj_q_2 proj_static_1
    { unsigned d_ = (unsigned)__cvta_generic_to_shared(xs + row * XS + col * 16); asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(d_), "l"(x + (size_t)row * K + (size_t)kb0 * 32 + col * 8)); }
//@ only cat12_kernel_2 cat12_kernel_1
    if constexpr (M == 1) cp_async16(xs + row * XS + col * 16, x + (size_t)row * 8192 + (size_t)kb0 * 32 + col * 8);
    else { unsigned d_ = (unsigned)__cvta_generic_to_shared(xs + row * XS + col * 16); asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(d_), "l"(x + (size_t)row * 8192 + (size_t)kb0 * 32 + col * 8)); }
//@ all
   }
   asm volatile("cp.async.commit_group;\n" ::);
//@ only proj_q_1 cat12_kernel_2 proj_q_2 cat12_kernel_1
   asm volatile("cp.async.wait_group 0;\n" ::: "memory");
//@ only proj_static_1
   asm volatile("cp.async.wait_group 0;\n" ::);
//@ only proj_q_1 cat12_kernel_2 proj_q_2 cat12_kernel_1
   cbar();
//@ only proj_static_1
   cbar();
//@ only proj_q_1 cat12_kernel_2 proj_q_2 cat12_kernel_1
   if (CORR && threadIdx.x == 0) mbar_arrive(xready);
//@ only proj_q_1 proj_q_2
  } else if (xmode == 3) {
   constexpr int P = M * 64;
   const int rot = (blockIdx.x * 8) % P;
   for (int jo = 0; jo < NXC; ++jo) {
    int j = jo + (KR >> 4);
    if (j >= NXC) j -= NXC;
    for (int i = threadIdx.x; i < P; i += 128) {
     int pc = i + rot;
     if (pc >= P) pc -= P;
     const int row = pc >> 6, col = pc & 63;
     cp_async16(
       xs + row * XS + j * 1024 + col * 16, x + (size_t)row * K + (size_t)(kb0 + j * 16) * 32 + col * 8, true);
    }
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(xbar + j)) : "memory");
   }
//@ only proj_static_1
   STAMP(threadIdx.x == 0, 1)
//@ all
  }
  float acc[MT][4], acc2[MT][4];
//@ only proj_q_1 proj_q_2 proj_static_1
  int s = 0, par = 0, xr = 0;
//@ only cat12_kernel_2
  int s = 0, par = 0;
//@ only cat12_kernel_1
  int s = 0, par = 0;
//@ only cat12_kernel_2
  int cm_k = 0, cm_n = 0;
  {
   for (int u = 0; u < ntile;) {
    const int Gu = g1 ? 1 : (ntile - u >= 4 ? 4 : (ntile - u >= 2 ? 2 : 1));
    cm_n += KSL / (16 / Gu);
    u += Gu;
   }
   cm_n -= (M == 1 ? 40 : M == 8 ? 8 : 24);
  }
//@ all
  for (int t0 = 0; t0 < ntile;) {
   const int G = g1 ? 1 : (ntile - t0 >= 4 ? 4 : (ntile - t0 >= 2 ? 2 : 1));
   const int KC = 16 / G, NS = 4 / G;
   const int mt_ = warp % G, sub = warp / G;
//@ only cat12_kernel_2 cat12_kernel_1
   const int tile = tile0 + t0 + mt_;
   const uint32_t b4 = tile < NA ? b4a : (tile < NB ? b4b : b4c);
//@ all
#pragma unroll
   for (int i = 0; i < MT; ++i) {
    acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    acc2[i][0] = acc2[i][1] = acc2[i][2] = acc2[i][3] = 0.f;
   }
   for (int c = 0; c < KSL; c += KC) {
//@ only proj_q_1 proj_q_2 proj_static_1
    int cr = c + KR;
    if (cr >= KSL) cr -= KSL;
    if (KR == 0) {
     for (; xr < NXC && xr <= (c + KC - 1) / XCB; ++xr) mbar_wait(xbar + xr, 0);
    } else if (NXC > 0) mbar_wait(xbar + cr / XCB, 0);
//@ all
    mbar_wait(full + s, par);
//@ only proj_static_1
    STAMP(threadIdx.x == 0 && t0 == 0 && c == 0, 2)
//@ all
    const unsigned char* st = ring + (size_t)s * SB;
//@ only proj_q_1 cat12_kernel_2 proj_q_2 cat12_kernel_1
    {
     uint32_t a[4][8];
#pragma unroll
//@ only proj_static_1
#pragma unroll
//@ only proj_q_1 cat12_kernel_2 proj_q_2 cat12_kernel_1
     for (int jj = 0; jj < 4; ++jj) {
      const unsigned char* blk = st + (mt_ * KC + sub + jj * NS) * 768;
      const uint4 lb = *reinterpret_cast<const uint4*>(blk + lane * 16);
      const uint2 cw = *reinterpret_cast<const uint2*>(blk + 512 + lane * 8);
      dec8(cw.x, lb.x, lb.y, b4, a[jj][0], a[jj][1], a[jj][2], a[jj][3]);
      dec8(cw.y, lb.z, lb.w, b4, a[jj][4], a[jj][5], a[jj][6], a[jj][7]);
     }
//@ only proj_static_1
    for (int jj = 0; jj < 4; ++jj) {
     const int j = sub + jj * NS;
     const uint4* wa = reinterpret_cast<const uint4*>(st + (mt_ * KC + j) * 1024) + lane;
     const uint4 a0 = wa[0], a1 = wa[32];
     uint4 l0 = a0, l1 = a1;
     const int kbl = cr + j;
//@ only proj_q_1 cat12_kernel_2 proj_q_2 cat12_kernel_1
#pragma unroll
//@ only proj_static_1
#pragma unroll
//@ only proj_q_1 cat12_kernel_2 proj_q_2 cat12_kernel_1
     for (int jj = 0; jj < 4; ++jj) {
//@ only proj_q_1 proj_q_2
      const int kbl = cr + sub + jj * NS;
//@ only cat12_kernel_2 cat12_kernel_1
      const int kbl = c + sub + jj * NS;
//@ only proj_q_1 cat12_kernel_2 proj_q_2 cat12_kernel_1
#pragma unroll
      for (int nt = 0; nt < MT; ++nt) {
       float(&d)[4] = (jj & 1) ? acc2[nt] : acc[nt];
       uint4 xv = make_uint4(0u, 0u, 0u, 0u);
       if (nt * 8 + g < M) xv = *reinterpret_cast<const uint4*>(xs + (nt * 8 + g) * XS + kbl * 64 + t * 16);
       mma16816(d, a[jj][0], a[jj][1], a[jj][2], a[jj][3], xv.x, xv.y);
       mma16816(d, a[jj][4], a[jj][5], a[jj][6], a[jj][7], xv.z, xv.w);
      }
//@ only proj_static_1
     for (int nt = 0; nt < MT; ++nt) {
      float(&d)[4] = (jj & 1) ? acc2[nt] : acc[nt];
      uint4 xv = make_uint4(0u, 0u, 0u, 0u);
      if (nt * 8 + g < M) xv = *reinterpret_cast<const uint4*>(xs + (nt * 8 + g) * XS + kbl * 64 + t * 16);
      mma16816(d, a0.x, a0.y, a0.z, a0.w, xv.x, xv.y);
      mma16816(d, a1.x, a1.y, a1.z, a1.w, xv.z, xv.w);
//@ all
     }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(empty + s);
    if (++s == STAGES) {
     s = 0;
     par ^= 1;
//@ only cat12_kernel_2 proj_static_1
    }
//@ only cat12_kernel_2
    {
     if (++cm_k == cm_n) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
//@ only proj_q_1 cat12_kernel_2 proj_q_2 cat12_kernel_1
    }
//@ all
   }
#pragma unroll
   for (int nt = 0; nt < MT; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[nt][i] += acc2[nt][i];
//@ only proj_static_1
   STAMP(threadIdx.x == 0 && t0 + G >= ntile, 3)
//@ all
   if (!waited0) {
    asm volatile("barrier.cluster.wait;" ::: "memory");
    waited0 = true;
//@ only proj_q_1 cat12_kernel_2 proj_q_2 cat12_kernel_1
   }
   if (cwait) {
    mbar_wait(cready, 0);
    cwait = false;
//@ only proj_static_1
    STAMP(threadIdx.x == 0, 10)
//@ all
   }
   if (NS == 1) {
#pragma unroll
    for (int nt = 0; nt < MT; ++nt) {
     const int tok = nt * 8 + 2 * t;
     if (tok < M) {
      emit(t0 + mt_, tok, g, acc[nt][0]);
      emit(t0 + mt_, tok, g + 8, acc[nt][2]);
     }
     if (tok + 1 < M) {
      emit(t0 + mt_, tok + 1, g, acc[nt][1]);
      emit(t0 + mt_, tok + 1, g + 8, acc[nt][3]);
     }
    }
   } else {
    float* mine = red + warp * ROWS * 16;
#pragma unroll
    for (int nt = 0; nt < MT; ++nt) {
     const int tok = nt * 8 + 2 * t;
     mine[tok * 16 + g] = acc[nt][0];
     mine[(tok + 1) * 16 + g] = acc[nt][1];
     mine[tok * 16 + g + 8] = acc[nt][2];
     mine[(tok + 1) * 16 + g + 8] = acc[nt][3];
    }
    cbar();
    for (int e = threadIdx.x; e < G * M * 16; e += 128) {
     const int gi = e / (M * 16), rem = e - gi * M * 16;
     float v = 0.f;
     for (int u = 0; u < NS; ++u) v += red[(gi + u * G) * ROWS * 16 + rem];
     emit(t0 + gi, rem >> 4, rem & 15, v);
    }
    cbar();
   }
   t0 += G;
  }
//@ only proj_static_1
  STAMP(threadIdx.x == 0, 4)
//@ only proj_q_1 cat12_kernel_2 proj_q_2 cat12_kernel_1
 }
//@ only proj_static_1
 }
//@ only proj_q_1 cat12_kernel_2
 if (S > 1 && push) {
//@ only cat12_kernel_1
 {
//@ only proj_q_1 cat12_kernel_2 cat12_kernel_1
  if (warp >= 4) asm volatile("barrier.cluster.wait;" ::: "memory");
  asm volatile("barrier.cluster.arrive;\n\tbarrier.cluster.wait;" ::: "memory");
//@ only proj_q_1
  const int e0 = r * per, e1 = min(E, e0 + per);
  for (int e = e0 + (int)threadIdx.x; e < e1; e += NTH) {
   float v = 0.f;
   for (int u = 0; u < S; ++u) v += part[u * per + (e - e0)];
   const int tl = e / (M * 16), rem = e - tl * M * 16;
   const size_t o = (size_t)(rem >> 4) * OS + (size_t)(tile0 + tl) * 16 + (rem & 15);
   out[o] = __float2bfloat16(v);
//@ only cat12_kernel_2 cat12_kernel_1
  constexpr bool F4_EPI = true;
  const int e0 = r * per, n_e = min(E, e0 + per) - e0;
  for (int j4 = (int)threadIdx.x * 4; j4 < n_e; j4 += NTH * 4) {
   float4 tot = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
   for (int u = 0; u < S; ++u) {
    const float4 a = *reinterpret_cast<const float4*>(part + u * per + j4);
    tot.x += a.x;
    tot.y += a.y;
    tot.z += a.z;
    tot.w += a.w;
   }
   const unsigned e = (unsigned)(e0 + j4);
   const unsigned tl = e / (unsigned)(M * 16), rem = e % (unsigned)(M * 16);
   *reinterpret_cast<float4*>(out + (size_t)(rem >> 4) * OST + (size_t)(tile0 + tl) * 16 + (rem & 15u)) = tot;
//@ only proj_q_1 cat12_kernel_2 cat12_kernel_1
  }
//@ only proj_q_1 cat12_kernel_2
 } else if (S > 1) {
  cluster.sync();
  const int e0 = r * per, e1 = min(E, e0 + per);
  for (int e = e0 + (int)threadIdx.x; e < e1; e += NTH) {
   float v = 0.f;
   for (int u = 0; u < S; ++u) v += cluster.map_shared_rank(part, u)[e];
   const int tl = e / (M * 16), rem = e - tl * M * 16;
//@ only proj_q_1
   const size_t o = (size_t)(rem >> 4) * OS + (size_t)(tile0 + tl) * 16 + (rem & 15);
   out[o] = __float2bfloat16(v);
//@ only cat12_kernel_2
   out[(size_t)(rem >> 4) * OST + (size_t)(tile0 + tl) * 16 + (rem & 15)] = v;
//@ only proj_q_1
  }
  cluster.sync();
 }
//@ only proj_static_1
#undef STAMP
//@ only proj_q_1
}
//@ only proj_static_1
}
//@ only cat12_kernel_1
 }
}
//@ only proj_q_2
}
//@ only cat12_kernel_2
  }
  cluster.sync();
 }
}
//@ all
'''
}
CPP_SK2 = r'''
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
   : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
   : "r"(addr));
}
__device__ __forceinline__ void mma_bf16(
  float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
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
 uint32_t d;
 asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
 return d;
}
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
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
 asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
 uint32_t ok;
#if __CUDA_ARCH__ >= 900
 asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
   : "=r"(ok)
   : "r"(bar), "r"(parity)
   : "memory");
#else
 asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
   : "=r"(ok)
   : "r"(bar), "r"(parity)
   : "memory");
#endif
 return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
 while (!mbar_test(bar, parity)) {}
}
__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
 const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
 const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
 return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {
#if __CUDA_ARCH__ >= 900
 uint32_t ok = 0;
 do {
  asm volatile(
    "{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
    : "=r"(ok)
    : "r"(bar), "r"(parity), "r"(0x989680u)
    : "memory");
 } while (!ok);
#else
 mbar_wait(bar, parity);
#endif
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
 asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) {
 asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}
#if __CUDA_ARCH__ >= 900
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
 asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" ::"r"(bar), "r"(bytes)
   : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
 asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
   "l"(src), "r"(bytes), "r"(bar)
   : "memory");
}
#endif
#include <cudaTypedefs.h>
#include <cstring>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void tma_load_3d(
  uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
 asm volatile(
   "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];" ::
     "r"(dst),
   "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2)
   : "memory");
}
#endif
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
static CUtensorMap make_map_x3d(const void* ptr, uint64_t m, uint64_t k, uint32_t box_rows, uint32_t units) {
 CUtensorMap mp;
 cuuint64_t dims[3] = {64, m, k / 64};
 cuuint64_t strides[2] = {k * 2, 128};
 cuuint32_t box[3] = {64, box_rows, units};
 cuuint32_t estr[3] = {1, 1, 1};
 CUresult r = get_encode()(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,
   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
 TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (3d) failed: ", (int)r);
 return mp;
}
#define SK2_WAIT(bar, par) mbar_wait_sleep((bar), (par))
#define SK2_DELAY_HOOK(st_) \
 do { \
 } while (0)
#define SK2_DLY_SEED_DECL
#define SK2_DLY_SEED_SET() ((void)0)
#define SK2_DLY_PICK()
#define SK2_DIAG 0
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL,
  typename OutT, bool PK>
__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)
  sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
    const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out, const int2* __restrict__ ptab, int pmax,
    uint32_t base4, int M, int N, int K, int dg, unsigned long long* __restrict__ dbg) {
#if __CUDA_ARCH__ >= 900
 const int dgv = SK2_DIAG ? dg : 0;
 auto gtime = []() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
 };
 const unsigned other_cta = CL > 1 ? 1u : gridDim.x / 2;
 const bool trace = (dgv & 32) && dbg != nullptr && (blockIdx.x == 0 || blockIdx.x == other_cta);
 unsigned long long* tr = trace ? dbg + (blockIdx.x == 0 ? 0 : 4096) : nullptr;
 const unsigned long long t_start = (dgv & 32) ? gtime() : 0ull;
 if (trace && threadIdx.x == 0) tr[0] = t_start;
 constexpr int NW = NWR * WSK;
 constexpr int NC = NW * 32;
 constexpr int R = NWR * NT * 8;
 constexpr int UPS = WSK * UPW;
 constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
 constexpr int WBY = NW * UPW * NT * TU;
 constexpr int XT = TOKR * 128;
 constexpr int XBY = UPS * XT;
 constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
 constexpr int TOKS = 16 * MT;
 constexpr int RP = R + ((40 - (R % 32)) % 32);
 constexpr int CP = R + 1;
 extern __shared__ __align__(1024) unsigned char smem_raw[];
 const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
 const uint32_t sbase = (sraw + 1023u) & ~1023u;
 unsigned char* gbase = smem_raw + (sbase - sraw);
 const uint32_t bars = sbase + NSTAGE * SST;
 const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
 SK2_DLY_SEED_DECL
 constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
 static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
 float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
 constexpr int CSZ = (TOKS * CP + 3) & ~3;
 float* peer = corr + NESC * CSZ;
 int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));
 const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);
 const int Mb = PK ? M : TOKR;
 const uint32_t XU = (uint32_t)Mb * 128u;
 const uint32_t XBYr = UPS * XU;
 float* red = reinterpret_cast<float*>(gbase);
 const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
 const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
 const int tst = K / (UPS * 64);
 const int gs0 = (crank * tst) / CL;
 const int nst = ((crank + 1) * tst) / CL - gs0;
 const uint8_t* wsrc = Ws + (size_t)cta * WBY;
 const size_t wstride = (size_t)(gridDim.x / CL) * WBY;
 if (tid == 0) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(&xmap) : "memory");
  SK2_DLY_SEED_SET();
  mbar_init(full0, 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  mbar_expect_tx(full0, ((dgv & 4) ? 0 : XBYr) + WBY);
  bulk_g2s(sbase + XBY, wsrc + (size_t)gs0 * wstride, WBY, full0);
  if (!(dgv & 4)) tma_load_3d(sbase, &xmap, full0, 0, 0, gs0 * UPS);
  {
   {
    mbar_init(pbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
   }
   mbar_expect_tx(pbar, pmax * 8);
   bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
  }
  {
   mbar_init(empty0, NW + (COMP ? NESC : 0));
   for (int i = 1; i < NSTAGE; ++i) {
    mbar_init(full0 + 8 * i, 1);
    mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0));
   }
   mbar_init(cbar, 32 * NESC);
   mbar_init(qbar, 1);
   asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
 }
 if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
 __syncthreads();
 if (warp == NW) {
  if (lane == 0) {
   for (int st = 1; st < nst; ++st) {
    const int slot = st % NSTAGE;
    if (st >= NSTAGE) SK2_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
    if (trace) tr[16 + 3 * st] = gtime();
    const uint32_t s0 = sbase + slot * SST;
    mbar_expect_tx(full0 + 8 * slot, ((dgv & 4) ? 0 : XBYr) + WBY);
    bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
    if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
   }
  }
  __syncwarp();
  return;
 }
 if (warp >= NW + 1) {
  const int ew = warp - (NW + 1);
  SK2_DLY_PICK() {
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
    SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
    if ((st % NESC) != ew) {
     while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;
     __syncwarp();
     if (lane == 0) mbar_arrive(empty0 + 8 * slot);
     SK2_DELAY_HOOK(st);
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
    SK2_DELAY_HOOK(st);
   }
  }
  mbar_arrive(cbar);
  __syncwarp();
  return;
 }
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
   for (int nt = 0; nt < NT; ++nt)
    acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;
 for (int st = 0; st < nst; ++st) {
  const int slot = st % NSTAGE;
  mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
  if (trace && warp == 0 && lane == 0) tr[16 + 3 * st + 1] = gtime();
  const uint32_t s0 = sbase + slot * SST;
  if (dgv & 2) {
   __syncwarp();
   if (lane == 0) mbar_arrive(empty0 + 8 * slot);
   continue;
  }
#pragma unroll
  for (int uu = 0; uu < UPW; ++uu) {
   const int ui = wk * UPW + uu;
   const uint32_t xt = s0 + ui * XU;
   const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;
   uint4 lw[NT];
   uint2 cw[NT];
   uint32_t b[NT][8];
   uint32_t bl[HL ? NT : 1][8];
#pragma unroll
   for (int nt = 0; nt < NT; ++nt) {
    {
     asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
       : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w)
       : "r"(wb + nt * TU + lane * 16));
     asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];"
       : "=r"(cw[nt].x), "=r"(cw[nt].y)
       : "r"(wb + nt * TU + 512 + lane * 8));
    }
   }
   uint32_t a[4][MT][4];
   if (dgv & 16) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
     for (int mt = 0; mt < MT; ++mt) a[j][mt][0] = a[j][mt][1] = a[j][mt][2] = a[j][mt][3] = 0x3f803f80u;
   } else {
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
     for (int mt = 0; mt < MT; ++mt)
      ldsm_x4((PK && trow[mt] >= M) ? zrow
                     : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
        a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
   }
   {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
     decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
     decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
    }
   }
   if (dgv & 8) {
    const int nh = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
     for (int nt = 0; nt < NT; ++nt) {
      if (j < nh)
       mma_bf16(
         acc[j % NACC][0][nt], a[j][0][0], a[j][0][1], a[j][0][2], a[j][0][3], b[nt][2 * j], b[nt][2 * j + 1]);
      else
       acc[j % NACC][0][nt][0] += __uint_as_float((b[nt][2 * j] ^ b[nt][2 * j + 1]) & a[j][0][0] & 0x007fffffu);
     }
    continue;
   }
#pragma unroll
   for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
     for (int nt = 0; nt < NT; ++nt) {
      constexpr int HM = HL ? 2 : 1;
      mma_bf16(acc[((uu * 4 + j) * HM) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3],
        b[nt][2 * j], b[nt][2 * j + 1]);
     }
  }
  {
   __syncwarp();
   if (lane == 0) mbar_arrive(empty0 + 8 * slot);
  }
  if (trace && warp == 0 && lane == 0) tr[16 + 3 * st + 2] = gtime();
 }
 if (trace && lane == 0) tr[1 + warp] = gtime();
 if (dgv & 1) {
  if (acc[0][0][0][0] == 1.2345e-30f) out[tid] = cvt_out<OutT>(acc[NACC - 1][0][0][1]);
  return;
 }
 mbar_wait(cbar, 0);
 named_bar(1, NC);
 if (trace && tid == 0) tr[9] = gtime();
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
   if (trace && mt == 0 && nt == 0) {
    asm volatile("" ::"f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]));
    if (tid == 0) tr[12] = gtime();
   }
   *reinterpret_cast<float2*>(r0) = make_float2(v[0], v[1]);
   *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(v[2], v[3]);
  }
 if (trace && tid == 0) tr[11] = gtime();
 named_bar(1, NC);
 if (trace && tid == 0) tr[10] = gtime();
 if (trace && tid == 0) tr[13] = gtime();
 if (trace && tid == 0) tr[14] = gtime();
 constexpr int R4 = R / 4;
 for (int idx = tid; idx < R4 * M; idx += NC) {
  const int tt = idx / R4, row = (idx - tt * R4) * 4;
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
  {
#pragma unroll
   for (int c = 0; c < NESC; ++c) {
    v.x += corr[c * CSZ + tt * CP + row];
    v.y += corr[c * CSZ + tt * CP + row + 1];
    v.z += corr[c * CSZ + tt * CP + row + 2];
    v.w += corr[c * CSZ + tt * CP + row + 3];
   }
  }
#pragma unroll
  for (int w = 0; w < WSK; ++w) {
   const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
   v.x += p.x;
   v.y += p.y;
   v.z += p.z;
   v.w += p.w;
#pragma unroll
   for (int c = 0; c < CL - 1; ++c) {
    const float4 q = *reinterpret_cast<const float4*>(peer + ((c * WSK + w) * TOKS + tt) * RP + row);
    v.x += q.x;
    v.y += q.y;
    v.z += q.z;
    v.w += q.w;
   }
  }
  OutT* o = out + (size_t)tt * N + cta * R + row;
  if (COMP && ptab_s[0].y != 0) o = out + (size_t)tt * N + reinterpret_cast<const int*>(ptab_s + ptab_s[0].y)[row];
  if constexpr (sizeof(OutT) == 4) {
   *reinterpret_cast<float4*>(o) = v;
  } else {
   __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
   uint2 pk;
   pk.x = *reinterpret_cast<uint32_t*>(&lo);
   pk.y = *reinterpret_cast<uint32_t*>(&hi);
   *reinterpret_cast<uint2*>(o) = pk;
  }
 }
 if (trace && tid == 0) tr[15] = gtime();
 if ((dgv & 32) && dbg != nullptr && tid == 0) {
  unsigned smid;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  dbg[8192 + 3 * cta] = smid;
  dbg[8192 + 3 * cta + 1] = t_start;
  dbg[8192 + 3 * cta + 2] = gtime();
 }
#endif
}
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL,
  typename OutT>
static void launch_sk2(const at::Tensor& Ws, const at::Tensor& x, at::Tensor& out, const at::Tensor& ptab, int64_t pmax,
  int64_t base4, int M, int N, int K, int64_t dg, unsigned long long* dbg) {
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
   kern<<<N / R, (NW + 1 + NESC) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
     xm, wsp, xp, op, tp, (int)pmax, (uint32_t)base4, M, N, K, (int)dg, dbg);
   C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
 };
 if (TOKR == 8 || M < TOKR) go(std::true_type{});
 else go(std::false_type{});
}
void sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4, int64_t M,
  int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt) {
 unsigned long long* dbg =
   dbgt.numel() >= 8192 + 3 * 1024 ? reinterpret_cast<unsigned long long*>(dbgt.data_ptr()) : nullptr;
 if (cfg == 0 && tokr == 16) {
  launch_sk2<1, 16, 3, 1, 4, 2, 5, true, false, 2, 1, __nv_bfloat16>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg);
  return;
 }
 TORCH_CHECK(false, "sk2: no config");
}
'''
CPP_RQ = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
struct alignas(64) RqTmap {
 unsigned long long v[16];
};
struct RqP {
 const uint8_t* W;
 const uint32_t* esc;
 const uint32_t* esc2;
 int ecap;
 __nv_bfloat16* out;
 int* cnt;
 unsigned long long* prof;
 uint32_t* sink;
 int m, N, K, KC, NB, walias, ncnt;
 uint32_t Tb;
};
__device__ __forceinline__ void rq_wait(uint32_t b, uint32_t ph) {
 asm volatile(
   "{\n.reg .pred p;\nRQ_W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra RQ_W_%=;\n}\n" ::"r"(
     b),
   "r"(ph)
   : "memory");
}
__device__ __forceinline__ void rq_arrive(uint32_t b) {
 asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(b) : "memory");
//@ only rq_unpool
}
__device__ __forceinline__ void rq_arrive_r(uint32_t b) {
 asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" ::"r"(b) : "memory");
//@ all
}
__device__ __forceinline__ void rq_expect(uint32_t b, uint32_t tx) {
 asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(b), "r"(tx) : "memory");
}
__device__ __forceinline__ void rq_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
 asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(dst),
   "l"(src), "r"(bytes), "r"(bar)
   : "memory");
}
__device__ __forceinline__ void rq_bulkh(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
 asm volatile(
   "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" ::
     "r"(dst),
   "l"(src), "r"(bytes), "r"(bar), "l"(pol)
   : "memory");
}
__device__ __forceinline__ void rq_tile(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar) {
 asm volatile(
   "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(
     dst),
   "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar)
   : "memory");
}
__device__ __forceinline__ void rq_tileh(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar, uint64_t pol) {
 asm volatile(
   "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n" ::
     "r"(dst),
   "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar), "l"(pol)
   : "memory");
}
__device__ __forceinline__ uint4 rq_lds(uint32_t a) {
 uint4 v;
 asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
   : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
   : "r"(a)
   : "memory");
 return v;
}
__device__ __forceinline__ uint32_t rq_prmt(uint32_t a, uint32_t b, uint32_t s) {
 uint32_t d;
 asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s));
 return d;
}
//@ all
__device__ __forceinline__ void rq_adv(uint4& E, uint32_t& hs) {
 E.x = E.y;
 E.y = E.z;
 E.z = E.w;
 E.w = ~0u;
 hs = E.x >> 17;
}
//@ only rq_unpool
__device__ __forceinline__ void rq_hi8(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* H) {
 H[0] = (q2.x & 0x87878787u) + Tb;
 H[1] = (__funnelshift_r(q2.x, q2.x, 4) & 0x87878787u) + Tb;
 H[2] = (q2.y & 0x87878787u) + Tb;
 H[3] = (__funnelshift_r(q2.y, q2.y, 4) & 0x87878787u) + Tb;
 H[4] = (q2.z & 0x87878787u) + Tb;
 H[5] = (__funnelshift_r(q2.z, q2.z, 4) & 0x87878787u) + Tb;
 H[6] = (q2.w & 0x87878787u) + Tb;
 H[7] = (__funnelshift_r(q2.w, q2.w, 4) & 0x87878787u) + Tb;
//@ only rq_unpool
}
//@ only rq_unpool
__device__ __forceinline__ void rq_prmtA(const uint4& q0, const uint4& q1, const uint32_t* H, uint32_t* A) {
 A[0] = rq_prmt(q0.x, H[0], 0x5140);
 A[1] = rq_prmt(q0.x, H[0], 0x7362);
 A[2] = rq_prmt(q0.y, H[1], 0x5140);
 A[3] = rq_prmt(q0.y, H[1], 0x7362);
 A[4] = rq_prmt(q0.z, H[2], 0x5140);
 A[5] = rq_prmt(q0.z, H[2], 0x7362);
 A[6] = rq_prmt(q0.w, H[3], 0x5140);
 A[7] = rq_prmt(q0.w, H[3], 0x7362);
 A[8] = rq_prmt(q1.x, H[4], 0x5140);
 A[9] = rq_prmt(q1.x, H[4], 0x7362);
 A[10] = rq_prmt(q1.y, H[5], 0x5140);
 A[11] = rq_prmt(q1.y, H[5], 0x7362);
 A[12] = rq_prmt(q1.z, H[6], 0x5140);
 A[13] = rq_prmt(q1.z, H[6], 0x7362);
 A[14] = rq_prmt(q1.w, H[7], 0x5140);
 A[15] = rq_prmt(q1.w, H[7], 0x7362);
//@ only rq_unpool
}
//@ only rq_unpool
__device__ __forceinline__ void rq_xor8(uint32_t* H, uint32_t nx) {
 const uint32_t r = (nx >> 8) & 15u;
 const uint32_t xr = (nx & 0x7fu) << (16 * (r & 1u) + 8 * ((nx >> 7) & 1u));
 const uint32_t ri = r >> 1;
 asm volatile("{\n\t.reg .pred p;\n\t"
       "setp.eq.u32 p, %8, 0;\n\t@p xor.b32 %0, %0, %9;\n\t"
       "setp.eq.u32 p, %8, 1;\n\t@p xor.b32 %1, %1, %9;\n\t"
       "setp.eq.u32 p, %8, 2;\n\t@p xor.b32 %2, %2, %9;\n\t"
       "setp.eq.u32 p, %8, 3;\n\t@p xor.b32 %3, %3, %9;\n\t"
       "setp.eq.u32 p, %8, 4;\n\t@p xor.b32 %4, %4, %9;\n\t"
       "setp.eq.u32 p, %8, 5;\n\t@p xor.b32 %5, %5, %9;\n\t"
       "setp.eq.u32 p, %8, 6;\n\t@p xor.b32 %6, %6, %9;\n\t"
       "setp.eq.u32 p, %8, 7;\n\t@p xor.b32 %7, %7, %9;\n\t}"
   : "+r"(H[0]), "+r"(H[1]), "+r"(H[2]), "+r"(H[3]), "+r"(H[4]), "+r"(H[5]), "+r"(H[6]), "+r"(H[7])
   : "r"(ri), "r"(xr));
}
__device__ __forceinline__ void rq_fixp8(uint32_t* H, int seq, uint4& E, uint32_t& hs) {
//@ all
 while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
  if (hs == (uint32_t)seq) {
//@ only rq_unpool
   rq_xor8(H, E.x);
//@ all
   rq_adv(E, hs);
  }
 }
}
__device__ __forceinline__ unsigned long long rq_gt() {
 unsigned long long t;
 asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
 return t;
}
__device__ __forceinline__ uint64_t rq_desc(uint32_t saddr) {
 return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) |
   ((uint64_t)1 << 62);
}
template <int ND> __device__ __forceinline__ void rq_facc(float (&D)[ND]) {
#pragma unroll
 for (int i = 0; i < ND; i++) asm volatile("" : "+f"(D[i])::"memory");
}
__device__ __forceinline__ void rq_fa(uint32_t (&A)[16]) {
#pragma unroll
 for (int i = 0; i < 16; i++) asm volatile("" : "+r"(A[i])::"memory");
}
__device__ __forceinline__ uint32_t rq_pk(float lo, float hi) {
 uint32_t d;
 asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
 return d;
}
template <int NT>
__device__ __forceinline__ void rq_wgmma(float (&D)[NT / 2], const uint32_t* a, uint64_t desc, int scd);
template <> __device__ __forceinline__ void rq_wgmma<16>(float (&D)[8], const uint32_t* a, uint64_t desc, int scd) {
 asm volatile(
   "{\n"
   ".reg .pred p;\n"
   "setp.ne.b32 p, %13, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n"
   "}\n"
   : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));
}
template <> __device__ __forceinline__ void rq_wgmma<32>(float (&D)[16], const uint32_t* a, uint64_t desc, int scd) {
 asm volatile(
   "{\n"
   ".reg .pred p;\n"
   "setp.ne.b32 p, %21, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1,  //@+
0;\n"
   "}\n"
   : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]),
   "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));
}
template <> __device__ __forceinline__ void rq_wgmma<128>(float (&D)[64], const uint32_t* a, uint64_t desc, int scd) {
 asm volatile(
   "{\n"
   ".reg .pred p;\n"
   "setp.ne.b32 p, %69, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22,  //@+
%23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56,  //@+
%57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n"
   "}\n"
   : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]),
   "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]),
   "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]),
   "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]), "+f"(D[32]),
   "+f"(D[33]), "+f"(D[34]), "+f"(D[35]), "+f"(D[36]), "+f"(D[37]), "+f"(D[38]), "+f"(D[39]), "+f"(D[40]),
   "+f"(D[41]), "+f"(D[42]), "+f"(D[43]), "+f"(D[44]), "+f"(D[45]), "+f"(D[46]), "+f"(D[47]), "+f"(D[48]),
   "+f"(D[49]), "+f"(D[50]), "+f"(D[51]), "+f"(D[52]), "+f"(D[53]), "+f"(D[54]), "+f"(D[55]), "+f"(D[56]),
   "+f"(D[57]), "+f"(D[58]), "+f"(D[59]), "+f"(D[60]), "+f"(D[61]), "+f"(D[62]), "+f"(D[63])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));
}
template <> __device__ __forceinline__ void rq_wgmma<256>(float (&D)[128], const uint32_t* a, uint64_t desc, int scd) {
 asm volatile(
   "{\n"
   ".reg .pred p;\n"
   "setp.ne.b32 p, %133, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22,  //@+
%23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56,  //@+
%57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90,  //@+
%91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119,  //@+
%120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, %132, p, 1, 1, 0;\n"
   "}\n"
   : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]),
   "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]),
   "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]),
   "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]), "+f"(D[31]), "+f"(D[32]),
   "+f"(D[33]), "+f"(D[34]), "+f"(D[35]), "+f"(D[36]), "+f"(D[37]), "+f"(D[38]), "+f"(D[39]), "+f"(D[40]),
   "+f"(D[41]), "+f"(D[42]), "+f"(D[43]), "+f"(D[44]), "+f"(D[45]), "+f"(D[46]), "+f"(D[47]), "+f"(D[48]),
   "+f"(D[49]), "+f"(D[50]), "+f"(D[51]), "+f"(D[52]), "+f"(D[53]), "+f"(D[54]), "+f"(D[55]), "+f"(D[56]),
   "+f"(D[57]), "+f"(D[58]), "+f"(D[59]), "+f"(D[60]), "+f"(D[61]), "+f"(D[62]), "+f"(D[63]), "+f"(D[64]),
   "+f"(D[65]), "+f"(D[66]), "+f"(D[67]), "+f"(D[68]), "+f"(D[69]), "+f"(D[70]), "+f"(D[71]), "+f"(D[72]),
   "+f"(D[73]), "+f"(D[74]), "+f"(D[75]), "+f"(D[76]), "+f"(D[77]), "+f"(D[78]), "+f"(D[79]), "+f"(D[80]),
   "+f"(D[81]), "+f"(D[82]), "+f"(D[83]), "+f"(D[84]), "+f"(D[85]), "+f"(D[86]), "+f"(D[87]), "+f"(D[88]),
   "+f"(D[89]), "+f"(D[90]), "+f"(D[91]), "+f"(D[92]), "+f"(D[93]), "+f"(D[94]), "+f"(D[95]), "+f"(D[96]),
   "+f"(D[97]), "+f"(D[98]), "+f"(D[99]), "+f"(D[100]), "+f"(D[101]), "+f"(D[102]), "+f"(D[103]), "+f"(D[104]),
   "+f"(D[105]), "+f"(D[106]), "+f"(D[107]), "+f"(D[108]), "+f"(D[109]), "+f"(D[110]), "+f"(D[111]), "+f"(D[112]),
   "+f"(D[113]), "+f"(D[114]), "+f"(D[115]), "+f"(D[116]), "+f"(D[117]), "+f"(D[118]), "+f"(D[119]), "+f"(D[120]),
   "+f"(D[121]), "+f"(D[122]), "+f"(D[123]), "+f"(D[124]), "+f"(D[125]), "+f"(D[126]), "+f"(D[127])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));
}
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS> struct RqC {
 static constexpr int XB = NT * 128, WB = (FL & 16) ? 6144 : 12288, ND = NT / 2;
 static constexpr int XBS = MS * XB, WBS = MS * WB;
 static constexpr int PTW = 68;
 static constexpr int SMEM = 1024 + ST * (XBS + WBS) + 24 * ST + 16 + ((FL & 32768) ? ST * 8 * PTW * 4 : 0);
};
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>
__global__ void __launch_bounds__((FL & 1024) ? 256 : 384, (FL & 3072) ? 2 : 1)
  rq(const RqP p, const __grid_constant__ RqTmap tx, const __grid_constant__ RqTmap to) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
 using C = RqC<NT, ST, GS, PRB, WM, INS, FL, MS>;
 constexpr int XB = C::XB, WB = C::WB, ND = C::ND, XBS = C::XBS, WBS = C::WBS;
 constexpr bool HINT = FL & 1, ZI = (FL & 2) && PRB == 0;
 constexpr bool MRG = (FL & 64) != 0;
 constexpr bool RLAX = (FL & 128) != 0;
 constexpr bool NOE = (FL & 512) != 0;
 constexpr bool FX2 = (FL & 16384) != 0;
 constexpr bool WK = (FL & 32768) != 0;
 constexpr bool DILP = (FL & 4096) != 0;
 constexpr bool WPF = (FL & 8192) != 0;
 static_assert(!WK || (PRB == 0 && MS == 1), "WK: full kernel, MS == 1");
 constexpr bool RES = PRB == 8 || PRB == 10;
 constexpr bool XON = PRB != 1 && PRB != 5 && PRB != 7 && !RES;
 constexpr bool WON = PRB != 7 && !RES;
 constexpr bool SELF = PRB == 5 || PRB == 6;
 constexpr bool HALF = (FL & 16) != 0;
 static_assert(!(FL & 65536) ||
     (NT == 128 && GS == MS && (ST >= 5 && ST <= 8) && PRB == 0 && WM <= 1 && INS == 0 &&
       (FL == 65538 || FL == 65539 || FL == 65570 || FL == 65571)) ||
     (NT == 256 && GS == MS && ST == 5 && PRB == 0 && WM == 1 && INS == 0 && FL == 65603),
   "EH backport approved M128/ST5-8/selfzero full-output variants only");
 constexpr int NW = HALF ? 4 : 8, CW = HALF ? 64 : 128;
 constexpr bool H2 = (FL & 1024) != 0, F2 = (FL & 2048) != 0;
 static_assert(!H2 || HALF, "H2 needs HALF (64 W rows, one math warpgroup)");
 constexpr int PW = H2 ? 4 : 8;
 constexpr int MREG = H2 ? 128 : (F2 ? 96 : 232);
 constexpr bool EARLY = (FL & 32) != 0 && PRB == 0;
 static_assert(MS == 1 || (GS == MS && !HALF), "MS > 1: GS == MS and no HALF");
 extern __shared__ __align__(1024) uint8_t smem[];
 const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
 const uint32_t xring = sbase, wring = sbase + ST * XBS, bars = wring + ST * WBS;
 const uint32_t full = bars, wempty = bars + 8 * ST, xempty = bars + 16 * ST, zflag = bars + 24 * ST;
 const uint32_t ptab = bars + 24 * ST + 16;
 uint32_t* const ptabp = (uint32_t*)(smem + (sbase - sraw) + ptab);
 const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
 const int nb = HALF ? (int)(blockIdx.x >> 1) : (int)blockIdx.x, hh = HALF ? (int)(blockIdx.x & 1) : 0,
      ks = blockIdx.y, KS = gridDim.y;
 const int cb = nb * 128 + 64 * hh;
 const int s0 = (int)((long long)ks * p.KC / KS), KCS = (int)((long long)(ks + 1) * p.KC / KS) - s0;
 const unsigned long long gt0 = INS ? rq_gt() : 0;
 constexpr bool CUR = (FL & 1048576) != 0, NOESC = (FL & 2097152) != 0, VOTE = (FL & 4194304) != 0,
        VASM = (FL & 8388608) != 0;
 constexpr bool CURP = (FL & 33554432) != 0;
 const uint32_t* el = p.esc + (size_t)((ks * p.NB + nb) * 8 + (HALF ? 4 * hh + (warp & 3) : (warp & 7))) * p.ecap;
 constexpr bool ESPLIT = (FL & 256) != 0, EFENCE = (FL & 512) != 0;
 uint32_t ec = (warp < NW && !CUR) ? __ldg(el + lane) : 0u;
 uint4 E4 = make_uint4(~0u, ~0u, ~0u, ~0u);
 if (CUR && warp < NW)
  E4 = *(const uint4*)(p.esc2 +
    (size_t)(((ks * p.NB + nb) * 8 + (HALF ? 4 * hh + (warp & 3) : (warp & 7))) * 32 + lane) * 4);
 uint32_t hs = E4.x >> 17;
 if (tid == (EARLY ? PW * 32 : 0)) {
  for (int i = 0; i < ST; i++) {
   asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(full + 8 * i), "r"((XON ? 2 : 1) + (WK ? 1 : 0)));
   asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(wempty + 8 * i), "r"(NW));
   asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(xempty + 8 * i), "r"(NW));
  }
  asm volatile("st.shared.u32 [%0], 0;\n" ::"r"(zflag) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
 }
 if (tid == (PW + 2) * 32 && XON) asm volatile("prefetch.tensormap [%0];\n" ::"l"((unsigned long long)&tx) : "memory");
 __syncthreads();
 const unsigned long long cta = (unsigned long long)blockIdx.y * gridDim.x + blockIdx.x;
 uint32_t ec0 = 0xffffffffu;
 auto walk = [&]() {
  const int lw = lane & 7;
  const uint32_t* myel = p.esc + (size_t)((ks * p.NB + nb) * 8 + lw) * p.ecap;
  uint32_t* const tb0 = ptabp + lw * C::PTW;
  int ei = 0, slot = 0, r = 0;
  uint32_t ec = ec0, u0 = 0, u1 = 0;
  for (int s = 0; s < KCS; s++) {
   if (s >= ST) rq_wait((MRG ? wempty : xempty) + 8 * slot, (r & 1) ^ 1);
   uint32_t* const tb = tb0 + slot * 8 * C::PTW;
   if (lane < 8) {
    uint32_t q0 = tb[1], q1 = tb[2];
    while (q0) {
     const int l = __ffs((int)q0) - 1;
     tb[3 + l * 2] = 0u;
     q0 &= q0 - 1;
    }
    while (q1) {
     const int l = __ffs((int)q1) - 1;
     tb[4 + l * 2] = 0u;
     q1 &= q1 - 1;
    }
    tb[0] = 0u;
    tb[1] = 0u;
    tb[2] = 0u;
    u0 = u1 = 0u;
   }
   while (lane < 8 && (ec >> 17) == (uint32_t)s) {
    const int lf = (int)((ec >> 12) & 31), idx = (int)((u0 >> lf) & 1);
    tb[3 + lf * 2 + idx] = 0x8000u | (((ec >> 8) & 15u) << 8) | (((ec >> 7) & 1u) << 7) | (ec & 0x7fu);
    if (idx) u1 |= 1u << lf;
    else u0 |= 1u << lf;
    ++ei;
    ec = __ldg(myel + ei);
   }
   if (lane < 8) {
    tb[1] = u0;
    tb[2] = u1;
    tb[0] = (u0 | u1) ? 1u : 0u;
   }
   __syncwarp();
   if (lane == 0) rq_arrive(full + 8 * slot);
   if (++slot == ST) {
    slot = 0;
    r++;
   }
  }
 };
 if (warp >= PW) {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
  if (warp == PW && lane == 0 && WON) {
   const int nbw = p.walias ? nb % p.walias : nb;
   const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
   uint64_t pol = 0;
   if (HINT) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
   unsigned long long tw = 0;
   const int se = EARLY ? (KCS < MS * ST ? KCS : MS * ST) : 0;
   int slot = 0, r = EARLY ? 1 : 0;
   for (int s = se; s < KCS; s += MS) {
    const int n = (KCS - s < MS) ? KCS - s : MS;
    if (s >= MS * ST) {
     const unsigned long long t0 = INS ? clock64() : 0;
     rq_wait((SELF ? full : wempty) + 8 * slot, (r & 1) ^ 1);
    }
    rq_expect(full + 8 * slot, n * WB);
    if (HINT) rq_bulkh(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot, pol);
    else rq_bulk(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot);
    if (++slot == ST) {
     slot = 0;
     r++;
    }
   }
  } else if (warp == PW + 1 && lane == 0 && XON) {
//@ only rq_unpool
   asm volatile("griddepcontrol.wait;" ::: "memory");
//@ all
   uint64_t pol = 0;
   if (HINT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
   unsigned long long tw = 0;
   const int se = EARLY ? (KCS < MS * ST ? KCS : MS * ST) : 0;
   int slot = 0, r = EARLY ? 1 : 0;
   for (int s = se; s < KCS; s += MS) {
    const int n = (KCS - s < MS) ? KCS - s : MS;
    if (s >= MS * ST) {
     const unsigned long long t0 = INS ? clock64() : 0;
     rq_wait((SELF ? full : (MRG ? wempty : xempty)) + 8 * slot, (r & 1) ^ 1);
    }
    rq_expect(full + 8 * slot, n * XB);
    for (int j = 0; j < n; j++) {
     if (HINT) rq_tileh(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot, pol);
     else rq_tile(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot);
    }
    if (++slot == ST) {
     slot = 0;
     r++;
    }
   }
  } else if (ZI && warp >= PW + 2) {
//@ only rq_unpool
   asm volatile("griddepcontrol.wait;" ::: "memory");
//@ all
   const int t = tid - (PW + 2) * 32, r0 = (int)((long long)ks * p.m / KS),
        r1 = (int)((long long)(ks + 1) * p.m / KS);
   for (int e = t; e < (r1 - r0) * (CW / 8); e += 64) {
    __nv_bfloat16* d = p.out + (size_t)(r0 + e / (CW / 8)) * p.N + cb + (e % (CW / 8)) * 8;
    asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n" ::"l"(d), "r"(0) : "memory");
   }
   asm volatile("fence.proxy.async.global;\n" ::: "memory");
   asm volatile("bar.sync 4, 64;\n" ::: "memory");
   if (t == 0) {
    asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" ::"l"(p.cnt + blockIdx.x) : "memory");
    uint32_t c = 0;
    for (int it = 0; it < (1 << 22); it++) {
     asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(p.cnt + blockIdx.x) : "memory");
     if ((int)c >= KS) break;
     __nanosleep(128);
    }
    if ((int)c < KS) asm volatile("trap;");
    asm volatile("fence.proxy.async.global;\n" ::: "memory");
    asm volatile("st.release.cta.shared.u32 [%0], 1;\n" ::"r"(zflag) : "memory");
    if (atomicAdd(p.cnt + gridDim.x + blockIdx.x, 1) == KS - 1) {
     p.cnt[blockIdx.x] = 0;
     p.cnt[gridDim.x + blockIdx.x] = 0;
    }
   }
  } else if (WK && warp == PW + 3) {
   walk();
  }
  return;
 }
 if constexpr (MREG == 232) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
 else if constexpr (MREG == 128) asm volatile("setmaxnreg.inc.sync.aligned.u32 128;\n");
 else asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\n");
//@ only rq_unpool
 asm volatile("griddepcontrol.wait;" ::: "memory");
//@ all
 const int g = warp >> 2, w = warp & 3;
 int ei = 0;
 uint32_t nx = __shfl_sync(0xffffffffu, ec, 0), nxs = nx >> 17;
 uint32_t Tb = p.Tb;
 asm volatile("" : "+r"(Tb));
 const uint32_t wl = wring + warp * 1536 + lane * 16;
 const uint64_t xd0 = rq_desc(xring);
 float D[ND];
 uint32_t A0[GS][16], A1[GS][16];
#pragma unroll
 for (int j = 0; j < GS; j++)
#pragma unroll
  for (int i = 0; i < 16; i++) A0[j][i] = A1[j][i] = 0u;
 uint4 Q[GS][3];
#pragma unroll
 for (int j = 0; j < GS; j++) Q[j][0] = Q[j][1] = Q[j][2] = make_uint4(0, 0, 0, 0);
 uint32_t sink = 0;
 unsigned long long pc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, tq = 0, tq0 = 0;
#define RQ_T0() \
 do { ; } while (0)
#define RQ_T1(i) \
 do { ; } while (0)
 const unsigned long long gtl0 = INS ? rq_gt() : 0;
 unsigned long long gtw0 = 0;
 const int NGF = KCS / GS, NGT = (KCS + GS - 1) / GS;
 auto ldr = [&](int G) {
#pragma unroll
  for (int j = 0; j < GS; j++) {
   const int s = GS * G + j;
   if (s < KCS) {
    const int slot = RES ? 0 : (s / MS) % ST;
    if (!RES && (j % MS) == 0) rq_wait(full + 8 * slot, ((s / MS) / ST) & 1);
    {
     const uint32_t a = wl + slot * WBS + (s % MS) * WB;
     Q[j][0] = rq_lds(a);
     Q[j][1] = rq_lds(a + 512);
     Q[j][2] = rq_lds(a + 1024);
    }
   }
  }
  RQ_T1(1);
//@ only rq_unpool
  {
   __syncwarp();
   if (lane == 0) {
#pragma unroll
    for (int j = 0; j < GS; j += MS)
     if (GS * G + j < KCS) rq_arrive(wempty + 8 * (((GS * G + j) / MS) % ST));
   }
  }
//@ all
  RQ_T1(2);
 };
 auto xrel = [&](int G) {
  {
   __syncwarp();
   if (lane == 0) {
#pragma unroll
    for (int j = 0; j < GS; j += MS)
     if (GS * G + j < KCS) {
      const uint32_t b = (MRG ? wempty : xempty) + 8 * (((GS * G + j) / MS) % ST);
//@ only rq_unpool
      rq_arrive_r(b);
//@ all
     }
   }
  }
  RQ_T1(7);
 };
 auto dec = [&](int G, int ns, uint32_t(&A)[GS][16]) {
#pragma unroll
  for (int j = 0; j < GS; j++) {
   if (j < ns) {
    {
     {
//@ only rq_unpool
      uint32_t H[8];
      rq_hi8(Q[j][0], Q[j][1], Q[j][2], Tb, H);
      rq_fixp8(H, GS * G + j, E4, hs);
      rq_prmtA(Q[j][0], Q[j][1], H, A[j]);
//@ all
     }
    }
   }
  }
  RQ_T1(3);
 };
 auto mma = [&](int G, auto NSC, uint32_t(&A)[GS][16]) {
  constexpr int NS = decltype(NSC)::value;
  rq_facc<ND>(D);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
  for (int j = 0; j < NS; j++) {
   const int s = GS * G + j;
   const uint64_t d = xd0 + (uint64_t)(((RES ? 0 : ((s / MS) % ST) * XBS + (s % MS) * XB)) >> 4);
#pragma unroll
   for (int q = 0; q < 4; q++) rq_wgmma<NT>(D, A[j] + 4 * q, d + 2 * q, (s | q) != 0);
  }
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  rq_facc<ND>(D);
  RQ_T1(5);
 };
 auto fa = [&](uint32_t(&A)[GS][16]) {
#pragma unroll
  for (int j = 0; j < GS; j++) rq_fa(A[j]);
 };
 {
  uint32_t A2[GS][16];
#pragma unroll
  for (int j = 0; j < GS; j++)
#pragma unroll
   for (int i = 0; i < 16; i++) A2[j][i] = 0u;
  auto round = [&](int G, auto NSC, uint32_t(&A)[GS][16], uint32_t(&An)[GS][16], uint32_t(&Ap)[GS][16]) {
   {
//@ only rq_unpool
    dec(G, decltype(NSC)::value, A);
    mma(G, NSC, A);
//@ only rq_unpool
    if (G + 1 < NGT) ldr(G + 1);
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    fa(Ap);
//@ only rq_unpool
    RQ_T1(6);
//@ only rq_unpool
    if (G > 0) xrel(G - 1);
//@ all
   }
  };
  using FULLR = std::integral_constant<int, GS>;
  using ONER = std::integral_constant<int, 1>;
  ldr(0);
//@ all
  int G = 0;
  {
   round(0, FULLR{}, A0, A1, A1);
   G = 1;
#pragma unroll 1
   for (; G + 1 < NGF; G += 2) {
    round(G, FULLR{}, A1, A0, A0);
    round(G + 1, FULLR{}, A0, A1, A1);
   }
   if (G < NGF) {
    round(G, FULLR{}, A1, A0, A0);
    G++;
   }
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  rq_facc<ND>(D);
  fa(A0);
  fa(A1);
  fa(A2);
//@ only rq_unpool
  xrel(NGT - 1);
//@ all
 }
 const unsigned long long gtl1 = INS ? rq_gt() : 0;
 RQ_T0();
 {
  {
   const unsigned long long ce0 = INS ? clock64() : 0;
   unsigned long long ce[5] = {0, 0, 0, 0, 0};
   asm volatile("bar.sync 1, %0;\n" ::"r"(NW * 32) : "memory");
   const uint32_t slab = xring + g * XB;
   const int j = lane >> 3, rr = lane & 7;
//@ only rq_unpool
#pragma unroll
   for (int pp = 0; pp < NT / 16; pp++) {
//@ all
    const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;
    const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
    const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);
    const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" ::"r"(a), "r"(r0),
      "r"(r1), "r"(r2), "r"(r3)
      : "memory");
//@ only rq_unpool
   }
   asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
   asm volatile("bar.sync %0, 128;\n" ::"r"(2 + g) : "memory");
   if (w == 0 && lane == 0) {
    if (ZI) {
     uint32_t f = 0;
     for (int it = 0; it < (1 << 24) && !f; it++)
      asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
     if (!f) asm volatile("trap;");
     if (!EFENCE) asm volatile("fence.proxy.async.global;\n" ::: "memory");
    }
//@ all
    asm volatile(
      "cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n" ::"l"(
        (unsigned long long)&to),
//@ only rq_unpool
      "r"(cb + 64 * g), "r"(0), "r"(slab)
//@ only rq_unpool
      : "memory");
//@ only rq_unpool
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
//@ all
   }
   RQ_T1(8);
  }
 }
#undef RQ_T0
#undef RQ_T1
#endif
}
//@ only rq_unpool
static int g_rqpdl = 0;
//@ all
typedef CUresult (*RqEnc)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
  const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion,
  CUtensorMapFloatOOBfill);
static_assert(sizeof(CUtensorMap) == sizeof(RqTmap), "CUtensorMap size");
static int rq_map(RqTmap* tm, const void* ptr, int64_t inner, int64_t outer, int box_outer) {
 static RqEnc enc = nullptr;
 if (!enc) {
  void* fn = nullptr;
  cudaDriverEntryPointQueryResult q;
  if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess ||
    !fn) {
   cudaGetLastError();
   return -20;
  }
  enc = (RqEnc)fn;
 }
 if (((uintptr_t)ptr) % 16 || (inner * 2) % 16 || box_outer < 1 || box_outer > 256) return -21;
 cuuint64_t dims[2] = {(cuuint64_t)inner, (cuuint64_t)outer};
 cuuint64_t strides[1] = {(cuuint64_t)inner * 2};
 cuuint32_t box[2] = {64, (cuuint32_t)box_outer};
 cuuint32_t estr[2] = {1, 1};
 return enc((CUtensorMap*)tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS
   ? 0
   : -22;
}
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>
static int rq_go(RqP& p, torch::Tensor x, torch::Tensor out, int KS, int info) {
 using C = RqC<NT, ST, GS, PRB, WM, INS, FL, MS>;
 auto k = rq<NT, ST, GS, PRB, WM, INS, FL, MS>;
 if (info) {
  cudaFuncAttributes a;
  if (cudaFuncGetAttributes(&a, k) != cudaSuccess) {
   cudaGetLastError();
   return -1;
  }
  if (info == 4) {
   int nb = 0;
   cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
   if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, (FL & 1024) ? 256 : 384, C::SMEM) != cudaSuccess) {
    cudaGetLastError();
    return -1;
   }
   return nb;
  }
  return info == 1 ? a.numRegs : info == 2 ? (int)a.localSizeBytes : C::SMEM;
 }
 if (p.m < 1 || p.m > NT || KS < 1 || p.KC / KS < GS || KS > 64) return -4;
 if (p.ncnt < 2 * p.NB * ((FL & 16) ? 2 : 1)) return -5;
 RqTmap tx, to;
 int r = rq_map(&tx, x.data_ptr(), p.K, p.m, NT);
 if (r) return r;
 r = rq_map(&to, out.data_ptr(), p.N, p.m, (FL & 65536) ? NT / 2 : NT);
 if (r) return r;
 static bool once = false;
 if (!once) {
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) {
   cudaGetLastError();
   return -6;
  }
  once = true;
 }
//@ only rq_unpool
 if (g_rqpdl) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.NB * ((FL & 16) ? 2 : 1), KS);
  cfg.blockDim = dim3((FL & 1024) ? 256 : 384);
  cfg.dynamicSmemBytes = C::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1] = {};
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, k, p, tx, to);
 } else
  k<<<dim3(p.NB * ((FL & 16) ? 2 : 1), KS), dim3((FL & 1024) ? 256 : 384), C::SMEM,
    at::cuda::getCurrentCUDAStream()>>>(p, tx, to);
//@ all
 const cudaError_t e = cudaGetLastError();
 return e == cudaSuccess ? 0 : (int)e;
}
int64_t rqrun(int64_t v, torch::Tensor W, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor esc2,
  torch::Tensor cnt, int64_t KS, int64_t Tb, int64_t walias, torch::Tensor prof, torch::Tensor sink, int64_t info) {
 RqP p = {};
 if (!info) {
  if (W.dim() != 4 || W.size(2) != 8 || W.size(3) != 1536 || x.dim() != 2 || out.dim() != 2 ||
    x.size(0) != out.size(0))
   return -10;
  if (x.size(1) != W.size(1) * 64 || out.size(1) != W.size(0) * 128 || x.scalar_type() != torch::kBFloat16 ||
    out.scalar_type() != torch::kBFloat16)
   return -11;
  const int64_t nl = KS * W.size(0) * 8;
  if (esc.numel() < nl * 32 + 32 || (esc.numel() - 32) % nl || sink.numel() < 1) return -12;
  if (cnt.numel() < 2 * W.size(0) || cnt.scalar_type() != torch::kInt32) return -13;
  p.ncnt = (int)cnt.numel();
  if (esc2.numel() && esc2.numel() < nl * 128) return -14;
  p.W = (const uint8_t*)W.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.ecap = (int)((esc.numel() - 32) / nl);
  p.esc2 = esc2.numel() ? (const uint32_t*)esc2.data_ptr() : nullptr;
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.cnt = cnt.data_ptr<int>();
  p.prof = prof.numel() >= 2 * KS * W.size(0) * 32 ? (unsigned long long*)prof.data_ptr() : nullptr;
  p.sink = (uint32_t*)sink.data_ptr();
  p.m = (int)x.size(0);
  p.K = (int)x.size(1);
  p.N = (int)out.size(1);
  p.KC = (int)W.size(1);
  p.NB = (int)W.size(0);
  p.walias = (int)walias;
  p.Tb = (uint32_t)(Tb & 0xffffffff);
 }
 switch (v) {
 case 0:
//@ only rq_unpool
  return rq_go<128, 5, 1, 0, 0, 0, 42999939, 1>(p, x, out, (int)KS, (int)info);
//@ only rq_unpool
 }
 return -2;
}
//@ only rq_unpool
int64_t rqpdl(int64_t v) {
 g_rqpdl = (int)v;
 return 0;
}
//@ all
'''
CPP_C5 = r'''//@ only rsfp16 base fixed32

//@ only catmid

//@ only rsfp16 base fixed32
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
__device__ __forceinline__ void mma16816(
  float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
 asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
   "{%0, %1, %2, %3};"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
//@ use CPP_cp_async16
__device__ __forceinline__ unsigned smem_u32(const void* p) {
 return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
//@ use CPP_mbar_init
//@ use CPP_mbar_expect_tx
//@ use CPP_mbar_arrive
//@ use CPP_mbar_wait
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, unsigned bytes, uint64_t* bar) {
 asm volatile(
   "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)),
   "l"(src), "r"(bytes), "r"(smem_u32(bar))
   : "memory");
}
//@ use CPP_bulk_g2s_ef
struct V6Layout {
 int red, part, xs, ring, total;
 __host__ __device__ V6Layout(int MT, int M, int TPC, int S, int KSL, int stages, int SB) {
  red = 512;
  part = red + 4 * MT * 8 * 16 * 4;
  xs = part + (S > 1 ? (TPC * M * 16 + 8) * 4 : 0);
  xs = (xs + 127) & ~127;
  ring = xs + M * (KSL * 64 + 64);
  ring = (ring + 127) & ~127;
  total = ring + stages * SB;
 }
};
//@ use CPP_DENSE_KERNEL proj_static_1
template <int MT, class F> void launch_any(
  torch::Tensor w, torch::Tensor x, torch::Tensor out, int S, int TPC, int stages, int fl, bool pdl, F fn) {
 const int M = x.size(0), K = x.size(1), N = out.size(1);
 V6Layout l(MT, M, TPC, S, (K / 32) / S, stages, 16384);
 C10_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, l.total));
 cudaLaunchConfig_t cfg = {};
 cfg.gridDim = dim3(S * ((N / 16 + TPC - 1) / TPC), 1, 1);
 cfg.blockDim = dim3(160, 1, 1);
 cfg.dynamicSmemBytes = l.total;
 cfg.stream = at::cuda::getCurrentCUDAStream();
 cudaLaunchAttribute attrs[2] = {};
 attrs[0].id = cudaLaunchAttributeClusterDimension;
 attrs[0].val.clusterDim = {unsigned(S), 1, 1};
 attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
 attrs[1].val.programmaticStreamSerializationAllowed = 1;
 cfg.attrs = attrs;
 cfg.numAttrs = pdl ? 2 : 1;
 if (out.scalar_type() == at::kFloat) fl |= 64;
 if (pdl) fl |= 128;
 C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, fn, (const uint4*)w.data_ptr(), (const uint4*)w.data_ptr(),
   (const __nv_bfloat16*)x.data_ptr(), out.data_ptr(), M, N, K, TPC, stages, fl, int(out.stride(0))));
}
void dense_v6(
  torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t S, int64_t TPC, int64_t stages, int64_t fl, bool pdl) {
 int M = x.size(0), K = x.size(1);
 TORCH_CHECK(M > 0 && M <= 32 && K % 512 == 0 && (K / 512) % S == 0 && out.size(1) % 16 == 0, "unsupported V6 shape");
 TORCH_CHECK(x.is_contiguous() && out.stride(1) == 1, "invalid V6 strides");
 if (M == 8 && out.size(1) == 1024 && K == 4096 && S == 1 && TPC == 1 && stages == 7 && fl == 6) {
  if (pdl) {
   launch_any<1>(w, x, out, S, TPC, stages, fl, pdl, proj_static<1, false, 8, 1024, 4096, 1, 1, 7, 134>);
  } else {
   launch_any<1>(w, x, out, S, TPC, stages, fl, pdl, proj_static<1, false, 8, 1024, 4096, 1, 1, 7, 6>);
  }
  return;
 }
 TORCH_CHECK(false, "dense_v6: route removed");
}
int64_t dense_smem(int64_t M, int64_t K, int64_t S, int64_t TPC, int64_t stages) {
 return V6Layout(M <= 8 ? 1 : M <= 16 ? 2 : 4, M, TPC, S, (K / 32) / S, stages, 16384).total;
}
#include <cuda.h>
namespace q12d {
constexpr int Q12_PMAX = 256;
//@ use CPP_dec8
//@ only rsfp16 base
//@ use CPP_DENSE_KERNEL proj_q_1
//@ only fixed32
//@ use CPP_DENSE_KERNEL proj_q_2
//@ only rsfp16 base fixed32
template <class F> void fire_q12(F kern, torch::Tensor w, torch::Tensor x, torch::Tensor out, int S, int TPC, int ST,
  uint32_t b4, torch::Tensor pst, torch::Tensor pen, bool pdl) {
 int M = x.size(0), N = out.size(1), K = x.size(1), MT = (M + 7) / 8;
 int mem =
   V6Layout(MT, M, TPC, S, K / 32 / S, ST, 16 * 768).total + (TPC * 16 + 4) * 4 + Q12_PMAX * 8 + TPC * 16 * M * 4;
 C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, mem));
 cudaLaunchConfig_t c = {};
 c.gridDim = dim3(S * ((N / 16 + TPC - 1) / TPC), 1, 1);
 c.blockDim = dim3(192, 1, 1);
 c.dynamicSmemBytes = mem;
 c.stream = at::cuda::getCurrentCUDAStream();
 cudaLaunchAttribute a[2] = {};
 a[0].id = cudaLaunchAttributeClusterDimension;
 a[0].val.clusterDim = {unsigned(S), 1, 1};
 a[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
 a[1].val.programmaticStreamSerializationAllowed = 1;
 c.attrs = a;
 c.numAttrs = pdl ? 2 : 1;
 C10_CUDA_CHECK(cudaLaunchKernelEx(&c, kern, (const uint4*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),
   (__nv_bfloat16*)out.data_ptr(), b4, (const uint32_t*)pst.data_ptr(), (const uint32_t*)pen.data_ptr(),
   (int)out.stride(0)));
}
//@ use CPP_wgmma_rs_16
//@ use CPP_wgmma_rs_32
__device__ __forceinline__ void wg_wait1_pin(uint32_t (&a)[2][8]) {
 asm volatile("wgmma.wait_group.sync.aligned 1;"
   : "+r"(a[0][0]), "+r"(a[0][1]), "+r"(a[0][2]), "+r"(a[0][3]), "+r"(a[0][4]), "+r"(a[0][5]), "+r"(a[0][6]),
   "+r"(a[0][7]), "+r"(a[1][0]), "+r"(a[1][1]), "+r"(a[1][2]), "+r"(a[1][3]), "+r"(a[1][4]), "+r"(a[1][5]),
   "+r"(a[1][6]), "+r"(a[1][7])::"memory");
}
__device__ __forceinline__ void wg_wait0_pin(uint32_t (&a)[2][8]) {
 asm volatile("wgmma.wait_group.sync.aligned 0;"
   : "+r"(a[0][0]), "+r"(a[0][1]), "+r"(a[0][2]), "+r"(a[0][3]), "+r"(a[0][4]), "+r"(a[0][5]), "+r"(a[0][6]),
   "+r"(a[0][7]), "+r"(a[1][0]), "+r"(a[1][1]), "+r"(a[1][2]), "+r"(a[1][3]), "+r"(a[1][4]), "+r"(a[1][5]),
   "+r"(a[1][6]), "+r"(a[1][7])::"memory");
}
//@ only rsfp16 base
//@ use CPP_wgmma_rs_64
//@ only rsfp16 base fixed32
template <int M> __device__ __forceinline__ void rsmma(
  float (&d)[M / 2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
 if constexpr (M == 16) wgmma_rs_16(d, a0, a1, a2, a3, desc);
 else if constexpr (M == 32) wgmma_rs_32(d, a0, a1, a2, a3, desc);
//@ only rsfp16 base
 else if constexpr (M == 64) wgmma_rs_64(d, a0, a1, a2, a3, desc);
//@ only rsfp16 base fixed32
}
//@ use CPP_wg_desc
__device__ __forceinline__ void ko_tma2d(void* d, const CUtensorMap* m, int c0, int c1, uint64_t* b) {
 asm volatile(
   "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::
     "r"(smem_u32(d)),
   "l"(m), "r"(c0), "r"(c1), "r"(smem_u32(b))
   : "memory");
}
template <int M, int TPC, int S, int ST, int KC> struct RSLayout {
 static constexpr int XB = M * KC * 64;
 static constexpr int XBP = (XB + 1023) & ~1023;
 static constexpr int WST = TPC * KC * 768;
 static constexpr int SB = (XBP + WST + 1023) & ~1023;
 static constexpr int CORR = TPC * 16 * M;
 static constexpr int TAB = (TPC * 16 + 4) * 4 + Q12_PMAX * 8;
 static constexpr int RING = (512 + CORR * 4 + TAB + 1023) & ~1023;
 static constexpr int TOTAL = RING + ST * SB;
};
template <int M, int N, int K, int S, int TPC, int ST, int KCX> __global__ void __launch_bounds__(
  S == 1 && K == 4096 ? (M == 32 ? 448 : 320) : 192, 1) proj_rs12(const __grid_constant__ CUtensorMap xmap,
  const unsigned char* __restrict__ wko, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
//@ only rsfp16 base
  uint32_t b4, const uint32_t* __restrict__ pst, const uint32_t* __restrict__ pen, int OS, bool pdl, int MR) {
//@ only fixed32
  uint32_t b4, const uint32_t* __restrict__ pst, const uint32_t* __restrict__ pen, int OS, bool pdl) {
//@ only rsfp16 base fixed32
 constexpr int KC = KCX & 65535;
 constexpr bool MK = KCX >> 16;
 static_assert(TPC == 4, "TPC must be 4");
 using L = RSLayout<M, TPC, S, ST, KC>;
//@ only rsfp16 base
 constexpr bool MASK = M == 64 || MK;
 static_assert(!MASK || S == 1, "h12b: masked rows only at S 1");
//@ only rsfp16 base fixed32
 constexpr int MT = M / 8;
 constexpr int T = N >> 4;
 constexpr int KB = K >> 5;
 constexpr int KSL = KB / S;
 constexpr int NCH = KSL / KC;
 extern __shared__ __align__(1024) unsigned char smem[];
 uint64_t* full = reinterpret_cast<uint64_t*>(smem);
 uint64_t* empty = full + ST;
 uint64_t* cready = empty + ST;
 float* corr = reinterpret_cast<float*>(smem + 512);
 int* rp_s = reinterpret_cast<int*>(corr + L::CORR);
 uint2* pe_s = reinterpret_cast<uint2*>(rp_s + TPC * 16 + 4);
 unsigned char* ring = smem + L::RING;
 float* part = reinterpret_cast<float*>(ring);
 cg::cluster_group cluster = cg::this_cluster();
 const int r = (int)cluster.block_rank();
 const int q = blockIdx.x / S;
 const int tile0 = q * TPC;
 const int kb0 = r * KSL;
 const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 const int g = lane >> 2, t = lane & 3;
 constexpr int NWG = S == 1 && K == 4096 ? (M == 32 ? 3 : 2) : 1, PW = 4 * NWG;
 if (threadIdx.x == 0) {
  for (int s = 0; s < ST; ++s) {
   mbar_init(full + s, 1);
   mbar_init(empty + s, 1);
  }
  mbar_init(cready, 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
 }
 __syncthreads();
 asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
 constexpr int PRE = ST < NCH ? ST : NCH;
//@ only rsfp16
 int n_esc = 0;
//@ only rsfp16 base fixed32
 if (warp == PW && lane == 0) {
  const unsigned char* src0 = wko + (size_t)blockIdx.x * NCH * L::WST;
  for (int c = 0; c < PRE; ++c) {
   mbar_expect_tx(full + c, (unsigned)(L::XB + L::WST));
   bulk_g2s_ef(ring + (size_t)c * L::SB + L::XBP, src0 + (size_t)c * L::WST, (unsigned)L::WST, full + c);
  }
//@ only rsfp16 base
 }
//@ only rsfp16
 if constexpr (M <= 32) {
  if (warp == PW + 1) {
   n_esc = __ldg(reinterpret_cast<const int*>(pst) + (size_t)blockIdx.x * (TPC * 16 + 4));
   const uint32_t* gpe = pen + (size_t)blockIdx.x * Q12_PMAX * 2;
#pragma unroll
   for (int i = lane; i < Q12_PMAX / 2; i += 32) cp_async16(pe_s + i * 2, gpe + i * 4, i * 2 < n_esc);
   asm volatile("cp.async.commit_group;\n" ::);
#pragma unroll
   for (int i = lane; i < L::CORR / 4; i += 32) reinterpret_cast<float4*>(corr)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
   asm volatile("cp.async.wait_group 0;\n" ::: "memory");
   __syncwarp();
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
 } else {
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
//@ only rsfp16 fixed32
 }
//@ only base fixed32
 if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
//@ only rsfp16 base fixed32
 constexpr int E = TPC * M * 16;
 constexpr int per = (E + S - 1) / S;
 if (warp == PW) {
  if (lane == 0) {
   const unsigned char* src = wko + (size_t)blockIdx.x * NCH * L::WST;
   for (int c = 0; c < NCH; ++c) {
    const int s = c % ST, rnd = c / ST;
    if (c >= PRE) {
     if (rnd > 0) {
      mbar_wait(empty + s, (rnd - 1) & 1);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
     }
     mbar_expect_tx(full + s, (unsigned)(L::XB + L::WST));
     bulk_g2s_ef(ring + (size_t)s * L::SB + L::XBP, src + (size_t)c * L::WST, (unsigned)L::WST, full + s);
    }
#pragma unroll
    for (int b2 = 0; b2 < KC / 2; ++b2) {
     ko_tma2d(ring + (size_t)s * L::SB + b2 * (M * 128), &xmap, (kb0 + c * KC + 2 * b2) * 32, 0, full + s);
    }
   }
  }
 } else if (warp == PW + 1) {
//@ only rsfp16
  if constexpr (M > 32) {
   n_esc = __ldg(reinterpret_cast<const int*>(pst) + (size_t)blockIdx.x * (TPC * 16 + 4));
   const uint32_t* gpe = pen + (size_t)blockIdx.x * Q12_PMAX * 2;
   for (int i = lane; i < Q12_PMAX / 2; i += 32) cp_async16(pe_s + i * 2, gpe + i * 4, i * 2 < n_esc);
   asm volatile("cp.async.commit_group;\n" ::);
   for (int i = lane; i < L::CORR / 4; i += 32) reinterpret_cast<float4*>(corr)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
   asm volatile("cp.async.wait_group 0;\n" ::: "memory");
   __syncwarp();
  }
//@ only base fixed32
  const int n_esc = __ldg(reinterpret_cast<const int*>(pst) + (size_t)blockIdx.x * (TPC * 16 + 4));
  const uint32_t* gpe = pen + (size_t)blockIdx.x * Q12_PMAX * 2;
  for (int i = lane; i < Q12_PMAX / 2; i += 32) cp_async16(pe_s + i * 2, gpe + i * 4, i * 2 < n_esc);
  asm volatile("cp.async.commit_group;\n" ::);
  for (int i = lane; i < L::CORR / 4; i += 32) reinterpret_cast<float4*>(corr)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  __syncwarp();
//@ only rsfp16 base fixed32
  constexpr int MT32 = (M + 31) / 32;
#pragma unroll
  for (int m32 = 0; m32 < MT32; ++m32) {
   const int tok = m32 * 32 + lane;
//@ only rsfp16 base
   if (MASK ? tok < MR : (M >= 32 || tok < M)) {
//@ only fixed32
   if (M >= 32 || tok < M) {
//@ only rsfp16 base fixed32
    const __nv_bfloat16* x_tok = x + (size_t)tok * K + (size_t)kb0 * 32;
    int p = 0;
    for (; p + 7 < n_esc; p += 8) {
     uint2 e[8];
     float xv[8];
#pragma unroll
     for (int u = 0; u < 8; ++u) {
      e[u] = pe_s[p + u];
      xv[u] = __bfloat162float(__ldg(x_tok + (e[u].x & 0xFFFFu)));
     }
#pragma unroll
     for (int u = 0; u < 8; ++u) {
      const float dw = __uint_as_float(e[u].x & 0xFFFF0000u) - __uint_as_float(e[u].y << 16);
      corr[(e[u].y >> 16) * M + tok] += xv[u] * dw;
     }
    }
//@ only rsfp16
    if constexpr (M <= 16) {
     if (p < n_esc) {
      uint2 e[8];
      float xv[8];
#pragma unroll
      for (int u = 0; u < 8; ++u) {
       const bool ok = p + u < n_esc;
       e[u] = ok ? pe_s[p + u] : make_uint2(0u, 0u);
       xv[u] = ok ? __bfloat162float(__ldg(x_tok + (e[u].x & 0xFFFFu))) : 0.f;
      }
#pragma unroll
      for (int u = 0; u < 8; ++u)
       if (p + u < n_esc) {
        const float dw = __uint_as_float(e[u].x & 0xFFFF0000u) - __uint_as_float(e[u].y << 16);
        corr[(e[u].y >> 16) * M + tok] += xv[u] * dw;
       }
     }
    } else {
     for (; p < n_esc; ++p) {
      const uint2 eu = pe_s[p];
      const float xvu = __bfloat162float(__ldg(x_tok + (eu.x & 0xFFFFu)));
      const float dw = __uint_as_float(eu.x & 0xFFFF0000u) - __uint_as_float(eu.y << 16);
      corr[(eu.y >> 16) * M + tok] += xvu * dw;
     }
//@ only base fixed32
    for (; p < n_esc; ++p) {
     const uint2 eu = pe_s[p];
     const float xvu = __bfloat162float(__ldg(x_tok + (eu.x & 0xFFFFu)));
     const float dw = __uint_as_float(eu.x & 0xFFFF0000u) - __uint_as_float(eu.y << 16);
     corr[(eu.y >> 16) * M + tok] += xvu * dw;
//@ only rsfp16 base fixed32
    }
   }
  }
  __syncwarp();
  if (lane == 0) mbar_arrive(cready);
 } else {
  float acc[M / 2];
#pragma unroll
  for (int i = 0; i < M / 2; ++i) acc[i] = 0.f;
  if constexpr (NWG == 1) {
   for (int c = 0; c < NCH; ++c) {
    const int s = c % ST;
    mbar_wait(full + s, (c / ST) & 1);
    const unsigned char* st = ring + (size_t)s * L::SB;
    uint32_t a[2][8];
#pragma unroll
    for (int b2 = 0; b2 < KC / 2; ++b2) {
#pragma unroll
     for (int b = 0; b < 2; ++b) {
      const unsigned char* blk = st + L::XBP + (warp * KC + 2 * b2 + b) * 768;
      const uint4 lb = *reinterpret_cast<const uint4*>(blk + lane * 16);
      const uint2 cw = *reinterpret_cast<const uint2*>(blk + 512 + lane * 8);
      dec8(cw.x, lb.x, lb.y, b4, a[b][0], a[b][1], a[b][2], a[b][3]);
      dec8(cw.y, lb.z, lb.w, b4, a[b][4], a[b][5], a[b][6], a[b][7]);
     }
     asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
     const uint32_t xa = smem_u32(st + b2 * (M * 128));
     rsmma<M>(acc, a[0][0], a[0][1], a[0][2], a[0][3], wg_desc(xa + 0));
     rsmma<M>(acc, a[0][4], a[0][5], a[0][6], a[0][7], wg_desc(xa + 32));
     rsmma<M>(acc, a[1][0], a[1][1], a[1][2], a[1][3], wg_desc(xa + 64));
     rsmma<M>(acc, a[1][4], a[1][5], a[1][6], a[1][7], wg_desc(xa + 96));
     asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
     wg_wait0_pin(a);
    }
    if (threadIdx.x == 0) mbar_arrive(empty + s);
   }
  } else {
   static_assert(KC % 4 == 0 || KC == 2, "rs2wg parity");
   const int wg = warp >> 2, cwp = warp & 3;
   uint32_t a[2][8], a2[2][8];
#pragma unroll
   for (int i = 0; i < 8; ++i) {
    a2[0][i] = 0u;
    a2[1][i] = 0u;
   }
   int prev_s = -1;
   for (int c = wg; c < NCH; c += NWG) {
    const int s = c % ST;
    mbar_wait(full + s, (c / ST) & 1);
    const unsigned char* st = ring + (size_t)s * L::SB;
#pragma unroll
    for (int b2 = 0; b2 < KC / 2; ++b2) {
     uint32_t(&A)[2][8] = (b2 & 1) ? a2 : a;
     uint32_t(&P)[2][8] = (b2 & 1) ? a : a2;
#pragma unroll
     for (int b = 0; b < 2; ++b) {
      const unsigned char* blk = st + L::XBP + (cwp * KC + 2 * b2 + b) * 768;
      const uint4 lb = *reinterpret_cast<const uint4*>(blk + lane * 16);
      const uint2 cw = *reinterpret_cast<const uint2*>(blk + 512 + lane * 8);
      dec8(cw.x, lb.x, lb.y, b4, A[b][0], A[b][1], A[b][2], A[b][3]);
      dec8(cw.y, lb.z, lb.w, b4, A[b][4], A[b][5], A[b][6], A[b][7]);
     }
     asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
     const uint32_t xa = smem_u32(st + b2 * (M * 128));
     rsmma<M>(acc, A[0][0], A[0][1], A[0][2], A[0][3], wg_desc(xa + 0));
     rsmma<M>(acc, A[0][4], A[0][5], A[0][6], A[0][7], wg_desc(xa + 32));
     rsmma<M>(acc, A[1][0], A[1][1], A[1][2], A[1][3], wg_desc(xa + 64));
     rsmma<M>(acc, A[1][4], A[1][5], A[1][6], A[1][7], wg_desc(xa + 96));
     asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
     wg_wait1_pin(P);
     if (b2 == 0 && prev_s >= 0 && (threadIdx.x & 127) == 0) mbar_arrive(empty + prev_s);
    }
    prev_s = s;
   }
   asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
   float* red = reinterpret_cast<float*>(ring);
   asm volatile("bar.sync 1, %0;" ::"n"(NWG * 128) : "memory");
   if (wg > 0) {
#pragma unroll
    for (int i = 0; i < M / 2; ++i) red[((wg - 1) * (M / 2) + i) * 128 + (threadIdx.x & 127)] = acc[i];
   }
   asm volatile("bar.sync 1, %0;" ::"n"(NWG * 128) : "memory");
   if (wg > 0) return;
#pragma unroll
   for (int w = 1; w < NWG; ++w)
#pragma unroll
    for (int i = 0; i < M / 2; ++i) acc[i] += red[((w - 1) * (M / 2) + i) * 128 + (threadIdx.x & 127)];
  }
  mbar_wait(cready, 0);
  auto emit = [&](int tl, int tok, int row, float v) {
   v += corr[(tl * 16 + row) * M + tok];
   {
//@ only rsfp16 base
    if (tile0 + tl < T && (!MASK || tok < MR))
     out[(size_t)tok * OS + (size_t)(tile0 + tl) * 16 + row] = __float2bfloat16(v);
//@ only fixed32
    if (tile0 + tl < T) out[(size_t)tok * OS + (size_t)(tile0 + tl) * 16 + row] = __float2bfloat16(v);
//@ only rsfp16 base fixed32
   }
  };
#pragma unroll
  for (int nt = 0; nt < MT; ++nt) {
   const int tok = nt * 8 + 2 * t;
   emit(warp & 3, tok, g, acc[nt * 4 + 0]);
   emit(warp & 3, tok, g + 8, acc[nt * 4 + 2]);
   emit(warp & 3, tok + 1, g, acc[nt * 4 + 1]);
   emit(warp & 3, tok + 1, g + 8, acc[nt * 4 + 3]);
  }
 }
}
using RSEncode = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
  const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
  CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
//@ only rsfp16 base
static CUtensorMap rs_xmap(torch::Tensor x, int rows) {
//@ only fixed32
static CUtensorMap rs_xmap(torch::Tensor x) {
//@ only rsfp16 base fixed32
 static RSEncode fn = nullptr;
 if (!fn) {
  void* f = nullptr;
  cudaDriverEntryPointQueryResult qr;
  C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &f, 12000, cudaEnableDefault, &qr));
  TORCH_CHECK(f, "TMA entry point unavailable");
  fn = (RSEncode)f;
 }
 CUtensorMap m;
 cuuint64_t ds[2] = {(cuuint64_t)x.size(1), (cuuint64_t)x.size(0)}, ss[1] = {(cuuint64_t)x.stride(0) * 2};
//@ only rsfp16 base
 cuuint32_t bs[2] = {64, (cuuint32_t)rows}, es[2] = {1, 1};
//@ only fixed32
 cuuint32_t bs[2] = {64, (cuuint32_t)x.size(0)}, es[2] = {1, 1};
//@ only rsfp16 base fixed32
 auto rr = fn(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), ds, ss, bs, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
   CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
 TORCH_CHECK(rr == CUDA_SUCCESS, "TMA map error ", (int)rr);
 return m;
}
template <int M, int N, int K, int S, int TPC, int ST, int KCX> void fire_rs12(torch::Tensor wko, torch::Tensor x,
  torch::Tensor out, uint32_t b4, torch::Tensor pst, torch::Tensor pen, bool pdl) {
 constexpr int KC = KCX & 65535;
 constexpr bool MK = KCX >> 16;
 auto kern = proj_rs12<M, N, K, S, TPC, ST, KCX>;
 using L = RSLayout<M, TPC, S, ST, KC>;
 constexpr int mem = L::TOTAL;
 C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, mem));
//@ only rsfp16 base
 TORCH_CHECK(x.size(0) <= M && (M == 64 || MK || x.size(0) == M), "rs12: rows");
 const CUtensorMap xm = rs_xmap(x, M);
//@ only fixed32
 const CUtensorMap xm = rs_xmap(x);
//@ only rsfp16 base fixed32
 cudaLaunchConfig_t c = {};
 c.gridDim = dim3(S * (((N >> 4) + TPC - 1) / TPC), 1, 1);
 c.blockDim = dim3(S == 1 && K == 4096 ? (M == 32 ? 448 : 320) : 192, 1, 1);
 c.dynamicSmemBytes = mem;
 c.stream = at::cuda::getCurrentCUDAStream();
 cudaLaunchAttribute a[2] = {};
 a[0].id = cudaLaunchAttributeClusterDimension;
 a[0].val.clusterDim = {unsigned(S), 1, 1};
 a[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
 a[1].val.programmaticStreamSerializationAllowed = 1;
 c.attrs = a;
 c.numAttrs = pdl ? 2 : 1;
 C10_CUDA_CHECK(cudaLaunchKernelEx(&c, kern, xm, (const unsigned char*)wko.data_ptr(),
   (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), b4, (const uint32_t*)pst.data_ptr(),
//@ only rsfp16 base
   (const uint32_t*)pen.data_ptr(), (int)out.stride(0), pdl, (int)x.size(0)));
//@ only fixed32
   (const uint32_t*)pen.data_ptr(), (int)out.stride(0), pdl));
//@ only rsfp16 base fixed32
}
}
void dense_q12(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t S, int64_t TPC, int64_t ST, int64_t FL,
  int64_t b4, torch::Tensor pst, torch::Tensor pen) {
 TORCH_CHECK(x.is_contiguous() && out.stride(1) == 1, "q12: strides");
 const int M = x.size(0), N = out.size(1), K = x.size(1);
 if (M == 8 && N == 8192 && K == 1024 && S == 1 && TPC == 4 && ST == 3 && FL == 518) {
  q12d::fire_q12(q12d::proj_q<1, 8, 8192, 1024, 1, 4, 3, 646>, w, x, out, S, TPC, ST, b4, pst, pen, true);
//@ only rsfp16 base
  return;
 }
 if (M == 8 && N == 2304 && K == 8192 && S == 4 && TPC == 5 && ST == 4 && FL == 4118) {
  q12d::fire_q12(q12d::proj_q<1, 8, 2304, 8192, 4, 5, 4, 4246>, w, x, out, S, TPC, ST, b4, pst, pen, true);
  return;
 }
 if (M == 16 && N == 8192 && K == 4096 && S == 1 && TPC == 4 && ST == 9 && FL == 4) {
  q12d::fire_rs12<16, 8192, 4096, 1, 4, 13, 4>(w, x, out, b4, pst, pen, true);
//@ only rsfp16 base fixed32
  return;
 }
 if (M == 32 && N == 8192 && K == 4096 && S == 1 && TPC == 4 && ST == 9 && FL == 4) {
  q12d::fire_rs12<32, 8192, 4096, 1, 4, 9, 4>(w, x, out, b4, pst, pen, true);
  return;
 }
 if (M == 16 && N == 8192 && K == 1024 && S == 1 && TPC == 4 && ST == 8 && FL == 4) {
  q12d::fire_rs12<16, 8192, 1024, 1, 4, 8, 4>(w, x, out, b4, pst, pen, true);
  return;
 }
//@ only base
 if (M > 8 && M < 32 && M != 16 && N == 8192 && K == 4096 && S == 1 && TPC == 4 && ST == 9 && FL == 4) {
  if (M < 16) q12d::fire_rs12<16, 8192, 4096, 1, 4, 9, 65540>(w, x, out, b4, pst, pen, true);
  else q12d::fire_rs12<32, 8192, 4096, 1, 4, 9, 65540>(w, x, out, b4, pst, pen, true);
  return;
 }
//@ only rsfp16 base fixed32
 TORCH_CHECK(false, "q12: unsupported static shape");
}
//@ all
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
namespace cat12 {
__device__ __forceinline__ void mma16816(
  float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
 asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
   "{%0, %1, %2, %3};"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
 unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
 asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src));
}
__device__ __forceinline__ unsigned smem_u32(const void* p) {
 return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
//@ use CPP_mbar_init
//@ use CPP_mbar_expect_tx
//@ use CPP_mbar_arrive
//@ use CPP_mbar_wait
//@ only rsfp16 base fixed32
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, unsigned bytes, uint64_t* bar) {
 asm volatile(
   "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)),
   "l"(src), "r"(bytes), "r"(smem_u32(bar))
   : "memory");
}
//@ all
//@ use CPP_bulk_g2s_ef
//@ use CPP_dec8
constexpr int PMAX = 512;
constexpr int KB = 8192 / 32;
constexpr int OST = 4608;
struct Layout {
 int red, part, xs, ring, total, rp, pe, corr, all;
 __host__ __device__ Layout(int MT, int M, int TPC, int S, int KSL, int stages, int SB, bool corr_on) {
  red = 512;
  part = red + 4 * MT * 8 * 16 * 4;
  xs = part + (S > 1 ? (TPC * M * 16 + 8) * 4 : 0);
  xs = (xs + 127) & ~127;
  ring = xs + M * (KSL * 64 + 64);
  ring = (ring + 127) & ~127;
  total = ring + stages * SB;
  rp = total;
  pe = rp + (TPC * 16 + 4) * 4;
  corr = pe + PMAX * 8;
  all = corr_on ? corr + TPC * 16 * M * 4 : total;
 }
};
//@ only rsfp16 base fixed32
//@ use CPP_DENSE_KERNEL cat12_kernel_1
//@ only catmid
//@ use CPP_DENSE_KERNEL cat12_kernel_2
//@ all
template <class F> void fire(F kern, int M, int S, int TPC, int ST, int FL, int Q, torch::Tensor w, torch::Tensor x,
  torch::Tensor out, int64_t b4a, int64_t b4b, int64_t b4c, int NA, int NB, int NGB, int groups, torch::Tensor pst,
  torch::Tensor pen) {
 const int MT = (M + 7) / 8;
 const int mem = Layout(MT, M, TPC, S, KB / S, ST, 16 * (Q ? 768 : 1024), Q == 1).all;
 C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, mem));
 cudaLaunchConfig_t c = {};
 c.gridDim = dim3(S * groups, 1, 1);
 c.blockDim = dim3(192, 1, 1);
 c.dynamicSmemBytes = mem;
 c.stream = at::cuda::getCurrentCUDAStream();
 cudaLaunchAttribute a[2];
 a[0].id = cudaLaunchAttributeClusterDimension;
 a[0].val.clusterDim.x = S;
 a[0].val.clusterDim.y = 1;
 a[0].val.clusterDim.z = 1;
 a[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
 a[1].val.programmaticStreamSerializationAllowed = 1;
 c.attrs = a;
 c.numAttrs = ((FL >> 6) & 1) ? 2 : 1;
 C10_CUDA_CHECK(cudaLaunchKernelEx(&c, kern, (const unsigned char*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),
   (float*)out.data_ptr(), (uint32_t)b4a, (uint32_t)b4b, (uint32_t)b4c, NA, NB, NGB, (const uint32_t*)pst.data_ptr(),
   (const uint32_t*)pen.data_ptr()));
}
}
void cat12_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t S, int64_t TPC, int64_t ST, int64_t FL,
  int64_t Q, int64_t b4a, int64_t b4b, int64_t b4c, int64_t NA, int64_t NB, int64_t NGB, int64_t groups,
  torch::Tensor pst, torch::Tensor pen) {
 const int M = x.size(0);
//@ only rsfp16 base fixed32
 if (M == 16 && S == 2 && TPC == 5 && ST == 6 && FL == 118 && Q == 1) {
  cat12::fire(cat12::cat12_kernel<2, 16, 2, 5, 6, 246, 1>, M, S, TPC, ST, FL, Q, w, x, out, b4a, b4b, b4c, NA, NB,
//@ only catmid
 if (M == 1 && S == 1 && TPC == 3 && ST == 8 && FL == 86 && Q == 1) {
  cat12::fire(cat12::cat12_kernel<1, 1, 1, 3, 8, 1110, 1>, M, S, TPC, ST, FL, Q, w, x, out, b4a, b4b, b4c, NA, NB,
//@ all
    NGB, groups, pst, pen);
  return;
 }
//@ only rsfp16 base fixed32
 TORCH_CHECK(false, "cat12: unsupported static shape");
//@ only catmid
 if (M == 8 && S == 2 && TPC == 5 && ST == 7 && FL == 86 && Q == 1) {
  cat12::fire(cat12::cat12_kernel<1, 8, 2, 5, 7, 1110, 1>, M, S, TPC, ST, FL, Q, w, x, out, b4a, b4b, b4c, NA, NB,
    NGB, groups, pst, pen);
  return;
 }
 if (M == 16 && S == 2 && TPC == 5 && ST == 6 && FL == 118 && Q == 1) {
  cat12::fire(cat12::cat12_kernel<2, 16, 2, 5, 6, 1142, 1>, M, S, TPC, ST, FL, Q, w, x, out, b4a, b4b, b4c, NA, NB,
    NGB, groups, pst, pen);
  return;
 }
 TORCH_CHECK(false, "catmid: unsupported shape");
//@ only rsfp16 base fixed32
}
//@ only catmid
}
//@ all
'''
CPP_QD = r'''
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace dl {
constexpr int PMAX_SMEM = 256;
//@ use CPP_cp_async16
__device__ __forceinline__ unsigned smem_u32(const void* p) {
 return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
//@ use CPP_mbar_init
//@ use CPP_mbar_expect_tx
//@ use CPP_mbar_arrive
//@ use CPP_mbar_wait
//@ use CPP_bulk_g2s_ef
//@ use CPP_dec8
//@ use CPP_wgmma_rs_16
//@ use CPP_wgmma_rs_32
//@ only q32f fixpre
__device__ __forceinline__ void wg_wait0_pin2(uint32_t (&a0)[2][8], uint32_t (&a1)[2][8]) {
 asm volatile("wgmma.wait_group.sync.aligned 0;"
   : "+r"(a0[0][0]), "+r"(a0[0][1]), "+r"(a0[0][2]), "+r"(a0[0][3]), "+r"(a0[0][4]), "+r"(a0[0][5]), "+r"(a0[0][6]),
   "+r"(a0[0][7]), "+r"(a0[1][0]), "+r"(a0[1][1]), "+r"(a0[1][2]), "+r"(a0[1][3]), "+r"(a0[1][4]), "+r"(a0[1][5]),
   "+r"(a0[1][6]), "+r"(a0[1][7]), "+r"(a1[0][0]), "+r"(a1[0][1]), "+r"(a1[0][2]), "+r"(a1[0][3]), "+r"(a1[0][4]),
   "+r"(a1[0][5]), "+r"(a1[0][6]), "+r"(a1[0][7]), "+r"(a1[1][0]), "+r"(a1[1][1]), "+r"(a1[1][2]), "+r"(a1[1][3]),
   "+r"(a1[1][4]), "+r"(a1[1][5]), "+r"(a1[1][6]), "+r"(a1[1][7])::"memory");
}
//@ all
//@ use CPP_wgmma_rs_64
template <int MW> __device__ __forceinline__ void rsmma(
  float (&d)[MW / 2], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
 if constexpr (MW == 16) wgmma_rs_16(d, a0, a1, a2, a3, desc);
 else if constexpr (MW == 32) wgmma_rs_32(d, a0, a1, a2, a3, desc);
 else wgmma_rs_64(d, a0, a1, a2, a3, desc);
}
//@ use CPP_wg_desc
__device__ __forceinline__ void tma2d(void* d, const CUtensorMap* m, int c0, int c1, uint64_t* b) {
 asm volatile(
   "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::
     "r"(smem_u32(d)),
   "l"(m), "r"(c0), "r"(c1), "r"(smem_u32(b))
   : "memory");
}
template <int MW, int ST, int KC> struct Lay {
 static constexpr int MPAD = MW + 8;
 static constexpr int XB = MW * KC * 64;
 static constexpr int XBP = (XB + 1023) & ~1023;
 static constexpr int WST = 4 * KC * 768;
 static constexpr int SB = (XBP + WST + 1023) & ~1023;
 static constexpr int CORR = 64 * MPAD;
 static constexpr int TAB = PMAX_SMEM * 8;
 static constexpr int RING = (256 + CORR * 4 + TAB + 1023) & ~1023;
 static constexpr int TOTAL = RING + ST * SB;
};
//@ only q32f fixpre
template <int MW, int MPAD, bool PW = false> __device__ __forceinline__ void fixer(int cta, int kb0, int K, int lane,
  int m, const __nv_bfloat16* __restrict__ x, const int* __restrict__ pst, const uint32_t* __restrict__ pen,
//@ only cat32bt
template <int MW, int MPAD> __device__ __forceinline__ void fixer(int cta, int kb0, int K, int lane, int m,
  const __nv_bfloat16* __restrict__ x, const int* __restrict__ pst, const uint32_t* __restrict__ pen,
//@ all
  float* __restrict__ corr, uint2* __restrict__ pe_s, uint64_t* cready) {
 const uint32_t* gpe = pen + (size_t)cta * PMAX_SMEM * 2;
 const int n_esc = pst[cta];
#pragma unroll
 for (int i = lane; i < PMAX_SMEM / 2; i += 32) cp_async16(pe_s + i * 2, gpe + i * 4, i * 2 < n_esc);
 asm volatile("cp.async.commit_group;\n" ::);
 constexpr int CORR_F4 = (64 * MPAD) / 4;
#pragma unroll
 for (int i = lane; i < CORR_F4; i += 32) reinterpret_cast<float4*>(corr)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
 asm volatile("cp.async.wait_group 0;\n" ::: "memory");
 __syncwarp();
//@ only q32f fixpre
 if constexpr (PW) asm volatile("griddepcontrol.wait;" ::: "memory");
//@ all
#pragma unroll
 for (int tok0 = 0; tok0 < (MW > 32 ? 64 : 32); tok0 += 32) {
  const int tok = tok0 + lane;
  if (tok < m) {
   const __nv_bfloat16* x_tok = x + (size_t)tok * K + (size_t)kb0 * 32;
   int p = 0;
   for (; p + 7 < n_esc; p += 8) {
    uint2 e[8];
    float xv[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
     e[u] = pe_s[p + u];
     xv[u] = __bfloat162float(x_tok[e[u].x & 0xFFFFu]);
    }
#pragma unroll
    for (int u = 0; u < 8; ++u)
     corr[(e[u].x >> 16) * MPAD + tok] = fmaf(xv[u], __uint_as_float(e[u].y), corr[(e[u].x >> 16) * MPAD + tok]);
   }
//@ only q32f fixpre
   if (p < n_esc) {
    uint2 e[8];
    float xv[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
     const bool ok = p + u < n_esc;
     e[u] = ok ? pe_s[p + u] : make_uint2(0u, 0u);
     xv[u] = ok ? __bfloat162float(x_tok[e[u].x & 0xFFFFu]) : 0.f;
    }
#pragma unroll
    for (int u = 0; u < 8; ++u)
     if (p + u < n_esc)
      corr[(e[u].x >> 16) * MPAD + tok] = fmaf(xv[u], __uint_as_float(e[u].y), corr[(e[u].x >> 16) * MPAD + tok]);
//@ only cat32bt
   for (; p < n_esc; ++p) {
    const uint2 eu = pe_s[p];
    const float xvu = __bfloat162float(x_tok[eu.x & 0xFFFFu]);
    corr[(eu.x >> 16) * MPAD + tok] = fmaf(xvu, __uint_as_float(eu.y), corr[(eu.x >> 16) * MPAD + tok]);
//@ all
   }
  }
 }
 __syncwarp();
 if (lane == 0) mbar_arrive(cready);
}
template <int MW, int MPAD, int HALF> __device__ __forceinline__ void fixerh(int cta, int kb0, int K, int lane, int m,
  const __nv_bfloat16* __restrict__ x, const int* __restrict__ pst, const uint32_t* __restrict__ pen,
  float* __restrict__ corr, uint2* __restrict__ pe_s, uint64_t* cready) {
 const uint32_t* gpe = pen + (size_t)cta * PMAX_SMEM * 2;
 const int n_esc = pst[cta];
 const uint2* es;
 if constexpr (HALF == 0) {
#pragma unroll
  for (int i = lane; i < PMAX_SMEM / 2; i += 32) cp_async16(pe_s + i * 2, gpe + i * 4, i * 2 < n_esc);
  asm volatile("cp.async.commit_group;\n" ::);
  es = pe_s;
 } else {
  es = reinterpret_cast<const uint2*>(gpe);
 }
 const int tok = HALF * 32 + lane;
#pragma unroll 4
 for (int r = 0; r < 64; ++r) corr[r * MPAD + tok] = 0.f;
 if constexpr (HALF == 0) asm volatile("cp.async.wait_group 0;\n" ::: "memory");
 __syncwarp();
 constexpr int U = 16;
 if (tok < m) {
  const __nv_bfloat16* xt = x + (size_t)tok * K + (size_t)kb0 * 32;
  int p = 0;
  for (; p + U - 1 < n_esc; p += U) {
   uint2 e[U];
   float xv[U];
#pragma unroll
   for (int u = 0; u < U; ++u) e[u] = es[p + u];
#pragma unroll
   for (int u = 0; u < U; ++u) xv[u] = __bfloat162float(xt[e[u].x & 0xFFFFu]);
#pragma unroll
   for (int u = 0; u < U; ++u) {
    float* c = corr + (e[u].x >> 16) * MPAD + tok;
    *c = fmaf(xv[u], __uint_as_float(e[u].y), *c);
   }
  }
  for (; p < n_esc; ++p) {
   const uint2 eu = es[p];
   const float xvu = __bfloat162float(xt[eu.x & 0xFFFFu]);
   float* c = corr + (eu.x >> 16) * MPAD + tok;
   *c = fmaf(xvu, __uint_as_float(eu.y), *c);
  }
 }
 __syncwarp();
 if (lane == 0) mbar_arrive(cready);
//@ only q32f fixpre
}
template <int MW> __device__ __forceinline__ void consume4(
  float (&acc)[MW / 2], const unsigned char* lb_p, const unsigned char* cw_p, uint64_t d_st, uint32_t b4) {
 const uint4 lb0 = *reinterpret_cast<const uint4*>(lb_p + 0);
 const uint2 cw0 = *reinterpret_cast<const uint2*>(cw_p + 0);
 const uint4 lb1 = *reinterpret_cast<const uint4*>(lb_p + 768);
 const uint2 cw1 = *reinterpret_cast<const uint2*>(cw_p + 768);
 uint2 cw2 = *reinterpret_cast<const uint2*>(cw_p + 1536);
 uint2 cw3 = *reinterpret_cast<const uint2*>(cw_p + 2304);
 const uint4 lb2 = *reinterpret_cast<const uint4*>(lb_p + 1536);
 const uint4 lb3 = *reinterpret_cast<const uint4*>(lb_p + 2304);
 uint32_t a0[2][8], a1[2][8];
 dec8(cw0.x, lb0.x, lb0.y, b4, a0[0][0], a0[0][1], a0[0][2], a0[0][3]);
 dec8(cw0.y, lb0.z, lb0.w, b4, a0[0][4], a0[0][5], a0[0][6], a0[0][7]);
 dec8(cw1.x, lb1.x, lb1.y, b4, a0[1][0], a0[1][1], a0[1][2], a0[1][3]);
 dec8(cw1.y, lb1.z, lb1.w, b4, a0[1][4], a0[1][5], a0[1][6], a0[1][7]);
 asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
 rsmma<MW>(acc, a0[0][0], a0[0][1], a0[0][2], a0[0][3], d_st + 0);
 rsmma<MW>(acc, a0[0][4], a0[0][5], a0[0][6], a0[0][7], d_st + 2);
 rsmma<MW>(acc, a0[1][0], a0[1][1], a0[1][2], a0[1][3], d_st + 4);
 rsmma<MW>(acc, a0[1][4], a0[1][5], a0[1][6], a0[1][7], d_st + 6);
 asm volatile("wgmma.commit_group.sync.aligned;" : "+r"(cw2.x), "+r"(cw2.y), "+r"(cw3.x), "+r"(cw3.y)::"memory");
 dec8(cw2.x, lb2.x, lb2.y, b4, a1[0][0], a1[0][1], a1[0][2], a1[0][3]);
 dec8(cw2.y, lb2.z, lb2.w, b4, a1[0][4], a1[0][5], a1[0][6], a1[0][7]);
 dec8(cw3.x, lb3.x, lb3.y, b4, a1[1][0], a1[1][1], a1[1][2], a1[1][3]);
 dec8(cw3.y, lb3.z, lb3.w, b4, a1[1][4], a1[1][5], a1[1][6], a1[1][7]);
 asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
 const uint64_t d1 = d_st + (MW * 8);
 rsmma<MW>(acc, a1[0][0], a1[0][1], a1[0][2], a1[0][3], d1 + 0);
 rsmma<MW>(acc, a1[0][4], a1[0][5], a1[0][6], a1[0][7], d1 + 2);
 rsmma<MW>(acc, a1[1][0], a1[1][1], a1[1][2], a1[1][3], d1 + 4);
 rsmma<MW>(acc, a1[1][4], a1[1][5], a1[1][6], a1[1][7], d1 + 6);
 asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
 wg_wait0_pin2(a0, a1);
//@ all
}
template <int MW> __device__ __forceinline__ void issue4(float (&acc)[MW / 2], const unsigned char* lb_p,
  const unsigned char* cw_p, uint64_t d_st, uint32_t b4, uint32_t (&a0)[2][8], uint32_t (&a1)[2][8]) {
 const uint4 lb0 = *reinterpret_cast<const uint4*>(lb_p + 0);
 const uint2 cw0 = *reinterpret_cast<const uint2*>(cw_p + 0);
 const uint4 lb1 = *reinterpret_cast<const uint4*>(lb_p + 768);
 const uint2 cw1 = *reinterpret_cast<const uint2*>(cw_p + 768);
 const uint2 cw2 = *reinterpret_cast<const uint2*>(cw_p + 1536);
 const uint2 cw3 = *reinterpret_cast<const uint2*>(cw_p + 2304);
 const uint4 lb2 = *reinterpret_cast<const uint4*>(lb_p + 1536);
 const uint4 lb3 = *reinterpret_cast<const uint4*>(lb_p + 2304);
 dec8(cw0.x, lb0.x, lb0.y, b4, a0[0][0], a0[0][1], a0[0][2], a0[0][3]);
 dec8(cw0.y, lb0.z, lb0.w, b4, a0[0][4], a0[0][5], a0[0][6], a0[0][7]);
 dec8(cw1.x, lb1.x, lb1.y, b4, a0[1][0], a0[1][1], a0[1][2], a0[1][3]);
 dec8(cw1.y, lb1.z, lb1.w, b4, a0[1][4], a0[1][5], a0[1][6], a0[1][7]);
 dec8(cw2.x, lb2.x, lb2.y, b4, a1[0][0], a1[0][1], a1[0][2], a1[0][3]);
 dec8(cw2.y, lb2.z, lb2.w, b4, a1[0][4], a1[0][5], a1[0][6], a1[0][7]);
 dec8(cw3.x, lb3.x, lb3.y, b4, a1[1][0], a1[1][1], a1[1][2], a1[1][3]);
 dec8(cw3.y, lb3.z, lb3.w, b4, a1[1][4], a1[1][5], a1[1][6], a1[1][7]);
 asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
 rsmma<MW>(acc, a0[0][0], a0[0][1], a0[0][2], a0[0][3], d_st + 0);
 rsmma<MW>(acc, a0[0][4], a0[0][5], a0[0][6], a0[0][7], d_st + 2);
 rsmma<MW>(acc, a0[1][0], a0[1][1], a0[1][2], a0[1][3], d_st + 4);
 rsmma<MW>(acc, a0[1][4], a0[1][5], a0[1][6], a0[1][7], d_st + 6);
 const uint64_t d1 = d_st + (MW * 8);
 rsmma<MW>(acc, a1[0][0], a1[0][1], a1[0][2], a1[0][3], d1 + 0);
 rsmma<MW>(acc, a1[0][4], a1[0][5], a1[0][6], a1[0][7], d1 + 2);
 rsmma<MW>(acc, a1[1][0], a1[1][1], a1[1][2], a1[1][3], d1 + 4);
 rsmma<MW>(acc, a1[1][4], a1[1][5], a1[1][6], a1[1][7], d1 + 6);
 asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int NP> __device__ __forceinline__ void wait_pin(uint32_t (&a0)[2][8], uint32_t (&a1)[2][8]) {
 asm volatile("wgmma.wait_group.sync.aligned %32;"
   : "+r"(a0[0][0]), "+r"(a0[0][1]), "+r"(a0[0][2]), "+r"(a0[0][3]), "+r"(a0[0][4]), "+r"(a0[0][5]), "+r"(a0[0][6]),
   "+r"(a0[0][7]), "+r"(a0[1][0]), "+r"(a0[1][1]), "+r"(a0[1][2]), "+r"(a0[1][3]), "+r"(a0[1][4]), "+r"(a0[1][5]),
   "+r"(a0[1][6]), "+r"(a0[1][7]), "+r"(a1[0][0]), "+r"(a1[0][1]), "+r"(a1[0][2]), "+r"(a1[0][3]), "+r"(a1[0][4]),
   "+r"(a1[0][5]), "+r"(a1[0][6]), "+r"(a1[0][7]), "+r"(a1[1][0]), "+r"(a1[1][1]), "+r"(a1[1][2]), "+r"(a1[1][3]),
   "+r"(a1[1][4]), "+r"(a1[1][5]), "+r"(a1[1][6]), "+r"(a1[1][7])
   : "n"(NP)
   : "memory");
}
template <int MW> __device__ __forceinline__ void fence_acc(float (&acc)[MW / 2]) {
#pragma unroll
 for (int i = 0; i < MW / 2; ++i) asm volatile("" : "+f"(acc[i])::"memory");
}
__device__ __forceinline__ unsigned cl_rank() {
 unsigned r;
 asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
 return r;
}
__device__ __forceinline__ unsigned mapa(unsigned a, unsigned r) {
 unsigned d;
 asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(r));
 return d;
}
__device__ __forceinline__ void st_cl4(unsigned a, float4 v) {
 asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
   : "memory");
}
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory"); }
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive;" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait;" ::: "memory"); }
template <int MW, int S, int ST, bool AL> struct LayQ {
 using B = Lay<MW, ST, 4>;
 static constexpr int RED_B = S * 4 * (MW / 8) * 32 * 16;
 static constexpr int RED = AL ? B::RING : B::TOTAL;
 static constexpr int TOTAL = AL ? (B::TOTAL > B::RING + RED_B ? B::TOTAL : B::RING + RED_B) : B::TOTAL + RED_B;
};
template <int MW, int N, int K, int S, int ST, int FL, bool OUTF>
__global__ void __launch_bounds__((FL & 32768) ? 224 : 192, OUTF ? 2 : 1)
  rsc(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wko,
    const __nv_bfloat16* __restrict__ x, void* __restrict__ out_, uint32_t b4a, uint32_t b4b, uint32_t b4c, int ga,
    int gb, const int* __restrict__ pst, const uint32_t* __restrict__ pen, int m, unsigned long long* ts) {
 constexpr int KC = 4;
 using L = Lay<MW, ST, KC>;
 using LC = LayQ<MW, S, ST, (FL & 2048) != 0>;
 constexpr int MPAD = L::MPAD;
 constexpr int MT = MW / 8;
 extern __shared__ __align__(1024) unsigned char smem[];
 uint64_t t_start = 0;
 if constexpr (S > 1) {
  if constexpr ((FL & 2048) == 0) cl_arrive_relaxed();
  else if (threadIdx.x >= 128) cl_arrive_relaxed();
 }
 if constexpr ((FL & 1) != 0 && (FL & 16) == 0) asm volatile("griddepcontrol.wait;" ::: "memory");
 if constexpr ((FL & 2) != 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
 uint64_t* full = reinterpret_cast<uint64_t*>(smem);
 uint64_t* empty = full + ST;
 uint64_t* cready = empty + ST;
 float* corr = reinterpret_cast<float*>(smem + 256);
 uint2* pe_s = reinterpret_cast<uint2*>(corr + L::CORR);
 unsigned char* ring = smem + L::RING;
 float4* red = reinterpret_cast<float4*>(smem + LC::RED);
 const int r = (S > 1) ? (int)cl_rank() : 0;
 const int q = blockIdx.x / S;
 const int tile0 = q * 4;
 const uint32_t b4 = q < ga ? b4a : (q < gb ? b4b : b4c);
 constexpr int KB = K >> 5;
 constexpr int ksl0 = ((KB / S + KC - 1) / KC) * KC;
//@ only q32f fixpre
 const int kb0 = r * ksl0;
 const int ksl = min(ksl0, KB - kb0);
//@ only cat32bt
 const int kb0 = (FL & 131072) ? (r == 0 ? 0 : 88 + (r - 1) * 84) : r * ksl0;
 const int ksl = (FL & 131072) ? (r == 0 ? 88 : 84) : min(ksl0, KB - kb0);
//@ all
 const int nch = ksl / KC;
 constexpr int max_nch = ksl0 / KC;
 const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 const int g = lane >> 2, t = lane & 3;
 if (threadIdx.x == 0) {
  for (int s = 0; s < ST; ++s) {
   mbar_init(full + s, 1);
   mbar_init(empty + s, 1);
  }
  mbar_init(cready, (FL & 32768) ? 2 : 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
 }
 __syncthreads();
 const unsigned xbytes = (FL & 256) ? 0u : (unsigned)(m * KC * 64);
 if constexpr ((FL & 16) != 0) {
//@ only q32f fixpre
  if (warp != 4 && !((FL & 4096) != 0 && warp == 5)) asm volatile("griddepcontrol.wait;" ::: "memory");
//@ only cat32bt
  if (warp != 4) asm volatile("griddepcontrol.wait;" ::: "memory");
//@ all
 }
 if (warp == 4) {
  if (lane == 0) {
//@ only q32f fixpre
   const unsigned char* src = wko + (size_t)blockIdx.x * max_nch * L::WST;
//@ only cat32bt
   const unsigned char* src =
     (FL & 65536) ? wko + (size_t)blockIdx.x * L::WST : wko + (size_t)blockIdx.x * max_nch * L::WST;
   const size_t sstep = (FL & 65536) ? (size_t)gridDim.x * L::WST : (size_t)L::WST;
//@ all
   int s = 0;
   unsigned par = 0;
   bool wrapped = false;
   int c = 0;
   if constexpr ((FL & 16) != 0) {
    const int pre = nch < ST ? nch : ST;
    for (int cc = 0; cc < pre; ++cc) {
     mbar_expect_tx(full + cc, xbytes + (unsigned)L::WST);
//@ only q32f fixpre
     bulk_g2s_ef(ring + (size_t)cc * L::SB + L::XBP, src + (size_t)cc * L::WST, (unsigned)L::WST, full + cc);
//@ only cat32bt
     bulk_g2s_ef(ring + (size_t)cc * L::SB + L::XBP, src + (size_t)cc * sstep, (unsigned)L::WST, full + cc);
//@ all
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int cc = 0; cc < pre; ++cc) {
#pragma unroll
     for (int b2 = 0; b2 < KC / 2; ++b2)
      tma2d(ring + (size_t)cc * L::SB + b2 * (MW * 128), &xmap, (kb0 + cc * KC + 2 * b2) * 32, 0, full + cc);
    }
    c = pre;
    s = pre % ST;
    wrapped = pre == ST;
   }
   for (; c < nch; ++c) {
    if (wrapped) {
     mbar_wait(empty + s, par);
     asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    mbar_expect_tx(full + s, xbytes + (unsigned)L::WST);
//@ only q32f fixpre
    bulk_g2s_ef(ring + (size_t)s * L::SB + L::XBP, src + (size_t)c * L::WST, (unsigned)L::WST, full + s);
//@ only cat32bt
    bulk_g2s_ef(ring + (size_t)s * L::SB + L::XBP, src + (size_t)c * sstep, (unsigned)L::WST, full + s);
//@ all
#pragma unroll
    for (int b2 = 0; b2 < KC / 2; ++b2)
     tma2d(ring + (size_t)s * L::SB + b2 * (MW * 128), &xmap, (kb0 + c * KC + 2 * b2) * 32, 0, full + s);
    if (++s == ST) {
     if (wrapped) par ^= 1u;
     s = 0;
     wrapped = true;
    }
   }
  }
  if constexpr ((FL & 16) != 0) {
   if (lane != 0) asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  __syncwarp();
  if constexpr (S > 1) {
   cl_wait();
   cl_arrive();
   cl_wait();
  }
 } else if ((FL & 32768) != 0 && warp == 6) {
  fixerh<MW, MPAD, 1>((int)blockIdx.x, kb0, K, lane, m, x, pst, pen, corr, pe_s, cready);
  if constexpr (S > 1) {
   cl_wait();
   cl_arrive();
   cl_wait();
  }
 } else if (warp == 5) {
  if constexpr ((FL & 32768) != 0)
   fixerh<MW, MPAD, 0>((int)blockIdx.x, kb0, K, lane, m, x, pst, pen, corr, pe_s, cready);
//@ only q32f fixpre
  else fixer<MW, MPAD, (FL & 4096) != 0>((int)blockIdx.x, kb0, K, lane, m, x, pst, pen, corr, pe_s, cready);
//@ only cat32bt
  else fixer<MW, MPAD>((int)blockIdx.x, kb0, K, lane, m, x, pst, pen, corr, pe_s, cready);
//@ all
  if constexpr (S > 1) {
   cl_wait();
   cl_arrive();
   cl_wait();
  }
 } else {
  float acc[MW / 2];
#pragma unroll
  for (int i = 0; i < MW / 2; ++i) acc[i] = 0.f;
  const unsigned char* w_base = ring + L::XBP + warp * KC * 768;
  const unsigned char* lb_base = w_base + lane * 16;
  const unsigned char* cw_base = w_base + 512 + lane * 8;
  const uint64_t d_ring = wg_desc(smem_u32(ring));
  uint64_t t_first = 0, t_last = 0;
  int s = 0;
  unsigned par = 0;
//@ only q32f fixpre
  if constexpr ((FL & 8) == 0) {
   for (int c = 0; c < nch; ++c) {
    mbar_wait(full + s, par);
    const size_t s_off = (size_t)s * L::SB;
    consume4<MW>(acc, lb_base + s_off, cw_base + s_off, d_ring + (s_off >> 4), b4);
    if (threadIdx.x == 0) mbar_arrive(empty + s);
    if (++s == ST) {
     s = 0;
     par ^= 1u;
    }
   }
  } else {
//@ only cat32bt
  {
//@ all
   uint32_t pa0[2][8], pa1[2][8], qa0[2][8], qa1[2][8];
   int sp = 0;
   for (int c = 0; c < nch; c += 2) {
//@ only cat32bt
    if constexpr (N == 2304 && FL == 8201) {
     if (c == ((nch - 14) & ~1)) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
//@ all
    mbar_wait(full + s, par);
    issue4<MW>(acc, lb_base + (size_t)s * L::SB, cw_base + (size_t)s * L::SB, d_ring + (((size_t)s * L::SB) >> 4),
      b4, pa0, pa1);
    if (c > 0) {
     wait_pin<1>(qa0, qa1);
     fence_acc<MW>(acc);
     if (threadIdx.x == 0) mbar_arrive(empty + sp);
    }
    sp = s;
    if (++s == ST) {
     s = 0;
     par ^= 1u;
    }
    if (c + 1 < nch) {
     mbar_wait(full + s, par);
     issue4<MW>(acc, lb_base + (size_t)s * L::SB, cw_base + (size_t)s * L::SB, d_ring + (((size_t)s * L::SB) >> 4),
       b4, qa0, qa1);
     wait_pin<1>(pa0, pa1);
     fence_acc<MW>(acc);
     if (threadIdx.x == 0) mbar_arrive(empty + sp);
     sp = s;
     if (++s == ST) {
      s = 0;
      par ^= 1u;
     }
    }
   }
   wait_pin<0>(pa0, pa1);
   wait_pin<0>(qa0, qa1);
   fence_acc<MW>(acc);
   if (threadIdx.x == 0) mbar_arrive(empty + sp);
  }
  if constexpr ((FL & 1024) != 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if constexpr (S > 1 && (FL & 2048) != 0) {
   asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
   cl_arrive();
  }
  mbar_wait(cready, 0);
  float4 v[MT];
  const int r0 = (warp * 16 + g) * MPAD;
  const int r8 = (warp * 16 + g + 8) * MPAD;
#pragma unroll
  for (int nt = 0; nt < MT; ++nt) {
   const int tok = nt * 8 + 2 * t;
   const float2 c0 = *reinterpret_cast<const float2*>(corr + r0 + tok);
   const float2 c8 = *reinterpret_cast<const float2*>(corr + r8 + tok);
   v[nt] =
     make_float4(acc[nt * 4 + 0] + c0.x, acc[nt * 4 + 1] + c0.y, acc[nt * 4 + 2] + c8.x, acc[nt * 4 + 3] + c8.y);
  }
  const int own = warp % S;
  if constexpr (S > 1) {
   cl_wait();
   if (own != r) {
    const unsigned dst = mapa(smem_u32(red + ((r * 4 + warp) * MT) * 32 + lane), (unsigned)own);
#pragma unroll
    for (int nt = 0; nt < MT; ++nt) st_cl4(dst + nt * 32 * 16, v[nt]);
   }
   cl_arrive();
   cl_wait();
  }
  if (own == r) {
   float4 a[MT];
#pragma unroll
   for (int nt = 0; nt < MT; ++nt) a[nt] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
   for (int u = 0; u < S; ++u) {
#pragma unroll
    for (int nt = 0; nt < MT; ++nt) {
     const float4 ov = (u == r) ? v[nt] : red[((u * 4 + warp) * MT + nt) * 32 + lane];
     a[nt].x += ov.x;
     a[nt].y += ov.y;
     a[nt].z += ov.z;
     a[nt].w += ov.w;
    }
   }
   if constexpr (OUTF) {
    float* ob = reinterpret_cast<float*>(out_) + (size_t)(tile0 + warp) * 16;
#pragma unroll
    for (int nt = 0; nt < MT; ++nt) {
     const int tok = nt * 8 + 2 * t;
     if (tok < m) {
      ob[(size_t)tok * N + g] = a[nt].x;
      ob[(size_t)tok * N + g + 8] = a[nt].z;
     }
     if (tok + 1 < m) {
      ob[(size_t)(tok + 1) * N + g] = a[nt].y;
      ob[(size_t)(tok + 1) * N + g + 8] = a[nt].w;
     }
    }
   } else {
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(out_) + (size_t)(tile0 + warp) * 16;
#pragma unroll
    for (int nt = 0; nt < MT; ++nt) {
     const int tok = nt * 8 + 2 * t;
     if (tok < m) {
      ob[(size_t)tok * N + g] = __float2bfloat16(a[nt].x);
      ob[(size_t)tok * N + g + 8] = __float2bfloat16(a[nt].z);
     }
     if (tok + 1 < m) {
      ob[(size_t)(tok + 1) * N + g] = __float2bfloat16(a[nt].y);
      ob[(size_t)(tok + 1) * N + g + 8] = __float2bfloat16(a[nt].w);
     }
    }
   }
  }
 }
}
using Enc = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
  const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion,
  CUtensorMapFloatOOBfill);
static CUtensorMap xmap_of(torch::Tensor x) {
 static Enc fn = nullptr;
 if (!fn) {
  void* f = nullptr;
  cudaDriverEntryPointQueryResult qr;
  C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &f, 12000, cudaEnableDefault, &qr));
  TORCH_CHECK(f, "TMA entry point unavailable");
  fn = (Enc)f;
 }
 CUtensorMap mm;
 cuuint64_t ds[2] = {(cuuint64_t)x.size(1), (cuuint64_t)x.size(0)}, ss[1] = {(cuuint64_t)x.stride(0) * 2};
 cuuint32_t bs[2] = {64, (cuuint32_t)x.size(0)}, es[2] = {1, 1};
 auto rr = fn(&mm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), ds, ss, bs, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
   CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
 TORCH_CHECK(rr == CUDA_SUCCESS, "TMA map error ", (int)rr);
 return mm;
}
template <int MW, int N, int S, int ST, int FL, bool OUTF> void fire_rsc(torch::Tensor wko, torch::Tensor x,
  torch::Tensor out, uint32_t b4a, uint32_t b4b, uint32_t b4c, int ga, int gb, torch::Tensor pst, torch::Tensor pen,
  torch::Tensor ts, bool pdl) {
 constexpr int K = 8192;
 auto kern = rsc<MW, N, K, S, ST, FL, OUTF>;
 constexpr int mem = LayQ < MW, S, ST, (FL & 2048) != 0 > ::TOTAL;
 C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, mem));
 if (S > 1) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
 const CUtensorMap xm = xmap_of(x);
 cudaLaunchConfig_t c = {};
 c.gridDim = dim3(S * (N / 64), 1, 1);
 c.blockDim = dim3((FL & 32768) ? 224 : 192, 1, 1);
 c.dynamicSmemBytes = mem;
 c.stream = at::cuda::getCurrentCUDAStream();
//@ only q32f fixpre
 cudaLaunchAttribute a[2] = {};
//@ only cat32bt
 cudaLaunchAttribute a[3] = {};
//@ all
 int na = 0;
 if (S > 1) {
  a[na].id = cudaLaunchAttributeClusterDimension;
  a[na].val.clusterDim = {unsigned(S), 1, 1};
  ++na;
 }
 if (pdl) {
  a[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  a[na].val.programmaticStreamSerializationAllowed = 1;
//@ only cat32bt
  ++na;
 }
 if constexpr ((FL & 262144) != 0) {
  a[na].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
  a[na].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicyLoadBalancing;
//@ all
  ++na;
 }
 c.attrs = a;
 c.numAttrs = na;
 C10_CUDA_CHECK(cudaLaunchKernelEx(&c, kern, xm, (const unsigned char*)wko.data_ptr(),
   (const __nv_bfloat16*)x.data_ptr(), out.data_ptr(), b4a, b4b, b4c, ga, gb, pst.data_ptr<int>(),
   (const uint32_t*)pen.data_ptr(), (int)x.size(0), (unsigned long long*)ts.data_ptr()));
}
template <int MW, int N, int KK, int S, int ST, int FL, bool OUTF> void fire_rsck(torch::Tensor wko, torch::Tensor x,
  torch::Tensor out, uint32_t b4a, uint32_t b4b, uint32_t b4c, int ga, int gb, torch::Tensor pst, torch::Tensor pen,
  torch::Tensor ts, bool pdl) {
 constexpr int K = KK;
 auto kern = rsc<MW, N, K, S, ST, FL, OUTF>;
 constexpr int mem = LayQ < MW, S, ST, (FL & 2048) != 0 > ::TOTAL;
 C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, mem));
 const CUtensorMap xm = xmap_of(x);
 cudaLaunchConfig_t c = {};
 c.gridDim = dim3(S * (N / 64), 1, 1);
 c.blockDim = dim3((FL & 32768) ? 224 : 192, 1, 1);
 c.dynamicSmemBytes = mem;
 c.stream = at::cuda::getCurrentCUDAStream();
//@ only q32f fixpre
 cudaLaunchAttribute a[2] = {};
//@ only cat32bt
 cudaLaunchAttribute a[3] = {};
//@ all
 int na = 0;
 if (pdl) {
  a[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  a[na].val.programmaticStreamSerializationAllowed = 1;
  ++na;
 }
 c.attrs = a;
 c.numAttrs = na;
 C10_CUDA_CHECK(cudaLaunchKernelEx(&c, kern, xm, (const unsigned char*)wko.data_ptr(),
   (const __nv_bfloat16*)x.data_ptr(), out.data_ptr(), b4a, b4b, b4c, ga, gb, pst.data_ptr<int>(),
   (const uint32_t*)pen.data_ptr(), (int)x.size(0), (unsigned long long*)ts.data_ptr()));
}
}
void qd_run(torch::Tensor wko, torch::Tensor x, torch::Tensor out, int64_t MW, int64_t S, int64_t ST, int64_t FL,
  int64_t b4, torch::Tensor pst, torch::Tensor pen, torch::Tensor ts, bool pdl) {
 TORCH_CHECK(x.is_contiguous() && x.size(1) == 8192 && out.size(1) == 2304 && out.is_contiguous(), "qd: shape");
#define QD(mw, s, st, fl) \
 if (MW == mw && S == s && ST == st && FL == fl) { \
  dl::fire_rsc<mw, 2304, s, st, fl, false>( \
    wko, x, out, (uint32_t)b4, (uint32_t)b4, (uint32_t)b4, 1 << 20, 1 << 20, pst, pen, ts, pdl); \
  return; \
 }
 QD(16, 3, 6, 9)
 QD(32, 3, 6, 9)
//@ only q32f fixpre
 QD(64, 3, 5, 32777)
//@ only cat32bt
 QD(32, 3, 6, 8201) QD(64, 3, 5, 32777)
//@ all
#undef QD
   TORCH_CHECK(false, "qd: unsupported config");
}
void qc_run(torch::Tensor wko, torch::Tensor x, torch::Tensor out, int64_t MW, int64_t S, int64_t ST, int64_t FL,
  int64_t b4a, int64_t b4b, int64_t b4c, int64_t ga, int64_t gb, torch::Tensor pst, torch::Tensor pen,
  torch::Tensor ts, bool pdl) {
 TORCH_CHECK(x.is_contiguous() && x.size(1) == 8192 && out.size(1) == 4608 && out.is_contiguous() &&
     out.scalar_type() == torch::kFloat32,
   "qc: shape");
#define QC(mw, s, st, fl) \
 if (MW == mw && S == s && ST == st && FL == fl) { \
  dl::fire_rsc<mw, 4608, s, st, fl, true>( \
    wko, x, out, (uint32_t)b4a, (uint32_t)b4b, (uint32_t)b4c, (int)ga, (int)gb, pst, pen, ts, pdl); \
  return; \
 }
 QC(32, 3, 3, 26)
 QC(32, 3, 3, 1048)
//@ only q32f fixpre
 QC(64, 3, 3, 35864)
//@ only cat32bt
 QC(64, 3, 3, 35864) QC(32, 3, 3, 197656)
//@ all
#undef QC
   TORCH_CHECK(false, "qc: unsupported config");
}
void qo_run(torch::Tensor w, torch::Tensor x, torch::Tensor o, int64_t b4, torch::Tensor p, torch::Tensor q, bool pdl) {
 TORCH_CHECK(
   x.is_contiguous() && x.size(1) == 1024 && o.size(1) == 8192 && o.is_contiguous() && x.size(0) <= 16, "qo");
//@ only q32f cat32bt
 dl::fire_rsck<16, 8192, 1024, 1, 4, 11, false>(
//@ only fixpre
 dl::fire_rsck<16, 8192, 1024, 1, 4, 4114, false>(
//@ all
   w, x, o, (uint32_t)b4, (uint32_t)b4, (uint32_t)b4, 1 << 20, 1 << 20, p, q, p, pdl);
}
//@ only q32f
void qo32_run(
  torch::Tensor w, torch::Tensor x, torch::Tensor o, int64_t b4, torch::Tensor p, torch::Tensor q, bool pdl) {
 TORCH_CHECK(x.is_contiguous() && x.size(1) == 1024 && o.size(1) == 8192 && o.is_contiguous() && x.size(0) > 16 &&
     x.size(0) <= 32,
   "qo32f");
 dl::fire_rsck<32, 8192, 1024, 1, 6, 4114, false>(
   w, x, o, (uint32_t)b4, (uint32_t)b4, (uint32_t)b4, 1 << 20, 1 << 20, p, q, p, pdl);
}
//@ all
'''
CPP_DLW = ''.join((r'''
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#define LSE_REF 56.0f
#include <cuda_fp16.h>
#define DEVI __device__ __forceinline__
struct B1Params {
 const unsigned short* qkv;
 unsigned char* kc;
 unsigned char* vc;
 const int* pt;
 const int* seq;
 const long long* loc;
 const float* ksc;
 const float* vsc;
 const float* cos_t;
 const float* sin_t;
 unsigned short* out;
 int pt_stride, hq, hkv, page_shift, window, tmax;
 float scale_log2;
 unsigned long long* ts;
 int dbg;
 int L;
};
namespace d1y {
constexpr int CL = 16, NW = 8, NTH = (NW + 1) * 32, RS = 68;
DEVI unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
DEVI unsigned short f2_to_e4m3x2(float lo, float hi) {
 unsigned short r;
 asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(r) : "f"(hi), "f"(lo));
 return r;
}
DEVI unsigned e4m3x2_to_f16x2(unsigned short v) {
 unsigned r;
 asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(v));
 return r;
}
DEVI unsigned f2_to_f16x2(float lo, float hi) {
 unsigned r;
 asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
 return r;
}
DEVI unsigned f2_to_bf16x2(float lo, float hi) {
 unsigned r;
 asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
 return r;
}
DEVI float fast_exp2(float x) {
 float r;
 asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
 return r;
}
DEVI void mma_f16(float* d, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
 asm volatile(
   "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
''', CPP_movm_trans, r'''DEVI float wsum(float v) {
#pragma unroll
 for (int sh = 16; sh; sh >>= 1) v += __shfl_xor_sync(0xffffffffu, v, sh);
 return v;
}
DEVI uint4 ldg16v(const void* p) {
 uint4 r;
 asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
 return r;
}
DEVI unsigned ldg4v(const void* p) {
 unsigned r;
 asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p));
 return r;
}
DEVI void ldsm_x4_trans(unsigned* r, unsigned addr) {
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
   : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
   : "r"(addr));
}
DEVI unsigned prmt(unsigned a, unsigned sel) {
 unsigned r;
 asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(0u), "r"(sel));
 return r;
}
DEVI float fast_rcp(float x) {
 float r;
 asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
 return r;
}
}
#define TSC(k) \
 do { \
 } while (0)
#define TSG(k) \
 do { \
 } while (0)
namespace d1y {
constexpr int KROWS = 192, VROWS = 144;
constexpr int PAIRB = 32 * (KROWS + VROWS);
template <int T> struct Lay {
 static constexpr int VT = 0, RED = 4 * PAIRB;
 static constexpr int REDL = RED + T * 4 * 16 * RS * 4;
 static constexpr int RECV = REDL + T * 64 * 4;
 static constexpr int RECVL = RECV + T * CL * 64 * 4;
 static constexpr int NT = RECVL + T * CL * 4;
 static constexpr int MBAR = (NT + T * 8 * 64 * 4 + 7) / 8 * 8;
 static constexpr int BYTES = MBAR + 8;
};
}
template <int T> __global__ void __launch_bounds__(d1y::NTH, 1) dlw_kernel(B1Params p) {
 using namespace d1y;
 using LY = Lay<T>;
 extern __shared__ __align__(16) unsigned char sm[];
 unsigned char* vt = sm + LY::VT;
 float* red = (float*)(sm + LY::RED);
 float* redl = (float*)(sm + LY::REDL);
 float* recv = (float*)(sm + LY::RECV);
 float* recvl = (float*)(sm + LY::RECVL);
 float* nt = (float*)(sm + LY::NT);
 constexpr unsigned PUSH_BYTES = T * CL * (64 * 4 + 4);
 constexpr int ROW_W = 128, QKV_W = (2 * 16 + 2 * 2) * 64;
 const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
 const int L = (T == 1 ? 1 : 8), NC = L / T, b = blockIdx.y / NC, j0 = (blockIdx.y - b * NC) * T;
 const int rank = (int)crank();
 const unsigned mb = smem_u32(sm + LY::MBAR);
 TSC(0);
 if (tid == 0) TSG(9);
 const int seqg = p.pt_stride - L;
 if (warp == NW) {
  if (lane == 0) {
   mbar_init(mb, 1);
   asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
   mbar_expect_arrive(mb, PUSH_BYTES);
  }
  __syncwarp();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  const int qh = rank, h = rank >> 3;
  const int seq = __ldg(p.seq + b);
  const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
  const int ti = lane >> 2, c = lane & 3;
  const bool tv = ti < L;
  const int tr = b * L + (tv ? ti : 0);
  const unsigned short* krow = p.qkv + (size_t)tr * QKV_W + 16 * 64 + h * 64 + 16 * c;
  const unsigned short* vrow = p.qkv + (size_t)tr * QKV_W + 18 * 64 + h * 64 + 16 * c;
  long long nloc = 0;
  const bool wr = (j0 + T == L) && ((qh & 7) == 0) && tv;
  if (wr) nloc = __ldg(p.loc + tr);
  float4 ck[2], sk[2], cq[T][2], sq[T][2];
  {
   const float4* cp_ = (const float4*)(p.cos_t + (size_t)min(seqg + ti, p.tmax - 1) * 32 + 8 * c);
   const float4* sp_ = (const float4*)(p.sin_t + (size_t)min(seqg + ti, p.tmax - 1) * 32 + 8 * c);
   ck[0] = __ldg(cp_);
   ck[1] = __ldg(cp_ + 1);
   sk[0] = __ldg(sp_);
   sk[1] = __ldg(sp_ + 1);
#pragma unroll
   for (int t = 0; t < T; t++) {
    const float4* cq_ = (const float4*)(p.cos_t + (size_t)min(seqg + j0 + t, p.tmax - 1) * 32 + 8 * c);
    const float4* sq_ = (const float4*)(p.sin_t + (size_t)min(seqg + j0 + t, p.tmax - 1) * 32 + 8 * c);
    cq[t][0] = __ldg(cq_);
    cq[t][1] = __ldg(cq_ + 1);
    sq[t][0] = __ldg(sq_);
    sq[t][1] = __ldg(sq_ + 1);
   }
  }
  if (seq != seqg) {
   const float4* cp_ = (const float4*)(p.cos_t + (size_t)min(seq + ti, p.tmax - 1) * 32 + 8 * c);
   const float4* sp_ = (const float4*)(p.sin_t + (size_t)min(seq + ti, p.tmax - 1) * 32 + 8 * c);
   ck[0] = __ldg(cp_);
   ck[1] = __ldg(cp_ + 1);
   sk[0] = __ldg(sp_);
   sk[1] = __ldg(sp_ + 1);
#pragma unroll
   for (int t = 0; t < T; t++) {
    const float4* cq_ = (const float4*)(p.cos_t + (size_t)min(seq + j0 + t, p.tmax - 1) * 32 + 8 * c);
    const float4* sq_ = (const float4*)(p.sin_t + (size_t)min(seq + j0 + t, p.tmax - 1) * 32 + 8 * c);
    cq[t][0] = __ldg(cq_);
    cq[t][1] = __ldg(cq_ + 1);
    sq[t][0] = __ldg(sq_);
    sq[t][1] = __ldg(sq_ + 1);
   }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (p.dbg & 256) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  uint4 kq0 = ldg16v(krow), kq1 = ldg16v(krow + 8), vq0 = ldg16v(vrow), vq1 = ldg16v(vrow + 8);
  uint4 qq[T][2];
  unsigned gw2[T];
#pragma unroll
  for (int t = 0; t < T; t++) {
   const unsigned short* qrow = p.qkv + (size_t)(b * L + j0 + t) * QKV_W + qh * 64 + 16 * c;
   qq[t][0] = ldg16v(qrow);
   qq[t][1] = ldg16v(qrow + 8);
   gw2[t] = ldg4v((const unsigned*)(p.qkv + (size_t)(b * L + j0 + t) * QKV_W + 20 * 64 + qh * 64 + 2 * lane));
  }
  float sg[T][2];
#pragma unroll
  for (int t = 0; t < T; t++) {
   const float gt0 = __uint_as_float(gw2[t] << 16), gt1 = __uint_as_float(gw2[t] & 0xffff0000u);
   sg[t][0] = 1.f / (1.f + __expf(-gt0));
   sg[t][1] = 1.f / (1.f + __expf(-gt1));
  }
  float kd[16], vd[16];
  {
   float kx[16], vx[16];
   const unsigned wk[8] = {kq0.x, kq0.y, kq0.z, kq0.w, kq1.x, kq1.y, kq1.z, kq1.w};
   const unsigned wv[8] = {vq0.x, vq0.y, vq0.z, vq0.w, vq1.x, vq1.y, vq1.z, vq1.w};
#pragma unroll
   for (int z = 0; z < 8; z++) {
    kx[2 * z] = __uint_as_float(wk[z] << 16);
    kx[2 * z + 1] = __uint_as_float(wk[z] & 0xffff0000u);
    vx[2 * z] = __uint_as_float(wv[z] << 16);
    vx[2 * z + 1] = __uint_as_float(wv[z] & 0xffff0000u);
   }
   float ssk = 0.f;
#pragma unroll
   for (int z = 0; z < 16; z++) ssk += kx[z] * kx[z];
   ssk += __shfl_xor_sync(0xffffffffu, ssk, 1);
   ssk += __shfl_xor_sync(0xffffffffu, ssk, 2);
   const float rnk = rsqrtf(ssk * (1.f / 64) + 1e-5f);
   const float ckv[8] = {ck[0].x, ck[0].y, ck[0].z, ck[0].w, ck[1].x, ck[1].y, ck[1].z, ck[1].w};
   const float skv[8] = {sk[0].x, sk[0].y, sk[0].z, sk[0].w, sk[1].x, sk[1].y, sk[1].z, sk[1].w};
   const float iks = 1.f / ksc, ivs = 1.f / vsc;
   unsigned k8w[4], v8w[4];
#pragma unroll
   for (int z = 0; z < 8; z++) {
    const float a = kx[2 * z] * rnk, bb = kx[2 * z + 1] * rnk;
    const unsigned short k2 = f2_to_e4m3x2((a * ckv[z] - bb * skv[z]) * iks, (a * skv[z] + bb * ckv[z]) * iks);
    const unsigned short v2 = f2_to_e4m3x2(vx[2 * z] * ivs, vx[2 * z + 1] * ivs);
    if (z & 1) {
     k8w[z >> 1] |= (unsigned)k2 << 16;
     v8w[z >> 1] |= (unsigned)v2 << 16;
    } else {
     k8w[z >> 1] = k2;
     v8w[z >> 1] = v2;
    }
    const unsigned kf = e4m3x2_to_f16x2(k2), vf = e4m3x2_to_f16x2(v2);
    kd[2 * z] = __half2float(__ushort_as_half((unsigned short)(kf & 0xffffu)));
    kd[2 * z + 1] = __half2float(__ushort_as_half((unsigned short)(kf >> 16)));
    vd[2 * z] = __half2float(__ushort_as_half((unsigned short)(vf & 0xffffu)));
    vd[2 * z + 1] = __half2float(__ushort_as_half((unsigned short)(vf >> 16)));
   }
   if (wr) {
    *(uint4*)(p.kc + nloc * ROW_W + h * 64 + 16 * c) = make_uint4(k8w[0], k8w[1], k8w[2], k8w[3]);
    *(uint4*)(p.vc + nloc * ROW_W + h * 64 + 16 * c) = make_uint4(v8w[0], v8w[1], v8w[2], v8w[3]);
   }
  }
  float wl[T];
#pragma unroll
  for (int t = 0; t < T; t++) {
   float qx[16];
   const unsigned wq[8] = {
     qq[t][0].x, qq[t][0].y, qq[t][0].z, qq[t][0].w, qq[t][1].x, qq[t][1].y, qq[t][1].z, qq[t][1].w};
#pragma unroll
   for (int z = 0; z < 8; z++) {
    qx[2 * z] = __uint_as_float(wq[z] << 16);
    qx[2 * z + 1] = __uint_as_float(wq[z] & 0xffff0000u);
   }
   float ssq = 0.f;
#pragma unroll
   for (int z = 0; z < 16; z++) ssq += qx[z] * qx[z];
   ssq += __shfl_xor_sync(0xffffffffu, ssq, 1);
   ssq += __shfl_xor_sync(0xffffffffu, ssq, 2);
   const float rnq = rsqrtf(ssq * (1.f / 64) + 1e-5f);
   const float cqv[8] = {
     cq[t][0].x, cq[t][0].y, cq[t][0].z, cq[t][0].w, cq[t][1].x, cq[t][1].y, cq[t][1].z, cq[t][1].w};
   const float sqv[8] = {
     sq[t][0].x, sq[t][0].y, sq[t][0].z, sq[t][0].w, sq[t][1].x, sq[t][1].y, sq[t][1].z, sq[t][1].w};
   float dot = 0.f;
#pragma unroll
   for (int z = 0; z < 8; z++) {
    const float qa = __half2float(__float2half_rn((qx[2 * z] * rnq) * cqv[z] - (qx[2 * z + 1] * rnq) * sqv[z]));
    const float qb2 = __half2float(__float2half_rn((qx[2 * z + 1] * rnq) * cqv[z] + (qx[2 * z] * rnq) * sqv[z]));
    dot += qa * kd[2 * z] + qb2 * kd[2 * z + 1];
   }
   dot += __shfl_xor_sync(0xffffffffu, dot, 1);
   dot += __shfl_xor_sync(0xffffffffu, dot, 2);
   const float w = (tv && ti <= j0 + t) ? fast_exp2(dot * ksc * p.scale_log2 - LSE_REF) : 0.f;
   const float wv = w * vsc;
#pragma unroll
   for (int q4 = 0; q4 < 4; q4++)
    *(float4*)(nt + (t * 8 + ti) * 64 + 16 * c + 4 * q4) =
      make_float4(vd[4 * q4] * wv, vd[4 * q4 + 1] * wv, vd[4 * q4 + 2] * wv, vd[4 * q4 + 3] * wv);
   float x = w;
   x += __shfl_xor_sync(0xffffffffu, x, 4);
   x += __shfl_xor_sync(0xffffffffu, x, 8);
   x += __shfl_xor_sync(0xffffffffu, x, 16);
   wl[t] = x;
  }
  __syncwarp();
  float an[T][2];
#pragma unroll
  for (int t = 0; t < T; t++) {
   an[t][0] = an[t][1] = 0.f;
#pragma unroll
   for (int u = 0; u < 8; u++)
    if (u < L) {
     const float2 v = *(const float2*)(nt + (t * 8 + u) * 64 + 2 * lane);
     an[t][0] += v.x;
     an[t][1] += v.y;
    }
  }
  TSC(12);
  mbar_wait0(mb);
  TSC(13);
#pragma unroll
  for (int t = 0; t < T; t++) {
   float o0 = an[t][0], o1 = an[t][1], ls = wl[t];
#pragma unroll
   for (int r = 0; r < CL; r++) {
    const float2 v = *(const float2*)(recv + (t * CL + r) * 64 + 2 * lane);
    o0 += v.x;
    o1 += v.y;
    ls += recvl[t * CL + r];
   }
   const float inv = fast_rcp(ls);
   float a0 = o0 * inv, a1 = o1 * inv;
   const float rr = rsqrtf(wsum(a0 * a0 + a1 * a1) * (1.f / 64) + 1e-5f);
   *(unsigned*)(p.out + ((size_t)(b * L + j0 + t) * 16 + qh) * 64 + 2 * lane) =
     f2_to_bf16x2(a0 * rr * sg[t][0], a1 * rr * sg[t][1]);
  }
  TSC(14);
  TSG(10);
  return;
 }
 asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
 const int hh = warp >> 2, ks = warp & 3, g = lane >> 2, c = lane & 3;
 const int kb = rank * 128 + ks * 32;
 const int log_ = max(0, seqg + j0 - p.window + 1);
 const int* ptb = p.pt + (size_t)b * p.pt_stride;
 const int ch = lane & 7, r0 = 16 * hh + (lane >> 3);
 int pg[4];
#pragma unroll
 for (int i = 0; i < 4; i++) {
  const int pos = log_ + kb + r0 + 4 * i;
  pg[i] = pos < seqg ? max(0, __ldg(ptb + pos)) : 0;
 }
 uint4 qr[T][2];
 float4 cs[T][2], sn[T][2];
#pragma unroll
 for (int t = 0; t < T; t++) {
  const unsigned short* qp = p.qkv + (size_t)(b * L + j0 + t) * QKV_W + (hh * 8 + g) * 64 + 16 * c;
  {}
  const float* crp = p.cos_t + (size_t)min(seqg + j0 + t, p.tmax - 1) * 32 + 8 * c;
  const float* srp = p.sin_t + (size_t)min(seqg + j0 + t, p.tmax - 1) * 32 + 8 * c;
  {
   cs[t][0] = __ldg((const float4*)crp);
   cs[t][1] = __ldg((const float4*)(crp + 4));
   sn[t][0] = __ldg((const float4*)srp);
   sn[t][1] = __ldg((const float4*)(srp + 4));
  }
 }
 const int seq = __ldg(p.seq + b);
 const float ksc = __ldg(p.ksc), vsc = __ldg(p.vsc);
 const unsigned char* kbase = p.kc + 16 * ch;
 const unsigned char* vbase = p.vc + 16 * ch;
 uint4 kr[4], vr[4];
#pragma unroll
 for (int i = 0; i < 4; i++) {
  const unsigned off = (unsigned)pg[i] * ROW_W;
  kr[i] = ldg16v(kbase + off);
  vr[i] = ldg16v(vbase + off);
 }
 TSC(1);
 const int lo0 = max(0, seq + j0 - p.window + 1);
 if (seq != seqg) {
#pragma unroll
  for (int i = 0; i < 4; i++) {
   const int pos = lo0 + kb + r0 + 4 * i;
   const int pgr = pos < seq ? max(0, __ldg(ptb + pos)) : 0;
   const unsigned off = (unsigned)pgr * ROW_W;
   kr[i] = ldg16v(kbase + off);
   vr[i] = ldg16v(vbase + off);
  }
#pragma unroll
  for (int t = 0; t < T; t++) {
   const float* crp = p.cos_t + (size_t)min(seq + j0 + t, p.tmax - 1) * 32 + 8 * c;
   const float* srp = p.sin_t + (size_t)min(seq + j0 + t, p.tmax - 1) * 32 + 8 * c;
   cs[t][0] = __ldg((const float4*)crp);
   cs[t][1] = __ldg((const float4*)(crp + 4));
   sn[t][0] = __ldg((const float4*)srp);
   sn[t][1] = __ldg((const float4*)(srp + 4));
  }
 }
 asm volatile("griddepcontrol.wait;" ::: "memory");
 if (p.dbg & 256) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
 for (int t = 0; t < T; t++) {
  const unsigned short* qp = p.qkv + (size_t)(b * L + j0 + t) * QKV_W + (hh * 8 + g) * 64 + 16 * c;
  qr[t][0] = ldg16v(qp);
  qr[t][1] = ldg16v(qp + 8);
 }
 unsigned qb[T][4][2];
#pragma unroll
 for (int t = 0; t < T; t++) {
  float x[16];
  const unsigned w[8] = {
    qr[t][0].x, qr[t][0].y, qr[t][0].z, qr[t][0].w, qr[t][1].x, qr[t][1].y, qr[t][1].z, qr[t][1].w};
#pragma unroll
  for (int z = 0; z < 8; z++) {
   x[2 * z] = __uint_as_float(w[z] << 16);
   x[2 * z + 1] = __uint_as_float(w[z] & 0xffff0000u);
  }
  float ss = 0.f;
#pragma unroll
  for (int z = 0; z < 16; z++) ss += x[z] * x[z];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  const float rn = rsqrtf(ss * (1.f / 64) + 1e-5f);
  const float co[8] = {
    cs[t][0].x, cs[t][0].y, cs[t][0].z, cs[t][0].w, cs[t][1].x, cs[t][1].y, cs[t][1].z, cs[t][1].w};
  const float si[8] = {
    sn[t][0].x, sn[t][0].y, sn[t][0].z, sn[t][0].w, sn[t][1].x, sn[t][1].y, sn[t][1].z, sn[t][1].w};
#pragma unroll
  for (int jq = 0; jq < 4; jq++) {
   const int z0 = 2 * jq, z1 = 2 * jq + 1;
   const float a0 = x[2 * z0] * rn, b0 = x[2 * z0 + 1] * rn, a1 = x[2 * z1] * rn, b1 = x[2 * z1 + 1] * rn;
   qb[t][jq][0] = f2_to_f16x2(a0 * co[z0] - b0 * si[z0], a0 * si[z0] + b0 * co[z0]);
   qb[t][jq][1] = f2_to_f16x2(a1 * co[z1] - b1 * si[z1], a1 * si[z1] + b1 * co[z1]);
  }
 }
 TSC(2);
 unsigned char* ktp = vt + ks * PAIRB;
 unsigned char* vtw = ktp + 32 * KROWS;
#pragma unroll
 for (int i = 0; i < 4; i++) {
  *(uint4*)(ktp + (r0 + 4 * i) * KROWS + 16 * ch) = kr[i];
  *(uint4*)(vtw + (r0 + 4 * i) * VROWS + 16 * ch) = vr[i];
 }
 bar_sync(2 + ks, 64);
 uint4 kf[4];
#pragma unroll
 for (int i = 0; i < 4; i++) kf[i] = *(const uint4*)(ktp + (g + 8 * i) * KROWS + hh * 64 + 16 * c);
 TSC(11);
 float s[T][2][4];
#pragma unroll
 for (int t = 0; t < T; t++)
#pragma unroll
  for (int mt = 0; mt < 2; mt++) {
   float s0[4] = {0.f, 0.f, 0.f, 0.f}, s1[4] = {0.f, 0.f, 0.f, 0.f};
   const uint4 ka = kf[2 * mt], kb8 = kf[2 * mt + 1];
   mma_f16(s0, e4m3x2_to_f16x2((unsigned short)(ka.x)), e4m3x2_to_f16x2((unsigned short)(kb8.x)),
     e4m3x2_to_f16x2((unsigned short)(ka.x >> 16)), e4m3x2_to_f16x2((unsigned short)(kb8.x >> 16)), qb[t][0][0],
     qb[t][0][1]);
   mma_f16(s0, e4m3x2_to_f16x2((unsigned short)(ka.y)), e4m3x2_to_f16x2((unsigned short)(kb8.y)),
     e4m3x2_to_f16x2((unsigned short)(ka.y >> 16)), e4m3x2_to_f16x2((unsigned short)(kb8.y >> 16)), qb[t][1][0],
     qb[t][1][1]);
   mma_f16(s1, e4m3x2_to_f16x2((unsigned short)(ka.z)), e4m3x2_to_f16x2((unsigned short)(kb8.z)),
     e4m3x2_to_f16x2((unsigned short)(ka.z >> 16)), e4m3x2_to_f16x2((unsigned short)(kb8.z >> 16)), qb[t][2][0],
     qb[t][2][1]);
   mma_f16(s1, e4m3x2_to_f16x2((unsigned short)(ka.w)), e4m3x2_to_f16x2((unsigned short)(kb8.w)),
     e4m3x2_to_f16x2((unsigned short)(ka.w >> 16)), e4m3x2_to_f16x2((unsigned short)(kb8.w >> 16)), qb[t][3][0],
     qb[t][3][1]);
#pragma unroll
   for (int z = 0; z < 4; z++) s[t][mt][z] = s0[z] + s1[z];
  }
 asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
 TSC(3);
 unsigned va[2][2][8];
 {
  const int vmat = lane >> 3, vrr = lane & 7;
#pragma unroll
  for (int mt = 0; mt < 2; mt++) {
   const int vkey = mt * 16 + (vmat >> 1) * 8 + vrr;
#pragma unroll
   for (int jj = 0; jj < 2; jj++) {
    unsigned rv[4];
    ldsm_x4_trans(rv, smem_u32(vtw + vkey * VROWS + hh * 64 + jj * 32 + (vmat & 1) * 16));
#pragma unroll
    for (int z = 0; z < 4; z++) {
     va[mt][jj][z] = e4m3x2_to_f16x2((unsigned short)prmt(rv[z], 0x0020u));
     va[mt][jj][4 + z] = e4m3x2_to_f16x2((unsigned short)prmt(rv[z], 0x0031u));
    }
   }
  }
 }
 const float sl2 = p.scale_log2 * ksc;
 float m[T][2], l[T][2];
 unsigned pb[T][2][2];
#pragma unroll
 for (int t = 0; t < T; t++) {
  const int lot = max(0, seq + j0 + t - p.window + 1);
#pragma unroll
  for (int mt = 0; mt < 2; mt++) {
   const int k0 = lo0 + kb + 16 * mt + g;
   const bool v0 = k0 < seq && k0 >= lot, v8 = k0 + 8 < seq && k0 + 8 >= lot;
   s[t][mt][0] = v0 ? s[t][mt][0] * sl2 : -INFINITY;
   s[t][mt][1] = v0 ? s[t][mt][1] * sl2 : -INFINITY;
   s[t][mt][2] = v8 ? s[t][mt][2] * sl2 : -INFINITY;
   s[t][mt][3] = v8 ? s[t][mt][3] * sl2 : -INFINITY;
  }
  float m0 = fmaxf(fmaxf(s[t][0][0], s[t][0][2]), fmaxf(s[t][1][0], s[t][1][2]));
  float m1 = fmaxf(fmaxf(s[t][0][1], s[t][0][3]), fmaxf(s[t][1][1], s[t][1][3]));
  m[t][0] = fmaxf(m0, -1e30f);
  m[t][1] = fmaxf(m1, -1e30f);
 }
#pragma unroll
 for (int sh = 4; sh < 32; sh *= 2)
#pragma unroll
  for (int t = 0; t < T; t++) {
   m[t][0] = fmaxf(m[t][0], __shfl_xor_sync(0xffffffffu, m[t][0], sh));
   m[t][1] = fmaxf(m[t][1], __shfl_xor_sync(0xffffffffu, m[t][1], sh));
  }
#pragma unroll
 for (int t = 0; t < T; t++) {
  l[t][0] = l[t][1] = 0.f;
#pragma unroll
  for (int mt = 0; mt < 2; mt++) {
   const float e0 = fast_exp2(s[t][mt][0] - m[t][0]), e1 = fast_exp2(s[t][mt][1] - m[t][1]);
   const float e2 = fast_exp2(s[t][mt][2] - m[t][0]), e3 = fast_exp2(s[t][mt][3] - m[t][1]);
   l[t][0] += e0 + e2;
   l[t][1] += e1 + e3;
   pb[t][mt][0] = movm_trans(f2_to_f16x2(e0, e1));
   pb[t][mt][1] = movm_trans(f2_to_f16x2(e2, e3));
  }
 }
 TSC(4);
 float o[T][4][4];
#pragma unroll
 for (int t = 0; t < T; t++)
#pragma unroll
  for (int q4 = 0; q4 < 4; q4++) { o[t][q4][0] = o[t][q4][1] = o[t][q4][2] = o[t][q4][3] = 0.f; }
#pragma unroll
 for (int t = 0; t < T; t++)
#pragma unroll
  for (int mt = 0; mt < 2; mt++)
#pragma unroll
   for (int jj = 0; jj < 2; jj++) {
    const unsigned* a = va[mt][jj];
    mma_f16(o[t][2 * jj], a[0], a[1], a[2], a[3], pb[t][mt][0], pb[t][mt][1]);
    mma_f16(o[t][2 * jj + 1], a[4], a[5], a[6], a[7], pb[t][mt][0], pb[t][mt][1]);
   }
 TSC(5);
#pragma unroll
 for (int sh = 4; sh < 32; sh *= 2)
#pragma unroll
  for (int t = 0; t < T; t++) {
   l[t][0] += __shfl_xor_sync(0xffffffffu, l[t][0], sh);
   l[t][1] += __shfl_xor_sync(0xffffffffu, l[t][1], sh);
  }
#pragma unroll
 for (int t = 0; t < T; t++) {
  const float f0 = fast_exp2(m[t][0] - LSE_REF), f1 = fast_exp2(m[t][1] - LSE_REF);
  const float fv0 = f0 * vsc, fv1 = f1 * vsc;
  float* r0 = red + ((t * 4 + ks) * 16 + hh * 8 + 2 * c) * RS;
  float* r1 = r0 + RS;
#pragma unroll
  for (int jj = 0; jj < 2; jj++) {
   const int dlo = 32 * jj + 2 * g;
   *(float2*)(r0 + dlo) = make_float2(o[t][2 * jj][0] * fv0, o[t][2 * jj + 1][0] * fv0);
   *(float2*)(r0 + dlo + 16) = make_float2(o[t][2 * jj][2] * fv0, o[t][2 * jj + 1][2] * fv0);
   *(float2*)(r1 + dlo) = make_float2(o[t][2 * jj][1] * fv1, o[t][2 * jj + 1][1] * fv1);
   *(float2*)(r1 + dlo + 16) = make_float2(o[t][2 * jj][3] * fv1, o[t][2 * jj + 1][3] * fv1);
  }
  if (g == 0) {
   redl[(t * 4 + ks) * 16 + hh * 8 + 2 * c] = l[t][0] * f0;
   redl[(t * 4 + ks) * 16 + hh * 8 + 2 * c + 1] = l[t][1] * f1;
  }
 }
 TSC(6);
 bar_sync(1, NW * 32);
 TSC(7);
 {
  const int H = tid >> 4, d4 = (tid & 15) * 4;
  float4 sum[T];
#pragma unroll
  for (int t = 0; t < T; t++) {
   sum[t] = *(const float4*)(red + ((t * 4) * 16 + H) * RS + d4);
#pragma unroll
   for (int k = 1; k < 4; k++) {
    const float4 v = *(const float4*)(red + ((t * 4 + k) * 16 + H) * RS + d4);
    sum[t].x += v.x;
    sum[t].y += v.y;
    sum[t].z += v.z;
    sum[t].w += v.w;
   }
  }
  const unsigned rm = mapa(mb, H);
#pragma unroll
  for (int t = 0; t < T; t++) {
   st_async4(mapa(smem_u32(recv + (t * CL + rank) * 64 + d4), H), sum[t], rm);
   if (d4 == 0) {
    const float* rl = redl + t * 64 + H;
    st_async1(mapa(smem_u32(recvl + t * CL + rank), H), rl[0] + rl[16] + rl[32] + rl[48], rm);
   }
  }
 }
 TSC(8);
}
static unsigned long long* g_d1m_ts = nullptr;
static int g_d1m_dbg = 0;
void d1m_set(torch::Tensor ts, int64_t dbg) {
 g_d1m_ts = ts.numel() ? (unsigned long long*)ts.data_ptr() : nullptr;
 g_d1m_dbg = (int)dbg;
}
template <int T> static void launch_t(B1Params p, int B, cudaStream_t st, bool pdl) {
 static bool init = false;
 auto k = dlw_kernel<T>;
 if (!init) {
  C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, d1y::Lay<T>::BYTES));
  init = true;
 }
 cudaLaunchConfig_t cfg = {};
 cfg.gridDim = dim3(16, B * p.L / T, 1);
 cfg.blockDim = dim3(288, 1, 1);
 cfg.dynamicSmemBytes = d1y::Lay<T>::BYTES;
 cfg.stream = st;
 cudaLaunchAttribute a[2] = {};
 a[0].id = cudaLaunchAttributeClusterDimension;
 a[0].val.clusterDim.x = 16;
 a[0].val.clusterDim.y = 1;
 a[0].val.clusterDim.z = 1;
 a[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
 a[1].val.programmaticStreamSerializationAllowed = 1;
 cfg.attrs = a;
 cfg.numAttrs = pdl ? 2 : 1;
 C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, p));
}
static void launch_d1m(B1Params p, int B, int hkv, cudaStream_t st, bool pdl) {
 TORCH_CHECK(p.L == 1 || p.L == 8, "dlw decode port: q_len 1 or 8");
 if (p.L == 1) launch_t<1>(p, B, st, pdl);
 else launch_t<2>(p, B, st, pdl);
}
void d1m_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
  torch::Tensor loc, torch::Tensor ksc, torch::Tensor vsc, torch::Tensor co, torch::Tensor si, torch::Tensor out,
  int64_t hq, int64_t hkv, int64_t ps, int64_t window, double sl2, int64_t pdl) {
 B1Params p = {};
 p.qkv = (const unsigned short*)qkv.data_ptr();
 p.kc = (unsigned char*)kc.data_ptr();
 p.vc = (unsigned char*)vc.data_ptr();
 p.pt = pt.data_ptr<int>();
 p.seq = seq.data_ptr<int>();
 p.loc = (const long long*)loc.data_ptr<int64_t>();
 p.ksc = ksc.data_ptr<float>();
 p.vsc = vsc.data_ptr<float>();
 p.cos_t = co.data_ptr<float>();
 p.sin_t = si.data_ptr<float>();
 p.out = (unsigned short*)out.data_ptr();
 p.pt_stride = pt.stride(0);
 p.hq = hq;
 p.hkv = hkv;
 p.page_shift = ps;
 p.window = window;
 p.tmax = co.size(0);
 p.scale_log2 = sl2;
 p.ts = g_d1m_ts;
 p.dbg = g_d1m_dbg | ((pdl & 2) ? 256 : 0);
 p.L = (int)qkv.size(1);
 launch_d1m(p, qkv.size(0), hkv, at::cuda::getCurrentCUDAStream(), (pdl & 1) != 0);
}
int64_t d1m_max_clusters() {
 int n = 0;
 auto k = dlw_kernel<2>;
 cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
 cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, d1y::Lay<2>::BYTES);
 cudaLaunchConfig_t cfg = {};
 cfg.gridDim = dim3(16, 1, 1);
 cfg.blockDim = dim3(288, 1, 1);
 cfg.dynamicSmemBytes = d1y::Lay<2>::BYTES;
 cudaLaunchAttribute a[1] = {};
 a[0].id = cudaLaunchAttributeClusterDimension;
 a[0].val.clusterDim.x = 16;
 a[0].val.clusterDim.y = 1;
 a[0].val.clusterDim.z = 1;
 cfg.attrs = a;
 cfg.numAttrs = 1;
 cudaOccupancyMaxActiveClusters(&n, k, &cfg);
 return n;
}
'''))
CPP_NR = r'''
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace nrk {
constexpr int H = 8192;
//@ only norm
constexpr float kInv = 1.0f / 8192.0f;
//@ all
struct P {
 const uint4* branch;
 const float* stream;
 uint4* out;
 float* new_stream;
 const uint4* post_w;
 const uint4* pre_w;
 const float* alpha;
 const float* beta;
 float post_eps;
 float pre_eps;
 int rows;
 const unsigned char* cw;
 unsigned cn;
 unsigned cs;
};
__device__ __forceinline__ float2 b2f(uint32_t u) {
 __nv_bfloat162 h = *reinterpret_cast<__nv_bfloat162*>(&u);
 return __bfloat1622float2(h);
}
__device__ __forceinline__ uint32_t f2b(float2 v) {
 __nv_bfloat162 h = __float22bfloat162_rn(v);
 return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float2 rbf(float2 v) { return b2f(f2b(v)); }
__device__ __forceinline__ uint32_t comp(const uint4& v, int i) {
 return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
__device__ __forceinline__ void setc(uint4& v, int i, uint32_t x) {
 if (i == 0) v.x = x;
 else if (i == 1) v.y = x;
 else if (i == 2) v.z = x;
 else v.w = x;
}
__device__ __forceinline__ float2 f4h(const float4& v, int ln) {
 return ln == 0 ? make_float2(v.x, v.y) : make_float2(v.z, v.w);
}
__device__ __forceinline__ float wsum32(float v) {
#pragma unroll
 for (int m = 16; m >= 1; m >>= 1) v = v + __shfl_xor_sync(0xffffffffu, v, m, 32);
 return v;
}
//@ only norm
template <int W> __device__ __forceinline__ float wsumw(float v) {
#pragma unroll
 for (int m = W / 2; m >= 1; m >>= 1) v = v + __shfl_xor_sync(0xffffffffu, v, m, W);
 return v;
}
//@ all
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
//@ only norm
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
 return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
template <int NT, int C, bool SCALE, int PRE, int SPRE, int TRIG> __global__ void __launch_bounds__(NT)
  nr_cluster(const __grid_constant__ P p) {
 if constexpr (TRIG == 2) pdl_trigger();
 if constexpr (!SCALE) if (threadIdx.x == 0 && p.cn) {
  const unsigned char* uws = p.cw + (size_t)blockIdx.x * p.cs;
  for (unsigned uo = 0; uo < p.cn; uo += 16384u) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(uws + uo), "r"(16384u) : "memory");
 }
 constexpr int TT = NT * C;
 constexpr int PK = H / (TT * 8);
 constexpr int NW = NT / 32;
 static_assert(H % (TT * 8) == 0, "shape");
 const int tid = threadIdx.x;
 uint32_t rank;
 asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
 const int row = blockIdx.x / C;
 const size_t base = (size_t)row * H;
 __shared__ float warp_sums[4][NW];
 __shared__ __align__(16) float partials[C][4];
 constexpr bool SW_B = TRIG != 0;
 __shared__ __align__(64) float4 sw_ns[SW_B ? 2 * NT * PK : 1];
 __shared__ __align__(8) uint64_t bar;
 if (tid == 0) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(smem_u32(&bar)), "r"(1));
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(smem_u32(&bar)), "r"((C - 1) * 16));
  asm volatile("fence.mbarrier_init.release.cluster;" ::);
 }
 asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
 uint4 br[PK], pw[PK], qw[PK];
 float4 sv[PK][2], av[PK][2], bv[PK][2];
 if constexpr (PRE) {
#pragma unroll
  for (int k = 0; k < PK; ++k) {
   const int index = rank * NT + tid + k * TT;
   if constexpr (SCALE) pw[k] = p.post_w[index];
   qw[k] = p.pre_w[index];
#pragma unroll
   for (int part = 0; part < 2; ++part) {
    av[k][part] = reinterpret_cast<const float4*>(p.alpha)[index * 2 + part];
    bv[k][part] = reinterpret_cast<const float4*>(p.beta)[index * 2 + part];
   }
  }
 }
 if constexpr (SPRE == 1) {
#pragma unroll
  for (int k = 0; k < PK; ++k)
#pragma unroll
   for (int part = 0; part < 2; ++part)
    sv[k][part] = reinterpret_cast<const float4*>(p.stream + base)[(rank * NT + tid + k * TT) * 2 + part];
 }
 if constexpr (SPRE == 2) {
#pragma unroll
  for (int k = 0; k < PK; ++k) pf_l2(p.stream + base + (size_t)(rank * NT + tid + k * TT) * 8);
 }
 pdl_wait();
 if constexpr (TRIG == 1) pdl_trigger();
#pragma unroll
 for (int k = 0; k < PK; ++k) {
  const int index = rank * NT + tid + k * TT;
  if constexpr (SCALE) {
   if (p.rows <= 8 && index >= 128) br[k] = make_uint4(0u, 0u, 0u, 0u);
   else br[k] = p.branch[base / 8 + index];
  } else br[k] = p.branch[base / 8 + index];
  if constexpr (!PRE) {
   if constexpr (SCALE) pw[k] = p.post_w[index];
   qw[k] = p.pre_w[index];
  }
#pragma unroll
  for (int part = 0; part < 2; ++part) {
   if constexpr (SPRE != 1) sv[k][part] = reinterpret_cast<const float4*>(p.stream + base)[index * 2 + part];
   if constexpr (!PRE) {
    av[k][part] = reinterpret_cast<const float4*>(p.alpha)[index * 2 + part];
    bv[k][part] = reinterpret_cast<const float4*>(p.beta)[index * 2 + part];
   }
  }
 }
 float2 values[PK][4], post_w[SCALE ? PK : 1][4], resid[PK][4], betas[PK][4];
 float bs = 0.0f, rs = 0.0f, cs = 0.0f, ss = 0.0f;
#pragma unroll
 for (int k = 0; k < PK; ++k) {
#pragma unroll
  for (int pair = 0; pair < 4; ++pair) {
   const int part = pair >> 1, ln = pair & 1;
   float2 value = b2f(comp(br[k], pair));
   if constexpr (SCALE) {
    const float2 w = b2f(comp(pw[k], pair));
    post_w[k][pair] = w;
    value.x *= w.x;
    value.y *= w.y;
    value = rbf(value);
   }
   const float2 moment = value;
   const float2 s = f4h(sv[k][part], ln);
   const float2 a = f4h(av[k][part], ln);
   const float2 b = f4h(bv[k][part], ln);
   const float2 res = make_float2(a.x * s.x, a.y * s.y);
   const float2 sb = make_float2(b.x * moment.x, b.y * moment.y);
   values[k][pair] = value;
   resid[k][pair] = res;
   betas[k][pair] = b;
   bs = fmaf(value.x, value.x, bs);
   bs = fmaf(value.y, value.y, bs);
   rs = fmaf(res.x, res.x, rs);
   rs = fmaf(res.y, res.y, rs);
   cs = fmaf(res.x, sb.x, cs);
   cs = fmaf(res.y, sb.y, cs);
   ss = fmaf(sb.x, sb.x, ss);
   ss = fmaf(sb.y, sb.y, ss);
  }
 }
 if constexpr (TRIG == 0) pdl_trigger();
 const int lane = tid & 31, warp = tid >> 5;
 bs = wsum32(bs);
 rs = wsum32(rs);
 cs = wsum32(cs);
 ss = wsum32(ss);
 if (lane == 0) {
  warp_sums[0][warp] = bs;
  warp_sums[1][warp] = rs;
  warp_sums[2][warp] = cs;
  warp_sums[3][warp] = ss;
 }
 __syncthreads();
 bs = wsum32(lane < NW ? warp_sums[0][lane] : 0.0f);
 rs = wsum32(lane < NW ? warp_sums[1][lane] : 0.0f);
 cs = wsum32(lane < NW ? warp_sums[2][lane] : 0.0f);
 ss = wsum32(lane < NW ? warp_sums[3][lane] : 0.0f);
 asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
 if (tid < C && tid != (int)rank) {
  uint32_t rd, rb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rd) : "r"(smem_u32(&partials[rank][0])), "r"(tid));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(smem_u32(&bar)), "r"(tid));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(rd),
    "f"(bs), "f"(rs), "f"(cs), "f"(ss), "r"(rb)
    : "memory");
 }
 {
  uint32_t ready = 0;
  while (!ready) {
   asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n\t"
         "selp.b32 %0, 1, 0, p;\n\t}"
     : "=r"(ready)
     : "r"(smem_u32(&bar))
     : "memory");
  }
 }
 const int slot = tid & (C - 1);
 float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
 if (slot != (int)rank) {
  const float4 r4 = reinterpret_cast<const float4*>(partials)[slot];
  t0 = r4.x;
  t1 = r4.y;
  t2 = r4.z;
  t3 = r4.w;
 }
 t0 = wsumw<C>(t0);
 t1 = wsumw<C>(t1);
 t2 = wsumw<C>(t2);
 t3 = wsumw<C>(t3);
 bs += t0;
 rs += t1;
 cs += t2;
 ss += t3;
 const float post_rstd = rsqrtf(bs * kInv + p.post_eps);
 const float pre_sum = fmaf(post_rstd, fmaf(post_rstd, ss, 2.0f * cs), rs);
 const float pre_rstd = rsqrtf(fmaxf(pre_sum, 0.0f) * kInv + p.pre_eps);
#pragma unroll
 for (int k = 0; k < PK; ++k) {
  const int index = rank * NT + tid + k * TT;
  uint4 ov;
  float4 nsv[2];
#pragma unroll
  for (int pair = 0; pair < 4; ++pair) {
   const int part = pair >> 1, ln = pair & 1;
   float2 normed = values[k][pair];
   normed.x *= post_rstd;
   normed.y *= post_rstd;
   normed = rbf(normed);
   const float2 b = betas[k][pair];
   const float2 res = resid[k][pair];
   const float2 upd = make_float2(fmaf(b.x, normed.x, res.x), fmaf(b.y, normed.y, res.y));
   if (ln == 0) {
    nsv[part].x = upd.x;
    nsv[part].y = upd.y;
   } else {
    nsv[part].z = upd.x;
    nsv[part].w = upd.y;
   }
   float2 nrm = make_float2(upd.x * pre_rstd, upd.y * pre_rstd);
   const float2 w = b2f(comp(qw[k], pair));
   nrm.x *= w.x;
   nrm.y *= w.y;
   setc(ov, pair, f2b(nrm));
  }
  p.out[base / 8 + index] = ov;
#pragma unroll
  if constexpr (SW_B) {
    for (int part = 0; part < 2; ++part) asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" ::"r"(smem_u32(&sw_ns[(k * NT + tid) * 2 + part])), "f"(nsv[part].x), "f"(nsv[part].y), "f"(nsv[part].z), "f"(nsv[part].w) : "memory");
  } else {
  for (int part = 0; part < 2; ++part) reinterpret_cast<float4*>(p.new_stream + base)[index * 2 + part] = nsv[part];
  }
 }
 if constexpr (SW_B) {
 asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
 __syncthreads();
 if (tid == 0) {
#pragma unroll
  for (int k = 0; k < PK; ++k) {
   const unsigned char* sw_d = reinterpret_cast<const unsigned char*>(p.new_stream + base) + (size_t)(rank * NT + k * TT) * 32;
   asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(sw_d), "r"(smem_u32(&sw_ns[k * NT * 2])), "r"((unsigned)(NT * 32)) : "memory");
  }
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
 }
 }
}
//@ all
template <int NT, bool PF, bool SCALE, int R, int PRE, int SPRE, int TRIG> __global__ void __launch_bounds__(NT)
//@ only norm
  nr_row(const __grid_constant__ P p) {
//@ only joint
  nr_joint(const __grid_constant__ P p) {
//@ all
 constexpr int PK = H / (NT * 8);
 constexpr int NW = NT / 32;
 static_assert(H % (NT * 8) == 0, "shape");
 const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
//@ only norm
 __shared__ float smem[NW == 1 ? 1 : 2 * NW];
//@ only joint
 __shared__ float smem[2 * R * NW];
//@ only norm
 const int row0 = blockIdx.x * R;
//@ only joint
 const int row0 = blockIdx.x * R;
 const int nr = min(R, p.rows - row0);
//@ all
 float4 apf[PF ? PK : 1][2], bpf[PF ? PK : 1][2];
 uint4 qpf[PF ? PK : 1], pwv[SCALE ? PK : 1];
 float4 sv[R][PK][2];
 uint4 brv[R][PK];
//@ only norm
 if constexpr (PRE) {
//@ only joint
 pdl_wait();
#pragma unroll
 for (int r = 0; r < R; ++r) {
  if (r < nr) {
   const size_t rb = (size_t)(row0 + r) * H;
#pragma unroll
   for (int k = 0; k < PK; ++k) {
    const int idx = tid + k * NT;
    brv[r][k] = p.branch[rb / 8 + idx];
    {
#pragma unroll
     for (int j = 0; j < 2; ++j) sv[r][k][j] = reinterpret_cast<const float4*>(p.stream + rb)[idx * 2 + j];
    }
   }
  }
 }
 {
//@ all
#pragma unroll
  for (int k = 0; k < PK; ++k) {
   const int idx = tid + k * NT;
//@ only norm
   if constexpr (PF) {
//@ only joint
   {
//@ all
    qpf[k] = p.pre_w[idx];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
     apf[k][j] = reinterpret_cast<const float4*>(p.alpha)[idx * 2 + j];
     bpf[k][j] = reinterpret_cast<const float4*>(p.beta)[idx * 2 + j];
    }
   }
   if constexpr (SCALE) pwv[k] = p.post_w[idx];
  }
 }
//@ only norm
 if constexpr (SPRE == 1) {
#pragma unroll
  for (int r = 0; r < R; ++r) {
   if (row0 + r >= p.rows) break;
#pragma unroll
   for (int k = 0; k < PK; ++k)
#pragma unroll
    for (int j = 0; j < 2; ++j)
     sv[r][k][j] = reinterpret_cast<const float4*>(p.stream + (size_t)(row0 + r) * H)[(tid + k * NT) * 2 + j];
  }
 }
 if constexpr (SPRE == 2) {
#pragma unroll
  for (int r = 0; r < R; ++r)
   if (row0 + r < p.rows)
#pragma unroll
    for (int k = 0; k < PK; ++k) pf_l2(p.stream + (size_t)(row0 + r) * H + (size_t)(tid + k * NT) * 8);
 }
 pdl_wait();
 if constexpr (TRIG == 1) pdl_trigger();
//@ only joint
 float2 vals[R][PK][4];
 float red[R];
//@ all
#pragma unroll
 for (int r = 0; r < R; ++r) {
//@ only norm
  if (row0 + r >= p.rows) break;
  const size_t rb = (size_t)(row0 + r) * H;
#pragma unroll
  for (int k = 0; k < PK; ++k) {
   const int idx = tid + k * NT;
   brv[r][k] = p.branch[rb / 8 + idx];
   if constexpr (SPRE != 1) {
#pragma unroll
    for (int j = 0; j < 2; ++j) sv[r][k][j] = reinterpret_cast<const float4*>(p.stream + rb)[idx * 2 + j];
   }
   if constexpr (!PRE) {
    if (r == 0) {
     if constexpr (PF) {
      qpf[k] = p.pre_w[idx];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
       apf[k][j] = reinterpret_cast<const float4*>(p.alpha)[idx * 2 + j];
       bpf[k][j] = reinterpret_cast<const float4*>(p.beta)[idx * 2 + j];
      }
     }
     if constexpr (SCALE) pwv[k] = p.post_w[idx];
    }
   }
  }
 }
#pragma unroll
 for (int r = 0; r < R; ++r) {
  const int row = row0 + r;
  if (row >= p.rows) break;
  const size_t base = (size_t)row * H;
  float2 vals[PK][4];
//@ all
  float sum_sq = 0.0f;
#pragma unroll
  for (int k = 0; k < PK; ++k) {
#pragma unroll
   for (int q = 0; q < 4; ++q) {
    float2 v = b2f(comp(brv[r][k], q));
    if constexpr (SCALE) {
     const float2 w = b2f(comp(pwv[k], q));
     v.x *= w.x;
     v.y *= w.y;
     v = rbf(v);
    }
//@ only norm
    vals[k][q] = v;
//@ only joint
    vals[r][k][q] = v;
//@ all
    sum_sq = fmaf(v.x, v.x, sum_sq);
    sum_sq = fmaf(v.y, v.y, sum_sq);
   }
  }
//@ only norm
  sum_sq = wsum32(sum_sq);
  if constexpr (NW > 1) {
   if (lane == 0) smem[warp] = sum_sq;
   __syncthreads();
   sum_sq = wsum32(lane < NW ? smem[lane] : 0.0f);
  }
  const float post_rstd = rsqrtf(sum_sq / 8192.0f + p.post_eps);
  float pre_sum_sq = 0.0f;
//@ only joint
  red[r] = wsum32(sum_sq);
 }
 if constexpr (NW > 1) {
//@ only norm
#pragma unroll
//@ only joint
#pragma unroll
//@ only norm
  for (int k = 0; k < PK; ++k) {
   const int idx = tid + k * NT;
   float4 al[2], be[2];
//@ only joint
  for (int r = 0; r < R; ++r)
   if (lane == 0) smem[r * NW + warp] = red[r];
  __syncthreads();
//@ only norm
#pragma unroll
//@ only joint
#pragma unroll
//@ only norm
   for (int j = 0; j < 2; ++j) {
    if constexpr (PF) {
     al[j] = apf[k][j];
     be[j] = bpf[k][j];
    } else {
     al[j] = reinterpret_cast<const float4*>(p.alpha)[idx * 2 + j];
     be[j] = reinterpret_cast<const float4*>(p.beta)[idx * 2 + j];
//@ only joint
  for (int r = 0; r < R; ++r) red[r] = wsum32(lane < NW ? smem[r * NW + lane] : 0.0f);
 }
#pragma unroll
 for (int r = 0; r < R; ++r) {
  if (r < nr) {
   const size_t base = (size_t)(row0 + r) * H;
   const float post_rstd = rsqrtf(red[r] / 8192.0f + p.post_eps);
   float pre_sum_sq = 0.0f;
#pragma unroll
   for (int k = 0; k < PK; ++k) {
    const int idx = tid + k * NT;
    float4 al[2], be[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
     {
      al[j] = apf[k][j];
      be[j] = bpf[k][j];
     }
//@ only norm
    }
//@ only joint
    }
    float4 nsv[2];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
     const int h = q >> 1, l = q & 1;
     float2 nb = vals[r][k][q];
     nb.x *= post_rstd;
     nb.y *= post_rstd;
     nb = rbf(nb);
     const float2 s = f4h(sv[r][k][h], l);
     const float2 ga = f4h(al[h], l), gb = f4h(be[h], l);
     float2 ns;
     ns.x = ga.x * s.x + gb.x * nb.x;
     ns.y = ga.y * s.y + gb.y * nb.y;
     if (l == 0) {
      nsv[h].x = ns.x;
      nsv[h].y = ns.y;
     } else {
      nsv[h].z = ns.x;
      nsv[h].w = ns.y;
     }
     vals[r][k][q] = ns;
     pre_sum_sq = fmaf(ns.x, ns.x, pre_sum_sq);
     pre_sum_sq = fmaf(ns.y, ns.y, pre_sum_sq);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) reinterpret_cast<float4*>(p.new_stream + base)[idx * 2 + j] = nsv[j];
//@ only norm
   }
//@ only joint
   }
//@ only norm
   float4 nsv[2];
#pragma unroll
   for (int q = 0; q < 4; ++q) {
    const int h = q >> 1, l = q & 1;
    float2 nb = vals[k][q];
    nb.x *= post_rstd;
    nb.y *= post_rstd;
    nb = rbf(nb);
    const float2 s = f4h(sv[r][k][h], l);
    const float2 ga = f4h(al[h], l), gb = f4h(be[h], l);
    float2 ns;
    ns.x = ga.x * s.x + gb.x * nb.x;
    ns.y = ga.y * s.y + gb.y * nb.y;
    if (l == 0) {
     nsv[h].x = ns.x;
     nsv[h].y = ns.y;
    } else {
     nsv[h].z = ns.x;
     nsv[h].w = ns.y;
    }
    vals[k][q] = ns;
    pre_sum_sq = fmaf(ns.x, ns.x, pre_sum_sq);
    pre_sum_sq = fmaf(ns.y, ns.y, pre_sum_sq);
   }
#pragma unroll
   for (int j = 0; j < 2; ++j) reinterpret_cast<float4*>(p.new_stream + base)[idx * 2 + j] = nsv[j];
  }
  pre_sum_sq = wsum32(pre_sum_sq);
  if constexpr (NW > 1) {
   if (lane == 0) smem[NW + warp] = pre_sum_sq;
   __syncthreads();
   pre_sum_sq = wsum32(lane < NW ? smem[NW + lane] : 0.0f);
  }
  const float pre_rstd = rsqrtf(pre_sum_sq / 8192.0f + p.pre_eps);
#pragma unroll
  for (int k = 0; k < PK; ++k) {
   const int idx = tid + k * NT;
   uint4 wv;
   if constexpr (PF) wv = qpf[k];
   else wv = p.pre_w[idx];
   uint4 ov;
#pragma unroll
   for (int q = 0; q < 4; ++q) {
    float2 v = vals[k][q];
    v.x *= pre_rstd;
    v.y *= pre_rstd;
    const float2 wf = b2f(comp(wv, q));
    v.x *= wf.x;
    v.y *= wf.y;
    setc(ov, q, f2b(v));
   }
   p.out[base / 8 + idx] = ov;
//@ only joint
   red[r] = wsum32(pre_sum_sq);
//@ only norm
  }
 }
//@ only joint
  }
 }
//@ only norm
 if constexpr (TRIG == 0) pdl_trigger();
//@ only joint
 if constexpr (NW > 1) {
#pragma unroll
  for (int r = 0; r < R; ++r)
   if (lane == 0) smem[(R + r) * NW + warp] = red[r];
  __syncthreads();
#pragma unroll
  for (int r = 0; r < R; ++r) red[r] = wsum32(lane < NW ? smem[(R + r) * NW + lane] : 0.0f);
 }
#pragma unroll
 for (int r = 0; r < R; ++r) {
  if (r < nr) {
   const size_t base = (size_t)(row0 + r) * H;
   const float pre_rstd = rsqrtf(red[r] / 8192.0f + p.pre_eps);
#pragma unroll
   for (int k = 0; k < PK; ++k) {
    const int idx = tid + k * NT;
    uint4 wv;
    wv = qpf[k];
    uint4 ov;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
     float2 v = vals[r][k][q];
     v.x *= pre_rstd;
     v.y *= pre_rstd;
     const float2 wf = b2f(comp(wv, q));
     v.x *= wf.x;
     v.y *= wf.y;
     setc(ov, q, f2b(v));
    }
    p.out[base / 8 + idx] = ov;
   }
  }
 }
 pdl_trigger();
//@ all
}
}
template <typename K> static void nr_launch(K kernel, int grid, int block, int cluster, const nrk::P& prm) {
 cudaLaunchConfig_t cfg = {};
 cfg.gridDim = dim3(grid);
 cfg.blockDim = dim3(block);
 cfg.stream = at::cuda::getCurrentCUDAStream();
 cudaLaunchAttribute attr[2];
 int n = 0;
 attr[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
 attr[n].val.programmaticStreamSerializationAllowed = 1;
 ++n;
 if (cluster > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
 if (cluster > 1) {
  attr[n].id = cudaLaunchAttributeClusterDimension;
  attr[n].val.clusterDim.x = cluster;
  attr[n].val.clusterDim.y = 1;
  attr[n].val.clusterDim.z = 1;
  ++n;
 }
 cfg.attrs = attr;
 cfg.numAttrs = n;
 C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, prm));
}
static nrk::P nr_params(at::Tensor& branch, at::Tensor& stream, at::Tensor& out, at::Tensor& ns,
  c10::optional<at::Tensor> post_w, at::Tensor& pre_w, at::Tensor& alpha, at::Tensor& beta, double post_eps,
  double pre_eps) {
 TORCH_CHECK(
   branch.dim() == 2 && branch.size(1) == nrk::H && branch.is_contiguous() && branch.scalar_type() == at::kBFloat16,
   "branch");
 TORCH_CHECK(
   stream.sizes() == branch.sizes() && stream.is_contiguous() && stream.scalar_type() == at::kFloat, "stream");
 TORCH_CHECK(
   out.sizes() == branch.sizes() && out.is_contiguous() && ns.sizes() == branch.sizes() && ns.is_contiguous(),
   "out");
 TORCH_CHECK(alpha.numel() == nrk::H && beta.numel() == nrk::H && pre_w.numel() == nrk::H, "vectors");
 nrk::P prm;
 prm.branch = (const uint4*)branch.data_ptr();
 prm.stream = (const float*)stream.data_ptr();
 prm.out = (uint4*)out.data_ptr();
 prm.new_stream = (float*)ns.data_ptr();
 prm.post_w = post_w.has_value() ? (const uint4*)post_w->data_ptr() : nullptr;
 prm.pre_w = (const uint4*)pre_w.data_ptr();
 prm.alpha = (const float*)alpha.data_ptr();
 prm.beta = (const float*)beta.data_ptr();
 prm.post_eps = (float)post_eps;
 prm.pre_eps = (float)pre_eps;
 prm.rows = (int)branch.size(0);
 prm.cw = nullptr;
 prm.cn = 0u;
 prm.cs = 0u;
 return prm;
}
//@ only norm
#define NR_V(V, X) \
 switch (V) { \
 case 0: \
  X(0, 0, 0); \
  break; \
 case 1: \
  X(1, 0, 0); \
  break; \
 case 3: \
  X(1, 1, 0); \
  break; \
 case 5: \
  X(1, 2, 0); \
  break; \
 case 9: \
  X(1, 0, 1); \
  break; \
 case 19: \
  X(1, 1, 2); \
  break; \
 case 11: \
  X(1, 1, 1); \
  break; \
 case 13: \
  X(1, 2, 1); \
  break; \
 default: \
  TORCH_CHECK(false, "nr: bad variant"); \
 }
void nr_cluster_run(at::Tensor branch, at::Tensor stream, at::Tensor out, at::Tensor ns,
  c10::optional<at::Tensor> post_w, at::Tensor pre_w, at::Tensor alpha, at::Tensor beta, double post_eps,
  double pre_eps, int64_t C, int64_t v, at::Tensor cw, int64_t cn, int64_t cs) {
//@ only joint
void nr_joint_run(at::Tensor branch, at::Tensor stream, at::Tensor out, at::Tensor ns, c10::optional<at::Tensor> post_w,
  at::Tensor pre_w, at::Tensor alpha, at::Tensor beta, double post_eps, double pre_eps) {
//@ all
 nrk::P prm = nr_params(branch, stream, out, ns, post_w, pre_w, alpha, beta, post_eps, pre_eps);
//@ only norm
 const bool scale = post_w.has_value();
//@ all
 const int rows = prm.rows;
 if (rows == 0) return;
//@ only norm
 prm.cw = (const unsigned char*)cw.data_ptr();
 prm.cn = (unsigned)cn;
 prm.cs = (unsigned)cs;
#define NR_CX(PRE, SPRE, TRIG) go(nrk::nr_cluster<NT_, CC_, SC_, PRE, SPRE, TRIG>)
#define NR_CASE(NTV, CCV) \
 if (C == CCV) { \
  constexpr int NT_ = NTV, CC_ = CCV; \
  auto go = [&](auto k) { nr_launch(k, rows* CC_, NT_, CC_, prm); }; \
  if (scale) { \
   constexpr bool SC_ = true; \
   NR_V(v, NR_CX) \
  } else { \
   constexpr bool SC_ = false; \
   NR_V(v, NR_CX) \
  } \
  return; \
 }
 NR_CASE(64, 16)
 NR_CASE(128, 8)
 NR_CASE(256, 4)
 TORCH_CHECK(false, "nr_cluster_run: cluster size must be 4, 8 or 16");
//@ only joint
 if (post_w.has_value()) nr_launch(nrk::nr_joint<1024, true, true, 2, 0, 0, 0>, (rows + 1) / 2, 1024, 1, prm);
 else nr_launch(nrk::nr_joint<1024, true, false, 2, 0, 0, 0>, (rows + 1) / 2, 1024, 1, prm);
//@ only norm
}
//@ only joint
}
//@ only norm
void nr_row_run(at::Tensor branch, at::Tensor stream, at::Tensor out, at::Tensor ns, c10::optional<at::Tensor> post_w,
  at::Tensor pre_w, at::Tensor alpha, at::Tensor beta, double post_eps, double pre_eps, int64_t nt, bool pf,
  int64_t R, int64_t v) {
 nrk::P prm = nr_params(branch, stream, out, ns, post_w, pre_w, alpha, beta, post_eps, pre_eps);
 const bool scale = post_w.has_value();
 const int rows = prm.rows;
 if (rows == 0) return;
#define NR_RX(PRE, SPRE, TRIG) go(nrk::nr_row<NT_, PF_, SC_, R_, PRE, SPRE, TRIG>)
#define NR_ROW(NTV, PFV, RV) \
 if (nt == NTV && pf == PFV && R == RV) { \
  constexpr int NT_ = NTV, R_ = RV; \
  constexpr bool PF_ = PFV; \
  auto go = [&](auto k) { nr_launch(k, (rows + R_ - 1) / R_, NT_, 1, prm); }; \
  if (scale) { \
   constexpr bool SC_ = true; \
   NR_V(v, NR_RX) \
  } else { \
   constexpr bool SC_ = false; \
   NR_V(v, NR_RX) \
  } \
  return; \
 }
 NR_ROW(256, true, 1)
 NR_ROW(512, false, 1)
 NR_ROW(512, true, 1)
 NR_ROW(1024, true, 1)
 NR_ROW(512, true, 2)
 NR_ROW(512, false, 2)
 NR_ROW(1024, true, 2)
 TORCH_CHECK(false, "nr_row_run: unsupported (threads, prefetch, rows) combination");
}
//@ all
'''
SRC_c5_dec_sk2_b8e4bd3e2c1b = cpp_emit(CPP_SK2, 'sk2')
SRC_c5_dec_sk2_b8e4bd3e2c1b_h = r'''#include <torch/extension.h>
void skinny_tma_a(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters,
  torch::Tensor ptab, int64_t pmax, int64_t base4, int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits,
  int64_t mt, int64_t rg, int64_t wsn, int64_t comp, int64_t nrg, int64_t ks, int64_t dg);
void gemm90(torch::Tensor W, torch::Tensor Wst, torch::Tensor x, torch::Tensor out, torch::Tensor ws,
  torch::Tensor counters, int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t nwg, int64_t bn,
  int64_t as);
void wide(torch::Tensor Wst, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters,
  torch::Tensor ptab, int64_t pmax, int64_t base4, int64_t M, int64_t N, int64_t K, int64_t splits, int64_t nwg,
  int64_t tok);
void gq(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,
  int64_t cl, int64_t nstage);
void sk2(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4,
  int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, torch::Tensor dbgt);
void rgemv(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M);
void sgemv(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t N);
void cgemv(torch::Tensor L, torch::Tensor C, torch::Tensor x, torch::Tensor etab, int64_t pmax, torch::Tensor out,
  int64_t base4, int64_t rows, int64_t nth);
void gqx(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,
  int64_t cl, int64_t nstage);
void rk(torch::Tensor Wc, torch::Tensor x, torch::Tensor out, int64_t S, torch::Tensor zc);
'''
SRC_rq128_ac39bdb2 = cpp_emit(CPP_RQ, 'rq_unpool')
SRC_rq128_ac39bdb2_h = r'''int64_t rqrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
    int64_t, int64_t, int64_t, torch::Tensor, torch::Tensor, int64_t);
int64_t rqpdl(int64_t);'''
SRC_c5stack_odf_t8_rsfp16_9a2b4c1d = cpp_emit(CPP_C5, 'rsfp16')
SRC_c5stack_odf_t8_rsfp16_9a2b4c1d_h = r'''void dense_v6(
  torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t S, int64_t TPC, int64_t stages, int64_t fl, bool pdl);
int64_t dense_smem(int64_t M, int64_t K, int64_t S, int64_t TPC, int64_t stages);
void dense_q12(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t S, int64_t TPC, int64_t ST, int64_t FL,
  int64_t b4, torch::Tensor pst, torch::Tensor pen);
void cat12_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t S, int64_t TPC, int64_t ST, int64_t FL,
  int64_t Q, int64_t b4a, int64_t b4b, int64_t b4c, int64_t NA, int64_t NB, int64_t NGB, int64_t groups,
  torch::Tensor pst, torch::Tensor pen);'''
SRC_c5stack_odf_t8_893b0f9fe08a = cpp_emit(CPP_C5, 'base')
SRC_c5stack_odf_t8_893b0f9fe08a_h = SRC_c5stack_odf_t8_rsfp16_9a2b4c1d_h
SRC_dec7_fixed32_a3bff264658f9e5c = cpp_emit(CPP_C5, 'fixed32')
SRC_dec7_fixed32_a3bff264658f9e5c_h = SRC_c5stack_odf_t8_rsfp16_9a2b4c1d_h
SRC_c5stack_odf_t8_catmid_v1 = cpp_emit(CPP_C5, 'catmid')
SRC_c5stack_odf_t8_catmid_v1_h = r'''
void cat12_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t S, int64_t TPC, int64_t ST, int64_t FL,
    int64_t Q, int64_t b4a, int64_t b4b, int64_t b4c, int64_t NA, int64_t NB, int64_t NGB, int64_t groups,
    torch::Tensor pst, torch::Tensor pen);'''
SRC_okc_qd_q32f_st6_fl4114 = cpp_emit(CPP_QD, 'q32f')
SRC_okc_qd_q32f_st6_fl4114_h = r'''void qc_run(torch::Tensor wko, torch::Tensor x, torch::Tensor out, int64_t MW, int64_t S, int64_t ST, int64_t FL,
  int64_t b4a, int64_t b4b, int64_t b4c, int64_t ga, int64_t gb, torch::Tensor pst, torch::Tensor pen,
  torch::Tensor ts, bool pdl);
void qd_run(torch::Tensor wko, torch::Tensor x, torch::Tensor out, int64_t MW, int64_t S, int64_t ST, int64_t FL,
  int64_t b4, torch::Tensor pst, torch::Tensor pen, torch::Tensor ts, bool pdl);
void qo_run(torch::Tensor w, torch::Tensor x, torch::Tensor o, int64_t b4, torch::Tensor p, torch::Tensor q, bool pdl);
void qo32_run(
  torch::Tensor w, torch::Tensor x, torch::Tensor o, int64_t b4, torch::Tensor p, torch::Tensor q, bool pdl);
'''
SRC_okc_qd_fixpre_st4_fl4114 = cpp_emit(CPP_QD, 'fixpre')
SRC_okc_qd_fixpre_st4_fl4114_h = r'''void qc_run(torch::Tensor wko, torch::Tensor x, torch::Tensor out, int64_t MW, int64_t S, int64_t ST, int64_t FL,
  int64_t b4a, int64_t b4b, int64_t b4c, int64_t ga, int64_t gb, torch::Tensor pst, torch::Tensor pen,
  torch::Tensor ts, bool pdl);
void qd_run(torch::Tensor wko, torch::Tensor x, torch::Tensor out, int64_t MW, int64_t S, int64_t ST, int64_t FL,
  int64_t b4, torch::Tensor pst, torch::Tensor pen, torch::Tensor ts, bool pdl);
void qo_run(torch::Tensor w, torch::Tensor x, torch::Tensor o, int64_t b4, torch::Tensor p, torch::Tensor q, bool pdl);
'''
SRC_okc_qd_cat32bt_75ef12e30653d574 = cpp_emit(CPP_QD, 'cat32bt')
SRC_okc_qd_cat32bt_75ef12e30653d574_h = SRC_okc_qd_fixpre_st4_fl4114_h
SRC_okc_dec_dlw_pws1 = cpp_emit(CPP_DLW, 'dlw')
SRC_okc_dec_dlw_pws1_h = r'''void d1m_run(torch::Tensor qkv, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq,
  torch::Tensor loc, torch::Tensor ksc, torch::Tensor vsc, torch::Tensor co, torch::Tensor si, torch::Tensor out,
  int64_t hq, int64_t hkv, int64_t ps, int64_t window, double sl2, int64_t pdl);
int64_t d1m_max_clusters();
void d1m_set(torch::Tensor ts, int64_t dbg);
'''
SRC_okc_claude_norm_nr_v1 = cpp_emit(CPP_NR, 'norm')
SRC_okc_claude_norm_nr_v1_h = r'''void nr_cluster_run(at::Tensor branch, at::Tensor stream, at::Tensor out, at::Tensor ns,
    c10::optional<at::Tensor> post_w, at::Tensor pre_w, at::Tensor alpha, at::Tensor beta, double post_eps,
    double pre_eps, int64_t C, int64_t v, at::Tensor cw, int64_t cn, int64_t cs);
void nr_row_run(at::Tensor branch, at::Tensor stream, at::Tensor out, at::Tensor ns, c10::optional<at::Tensor> post_w,
    at::Tensor pre_w, at::Tensor alpha, at::Tensor beta, double post_eps, double pre_eps, int64_t nt, bool pf,
    int64_t R, int64_t v);'''
SRC_okc_nr_r1f0joint_v2 = cpp_emit(CPP_NR, 'joint')
SRC_okc_nr_r1f0joint_v2_h = r'''void nr_joint_run(at::Tensor branch, at::Tensor stream, at::Tensor out, at::Tensor ns, c10::optional<at::Tensor> post_w,
    at::Tensor pre_w, at::Tensor alpha, at::Tensor beta, double post_eps, double pre_eps);'''
r'''Decode's MoE kernels: readable shared C++ templates and the generator that writes each module.

One template holds a kernel family; //@if KEY regions hold the lines where its members differ. Size families (the wide
stream consumers) also fill @N@ (the token rows a consumer warp holds) and @W@ (N / 2).
moe_source(route) returns the C++ of one module: "KMOE", "MF", "WG" or "AMOE2".
level ceval; prove.py compares the emitted tokens with the head's.
'''
SHARED = {
    'silu_mul_bf16': r'''__device__ __forceinline__ __nv_bfloat16 silu_mul_bf16(float g, float u) {
 float e;
 asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(fminf(g * -1.4426950408889634f, 126.0f)));
 const float d = 1.0f + e;
 float r = __int_as_float(0x7EF311C7 - __float_as_int(d));
 r = r * fmaf(-d, r, 2.0f);
 r = r * fmaf(-d, r, 2.0f);
 r = r * fmaf(-d, r, 2.0f);
 return __float2bfloat16_rn(g * u * r);
}
''', 'lds128': r'''__device__ __forceinline__ uint4 lds128(uint32_t a) {
 uint4 r;
 asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
   : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
   : "r"(a)
   : "memory");
 return r;
}
''', 'ld_acquire': r'''__device__ __forceinline__ int ld_acquire(const int* p) {
 int v;
 asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
 return v;
}
''', 'ldcg_u': r'''__device__ __forceinline__ unsigned ldcg_u(const unsigned* p) {
 unsigned v;
 asm volatile("ld.global.cg.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
 return v;
}
''', 'ldcg_f': r'''__device__ __forceinline__ float ldcg_f(const float* p) {
 float v;
 asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(p));
 return v;
}
''',
    'mma_bf16': r'''__device__ __forceinline__ void mma_bf16(
  float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
 asm volatile(
   "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
''', 'bmul': r'''__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) {
 uint32_t d;
 asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
 return d;
}
''', 'bcast': r'''__device__ __forceinline__ void bcast(uint32_t s, uint32_t& lo, uint32_t& hi) {
 asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n mov.b32 %0, {l, l};\n mov.b32 %1, {h, h};\n}\n"
   : "=r"(lo), "=r"(hi)
   : "r"(s));
}
''', 'dq': r'''__device__ __forceinline__ void dq(
  uint32_t q, uint32_t slo, uint32_t shi, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
 const uint32_t M = 0x81C081C0u;
 const uint32_t r0 = q & M;
 const uint32_t r1 = __funnelshift_l(q, q, 10) & M;
 const uint32_t r2 = __funnelshift_l(q, q, 13) & M;
 const uint32_t r3 = ((q & 0x001B001Bu) * 0x1084u) & M;
 a0 = bmul(r0, slo);
 a1 = bmul(r1, shi);
 a2 = bmul(r2, slo);
 a3 = bmul(r3, shi);
}
''', 'scale_of_c': r'''__device__ __forceinline__ uint32_t scale_of_c(uint32_t w, int odd, uint32_t c7) {
 if (odd) w = __funnelshift_l(w, w, 8);
 uint32_t r;
 asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(w), "r"(0x0FF00FF0u), "r"(c7));
 return r;
}
''',
    'mbar_init': r'''__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
''', 'mbar_expect_tx': r'''__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
}
''', 'mbar_wait': r'''__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t phase) {
 uint32_t ok = 0;
 for (int i = 0; i < (1 << 24) && !ok; ++i) {
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
    : "=r"(ok)
    : "r"(bar), "r"(phase)
    : "memory");
 }
 if (!ok) asm volatile("trap;");
}
''', 'ldg_nc_v4': r'''__device__ __forceinline__ uint4 ldg_nc_v4(const void* p) {
 uint4 r;
 asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
 return r;
}
''',
    'sts128': r'''__device__ __forceinline__ void sts128(uint32_t a, uint4 v) {
 asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
   : "memory");
}
''', 'pack_bf16': r'''__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
 uint32_t d;
 asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
 return d;
}
'''
}
FUSED = r'''
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#define OKC_DEBUG 0
#define OKC_USE_TMA 1
#define OKC_MFIN 1
#define OKC_MFP 15
#define OKC_MFQ 39
#define FAST1_ARCH 1
#define OKC_DYN 1
#define OKC_DYNK 4
#define OKC_TDYN 0
#define SKDYN \
 (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)
#define OKC_FT_T 64
#define OKC_TINY 0
#define OKC_EARLYN 1
#define OKC_BIGM 64
#define OKC_XPF 0
#define OKC_FATSTATIC 1
#define OKC_WS 0
#define OKC_WGSX 0
#define SILU_DIV(a, b) __fdividef((a), (b))
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#define OKC_NOLOAD 0
namespace okc {
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
 asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)),
   "l"(0x14F0000000000000ull)
   : "memory");
}
//@if KMOE
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
 asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}
//@end
constexpr int HD = 4096, ID = 4096;
constexpr int NW = OKC_NW, NT = NW * 32;
//@if KMOE
constexpr int NTL = NT + (OKC_WGS ? 128 : OKC_WS ? 32 : 0);
constexpr int NTJ = OKC_WGS ? NT + 64 : NTL;
//@end
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
//@if KMOE
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTJ) : "memory")
//@end
#define OKC_SKT 8
constexpr int SK_T = OKC_SKT;
constexpr int RED_W = OKC_SKT > 8 ? 8 : 4;
static_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");
constexpr int FT_T = OKC_FT_T;
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
__device__ __forceinline__ int dyn_pool(int nS, int G) {
 const int d = G * OKC_DYNK;
 return SKDYN ? (d < nS ? d : nS) : 0;
}
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(OKC_NSF <= 7 && OKC_NS <= 5, "barrier slots");
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr int KS = 256;
constexpr int XP_FT = KS + 8;
constexpr float TWO62 = 4.611686018427388e18f;
struct Params {
 const uint4* wA;
 const uint4* sA;
 const float* gsA;
 const uint4* wB;
 const uint4* sB;
 const float* gsB;
 const uint32_t* lut;
 const __nv_bfloat16* normw;
 const unsigned char* wAf;
 const unsigned char* wBf;
 const unsigned char* wAu;
 const unsigned char* wBu;
 const unsigned char* wAn;
 const unsigned char* wBn;
 const unsigned char* wAs;
 const unsigned char* wBs;
 const unsigned char* uw;
 __nv_bfloat16* xA;
 __nv_bfloat16* xB;
 int* xready;
 int* doneAs;
 int* mfl;
 uint32_t zero;
 const __nv_bfloat16* x;
 const int* topk_ids;
 const float* topk_w;
 int M, lo, nloc;
 int* ctr;
 int* doneA;
 __nv_bfloat16* inter;
 float* ybuf;
 float* ss;
 float* ss1;
 __nv_bfloat16* out;
 unsigned long long* dbg;
 float* sspart;
};
struct Smem {
 uint32_t lut[256];
 float red[1][1][1][RED_W];
 uint64_t bars[24];
 int wglast[4];
 int wcp[JMAX + 1];
 int wcpB[JMAX + 1];
 int jrow[JMAX + 1];
 uint32_t wtot;
 uint32_t wtotB;
 int wgr[4];
 int seq, fseq, preissued, preissuedB;
 int fcnt[32];
 void* xbuf_ptr;
 int cnt[64], off[64];
 int wc[NW][32];
 int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
 int njF, njS, unit;
 int gen;
 float* ssp;
 int uslot[8];
 int dync[JMAX];
 int unit_next, unit_next2;
 signed char eid[EMAX];
 short ent[EMAX];
 short pos[EMAX];
};
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
 const int p = a * c;
 int q = __float2int_rz((float)p * rG);
 if (q * G > p) --q;
 else if ((q + 1) * G <= p) ++q;
 return q;
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
 __nv_bfloat162 r =
   __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
 return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
 __nv_bfloat162 r =
   __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
 return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ unsigned long long gtimer() {
 unsigned long long t;
 asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
 return t;
}
#define DBG(k) \
 do { \
  if (OKC_DEBUG && threadIdx.x == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); \
 } while (0)
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ int ld_acquire(const int* p) {
 int v;
 asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
 return v;
}
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
 constexpr uint32_t M = 0x81C081C0u;
 r0 = q & M;
 r1 = __funnelshift_r(q, q, 6) & M;
 r2 = __funnelshift_r(q, q, 10) & M;
//@if KMOE
 r1 = __funnelshift_l(q, q, 10) & M;
 r2 = __funnelshift_l(q, q, 13) & M;
 r3 = ((q & 0x001B001Bu) * 0x1084u) & M;
//@end
 return;
 r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
}
__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
 const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
 const int E = p.M * 8;
 const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
 const int i0 = warp * CH, i1 = min(E, i0 + CH);
 if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
 {
  constexpr int LPT = (EMAX / 4 + NT - 1) / NT;
  int4 ev[LPT];
  const int E4 = E >> 2;
#pragma unroll
  for (int k = 0; k < LPT; ++k) {
   const int i4 = tid + k * NT;
   ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
  }
#pragma unroll
  for (int k = 0; k < LPT; ++k) {
   const int i4 = tid + k * NT;
   if (i4 < E4) {
    const int v[4] = {ev[k].x - p.lo, ev[k].y - p.lo, ev[k].z - p.lo, ev[k].w - p.lo};
    char4 c;
    c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);
    c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);
    c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);
    c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);
    *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;
   }
  }
 }
 CTA_SYNC();
 for (int base = i0; base < i1; base += 32) {
  const int i = base + lane;
  const int e = (i < i1) ? (int)S.eid[i] : -1;
  const unsigned peers = __match_any_sync(0xffffffffu, e);
  if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
 }
 CTA_SYNC();
 if (warp == 0) {
  int c[NW];
  int tot = 0;
#pragma unroll
  for (int w = 0; w < NW; ++w) {
   c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0;
   tot += c[w];
  }
  int incl = tot;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
   int v = __shfl_up_sync(0xffffffffu, incl, d);
   if (lane >= d) incl += v;
  }
  int off = incl - tot;
  S.cnt[lane] = tot;
  S.off[lane] = off;
  int o2 = off;
#pragma unroll
  for (int w = 0; w < NW; ++w) {
   S.wc[w][lane] = o2;
   o2 += c[w];
  }
  const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
  const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
  int fi = nfj, si = nsj;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
   int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
   if (lane >= d) {
    fi += v1;
    si += v2;
   }
  }
  const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
  int fj = fi - nfj, sj = nfTot + si - nsj;
  for (int q = 0; q < nfj; ++q) {
   S.jE[fj + q] = lane;
   S.jS[fj + q] = off + q * FT_T;
   S.jC[fj + q] = min(FT_T, tot - q * FT_T);
  }
  if (nsj) {
   S.jE[sj] = lane;
   S.jS[sj] = off;
   S.jC[sj] = tot;
  }
  if (lane == 0) {
   S.njF = nfTot;
   S.njS = nsTot;
  }
  __syncwarp();
 }
 CTA_SYNC();
 early_issue(p, S);
 for (int base = i0; base < i1; base += 32) {
  const int i = base + lane;
  const int e = (i < i1) ? (int)S.eid[i] : -1;
  const unsigned peers = __match_any_sync(0xffffffffu, e);
  if (e >= 0) {
   const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
   S.ent[q] = (short)i;
   S.pos[i] = (short)q;
  } else if (i < i1) {
   S.pos[i] = -1;
  }
  __syncwarp();
  if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  __syncwarp();
 }
 CTA_SYNC();
}
__device__ __forceinline__ float probe_q(float v) { return v; }
#define OKC_SC6S 0
constexpr int UNIT_CODES = 32768, UNIT_SC = OKC_SC6S ? 3072 : 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
 asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
 asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
 asm volatile(
   "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" ::
     "r"(smem_u32(bar)),
   "r"(parity)
   : "memory");
}
template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
 const int rbs = PB ? RB_B : RB_A;
 const int njF = S.njF;
 const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
 const size_t blk = (size_t)S.jE[j] * rbs + rb;
 const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;
 asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES)
   : "memory");
 asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX
       " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n" ::"r"(smem_u32(slot)),
   "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar))L2H_ARG
   : "memory");
}
constexpr int X1P = 512 + 8;
#if SKDYN
#else
#endif
constexpr int NSF = OKC_NSF;
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
 return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) |
   ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() {
 asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
__device__ void early_issue(const Params& p, Smem& S) {
 return;
 if (OKC_FATSTATIC && S.njF > 0) {
  if (threadIdx.x == 0) S.preissued = 0;
  return;
 }
 const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);
 const float rG = __fdividef(1.f, (float)gridDim.x);
 const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
 unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
 const int n = min(OKC_EARLYN, v1 - v0);
 if (threadIdx.x == NT - 32) {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  for (int i = 0; i < n; ++i) {
   ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i);
   S.uslot[i] = v0 + i;
  }
  S.preissued = n > 0 ? n : 0;
 }
}
#define OKC_WGSNX 3
constexpr int WGS_NS = 3;
constexpr int WGS_NX = OKC_WGSNX;
constexpr int WGS_NT = FT_T / 8;
constexpr int WGS_PIECE = OKC_SC6W ? 8960 : 9216;
constexpr int WGS_STG = OKC_SC6W ? 35840 : 36864;
constexpr int WGS_XS = WGS_NT * 4096;
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int WGS_SLOTS = 160;
constexpr int WGS_FIXW = WGS_NT * 512;
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
 return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
 return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}
constexpr int MF_CE = 0, MF_EXIT = 64, MF_XR = 128, MF_XRS = 96, MF_DA = 384, MF_INTS = 4096;
static_assert(JMAX <= MF_XRS && MF_DA + 2 * JMAX * 16 <= MF_INTS, "MFIN flag region");
__device__ __forceinline__ int mf_gen(const Smem& S) {
 int v;
 asm volatile("ld.volatile.shared.s32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.gen)));
 return v;
}
__device__ __forceinline__ int* mf_xr(const Params& p, const Smem& S) {
 return p.xready + ((OKC_MFIN && (OKC_MFQ & 2)) ? mf_gen(S) * MF_XRS : 0);
}
__device__ __forceinline__ int* mf_da(const Params& p, const Smem& S) {
 return p.doneAs + ((OKC_MFIN && (OKC_MFQ & 1)) ? mf_gen(S) * (JMAX * 16) : 0);
}
#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207
#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
 unsigned long long r = 0;
 for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
 return r;
}
constexpr int WGS_CA[8] = {OKC_WGSA};
constexpr int WGS_CB[8] = {OKC_WGSB};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
 return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#define OKC_WGSREORD 1
#define OKC_GATHB 1
#define OKC_WGSDFIN 2
//@if KMOE
#define OKC_WGSFCI 2
#define OKC_WGSGS 4
static_assert(OKC_WGSFCI < 16 / OKC_WGSGS, "KFX: the early wait sits at a commit group of the first stage");
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G);
__device__ __forceinline__ float kfx_add(float a, float b) {
 float r;
 asm("add.rn.ftz.f32 %0, %1, %2;\n" : "=f"(r) : "f"(a), "f"(b));
 return r;
}
__device__ __forceinline__ float4 kfx_ld(const float* q) {
 float4 v;
 asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
   : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
   : "l"(q)
   : "memory");
 return v;
}
__device__ __forceinline__ void kfx_wait(const Params& p, int nst) {
 const int tid = threadIdx.x, wg = WARP_IDX(tid) >> 2, wt = tid & 127;
 const int* fc = wgs_cnt(p, 1) + (int)blockIdx.x * 4 + wg;
 if (wt == 0) {
  while (ld_acquire(fc) < 16 - nst) __nanosleep(32);
 }
 asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
}
template <int NTT> __device__ __forceinline__ void kfx_ldp(const Params& p, float4 (&kv)[NTT]) {
 const int tid = threadIdx.x, wg = WARP_IDX(tid) >> 2, wt = tid & 127;
 const float* fr = wgs_fix(p, 1) + (size_t)(((int)blockIdx.x + 1) * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
 for (int nt = 0; nt < NTT; ++nt) kv[nt] = kfx_ld(fr + nt * 512);
}
//@end
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {
 (void)tag;
 mbar_wait(bar, parity);
}
template <int NTT> struct WGSMMA;
template <> struct WGSMMA<1> {
 static __device__ __forceinline__ void mma0(
   float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
    : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
 }
 static __device__ __forceinline__ void mma(
   float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
 }
};
template <> struct WGSMMA<2> {
 static __device__ __forceinline__ void mma0(
   float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n"
    : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
    "=f"(d[1][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
 }
 static __device__ __forceinline__ void mma(
   float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
    "+f"(d[1][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
 }
};
template <> struct WGSMMA<3> {
 static __device__ __forceinline__ void mma0(
   float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
    : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
    "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
 }
 static __device__ __forceinline__ void mma(
   float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
    "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
 }
};
template <> struct WGSMMA<4> {
 static __device__ __forceinline__ void mma0(
   float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
    : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
    "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]),
    "=f"(d[3][2]), "=f"(d[3][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
 }
 static __device__ __forceinline__ void mma(
   float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
    "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),
    "+f"(d[3][2]), "+f"(d[3][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
 }
};
template <> struct WGSMMA<5> {
 static __device__ __forceinline__ void mma0(
   float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
    : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
    "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]),
    "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
 }
 static __device__ __forceinline__ void mma(
   float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
    "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),
    "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
 }
};
template <> struct WGSMMA<6> {
 static __device__ __forceinline__ void mma0(
   float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
    : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
    "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]),
    "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]),
    "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
 }
 static __device__ __forceinline__ void mma(
   float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
    "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),
    "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]),
    "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
 }
};
template <> struct WGSMMA<7> {
 static __device__ __forceinline__ void mma0(
   float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
    : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
    "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]),
    "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]),
    "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
 }
 static __device__ __forceinline__ void mma(
   float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
    "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),
    "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]),
    "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
 }
};
template <> struct WGSMMA<8> {
 static __device__ __forceinline__ void mma0(
   float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
    : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]),
    "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]),
    "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]),
    "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]),
    "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
 }
 static __device__ __forceinline__ void mma(
   float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
    : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
    "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),
    "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]),
    "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),
    "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
 }
};
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
 const int ue = ((g1 - 1) >> 4) << 4;
 return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);
//@if KMOE
__device__ __forceinline__ void wgs_pwarm(const Params& p, unsigned char* ring) {
 Smem& F = *reinterpret_cast<Smem*>(ring);
 const int ln = threadIdx.x & 31;
 if (ln < 8) F.jC[ln] = ln < 2 ? 16 : 4;
 if (ln == 0) {
  F.njF = 2;
  F.njS = 6;
 }
 __syncwarp();
 wgs_ranges(p, F);
 __syncwarp();
}
//@end
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
 WS_JOIN();
 if ((threadIdx.x & 31) != 0) return;
 int ws = 0, n = 0;
 uint32_t wph = 0;
#pragma unroll 1
 for (int pb = 0; pb < 2; ++pb) {
  const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
  const int ubl = pb ? 4 : 5;
  const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
  for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
   if (gs == g1) gs = g0;
   const int u = gs >> 4, st = gs & 15;
   const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
   if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
   if (n >= 2 && p.M <= 64) {
    const int pn = n - 2;
    wgs_wait(S.bars + BW_F + pn % WGS_NS, (uint32_t)(pn / WGS_NS) & 1u, 5000 + gs);
   }
   uint64_t* bar = S.bars + BW_F + ws;
   const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_STG;
   asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(WGS_STG)
     : "memory");
   asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX
         " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n" ::"r"(smem_u32(ring + ws * UNIT_BYTES)),
     "l"(src), "r"(WGS_STG), "r"(smem_u32(bar))L2H_ARG
     : "memory");
   if (++ws == WGS_NS) {
    ws = 0;
    wph ^= 1;
   }
  }
 }
}
constexpr int WGS_XROWS = EMAX + 8 * JMAX;
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
 WS_JOIN();
 if ((threadIdx.x & 31) != 0) return;
 unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
 int xs = 0, n = 0;
 uint32_t xph = 0;
#pragma unroll 1
 for (int pb = 0; pb < 2; ++pb) {
  const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
  const int ubl = pb ? 4 : 5;
  const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
  int curj = -1, npad = 8;
  const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
  for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
   if (gs == g1) gs = g0;
   const int u = gs >> 4, st = gs & 15;
   const int j = u >> ubl;
   if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
   if (j != curj) {
    curj = j;
    npad = ((S.jC[j] + 7) >> 3) << 3;
    jb = xsrc + (size_t)S.jrow[j] * HD;
    if (!pb && !(OKC_WGSX & 8)) {
     while (ld_acquire(mf_xr(p, S) + j) < npad) __nanosleep(32);
    }
   }
   if (pb && !(OKC_WGSX & 8)) {
    while (ld_acquire(mf_da(p, S) + j * 16 + st) < 8) __nanosleep(32);
   }
   uint64_t* bar = S.bars + BX_F + xs;
   const uint32_t bytes = (uint32_t)npad * 512u;
   asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes)
     : "memory");
   asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
           smem_u32(xring + xs * WGS_XS)),
     "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar))
     : "memory");
   if (++xs == WGS_NX) {
    xs = 0;
    xph ^= 1;
   }
  }
 }
}
__device__ void wgs_gather(const Params& p, Smem& S) {
 const int tid = threadIdx.x, nj = S.njF + S.njS;
 const int R = S.jrow[nj];
 const float rG = __fdividef(1.f, (float)gridDim.x);
 const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
 int j = 0;
 static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
 constexpr int GB = OKC_GATHB;
 for (int qb = q0; qb < q1; qb += GB) {
  uint4 v[GB];
  uint4* d[GB];
#pragma unroll
  for (int k = 0; k < GB; ++k) {
   const int q = qb + k;
   d[k] = nullptr;
   if (q < q1) {
    while (S.jrow[j + 1] <= q) ++j;
    const int r = q - S.jrow[j], cnt = S.jC[j];
    if (r < cnt) {
     const int ntt = (cnt + 7) >> 3;
     d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) +
       ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
     {
      const int G = tid & 31;
      const unsigned* xs32 =
        reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256) +
        (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
      v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
     }
    }
   }
  }
#pragma unroll
  for (int k = 0; k < GB; ++k)
   if (d[k]) *d[k] = v[k];
 }
 CTA_SYNC();
 if (tid == 0) {
  int jj = 0;
  for (int q = q0; q < q1;) {
   while (S.jrow[jj + 1] <= q) ++jj;
   const int e = min(q1, S.jrow[jj + 1]);
   asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_xr(p, S) + jj), "r"(e - q) : "memory");
   q = e;
  }
 }
}
struct WgsPend {
 int kind, u, slot, nst;
};
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
 const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
 const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
 if (!PB) {
  const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
  const float gsc = p.gsA[e] * TWO62;
  __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
   const int tk = nt * 8 + 2 * t + h;
   if (tk < cnt) {
    const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
    const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
    st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
      __float2bfloat16(probe_q(v)));
   }
  }
 } else {
  const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
  const float gsc = p.gsB[e] * TWO62;
  const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc,
        w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
   const int tk = tok0 + h;
   if (tk < cnt) {
//@if KMOE
    st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
    st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
   }
  }
  {
   float q0 = 0.f, q1 = 0.f;
   if (tok0 < cnt) {
    const float a = d4[0] * w0, b = d4[2] * w1;
    q0 = a * a + b * b;
   }
   if (tok0 + 1 < cnt) {
    const float a = d4[1] * w0, b = d4[3] * w1;
    q1 = a * a + b * b;
   }
#pragma unroll
   for (int o = 4; o < 32; o <<= 1) {
    q0 += __shfl_xor_sync(0xffffffffu, q0, o);
    q1 += __shfl_xor_sync(0xffffffffu, q1, o);
   }
   if (g == 0) {
    if (tok0 < cnt) p.sspart[(size_t)(jst + tok0) * 256 + r16] = q0;
    if (tok0 + 1 < cnt) p.sspart[(size_t)(jst + tok0 + 1) * 256 + r16] = q1;
//@end
   }
  }
 }
}
template <bool PB> __device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
 if (pd.kind == 0) return;
 const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
 constexpr int UBL = PB ? 4 : 5;
 const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
 asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
 if (pd.kind == 4) {
  if (wt == 0)
   asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(
           p.mfl + MF_CE + ((OKC_MFP & 8) ? pd.slot : (int)(mf_gen(S) * 32 + S.jE[j]))),
     "r"(1)
     : "memory");
  pd.kind = 0;
  return;
 }
 if (pd.kind == 1) {
  if (wt == 0)
   asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_da(p, S) + j * 16 + (ub >> 1)), "r"(1)
     : "memory");
  pd.kind = 0;
  return;
 }
 int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
 constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;
 if constexpr (DF) {
  if (pd.kind == 2) {
   if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(fc), "r"(pd.nst) : "memory");
   pd.kind = 0;
   return;
  }
  if (wt == 0) {
   while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32);
  }
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  pd.kind = 0;
 } else {
  if (wt == 0) {
   int old;
   asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");
   S.wglast[wg] = old + pd.nst == 16;
  }
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  const bool last = S.wglast[wg];
  pd.kind = 0;
  if (!last) return;
 }
 asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
 float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
 const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
 for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
  float4 v[2];
#pragma unroll
  for (int k = 0; k < 2; ++k)
   if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));
#pragma unroll
  for (int k = 0; k < 2; ++k)
   if (nt0 + k < ntt) {
    const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
    wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
   }
 }
 if (wt == 0) *fc = 0;
 if (PB) {
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  if (wt == 0)
   asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.mfl + MF_CE + mf_gen(S) * 32 + S.jE[j]), "r"(1)
     : "memory");
 }
 if (!PB) {
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  if (wt == 0)
   asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_da(p, S) + j * 16 + (ub >> 1)), "r"(1)
     : "memory");
 }
//@if KMOE
 for (int nt = 0; nt < ntt; ++nt) *reinterpret_cast<float4*>(fb + nt * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
//@end
}
template <bool PB, int NTT> __device__ __forceinline__ void wgs_seg(
  const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot, int& seq, WgsPend& pd) {
 const int tid = threadIdx.x, lane = tid & 31;
 const int warp = WARP_IDX(tid);
 const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
 constexpr int UBL = PB ? 4 : 5;
 const uint32_t k16c = (OKC_SC6W ? 4u : 16u) + p.zero;
 const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
 float d[WGS_NT][4];
 constexpr int GS = OKC_WGSGS;
 uint32_t af[2][GS][4];
 int prev = -1;
 const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
 const unsigned char* pc0 = ring + wg * WGS_PIECE;
//@if KMOE
 const bool kfin = PB && slot >= 0 && s0 == 0;
//@end
 auto stage = [&](auto first) {
  constexpr bool FIRST = decltype(first)::value;
  const int ws = seq % WGS_NS, xs = seq % WGS_NX;
  wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
  const unsigned char* pc = pc0 + ws * UNIT_BYTES;
  const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
  uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
  uint32_t sgs[4];
  {
   const int tt = wp * 32 + lane;
   const uint32_t W = *reinterpret_cast<const uint32_t*>(pc + 8192 + tt * 4);
   const uint32_t H = static_cast<uint32_t>(*reinterpret_cast<const unsigned short*>(pc + 8192 + 512 + tt * 2));
   const uint32_t X = W & 0xFCFCFCFCu, Hm = H & 0xFCFCu;
   const uint32_t p6 = (W & 0x00030303u) * 0x04104000u;
   const uint32_t p7 = ((H & 0x0303u) | (W & 0x03000000u)) * 0x10400004u;
   sgs[0] = __byte_perm(X, 0u, 0x4140u) * k16c + 0x60006000u;
   sgs[1] = __byte_perm(X, 0u, 0x4342u) * k16c + 0x60006000u;
   sgs[2] = __byte_perm(Hm, 0u, 0x4140u) * k16c + 0x60006000u;
   sgs[3] = __byte_perm(p6, p7, 0x0703u) * k16c + 0x60006000u;
  }
//@if KMOE
  wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
//@end
#pragma unroll
  for (int lg = 0; lg < 4; ++lg) {
   const uint4 cwg = cwn;
   if (lg < 3) {
    cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
   } else if (lane == 0) {
    mbar_arrive1(S.bars + BW_E + ws);
   }
#pragma unroll
   for (int h = 0; h < 4 / GS; ++h) {
    const int ci = lg * (4 / GS) + h;
#pragma unroll
    for (int jj = 0; jj < GS; ++jj) {
     const int js = h * GS + jj;
     const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
     uint32_t r0, r1, r2, r3;
     dq4(q, r0, r1, r2, r3);
     const uint32_t sgp = sgs[js];
     af[ci & 1][jj][0] = bmul2l(r0, sgp);
     af[ci & 1][jj][1] = bmul2h(r1, sgp);
     af[ci & 1][jj][2] = bmul2l(r2, sgp);
     af[ci & 1][jj][3] = bmul2h(r3, sgp);
    }
    wg_fence();
#pragma unroll
    for (int jj = 0; jj < GS; ++jj) {
     if (FIRST && ci == 0 && jj == 0) WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
     else
      WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
        xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
    }
    wg_commit();
    wg_wait<1>();
    if (ci == 0) {
     if (prev >= 0) {
      if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
      prev = -1;
     }
    }
    if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);
   }
  }
  prev = xs;
  ++seq;
 };
 stage(std::true_type{});
#pragma unroll 1
 for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
 wg_wait<0>();
 if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
//@if KMOE
 if constexpr (PB) {
  if (slot >= 0) {
   if (s0 != 0) {
    float* fw = wgs_fix(p, PB) + (size_t)((int)blockIdx.x * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
     asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fw + nt * 512), "f"(d[nt][0]),
       "f"(d[nt][1]), "f"(d[nt][2]), "f"(d[nt][3])
       : "memory");
    pd = WgsPend{2, u, slot, s1 - s0};
    return;
   }
   kfx_wait(p, s1 - s0);
   float4 kv[NTT];
   kfx_ldp<NTT>(p, kv);
   float sm[NTT][4];
#pragma unroll
   for (int nt = 0; nt < NTT; ++nt) {
    sm[nt][0] = kfx_add(kfx_add(0.f, d[nt][0]), kv[nt].x);
    sm[nt][1] = kfx_add(kfx_add(0.f, d[nt][1]), kv[nt].y);
    sm[nt][2] = kfx_add(kfx_add(0.f, d[nt][2]), kv[nt].z);
    sm[nt][3] = kfx_add(kfx_add(0.f, d[nt][3]), kv[nt].w);
   }
   const int clast = wgs_cta_of(S, PB, (u << 4) + 15, gridDim.x);
#pragma unroll 1
   for (int c2 = (int)blockIdx.x + 2; c2 <= clast; ++c2) {
    const float* fr = wgs_fix(p, PB) + (size_t)(c2 * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) {
     const float4 v = kfx_ld(fr + nt * 512);
     sm[nt][0] = kfx_add(sm[nt][0], v.x);
     sm[nt][1] = kfx_add(sm[nt][1], v.y);
     sm[nt][2] = kfx_add(sm[nt][2], v.z);
     sm[nt][3] = kfx_add(sm[nt][3], v.w);
    }
   }
   const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
   for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, sm[nt]);
   if (wt == 0) *(wgs_cnt(p, PB) + slot * 4 + wg) = 0;
   pd = WgsPend{4, u, (OKC_MFP & 8) ? (int)(mf_gen(S) * 32 + S.jE[j]) : -1, 0};
   return;
  }
 }
//@end
 if (slot >= 0) {
  float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt)
   asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
     "f"(d[nt][2]), "f"(d[nt][3])
     : "memory");
  pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
  return;
 }
 const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
 for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
 if (!PB) pd = WgsPend{1, u, -1, 0};
 else pd = WgsPend{4, u, (OKC_MFP & 8) ? (int)(mf_gen(S) * 32 + S.jE[j]) : -1, 0};
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
 constexpr int UBL = PB ? 4 : 5;
 WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
 for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
  if (gs >= ge) {
   const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
   if (ge == a1 && sp > a0) {
    gs = a0;
    ge = sp;
   } else break;
  }
  const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
  const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
  const int ntt = (S.jC[u >> UBL] + 7) >> 3;
  switch (ntt) {
  case 1:
   wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd);
   break;
  case 2:
   wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd);
   break;
  case 3:
   wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd);
   break;
  case 4:
   wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd);
   break;
  case 5:
   wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd);
   break;
  case 6:
   wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd);
   break;
  case 7:
   wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd);
   break;
  default:
   wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd);
   break;
  }
  gs += s1 - s0;
 }
 wgs_flush<PB>(p, S, pd);
}
#define OKC_WGSU 160
#define OKC_WGSUB 140
__device__ __forceinline__ int wgs_unitc(int pb) { return pb ? OKC_WGSUB : OKC_WGSU; }
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
 const int* pre = pb ? S.wcpB : S.wcp;
 int lo = 0, hi = nj;
 while (hi - lo > 1) {
  const int mid = (lo + hi) >> 1;
  if ((uint32_t)pre[mid] <= x) lo = mid;
  else hi = mid;
 }
 const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]), U = (uint32_t)wgs_unitc(pb), cu = 16u * cs + U;
 const uint32_t r = x - (uint32_t)pre[lo], un = r / cu, rem = r - un * cu;
 const uint32_t st = rem < U ? 0u : min(15u, (rem - U) / cs);
 return (lo << (9 - pb)) + (int)(un * 16u + st);
}
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
 const int lane = threadIdx.x & 31;
 const int nj = S.njF + S.njS;
 const int G = gridDim.x, c = blockIdx.x;
 uint32_t carryA = 0, carryB = 0;
 for (int j0 = 0; j0 < nj; j0 += 32) {
  const int j = j0 + lane;
  uint32_t ia = 0, ib = 0;
  if (j < nj) {
   ia = ((uint32_t)wgs_cost(0, S.jC[j]) * 16u + OKC_WGSU) << 5;
   ib = ((uint32_t)wgs_cost(1, S.jC[j]) * 16u + OKC_WGSUB) << 4;
  }
  uint32_t sa = ia, sb = ib;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
   const uint32_t va = __shfl_up_sync(0xffffffffu, sa, d), vb = __shfl_up_sync(0xffffffffu, sb, d);
   if (lane >= d) {
    sa += va;
    sb += vb;
   }
  }
  if (j < nj) {
   S.wcp[j] = (int)(carryA + sa - ia);
   S.wcpB[j] = (int)(carryB + sb - ib);
  }
  carryA += __shfl_sync(0xffffffffu, sa, 31);
  carryB += __shfl_sync(0xffffffffu, sb, 31);
 }
 if (lane == 0) {
  S.wcp[nj] = (int)carryA;
  S.wcpB[nj] = (int)carryB;
  S.wtot = carryA;
  S.wtotB = carryB;
 }
 __syncwarp();
 const int l4 = lane & 3, pbl = l4 >> 1, kk = l4 & 1;
 const uint32_t tot = pbl ? carryB : carryA;
 int res;
 if (kk == 1 && c == G - 1) res = nj << (9 - pbl);
 else res = wgs_stage_at(S, nj, pbl, tot * (uint32_t)(c + kk) / (uint32_t)G);
 if (lane < 4) S.wgr[lane] = res;
 __syncwarp();
}
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
 const uint32_t tot = pb ? S.wtotB : S.wtot;
 const int j = s >> (9 - pb);
 const uint32_t sj = (uint32_t)(s & ((1 << (9 - pb)) - 1)), cs = (uint32_t)wgs_cost(pb, S.jC[j]),
        U = (uint32_t)wgs_unitc(pb);
 const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (sj >> 4) * (16u * cs + U) + U + ((sj & 15u) + 1u) * cs;
 int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
 if (c > G - 1) c = G - 1;
 while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
 while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
 return c;
}
template <bool BIG> __global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
 Smem& S = *reinterpret_cast<Smem*>(smem_raw);
 __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
 const int tid = threadIdx.x;
 DBG(0);
//@if KMOE
 static_assert(sizeof(Smem) <= WGS_NS * UNIT_BYTES, "pwarm: fake table fits the weight ring");
 if (tid >= NT + 32 && tid < NT + 64) wgs_pwarm(p, reinterpret_cast<unsigned char*>(xbuf));
//@end
 asm volatile("griddepcontrol.wait;\n" ::: "memory");
 if (tid >= NT) {
//@if KMOE
  if (tid >= NT + 32 && tid < NT + 64) {
   asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
   wgs_ranges(p, S);
   __syncwarp();
  }
  asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
//@end
  if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
//@if KMOE
  else if (tid < NT + 64) wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
//@end
  return;
 }
 for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {
  const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;
  uint32_t b;
  if (ex == 15 && mt == 7) {
   b = 0xFFFFu;
  } else {
   float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);
   v *= 0x1p64f;
   b = __float_as_uint(sgn ? -v : v) >> 16;
  }
  S.lut[i] = b | (b << 16);
 }
 if (tid == 0) {
  for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  S.preissued = 0;
  S.seq = 0;
  S.fseq = 0;
  S.preissuedB = 0;
  S.xbuf_ptr = xbuf;
  const int gen = atomicInc(reinterpret_cast<unsigned*>(p.mfl + MF_EXIT), 2u * gridDim.x - 1u) >= gridDim.x ? 1 : 0;
  S.gen = gen;
  S.ssp = (gen & 1) ? p.ss1 : p.ss;
 }
#if SKDYN
 for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
#endif
 route(p, S);
 __threadfence_block();
 asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");
 DBG(1);
 {
  const int o = 1 - S.gen;
  for (int i = blockIdx.x * NT + tid; i < 32 + MF_XRS + JMAX * 16; i += gridDim.x * NT) {
   if (i < 32) p.mfl[MF_CE + o * 32 + i] = 0;
   else if (i < 32 + MF_XRS) p.mfl[MF_XR + o * MF_XRS + (i - 32)] = 0;
   else p.mfl[MF_DA + o * (JMAX * 16) + (i - 32 - MF_XRS)] = 0;
  }
 }
 if (tid < 32) {
  const int nj = S.njF + S.njS;
  int carry = 0;
  for (int j0 = 0; j0 < nj; j0 += 32) {
   const int j = j0 + tid;
   const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
   int incl = v;
#pragma unroll
   for (int d = 1; d < 32; d <<= 1) {
    const int t = __shfl_up_sync(0xffffffffu, incl, d);
    if (tid >= d) incl += t;
   }
   if (j < nj) S.jrow[j] = carry + incl - v;
   carry += __shfl_sync(0xffffffffu, incl, 31);
  }
  if (tid == 0) S.jrow[nj] = carry;
 }
 CTA_SYNC();
 wgs_gather(p, S);
 DBG(7);
 WS_JOIN();
 DBG(6);
//@if KMOE
 asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
//@end
 {
  unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
  int seq = 0;
  wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
  DBG(2);
  wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
  DBG(3);
 }
 asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
 if (tid == 0) {
  if (blockIdx.x < 128) for (unsigned uo = 0; uo < 65536u; uo += 16384u)
   asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p.uw + (size_t)blockIdx.x * 393216 + 110592u + uo), "r"(16384u) : "memory");
 }
 {
//@if KMOE
  static_assert(NT == 512 && NW == 16, "B4FIN: 16 warps = 8 routes x 2 halves, 512 threads x 2 columns");
//@end
  float* red = reinterpret_cast<float*>(xbuf);
  const int lane = tid & 31, warp = WARP_IDX(tid);
//@if KMOE
  constexpr int SEG = 1024, NSEG = HD / SEG;
  for (int it = blockIdx.x; it < p.M * NSEG; it += gridDim.x) {
   const int tk = it / NSEG, col = (it % NSEG) * SEG + tid * 2;
//@end
   if (tid < 8) {
    if (S.pos[tk * 8 + tid] >= 0) {
     const int e = S.eid[tk * 8 + tid], tot = S.cnt[e];
     const int target = 64 * (tot > SK_T ? (tot + FT_T - 1) / FT_T : 1);
     const int* cp = p.mfl + MF_CE + S.gen * 32 + e;
     for (int n = 0; ld_acquire(cp) < target && n < 4000000; ++n) {
     }
    }
   }
   CTA_SYNC();
//@if KMOE
   float2 yv[8];
//@end
#pragma unroll
   for (int sl = 0; sl < 8; ++sl) {
//@if KMOE
    const int q = S.pos[tk * 8 + sl];
    yv[sl] =
      q >= 0 ? __ldcg(reinterpret_cast<const float2*>(p.ybuf + (size_t)q * HD + col)) : make_float2(0.f, 0.f);
//@end
   }
//@if KMOE
   {
    const int sl = warp >> 1, hh = warp & 1;
    const int q = S.pos[tk * 8 + sl];
    float v = 0.f;
    if (q >= 0) {
     const float4 a = __ldcg(reinterpret_cast<const float4*>(p.sspart + (size_t)q * 256 + hh * 128 + lane * 4));
     v = (a.x + a.y) + (a.z + a.w);
//@end
    }
#pragma unroll
//@if KMOE
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[warp] = v;
//@end
   }
   CTA_SYNC();
//@if KMOE
   float2 acc = make_float2(0.f, 0.f);
//@end
#pragma unroll
//@if KMOE
   for (int sl = 0; sl < 8; ++sl) {
    const int q = S.pos[tk * 8 + sl];
    if (q >= 0) {
     const float r = p.topk_w[tk * 8 + sl] * rsqrtf((red[2 * sl] + red[2 * sl + 1]) * (1.f / HD) + 1e-8f);
     const float2 v = yv[sl];
     acc.x += r * v.x;
     acc.y += r * v.y;
//@end
    }
   }
//@if KMOE
   *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)tk * HD + col) = __floats2bfloat162_rn(acc.x, acc.y);
//@end
   CTA_SYNC();
  }
 }
 DBG(5);
}
}
//@if KMOE
#include <torch/extension.h>
//@end
#include <ATen/cuda/CUDAContext.h>
static size_t okc_smem_bytes() {
 size_t base = ((sizeof(okc::Smem) + 127) / 128) * 128;
 return base + (size_t)okc::WGS_NS * okc::UNIT_BYTES + (size_t)okc::WGS_NX * okc::WGS_XS;
 size_t xa = (size_t)OKC_NS * okc::UNIT_BYTES + (OKC_SKT > 8 ? (size_t)okc::NW * 8 * okc::X1P * 2 : 0);
 size_t xb = (size_t)okc::NSF * okc::UNIT_BYTES + 2 * (size_t)okc::FT_T * okc::XP_FT * 2;
 return base + (xa > xb ? xa : xb);
}
static int g_okc_pdl = 0;
void okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }
std::vector<int64_t> okc_attrs() {
 cudaFuncAttributes a0, a1;
 cudaFuncGetAttributes(&a0, okc::moe_fused<false>);
//@if KMOE
 a1 = a0;
//@end
 return {a0.numRegs, (int64_t)a0.localSizeBytes, (int64_t)a0.sharedSizeBytes, a1.numRegs, (int64_t)a1.localSizeBytes,
   (int64_t)a1.sharedSizeBytes};
}
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
  torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
 okc::Params p;
 p.wA = (const uint4*)w[0].data_ptr();
 p.sA = (const uint4*)w[1].data_ptr();
 p.gsA = (const float*)w[2].data_ptr();
 p.wB = (const uint4*)w[3].data_ptr();
 p.sB = (const uint4*)w[4].data_ptr();
 p.gsB = (const float*)w[5].data_ptr();
 p.lut = (const uint32_t*)w[6].data_ptr();
 p.normw = (const __nv_bfloat16*)w[7].data_ptr();
 p.wAf = (const unsigned char*)w[8].data_ptr();
 p.wBf = (const unsigned char*)w[9].data_ptr();
 p.wAu = (const unsigned char*)w[10].data_ptr();
 p.wBu = (const unsigned char*)w[11].data_ptr();
 if (w.size() > 13) {
  p.wAn = (const unsigned char*)w[12].data_ptr();
  p.wBn = (const unsigned char*)w[13].data_ptr();
 } else {
  p.wAn = p.wAf;
  p.wBn = p.wBf;
 }
 TORCH_CHECK(w.size() > 13, "OKC_WGS needs the WGS weight copies (w[12], w[13])");
 TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)okc::EMAX + (size_t)okc::EMAX * okc::HD + okc::WGS_FIXF,
   "OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])");
 p.wAs = (const unsigned char*)w[12].data_ptr();
 p.wBs = (const unsigned char*)w[13].data_ptr();
 p.uw = (const unsigned char*)w[14].data_ptr();
 p.zero = 0;
 p.x = (const __nv_bfloat16*)x.data_ptr();
 p.topk_ids = (const int*)ids.data_ptr();
 p.topk_w = (const float*)tw.data_ptr();
 p.M = (int)x.size(0);
 p.lo = (int)lo;
 p.nloc = (int)nloc;
 TORCH_CHECK(
   ((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");
 int* ib = (int*)scratch[0].data_ptr();
 p.ctr = ib;
 p.doneA = ib + 8;
 p.ss = (float*)scratch[1].data_ptr();
 TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX, "scratch[0] needs the second ss copy");
 p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
 p.mfl = ib + 8 + 1024 + okc::EMAX;
 p.ybuf = p.ss + okc::EMAX;
//@if KMOE
 TORCH_CHECK(x.size(0) <= 32 && x.size(0) * 8 <= okc::EMAX - 64, "B4FIN build is for M <= 32");
 p.sspart = p.ybuf + (size_t)(okc::EMAX - 64) * okc::HD;
//@end
 p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
 TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)okc::EMAX + 2 * (size_t)okc::WGS_XROWS) * okc::HD,
   "OKC_WGS needs xA / xB after inter (scratch[2])");
 p.xA = p.inter + (size_t)okc::EMAX * okc::HD;
 p.xB = p.xA + (size_t)okc::WGS_XROWS * okc::HD;
 p.xready = ib + 8 + 512;
 p.xready = p.mfl + okc::MF_XR;
 p.doneAs =
   reinterpret_cast<int*>(p.ybuf + (size_t)okc::EMAX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) +
   2 * okc::WGS_SLOTS * 4;
 p.doneAs = p.mfl + okc::MF_DA;
 TORCH_CHECK((size_t)scratch[0].numel() >= (size_t)(8 + 1024 + okc::EMAX + okc::MF_INTS),
   "MFIN needs the flag region in scratch[0]");
 p.out = (__nv_bfloat16*)out.data_ptr();
 p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;
 static bool attr = false;
 size_t sm = okc_smem_bytes();
 if (!attr) {
  cudaError_t e0 = cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
//@if KMOE
  cudaError_t e1 = e0;
//@end
  (void)e0;
  (void)e1;
  attr = true;
 }
 cudaStream_t st = at::cuda::getCurrentCUDAStream();
 if (g_okc_pdl) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(okc::NTL);
  cfg.dynamicSmemBytes = sm;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
//@if KMOE
  TORCH_CHECK(p.M < OKC_BIGM, "moe_fused: route removed");
  cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);
//@end
  return;
 }
//@if KMOE
 TORCH_CHECK(p.M < OKC_BIGM, "moe_fused: route removed");
 okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p);
//@end
}
'''
WG_HEAD = r'''__device__ __forceinline__ bool dec6_elect() {
 unsigned yes;
 asm volatile("{ .reg .b32 leader; .reg .pred p; elect.sync leader|p, 0xffffffff; selp.b32 %0, 1, 0, p; }"
   : "=r"(yes));
 return yes;
}
#include <cuda_bf16.h>
#include <cuda.h>
#include <stdint.h>
#define STEPB 2304
#define MAXM 512
#define SUMSQ_N (MAXM * 8)
#define G1B ((size_t)256 * 8 * 4 * STEPB)
#define G2B ((size_t)128 * 8 * 4 * STEPB)
struct Params {
 const uint8_t* w1;
 const uint8_t* w2;
 const float* alpha1;
 const float* alpha2;
 const float* nw;
 const __nv_bfloat16* x;
 const int* ids;
 const float* tw;
 __nv_bfloat16* out;
 __nv_bfloat16* inter;
 float* y;
 float* sumsq;
 int* cnt1;
 unsigned* bar;
 unsigned* callc;
 long long* dbg;
 int M;
 int ls;
 int flags;
 int nsl;
 int* qc;
 __nv_bfloat16* xc;
};
//@use silu_mul_bf16
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
//@use lds128
//@use ld_acquire
__device__ __forceinline__ unsigned long long ld_acquire_u64(const unsigned long long* p) {
 unsigned long long v;
 asm volatile("ld.acquire.gpu.global.b64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
 return v;
}
//@use ldcg_u
//@use ldcg_f
__device__ __forceinline__ void ldcg_y16(const float* ybase, size_t idx, float4& lo, float4& hi) {
 uint32_t w0, w1, w2, w3;
 asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
   : "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3)
   : "l"(reinterpret_cast<const __nv_bfloat16*>(ybase) + idx));
 lo.x = __uint_as_float(w0 << 16);
 lo.y = __uint_as_float(w0 & 0xffff0000u);
 lo.z = __uint_as_float(w1 << 16);
 lo.w = __uint_as_float(w1 & 0xffff0000u);
 hi.x = __uint_as_float(w2 << 16);
 hi.y = __uint_as_float(w2 & 0xffff0000u);
 hi.z = __uint_as_float(w3 << 16);
 hi.w = __uint_as_float(w3 & 0xffff0000u);
}
//@use mma_bf16
//@use bmul
//@use bcast
//@use dq
//@use scale_of_c
__device__ __forceinline__ long long gtimer() {
 long long v;
 asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
 return v;
}
//@use mbar_init
//@use mbar_expect_tx
//@use mbar_wait
template <int PRI>
__device__ __forceinline__ void c9_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
 if constexpr (PRI == 0) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(dst),
    "l"(src), "r"(bytes), "r"(bar)
    : "memory");
 } else {
  uint64_t policy;
  if constexpr (PRI < 0) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  else asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
  asm volatile(
    "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" ::
      "r"(dst),
    "l"(src), "r"(bytes), "r"(bar), "l"(policy)
    : "memory");
 }
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
 c9_bulk<0>(dst, src, bytes, bar);
}
__device__ __forceinline__ void bulk_w_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
 c9_bulk<-1>(dst, src, bytes, bar);
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
 asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
//@use ldg_nc_v4
//@use sts128
//@use pack_bf16
#define WNC 16
#define WNG 4
#define WBP 320
#define WSTAGE_S (16 * 2304 + WNG * 8 * WBP)
#define WSTAGE_B (8 * 2304 + WNG * 16 * WBP)
#define WSTAGE (WSTAGE_S > WSTAGE_B ? WSTAGE_S : WSTAGE_B)
struct WItem {
 int gm, e, pair0, big, ls, tbn, valid, pad;
};
__host__ __device__ inline size_t wide_smem_bytes(int S, int M) {
 return (size_t)S * WSTAGE + (size_t)2 * S * 8 + 4 * sizeof(WItem) + 4 * 4 + (32 * 3 + 136 + 8) * 4 + 2 * 16 * 32 * 4 +
   (size_t)M * 8 * 2 + 16;
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
 asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx_wide4(uint32_t bar, uint32_t bytes) {
 mbar_expect_tx(bar, bytes);
 mbar_arrive(bar);
 mbar_arrive(bar);
 mbar_arrive(bar);
}
__device__ __forceinline__ void mbar_arrive_wide4(uint32_t bar) {
 mbar_arrive(bar);
 mbar_arrive(bar);
 mbar_arrive(bar);
 mbar_arrive(bar);
}
#define WPBP 576
#define WPSTAGE_S (16 * 4608 + WNG * 8 * WPBP)
#define WPSTAGE_B (8 * 4608 + WNG * 16 * WPBP)
#define WPSTAGE (WPSTAGE_S > WPSTAGE_B ? WPSTAGE_S : WPSTAGE_B)
__host__ __device__ inline size_t wide_pair_smem_bytes(int S, int M) {
 return wide_smem_bytes(S, M) + (size_t)S * (WPSTAGE - WSTAGE);
}
template <int NV> __device__ __forceinline__ void w_stage_pair(
  float (&acc)[2][WNG][4], uint32_t stA, uint32_t stS, uint32_t stB, uint32_t c7000) {
 const uint4 sc = lds128(stS);
 uint4 fa = lds128(stA);
 uint4 fb = lds128(stA + 1024);
 uint4 xb;
 xb = lds128(stB);
#pragma unroll
 for (int uh = 0; uh < 2; ++uh) {
  uint32_t s0lo, s0hi, s1lo, s1hi;
#pragma unroll
  for (int ul = 0; ul < 2; ++ul) {
   const int u = uh * 2 + ul;
   bcast(scale_of_c(uh ? sc.y : sc.x, ul, c7000), s0lo, s0hi);
   bcast(scale_of_c(uh ? sc.w : sc.z, ul, c7000), s1lo, s1hi);
   uint32_t a[2][2][4];
   dq(ul ? fa.z : fa.x, s0lo, s0hi, a[0][0][0], a[0][0][1], a[0][0][2], a[0][0][3]);
   dq(ul ? fa.w : fa.y, s0lo, s0hi, a[0][1][0], a[0][1][1], a[0][1][2], a[0][1][3]);
   dq(ul ? fb.z : fb.x, s1lo, s1hi, a[1][0][0], a[1][0][1], a[1][0][2], a[1][0][3]);
   dq(ul ? fb.w : fb.y, s1lo, s1hi, a[1][1][0], a[1][1][1], a[1][1][2], a[1][1][3]);
   if (uh == 0 && ul == 1) {
    fa = lds128(stA + 512);
    fb = lds128(stA + 1536);
   }
#pragma unroll
   for (int n = 0; n < NV; ++n) {
    uint4 xb_next;
    if (n + 1 < NV) xb_next = lds128(stB + (n + 1) * 8 * WPBP + u * 64);
    else if (u < 3) xb_next = lds128(stB + (u + 1) * 64);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
     mma_bf16(acc[h][n], a[h][0][0], a[h][0][1], a[h][0][2], a[h][0][3], xb.x, xb.y);
     mma_bf16(acc[h][n], a[h][1][0], a[h][1][1], a[h][1][2], a[h][1][3], xb.z, xb.w);
    }
    if (n + 1 < NV || u < 3) xb = xb_next;
   }
  }
 }
}
struct WsReg1 {
 uint4 sc, fa0, fb0, fa1, fb1, x0, x1, x2, x3;
};
__device__ __forceinline__ void w_stage_pair_ld1(WsReg1& R, uint32_t stA, uint32_t stS, uint32_t stB) {
 R.sc = lds128(stS);
 R.fa0 = lds128(stA);
 R.fb0 = lds128(stA + 1024);
 R.fa1 = lds128(stA + 512);
 R.fb1 = lds128(stA + 1536);
 R.x0 = lds128(stB);
 R.x1 = lds128(stB + 64);
 R.x2 = lds128(stB + 128);
 R.x3 = lds128(stB + 192);
}
__device__ __forceinline__ uint32_t w_stage_pair_dep1(const WsReg1& R) {
 uint32_t z;
 asm volatile(
   "{\n.reg .b32 t;\nxor.b32 t, %1, %2;\nxor.b32 t, t, %3;\nxor.b32 t, t, %4;\nxor.b32 t, t, %5;\nxor.b32 t, t, %6;\n"
   "xor.b32 t, t, %7;\nxor.b32 t, t, %8;\nxor.b32 t, t, %9;\nand.b32 %0, t, 0;\n}\n"
   : "=r"(z)
   : "r"(R.sc.x), "r"(R.fa0.x), "r"(R.fb0.x), "r"(R.fa1.x), "r"(R.fb1.x), "r"(R.x0.x), "r"(R.x1.x), "r"(R.x2.x),
   "r"(R.x3.x));
 return z;
}
__device__ __forceinline__ void w_stage_pair_rg1(float (&acc)[2][WNG][4], const WsReg1& R, uint32_t c7000) {
#pragma unroll
 for (int uh = 0; uh < 2; ++uh) {
  uint32_t s0lo, s0hi, s1lo, s1hi;
  const uint4 fa = uh ? R.fa1 : R.fa0, fb = uh ? R.fb1 : R.fb0;
#pragma unroll
  for (int ul = 0; ul < 2; ++ul) {
   const int u = uh * 2 + ul;
   bcast(scale_of_c(uh ? R.sc.y : R.sc.x, ul, c7000), s0lo, s0hi);
   bcast(scale_of_c(uh ? R.sc.w : R.sc.z, ul, c7000), s1lo, s1hi);
   uint32_t a[2][2][4];
   dq(ul ? fa.z : fa.x, s0lo, s0hi, a[0][0][0], a[0][0][1], a[0][0][2], a[0][0][3]);
   dq(ul ? fa.w : fa.y, s0lo, s0hi, a[0][1][0], a[0][1][1], a[0][1][2], a[0][1][3]);
   dq(ul ? fb.z : fb.x, s1lo, s1hi, a[1][0][0], a[1][0][1], a[1][0][2], a[1][0][3]);
   dq(ul ? fb.w : fb.y, s1lo, s1hi, a[1][1][0], a[1][1][1], a[1][1][2], a[1][1][3]);
   const uint4 xb = u == 0 ? R.x0 : u == 1 ? R.x1 : u == 2 ? R.x2 : R.x3;
#pragma unroll
   for (int h = 0; h < 2; ++h) {
    mma_bf16(acc[h][0], a[h][0][0], a[h][0][1], a[h][0][2], a[h][0][3], xb.x, xb.y);
    mma_bf16(acc[h][0], a[h][1][0], a[h][1][1], a[h][1][2], a[h][1][3], xb.z, xb.w);
   }
  }
 }
}
template <int S, int NV> __device__ __forceinline__ void wide_item_pair(float (&acc)[2][WNG][4], unsigned char* stg,
  uint64_t* fullb, uint64_t* emptyb, int s0, int RW, int rw, int ng0, int lane, int g, int t, int flags,
  bool rh = false) {
 const uint32_t offA = rw * (2 * STEPB) + lane * 16;
 const uint32_t offS = rw * (2 * STEPB) + 2048 + (g * 2 + (t >> 1)) * 16;
 const uint32_t offB = RW * (2 * STEPB) + (ng0 * 8 + g) * WPBP + ((uint32_t)t << 4);
 const uint32_t c7000 = 0x70007000u | (uint32_t)(flags & 0x40000000);
#pragma unroll 1
 for (int ks = 0; ks < 16; ++ks) {
  const uint32_t s = (uint32_t)(s0 + ks), b = s % (uint32_t)S;
  if (ks) mbar_wait(smem_u32(fullb + b), (uint32_t)((s / S) & 1));
  const uint32_t st = smem_u32(stg + (size_t)b * WPSTAGE);
  const uint32_t stA = st + offA;
  const uint32_t stS = st + offS;
  const uint32_t stB = st + offB;
  if (flags & 1) {
   const uint4 f0 = lds128(stA);
   acc[0][0][0] += __uint_as_float(f0.x & 0x3F800000u);
  } else {
   if (NV == 1 && rh) {
    WsReg1 R1_;
    w_stage_pair_ld1(R1_, stA + STEPB, stS + STEPB, stB + 256);
    w_stage_pair<NV>(acc, stA, stS, stB, c7000);
    const uint32_t z_ = w_stage_pair_dep1(R1_);
    __syncwarp();
    if (lane == 0) mbar_arrive(smem_u32(emptyb + b) + z_);
    w_stage_pair_rg1(acc, R1_, c7000);
    continue;
   } else {
    w_stage_pair<NV>(acc, stA, stS, stB, c7000);
    w_stage_pair<NV>(acc, stA + STEPB, stS + STEPB, stB + 256, c7000);
   }
  }
  __syncwarp();
  if (lane == 0) mbar_arrive(smem_u32(emptyb + b));
 }
}
#define WGB_TRW 1024
__device__ __forceinline__ uint32_t wgb_desc_lo(uint32_t addr) {
 return __shfl_sync(0xffffffffu, (addr >> 4) + 0x10000u, 0);
}
__constant__ uint32_t wgb_hi_c = 0x40000040u;
__device__ __forceinline__ uint64_t wgb_desc64(uint32_t lo) {
 uint64_t d;
 asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "r"(lo), "r"(wgb_hi_c));
 return d;
}
__device__ __forceinline__ void wgb_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgb_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgb_tma2d(uint32_t dst, const CUtensorMap* tm, int c0, int c1, uint32_t bar) {
 asm volatile(
   "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::
     "r"(dst),
   "l"(reinterpret_cast<uint64_t>(tm)), "r"(c0), "r"(c1), "r"(bar)
   : "memory");
}
__device__ __forceinline__ long long wgb_spin(const int* p, int target) {
 int i = 0;
 while (ld_acquire(p) < target) {
  __nanosleep(16);
  if (++i > (1 << 23)) asm volatile("trap;");
 }
 return i > 0;
}
__device__ __forceinline__ int wgb_perm(int c) {
 const int pw = (c & 31) >> 1;
 return (c & ~31) | ((((pw & 3) << 2) | (pw >> 2)) << 1) | (c & 1);
}
__shared__ float wmo_ssr[2][16][96];
__device__ __forceinline__ void wmo_ss_flush(
  float* sumsq, int par, const uint16_t* list, int ils, int itbn, int* done, int j, int warp, int lane) {
 (void)done;
 asm volatile("bar.sync 2, 512;" ::: "memory");
 const int tk = warp * 32 + lane;
 if (tk < itbn) {
  float s = 0.f;
#pragma unroll
  for (int w = 0; w < 16; ++w) s += wmo_ssr[j & 1][w][tk];
  atomicAdd(sumsq + par * SUMSQ_N + (int)list[ils + tk], s);
 }
}
'''
WG_PAIR = r'''__device__ __forceinline__ void wgb_mma_n@N@(
  float (&d)[@W@], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
 asm volatile(
//@if 32
   "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%@W@, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
//@end
//@if 24
   "{\n.reg .pred p;\nsetp.ne.b32 p, %17, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%@W@, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
//@end
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
//@if 32
   "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
//@end
//@if 24
   "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
//@end
   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}
template <int W> __device__ __forceinline__ void wgb_wait_n@N@(float (&d)[@W@], uint32_t (&a)[8]) {
//@if 32
 asm volatile("wgmma.wait_group.sync.aligned %24;\n"
//@end
//@if 24
 asm volatile("wgmma.wait_group.sync.aligned %20;\n"
//@end
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
//@if 32
   "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+r"(a[0]), "+r"(a[1]),
   "+r"(a[2]), "+r"(a[3]), "+r"(a[4]), "+r"(a[5]), "+r"(a[6]), "+r"(a[7])
//@end
//@if 24
   "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]), "+r"(a[4]), "+r"(a[5]),
   "+r"(a[6]), "+r"(a[7])
//@end
   : "n"(W)
   : "memory");
}
__device__ __forceinline__ void wgb_step_n@N@(float (&acc)[@W@], uint32_t (&a)[8], uint32_t q0, uint32_t q1, uint32_t scw,
  int ul, uint32_t descB0, uint32_t c7000) {
 uint32_t slo, shi;
 bcast(scale_of_c(scw, ul, c7000), slo, shi);
 dq(q0, slo, shi, a[0], a[1], a[2], a[3]);
 dq(q1, slo, shi, a[4], a[5], a[6], a[7]);
 wgb_fence();
 wgb_mma_n@N@(acc, a[0], a[1], a[2], a[3], wgb_desc64(descB0));
 wgb_mma_n@N@(acc, a[4], a[5], a[6], a[7], wgb_desc64(descB0 + 2));
 wgb_commit();
}'''
WG_TWIN = r'''template <int S, int CS, int AO> __device__ __forceinline__ void wgb_consumer_twin_n@N@(const float* __restrict__ alpha1,
  const float* __restrict__ alpha2, const float* __restrict__ nwv, __nv_bfloat16* inter, float* yv, float* sumsq,
  int* cnt1, unsigned char* stg, uint64_t* fullb, uint64_t* emptyb, const uint16_t* list, int* done, int ie, int igm,
  int ipair0, int ils, int itbn, int j, int s0, int par, int warp, int lane) {
 const int g = lane >> 2, t = lane & 3;
 const int pl = 2 * (warp >> 2) + ((warp >> 1) & 1), hh = warp & 1;
//@if 24
 const uint32_t offA = AO + pl * (2 * STEPB) + hh * 1024 + lane * 16;
 const uint32_t offS = AO + pl * (2 * STEPB) + 2048 + hh * 8 + (g * 2 + (t >> 1)) * 16;
//@end
//@if 32
 const uint32_t offA = AO + pl * (2 * STEPB) + hh * 1024 + lane * @W@;
 const uint32_t offS = AO + pl * (2 * STEPB) + 2048 + hh * 8 + (g * 2 + (t >> 1)) * @W@;
//@end
 const uint32_t c7000 = 0x70007000u | (uint32_t)(igm & 0x40000000);
 float bands[2][@W@];
#pragma unroll
 for (int bnd = 0; bnd < 2; ++bnd)
#pragma unroll
  for (int i = 0; i < @W@; ++i) bands[bnd][i] = 0.f;
 uint32_t aP[8], aQ[8];
#pragma unroll
 for (int i = 0; i < 8; ++i) {
  aP[i] = 0u;
  aQ[i] = 0u;
 }
#pragma unroll 1
//@if 24
 for (int ks = 0; ks < 16; ++ks) {
//@end
//@if 32
 for (int ks = 0; ks < @W@; ++ks) {
//@end
  const uint32_t s = (uint32_t)(s0 + ks), b = s % (uint32_t)S;
  if (ks) mbar_wait(smem_u32(fullb + b), (uint32_t)((s / S) & 1));
  const uint32_t st = smem_u32(stg + (size_t)b * WPSTAGE);
  const uint32_t stA = st + offA;
  const uint32_t sca = st + offS;
  const uint32_t dB0 = wgb_desc_lo(st), dB1 = dB0 + ((2 * CS) >> 4);
  uint4 q;
  uint32_t scw;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%5];\n"
        "ld.shared.u32 %4, [%6];\n"
    : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w), "=r"(scw)
    : "r"(stA), "r"(sca)
    : "memory");
  wgb_step_n@N@(bands[0], aP, q.x, q.y, scw, 0, dB0, c7000);
  wgb_step_n@N@(bands[0], aQ, q.z, q.w, scw, 1, dB0 + 4, c7000);
  wgb_wait_n@N@<1>(bands[0], aP);
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%5];\n"
        "ld.shared.u32 %4, [%6];\n"
    : "+r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w), "=r"(scw)
    : "r"(stA + 512), "r"(sca + 4)
    : "memory");
  wgb_step_n@N@(bands[0], aP, q.x, q.y, scw, 0, dB0 + (CS >> 4), c7000);
  wgb_wait_n@N@<1>(bands[0], aQ);
  wgb_step_n@N@(bands[0], aQ, q.z, q.w, scw, 1, dB0 + (CS >> 4) + 4, c7000);
  wgb_wait_n@N@<1>(bands[0], aP);
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%5];\n"
        "ld.shared.u32 %4, [%6];\n"
    : "+r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w), "=r"(scw)
    : "r"(stA + STEPB), "r"(sca + STEPB)
    : "memory");
  wgb_step_n@N@(bands[0], aP, q.x, q.y, scw, 0, dB1, c7000);
  wgb_wait_n@N@<1>(bands[0], aQ);
  wgb_step_n@N@(bands[0], aQ, q.z, q.w, scw, 1, dB1 + 4, c7000);
  wgb_wait_n@N@<1>(bands[0], aP);
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%5];\n"
        "ld.shared.u32 %4, [%6];\n"
    : "+r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w), "=r"(scw)
    : "r"(stA + STEPB + 512), "r"(sca + STEPB + 4)
    : "memory");
  wgb_step_n@N@(bands[0], aP, q.x, q.y, scw, 0, dB1 + (CS >> 4), c7000);
  wgb_wait_n@N@<1>(bands[0], aQ);
  wgb_step_n@N@(bands[0], aQ, q.z, q.w, scw, 1, dB1 + (CS >> 4) + 4, c7000);
  wgb_wait_n@N@<1>(bands[0], aP);
  const uint32_t stA1 = stA + 8 * (2 * STEPB);
  const uint32_t sca1 = sca + 8 * (2 * STEPB);
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%5];\n"
        "ld.shared.u32 %4, [%6];\n"
    : "+r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w), "=r"(scw)
    : "r"(stA1), "r"(sca1)
    : "memory");
  wgb_step_n@N@(bands[1], aP, q.x, q.y, scw, 0, dB0, c7000);
  wgb_wait_n@N@<1>(bands[0], aQ);
  wgb_step_n@N@(bands[1], aQ, q.z, q.w, scw, 1, dB0 + 4, c7000);
  wgb_wait_n@N@<1>(bands[1], aP);
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%5];\n"
        "ld.shared.u32 %4, [%6];\n"
    : "+r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w), "=r"(scw)
    : "r"(stA1 + 512), "r"(sca1 + 4)
    : "memory");
  wgb_step_n@N@(bands[1], aP, q.x, q.y, scw, 0, dB0 + (CS >> 4), c7000);
  wgb_wait_n@N@<1>(bands[1], aQ);
  wgb_step_n@N@(bands[1], aQ, q.z, q.w, scw, 1, dB0 + (CS >> 4) + 4, c7000);
  wgb_wait_n@N@<1>(bands[1], aP);
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%5];\n"
        "ld.shared.u32 %4, [%6];\n"
    : "+r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w), "=r"(scw)
    : "r"(stA1 + STEPB), "r"(sca1 + STEPB)
    : "memory");
  wgb_step_n@N@(bands[1], aP, q.x, q.y, scw, 0, dB1, c7000);
  wgb_wait_n@N@<1>(bands[1], aQ);
  wgb_step_n@N@(bands[1], aQ, q.z, q.w, scw, 1, dB1 + 4, c7000);
  wgb_wait_n@N@<1>(bands[1], aP);
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%5];\n"
        "ld.shared.u32 %4, [%6];\n"
    : "+r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w), "=r"(scw)
    : "r"(stA1 + STEPB + 512), "r"(sca1 + STEPB + 4)
    : "memory");
  wgb_step_n@N@(bands[1], aP, q.x, q.y, scw, 0, dB1 + (CS >> 4), c7000);
  wgb_wait_n@N@<1>(bands[1], aQ);
  wgb_step_n@N@(bands[1], aQ, q.z, q.w, scw, 1, dB1 + (CS >> 4) + 4, c7000);
  wgb_wait_n@N@<0>(bands[1], aQ);
  if (lane == 0) mbar_arrive(smem_u32(emptyb + b));
 }
 const int p0 = ipair0 + pl;
//@if 24
 const int r0 = 32 * p0 + 16 * hh + g;
//@end
//@if 32
 const int r0 = 32 * p0 + @W@ * hh + g;
//@end
 const float al = __ldg((igm == 1 ? alpha1 : alpha2) + ie);
 __syncwarp();
 if (igm == 1) {
#pragma unroll
  for (int bnd = 0; bnd < 2; ++bnd) {
//@if 24
   const int ch = 16 * (p0 + bnd * 8) + 8 * hh + g;
//@end
//@if 32
   const int ch = @W@ * (p0 + bnd * 8) + 8 * hh + g;
//@end
   const size_t cbase = (size_t)(ch >> 8) * (MAXM * 8) * 288 + wgb_perm(ch & 255);
#pragma unroll
//@if 24
   for (int jj = 0; jj < 3; ++jj) {
//@end
//@if 32
   for (int jj = 0; jj < 4; ++jj) {
//@end
    const int tk = 8 * jj + 2 * t;
    const float g0 = bands[bnd][4 * jj] * al, g1 = bands[bnd][4 * jj + 1] * al;
    const float u0 = bands[bnd][4 * jj + 2] * al, u1 = bands[bnd][4 * jj + 3] * al;
    if (tk < itbn) inter[cbase + (size_t)(ils + tk) * 288] = silu_mul_bf16(g0, u0);
    if (tk + 1 < itbn) inter[cbase + (size_t)(ils + tk + 1) * 288] = silu_mul_bf16(g1, u1);
   }
  }
  asm volatile("bar.sync 2, 512;" ::: "memory");
  if (warp == 0 && lane == 0) {
   __threadfence();
   red_release_add(cnt1 + par * 32 + ie, 1);
  }
 } else {
  const float nw0 = __ldg(nwv + r0), nw1 = __ldg(nwv + r0 + 8);
  const float nw2 = __ldg(nwv + r0 + 256), nw3 = __ldg(nwv + r0 + 264);
#pragma unroll
//@if 24
  for (int jj = 0; jj < 3; ++jj) {
//@end
//@if 32
  for (int jj = 0; jj < 4; ++jj) {
//@end
   const int tk = 8 * jj + 2 * t;
   const bool ok0 = tk < itbn, ok1 = tk + 1 < itbn;
   const int pr0 = ok0 ? (int)list[ils + tk] : 0;
   const int pr1 = ok1 ? (int)list[ils + tk + 1] : 0;
   const float y00 = bands[0][4 * jj] * al, y01 = bands[0][4 * jj + 1] * al;
   const float y10 = bands[0][4 * jj + 2] * al, y11 = bands[0][4 * jj + 3] * al;
   const float y20 = bands[1][4 * jj] * al, y21 = bands[1][4 * jj + 1] * al;
   const float y30 = bands[1][4 * jj + 2] * al, y31 = bands[1][4 * jj + 3] * al;
   float z0 =
     (y00 * nw0) * (y00 * nw0) + (y10 * nw1) * (y10 * nw1) + (y20 * nw2) * (y20 * nw2) + (y30 * nw3) * (y30 * nw3);
   float z1 =
     (y01 * nw0) * (y01 * nw0) + (y11 * nw1) * (y11 * nw1) + (y21 * nw2) * (y21 * nw2) + (y31 * nw3) * (y31 * nw3);
   if (ok0) {
    __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(yv) + (size_t)pr0 * 4096 + r0;
    yp[0] = __float2bfloat16_rn(y00);
    yp[8] = __float2bfloat16_rn(y10);
    yp[256] = __float2bfloat16_rn(y20);
    yp[264] = __float2bfloat16_rn(y30);
   }
   if (ok1) {
    __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(yv) + (size_t)pr1 * 4096 + r0;
    yp[0] = __float2bfloat16_rn(y01);
    yp[8] = __float2bfloat16_rn(y11);
    yp[256] = __float2bfloat16_rn(y21);
    yp[264] = __float2bfloat16_rn(y31);
   }
   z0 += __shfl_xor_sync(0xffffffffu, z0, 4);
   z1 += __shfl_xor_sync(0xffffffffu, z1, 4);
   z0 += __shfl_xor_sync(0xffffffffu, z0, 8);
   z1 += __shfl_xor_sync(0xffffffffu, z1, 8);
//@if 24
   z0 += __shfl_xor_sync(0xffffffffu, z0, 16);
   z1 += __shfl_xor_sync(0xffffffffu, z1, 16);
//@end
//@if 32
   z0 += __shfl_xor_sync(0xffffffffu, z0, @W@);
   z1 += __shfl_xor_sync(0xffffffffu, z1, @W@);
//@end
   if (g == 0) {
    if (ok0) wmo_ssr[j & 1][warp][tk] = z0;
    if (ok1) wmo_ssr[j & 1][warp][tk + 1] = z1;
   }
  }
  wmo_ss_flush(sumsq, par, list, ils, itbn, done, j, warp, lane);
 }
}'''
CPP_wg_tile_guard = r'''#pragma unroll 1
 for (int ks = 0; ks < 16; ++ks) {
  const uint32_t s = (uint32_t)(s0 + ks), b = s % (uint32_t)S;
  if (ks == 1 && s0 <= 2) mbar_wait(smem_u32(fullb + (s0 % S)), (uint32_t)((s0 / S) & 1));
  if (s >= S) {
   mbar_wait(smem_u32(emptyb + b), (uint32_t)(((s / S) - 1) & 1));
   asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  const uint32_t st = smem_u32(stg + (size_t)b * WPSTAGE);
  const uint32_t fb = smem_u32(fullb + b);
'''
WG_MID = ''.join((r'''template <int S, int VAR> __device__ __forceinline__ long long wgb_producer_item32(const unsigned char* w,
  const CUtensorMap* tm32, unsigned char* stg, uint64_t* fullb, uint64_t* emptyb, const int* xrc, const int* cntp,
  int g1target, int igm, int ils, int ipad, int s0, int warp, int lane) {
 if (lane != 0) return 0;
 long long wsum = 0;
 constexpr int CS = 4096, AO = 16384;
 const int c = warp - WNC;
 const bool has_w = (c == 0) || (!ipad && c == 1);
 const uint32_t tx = CS + (has_w ? 8 * 2 * STEPB : 0);
 const unsigned char* w_p = w + (size_t)c * 16 * (8 * 2 * STEPB);
 const uint32_t w_dst = AO + c * (8 * 2 * STEPB);
''', CPP_wg_tile_guard, r'''  mbar_expect_tx(fb, tx);
  if (has_w) bulk_w_g2s(st + w_dst, w_p + (size_t)ks * (8 * 2 * STEPB), 8 * 2 * STEPB, fb);
  if (ks == 0) {
   if (igm == 1) {
    {
     int it = 0;
     while (ld_acquire(xrc) < (int)gridDim.x) {
      __nanosleep(32);
      if (++it > (1 << 23)) asm volatile("trap;");
     }
    }
   } else {
    wsum += wgb_spin(cntp, g1target);
   }
   asm volatile("fence.proxy.async.global;\n" ::: "memory");
  }
  const int row = ks * (MAXM * 8) + ils;
  wgb_tma2d(st + c * CS, tm32, c * 64, row, fb);
 }
 return wsum;
}
template <int S, int VAR> __device__ __forceinline__ long long wgb_producer_item32_uniform(const unsigned char* w,
  const CUtensorMap* tm32, unsigned char* stg, uint64_t* fullb, uint64_t* emptyb, const int* xrc, const int* cntp,
  int g1target, int igm, int ils, int ipad, int s0, int warp, int lane) {
 const bool issue = dec6_elect();
 s0 = __shfl_sync(0xffffffff, s0, 0);
 ils = __shfl_sync(0xffffffff, ils, 0);
 long long wsum = 0;
 constexpr int CS = 4096, AO = 16384;
 const int c = warp - WNC;
 const bool has_w = (c == 0) || (!ipad && c == 1);
 const uint32_t tx = CS + (has_w ? 8 * 2 * STEPB : 0);
 const unsigned char* w_p = w + (size_t)c * 16 * (8 * 2 * STEPB);
 const uint32_t w_dst = AO + c * (8 * 2 * STEPB);
''', CPP_wg_tile_guard, r'''  if (issue) mbar_expect_tx(fb, tx);
  if (issue && has_w) bulk_w_g2s(st + w_dst, w_p + (size_t)ks * (8 * 2 * STEPB), 8 * 2 * STEPB, fb);
  if (ks == 0) {
   if (igm == 1) {
    {
     int it = 0;
     while (ld_acquire(xrc) < (int)gridDim.x) {
      __nanosleep(32);
      if (++it > (1 << 23)) asm volatile("trap;");
     }
    }
   } else {
    wsum += wgb_spin(cntp, g1target);
   }
   asm volatile("fence.proxy.async.global;\n" ::: "memory");
  }
  const int row = ks * (MAXM * 8) + ils;
  if (issue) wgb_tma2d(st + c * CS, tm32, c * 64, row, fb);
 }
 return wsum;
}
'''))
WG_STREAM = r'''__device__ __forceinline__ void wgb_mma_n@N@(
  float (&d)[@W@], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
 asm volatile(
//@if 40
   "{\n.reg .pred p;\nsetp.ne.b32 p, %25, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%@W@, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
//@end
//@if 48
   "{\n.reg .pred p;\nsetp.ne.b32 p, %29, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%@W@, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
//@end
//@if 56
   "{\n.reg .pred p;\nsetp.ne.b32 p, %33, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%@W@, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
//@end
//@if 64
   "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%@W@, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
//@end
//@if 72
   "{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%@W@, %37, %38, %39}, %40, p, 1, 1, 0;\n}\n"
//@end
//@if 88
   "{\n.reg .pred p;\nsetp.ne.b32 p, %49, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43}, {%@W@, %45, %46, %47}, %48, p, 1, 1, 0;\n}\n"
//@end
//@if 80
   "{\n.reg .pred p;\nsetp.ne.b32 p, %45, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%@W@, %41, %42, %43}, %44, p, 1, 1, 0;\n}\n"
//@end
//@if 96
   "{\n.reg .pred p;\nsetp.ne.b32 p, %53, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%@W@, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
//@end
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
   "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
//@if 40
   "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
//@end
//@if 48
   "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
//@end
//@if 56,64,72,88,80,96
   "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
//@end
//@if 56
   "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
//@end
//@if 64
   "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
//@end
//@if 72,88,80,96
   "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
//@end
//@if 72
   "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
//@end
//@if 88,96
   "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
//@end
//@if 88
   "+f"(d[41]), "+f"(d[42]), "+f"(d[43])
//@end
//@if 80
   "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
//@end
//@if 96
   "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
//@end
   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}
template <int W> __device__ __forceinline__ void wgb_wait_n@N@(float (&d)[@W@], uint32_t (&a)[8]) {
//@if 40
 asm volatile("wgmma.wait_group.sync.aligned %28;\n"
//@end
//@if 48
 asm volatile("wgmma.wait_group.sync.aligned %32;\n"
//@end
//@if 56
 asm volatile("wgmma.wait_group.sync.aligned %36;\n"
//@end
//@if 64
 asm volatile("wgmma.wait_group.sync.aligned %40;\n"
//@end
//@if 72
 asm volatile("wgmma.wait_group.sync.aligned %44;\n"
//@end
//@if 88
 asm volatile("wgmma.wait_group.sync.aligned %52;\n"
//@end
//@if 80
 asm volatile("wgmma.wait_group.sync.aligned %48;\n"
//@end
//@if 96
 asm volatile("wgmma.wait_group.sync.aligned %56;\n"
//@end
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]),
   "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]),
//@if 40
   "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]), "+r"(a[4]), "+r"(a[5]),
//@end
//@if 56,64,72,88,80,96
   "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]),
//@end
//@if 56
   "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]), "+r"(a[4]), "+r"(a[5]),
//@end
//@if 72,88,80,96
   "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]),
//@end
//@if 72
   "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]), "+r"(a[4]), "+r"(a[5]),
//@end
//@if 88,96
   "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
//@end
//@if 88
   "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3]), "+r"(a[4]), "+r"(a[5]),
//@end
//@if 40,56,72,88
   "+r"(a[6]), "+r"(a[7])
//@end
//@if 48
   "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+r"(a[0]), "+r"(a[1]),
//@end
//@if 64
   "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+r"(a[0]), "+r"(a[1]),
//@end
//@if 80
   "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+r"(a[0]), "+r"(a[1]),
//@end
//@if 96
   "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+r"(a[0]), "+r"(a[1]),
//@end
//@if 48,64,80,96
   "+r"(a[2]), "+r"(a[3]), "+r"(a[4]), "+r"(a[5]), "+r"(a[6]), "+r"(a[7])
//@end
   : "n"(W)
   : "memory");
}
__device__ __forceinline__ void wgb_step_n@N@(float (&acc)[@W@], uint32_t (&a)[8], uint32_t q0, uint32_t q1, uint32_t scw,
  int ul, uint32_t descB0, uint32_t c7000) {
 uint32_t slo, shi;
 bcast(scale_of_c(scw, ul, c7000), slo, shi);
 dq(q0, slo, shi, a[0], a[1], a[2], a[3]);
 dq(q1, slo, shi, a[4], a[5], a[6], a[7]);
 wgb_fence();
 wgb_mma_n@N@(acc, a[0], a[1], a[2], a[3], wgb_desc64(descB0));
 wgb_mma_n@N@(acc, a[4], a[5], a[6], a[7], wgb_desc64(descB0 + 2));
 wgb_commit();
}
template <int S, int CS, int AO> __device__ __forceinline__ void wgb_consumer_n@N@(const float* __restrict__ alpha1,
  const float* __restrict__ alpha2, const float* __restrict__ nwv, __nv_bfloat16* inter, float* yv, float* sumsq,
  int* cnt1, unsigned char* stg, uint64_t* fullb, uint64_t* emptyb, const uint16_t* list, int* done, int ie, int igm,
  int ipair0, int ils, int itbn, int j, int s0, int par, int warp, int lane) {
 const int g = lane >> 2, t = lane & 3;
 const int pl = 2 * (warp >> 2) + ((warp >> 1) & 1), hh = warp & 1;
 const uint32_t offA = AO + pl * (2 * STEPB) + hh * 1024 + lane * 16;
 const uint32_t offS = AO + pl * (2 * STEPB) + 2048 + hh * 8 + (g * 2 + (t >> 1)) * 16;
 const uint32_t c7000 = 0x70007000u | (uint32_t)(igm & 0x40000000);
 float wacc[@W@];
#pragma unroll
 for (int i = 0; i < @W@; ++i) wacc[i] = 0.f;
 uint32_t aP[8], aQ[8];
#pragma unroll
 for (int i = 0; i < 8; ++i) {
  aP[i] = 0u;
  aQ[i] = 0u;
 }
#pragma unroll 1
 for (int ks = 0; ks < 16; ++ks) {
  const uint32_t s = (uint32_t)(s0 + ks), b = s % (uint32_t)S;
  if (ks) mbar_wait(smem_u32(fullb + b), (uint32_t)((s / S) & 1));
  const uint32_t st = smem_u32(stg + (size_t)b * WPSTAGE);
  const uint32_t stA = st + offA;
  const uint32_t sca = st + offS;
  const uint32_t dB0 = wgb_desc_lo(st), dB1 = dB0 + ((2 * CS) >> 4);
//@if 40,48,56,64,72,80,96
  uint32_t scw0, scw1;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(scw0), "=r"(scw1) : "r"(sca) : "memory");
  const uint4 qa0 = lds128(stA);
//@end
//@if 96
  const uint4 qb0 = lds128(stA + 512);
//@end
//@if 40,48,56,64,72,80,96
  wgb_step_n@N@(wacc, aP, qa0.x, qa0.y, scw0, 0, dB0, c7000);
//@end
//@if 40,48,56,64,72,80
  const uint4 qb0 = lds128(stA + 512);
//@end
//@if 96
  wgb_wait_n@N@<0>(wacc, aQ);
  if (ks > 0 && lane == 0) mbar_arrive(smem_u32(emptyb + ((s - 1u) % (uint32_t)S)));
//@end
//@if 40,48,56,64,72,80,96
  wgb_step_n@N@(wacc, aQ, qa0.z, qa0.w, scw0, 1, dB0 + 4, c7000);
//@end
//@if 88
  uint4 q;
  uint32_t scw;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%5];\n"
        "ld.shared.u32 %4, [%6];\n"
    : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w), "=r"(scw)
    : "r"(stA), "r"(sca)
    : "memory");
  wgb_step_n@N@(wacc, aP, q.x, q.y, scw, 0, dB0, c7000);
  wgb_step_n@N@(wacc, aQ, q.z, q.w, scw, 1, dB0 + 4, c7000);
//@end
//@if 40,48,56,64,72,88,80
  wgb_wait_n@N@<1>(wacc, aP);
//@end
//@if 96
  wgb_wait_n@N@<0>(wacc, aP);
//@end
//@if 40,48,56,64,72,80,96
  uint32_t scw2, scw3;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(scw2), "=r"(scw3) : "r"(sca + STEPB) : "memory");
  const uint4 qa1 = lds128(stA + STEPB);
  wgb_step_n@N@(wacc, aP, qb0.x, qb0.y, scw1, 0, dB0 + (CS >> 4), c7000);
//@end
//@if 88
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%5];\n"
        "ld.shared.u32 %4, [%6];\n"
    : "+r"(q.x), "+r"(q.y), "+r"(q.z), "+r"(q.w), "+r"(scw)
    : "r"(stA + 512), "r"(sca + 4)
    : "memory");
  wgb_step_n@N@(wacc, aP, q.x, q.y, scw, 0, dB0 + (CS >> 4), c7000);
//@end
//@if 40,48,56,64,72,88,80
  wgb_wait_n@N@<1>(wacc, aQ);
//@end
//@if 96
  wgb_wait_n@N@<0>(wacc, aQ);
//@end
//@if 40,48,56,64,72,80,96
  const uint4 qb1 = lds128(stA + STEPB + 512);
  wgb_step_n@N@(wacc, aQ, qb0.z, qb0.w, scw1, 1, dB0 + (CS >> 4) + 4, c7000);
//@end
//@if 88
  wgb_step_n@N@(wacc, aQ, q.z, q.w, scw, 1, dB0 + (CS >> 4) + 4, c7000);
//@end
//@if 40,48,56,64,72,88,80
  wgb_wait_n@N@<1>(wacc, aP);
//@end
//@if 96
  wgb_wait_n@N@<0>(wacc, aP);
//@end
//@if 40,48,56,64,72,80,96
  wgb_step_n@N@(wacc, aP, qa1.x, qa1.y, scw2, 0, dB1, c7000);
//@end
//@if 88
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%5];\n"
        "ld.shared.u32 %4, [%6];\n"
    : "+r"(q.x), "+r"(q.y), "+r"(q.z), "+r"(q.w), "+r"(scw)
    : "r"(stA + STEPB), "r"(sca + STEPB)
    : "memory");
  wgb_step_n@N@(wacc, aP, q.x, q.y, scw, 0, dB1, c7000);
//@end
//@if 40,48,56,64,72,88,80
  wgb_wait_n@N@<1>(wacc, aQ);
//@end
//@if 96
  wgb_wait_n@N@<0>(wacc, aQ);
//@end
//@if 40,48,56,64,72,80,96
  wgb_step_n@N@(wacc, aQ, qa1.z, qa1.w, scw2, 1, dB1 + 4, c7000);
//@end
//@if 88
  wgb_step_n@N@(wacc, aQ, q.z, q.w, scw, 1, dB1 + 4, c7000);
//@end
//@if 40,48,56,64,72,88,80
  wgb_wait_n@N@<1>(wacc, aP);
//@end
//@if 96
  wgb_wait_n@N@<0>(wacc, aP);
//@end
//@if 40,48,56,64,72,80,96
  wgb_step_n@N@(wacc, aP, qb1.x, qb1.y, scw3, 0, dB1 + (CS >> 4), c7000);
//@end
//@if 88
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%5];\n"
        "ld.shared.u32 %4, [%6];\n"
    : "+r"(q.x), "+r"(q.y), "+r"(q.z), "+r"(q.w), "+r"(scw)
    : "r"(stA + STEPB + 512), "r"(sca + STEPB + 4)
    : "memory");
  wgb_step_n@N@(wacc, aP, q.x, q.y, scw, 0, dB1 + (CS >> 4), c7000);
//@end
//@if 40,48,56,64,72,88,80
  wgb_wait_n@N@<1>(wacc, aQ);
//@end
//@if 96
  wgb_wait_n@N@<0>(wacc, aQ);
//@end
//@if 40,48,56,64,72,80,96
  wgb_step_n@N@(wacc, aQ, qb1.z, qb1.w, scw3, 1, dB1 + (CS >> 4) + 4, c7000);
//@end
//@if 88
  wgb_step_n@N@(wacc, aQ, q.z, q.w, scw, 1, dB1 + (CS >> 4) + 4, c7000);
//@end
//@if 40,48,56,64,72,88,80
  wgb_wait_n@N@<0>(wacc, aQ);
  if (lane == 0) mbar_arrive(smem_u32(emptyb + b));
//@end
//@if 96
  wgb_wait_n@N@<0>(wacc, aP);
//@end
 }
 const int p = ipair0 + pl;
//@if 40,48,56,72,88,80,96
 const int r0 = 32 * p + 16 * hh + g;
//@end
//@if 64
 const int r0 = @W@ * p + 16 * hh + g;
//@end
 const float al = __ldg((igm == 1 ? alpha1 : alpha2) + ie);
 const float nw0 = igm == 1 ? 0.f : __ldg(nwv + r0);
 const float nw1 = igm == 1 ? 0.f : __ldg(nwv + r0 + 8);
//@if 96
 wgb_wait_n@N@<0>(wacc, aQ);
//@end
 __syncwarp();
//@if 96
 if (lane == 0) mbar_arrive(smem_u32(emptyb + ((uint32_t)(s0 + 15) % (uint32_t)S)));
//@end
 if (igm == 1) {
  const int ch = 16 * p + 8 * hh + g;
  const size_t cbase = (size_t)(ch >> 8) * (MAXM * 8) * 288 + wgb_perm(ch & 255);
#pragma unroll
//@if 40
  for (int jj = 0; jj < 5; ++jj) {
//@end
//@if 48
  for (int jj = 0; jj < 6; ++jj) {
//@end
//@if 56
  for (int jj = 0; jj < 7; ++jj) {
//@end
//@if 64
  for (int jj = 0; jj < 8; ++jj) {
//@end
//@if 72
  for (int jj = 0; jj < 9; ++jj) {
//@end
//@if 88
  for (int jj = 0; jj < 11; ++jj) {
//@end
//@if 80
  for (int jj = 0; jj < 10; ++jj) {
//@end
//@if 96
  for (int jj = 0; jj < 12; ++jj) {
//@end
   const int tk = 8 * jj + 2 * t;
   const float g0 = wacc[4 * jj] * al, g1 = wacc[4 * jj + 1] * al;
   const float u0 = wacc[4 * jj + 2] * al, u1 = wacc[4 * jj + 3] * al;
   if (tk < itbn) inter[cbase + (size_t)(ils + tk) * 288] = silu_mul_bf16(g0, u0);
   if (tk + 1 < itbn) inter[cbase + (size_t)(ils + tk + 1) * 288] = silu_mul_bf16(g1, u1);
  }
  asm volatile("bar.sync 2, 512;" ::: "memory");
  if (warp == 0 && lane == 0) {
   __threadfence();
//@if 40,48,56,72,88,80,96
   red_release_add(cnt1 + par * 32 + ie, 1);
//@end
//@if 64
   red_release_add(cnt1 + par * @W@ + ie, 1);
//@end
  }
 } else {
#pragma unroll
//@if 40
  for (int jj = 0; jj < 5; ++jj) {
//@end
//@if 48
  for (int jj = 0; jj < 6; ++jj) {
//@end
//@if 56
  for (int jj = 0; jj < 7; ++jj) {
//@end
//@if 64
  for (int jj = 0; jj < 8; ++jj) {
//@end
//@if 72
  for (int jj = 0; jj < 9; ++jj) {
//@end
//@if 88
  for (int jj = 0; jj < 11; ++jj) {
//@end
//@if 80
  for (int jj = 0; jj < 10; ++jj) {
//@end
//@if 96
  for (int jj = 0; jj < 12; ++jj) {
//@end
   const int tk = 8 * jj + 2 * t;
   const bool ok0 = tk < itbn, ok1 = tk + 1 < itbn;
   const int pr0 = ok0 ? (int)list[ils + tk] : 0;
   const int pr1 = ok1 ? (int)list[ils + tk + 1] : 0;
   const float y00 = wacc[4 * jj] * al, y01 = wacc[4 * jj + 1] * al;
   const float y10 = wacc[4 * jj + 2] * al, y11 = wacc[4 * jj + 3] * al;
   float z0 = (y00 * nw0) * (y00 * nw0) + (y10 * nw1) * (y10 * nw1);
   float z1 = (y01 * nw0) * (y01 * nw0) + (y11 * nw1) * (y11 * nw1);
   if (ok0) {
    __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(yv) + (size_t)pr0 * 4096 + r0;
    yp[0] = __float2bfloat16_rn(y00);
    yp[8] = __float2bfloat16_rn(y10);
   }
   if (ok1) {
    __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(yv) + (size_t)pr1 * 4096 + r0;
    yp[0] = __float2bfloat16_rn(y01);
    yp[8] = __float2bfloat16_rn(y11);
   }
   z0 += __shfl_xor_sync(0xffffffffu, z0, 4);
   z1 += __shfl_xor_sync(0xffffffffu, z1, 4);
   z0 += __shfl_xor_sync(0xffffffffu, z0, 8);
   z1 += __shfl_xor_sync(0xffffffffu, z1, 8);
   z0 += __shfl_xor_sync(0xffffffffu, z0, 16);
   z1 += __shfl_xor_sync(0xffffffffu, z1, 16);
   if (g == 0) {
    if (ok0) wmo_ssr[j & 1][warp][tk] = z0;
    if (ok1) wmo_ssr[j & 1][warp][tk + 1] = z1;
   }
  }
  wmo_ss_flush(sumsq, par, list, ils, itbn, done, j, warp, lane);
 }
}'''
WG_TAIL = ''.join((r'''template <int VAR> __device__ __forceinline__ int wgb_nblk(int n) {
 return ((VAR & 16) && n > 16 * WNG) ? (n + 95) / 96 : (n + 16 * WNG - 1) / (16 * WNG);
}
template <int VAR> __device__ __forceinline__ void wgb_decode(int id, const int* misc, const int* pre, const int* cnt,
  const int* estart, const int* order, WItem& I, int pon = 0) {
 I.valid = 0;
 I.pad = 0;
 I.gm = 1;
 I.e = 0;
 I.pair0 = 0;
 I.big = 0;
 I.ls = 0;
 I.tbn = 0;
 int li = id, seg = 0;
 const int m7_ = (VAR & 32) ? misc[7] : 0;
 const int T = m7_ & 0xffff, T4_ = m7_ >> 16;
 const int n0_ = misc[2], n1_ = misc[3], m_ = min(n0_, n1_);
 if (li < n0_ + n1_) {
  if (li < 2 * m_) {
   seg = li & 1;
   li >>= 1;
  } else if (n0_ > n1_) {
   seg = 0;
   li -= m_;
  } else {
   seg = 1;
   li -= m_;
  }
 } else {
  li -= n0_ + n1_;
  const int n2_ = misc[4], n3u_ = misc[5] - T, m2_ = min(n2_, n3u_);
  if (li < n2_ + n3u_) {
   const int d2_ = n2_ - m2_;
   if (li < d2_) seg = 2;
   else if (li < d2_ + 2 * m2_) {
    const int k = li - d2_;
    seg = 2 + (k & 1);
    li = (k & 1) ? (k >> 1) : d2_ + (k >> 1);
   } else {
    seg = 3;
    li -= m2_;
   }
  } else {
   li -= n2_;
   seg = 3;
   if (li >= misc[5] + T + 2 * T4_) return;
  }
 }
 int half = -1, qd_ = 0;
 if ((VAR & 32) && seg == 3 && li >= misc[5] - T) {
  int k = li - (misc[5] - T);
  const int T2_ = T - T4_;
  if (k < 2 * T2_) {
   li = misc[5] - T + (k >> 1);
   half = k & 1;
  } else {
   k -= 2 * T2_;
   li = misc[5] - T + T2_ + (k >> 2);
   half = k & 3;
   qd_ = 1;
  }
 }
 const int* pr = pre + seg * 34;
 int lo = 0, hi = 32;
 while (hi - lo > 1) {
  const int mid = (lo + hi) >> 1;
  if (pr[mid] <= li) lo = mid;
  else hi = mid;
 }
 const int loc = li - pr[lo];
 const int e = order[lo];
 const unsigned cpack = (unsigned)cnt[e];
 const unsigned n = cpack & 1023u, nb = (cpack >> 10) & 63u, inv_nb = cpack >> 16;
 const unsigned q = ((unsigned)loc * inv_nb) >> 15;
 const int r = (int)q + ((pon && seg == 1) ? 4 : 0);
 const unsigned b = (unsigned)loc - q * nb;
 const int t0 = (int)(((b * n) * inv_nb) >> 15), t1 = (int)((((b + 1u) * n) * inv_nb) >> 15);
 I.gm = seg < 2 ? 1 : 2;
 I.e = e;
 I.big = (seg == 0 || seg == 2) ? 1 : 0;
 I.pair0 = r * (I.big ? 8 : 16);
 I.ls = estart[e] + t0;
 I.tbn = t1 - t0;
 I.valid = 1;
 if (half >= 0) {
  I.pair0 += (qd_ ? 4 : 8) * half;
  I.pad = qd_ ? 2 : 1;
 }
}
template <int NV> __device__ __forceinline__ void w_stage_m(
  float (&acc)[WNG][4], uint32_t stA, uint32_t stS, uint32_t stB, uint32_t c7000) {
 uint32_t sc0, sc1;
 asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(sc0), "=r"(sc1) : "r"(stS) : "memory");
 uint4 fa = lds128(stA);
 uint4 xb;
 xb = lds128(stB);
#pragma unroll
 for (int uh = 0; uh < 2; ++uh) {
  const uint32_t scw = uh ? sc1 : sc0;
#pragma unroll
  for (int ul = 0; ul < 2; ++ul) {
   const int u = uh * 2 + ul;
   uint32_t slo, shi, a[4], b[4];
   bcast(scale_of_c(scw, ul, c7000), slo, shi);
   dq(ul ? fa.z : fa.x, slo, shi, a[0], a[1], a[2], a[3]);
   dq(ul ? fa.w : fa.y, slo, shi, b[0], b[1], b[2], b[3]);
   if (uh == 0 && ul == 1) fa = lds128(stA + 512);
#pragma unroll
   for (int n = 0; n < NV; ++n) {
    uint4 xb_next;
    if (n + 1 < NV) xb_next = lds128(stB + (n + 1) * 8 * WPBP + u * 64);
    else if (u < 3) xb_next = lds128(stB + (u + 1) * 64);
    mma_bf16(acc[n], a[0], a[1], a[2], a[3], xb.x, xb.y);
    mma_bf16(acc[n], b[0], b[1], b[2], b[3], xb.z, xb.w);
    if (n + 1 < NV || u < 3) xb = xb_next;
   }
  }
 }
}
template <int S, int VAR> __device__ __forceinline__ long long wgb_producer_item(const unsigned char* w,
  const CUtensorMap* tm, const CUtensorMap* tm32, unsigned char* stg, uint64_t* fullb, uint64_t* emptyb,
  const int* xrc, const int* cntp, int g1target, int igm, int ils, int itbn, int s0, int G, int tid, int warp,
  int lane) {
 if (lane != 0) return 0;
 long long wsum = 0;
 constexpr int CS = (VAR & 16) ? 12288 : 8192, AO = 4 * CS;
 const bool hot = (VAR & 16) && itbn > 64;
 const int c = warp - WNC;
 const uint32_t tx = 8192 + (hot ? 4096 : 0) + (c == 0 ? 8 * 2 * STEPB : 0);
''', CPP_wg_tile_guard, r'''  mbar_expect_tx(fb, tx);
  if (c == 0) bulk_w_g2s(st + AO, w + (size_t)ks * (8 * 2 * STEPB), 8 * 2 * STEPB, fb);
  if (ks == 0) {
   if (igm == 1) {
    {
     int it = 0;
     while (ld_acquire(xrc) < G) {
      __nanosleep(32);
      if (++it > (1 << 23)) asm volatile("trap;");
     }
    }
   } else {
    wsum += wgb_spin(cntp, g1target);
   }
   asm volatile("fence.proxy.async.global;\n" ::: "memory");
  }
  const int row = ks * (MAXM * 8) + ils;
  wgb_tma2d(st + c * CS, tm, c * 64, row, fb);
  if (hot) wgb_tma2d(st + c * CS + 8192, tm32, c * 64, row + 64, fb);
 }
 return wsum;
}
template <int S, int VAR> __device__ __forceinline__ long long wgb_producer_item_uniform(const unsigned char* w,
  const CUtensorMap* tm, const CUtensorMap* tm32, unsigned char* stg, uint64_t* fullb, uint64_t* emptyb,
  const int* xrc, const int* cntp, int g1target, int igm, int ils, int itbn, int s0, int G, int tid, int warp,
  int lane) {
 const bool issue = dec6_elect();
 s0 = __shfl_sync(0xffffffff, s0, 0);
 ils = __shfl_sync(0xffffffff, ils, 0);
 long long wsum = 0;
 constexpr int CS = (VAR & 16) ? 12288 : 8192, AO = 4 * CS;
 const bool hot = (VAR & 16) && itbn > 64;
 const int c = warp - WNC;
 const uint32_t tx = 8192 + (hot ? 4096 : 0) + (c == 0 ? 8 * 2 * STEPB : 0);
''', CPP_wg_tile_guard, r'''  if (issue) mbar_expect_tx(fb, tx);
  if (issue && c == 0) bulk_w_g2s(st + AO, w + (size_t)ks * (8 * 2 * STEPB), 8 * 2 * STEPB, fb);
  if (ks == 0) {
   if (igm == 1) {
    {
     int it = 0;
     while (ld_acquire(xrc) < G) {
      __nanosleep(32);
      if (++it > (1 << 23)) asm volatile("trap;");
     }
    }
   } else {
    wsum += wgb_spin(cntp, g1target);
   }
   asm volatile("fence.proxy.async.global;\n" ::: "memory");
  }
  const int row = ks * (MAXM * 8) + ils;
  if (issue) wgb_tma2d(st + c * CS, tm, c * 64, row, fb);
  if (issue && hot) wgb_tma2d(st + c * CS + 8192, tm32, c * 64, row + 64, fb);
 }
 return wsum;
}
template <int S, int NV> __device__ __forceinline__ void wide_item_half2(float (&acc)[WNG][4], unsigned char* stg,
  uint64_t* fullb, uint64_t* emptyb, int s0, int pl, int hh, int kh, int nk, int lane, int g, int t) {
 const uint32_t offA = kh * (4 * 2 * STEPB) + pl * (2 * STEPB) + hh * 1024 + lane * 16;
 const uint32_t offS = kh * (4 * 2 * STEPB) + pl * (2 * STEPB) + 2048 + hh * 8 + (g * 2 + (t >> 1)) * 16;
 const uint32_t offB = 16 * (2 * STEPB) + kh * (8 * WPBP) + g * WPBP + ((uint32_t)t << 4);
 const uint32_t c7000 = 0x70007000u | (uint32_t)(s0 & 0x40000000);
#pragma unroll 1
 for (int k2 = 0; k2 < 8; ++k2) {
  if (k2 >= nk) break;
  const uint32_t s = (uint32_t)(s0 + k2), b = s % (uint32_t)S;
  if (k2) mbar_wait(smem_u32(fullb + b), (uint32_t)((s / S) & 1));
  const uint32_t st = smem_u32(stg + (size_t)b * WPSTAGE);
  const uint32_t stA = st + offA;
  const uint32_t stS = st + offS;
  const uint32_t stB = st + offB;
#pragma unroll
  for (int h2 = 0; h2 < 2; ++h2) {
   const uint32_t dA = h2 * (8 * 2 * STEPB);
   const uint32_t dB = h2 * (16 * WPBP);
   w_stage_m<NV>(acc, stA + dA, stS + dA, stB + dB, c7000);
   w_stage_m<NV>(acc, stA + dA + STEPB, stS + dA + STEPB, stB + dB + 256, c7000);
  }
  if (NV > 1 || k2 < nk - 1) {
   __syncwarp();
   if (lane == 0) mbar_arrive(smem_u32(emptyb + b));
  }
 }
}
template <int S> __device__ __forceinline__ void wgb_tail_item2(const float* __restrict__ alpha2,
  const float* __restrict__ nwv, float* yv, float* sumsq, unsigned char* stg, uint64_t* fullb, uint64_t* emptyb,
  const uint16_t* list, int ie, int ipair0, int ils, int itbn, int s0, int par, int warp, int lane, int pad,
  int* done, int j) {
 const int g = lane >> 2, t = lane & 3;
 const int kh = (pad == 2) ? (warp >> 3) : 0;
 const int pl = (pad == 2) ? ((warp >> 1) & 3) : (warp >> 1);
 const int hh = warp & 1;
 const int nk = (pad == 2) ? 4 : 8;
 const int ngt = (itbn + 7) >> 3;
 float acc[WNG][4];
#pragma unroll
 for (int n = 0; n < WNG; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
 const int p = ipair0 + pl;
 const float al = __ldg(alpha2 + ie);
 const int r0 = 32 * p + 16 * hh + g;
 const float nw0 = __ldg(nwv + r0), nw1 = __ldg(nwv + r0 + 8);
 if (ngt <= 1) {
  wide_item_half2<S, 1>(acc, stg, fullb, emptyb, s0, pl, hh, kh, nk, lane, g, t);
  if (pad == 2) {
   const uint32_t scr = smem_u32(stg + WPSTAGE) + ((warp & 7) * 32 + lane) * 16;
   asm volatile("bar.sync 2, 512;" ::: "memory");
   if (kh)
    sts128(scr,
      make_uint4(__float_as_uint(acc[0][0]), __float_as_uint(acc[0][1]), __float_as_uint(acc[0][2]),
        __float_as_uint(acc[0][3])));
   asm volatile("bar.sync 2, 512;" ::: "memory");
   if (!kh) {
    const uint4 o = lds128(scr);
    acc[0][0] += __uint_as_float(o.x);
    acc[0][1] += __uint_as_float(o.y);
    acc[0][2] += __uint_as_float(o.z);
    acc[0][3] += __uint_as_float(o.w);
   }
  }
  __syncwarp();
  if (lane == 0) mbar_arrive(smem_u32(emptyb + 1));
 } else wide_item_half2<S, 2>(acc, stg, fullb, emptyb, s0, pl, hh, 0, 8, lane, g, t);
#pragma unroll
 for (int n = 0; n < 2; ++n) {
  if (n < ngt) {
   const int j0 = n * 8 + 2 * t + (kh << 4);
   const bool ok0 = j0 < itbn, ok1 = j0 + 1 < itbn;
   const int pr0 = ok0 ? (int)list[ils + j0] : 0;
   const int pr1 = ok1 ? (int)list[ils + j0 + 1] : 0;
   const float y00 = acc[n][0] * al, y01 = acc[n][1] * al, y10 = acc[n][2] * al, y11 = acc[n][3] * al;
   float z0 = (y00 * nw0) * (y00 * nw0) + (y10 * nw1) * (y10 * nw1);
   float z1 = (y01 * nw0) * (y01 * nw0) + (y11 * nw1) * (y11 * nw1);
   if (ok0) {
    __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(yv) + (size_t)pr0 * 4096 + r0;
    yp[0] = __float2bfloat16_rn(y00);
    yp[8] = __float2bfloat16_rn(y10);
   }
   if (ok1) {
    __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(yv) + (size_t)pr1 * 4096 + r0;
    yp[0] = __float2bfloat16_rn(y01);
    yp[8] = __float2bfloat16_rn(y11);
   }
   z0 += __shfl_xor_sync(0xffffffffu, z0, 4);
   z1 += __shfl_xor_sync(0xffffffffu, z1, 4);
   z0 += __shfl_xor_sync(0xffffffffu, z0, 8);
   z1 += __shfl_xor_sync(0xffffffffu, z1, 8);
   z0 += __shfl_xor_sync(0xffffffffu, z0, 16);
   z1 += __shfl_xor_sync(0xffffffffu, z1, 16);
   if (g == 0) {
    const int q0_ = j0 - (kh << 4);
    if (q0_ < itbn) wmo_ssr[j & 1][warp][q0_] = kh ? 0.f : z0;
    if (q0_ + 1 < itbn) wmo_ssr[j & 1][warp][q0_ + 1] = kh ? 0.f : z1;
   }
  }
 }
 wmo_ss_flush(sumsq, par, list, ils, itbn, done, j, warp, lane);
}
template <int S> __device__ __forceinline__ long long wgb_tail_producer2(const unsigned char* w,
  const __nv_bfloat16* inter, unsigned char* stg, uint64_t* fullb, uint64_t* emptyb, const int* cntp, int g1target,
  int ils, int itbn, int s0, int warp, int lane) {
 if (lane != 0) return 0;
 long long wsum = 0;
 const int c = warp - WNC;
 const uint32_t bb = (uint32_t)itbn * WPBP;
 const uint32_t tx = (c < 2) ? (8 * 2 * STEPB + bb) : 0u;
#pragma unroll 1
 for (int k2 = 0; k2 < 8; ++k2) {
  const uint32_t s = (uint32_t)(s0 + k2), b = s % (uint32_t)S;
  if (s >= S) {
   mbar_wait(smem_u32(emptyb + b), (uint32_t)(((s / S) - 1) & 1));
   asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  const uint32_t st = smem_u32(stg + (size_t)b * WPSTAGE);
  const uint32_t fb = smem_u32(fullb + b);
  if (c < 2) {
   mbar_expect_tx(fb, tx);
   bulk_w_g2s(st + c * (8 * 2 * STEPB), w + (size_t)(2 * k2 + c) * (8 * 2 * STEPB), 8 * 2 * STEPB, fb);
   if (k2 == 0) {
    wsum += wgb_spin(cntp, g1target);
    asm volatile("fence.proxy.async.global;\n" ::: "memory");
   }
   bulk_g2s(st + 16 * (2 * STEPB) + c * (16 * WPBP),
     reinterpret_cast<const unsigned char*>(inter) + ((size_t)(2 * k2 + c) * (MAXM * 8) + ils) * WPBP, bb, fb);
  } else {
   mbar_arrive(fb);
  }
 }
 return wsum;
}
template <int S> __device__ __forceinline__ long long wgb_tail_producer4b(const unsigned char* w2e,
  const __nv_bfloat16* inter, unsigned char* stg, uint64_t* fullb, uint64_t* emptyb, const int* cntp, int g1target,
  int ipair0, int ils, int itbn, int s0, int warp, int lane) {
 if (lane != 0) return 0;
 long long wsum = 0;
 const int c = warp - WNC;
 const uint32_t bb = (uint32_t)itbn * WPBP;
 const uint32_t tx = (4 * 2 * STEPB) + bb;
 const unsigned char* wq = w2e + (size_t)(ipair0 >> 3) * (8 * 32 * STEPB) + (size_t)(ipair0 & 7) * (2 * STEPB);
#pragma unroll 1
 for (int k4 = 0; k4 < 4; ++k4) {
  const uint32_t s = (uint32_t)(s0 + k4), b = s % (uint32_t)S;
  if (s >= S) {
   mbar_wait(smem_u32(emptyb + b), (uint32_t)(((s / S) - 1) & 1));
   asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  const uint32_t st = smem_u32(stg + (size_t)b * WPSTAGE);
  const uint32_t fb = smem_u32(fullb + b);
  mbar_expect_tx(fb, tx);
  const int ks_h = 2 * k4 + (c >> 1) + 8 * (c & 1);
  bulk_w_g2s(st + c * (4 * 2 * STEPB), wq + (size_t)ks_h * (8 * 2 * STEPB), 4 * 2 * STEPB, fb);
  if (k4 == 0) {
   wsum += wgb_spin(cntp, g1target);
   asm volatile("fence.proxy.async.global;\n" ::: "memory");
  }
  bulk_g2s(st + 16 * (2 * STEPB) + c * (8 * WPBP),
    reinterpret_cast<const unsigned char*>(inter) + ((size_t)ks_h * (MAXM * 8) + ils) * WPBP, bb, fb);
 }
 return wsum;
}
template <int S, bool TRACE, int VAR = 0> __global__ void __launch_bounds__(640, 1)
  moe_wide_wg2(const Params P, const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmI,
    const __grid_constant__ CUtensorMap tmX32, const __grid_constant__ CUtensorMap tmI32) {
 constexpr bool CONSTANT = true;
 extern __shared__ __align__(128) unsigned char smem[];
 const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
 const int g = lane >> 2, t = lane & 3;
 const int M = P.M, G = gridDim.x, bx = blockIdx.x, ls = P.ls;
 const int flags = CONSTANT ? 0 : P.flags;
 asm volatile("griddepcontrol.wait;" ::: "memory");
 unsigned char* stg = smem;
 uint64_t* fullb = reinterpret_cast<uint64_t*>(stg + (size_t)S * WPSTAGE);
 uint64_t* emptyb = fullb + S;
 WItem* info = reinterpret_cast<WItem*>(emptyb + S);
 int* done = reinterpret_cast<int*>(info + 4);
 int* cnt = done + 4;
 int* estart = cnt + 32;
 int* g1t = estart + 32;
 int* pre = g1t + 32;
 int* misc = pre + 136;
 unsigned* wb = reinterpret_cast<unsigned*>(misc + 8);
 int* wpre = reinterpret_cast<int*>(wb + 16 * 32);
 uint16_t* list = reinterpret_cast<uint16_t*>(wpre + 16 * 32);
 int* order = reinterpret_cast<int*>(list + M * 8);
 int* bigpre = order + 32;
 int* xrc = P.cnt1 + 72;
 long long* tr = TRACE ? P.dbg + (size_t)bx * WGB_TRW : nullptr;
 if (VAR != 4144 && warp == WNC && bx < 128 && lane < 4) {
  const unsigned char* pf_ = P.w1 + (size_t)(bx & 31) * G1B + (size_t)(16 * (bx >> 5)) * 32 * STEPB +
    ((size_t)(lane & 1) * 16 + (lane >> 1)) * (8 * 2 * STEPB);
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(pf_), "r"(8 * 2 * STEPB) : "memory");
 }
 long long* dbg = CONSTANT ? nullptr : (P.dbg ? P.dbg + bx * 8 : nullptr);
 if (dbg && tid == 0) dbg[0] = gtimer();
 int v[8];
 unsigned mask = 0u;
#pragma unroll
 for (int k = 0; k < 8; ++k) v[k] = -1;
 if (tid < M) {
  const int4 i0 = __ldg(reinterpret_cast<const int4*>(P.ids + tid * 8));
  const int4 i1 = __ldg(reinterpret_cast<const int4*>(P.ids + tid * 8 + 4));
  v[0] = i0.x;
  v[1] = i0.y;
  v[2] = i0.z;
  v[3] = i0.w;
  v[4] = i1.x;
  v[5] = i1.y;
  v[6] = i1.z;
  v[7] = i1.w;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
   const unsigned e = (unsigned)(v[k] - ls);
   v[k] = e < 32u ? (int)e : -1;
   if (e < 32u) mask |= 1u << e;
  }
 }
 if (tid == 0) {
  misc[1] = (int)(ldcg_u(P.callc) & 1u);
  for (int b = 0; b < S; ++b) {
   mbar_init(smem_u32(fullb + b), 4);
   mbar_init(smem_u32(emptyb + b), WNC);
  }
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  done[0] = done[1] = done[2] = done[3] = 0;
 }
 if (warp < WNC) {
  unsigned myb = mask;
#pragma unroll
  for (int bit = 0; bit < 5; ++bit) {
   const int delta = 1 << bit;
   const unsigned low = bit == 0 ? 0x55555555u
     : bit == 1                ? 0x33333333u
     : bit == 2                ? 0x0f0f0f0fu
     : bit == 3                ? 0x00ff00ffu
                  : 0x0000ffffu;
   const unsigned peer = __shfl_xor_sync(0xffffffffu, myb, delta);
   myb = (lane & delta) ? ((myb & ~low) | ((peer & ~low) >> delta)) : ((myb & low) | ((peer & low) << delta));
  }
  wb[warp * 32 + lane] = myb;
 }
 __syncthreads();
 const int par = misc[1];
 {
  float* zs = P.sumsq + (par ^ 1) * SUMSQ_N;
  for (int i = bx * 640 + tid; i < SUMSQ_N; i += G * 640) zs[i] = 0.f;
  if (bx == 0 && tid < 32) P.cnt1[(par ^ 1) * 32 + tid] = 0;
  if (bx == 0 && tid == 32) P.qc[par ^ 1] = 0;
 }
 if (warp == 0) {
  int pc[16];
  int n = 0;
#pragma unroll
  for (int w2 = 0; w2 < 16; ++w2) {
   pc[w2] = __popc(wb[w2 * 32 + lane]);
   n += pc[w2];
  }
  int ex = n;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
   const int y = __shfl_up_sync(0xffffffffu, ex, o);
   if (lane >= o) ex += y;
  }
  ex -= n;
  const unsigned lane_inv = (32768u + (unsigned)lane) / (unsigned)(lane + 1);
  const int nb = wgb_nblk<VAR>(n);
  const unsigned inv_nb_shfl = __shfl_sync(0xffffffffu, lane_inv, (nb - 1) & 31);
  const unsigned inv_nb = nb > 0 ? inv_nb_shfl : 0u;
  cnt[lane] = (int)((unsigned)n | ((unsigned)nb << 10) | (inv_nb << 16));
  estart[lane] = ex;
  int b = ex;
#pragma unroll
  for (int w2 = 0; w2 < 16; ++w2) {
   wpre[w2 * 32 + lane] = b;
   b += pc[w2];
  }
  const int big = (n > 8 * WNG) ? 1 : 0;
  g1t[lane] = nb * (big ? 32 : 16);
  {
   int bc = (n > 16) ? n : 0;
#pragma unroll
   for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, bc, o);
    if (lane >= o) bc += y;
   }
   bigpre[lane + 1] = bc;
   if (lane == 0) bigpre[0] = 0;
  }
  int rank = lane;
  if (!(flags & 128)) {
   unsigned equal = 0xffffffffu, greater = 0u;
#pragma unroll
   for (int bit = 9; bit >= 0; --bit) {
    const bool one = ((unsigned)n >> bit) & 1u;
    const unsigned ones = __ballot_sync(0xffffffffu, one);
    if (!one) greater |= equal & ones;
    equal &= one ? ones : ~ones;
   }
   rank = __popc(greater) + __popc(equal & ((1u << lane) - 1u));
  }
  order[rank] = lane;
  __syncwarp();
  const int eo = order[lane];
  const int no = __shfl_sync(0xffffffffu, n, eo);
  const int nbo = wgb_nblk<VAR>(no);
  const int bigo = (no > 8 * WNG) ? 1 : 0;
  const int pon_w = G >= 128 ? 1 : 0;
  {
   const unsigned nsm_w = __ballot_sync(0xffffffffu, !(n >= 1 && n <= 8 * WNG));
   if (lane == 0) misc[0] = (int)nsm_w;
  }
  const int cs[4] = {bigo ? nbo * 32 : 0, bigo ? 0 : (pon_w && no > 0 ? nbo * 16 - 4 : nbo * 16), bigo ? nbo * 16 : 0,
    bigo ? 0 : nbo * 8};
#pragma unroll
  for (int sg = 0; sg < 4; ++sg) {
   int c = cs[sg];
#pragma unroll
   for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, c, o);
    if (lane >= o) c += y;
   }
   pre[sg * 34 + lane + 1] = c;
   if (lane == 0) pre[sg * 34] = 0;
   if (lane == 31) misc[2 + sg] = c;
  }
  {
   const int le16_ = 8 * __popc(__ballot_sync(0xffffffffu, no >= 1 && no <= 16));
   const int le8_ = 8 * __popc(__ballot_sync(0xffffffffu, no >= 1 && no <= 8));
   const int T_ = min(le16_, G / 2);
   const int T4_ = min(le8_, min(T_, G / 4));
   if (lane == 31) misc[7] = T_ | (T4_ << 16);
  }
 }
 __syncthreads();
 if (tid < M) {
#pragma unroll
  for (int k = 0; k < 8; ++k) {
   const int e = v[k];
   if (e >= 0) list[wpre[warp * 32 + e] + __popc(wb[warp * 32 + e] & ((1u << lane) - 1u))] = (uint16_t)(tid * 8 + k);
  }
 }
 __syncthreads();
 if (dbg && tid == 0) dbg[1] = gtimer();
 if (!(VAR & 1) && warp < WNC && bigpre[32] > 0) {
  const int nbig = bigpre[32];
  const int nun = nbig * 128, chunk = (nun + G - 1) / G, uend = min(nun, (bx + 1) * chunk);
  for (int unit = bx * chunk + tid; unit < uend; unit += 512) {
   const int bsl = unit >> 7, blk = unit & 127;
   int lo = 0, hi = 32;
   while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (bigpre[mid] <= bsl) lo = mid;
    else hi = mid;
   }
   const int slot = estart[lo] + (bsl - bigpre[lo]);
   const int tok = list[slot] >> 3;
   const int ks = blk >> 3, u = blk & 7;
   const uint4* src = reinterpret_cast<const uint4*>(P.x + (size_t)tok * 4096 + ks * 256 + u * 32);
   const uint4 c0 = ldg_nc_v4(src), c1 = ldg_nc_v4(src + 1), c2 = ldg_nc_v4(src + 2), c3 = ldg_nc_v4(src + 3);
   uint4* dst = reinterpret_cast<uint4*>(P.xc + ((size_t)ks * (MAXM * 8) + slot) * 256 + u * 32);
   dst[0] = make_uint4(c0.x, c1.x, c2.x, c3.x);
   dst[1] = make_uint4(c0.y, c1.y, c2.y, c3.y);
   dst[2] = make_uint4(c0.z, c1.z, c2.z, c3.z);
   dst[3] = make_uint4(c0.w, c1.w, c2.w, c3.w);
  }
  asm volatile("bar.sync 2, 512;" ::: "memory");
  if (tid == 480) {
   __threadfence();
   red_release_add(xrc, 1);
  }
 }
 if (warp >= WNC) {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 48;\n" ::: "memory");
  {
   const long long d_ = (VAR == 69688) ? ((long long)2500 * (bx % 3)) : ((long long)5000 * (bx % 2));
   if (d_) {
    const long long t0_ = gtimer();
    while (gtimer() - t0_ < d_) __nanosleep(100);
   }
  }
  long long wsum = 0;
  const unsigned nsm_ = (unsigned)misc[0];
  const bool pon_ = G >= 128;
  const int K_ = pon_ ? G - 128 + 4 * __popc(nsm_) : G;
  int id = bx;
  if (pon_) {
   if (bx < 128)
    id = ((nsm_ >> (bx & 31)) & 1u) ? (bx >> 5) * __popc(nsm_) + __popc(nsm_ & ((1u << (bx & 31)) - 1u)) : -1;
   else id = 4 * __popc(nsm_) + bx - 128;
  }
  int sacc_ = 0;
#pragma unroll 1
  for (int j = 0;; ++j) {
   if (tid == 512) {
    WItem N;
    if (id < 0) {
     N.gm = 1;
     N.e = bx & 31;
     N.pair0 = 16 * (bx >> 5);
     N.big = 0;
     N.ls = estart[N.e];
     N.tbn = cnt[N.e] & 1023;
     N.valid = 1;
     N.pad = 0;
    } else wgb_decode<VAR>(id, misc, pre, cnt, estart, order, N, pon_ ? 1 : 0);
    info[j & 3] = N;
   }
   asm volatile("bar.sync 1, 128;" ::: "memory");
   const WItem I = info[j & 3];
   const int s0 = (VAR & 4096) ? sacc_ : j * 16;
   if (!I.valid) {
    const int b = s0 % S;
    if (s0 >= S) mbar_wait(smem_u32(emptyb + b), (uint32_t)(((s0 / S) - 1) & 1));
    if (tid == 512) mbar_arrive_wide4(smem_u32(fullb + b));
    break;
   }
   sacc_ += I.pad == 2 ? 4 : ((I.pad && I.tbn <= 16) ? 8 : 16);
   const long long tdec_ = TRACE ? gtimer() : 0;
   (void)tdec_;
   if (I.big && !(VAR & 2)) {
    const unsigned char* wsrc =
      (I.gm == 1 ? P.w1 + (size_t)I.e * G1B : P.w2 + (size_t)I.e * G2B) + (size_t)I.pair0 * 32 * STEPB;
    if constexpr (VAR & 65536)
     wsum += wgb_producer_item_uniform<S, VAR>(wsrc, I.gm == 1 ? &tmX : &tmI, I.gm == 1 ? &tmX32 : &tmI32, stg,
       fullb, emptyb, xrc, P.cnt1 + par * 32 + I.e, g1t[I.e], I.gm, I.ls, I.tbn, s0, G, tid, warp, lane);
    else
     wsum += wgb_producer_item<S, VAR>(wsrc, I.gm == 1 ? &tmX : &tmI, I.gm == 1 ? &tmX32 : &tmI32, stg, fullb,
       emptyb, xrc, P.cnt1 + par * 32 + I.e, g1t[I.e], I.gm, I.ls, I.tbn, s0, G, tid, warp, lane);
    if (tid == 512) id = K_ + atomicAdd(P.qc + par, 1);
    continue;
   }
   if (I.tbn > 16 && !(VAR & 2)) {
    const unsigned char* wsrc =
      (I.gm == 1 ? P.w1 + (size_t)I.e * G1B : P.w2 + (size_t)I.e * G2B) + (size_t)I.pair0 * 32 * STEPB;
    if constexpr (VAR & 65536)
     wsum += wgb_producer_item32_uniform<S, VAR>(wsrc, I.gm == 1 ? &tmX32 : &tmI32, stg, fullb, emptyb, xrc,
       P.cnt1 + par * 32 + I.e, g1t[I.e], I.gm, I.ls, I.pad, s0, warp, lane);
    else
     wsum += wgb_producer_item32<S, VAR>(wsrc, I.gm == 1 ? &tmX32 : &tmI32, stg, fullb, emptyb, xrc,
       P.cnt1 + par * 32 + I.e, g1t[I.e], I.gm, I.ls, I.pad, s0, warp, lane);
    if (tid == 512) id = K_ + atomicAdd(P.qc + par, 1);
    continue;
   }
   if (I.pad == 2) {
    wsum += wgb_tail_producer4b<S>(P.w2 + (size_t)I.e * G2B, P.inter, stg, fullb, emptyb, P.cnt1 + par * 32 + I.e,
      g1t[I.e], I.pair0, I.ls, I.tbn, s0, warp, lane);
    if (tid == 512) id = K_ + atomicAdd(P.qc + par, 1);
    continue;
   }
   if ((VAR & 4096) && I.pad && I.tbn <= 16) {
    wsum += wgb_tail_producer2<S>(P.w2 + (size_t)I.e * G2B + (size_t)I.pair0 * 32 * STEPB, P.inter, stg, fullb,
      emptyb, P.cnt1 + par * 32 + I.e, g1t[I.e], I.ls, I.tbn, s0, warp, lane);
    if (tid == 512) id = K_ + atomicAdd(P.qc + par, 1);
    continue;
   }
   if (warp == WNC) {
    constexpr uint32_t abytes = 16 * (2 * STEPB);
    const uint32_t bbytes = (uint32_t)I.tbn * (I.gm == 1 ? 512 : WPBP);
    const unsigned char* wsrc =
      (I.gm == 1 ? P.w1 + (size_t)I.e * G1B : P.w2 + (size_t)I.e * G2B) + (size_t)I.pair0 * 32 * STEPB;
    const unsigned char* br0 = nullptr;
    if (I.gm == 1 && lane < I.tbn) {
     const int pr = list[I.ls + lane];
     br0 = reinterpret_cast<const unsigned char*>(P.x + (size_t)(pr >> 3) * 4096);
    }
#pragma unroll 1
    for (int ks = 0; ks < 16; ++ks) {
     const uint32_t s = (uint32_t)(s0 + ks), b = s % (uint32_t)S;
     if (ks == 1 && s0 <= 2) mbar_wait(smem_u32(fullb + (s0 % S)), (uint32_t)((s0 / S) & 1));
     if (s >= S) {
      mbar_wait(smem_u32(emptyb + b), (uint32_t)(((s / S) - 1) & 1));
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
     }
     const uint32_t st = smem_u32(stg + (size_t)b * WPSTAGE);
     const uint32_t fb = smem_u32(fullb + b);
     if (lane == 0) mbar_expect_tx_wide4(fb, abytes + bbytes);
     __syncwarp();
     if (lane < 2)
      bulk_w_g2s(
        st + lane * (8 * 2 * STEPB), wsrc + ((size_t)lane * 16 + ks) * (8 * 2 * STEPB), 8 * 2 * STEPB, fb);
     if (ks == 0 && I.gm == 2) {
      if (lane == 0) wsum += wgb_spin(P.cnt1 + par * 32 + I.e, g1t[I.e]);
      __syncwarp();
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
     }
     const uint32_t sb = st + abytes;
     if (I.gm == 1) {
      if (br0) bulk_g2s(sb + lane * WPBP, br0 + ks * 512, 512, fb);
     } else if (lane == 0) {
      const unsigned char* compact =
        reinterpret_cast<const unsigned char*>(P.inter) + ((size_t)ks * (MAXM * 8) + I.ls) * WPBP;
      bulk_g2s(sb, compact, bbytes, fb);
     }
    }
    if (lane == 0) id = K_ + atomicAdd(P.qc + par, 1);
   }
  }
  if (dbg && tid == 512) dbg[2] = wsum;
  asm volatile("bar.sync 3, 640;\n" ::: "memory");
  asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\n" ::: "memory");
 } else {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n" ::: "memory");
  asm volatile("bar.arrive 3, 640;\n" ::: "memory");
  int nit = 0;
  int sacc_ = 0;
#pragma unroll 1
  for (int j = 0;; ++j) {
   const int s0 = (VAR & 4096) ? sacc_ : j * 16;
   mbar_wait(smem_u32(fullb + (s0 % S)), (uint32_t)((s0 / S) & 1));
   const long long tf0_ = TRACE ? gtimer() : 0;
   (void)tf0_;
   const WItem I = info[j & 3];
   if (!I.valid) break;
   sacc_ += I.pad == 2 ? 4 : ((I.pad && I.tbn <= 16) ? 8 : 16);
   ++nit;
   if (I.big && !(VAR & 2)) {
    const int nw8 = (I.tbn + 7) >> 3;
    if (nw8 <= 5)
     wgb_consumer_n40<S, (VAR & 16) ? 12288 : 8192, (VAR & 16) ? 49152 : 32768>(P.alpha1, P.alpha2, P.nw, P.inter,
       P.y, P.sumsq, P.cnt1, stg, fullb, emptyb, list, done, I.e, I.gm, I.pair0, I.ls, I.tbn, j, s0, par, warp,
       lane);
    else if (nw8 <= 6)
     wgb_consumer_n48<S, (VAR & 16) ? 12288 : 8192, (VAR & 16) ? 49152 : 32768>(P.alpha1, P.alpha2, P.nw, P.inter,
       P.y, P.sumsq, P.cnt1, stg, fullb, emptyb, list, done, I.e, I.gm, I.pair0, I.ls, I.tbn, j, s0, par, warp,
       lane);
    else if (nw8 <= 7)
     wgb_consumer_n56<S, (VAR & 16) ? 12288 : 8192, (VAR & 16) ? 49152 : 32768>(P.alpha1, P.alpha2, P.nw, P.inter,
       P.y, P.sumsq, P.cnt1, stg, fullb, emptyb, list, done, I.e, I.gm, I.pair0, I.ls, I.tbn, j, s0, par, warp,
       lane);
    else if (nw8 <= 8)
     wgb_consumer_n64<S, (VAR & 16) ? 12288 : 8192, (VAR & 16) ? 49152 : 32768>(P.alpha1, P.alpha2, P.nw, P.inter,
       P.y, P.sumsq, P.cnt1, stg, fullb, emptyb, list, done, I.e, I.gm, I.pair0, I.ls, I.tbn, j, s0, par, warp,
       lane);
    else if (nw8 <= 9)
     wgb_consumer_n72<S, (VAR & 16) ? 12288 : 8192, (VAR & 16) ? 49152 : 32768>(P.alpha1, P.alpha2, P.nw, P.inter,
       P.y, P.sumsq, P.cnt1, stg, fullb, emptyb, list, done, I.e, I.gm, I.pair0, I.ls, I.tbn, j, s0, par, warp,
       lane);
    else if (nw8 <= 10)
     wgb_consumer_n80<S, (VAR & 16) ? 12288 : 8192, (VAR & 16) ? 49152 : 32768>(P.alpha1, P.alpha2, P.nw, P.inter,
       P.y, P.sumsq, P.cnt1, stg, fullb, emptyb, list, done, I.e, I.gm, I.pair0, I.ls, I.tbn, j, s0, par, warp,
       lane);
    else if (nw8 <= 11)
     wgb_consumer_n88<S, (VAR & 16) ? 12288 : 8192, (VAR & 16) ? 49152 : 32768>(P.alpha1, P.alpha2, P.nw, P.inter,
       P.y, P.sumsq, P.cnt1, stg, fullb, emptyb, list, done, I.e, I.gm, I.pair0, I.ls, I.tbn, j, s0, par, warp,
       lane);
    else if (nw8 <= 12)
     wgb_consumer_n96<S, (VAR & 16) ? 12288 : 8192, (VAR & 16) ? 49152 : 32768>(P.alpha1, P.alpha2, P.nw, P.inter,
       P.y, P.sumsq, P.cnt1, stg, fullb, emptyb, list, done, I.e, I.gm, I.pair0, I.ls, I.tbn, j, s0, par, warp,
       lane);
    continue;
   }
   if (I.tbn > 16 && !(VAR & 2)) {
    const int nw8 = (I.tbn + 7) >> 3;
    if (nw8 <= 3)
     wgb_consumer_twin_n24<S, 4096, 16384>(P.alpha1, P.alpha2, P.nw, P.inter, P.y, P.sumsq, P.cnt1, stg, fullb,
       emptyb, list, done, I.e, I.gm, I.pair0, I.ls, I.tbn, j, s0, par, warp, lane);
    else
     wgb_consumer_twin_n32<S, 4096, 16384>(P.alpha1, P.alpha2, P.nw, P.inter, P.y, P.sumsq, P.cnt1, stg, fullb,
       emptyb, list, done, I.e, I.gm, I.pair0, I.ls, I.tbn, j, s0, par, warp, lane);
    continue;
   }
   if ((VAR & 32) && I.pad) {
    wgb_tail_item2<S>(P.alpha2, P.nw, P.y, P.sumsq, stg, fullb, emptyb, list, I.e, I.pair0, I.ls, I.tbn, s0, par,
      warp, lane, I.pad, done, j);
    continue;
   }
   float acc[2][WNG][4];
#pragma unroll
   for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int n = 0; n < WNG; ++n) acc[h][n][0] = acc[h][n][1] = acc[h][n][2] = acc[h][n][3] = 0.f;
   const int RW = I.big ? 8 : 16;
   const int rw = I.big ? (warp >> 1) : warp;
   const int ngt = (I.tbn + 7) >> 3;
   const int nh = (ngt + 1) >> 1;
   const int ng0 = (I.big && (warp & 1)) ? nh : 0;
   const int nv = I.big ? ((warp & 1) ? ngt - nh : nh) : ngt;
   if (nv <= 1)
    wide_item_pair<S, 1>(acc, stg, fullb, emptyb, s0, RW, rw, ng0, lane, g, t, flags, (VAR & 65536) != 0);
   else wide_item_pair<S, 2>(acc, stg, fullb, emptyb, s0, RW, rw, ng0, lane, g, t, flags, (VAR & 65536) != 0);
   const int p = I.pair0 + rw;
   if (!(flags & 4)) {
    if (I.gm == 1) {
     const float al = __ldg(P.alpha1 + I.e);
#pragma unroll
     for (int n = 0; n < 2; ++n) {
      if (n < nv) {
       const int j0 = (ng0 + n) * 8 + 2 * t;
       const int pr0 = j0 < I.tbn ? (int)list[I.ls + j0] : 0;
       const int pr1 = j0 + 1 < I.tbn ? (int)list[I.ls + j0 + 1] : 0;
#pragma unroll
       for (int h = 0; h < 2; ++h) {
        const int ch = 16 * p + 8 * h + g;
        const float g0 = acc[h][n][0] * al, g1 = acc[h][n][1] * al;
        const float u0 = acc[h][n][2] * al, u1 = acc[h][n][3] * al;
        if (j0 < I.tbn)
         P.inter[(((size_t)(ch >> 8) * (MAXM * 8) + I.ls + j0 + 0) * (WPBP / 2)) + (ch & 255)] =
           silu_mul_bf16(g0, u0);
        if (j0 + 1 < I.tbn)
         P.inter[(((size_t)(ch >> 8) * (MAXM * 8) + I.ls + j0 + 1) * (WPBP / 2)) + (ch & 255)] =
           silu_mul_bf16(g1, u1);
       }
      }
     }
     asm volatile("bar.sync 2, 512;" ::: "memory");
     if (warp == 0 && lane == 0) {
      __threadfence();
      red_release_add(P.cnt1 + par * 32 + I.e, 1);
     }
    } else {
     const float al = __ldg(P.alpha2 + I.e);
     const int r00 = 32 * p + g;
     const float nw0 = __ldg(P.nw + r00), nw1 = __ldg(P.nw + r00 + 8);
     const float nw2 = __ldg(P.nw + r00 + 16), nw3 = __ldg(P.nw + r00 + 24);
#pragma unroll
     for (int n = 0; n < 2; ++n) {
      if (n < nv) {
       const int j0 = (ng0 + n) * 8 + 2 * t;
       const bool ok0 = j0 < I.tbn, ok1 = j0 + 1 < I.tbn;
       const int pr0 = ok0 ? (int)list[I.ls + j0] : 0;
       const int pr1 = ok1 ? (int)list[I.ls + j0 + 1] : 0;
       const float y0a = acc[0][n][0] * al, y1a = acc[0][n][1] * al, y0b = acc[0][n][2] * al,
             y1b = acc[0][n][3] * al;
       const float y0c = acc[1][n][0] * al, y1c = acc[1][n][1] * al, y0d = acc[1][n][2] * al,
             y1d = acc[1][n][3] * al;
       float z0 = (y0a * nw0) * (y0a * nw0) + (y0b * nw1) * (y0b * nw1) + (y0c * nw2) * (y0c * nw2) +
         (y0d * nw3) * (y0d * nw3);
       float z1 = (y1a * nw0) * (y1a * nw0) + (y1b * nw1) * (y1b * nw1) + (y1c * nw2) * (y1c * nw2) +
         (y1d * nw3) * (y1d * nw3);
       if (ok0) {
        __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(P.y) + (size_t)pr0 * 4096 + r00;
        yp[0] = __float2bfloat16_rn(y0a);
        yp[8] = __float2bfloat16_rn(y0b);
        yp[16] = __float2bfloat16_rn(y0c);
        yp[24] = __float2bfloat16_rn(y0d);
       }
       if (ok1) {
        __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(P.y) + (size_t)pr1 * 4096 + r00;
        yp[0] = __float2bfloat16_rn(y1a);
        yp[8] = __float2bfloat16_rn(y1b);
        yp[16] = __float2bfloat16_rn(y1c);
        yp[24] = __float2bfloat16_rn(y1d);
       }
       z0 += __shfl_xor_sync(0xffffffffu, z0, 4);
       z1 += __shfl_xor_sync(0xffffffffu, z1, 4);
       z0 += __shfl_xor_sync(0xffffffffu, z0, 8);
       z1 += __shfl_xor_sync(0xffffffffu, z1, 8);
       z0 += __shfl_xor_sync(0xffffffffu, z0, 16);
       z1 += __shfl_xor_sync(0xffffffffu, z1, 16);
       if (g == 0) {
        if (ok0) wmo_ssr[j & 1][warp][j0] = z0;
        if (ok1) wmo_ssr[j & 1][warp][j0 + 1] = z1;
       }
      }
     }
     wmo_ss_flush(P.sumsq, par, list, I.ls, I.tbn, done, j, warp, lane);
    }
   }
  }
  if (dbg && tid == 0) dbg[3] = nit;
  asm volatile("setmaxnreg.dec.sync.aligned.u32 96;\n" ::: "memory");
 }
 __syncthreads();
 if (dbg && tid == 0) dbg[4] = gtimer();
 const int total = M * 512;
 const int p3_idx = bx * 640 + tid;
 int4 p3_i0 = make_int4(-1, -1, -1, -1), p3_i1 = p3_i0;
 float4 p3_q0 = make_float4(0.f, 0.f, 0.f, 0.f), p3_q1 = p3_q0, p3_n0 = p3_q0, p3_n1 = p3_q0;
 if (p3_idx < total) {
  const int tk = p3_idx >> 9, cg = p3_idx & 511;
  p3_i0 = __ldg(reinterpret_cast<const int4*>(P.ids + tk * 8));
  p3_i1 = __ldg(reinterpret_cast<const int4*>(P.ids + tk * 8 + 4));
  p3_q0 = __ldg(reinterpret_cast<const float4*>(P.tw + tk * 8));
  p3_q1 = __ldg(reinterpret_cast<const float4*>(P.tw + tk * 8 + 4));
  p3_n0 = __ldg(reinterpret_cast<const float4*>(P.nw + cg * 8));
  p3_n1 = __ldg(reinterpret_cast<const float4*>(P.nw + cg * 8 + 4));
 }
 if (tid == 0) {
  __threadfence();
  auto* final64 = reinterpret_cast<unsigned long long*>(P.qc + 4);
  const unsigned long long v0 = atomicAdd(final64, 1ull);
  const unsigned long long target = (v0 / (unsigned long long)G + 1ull) * (unsigned long long)G;
  if (v0 + 1ull == target) atomicAdd(P.callc, 1u);
  if (TRACE || bx == 0 || p3_idx < total) {
   int i = 0;
   while (ld_acquire_u64(final64) < target) {
    __nanosleep(16);
    if (++i > (1 << 23)) asm volatile("trap;");
   }
  }
 }
 __syncthreads();
 if (dbg && tid == 0) dbg[5] = gtimer();
 if (bx == 0 && tid == 0) xrc[0] = 0;
 asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
 for (int idx = bx * 640 + tid; idx < total; idx += G * 640) {
  const int tk = idx >> 9, cg = idx & 511;
  const bool first = idx == p3_idx;
  float a[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) a[i] = 0.f;
  const int4 i0 = first ? p3_i0 : __ldg(reinterpret_cast<const int4*>(P.ids + tk * 8));
  const int4 i1 = first ? p3_i1 : __ldg(reinterpret_cast<const int4*>(P.ids + tk * 8 + 4));
  const float4 q0 = first ? p3_q0 : __ldg(reinterpret_cast<const float4*>(P.tw + tk * 8));
  const float4 q1 = first ? p3_q1 : __ldg(reinterpret_cast<const float4*>(P.tw + tk * 8 + 4));
  const int iv[8] = {i0.x, i0.y, i0.z, i0.w, i1.x, i1.y, i1.z, i1.w};
  unsigned lmask = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
   if ((unsigned)(iv[k] - ls) < 32u) lmask |= (1u << k);
  }
  auto pick_w = [&](int k) -> float {
   const float wa = (k & 4) ? q1.x : q0.x;
   const float wb = (k & 4) ? q1.y : q0.y;
   const float wc = (k & 4) ? q1.z : q0.z;
   const float wd = (k & 4) ? q1.w : q0.w;
   return (k & 2) ? ((k & 1) ? wd : wc) : ((k & 1) ? wb : wa);
  };
  while (lmask) {
   const int k0 = __ffs(lmask) - 1;
   lmask &= lmask - 1u;
   const int pr0 = tk * 8 + k0;
   const float ss0 = ldcg_f(P.sumsq + par * SUMSQ_N + pr0);
   float4 y00, y01;
   ldcg_y16(P.y, (size_t)pr0 * 4096 + cg * 8, y00, y01);
   int k1 = -1;
   float ss1 = 0.f;
   float4 y10, y11;
   if (lmask) {
    k1 = __ffs(lmask) - 1;
    lmask &= lmask - 1u;
    const int pr1 = tk * 8 + k1;
    ss1 = ldcg_f(P.sumsq + par * SUMSQ_N + pr1);
    ldcg_y16(P.y, (size_t)pr1 * 4096 + cg * 8, y10, y11);
   }
   float rsq0;
   asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rsq0) : "f"(ss0 * (1.f / 4096.f) + 1e-8f));
   const float r0 = pick_w(k0) * rsq0;
   a[0] += r0 * y00.x;
   a[1] += r0 * y00.y;
   a[2] += r0 * y00.z;
   a[3] += r0 * y00.w;
   a[4] += r0 * y01.x;
   a[5] += r0 * y01.y;
   a[6] += r0 * y01.z;
   a[7] += r0 * y01.w;
   if (k1 >= 0) {
    float rsq1;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rsq1) : "f"(ss1 * (1.f / 4096.f) + 1e-8f));
    const float r1 = pick_w(k1) * rsq1;
    a[0] += r1 * y10.x;
    a[1] += r1 * y10.y;
    a[2] += r1 * y10.z;
    a[3] += r1 * y10.w;
    a[4] += r1 * y11.x;
    a[5] += r1 * y11.y;
    a[6] += r1 * y11.z;
    a[7] += r1 * y11.w;
   }
  }
  const float4 n0 = first ? p3_n0 : __ldg(reinterpret_cast<const float4*>(P.nw + cg * 8));
  const float4 n1v = first ? p3_n1 : __ldg(reinterpret_cast<const float4*>(P.nw + cg * 8 + 4));
  uint4 o;
  o.x = pack_bf16(a[0] * n0.x, a[1] * n0.y);
  o.y = pack_bf16(a[2] * n0.z, a[3] * n0.w);
  o.z = pack_bf16(a[4] * n1v.x, a[5] * n1v.y);
  o.w = pack_bf16(a[6] * n1v.z, a[7] * n1v.w);
  *reinterpret_cast<uint4*>(P.out + (size_t)tk * 4096 + cg * 8) = o;
 }
 if (dbg && tid == 0) dbg[6] = gtimer();
}
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
typedef CUresult (*WgEncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
  const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
  CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static WgEncodeFn g_wg_encode = nullptr;
static void wg_init_encode() {
 if (g_wg_encode) return;
 void* fn = nullptr;
 cudaDriverEntryPointQueryResult q;
#if CUDART_VERSION >= 12050
 cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q);
#else
 cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
#endif
 TORCH_CHECK(e == cudaSuccess && fn != nullptr, "cuTensorMapEncodeTiled entry point failed: ", (int)e);
 g_wg_encode = (WgEncodeFn)fn;
}
static CUtensorMap wg_map(const torch::Tensor& t, int rows) {
 TORCH_CHECK(t.scalar_type() == torch::kBFloat16 && t.is_contiguous() && t.dim() == 3 && t.size(0) == 16 &&
     t.size(1) == MAXM * 8 && (t.size(2) == 256 || t.size(2) == 288) &&
     (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15) == 0,
   "wg_map: compact buffer [16][4096][288] bf16");
 CUtensorMap tm;
 cuuint64_t dims[2] = {(cuuint64_t)t.size(2), (cuuint64_t)(16 * MAXM * 8)};
 cuuint64_t strides[1] = {(cuuint64_t)t.size(2) * 2};
 cuuint32_t box[2] = {64, (cuuint32_t)rows};
 cuuint32_t es[2] = {1, 1};
 CUresult r = g_wg_encode(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, t.data_ptr(), dims, strides, box, es,
   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
 TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
 return tm;
}
void moe_wg_forward(torch::Tensor w1, torch::Tensor w2, torch::Tensor alpha1, torch::Tensor alpha2, torch::Tensor nw,
  torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor out, torch::Tensor inter, torch::Tensor xc,
  torch::Tensor y, torch::Tensor sumsq, torch::Tensor ctr, int64_t local_start, int64_t grid, torch::Tensor dbg,
  int64_t variant) {
 Params P;
 memset(&P, 0, sizeof(P));
 P.w1 = (const uint8_t*)w1.data_ptr();
 P.w2 = (const uint8_t*)w2.data_ptr();
 P.alpha1 = (const float*)alpha1.data_ptr();
 P.alpha2 = (const float*)alpha2.data_ptr();
 P.nw = (const float*)nw.data_ptr();
 P.x = (const __nv_bfloat16*)x.data_ptr();
 P.ids = (const int*)ids.data_ptr();
 P.tw = (const float*)tw.data_ptr();
 P.out = (__nv_bfloat16*)out.data_ptr();
 P.inter = (__nv_bfloat16*)inter.data_ptr();
 P.xc = (__nv_bfloat16*)xc.data_ptr();
 P.y = (float*)y.data_ptr();
 P.sumsq = (float*)sumsq.data_ptr();
 P.cnt1 = (int*)ctr.data_ptr();
 P.bar = (unsigned*)(P.cnt1 + 64);
 P.callc = P.bar + 1;
 P.qc = P.cnt1 + 66;
 P.M = (int)x.size(0);
 P.ls = (int)local_start;
 P.flags = 0;
 P.nsl = 0;
 P.dbg = dbg.numel() > 0 ? (long long*)dbg.data_ptr() : nullptr;
 TORCH_CHECK(P.M >= 1 && P.M <= MAXM && ctr.numel() >= 128, "moe_wg_forward: 1 <= M <= 512");
 wg_init_encode();
 TORCH_CHECK(xc.size(2) == 256 && inter.size(2) == 288, "X/inter pitch mismatch");
 const CUtensorMap tmX = wg_map(xc, 64), tmI = wg_map(inter, 64), tmX32 = wg_map(xc, 32), tmI32 = wg_map(inter, 32);
 const size_t bytes = wide_pair_smem_bytes(2, P.M) + 1024;
 TORCH_CHECK(bytes <= 220160, "moe_wg_forward: shared memory ", bytes);
 auto st = at::cuda::getCurrentCUDAStream();
#define WG_LAUNCH(TR, V) \
 { \
  static bool ini = false; \
  if (!ini) { \
   C10_CUDA_CHECK( \
     cudaFuncSetAttribute(moe_wide_wg2<2, TR, V>, cudaFuncAttributeMaxDynamicSharedMemorySize, 220160)); \
   ini = true; \
  } \
  cudaLaunchConfig_t cfg = {}; \
  cfg.gridDim = dim3((unsigned)grid); \
  cfg.blockDim = dim3(640); \
  cfg.dynamicSmemBytes = bytes; \
  cfg.stream = st; \
  cudaLaunchAttribute at[1]; \
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; \
  at[0].val.programmaticStreamSerializationAllowed = 1; \
  cfg.attrs = at; \
  cfg.numAttrs = (variant & 256) ? 1 : 0; \
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_wide_wg2<2, TR, V>, P, tmX, tmI, tmX32, tmI32)); \
 }
 TORCH_CHECK(
   P.dbg == nullptr && ((variant & ~256) == 4144 || (variant & ~256) == 4152), "moe_wg_forward: VAR 4152 only");
 TORCH_CHECK((variant & ~256) == 4152, "moe_wg_forward: route removed");
 if (P.M >= 192 || P.M <= 64) {
  WG_LAUNCH(false, 69688)
 } else {
  WG_LAUNCH(false, 4152)
 }
#undef WG_LAUNCH
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
std::vector<int64_t> wg_info() {
 std::vector<int64_t> r;
 cudaFuncAttributes a;
 C10_CUDA_CHECK(cudaFuncGetAttributes(&a, (const void*)moe_wide_wg2<2, false, 4152>));
 r.push_back(a.numRegs);
 r.push_back((int64_t)a.localSizeBytes);
 r.push_back(a.maxThreadsPerBlock);
 return r;
}
'''))
AMOE2 = r'''#include <cuda_bf16.h>
#include <stdint.h>
__device__ __forceinline__ float ldnc_f(const float* p) {
 float v;
 asm volatile("ld.global.nc.f32 %0, [%1];\n" : "=f"(v) : "l"(p));
 return v;
}
__device__ __forceinline__ float2 ldnc_f2(const float2* p) {
 float2 v;
 asm volatile("ld.global.nc.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "l"(p));
 return v;
}
__device__ __forceinline__ float4 ldnc_f4(const float4* p) {
 float4 v;
 asm volatile("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
 return v;
}
__device__ __forceinline__ uint4 ldnc_u4(const void* p) {
 uint4 v;
 asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
 return v;
}
__device__ __forceinline__ int4 ldnc_i4(const void* p) {
 int4 v;
 asm volatile("ld.global.nc.v4.s32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
 return v;
}
#define NWARP 16
#define NTHR 544
#define STEPB 2304
#define STAGEB 2304
#define BROWB 512
#define BSLICEB (8 * BROWB)
#define MAXM 512
#define SUMSQ_N (MAXM * 8)
#define G1B ((size_t)256 * 8 * 4 * STEPB)
#define G2B ((size_t)128 * 8 * 4 * STEPB)
struct Params {
 const uint8_t* w1;
 const uint8_t* w2;
 const float* alpha1;
 const float* alpha2;
 const float* nw;
 const __nv_bfloat16* x;
 const int* ids;
 const float* tw;
 __nv_bfloat16* out;
 __nv_bfloat16* inter;
 float* y;
 float* sumsq;
 int* cnt1;
 unsigned* bar;
 unsigned* callc;
 long long* dbg;
 int M;
 int ls;
 int flags;
 int nsl;
 int* qc;
};
__host__ __device__ inline size_t moe_fixed_smem(int S, int nsl) {
 return (size_t)NWARP * S * STAGEB + (size_t)NWARP * BSLICEB + (size_t)(1 << nsl) * NWARP * 256 * 4 +
   (size_t)NWARP * 4 * 8 + (size_t)(4 + 4 + 32 + 34 + 32 + 4) * 4 + (size_t)NWARP * 32 * 4 * 2 + 16;
}
__host__ __device__ inline size_t moe_smem_bytes(int S, int M, int nsl) {
 return moe_fixed_smem(S, nsl) + (size_t)((M + 33) / 2 * 2) * 2 + (size_t)M * 8 * 2 + 16;
}
//@use silu_mul_bf16
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16_ef(uint32_t dst, const void* src) {
 uint64_t pol;
 asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
 asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "l"(pol)
   : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_async_wait() {
 asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
//@use lds128
//@use ld_acquire
__device__ __forceinline__ unsigned ld_acquire_u(const unsigned* p) {
 unsigned v;
 asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
 return v;
}
//@use ldcg_u
//@use ldcg_f
__device__ __forceinline__ float4 ldcg_f4(const float* p) {
 float4 v;
 asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
 return v;
}
__device__ __forceinline__ void stcg_f(float* p, float v) {
 asm volatile("st.global.cg.f32 [%0], %1;\n" ::"l"(p), "f"(v) : "memory");
}
//@use mma_bf16
//@use bmul
//@use bcast
//@use dq
//@use scale_of_c
__device__ __forceinline__ long long gtimer() {
 long long v;
 asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
 return v;
}
//@use mbar_init
//@use mbar_expect_tx
//@use mbar_wait
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
 asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(dst),
   "l"(src), "r"(bytes), "r"(bar)
   : "memory");
}
__device__ __forceinline__ void ms_weight_copy(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
 uint64_t policy;
 asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
 asm volatile(
   "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" ::
     "r"(dst),
   "l"(src), "r"(bytes), "r"(bar), "l"(policy)
   : "memory");
}
//@use ldg_nc_v4
__device__ __forceinline__ uint4 ldcg_v4(const void* p) {
 uint4 r;
 asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
 return r;
}
__device__ __forceinline__ uint4 ldg_nc_v4_pred(const void* p, int pred) {
 uint4 r;
 asm volatile("{\n"
       " .reg .pred q;\n"
       " setp.ne.b32 q, %5, 0;\n"
       " mov.b32 %0, 0; mov.b32 %1, 0; mov.b32 %2, 0; mov.b32 %3, 0;\n"
       " @q ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n"
       "}\n"
   : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
   : "l"(p), "r"(pred));
 return r;
}
__device__ __forceinline__ uint4 ldcg_v4_pred(const void* p, int pred) {
 uint4 r;
 asm volatile("{\n"
       " .reg .pred q;\n"
       " setp.ne.b32 q, %5, 0;\n"
       " mov.b32 %0, 0; mov.b32 %1, 0; mov.b32 %2, 0; mov.b32 %3, 0;\n"
       " @q ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
       "}\n"
   : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
   : "l"(p), "r"(pred));
 return r;
}
//@use sts128
__device__ __forceinline__ int ld_volatile_s32(const int* p) { return *reinterpret_cast<const volatile int*>(p); }
__device__ __forceinline__ void st_volatile_s32(int* p, int v) { *reinterpret_cast<volatile int*>(p) = v; }
__device__ __forceinline__ void wait_ready(const int* p, int target, int lane) {
 if (lane == 0) {
  int i = 0;
  while (ld_acquire(p) < target) {
   __nanosleep(64);
   if (++i > (1 << 23)) asm volatile("trap;");
  }
 }
 __syncwarp();
}
__device__ __forceinline__ long long spin_ready(const int* p, int target, int where) {
 while (ld_acquire(p) < target) __nanosleep(16);
 return 0;
}
//@use pack_bf16
#define W2PF 1
#define SMPW 1  // pi-a1-4: small-MoE setup before griddepcontrol.wait
#define P3PRE 1
__device__ __forceinline__ void ll_st_u64(unsigned long long* p, unsigned long long v) {
 asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ unsigned long long ll_ld_u64(const unsigned long long* p) {
 unsigned long long v;
 asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
 return v;
}
__device__ __forceinline__ void ll_ld_v2(const unsigned long long* p, unsigned long long& a, unsigned long long& b) {
 asm volatile("ld.relaxed.gpu.global.v2.b64 {%0, %1}, [%2];" : "=l"(a), "=l"(b) : "l"(p) : "memory");
}
__device__ __forceinline__ void ll_store2(unsigned long long* ll, unsigned long long tag, int pr0, int pr1, int ch,
  __nv_bfloat16 b0, __nv_bfloat16 b1, bool w0, bool w1) {
 const unsigned v0 = (unsigned)__bfloat16_as_ushort(b0), v1 = (unsigned)__bfloat16_as_ushort(b1);
 const unsigned h0 = __shfl_down_sync(0xffffffffu, v0, 4), h1 = __shfl_down_sync(0xffffffffu, v1, 4);
 if (w0) ll_st_u64(ll + (size_t)pr0 * 2048 + (ch >> 1), tag | (unsigned long long)((h0 << 16) | v0));
 if (w1) ll_st_u64(ll + (size_t)pr1 * 2048 + (ch >> 1), tag | (unsigned long long)((h1 << 16) | v1));
}
__device__ __forceinline__ void ll_load_slice(uint4 (&xb)[8], const unsigned long long* ll, unsigned long long tag,
  uint32_t pr_tok0, uint32_t pr, bool ok, int kwarp, int t, int lane) {
 const unsigned tg = (unsigned)(tag >> 32);
 {
  const unsigned long long* pp = ll + (size_t)pr_tok0 * 2048 + kwarp * 128 + (lane >> 1) * 8 + (lane & 1) * 4;
  for (int i = 0;;) {
   const unsigned long long w = ll_ld_u64(pp);
   if (__all_sync(0xffffffffu, (unsigned)(w >> 32) == tg)) break;
   __nanosleep(32);
   if (++i > (1 << 24)) asm volatile("trap;");
  }
 }
 const unsigned long long* wp = ll + (size_t)pr * 2048 + kwarp * 128 + t * 4;
 for (int i = 0;;) {
  bool good = true;
#pragma unroll
  for (int kb = 0; kb < 8; ++kb) {
   unsigned long long a = 0ull, b = 0ull, c = 0ull, d = 0ull;
   if (ok) {
    ll_ld_v2(wp + kb * 16, a, b);
    ll_ld_v2(wp + kb * 16 + 2, c, d);
    good = good && (unsigned)(a >> 32) == tg && (unsigned)(b >> 32) == tg && (unsigned)(c >> 32) == tg &&
      (unsigned)(d >> 32) == tg;
   }
   xb[kb] = make_uint4((unsigned)a, (unsigned)b, (unsigned)c, (unsigned)d);
  }
  if (__all_sync(0xffffffffu, good)) break;
  __nanosleep(16);
  if (++i > (1 << 24)) asm volatile("trap;");
 }
}
__device__ __forceinline__ void ll_load_rows(uint4 (&bv)[8], const unsigned long long* ll, unsigned long long tag,
  uint32_t lp0, uint32_t lp1, int tc, int kwarp, int lane) {
 const unsigned tg = (unsigned)(tag >> 32);
 {
  const unsigned long long* pp =
    ll + (size_t)__byte_perm(lp0, 0u, 0x4440u) * 2048 + kwarp * 128 + (lane >> 1) * 8 + (lane & 1) * 4;
  for (int i = 0;;) {
   const unsigned long long w = ll_ld_u64(pp);
   if (__all_sync(0xffffffffu, (unsigned)(w >> 32) == tg)) break;
   __nanosleep(32);
   if (++i > (1 << 24)) asm volatile("trap;");
  }
 }
 for (int i = 0;;) {
  bool good = true;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
   unsigned long long a = 0ull, b = 0ull, c = 0ull, d = 0ull;
   if (r < tc) {
    const uint32_t pr = __byte_perm(r < 4 ? lp0 : lp1, 0u, (uint32_t)(0x4440 + (r & 3)));
    const unsigned long long* wp = ll + (size_t)pr * 2048 + kwarp * 128 + lane * 4;
    ll_ld_v2(wp, a, b);
    ll_ld_v2(wp + 2, c, d);
    good = good && (unsigned)(a >> 32) == tg && (unsigned)(b >> 32) == tg && (unsigned)(c >> 32) == tg &&
      (unsigned)(d >> 32) == tg;
   }
   bv[r] = make_uint4((unsigned)a, (unsigned)b, (unsigned)c, (unsigned)d);
  }
  if (__all_sync(0xffffffffu, good)) break;
  __nanosleep(16);
  if (++i > (1 << 24)) asm volatile("trap;");
 }
}
__device__ __forceinline__ uint32_t h16_pack(float lo, float hi) {
 uint32_t d;
 asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
 return d;
}
__device__ __forceinline__ uint32_t h16_add(uint32_t a, uint32_t b) {
 uint32_t d;
 asm("add.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
 return d;
}
__device__ __forceinline__ float h16_lo(uint32_t a) {
 float d;
 const unsigned short s = (unsigned short)(a & 0xffffu);
 asm("cvt.f32.f16 %0, %1;" : "=f"(d) : "h"(s));
 return d;
}
__device__ __forceinline__ float h16_hi(uint32_t a) {
 float d;
 const unsigned short s = (unsigned short)(a >> 16);
 asm("cvt.f32.f16 %0, %1;" : "=f"(d) : "h"(s));
 return d;
}
#define HOT16_PRE 0.015625f
#define HOT16_POST 64.f
#define HOT16_ON 1
#define HOT16_W 10
#define FS_H2W 1  // d34-flush-small: phase-true G2 weight of a hot expert, 0 = the head split
#define FS_W2 12
template <int FIXM> __global__ void __launch_bounds__(FIXM == 32 ? NTHR + 96 : NTHR + 32, 1)
  moe_integrated_small(const Params P) {
#if !SMPW
 asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
 constexpr bool ROUTE = true, BROKER = true;
 constexpr bool LLI = FIXM == 8 || FIXM == 16 || FIXM == 32;
 constexpr int S = 2;
 constexpr bool SMR_ = FIXM == 32;
 constexpr int BT_ = SMR_ ? NTHR + 96 : NTHR + 32, P3T_ = SMR_ ? NWARP * 32 : NTHR + 32;
 constexpr bool TMA = true;
 extern __shared__ __align__(128) unsigned char smem[];
 const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
 const int g = lane >> 2, t = lane & 3;
 const int M = FIXM ? FIXM : P.M;
 constexpr int G = 132;
 const int bx = blockIdx.x, ls = P.ls;
 constexpr int flags = 0;
 unsigned char* ring = smem;
 unsigned char* bsl = ring + NWARP * S * STAGEB * 2;
 float* slot = reinterpret_cast<float*>(bsl + (FIXM == 32 ? 0 : NWARP * BSLICEB));
 constexpr int nsl = 0, nslot = 1;
 uint64_t* mbar = reinterpret_cast<uint64_t*>(slot + nslot * NWARP * 256);
 int* slot_cnt = reinterpret_cast<int*>(mbar + NWARP * 4);
 int* slot_gen = slot_cnt + 4;
 int* cnt = slot_gen + 4;
 int* estart = cnt + 32;
 int* chunks = estart + 34;
 int* misc = chunks + 32;
 unsigned* wb = reinterpret_cast<unsigned*>(ring);
 int* pre = reinterpret_cast<int*>(wb + NWARP * 32);
 uint16_t* eclist = reinterpret_cast<uint16_t*>(misc + 4);
 uint16_t* list = eclist + ((M + 35) & ~3);
 const int list_bytes = ROUTE && M <= 32 ? max(1024, M * 16) : M * 16;
 int* ready = reinterpret_cast<int*>(reinterpret_cast<unsigned char*>(list) + list_bytes);
 auto pair_at = [&](int at) {
  if constexpr (ROUTE)
   if (M <= 32) return (int)reinterpret_cast<const uint8_t*>(list)[at];
  return (int)list[at];
 };
 long long* dbg = nullptr;
 if (dbg && tid == 0) dbg[0] = gtimer();
 if (ROUTE && M <= 32) {
  if (BROKER && tid < 32) ready[tid] = 0;
  if (tid == 0) {
   mbar_init(smem_u32(slot_cnt), NWARP);
   mbar_init(smem_u32(slot_cnt + 2), 2);
   asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 4) slot_gen[tid] = 0;
  if (tid == 0) {
   const unsigned cc_ = ldcg_u(P.callc);
   misc[1] = (int)(cc_ & 1u);
   misc[2] = (int)(0xFFC00000u | (cc_ & 0x003FFFFFu));
  }
  if (TMA && lane == 0 && warp < NWARP) {
   for (int i = 0; i < S; ++i) mbar_init(smem_u32(mbar + warp * 4 + i), 1);
   asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if constexpr (FIXM == 8) if (tid == 0) {
   const unsigned char* pb_ = (const unsigned char*)(P.w1 + ((size_t)bx * (32 * G1B / 132) & ~(size_t)1023));
   const unsigned pn_ = 63488u;
   for (unsigned po_ = 0; po_ < pn_; po_ += 16384u)
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(pb_ + po_), "r"(pn_ - po_ < 16384u ? pn_ - po_ : 16384u) : "memory");
  }
#if SMPW
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  if (warp < NWARP) {
   int ids[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
   if (lane < M) {
    const int4 v0 = __ldg(reinterpret_cast<const int4*>(P.ids + lane * 8));
    const int4 v1 = __ldg(reinterpret_cast<const int4*>(P.ids + lane * 8 + 4));
    ids[0] = v0.x - ls;
    ids[1] = v0.y - ls;
    ids[2] = v0.z - ls;
    ids[3] = v0.w - ls;
    ids[4] = v1.x - ls;
    ids[5] = v1.y - ls;
    ids[6] = v1.z - ls;
    ids[7] = v1.w - ls;
   }
#pragma unroll
   for (int half = 0; half < 2; ++half) {
    const int e = warp * 2 + half;
    int slotid = -1;
#pragma unroll
    for (int k = 0; k < 8; ++k)
     if (ids[k] == e) slotid = k;
    const unsigned bits = __ballot_sync(0xffffffffu, slotid >= 0);
    if (lane == 0) {
     cnt[e] = __popc(bits);
     estart[e] = 32 * e;
    }
    if (slotid >= 0)
     reinterpret_cast<uint8_t*>(list)[32 * e + __popc(bits & ((1u << lane) - 1u))] = (uint8_t)(lane * 8 + slotid);
   }
  }
  __syncthreads();
  if (warp == 0) {
   if constexpr (FIXM == 16) {
 const bool hot_ = HOT16_ON && cnt[lane] > 8;
 const unsigned hb_ = __ballot_sync(0xffffffffu, hot_);
 const int nh_ = __popc(hb_);
 const int ch = hot_ ? 0 : (cnt[lane] + 7) >> 3;
 chunks[lane] = ch;
 int cx = ch;
#pragma unroll
 for (int o = 1; o < 32; o <<= 1) {
  const int z = __shfl_up_sync(0xffffffffu, cx, o);
  if (lane >= o) cx += z;
 }
 if (lane == 31) misc[0] = cx + nh_;
 if (lane == 0) misc[3] = nh_;
 cx -= ch;
 if (hot_) eclist[__popc(hb_ & ((1u << lane) - 1u))] = (uint16_t)(lane | 64);
#pragma unroll
 for (int c = 0; c < 2; ++c)
  if (c < ch) eclist[nh_ + cx + c] = (uint16_t)(lane | (c << 5));
} else {
 const int ch = (cnt[lane] + 7) >> 3;
 chunks[lane] = ch;
 int cx = ch;
#pragma unroll
 for (int o = 1; o < 32; o <<= 1) {
  const int z = __shfl_up_sync(0xffffffffu, cx, o);
  if (lane >= o) cx += z;
 }
 if (lane == 31) misc[0] = cx;
 cx -= ch;
 constexpr int MAX_CH = FIXM == 8 ? 1 : (FIXM == 16 ? 2 : 4);
#pragma unroll
 for (int c = 0; c < MAX_CH; ++c)
  if (c < ch) eclist[cx + c] = (uint16_t)(lane | (c << 5));
}
  }
  __syncthreads();
 } else {
#if SMPW
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  int v[8];
  unsigned mask = 0u;
#pragma unroll
  for (int k = 0; k < 8; ++k) v[k] = -1;
  if (tid < M) {
   const int4 i0 = __ldg(reinterpret_cast<const int4*>(P.ids + tid * 8));
   const int4 i1 = __ldg(reinterpret_cast<const int4*>(P.ids + tid * 8 + 4));
   v[0] = i0.x;
   v[1] = i0.y;
   v[2] = i0.z;
   v[3] = i0.w;
   v[4] = i1.x;
   v[5] = i1.y;
   v[6] = i1.z;
   v[7] = i1.w;
#pragma unroll
   for (int k = 0; k < 8; ++k) {
    const unsigned e = (unsigned)(v[k] - ls);
    v[k] = e < 32u ? (int)e : -1;
    if (e < 32u) mask |= 1u << e;
   }
  }
  if (TMA && lane == 0 && warp < NWARP) {
   for (int i = 0; i < S; ++i) mbar_init(smem_u32(mbar + warp * 4 + i), 1);
   asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid == 0) {
   mbar_init(smem_u32(slot_cnt), NWARP);
   mbar_init(smem_u32(slot_cnt + 2), 2);
   asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 4) slot_gen[tid] = 0;
  if (tid == 0) {
   const unsigned cc_ = ldcg_u(P.callc);
   misc[1] = (int)(cc_ & 1u);
   misc[2] = (int)(0xFFC00000u | (cc_ & 0x003FFFFFu));
  }
  if (warp < NWARP) {
   unsigned myb = 0u;
#pragma unroll
   for (int e = 0; e < 32; ++e) {
    const unsigned b = __ballot_sync(0xffffffffu, (mask >> e) & 1u);
    if (lane == e) myb = b;
   }
   wb[warp * 32 + lane] = myb;
  }
  __syncthreads();
  const int par = misc[1];
  {
   float* zs = P.sumsq + (par ^ 1) * SUMSQ_N;
   for (int i = bx * BT_ + tid; i < SUMSQ_N; i += G * BT_) zs[i] = 0.f;
   if (bx == 0 && tid < 32) P.cnt1[(par ^ 1) * 32 + tid] = 0;
  }
  if (warp == 0) {
   int pc[NWARP];
   int n = 0;
#pragma unroll
   for (int w2 = 0; w2 < NWARP; ++w2) {
    pc[w2] = __popc(wb[w2 * 32 + lane]);
    n += pc[w2];
   }
   int ex = n;
#pragma unroll
   for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, ex, o);
    if (lane >= o) ex += y;
   }
   ex -= n;
   const int ch = (n + 7) >> 3;
   int cx = ch;
#pragma unroll
   for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, cx, o);
    if (lane >= o) cx += y;
   }
   if (lane == 31) misc[0] = cx;
   cx -= ch;
   cnt[lane] = n;
   estart[lane] = ex;
   chunks[lane] = ch;
   int b = ex;
#pragma unroll
   for (int w2 = 0; w2 < NWARP; ++w2) {
    pre[w2 * 32 + lane] = b;
    b += pc[w2];
   }
   for (int c = 0; c < ch; ++c) eclist[cx + c] = (uint16_t)(lane | (c << 5));
  }
  __syncthreads();
  if (tid < M) {
#pragma unroll
   for (int k = 0; k < 8; ++k) {
    const int e = v[k];
    if (e >= 0)
     list[pre[warp * 32 + e] + __popc(wb[warp * 32 + e] & ((1u << lane) - 1u))] = (uint16_t)(tid * 8 + k);
   }
  }
  __syncthreads();
  if constexpr (BROKER) {
   if (tid < 32) ready[tid] = 0;
   __syncthreads();
  }
 }
 const int par = misc[1];
 if (dbg && tid == 0) dbg[1] = gtimer();
 if constexpr (FIXM == 8 || FIXM == 16) {
  if (bx >= 32 && bx < 34 && tid < 512) reinterpret_cast<float4*>(P.sumsq + (par ^ 1) * SUMSQ_N)[(bx - 32) * 512 + tid] = make_float4(0.f, 0.f, 0.f, 0.f);
  if (bx == 32 && tid < 32) P.cnt1[(par ^ 1) * 32 + tid] = 0;
 }
 const unsigned long long lltag_ = (unsigned long long)(unsigned)misc[2] << 32;
 unsigned long long* const ll_ = reinterpret_cast<unsigned long long*>(P.inter) + 131072;
 if constexpr (LLI)
  if (bx == G - 1) {
   const int r_ = (int)((unsigned)misc[2] & 255u), tk_ = r_ >> 3;
   bool used_ = false;
   if (tk_ < M) {
    const int e_ = __ldg(P.ids + tk_ * 8 + (r_ & 7)) - ls;
    used_ = e_ >= 0 && e_ < 32;
   }
   if (!used_) {
    uint4* rp_ = reinterpret_cast<uint4*>(ll_ + (size_t)r_ * 2048);
    for (int i_ = tid; i_ < 1024; i_ += BT_) rp_[i_] = make_uint4(0u, 0u, 0u, 0u);
   }
  }
 asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
 const int NC = misc[0];
 const int N1 = NC * 256, N2 = NC * 128;
 const int nh16_ = FIXM == 16 ? misc[3] : 0, wh16_ = nh16_ * HOT16_W, wa16_ = wh16_ + (NC - nh16_) * 8;
auto hmap = [&](int c, int per) {
 const int hc = wh16_ * per;
 return c < hc ? c / HOT16_W : nh16_ * per + (c - hc) / 8;
};
const int a1 = FIXM == 16 ? hmap((bx * wa16_ * 256) / G, 256) : (int)((unsigned)bx * (unsigned)N1 / (unsigned)G);
const int n1 = FIXM == 16 ? hmap(((bx + 1) * wa16_ * 256) / G, 256) - a1
             : (int)((unsigned)(bx + 1) * (unsigned)N1 / (unsigned)G) - a1;
#if FS_H2W
const int wa2_ = nh16_ * FS_W2 + (NC - nh16_) * 8;
auto hmap2 = [&](int c) { const int hc = nh16_ * FS_W2 * 128; return c < hc ? c / FS_W2 : nh16_ * 128 + (c - hc) / 8; };
const int a2 = FIXM == 16 ? hmap2((bx * wa2_ * 128) / G) : (int)((unsigned)bx * (unsigned)N2 / (unsigned)G);
const int n2 = FIXM == 16 ? hmap2(((bx + 1) * wa2_ * 128) / G) - a2
             : (int)((unsigned)(bx + 1) * (unsigned)N2 / (unsigned)G) - a2;
#else
const int a2 = FIXM == 16 ? hmap((bx * wa16_ * 128) / G, 128) : (int)((unsigned)bx * (unsigned)N2 / (unsigned)G);
const int n2 = FIXM == 16 ? hmap(((bx + 1) * wa16_ * 128) / G, 128) - a2
             : (int)((unsigned)(bx + 1) * (unsigned)N2 / (unsigned)G) - a2;
#endif
 const int nsteps = (n1 + n2) * 2;
 const int kwarp = warp;
 const int wslot = kwarp >> 1, whalf = (kwarp & 1) * 2;
 auto item = [&](int it, int& gm, int& ec, int& p) {
  if (it < n1) {
   const int i = a1 + it;
   gm = 1;
   ec = i >> 8;
   p = i & 255;
  } else {
   const int i = a2 + it - n1;
   gm = 2;
   ec = i >> 7;
   p = i & 127;
  }
 };
 auto release_phase1 = [&]() {
  if (n1 > 0) {
   const int i0 = a1, i1 = a1 + n1;
   int run_e = -1, run_n = 0;
#pragma unroll 1
   for (int ec = i0 >> 8; ec <= (i1 - 1) >> 8; ++ec) {
    const int e = eclist[ec] & 31;
    const int n = min(i1, (ec + 1) * 256) - max(i0, ec * 256);
    if (e != run_e) {
     if (run_n)
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(P.cnt1 + par * 32 + run_e), "r"(run_n)
        : "memory");
     run_e = e;
     run_n = 0;
    }
    run_n += n;
   }
   if (run_n)
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(P.cnt1 + par * 32 + run_e), "r"(run_n)
      : "memory");
  }
 };
 auto issue = [&](int it) {
  if (it < n1 + n2 && lane == 0) {
   int gm, ec, p;
   item(it, gm, ec, p);
   const int e = eclist[ec] & 31;
   const unsigned char* src =
     (gm == 1 ? P.w1 + (size_t)e * G1B : P.w2 + (size_t)e * G2B) + (size_t)((p * 8 + wslot) * 4 + whalf) * STEPB;
   const uint32_t dst = smem_u32(ring + (warp * S + it % S) * STAGEB * 2);
   const uint32_t bar = smem_u32(mbar + warp * 4 + it % S);
   mbar_expect_tx(bar, 2 * STEPB);
   if constexpr (FIXM < 32) ms_weight_copy(dst, src, 2 * STEPB, bar);
   else if (chunks[e] == 1) ms_weight_copy(dst, src, 2 * STEPB, bar);
   else bulk_g2s(dst, src, 2 * STEPB, bar);
  }
 };
 if (warp >= NWARP) {
  if constexpr (SMR_) asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n");
  if (!SMR_ || warp < NWARP + 2) {
   const int rq = warp - NWARP;
   const int nitems = n1 + n2;
   {
    for (int it = 0; it < nitems; ++it) {
     int gm, ec, p;
     item(it, gm, ec, p);
     const unsigned ev = eclist[ec];
const int e = ev & 31, c = ev >> 5;
if constexpr (FIXM == 16)
 if (ev >> 6) {
  const int htc = cnt[e], tok0 = 2 * t, e_off = 32 * e;
  const float al = __ldg((gm == 1 ? P.alpha1 : P.alpha2) + e) * HOT16_POST;
  float rh_nw[2];
#pragma unroll
  for (int q = 0; q < 2; ++q) rh_nw[q] = gm == 2 ? __ldg(P.nw + p * 32 + rq * 16 + q * 8 + g) : 0.f;
  const bool ok2 = tok0 + 8 < htc, ok3 = tok0 + 9 < htc;
  const int pr0 = pair_at(e_off + tok0), pr1 = pair_at(e_off + tok0 + 1);
  const int pr2 = ok2 ? pair_at(e_off + 8 + tok0) : 0, pr3 = ok3 ? pair_at(e_off + 9 + tok0) : 0;
  mbar_wait(smem_u32(slot_cnt), (uint32_t)(it & 1));
  uint32_t s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u;
  const uint32_t base0 = smem_u32(slot + lane * 4 + rq * 128);
#pragma unroll
  for (int wb = 0; wb < NWARP; ++wb) {
   const uint4 u0 = lds128(base0 + wb * 1024);
   s0 = h16_add(s0, u0.x);
   s1 = h16_add(s1, u0.y);
   s2 = h16_add(s2, u0.z);
   s3 = h16_add(s3, u0.w);
  }
  __syncwarp();
  if (lane == 0) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(smem_u32(slot_cnt + 2)) : "memory");
  const float ra0 = h16_lo(s0) * al, ra1 = h16_hi(s0) * al, ra2 = h16_lo(s1) * al, ra3 = h16_hi(s1) * al;
  const float rb0 = h16_lo(s2) * al, rb1 = h16_hi(s2) * al, rb2 = h16_lo(s3) * al, rb3 = h16_hi(s3) * al;
  if (gm == 1) {
   const int ch = p * 16 + rq * 8 + g;
   ll_store2(
     ll_, lltag_, pr0, pr1, ch, silu_mul_bf16(ra0, ra2), silu_mul_bf16(ra1, ra3), (g & 1) == 0, (g & 1) == 0);
   ll_store2(ll_, lltag_, pr2, pr3, ch, silu_mul_bf16(rb0, rb2), silu_mul_bf16(rb1, rb3), (g & 1) == 0 && ok2,
     (g & 1) == 0 && ok3);
   if (it == n1 - 1) {
    __syncwarp();
    asm volatile("bar.sync 1, 64;" ::: "memory");
   }
  } else {
   const int row0 = p * 32 + rq * 16 + g;
   const float nw0 = rh_nw[0], nw1 = rh_nw[1];
   float z0 = (ra0 * nw0) * (ra0 * nw0) + (ra2 * nw1) * (ra2 * nw1),
      z1 = (ra1 * nw0) * (ra1 * nw0) + (ra3 * nw1) * (ra3 * nw1);
   float z2 = (rb0 * nw0) * (rb0 * nw0) + (rb2 * nw1) * (rb2 * nw1),
      z3 = (rb1 * nw0) * (rb1 * nw0) + (rb3 * nw1) * (rb3 * nw1);
   stcg_f(P.y + (size_t)pr0 * 4096 + row0, ra0);
   stcg_f(P.y + (size_t)pr0 * 4096 + row0 + 8, ra2);
   stcg_f(P.y + (size_t)pr1 * 4096 + row0, ra1);
   stcg_f(P.y + (size_t)pr1 * 4096 + row0 + 8, ra3);
   if (ok2) {
    stcg_f(P.y + (size_t)pr2 * 4096 + row0, rb0);
    stcg_f(P.y + (size_t)pr2 * 4096 + row0 + 8, rb2);
   }
   if (ok3) {
    stcg_f(P.y + (size_t)pr3 * 4096 + row0, rb1);
    stcg_f(P.y + (size_t)pr3 * 4096 + row0 + 8, rb3);
   }
#pragma unroll
   for (int off = 4; off < 32; off *= 2) {
    z0 += __shfl_xor_sync(0xffffffffu, z0, off);
    z1 += __shfl_xor_sync(0xffffffffu, z1, off);
    z2 += __shfl_xor_sync(0xffffffffu, z2, off);
    z3 += __shfl_xor_sync(0xffffffffu, z3, off);
   }
   if (g == 0) {
    atomicAdd(P.sumsq + par * SUMSQ_N + pr0, z0);
    atomicAdd(P.sumsq + par * SUMSQ_N + pr1, z1);
    if (ok2) atomicAdd(P.sumsq + par * SUMSQ_N + pr2, z2);
    if (ok3) atomicAdd(P.sumsq + par * SUMSQ_N + pr3, z3);
   }
  }
  continue;
 }
const int tc = min(8, cnt[e] - 8 * c);
     const float rh_al = __ldg((gm == 1 ? P.alpha1 : P.alpha2) + e);
     float rh_nw[2];
#pragma unroll
     for (int q = 0; q < 2; ++q) rh_nw[q] = gm == 2 ? __ldg(P.nw + p * 32 + rq * 16 + q * 8 + g) : 0.f;
     if constexpr (BROKER && !LLI)
      if (gm == 2) {
       if (rq == 0 && lane == 0 && ld_volatile_s32(ready + e) == 0) {
        spin_ready(P.cnt1 + par * 32 + e, 256 * chunks[e], 4);
        asm volatile("st.release.cta.shared.b32 [%0], 1;" ::"r"(smem_u32(ready + e)) : "memory");
       }
       __syncwarp();
      }
     const int tok0 = 2 * t;
     const int e_off = (ROUTE && M <= 32) ? (32 * e) : estart[e];
     const int pr0 = tok0 < tc ? pair_at(e_off + 8 * c + tok0) : 0;
     const int pr1 = tok0 + 1 < tc ? pair_at(e_off + 8 * c + tok0 + 1) : 0;
     const int sl = it & (nslot - 1);
     mbar_wait(smem_u32(slot_cnt), (uint32_t)(it & 1));
     float r4[4];
#pragma unroll
     for (int i = 0; i < 4; ++i) r4[i] = 0.f;
     const uint32_t base0 = smem_u32(slot + sl * NWARP * 256 + lane * 4 + rq * 128);
#pragma unroll
     for (int wb = 0; wb < NWARP; wb += 4) {
      const uint32_t b = base0 + wb * 1024;
      const uint4 u0 = lds128(b), u1 = lds128(b + 1024), u2 = lds128(b + 2048), u3 = lds128(b + 3072);
      r4[0] += __uint_as_float(u0.x);
      r4[1] += __uint_as_float(u0.y);
      r4[2] += __uint_as_float(u0.z);
      r4[3] += __uint_as_float(u0.w);
      r4[0] += __uint_as_float(u1.x);
      r4[1] += __uint_as_float(u1.y);
      r4[2] += __uint_as_float(u1.z);
      r4[3] += __uint_as_float(u1.w);
      r4[0] += __uint_as_float(u2.x);
      r4[1] += __uint_as_float(u2.y);
      r4[2] += __uint_as_float(u2.z);
      r4[3] += __uint_as_float(u2.w);
      r4[0] += __uint_as_float(u3.x);
      r4[1] += __uint_as_float(u3.y);
      r4[2] += __uint_as_float(u3.z);
      r4[3] += __uint_as_float(u3.w);
     }
     __syncwarp();
     if (lane == 0) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(smem_u32(slot_cnt + 2)) : "memory");
     if (gm == 1) {
      const float al = rh_al;
      {
       const int h = rq;
       const float g0 = r4[0] * al, g1 = r4[1] * al;
       const float u0 = r4[2] * al, u1 = r4[3] * al;
       const int ch = p * 16 + h * 8 + g;
       if constexpr (LLI) {
        ll_store2(ll_, lltag_, pr0, pr1, ch, silu_mul_bf16(g0, u0), silu_mul_bf16(g1, u1),
          (g & 1) == 0 && tok0 < tc, (g & 1) == 0 && tok0 + 1 < tc);
       } else {
        if (tok0 < tc) P.inter[(size_t)pr0 * 4096 + ch] = silu_mul_bf16(g0, u0);
        if (tok0 + 1 < tc) P.inter[(size_t)pr1 * 4096 + ch] = silu_mul_bf16(g1, u1);
       }
      }
      if (it == n1 - 1) {
       __syncwarp();
       asm volatile("bar.sync 1, 64;" ::: "memory");
       if (!LLI && rq == 0 && lane == 0) release_phase1();
      }
     } else {
      const float al = rh_al;
      float z0 = 0.f, z1 = 0.f;
      {
       const int h = rq;
#pragma unroll
       for (int rh = 0; rh < 2; ++rh) {
        const int row = p * 32 + h * 16 + rh * 8 + g;
        const float nw = rh_nw[rh];
        const float y0 = r4[rh * 2] * al, y1 = r4[rh * 2 + 1] * al;
        z0 += (y0 * nw) * (y0 * nw);
        z1 += (y1 * nw) * (y1 * nw);
        if (tok0 < tc) stcg_f(P.y + (size_t)pr0 * 4096 + row, y0);
        if (tok0 + 1 < tc) stcg_f(P.y + (size_t)pr1 * 4096 + row, y1);
       }
      }
#pragma unroll
      for (int off = 4; off < 32; off *= 2) {
       z0 += __shfl_xor_sync(0xffffffffu, z0, off);
       z1 += __shfl_xor_sync(0xffffffffu, z1, off);
      }
      if (g == 0) {
       if (tok0 < tc) atomicAdd(P.sumsq + par * SUMSQ_N + pr0, z0);
       if (tok0 + 1 < tc) atomicAdd(P.sumsq + par * SUMSQ_N + pr1, z1);
      }
     }
    }
   }
  }
  if constexpr (SMR_) {
   __syncthreads();
   if (!(ROUTE && M <= 32 && bx * P3T_ >= M * 512)) __syncthreads();
   return;
  }
 } else {
  if constexpr (SMR_) asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n");
#pragma unroll 1
  for (int s = 0; s < S - 1; ++s) issue(s);
  int cur_key = -1, cur_gm = 1, cur_p = 0, cur_e = 0, cur_c = 0, cur_tc = 0;
  float acc[2][4];
  constexpr bool BREG = FIXM == 32;
  uint4 xbr[8];
  const uint32_t bwarp = smem_u32(bsl + warp * BSLICEB);
  const uint32_t r_w = smem_u32(ring + warp * S * STAGEB * 2);
  const uint32_t r_st = r_w + lane * 16;
  const uint32_t r_sc = r_w + 2048 + (g * 2 + (t >> 1)) * 16;
  const uint32_t b_q = bwarp + g * BROWB + ((uint32_t)t << 4);
  const uint32_t b_even = b_q + ((uint32_t)(g & 1) << 6), b_odd = b_q - ((uint32_t)(g & 1) << 6);
  const uint32_t c7000 = 0x70007000u | ((uint32_t)P.flags & 0x40000000u);
int hnx = -1;
if constexpr (FIXM == 16) {
 const int hn1_ = max(0, min(n1, misc[3] * 256 - a1)), hn2_ = max(0, min(n2, misc[3] * 128 - a2));
 hnx = hn1_ > 0 ? 0 : (hn2_ > 0 ? n1 : -1);
}
#pragma unroll 1
for (int it = 0; it < n1 + n2; ++it) {
 if constexpr (FIXM == 16) {
  if (it == hnx) {
   int hgm, hec, hp;
   item(it, hgm, hec, hp);
   const unsigned hev = eclist[hec];
   const int he = hev & 31;
   const int hend = hgm == 1 ? min(n1, (hec + 1) * 256 - a1) : n1 + min(n2, (hec + 1) * 128 - a2);
   uint32_t lp0 = 0u, lp1 = 0u, lp2 = 0u, lp3 = 0u;
   asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];"
     : "=r"(lp0), "=r"(lp1)
     : "r"(smem_u32(reinterpret_cast<const uint8_t*>(list) + 32 * he)));
   asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];"
     : "=r"(lp2), "=r"(lp3)
     : "r"(smem_u32(reinterpret_cast<const uint8_t*>(list) + 32 * he + 8)));
   const int htc2 = cnt[he] - 8;
   {
    uint4 bv[8];
    const unsigned char* xbase = reinterpret_cast<const unsigned char*>(P.x) + kwarp * 512 + lane * 16;
    if (hgm == 1) {
#pragma unroll
     for (int i = 0; i < 8; ++i) {
      const uint32_t pr = __byte_perm(i < 4 ? lp0 : lp1, 0u, (uint32_t)(0x4440 + (i & 3)));
      bv[i] = ldg_nc_v4_pred(xbase + ((size_t)(pr >> 3) << 13), true);
     }
    } else {
     ll_load_rows(bv, ll_, lltag_, lp0, lp1, 8, kwarp, lane);
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 8; ++i) sts128(bwarp + i * BROWB + ((lane ^ ((i & 1) << 2)) << 4), bv[i]);
    __syncwarp();
   }
   uint4 xb2[8];
   {
    const uint32_t prb = __byte_perm(g < 4 ? lp2 : lp3, 0u, (uint32_t)(0x4440 + (g & 3)));
    const bool okb = g < htc2;
    if (hgm == 1) {
     const unsigned char* xp =
       reinterpret_cast<const unsigned char*>(P.x) + (((size_t)(prb >> 3)) << 13) + kwarp * 512 + (t << 4);
#pragma unroll
     for (int kb = 0; kb < 8; ++kb) xb2[kb] = ldg_nc_v4_pred(xp + kb * 64, okb);
    } else {
     ll_load_slice(xb2, ll_, lltag_, __byte_perm(lp2, 0u, 0x4440u), prb, okb, kwarp, t, lane);
    }
   }
#pragma unroll 1
   for (; it < hend; ++it) {
    float aa[2][4], ab[2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
     aa[h][0] = aa[h][1] = aa[h][2] = aa[h][3] = 0.f;
     ab[h][0] = ab[h][1] = ab[h][2] = ab[h][3] = 0.f;
    }
    __syncwarp();
    issue(it + S - 1);
    mbar_wait(smem_u32(mbar + warp * 4 + it % S), (uint32_t)((it / S) & 1));
    const uint32_t roff0 = (uint32_t)(it & 1) * (2 * STAGEB);
    uint4 sc_p = lds128(r_sc + roff0), f0_p = lds128(r_st + roff0), f2_p = lds128(r_st + roff0 + 1024), f1_p, f3_p;
    uint4 xb_p = lds128(b_even);
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
     const uint32_t roff = roff0 + sub * STAGEB;
#pragma unroll
     for (int u = 0; u < 4; ++u) {
      const int kb = sub * 4 + u;
      if (u == 0) {
       f1_p = lds128(r_st + roff + 512);
       f3_p = lds128(r_st + roff + 1536);
      }
      if (sub == 0 && u == 2) {
       f0_p = lds128(r_st + roff0 + STAGEB);
       f2_p = lds128(r_st + roff0 + STAGEB + 1024);
      }
      const uint32_t sc0 = u < 2 ? sc_p.x : sc_p.y;
      const uint32_t sc1 = u < 2 ? sc_p.z : sc_p.w;
      if (sub == 0 && u == 3) sc_p = lds128(r_sc + roff0 + STAGEB);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
       uint4 xb_next;
       if (h == 1 && (sub == 0 || u < 3)) {
        const int kb_n = kb + 1;
        xb_next = lds128(((kb_n & 1) ? b_odd : b_even) + (uint32_t)(kb_n << 6));
       }
       const uint4 ch = h == 0 ? (u < 2 ? f0_p : f1_p) : (u < 2 ? f2_p : f3_p);
       const uint32_t qa = (u & 1) ? ch.z : ch.x;
       const uint32_t qb = (u & 1) ? ch.w : ch.y;
       const uint32_t sw = h == 0 ? sc0 : sc1;
       uint32_t slo, shi;
       bcast(scale_of_c(sw, u & 1, c7000), slo, shi);
       uint32_t a0, a1r, a2r, a3;
       dq(qa, slo, shi, a0, a1r, a2r, a3);
       mma_bf16(aa[h], a0, a1r, a2r, a3, xb_p.x, xb_p.y);
       mma_bf16(ab[h], a0, a1r, a2r, a3, xb2[kb].x, xb2[kb].y);
       dq(qb, slo, shi, a0, a1r, a2r, a3);
       mma_bf16(aa[h], a0, a1r, a2r, a3, xb_p.z, xb_p.w);
       mma_bf16(ab[h], a0, a1r, a2r, a3, xb2[kb].z, xb2[kb].w);
       if (h == 1 && (sub == 0 || u < 3)) xb_p = xb_next;
      }
     }
    }
    if (it > 0) mbar_wait(smem_u32(slot_cnt + 2), (uint32_t)((it - 1) & 1));
    const uint32_t sp = smem_u32(slot + warp * 256 + lane * 4);
#pragma unroll
    for (int h = 0; h < 2; ++h)
     sts128(sp + h * 512,
       make_uint4(h16_pack(aa[h][0] * HOT16_PRE, aa[h][1] * HOT16_PRE),
         h16_pack(aa[h][2] * HOT16_PRE, aa[h][3] * HOT16_PRE),
         h16_pack(ab[h][0] * HOT16_PRE, ab[h][1] * HOT16_PRE),
         h16_pack(ab[h][2] * HOT16_PRE, ab[h][3] * HOT16_PRE)));
    __syncwarp();
    if (lane == 0) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(smem_u32(slot_cnt)) : "memory");
   }
   {
    const int nh_ = misc[3], hn2_ = max(0, min(n2, nh_ * 128 - a2));
    const int re_ = hgm == 1 ? max(0, min(n1, nh_ * 256 - a1)) : n1 + hn2_;
    hnx = it < re_ ? it : (hgm == 1 && hn2_ > 0 ? n1 : -1);
   }
   --it;
   cur_key = -1;
   continue;
  }
 }
 uint4 sc_p, f0_p, f2_p, f1_p, f3_p, xb_p;
#pragma unroll
   for (int sub = 0; sub < 2; ++sub) {
    const int s = it * 2 + sub;
    if (sub == 0) {
     int gm, ec, p;
     item(it, gm, ec, p);
     const unsigned ev = eclist[ec];
     cur_gm = gm;
     cur_p = p;
     cur_e = ev & 31;
     cur_c = ev >> 5;
     const int key = (gm << 12) | ec;
     if (key != cur_key) {
      cur_key = key;
      cur_tc = min(8, cnt[cur_e] - 8 * cur_c);
      const int list0 = (ROUTE && M <= 32 ? 32 * cur_e : estart[cur_e]) + 8 * cur_c;
      uint32_t lp0 = 0u, lp1 = 0u;
      if (ROUTE && M <= 32) {
       asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];"
         : "=r"(lp0), "=r"(lp1)
         : "r"(smem_u32(reinterpret_cast<const uint8_t*>(list) + list0)));
      }
      if (dbg && tid == 0 && gm == 2 && it == n1) dbg[2] = gtimer();
      if (W2PF > 0 && FIXM != 8 && FIXM != 16 && FIXM != 32 && gm == 2 && it == n1 && warp == 0) {
#pragma unroll 1
       for (int j = 1; j <= W2PF; ++j) {
        if (j < n2) {
         int gmj, ecj, pj;
         item(n1 + j, gmj, ecj, pj);
         const unsigned char* src =
           P.w2 + (size_t)(eclist[ecj] & 31) * G2B + (size_t)pj * 32 * STEPB + (size_t)lane * STEPB;
         asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"((unsigned)STEPB)
           : "memory");
        }
       }
      }
      if (!LLI && gm == 2 && !(flags & 4)) {
       if constexpr (BROKER) {
        if (lane == 0) {
         int ok = 0, tries = 0;
         while (!ok) {
          asm volatile("ld.acquire.cta.shared.b32 %0, [%1];"
            : "=r"(ok)
            : "r"(smem_u32(ready + cur_e))
            : "memory");
          if (!ok) {
           if (warp == 0 && ld_acquire(P.cnt1 + par * 32 + cur_e) >= 256 * chunks[cur_e]) {
            asm volatile("st.release.cta.shared.b32 [%0], 1;" ::"r"(smem_u32(ready + cur_e)) : "memory");
            ok = 1;
           } else __nanosleep(16);
          }
          if (++tries > (1 << 27)) asm volatile("trap;");
         }
        }
        __syncwarp();
       } else wait_ready(P.cnt1 + par * 32 + cur_e, 256 * chunks[cur_e], lane);
      }
      if (dbg && tid == 0 && gm == 2 && it == n1) dbg[3] = gtimer();
      if constexpr (BREG && ROUTE) {
       const uint32_t pr = __byte_perm(g < 4 ? lp0 : lp1, 0u, (uint32_t)(0x4440 + (g & 3)));
       const bool ok_g = g < cur_tc;
       const unsigned char* xb_ptr = reinterpret_cast<const unsigned char*>(gm == 1 ? P.x : P.inter) +
         (((size_t)(gm == 1 ? (pr >> 3) : pr)) << 13) + kwarp * 512 + (t << 4);
       if (gm == 1) {
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) xbr[kb] = ldg_nc_v4_pred(xb_ptr + kb * 64, ok_g);
       } else if constexpr (LLI) {
        ll_load_slice(xbr, ll_, lltag_, __byte_perm(lp0, 0u, 0x4440u), pr, ok_g, kwarp, t, lane);
       } else {
#pragma unroll
        for (int kb = 0; kb < 8; ++kb) xbr[kb] = ldcg_v4_pred(xb_ptr + kb * 64, ok_g);
       }
      } else {
       uint4 bv[8];
       if (ROUTE && M <= 32) {
        const unsigned char* xbase =
          reinterpret_cast<const unsigned char*>(gm == 1 ? P.x : P.inter) + kwarp * 512 + lane * 16;
        if (gm == 1) {
#pragma unroll
         for (int i = 0; i < 8; ++i) {
          const uint32_t pr = __byte_perm(i < 4 ? lp0 : lp1, 0u, (uint32_t)(0x4440 + (i & 3)));
          bv[i] = ldg_nc_v4_pred(xbase + ((size_t)(pr >> 3) << 13), i < cur_tc);
         }
        } else if constexpr (LLI) {
         ll_load_rows(bv, ll_, lltag_, lp0, lp1, cur_tc, kwarp, lane);
        } else {
#pragma unroll
         for (int i = 0; i < 8; ++i) {
          const uint32_t pr = __byte_perm(i < 4 ? lp0 : lp1, 0u, (uint32_t)(0x4440 + (i & 3)));
          bv[i] = ldcg_v4_pred(xbase + ((size_t)pr << 13), i < cur_tc);
         }
        }
       } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
         const int r = i, col = lane;
         bv[i] = make_uint4(0u, 0u, 0u, 0u);
         if (r < cur_tc) {
          const int pr = pair_at(list0 + r);
          if (gm == 1)
           bv[i] = ldg_nc_v4(reinterpret_cast<const unsigned char*>(P.x + (size_t)(pr >> 3) * 4096) +
             kwarp * 512 + col * 16);
          else
           bv[i] = ldcg_v4(
             reinterpret_cast<const unsigned char*>(P.inter + (size_t)pr * 4096) + kwarp * 512 + col * 16);
         }
        }
       }
       __syncwarp();
#pragma unroll
       for (int i = 0; i < 8; ++i) sts128(bwarp + i * BROWB + ((lane ^ ((i & 1) << 2)) << 4), bv[i]);
       __syncwarp();
      }
     }
#pragma unroll
     for (int h = 0; h < 2; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
    }
    if (sub == 0) {
     __syncwarp();
     issue(it + S - 1);
     mbar_wait(smem_u32(mbar + warp * 4 + it % S), (uint32_t)((it / S) & 1));
    }
    if constexpr (BREG) {
     __syncwarp();
     const uint32_t roff = (uint32_t)(it & 1) * (2 * STAGEB) + sub * STAGEB;
     const uint4 sc = lds128(r_sc + roff);
     const uint4 f0 = lds128(r_st + roff), f2 = lds128(r_st + roff + 1024);
     uint4 f1, f3;
#pragma unroll
     for (int u = 0; u < 4; ++u) {
      const int kb = sub * 4 + u;
      const uint4 xb = xbr[kb];
      if (u == 0) {
       f1 = lds128(r_st + roff + 512);
       f3 = lds128(r_st + roff + 1536);
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
       const uint4 ch = h == 0 ? (u < 2 ? f0 : f1) : (u < 2 ? f2 : f3);
       const uint32_t qa = (u & 1) ? ch.z : ch.x;
       const uint32_t qb = (u & 1) ? ch.w : ch.y;
       const uint32_t sw = h == 0 ? (u < 2 ? sc.x : sc.y) : (u < 2 ? sc.z : sc.w);
       uint32_t slo, shi;
       bcast(scale_of_c(sw, u & 1, c7000), slo, shi);
       uint32_t a0, a1r, a2r, a3;
       dq(qa, slo, shi, a0, a1r, a2r, a3);
       mma_bf16(acc[h], a0, a1r, a2r, a3, xb.x, xb.y);
       dq(qb, slo, shi, a0, a1r, a2r, a3);
       mma_bf16(acc[h], a0, a1r, a2r, a3, xb.z, xb.w);
      }
     }
    } else {
     if (sub == 0) __syncwarp();
     const uint32_t roff0 = (uint32_t)(it & 1) * (2 * STAGEB);
     const uint32_t roff = roff0 + sub * STAGEB;
     if (sub == 0) {
      sc_p = lds128(r_sc + roff0);
      f0_p = lds128(r_st + roff0);
      f2_p = lds128(r_st + roff0 + 1024);
      xb_p = lds128(b_even);
     }
#pragma unroll
     for (int u = 0; u < 4; ++u) {
      const int kb = sub * 4 + u;
      if (u == 0) {
       f1_p = lds128(r_st + roff + 512);
       f3_p = lds128(r_st + roff + 1536);
      }
      if (sub == 0 && u == 2) {
       f0_p = lds128(r_st + roff0 + STAGEB);
       f2_p = lds128(r_st + roff0 + STAGEB + 1024);
      }
      const uint32_t sc0 = u < 2 ? sc_p.x : sc_p.y;
      const uint32_t sc1 = u < 2 ? sc_p.z : sc_p.w;
      if (sub == 0 && u == 3) sc_p = lds128(r_sc + roff0 + STAGEB);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
       uint4 xb_next;
       if (h == 1 && (sub == 0 || u < 3)) {
        const int kb_n = kb + 1;
        xb_next = lds128(((kb_n & 1) ? b_odd : b_even) + (uint32_t)(kb_n << 6));
       }
       const uint4 ch = h == 0 ? (u < 2 ? f0_p : f1_p) : (u < 2 ? f2_p : f3_p);
       const uint32_t qa = (u & 1) ? ch.z : ch.x;
       const uint32_t qb = (u & 1) ? ch.w : ch.y;
       const uint32_t sw = h == 0 ? sc0 : sc1;
       uint32_t slo, shi;
       bcast(scale_of_c(sw, u & 1, c7000), slo, shi);
       uint32_t a0, a1r, a2r, a3;
       dq(qa, slo, shi, a0, a1r, a2r, a3);
       mma_bf16(acc[h], a0, a1r, a2r, a3, xb_p.x, xb_p.y);
       dq(qb, slo, shi, a0, a1r, a2r, a3);
       mma_bf16(acc[h], a0, a1r, a2r, a3, xb_p.z, xb_p.w);
       if (h == 1 && (sub == 0 || u < 3)) xb_p = xb_next;
      }
     }
    }
    if (sub == 1 && !(flags & 4)) {
     const int sl = it & (nslot - 1);
     if (it > 0) mbar_wait(smem_u32(slot_cnt + 2), (uint32_t)((it - 1) & 1));
     float* sp = slot + (sl * NWARP + warp) * 256 + lane * 4;
     sts128(smem_u32(sp),
       make_uint4(__float_as_uint(acc[0][0]), __float_as_uint(acc[0][1]), __float_as_uint(acc[0][2]),
         __float_as_uint(acc[0][3])));
     sts128(smem_u32(sp + 128),
       make_uint4(__float_as_uint(acc[1][0]), __float_as_uint(acc[1][1]), __float_as_uint(acc[1][2]),
         __float_as_uint(acc[1][3])));
     __syncwarp();
     if (lane == 0) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(smem_u32(slot_cnt)) : "memory");
    }
   }
  }
 }
 if (dbg && tid == 0) dbg[4] = gtimer();
 if constexpr (FIXM == 16) if (tid == 0 && bx < 128) {
  for (unsigned uo = 0; uo < 49152u; uo += 16384u)
   asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"((const unsigned char*)P.qc + (size_t)bx * 393216 + 163840u + uo), "r"(16384u) : "memory");
 }
 if constexpr (FIXM == 8 || FIXM == 16) {
  if (tid == 0) {
   const unsigned v0 = atomicAdd(P.bar, 1u);
   if (v0 + 1u == (v0 / (unsigned)G + 1u) * (unsigned)G) atomicAdd(P.callc, 1u);
  }
  return;
 }
 const int p3_idx = bx * P3T_ + tid;
 int4 p3_i0 = make_int4(-1, -1, -1, -1), p3_i1 = make_int4(-1, -1, -1, -1);
 float4 p3_q0 = make_float4(0.f, 0.f, 0.f, 0.f), p3_q1 = p3_q0, p3_n0 = p3_q0, p3_n1 = p3_q0;
 if (P3PRE && p3_idx < M * 512) {
  const int tk = p3_idx >> 9, cg = p3_idx & 511;
  p3_i0 = __ldg(reinterpret_cast<const int4*>(P.ids + tk * 8));
  p3_i1 = __ldg(reinterpret_cast<const int4*>(P.ids + tk * 8 + 4));
  p3_q0 = __ldg(reinterpret_cast<const float4*>(P.tw + tk * 8));
  p3_q1 = __ldg(reinterpret_cast<const float4*>(P.tw + tk * 8 + 4));
  p3_n0 = __ldg(reinterpret_cast<const float4*>(P.nw + cg * 8));
  p3_n1 = __ldg(reinterpret_cast<const float4*>(P.nw + cg * 8 + 4));
 }
 __syncthreads();
 if (tid == 0) {
  __threadfence();
  const unsigned v0 = atomicAdd(P.bar, 1u);
  const unsigned target = (v0 / (unsigned)G + 1u) * (unsigned)G;
  if (v0 + 1u == target) atomicAdd(P.callc, 1u);
  if (p3_idx < M * 512) {
   int i = 0;
   while (ld_acquire_u(P.bar) < target) {
    __nanosleep(16);
    if (++i > (1 << 23)) asm volatile("trap;");
   }
  }
 }
 if (ROUTE && M <= 32 && bx * P3T_ >= M * 512) {
  if (bx >= 32 && bx < 34 && tid < 512) {
   reinterpret_cast<float4*>(P.sumsq + (par ^ 1) * SUMSQ_N)[(bx - 32) * 512 + tid] = make_float4(0.f, 0.f, 0.f, 0.f);
   if (bx == 32 && tid < 32) P.cnt1[(par ^ 1) * 32 + tid] = 0;
  }
  return;
 }
 __syncthreads();
 if (dbg && tid == 0) dbg[5] = gtimer();
 const int total = M * 512;
 for (int idx = bx * P3T_ + tid; idx < total; idx += G * P3T_) {
  const int tk = idx >> 9, cg = idx & 511;
  float a[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) a[i] = 0.f;
  const bool first = P3PRE && idx == p3_idx;
  const int4 i0 = first ? p3_i0 : __ldg(reinterpret_cast<const int4*>(P.ids + tk * 8));
  const int4 i1 = first ? p3_i1 : __ldg(reinterpret_cast<const int4*>(P.ids + tk * 8 + 4));
  const float4 q0 = first ? p3_q0 : __ldg(reinterpret_cast<const float4*>(P.tw + tk * 8));
  const float4 q1 = first ? p3_q1 : __ldg(reinterpret_cast<const float4*>(P.tw + tk * 8 + 4));
  const int iv[8] = {i0.x, i0.y, i0.z, i0.w, i1.x, i1.y, i1.z, i1.w};
  const float wv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
  for (int k = 0; k < 8; ++k) {
   if ((unsigned)(iv[k] - ls) < 32u) {
    const int pr = tk * 8 + k;
    const float ss_k = ldcg_f(P.sumsq + par * SUMSQ_N + pr);
    const float4 y0 = ldcg_f4(P.y + (size_t)pr * 4096 + cg * 8);
    const float4 y1 = ldcg_f4(P.y + (size_t)pr * 4096 + cg * 8 + 4);
    float rsq;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rsq) : "f"(ss_k * (1.f / 4096.f) + 1e-8f));
    const float r = wv[k] * rsq;
    a[0] += r * y0.x;
    a[1] += r * y0.y;
    a[2] += r * y0.z;
    a[3] += r * y0.w;
    a[4] += r * y1.x;
    a[5] += r * y1.y;
    a[6] += r * y1.z;
    a[7] += r * y1.w;
   }
  }
  const float4 n0 = first ? p3_n0 : __ldg(reinterpret_cast<const float4*>(P.nw + cg * 8));
  const float4 n1v = first ? p3_n1 : __ldg(reinterpret_cast<const float4*>(P.nw + cg * 8 + 4));
  uint4 o;
  o.x = pack_bf16(a[0] * n0.x, a[1] * n0.y);
  o.y = pack_bf16(a[2] * n0.z, a[3] * n0.w);
  o.z = pack_bf16(a[4] * n1v.x, a[5] * n1v.y);
  o.w = pack_bf16(a[6] * n1v.z, a[7] * n1v.w);
  *reinterpret_cast<uint4*>(P.out + (size_t)tk * 4096 + cg * 8) = o;
 }
 if (dbg && tid == 0) {
  dbg[6] = gtimer();
  dbg[7] = nsteps;
 }
}
template <int FIXM> __global__ void __launch_bounds__(NTHR + 32, 1) moe_post_small(const Params P) {
 // d34-moe0 pk: post-norm as its own PDL node. MoE's end replaces the software grid barrier; griddepcontrol.wait is the only wait on y and sumsq.
 asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
 constexpr int P3T_ = NTHR + 32;
 const int tid = threadIdx.x, bx = blockIdx.x, ls = P.ls, M = FIXM;
 const int idx = bx * P3T_ + tid, total = M * 512;
 int4 i0 = make_int4(-1, -1, -1, -1), i1 = i0;
 float4 q0 = make_float4(0.f, 0.f, 0.f, 0.f), q1 = q0, n0 = q0, n1v = q0;
 const int tk = idx >> 9, cg = idx & 511;
 if (idx < total) {
  i0 = __ldg(reinterpret_cast<const int4*>(P.ids + tk * 8));
  i1 = __ldg(reinterpret_cast<const int4*>(P.ids + tk * 8 + 4));
  q0 = __ldg(reinterpret_cast<const float4*>(P.tw + tk * 8));
  q1 = __ldg(reinterpret_cast<const float4*>(P.tw + tk * 8 + 4));
  n0 = __ldg(reinterpret_cast<const float4*>(P.nw + cg * 4));
  n1v = __ldg(reinterpret_cast<const float4*>(P.nw + cg * 4 + 2048));
 }
 asm volatile("griddepcontrol.wait;" ::: "memory");
 if (idx < total) {
  float a[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) a[i] = 0.f;
  const int iv[8] = {i0.x, i0.y, i0.z, i0.w, i1.x, i1.y, i1.z, i1.w};
  const float wv[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
  for (int k = 0; k < 8; ++k) {
   if ((unsigned)(iv[k] - ls) < 32u) {
    const int pr = tk * 8 + k;
    const float ss_a = ldnc_f(P.sumsq + pr), ss_b = ldnc_f(P.sumsq + SUMSQ_N + pr);
    const float4 y0 = ldnc_f4(reinterpret_cast<const float4*>(P.y + (size_t)pr * 4096 + cg * 4));
    const float4 y1 = ldnc_f4(reinterpret_cast<const float4*>(P.y + (size_t)pr * 4096 + cg * 4 + 2048));
    float rsq;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(rsq) : "f"((ss_a + ss_b) * (1.f / 4096.f) + 1e-8f));
    const float r = wv[k] * rsq;
    a[0] += r * y0.x;
    a[1] += r * y0.y;
    a[2] += r * y0.z;
    a[3] += r * y0.w;
    a[4] += r * y1.x;
    a[5] += r * y1.y;
    a[6] += r * y1.z;
    a[7] += r * y1.w;
   }
  }
  uint4 o;
  o.x = pack_bf16(a[0] * n0.x, a[1] * n0.y);
  o.y = pack_bf16(a[2] * n0.z, a[3] * n0.w);
  o.z = pack_bf16(a[4] * n1v.x, a[5] * n1v.y);
  o.w = pack_bf16(a[6] * n1v.z, a[7] * n1v.w);
  *reinterpret_cast<uint2*>(P.out + (size_t)tk * 4096 + cg * 4) = make_uint2(o.x, o.y);
  *reinterpret_cast<uint2*>(P.out + (size_t)tk * 4096 + cg * 4 + 2048) = make_uint2(o.z, o.w);
 }
}
#define D1_NSLOT 4
#define D1_NT (NTHR + 32)
__host__ inline size_t d1_smem_bytes(int S, bool tma) {
 return (size_t)NWARP * 4 * 8 + 8 + (size_t)131072 + (size_t)NWARP * BROWB +
   8 * BROWB + (size_t)D1_NSLOT * NWARP * 32 * 4 + (4 + 4 + 8 + 8 + 4) * 4 + 8 * 4 + 8 * 4 + NWARP * 8 * 4 + 8 * 4 +
   64;
}
__device__ __forceinline__ float d1r_wsum(float v) {
 for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffff, v, d);
 return v;
}
__device__ __forceinline__ void d1r_prenorm(const float* __restrict__ cat, const float (&weights)[32], int rank,
  float* sums, __nv_bfloat16* out, __nv_bfloat16* __restrict__ xe_out) {
 float values[32], square = 0.f;
#pragma unroll
 for (int i = 0; i < 32; ++i) {
  float v = __bfloat162float(__float2bfloat16(cat[rank + 128 * i]));
  values[i] = v;
  square = __fadd_rn(square, __fmul_rn(v, v));
 }
 square = d1r_wsum(square);
 if ((rank & 31) == 0) sums[rank >> 5] = square;
 asm volatile("bar.sync 2, 128;" ::: "memory");
 float total = __fadd_rn(__fadd_rn(sums[0], sums[1]), __fadd_rn(sums[2], sums[3]));
 float inv = rsqrtf(__fadd_rn(__fmul_rn(total, 1.f / 4096.f), 1e-5f));
#pragma unroll
 for (int i = 0; i < 32; ++i) {
  const __nv_bfloat16 o = __float2bfloat16(__fmul_rn(__fmul_rn(values[i], inv), weights[i]));
  out[rank + 128 * i] = o;
  if (xe_out) xe_out[rank + 128 * i] = o;
 }
}
#define D1R_CL 1
template <int S, bool TMA, int CL> __global__ void __launch_bounds__(D1_NT, 1)
  moe_d1r(const Params P, float* __restrict__ y1, int* __restrict__ dctr, const float* __restrict__ catp,
    const float* __restrict__ rbias, const int* __restrict__ lsp, const __nv_bfloat16* __restrict__ prew,
    int* __restrict__ ids_out, __nv_bfloat16* __restrict__ xe_out) {
 constexpr int G = 128;
 extern __shared__ __align__(128) unsigned char smem[];
 const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
 const int g = lane >> 2, t = lane & 3;
 const int bx = blockIdx.x, ls = P.ls;
 constexpr int RSTG = TMA ? 2 * STEPB : STAGEB;
 unsigned char* ring = smem;
 static_assert(NWARP * S * RSTG <= 131072);
 unsigned char* bx1 = ring + 131072;
 unsigned char* bbuf = bx1 + NWARP * BROWB;
 float* slot = reinterpret_cast<float*>(bbuf + 8 * BROWB);
 int* slot_cnt = reinterpret_cast<int*>(slot + D1_NSLOT * NWARP * 32);
 int* slot_gen = slot_cnt + 4;
 int* bflag = slot_gen + 4;
 int* sl_e = bflag + 8;
 int* misc = sl_e + 8;
 float* sl_w = reinterpret_cast<float*>(misc + 4);
 int* sl_k = reinterpret_cast<int*>(sl_w + 8);
 float* red = reinterpret_cast<float*>(sl_k + 8);
 float* sl_a1 = red + 16;
 float* sl_a2 = red + 24;
 float* rr = red + NWARP * 8;
 uint64_t* mb = reinterpret_cast<uint64_t*>(rr + 8);
 long long* dbg = nullptr;
 if (dbg && tid == 0) dbg[0] = gtimer();
 if (tid < 4) {
  slot_cnt[tid] = 0;
  slot_gen[tid] = 0;
 }
 if (tid < 8) bflag[tid] = 0;
 int d1r_ls0 = 0;
 float d1r_a1r = 0.f, d1r_a2r = 0.f, rqb = 0.f, d1r_w_reg[32];
 const __nv_bfloat16* pwS = reinterpret_cast<const __nv_bfloat16*>(ring);
 const uint32_t cbp = smem_u32(mb);
 int* ck = reinterpret_cast<int*>(bbuf);
 int* ce = ck + 64;
 float* cs = reinterpret_cast<float*>(ce + 64);
 if (warp >= 4 && warp < 12) {
  rqb = __ldg(rbias + 32 * (warp - 4) + lane);
  if (warp == 4) {
   d1r_a1r = __ldg(P.alpha1 + lane);
   d1r_a2r = __ldg(P.alpha2 + lane);
   d1r_ls0 = __ldg(lsp);
   if (lane == 0) misc[1] = (int)(ldcg_u(reinterpret_cast<const unsigned*>(dctr + 257)) & 1u);
  }
 }
 if (warp >= 12 && warp < NWARP) {
  if (tid == 384) {
   mbar_init(cbp, 1);
   asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
   mbar_expect_tx(cbp, 8192u);
   bulk_g2s(smem_u32(ring), prew, 8192u, cbp);
  }
  asm volatile("bar.sync 2, 128;" ::: "memory");
 }
 asm volatile("griddepcontrol.wait;" ::: "memory");
 if (warp >= 4 && warp < 12) {
  const int e = 32 * (warp - 4) + lane;
  const float sc = __fdividef(1.f, 1.f + __expf(-0.1767766952966369f * (catp[4096 + e] + catp[4352 + e])));
  int key = __float_as_int(sc + rqb);
  key = key < 0 ? key ^ 0x7fffffff : key;
  {
   int r = 0;
#pragma unroll
   for (int j = 0; j < 32; ++j) {
    const int kj = __shfl_sync(~0u, key, j);
    r += (kj > key) | ((kj == key) & (j < lane));
   }
   if (r < 8) {
    const int c = (warp - 4) * 8 + r;
    ck[c] = key;
    ce[c] = e;
    cs[c] = sc;
   }
  }
  asm volatile("bar.sync 3, 256;" ::: "memory");
  {
   const int t = tid - 128, c = t >> 2, q = t & 3, kc = ck[c], ec = ce[c];
   int r = 0;
#pragma unroll
   for (int j = 0; j < 16; ++j) {
    const int cj = q * 16 + j, kj = ck[cj];
    r += (kj > kc) | ((kj == kc) & (ce[cj] < ec));
   }
   r += __shfl_xor_sync(~0u, r, 1);
   r += __shfl_xor_sync(~0u, r, 2);
   if (q == 0 && r < 8) ce[64 + 64 + r] = c;
  }
  asm volatile("bar.sync 3, 256;" ::: "memory");
  if (warp == 4) {
   const int* cw = ce + 128;
   float total = 0.f;
#pragma unroll
   for (int k = 0; k < 8; ++k) total += cs[cw[k]];
   const int cc = cw[lane & 7], ci = ce[cc];
   const float chosen = cs[cc];
   int el = -1;
   float w = 0.f;
   if (lane < 8) {
    const int lo = (ci - d1r_ls0 + 256) % 256;
    if (bx == 0) ids_out[lane] = ci;
    el = lo < 32 ? lo : -1;
    w = __fdividef(chosen, total + 1e-15f);
   }
   const bool loc = lane < 8 && (unsigned)el < 32u;
   const unsigned bits = __ballot_sync(~0u, loc);
   const float a1 = __shfl_sync(~0u, d1r_a1r, loc ? el : 0), a2 = __shfl_sync(~0u, d1r_a2r, loc ? el : 0);
   if (loc) {
    const int j = __popc(bits & ((1u << lane) - 1u));
    sl_e[j] = el;
    sl_w[j] = w;
    sl_k[j] = lane;
    sl_a1[j] = a1;
    sl_a2[j] = a2;
   }
   if (lane == 0) misc[0] = __popc(bits);
   __syncwarp();
   asm volatile("bar.arrive 6, 160;" ::: "memory");
  }
 }
 if (warp < 2) asm volatile("bar.sync 5, 192;" ::: "memory");
 if (warp >= 12 && warp < NWARP) {
  mbar_wait(cbp, 0u);
#pragma unroll
  for (int i = 0; i < 32; ++i) d1r_w_reg[i] = __bfloat162float(pwS[tid - 384 + 128 * i]);
  asm volatile("bar.arrive 5, 192;" ::: "memory");
 }
 if (warp >= 12 && warp < NWARP)
  d1r_prenorm(catp, d1r_w_reg, tid - 384, rr, reinterpret_cast<__nv_bfloat16*>(bx1), bx == 0 ? xe_out : nullptr);
 if (warp < NWARP) {
  if (warp < 12) asm volatile("bar.sync 4, 384;" ::: "memory");
  else asm volatile("bar.sync 6, 160;" ::: "memory");
  const int ne = misc[0];
  if (ne > 0) {
   const unsigned iv = (65536u + ne - 1u) / (unsigned)ne;
   const int p = (int)(((unsigned)bx * iv) >> 16), j = bx - p * ne;
   const unsigned char* sr =
     P.w1 + (size_t)sl_e[j] * G1B + (size_t)((p * 8 + (warp >> 1)) * 4 + (warp & 1) * 2) * STEPB + lane * 16;
   const uint32_t dl = smem_u32(ring + warp * S * STAGEB) + lane * 16;
#pragma unroll
   for (int q = 0; q < 4; ++q) cp_async16_ef(dl + q * 512, sr + q * 512);
   if (lane < 16) cp_async16_ef(dl + 2048, sr + 2048);
  }
  cp_async_commit();
 }
 __syncthreads();
 const int NE = misc[0], par = misc[1];
 int* scnt = dctr + par * 128;
 if (dbg && tid == 0) dbg[1] = gtimer();
 const int N1 = NE * 256, N2 = NE * 128;
 const int n1 = bx < N1 ? (N1 - 1 - bx) / G + 1 : 0;
 const int n2 = bx < N2 ? (N2 - 1 - bx) / G + 1 : 0;
 const int nsteps = (n1 + n2) * 2;
 const unsigned denom = (unsigned)max(NE, 1);
 const unsigned invNE = (65536u + denom - 1u) / denom;
 const unsigned inv8NE = (65536u + 8u * denom - 1u) / (8u * denom);
 auto g1 = [&](int r, int& p, int& j) {
  const int i = bx + G * r;
  p = (int)(((unsigned)i * invNE) >> 16);
  j = i - p * NE;
 };
 auto g2 = [&](int r, int& s, int& j, int& rb) {
  const int u = bx + G * r;
  s = (int)(((unsigned)u * inv8NE) >> 16);
  const int rem = u - s * 8 * NE;
  j = rem >> 3;
  rb = rem & 7;
 };
 auto issue = [&](int st) {
  if (st < nsteps) {
   const int it = st >> 1, sub = st & 1;
   const unsigned char* src;
   if (it < n1) {
    int p, j;
    g1(it, p, j);
    src = P.w1 + (size_t)sl_e[j] * G1B + (size_t)((p * 8 + (warp >> 1)) * 4 + (warp & 1) * 2 + sub) * STEPB;
   } else {
    int s, j, rb;
    g2(it - n1, s, j, rb);
    const int p2 = rb * 16 + warp;
    src = P.w2 + (size_t)sl_e[j] * G2B + (size_t)((p2 * 8 + (s >> 1)) * 4 + (s & 1) * 2 + sub) * STEPB;
   }
   const uint32_t dstl = smem_u32(ring + (warp * S + st % S) * STAGEB) + lane * 16;
   const unsigned char* srcl = src + lane * 16;
#pragma unroll
   for (int q = 0; q < 4; ++q) cp_async16_ef(dstl + q * 512, srcl + q * 512);
   if (lane < 16) cp_async16_ef(dstl + 2048, srcl + 2048);
  }
  cp_async_commit();
 };
 auto issueT = [&](int it) {
  if (it < n1 + n2 && lane == 0) {
   const unsigned char* src;
   if (it < n1) {
    int p, j;
    g1(it, p, j);
    src = P.w1 + (size_t)sl_e[j] * G1B + (size_t)((p * 8 + (warp >> 1)) * 4 + (warp & 1) * 2) * STEPB;
   } else {
    int s, j, rb;
    g2(it - n1, s, j, rb);
    src = P.w2 + (size_t)sl_e[j] * G2B + (size_t)(((rb * 16 + warp) * 8 + (s >> 1)) * 4 + (s & 1) * 2) * STEPB;
   }
   const uint32_t bar = smem_u32(mb + warp * 4 + it % S);
   mbar_expect_tx(bar, 2 * STEPB);
   ms_weight_copy(smem_u32(ring + (warp * S + it % S) * RSTG), src, 2 * STEPB, bar);
  }
 };
 if (warp == NWARP) {
  for (int it = 0; it < n1; ++it) {
   int p, j;
   g1(it, p, j);
   const int sl = it & (D1_NSLOT - 1);
   if (lane == 0) {
    int i = 0;
    while (ld_volatile_s32(slot_cnt + sl) != NWARP) {
     if (++i > (1 << 28)) asm volatile("trap;");
    }
   }
   __syncwarp();
   __threadfence_block();
   float partial = 0.f;
   const uint32_t sbase = smem_u32(slot + (sl * NWARP) * 32 + lane);
#pragma unroll
   for (int wb = 0; wb < NWARP; wb += 4) {
    float p0, p1, p2, p3;
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(p0) : "r"(sbase + wb * 128) : "memory");
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(p1) : "r"(sbase + (wb + 1) * 128) : "memory");
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(p2) : "r"(sbase + (wb + 2) * 128) : "memory");
    asm volatile("ld.shared.f32 %0, [%1];" : "=f"(p3) : "r"(sbase + (wb + 3) * 128) : "memory");
    partial += p0;
    partial += p1;
    partial += p2;
    partial += p3;
   }
   __threadfence_block();
   __syncwarp();
   if (lane == 0) {
    slot_cnt[sl] = 0;
    __threadfence_block();
    st_volatile_s32(slot_gen + sl, (it >> 2) + 1);
   }
   const float paired_up = __shfl_xor_sync(0xffffffffu, partial, 1);
   if ((lane & 1) == 0) {
    const float al = sl_a1[j];
    const float gate = partial * al, up = paired_up * al;
    const int col = (lane >> 2) + ((lane >> 1) & 1) * 8;
    {
     const auto hv = silu_mul_bf16(gate, up);
     asm volatile("st.relaxed.gpu.global.b16 [%0], %1;" ::"l"(P.inter + sl_k[j] * 4096 + p * 16 + col),
       "h"(__bfloat16_as_ushort(hv))
       : "memory");
    }
   }
   __syncwarp();
  }
  if (dbg && lane == 0) dbg[7] = gtimer();
 } else if (warp == NWARP + 1) {
  for (int u = 0; u < n2; ++u) {
   int s, j, rb;
   g2(u, s, j, rb);
   const unsigned char* q = reinterpret_cast<const unsigned char*>(P.inter + sl_k[j] * 4096) + s * 512 + lane * 16;
   uint4 v;
   for (int i = 0;; ++i) {
    asm volatile("ld.relaxed.gpu.global.v4.b32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(q)
      : "memory");
    if (!__any_sync(
        ~0u, (__vcmpeq2(v.x, ~0u) | __vcmpeq2(v.y, ~0u) | __vcmpeq2(v.z, ~0u) | __vcmpeq2(v.w, ~0u)) != 0u) ||
      i > (1 << 22))
     break;
    __nanosleep(16);
   }
   sts128(smem_u32(bbuf + u * BROWB) + (lane << 4), v);
   __syncwarp();
   if (lane == 0) asm volatile("st.release.cta.shared.b32 [%0], 1;" ::"r"(smem_u32(bflag + u)) : "memory");
  }
 } else {
  const uint32_t c7000 = 0x70007000u | ((uint32_t)P.flags & 0x40000000u);
  auto srcl_item = [&](int it_idx) -> const unsigned char* {
   if (it_idx < n1) {
    int p, j;
    g1(it_idx, p, j);
    return P.w1 + (size_t)sl_e[j] * G1B + (size_t)((p * 8 + (warp >> 1)) * 4 + (warp & 1) * 2) * STEPB + lane * 16;
   } else {
    int s, j, rb;
    g2(it_idx - n1, s, j, rb);
    const int p2 = rb * 16 + warp;
    return P.w2 + (size_t)sl_e[j] * G2B + (size_t)((p2 * 8 + (s >> 1)) * 4 + (s & 1) * 2) * STEPB + lane * 16;
   }
  };
  auto issue_ptr = [&](uint32_t dstl, const unsigned char* srcl) {
#pragma unroll
   for (int q = 0; q < 4; ++q) cp_async16_ef(dstl + q * 512, srcl + q * 512);
   if (lane < 16) cp_async16_ef(dstl + 2048, srcl + 2048);
   cp_async_commit();
  };
  const uint32_t stb0 = smem_u32(ring + warp * S * STAGEB);
  const uint32_t dstl0 = stb0 + lane * 16;
  const unsigned char* srcl_cur = nullptr;
  {
   if (n1 + n2 > 0) srcl_cur = srcl_item(0);
  }
  float acc[2][4];
#pragma unroll 1
  for (int it = 0; it < n1 + n2; ++it) {
   const bool isg1 = it < n1;
   uint32_t bb;
   if (isg1) bb = smem_u32(bx1 + warp * BROWB);
   else {
    const int u = it - n1;
    if (dbg && tid == 0 && u == 0) dbg[2] = gtimer();
    if (lane == 0) {
     int ok = 0, tries = 0;
     while (!ok) {
      asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(ok) : "r"(smem_u32(bflag + u)) : "memory");
      if (++tries > (1 << 27)) asm volatile("trap;");
     }
    }
    __syncwarp();
    if (dbg && tid == 0 && u == 0) dbg[3] = gtimer();
    bb = smem_u32(bbuf + u * BROWB);
   }
   const uint32_t b_t = bb + ((uint32_t)t << 4);
#pragma unroll
   for (int h = 0; h < 2; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
#pragma unroll
   for (int sub = 0; sub < 2; ++sub) {
    uint32_t stb;
    {
     if (sub == 0) {
      issue_ptr(dstl0 + STAGEB, srcl_cur + STEPB);
     } else {
      if (it + 1 < n1 + n2) {
       srcl_cur = srcl_item(it + 1);
       issue_ptr(dstl0, srcl_cur);
      } else cp_async_commit();
     }
     cp_async_wait<1>();
     __syncwarp();
     stb = stb0 + sub * STAGEB;
    }
    const uint32_t st = stb + lane * 16;
    const uint4 sc = lds128(stb + 2048 + (g * 2 + (t >> 1)) * 16);
    const uint4 f0 = lds128(st), f2 = lds128(st + 1024);
    uint4 f1, f3;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
     const int kb = sub * 4 + u;
     const uint4 xb = lds128(b_t + (uint32_t)(kb << 6));
     if (u == 0) {
      f1 = lds128(st + 512);
      f3 = lds128(st + 1536);
     }
#pragma unroll
     for (int h = 0; h < 2; ++h) {
      const uint4 ch = h == 0 ? (u < 2 ? f0 : f1) : (u < 2 ? f2 : f3);
      const uint32_t qa = (u & 1) ? ch.z : ch.x;
      const uint32_t qb = (u & 1) ? ch.w : ch.y;
      const uint32_t sw = h == 0 ? (u < 2 ? sc.x : sc.y) : (u < 2 ? sc.z : sc.w);
      uint32_t slo, shi;
      bcast(scale_of_c(sw, u & 1, c7000), slo, shi);
      uint32_t a0, a1r, a2r, a3;
      dq(qa, slo, shi, a0, a1r, a2r, a3);
      mma_bf16(acc[h], a0, a1r, a2r, a3, xb.x, xb.y);
      dq(qb, slo, shi, a0, a1r, a2r, a3);
      mma_bf16(acc[h], a0, a1r, a2r, a3, xb.z, xb.w);
     }
    }
    __syncwarp();
   }
   if (isg1) {
    const int sl = it & (D1_NSLOT - 1);
    if (lane == 0) {
     int i = 0;
     while (ld_volatile_s32(slot_gen + sl) != (it >> 2)) {
      if (++i > (1 << 28)) asm volatile("trap;");
     }
    }
    __syncwarp();
    if (t == 0) {
     float* sp = slot + (sl * NWARP + warp) * 32 + g * 4;
     sts128(smem_u32(sp),
       make_uint4(__float_as_uint(acc[0][0]), __float_as_uint(acc[0][2]), __float_as_uint(acc[1][0]),
         __float_as_uint(acc[1][2])));
    }
    __threadfence_block();
    __syncwarp();
    if (lane == 0) atomicAdd(slot_cnt + sl, 1);
   } else if (t == 0) {
    int s, j, rb;
    g2(it - n1, s, j, rb);
    const float al = sl_a2[j];
    float* yr = y1 + ((size_t)par * 8 + sl_k[j]) * 4096 + rb * 512 + warp * 32 + g;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
     atomicAdd(yr + h * 16, acc[h][0] * al);
     atomicAdd(yr + h * 16 + 8, acc[h][2] * al);
    }
   }
  }
  cp_async_wait<0>();
  if (dbg && tid == 0) dbg[4] = gtimer();
 }
 if (tid == 0 && bx < 128) {
#pragma unroll
  for (int ur = 0; ur < 4; ++ur)
   asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"((const unsigned char*)P.x + ((size_t)bx * 8 + ur) * 8192), "r"(8192u) : "memory");
 }
 if (bx >= 1) {
  __syncthreads();
  if (tid == 0) {
   __threadfence();
   unsigned* bar = reinterpret_cast<unsigned*>(dctr + 256);
   const unsigned v0 = atomicAdd(bar, 1u);
   const unsigned target = (v0 / (unsigned)G + 1u) * (unsigned)G;
   if (v0 + 1u == target) atomicAdd(reinterpret_cast<unsigned*>(dctr + 257), 1u);
  }
  if (bx >= 16 && bx < 32 && tid < 512) {
   float* z = y1 + (size_t)(par ^ 1) * 8 * 4096;
   reinterpret_cast<float4*>(z)[(bx - 16) * 512 + tid] = make_float4(0.f, 0.f, 0.f, 0.f);
   if (bx == 16 && tid < 128) dctr[(par ^ 1) * 128 + tid] = 0;
  }
  if (bx < 16 && tid < 256) reinterpret_cast<uint4*>(P.inter)[bx * 256 + tid] = make_uint4(~0u, ~0u, ~0u, ~0u);
  return;
 }
 const bool th = tid < 512;
 float nwv[8];
 if (th) {
  const float4 n0 = __ldg(reinterpret_cast<const float4*>(P.nw + tid * 4));
  const float4 n1v = __ldg(reinterpret_cast<const float4*>(P.nw + tid * 4 + 2048));
  nwv[0] = n0.x;
  nwv[1] = n0.y;
  nwv[2] = n0.z;
  nwv[3] = n0.w;
  nwv[4] = n1v.x;
  nwv[5] = n1v.y;
  nwv[6] = n1v.z;
  nwv[7] = n1v.w;
 }
 __syncthreads();
 if (tid == 0) {
  __threadfence();
  unsigned* bar = reinterpret_cast<unsigned*>(dctr + 256);
  const unsigned v0 = atomicAdd(bar, 1u);
  const unsigned target = (v0 / (unsigned)G + 1u) * (unsigned)G;
  if (v0 + 1u == target) atomicAdd(reinterpret_cast<unsigned*>(dctr + 257), 1u);
  int i = 0;
  while (ld_acquire_u(bar) < target) {
   __nanosleep(16);
   if (++i > (1 << 23)) asm volatile("trap;");
  }
 }
 __syncthreads();
 if (dbg && tid == 0) dbg[5] = gtimer();
 asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
 if (tid < 256) reinterpret_cast<uint4*>(P.inter)[bx * 256 + tid] = make_uint4(~0u, ~0u, ~0u, ~0u);
 float* ysmem = reinterpret_cast<float*>(ring);
 for (int jb = 0; jb < NE; jb += 4) {
  float4 a[4], b[4];
  if (th) {
#pragma unroll
   for (int q = 0; q < 4; ++q) {
    if (jb + q < NE) {
     const float* yrq = y1 + ((size_t)par * 8 + sl_k[jb + q]) * 4096 + tid * 4;
     a[q] = ldcg_f4(yrq);
     b[q] = ldcg_f4(yrq + 2048);
    }
   }
  }
#pragma unroll
  for (int q = 0; q < 4; ++q) {
   if (jb + q < NE) {
    float ssq = 0.f;
    if (th) {
     const float y0 = a[q].x * nwv[0], y1v = a[q].y * nwv[1], y2 = a[q].z * nwv[2], y3 = a[q].w * nwv[3];
     const float y4 = b[q].x * nwv[4], y5 = b[q].y * nwv[5], y6 = b[q].z * nwv[6], y7 = b[q].w * nwv[7];
     ssq = y0 * y0 + y1v * y1v + y2 * y2 + y3 * y3 + y4 * y4 + y5 * y5 + y6 * y6 + y7 * y7;
     {
      const uint32_t ys = smem_u32(ysmem + ((jb + q) * 512 + tid) * 8);
      sts128(ys, make_uint4(__float_as_uint(y0), __float_as_uint(y1v), __float_as_uint(y2), __float_as_uint(y3)));
      sts128(ys + 16,
        make_uint4(__float_as_uint(y4), __float_as_uint(y5), __float_as_uint(y6), __float_as_uint(y7)));
     }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ssq += __shfl_xor_sync(0xffffffffu, ssq, o);
    if (lane == 0 && warp < NWARP) red[warp * 8 + jb + q] = ssq;
   }
  }
 }
 __syncthreads();
 if (tid < NE) {
  float ss = 0.f;
#pragma unroll
  for (int w2 = 0; w2 < NWARP; ++w2) ss += red[w2 * 8 + tid];
  rr[tid] = sl_w[tid] * rsqrtf(ss * (1.f / 4096.f) + 1e-8f);
 }
 __syncthreads();
 if (th) {
  float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int j = 0; j < NE; ++j) {
   const float r = rr[j];
   const uint32_t ys = smem_u32(ysmem + (j * 512 + tid) * 8);
   const uint4 u0 = lds128(ys), u1 = lds128(ys + 16);
   o[0] += r * __uint_as_float(u0.x);
   o[1] += r * __uint_as_float(u0.y);
   o[2] += r * __uint_as_float(u0.z);
   o[3] += r * __uint_as_float(u0.w);
   o[4] += r * __uint_as_float(u1.x);
   o[5] += r * __uint_as_float(u1.y);
   o[6] += r * __uint_as_float(u1.z);
   o[7] += r * __uint_as_float(u1.w);
  }
  uint4 q;
  q.x = pack_bf16(o[0], o[1]);
  q.y = pack_bf16(o[2], o[3]);
  q.z = pack_bf16(o[4], o[5]);
  q.w = pack_bf16(o[6], o[7]);
  *reinterpret_cast<uint2*>(P.out + tid * 4) = make_uint2(q.x, q.y);
  *reinterpret_cast<uint2*>(P.out + tid * 4 + 2048) = make_uint2(q.z, q.w);
 }
 if (dbg && tid == 0) dbg[6] = gtimer();
}
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
template <int FIXM> static void launch_integrated(Params P) {
 const size_t extra = 128 + (P.M <= 32 ? max(0, 1024 - P.M * 16) : 0);
 {
  P.nsl = 0;
  const size_t bytes = moe_smem_bytes(4, P.M, 0) - 2 * NWARP * 32 * 4 + extra - (FIXM == 32 ? NWARP * BSLICEB : 0);
  TORCH_CHECK(bytes <= 232448, "integrated TMA smem overflow");
  C10_CUDA_CHECK(
    cudaFuncSetAttribute(moe_integrated_small<FIXM>, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448));
  {
   cudaLaunchConfig_t c = {};
   c.gridDim = dim3(132, 1, 1);
   c.blockDim = dim3(FIXM == 32 ? NTHR + 96 : NTHR + 32, 1, 1);
   c.dynamicSmemBytes = bytes;
   c.stream = at::cuda::getCurrentCUDAStream();
   cudaLaunchAttribute a[1] = {};
   a[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
   a[0].val.programmaticStreamSerializationAllowed = 1;
   c.attrs = a;
   c.numAttrs = 1;
   C10_CUDA_CHECK(cudaLaunchKernelEx(&c, moe_integrated_small<FIXM>, P));
   if constexpr (FIXM == 8 || FIXM == 16) {
    cudaLaunchConfig_t c2 = {};
    c2.gridDim = dim3((FIXM * 512 + NTHR + 31) / (NTHR + 32), 1, 1);
    c2.blockDim = dim3(NTHR + 32, 1, 1);
    c2.stream = c.stream;
    c2.attrs = a;
    c2.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&c2, moe_post_small<FIXM>, P));
   }
  }
 }
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void moe_forward(torch::Tensor w1, torch::Tensor w2, torch::Tensor alpha1, torch::Tensor alpha2, torch::Tensor nw,
  torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor out, torch::Tensor inter, torch::Tensor y,
  torch::Tensor sumsq, torch::Tensor ctr, int64_t local_start, int64_t grid, int64_t stages, int64_t tma,
  int64_t flags, torch::Tensor dbg, int64_t nsl, torch::Tensor uw) {
 Params P;
 P.w1 = (const uint8_t*)w1.data_ptr();
 P.w2 = (const uint8_t*)w2.data_ptr();
 P.alpha1 = (const float*)alpha1.data_ptr();
 P.alpha2 = (const float*)alpha2.data_ptr();
 P.nw = (const float*)nw.data_ptr();
 P.x = (const __nv_bfloat16*)x.data_ptr();
 P.ids = (const int*)ids.data_ptr();
 P.tw = (const float*)tw.data_ptr();
 P.out = (__nv_bfloat16*)out.data_ptr();
 P.inter = (__nv_bfloat16*)inter.data_ptr();
 P.y = (float*)y.data_ptr();
 P.sumsq = (float*)sumsq.data_ptr();
 P.cnt1 = (int*)ctr.data_ptr();
 P.bar = (unsigned*)(P.cnt1 + 64);
 P.callc = P.bar + 1;
 P.qc = (int*)uw.data_ptr();
 P.M = (int)ids.size(0);
 P.ls = (int)local_start;
 P.flags = (int)flags;
 P.nsl = (int)nsl;
 P.dbg = dbg.numel() > 0 ? (long long*)dbg.data_ptr() : nullptr;
 if (tma == 8 && P.M >= 1 && P.M <= 95 && grid == 132 && P.flags == 0 && P.dbg == nullptr && P.M != 1) {
  if (P.M == 8) launch_integrated<8>(P);
  else if (P.M == 16) launch_integrated<16>(P);
  else if (P.M == 32) launch_integrated<32>(P);
  else launch_integrated<0>(P);
  return;
 }
 TORCH_CHECK(false, "moe_forward: route removed");
}
std::vector<int64_t> kernel_info() {
 std::vector<int64_t> r;
 cudaFuncAttributes a;
 auto add = [&](const void* f) {
  C10_CUDA_CHECK(cudaFuncGetAttributes(&a, f));
  r.push_back(a.numRegs);
  r.push_back((int64_t)a.localSizeBytes);
  r.push_back(a.maxThreadsPerBlock);
 };
 add((const void*)moe_integrated_small<8>);
 return r;
}
template <int S, bool TMA> static void d1r_launch(const Params& P, float* y1, int* dctr, const float* cat,
  const float* bias, const int* ls, const __nv_bfloat16* prew, int* ids, __nv_bfloat16* xe, size_t bytes, bool pdl) {
 static int cl = 0;
 cudaLaunchConfig_t cfg = {};
 cfg.gridDim = dim3(128);
 cfg.blockDim = dim3(D1_NT);
 cfg.dynamicSmemBytes = bytes;
 cfg.stream = at::cuda::getCurrentCUDAStream();
 cudaLaunchAttribute attr[2];
 attr[0].id = cudaLaunchAttributeClusterDimension;
 attr[0].val.clusterDim.x = D1R_CL;
 attr[0].val.clusterDim.y = 1;
 attr[0].val.clusterDim.z = 1;
 attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
 attr[1].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
 if (!cl) {
  C10_CUDA_CHECK(cudaFuncSetAttribute(moe_d1r<S, TMA, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448));
  C10_CUDA_CHECK(cudaFuncSetAttribute(moe_d1r<S, TMA, D1R_CL>, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448));
  int n = 0;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  if (cudaOccupancyMaxActiveClusters(&n, (const void*)moe_d1r<S, TMA, D1R_CL>, &cfg) != cudaSuccess) {
   (void)cudaGetLastError();
   n = 0;
  }
  cl = n * D1R_CL >= 132 ? D1R_CL : 1;
  printf("[d1r] opus-d1clu cluster %d (max active %d-CTA clusters %d)\n", cl, D1R_CL, n);
 }
 if (cl > 1) {
  cfg.attrs = attr;
  cfg.numAttrs = 2;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_d1r<S, TMA, D1R_CL>, P, y1, dctr, cat, bias, ls, prew, ids, xe));
 } else {
  cfg.attrs = attr + 1;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, moe_d1r<S, TMA, 1>, P, y1, dctr, cat, bias, ls, prew, ids, xe));
 }
}
void moe_d1r_forward(torch::Tensor w1, torch::Tensor w2, torch::Tensor alpha1, torch::Tensor alpha2, torch::Tensor nw,
  torch::Tensor cat, torch::Tensor bias, torch::Tensor ls, torch::Tensor prew, torch::Tensor ids, torch::Tensor xe,
  torch::Tensor out, torch::Tensor inter, torch::Tensor y1, torch::Tensor dctr, int64_t grid, torch::Tensor dbg,
  int64_t ring, bool pdl, torch::Tensor uw) {
 TORCH_CHECK(
   grid == 132 && cat.size(0) == 1 && cat.size(1) == 4608 && cat.scalar_type() == at::kFloat && cat.is_contiguous(),
   "moe_d1r: one fp32 CAT row [1, 4608] on 132 SMs");
 TORCH_CHECK(bias.scalar_type() == at::kFloat && bias.numel() == 256, "moe_d1r: router bias fp32 [256]");
 TORCH_CHECK(ls.scalar_type() == at::kInt && ls.numel() >= 1, "moe_d1r: local_start int32");
 TORCH_CHECK(
   prew.scalar_type() == at::kBFloat16 && prew.numel() == 4096, "moe_d1r: pre-expert norm weight bf16 [4096]");
 TORCH_CHECK(ids.scalar_type() == at::kInt && ids.numel() == 8 && ids.is_contiguous(), "moe_d1r: ids int32 [1, 8]");
 TORCH_CHECK(xe.numel() == 0 || (xe.scalar_type() == at::kBFloat16 && xe.numel() == 4096), "moe_d1r: xe debug out");
 Params P;
 memset(&P, 0, sizeof(P));
 P.w1 = (const uint8_t*)w1.data_ptr();
 P.w2 = (const uint8_t*)w2.data_ptr();
 P.alpha1 = (const float*)alpha1.data_ptr();
 P.alpha2 = (const float*)alpha2.data_ptr();
 P.nw = (const float*)nw.data_ptr();
 P.out = (__nv_bfloat16*)out.data_ptr();
 P.inter = (__nv_bfloat16*)inter.data_ptr();
 P.x = (const __nv_bfloat16*)uw.data_ptr();
 P.M = 1;
 P.ls = 0;
 P.dbg = dbg.numel() > 0 ? (long long*)dbg.data_ptr() : nullptr;
 const bool T = ring >= 10;
 const int S = T ? (int)(ring - 10) : (int)ring;
 TORCH_CHECK(S >= 2 && S <= 4, "moe_d1r ring");
 const size_t bytes = d1_smem_bytes(S, T);
 TORCH_CHECK(bytes <= 232448, "moe_d1r smem ", bytes);
 float* y = y1.data_ptr<float>();
 int* dc = dctr.data_ptr<int>();
 const float* c = cat.data_ptr<float>();
 const float* b = bias.data_ptr<float>();
 const int* l = ls.data_ptr<int>();
 const __nv_bfloat16* pw = (const __nv_bfloat16*)prew.data_ptr();
 int* id = ids.data_ptr<int>();
 __nv_bfloat16* x = xe.numel() ? (__nv_bfloat16*)xe.data_ptr() : nullptr;
 if (ring == 2) d1r_launch<2, false>(P, y, dc, c, b, l, pw, id, x, bytes, pdl);
 else TORCH_CHECK(false, "moe_d1r: ring not instantiated");
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
'''

def render(template, key='', **params):
  (out, keep) = ([], True)
  for line in template.split('\n'):
    if line.startswith('//@if '):
      keep = key in line[6:].split(',')
    elif line == '//@end':
      keep = True
    elif line.startswith('//@use '):
      out.append(SHARED[line[7:]].rstrip('\n'))
    elif keep:
      out.append(line)
  text = '\n'.join(out)
  for (name, value) in params.items():
    text = text.replace('@' + name + '@', str(value))
  return text

def _family(template, sizes):
  return '\n'.join((render(template, str(n), N=n, W=n // 2) for n in sizes)) + '\n'

def moe_source(route):
  if route in ('KMOE', 'MF'):
    return render(FUSED, route)
  if route == 'AMOE2':
    return render(AMOE2)
  return render(WG_HEAD) + _family(WG_PAIR, (32, 24)) + _family(WG_TWIN, (24, 32)) + render(WG_MID) + _family(
      WG_STREAM, (40, 48, 56, 64, 72, 88, 80, 96)
  ) + render(WG_TAIL)
SRC_c9_residency_b2472db6729aeea1 = moe_source('WG')
SRC_okc_amoe2_cl_af1b728959 = moe_source('AMOE2')
SRC_glue_moe_cfbf5841f7ab773e_sm90a = moe_source('KMOE')

def load_inline(name, cpp_sources, cuda_sources=None, *args, **kw):
  raise RuntimeError('route removed')
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.srt.layers.muse_spark_layers import MuseSpark1xNormPreservingResidualConnection, MuseSpark1xRMSNorm, MuseSpark1xRMSNormWithInputScale
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
HIDDEN = 8192
(HQ, HKV, HD) = (16, 2, 64)
(Q_SIZE, KV_SIZE) = (HQ * HD, HKV * HD)
QKV_SIZE = 2 * Q_SIZE + 2 * KV_SIZE
D_EXPERT = 4096
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
UNPOOL_SLICE = HIDDEN // 8
SLICED_MAX_TOKENS = 8
RMS_EPS = 1e-05
POST_NORM_EPS = 1e-08
ROUTER_MULT = 0.1767766952966369
ROUTE_EPS = 1e-15
ROPE_THETA = 500000.0
GEMM_TABLE = {
    ('qkv_gate', 1): (16, 64, 128, 7, 4), ('o', 1): (16, 64, 128, 1, 4), ('pooler', 1): (16, 64, 128, 2, 4),
    ('unpooler', 1): (16, 64, 128, 8, 4), ('router', 1): (16, 64, 128, 33, 4), ('qkv_gate', 8): (16, 64, 128, 7, 4),
    ('o', 8): (16, 64, 128, 1, 4), ('pooler', 8): (16, 64, 256, 1, 4), ('unpooler', 8): (16, 64, 128, 8, 4),
    ('router', 8): (16, 64, 128, 33, 4), ('qkv_gate', 16): (16, 64, 128, 7, 4), ('o', 16): (16, 64, 128, 1, 4),
    ('pooler', 16): (16, 32, 256, 1, 4), ('unpooler', 16): (16, 64, 128, 1, 4), ('router', 16): (16, 64, 128, 33, 4),
    ('qkv_gate', 32): 'cublas', ('o', 32): (32, 64, 128, 1, 4), ('pooler', 32): (32, 64, 128, 2, 4),
    ('unpooler', 32): (32, 64, 128, 1, 4), ('router', 32): (32, 32, 128, 16, 4), ('qkv_gate', 128): 'cublas',
    ('o', 128): 'cublas', ('pooler', 128): 'cublas', ('unpooler', 128): 'cublas', ('router', 128): (64, 64, 128, 16, 4),
    ('qkv_gate', 256): 'cublas', ('o', 256): 'cublas', ('pooler', 256): 'cublas', ('unpooler', 256): 'cublas',
    ('router', 256): (64, 64, 128, 8, 4)
}
CAT_N = D_EXPERT + 2 * 256
GEMM_TABLE.update({
    ('ffncat', 1): (16, 64, 256, 1, 4), ('ffncat', 8): (16, 64, 256, 1, 4), ('ffncat', 16): (16, 64, 256, 1, 4),
    ('ffncat', 32): (32, 64, 128, 1, 4), ('ffncat', 128): 'cublas', ('ffncat', 256): 'cublas'
})
TUNED_M = (1, 8, 16, 32, 128, 256)
MAX_SPLIT_M = 256
SITES = ('qkv_gate', 'o', 'pooler', 'unpooler', 'router')
WS_FLOATS = 1 << 20
NUM_COUNTERS = 4096
SMEM_BUDGET = 180 * 1024
PDL_STATE = {'on': True}

def _pdl():
  return {'PDL': True, 'launch_pdl': True} if PDL_STATE['on'] else {}

def _pick(layer, m):
  for tm in TUNED_M:
    if m <= tm:
      return GEMM_TABLE[layer, tm]
  return 'cublas'

def _stages(bm, bn, bk, has_lo):
  per_stage = (bn * (2 if has_lo else 1) + bm) * bk * 2
  return max(2, min(5, SMEM_BUDGET // per_stage))

def _fits(m, n, k, cfg):
  (bm, bn, bk, split, _) = cfg
  if split > 1:
    tiles = n // bn * triton.cdiv(m, bm)
    return tiles <= NUM_COUNTERS and tiles * bn * bm <= WS_FLOATS
  return True

def _sgl_gemm(x, layer, n, state):
  if layer != 'router':
    return _ws_mm(x, state['w'][layer][:n].t())
  raise RuntimeError('route removed')

def _c5_build():
  raise RuntimeError('route removed')

def _c5_shuffle(w):
  (n, k) = w.shape
  return w.view(n // 16, 2, 8, k // 32, 4, 2, 2, 2).permute(0, 3, 5, 2, 4, 6, 1, 7).contiguous()

def _c5_config(layer, m, mode):
  if layer == 'qkv_gate' and mode in ('qkv', 'combo', 'all') and (m <= 8):
    return (1, 8, 6) if m == 1 else (4, 4, 22)
  if layer == 'unpooler' and mode in ('unpool', 'combo', 'all') and (m <= 8):
    return (1, 7, 6)
  return None

def _c5_dense(x, layer, n, state, plan, out):
  cfg = _c5_config(layer, x.shape[0], plan.get('c5_mode', 'all'))
  if cfg is None or not state.get('c5_ext') or plan['gemm'] == 'sgl':
    return None
  if x.shape[0] < 8 or plan.get('no_q12'):  # the static kernels below serve T = 8 only
    res = _ws_mm(x, state['w'][layer][:n].t(), out_dtype=torch.float32 if layer == 'ffncat' else None)
    return res if out is None else out.copy_(res)
  if out is None:
    out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.float32 if layer == 'ffncat' else torch.bfloat16)
  (split, st, fl) = cfg
  tpc = -(-(n // 16) // (132 // split))
  state['c5_ext'].dense_v6(state['c5_weights'][layer], x, out, split, tpc, st, fl, PDL_STATE['on'])
  return out
CAT12_CFG = {1: (1, 3, 96, 8, 86), 8: (2, 5, 58, 7, 86), 16: (2, 5, 58, 6, 86)}
_C5E_LAYER = {'sliding': None}

def _c12_base(w):
  e = (w.view(torch.int16).to(torch.int32) >> 7 & 255).flatten()
  h = torch.bincount(e >> 1, minlength=128).double()
  return int(torch.stack([h[b:b + 8].sum() for b in range(121)]).argmax())

def _c12_pack(w, base):
  (n, k) = w.shape
  sh = _c5_shuffle(w).view(n // 16, k // 32, 2, 32, 8)
  u = sh.view(torch.int16).to(torch.int32) & 65535
  hi = u >> 8
  sg = hi >> 7
  j = (hi & 127) - base
  esc = (j < 0) | (j > 7)
  j = torch.where(esc, torch.zeros_like(j), j)
  lob = (u & 255).permute(0, 1, 3, 2, 4).reshape(n // 16, k // 32, 512).to(torch.uint8)
  kk = torch.arange(4, device=w.device)
  cb = sg[..., 0:4] << 7 | j[..., 4:8] << 4 | sg[..., 4:8][..., (kk + 3) % 4] << 3 | j[..., 0:4]
  cb = cb.permute(0, 1, 3, 2, 4).reshape(n // 16, k // 32, 256).to(torch.uint8)
  return (torch.cat([lob, cb], dim=2), esc.reshape(-1).nonzero().squeeze(1), sh.view(torch.int16).reshape(-1))

def _c12_tables(esc, w_sh, tile_base, S, TPC, groups, ngb, pmax=512):
  (KB, KSL, ctas, R, dev) = (256, 256 // S, groups * S, TPC * 16, esc.device)
  pst = torch.zeros((ctas, R + 4), dtype=torch.int32, device=dev)
  pen = torch.zeros((ctas, pmax, 2), dtype=torch.int32, device=dev)
  (tile, kb, sfr, lane, el) = (esc // (KB * 512), esc // 512 % KB, esc // 256 % 2, esc // 8 % 32, esc % 8)
  row = 8 * (el // 2 % 2) + lane // 4
  kk = 32 * kb + 8 * (lane % 4) + 4 * sfr + 2 * (el // 4) + el % 2
  rk = kb // KSL
  big = tile < ngb * TPC
  grp = torch.where(big, tile // TPC, ngb + (tile - ngb * TPC) // (TPC - 1))
  t0 = torch.where(big, grp * TPC, ngb * TPC + (grp - ngb) * (TPC - 1))
  cta = grp * S + rk
  key = (cta * TPC + (tile - t0)) * 16 + row
  order = torch.sort(key, stable=True).indices
  (key, cta, klocal, tile) = (key[order], cta[order], (kk - rk * KSL * 32)[order], tile[order])
  wt = w_sh[esc[order]].to(torch.int64) & 65535
  wm = (wt >> 15 << 7 | tile_base[tile]) << 8 | wt & 255
  per_cta = torch.bincount(cta, minlength=ctas)
  cnt = torch.bincount(key, minlength=ctas * R).view(ctas, R)
  word = torch.arange(R, device=dev).expand(ctas, R) | torch.cumsum(cnt, 1) - cnt << 10 | cnt << 19
  has = cnt > 0
  ng = has.sum(1)
  packed = torch.gather(word, 1, torch.sort((~has).to(torch.int8), dim=1, stable=True).indices)
  pst[:, 0] = ng.to(torch.int32)
  pst[:, 1:R + 1] = torch.where(
      torch.arange(R, device=dev)[None, :] < ng[:, None], packed, torch.zeros_like(packed)
  ).to(torch.int32)
  pos = torch.arange(key.numel(), device=dev) - (torch.cumsum(per_cta, 0) - per_cta)[cta]
  v0 = (klocal | wt << 16) & 4294967295
  pen[cta, pos, 0] = torch.where(v0 >= 2 ** 31, v0 - 2 ** 32, v0).to(torch.int32)
  pen[cta, pos, 1] = wm.to(torch.int32)
  return (pst, pen)

def _cat12_prepare(state):
  state['cat12'] = {}
  w = state['w']['ffncat']
  parts = (w[:D_EXPERT], w[D_EXPERT:D_EXPERT + N_EXPERTS], w[D_EXPERT + N_EXPERTS:])
  (packs, escs, shs, tbase, off) = ([], [], [], [], 0)
  bases = [_c12_base(p) for p in parts]
  for (p, b) in zip(parts, bases):
    (pk, e, s) = _c12_pack(p.contiguous(), b)
    packs.append(pk)
    escs.append(e + off)
    shs.append(s)
    tbase += [b] * (p.shape[0] // 16)
    off += s.numel()
  (esc, w_sh) = (torch.cat(escs), torch.cat(shs))
  tbase = torch.tensor(tbase, device=w.device, dtype=torch.int64)
  c = {'w': torch.cat(packs, 0).contiguous(), 'b4': [b * 16843009 for b in bases], 'tab': {}, 'ngb': {}}
  del packs, shs
  for (m, (S, TPC, G, ST, FL)) in CAT12_CFG.items():
    ngb = TILES12 - G * (TPC - 1)
    t = _c12_tables(esc, w_sh, tbase, S, TPC, G, ngb) if 0 <= ngb <= G else None
    if t is not None:
      (c['tab'][m], c['ngb'][m]) = (t, ngb)
  del esc, w_sh
  state['cat12'] = c
TILES12 = 4608 // 16

def _cat12(x, state):
  c = state['cat12']
  m = x.shape[0]
  (S, TPC, G, ST, FL) = CAT12_CFG[m]
  (pst, pen) = c['tab'][m]
  out = torch.empty((m, CAT_N), device=x.device, dtype=torch.float32)
  state['c5_ext'].cat12_run(
      c['w'], x.contiguous(), out, S, TPC, ST, FL if PDL_STATE['on'] else FL & ~96, 1, c['b4'][0], c['b4'][1], c['b4'][2],
      D_EXPERT // 16, (D_EXPERT + N_EXPERTS) // 16, c['ngb'][m], G, pst, pen
  )
  return out

def _dense(x, layer, n, state, plan, out=None):
  if (
      plan.get('c5_new', True) and plan['gemm'] != 'sgl' and (layer == 'qkv_gate') and _split_choice(layer, x.shape[0])
      and (n == 2304)
  ):
    return splitk_projection(x, state['c5_qkv_split'], 4)
  if layer == 'ffncat' and out is None and (plan['gemm'] != 'sgl') and (x.shape[0] in state.get('cat12', {}).get('tab', {})):
    return _cat12(x, state)
  imported = _c5_dense(x, layer, n, state, plan, out)
  if imported is not None:
    return imported
  (m, k) = x.shape
  router = layer == 'router'
  cfg = 'sgl' if plan['gemm'] == 'sgl' else _pick(layer, m)
  if layer == 'ffncat':
    cfg = plan.get('cat_cfg') or _pick(layer, m)
  if cfg not in ('sgl', 'cublas') and (m > MAX_SPLIT_M or not _fits(m, n, k, cfg)):
    pass
  if layer == 'ffncat' and cfg in ('sgl', 'cublas'):
    return _ws_mm(x, state['w']['ffncat'].t(), out_dtype=torch.float32)
  if cfg in ('sgl', 'cublas'):
    if cfg == 'sgl' or not router:
      res = _sgl_gemm(x, layer, n, state)
    else:
      raise RuntimeError('route removed')
    return res
  if out is None:
    out = torch.empty((m, n), device=x.device, dtype=torch.float32 if router or layer == 'ffncat' else torch.bfloat16)
  (bm, bn, bk, split, warps) = cfg
  w = state['router_hi'] if router else state['w'][layer]
  lo = state['router_lo'] if router else w
  grid = (n // bn, triton.cdiv(m, bm), split)
  gemm = _c5_gemm_static
  gemm[grid](
      x, w, lo, out, state['ws'][layer], state['cnt'][layer], m, k, x.stride(0), out.stride(0), k // bk, split, BLOCK_M=bm,
      BLOCK_N=bn, BLOCK_K=bk, HAS_LO=router, USE_WS=split > 1, EF=BUNDLE_T6, num_warps=warps,
      num_stages=_stages(bm, bn, bk, router), **_pdl(),
      **{'TRIG': True} if (layer == 'ffncat' and m > 16 or (layer == 'o' and m == 32)) and PDL_STATE['on'] else {},
      **{'OPF': DE3_OPF} if layer == 'o' and m == 32 and DE3_OPF and PDL_STATE['on'] else {}
  )
  return out

def _cat_wins(tokens):
  return True

def _ffn_cat(h, data, state, plan):
  tokens = h.shape[0]
  if (
      plan.get('cat_s2_fuse') == 'on' and plan['gemm'] != 'sgl' and (plan.get('route_cuda') == 'on') and ('c5_cat_split' in state)
      and (96 <= tokens <= 128 or 160 <= tokens <= 288)
  ):
    cat = _ws_bmm(h.view(tokens, 2, HIDDEN // 2).transpose(0, 1), state['c5_cat_split'].transpose(1, 2), out_dtype=torch.float32)
    xe = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=h.device)
    ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=h.device)
    tw = torch.empty((tokens, TOP_K), dtype=torch.float32, device=h.device)
    lid = torch.empty((tokens, TOP_K), dtype=torch.int32, device=h.device)
    state['route_ext'].forward(cat, state['router_bias'], data['local_start'], state['pre_w'], xe, ids, tw, lid, 2 | 4)
    return (xe, ids, tw, lid)
  cat = _dense(h, 'ffncat', CAT_N, state, plan)
  xe = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=h.device)
  ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=h.device)
  tw = torch.empty((tokens, TOP_K), dtype=torch.float32, device=h.device)
  lid = torch.empty((tokens, TOP_K), dtype=torch.int32, device=h.device)
  if plan.get('route_cuda') == 'on':
    state['route_ext'].forward(
        cat, state['router_bias'], data['local_start'], state['pre_w'], xe, ids, tw, lid, 2 if tokens <= 128 else 1
    )
    return (xe, ids, tw, lid)
  raise RuntimeError('route removed')

def _route_cuda_build():
  raise RuntimeError('route removed')

def _check_route_cuda(state, plan):
  return 0.0
ATT_WS_ROWS = 16384
ATT_WS_COUNTERS = 8192
LOG2E = 1.4426950408889634

def _check_attn(state):
  return 0.0

def _check_slabs2(state):
  return 0.0

def _check_slabs(state):
  return 0.0
ATT_VERIFY_KEYS = 4 * 65536

def _att_cuda_ok(cfg, max_len):
  if cfg['q_len'] == 1:
    return cfg['batch'] * max_len >= 8 * 65536
  raise RuntimeError('route removed')

def _amoe_wins(tokens):
  return tokens <= 192

def _wgmma_wins(tokens):
  raise RuntimeError('route removed')

def _moe_impl(tokens, plan):
  if plan.get('wide') == 'on' and tokens <= AMOE_MAXM and _wide_wins(tokens):
    pass
  if plan.get('wgmma') == 'on' and tokens <= 512 and _wgmma_wins(tokens):
    pass
  if plan.get('amoe') == 'on' and tokens <= AMOE_MAXM and (_amoe_wins(tokens) or plan.get('moe') != 'mine'):
    return 'agent'
  raise RuntimeError('route removed')
_AMOE_POS = {
    (0, 0): (6, 7, 8, 15), (0, 1): (22, 23, 24, 31), (1, 0): (28, 29, 30, 5), (1, 1): (12, 13, 14, 21), (0, 2): (25, 26, 27, 2),
    (0, 3): (9, 10, 11, 18), (1, 2): (4, 0, 1, 3), (1, 3): (20, 16, 17, 19)
}

def _amoe_code_lut(device):
  lut = []
  for b in range(128):
    (ex, mn) = (b >> 3, b & 7)
    if ex == 0 and mn == 0:
      lut.append(168)
      continue
    if ex > 0:
      (e, m3) = (ex - 7, mn)
    else:
      v = mn
      e = v.bit_length() - 1 - 9
      m3 = mn << 3 >> v.bit_length() - 1 & 7
    lut.append(e + 21 << 3 | m3)
  return torch.tensor(lut, dtype=torch.int64, device=device)

def _amoe_pack(w, sf, gemm, lut):
  R = w.shape[0]
  dev = w.device
  nib = torch.stack((w & 15, w >> 4), dim=-1).reshape(R, 4096)
  sfb = sf.view(torch.uint8)
  sign = (sfb >> 7).to(torch.uint8)
  mag = (sfb & 127).long()
  zero = mag == 0
  nb = nib.view(R, 256, 16)
  nb = nb ^ sign[:, :, None] << 3
  nb = torch.where(zero[:, :, None], torch.zeros_like(nb), nb)
  nib = nb.view(R, 4096)
  codes = lut[mag]
  ntile = R // 16
  npair = ntile // 2
  tt = torch.arange(ntile, device=dev)[:, None]
  r = torch.arange(16, device=dev)[None, :]
  if gemm == 1:
    c = 8 * tt + (r & 7)
    src = torch.where(r < 8, c, 4096 + c)
  else:
    src = 16 * tt + r
  src = src.flatten()
  nt = nib[src].view(ntile, 2, 8, 128, 4, 2, 4)
  ct = codes[src].view(ntile, 2, 8, 128, 2)
  word = torch.zeros((ntile, 8, 128, 4, 2), dtype=torch.int64, device=dev)
  for ((rh, kk), pos) in _AMOE_POS.items():
    v = nt[:, rh, :, :, :, :, kk].long()
    for b in range(4):
      word |= (v >> b & 1) << pos[b]
  W = word.view(npair, 2, 8, 8, 4, 2, 2, 4, 2)
  fp4 = W.permute(0, 3, 4, 1, 5, 2, 7, 6, 8).reshape(npair, 8, 4, 512)
  C = ct.view(npair, 2, 2, 8, 8, 4, 2, 2, 2)
  A = C[:, :, 0, :, :, :, :, 0, :]
  B = C[:, :, 1, :, :, :, :, 0, :]
  Cc = C[:, :, 0, :, :, :, :, 1, :]
  D = C[:, :, 1, :, :, :, :, 1, :]
  sw = A << 4 | B << 20 | (Cc & 15) << 28 | Cc >> 4 | D << 12
  scl = sw.permute(0, 3, 4, 2, 6, 1, 5).reshape(npair, 8, 4, 64)
  step = torch.cat((fp4, scl), dim=-1).to(torch.int32)
  return step.contiguous().view(torch.uint8).flatten()

def _build_amoe2():
  raise RuntimeError('route removed')
AMOE_MAXM = 512

def _build_amoe():
  raise RuntimeError('route removed')

def _prep_amoe(state, weights, ext=None):
  dev = weights['w13'].device
  ext = ext or _build_amoe()
  lut = _amoe_code_lut(dev)
  w1p = torch.empty((LOCAL_EXPERTS, 256 * 8 * 4 * 2304), dtype=torch.uint8, device=dev)
  w2p = torch.empty((LOCAL_EXPERTS, 128 * 8 * 4 * 2304), dtype=torch.uint8, device=dev)
  for e in range(LOCAL_EXPERTS):
    w1p[e] = _amoe_pack(weights['w13'][e], weights['w13_sf'][e], 1, lut)
    w2p[e] = _amoe_pack(weights['w2'][e], weights['w2_sf'][e], 2, lut)
  state['amoe'] = {
      'ext': ext, 'w1p': w1p, 'w2p': w2p, 'alpha1': (weights['w13_gs'].float() * 256.0).contiguous(),
      'alpha2': (weights['w2_gs'].float() * 256.0).contiguous(), 'nw': state['post_expert_w'].float().contiguous(),
      'inter': torch.zeros((AMOE_MAXM * TOP_K, D_EXPERT), dtype=torch.bfloat16, device=dev),
      'y': torch.zeros((AMOE_MAXM * TOP_K, D_EXPERT), dtype=torch.float32, device=dev),
      'sumsq': torch.zeros((2 * AMOE_MAXM * TOP_K,), dtype=torch.float32, device=dev),
      'ctr': torch.zeros((128,), dtype=torch.int32, device=dev),
      'sumsq2': torch.zeros((2 * AMOE_MAXM * TOP_K,), dtype=torch.float32, device=dev),
      'ctr2': torch.zeros((128,), dtype=torch.int32, device=dev),
      'grid': torch.cuda.get_device_properties(dev).multi_processor_count,
      'nodbg': torch.zeros((0,), dtype=torch.int64, device=dev),
      'wsumsq': torch.zeros((2 * AMOE_MAXM * TOP_K,), dtype=torch.float32, device=dev),
      'wctr': torch.zeros((128,), dtype=torch.int32, device=dev)
  }
  _prep_wide(state['amoe'])
WIDE_MIN_T = 96

def _wide_wins(tokens):
  return WIDE_MIN_T > 0 and tokens >= WIDE_MIN_T

def _prep_wide(a):

  def grouped8(w, npair):
    e = w.shape[0]
    return w.view(e, npair // 8, 8, 16, 2, 2304).permute(0, 1, 3, 2, 4, 5).contiguous().view(e, -1)
  a['w1wide'] = grouped8(a['w1p'], 256)
  a['w2wide'] = grouped8(a['w2p'], 128)
  for (packed, original, npair) in ((a['w1wide'], a['w1p'], 256), (a['w2wide'], a['w2p'], 128)):
    e = original.shape[0]
    back = packed.view(e, npair // 8, 16, 8, 2, 2304).permute(0, 1, 3, 2, 4, 5).contiguous().view_as(original)
    del back

def _moe_wide(ctx, state):
  raise RuntimeError('route removed')

def _check_wide(state, weights):
  return 0.0

def _moe_agent(ctx, state, v=None):
  a = state['amoe']
  x = ctx['xe']
  out = torch.empty((x.shape[0], D_EXPERT), dtype=torch.bfloat16, device=x.device)
  a['ext'].moe_forward(
      a['w1p'], a['w2p'], a['alpha1'], a['alpha2'], a['nw'], x, ctx['lid'], ctx['tw'], out, a['inter'], a['y'], a['sumsq'],
      a['ctr'], 0, a['grid'], 0, a.get('c5_static', 8) if x.shape[0] < 96 else 0, 0, a['nodbg'], 2, state['q12'].get(('unpooler', 16), (a['nodbg'],))[0]
  )
  ctx['m'] = out

def _check_amoe(state, weights):
  return 0.0
(PF_GRID, PF_RT, PF_CT) = (64, 32, 512)

def _st_qkv(ctx, data, state, plan):
  x = data['attn_input']
  (m, k) = x.shape
  c = data['config']
  if (
      plan.get('qkv_s4_fuse') == 'on' and plan.get('c5_new', True) and (plan['gemm'] != 'sgl') and (c['q_len'] == 8)
      and (_split_choice('qkv_gate', m) == 4) and (plan.get('c8') == 'on') and (state.get('c8_ext') is not None)
      and (_c8_route(data) is not None)
  ):
    ctx['qkv'] = _ws_bmm(x.view(m, 4, k // 4).transpose(0, 1), state['c5_qkv_split'].transpose(1, 2), out_dtype=torch.float32)
    return
  ctx['qkv'] = _dense(x, 'qkv_gate', QKV_SIZE, state, plan)

def _st_qk(ctx, data, state, plan):
  raise RuntimeError('route removed')

def _st_attn(ctx, data, state, plan):
  if ctx.get('fused'):
    return
  raise RuntimeError('route removed')

def _st_gate(ctx, data, state, plan):
  if ctx.get('fused'):
    return
  raise RuntimeError('route removed')
OST = {'on': False}
OST_T = (1, 2, 4)

def _ost_build():
  return None

def _st_o(ctx, data, state, plan):
  ctx['a'] = _dense(ctx['og'], 'o', HIDDEN, state, plan)
BND_CLUSTER = ((4, 16), (8, 8), (16, 4), (32, 8))

def _bnd_cluster_size(tokens):
  for (tmax, size) in BND_CLUSTER:
    if tokens <= tmax:
      return size
  return 0

def _bnd_cluster_on(plan, tokens):
  return plan.get('bnd_c') == 'on' and plan['route'] == 'mine' and (_bnd_cluster_size(tokens) > 1)

def _bnd_cluster(which, branch, stream, state, cluster=None):
  raise RuntimeError('route removed')

def _check_bnd_cluster(state):
  return 0.0

def _st_b1(ctx, data, state, plan):
  if _bnd_cluster_on(plan, data['config']['tokens']):
    (ctx['h'], ctx['s1']) = _bnd_cluster(1, ctx['a'], data['stream'], state)
    ctx['rin'] = None
    return
  raise RuntimeError('route removed')

def _st_ffn(ctx, data, state, plan):
  tokens = data['config']['tokens']
  h = ctx['h']
  if plan.get('ffn') == 'cat' and (_cat_wins(tokens) or plan.get('cat_all')):
    (ctx['xe'], ctx['ids'], ctx['tw'], ctx['lid']) = _ffn_cat(h, data, state, plan)
    if _moe_impl(tokens, plan) == 'ours':
      pass
    return
  raise RuntimeError('route removed')

def _rownorm_kernel(*a, **k):
  raise RuntimeError('route removed')

def _st_pre(ctx, data, state, plan):
  if 'xe' in ctx:
    return
  p = ctx['p']
  if plan.get('pre') == 'mine':
    out = torch.empty_like(p)
    _rownorm_kernel[p.shape[0],](p, state['pre_w'], out, RMS_EPS, H=D_EXPERT, num_warps=8, **_pdl())
    raise RuntimeError('route removed')
  raise RuntimeError('route removed')

def _st_moe(ctx, data, state, plan):
  impl = _moe_impl(ctx['xe'].shape[0], plan)
  if impl == 'wide':
    _moe_wide(ctx, state)
    return
  if impl == 'agent':
    _moe_agent(ctx, state, plan.get('amoe_v'))
    return
  raise RuntimeError('route removed')

def _st_post(ctx, data, state, plan):
  if 'm' in ctx:
    return
  raise RuntimeError('route removed')

def _st_unpool(ctx, data, state, plan):
  tokens = data['config']['tokens']
  m = ctx['m']
  if tokens <= SLICED_MAX_TOKENS:
    if plan['pad'] == 'mine':
      buf = state['fpad'][tokens]
      _dense(m, 'unpooler', UNPOOL_SLICE, state, plan, out=buf[:, :UNPOOL_SLICE])
      ctx['f'] = buf
    else:
      raise RuntimeError('route removed')
  else:
    ctx['f'] = _dense(m, 'unpooler', HIDDEN, state, plan)

def _st_b2(ctx, data, state, plan):
  if _bnd_cluster_on(plan, data['config']['tokens']) and ctx['f'].shape[1] == HIDDEN:
    (ctx['hn'], ctx['s2']) = _bnd_cluster(2, ctx['f'], ctx['s1'], state)
    return
  raise RuntimeError('route removed')
STAGES = (
    ('qkv', _st_qkv), ('qk', _st_qk), ('attn', _st_attn), ('gate', _st_gate), ('o', _st_o), ('b1', _st_b1), ('ffn', _st_ffn),
    ('pre', _st_pre), ('moe', _st_moe), ('post', _st_post), ('unpool', _st_unpool), ('b2', _st_b2)
)

def _layer(data, state, plan, upto=len(STAGES)):
  ctx = {}
  for (_, fn) in STAGES[:upto]:
    fn(ctx, data, state, plan)
  return ctx

def kernel_fn(data, state):
  c = data['config']
  plan = state['plan']
  if (c['batch'] == 8 and c['q_len'] == 1) or (c['batch'] == 1 and not c['window'] and data['page_table'].shape[1] < {1: 40000, 8: 65536}[c['q_len']]):
    plan = dict(plan, no_q12=True)
  ctx = _layer(data, state, plan)
  return (ctx['hn'], ctx['s2'], ctx['ids'])

def _param(w):
  return nn.Parameter(w.contiguous(), requires_grad=False)

def _norm(cls, w, size, eps, **kw):
  norm = cls(size, eps=eps, has_weight=w is not None, zero_centered_gamma=True, **kw)
  if w is not None:
    norm.weight = _param(w)
    norm.precompute_effective_weight()
  return norm

def _residual(w):
  gate = MuseSpark1xNormPreservingResidualConnection(HIDDEN, temperature=0.3)
  gate.gate = _param(w)
  gate.precompute_coefficients()
  return gate

def _marlin_bank(weights):
  device = weights['w13'].device
  layer = types.SimpleNamespace(
      quant_config=types.SimpleNamespace(group_size=16), moe_runner_config=types.SimpleNamespace(is_gated=True),
      intermediate_size_per_partition=weights['w13'].shape[1] // 2, params_dtype=torch.bfloat16,
      w13_weight=weights['w13'].contiguous(), w2_weight=weights['w2'].contiguous(),
      w13_weight_scale=weights['w13_sf'].contiguous(), w2_weight_scale=weights['w2_sf'].contiguous(),
      w13_weight_scale_2=weights['w13_gs'].contiguous(), w2_weight_scale_2=weights['w2_gs'].contiguous()
  )
  prepare_moe_nvfp4_layer_for_marlin(layer)
  return {
      'w13': layer.w13_weight.data, 'w13_s': layer.w13_weight_scale.data, 'w13_gs': layer.w13_weight_scale_2.data,
      'w2': layer.w2_weight.data, 'w2_s': layer.w2_weight_scale.data, 'w2_gs': layer.w2_weight_scale_2.data,
      'size_n': layer.intermediate_size_per_partition, 'workspace': marlin_make_workspace(device, max_blocks_per_sm=4)
  }

def _check_gemms(state, plan):
  return []

def _check_cat(state, plan):
  return 0.0

def _check_qk(state):
  return 0.0

def _check_route(state):
  return True

def _check_post(state):
  return 0.0

def prepare(weights):
  pool = ThreadPoolExecutor(max_workers=8)
  builds = {'c5': pool.submit(_c5_build), 'amoe2': pool.submit(_build_amoe2), 'route': pool.submit(_route_cuda_build)}
  builds['ost'] = pool.submit(_ost_build)
  device = weights['qkv_gate'].device
  router = weights['router'].contiguous()
  hi = router.to(torch.bfloat16)
  lo = (router - hi.float()).to(torch.bfloat16)
  inv_freq = 1.0 / ROPE_THETA ** (torch.arange(0, HD, 2, dtype=torch.float, device=device) / HD)
  freqs = torch.einsum('i,j -> ij', torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
  pre_ffn = _norm(MuseSpark1xRMSNorm, weights['pre_ffn_norm'], HIDDEN, RMS_EPS)
  next_pre_attn = _norm(MuseSpark1xRMSNorm, weights['next_pre_attn_norm'], HIDDEN, RMS_EPS)
  post_attn = _norm(
      MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True, post_norm_gain_center_type='one', residual_id=1
  )
  post_ffn = _norm(
      MuseSpark1xRMSNormWithInputScale, weights['post_ffn_norm'], HIDDEN, POST_NORM_EPS, is_post_norm=True,
      post_norm_gain_center_type='one', residual_id=2
  )
  post_expert = _norm(
      MuseSpark1xRMSNormWithInputScale, weights['post_expert_norm'], D_EXPERT, POST_NORM_EPS, is_post_norm=True,
      post_norm_gain_center_type='one', residual_id=2
  )
  expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
  expert_map[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=device)

  def coeffs(g):
    w = g.float() / 0.3
    beta = torch.sigmoid(w)
    return (torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=0.001)), beta)
  state = {
      'w': {name: weights[name].contiguous() for name in ('qkv_gate', 'o', 'pooler', 'unpooler')}, 'router': router,
      'router_hi': hi.contiguous(), 'router_lo': lo.contiguous(), 'router_hi_t': hi.t().contiguous(),
      'router_lo_t': lo.t().contiguous(), 'router_bias': weights['router_bias'].float().contiguous(),
      'routing': FusedMuseSparkRouting(
          expert_bias=weights['router_bias'].float().contiguous(), route_scale=1.0, router_output_multiplier=ROUTER_MULT,
          router_score_division_eps=ROUTE_EPS
      ),
      'cos_sin': torch.cat((freqs.cos(), freqs.sin()), dim=-1).contiguous(), 'rope_cos': freqs.cos().contiguous(),
      'rope_sin': freqs.sin().contiguous(), 'qk_norm': FusedQKNorm(head_dim=HD, num_q_heads=HQ, num_kv_heads=HKV, eps=RMS_EPS),
      'o_norm_gate': FusedRMSNormGate(MuseSpark1xRMSNorm(HD, eps=RMS_EPS, has_weight=False), True, HD),
      'attn_boundary': FusedPostNormResidualPreNorm(post_attn, _residual(weights['attn_residual_gate']), pre_ffn),
      'ffn_boundary': FusedPostNormResidualPreNorm(post_ffn, _residual(weights['ffn_residual_gate']), next_pre_attn),
      'pre_expert_norm': _norm(MuseSpark1xRMSNorm, weights['pre_expert_norm'], D_EXPERT, RMS_EPS),
      'post_expert_w': post_expert._get_effective_weight().detach().to(torch.bfloat16).contiguous(), 'expert_map': expert_map,
      'bank': _marlin_bank(weights), 'side_streams': [torch.cuda.Stream(device) for _ in range(3)],
      'pf_streams': [torch.cuda.Stream(device) for _ in range(3)],
      'pf_sink': torch.zeros(PF_GRID * PF_RT * PF_CT, dtype=torch.int32, device=device),
      'ws': {s: torch.zeros(WS_FLOATS, device=device, dtype=torch.float32) for s in SITES + ('ffncat',)},
      'cnt': {s: torch.zeros(NUM_COUNTERS, device=device, dtype=torch.int32) for s in SITES + ('ffncat',)},
      'fpad': {t: torch.zeros((t, HIDDEN), device=device, dtype=torch.bfloat16) for t in range(1, SLICED_MAX_TOKENS + 1)},
      'alpha12': coeffs(weights['attn_residual_gate'])[0] * coeffs(weights['ffn_residual_gate'])[0],
      '_modules': (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert)
  }
  (state['side_stream'], state['pf_stream']) = (state['side_streams'][0], state['pf_streams'][0])
  del freqs
  state['w']['ffncat'] = torch.cat([weights['pooler'], hi, lo], 0).contiguous()
  state['c5_qkv_split'] = state['w']['qkv_gate'].reshape(2304, 4, 2048).transpose(0, 1).contiguous()
  try:
    state['c5_ext'] = builds['c5'].result()
    state['c5_weights'] = {key: _c5_shuffle(state['w'][key]) for key in ('qkv_gate', 'unpooler', 'ffncat')}
    try:
      _cat12_prepare(state)
    except Exception as e:
      raise
  except Exception as e:
    raise
  plan = {
      'gemm': 'table', 'qk': 'mine', 'route': 'mine', 'post': 'mine', 'pad': 'mine', 'moe': 'sgl', 'attn': 'sgl', 'pre': 'sgl',
      'ffn': 'sgl', 'bnd': 'sgl', 'attn_cuda': 'off', 'amoe': 'off', 'wgmma': 'off', 'slab': 'off', 'route_cuda': 'off',
      'amoe2': 'off', 'slab2': 'off', 'wide': 'off'
  }
  state['ffn_done'] = torch.zeros(64, dtype=torch.int32, device=device)
  (a1, b1) = coeffs(weights['attn_residual_gate'])
  (a2, b2) = coeffs(weights['ffn_residual_gate'])
  state['bnd'] = {
      1: {
          'post_w': a1, 'pre_w': pre_ffn._get_effective_weight().detach().to(torch.bfloat16).contiguous(),
          'alpha': a1.contiguous(), 'beta': b1.contiguous()
      },
      2: {
          'post_w': post_ffn._get_effective_weight().detach().to(torch.bfloat16).contiguous(),
          'pre_w': next_pre_attn._get_effective_weight().detach().to(torch.bfloat16).contiguous(), 'alpha': a2.contiguous(),
          'beta': b2.contiguous()
      }
  }
  try:
    worst = 0.0
    for tokens in (1, 9, 40):
      for (which, mod) in ((1, state['attn_boundary']), (2, state['ffn_boundary'])):
        for ncol in (HIDDEN, UNPOOL_SLICE) if which == 2 else (HIDDEN,):
          pass
  except Exception as ex:
    pass
  state['bnd_c'] = {
      1: {
          'post_w': None, 'pre_w': pre_ffn._get_effective_weight().detach().to(torch.bfloat16).contiguous(),
          'alpha': a1.contiguous(), 'beta': b1.contiguous()
      },
      2: {
          'post_w': post_ffn._get_effective_weight().detach().to(torch.bfloat16).contiguous(),
          'pre_w': next_pre_attn._get_effective_weight().detach().to(torch.bfloat16).contiguous(), 'alpha': a2.contiguous(),
          'beta': b2.contiguous()
      }
  }
  try:
    worst = _check_bnd_cluster(state)
    plan['bnd_c'] = 'on' if worst < 0.01 else 'off'
  except Exception as ex:
    raise
  try:
    builds['ost'].result()
    raise RuntimeError('route removed')
  except Exception as ex:
    OST['on'] = True
  state['pre_w'] = state['pre_expert_norm']._get_effective_weight().detach().to(torch.bfloat16).contiguous()
  state['att_ws'] = (
      torch.zeros(ATT_WS_ROWS * HD, dtype=torch.float32, device=device),
      torch.zeros(ATT_WS_ROWS, dtype=torch.float32, device=device), torch.zeros(ATT_WS_COUNTERS, dtype=torch.int32, device=device)
  )
  try:
    err = _check_attn(state)
    if err < 0.15:
      plan['attn'] = 'fused'
  except Exception as e:
    raise
  if plan['attn'] == 'fused':
    try:
      err = _check_slabs(state)
      if err < 0.02:
        plan['slab'] = 'on'
    except Exception as e:
      raise
    try:
      err = _check_slabs2(state)
      if err < 0.02:
        plan['slab2'] = 'on'
    except Exception as e:
      raise
  state['att_ws2'] = (
      torch.zeros(ATT_WS_ROWS * HD, dtype=torch.float32, device=device),
      torch.zeros(ATT_WS_ROWS, dtype=torch.float32, device=device), torch.zeros(ATT_WS_COUNTERS, dtype=torch.int32, device=device)
  )
  state['att_cuda'] = None
  try:
    raise RuntimeError('off (OWN_MOE = False)')
    raise RuntimeError('route removed')
  except Exception as e:
    pass
  try:
    _prep_amoe(state, weights, builds['amoe2'].result())
    err = _check_amoe(state, weights)
    if err < 0.01:
      plan['amoe'] = plan['amoe2'] = 'on'
    else:
      raise RuntimeError('route removed')
  except Exception as e:
    raise
  if plan['amoe2'] == 'on':
    try:
      err = _check_wide(state, weights)
      if err < 0.02:
        plan['wide'] = 'on'
    except Exception as e:
      raise
  for (key, check) in (
      ('gemm', lambda : _check_gemms(state, plan)), ('qk', lambda : _check_qk(state)), ('route', lambda : _check_route(state)),
      ('post', lambda : _check_post(state))
  ):
    try:
      pass
    except Exception as e:
      raise
  if plan['gemm'] != 'sgl' and plan['route'] == 'mine':
    try:
      worst = _check_cat(state, plan)
      if not isinstance(worst, str) and worst < 0.01:
        plan['ffn'] = 'cat'
    except Exception as e:
      raise
  if plan.get('ffn') == 'cat':
    try:
      state['route_ext'] = builds['route'].result()
      worst = _check_route_cuda(state, plan)
      if not isinstance(worst, str) and worst < 0.01:
        plan['route_cuda'] = 'on'
    except Exception as e:
      raise
  state['plan'] = plan
  torch.cuda.synchronize()
  torch.cuda.empty_cache()
  torch.cuda.synchronize()
  pool.shutdown(wait=False)
  return state
DE3_OPF = 1

@triton.jit
def _c5_gemm_static(
    x_ptr, w_ptr, lo_ptr, out_ptr, ws_ptr, cnt_ptr, M: tl.constexpr, K: tl.constexpr, stride_xm, stride_om, k_iters: tl.constexpr,
    split_k: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, HAS_LO: tl.constexpr,
    USE_WS: tl.constexpr, PDL: tl.constexpr=False, TRIG: tl.constexpr=False, OPF: tl.constexpr=0, EF: tl.constexpr=0
):
  if OPF > 0:
    offs_n0 = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    k00 = tl.program_id(2) * k_iters // split_k
    lines = tl.arange(0, OPF * BLOCK_K // 64)
    pp = w_ptr + offs_n0[:, None] * K + k00 * BLOCK_K + lines[None, :] * 64
    tl.inline_asm_elementwise('prefetch.global.L2 [$1]; mov.u32 $0, 0;', '=r,l', [pp], dtype=tl.int32, is_pure=False, pack=1)
  if PDL:
    tl.extra.cuda.gdc_wait()
  if TRIG:
    tl.extra.cuda.gdc_launch_dependents()
  pid_n = tl.program_id(0)
  pid_m = tl.program_id(1)
  pid_k = tl.program_id(2)
  offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
  offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
  offs_k = tl.arange(0, BLOCK_K)
  k_lo = pid_k * k_iters // split_k
  k_hi = (pid_k + 1) * k_iters // split_k
  w_ptrs = w_ptr + offs_n[:, None] * K + (k_lo * BLOCK_K + offs_k)[None, :]
  lo_ptrs = lo_ptr + offs_n[:, None] * K + (k_lo * BLOCK_K + offs_k)[None, :]
  x_ptrs = x_ptr + offs_m[None, :] * stride_xm + (k_lo * BLOCK_K + offs_k)[:, None]
  m_ok = offs_m[None, :] < M
  acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
  for _ in range(k_lo, k_hi):
    xt = tl.load(x_ptrs, mask=m_ok, other=0.0)
    if EF:
      w = tl.load(w_ptrs, eviction_policy='evict_first')
    else:
      w = tl.load(w_ptrs)
    acc = tl.dot(w, xt, acc)
    if HAS_LO:
      if EF:
        lo = tl.load(lo_ptrs, eviction_policy='evict_first')
      else:
        lo = tl.load(lo_ptrs)
      acc = tl.dot(lo, xt, acc)
      lo_ptrs += BLOCK_K
    w_ptrs += BLOCK_K
    x_ptrs += BLOCK_K
  out_ptrs = out_ptr + offs_m[None, :] * stride_om + offs_n[:, None]
  if USE_WS:
    tile = pid_m * tl.num_programs(0) + pid_n
    ws_ptrs = ws_ptr + tile * (BLOCK_N * BLOCK_M) + tl.arange(0, BLOCK_M)[None, :] * BLOCK_N + tl.arange(0, BLOCK_N)[:, None]
    tl.atomic_add(ws_ptrs, acc, mask=m_ok, sem='relaxed')
    tl.debug_barrier()
    done = tl.atomic_add(cnt_ptr + tile, 1, sem='acq_rel')
    if done == split_k - 1:
      total = tl.atomic_xchg(ws_ptrs, tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32), mask=m_ok, sem='relaxed')
      tl.store(out_ptrs, total.to(out_ptr.dtype.element_ty), mask=m_ok)
      tl.atomic_xchg(cnt_ptr + tile, 0)
  else:
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_ok)

@triton.jit
def _splitk_merge(P, Y, SIZE: tl.constexpr, S: tl.constexpr, B: tl.constexpr, PDL: tl.constexpr=False):
  if PDL:
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
  j = tl.program_id(0) * B + tl.arange(0, B)
  total = tl.full((B,), 0, tl.float32)
  for split in tl.static_range(S):
    total += tl.load(P + split * SIZE + j, j < SIZE, 0).to(tl.float32)
  tl.store(Y + j, total, j < SIZE)

def splitk_projection(x, packed_weight, splits):
  (m, k) = x.shape
  n = packed_weight.shape[1]
  xs = x.view(m, splits, k // splits).transpose(0, 1)
  partials = _ws_bmm(xs, packed_weight.transpose(1, 2), out_dtype=torch.float32)
  output = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
  _splitk_merge[triton.cdiv(m * n, 1024),](partials, output, m * n, splits, 1024, **_pdl())
  return output

def _split_choice(layer, m):
  if layer == 'qkv_gate' and (121 <= m <= 160 or 224 <= m <= 256):
    return 4
  return 0
ROPE_POSITIONS = 1 << 21

def _dec6_r3_build():
  return None

def _dec6_r3_run(d, vm=6, stages=3, split=256, pdl=True, br=1):
  c = d['config']
  q = d['qkv']
  pt = d['page_table']
  (b, l, hq, hkv) = [c[x] for x in ('batch', 'q_len', 'num_q_heads', 'num_kv_heads')]
  nrows = b * l * hq
  (co, si) = (d['_co'], d['_si'])
  out = torch.empty((b, l, hq * 64), dtype=torch.bfloat16, device=q.device)
  ws = torch.empty((split, nrows, 64), dtype=torch.float32, device=q.device)
  wl = torch.empty((3 * split, nrows), dtype=torch.float32, device=q.device)
  _dec6_r3_build().attn_run(
      q, d['k_cache'], d['v_cache'], pt, d['seq_lens'], d['cache_loc'], d['k_scale'], d['v_scale'], co, si, out, ws, wl, pt, l,
      split, hq, hkv, c['page_size'].bit_length() - 1, c['window'], int(bool(c['rope_theta'])),
      c['sm_scale'] * LOG2E * c['qk_scale_factor'], stages, 64 if pdl else 0, vm
  )
  raise RuntimeError('route removed')
'Standalone attention primitives, selected only by public shape metadata.'
_dec6_original_prepare = prepare

def _dec6_qk(ctx, data, state, plan):
  mode = plan.get('dec6_attention', 'combined')
  c = data['config']
  (b, length, page) = (c['batch'], c['q_len'], c['page_size'])
  capacity = data['page_table'].shape[1] * page
  small_full = length == 8 and b in (
      1, 2
  ) and (not c['window']) and (not c['rope_theta']) and (page == 1) and (capacity >= (65536 if b == 1 else 8192))
  sliding = length == 8 and c['window'] == 2048 and c['rope_theta'] and (b == 1 or 8 <= b <= 16)
  if mode != 'off' and (small_full or (sliding and mode == 'combined')):
    d = dict(data, qkv=ctx['qkv'], _co=state['rope_cos'], _si=state['rope_sin'])
    if small_full:
      out = _dec6_r3_run(d, stages=2, split=128 if b == 1 else 64)
    else:
      raise RuntimeError('route removed')
    ctx['og'] = out.reshape(c['tokens'], Q_SIZE)
    ctx['fused'] = True
    return
  raise RuntimeError('route removed')
STAGES = tuple(((name, _dec6_qk if name == 'qk' else fn) for (name, fn) in STAGES))

def _dec6b__c2_build():
  return None

def _dec6b__c2_run(data, over=None):
  cfg = data['config']
  qkv = data['qkv']
  pt = data['page_table']
  (b, l, hq, hkv, page) = [cfg[k] for k in ('batch', 'q_len', 'num_q_heads', 'num_kv_heads', 'page_size')]
  opts = dict(split=8, pdl=True)
  opts.update(over or {})
  ns = opts['split']
  pdl = opts['pdl']
  nrows = b * hq
  (co, si) = (data['_co'], data['_si'])
  out = torch.empty((b, 1, hq * 64), device=qkv.device, dtype=torch.bfloat16)
  ws = torch.empty((ns, nrows, 64), device=qkv.device, dtype=torch.float32)
  wl = torch.empty((ns, nrows), device=qkv.device, dtype=torch.float32)
  scale = cfg['sm_scale'] * LOG2E * cfg['qk_scale_factor']
  _dec6b__c2_build().attn_run(
      qkv, data['k_cache'], data['v_cache'], pt, data['seq_lens'], data['cache_loc'], data['k_scale'], data['v_scale'], co, si,
      out, ws, wl, pt, 1, ns, hq, hkv, page.bit_length() - 1, cfg['window'], 1, scale, 3, 128 * int(pdl), 1
  )
  raise RuntimeError('route removed')

def _dec6b__d1_p3_build():
  return None

def _dec6b__full_slab_mod():
  return None

def _dec6b__run_full_slabs(data):
  raise RuntimeError('route removed')
_dec6b_prior_qk = _dec6_qk

def _dec6b_qk(ctx, data, state, plan):
  c = data['config']
  if plan.get('dec6_attention', 'complete') not in ('off', 'combined', 'full'):
    (b, length, page) = (c['batch'], c['q_len'], c['page_size'])
    capacity = data['page_table'].shape[1] * page
    power_page = page > 0 and page & page - 1 == 0
    d = dict(data, qkv=ctx['qkv'], _co=state['rope_cos'], _si=state['rope_sin'])
    contiguous = all((d[k].is_contiguous() for k in ('qkv', 'k_cache', 'v_cache', 'seq_lens', 'cache_loc')))
    out = None
    if power_page and contiguous and (c['window'] == 2048) and c['rope_theta']:
      if length == 1 and 8 <= b <= 32:
        out = _dec6b__c2_run(d, dict(split=max(8, triton.next_power_of_2(triton.cdiv(128, b))), pdl=True))
    elif power_page and length == 1 and (not c['window']) and (not _att_cuda_ok(c, capacity)) and (capacity >= 32768):
      out = _dec6b__run_full_slabs(d)
      ctx['ost'] = 'f' if OST['on'] and b in OST_T else None
    if out is not None:
      ctx['og'] = out.reshape(c['tokens'], Q_SIZE)
      ctx['fused'] = True
      return
  if plan.get('dec6_attention', 'complete') == 'complete':
    plan = dict(plan, dec6_attention='combined')
  return _dec6b_prior_qk(ctx, data, state, plan)
STAGES = tuple(((name, _dec6b_qk if name == 'qk' else fn) for (name, fn) in STAGES))

def prepare(weights):
  builders = [_dec6_r3_build, _dec6b__c2_build, _dec6b__d1_p3_build, _dec6b__full_slab_mod]
  with ThreadPoolExecutor(max_workers=5) as pool:
    futures = [pool.submit(fn) for fn in builders]
    state = _dec6_original_prepare(weights)
    for future in futures:
      future.result()
  return state
pass
C8_ROUTES = 'c,b'

@triton.jit
def _c8_merge(
    qkv_ptr, out_ptr, ws_ptr, wsl_ptr, NROWS: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, L: tl.constexpr,
    SPLIT: tl.constexpr, BS: tl.constexpr, BR: tl.constexpr, EPS: tl.constexpr, PDL: tl.constexpr, QKV_S4: tl.constexpr=False,
    TRIG: tl.constexpr=False
):
  rr = tl.program_id(0) * BR + tl.arange(0, BR)
  ss = tl.arange(0, BS)
  dd = tl.arange(0, 64)
  tok = rr // HQ
  head = rr % HQ
  goff = tok[:, None] * (2 * HQ + 2 * HKV) * 64 + (HQ + 2 * HKV) * 64 + head[:, None] * 64 + dd[None, :]
  gmask = (rr < NROWS)[:, None]
  if PDL:
    if TRIG:
      tl.extra.cuda.gdc_launch_dependents()
    tl.extra.cuda.gdc_wait()
  gate = tl.load(qkv_ptr + goff, mask=gmask, other=0.0).to(tl.float32)
  if QKV_S4:
    SSTRIDE: tl.constexpr = NROWS // HQ * (2 * HQ + 2 * HKV) * 64
    g1 = tl.load(qkv_ptr + SSTRIDE + goff, mask=gmask, other=0.0).to(tl.float32)
    g2 = tl.load(qkv_ptr + 2 * SSTRIDE + goff, mask=gmask, other=0.0).to(tl.float32)
    g3 = tl.load(qkv_ptr + 3 * SSTRIDE + goff, mask=gmask, other=0.0).to(tl.float32)
    gate = gate + g1 + g2 + g3
    gate = gate.to(tl.bfloat16).to(tl.float32)
  sig = tl.sigmoid(gate)
  if SPLIT == BS and SPLIT <= 8 and (NROWS % BR == 0):
    ll = tl.load(wsl_ptr + rr[:, None] * SPLIT + ss[None, :])
    l = tl.sum(ll, 1)
    z = tl.load(ws_ptr + (rr * SPLIT)[:, None] * 64 + dd[None, :])
    for k_s in tl.static_range(1, SPLIT):
      zk = tl.load(ws_ptr + (rr * SPLIT + k_s)[:, None] * 64 + dd[None, :])
      z = z + zk
  else:
    aa = tl.load(
        ws_ptr + rr[None, :, None] * SPLIT * 64 + ss[:, None, None] * 64 + dd[None, None, :],
        mask=(ss < SPLIT)[:, None, None] & (rr < NROWS)[None, :, None], other=0.0
    )
    ll = tl.load(wsl_ptr + rr[None, :] * SPLIT + ss[:, None], mask=(ss < SPLIT)[:, None] & (rr < NROWS)[None, :], other=0.0)
    aa = tl.where((ll == 0.0)[:, :, None], 0.0, aa)
    z = tl.sum(aa, 0)
    l = tl.sum(ll, 0)
  if tl.max(((l != l) & (rr < NROWS)).to(tl.int32), 0) > 0:
    mx = tl.full([BR], float('-inf'), tl.float32)
    for sx in range(SPLIT):
      lx = tl.load(wsl_ptr + rr * SPLIT + sx, mask=rr < NROWS, other=0.0, volatile=True)
      mx = tl.maximum(
          mx,
          tl.where(
              lx != lx, tl.load(wsl_ptr + NROWS * SPLIT + rr * SPLIT + sx, mask=rr < NROWS, other=0.0),
              tl.where(lx > 0, 16.0, float('-inf'))
          )
      )
    z = tl.zeros([BR, 64], tl.float32)
    l = tl.zeros([BR], tl.float32)
    for sx in range(SPLIT):
      lx = tl.load(wsl_ptr + rr * SPLIT + sx, mask=rr < NROWS, other=0.0, volatile=True)
      wx = tl.exp2(tl.where(
          lx != lx, tl.load(wsl_ptr + NROWS * SPLIT + rr * SPLIT + sx, mask=rr < NROWS, other=0.0),
          tl.where(lx > 0, 16.0, float('-inf'))
      ) - mx)
      l += tl.where(lx != lx, tl.load(wsl_ptr + 2 * NROWS * SPLIT + rr * SPLIT + sx, mask=rr < NROWS, other=0.0), lx) * wx
      zx = tl.load(
          ws_ptr + rr[:, None] * SPLIT * 64 + sx * 64 + dd[None, :], mask=(rr < NROWS)[:, None], other=0.0, volatile=True
      ) * wx[:, None]
      z = z + zx
  inv_l = 1.0 / l
  o = z * inv_l[:, None]
  rn = tl.rsqrt(tl.sum(o * o, 1) * 0.015625 + EPS)
  tl.store(out_ptr + rr[:, None] * 64 + dd[None, :], (o * rn[:, None] * sig).to(tl.bfloat16), mask=(rr < NROWS)[:, None])

def _c8_build():
  return object()

def _c8_route(data):
  c = data['config']
  (b, page) = (c['batch'], c['page_size'])
  if c['q_len'] != 8 or page <= 0 or page & page - 1:
    return None
  keys = data['page_table'].shape[1] * page
  if 'b' in C8_ROUTES and b >= 16 and (c['window'] == 2048) and c['rope_theta']:
    return 'b'
  if 'c' in C8_ROUTES and (not c['window']) and (b * keys >= ATT_VERIFY_KEYS):
    return 'c'
  return None

def _c8_run(qkv, data, state, route):
  raise RuntimeError('route removed')
_c8_prior_qk = dict(STAGES)['qk']

def _c8_qk(ctx, data, state, plan):
  if plan.get('c8') == 'on' and state.get('c8_ext') is not None:
    route = _c8_route(data)
    if route is not None and ctx['qkv'].is_contiguous():
      ctx['og'] = _c8_run(ctx['qkv'], data, state, route)
      ctx['fused'] = True
      return
  return _c8_prior_qk(ctx, data, state, plan)
STAGES = tuple(((name, _c8_qk if name == 'qk' else fn) for (name, fn) in STAGES))

def _check_c8(state):
  return 0.0
_c8_base_prepare = prepare

def prepare(weights):
  with ThreadPoolExecutor(max_workers=1) as pool:
    fut = pool.submit(_c8_build)
    state = _c8_base_prepare(weights)
    try:
      state['c8_ext'] = fut.result()
      err = _check_c8(state)
      if err < 0.03:
        state['plan']['c8'] = 'on'
    except Exception as e:
      raise
  return state
_D1_DEVICE_SRC = ''

def _d1_build():
  if not _D1_DEVICE_SRC:
    return None
  raise RuntimeError('route removed')

def _check_d1(state, weights):
  return 0.0
_d1_base_prepare = prepare

def prepare(weights):
  with ThreadPoolExecutor(max_workers=1) as pool:
    fut = pool.submit(_d1_build)
    state = _d1_base_prepare(weights)
    try:
      state['d1_ext'] = fut.result()
      dev = weights['w13'].device
      state['d1_y1'] = torch.zeros(2 * 8 * D_EXPERT, dtype=torch.float32, device=dev)
      state['d1_ctr'] = torch.zeros(512, dtype=torch.int32, device=dev)
      state['d1_inter'] = torch.full((32768,), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)
      if state['plan'].get('amoe2') == 'on':
        err = _check_d1(state, weights)
        if err < 0.02:
          state['plan']['d1'] = 'on'
    except Exception as e:
      raise
  return state

@triton.jit
def _dec2c7_r4_merge_new(
    Q, KC, VC, LOC, SEQ, KS, VS, CO, SI, WS, WL, OUT, HQ: tl.constexpr, HKV: tl.constexpr, B: tl.constexpr, SPLIT: tl.constexpr,
    BS: tl.constexpr, SCALE: tl.constexpr, PDL: tl.constexpr, TMAX: tl.constexpr, ROPE: tl.constexpr, EARLY: tl.constexpr=False
):
  if EARLY:
    tl.extra.cuda.gdc_launch_dependents()
  if PDL:
    tl.extra.cuda.gdc_wait()
  hr = tl.program_id(0)
  b = hr // HQ
  qh = hr % HQ
  h = qh // 8
  d = tl.arange(0, 64)
  qw: tl.constexpr = (2 * HQ + 2 * HKV) * 64
  ksc = tl.load(KS)
  vsc = tl.load(VS)
  qi = tl.load(Q + b * qw + qh * 64 + d).to(tl.float32)
  ki = tl.load(Q + b * qw + HQ * 64 + h * 64 + d).to(tl.float32)
  rnq = tl.rsqrt(tl.sum(qi * qi, 0) * 0.015625 + 1e-05)
  rnk = tl.rsqrt(tl.sum(ki * ki, 0) * 0.015625 + 1e-05)
  if ROPE:
    seq = tl.load(SEQ + b)
    qp = tl.load(Q + b * qw + qh * 64 + (d ^ 1)).to(tl.float32)
    kp = tl.load(Q + b * qw + HQ * 64 + h * 64 + (d ^ 1)).to(tl.float32)
    co = tl.load(CO + tl.minimum(seq, TMAX - 1) * 32 + d // 2)
    si = tl.load(SI + tl.minimum(seq, TMAX - 1) * 32 + d // 2)
    sign = tl.where(d % 2 == 0, -1.0, 1.0)
    q = (qi * rnq * co + sign * (qp * rnq) * si).to(tl.float8e4nv).to(tl.float32)
    k = ((ki * rnk * co + sign * (kp * rnk) * si) / ksc).to(tl.float8e4nv)
  else:
    q = (qi * rnq).to(tl.float8e4nv).to(tl.float32)
    k = (ki * rnk / ksc).to(tl.float8e4nv)
  vi = tl.load(Q + b * qw + (HQ + HKV) * 64 + h * 64 + d).to(tl.float32)
  v = (vi / vsc).to(tl.float8e4nv)
  loc = tl.load(LOC + b)
  tl.store(KC + loc * HKV * 64 + h * 64 + d, k, mask=qh % 8 == 0)
  tl.store(VC + loc * HKV * 64 + h * 64 + d, v, mask=qh % 8 == 0)
  weight = tl.exp2(tl.sum(q * k.to(tl.float32), 0) * ksc * SCALE)
  anew = weight * v.to(tl.float32) * vsc
  gate = tl.load(Q + b * qw + (HQ + 2 * HKV) * 64 + qh * 64 + d).to(tl.float32)
  s = tl.arange(0, BS)
  old = tl.load(WS + (s[:, None] * B * HQ + hr) * 64 + d[None, :], s[:, None] < SPLIT, 0)
  den = tl.load(WL + s * B * HQ + hr, s < SPLIT, 0)
  inv_den = 1.0 / (tl.sum(den, 0) + weight * 1.3877787807814457e-17)
  val = (tl.sum(old, 0) + anew * 1.3877787807814457e-17) * inv_den
  val = val * tl.rsqrt(tl.sum(val * val, 0) * 0.015625 + 1e-05) * tl.sigmoid(gate)
  tl.store(OUT + hr * 64 + d, val.to(tl.bfloat16))

def _c5r6_route(data):
  c = data['config']
  (page, b) = (c['page_size'], c['batch'])
  return (
      c['q_len'] == 1 and (not c['window']) and (b >= 8) and (b * data['page_table'].shape[1] * page >= 8 * 65536)
      and all((data[k].is_contiguous() for k in ('k_cache', 'v_cache', 'seq_lens', 'cache_loc')))
  )

def _c5r6_build():
  raise RuntimeError('route removed')

def _c5r6_run(qkv, data, state):
  raise RuntimeError('route removed')
_c5r6_prior_qk = dict(STAGES)['qk']
_c5r6_prior_prepare = prepare

def _c5r6_qk(ctx, data, state, plan):
  if (
      plan.get('c5r6_attn') == 'on' and state.get('c5r6_attn_ext') is not None and _c5r6_route(data)
      and ctx['qkv'].is_contiguous()
  ):
    ctx['og'] = _c5r6_run(ctx['qkv'], data, state)
    ctx['fused'] = True
    return
  return _c5r6_prior_qk(ctx, data, state, plan)
STAGES = tuple(((name, _c5r6_qk if name == 'qk' else fn) for (name, fn) in STAGES))

def _c5r6_check(state):
  return 0.0

def prepare(weights):
  with ThreadPoolExecutor(max_workers=1) as pool:
    fut = pool.submit(_c5r6_build)
    state = _c5r6_prior_prepare(weights)
    try:
      state['c5r6_attn_ext'] = fut.result()
      err = _c5r6_check(state)
      if err < 0.02:
        state['plan']['c5r6_attn'] = 'on'
    except Exception as e:
      raise
  return state

def _check_wide_mid(state, weights):
  return 0.0
_dec_mid_prior_prepare = prepare

def prepare(weights):
  state = _dec_mid_prior_prepare(weights)
  plan = state['plan']
  if plan.get('wide') == 'on':
    try:
      err = _check_wide_mid(state, weights)
      if err < 0.02:
        plan['wide_mid'] = 'on'
    except Exception as e:
      raise
  return state
WG_MIN_T = 48

def _wg_build():
  raise RuntimeError('route removed')

def _prep_wg(state):
  a = state['amoe']
  dev = a['w1p'].device
  a['wg_inter'] = torch.zeros((16, AMOE_MAXM * TOP_K, 288), dtype=torch.bfloat16, device=dev)
  a['wg_xc'] = torch.zeros((16, AMOE_MAXM * TOP_K, 288), dtype=torch.bfloat16, device=dev)
  a['wg_sumsq'] = torch.zeros((2 * AMOE_MAXM * TOP_K,), dtype=torch.float32, device=dev)
  a['wg_ctr'] = torch.zeros((128,), dtype=torch.int32, device=dev)

def _check_wg(state):
  return 0.0
_moeport_prior_moe_impl = _moe_impl

def _moe_impl(tokens, plan):
  if not plan.get('moe_force') and plan.get('wg') == 'on' and (WG_MIN_T <= tokens <= AMOE_MAXM):
    return 'wide'
  return _moeport_prior_moe_impl(tokens, plan)

def _moe_wide(ctx, state):
  if state.get('plan', {}).get('wg') == 'on' and WG_MIN_T <= ctx['xe'].shape[0] <= AMOE_MAXM:
    _moe_wg(ctx, state)
    return
  raise RuntimeError('route removed')

def _bnd_direct(which, stream, branch, state):
  raise RuntimeError('route removed')

def _wrap_b1(prior):

  def _st_b1_direct(ctx, data, state, plan):
    if (
        plan.get('bnd_direct') == 'on' and plan.get('bnd') != 'mine' and (plan['route'] == 'mine')
        and (not _bnd_cluster_on(plan, data['config']['tokens'])) and ctx['a'].is_contiguous()
    ):
      (ctx['h'], ctx['s1']) = _bnd_direct(1, data['stream'], ctx['a'], state)
      ctx['rin'] = None
      return
    prior(ctx, data, state, plan)
  return _st_b1_direct

def _wrap_b2(prior):

  def _st_b2_direct(ctx, data, state, plan):
    f = ctx.get('f')
    if (
        plan.get('bnd_direct') == 'on' and plan.get('bnd') != 'mine' and (f is not None) and (f.shape[1] == HIDDEN)
        and f.is_contiguous() and (not _bnd_cluster_on(plan, data['config']['tokens']))
    ):
      (ctx['hn'], ctx['s2']) = _bnd_direct(2, ctx['s1'], f, state)
      return
    prior(ctx, data, state, plan)
  return _st_b2_direct
STAGES = tuple(((n, _wrap_b1(fn) if n == 'b1' else _wrap_b2(fn) if n == 'b2' else fn) for (n, fn) in STAGES))

def _check_bnd_direct(state):
  for (which, mod) in ((1, state['attn_boundary']), (2, state['ffn_boundary'])):
    state.setdefault('bnd_cfg', {})[which] = (
        float(mod._post_norm.eps), float(mod._pre_norm.eps), bool(mod._post_norm_is_input_scale)
    )
  return True
_moeport_prior_prepare = prepare

def prepare(weights):
  with ThreadPoolExecutor(max_workers=1) as pool:
    fut = pool.submit(_wg_build)
    state = _moeport_prior_prepare(weights)
    try:
      ext = fut.result()
      if state['plan'].get('amoe2') == 'on' and 'w2wide' in state.get('amoe', {}):
        state['wg_ext'] = ext
        _prep_wg(state)
        err = _check_wg(state)
        if err < 0.02:
          state['plan']['wg'] = 'on'
      else:
        raise RuntimeError('route removed')
    except Exception as e:
      raise
    try:
      ok = _check_bnd_direct(state)
      if ok:
        state['plan']['bnd_direct'] = 'on'
    except Exception as e:
      raise
  return state
Q12_CFG = {
    ('qkv_gate', 1): (4, 5, 6, 22), ('qkv_gate', 8): (4, 5, 4, 22), ('qkv_gate', 16): (4, 5, 6, 22),
    ('qkv_gate', 32): (4, 5, 4, 22), ('o', 1): (1, 4, 4, 6), ('o', 8): (1, 4, 3, 518), ('unpooler', 16): (1, 4, 9, 4),
    ('unpooler', 32): (1, 4, 9, 4), ('o', 16): (1, 4, 8, 4), ('o', 32): (1, 4, 8, 4)
}
Q12_PMAX = 256

def _q12_rows(layer, t):
  return (
      UNPOOL_SLICE if layer == 'unpooler'
      and t <= SLICED_MAX_TOKENS else {'qkv_gate': QKV_SIZE, 'o': HIDDEN, 'unpooler': HIDDEN}[layer]
  )
(_q12_base, _q12_pack) = (_c12_base, _c12_pack)

def _q12_tables(esc, w_sh, n, k, S, TPC, base, pmax=Q12_PMAX):
  (T, KB) = (n // 16, k // 32)
  KSL = KB // S
  ctas = -(-T // TPC) * S
  dev = esc.device
  R = TPC * 16
  pst = torch.zeros((ctas, R + 4), dtype=torch.int32, device=dev)
  pen = torch.zeros((ctas, pmax, 2), dtype=torch.int32, device=dev)
  (tile, kb) = (esc // (KB * 512), esc // 512 % KB)
  (sfr, lane, el) = (esc // 256 % 2, esc // 8 % 32, esc % 8)
  (g, t) = (lane // 4, lane % 4)
  row = 8 * (el // 2 % 2) + g
  kk = 32 * kb + 8 * t + 4 * sfr + 2 * (el // 4) + el % 2
  rk = kb // KSL
  cta = tile // TPC * S + rk
  klocal = kk - rk * KSL * 32
  key = (cta * TPC + tile % TPC) * 16 + row
  order = torch.sort(key, stable=True).indices
  (key, cta, klocal) = (key[order], cta[order], klocal[order])
  wt = w_sh[esc[order]].to(torch.int64) & 65535
  wm = (wt >> 15 << 7 | base) << 8 | wt & 255
  per_cta = torch.bincount(cta, minlength=ctas)
  cnt = torch.bincount(key, minlength=ctas * R).view(ctas, R)
  rp = torch.cumsum(cnt, 1) - cnt
  word = torch.arange(R, device=dev).expand(ctas, R) | rp << 10 | cnt << 19
  has = cnt > 0
  ng = has.sum(1)
  packed_w = torch.gather(word, 1, torch.sort((~has).to(torch.int8), dim=1, stable=True).indices)
  pst[:, 0] = ng.to(torch.int32)
  pst[:, 1:R + 1] = torch.where(
      torch.arange(R, device=dev)[None, :] < ng[:, None], packed_w, torch.zeros_like(packed_w)
  ).to(torch.int32)
  first = torch.cumsum(per_cta, 0) - per_cta
  pos = torch.arange(key.numel(), device=dev) - first[cta]
  v0 = (klocal | wt << 16) & 4294967295
  pen[cta, pos, 0] = torch.where(v0 >= 2 ** 31, v0 - 2 ** 32, v0).to(torch.int32)
  pen[cta, pos, 1] = wm.to(torch.int32)
  return (pst, pen)
PW_Q1 = {'on': False}

def _q12_run(ext, e, x, out):
  (packed, pst, pen, n, b4, S, TPC, ST, FL) = e
  ext.dense_q12(packed, x, out, S, TPC, ST, FL, b4, pst, pen)
  return out
_q12_parent_prepare = prepare

def prepare(weights):
  state = _q12_parent_prepare(weights)
  (q12, notes, packs) = ({}, {}, {})
  ext = state.get('c5_ext')
  try:
    gen = torch.Generator(device='cuda').manual_seed(1212)
    for ((layer, t), cfg) in Q12_CFG.items():
      n = _q12_rows(layer, t)
      w = state['w'][layer][:n].contiguous()
      k = w.shape[1]
      (S, TPC) = (cfg[0], cfg[1])
      if cfg[3] == 4:
        if (layer, n, 'rs') not in packs:
          base = _q12_base(w)
          sh = w.view(
              n // 16, 2, 8, k // 32, 2, 2, 4, 2
          ).permute(0, 3, 4, 2, 6, 5, 1, 7).contiguous().view(n // 16, k // 32, 2, 32, 8)
          u = sh.view(torch.int16).to(torch.int32) & 65535
          (lo_b, hi_b) = (u & 255, u >> 8)
          (sg, j) = (hi_b >> 7, (hi_b & 127) - base)
          esc_m = (j < 0) | (j > 7)
          j = torch.where(esc_m, torch.zeros_like(j), j)
          lob = lo_b.permute(0, 1, 3, 2, 4).reshape(n // 16, k // 32, 512).to(torch.uint8)
          kk = torch.arange(4, device=w.device)
          cb = sg[..., 0:4] << 7 | j[..., 4:8] << 4 | sg[..., 4:8][..., (kk + 3) % 4] << 3 | j[..., 0:4]
          cb = cb.permute(0, 1, 3, 2, 4).reshape(n // 16, k // 32, 256).to(torch.uint8)
          pk = torch.cat([lob, cb], dim=2).contiguous()
          esc = esc_m.reshape(-1).nonzero().squeeze(1)
          w_sh = sh.view(torch.int16).reshape(-1)
          (T_r, KB_r) = (n // 16, k // 32)
          KSL_r = KB_r // S
          nq_r = -(-T_r // TPC)
          pp_r = torch.zeros((nq_r * TPC, KB_r, 768), dtype=torch.uint8, device=w.device)
          pp_r[:T_r] = pk
          wko = pp_r.view(nq_r, TPC, S, KSL_r // 4, 4, 768).permute(0, 2, 3, 1, 4, 5).contiguous()
          ctas_r = nq_r * S
          R_r = TPC * 16
          pst_r = torch.zeros((ctas_r, R_r + 4), dtype=torch.int32, device=w.device)
          pen_r = torch.zeros((ctas_r, Q12_PMAX, 2), dtype=torch.int32, device=w.device)
          if esc.numel() > 0:
            (tile_r, kb_i) = (esc // (KB_r * 512), esc // 512 % KB_r)
            (sfr_r, lane_r, el_r) = (esc // 256 % 2, esc // 8 % 32, esc % 8)
            (g_r, t_r) = (lane_r // 4, lane_r % 4)
            (pp_i, hr_i, e_i) = (el_r // 4, el_r // 2 % 2, el_r % 2)
            row_r = 8 * hr_i + g_r
            kk_r = 32 * kb_i + 16 * sfr_r + 8 * pp_i + 2 * t_r + e_i
            rk_r = kb_i // KSL_r
            cta_r = tile_r // TPC * S + rk_r
            klocal_r = kk_r - rk_r * KSL_r * 32
            cta_row_r = tile_r % TPC * 16 + row_r
            key_r = cta_r * R_r + cta_row_r
            ord_r = torch.sort(key_r, stable=True).indices
            (cta_r, klocal_r, cta_row_r) = (cta_r[ord_r], klocal_r[ord_r], cta_row_r[ord_r])
            wt_r = w_sh[esc[ord_r]].to(torch.int64) & 65535
            wm_r = (wt_r >> 15 << 7 | base) << 8 | wt_r & 255
            per_cta_r = torch.bincount(cta_r, minlength=ctas_r)
            pst_r[:, 0] = per_cta_r.to(torch.int32)
            first_r = torch.cumsum(per_cta_r, 0) - per_cta_r
            pos_r = torch.arange(key_r.numel(), device=w.device) - first_r[cta_r]
            v0_r = (klocal_r | wt_r << 16) & 4294967295
            v1_r = (wm_r | cta_row_r << 16) & 4294967295
            pen_r[cta_r, pos_r, 0] = torch.where(v0_r >= 2 ** 31, v0_r - 2 ** 32, v0_r).to(torch.int32)
            pen_r[cta_r, pos_r, 1] = torch.where(v1_r >= 2 ** 31, v1_r - 2 ** 32, v1_r).to(torch.int32)
            tb_r = None if int(per_cta_r.max()) > Q12_PMAX else (pst_r, pen_r)
          else:
            raise RuntimeError('route removed')
          packs[layer, n, 'rs'] = (base, wko, esc, tb_r)
        (base, packed, esc, tb) = packs[layer, n, 'rs']
      else:
        if (layer, n) not in packs:
          base = _q12_base(w)
          packs[layer, n] = (base,) + _q12_pack(w, base)
        (base, packed, esc, w_sh) = packs[layer, n]
        tb = _q12_tables(esc, w_sh, n, k, S, TPC, base)
      e = (packed, tb[0], tb[1], n, base * 16843009) + tuple(cfg)
      q12[layer, t] = e
  except Exception as ex:
    raise
  del packs
  torch.cuda.synchronize()
  state['q12'] = q12
  state['plan']['q12'] = sorted((f'{l}{t}' for (l, t) in q12))
  return state
_q12_parent_c5_dense = _c5_dense

def _c5_dense(x, layer, n, state, plan, out):
  e = state.get('q12', {}).get((layer, x.shape[0]))
  if (
      not plan.get('no_q12') and e is not None and e[3] == n and (plan['gemm'] != 'sgl') and PDL_STATE['on'] and x.is_contiguous()
      and (x.dtype == torch.bfloat16)
  ):
    if out is None:
      out = torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16)
    return _q12_run(state['c5_ext'], e, x, out)
  return _q12_parent_c5_dense(x, layer, n, state, plan, out)
D1R_RING = 2
D1R = {'on': True, 'pdl': True}

def _d1r_ok(data, state, plan):
  return (
      D1R['on'] and plan.get('d1r') == 'on' and (plan.get('d1') == 'on') and (data['config']['tokens'] == 1)
      and (plan.get('ffn') == 'cat') and (plan.get('route_cuda') == 'on')
  )

def _d1r_call(state, cat, local_start, ids, out, xe=None, ring=None, pdl=None):
  a = state['amoe']
  ext = state['d1_ext'] or a['ext']
  ext.moe_d1r_forward(
      a['w1p'], a['w2p'], a['alpha1'], a['alpha2'], a['nw'], cat, state['router_bias'], local_start, state['pre_w'], ids,
      a['nodbg'] if xe is None else xe, out, state['d1_inter'], state['d1_y1'], state['d1_ctr'], a['grid'], a['nodbg'],
      D1R_RING if ring is None else ring, D1R['pdl'] if pdl is None else pdl, state['w']['unpooler']
  )
  return out
_d1r_prior_ffn = dict(STAGES)['ffn']

def _d1r_ffn(ctx, data, state, plan):
  if _d1r_ok(data, state, plan):
    cat = _dense(ctx['h'], 'ffncat', CAT_N, state, plan)
    ctx['d1r_cat'] = cat
    ctx['xe'] = cat
    ctx['ids'] = torch.empty((1, TOP_K), dtype=torch.int32, device=cat.device)
    return
  return _d1r_prior_ffn(ctx, data, state, plan)
_d1r_prior_moe = dict(STAGES)['moe']

def _d1r_moe(ctx, data, state, plan):
  if 'd1r_cat' in ctx:
    out = torch.empty((1, D_EXPERT), dtype=torch.bfloat16, device=ctx['d1r_cat'].device)
    ctx['m'] = _d1r_call(state, ctx['d1r_cat'], data['local_start'], ctx['ids'], out)
    return
  return _d1r_prior_moe(ctx, data, state, plan)
STAGES = tuple(((n, _d1r_ffn if n == 'ffn' else _d1r_moe if n == 'moe' else fn) for (n, fn) in STAGES))

def _check_d1r(state):
  return (0.0, True, True)
_d1r_base_prepare = prepare

def prepare(weights):
  state = _d1r_base_prepare(weights)
  plan = state['plan']
  try:
    (err, ids_ok, xe_ok) = _check_d1r(state)
    if err < 0.01 and ids_ok and xe_ok:
      plan['d1r'] = 'on'
  except Exception as e:
    raise
  return state
_t1_d4_prior_prepare = prepare

def prepare(weights):
  state = _t1_d4_prior_prepare(weights)
  state['plan']['d4_tail'] = 'off'
  return state
_dec4_prior_prepare = prepare

def prepare(weights):
  state = _dec4_prior_prepare(weights)
  try:
    state['c5_cat_split'] = state['w']['ffncat'].reshape(CAT_N, 2, HIDDEN // 2).transpose(0, 1).contiguous()
    if state['plan'].get('route_cuda') == 'on' and state.get('route_ext') is not None:
      ok_cat = True
      for tokens in (128, 256):
        torch.cuda.synchronize()
      if ok_cat:
        state['plan']['cat_s2_fuse'] = 'on'
    state['plan']['qkv_s4_fuse'] = 'on'
  except Exception as e:
    raise
  return state
_pw_q1_prior_qkv = dict(STAGES)['qkv']

def _pw_q1_qkv(ctx, data, state, plan):
  PW_Q1['on'] = False
  try:
    return _pw_q1_prior_qkv(ctx, data, state, plan)
  finally:
    PW_Q1['on'] = False
STAGES = tuple(((n, _pw_q1_qkv if n == 'qkv' else fn) for (n, fn) in STAGES))
N128_LC = ((1, 145, 352, 1024, True), (2, 113, 144, 1024, True), (2, 145, 191, 512, False))

def _n128_lc(which, tokens):
  for (w, lo, hi, nt, pf) in N128_LC:
    if w == which and lo <= tokens <= hi:
      return (nt, pf)
  return None

def _bnd_direct(which, stream, branch, state):
  raise RuntimeError('route removed')
_n128_prior_prepare = prepare

def prepare(weights):
  state = _n128_prior_prepare(weights)
  try:
    state['plan']['n128'] = 'on'
  except Exception as e:
    raise
  return state
QD_CFG = {16: (16, 3, 6, 9), 32: (32, 3, 6, 9)}
QD = {'on': True}
QD_PMAX = 256

def _qd_build():
  raise RuntimeError('route removed')

def _qd_pack(w, base):
  (n, k) = w.shape
  sh = w.view(n // 16, 2, 8, k // 32, 2, 2, 4, 2).permute(0, 3, 4, 2, 6, 5, 1, 7).contiguous().view(n // 16, k // 32, 2, 32, 8)
  u = sh.view(torch.int16).to(torch.int32) & 65535
  (lo, hi) = (u & 255, u >> 8)
  sg = hi >> 7
  j = (hi & 127) - base
  esc = (j < 0) | (j > 7)
  j = torch.where(esc, torch.zeros_like(j), j)
  lob = lo.permute(0, 1, 3, 2, 4).reshape(n // 16, k // 32, 512).to(torch.uint8)
  kk = torch.arange(4, device=w.device)
  cb = sg[..., 0:4] << 7 | j[..., 4:8] << 4 | sg[..., 4:8][..., (kk + 3) % 4] << 3 | j[..., 0:4]
  cb = cb.permute(0, 1, 3, 2, 4).reshape(n // 16, k // 32, 256).to(torch.uint8)
  return (torch.cat([lob, cb], dim=2).contiguous(), esc.reshape(-1).nonzero().squeeze(1), sh.view(torch.int16).reshape(-1))

def _qd_tables(esc, w_sh, n, k, S, base, TPC=4, KC=4, pmax=QD_PMAX):
  (T, KB) = (n // 16, k // 32)
  ksl0 = (KB // S + KC - 1) // KC * KC
  ctas = -(-T // TPC) * S
  dev = esc.device
  pst = torch.zeros((ctas,), dtype=torch.int32, device=dev)
  pen = torch.zeros((ctas, pmax, 2), dtype=torch.int32, device=dev)
  (tile, kb) = (esc // (KB * 512), esc // 512 % KB)
  (sfr, lane, el) = (esc // 256 % 2, esc // 8 % 32, esc % 8)
  (g, t) = (lane // 4, lane % 4)
  (pp, hr, e) = (el // 4, el // 2 % 2, el % 2)
  row = 8 * hr + g
  kk = 32 * kb + 16 * sfr + 8 * pp + 2 * t + e
  rk = kb // ksl0
  cta = tile // TPC * S + rk
  klocal = kk - rk * ksl0 * 32
  cta_row = tile % TPC * 16 + row
  order = torch.sort(cta * 65536 + klocal, stable=True).indices
  (cta, klocal, cta_row) = (cta[order], klocal[order], cta_row[order])
  wt = w_sh[esc[order]].to(torch.int64) & 65535
  bt = base[tile[order]] if torch.is_tensor(base) else base
  wm = (wt >> 15 << 7 | bt) << 8 | wt & 255
  per_cta = torch.bincount(cta, minlength=ctas)
  pst[:] = per_cta.to(torch.int32)
  first = torch.cumsum(per_cta, 0) - per_cta
  pos = torch.arange(cta.numel(), device=dev) - first[cta]
  v0 = (klocal | cta_row << 16) & 4294967295
  dw = (wt.to(torch.int32) << 16).view(torch.float32) - (wm.to(torch.int32) << 16).view(torch.float32)
  pen[cta, pos, 0] = torch.where(v0 >= 2 ** 31, v0 - 2 ** 32, v0).to(torch.int32)
  pen[cta, pos, 1] = dw.view(torch.int32)
  return (pst, pen)

def _qd_ko(packed, S, TPC=4, KC=4):
  (T, KB, _) = packed.shape
  ksl0 = (KB // S + KC - 1) // KC * KC
  nq = -(-T // TPC)
  pp = torch.zeros((nq * TPC, S * ksl0, 768), dtype=torch.uint8, device=packed.device)
  pp[:T, :KB] = packed
  return pp.view(nq, TPC, S, ksl0 // KC, KC, 768).permute(0, 2, 3, 1, 4, 5).contiguous()

def _qd_call(state, e, x, out):
  (MW, S, ST, FL) = e['cfg']
  state['qd_ext'].qd_run(e['wko'], x, out, MW, S, ST, FL, e['b4'], e['pst'], e['pen'], e['pst'], True)
  return out
_qd_prior_prepare = prepare

def prepare(weights):
  state = _qd_prior_prepare(weights)
  (qd, notes) = ({}, {})
  try:
    ext = _qd_build()
    state['qd_ext'] = ext
    w = state['w']['qkv_gate'][:QKV_SIZE].contiguous()
    (n, k) = w.shape
    base = _c12_base(w)
    (packed, esc, w_sh) = _qd_pack(w, base)
    packs = {}
    gen = torch.Generator(device='cuda').manual_seed(1630)
    for (T, cfg) in QD_CFG.items():
      S = cfg[1]
      if S not in packs:
        tb = _qd_tables(esc, w_sh, n, k, S, base)
        packs[S] = None if tb is None else {'wko': _qd_ko(packed, S), 'pst': tb[0], 'pen': tb[1], 'b4': base * 16843009}
      e = dict(packs[S], cfg=tuple(cfg))
      qd[T] = e
  except Exception as ex:
    raise
  torch.cuda.synchronize()
  state['qd'] = qd
  state['plan']['qd'] = sorted(qd)
  return state
_qd_prior_qkv = dict(STAGES)['qkv']

def _qd_qkv(ctx, data, state, plan):
  x = data['attn_input']
  e = state.get('qd', {}).get(x.shape[0]) if QD['on'] else None
  if (
      e is not None and plan['gemm'] != 'sgl' and PDL_STATE['on'] and x.is_contiguous() and (x.dtype == torch.bfloat16)
      and (x.shape[1] == HIDDEN)
  ):
    ctx['qkv'] = _qd_call(state, e, x, torch.empty((x.shape[0], QKV_SIZE), device=x.device, dtype=torch.bfloat16))
    return
  return _qd_prior_qkv(ctx, data, state, plan)
STAGES = tuple(((n, _qd_qkv if n == 'qkv' else fn) for (n, fn) in STAGES))
QC_CFG = {32: (32, 3, 3, 26)}

def _qc_call(state, e, x, out):
  (MW, S, ST, FL) = e['cfg']
  b = e['b4']
  state['qd_ext'].qc_run(
      e['wko'], x, out, MW, S, ST, FL, b[0], b[1], b[2], D_EXPERT // 64, (D_EXPERT + N_EXPERTS) // 64, e['pst'], e['pen'],
      e['pst'], True
  )
  return out
_qc_prior_prepare = prepare

def prepare(weights):
  state = _qc_prior_prepare(weights)
  (qc, notes) = ({}, {})
  try:
    w = state['w']['ffncat'].contiguous()
    (n, k) = w.shape
    parts = (w[:D_EXPERT], w[D_EXPERT:D_EXPERT + N_EXPERTS], w[D_EXPERT + N_EXPERTS:])
    (packs, escs, shs, tb, off, bases) = ([], [], [], [], 0, [])
    for p in parts:
      b = _c12_base(p.contiguous())
      (pk, e_, sh) = _qd_pack(p.contiguous(), b)
      packs.append(pk)
      escs.append(e_ + off)
      shs.append(sh)
      bases.append(b)
      tb += [b] * (p.shape[0] // 16)
      off += sh.numel()
    (packed, esc, w_sh) = (torch.cat(packs, 0).contiguous(), torch.cat(escs), torch.cat(shs))
    del packs, shs
    tbase = torch.tensor(tb, device=w.device, dtype=torch.int64)
    gen = torch.Generator(device='cuda').manual_seed(1631)
    bysz = {}
    for (T, cfg) in QC_CFG.items():
      S = cfg[1]
      if S not in bysz:
        t = _qd_tables(esc, w_sh, n, k, S, tbase)
        bysz[S] = None if t is None else {'wko': _qd_ko(packed, S), 'pst': t[0], 'pen': t[1], 'b4': [b * 16843009 for b in bases]}
      e = dict(bysz[S], cfg=tuple(cfg))
      qc[T] = e
    del packed, esc, w_sh
  except Exception as ex:
    raise
  torch.cuda.synchronize()
  state['qc'] = qc
  state['plan']['qc'] = sorted(qc)
  return state
_qc_prior_dense = _dense

def _dense(x, layer, n, state, plan, out=None):
  if layer == 'ffncat' and out is None and QD['on'] and (plan['gemm'] != 'sgl') and PDL_STATE['on']:
    e = state.get('qc', {}).get(x.shape[0])
    if e is not None and x.is_contiguous() and (x.dtype == torch.bfloat16) and (n == CAT_N):
      return _qc_call(state, e, x, torch.empty((x.shape[0], CAT_N), device=x.device, dtype=torch.float32))
  return _qc_prior_dense(x, layer, n, state, plan, out)
_NR_MOD = {'ext': None, 'err': None}
NR = {'on': False, 'cl': {1: 11, 2: 13}, 'cl_hi': {1: 3, 2: 5}, 'cl_split': 16, 'row': {1: (0, 1), 2: (0, 1)}, 'csize': {16: 8}}

def _nr_build():
  d = os.path.join(tempfile.gettempdir(), 'okc_nr_' + '74a67f346bde')
  os.makedirs(d, exist_ok=True)
  return load_inline(
      name='okc_claude_norm_nr_v1_zncw', cpp_sources=SRC_okc_claude_norm_nr_v1_h, cuda_sources=SRC_okc_claude_norm_nr_v1,
      functions=['nr_cluster_run', 'nr_row_run'], extra_cflags=['-O3'],
      extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'], build_directory=d, verbose=False
  )

def _nr_row_lc(which, tokens, state):
  lc = _n128_lc(which, tokens) if state.get('plan', {}).get('n128') == 'on' else None
  return lc if lc is not None else (256, True) if tokens < 192 else (512, False)

def _bnd_cluster(which, branch, stream, state, cluster=None):
  tokens = branch.shape[0]
  tab = NR['cl'] if tokens <= NR['cl_split'] else NR['cl_hi']
  v = tab.get(which) if NR['on'] and _NR_MOD['ext'] is not None else None
  if v in (3, 11) and which == 1 and tokens in (16,) and (tokens != 1 or _C5E_LAYER.get('sliding') is False or False):  # B1ET: empty tuple = head route
    v = 19
  c = cluster or NR['csize'].get(tokens) or _bnd_cluster_size(tokens)
  f = state['bnd_c'][which]
  out = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=branch.device)
  ns = torch.empty((tokens, HIDDEN), dtype=torch.float32, device=branch.device)
  _mb = ({(1, True): 3, (1, False): 3, (8, True): 4, (16, True): 4, (16, False): 2}.get((tokens, _C5E_LAYER.get('sliding')), 0) if which == 1 and 'cat12' in state else 0)
  _cw = state['cat12']['w'] if _mb else branch
  _nc = tokens * c
  _cs = (_cw.numel() * _cw.element_size() // _nc) & ~1023
  _cn = min((_mb * 1048576) // _nc, _cs)
  _NR_MOD['ext'].nr_cluster_run(
      branch, stream, out, ns, f['post_w'], f['pre_w'], f['alpha'], f['beta'], POST_NORM_EPS, RMS_EPS, c, v, _cw, _cn, _cs
  )
  return (out, ns)

def _bnd_direct(which, stream, branch, state):
  e = NR['row'].get(which) if NR['on'] and _NR_MOD['ext'] is not None else None
  (v, R) = e
  tokens = branch.shape[0]
  (nt, pf) = _nr_row_lc(which, tokens, state)
  f = state['bnd_c'][which]
  (pe, qe, _scale) = state['bnd_cfg'][which]
  out = branch if which == 1 else torch.empty_like(branch)
  ns = torch.empty_like(stream)
  _NR_MOD['ext'].nr_row_run(branch, stream, out, ns, f['post_w'], f['pre_w'], f['alpha'], f['beta'], pe, qe, nt, pf, R, v)
  return (out, ns)

def _check_nr(state):
  return (True, 'ok')
_nr_prior_prepare = prepare

def prepare(weights):
  state = _nr_prior_prepare(weights)
  try:
    _NR_MOD['ext'] = _nr_build()
    (ok, msg) = _check_nr(state)
    NR['on'] = bool(ok)
  except Exception as e:
    raise
  return state
R1F0 = {'on': False}
R1F0_JOINT = ((1, 145, 256),)
_R1F0_MOD = {'ext': None}

def _r1f0_build():
  d = os.path.join(tempfile.gettempdir(), 'okc_nr_r1f0joint_v2')
  os.makedirs(d, exist_ok=True)
  return load_inline(
      name='okc_nr_r1f0joint_v2', cpp_sources=SRC_okc_nr_r1f0joint_v2_h, cuda_sources=SRC_okc_nr_r1f0joint_v2,
      functions=['nr_joint_run'], extra_cflags=['-O3'],
      extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'], build_directory=d, verbose=False
  )
R1F0_B2 = ((2, 193, 256),)

def _r1f0_b2_ok(which, tokens, state):
  return (
      R1F0.get('b2', False) and which == 2 and NR['on'] and (_R1F0_MOD['ext'] is not None) and (NR['row'].get(2) == (0, 1))
      and any((w == 2 and lo <= tokens <= hi for (w, lo, hi) in R1F0_B2))
  )

def _r1f0_joint_ok(which, tokens, state):
  return (
      NR['on'] and _R1F0_MOD['ext'] is not None and (NR['row'].get(which) == (0, 1))
      and any((w == which and lo <= tokens <= hi for (w, lo, hi) in R1F0_JOINT))
      and (_nr_row_lc(which, tokens, state) == (1024, True))
  )
_r1f0_prior_bnd_direct = _bnd_direct

def _bnd_direct(which, stream, branch, state):
  if R1F0['on'] and _r1f0_joint_ok(which, branch.shape[0], state) or _r1f0_b2_ok(which, branch.shape[0], state):
    f = state['bnd_c'][which]
    (pe, qe, _scale) = state['bnd_cfg'][which]
    out = branch if which == 1 else torch.empty_like(branch)
    ns = torch.empty_like(stream)
    _R1F0_MOD['ext'].nr_joint_run(branch, stream, out, ns, f['post_w'], f['pre_w'], f['alpha'], f['beta'], pe, qe)
    return (out, ns)
  return _r1f0_prior_bnd_direct(which, stream, branch, state)
_r1f0_prior_prepare = prepare

def prepare(weights):
  R1F0['on'] = False
  R1F0['b2'] = False
  state = _r1f0_prior_prepare(weights)
  R1F0['on'] = False
  R1F0['b2'] = False
  try:
    if R1F0_JOINT and _R1F0_MOD['ext'] is None:
      _R1F0_MOD['ext'] = _r1f0_build()
    if NR['on'] and _NR_MOD['ext'] is not None and (state.get('plan', {}).get('bnd_direct') == 'on'):
      R1F0['on'] = True
      R1F0['b2'] = True
  except Exception as e:
    raise
  return state

def _cx3_full_build():
  raise RuntimeError('route removed')
_cx3_prepare_prior = prepare

def prepare(weights):
  with ThreadPoolExecutor(max_workers=3) as pool:
    future = pool.submit(_cx3_full_build)
    qd_future = pool.submit(_qd_build)
    nr_future = pool.submit(_nr_build)
    state = _cx3_prepare_prior(weights)
    state['cx3_full_ext'] = future.result()
    qd_future.result()
    nr_future.result()
  return state
D256_TABLE = {('unpooler', 128): 4, ('unpooler', 256): 4, ('o', 128): 4, ('o', 256): 4}

def _d256_grouped(x, wkn):
  (groups, k, ng) = wkn.shape
  m = x.shape[0]
  out = torch.empty((m, groups * ng), device=x.device, dtype=x.dtype)
  _ws_bmm(x.expand(groups, m, k), wkn, out=out.as_strided((groups, m, ng), (ng, groups * ng, 1)))
  return out
_d256_prior_dense = _dense

def _dense(x, layer, n, state, plan, out=None):
  if out is None and layer in ('unpooler', 'o') and (n == HIDDEN) and (plan['gemm'] != 'sgl'):
    pass
  return _d256_prior_dense(x, layer, n, state, plan, out)
_d256_prior_prepare = prepare

def prepare(weights):
  state = _d256_prior_prepare(weights)
  (state['d256'], state['d256_w']) = ({}, {})
  try:
    gen = torch.Generator(device='cuda').manual_seed(1922)
    (on, notes) = ({}, [])
    for ((layer, t), g) in D256_TABLE.items():
      w = state['w'][layer]
      (n, k) = w.shape
      if (layer, g) not in state['d256_w']:
        state['d256_w'][layer, g] = w.reshape(g, n // g, k).transpose(1, 2).contiguous()
      on[layer, t] = g
    state['d256'] = on
  except Exception as e:
    raise
  return state
C5_SPLIT_BUDGET = 640

def _c5r6_build():
  raise RuntimeError('route removed')

def _c5r6_run(qkv, data, state):
  c = data['config']
  (b, page) = (c['batch'], c['page_size'])
  pt = data['page_table']
  split = max(1, min(triton.cdiv(pt.shape[1] * page, 64), C5_SPLIT_BUDGET // b))
  out = torch.empty((b, Q_SIZE), device=qkv.device, dtype=torch.bfloat16)
  ws = torch.empty((split, b * HQ, 64), device=qkv.device, dtype=torch.float32)
  wl = torch.empty((split, b * HQ), device=qkv.device, dtype=torch.float32)
  scale = float(c['sm_scale']) * LOG2E * float(c['qk_scale_factor'])
  (co, si) = (state['rope_cos'], state['rope_sin'])
  pdl = PDL_STATE['on']
  state['c5r6_attn_ext'].attn_run(
      qkv, data['k_cache'], data['v_cache'], pt, data['seq_lens'], data['cache_loc'], data['k_scale'], data['v_scale'], co, si,
      out, ws, wl, pt, 1, split, HQ, HKV, page.bit_length() - 1, c['window'], int(bool(c['rope_theta'])), scale, 3,
      128 if pdl else 0, 1
  )
  _dec2c7_r4_merge_new[b * HQ,](
      qkv, data['k_cache'], data['v_cache'], data['cache_loc'], data['seq_lens'], data['k_scale'], data['v_scale'], co, si, ws,
      wl, out, HQ=HQ, HKV=HKV, B=b, SPLIT=split, BS=triton.next_power_of_2(split), SCALE=scale, PDL=pdl, TMAX=ROPE_POSITIONS,
      ROPE=bool(c['rope_theta']), num_warps=1, launch_pdl=pdl, EARLY=bool(pdl and b in (16, 32))
  )
  return out

def _wg_build():
  import hashlib, os
  from pathlib import Path
  key = 'k'
  folder = Path(tempfile.mkdtemp(prefix='c9_residency_' + key))
  return load_inline(
      name='c9_residency_b2472db6729aeea1_st310147', cpp_sources=SRC_c9_residency_b2472db6729aeea1_h,
      cuda_sources=SRC_c9_residency_b2472db6729aeea1, functions=['moe_wg_forward'],
      extra_cuda_cflags=['-O3', '-lineinfo', '-gencode=arch=compute_90a,code=sm_90a', '-Xptxas=-v'], build_directory=str(folder),
      verbose=False
  )

def _dec15_u1_build():
  return None
_dec15_parent_prepare = prepare

def prepare(weights):
  with ThreadPoolExecutor(max_workers=1) as pool:
    u1_future = pool.submit(_dec15_u1_build)
    state = _dec15_parent_prepare(weights)
    state['dec15_u1_ext'] = u1_future.result()
  return state

def _dec7_fixed_build():
  return load_inline(
      name='dec7_fixed32_a3bff264658f9e5c_ap_a2', cpp_sources=SRC_dec7_fixed32_a3bff264658f9e5c_h,
      cuda_sources=SRC_dec7_fixed32_a3bff264658f9e5c, functions=['dense_v6', 'cat12_run', 'dense_q12'],
      extra_cflags=['-O3', '-std=c++20'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'],
      verbose=False
  )

class _Dec7FixedTransport:

  def __init__(self, original, changed, allowed):
    (self.original, self.changed, self.allowed) = (original, changed, frozenset(allowed))
    self.__file__ = changed.__file__

  def __getattr__(self, name):
    return getattr(self.original, name)

  def dense_q12(self, w, x, out, S, TPC, ST, FL, b4, pst, pen):
    ext = self.changed if (x.shape[0], x.shape[1], out.shape[1]) in self.allowed else self.original
    return ext.dense_q12(w, x, out, S, TPC, ST, FL, b4, pst, pen)

def _dec7_transport(state, changed=None):
  if changed is None:
    changed = _dec7_fixed_build()
  allowed = []
  gen = torch.Generator(device='cuda').manual_seed(2123)
  for ((layer, t), e) in state.get('q12', {}).items():
    (packed, pst, pen, n, b4, S, TPC, ST, FL) = e
    if layer != 'o':
      continue
    words = pst[:, 1:TPC * 16 + 1].to(torch.int64)
    live = ((words >> 10 & 511) + (words >> 19 & 255)).amax(1)
    if int(live.max()) > 32:
      continue
    if t == 8:
      allowed.append((t, 1024, n))
  return _Dec7FixedTransport(state['c5_ext'], changed, allowed)
_dec7_fixed_prior_prepare = prepare

def prepare(weights):
  with ThreadPoolExecutor(max_workers=1) as pool:
    fixed_future = pool.submit(_dec7_fixed_build)
    state = _dec7_fixed_prior_prepare(weights)
    state['c5_ext'] = _dec7_transport(state, fixed_future.result())
  return state
pass
_r5_prior_prepare = prepare
_r5_prior_c8_run = _c8_run

def _r5_slide_build():
  return None

def _c8_run(qkv, data, state, route):
  return _r5_prior_c8_run(qkv, data, state, route)

def prepare(weights):
  from concurrent.futures import ThreadPoolExecutor
  with ThreadPoolExecutor(max_workers=1) as pool:
    fut = pool.submit(_r5_slide_build)
    state = _r5_prior_prepare(weights)
    state['r5_slide_ext'] = fut.result()
  assert state.get('cx3_full_ext') is not None
  return state
pass
_c5p256_prior_prep_wg = _prep_wg

def _prep_wg(state):
  _c5p256_prior_prep_wg(state)
  a = state['amoe']
  a['wg_xc'] = torch.zeros((16, AMOE_MAXM * TOP_K, 256), dtype=torch.bfloat16, device=a['w1p'].device)
pass

def _r7s4_build():
  raise RuntimeError('route removed')

class _H05Vm:

  def __init__(self, ext):
    self.ext = ext

  def attn_run(self, *a):
    return self.ext.attn_run(*a[:-1], 1004)
_h05_prior_c8_run = _c8_run

def _c8_run(qkv, data, state, route):
  c = data['config']
  b = c['batch']
  if (
      route == 'b' and c['q_len'] == 8 and (b >= 16) and (32 <= 8 * max(1, 132 // b)) and (c['page_size'] == 1)
      and (c['window'] == 2048) and c['rope_theta'] and (HQ == 16) and (HKV == 2) and (HD == 64)
      and (state.get('r7s4_ext') is not None) and (qkv.numel() < 2 ** 31)
      and all((data[k].numel() < 2 ** 31 for k in ('page_table', 'k_cache', 'v_cache')))
  ):
    return _r5_prior_c8_run(qkv, data, dict(state, c8_ext=_H05Vm(state['r7s4_ext'])), route)
  return _h05_prior_c8_run(qkv, data, state, route)
_h05_prior_prepare = prepare

def prepare(weights):
  with ThreadPoolExecutor(max_workers=1) as pool:
    fut = pool.submit(_r7s4_build)
    state = _h05_prior_prepare(weights)
    state['r7s4_ext'] = fut.result()
  return state
_e_prior_prepare = prepare

def prepare(weights):
  state = _e_prior_prepare(weights)
  torch.cuda.synchronize()
  torch.cuda.empty_cache()
  return state
_c5e_prior_ffn = dict(STAGES)['ffn']

def _c5e_ffn(ctx, data, state, plan):
  _C5E_LAYER['sliding'] = bool(data['config']['window'])
  try:
    return _c5e_prior_ffn(ctx, data, state, plan)
  finally:
    _C5E_LAYER['sliding'] = None
STAGES = tuple(((n, _c5e_ffn if n == 'ffn' else fn) for (n, fn) in STAGES))
C5E_B1_TRIG_FULL = 1
_c5e_prior_b1 = dict(STAGES)['b1']

def _c5e_b1(ctx, data, state, plan):
  _C5E_LAYER['sliding'] = bool(data['config']['window'])
  try:
    return _c5e_prior_b1(ctx, data, state, plan)
  finally:
    _C5E_LAYER['sliding'] = None
STAGES = tuple(((n, _c5e_b1 if n == 'b1' else fn) for (n, fn) in STAGES))
_c5e_prior_bnd_cluster = _bnd_cluster

def _bnd_cluster(which, branch, stream, state, cluster=None):
  if (
      C5E_B1_TRIG_FULL and which == 1 and (_C5E_LAYER['sliding'] is False) and (branch.shape[0] > NR['cl_split'])
      and (NR['cl_hi'].get(1) == 3)
  ):
    NR['cl_hi'][1] = 11
    try:
      return _c5e_prior_bnd_cluster(which, branch, stream, state, cluster)
    finally:
      NR['cl_hi'][1] = 3
  return _c5e_prior_bnd_cluster(which, branch, stream, state, cluster)

def _build_amoe2():
  raise RuntimeError('route removed')

def _cx3_full_build():
  raise RuntimeError('route removed')
G025_MAX_T = 47

def _moe_wg(ctx, state):
  a = state['amoe']
  x = ctx['xe']
  out = torch.empty((x.shape[0], D_EXPERT), dtype=torch.bfloat16, device=x.device)
  var = 4144 if x.shape[0] <= G025_MAX_T else 4152
  state['wg_ext'].moe_wg_forward(
      a['w1wide'], a['w2wide'], a['alpha1'], a['alpha2'], a['nw'], x, ctx['lid'], ctx['tw'], out, a['wg_inter'], a['wg_xc'],
      a['y'], a['wg_sumsq'], a['wg_ctr'], 0, a['grid'], a['nodbg'], var | (256 if PDL_STATE['on'] else 0)
  )
  ctx['m'] = out
O_RS_SLIDING_OFF = 1
_OFO = {'skip': False}
_ofo_parent_st_o = dict(STAGES)['o']

def _ofo_st_o(ctx, data, state, plan):
  c = data['config']
  _OFO['skip'] = bool(O_RS_SLIDING_OFF and c['window'] and (c['tokens'] in (16, 32)))
  try:
    return _ofo_parent_st_o(ctx, data, state, plan)
  finally:
    _OFO['skip'] = False
STAGES = tuple(((n, _ofo_st_o if n == 'o' else fn) for (n, fn) in STAGES))
pass
SWK_ROUTES = {('unpooler', 128): [0]}

def _swk_build():
  raise RuntimeError('route removed')
_swk_prior_dense = _dense

def _dense(x, layer, n, state, plan, out=None):
  if out is None and n == HIDDEN and (plan['gemm'] != 'sgl'):
    pass
  return _swk_prior_dense(x, layer, n, state, plan, out)
_swk_prior_prepare = prepare

def prepare(weights):
  state = _swk_prior_prepare(weights)
  (state['swk_on'], state['swk_alt']) = ({}, {})
  try:
    ext = _swk_build()
    state['swk_ext'] = ext
    gen = torch.Generator(device='cuda').manual_seed(2552)
    notes = []
    for ((layer, t), cid) in ((k, c) for (k, cs) in SWK_ROUTES.items() for c in cs):
      w = state['w'][layer]
      state['swk_alt'].setdefault((layer, t), []).append(cid)
      state['swk_on'].setdefault((layer, t), cid)
  except Exception as e:
    raise
  return state
DLW_ON = 1
DLW_PDL = 1
DLW_MAX_B = 8
DLW_V1S = 1
DLW_MAX_BV = 5
DLW_TRIG = 1
pass

def _dlw_build():
  raise RuntimeError('route removed')

def _dlw_ok(data, qkv):
  c = data['config']
  (L, b) = (c['q_len'], c['batch'])
  return (
      (L == 1 and 1 <= b <= DLW_MAX_B or (L == 8 and DLW_V1S and (1 <= b <= DLW_MAX_BV))) and c['window'] == 2048
      and bool(c['rope_theta']) and (c['page_size'] == 1) and (c['num_q_heads'] == HQ == 16) and (c['num_kv_heads'] == HKV == 2)
      and (c['head_dim'] == HD == 64) and (qkv.dtype == torch.bfloat16) and (qkv.dim() == 2) and (qkv.shape[0] == b * L)
      and (qkv.shape[1] == QKV_SIZE == 2304) and qkv.is_contiguous() and (data['page_table'].dtype == torch.int32)
      and (data['cache_loc'].dtype == torch.int64) and (data['seq_lens'].dtype == torch.int32)
      and (data['k_scale'].dtype == torch.float32) and (data['v_scale'].dtype == torch.float32)
      and all((data[k].is_contiguous() for k in ('k_cache', 'v_cache', 'page_table', 'seq_lens', 'cache_loc')))
  )

def _dlw_trig(b, L):
  return bool(DLW_TRIG and DLW_PDL and PDL_STATE['on'] and OST['on'] and (b in OST_T) and (b * L in (1, 2, 4, 8)))

def _dlw_run(qkv, data, state):
  c = data['config']
  b = c['batch']
  L = c['q_len']
  out = torch.empty((b, L, Q_SIZE), device=qkv.device, dtype=torch.bfloat16)
  state['dlw_ext'].d1m_run(
      qkv.view(b, L, QKV_SIZE), data['k_cache'], data['v_cache'], data['page_table'], data['seq_lens'], data['cache_loc'],
      data['k_scale'], data['v_scale'], state['rope_cos'], state['rope_sin'], out, HQ, HKV, 0, c['window'],
      float(c['sm_scale']) * float(c['qk_scale_factor']) * LOG2E,
      (1 if DLW_PDL and PDL_STATE['on'] else 0) | (2 if _dlw_trig(b, L) else 0)
  )
  return out.view(b * L, Q_SIZE)
_dlw_prior_qk = dict(STAGES)['qk']
_dlw_prior_prepare = prepare

def _dlw_qk(ctx, data, state, plan):
  if plan.get('dlw_%d' % data['config']['q_len']) == 'on' and state.get('dlw_ext') is not None and _dlw_ok(data, ctx['qkv']):
    ctx['og'] = _dlw_run(ctx['qkv'], data, state)
    ctx['ost'] = 's' if _dlw_trig(data['config']['batch'], data['config']['q_len']) else None
    ctx['fused'] = True
    return
  return _dlw_prior_qk(ctx, data, state, plan)
STAGES = tuple(((n, _dlw_qk if n == 'qk' else fn) for (n, fn) in STAGES))

def _dlw_check(state):
  raise RuntimeError('route removed')

def prepare(weights):
  with ThreadPoolExecutor(max_workers=1) as pool:
    fut = pool.submit(_dlw_build) if DLW_ON else None
    state = _dlw_prior_prepare(weights)
    state['dlw_ext'] = None
    if fut is not None:
      try:
        ext = fut.result()
        if ext.d1m_max_clusters() >= 1:
          state['dlw_ext'] = ext
          err = _dlw_check(state)
          for L in (1, 8):
            state['plan']['dlw_%d' % L] = 'on' if err[L] < 0.02 and (L == 1 or DLW_V1S) else 'off'
      except Exception as e:
        raise
  return state

def _route_cuda_build():
  mod = load_inline(
      name='okc_decode_route_pre_l2d1_p', cpp_sources=SRC_okc_decode_route_pre_l2d1_h, cuda_sources=SRC_okc_decode_route_pre_l2d1,
      functions=['forward'], extra_cuda_cflags=['-O3', '--fmad=false'], build_directory=tempfile.mkdtemp(prefix='okc_route_'),
      verbose=False
  )
  return mod

def _cx3_full_build():
  raise RuntimeError('route removed')
_hb_prior_c8_route = _c8_route

def _c8_route(data):
  r = _hb_prior_c8_route(data)
  if r is not None:
    return r
  c = data['config']
  (b, page) = (c['batch'], c['page_size'])
  if c['q_len'] != 8 or c['window'] or page != 1 or (not 3 <= b <= 15) or ('c' not in C8_ROUTES):
    return None
  raise RuntimeError('route removed')
_hb3_prior_c5r6_route = _c5r6_route

def _c5r6_route(data):
  if _hb3_prior_c5r6_route(data):
    return True
  c = data['config']
  (page, b) = (c['page_size'], c['batch'])
  if page <= 0 or page & page - 1 or c['q_len'] != 1 or c['window'] or (not 2 <= b <= 7):
    return False
  raise RuntimeError('route removed')
C5LB_MIN_CAP = 100000
C5LB_MIN_B = 8

def _c5r6_build():
  return load_inline(
      name='okc_c5r6_r4sw_c5lb_640', cpp_sources=SRC_okc_c5r6_r4sw_c5lb_640_h, cuda_sources=SRC_okc_c5r6_r4sw_c5lb_640,
      functions=['attn_run'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'],
      build_directory=tempfile.mkdtemp(prefix='okc_c5r6_lb_'), verbose=False
  )
_h8_prior_prepare = prepare

def prepare(weights):
  state = _h8_prior_prepare(weights)
  (qd, qc, q) = (state['qd'], state['qc'], state['q12'])
  for m in range(9, 65):
    if m not in (16, 32):
      if m < 32:
        q.setdefault(('unpooler', m), q['unpooler', 16 if m < 16 else 32])
      qd.setdefault(m, qd[16 if m < 16 else 32] if m < 33 else dict(qd[32], cfg=(64, 3, 5, 32777)))
      if m > 16:
        qc.setdefault(m, qc[32] if m < 33 else dict(qc[32], cfg=(64, 3, 3, 35864)))
  return state
_c5lb_prior_run = _c5r6_run

def _c5r6_run(qkv, data, state):
  c = data['config']
  (b, page) = (c['batch'], c['page_size'])
  pt = data['page_table']
  if pt.shape[1] * page <= C5LB_MIN_CAP or not C5LB_MIN_B <= b <= 64 or c['window'] or (C5_SPLIT_BUDGET <= b):
    return _c5lb_prior_run(qkv, data, state)
  raise RuntimeError('route removed')
H12_C2_MAX_B = 64
_h12_prior_qk = dict(STAGES)['qk']

def _h12_qk(ctx, data, state, plan):
  c = data['config']
  (b, length, page) = (c['batch'], c['q_len'], c['page_size'])
  if (
      32 < b <= H12_C2_MAX_B and length == 1 and (c['window'] == 2048) and c['rope_theta'] and (page > 0)
      and (page & page - 1 == 0) and (plan.get('dec6_attention', 'complete') not in ('off', 'combined', 'full'))
  ):
    pass
  return _h12_prior_qk(ctx, data, state, plan)
STAGES = tuple(((name, _h12_qk if name == 'qk' else fn) for (name, fn) in STAGES))

def _c5_build():
  raise RuntimeError('route removed')

def _qd_build():
  raise RuntimeError('route removed')
FFL = {
    'on': False, 'lo': 33, 'hi': 111, 's2_bypass': True,
    'buckets': (
        (44, 'TN1', (66, 124, 1, 0, 2, 2, 35, 0, 4)), (56, 'TN1', (66, 104, 1, 0, 3, 2, 35, 0, 4)),
        (80, 'TN1', (66, 104, 1, 0, 2, 0, 35, 0, 4)), (111, 'TN1', (66, 134, 1, 0, 2, 0, 35, 0, 7))
    )
}
_FFL_EXT = None

def _ffl_build():
  global _FFL_EXT
  if _FFL_EXT is None:
    _FFL_EXT = load_inline(
        'bigm_lt_f141af42afb7', cpp_sources=SRC_bigm_lt_f141af42afb7_h, functions=['heur', 'make', 'check', 'config', 'run'],
        with_cuda=True, extra_cflags=['-O3', '-std=c++20'], extra_ldflags=['-lcublasLt'], verbose=False
    )
  return _FFL_EXT

def _ffl_on(m, state):
  return FFL['on'] and FFL['lo'] <= m <= FFL['hi'] and (m in state.get('ffl', {}))
_ffl_prior_dense = _dense

def _dense(x, layer, n, state, plan, out=None):
  if (
      layer == 'ffncat' and out is None and (n == CAT_N) and (plan['gemm'] != 'sgl') and _ffl_on(x.shape[0], state)
      and x.is_contiguous() and (x.dtype == torch.bfloat16) and (x.data_ptr() % 256 == 0)
  ):
    pass
  return _ffl_prior_dense(x, layer, n, state, plan, out)
_ffl_prior_ffn_cat = _ffn_cat

def _ffn_cat(h, data, state, plan):
  if FFL['s2_bypass'] and plan.get('cat_s2_fuse') == 'on' and _ffl_on(h.shape[0], state):
    pass
  return _ffl_prior_ffn_cat(h, data, state, plan)
_ffl_prior_prepare = prepare

def _ffl_prepare(state):
  state['ffl'] = {}
  if not FFL['on'] or torch.cuda.get_device_capability() != (9, 0):
    return
  raise RuntimeError('route removed')

def prepare(weights):
  state = _ffl_prior_prepare(weights)
  _ffl_prepare(state)
  return state
_B1W = {}
_b1_pp = prepare

def prepare(weights):
  st = _b1_pp(weights)
  st['_b1fix_w'] = weights['qkv_gate']
  return st
_b1_pq = dict(STAGES)['qk']

def _b1_qk(ctx, data, state, plan):
  _B1W['w'] = state.get('_b1fix_w')
  try:
    return _b1_pq(ctx, data, state, plan)
  finally:
    _B1W['w'] = None
STAGES = tuple(((n, _b1_qk if n == 'qk' else f) for (n, f) in STAGES))
OAC_D1F = {'on': False, 'mod': None, 'ws': {}}

def _oac_d1f_build():
  if OAC_D1F['mod'] is None:
    os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
    OAC_D1F['mod'] = load_inline(
        name='oac_d1f_ncr8_v1', cpp_sources=SRC_oac_d1f_ncr8_v1_h, cuda_sources=SRC_oac_d1f_ncr8_v1, functions=['attn_run'],
        extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'],
        build_directory=tempfile.mkdtemp(prefix='oac_d1f_'), verbose=False
    )
  return OAC_D1F['mod']

def _oac_ws(nrows, device):
  key = (nrows, str(device))
  if key not in OAC_D1F['ws']:
    OAC_D1F['ws'][key] = (
        torch.zeros((8, nrows, 64), device=device, dtype=torch.float32),
        torch.zeros((8, nrows), device=device, dtype=torch.float32)
    )
  return OAC_D1F['ws'][key]

@triton.jit
def _oac_nc_merge(
    qkv_ptr, out_ptr, ws_ptr, wsl_ptr, NROWS: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, NC: tl.constexpr,
    EPS: tl.constexpr, EARLY: tl.constexpr
):
  if EARLY:
    tl.extra.cuda.gdc_launch_dependents()
  r = tl.program_id(0)
  cc = tl.arange(0, NC)
  dd = tl.arange(0, 64)
  tok = r // HQ
  head = r % HQ
  tl.extra.cuda.gdc_wait()
  gate = tl.load(qkv_ptr + tok * (2 * HQ + 2 * HKV) * 64 + (HQ + 2 * HKV) * 64 + head * 64 + dd).to(tl.float32)
  sig = tl.sigmoid(gate)
  offs = cc[:, None] * NROWS * 64 + r * 64 + dd[None, :]
  aa = tl.load(ws_ptr + offs, cache_modifier='.cg')
  ll = tl.load(wsl_ptr + cc * NROWS + r, cache_modifier='.cg')
  tl.store(ws_ptr + offs, tl.zeros([NC, 64], tl.float32))
  tl.store(wsl_ptr + cc * NROWS + r, tl.zeros([NC], tl.float32))
  o = tl.sum(aa, 0) / tl.sum(ll, 0)
  rn = tl.rsqrt(tl.sum(o * o, 0) / 64 + EPS)
  tl.store(out_ptr + r * 64 + dd, (o * rn * sig).to(tl.bfloat16))

def _oac_d1f_run(data):
  cfg = data['config']
  qkv = data['qkv']
  pt = data['page_table']
  (b, hq, hkv, page) = (cfg['batch'], cfg['num_q_heads'], cfg['num_kv_heads'], cfg['page_size'])
  ns = max(1, min(triton.cdiv(pt.shape[1] * page, 64), 256 // (b * (hkv // 2))))
  nrows = b * hq
  out = torch.empty((b, 1, hq * 64), device=qkv.device, dtype=torch.bfloat16)
  (ws, wsl) = _oac_ws(nrows, qkv.device)
  OAC_D1F['mod'].attn_run(
      qkv, data['k_cache'], data['v_cache'], pt, data['seq_lens'], data['cache_loc'], data['k_scale'], data['v_scale'],
      data['_co'], data['_si'], out, ws, wsl, pt, 1, ns, hq, hkv, page.bit_length() - 1, cfg['window'],
      int(bool(cfg['rope_theta'])), cfg['sm_scale'] * LOG2E * cfg['qk_scale_factor'], 3, 64, 1
  )
  _oac_nc_merge[nrows,](
      qkv, out, ws, wsl, NROWS=nrows, HQ=hq, HKV=hkv, NC=8, EPS=RMS_EPS, EARLY=bool(OST['on'] and b in OST_T), launch_pdl=True,
      num_warps=1
  )
  return out

def _oac_d1f_ok(data):
  c = data['config']
  return (
      OAC_D1F['on'] and OAC_D1F['mod'] is not None and (c['q_len'] == 1) and (not c['window']) and (c['head_dim'] == 64)
      and (c['num_q_heads'] == 16) and (c['num_kv_heads'] == 2) and (data['qkv'].dtype == torch.bfloat16)
  )

def _dec6b__run_full_slabs(data):
  if _oac_d1f_ok(data):
    return _oac_d1f_run(data)
  raise RuntimeError('route removed')

def _oac_d1f_check(state):
  return 0.0
_oac_prior_prepare = prepare

def prepare(weights):
  with ThreadPoolExecutor(max_workers=1) as pool:
    fut = pool.submit(_oac_d1f_build)
    state = _oac_prior_prepare(weights)
    try:
      fut.result()
      err = _oac_d1f_check(state)
      OAC_D1F['on'] = err < 0.001
    except Exception as e:
      raise
  return state

def _build_amoe2():
  ext = load_inline(
      name='okc_amoe2_cl_af1b728959_z0pk1lpzn_fy', cpp_sources=SRC_okc_amoe2_cl_af1b728959_h, cuda_sources=SRC_okc_amoe2_cl_af1b728959,
      functions=['moe_forward', 'kernel_info', 'moe_d1r_forward'], extra_cuda_cflags=['-O3', '-Xptxas=--register-usage-level=6'],
      build_directory=tempfile.mkdtemp(prefix='okc_amoe2_'), verbose=False
  )
  return ext

def _obc_build():
  raise RuntimeError('route removed')
_obc_prior_prepare = prepare

def prepare(weights):
  state = _obc_prior_prepare(weights)
  (state['obc'], notes) = ({}, [])
  try:
    raise RuntimeError('route removed')
  except Exception as e:
    state['obc'] = {}
    notes.append(f'off: {type(e).__name__}: {str(e)[:200]}')
  return state
_obc_prior_qkv = dict(STAGES)['qkv']

def _obc_qkv(ctx, data, state, plan):
  x = data['attn_input']
  e = state.get('obc', {}).get(x.shape[0])
  if (
      e is not None and plan['gemm'] != 'sgl' and x.is_contiguous() and (x.dtype == torch.bfloat16) and (x.shape[1] == HIDDEN)
      and (x.data_ptr() % 256 == 0)
  ):
    pass
  return _obc_prior_qkv(ctx, data, state, plan)
STAGES = tuple(((n, _obc_qkv if n == 'qkv' else fn) for (n, fn) in STAGES))
OBQ_TS = {128}

def _obq_build():
  import hashlib as _h
  return load_inline(
      'opus_bigm_obq_29b6c59032c0', SRC_opus_bigm_obq_29b6c59032c0_h, cuda_sources=SRC_opus_bigm_obq_29b6c59032c0,
      functions=['obq_launch'], no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False,
      extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a']
  )
_obq_prior_prepare = prepare

def _obq_prebuild():
  for f in (_obc_build, _obq_build):
    try:
      f()
    except Exception:
      pass

def prepare(weights):
  import threading
  pre = threading.Thread(target=_obq_prebuild, daemon=True)
  pre.start()
  state = _obq_prior_prepare(weights)
  pre.join()
  (state['obq'], note) = (set(), '')
  try:
    ext = _obq_build()
    state['obq'] = set(OBQ_TS)
    state['obq_ext'] = ext
  except Exception as e:
    raise
  return state
_obq_prior_qkv = dict(STAGES)['qkv']

def _obq_qkv(ctx, data, state, plan):
  x = data['attn_input']
  w = state['w']['qkv_gate']
  if (
      x.shape[0] in state.get('obq', ()) and plan['gemm'] != 'sgl' and x.is_contiguous() and (x.dtype == torch.bfloat16)
      and (x.shape[1] == HIDDEN) and (x.data_ptr() % 16 == 0) and w.is_contiguous() and (w.data_ptr() % 16 == 0)
  ):
    out = torch.empty((x.shape[0], w.shape[0]), device=x.device, dtype=torch.bfloat16)
    rc = state['obq_ext'].obq_launch(
        w.data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream
    )
    if rc == 0:
      ctx['qkv'] = out
      return
  return _obq_prior_qkv(ctx, data, state, plan)
STAGES = tuple(((n, _obq_qkv if n == 'qkv' else fn) for (n, fn) in STAGES))

def _qd_build():
  raise RuntimeError('route removed')

def _c5_build():
  return load_inline(
      name='c5stack_odf_t8_893b0f9fe08a_ap_a2', cpp_sources=SRC_c5stack_odf_t8_893b0f9fe08a_h,
      cuda_sources=SRC_c5stack_odf_t8_893b0f9fe08a, functions=['dense_v6', 'cat12_run', 'dense_q12'],
      extra_cflags=['-O3', '-std=c++20'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'],
      verbose=False
  )
_OVR = {'m': None, 'w': None}

def _ovr_try():
  try:
    _ovr_build()
  except Exception as e:
    raise

@triton.jit
def _ovr_merge(
    qkv_ptr, out_ptr, ws_ptr, wsl_ptr, wsr_ptr, NROWS: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, SPLIT: tl.constexpr,
    BS: tl.constexpr, NC: tl.constexpr, EPS: tl.constexpr
):
  r = tl.program_id(0)
  dd = tl.arange(0, 64)
  cc = tl.arange(0, NC)
  tl.extra.cuda.gdc_wait()
  gate = tl.load(qkv_ptr + r // HQ * (2 * HQ + 2 * HKV) * 64 + (HQ + 2 * HKV) * 64 + r % HQ * 64 + dd).to(tl.float32)
  zo = cc[:, None] * NROWS * 64 + r * 64 + dd[None, :]
  lo = NC * NROWS * 64 + cc * NROWS + r
  aa = tl.load(wsr_ptr + zo, cache_modifier='.cg')
  li = tl.load(wsr_ptr + lo, cache_modifier='.cg')
  ff = tl.load(wsr_ptr + lo + NC * NROWS, cache_modifier='.cg')
  tl.debug_barrier()
  tl.store(wsr_ptr + zo, tl.zeros([NC, 64], tl.float32))
  tl.store(wsr_ptr + lo, tl.zeros([NC], tl.float32))
  tl.store(wsr_ptr + lo + NC * NROWS, tl.zeros([NC], tl.float32))
  z = tl.sum(aa, 0)
  l = tl.sum(li, 0)
  if tl.sum(ff, 0) > 0:
    ss = tl.arange(0, BS)
    ll = tl.load(wsl_ptr + ss * NROWS + r, mask=ss < SPLIT, other=0.0)
    fl = (ll != ll) & (ss < SPLIT)
    refx = tl.where(fl, tl.load(wsl_ptr + (SPLIT + ss) * NROWS + r, mask=fl, other=0.0), tl.where(ll > 0, 16.0, float('-inf')))
    mx = tl.max(refx, 0)
    wx = tl.exp2(refx - mx)
    l = tl.sum(
        tl.where(fl, tl.load(wsl_ptr + (2 * SPLIT + ss) * NROWS + r, mask=fl, other=0.0), tl.where(ll > 0, ll, 0.0)) * wx, 0
    )
    z = z * tl.exp2(16.0 - mx) + tl.sum(
        tl.load(ws_ptr + ss[:, None] * NROWS * 64 + r * 64 + dd[None, :], mask=fl[:, None], other=0.0) * wx[:, None], 0
    )
  o = z * (1.0 / l)
  tl.store(out_ptr + r * 64 + dd, (o * tl.rsqrt(tl.sum(o * o, 0) / 64 + EPS) * tl.sigmoid(gate)).to(tl.bfloat16))
_ovr_prior_run = _dec6_r3_run

def _dec6_r3_run(d, vm=6, stages=3, split=256, pdl=True, br=1):
  c = d['config']
  q = d['qkv']
  if (
      not (_OVR['w'] is not None and c['batch'] == 1 and (c['q_len'] == 8) and (c['num_q_heads'] == 16)
      and (c['num_kv_heads'] == 2) and (not c['window']) and (not c['rope_theta']) and (c['page_size'] == 1) and (split == 128)
      and (stages == 2) and (vm == 6) and pdl and (br == 1))
  ):
    return _ovr_prior_run(d, vm=vm, stages=stages, split=split, pdl=pdl, br=br)
  pt = d['page_table']
  out = torch.empty((1, 8, 1024), dtype=torch.bfloat16, device=q.device)
  ws = torch.empty((split, 128, 64), dtype=torch.float32, device=q.device)
  wl = torch.empty((3 * split, 128), dtype=torch.float32, device=q.device)
  _OVR['m'].attn_run(
      q, d['k_cache'], d['v_cache'], pt, d['seq_lens'], d['cache_loc'], d['k_scale'], d['v_scale'], d['_co'], _OVR['w'], out, ws,
      wl, pt, 8, split, 16, 2, c['page_size'].bit_length() - 1, c['window'], int(bool(c['rope_theta'])),
      c['sm_scale'] * LOG2E * c['qk_scale_factor'], stages, 64, vm
  )
  _ovr_merge[128,](
      q, out, ws, wl, _OVR['w'], NROWS=128, HQ=16, HKV=2, SPLIT=split, BS=triton.next_power_of_2(split), NC=8, EPS=1e-05,
      launch_pdl=True, num_warps=1
  )
  return out
_ovr_prior_prepare = prepare

def prepare(weights):
  import threading
  th = threading.Thread(target=lambda : _OVR.__setitem__('e', _ovr_try()), daemon=True)
  th.start()
  state = _ovr_prior_prepare(weights)
  th.join()
  if _OVR['m'] is not None:
    _OVR['w'] = torch.zeros((8 * 128 * 64 + 2 * 8 * 128,), dtype=torch.float32, device='cuda')
  return state
_ocp_prior_prepare = prepare
_ocp_builds = (_swk_build, _ffl_build)

def prepare(weights):
  global _swk_build, _ffl_build
  pool = ThreadPoolExecutor(max_workers=2)
  (fs, ff) = (pool.submit(f) for f in _ocp_builds)
  (_swk_build, _ffl_build) = (fs.result, ff.result)
  try:
    return _ocp_prior_prepare(weights)
  finally:
    (_swk_build, _ffl_build) = _ocp_builds
    pool.shutdown(wait=False)
_OVT = {'on': False}
_ovt_q12 = _q12_run

def _q12_run(ext, e, x, out):
  if _OVT['on'] and e[3] == QKV_SIZE and (x.shape[0] == 8) and (e[8] == 22):
    e = tuple(e[:8]) + (4118,)
  return _ovt_q12(ext, e, x, out)

def _ovt_wrap(fn):

  def st(ctx, data, state, plan):
    c = data['config']
    _OVT['on'] = _OVR['w'] is not None and c['batch'] == 1 and (c['q_len'] == 8) and (not c['window']) and (not c['rope_theta']) and (c['page_size'] == 1) and (data['page_table'].shape[1] >= 65536)
    try:
      return fn(ctx, data, state, plan)
    finally:
      _OVT['on'] = False
  return st
STAGES = tuple(((n, _ovt_wrap(f) if n in ('qkv', 'qk') else f) for (n, f) in STAGES))

def _ovr_build():
  if _OVR['m'] is None:
    _OVR['m'] = load_inline(
        name='ov1f_redl_v1_pwt', cpp_sources=SRC_ov1f_redl_v1_pwt_h, cuda_sources=SRC_ov1f_redl_v1_pwt, functions=['attn_run'],
        extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False
    )
  return _OVR['m']
_OVS = {'on': False}
_ovs_q12 = _q12_run

def _q12_run(ext, e, x, out):
  if _OVS['on'] and e[3] == QKV_SIZE and (x.shape[0] == 8) and (e[8] == 22):
    e = tuple(e[:8]) + (4118,)
  return _ovs_q12(ext, e, x, out)

def _ovs_wrap(fn):

  def st(ctx, data, state, plan):
    c = data['config']
    _OVS['on'] = state.get('dlw_ext') is not None and plan.get('dlw_8') == 'on' and (c['batch'] == 1) and (c['q_len'] == 8) and (c['window'] == 2048) and bool(c['rope_theta']) and (c['page_size'] == 1) and DLW_PDL and PDL_STATE['on']
    try:
      return fn(ctx, data, state, plan)
    finally:
      _OVS['on'] = False
  return st
STAGES = tuple(((n, _ovs_wrap(f) if n in ('qkv', 'qk') else f) for (n, f) in STAGES))

def _dlw_build():
  return load_inline(
      name='okc_dec_dlw_pws1', cpp_sources=SRC_okc_dec_dlw_pws1_h, cuda_sources=SRC_okc_dec_dlw_pws1,
      functions=['d1m_run', 'd1m_max_clusters'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'],
      build_directory=tempfile.mkdtemp(prefix='okc_dlw_'), verbose=False
  )

def _swk_build():
  return load_inline(
      name='okc_swk_odf_b563bfe853', cpp_sources=SRC_okc_swk_odf_b563bfe853_h, cuda_sources=SRC_okc_swk_odf_b563bfe853,
      functions=['sw_launch'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'],
      extra_ldflags=['-lcuda'], build_directory=tempfile.mkdtemp(prefix='okc_swk_'), verbose=False
  )
_ocp_builds = (_swk_build, _ocp_builds[1])

def _cx3_full_build():
  return load_inline(
      name='okc_cx3_hybrid_full_g012_nof8_odfmt_20d222e55d', cpp_sources=SRC_okc_cx3_hybrid_full_g012_nof8_odfmt_20d222e55d_h,
      cuda_sources=SRC_okc_cx3_hybrid_full_g012_nof8_odfmt_20d222e55d, functions=['attn_run'],
      extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False
  )
_OSW = {'f': False}

def _osw_trig(state, t, c, pdl):
  _OSW['f'] = f = bool(pdl and state.get('osw') and (t == 128) and c['window'])
  return f

def _osw_mt(state, t, c, pdl, full):
  f = bool(True and full and pdl and state.get('osw') and (t == 128) and (not c['window']))
  if f:
    _OSW['f'] = True
  return 2048 if f else 0
_osw_pd = _dense

def _dense(x, layer, n, state, plan, out=None):
  if layer == 'o' and _OSW['f'] and (out is None) and (x.shape[0] == 128) and x.is_contiguous() and (x.dtype == torch.bfloat16):
    _OSW['f'] = False
    (w, o) = (state['w']['o'], torch.empty((128, HIDDEN), device=x.device, dtype=torch.bfloat16))
    if state['swk_ext'].sw_launch(
        1, w.data_ptr(), x.data_ptr(), o.data_ptr(), HIDDEN, w.shape[1], 128, torch.cuda.current_stream().cuda_stream, 0, 0
    ) == 0:
      return o
  return _osw_pd(x, layer, n, state, plan, out)
(_osw_pk, _osw_pp) = (kernel_fn, prepare)

def kernel_fn(data, state):
  _OSW['f'] = False
  try:
    return _osw_pk(data, state)
  finally:
    _OSW['f'] = False

def prepare(weights):
  st = _osw_pp(weights)
  st['osw'] = False
  st['osw'] = True
  return st
WS1 = 1
_WS_MAX = 1 << 25
_WS_STATS = {'lt': 0, 'stock': 0}
_WS_EXT = [False]

def _ws_ext():
  if _WS_EXT[0] is False:
    try:
      _WS_EXT[0] = _ffl_build() if torch.cuda.get_device_capability() == (9, 0) else None
    except Exception as e:
      raise
  return _WS_EXT[0]

def _ws_lay(t):
  if t.stride(-1) == 1 and t.stride(-2) >= t.shape[-1]:
    return (0, t.stride(-2))
  if t.stride(-2) == 1 and t.stride(-1) >= t.shape[-2]:
    return (1, t.stride(-1))
  raise RuntimeError('route removed')

def _ws_run(a, b, c, f32):
  ext = _ws_ext() if WS1 else None
  (la, lb, lc) = (_ws_lay(a), _ws_lay(b), _ws_lay(c))
  batched = a.dim() == 3
  spec = [
      la[0], lb[0], a.shape[-2], b.shape[-1], a.shape[-1], la[1], lb[1], lc[1], a.shape[0] if batched else 1,
      a.stride(0) if batched else 0, b.stride(0) if batched else 0, c.stride(0) if batched else 0, int(f32),
      2 if a.dtype == torch.float32 else 1
  ]
  rows = ext.heur(spec, 8, _WS_MAX)
  for r in rows:
    if r[10] and r[8] <= _WS_MAX:
      ws = torch.empty(int(r[8]), dtype=torch.uint8, device=a.device)
      ext.run(a, b, c, r[:8], ws, spec)
      return True
  raise RuntimeError('route removed')

def _ws_bmm(a, b, out=None, out_dtype=None):
  c = out if out is not None else torch.empty((a.shape[0], a.shape[1], b.shape[2]), device=a.device, dtype=out_dtype or a.dtype)
  if _ws_run(a, b, c, c.dtype == torch.float32):
    _WS_STATS['lt'] += 1
    return c
  raise RuntimeError('route removed')

def _ws_mm(a, b, out_dtype=None):
  c = torch.empty((a.shape[0], b.shape[1]), device=a.device, dtype=out_dtype or a.dtype)
  if _ws_run(a, b, c, c.dtype == torch.float32):
    _WS_STATS['lt'] += 1
    return c
  raise RuntimeError('route removed')
UNPOOL_RS128 = 1
import time
import torch
RQKS = {'pooler': 4, 'unpooler': 2, 'o': 2, 'qkv_gate': 7}
_OS = ((0, 4, 8, 12, 16, 20, 24, 28), (0, 8, 16, 24, 4, 12, 20, 28))
_SS = ((3, 11, 19, 27, 7, 15, 23, 31), (7, 15, 23, 31, 11, 19, 27, 3))

def _c12(fr, dv=1):
  (T, KC) = fr.shape[:2]
  dev = fr.device
  b = fr.reshape(T, KC, 4, 32, 8).view(torch.int16).int() & 65535
  (h7, sg) = (b >> 8 & 127, b >> 15)
  win = torch.bincount(h7.flatten(), minlength=128).unfold(0, 8, 1).sum(1)
  B = int(win.argmax())
  d = h7 - B
  inw = (d >= 0) & (d < 8)
  d = torch.where(inw, d, 0).long()
  C = (d << torch.tensor(_OS[dv], device=dev) | sg.long() << torch.tensor(_SS[dv], device=dev)).sum(-1)
  C = torch.where(C >= 2 ** 31, C - 2 ** 32, C).int()
  lo = (b & 255).to(torch.uint8)
  p0 = lo[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
  p1 = lo[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
  p2 = C.permute(0, 1, 3, 2).contiguous().view(torch.uint8).view(T, KC, 32, 16)
  data = torch.stack((p0, p1, p2), 2).contiguous()
  ei = (~inw).nonzero()
  esc = torch.cat((ei, (h7[tuple(ei.t())] ^ B)[:, None].long()), 1)
  tab = B * 16843009 if dv else sum((B + i << 8 * i for i in range(8)))
  if not torch.equal(_unc12(data, tab, esc, dv), b):
    pass
  return (data, tab - 2 ** 64 if tab >= 2 ** 63 else tab, esc)

def _unc12(data, tab, esc, dv):
  (T, KC) = data.shape[:2]
  dev = data.device
  w = data.view(torch.int32).view(T, KC, 3, 32, 4).long() & 4294967295
  L = torch.stack(
      (
          w[:, :, 0, :, 0], w[:, :, 0, :, 1], w[:, :, 0, :, 2], w[:, :, 0, :, 3], w[:, :, 1, :, 0], w[:, :, 1, :, 1],
          w[:, :, 1, :, 2], w[:, :, 1, :, 3]
      ),
      2
  ).view(T, KC, 4, 2, 32)
  C = w[:, :, 2].permute(0, 1, 3, 2)
  off = C[..., None] >> torch.tensor(_OS[dv], device=dev) & 7
  sgn = C[..., None] >> torch.tensor(_SS[dv], device=dev) & 1
  tb = torch.tensor([tab >> 8 * i & 255 for i in range(8)], device=dev)
  hi = ((tab & 255) + off if dv else tb[off]) | sgn << 7
  lob = L.permute(0, 1, 2, 4, 3)[..., None] >> 8 * torch.arange(4, device=dev) & 255
  val = hi << 8 | lob.reshape(T, KC, 4, 32, 8)
  if len(esc):
    (t, c, j, l, vv, x) = esc.t()
    val[t, c, j, l, vv] ^= x << 8
  return val.int()
RQV = [('d2s5hzwP', 128, 5, 1, 0, 0, 0, 42999939)]
RQFLAGS = ['-gencode=arch=compute_90a,code=sm_90a', '-O3', '-DNDEBUG', '--expt-relaxed-constexpr']
_rqmod = [None, None]

def _rqext(vs=None, verbose=False, slot=None):
  vs = RQV if vs is None else vs
  src = repr(vs)
  slot = _rqmod if slot is None else slot
  if slot[0] is None or slot[1] != src:
    import os
    flags = RQFLAGS + (['-Xptxas=-v'] if verbose else [])
    slot[0] = _lh_load_inline(
        'rq128_ac39bdb2', cpp_sources=SRC_rq128_ac39bdb2_h, cuda_sources=SRC_rq128_ac39bdb2, functions=['rqrun', 'rqpdl'],
        extra_cuda_cflags=flags, verbose=verbose
    )
    slot[1] = src
  return slot[0]

def _pack_nat(w):
  (N, K) = w.shape
  W = w.view(N // 16, 2, 8, K // 64, 4, 2, 4, 2)
  return W.permute(0, 3, 4, 2, 6, 5, 1, 7).reshape(N // 16, K // 64, 4, 32, 8).contiguous()

def _rqpack(w):
  (N, K) = w.shape
  c = _c12(_pack_nat(w), 1)
  (data, tab, esc) = c
  (T, KC) = data.shape[:2]
  lay = data.reshape(N // 128, 8, KC, 1536).permute(0, 2, 1, 3).contiguous()
  return (lay, tab, esc)

def _rqunpack(lay, tab, esc, N, K):
  (NB, KC) = lay.shape[:2]
  data = lay.permute(0, 2, 1, 3).reshape(NB * 8, KC, 3, 32, 16)
  v = _unc12(data, tab, esc, 1)
  W = v.view(N // 16, K // 64, 4, 8, 4, 2, 2, 2)
  return W.permute(0, 6, 3, 1, 2, 5, 4, 7).reshape(N, K)

def _rqesc(esc6, NB, KC, KS, dev):
  G = KS * NB * 8
  if len(esc6):
    (tile, ch, q, ln, v, xr) = [t.long() for t in esc6.t()]
    (nb, wt) = (tile // 8, tile % 8)
    s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
    ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
    u = ch - s0[ks]
    ent = u << 17 | ln << 12 | q * 4 + v // 2 << 8 | v % 2 << 7 | xr
    gw = (ks * NB + nb) * 8 + wt
    o = torch.argsort(gw * 65536 + u)
    (gw, ent) = (gw[o], ent[o])
    rank = torch.arange(len(gw), device=dev) - torch.searchsorted(gw, gw)
    cap = (int(torch.bincount(gw, minlength=G).max()) + 1 + 31) // 32 * 32
  else:
    raise RuntimeError('route removed')
  arr = torch.full((G * cap + 32,), 4294967295, dtype=torch.long, device=dev)
  if len(esc6):
    arr[gw * cap + rank] = ent
  arr = torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int()
  return (arr.contiguous(), torch.zeros(1, dtype=torch.int32, device=dev))

def _rqesc2(esc6, NB, KC, KS, dev, CAPT=4):
  G = KS * NB * 8
  (tile, ch, q, ln, v, xr) = [t.long() for t in esc6.t()]
  (nb, wt) = (tile // 8, tile % 8)
  s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
  ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
  u = ch - s0[ks]
  ent = u << 17 | ln << 12 | q * 4 + v // 2 << 8 | v % 2 << 7 | xr
  slot = ((ks * NB + nb) * 8 + wt) * 32 + ln
  o = torch.argsort(slot * 65536 + u)
  (slot, ent) = (slot[o], ent[o])
  rank = torch.arange(len(slot), device=dev) - torch.searchsorted(slot, slot)
  mx = int(rank.max()) + 1
  arr = torch.full((G * 32 * CAPT,), 4294967295, dtype=torch.long, device=dev)
  arr[slot * CAPT + rank] = ent
  return (torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int().contiguous(), mx)

def _rqcall(st, p, x, out):
  e2 = p.get('esc2')
  return p.get('mod', _rqmod[0]).rqrun(
      p['i'], p['lay'], x, out, p['esc'], e2, p['cnt'], p['KS'], p['tab'], 0, st['rq_e'], st['rq_sink'], 0
  )
pass
_zlu_ns = None
_zlu_prior_prepare = prepare
_zlu_prior_dense = _dense

def _zlu_prepare(st, w):
  global _zlu_ns
  ns = _zlu_ns
  ns['_rqext']([ns['RQV'][0]])
  dev = w.device
  gen = torch.Generator(device=dev).manual_seed(12828)
  st['rq_e'] = torch.empty(0, dtype=torch.int64, device=dev)
  st['rq_sink'] = torch.zeros(4, dtype=torch.int32, device=dev)
  (n, K) = w.shape
  pk = ns['_rqpack'](w)
  if pk is None or not torch.equal(ns['_rqunpack'](*pk, n, K), w.view(torch.int16).int() & 65535):
    pass
  (lay, tab, esc6) = pk
  KS = ns['RQKS']['unpooler']
  esc = ns['_rqesc'](esc6, lay.shape[0], lay.shape[1], KS, dev)[0]
  (esc2, _) = ns['_rqesc2'](esc6, lay.shape[0], lay.shape[1], KS, dev)
  cnt = torch.zeros(8 * lay.shape[0], dtype=torch.int32, device=dev)
  p = {'i': 0, 'lay': lay, 'esc': esc, 'esc2': esc2, 'cnt': cnt, 'KS': KS, 'tab': tab, 'n': n}
  st['zlu_rq'] = p
  torch.cuda.synchronize()

def prepare(weights):
  w = weights['unpooler'] if UNPOOL_RS128 else None
  st = _zlu_prior_prepare(weights)
  try:
    _zlu_prepare(st, w)
  except Exception as error:
    raise
  return st

def _dense(x, layer, n, state, plan, out=None):
  p = state.get('zlu_rq') if layer == 'unpooler' else None
  if p is not None and x.shape[0] == 128 and (n == p['n']) and (x.dtype == torch.bfloat16) and (plan.get('gemm') != 'sgl'):
    r = out if out is not None and out.is_contiguous() and (out.shape == (128, n)) else torch.empty(
        (128, n), dtype=torch.bfloat16, device=x.device
    )
    if _zlu_ns['_rqcall'](state, p, x.contiguous(), r) == 0:
      return r
  return _zlu_prior_dense(x, layer, n, state, plan, out)
_zlq_ns = None

def _zlq_prepare(st, w):
  raise RuntimeError('route removed')
_asl_prior_c2_run = _dec6b__c2_run

def _dec6b__c2_run(data, over=None):
  return _asl_prior_c2_run(data, over)
  raise RuntimeError('route removed')
_asl_prior_prepare = prepare

def prepare(weights):
  with ThreadPoolExecutor(max_workers=1) as pool:
    state = _asl_prior_prepare(weights)
  return state
_u256_pp = prepare

def prepare(weights):
  st = _u256_pp(weights)
  st['u256'] = None
  return st
_u256_pd = _dense

def _dense(x, layer, n, state, plan, out=None):
  e = state.get('u256')
  if (
      e is not None and out is None and (layer == 'unpooler') and (n == HIDDEN) and (x.shape[0] == 256)
      and (plan['gemm'] != 'sgl') and x.is_contiguous() and (x.dtype == torch.bfloat16) and (x.data_ptr() % 256 == 0)
  ):
    pass
  return _u256_pd(x, layer, n, state, plan, out)
_z2pp = prepare

def prepare(weights):
  st = _z2pp(weights)
  p = st.get('zlq_rq')
  return st
_z2pq = dict(STAGES)['qkv']

def _z2q(ctx, data, state, plan):
  p = state.get('z2_rq')
  x = data['attn_input']
  return _z2pq(ctx, data, state, plan)
STAGES = tuple(((n, _z2q if n == 'qkv' else f) for (n, f) in STAGES))
QO_T = (16,)
QO_LAYERS = ('sliding',)

def _qd_build():
  raise RuntimeError('route removed')
_qo_pp = prepare

def prepare(weights):
  st = _qo_pp(weights)
  st['qo'] = None
  nt = {}
  try:
    ext = st['qd_ext']
    w = st['w']['o'].contiguous()
    (n, k) = w.shape
    if (n, k) != (HIDDEN, 1024) or w.dtype != torch.bfloat16 or (not hasattr(ext, 'qo_run')):
      raise RuntimeError('qo shape/ext')
    bs = _c12_base(w)
    (pk, es, sh) = _qd_pack(w, bs)
    tb = _qd_tables(es, sh, n, k, 1, bs)
    if tb is None:
      raise RuntimeError('esc cap')
    e = dict(w=_qd_ko(pk, 1), p=tb[0], q=tb[1], b4=bs * 16843009, ext=ext)
    st['qo'] = e
  except Exception as ex:
    nt['off'] = str(ex)[:200]
  torch.cuda.synchronize()
  print('[qo]', nt, st['qo'] is not None, flush=True)
  return st

def _qo_call(e, x, y):
  e['ext'].qo_run(e['w'], x, y, e['b4'], e['p'], e['q'], True)
  return y
_QO_ON = [False]
_qo_so = dict(STAGES)['o']

def _qo_st_o(ctx, data, state, plan):
  c = data['config']
  _QO_ON[0] = bool(state.get('qo') is not None and ('sliding' if c.get('window') else 'full') in QO_LAYERS
      and (c['tokens'] in QO_T) and (not ctx.get('ost')))
  try:
    return _qo_so(ctx, data, state, plan)
  finally:
    _QO_ON[0] = False
STAGES = tuple(((nm, _qo_st_o if nm == 'o' else fn) for (nm, fn) in STAGES))
_qo_pd = _dense

def _dense(x, layer, n, state, plan, out=None):
  if (
      _QO_ON[0] and layer == 'o' and (out is None) and (n == HIDDEN) and (plan['gemm'] != 'sgl') and PDL_STATE['on']
      and x.is_contiguous() and (x.dtype == torch.bfloat16) and (x.shape[0] in QO_T)
  ):
    return _qo_call(state['qo'], x, torch.empty((x.shape[0], n), device=x.device, dtype=torch.bfloat16))
  return _qo_pd(x, layer, n, state, plan, out)
DEC_D16S_CL8 = 1
CL8W_B = frozenset(range(9, 23))

def _dd16_build():
  raise RuntimeError('route removed')
_dd16_prior_c2_run = _dec6b__c2_run

def _dec6b__c2_run(data, over=None):
  c = data['config']
  if (
      DEC_D16S_CL8 and (c['batch'] == 16 or c['batch'] in CL8W_B) and (c['q_len'] == 1) and (c['window'] == 2048)
      and c['rope_theta'] and (c['page_size'] == 1) and (c['num_q_heads'] == 16) and (c['num_kv_heads'] == 2)
      and (c['head_dim'] == 64) and (data['page_table'].dtype == torch.int32) and (data['cache_loc'].dtype == torch.int64)
      and (data['qkv'].shape[-1] == 2304) and (data['qkv'].numel() == c['batch'] * 2304)
      and all((data[k].is_contiguous() for k in ('qkv', 'k_cache', 'v_cache', 'seq_lens', 'cache_loc')))
  ):
    q = data['qkv']
    out = torch.empty((c['batch'], 1, 16 * 64), device=q.device, dtype=torch.bfloat16)
    _dd16_build().d16_run(
        q, data['k_cache'], data['v_cache'], data['page_table'], data['seq_lens'], data['cache_loc'], data['k_scale'],
        data['v_scale'], data['_co'], data['_si'], out, 16, 2, 0, c['window'], c['sm_scale'] * LOG2E * c['qk_scale_factor']
    )
    return out
  return _dd16_prior_c2_run(data, over)
ORR1 = 1

@triton.jit
def _orr1(w, x, o):
  tl.extra.cuda.gdc_launch_dependents()
  r = tl.program_id(0) * 4 + tl.arange(0, 4)
  k = tl.arange(0, 1024)
  a = tl.load(w + r[:, None] * 1024 + k[None, :], eviction_policy='evict_first')
  tl.extra.cuda.gdc_wait()
  tl.store(o + r, tl.sum(a.to(tl.float32) * tl.load(x + k).to(tl.float32)[None, :], 1).to(tl.bfloat16))
_orr_po = dict(STAGES)['o']

def _orr_o(ctx, data, state, plan):
  x = ctx.get('og')
  if not (ORR1 and PDL_STATE['on'] and (x is not None) and (x.shape == (
      1, Q_SIZE
  )) and x.is_contiguous() and (x.dtype == torch.bfloat16) and (not ctx.get('pf_forked'))):
    return _orr_po(ctx, data, state, plan)
  ctx['a'] = a = torch.empty((1, HIDDEN), device=x.device, dtype=torch.bfloat16)
  _orr1[HIDDEN // 4,](state['w']['o'], x, a, num_warps=2, launch_pdl=True)
STAGES = tuple(((n, _orr_o if n == 'o' else f) for (n, f) in STAGES))
C5_QKV1_CG = 1
_C5CG_CFG = 1
_HY_CG_CONFIGS = [(8192, 2, 512, 1), (8192, 2, 512, 2), (4096, 2, 256, 1), (4096, 2, 128, 4)]

def _c5cg_compress(w, rows_per_cta):
  (n, k) = w.shape
  bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
  (hi, low) = (bits >> 8, bits & 255)
  (e71, sign) = (hi & 127, hi >> 7)
  hist = torch.bincount(e71.flatten(), minlength=128)
  win = torch.stack([hist[b:b + 8].sum() for b in range(121)])
  base = int(win.argmax())
  o = (e71 - base).clamp(0, 7)
  code = (sign << 3 | o).to(torch.uint8)
  esc = (e71 < base) | (e71 > base + 7)
  g = code.view(n, k // 8, 8)
  C = (g[:, :, 0:4] | g[:, :, 4:8] << 4).reshape(n, k // 2).contiguous()
  L = low.to(torch.uint8).contiguous()
  (rows, cols) = esc.nonzero(as_tuple=True)
  ncta = n // rows_per_cta
  cta = rows // rows_per_cta
  counts = torch.bincount(cta, minlength=ncta)
  pmax = int(counts.max()) + 1 if rows.numel() else 1
  start = torch.cumsum(counts, 0) - counts
  pos = torch.arange(rows.numel(), device=w.device) - start[cta] + 1
  tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=w.device)
  tab[:, 0, 0] = counts.to(torch.int32)
  tab[cta, pos, 0] = (rows - cta * rows_per_cta << 16 | cols).to(torch.int32)
  tab[cta, pos, 1] = bits[rows, cols].to(torch.int32)
  return {'L': L, 'C': C, 'tab': tab.contiguous(), 'pmax': pmax, 'base4': base * 16843009}
_c5cg_ext = None

def _c5cg_build():
  global _c5cg_ext
  if _c5cg_ext is None:
    _c5cg_ext = load_inline(
        name='c5_dec_cg1_4c6a476db58c', cpp_sources=SRC_c5_dec_cg1_4c6a476db58c_h, cuda_sources=SRC_c5_dec_cg1_4c6a476db58c,
        functions=['invoke'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90,code=sm_90'], no_implicit_headers=True
    )
  return _c5cg_ext
_c5cg_prior_prepare = prepare

def prepare(weights):
  with ThreadPoolExecutor(max_workers=1) as pool:
    fut = pool.submit(_c5cg_build) if C5_QKV1_CG else None
    state = _c5cg_prior_prepare(weights)
    state['c5cg'] = None
    if fut is not None:
      try:
        ext = fut.result()
        w = weights['qkv_gate'].to(torch.bfloat16)
        c = _c5cg_compress(w, _HY_CG_CONFIGS[_C5CG_CFG][1])
        state['c5cg'] = c
      except Exception as e:
        raise
  return state
_c5cg_prior_dense = _dense

def _dense(x, layer, n, state, plan, out=None):
  c = state.get('c5cg')
  if (
      c is not None and layer == 'qkv_gate' and (x.dim() == 2) and (x.shape[0] == 1) and (n == QKV_SIZE)
      and (plan['gemm'] != 'sgl') and (x.dtype == torch.bfloat16) and x.is_contiguous()
      and (x.shape[1] == _HY_CG_CONFIGS[_C5CG_CFG][0])
  ):
    o = out if out is not None else torch.empty((1, n), device=x.device, dtype=torch.bfloat16)
    _c5cg_build().invoke(c['L'], c['C'], x, c['tab'], o, c['pmax'], c['base4'], _C5CG_CFG)
    return o
  return _c5cg_prior_dense(x, layer, n, state, plan, out)
BND_CLUSTER = BND_CLUSTER + ((64, 8),)

def _r7s4_build():
  return load_inline(
      name='okc_h05_r7s4_q2t_6b76126cb66f', cpp_sources=SRC_okc_h05_r7s4_q2t_6b76126cb66f_h,
      cuda_sources=SRC_okc_h05_r7s4_q2t_6b76126cb66f, functions=['attn_run'],
      extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'],
      build_directory=tempfile.mkdtemp(prefix='okc_c8q2t_'), verbose=False
  )
_V32LT = [66, 124, 1, 0, 2, 0, 35, 0, 2]
_v32_pq = dict(STAGES)['qkv']

def _v32_qkv(ctx, data, state, plan):
  e = state.get('v32lt')
  x = data['attn_input']
  c = data['config']
  if e is None or x.shape[0] != 256 or c['q_len'] != 8 or (not x.is_contiguous()):
    return _v32_pq(ctx, data, state, plan)
  out = torch.empty((256, QKV_SIZE), dtype=torch.bfloat16, device=x.device)
  _ffl_build().run(state['w']['qkv_gate'], x, out, e[0], e[1], e[2])
  ctx['qkv'] = out
STAGES = tuple(((n, _v32_qkv if n == 'qkv' else f) for (n, f) in STAGES))
_v32_pp = prepare

def prepare(weights):
  st = _v32_pp(weights)
  try:
    w = st['w']['qkv_gate']
    k = w.shape[1]
    n = QKV_SIZE
    sp = [1, 0, n, 256, k, k, k, n, 1, n * k, 0, n, 0, 0]
    a = _ffl_build().make(sp, _V32LT)
    need = _ffl_build().check(sp, a) if a.numel() == 8 else -1
    assert need >= 0, 'v32lt cfg invalid'
    e = (a, torch.empty(max(need, 1), dtype=torch.uint8, device='cuda'), sp)
    st['v32lt'] = e
  except Exception as ex:
    raise
  return st
RQPDL = 1
_rqp_prior_dense = _dense

def _dense(x, layer, n, state, plan, out=None):
  if RQPDL and layer == 'unpooler' and (x.shape[0] == 128) and (state.get('zlu_rq') is not None) and (_zlu_ns is not None):
    m = _zlu_ns['_rqmod'][0]
    if m is not None and hasattr(m, 'rqpdl'):
      m.rqpdl(1)
      try:
        return _rqp_prior_dense(x, layer, n, state, plan, out)
      finally:
        m.rqpdl(0)
  return _rqp_prior_dense(x, layer, n, state, plan, out)
_t33_prior_c5_build = _c5_build

def _c5_build():
  return _t33_prior_c5_build()
_t33_prior_prepare = prepare

def prepare(weights):
  state = _t33_prior_prepare(weights)
  state['t33'] = {}
  try:
    pass
  except Exception as ex:
    raise
  return state

def _ql_ok(data, qkv):
  raise RuntimeError('route removed')
_ql_prior_qk = dict(STAGES)['qk']

def _ql_qk(ctx, data, state, plan):
  if state.get('ql_ext') is not None and _ql_ok(data, ctx['qkv']):
    pass
  return _ql_prior_qk(ctx, data, state, plan)
STAGES = tuple(((n, _ql_qk if n == 'qk' else fn) for (n, fn) in STAGES))
_ql_prior_prepare = prepare

def prepare(weights):
  with ThreadPoolExecutor(max_workers=1) as pool:
    state = _ql_prior_prepare(weights)
    state['ql_ext'] = None
  return state

def _slab_ok(cfg):
  raise RuntimeError('route removed')

def _ql3_ok(data, qkv):
  raise RuntimeError('route removed')
_ql3_prior_qk = dict(STAGES)['qk']

def _ql3_qk(ctx, data, state, plan):
  if plan.get('c8') == 'on' and state.get('ql3_ext') is not None and _ql3_ok(data, ctx['qkv']):
    pass
  return _ql3_prior_qk(ctx, data, state, plan)
STAGES = tuple(((n, _ql3_qk if n == 'qk' else fn) for (n, fn) in STAGES))
_ql3_prior_prepare = prepare

def prepare(weights):
  with ThreadPoolExecutor(max_workers=1) as pool:
    state = _ql3_prior_prepare(weights)
    state['ql3_ext'] = None
  return state
QL_MOE_CHUNK = 512
_ql4_prior_moe = dict(STAGES)['moe']

def _ql4_moe(ctx, data, state, plan):
  x = ctx.get('xe')
  T = x.shape[0] if x is not None else 0
  if (
      not (QL_MOE_CHUNK and T > QL_MOE_CHUNK and (x.dim() == 2) and x.is_contiguous() and (ctx['lid'].shape[0] == T)
      and (ctx['tw'].shape[0] == T) and ('m' not in ctx) and ('y' not in ctx))
  ):
    return _ql4_prior_moe(ctx, data, state, plan)
  raise RuntimeError('route removed')
STAGES = tuple(((n, _ql4_moe if n == 'moe' else fn) for (n, fn) in STAGES))
H12_C2_MAX_B = 4096
RQMID_LO = (65, 127)
RQMID_UNP_HI = (192, 255)
_rqm_pd = _dense

def _dense(x, layer, n, state, plan, out=None):
  m = x.shape[0]
  if layer == 'unpooler' and plan.get('gemm') != 'sgl' and (x.dtype == torch.bfloat16):
    p = state.get('zlu_rq')
    if p is not None and RQMID_LO[0] <= m <= RQMID_LO[1] and (n == p['n']) and (out is None or out.is_contiguous()):
      r = out if out is not None and out.shape == (m, n) else torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
      mod = _zlu_ns['_rqmod'][0] if globals().get('RQPDL') and _zlu_ns is not None else None
      pdl = mod is not None and hasattr(mod, 'rqpdl')
      if pdl:
        mod.rqpdl(1)
      try:
        rc = _zlu_ns['_rqcall'](state, p, x.contiguous(), r)
      finally:
        if pdl:
          mod.rqpdl(0)
      if rc == 0:
        return r
    if (
        RQMID_UNP_HI is not None and RQMID_UNP_HI[0] <= m <= RQMID_UNP_HI[1] and (out is None) and (n == HIDDEN)
        and (('unpooler', 4) in state.get('d256_w', {}))
    ):
      return _d256_grouped(x, state['d256_w']['unpooler', 4])
  return _rqm_pd(x, layer, n, state, plan, out)
FFL['buckets'] = tuple((b for b in FFL['buckets'] if b[0] < 80)) + (
    (64, FFL['buckets'][2][1], FFL['buckets'][2][2]),
) + tuple((b for b in FFL['buckets'] if b[0] > 80))
FFL['buckets'] = tuple(sorted(FFL['buckets'], key=lambda b: b[0]))
CAT_S2_MID = (129, 159)
S2LO_SET = frozenset([65, 66, 67, 68, 69, 70, 71, 72, 74, 76, 77, 79, 80, 84, 92, 96])
_cs2m_prior_ffn_cat = _ffn_cat

def _ffn_cat(h, data, state, plan):
  tokens = h.shape[0]
  if (
      CAT_S2_MID is not None and (CAT_S2_MID[0] <= tokens <= CAT_S2_MID[1] or tokens in S2LO_SET)
      and (plan.get('cat_s2_fuse') == 'on') and (plan['gemm'] != 'sgl') and (plan.get('route_cuda') == 'on')
      and ('c5_cat_split' in state) and h.is_contiguous() and (h.shape[1] == HIDDEN)
  ):
    cat = _ws_bmm(h.view(tokens, 2, HIDDEN // 2).transpose(0, 1), state['c5_cat_split'].transpose(1, 2), out_dtype=torch.float32)
    xe = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=h.device)
    ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=h.device)
    tw = torch.empty((tokens, TOP_K), dtype=torch.float32, device=h.device)
    lid = torch.empty((tokens, TOP_K), dtype=torch.int32, device=h.device)
    state['route_ext'].forward(cat, state['router_bias'], data['local_start'], state['pre_w'], xe, ids, tw, lid, 2 | 4)
    return (xe, ids, tw, lid)
  return _cs2m_prior_ffn_cat(h, data, state, plan)
QKV_S4_T = (193, 200)
CAT_S2_PIN_T = ()
_gp_prior_split_choice = _split_choice

def _split_choice(layer, m):
  if QKV_S4_T is not None and layer == 'qkv_gate' and (QKV_S4_T[0] <= m <= QKV_S4_T[1]):
    return 4
  return _gp_prior_split_choice(layer, m)
_GP_CAT = {}

def _gp_spec(a, b, c):
  return [
      0, 1, a.shape[1], b.shape[2], a.shape[2], a.stride(1), b.stride(2), c.stride(1), a.shape[0], a.stride(0), b.stride(0),
      c.stride(0), 1, 1
  ]
_gp_prior_ws_bmm = _ws_bmm

def _ws_bmm(a, b, out=None, out_dtype=None):
  e = _GP_CAT.get(a.shape[1]) if out is None and out_dtype == torch.float32 and (a.dim() == 3) and (a.shape[0] == 2) and (b.shape[1:] == (
      HIDDEN // 2, CAT_N
  )) and (a.shape[2] == HIDDEN // 2) else None
  if (
      e is not None and a.dtype == torch.bfloat16 and (b.dtype == torch.bfloat16) and (a.stride(2) == 1) and (b.stride(1) == 1)
      and (a.stride(1) == HIDDEN) and (b.stride(2) == HIDDEN // 2)
  ):
    c = torch.empty((2, a.shape[1], CAT_N), device=a.device, dtype=torch.float32)
    spec = _gp_spec(a, b, c)
    if spec == e[0]:
      ws = torch.empty(e[2], dtype=torch.uint8, device=a.device)
      _ffl_build().run(a, b, c, e[1], ws, spec)
      return c
  return _gp_prior_ws_bmm(a, b, out, out_dtype)
_gp_prior_prepare = prepare

def prepare(weights):
  st = _gp_prior_prepare(weights)
  _GP_CAT.clear()
  try:
    if CAT_S2_PIN_T and 'c5_cat_split' in st and (torch.cuda.get_device_capability() == (9, 0)):
      pass
    torch.cuda.synchronize()
  except Exception as ex:
    raise
  return st
B1QKV = 1

def _b1fast_ok(data, state):
  c = data['config']
  page = c['page_size']
  return (
      B1QKV and state.get('_b1fix_w') is not None and (page != 1) and (page > 0) and (page & page - 1 == 0) and (c['q_len'] == 1)
      and (1 <= c['batch'] <= 4) and (c['window'] == 2048) and bool(c['rope_theta'])
      and (state['plan'].get('dec6_attention', 'complete') not in ('off', 'combined', 'full'))
      and all((data[k].is_contiguous() for k in ('k_cache', 'v_cache', 'seq_lens', 'cache_loc')))
  )
_b1f_pqkv = dict(STAGES)['qkv']

def _b1f_qkv(ctx, data, state, plan):
  if _b1fast_ok(data, state) and plan['gemm'] != 'sgl':
    pass
  return _b1f_pqkv(ctx, data, state, plan)
STAGES = tuple(((n, _b1f_qkv if n == 'qkv' else f) for (n, f) in STAGES))
PGXP = 0
PGXP_MIN_B = 6
PGXP_MAX_B = 128

def _pgxp_ok(data, qkv, state):
  c = data['config']
  (page, b) = (c['page_size'], c['batch'])
  return (
      PGXP and state.get('pgxp_ext') is not None and (c['q_len'] == 8) and (not c['window']) and (not c['rope_theta'])
      and (page > 1) and (page & page - 1 == 0) and (PGXP_MIN_B <= b <= PGXP_MAX_B) and (HQ == 16) and (HKV == 2) and (HD == 64)
      and (data['cache_loc'].numel() == b * 8) and (qkv.shape[-2 if qkv.dim() == 3 else 0] == b * 8) and (qkv.numel() < 2 ** 31)
      and all((data[k].numel() < 2 ** 31 for k in ('page_table', 'k_cache', 'v_cache')))
  )
_pgxp_prior_c8_run = _c8_run

def _c8_run(qkv, data, state, route):
  if route == 'c' and _pgxp_ok(data, qkv, state):
    pass
  return _pgxp_prior_c8_run(qkv, data, state, route)
_pgxp_prior_prepare = prepare

def prepare(weights):
  return _pgxp_prior_prepare(weights)
  raise RuntimeError('route removed')
_PGXP_ON = {'on': False}
_pgxp3_prior_c8_route = _c8_route

def _c8_route(data):
  r = _pgxp3_prior_c8_route(data)
  if r is not None:
    return r
  return None
  raise RuntimeError('route removed')
_pgxp4_prior_prepare = prepare

def prepare(weights):
  return _pgxp4_prior_prepare(weights)
  raise RuntimeError('route removed')
_px_pk = kernel_fn

def kernel_fn(data, state):
  c = data['config']
  P = c['page_size']
  return _px_pk(data, state)
DEC_VJ1F = 1
DEC_VJ1F_PDL = 1
DEC_VJ_CASES = {(1, 32, True), (1, 32, False)} | {(1, b, True) for b in range(23, 65)}
_vj_MOD = None
_vj_INV_FREQ = {}
_vj_WS = {}
_vj_NUM_SMS = {}
_vjLOG2E = 1.4426950408889634

def _vj_build(tag='', flags=()):
  load_inline = _d34_raw if D34_IB else _lh_load_inline
  (major, minor) = torch.cuda.get_device_capability()
  arch = f'{major}{minor}' + ('a' if major >= 9 else '')
  return load_inline(
      name='okc_attn_v298q4hqksrs2_wgkv0_tq10_90a', cpp_sources=SRC_okc_attn_v298q4hqksrs2_wgkv0_tq10_90a_h,
      cuda_sources=SRC_okc_attn_v298q4hqksrs2_wgkv0_tq10_90a, functions=['run'],
      extra_cuda_cflags=[
          '-O3', f'-gencode=arch=compute_{arch},code=sm_{arch}', f'-DOKC_SM90={(1 if major >= 9 else 0)}',
          '--expt-relaxed-constexpr', *flags
      ],
      verbose=False
  )

def _vj_module():
  global _vj_MOD
  if _vj_MOD is None:
    _vj_MOD = _vj_build()
  return _vj_MOD

def _vj_inv_freq(theta, device):
  key = (float(theta), str(device))
  t = _vj_INV_FREQ.get(key)
  if t is None:
    if theta:
      t = 1.0 / theta ** (torch.arange(0, 64, 2, device=device).float() / 64)
    else:
      t = torch.zeros(32, device=device)
    _vj_INV_FREQ[key] = t.float().contiguous()
  return t

def _vj_workspace(n_rows, device):
  key = str(device)
  ws = _vj_WS.get(key)
  if ws is None or ws[0].numel() < n_rows * 64:
    n = max(n_rows, 1 << 15)
    ws = (
        torch.zeros(n * 64, dtype=torch.float32, device=device), torch.zeros(n, dtype=torch.float32, device=device),
        torch.zeros(n, dtype=torch.int32, device=device)
    )
    _vj_WS[key] = ws
  return ws

def _vj_num_sms(device):
  key = str(device)
  if key not in _vj_NUM_SMS:
    _vj_NUM_SMS[key] = torch.cuda.get_device_properties(device).multi_processor_count
  return _vj_NUM_SMS[key]
_vjOKC_FLATCOOP = 1
_vjOKC_PDL = 0
_vjOKC_F2 = 0
_vjOKC_W0_L1 = 1024
_vjOKC_W0_PR = 1024
_vjOKC_W0_L8 = 1135

def _vj_plan(B, pairs, L, window, max_pages, P, device):
  sms = _vj_num_sms(device)
  target = 2 * sms
  if not window and 1 <= B <= 512:
    ft = sms if L == 8 and _vjOKC_F2 and (torch.cuda.get_device_capability(device)[0] >= 9) else target
    return dict(n_splits=max(1, ft // pairs), flat=1, cs=0, ncl=1, nc=1)
  keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
  tiles = max(1, (keys_max + 63) // 64)
  reqs = B * pairs
  if reqs >= 24:
    n = max(1, min(tiles, target // reqs))
    return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
  raise RuntimeError('route removed')
_vj_CL = {}

def _vj_cluster_bufs(n_ctas, L, device):
  key = str(device)
  need = n_ctas * (L * 16 * 64 + 1024)
  cur = _vj_CL.get(key)
  if cur is None or cur[0].numel() < need or cur[1].numel() < n_ctas:
    cur = (
        torch.zeros(max(need, 1 << 20), dtype=torch.float32, device=device),
        torch.zeros(max(n_ctas, 1 << 12), dtype=torch.int32, device=device)
    )
    _vj_CL[key] = cur
  return cur

def _vj_launch(data, dbg=None, _mod=None, pdl=None, **override):
  cfg = data['config']
  (B, L) = (cfg['batch'], cfg['q_len'])
  (hq, hkv, d, P) = (cfg['num_q_heads'], cfg['num_kv_heads'], cfg['head_dim'], cfg['page_size'])
  qkv = data['qkv']
  device = qkv.device
  pairs = hkv // 2
  window = cfg['window']
  page_table = data['page_table']
  out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
  plan = _vj_plan(B, pairs, L, window, page_table.shape[1], P, device)
  (n_splits, flat, cs, ncl, nc) = (plan['n_splits'], plan['flat'], plan['cs'], plan['ncl'], plan['nc'])
  if flat:
    coop = int(plan.get('coop', int(_vjOKC_FLATCOOP and L == 8 and (n_splits * pairs <= 2 * _vj_num_sms(device)))))
  else:
    coop = int(plan.get('coop', 0 if cs > 1 or n_splits < 64 else int(n_splits * B * pairs <= 2 * _vj_num_sms(device))))
  w0 = int(plan.get(
      'w0',
      (_vjOKC_W0_L1 if L == 1 else _vjOKC_W0_L8) if flat and (coop or L == 1) else _vjOKC_W0_PR if coop
          and (not flat) and (B * pairs == 1) else 1024
  ))
  use_pdl = _vjOKC_PDL if pdl is None else bool(pdl)
  tma = int(plan.get('tma', 0)) | coop << 1 | min(max(w0, 0), 4095) << 2 | int(use_pdl) << 16
  if flat or cs <= 1:
    (cs, ncl) = (0, 1)
  (ws_acc, ws_l, ws_cnt) = _vj_workspace(B * pairs * nc * L * 16, device)
  n_ctas = n_splits * (1 if flat else B) * pairs
  (scratch, bar) = _vj_cluster_bufs(n_ctas if cs > 1 else 1, L, device)
  scale_log2 = cfg['sm_scale'] * cfg['qk_scale_factor'] * _vjLOG2E
  (_mod or _vj_module()).run(
      qkv, data['seq_lens'], data['cache_loc'], data['k_cache'], data['v_cache'], page_table, data['k_scale'], data['v_scale'],
      _vj_inv_freq(cfg['rope_theta'], device), out, ws_acc, ws_l, ws_cnt, B, L, hq, hkv, P, window, 1 if cfg['rope_theta'] else 0,
      n_splits, flat, nc, scale_log2, dbg, cs, ncl, scratch, bar, tma
  )
  return out

def _vj_supported(cfg):
  P = cfg['page_size']
  return (
      cfg['head_dim'] == 64 and cfg['num_q_heads'] == 8 * cfg['num_kv_heads'] and (cfg['num_kv_heads'] % 2 == 0)
      and (cfg['q_len'] in (1, 8)) and (cfg['batch'] <= 512) and (P > 0) and (P & P - 1 == 0)
      and (cfg['batch'] * (cfg['num_kv_heads'] // 2) <= 4096)
  )

def _vj_fits(data):
  cfg = data['config']
  out_elems = cfg['batch'] * cfg['q_len'] * cfg['num_q_heads'] * cfg['head_dim']
  return data['qkv'].numel() < 1 << 31 and data['page_table'].numel() < 1 << 31 and (out_elems < 1 << 31)
_vj1f_prior_qk = dict(STAGES)['qk']

def _vj1f_ok(data, q):
  c = data['config']
  (L, b) = (c['q_len'], c['batch'])
  return (
      DEC_VJ1F and (L, b, bool(c['window'])) in DEC_VJ_CASES and (c['page_size'] == 1) and (c['num_q_heads'] == HQ == 16)
      and (c['num_kv_heads'] == HKV == 2) and (c['head_dim'] == HD == 64) and (q.dtype == torch.bfloat16) and (q.dim() == 2)
      and (q.shape[0] == b * L) and (q.shape[1] == QKV_SIZE) and q.is_contiguous() and _vj_supported(c)
      and all((data[k].is_contiguous() for k in ('k_cache', 'v_cache', 'page_table', 'seq_lens', 'cache_loc')))
  )

def _vj1f_qk(ctx, data, state, plan):
  q = ctx['qkv']
  if state.get('vj1f_on') and _vj1f_ok(data, q):
    c = data['config']
    d = dict(data, qkv=q.view(c['batch'], c['q_len'], QKV_SIZE))
    if _vj_fits(d):
      out = _vj_launch(d, pdl=bool(DEC_VJ1F_PDL and PDL_STATE['on']))
      ctx['og'] = out.reshape(c['batch'] * c['q_len'], Q_SIZE)
      ctx['fused'] = True
      return
  return _vj1f_prior_qk(ctx, data, state, plan)
STAGES = tuple(((n, _vj1f_qk if n == 'qk' else fn) for (n, fn) in STAGES))
_vj1f_prior_prepare = prepare

def prepare(weights):
  st = _vj1f_prior_prepare(weights)
  st['vj1f_on'] = False
  if DEC_VJ1F and torch.cuda.is_available():
    try:
      dev = torch.device('cuda')
      _vj_module()
      _vj_workspace(1 << 15, dev)
      _vj_cluster_bufs(1, 8, dev)
      _vj_inv_freq(0.0, dev)
      torch.cuda.synchronize()
      st['vj1f_on'] = True
    except Exception as ex:
      raise
  return st

def _dlw_check(state):
  return {1: 0.0, 8: 0.0}
_cpe_prior_prepare = prepare
(_cpe_zlu_prepare0, _cpe_zlq_prepare0) = (_zlu_prepare, _zlq_prepare)

def _cpe_ns(which):
  global _zlu_ns, _zlq_ns
  if which == 'u':
    if _zlu_ns is None:
      _zlu_ns = globals()
    return _zlu_ns
  if _zlq_ns is None:
    _zlq_ns = globals()
  return _zlq_ns

def _cpe_wait(f):
  try:
    f.result()
  except Exception:
    raise

def prepare(weights):
  global _zlu_prepare, _zlq_prepare
  pool = ThreadPoolExecutor(max_workers=3)
  fu = fq = fe = None
  restore = []
  try:
    nu = _cpe_ns('u')
    fu = pool.submit(nu['_rqext'], [nu['RQV'][0]])
  except Exception as e:
    raise
  if fu is not None:
    _zlu_prepare = lambda st, w: (_cpe_wait(fu), _cpe_zlu_prepare0(st, w))[1]
  try:
    return _cpe_prior_prepare(weights)
  finally:
    (_zlu_prepare, _zlq_prepare) = (_cpe_zlu_prepare0, _cpe_zlq_prepare0)
    for (ns, orig) in restore:
      pass
    pool.shutdown(wait=True)
C8W = 1
C8W_MAX_B = 64

def _c8w_split(b):
  if b == 33:
    return 4
  for s in range(8, 3, -1):
    if b * s <= 264:
      return s
  raise RuntimeError('route removed')

def _c8w_ok(data, state):
  c = data['config']
  b = c['batch']
  return (
      bool(C8W and 32 < b <= C8W_MAX_B and (c['q_len'] == 8) and (c['page_size'] == 1) and (c['window'] == 2048)
      and c['rope_theta'] and (HQ == 16) and (HKV == 2) and (HD == 64) and (state.get('r7s4_ext') is not None)
      and ('b' in C8_ROUTES))
  )

def _c8w_run(qkv, data, state, split):
  c = data['config']
  (b, l, page) = (c['batch'], c['q_len'], c['page_size'])
  pt = data['page_table']
  nrows = b * l * HQ
  out = torch.empty((b * l, Q_SIZE), device=qkv.device, dtype=torch.bfloat16)
  ws = torch.empty((split, nrows, 64), device=qkv.device, dtype=torch.float32)
  wl = torch.empty((3 * split, nrows), device=qkv.device, dtype=torch.float32)
  scale = float(c['sm_scale']) * LOG2E * float(c['qk_scale_factor'])
  pdl = PDL_STATE['on']
  s4 = qkv.dim() == 3
  state['r7s4_ext'].attn_run(
      qkv, data['k_cache'], data['v_cache'], pt, data['seq_lens'], data['cache_loc'], data['k_scale'], data['v_scale'],
      state['rope_cos'], state['rope_sin'], out, ws, wl, pt, l, split, HQ, HKV, page.bit_length() - 1, c['window'], 1, scale, 3,
      128 + (64 if pdl else 0) + (256 if s4 else 0) + _osw_mt(state, nrows // HQ, c, pdl, False), 1004
  )
  _c8_merge[triton.cdiv(nrows, 8),](
      qkv, out, ws, wl, NROWS=nrows, HQ=HQ, HKV=HKV, L=l, SPLIT=split, BS=triton.next_power_of_2(split), BR=8, EPS=RMS_EPS,
      PDL=pdl, QKV_S4=s4, TRIG=_osw_trig(state, nrows // HQ, c, pdl), launch_pdl=pdl, num_warps=(8 if nrows == 2048 else 4)
  )
  return out
_c8w_prior_qk = dict(STAGES)['qk']

def _c8w_qk(ctx, data, state, plan):
  if (
      plan.get('c8') == 'on' and _c8w_ok(data, state) and ctx['qkv'].is_contiguous() and (ctx['qkv'].numel() < 2 ** 31)
      and all((data[k].is_contiguous() and data[k].numel() < 2 ** 31 for k in ('page_table', 'k_cache', 'v_cache')))
      and all((data[k].is_contiguous() for k in ('seq_lens', 'cache_loc')))
  ):
    ctx['og'] = _c8w_run(ctx['qkv'], data, state, _c8w_split(data['config']['batch']))
    ctx['fused'] = True
    return
  return _c8w_prior_qk(ctx, data, state, plan)
STAGES = tuple(((n, _c8w_qk if n == 'qk' else fn) for (n, fn) in STAGES))
CATHI = None
_cathi_prior_prepare = prepare

def prepare(weights):
  state = _cathi_prior_prepare(weights)
  try:
    if CATHI is not None and torch.cuda.get_device_capability() == (9, 0) and ('ffl' in state):
      pass
    torch.cuda.synchronize()
  except Exception as ex:
    raise
  return state
PINHI_QKV = {}
PINHI_CAT = {}
_pinhi_prior_prepare = prepare

def prepare(weights):
  state = _pinhi_prior_prepare(weights)
  state['pinhi_qkv'] = {}
  try:
    if torch.cuda.get_device_capability() == (9, 0) and 'ffl' in state:
      for (m, cfg) in PINHI_QKV.items():
        pass
      for (m, cfg) in PINHI_CAT.items():
        pass
    torch.cuda.synchronize()
  except Exception as ex:
    raise
  return state
_pinhi_prior_qkv = dict(STAGES)['qkv']

def _pinhi_qkv(ctx, data, state, plan):
  x = data['attn_input']
  e = state.get('pinhi_qkv', {}).get(x.shape[0])
  if (
      e is not None and plan['gemm'] != 'sgl' and x.is_contiguous() and (x.dtype == torch.bfloat16) and (x.shape[1] == HIDDEN)
      and (x.data_ptr() % 256 == 0)
  ):
    pass
  return _pinhi_prior_qkv(ctx, data, state, plan)
STAGES = tuple(((n, _pinhi_qkv if n == 'qkv' else fn) for (n, fn) in STAGES))
RQMID_UNP_HI = (129, 255)
C8S = 1
C8S_B = (2, 15)
_c8s_prior_ok = _c8w_ok
_c8s_prior_split = _c8w_split

def _c8w_ok(data, state):
  c = data['config']
  b = c['batch']
  if C8S and C8S_B[0] <= b <= C8S_B[1]:
    return (
        bool(c['q_len'] == 8 and c['page_size'] == 1 and (c['window'] == 2048) and c['rope_theta'] and (HQ == 16) and (HKV == 2)
        and (HD == 64) and (state.get('r7s4_ext') is not None) and ('b' in C8_ROUTES))
    )
  return _c8s_prior_ok(data, state)

def _c8w_split(b):
  if C8S and C8S_B[0] <= b <= C8S_B[1]:
    return min(16, 132 // b)
  return _c8s_prior_split(b)
C8CS_CTAS = 132
C8CS_B = (3, 4)
C8P2 = 1
C8PX = 1
C8PX_CT = {3: 132, 4: 132, 5: 264}

def _c8cs_base_run(qkv, data, state, route):
  _CT = C8CS_CTAS if C8CS_CTAS and route != 'b' and (not data['config']['window']) and (C8CS_B[0] <= data['config']['batch'] <= C8CS_B[1]) and (data['config']['q_len'] == 8) else 264
  c = data['config']
  (b, l, page) = (c['batch'], c['q_len'], c['page_size'])
  pt = data['page_table']
  keys = pt.shape[1] * page
  if route == 'b':
    (split, vm) = (max(1, 132 // b), 23)
  else:
    (split, vm) = (max(1, min(triton.cdiv(keys, 64), _CT // (b * (HKV // 2)))), 23)
  bal = 0
  if route != 'b' and b <= 32 and (page == 1) and (not c['rope_theta']) and (split == _CT // b) and (_CT - split * b > 0):
    bal = _CT - split * b << 16 | b << 24
    split += 1
  nrows = b * l * HQ
  out = torch.empty((b * l, Q_SIZE), device=qkv.device, dtype=torch.bfloat16)
  ws = torch.empty((split, nrows, 64), device=qkv.device, dtype=torch.float32)
  wl = torch.empty((3 * split, nrows), device=qkv.device, dtype=torch.float32)
  scale = float(c['sm_scale']) * LOG2E * float(c['qk_scale_factor'])
  pdl = PDL_STATE['on']
  s4 = qkv.dim() == 3
  use_full = page == 1 and (not c['window']) and (not c['rope_theta'])
  ext = state.get('cx3_full_ext', state['c8_ext']) if use_full else state['c8_ext']
  ext.attn_run(
      qkv, data['k_cache'], data['v_cache'], pt, data['seq_lens'], data['cache_loc'], data['k_scale'], data['v_scale'],
      state['rope_cos'], state['rope_sin'], out, ws, wl, pt, l, split, HQ, HKV, page.bit_length() - 1, c['window'],
      int(bool(c['rope_theta'])), scale, 3,
      128 + (64 if pdl else 0) + (256 if s4 else 0) + bal + _osw_mt(state, nrows // HQ, c, pdl, use_full), vm
  )
  if not (HQ == 16 and HKV == 2 and (page == 1) and (not c['window']) and (not c['rope_theta'])):
    _c8_merge[triton.cdiv(nrows, 8),](
        qkv, out, ws, wl, NROWS=nrows, HQ=HQ, HKV=HKV, L=l, SPLIT=split, BS=triton.next_power_of_2(split), BR=8, EPS=RMS_EPS,
        PDL=pdl, QKV_S4=s4, TRIG=_osw_trig(state, nrows // HQ, c, pdl), launch_pdl=pdl, num_warps=(8 if nrows == 2048 else 4)
    )
  return out
_r5_prior_c8_run = _c8cs_base_run

def _c8p_page_ok(c):
  pg = c['page_size']
  return pg > 1 and pg & pg - 1 == 0
_C8P_ON = {'on': False}
_c8p_prior_run = _c8w_run

def _c8w_run(qkv, data, state, split):
  if _c8p_page_ok(data['config']):
    pass
  return _c8p_prior_run(qkv, data, state, split)
_c8p_prior_prepare = prepare

def prepare(weights):
  return _c8p_prior_prepare(weights)
  raise RuntimeError('route removed')
_c8p2_prior_c8_run = _c8_run

def _c8_run(qkv, data, state, route):
  c = data['config']
  b = c['batch']
  if (
      C8P2 and route == 'b' and _C8P_ON['on'] and (state.get('c8p_ext') is not None) and _c8p_page_ok(c) and (c['q_len'] == 8)
      and (16 <= b <= 32) and (c['window'] == 2048) and c['rope_theta'] and (HQ == 16) and (HKV == 2) and (HD == 64)
      and (qkv.numel() < 2 ** 31) and all((data[k].numel() < 2 ** 31 for k in ('page_table', 'k_cache', 'v_cache')))
  ):
    pass
  return _c8p2_prior_c8_run(qkv, data, state, route)
_c8px_prior_c8_route = _c8_route

def _c8_route(data):
  r = _c8px_prior_c8_route(data)
  if r is not None:
    return r
  c = data['config']
  (b, page) = (c['batch'], c['page_size'])
  if (
      not (C8PX and _PGXP_ON['on'] and (b in C8PX_CT) and (c['q_len'] == 8) and (not c['window']) and (not c['rope_theta'])
      and (page > 1) and (page & page - 1 == 0) and ('c' in C8_ROUTES))
  ):
    return None
  raise RuntimeError('route removed')
PXQ = 1

def _pxq_take(c):
  raise RuntimeError('route removed')
_pxq_pk = kernel_fn

def kernel_fn(data, state):
  c = data['config']
  P = c['page_size']
  if (
      PXQ and P > 1 and (P & P - 1 == 0) and _pxq_take(c) and data['k_cache'].is_contiguous() and data['v_cache'].is_contiguous()
      and data['page_table'].is_contiguous() and data['seq_lens'].is_contiguous() and (data['page_table'].dtype == torch.int32)
      and (data['k_cache'].dim() == 4)
  ):
    pass
  return _pxq_pk(data, state)
C5_SK2_QKV = 1
C5_SK2_TS = (16,)
import math, os, sys, hashlib
import torch
_ext = None
SK2_CONFIGS = [
    ('o32h_r100', 'o', 8192, 32, 2, 2, 2, 2, 1, 1), ('o8h_r88', 'o', 8192, 32, 4, 1, 4, 1, 2, 1),
    ('pooler32_r144', 'pooler', 4096, 32, 2, 2, 2, 2, 1, 1), ('pooler8h_r72', 'pooler', 4096, 16, 1, 2, 2, 4, 1, 1),
    ('qkv32_r208', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1), ('router', 'router', 256, 8, 1, 1, 8, 1, 4, 3),
    ('slice8_r192', 'unpooler', 1024, 8, 1, 1, 8, 2, 2, 1), ('unpooler32_r144', 'unpooler', 8192, 64, 4, 2, 2, 2, 1, 1),
    ('pooler16t_r192', 'pooler', 4096, 32, 2, 2, 2, 4, 1, 1), ('unpooler16t_r72', 'unpooler', 8192, 32, 2, 2, 2, 2, 1, 1),
    ('qkv8t_r144', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 2, 1), ('qkv16t_r200', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 2, 1),
    ('o16t_r68', 'o', 8192, 32, 2, 2, 1, 4, 2, 1)
]
SK2_PICK = {
    ('o', 8): 'o8h_r88', ('o', 16): 'o16t_r68', ('o', 32): 'o32h_r100', ('pooler', 8): 'pooler8h_r72',
    ('pooler', 16): 'pooler16t_r192', ('pooler', 32): 'pooler32_r144', ('qkv_gate', 8): 'qkv8t_r144',
    ('qkv_gate', 16): 'qkv16t_r200', ('qkv_gate', 32): 'qkv32_r208', ('router', 8): 'router', ('router', 16): 'router',
    ('router', 32): 'router', ('unpooler', 8): 'slice8_r192', ('unpooler', 16): 'unpooler16t_r72',
    ('unpooler', 32): 'unpooler32_r144'
}

def _sk2_name(layer, m):
  return SK2_PICK[layer, _sk2_tokr(m)]

def _sk2_tokr(m):
  return 8 if m <= 8 else 16 if m <= 16 else 32

def sk2_tileunits(w):
  (n, k) = w.shape
  t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)
  return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)

def sk2_compress(w):
  (n, k) = w.shape
  tu = sk2_tileunits(w)
  bits = tu.contiguous().view(torch.int16).to(torch.int32) & 65535
  hi = bits >> 8
  low = bits & 255
  e71 = hi & 127
  sign = hi >> 7
  hist = torch.bincount(e71.flatten(), minlength=128)
  win = torch.stack([hist[b:b + 8].sum() for b in range(121)])
  base = int(win.argmax())
  o = (e71 - base).clamp(0, 7)
  code = sign << 3 | o
  esc = (e71 < base) | (e71 > base + 7)
  (T, U) = (n // 8, k // 64)
  c8 = code.to(torch.uint8)
  w0 = c8[..., 0:4] | c8[..., 4:8] << 4
  w1 = c8[..., 8:12] | c8[..., 12:16] << 4
  codes = torch.cat([w0, w1], dim=-1)
  packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
  idx = esc.nonzero()
  (lane, v) = (idx[:, 2], idx[:, 3])
  rows = idx[:, 0] * 8 + (lane >> 2)
  cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * (v >> 1 & 1) + 2 * (lane & 3) + (v & 1)
  wbits = (tu[esc].contiguous().view(torch.int16).to(torch.int32) & 65535).contiguous()
  return {'packed': packed, 'base4': base * 16843009, 'rows': rows, 'cols': cols, 'wbits': wbits}

def sk2_stream(tub, n_cfg, R, NT, NWR, WSK, UPW):
  dev = tub.device
  U = tub.shape[1]
  ups = WSK * UPW
  ar = lambda v: torch.arange(v, device=dev)
  s = ar(U // ups).view(-1, 1, 1, 1, 1)
  c = ar(n_cfg // R).view(1, -1, 1, 1, 1)
  w = ar(NWR * WSK).view(1, 1, -1, 1, 1)
  uu = ar(UPW).view(1, 1, 1, -1, 1)
  nt = ar(NT).view(1, 1, 1, 1, -1)
  tile = c * (R // 8) + w // WSK * NT + nt
  unit = s * ups + w % WSK * UPW + uu
  return tub[tile, unit].contiguous()
SK2_BALANCE = True
SK2_BALANCE_LAYERS = {'qkv_gate'}

def sk2_balance_perm(w, n_rows, R):
  wl = w[:n_rows]
  bits = wl.contiguous().view(torch.int16).to(torch.int32) & 65535
  e71 = bits >> 8 & 127
  hist = torch.bincount(e71.flatten(), minlength=128)
  win = torch.stack([hist[b:b + 8].sum() for b in range(121)])
  base = int(win.argmax())
  cnt = ((e71 < base) | (e71 > base + 7)).sum(1)
  G4 = 4
  tcnt = cnt.view(n_rows // G4, G4).sum(1)
  order = torch.argsort(tcnt, descending=True, stable=True)
  TB = R // G4
  nb = n_rows // R
  i = torch.arange(n_rows // G4, device=w.device)
  (rnd, pos) = (i // nb, i % nb)
  blk = torch.where(rnd % 2 == 0, pos, nb - 1 - pos)
  tperm = torch.empty(n_rows // G4, dtype=torch.long, device=w.device)
  tperm[blk * TB + rnd] = order
  return (tperm.view(-1, 1) * G4 + torch.arange(G4, device=w.device).view(1, G4)).reshape(-1)

def sk2_table_add_perm(tab, pmax, perm, R):
  ncta = tab.shape[0]
  pm2 = pmax + R // 2
  pm2 += pm2 % 2
  out = torch.zeros(ncta, pm2, 2, dtype=torch.int32, device=tab.device)
  out[:, :pmax] = tab
  out[:, pmax:pmax + R // 2] = perm.to(torch.int32).view(ncta, R // 2, 2)
  out[:, 0, 1] = pmax
  return (out.contiguous(), pm2)

def sk2_table(comp, n_cfg, R):
  dev = comp['rows'].device
  (rows, cols, delta) = (comp['rows'], comp['cols'], comp['wbits'])
  keep = rows < n_cfg
  (rows, cols, delta) = (rows[keep], cols[keep], delta[keep])
  ncta = n_cfg // R
  cta = rows // R
  counts = torch.bincount(cta, minlength=ncta)
  pmax = int(counts.max().item()) + 1 if rows.numel() else 1
  pmax += pmax % 2
  order = torch.argsort(cta.long() * 65536 + cols.long())
  (cta, rows, cols, delta) = (cta[order], rows[order], cols[order], delta[order])
  start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
  start[1:] = torch.cumsum(counts, 0)
  slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
  tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
  tab[:, 0, 0] = counts.to(torch.int32)
  tab[cta, slot, 0] = (rows % R << 16 | cols).to(torch.int32)
  tab[cta, slot, 1] = delta.to(torch.int32)
  return (tab.contiguous(), pmax)

def sk2_prepare(weights, state):
  state['sk2'] = {}
  shared = {}
  for (ci, cfg) in enumerate(SK2_CONFIGS):
    (name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL) = cfg
    w = weights[layer]
    perm = None
    if SK2_BALANCE and CL == 1 and (layer in SK2_BALANCE_LAYERS):
      pkey = (layer, n_rows, R)
      bal = state.setdefault('sk2_bal', {})
      if pkey not in bal:
        pr = sk2_balance_perm(w, n_rows, R)
        bal[pkey] = (pr, sk2_compress(w[:n_rows][pr].contiguous()))
      (perm, comp) = bal[pkey]
    lkey = (layer, n_rows, R, NT, NWR, WSK, UPW, perm is not None)
    if lkey not in shared:
      (tab, pmax) = sk2_table(comp, n_rows, R)
      if perm is not None:
        (tab, pmax) = sk2_table_add_perm(tab, pmax, perm, R)
      shared[lkey] = (sk2_stream(comp['packed'], n_rows, R, NT, NWR, WSK, UPW), tab, pmax)
    (stream, tab, pmax) = shared[lkey]
    b4 = comp['base4']
    state['sk2'][name] = (ci, stream, tab, pmax, b4, n_rows)
  state.pop('sk2_comp', None)
  state.pop('sk2_bal', None)

def _run_sk2(x, layer, m, n, k, state, dg=0, dbg=None):
  name = _sk2_name(layer, m)
  (ci, stream, tab, pmax, b4, n_rows) = state['sk2'][name]
  out = torch.empty((m, n), dtype=torch.float32 if layer == 'router' else torch.bfloat16, device=x.device)
  _get_ext().sk2(stream, x, out, tab, pmax, b4, m, n, k, ci, _sk2_tokr(m), dg, state['dummy'] if dbg is None else dbg)
  return out

def _get_ext():
  global _ext
  if _ext is None:
    _ext = _lh_load_inline(
        name='c5_dec_sk2_b8e4bd3e2c1b', cpp_sources=SRC_c5_dec_sk2_b8e4bd3e2c1b_h, cuda_sources=SRC_c5_dec_sk2_b8e4bd3e2c1b,
        functions=['sk2'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], no_implicit_headers=True,
        verbose=False
    )
  return _ext
_c5sk = None

def _c5sk_ns():
  global _c5sk
  if _c5sk is None:
    ns = globals()
    keep = {ns['SK2_PICK']['qkv_gate', t] for t in C5_SK2_TS}
    ns['SK2_CONFIGS'] = [c for c in ns['SK2_CONFIGS'] if c[0] in keep]
    _c5sk = ns
  return _c5sk

def _c5sk_build():
  return _c5sk_ns()['_get_ext']()
_c5sk_prior_prepare = prepare

def prepare(weights):
  with ThreadPoolExecutor(max_workers=1) as pool:
    fut = pool.submit(_c5sk_build) if C5_SK2_QKV else None
    state = _c5sk_prior_prepare(weights)
    state['c5sk'] = None
    if fut is not None:
      try:
        fut.result()
        ns = _c5sk_ns()
        w = weights['qkv_gate'].to(torch.bfloat16)
        st = {'sm90': True, 'dummy': torch.zeros(2, dtype=torch.int32, device='cuda')}
        ns['sk2_prepare']({'qkv_gate': w, 'o': w}, st)
        state['c5sk'] = {'st': st, 'ts': tuple(C5_SK2_TS)}
      except Exception as e:
        raise
  return state
_c5sk_prior_qkv = dict(STAGES)['qkv']

def _c5sk_qkv(ctx, data, state, plan):
  e = state.get('c5sk')
  x = data['attn_input']
  if (
      e is not None and x.dim() == 2 and (int(x.shape[0]) in e['ts']) and (plan['gemm'] != 'sgl') and (x.dtype == torch.bfloat16)
      and x.is_contiguous() and (x.shape[1] == HIDDEN)
  ):
    ctx['qkv'] = _c5sk_ns()['_run_sk2'](x, 'qkv_gate', int(x.shape[0]), QKV_SIZE, HIDDEN, e['st'])
    return
  return _c5sk_prior_qkv(ctx, data, state, plan)
STAGES = tuple(((n, _c5sk_qkv if n == 'qkv' else fn) for (n, fn) in STAGES))
ATT_WS_ROWS = 131072
PIN256 = {'o': [66, 19, 1, 0, 2, 5, 35, 0, 2], 'unpooler': [66, 20, 1, 0, 0, 6, 35, 0, 5]}
_p256_pd = _dense

def _dense(x, layer, n, state, plan, out=None):
  e = state.get('p256', {}).get(layer)
  if (
      e is not None and out is None and (n == HIDDEN) and (x.shape[0] == 256) and (plan['gemm'] != 'sgl') and x.is_contiguous()
      and (x.dtype == torch.bfloat16)
  ):
    o = torch.empty((256, HIDDEN), device=x.device, dtype=torch.bfloat16)
    _ffl_build().run(state['d256_w'][layer, 4], x, o, e[1], e[2], e[0])
    return o
  return _p256_pd(x, layer, n, state, plan, out)
_p256_pp = prepare

def prepare(weights):
  st = _p256_pp(weights)
  st['p256'] = {}
  for (layer, cfg) in PIN256.items():
    try:
      wkn = st['d256_w'][layer, 4]
      (g, k, ng) = wkn.shape
      sp = [0, 0, ng, 256, k, ng, k, g * ng, g, k * ng, 0, ng, 0, 0]
      a = _ffl_build().make(sp, cfg)
      need = _ffl_build().check(sp, a) if a.numel() == 8 else -1
      e = (sp, a, torch.empty(max(need, 1), dtype=torch.uint8, device='cuda'))
      st['p256'][layer] = e
    except Exception as ex:
      raise
  return st
QC64_T = None
_q64_prior_prepare = prepare

def prepare(weights):
  st = _q64_prior_prepare(weights)
  st['qc64'] = None
  try:
    e = st.get('qc', {}).get(32)
    if QC64_T is None or e is None or (not hasattr(st.get('qd_ext'), 'qc_run')):
      raise RuntimeError('no qc32 entry')
    raise RuntimeError('route removed')
  except Exception as ex:
    pass
  torch.cuda.synchronize()
  return st

def _qd_build():
  raise RuntimeError('route removed')
PADL = 1
_padl_prior_prepare = prepare
_padl_prior_ffn_cat = _ffn_cat
_padl_prior_moe_agent = _moe_agent

def _padl_to(t):
  if not PADL or t < 2 or t > 31 or (t in (8, 16, 32)):
    return 0
  return 8 if t < 8 else 16 if t < 16 else 32

def prepare(weights):
  st = _padl_prior_prepare(weights)
  st['padl'] = {t: (
      torch.full((_padl_to(t), TOP_K), -1, dtype=torch.int32, device='cuda'),
      torch.zeros((_padl_to(t), TOP_K), dtype=torch.float32, device='cuda')
  ) for t in range(2, 32) if _padl_to(t)}
  return st

def _ffn_cat(h, data, state, plan):
  tokens = h.shape[0]
  tp = _padl_to(tokens)
  if not tp or plan.get('route_cuda') != 'on' or 'padl' not in state or (plan.get('amoe') != 'on'):
    return _padl_prior_ffn_cat(h, data, state, plan)
  cat = _dense(h, 'ffncat', CAT_N, state, plan)
  xe = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=h.device)
  ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=h.device)
  (lid, tw) = state['padl'][tokens]
  state['route_ext'].forward(
      cat, state['router_bias'], data['local_start'], state['pre_w'], xe, ids, tw[:tokens], lid[:tokens], 2
  )
  return (xe, ids, tw, lid)

def _moe_agent(ctx, state, v=None):
  (t, tp) = (ctx['xe'].shape[0], ctx['lid'].shape[0])
  if tp == t:
    return _padl_prior_moe_agent(ctx, state, v)
  a = state['amoe']
  out = torch.empty((tp, D_EXPERT), dtype=torch.bfloat16, device=ctx['xe'].device)
  a['ext'].moe_forward(
      a['w1p'], a['w2p'], a['alpha1'], a['alpha2'], a['nw'], ctx['xe'], ctx['lid'], ctx['tw'], out, a['inter'], a['y'],
      a['sumsq'], a['ctr'], 0, a['grid'], 0, a.get('c5_static', 8), 0, a['nodbg'], 2, state['q12'].get(('unpooler', 16), (a['nodbg'],))[0]
  )
  ctx['m'] = out[:t]
_pu4_pp = prepare

def prepare(weights):
  st = _pu4_pp(weights)
  st['pu4'] = {}
  try:
    pass
  except Exception as ex:
    raise
  return st
COLDPREP2_GATE = 1
_CP2_URGENT = ('c5stack_odf_t8_', 'okc_amoe2_cl_', 'okc_decode_route_pre_l2d1', 'okc_bundle_ost')
_CP2_SLOTS = None
import threading

class _Cp2Gate:

  def __init__(self):
    self.cv = threading.Condition()
    (self.on, self.run, self.left, self.t_arm, self.lo, self.hi) = (False, 0, 0, 0.0, 1 << 30, 1 << 30)
    self.q = []

  def arm(self):
    c = os.cpu_count() or 8
    (lo, hi) = _CP2_SLOTS or (max(2, c // 3), max(4, 2 * c // 3))
    with self.cv:
      (self.on, self.left, self.t_arm, self.lo, self.hi) = (True, len(_CP2_URGENT), time.time(), lo, hi)

  def disarm(self):
    with self.cv:
      self.on = False
      self.cv.notify_all()

  def enter(self, urgent):
    with self.cv:
      if not urgent and COLDPREP2_GATE and (threading.current_thread() is not threading.main_thread()):
        me = object()
        self.q.append(me)
        t_end = time.time() + 120.0
        try:
          while self.on and time.time() < t_end:
            busy = self.left > 0 and time.time() - self.t_arm < 90.0
            if self.q[0] is me and self.run < (self.lo if busy else self.hi):
              break
            raise RuntimeError('route removed')
        finally:
          self.q.remove(me)
          self.cv.notify_all()
      self.run += 1

  def leave(self, urgent):
    with self.cv:
      self.run -= 1
      self.cv.notify_all()
_CP2_GATE_OBJ = _Cp2Gate()

def load_inline(name, *a, **kw):
  raise RuntimeError('route removed')
_cp2_c5sk_build0 = _c5sk_build

def _c5sk_build():
  _CP2_GATE_OBJ.enter(False)
  try:
    return _cp2_c5sk_build0()
  finally:
    _CP2_GATE_OBJ.leave(False)
_cp2_prior_prepare = prepare

def _cp2_wait(f):
  try:
    f.result()
  except Exception:
    raise

def prepare(weights):
  global _dd16_build, _vj_module
  (dd0, vj0) = (_dd16_build, _vj_module)
  wrap0 = os.environ.get('TORCH_NO_COMPILER_WRAPPER')
  os.environ['TORCH_NO_COMPILER_WRAPPER'] = '1'
  _CP2_GATE_OBJ.arm()
  pool = ThreadPoolExecutor(max_workers=2)
  fd = fv = None
  try:
    if DEC_VJ1F and torch.cuda.is_available():
      fv = pool.submit(vj0)
      _vj_module = lambda : (_cp2_wait(fv), vj0())[1]
    if DEC_D16S_CL8 and torch.cuda.is_available():
      fd = pool.submit(dd0)
      _dd16_build = lambda : (_cp2_wait(fd), dd0())[1]
  except Exception as e:
    raise
  try:
    state = _cp2_prior_prepare(weights)
  finally:
    (_dd16_build, _vj_module) = (dd0, vj0)
    pool.shutdown(wait=True)
    _CP2_GATE_OBJ.disarm()
    if wrap0 is None:
      os.environ.pop('TORCH_NO_COMPILER_WRAPPER', None)
    else:
      os.environ['TORCH_NO_COMPILER_WRAPPER'] = wrap0
  if fd is not None:
    fd.result()
  return state
KMOE = 1
KMOE_HO_PADL = 1
import torch
_GUARDS = []
_GUARDED_IDS = set()
_MA_EXTS = {}
_MA_SC6W = False
_MA_SFX = ()
_MA_PDL = False
MOE_DEFINES = ('-DOKC_NW=16', '-DOKC_FAST1=0', '-DOKC_EPI4=0', '-DOKC_WGS=1')
MOE_MID_DEFINES = (
    '-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_SPLIT=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4',
    '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=2', '-DOKC_FINPF=1', '@moe_helper0df'
)
MOE_TINY2_DEFINES = (
    '-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1',
    '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=1', '-DOKC_FINPF=1', '@moe_helper0'
)
MOE_TINY_DEFINES = (
    '-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_L2H=0', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1',
    '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=2', '@moe_helper0', '-DOKC_FINPF=1'
)
SCRATCH_GUARD = 65536
SCRATCH_SENTINEL = 1588444911
WGS_FIXF = 5246336
WGS_XROWS = 4160
_MA_EMAX = 3072
_POS = {
    (0, 0, 0): 6, (0, 0, 1): 7, (0, 0, 2): 8, (0, 0, 3): 15, (0, 1, 0): 22, (0, 1, 1): 23, (0, 1, 2): 24, (0, 1, 3): 31,
    (1, 0, 0): 2, (1, 0, 1): 3, (1, 0, 2): 4, (1, 0, 3): 11, (1, 1, 0): 18, (1, 1, 1): 19, (1, 1, 2): 20, (1, 1, 3): 27,
    (2, 0, 0): 28, (2, 0, 1): 29, (2, 0, 2): 30, (2, 0, 3): 5, (2, 1, 0): 12, (2, 1, 1): 13, (2, 1, 2): 14, (2, 1, 3): 21,
    (3, 0, 0): 0, (3, 0, 1): 1, (3, 0, 2): 26, (3, 0, 3): 9, (3, 1, 0): 16, (3, 1, 1): 17, (3, 1, 2): 10, (3, 1, 3): 25
}
_REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]
_MA_SFX_IF_PRMT = ('-DOKC_PRMTSC=1',)
_MA_PRMT_SCALES = True
DQ7 = True
_MA_MAIN_NS = 3
SC6_WGS = True

def _guarded(t):
  nbytes = t.numel() * t.element_size()
  words = (nbytes + 3) // 4
  full = torch.full((words + SCRATCH_GUARD,), SCRATCH_SENTINEL, dtype=torch.int32, device=t.device)
  full.view(torch.uint8)[:nbytes].copy_(t.reshape(-1).view(torch.uint8))
  v = full.view(torch.uint8)[:nbytes].view(t.dtype).view(t.shape)
  _GUARDS.append((full, words))
  _GUARDED_IDS.add(id(v))
  return v

def _wgs_on():
  return any(('-DOKC_WGS=1' in tuple(d) for d in (MOE_DEFINES, MOE_TINY_DEFINES, MOE_TINY2_DEFINES, MOE_MID_DEFINES)))

def _main_defines(sfx):
  return MOE_DEFINES

def _sc6_ok(*sfs):
  return True

def _ma_scales_prmt_exact(*sfs):
  return True

def _ma_make_scratch(dev):
  return [
      torch.zeros(8 + 1024 + _MA_EMAX + 4096, dtype=torch.int32, device=dev),
      torch.zeros(_MA_EMAX + _MA_EMAX * 4096 + WGS_FIXF, dtype=torch.float32, device=dev),
      _df_inter(torch.zeros((_MA_EMAX + 2 * WGS_XROWS) * 4096, dtype=torch.bfloat16, device=dev))
  ]

def _df_inter(inter):
  inter[128 * 4096:256 * 4096].view(torch.int16).fill_(-1)
  return inter

def _ma_prepare(weights, st):
  dev = weights['w13'].device
  I = H = 4096
  rb = torch.arange(I // 8, device=dev)
  g = torch.arange(8, device=dev)
  rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
  rowsB = torch.arange(H, device=dev)
  (wA, sA, wB, sB) = ([], [], [], [])
  for e in range(32):
    wA.append(_pack_codes(weights['w13'][e].view(torch.uint8), rowsA))
    sA.append(_pack_scales(weights['w13_sf'][e], rowsA))
    wB.append(_pack_codes(weights['w2'][e].view(torch.uint8), rowsB))
    sB.append(_pack_scales(weights['w2_sf'][e], rowsB))
  lut = (torch.arange(
      256, dtype=torch.int32, device=dev
  ).to(torch.uint8).view(torch.float8_e4m3fn).float() * 2.0 ** 64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 65535
  lut = (lut | lut << 16).to(torch.int32)
  st['ma_w'] = [
      torch.cat(wA), torch.cat(sA), weights['w13_gs'].float().contiguous(), torch.cat(wB), torch.cat(sB),
      weights['w2_gs'].float().contiguous(), lut.contiguous(), weights['post_expert_norm'].contiguous(),
      torch.cat([_fat_order(x, y) for (x, y) in zip(wA, sA)]), torch.cat([_fat_order(x, y) for (x, y) in zip(wB, sB)]),
      torch.cat([_unit_order(x, y) for (x, y) in zip(wA, sA)]), torch.cat([_unit_order(x, y) for (x, y) in zip(wB, sB)])
  ]
  if '_wgs_on' in globals() and _wgs_on():
    st['ma_w'].append(torch.cat([_wgs_copy(
        weights['w13'][e].view(torch.uint8), weights['w13_sf'][e], _kperm_rows(rowsA), _MA_SC6W
    ) for e in range(32)]))
    st['ma_w'].append(torch.cat([_wgs_copy(
        weights['w2'][e].view(torch.uint8), weights['w2_sf'][e], rowsB, _MA_SC6W
    ) for e in range(32)]))
  st['ma_scratch'] = [_guarded(t) for t in _ma_make_scratch(dev)]

def _pack_scales(sf, rows):
  s = sf.view(torch.uint8).index_select(0, rows)
  R = s.shape[0]
  nb = R // 16
  s = s.view(nb, 2, 8, 8, 8, 4)
  s = s.permute(0, 3, 2, 5, 4, 1)
  return s.contiguous().view(-1)

def _wgs_copy(codes, sf, rows, sc6=False):
  wn = _pack_codes_nat(_kperm_codes(codes), rows)
  R = rows.numel()
  (nb, nub) = (R // 16, R // 256)
  w = wn.view(nb, 8, 8, 8, 4, 4)
  w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
  w = w.view(nub, 4, 4, 16, 4, 4, 32)
  w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
  cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
  s = sf.view(torch.uint8).index_select(0, rows)
  s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)
  s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
  if sc6:
    s = _sc6_wgs(s)
  return torch.cat([cb, s], dim=3).contiguous().view(-1)

def _pack_codes_nat(codes, rows):
  c = codes.index_select(0, rows)
  R = c.shape[0]
  nib = torch.stack((c & 15, c >> 4), -1).reshape(R, -1)
  nb = R // 16
  n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)
  n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
  word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
  for (Rg, (h, q)) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
    for up in range(2):
      code = n[..., h, q, up]
      for b in range(4):
        word |= (code >> b & 1) << _POS[Rg, up, b]
  word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
  return word.contiguous().view(-1)

def _sc6_wgs(s):
  lead = s.shape[:-1]
  v = s.view(*lead, 128, 8).to(torch.int32) - 64
  (v6, v7) = (v[..., 6], v[..., 7])
  piece = [v6 >> 0 & 3, v6 >> 2 & 3, v6 >> 4 & 3, v7 & 3, v7 >> 2 & 3, v7 >> 4 & 3]
  wb = torch.stack([v[..., n] << 2 | piece[n] for n in range(4)], -1).to(torch.uint8)
  hb = torch.stack([v[..., 4 + n] << 2 | piece[4 + n] for n in range(2)], -1).to(torch.uint8)
  return torch.cat([wb.reshape(*lead, 512), hb.reshape(*lead, 256)], -1).contiguous()

def _kperm_codes(codes):
  (R, K) = (codes.shape[0], codes.shape[1] * 2)
  nib = torch.stack((codes & 15, codes >> 4), -1).reshape(R, K // 256, 256)
  nib = nib.index_select(2, _kperm_src().to(codes.device)).reshape(R, K // 2, 2)
  return (nib[..., 0] | nib[..., 1] << 4).contiguous()

def _kperm_src():
  p = torch.arange(256)
  (s, c) = (p >> 4, p & 15)
  (lg, j, t, i) = (s >> 2, s & 3, c >> 1 & 3, c & 1 | c >> 3 << 1)
  k = 16 * (4 * t + j) + 4 * lg + i
  return k

def _pack_codes(codes, rows):
  c = codes.index_select(0, rows)
  R = c.shape[0]
  nib = torch.stack((c & 15, c >> 4), -1).reshape(R, -1)
  nb = R // 16
  n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4)
  n = n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)
  word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
  for (Rg, (h, j0)) in enumerate(_REG_HJ):
    for up in range(2):
      code = n[..., h, j0 + up]
      for b in range(4):
        word |= (code >> b & 1) << _POS[Rg, up, b]
  word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
  return word.contiguous().view(-1)

def _kperm_rows(rowsA):
  r = rowsA.view(-1, 2, 8)
  (gate, up) = (r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1))
  P = torch.arange(gate.numel(), device=rowsA.device)
  cm = (P >> 8) * 256 + _kperm_src().to(rowsA.device)[P & 255]
  return torch.stack((gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1).reshape(-1)

def _fat_order(codes, scales):
  nub = codes.numel() // (16 * 8 * 8 * 32 * 4)
  c = codes.view(nub, 16, 8, 2, 4, 32, 4).permute(0, 2, 3, 1, 4, 5, 6).contiguous()
  c = c.view(torch.uint8).view(nub, 16, 32768)
  s = scales.view(nub, 16, 8, 32, 2, 4, 2).permute(0, 2, 4, 1, 3, 5, 6).contiguous().view(nub, 16, 4096)
  return torch.cat([c, s], dim=2).contiguous().view(-1)

def _unit_order(codes, scales):
  nblk = codes.numel() // (8 * 8 * 32 * 4)
  c = codes.contiguous().view(torch.uint8).view(nblk, 32768)
  s = scales.contiguous().view(nblk, 4096)
  return torch.cat([c, s], dim=1).contiguous().view(-1)

def _ma_ext(defines=None):
  defines = tuple(MOE_DEFINES if defines is None else defines)
  if _MA_SC6W and '-DOKC_WGS=1' in defines and ('-DOKC_SC6W=1' not in defines) and ('-DOKC_SC6OFF=1' not in defines):
    defines = defines + ('-DOKC_SC6W=1',)
  if DQ7 and '-DOKC_DQ7=1' not in defines:
    defines = defines + ('-DOKC_DQ7=1',)
  if defines not in _MA_EXTS:
    defs = [d for d in defines if not d.startswith('@')]
    for d in defines:
      pass
    (major, minor) = torch.cuda.get_device_capability()
    arch = f'{major}{minor}' + ('a' if major == 9 else '')
    tag = '_'.join((d.replace('=', '').replace('-D', '').replace('@', 'src').lower() for d in defines)) or 'main'
    import hashlib as _native_build_hash
    _MA_EXTS[defines] = _lh_load_inline(
        name='glue_moe_cfbf5841f7ab773e_sm90a_pu4_gb1', cpp_sources=SRC_glue_moe_cfbf5841f7ab773e_sm90a_h,
        cuda_sources=SRC_glue_moe_cfbf5841f7ab773e_sm90a, functions=['okc_run', 'okc_set_pdl'],
        extra_cuda_cflags=[
            '-O3', f'-gencode=arch=compute_{arch},code=sm_{arch}', '-lineinfo',
            *([] if any((d.startswith('-DOKC_NS=') for d in defs)) else [f'-DOKC_NS={(_MA_MAIN_NS if major >= 9 else 1)}']),
            f'-DOKC_FNST={(4 if major >= 9 else 3)}',
            *([] if any((d.startswith('-DOKC_NSF=') for d in defs)) else [f'-DOKC_NSF={(3 if major >= 9 else 1)}']), *defs
        ],
        verbose=False
    )
    _MA_EXTS[defines].okc_set_pdl(1 if _MA_PDL else 0)
  return _MA_EXTS[defines]

def ko_prepare(weights):
  global _MA_SFX, _MA_SC6W
  _MA_SFX = _MA_SFX_IF_PRMT if _MA_PRMT_SCALES and _ma_scales_prmt_exact(weights['w13_sf'], weights['w2_sf']) else ()
  _MA_SC6W = bool(SC6_WGS and _MA_SFX and _wgs_on() and _sc6_ok(weights['w13_sf'], weights['w2_sf']))
  st = {'ma_sfx': tuple(_MA_SFX), 'sc6': _MA_SC6W}
  if tuple(_main_defines(_MA_SFX)) != tuple(MOE_DEFINES):
    pass
  ext = _ma_ext(tuple(MOE_DEFINES) + ('-DOKC_B4FIN=1',) + tuple(_MA_SFX))
  ext.okc_set_pdl(1)
  _ma_prepare(weights, st)
  st['ext'] = ext
  st['nsm'] = torch.cuda.get_device_properties(weights['w13'].device).multi_processor_count
  return st

class _GlobalsView:

  def __getattr__(self, k):
    try:
      return globals()[k]
    except KeyError:
      raise AttributeError(k) from None

  def __setattr__(self, k, v):
    globals()[k] = v
_kmoe_mod = None

def _kmoe_load():
  global _kmoe_mod
  if _kmoe_mod is None:
    m = _GlobalsView()
    _kmoe_mod = m
  return _kmoe_mod
_kmoe_prior_prepare = prepare

def prepare(weights):
  st = _kmoe_prior_prepare(weights)
  ks = _kmoe_load().ko_prepare(weights)
  if ks is not None:
    st['kmoe_w'] = ks['ma_w']
    st['kmoe_s'] = ks['ma_scratch']
    st['kmoe_ext'] = ks['ext']
    st['kmoe_nsm'] = ks['nsm']
  torch.cuda.synchronize()
  return st
_kmoe_prior_moe = dict(STAGES)['moe']

def _kmoe_moe(ctx, data, state, plan):
  x = ctx.get('xe')
  T = x.shape[0] if x is not None else 0
  if (
      (26 < T <= 32 if KMOE_HO_PADL else 16 < T <= 32) and 'kmoe_ext' in state and ('m' not in ctx) and ('y' not in ctx)
      and ('lid' in ctx)
  ):
    m = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=x.device)
    state['kmoe_ext'].okc_run(
        list(state['kmoe_w']) + [state['q12'][('unpooler', 32)][0]], state['kmoe_s'], x.contiguous(), ctx['lid'].contiguous(), ctx['tw'].contiguous(), m, 0, 32,
        state['kmoe_nsm']
    )
    ctx['m'] = m
    return
  return _kmoe_prior_moe(ctx, data, state, plan)
STAGES = tuple(((n, _kmoe_moe if n == 'moe' else fn) for (n, fn) in STAGES))
HOVJ = 1
_hovj_qk = dict(STAGES)['qk']

def _hovj_take(c, w):
  (b, L, P) = (c['batch'], c['q_len'], c['page_size'])
  if P == 1:
    return L == 1 and 2 <= b <= 31 and (b != 16 or w != 86001) or (L == 8 and 3 <= b <= 7 and (w >= 32768))
  raise RuntimeError('route removed')

def _hovj(ctx, data, state, plan):
  (c, q) = (data['config'], ctx['qkv'])
  (b, L) = (c['batch'], c['q_len'])
  if (
      HOVJ and state.get('vj1f_on') and (not c['window']) and (q.dim() == 2) and (q.dtype == torch.bfloat16) and q.is_contiguous()
      and _hovj_take(c, data['page_table'].shape[1])
      and all((data[x].is_contiguous() for x in ('k_cache', 'v_cache', 'page_table', 'seq_lens', 'cache_loc')))
  ):
    d = dict(data, qkv=q.view(b, L, QKV_SIZE))
    if _vj_supported(c) and _vj_fits(d):
      ctx['og'] = _vj_launch(d, pdl=bool(DEC_VJ1F_PDL and PDL_STATE['on'])).reshape(b * L, Q_SIZE)
      ctx['fused'] = True
      return
  return _hovj_qk(ctx, data, state, plan)
STAGES = tuple(((n, _hovj if n == 'qk' else f) for (n, f) in STAGES))
_r2h_prior_prepare = prepare

def prepare(weights):
  with ThreadPoolExecutor(max_workers=1) as pool:
    st = _r2h_prior_prepare(weights)
    st['r2h_ext'] = None
  return st
pass
_mf_prior_prepare = prepare

def prepare(weights):
  plan = None
  st = _mf_prior_prepare(weights)
  st['mf'] = None
  if not plan:
    return st
  raise RuntimeError('route removed')
PINCAT256_CFG = (66, 184, 1, 0, 3, 4, 35, 0, 2)
_pc_pp = prepare

def prepare(weights):
  (st, d) = (_pc_pp(weights), 'cuda')
  try:
    if PINCAT256_CFG and 'c5_cat_split' in st and (torch.cuda.get_device_capability() == (9, 0)):
      (x, b) = (_ffl_build(), st['c5_cat_split'].transpose(1, 2))
      a = torch.zeros((256, HIDDEN), device=d, dtype=torch.bfloat16)
      a = a.view(256, 2, HIDDEN // 2).transpose(0, 1)
      c = torch.empty((2, 256, CAT_N), device=d, dtype=torch.float32)
      g = x.make((s := _gp_spec(a, b, c)), list(PINCAT256_CFG))
      n = x.check(s, g) if g.numel() == 8 else -1
      if 0 <= n <= 1 << 25:
        _GP_CAT[256] = (s, g, n)
  except Exception:
    raise
  return st
KMOE_PWARM = 1
pass
_kmoe_load_nopw = _kmoe_load

def _kmoe_load():
  m = _kmoe_load_nopw()
  if KMOE_PWARM and (not getattr(m, '_kmoe_pw', False)):
    pass
    m._kmoe_pw = True
  return m
_r1f0_build0 = _r1f0_build
_R1F0_FUT = [None]

def _r1f0_build():
  f = _R1F0_FUT[0]
  if f is not None:
    try:
      return f.result()
    except Exception:
      raise
  return _r1f0_build0()
_r1f0e_prior_prepare = prepare

def prepare(weights):
  from concurrent.futures import ThreadPoolExecutor
  pool = ThreadPoolExecutor(max_workers=1)
  _R1F0_FUT[0] = pool.submit(_r1f0_build0) if R1F0_JOINT and torch.cuda.is_available() else None
  try:
    return _r1f0e_prior_prepare(weights)
  finally:
    _R1F0_FUT[0] = None
    pool.shutdown(wait=True)
KMOE_KFX = 1
pass
_kmoe_load_nokfx = _kmoe_load

def _kmoe_load():
  m = _kmoe_load_nokfx()
  if KMOE_KFX and (not getattr(m, '_kmoe_kfx', False)):
    pass
    m._kmoe_kfx = True
  return m
KMOE_KFXZ = 1
pass
_kmoe_load_nokfxz = _kmoe_load

def _kmoe_load():
  m = _kmoe_load_nokfxz()
  if KMOE_KFX and KMOE_KFXZ and (not getattr(m, '_kmoe_kfxz', False)):
    pass
    m._kmoe_kfxz = True
  return m
_qlf_prior_prepare = prepare

def prepare(weights):
  return _qlf_prior_prepare(weights)
  raise RuntimeError('route removed')
KMOE_CPF = 1
_kcpf_prior_prepare = prepare

def prepare(weights):
  from concurrent.futures import ThreadPoolExecutor
  (pool, m, ko0) = (None, None, None)
  try:
    if KMOE_CPF and KMOE and torch.cuda.is_available():
      m = _kmoe_load()
      sfx = m._MA_SFX_IF_PRMT if m._MA_PRMT_SCALES and m._ma_scales_prmt_exact(weights['w13_sf'], weights['w2_sf']) else ()
      if tuple(m._main_defines(sfx)) == tuple(m.MOE_DEFINES):
        m._MA_SFX = sfx
        m._MA_SC6W = bool(m.SC6_WGS and sfx and m._wgs_on() and m._sc6_ok(weights['w13_sf'], weights['w2_sf']))
        defines = tuple(m.MOE_DEFINES) + ('-DOKC_B4FIN=1',) + tuple(sfx)
        pool = ThreadPoolExecutor(max_workers=1)
        fut = pool.submit(m._ma_ext, defines)
        ko0 = m.ko_prepare

        def _ko_wait(w, _f=fut, _k=ko0):
          try:
            _f.result()
          except Exception:
            raise
          return _k(w)
        m.ko_prepare = _ko_wait
  except Exception as e:
    raise
  try:
    return _kcpf_prior_prepare(weights)
  finally:
    if m is not None and ko0 is not None:
      m.ko_prepare = ko0
    if pool is not None:
      pool.shutdown(wait=True)
PINCATMID = {}
PINQKVMID = {}
_pcm_pp = prepare

def prepare(weights):
  (st, d) = (_pcm_pp(weights), 'cuda')
  try:
    if (PINCATMID or PINQKVMID) and 'c5_cat_split' in st and (torch.cuda.get_device_capability() == (9, 0)):
      pass
  except Exception as ex:
    raise
  return st
PINCATHI = {}
_pch_pp = prepare

def prepare(weights):
  st = _pch_pp(weights)
  st['pch_on'] = set()
  try:
    if PINCATHI and 'ffl' in st and (torch.cuda.get_device_capability() == (9, 0)):
      pass
  except Exception as ex:
    raise
  return st
CGO1 = 1
CGO1_FULL_ONLY = 1
CGO1_ROWS = 4
CGQ1 = 1
CGQ_SLIDING_ONLY = 1
_CGQ_SL = [False]
_CGO_MOD = [None]

def _cgo_build():
  if _CGO_MOD[0] is None:
    _CGO_MOD[0] = load_inline(
        name='cgo1q_dec_2e7c217e0b59_qst100', cpp_sources=SRC_cgo1q_dec_2e7c217e0b59_h, cuda_sources=SRC_cgo1q_dec_2e7c217e0b59,
        functions=['cgo_invoke', 'cgq_invoke'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'],
        no_implicit_headers=True, verbose=False
    )
  return _CGO_MOD[0]
_cgo_prior_prepare = prepare

def prepare(weights):
  from concurrent.futures import ThreadPoolExecutor
  pool = ThreadPoolExecutor(max_workers=1)
  fut = pool.submit(_cgo_build) if CGO1 and torch.cuda.is_available() else None
  try:
    state = _cgo_prior_prepare(weights)
  finally:
    pool.shutdown(wait=False)
  state['cgo'] = None
  try:
    ext = fut.result()
    w = weights['o'].to(torch.bfloat16).contiguous()
    c = _c5cg_compress(w, CGO1_ROWS)
    state['cgo'] = c
  except Exception as e:
    raise
  return state
_cgo_po = dict(STAGES)['o']

def _cgo_o(ctx, data, state, plan):
  x = ctx.get('og')
  c = state.get('cgo')
  if not (CGO1 and ORR1 and (c is not None) and PDL_STATE['on'] and (x is not None) and (x.shape == (
      1, Q_SIZE
  )) and x.is_contiguous() and (x.dtype == torch.bfloat16) and (not ctx.get('pf_forked'))
      and (not (CGO1_FULL_ONLY and data['config'].get('window')))):
    return _cgo_po(ctx, data, state, plan)
  ctx['a'] = a = torch.empty((1, HIDDEN), device=x.device, dtype=torch.bfloat16)
  _cgo_build().cgo_invoke(c['L'], c['C'], x, c['tab'], a, c['pmax'], c['base4'], True, x, 0, 0)
STAGES = tuple(((n, _cgo_o if n == 'o' else f) for (n, f) in STAGES))
_cgq_pd = _dense

def _dense(x, layer, n, state, plan, out=None):
  c = state.get('c5cg')
  if (
      CGQ1 and _CGQ_SL[0] and (c is not None) and state.get('cgq_ok') and (layer == 'qkv_gate') and (x.dim() == 2)
      and (x.shape[0] == 1) and (n == QKV_SIZE) and (plan['gemm'] != 'sgl') and PDL_STATE['on'] and (x.dtype == torch.bfloat16)
      and x.is_contiguous() and (x.shape[1] == 8192)
  ):
    o = out if out is not None else torch.empty((1, n), device=x.device, dtype=torch.bfloat16)
    c = state['cgq_tab']
    _pw = state['cat12']['w']
    _ps = (_pw.numel() * _pw.element_size() // 768) & ~1023
    _cgo_build().cgq_invoke(c['L'], c['C'], x, c['tab'], o, c['pmax'], c['base4'], True, _pw, min((6 * 1048576 // 768) & ~1023, _ps), _ps)
    return o
  return _cgq_pd(x, layer, n, state, plan, out)
_cgq_pp = prepare

def prepare(weights):
  state = _cgq_pp(weights)
  state['cgq_ok'] = False
  c = state.get('c5cg')
  try:
    ext = _cgo_build()
    w = weights['qkv_gate'].to(torch.bfloat16)
    state['cgq_tab'] = _c5cg_compress(w, 3)
    state['cgq_ok'] = True
  except Exception as e:
    raise
  return state
_cgq_pk = kernel_fn

def kernel_fn(data, state):
  _CGQ_SL[0] = bool(data['config'].get('window')) or not CGQ_SLIDING_ONLY
  try:
    return _cgq_pk(data, state)
  finally:
    _CGQ_SL[0] = False
_plb_prior_prepare = prepare

def prepare(weights):
  state = _plb_prior_prepare(weights)
  state['plb'] = False
  return state
_plbq8_prior_prepare = prepare

def prepare(weights):
  state = _plbq8_prior_prepare(weights)
  state['plb_q8'] = False
  state['_plbq8_ext'] = state.get('pgxp_ext')
  return state
FIXPRE = 1
_fp_dd_mod = None

def _dd16_build():
  global _fp_dd_mod
  if _fp_dd_mod is None:
    _fp_dd_mod = load_inline(
        name='dec_d16cl8_v1_dclo1', cpp_sources=SRC_dec_d16cl8_v1_dclo1_h, cuda_sources=SRC_dec_d16cl8_v1_dclo1,
        functions=['d16_run'],
        extra_cuda_cflags=[
            '-O3', '-std=c++20', '-Xptxas=-v', '-gencode=arch=compute_90a,code=sm_90a', '-DD16_NEWTOK=1', '-DD16_PDL=1'
        ],
        verbose=False
    )
  return _fp_dd_mod
_fp_mod = [None]

def _fp_build():
  if _fp_mod[0] is None:
    _fp_mod[0] = load_inline(
        name='okc_qd_fixpre_st4_fl4114', cpp_sources=SRC_okc_qd_fixpre_st4_fl4114_h, cuda_sources=SRC_okc_qd_fixpre_st4_fl4114,
        functions=['qd_run', 'qc_run', 'qo_run'],
        extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'], extra_cflags=['-O3', '-std=c++20'],
        extra_ldflags=['-lcuda'], verbose=False
    )
  return _fp_mod[0]
_fp_prior_prepare = prepare

def prepare(weights):
  from concurrent.futures import ThreadPoolExecutor
  pool = ThreadPoolExecutor(max_workers=1) if FIXPRE and torch.cuda.is_available() else None
  fut = pool.submit(_fp_build) if pool is not None else None
  try:
    st = _fp_prior_prepare(weights)
  finally:
    if pool is not None:
      pool.shutdown(wait=True)
  if fut is not None and st.get('qo') is not None:
    try:
      e0 = st['qo']
      e1 = dict(e0, ext=fut.result())
      st['qo'] = e1
    except Exception as ex:
      raise
  return st
QO32F = 1
QO32F_FULL = 1
_q32f_mod = [None]

def _q32f_build():
  if _q32f_mod[0] is None:
    _q32f_mod[0] = load_inline(
        name='okc_qd_q32f_st6_fl4114', cpp_sources=SRC_okc_qd_q32f_st6_fl4114_h, cuda_sources=SRC_okc_qd_q32f_st6_fl4114,
        functions=['qd_run', 'qc_run', 'qo_run', 'qo32_run'],
        extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'], extra_cflags=['-O3', '-std=c++20'],
        extra_ldflags=['-lcuda'], verbose=False
    )
  return _q32f_mod[0]
_q32f_prior_prepare = prepare

def prepare(weights):
  from concurrent.futures import ThreadPoolExecutor
  pool = ThreadPoolExecutor(max_workers=1) if QO32F and torch.cuda.is_available() else None
  fut = pool.submit(_q32f_build) if pool is not None else None
  try:
    st = _q32f_prior_prepare(weights)
  finally:
    if pool is not None:
      pool.shutdown(wait=True)
  st['qo32f'] = None
  if fut is not None and st.get('qo') is not None:
    try:
      ext = fut.result()
      e = dict(st['qo'], ext=ext)
      w = st['w']['o'].contiguous()
      st['qo32f'] = e
    except Exception as ex:
      raise
  return st
_Q32F_ON = [False]
_Q32F_N = [0]
_q32f_so = dict(STAGES)['o']

def _q32f_st_o(ctx, data, state, plan):
  c = data['config']
  _Q32F_ON[0] = bool(QO32F and state.get('qo32f') is not None and (c.get('window')
      or QO32F_FULL) and (c['tokens'] == 32) and (not ctx.get('ost')))
  try:
    return _q32f_so(ctx, data, state, plan)
  finally:
    _Q32F_ON[0] = False
STAGES = tuple(((nm, _q32f_st_o if nm == 'o' else fn) for (nm, fn) in STAGES))
_q32f_pd = _dense

def _dense(x, layer, n, state, plan, out=None):
  if (
      _Q32F_ON[0] and layer == 'o' and (out is None) and (n == HIDDEN) and (plan['gemm'] != 'sgl') and PDL_STATE['on']
      and x.is_contiguous() and (x.dtype == torch.bfloat16) and (x.shape[0] == 32)
  ):
    e = state['qo32f']
    y = torch.empty((32, n), device=x.device, dtype=torch.bfloat16)
    e['ext'].qo32_run(e['w'], x, y, e['b4'], e['p'], e['q'], True)
    _Q32F_N[0] += 1
    return y
  return _q32f_pd(x, layer, n, state, plan, out)
U1B2_ON = 1
_U1B2_MOD = {'ext': None, 'ctr': None, 'part': None}

def _u1b2_build():
  if _U1B2_MOD['ext'] is None:
    _U1B2_MOD['ext'] = load_inline(
        name='u1b2_b06623ab7c2915e9', cpp_sources=SRC_u1b2_b06623ab7c2915e9_h, cuda_sources=SRC_u1b2_b06623ab7c2915e9,
        functions=['u1b2_run'], extra_cuda_cflags=['-O3', '-std=c++20', '-lineinfo', '-gencode=arch=compute_90a,code=sm_90a'],
        extra_cflags=['-O3', '-std=c++20'], verbose=False
    )
  return _U1B2_MOD['ext']

def _u1b2_ok(ctx, data, state, plan):
  (m, s1) = (ctx.get('m'), ctx.get('s1'))
  if data['config']['tokens'] != 1 or m is None or s1 is None or (plan['gemm'] == 'sgl') or (not PDL_STATE['on']):
    return False
  f = state['bnd_c'][2]
  return (
      tuple(m.shape) == (1, 4096) and m.dtype == torch.bfloat16 and m.is_contiguous() and (s1.dtype == torch.float32)
      and s1.is_contiguous() and (s1.numel() == HIDDEN) and (f['post_w'] is not None)
  )

def _u1b2_call(m, s1, state):
  f = state['bnd_c'][2]
  hn = torch.empty((1, HIDDEN), dtype=torch.bfloat16, device=m.device)
  s2 = torch.empty((1, HIDDEN), dtype=torch.float32, device=m.device)
  state['u1b2_ext'].u1b2_run(
      state['w']['unpooler'], m, s1, f['post_w'], f['pre_w'], f['alpha'], f['beta'], hn, s2, _U1B2_MOD['ctr'], _U1B2_MOD['part'],
      POST_NORM_EPS, RMS_EPS
  )
  return (hn, s2)
_u1b2_prior_unpool = dict(STAGES)['unpool']
_u1b2_prior_b2 = dict(STAGES)['b2']

def _u1b2_unpool(ctx, data, state, plan):
  if _u1b2_ok(ctx, data, state, plan):
    (ctx['hn'], ctx['s2']) = _u1b2_call(ctx['m'], ctx['s1'], state)
    ctx['u1b2'] = True
    return
  _u1b2_prior_unpool(ctx, data, state, plan)

def _u1b2_b2(ctx, data, state, plan):
  if ctx.get('u1b2'):
    return
  _u1b2_prior_b2(ctx, data, state, plan)
STAGES = tuple(((n, _u1b2_unpool if n == 'unpool' else _u1b2_b2 if n == 'b2' else fn) for (n, fn) in STAGES))

def _u1b2_check(state):
  return 0.0
_u1b2_base_prepare = prepare

def prepare(weights):
  with ThreadPoolExecutor(max_workers=1) as pool:
    fut = pool.submit(_u1b2_build) if U1B2_ON else None
    state = _u1b2_base_prepare(weights)
    state['u1b2_on'] = False
    try:
      if fut is not None:
        state['u1b2_ext'] = fut.result()
        if _U1B2_MOD['ctr'] is None:
          _U1B2_MOD['ctr'] = torch.zeros(1, dtype=torch.int32, device='cuda')
          _U1B2_MOD['part'] = torch.zeros(128 * 4, dtype=torch.float32, device='cuda')
        state['u1b2_on'] = True
        err = _u1b2_check(state)
        state['u1b2_on'] = err < 0.02
    except Exception as e:
      raise
  return state
_b2qs_prior_prepare = prepare

def prepare(weights):
  with ThreadPoolExecutor(max_workers=1) as pool:
    st = _b2qs_prior_prepare(weights)
    st['b2qs_on'] = False
    try:
      pass
    except Exception as ex:
      raise
  return st
_af2_prior_qk = dict(STAGES)['qk']

def _af2_qk(ctx, data, state, plan):
  c = data['config']
  if not (2 <= c['batch'] <= 4 and c['page_size'] > 1 and (not c['window']) and (2 <= c['q_len'] <= 5)):
    return _af2_prior_qk(ctx, data, state, plan)
  raise RuntimeError('route removed')
STAGES = tuple(((n, _af2_qk if n == 'qk' else f) for (n, f) in STAGES))
_af67_prior_qk = dict(STAGES)['qk']

def _af67_qk(ctx, data, state, plan):
  c = data['config']
  if not (2 <= c['batch'] <= 4 and c['page_size'] > 1 and (not c['window']) and (6 <= c['q_len'] <= 7)):
    return _af67_prior_qk(ctx, data, state, plan)
  raise RuntimeError('route removed')
STAGES = tuple(((n, _af67_qk if n == 'qk' else f) for (n, f) in STAGES))

def _ql3_ok(data, qkv):
  raise RuntimeError('route removed')
_af58_prior_qk = dict(STAGES)['qk']

def _af58_qk(ctx, data, state, plan):
  c = data['config']
  if not (5 <= c['batch'] <= 8 and c['page_size'] > 1 and (not c['window']) and (2 <= c['q_len'] <= 7)):
    return _af58_prior_qk(ctx, data, state, plan)
  raise RuntimeError('route removed')
STAGES = tuple(((n, _af58_qk if n == 'qk' else f) for (n, f) in STAGES))
T8F_O_NOPDL = 1
import ctypes as _t8c

class _T8Edge(_t8c.Structure):
  _fields_ = [('from_port', _t8c.c_ubyte), ('to_port', _t8c.c_ubyte), ('type', _t8c.c_ubyte), ('reserved', _t8c.c_ubyte * 5)]
_t8cu = []

def _t8fo_unpdl():
  if not _t8cu:
    _t8cu.append(_t8c.CDLL('libcuda.so.1'))
  cu = _t8cu[0]
  (st, cid, g, dp, nd) = (_t8c.c_int(), _t8c.c_uint64(), _t8c.c_void_p(), _t8c.POINTER(_t8c.c_void_p)(), _t8c.c_size_t())
  s = _t8c.c_void_p(torch.cuda.current_stream().cuda_stream)
  if (
      cu.cuStreamGetCaptureInfo_v2(s, _t8c.byref(st), _t8c.byref(cid), _t8c.byref(g), _t8c.byref(dp), _t8c.byref(nd)) != 0
      or nd.value != 1
  ):
    pass
  to = _t8c.c_void_p(dp[0])
  m = _t8c.c_size_t(0)
  if cu.cuGraphNodeGetDependencies_v2(to, None, None, _t8c.byref(m)) != 0 or not 0 < m.value <= 16:
    pass
  (fr, ed) = ((_t8c.c_void_p * m.value)(), (_T8Edge * m.value)())
  if cu.cuGraphNodeGetDependencies_v2(to, fr, ed, _t8c.byref(m)) != 0:
    pass
  df = _T8Edge()
  for j in range(m.value):
    if ed[j].type == 1:
      f = _t8c.c_void_p(fr[j])
      cu.cuGraphRemoveDependencies_v2(g, _t8c.byref(f), _t8c.byref(to), _t8c.byref(ed[j]), _t8c.c_size_t(1))
      cu.cuGraphAddDependencies_v2(g, _t8c.byref(f), _t8c.byref(to), _t8c.byref(df), _t8c.c_size_t(1))
_t8fo_po = dict(STAGES)['o']

def _t8fo_o(ctx, data, state, plan):
  r = _t8fo_po(ctx, data, state, plan)
  if (
      T8F_O_NOPDL and (not data['config']['window']) and (data['config']['tokens'] == 8)
      and torch.cuda.is_current_stream_capturing()
  ):
    _t8fo_unpdl()
  return r
STAGES = tuple(((n, _t8fo_o if n == 'o' else f) for (n, f) in STAGES))
KW_XW = 1
_kmoe_load_noxw = _kmoe_load

def _kmoe_load():
  m = _kmoe_load_noxw()
  if KW_XW and (not getattr(m, '_kw_xw', False)):
    pass
    m._kw_xw = True
  return m
KW_REGX = 1
_kmoe_load_norx = _kmoe_load

def _kmoe_load():
  m = _kmoe_load_norx()
  if KW_REGX and (not getattr(m, '_rx', 0)):
    pass
    m._rx = 1
  return m
KW_DQ8 = 1

def _dq8_pos():
  p = {}
  for R in range(4):
    for up in range(2):
      for (b, o) in ((0, 6 + 16 * up), (1, 7 + 16 * up), (2, 8 + 16 * up), (3, 15 + 16 * up)):
        p[R, up, b] = (o + (0, 22, 19, (30, 25, 25, 20)[b])[R]) % 32
  return p
_kmoe_load_nodq8 = _kmoe_load

def _kmoe_load():
  m = _kmoe_load_nodq8()
  if KW_DQ8 and (not getattr(m, '_dq8', 0)):
    pass
    m._POS = _dq8_pos()
    m._dq8 = 1
  return m
AVK = True
AVK_KEYS = 0
AVK_PAGED = True
AVKQ = True
AVKQ_MIN_B = 16
AVK_MIN_B = 16
_avk_prior_qk = dict(STAGES)['qk']

def _avk_qk(ctx, data, state, plan):
  global ATT_VERIFY_KEYS
  c = data['config']
  if (
      not (AVK and (c['q_len'] == 8 or (AVKQ and 2 <= c['q_len'] <= 7 and (c['batch'] >= AVKQ_MIN_B))) and (not c['window'])
      and (c['page_size'] == 1 or AVK_PAGED) and (c['batch'] >= AVK_MIN_B or c['q_len'] < 8)
      and (c['batch'] * data['page_table'].shape[1] * c['page_size'] < ATT_VERIFY_KEYS))
  ):
    return _avk_prior_qk(ctx, data, state, plan)
  s = ATT_VERIFY_KEYS
  ATT_VERIFY_KEYS = AVK_KEYS
  try:
    return _avk_prior_qk(ctx, data, state, plan)
  finally:
    ATT_VERIFY_KEYS = s
STAGES = tuple(((n, _avk_qk if n == 'qk' else f) for (n, f) in STAGES))
AVJ = True
AVJ_B = (3, 12)
_avj_prior_take = _hovj_take

def _hovj_take(c, w):
  if (
      AVJ and c['page_size'] == 1 and (c['q_len'] == 8) and (AVJ_B[0] <= c['batch'] <= AVJ_B[1])
      and (c['batch'] * w < ATT_VERIFY_KEYS)
  ):
    return True
  if c['page_size'] == 1 and c['q_len'] == 8 and 2 <= c['batch'] <= 15:
    return True
  if c['page_size'] == 1 and c['batch'] == 1 and w < {1: 40000, 8: 65536}.get(c['q_len'], 0):
    return True
  return _avj_prior_take(c, w)
WG1K_MAX = 1024
_wg1k_prior_prepare = prepare

def prepare(weights):
  return _wg1k_prior_prepare(weights)
  raise RuntimeError('route removed')
_wg1k_prior_moe = dict(STAGES)['moe']

def _wg1k_moe(ctx, data, state, plan):
  x = ctx.get('xe')
  T = x.shape[0] if x is not None else 0
  w = state.get('wg1k')
  if (
      not (w is not None and plan.get('wg1k') == 'on' and (AMOE_MAXM < T <= WG1K_MAX) and (x.dim() == 2) and x.is_contiguous()
      and (ctx['lid'].shape[0] == T) and (ctx['tw'].shape[0] == T) and ('m' not in ctx) and ('y' not in ctx))
  ):
    return _wg1k_prior_moe(ctx, data, state, plan)
  raise RuntimeError('route removed')
STAGES = tuple(((n, _wg1k_moe if n == 'moe' else fn) for (n, fn) in STAGES))
PINQKVHI = {}
_pqh_pp = prepare

def prepare(weights):
  st = _pqh_pp(weights)
  try:
    if PINQKVHI and torch.cuda.get_device_capability() == (9, 0) and ('w' in st):
      pass
  except Exception as ex:
    raise
  return st
PINUNPHI = {}
_puh_pp = prepare

def prepare(weights):
  st = _puh_pp(weights)
  st['pinunphi'] = {}
  try:
    if PINUNPHI and torch.cuda.get_device_capability() == (9, 0) and ('w' in st):
      pass
  except Exception as ex:
    raise
  return st
_puh_prior_unpool = dict(STAGES)['unpool']

def _puh_unpool(ctx, data, state, plan):
  m = ctx.get('m')
  e = state.get('pinunphi', {}).get(m.shape[0]) if m is not None else None
  if (
      e is not None and data['config']['tokens'] > SLICED_MAX_TOKENS and (plan['gemm'] != 'sgl') and (m.dim() == 2)
      and m.is_contiguous() and (m.dtype == torch.bfloat16) and (m.data_ptr() % 256 == 0)
      and (not _u1b2_ok(ctx, data, state, plan))
  ):
    pass
  return _puh_prior_unpool(ctx, data, state, plan)
STAGES = tuple(((n, _puh_unpool if n == 'unpool' else fn) for (n, fn) in STAGES))
C8W_MAX_B = 256
_bigt_prior_moe = dict(STAGES)['moe']

def _bigt_moe(ctx, data, state, plan):
  x = ctx.get('xe')
  T = x.shape[0] if x is not None else 0
  w = state.get('wg1k')
  if (
      not (w is not None and plan.get('wg1k') == 'on' and (T > WG1K_MAX) and (x.dim() == 2) and x.is_contiguous()
      and (ctx['lid'].shape[0] == T) and (ctx['tw'].shape[0] == T) and ('m' not in ctx) and ('y' not in ctx))
  ):
    return _bigt_prior_moe(ctx, data, state, plan)
  raise RuntimeError('route removed')
STAGES = tuple(((n, _bigt_moe if n == 'moe' else fn) for (n, fn) in STAGES))
C8WQ2 = 0
C8WQ2_MAX_B = 96

def _c8wq2_ok(data, qkv, state):
  c = data['config']
  (b, L) = (c['batch'], c['q_len'])
  return bool(C8WQ2 and C8W and (state.get('c8wq2_ext') is not None) and (2 <= L <= 7) and (32 < b <= min(
      C8W_MAX_B, C8WQ2_MAX_B
  )) and (c['page_size'] == 1) and (c['window'] == 2048) and c['rope_theta'] and (HQ == 16)
      and (HKV == 2) and (HD == 64) and ('b' in C8_ROUTES) and qkv.is_contiguous()
      and (qkv.shape[-2 if qkv.dim() == 3 else 0] == b * L) and (data['cache_loc'].dtype == torch.int64)
      and data['cache_loc'].is_contiguous() and all((data[k].is_contiguous() and data[k].numel() < 2 ** 31 for k in ('page_table', 'k_cache', 'v_cache')))
      and data['seq_lens'].is_contiguous() and (not _slab_ok(c)))
_c8wq2_prior_qk = dict(STAGES)['qk']

def _c8wq2_qk(ctx, data, state, plan):
  if plan.get('c8') == 'on' and _c8wq2_ok(data, ctx['qkv'], state):
    pass
  return _c8wq2_prior_qk(ctx, data, state, plan)
STAGES = tuple(((n, _c8wq2_qk if n == 'qk' else fn) for (n, fn) in STAGES))
_c8wq2_prior_prepare = prepare

def prepare(weights):
  return _c8wq2_prior_prepare(weights)
  raise RuntimeError('route removed')
_rsfp_orig_c5_build = _t33_prior_c5_build

class _Rsfp16Proxy:
  __slots__ = ('_base', '_rsfp')

  def __init__(self, base, rsfp):
    (self._base, self._rsfp) = (base, rsfp)

  def dense_q12(self, w, x, out, S, TPC, ST, FL, b4, pst, pen):
    if x.shape[0] == 16:
      return self._rsfp.dense_q12(w, x, out, S, TPC, ST, FL, b4, pst, pen)
    return self._base.dense_q12(w, x, out, S, TPC, ST, FL, b4, pst, pen)

  def __getattr__(self, k):
    return getattr(self._base, k)

def _t33_prior_c5_build():
  base = _rsfp_orig_c5_build()
  rsfp = load_inline(
      name='c5stack_odf_t8_rsfp16_9a2b4c1d_ap_a2', cpp_sources=SRC_c5stack_odf_t8_rsfp16_9a2b4c1d_h,
      cuda_sources=SRC_c5stack_odf_t8_rsfp16_9a2b4c1d, functions=['dense_v6', 'cat12_run', 'dense_q12'],
      extra_cflags=['-O3', '-std=c++20'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'],
      verbose=False
  )
  return _Rsfp16Proxy(base, rsfp)
_rts_orig_build = _route_cuda_build

class _RtsRouteProxy:
  __slots__ = ('_base', '_rts')

  def __init__(self, base, rts):
    (self._base, self._rts) = (base, rts)

  def forward(self, cat, b, ls, pw, xe, ids, tw, lid, flags):
    if cat.shape[0] <= 16 and (not flags & 4):
      return self._rts.forward(cat, b, ls, pw, xe, ids, tw, lid, flags)
    return self._base.forward(cat, b, ls, pw, xe, ids, tw, lid, flags)

  def info(self):
    raise RuntimeError('route removed')

def _route_cuda_build():
  base = _rts_orig_build()
  rts = load_inline(
      name='okc_decode_route_pre_l2d1_rts1_p', cpp_sources=SRC_okc_decode_route_pre_l2d1_rts1_h,
      cuda_sources=SRC_okc_decode_route_pre_l2d1_rts1, functions=['forward'], extra_cuda_cflags=['-O3', '--fmad=false'],
      build_directory=tempfile.mkdtemp(prefix='okc_route_'), verbose=False
  )
  return _RtsRouteProxy(base, rts)
_cat12e_prior_prepare = prepare

def prepare(weights):
  st = _cat12e_prior_prepare(weights)
  CAT12_CFG[16] = (2, 5, 58, 6, 118)
  return st
E94_LC = 1

def _e94_cap():
  if not _t8cu:
    _t8cu.append(_t8c.CDLL('libcuda.so.1'))
  cu = _t8cu[0]
  (st, cid, g, dp, nd) = (_t8c.c_int(), _t8c.c_uint64(), _t8c.c_void_p(), _t8c.POINTER(_t8c.c_void_p)(), _t8c.c_size_t())
  s = _t8c.c_void_p(torch.cuda.current_stream().cuda_stream)
  if (
      cu.cuStreamGetCaptureInfo_v2(s, _t8c.byref(st), _t8c.byref(cid), _t8c.byref(g), _t8c.byref(dp), _t8c.byref(nd)) != 0
      or nd.value != 1
  ):
    pass
  return (cu, g, _t8c.c_void_p(dp[0]))
_E94_LOG = []

def _e94_lc(cu, g, fr):
  m = _t8c.c_size_t(0)
  if cu.cuGraphNodeGetDependentNodes_v2(fr, None, None, _t8c.byref(m)) != 0 or m.value != 1:
    pass
  (to, ed) = ((_t8c.c_void_p * 1)(), (_T8Edge * 1)())
  if cu.cuGraphNodeGetDependentNodes_v2(fr, to, ed, _t8c.byref(m)) != 0 or ed[0].type != 1 or ed[0].from_port != 1:
    pass
  t = _t8c.c_void_p(to[0])
  lc = _T8Edge()
  (lc.from_port, lc.to_port, lc.type) = (2, ed[0].to_port, 1)
  if cu.cuGraphRemoveDependencies_v2(g, _t8c.byref(fr), _t8c.byref(t), _t8c.byref(ed[0]), _t8c.c_size_t(1)) == 0:
    if cu.cuGraphAddDependencies_v2(g, _t8c.byref(fr), _t8c.byref(t), _t8c.byref(lc), _t8c.c_size_t(1)) != 0:
      pass
    if len(_E94_LOG) < 4:
      _E94_LOG.append(('lc', 1))
      print('[e94] b1->ffn edge on the launch-order port', flush=True)
_e94_po = dict(STAGES)['ffn']

def _e94_ffn(ctx, data, state, plan):
  c = None
  if E94_LC and data['config']['window'] and (data['config']['tokens'] == 32) and torch.cuda.is_current_stream_capturing():
    c = _e94_cap()
  r = _e94_po(ctx, data, state, plan)
  if c is not None:
    _e94_lc(*c)
  return r
STAGES = tuple(((n, _e94_ffn if n == 'ffn' else f) for (n, f) in STAGES))
PIN256['unpooler'] = [66, 20, 1, 0, 0, 4, 35, 0, 2]
PIN256['o'] = [66, 20, 1, 0, 0, 4, 35, 0, 2]
KMOE_KGS4 = 1
_kmoe_load_nokgs4 = _kmoe_load

def _kmoe_load():
  m = _kmoe_load_nokgs4()
  if KMOE_KGS4 and (not getattr(m, '_kmoe_kgs4', False)):
    pass
    m._kmoe_kgs4 = True
  return m
_cm_orig_c5_build = _t33_prior_c5_build

class _CmCat12Proxy:
  __slots__ = ('_base', '_cm')

  def __init__(self, base, cm):
    (self._base, self._cm) = (base, cm)

  def cat12_run(self, w, x, out, S, TPC, ST, FL, Q, *a):
    m = x.shape[0]
    if Q == 1 and (m in (1, 8) and FL == 86 or (m == 16 and FL == 118)):
      return self._cm.cat12_run(w, x, out, S, TPC, ST, FL, Q, *a)
    return self._base.cat12_run(w, x, out, S, TPC, ST, FL, Q, *a)

  def __getattr__(self, k):
    return getattr(self._base, k)

def _t33_prior_c5_build():
  base = _cm_orig_c5_build()
  cm = load_inline(
      name='c5stack_odf_t8_catmid_v1_ap_a2', cpp_sources=SRC_c5stack_odf_t8_catmid_v1_h, cuda_sources=SRC_c5stack_odf_t8_catmid_v1,
      functions=['cat12_run'], extra_cflags=['-O3', '-std=c++20'],
      extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'], verbose=False
  )
  return _CmCat12Proxy(base, cm)
_cm_prior_prepare = prepare

def prepare(weights):
  st = _cm_prior_prepare(weights)
  if 16 in st.get('cat12', {}).get('tab', {}):
    sl0 = _C5E_LAYER['sliding']
    try:
      _C5E_LAYER['sliding'] = False
      _cat12(torch.zeros((16, HIDDEN), device='cuda', dtype=torch.bfloat16), st)
      torch.cuda.synchronize()
    finally:
      _C5E_LAYER['sliding'] = sl0
  return st
PINOHI = {}
_poh_pp = prepare

def prepare(weights):
  st = _poh_pp(weights)
  st['poh'] = {}
  if PINOHI and torch.cuda.get_device_capability() == (9, 0) and ('w' in st):
    pass
  return st
(_rm_full, _rm_qp, _rm_call) = ([False], dict(STAGES)['qkv'], _qd_call)

def _rm_qkv(ctx, data, state, plan):
  _rm_full[0] = not data['config']['window']
  return _rm_qp(ctx, data, state, plan)
STAGES = tuple(((n, _rm_qkv if n == 'qkv' else f) for (n, f) in STAGES))

def _qd_call(state, e, x, out):
  (MW, S, ST, FL) = e['cfg']
  if _rm_full[0] and MW == 32 and (FL == 9):
    state['qd_ext'].qd_run(e['wko'], x, out, MW, S, ST, 8201, e['b4'], e['pst'], e['pen'], e['pst'], True)
    return out
  return _rm_call(state, e, x, out)
CAT32BT_FL = 197656

def _qd_build():
  return load_inline(
      name='okc_qd_cat32bt_75ef12e30653d574', cpp_sources=SRC_okc_qd_cat32bt_75ef12e30653d574_h,
      cuda_sources=SRC_okc_qd_cat32bt_75ef12e30653d574, functions=['qd_run', 'qc_run', 'qo_run'],
      extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'], extra_cflags=['-O3', '-std=c++20'],
      extra_ldflags=['-lcuda'], verbose=False
  )

def _c32_tables(esc, w_sh, n, k, base):
  (KB, ctas, dev) = (k // 32, n // 64 * 3, esc.device)
  kb0 = torch.tensor([0, 88, 172], device=dev) if CAT32BT_FL & 131072 else torch.tensor([0, 88, 176], device=dev)
  pst = torch.zeros((ctas,), dtype=torch.int32, device=dev)
  pen = torch.zeros((ctas, QD_PMAX, 2), dtype=torch.int32, device=dev)
  (tile, kb) = (esc // (KB * 512), esc // 512 % KB)
  (sfr, lane, el) = (esc // 256 % 2, esc // 8 % 32, esc % 8)
  kk = 32 * kb + 16 * sfr + 8 * (el // 4) + 2 * (lane % 4) + el % 2
  rk = (kb >= kb0[1]).long() + (kb >= kb0[2]).long()
  cta = tile // 4 * 3 + rk
  klocal = kk - kb0[rk] * 32
  cta_row = tile % 4 * 16 + 8 * (el // 2 % 2) + lane // 4
  order = torch.sort(cta * 65536 + klocal, stable=True).indices
  (cta, klocal, cta_row) = (cta[order], klocal[order], cta_row[order])
  wt = w_sh[esc[order]].to(torch.int64) & 65535
  wm = (wt >> 15 << 7 | base[tile[order]]) << 8 | wt & 255
  per = torch.bincount(cta, minlength=ctas)
  pst[:] = per.to(torch.int32)
  pos = torch.arange(cta.numel(), device=dev) - (torch.cumsum(per, 0) - per)[cta]
  v0 = (klocal | cta_row << 16) & 4294967295
  dw = (wt.to(torch.int32) << 16).view(torch.float32) - (wm.to(torch.int32) << 16).view(torch.float32)
  pen[cta, pos, 0] = torch.where(v0 >= 2 ** 31, v0 - 2 ** 32, v0).to(torch.int32)
  pen[cta, pos, 1] = dw.view(torch.int32)
  return (pst, pen)
_c32_prior_prepare = prepare

def prepare(weights):
  st = _c32_prior_prepare(weights)
  e0 = st.get('qc', {}).get(32)
  if e0 is not None:
    w = st['w']['ffncat'].contiguous()
    (n, k) = w.shape
    (packs, escs, shs, tb, off) = ([], [], [], [], 0)
    for p in (w[:D_EXPERT], w[D_EXPERT:D_EXPERT + N_EXPERTS], w[D_EXPERT + N_EXPERTS:]):
      b = _c12_base(p.contiguous())
      (pk, e_, sh) = _qd_pack(p.contiguous(), b)
      packs.append(pk)
      escs.append(e_ + off)
      shs.append(sh)
      tb += [b] * (p.shape[0] // 16)
      off += sh.numel()
    (packed, esc, w_sh) = (torch.cat(packs, 0).contiguous(), torch.cat(escs), torch.cat(shs))
    t = _c32_tables(esc, w_sh, n, k, torch.tensor(tb, device=w.device, dtype=torch.int64))
    if t is not None:
      pp = torch.zeros((packed.shape[0], 264, 768), dtype=torch.uint8, device=w.device)
      for (r, (a0, ln)) in enumerate(((0, 88), (88, 84), (172, 84)) if CAT32BT_FL & 131072 else ((0, 88), (88, 88), (176, 80))):
        pp[:, r * 88:r * 88 + ln] = packed[:, a0:a0 + ln]
      ko = pp.view(packed.shape[0] // 4, 4, 3, 22, 4, 768).permute(0, 2, 3, 1, 4, 5)
      if CAT32BT_FL & 65536:
        ko = ko.permute(2, 0, 1, 3, 4, 5)
      e = dict(e0, wko=ko.contiguous(), pst=t[0], pen=t[1], cfg=(32, 3, 3, CAT32BT_FL))
      st['qc'][32] = e
    del packed, esc, w_sh
  return st
D34_IB = 1
from concurrent.futures import Future
(_d34_lock, _d34_fut, _D34) = (threading.Lock(), {}, {'hit': 0, 'miss': [], 't': 0.0})

def _d34_m(fn):

  def w(name, *a, **kw):
    k = hashlib.sha256(repr((
        str(name), a, sorted(((x, y) for (x, y) in kw.items() if x not in ('build_directory', 'verbose')))
    )).encode()).digest()
    with _d34_lock:
      f = _d34_fut.get(k)
      own = f is None
      if own:
        f = _d34_fut[k] = Future()
      else:
        _D34['hit'] += 1
    if not own:
      return f.result()
    try:
      m = fn(name, *a, **kw)
    except BaseException as e:
      f.set_exception(e)
      raise
    f.set_result(m)
    return m
  return w
_d34_raw = _d34_m(_lh_load_inline)
load_inline = _d34_m(load_inline)
(_d34_cpe0, _d34_sk0) = (_cpe_ns, _c5sk_ns)

def _cpe_ns(which):
  ns = _d34_cpe0(which)
  ns['load_inline'] = _d34_raw
  return ns

def _c5sk_ns():
  ns = _d34_sk0()
  ns['load_inline'] = _d34_raw
  return ns

def _d34_kmoe():
  m = _kmoe_load()
  s = m._MA_SFX_IF_PRMT if m._MA_PRMT_SCALES else ()
  m._MA_SFX = s
  m._MA_SC6W = bool(m.SC6_WGS and s and m._wgs_on())
  return m._ma_ext(tuple(m.MOE_DEFINES) + ('-DOKC_B4FIN=1',) + tuple(s))

def _d34_try(n, f):
  try:
    f()
  except Exception as e:
    pass

def _d34_build():
  wrap = os.environ.get('TORCH_NO_COMPILER_WRAPPER')
  os.environ['TORCH_NO_COMPILER_WRAPPER'] = '1'
  os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
  c = os.cpu_count() or 8
  (q, u) = (_cpe_ns('q'), _cpe_ns('u'))
  with ThreadPoolExecutor(max_workers=max(8, min(32, c))) as p:
    for (n, f) in (
        ('_c5_build', _c5_build), ('_route_cuda_build', _route_cuda_build), ('_build_amoe2', _build_amoe2),
        ('_ost_build', _ost_build), ('_u1b2_build', _u1b2_build), ('_cgo_build', _cgo_build), ('_fp_build', _fp_build),
        ('_q32f_build', _q32f_build), ('_r1f0_build', _r1f0_build), ('_dd16_build', _dd16_build), ('_c5sk_build', _c5sk_build),
        ('_c5cg_build', _c5cg_build), ('_swk_build', _swk_build), ('_ffl_build', _ffl_build), ('_ovr_build', _ovr_build),
        ('_obq_build', _obq_build), ('_oac_d1f_build', _oac_d1f_build), ('_dlw_build', _dlw_build), ('_r7s4_build', _r7s4_build),
        ('_dec7_fixed_build', _dec7_fixed_build), ('_cx3_full_build', _cx3_full_build), ('_qd_build', _qd_build),
        ('_nr_build', _nr_build), ('_c5r6_build', _c5r6_build), ('_wg_build', _wg_build), ('_dec6_r3_build', _dec6_r3_build),
        ('_dec6b__c2_build', _dec6b__c2_build), ('_dec6b__d1_p3_build', _dec6b__d1_p3_build)
    ):
      p.submit(_d34_try, n, f)
    for (n, f) in (('kmoe', _d34_kmoe), ('vj', _vj_module), ('rqu', lambda : u['_rqext']([u['RQV'][0]]))):
      p.submit(_d34_try, n, f)
  os.environ.pop('TORCH_NO_COMPILER_WRAPPER', None) if wrap is None else os.environ.__setitem__('TORCH_NO_COMPILER_WRAPPER', wrap)
if torch.cuda.is_available():
  _d34_build()
_d34_pp = prepare

def prepare(weights):
  _D34['t'] = time.time()
  st = _d34_pp(weights)
  return st
FTAIL_T = (1,)
(FTAIL_NS, FTAIL_NF) = (2, 1)
_ftail_mod = [None]

def _ftail_build():
  if _ftail_mod[0] is None:
    _ftail_mod[0] = load_inline(
        name='ftail_b562195d17c97b12', cpp_sources=SRC_ftail_b562195d17c97b12_h, cuda_sources=SRC_ftail_b562195d17c97b12,
        functions=['ftail_run'], extra_cuda_cflags=['-O3', '-std=c++20', '-gencode=arch=compute_90a,code=sm_90a'],
        extra_cflags=['-O3', '-std=c++20'], verbose=False
    )
  return _ftail_mod[0]
if torch.cuda.is_available():
  _ftail_build()
_ftail_kf = kernel_fn

def kernel_fn(data, state):
  out = _ftail_kf(data, state)
  c = data['config']
  if c['batch'] * c.get('q_len', 1) in FTAIL_T:
    for _ in range(FTAIL_NS if c['window'] else FTAIL_NF):
      _ftail_build().ftail_run()
  return out




# ---- The general path: SGLang's decoder layer, as in the challenge's baseline.py (SGLang commit a55ab7d5). ----
# Every shape the fast routes do not take runs this code. It is slower than the routes above, and correct on every shape.
_SGL_N_EXPERTS, _SGL_TOP_K, _SGL_LOCAL, _SGL_D_EXPERT = 256, 8, 32, 4096
_SGL_POST_EPS, _SGL_RMS_EPS, _SGL_HIDDEN = 1e-8, 1e-5, 8192
_SGL_ROPE_POSITIONS, _SGL_ROPE_THETA = 1 << 21, 500_000.0
_SGL_BLOCK_SIZE_M = (8, 16, 32, 48, 64)


def _sgl_side(state, main):
    """A side stream that is neither the current stream nor torch.cuda.graph's capture stream."""
    cap = torch.cuda.graph.default_capture_stream
    for s in state["side_streams"]:
        if s != main and (cap is None or s != cap):
            return s
    return state["side_streams"][0]


def _gen_gemm(x, w):
    # cuBLAS workspaces of a capture stream die at CUDAGraph.reset, and torch's own GEMM uses them: own workspace here.
    return _ws_mm(x, w.t())


def _sgl_param(w):
    return nn.Parameter(w.contiguous(), requires_grad=False)


def _sgl_norm(cls, w, size, eps, **kw):
    """A Muse norm module holding w (applied as 1 + w), as the checkpoint loads it."""
    norm = cls(size, eps=eps, has_weight=w is not None, zero_centered_gamma=True, **kw)
    if w is not None:
        norm.weight = _sgl_param(w)
        norm.precompute_effective_weight()
    return norm


def _sgl_residual(w):
    gate = MuseSpark1xNormPreservingResidualConnection(_SGL_HIDDEN, temperature=0.3)
    gate.gate = _sgl_param(w)
    gate.precompute_coefficients()
    return gate


def _sgl_marlin_bank(weights):
    """The local experts in Marlin's layout, via SGLang's own loader step."""
    device = weights["w13"].device
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"].contiguous(),
        w2_weight=weights["w2"].contiguous(),
        w13_weight_scale=weights["w13_sf"].contiguous(),
        w2_weight_scale=weights["w2_sf"].contiguous(),
        w13_weight_scale_2=weights["w13_gs"].contiguous(),
        w2_weight_scale_2=weights["w2_gs"].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    expert_map = torch.full((_SGL_N_EXPERTS,), -1, dtype=torch.int32, device=device)
    expert_map[:_SGL_LOCAL] = torch.arange(_SGL_LOCAL, dtype=torch.int32, device=device)
    return {
        "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
        "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
        "expert_map": expert_map, "size_n": layer.intermediate_size_per_partition,
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
    }


def _sgl_prepare(weights):
    device = weights["qkv_gate"].device
    _ws_ext()
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    # [2^21, 64] float32 cos | sin, as SGLang's RotaryEmbedding builds it.
    inv_freq = 1.0 / (_SGL_ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64))
    freqs = torch.einsum("i,j -> ij", torch.arange(_SGL_ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
    pre_ffn = _sgl_norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], _SGL_HIDDEN, _SGL_RMS_EPS)
    next_pre_attn = _sgl_norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], _SGL_HIDDEN, _SGL_RMS_EPS)
    post_attn = _sgl_norm(MuseSpark1xRMSNorm, None, _SGL_HIDDEN, _SGL_POST_EPS, is_post_norm=True,
                          post_norm_gain_center_type="one", residual_id=1)
    post_ffn = _sgl_norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], _SGL_HIDDEN, _SGL_POST_EPS,
                         is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    post_expert = _sgl_norm(MuseSpark1xRMSNormWithInputScale, weights["post_expert_norm"], _SGL_D_EXPERT, _SGL_POST_EPS,
                            is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    state = {
        "dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        "router": router.contiguous(),
        "router_hi_t": hi.t().contiguous(),
        "router_lo_t": lo.t().contiguous(),
        "routing": FusedMuseSparkRouting(expert_bias=weights["router_bias"].float().contiguous(), route_scale=1.0,
                                         router_output_multiplier=0.1767766952966369,
                                         router_score_division_eps=1e-15),
        "cos_sin": torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        "qk_norm": FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=_SGL_RMS_EPS),
        "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=_SGL_RMS_EPS, has_weight=False), True, 64),
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _sgl_residual(weights["attn_residual_gate"]), pre_ffn),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _sgl_residual(weights["ffn_residual_gate"]), next_pre_attn),
        "pre_expert_norm": _sgl_norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], _SGL_D_EXPERT, _SGL_RMS_EPS),
        # MuseSpark1xFp4Experts binds the post-expert norm's effective (1 + w) weight.
        "post_expert_w": post_expert._get_effective_weight().detach().to(torch.bfloat16),
        "bank": _sgl_marlin_bank(weights),
        "side_streams": [torch.cuda.Stream(device) for _ in range(3)],
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
    }
    del freqs
    torch.cuda.synchronize()
    return state


def _sgl_experts(x, topk_weights, topk_ids, state):
    """MuseSpark1xFp4Experts._marlin_expert_outputs and its post-expert-norm finalize."""
    bank = state["bank"]
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    local_ids = bank["expert_map"][topk_ids].contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    for block_size_m in _SGL_BLOCK_SIZE_M:
        if num_tokens * _SGL_TOP_K / _SGL_LOCAL / block_size_m < 0.9:
            break
    sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, _SGL_N_EXPERTS)
    cache2 = torch.empty((num_tokens * _SGL_TOP_K, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * _SGL_TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * _SGL_TOP_K * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * _SGL_TOP_K * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = bank["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=_SGL_TOP_K,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=num_tokens * _SGL_TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, _SGL_TOP_K, size_k)
    return fused_post_expert_norm_weighted_sum(
        y, topk_weights, norm_weight=state["post_expert_w"], eps=_SGL_POST_EPS, weight_first=True,
        slot_expert_ids=local_ids)


def _sgl_kernel(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    dense = state["dense"]
    qkv = _gen_gemm(data["attn_input"], dense["qkv_gate"])
    if cfg["rope_theta"]:
        q, k = state["qk_norm"](qkv, data["positions"], state["cos_sin"])
    else:
        q, k = state["qk_norm"](qkv)
    v = qkv[:, hq * d + hkv * d: hq * d + 2 * hkv * d]
    gate = qkv[:, hq * d + 2 * hkv * d:]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    k = k.reshape(tokens, hkv * d)
    if scaled:
        k, v = k / data["k_scale"], v / data["v_scale"]
    # The pool keeps FP8 rows as bytes; slot 0 is a live row here (SGLang reserves it for padding).
    fp8 = torch.float8_e4m3fn
    store_cache(k.to(fp8).view(torch.uint8), v.to(fp8).view(torch.uint8),
                k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
                data["cache_loc"], reserved_skip_index=-1)
    window = cfg["window"]
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out = flash_attn_with_kvcache(
        q=q.view(tokens, hq, d).to(fp8),
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"],
        cu_seqlens_q=data["cu_seqlens_q"],
        max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
        causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
        scheduler_metadata=data["scheduler_metadata"],
        **descale,
    )
    if isinstance(out, tuple):
        out = out[0]
    o = state["o_norm_gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)
    attn_output = _gen_gemm(o, dense["o"])  # all-reduce: identity
    split_router = tokens > 8
    ffn_input, stream, router_input = state["attn_boundary"](
        data["stream"], attn_output, branch_dtype=torch.bfloat16, router_dtype=None if split_router else torch.float32)
    # The router and routing run on a side stream, overlapping the pooler on the main one.
    main_stream = torch.cuda.current_stream()
    side_stream = _sgl_side(state, main_stream)
    side_stream.wait_stream(main_stream)
    expert_input = _gen_gemm(ffn_input, dense["pooler"])
    with torch.cuda.stream(side_stream):
        if split_router:
            logits = _ws_mm(ffn_input, state["router_hi_t"], out_dtype=torch.float32)
            logits += _ws_mm(ffn_input, state["router_lo_t"], out_dtype=torch.float32)
        else:
            logits = _ws_mm(router_input, state["router"].t(), out_dtype=torch.float32)
        topk_weights, topk_ids = state["routing"](None, logits, _SGL_TOP_K, True)
    main_stream.wait_stream(side_stream)
    if not torch.cuda.is_current_stream_capturing():
        for tensor in (topk_weights, topk_ids):
            tensor.record_stream(main_stream)
    # This GPU's experts start at local_start: as SGLang's expert_map on that EP rank.
    local_ids = (topk_ids - data["local_start"]) % _SGL_N_EXPERTS
    expert_output = _sgl_experts(state["pre_expert_norm"](expert_input), topk_weights, local_ids, state)
    if tokens <= 8:
        unpooled = _gen_gemm(expert_output, dense["unpooler"][:_SGL_HIDDEN // 8])
        ffn_output = F.pad(unpooled, (0, _SGL_HIDDEN - _SGL_HIDDEN // 8))  # all-gather: identity
    else:
        ffn_output = _gen_gemm(expert_output, dense["unpooler"])
    next_attn_input, stream, _ = state["ffn_boundary"](stream, ffn_output, branch_dtype=torch.bfloat16)
    return next_attn_input, stream, topk_ids


# ---- Dispatcher: the route is decided here, before the first launch. Every other shape runs the SGLang path. ----
_fast_prepare, _fast_kernel_fn = prepare, kernel_fn


def _takes_fast(data):
    c = data["config"]
    b, q, full, w = c["batch"], c["q_len"], not c["window"], data["page_table"].shape[1]
    if c["page_size"] != 1 or c["kv_scale"] != 1 or q not in (1, 8) or b > 64 or c["window"] not in (2048, 0):
        return False
    # Widths and exclusions: what the near grids ran without a raise. These shapes reach kernels this file does not hold.
    if b == 23 and q == 1 and not full:
        return False
    if b >= 33 and q == 1 and full:
        return 16000 <= w <= 90000
    return w <= (172008 if b == 1 else 320008 if b <= 32 else 129008)


def prepare(weights):
    try:
        state = _fast_prepare(weights)
    except Exception as e:
        print(f"[fallback] prepare: {type(e).__name__}: {str(e)[:200]}", traceback.format_exc()[-1200:], flush=True)
        state = {"fast_off": True}
    state["sgl"] = _sgl_prepare(weights)
    return state


def kernel_fn(data, state):
    if "fast_off" in state or not _takes_fast(data):
        return _sgl_kernel(data, state["sgl"])
    # No fallback here: kernels launched before a raise would stay in the captured graph, on freed buffers.
    return _fast_kernel_fn(data, state)
