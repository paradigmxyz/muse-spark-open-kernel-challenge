# okc: problem=muse_decode_layer
_NOTICE = ("""Third-party code in this file, with changes:
SGLang (https://github.com/sgl-project/sglang), image lmsysorg/sglang:dev-muse-spark-open id sha256:8cfc5a72cb29, kernels/jit/csrc/muse_spark_v12/norm_residual.cuh sha256 c227348c4d705183d377ac623a62b1ed6957eb8832fb0508f4ac99f1aa3cb0c8 and fused Triton kernels. Copyright 2023-2024 SGLang Team. Apache-2.0.
vjeux/okc-2026 commit f35a41ee1c13e316dabbf772830d47b23b453393, muse_attention_decode.py, muse_bf16_proj.py. Copyright (c) 2026 vjeux. Apache-2.0.
chenwainuo/okc commit 3d418e1625f6de2075b5684a27ddbc3d1442422d, muse_bf16_proj/submission.py. Copyright (c) chenwainuo. Apache-2.0.
alygg77, kernels/muse_decode_layer.py commit 6cae49a. Apache-2.0.
Apache License, Version 2.0: http://www.apache.org/licenses/LICENSE-2.0
NathenFernandes/muse-bf16-proj commit 86aff75e6aca72511bf9b41b6dc190bf1e763373, submission.py. MIT License. Copyright (c) 2026 NathenFernandes.
Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, """
"""subject to the following conditions:
The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION """
"""WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.""")
FB = set()
from functools import lru_cache
import concurrent.futures
import hashlib
import os
import re
import types
import torch
import triton
import triton.language as tl
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sgl_kernel.scalar_type import scalar_types
from torch import nn
from torch.utils.cpp_extension import load_inline
from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.gemm.hopper_bf16_gemv import hopper_bf16_gemv, use_hopper_bf16_gemv
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_muse_spark_routing import FusedMuseSparkRouting
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.norm_residual import _cluster_size_for_shape, fused_norm_residual
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
    _post_expert_norm_weighted_sum_kernel,
)
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import _triton_config
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
import flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk as _wsk_mod
from flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk import WarpSplitKTactic
from cutlass.cute.runtime import from_dlpack
def _declarations(cuda_text, functions):
  out = ""
  for name in functions:
    found = re.search(r"^(?!static\b)(\w[\w:<>, ]*[\s*&])" + name + r"(\([^{;]*\))\s*\{", cuda_text, re.M)
    out += found.group(1) + name + found.group(2) + ";\n"
  return out
def expand_wgmma_operands(cuda):
  return re.sub(r'(?P<head>%|"\+f"\(\w+\[)(?P<first>\d+)(?P<tail>\]\)|)(?P<sep>, ?)\.\.\.(?P=sep)(?P=head)(?P<last>\d+)(?P=tail)',
                lambda m: m["sep"].join(m["head"] + str(i) + m["tail"] for i in range(int(m["first"]), int(m["last"]) + 1)),
                cuda)
_CU_include = r"""
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>
#include <cooperative_groups.h>
"""
_CU_NormResidualParams = r"""
struct NormResidualParams {
  const void* __restrict__ branch;
  const void* __restrict__ stream;
  void* __restrict__ output;
  void* __restrict__ new_stream;
  void* __restrict__ router_out;
  const void* __restrict__ post_weight;
  const void* __restrict__ pre_weight;
  const void* __restrict__ alpha;
  const void* __restrict__ beta;
  float post_eps;
  float pre_eps;
  int num_rows;
  bool gate_channel_wise;
  bool has_pre_weight;
  bool pre_norm_bf16;
};
"""
_CU_round_bf16 = r"""
inline constexpr int kVec = 8;
inline constexpr int kFVec = kMaxVecBytes >= 32 ? kVec : kVec / 2;
inline constexpr int kFParts = kVec / kFVec;
inline constexpr int kPairs = kVec / 2;
inline constexpr int kFPairs = kFVec / 2;
SGL_DEVICE fp32x2_t round_bf16(fp32x2_t v) {
  return cast<fp32x2_t>(cast<bf16x2_t>(v));
}
"""
_CU_npw_ld = r""" // lint: ok E12
#if NPW_MODULE
__device__ __forceinline__ uint4 npw_ld(const void* p, int64_t i) {
  uint4 v;
  asm volatile("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(reinterpret_cast<const uint4*>(p) + i));
  return v;
}
__device__ __forceinline__ uint4 npw_ldcg(const void* p, int64_t i) {
  uint4 v;
  asm volatile("ld.global.cg.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(reinterpret_cast<const uint4*>(p) + i));
  return v;
}
__device__ __forceinline__ uint32_t npw_ld1(const void* p) {
  uint32_t v;
  asm volatile("ld.global.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
#endif
template <
    int64_t kHidden,
    int kNumThreads,
    bool kUsePDL,
    bool kPrefetchWeights,
    bool kPostNormIsInputScale,
    bool kHasRouter,
    bool kPostWeight,
    bool kGate,
    int kRes = 0>
__global__ void __launch_bounds__(kNumThreads)
#if NPW_MODULE
    muse_spark_npw_residualnpw_kernel(const __grid_constant__ NormResidualParams params) {
#else
    muse_spark_nh_residual_kernel(const __grid_constant__ NormResidualParams params) {
#endif
  using namespace device;
  using namespace device::norm_residual;
  constexpr int kPacks = kHidden / (kNumThreads * kVec);
  constexpr int kNumWarps = kNumThreads / kWarpThreads;
  constexpr int kPreSlots = kPrefetchWeights ? kPacks : 1;
  static_assert(kHidden % (kNumThreads * kVec) == 0);
  using BF16Vec = AlignedVector<bf16x2_t, kPairs>;
  using F32Vec = AlignedVector<fp32x2_t, kFPairs>;
  const int64_t base = static_cast<int64_t>(blockIdx.x) * kHidden;
  const auto branch = static_cast<const bf16_t*>(params.branch) + base;
  const auto stream = static_cast<const fp32_t*>(params.stream) + base;
  const auto out = static_cast<bf16_t*>(params.output) + base;
  const auto new_stream = static_cast<fp32_t*>(params.new_stream) + base;
  const auto router = static_cast<fp32_t*>(params.router_out) + (kHasRouter ? base : 0);
  const auto post_weight = static_cast<const bf16_t*>(params.post_weight);
  const auto pre_weight = static_cast<const bf16_t*>(params.pre_weight);
  const auto alpha_ptr = static_cast<const fp32_t*>(params.alpha);
  const auto beta_ptr = static_cast<const fp32_t*>(params.beta);
  __shared__ float smem[kNumWarps == 1 ? 1 : 2 * kNumWarps];
  const bool channel_wise = kGate && params.gate_channel_wise;
  const bool has_pre_weight = params.has_pre_weight;
  const bool pre_bf16 = params.pre_norm_bf16;
  fp32x2_t vals[kPacks][kPairs];
  fp32x2_t post_w[kPostWeight ? kPacks : 1][kPairs];
  F32Vec stream_v[kPacks][kFParts];
  F32Vec alpha_pf[kPreSlots][kFParts], beta_pf[kPreSlots][kFParts];
  BF16Vec pre_w_pf[kPreSlots];
  PDLWaitPrimary<kUsePDL>();
  float sum_sq = 0.0f;
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int idx = threadIdx.x + p * kNumThreads;
    BF16Vec branch_v;
    branch_v.load(branch, idx);
    if constexpr (kRes == 2) {
      AlignedVector<fp16x2_t, kPairs> h;
      h.load(params.stream, static_cast<int64_t>(blockIdx.x) * (kHidden / kVec) + idx);
#pragma unroll
      for (int q = 0; q < kPairs; ++q) stream_v[p][q / kFPairs][q % kFPairs] = cast<fp32x2_t>(h[q]);
    } else {
#pragma unroll
      for (int j = 0; j < kFParts; ++j)
        stream_v[p][j].load(stream, idx * kFParts + j);
    }
    if constexpr (kPrefetchWeights) {
      if (has_pre_weight) pre_w_pf[p].load(pre_weight, idx);
      if constexpr (kGate) {
        if (channel_wise) {
#pragma unroll
          for (int j = 0; j < kFParts; ++j) {
            alpha_pf[p][j].load(alpha_ptr, idx * kFParts + j);
            beta_pf[p][j].load(beta_ptr, idx * kFParts + j);
          }
        }
      }
    }
    if constexpr (kPostWeight) {
      BF16Vec weight_v;
      weight_v.load(post_weight, idx);
#pragma unroll
      for (int q = 0; q < kPairs; ++q)
        post_w[p][q] = cast<fp32x2_t>(weight_v[q]);
    }
#pragma unroll
    for (int q = 0; q < kPairs; ++q) {
      auto v = cast<fp32x2_t>(branch_v[q]);
      if constexpr (kPostNormIsInputScale && kPostWeight) {
        v.x *= post_w[p][q].x;
        v.y *= post_w[p][q].y;
        v = round_bf16(v);
      }
      vals[p][q] = v;
      sum_sq = fmaf(v.x, v.x, sum_sq);
      sum_sq = fmaf(v.y, v.y, sum_sq);
    }
  }
  sum_sq = cta::reduce_sum<kNumThreads>(sum_sq, smem);
  const float post_rstd = math::rsqrt(sum_sq / kHidden + params.post_eps);
  fp32x2_t gate_a = {1.0f, 1.0f};
  fp32x2_t gate_b = {1.0f, 1.0f};
  if constexpr (kGate) {
    if (!channel_wise) {
      gate_a.x = gate_a.y = *alpha_ptr;
      gate_b.x = gate_b.y = *beta_ptr;
    }
  }
  float pre_sum_sq = 0.0f;
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int idx = threadIdx.x + p * kNumThreads;
    F32Vec alpha_v[kFParts], beta_v[kFParts];
    if constexpr (kGate) {
      if (channel_wise) {
#pragma unroll
        for (int j = 0; j < kFParts; ++j) {
          if constexpr (kPrefetchWeights) {
            alpha_v[j] = alpha_pf[p][j];
            beta_v[j] = beta_pf[p][j];
          } else {
            alpha_v[j].load(alpha_ptr, idx * kFParts + j);
            beta_v[j].load(beta_ptr, idx * kFParts + j);
          }
        }
      }
    }
    F32Vec new_stream_v[kFParts];
#pragma unroll
    for (int q = 0; q < kPairs; ++q) {
      const int h = q / kFPairs;
      const int l = q % kFPairs;
      fp32x2_t normed_b = vals[p][q];
      normed_b.x *= post_rstd;
      normed_b.y *= post_rstd;
      if constexpr (!kPostNormIsInputScale && kPostWeight) {
        normed_b.x *= post_w[p][q].x;
        normed_b.y *= post_w[p][q].y;
      }
      normed_b = round_bf16(normed_b);
      const fp32x2_t s = stream_v[p][h][l];
      fp32x2_t new_s;
      if constexpr (kGate) {
        const fp32x2_t ga = channel_wise ? alpha_v[h][l] : gate_a;
        const fp32x2_t gb = channel_wise ? beta_v[h][l] : gate_b;
        new_s.x = ga.x * s.x + gb.x * normed_b.x;
        new_s.y = ga.y * s.y + gb.y * normed_b.y;
      } else {
        new_s.x = s.x + normed_b.x;
        new_s.y = s.y + normed_b.y;
      }
      new_stream_v[h][l] = new_s;
      const fp32x2_t pre_v = pre_bf16 ? round_bf16(new_s) : new_s;
      vals[p][q] = pre_v;
      pre_sum_sq = fmaf(pre_v.x, pre_v.x, pre_sum_sq);
      pre_sum_sq = fmaf(pre_v.y, pre_v.y, pre_sum_sq);
    }
    if constexpr (kRes == 1) {
      AlignedVector<fp16x2_t, kPairs> h;
#pragma unroll
      for (int q = 0; q < kPairs; ++q) h[q] = cast<fp16x2_t>(new_stream_v[q / kFPairs][q % kFPairs]);
      h.store(params.new_stream, static_cast<int64_t>(blockIdx.x) * (kHidden / kVec) + idx);
    } else {
#pragma unroll
      for (int j = 0; j < kFParts; ++j)
        new_stream_v[j].store(new_stream, idx * kFParts + j);
    }
  }
  pre_sum_sq = cta::reduce_sum<kNumThreads>(pre_sum_sq, kNumWarps == 1 ? smem : smem + kNumWarps);
  const float pre_rstd = math::rsqrt(pre_sum_sq / kHidden + params.pre_eps);
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    const int idx = threadIdx.x + p * kNumThreads;
    BF16Vec weight_v;
    if (has_pre_weight) {
      if constexpr (kPrefetchWeights) {
        weight_v = pre_w_pf[p];
      } else {
        weight_v.load(pre_weight, idx);
      }
    }
    BF16Vec out_v;
    F32Vec router_v[kFParts];
#pragma unroll
    for (int q = 0; q < kPairs; ++q) {
      fp32x2_t v = vals[p][q];
      v.x *= pre_rstd;
      v.y *= pre_rstd;
      if (has_pre_weight) {
        const auto wf = cast<fp32x2_t>(weight_v[q]);
        v.x *= wf.x;
        v.y *= wf.y;
      }
      if (pre_bf16) v = round_bf16(v);
      out_v[q] = cast<bf16x2_t>(v);
      if constexpr (kHasRouter) {
        router_v[q / kFPairs][q % kFPairs] = v;
      }
    }
    out_v.store(out, idx);
    if constexpr (kHasRouter) {
#pragma unroll
      for (int j = 0; j < kFParts; ++j)
        router_v[j].store(router, idx * kFParts + j);
    }
  }
  PDLTriggerSecondary<kUsePDL>();
}
"""
_CU_ReductionStorage4 = r"""
template <int kClusterSize, int kNumWarps>
struct ReductionStorage4 {
  float warp_sums[4][kNumWarps];
  alignas(16) float partials[kClusterSize][4];
  alignas(8) uint64_t barrier;
};
"""
_CU_publish_cluster_barriers = r"""
SGL_DEVICE void publish_cluster_barriers() {
  asm volatile("fence.mbarrier_init.release.cluster;" : :);
}
SGL_DEVICE void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" : : : "memory");
}
SGL_DEVICE void cluster_wait() {
  asm volatile("barrier.cluster.wait.aligned;" : : : "memory");
}
SGL_DEVICE void mbar_wait_parity_acquire_cluster(uint64_t* barrier) {
  const uint32_t address = to_shared(barrier);
  uint32_t ready = 0;
  while (!ready) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
        "p, [%1], 0;\n\t"
        "selp.b32 %0, 1, 0, p;\n\t"
        "}"
        : "=r"(ready)
        : "r"(address)
        : "memory");
  }
}
SGL_DEVICE void st_async_remote4(
    float* destination, float value0, float value1, float value2, float value3, uint64_t* barrier, int peer) {
  uint32_t remote_destination;
  uint32_t remote_barrier;
  const uint32_t destination_address = to_shared(destination);
  const uint32_t barrier_address = to_shared(barrier);
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote_destination) : "r"(destination_address), "r"(peer));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote_barrier) : "r"(barrier_address), "r"(peer));
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 "
      "[%0], {%1, %2, %3, %4}, [%5];"
      :
      : "r"(remote_destination), "f"(value0), "f"(value1), "f"(value2), "f"(value3), "r"(remote_barrier)
      : "memory");
}
"""
_CU_local_reduce = r"""
template <int kClusterSize, int kNumWarps>
SGL_DEVICE void local_reduce(
    float& value0, float& value1, float& value2, float& value3, ReductionStorage4<kClusterSize, kNumWarps>& storage) {
  using namespace device;
  const int lane = threadIdx.x % kWarpThreads;
  const int warp_index = threadIdx.x / kWarpThreads;
  value0 = warp::reduce_sum(value0);
  value1 = warp::reduce_sum(value1);
  value2 = warp::reduce_sum(value2);
  value3 = warp::reduce_sum(value3);
  if (lane == 0) {
    storage.warp_sums[0][warp_index] = value0;
    storage.warp_sums[1][warp_index] = value1;
    storage.warp_sums[2][warp_index] = value2;
    storage.warp_sums[3][warp_index] = value3;
  }
  __syncthreads();
  value0 = warp::reduce_sum(lane < kNumWarps ? storage.warp_sums[0][lane] : 0.0f);
  value1 = warp::reduce_sum(lane < kNumWarps ? storage.warp_sums[1][lane] : 0.0f);
  value2 = warp::reduce_sum(lane < kNumWarps ? storage.warp_sums[2][lane] : 0.0f);
  value3 = warp::reduce_sum(lane < kNumWarps ? storage.warp_sums[3][lane] : 0.0f);
}
template <int kClusterSize, int kNumWarps>
SGL_DEVICE void dsmem_reduce(
    float& value0,
    float& value1,
    float& value2,
    float& value3,
    ReductionStorage4<kClusterSize, kNumWarps>& storage,
    int cluster_rank) {
  if (threadIdx.x < kClusterSize && threadIdx.x != cluster_rank) {
    ptx::st_async_remote4(
        &storage.partials[cluster_rank][0], value0, value1, value2, value3, &storage.barrier, threadIdx.x);
  }
  ptx::mbar_wait_parity_acquire_cluster(&storage.barrier);
  const int slot = threadIdx.x & (kClusterSize - 1);
  float total0 = 0.0f;
  float total1 = 0.0f;
  float total2 = 0.0f;
  float total3 = 0.0f;
  if (slot != cluster_rank) {
    const auto remote = reinterpret_cast<const float4*>(storage.partials)[slot];
    total0 = remote.x;
    total1 = remote.y;
    total2 = remote.z;
    total3 = remote.w;
  }
  total0 = warp::reduce_sum<kClusterSize>(total0);
  total1 = warp::reduce_sum<kClusterSize>(total1);
  total2 = warp::reduce_sum<kClusterSize>(total2);
  total3 = warp::reduce_sum<kClusterSize>(total3);
  value0 += total0;
  value1 += total1;
  value2 += total2;
  value3 += total3;
}
"""
_CU_nh_ld4 = r""" // lint: ok E12
#if !NPW_MODULE
__device__ __forceinline__ uint4 nh_ld4(const void* p, int64_t i) {
  uint4 v;
  asm volatile("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(reinterpret_cast<const uint4*>(p) + i));
  return v;
}
__device__ __forceinline__ uint32_t nh_ld1(const void* p) {
  uint32_t v;
  asm volatile("ld.global.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
#endif
template <
    int64_t kHidden,
    int kNumThreads,
    int kClusterSize,
    bool kUsePDL,
    bool kPrefetchWeights,
    bool kPostNormIsInputScale,
    bool kHasRouter,
    bool kPostWeight,
#if NPW_MODULE
    bool kGate,
    int kNpw>
#else
    bool kGate>
#endif
__global__ void __launch_bounds__(kNumThreads)
#if NPW_MODULE
    muse_spark_npw_residualnpw_cluster(const __grid_constant__ NormResidualParams params) {
#else
    muse_spark_nh_residual_cluster(const __grid_constant__ NormResidualParams params) {
#endif
  using namespace device;
  using namespace device::norm_residual;
  using namespace device::norm_residual_cluster;
  constexpr int kTotalThreads = kNumThreads * kClusterSize;
  constexpr int kPacks = kHidden / (kTotalThreads * kVec);
  constexpr int kNumWarps = kNumThreads / kWarpThreads;
  constexpr int kPreSlots = kPrefetchWeights ? kPacks : 1;
  constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);
  static_assert(kClusterSize == 2 || kClusterSize == 4 || kClusterSize == 8 || kClusterSize == 16);
  static_assert(kHidden % (kTotalThreads * kVec) == 0);
  using BF16Vec = AlignedVector<bf16x2_t, kPairs>;
  using F32Vec = AlignedVector<fp32x2_t, kFPairs>;
#if !NPW_MODULE
  PDLTriggerSecondary<kUsePDL>();
#endif
  const int cluster_rank = cooperative_groups::this_cluster().block_rank();
  const int row = static_cast<int>(blockIdx.x) / kClusterSize;
  const int64_t base = static_cast<int64_t>(row) * kHidden;
  const auto branch = static_cast<const bf16_t*>(params.branch) + base;
  const auto stream = static_cast<const fp32_t*>(params.stream) + base;
  const auto out = static_cast<bf16_t*>(params.output) + base;
  const auto new_stream = static_cast<fp32_t*>(params.new_stream) + base;
  const auto router = static_cast<fp32_t*>(params.router_out) + (kHasRouter ? base : 0);
  const auto post_weight = static_cast<const bf16_t*>(params.post_weight);
  const auto pre_weight = static_cast<const bf16_t*>(params.pre_weight);
  const auto alpha_ptr = static_cast<const fp32_t*>(params.alpha);
  const auto beta_ptr = static_cast<const fp32_t*>(params.beta);
  const bool channel_wise = kGate && params.gate_channel_wise;
  const bool has_pre_weight = params.has_pre_weight;
  __shared__ ReductionStorage4<kClusterSize, kNumWarps> reduction;
  if (threadIdx.x == 0) {
    ptx::mbar_init(&reduction.barrier, 1);
    ptx::mbar_arrive_expect_tx(&reduction.barrier, (kClusterSize - 1) * sizeof(float4));
    ptx::publish_cluster_barriers();
  }
  ptx::cluster_arrive_relaxed();
  fp32x2_t values[kPacks][kPairs];
  fp32x2_t post_w[kPostWeight ? kPacks : 1][kPairs];
  fp32x2_t residual_terms[kPacks][kPairs];
  fp32x2_t beta_values[kPacks][kPairs];
  BF16Vec pre_w_pf[kPreSlots];
#if NPW_MODULE
  uint4 npw_post[kPacks], npw_pre[kPacks], npw_s[kPacks][kFParts], npw_al[kPacks][kFParts], npw_be[kPacks][kFParts];
  uint32_t npw_a = 0, npw_b = 0;
#else
  uint4 nh_post[kPacks], nh_pre[kPacks], nh_s[kPacks][kFParts];
#endif
#pragma unroll
  for (int pack = 0; pack < kPacks; ++pack) {
    const int index = cluster_rank * kNumThreads + threadIdx.x + pack * kTotalThreads;
#if NPW_MODULE
    if constexpr (kPostWeight) npw_post[pack] = npw_ld(post_weight, index);
    if constexpr (kPrefetchWeights) {
      if (has_pre_weight) npw_pre[pack] = npw_ld(pre_weight, index);
    }
#else
    if constexpr (kPostWeight) nh_post[pack] = nh_ld4(post_weight, index);
    if (has_pre_weight) nh_pre[pack] = nh_ld4(pre_weight, index);
#endif
#pragma unroll
#if NPW_MODULE
    for (int part = 0; part < kFParts; ++part) {
      const int float_index = index * kFParts + part;
      if constexpr (kNpw >= 2) npw_s[pack][part] = npw_ldcg(stream, float_index);
      if constexpr (kGate) {
        if (channel_wise) {
          npw_al[pack][part] = npw_ld(alpha_ptr, float_index);
          npw_be[pack][part] = npw_ld(beta_ptr, float_index);
        }
      }
    }
#else
    for (int part = 0; part < kFParts; ++part) nh_s[pack][part] = nh_ld4(stream, index * kFParts + part);
#endif
  }
#if !NPW_MODULE
  uint32_t nh_a = 0, nh_b = 0;
#endif
  if constexpr (kGate) {
#if NPW_MODULE
    if (!channel_wise) {
      npw_a = npw_ld1(alpha_ptr);
      npw_b = npw_ld1(beta_ptr);
    }
#else
    if (!channel_wise) { nh_a = nh_ld1(alpha_ptr); nh_b = nh_ld1(beta_ptr); }
#endif
  }
  PDLWaitPrimary<kUsePDL>();
  float branch_sum = 0.0f;
  float residual_sum = 0.0f;
  float cross_sum = 0.0f;
  float scaled_branch_sum = 0.0f;
  fp32x2_t gate_a = {1.0f, 1.0f};
  fp32x2_t gate_b = {1.0f, 1.0f};
  if constexpr (kGate) {
    if (!channel_wise) {
#if NPW_MODULE
      gate_a.x = gate_a.y = __uint_as_float(npw_a);
      gate_b.x = gate_b.y = __uint_as_float(npw_b);
#else
      gate_a.x = gate_a.y = __uint_as_float(nh_a);
      gate_b.x = gate_b.y = __uint_as_float(nh_b);
#endif
    }
  }
#pragma unroll
  for (int pack = 0; pack < kPacks; ++pack) {
    const int index = cluster_rank * kNumThreads + threadIdx.x + pack * kTotalThreads;
    BF16Vec branch_values;
    BF16Vec post_weights;
    F32Vec stream_values[kFParts];
    F32Vec alpha_values[kFParts];
    F32Vec beta_vector[kFParts];
    branch_values.load(branch, index);
#if NPW_MODULE
    if constexpr (kPostWeight) post_weights.load(&npw_post[pack]);
#else
    if constexpr (kPostWeight) post_weights.load(&nh_post[pack]);
#endif
    if constexpr (kPrefetchWeights) {
#if NPW_MODULE
      if (has_pre_weight) pre_w_pf[pack].load(&npw_pre[pack]);
#else
      if (has_pre_weight) pre_w_pf[pack].load(&nh_pre[pack]);
#endif
    }
#pragma unroll
    for (int part = 0; part < kFParts; ++part) {
      const int float_index = index * kFParts + part;
#if NPW_MODULE
      if constexpr (kNpw >= 2) {
        stream_values[part].load(&npw_s[pack][part]);
      } else {
        stream_values[part].load(stream, float_index);
      }
#else
      stream_values[part].load(&nh_s[pack][part]);
#endif
      if constexpr (kGate) {
        if (channel_wise) {
#if NPW_MODULE
          alpha_values[part].load(&npw_al[pack][part]);
          beta_vector[part].load(&npw_be[pack][part]);
#else
          alpha_values[part].load(alpha_ptr, float_index);
          beta_vector[part].load(beta_ptr, float_index);
#endif
        }
      }
    }
#pragma unroll
    for (int pair = 0; pair < kPairs; ++pair) {
      const int part = pair / kFPairs;
      const int lane = pair % kFPairs;
      auto value = cast<fp32x2_t>(branch_values[pair]);
      if constexpr (kPostWeight) {
        const auto weight = cast<fp32x2_t>(post_weights[pair]);
        post_w[pack][pair] = weight;
        if constexpr (kPostNormIsInputScale) {
          value.x *= weight.x;
          value.y *= weight.y;
          value = round_bf16(value);
        }
      }
      auto moment_value = value;
      if constexpr (!kPostNormIsInputScale && kPostWeight) {
        const auto weight = post_w[pack][pair];
        moment_value.x *= weight.x;
        moment_value.y *= weight.y;
      }
      const auto stream_value = stream_values[part][lane];
      auto alpha_value = gate_a;
      auto beta_value = gate_b;
      if constexpr (kGate) {
        if (channel_wise) {
          alpha_value = alpha_values[part][lane];
          beta_value = beta_vector[part][lane];
        }
      }
      const fp32x2_t residual = {
          alpha_value.x * stream_value.x,
          alpha_value.y * stream_value.y,
      };
      const fp32x2_t scaled_branch = {
          beta_value.x * moment_value.x,
          beta_value.y * moment_value.y,
      };
      values[pack][pair] = value;
      residual_terms[pack][pair] = residual;
      beta_values[pack][pair] = beta_value;
      branch_sum = fmaf(value.x, value.x, branch_sum);
      branch_sum = fmaf(value.y, value.y, branch_sum);
      residual_sum = fmaf(residual.x, residual.x, residual_sum);
      residual_sum = fmaf(residual.y, residual.y, residual_sum);
      cross_sum = fmaf(residual.x, scaled_branch.x, cross_sum);
      cross_sum = fmaf(residual.y, scaled_branch.y, cross_sum);
      scaled_branch_sum = fmaf(scaled_branch.x, scaled_branch.x, scaled_branch_sum);
      scaled_branch_sum = fmaf(scaled_branch.y, scaled_branch.y, scaled_branch_sum);
    }
  }
#if NPW_MODULE
  PDLTriggerSecondary<kUsePDL>();
#endif
  local_reduce(branch_sum, residual_sum, cross_sum, scaled_branch_sum, reduction);
  ptx::cluster_wait();
  dsmem_reduce(branch_sum, residual_sum, cross_sum, scaled_branch_sum, reduction, cluster_rank);
  const float post_rstd = math::rsqrt(branch_sum * kInvHidden + params.post_eps);
  const float pre_sum = fmaf(post_rstd, fmaf(post_rstd, scaled_branch_sum, 2.0f * cross_sum), residual_sum);
  const float pre_rstd = math::rsqrt(fmaxf(pre_sum, 0.0f) * kInvHidden + params.pre_eps);
#pragma unroll
  for (int pack = 0; pack < kPacks; ++pack) {
    const int index = cluster_rank * kNumThreads + threadIdx.x + pack * kTotalThreads;
    BF16Vec output_values;
    BF16Vec weight_v;
    F32Vec new_stream_values[kFParts];
    F32Vec router_values[kFParts];
    if (has_pre_weight) {
      if constexpr (kPrefetchWeights)
        weight_v = pre_w_pf[pack];
      else
        weight_v.load(pre_weight, index);
    }
#pragma unroll
    for (int pair = 0; pair < kPairs; ++pair) {
      const int part = pair / kFPairs;
      const int lane = pair % kFPairs;
      auto normed = values[pack][pair];
      normed.x *= post_rstd;
      normed.y *= post_rstd;
      if constexpr (!kPostNormIsInputScale && kPostWeight) {
        const auto weight = post_w[pack][pair];
        normed.x *= weight.x;
        normed.y *= weight.y;
      }
      normed = round_bf16(normed);
      const auto beta_value = beta_values[pack][pair];
      const auto residual = residual_terms[pack][pair];
      const fp32x2_t updated = {
          fmaf(beta_value.x, normed.x, residual.x),
          fmaf(beta_value.y, normed.y, residual.y),
      };
      new_stream_values[part][lane] = updated;
      fp32x2_t normalized = {updated.x * pre_rstd, updated.y * pre_rstd};
      if (has_pre_weight) {
        const auto weight = cast<fp32x2_t>(weight_v[pair]);
        normalized.x *= weight.x;
        normalized.y *= weight.y;
      }
      output_values[pair] = cast<bf16x2_t>(normalized);
      if constexpr (kHasRouter) router_values[part][lane] = normalized;
    }
    output_values.store(out, index);
#pragma unroll
    for (int part = 0; part < kFParts; ++part) {
      const int float_index = index * kFParts + part;
      new_stream_values[part].store(new_stream, float_index);
      if constexpr (kHasRouter) router_values[part].store(router, float_index);
    }
  }
}
template <
    int64_t kHidden,
    int kNumThreads,
    bool kUsePDL,
    bool kPrefetchWeights,
    int kClusterSize,
    bool kPostNormIsInputScale,
#if NPW_MODULE
    bool kHasRouter,
    int kNpw,
    int kRes = 0>
struct MuseSparkNormResidualNPW {
#else
    bool kHasRouter,
    int kRes = 0>
struct MuseSparkNormResidualNH {
#endif
  static_assert(kClusterSize == 1 || kClusterSize == 2 || kClusterSize == 4 || kClusterSize == 8 || kClusterSize == 16);
  static void
  run(const tvm::ffi::TensorView branch,
      const tvm::ffi::TensorView stream,
      const tvm::ffi::TensorView output,
      const tvm::ffi::TensorView new_stream,
      const tvm::ffi::Optional<tvm::ffi::TensorView> router_out,
      const tvm::ffi::Optional<tvm::ffi::TensorView> post_weight,
      const tvm::ffi::Optional<tvm::ffi::TensorView> pre_weight,
      const tvm::ffi::Optional<tvm::ffi::TensorView> alpha,
      const tvm::ffi::Optional<tvm::ffi::TensorView> beta,
      double post_eps,
      double pre_eps,
      bool pre_norm_bf16) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"hidden_size"};
    auto G = SymbolicSize{"gate_dim"};
    auto device_ = SymbolicDevice{};
    H.set_value(kHidden);
    device_.set_options<kDLCUDA>();
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(branch);
    TensorMatcher({M, H}).with_dtype<std::conditional_t<kRes == 2, fp16_t, fp32_t>>().with_device(device_).verify(stream);
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(output);
    TensorMatcher({M, H}).with_dtype<std::conditional_t<kRes == 1, fp16_t, fp32_t>>().with_device(device_).verify(new_stream);
    RuntimeCheck(router_out.has_value() == kHasRouter, "router_out presence must match the kHasRouter instantiation");
    if constexpr (kHasRouter) {
      TensorMatcher({M, H}).with_dtype<fp32_t>().with_device(device_).verify(router_out.value());
    }
    if (post_weight.has_value()) {
      TensorMatcher({H}).with_dtype<bf16_t>().with_device(device_).verify(post_weight.value());
    }
    if (pre_weight.has_value()) {
      TensorMatcher({H}).with_dtype<bf16_t>().with_device(device_).verify(pre_weight.value());
    }
    const bool gate = alpha.has_value();
    RuntimeCheck(gate == beta.has_value(), "alpha and beta must both be present or both absent");
    bool gate_channel_wise = false;
    if (gate) {
      TensorMatcher({G}).with_dtype<fp32_t>().with_device(device_).verify(alpha.value());
      TensorMatcher({G}).with_dtype<fp32_t>().with_device(device_).verify(beta.value());
      const auto n = G.unwrap();
      RuntimeCheck(n == 1 || n == kHidden, "alpha/beta must have 1 or hidden_size elements");
      gate_channel_wise = (n == kHidden);
    }
    const auto num_rows = static_cast<int>(M.unwrap());
    if (num_rows == 0) return;
    const auto params = NormResidualParams{
        .branch = branch.data_ptr(),
        .stream = stream.data_ptr(),
        .output = output.data_ptr(),
        .new_stream = new_stream.data_ptr(),
        .router_out = kHasRouter ? router_out.value().data_ptr() : nullptr,
        .post_weight = post_weight.has_value() ? post_weight.value().data_ptr() : nullptr,
        .pre_weight = pre_weight.has_value() ? pre_weight.value().data_ptr() : nullptr,
        .alpha = gate ? alpha.value().data_ptr() : nullptr,
        .beta = gate ? beta.value().data_ptr() : nullptr,
        .post_eps = static_cast<float>(post_eps),
        .pre_eps = static_cast<float>(pre_eps),
        .num_rows = num_rows,
        .gate_channel_wise = gate_channel_wise,
        .has_pre_weight = pre_weight.has_value(),
        .pre_norm_bf16 = pre_norm_bf16,
    };
    const auto device = device_.unwrap();
    if constexpr (kClusterSize > 1) RuntimeCheck(!pre_norm_bf16, "Cluster path requires FP32 pre-norm input");
    const auto launch = [&]<bool kHasPostWeight, bool kHasGate>() {
      if constexpr (kClusterSize == 1) {
        LaunchKernel(num_rows, kNumThreads, device)
            .config({.use_pdl = kUsePDL})(
#if NPW_MODULE
                muse_spark_npw_residualnpw_kernel<
#else
                muse_spark_nh_residual_kernel<
#endif
                    kHidden,
                    kNumThreads,
                    kUsePDL,
                    kPrefetchWeights,
                    kPostNormIsInputScale,
                    kHasRouter,
                    kHasPostWeight,
                    kHasGate,
                    kRes>,
                params);
      } else {
#if NPW_MODULE
        constexpr auto kernel = muse_spark_npw_residualnpw_cluster<
#else
        constexpr auto kernel = muse_spark_nh_residual_cluster<
#endif
            kHidden,
            kNumThreads,
            kClusterSize,
            kUsePDL,
            kPrefetchWeights,
            kPostNormIsInputScale,
            kHasRouter,
            kHasPostWeight,
#if NPW_MODULE
            kHasGate,
            kNpw>;
#else
            kHasGate>;
#endif
        [[maybe_unused]] static const bool cluster_configured = [kernel] {
          if constexpr (kClusterSize > 8) {
            RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
          }
          cudaLaunchConfig_t occupancy_config{};
          occupancy_config.gridDim = dim3(kClusterSize);
          occupancy_config.blockDim = dim3(kNumThreads);
          int max_cluster_size = 0;
          RuntimeDeviceCheck(cudaOccupancyMaxPotentialClusterSize(&max_cluster_size, kernel, &occupancy_config));
          RuntimeCheck(
              max_cluster_size >= kClusterSize,
              "Requested cluster size ",
              kClusterSize,
              " exceeds this kernel/device limit ",
              max_cluster_size);
          return true;
        }();
        LaunchKernel(num_rows * kClusterSize, kNumThreads, device)
            .config({
                .use_pdl = kUsePDL,
                .cluster_dim = dim3(kClusterSize, 1, 1),
            })(kernel, params);
      }
    };
    if (post_weight.has_value()) {
      if (gate)
        launch.template operator()<true, true>();
      else
        launch.template operator()<true, false>();
    } else {
      if (gate)
        launch.template operator()<false, true>();
      else
        launch.template operator()<false, false>();
    }
  }
};
"""
_CU_esc_delta = r"""__device__ __forceinline__ float esc_delta(uint32_t t, uint32_t bq) {
  const uint32_t hi = (t >> 8) & 0xFFu, e71 = hi & 0x7Fu;
  const uint32_t dhi = (hi & 0x80u) | (e71 < bq ? bq : bq + 7u);
  return __uint_as_float(t << 16) - __uint_as_float(((dhi << 8) | (t & 0xFFu)) << 16);
}
"""
_CU_cp16 = r"""
__device__ __forceinline__ void cp16(void* d, const void* s) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((uint32_t)__cvta_generic_to_shared(d)), "l"(s) : "memory");
}
template <int B> __device__ __forceinline__ void cpsmall(void* d, const void* s) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"((uint32_t)__cvta_generic_to_shared(d)), "l"(s), "n"(B) : "memory");
}
"""
_CU_bmul = r"""__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
"""
_CU_pick = r"""__device__ __forceinline__ uint32_t pick(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
"""
_CU_cp16e = r"""template <bool EF> __device__ __forceinline__ void cp16e(void* d, const void* s, uint64_t pol) {
  if constexpr (EF)
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"((uint32_t)__cvta_generic_to_shared(d)), "l"(s), "l"(pol) : "memory");
  else
    cp16(d, s);
}
template <bool EF> __device__ __forceinline__ void cp16a(uint32_t d, const void* s, uint64_t pol) {
  if constexpr (EF)
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(d), "l"(s), "l"(pol) : "memory");
  else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(s) : "memory");
}
template <int B, bool EF> __device__ __forceinline__ void cpsmalla(uint32_t d, const void* s, uint64_t pol) {
  if constexpr (EF)
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], %2, %3;\n" ::"r"(d), "l"(s), "n"(B), "l"(pol) : "memory");
  else
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n" ::"r"(d), "l"(s), "n"(B) : "memory");
}
__device__ __forceinline__ uint4 ldl1(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.L1::evict_last.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ float silu_mm(float gt) {
  float ex, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ex) : "f"(fminf(gt * -1.4426950408889634f, 126.f)));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.f + ex));
  return gt * r;
}
#define MM_XLD(p) ldl1(p)
"""
_CU_lds128 = r"""__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
"""
_CU_cpsmalle = r"""template <int B, bool EF> __device__ __forceinline__ void cpsmalle(void* d, const void* s, uint64_t pol) {
  if constexpr (EF)
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], %2, %3;\n" ::"r"((uint32_t)__cvta_generic_to_shared(d)), "l"(s), "n"(B), "l"(pol) : "memory");
  else
    cpsmall<B>(d, s);
}
"""
_CU_scl = r"""
template <int ODD> __device__ __forceinline__ void scl(uint32_t sw, uint32_t& sg, uint32_t& sg8) {
  const uint32_t ss = __byte_perm(sw, 0, ODD ? 0x4342 : 0x4140) * 16u + 0x76007600u;
  asm("{.reg .b16 l, h; mov.b32 {l, h}, %2; mov.b32 %0, {l, l}; mov.b32 %1, {h, h};}" : "=r"(sg), "=r"(sg8) : "r"(ss));
}
"""
_CU_split2 = r"""__device__ __forceinline__ void split2(uint32_t ss, uint32_t& sg, uint32_t& sg8) {
  asm("{.reg .b16 l, h; mov.b32 {l, h}, %2; mov.b32 %0, {l, l}; mov.b32 %1, {h, h};}" : "=r"(sg), "=r"(sg8) : "r"(ss));
}
"""
_CU_scl6 = r"""__device__ __forceinline__ uint32_t scl6(int u, uint32_t w0, uint32_t w1, uint32_t w2) {
  constexpr uint32_t M = 0x03F003F0u;
  uint32_t v;
  if (u < 6) {
    const uint32_t w = u < 2 ? w0 : u < 4 ? w1 : w2;
    v = (u & 1) ? ((w >> 6) & M) : (w & M);
  } else if (u == 6) {
    v = ((w0 << 4) & 0x00F000F0u) | ((w2 << 8) & 0x03000300u);
  } else {
    v = ((w1 << 4) & 0x00F000F0u) | ((w2 << 6) & 0x03000300u);
  }
  return v + 0x7C807C80u;
}
__device__ __forceinline__ void dq(uint32_t w, uint32_t sg, uint32_t sg8, uint32_t a[4]) {
  constexpr uint32_t P = 0x81C081C0u;
  a[0] = bmul(w & P, sg);
  a[1] = bmul((w << 6) & P, sg8);
  a[2] = bmul(__funnelshift_l(w, w, 10) & P, sg);
  a[3] = bmul(((w << 4) ^ (w >> 4)) & P, sg8);
}
__device__ __forceinline__ void mma(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
"""
_CU_dq2w_lo = r"""
__device__ __forceinline__ void dq2w_lo(uint32_t w0, uint32_t w1, uint32_t sa, uint32_t sa8, uint32_t a[4]) {
  constexpr uint32_t P = 0x81C081C0u;
  a[0] = bmul(w0 & P, sa);
  a[1] = bmul(w1 & P, sa8);
  a[2] = bmul((w0 << 4) & P, sa);
  a[3] = bmul(__funnelshift_l(w0, w0, 10) & P, sa8);
}
"""
_CU_dq2w_hi = r"""__device__ __forceinline__ void dq2w_hi(uint32_t w0, uint32_t w1, uint32_t sb, uint32_t sb8, uint32_t b[4]) {
  constexpr uint32_t P = 0x81C081C0u;
  const uint32_t r = __funnelshift_l(w0, w0, 14);
  b[0] = bmul((w1 << 6) & P, sb);
  b[1] = bmul(__funnelshift_l(w1, w1, 12) & P, sb8);
  b[2] = bmul(((w1 << 2) ^ r) & P, sb);
  b[3] = bmul((__byte_perm(w0, w1, 0x2705) ^ r) & P, sb8);
}
"""
_CU_f3_word = r"""__device__ __forceinline__ uint32_t f3_word(int k, uint32_t w0, uint32_t w1, uint32_t w2) { // lint: ok E12
  return f3_f6(2 * k, 0, w0, w1, w2) | (f3_f6(2 * k, 1, w0, w1, w2) << 8) | (f3_f6(2 * k + 1, 0, w0, w1, w2) << 16) |
         (f3_f6(2 * k + 1, 1, w0, w1, w2) << 24);
}
template <bool EL> __device__ __forceinline__ void st_bf(__nv_bfloat16* p, float v, uint64_t polo) {
  if constexpr (EL) {
    const unsigned short bits = __bfloat16_as_ushort(__float2bfloat16(v));
    asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;" :: "l"(p), "h"(bits), "l"(polo) : "memory");
  } else *p = __float2bfloat16(v);
}
#if !MOE_M_SMALL_T_MODULE
__device__ __forceinline__ float t16_rcp(int d) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"((float)d));
  return r;
}
__device__ __forceinline__ int t16_div(int a, int d, float r) {
  const int x = (int)((float)a * r);
  const int m = a - x * d;
  return x - (m < 0 ? 1 : 0) + (m >= d ? 1 : 0);
}
#endif
template <bool GATED, int Q, int S, int MINB, int MAXP, bool EF, bool SB6, bool EL = false, bool AL = false, int BR = 0, bool F4 = false, bool LZ = false>
__global__ void __launch_bounds__(256, MINB)
#if MOE_M_SMALL_T_MODULE
moe_mm(const __nv_bfloat16* __restrict__ src, const int* ids, int P, const int* __restrict__ lo_ptr, int lo,
#else
moe_mm_pair(const __nv_bfloat16* __restrict__ src, const int* ids, int P, const int* __restrict__ lo_ptr, int lo,
#endif
       int boff, int nloc,
       const uint4* __restrict__ codes, const uint4* __restrict__ scales, const float* __restrict__ gs,
       __nv_bfloat16* __restrict__ out, int ntiles, const uint4* __restrict__ f4s = nullptr,
       float* __restrict__ lzss = nullptr) {
  extern __shared__ __align__(16) uint4 dyn0[];
  __shared__ short plist[MAXP];
  constexpr int NCH = MAXP / 32, KCH = (NCH + 7) / 8;
  __shared__ int cc_s[NCH][NE];
  constexpr int MAXPASS = MAXP / 4;
  __shared__ int pe_s[MAXPASS], po_s[MAXPASS], pn_s[MAXPASS];
  __shared__ int npass_s, pm_s;
  __shared__ __align__(16) float red[2][8][32][4];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  uint64_t pol;
  pol = 0;
  if constexpr (EF) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  uint64_t polo = 0;
  if constexpr (EL) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(polo));
  if (GATED) asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (lo_ptr) lo = *lo_ptr;
  __shared__ float lzr_s[LZ ? 32 : 1];
  if constexpr (LZ && GATED) if (warp == 4 && lane < (P >> 3))
    lzr_s[lane] = rsqrtf(__ldcg(lzss + lane * 32) * (1.f / 4096.f) + 1e-5f);
  if constexpr (BR == 3) {
    __shared__ uint32_t msk_s[4][32];
    int id = -1;
    if (warp < 4) {
      id = 32 * warp + lane < P ? (ids[32 * warp + lane] - lo) & 255 : -1;
      if (id >= nloc) id = -1;
      uint32_t m = __ballot_sync(~0u, id >= 0);
#pragma unroll
      for (int b = 0; b < 5; ++b) {
        const uint32_t bb = __ballot_sync(~0u, id >= 0 && ((id >> b) & 1));
        m &= ((lane >> b) & 1) ? bb : ~bb;
      }
      msk_s[warp][lane] = lane < nloc ? m : 0u;
    }
    __syncthreads();
    if (warp < 4) {
      int c = 0, pre = 0;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int n = __popc(msk_s[k][lane]);
        c += n;
        if (k < warp) pre += n;
      }
      const uint32_t mw = msk_s[warp][lane];
      const int np = (c + 7) >> 3;
      int ic = c, inp = np, imp = np > 1 ? np : 0;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int x = __shfl_up_sync(~0u, ic, d), y = __shfl_up_sync(~0u, inp, d);
        int z = 0;
        if constexpr (AL) z = __shfl_up_sync(~0u, imp, d);
        if (lane >= d) { ic += x; inp += y; if constexpr (AL) imp += z; }
      }
      const int o = ic - c;
      int pb = inp - np, pm = 0;
      if constexpr (AL) {
        pm = __shfl_sync(~0u, imp, 31);
        const uint32_t one = __ballot_sync(~0u, np == 1);
        pb = np > 1 ? imp - np : pm + __popc(one & ((1u << lane) - 1));
      }
      if (warp == 0) {
        for (int sp = 0; sp < np; ++sp) { pe_s[pb + sp] = lane; po_s[pb + sp] = o + 8 * sp; pn_s[pb + sp] = min(8, c - 8 * sp); }
        if (lane == 31) { npass_s = inp; if constexpr (AL) pm_s = pm; }
      }
      const int src_ = id & 31;
      const uint32_t mk2 = __shfl_sync(~0u, mw, src_);
      const int base = __shfl_sync(~0u, o + pre, src_);
      if (id >= 0) plist[base + __popc(mk2 & ((1u << lane) - 1))] = 32 * warp + lane;
    }
  } else {
  const int nch = (P + 31) >> 5;
  int idk[KCH];
  uint32_t mk[KCH];
#pragma unroll
  for (int k = 0; k < KCH; ++k) {
    const int ch = warp + 8 * k;
    idk[k] = -1; mk[k] = 0;
    if (ch < nch) {
      int id = ch * 32 + lane < P ? (ids[ch * 32 + lane] - lo) & 255 : -1   ;
      if (id >= nloc) id = -1;
      const uint32_t m = __match_any_sync(~0u, id);
      cc_s[ch][lane] = 0;
      __syncwarp();
      if (id >= 0 && lane == __ffs(m) - 1) cc_s[ch][id] = __popc(m);
      idk[k] = id; mk[k] = m;
    }
  }
  __syncthreads();
  {
    int c = 0, prek[KCH];
#pragma unroll
    for (int k = 0; k < KCH; ++k) prek[k] = 0;
    for (int ch = 0; ch < nch; ++ch) {
#pragma unroll
      for (int k = 0; k < KCH; ++k) if (ch == warp + 8 * k) prek[k] = c;
      c += cc_s[ch][lane];
    }
    const int np = (c + 7) >> 3;
    int ic = c, inp = np, imp = np > 1 ? np : 0;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int x = __shfl_up_sync(~0u, ic, d), y = __shfl_up_sync(~0u, inp, d);
      int z = 0;
      if constexpr (AL) z = __shfl_up_sync(~0u, imp, d);
      if (lane >= d) { ic += x; inp += y; if constexpr (AL) imp += z; }
    }
    int pm = 0, pb;
    const int o = ic - c;
    if constexpr (AL) {
      pm = __shfl_sync(~0u, imp, 31);
      const uint32_t one = __ballot_sync(~0u, np == 1);
      pb = np > 1 ? imp - np : pm + __popc(one & ((1u << lane) - 1));
    } else {
      pb = inp - np;
    }
    if (warp == 0) {
      for (int s = 0; s < np; ++s) { pe_s[pb + s] = lane; po_s[pb + s] = o + 8 * s; pn_s[pb + s] = min(8, c - 8 * s); }
      if (lane == 31) { npass_s = inp; if constexpr (AL) pm_s = pm; }
    }
#pragma unroll
    for (int k = 0; k < KCH; ++k) {
      const int ch = warp + 8 * k;
      if (ch < nch) {
        const int id = idk[k];
        const int base = __shfl_sync(~0u, o + prek[k], id & 31);
        if (id >= 0) plist[base + __popc(mk[k] & ((1u << lane) - 1))] = ch * 32 + lane;
      }
    }
  }
  }
  __syncthreads();
  const int total = npass_s * ntiles;
  int i0, n;
  if constexpr (AL) {
#if MOE_M_SMALL_T_MODULE
    const int G = gridDim.x, pmc = pm_s, psc = npass_s - pmc;
#else
    const int G = gridDim.x, pmc = pm_s, np = npass_s, psc = np - pmc,
              b = G == 264 ? 2 * ((int)blockIdx.x % 132) + (int)blockIdx.x / 132 : (int)blockIdx.x;
#endif
    if (pmc == 0) {
#if MOE_M_SMALL_T_MODULE
      i0 = (int)((long long)blockIdx.x * total / G);
      n = (int)((long long)(blockIdx.x + 1) * total / G) - i0;
#else
      const float rg = t16_rcp(G);
      i0 = t16_div(b * total, G, rg);
      n = t16_div((b + 1) * total, G, rg) - i0;
#endif
    } else {
#if MOE_M_SMALL_T_MODULE
      auto cost = [&](int c) {
        const int g2 = G - pmc * c;
        if (c < 1 || (psc > 0 && g2 <= 0) || g2 < 0) return 1 << 30;
        return max((ntiles + c - 1) / c, psc > 0 ? (psc * ntiles + g2 - 1) / g2 : 0);
#else
      int c = t16_div(G, np, t16_rcp(np));
      auto cost = [&](int cc, float& rc, float& r2) {
        const int g2 = G - pmc * cc;
        rc = t16_rcp(cc);
        r2 = t16_rcp(g2);
        if (cc < 1 || (psc > 0 && g2 <= 0) || g2 < 0) return 1 << 30;
        return max(t16_div(ntiles + cc - 1, cc, rc), psc > 0 ? t16_div(psc * ntiles + g2 - 1, g2, r2) : 0);
#endif
      };
#if MOE_M_SMALL_T_MODULE
      int c = G / npass_s;
      if (cost(c + 1) < cost(c)) ++c;
      const int b = blockIdx.x;
#else
      float rc, r2, rc1, r21;
      const int k0 = cost(c, rc, r2), k1 = cost(c + 1, rc1, r21);
      if (k1 < k0) { ++c; rc = rc1; r2 = r21; }
#endif
      if (b < pmc * c) {
#if MOE_M_SMALL_T_MODULE
        const int q = b / c, i = b - q * c;
        i0 = q * ntiles + i * ntiles / c;
        n = (i + 1) * ntiles / c - i * ntiles / c;
#else
        const int q = t16_div(b, c, rc), i = b - q * c, r0 = t16_div(i * ntiles, c, rc);
        i0 = q * ntiles + r0;
        n = t16_div((i + 1) * ntiles, c, rc) - r0;
#endif
      } else {
#if MOE_M_SMALL_T_MODULE
        const int g2 = G - pmc * c, bb = b - pmc * c, t2 = psc * ntiles;
        i0 = pmc * ntiles + (int)((long long)bb * t2 / g2);
        n = (int)((long long)(bb + 1) * t2 / g2) - (int)((long long)bb * t2 / g2);
#else
        const int g2 = G - pmc * c, bb = b - pmc * c, t2 = psc * ntiles, r0 = t16_div(bb * t2, g2, r2);
        i0 = pmc * ntiles + r0;
        n = t16_div((bb + 1) * t2, g2, r2) - r0;
#endif
      }
    }
  } else {
    i0 = (int)((long long)blockIdx.x * total / gridDim.x);
    n = (int)((long long)(blockIdx.x + 1) * total / gridDim.x) - i0;
  }
  constexpr int STAGE_U4 = (Q + 1) * 32, NQ = 8 / Q;
  const uint32_t raw_s = (uint32_t)__cvta_generic_to_shared(dyn0);
  uint4* ring = dyn0 + (((raw_s + 1023u) & ~1023u) - raw_s) / 16 + warp * S * STAGE_U4 + lane;
  if constexpr (SB6 && !EF) {
  static_assert(Q == 4 && S == 3 && NQ == 2, "the paired load loop needs the 4-quarter, 3-stage ring");
  constexpr uint32_t SB = STAGE_U4 * 16;
  uint32_t rb = (uint32_t)__cvta_generic_to_shared(ring);
#if MOE_M_SMALL_T_MODULE
  int ips = i0 / ntiles, itile = i0 - ips * ntiles, ileft = n;
#else
  const int tlg = __ffs(ntiles) - 1;
  int ips = i0 >> tlg, itile = i0 & (ntiles - 1), ileft = n;
#endif
  const uint4* cs = nullptr;
  const char* sa = nullptr;
  const char* sa2 = nullptr;
  const int sbo = F4 ? 256 + 4 * (lane >> 1) - 8 * lane : 256 - 4 * lane;
  auto rebase = [&]() {
    const size_t tb = (size_t)(boff + pe_s[ips]) * ntiles + itile;
    cs = codes + (tb * NKB + warp * 8) * 32 + lane;
    if constexpr (F4) sa = reinterpret_cast<const char*>(f4s) + (tb * 8 + warp) * 288 + lane * 8;
    else sa = reinterpret_cast<const char*>(scales) + (tb * 8 + warp) * 384 + lane * 8;
    sa2 = sa + sbo;
  };
  if (ileft > 0) rebase();
  uint32_t ioff = 0;
  auto issue = [&](auto QQ) {
    constexpr int qq = decltype(QQ)::value;
    if (ileft > 0) {
      const uint32_t d = rb + ioff;
#pragma unroll
      for (int u = 0; u < Q; ++u) cp16a<EF>(d + u * 512, cs + qq * Q * 32 + u * 32, pol);
      if constexpr (qq == 0) {
        if constexpr (!F4) {
          cpsmalla<8, EF>(d + Q * 512 - 8 * lane, sa, pol);
          cpsmalla<4, EF>(d + Q * 512 + 256 - 12 * lane, sa2, pol);
        } else
        {
        cpsmalla<8, EF>(d + Q * 512, sa, pol);
        if constexpr (F4 && BR == 3)
          asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(d + Q * 512 + 8), "l"(sa2), "r"(lane < 16 ? 4 : 0) : "memory");
        else if (!F4 || lane < 16) cpsmalla<4, EF>(d + Q * 512 + 8, sa2, pol);
        }
      }
      if constexpr (qq == NQ - 1) {
        --ileft;
        if (++itile == ntiles) { itile = 0; ++ips; if (ileft > 0) rebase(); }
        else { cs += NKB * 32; sa += 8 * (F4 ? 288 : 384); sa2 += 8 * (F4 ? 288 : 384); }
      }
    }
    ioff = ioff == 2 * SB ? 0u : ioff + SB;
    asm volatile("cp.async.commit_group;\n" ::);
  };
  issue(std::integral_constant<int, 0>{});
  issue(std::integral_constant<int, 1>{});
  if (!GATED) asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (LZ && !GATED) if (blockIdx.x == 0 && tid < 16) lzss[tid * 32] = 0.f;
#if MOE_M_SMALL_T_MODULE
  int ps = i0 / ntiles, tile = i0 - ps * ntiles - 1;
#else
  int ps = i0 >> tlg, tile = (i0 & (ntiles - 1)) - 1;
#endif
  uint4 xv[16];
  constexpr bool DS_ = F4 && BR == 3;
  uint32_t c80 = 0x80808080u;
  if constexpr (DS_) asm volatile("mov.b32 %0, 0x80808080;" : "=r"(c80));
  const uint32_t esh = (lane & 1) * 16;
  int rtg = 8 * 32 * 4;
  int pn = 0, pob = 0, ep = -1;
  float sclp = 0.f;
  float* const redw = &red[0][warp][lane][0];
  const int l2e = tid >> 1, cce = tid & 1;
  const float* const redr = &red[0][0][l2e & 31][cce];
  if constexpr (!MOE_M_SMALL_T_MODULE) asm volatile("" : "+r"(rb));
  for (int it = 0; it < n; ++it) {
    const bool newpass = ++tile == ntiles || it == 0;
    if (tile == ntiles) { tile = 0; ++ps; }
    if (newpass) {
      pn = pn_s[ps]; pob = po_s[ps];
      if (tid < 64) sclp = gs[boff + pe_s[ps]] * 128.f;
      if constexpr (!MOE_M_SMALL_T_MODULE) ep = tid < 64 && (tid & 7) < pn ? plist[pob + (tid & 7)] : -1;
      if constexpr (LZ && GATED) if (tid < 64 && (tid & 7) < pn) sclp *= lzr_s[plist[pob + (tid & 7)] >> 3];
      const int c = g < pn ? plist[pob + g] : -1;
      if (c >= 0) {
        const uint4* xp = reinterpret_cast<const uint4*>(src + (size_t)(GATED ? c >> 3 : c) * KD + warp * 512 + 16 * t);
#pragma unroll
        for (int u = 0; u < 8; ++u) { xv[2 * u] = MM_XLD(xp + u * 8); xv[2 * u + 1] = MM_XLD(xp + u * 8 + 1); }
      } else {
#pragma unroll
        for (int u = 0; u < 16; ++u) xv[u] = make_uint4(0, 0, 0, 0);
      }
    }
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t w0 = 0, w1 = 0, w2 = 0;
    uint32_t sb0 = 0, sb1 = 0, sb2 = 0, sb3 = 0;
    auto quarter = [&](auto QQ) {
      constexpr int qq = decltype(QQ)::value;
      issue(QQ);
      asm volatile("cp.async.wait_group %0;\n" ::"n"(S - 1) : "memory");
      const uint32_t st = rb + ioff;
      if constexpr (qq == 0) {
        uint4 sv;
        if constexpr (!F4) {
          asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(sv.x), "=r"(sv.y) : "r"(st + Q * 512 - 8 * lane) : "memory");
          asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(sv.z) : "r"(st + Q * 512 + 256 - 12 * lane) : "memory");
          sv.w = 0;
        } else {
          sv = lds128(st + Q * 512);
        }
        if constexpr (F4) {
          const uint32_t ent = DS_ ? (sv.z >> esh) & 0xFFFFu : (lane & 1) ? (sv.z >> 16) : (sv.z & 0xFFFFu);
          auto flagged = [&]() {
            const char* s6 = reinterpret_cast<const char*>(scales) + (((size_t)(boff + pe_s[ps]) * ntiles + tile) * 8 + warp) * 384;
            const uint2 a6 = __ldg(reinterpret_cast<const uint2*>(s6 + lane * 8));
            const uint32_t c6 = __ldg(reinterpret_cast<const uint32_t*>(s6 + 256 + lane * 4));
            sb0 = f3_word(0, a6.x, a6.y, c6); sb1 = f3_word(1, a6.x, a6.y, c6);
            sb2 = f3_word(2, a6.x, a6.y, c6); sb3 = f3_word(3, a6.x, a6.y, c6);
          };
          auto window = [&]() {
            const uint32_t sl = st + Q * 512;
            if constexpr (DS_) {
              uint32_t e0, e1, e2, e3;
              asm("lop3.b32 %0, %1, 0x0F0F0F0F, %2, 0xEA;" : "=r"(e0) : "r"(sv.x), "r"(c80));
              asm("lop3.b32 %0, %1, 0x0F0F0F0F, %2, 0xEA;" : "=r"(e1) : "r"(sv.x >> 4), "r"(c80));
              asm("lop3.b32 %0, %1, 0x0F0F0F0F, %2, 0xEA;" : "=r"(e2) : "r"(sv.y), "r"(c80));
              asm("lop3.b32 %0, %1, 0x0F0F0F0F, %2, 0xEA;" : "=r"(e3) : "r"(sv.y >> 4), "r"(c80));
              asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(sl), "r"(e0), "r"(e1), "r"(e2), "r"(e3) : "memory");
            } else
            asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(sl), "r"((sv.x & 0x0F0F0F0Fu) | 0x80808080u),
                         "r"(((sv.x >> 4) & 0x0F0F0F0Fu) | 0x80808080u), "r"((sv.y & 0x0F0F0F0Fu) | 0x80808080u),
                         "r"(((sv.y >> 4) & 0x0F0F0F0Fu) | 0x80808080u) : "memory");
            __syncwarp();
            if (lane < 16 && (MOE_M_SMALL_T_MODULE ? ent != 0xFFFFu : ent < 0xFFFEu))
              asm volatile("st.shared.u8 [%0], %1;" ::"r"(sl - 16 * lane + (ent >> 7)), "r"((ent & 127u) + 64u) : "memory");
            __syncwarp();
            const uint4 pv = lds128(sl);
            sb0 = pv.x; sb1 = pv.y; sb2 = pv.z; sb3 = pv.w;
          };
          if constexpr (!MOE_M_SMALL_T_MODULE) {
            window();
            if (__any_sync(~0u, lane < 16 && ent == 0xFFFEu)) flagged();
          } else if (__any_sync(~0u, lane < 16 && ent == 0xFFFEu)) {
            flagged();
          } else {
            window();
          }
        } else {
          w0 = sv.x; w1 = sv.y; w2 = sv.z;
        }
      }
#pragma unroll
      for (int uu = 0; uu < Q; ++uu) {
        const int u = qq * Q + uu;
        uint32_t sg, sg8;
        if constexpr (F4) {
          const uint32_t bw = (u >> 1) == 0 ? sb0 : (u >> 1) == 1 ? sb1 : (u >> 1) == 2 ? sb2 : sb3;
          if (u & 1) scl<1>(bw, sg, sg8); else scl<0>(bw, sg, sg8);
        } else {
          split2(scl6(u, w0, w1, w2), sg, sg8);
        }
        const uint4 cw = lds128(st + uu * 512);
#pragma unroll
#if MOE_M_SMALL_T_MODULE
        for (int j = 0; j < 4; ++j) {
          uint32_t a[4];
          dq(pick(cw, j), sg, sg8, a);
          const uint4& xw = xv[2 * u + (j >> 1)];
          mma((j & 1) ? acc2 : acc, a, (j & 1) ? xw.z : xw.x, (j & 1) ? xw.w : xw.y);
#else
        for (int pair = 0; pair < 2; ++pair) {
          uint32_t a[4], b[4];
          dq2w(pick(cw, 2 * pair), pick(cw, 2 * pair + 1), sg, sg8, sg, sg8, a, b);
          const uint4& xw = xv[2 * u + pair];
          mma(acc, a, xw.x, xw.y);
          mma(acc2, b, xw.z, xw.w);
#endif
        }
      }
    };
    quarter(std::integral_constant<int, 0>{});
    quarter(std::integral_constant<int, 1>{});
    const int rofs = DS_ ? (rtg ^= 8 * 32 * 4) : (it & 1) * (8 * 32 * 4);
    *reinterpret_cast<float4*>(redw + rofs) =
        make_float4(acc[0] + acc2[0], acc[1] + acc2[1], acc[2] + acc2[2], acc[3] + acc2[3]);
    __syncthreads();
    if (MOE_M_SMALL_T_MODULE ? tid < 64 : ep >= 0) {
      const int l2 = l2e, g2 = l2 >> 2, col = tid & 7;
      if (!MOE_M_SMALL_T_MODULE || col < pn) {
        const int p = MOE_M_SMALL_T_MODULE ? plist[pob + col] : ep;
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) { s0 += redr[rofs + w * 32 * 4]; s1 += redr[rofs + w * 32 * 4 + 2]; }
        const float sc = sclp;
        if (GATED) {
          const float gt = s0 * sc, up = s1 * sc;
          st_bf<EL>(&out[(size_t)p * KD + tile * 8 + g2], silu_mm(gt) * up, polo);
        } else {
          st_bf<EL>(&out[(size_t)p * KD + tile * 16 + g2], s0 * sc, polo);
          st_bf<EL>(&out[(size_t)p * KD + tile * 16 + g2 + 8], s1 * sc, polo);
        }
      }
    }
  }
  } else {
  int ips = i0 / ntiles, itile = i0 - ips * ntiles, iq = 0, istage = 0, left = n * NQ;
  const uint4* cs = nullptr;
  const char* sc = nullptr;
  auto rebase = [&]() {
    const size_t tb = (size_t)(boff + pe_s[ips]) * ntiles + itile;
    cs = codes + (tb * NKB + warp * 8) * 32 + lane;
    if constexpr (SB6) sc = reinterpret_cast<const char*>(scales) + (tb * 8 + warp) * 384;
    else sc = reinterpret_cast<const char*>(scales + (tb * 8 + warp) * 32 + lane);
  };
  if (left > 0) rebase();
  auto issue = [&]() {
    if (left > 0) {
      uint4* d = ring + istage * STAGE_U4;
#pragma unroll
      for (int u = 0; u < Q; ++u) cp16e<EF>(d + u * 32, cs + u * 32, pol);
      if constexpr (SB6) {
        if (iq == 0) {
          cpsmalle<8, EF>(d + Q * 32, sc + lane * 8, pol);
          cpsmalle<4, EF>(reinterpret_cast<char*>(d + Q * 32) + 8, sc + 256 + lane * 4, pol);
        }
      } else {
        if (Q == 8) cp16e<EF>(d + Q * 32, sc, pol); else cpsmalle<2 * Q, EF>(d + Q * 32, sc, pol);
        sc += 2 * Q;
      }
      --left;
      cs += Q * 32;
      if (++iq == NQ) {
        iq = 0;
        if (++itile == ntiles) { itile = 0; ++ips; if (left > 0) rebase(); }
        else { cs += (NKB - 8) * 32; sc += SB6 ? 8 * 384 : 8 * 32 * 16 - 16; }
      }
      if (++istage == S) istage = 0;
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };
#pragma unroll
  for (int s = 0; s < S - 1; ++s) issue();
  if (!GATED) asm volatile("griddepcontrol.wait;" ::: "memory");
  int cur = -1, ps = i0 / ntiles, tile = i0 - ps * ntiles - 1, stage = S - 1;
  uint4 xv[16];
  for (int it = 0; it < n; ++it) {
    if (++tile == ntiles) { tile = 0; ++ps; }
    if (ps != cur) {
      cur = ps;
      const int c = g < pn_s[ps] ? plist[po_s[ps] + g] : -1;
      if (c >= 0) {
        const uint4* xp = reinterpret_cast<const uint4*>(src + (size_t)(GATED ? c >> 3 : c) * KD + warp * 512 + 16 * t);
#pragma unroll
        for (int u = 0; u < 8; ++u) { xv[2 * u] = MM_XLD(xp + u * 8); xv[2 * u + 1] = MM_XLD(xp + u * 8 + 1); }
      } else {
#pragma unroll
        for (int u = 0; u < 16; ++u) xv[u] = make_uint4(0, 0, 0, 0);
      }
    }
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t w0 = 0, w1 = 0, w2 = 0;
    static_assert(!SB6 || Q == 4, "the 6-bit scale layout needs 2 quarters per item");
#pragma unroll
    for (int qq = 0; qq < NQ; ++qq) {
      issue();
      if (++stage == S) stage = 0;
      asm volatile("cp.async.wait_group %0;\n" ::"n"(S - 1) : "memory");
      const uint4* st = ring + stage * STAGE_U4;
      uint4 sv8 = make_uint4(0, 0, 0, 0);
      if constexpr (SB6) { if (qq == 0) { const uint4 sv = st[Q * 32]; w0 = sv.x; w1 = sv.y; w2 = sv.z; } }
      else sv8 = st[Q * 32];
#pragma unroll
      for (int uu = 0; uu < Q; ++uu) {
        const int u = qq * Q + uu;
        uint32_t sg, sg8;
        if constexpr (SB6) split2(scl6(u, w0, w1, w2), sg, sg8);
        else if (uu & 1) scl<1>(pick(sv8, uu >> 1), sg, sg8); else scl<0>(pick(sv8, uu >> 1), sg, sg8);
        const uint4 cw = st[uu * 32];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t a[4];
          dq(pick(cw, j), sg, sg8, a);
          const uint4& xw = xv[2 * u + (j >> 1)];
          mma((j & 1) ? acc2 : acc, a, (j & 1) ? xw.z : xw.x, (j & 1) ? xw.w : xw.y);
        }
      }
    }
    *reinterpret_cast<float4*>(&red[it & 1][warp][lane][0]) =
        make_float4(acc[0] + acc2[0], acc[1] + acc2[1], acc[2] + acc2[2], acc[3] + acc2[3]);
    __syncthreads();
    if (tid < 64) {
      const int l2 = tid >> 1, cc = tid & 1, g2 = l2 >> 2, col = 2 * (l2 & 3) + cc;
      if (col < pn_s[ps]) {
        const int p = plist[po_s[ps] + col];
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) { s0 += red[it & 1][w][l2][cc]; s1 += red[it & 1][w][l2][cc + 2]; }
        const float sc = gs[boff + pe_s[ps]] * 128.f;
        if (GATED) {
          const float gt = s0 * sc, up = s1 * sc;
          st_bf<EL>(&out[(size_t)p * KD + tile * 8 + g2], silu_mm(gt) * up, polo);
        } else {
          st_bf<EL>(&out[(size_t)p * KD + tile * 16 + g2], s0 * sc, polo);
          st_bf<EL>(&out[(size_t)p * KD + tile * 16 + g2 + 8], s1 * sc, polo);
        }
      }
    }
  }
  }
}
template <bool GATED, int Q, int S, int MINB, int MAXP, bool EF, bool SB6, bool EL = false, bool AL = false, int BR = 0, bool F4 = false, bool LZ = false>
static void run(torch::Tensor& src, torch::Tensor& ids, const int* lo_ptr, int lo, int boff, int nloc, torch::Tensor& codes, torch::Tensor& scales,
                torch::Tensor& gs, torch::Tensor& out, int ntiles, int grid, const uint4* f4s = nullptr, float* lzss = nullptr) {
  const int smem = 8 * S * (Q + 1) * 32 * 16 + 1024;
  static bool init = false;
#if MOE_M_SMALL_T_MODULE
  if (!init) { cudaFuncSetAttribute(moe_mm<GATED, Q, S, MINB, MAXP, EF, SB6, EL, AL, BR, F4, LZ>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }
#else
  if (!init) { cudaFuncSetAttribute(moe_mm_pair<GATED, Q, S, MINB, MAXP, EF, SB6, EL, AL, BR, F4, LZ>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }
#endif
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
#if !MOE_M_SMALL_T_MODULE
  if (grid == 264) {
    attr[1].id = cudaLaunchAttributeClusterDimension;
    attr[1].val.clusterDim.x = 2;
    attr[1].val.clusterDim.y = 1;
    attr[1].val.clusterDim.z = 1;
    cfg.numAttrs = 2;
  }
#endif
#if MOE_M_SMALL_T_MODULE
  cudaLaunchKernelEx(&cfg, moe_mm<GATED, Q, S, MINB, MAXP, EF, SB6, EL, AL, BR, F4, LZ>, (const __nv_bfloat16*)src.data_ptr(), (const int*)ids.data_ptr<int>(),
#else
  cudaLaunchKernelEx(&cfg, moe_mm_pair<GATED, Q, S, MINB, MAXP, EF, SB6, EL, AL, BR, F4, LZ>, (const __nv_bfloat16*)src.data_ptr(), (const int*)ids.data_ptr<int>(),
#endif
                     (int)ids.numel(), lo_ptr, lo, boff, nloc, (const uint4*)codes.data_ptr(), (const uint4*)scales.data_ptr(),
                     (const float*)gs.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), ntiles, f4s, lzss);
}
"""
_CU_sa = r"""__device__ __forceinline__ unsigned sa(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ unsigned prmt(unsigned a, unsigned b, unsigned s) {
  unsigned d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
__device__ __forceinline__ unsigned rot4(unsigned a) {
  unsigned d; asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(d) : "r"(a)); return d;
}
__device__ __forceinline__ unsigned fix(unsigned p) {
  unsigned d; asm("lop3.b32 %0, %1, 0x87ff87ff, %2, 0xEA;" : "=r"(d) : "r"(p), "r"(0x38003800u)); return d;
}
__device__ __forceinline__ void decq(unsigned La, unsigned Lb, unsigned N, unsigned* o) {
  const unsigned r = rot4(N);
  o[0] = fix(prmt(La, N, 0x5140));
  o[1] = fix(prmt(La, N, 0x7362));
  o[2] = fix(prmt(Lb, r, 0x5140));
  o[3] = fix(prmt(Lb, r, 0x7362));
}
"""
_CU_mma = r"""__device__ __forceinline__ void mma(float c[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                    unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
"""
_CU_dq = r"""
__device__ __forceinline__ void dq2w(uint32_t w0, uint32_t w1, uint32_t sa, uint32_t sa8, uint32_t sb, uint32_t sb8, uint32_t a[4],
                                     uint32_t b[4]) {
  constexpr uint32_t P = 0x81C081C0u;
  const uint32_t r = __funnelshift_l(w0, w0, 14);
  a[0] = bmul(w0 & P, sa);
  a[1] = bmul(w1 & P, sa8);
  a[2] = bmul((w0 << 4) & P, sa);
  a[3] = bmul(__funnelshift_l(w0, w0, 10) & P, sa8);
  b[0] = bmul((w1 << 6) & P, sb);
  b[1] = bmul(__funnelshift_l(w1, w1, 12) & P, sb8);
  b[2] = bmul(((w1 << 2) ^ r) & P, sb);
  b[3] = bmul((__byte_perm(w0, w1, 0x2705) ^ r) & P, sb8);
}
"""
_CU_mma_2 = r"""
__device__ __forceinline__ void mma(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
"""
_CU_RT_NP = r"""
constexpr int RT_NP = 0, RT_PF = 1, RT_NPE = 33, RT_PO = 65, RT_PN = 193, RT_NL = 321, RT_PL = 322;
constexpr int RT_TB = RT_PL + 4096 + 2 + 32, RT_XGP = RT_TB + 128;
constexpr int MAXPW = 128, MAXPL = 4096, NMAX = 64, WKC = 32, WKS = 16, SLOT = 36864, WS = 3, BREG = 4096;
constexpr int B_OFF = 0, C_OFF = 16384, S_OFF = 32768, P_OFF = 32768;
"""
_CU_nn_hot = r"""
constexpr int NN_HOTB = 1 << 29;
constexpr uint32_t NN_HBB = 13312u, NN_HC = 26624u, NN_HP = 34816u;
static_assert(NN_HP + 2048u == 36864u && NN_HC + 8192u == NN_HP && 2u * NN_HBB == NN_HC, "the hot stage must fill the 36 KB slot exactly");
"""
_CU_BLOB = r"""constexpr int BLOB = 17536;
static_assert(S_OFF == C_OFF + 16384, "a big stage's codes and scales must be contiguous in shared memory");
constexpr int NN_MAX = 104;
"""
_CU_route_k = r"""
template <bool PT = false, bool LD = false, bool NC = false>
__global__ void __launch_bounds__(1024) route_k(const int* ids, int P, int lo, const int* __restrict__ lo_ptr, int nloc, int* __restrict__ rt,
                                                const uint4* x, uint4* __restrict__ xg) {
  __shared__ short loc[MAXPL], pl_s[MAXPL];
  const bool w0 = blockIdx.x == 0;
  __shared__ int cnt[32][33], run[32][33], tot[32], base[32], pf[32], npe[32], nl_s;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if constexpr (!LD) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (LD) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (lo_ptr) lo = *lo_ptr;
  for (int p = tid; p < P; p += 1024) {
    const int id = (ids[p] - lo) & 255;
    loc[p] = id < nloc ? id : -1;
  }
  cnt[warp][lane] = 0;
  __syncthreads();
  const int nb = (P + 1023) / 1024, p0 = warp * nb * 32;
  for (int b = 0; b < nb; ++b) {
    const int p = p0 + b * 32 + lane;
    const int e = p < P ? loc[p] : -1;
    const unsigned m = __match_any_sync(~0u, e);
    if (e >= 0 && lane == __ffs(m) - 1) cnt[e][warp] += __popc(m);
    __syncwarp();
  }
  __syncthreads();
  {
    const int v = cnt[warp][lane];
    int s = v;
    for (int o = 1; o < 32; o <<= 1) { const int u = __shfl_up_sync(~0u, s, o); if (lane >= o) s += u; }
    run[warp][lane] = s - v;
    if (lane == 31) tot[warp] = s;
  }
  __syncthreads();
  if (warp == 0) {
    const int cs = (NC && tot[lane] > NMAX) ? NN_MAX : NMAX;
    const int v = tot[lane], np = (v + cs - 1) / cs;
    int s = v, s2 = np;
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(~0u, s, o), u2 = __shfl_up_sync(~0u, s2, o);
      if (lane >= o) { s += u; s2 += u2; }
    }
    base[lane] = s - v; pf[lane] = s2 - np; npe[lane] = np;
    if (w0) {
      rt[RT_PF + lane] = s2 - np; rt[RT_NPE + lane] = np;
      if (lane == 31) { rt[RT_NP] = s2; rt[RT_NL] = s; }
    }
    if (lane == 31) nl_s = s;
  }
  __syncthreads();
  for (int b = 0; b < nb; ++b) {
    const int p = p0 + b * 32 + lane;
    const int e = p < P ? loc[p] : -1;
    const unsigned m = __match_any_sync(~0u, e);
    const int r0 = e >= 0 ? run[e][warp] : 0;
    if (e >= 0) {
      const int q = base[e] + r0 + __popc(m & ((1u << lane) - 1));
      pl_s[q] = p;
      if (w0) rt[RT_PL + q] = p;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(m) - 1) run[e][warp] += __popc(m);
    __syncwarp();
  }
  if (w0 && tid < 2) rt[RT_PL + MAXPL + tid] = 0;
  if (w0 && tid < 32) rt[RT_PL + MAXPL + 2 + tid] = 0;
  if (w0 && tid < 32) {
    const int cs = (NC && tot[tid] > NMAX) ? NN_MAX : NMAX;
    for (int q = 0; q < npe[tid]; ++q) {
      rt[RT_PO + pf[tid] + q] = base[tid] + q * cs;
      rt[RT_PN + pf[tid] + q] = min(cs, tot[tid] - q * cs);
    }
  }
  if constexpr (PT) {
    __shared__ int tbr[MAXPW];
    if (warp == 0) {
      int sb = 0;
      const int cs = (NC && tot[lane] > NMAX) ? NN_MAX : NMAX;
      for (int q = 0; q < npe[lane]; ++q) sb += (min(cs, tot[lane] - q * cs) + 15) >> 4;
      int sc = sb;
      for (int o = 1; o < 32; o <<= 1) { const int u2 = __shfl_up_sync(~0u, sc, o); if (lane >= o) sc += u2; }
      int b = sc - sb;
      for (int q = 0; q < npe[lane]; ++q) {
        const int p = pf[lane] + q;
        tbr[p] = 16 * b;
        if (w0) rt[RT_TB + p] = 16 * b;
        b += (min(cs, tot[lane] - q * cs) + 15) >> 4;
      }
      if (w0 && lane == 0) *reinterpret_cast<unsigned long long*>(rt + RT_XGP) = (unsigned long long)xg;
    }
    if (x == nullptr) return;
    __syncthreads();
    const int nl = nl_s, u = tid & 511, j = u >> 3, c = u & 7;
    for (int q = 2 * blockIdx.x + (tid >> 9); q < nl; q += 2 * gridDim.x) {
      const int rp = pl_s[q], e = loc[rp], r = q - base[e];
      const bool hc = NC && tot[e] > NMAX;
      const int qq = hc ? r / NN_MAX : r >> 6, ri = hc ? r - qq * NN_MAX : r & 63, cs = hc ? NN_MAX : NMAX;
      const int pn = min(cs, tot[e] - qq * cs), nbp = (pn + 15) >> 4, tb = tbr[pf[e] + qq];
      xg[((size_t)4 * tb + (size_t)j * nbp + (ri >> 4)) * 128 + (ri & 15) * 8 + (c ^ (ri & 7))] = x[(size_t)(rp >> 3) * (KD / 8) + u];
    }
  } else {
    if (x == nullptr) return;
    __syncthreads();
    const int nl = nl_s, u = tid & 511;
    for (int q = 2 * blockIdx.x + (tid >> 9); q < nl; q += 2 * gridDim.x)
      xg[(size_t)q * (KD / 8) + u] = x[(size_t)(pl_s[q] >> 3) * (KD / 8) + u];
  }
}
"""
_CU_so_tr = r"""
__device__ __forceinline__ uint4 so_trw(uint32_t* ts, uint4 v, int c) {
  *reinterpret_cast<uint4*>(ts + 4 * c) = v;
  __syncwarp();
  const uint4 o = make_uint4(ts[c], ts[8 + c], ts[16 + c], ts[24 + c]);
  __syncwarp();
  return o;
}
template <int NW>
__device__ __forceinline__ uint4 so_trs(uint4 v) {
  __shared__ __align__(16) uint32_t trs[NW][4][40];
  const int lane = threadIdx.x & 31;
  return so_trw(trs[threadIdx.x >> 5][lane >> 3], v, lane & 7);
}
"""
_CU_mkdesc = expand_wgmma_operands(r"""
__device__ __forceinline__ uint64_t mkdesc(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
template <int N> __device__ __forceinline__ void fence_regs(float* r) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
template <int NB> __device__ __forceinline__ void wgmma_nb(float* d, const uint32_t* a, uint64_t desc);
template <int NN> __device__ __forceinline__ void wgmma_nn(float* d, const uint32_t* a, uint64_t desc);
__device__ __forceinline__ void wgmma_n8(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %4, %4;\n"
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
}
__device__ __forceinline__ uint32_t mkdlo(uint32_t addr) { return ((addr & 0x3FFFF) >> 4) | (1u << 16); }
template <> __device__ __forceinline__ void wgmma_nb<1>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %8, %8;\n"
    "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,...,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), ..., "+f"(d[7])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
}
template <> __device__ __forceinline__ void wgmma_nb<2>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %16, %16;\n"
    "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,...,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), ..., "+f"(d[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
}
template <> __device__ __forceinline__ void wgmma_nb<3>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %24, %24;\n"
    "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,...,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), ..., "+f"(d[23])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
}
template <> __device__ __forceinline__ void wgmma_nb<4>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %32, %32;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,...,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), ..., "+f"(d[31])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
}
template <> __device__ __forceinline__ void wgmma_nn<24>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %12, %12;\n"
    "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0,...,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), ..., "+f"(d[11])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
}
template <> __device__ __forceinline__ void wgmma_nn<40>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %20, %20;\n"
    "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0,...,%19}, {%20,%21,%22,%23}, %24, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), ..., "+f"(d[19])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
}
template <> __device__ __forceinline__ void wgmma_nn<56>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %28, %28;\n"
    "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0,...,%27}, {%28,%29,%30,%31}, %32, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), ..., "+f"(d[27])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
}
""")
_CU_wgmma_nn_wide = expand_wgmma_operands(r"""template <> __device__ __forceinline__ void wgmma_nn<72>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %36, %36;\n"
    "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0,...,%35}, {%36,%37,%38,%39}, %40, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), ..., "+f"(d[35])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
}
template <> __device__ __forceinline__ void wgmma_nn<80>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %40, %40;\n"
    "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0,...,%39}, {%40,%41,%42,%43}, %44, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), ..., "+f"(d[39])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
}
template <> __device__ __forceinline__ void wgmma_nn<88>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %44, %44;\n"
    "wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%0,...,%43}, {%44,%45,%46,%47}, %48, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), ..., "+f"(d[43])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
}
template <> __device__ __forceinline__ void wgmma_nn<96>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %48, %48;\n"
    "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0,...,%47}, {%48,%49,%50,%51}, %52, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), ..., "+f"(d[47])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
}
template <> __device__ __forceinline__ void wgmma_nn<104>(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %52, %52;\n"
    "wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 {%0,...,%51}, {%52,%53,%54,%55}, %56, p, 1, 1, 0;\n}\n"
    : "+f"(d[0]), ..., "+f"(d[51])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc) : "memory");
}
""")
TAIL_SPLIT_EXPERTS = 2
_CU_tail = "#define TAIL_SPLIT_EXPERTS %d\n" % TAIL_SPLIT_EXPERTS
_CU_tabs = _CU_tail + r"""
struct Tabs { int pf[32], np[32], po[MAXPW], pn[MAXPW], npass, ord[MAXPW], pe[MAXPW]; };
__device__ __forceinline__ void decode2(const Tabs& T, int it, int ntb, int& e, int& pass, int& tb) {
  pass = T.ord[it / ntb];
  tb = it - (it / ntb) * ntb;
  e = T.pe[pass];
}
template <int LG>
__device__ __forceinline__ void decode2s(const Tabs& T, int it, int& e, int& pass, int& tb) {
  pass = T.ord[it >> LG];
  tb = it & ((1 << LG) - 1);
  e = T.pe[pass];
}
__device__ __forceinline__ void red_f32x2(float* a, float lo, float hi) { asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" :: "l"(a), "f"(lo), "f"(hi) : "memory"); }
__device__ __forceinline__ void post_f32x2(float* a, float lo, float hi, bool add) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %3, 0;\n\t@p red.global.add.v2.f32 [%0], {%1, %2};\n\t@!p st.global.v2.f32 [%0], {%1, %2};\n\t}"
               :: "l"(a), "f"(lo), "f"(hi), "r"((uint32_t)add) : "memory");
}
template <int NS>
__device__ __forceinline__ int tail_item(int r, int whole, int& part) {
  static_assert(NS == 2 || NS == 4);
  if (r < whole) { part = -1; return r; }
  part = (r - whole) & (NS - 1);
  return whole + ((r - whole) >> (NS / 2));
}
template <bool PN>
__device__ __forceinline__ int tail_experts(const Tabs& T, int cap) {
  int n = 0;
  while (n < min(cap, T.npass) && T.np[T.pe[T.ord[T.npass - 1 - n]]] == 1 && (!PN || T.pn[T.ord[T.npass - 1 - n]] <= NMAX)) ++n;
  return n;
}
"""
_CU_mbar = r"""
__device__ __forceinline__ void mbar_init(uint32_t bar, int cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  do {
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void spin_ge(const void* p, int need) {
  unsigned polls = 0;
  for (;;) {
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    if (v >= need) break;
    if (++polls >> 26) __trap();
  }
}
"""
_CU_prep_scales = r"""
constexpr int NCW = 8;
template <bool CS = false>
__device__ __forceinline__ bool prep_scales(uint8_t* ring, uint32_t bars, int k, const volatile int* meta) {
  const int lane = threadIdx.x & 31, s = k % WS;
  mbar_wait(bars + 8 * s, (k / WS) & 1);
  if (meta[s] < 0) {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    mbar_arrive(bars + 8 * (2 * WS + s));
    return false;
  }
  const uint4* raw = reinterpret_cast<const uint4*>(ring + s * SLOT + S_OFF);
  uint4* prep = reinterpret_cast<uint4*>(ring + s * SLOT + P_OFF);
  uint4 rv[4];
#pragma unroll
  for (int h = 0; h < 4; ++h) rv[h] = raw[lane + 32 * h];
  __syncwarp();
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    const uint4 v = rv[h];
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      o[i] = __byte_perm(pick(v, i >> 1), 0, (i & 1) ? 0x4342 : 0x4140) * 16u + 0x76007600u;
    }
    if (CS) {
      prep[lane + 32 * (2 * h)] = make_uint4(o[0], o[1], o[2], o[3]);
      prep[lane + 32 * (2 * h + 1)] = make_uint4(o[4], o[5], o[6], o[7]);
    } else {
      prep[2 * (lane + 32 * h)] = make_uint4(o[0], o[1], o[2], o[3]);
      prep[2 * (lane + 32 * h) + 1] = make_uint4(o[4], o[5], o[6], o[7]);
    }
  }
  __syncwarp();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  mbar_arrive(bars + 8 * (2 * WS + s));
  return true;
}
"""
_CU_produce = r"""
template <bool RC> struct RingPos {
  int k, s_;
  uint32_t ph_;
  __device__ __forceinline__ int s() const { return RC ? s_ : k % WS; }
  __device__ __forceinline__ uint32_t ph() const { return RC ? ph_ : (uint32_t)((k / WS) & 1); }
  __device__ __forceinline__ void adv() {
    ++k;
    if (RC) { if (++s_ == WS) { s_ = 0; ph_ ^= 1u; } }
  }
};
"""
_CU_decode2 = (_CU_tabs + r"""#if MOE_W_MODULE
struct T1Nl { int n; float* sb; int* smap; __device__ __forceinline__ operator int() const { return n; } };
#endif
""" + _CU_mbar + _CU_prep_scales + r"""
#if MOE_W_MODULE
template <bool NN = false>
#endif
__device__ __forceinline__ void prep_loop4(uint8_t* ring, uint32_t bars, const volatile int* meta, uint32_t c7e) {
  const int lane = threadIdx.x & 31;
  int s = 0;
  uint32_t ph = 0u;
  while (true) {
    mbar_wait(bars + 8 * s, ph);
#if MOE_W_MODULE
    if constexpr (NN) {
      const int mh = meta[s];
      if (mh >= 0 && (mh & NN_HOTB)) {
        const uint8_t* rh = ring + s * SLOT + NN_HP;
        const uint4 a0 = reinterpret_cast<const uint4*>(rh)[lane];
        const uint32_t ew = reinterpret_cast<const uint32_t*>(rh + 1024)[lane];
        uint4* prep = reinterpret_cast<uint4*>(ring + s * SLOT + NN_HP);
        __syncwarp();
        const uint32_t flip = ((uint32_t)mh >> 20) & 1024u;
        uint32_t pa[2], pv[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const uint32_t x = u ? (ew >> 16) : (ew & 0xFFFFu), c = x & 31u;
          pa[u] = (x >> 5) ^ flip;
          pv[u] = (c << 4) + 0x7C80u + (((c + 8u) & 32u) << 3);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint32_t o[8];
#pragma unroll
          for (int t = 0; t < 2; ++t) {
            const uint32_t w = t ? ((h & 1) ? a0.w : a0.y) : ((h & 1) ? a0.z : a0.x);
            o[4 * t] = ((w << 4) & 0x00F000F0u) | c7e;
            o[4 * t + 1] = (w & 0x00F000F0u) | c7e;
            o[4 * t + 2] = ((w >> 4) & 0x00F000F0u) | c7e;
            o[4 * t + 3] = ((w >> 8) & 0x00F000F0u) | c7e;
          }
          prep[lane + 32 * (2 * h)] = make_uint4(o[0], o[1], o[2], o[3]);
          prep[lane + 32 * (2 * h + 1)] = make_uint4(o[4], o[5], o[6], o[7]);
        }
        __syncwarp();
        uint16_t* p16 = reinterpret_cast<uint16_t*>(prep);
        if (pa[0] < 1024u) p16[pa[0]] = (uint16_t)pv[0];
        if (pa[1] < 1024u) p16[pa[1]] = (uint16_t)pv[1];
        __syncwarp();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        mbar_arrive(bars + 8 * (2 * WS + s));
        if (++s == WS) { s = 0; ph ^= 1u; }
        continue;
      }
    }
#endif
    const uint8_t* raw = ring + s * SLOT + S_OFF;
    const uint4 a0 = reinterpret_cast<const uint4*>(raw)[lane];
    const uint4 a1 = reinterpret_cast<const uint4*>(raw + 512)[lane];
    const uint32_t ew = reinterpret_cast<const uint32_t*>(raw + 1024)[lane];
    const int m = meta[s];
    if (m < 0) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      mbar_arrive(bars + 8 * (2 * WS + s));
      return;
    }
    uint4* prep = reinterpret_cast<uint4*>(ring + s * SLOT + P_OFF);
    __syncwarp();
    const uint32_t flip = ((uint32_t)m >> 20) & 1024u;
    uint32_t pa[2], pv[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint32_t x = u ? (ew >> 16) : (ew & 0xFFFFu), c = x & 31u;
      pa[u] = (x >> 5) ^ flip;
      pv[u] = (c << 4) + 0x7C80u + (((c + 8u) & 32u) << 3);
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const uint4 av = (h >> 1) ? a1 : a0;
      uint32_t o[8];
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        const uint32_t w = t ? ((h & 1) ? av.w : av.y) : ((h & 1) ? av.z : av.x);
        o[4 * t] = ((w << 4) & 0x00F000F0u) | c7e;
        o[4 * t + 1] = (w & 0x00F000F0u) | c7e;
        o[4 * t + 2] = ((w >> 4) & 0x00F000F0u) | c7e;
        o[4 * t + 3] = ((w >> 8) & 0x00F000F0u) | c7e;
      }
      prep[lane + 32 * (2 * h)] = make_uint4(o[0], o[1], o[2], o[3]);
      prep[lane + 32 * (2 * h + 1)] = make_uint4(o[4], o[5], o[6], o[7]);
    }
    __syncwarp();
    uint16_t* p16 = reinterpret_cast<uint16_t*>(prep);
    p16[pa[0]] = (uint16_t)pv[0];
    p16[pa[1]] = (uint16_t)pv[1];
    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    mbar_arrive(bars + 8 * (2 * WS + s));
    if (++s == WS) { s = 0; ph ^= 1u; }
  }
}
"""
               + _CU_produce)
_CU_so_lds = r"""
constexpr int SB6W = 768, BLOB6 = 16384 + 2 * SB6W, BLOBSO = BLOB6 + 2 * SB6W;
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t ldsu16(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u16 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t ldsu8(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u8 %0, [%1];\n" : "=r"(v) : "r"(a) : "memory");
  return v;
}
template <bool BIG>
__device__ __forceinline__ uint32_t so_pair(int kb, uint32_t w, uint32_t y, uint32_t c96) {
  constexpr uint32_t M = 0x03F003F0u;
  if constexpr (BIG) {
    if (kb == 0) return (w & M) | c96;
    if (kb == 1) return ((w >> 6) & M) | c96;
    if (kb == 2) return ((y << 4) & M) | c96;
    return ((y >> 2) & M) | c96;
  } else {
    if (kb == 0) return ((w << 4) & M) | c96;
    return ((w >> 2) & M) | c96 | ((y << 10) & 0x03C00000u);
  }
}
"""
_CU_lds32 = (r"""#if MOE_W_MODULE
""" + _CU_so_lds
             + r"""#endif // lint: ok E12
template <bool GATED, int NB, bool N8 = false, class RP = RingPos<false>, bool CS = false, bool MS = false, int NN = 0, bool PTS = false,
#if MOE_W_MODULE
          bool SH = false, bool SO = false, bool BIG = (NB <= 2), bool HOT = false, bool RS = false, bool QUARTER = false, bool UR = false>
#else
          bool SH = false, bool BIG = (NB <= 2), int SPL = 0>
#endif
__device__ __forceinline__ void consume_item(RP& k, uint8_t* ring, uint32_t ring_s, uint32_t bars, const int* rt,
                                             const float* gs, __nv_bfloat16* out, int lo, int e, int tb, int po, int pn, int ptb = 0,
#if MOE_W_MODULE
                                             int quarter = 0, float* partial = nullptr) {
#else
                                             int qq = -1) {
#endif
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int j = warp;
#if MOE_W_MODULE
  uint32_t c96 = 0x7C007C00u | ((uint32_t)lo >> 31);
  uint32_t sot = tid;
  if constexpr (SO) asm volatile("" : "+r"(c96), "+r"(sot));
#else
  constexpr bool UR = false;
#endif
  constexpr int NA = N8 ? 4 : NN ? NN / 2 : 8 * NB;
  float acc[NA];
#pragma unroll
  for (int i = 0; i < NA; ++i) acc[i] = 0.f;
  const float gsv = gs[lo + e];
  int pl0 = 0, pl1 = 0;
  if (!GATED) {
    if (lane < pn) pl0 = rt[RT_PL + po + lane];
    if (lane + 32 < pn) pl1 = rt[RT_PL + po + 32 + lane];
  }
#if MOE_W_MODULE
  constexpr int NSTAGE = BIG ? WKS : WKC;
  const int kc0_ = QUARTER ? quarter * (NSTAGE / 4) : 0, kc1_ = QUARTER ? kc0_ + NSTAGE / 4 : NSTAGE;
#else
  if constexpr (SPL != 1) qq = -1;
  const int kc0_ = 0, kc1_ = qq < 0 ? (BIG ? WKS : WKC) : (BIG ? WKS : WKC) / 2;
#endif
  for (int kc = kc0_; kc < kc1_; ++kc, k.adv()) {
    const int s = k.s();
#if MOE_W_MODULE
    mbar_wait(bars + 8 * ((SO ? 0 : 2 * WS) + s), k.ph());
#else
    mbar_wait(bars + 8 * (2 * WS + s), k.ph());
#endif
    const uint8_t* st = ring + s * SLOT;
    const uint4* cs = reinterpret_cast<const uint4*>(st + C_OFF);
    const uint4* ps = reinterpret_cast<const uint4*>(st + P_OFF);
    const uint32_t sst_ = ring_s + s * SLOT;
#if MOE_W_MODULE
    uint32_t sow = 0u, soy = 0u;
    if constexpr (SO) {
      const uint32_t srec = sst_ + (HOT ? NN_HP : (uint32_t)S_OFF);
      if constexpr (BIG) {
        sow = lds32(srec + 4 * sot);
        soy = __byte_perm(ldsu16(srec + 1024 + 2 * sot), sow, 0x6140);
      } else {
        soy = ldsu16(srec + 2 * sot);
        sow = __byte_perm(soy, ldsu8(srec + 512 + sot), 0x2410);
      }
    }
#endif
#define CSL(i) (SH ? lds128(sst_ + C_OFF + 16 * (i)) : cs[i])
#define PSL(i) (SH ? lds128(sst_ + P_OFF + 16 * (i)) : ps[i])
    if constexpr (MS) {
      static_assert(NA == 4, "the two-word code layout pairs the multi-stage path on the 8-row loop only");
      const int ln = lane & 7, lm = lane >> 3;
      const uint32_t bs_ = ring_s + s * SLOT + B_OFF;
#pragma unroll
      for (int kb = 0; kb < (BIG ? 4 : 2); ++kb) {
        const uint4 cw = CSL((kb >> 1) * 512 + (j * 2 + (kb & 1)) * 32 + lane);
#if MOE_W_MODULE
        const uint4 pv = SO ? make_uint4(0u, 0u, 0u, 0u) : CS ? PSL((kb >> 1) * 128 + 64 * (j >> 2) + 8 * (j & 3) + g + 32 * (kb & 1))
#else
        const uint4 pv = CS ? PSL((kb >> 1) * 128 + 64 * (j >> 2) + 8 * (j & 3) + g + 32 * (kb & 1))
#endif
                            : PSL((kb >> 1) * 128 + (j * 8 + g) * 2 + (kb & 1));
#pragma unroll
        for (int q = 0; q < 4; q += 2) {
          uint32_t b[4];
          const int c = (q + (lm >> 1)) * 2 + (lm & 1);
#if MOE_W_MODULE
          const uint32_t ad = bs_ + kb * (SO ? 1024 : BIG ? BREG : 2 * BREG) + ln * 128 + ((c ^ ln) << 4);
#else
          const uint32_t ad = bs_ + kb * (BIG ? BREG : 2 * BREG) + ln * 128 + ((c ^ ln) << 4);
#endif
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                       : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(ad) : "memory");
          uint32_t a2[2][4];
          uint32_t s0, s08, s1, s18;
#if MOE_W_MODULE
          split2(SO ? so_pair<BIG>(kb, sow, soy, c96) : pick(pv, q), s0, s08);
          split2(SO ? so_pair<BIG>(kb, sow, soy, c96) : pick(pv, q + 1), s1, s18);
#else
          split2(pick(pv, q), s0, s08);
          split2(pick(pv, q + 1), s1, s18);
#endif
          dq2w(pick(cw, q), pick(cw, q + 1), s0, s08, s1, s18, a2[0], a2[1]);
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            uint32_t am[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) am[i] = a2[h][i];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                         : "r"(am[0]), "r"(am[1]), "r"(am[2]), "r"(am[3]), "r"(b[2 * h]), "r"(b[2 * h + 1]));
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      mbar_arrive(bars + 8 * (WS + s));
      continue;
    }
#if MOE_W_MODULE
    if constexpr (HOT) {
      static_assert(SH && !BIG && !MS && !N8 && NN >= 72 && NN <= NN_MAX && CS, "long passes run as shared 128-column items only");
      uint32_t ah[2][4];
      uint64_t dsc = UR ? 0 : ((uint64_t)0x40000040u << 32) | __reduce_min_sync(~0u, mkdlo(ring_s + s * SLOT + B_OFF));
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        const uint4 cw = lds128(sst_ + NN_HC + 16 * ((j * 2 + kb) * 32 + lane));
        const uint4 pv = SO ? make_uint4(0u, 0u, 0u, 0u) : lds128(sst_ + NN_HP + 16 * (64 * (j >> 2) + 8 * (j & 3) + g + 32 * kb));
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          uint32_t s0, s08, s1, s18;
          split2(SO ? so_pair<BIG>(kb, sow, soy, c96) : pick(pv, 2 * p), s0, s08);
          split2(SO ? so_pair<BIG>(kb, sow, soy, c96) : pick(pv, 2 * p + 1), s1, s18);
          const uint32_t w0 = pick(cw, 2 * p), w1 = pick(cw, 2 * p + 1);
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int stp = kb * 4 + 2 * p + h;
            if (stp >= 2) asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            if (h == 0) dq2w_lo(w0, w1, s0, s08, ah[stp & 1]);
            else dq2w_hi(w0, w1, s1, s18, ah[stp & 1]);
            fence_regs<NA>(acc);
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            if (UR && stp == 0) dsc = ((uint64_t)0x40000040u << 32) | __reduce_min_sync(~0u, mkdlo(ring_s + s * SLOT + B_OFF));
            wgmma_nn<NN>(acc, ah[stp & 1], dsc);
            dsc += (stp & 3) < 3 ? 2ull : (uint64_t)((NN_HBB - 96) >> 4);
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            if (stp == 7) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          }
        }
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      fence_regs<NA>(acc);
      mbar_arrive(bars + 8 * (WS + s));
      continue;
    }
#endif
    uint32_t a[8][4];
    uint64_t dsc = UR ? 0 : ((uint64_t)0x40000040u << 32) | __reduce_min_sync(~0u, mkdlo(ring_s + s * SLOT + B_OFF));
#pragma unroll
    for (int kb = 0; kb < (BIG ? 4 : 2); ++kb) {
      if (BIG && kb >= 2) asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      const uint4 cw = CSL((kb >> 1) * 512 + (j * 2 + (kb & 1)) * 32 + lane);
#if MOE_W_MODULE
      const uint4 pv = SO ? make_uint4(0u, 0u, 0u, 0u) : CS ? PSL((kb >> 1) * 128 + 64 * (j >> 2) + 8 * (j & 3) + g + 32 * (kb & 1))
#else
      const uint4 pv = CS ? PSL((kb >> 1) * 128 + 64 * (j >> 2) + 8 * (j & 3) + g + 32 * (kb & 1))
#endif
                          : PSL((kb >> 1) * 128 + (j * 8 + g) * 2 + (kb & 1));
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        uint32_t s0, s08, s1, s18;
#if MOE_W_MODULE
        split2(SO ? so_pair<BIG>(kb, sow, soy, c96) : pick(pv, 2 * p), s0, s08);
        split2(SO ? so_pair<BIG>(kb, sow, soy, c96) : pick(pv, 2 * p + 1), s1, s18);
#else
        split2(pick(pv, 2 * p), s0, s08);
        split2(pick(pv, 2 * p + 1), s1, s18);
#endif
        dq2w(pick(cw, 2 * p), pick(cw, 2 * p + 1), s0, s08, s1, s18, a[(kb & 1) * 4 + 2 * p], a[(kb & 1) * 4 + 2 * p + 1]);
      }
      fence_regs<NA>(acc);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      if (UR && kb == 0) dsc = ((uint64_t)0x40000040u << 32) | __reduce_min_sync(~0u, mkdlo(ring_s + s * SLOT + B_OFF));
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        if constexpr (N8) wgmma_n8(acc, a[(kb & 1) * 4 + q], dsc);
        else if constexpr (NN != 0) wgmma_nn<NN>(acc, a[(kb & 1) * 4 + q], dsc);
        else wgmma_nb<NB>(acc, a[(kb & 1) * 4 + q], dsc);
        dsc += q < 3 ? 2ull : (uint64_t)(((BIG ? BREG : 2 * BREG) - 96) >> 4);
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      if (kb == (BIG ? 3 : 1)) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fence_regs<NA>(acc);
    mbar_arrive(bars + 8 * (WS + s));
  }
  const float sc = gsv * 128.f;
  const int tg = tb * 8 + j;
#pragma unroll
  for (int i = 0; i < NA / 4; ++i) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int col = 8 * i + 2 * t + h;
      int pq = 0;
#if MOE_W_MODULE
      if constexpr (!GATED) { if (8 * i < 64) pq = __shfl_sync(~0u, 8 * i < 32 ? pl0 : pl1, col & 31); }
      if constexpr (QUARTER) {
        const float v0 = acc[4 * i + h] * sc, v1 = acc[4 * i + 2 + h] * sc;
        const float o0 = __shfl_xor_sync(~0u, v0, 4), o1 = __shfl_xor_sync(~0u, v1, 4);
        if (col < pn && !(g & 1)) {
          const size_t p = 8 * i < 64 ? pq : rt[RT_PL + po + col];
          red_f32x2(partial + p * KD + tg * 16 + g, v0, o0);
          red_f32x2(partial + p * KD + tg * 16 + g + 8, v1, o1);
        }
        continue;
      }
#else
      if constexpr (!GATED) pq = __shfl_sync(~0u, 8 * i < 32 ? pl0 : pl1, col & 31);
      if constexpr (SPL == 1) {
        const float v0 = acc[4 * i + h] * sc, v1 = acc[4 * i + 2 + h] * sc;
        const float o0 = __shfl_xor_sync(~0u, v0, 4), o1 = __shfl_xor_sync(~0u, v1, 4);
        if (col < pn && !(g & 1)) {
          const size_t p = pq;
          post_f32x2(reinterpret_cast<float*>(out) + p * KD + tg * 16 + g, v0, o0, kc1_ != (BIG ? WKS : WKC));
          post_f32x2(reinterpret_cast<float*>(out) + p * KD + tg * 16 + g + 8, v1, o1, kc1_ != (BIG ? WKS : WKC));
        }
      } else
#endif
      if (col < pn) {
#if MOE_W_MODULE
        const size_t p = GATED ? po + col : (8 * i < 64 ? pq : rt[RT_PL + po + col]);
#else
        const size_t p = GATED ? po + col : pq;
#endif
        const float v0 = acc[4 * i + h] * sc, v1 = acc[4 * i + 2 + h] * sc;
        if (GATED) {
          float th;
          const float hg = v0 * 0.5f;
          asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(hg));
          const float r = fmaf(hg, th, hg);
#if MOE_W_MODULE
          out[PTS ? ((size_t)ptb + (size_t)tb * (RS ? (size_t)((pn + 15) >> 4) : (size_t)NB) + (col >> 4)) * 1024 + (col & 15) * 64 + ((j ^ (col & 7)) << 3) + g
#else
          out[PTS ? ((size_t)ptb + (size_t)tb * NB + (col >> 4)) * 1024 + (col & 15) * 64 + ((j ^ (col & 7)) << 3) + g
#endif
                  : p * KD + tg * 8 + g] = __float2bfloat16(r * v1);
        } else {
          out[p * KD + tg * 16 + g] = __float2bfloat16(v0);
          out[p * KD + tg * 16 + g + 8] = __float2bfloat16(v1);
        }
      }
    }
  }
}
struct GemmP { const uint4* codes; const uint4* scales; const float* gs; __nv_bfloat16* out; int ntb; int n8; int ms; };
template <bool PT = false>
__device__ __forceinline__ void produce_flat(const Tabs& T, const GemmP P13, const GemmP P2, int lo, int t13, int total,
                                             int* ctr, int* rdy, uint8_t* ring, uint32_t bars, volatile int* meta,
                                             const CUtensorMap* tm13, const CUtensorMap* tm2, const CUtensorMap* tm13h,
                                             const CUtensorMap* tm2h, int b8, bool ng = false) {
  int k = 0;
  const int* rt_ = ctr - (RT_PL + MAXPL);
  const char* xgt = PT ? reinterpret_cast<const char*>(*reinterpret_cast<const unsigned long long*>(rt_ + RT_XGP)) : nullptr;
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  while (true) {
    if (k >= WS) mbar_wait(bars + 8 * (WS + k % WS), ((k / WS) + 1) & 1);
    const int it = atomicAdd(ctr, 1);
    if (it >= total) {
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      meta[k % WS] = -1;
      mbar_arrive(bars + 8 * (k % WS));
      return;
    }
    const bool gated = it < t13;
    const uint4* pc = gated ? P13.codes : P2.codes;
    const uint4* ps_ = gated ? P13.scales : P2.scales;
    const int pntb = gated ? P13.ntb : P2.ntb;
    int e, pass, tb;
    decode2(T, gated ? it : it - t13, pntb, e, pass, tb);
    const int po = T.po[pass], nb = (T.pn[pass] + 15) >> 4;
    const bool h8 = b8 && (gated ? P13.n8 : P2.n8) && T.pn[pass] <= 8;
    const CUtensorMap* tmap = gated ? (h8 ? tm13h : tm13) : (h8 ? tm2h : tm2);
    const bool big = nb <= 2;
    const bool l8 = ng && nb >= 2 && T.pn[pass] - 16 * (nb - 1) <= 8;
    const CUtensorMap* tmapl = l8 ? (gated ? tm13h : tm2h) : tmap;
    const size_t blk0 = ((size_t)(lo + e) * pntb + tb) * WKC;
    if (!gated) {
      const int need = P13.ntb * T.np[e];
      spin_ge(rdy + e, need);
      asm volatile("fence.proxy.async.global;" ::: "memory");
    }
    for (int kc = 0; kc < (big ? WKS : WKC); ++kc, ++k) {
      const int s = k % WS;
      if (kc > 0 && k >= WS) mbar_wait(bars + 8 * (WS + s), ((k / WS) + 1) & 1);
      meta[s] = it;
      const uint32_t full = bars + 8 * s;
      const uint32_t st = (uint32_t)__cvta_generic_to_shared(ring + s * SLOT);
      const int kk = big ? 2 * kc : kc;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(full),
                   "r"((big ? 18432 + nb * 8192 : 9216 + nb * 4096) - ((h8 || (l8 && !PT)) ? (big ? 4096 : 2048) : 0)) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                   ::"r"(st + C_OFF), "l"(pc + (blk0 + kk) * 512), "r"(big ? 16384 : 8192), "r"(full), "l"(pol) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                   ::"r"(st + S_OFF), "l"(ps_ + (blk0 + kk) * 64), "r"(big ? 2048 : 1024), "r"(full), "l"(pol) : "memory");
      if constexpr (PT) {
        const int nreg = big ? 4 : 2, rs = big ? BREG : 2 * BREG;
        const char* xb = (gated ? xgt : reinterpret_cast<const char*>(P13.out)) + ((size_t)4 * rt_[RT_TB + pass] + (size_t)kc * nreg * nb) * 2048;
        if (!h8 && nb * 2048 == rs) {
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                       ::"r"(st + B_OFF), "l"(xb), "r"(nreg * nb * 2048), "r"(full) : "memory");
        } else {
          for (int h = 0; h < nreg; ++h)
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                         ::"r"(st + B_OFF + h * rs), "l"(xb + (size_t)h * nb * 2048), "r"(h8 ? 1024 : nb * 2048), "r"(full) : "memory");
        }
      } else {
      for (int i = 0; i < nb; ++i)
        for (int h = 0; h < (big ? 4 : 2); ++h)
          asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                       ::"r"(st + B_OFF + h * (big ? BREG : 2 * BREG) + i * 2048), "l"(i == nb - 1 ? tmapl : tmap), "r"(kc * (big ? 256 : 128) + h * 64),
                         "r"(po + 16 * i), "r"(full)
                       : "memory");
      }
    }
  }
#if MOE_W_MODULE
}
#else
}
#endif
#if MOE_W_MODULE
template <bool BIG, int NB, bool H8, bool L8, bool PT, bool F8 = false, bool SO = false, bool H8B = false>
#else
template <bool BIG, int NB, bool H8, bool L8, bool PT, bool F8 = false, bool SPL = false>
#endif
__device__ __forceinline__ void produce_item(int it, int& k, int& s, uint32_t& ph, const uint8_t* pb, const uint8_t* sb, int po,
                                             const CUtensorMap* tmap, const CUtensorMap* tmapl, const char* xbi,
#if MOE_W_MODULE
                                             uint32_t bars, uint32_t ring0, volatile int* meta, uint64_t pol, int quarter = -1) {
#else
                                             uint32_t bars, uint32_t ring0, volatile int* meta, uint64_t pol, const int* gd = nullptr, int nl = 0, int qq = -1) {
#endif
  constexpr int NST = BIG ? WKS : WKC, H = BIG ? 4 : 2, HB = BIG ? BREG : 2 * BREG, KW = BIG ? 256 : 128;
#if MOE_W_MODULE
  const int kc0 = quarter < 0 ? 0 : quarter * (NST / 4), kc1 = quarter < 0 ? NST : kc0 + NST / 4;
  constexpr int BS = SO ? BLOBSO : BLOB, BL = SO ? BLOB6 : BLOB;
  constexpr uint32_t TX = (F8 ? (BIG ? 18432 + NB * 8192 : 9216 + NB * 4096) : SO ? (BIG ? BLOB6 + NB * 8192 : 8960 + NB * 4096) : (BIG ? BLOB + NB * 8192 : 8832 + NB * 4096))
#else
  if constexpr (!SPL) qq = -1;
  const int kc0 = qq < 0 ? 0 : qq * (NST / 2), kc1 = qq < 0 ? NST : kc0 + NST / 2;
  constexpr uint32_t TX = (F8 ? (BIG ? 18432 + NB * 8192 : 9216 + NB * 4096) : (BIG ? BLOB + NB * 8192 : 8832 + NB * 4096))
#endif
                         - ((H8 || (L8 && !PT)) ? (BIG ? 4096 : 2048) : 0);
#pragma unroll 1
  for (int kc = kc0; kc < kc1; ++kc) {
    if (kc > kc0 && k >= WS) mbar_wait(bars + 8 * (WS + s), ph ^ 1u);
    meta[s] = (BIG || F8) ? it : (it | ((kc & 1) << 30));
    const uint32_t full = bars + 8 * s;
    const uint32_t st = ring0 + s * SLOT;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(full), "n"(TX) : "memory");
    if constexpr (BIG) {
      if constexpr (F8) {
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                     ::"r"(st + C_OFF), "l"(pb + (size_t)kc * BLOB), "n"(16384), "r"(full), "l"(pol) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                     ::"r"(st + S_OFF), "l"(sb + (size_t)kc * 2048), "n"(2048), "r"(full), "l"(pol) : "memory");
      } else
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
#if MOE_W_MODULE
                   ::"r"(st + C_OFF), "l"(pb + (size_t)kc * BS), "n"(BL), "r"(full), "l"(pol) : "memory");
#else
                   ::"r"(st + C_OFF), "l"(pb + (size_t)kc * BLOB), "n"(BLOB), "r"(full), "l"(pol) : "memory");
#endif
    } else {
#if MOE_W_MODULE
      const uint8_t* q = pb + (size_t)(kc >> 1) * BS;
#else
      const uint8_t* q = pb + (size_t)(kc >> 1) * BLOB;
#endif
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                   ::"r"(st + C_OFF), "l"(q + (kc & 1) * 8192), "n"(8192), "r"(full), "l"(pol) : "memory");
#if MOE_W_MODULE
      if constexpr (SO) {
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                     ::"r"(st + S_OFF), "l"(q + BLOB6 + (kc & 1) * SB6W), "n"(SB6W), "r"(full), "l"(pol) : "memory");
      } else if constexpr (F8) {
#else
      if constexpr (F8) {
#endif
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                     ::"r"(st + S_OFF), "l"(sb + (size_t)kc * 1024), "n"(1024), "r"(full), "l"(pol) : "memory");
      } else {
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                   ::"r"(st + S_OFF), "l"(q + 16384 + (kc & 1) * 512), "n"(512), "r"(full), "l"(pol) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                   ::"r"(st + S_OFF + 1024), "l"(q + 17408), "n"(128), "r"(full), "l"(pol) : "memory");
      }
    }
    if constexpr (PT) {
#if MOE_W_MODULE
      const char* xb = xbi + (size_t)kc * H * NB * 2048;
      if constexpr (H8B) {
        static_assert(H8 && BIG && NB == 1 && SO, "the 8-row hot form needs owned-scale 8-row multi-stage items");
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                     ::"r"(st + B_OFF), "l"(tmap), "r"(0), "r"(po + kc * H), "r"(full) : "memory");
      } else if constexpr (!H8 && NB * 2048 == HB) {
#else
      int j0 = kc;
      if (gd) {
        static_assert(WKS > WS && WKC > WS, "the first item must outlast the ring");
        if (kc == 0) {
    spin_ge(gd, nl);
    asm volatile("fence.proxy.async.global;" ::: "memory");
          j0 = 0;
        }
      }
      for (int j = j0; j <= kc; ++j) {
        const uint32_t stj = st - (uint32_t)(kc - j) * SLOT, fullj = full - 8u * (uint32_t)(kc - j);
      const char* xb = xbi + (size_t)j * H * NB * 2048;
      if constexpr (!H8 && NB * 2048 == HB) {
#endif
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
#if MOE_W_MODULE
                     ::"r"(st + B_OFF), "l"(xb), "n"(H * NB * 2048), "r"(full) : "memory");
#else
                     ::"r"(stj + B_OFF), "l"(xb), "n"(H * NB * 2048), "r"(fullj) : "memory");
#endif
      } else {
#pragma unroll
        for (int h = 0; h < H; ++h)
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
#if MOE_W_MODULE
                       ::"r"(st + B_OFF + h * HB), "l"(xb + (size_t)h * NB * 2048), "n"(H8 ? 1024 : NB * 2048), "r"(full) : "memory");
#else
                       ::"r"(stj + B_OFF + h * HB), "l"(xb + (size_t)h * NB * 2048), "n"(H8 ? 1024 : NB * 2048), "r"(fullj) : "memory");
      }
#endif
      }
    } else {
      const int kx = kc * KW;
#pragma unroll
      for (int i = 0; i < NB; ++i)
#pragma unroll
        for (int h = 0; h < H; ++h)
          asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                       ::"r"(st + B_OFF + h * HB + i * 2048), "l"((L8 && i == NB - 1) ? tmapl : tmap), "r"(kx + h * 64),
                         "r"(po + 16 * i), "r"(full)
                       : "memory");
    }
    ++k;
    if (++s == WS) { s = 0; ph ^= 1u; }
  }
}
#if MOE_W_MODULE
template <bool PT, bool SO = false>
__device__ __forceinline__ void produce_item_hot(int it, int& k, int& s, uint32_t& ph, const uint8_t* pb, int nb, int nn,
                                                 const char* xbi, uint32_t bars, uint32_t ring0, volatile int* meta, uint64_t pol) {
  static_assert(PT, "long passes need the pre-tiled image");
  const uint32_t bb = (uint32_t)nn * 128u, tx = 2u * bb + (SO ? 8960u : 8832u);
#pragma unroll 1
  for (int kc = 0; kc < WKC; ++kc) {
    if (kc > 0 && k >= WS) mbar_wait(bars + 8 * (WS + s), ph ^ 1u);
    meta[s] = it | ((kc & 1) << 30) | NN_HOTB;
    const uint32_t full = bars + 8 * s;
    const uint32_t st = ring0 + s * SLOT;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(full), "r"(tx) : "memory");
    const uint8_t* q = pb + (size_t)(kc >> 1) * (SO ? BLOBSO : BLOB);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                 ::"r"(st + NN_HC), "l"(q + (kc & 1) * 8192), "n"(8192), "r"(full), "l"(pol) : "memory");
    if constexpr (SO) {
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                   ::"r"(st + NN_HP), "l"(q + BLOB6 + (kc & 1) * SB6W), "n"(SB6W), "r"(full), "l"(pol) : "memory");
    } else {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                 ::"r"(st + NN_HP), "l"(q + 16384 + (kc & 1) * 512), "n"(512), "r"(full), "l"(pol) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                 ::"r"(st + NN_HP + 1024), "l"(q + 17408), "n"(128), "r"(full), "l"(pol) : "memory");
    }
    const char* xb = xbi + (size_t)kc * 2 * nb * 2048;
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 ::"r"(st), "l"(xb), "r"(bb), "r"(full) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 ::"r"(st + NN_HBB), "l"(xb + (size_t)nb * 2048), "r"(bb), "r"(full) : "memory");
    ++k;
    if (++s == WS) { s = 0; ph ^= 1u; }
  }
}
template <bool PT = false, bool F8 = false, bool NN = false, bool SO = false, bool TS = false>
#else
template <bool PT = false, bool F8 = false, bool FD = false, bool TS = false>
#endif
__device__ __forceinline__ void produce_flat_pd(const Tabs& T, const GemmP P13, const GemmP P2, int lo, int t13, int total,
                                             int* ctr, int* rdy, uint8_t* ring, uint32_t bars, volatile int* meta,
                                             const CUtensorMap* tm13, const CUtensorMap* tm2, const CUtensorMap* tm13h,
#if MOE_W_MODULE
                                             const CUtensorMap* tm2h, int b8, bool ng = false, bool stat = false, int t2s = 1 << 30) {
#else
                                             const CUtensorMap* tm2h, int b8, bool ng = false,
                                             const short* tbs = nullptr, const char* xgf = nullptr, const int* gd = nullptr, int nl = 0, int t2s = 1 << 30) {
#endif
  int k = 0, s = 0;
#if MOE_W_MODULE
  bool first = stat;
#endif
  uint32_t ph = 0;
  const uint32_t ring0 = (uint32_t)__cvta_generic_to_shared(ring);
#if MOE_W_MODULE
  const int* rt_ = ctr - (RT_PL + MAXPL);
  const char* xgt = PT ? reinterpret_cast<const char*>(*reinterpret_cast<const unsigned long long*>(rt_ + RT_XGP)) : nullptr;
#else
  const int* rt_ = ctr - (RT_PL + MAXPL);
  const char* xgt = FD ? xgf : PT ? reinterpret_cast<const char*>(*reinterpret_cast<const unsigned long long*>(rt_ + RT_XGP)) : nullptr;
  const int* gdw = FD ? gd : nullptr;
#endif
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  while (true) {
    if (k >= WS) mbar_wait(bars + 8 * (WS + s), ph ^ 1u);
#if MOE_W_MODULE
    const int it = first ? (int)blockIdx.x : (stat ? (int)gridDim.x : 0) + atomicAdd(ctr, 1);
    first = false;
#else
    const int it = atomicAdd(ctr, 1);
#endif
    if (it >= total) {
#if !MOE_W_MODULE
      if (gdw) {
    spin_ge(gd, nl);
    asm volatile("fence.proxy.async.global;" ::: "memory");
      }
#endif
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      meta[s] = -1;
      mbar_arrive(bars + 8 * s);
      return;
    }
    const bool gated = it < t13;
    const uint4* pc = gated ? P13.codes : P2.codes;
    const bool xs = PT && !F8 && ng;
    const int pntb = xs ? (gated ? 64 : 32) : (gated ? P13.ntb : P2.ntb);
#if MOE_W_MODULE
    int e, pass, tb, quarter = -1;
    const int i2 = (TS && !gated) ? tail_item<4>(it - t13, t2s, quarter) : it - t13;
#else
    int e, pass, tb, qq = -1;
#endif
    if (xs) {
      if (gated) decode2s<6>(T, it, e, pass, tb);
#if MOE_W_MODULE
      else decode2s<5>(T, i2, e, pass, tb);
    } else decode2(T, gated ? it : i2, pntb, e, pass, tb);
#else
      else decode2s<5>(T, TS ? tail_item<2>(it - t13, t2s, qq) : it - t13, e, pass, tb);
    } else decode2(T, gated ? it : TS ? tail_item<2>(it - t13, t2s, qq) : it - t13, pntb, e, pass, tb);
#endif
    const int po = T.po[pass], pn = T.pn[pass], nb = (pn + 15) >> 4;
    const bool h8 = b8 && (gated ? P13.n8 : P2.n8) && pn <= 8;
    const CUtensorMap* tmap = gated ? (h8 ? tm13h : tm13) : (h8 ? tm2h : tm2);
    const bool l8 = !PT && ng && nb >= 2 && pn - 16 * (nb - 1) <= 8;
    const CUtensorMap* tmapl = gated ? tm13h : tm2h;
#if MOE_W_MODULE
    const uint8_t* pb = reinterpret_cast<const uint8_t*>(pc) + (((size_t)(lo + e) * pntb + tb) * WKC >> 1) * (size_t)(SO ? BLOBSO : BLOB);
#else
    const uint8_t* pb = reinterpret_cast<const uint8_t*>(pc) + (((size_t)(lo + e) * pntb + tb) * WKC >> 1) * (size_t)BLOB;
#endif
    const uint8_t* sb = F8 ? reinterpret_cast<const uint8_t*>(gated ? P13.scales : P2.scales) + ((size_t)(lo + e) * pntb + tb) * WKC * 1024
                           : nullptr;
#if MOE_W_MODULE
    const int T_rb = PT ? rt_[RT_TB + pass] : 0;
    const char* xbi = PT ? (gated ? xgt : reinterpret_cast<const char*>(P13.out)) + (size_t)4 * T_rb * 2048 : nullptr;
#else
    const char* xbi = PT ? (gated ? xgt : reinterpret_cast<const char*>(P13.out)) + (size_t)4 * (FD ? (int)tbs[pass] : rt_[RT_TB + pass]) * 2048 : nullptr;
    if (gdw && !gated) {
    spin_ge(gd, nl);
    asm volatile("fence.proxy.async.global;" ::: "memory");
      gdw = nullptr;
    }
#endif
    if (!gated) {
#if MOE_W_MODULE
      const int need = (xs ? 64 : P13.ntb) * T.np[e];
#else
      const int need = (xs ? 64 : P13.ntb) * T.np[e] + (TS && qq >= 0 ? pn : 0);
#endif
      spin_ge(rdy + e, need);
      asm volatile("fence.proxy.async.global;" ::: "memory");
    }
#if MOE_W_MODULE
#define PI(BIG_, NB_, H8_, L8_) produce_item<BIG_, NB_, H8_, L8_, PT, F8, SO>(it, k, s, ph, pb, sb, po, tmap, tmapl, xbi, bars, ring0, meta, pol, quarter)
#else
#define PI(BIG_, NB_, H8_, L8_) produce_item<BIG_, NB_, H8_, L8_, PT, F8, TS>(it, k, s, ph, pb, sb, po, tmap, tmapl, xbi, bars, ring0, meta, pol, gdw, nl, qq)
#endif
    switch (nb) {
#if MOE_W_MODULE
      case 1:
        if constexpr (PT && SO) {
          if (h8 && (gated ? P13.ms : P2.ms)) {
            produce_item<true, 1, true, false, PT, F8, SO, true>(it, k, s, ph, pb, sb, 4 * T_rb, tmap, tmapl, xbi, bars, ring0, meta, pol, quarter);
            break;
          }
        }
        if (h8) PI(true, 1, true, false); else PI(true, 1, false, false); break;
#else
      case 1: if (h8) PI(true, 1, true, false); else PI(true, 1, false, false); break;
#endif
      case 2: if (l8) PI(true, 2, false, true); else PI(true, 2, false, false); break;
      case 3: if (l8) PI(false, 3, false, true); else PI(false, 3, false, false); break;
#if MOE_W_MODULE
      default:
        if constexpr (NN) {
          if (nb > 4) { produce_item_hot<PT, SO>(it, k, s, ph, pb, nb, (pn + 7) & ~7, xbi, bars, ring0, meta, pol); break; }
        }
        if (l8) PI(false, 4, false, true); else PI(false, 4, false, false); break;
#else
      default: if (l8) PI(false, 4, false, true); else PI(false, 4, false, false); break;
#endif
    }
#undef PI
#if !MOE_W_MODULE
    gdw = nullptr;
#endif
  }
}
#if MOE_W_MODULE
template <bool GATED, bool CS, class RP, bool NG = false, bool PTS = false, bool NNI = false, bool SO = false, bool NN2 = false, bool QUARTER = false, bool UR = false>
#else
template <bool GATED, bool CS, class RP, bool NG = false, bool PTS = false, int SPL = 0>
#endif
__device__ __forceinline__ void consume_dispatch(RP& k, uint8_t* ring, uint32_t ring_s, uint32_t bars, const int* rt,
#if MOE_W_MODULE
                                                 const GemmP P, int lo, int e, int tb, int po, int pn, int ptb = 0, int quarter = 0,
                                                 float* partial = nullptr) {
#else
                                                 const GemmP P, int lo, int e, int tb, int po, int pn, int ptb = 0, int qq = -1) {
#endif
  if constexpr (NG && RIDERS) asm volatile("" : "+r"(ring_s));
  switch ((pn + 15) >> 4) {
    case 1:
#if MOE_W_MODULE
      if (P.n8 && pn <= 8 && P.ms) consume_item<GATED, 1, true, RP, CS, true, 0, PTS, (NG || SO) && RIDERS, SO, true, false, false, QUARTER, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, quarter, partial);
      else if (P.n8 && pn <= 8) consume_item<GATED, 1, true, RP, CS, false, 0, PTS, (NG || SO) && RIDERS, SO, true, false, false, QUARTER, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, quarter, partial);
      else consume_item<GATED, 1, false, RP, CS, false, 0, PTS, (NG || SO) && RIDERS, SO, true, false, false, QUARTER, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, quarter, partial);
#else
      if (P.n8 && pn <= 8 && P.ms) consume_item<GATED, 1, true, RP, CS, true, 0, PTS, NG && RIDERS, true, SPL>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, qq);
      else if (P.n8 && pn <= 8) consume_item<GATED, 1, true, RP, CS, false, 0, PTS, NG && RIDERS, true, SPL>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, qq);
      else consume_item<GATED, 1, false, RP, CS, false, 0, PTS, NG && RIDERS, true, SPL>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, qq);
#endif
      break;
    case 2:
#if MOE_W_MODULE
      if (NG && pn <= 24) consume_item<GATED, 2, false, RP, CS, false, 24, PTS, (NG || SO) && RIDERS, SO, true, false, false, QUARTER, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, quarter, partial);
      else consume_item<GATED, 2, false, RP, CS, false, 0, PTS, (NG || SO) && RIDERS, SO, true, false, false, QUARTER, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, quarter, partial);
#else
      if (NG && pn <= 24) consume_item<GATED, 2, false, RP, CS, false, 24, PTS, NG && RIDERS, true, SPL>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, qq);
      else consume_item<GATED, 2, false, RP, CS, false, 0, PTS, NG && RIDERS, true, SPL>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, qq);
#endif
      break;
    case 3:
#if MOE_W_MODULE
      if (NG && pn <= 40) consume_item<GATED, 3, false, RP, CS, false, 40, PTS, (NG || SO) && RIDERS, SO, false, false, false, QUARTER, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, quarter, partial);
      else consume_item<GATED, 3, false, RP, CS, false, 0, PTS, (NG || SO) && RIDERS, SO, false, false, false, QUARTER, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, quarter, partial);
#else
      if (NG && pn <= 40) consume_item<GATED, 3, false, RP, CS, false, 40, PTS, NG && RIDERS, false, SPL>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, qq);
      else consume_item<GATED, 3, false, RP, CS, false, 0, PTS, NG && RIDERS, false, SPL>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, qq);
#endif
      break;
    default:
#if MOE_W_MODULE
      if constexpr (NNI && !QUARTER) {
        if (pn > 64) {
          if constexpr (NN2) {
            if (pn > 80) consume_item<GATED, 7, false, RP, CS, false, 104, PTS, true, SO, false, true, true, false, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb);
            else consume_item<GATED, 5, false, RP, CS, false, 80, PTS, true, SO, false, true, false, false, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb);
          } else if (pn > 96) consume_item<GATED, 7, false, RP, CS, false, 104, PTS, true, SO, false, true, false, false, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb);
          else if (pn > 88) consume_item<GATED, 6, false, RP, CS, false, 96, PTS, true, SO, false, true, false, false, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb);
          else if (pn > 80) consume_item<GATED, 6, false, RP, CS, false, 88, PTS, true, SO, false, true, false, false, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb);
          else if (pn > 72) consume_item<GATED, 5, false, RP, CS, false, 80, PTS, true, SO, false, true, false, false, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb);
          else consume_item<GATED, 5, false, RP, CS, false, 72, PTS, true, SO, false, true, false, false, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb);
          break;
        }
      }
      if (NG && pn <= 56) consume_item<GATED, 4, false, RP, CS, false, 56, PTS, (NG || SO) && RIDERS, SO, false, false, false, QUARTER, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, quarter, partial);
      else consume_item<GATED, 4, false, RP, CS, false, 0, PTS, (NG || SO) && RIDERS, SO, false, false, false, QUARTER, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, quarter, partial);
#else
      if (NG && pn <= 56) consume_item<GATED, 4, false, RP, CS, false, 56, PTS, NG && RIDERS, false, SPL>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, qq);
      else consume_item<GATED, 4, false, RP, CS, false, 0, PTS, NG && RIDERS, false, SPL>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, qq);
#endif
      break;
  }
}
#if MOE_W_MODULE
template <bool CS_ = false, bool RC_ = false, bool NG_ = false, bool PT_ = false, bool PD_ = false, bool F8_ = false,
          bool RF_ = false, bool AQ_ = false, bool SO_ = false, bool TS_ = false, bool NN_ = false>
__global__ void __launch_bounds__(SO_ ? 288 : 320, 2)
#else
struct FoldP { const int* ids; const int* lo_ptr; const uint4* x; uint4* xg; int* cb; int P, nloc;
               const __nv_bfloat16* pw; float peps; };
constexpr int FD_MAXP = 256, FD_GC = 34, FD_GD = 35, FD_EX = 36, FD_CB = 37;
__device__ __forceinline__ int* fd_pl() { __shared__ int a[FD_MAXP]; return a; }
__device__ __forceinline__ short* fd_tb() { __shared__ short a[MAXPW]; return a; }
__device__ __noinline__ void fd_gather(const uint4* __restrict__ x, uint4* __restrict__ xg, int* cb, const int* pf, const short* eq,
                                       const int* bs, const int* tt, int nl, int* gq) {
  const int tid = threadIdx.x;
  const int* const pl = fd_pl();
  const short* const tbs = fd_tb();
  while (true) {
    if (tid == 0) *gq = atomicAdd(cb + FD_GC, 1);
    __syncthreads();
    const int q = *gq;
    if (q >= nl) break;
    const int rp = pl[q], ee = eq[q], r = q - bs[ee], qq = r >> 6, ri = r & 63;
    const int nbp = (min(NMAX, tt[ee] - qq * NMAX) + 15) >> 4, tb = tbs[pf[ee] + qq];
    for (int u = tid; u < KD / 8; u += 320) {
      const int j = u >> 3, c = u & 7;
      xg[((size_t)4 * tb + (size_t)j * nbp + (ri >> 4)) * 128 + (ri & 15) * 8 + (c ^ (ri & 7))] = x[(size_t)(rp >> 3) * (KD / 8) + u];
    }
    __syncthreads();
    if (tid == 0) { __threadfence(); atomicAdd(cb + FD_GD, 1); }
  }
}
__device__ __noinline__ void fd_gather_pn(const uint4* __restrict__ x, uint4* __restrict__ xg, int* cb, const int* pf, const short* eq,
                                          const int* bs, const int* tt, int nl, int* gq, const uint4* __restrict__ pw, float peps,
                                          float* red) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int* const pl = fd_pl();
  const short* const tbs = fd_tb();
  while (true) {
    if (tid == 0) *gq = atomicAdd(cb + FD_GC, 1);
    __syncthreads();
    const int q = *gq;
    if (q >= nl) break;
    const int rp = pl[q], ee = eq[q], r = q - bs[ee], qq = r >> 6, ri = r & 63;
    const int nbp = (min(NMAX, tt[ee] - qq * NMAX) + 15) >> 4, tb = tbs[pf[ee] + qq];
    const uint4* const xr = x + (size_t)(rp >> 3) * (KD / 8);
    if (tid < 128) {
      const uint2* const xv = reinterpret_cast<const uint2*>(xr);
      uint2 v[KD / 512];
#pragma unroll
      for (int k = 0; k < KD / 512; ++k) v[k] = xv[k * 128 + tid];
      float acc = 0.f;
#pragma unroll
      for (int k = 0; k < KD / 512; ++k) {
        const float x0 = __uint_as_float(v[k].x << 16), x1 = __uint_as_float(v[k].x & 0xffff0000u);
        const float x2 = __uint_as_float(v[k].y << 16), x3 = __uint_as_float(v[k].y & 0xffff0000u);
        acc = fmaf(x0, x0, acc);
        acc = fmaf(x1, x1, acc);
        acc = fmaf(x2, x2, acc);
        acc = fmaf(x3, x3, acc);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(~0u, acc, o);
      if (lane == 0) red[tid >> 5] = acc;
    }
    __syncthreads();
    const float total = (red[0] + red[2]) + (red[1] + red[3]);
    const float rstd = rsqrtf(total * (1.f / KD) + peps);
    for (int u = tid; u < KD / 8; u += 320) {
      const int j = u >> 3, c = u & 7;
      const uint4 a = xr[u], b = pw[u];
      const uint32_t xa[4] = {a.x, a.y, a.z, a.w}, wb[4] = {b.x, b.y, b.z, b.w};
      uint32_t o[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 h = __floats2bfloat162_rn(
            __fmul_rn(__uint_as_float(wb[i] << 16), __fmul_rn(rstd, __uint_as_float(xa[i] << 16))),
            __fmul_rn(__uint_as_float(wb[i] & 0xffff0000u), __fmul_rn(rstd, __uint_as_float(xa[i] & 0xffff0000u))));
        o[i] = *reinterpret_cast<const uint32_t*>(&h);
      }
      xg[((size_t)4 * tb + (size_t)j * nbp + (ri >> 4)) * 128 + (ri & 15) * 8 + (c ^ (ri & 7))] = make_uint4(o[0], o[1], o[2], o[3]);
    }
    __syncthreads();
    if (tid == 0) { __threadfence(); atomicAdd(cb + FD_GD, 1); }
  }
}
template <bool CS_ = false, bool RC_ = false, bool NG_ = false, bool PT_ = false, bool PD_ = false, bool F8_ = false, bool FD_ = false, bool PN_ = false, bool TS_ = false>
__global__ void __launch_bounds__(320, 2)
#endif
wg_flat(const __grid_constant__ CUtensorMap tm13, const __grid_constant__ CUtensorMap tm2, const int* __restrict__ rt,
        int lo, const GemmP P13, const GemmP P2, const __grid_constant__ CUtensorMap tm13h,
#if MOE_W_MODULE
        const __grid_constant__ CUtensorMap tm2h, int b8, const int* __restrict__ ids = nullptr, int P = 0, const int* __restrict__ lo_ptr = nullptr, std::conditional_t<TS_, T1Nl, int> nloc = {}) {
#else
        const __grid_constant__ CUtensorMap tm2h, int b8, const FoldP F) {
#endif
  extern __shared__ uint8_t dyn_raw[];
  __shared__ Tabs T;
  __shared__ __align__(8) uint64_t bar_s[3 * WS];
  __shared__ volatile int meta_s[WS];
  const int tid = threadIdx.x, warp = tid >> 5;
#if MOE_W_MODULE
  constexpr bool NNI = CS_ && RC_ && PT_ && PD_ && !F8_ && ((NG_ && !RF_) || (NN_ && RF_ && SO_));
#endif
  if (tid == 0) { asm volatile("prefetch.tensormap [%0];" ::"l"(&tm13) : "memory");
                  asm volatile("prefetch.tensormap [%0];" ::"l"(&tm2) : "memory");
                  asm volatile("prefetch.tensormap [%0];" ::"l"(&tm13h) : "memory");
                  asm volatile("prefetch.tensormap [%0];" ::"l"(&tm2h) : "memory"); }
  const uint32_t bars = (uint32_t)__cvta_generic_to_shared(bar_s);
  if (tid < WS) { mbar_init(bars + 8 * tid, 1); mbar_init(bars + 8 * (WS + tid), NCW * 32); mbar_init(bars + 8 * (2 * WS + tid), 32);    }
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#if MOE_W_MODULE
  if constexpr (RF_) {
    const int lo_ = lo_ptr ? (AQ_ ? __ldcg(lo_ptr) : *lo_ptr) : lo;
    if (tid < 32) T.pe[tid] = 0;
    __syncthreads();
    for (int p = tid; p < P; p += blockDim.x) {
      const int id = ((AQ_ ? __ldcg(ids + p) : ids[p]) - lo_) & 255;
      if (id < nloc) atomicAdd(&T.pe[id], 1);
#else
  asm volatile("griddepcontrol.wait;" ::: "memory");
  int nlf = 0;
  if constexpr (FD_) {
    static_assert(PT_ && PD_, "the route fold needs the pre-tiled, pre-decoded producer");
    int* const pl_f = fd_pl();
    short* const tb_f = fd_tb();
    __shared__ int nl_f, gq_f;
    short* eq = reinterpret_cast<short*>(dyn_raw);
    int* cw = reinterpret_cast<int*>(dyn_raw + 2 * FD_MAXP);
    int* bs = cw + FD_MAXP;
    int* tt = bs + 32;
    const int lane = tid & 31;
    int e = -1;
    unsigned m = 0;
    if (warp < FD_MAXP / 32) {
      const int lo2 = F.lo_ptr ? *F.lo_ptr : lo;
      if (tid < F.P) {
        const int id = (F.ids[tid] - lo2) & 255;
        e = id < F.nloc ? id : -1;
      }
      m = __match_any_sync(~0u, e);
      cw[tid] = 0;
      __syncwarp();
      if (e >= 0 && lane == __ffs(m) - 1) cw[warp * 32 + e] = __popc(m);
#endif
    }
    __syncthreads();
#if MOE_W_MODULE
    if (tid < 32) {
      const int v = T.pe[tid], cs = (NNI && v > NMAX) ? NN_MAX : NMAX, np = (v + cs - 1) / cs;
      int sv = v, s2 = np;
#else
    if (warp == 0) {
      int s = 0;
      for (int w = 0; w < FD_MAXP / 32; ++w) { const int v = cw[w * 32 + lane]; cw[w * 32 + lane] = s; s += v; }
      const int np = (s + NMAX - 1) / NMAX;
      int sb = 0;
      for (int q = 0; q < np; ++q) sb += (min(NMAX, s - q * NMAX) + 15) >> 4;
      int c0 = s, c1 = np, c2 = sb;
#endif
      for (int o = 1; o < 32; o <<= 1) {
#if MOE_W_MODULE
        const int u = __shfl_up_sync(~0u, sv, o), u2 = __shfl_up_sync(~0u, s2, o);
        if (tid >= o) { sv += u; s2 += u2; }
#else
        const int u0 = __shfl_up_sync(~0u, c0, o), u1 = __shfl_up_sync(~0u, c1, o), u2 = __shfl_up_sync(~0u, c2, o);
        if (lane >= o) { c0 += u0; c1 += u1; c2 += u2; }
#endif
      }
#if MOE_W_MODULE
      const int base = sv - v, pf = s2 - np;
      T.pf[tid] = pf; T.np[tid] = np;
      if (tid == 31) T.npass = s2;
      for (int q = 0; q < np; ++q) { T.po[pf + q] = base + q * cs; T.pn[pf + q] = min(cs, v - q * cs); }
#else
      const int pf = c1 - np;
      int b = c2 - sb;
      bs[lane] = c0 - s;
      tt[lane] = s;
      T.pf[lane] = pf;
      T.np[lane] = np;
      if (lane == 31) { T.npass = c1; nl_f = c0; }
      for (int q = 0; q < np; ++q) {
        const int pn = min(NMAX, s - q * NMAX);
        T.po[pf + q] = c0 - s + q * NMAX;
        T.pn[pf + q] = pn;
        tb_f[pf + q] = (short)(16 * b);
        b += (pn + 15) >> 4;
      }
#endif
    }
    __syncthreads();
#if !MOE_W_MODULE
    if (e >= 0) {
      const int q = bs[e] + cw[warp * 32 + e] + __popc(m & ((1u << lane) - 1));
      pl_f[q] = tid;
      eq[q] = (short)e;
    }
    __syncthreads();
    nlf = nl_f;
    if constexpr (PN_)
      fd_gather_pn(F.x, F.xg, F.cb, T.pf, eq, bs, tt, nlf, &gq_f, reinterpret_cast<const uint4*>(F.pw), F.peps,
                   reinterpret_cast<float*>(dyn_raw + 2048));
    else fd_gather(F.x, F.xg, F.cb, T.pf, eq, bs, tt, nlf, &gq_f);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
  } else {
#if MOE_W_MODULE
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    if (tid < 32) { T.pf[tid] = rt[RT_PF + tid]; T.np[tid] = rt[RT_NPE + tid]; }
    if (tid == 0) T.npass = rt[RT_NP];
    if (tid < MAXPW) { T.po[tid] = rt[RT_PO + tid]; T.pn[tid] = rt[RT_PN + tid]; }
#if MOE_W_MODULE
    __syncthreads();
#endif
  }
#if !MOE_W_MODULE
  __syncthreads();
#endif
  if (tid < 32) {
    for (int q = 0; q < T.np[tid]; ++q) T.pe[T.pf[tid] + q] = tid;
  } else if (tid < 64) {
    const int lane = tid & 31;
    int c = 0;
#if MOE_W_MODULE
    for (int b = NNI ? 7 : 4; b >= 1; --b)
#else
    for (int b = 4; b >= 1; --b)
#endif
      for (int p0 = 0; p0 < T.npass; p0 += 32) {
        const int p = p0 + lane;
        const bool hit = p < T.npass && ((T.pn[p] + 15) >> 4) == b;
        const unsigned m = __ballot_sync(~0u, hit);
        if (hit) T.ord[c + __popc(m & ((1u << lane) - 1))] = p;
        c += __popc(m);
      }
  }
  __syncthreads();
  const uint32_t raw_s = (uint32_t)__cvta_generic_to_shared(dyn_raw);
  const uint32_t ring_s = (raw_s + 1023u) & ~1023u;
  uint8_t* ring = dyn_raw + (ring_s - raw_s);
  constexpr bool XSW = NG_ && PT_ && PD_ && !F8_;
#if MOE_W_MODULE
  constexpr bool XSC = XSW || SO_;
  const int n2b = XSC ? 32 : P2.ntb;
#else
  const int n2b = XSW ? 32 : P2.ntb;
#endif
#if MOE_W_MODULE
  int spe = 0;
  if constexpr (TS_) spe = tail_experts<true>(T, TAIL_SPLIT_EXPERTS);
  const int t2s = (T.npass - spe) * n2b;
  const int t13 = T.npass * (XSC ? 64 : P13.ntb), total = t13 + T.npass * n2b + 3 * spe * n2b;
  int* rdy = const_cast<int*>(rt) + RT_PL + MAXPL + 2;
  if constexpr (RF_) asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (TS_) {
    if (blockIdx.x == 0 && tid == 0) {
      nloc.smap[0] = spe;
      for (int i = 0; i < TAIL_SPLIT_EXPERTS; ++i) nloc.smap[1 + i] = i < spe ? T.pe[T.ord[T.npass - 1 - i]] : -1;
    }
  }
#else
  int spe = 0;
  if constexpr (TS_) spe = tail_experts<false>(T, TAIL_SPLIT_EXPERTS);
  const int t2s = (T.npass - spe) * n2b;
  const int t13 = T.npass * (XSW ? 64 : P13.ntb), total = t13 + T.npass * n2b + spe * n2b;
  int* const ctr = FD_ ? F.cb : const_cast<int*>(rt) + RT_PL + MAXPL;
  int* rdy = ctr + 2;
  if constexpr (TS_) {
    int zb = blockIdx.x, ze = -1;
    for (int q = T.npass - spe; q < T.npass && ze < 0; ++q) {
      const int pa = T.ord[q], zn = T.pn[pa];
      if (zb >= zn) { zb -= zn; continue; }
      ze = T.pe[pa];
      if (tid < NCW * 32) {
        uint4* z = reinterpret_cast<uint4*>(reinterpret_cast<float*>(P2.out) + (size_t)fd_pl()[T.po[pa] + zb] * KD + tid * 16);
        z[0] = z[1] = z[2] = z[3] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (ze >= 0) {
      __syncthreads();
      if (tid == 0) { __threadfence(); atomicAdd(rdy + ze, 1); }
    }
  }
#endif
  if (warp == NCW) {
    uint32_t laneid;
    asm("mov.u32 %0, %%laneid;" : "=r"(laneid));
#if MOE_W_MODULE
    if (laneid == 0)
      if constexpr (PD_) produce_flat_pd<PT_, F8_, NNI, SO_, TS_>(T, P13, P2, lo, t13, total, const_cast<int*>(rt) + RT_PL + MAXPL, rdy, ring, bars, meta_s, &tm13, &tm2, &tm13h, &tm2h, b8, NG_, RF_, t2s);
      else produce_flat<PT_>(T, P13, P2, lo, t13, total, const_cast<int*>(rt) + RT_PL + MAXPL, rdy, ring, bars, meta_s, &tm13, &tm2, &tm13h, &tm2h, b8, NG_);
#else
    if (laneid == 0) {
      if constexpr (PD_) produce_flat_pd<PT_, F8_, FD_, TS_>(T, P13, P2, lo, t13, total, ctr, rdy, ring, bars, meta_s, &tm13, &tm2, &tm13h, &tm2h, b8, NG_,
                                                  fd_tb(), reinterpret_cast<const char*>(F.xg), F.cb + FD_GD, nlf, t2s);
      else produce_flat<PT_>(T, P13, P2, lo, t13, total, ctr, rdy, ring, bars, meta_s, &tm13, &tm2, &tm13h, &tm2h, b8, NG_);
      if constexpr (FD_) {
        if (atomicAdd(F.cb + FD_EX, 1) == (int)gridDim.x - 1)
          for (int i = 0; i < FD_CB; ++i) F.cb[i] = 0;
      }
    }
#endif
    return;
  }
#if MOE_W_MODULE
  if (!SO_ && warp == NCW + 1) {
#else
  if (warp == NCW + 1) {
#endif
    static_assert(!PD_ || CS_, "the 4-word prep loop writes the chunk-scaled order");
#if MOE_W_MODULE
    if constexpr (PD_ && !F8_) prep_loop4<NNI>(ring, bars, meta_s, 0x7E007E00u | ((uint32_t)b8 >> 3));
#else
    if constexpr (PD_ && !F8_) prep_loop4(ring, bars, meta_s, 0x7E007E00u | ((uint32_t)b8 >> 3));
#endif
    else { for (int q = 0; prep_scales<CS_>(ring, bars, q, meta_s); ++q) {} }
    return;
  }
  RingPos<RC_> k{0, 0, 0u};
  while (true) {
    const int s = k.s();
#if MOE_W_MODULE
    mbar_wait(bars + 8 * ((SO_ ? 0 : 2 * WS) + s), k.ph());
    const int it = NNI ? (meta_s[s] & ~NN_HOTB) : meta_s[s];
#else
    mbar_wait(bars + 8 * (2 * WS + s), k.ph());
    const int it = meta_s[s];
#endif
    if (it < 0) return;
    int e, pass, tb;
    if (it < t13) {
#if MOE_W_MODULE
      if constexpr (XSC) decode2s<6>(T, it, e, pass, tb); else decode2(T, it, P13.ntb, e, pass, tb);
      consume_dispatch<true, CS_, RingPos<RC_>, NG_, PT_, NNI, SO_, NN_, false, TS_>(k, ring, ring_s, bars, rt, P13, lo, e, tb, T.po[pass], T.pn[pass],
                                                         PT_ ? 4 * rt[RT_TB + pass] : 0);
#else
      if constexpr (XSW) decode2s<6>(T, it, e, pass, tb); else decode2(T, it, P13.ntb, e, pass, tb);
      consume_dispatch<true, CS_, RingPos<RC_>, NG_, PT_>(k, ring, ring_s, bars, FD_ ? fd_pl() - RT_PL : rt, P13, lo, e, tb, T.po[pass], T.pn[pass],
                                                         PT_ ? 4 * (FD_ ? (int)fd_tb()[pass] : rt[RT_TB + pass]) : 0);
#endif
      asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
#if MOE_W_MODULE
      if (tid == 0) { __threadfence(); atomicAdd(rdy + e, 1); }
#else
      if (tid == 0) {
        __threadfence();
        if constexpr (TS_) atomicAdd(rdy + (unsigned)e, 1);
        else atomicAdd(rdy + e, 1);
      }
#endif
    } else {
#if MOE_W_MODULE
      int quarter = -1;
      const int i2 = TS_ ? tail_item<4>(it - t13, t2s, quarter) : it - t13;
      if constexpr (XSC) decode2s<5>(T, i2, e, pass, tb); else decode2(T, i2, P2.ntb, e, pass, tb);
      if constexpr (TS_) {
        if (quarter >= 0) {
          consume_dispatch<false, CS_, RingPos<RC_>, NG_, false, NNI, SO_, NN_, true, TS_>(k, ring, ring_s, bars, rt, P2, lo, e, tb, T.po[pass], T.pn[pass],
                                                                                                    0, quarter, nloc.sb);
          continue;
        }
      }
      consume_dispatch<false, CS_, RingPos<RC_>, NG_, false, NNI, SO_, NN_, false, TS_>(k, ring, ring_s, bars, rt, P2, lo, e, tb, T.po[pass], T.pn[pass]);
#else
      if constexpr (TS_) {
        int qq = -1;
        const int i2 = tail_item<2>(it - t13, t2s, qq);
        if constexpr (XSW) decode2s<5>(T, i2, e, pass, tb); else decode2(T, i2, P2.ntb, e, pass, tb);
        consume_dispatch<false, CS_, RingPos<RC_>, NG_, false, 1>(k, ring, ring_s, bars, FD_ ? fd_pl() - RT_PL : rt, P2, lo, e, tb, T.po[pass], T.pn[pass], 0,
                                                                 __shfl_sync(~0u, qq, 0));
      } else {
      if constexpr (XSW) decode2s<5>(T, it - t13, e, pass, tb); else decode2(T, it - t13, P2.ntb, e, pass, tb);
      consume_dispatch<false, CS_, RingPos<RC_>, NG_>(k, ring, ring_s, bars, FD_ ? fd_pl() - RT_PL : rt, P2, lo, e, tb, T.po[pass], T.pn[pass]);
      }
#endif
    }
  }
}
#if MOE_W_MODULE
void route_gather(torch::Tensor ids, int64_t lo, torch::Tensor lo_t, int64_t nloc, torch::Tensor rt, torch::Tensor x, torch::Tensor xg, int64_t grid,
                  int64_t pt) {
  const int* lp = lo_t.numel() ? lo_t.data_ptr<int>() : nullptr;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(1024);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  const int* ip = ids.data_ptr<int>();
  int* rp = rt.data_ptr<int>();
  const uint4* xp = (const uint4*)x.data_ptr();
  uint4* gp = (uint4*)xg.data_ptr();
  auto launch_k = [&](auto k) { return cudaLaunchKernelEx(&cfg, k, ip, (int)ids.numel(), (int)lo, lp, (int)nloc, rp, xp, gp); };
  if (pt) {
    auto launch_ks = [&](auto k) { return cudaLaunchKernelEx(&cfg, k, ip, (int)lo, lp, (int)nloc, rp, xp, gp, nullptr, 0, nullptr, 0.0f); };
    const int64_t rks_p = ids.numel();
    if ((pt & 8) && nloc <= 32 && (rks_p == 1024 || rks_p == 2048) && x.numel() == rks_p / 8 * KD && ((uintptr_t)ip & 15) == 0) {
      cfg.gridDim = dim3(128);
      cfg.blockDim = dim3(512);
      if (rks_p == 1024 && (pt & 16) && (pt & 64)) launch_ks(route_ks<128, true, false, 128, true, true>);
      else if (rks_p == 1024 && (pt & 16)) launch_ks(route_ks<128, true, false, 128, true>);
      else if (rks_p == 1024) launch_ks((pt & 2) ? route_ks<128, true> : route_ks<128, false>);
      else launch_ks((pt & 2) ? route_ks<256, true> : route_ks<256, false>);
    } else if (pt & 2) launch_k(route_k<true, true>);
    else if (pt & 4) launch_k(route_k<true, false, true>);
    else launch_k(route_k<true>);
  } else {
    launch_k(route_k<false>);
  }
}
#endif
#if MOE_W_MODULE
static CUtensorMap make_tmap_pt(torch::Tensor& src) {
  static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q);
  }
  CUtensorMap m;
  const size_t nb = (size_t)src.numel() * src.element_size();
  cuuint64_t dims[2] = {256, (cuuint64_t)(nb / 2048)};
  cuuint64_t strides[1] = {2048};
  cuuint32_t box[2] = {256, 4}, es[2] = {1, 1};
  enc(&m, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, src.data_ptr(), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return m;
}
#endif
static CUtensorMap make_tmap(torch::Tensor& src, cuuint32_t rows = 16) {
  static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q);
  }
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)KD, (cuuint64_t)src.size(0)};
  cuuint64_t strides[1] = {(cuuint64_t)KD * 2};
  cuuint32_t box[2] = {64, rows}, es[2] = {1, 1};
  enc(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, src.data_ptr(), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return m;
}
#if MOE_W_MODULE
void wgf(torch::Tensor xg, torch::Tensor inter, torch::Tensor y, torch::Tensor rt, int64_t lo, torch::Tensor c13, torch::Tensor s13,
         torch::Tensor g13, torch::Tensor c2, torch::Tensor s2, torch::Tensor g2, int64_t grid, int64_t n8, int64_t stk) {
  const int smem = WS * SLOT + 1024;
  static bool init = false;
  static int max_grid = 0;
  if (!init) {
    auto set_smem = [&](auto... k) { (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem), ...); };
    set_smem(wg_flat<true, true>, wg_flat<true, true, false, false, true>);
    int dev = 0, sms = 0, occ = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, wg_flat<true, true>, 320, smem);
    max_grid = occ * sms;
    init = true;
  }
  if (grid > max_grid) grid = max_grid;
  const CUtensorMap tm13 = make_tmap(xg), tm2 = make_tmap(inter), tm13h = make_tmap(xg, 8), tm2h = make_tmap(inter, 8);
  const GemmP P13 = {(const uint4*)c13.data_ptr(), (const uint4*)s13.data_ptr(), g13.data_ptr<float>(),
                     (__nv_bfloat16*)inter.data_ptr(), (int)c13.size(1), (int)(n8 & 1), (int)((n8 >> 1) & 1)};
  const GemmP P2 = {(const uint4*)c2.data_ptr(), (const uint4*)s2.data_ptr(), g2.data_ptr<float>(), (__nv_bfloat16*)y.data_ptr(), (int)c2.size(1), (int)(n8 & 1), (int)((n8 >> 1) & 1)};
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(320);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  const int* rtp = (const int*)rt.data_ptr<int>();
  const int b8i = (int)(stk & 4);
  cudaLaunchKernelEx(&cfg, wg_flat<true, true, false, false, true>, tm13, tm2, rtp, (int)lo, P13, P2, tm13h, tm2h, b8i, nullptr, 0, nullptr, 0);
}
#endif
#if !MOE_W_MODULE
void wgff(torch::Tensor xg, torch::Tensor inter, torch::Tensor y, torch::Tensor cb, int64_t lo, torch::Tensor c13, torch::Tensor s13,
          torch::Tensor g13, torch::Tensor c2, torch::Tensor s2, torch::Tensor g2, int64_t grid, int64_t n8, int64_t stk,
          torch::Tensor ids, torch::Tensor lo_t, torch::Tensor x) {
  const int smem = WS * SLOT + 1024;
  static int max_grid = 0;
  if (!max_grid) {
    cudaFuncSetAttribute(wg_flat<true, true, false, true, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(wg_flat<true, true, true, true, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    int dev = 0, sms = 0, o0 = 0, o1 = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o0, wg_flat<true, true, false, true, true, false, true>, 320, smem);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o1, wg_flat<true, true, true, true, true, false, true>, 320, smem);
    max_grid = (o0 < o1 ? o0 : o1) * sms;
  }
  if (grid > max_grid) grid = max_grid;
  const CUtensorMap tm13 = make_tmap(xg), tm2 = make_tmap(inter), tm13h = make_tmap(xg, 8), tm2h = make_tmap(inter, 8);
  const GemmP P13 = {(const uint4*)c13.data_ptr(), (const uint4*)s13.data_ptr(), g13.data_ptr<float>(), (__nv_bfloat16*)inter.data_ptr(), (int)c13.size(1), (int)(n8 & 1), (int)((n8 >> 1) & 1)};
  const GemmP P2 = {(const uint4*)c2.data_ptr(), (const uint4*)s2.data_ptr(), g2.data_ptr<float>(), (__nv_bfloat16*)y.data_ptr(), (int)c2.size(1), (int)(n8 & 1), (int)((n8 >> 1) & 1)};
  const FoldP F = {ids.data_ptr<int>(), lo_t.numel() ? lo_t.data_ptr<int>() : nullptr, (const uint4*)x.data_ptr(), (uint4*)xg.data_ptr(),
                   cb.data_ptr<int>(), (int)ids.numel(), NE};
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(320);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  const int* rtp = cb.data_ptr<int>();
  const int b8i = (int)(stk & 4);
  auto launch = [&](auto k) {
    cudaLaunchKernelEx(&cfg, k, tm13, tm2, rtp, (int)lo, P13, P2, tm13h, tm2h, b8i, F);
  };
  launch((stk & 8) ? wg_flat<true, true, true, true, true, false, true> : wg_flat<true, true, false, true, true, false, true>);
}
#endif
#if MOE_W_MODULE
void wgfr2(torch::Tensor xg, torch::Tensor inter, torch::Tensor y, torch::Tensor rt, int64_t lo, torch::Tensor c13, torch::Tensor s13,
#else
void wgffn(torch::Tensor xg, torch::Tensor inter, torch::Tensor y, torch::Tensor cb, int64_t lo, torch::Tensor c13, torch::Tensor s13,
#endif
          torch::Tensor g13, torch::Tensor c2, torch::Tensor s2, torch::Tensor g2, int64_t grid, int64_t n8, int64_t stk,
#if MOE_W_MODULE
          torch::Tensor ids, torch::Tensor lo_t, torch::Tensor t1sb, torch::Tensor t1map) {
#else
          torch::Tensor ids, torch::Tensor lo_t, torch::Tensor x, torch::Tensor pw, double peps, int64_t spn) {
#endif
  const int smem = WS * SLOT + 1024;
#if MOE_W_MODULE
  static bool init = false;
  static int max_grid = 0;
  if (!init) {
#else
  static int max_grid = 0, ts_occ = 0;
  if (!max_grid) {
#endif
    cudaFuncSetAttribute(wg_flat<true, true, false, true, true, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
#if MOE_W_MODULE
    int dev = 0, sms = 0, occ = 0;
#else
    cudaFuncSetAttribute(wg_flat<true, true, true, true, true, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    int dev = 0, sms = 0, o0 = 0, o1 = 0;
#endif
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
#if MOE_W_MODULE
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, wg_flat<true, true, false, true, true, false, true, true>, 320, smem);
    max_grid = occ * sms;
    init = true;
#else
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o0, wg_flat<true, true, false, true, true, false, true, true>, 320, smem);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o1, wg_flat<true, true, true, true, true, false, true, true>, 320, smem);
    cudaFuncSetAttribute(wg_flat<true, true, true, true, true, false, true, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ts_occ, wg_flat<true, true, true, true, true, false, true, true, true>, 320, smem);
    max_grid = (o0 < o1 ? o0 : o1) * sms;
#endif
  }
  if (grid > max_grid) grid = max_grid;
  const CUtensorMap tm13 = make_tmap(xg), tm2 = make_tmap(inter);
#if !MOE_W_MODULE
  const CUtensorMap tm13h = make_tmap(xg, 8), tm2h = make_tmap(inter, 8);
#endif
  const GemmP P13 = {(const uint4*)c13.data_ptr(), (const uint4*)s13.data_ptr(), g13.data_ptr<float>(), (__nv_bfloat16*)inter.data_ptr(), (int)c13.size(1), (int)(n8 & 1), (int)((n8 >> 1) & 1)};
  const GemmP P2 = {(const uint4*)c2.data_ptr(), (const uint4*)s2.data_ptr(), g2.data_ptr<float>(), (__nv_bfloat16*)y.data_ptr(), (int)c2.size(1), (int)(n8 & 1), (int)((n8 >> 1) & 1)};
#if !MOE_W_MODULE
  const FoldP F = {ids.data_ptr<int>(), lo_t.numel() ? lo_t.data_ptr<int>() : nullptr, (const uint4*)x.data_ptr(), (uint4*)xg.data_ptr(),
                   cb.data_ptr<int>(), (int)ids.numel(), NE, (const __nv_bfloat16*)pw.data_ptr(), (float)peps};
#endif
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(320);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
#if MOE_W_MODULE
  const int* rtp = (const int*)rt.data_ptr<int>();
  const int* ip = ids.data_ptr<int>();
  const int* lp = lo_t.numel() ? lo_t.data_ptr<int>() : nullptr;
  const int b8i = (int)(stk & 4), Pn = (int)ids.numel(), nloc = 32;
  auto launch = [&](auto k, const CUtensorMap& h13, const CUtensorMap& h2) {
    cudaLaunchKernelEx(&cfg, k, tm13, tm2, rtp, (int)lo, P13, P2, h13, h2, b8i, ip, Pn, lp, nloc);
  };
  static int so_occ = -1;
  if (so_occ < 0) {
    cudaFuncSetAttribute(wg_flat<true, true, false, true, true, false, true, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&so_occ, wg_flat<true, true, false, true, true, false, true, true, true>, 288, smem);
  }
  cfg.blockDim = dim3(288);
  const CUtensorMap tp13 = make_tmap_pt(xg), tp2 = make_tmap_pt(inter);
  if (stk & 16384) {
    auto tail_split = wg_flat<true, true, false, true, true, false, true, true, true, true, true>;
    static bool tail_init = false;
    if (!tail_init) {
      cudaFuncSetAttribute(tail_split, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      tail_init = true;
    }
    const T1Nl tail = {nloc, t1sb.data_ptr<float>(), t1map.data_ptr<int>()};
    cudaLaunchKernelEx(&cfg, tail_split, tm13, tm2, rtp, (int)lo, P13, P2, tp13, tp2, b8i, ip, Pn, lp, tail);
    return;
  }
  launch(wg_flat<true, true, false, true, true, false, true, true, true>, tp13, tp2);
#else
  const int* rtp = cb.data_ptr<int>();
  const int b8i = (int)(stk & 4);
  cudaLaunchKernelEx(&cfg, !(stk & 8) ? wg_flat<true, true, false, true, true, false, true, true>
                                                   : spn && ts_occ >= 2 && grid >= 2 * NMAX ? wg_flat<true, true, true, true, true, false, true, true, true>
                                                   : wg_flat<true, true, true, true, true, false, true, true>,
                                             tm13, tm2, rtp, (int)lo, P13, P2, tm13h, tm2h, b8i, F);
#endif
}
""")
_CU_route_norm_tk = r"""
__device__ __forceinline__ float tk_ex2(float x) { float y; asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float tk_div(float a, float b) { float y; asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }
__device__ __forceinline__ float tk_rsqrt(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float4 tk_ld(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float tk_bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ void tk_ce(unsigned long long& a, unsigned long long& b, float& sa, float& sb) {
  const bool s = b > a;
  const unsigned long long t = a;
  a = s ? b : a;
  b = s ? t : b;
  const float u = sa;
  sa = s ? sb : sa;
  sb = s ? u : sb;
}
template <int TPC = 4>
__global__ void __launch_bounds__(128) route_norm_tk(const float* rp, const float* __restrict__ bias,
                                                     float* __restrict__ wts, int* __restrict__ ids, float mult, float scale,
                                                     float deps, const __nv_bfloat16* __restrict__ W,
                                                     __nv_bfloat16* __restrict__ Y, float eps, int stride, int T, int nrc) {
  static_assert(TPC == 4, "route_norm_tk: one warp per routing token in a 128-thread CTA");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if ((int)blockIdx.x < nrc) {
    const int row = (int)blockIdx.x * TPC + warp;
    const float4 b0 = *reinterpret_cast<const float4*>(bias + 8 * lane);
    const float4 b1 = *reinterpret_cast<const float4*>(bias + 8 * lane + 4);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (row >= T) return;
    const float* r = rp + (size_t)row * stride + 8 * lane;
    const float4 h0 = tk_ld(r), h1 = tk_ld(r + 4), l0 = tk_ld(r + 256), l1 = tk_ld(r + 260);
    const float hv[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
    const float lv[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
    const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    const float nm = -mult, l2e = __int_as_float(0x3FB8AA3B);
    unsigned long long v[8];
    float s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float g = __fadd_rn(hv[j], lv[j]);
      const float e = tk_ex2(__fmul_rn(__fmul_rn(g, nm), l2e));
      s[j] = tk_div(1.0f, __fadd_rn(e, 1.0f));
      unsigned u = __float_as_uint(__fadd_rn(s[j], bv[j]));
      u ^= (unsigned)((int)u >> 31) | 0x80000000u;
      v[j] = ((unsigned long long)u << 32) | (unsigned)(7 - j);
    }
    tk_ce(v[0], v[2], s[0], s[2]); tk_ce(v[1], v[3], s[1], s[3]); tk_ce(v[4], v[6], s[4], s[6]); tk_ce(v[5], v[7], s[5], s[7]);
    tk_ce(v[0], v[4], s[0], s[4]); tk_ce(v[1], v[5], s[1], s[5]); tk_ce(v[2], v[6], s[2], s[6]); tk_ce(v[3], v[7], s[3], s[7]);
    tk_ce(v[0], v[1], s[0], s[1]); tk_ce(v[2], v[3], s[2], s[3]); tk_ce(v[4], v[5], s[4], s[5]); tk_ce(v[6], v[7], s[6], s[7]);
    tk_ce(v[2], v[4], s[2], s[4]); tk_ce(v[3], v[5], s[3], s[5]);
    tk_ce(v[1], v[4], s[1], s[4]); tk_ce(v[3], v[6], s[3], s[6]);
    tk_ce(v[1], v[2], s[1], s[2]); tk_ce(v[3], v[4], s[3], s[4]); tk_ce(v[5], v[6], s[5], s[6]);
    float sr[8];
    int ir[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const unsigned hk = (unsigned)(v[0] >> 32);
      const unsigned mx = __reduce_max_sync(~0u, hk);
      const int wl = __ffs(__ballot_sync(~0u, hk == mx)) - 1;
      ir[q] = __shfl_sync(~0u, 8 * lane + 7 - (int)(unsigned)v[0], wl);
      sr[q] = __shfl_sync(~0u, s[0], wl);
      const bool w = lane == wl;
#pragma unroll
      for (int k = 0; k < 7 - q; ++k) {
        v[k] = w ? v[k + 1] : v[k];
        s[k] = w ? s[k + 1] : s[k];
      }
    }
    float ss = sr[0];
#pragma unroll
    for (int q = 1; q < 8; ++q) ss = __fadd_rn(ss, sr[q]);
    const float inv = tk_div(scale, __fadd_rn(deps, ss));
    float sv = sr[0];
    int iv = ir[0];
#pragma unroll
    for (int q = 1; q < 8; ++q) {
      sv = lane == q ? sr[q] : sv;
      iv = lane == q ? ir[q] : iv;
    }
    if (lane < 8) {
      ids[(size_t)row * 8 + lane] = iv;
      wts[(size_t)row * 8 + lane] = __fmul_rn(sv, inv);
    }
    return;
  }
  __shared__ float red[4];
  const int row = (int)blockIdx.x - nrc;
  uint4 wq[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) wq[c] = *reinterpret_cast<const uint4*>(W + 8 * tid + 1024 * c);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const float* x = rp + (size_t)row * stride + 512;
  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < KD / 512; ++k) {
    const float4 q = tk_ld(x + 512 * k + 4 * tid);
    const float a0 = tk_bf(q.x), a1 = tk_bf(q.y), a2 = tk_bf(q.z), a3 = tk_bf(q.w);
    acc = __fmaf_rn(a0, a0, acc);
    acc = __fmaf_rn(a1, a1, acc);
    acc = __fmaf_rn(a2, a2, acc);
    acc = __fmaf_rn(a3, a3, acc);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(~0u, acc, o));
  if (lane == 0) red[warp] = acc;
  __syncthreads();
  const float tot = __fadd_rn(__fadd_rn(red[0], red[2]), __fadd_rn(red[1], red[3]));
  const float rs = tk_rsqrt(__fmaf_rn(tot, 0.000244140625f, eps));
  float4 xr[8];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    xr[2 * c] = tk_ld(x + 1024 * c + 8 * tid);
    xr[2 * c + 1] = tk_ld(x + 1024 * c + 8 * tid + 4);
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const float4 xa = xr[2 * c], xb = xr[2 * c + 1];
    const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    const unsigned wv[4] = {wq[c].x, wq[c].y, wq[c].z, wq[c].w};
    unsigned o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float w0 = __uint_as_float(wv[i] << 16), w1 = __uint_as_float(wv[i] & 0xFFFF0000u);
      const float y0 = __fmul_rn(__fmul_rn(rs, tk_bf(xv[2 * i])), w0);
      const float y1 = __fmul_rn(__fmul_rn(rs, tk_bf(xv[2 * i + 1])), w1);
      const __nv_bfloat162 p = __floats2bfloat162_rn(y0, y1);
      o[i] = *reinterpret_cast<const unsigned*>(&p);
    }
    *reinterpret_cast<uint4*>(Y + (size_t)row * KD + 1024 * c + 8 * tid) = make_uint4(o[0], o[1], o[2], o[3]);
  }
}
"""
_F1_BODY = (
    r""" // lint: ok E12
constexpr int HQ = 16;
constexpr int HKV = 2;
constexpr int D = 64;
constexpr int ROW = HKV * D;
constexpr int THREADS = 384;
constexpr int PRODUCERS = 256;
constexpr int WARPS = 4;
constexpr int STAGE_KEYS = 64;
constexpr int DEPTH = F3_DEPTH;
constexpr int SLOT = STAGE_KEYS * ROW;
constexpr int RING = DEPTH * 2 * SLOT;
constexpr int WO_LD = D + 4;
constexpr int SMEM = RING + 2 * WARPS * HQ * 4 + WARPS * HQ * WO_LD * 4;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float NEG = -1e30f;
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float lg2(float x) { float y; asm("lg2.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
#if F1_FOLD
#else
}
__device__ __forceinline__ void cp16_ef(uint32_t dst, const void* src, int src_bytes) {
  uint64_t pol_; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_));
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" :: "r"(dst), "l"(src), "r"(src_bytes), "l"(pol_) : "memory");
#endif
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm4t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma_fp8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t two) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(two & 0xFFFFu), __NV_E4M3);
  return (uint32_t)h.x | ((uint32_t)h.y << 16);
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ int swz(int k, int c) { return k * ROW + ((c ^ (k & 7)) << 4); }
__device__ __forceinline__ uint4 ldg_nc(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ void bar_init(uint64_t* b, int n) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint64_t* b) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void bar_wait(uint64_t* b, int parity) {
  uint32_t ok = 0;
  for (int spins = 0; spins < (1 << 26); ++spins) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(b)), "r"(parity) : "memory");
    if (ok) return;
  }
  __trap();
}
#if F1_FOLD
template <int CPA, int IDXQ, int UNR>
#else
template <int CPA, int IDXQ, int UNR, int EVF = 0>
#endif
__global__ void __launch_bounds__(THREADS, 2)
attn_decode(const uint8_t* q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
            const int* __restrict__ pt, int pt_stride, const int* __restrict__ seqlens,
            const float* __restrict__ kscale, const float* __restrict__ vscale,
            float qk_scale, int window, int nsplit, float* __restrict__ mid_o, float* __restrict__ mid_lse,
#if F1_FOLD
            int wo_ld, const __nv_bfloat16* __restrict__ qkv, int stride_qkv,
            const long long* __restrict__ positions, const float* __restrict__ cos_sin,
            const long long* __restrict__ cache_loc, uint8_t* __restrict__ kcw, uint8_t* __restrict__ vcw, float eps,
            int rope, int scaled) {
#else
            int wo_ld) {
#endif
  extern __shared__ __align__(1024) uint8_t smem[];
#if F1_FOLD
  __shared__ __align__(16) uint8_t d0_q[HQ * D];
  __shared__ __align__(16) uint8_t d0_row[2 * ROW];
  __shared__ __align__(8) uint64_t d0_bar;
#endif
#if F1_FOLD
  __shared__ __align__(8) uint64_t full_bar[DEPTH], empty_bar[DEPTH];
  uint8_t* sk = smem;
  uint8_t* sv = smem + DEPTH * SLOT;
  const int tid = threadIdx.x, lane = tid & 31;
  const int s = blockIdx.x, b = blockIdx.y;
  const int total = seqlens[b];
  const int newkey = total - 1;
  const int lo = window > 0 ? max(newkey - window + 1, 0) : 0;
  const int span = total - lo;
  const int chunk = ((span + nsplit - 1) / nsplit + 15) & ~15;
  const int start = min(lo + s * chunk, total);
  const int end = min(start + chunk, total);
  const int nst = end > start ? (end - start + STAGE_KEYS - 1) / STAGE_KEYS : 0;
  const int* ptb = pt + (size_t)b * pt_stride;
  if (tid == 0) {
    for (int i = 0; i < DEPTH; ++i) { bar_init(&full_bar[i], PRODUCERS); bar_init(&empty_bar[i], WARPS); }
    bar_init(&d0_bar, 128);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid < PRODUCERS) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(F3_PREG));
    const int k0 = tid >> 3, k1 = k0 + 32, ch = tid & 7;
    int* idx_s = reinterpret_cast<int*>(smem + RING + 2 * WARPS * HQ * 4 + WARPS * HQ * wo_ld * 4);
    const int n_ = end - start;
    const int QK = ((n_ + 3) / 4 + STAGE_KEYS - 1) / STAGE_KEYS * STAGE_KEYS;
    int qv_[IDXQ ? IDXQ : 1];
    if constexpr (IDXQ) {
#pragma unroll
      for (int j = 0; j < IDXQ; ++j) { const int i_ = tid + j * PRODUCERS; qv_[j] = i_ < QK && i_ < n_ ? __ldg(ptb + start + i_) : 0; }
#pragma unroll
      for (int j = 0; j < IDXQ; ++j) { const int i_ = tid + j * PRODUCERS; if (i_ < QK) idx_s[i_] = qv_[j]; }
#pragma unroll
      for (int j = 0; j < IDXQ; ++j) { const int i_ = tid + j * PRODUCERS; qv_[j] = i_ < QK && QK + i_ < n_ ? __ldg(ptb + start + QK + i_) : 0; }
    } else if constexpr (UNR) {
      int v_[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) { const int i_ = tid + j * PRODUCERS; v_[j] = i_ < n_ ? __ldg(ptb + start + i_) : 0; }
#pragma unroll
      for (int j = 0; j < 4; ++j) { const int i_ = tid + j * PRODUCERS; if (i_ < n_) idx_s[i_] = v_[j]; }
      for (int i = tid + 4 * PRODUCERS; i < n_; i += PRODUCERS) idx_s[i] = __ldg(ptb + start + i);
    } else {
      for (int i = tid; i < n_; i += PRODUCERS) idx_s[i] = __ldg(ptb + start + i);
    }
    asm volatile("bar.sync 2, 256;" ::: "memory");
    int qbase_ = start, qslot_ = 0, qn_ = 0;
#define F3_ROW(key) (IDXQ ? idx_s[qslot_ + (key) - qbase_] : idx_s[(key) - start])
#define F3_LD(st, R0, R1, R2, R3)                                                                  \
    {                                                                                              \
      const int base_ = start + (st) * STAGE_KEYS;                                                 \
      const int ka_ = base_ + k0, kb_ = base_ + k1;                                                \
      if ((st) < nst && ka_ < end) {                                                               \
        if (ka_ == newkey) { bar_wait(&d0_bar, 0); R0 = *reinterpret_cast<const uint4*>(d0_row + ch * 16); R2 = *reinterpret_cast<const uint4*>(d0_row + ROW + ch * 16); } else { \
        const size_t ra_ = (size_t)F3_ROW(ka_) * ROW + ch * 16; R0 = ldg_nc(kc + ra_); R2 = ldg_nc(vc + ra_); } \
      } else { R0 = R2 = make_uint4(0u, 0u, 0u, 0u); }                                             \
      if ((st) < nst && kb_ < end) {                                                               \
        if (kb_ == newkey) { bar_wait(&d0_bar, 0); R1 = *reinterpret_cast<const uint4*>(d0_row + ch * 16); R3 = *reinterpret_cast<const uint4*>(d0_row + ROW + ch * 16); } else { \
        const size_t rb_ = (size_t)F3_ROW(kb_) * ROW + ch * 16; R1 = ldg_nc(kc + rb_); R3 = ldg_nc(vc + rb_); } \
      } else { R1 = R3 = make_uint4(0u, 0u, 0u, 0u); }                                             \
    }
#define F3_PUT(st, R0, R1, R2, R3)                                                                 \
    {                                                                                              \
      const int slot_ = (st) % DEPTH;                                                              \
      if ((st) >= DEPTH) bar_wait(&empty_bar[slot_], ((st) / DEPTH - 1) & 1);                     \
      *reinterpret_cast<uint4*>(sk + slot_ * SLOT + swz(k0, ch)) = R0;                             \
      *reinterpret_cast<uint4*>(sk + slot_ * SLOT + swz(k1, ch)) = R1;                             \
      *reinterpret_cast<uint4*>(sv + slot_ * SLOT + swz(k0, ch)) = R2;                             \
      *reinterpret_cast<uint4*>(sv + slot_ * SLOT + swz(k1, ch)) = R3;                             \
      bar_arrive(&full_bar[slot_]);                                                                    \
    }
    if constexpr (CPA) {
    for (int st = 0; st < nst; ++st) {
      const int slot_ = st % DEPTH;
      if constexpr (IDXQ) {
        if (start + st * STAGE_KEYS - qbase_ >= QK) {
          ++qn_; qbase_ += QK; qslot_ = (qn_ & 1) * QK;
#pragma unroll
          for (int j = 0; j < IDXQ; ++j) { const int i_ = tid + j * PRODUCERS; if (i_ < QK) idx_s[qslot_ + i_] = qv_[j]; }
          asm volatile("bar.sync 2, 256;" ::: "memory");
#pragma unroll
          for (int j = 0; j < IDXQ; ++j) {
            const int i_ = tid + j * PRODUCERS, k_ = (qn_ + 1) * QK + i_;
            qv_[j] = i_ < QK && k_ < n_ ? __ldg(ptb + start + k_) : 0;
          }
        }
      }
      if (st >= DEPTH) bar_wait(&empty_bar[slot_], (st / DEPTH - 1) & 1);
      const int base_ = start + st * STAGE_KEYS;
      const uint32_t dk_ = smem_u32(sk + slot_ * SLOT), dv_ = smem_u32(sv + slot_ * SLOT);
#else
  __shared__ __align__(8) uint64_t full_bar[DEPTH], empty_bar[DEPTH];
  uint8_t* sk = smem;
  uint8_t* sv = smem + DEPTH * SLOT;
  const int tid = threadIdx.x, lane = tid & 31;
  const int s = blockIdx.x, b = blockIdx.y;
  const int total = seqlens[b];
  const int newkey = total - 1;
  const int lo = window > 0 ? max(newkey - window + 1, 0) : 0;
  const int span = total - lo;
  const int chunk = ((span + nsplit - 1) / nsplit + 15) & ~15;
  const int start = min(lo + s * chunk, total);
  const int end = min(start + chunk, total);
  const int nst = end > start ? (end - start + STAGE_KEYS - 1) / STAGE_KEYS : 0;
  const int* ptb = pt + (size_t)b * pt_stride;
  if (tid == 0) {
    for (int i = 0; i < DEPTH; ++i) { bar_init(&full_bar[i], PRODUCERS); bar_init(&empty_bar[i], WARPS); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (tid < PRODUCERS) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(F3_PREG));
    const int k0 = tid >> 3, k1 = k0 + 32, ch = tid & 7;
    int* idx_s = reinterpret_cast<int*>(smem + RING + 2 * WARPS * HQ * 4 + WARPS * HQ * wo_ld * 4);
    const int n_ = end - start;
    const int QK = ((n_ + 3) / 4 + STAGE_KEYS - 1) / STAGE_KEYS * STAGE_KEYS;
    int qv_[IDXQ ? IDXQ : 1];
    if constexpr (IDXQ) {
#pragma unroll
      for (int j = 0; j < IDXQ; ++j) { const int i_ = tid + j * PRODUCERS; qv_[j] = i_ < QK && i_ < n_ ? __ldg(ptb + start + i_) : 0; }
#pragma unroll
      for (int j = 0; j < IDXQ; ++j) { const int i_ = tid + j * PRODUCERS; if (i_ < QK) idx_s[i_] = qv_[j]; }
#pragma unroll
      for (int j = 0; j < IDXQ; ++j) { const int i_ = tid + j * PRODUCERS; qv_[j] = i_ < QK && QK + i_ < n_ ? __ldg(ptb + start + QK + i_) : 0; }
    } else if constexpr (UNR) {
      int v_[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) { const int i_ = tid + j * PRODUCERS; v_[j] = i_ < n_ ? __ldg(ptb + start + i_) : 0; }
#pragma unroll
      for (int j = 0; j < 4; ++j) { const int i_ = tid + j * PRODUCERS; if (i_ < n_) idx_s[i_] = v_[j]; }
      for (int i = tid + 4 * PRODUCERS; i < n_; i += PRODUCERS) idx_s[i] = __ldg(ptb + start + i);
    } else {
      for (int i = tid; i < n_; i += PRODUCERS) idx_s[i] = __ldg(ptb + start + i);
    }
    asm volatile("bar.sync 2, 256;" ::: "memory");
    int qbase_ = start, qslot_ = 0, qn_ = 0;
#define F3_ROW(key) (IDXQ ? idx_s[qslot_ + (key) - qbase_] : idx_s[(key) - start])
#define F3_LD(st, R0, R1, R2, R3)                                                                  \
    {                                                                                              \
      const int base_ = start + (st) * STAGE_KEYS;                                                 \
      const int ka_ = base_ + k0, kb_ = base_ + k1;                                                \
      if ((st) < nst && ka_ < end) {                                                               \
        if (ka_ == newkey) asm volatile("griddepcontrol.wait;" ::: "memory");                      \
        const size_t ra_ = (size_t)F3_ROW(ka_) * ROW + ch * 16;                               \
        if (ka_ == newkey) { R0 = __ldcg(reinterpret_cast<const uint4*>(kc + ra_)); R2 = __ldcg(reinterpret_cast<const uint4*>(vc + ra_)); } \
        else { R0 = ldg_nc(kc + ra_); R2 = ldg_nc(vc + ra_); }                                     \
      } else { R0 = R2 = make_uint4(0u, 0u, 0u, 0u); }                                             \
      if ((st) < nst && kb_ < end) {                                                               \
        if (kb_ == newkey) asm volatile("griddepcontrol.wait;" ::: "memory");                      \
        const size_t rb_ = (size_t)F3_ROW(kb_) * ROW + ch * 16;                               \
        if (kb_ == newkey) { R1 = __ldcg(reinterpret_cast<const uint4*>(kc + rb_)); R3 = __ldcg(reinterpret_cast<const uint4*>(vc + rb_)); } \
        else { R1 = ldg_nc(kc + rb_); R3 = ldg_nc(vc + rb_); }                                     \
      } else { R1 = R3 = make_uint4(0u, 0u, 0u, 0u); }                                             \
    }
#define F3_PUT(st, R0, R1, R2, R3)                                                                 \
    {                                                                                              \
      const int slot_ = (st) % DEPTH;                                                              \
      if ((st) >= DEPTH) bar_wait(&empty_bar[slot_], ((st) / DEPTH - 1) & 1);                     \
      *reinterpret_cast<uint4*>(sk + slot_ * SLOT + swz(k0, ch)) = R0;                             \
      *reinterpret_cast<uint4*>(sk + slot_ * SLOT + swz(k1, ch)) = R1;                             \
      *reinterpret_cast<uint4*>(sv + slot_ * SLOT + swz(k0, ch)) = R2;                             \
      *reinterpret_cast<uint4*>(sv + slot_ * SLOT + swz(k1, ch)) = R3;                             \
      bar_arrive(&full_bar[slot_]);                                                                    \
    }
    if constexpr (CPA) {
    for (int st = 0; st < nst; ++st) {
      const int slot_ = st % DEPTH;
      if constexpr (IDXQ) {
        if (start + st * STAGE_KEYS - qbase_ >= QK) {
          ++qn_; qbase_ += QK; qslot_ = (qn_ & 1) * QK;
#pragma unroll
          for (int j = 0; j < IDXQ; ++j) { const int i_ = tid + j * PRODUCERS; if (i_ < QK) idx_s[qslot_ + i_] = qv_[j]; }
          asm volatile("bar.sync 2, 256;" ::: "memory");
#pragma unroll
          for (int j = 0; j < IDXQ; ++j) {
            const int i_ = tid + j * PRODUCERS, k_ = (qn_ + 1) * QK + i_;
            qv_[j] = i_ < QK && k_ < n_ ? __ldg(ptb + start + k_) : 0;
          }
        }
      }
      if (st >= DEPTH) bar_wait(&empty_bar[slot_], (st / DEPTH - 1) & 1);
      const int base_ = start + st * STAGE_KEYS;
      const uint32_t dk_ = smem_u32(sk + slot_ * SLOT), dv_ = smem_u32(sv + slot_ * SLOT);
#endif
#if F1_FOLD
      bool nk_ = false;
#endif
#pragma unroll
      for (int h_ = 0; h_ < 2; ++h_) {
        const int kk_ = h_ ? k1 : k0, key_ = base_ + kk_;
        if (key_ < end) {
#if F1_FOLD
          if (key_ == newkey) {
            bar_wait(&d0_bar, 0);
            *reinterpret_cast<uint4*>(sk + slot_ * SLOT + swz(kk_, ch)) = *reinterpret_cast<const uint4*>(d0_row + ch * 16);
            *reinterpret_cast<uint4*>(sv + slot_ * SLOT + swz(kk_, ch)) = *reinterpret_cast<const uint4*>(d0_row + ROW + ch * 16);
            nk_ = true;
          } else {
            const size_t r_ = (size_t)F3_ROW(key_) * ROW + ch * 16;
            cp16(dk_ + swz(kk_, ch), kc + r_, 16);
            cp16(dv_ + swz(kk_, ch), vc + r_, 16);
          }
#else
          if (key_ == newkey) asm volatile("griddepcontrol.wait;" ::: "memory");
          const size_t r_ = (size_t)F3_ROW(key_) * ROW + ch * 16;
          if constexpr (EVF) { cp16_ef(dk_ + swz(kk_, ch), kc + r_, 16); cp16_ef(dv_ + swz(kk_, ch), vc + r_, 16); }
          else { cp16(dk_ + swz(kk_, ch), kc + r_, 16); cp16(dv_ + swz(kk_, ch), vc + r_, 16); }
#endif
        } else {
          cp16(dk_ + swz(kk_, ch), kc, 0);
          cp16(dv_ + swz(kk_, ch), vc, 0);
        }
      }
#if F1_FOLD
      if (nk_) { cp_wait<0>(); bar_arrive(&full_bar[slot_]); }
      else asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(smem_u32(&full_bar[slot_])) : "memory");
#else
      asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(smem_u32(&full_bar[slot_])) : "memory");
#endif
    }
    } else {
#if F1_FOLD
#else
#define F3_LDQ(st, R0, R1, R2, R3)                                                                  \
    {                                                                                                \
      if constexpr (IDXQ) {                                                                          \
        if ((st) < nst && start + (st) * STAGE_KEYS - qbase_ >= QK) {                                \
          ++qn_; qbase_ += QK; qslot_ = (qn_ & 1) * QK;                                              \
          _Pragma("unroll") for (int j = 0; j < IDXQ; ++j) { const int i_ = tid + j * PRODUCERS; if (i_ < QK) idx_s[qslot_ + i_] = qv_[j]; } \
          asm volatile("bar.sync 2, 256;" ::: "memory");                                             \
          _Pragma("unroll") for (int j = 0; j < IDXQ; ++j) {                                         \
            const int i_ = tid + j * PRODUCERS, k_ = (qn_ + 1) * QK + i_;                            \
            qv_[j] = i_ < QK && k_ < n_ ? __ldg(ptb + start + k_) : 0;                               \
          }                                                                                          \
        }                                                                                            \
      }                                                                                              \
      F3_LD(st, R0, R1, R2, R3);                                                                     \
    }
#endif
    uint4 A0, A1, A2, A3, B0, B1, B2, B3;
#if F1_FOLD
    F3_LD(0, A0, A1, A2, A3);
    F3_LD(1, B0, B1, B2, B3);
#else
    F3_LDQ(0, A0, A1, A2, A3);
    F3_LDQ(1, B0, B1, B2, B3);
#endif
#pragma unroll 1
    for (int st = 0; st < nst; st += 2) {
      F3_PUT(st, A0, A1, A2, A3);
#if F1_FOLD
      F3_LD(st + 2, A0, A1, A2, A3);
#else
      F3_LDQ(st + 2, A0, A1, A2, A3);
#endif
      if (st + 1 < nst) {
        F3_PUT(st + 1, B0, B1, B2, B3);
#if F1_FOLD
        F3_LD(st + 3, B0, B1, B2, B3);
#else
        F3_LDQ(st + 3, B0, B1, B2, B3);
#endif
      }
    }
    }
#if F1_FOLD
#else
#undef F3_LDQ
#endif
#undef F3_LD
#undef F3_ROW
#undef F3_PUT
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(F3_CREG));
  const int ctid = tid - PRODUCERS, warp = ctid >> 5;
  const int g = lane >> 2, t = lane & 3;
#if F1_FOLD
  asm volatile("griddepcontrol.wait;" ::: "memory");
  {
    const int fh = ctid >> 3, fd = (ctid & 7) * 8;
    const long long P = rope ? positions[b] : 0;
    const __nv_bfloat16* row = qkv + (size_t)b * stride_qkv;
    d0_fold(row + fh * D + fd, fd, P, rope, cos_sin, eps, true, 0.f, d0_q + fh * D + fd);
    if (start <= newkey && newkey < end && ctid < 32) {
      const int r = ctid >> 3;
      uint8_t* dst = d0_row + (r >> 1) * ROW + (r & 1) * D + fd;
      d0_fold(row + (HQ + r) * D + fd, fd, P, rope, cos_sin, eps, r < 2, scaled ? __ldg(r < 2 ? kscale : vscale) : 0.f, dst);
      *reinterpret_cast<uint2*>((r < 2 ? kcw : vcw) + (size_t)cache_loc[b] * ROW + (r & 1) * D + fd) = *reinterpret_cast<const uint2*>(dst);
    }
    bar_arrive(&d0_bar);
    asm volatile("bar.sync 1, 128;" ::: "memory");
  }
#else
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  const float scale = qk_scale * __ldg(kscale) * LOG2E;
  uint32_t qa[4][4];
  {
#if F1_FOLD
    const uint8_t* qb = d0_q;
#else
    const uint8_t* qb = q + (size_t)b * HQ * D;
#endif
#pragma unroll
    for (int kc2 = 0; kc2 < 4; ++kc2) {
      const int byte = (kc2 & 1) * 32 + 4 * t;
      if (kc2 < 2) {
        qa[kc2][0] = *reinterpret_cast<const uint32_t*>(qb + g * D + byte);
        qa[kc2][2] = *reinterpret_cast<const uint32_t*>(qb + g * D + byte + 16);
        qa[kc2][1] = 0u; qa[kc2][3] = 0u;
      } else {
        qa[kc2][1] = *reinterpret_cast<const uint32_t*>(qb + (g + 8) * D + byte);
        qa[kc2][3] = *reinterpret_cast<const uint32_t*>(qb + (g + 8) * D + byte + 16);
        qa[kc2][0] = 0u; qa[kc2][2] = 0u;
      }
    }
  }
  float m0 = NEG, m1 = NEG, l0 = 0.f, l1 = 0.f;
  float o[2][4][4];
#pragma unroll
  for (int G = 0; G < 2; ++G)
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
      for (int j = 0; j < 4; ++j) o[G][mt][j] = 0.f;
#pragma unroll 1
  for (int st = 0; st < nst; ++st) {
    const int slot = st % DEPTH;
    bar_wait(&full_bar[slot], (st / DEPTH) & 1);
    const int kl0 = warp * 16;
    const int key0 = start + st * STAGE_KEYS + kl0;
    const uint8_t* kslot = sk + slot * SLOT;
    const uint8_t* vslot = sv + slot * SLOT;
    if (key0 < end) {
      float sc[2][4];
  #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
        uint32_t kb[8];
        const int mi = lane >> 3, r = lane & 7;
        const int kl = kl0 + nt * 8 + r;
        ldsm4(smem_u32(kslot + swz(kl, mi)), kb[0], kb[1], kb[2], kb[3]);
        ldsm4(smem_u32(kslot + swz(kl, 4 + mi)), kb[4], kb[5], kb[6], kb[7]);
  #pragma unroll
        for (int kc2 = 0; kc2 < 4; ++kc2) mma_fp8(sc[nt], qa[kc2], kb[2 * kc2], kb[2 * kc2 + 1]);
      }
      if (key0 + 16 > end) {
  #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
  #pragma unroll
          for (int j = 0; j < 4; ++j)
            if (key0 + nt * 8 + 2 * t + (j & 1) >= end) sc[nt][j] = -INFINITY;
      }
      float x0 = fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1]));
      float x1 = fmaxf(fmaxf(sc[0][2], sc[0][3]), fmaxf(sc[1][2], sc[1][3]));
      x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1)); x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
      x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1)); x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
      const float n0 = fmaxf(m0, x0), n1 = fmaxf(m1, x1);
      const float a0 = ex2((m0 - n0) * scale), a1 = ex2((m1 - n1) * scale);
      m0 = n0; m1 = n1;
      const float b0 = 14.f - n0 * scale, b1 = 14.f - n1 * scale;
      float p[2][4];
  #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        p[nt][0] = ex2(fmaf(sc[nt][0], scale, b0)); p[nt][1] = ex2(fmaf(sc[nt][1], scale, b0));
        p[nt][2] = ex2(fmaf(sc[nt][2], scale, b1)); p[nt][3] = ex2(fmaf(sc[nt][3], scale, b1));
      }
      l0 = l0 * a0 + (p[0][0] + p[0][1]) + (p[1][0] + p[1][1]);
      l1 = l1 * a1 + (p[0][2] + p[0][3]) + (p[1][2] + p[1][3]);
      const uint32_t pb[2][2] = {{pack_h2(p[0][0], p[0][1]), pack_h2(p[1][0], p[1][1])},
                                 {pack_h2(p[0][2], p[0][3]), pack_h2(p[1][2], p[1][3])}};
      const float ga0 = __shfl_sync(0xffffffffu, a0, 8 * t), gb0 = __shfl_sync(0xffffffffu, a0, 8 * t + 4);
      const float ga1 = __shfl_sync(0xffffffffu, a1, 8 * t), gb1 = __shfl_sync(0xffffffffu, a1, 8 * t + 4);
  #pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        o[0][mt][0] *= ga0; o[0][mt][1] *= gb0; o[0][mt][2] *= ga0; o[0][mt][3] *= gb0;
        o[1][mt][0] *= ga1; o[1][mt][1] *= gb1; o[1][mt][2] *= ga1; o[1][mt][3] *= gb1;
      }
  #pragma unroll
      for (int G = 0; G < 2; ++G) {
  #pragma unroll
        for (int mp = 0; mp < 2; ++mp) {
          const int mi = lane >> 3, r = lane & 7;
          const int kl = kl0 + (mi & 1) * 8 + r;
          const int c = G * 4 + mp * 2 + (mi >> 1);
          uint32_t X0, X1, X2, X3;
          ldsm4t(smem_u32(vslot + swz(kl, c)), X0, X1, X2, X3);
          uint32_t va[4];
          va[0] = e4m3x2_to_h2(__byte_perm(X0, 0, 0x0020)); va[1] = e4m3x2_to_h2(__byte_perm(X0, 0, 0x0031));
          va[2] = e4m3x2_to_h2(__byte_perm(X1, 0, 0x0020)); va[3] = e4m3x2_to_h2(__byte_perm(X1, 0, 0x0031));
          mma_f16(o[G][mp * 2], va, pb[G][0], pb[G][1]);
          va[0] = e4m3x2_to_h2(__byte_perm(X2, 0, 0x0020)); va[1] = e4m3x2_to_h2(__byte_perm(X2, 0, 0x0031));
          va[2] = e4m3x2_to_h2(__byte_perm(X3, 0, 0x0020)); va[3] = e4m3x2_to_h2(__byte_perm(X3, 0, 0x0031));
          mma_f16(o[G][mp * 2 + 1], va, pb[G][0], pb[G][1]);
        }
      }
    }
    __syncwarp();
    if (lane == 0) bar_arrive(&empty_bar[slot]);
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  asm volatile("bar.sync 1, 128;" ::: "memory");
  float* wm = reinterpret_cast<float*>(smem + RING);
  float* wl = wm + WARPS * HQ;
  float* wo = wl + WARPS * HQ;
  if (t == 0) {
    wm[warp * HQ + g] = m0; wm[warp * HQ + g + 8] = m1;
    wl[warp * HQ + g] = l0; wl[warp * HQ + g + 8] = l1;
  }
#pragma unroll
  for (int G = 0; G < 2; ++G)
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int head = G * 8 + 2 * t + e;
        *reinterpret_cast<float2*>(wo + (warp * HQ + head) * wo_ld + mt * 16 + 2 * g) = make_float2(o[G][mt][e], o[G][mt][e + 2]);
      }
  asm volatile("bar.sync 1, 128;" ::: "memory");
  const int h = ctid >> 3, d0 = (ctid & 7) * 8;
  const float vs = __ldg(vscale);
  {
    float M = NEG;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) M = fmaxf(M, wm[w * HQ + h]);
    float L = 0.f, acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int w = 0; w < WARPS; ++w) {
      const float f = ex2((wm[w * HQ + h] - M) * scale);
      L += wl[w * HQ + h] * f;
      const float4 u0 = *reinterpret_cast<const float4*>(wo + (w * HQ + h) * wo_ld + d0);
      const float4 u1 = *reinterpret_cast<const float4*>(wo + (w * HQ + h) * wo_ld + d0 + 4);
      acc[0] += u0.x * f; acc[1] += u0.y * f; acc[2] += u0.z * f; acc[3] += u0.w * f;
      acc[4] += u1.x * f; acc[5] += u1.y * f; acc[6] += u1.z * f; acc[7] += u1.w * f;
    }
    float* po = mid_o + (((size_t)b * HQ + h) * nsplit + s) * D + d0;
    const float inv = L > 0.f ? vs / L : 0.f;
    if (!(L > 0.f)) {
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] = 0.f;
    }
    *reinterpret_cast<float4*>(po) = make_float4(acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv);
    *reinterpret_cast<float4*>(po + 4) = make_float4(acc[4] * inv, acc[5] * inv, acc[6] * inv, acc[7] * inv);
    if ((ctid & 7) == 0) mid_lse[((size_t)b * HQ + h) * nsplit + s] = L > 0.f ? M * scale + lg2(L) : -INFINITY;
  }
}
""")
_VFULL_BODY = expand_wgmma_operands(r""" // lint: ok E12
constexpr int BN = 64, NT = 256, PD = 3, PRING = 8, NVH = 2;
constexpr int KV_STAGE = BN * 128;
constexpr int H_TILE = BN * 64 * 2;
#if VFH
__device__ __forceinline__ float fold_bf2f(uint32_t u16) { return __uint_as_float(u16 << 16); }
__device__ __forceinline__ float fold_rsqrt(float x) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float fold_rbf(float x) { uint16_t r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x)); return __uint_as_float((uint32_t)r << 16); }
__device__ __forceinline__ uint32_t fold_e4x2(float lo, float hi) { uint16_t r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo)); return r; }
template <int NS> constexpr int smem_of() { return 2 * NS * KV_STAGE + NVH * 2 * H_TILE + PRING * BN * 4 + 2 * NS * 8 + 8; }
#else
template <int NS> constexpr int smem_of() { return 2 * NS * KV_STAGE + NVH * 2 * H_TILE + PRING * BN * 4 + 2 * NS * 8; }
#endif
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp16h(uint32_t dst, const void* src, bool ok, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" :: "r"(dst), "l"(src), "r"(ok ? 16 : 0), "l"(pol));
}
__device__ __forceinline__ void cp4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void wait_group() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void mb_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void mb_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mb_cp_arrive(uint32_t b) { asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(b) : "memory"); }
__device__ __forceinline__ void mb_wait(uint32_t b, int parity) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n" :: "r"(b), "r"(parity) : "memory");
}
__device__ __forceinline__ void wg_bar(int id) { asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory"); }
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
#if VFH
__device__ __forceinline__ void mb_wait_ws(uint32_t b, int parity) {
  asm volatile("{ .reg .pred p, q; .reg .u32 c; mov.u32 c, 0;\n"
               "L%=: mbarrier.try_wait.parity.shared.b64 p, [%0], %1; @p bra D%=;\n"
               " add.u32 c, c, 1; setp.lt.u32 q, c, 67108864; @q bra L%=; trap;\n"
               "D%=: }" :: "r"(b), "r"(parity) : "memory");
}
#endif
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void reg_fence(float* r) {
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
__device__ __forceinline__ void pin_a2(uint32_t (*pa)[4]) {
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) asm volatile("" : "+r"(pa[i][j]) :: "memory");
}
__device__ __forceinline__ float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float rcp_fast(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float lg2_fast(float x) { float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ uint32_t e4m3_codes2(float x0, float x1, float a, float b) {
  uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(fmaf(x1, a, b)), "f"(fmaf(x0, a, b)));
  uint32_t m; asm("max.f16x2 %0, %1, %2;" : "=r"(m) : "r"(r), "r"(0x58005800u)); return m;
}
#if VFH
__device__ __forceinline__ uint32_t hmax2(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint32_t hadd2(uint32_t a, uint32_t b) { uint32_t r; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ uint32_t h2dup(float x) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %1;" : "=r"(r) : "f"(x)); return r; }
__device__ __forceinline__ float h2maxf(uint32_t r) {
  float lo, hi;
  asm("{.reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.f32.f16 %0, l;\n cvt.f32.f16 %1, h;\n}" : "=f"(lo), "=f"(hi) : "r"(r));
  return fmaxf(lo, hi);
}
#endif
__device__ __forceinline__ uint64_t gdesc(uint32_t addr, uint32_t lbo, uint32_t sbo, uint64_t layout) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32) | (layout << 62);
}
__device__ __forceinline__ void wg_qk(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %38, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,...,%31}, {%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
               : "+f"(d[0]), ..., "+f"(d[31])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "n"(0), "r"(scale_d));
}
__device__ __forceinline__ void wg_pv72(float* d, const uint32_t* a, uint64_t desc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0,...,%35}, {%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
               : "+f"(d[0]), ..., "+f"(d[35])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ void reg_fence36(float* r) {
#pragma unroll
  for (int i = 0; i < 36; ++i) asm volatile("" : "+f"(r[i]) :: "memory");
}
__device__ __forceinline__ uint64_t mkdesc(uint32_t lo, uint32_t hi) {
  uint64_t r; asm("mov.b64 %0, {%1, %2};" : "=l"(r) : "r"(lo), "r"(hi)); return r;
}
constexpr int SECOND_WAVE_WEIGHT_DEFICIT = 200;
__device__ __forceinline__ int split_capacity(int n, int n_first, int deficit) {
  return 1000 * min(n, n_first) + (1000 - deficit) * max(0, n - n_first);
}
__device__ __forceinline__ int split_boundary(int total, int c, int ct) {
  return min((int)((unsigned)(total + BN - 1) / BN * (unsigned)c / (unsigned)ct) * BN, total);
}
__device__ __forceinline__ void resident_plan(const int* seqlens, int nsplit, int sms, int& b, int& s, int& first_wave_splits, int& request_keys) {
  constexpr float second_weight = (1000 - SECOND_WAVE_WEIGHT_DEFICIT) / 1000.f;
  const int B = gridDim.x, ln = threadIdx.x & 31, id = blockIdx.x + B * blockIdx.y;
  const int first_total = min(sms, B * nsplit);
  const int keys = ln < B ? seqlens[ln] : 0;
  const float capacity = first_total + (B * nsplit - first_total) * second_weight;
  const float want = ((float)keys / (float)__reduce_add_sync(0xffffffffu, keys) * capacity - nsplit * second_weight) / (1.f - second_weight);
  const int whole = ln < B ? (int)floorf(want) : 0;
  const int unassigned = first_total - __reduce_add_sync(0xffffffffu, whole);
  int firsts;
  if (__all_sync(0xffffffffu, ln >= B || (want >= 0.f && want < (float)nsplit)) && unassigned >= 0 && unassigned <= B) {
    const int key = ln < B ? (int)((want - (float)whole) * 67108864.f) << 5 | (31 - ln) : 0;
    int rk[4] = {0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 32; ++i) rk[i & 3] += __shfl_sync(0xffffffffu, key, i) > key;
    firsts = ln < B ? whole + ((rk[0] + rk[1]) + (rk[2] + rk[3]) < unassigned ? 1 : 0) : 0;
  } else {
    firsts = ln < first_total % B ? first_total / B + 1 : ln < B ? first_total / B : 0;
  }
  int firsts_upto = firsts, seconds_upto = ln < B ? nsplit - firsts : 0;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int f = __shfl_up_sync(0xffffffffu, firsts_upto, o), n = __shfl_up_sync(0xffffffffu, seconds_upto, o);
    if (ln >= o) { firsts_upto += f; seconds_upto += n; }
  }
  const bool first = id < first_total;
  const int pos = first ? id : id - first_total, upto = first ? firsts_upto : seconds_upto;
  b = __ffs(__ballot_sync(0xffffffffu, ln < B && pos < upto)) - 1;
  first_wave_splits = __shfl_sync(0xffffffffu, firsts, b);
  request_keys = __shfl_sync(0xffffffffu, keys, b);
  const int in_wave = pos - (__shfl_sync(0xffffffffu, upto, b) - (first ? first_wave_splits : nsplit - first_wave_splits));
  s = first ? in_wave : first_wave_splits + in_wave;
}
#if VFH
template <bool PDL, int NS, int MODE_, int MINB, bool OVL, bool TL = false, bool VT = false, bool RX = false>
__global__ void __launch_bounds__(MODE_ >= 200 ? NT + 128 : NT, MINB) vfull_kernel(
#else
template <bool PDL, int NS, int MODE_, int MINB, bool OVL, bool TL = false, bool VT = false>
__global__ void __launch_bounds__(NT, MINB) vfull_kernel(
#endif
    const uint8_t* q, const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc,
    const int* __restrict__ pt, const int* __restrict__ seqlens, const float* __restrict__ kscale,
    const float* __restrict__ vscale, float* __restrict__ mid_o, float* __restrict__ mid_lse, float qk_scale,
#if VFH
    int stride_pt, int hq, int hkv, int nsplit, int pss, int tail,
    float* __restrict__ rx_acc, float* __restrict__ rx_l, int* __restrict__ rx_cnt, const uint16_t* __restrict__ rx_q,
    uint16_t* __restrict__ rx_out, int rx_stride, int rx_goff, float rx_eps) {
#else
    int stride_pt, int hq, int hkv, int nsplit, int pss, int tail) {
#endif
  constexpr int MODE = MODE_ % 100;
#if VFH
  constexpr bool EV = (MODE_ / 100) == 1;
  constexpr bool FOLD = MODE_ >= 500;
  constexpr float LB = (VT || MODE_ / 100 == 3 || MODE_ / 100 == 6) ? 8.f - 2.f : 8.f;
  constexpr bool WS = MODE_ >= 200;
#else
  constexpr bool EV = MODE_ >= 100;
#endif
  const int pmask = (1 << pss) - 1;
  static_assert(PRING >= NS - 1 + PD && PD >= NS - 2 && (PRING & (PRING - 1)) == 0, "page ring");
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw;
  if (smem_u32(smem_raw) & 1023) __trap();
  uint8_t* Ks = smem;
  uint8_t* Vs = smem + NS * KV_STAGE;
  uint8_t* Vh = smem + 2 * NS * KV_STAGE;
  int* Pg = reinterpret_cast<int*>(Vh + NVH * 2 * H_TILE);
  constexpr bool MB = MODE >= 9;
  const uint32_t mb_full = smem_u32(Pg + PRING * BN), mb_empty = mb_full + NS * 8;
#if VFH
  const uint32_t nr_bar = mb_empty + NS * 8;
#endif
  int b = blockIdx.x, s = blockIdx.y, st_pieces = 0, first_wave_splits = -1, request_keys = -1;
#if VFH
  if (FOLD && !VT && ((tail >> 16) & 1023)) resident_plan(seqlens, nsplit, (tail >> 16) & 1023, b, s, first_wave_splits, request_keys);
#endif
  if (tail & 0x8000) {
    const int C = tail & 0x7fff, B = (tail >> 16) & 63, ln = threadIdx.x & 31, R = C - B;
    const uint32_t Lk = ln < B ? (uint32_t)seqlens[ln] : 0u;
    uint32_t T = Lk;
#pragma unroll
    for (int o = 16; o; o >>= 1) T += __shfl_xor_sync(0xffffffffu, T, o);
    const uint32_t pk = Lk * (uint32_t)R, fl_u = pk / T, rem = pk - fl_u * T;
    const int fl = (int)fl_u;
    int sf = fl;
#pragma unroll
    for (int o = 16; o; o >>= 1) sf += __shfl_xor_sync(0xffffffffu, sf, o);
    int rank = 0;
    for (int i = 0; i < B; ++i) {
      const uint32_t ri = __shfl_sync(0xffffffffu, rem, i);
      rank += (ri > rem) || (ri == rem && i < ln);
    }
    const int p = ln < B ? min(1 + fl + (rank < R - sf ? 1 : 0), nsplit) : 0;
    int incl = p;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, incl, o); if (ln >= o) incl += v; }
    const int lin = blockIdx.x;
    const unsigned mk = __ballot_sync(0xffffffffu, ln < B && lin < incl);
    if (!mk) return;
    b = __ffs(mk) - 1;
    st_pieces = __shfl_sync(0xffffffffu, p, b);
    s = lin - (__shfl_sync(0xffffffffu, incl, b) - st_pieces);
  }
  const int tid = threadIdx.x, lane = tid & 31, w = (tid >> 5) & 3, g = lane >> 2, t4 = lane & 3;
  const int hl = __shfl_sync(0xffffffffu, tid >> 7, 0), h = 2 * blockIdx.z + hl;
  const int total = request_keys >= 0 ? request_keys : seqlens[b], seq = total - 8;
  int start, end;
  if (tail & 0x8000) {
    const int chunk = (int)(((uint32_t)(total + st_pieces - 1) / (uint32_t)st_pieces + BN - 1) & ~(uint32_t)(BN - 1));
    start = min(s * chunk, total); end = min(start + chunk, total);
  } else if (const int s2 = TL ? tail & 255 : 0) {
    const int s1 = nsplit - s2, tk = (total * (tail >> 8) / 100 / s2 + BN - 1) / BN * BN, head = min(s2 * tk, total);
    const int c1 = ((total - head + s1 - 1) / s1 + BN - 1) / BN * BN;
    if (s < s1) { start = head + s * c1; end = min(start + c1, total); }
    else { start = (s - s1) * tk; end = min(start + tk, head); }
  } else if (first_wave_splits >= 0) {
    const int wt = split_capacity(nsplit, first_wave_splits, SECOND_WAVE_WEIGHT_DEFICIT);
    start = split_boundary(total, split_capacity(s, first_wave_splits, SECOND_WAVE_WEIGHT_DEFICIT), wt);
    end = split_boundary(total, split_capacity(s + 1, first_wave_splits, SECOND_WAVE_WEIGHT_DEFICIT), wt);
  } else {
    const int chunk = ((total + nsplit - 1) / nsplit + BN - 1) / BN * BN;
    start = s * chunk; end = min(start + chunk, total);
  }
  const int ntiles = end > start ? (end - start + BN - 1) / BN : 0;
#if VFH
  const bool has_new = FOLD && end > max(start, seq);
#endif
  const int* ptb = pt + (int64_t)b * stride_pt;
  const uint32_t rowb = (uint32_t)hkv * 64;
  const int kv_off = blockIdx.z * 128 + (tid & 7) * 16;
#if VFH
  const int ptid = WS ? tid - NT : tid;
#endif
  auto issue_pages = [&](int i) {
    const int t0 = start + i * BN;
    if (pss == 0 && t0 + BN <= end) {
#if VFH
      if (ptid < BN) cp4(smem_u32(Pg + ((i & (PRING - 1))) * BN + ptid), ptb + t0 + ptid);
#else
      if (tid < BN) cp4(smem_u32(Pg + ((i & (PRING - 1))) * BN + tid), ptb + t0 + tid);
#endif
      return;
    }
#if VFH
    if (ptid < BN && t0 < end) {
#else
    if (tid < BN && t0 < end) {
#endif
      const int e0 = t0 >> pss, e1 = (min(t0 + BN, end) - 1) >> pss;
#if VFH
      if (e0 + ptid <= e1) cp4(smem_u32(Pg + ((i & (PRING - 1))) * BN + ptid), ptb + e0 + ptid);
#else
      if (e0 + tid <= e1) cp4(smem_u32(Pg + ((i & (PRING - 1))) * BN + tid), ptb + e0 + tid);
#endif
    }
  };
  const int is_k0 = tid >> 3;
  const uint32_t is_d0 = (uint32_t)(is_k0 * 128 + (((tid & 7) ^ (is_k0 & 7)) << 4));
  const uint32_t is_d1 = is_d0 + 32 * 128;
  const uint8_t* kcb = kc + kv_off;
  const uint8_t* vcb = vc + kv_off;
  const uint32_t ks0 = smem_u32(Ks), vs0 = smem_u32(Vs);
  uint64_t pol = 0;
  if (EV) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  auto issue = [&](int i) {
    const int t0 = start + i * BN;
    const int* pg = Pg + (i & (PRING - 1)) * BN;
    const uint32_t kb = ks0 + (i % NS) * KV_STAGE, vb = vs0 + (i % NS) * KV_STAGE;
    int r0, r1;
    bool ok0 = true, ok1 = true;
    if (pss == 0 && t0 + BN <= end && !EV) {
      const uint64_t f0 = (uint64_t)(uint32_t)pg[is_k0] * rowb, f1 = (uint64_t)(uint32_t)pg[is_k0 + 32] * rowb;
      cp16(kb + is_d0, kcb + f0, true); cp16(kb + is_d1, kcb + f1, true);
      cp16(vb + is_d0, vcb + f0, true); cp16(vb + is_d1, vcb + f1, true);
      return;
    }
    if (pss == 0 && t0 + BN <= end) {
      r0 = pg[is_k0];
      r1 = pg[is_k0 + 32];
    } else {
      const int e0 = t0 >> pss, tk0 = t0 + is_k0, tk1 = tk0 + 32;
      ok0 = tk0 < end; ok1 = tk1 < end;
      r0 = ok0 ? (pg[(tk0 >> pss) - e0] << pss) + (tk0 & pmask) : 0;
      r1 = ok1 ? (pg[(tk1 >> pss) - e0] << pss) + (tk1 & pmask) : 0;
    }
    const uint64_t o0 = (uint64_t)(uint32_t)r0 * rowb, o1 = (uint64_t)(uint32_t)r1 * rowb;
    if (EV) {
      cp16h(kb + is_d0, kcb + o0, ok0, pol); cp16h(kb + is_d1, kcb + o1, ok1, pol);
      cp16h(vb + is_d0, vcb + o0, ok0, pol); cp16h(vb + is_d1, vcb + o1, ok1, pol);
    } else {
      cp16(kb + is_d0, kcb + o0, ok0); cp16(kb + is_d1, kcb + o1, ok1);
      cp16(vb + is_d0, vcb + o0, ok0); cp16(vb + is_d1, vcb + o1, ok1);
#if VFH
    }
  };
  const int ws_k = ptid >> 3;
  const uint32_t ws_d = (uint32_t)(ws_k * 128 + (((ptid & 7) ^ (ws_k & 7)) << 4));
  auto issue_ws = [&](int i) {
    const int t0 = start + i * BN;
    const int* pg = Pg + (i & (PRING - 1)) * BN;
    const uint32_t kb = ks0 + (i % NS) * KV_STAGE + ws_d, vb = vs0 + (i % NS) * KV_STAGE + ws_d;
    if (pss == 0 && t0 + BN <= end) {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint64_t f = (uint64_t)(uint32_t)pg[ws_k + 16 * u] * rowb;
        cp16(kb + u * 16 * 128, kcb + f, true); cp16(vb + u * 16 * 128, vcb + f, true);
      }
      return;
    }
    const int e0 = t0 >> pss;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int tk = t0 + ws_k + 16 * u;
      const bool ok = tk < end;
      const int r = ok ? (pg[(tk >> pss) - e0] << pss) + (tk & pmask) : 0;
      const uint64_t o = (uint64_t)(uint32_t)r * rowb;
      cp16(kb + u * 16 * 128, kcb + o, ok); cp16(vb + u * 16 * 128, vcb + o, ok);
#endif
    }
  };
  const int cv_key = tid & 63, cv_c = 2 * ((tid >> 6) & 1);
  const uint32_t cv_src0 = cv_key * 128 + (((4 * hl + cv_c) ^ (cv_key & 7)) << 4);
  const uint32_t cv_src1 = cv_key * 128 + (((4 * hl + cv_c + 1) ^ (cv_key & 7)) << 4);
  const uint32_t cv_dst[4] = {cv_key * 128u + (((2 * cv_c) ^ (cv_key & 7)) << 4), cv_key * 128u + (((2 * cv_c + 1) ^ (cv_key & 7)) << 4),
                              cv_key * 128u + (((2 * cv_c + 2) ^ (cv_key & 7)) << 4), cv_key * 128u + (((2 * cv_c + 3) ^ (cv_key & 7)) << 4)};
  uint32_t cv_s, cv_d, cv_p0 = 0x6420u, cv_p1 = 0x7531u;
  {
    const int wl = (tid >> 5) & 3, ln = tid & 31, mm = ln >> 3, rr = ln & 7;
    const int k1 = 16 * wl + rr, c = 4 * hl + mm, dim0 = 16 * mm + 2 * rr;
    cv_s = smem_u32(Vs) + k1 * 128 + ((c ^ (k1 & 7)) << 4);
    cv_d = smem_u32(Vh) + hl * H_TILE + dim0 * 64 + ((wl ^ ((dim0 >> 1) & 3)) << 4);
    if constexpr (VT) {
      const uint32_t hi = (rr >> 2) & 1;
      cv_d += 64u * hi;
      cv_p0 = (ln >> 4) ? 0x7531u : 0x6420u;
      cv_p1 = (ln >> 4) ? 0x6420u : 0x7531u;
    }
  }
  auto convert = [&](int i) {
    uint32_t ra[4], rb[4];
    {
      const uint32_t s1 = cv_s + (i % NS) * KV_STAGE;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                   : "=r"(ra[0]), "=r"(ra[1]), "=r"(ra[2]), "=r"(ra[3]) : "r"(s1));
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4+1024];"
                   : "=r"(rb[0]), "=r"(rb[1]), "=r"(rb[2]), "=r"(rb[3]) : "r"(s1));
    }
    uint32_t ev[4], od[4];
    if constexpr (VT) {
#pragma unroll
      for (int dg = 0; dg < 4; ++dg) { ev[dg] = __byte_perm(ra[dg], rb[dg], cv_p0); od[dg] = __byte_perm(ra[dg], rb[dg], cv_p1); }
      const uint32_t d = cv_d + (i % NVH) * 2 * H_TILE, d2 = d ^ 64u;
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                   :: "r"(d), "r"(ev[0]), "r"(ev[1]), "r"(ev[2]), "r"(ev[3]) : "memory");
      asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                   :: "r"(d2), "r"(od[0]), "r"(od[1]), "r"(od[2]), "r"(od[3]) : "memory");
    } else {
#pragma unroll
    for (int dg = 0; dg < 4; ++dg) { ev[dg] = __byte_perm(ra[dg], rb[dg], 0x6420); od[dg] = __byte_perm(ra[dg], rb[dg], 0x7531); }
    const uint32_t d = cv_d + (i % NVH) * 2 * H_TILE;
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};"
                 :: "r"(d), "r"(ev[0]), "r"(ev[1]), "r"(ev[2]), "r"(ev[3]) : "memory");
    asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0+64], {%1,%2,%3,%4};"
                 :: "r"(d), "r"(od[0]), "r"(od[1]), "r"(od[2]), "r"(od[3]) : "memory");
    }
  };
#if VFH
  if constexpr (WS) {
    if (tid == 0) {
#pragma unroll
      for (int i = 0; i < NS; ++i) { mb_init(mb_full + 8 * i, 128); mb_init(mb_empty + 8 * i, NT / 32); }
      if constexpr (FOLD) mb_init(nr_bar, NT / 32);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (tid >= NT) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
#pragma unroll
      for (int i = 0; i < NS - 1 + PD; ++i) issue_pages(i);
      commit();
      if (PDL) asm volatile("griddepcontrol.wait;" ::: "memory");
      wait_group<0>();
      asm volatile("bar.sync 3, 128;" ::: "memory");
      bool nr_ok = false;
      for (int j = 0; j < ntiles; ++j) {
        if (j >= 1) {
          wait_group<NS - 2 + PD>();
          asm volatile("bar.sync 3, 128;" ::: "memory");
        }
        if (j >= NS) mb_wait_ws(mb_empty + 8 * (j % NS), (j / NS - 1) & 1);
        if constexpr (FOLD) {
          if (has_new && !nr_ok && start + (j + 1) * BN > seq) { mb_wait_ws(nr_bar, 0); nr_ok = true; }
        }
        issue_ws(j);
        mb_cp_arrive(mb_full + 8 * (j % NS));
        if (j + NS - 1 + PD < ntiles) issue_pages(j + NS - 1 + PD);
        commit();
      }
      wait_group<0>();
      return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n" ::: "memory");
    if (PDL) asm volatile("griddepcontrol.wait;" ::: "memory");
  } else {
#endif
  if (MB && tid == 0) {
#pragma unroll
    for (int i = 0; i < NS; ++i) { mb_init(mb_full + 8 * i, NT); mb_init(mb_empty + 8 * i, NT / 32); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  {
#pragma unroll
    for (int i = 0; i < NS - 1 + PD; ++i) issue_pages(i);
    commit();
  }
  if (PDL) asm volatile("griddepcontrol.wait;" ::: "memory");
  wait_group<0>(); __syncthreads();
#pragma unroll
  for (int i = 0; i < NS - 1; ++i) {
    if (i < ntiles) { issue(i); if (MB) mb_cp_arrive(mb_full + 8 * i); }
    commit();
  }
#if VFH
  }
#endif
  uint32_t qa[2][4];
#if VFH
  if constexpr (FOLD) {
    const int S_ = (2 * hq + 2 * hkv) * 64;
    const uint8_t* qkvb = reinterpret_cast<const uint8_t*>(q);
    const int qh0 = h * 8 + 2 * w;
    uint2 v[2][4];
    const uint8_t* base = qkvb + ((int64_t)(uint32_t)(b * 8 + g) * S_ + (int64_t)qh0 * 64 + 4 * t4) * 2;
#pragma unroll
    for (int hd = 0; hd < 2; ++hd)
#pragma unroll
      for (int j = 0; j < 4; ++j) v[hd][j] = *reinterpret_cast<const uint2*>(base + hd * 128 + j * 32);
    const int wid = tid >> 5;
    uint32_t raw[4];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const int r = wid + 8 * ri;
      const int kind = r >> 4, tok = (r >> 1) & 7, hd = r & 1, t = seq + tok;
      raw[ri] = 0;
      if (t >= start && t < end) raw[ri] = *reinterpret_cast<const uint32_t*>(qkvb + ((int64_t)(b * 8 + tok) * S_ + (int64_t)(hq + kind * hkv + 2 * blockIdx.z + hd) * 64 + 2 * lane) * 2);
    }
#pragma unroll
    for (int hd = 0; hd < 2; ++hd) {
      float x[16], ss = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        x[4 * j + 0] = fold_bf2f(v[hd][j].x & 0xffffu); x[4 * j + 1] = fold_bf2f(v[hd][j].x >> 16);
        x[4 * j + 2] = fold_bf2f(v[hd][j].y & 0xffffu); x[4 * j + 3] = fold_bf2f(v[hd][j].y >> 16);
      }
#pragma unroll
      for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float rs = fold_rsqrt(ss * (1.0f / 64.0f) + 1e-05f);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t pk = fold_e4x2(fold_rbf(x[4 * j] * rs), fold_rbf(x[4 * j + 1] * rs)) | (fold_e4x2(fold_rbf(x[4 * j + 2] * rs), fold_rbf(x[4 * j + 3] * rs)) << 16);
        qa[j >> 1][(j & 1) * 2 + hd] = pk;
      }
    }
    const float ksc = kscale[0], vsc = vscale[0];
#pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
      const int r = wid + 8 * ri;
      const int kind = r >> 4, tok = (r >> 1) & 7, hd = r & 1, t = seq + tok;
      if (t >= start && t < end) {
        float x0 = fold_bf2f(raw[ri] & 0xffffu), x1 = fold_bf2f(raw[ri] >> 16);
        if (kind == 0) {
          float ss = x0 * x0 + x1 * x1;
#pragma unroll
          for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
          const float rs = fold_rsqrt(ss * (1.0f / 64.0f) + 1e-05f);
          x0 = fold_rbf(x0 * rs); x1 = fold_rbf(x1 * rs);
        }
        const float rsc = rcp_fast(kind ? vsc : ksc);
        x0 = fminf(fmaxf(fold_rbf(x0 * rsc), -448.0f), 448.0f);
        x1 = fminf(fmaxf(fold_rbf(x1 * rsc), -448.0f), 448.0f);
        const int slot = (ptb[t >> pss] << pss) + (t & pmask);
        uint8_t* dstb = const_cast<uint8_t*>(kind ? vc : kc) + (int64_t)slot * (hkv * 64) + (2 * blockIdx.z + hd) * 64 + 2 * lane;
        *reinterpret_cast<uint16_t*>(dstb) = (uint16_t)fold_e4x2(x0, x1);
      }
    }
    if (has_new) __threadfence();
    __syncwarp();
    if (lane == 0) mb_arrive(nr_bar);
  } else {
#else
  {
#endif
    const int qh0 = h * 8 + 2 * w;
    const uint8_t* q0 = q + ((int64_t)(b * 8 + g) * hq + qh0) * 64 + 4 * t4;
    const uint8_t* q1 = q0 + 64;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      qa[ks][0] = *reinterpret_cast<const uint32_t*>(q0 + ks * 32);
      qa[ks][1] = *reinterpret_cast<const uint32_t*>(q1 + ks * 32);
      qa[ks][2] = *reinterpret_cast<const uint32_t*>(q0 + ks * 32 + 16);
      qa[ks][3] = *reinterpret_cast<const uint32_t*>(q1 + ks * 32 + 16);
    }
  }
  const float sc = qk_scale * kscale[0] * 1.4426950408889634f;
  const int pos = seq + g;
  float m0 = -1e30f, m1 = -1e30f, l0, l1;
#if VFH
  float yb0 = 135.f - (m0 * sc - LB), yb1 = 135.f - (m1 * sc - LB);
#endif
  float o[36], sa[32], sb[32];
#pragma unroll
  for (int n = 0; n < 36; ++n) o[n] = 0.f;
#pragma unroll
  for (int v = 0; v < NVH; ++v)
    *reinterpret_cast<uint32_t*>(Vh + (v * 2 + hl) * H_TILE + 4096 + 4 * (tid & 127)) = 0x38383838u;
  const uint64_t kdesc0 = gdesc(smem_u32(Ks) + 64 * hl, 16, 1024, 1);
  const uint64_t vdesc0 = gdesc(smem_u32(Vh) + hl * H_TILE, 16, 1024, 1);
  uint32_t kd_lo = (uint32_t)kdesc0, kd_hi = (uint32_t)(kdesc0 >> 32);
  const uint64_t vt0 = gdesc(smem_u32(Vh) + hl * H_TILE, 16, 512, 2);
  uint32_t vt_lo = (uint32_t)vt0, vt_hi = (uint32_t)(vt0 >> 32);
  auto qk = [&](int i, float* S) {
    const uint32_t kdl = kd_lo + (uint32_t)((i % NS) * (KV_STAGE >> 4));
    const uint64_t kd = mkdesc(kdl, kd_hi);
    wg_fence();
    wg_qk(S, qa[0], kd, 0);
    wg_qk(S, qa[1], mkdesc(kdl + 2, kd_hi), 1);
    wg_commit();
  };
  if (ntiles > 0) {
#if VFH
    if constexpr (WS) mb_wait_ws(mb_full, 0); else if (MB) mb_wait(mb_full, 0); else wait_group<NS - 2>();
#else
    if (MB) mb_wait(mb_full, 0); else wait_group<NS - 2>();
#endif
    fence_async();
    if (!MB) __syncthreads();
    if (OVL) qk(0, sa);
    convert(0);
    if (OVL) wg_wait<0>();
  }
  auto step = [&](int i, float* Sc, float* Sn, auto first) {
    if constexpr (MB) {
#if VFH
      if (i + 1 < ntiles) { if constexpr (WS) mb_wait_ws(mb_full + 8 * ((i + 1) % NS), ((i + 1) / NS) & 1); else mb_wait(mb_full + 8 * ((i + 1) % NS), ((i + 1) / NS) & 1); }
#else
      if (i + 1 < ntiles) mb_wait(mb_full + 8 * ((i + 1) % NS), ((i + 1) / NS) & 1);
#endif
      fence_async();
      wg_bar(1 + hl);
#if VFH
      if constexpr (!WS) {
#endif
      if (i + NS - 1 < ntiles) {
        if (i >= 1) mb_wait(mb_empty + 8 * ((i - 1) % NS), ((i - 1) / NS) & 1);
        issue(i + NS - 1);
      }
      if (i + NS - 1 + PD < ntiles) issue_pages(i + NS - 1 + PD);
      if (i + NS - 1 < ntiles) mb_cp_arrive(mb_full + 8 * ((i + NS - 1) % NS));
#if VFH
      }
#endif
    } else {
    wait_group<NS - 3>();
    fence_async();
    __syncthreads();
    {
      if (i + NS - 1 < ntiles) issue(i + NS - 1);
      if (i + NS - 1 + PD < ntiles) issue_pages(i + NS - 1 + PD);
    }
    commit();
    }
    const bool next = i + 1 < ntiles;
    if (OVL && next) qk(i + 1, Sn);
    if (!OVL) qk(i, Sc);
    if (!OVL && next) convert(i + 1);
    if (!OVL) { wg_wait<0>(); reg_fence(Sc); reg_fence36(o); }
    if (MB) { __syncwarp(); if (lane == 0) mb_arrive(mb_empty + 8 * (i % NS)); }
    const int t0 = start + i * BN;
    if (t0 + BN > min(end, seq + 1)) {
#pragma unroll
      for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int key = t0 + 8 * j + 2 * t4 + e;
          if (!(key < end && key <= pos)) { Sc[4 * j + e] = -INFINITY; Sc[4 * j + 2 + e] = -INFINITY; }
        }
    }
#if VFH
    float a0 = 1.f, a1 = 1.f;
    bool rs;
    uint32_t y[8], z[8];
    if constexpr (decltype(first)::value) {
      float mx0 = m0, mx1 = m1;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        mx0 = fmaxf(mx0, fmaxf(Sc[4 * j], Sc[4 * j + 1]));
        mx1 = fmaxf(mx1, fmaxf(Sc[4 * j + 2], Sc[4 * j + 3]));
      }
      const float bs0 = m0 * sc - LB, bs1 = m1 * sc - LB;
      rs = !__all_sync(0xffffffffu, fmaxf(fmaf(mx0, sc, -bs0), fmaf(mx1, sc, -bs1)) <= 8.75f);
      if (rs) {
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        a0 = ex2((m0 - mx0) * sc); a1 = ex2((m1 - mx1) * sc);
        m0 = mx0; m1 = mx1;
      }
      yb0 = 135.f - (m0 * sc - LB); yb1 = 135.f - (m1 * sc - LB);
#pragma unroll
      for (int j = 0; j < 8; ++j) { y[j] = e4m3_codes2(Sc[4 * j], Sc[4 * j + 1], sc, yb0); z[j] = e4m3_codes2(Sc[4 * j + 2], Sc[4 * j + 3], sc, yb1); }
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) { y[j] = e4m3_codes2(Sc[4 * j], Sc[4 * j + 1], sc, yb0); z[j] = e4m3_codes2(Sc[4 * j + 2], Sc[4 * j + 3], sc, yb1); }
      uint32_t ov = hmax2(y[0], z[0]);
#pragma unroll
      for (int j = 1; j < 8; ++j) ov = hmax2(ov, hmax2(y[j], z[j]));
      rs = __any_sync(0xffffffffu, ((ov + 0x27812781u) & 0x80008000u) != 0u);
      if (rs) {
        uint32_t r0 = y[0], r1 = z[0];
#pragma unroll
        for (int j = 1; j < 8; ++j) { r0 = hmax2(r0, y[j]); r1 = hmax2(r1, z[j]); }
        float u0 = h2maxf(r0), u1 = h2maxf(r1);
        u0 = fmaxf(u0, __shfl_xor_sync(0xffffffff, u0, 1)); u0 = fmaxf(u0, __shfl_xor_sync(0xffffffff, u0, 2));
        u1 = fmaxf(u1, __shfl_xor_sync(0xffffffff, u1, 1)); u1 = fmaxf(u1, __shfl_xor_sync(0xffffffff, u1, 2));
        const float d0 = fminf(0.f, 135.f + LB - u0), d1 = fminf(0.f, 135.f + LB - u1);
        yb0 += d0; yb1 += d1;
        const uint32_t e0 = h2dup(d0), e1 = h2dup(d1);
#pragma unroll
        for (int j = 0; j < 8; ++j) { y[j] = hmax2(hadd2(y[j], e0), 0x58005800u); z[j] = hmax2(hadd2(z[j], e1), 0x58005800u); }
        a0 = ex2(d0); a1 = ex2(d1);
      }
    }
#else
    float mx0 = m0, mx1 = m1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      mx0 = fmaxf(mx0, fmaxf(Sc[4 * j], Sc[4 * j + 1]));
      mx1 = fmaxf(mx1, fmaxf(Sc[4 * j + 2], Sc[4 * j + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
    const float a0 = ex2((m0 - mx0) * sc), a1 = ex2((m1 - mx1) * sc);
    m0 = mx0; m1 = mx1;
    const bool rs = true;
    const float bs0 = mx0 * sc - 8.f, bs1 = mx1 * sc - 8.f;
#endif
    uint32_t pa[2][4];
#if VFH
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int hi = 0; hi < 2; ++hi) {
        const int j0 = 4 * kk + 2 * hi, j1 = j0 + 1;
        pa[kk][2 * hi] = __byte_perm(y[j0], y[j1], 0x6420);
        pa[kk][2 * hi + 1] = __byte_perm(z[j0], z[j1], 0x6420);
      }
#else
    float pf[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float p0 = ex2(fmaf(Sc[4 * j], sc, -bs0)), p1 = ex2(fmaf(Sc[4 * j + 1], sc, -bs0));
      const float p2 = ex2(fmaf(Sc[4 * j + 2], sc, -bs1)), p3 = ex2(fmaf(Sc[4 * j + 3], sc, -bs1));
      pf[j][0] = p0; pf[j][1] = p1; pf[j][2] = p2; pf[j][3] = p3;
    }
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int hi = 0; hi < 2; ++hi) {
        const int j0 = 4 * kk + 2 * hi, j1 = j0 + 1;
#pragma unroll
        for (int r2 = 0; r2 < 2; ++r2) {
          uint16_t lo, hw;
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(pf[j0][2 * r2 + 1]), "f"(pf[j0][2 * r2]));
          asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hw) : "f"(pf[j1][2 * r2 + 1]), "f"(pf[j1][2 * r2]));
          pa[kk][2 * hi + r2] = (uint32_t)lo | ((uint32_t)hw << 16);
        }
      }
#endif
    if (OVL) { if (next) wg_wait<1>(); else wg_wait<0>(); }
if (rs) {
#pragma unroll
    for (int n = 0; n < 8; ++n) { o[4 * n] *= a0; o[4 * n + 1] *= a0; o[4 * n + 2] *= a1; o[4 * n + 3] *= a1; }
    o[32] *= a0; o[33] *= a0; o[34] *= a1; o[35] *= a1;
}
    const uint32_t vtl = vt_lo + (uint32_t)((i % NVH) * 2 * (H_TILE >> 4));
    const uint64_t vt = mkdesc(vtl, vt_hi);
    wg_fence();
    wg_pv72(o, pa[0], vt);
    wg_pv72(o, pa[1], mkdesc(vtl + 2, vt_hi));
    wg_commit();
    if (OVL && next) convert(i + 1);
    wg_wait<0>();
    pin_a2(pa);
    reg_fence36(o);
  };
  if (OVL) {
    for (int i = 0; i < ntiles; i += 2) {
      step(i, sa, sb, std::true_type{});
      if (i + 1 < ntiles) step(i + 1, sb, sa, std::true_type{});
    }
  } else {
#if VFH
    if (ntiles > 0) step(0, sa, sa, std::true_type{});
    if (ntiles > 1) step(1, sa, sa, std::false_type{});
    for (int i = 2; i < ntiles; i += 2) {
      step(i, sa, sa, std::false_type{});
      if (i + 1 < ntiles) step(i + 1, sa, sa, std::false_type{});
    }
#else
    for (int i = 0; i < ntiles; i += 2) {
      step(i, sa, sa, std::true_type{});
      if (i + 1 < ntiles) step(i + 1, sa, sa, std::true_type{});
    }
#endif
  }
  wg_wait<0>();
  reg_fence36(o);
  if (PDL) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  l0 = o[32]; l1 = o[34];
  const float vs = vscale[0];
  const float r0 = l0 > 0.f ? vs * rcp_fast(l0) : 0.f, r1 = l1 > 0.f ? vs * rcp_fast(l1) : 0.f;
  {
    const bool k0 = l0 > 0.f, k1 = l1 > 0.f;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      o[4 * n] = k0 ? o[4 * n] : 0.f; o[4 * n + 1] = k0 ? o[4 * n + 1] : 0.f; o[4 * n + 2] = k1 ? o[4 * n + 2] : 0.f; o[4 * n + 3] = k1 ? o[4 * n + 3] : 0.f;
    }
  }
  const int64_t dst0 = ((int64_t)(b * 8 + g) * hq + h * 8 + 2 * w) * nsplit + s;
  const int64_t dst1 = dst0 + nsplit;
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    *reinterpret_cast<float2*>(mid_o + dst0 * 64 + 8 * n + 2 * t4) = make_float2(o[4 * n] * r0, o[4 * n + 1] * r0);
    *reinterpret_cast<float2*>(mid_o + dst1 * 64 + 8 * n + 2 * t4) = make_float2(o[4 * n + 2] * r1, o[4 * n + 3] * r1);
  }
  if (t4 == 0) {
#if VFH
    mid_lse[dst0] = l0 > 0.f ? 135.f - yb0 + lg2_fast(l0) : -INFINITY;
    mid_lse[dst1] = l1 > 0.f ? 135.f - yb1 + lg2_fast(l1) : -INFINITY;
#else
    mid_lse[dst0] = l0 > 0.f ? m0 * sc + lg2_fast(l0) - 8.f : -INFINITY;
    mid_lse[dst1] = l1 > 0.f ? m1 * sc + lg2_fast(l1) - 8.f : -INFINITY;
#endif
    if ((tail & 0x8000) && s == st_pieces - 1)
      for (int u = st_pieces; u < nsplit; ++u) { mid_lse[dst0 - s + u] = -INFINITY; mid_lse[dst1 - s + u] = -INFINITY; }
  }
}
#if VFH
template <bool PDL, int NS, int MODE, int MINB, bool OVL, bool TL = false, bool VT = false, bool RX = false>
#else
template <bool PDL, int NS, int MODE, int MINB, bool OVL, bool TL = false, bool VT = false>
#endif
static int64_t run(int64_t q, int64_t kc, int64_t vc, int64_t pt, int64_t sl, int64_t ks, int64_t vs, int64_t mo,
                   int64_t ml, double qk_scale, int64_t stride_pt, int64_t batch, int64_t hq, int64_t hkv,
#if VFH
                   int64_t nsplit, int64_t ps, int64_t stream, bool occ, int64_t xa = 0, int64_t xl = 0, int64_t xc = 0,
                   int64_t xq = 0, int64_t xo = 0, int64_t xs = 0, int64_t xg = 0, double xe = 0.0) {
  auto kern = vfull_kernel<PDL, NS, MODE, MINB, OVL, TL, VT, RX>;
#else
                   int64_t nsplit, int64_t ps, int64_t stream, bool occ) {
  auto kern = vfull_kernel<PDL, NS, MODE, MINB, OVL, TL, VT>;
#endif
  constexpr int SM = smem_of<NS>();
  if (occ) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
    cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    int n = 0;
#if VFH
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, MODE >= 200 ? NT + 128 : NT, SM);
#else
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, NT, SM);
#endif
    return n;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = ((ps >> 16) & 0x8000) ? dim3((unsigned)((ps >> 16) & 0x7fff), 1, hkv / 2)
                                      : dim3(batch, nsplit, hkv / 2);
#if VFH
  cfg.blockDim = dim3(MODE >= 200 ? NT + 128 : NT);
#else
  cfg.blockDim = dim3(NT);
#endif
  cfg.dynamicSmemBytes = SM;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = PDL ? 1 : 0;
  cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)q, (const uint8_t*)kc, (const uint8_t*)vc, (const int*)pt,
                     (const int*)sl, (const float*)ks, (const float*)vs, (float*)mo, (float*)ml, (float)qk_scale,
#if VFH
                     (int)stride_pt, (int)hq, (int)hkv, (int)nsplit, __builtin_ctz((unsigned)(ps & 0xffff)), (int)(ps >> 16),
                     (float*)xa, (float*)xl, (int*)xc, (const uint16_t*)xq, (uint16_t*)xo, (int)xs, (int)xg, (float)xe);
#else
                     (int)stride_pt, (int)hq, (int)hkv, (int)nsplit, __builtin_ctz((unsigned)(ps & 0xffff)), (int)(ps >> 16));
#endif
  return 0;
}
""")
SRC = {
    "dense_cublaslt_host": r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
static cublasLtHandle_t H = nullptr;
struct Descs { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; };
static Descs make(int m, int n, int k, int layout) {
  if (!H) cublasLtCreate(&H);
  Descs d;
  cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  cublasOperation_t ta = (layout & 1) == 0 ? CUBLAS_OP_T : CUBLAS_OP_N, tb = CUBLAS_OP_N;
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
  cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
  if ((layout & 1) == 0) cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, k, n, k);
  else cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, n, k, n);
  cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, k, m, k);
  cublasLtMatrixLayoutCreate(&d.c, (layout & 2) ? CUDA_R_32F : CUDA_R_16BF, n, m, n);
  return d;
}
static void destroy(Descs& d) {
  cublasLtMatrixLayoutDestroy(d.a); cublasLtMatrixLayoutDestroy(d.b); cublasLtMatrixLayoutDestroy(d.c);
  cublasLtMatmulDescDestroy(d.op);
}
static const cublasLtMatmulAlgoConfigAttributes_t CFG_ATTR[9] = {
    CUBLASLT_ALGO_CONFIG_ID, CUBLASLT_ALGO_CONFIG_TILE_ID, CUBLASLT_ALGO_CONFIG_STAGES_ID, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
    CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,
    CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};
static const size_t CFG_SIZE[9] = {4, 4, 4, 4, 4, 4, 4, 2, 2};
bool lt_pin_run(torch::Tensor x, torch::Tensor a, torch::Tensor out, torch::Tensor ws, int64_t layout, std::vector<int64_t> cfg) {
  const int m = x.size(0), k = x.size(1), n = out.size(1);
  Descs d = make(m, n, k, layout);
  cudaDataType_t ct = (layout & 2) ? CUDA_R_32F : CUDA_R_16BF;
  cublasLtMatmulAlgo_t al;
  bool ok = cublasLtMatmulAlgoInit(H, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, ct, ct, (int)cfg[0], &al) == CUBLAS_STATUS_SUCCESS;
  for (int i = 1; ok && i < 9; ++i) {
    if (cfg[i] < 0) continue;
    uint64_t v = (uint64_t)cfg[i];
    ok = cublasLtMatmulAlgoConfigSetAttribute(&al, CFG_ATTR[i], &v, CFG_SIZE[i]) == CUBLAS_STATUS_SUCCESS;
  }
  cublasLtMatmulHeuristicResult_t chk;
  ok = ok && cublasLtMatmulAlgoCheck(H, d.op, d.a, d.b, d.c, d.c, &al, &chk) == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= (size_t)ws.numel();
  float one = 1.f, zero = 0.f;
  ok = ok && cublasLtMatmul(H, d.op, &one, a.data_ptr(), d.a, x.data_ptr(), d.b, &zero, out.data_ptr(), d.c, out.data_ptr(), d.c,
                            &al, ws.data_ptr(), ws.numel(), at::cuda::getCurrentCUDAStream()) == CUBLAS_STATUS_SUCCESS;
  destroy(d);
  return ok;
}
bool lt_auto_run(torch::Tensor x, torch::Tensor a, torch::Tensor out, torch::Tensor ws, int64_t layout) {
  Descs d = make(x.size(0), out.size(1), x.size(1), layout);
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  const size_t cap = ws.numel();
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &cap, sizeof(cap));
  cublasLtMatmulHeuristicResult_t r;
  int got = 0;
  bool ok = cublasLtMatmulAlgoGetHeuristic(H, d.op, d.a, d.b, d.c, d.c, pref, 1, &r, &got) == CUBLAS_STATUS_SUCCESS && got > 0;
  float one = 1.f, zero = 0.f;
  ok = ok && cublasLtMatmul(H, d.op, &one, a.data_ptr(), d.a, x.data_ptr(), d.b, &zero, out.data_ptr(), d.c, out.data_ptr(), d.c,
                            &r.algo, ws.data_ptr(), ws.numel(), at::cuda::getCurrentCUDAStream()) == CUBLAS_STATUS_SUCCESS;
  cublasLtMatmulPreferenceDestroy(pref);
  destroy(d);
  return ok;
}
#include <cstring>
""",
        "dense_small_t": r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
namespace s21xa {
constexpr int O_L2PF_STAGES = 1;
__device__ __forceinline__ void mbar_init(uint32_t b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(c) : "memory"); }
__device__ __forceinline__ void mbar_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory"); }
__device__ __forceinline__ void mbar_expect(uint32_t b, uint32_t n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}" ::"r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
__device__ __forceinline__ uint32_t fix(uint32_t v) {
  uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(v), "r"(0x87FF87FFu), "r"(0x38003800u)); return r;
}
__device__ __forceinline__ void ldsm4(uint32_t* a, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <int KC, int XBOX>
__device__ __forceinline__ void copy_x(const CUtensorMap* tx, uint32_t dst, uint32_t full, int i, int d3) {
  if (d3) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                 ::"r"(dst), "l"(tx), "r"(0), "r"(0), "r"(i * (KC / 64)), "r"(full) : "memory");
    return;
  }
#pragma unroll
  for (int b = 0; b < KC / 64; ++b)
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 ::"r"(dst + b * XBOX), "l"(tx), "r"(i * KC + b * 64), "r"(0), "r"(full) : "memory");
}
template <int KC, int ST, int WB, int XB, int XBOX, int XE = XB>
__device__ __forceinline__ void issue(const CUtensorMap* tx, const uint4* Wc, uint32_t bar0, uint32_t base, int i, int NCTA, uint64_t pol, int d3) {
  const int s = i % ST;
  const uint32_t full = bar0 + 8 * s, dst = base + s * (XB + WB);
  mbar_expect(full, XE + WB);
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst + XB), "l"(Wc + (size_t)i * NCTA * (WB / 16)), "r"(WB), "r"(full), "l"(pol) : "memory");
  copy_x<KC, XBOX>(tx, dst, full, i, d3);
}
template <int KC, int ST, int WB, int XB, int XBOX, int XE = XB>
__device__ __forceinline__ void issue_w(const uint4* Wc, uint32_t bar0, uint32_t base, int i, int NCTA, uint64_t pol) {
  const int s = i % ST;
  const uint32_t full = bar0 + 8 * s, dst = base + s * (XB + WB);
  mbar_expect(full, XE + WB);
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst + XB), "l"(Wc + (size_t)i * NCTA * (WB / 16)), "r"(WB), "r"(full), "l"(pol) : "memory");
}
template <int KC, int ST, int WB, int XB, int XBOX, int XE = XB>
__device__ __forceinline__ void issue_x(const CUtensorMap* tx, uint32_t bar0, uint32_t base, int i, int d3) {
  const int s = i % ST;
  const uint32_t full = bar0 + 8 * s, dst = base + s * (XB + WB);
  copy_x<KC, XBOX>(tx, dst, full, i, d3);
}
template <int RT, int CW, int KS, int KC, int ST, int NESC, int TT, bool EB, bool EBAL = false, int LZ = 0, int PW = 0, bool XH = false, int PF = 0>
__global__ void __launch_bounds__((CW + 1 + NESC) * 32, 2) xa(const __grid_constant__ CUtensorMap tx, const uint4* __restrict__ W,
    const float* __restrict__ rsc, const int* __restrict__ eoff, const int4* __restrict__ etab, const __nv_bfloat16* __restrict__ xg,
    __nv_bfloat16* __restrict__ out, int m, int N, int K, const int* __restrict__ gmap,
    const float* __restrict__ lzw, float* __restrict__ lzss, int d3) {
  constexpr int R = 8 * RT * CW / KS, TOK = 16 * TT, SPW = KC / (16 * KS), NCH = RT * SPW / 8, SPC = 8 / RT;
  constexpr int WB = R * KC * 3 / 2, XBOX = TOK * 128, XB = (KC / 64) * XBOX, STAGE = XB + WB, RP = R + (24 - R % 16) % 16;
  static_assert(CW % KS == 0 && SPW % 2 == 0 && (RT * SPW) % 8 == 0 && RT >= 1 && RT <= 4 && STAGE % 1024 == 0, "geometry");
  extern __shared__ __align__(16) uint8_t raw[];
  __shared__ __align__(8) uint64_t bars[2 * ST];
  __shared__ __align__(16) float red[KS > 1 ? KS - 1 : 1][TOK][RP];
  __shared__ __align__(16) float corr[NESC > 0 ? TOK : 1][RP];
  __shared__ float s_lz[LZ ? CW / KS : 1][LZ ? TOK : 1];
  const uint32_t base = ((uint32_t)__cvta_generic_to_shared(raw) + 1023u) & ~1023u;
  const uint8_t* ring = raw + (base - (uint32_t)__cvta_generic_to_shared(raw));
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, cta = blockIdx.x, NCTA = gridDim.x, NS = K / KC, n0 = cta * R;
  const uint32_t bar0 = (uint32_t)__cvta_generic_to_shared(bars);
  uint64_t pol = 0;
  const uint4* Wc = W + (size_t)cta * (WB / 16);
  if (warp == CW && lane == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tx) : "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    for (int s = 0; s < ST; ++s) mbar_init(bar0 + 8 * s, 1);
    for (int s = 0; s < ST; ++s) mbar_init(bar0 + 8 * (ST + s), CW * 32);
    fence_init();
    const int P = NS < ST ? NS : ST;
    const int PWS = (PW > 0 && PW < P) ? PW : P;
    for (int i = 0; i < PWS; ++i) issue_w<KC, ST, WB, XB, XBOX, (XH ? XB / 2 : XB)>(Wc, bar0, base, i, NCTA, pol);
    for (int i = PWS; i < NS && i < PWS + PF; ++i)
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(Wc + (size_t)i * NCTA * (WB / 16)), "r"(WB) : "memory");
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int i = PWS; i < P; ++i) issue_w<KC, ST, WB, XB, XBOX, (XH ? XB / 2 : XB)>(Wc, bar0, base, i, NCTA, pol);
    for (int i = 0; i < P; ++i) issue_x<KC, ST, WB, XB, XBOX>(&tx, bar0, base, i, d3);
  }
  __syncthreads();
  if (warp == CW) {
    if (lane == 0)
      for (int i = ST; i < NS; ++i) {
        mbar_wait(bar0 + 8 * (ST + i % ST), ((i / ST) - 1) & 1);
        issue<KC, ST, WB, XB, XBOX, (XH ? XB / 2 : XB)>(&tx, Wc, bar0, base, i, NCTA, pol, d3);
      }
    __syncwarp();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  } else if (warp < CW) {
    const int rg = warp / KS, kp = warp % KS, g = lane >> 2, t = lane & 3;
    float acc[TT][RT][4];
    float rs[RT][2];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) { rs[rt][0] = rsc[n0 + rg * 8 * RT + rt * 8 + 2 * t]; rs[rt][1] = rsc[n0 + rg * 8 * RT + rt * 8 + 2 * t + 1]; }
    float lw[LZ ? RT : 1][2];
    if constexpr (LZ != 0) {
#pragma unroll
      for (int rt = 0; rt < RT; ++rt) { lw[rt][0] = lzw[n0 + rg * 8 * RT + rt * 8 + 2 * t]; lw[rt][1] = lzw[n0 + rg * 8 * RT + rt * 8 + 2 * t + 1]; }
    }
#pragma unroll
    for (int a = 0; a < TT; ++a)
#pragma unroll
      for (int b = 0; b < RT; ++b)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
    for (int i = 0; i < NS; ++i) {
      const int s = i % ST;
      mbar_wait(bar0 + 8 * s, (i / ST) & 1);
      const uint32_t xs = base + s * STAGE;
      const uint4* wp = reinterpret_cast<const uint4*>(ring + s * STAGE + XB) + warp * (NCH * 96);
      if constexpr (RT == 3) {
        uint32_t a[2][TT][4];
#pragma unroll
        for (int ch = 0; ch < NCH; ++ch) {
          uint32_t u[12], b[4][4];
#pragma unroll
          for (int v = 0; v < 3; ++v) {
            const uint4 q = wp[(ch * 3 + v) * 32 + lane];
            u[4 * v] = q.x; u[4 * v + 1] = q.y; u[4 * v + 2] = q.z; u[4 * v + 3] = q.w;
          }
#pragma unroll
          for (int ql = 0; ql < 4; ++ql) {
            const uint32_t La = u[3 * ql], Lb = u[3 * ql + 1], Nq = u[3 * ql + 2], rot = (Nq >> 4) | (Nq << 28);
            b[ql][0] = fix(prmt(La, Nq, 0x5140)); b[ql][1] = fix(prmt(La, Nq, 0x7362));
            b[ql][2] = fix(prmt(Lb, rot, 0x5140)); b[ql][3] = fix(prmt(Lb, rot, 0x7362));
          }
#pragma unroll
          for (int ql = 0; ql < 4; ++ql) {
            const int gi = 4 * ch + ql, p = gi / 3, rt = gi % 3;
            if (rt == 0) {
#pragma unroll
              for (int jp = 0; jp < 2; ++jp) {
                const int kl = kp * (KC / KS) + 16 * (2 * p + jp);
#pragma unroll
                for (int tt = 0; tt < TT; ++tt) {
                  const int row = tt * 16 + (lane & 15), c = ((kl & 63) >> 3) + (lane >> 4);
                  ldsm4(a[jp][tt], xs + (kl >> 6) * XBOX + row * 128 + ((c ^ (row & 7)) << 4));
                }
              }
            }
#pragma unroll
            for (int jp = 0; jp < 2; ++jp)
#pragma unroll
              for (int tt = 0; tt < TT; ++tt) mma16816(acc[tt][rt], a[jp][tt], b[ql][2 * jp], b[ql][2 * jp + 1]);
          }
        }
      } else {
#pragma unroll
      for (int ch = 0; ch < NCH; ++ch) {
        uint32_t u[12], b[4][4];
#pragma unroll
        for (int v = 0; v < 3; ++v) {
          const uint4 q = wp[(ch * 3 + v) * 32 + lane];
          u[4 * v] = q.x; u[4 * v + 1] = q.y; u[4 * v + 2] = q.z; u[4 * v + 3] = q.w;
        }
#pragma unroll
        for (int ql = 0; ql < 4; ++ql) {
          const uint32_t La = u[3 * ql], Lb = u[3 * ql + 1], Nq = u[3 * ql + 2], rot = (Nq >> 4) | (Nq << 28);
          b[ql][0] = fix(prmt(La, Nq, 0x5140)); b[ql][1] = fix(prmt(La, Nq, 0x7362));
          b[ql][2] = fix(prmt(Lb, rot, 0x5140)); b[ql][3] = fix(prmt(Lb, rot, 0x7362));
        }
#pragma unroll
        for (int sl = 0; sl < SPC; ++sl) {
          const int j = ch * SPC + sl, kl = kp * (KC / KS) + 16 * j, jp = j & 1;
          uint32_t a[TT][4];
#pragma unroll
          for (int tt = 0; tt < TT; ++tt) {
            const int row = tt * 16 + (lane & 15), c = ((kl & 63) >> 3) + (lane >> 4);
            ldsm4(a[tt], xs + (kl >> 6) * XBOX + row * 128 + ((c ^ (row & 7)) << 4));
          }
#pragma unroll
          for (int rt = 0; rt < RT; ++rt) {
            const int q = (j >> 1) * RT + rt - 4 * ch;
#pragma unroll
            for (int tt = 0; tt < TT; ++tt) mma16816(acc[tt][rt], a[tt], b[q][2 * jp], b[q][2 * jp + 1]);
          }
        }
      }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      mbar_arrive(bar0 + 8 * (ST + s));
    }
    if constexpr (KS > 1) {
      if (kp > 0) {
#pragma unroll
        for (int tt = 0; tt < TT; ++tt)
#pragma unroll
          for (int rt = 0; rt < RT; ++rt)
#pragma unroll
            for (int h = 0; h < 2; ++h)
              *reinterpret_cast<float2*>(&red[kp - 1][tt * 16 + g + 8 * h][rg * 8 * RT + rt * 8 + 2 * t]) = make_float2(acc[tt][rt][2 * h], acc[tt][rt][2 * h + 1]);
      }
    }
    if constexpr (KS > 1 || NESC > 0) asm volatile("bar.sync 1, %0;" ::"r"((CW + NESC) * 32) : "memory");
    if (kp == 0) {
      float lsq[2] = {0.f, 0.f};
#pragma unroll
      for (int tt = 0; tt < TT; ++tt)
#pragma unroll
        for (int rt = 0; rt < RT; ++rt)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int tok = tt * 16 + g + 8 * h, row = rg * 8 * RT + rt * 8 + 2 * t;
            float v0 = acc[tt][rt][2 * h], v1 = acc[tt][rt][2 * h + 1];
#pragma unroll
            for (int p = 1; p < KS; ++p) { const float2 o = *reinterpret_cast<const float2*>(&red[p - 1][tok][row]); v0 += o.x; v1 += o.y; }
            v0 *= rs[rt][0]; v1 *= rs[rt][1];
            if constexpr (NESC > 0) { v0 += corr[tok][row]; v1 += corr[tok][row + 1]; }
            if constexpr (LZ != 0) { lsq[h] = fmaf(v0, v0, lsq[h]); lsq[h] = fmaf(v1, v1, lsq[h]); v0 *= lw[rt][0]; v1 *= lw[rt][1]; }
            if constexpr (EBAL) {
              if (tok < m) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * N + gmap[(n0 + row) >> 2] * 4 + (row & 3)) = __floats2bfloat162_rn(v0, v1);
            } else {
              if (tok < m) *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tok * N + n0 + row) = __floats2bfloat162_rn(v0, v1);
            }
          }
      if constexpr (LZ != 0) {
        static_assert(TT == 1 && !EBAL, "lane tokens are g and g + 8, with rows stored in order");
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) { lsq[0] += __shfl_xor_sync(~0u, lsq[0], o); lsq[1] += __shfl_xor_sync(~0u, lsq[1], o); }
        if (t == 0) { s_lz[rg][g] = lsq[0]; s_lz[rg][g + 8] = lsq[1]; }
        asm volatile("bar.sync 2, %0;" ::"n"((CW / KS) * 32) : "memory");
        if (rg == 0 && lane < TOK && lane < m) {
          float s = s_lz[0][lane];
#pragma unroll
          for (int w = 1; w < CW / KS; ++w) s += s_lz[w][lane];
          asm volatile("red.global.add.f32 [%0], %1;" ::"l"(lzss + lane * 32), "f"(s) : "memory");
        }
      }
    }
  } else if constexpr (NESC > 0) {
    const int ew = warp - CW - 1;
    for (int i = lane; i < TOK * R; i += 32) if ((i % R) % NESC == ew) corr[i / R][i % R] = 0.f;
    __syncwarp();
    const int e1 = eoff[cta + 1];
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if constexpr (EB) {
      for (int e0 = eoff[cta]; e0 < e1; e0 += 32) {
        const int4 mine = e0 + lane < e1 ? __ldg(&etab[e0 + lane]) : make_int4(0, 0, 0, 0);
        const int nb = e1 - e0 < 32 ? e1 - e0 : 32;
        for (int j0 = 0; j0 < nb; j0 += 8) {
          float xv[8], dv[8];
          int r[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int ex = __shfl_sync(0xffffffffu, mine.x, j0 + j), ey = __shfl_sync(0xffffffffu, mine.y, j0 + j);
            const int ez = __shfl_sync(0xffffffffu, mine.z, j0 + j), ew_ = __shfl_sync(0xffffffffu, mine.w, j0 + j);
            r[j] = (j0 + j < nb && ex % NESC == ew && lane < m) ? ex : -1;
            xv[j] = r[j] >= 0 ? __bfloat162float(__ldg(&xg[(size_t)lane * K + ey])) : 0.f;
            dv[j] = __int_as_float(ez) - __int_as_float(ew_);
          }
#pragma unroll
          for (int j = 0; j < 8; ++j) if (r[j] >= 0) corr[lane][r[j]] += xv[j] * dv[j];
        }
      }
    } else {
      for (int e = eoff[cta]; e < e1; ++e) {
        const int4 en = etab[e];
        if (en.x % NESC != ew) continue;
        if (lane < m) corr[lane][en.x] += __bfloat162float(xg[(size_t)lane * K + en.y]) * (__int_as_float(en.z) - __int_as_float(en.w));
      }
    }
    asm volatile("bar.arrive 1, %0;" ::"r"((CW + NESC) * 32) : "memory");
  }
}
static CUtensorMap tmap_x(const torch::Tensor& x, int tok, int kc, bool d3) {
  static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q);
  }
  CUtensorMap mp;
  cuuint64_t dims[3] = {(cuuint64_t)x.size(1), (cuuint64_t)x.size(0), 1};
  cuuint64_t strides[2] = {(cuuint64_t)x.size(1) * 2, 128};
  cuuint32_t box[3] = {64, (cuuint32_t)tok, (cuuint32_t)kc / 64}, es[3] = {1, 1, 1};
  if (d3) { dims[2] = dims[0] / 64; dims[0] = 64; }
  enc(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, d3 ? 3 : 2, x.data_ptr(), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return mp;
}
template <int RT, int CW, int KS, int KC, int ST, int NESC, int TT, bool EB, bool EBAL, int LZ, int PW = 0, bool XH = false, int PF = 0>
static void launch(const torch::Tensor& x, const torch::Tensor& W, const torch::Tensor& rsc, const torch::Tensor& eoff,
                                   const torch::Tensor& etab, torch::Tensor& out, const torch::Tensor& gmap, bool pdl,
                                   const float* lzw, float* lzss, bool d3) {
  auto kern = xa<RT, CW, KS, KC, ST, NESC, TT, EB, EBAL, LZ, PW, XH, PF>;
  constexpr int R = 8 * RT * CW / KS, TOK = 16 * TT, STAGE = R * KC * 3 / 2 + (KC / 64) * TOK * 128, NTH = (CW + 1 + NESC) * 32;
  const int smem = ST * STAGE + 1024;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    init = true;
  }
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  const CUtensorMap tx = tmap_x(x, XH ? TOK / 2 : TOK, KC, d3);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / R);
  cfg.blockDim = dim3(NTH);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, tx, (const uint4*)W.data_ptr(), (const float*)rsc.data_ptr(),
      (const int*)eoff.data_ptr(), (const int4*)etab.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), m, N, K,
      EBAL ? (const int*)gmap.data_ptr() : nullptr, lzw, lzss, (int)d3);
}
void xa_run(torch::Tensor x, torch::Tensor W, torch::Tensor rsc, torch::Tensor eoff, torch::Tensor etab, torch::Tensor out,
                            int64_t rt, int64_t cw, int64_t ks, int64_t kc, int64_t st, int64_t nesc, int64_t tt, int64_t eb,
                            torch::Tensor gmap, int64_t ebal, int64_t pdl, torch::Tensor lzw, torch::Tensor lzss, int64_t lz, int64_t d3) {
  const bool pw = (pdl & 4) != 0, xh = (pdl & 8) != 0, pf = (pdl & 16) != 0; pdl &= 1;
#define ARMPW(A, B, C, D, E, F, G, H, I) if (pw && rt == A && cw == B && ks == C && kc == D && st == E && nesc == F && tt == G && eb == H && ebal == I) \
  return launch<A, B, C, D, E, F, G, H, I, 0, 2, false>(x, W, rsc, eoff, etab, out, gmap, pdl != 0, nullptr, nullptr, d3 != 0);
#define ARM(A, B, C, D, E, F, G, H, I) if (!pw && rt == A && cw == B && ks == C && kc == D && st == E && nesc == F && tt == G && eb == H && ebal == I) \
  return launch<A, B, C, D, E, F, G, H, I, 0, 0, false>(x, W, rsc, eoff, etab, out, gmap, pdl != 0, nullptr, nullptr, d3 != 0);
  if (pf && pw && rt == 2 && cw == 4 && ks == 2 && kc == 256 && st == 4 && nesc == 2 && tt == 1 && eb == 1 && ebal == 0)
    return launch<2, 4, 2, 256, 4, 2, 1, 1, 0, 0, 2, false, O_L2PF_STAGES>(x, W, rsc, eoff, etab, out, gmap, pdl != 0, nullptr, nullptr, d3 != 0);
  if (lz) {
    if (xh) return launch<2, 4, 2, 256, 4, 2, 1, 0, 0, 1, 0, true>(x, W, rsc, eoff, etab, out, gmap, pdl != 0, (const float*)lzw.data_ptr(), (float*)lzss.data_ptr(), false);
    return launch<2, 4, 2, 256, 4, 2, 1, 0, 0, 1, 0, false>(x, W, rsc, eoff, etab, out, gmap, pdl != 0, (const float*)lzw.data_ptr(), (float*)lzss.data_ptr(), false);
  }
  if (xh && !pw && rt == 2 && cw == 4 && ks == 2 && kc == 256 && st == 4 && nesc == 2 && tt == 1 && eb == 0 && ebal == 0)
    return launch<2, 4, 2, 256, 4, 2, 1, 0, 0, 0, 0, true>(x, W, rsc, eoff, etab, out, gmap, pdl != 0, nullptr, nullptr, d3 != 0);
  if (xh && !pw && rt == 3 && cw == 4 && ks == 4 && kc == 512 && st == 4 && nesc == 2 && tt == 1 && eb == 0 && ebal == 1)
    return launch<3, 4, 4, 512, 4, 2, 1, 0, 1, 0, 0, true>(x, W, rsc, eoff, etab, out, gmap, pdl != 0, nullptr, nullptr, d3 != 0);
  ARM(2, 4, 2, 256, 4, 2, 1, 0, 0)
  ARM(2, 4, 2, 256, 4, 2, 1, 1, 0)
  ARM(2, 4, 2, 256, 4, 2, 2, 0, 0)
  ARM(2, 4, 2, 256, 2, 2, 1, 1, 0)
  ARM(2, 4, 2, 256, 2, 2, 2, 1, 0)
  ARM(3, 4, 4, 512, 4, 2, 1, 0, 1)
  ARM(3, 4, 4, 512, 4, 2, 2, 0, 1)
  ARMPW(2, 4, 2, 256, 4, 2, 1, 1, 0)
}
}
void xa_run(torch::Tensor x, torch::Tensor W, torch::Tensor rsc, torch::Tensor eoff, torch::Tensor etab,
                            torch::Tensor out, int64_t rt, int64_t cw, int64_t ks, int64_t kc, int64_t st, int64_t nesc, int64_t tt,
                            int64_t eb, torch::Tensor gmap, int64_t ebal, int64_t pdl, torch::Tensor lzw,
                            torch::Tensor lzss, int64_t lz, int64_t d3) { return s21xa::xa_run(x, W, rsc, eoff, etab, out, rt, cw,
    ks, kc, st, nesc, tt, eb, gmap, ebal, pdl, lzw, lzss, lz, d3); }
""",
    "dense_t1_gemv": (
        r"""#include <torch/extension.h> // lint: ok E12
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace gemv_t1 {
"""
        + _CU_esc_delta
        + r""" // lint: ok E12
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
  if (warp == NWARP) {
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    int2 mine = make_int2(0, 0);
    if (lane < pmax) mine = __ldg(&tb[lane]);
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    asm volatile("griddepcontrol.wait;" ::: "memory");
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
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float v = ec[r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][NWARP] = v;
    }
    asm volatile("bar.arrive 0, %0;" :: "n"(NTH + 32) : "memory");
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
  asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;
    xv[j][0] = __ldg(reinterpret_cast<const uint4*>(xp));
    xv[j][1] = __ldg(reinterpret_cast<const uint4*>(xp + 8));
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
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
      for (int g = 0; g < 2; ++g) {
        const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, base4);
        const uint32_t hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);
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
  asm volatile("bar.sync 0, %0;" :: "n"(NTH + 32) : "memory");
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}
__device__ __forceinline__ uint4 pf_ldx(const __nv_bfloat16* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ unsigned short pf_ldx1(const __nv_bfloat16* p) {
  unsigned short v;
  asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
  return v;
}
template <int ROWS, int NTH, int K>
__global__ void __launch_bounds__(NTH + 32) cgemv_pf_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,
    const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,
    __nv_bfloat16* __restrict__ out, uint32_t base4) {
  constexpr int PER = K / (16 * NTH);
  constexpr int NWARP = NTH / 32;
  static_assert(PER >= 1, "cgemv: K >= 16 NTH");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NWARP + 1];
  if (warp == NWARP) {
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    int2 mine = make_int2(0, 0);
    if (lane < pmax) mine = __ldg(&tb[lane]);
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    if (base4 == 0xFFFFFFFFu) __trap();
    asm volatile("griddepcontrol.wait;" ::: "memory");
    float ec[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;
    for (int i0 = 0; i0 <= cnt; i0 += 32) {
      const int i = i0 + lane;
      int2 en = mine;
      if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);
      if (i >= 1 && i <= cnt) {
        const float c = __bfloat162float(__ushort_as_bfloat16(pf_ldx1(x + (en.x & 0xFFFF)))) * esc_delta((uint32_t)en.y, base4 & 0xFFu);
        const int rl = en.x >> 16;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) ec[r] += (rl == r) ? c : 0.f;
      }
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float v = ec[r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][NWARP] = v;
    }
    asm volatile("bar.arrive 0, %0;" :: "n"(NTH + 32) : "memory");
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
  if (base4 == 0xFFFFFFFFu) __trap();
  asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;
    xv[j][0] = pf_ldx(xp);
    xv[j][1] = pf_ldx(xp + 8);
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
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
      for (int g = 0; g < 2; ++g) {
        const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, base4);
        const uint32_t hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);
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
  asm volatile("bar.sync 0, %0;" :: "n"(NTH + 32) : "memory");
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}
__device__ __forceinline__ void op_dec(const uint4 l, const uint2 c, uint32_t base4, uint32_t* p) {
  const uint32_t lws[4] = {l.x, l.y, l.z, l.w};
  const uint32_t cws[2] = {c.x, c.y};
#pragma unroll
  for (int g = 0; g < 2; ++g) {
    const uint32_t ha = cg_hib(cws[g] & 0x0F0F0F0Fu, base4), hb = cg_hib((cws[g] >> 4) & 0x0F0F0F0Fu, base4);
    p[4 * g] = __byte_perm(lws[2 * g], ha, 0x5140); p[4 * g + 1] = __byte_perm(lws[2 * g], ha, 0x7362);
    p[4 * g + 2] = __byte_perm(lws[2 * g + 1], hb, 0x5140); p[4 * g + 3] = __byte_perm(lws[2 * g + 1], hb, 0x7362);
  }
}
template <int ROWS, int NTH, int K, bool PF, int MODE, int MINB>
__global__ void __launch_bounds__(NTH + 32, MINB) cgemv_op_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__ C,
    const __nv_bfloat16* __restrict__ x, const int2* __restrict__ etab, int pmax,
    __nv_bfloat16* __restrict__ out, uint32_t base4) {
  constexpr int PER = K / (16 * NTH);
  constexpr int NWARP = NTH / 32;
  constexpr int LR = ROWS == 1 ? 0 : ROWS == 2 ? 1 : ROWS == 4 ? 2 : ROWS == 8 ? 3 : ROWS == 16 ? 4 : 5;
  constexpr bool HOIST = (MODE & 1) != 0, BFLY = (MODE & 4) != 0, ESKIP = (MODE & 8) != 0;
  constexpr bool ET = (MODE & 64) != 0;
  constexpr bool EHIT = ESKIP && !BFLY;
  static_assert(PER >= 1 && (1 << LR) == ROWS, "cgemv_op");
  if constexpr (ET) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NWARP + 1];
  if (warp == NWARP) {
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    int2 mine = make_int2(0, 0);
    if (lane < pmax) mine = __ldg(&tb[lane]);
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    if constexpr (PF) {
      if (base4 == 0xFFFFFFFFu) __trap();
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    float ec[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) ec[r] = 0.f;
    uint32_t hit = 0;
    if (!ESKIP || cnt > 0) {
      for (int i0 = 0; i0 <= cnt; i0 += 32) {
        const int i = i0 + lane;
        int2 en = mine;
        if (i0 > 0) en = (i <= cnt) ? __ldg(&tb[i]) : make_int2(0, 0);
        if (i >= 1 && i <= cnt) {
          const float xk = PF ? __bfloat162float(__ushort_as_bfloat16(pf_ldx1(x + (en.x & 0xFFFF)))) : __bfloat162float(x[en.x & 0xFFFF]);
          const float c = xk * esc_delta((uint32_t)en.y, base4 & 0xFFu);
          const int rl = en.x >> 16;
#pragma unroll
          for (int r = 0; r < ROWS; ++r) ec[r] += (rl == r) ? c : 0.f;
          if constexpr (EHIT) hit |= 1u << rl;
        }
      }
    }
    if constexpr (!ET) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    {
      if constexpr (EHIT) hit = __reduce_or_sync(0xffffffffu, hit);
#pragma unroll
      for (int r = 0; r < ROWS; ++r) {
        float v = ec[r];
        if (!EHIT || ((hit >> r) & 1u)) {
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        }
        if (lane == 0) red[r][NWARP] = v;
      }
    }
    asm volatile("bar.arrive 0, %0;" :: "n"(NTH + 32) : "memory");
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
  uint32_t pw[ROWS][PER][8];
  if constexpr (HOIST) {
    uint32_t xs = 0;
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
      for (int j = 0; j < PER; ++j) {
        op_dec(lw[r][j], cw[r][j], base4, pw[r][j]);
#pragma unroll
        for (int e = 0; e < 8; ++e) xs ^= pw[r][j][e];
      }
    if ((xs == 0x9E3779B9u) & (base4 == 0xFFFFFFFFu)) __trap();
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const __nv_bfloat16* xp = x + j * 16 * NTH + 16 * tid;
    if constexpr (PF) {
      xv[j][0] = pf_ldx(xp);
      xv[j][1] = pf_ldx(xp + 8);
    }
  }
  if constexpr (!ET) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  float acc[ROWS];
#pragma unroll
  for (int j = 0; j < PER; ++j) {
    const uint32_t xw[8] = {xv[j][0].x, xv[j][0].y, xv[j][0].z, xv[j][0].w, xv[j][1].x, xv[j][1].y, xv[j][1].z, xv[j][1].w};
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      uint32_t p[8];
      if constexpr (HOIST) {
#pragma unroll
        for (int e = 0; e < 8; ++e) p[e] = pw[r][j][e];
      }
      float v = j == 0 ? 0.f : acc[r];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          v = fmaf(__uint_as_float(p[e] << 16), __uint_as_float(xw[e] << 16), v);
          v = fmaf(__uint_as_float(p[e] & 0xFFFF0000u), __uint_as_float(xw[e] & 0xFFFF0000u), v);
        }
        acc[r] = v;
    }
  }
  {
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float v = acc[r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][warp] = v;
    }
  }
  asm volatile("bar.sync 0, %0;" :: "n"(NTH + 32) : "memory");
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}
__global__ void __launch_bounds__(256 + 32, 1) cgm_kernel(const uint8_t* __restrict__ L, const uint8_t* __restrict__,
    const __nv_bfloat16* x, const int2* __restrict__ etab, int pmax, __nv_bfloat16* __restrict__ out, uint32_t base4) {
  constexpr int NTH = 256, K = 8192, ROWS = 2, NWARP = NTH / 32, BPW = K / 128 / NWARP, CH = BPW / 2 + BPW / 4;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = blockIdx.x * ROWS;
  __shared__ float red[ROWS][NWARP + 1];
  if (warp == NWARP) {
    const int2* tb = etab + (size_t)blockIdx.x * pmax;
    int2 mine = make_int2(0, 0);
    if (lane < pmax) mine = __ldg(&tb[lane]);
    const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
    asm volatile("griddepcontrol.wait;" ::: "memory");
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
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      float v = ec[r];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) red[r][NWARP] = v;
    }
  } else {
    const int g = lane >> 2, t = lane & 3;
    const uint4* pp = reinterpret_cast<const uint4*>(L) + ((size_t)(blockIdx.x * NWARP + warp) * CH) * 32 + lane;
    uint4 wv[CH];
#pragma unroll
    for (int q = 0; q < CH; ++q) wv[q] = __ldg(pp + 32 * q);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    uint32_t xb[BPW][2];
#pragma unroll
    for (int bb = 0; bb < BPW; ++bb) {
      const __nv_bfloat16* xp = x + (warp * BPW + bb) * 128 + g * 16 + 2 * t;
      xb[bb][0] = *reinterpret_cast<const uint32_t*>(xp);
      xb[bb][1] = *reinterpret_cast<const uint32_t*>(xp + 8);
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
#pragma unroll
    for (int bb = 0; bb < BPW; ++bb) {
      const uint4 lq = wv[bb / 2], cq = wv[BPW / 2 + bb / 4];
      const uint32_t lowA = (bb & 1) ? lq.z : lq.x, lowB = (bb & 1) ? lq.w : lq.y;
      const uint32_t cw = (bb & 3) == 0 ? cq.x : (bb & 3) == 1 ? cq.y : (bb & 3) == 2 ? cq.z : cq.w;
      const uint32_t ha = cg_hib(cw & 0x0F0F0F0Fu, base4), hb = cg_hib((cw >> 4) & 0x0F0F0F0Fu, base4);
      const uint32_t a0 = __byte_perm(lowA, ha, 0x5140), a1 = __byte_perm(lowA, ha, 0x7362);
      const uint32_t a2 = __byte_perm(lowB, hb, 0x5140), a3 = __byte_perm(lowB, hb, 0x7362);
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(xb[bb][0]), "r"(xb[bb][1]));
    }
    const bool diag = (t == (g >> 1));
    float v0 = diag ? ((g & 1) ? c1 : c0) : 0.f, v1 = diag ? ((g & 1) ? c3 : c2) : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v0 += __shfl_xor_sync(0xffffffffu, v0, o); v1 += __shfl_xor_sync(0xffffffffu, v1, o); }
    if (lane == 0) { red[0][warp] = v0; red[1][warp] = v1; }
  }
  __syncthreads();
  if (tid < ROWS) {
    float v = 0.f;
#pragma unroll
    for (int q = 0; q <= NWARP; ++q) v += red[tid][q];
    out[r0 + tid] = __float2bfloat16_rn(v);
  }
}
template <typename Kern, typename... A> static void cg_launch(Kern k, int pct, int grid, int block, cudaStream_t st, int pdl, A... a) {
  if (pct) cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, pct == 255 ? -1 : pct - 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid); cfg.blockDim = dim3(block); cfg.dynamicSmemBytes = 0; cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, k, a...);
}
void cgemv(at::Tensor L, at::Tensor C, at::Tensor x, at::Tensor etab, int64_t pmax, at::Tensor out, int64_t base4,
           int64_t rows, int64_t nth, int64_t pdl, int64_t mode) {
  const int N = out.size(1), K = L.size(1);
  auto st = at::cuda::getCurrentCUDAStream();
  auto a0 = L.data_ptr<uint8_t>(); auto a1 = C.data_ptr<uint8_t>();
  auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto tp = reinterpret_cast<const int2*>(etab.data_ptr<int>());
  auto op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const uint32_t b4 = (uint32_t)base4;
  const int pm = (int)pmax;
  const bool o8 = K == 1024 && rows == 8 && nth == 64;
  const int pct = (int)(mode >> 8); mode &= 255;
  if (mode != 0) {
    if (o8 && mode == 73) cg_launch(cgemv_op_kernel<8, 64, 1024, true, 73, 8>, pct, N / 8, 64 + 32, st, (int)pdl, a0, a1, xp, tp, pm, op, b4);
    else if (o8 && mode == 9) cg_launch(cgemv_op_kernel<8, 64, 1024, true, 9, 8>, pct, N / 8, 64 + 32, st, (int)pdl, a0, a1, xp, tp, pm, op, b4);
    else if (K == 4096 && rows == 2 && nth == 128 && mode == 73) cg_launch(cgemv_op_kernel<2, 128, 4096, true, 73, 7>, pct, N / 2, 128 + 32, st, (int)pdl, a0, a1, xp, tp, pm, op, b4);
    else if (mode == 2) cg_launch(cgm_kernel, pct, N / 2, 256 + 32, st, (int)pdl, a0, a1, xp, tp, pm, op, b4);
  } else if (K == 4096 && rows == 2 && nth == 128) cg_launch(cgemv_pf_kernel<2, 128, 4096>, pct, N / 2, 128 + 32, st, (int)pdl, a0, a1, xp, tp, pm, op, b4);
  else if (K == 1024 && rows == 8 && nth == 64) cg_launch(cgemv_pf_kernel<8, 64, 1024>, pct, N / 8, 64 + 32, st, (int)pdl, a0, a1, xp, tp, pm, op, b4);
  else if (K == 8192 && rows == 2 && nth == 256) cg_launch(cgemv_kernel<2, 256, 8192>, pct, N / 2, 256 + 32, st, (int)pdl, a0, a1, xp, tp, pm, op, b4);
  else if (K == 8192 && rows == 2 && nth == 512) cg_launch(cgemv_pf_kernel<2, 512, 8192>, pct, N / 2, 512 + 32, st, (int)pdl, a0, a1, xp, tp, pm, op, b4);
}
}
void cgemv(at::Tensor L, at::Tensor C, at::Tensor x, at::Tensor etab, int64_t pmax, at::Tensor out, int64_t base4, int64_t rows,
           int64_t nth, int64_t pdl, int64_t mode) { gemv_t1::cgemv(L, C, x, etab, pmax, out, base4, rows, nth, pdl, mode); }
"""),
    "dense_t8_o_proj": (
        r"""#include <torch/extension.h> // lint: ok E12
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace o8rl {
__device__ __forceinline__ uint32_t hib(uint32_t c, uint32_t base4) { return ((c & 0x07070707u) + base4) | ((c << 4) & 0x80808080u); }
"""
        + _CU_esc_delta
        + r"""__device__ __forceinline__ uint4 ldx(const void* p) { // lint: ok E12
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ unsigned short ldx1(const void* p) {
  unsigned short v;
  asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__global__ void __launch_bounds__(256) o8rl_kernel(const uint4* __restrict__ Lp, const uint4* __restrict__ Cp, const __nv_bfloat16* x,
    const int2* __restrict__ etab, int pmax, const int* __restrict__ rp, __nv_bfloat16* out, uint32_t base4) {
  constexpr int WARPS = 8, K = 1024, N = 8192, ROWS = 32, KW = K / WARPS, KSW = KW / 16, Q = KW / 4, XV = Q / 8, NOUT = ROWS * 8 / (WARPS * 32);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3, cta = blockIdx.x;
  const size_t wb = (size_t)cta * WARPS + warp;
  uint4 lw[KSW], cw[KSW / 2];
#pragma unroll
  for (int s = 0; s < KSW; ++s) lw[s] = __ldg(Lp + (wb * KSW + s) * 32 + lane);
#pragma unroll
  for (int s = 0; s < KSW / 2; ++s) cw[s] = __ldg(Cp + (wb * (KSW / 2) + s) * 32 + lane);
  const int row = lane;
  const int e0 = __ldg(rp + cta * 33 + row), e1 = __ldg(rp + cta * 33 + row + 1);
  const int2* tb = etab + (size_t)cta * pmax;
  const int2 ef = (e1 > e0) ? __ldg(tb + e0) : make_int2(0, 0);
  if (base4 == 0xFFFFFFFFu) __trap();
  asm volatile("griddepcontrol.wait;" ::: "memory");
  uint4 xv[XV];
  const __nv_bfloat16* xp = x + g * K + warp * KW + q * Q;
#pragma unroll
  for (int i = 0; i < XV; ++i) xv[i] = ldx(xp + 8 * i);
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  const uint32_t* xw = reinterpret_cast<const uint32_t*>(xv);
#pragma unroll
  for (int s = 0; s < KSW; ++s) {
    const uint32_t b0 = xw[2 * s], b1 = xw[2 * s + 1];
    const uint32_t* lws = reinterpret_cast<const uint32_t*>(&lw[s]);
    const uint32_t* cws = reinterpret_cast<const uint32_t*>(&cw[s >> 1]) + 2 * (s & 1);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const uint32_t c = cws[mt], la = lws[2 * mt], lb = lws[2 * mt + 1];
      const uint32_t ha = hib(c & 0x0F0F0F0Fu, base4), hb = hib((c >> 4) & 0x0F0F0F0Fu, base4);
      mma16816(acc[mt], __byte_perm(la, ha, 0x5140), __byte_perm(la, ha, 0x7362), __byte_perm(lb, hb, 0x5140),
               __byte_perm(lb, hb, 0x7362), b0, b1);
    }
  }
  __shared__ float red[WARPS][ROWS][9];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    red[warp][mt * 16 + g][2 * q] = acc[mt][0]; red[warp][mt * 16 + g][2 * q + 1] = acc[mt][1];
    red[warp][mt * 16 + g + 8][2 * q] = acc[mt][2]; red[warp][mt * 16 + g + 8][2 * q + 1] = acc[mt][3];
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < NOUT; ++j) {
    const int tok = warp + j * WARPS;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) v += red[w][row][tok];
    for (int i = e0; i < e1; ++i) {
      const int2 en = (i == e0) ? ef : __ldg(tb + i);
      v += __bfloat162float(__ushort_as_bfloat16(ldx1(x + tok * K + (en.x & 0xFFFF)))) * esc_delta((uint32_t)en.y, base4 & 0xFFu);
    }
    out[(size_t)tok * N + cta * ROWS + row] = __float2bfloat16_rn(v);
  }
}
}
void o8rl_run(torch::Tensor Lp, torch::Tensor Cp, torch::Tensor x, torch::Tensor tab, int64_t pmax, torch::Tensor rp, torch::Tensor out,
              int64_t base4, int64_t pdl) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(256); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = 0; cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = pdl ? 1 : 0;
  cudaLaunchKernelEx(&cfg, o8rl::o8rl_kernel, (const uint4*)Lp.data_ptr(), (const uint4*)Cp.data_ptr(),
      (const __nv_bfloat16*)x.data_ptr(), (const int2*)tab.data_ptr(), (int)pmax, (const int*)rp.data_ptr(),
      (__nv_bfloat16*)out.data_ptr(), (uint32_t)base4);
}
"""),
    "dense_t128_qkv": expand_wgmma_operands(r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>
namespace qkv_t128 {
#define QD __device__ __forceinline__
QD uint32_t q_addr(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
QD void q_init(uint32_t p, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(p), "r"(n) : "memory");
}
QD void q_expect(uint32_t p, int n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(p), "r"(n) : "memory");
}
QD void q_wait(uint32_t p, int phase) {
  asm volatile("{.reg .pred p, q; .reg .u32 c;\n"
      " mov.u32 c, 0;\n"
      "L: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p,[%0],%1; @p bra D;\n"
      " add.u32 c, c, 1; setp.lt.u32 q, c, 67108864; @q bra L; trap;\n"
      "D: }" :: "r"(p), "r"(phase) : "memory");
}
QD void q_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
QD uint32_t q_map(uint32_t p, int rank) {
  uint32_t d;
  asm("mapa.shared::cluster.u32 %0,%1,%2;" : "=r"(d) : "r"(p), "r"(rank));
  return d;
}
QD void q_push(uint32_t p, float4 v, uint32_t b) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0],{%1,%2,%3,%4},[%5];" :: "r"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(b) : "memory");
}
QD uint64_t q_desc(uint32_t p) {
  return uint64_t((p & 0x3ffff) >> 4) | (uint64_t(64) << 32) | (uint64_t(1) << 62);
}
QD void q_tma(uint32_t p, const void* tm, int k, int r, uint32_t b, uint64_t policy) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1,{%2,%3}],[%4],%5;" :: "r"(p),
               "l"(tm), "r"(k), "r"(r), "r"(b), "l"(policy) : "memory");
}
__device__ __forceinline__ void q_mma_64(float* a, uint64_t x, uint64_t w) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,...,%31}, %32, %33, 1, 1, 1, 0, 0;" : "+f"(a[0]), ..., "+f"(a[31]) : "l"(x), "l"(w));
}
__device__ __forceinline__ void q_mma_128(float* a, uint64_t x, uint64_t w) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,...,%63}, %64, %65, 1, 1, 1, 0, 0;" : "+f"(a[0]), ..., "+f"(a[63]) : "l"(x), "l"(w));
}
template<int NR, int G, int TM, int S, int ST, bool PDL>
__global__ __launch_bounds__(256) void qb_kernel(const __grid_constant__ CUtensorMap tw,
    const __grid_constant__ CUtensorMap tx, __nv_bfloat16* out, int m) {
  constexpr int LR = (2304 + G - 1) / G, WB = NR * 128, XB = TM * 128, SB = WB + XB;
  constexpr int NV = NR * TM / 4, OWN = ((NV / 128 + S - 1) / S) * 128;
  constexpr int RB = ST * SB + ST * 16, RECV = RB + 16;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, lane = tid & 31, rank = blockIdx.x % S, group = blockIdx.x / S;
  if (tid == 128) {
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tw) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
  }
  const int tok = blockIdx.y * TM, row = group * 2304 / G, rows = (group + 1) * 2304 / G - row;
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
    if constexpr (S > 1) q_init(rb, 1);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    #pragma unroll
    for (int i = 0; i < ST; i++) if (i < nkb) load(i);
  }
  __syncthreads();
  if constexpr (S > 1) {
    if (tid == 128) {
      q_expect(rb, (S - 1) * own * 16);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  if (tid >= 128) {
    if (tid == 128) for (int i = ST; i < nkb; i++) {
      q_wait(empty + (i % ST) * 8, ((i / ST) - 1) & 1);
      load(i);
    }
    if constexpr (S > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  float a[(TM / 64) * (NR / 2)];
  #pragma unroll
  for (int h = 0; h < TM / 64; h++)
  #pragma unroll
  for (int j = 0; j < NR / 2; j++) asm volatile("mov.b32 %0, 0;" : "=f"(a[h * (NR / 2) + j]));
  #pragma unroll 1
  for (int i = 0; i < nkb; i++) {
    const int stage = i % ST;
    q_wait(bars + stage * 8, (i / ST) & 1);
    #pragma unroll
    for (int h = 0; h < TM / 64; h++)
    #pragma unroll
    for (int j = 0; j < NR / 2; j++) asm volatile("" : "+f"(a[h * (NR / 2) + j]) :: "memory");
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      uint64_t dx = q_desc(base + stage * SB + WB + k * 32), dw = q_desc(base + stage * SB + k * 32);
      if constexpr (TM == 64) q_mma_64(a, dw, dx);
      if constexpr (TM == 128) q_mma_128(a, dw, dx);
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 2;" ::: "memory");
    #pragma unroll
    for (int h = 0; h < TM / 64; h++)
    #pragma unroll
    for (int j = 0; j < NR / 2; j++) asm volatile("" : "+f"(a[h * (NR / 2) + j]) :: "memory");
    const int done = i - 2;
    if (done >= 0 && done + ST < nkb && lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(empty + (done % ST) * 8) : "memory");
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  if constexpr (S == 1) {
    auto emit = [&](int v, float4 z) {
      const int t = v % 128;
      float vv[4] = {z.x, z.y, z.z, z.w};
      #pragma unroll
      for (int c = 0; c < 4; c++) {
        const int tr = tok + (v / 128) * 8 + (t % 4) * 2 + (c & 1), wc = (t / 32) * 16 + (t % 32) / 4 + (c / 2) * 8;
        if (tr < m && wc < rows) out[tr * 2304 + row + wc] = __float2bfloat16_rn(vv[c]);
      }
    };
    #pragma unroll
    for (int h = 0; h < TM / 64; h++)
    #pragma unroll
    for (int j = 0; j < NR / 8; j++) emit((h * (NR / 8) + j) * 128 + tid, make_float4(a[h * (NR / 2) + j * 4], a[h * (NR / 2) + j * 4 + 1], a[h * (NR / 2) + j * 4 + 2], a[h * (NR / 2) + j * 4 + 3]));
  } else {
    static_assert(NR == 64);
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    #pragma unroll
    for (int j = 0; j < TM / 8; j++) {
      int dst = j % S, local = (j / S) * 128 + tid, slot = rank - (rank > dst);
      if (dst != rank) q_push(q_map(base + RECV + (slot * OWN + local) * 16, dst),
          make_float4(a[4 * j], a[4 * j + 1], a[4 * j + 2], a[4 * j + 3]), q_map(rb, dst));
    }
    q_wait(rb, 0);
    if constexpr (PDL) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    #pragma unroll
    for (int j = 0; j < TM / 8; j++) if (j % S == rank) {
      float4 sum = make_float4(0, 0, 0, 0);
      #pragma unroll
      for (int r = 0; r < S; r++) {
        float4 z = r == rank ? make_float4(a[4 * j], a[4 * j + 1], a[4 * j + 2], a[4 * j + 3]) : *(float4*)(sm + RECV + ((r - (r > rank)) * OWN + (j / S) * 128 + tid) * 16);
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
    for (int j = 0; j < TM / 8; j++) if (j % S == rank) {
      __nv_bfloat162 lo = __floats2bfloat162_rn(a[4 * j], a[4 * j + 1]), hi = __floats2bfloat162_rn(a[4 * j + 2], a[4 * j + 3]);
      int rr = (tid / 32) * 16 + ((tid % 16) / 8) * 8, cc = 8 * j + tid % 8;
      asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" ::
          "r"(base + 2 * (cc * 72 + rr)), "r"(*(uint32_t*)&lo), "r"(*(uint32_t*)&hi) : "memory");
    }
    asm volatile("bar.sync 1,128;" ::: "memory");
    for (int q = tid; q < (own / 128) * 64; q += 128) {
      int token = (rank + (q / 64) * S) * 8 + (q / 8) % 8, rr = (q % 8) * 8;
      if (tok + token < m) *(uint4*)(out + (tok + token) * 2304 + row + rr) = *(uint4*)((__nv_bfloat16*)sm + token * 72 + rr);
    }
  }
}
using QEncode = decltype(&cuTensorMapEncodeTiled);
int q_tensor_map(CUtensorMap* tm, int64_t p, int inner, int rows, int box) {
  static QEncode encode = nullptr;
  if (!encode) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode, 12000, cudaEnableDefault, &q);
    if (!encode) return -100;
  }
  uint64_t dims[2] = {(uint64_t)inner, (uint64_t)rows}, stride[1] = {(uint64_t)inner * 2};
  uint32_t b[2] = {64, (uint32_t)box}, es[2] = {1, 1};
  return int(encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)p, dims, stride, b, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}
template<int NR, int G, int TM, int S, int ST, bool PDL>
static int qb_launch_t(int64_t w, int64_t x, int64_t out, int m, int64_t stream) {
  constexpr int LR = (2304 + G - 1) / G, NV = NR * TM / 4, OWN = ((NV / 128 + S - 1) / S) * 128;
  constexpr int bytes = ST * (NR + TM) * 128 + ST * 16 + 16 + (S > 1 ? (S - 1) * OWN * 16 : 0);
  auto fn = qb_kernel<NR, G, TM, S, ST, PDL>;
  static bool ready = false;
  if (!ready) {
    cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (e != cudaSuccess) return -(int)e;
    e = cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (e != cudaSuccess) return -(int)e;
    ready = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(G * S, (m + TM - 1) / TM);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = bytes;
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute attr = {};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {S, 1, 1};
  if (S > 1) {
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
  }
  CUtensorMap tw, tx;
  int e = q_tensor_map(&tw, w, 8192, G * LR, LR);
  if (e) return e;
  e = q_tensor_map(&tx, x, 8192, m, TM);
  if (e) return e;
  return int(cudaLaunchKernelEx(&cfg, fn, tw, tx, (__nv_bfloat16*)out, m));
}
int qb_launch(int id, int64_t w, int64_t x, int64_t out, int m, int64_t stream) {
  switch (id) {
    case 0: return qb_launch_t<64, 36, 128, 3, 8, false>(w, x, out, m, stream);
    case 1: return qb_launch_t<64, 36, 128, 3, 8, true>(w, x, out, m, stream);
    default: return -99;
  }
}
}
int qb_launch(int id, int64_t w, int64_t x, int64_t out, int m, int64_t stream) {
  return qkv_t128::qb_launch(id, w, x, out, m, stream);
}
"""),
    "dense_t128_o_proj": r"""#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#define CUTLASS_ENABLE_GDC_FOR_SM90 1
#include <cassert>
#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/kernel/tile_scheduler.hpp"
#include "cutlass/util/packed_stride.hpp"
namespace o128in {
using namespace cute;
using EA = cutlass::bfloat16_t;
using LA = cutlass::layout::RowMajor;
using LB = cutlass::layout::ColumnMajor;
using LD = cutlass::layout::RowMajor;
using TileShape = Shape<_128, _64, _64>;
using ClusterShape = Shape<_1, _1, _1>;
using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto, float, float, void, LD, 8, cutlass::bfloat16_t, LD, 8,
    cutlass::epilogue::TmaWarpSpecializedCooperative>::CollectiveOp;
using Main = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, EA, LA, 8, EA, LB, 8, float, TileShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>,
    cutlass::gemm::KernelTmaWarpSpecializedCooperative>::CollectiveOp;
using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epi, cutlass::gemm::PersistentScheduler>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
constexpr int kH = 8192, kNT = 256, kNW = kNT / 32, kPacks = kH / (kNT * 8);
}
int64_t rp128o(int64_t what, torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, int64_t sm) {
  using namespace o128in;
  const int T = x.size(0), N = w.size(0), K = x.size(1);
  auto dA = cutlass::make_cute_packed_stride(typename Kernel::StrideA{}, make_shape(T, K, 1));
  auto dB = cutlass::make_cute_packed_stride(typename Kernel::StrideB{}, make_shape(N, K, 1));
  auto dC = cutlass::make_cute_packed_stride(typename Kernel::StrideC{}, make_shape(T, N, 1));
  auto dD = cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, make_shape(T, N, 1));
  cutlass::KernelHardwareInfo hw;
  hw.device_id = x.get_device();
  hw.sm_count = (int)sm;
  typename Gemm::Arguments a{cutlass::gemm::GemmUniversalMode::kGemm, {T, N, K, 1},
                             {reinterpret_cast<const EA*>(x.data_ptr()), dA, reinterpret_cast<const EA*>(w.data_ptr()), dB},
                             {{1.f, 0.f}, nullptr, dC, reinterpret_cast<cutlass::bfloat16_t*>(out.data_ptr()), dD}, hw};
  if (what == 1) return (int64_t)Gemm::get_workspace_size(a);
  Gemm gemm;
  auto stream = at::cuda::getCurrentCUDAStream();
  gemm.initialize(a, ws.data_ptr(), stream);
  gemm.run(stream, nullptr, true);
  return 0;
}
""",
    "experts_small_t": (
        _CU_tail + r"""#define MOE_M_SMALL_T_MODULE 1
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>
constexpr int KD = 4096, NKB = 64, NE = 32;
"""
        + _CU_cp16
        + _CU_cp16e
        + _CU_lds128
        + _CU_cpsmalle
        + _CU_bmul
        + _CU_scl
        + _CU_split2
        + _CU_scl6
        + _CU_pick
        + r"""
__device__ __forceinline__ uint32_t f3_f6(int u, int r, uint32_t w0, uint32_t w1, uint32_t w2) {
  uint32_t v;
  if (u < 6) { const uint32_t w = u < 2 ? w0 : u < 4 ? w1 : w2; v = (w >> (((u & 1) ? 10 : 4) + (r ? 16 : 0))) & 63u; }
  else if (u == 6) v = r ? (((w0 >> 16) & 15u) | (((w2 >> 16) & 3u) << 4)) : ((w0 & 15u) | ((w2 & 3u) << 4));
  else v = r ? (((w1 >> 16) & 15u) | (((w2 >> 18) & 3u) << 4)) : ((w1 & 15u) | (((w2 >> 2) & 3u) << 4));
  return v + 104u;
}
"""
        + _CU_f3_word
        + r""" // lint: ok E12
constexpr int EF_MAX_BS = 8;
void mm(torch::Tensor src, torch::Tensor ids, torch::Tensor lo_t, int64_t lo, int64_t boff, int64_t nloc, torch::Tensor codes, torch::Tensor scales,
        torch::Tensor gs, torch::Tensor out, int64_t gated, int64_t grid, int64_t stages, int64_t sb6) {
  const int ntiles = codes.size(1);
  const int* lo_ptr = lo_t.numel() ? lo_t.data_ptr<int>() : nullptr;
  const bool el = stages & 16;
  const bool al = stages & 32;
  auto launch = [&](auto f) { f(src, ids, lo_ptr, lo, boff, nloc, codes, scales, gs, out, ntiles, grid, nullptr, nullptr); };
#define RUN(G) \
  if (ids.numel() <= 8 * EF_MAX_BS) { \
    launch(sb6 ? run<G, 4, 3, 2, 256, true, true> : run<G, 4, 3, 2, 256, true, false>); \
  } else if (ids.numel() <= 256) { \
    if (sb6 && el && al) launch(run<G, 4, 3, 2, 256, false, true, true, true>); \
    else if (sb6 && el) launch(run<G, 4, 3, 2, 256, false, true, true>); \
    else launch(sb6 ? run<G, 4, 3, 2, 256, false, true> : run<G, 4, 3, 2, 256, false, false>); \
  } else { \
    if (sb6 && el && al) launch(run<G, 4, 3, 2, 512, false, true, true, true>); \
    else if (sb6 && el) launch(run<G, 4, 3, 2, 512, false, true, true>); \
    else launch(sb6 ? run<G, 4, 3, 2, 512, false, true> : run<G, 4, 3, 2, 512, false, false>); \
  }
  if (gated) { RUN(true) } else { RUN(false) }
}
void mmbr(torch::Tensor src, torch::Tensor ids, torch::Tensor lo_t, int64_t lo, int64_t boff, int64_t nloc, torch::Tensor codes,
          torch::Tensor scales, torch::Tensor gs, torch::Tensor out, int64_t gated, int64_t grid, torch::Tensor f4t, int64_t f4, int64_t al) {
  const uint4* f4s = f4 ? (const uint4*)f4t.data_ptr() : nullptr;
  const int ntiles = codes.size(1);
  const int* lo_ptr = lo_t.numel() ? lo_t.data_ptr<int>() : nullptr;
  auto launch = [&](auto f, const uint4* f4p = nullptr) { f(src, ids, lo_ptr, lo, boff, nloc, codes, scales, gs, out, ntiles, grid, f4p, nullptr); };
  if (al) {
    if (f4) launch(gated ? run<true, 4, 3, 2, 256, false, true, true, true, 3, true> : run<false, 4, 3, 2, 256, false, true, true, true, 3, true>, f4s);
    else launch(gated ? run<true, 4, 3, 2, 256, false, true, true, true, 3> : run<false, 4, 3, 2, 256, false, true, true, true, 3>);
    return;
  }
  if (f4) launch(gated ? run<true, 4, 3, 2, 256, false, true, true, false, 3, true> : run<false, 4, 3, 2, 256, false, true, true, false, 3, true>, f4s);
  else launch(gated ? run<true, 4, 3, 2, 256, false, true, true, false, 3> : run<false, 4, 3, 2, 256, false, true, true, false, 3>);
}
void mmbr_lz(torch::Tensor src, torch::Tensor ids, torch::Tensor lo_t, int64_t lo, int64_t boff, int64_t nloc, torch::Tensor codes,
             torch::Tensor scales, torch::Tensor gs, torch::Tensor out, int64_t gated, int64_t grid, torch::Tensor f4t, torch::Tensor ss) {
  const uint4* f4s = (const uint4*)f4t.data_ptr();
  const int ntiles = codes.size(1);
  const int* lo_ptr = lo_t.numel() ? lo_t.data_ptr<int>() : nullptr;
  (gated ? run<true, 4, 3, 2, 256, false, true, true, true, 3, true, true> : run<false, 4, 3, 2, 256, false, true, true, true, 3, true, true>)(
      src, ids, lo_ptr, lo, boff, nloc, codes, scales, gs, out, ntiles, grid, f4s, ss.data_ptr<float>());
}
constexpr int K7_RT_NP = 0, K7_RT_PN = 193, K7_RT_TB = 322 + 4096 + 2 + 32;
__device__ __forceinline__ uint32_t y32_pk(uint32_t a, uint32_t b) {
  const __nv_bfloat162 p = __floats2bfloat162_rn(__uint_as_float(a), __uint_as_float(b));
  return *reinterpret_cast<const uint32_t*>(&p);
}
template <int DZ, bool TAIL = false>
__global__ void __launch_bounds__(256) combine_k(const __nv_bfloat16* __restrict__ y, const int* __restrict__ ids,
                                                 const int* __restrict__ lo_ptr, int lo, int nloc, const float* __restrict__ wts,
                                                 const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* __restrict__ out, float eps,
                                                 const int* __restrict__ zrt, char* zin, long long zrows,
                                                 float* __restrict__ partial, const int* tail_hdr) {
  const int tk = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (lo_ptr) lo = *lo_ptr;
  int loc[8];
  float ws[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) { loc[s] = ((ids[tk * 8 + s] - lo) & 255) < nloc; ws[s] = wts[tk * 8 + s]; }
  float wv[16];
  const uint4* nwp = reinterpret_cast<const uint4*>(nw + tid * 16);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint4 v = nwp[h];
    const uint32_t ww[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      wv[8 * h + 2 * i] = 1.f + __uint_as_float(ww[i] << 16);
      wv[8 * h + 2 * i + 1] = 1.f + __uint_as_float(ww[i] & 0xFFFF0000u);
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if constexpr ((DZ & 2) != 0) {
    const int np = zrt[K7_RT_NP];
    if (np > 0) {
      const int pn = zrt[K7_RT_PN + np - 1];
      long long rows = (long long)zrt[K7_RT_TB + np - 1] + (pn <= 8 ? 8 : 16 * ((pn + 15) >> 4));
      rows = rows < zrows ? rows : zrows;
      const long long nl = rows * (4096 * 2 / 128);
      for (long long i = (long long)blockIdx.x * 256 + tid; i < nl; i += (long long)gridDim.x * 256)
        asm volatile("discard.global.L2 [%0], 128;" :: "l"(__cvta_generic_to_global(zin + i * 128)) : "memory");
    }
  }
  __shared__ float rs8[8][8];
  uint4 yr[8][2];
  const uint4* yb = reinterpret_cast<const uint4*>(y + (size_t)tk * 8 * KD + tid * 16);
#pragma unroll
  for (int s = 0; s < 8; ++s)
    if (loc[s]) {
      if constexpr (TAIL) {
        const int e = (ids[tk * 8 + s] - lo) & 255;
        const int n = tail_hdr[0];
        bool hit = false;
#pragma unroll
        for (int i = 0; i < TAIL_SPLIT_EXPERTS; ++i) hit = hit || (n > i && e == tail_hdr[1 + i]);
        if (hit) {
          float4* const zp = reinterpret_cast<float4*>(partial + ((size_t)tk * 8 + s) * KD + tid * 16);
          float4 v[4];
#pragma unroll
          for (int u = 0; u < 4; ++u) v[u] = __ldcg(zp + u);
#pragma unroll
          for (int h = 0; h < 2; ++h)
            yr[s][h] = make_uint4(y32_pk(__float_as_uint(v[2 * h].x), __float_as_uint(v[2 * h].y)), y32_pk(__float_as_uint(v[2 * h].z), __float_as_uint(v[2 * h].w)),
                                  y32_pk(__float_as_uint(v[2 * h + 1].x), __float_as_uint(v[2 * h + 1].y)), y32_pk(__float_as_uint(v[2 * h + 1].z), __float_as_uint(v[2 * h + 1].w)));
#pragma unroll
          for (int u = 0; u < 4; ++u) __stcg(zp + u, make_float4(0.f, 0.f, 0.f, 0.f));
          continue;
        }
      }
      yr[s][0] = __ldcg(yb + s * (KD / 8));
      yr[s][1] = __ldcg(yb + s * (KD / 8) + 1);
    }
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    float ss = 0.f;
    if (loc[s]) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t yy[4] = {yr[s][h].x, yr[s][h].y, yr[s][h].z, yr[s][h].w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float z0 = __uint_as_float(yy[i] << 16) * wv[8 * h + 2 * i];
          const float z1 = __uint_as_float(yy[i] & 0xFFFF0000u) * wv[8 * h + 2 * i + 1];
          ss += z0 * z0;
          ss += z1 * z1;
        }
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
    }
    if (lane == 0) rs8[s][warp] = ss;
  }
  __syncthreads();
  if constexpr ((DZ & 4) != 0) {
    if (tid < KD * 2 / 128) {
#pragma unroll
      for (int s = 0; s < 8; ++s)
        if (loc[s]) asm volatile("discard.global.L2 [%0], 128;" :: "l"(__cvta_generic_to_global(y + ((size_t)tk * 8 + s) * KD + 64 * tid)) : "memory");
    }
  }
  float acc[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (!loc[s]) continue;
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += rs8[s][w];
    const float r = rsqrtf(tot / KD + eps) * ws[s];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t yy[4] = {yr[s][h].x, yr[s][h].y, yr[s][h].z, yr[s][h].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc[8 * h + 2 * i] += __uint_as_float(yy[i] << 16) * wv[8 * h + 2 * i] * r;
        acc[8 * h + 2 * i + 1] += __uint_as_float(yy[i] & 0xFFFF0000u) * wv[8 * h + 2 * i + 1] * r;
      }
    }
  }
  uint32_t o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    o[i] = *reinterpret_cast<const uint32_t*>(&b2);
  }
  uint4* op = reinterpret_cast<uint4*>(out + (size_t)tk * KD + tid * 16);
  op[0] = make_uint4(o[0], o[1], o[2], o[3]);
  op[1] = make_uint4(o[4], o[5], o[6], o[7]);
}
void combine(torch::Tensor y, torch::Tensor ids, torch::Tensor lo_t, int64_t lo, int64_t nloc, torch::Tensor wts,
             torch::Tensor nw, torch::Tensor out) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(out.size(0));
  cfg.blockDim = dim3(256);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, combine_k<0>, (const __nv_bfloat16*)y.data_ptr(), (const int*)ids.data_ptr<int>(),
                     (const int*)(lo_t.numel() ? lo_t.data_ptr<int>() : nullptr), (int)lo, (int)nloc,
                     (const float*)wts.data_ptr<float>(), (const __nv_bfloat16*)nw.data_ptr(), (__nv_bfloat16*)out.data_ptr(), 1e-8f,
                     (const int*)nullptr, (char*)nullptr, 0LL, (float*)nullptr, (const int*)nullptr);
}
void combine_tail(torch::Tensor y, torch::Tensor ids, torch::Tensor lo_t, int64_t lo, int64_t nloc, torch::Tensor wts,
                  torch::Tensor nw, torch::Tensor out, torch::Tensor partial, torch::Tensor tail_hdr, torch::Tensor rt,
                  torch::Tensor inter, int64_t discard) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(out.size(0));
  cfg.blockDim = dim3(256);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, discard ? combine_k<4, true> : combine_k<0, true>, (const __nv_bfloat16*)y.data_ptr(), (const int*)ids.data_ptr<int>(),
                     (const int*)(lo_t.numel() ? lo_t.data_ptr<int>() : nullptr), (int)lo, (int)nloc,
                     (const float*)wts.data_ptr<float>(), (const __nv_bfloat16*)nw.data_ptr(), (__nv_bfloat16*)out.data_ptr(), 1e-8f,
                     (const int*)rt.data_ptr<int>(), (char*)inter.data_ptr(), (long long)inter.size(0), partial.data_ptr<float>(),
                     (const int*)tail_hdr.data_ptr<int>());
}
void combine_dz(torch::Tensor y, torch::Tensor ids, torch::Tensor lo_t, int64_t lo, int64_t nloc, torch::Tensor wts,
                torch::Tensor nw, torch::Tensor out, torch::Tensor rt, torch::Tensor inter) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(out.size(0));
  cfg.blockDim = dim3(256);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, combine_k<4>, (const __nv_bfloat16*)y.data_ptr(), (const int*)ids.data_ptr<int>(),
                     (const int*)(lo_t.numel() ? lo_t.data_ptr<int>() : nullptr), (int)lo, (int)nloc,
                     (const float*)wts.data_ptr<float>(), (const __nv_bfloat16*)nw.data_ptr(), (__nv_bfloat16*)out.data_ptr(), 1e-8f,
                     (const int*)rt.data_ptr<int>(), (char*)inter.data_ptr(), (long long)inter.size(0), (float*)nullptr, (const int*)nullptr);
}
__device__ __forceinline__ uint32_t c8h_ld(const void* p) {
  uint32_t v;
  asm volatile("ld.global.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ uint4 c8h_ld4(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void zero_at_rest(float4* zr, int zn) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < zn; i += gridDim.x * blockDim.x) zr[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}
__global__ void __launch_bounds__(256) combine8_k(const __nv_bfloat16* __restrict__ y, const int* __restrict__ ids,
                                                 const int* __restrict__ lo_ptr, int lo, int nloc, const float* __restrict__ wts,
                                                 const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* __restrict__ out, float eps, float4* __restrict__ rtr_zero, int zn) {
  const int tk = blockIdx.x >> 3, c = blockIdx.x & 7, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float rs8[8][8];
  __shared__ __align__(16) uint4 ys[8][32][2];
  if (lo_ptr) lo = *lo_ptr;
  const int s = warp;
  const bool ls = ((ids[tk * 8 + s] - lo) & 255) < nloc;
  const int e0 = (c * 32 + lane) * 16;
  float wv[16];
  {
    const uint4* nwp = reinterpret_cast<const uint4*>(nw + e0);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 v = nwp[h];
      const uint32_t ww[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        wv[8 * h + 2 * i] = 1.f + __uint_as_float(ww[i] << 16);
        wv[8 * h + 2 * i + 1] = 1.f + __uint_as_float(ww[i] & 0xFFFF0000u);
      }
    }
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (rtr_zero) zero_at_rest(rtr_zero, zn);
  uint4 yr[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
  float ss = 0.f;
  if (ls) {
    const uint4* yb = reinterpret_cast<const uint4*>(y + ((size_t)tk * 8 + s) * KD + e0);
    yr[0] = __ldcg(yb);
    yr[1] = __ldcg(yb + 1);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t yy[4] = {yr[h].x, yr[h].y, yr[h].z, yr[h].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float z0 = __uint_as_float(yy[i] << 16) * wv[8 * h + 2 * i];
        const float z1 = __uint_as_float(yy[i] & 0xFFFF0000u) * wv[8 * h + 2 * i + 1];
        ss += z0 * z0;
        ss += z1 * z1;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
  }
  ys[s][lane][0] = yr[0];
  ys[s][lane][1] = yr[1];
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (lane < 8) {
    const uint32_t la = (uint32_t)__cvta_generic_to_shared(&rs8[s][c]);
    uint32_t ra;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(la), "r"(lane));
    asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(ra), "f"(ss) : "memory");
  }
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  const int k = warp, h = k >> 2, i = k & 3;
  float a0 = 0.f, a1 = 0.f;
  const float w0 = wv[8 * h + 2 * i], w1 = wv[8 * h + 2 * i + 1];
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    if (!(((ids[tk * 8 + q] - lo) & 255) < nloc)) continue;
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += rs8[q][w];
    const float r = rsqrtf(tot / KD + eps) * wts[tk * 8 + q];
    const uint4 v = ys[q][lane][h];
    const uint32_t yy = i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
    a0 += __uint_as_float(yy << 16) * w0 * r;
    a1 += __uint_as_float(yy & 0xFFFF0000u) * w1 * r;
  }
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(a0, a1);
  *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tk * KD + e0 + 2 * k) = b2;
}
template <bool WTS_POST = false, bool ETRIG = false, bool EE = false, bool Y32 = false>
__global__ void __launch_bounds__(256) combine8h_k(const __nv_bfloat16* __restrict__ y, const int* __restrict__ ids,
                                                 const int* __restrict__ lo_ptr, int lo, int nloc, const float* __restrict__ wts,
                                                 const __nv_bfloat16* __restrict__ nw, __nv_bfloat16* __restrict__ out, float eps, float4* __restrict__ rtr_zero, int zn) {
  if constexpr (EE) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int tk = blockIdx.x >> 3, c = blockIdx.x & 7, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float rs8[8][8];
  __shared__ __align__(16) uint4 ys[8][32][2];
  __shared__ __align__(8) uint64_t rsb;
  int idq[8];
  float wq[8];
#pragma unroll
  for (int q = 0; q < 8; ++q) idq[q] = (int)c8h_ld(ids + tk * 8 + q);
  if constexpr (!WTS_POST) {
#pragma unroll
    for (int q = 0; q < 8; ++q) wq[q] = __uint_as_float(c8h_ld(wts + tk * 8 + q));
  }
  if (lo_ptr) lo = (int)c8h_ld(lo_ptr);
  const int s = warp;
  uint32_t lm = 0;
#pragma unroll
  for (int q = 0; q < 8; ++q) lm |= (uint32_t)(((idq[q] - lo) & 255) < nloc) << q;
  const bool ls = ((lm >> s) & 1u) != 0;
  const int e0 = (c * 32 + lane) * 16;
  float wv[16];
  {
    const uint4* nwp = reinterpret_cast<const uint4*>(nw + e0);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4 v = c8h_ld4(nwp + h);
      const uint32_t ww[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        wv[8 * h + 2 * i] = 1.f + __uint_as_float(ww[i] << 16);
        wv[8 * h + 2 * i + 1] = 1.f + __uint_as_float(ww[i] & 0xFFFF0000u);
      }
    }
  }
  const int out_word = warp * 32 + lane;
  const uint32_t out_nw = c8h_ld(nw + c * 512 + 2 * out_word);
  constexpr bool AS = !EE && !Y32;
  const uint32_t rsa = (uint32_t)__cvta_generic_to_shared(&rsb);
  if (AS && tid == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n\tfence.mbarrier_init.release.cluster;" ::"r"(rsa) : "memory");
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  if constexpr (ETRIG && !EE) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (!ETRIG) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (rtr_zero) zero_at_rest(rtr_zero, zn);
  if constexpr (WTS_POST) {
#pragma unroll
    for (int q = 0; q < 8; ++q) wq[q] = __uint_as_float(c8h_ld(wts + tk * 8 + q));
  }
  uint4 yr[2] = {make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0)};
  float ss = 0.f;
  if (ls) {
    if constexpr (Y32) {
      const uint4* yf = reinterpret_cast<const uint4*>(reinterpret_cast<const float*>(y) + ((size_t)tk * 8 + s) * KD + e0);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint4 a = __ldcg(yf + 2 * h), b = __ldcg(yf + 2 * h + 1);
        yr[h] = make_uint4(y32_pk(a.x, a.y), y32_pk(a.z, a.w), y32_pk(b.x, b.y), y32_pk(b.z, b.w));
      }
    } else {
      const uint4* yb = reinterpret_cast<const uint4*>(y + ((size_t)tk * 8 + s) * KD + e0);
      yr[0] = __ldcg(yb);
      yr[1] = __ldcg(yb + 1);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t yy[4] = {yr[h].x, yr[h].y, yr[h].z, yr[h].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float z0 = __uint_as_float(yy[i] << 16) * wv[8 * h + 2 * i];
        const float z1 = __uint_as_float(yy[i] & 0xFFFF0000u) * wv[8 * h + 2 * i + 1];
        ss += z0 * z0;
        ss += z1 * z1;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
  }
  ys[s][lane][0] = yr[0];
  ys[s][lane][1] = yr[1];
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (AS && tid == 0)
    asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], 256;" ::"r"(rsa) : "memory");
  if (lane < 8) {
    const uint32_t la = (uint32_t)__cvta_generic_to_shared(&rs8[s][c]);
    uint32_t ra;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(la), "r"(lane));
    if constexpr (AS) {
      uint32_t rb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(rsa), "r"(lane));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(ra), "r"(__float_as_uint(ss)), "r"(rb)
                   : "memory");
    } else {
      asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(ra), "f"(ss) : "memory");
    }
  }
  if constexpr (AS) {
    __syncthreads();
    uint32_t ok = 0;
    while (!ok)
      asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(rsa) : "memory");
  } else {
    asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
  float a0 = 0.f, a1 = 0.f;
  const float w0 = 1.f + __uint_as_float(out_nw << 16), w1 = 1.f + __uint_as_float(out_nw & 0xFFFF0000u);
#pragma unroll
  for (int q = 0; q < 8; ++q) {
    if (!((lm >> q) & 1u)) continue;
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += rs8[q][w];
    const float r = rsqrtf(tot / KD + eps) * wq[q];
    const uint32_t yy = reinterpret_cast<const uint32_t*>(&ys[q][0][0])[out_word];
    a0 += __uint_as_float(yy << 16) * w0 * r;
    a1 += __uint_as_float(yy & 0xFFFF0000u) * w1 * r;
  }
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(a0, a1);
  *reinterpret_cast<__nv_bfloat162*>(out + (size_t)tk * KD + c * 512 + 2 * out_word) = b2;
}
void combine8(torch::Tensor y, torch::Tensor ids, torch::Tensor lo_t, int64_t lo, int64_t nloc, torch::Tensor wts,
              torch::Tensor nw, torch::Tensor out, int64_t hoist, std::optional<torch::Tensor> rtr_zero) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(out.size(0) * 8);
  cfg.blockDim = dim3(256);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = 8;
  attr[1].val.clusterDim.y = 1;
  attr[1].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 2;
  cudaLaunchKernelEx(&cfg,
                     y.scalar_type() == at::kFloat ? combine8h_k<false, false, false, true>
                     : hoist == 4 ? combine8h_k<false, true, true> : hoist == 3 ? combine8h_k<false, true> : hoist == 2 ? combine8h_k<true> : combine8_k,
                     (const __nv_bfloat16*)y.data_ptr(), (const int*)ids.data_ptr<int>(),
                     (const int*)(lo_t.numel() ? lo_t.data_ptr<int>() : nullptr), (int)lo, (int)nloc,
                     (const float*)wts.data_ptr<float>(), (const __nv_bfloat16*)nw.data_ptr(), (__nv_bfloat16*)out.data_ptr(), 1e-8f,
                     (float4*)(rtr_zero ? rtr_zero->data_ptr() : nullptr), rtr_zero ? (int)(rtr_zero->numel() / 4) : 0);
}
#define F3_DEPTH 4
#define F3_PREG 56
#define F3_CREG 128
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <stdio.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#define F1_FOLD 0
namespace f1 {
"""
        + _F1_BODY
        + r"""}
#undef F1_FOLD
void f1_launch(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqlens,
               torch::Tensor ks, torch::Tensor vs, torch::Tensor mid_o, torch::Tensor mid_lse,
               double qk_scale, int64_t window, int64_t nsplit, int64_t batch, bool pdl, int64_t smem,
               int64_t cpa, int64_t wo_ld) {
  const int ki = cpa ? 1 : 0;
  auto kern = cpa ? f1::attn_decode<1, 0, 0> : f1::attn_decode<0, 0, 0>;
  static int oks[2] = {-1, -1};
  int& ok = oks[ki];
  if (ok < 0) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024);
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    int occ = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, f1::THREADS, f1::SMEM);
    ok = fa.numRegs * f1::THREADS >= f1::PRODUCERS * F3_PREG + (f1::THREADS - f1::PRODUCERS) * F3_CREG;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)nsplit, (unsigned)batch, 1);
  cfg.blockDim = dim3(f1::THREADS, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attrs;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern,
                     (const uint8_t*)q.data_ptr(), (const uint8_t*)kc.data_ptr(), (const uint8_t*)vc.data_ptr(),
                     (const int*)pt.data_ptr(), (int)pt.stride(0), (const int*)seqlens.data_ptr(),
                     (const float*)ks.data_ptr(), (const float*)vs.data_ptr(),
                     (float)qk_scale, (int)window, (int)nsplit, mid_o.data_ptr<float>(), mid_lse.data_ptr<float>(),
                     (int)wo_ld);
}
__device__ __forceinline__ float d0_bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ void d0_fold(const __nv_bfloat16* src, int fd, long long P, int rope, const float* cs, float eps,
                                        bool norm, float sc, uint8_t* dst) {
  const uint4 raw = *reinterpret_cast<const uint4*>(src);
  const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
  float x[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) { x[2 * i] = __uint_as_float(w[i] << 16); x[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u); }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1); ss += __shfl_xor_sync(0xffffffffu, ss, 2); ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  if (norm) {
    const float rstd = rsqrtf(ss / 64.f + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = d0_bf(x[i] * rstd);
    if (rope) {
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int f = (fd + i) >> 1;
        const float c = __ldg(cs + P * 64 + f), s = __ldg(cs + P * 64 + 32 + f);
        const float e = x[i] * c - x[i + 1] * s, o = x[i] * s + x[i + 1] * c;
        x[i] = e; x[i + 1] = o;
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = d0_bf(x[i]);
  }
  if (sc != 0.f) {
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = d0_bf(__fdiv_rn(x[i], sc));
  }
  uint32_t pk[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(x[4 * i + 1]), "f"(x[4 * i]));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(x[4 * i + 3]), "f"(x[4 * i + 2]));
    pk[i] = (uint32_t)lo | ((uint32_t)hi << 16);
  }
  *reinterpret_cast<uint2*>(dst) = make_uint2(pk[0], pk[1]);
}
#define F1_FOLD 1
namespace f1d {
"""
        + _F1_BODY
        + r"""}
#undef F1_FOLD
void f1_fold_launch(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seqlens,
                    torch::Tensor ks, torch::Tensor vs, torch::Tensor mid_o, torch::Tensor mid_lse,
                    double qk_scale, int64_t window, int64_t nsplit, int64_t batch, bool pdl, int64_t smem,
                    int64_t wo_ld, torch::Tensor qkv, torch::Tensor positions,
                    torch::Tensor cos_sin, torch::Tensor cache_loc, double eps, int64_t rope, int64_t scaled) {
  auto kern = f1d::attn_decode<0, 0, 0>;
  static int ok = -1;
  if (ok < 0) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024);
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    ok = fa.numRegs * f1d::THREADS >= f1d::PRODUCERS * F3_PREG + (f1d::THREADS - f1d::PRODUCERS) * F3_CREG;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)nsplit, (unsigned)batch, 1);
  cfg.blockDim = dim3(f1d::THREADS, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = attrs;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern,
                     (const uint8_t*)nullptr, (const uint8_t*)kc.data_ptr(), (const uint8_t*)vc.data_ptr(),
                     (const int*)pt.data_ptr(), (int)pt.stride(0), (const int*)seqlens.data_ptr(),
                     (const float*)ks.data_ptr(), (const float*)vs.data_ptr(),
                     (float)qk_scale, (int)window, (int)nsplit, mid_o.data_ptr<float>(), mid_lse.data_ptr<float>(),
                     (int)wo_ld,
                     reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), (int)qkv.stride(0), (const long long*)positions.data_ptr(),
                     cos_sin.data_ptr<float>(), (const long long*)cache_loc.data_ptr(), (uint8_t*)kc.data_ptr(), (uint8_t*)vc.data_ptr(),
                     (float)eps, (int)rope, (int)scaled);
}
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#define VFH 0
namespace vf {
"""
        + _VFULL_BODY
        + r"""
int64_t vfull(int64_t var, int64_t q, int64_t kc, int64_t vc, int64_t pt, int64_t sl, int64_t ks, int64_t vs, int64_t mo,
              int64_t ml, double qk_scale, int64_t stride_pt, int64_t batch, int64_t hq, int64_t hkv, int64_t nsplit,
              int64_t ps, int64_t stream, int64_t occ) {
#define V(i, PDL, NS, MODE, MINB, OVL) \
  if (var == i) return run<PDL, NS, MODE, MINB, OVL>(q, kc, vc, pt, sl, ks, vs, mo, ml, qk_scale, stride_pt, batch, hq, hkv, nsplit, ps, stream, occ);
  V(1, true, 4, 0, 2, false)
  if (var == 8) return run<true, 4, 0, 2, false, true>(q, kc, vc, pt, sl, ks, vs, mo, ml, qk_scale, stride_pt, batch, hq, hkv, nsplit, ps, stream, occ);
  return -1;
}
}
int64_t vfull(int64_t var, int64_t q, int64_t kc, int64_t vc, int64_t pt, int64_t sl, int64_t ks, int64_t vs, int64_t mo,
              int64_t ml, double qk_scale, int64_t stride_pt, int64_t batch, int64_t hq, int64_t hkv, int64_t nsplit,
              int64_t ps, int64_t stream, int64_t occ) { return vf::vfull(var, q, kc, vc, pt, sl, ks, vs, mo, ml, qk_scale, stride_pt, batch, hq, hkv, nsplit, ps, stream, occ); }
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#undef VFH
#define VFH 1
namespace vfh {
"""
        + _VFULL_BODY
        + r"""
int64_t vfull(int64_t var, int64_t q, int64_t kc, int64_t vc, int64_t pt, int64_t sl, int64_t ks, int64_t vs, int64_t mo,
              int64_t ml, double qk_scale, int64_t stride_pt, int64_t batch, int64_t hq, int64_t hkv, int64_t nsplit,
              int64_t ps, int64_t stream, int64_t occ) {
#define V(i, PDL, NS, MODE, MINB, OVL) \
  if (var == i) return run<PDL, NS, MODE, MINB, OVL>(q, kc, vc, pt, sl, ks, vs, mo, ml, qk_scale, stride_pt, batch, hq, hkv, nsplit, ps, stream, occ);
  V(12, true, 4, 210, 2, false)
  if (var == 13) return run<true, 4, 210, 2, false, false, true>(q, kc, vc, pt, sl, ks, vs, mo, ml, qk_scale, stride_pt, batch, hq, hkv, nsplit, ps, stream, occ);
  return -1;
}
int64_t vfrx_d(int64_t var, int64_t q, int64_t kc, int64_t vc, int64_t pt, int64_t sl, int64_t ks, int64_t vs, int64_t mo,
              int64_t ml, double qk_scale, int64_t stride_pt, int64_t batch, int64_t hq, int64_t hkv, int64_t nsplit,
              int64_t ps, int64_t stream, int64_t occ, int64_t xa, int64_t xl, int64_t xc, int64_t xq, int64_t xo, int64_t xs,
              int64_t xg, double xe) {
  if (var == 14) return run<true, 4, 510, 2, false, false, false, false>(q, kc, vc, pt, sl, ks, vs, mo, ml, qk_scale, stride_pt,
                                                                         batch, hq, hkv, nsplit, ps, stream, occ, xa, xl, xc, xq,
                                                                         xo, xs, xg, xe);
  if (var == 15) return run<true, 4, 510, 2, false, false, true, false>(q, kc, vc, pt, sl, ks, vs, mo, ml, qk_scale, stride_pt,
                                                                        batch, hq, hkv, nsplit, ps, stream, occ, xa, xl, xc, xq, xo,
                                                                        xs, xg, xe);
  return -1;
}
}
#undef VFH
int64_t vfullh(int64_t var, int64_t q, int64_t kc, int64_t vc, int64_t pt, int64_t sl, int64_t ks, int64_t vs, int64_t mo,
              int64_t ml, double qk_scale, int64_t stride_pt, int64_t batch, int64_t hq, int64_t hkv, int64_t nsplit,
              int64_t ps, int64_t stream, int64_t occ) { return vfh::vfull(var, q, kc, vc, pt, sl, ks, vs, mo, ml, qk_scale, stride_pt, batch, hq, hkv, nsplit, ps, stream, occ); }
int64_t vfrx(int64_t var, int64_t q, int64_t kc, int64_t vc, int64_t pt, int64_t sl, int64_t ks, int64_t vs, int64_t mo,
              int64_t ml, double qk_scale, int64_t stride_pt, int64_t batch, int64_t hq, int64_t hkv, int64_t nsplit,
              int64_t ps, int64_t stream, int64_t occ, int64_t xa, int64_t xl, int64_t xc, int64_t xq, int64_t xo, int64_t xs,
              int64_t xg, double xe) { return vfh::vfrx_d(var, q, kc, vc, pt, sl, ks, vs, mo, ml, qk_scale, stride_pt, batch, hq, hkv, nsplit, ps, stream, occ, xa, xl, xc, xq, xo, xs, xg, xe); }
#include <cuda_fp8.h>
namespace p9k {
struct U4 { unsigned x, y, z, w; };
struct QnArgs {
  unsigned char* q_out; const long long* pos; const float* cos_sin; unsigned char* k_cache; unsigned char* v_cache;
  const long long* cache_loc; const float* k_scale; const float* v_scale; float eps; int hq, hkv, rope, scaled;
};
__device__ __forceinline__ float bf16r(float v) {
  unsigned short o;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(o) : "f"(v));
  return __uint_as_float((unsigned)o << 16);
}
"""
        + _CU_sa
        + _CU_mma
        + r"""__device__ __forceinline__ void mwait(unsigned long long* b, int parity) { // lint: ok E12
  unsigned ok = 0;
  while (!ok) {
    asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p;}"
                 : "=r"(ok) : "r"(sa(b)), "r"(parity) : "memory");
  }
}
constexpr int KT = 256, KC = 2;
template <int OT, int TT, int ST, int MX, int CW, int XW, int CV, int EM, int XRG = 0, int QN = 0, int LZ = 0>
__global__ void
__launch_bounds__((2 + XW + CV + CW) * 32) pkw(const U4* __restrict__ W, const float* __restrict__ rsc,
    const unsigned short* __restrict__ x, unsigned short* __restrict__ out, const int4* __restrict__ etab,
    const int* __restrict__ ecnt, int M, int N, int K, int T, const QnArgs qa
    , const float* __restrict__ lzw, float* __restrict__ lzss
    ) {
  constexpr int MI = OT / 16, NI = TT / 8;
  constexpr int XR = KT * 2 + 16;
  constexpr int B_BYTES = (MX || XRG) ? 0 : TT * XR, A_BYTES = MI * KC * 3072;
  constexpr int V_BYTES = CV ? MI * KC * 2 * 2048 : 0;
  constexpr int SB = B_BYTES + A_BYTES + V_BYTES;
  static_assert(CV == 0 || ST % CV == 0, "stages must be a multiple of the converter warps");
  static_assert(ST % CW == 0, "stages must be a multiple of the compute warps");
  extern __shared__ __align__(1024) unsigned char sm[];
  __shared__ __align__(8) unsigned long long full[ST], empty_[ST], conv[ST], xbar;
  __shared__ __align__(16) float red[CW][OT * TT];
  __shared__ int4 s_ent[MI * EM];
  __shared__ float s_ex[MI * EM][TT];
  __shared__ int s_rbeg[OT + 1];
  __shared__ float s_rsc[OT];
  __shared__ float s_lzw[LZ ? OT : 1];
  __shared__ float s_lzp[LZ ? CW : 1][LZ ? TT : 1];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int tile0 = blockIdx.x * MI, tok0 = blockIdx.y * TT;
  const int nkt = K / KT, XRF = K * 2 + 16;
  __shared__ float s_qn[QN ? OT * TT : 1];
  __shared__ float s_ssq;
  const unsigned short* const xs = x;
  unsigned char* const sbase = sm + (MX ? MX * XRF : 0);
  unsigned long long pol = 0;
  auto issue = [&](int kt, int part = 3) {
    const int s = kt % ST;
    unsigned char* st = sbase + s * SB;
    const int mv = (MX || XW || XRG) ? 0 : min(TT, M - tok0);
    if ((part & 1) && lane == 0) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(full + s)),
                   "r"(A_BYTES + mv * KT * 2) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   :: "r"(sa(st + B_BYTES)), "l"(W + ((unsigned long long)kt * T + tile0) * (KC * 192)), "r"(A_BYTES),
                      "r"(sa(full + s)), "l"(pol) : "memory");
    }
    __syncwarp();
    if ((part & 2) && lane < mv)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(sa(st + lane * XR)), "l"(xs + (unsigned long long)(tok0 + lane) * K + kt * KT), "r"(KT * 2),
                      "r"(sa(full + s)) : "memory");
  };
  if (warp == 0) {
    if (lane == 0) {
      for (int s = 0; s < ST; ++s) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sa(full + s)), "r"(1 + XW * 32) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sa(conv + s)) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sa(empty_ + s)) : "memory");
      }
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sa(&xbar)) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    }
    __syncwarp();
    if (MX) {
      const int mx = min(MX, M - tok0);
      if (lane == 0)
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(&xbar)), "r"(mx * K * 2) : "memory");
      __syncwarp();
      if (lane < mx)
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(sa(sm + lane * XRF)), "l"(xs + (unsigned long long)(tok0 + lane) * K), "r"(K * 2),
                        "r"(sa(&xbar)) : "memory");
    }
  }
  __syncthreads();
  if (warp == 0) {
    static_assert(!MX && !XW, "the input is safe under a dependent launch only for these configurations");
    for (int kt = 0; kt < ST && kt < nkt; ++kt) issue(kt, 1);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int kt = 0; kt < ST && kt < nkt; ++kt) issue(kt, 2);
    for (int kt = ST; kt < nkt; ++kt) {
      mwait(empty_ + kt % ST, ((kt / ST) - 1) & 1);
      issue(kt);
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  } else if (warp >= 2 && warp < 2 + XW) {
    const int lt = tid - 64;
    for (int kt = 0; kt < nkt; ++kt) {
      const int s = kt % ST;
      if (kt >= ST) mwait(empty_ + s, ((kt / ST) - 1) & 1);
      const unsigned dst = sa(sbase + s * SB);
      for (int u = lt; u < TT * (KT / 8); u += XW * 32) {
        const int row = u / (KT / 8), c16 = u % (KT / 8), tok = tok0 + row;
        if (tok < M)
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                       :: "r"(dst + row * XR + c16 * 16), "l"(xs + (unsigned long long)tok * K + kt * KT + c16 * 8) : "memory");
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(sa(full + s)) : "memory");
    }
  } else if (warp >= 2 + XW && warp < 2 + XW + CV) {
    for (int kt = warp - 2 - XW; kt < nkt; kt += CV) {
      const int s = kt % ST;
      mwait(full + s, (kt / ST) & 1);
      unsigned char* st = sbase + s * SB;
#pragma unroll
      for (int i = 0; i < MI * KC * 2; ++i) {
        const unsigned char* rec = st + B_BYTES + i * 1536 + lane * 16;
        const uint4 L0 = *(const uint4*)rec, L1 = *(const uint4*)(rec + 512), Nw = *(const uint4*)(rec + 1024);
        unsigned o[16];
        decq(L0.x, L0.y, Nw.x, o);
        decq(L0.z, L0.w, Nw.y, o + 4);
        decq(L1.x, L1.y, Nw.z, o + 8);
        decq(L1.z, L1.w, Nw.w, o + 12);
        uint4* v = (uint4*)(st + B_BYTES + A_BYTES + i * 2048) + lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) v[32 * j] = make_uint4(o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3]);
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sa(conv + s)) : "memory");
    }
  } else if (warp == 1) {
    for (int r = lane; r < OT; r += 32) s_rsc[r] = rsc[tile0 * 16 + r];
    if (LZ) for (int r = lane; r < OT; r += 32) s_lzw[r] = lzw[tile0 * 16 + r];
    int cnt[MI], pre[MI], tot = 0;
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) { cnt[mi] = ecnt[tile0 + mi]; pre[mi] = tot; tot += cnt[mi]; }
    for (int i = lane; i < MI * EM; i += 32) s_ent[i] = make_int4(0x7fffffff, 0, 0, 0);
    __syncwarp();
    for (int i = lane; i < MI * EM; i += 32) {
      const int mi = i / EM, j = i % EM;
      if (j < cnt[mi]) { int4 en = etab[(tile0 + mi) * EM + j]; en.x += mi * 16; s_ent[pre[mi] + j] = en; }
    }
    __syncwarp();
    for (int r = lane; r <= OT; r += 32) {
      int b = 0;
      while (b < tot && s_ent[b].x < r) ++b;
      s_rbeg[r] = b;
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int i = lane; i < MI * EM * TT; i += 32) {
      const int e = i / TT, tok = tok0 + i % TT;
      const int4 en = s_ent[e];
      s_ex[e][i % TT] = (en.x != 0x7fffffff && tok < M)
          ? __uint_as_float((unsigned)x[(unsigned long long)tok * K + en.y] << 16) : 0.f;
    }
    __syncwarp();
    asm volatile("bar.arrive 2, %0;" :: "n"(CW * 32 + 32) : "memory");
  } else {
    const int cw = warp - 2 - XW - CV, ct = tid - (2 + XW + CV) * 32;
    float acc[MI][NI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;
    if (MX) mwait(&xbar, 0);
    if (XRG) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      unsigned xA[NI][KC][16], xB[NI][KC][16];
      auto ldx2 = [&](int kt2, unsigned (&xd)[NI][KC][16]) {
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          const int tok = tok0 + ni * 8 + g;
#pragma unroll
          for (int c = 0; c < KC; ++c)
#pragma unroll
            for (int v = 0; v < 4; ++v) {
              uint4 u = make_uint4(0, 0, 0, 0);
              if (tok < M) {
                const unsigned short* p = xs + (unsigned long long)tok * K + kt2 * KT + c * 128 + 32 * t + 8 * v;
                asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"(p));
              }
              xd[ni][c][4 * v] = u.x; xd[ni][c][4 * v + 1] = u.y; xd[ni][c][4 * v + 2] = u.z; xd[ni][c][4 * v + 3] = u.w;
            }
        }
      };
      auto body = [&](int kt, const unsigned (&xc)[NI][KC][16]) {
        const int s = kt % ST;
        mwait(full + s, (kt / ST) & 1);
        const unsigned char* st = sbase + s * SB;
#pragma unroll
        for (int c = 0; c < KC; ++c) {
          unsigned a[MI][2][16];
#pragma unroll
          for (int mi = 0; mi < MI; ++mi)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const unsigned char* rec = st + ((mi * KC + c) * 2 + h) * 1536 + lane * 16;
              const uint4 L0 = *(const uint4*)rec, L1 = *(const uint4*)(rec + 512), Nw = *(const uint4*)(rec + 1024);
              decq(L0.x, L0.y, Nw.x, a[mi][h]);
              decq(L0.z, L0.w, Nw.y, a[mi][h] + 4);
              decq(L1.x, L1.y, Nw.z, a[mi][h] + 8);
              decq(L1.z, L1.w, Nw.w, a[mi][h] + 12);
            }
#pragma unroll
          for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int ni = 0; ni < NI; ++ni)
#pragma unroll
              for (int mi = 0; mi < MI; ++mi)
                mma(acc[mi][ni], a[mi][0][2 * j], a[mi][1][2 * j], a[mi][0][2 * j + 1], a[mi][1][2 * j + 1],
                    xc[ni][c][2 * j], xc[ni][c][2 * j + 1]);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sa(empty_ + s)) : "memory");
      };
      if (cw < nkt) ldx2(cw, xA);
      for (int kt = cw; kt < nkt; kt += 2 * CW) {
        if (kt + CW < nkt) ldx2(kt + CW, xB);
        body(kt, xA);
        if (kt + CW >= nkt) break;
        if (kt + 2 * CW < nkt) ldx2(kt + 2 * CW, xA);
        body(kt + CW, xB);
      }
    }
    for (int kt = cw; kt < (XRG ? 0 : nkt); kt += CW) {
      const int s = kt % ST;
      mwait(CV ? conv + s : full + s, (kt / ST) & 1);
      const unsigned char* st = sbase + s * SB;
#pragma unroll
      for (int c = 0; c < KC; ++c) {
        unsigned a[MI][2][16];
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            if (CV) {
              const uint4* v = (const uint4*)(st + B_BYTES + A_BYTES + ((mi * KC + c) * 2 + h) * 2048) + lane;
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                const uint4 u = v[32 * j];
                a[mi][h][4 * j] = u.x; a[mi][h][4 * j + 1] = u.y; a[mi][h][4 * j + 2] = u.z; a[mi][h][4 * j + 3] = u.w;
              }
              continue;
            }
            const unsigned char* rec = st + B_BYTES + ((mi * KC + c) * 2 + h) * 1536 + lane * 16;
            const uint4 L0 = *(const uint4*)rec, L1 = *(const uint4*)(rec + 512), Nw = *(const uint4*)(rec + 1024);
            decq(L0.x, L0.y, Nw.x, a[mi][h]);
            decq(L0.z, L0.w, Nw.y, a[mi][h] + 4);
            decq(L1.x, L1.y, Nw.z, a[mi][h] + 8);
            decq(L1.z, L1.w, Nw.w, a[mi][h] + 12);
          }
#pragma unroll
        for (int jp = 0; jp < 4; ++jp) {
          const int k0 = c * 128 + 32 * jp;
#pragma unroll
          for (int ni = 0; ni < NI; ++ni) {
            const int row = ni * 8 + (lane & 7), c16 = (k0 >> 3) + (lane >> 3);
            unsigned b0, b1, b2, b3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                         : "r"(MX ? sa(sm + min(row, MX - 1) * XRF + kt * KT * 2 + c16 * 16)
                               : sa(st + row * XR + c16 * 16)));
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
              mma(acc[mi][ni], a[mi][0][4 * jp], a[mi][1][4 * jp], a[mi][0][4 * jp + 1], a[mi][1][4 * jp + 1], b0, b1);
              mma(acc[mi][ni], a[mi][0][4 * jp + 2], a[mi][1][4 * jp + 2], a[mi][0][4 * jp + 3], a[mi][1][4 * jp + 3], b2, b3);
            }
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sa(empty_ + s)) : "memory");
    }
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni)
#pragma unroll
        for (int r = 0; r < 4; ++r)
          red[cw][(mi * 16 + g + 8 * (r >> 1)) * TT + ni * 8 + 2 * t + (r & 1)] = acc[mi][ni][r];
    asm volatile("bar.sync 2, %0;" :: "n"(CW * 32 + 32) : "memory");
    float lsq = 0.f;
    for (int i = ct; i < OT * TT; i += CW * 32) {
      const int row = i / TT, tok = tok0 + i % TT;
      if (tok >= M) continue;
      float v = red[0][i];
#pragma unroll
      for (int w = 1; w < CW; ++w) v += red[w][i];
      const int n = tile0 * 16 + row;
      v *= s_rsc[row];
      for (int e = s_rbeg[row]; e < s_rbeg[row + 1]; ++e) {
        const float xf = s_ex[e][i % TT];
        v = fmaf(-xf, __int_as_float(s_ent[e].w), v);
        v = fmaf(xf, __int_as_float(s_ent[e].z), v);
      }
      if constexpr (LZ != 0) { lsq = fmaf(v, v, lsq); v *= s_lzw[row]; }
      unsigned short o;
      asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(o) : "f"(v));
      out[(unsigned long long)tok * N + n] = o;
      if (QN) s_qn[i] = __uint_as_float((unsigned)o << 16);
    }
    if constexpr (LZ != 0) {
      static_assert(TT <= 32 && 32 % TT == 0, "one token per lane class");
#pragma unroll
      for (int o = TT; o < 32; o <<= 1) lsq += __shfl_xor_sync(~0u, lsq, o);
      if (lane < TT) s_lzp[cw][lane] = lsq;
      asm volatile("bar.sync 3, %0;" :: "n"(CW * 32) : "memory");
      if (ct < TT && tok0 + ct < M) {
        float s = s_lzp[0][ct];
#pragma unroll
        for (int w = 1; w < CW; ++w) s += s_lzp[w][ct];
        asm volatile("red.global.add.f32 [%0], %1;" :: "l"(lzss + (tok0 + ct) * 32), "f"(s) : "memory");
      }
    }
  }
  static_assert(QN == 0 || OT == 16, "one 64-column head on a 4-CTA cluster needs 16 output threads");
  if constexpr (QN != 0) {
    constexpr int D = 64;
    const int col0 = tile0 * 16, head = col0 / D, nqk = qa.hq + qa.hkv;
    if (head < nqk + qa.hkv) {
      const bool norm = head < nqk;
      __syncthreads();
      if (norm && tid == 0) {
        float sq = 0.f;
#pragma unroll
        for (int rr = 0; rr < 16; ++rr) sq = fmaf(s_qn[rr * TT], s_qn[rr * TT], sq);
        s_ssq = sq;
      }
      if (norm) asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
      if (tid < 16) {
        const int row = tid, c = col0 % D + row;
        float x = s_qn[row * TT];
        if (norm) {
          float tot = 0.f;
#pragma unroll
          for (int rk = 0; rk < 4; ++rk) {
            unsigned ra;
            float pv;
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(sa(&s_ssq)), "r"(rk));
            asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(pv) : "r"(ra) : "memory");
            tot += pv;
          }
          const float rstd = rsqrtf(tot * (1.f / D) + qa.eps);
          x *= rstd;
          if (qa.rope) {
            x = bf16r(x);
            const float xp = bf16r(s_qn[(row ^ 1) * TT] * rstd);
            const long long p = qa.pos[0];
            const float cs = qa.cos_sin[p * D + (c >> 1)], sn = qa.cos_sin[p * D + D / 2 + (c >> 1)];
            x = (c & 1) == 0 ? x * cs - xp * sn : xp * sn + x * cs;
          }
          x = bf16r(x);
        }
        if (head < qa.hq) {
          qa.q_out[col0 + row] = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
        } else {
          float kv = x;
          if (qa.scaled) kv = bf16r(__fdiv_rn(kv, head >= nqk ? *qa.v_scale : *qa.k_scale));
          kv = fminf(fmaxf(kv, -448.f), 448.f);
          const int kvh = head >= nqk ? head - nqk : head - qa.hq;
          unsigned char* dst = (head >= nqk ? qa.v_cache : qa.k_cache) + qa.cache_loc[0] * (qa.hkv * D) + kvh * D + c;
          *dst = __nv_cvt_float_to_fp8(kv, __NV_SATFINITE, __NV_E4M3);
        }
      }
      if (norm) asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
    }
  }
}
#undef TS
}
template <int OT, int TT, int ST, int MX, int CW, int XW, int CV, int XRG, int QN = 0, int LZ = 0>
static void c4_run(torch::Tensor w, torch::Tensor rsc, torch::Tensor x, torch::Tensor out, torch::Tensor etab,
                   torch::Tensor ecnt, int T, p9k::QnArgs qa = {}, const float* lzw = nullptr, float* lzss = nullptr, bool pdl = true, int pct = 0) {
  const int M = (int)x.size(0), K = (int)x.size(1), N = (int)out.size(1);
  const int smem = MX * (2 * K + 16) + ST * (((MX || XRG) ? 0 : TT * 528) + (OT / 16) * 2 * 3072);
  auto kern = p9k::pkw<OT, TT, ST, MX, CW, XW, CV, 64, XRG, QN, LZ>;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / OT, (M + TT - 1) / TT);
  cfg.blockDim = dim3((2 + XW + CV + CW) * 32);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[3];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = 4;
  attr[1].val.clusterDim.y = 1;
  attr[1].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = QN ? 2 : 1;
#if CUDART_VERSION >= 12040
  if (pct) {
    attr[cfg.numAttrs].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
    attr[cfg.numAttrs++].val.sharedMemCarveout = (unsigned)pct;
  }
#endif
  cudaLaunchKernelEx(&cfg, kern, (const p9k::U4*)w.data_ptr(), (const float*)rsc.data_ptr(),
                     (const unsigned short*)x.data_ptr(), (unsigned short*)out.data_ptr(), (const int4*)etab.data_ptr(),
                     (const int*)ecnt.data_ptr(), M, N, K, T, qa, lzw, lzss);
}
void pkw9(int64_t tac, torch::Tensor w, torch::Tensor rsc, torch::Tensor x, torch::Tensor out, torch::Tensor etab,
          torch::Tensor ecnt, int64_t T) {
  const bool pdl = !((tac >> 16) & 1);
  const int pct = (int)((tac >> 8) & 255);
  tac &= 255;
  c4_run<16, 8, 8, 0, 4, 0, 0, 1>(w, rsc, x, out, etab, ecnt, (int)T, {}, nullptr, nullptr, pdl, pct);
  if (pct && cudaGetLastError() != cudaSuccess) pkw9(tac | (pdl ? 0 : 65536), w, rsc, x, out, etab, ecnt, T);
}
void pkw9lz(torch::Tensor w, torch::Tensor rsc, torch::Tensor x, torch::Tensor out, torch::Tensor etab, torch::Tensor ecnt, int64_t T,
            torch::Tensor lzw, torch::Tensor lzss) {
  const int pct = (int)((T >> 32) & 255);
  c4_run<16, 8, 8, 0, 4, 0, 0, 1, 0, 1>(w, rsc, x, out, etab, ecnt, (int)(T & 0xffffffff), p9k::QnArgs{}, (const float*)lzw.data_ptr(),
                                       (float*)lzss.data_ptr(), (T >> 40) & 1, pct);
  if (pct && cudaGetLastError() != cudaSuccess) pkw9lz(w, rsc, x, out, etab, ecnt, T & ~(255LL << 32), lzw, lzss);
}
void pkw9q(torch::Tensor w, torch::Tensor rsc, torch::Tensor x, torch::Tensor out, torch::Tensor etab,
           torch::Tensor ecnt, int64_t T, torch::Tensor q, torch::Tensor pos, torch::Tensor cos_sin, torch::Tensor kc,
           torch::Tensor vc, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, double eps, int64_t hq, int64_t hkv,
           int64_t rope, int64_t scaled) {
  p9k::QnArgs qa{(unsigned char*)q.data_ptr(), rope ? (const long long*)pos.data_ptr() : nullptr,
                 rope ? (const float*)cos_sin.data_ptr() : nullptr, (unsigned char*)kc.data_ptr(),
                 (unsigned char*)vc.data_ptr(), (const long long*)loc.data_ptr(), (const float*)ks.data_ptr(),
                 (const float*)vs.data_ptr(), (float)eps, (int)hq, (int)hkv, (int)rope, (int)scaled};
  c4_run<16, 8, 8, 0, 4, 0, 0, 1, 1>(w, rsc, x, out, etab, ecnt, (int)T, qa);
}
__device__ __forceinline__ int nth_bit(uint32_t m, int n) {
  for (int i = 0; i < n; ++i) m &= m - 1;
  return __ffs(m) - 1;
}
template <bool FNS> __device__ __forceinline__ int nth_bitT(uint32_t m, int n) {
  if constexpr (FNS) return (int)__fns(m, 0u, n + 1);
  else return nth_bit(m, n);
}
__device__ __forceinline__ int nth_u(uint32_t m, int p, int lane) {
  return __popc(__ballot_sync(~0u, __popc(m & ((2u << lane) - 1u)) <= p));
}
struct RankSl { uint32_t s, r0, r1, r2; };
__device__ __forceinline__ RankSl rank_sl(uint32_t m, int lane) {
  const int j = __popc(m & ((1u << lane) - 1u));
  const bool b = (m >> lane) & 1u;
  return {__ballot_sync(~0u, b && j < 8), __ballot_sync(~0u, b && (j & 1)), __ballot_sync(~0u, b && (j & 2)),
          __ballot_sync(~0u, b && (j & 4))};
}
__device__ __forceinline__ int nth_sl(const RankSl& q, int n) {
  return __ffs(q.s & (n & 1 ? q.r0 : ~q.r0) & (n & 2 ? q.r1 : ~q.r1) & (n & 4 ? q.r2 : ~q.r2)) - 1;
}
#define D9_NTH(m, p) ((P64 || XS) ? nth_u(m, p, lane) : nth_bitT<P64>(m, p))
template <bool EF, int MODE, bool P64, int S = 3, bool FS = false, bool PN = false, bool XS = false, bool PNE = false, bool LZ = false>
__global__ void __launch_bounds__(256, 2)
moe_b1(const __nv_bfloat16* __restrict__ x, const int* ids, int P, const int* __restrict__ lo_ptr, int lo,
       int boff, int nloc,
       const uint4* __restrict__ c13, const uint4* __restrict__ s13, const float* __restrict__ gs13,
       __nv_bfloat16* __restrict__ inter, const uint4* __restrict__ c2, const uint4* __restrict__ s2,
       const float* __restrict__ gs2, __nv_bfloat16* __restrict__ y, int nt13_rt, int nt2_rt, int* __restrict__ ctr, int w2pf = 0,
       const __nv_bfloat16* __restrict__ pw = nullptr, float peps = 0.f,
       float* __restrict__ lzss = nullptr) {
  if constexpr (XS) { P = P64 ? 64 : 8; nloc = 32; }
  const int nt13 = (P64 || XS) ? 512 : nt13_rt, nt2 = (P64 || XS) ? 256 : nt2_rt;
  constexpr bool DB_ = XS;
  constexpr int MK = DB_ && MODE != 2 ? MODE : -1;
  extern __shared__ __align__(16) uint4 dyn0[];
  __shared__ __align__(16) float red[2][8][32][4];
  constexpr int Q = 4, NQ = 2, STAGE_U4 = (Q + 1) * 32;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  uint64_t pol = 0;
  if constexpr (EF) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  if (MODE != 1) asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __shared__ __align__(16) __nv_bfloat16 s_xn[PN ? KD : 8];
  if constexpr (PN && !PNE) {
    static_assert(MODE == 0 && !P64, "the pre-expert norm runs in the first expert launch at one token");
    __shared__ float s_ws[4];
    uint2 xr[KD / 512], wr[KD / 512];
    float acc = 0.f;
    if (tid < 128) {
#pragma unroll
      for (int k = 0; k < KD / 512; ++k) {
        xr[k] = __ldcg(reinterpret_cast<const uint2*>(x + k * 512 + 4 * tid));
        wr[k] = __ldg(reinterpret_cast<const uint2*>(pw + k * 512 + 4 * tid));
      }
#pragma unroll
      for (int k = 0; k < KD / 512; ++k) {
        const float x0 = __uint_as_float(xr[k].x << 16), x1 = __uint_as_float(xr[k].x & 0xffff0000u);
        const float x2 = __uint_as_float(xr[k].y << 16), x3 = __uint_as_float(xr[k].y & 0xffff0000u);
        acc = fmaf(x0, x0, acc);
        acc = fmaf(x1, x1, acc);
        acc = fmaf(x2, x2, acc);
        acc = fmaf(x3, x3, acc);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(~0u, acc, o);
      if (lane == 0) s_ws[warp] = acc;
    }
    __syncthreads();
    if (tid < 128) {
      const float total = (s_ws[0] + s_ws[2]) + (s_ws[1] + s_ws[3]);
      const float rstd = rsqrtf(total * (1.f / KD) + peps);
#pragma unroll
      for (int k = 0; k < KD / 512; ++k) {
        const float xs[4] = {__uint_as_float(xr[k].x << 16), __uint_as_float(xr[k].x & 0xffff0000u),
                             __uint_as_float(xr[k].y << 16), __uint_as_float(xr[k].y & 0xffff0000u)};
        const float ws[4] = {__uint_as_float(wr[k].x << 16), __uint_as_float(wr[k].x & 0xffff0000u),
                             __uint_as_float(wr[k].y << 16), __uint_as_float(wr[k].y & 0xffff0000u)};
#pragma unroll
        for (int v = 0; v < 4; ++v) s_xn[k * 512 + 4 * tid + v] = __float2bfloat16_rn(__fmul_rn(ws[v], __fmul_rn(rstd, xs[v])));
      }
    }
    __syncthreads();
  }
  uint2 fxr[PNE ? KD / 512 : 1], fwr[PNE ? KD / 512 : 1];
  if constexpr (PNE) {
    static_assert(PN && MODE == 0 && !P64, "the early norm form runs in the first expert launch at one token");
    if (tid < 128) {
#pragma unroll
      for (int k = 0; k < KD / 512; ++k) {
        fxr[k] = __ldcg(reinterpret_cast<const uint2*>(x + k * 512 + 4 * tid));
        fwr[k] = __ldg(reinterpret_cast<const uint2*>(pw + k * 512 + 4 * tid));
      }
    }
  }
  if (lo_ptr) lo = *lo_ptr;
  static_assert(!LZ || (P64 && XS && !PN && !PNE), "the pooler pair runs at eight tokens only");
  __shared__ float s_lzr[LZ ? 8 : 1];
  if constexpr (LZ && MODE == 0) if (tid < (P >> 3)) s_lzr[tid] = rsqrtf(__ldcg(lzss + tid * 32) * (1.f / KD) + 1e-5f);
#define B1_IDS(i) ids[i]
  int id = lane < P ? (B1_IDS(lane) - lo) & 255 : -1;
  if (id >= nloc) id = -1;
  int id1 = -1;
  if constexpr (P64) { id1 = 32 + lane < P ? (B1_IDS(32 + lane) - lo) & 255 : -1; if (id1 >= nloc) id1 = -1; }
  const uint32_t present = __reduce_or_sync(~0u, (id >= 0 ? (1u << id) : 0u) | (id1 >= 0 ? (1u << id1) : 0u));
  const int npass = __popc(present);
  const int G = XS ? 264 : (int)gridDim.x, bx = blockIdx.x;
  const int T13 = MODE == 1 ? 0 : npass * nt13, T2 = MODE == 0 ? 0 : npass * nt2;
  const unsigned uG = (npass == 2 && G > 256) ? 256u : (unsigned)G, ub = (unsigned)bx;
  const bool idle = ub >= uG;
  int a13, n13, a2, n2;
  if constexpr (XS) {
    if (P64 && npass == 2) {
      a13 = idle ? 0 : (int)((ub * (unsigned)T13) >> 8); n13 = idle ? 0 : (int)(((ub + 1u) * (unsigned)T13) >> 8) - a13;
      a2 = idle ? 0 : (int)((ub * (unsigned)T2) >> 8); n2 = idle ? 0 : (int)(((ub + 1u) * (unsigned)T2) >> 8) - a2;
    } else {
      a13 = (int)(ub * (unsigned)T13 / 264u); n13 = (int)((ub + 1u) * (unsigned)T13 / 264u) - a13;
      a2 = (int)(ub * (unsigned)T2 / 264u); n2 = (int)((ub + 1u) * (unsigned)T2 / 264u) - a2;
    }
  } else {
    a13 = idle ? 0 : (int)(ub * (unsigned)T13 / uG); n13 = idle ? 0 : (int)((ub + 1u) * (unsigned)T13 / uG) - a13;
    a2 = idle ? 0 : (int)(ub * (unsigned)T2 / uG); n2 = idle ? 0 : (int)((ub + 1u) * (unsigned)T2 / uG) - a2;
  }
  const int ntot = n13 + n2;
  const uint32_t raw_s = (uint32_t)__cvta_generic_to_shared(dyn0);
  uint32_t ring_a = ((raw_s + 1023u) & ~1023u) + 16u * (uint32_t)(warp * S * STAGE_U4 + lane);
  asm volatile("" : "+r"(ring_a));
  int ij = 0, iqq = 0, istage = 0, ikind = n13 > 0 ? 0 : 1;
  int ipass = ikind == 0 ? a13 / nt13 : a2 / nt2, itile = ikind == 0 ? a13 - ipass * nt13 : a2 - ipass * nt2;
  const uint4* cs = nullptr;
  const char* sc = nullptr;
  auto rebase = [&]() {
    const int e = D9_NTH(present, ipass);
    const bool ik0 = MK >= 0 ? MK == 0 : ikind == 0;
    const size_t tb = (size_t)(boff + e) * (ik0 ? nt13 : nt2) + itile;
    cs = (ik0 ? c13 : c2) + (tb * NKB + warp * 8) * 32 + lane;
    sc = reinterpret_cast<const char*>(ik0 ? s13 : s2) + (tb * 8 + warp) * 384;
  };
  if (ntot > 0) rebase();
  auto issue = [&]() {
    if (ij < ntot) {
      const uint32_t d = ring_a + (uint32_t)istage * (STAGE_U4 * 16);
#pragma unroll
      for (int u = 0; u < Q; ++u) cp16a<EF>(d + u * 512, cs + u * 32, pol);
      if (iqq == 0) {
        cpsmalla<8, EF>(d + Q * 512, sc + lane * 8, pol);
        cpsmalla<4, EF>(d + Q * 512 + 8, sc + 256 + lane * 4, pol);
      }
      cs += Q * 32;
      if (++iqq == NQ) {
        iqq = 0;
        if (++ij < ntot) {
          if (MK < 0 && ij == n13) { ikind = 1; ipass = a2 / nt2; itile = a2 - ipass * nt2; rebase(); }
          else if (++itile == ((MK >= 0 ? MK == 0 : ikind == 0) ? nt13 : nt2)) { itile = 0; ++ipass; rebase(); }
          else { cs += (NKB - 8) * 32; sc += 8 * 384; }
        }
      }
      if (++istage == S) istage = 0;
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };
#pragma unroll
  for (int s = 0; s < S - 1; ++s) issue();
  if constexpr (PNE) {
    static_assert(MODE == 0 && !P64, "the pre-expert norm runs in the first expert launch at one token");
    __shared__ float s_ws[4];
    auto& xr = fxr;
    auto& wr = fwr;
    float acc = 0.f;
    if (tid < 128) {
#pragma unroll
      for (int k = 0; k < KD / 512; ++k) {
        const float x0 = __uint_as_float(xr[k].x << 16), x1 = __uint_as_float(xr[k].x & 0xffff0000u);
        const float x2 = __uint_as_float(xr[k].y << 16), x3 = __uint_as_float(xr[k].y & 0xffff0000u);
        acc = fmaf(x0, x0, acc);
        acc = fmaf(x1, x1, acc);
        acc = fmaf(x2, x2, acc);
        acc = fmaf(x3, x3, acc);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(~0u, acc, o);
      if (lane == 0) s_ws[warp] = acc;
    }
    __syncthreads();
    if (tid < 128) {
      const float total = (s_ws[0] + s_ws[2]) + (s_ws[1] + s_ws[3]);
      const float rstd = rsqrtf(total * (1.f / KD) + peps);
#pragma unroll
      for (int k = 0; k < KD / 512; ++k) {
        const float xs[4] = {__uint_as_float(xr[k].x << 16), __uint_as_float(xr[k].x & 0xffff0000u),
                             __uint_as_float(xr[k].y << 16), __uint_as_float(xr[k].y & 0xffff0000u)};
        const float ws[4] = {__uint_as_float(wr[k].x << 16), __uint_as_float(wr[k].x & 0xffff0000u),
                             __uint_as_float(wr[k].y << 16), __uint_as_float(wr[k].y & 0xffff0000u)};
#pragma unroll
        for (int v = 0; v < 4; ++v) s_xn[k * 512 + 4 * tid + v] = __float2bfloat16_rn(__fmul_rn(ws[v], __fmul_rn(rstd, xs[v])));
      }
    }
    __syncthreads();
  }
  if (MODE == 1 && w2pf > 0 && npass >= 7 && tid == 0) {
    for (int r = (S - 1 + NQ - 1) / NQ; r < (S - 1 + NQ - 1) / NQ + w2pf && r < n2; ++r) {
      const int li = a2 + r, ps_ = li / nt2, tl = li - ps_ * nt2, ee = nth_bit(present, ps_);
      const size_t tb = (size_t)(boff + ee) * nt2 + tl;
      const char* cb = reinterpret_cast<const char*>(c2 + tb * NKB * 32);
      const char* sb = reinterpret_cast<const char*>(s2) + tb * 8 * 384;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], 16384;" ::"l"(cb) : "memory");
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], 16384;" ::"l"(cb + 16384) : "memory");
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], 3072;" ::"l"(sb) : "memory");
    }
  }
  int stage = S - 1, cnt = 0, kind = n13 > 0 ? 0 : 1;
  int pass = kind == 0 ? a13 / nt13 : a2 / nt2, tile = (kind == 0 ? a13 - pass * nt13 : a2 - pass * nt2) - 1;
  int e = 0, pn = 0, pcol = -1;
  float scp = 0.f;
  int oo = -1;
  uint32_t mq = 0;
  uint4 xv[16];
  auto route_pass = [&]() {
      e = D9_NTH(present, pass);
      mq = __ballot_sync(~0u, id == e);
      const uint32_t mq1 = P64 ? __ballot_sync(~0u, id1 == e) : 0u;
      const int n0 = __popc(mq);
      pn = n0 + __popc(mq1);
      const RankSl q0 = (P64 || XS) ? rank_sl(mq, lane) : RankSl{0u, 0u, 0u, 0u}, q1 = P64 ? rank_sl(mq1, lane) : RankSl{0u, 0u, 0u, 0u};
      {
        const int col = 2 * ((tid >> 1) & 3) + (tid & 1);
        pcol = tid < 64 && col < pn ? (col < n0 ? ((P64 || XS) ? nth_sl(q0, col) : nth_bitT<P64>(mq, col)) : 32 + (P64 ? nth_sl(q1, col - n0) : nth_bitT<P64>(mq1, col - n0))) : -1;
      }
      if constexpr (DB_) {
        if (tid < 64) scp = ((MK >= 0 ? MK == 0 : kind == 0) ? gs13 : gs2)[boff + e];
        oo = pcol >= 0 ? pcol * KD + (tid >> 3) : -1;
      }
      return g < pn ? (g < n0 ? ((P64 || XS) ? nth_sl(q0, g) : nth_bitT<P64>(mq, g)) : 32 + (P64 ? nth_sl(q1, g - n0) : nth_bitT<P64>(mq1, g - n0))) : -1;
  };
  int c0 = -1;
  if (MODE == 1 && ntot > 0) c0 = route_pass();
  if (MODE == 1) asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (LZ && MODE == 1) if (bx == 0 && tid < 16) lzss[tid * 32] = 0.f;
  for (int j = 0; j < ntot; ++j) {
    bool newpass = j == 0;
    if (MK < 0 && j == n13 && j > 0) { kind = 1; pass = a2 / nt2; tile = a2 - pass * nt2; newpass = true; }
    else if (++tile == ((MK >= 0 ? MK == 0 : kind == 0) ? nt13 : nt2)) { tile = 0; ++pass; newpass = true; }
    if (newpass) {
      cnt = 0;
      const int c = MODE == 1 && j == 0 ? c0 : route_pass();
      if (MODE == 2 && kind == 1) {
        if (tid == 0) {
          for (unsigned polls = 0;; ) {
            int v;
            asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(ctr + pass) : "memory");
            if (v >= nt13) break;
            if (++polls >> 26) __trap();
          }
        }
        __syncthreads();
      }
      if (c >= 0) {
        const __nv_bfloat16* srow = (MK >= 0 ? MK == 0 : kind == 0) ? x + (size_t)(c >> 3) * KD : inter + (size_t)c * KD;
        const uint4* xp = reinterpret_cast<const uint4*>(srow + warp * 512 + 16 * t);
#pragma unroll
        if (PN && kind == 0) {
          const uint4* sp = reinterpret_cast<const uint4*>(s_xn + warp * 512 + 16 * t);
          for (int u = 0; u < 8; ++u) { xv[2 * u] = sp[u * 8]; xv[2 * u + 1] = sp[u * 8 + 1]; }
        } else if constexpr (FS) {
          for (int u = 0; u < 8; ++u) { xv[2 * u] = ldl1(xp + u * 8); xv[2 * u + 1] = ldl1(xp + u * 8 + 1); }
        } else {
          for (int u = 0; u < 8; ++u) { xv[2 * u] = __ldcg(xp + u * 8); xv[2 * u + 1] = __ldcg(xp + u * 8 + 1); }
        }
      } else {
#pragma unroll
        for (int u = 0; u < 16; ++u) xv[u] = make_uint4(0, 0, 0, 0);
      }
    }
    ++cnt;
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    uint32_t w0 = 0, w1 = 0, w2 = 0;
#pragma unroll
    for (int qq = 0; qq < NQ; ++qq) {
      issue();
      if (++stage == S) stage = 0;
      asm volatile("cp.async.wait_group %0;\n" ::"n"(S - 1) : "memory");
      const uint32_t st = ring_a + (uint32_t)stage * (STAGE_U4 * 16);
      if (qq == 0) { const uint4 sv = lds128(st + Q * 512); w0 = sv.x; w1 = sv.y; w2 = sv.z; }
#pragma unroll
      for (int uu = 0; uu < Q; ++uu) {
        const int u = qq * Q + uu;
        uint32_t sg, sg8;
        split2(scl6(u, w0, w1, w2), sg, sg8);
        const uint4 cw = lds128(st + uu * 512);
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          uint32_t a[4];
          dq(pick(cw, jj), sg, sg8, a);
          const uint4& xw = xv[2 * u + (jj >> 1)];
          mma((jj & 1) ? acc2 : acc, a, (jj & 1) ? xw.z : xw.x, (jj & 1) ? xw.w : xw.y);
        }
      }
    }
    if constexpr (DB_) {
      *reinterpret_cast<float4*>(&red[j & 1][warp][lane][0]) =
          make_float4(acc[0] + acc2[0], acc[2] + acc2[2], acc[1] + acc2[1], acc[3] + acc2[3]);
      __syncthreads();
      if (oo >= 0) {
        const float* const rr = &red[j & 1][0][tid >> 1][2 * (tid & 1)];
        const float2 v0 = *reinterpret_cast<const float2*>(rr);
        float s0 = v0.x, s1 = v0.y;
#pragma unroll
        for (int w = 1; w < 8; ++w) { const float2 v = *reinterpret_cast<const float2*>(rr + w * 32 * 4); s0 += v.x; s1 += v.y; }
        float scv = scp * 128.f;
        if constexpr (LZ) if (MK == 0) scv *= s_lzr[pcol >> 3];
        if (MK >= 0 ? MK == 0 : kind == 0) inter[oo + tile * 8] = __float2bfloat16(silu_mm(s0 * scv) * (s1 * scv));
        else { y[oo + tile * 16] = __float2bfloat16(s0 * scv); y[oo + tile * 16 + 8] = __float2bfloat16(s1 * scv); }
      }
    } else {
    *reinterpret_cast<float4*>(&red[j & 1][warp][lane][0]) =
        make_float4(acc[0] + acc2[0], acc[1] + acc2[1], acc[2] + acc2[2], acc[3] + acc2[3]);
    __syncthreads();
    if (tid < 64) {
      const int l2 = tid >> 1, cc = tid & 1, g2 = l2 >> 2, col = 2 * (l2 & 3) + cc;
      if (pcol >= 0) {
        const int p = pcol;
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) { s0 += red[j & 1][w][l2][cc]; s1 += red[j & 1][w][l2][cc + 2]; }
        if (kind == 0) {
          float scv = gs13[boff + e] * 128.f;
          if constexpr (LZ) scv *= s_lzr[p >> 3];
          const float gt = s0 * scv, up = s1 * scv;
          inter[(size_t)p * KD + tile * 8 + g2] = __float2bfloat16(silu_mm(gt) * up);
        } else {
          const float scv = gs2[boff + e] * 128.f;
          y[(size_t)p * KD + tile * 16 + g2] = __float2bfloat16(s0 * scv);
          y[(size_t)p * KD + tile * 16 + g2 + 8] = __float2bfloat16(s1 * scv);
        }
      }
    }
    }
    if (MODE == 2 && kind == 0) {
      if (j + 1 == n13 || tile + 1 == nt13) {
        __syncthreads();
        if (tid == 0) { __threadfence(); atomicAdd(ctr + pass, cnt); }
      }
    }
  }
  if (MODE == 2) {
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      if (atomicAdd(ctr + 32, 1) == G - 1) {
        for (int q = 0; q < 33; ++q) ctr[q] = 0;
        __threadfence();
      }
    }
  }
}
template <bool EF, int MODE, bool P64, int S = 3, bool FS = false, bool PN = false, bool XS = false, bool PNE = false, bool LZ = false>
static void run_b1(torch::Tensor& x, torch::Tensor& ids, const int* lo_ptr, int lo, int boff, int nloc, torch::Tensor& c13, torch::Tensor& s13,
                   torch::Tensor& gs13, torch::Tensor& inter, torch::Tensor& c2, torch::Tensor& s2, torch::Tensor& gs2,
                   torch::Tensor& y, torch::Tensor& ctr, int grid, int w2pf = 0, const __nv_bfloat16* pw = nullptr, float peps = 0.f,
                   float* lzss = nullptr) {
  const int smem = 8 * S * 5 * 32 * 16 + 1024;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(moe_b1<EF, MODE, P64, S, FS, PN, XS, PNE, LZ>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(256);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, moe_b1<EF, MODE, P64, S, FS, PN, XS, PNE, LZ>, (const __nv_bfloat16*)x.data_ptr(), (const int*)ids.data_ptr<int>(),
                     (int)ids.numel(), lo_ptr, lo, boff, nloc, (const uint4*)c13.data_ptr(), (const uint4*)s13.data_ptr(),
                     (const float*)gs13.data_ptr<float>(), (__nv_bfloat16*)inter.data_ptr(), (const uint4*)c2.data_ptr(),
                     (const uint4*)s2.data_ptr(), (const float*)gs2.data_ptr<float>(), (__nv_bfloat16*)y.data_ptr(),
                     (int)c13.size(1), (int)c2.size(1), ctr.data_ptr<int>(), w2pf, pw, peps, lzss);
}
void b1mm(torch::Tensor x, torch::Tensor ids, torch::Tensor lo_t, int64_t lo, int64_t boff, int64_t nloc, torch::Tensor c13, torch::Tensor s13,
          torch::Tensor gs13, torch::Tensor inter, torch::Tensor c2, torch::Tensor s2, torch::Tensor gs2, torch::Tensor y,
          torch::Tensor ctr, int64_t grid, int64_t mode, int64_t w2pf) {
  const int* lo_ptr = lo_t.numel() ? lo_t.data_ptr<int>() : nullptr;
  auto launch = [&](auto f, int w2 = 0) { f(x, ids, lo_ptr, lo, boff, nloc, c13, s13, gs13, inter, c2, s2, gs2, y, ctr, grid, w2, nullptr, 0.f, nullptr); };
  if (mode & 32) {
    launch(run_b1<true, 0, true, 3, true, false, true>);
    launch(run_b1<true, 1, true, 3, true, false, true>, (int)w2pf);
    return;
  }
  if (ids.numel() > 32) {
    launch(run_b1<true, 0, true>);
    launch(run_b1<true, 1, true>, (int)w2pf);
  } else {
    launch(run_b1<true, 0, false>);
    launch(run_b1<true, 1, false>);
  }
}
void b1mmn(torch::Tensor x, torch::Tensor ids, torch::Tensor lo_t, int64_t lo, int64_t boff, int64_t nloc, torch::Tensor c13, torch::Tensor s13,
           torch::Tensor gs13, torch::Tensor inter, torch::Tensor c2, torch::Tensor s2, torch::Tensor gs2, torch::Tensor y,
           torch::Tensor ctr, int64_t grid, torch::Tensor pw, double eps) {
  const int* lo_ptr = lo_t.numel() ? lo_t.data_ptr<int>() : nullptr;
  auto launch = [&](auto f, bool pn = false) {
    f(x, ids, lo_ptr, lo, boff, nloc, c13, s13, gs13, inter, c2, s2, gs2, y, ctr, grid, 0, pn ? (const __nv_bfloat16*)pw.data_ptr() : nullptr,
      pn ? (float)eps : 0.f, nullptr);
  };
  launch(run_b1<true, 0, false, 3, true, true, true, true>, true);
  launch(run_b1<true, 1, false, 3, true, false, true>);
}
void b1lz(torch::Tensor x, torch::Tensor ids, torch::Tensor lo_t, int64_t lo, int64_t boff, int64_t nloc, torch::Tensor c13, torch::Tensor s13,
          torch::Tensor gs13, torch::Tensor inter, torch::Tensor c2, torch::Tensor s2, torch::Tensor gs2, torch::Tensor y,
          torch::Tensor ctr, int64_t grid, int64_t w2pf, torch::Tensor ss) {
  const int* lo_ptr = lo_t.numel() ? lo_t.data_ptr<int>() : nullptr;
  float* lzss = ss.data_ptr<float>();
  run_b1<true, 0, true, 3, true, false, true, false, true>(x, ids, lo_ptr, lo, boff, nloc, c13, s13, gs13, inter, c2, s2, gs2, y, ctr, grid, 0,
                                                            nullptr, 0.f, lzss);
  run_b1<true, 1, true, 3, true, false, true, false, true>(x, ids, lo_ptr, lo, boff, nloc, c13, s13, gs13, inter, c2, s2, gs2, y, ctr, grid,
                                                            (int)w2pf, nullptr, 0.f, lzss);
}
"""),
    "experts_wgmma": (
        r"""#define MOE_W_MODULE 1
#ifndef RIDERS
#define RIDERS 1
#endif
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>
constexpr int KD = 4096, NKB = 64, NE = 32;
"""
        + _CU_cp16
        + _CU_bmul
        + _CU_dq
        + _CU_dq2w_lo
        + _CU_dq2w_hi
        + _CU_split2
        + _CU_mma_2
        + _CU_pick
        + _CU_RT_NP
        + _CU_nn_hot
        + _CU_BLOB
        + _CU_route_k
        + _CU_so_tr
        + r"""
__device__ __forceinline__ float rksn_bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float rksn_rsqrt(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
template <int T, bool LD, bool NRM = false, int G = 128, bool TR = false, bool NC = false>
__global__ void __launch_bounds__(512, 2) route_ks(const int* ids, int lo, const int* __restrict__ lo_ptr, int nloc,
                                                   int* __restrict__ rt, const uint4* x, uint4* __restrict__ xg,
                                                   const float* xr, int xs, const __nv_bfloat16* __restrict__ W, float eps) {
  static_assert((G == 128 && (T == 128 || T == 256)) || (G == 64 && T == 128), "route_ks: T 128 / 256 on 128 CTAs or T 128 on 64; CTA c owns c + G k");
  static_assert(NMAX == 64, "route_ks: closed-form tiled base assumes passes of 64 rows");
  constexpr int K = T / G, NW = T / 32;
  __shared__ unsigned colw[NW][32];
  __shared__ unsigned char sl[K][32];
  __shared__ int dst[K][8], nh[K];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, c = blockIdx.x;
  __shared__ float nred[K][4];
  uint4 wq = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (NRM) wq = *reinterpret_cast<const uint4*>(W + 8 * tid);
  if constexpr (!LD) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (LD) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  int4 ia = make_int4(0, 0, 0, 0), ib = ia;
  if (tid < T) {
    ia = reinterpret_cast<const int4*>(ids)[2 * tid];
    ib = reinterpret_cast<const int4*>(ids)[2 * tid + 1];
  }
  if (lo_ptr) lo = *lo_ptr;
  uint4 xv[K];
  float4 xa[K], xb[K];
  if constexpr (NRM) {
    const int gq = tid >> 7, lt = tid & 127;
    if (gq < K) {
      const float* xq = xr + (size_t)(c + G * gq) * xs + 512;
      float acc = 0.0f;
#pragma unroll
      for (int k = 0; k < KD / 512; ++k) {
        const float4 q = *reinterpret_cast<const float4*>(xq + 512 * k + 4 * lt);
        const float a0 = rksn_bf(q.x), a1 = rksn_bf(q.y), a2 = rksn_bf(q.z), a3 = rksn_bf(q.w);
        acc = __fmaf_rn(a0, a0, acc);
        acc = __fmaf_rn(a1, a1, acc);
        acc = __fmaf_rn(a2, a2, acc);
        acc = __fmaf_rn(a3, a3, acc);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(~0u, acc, o));
      if (lane == 0) nred[gq][warp & 3] = acc;
    }
#pragma unroll
    for (int k = 0; k < K; ++k) {
      const float* xrow = xr + (size_t)(c + G * k) * xs + 512;
      xa[k] = *reinterpret_cast<const float4*>(xrow + 8 * tid);
      xb[k] = *reinterpret_cast<const float4*>(xrow + 8 * tid + 4);
    }
  } else {
#pragma unroll
    for (int k = 0; k < K; ++k) xv[k] = x[(size_t)(c + G * k) * (KD / 8) + tid];
  }
  if (tid < T) {
    const int v[8] = {ia.x, ia.y, ia.z, ia.w, ib.x, ib.y, ib.z, ib.w};
    unsigned msk = 0;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int e = (v[s] - lo) & 255;
      if (e < nloc) msk |= 1u << e;
    }
#pragma unroll
    for (int k = 0; k < K; ++k)
      if (tid == c + G * k) {
#pragma unroll
        for (int s = 0; s < 8; ++s) { const int e = (v[s] - lo) & 255; if (e < nloc) sl[k][e] = (unsigned char)s; }
      }
    unsigned col = msk;
#pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
      const unsigned lm = s == 16 ? 0x0000FFFFu : s == 8 ? 0x00FF00FFu : s == 4 ? 0x0F0F0F0Fu : s == 2 ? 0x33333333u : 0x55555555u;
      const unsigned o = __shfl_xor_sync(~0u, col, s);
      col = (lane & s) ? ((col & ~lm) | ((o >> s) & lm)) : ((col & lm) | ((o & lm) << s));
    }
    colw[warp][lane] = col;
  }
  if constexpr (NRM) {
    __syncthreads();
#pragma unroll
    for (int k = 0; k < K; ++k) {
      const float tot = __fadd_rn(__fadd_rn(nred[k][0], nred[k][2]), __fadd_rn(nred[k][1], nred[k][3]));
      const float rs = rksn_rsqrt(__fmaf_rn(tot, 0.000244140625f, eps));
      const float xv8[8] = {xa[k].x, xa[k].y, xa[k].z, xa[k].w, xb[k].x, xb[k].y, xb[k].z, xb[k].w};
      const unsigned wv[4] = {wq.x, wq.y, wq.z, wq.w};
      unsigned o[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float w0 = __uint_as_float(wv[i] << 16), w1 = __uint_as_float(wv[i] & 0xFFFF0000u);
        const float y0 = __fmul_rn(__fmul_rn(rs, rksn_bf(xv8[2 * i])), w0);
        const float y1 = __fmul_rn(__fmul_rn(rs, rksn_bf(xv8[2 * i + 1])), w1);
        const __nv_bfloat162 p = __floats2bfloat162_rn(y0, y1);
        o[i] = *reinterpret_cast<const unsigned*>(&p);
      }
      xv[k] = make_uint4(o[0], o[1], o[2], o[3]);
    }
  } else {
    __syncthreads();
  }
  int cnt = 0, s = 0, base = 0, pf = 0, tb0 = 0, np = 0;
  if (warp == 0) {
    int pre[K];
    unsigned own[K];
#pragma unroll
    for (int k = 0; k < K; ++k) { pre[k] = 0; own[k] = colw[(c + G * k) >> 5][lane]; }
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const int n = __popc(colw[w][lane]);
#pragma unroll
      for (int k = 0; k < K; ++k) pre[k] += w < ((c + G * k) >> 5) ? n : 0;
      cnt += n;
    }
    const int cs = (NC && cnt > NMAX) ? NN_MAX : NMAX;
    np = (cnt + cs - 1) / cs;
    const int sb = NC ? (np ? (np - 1) * ((cs + 15) >> 4) + ((cnt - (np - 1) * cs + 15) >> 4) : 0) : 4 * (cnt >> 6) + (((cnt & 63) + 15) >> 4);
    const int pk = cnt | (np << 12) | (sb << 20);
    s = pk;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int u = __shfl_up_sync(~0u, s, o); if (lane >= o) s += u; }
    const int ex = s - pk;
    base = ex & 0xfff; pf = (ex >> 12) & 0xff; tb0 = ex >> 20;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      const int t = c + G * k, b = t & 31;
      const bool hit = (own[k] >> b) & 1;
      const unsigned hm = __ballot_sync(~0u, hit);
      if (hit) {
        const int r = pre[k] + __popc(own[k] & ((1u << b) - 1)), q = base + r, qq = NC ? r / cs : r >> 6, ri = NC ? r - qq * cs : r & 63;
        const int pn = min(cs, cnt - qq * cs), nbp = (pn + 15) >> 4;
        dst[k][__popc(hm & ((1u << lane) - 1))] = NC ? (((64 * (tb0 + qq * ((cs + 15) >> 4)) + (ri >> 4)) << 11) | (nbp << 7) | ri)
                                                     : (((64 * (tb0 + 4 * qq) + (ri >> 4)) << 10) | (nbp << 6) | ri);
        rt[RT_PL + q] = 8 * t + sl[k][lane];
      }
      if (lane == 0) nh[k] = __popc(hm);
    }
  }
  __syncthreads();
  if (warp == 0 && c == 0) {
    rt[RT_PF + lane] = pf; rt[RT_NPE + lane] = np;
    if (lane == 31) { rt[RT_NP] = (s >> 12) & 0xff; rt[RT_NL] = s & 0xfff; }
    const int hcs = (NC && cnt > NMAX) ? NN_MAX : NMAX;
    for (int i = 0; i < np; ++i) {
      rt[RT_PO + pf + i] = base + i * hcs; rt[RT_PN + pf + i] = min(hcs, cnt - i * hcs); rt[RT_TB + pf + i] = 16 * (tb0 + i * (NC ? ((hcs + 15) >> 4) : 4));
    }
    if (lane < 2) rt[RT_PL + MAXPL + lane] = 0;
    rt[RT_PL + MAXPL + 2 + lane] = 0;
    if (lane == 0) *reinterpret_cast<unsigned long long*>(rt + RT_XGP) = (unsigned long long)xg;
  }
  const int j = tid >> 3, cc = tid & 7;
  if constexpr (TR)
#pragma unroll
    for (int k = 0; k < K; ++k) xv[k] = so_trs<16>(xv[k]);
#pragma unroll
  for (int k = 0; k < K; ++k) {
    const int n = nh[k];
    for (int h = 0; h < n; ++h) {
      const int d = dst[k][h], A = NC ? d >> 11 : d >> 10, nbp = NC ? (d >> 7) & 15 : (d >> 6) & 15, ri = NC ? d & 127 : d & 63;
      xg[((size_t)A + (size_t)j * nbp) * 128 + (ri & 15) * 8 + (cc ^ (ri & 7))] = xv[k];
    }
  }
}
void route_ksn(torch::Tensor ids, torch::Tensor lo_t, int64_t nloc, torch::Tensor rt, torch::Tensor rp, torch::Tensor w, double eps,
               torch::Tensor xg, int64_t ld, int64_t g) {
  const int* lp = lo_t.numel() ? lo_t.data_ptr<int>() : nullptr;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)((ld & 4) ? 128 : g));
  cfg.blockDim = dim3(512);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  const int* ip = ids.data_ptr<int>();
  int* rtp = rt.data_ptr<int>();
  uint4* gp = (uint4*)xg.data_ptr();
  const float* xp = (const float*)rp.data_ptr();
  const int xs = (int)rp.stride(0);
  const __nv_bfloat16* wp = (const __nv_bfloat16*)w.data_ptr();
  const uint4* nx = nullptr;
  const float fe = (float)eps;
  const bool l = ld & 2, tr = ld & 4;
  auto launch = [&](auto k) { return cudaLaunchKernelEx(&cfg, k, ip, 0, lp, (int)nloc, rtp, nx, gp, xp, xs, wp, fe); };
  if (ld & 8) launch(route_ks<128, true, true, 128, true, true>);
  else if (tr) launch(l ? route_ks<128, true, true, 128, true> : route_ks<128, false, true, 128, true>);
  else launch(l ? route_ks<128, true, true> : route_ks<128, false, true>);
}
"""
        + _CU_mkdesc
        + _CU_wgmma_nn_wide
        + _CU_decode2
        + _CU_lds128
        + _CU_lds32
        + _CU_route_norm_tk
        + r"""
void route_norm_tkr(torch::Tensor rp, torch::Tensor bias, torch::Tensor wts, torch::Tensor ids, double mult, double scale, double deps) {
  const int T = (int)rp.size(0);
  const int nrc = (T + 3) / 4;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)nrc);
  cfg.blockDim = dim3(128);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, route_norm_tk<4>, (const float*)rp.data_ptr(), (const float*)bias.data_ptr(),
                                             (float*)wts.data_ptr(), (int*)ids.data_ptr(), (float)mult, (float)scale, (float)deps,
                                             (const __nv_bfloat16*)nullptr, (__nv_bfloat16*)nullptr, 0.0f, (int)rp.stride(0), T, nrc);
}
"""),
    "experts_wgmma_host": r"""void wgfr2(torch::Tensor xg, torch::Tensor inter, torch::Tensor y, torch::Tensor rt, int64_t lo,
                                         torch::Tensor c13, torch::Tensor s13, torch::Tensor g13, torch::Tensor c2,
                                         torch::Tensor s2, torch::Tensor g2, int64_t grid, int64_t n8, int64_t stk,
                                         torch::Tensor ids, torch::Tensor lo_t, torch::Tensor t1sb, torch::Tensor t1map);
""",
    "experts_wgmma_t32_fold": (
        r"""#define MOE_W_MODULE 0
#define RIDERS 0
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>
constexpr int KD = 4096, NKB = 64, NE = 32;
"""
        + _CU_cp16
        + _CU_bmul
        + _CU_dq
        + _CU_split2
        + _CU_mma_2
        + _CU_pick
        + _CU_RT_NP
        + _CU_BLOB
        + _CU_route_k
        + _CU_mkdesc
        + _CU_decode2
        + _CU_lds128
        + _CU_lds32
        + r"""
"""),
    "experts_wgmma_t32_fold_host": r"""void wgff(torch::Tensor xg, torch::Tensor inter, torch::Tensor y, torch::Tensor cb,
                                                 int64_t lo, torch::Tensor c13, torch::Tensor s13, torch::Tensor g13,
                                                 torch::Tensor c2, torch::Tensor s2, torch::Tensor g2, int64_t grid, int64_t n8,
                                                 int64_t stk, torch::Tensor ids, torch::Tensor lo_t, torch::Tensor x);
void wgffn(torch::Tensor xg, torch::Tensor inter, torch::Tensor y, torch::Tensor cb, int64_t lo, torch::Tensor c13,
           torch::Tensor s13, torch::Tensor g13, torch::Tensor c2, torch::Tensor s2, torch::Tensor g2, int64_t grid, int64_t n8,
           int64_t stk, torch::Tensor ids, torch::Tensor lo_t, torch::Tensor x, torch::Tensor pw, double peps, int64_t spn);
""",
    "experts_wgmma_t256_compact": (
        r"""#ifndef RIDERS
#define RIDERS 1
#endif
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>
constexpr int KD = 4096, NKB = 64, NE = 32;
"""
        + _CU_cp16
        + _CU_bmul
        + _CU_scl
        + _CU_dq
        + _CU_dq2w_lo
        + _CU_dq2w_hi
        + _CU_split2
        + _CU_mma_2
        + _CU_pick
        + r""" // lint: ok E12
namespace bcp_compact {
__device__ __forceinline__ void tailupre_issue(const void* w, unsigned nst) {
  if (!nst) return;
  const unsigned u = nst << 16, g = gridDim.x, c = blockIdx.x, d = u / g, r = u % g;
  const unsigned a = d * c + r * c / g, b = d * (c + 1) + r * (c + 1) / g;
  if (b > a) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"((const char*)w + 16ull * a), "r"(16u * (b - a)) : "memory");
}
"""
        + _CU_RT_NP
        + _CU_nn_hot
        + _CU_BLOB
        + r"""
template <bool PT = false, bool LD = false, bool NC = false>
__global__ void __launch_bounds__(1024) route_k(const int* ids, int P, int lo, const int* __restrict__ lo_ptr, int nloc, int* __restrict__ rt,
                                                const uint4* x, uint4* __restrict__ xg) {
  __shared__ short loc[MAXPL], pl_s[MAXPL];
  const bool w0 = blockIdx.x == 0;
  __shared__ int cnt[32][33], run[32][33], tot[32], base[32], pf[32], npe[32], nl_s;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if constexpr (!LD) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (LD) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (lo_ptr) lo = *lo_ptr;
  for (int p = tid; p < P; p += 1024) {
    const int id = (ids[p] - lo) & 255;
    loc[p] = id < nloc ? id : -1;
  }
  cnt[warp][lane] = 0;
  __syncthreads();
  const int nb = (P + 1023) / 1024, p0 = warp * nb * 32;
  for (int b = 0; b < nb; ++b) {
    const int p = p0 + b * 32 + lane;
    const int e = p < P ? loc[p] : -1;
    const unsigned m = __match_any_sync(~0u, e);
    if (e >= 0 && lane == __ffs(m) - 1) cnt[e][warp] += __popc(m);
    __syncwarp();
  }
  __syncthreads();
  {
    const int v = cnt[warp][lane];
    int s = v;
    for (int o = 1; o < 32; o <<= 1) { const int u = __shfl_up_sync(~0u, s, o); if (lane >= o) s += u; }
    run[warp][lane] = s - v;
    if (lane == 31) tot[warp] = s;
  }
  __syncthreads();
  if (warp == 0) {
    const int cs = (NC && tot[lane] > NMAX) ? NN_MAX : NMAX;
    const int v = tot[lane], np = (v + cs - 1) / cs;
    int s = v, s2 = np;
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(~0u, s, o), u2 = __shfl_up_sync(~0u, s2, o);
      if (lane >= o) { s += u; s2 += u2; }
    }
    base[lane] = s - v; pf[lane] = s2 - np; npe[lane] = np;
    if (w0) {
      rt[RT_PF + lane] = s2 - np; rt[RT_NPE + lane] = np;
      if (lane == 31) { rt[RT_NP] = s2; rt[RT_NL] = s; }
    }
    if (lane == 31) nl_s = s;
  }
  __syncthreads();
  for (int b = 0; b < nb; ++b) {
    const int p = p0 + b * 32 + lane;
    const int e = p < P ? loc[p] : -1;
    const unsigned m = __match_any_sync(~0u, e);
    const int r0 = e >= 0 ? run[e][warp] : 0;
    if (e >= 0) {
      const int q = base[e] + r0 + __popc(m & ((1u << lane) - 1));
      pl_s[q] = p;
      if (w0) rt[RT_PL + q] = p;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(m) - 1) run[e][warp] += __popc(m);
    __syncwarp();
  }
  if (w0 && tid < 2) rt[RT_PL + MAXPL + tid] = 0;
  if (w0 && tid < 32) rt[RT_PL + MAXPL + 2 + tid] = 0;
  if (w0 && tid < 32) {
    const int cs = (NC && tot[tid] > NMAX) ? NN_MAX : NMAX;
    for (int q = 0; q < npe[tid]; ++q) {
      rt[RT_PO + pf[tid] + q] = base[tid] + q * cs;
      rt[RT_PN + pf[tid] + q] = min(cs, tot[tid] - q * cs);
    }
  }
  if constexpr (PT) {
    __shared__ int tbr[MAXPW];
    if (warp == 0) {
      int sb = 0;
      const int cs = (NC && tot[lane] > NMAX) ? NN_MAX : NMAX;
      for (int q = 0; q < npe[lane]; ++q) sb += ((min(cs, tot[lane] - q * cs) <= 8) ? 8 : (16 * ((min(cs, tot[lane] - q * cs) + 15) >> 4)));
      int sc = sb;
      for (int o = 1; o < 32; o <<= 1) { const int u2 = __shfl_up_sync(~0u, sc, o); if (lane >= o) sc += u2; }
      int b = sc - sb;
      for (int q = 0; q < npe[lane]; ++q) {
        const int p = pf[lane] + q;
        tbr[p] = b;
        if (w0) rt[RT_TB + p] = b;
        b += ((min(cs, tot[lane] - q * cs) <= 8) ? 8 : (16 * ((min(cs, tot[lane] - q * cs) + 15) >> 4)));
      }
      if (w0 && lane == 0) *reinterpret_cast<unsigned long long*>(rt + RT_XGP) = (unsigned long long)xg;
    }
    if (x == nullptr) return;
    __syncthreads();
    const int nl = nl_s, u = tid & 511, j = u >> 3, c = u & 7;
    for (int q = 2 * blockIdx.x + (tid >> 9); q < nl; q += 2 * gridDim.x) {
      const int rp = pl_s[q], e = loc[rp], r = q - base[e];
      const bool hc = NC && tot[e] > NMAX;
      const int qq = hc ? r / NN_MAX : r >> 6, ri = hc ? r - qq * NN_MAX : r & 63, cs = hc ? NN_MAX : NMAX;
      const int pn = min(cs, tot[e] - qq * cs), nbp = (pn + 15) >> 4, tb = tbr[pf[e] + qq];
      const int packed_rows = pn <= 8 ? 8 : 16 * nbp;
      xg[(size_t)tb * 512 + (size_t)j * packed_rows * 8 + (size_t)ri * 8 + (c ^ (ri & 7))] = x[(size_t)(rp >> 3) * (KD / 8) + u];
    }
  } else {
    if (x == nullptr) return;
    __syncthreads();
    const int nl = nl_s, u = tid & 511;
    for (int q = 2 * blockIdx.x + (tid >> 9); q < nl; q += 2 * gridDim.x)
      xg[(size_t)q * (KD / 8) + u] = x[(size_t)(pl_s[q] >> 3) * (KD / 8) + u];
  }
}
"""
        + _CU_mkdesc
        + _CU_wgmma_nn_wide
        + _CU_tabs
        + _CU_mbar
        + _CU_prep_scales
        + r"""
template <bool NN = false>
__device__ __forceinline__ void prep_loop4(uint8_t* ring, uint32_t bars, const volatile int* meta, uint32_t c7e) {
  const int lane = threadIdx.x & 31;
  int s = 0;
  uint32_t ph = 0u;
  while (true) {
    mbar_wait(bars + 8 * s, ph);
    if constexpr (NN) {
      const int mh = meta[s];
      if (mh >= 0 && (mh & NN_HOTB)) {
        const uint8_t* rh = ring + s * SLOT + NN_HP;
        const uint4 a0 = reinterpret_cast<const uint4*>(rh)[lane];
        const uint32_t ew = reinterpret_cast<const uint32_t*>(rh + 1024)[lane];
        uint4* prep = reinterpret_cast<uint4*>(ring + s * SLOT + NN_HP);
        __syncwarp();
        const uint32_t flip = ((uint32_t)mh >> 20) & 1024u;
        uint32_t pa[2], pv[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const uint32_t x = u ? (ew >> 16) : (ew & 0xFFFFu), c = x & 31u;
          pa[u] = (x >> 5) ^ flip;
          pv[u] = (c << 4) + 0x7C80u + (((c + 8u) & 32u) << 3);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint32_t o[8];
#pragma unroll
          for (int t = 0; t < 2; ++t) {
            const uint32_t w = t ? ((h & 1) ? a0.w : a0.y) : ((h & 1) ? a0.z : a0.x);
            o[4 * t] = ((w << 4) & 0x00F000F0u) | c7e;
            o[4 * t + 1] = (w & 0x00F000F0u) | c7e;
            o[4 * t + 2] = ((w >> 4) & 0x00F000F0u) | c7e;
            o[4 * t + 3] = ((w >> 8) & 0x00F000F0u) | c7e;
          }
          prep[lane + 32 * (2 * h)] = make_uint4(o[0], o[1], o[2], o[3]);
          prep[lane + 32 * (2 * h + 1)] = make_uint4(o[4], o[5], o[6], o[7]);
        }
        __syncwarp();
        uint16_t* p16 = reinterpret_cast<uint16_t*>(prep);
        if (pa[0] < 1024u) p16[pa[0]] = (uint16_t)pv[0];
        if (pa[1] < 1024u) p16[pa[1]] = (uint16_t)pv[1];
        __syncwarp();
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        mbar_arrive(bars + 8 * (2 * WS + s));
        if (++s == WS) { s = 0; ph ^= 1u; }
        continue;
      }
    }
    const uint8_t* raw = ring + s * SLOT + S_OFF;
    const uint4 a0 = reinterpret_cast<const uint4*>(raw)[lane];
    const uint4 a1 = reinterpret_cast<const uint4*>(raw + 512)[lane];
    const uint32_t ew = reinterpret_cast<const uint32_t*>(raw + 1024)[lane];
    const int m = meta[s];
    if (m < 0) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      mbar_arrive(bars + 8 * (2 * WS + s));
      return;
    }
    uint4* prep = reinterpret_cast<uint4*>(ring + s * SLOT + P_OFF);
    __syncwarp();
    const uint32_t flip = ((uint32_t)m >> 20) & 1024u;
    uint32_t pa[2], pv[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint32_t x = u ? (ew >> 16) : (ew & 0xFFFFu), c = x & 31u;
      pa[u] = (x >> 5) ^ flip;
      pv[u] = (c << 4) + 0x7C80u + (((c + 8u) & 32u) << 3);
    }
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const uint4 av = (h >> 1) ? a1 : a0;
      uint32_t o[8];
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        const uint32_t w = t ? ((h & 1) ? av.w : av.y) : ((h & 1) ? av.z : av.x);
        o[4 * t] = ((w << 4) & 0x00F000F0u) | c7e;
        o[4 * t + 1] = (w & 0x00F000F0u) | c7e;
        o[4 * t + 2] = ((w >> 4) & 0x00F000F0u) | c7e;
        o[4 * t + 3] = ((w >> 8) & 0x00F000F0u) | c7e;
      }
      prep[lane + 32 * (2 * h)] = make_uint4(o[0], o[1], o[2], o[3]);
      prep[lane + 32 * (2 * h + 1)] = make_uint4(o[4], o[5], o[6], o[7]);
    }
    __syncwarp();
    uint16_t* p16 = reinterpret_cast<uint16_t*>(prep);
    p16[pa[0]] = (uint16_t)pv[0];
    p16[pa[1]] = (uint16_t)pv[1];
    __syncwarp();
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    mbar_arrive(bars + 8 * (2 * WS + s));
    if (++s == WS) { s = 0; ph ^= 1u; }
  }
}
"""
        + _CU_produce
        + _CU_lds128
        + _CU_so_lds
        + r"""template <bool GATED, int NB, bool N8 = false, class RP = RingPos<false>, bool CS = false, bool MS = false, int NN = 0, bool PTS = false, // lint: ok E12
          bool SH = false, bool SO = false, bool BIG = (NB <= 2), bool HOT = false, bool SPL = false, bool UR = false>
__device__ __forceinline__ void consume_item(RP& k, uint8_t* ring, uint32_t ring_s, uint32_t bars, const int* rt,
                                             const float* gs, __nv_bfloat16* out, int lo, int e, int tb, int po, int pn, int ptb = 0,
                                             int qq = -1, int sslot = 0, float* sb = nullptr, int* smap = nullptr) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int j = warp;
  uint32_t c96 = 0x7C007C00u | ((uint32_t)lo >> 31);
  uint32_t sot = tid;
  if constexpr (SO) asm volatile("" : "+r"(c96), "+r"(sot));
  constexpr int NA = N8 ? 4 : NN ? NN / 2 : 8 * NB;
  constexpr int BSTRIDE = (N8 ? 8 : 16 * NB) * 128;
  float acc[NA];
#pragma unroll
  for (int i = 0; i < NA; ++i) acc[i] = 0.f;
  const float gsv = gs[lo + e];
  int pl0 = 0, pl1 = 0;
  if (!GATED) {
    if (lane < pn) pl0 = rt[RT_PL + po + lane];
    if (lane + 32 < pn) pl1 = rt[RT_PL + po + 32 + lane];
  }
  if constexpr (!SPL) qq = -1;
  const int kc0_ = qq < 0 ? 0 : qq * ((BIG ? WKS : WKC) / 4), kc1_ = qq < 0 ? (BIG ? WKS : WKC) : kc0_ + (BIG ? WKS : WKC) / 4;
  for (int kc = kc0_; kc < kc1_; ++kc, k.adv()) {
    const int s = k.s();
    mbar_wait(bars + 8 * ((SO ? 0 : 2 * WS) + s), k.ph());
    const uint8_t* st = ring + s * SLOT;
    const uint4* cs = reinterpret_cast<const uint4*>(st + C_OFF);
    const uint4* ps = reinterpret_cast<const uint4*>(st + P_OFF);
    const uint32_t sst_ = ring_s + s * SLOT;
    uint32_t sow = 0u, soy = 0u;
    if constexpr (SO) {
      const uint32_t srec = sst_ + (HOT ? NN_HP : (uint32_t)S_OFF);
      if constexpr (BIG) {
        sow = lds32(srec + 4 * sot);
        soy = __byte_perm(ldsu16(srec + 1024 + 2 * sot), sow, 0x6140);
      } else {
        soy = ldsu16(srec + 2 * sot);
        sow = __byte_perm(soy, ldsu8(srec + 512 + sot), 0x2410);
      }
    }
#define CSL(i) (SH ? lds128(sst_ + C_OFF + 16 * (i)) : cs[i])
#define PSL(i) (SH ? lds128(sst_ + P_OFF + 16 * (i)) : ps[i])
    if constexpr (MS) {
      static_assert(NA == 4, "the two-word code layout pairs the multi-stage path on the 8-row loop only");
      const int ln = lane & 7, lm = lane >> 3;
      const uint32_t bs_ = ring_s + s * SLOT + B_OFF;
#pragma unroll
      for (int kb = 0; kb < (BIG ? 4 : 2); ++kb) {
        const uint4 cw = CSL((kb >> 1) * 512 + (j * 2 + (kb & 1)) * 32 + lane);
        const uint4 pv = SO ? make_uint4(0u, 0u, 0u, 0u) : CS ? PSL((kb >> 1) * 128 + 64 * (j >> 2) + 8 * (j & 3) + g + 32 * (kb & 1))
                            : PSL((kb >> 1) * 128 + (j * 8 + g) * 2 + (kb & 1));
#pragma unroll
        for (int q = 0; q < 4; q += 2) {
          uint32_t b[4];
          const int c = (q + (lm >> 1)) * 2 + (lm & 1);
          const uint32_t ad = bs_ + kb * BSTRIDE + ln * 128 + ((c ^ ln) << 4);
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                       : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(ad) : "memory");
          uint32_t a2[2][4];
          uint32_t s0, s08, s1, s18;
          split2(SO ? so_pair<BIG>(kb, sow, soy, c96) : pick(pv, q), s0, s08);
          split2(SO ? so_pair<BIG>(kb, sow, soy, c96) : pick(pv, q + 1), s1, s18);
          dq2w(pick(cw, q), pick(cw, q + 1), s0, s08, s1, s18, a2[0], a2[1]);
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            uint32_t am[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) am[i] = a2[h][i];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                         : "r"(am[0]), "r"(am[1]), "r"(am[2]), "r"(am[3]), "r"(b[2 * h]), "r"(b[2 * h + 1]));
          }
        }
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      mbar_arrive(bars + 8 * (WS + s));
      continue;
    }
    if constexpr (HOT) {
      static_assert(SH && !BIG && !MS && !N8 && NN >= 72 && NN <= NN_MAX && CS, "long passes run as shared 128-column items only");
      uint32_t ah[2][4];
      uint64_t dsc = UR ? 0 : ((uint64_t)0x40000040u << 32) | __reduce_min_sync(~0u, mkdlo(ring_s + s * SLOT + B_OFF));
#pragma unroll
      for (int kb = 0; kb < 2; ++kb) {
        const uint4 cw = lds128(sst_ + NN_HC + 16 * ((j * 2 + kb) * 32 + lane));
        const uint4 pv = SO ? make_uint4(0u, 0u, 0u, 0u) : lds128(sst_ + NN_HP + 16 * (64 * (j >> 2) + 8 * (j & 3) + g + 32 * kb));
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          uint32_t s0, s08, s1, s18;
          split2(SO ? so_pair<BIG>(kb, sow, soy, c96) : pick(pv, 2 * p), s0, s08);
          split2(SO ? so_pair<BIG>(kb, sow, soy, c96) : pick(pv, 2 * p + 1), s1, s18);
          const uint32_t w0 = pick(cw, 2 * p), w1 = pick(cw, 2 * p + 1);
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int stp = kb * 4 + 2 * p + h;
            if (stp >= 2) asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
            if (h == 0) dq2w_lo(w0, w1, s0, s08, ah[stp & 1]);
            else dq2w_hi(w0, w1, s1, s18, ah[stp & 1]);
            fence_regs<NA>(acc);
            asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
            if (UR && stp == 0) dsc = ((uint64_t)0x40000040u << 32) | __reduce_min_sync(~0u, mkdlo(ring_s + s * SLOT + B_OFF));
            wgmma_nn<NN>(acc, ah[stp & 1], dsc);
            dsc += (stp & 3) < 3 ? 2ull : (uint64_t)((NN_HBB - 96) >> 4);
            asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
            if (stp == 7) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          }
        }
      }
      asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
      fence_regs<NA>(acc);
      mbar_arrive(bars + 8 * (WS + s));
      continue;
    }
    uint32_t a[8][4];
    uint64_t dsc = UR ? 0 : ((uint64_t)0x40000040u << 32) | __reduce_min_sync(~0u, mkdlo(ring_s + s * SLOT + B_OFF));
#pragma unroll
    for (int kb = 0; kb < (BIG ? 4 : 2); ++kb) {
      if (BIG && kb >= 2) asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      const uint4 cw = CSL((kb >> 1) * 512 + (j * 2 + (kb & 1)) * 32 + lane);
      const uint4 pv = SO ? make_uint4(0u, 0u, 0u, 0u) : CS ? PSL((kb >> 1) * 128 + 64 * (j >> 2) + 8 * (j & 3) + g + 32 * (kb & 1))
                          : PSL((kb >> 1) * 128 + (j * 8 + g) * 2 + (kb & 1));
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        uint32_t s0, s08, s1, s18;
        split2(SO ? so_pair<BIG>(kb, sow, soy, c96) : pick(pv, 2 * p), s0, s08);
        split2(SO ? so_pair<BIG>(kb, sow, soy, c96) : pick(pv, 2 * p + 1), s1, s18);
        dq2w(pick(cw, 2 * p), pick(cw, 2 * p + 1), s0, s08, s1, s18, a[(kb & 1) * 4 + 2 * p], a[(kb & 1) * 4 + 2 * p + 1]);
      }
      fence_regs<NA>(acc);
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      if (UR && kb == 0) dsc = ((uint64_t)0x40000040u << 32) | __reduce_min_sync(~0u, mkdlo(ring_s + s * SLOT + B_OFF));
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        if constexpr (N8) wgmma_n8(acc, a[(kb & 1) * 4 + q], dsc);
        else if constexpr (NN != 0) wgmma_nn<NN>(acc, a[(kb & 1) * 4 + q], dsc);
        else wgmma_nb<NB>(acc, a[(kb & 1) * 4 + q], dsc);
        dsc += q < 3 ? 2ull : (uint64_t)((BSTRIDE - 96) >> 4);
      }
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      if (kb == (BIG ? 3 : 1)) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    fence_regs<NA>(acc);
    mbar_arrive(bars + 8 * (WS + s));
  }
  const float sc = gsv * 128.f;
  const int tg = tb * 8 + j;
#pragma unroll
  for (int i = 0; i < NA / 4; ++i) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int col = 8 * i + 2 * t + h;
      int pq = 0;
      if constexpr (!GATED) { if (8 * i < 64) pq = __shfl_sync(~0u, 8 * i < 32 ? pl0 : pl1, col & 31); }
      if constexpr (SPL) {
        const float v0 = acc[4 * i + h] * sc, v1 = acc[4 * i + 2 + h] * sc;
        const float o0 = __shfl_xor_sync(~0u, v0, 4), o1 = __shfl_xor_sync(~0u, v1, 4);
        if (col < pn && !(g & 1)) {
          const size_t p = 8 * i < 64 ? pq : rt[RT_PL + po + col];
          red_f32x2(sb + p * KD + tg * 16 + g, v0, o0);
          red_f32x2(sb + p * KD + tg * 16 + g + 8, v1, o1);
        }
        continue;
      }
      if (col < pn) {
        const size_t p = GATED ? po + col : (8 * i < 64 ? pq : rt[RT_PL + po + col]);
        const float v0 = acc[4 * i + h] * sc, v1 = acc[4 * i + 2 + h] * sc;
        if (GATED) {
          float th;
          const float hg = v0 * 0.5f;
          asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(hg));
          const float r = fmaf(hg, th, hg);
          out[PTS ? (size_t)ptb * 1024 + (size_t)tb * (N8 ? 8 : 16 * NB) * 64 + (size_t)col * 64 + ((j ^ (col & 7)) << 3) + g
                  : p * KD + tg * 8 + g] = __float2bfloat16(r * v1);
        } else {
          out[p * KD + tg * 16 + g] = __float2bfloat16(v0);
          out[p * KD + tg * 16 + g + 8] = __float2bfloat16(v1);
        }
      }
    }
  }
}
struct GemmP { const uint4* codes; const uint4* scales; const float* gs; __nv_bfloat16* out; int ntb; int n8; int ms; };
template <bool PT = false>
__device__ __forceinline__ void produce_flat(const Tabs& T, const GemmP P13, const GemmP P2, int lo, int t13, int total,
                                             int* ctr, int* rdy, uint8_t* ring, uint32_t bars, volatile int* meta,
                                             const CUtensorMap* tm13, const CUtensorMap* tm2, const CUtensorMap* tm13h,
                                             const CUtensorMap* tm2h, int b8, bool ng = false) {
  int k = 0;
  const int* rt_ = ctr - (RT_PL + MAXPL);
  const char* xgt = PT ? reinterpret_cast<const char*>(*reinterpret_cast<const unsigned long long*>(rt_ + RT_XGP)) : nullptr;
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  while (true) {
    if (k >= WS) mbar_wait(bars + 8 * (WS + k % WS), ((k / WS) + 1) & 1);
    const int it = atomicAdd(ctr, 1);
    if (it >= total) {
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      meta[k % WS] = -1;
      mbar_arrive(bars + 8 * (k % WS));
      return;
    }
    const bool gated = it < t13;
    const uint4* pc = gated ? P13.codes : P2.codes;
    const uint4* ps_ = gated ? P13.scales : P2.scales;
    const int pntb = gated ? P13.ntb : P2.ntb;
    int e, pass, tb;
    decode2(T, gated ? it : it - t13, pntb, e, pass, tb);
    const int po = T.po[pass], nb = (T.pn[pass] + 15) >> 4;
    const bool h8 = b8 && (gated ? P13.n8 : P2.n8) && T.pn[pass] <= 8;
    const CUtensorMap* tmap = gated ? (h8 ? tm13h : tm13) : (h8 ? tm2h : tm2);
    const bool big = nb <= 2;
    const bool l8 = ng && nb >= 2 && T.pn[pass] - 16 * (nb - 1) <= 8;
    const CUtensorMap* tmapl = l8 ? (gated ? tm13h : tm2h) : tmap;
    const size_t blk0 = ((size_t)(lo + e) * pntb + tb) * WKC;
    if (!gated) {
      const int need = P13.ntb * T.np[e];
      spin_ge(rdy + e, need);
      asm volatile("fence.proxy.async.global;" ::: "memory");
    }
    for (int kc = 0; kc < (big ? WKS : WKC); ++kc, ++k) {
      const int s = k % WS;
      if (kc > 0 && k >= WS) mbar_wait(bars + 8 * (WS + s), ((k / WS) + 1) & 1);
      meta[s] = it;
      const uint32_t full = bars + 8 * s;
      const uint32_t st = (uint32_t)__cvta_generic_to_shared(ring + s * SLOT);
      const int kk = big ? 2 * kc : kc;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(full),
                   "r"((big ? 18432 + nb * 8192 : 9216 + nb * 4096) - ((h8 || (l8 && !PT)) ? (big ? 4096 : 2048) : 0)) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                   ::"r"(st + C_OFF), "l"(pc + (blk0 + kk) * 512), "r"(big ? 16384 : 8192), "r"(full), "l"(pol) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                   ::"r"(st + S_OFF), "l"(ps_ + (blk0 + kk) * 64), "r"(big ? 2048 : 1024), "r"(full), "l"(pol) : "memory");
      if constexpr (PT) {
        const int nreg = big ? 4 : 2, rs = big ? BREG : 2 * BREG;
        const char* xb = (gated ? xgt : reinterpret_cast<const char*>(P13.out)) + ((size_t)4 * rt_[RT_TB + pass] + (size_t)kc * nreg * nb) * 2048;
        if (!h8 && nb * 2048 == rs) {
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                       ::"r"(st + B_OFF), "l"(xb), "r"(nreg * nb * 2048), "r"(full) : "memory");
        } else {
          for (int h = 0; h < nreg; ++h)
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                         ::"r"(st + B_OFF + h * rs), "l"(xb + (size_t)h * nb * 2048), "r"(h8 ? 1024 : nb * 2048), "r"(full) : "memory");
        }
      } else {
      for (int i = 0; i < nb; ++i)
        for (int h = 0; h < (big ? 4 : 2); ++h)
          asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                       ::"r"(st + B_OFF + h * (big ? BREG : 2 * BREG) + i * 2048), "l"(i == nb - 1 ? tmapl : tmap), "r"(kc * (big ? 256 : 128) + h * 64),
                         "r"(po + 16 * i), "r"(full)
                       : "memory");
      }
    }
  }
}
template <bool BIG, int NB, bool H8, bool L8, bool PT, bool F8 = false, bool SO = false, bool SPL = false>
__device__ __forceinline__ void produce_item(int it, int& k, int& s, uint32_t& ph, const uint8_t* pb, const uint8_t* sb, int po,
                                             const CUtensorMap* tmap, const CUtensorMap* tmapl, const char* xbi,
                                             uint32_t bars, uint32_t ring0, volatile int* meta, uint64_t pol, int qq = -1) {
  constexpr int NST = BIG ? WKS : WKC, H = BIG ? 4 : 2, HB = BIG ? BREG : 2 * BREG, KW = BIG ? 256 : 128;
  if constexpr (!SPL) qq = -1;
  const int kc0 = qq < 0 ? 0 : qq * (NST / 4), kc1 = qq < 0 ? NST : kc0 + NST / 4;
  constexpr int BS = SO ? BLOBSO : BLOB, BL = SO ? BLOB6 : BLOB;
  constexpr uint32_t TX = (F8 ? (BIG ? 18432 + NB * 8192 : 9216 + NB * 4096) : SO ? (BIG ? BLOB6 + NB * 8192 : 8960 + NB * 4096) : (BIG ? BLOB + NB * 8192 : 8832 + NB * 4096))
                         - ((H8 || (L8 && !PT)) ? (BIG ? 4096 : 2048) : 0);
#pragma unroll 1
  for (int kc = kc0; kc < kc1; ++kc) {
    if (kc > kc0 && k >= WS) mbar_wait(bars + 8 * (WS + s), ph ^ 1u);
    meta[s] = (BIG || F8) ? it : (it | ((kc & 1) << 30));
    const uint32_t full = bars + 8 * s;
    const uint32_t st = ring0 + s * SLOT;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(full), "n"(TX) : "memory");
    if constexpr (BIG) {
      if constexpr (F8) {
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                     ::"r"(st + C_OFF), "l"(pb + (size_t)kc * BLOB), "n"(16384), "r"(full), "l"(pol) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                     ::"r"(st + S_OFF), "l"(sb + (size_t)kc * 2048), "n"(2048), "r"(full), "l"(pol) : "memory");
      } else
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                   ::"r"(st + C_OFF), "l"(pb + (size_t)kc * BS), "n"(BL), "r"(full), "l"(pol) : "memory");
    } else {
      const uint8_t* q = pb + (size_t)(kc >> 1) * BS;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                   ::"r"(st + C_OFF), "l"(q + (kc & 1) * 8192), "n"(8192), "r"(full), "l"(pol) : "memory");
      if constexpr (SO) {
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                     ::"r"(st + S_OFF), "l"(q + BLOB6 + (kc & 1) * SB6W), "n"(SB6W), "r"(full), "l"(pol) : "memory");
      } else if constexpr (F8) {
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                     ::"r"(st + S_OFF), "l"(sb + (size_t)kc * 1024), "n"(1024), "r"(full), "l"(pol) : "memory");
      } else {
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                   ::"r"(st + S_OFF), "l"(q + 16384 + (kc & 1) * 512), "n"(512), "r"(full), "l"(pol) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                   ::"r"(st + S_OFF + 1024), "l"(q + 17408), "n"(128), "r"(full), "l"(pol) : "memory");
      }
    }
    if constexpr (PT) {
      constexpr int BYTES = H * (H8 ? 1024 : NB * 2048);
      const char* xb = xbi + (size_t)kc * BYTES;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(st + B_OFF), "l"(xb), "n"(BYTES), "r"(full) : "memory");
    } else {
      const int kx = kc * KW;
#pragma unroll
      for (int i = 0; i < NB; ++i)
#pragma unroll
        for (int h = 0; h < H; ++h)
          asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                       ::"r"(st + B_OFF + h * HB + i * 2048), "l"((L8 && i == NB - 1) ? tmapl : tmap), "r"(kx + h * 64),
                         "r"(po + 16 * i), "r"(full)
                       : "memory");
    }
    ++k;
    if (++s == WS) { s = 0; ph ^= 1u; }
  }
}
template <bool PT, bool SO = false>
__device__ __forceinline__ void produce_item_hot(int it, int& k, int& s, uint32_t& ph, const uint8_t* pb, int nb, int nn,
                                                 const char* xbi, uint32_t bars, uint32_t ring0, volatile int* meta, uint64_t pol) {
  static_assert(PT, "long passes need the pre-tiled image");
  const uint32_t bb = (uint32_t)nn * 128u, tx = 2u * bb + (SO ? 8960u : 8832u);
#pragma unroll 1
  for (int kc = 0; kc < WKC; ++kc) {
    if (kc > 0 && k >= WS) mbar_wait(bars + 8 * (WS + s), ph ^ 1u);
    meta[s] = it | ((kc & 1) << 30) | NN_HOTB;
    const uint32_t full = bars + 8 * s;
    const uint32_t st = ring0 + s * SLOT;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(full), "r"(tx) : "memory");
    const uint8_t* q = pb + (size_t)(kc >> 1) * (SO ? BLOBSO : BLOB);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                 ::"r"(st + NN_HC), "l"(q + (kc & 1) * 8192), "n"(8192), "r"(full), "l"(pol) : "memory");
    if constexpr (SO) {
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                   ::"r"(st + NN_HP), "l"(q + BLOB6 + (kc & 1) * SB6W), "n"(SB6W), "r"(full), "l"(pol) : "memory");
    } else {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                 ::"r"(st + NN_HP), "l"(q + 16384 + (kc & 1) * 512), "n"(512), "r"(full), "l"(pol) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                 ::"r"(st + NN_HP + 1024), "l"(q + 17408), "n"(128), "r"(full), "l"(pol) : "memory");
    }
    const char* xb = xbi + (size_t)kc * 2 * nb * 2048;
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 ::"r"(st), "l"(xb), "r"(bb), "r"(full) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 ::"r"(st + NN_HBB), "l"(xb + (size_t)nb * 2048), "r"(bb), "r"(full) : "memory");
    ++k;
    if (++s == WS) { s = 0; ph ^= 1u; }
  }
}
template <bool PT = false, bool F8 = false, bool NN = false, bool SO = false, bool TS = false>
__device__ __forceinline__ void produce_flat_pd(const Tabs& T, const GemmP P13, const GemmP P2, int lo, int t13, int total,
                                             int* ctr, int* rdy, uint8_t* ring, uint32_t bars, volatile int* meta,
                                             const CUtensorMap* tm13, const CUtensorMap* tm2, const CUtensorMap* tm13h,
                                             const CUtensorMap* tm2h, int b8, bool ng = false, bool stat = false, int t2s = 1 << 30) {
  int k = 0, s = 0;
  bool first = stat;
  uint32_t ph = 0;
  const uint32_t ring0 = (uint32_t)__cvta_generic_to_shared(ring);
  const int* rt_ = ctr - (RT_PL + MAXPL);
  const char* xgt = PT ? reinterpret_cast<const char*>(*reinterpret_cast<const unsigned long long*>(rt_ + RT_XGP)) : nullptr;
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  while (true) {
    if (k >= WS) mbar_wait(bars + 8 * (WS + s), ph ^ 1u);
    const int it = first ? (int)blockIdx.x : (stat ? (int)gridDim.x : 0) + atomicAdd(ctr, 1);
    first = false;
    if (it >= total) {
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      meta[s] = -1;
      mbar_arrive(bars + 8 * s);
      return;
    }
    const bool gated = it < t13;
    const uint4* pc = gated ? P13.codes : P2.codes;
    const bool xs = PT && !F8 && ng;
    const int pntb = xs ? (gated ? 64 : 32) : (gated ? P13.ntb : P2.ntb);
    int e, pass, tb, qq = -1;
    const int i2 = (TS && !gated) ? tail_item<4>(it - t13, t2s, qq) : it - t13;
    if (xs) {
      if (gated) decode2s<6>(T, it, e, pass, tb);
      else decode2s<5>(T, i2, e, pass, tb);
    } else decode2(T, gated ? it : i2, pntb, e, pass, tb);
    const int po = T.po[pass], pn = T.pn[pass], nb = (pn + 15) >> 4;
    const bool h8 = b8 && (gated ? P13.n8 : P2.n8) && pn <= 8;
    const CUtensorMap* tmap = gated ? (h8 ? tm13h : tm13) : (h8 ? tm2h : tm2);
    const bool l8 = !PT && ng && nb >= 2 && pn - 16 * (nb - 1) <= 8;
    const CUtensorMap* tmapl = gated ? tm13h : tm2h;
    const uint8_t* pb = reinterpret_cast<const uint8_t*>(pc) + (((size_t)(lo + e) * pntb + tb) * WKC >> 1) * (size_t)(SO ? BLOBSO : BLOB);
    const uint8_t* sb = F8 ? reinterpret_cast<const uint8_t*>(gated ? P13.scales : P2.scales) + ((size_t)(lo + e) * pntb + tb) * WKC * 1024
                           : nullptr;
    const char* xbi = PT ? (gated ? xgt : reinterpret_cast<const char*>(P13.out)) + (size_t)4 * rt_[RT_TB + pass] * 2048 : nullptr;
    if (!gated) {
      const int need = (xs ? 64 : P13.ntb) * T.np[e];
      spin_ge(rdy + e, need);
      asm volatile("fence.proxy.async.global;" ::: "memory");
    }
#define PI(BIG_, NB_, H8_, L8_) ((TS && qq >= 0) ? produce_item<BIG_, NB_, H8_, L8_, PT, F8, SO, TS>(it, k, s, ph, pb, sb, po, tmap, tmapl, xbi, bars, ring0, meta, pol, qq) \
                                             : produce_item<BIG_, NB_, H8_, L8_, PT, F8, SO>(it, k, s, ph, pb, sb, po, tmap, tmapl, xbi, bars, ring0, meta, pol))
    switch (nb) {
      case 1: if (h8) PI(true, 1, true, false); else PI(true, 1, false, false); break;
      case 2: if (l8) PI(true, 2, false, true); else PI(true, 2, false, false); break;
      case 3: if (l8) PI(false, 3, false, true); else PI(false, 3, false, false); break;
      default:
        if constexpr (NN) {
          if (nb > 4) { produce_item_hot<PT, SO>(it, k, s, ph, pb, nb, (pn + 7) & ~7, xbi, bars, ring0, meta, pol); break; }
        }
        if (l8) PI(false, 4, false, true); else PI(false, 4, false, false); break;
    }
#undef PI
  }
}
template <bool GATED, bool CS, class RP, bool NG = false, bool PTS = false, bool NNI = false, bool SO = false, bool SPL = false, bool UR = false>
__device__ __forceinline__ void consume_dispatch(RP& k, uint8_t* ring, uint32_t ring_s, uint32_t bars, const int* rt,
                                                 const GemmP P, int lo, int e, int tb, int po, int pn, int ptb = 0, int qq = -1,
                                                 int sslot = 0, float* sb = nullptr, int* smap = nullptr) {
  if constexpr (NG && RIDERS) asm volatile("" : "+r"(ring_s));
  switch ((pn + 15) >> 4) {
    case 1:
      if (P.n8 && pn <= 8 && P.ms) consume_item<GATED, 1, true, RP, CS, true, 0, PTS, (NG || SO) && RIDERS, SO, true, false, SPL, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, qq, sslot, sb, smap);
      else if (P.n8 && pn <= 8) consume_item<GATED, 1, true, RP, CS, false, 0, PTS, (NG || SO) && RIDERS, SO, true, false, SPL, UR>(k,
          ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, qq, sslot, sb, smap);
      else consume_item<GATED, 1, false, RP, CS, false, 0, PTS, (NG || SO) && RIDERS, SO, true, false, SPL, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, qq, sslot, sb, smap);
      break;
    case 2:
      if (NG && pn <= 24) consume_item<GATED, 2, false, RP, CS, false, 24, PTS, (NG || SO) && RIDERS, SO, true, false, SPL, UR>(k, ring,
          ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, qq, sslot, sb, smap);
      else consume_item<GATED, 2, false, RP, CS, false, 0, PTS, (NG || SO) && RIDERS, SO, true, false, SPL, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, qq, sslot, sb, smap);
      break;
    case 3:
      if (NG && pn <= 40) consume_item<GATED, 3, false, RP, CS, false, 40, PTS, (NG || SO) && RIDERS, SO, false, false, SPL, UR>(k,
          ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, qq, sslot, sb, smap);
      else consume_item<GATED, 3, false, RP, CS, false, 0, PTS, (NG || SO) && RIDERS, SO, false, false, SPL, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, qq, sslot, sb, smap);
      break;
    default:
      if constexpr (NNI) {
        if (pn > 64) {
          if (pn > 96) consume_item<GATED, 7, false, RP, CS, false, 104, PTS, true, SO, false, true, false, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb);
          else if (pn > 88) consume_item<GATED, 6, false, RP, CS, false, 96, PTS, true, SO, false, true, false, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb);
          else if (pn > 80) consume_item<GATED, 6, false, RP, CS, false, 88, PTS, true, SO, false, true, false, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb);
          else if (pn > 72) consume_item<GATED, 5, false, RP, CS, false, 80, PTS, true, SO, false, true, false, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb);
          else consume_item<GATED, 5, false, RP, CS, false, 72, PTS, true, SO, false, true, false, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb);
          break;
        }
      }
      if (NG && pn <= 56) consume_item<GATED, 4, false, RP, CS, false, 56, PTS, (NG || SO) && RIDERS, SO, false, false, SPL, UR>(k,
          ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, qq, sslot, sb, smap);
      else consume_item<GATED, 4, false, RP, CS, false, 0, PTS, (NG || SO) && RIDERS, SO, false, false, SPL, UR>(k, ring, ring_s, bars, rt, P.gs, P.out, lo, e, tb, po, pn, ptb, qq, sslot, sb, smap);
      break;
  }
}
template <bool CS_ = false, bool RC_ = false, bool NG_ = false, bool PT_ = false, bool PD_ = false, bool F8_ = false, bool RF_ = false, bool AQ_ = false, bool SO_ = false, bool TS_ = false>
__global__ void __launch_bounds__(SO_ ? 288 : 320, 2)
wg_flat(const __grid_constant__ CUtensorMap tm13, const __grid_constant__ CUtensorMap tm2, const int* __restrict__ rt,
        int lo, const GemmP P13, const GemmP P2, const __grid_constant__ CUtensorMap tm13h,
        const __grid_constant__ CUtensorMap tm2h, int b8, const int* __restrict__ ids = nullptr, int P = 0, const int* __restrict__ lo_ptr = nullptr, int nloc = 0,
        float* __restrict__ sbuf = nullptr, int* __restrict__ smap = nullptr, int spn = 0) {
  extern __shared__ uint8_t dyn_raw[];
  __shared__ Tabs T;
  __shared__ __align__(8) uint64_t bar_s[3 * WS];
  __shared__ volatile int meta_s[WS];
  const int tid = threadIdx.x, warp = tid >> 5;
  constexpr bool NNI = CS_ && RC_ && NG_ && PT_ && PD_ && !F8_ && !RF_;
  const uint32_t bars = (uint32_t)__cvta_generic_to_shared(bar_s);
  if (tid < WS) { mbar_init(bars + 8 * tid, 1); mbar_init(bars + 8 * (WS + tid), NCW * 32); mbar_init(bars + 8 * (2 * WS + tid), 32);    }
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  if constexpr (RF_) {
    const int lo_ = lo_ptr ? (AQ_ ? __ldcg(lo_ptr) : *lo_ptr) : lo;
    if (tid < 32) T.pe[tid] = 0;
    __syncthreads();
    for (int p = tid; p < P; p += blockDim.x) {
      const int id = ((AQ_ ? __ldcg(ids + p) : ids[p]) - lo_) & 255;
      if (id < nloc) atomicAdd(&T.pe[id], 1);
    }
    __syncthreads();
    if (tid < 32) {
      const int v = T.pe[tid], np = (v + NMAX - 1) / NMAX;
      int sv = v, s2 = np;
      for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(~0u, sv, o), u2 = __shfl_up_sync(~0u, s2, o);
        if (tid >= o) { sv += u; s2 += u2; }
      }
      const int base = sv - v, pf = s2 - np;
      T.pf[tid] = pf; T.np[tid] = np;
      if (tid == 31) T.npass = s2;
      for (int q = 0; q < np; ++q) { T.po[pf + q] = base + q * NMAX; T.pn[pf + q] = min(NMAX, v - q * NMAX); }
    }
    __syncthreads();
  } else {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (tid < 32) { T.pf[tid] = rt[RT_PF + tid]; T.np[tid] = rt[RT_NPE + tid]; }
    if (tid == 0) T.npass = rt[RT_NP];
    if (tid < MAXPW) { T.po[tid] = rt[RT_PO + tid]; T.pn[tid] = rt[RT_PN + tid]; }
    __syncthreads();
  }
  if (tid < 32) {
    for (int q = 0; q < T.np[tid]; ++q) T.pe[T.pf[tid] + q] = tid;
  } else if (tid < 64) {
    const int lane = tid & 31;
    int c = 0;
    for (int b = NNI ? 7 : 4; b >= 1; --b)
      for (int p0 = 0; p0 < T.npass; p0 += 32) {
        const int p = p0 + lane;
        const bool hit = p < T.npass && ((T.pn[p] + 15) >> 4) == b;
        const unsigned m = __ballot_sync(~0u, hit);
        if (hit) T.ord[c + __popc(m & ((1u << lane) - 1))] = p;
        c += __popc(m);
      }
  }
  __syncthreads();
  const uint32_t raw_s = (uint32_t)__cvta_generic_to_shared(dyn_raw);
  const uint32_t ring_s = (raw_s + 1023u) & ~1023u;
  uint8_t* ring = dyn_raw + (ring_s - raw_s);
  constexpr bool XSW = NG_ && PT_ && PD_ && !F8_;
  constexpr bool XSC = XSW || SO_;
  const int n2b = XSC ? 32 : P2.ntb;
  int spe = 0;
  if constexpr (TS_) spe = tail_experts<true>(T, min(spn, TAIL_SPLIT_EXPERTS));
  const int t2s = (T.npass - spe) * n2b;
  const int t13 = T.npass * (XSC ? 64 : P13.ntb), total = t13 + T.npass * n2b + 3 * spe * n2b;
  int* rdy = const_cast<int*>(rt) + RT_PL + MAXPL + 2;
  if constexpr (RF_) asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (TS_) {
    if (blockIdx.x == 0 && tid == 0) {
      smap[0] = spe;
      for (int i = 0; i < TAIL_SPLIT_EXPERTS; ++i) smap[1 + i] = i < spe ? T.pe[T.ord[T.npass - 1 - i]] : -1;
    }
  }
  if (warp == NCW) {
    uint32_t laneid;
    asm("mov.u32 %0, %%laneid;" : "=r"(laneid));
    if (laneid == 0)
      if constexpr (PD_) produce_flat_pd<PT_, F8_, NNI, SO_, TS_>(T, P13, P2, lo, t13, total, const_cast<int*>(rt) + RT_PL + MAXPL,
                                                                  rdy, ring, bars, meta_s, &tm13, &tm2, &tm13h, &tm2h, b8, NG_, RF_,
                                                                  t2s);
      else produce_flat<PT_>(T, P13, P2, lo, t13, total, const_cast<int*>(rt) + RT_PL + MAXPL, rdy, ring, bars, meta_s, &tm13, &tm2, &tm13h, &tm2h, b8, NG_);
    return;
  }
  if (!SO_ && warp == NCW + 1) {
    static_assert(!PD_ || CS_, "the 4-word prep loop writes the chunk-scaled order");
    if constexpr (PD_ && !F8_) prep_loop4<NNI>(ring, bars, meta_s, 0x7E007E00u | ((uint32_t)b8 >> 3));
    else { for (int q = 0; prep_scales<CS_>(ring, bars, q, meta_s); ++q) {} }
    if constexpr (!RF_) if ((tid & 31) == 0) tailupre_issue(ids, (unsigned)P);
    return;
  }
  RingPos<RC_> k{0, 0, 0u};
  while (true) {
    const int s = k.s();
    mbar_wait(bars + 8 * ((SO_ ? 0 : 2 * WS) + s), k.ph());
    const int it = NNI ? (meta_s[s] & ~NN_HOTB) : meta_s[s];
    if (it < 0) {
      if constexpr (SO_ && !RF_) if (tid == 0) tailupre_issue(ids, (unsigned)P);
      return;
    }
    int e, pass, tb;
    if (it < t13) {
      if constexpr (XSC) decode2s<6>(T, it, e, pass, tb); else decode2(T, it, P13.ntb, e, pass, tb);
      consume_dispatch<true, CS_, RingPos<RC_>, NG_, PT_, NNI, SO_, false, TS_>(k, ring, ring_s, bars, rt, P13, lo, e, tb, T.po[pass], T.pn[pass],
                                                         PT_ ? 4 * rt[RT_TB + pass] : 0);
      asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
      if (tid == 0) { __threadfence(); atomicAdd(rdy + e, 1); }
    } else {
      int qq = -1;
      const int i2 = TS_ ? tail_item<4>(it - t13, t2s, qq) : it - t13;
      if constexpr (XSC) decode2s<5>(T, i2, e, pass, tb); else decode2(T, i2, P2.ntb, e, pass, tb);
      if (!TS_ || qq < 0) consume_dispatch<false, CS_, RingPos<RC_>, NG_, false, NNI, SO_, false, TS_>(k, ring, ring_s, bars, rt, P2, lo, e, tb, T.po[pass], T.pn[pass]);
      else consume_dispatch<false, CS_, RingPos<RC_>, NG_, false, false, SO_, true, TS_>(k, ring, ring_s, bars, rt, P2, lo, e, tb, T.po[pass], T.pn[pass], 0,
                                                                                qq, (i2 - t2s) / n2b, sbuf, smap);
    }
  }
}
void route_gather(torch::Tensor ids, int64_t lo, torch::Tensor lo_t, int64_t nloc, torch::Tensor rt, torch::Tensor x, torch::Tensor xg, int64_t grid,
                  int64_t pt) {
  const int* lp = lo_t.numel() ? lo_t.data_ptr<int>() : nullptr;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(1024);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  const int* ip = ids.data_ptr<int>();
  int* rp = rt.data_ptr<int>();
  const uint4* xp = (const uint4*)x.data_ptr();
  uint4* gp = (uint4*)xg.data_ptr();
  if (pt) {
    if (pt & 2) cudaLaunchKernelEx(&cfg, route_k<true, true>, ip, (int)ids.numel(), (int)lo, lp, (int)nloc, rp, xp, gp);
    else if (pt & 4) cudaLaunchKernelEx(&cfg, route_k<true, false, true>, ip, (int)ids.numel(), (int)lo, lp, (int)nloc, rp, xp, gp);
    else cudaLaunchKernelEx(&cfg, route_k<true>, ip, (int)ids.numel(), (int)lo, lp, (int)nloc, rp, xp, gp);
  } else {
    cudaLaunchKernelEx(&cfg, route_k<false>, ip, (int)ids.numel(), (int)lo, lp, (int)nloc, rp, xp, gp);
  }
}
static CUtensorMap make_tmap(torch::Tensor& src, cuuint32_t rows = 16) {
  static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q);
  }
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)KD, (cuuint64_t)src.size(0)};
  cuuint64_t strides[1] = {(cuuint64_t)KD * 2};
  cuuint32_t box[2] = {64, rows}, es[2] = {1, 1};
  enc(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, src.data_ptr(), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return m;
}
void run(torch::Tensor xg, torch::Tensor inter, torch::Tensor y, torch::Tensor rt, int64_t lo, torch::Tensor c13, torch::Tensor s13,
         torch::Tensor g13, torch::Tensor c2, torch::Tensor s2, torch::Tensor g2, int64_t grid, int64_t n8, int64_t stk,
         torch::Tensor ids, torch::Tensor lo_t, int64_t rf, torch::Tensor upw, int64_t nst, torch::Tensor sb, torch::Tensor smap, int64_t spn) {
  const int smem = WS * SLOT + 1024;
  static int max_grid = 0;
  if (!max_grid) {
    cudaFuncSetAttribute(wg_flat<true, true, false, true, true, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaFuncSetAttribute(wg_flat<true, true, true, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    int dev = 0, sms = 0, o0 = 0, o1 = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o0, wg_flat<true, true, false, true, true, false, true, true>, 320, smem);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o1, wg_flat<true, true, true, true, true>, 320, smem);
    max_grid = 2 * sms;
  }
  if (grid > max_grid) grid = max_grid;
  const CUtensorMap tm13 = make_tmap(xg), tm2 = make_tmap(inter), tm13h = make_tmap(xg, 8), tm2h = make_tmap(inter, 8);
  const GemmP P13 = {(const uint4*)c13.data_ptr(), (const uint4*)s13.data_ptr(), g13.data_ptr<float>(), (__nv_bfloat16*)inter.data_ptr(), (int)c13.size(1), (int)(n8 & 1), (int)((n8 >> 1) & 1)};
  const GemmP P2 = {(const uint4*)c2.data_ptr(), (const uint4*)s2.data_ptr(), g2.data_ptr<float>(), (__nv_bfloat16*)y.data_ptr(), (int)c2.size(1), (int)(n8 & 1), (int)((n8 >> 1) & 1)};
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(320);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  const int* rtp = (const int*)rt.data_ptr<int>();
  const int* lp = lo_t.numel() ? lo_t.data_ptr<int>() : nullptr;
  if (rf & 4) {
    static int so_occ = -1;
    if (so_occ < 0) {
      cudaFuncSetAttribute(wg_flat<true, true, true, true, true, false, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&so_occ, wg_flat<true, true, true, true, true, false, false, false, true>, 288, smem);
    }
    cfg.blockDim = dim3(288);
    if (spn) {
      auto tail_split = wg_flat<true, true, true, true, true, false, false, false, true, true>;
      static bool tail_init = false;
      if (!tail_init) {
        cudaFuncSetAttribute(tail_split, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        tail_init = true;
      }
      cudaLaunchKernelEx(&cfg, tail_split, tm13, tm2, rtp, (int)lo, P13, P2, tm13h, tm2h, 4, nst ? (const int*)upw.data_ptr() : nullptr,
                         (int)nst, nullptr, 0, sb.data_ptr<float>(), smap.data_ptr<int>(), (int)spn);
    } else
      cudaLaunchKernelEx(&cfg, wg_flat<true, true, true, true, true, false, false, false, true>, tm13, tm2, rtp, (int)lo, P13, P2,
                         tm13h, tm2h, 4, nst ? (const int*)upw.data_ptr() : nullptr, (int)nst, nullptr, 0,
                         nullptr, nullptr, 0);
  } else if (rf) cudaLaunchKernelEx(&cfg, wg_flat<true, true, false, true, true, false, true, true>, tm13, tm2, rtp, (int)lo, P13, P2, tm13h, tm2h, 4,
                             (const int*)ids.data_ptr<int>(), (int)ids.numel(), lp, 32, nullptr, nullptr, 0);
  else cudaLaunchKernelEx(&cfg, wg_flat<true, true, true, true, true>, tm13, tm2, rtp, (int)lo, P13, P2, tm13h, tm2h, 4,
                          nst ? (const int*)upw.data_ptr() : nullptr, (int)nst, nullptr, 0, nullptr, nullptr, 0);
}
}
void bcp_route(torch::Tensor ids, int64_t lo, torch::Tensor lo_t, int64_t nloc, torch::Tensor rt, torch::Tensor x, torch::Tensor xg,
               int64_t grid, int64_t pt) {
  if (pt & 4) bcp_compact::route_gather(ids, lo, lo_t, nloc, rt, x, xg, grid, pt & 3);
}
void bcp_run(torch::Tensor xg, torch::Tensor inter, torch::Tensor y, torch::Tensor rt, int64_t lo, torch::Tensor c13, torch::Tensor s13,
             torch::Tensor g13, torch::Tensor c2, torch::Tensor s2, torch::Tensor g2, int64_t grid, int64_t n8, int64_t stk,
             torch::Tensor ids, torch::Tensor lo_t, int64_t mode, torch::Tensor upw, int64_t nst, torch::Tensor sb, torch::Tensor smap, int64_t spn) {
  if (mode & 1) bcp_compact::run(xg, inter, y, rt, lo, c13, s13, g13, c2, s2, g2, grid, n8, stk, ids, lo_t, mode & 6, upw, nst, sb, smap, spn);
}
"""),
    "experts_gemv_pair": (
        r"""#define MOE_M_SMALL_T_MODULE 0
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>
constexpr int KD = 4096, NKB = 64, NE = 32;
"""
        + _CU_cp16
        + _CU_cp16e
        + _CU_lds128
        + _CU_cpsmalle
        + _CU_bmul
        + _CU_scl
        + _CU_split2
        + _CU_scl6
        + _CU_pick
        + r"""
__device__ __forceinline__ void dq2w(uint32_t w0, uint32_t w1, uint32_t sa, uint32_t sa8, uint32_t sb, uint32_t sb8, uint32_t a[4],
                                     uint32_t b[4]) {
  constexpr uint32_t P = 0x81C081C0u;
  const uint32_t r = __funnelshift_l(w0, w0, 14);
  a[0] = bmul(w0 & P, sa);
  a[1] = bmul(w1 & P, sa8);
  a[2] = bmul((w0 << 4) & P, sa);
  a[3] = bmul(__funnelshift_l(w0, w0, 10) & P, sa8);
  b[0] = bmul((w1 << 6) & P, sb);
  b[1] = bmul(__funnelshift_l(w1, w1, 12) & P, sb8);
  b[2] = bmul(((w1 << 2) ^ r) & P, sb);
  b[3] = bmul((__byte_perm(w0, w1, 0x2705) ^ r) & P, sb8);
}
"""
        + _CU_dq2w_lo
        + r"""
__device__ __forceinline__ uint32_t f3_f6(int u, int r, uint32_t w0, uint32_t w1, uint32_t w2) {
  uint32_t v;
  if (u < 6) { const uint32_t w = u < 2 ? w0 : u < 4 ? w1 : w2; v = (w >> (((u & 1) ? 10 : 4) + (r ? 16 : 0))) & 63u; }
  else if (u == 6) v = r ? (((w0 >> 16) & 15u) | (((w2 >> 16) & 3u) << 4)) : ((w0 & 15u) | ((w2 & 3u) << 4));
  else v = r ? (((w1 >> 16) & 15u) | (((w2 >> 18) & 3u) << 4)) : ((w1 & 15u) | (((w2 >> 2) & 3u) << 4));
  return v + 104u;
}
"""
        + _CU_f3_word
        + r"""void mmbr_pair_lz(torch::Tensor src, torch::Tensor ids, torch::Tensor lo_t, int64_t lo, int64_t boff, int64_t nloc, torch::Tensor codes,
             torch::Tensor scales, torch::Tensor gs, torch::Tensor out, int64_t gated, int64_t grid, torch::Tensor f4t, torch::Tensor ss) {
  const uint4* f4s = (const uint4*)f4t.data_ptr();
  const int ntiles = codes.size(1);
  const int* lo_ptr = lo_t.numel() ? lo_t.data_ptr<int>() : nullptr;
  (gated ? run<true, 4, 3, 2, 256, false, true, true, true, 3, true, true> : run<false, 4, 3, 2, 256, false, true, true, true, 3, true, true>)(
      src, ids, lo_ptr, lo, boff, nloc, codes, scales, gs, out, ntiles, grid, f4s, ss.data_ptr<float>());
}
"""),
    "route_tables": (
        r""" // lint: ok E12
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cstdint>
namespace rto_c {
constexpr int KD = 4096, MAXPL = 4096, MAXPW = 128, NMAX = 64, NN_MAX = 104, NN_FR = 112;
constexpr int RT_NP = 0, RT_PF = 1, RT_NPE = 33, RT_PO = 65, RT_PN = 193, RT_NL = 321, RT_PL = 322;
constexpr int RT_TB = RT_PL + MAXPL + 2 + 32, RT_XGP = RT_TB + MAXPW;
template <bool NC = false>
__global__ void __launch_bounds__(1024) route_table_once(const int* ids, int P, int lo,
    const int* __restrict__ lo_ptr, int nloc, int* __restrict__ rt, uint4* __restrict__ xg,
    uint32_t* __restrict__ desc) {
  __shared__ int cnt[32], base[32], tbase[32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("fence.acq_rel.gpu;\n griddepcontrol.launch_dependents;" ::: "memory");
  if (lo_ptr) lo = *lo_ptr;
  if (tid < 32) cnt[tid] = 0;
  int es[2], rank[2];
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    const int p = tid + b * 1024;
    const int id = p < P ? ((ids[p] - lo) & 255) : 256;
    es[b] = id < nloc ? id : -1;
    if (p < P && es[b] < 0) desc[p] = 0u;
  }
  __syncthreads();
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    const int e = es[b];
    const unsigned m = __match_any_sync(~0u, e);
    const int first = __ffs(m) - 1;
    int start = 0;
    if (e >= 0 && lane == first) start = atomicAdd(cnt + e, __popc(m));
    start = __shfl_sync(~0u, start, first);
    rank[b] = start + __popc(m & ((1u << lane) - 1));
  }
  __syncthreads();
  if (warp == 0) {
    const int c = cnt[lane], cs = (NC && c > NMAX) ? NN_MAX : NMAX, fr = (NC && c > NMAX) ? NN_FR : NMAX;
    const int np = (c + cs - 1) / cs, lr = c - (np - 1) * cs, nb = np ? (np - 1) * fr + (lr <= 8 ? 8 : 16 * ((lr + 15) >> 4)) : 0;
    int s = c, sp = np, sb = nb;
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(~0u, s, o), up = __shfl_up_sync(~0u, sp, o), ub = __shfl_up_sync(~0u, sb, o);
      if (lane >= o) { s += u; sp += up; sb += ub; }
    }
    const int pb = sp - np, rb = s - c, tb = sb - nb;
    base[lane] = rb; tbase[lane] = tb;
    rt[RT_PF + lane] = pb; rt[RT_NPE + lane] = np;
    if (lane == 31) { rt[RT_NP] = sp; rt[RT_NL] = s; }
    for (int q = 0; q < np; ++q) {
      rt[RT_PO + pb + q] = rb + q * cs;
      rt[RT_PN + pb + q] = min(cs, c - q * cs);
      rt[RT_TB + pb + q] = tb + q * fr;
    }
    if (lane == 0) *reinterpret_cast<unsigned long long*>(rt + RT_XGP) = (unsigned long long)xg;
  }
  if (tid < 2) rt[RT_PL + MAXPL + tid] = 0;
  if (tid < 32) rt[RT_PL + MAXPL + 2 + tid] = 0;
  __syncthreads();
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    const int p = tid + b * 1024, e = es[b];
    if (e >= 0) {
      const int r = rank[b];
      const bool hc = NC && cnt[e] > NMAX;
      const int qq = hc ? r / NN_MAX : r >> 6, ri = hc ? r - qq * NN_MAX : r & 63, cs = hc ? NN_MAX : NMAX;
      const int pn = min(cs, cnt[e] - qq * cs), nbp = (pn + 15) >> 4, tb = tbase[e] + qq * (hc ? NN_FR : NMAX);
      rt[RT_PL + base[e] + r] = p;
      const unsigned dst = (4u * tb + (ri >> 4)) * 128u + (ri & 15) * 8u;
      desc[p] = dst | ((unsigned)(pn <= 8 ? 1 : 2 * nbp) << 24) | 0x80000000u;
    }
  }
}
__global__ void __launch_bounds__(128) gather_token_rows(const uint4* x, const int* __restrict__ rt,
    const uint32_t* desc, uint4* __restrict__ xg) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("fence.acq_rel.gpu;\n griddepcontrol.launch_dependents;" ::: "memory");
  const int token = blockIdx.x, tid = threadIdx.x;
  uint32_t ds[8], any = 0;
#pragma unroll
  for (int slot = 0; slot < 8; ++slot) { ds[slot] = desc[token * 8 + slot]; any |= ds[slot]; }
  if (!(any & 0x80000000u)) return;
  uint4 values[4];
  const uint4* src = x + (size_t)token * (KD / 8);
#pragma unroll
  for (int i = 0; i < 4; ++i) values[i] = src[tid + 128 * i];
#pragma unroll
  for (int slot = 0; slot < 8; ++slot) {
    const uint32_t d = ds[slot];
    if (!(d & 0x80000000u)) continue;
    const unsigned dst = d & 0xFFFFFFu, nbp = (d >> 24) & 15u, sw = (dst >> 3) & 7;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const unsigned u = tid + 128 * i;
      xg[dst + (u >> 3) * nbp * 64u + ((u & 7) ^ sw)] = values[i];
    }
  }
}
"""
        + _CU_so_tr
        + r"""
__global__ void __launch_bounds__(128) gather_token_rows_tr(const uint4* x, const int* __restrict__ rt,
    const uint32_t* desc, uint4* __restrict__ xg) {
  __shared__ __align__(16) uint32_t trs[4][4][40];
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("fence.acq_rel.gpu;\n griddepcontrol.launch_dependents;" ::: "memory");
  const int token = blockIdx.x, tid = threadIdx.x;
  uint32_t ds[8], any = 0;
#pragma unroll
  for (int slot = 0; slot < 8; ++slot) { ds[slot] = desc[token * 8 + slot]; any |= ds[slot]; }
  if (!(any & 0x80000000u)) return;
  uint4 values[4];
  const uint4* src = x + (size_t)token * (KD / 8);
#pragma unroll
  for (int i = 0; i < 4; ++i) values[i] = src[tid + 128 * i];
  uint32_t* const ts = trs[tid >> 5][(tid & 31) >> 3];
#pragma unroll
  for (int i = 0; i < 4; ++i) values[i] = so_trw(ts, values[i], tid & 7);
#pragma unroll
  for (int slot = 0; slot < 8; ++slot) {
    const uint32_t d = ds[slot];
    if (!(d & 0x80000000u)) continue;
    const unsigned dst = d & 0xFFFFFFu, nbp = (d >> 24) & 15u, sw = (dst >> 3) & 7;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const unsigned u = tid + 128 * i;
      xg[dst + (u >> 3) * nbp * 64u + ((u & 7) ^ sw)] = values[i];
    }
  }
}
}
template <bool NC, bool TR = false>
static void route_once_ct(torch::Tensor ids, torch::Tensor lo_t, torch::Tensor rt, torch::Tensor x,
                torch::Tensor xg, torch::Tensor desc) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(1);
  cfg.blockDim = dim3(1024);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, rto_c::route_table_once<NC>, ids.data_ptr<int>(), (int)ids.numel(), 0,
      lo_t.numel() ? lo_t.data_ptr<int>() : nullptr, 32, rt.data_ptr<int>(), (uint4*)xg.data_ptr(), (uint32_t*)desc.data_ptr());
  cfg.gridDim = dim3((unsigned)x.size(0));
  cfg.blockDim = dim3(128);
  cudaLaunchKernelEx(&cfg, TR ? rto_c::gather_token_rows_tr : rto_c::gather_token_rows, (const uint4*)x.data_ptr(), (const int*)rt.data_ptr<int>(),
                          (const uint32_t*)desc.data_ptr(), (uint4*)xg.data_ptr());
}
void route_once_c(torch::Tensor ids, torch::Tensor lo_t, torch::Tensor rt, torch::Tensor x, torch::Tensor xg, torch::Tensor desc) {
  route_once_ct<false>(ids, lo_t, rt, x, xg, desc);
}
void route_once_cn(torch::Tensor ids, torch::Tensor lo_t, torch::Tensor rt, torch::Tensor x, torch::Tensor xg, torch::Tensor desc) {
  route_once_ct<true>(ids, lo_t, rt, x, xg, desc);
}
void route_once_cnt(torch::Tensor ids, torch::Tensor lo_t, torch::Tensor rt, torch::Tensor x, torch::Tensor xg, torch::Tensor desc) {
  route_once_ct<true, true>(ids, lo_t, rt, x, xg, desc);
}
namespace tk2 {
constexpr int KD = 4096;
"""
        + _CU_route_norm_tk
        + r""" // lint: ok E12
}
namespace rto_f2 {
using namespace rto_c;
using tk2::tk_ld;
using tk2::tk_bf;
using tk2::tk_rsqrt;
template <int T, bool NC, bool TR = false, int DZ = 0>
__global__ void __launch_bounds__(512, 1) route_once_f2k(const int* ids, const int* __restrict__ lo_ptr, int nloc,
                                                         int* __restrict__ rt, const float* rp, int stride,
                                                         const __nv_bfloat16* __restrict__ W, float eps, uint4* __restrict__ xg) {
  static_assert(T == 256, "route_once_f2k: T 256 (CTA c owns tokens c + 128 k)");
  constexpr int K = T / 128, NW = T / 32;
  __shared__ unsigned colw[NW][32];
  __shared__ unsigned char sl[K][32];
  __shared__ unsigned dst[K][8];
  __shared__ int nh[K];
  __shared__ float red[K][4];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, c = blockIdx.x, gq = tid >> 7, lt = tid & 127;
  uint4 wq[4];
  if (gq < K) {
#pragma unroll
    for (int j = 0; j < 4; ++j) wq[j] = *reinterpret_cast<const uint4*>(W + 8 * lt + 1024 * j);
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("fence.acq_rel.gpu;\n griddepcontrol.launch_dependents;" ::: "memory");
  int4 ia = make_int4(0, 0, 0, 0), ib = ia;
  if (tid < T) {
    ia = reinterpret_cast<const int4*>(ids)[2 * tid];
    ib = reinterpret_cast<const int4*>(ids)[2 * tid + 1];
  }
  const int lo = lo_ptr ? *lo_ptr : 0;
  const float* xr0 = rp + (size_t)(c + 128 * (gq & (K - 1))) * stride + 512;
  if (gq < K) {
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < KD / 512; ++k) {
      const float4 q = tk_ld(xr0 + 512 * k + 4 * lt);
      const float a0 = tk_bf(q.x), a1 = tk_bf(q.y), a2 = tk_bf(q.z), a3 = tk_bf(q.w);
      acc = __fmaf_rn(a0, a0, acc);
      acc = __fmaf_rn(a1, a1, acc);
      acc = __fmaf_rn(a2, a2, acc);
      acc = __fmaf_rn(a3, a3, acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(~0u, acc, o));
    if (lane == 0) red[gq][warp & 3] = acc;
  }
  if (tid < T) {
    const int v[8] = {ia.x, ia.y, ia.z, ia.w, ib.x, ib.y, ib.z, ib.w};
    unsigned msk = 0;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int e = (v[s] - lo) & 255;
      if (e < nloc) msk |= 1u << e;
    }
#pragma unroll
    for (int k = 0; k < K; ++k)
      if (tid == c + 128 * k) {
#pragma unroll
        for (int s = 0; s < 8; ++s) { const int e = (v[s] - lo) & 255; if (e < nloc) sl[k][e] = (unsigned char)s; }
      }
    unsigned col = msk;
#pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
      const unsigned lm = s == 16 ? 0x0000FFFFu : s == 8 ? 0x00FF00FFu : s == 4 ? 0x0F0F0F0Fu : s == 2 ? 0x33333333u : 0x55555555u;
      const unsigned o = __shfl_xor_sync(~0u, col, s);
      col = (lane & s) ? ((col & ~lm) | ((o >> s) & lm)) : ((col & lm) | ((o & lm) << s));
    }
    colw[warp][lane] = col;
  }
  __syncthreads();
  int cnt = 0, np = 0, cs = NMAX, fr = NMAX, s = 0, sp = 0, pb = 0, rb = 0, tb = 0;
  if (warp == 0) {
    int pre[K];
    unsigned own[K];
#pragma unroll
    for (int k = 0; k < K; ++k) { pre[k] = 0; own[k] = colw[(c + 128 * k) >> 5][lane]; }
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const int n = __popc(colw[w][lane]);
#pragma unroll
      for (int k = 0; k < K; ++k) pre[k] += w < ((c + 128 * k) >> 5) ? n : 0;
      cnt += n;
    }
    cs = (NC && cnt > NMAX) ? NN_MAX : NMAX;
    fr = (NC && cnt > NMAX) ? NN_FR : NMAX;
    np = (cnt + cs - 1) / cs;
    const int lr = cnt - (np - 1) * cs, nb = np ? (np - 1) * fr + (lr <= 8 ? 8 : 16 * ((lr + 15) >> 4)) : 0;
    s = cnt; sp = np;
    int sb = nb;
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(~0u, s, o), up = __shfl_up_sync(~0u, sp, o), ub = __shfl_up_sync(~0u, sb, o);
      if (lane >= o) { s += u; sp += up; sb += ub; }
    }
    pb = sp - np; rb = s - cnt; tb = sb - nb;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      const int t = c + 128 * k, b = t & 31;
      const bool hit = (own[k] >> b) & 1;
      const unsigned hm = __ballot_sync(~0u, hit);
      if (hit) {
        const int r = pre[k] + __popc(own[k] & ((1u << b) - 1)), qq = r / cs, ri = r - qq * cs;
        const int pn = min(cs, cnt - qq * cs), nbp = (pn + 15) >> 4, tq = tb + qq * fr;
        const unsigned d = (4u * tq + (ri >> 4)) * 128u + (ri & 15) * 8u;
        dst[k][__popc(hm & ((1u << lane) - 1))] = d | ((unsigned)(pn <= 8 ? 1 : 2 * nbp) << 24);
        rt[RT_PL + rb + r] = 8 * t + sl[k][lane];
      }
      if (lane == 0) nh[k] = __popc(hm);
    }
  }
  uint4 yv[4];
  if (gq < K) {
    const float tot = __fadd_rn(__fadd_rn(red[gq][0], red[gq][2]), __fadd_rn(red[gq][1], red[gq][3]));
    const float rs = tk_rsqrt(__fmaf_rn(tot, 0.000244140625f, eps));
    float4 xr[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      xr[2 * j] = tk_ld(xr0 + 1024 * j + 8 * lt);
      xr[2 * j + 1] = tk_ld(xr0 + 1024 * j + 8 * lt + 4);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float4 xa = xr[2 * j], xb = xr[2 * j + 1];
      const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
      const unsigned wv[4] = {wq[j].x, wq[j].y, wq[j].z, wq[j].w};
      unsigned o[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float w0 = __uint_as_float(wv[i] << 16), w1 = __uint_as_float(wv[i] & 0xFFFF0000u);
        const float y0 = __fmul_rn(__fmul_rn(rs, tk_bf(xv[2 * i])), w0);
        const float y1 = __fmul_rn(__fmul_rn(rs, tk_bf(xv[2 * i + 1])), w1);
        const __nv_bfloat162 p = __floats2bfloat162_rn(y0, y1);
        o[i] = *reinterpret_cast<const unsigned*>(&p);
      }
      yv[j] = make_uint4(o[0], o[1], o[2], o[3]);
    }
    if constexpr (TR)
#pragma unroll
      for (int j = 0; j < 4; ++j) yv[j] = so_trs<8>(yv[j]);
  }
  __syncthreads();
  if constexpr (DZ != 0) {
    if (tid < K * 144) {
      const int k = tid / 144, l = tid - k * 144;
      asm volatile("discard.global.L2 [%0], 128;" :: "l"(__cvta_generic_to_global(rp + (size_t)(c + 128 * k) * stride + 32 * l)) : "memory");
    }
  }
  if (warp == 0 && c == 0) {
    rt[RT_PF + lane] = pb; rt[RT_NPE + lane] = np;
    if (lane == 31) { rt[RT_NP] = sp; rt[RT_NL] = s; }
    for (int q = 0; q < np; ++q) {
      rt[RT_PO + pb + q] = rb + q * cs;
      rt[RT_PN + pb + q] = min(cs, cnt - q * cs);
      rt[RT_TB + pb + q] = tb + q * fr;
    }
    if (lane < 2) rt[RT_PL + MAXPL + lane] = 0;
    rt[RT_PL + MAXPL + 2 + lane] = 0;
    if (lane == 0) *reinterpret_cast<unsigned long long*>(rt + RT_XGP) = (unsigned long long)xg;
  }
  if (gq < K) {
    const int n = nh[gq];
    for (int h = 0; h < n; ++h) {
      const unsigned d = dst[gq][h], o = d & 0xFFFFFFu, st = d >> 24, sw = (o >> 3) & 7;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const unsigned u = 128u * j + lt;
        xg[o + (u >> 3) * st * 64u + ((u & 7) ^ sw)] = yv[j];
      }
    }
  }
}
}
static cudaLaunchConfig_t rtof2_cfg(unsigned grid, unsigned block, cudaLaunchAttribute* attr, int pdl) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid);
  cfg.blockDim = dim3(block);
  cfg.stream = at::cuda::getCurrentCUDAStream();
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return cfg;
}
void route_tk2(torch::Tensor rp, torch::Tensor bias, torch::Tensor wts, torch::Tensor ids, double mult, double scale, double deps) {
  const int T = (int)rp.size(0);
  cudaLaunchAttribute attr[1];
  const int nrc = T / 4;
  cudaLaunchConfig_t cfg = rtof2_cfg((unsigned)nrc, 128, attr, 1);
  cudaLaunchKernelEx(&cfg, tk2::route_norm_tk<4>, (const float*)rp.data_ptr(), (const float*)bias.data_ptr(),
                                             (float*)wts.data_ptr(), (int*)ids.data_ptr(), (float)mult, (float)scale, (float)deps,
                                             (const __nv_bfloat16*)nullptr, (__nv_bfloat16*)nullptr, 0.0f, (int)rp.stride(0), T, nrc);
}
void route_once_f2z(torch::Tensor ids, torch::Tensor lo_t, torch::Tensor rt, torch::Tensor rp, torch::Tensor w, double eps, torch::Tensor xg) {
  cudaLaunchAttribute attr[1];
  cudaLaunchConfig_t cfg = rtof2_cfg(128, 512, attr, 1);
  const int* lp = lo_t.numel() ? lo_t.data_ptr<int>() : nullptr;
  cudaLaunchKernelEx(&cfg, &rto_f2::route_once_f2k<256, true, true, 1>, ids.data_ptr<int>(), lp, 32, rt.data_ptr<int>(), (const float*)rp.data_ptr(), (int)rp.stride(0),
                                             (const __nv_bfloat16*)w.data_ptr(), (float)eps, (uint4*)xg.data_ptr());
}
"""),
    "norm_t256": r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <vector>
constexpr int H = 8192, NT = 512, NW = NT / 32;
constexpr int NPI = H / (8 * NT);
constexpr int NPF = H / (4 * NT);
struct P {
  const __nv_bfloat16* __restrict__ br; const float* __restrict__ st; __nv_bfloat16* __restrict__ out; float* __restrict__ ns;
  const __nv_bfloat16* __restrict__ pw; const float* __restrict__ al; const float* __restrict__ be; const __nv_bfloat16* __restrict__ qw;
  float pe, qe; int rows; unsigned* __restrict__ sink; int nslot;
  const __nv_bfloat16* __restrict__ ao;
};
constexpr int AO = 1024;
static_assert(AO * 2 / 128 == NW && H * 2 / 128 == NW * 2 * NPF, "one line per lane 0..8 per warp");
__device__ __forceinline__ void dsc_line(const void* q) {
  asm volatile("discard.global.L2 [%0], 128;" :: "l"(__cvta_generic_to_global(q)) : "memory");
}
__device__ __forceinline__ uint2 ld8(const void* p) { return *reinterpret_cast<const uint2*>(p); }
__device__ __forceinline__ float4 ldf(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ void stf(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }
__device__ __forceinline__ float2 b2f(unsigned u) { __nv_bfloat162 h; memcpy(&h, &u, 4); return __bfloat1622float2(h); }
__device__ __forceinline__ unsigned f2b(float a, float b) { __nv_bfloat162 h = __floats2bfloat162_rn(a, b); unsigned u; memcpy(&u, &h, 4); return u; }
__device__ __forceinline__ unsigned f2h(float a, float b) { __half2 h = __floats2half2_rn(a, b); unsigned u; memcpy(&u, &h, 4); return u; }
__device__ __forceinline__ float4 bf4(uint2 u) { float2 a = b2f(u.x), b = b2f(u.y); return make_float4(a.x, a.y, b.x, b.y); }
__device__ __forceinline__ float rb(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float wsum(float x) {
#pragma unroll
  for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}
__device__ __forceinline__ float bsum(float x, float* sm) {
  x = wsum(x);
  if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = x;
  __syncthreads();
  return wsum((threadIdx.x & 31) < NW ? sm[threadIdx.x & 31] : 0.f);
}
struct RowF { uint2 b[NPF]; float4 s[NPF]; };
__device__ __forceinline__ void load_f(const P& p, int r, RowF& d) {
  const size_t base = (size_t)r * H;
#pragma unroll
  for (int k = 0; k < NPF; ++k) {
    const int e = 4 * (threadIdx.x + k * NT);
    d.b[k] = ld8(p.br + base + e);
    d.s[k] = ldf(p.st + base + e);
  }
}
template <bool PIPE, int DZ = 0, bool H16 = false>
__global__ void __launch_bounds__(NT, 1) t256n_fs(const P p) {
  __shared__ float sm[4][NW];
  int r = blockIdx.x;
  if (r >= p.rows) return;
  float4 a[NPF], b[NPF];
  uint2 qp[NPF];
#pragma unroll
  for (int k = 0; k < NPF; ++k) {
    const int e = 4 * (threadIdx.x + k * NT);
    a[k] = ldf(p.al + e);
    b[k] = ldf(p.be + e);
    qp[k] = ld8(p.qw + e);
  }
  RowF cur, nxt;
  load_f(p, r, cur);
  for (int it = 0; r < p.rows; r += gridDim.x, ++it) {
    const int rn = r + gridDim.x;
    const bool hn = rn < p.rows;
    const size_t base = (size_t)r * H;
    float4 v[NPF];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < NPF; ++k) {
      const float4 x = bf4(cur.b[k]);
      v[k] = x;
      ss = fmaf(x.x, x.x, ss); ss = fmaf(x.y, x.y, ss); ss = fmaf(x.z, x.z, ss); ss = fmaf(x.w, x.w, ss);
    }
    if (PIPE && hn) load_f(p, rn, nxt);
    ss = bsum(ss, sm[(it & 1) * 2]);
    if constexpr (DZ != 0) {
      unsigned t;
      asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
      const unsigned l = t & 31, w = t >> 5;
      if (l < 2 * NPF || ((DZ & 2) && l == 2 * NPF))
        dsc_line(l < 2 * NPF ? (const char*)(p.br + base) + 256 * (w + 16 * (l >> 1)) + 128 * (l & 1) : (const char*)(p.ao + (size_t)r * AO) + 128 * w);
    }
    const float rs = rsqrtf(ss / (float)H + p.pe);
    if (!PIPE && hn) load_f(p, rn, nxt);
    float qs = 0.f;
#pragma unroll
    for (int k = 0; k < NPF; ++k) {
      float4 nb = make_float4(v[k].x * rs, v[k].y * rs, v[k].z * rs, v[k].w * rs);
      nb = make_float4(rb(nb.x), rb(nb.y), rb(nb.z), rb(nb.w));
      const float4 s = cur.s[k];
      const float4 n = make_float4(a[k].x * s.x + b[k].x * nb.x, a[k].y * s.y + b[k].y * nb.y, a[k].z * s.z + b[k].z * nb.z, a[k].w * s.w + b[k].w * nb.w);
      if constexpr (!H16) stf(p.ns + base + 4 * (threadIdx.x + k * NT), n);
      v[k] = n;
      qs = fmaf(n.x, n.x, qs); qs = fmaf(n.y, n.y, qs); qs = fmaf(n.z, n.z, qs); qs = fmaf(n.w, n.w, qs);
    }
    qs = bsum(qs, sm[(it & 1) * 2 + 1]);
    const float qr = rsqrtf(qs / (float)H + p.qe);
#pragma unroll
    for (int k = 0; k < NPF; ++k) {
      const float4 q = bf4(qp[k]);
      const float4 o = make_float4(v[k].x * qr * q.x, v[k].y * qr * q.y, v[k].z * qr * q.z, v[k].w * qr * q.w);
      *reinterpret_cast<uint2*>(p.out + base + 4 * (threadIdx.x + k * NT)) = make_uint2(f2b(o.x, o.y), f2b(o.z, o.w));
      if constexpr (H16)
        *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(p.ns) + base + 4 * (threadIdx.x + k * NT)) = make_uint2(f2h(v[k].x, v[k].y), f2h(v[k].z, v[k].w));
    }
    if (hn) cur = nxt;
  }
}
void t256f_run(torch::Tensor br, torch::Tensor st, torch::Tensor out, torch::Tensor ns, torch::Tensor al, torch::Tensor be,
               torch::Tensor qw, double pe, double qe, torch::Tensor ao, int64_t dz) {
  const int rows = (int)br.size(0);
  P p{(const __nv_bfloat16*)br.data_ptr(), st.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (float*)ns.data_ptr(), nullptr,
      al.data_ptr<float>(), be.data_ptr<float>(), (const __nv_bfloat16*)qw.data_ptr(), (float)pe, (float)qe, rows, nullptr, 0,
      (dz & 2) ? (const __nv_bfloat16*)ao.data_ptr() : nullptr};
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  auto k = ns.scalar_type() == at::kHalf ? t256n_fs<true, 3, true> : dz == 3 ? t256n_fs<true, 3> : dz == 1 ? t256n_fs<true, 1> : t256n_fs<true, 0>;
  k<<<rows < sms ? rows : sms, NT, 0, at::cuda::getCurrentCUDAStream()>>>(p);
}
""",
    "router_splitk": (
        r"""
struct U4 { unsigned x, y, z, w; };
__device__ __forceinline__ U4 ldw(const void* p) {
  U4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ U4 ldx(const void* p) {
  U4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ unsigned wd(const U4& lo, const U4& hi, int i) {
  const U4& v = i < 4 ? lo : hi;
  const int j = i & 3;
  return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
}
"""
        + _CU_mma
        + r"""
constexpr int KH = 8192, KW = 16384, E = 256, S = 16, MAXCH = 64;
template <int NT, bool ZERO_DOWNSTREAM = false>
__global__ void __launch_bounds__(128, NT == 1 ? 5 : 0) k1rr(const unsigned short* __restrict__ x, const unsigned short* __restrict__ w,
                                            float* __restrict__ out, unsigned* __restrict__ cnt, int M) {
  __shared__ __align__(16) float red[4][NT][32][4];
  unsigned long long* sy = reinterpret_cast<unsigned long long*>(cnt);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.x, s = blockIdx.y;
  const int kb0 = s * 1024 + warp * 256 + 16 * t;
  U4 a0[4][2], a1[4][2];
  const unsigned short* r0 = w + (unsigned long long)(tile * 16 + g) * KW + kb0;
  const unsigned short* r1 = r0 + (unsigned long long)8 * KW;
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    a0[b][0] = ldw(r0 + b * 64); a0[b][1] = ldw(r0 + b * 64 + 8);
    a1[b][0] = ldw(r1 + b * 64); a1[b][1] = ldw(r1 + b * 64 + 8);
  }
  if (!ZERO_DOWNSTREAM && s == 0) {
    for (int i = tid; i < M * 4; i += 128)
      *reinterpret_cast<float4*>(out + (unsigned long long)(i >> 2) * E + tile * 16 + 4 * (i & 3)) = make_float4(0.f, 0.f, 0.f, 0.f);
    __threadfence();
    __syncthreads();
    if (tid == 0) asm volatile("red.release.gpu.global.add.u64 [%0], 1;" :: "l"(sy + tile) : "memory");
  }
  const int xk = kb0 & (KH - 1);
  for (int c0 = 0, ch = 0; c0 < M; c0 += 8 * NT, ++ch) {
    float acc[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        const int tok = c0 + n * 8 + g;
        U4 x0 = {0, 0, 0, 0}, x1 = {0, 0, 0, 0};
        if (tok < M) {
          const unsigned short* xp = x + (unsigned long long)tok * KH + xk + b * 64;
          x0 = ldx(xp); x1 = ldx(xp + 8);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
          mma(acc[n], wd(a0[b][0], a0[b][1], 2 * j), wd(a1[b][0], a1[b][1], 2 * j), wd(a0[b][0], a0[b][1], 2 * j + 1),
              wd(a1[b][0], a1[b][1], 2 * j + 1), wd(x0, x1, 2 * j), wd(x0, x1, 2 * j + 1));
      }
    }
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int r = 0; r < 4; ++r) red[warp][n][lane][r] = acc[n][r];
    if (!ZERO_DOWNSTREAM && s != 0 && tid == 0 && ch == 0) {
      unsigned polls = 0;
      for (;;) {
        unsigned long long v;
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(sy + tile) : "memory");
        if ((unsigned)v) break;
        if (++polls >> 26) __trap();
      }
      unsigned long long h;
      asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;" : "=l"(h) : "l"(sy + tile), "l"(1ull << 32) : "memory");
      if ((unsigned)(h >> 32) == S - 2) asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(sy + tile), "l"(0ull) : "memory");
    }
    __syncthreads();
    for (int i = tid; i < 4 * 8 * NT; i += 128) {
      const int q = i & 3, col = i >> 2, tok = c0 + col;
      if (tok < M) {
        const int n = col >> 3, c = col & 7;
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int row = 4 * q + k, ln = (row & 7) * 4 + (c >> 1), r = (c & 1) + (row >= 8 ? 2 : 0);
          v[k] = ((red[0][n][ln][r] + red[1][n][ln][r]) + red[2][n][ln][r]) + red[3][n][ln][r];
        }
        asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                     :: "l"(out + (unsigned long long)tok * E + tile * 16 + 4 * q), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3])
                     : "memory");
      }
    }
    __syncthreads();
  }
}
"""),
    "router_splitk_smem": r"""__device__ __forceinline__ U4 ldx_coherent(const void* p) {
  U4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
template <int NT>
__global__ void __launch_bounds__(128, 9) k1rs(const unsigned short* __restrict__ x, const unsigned short* __restrict__ w,
                                                float* __restrict__ out, unsigned* __restrict__ cnt, int M) {
  constexpr int RS = 1032;
  __shared__ __align__(128) unsigned short ws[16 * RS];
  __shared__ __align__(16) float red[4][NT][32][4];
  __shared__ __align__(8) unsigned long long mb;
  unsigned long long* sy = reinterpret_cast<unsigned long long*>(cnt);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.x, s = blockIdx.y;
  const unsigned mba = (unsigned)__cvta_generic_to_shared(&mb);
  if (tid == 0) {
    asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(mba));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(mba), "r"(16 * 2048) : "memory");
    for (int r = 0; r < 16; ++r)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 2048, [%2];"
                   :: "r"((unsigned)__cvta_generic_to_shared(ws + r * RS)), "l"(w + (unsigned long long)(tile * 16 + r) * KW + s * 1024),
                      "r"(mba) : "memory");
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (s == 0) {
    for (int i = tid; i < M * 4; i += 128)
      *reinterpret_cast<float4*>(out + (unsigned long long)(i >> 2) * E + tile * 16 + 4 * (i & 3)) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  __syncthreads();
  if (s == 0 && tid == 0) asm volatile("red.release.gpu.global.add.u64 [%0], 1;" :: "l"(sy + tile) : "memory");
  for (unsigned ok = 0; !ok;)
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(mba) : "memory");
  const int kl = warp * 256 + 16 * t, xk = (s * 1024 + kl) & (KH - 1);
  const unsigned short* r0 = ws + g * RS + kl;
  const unsigned short* r1 = r0 + 8 * RS;
  for (int c0 = 0, ch = 0; c0 < M; c0 += 8 * NT, ++ch) {
    float acc[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const U4 p0 = *reinterpret_cast<const U4*>(r0 + b * 64), p1 = *reinterpret_cast<const U4*>(r0 + b * 64 + 8);
      const U4 q0 = *reinterpret_cast<const U4*>(r1 + b * 64), q1 = *reinterpret_cast<const U4*>(r1 + b * 64 + 8);
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        const int tok = c0 + n * 8 + g;
        U4 x0 = {0, 0, 0, 0}, x1 = {0, 0, 0, 0};
        if (tok < M) {
          const unsigned short* xp = x + (unsigned long long)tok * KH + xk + b * 64;
          x0 = ldx_coherent(xp); x1 = ldx_coherent(xp + 8);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
          mma(acc[n], wd(p0, p1, 2 * j), wd(q0, q1, 2 * j), wd(p0, p1, 2 * j + 1), wd(q0, q1, 2 * j + 1), wd(x0, x1, 2 * j), wd(x0, x1, 2 * j + 1));
      }
    }
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int r = 0; r < 4; ++r) red[warp][n][lane][r] = acc[n][r];
    if (s != 0 && tid == 0 && ch == 0) {
      unsigned polls = 0;
      for (;;) {
        unsigned long long v;
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(sy + tile) : "memory");
        if ((unsigned)v) break;
        if (++polls >> 26) __trap();
      }
      unsigned long long h;
      asm volatile("atom.relaxed.gpu.global.add.u64 %0, [%1], %2;" : "=l"(h) : "l"(sy + tile), "l"(1ull << 32) : "memory");
      if ((unsigned)(h >> 32) == S - 2) asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(sy + tile), "l"(0ull) : "memory");
    }
    __syncthreads();
    for (int i = tid; i < 4 * 8 * NT; i += 128) {
      const int q = i & 3, col = i >> 2, tok = c0 + col;
      if (tok < M) {
        const int n = col >> 3, c = col & 7;
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int row = 4 * q + k, ln = (row & 7) * 4 + (c >> 1), r = (c & 1) + (row >= 8 ? 2 : 0);
          v[k] = ((red[0][n][ln][r] + red[1][n][ln][r]) + red[2][n][ln][r]) + red[3][n][ln][r];
        }
        asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                     :: "l"(out + (unsigned long long)tok * E + tile * 16 + 4 * q), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3])
                     : "memory");
      }
    }
    __syncthreads();
  }
}
""",
    "attention_vendored": (
        expand_wgmma_operands(r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>
namespace {
__device__ __noinline__ void spin_fail() { __trap(); }
#define SPIN_T0 unsigned _spin_n = 0
#define SPIN_CHECK do { if (++_spin_n > (1u << 24)) spin_fail(); } while (0)
template <int L, bool F>
struct Cfg {
  static constexpr int NT = (L == 1) ? 128 : 256;
  static constexpr bool WS = F;
  static constexpr int NP = WS ? 128 : 0;
  static constexpr int NTX = NT + NP;
  static constexpr int MINB = 2;
  static constexpr int BASEREGS = (65536 / (2 * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (2 * NTX)) / 8 * 8;
  static constexpr int PREGS = (L == 1) ? 56 : 32;
  static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
                                   ? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
  static constexpr int STAGES = F ? ((L == 1) ? 3 : 4) : 3;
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
constexpr int WS_ARRIVE_A = 8192, WS_ARRIVE_B = 12288, WS_EPOCH = 24576, WS_FLAT_ARRIVE = 30020, WS_FLAT_EPOCH = 30022;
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
  int unused_[4];
  int ld_qkv, row_bytes;
  float scale_log2;
  int coop;
  int lp;
  int lrb;
  int off32;
  unsigned ns_magic;
  int opw;
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes, bool pred) {
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
               ::"r"(dst), "l"(src), "r"(src_bytes), "r"((int)pred));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait_full(uint64_t* bar, int parity) {
  asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ uint64_t h32_pol_ef() {
  uint64_t p; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void cp_async16_ef(uint32_t dst, const void* src, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 16, %2;\n" ::"r"(dst), "l"(src), "l"(pol));
}
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
__device__ __forceinline__ void wgsync(int wg) {
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
}
template <bool WS, int NT>
__device__ __forceinline__ void csync() {
  if constexpr (WS) asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  else __syncthreads();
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
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t cvt2(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
  return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 lds128(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint2 lds64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }
__device__ __forceinline__ void load_v_frags(const uint8_t* V, int kb, int hk, int g, int tig, uint32_t* b0,
                                             uint32_t* b1) {
  const int ch = hk * 4 + (g >> 1), off = (g & 1) * 8;
  const int k0 = kb + 2 * tig;
  const uint2 v0 = lds64(V + k0 * ROWB + ((ch ^ (k0 & 7)) << 4) + off);
  const uint2 v1 = lds64(V + (k0 + 1) * ROWB + ((ch ^ ((k0 + 1) & 7)) << 4) + off);
  const uint2 v2 = lds64(V + (k0 + 8) * ROWB + ((ch ^ ((k0 + 8) & 7)) << 4) + off);
  const uint2 v3 = lds64(V + (k0 + 9) * ROWB + ((ch ^ ((k0 + 9) & 7)) << 4) + off);
  uint32_t x;
  x = prmt(v0.x, v1.x, 0x5140); b0[0] = cvt2(x); b0[1] = cvt2h(x);
  x = prmt(v0.x, v1.x, 0x7362); b0[2] = cvt2(x); b0[3] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x5140); b0[4] = cvt2(x); b0[5] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x7362); b0[6] = cvt2(x); b0[7] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x5140); b1[0] = cvt2(x); b1[1] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x7362); b1[2] = cvt2(x); b1[3] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x5140); b1[4] = cvt2(x); b1[5] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x7362); b1[6] = cvt2(x); b1[7] = cvt2h(x);
}
__device__ __forceinline__ void red_f32(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
__device__ __forceinline__ void red_v4_bf16(void* a, const uint4 v) {
  asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};" ::"l"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
}
__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, ..., %15, "
      "%16, ..., %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]), ..., "+f"(d[7]),
        "+f"(d[8]), ..., "+f"(d[15]),
        "+f"(d[16]), ..., "+f"(d[23]),
        "+f"(d[24]), ..., "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
}
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float* d, float* e, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0, ..., %15, "
      "%16, ..., %35}, "
      "{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n"
      : "+f"(d[0]), ..., "+f"(d[7]),
        "+f"(d[8]), ..., "+f"(d[15]),
        "+f"(d[16]), ..., "+f"(d[23]),
        "+f"(d[24]), ..., "+f"(d[31]),
        "+f"(e[0]), "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
__device__ __forceinline__ int fdiv_i(int x, int d) {
  const float rd = __fdividef(1.f, __int2float_rn(d));
  int q = __float2int_rz(__int2float_rn(x) * rd);
  const int r = x - q * d;
  q += (r >= d) - (r < 0);
  return q;
}
__device__ __forceinline__ float sigm(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ int copy_of(int x, int n) {
  if (n == 1) return 0;
  return x - fdiv_i(x, n) * n;
}
__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
typedef int ix_t;
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const Params& p, int64_t row, int col_bytes) {
  if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
  return base + row * p.row_bytes + col_bytes;
}
template <int N, int NTH, class F>
__device__ __forceinline__ void tfor(int tid, F&& f) {
#pragma unroll
  for (int e0 = 0; e0 < N; e0 += NTH) {
    const int e = e0 + tid;
    if ((N % NTH) == 0 || e < N) f(e);
  }
}
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ uint32_t pack_e4m3x4(uint32_t h01, uint32_t h23) {
  __half2_raw a, b;
  a.x = (unsigned short)(h01 & 0xffffu); a.y = (unsigned short)(h01 >> 16);
  b.x = (unsigned short)(h23 & 0xffffu); b.y = (unsigned short)(h23 >> 16);
  const uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
  return (lo & 0xffffu) | (hi << 16);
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
template <int L, bool F>
struct Smem {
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
  int idx[2 * Cfg<L, F>::STAGES * TILE];
  alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 18432];
  alignas(1024) uint8_t q8s[(L == 8) ? 8192 : 16];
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
__device__ __forceinline__ bool h16_kbig(const uint8_t* k, const int tid, const uint32_t c4) {
  const uint4 a = reinterpret_cast<const uint4*>(k)[tid], b = reinterpret_cast<const uint4*>(k)[tid + 256];
  constexpr uint32_t M = 0x7f7f7f7fu;
  return (__vcmpgeu4(a.x & M, c4) | __vcmpgeu4(a.y & M, c4) | __vcmpgeu4(a.z & M, c4) | __vcmpgeu4(a.w & M, c4) |
          __vcmpgeu4(b.x & M, c4) | __vcmpgeu4(b.y & M, c4) | __vcmpgeu4(b.z & M, c4) | __vcmpgeu4(b.w & M, c4)) != 0u;
}
__device__ __forceinline__ bool g15h_bad(const float l, const float ss) {
  return l < 0x1p-40f || l > 0x1p64f || ss > 0x1p127f;
}
__device__ __forceinline__ float g15h_f8(const uint32_t w, const int k) {
  const __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)((w >> (8 * k)) & 0xffu), __NV_E4M3);
  return __half2float(__half(h));
}
template <int TEAM>
__device__ __forceinline__ float g15h_sum(const unsigned mask, float x) {
#pragma unroll
  for (int s = 1; s < TEAM; s *= 2) x += __shfl_xor_sync(mask, x, s);
  return x;
}
template <int L, int D>
__device__ __forceinline__ void g15h_out(const Params& p, const int b, const int pair, const int j, const int hh,
                                         const int d0, const float vscale) {
  constexpr int TEAM = 64 / D;
  const unsigned mask = ((1u << TEAM) - 1u) << (threadIdx.x & (32 - TEAM));
  const int seq = __ldg(p.seq_lens + b), pj = seq + j;
  const int lo = p.window ? max(0, pj + 1 - p.window) : 0;
  float q[D], o[D];
  const __nv_bfloat16* qr = p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + d0;
  float ss = 0.f;
#pragma unroll 1
  for (int d = 0; d < D; ++d) { q[d] = __bfloat162float(qr[d]); ss += q[d] * q[d]; o[d] = 0.f; }
  const float rq = rsqrtf(g15h_sum<TEAM>(mask, ss) * (1.f / 64.f) + 1e-5f);
#pragma unroll 1
  for (int d = 0; d < D; d += 2) {
    float a0 = q[d] * rq, a1 = q[d + 1] * rq;
    if (p.rope) {
      const float ang = (float)pj * __ldg(p.inv_freq + (d0 + d) / 2);
      const float kq = rintf(ang * 0.15915493667125702f);
      float rr = fmaf(-kq, 6.25f, ang);
      rr = fmaf(-kq, 0.03318530693650246f, rr);
      rr = fmaf(-kq, 2.430837753308879e-10f, rr);
      float sv, cv;
      __sincosf(rr, &sv, &cv);
      const float t0 = a0 * cv - a1 * sv;
      a1 = a0 * sv + a1 * cv;
      a0 = t0;
    }
    q[d] = a0;
    q[d + 1] = a1;
  }
  const float sl = p.scale_log2 * __ldg(p.k_scale);
  const int col = (2 * pair + (hh >> 3)) * 64;
  float m = -INFINITY, l = 0.f;
#pragma unroll 1
  for (int pos = lo; pos <= pj; ++pos) {
    const int64_t row = pos < seq ? ((int64_t)__ldg(p.page_table + (int64_t)b * p.max_pages + (pos >> p.lp)) << p.lp) + (pos & (p.P - 1))
                                  : (int64_t)__ldg(p.cache_loc + b * L + (pos - seq));
    const unsigned* kr = reinterpret_cast<const unsigned*>(p.k_cache + row * p.row_bytes + col) + d0 / 4;
    const unsigned* vr = reinterpret_cast<const unsigned*>(p.v_cache + row * p.row_bytes + col) + d0 / 4;
    float s = 0.f;
#pragma unroll 1
    for (int c = 0; c < D / 4; ++c) {
      const uint32_t w = __ldcg(kr + c);
      s += q[4 * c] * g15h_f8(w, 0) + q[4 * c + 1] * g15h_f8(w, 1) + q[4 * c + 2] * g15h_f8(w, 2) + q[4 * c + 3] * g15h_f8(w, 3);
    }
    s = g15h_sum<TEAM>(mask, s) * sl;
    if (s > m) {
      const float al = exp2f(m - s);
      l *= al;
#pragma unroll 1
      for (int d = 0; d < D; ++d) o[d] *= al;
      m = s;
    }
    {
      const float pw = exp2f(s - m);
      l += pw;
#pragma unroll 1
      for (int c = 0; c < D / 4; ++c) {
        const uint32_t w = __ldcg(vr + c);
#pragma unroll
        for (int k = 0; k < 4; ++k) o[4 * c + k] += pw * g15h_f8(w, k);
      }
    }
  }
  const float inv = __fdividef(vscale, l);
  ss = 0.f;
#pragma unroll 1
  for (int d = 0; d < D; ++d) { o[d] = (o[d] * inv); ss += o[d] * o[d]; }
  const float rn = rsqrtf(g15h_sum<TEAM>(mask, ss) * (1.f / 64.f) + 1e-5f);
  const __nv_bfloat16* gr = p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + d0;
  __nv_bfloat16* out = p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + d0;
#pragma unroll 1
  for (int d = 0; d < D; ++d) out[d] = __float2bfloat16_rn(o[d] * rn * sigm(__bfloat162float(gr[d])));
}
template <int L, bool BF = false>
__device__ __forceinline__ void sum_copies(const Params& p, const int bp, const int j, const int hh, const int part,
                                           const bool act, float (&y)[8], float& lsum) {
  if constexpr (BF) {
    if (act) {
      uint4 xr[8];
      float lc[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        if (c < p.nc) {
          const __nv_bfloat16* acc = reinterpret_cast<const __nv_bfloat16*>(p.ws_acc) + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
          xr[c] = __ldcg(reinterpret_cast<const uint4*>(acc));
          lc[c] = __ldcg(p.ws_l + ((bp * p.nc + c) * L + j) * 16 + hh);
        }
      }
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        if (c < p.nc) {
          const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr[c]);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 xf = __bfloat1622float2(x2[e]);
            y[2 * e] += xf.x;
            y[2 * e + 1] += xf.y;
          }
          lsum += lc[c];
          __nv_bfloat16* acc = reinterpret_cast<__nv_bfloat16*>(p.ws_acc) + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
          *reinterpret_cast<uint4*>(acc) = make_uint4(0, 0, 0, 0);
          if (part == 0) p.ws_l[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
        }
      }
    }
    return;
  }
  if (p.nc == 1) {
    if (act) {
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      const float4 xa = __ldcg(reinterpret_cast<const float4*>(acc));
      const float4 xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      const float lc = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
      y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
      lsum += lc;
      *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
      *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
    }
    return;
  }
  if (p.nc == 8) {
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
        y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
        y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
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
        y[0] += xa[u].x; y[1] += xa[u].y; y[2] += xa[u].z; y[3] += xa[u].w;
        y[4] += xb[u].x; y[5] += xb[u].y; y[6] += xb[u].z; y[7] += xb[u].w;
        lsum += lc[u];
        float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
      }
    }
  }
}
template <int L, int NT, bool BF = false>
__device__ __forceinline__ void fin_nc1(const Params& p, const int b, const int pair, const int bp, const float vscale,
                                     const int dry) {
  const int tid = threadIdx.x;
  constexpr int PASSES = L * 16 / (NT / 8);
  constexpr int GP = PASSES >= 2 ? 2 : 1;
  const int part = tid & 7;
  bool g15 = false;
#pragma unroll 1
  for (int p0 = 0; p0 < PASSES; p0 += GP) {
    float4 xa[GP], xb[GP];
    float lc[GP];
    uint4 graw[GP];
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      if constexpr (BF) {
        const uint4 xr = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.ws_acc) + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8));
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
        const float2 f0 = __bfloat1622float2(x2[0]), f1 = __bfloat1622float2(x2[1]), f2 = __bfloat1622float2(x2[2]), f3 = __bfloat1622float2(x2[3]);
        xa[u] = make_float4(f0.x, f0.y, f1.x, f1.y);
        xb[u] = make_float4(f2.x, f2.y, f3.x, f3.y);
      } else {
        const float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
        xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      }
      lc[u] = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
    }
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      if (!dry) {
        if constexpr (BF) {
          *reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(p.ws_acc) + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8) = make_uint4(0, 0, 0, 0);
        } else {
          *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
          *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
      }
      const float inv = lc[u] > 0.f ? __fdividef(vscale, lc[u]) : 0.f;
      const bool ka = lc[u] > 0.f;
      float y[8] = {(ka ? xa[u].x * inv : 0.f), (ka ? xa[u].y * inv : 0.f), (ka ? xa[u].z * inv : 0.f), (ka ? xa[u].w * inv : 0.f),
                    (ka ? xb[u].x * inv : 0.f), (ka ? xb[u].y * inv : 0.f), (ka ? xb[u].z * inv : 0.f), (ka ? xb[u].w * inv : 0.f)};
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += y[e] * y[e];
      ss = oct_sum(ss);
      g15 |= g15h_bad(lc[u], ss);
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
      if (!dry) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
  if (g15) {
#pragma unroll 1
    for (int ps = 0; ps < PASSES; ++ps) {
      const int rr = ps * (NT / 8) + (tid >> 3);
      if (!dry) g15h_out<L, 8>(p, b, pair, rr >> 4, rr & 15, part * 8, vscale);
    }
  }
}
template <int L, int NT, bool PTR, class SM>
__device__ __noinline__ bool ws_patch_ni(SM* Sp, int i, int st, int start, int seq, int end, int tid) {
  SM& S = *Sp;
  const int t0 = start + i * TILE;
  const int lo = max(t0, seq), hi = min(t0 + TILE, end);
  if (lo < hi) {
    for (int e = tid; e < (hi - lo) * 8; e += NT) {
      const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
      const int sw = ((c ^ (r & 7)) << 4);
      *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
      *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
    }
    if (L == 8) fence_proxy_async();
  }
  return lo < hi;
}
template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT>& S, const int b_, const int pair_, const bool first,
                                        const int start_, const int end_, const int seq_, const int n_keys_,
                                        const int copy_, const int chunk_, const int tb_ = 0, const int unused_ = 0,
                                        const bool skip_init_ = false) {
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
  const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
  const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
  constexpr bool HKVB = FLAT && L == 1 && (MODE & 64) != 0;
  constexpr bool ONE = !FLAT && (MODE & 4) != 0;
  constexpr bool L1DIET = !FLAT && L == 1 && !ONE && (MODE & 128) != 0;
  constexpr bool L1D_FEXP = MODE == 8331;
  constexpr bool H16 = !FLAT && L == 8 && MODE == 15;
  constexpr bool BFR1 = !FLAT && L == 1 && (MODE == 141 || MODE == 8331);
  static_assert(FLAT || (MODE & 3) == 1 || (MODE & 3) == 3, "per-request instances: plain (1) or cooperative (3)");
  const bool M_COOP = (MODE & 8192) ? false : ((MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3);
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT>::WS;
  const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
  const int g = lane >> 2, tig = lane & 3;
  const int split = first ? 0 : 1;
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;
  if constexpr (WS) {
    constexpr int NP = Cfg<L, FLAT>::NP;
    constexpr int PR = NP / 8;
    constexpr int PK = TILE / PR;
    if (!skip_init_) {
      if (ROLE == 2 && tid == 0) {
        for (int st = 0; st < STAGES; ++st) {
          mbar_init_n(&S.full[st], NP);
          mbar_init_n(&S.empty[st], NT);
        }
        mbar_fence_init();
      }
      __syncthreads();
    }
    if constexpr (ROLE == 1) {
      const int q = tid - NT;
      const int ch = q & 7, r0 = q >> 3;
      const int* ptr = p.page_table + (ix_t)b * p.max_pages;
      const int cache_end = min(end, seq);
      int pg[PK];
      static_assert(PR % 8 == 0, "the swizzle chunk must match across a thread's rows");
      const bool pfast = p.off32 && p.lp == 0;
      const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
      const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
      const uint64_t h32pol = HKVB ? h32_pol_ef() : 0ull;
      constexpr bool TMAPG_ON = (L == 1);
      constexpr int PS = 4, PD = 3;
      int pgb = 0;
      if constexpr (TMAPG_ON) {
          if (q == 0) {
            for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
            mbar_fence_init();
          }
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
      }
      const long long pt_total = (long long)p.B * p.max_pages;
      const long long pt_lim = (pt_total + 3) & -4;
      auto fetch_pages = [&](int x) {
        if (q == 0 && x < ntiles) {
          const int slot = (pgb + x) % PS;
          const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> p.lp);
          const long long w0 = e0 & -4;
          const long long w1 = min(pt_lim, (e0 + 64 + 3) & -4);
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
      uint32_t kcur = HKVB ? smem_u32(S.k) + pso + (uint32_t)((tb % STAGES) * STAGE_BYTES) : 0u;
      uint32_t vcur = HKVB ? smem_u32(S.v) + pso + (uint32_t)((tb % STAGES) * STAGE_BYTES) : 0u;
      (void)h32pol; (void)kcur; (void)vcur;
      for (int x = 0; x < ntiles; ++x) {
        const int st = (tb + x) % STAGES;
        int pgn[PK];
        if constexpr (TMAPG_ON) {
          fetch_pages(x + PD);
          load_pages_t(x, pg);
        } else {
          load_pages(x + 1, pgn);
        }
        if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
        const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
        if (pfast && start + x * TILE + TILE <= cache_end) {
#pragma unroll
          for (int k = 0; k < PK; ++k) {
            const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
            if constexpr (HKVB) {
              cp_async16_ef(kcur + k * (PR * ROWB), p.k_cache + off, h32pol);
              cp_async16_ef(vcur + k * (PR * ROWB), p.v_cache + off, h32pol);
            } else {
              cp_async16(kb + pso + k * (PR * ROWB), p.k_cache + off, 16);
              cp_async16(vb + pso + k * (PR * ROWB), p.v_cache + off, 16);
            }
          }
        } else
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int r = r0 + PR * k;
          const int pos = start + x * TILE + r;
          const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
          if (pos < cache_end) {
            if (p.off32) {
              const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + ch * 16);
              if constexpr (HKVB) {
                cp_async16_ef(kcur + k * (PR * ROWB), p.k_cache + off, h32pol);
                cp_async16_ef(vcur + k * (PR * ROWB), p.v_cache + off, h32pol);
              } else {
                cp_async16(kb + so, p.k_cache + off, 16);
                cp_async16(vb + so, p.v_cache + off, 16);
              }
            } else
            {
              const int64_t off = (((int64_t)pg[k] << p.lp) + (pos & (p.P - 1))) * p.row_bytes + pair * 128 + ch * 16;
              if constexpr (HKVB) {
                cp_async16_ef(kcur + k * (PR * ROWB), p.k_cache + off, h32pol);
                cp_async16_ef(vcur + k * (PR * ROWB), p.v_cache + off, h32pol);
              } else {
                cp_async16(kb + so, p.k_cache + off, 16);
                cp_async16(vb + so, p.v_cache + off, 16);
              }
            }
          } else if (pos >= end) {
            cp_async16_zero(kb + so, p.k_cache);
            cp_async16_zero(vb + so, p.v_cache);
          }
        }
        cp_async_mbar_arrive(&S.full[st]);
        if constexpr (HKVB) {
          if (st == STAGES - 1) { kcur -= (STAGES - 1) * STAGE_BYTES; vcur -= (STAGES - 1) * STAGE_BYTES; }
          else { kcur += STAGE_BYTES; vcur += STAGE_BYTES; }
        }
        if constexpr (TMAPG_ON) {
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
        } else {
#pragma unroll
          for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
        }
      }
        cp_wait<0>();
        __syncthreads();
      return true;
    }
  }
  if constexpr (ROLE != 1) {
  const int prow = tid >> 1, phalf = tid & 1;
  const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
  const int part = tid & 7;
  const int cchunk = tid & 7, crow0 = tid >> 3;
  constexpr int RPP = NT / 8;
  auto issue_kv = [&](int x, bool with_new) {
    const int st = x % STAGES;
    const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
    bool generic = false;
    if (with_new && p.off32 && p.lp == 0 && start + x * TILE + TILE <= min(end, seq)) {
      const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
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
          const uint32_t off = ((((uint32_t)idxs[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        } else
        {
          const int64_t row = ((int64_t)idxs[r] << p.lp) + (pos & (p.P - 1));
          const int64_t off = row * p.row_bytes + pair * 128 + cchunk * 16;
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        }
      } else if (pos < end) {
        if (with_new) {
          *reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
          *reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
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
      if (pos < end && pos < seq) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), pt_row + (pos >> p.lp));
    }
  };
  auto ws_patch = [&](int i, int st) {
    const int t0 = start + i * TILE;
    const int lo = max(t0, seq), hi = min(t0 + TILE, end);
    if (lo < hi) {
      for (int e = tid; e < (hi - lo) * 8; e += NT) {
        const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
        const int sw = ((c ^ (r & 7)) << 4);
        *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
        *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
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
        *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
        *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
      }
      if (L == 8) fence_proxy_async();
    }
    return lo < hi;
  };
  int tidL = tid, partL = part;
  constexpr int QPASS = L * 16 / RPP;
  const bool has_new = end > seq;
  constexpr int KPASS = (L * 4 + RPP - 1) / RPP;
  constexpr bool QDIR = L == 8 && !WS;
  constexpr bool IDXF = !WS;
  {
  if constexpr (!WS) {
#pragma unroll
    for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
  }
  cp_commit();
  if (!WS && (MODE & 8)) {
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
    partL = tidL & 7;
  }
  constexpr bool KVPW = !FLAT && L == 1 && MODE == 1153;
  constexpr int NTQ = KVPW ? NT - 32 : NT;
  if constexpr (KVPW) {
    if (warp == NT / 32 - 1) {
      int pg[(STAGES - 1) * TILE / 32];
#pragma unroll
      for (int k = 0; k < (STAGES - 1) * TILE / 32; ++k) {
        const int pos = start + k * 32 + lane;
        pg[k] = pos < end && pos < seq ? __ldg(pt_row + (pos >> p.lp)) : 0;
      }
#pragma unroll
      for (int k = 0; k < (STAGES - 1) * TILE / 32; ++k) {
        const int pos = start + k * 32 + lane;
        if (pos < end && pos < seq) {
          const int64_t row = ((int64_t)pg[k] << p.lp) + (pos & (p.P - 1));
          asm volatile("prefetch.global.L2 [%0];" ::"l"(cache_row(p.k_cache, p, row, pair * 128)));
          asm volatile("prefetch.global.L2 [%0];" ::"l"(cache_row(p.v_cache, p, row, pair * 128)));
        }
      }
    }
  }
  pdl_wait();
  if constexpr (MODE == 141) pdl_launch_dependents();
  if constexpr (L == 1 && ((!FLAT && (MODE == 129 || MODE == 1153)) || (FLAT && MODE == 64))) { if (p.opw) pdl_launch_dependents(); }
  if (!KVPW || tidL < NTQ) tfor<L * 16 * 8, NTQ>(tidL, [&](int e) {
    const int rr = e >> 3, ch = e & 7;
    const int j = rr >> 4, hh = rr & 15;
    cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
  });
  if (has_new && (!KVPW || tidL < NTQ)) {
    tfor<L * 4 * 8, NTQ>(tidL, [&](int e) {
      const int rr = e >> 3, ch = e & 7;
      const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
      cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
    });
  }
  if (tidL < 8) cp_async16(smem_u32(&S.ifreq[tidL * 4]), p.inv_freq + tidL * 4, 16);
  else if (tidL == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
  else if (tidL == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
  else if (!FLAT && M_COOP && tidL == 10)
    cp_async4(smem_u32(&S.sense), p.ws_cnt + WS_EPOCH + bp);
  else if (tidL >= 16 && tidL < 16 + L) {
    const int jj = tidL - 16;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
  }
  cp_commit();
  if (split == 0) {
    tfor<L * 16, NT>(tidL, [&](int e) {
      const __nv_bfloat16* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
    });
  }
  cp_wait<IDXF ? 1 : 0>();
  csync<WS, NT>();
  if constexpr (!WS) {
    constexpr int PRE = STAGES - 1;
    bool one = false;
    if (ONE && p.off32 && p.lp == 0) {
      one = true;
      const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
      const int cend = min(end, seq);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
          const int pr = start + r;
          const bool cached = pr < cend;
          const bool doit = cached || pr >= end;
          const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;
          cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
          cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
      }
#pragma unroll
      for (int k = 0; k < STAGES - 1; ++k) cp_commit();
    }
    if (!one) {
#pragma unroll
    for (int k = 0; k < STAGES - 1; ++k) {
      if (k < PRE && k < ntiles) issue_kv(k, false);
      issue_idx(k + STAGES - 1);
      if (k < PRE - 1 || k == STAGES - 2) cp_commit();
    }
    }
  }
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
  const float kscale = S.scl[0], vscale = S.scl[1];
  const float sl2 = p.scale_log2 * kscale;
  const uint32_t h16c4 = H16 ? 0x01010101u * (uint32_t)to_e4m3(16.f / kscale) : 0u;
  bool h16big = false;
  if constexpr (QDIR) {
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
        x[2 * e] = fa.x; x[2 * e + 1] = fa.y;
        x[8 + 2 * e] = fb.x; x[8 + 2 * e + 1] = fb.y;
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
      *reinterpret_cast<uint4*>(S.q8s + hk4 * 4096 + r4 * 64 + (((kb >> 4) ^ ((r4 >> 1) & 3)) << 4)) =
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
    const float qsc = (L == 8) ? 1.f : sl2;
    const int hk = hh >> 3, gg = hh & 7;
    if constexpr (QDIR) {
      const int r = j * 8 + gg, kb = partL * 8;
      *reinterpret_cast<uint2*>(S.q8s + hk * 4096 + r * 64 + (((kb >> 4) ^ ((r >> 1) & 3)) << 4) + (kb & 15)) =
          make_uint2(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]));
      continue;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
    if constexpr (L == 1) { const uint32_t t1 = qwp[1]; qwp[1] = qwp[2]; qwp[2] = t1; }
    if constexpr (WS) {
      *reinterpret_cast<uint4*>(S.kvq + rr * 128 + partL * 16) = qw;
    } else {
      uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
      *reinterpret_cast<uint4*>(qs + (j * 8 + gg) * 128 + partL * 16) = qw;
    }
  }
  if constexpr (QDIR) fence_proxy_async();
  if (has_new) {
#pragma unroll
    for (int ps = 0; ps < KPASS; ++ps) {
      const int rr = ps * RPP + (tidL >> 3);
      const bool live = rr < L * 4;
      const int kind = rr / (2 * L);
      const int jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      float x[8];
      const uint4 kvv = live ? *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + partL * 8]) : make_uint4(0, 0, 0, 0);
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
        for (int e = 0; e < 4; e += 2) {
          w0 |= (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(x[e] * sc, x[e + 1] * sc), __NV_SATFINITE, __NV_E4M3) << (8 * e);
          w1 |= (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(x[4 + e] * sc, x[5 + e] * sc), __NV_SATFINITE, __NV_E4M3) << (8 * e);
        }
        uint8_t* dst = (kind == 0 ? S.kn : S.vn) + jj * ROWB + hh * 64 + partL * 8;
        *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
        const int pos = seq + jj;
        if (pos >= start && pos < end) {
          const int64_t row = S.cloc[jj];
          uint8_t* g8 = const_cast<uint8_t*>(cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
          *reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
        }
      }
    }
  }
  csync<WS, NT>();
  if (!WS && has_new) {
    for (int x = 0; x < (STAGES - 1) && x < ntiles; ++x) {
      const int st = x % STAGES;
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const int pos = start + x * TILE + r;
        if (pos >= seq && pos < end) {
          const int sw = ((cchunk ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
          *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
        }
      }
    }
    if (L == 8) fence_proxy_async();
  }
  constexpr int MT = 1;
  constexpr int NROW = (L == 1) ? 1 : 2;
  const int hk = __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0);
  const int wsub = __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0);
  const int wgi = hk;
  float o[MT][8][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[mt][t][e] = 0.f;
  float m_r[NROW], l_r[NROW];
#pragma unroll
  for (int r = 0; r < NROW; ++r) { m_r[r] = -INFINITY; l_r[r] = 0.f; }
  const int lo_all = (L == 1 || !p.window) ? start : max(start, seq + (L - 1) - p.window + 1);
  const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);
  if constexpr (L == 1) {
  uint32_t qa[4][2];
  {
    const uint8_t* qs = WS ? S.kvq + hk * 8 * 128 : (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
    const uint4 l0 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig);
    const uint4 l1 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig + 16);
    qa[0][0] = l0.x; qa[0][1] = l0.y; qa[1][0] = l0.z; qa[1][1] = l0.w;
    qa[2][0] = l1.x; qa[2][1] = l1.y; qa[3][0] = l1.z; qa[3][1] = l1.w;
  }
  float lsacc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int i = 0; i < ntiles; ++i) {
    if constexpr (WS) {
      if (ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
    } else {
      cp_wait<STAGES - 2>();
      __syncthreads();
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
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
      kw[nt][0] = kb.x; kw[nt][1] = kb.y; kw[nt][2] = kb.z; kw[nt][3] = kb.w;
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float se[4] = {0.f, 0.f, 0.f, 0.f}, so[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        mma_f16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h]), cvt2h(kw[nt][2 * h]));
        mma_f16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h + 1]), cvt2h(kw[nt][2 * h + 1]));
      }
      s[nt][0] = se[0] + so[2]; s[nt][1] = se[1] + so[3]; s[nt][2] = 0.f; s[nt][3] = 0.f;
    }
    if (!interior) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int pos = t0 + 32 * wsub + 8 * nt + 2 * tig + e;
          if (pos >= end) s[nt][e] = -INFINITY;
        }
    }
    if constexpr (!L1DIET) {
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
      if constexpr (ONE) {
        l_r[0] = ls;
      } else {
        l_r[0] = l_r[0] * alpha + ls;
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
      }
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        uint32_t b0[8], b1[8];
        load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
        const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
        const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
        for (int t = 0; t < 8; ++t) mma_f16(o[0][t], a0, 0u, a2, 0u, b0[t], b1[t]);
      }
    }
    } else {
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
    if (i == 0) {
      mx = quad_max(mx);
      m_r[0] = (mx == -INFINITY) ? 0.f : mx;
    } else if (__any_sync(0xffffffffu, mx > m_r[0] + 8.f)) {
      mx = quad_max(mx);
      const float nm = fmaxf(mx, m_r[0]);
      const float alpha = ex2(m_r[0] - nm);
      m_r[0] = nm;
#pragma unroll
      for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
      if constexpr (L1D_FEXP) { lsacc[0] *= alpha; lsacc[1] *= alpha; }
      else l_r[0] *= alpha;
    }
    const float off = m_r[0];
    uint32_t pa[4];
    if constexpr (L1D_FEXP) {
      const float cb = (15360.f + 12582912.f) - 1024.f * off;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float c0 = fmaxf(fmaf(s[nt][0], 1024.f, cb), 12582912.f);
        const float c1 = fmaxf(fmaf(s[nt][1], 1024.f, cb), 12582912.f);
        pa[nt] = prmt(__float_as_uint(c0), __float_as_uint(c1), 0x5410);
      }
    } else {
      float ls = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const float p0 = ex2(s[nt][0] - off), p1 = ex2(s[nt][1] - off);
        ls += p0 + p1;
        pa[nt] = pack_h2(p0, p1);
      }
      l_r[0] += ls;
    }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t b0[8], b1[8];
      load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
#pragma unroll
      for (int t = 0; t < 8; ++t) mma_f16(o[0][t], pa[2 * ks], 0u, pa[2 * ks + 1], 0u, b0[t], b1[t]);
      if constexpr (L1D_FEXP) mma_f16(lsacc, pa[2 * ks], 0u, pa[2 * ks + 1], 0u, 0x3C003C00u, 0x3C003C00u);
    }
    }
    if constexpr (WS) {
      __syncwarp();
      mbar_arrive(&S.empty[(tb + i) % STAGES]);
    }
  }
  if constexpr (L1DIET && L1D_FEXP) l_r[0] = 0.25f * lsacc[0];
  pdl_launch_dependents();
  } else {
  uint8_t* V16 = S.kvq;
  uint32_t qa8[2][4];
  if constexpr (!QDIR) {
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
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int kb = 32 * ks + 16 * hf + 4 * tig;
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf];
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf + 1];
        }
      fence_proxy_async();
  }
  float cr[2] = {0.f, 0.f};
  const float ssc = sl2;
  float thr[2] = {0.f, 0.f};
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  bool first = true;
    float* oz = &o[0][0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  const int ckey = tid >> 2, cq = tid & 3;
  const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;
  const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
  const int vr0 = (vw >= 4) ? 1 : 0;
  const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
  const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
  const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
  constexpr bool STSM_ON = !FLAT;
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  constexpr bool LSYNCN = !WS && !FLAT;
  constexpr bool LSYNC = WS;
  int st_c = tb % STAGES;
  uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
  const uint32_t vsrc0 = smem_u32(S.v);
  uint8_t* vtb_c = S.kvq + hk * 4608;
  const uintptr_t vtb_x = uintptr_t(S.kvq + hk * 4608) ^ uintptr_t(S.kvq + (2 + hk) * 4608);
  uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
  const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
  const int i_new = seq > start ? (seq - start) / TILE : 0;
  uint32_t i_lo = 0, i_span = 0;
  uint32_t r_lo = 0x7fffffffu, r_span = 0u;
  if constexpr (WS) {
    const int hi2 = min(end - 1, seq - 1);
    const int a = (lo_all - start + TILE - 1) / TILE;
    const int z = hi2 - (TILE - 1) - start;
    const int bz = z >= 0 ? z / TILE : -1;
    r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }
  int i_cur = 0, cnt2 = 0;
  const int nit = ntiles;
  constexpr int UNR8 = WS ? 2 : 1;
#pragma unroll (UNR8)
  for (int jj = 0; jj < nit; ++jj) {
    const int i = jj;
      if constexpr (WS) {
      bool patched;
        mbar_wait_full(&S.full[st_c], ph_c);
        patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, false>(&S, i, st_c, start, seq, end, tid);
      if (patched || i == 0) csync<WS, NT>();
    } else {
      cp_wait<STAGES - 2>();
      __syncthreads();
    }
    if constexpr (H16) h16big |= h16_kbig(S.k + st_c * STAGE_BYTES, tid, h16c4);
    const int st = st_c;
    float s[32];
    wgmma_fence();
      const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
      const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
      const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
      const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
      wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
    wgmma_commit();
    if constexpr (!WS) {
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }
    if constexpr (FLAT) {
      wgmma_wait<1>();
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      float* od0 = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od0[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
    }
    uint8_t* V16t = V16 + 0;
    uint8_t* vtb = vtb_c;
      if (jj == 0) {
        const int wt = tid & 127;
        *reinterpret_cast<uint2*>(S.kvq + ((0 + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
            make_uint2(0x38383838u, 0x38383838u);
      }
      const uint32_t vsrc = vsrc0 + st * STAGE_BYTES;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);
        if constexpr (STSM_ON) {
          stsm_x4(smem_u32(vtb) + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
                  prmt(r2, r3, vsel1));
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
      if (!LSYNC && !LSYNCN) fence_proxy_async();
      if (LSYNC || LSYNCN) {
    } else wgsync(wgi);
    wgmma_wait<0>();
    #pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(s[e]);
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    if constexpr (WS) {
      mbar_arrive(&S.empty[st]);
    }
    const bool common_t = WS && ((uint32_t)i - r_lo <= r_span);
    const int t0 = start + i * TILE;
    const bool interior = common_t || ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all));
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
    constexpr bool PCHK = WS;
    const bool chk = PCHK && !first;
    float mlo = -INFINITY, mhi = -INFINITY;
    if (!chk) {
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    }
    if (!chk) {
      mlo *= ssc;
      mhi *= ssc;
    }
    float dlo, dhi;
    if (first) {
       mlo = quad_max(mlo); mhi = quad_max(mhi);
      dlo = (mlo == -INFINITY) ? 0.f : mlo;
      dhi = (mhi == -INFINITY) ? 0.f : mhi;
      cr[0] = dlo; cr[1] = dhi;
      first = false;
    } else {
      dlo = cr[0]; dhi = cr[1];
      if (!PCHK && __any_sync(0xffffffffu, (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
         mlo = quad_max(mlo); mhi = quad_max(mhi);
        const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
        const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
        lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
        cr[0] = nlo; cr[1] = nhi;
        dlo = nlo; dhi = nhi;
      }
    }
      constexpr bool PK2 = WS;
      if constexpr (PK2) {
        auto pack2 = [&]() {
#pragma unroll
          for (int kk = 0; kk < 2; ++kk) {
            const float* sv = s + 16 * kk;
            pa[kk][0] = e4m3x4f(ex2(fmaf(sv[0], ssc, -dlo)), ex2(fmaf(sv[1], ssc, -dlo)), ex2(fmaf(sv[4], ssc, -dlo)), ex2(fmaf(sv[5], ssc, -dlo)));
            pa[kk][1] = e4m3x4f(ex2(fmaf(sv[2], ssc, -dhi)), ex2(fmaf(sv[3], ssc, -dhi)), ex2(fmaf(sv[6], ssc, -dhi)), ex2(fmaf(sv[7], ssc, -dhi)));
            pa[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -dlo)), ex2(fmaf(sv[9], ssc, -dlo)), ex2(fmaf(sv[12], ssc, -dlo)), ex2(fmaf(sv[13], ssc, -dlo)));
            pa[kk][3] = e4m3x4f(ex2(fmaf(sv[10], ssc, -dhi)), ex2(fmaf(sv[11], ssc, -dhi)), ex2(fmaf(sv[14], ssc, -dhi)), ex2(fmaf(sv[15], ssc, -dhi)));
          }
        };
        pack2();
        if (chk) {
          constexpr uint32_t PB = 0x07070707u;
          const uint32_t ov = ((pa[0][0] + PB) | (pa[0][1] + PB) | (pa[0][2] + PB) | (pa[0][3] + PB) |
                               (pa[1][0] + PB) | (pa[1][1] + PB) | (pa[1][2] + PB) | (pa[1][3] + PB)) & 0x80808080u;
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
            for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
            lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
            cr[0] = nlo; cr[1] = nhi;
            dlo = nlo; dhi = nhi;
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
          wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
          wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
        wgmma_commit();
      }
#pragma unroll
      for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
        const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
        bool rchk = chk;
#pragma unroll 1
        for (;;) {
        pa[kk][0] = e4m3x4f(EXQ(fmaf(sv[0], ssc, -dlo), 0), EXQ(fmaf(sv[1], ssc, -dlo), 1), EXQ(fmaf(sv[4], ssc, -dlo), 2), EXQ(fmaf(sv[5], ssc, -dlo), 3));
        pa[kk][1] = e4m3x4f(EXQ(fmaf(sv[2], ssc, -dhi), 0), EXQ(fmaf(sv[3], ssc, -dhi), 1), EXQ(fmaf(sv[6], ssc, -dhi), 2), EXQ(fmaf(sv[7], ssc, -dhi), 3));
        pa[kk][2] = e4m3x4f(EXQ(fmaf(sv[8], ssc, -dlo), 0), EXQ(fmaf(sv[9], ssc, -dlo), 1), EXQ(fmaf(sv[12], ssc, -dlo), 2), EXQ(fmaf(sv[13], ssc, -dlo), 3));
        pa[kk][3] = e4m3x4f(EXQ(fmaf(sv[10], ssc, -dhi), 0), EXQ(fmaf(sv[11], ssc, -dhi), 1), EXQ(fmaf(sv[14], ssc, -dhi), 2), EXQ(fmaf(sv[15], ssc, -dhi), 3));
        if constexpr (!PCHK) break;
        else {
          if (!rchk) break;
          {
            constexpr uint32_t PB = 0x07070707u;
            const uint32_t ov = (((pa[kk][0] + PB) | (pa[kk][1] + PB) | (pa[kk][2] + PB) | (pa[kk][3] + PB)) & 0x80808080u);
            if (!__any_sync(0xffffffffu, ov != 0u)) break;
            {
              float hlo, hhi;
              hlo = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])), fmaxf(fmaxf(sv[8], sv[9]), fmaxf(sv[12], sv[13])));
              hhi = fmaxf(fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7])), fmaxf(fmaxf(sv[10], sv[11]), fmaxf(sv[14], sv[15])));
              hlo = quad_max(hlo) * ssc;
              hhi = quad_max(hhi) * ssc;
              const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
              const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
              if ((kk == 1)) {
                wgmma_wait<0>();
                float* odw = &o[0][0][0];
#pragma unroll
                for (int e = 0; e < 32; ++e) reg_fence(odw[e]);
#pragma unroll
                for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
              }
#pragma unroll
              for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
              lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
              cr[0] = nlo; cr[1] = nhi;
              dlo = nlo; dhi = nhi;
              rchk = false;
            }
          }
        }
        }
#undef EXQ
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
      float* od = &o[0][0][0];
          wgmma_wait<0>();
#pragma unroll
          for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
          for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
      vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
      vdesc_c ^= vdesc_x;
  }
  pdl_launch_dependents();
  wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
  {
    float* od = &o[0][0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  }
  m_r[0] = first ? -INFINITY : cr[0];
  m_r[1] = first ? -INFINITY : cr[1];
  l_r[0] = 0.25f * lacc[0];
  l_r[1] = 0.25f * lacc[2];
  }
  bool do_red = true;
  if (L == 1) {
    cp_wait<0>();
    csync<WS, NT>();
    float* xs = reinterpret_cast<float*>(S.k) + ((warp & 1) * 32 + lane) * 18;
    if (wsub == 1) {
      xs[0] = m_r[0];
      xs[1] = l_r[0];
#pragma unroll
      for (int t = 0; t < 8; ++t) { xs[2 + 2 * t] = o[0][t][0]; xs[3 + 2 * t] = o[0][t][1]; }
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
  if (do_red) {
#pragma unroll
  for (int r = 0; r < NROW; ++r) {
    const int mt = r >> 1, hf = r & 1;
    const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
    const int hh = hk * 8 + g;
    const float lsum = quad_sum(l_r[r]);
    const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
    float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
    if constexpr (BFR1) {
      __nv_bfloat16* accb = reinterpret_cast<__nv_bfloat16*>(p.ws_acc) + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64 + 16 * tig;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        uint4 v;
        uint32_t* w = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int t = 0; t < 8; t += 2) {
          const __nv_bfloat162 b2 = __floats2bfloat162_rn(o[mt][t][2 * hf + c] * f, o[mt][t + 1][2 * hf + c] * f);
          w[t >> 1] = *reinterpret_cast<const uint32_t*>(&b2);
        }
        red_v4_bf16(accb + 8 * c, v);
      }
    } else if constexpr (L == 1) {
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int t4 = 0; t4 < 8; t4 += 4)
          red_v4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                 o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
    } else {
      const bool odd = tig & 1;
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
        const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
        const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        red_v4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
      }
    }
    if (tig == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
  }
  }
  csync<WS, NT>();
  if ((FLAT && (L == 8)) && M_COOP) {
  } else if (!FLAT && M_COOP) {
    const int split_idx = (int)blockIdx.x;
    int nact = fdiv_i(n_keys + chunk - 1, chunk);
    int R = fdiv_i(L * 16 + nact - 1, nact);
    asm volatile("" : "+r"(nact), "+r"(R));
    constexpr bool GZ = MODE == 3;
    uint4 graw_first = make_uint4(0, 0, 0, 0);
    if constexpr (GZ) {
      const int rr = split_idx * R + (tid >> 3);
      if (rr < min(L * 16, split_idx * R + R))
        graw_first = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + (rr >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (rr & 15)) * 64 + (tid & 7) * 8);
    }
    const bool h16any = H16 && __syncthreads_or(h16big);
      if (tid == 0) {
      const int ep = S.sense;
      int* c = p.ws_cnt + ((ep & 1) ? WS_ARRIVE_B : WS_ARRIVE_A) + bp;
      const int mine = H16 ? ((end - start) << 9) + (int)h16any : end - start;
      const int nkc = H16 ? n_keys << 9 : n_keys;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
      if ((H16 ? (old + mine) >> 9 : old + mine) == n_keys) {
        if (H16) S.flag = (old + mine) & 511;
        p.ws_cnt[((ep & 1) ? WS_ARRIVE_A : WS_ARRIVE_B) + bp] = 0;
        p.ws_cnt[WS_EPOCH + bp] = ep + 1;
      } else {
        int v;
        SPIN_T0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
          if (v >= nkc) break;
          SPIN_CHECK;
          __nanosleep(64);
        }
        if (H16) S.flag = v & 511;
      }
    }
    csync<WS, NT>();
    const int r_lo = split_idx * R, r_hi = min(L * 16, r_lo + R);
    const int part = tid & 7;
    bool g15 = false;
    for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
      const int rr = rbase + (tid >> 3);
      const bool act = rr < r_hi;
      const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
      const uint4 graw = GZ && rbase == r_lo ? graw_first : act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                             : make_uint4(0, 0, 0, 0);
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      float* const row_acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      if (GZ && p.nc == 1) {
        if (act) {
          const float4 xa = __ldcg(reinterpret_cast<const float4*>(row_acc)), xb = __ldcg(reinterpret_cast<const float4*>(row_acc) + 1);
          const float lc = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
          y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
          y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
          lsum += lc;
        }
      } else {
        sum_copies<L, BFR1>(p, bp, j, hh, part, act, y, lsum);
      }
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = (lsum > 0.f ? y[e] * inv : 0.f);     ss += y[e] * y[e]; }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      g15 |= act && g15h_bad(lsum, ss);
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
      if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
      if (GZ && act && p.nc == 1) {
        *reinterpret_cast<float4*>(row_acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(row_acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
      }
    }
    if (g15 || (H16 && S.flag != 0)) {
#pragma unroll 1
      for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
        const int rr = rbase + (tid >> 3);
        if (rr < r_hi) g15h_out<L, 8>(p, b, pair, rr >> 4, rr & 15, part * 8, vscale);
      }
    }
  } else {
  if (tid == 0) {
    const int mine = end - start;
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
    S.flag = (old + mine == n_keys);
  }
  csync<WS, NT>();
  if (S.flag) {
  if (p.nc == 1) {
    fin_nc1<L, NT, BFR1>(p, b, pair, bp, vscale, 0);
  } else
  {
    const int part = tid & 7;
    bool g15 = false;
    for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
      const int j = rr >> 4, hh = rr & 15;
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      const uint4 graw = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
      sum_copies<L, BFR1>(p, bp, j, hh, part, true, y, lsum);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = (lsum > 0.f ? y[e] * inv : 0.f);     ss += y[e] * y[e]; }
      ss = oct_sum(ss);
      g15 |= g15h_bad(lsum, ss);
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
      *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
    if (g15) {
#pragma unroll 1
      for (int rr = tid >> 3; rr < L * 16; rr += NT / 8)
        g15h_out<L, 8>(p, b, pair, rr >> 4, rr & 15, part * 8, vscale);
    }
  }
  if (tid == 0) p.ws_cnt[bp] = 0;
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
  csync<WS, NT>();
  if (tid == 0) {
    cp_wait<0>();
    const int ep = *reinterpret_cast<const volatile int*>(sense_s);
    int* ac = p.ws_cnt + WS_FLAT_ARRIVE + (ep & 1);
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
    if (old + 1 == G) {
      p.ws_cnt[WS_FLAT_ARRIVE + ((ep & 1) ^ 1)] = 0;
      p.ws_cnt[WS_FLAT_EPOCH] = ep + 1;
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
  }
  csync<WS, NT>();
  const int pairs = p.Hkv >> 1;
  const int rows = p.B * pairs * L * 16;
  const int R = fdiv_i(rows + G - 1, G);
  const int r_lo = c * R, r_hi = min(rows, r_lo + R);
  const float vscale = __ldg(p.v_scale);
  const int part = tid & 7;
  bool g15 = false;
  for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
    const int r = rbase + (tid >> 3);
    const bool act = r < r_hi;
    const int bp = act ? r / (L * 16) : 0, rr = act ? r % (L * 16) : 0;
    const int j = rr >> 4, hh = rr & 15;
    const int b = (pairs == 1) ? bp : fdiv_i(bp, pairs), pair = bp - b * pairs;
    const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                           : make_uint4(0, 0, 0, 0);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
    const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { y[e] = (lsum > 0.f ? y[e] * inv : 0.f);     ss += y[e] * y[e]; }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    g15 |= act && g15h_bad(lsum, ss);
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
    if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
  }
  if (g15) {
#pragma unroll 1
    for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
      const int r = rbase + (tid >> 3);
      if (r < r_hi) {
        const int bp = r / (L * 16), rr = r % (L * 16);
        const int b = (pairs == 1) ? bp : fdiv_i(bp, pairs), pair = bp - b * pairs;
        g15h_out<L, 8>(p, b, pair, rr >> 4, rr & 15, part * 8, vscale);
      }
    }
  }
}
template <int L, bool FLAT, int MODE, int EX>
__device__ __forceinline__ void attn_body(const Params& p) {
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int pair = EX ? 0 : (int)blockIdx.z;
  if (!FLAT) {
    const int split = blockIdx.x, b = EX ? 0 : (int)blockIdx.y;
    const int seq = __ldg(p.seq_lens + b);
    {
    const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
    const int n_keys = seq + L - lo;
    const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
    const int chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
    int start = lo + split * chunk;
    int end = min(seq + L, start + chunk);
    if (start >= end) return;
    segment<L, FLAT, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, copy_of(split, p.nc),
                                  chunk, 0, seq);
    return;
    }
  }
  if constexpr (FLAT && (L == 8)) {
    if (p.coop && threadIdx.x == 0) {
      cp_async4(smem_u32(&S.sense), p.ws_cnt + WS_FLAT_EPOCH);
      cp_commit();
    }
  }
  int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
  unsigned w0_smid = 0;
  int w0_rank = 0;
  constexpr bool fpart = L == 1;
  if constexpr (L == 1 && Cfg<L, FLAT>::WS) {
    if (threadIdx.x == 32) {
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], Cfg<L, FLAT>::NT);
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
        const int SEGKF = (L == 8) ? 600 : ((FLAT && p.B == 16) ? 500 : 400);
        const int64_t Tg = (int64_t)S.cum[p.B] + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
        int csg = (int)((int64_t)blockIdx.x * Tg / gridDim.x), ceg = (int)((int64_t)(blockIdx.x + 1) * Tg / gridDim.x);
        if (SEGKF > 0) {
          auto vmapg = [&](int v) -> int {
            int lo_b = 0, hi_b = p.B - 1;
            while (lo_b < hi_b) {
              const int mid = (lo_b + hi_b + 1) >> 1;
              if (S.cum[mid] + mid * SEGKF <= v) lo_b = mid; else hi_b = mid - 1;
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
      const int SEGKF = (L == 8) ? 600 : ((FLAT && p.B == 16) ? 500 : 400);
      const int excl = incl_l - n_l;
      const int64_t Tf = (int64_t)__shfl_sync(FULL, incl_l, 31) + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
      const int cf = blockIdx.x, Gf = EX == 3 ? 264 : (int)gridDim.x;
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
      if (mi != 0u && csf < cef) {
        const int b0 = __ffs(mi) - 1;
        const int seqb = __shfl_sync(FULL, seq_l, b0), exb = __shfl_sync(FULL, excl, b0), inb = __shfl_sync(FULL, incl_l, b0);
        const int lob = p.window ? max(0, seqb + 1 - p.window) : 0;
        const int s0 = max(csf, exb) - exb + lob, s1 = min(cef, inb) - exb + lob;
        const int cend = min(min(s1, seqb), s0 + Cfg<L, FLAT>::STAGES * TILE);
        if (cend > s0) {
          const long long e0 = (long long)b0 * p.max_pages + (s0 >> p.lp);
          const long long e1 = (long long)b0 * p.max_pages + ((cend - 1) >> p.lp);
          const long long l0 = e0 >> 5, l1 = e1 >> 5;
          if (l0 + lane_f <= l1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((l0 + lane_f) << 5)));
        }
      }
    }
  }
  __syncthreads();
  const int64_t T0 = S.cum[p.B];
  const int SEGK = (L == 8) ? 600 : ((FLAT && p.B == 16) ? 500 : 400);
  const int64_t T = T0 + (int64_t)(p.B - 1) * SEGK;
  const int c = blockIdx.x, G = gridDim.x;
  const int cpart = c;
  int cs, ce;
  if constexpr (fpart) {
    cs = S.fcs;
    ce = S.fce;
  } else {
    cs = (int)((int64_t)cpart * T / G);
    ce = (int)((int64_t)(cpart + 1) * T / G);
  }
  int vc = c;
  if (!fpart) {
    auto vmap = [&](int v) -> int {
      int lo_b = 0, hi_b = p.B - 1;
      while (lo_b < hi_b) {
        const int mid = (lo_b + hi_b + 1) >> 1;
        if (S.cum[mid] + mid * SEGK <= v) lo_b = mid; else hi_b = mid - 1;
      }
      return min(v - lo_b * SEGK, S.cum[lo_b + 1]);
    };
    cs = vmap(cs);
    ce = vmap(ce);
  }
  if (cs >= ce) {
    if constexpr (L == 8) {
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
      if (s0 < s1) {
        segment<L, FLAT, R, MODE>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, copy_of(vc, p.nc), 0,
                            0, 0,
                            L == 1 && Cfg<L, FLAT>::WS && k == 0);
        tb += (s1 - s0 + TILE - 1) / TILE;
      }
    }
  };
  if constexpr (Cfg<L, FLAT>::WS) {
    if (threadIdx.x >= Cfg<L, FLAT>::NT) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
      run_segments(std::integral_constant<int, 1>());
    } else {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
      run_segments(std::integral_constant<int, 2>());
      if constexpr (L == 8) {
        if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
      }
    }
  } else {
    run_segments(std::integral_constant<int, 0>());
    if constexpr (FLAT && (L == 8)) {
      if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
    }
  }
}
template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
  attn_body<L, FLAT, MODE, 0>(p);
}
template <int L, int MODE>
__global__ void __launch_bounds__(Cfg<L, false>::NTX, Cfg<L, false>::MINB) attn_kernel_ex2(const __grid_constant__ Params p_in) {
  static_assert((MODE & 16) == 0 && (MODE & 127) == 11, "ex2: split = blockIdx.x, one request (b = 0)");
  Params p = p_in;
  p.Hq = 16; p.Hkv = 2; p.P = 1; p.flat = 0; p.lp = 0; p.lrb = 7; p.row_bytes = 128;
  p.off32 = 1;
  if constexpr (L == 1 && MODE == 8331) { p.B = 1; p.window = 0; p.nc = 8; p.n_splits = 252; p.coop = 0; p.ns_magic = 17043522u; }
  attn_body<L, false, MODE, 2>(p);
}
template <int L, int MODE>
__global__ void __launch_bounds__(Cfg<L, false>::NTX, Cfg<L, false>::MINB) attn_kernel_ex(const __grid_constant__ Params p_in) {
  static_assert((MODE & 16) == 0, "ex: split = blockIdx.x");
  Params p = p_in;
  p.B = 1; p.Hq = 16; p.Hkv = 2; p.P = 1; p.window = 2048; p.flat = 0; p.nc = 1;
  p.lp = 0; p.lrb = 7; p.row_bytes = 128; p.off32 = 1;
  p.n_splits = (L == 1) ? 32 : 33;
  p.coop = (L == 1) ? 0 : 1;
  p.ns_magic = (L == 1) ? 134217728u : 130150525u;
  attn_body<L, false, MODE, 1>(p);
}
template <int B>
__global__ void __launch_bounds__(Cfg<1, true>::NTX, Cfg<1, true>::MINB) attn_kernel_ex3(const __grid_constant__ Params p_in) {
  Params p = p_in;
  p.B = B; p.Hq = 16; p.Hkv = 2; p.P = 1; p.window = 0; p.flat = 1; p.nc = 1; p.lp = 0; p.lrb = 7;
  p.row_bytes = 128; p.n_splits = 264; p.coop = 0;
  attn_body<1, true, 64, 3>(p);
}
}
static int g_d1v1_sel = 0;
template <int L>
static void launch(const Params& p0, dim3 grid, cudaStream_t stream, bool pdl) {
  Params p = p0;
  static bool init = false;
  const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
  const int sm = p.flat ? sm_f : sm_n;
  static int occ_c = 0, nsm = 0;
  static int occ_c1 = 0, occ_sp = 0, occ_sp1 = 0;
  static int occ_d1v1 = 0;
  typedef void (*KernFn)(const Params);
  if (!init) {
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  }
  Params q = p;
  KernFn kern;
  if constexpr (L == 1) {
    if (!init) {
      for (KernFn k : {attn_kernel<1, false, 5>, attn_kernel<1, false, 9>, attn_kernel<1, false, 13>})
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaFuncSetAttribute(attn_kernel_ex3<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
      cudaFuncSetAttribute(attn_kernel_ex3<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
      cudaFuncSetAttribute(attn_kernel_ex<1, 141>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaFuncSetAttribute(attn_kernel<1, false, 129>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaFuncSetAttribute(attn_kernel<1, false, 1153>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaFuncSetAttribute(attn_kernel_ex2<1, 8331>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_d1v1, attn_kernel_ex2<1, 8331>, Cfg<L, false>::NTX, sm_n);
    }
    kern = p.B == 16 ? attn_kernel_ex3<16> : attn_kernel_ex3<32>;
    if (!p.flat) {
      const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                      : (long long)p.max_pages * p.P;
      const bool one = (long long)p.n_splits * 64 >= kmax;
      if (p.B == 1 && p.P == 1 && p.max_pages >= L && (int)grid.y == 1) kern = one ? attn_kernel<1, false, 13> : attn_kernel<1, false, 9>;
      else kern = one ? attn_kernel<1, false, 5> : p.B == 32 ? attn_kernel<1, false, 1153> : attn_kernel<1, false, 129>;
    }
  } else {
    static const KernFn kn[4] = {0, attn_kernel<L, false, 1>, 0, attn_kernel<L, false, 3>};
    static const KernFn kn1[4] = {0, attn_kernel<L, false, 5>, 0, attn_kernel<L, false, 7>};
    static const KernFn ksp[4] = {0, attn_kernel<L, false, 9>, 0, attn_kernel<L, false, 11>};
    static const KernFn ksp1[4] = {0, attn_kernel<L, false, 13>, 0, attn_kernel<L, false, 15>};
    if (!init) {
      for (int m = 1; m < 4; m += 2) {
        cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
        cudaFuncSetAttribute(kn1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
        cudaFuncSetAttribute(ksp[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
        cudaFuncSetAttribute(ksp1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      }
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, kn[3], Cfg<L, false>::NTX, sm_n);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, kn1[3], Cfg<L, false>::NTX, sm_n);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp, ksp[3], Cfg<L, false>::NTX, sm_n);
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1, ksp1[3], Cfg<L, false>::NTX, sm_n);
    }
    if (q.coop && (long long)grid.x * grid.y * grid.z > (long long)occ_c * nsm) q.coop = 0;
    kern = kn[q.coop ? 3 : 1];
    if (!p.flat) {
      const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                      : (long long)p.max_pages * p.P;
      if ((long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
    }
    if (!p.flat && p.B == 1 && p.P == 1 && p.max_pages >= L && (int)grid.y == 1) {
      const bool one = kern != kn[q.coop ? 3 : 1];
      kern = one ? ksp1[q.coop ? 3 : 1] : ksp[q.coop ? 3 : 1];
    }
    if (q.coop && !p.flat) {
      int occ_k = occ_c;
      KernFn plain = kn[1];
      if (kern == kn1[3]) { occ_k = occ_c1; plain = kn1[1]; }
      if (kern == ksp[3]) { occ_k = occ_sp; plain = ksp[1]; }
      if (kern == ksp1[3]) { occ_k = occ_sp1; plain = ksp1[1]; }
      if ((long long)grid.x * grid.y * grid.z > (long long)occ_k * nsm) {
        q.coop = 0;
        kern = plain;
      }
    }
  }
  init = true;
  if (g_d1v1_sel) {
    const bool shape = !p.flat && p.B == 1 && p.Hq == 16 && p.Hkv == 2 && p.P == 1 && p.window == 2048 &&
                       p.nc == 1 && p.lp == 0 && p.lrb == 7 && p.row_bytes == 128 &&
                       p.off32 == 1 && grid.y == 1 && grid.z == 1;
    if constexpr (L == 1) {
      if (shape && kern == attn_kernel<1, false, 13> && q.coop == 0 && p.n_splits == 32 && p.ns_magic == 134217728u) {
        kern = attn_kernel_ex<1, 141>;
      }
    }
  }
  if (g_d1v1_sel) {
    const bool sh2 = !p.flat && p.Hq == 16 && p.Hkv == 2 && p.P == 1 && p.lp == 0 &&
                     p.lrb == 7 && p.row_bytes == 128 && p.off32 == 1 && grid.z == 1 &&
                     grid.x == (unsigned)p.n_splits && grid.y == (unsigned)p.B && p.n_splits >= 2 &&
                     p.ns_magic == (unsigned)(((1ull << 32) + (uint64_t)p.n_splits - 1) / (uint64_t)p.n_splits);
    KernFn ex = nullptr;
    if (sh2) {
      if constexpr (L == 1) {
      if (kern == attn_kernel<1, false, 9> && q.coop == 0 && p.B == 1 && p.window == 0 && p.nc == 8 && p.n_splits == 252) ex = attn_kernel_ex2<1, 8331>;
      }
    }
    if (ex && (long long)grid.x * grid.y * grid.z <= (long long)occ_d1v1 * nsm) {
      kern = ex;
    }
  }
  if (pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, 1, 1);
    cfg.dynamicSmemBytes = sm;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kern, q);
  } else {
    kern<<<grid, p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, sm, stream>>>(q);
  }
}
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2, int64_t flags) {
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
  p.B = (int)B; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.P = (int)P;
  p.lp = 0;
  while ((1 << p.lp) < P) ++p.lp;
  p.max_pages = (int)page_table.size(1);
  p.window = (int)window; p.rope = (int)rope; p.n_splits = (int)n_splits; p.flat = (int)flat; p.nc = (int)nc;
  p.ns_magic = (n_splits >= 2 && n_splits <= 1024) ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
  p.ld_qkv = (int)qkv.size(-1);
  p.row_bytes = (int)(Hkv * 64);
  p.lrb = 0;
  while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
  p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;
  p.scale_log2 = (float)scale_log2;
  dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  p.coop = (int)((flags >> 1) & 1);
  p.opw = (int)((flags >> 28) & 1);
  g_d1v1_sel = (int)((flags >> 24) & 1);
  const bool pdl = ((flags >> 16) & 1);
  if (L == 1) launch<1>(p, grid, stream, pdl);
  else launch<8>(p, grid, stream, pdl);
}
""")),
    "dense_t128_unpooler": expand_wgmma_operands(r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
struct alignas(64) RqTmap { unsigned long long v[16]; };
constexpr int UNP_FL = 110108835;
struct RqP {
  const uint8_t* W;
  const uint32_t* esc2;
  __nv_bfloat16* out;
  int m, N, K, KC, NB;
  uint32_t Tb;
};
__device__ __forceinline__ void rq_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nRQ_W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra RQ_W_%=;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void rq_arrive_r(uint32_t b) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void rq_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void rq_wait_cl(uint32_t b) {
  uint32_t ok = 0;
  for (int it = 0; it < (1 << 24) && !ok; it++)
    asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(b) : "memory");
  if (!ok) asm volatile("trap;");
}
__device__ __forceinline__ void rq_expect(uint32_t b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void rq_bulkh(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void rq_tileh(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
               :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint4 rq_lds(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ uint32_t rq_prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ void rq_adv(uint4& E, uint32_t& hs, const uint32_t* esc2) {
  E.x = E.y; E.y = E.z; E.z = E.w; E.w = ~0u;
  if ((E.x >> 30) == 2u) E = __ldg(reinterpret_cast<const uint4*>(esc2) + (E.x & 0x3FFFFFFFu));
  hs = E.x >> 17;
}
__device__ __forceinline__ void rq_hi8_d(uint32_t C, uint32_t Tb, uint32_t* H) {
  const uint32_t Y = C & 0x78787878u;
  H[0] = C - Y + Tb; H[1] = __funnelshift_r(Y, Y, 4) + Tb;
}
__device__ __forceinline__ void rq_hi8(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* H) {
  rq_hi8_d(q2.x, Tb, H); rq_hi8_d(q2.y, Tb, H + 2); rq_hi8_d(q2.z, Tb, H + 4); rq_hi8_d(q2.w, Tb, H + 6);
}
__device__ __forceinline__ void rq_prmtA(const uint4& q0, const uint4& q1, const uint32_t* H, uint32_t* A) {
  A[0] = rq_prmt(q0.x, H[0], 0x5140); A[1] = rq_prmt(q0.x, H[0], 0x7362);
  A[2] = rq_prmt(q0.y, H[1], 0x5140); A[3] = rq_prmt(q0.y, H[1], 0x7362);
  A[4] = rq_prmt(q0.z, H[2], 0x5140); A[5] = rq_prmt(q0.z, H[2], 0x7362);
  A[6] = rq_prmt(q0.w, H[3], 0x5140); A[7] = rq_prmt(q0.w, H[3], 0x7362);
  A[8] = rq_prmt(q1.x, H[4], 0x5140); A[9] = rq_prmt(q1.x, H[4], 0x7362);
  A[10] = rq_prmt(q1.y, H[5], 0x5140); A[11] = rq_prmt(q1.y, H[5], 0x7362);
  A[12] = rq_prmt(q1.z, H[6], 0x5140); A[13] = rq_prmt(q1.z, H[6], 0x7362);
  A[14] = rq_prmt(q1.w, H[7], 0x5140); A[15] = rq_prmt(q1.w, H[7], 0x7362);
}
__device__ __forceinline__ void rq_xor8(uint32_t* H, uint32_t nx) {
  const uint32_t r = (nx >> 8) & 15u;
  const uint32_t xr = (nx & 0x7fu) << (16 * (r & 1u) + 8 * ((nx >> 7) & 1u));
  const uint32_t ri = r >> 1;
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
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
__device__ __forceinline__ void rq_fixp8(uint32_t* H, int seq, uint4& E, uint32_t& hs, const uint32_t* esc2) {
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor8(H, E.x); rq_adv(E, hs, esc2); }
  }
}
__device__ __forceinline__ uint64_t rq_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
template <int ND> __device__ __forceinline__ void rq_facc(float (&D)[ND]) {
#pragma unroll
  for (int i = 0; i < ND; i++) asm volatile("" : "+f"(D[i]) :: "memory");
}
__device__ __forceinline__ void rq_fa(uint32_t (&A)[16]) {
#pragma unroll
  for (int i = 0; i < 16; i++) asm volatile("" : "+r"(A[i]) :: "memory");
}
__device__ __forceinline__ uint32_t rq_pk(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
template <int NT> __device__ __forceinline__ void rq_wgmma(float (&D)[NT / 2], const uint32_t* a, uint64_t desc, int scd);
template <> __device__ __forceinline__ void rq_wgmma<128>(float (&D)[64], const uint32_t* a, uint64_t desc, int scd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, ..., %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
    : "+f"(D[0]), ..., "+f"(D[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));
}
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>
struct RqC {
  static constexpr int XB = NT * 128, WB = 12288, ND = NT / 2;
  static constexpr int XBS = MS * XB, WBS = MS * WB;
  static constexpr int SMEM = 1024 + ST * (XBS + WBS) + 24 * ST + 16;
  static constexpr int SMEMC = SMEM + 1024 + 256 * (NT / 4) * 4 + 16;
};
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>
__global__ void __launch_bounds__(384, 1) rq(const RqP p, const __grid_constant__ RqTmap tx, const __grid_constant__ RqTmap to) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using C = RqC<NT, ST, GS, PRB, WM, INS, FL, MS>;
  constexpr int XB = C::XB, WB = C::WB, ND = C::ND, XBS = C::XBS, WBS = C::WBS;
  static_assert(NT == 128 && ST == 5 && GS == 1 && PRB == 0 && WM == 0 && INS == 0 && FL == UNP_FL && MS == 1,
                "unsupported rq configuration");
  constexpr int NW = 8, PW = 8;
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t xring = sbase, wring = sbase + ST * XBS, bars = wring + ST * WBS;
  const uint32_t full = bars, wempty = bars + 8 * ST, xempty = bars + 16 * ST, zflag = bars + 24 * ST;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = (int)blockIdx.x, ks = blockIdx.y, KS = gridDim.y;
  const int cb = nb * 128;
  const int s0 = (int)((long long)ks * p.KC / KS), KCS = (int)((long long)(ks + 1) * p.KC / KS) - s0;
  constexpr int CKS = 2, KD = ND / CKS, RH = 2;
  const uint32_t rbar = zflag + 8;
  uint4 E4 = make_uint4(~0u, ~0u, ~0u, ~0u);
  if (warp < NW)
    E4 = *(const uint4*)(p.esc2 + (size_t)(((ks * p.NB + nb) * 8 + (warp & 7)) * 32 + lane) * 4);
  uint32_t hs = E4.x >> 17;
  if (tid == PW * 32) {
    for (int i = 0; i < ST; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full + 8 * i), "r"(2));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"(NW * 32));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xempty + 8 * i), "r"(NW));
    }
#pragma unroll
    for (int h = 0; h < RH; h++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(rbar + 8 * h));
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(rbar + 8 * h), "r"((uint32_t)((CKS - 1) * NW * 32 * KD * 4 / RH)) : "memory");
    }
    asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    const uint8_t* src = p.W + ((size_t)nb * p.KC + s0) * 12288;
    uint64_t pw = 0, px = 0;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pw));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(px));
    for (int s = 0; s < MS * ST && s < KCS; s += MS) {
      const int n = (KCS - s < MS) ? KCS - s : MS, slot = (s / MS) % ST;
      rq_expect(full + 8 * slot, n * WB);
      rq_expect(full + 8 * slot, n * XB);
      rq_bulkh(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot, pw);
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int s = 0; s < MS * ST && s < KCS; s += MS) {
      const int n = (KCS - s < MS) ? KCS - s : MS, slot = (s / MS) % ST;
      for (int j = 0; j < n; j++) rq_tileh(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot, px);
    }
  }
  if (tid == (PW + 2) * 32) asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&tx) : "memory");
  __syncthreads();
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  if (warp >= PW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == PW && lane == 0) {
      const uint8_t* src = p.W + ((size_t)nb * p.KC + s0) * 12288;
      uint64_t pol = 0;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
      const int se = KCS < MS * ST ? KCS : MS * ST;
      int slot = 0, r = 1;
      for (int s = se; s < KCS; s += MS) {
        const int n = (KCS - s < MS) ? KCS - s : MS;
        if (s >= MS * ST) rq_wait(wempty + 8 * slot, (r & 1) ^ 1);
        rq_expect(full + 8 * slot, n * WB);
        rq_bulkh(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot, pol);
        if (++slot == ST) { slot = 0; r++; }
      }
    } else if (warp == PW + 1 && lane == 0) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      uint64_t pol = 0;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
      const int se = KCS < MS * ST ? KCS : MS * ST;
      int slot = 0, r = 1;
      for (int s = se; s < KCS; s += MS) {
        const int n = (KCS - s < MS) ? KCS - s : MS;
        if (s >= MS * ST) rq_wait(xempty + 8 * slot, (r & 1) ^ 1);
        rq_expect(full + 8 * slot, n * XB);
        for (int j = 0; j < n; j++) rq_tileh(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot, pol);
        if (++slot == ST) { slot = 0; r++; }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int g = warp >> 2, w = warp & 3;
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
  const int NGF = KCS / GS, NGT = (KCS + GS - 1) / GS;
  auto ldr = [&](int s, int slot, int fph) {
    if (s < KCS) {
      rq_wait(full + 8 * slot, fph);
      const uint32_t a = wl + slot * WBS;
      Q[0][0] = rq_lds(a); Q[0][1] = rq_lds(a + 512); Q[0][2] = rq_lds(a + 1024);
    }
  };
  auto wrel = [&](int s, int slot) {
#pragma unroll
    for (int j = 0; j < 1; j++) if (s + j < KCS) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      rq_arrive(wempty + 8 * slot);
    }
  };
  auto xrel = [&](int s, int slot) {
    __syncwarp();
    if (lane == 0) {
#pragma unroll
      for (int j = 0; j < 1; j++) if (s + j < KCS) rq_arrive_r(xempty + 8 * slot);
    }
  };
  auto dec = [&](int s, uint32_t (&A)[GS][16]) {
    uint32_t H[8];
    rq_hi8(Q[0][0], Q[0][1], Q[0][2], Tb, H);
    rq_fixp8(H, s, E4, hs, p.esc2);
    rq_prmtA(Q[0][0], Q[0][1], H, A[0]);
  };
  auto mma = [&](int s, uint32_t (&A)[GS][16], int slot) {
    rq_facc<ND>(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    const uint64_t d = xd0 + (uint64_t)((slot * XBS) >> 4);
#pragma unroll
    for (int q = 0; q < 4; q++) rq_wgmma<NT>(D, A[0] + 4 * q, d + 2 * q, (s | q) != 0);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    rq_facc<ND>(D);
  };
  auto fa = [&](uint32_t (&A)[GS][16]) {
#pragma unroll
    for (int j = 0; j < GS; j++) rq_fa(A[j]);
  };
  int xp = 0, sl = 0, ph = 0;
  auto round = [&](int s, uint32_t (&A)[GS][16], uint32_t (&Ap)[GS][16]) {
    dec(s, A);
    mma(s, A, sl);
    wrel(s, sl);
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    fa(Ap);
    if (s > 0) {
      xrel(s - 1, xp);
      xp = xp + 1 == ST ? 0 : xp + 1;
    }
    const int nsl = sl + 1 == ST ? 0 : sl + 1, nph = ph ^ (nsl == 0);
    if (s + 1 < NGT) ldr(s + 1, nsl, nph);
    sl = nsl;
    ph = nph;
  };
  ldr(0, 0, 0);
  round(0, A0, A1);
  int G = 1;
#pragma unroll 1
  for (; G + 1 < NGF; G += 2) { round(G, A1, A0); round(G + 1, A0, A1); }
  if (G < NGF) round(G, A1, A0);
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  rq_facc<ND>(D);
  fa(A0); fa(A1);
  xrel(NGT - 1, (NGT - 1) % ST);
  const uint32_t slab = (rbar + 8 * RH + 1023u) & ~1023u, mt = (uint32_t)(g * 128 + w * 32 + lane);
  uint32_t me;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(me));
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
#pragma unroll
  for (int q = 0; q < CKS; q++) {
    if (q == (int)me) continue;
    uint32_t ra, rb;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(ra) : "r"(slab + mt * 16), "r"(q));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rb) : "r"(rbar), "r"(q));
#pragma unroll
    for (int v = 0; v < KD / 4; v++)
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                   :: "r"(ra + v * 256 * 16), "f"(D[q * KD + 4 * v]), "f"(D[q * KD + 4 * v + 1]), "f"(D[q * KD + 4 * v + 2]),
                      "f"(D[q * KD + 4 * v + 3]), "r"(rb + 8 * (v / (KD / 4 / RH))) : "memory");
  }
  float S[KD];
  auto sumv = [&](int v) {
    float4 t;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(t.x), "=f"(t.y), "=f"(t.z), "=f"(t.w) : "r"(slab + (v * 256 + mt) * 16) : "memory");
    S[4 * v] = (me ? D[KD + 4 * v] : D[4 * v]) + t.x;
    S[4 * v + 1] = (me ? D[KD + 4 * v + 1] : D[4 * v + 1]) + t.y;
    S[4 * v + 2] = (me ? D[KD + 4 * v + 2] : D[4 * v + 2]) + t.z;
    S[4 * v + 3] = (me ? D[KD + 4 * v + 3] : D[4 * v + 3]) + t.w;
  };
  const uint32_t stg = xring + g * XB;
  const int j8 = lane >> 3, rr = lane & 7;
  auto stm = [&](int pq) {
    const int pp = (int)me * (KD / 8) + pq, i = 2 * pp + (j8 >> 1), ch = 2 * w + (j8 & 1), tok = 8 * i + rr;
    const uint32_t a = stg + tok * 128 + ((ch ^ rr) << 4);
    const uint32_t r0 = rq_pk(S[8 * pq], S[8 * pq + 1]), r1 = rq_pk(S[8 * pq + 2], S[8 * pq + 3]);
    const uint32_t r2 = rq_pk(S[8 * pq + 4], S[8 * pq + 5]), r3 = rq_pk(S[8 * pq + 6], S[8 * pq + 7]);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
  };
  asm volatile("bar.sync 1, %0;\n" :: "r"(NW * 32) : "memory");
#pragma unroll
  for (int h = 0; h < RH; h++) {
    rq_wait_cl(rbar + 8 * h);
#pragma unroll
    for (int v = h * (KD / 4 / RH); v < (h + 1) * (KD / 4 / RH); v++) sumv(v);
#pragma unroll
    for (int pq = h * (KD / 8 / RH); pq < (h + 1) * (KD / 8 / RH); pq++) stm(pq);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
  if (w == 0 && lane == 0) {
    const int t0 = (int)me * (NT / CKS);
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                 :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(t0), "r"(stg + t0 * 128) : "memory");
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  }
#endif
}
typedef CUresult (*RqEnc)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                          const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                          CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static_assert(sizeof(CUtensorMap) == sizeof(RqTmap), "CUtensorMap size");
static int rq_map(RqTmap* tm, const void* ptr, int64_t inner, int64_t outer, int box_outer) {
  static RqEnc enc = nullptr;
  if (!enc) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess || !fn) { cudaGetLastError(); return -20; }
    enc = (RqEnc)fn;
  }
  if (((uintptr_t)ptr) % 16 || (inner * 2) % 16 || box_outer < 1 || box_outer > 256) return -21;
  cuuint64_t dims[2] = {(cuuint64_t)inner, (cuuint64_t)outer};
  cuuint64_t strides[1] = {(cuuint64_t)inner * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_outer};
  cuuint32_t estr[2] = {1, 1};
  return enc((CUtensorMap*)tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : -22;
}
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>
static int rq_go_cl(RqP& p, const RqTmap& tx, torch::Tensor out, int KS) {
  using C = RqC<NT, ST, GS, PRB, WM, INS, FL, MS>;
  auto k = rq<NT, ST, GS, PRB, WM, INS, FL, MS>;
  RqTmap to;
  rq_map(&to, out.data_ptr(), p.N, p.m, NT / KS);
  static bool once = false;
  if (!once) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEMC);
    once = true;
  }
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = KS; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.NB, KS); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = C::SMEMC;
  cfg.stream = at::cuda::getCurrentCUDAStream(); cfg.attrs = at; cfg.numAttrs = 2;
  cudaLaunchKernelEx(&cfg, k, p, tx, to);
  return 0;
}
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>
static int rq_go(RqP& p, torch::Tensor x, torch::Tensor out, int KS) {
  RqTmap tx;
  rq_map(&tx, x.data_ptr(), p.K, p.m, NT);
  return rq_go_cl<NT, ST, GS, PRB, WM, INS, FL, MS>(p, tx, out, KS);
}
int64_t rqrun(int64_t v, torch::Tensor W, torch::Tensor x, torch::Tensor out, torch::Tensor esc2, int64_t KS, int64_t Tb) {
  RqP p = {};
  p.W = (const uint8_t*)W.data_ptr();
  p.esc2 = (const uint32_t*)esc2.data_ptr();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.m = (int)x.size(0); p.K = (int)x.size(1); p.N = (int)out.size(1); p.KC = (int)W.size(1); p.NB = (int)W.size(0);
  p.Tb = (uint32_t)(Tb & 0xffffffff);
  switch (v) {
    case 1: return rq_go<128, 5, 1, 0, 0, 0, UNP_FL, 1>(p, x, out, (int)KS);
  }
  return -2;
}
"""),
    "dense_port": r"""#include <torch/extension.h>
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cstring>
#include <stdint.h>
#include <type_traits>
static void dp_launch_attrs(cudaLaunchConfig_t& cfg, cudaLaunchAttribute* attr, bool pdl) {
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = pdl;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cfg.stream = at::cuda::getCurrentCUDAStream();
}
namespace dp_xa {
__device__ __forceinline__ void mma(float c[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                    unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
enum : int { CW = 4, NESC = 2 };
constexpr int xa_px(int RT) { return (RT == 4) ? 1 : 0; }
__device__ __forceinline__ void mbar_init(unsigned b, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(c) : "memory"); }
__device__ __forceinline__ void mbar_arrive(unsigned b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory"); }
__device__ __forceinline__ void mbar_expect(unsigned b, unsigned n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W;\n}" ::"r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ unsigned prmt(unsigned a, unsigned b, unsigned s) {
  unsigned d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
__device__ __forceinline__ uint32_t fix(uint32_t v) {
  uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(v), "r"(0x87FF87FFu), "r"(0x38003800u)); return r;
}
__device__ __forceinline__ void ldsm4(uint32_t* a, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void decode_chunk(const uint4* wp, int ch, int lane, uint32_t (&b)[4][4]) {
  uint32_t u[12];
#pragma unroll
  for (int v = 0; v < 3; ++v) {
    const uint4 q = wp[(ch * 3 + v) * 32 + lane];
    u[4 * v] = q.x; u[4 * v + 1] = q.y; u[4 * v + 2] = q.z; u[4 * v + 3] = q.w;
  }
#pragma unroll
  for (int ql = 0; ql < 4; ++ql) {
    const uint32_t La = u[3 * ql], Lb = u[3 * ql + 1], Nq = u[3 * ql + 2], rot = (Nq >> 4) | (Nq << 28);
    b[ql][0] = fix(prmt(La, Nq, 0x5140)); b[ql][1] = fix(prmt(La, Nq, 0x7362));
    b[ql][2] = fix(prmt(Lb, rot, 0x5140)); b[ql][3] = fix(prmt(Lb, rot, 0x7362));
  }
}
template <int KC, int ST, int WB, int XB, int XBOX, int XE = XB, bool XL = false, int PART = 3>
__device__ __forceinline__ void issue(const CUtensorMap* tx, const uint4* Wc, uint32_t bar0, uint32_t base, int i, int NCTA, uint64_t pol, uint64_t polx = 0) {
  const int s = i % ST;
  const uint32_t full = bar0 + 8 * s, dst = base + s * (XB + WB);
  if constexpr ((PART & 1) != 0) {
  mbar_expect(full, XE + WB);
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(dst + XB), "l"(Wc + (size_t)i * NCTA * (WB / 16)), "r"(WB), "r"(full), "l"(pol) : "memory");
  }
#pragma unroll
  for (int b = 0; b < ((PART & 2) != 0 ? KC / 64 : 0); ++b) {
    if constexpr (XL)
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
                   ::"r"(dst + b * XBOX), "l"(tx), "r"(i * KC + b * 64), "r"(0), "r"(full), "l"(polx) : "memory");
    else
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   ::"r"(dst + b * XBOX), "l"(tx), "r"(i * KC + b * 64), "r"(0), "r"(full) : "memory");
  }
}
template <int KC, int ST, int WB, int XB, int XBOX, int XE = XB, bool XL = false, int KS = 1, int PART = 3>
__device__ __forceinline__ void issue_kp(const CUtensorMap* tx, const uint4* Wc, uint32_t bar0, uint32_t base, int i, int NCTA, uint64_t pol, uint64_t polx = 0) {
  if constexpr (KS == 1) { issue<KC, ST, WB, XB, XBOX, XE, XL, PART>(tx, Wc, bar0, base, i, NCTA, pol, polx); return; }
  const int s = i % ST;
  const uint32_t dst = base + s * (XB + WB);
  constexpr int WBW = WB / CW, NB = KC / 64 / KS;
#pragma unroll
  for (int kp = 0; kp < KS; ++kp) {
    const uint32_t full = bar0 + 8 * (s * KS + kp);
    if constexpr ((PART & 1) != 0) {
    mbar_expect(full, (XE + WB) / KS);
#pragma unroll
    for (int w = kp; w < CW; w += KS)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   ::"r"(dst + XB + w * WBW), "l"(Wc + (size_t)i * NCTA * (WB / 16) + w * (WBW / 16)), "r"(WBW), "r"(full), "l"(pol) : "memory");
    }
#pragma unroll
  for (int b = kp * NB; b < ((PART & 2) != 0 ? (kp + 1) * NB : kp * NB); ++b) {
    if constexpr (XL)
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
                   ::"r"(dst + b * XBOX), "l"(tx), "r"(i * KC + b * 64), "r"(0), "r"(full), "l"(polx) : "memory");
    else
      asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                   ::"r"(dst + b * XBOX), "l"(tx), "r"(i * KC + b * 64), "r"(0), "r"(full) : "memory");
  }
  }
}
template <int RT, int KS, int KC, int TT>
__device__ __forceinline__ void xa_stage(uint32_t xs, const uint4* wp, int lane, int kp, float (&acc)[TT][RT][4], float (&acc1)[TT][RT][4]) {
  constexpr int SPW = KC / (16 * KS), NCH = RT * SPW / 8, SPC = 8 / RT, XBOX = 16 * TT * 128;
  if constexpr (RT == 3) {
    uint32_t a[2][TT][4];
#pragma unroll
    for (int ch = 0; ch < NCH; ++ch) {
      uint32_t b[4][4];
      decode_chunk(wp, ch, lane, b);
#pragma unroll
      for (int ql = 0; ql < 4; ++ql) {
        const int gi = 4 * ch + ql, p = gi / 3, rt = gi % 3;
        if (rt == 0) {
#pragma unroll
          for (int jp = 0; jp < 2; ++jp) {
            const int kl = kp * (KC / KS) + 16 * (2 * p + jp);
#pragma unroll
            for (int tt = 0; tt < TT; ++tt) {
              const int row = tt * 16 + (lane & 15), c = ((kl & 63) >> 3) + (lane >> 4);
              ldsm4(a[jp][tt], xs + (kl >> 6) * XBOX + row * 128 + ((c ^ (row & 7)) << 4));
            }
          }
        }
#pragma unroll
        for (int jp = 0; jp < 2; ++jp)
#pragma unroll
          for (int tt = 0; tt < TT; ++tt) {
            const uint32_t* af = a[jp][tt];
            mma(TT == 1 && jp ? acc1[tt][rt] : acc[tt][rt], af[0], af[1], af[2], af[3], b[ql][2 * jp], b[ql][2 * jp + 1]);
          }
      }
    }
  } else {
#pragma unroll
    for (int ch = 0; ch < NCH; ++ch) {
      uint32_t b[4][4];
      decode_chunk(wp, ch, lane, b);
#pragma unroll
      for (int sl = 0; sl < SPC; ++sl) {
        const int j = ch * SPC + sl, kl = kp * (KC / KS) + 16 * j, jp = j & 1;
        uint32_t a[TT][4];
#pragma unroll
        for (int tt = 0; tt < TT; ++tt) {
          const int row = tt * 16 + (lane & 15), c = ((kl & 63) >> 3) + (lane >> 4);
          ldsm4(a[tt], xs + (kl >> 6) * XBOX + row * 128 + ((c ^ (row & 7)) << 4));
        }
#pragma unroll
        for (int rt = 0; rt < RT; ++rt) {
          const int q = (j >> 1) * RT + rt - 4 * ch;
#pragma unroll
          for (int tt = 0; tt < TT; ++tt) mma(acc[tt][rt], a[tt][0], a[tt][1], a[tt][2], a[tt][3], b[q][2 * jp], b[q][2 * jp + 1]);
        }
      }
    }
  }
}
__device__ __forceinline__ void xa_red_st(float* p, float a, float b) { *reinterpret_cast<float2*>(p) = make_float2(a, b); }
__device__ __forceinline__ void xa_red_st(__nv_bfloat16* p, float a, float b) { *reinterpret_cast<__nv_bfloat162*>(p) = __floats2bfloat162_rn(a, b); }
__device__ __forceinline__ float2 xa_red_ld(const float* p) { return *reinterpret_cast<const float2*>(p); }
__device__ __forceinline__ float2 xa_red_ld(const __nv_bfloat16* p) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p)); }
template <int KP, int PH, int RT, int KS, int TT, int RP, int RPR, bool EBAL, class RedT>
__device__ __forceinline__ void xa_split_exit(const float (&acc)[TT][RT][4], const float (&rs)[RT][2], const int (&gm)[RT], RedT (&red)[KS - 1][16 * TT][RPR], const float (&corr)[16 * TT][RP],
    __nv_bfloat16* out, int m, int N, int n0, int rg, int g, int t) {
  if constexpr (PH == 0) {
#pragma unroll
  for (int tt = 0; tt < TT; ++tt)
#pragma unroll
    for (int rt = 0; rt < RT; ++rt)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int o = ((tt * RT + rt) * 2 + h) % KS;
        if (o != KP) xa_red_st(&red[(KP ? KP : o) - 1][tt * 16 + g + 8 * h][rg * 8 * RT + rt * 8 + 2 * t], acc[tt][rt][2 * h], acc[tt][rt][2 * h + 1]);
      }
  } else {
#pragma unroll
  for (int tt = 0; tt < TT; ++tt)
#pragma unroll
    for (int rt = 0; rt < RT; ++rt)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (((tt * RT + rt) * 2 + h) % KS != KP) continue;
        const int tok = tt * 16 + g + 8 * h, row = rg * 8 * RT + rt * 8 + 2 * t;
        float v0, v1;
        if (KP == 0) { v0 = acc[tt][rt][2 * h]; v1 = acc[tt][rt][2 * h + 1]; }
        else { const float2 o = xa_red_ld(&red[KP - 1][tok][row]); v0 = o.x; v1 = o.y; }
#pragma unroll
        for (int p = 1; p < KS; ++p) {
          if (p == KP) { v0 += acc[tt][rt][2 * h]; v1 += acc[tt][rt][2 * h + 1]; }
          else { const float2 o = xa_red_ld(&red[p - 1][tok][row]); v0 += o.x; v1 += o.y; }
        }
        v0 *= rs[rt][0]; v1 *= rs[rt][1];
        v0 += corr[tok][row]; v1 += corr[tok][row + 1];
        if constexpr (EBAL) {
          if (tok < m) *reinterpret_cast<__nv_bfloat162*>(out + (uint32_t)(tok * N + gm[rt] + (row & 3))) = __floats2bfloat162_rn(v0, v1);
        } else {
          if (tok < m) *reinterpret_cast<__nv_bfloat162*>(out + (uint32_t)(tok * N + n0 + row)) = __floats2bfloat162_rn(v0, v1);
        }
      }
  }
}
template <bool B> struct XaRed { using T = float; };
template <> struct XaRed<true> { using T = __nv_bfloat16; };
template <int RT, int KS, int KC, int ST, int TT, bool EB, bool EBAL, bool XH>
constexpr bool xa_bf = RT == 3 && KS == 4 && KC == 512 && ST == 4 && TT == 1 && EB && EBAL && XH;
template <int RT, int KS, int KC, int ST, int TT, bool EB, bool EBAL = false, bool XH = false>
__global__ void __launch_bounds__((CW + 1 + NESC + xa_px(RT)) * 32, 2) xa(const __grid_constant__ CUtensorMap tx, const uint4* __restrict__ W,
    const float* __restrict__ rsc, const int* __restrict__ eoff, const int4* __restrict__ etab, const __nv_bfloat16* __restrict__ xg,
    __nv_bfloat16* __restrict__ out, int m, int N, int K, const int* __restrict__ gmap) {
  constexpr int R = 8 * RT * CW / KS, TOK = 16 * TT, SPW = KC / (16 * KS), NCH = RT * SPW / 8;
  constexpr int WB = R * KC * 3 / 2, XBOX = TOK * 128, XB = (KC / 64) * XBOX, STAGE = XB + WB, RP = R % 16 == 0 ? R + 8 : R + 2;
  static_assert(CW % KS == 0 && SPW % 2 == 0 && (RT * SPW) % 8 == 0 && RT >= 1 && RT <= 4 && STAGE % 1024 == 0, "geometry");
  extern __shared__ __align__(16) uint8_t raw[];
  constexpr int KB = RT == 4 ? KS : 1;
  __shared__ __align__(8) uint64_t bars[(KB + 1) * ST];
  constexpr int RPR = KS > 2 ? R + ((8 - R) % 32 + 32) % 32 : RP;
  __shared__ __align__(16) typename XaRed<xa_bf<RT, KS, KC, ST, TT, EB, EBAL, XH>>::T red[KS - 1][TOK][RPR];
  __shared__ __align__(16) float corr[TOK][RP];
  constexpr bool PIN = KS > 2 || (TT == 1 && ST == 4 && !EB);
  uint32_t base = ((uint32_t)__cvta_generic_to_shared(raw) + 1023u) & ~1023u;
  const uint8_t* ring = raw + (base - (uint32_t)__cvta_generic_to_shared(raw));
  if constexpr (PIN) asm volatile("" : "+r"(base));
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, cta = blockIdx.x, NCTA = gridDim.x, NS = K / KC, n0 = cta * R;
  uint32_t bar0 = (uint32_t)__cvta_generic_to_shared(bars);
  if constexpr (PIN) asm volatile("" : "+r"(bar0));
  uint64_t pol = 0, polx = 0;
  const uint4* Wc = W + (size_t)cta * (WB / 16);
  constexpr int PW = xa_px(RT) ? CW + NESC + 1 : CW;
  if (warp == PW && lane == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&tx) : "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    if constexpr ((RT == 3 && !XH)) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(polx));
    for (int s = 0; s < ST * KB; ++s) mbar_init(bar0 + 8 * s, 1);
    for (int s = 0; s < ST; ++s) mbar_init(bar0 + 8 * (ST * KB + s), CW * 32);
    fence_init();
    const int P = NS < ST ? NS : ST;
    for (int i = 0; i < P; ++i) issue_kp<KC, ST, WB, XB, XBOX, (XH ? XB / 2 : XB), (RT == 3 && !XH), KB, 1>(&tx, Wc, bar0, base, i, NCTA, pol, polx);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int i = 0; i < P; ++i) issue_kp<KC, ST, WB, XB, XBOX, (XH ? XB / 2 : XB), (RT == 3 && !XH), KB, 2>(&tx, Wc, bar0, base, i, NCTA, pol, polx);
  }
  __syncthreads();
  if (warp == PW) {
    if (lane == 0)
      for (int i = ST; i < NS; ++i) {
        mbar_wait(bar0 + 8 * (ST * KB + i % ST), ((i / ST) - 1) & 1);
        issue_kp<KC, ST, WB, XB, XBOX, (XH ? XB / 2 : XB), (RT == 3 && !XH), KB>(&tx, Wc, bar0, base, i, NCTA, pol, polx);
      }
    __syncwarp();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  } else if (warp < CW) {
    const int rg = warp / KS, kp = warp % KS, g = lane >> 2, t = lane & 3;
    float acc[TT][RT][4], acc1[TT][RT][4];
    float rs[RT][2];
#pragma unroll
    for (int rt = 0; rt < RT; ++rt) { rs[rt][0] = rsc[n0 + rg * 8 * RT + rt * 8 + 2 * t]; rs[rt][1] = rsc[n0 + rg * 8 * RT + rt * 8 + 2 * t + 1]; }
    int gm[RT];
    if constexpr (EBAL) {
#pragma unroll
      for (int rt = 0; rt < RT; ++rt) gm[rt] = gmap[(n0 + rg * 8 * RT + rt * 8 + 2 * t) >> 2] * 4;
    }
#pragma unroll
    for (int a = 0; a < TT; ++a)
#pragma unroll
      for (int b = 0; b < RT; ++b)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[a][b][c] = acc1[a][b][c] = 0.f;
    const int NR = NS > ST ? NS - ST : 0;
    constexpr bool CTR = KS == 4 || TT == 1;
    int sc = 0, phc = 0;
#pragma unroll 1
    for (int i = 0; i < NR; ++i) {
      const int s = CTR ? sc : i % ST;
      mbar_wait(bar0 + 8 * (s * KB + kp % KB), CTR ? phc : (i / ST) & 1);
      xa_stage<RT, KS, KC, TT>(base + s * STAGE, reinterpret_cast<const uint4*>(ring + s * STAGE + XB) + warp * (NCH * 96), lane, kp, acc, acc1);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      mbar_arrive(bar0 + 8 * (ST * KB + s));
      if constexpr (CTR) if (++sc == ST) { sc = 0; phc ^= 1; }
    }
#pragma unroll 1
    for (int i = NR; i < NS; ++i) {
      const int s = CTR ? sc : i % ST;
      mbar_wait(bar0 + 8 * (s * KB + kp % KB), CTR ? phc : (i / ST) & 1);
      xa_stage<RT, KS, KC, TT>(base + s * STAGE, reinterpret_cast<const uint4*>(ring + s * STAGE + XB) + warp * (NCH * 96), lane, kp, acc, acc1);
      if constexpr (CTR) if (++sc == ST) { sc = 0; phc ^= 1; }
    }
    if constexpr (RT == 3 && TT == 1) {
#pragma unroll
      for (int a = 0; a < TT; ++a)
#pragma unroll
        for (int b = 0; b < RT; ++b)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[a][b][c] += acc1[a][b][c];
    }
    if constexpr (KS > 2) {
      if (kp == 0) xa_split_exit<0, 0, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
      else if (kp == 1) xa_split_exit<1, 0, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
      else if (kp == 2) xa_split_exit<2, 0, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
      else xa_split_exit<3, 0, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
      asm volatile("bar.sync 1, %0;" ::"r"((CW + NESC) * 32) : "memory");
      if (kp == 0) xa_split_exit<0, 1, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
      else if (kp == 1) xa_split_exit<1, 1, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
      else if (kp == 2) xa_split_exit<2, 1, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
      else xa_split_exit<3, 1, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
    } else {
      if (kp == 0) xa_split_exit<0, 0, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
      else xa_split_exit<1, 0, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
      asm volatile("bar.sync 1, %0;" ::"r"((CW + NESC) * 32) : "memory");
      if (kp == 0) xa_split_exit<0, 1, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
      else xa_split_exit<1, 1, RT, KS, TT, RP, RPR, EBAL>(acc, rs, gm, red, corr, out, m, N, n0, rg, g, t);
    }
  } else if (!xa_px(RT) || warp > CW) {
    const int ew = warp - CW - 1;
    for (int i = lane; i < TOK * R; i += 32) if ((i % R) % NESC == ew) corr[i / R][i % R] = 0.f;
    __syncwarp();
    const int e1 = eoff[cta + 1];
    asm volatile("griddepcontrol.wait;" ::: "memory");
    uint32_t cl = (uint32_t)__cvta_generic_to_shared(&corr[lane < TOK ? lane : 0][0]);
    if constexpr (RT == 4) asm volatile("" : "+r"(cl));
    if constexpr (EB) {
      for (int e0 = eoff[cta]; e0 < e1; e0 += 32) {
        const int4 mine = e0 + lane < e1 ? __ldg(&etab[e0 + lane]) : make_int4(0, 0, 0, 0);
        const int nb = e1 - e0 < 32 ? e1 - e0 : 32;
        for (int j0 = 0; j0 < nb; j0 += 8) {
          float xv[8], dv[8];
          int r[8];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int ex = __shfl_sync(0xffffffffu, mine.x, j0 + j), ey = __shfl_sync(0xffffffffu, mine.y, j0 + j);
            const int ez = __shfl_sync(0xffffffffu, mine.z, j0 + j), ew_ = __shfl_sync(0xffffffffu, mine.w, j0 + j);
            r[j] = (j0 + j < nb && ex % NESC == ew && lane < m) ? ex : -1;
            xv[j] = r[j] >= 0 ? __bfloat162float(__ldg(&xg[(size_t)lane * K + ey])) : 0.f;
            dv[j] = __int_as_float(ez) - __int_as_float(ew_);
          }
#pragma unroll
          for (int j = 0; j < 8; ++j) if (r[j] >= 0) {
            if constexpr (RT == 4) {
              const uint32_t a = cl + r[j] * 4;
              float t;
              asm volatile("ld.shared::cta.f32 %0, [%1];" : "=f"(t) : "r"(a) : "memory");
              t += xv[j] * dv[j];
              asm volatile("st.shared::cta.f32 [%0], %1;" :: "r"(a), "f"(t) : "memory");
            } else {
              corr[lane][r[j]] += xv[j] * dv[j];
            }
          }
        }
      }
    } else {
      for (int e = eoff[cta]; e < e1; ++e) {
        const int4 en = etab[e];
        if (en.x % NESC != ew) continue;
        if (lane < m) corr[lane][en.x] += __bfloat162float(xg[(size_t)lane * K + en.y]) * (__int_as_float(en.z) - __int_as_float(en.w));
      }
    }
    asm volatile("bar.arrive 1, %0;" ::"r"((CW + NESC) * 32) : "memory");
  }
}
static int tmap_encode(CUtensorMap* tm, CUtensorMapDataType dt, int rank, const void* ptr, const cuuint64_t* dims,
                       const cuuint64_t* strides, const cuuint32_t* box) {
  static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q) != cudaSuccess || !enc) {
      cudaGetLastError();
      enc = nullptr;
      return -20;
    }
  }
  const cuuint32_t es[3] = {1, 1, 1};
  return (int)enc(tm, dt, (cuuint32_t)rank, const_cast<void*>(ptr), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
static int tmap_bf16_2d(CUtensorMap* tm, const void* ptr, uint64_t inner, uint64_t outer, uint32_t box_outer) {
  const cuuint64_t dims[2] = {inner, outer}, strides[1] = {inner * 2};
  const cuuint32_t box[2] = {64, box_outer};
  return tmap_encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box);
}
template <int RT, int KS, int KC, int ST, int TT, bool EB>
static void launch(const at::Tensor& x, const at::Tensor& W, const at::Tensor& rsc, const at::Tensor& eoff, const at::Tensor& etab,
                   at::Tensor& out, bool pdl) {
  auto kern = xa<RT, KS, KC, ST, TT, EB, false, false>;
  constexpr int R = 8 * RT * CW / KS, TOK = 16 * TT, STAGE = R * KC * 3 / 2 + (KC / 64) * TOK * 128, NTH = (CW + 1 + NESC + xa_px(RT)) * 32;
  const int smem = ST * STAGE + 1024;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    init = true;
  }
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  CUtensorMap tx;
  tmap_bf16_2d(&tx, x.data_ptr(), K, m, TOK);
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute attr[1];
  cfg.gridDim = dim3(N / R); cfg.blockDim = dim3(NTH); cfg.dynamicSmemBytes = smem;
  dp_launch_attrs(cfg, attr, pdl);
  cudaLaunchKernelEx(&cfg, kern, tx, (const uint4*)W.data_ptr(), (const float*)rsc.data_ptr(), (const int*)eoff.data_ptr(),
                     (const int4*)etab.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), m, N, K, (const int*)nullptr);
}
}
namespace dp_rq {
struct alignas(64) RqTmap { unsigned long long v[16]; };
struct RqP {
  const uint8_t* W;
  const uint32_t* esc2;
  __nv_bfloat16* out;
  int* cnt;
  int m, N, K, KC, NB;
  uint32_t Tb;
  float* ws;
};
__device__ __forceinline__ void rq_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nRQ_W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra RQ_W_%=;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void mbar_arrive(unsigned b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(b) : "memory"); }
__device__ __forceinline__ void mbar_expect(unsigned b, unsigned n) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
__device__ __forceinline__ void rq_arrive_r(uint32_t b) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void wait_cl(unsigned b) {
  unsigned ok = 0;
  for (int it = 0; it < (1 << 24) && !ok; it++)
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }" : "=r"(ok) : "r"(b) : "memory");
  if (!ok) asm volatile("trap;");
}
__device__ __forceinline__ void rq_bulkh(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void rq_tileh(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
               :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint4 rq_lds(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ unsigned prmt(unsigned a, unsigned b, unsigned s) {
  unsigned d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
__device__ __forceinline__ void rq_adv(uint4& E, uint32_t& hs) { E.x = E.y; E.y = E.z; E.z = E.w; E.w = ~0u; hs = E.x >> 17; }
__device__ __forceinline__ void rq_hi8_d(uint32_t C, uint32_t Tb, uint32_t* H) {
  const uint32_t Y = C & 0x78787878u;
  H[0] = C - Y + Tb; H[1] = __funnelshift_r(Y, Y, 4) + Tb;
}
__device__ __forceinline__ void rq_hi8(const uint4& c, uint32_t Tb, uint32_t* H) {
  rq_hi8_d(c.x, Tb, H); rq_hi8_d(c.y, Tb, H + 2); rq_hi8_d(c.z, Tb, H + 4); rq_hi8_d(c.w, Tb, H + 6);
}
__device__ __forceinline__ void rq_prmtA(const uint4& q0, const uint4& q1, const uint32_t* H, uint32_t* A) {
  A[0] = prmt(q0.x, H[0], 0x5140); A[1] = prmt(q0.x, H[0], 0x7362);
  A[2] = prmt(q0.y, H[1], 0x5140); A[3] = prmt(q0.y, H[1], 0x7362);
  A[4] = prmt(q0.z, H[2], 0x5140); A[5] = prmt(q0.z, H[2], 0x7362);
  A[6] = prmt(q0.w, H[3], 0x5140); A[7] = prmt(q0.w, H[3], 0x7362);
  A[8] = prmt(q1.x, H[4], 0x5140); A[9] = prmt(q1.x, H[4], 0x7362);
  A[10] = prmt(q1.y, H[5], 0x5140); A[11] = prmt(q1.y, H[5], 0x7362);
  A[12] = prmt(q1.z, H[6], 0x5140); A[13] = prmt(q1.z, H[6], 0x7362);
  A[14] = prmt(q1.w, H[7], 0x5140); A[15] = prmt(q1.w, H[7], 0x7362);
}
__device__ __forceinline__ void rq_xor8(uint32_t* H, uint32_t nx) {
  const uint32_t r = (nx >> 8) & 15u;
  const uint32_t xr = (nx & 0x7fu) << (16 * (r & 1u) + 8 * ((nx >> 7) & 1u));
  const uint32_t ri = r >> 1;
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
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
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor8(H, E.x); rq_adv(E, hs); }
  }
}
__device__ __forceinline__ void rq_fixp8_8(uint32_t* H, int seq, uint4& E, uint4& F, uint32_t& hs) {
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor8(H, E.x); rq_adv(E, hs); E.w = F.x; F = make_uint4(F.y, F.z, F.w, ~0u); }
  }
}
__device__ __forceinline__ uint64_t rq_desc(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void rq_facc(float (&D)[64]) {
#pragma unroll
  for (int i = 0; i < 64; i++) asm volatile("" : "+f"(D[i]) :: "memory");
}
__device__ __forceinline__ void rq_fa(uint32_t (&A)[16]) {
#pragma unroll
  for (int i = 0; i < 16; i++) asm volatile("" : "+r"(A[i]) :: "memory");
}
__device__ __forceinline__ uint32_t rq_pk(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
__device__ __forceinline__ uint32_t rq_pkp(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
__device__ __forceinline__ float2 rq_upp(uint32_t u) {
  return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}
__device__ __forceinline__ void rq_wgmma(float (&D)[64], const uint32_t* a, uint64_t desc, int scd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, "
      "%59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
    : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15]), "+f"(D[16]), "+f"(D[17]), "+f"(D[18]), "+f"(D[19]), "+f"(D[20]), "+f"(D[21]), "+f"(D[22]), "+f"(D[23]), "+f"(D[24]), "+f"(D[25]), "+f"(D[26]), "+f"(D[27]), "+f"(D[28]), "+f"(D[29]), "+f"(D[30]),
        "+f"(D[31]), "+f"(D[32]), "+f"(D[33]), "+f"(D[34]), "+f"(D[35]), "+f"(D[36]), "+f"(D[37]), "+f"(D[38]), "+f"(D[39]), "+f"(D[40]), "+f"(D[41]), "+f"(D[42]), "+f"(D[43]), "+f"(D[44]), "+f"(D[45]), "+f"(D[46]), "+f"(D[47]), "+f"(D[48]), "+f"(D[49]), "+f"(D[50]), "+f"(D[51]), "+f"(D[52]), "+f"(D[53]), "+f"(D[54]), "+f"(D[55]), "+f"(D[56]), "+f"(D[57]), "+f"(D[58]), "+f"(D[59]), "+f"(D[60]),
            "+f"(D[61]), "+f"(D[62]), "+f"(D[63])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));
}
__device__ __forceinline__ void rq_facc(float (&D)[16]) {
#pragma unroll
  for (int i = 0; i < 16; i++) asm volatile("" : "+f"(D[i]) :: "memory");
}
__device__ __forceinline__ void rq_wgmma(float (&D)[16], const uint32_t* a, uint64_t desc, int scd) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
    : "+f"(D[0]), "+f"(D[1]), "+f"(D[2]), "+f"(D[3]), "+f"(D[4]), "+f"(D[5]), "+f"(D[6]), "+f"(D[7]), "+f"(D[8]), "+f"(D[9]), "+f"(D[10]), "+f"(D[11]), "+f"(D[12]), "+f"(D[13]), "+f"(D[14]), "+f"(D[15])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scd));
}
template <int ST, int NTT>
struct RqC {
  static constexpr int NT = NTT, XB = NT * 128, WB = 12288, ND = NT / 2;
  static constexpr int SMEM = 1024 + ST * (XB + WB) + 24 * ST + 1024 + 4 * XB;
};
struct RqWorkspaceReduce { static constexpr int CLUSTER = 0, PAIRS = 1, SKEW = 0; static constexpr bool BF = false; static constexpr bool BP = false; static constexpr int CAPT = 4; static constexpr int NT = 128; };
struct RqClusterReduce { static constexpr int CLUSTER = 2, PAIRS = 1, SKEW = 0; static constexpr bool BF = false; static constexpr bool BP = true; static constexpr int CAPT = 4; static constexpr int NT = 128; };
struct RqBf16AddReduce { static constexpr int CLUSTER = 0, PAIRS = 1, SKEW = 0; static constexpr bool BF = true; static constexpr bool BP = false; static constexpr int CAPT = 4; static constexpr int NT = 128; };
struct RqBf16AddReduce32 { static constexpr int CLUSTER = 0, PAIRS = 1, SKEW = 0; static constexpr bool BF = true; static constexpr bool BP = false; static constexpr int CAPT = 4; static constexpr int NT = 32; };
struct RqPairReduce { static constexpr int CLUSTER = 2, PAIRS = 2, SKEW = 2; static constexpr bool BF = false; static constexpr bool BP = false; static constexpr int CAPT = 4; static constexpr int NT = 128; };
template <class R> struct RqEsc8 : R { static constexpr int CAPT = 8; };
template <class R> using RqEsc4 = R;
template <int ST, class Reduce, int CKC = 0, int CNB = 0>
__global__ void __launch_bounds__(384, 1) rq(const RqP p, const __grid_constant__ RqTmap tx, const __grid_constant__ RqTmap tr) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using C = RqC<ST, Reduce::NT>;
  constexpr int NT = C::NT, XB = C::XB, WB = C::WB, ND = C::ND, CL = Reduce::CLUSTER, PR = Reduce::PAIRS, KD = CL ? ND / CL : ND;
  constexpr int RH = CL != 0 ? 2 : 1;
  constexpr int NW = 8, PW = 8;
  constexpr bool SM1 = CL != 0 && PR == 1;
  constexpr int WL = SM1 ? PW + 1 : PW, XL = SM1 ? PW : PW + 1;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint32_t sbase = ((uint32_t)__cvta_generic_to_shared(smem) + 1023u) & ~1023u;
  if constexpr (CL != 0 && PR != 2) asm volatile("" : "+r"(sbase));
  const uint32_t xring = sbase, wring = sbase + ST * XB, bars = wring + ST * WB;
  const uint32_t full = bars, wempty = bars + 8 * ST, xempty = bars + 16 * ST;
  const uint32_t rbar = bars + 24 * ST;
  const uint32_t hbar = rbar + 8 * RH;
  const uint32_t zflag = rbar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = (int)blockIdx.x, ks = blockIdx.y, KS = CL != 0 ? CL * PR : (int)gridDim.y;
  const int cb = nb * 128;
  constexpr int SK = Reduce::SKEW;
  constexpr bool CX = CKC != 0;
  const int KC = CX ? CKC : p.KC, NB = CNB ? CNB : p.NB;
  const int s0 = ks * KC / KS - SK * min(ks, KS - ks);
  const int KCS = (ks + 1) * KC / KS - SK * min(ks + 1, KS - ks - 1) - s0;
  static_assert(!CX || (CKC % (2 * KS) == 0 && SK % 2 == 0 && CKC / KS - 2 * SK > ST), "exact K: every split has an even K count above ST");
  constexpr int EC = Reduce::CAPT;
  uint4 E4 = make_uint4(~0u, ~0u, ~0u, ~0u);
  [[maybe_unused]] uint4 E8 = E4;
  if constexpr (EC == 8) {
    if (warp < NW) {
      const uint4* e = (const uint4*)(p.esc2 + (size_t)(((ks * NB + nb) * 8 + (warp & 7)) * 32 + lane) * 8);
      E4 = e[0]; E8 = e[1];
    }
  } else if (warp < NW)
    E4 = *(const uint4*)(p.esc2 + (size_t)(((ks * NB + nb) * 8 + (warp & 7)) * 32 + lane) * 4);
  uint32_t hs = E4.x >> 17;
  if (tid == WL * 32) {
    const uint8_t* src = p.W + ((size_t)s0 * NB + nb) * 12288;
    uint64_t pw = 0, px = 0;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pw));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(px));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full), "r"(2));
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (KCS > 0) {
      mbar_expect(full, WB);
      rq_bulkh(wring, src, WB, full, pw);
    }
    for (int i = 0; i < ST; i++) {
      if (i > 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full + 8 * i), "r"(2));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"(NW * 32));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xempty + 8 * i), "r"(NW));
    }
    if constexpr (Reduce::BF) asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag) : "memory");
    if constexpr (CL != 0) {
#pragma unroll
      for (int h = 0; h < RH; h++) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(rbar + 8 * h));
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(rbar + 8 * h), "r"((uint32_t)((CL - 1) * NW * 32 * KD * (Reduce::BP ? 2 : 4) / RH)) : "memory");
      }
      if constexpr (PR == 2)
        for (int j = 0; j < NW; j++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(hbar + 8 * j));
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    for (int s = 1; s < ST && s < KCS; s++) {
      const int slot = s % ST;
      mbar_expect(full + 8 * slot, WB);
      rq_bulkh(wring + slot * WB, src + (size_t)s * NB * 12288, WB, full + 8 * slot, pw);
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int s = 0; s < ST && s < KCS; s++) {
      mbar_expect(full + 8 * s, XB);
      rq_tileh(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s, px);
    }
  }
  if (tid == (PW + 2) * 32) asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&tx) : "memory");
  __syncthreads();
  if constexpr (CL != 0) asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  if (warp >= PW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == WL && lane == 0) {
      const uint8_t* src = p.W + ((size_t)s0 * NB + nb) * 12288;
      uint64_t pol = 0;
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
      const int se = KCS < ST ? KCS : ST;
      int slot = 0, r = 1;
      for (int s = se; s < KCS; s++) {
        if (s >= ST) rq_wait(wempty + 8 * slot, (r & 1) ^ 1);
        mbar_expect(full + 8 * slot, WB);
        rq_bulkh(wring + slot * WB, src + (size_t)s * NB * 12288, WB, full + 8 * slot, pol);
        if (++slot == ST) { slot = 0; r++; }
      }
    } else if (warp == XL && lane == 0) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      uint64_t pol = 0;
      asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
      const int se = KCS < ST ? KCS : ST;
      int slot = 0, r = 1;
      for (int s = se; s < KCS; s++) {
        if (s >= ST) rq_wait(xempty + 8 * slot, (r & 1) ^ 1);
        mbar_expect(full + 8 * slot, XB);
        rq_tileh(xring + slot * XB, &tx, (s0 + s) * 64, 0, full + 8 * slot, pol);
        if (++slot == ST) { slot = 0; r++; }
      }
      if constexpr (Reduce::BF) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    if constexpr (Reduce::BF) if (warp >= PW + 2) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      const int t = tid - (PW + 2) * 32, r0 = ks * p.m / KS, r1 = (ks + 1) * p.m / KS;
      for (int e = t; e < (r1 - r0) * 16; e += 64) {
        __nv_bfloat16* d = p.out + (size_t)(r0 + e / 16) * p.N + cb + (e % 16) * 8;
        asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "l"(d), "r"(0) : "memory");
      }
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
      asm volatile("bar.sync 4, 64;\n" ::: "memory");
      if (t == 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(p.cnt + nb) : "memory");
        uint32_t c = 0;
        for (int it = 0; it < (1 << 22) && (int)c < KS; it++) {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(p.cnt + nb) : "memory");
          if ((int)c < KS) __nanosleep(128);
        }
        if ((int)c < KS) asm volatile("trap;");
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        asm volatile("st.release.cta.shared.u32 [%0], 1;\n" :: "r"(zflag) : "memory");
        if (atomicAdd(p.cnt + NB + nb, 1) == KS - 1) { p.cnt[nb] = 0; p.cnt[NB + nb] = 0; }
      }
    }
    if constexpr (PR == 2) if (warp == PW + 2 && ks >= CL && lane < NW) {
      uint32_t me, c = 0;
      asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(me));
      int* const flag = p.cnt + (2 * nb + (int)me) * NW + lane;
      for (int it = 0; it < (1 << 24) && c == 0; it++) asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(flag) : "memory");
      if (c == 0) asm volatile("trap;");
      asm volatile("st.relaxed.gpu.global.u32 [%0], 0;\n" :: "l"(flag) : "memory");
      mbar_arrive(hbar + 8 * lane);
    }
    if constexpr (CL != 0 && PR == 1) {
      if (warp >= PW + 2) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
        const int g = warp - PW - 2;
        uint32_t me;
        asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(me));
        const uint32_t stg = xring + g * XB;
#pragma unroll
        for (int h = 0; h < RH; h++) {
          asm volatile("bar.sync %0, 160;\n" :: "r"(2 + g + 2 * h) : "memory");
          if (lane == 0) {
            const int t0 = (int)me * (NT / CL) + h * (NT / CL / RH);
            asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                         :: "l"((unsigned long long)&tr), "r"(cb + 64 * g), "r"(t0), "r"(stg + t0 * 128) : "memory");
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
        }
        if (lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  const int g = warp >> 2, w = warp & 3;
  uint32_t Tb = p.Tb;
  asm volatile("" : "+r"(Tb));
  uint32_t wl = wring + warp * 1536 + lane * 16;
  asm volatile("" : "+r"(wl));
  const uint64_t xd0 = rq_desc(xring);
  float D[ND];
  uint32_t A0[16], A1[16];
#pragma unroll
  for (int i = 0; i < 16; i++) A0[i] = A1[i] = 0u;
  uint4 Q[3];
#pragma unroll
  for (int i = 0; i < 3; i++) Q[i] = make_uint4(0, 0, 0, 0);
  auto ldr = [&](int s, int slot, int ph) {
    rq_wait(full + 8 * slot, ph);
    const uint32_t a = wl + slot * WB;
    Q[0] = rq_lds(a); Q[1] = rq_lds(a + 512); Q[2] = rq_lds(a + 1024);
  };
  auto wrel = [&](int s, int slot) {
#pragma unroll
    for (int j = 0; j < 1; j++) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      mbar_arrive(wempty + 8 * slot);
    }
  };
  auto xrel = [&](int s, int slot) {
    __syncwarp();
    if (lane == 0) {
#pragma unroll
      for (int j = 0; j < 1; j++) rq_arrive_r(xempty + 8 * slot);
    }
  };
  auto dec = [&](int s, uint32_t (&A)[16]) {
    uint32_t H[8];
    rq_hi8(Q[2], Tb, H);
    if constexpr (EC == 8) rq_fixp8_8(H, s, E4, E8, hs); else rq_fixp8(H, s, E4, hs);
    rq_prmtA(Q[0], Q[1], H, A);
  };
  auto mma = [&](int s, uint32_t (&A)[16], int slot) {
    rq_facc(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    const uint64_t d = xd0 + (uint64_t)((slot * XB) >> 4);
#pragma unroll
    for (int q = 0; q < 4; q++) rq_wgmma(D, A + 4 * q, d + 2 * q, (s | q) != 0);
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    rq_facc(D);
  };
  int xp = 0, sl = 0, ph = 0;
  auto round = [&](int s, uint32_t (&A)[16], uint32_t (&Ap)[16], bool more) {
    dec(s, A);
    mma(s, A, sl);
    wrel(s, sl);
    const int nsl = sl + 1 == ST ? 0 : sl + 1, nph = ph ^ (nsl == 0);
    if (more) ldr(s + 1, nsl, nph);
    asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
    rq_fa(Ap);
    if (s > 0) {
      xrel(s - 1, xp);
      xp = xp + 1 == ST ? 0 : xp + 1;
    }
    sl = nsl;
    ph = nph;
  };
  ldr(0, 0, 0);
  round(0, A0, A1, CX || 1 < KCS);
  int s = 1;
#pragma unroll 1
  for (; s + 1 < KCS; s += 2) { round(s, A1, A0, true); round(s + 1, A0, A1, CX || s + 2 < KCS); }
  if (CX) round(s, A1, A0, false);
  else if (s < KCS) round(s, A1, A0, false);
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  rq_facc(D);
  rq_fa(A0); rq_fa(A1);
  xrel(KCS - 1, (KCS - 1) % ST);
  if constexpr (CL != 0) {
    static_assert(NW == 8 && KD % 8 == 0 && NT % (16 * CL) == 0, "RqClusterReduce: full 128-row tile, 16-token stmatrix steps");
    const uint32_t slab = ((PR == 2 ? hbar + 8 * NW : rbar + 8 * RH) + 1023u) & ~1023u, mt = (uint32_t)(g * 128 + w * 32 + lane);
    uint32_t me;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(me));
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
#pragma unroll
    for (int q = 0; q < CL; q++) {
      if (q == (int)me) continue;
      uint32_t ra, rb;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(ra) : "r"(slab + ((me - (me > (uint32_t)q)) * (KD / 4) * 256 + mt) * (Reduce::BP ? 8 : 16)), "r"(q));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rb) : "r"(rbar), "r"(q));
#pragma unroll
      for (int v = 0; v < KD / 4; v++) {
        if constexpr (Reduce::BP)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];\n"
                       :: "r"(ra + v * 256 * 8), "r"(rq_pkp(D[q * KD + 4 * v], D[q * KD + 4 * v + 1])),
                          "r"(rq_pkp(D[q * KD + 4 * v + 2], D[q * KD + 4 * v + 3])), "r"(rb + 8 * (v / (KD / 4 / RH))) : "memory");
        else
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                       :: "r"(ra + v * 256 * 16), "f"(D[q * KD + 4 * v]), "f"(D[q * KD + 4 * v + 1]), "f"(D[q * KD + 4 * v + 2]),
                          "f"(D[q * KD + 4 * v + 3]), "r"(rb + 8 * (v / (KD / 4 / RH))) : "memory");
      }
    }
    static_assert(CL == 2, "two-rank sum: own + peer");
    float P[KD], S[KD];
    auto sumv = [&](int v0, int v1) {
#pragma unroll
      for (int v = v0; v < v1; v++) {
        if constexpr (Reduce::BP) {
          uint32_t u0, u1;
          asm volatile("ld.shared.v2.b32 {%0, %1}, [%2];\n" : "=r"(u0), "=r"(u1) : "r"(slab + (v * 256 + mt) * 8) : "memory");
          const float2 a = rq_upp(u0), b = rq_upp(u1);
          P[4 * v] = a.x; P[4 * v + 1] = a.y; P[4 * v + 2] = b.x; P[4 * v + 3] = b.y;
        } else {
          asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(P[4 * v]), "=f"(P[4 * v + 1]), "=f"(P[4 * v + 2]), "=f"(P[4 * v + 3])
                       : "r"(slab + (v * 256 + mt) * 16) : "memory");
        }
      }
#pragma unroll
      for (int i = 4 * v0; i < 4 * v1; i++) S[i] = (me ? D[KD + i] : D[i]) + P[i];
    };
    const uint32_t stg = xring + g * XB;
    const int j8 = lane >> 3, rr = lane & 7;
    auto stm = [&](int pq) {
      const int pp = (int)me * (KD / 8) + pq, i = 2 * pp + (j8 >> 1), ch = 2 * w + (j8 & 1), tok = 8 * i + rr;
      const uint32_t a = stg + tok * 128 + ((ch ^ rr) << 4);
      const uint32_t r0 = rq_pk(S[8 * pq], S[8 * pq + 1]), r1 = rq_pk(S[8 * pq + 2], S[8 * pq + 3]);
      const uint32_t r2 = rq_pk(S[8 * pq + 4], S[8 * pq + 5]), r3 = rq_pk(S[8 * pq + 6], S[8 * pq + 7]);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    };
    if constexpr (PR == 2) {
      int* const flag = p.cnt + (2 * nb + (int)me) * NW + warp;
      float4* const hb = (float4*)p.ws + (size_t)(2 * nb + (int)me) * (KD / 4) * 256 + mt;
      uint2* const hb2 = (uint2*)p.ws + (size_t)(2 * nb + (int)me) * (KD / 4) * 256 + mt;
#pragma unroll
      for (int h = 0; h < RH; h++) {
        wait_cl(rbar + 8 * h);
        sumv(h * (KD / 4 / RH), (h + 1) * (KD / 4 / RH));
        if (ks < CL) {
#pragma unroll
          for (int v = h * (KD / 4 / RH); v < (h + 1) * (KD / 4 / RH); v++) {
            if constexpr (Reduce::BP)
              __stcg(hb2 + v * 256, make_uint2(rq_pkp(S[4 * v], S[4 * v + 1]), rq_pkp(S[4 * v + 2], S[4 * v + 3])));
            else
              __stcg(hb + v * 256, make_float4(S[4 * v], S[4 * v + 1], S[4 * v + 2], S[4 * v + 3]));
          }
        }
      }
      if (ks < CL) {
        __syncwarp();
        if (lane == 0) asm volatile("st.release.gpu.global.u32 [%0], 1;\n" :: "l"(flag) : "memory");
      } else {
        rq_wait(hbar + 8 * warp, 0);
        float4 T[KD / 4];
#pragma unroll
        for (int v = 0; v < KD / 4; v++) {
          if constexpr (Reduce::BP) {
            const uint2 u = __ldcg(hb2 + v * 256);
            const float2 a = rq_upp(u.x), b = rq_upp(u.y);
            T[v] = make_float4(a.x, a.y, b.x, b.y);
          } else {
            T[v] = __ldcg(hb + v * 256);
          }
        }
        asm volatile("bar.sync 7, %0;\n" :: "r"(NW * 32) : "memory");
#pragma unroll
        for (int h = 0; h < RH; h++) {
#pragma unroll
          for (int v = h * (KD / 4 / RH); v < (h + 1) * (KD / 4 / RH); v++) {
            S[4 * v] += T[v].x; S[4 * v + 1] += T[v].y; S[4 * v + 2] += T[v].z; S[4 * v + 3] += T[v].w;
          }
#pragma unroll
          for (int pq = h * (KD / 8 / RH); pq < (h + 1) * (KD / 8 / RH); pq++) stm(pq);
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
          if (w == 0 && lane == 0) {
            const int t0 = (int)me * (NT / CL) + h * (NT / CL / RH);
            asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                         :: "l"((unsigned long long)&tr), "r"(cb + 64 * g), "r"(t0), "r"(stg + t0 * 128) : "memory");
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
          }
        }
        if (w == 0 && lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      }
    } else {
      asm volatile("bar.sync 7, %0;\n" :: "r"(NW * 32) : "memory");
#pragma unroll
      for (int h = 0; h < RH; h++) {
        wait_cl(rbar + 8 * h);
        sumv(h * (KD / 4 / RH), (h + 1) * (KD / 4 / RH));
#pragma unroll
        for (int pq = h * (KD / 8 / RH); pq < (h + 1) * (KD / 8 / RH); pq++) stm(pq);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("bar.arrive %0, 160;\n" :: "r"(2 + g + 2 * h) : "memory");
      }
    }
  } else if constexpr (Reduce::BF) {
    const uint32_t slab = ((bars + 24 * ST + 1023u) & ~1023u) + g * XB;
    const int j8 = lane >> 3, rr = lane & 7;
    auto stm = [&](int pp) {
      const int i = 2 * pp + (j8 >> 1), ch = 2 * w + (j8 & 1), tok = 8 * i + rr;
      const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
      const uint32_t r0 = rq_pk(D[8 * pp], D[8 * pp + 1]), r1 = rq_pk(D[8 * pp + 2], D[8 * pp + 3]);
      const uint32_t r2 = rq_pk(D[8 * pp + 4], D[8 * pp + 5]), r3 = rq_pk(D[8 * pp + 6], D[8 * pp + 7]);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    };
    auto red = [&](int t0) {
      asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                   :: "l"((unsigned long long)&tr), "r"(cb + 64 * g), "r"(t0), "r"(slab + t0 * 128) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    };
#pragma unroll
    for (int h = 0; h < 2; h++) {
#pragma unroll
      for (int pp = h * NT / 32; pp < (h + 1) * NT / 32; pp++) stm(pp);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (w == 0 && lane == 0) {
        if (h == 0) {
          uint32_t f = 0;
          for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
          if (!f) asm volatile("trap;");
          asm volatile("fence.proxy.async.global;\n" ::: "memory");
        }
        red(h * NT / 2);
      }
    }
    if (w == 0 && lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
  } else {
    const uint32_t slab = ((bars + 24 * ST + 1023u) & ~1023u) + g * 2 * XB;
#pragma unroll
    for (int k = 0; k < ND; k++) {
      const int tok = 8 * (k >> 2) + 2 * (lane & 3) + (k & 1), c = 16 * (w & 1) + 8 * ((k >> 1) & 1) + (lane >> 2);
      const uint32_t a = slab + (w >> 1) * XB + tok * 128 + ((((c >> 2) ^ tok) & 7) << 4) + (c & 3) * 4;
      asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(a), "f"(D[k]) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
    if (w == 0 && lane == 0) {
#pragma unroll
      for (int h = 0; h < 2; h++)
        asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                     :: "l"((unsigned long long)&tr), "r"(cb + 64 * g + 32 * h), "r"(0), "r"(slab + h * XB) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
      asm volatile("fence.proxy.async.global;\n" ::: "memory");
    }
    asm volatile("bar.sync 7, %0;\n" :: "r"(NW * 32) : "memory");
    uint32_t tq, kq;
    asm volatile("mov.u32 %0, %%tid.x;\n" : "=r"(tq));
    asm volatile("mov.u32 %0, %%ctaid.y;\n" : "=r"(kq));
    const int r0 = (int)kq * p.m / KS, nr = ((int)kq + 1) * p.m / KS - r0, wv = (int)(tq >> 5);
    const size_t o0 = (size_t)(r0 + wv) * p.N + cb + (tq & 31) * 4, os = (size_t)NW * p.N;
    int* const arr = p.cnt + blockIdx.x;
    if (tid == 0) {
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
      asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(arr) : "memory");
      uint32_t c = 0;
      for (int it = 0; it < (1 << 24) && (int)c < KS; it++) asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(arr) : "memory");
      if ((int)c < KS) asm volatile("trap;");
    }
    asm volatile("bar.sync 7, %0;\n" :: "r"(NW * 32) : "memory");
    const int dep = tid == 0 ? atomicAdd(arr + gridDim.x, 1) : 0;
#pragma unroll 1
    for (int u0 = 0; wv + NW * u0 < nr; u0 += 8) {
      float4 v[8];
#pragma unroll
      for (int u = 0; u < 8; u++)
        v[u] = wv + NW * (u0 + u) < nr ? __ldcg((const float4*)(p.ws + o0 + (u0 + u) * os)) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int u = 0; u < 8; u++) {
        if (wv + NW * (u0 + u) < nr) {
          const size_t o = o0 + (u0 + u) * os;
          asm volatile("st.global.v2.b32 [%0], {%1, %2};\n" :: "l"(p.out + o), "r"(rq_pk(v[u].x, v[u].y)), "r"(rq_pk(v[u].z, v[u].w)) : "memory");
          __stcg((float4*)(p.ws + o), make_float4(0.f, 0.f, 0.f, 0.f));
        }
      }
    }
    if (tid == 0 && dep == KS - 1) { arr[0] = 0; arr[gridDim.x] = 0; }
  }
#endif
}
static int tmap_encode(CUtensorMap* tm, CUtensorMapDataType dt, int rank, const void* ptr, const cuuint64_t* dims,
                       const cuuint64_t* strides, const cuuint32_t* box) {
  static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q) != cudaSuccess || !enc) {
      cudaGetLastError();
      enc = nullptr;
      return -20;
    }
  }
  const cuuint32_t es[3] = {1, 1, 1};
  return (int)enc(tm, dt, (cuuint32_t)rank, const_cast<void*>(ptr), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
static int tmap_bf16_2d(CUtensorMap* tm, const void* ptr, uint64_t inner, uint64_t outer, uint32_t box_outer) {
  const cuuint64_t dims[2] = {inner, outer}, strides[1] = {inner * 2};
  const cuuint32_t box[2] = {64, box_outer};
  return tmap_encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box);
}
static_assert(sizeof(CUtensorMap) == sizeof(RqTmap), "CUtensorMap size");
template <int ST, class Reduce, int CKC = 0, int CNB = 0>
static void rq_launch(RqP& p, const at::Tensor& x, const at::Tensor& out, int KS, bool pdl) {
  using C = RqC<ST, Reduce::NT>;
  constexpr int NT = C::NT, CL = Reduce::CLUSTER;
  auto k = rq<ST, Reduce, CKC, CNB>;
  static bool once = false;
  if (!once) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
    once = true;
  }
  RqTmap tx, tr;
  tmap_bf16_2d((CUtensorMap*)&tx, x.data_ptr(), p.K, p.m, NT);
  tmap_bf16_2d((CUtensorMap*)&tr, out.data_ptr(), p.N, p.m, CL ? NT / CL / 2 : NT / 2);
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute attr[2];
  cfg.gridDim = dim3(p.NB, KS); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = C::SMEM;
  dp_launch_attrs(cfg, attr, pdl);
  if constexpr (CL != 0) {
    attr[1].id = cudaLaunchAttributeClusterDimension;
    attr[1].val.clusterDim.x = 1; attr[1].val.clusterDim.y = CL; attr[1].val.clusterDim.z = 1;
    cfg.numAttrs = 2;
  }
  cudaLaunchKernelEx(&cfg, k, p, tx, tr);
}
}
namespace dp_ol {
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
__device__ __forceinline__ void wgmma128(float* a, uint64_t da, uint64_t db) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, 1, 1, 1, 0, 0;"
               : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3]), "+f"(a[4]), "+f"(a[5]), "+f"(a[6]), "+f"(a[7]), "+f"(a[8]), "+f"(a[9]), "+f"(a[10]), "+f"(a[11]), "+f"(a[12]), "+f"(a[13]), "+f"(a[14]), "+f"(a[15]), "+f"(a[16]), "+f"(a[17]), "+f"(a[18]), "+f"(a[19]), "+f"(a[20]), "+f"(a[21]), "+f"(a[22]), "+f"(a[23]), "+f"(a[24]), "+f"(a[25]), "+f"(a[26]), "+f"(a[27]), "+f"(a[28]), "+f"(a[29]),
                   "+f"(a[30]), "+f"(a[31]), "+f"(a[32]), "+f"(a[33]), "+f"(a[34]), "+f"(a[35]), "+f"(a[36]), "+f"(a[37]), "+f"(a[38]), "+f"(a[39]), "+f"(a[40]), "+f"(a[41]), "+f"(a[42]), "+f"(a[43]), "+f"(a[44]), "+f"(a[45]), "+f"(a[46]), "+f"(a[47]), "+f"(a[48]), "+f"(a[49]), "+f"(a[50]), "+f"(a[51]), "+f"(a[52]), "+f"(a[53]), "+f"(a[54]), "+f"(a[55]), "+f"(a[56]), "+f"(a[57]), "+f"(a[58]),
                       "+f"(a[59]), "+f"(a[60]), "+f"(a[61]), "+f"(a[62]), "+f"(a[63])
               : "l"(da), "l"(db));
}
OD void ol_mma64(float* a,uint64_t w,uint64_t x) {
          asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, 0, 0;" : "+f"(a[0]),"+f"(a[1]),"+f"(a[2]),"+f"(a[3]),"+f"(a[4]),"+f"(a[5]),"+f"(a[6]),"+f"(a[7]),"+f"(a[8]),"+f"(a[9]),"+f"(a[10]),"+f"(a[11]),"+f"(a[12]),"+f"(a[13]),"+f"(a[14]),
              "+f"(a[15]),"+f"(a[16]),"+f"(a[17]),"+f"(a[18]),"+f"(a[19]),"+f"(a[20]),"+f"(a[21]),"+f"(a[22]),"+f"(a[23]),"+f"(a[24]),"+f"(a[25]),"+f"(a[26]),"+f"(a[27]),"+f"(a[28]),"+f"(a[29]),"+f"(a[30]),"+f"(a[31]) : "l"(w),"l"(x));
        }
namespace olc {
constexpr int BN = 128, BK = 128, ST = 4;
constexpr int R = 64, CT = 128, TH = CT + 128;
constexpr int AB = 64 * BK * 2, SB = (64 + BN) * BK * 2, IT = 1024 / BK;
constexpr int MAIN = ST * (SB + 16) + 16, EPI = BN * R * 2, SMEM = MAIN > EPI ? MAIN : EPI;
}
__global__ __launch_bounds__(olc::TH) void ol_projection(const __grid_constant__ CUtensorMap tx,
    const uint8_t* w,const __grid_constant__ CUtensorMap to) {
  using namespace olc;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint32_t base=ol_addr(sm),full=base+ST*SB,empty=full+ST*8,lastk=empty+ST*8;
  int tid=threadIdx.x,nt=blockIdx.x,mt=blockIdx.y;
  uint64_t pw,px;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
  auto load=[&](int i, int part) {
    int s=i%ST;
    const int wa=i==IT-1 ? AB/2 : AB;
    const uint8_t* src=w+((long)nt*IT+i)*AB;
    if(part&1) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(full+s*8),"r"(SB-AB+wa) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB),"l"(src),"r"(wa),"r"(full+s*8),"l"(pw) : "memory");
    }
    if(part&2) ol_tma(base+s*SB+AB,&tx,mt*BN,i*(BK/64),full+s*8,px);
    if((part&1) && i==IT-1) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;" :: "r"(lastk),"r"(AB/2) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0],[%1],%2,[%3],%4;" :: "r"(base+s*SB+AB/2),"l"(src+AB/2),"r"(AB/2),"r"(lastk),"l"(pw) : "memory");
    }
  };
  if(tid==CT) {
    #pragma unroll
    for(int s=0;s<ST;s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(full+s*8) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" :: "r"(empty+s*8),"n"(1) : "memory");
    }
    asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(lastk) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i,1);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    #pragma unroll
    for(int i=0;i<ST && i<IT;i++) load(i,2);
  }
  __syncthreads();
  if(tid>=CT) {
    if(tid==CT) {
      #pragma unroll 1
      for(int i=ST;i<IT;i++) {ol_wait(empty+(i%ST)*8,((i/ST)-1)&1);load(i,3);}
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
  } else {
    float a[BN/2];
    #pragma unroll
    for(int j=0;j<BN/2;j++) asm volatile("mov.f32 %0,0f00000000;" : "=f"(a[j]) :: "memory");
    #pragma unroll 1
    for(int i=0;i<IT-1;i++) {
      int s=i%ST;
      ol_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int kk=0;kk<BK/16;kk++) {
        uint64_t aw=ol_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
        uint64_t ax=ol_desc(base+s*SB+AB+(kk/4)*BN*128+(kk%4)*32);
        wgmma128(a,aw,ax);
      }
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      int done=i-1;
      if(done>=0 && done+ST<IT && tid%128==0) ol_arrive(empty+(done%ST)*8);
    }
    {
      constexpr int i=IT-1, s=i%ST;
      ol_wait(full+s*8,(i/ST)&1);
      #pragma unroll
      for(int j=0;j<BN/2;j++) asm volatile("" : "+f"(a[j]) :: "memory");
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
      #pragma unroll
      for(int h=0;h<2;h++) {
        #pragma unroll
        for(int kk=0;kk<BK/16;kk++) {
          if(h==0 && kk==BK/32) ol_wait(lastk,0);
          uint64_t aw=ol_desc(base+s*SB+(kk/4)*8192+(kk%4)*32);
          uint64_t ax=ol_desc(base+s*SB+AB+(kk/4)*BN*128+h*(BN/2)*128+(kk%4)*32);
          ol_mma64(a+h*(BN/4),aw,ax);
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      }
    }
    #pragma unroll
    for(int h=0;h<2;h++) {
      if(h==0) {
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      } else {
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
      }
      #pragma unroll
      for(int j=h*(BN/4);j<(h+1)*(BN/4);j++) asm volatile("" : "+f"(a[j]) :: "memory");
      if(h==0) asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
      #pragma unroll
      for(int j=h*(BN/16);j<(h+1)*(BN/16);j++) {
        __nv_bfloat162 lo=__floats2bfloat162_rn(a[4*j],a[4*j+1]);
        __nv_bfloat162 hi=__floats2bfloat162_rn(a[4*j+2],a[4*j+3]);
        int rb=((tid%128)/32)*16+((tid%16)/8)*8,cb=8*j+(tid%8);
        uint32_t d=base+cb*128+((((rb>>3)^cb)&7)<<4);
        asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0],{%1,%2};" :: "r"(d),"r"(*(uint32_t*)&lo),"r"(*(uint32_t*)&hi) : "memory");
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync 1,%0;" :: "n"(CT) : "memory");
      if(tid==0) {
        asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0,{%1,%2}],[%3];" :: "l"(&to),"r"(nt*R),"r"(mt*BN+h*(BN/2)),"r"(base+h*(BN/2)*128) : "memory");
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
    }
    if(tid==0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
}
static int tmap_encode(CUtensorMap* tm, CUtensorMapDataType dt, int rank, const void* ptr, const cuuint64_t* dims,
                       const cuuint64_t* strides, const cuuint32_t* box) {
  static PFN_cuTensorMapEncodeTiled_v12000 enc = nullptr;
  if (!enc) {
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&enc, 12000, cudaEnableDefault, &q) != cudaSuccess || !enc) {
      cudaGetLastError();
      enc = nullptr;
      return -20;
    }
  }
  const cuuint32_t es[3] = {1, 1, 1};
  return (int)enc(tm, dt, (cuuint32_t)rank, const_cast<void*>(ptr), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                  CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
static int tmap_bf16_2d(CUtensorMap* tm, const void* ptr, uint64_t inner, uint64_t outer, uint32_t box_outer) {
  const cuuint64_t dims[2] = {inner, outer}, strides[1] = {inner * 2};
  const cuuint32_t box[2] = {64, box_outer};
  return tmap_encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box);
}
static int ol_map_x(CUtensorMap* tm, const void* ptr, int m) {
  const cuuint64_t dims[] = {64, uint64_t(m), 16}, stride[] = {2048, 128};
  const cuuint32_t b[] = {64, uint32_t(olc::BN), uint32_t(olc::BK / 64)};
  return tmap_encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, ptr, dims, stride, b);
}
static void launch(const at::Tensor& x, const at::Tensor& w, at::Tensor& out, bool pdl) {
  using namespace olc;
  static bool configured = false;
  if (!configured) {
    cudaFuncSetAttribute(ol_projection, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    configured = true;
  }
  const int m = x.size(0);
  CUtensorMap tx, to;
  ol_map_x(&tx, x.data_ptr(), m);
  tmap_bf16_2d(&to, out.data_ptr(), 8192, m, BN / 2);
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute attr[1];
  cfg.gridDim = dim3(8192 / R, (m + BN - 1) / BN); cfg.blockDim = dim3(TH); cfg.dynamicSmemBytes = SMEM;
  dp_launch_attrs(cfg, attr, pdl);
  cudaLaunchKernelEx(&cfg, ol_projection, tx, (const uint8_t*)w.data_ptr(), to);
}
}
namespace dp_sm2 {
__device__ __forceinline__ uint4 pf_ldx(const __nv_bfloat16* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ unsigned short pf_ldx1(const __nv_bfloat16* p) {
  unsigned short v;
  asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
  return v;
}
#define SMALLM2D __device__ __forceinline__
SMALLM2D int4 smallm2_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
SMALLM2D uint4 smallm2_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}
SMALLM2D uint32_t smallm2_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ unsigned prmt(unsigned a, unsigned b, unsigned s) {
  unsigned d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d;
}
SMALLM2D void smallm2_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <int LAYOUT>
SMALLM2D void smallm2_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t T1, uint32_t* a) {
  if constexpr (LAYOUT == 0) {
    const uint32_t cm = C & 0x77777777u;
    const uint32_t hlo = prmt(T0, T1, cm);
    const uint32_t hhi = prmt(T0, T1, cm >> 16);
    a[0] = prmt(L0, hlo, 0x5140u) | ((C << 12) & 0x80008000u);
    a[1] = prmt(L0, hlo, 0x7362u) | ((C << 8) & 0x80008000u);
    a[2] = prmt(L1, hhi, 0x5140u) | ((C << 4) & 0x80008000u);
    a[3] = prmt(L1, hhi, 0x7362u) | (C & 0x80008000u);
  } else {
    uint32_t rotated;
    asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
    const uint32_t low_high = (C & 0x87878787u) + T0;
    const uint32_t high_high = (rotated & 0x87878787u) + T0;
    a[0] = prmt(L0, low_high, 0x5140u);
    a[1] = prmt(L0, low_high, 0x7362u);
    a[2] = prmt(L1, high_high, 0x5140u);
    a[3] = prmt(L1, high_high, 0x7362u);
  }
}
SMALLM2D uint32_t smallm2_smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
SMALLM2D void smallm2_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
SMALLM2D void smallm2_store(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
constexpr int SMALLM2_NL = 3;
template <int LAYOUT>
SMALLM2D void smallm2_decode(const int4 (&w)[SMALLM2_NL], uint32_t (&A)[16], uint32_t T0, uint32_t T1) {
  smallm2_dec<LAYOUT>(w[0].x, w[0].y, w[2].x, T0, T1, A + 0);
  smallm2_dec<LAYOUT>(w[0].z, w[0].w, w[2].y, T0, T1, A + 4);
  smallm2_dec<LAYOUT>(w[1].x, w[1].y, w[2].z, T0, T1, A + 8);
  smallm2_dec<LAYOUT>(w[1].z, w[1].w, w[2].w, T0, T1, A + 12);
}
SMALLM2D void smallm2_patch(uint32_t (&A)[16], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < 16; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}
template <class Emit>
SMALLM2D void smallm2_reduce(const float4* src, int NI, int P, int PSTR, int tid, int nt, Emit emit) {
  for (int idx = tid; idx < NI; idx += nt) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < P; ++p) smallm2_add4(v, src[(size_t)p * PSTR + idx]);
    emit(idx, v);
  }
}
template <int MT, int ST, int NTMAX, int N, int K, int WR, int WK, int KU, int XLOOP, int CP, int LAYOUT, int ESCW>
__global__ void __launch_bounds__(NTMAX + 32 * ESCW) smallm2_gemv(
    const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, void* __restrict__ outp,
    const uint32_t* __restrict__ esc, uint32_t T0, uint32_t T1,
    const int2* __restrict__ etab, int pmax) {
  constexpr int RT = 1, NL = SMALLM2_NL, m = MT * 8;
  __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(outp);
  extern __shared__ __align__(128) unsigned char smem[];
  const int rawbytes = CP * WR * WK * RT * NL * 512;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nt = WR * WK * 32;
  const int NW = WR * WK, wr = warp % WR, wk = warp / WR;
  const int GX = N / (WR * RT * 16);
  const int G = GX * NW;
  const int by = XLOOP ? blockIdx.y : 0;
  const int gw = (by * GX + blockIdx.x) * NW + warp;
  const int rt0 = (blockIdx.x * WR + wr) * RT;
  const int c0 = (by * WK + wk) * KU;
  constexpr int TOKS = MT * 8, RB_E = WR * RT * 16;
  float* corr = reinterpret_cast<float*>(smem + rawbytes + (size_t)NW * MT * 512);
  uint32_t my_e = 0xFFFFFFFFu;
  if constexpr (ESCW) {
    if (warp == NW) {
      constexpr int SUBS = 32 / TOKS;
      const int2* tb = etab + (size_t)blockIdx.x * pmax;
      int2 mine = make_int2(0, 0);
      if (lane < pmax) mine = __ldg(&tb[lane]);
      const int cnt = __shfl_sync(0xffffffffu, mine.x, 0);
      const int tok = lane & (TOKS - 1), sub = lane / TOKS;
      asm volatile("griddepcontrol.wait;" ::: "memory");
      for (int i = lane; i < RB_E * TOKS; i += 32) corr[i] = 0.f;
      __syncwarp();
      for (int i0 = 1; i0 <= cnt; i0 += SUBS) {
        const int e = i0 + sub;
        int2 en = make_int2(__shfl_sync(0xffffffffu, mine.x, e < 32 ? e : 0), __shfl_sync(0xffffffffu, mine.y, e < 32 ? e : 0));
        if (e >= 32 && e <= cnt) en = __ldg(&tb[e]);
        float c = 0.f;
        int rl = -1;
        if (e <= cnt) {
          c = __bfloat162float(__ushort_as_bfloat16(pf_ldx1(x + (size_t)min(tok, m - 1) * K + (en.x & 0xFFFF)))) * __int_as_float(en.y);
          rl = en.x >> 16;
        }
#pragma unroll
        for (int q = 0; q < SUBS; ++q) {
          if (sub == q && rl >= 0) corr[rl * TOKS + tok] += c;
          __syncwarp();
        }
      }
      asm volatile("bar.arrive 0, %0;" :: "n"(WR * WK * 32 + 32) : "memory");
      return;
    }
  } else {
    my_e = smallm2_lde(esc + (size_t)gw * 32 + lane);
  }
  const int4* wq = wp + (size_t)gw * (RT * NL * 32) + lane;
  const size_t sstride = (size_t)G * (RT * NL * 32);
  const __nv_bfloat16* x0 = x + (size_t)c0 * 64 + (lane & 3) * 16;
  int4* rawring = reinterpret_cast<int4*>(smem);
  auto stage_weights = [&](int slot, int si) {
    if constexpr (CP > 0) {
      if (si < KU) {
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int l = 0; l < NL; ++l) {
            const uint32_t dst = smallm2_smem_u32(rawring + (((slot * NW + warp) * RT + j) * NL + l) * 32 + lane);
            const int4* src = wq + (size_t)si * sstride + (j * NL + l) * 32;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
          }
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
  };
#pragma unroll
  for (int q = 0; q < CP; ++q) stage_weights(q, q);
  int4 w[ST][RT][NL];
  uint4 xv[ST][MT][2];
  auto load = [&](int slot, int s) {
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int l = 0; l < NL; ++l) if constexpr (CP == 0) w[slot][j][l] = smallm2_ldw(wq + (size_t)s * sstride + (j * NL + l) * 32);
    if constexpr (!XLOOP) {
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + s * 64;
        xv[slot][n][0] = smallm2_ldx(xp);
        xv[slot][n][1] = smallm2_ldx(xp + 8);
      }
    }
  };
  if constexpr (!XLOOP) asm volatile("griddepcontrol.wait;" ::: "memory");
#pragma unroll
  for (int s = 0; s < (XLOOP ? 1 : ST); ++s) load(s, s);
  if constexpr (XLOOP != 0) {
    if ((uint32_t)(w[0][0][0].x ^ w[0][0][SMALLM2_NL - 1].w) == 0x9E3779B9u && T0 == 0xFFFFFFFFu) __trap();
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  constexpr bool T2 = MT == 1 && K == 8192;
  float acc[RT][MT][4], acc1[RT][MT][4];
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[j][n][c] = acc1[j][n][c] = 0.f;
  uint32_t nxt = 0xFFFFFFFFu;
  if constexpr (!ESCW) nxt = __shfl_sync(0xffffffffu, my_e, 0);
  int ep = 0;
#pragma unroll (MT == 2 ? 2 : 1)
  for (int i = 0; i < KU; i += ST) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      const int si = i + s;
      if constexpr (CP > 0) {
        asm volatile("cp.async.wait_group %0;" :: "n"(CP - 1) : "memory");
#pragma unroll
        for (int j = 0; j < RT; ++j)
#pragma unroll
          for (int l = 0; l < NL; ++l) {
            const uint32_t src = smallm2_smem_u32(rawring + ((((si % CP) * NW + warp) * RT + j) * NL + l) * 32 + lane);
            int4& v = w[s][j][l];
            asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(src) : "memory");
          }
      }
      uint32_t b[MT][8];
#pragma unroll
      for (int n = 0; n < MT; ++n) {
        if constexpr (XLOOP) {
          const __nv_bfloat16* xp = x0 + (size_t)min(n * 8 + (lane >> 2), m - 1) * K + si * 64;
          uint4 u = smallm2_ldx(xp), v = smallm2_ldx(xp + 8);
          b[n][0]=u.x; b[n][1]=u.y; b[n][2]=u.z; b[n][3]=u.w;
          b[n][4]=v.x; b[n][5]=v.y; b[n][6]=v.z; b[n][7]=v.w;
        } else {
          b[n][0] = xv[s][n][0].x; b[n][1] = xv[s][n][0].y; b[n][2] = xv[s][n][0].z; b[n][3] = xv[s][n][0].w;
          b[n][4] = xv[s][n][1].x; b[n][5] = xv[s][n][1].y; b[n][6] = xv[s][n][1].z; b[n][7] = xv[s][n][1].w;
        }
      }
      uint32_t A[RT][16];
#pragma unroll
      for (int j = 0; j < RT; ++j) smallm2_decode<LAYOUT>(w[s][j], A[j], T0, T1);
      if constexpr (CP > 0) stage_weights(si % CP, si + CP);
      if (si + ST < KU) load(s, si + ST);
#pragma unroll
      for (int j = 0; j < RT; ++j) {
        const uint32_t useq = (uint32_t)(si * RT + j);
        if ((nxt >> 18) == useq) {
          do {
            if (lane == (int)((nxt >> 13) & 31u)) smallm2_patch(A[j], nxt);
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
          for (int q = 0; q < 4; ++q) smallm2_mma(T2 && (q & 1) ? acc1[j][n] : acc[j][n], A[j] + 4 * q, b[n][2 * q], b[n][2 * q + 1]);
      if constexpr (XLOOP) if (s + 1 < ST) load(s + 1, s + 1);
    }
  }
  if constexpr (T2)
#pragma unroll
    for (int j = 0; j < RT; ++j)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[j][0][c] += acc1[j][0][c];
  if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int RB = WR * RT * 16;
  const int row0 = blockIdx.x * RB;
  auto emit = [&](int idx, float4 v) {
    const int ln = idx & 31, rest = idx >> 5, n = rest % MT, tile = rest / MT;
    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = n * 8 + 2 * (ln & 3) + (c & 1);
      const int row = row0 + tile * 16 + (ln >> 2) + 8 * (c >> 1);
      if constexpr (ESCW) {
        if (tok < m) smallm2_store(out + (size_t)tok * N + row, vv[c] + corr[(row - row0) * TOKS + tok]);
      } else {
        if (tok < m) smallm2_store(out + (size_t)tok * N + row, vv[c]);
      }
    }
  };
  float4* part = reinterpret_cast<float4*>(smem + rawbytes);
  const int NI = WR * RT * MT * 32;
#pragma unroll
  for (int j = 0; j < RT; ++j)
#pragma unroll
    for (int n = 0; n < MT; ++n)
      part[((size_t)warp * RT * MT + j * MT + n) * 32 + lane] = make_float4(acc[j][n][0], acc[j][n][1], acc[j][n][2], acc[j][n][3]);
  if constexpr (ESCW) asm volatile("bar.sync 0, %0;" :: "n"(WR * WK * 32 + 32) : "memory");
  else __syncthreads();
  smallm2_reduce(part, NI, WK, NI, tid, nt, emit);
}
static void launch(const at::Tensor& wp, const at::Tensor& x, at::Tensor& out, const at::Tensor& etab, int pmax, int64_t t01, bool pdl) {
  constexpr int MT = 1, ST = 2, NTMAX = 512, N = 8192, K = 1024, WR = 2, WK = 8, KU = 2, XLOOP = 1, CP = 0, LAYOUT = 0, ESCW = 1;
  auto kern = smallm2_gemv<MT, ST, NTMAX, N, K, WR, WK, KU, XLOOP, CP, LAYOUT, ESCW>;
  constexpr int NW = WR * WK, nt = NW * 32, RB = WR * 16;
  const size_t sm = (size_t)NW * MT * 512 + (size_t)RB * MT * 8 * 4;
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute attr[1];
  cfg.gridDim = dim3(N / RB); cfg.blockDim = dim3(nt + 32 * ESCW); cfg.dynamicSmemBytes = sm;
  dp_launch_attrs(cfg, attr, pdl);
  cudaLaunchKernelEx(&cfg, kern, (const int4*)wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (void*)out.data_ptr(),
                     (const uint32_t*)etab.data_ptr(), (uint32_t)(t01 & 0xffffffff), (uint32_t)((uint64_t)t01 >> 32),
                     (const int2*)etab.data_ptr(), pmax);
}
}
void dx_xa(at::Tensor x, at::Tensor W, at::Tensor rsc, at::Tensor eoff, at::Tensor etab, at::Tensor out, int64_t pdl) {
  dp_xa::launch<4, 2, 256, 3, 2, true>(x, W, rsc, eoff, etab, out, pdl != 0);
}
void dx_olayer(at::Tensor x, at::Tensor w, at::Tensor out, int64_t pdl) { dp_ol::launch(x, w, out, pdl != 0); }
void dx_rq(at::Tensor W, at::Tensor x, at::Tensor out, at::Tensor esc2, int64_t KS, int64_t Tb, int64_t capt, int64_t pdl) {
  using namespace dp_rq;
  RqP p = {};
  p.W = (const uint8_t*)W.data_ptr(); p.esc2 = (const uint32_t*)esc2.data_ptr();
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.m = (int)x.size(0); p.K = (int)x.size(1); p.N = (int)out.size(1); p.KC = (int)W.size(1); p.NB = (int)W.size(0);
  p.Tb = (uint32_t)(Tb & 0xffffffff);
  if (capt == 8) rq_launch<5, RqEsc8<RqClusterReduce>, 64, 64>(p, x, out, (int)KS, pdl != 0);
  else rq_launch<5, RqClusterReduce, 64, 64>(p, x, out, (int)KS, pdl != 0);
}
void dx_smallm2(at::Tensor wp, at::Tensor x, at::Tensor out, at::Tensor etab, int64_t pmax, int64_t t01, int64_t pdl) {
  dp_sm2::launch(wp, x, out, etab, (int)pmax, t01, pdl != 0);
}
""",
}
DENSE_PICK = {
    "qkv_gate": ((113, 128, "addnt", "cublas"), (185, 200, "wt", "cublas"), (209, 240, "wt", "cublaslt"),
                 (241, 272, "nt", "cublaslt"), (273, 304, "wt", "cublas"), (353, 448, "nt", "cublaslt")),
    "pooler": ((257, 272, "wt", "cublas"), (273, 304, "nt", "cublaslt"),
               (305, 352, "wt", "cublaslt"), (353, 448, "wt", "cublaslt")),
    "unpooler": ((185, 200, "nt", "cublaslt"), (209, 240, "nt", "cublaslt"), (273, 304, "nt", "cublaslt")),
    "router_pool": ((105, 128, "nt", "cublaslt"), (185, 200, "nt", "cublaslt"), (209, 240, "wt", "cublaslt"),
                    (384, 448, "nt", "cublas")),
}
LT_PINS = (
    ("qkv_gate", 256, 256, [66, 124, 35, 1, 0, 1, 0, 0, 2], 0),
    ("o", 128, 128, [66, 17, 35, 1, 0, 1, 6, 0, 2], 0),
    ("o", 256, 256, [66, 20, 35, 1, 0, 0, 12, 0, 3], 0),
    ("unpooler", 256, 256, [66, 20, 35, 1, 0, 0, 4, 0, 5], 1),
)
XA_ROUTES = {('pooler', 32): (2, 4, 2, 256, 4, 2, 2, 0), ('pooler', 16): (2, 4, 2, 256, 4, 2, 1, 0), ('pooler', 8): (2, 4, 2, 256,
    4, 2, 1, 0), ('unpooler', 16): (2, 4, 2, 256, 4, 2, 1, 1), ('unpooler', 32): (2, 4, 2, 256, 2, 2, 2, 1), ('o', 16): (2, 4, 2, 256, 2, 2, 1, 1), ('o', 32): (2, 4,
    2, 256, 2, 2, 2, 1)}
DX_ROUTES = {("unpooler", 32): "xa", ("unpooler", 128): "rqcl", ("o", 128): "olayer", ("o", 8): "smallm2"}
XA_QKV = {('qkv_gate', 8): (3, 4, 4, 512, 4, 2, 1, 0, 1), ('qkv_gate', 16): (3, 4, 4, 512, 4, 2, 1, 0, 1), ('qkv_gate', 32): (3, 4, 4, 512, 4, 2, 2, 0, 1)}
XAPDL_CELLS = frozenset({("qkv_gate", 16), ("o", 16), ("unpooler", 16), ("o", 32), ("pooler", 16), ("unpooler", 32)})
POOL1_CELLS = frozenset({(1, 1, True), (1, 1, False), (1, 8, True), (1, 8, False), (32, 1, True), (32, 1, False)})
XA3D_OFF_CELLS = (("qkv_gate", 8), ("pooler", 16), ("pooler", 8))
O_L2PF_CELLS = frozenset({(16, 1, True)})
EL_T = frozenset(range(9, 57))
BR_T = frozenset(range(9, 17))
F3M_T = frozenset((16,))
C8MM_T = frozenset(range(9, 17))
H118_BR_T = frozenset(range(9, 17))
AL_T = frozenset(range(25, 57))
B1_T = frozenset((1, 2, 3, 4))
B1XS_T = frozenset((8,))
B1P_T = frozenset((5, 6, 7, 8))
PT_T = frozenset((32, 128, 256))
NG_T = frozenset((32, 256))
WG_T = frozenset((32,))
TK_CELLS = frozenset(((16, 8), (32, 8)))
RKS_T = frozenset((128,))
RF_T = frozenset((128,))
T32_FOLD_T = frozenset((32,))
PG_T = (frozenset((32,)))
NN_T = frozenset((256,))
RTO_T = frozenset((256,))
BCP_T = frozenset((256,))
TAIL_SPLIT_T = frozenset((128, 256))
T256F_CELLS = frozenset(((32, 8),))
NH_KEYS = frozenset([(1, 1, False), (1, 1, True), (1, 8, False)])
RTR_ZERO_CELLS = frozenset(((16, 1),))
RPBIG_BANDS = ((105, 128), (192, 256), (384, 1 << 30))
VENDORED_SHAPES = frozenset([(False, False, 1), (False, False, 16), (False, False, 32), (False, True, 1), (False, True, 16), (False,
    True, 32), (True, False, 1), (True, True, 1), (True, True, 16), (True, True, 32)])
HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
ROUTER_FP32_MAX_TOKENS = 8
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0
FP8_MAX = tl.constexpr(448.0)
@triton.jit
def _pre_expert_norm_kernel(X, W, Y, eps, stride_x, N: tl.constexpr, USE_PDL: tl.constexpr):
  _route_norm_part(X, W, Y, eps, stride_x, tl.program_id(0), N, USE_PDL)
def _pre_expert_norm(x, w):
  out = torch.empty((x.shape[0], D_EXPERT), dtype=torch.bfloat16, device=x.device)
  _pre_expert_norm_kernel[(x.shape[0],)](x, w, out, RMS_EPS, x.stride(0), N=D_EXPERT, USE_PDL=USE_PDL, num_warps=4,
                                         launch_pdl=USE_PDL)
  return out
@triton.jit
def _qk_norm_kv_store_kernel(QKV, Q_OUT, POS, COS_SIN, K_CACHE, V_CACHE, CACHE_LOC, K_SCALE, V_SCALE, eps,
                             stride_qkv, n_rows, NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr,
                             D: tl.constexpr, BD: tl.constexpr, BLOCK_M: tl.constexpr, HAS_ROPE: tl.constexpr,
                             USE_PDL: tl.constexpr):
  if USE_PDL:
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
  rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
  row_mask = rows < n_rows
  cols = tl.arange(0, BD)
  mask = row_mask[:, None] & (cols < D)[None, :]
  HEADS: tl.constexpr = NUM_Q_HEADS + 2 * NUM_KV_HEADS
  token = rows // HEADS
  head = rows % HEADS
  is_q = head < NUM_Q_HEADS
  is_k = (head >= NUM_Q_HEADS) & (head < NUM_Q_HEADS + NUM_KV_HEADS)
  is_v = head >= NUM_Q_HEADS + NUM_KV_HEADS
  src = token * stride_qkv + head * D
  raw = tl.load(QKV + src[:, None] + cols[None, :], mask=mask, other=0.0)
  x = raw.to(tl.float32)
  var = tl.sum(tl.where(mask, x * x, 0.0), axis=1) / D
  rstd = tl.rsqrt(var + eps)
  x = x * rstd[:, None]
  if HAS_ROPE:
    x = x.to(QKV.dtype.element_ty).to(tl.float32)
    xp = tl.load(QKV + src[:, None] + (cols ^ 1)[None, :], mask=mask, other=0.0).to(tl.float32)
    xp = (xp * rstd[:, None]).to(QKV.dtype.element_ty).to(tl.float32)
    pos = tl.load(POS + token, mask=row_mask, other=0).to(tl.int64)
    freq = cols // 2
    cos = tl.load(COS_SIN + pos[:, None] * D + freq[None, :], mask=mask, other=1.0)
    sin = tl.load(COS_SIN + pos[:, None] * D + D // 2 + freq[None, :], mask=mask, other=0.0)
    x = tl.where((cols % 2 == 0)[None, :], x * cos - xp * sin, xp * sin + x * cos)
  x = x.to(QKV.dtype.element_ty).to(tl.float32)
  kv = tl.where(is_v[:, None], raw.to(tl.float32), x)
  ks = tl.load(K_SCALE)
  vs = tl.load(V_SCALE)
  kv = tl.math.div_rn(kv, tl.where(is_v, vs, ks)[:, None]).to(QKV.dtype.element_ty).to(tl.float32)
  kv = tl.minimum(tl.maximum(kv, -FP8_MAX), FP8_MAX)
  loc = tl.load(CACHE_LOC + token, mask=row_mask, other=0).to(tl.int64)
  kv_head = tl.where(is_v, head - NUM_Q_HEADS - NUM_KV_HEADS, head - NUM_Q_HEADS)
  kv_dst = loc * (NUM_KV_HEADS * D) + kv_head * D
  tl.store(K_CACHE + kv_dst[:, None] + cols[None, :], kv, mask=mask & is_k[:, None])
  tl.store(V_CACHE + kv_dst[:, None] + cols[None, :], kv, mask=mask & is_v[:, None])
  q_dst = tl.where(is_q, (token * NUM_Q_HEADS + head) * D, 0)
  tl.store(Q_OUT + q_dst[:, None] + cols[None, :], x, mask=mask & is_q[:, None])
@triton.jit
def _tile(q, k, v, t, pos, end, m_i, l_i, acc, scale, MASK: tl.constexpr, WINDOW: tl.constexpr):
  sc = tl.dot(q, tl.trans(k))
  if MASK:
    valid = (t < end)[None, :] & (t[None, :] <= pos[:, None])
    if WINDOW > 0:
      valid = valid & (t[None, :] > pos[:, None] - WINDOW)
    sc = tl.where(valid, sc, float("-inf"))
  m_new = tl.maximum(m_i, tl.max(sc, 1))
  ms = m_new * scale
  alpha = tl.exp2((m_i - m_new) * scale)
  p = tl.exp2(sc * scale - ms[:, None])
  l_i = l_i * alpha + tl.sum(p, 1)
  pv = tl.dot((p * 16384.0).to(tl.float16), v.to(tl.float16))
  acc_new = acc * alpha[:, None] + pv
  return m_new, l_i, acc_new
@triton.jit
def _load_kv(K_CACHE, V_CACHE, pt, t, end, kv0, cols, HKV: tl.constexpr, PS: tl.constexpr, D: tl.constexpr):
  page = tl.load(pt + t // PS, mask=t < end, other=0)
  off = (page.to(tl.int64) * PS + t % PS)[:, None] * (HKV * D) + kv0 + cols[None, :]
  k = tl.load(K_CACHE + off, mask=(t < end)[:, None], other=0.0)
  v = tl.load(V_CACHE + off, mask=(t < end)[:, None], other=0.0)
  return k, v
@triton.jit
def _attn_split_kernel(Q, K_CACHE, V_CACHE, PAGE_TABLE, CACHE_SEQLENS, K_SCALE, V_SCALE, MID_O, MID_LSE,
                       qk_scale, stride_pt, HQ, NSPLIT, HKV: tl.constexpr, L: tl.constexpr, G: tl.constexpr,
                       KVH: tl.constexpr, M: tl.constexpr, PS: tl.constexpr, WINDOW: tl.constexpr,
                       BLOCK_N: tl.constexpr, D: tl.constexpr, USE_PDL: tl.constexpr):
  b = tl.program_id(0)
  s = tl.program_id(1)
  kvh0 = tl.program_id(2) * KVH
  rows = tl.arange(0, M)
  h = rows // (G * L)
  g = (rows // L) % G
  j = rows % L
  row_ok = rows < KVH * G * L
  cols = tl.arange(0, KVH * D)
  qhead = (kvh0 + h) * G + g
  total = tl.load(CACHE_SEQLENS + b)
  seq = total - L
  lo = 0
  if WINDOW > 0:
    lo = tl.maximum(seq - WINDOW + 1, 0)
  chunk = tl.cdiv(tl.cdiv(total - lo, NSPLIT), BLOCK_N) * BLOCK_N
  start = lo + s * chunk
  end = tl.minimum(start + chunk, total)
  t = start + tl.arange(0, BLOCK_N)
  page0 = tl.load(PAGE_TABLE + b * stride_pt + t // PS, mask=t < end, other=0)
  if USE_PDL:
    tl.extra.cuda.gdc_wait()
  q_mask = row_ok[:, None] & ((cols // D)[None, :] == h[:, None])
  q_off = ((b * L + j) * HQ + qhead)[:, None] * D + (cols % D)[None, :]
  q = tl.load(Q + q_off, mask=q_mask, other=0.0)
  pos = seq + j
  scale = qk_scale * tl.load(K_SCALE) * 1.4426950408889634
  m_i = tl.full([M], -1e30, tl.float32)
  l_i = tl.zeros([M], tl.float32)
  acc = tl.zeros([M, KVH * D], tl.float32)
  pt = PAGE_TABLE + b * stride_pt
  kv0 = kvh0 * D
  if L > 1:
    safe_lo = 0
    if WINDOW > 0:
      safe_lo = tl.maximum(seq + L - WINDOW, 0)
    safe_hi = tl.minimum(seq + 1, end)
    mid_lo = tl.minimum(start + tl.cdiv(tl.maximum(safe_lo - start, 0), BLOCK_N) * BLOCK_N, end)
    mid_hi = tl.maximum(tl.minimum(start + tl.maximum(safe_hi - start, 0) // BLOCK_N * BLOCK_N, end), mid_lo)
    for t0 in range(start, mid_lo, BLOCK_N):
      t = t0 + tl.arange(0, BLOCK_N)
      k, v = _load_kv(K_CACHE, V_CACHE, pt, t, end, kv0, cols, HKV, PS, D)
      m_i, l_i, acc = _tile(q, k, v, t, pos, end, m_i, l_i, acc, scale, True, WINDOW)
    t = mid_lo + tl.arange(0, BLOCK_N)
    page = tl.load(pt + t // PS, mask=t < mid_hi, other=0)
    for t0 in range(mid_lo, mid_hi, BLOCK_N):
      t = t0 + tl.arange(0, BLOCK_N)
      tn = t + BLOCK_N
      page_next = tl.load(pt + tn // PS, mask=tn < mid_hi, other=0)
      off = (page.to(tl.int64) * PS + t % PS)[:, None] * (HKV * D) + kv0 + cols[None, :]
      k = tl.load(K_CACHE + off)
      v = tl.load(V_CACHE + off)
      m_i, l_i, acc = _tile(q, k, v, t, pos, end, m_i, l_i, acc, scale, False, WINDOW)
      page = page_next
    for t0 in range(mid_hi, end, BLOCK_N):
      t = t0 + tl.arange(0, BLOCK_N)
      k, v = _load_kv(K_CACHE, V_CACHE, pt, t, end, kv0, cols, HKV, PS, D)
      m_i, l_i, acc = _tile(q, k, v, t, pos, end, m_i, l_i, acc, scale, True, WINDOW)
  else:
    page = page0
    for t0 in range(start, end, BLOCK_N):
      t = t0 + tl.arange(0, BLOCK_N)
      tn = t + BLOCK_N
      page_next = tl.load(pt + tn // PS, mask=tn < end, other=0)
      off = (page.to(tl.int64) * PS + t % PS)[:, None] * (HKV * D) + kv0 + cols[None, :]
      k = tl.load(K_CACHE + off, mask=(t < end)[:, None], other=0.0)
      v = tl.load(V_CACHE + off, mask=(t < end)[:, None], other=0.0)
      m_i, l_i, acc = _tile(q, k, v, t, pos, end, m_i, l_i, acc, scale, True, WINDOW)
      page = page_next
  if USE_PDL:
    tl.extra.cuda.gdc_launch_dependents()
  l_safe = tl.where(l_i > 0, l_i, 1.0)
  acc = acc * (1.0 / 16384.0)
  o = acc / l_safe[:, None] * tl.load(V_SCALE)
  o = tl.where((l_i > 0)[:, None], o, 0.0)
  lse = tl.where(l_i > 0, m_i * scale + tl.log2(l_safe), float("-inf"))
  dst = ((b * L + j) * HQ + qhead) * NSPLIT + s
  tl.store(MID_O + dst[:, None] * D + (cols % D)[None, :], o, mask=q_mask)
  tl.store(MID_LSE + dst, lse, mask=row_ok)
@triton.jit
def _merge_norm_gate_kernel(MID_O, MID_LSE, QKV, OUT, stride_qkv, gate_off, eps, HQ, NSPLIT,
                            SP: tl.constexpr, D: tl.constexpr, USE_PDL: tl.constexpr, TRIG: tl.constexpr = False,
                            SKIP_EMPTY: tl.constexpr = False, FAST_MATH: tl.constexpr = False):
  tok = tl.program_id(0)
  head = tl.program_id(1)
  sp = tl.arange(0, SP)
  cols = tl.arange(0, D)
  base = (tok * HQ + head) * NSPLIT
  gate = tl.load(QKV + tok * stride_qkv + gate_off + head * D + cols).to(tl.float32)
  if USE_PDL:
    tl.extra.cuda.gdc_wait()
    if TRIG:
      tl.extra.cuda.gdc_launch_dependents()
  lse = tl.load(MID_LSE + base + sp, mask=sp < NSPLIT, other=float("-inf"))
  w = tl.where(lse > float("-inf"), tl.exp2(lse - tl.max(lse, 0)), 0.0)
  keep = (sp < NSPLIT) & (lse > float("-inf")) if SKIP_EMPTY else sp < NSPLIT
  part = tl.load(MID_O + (base + sp)[:, None] * D + cols[None, :], mask=keep[:, None], other=0.0).to(tl.float32)
  if FAST_MATH:
    sum_w = tl.sum(w, 0)
    rcp_w = tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=f,f", [sum_w], dtype=tl.float32, is_pure=True, pack=1)
    o = tl.where(sum_w > 0, tl.sum(w[:, None] * part, 0) * rcp_w, 0.0)
  else:
    o = tl.where(tl.sum(w, 0) > 0, tl.sum(w[:, None] * part, 0) / tl.sum(w, 0), 0.0)
  o = o.to(tl.bfloat16).to(tl.float32)
  rstd = tl.rsqrt(tl.sum(o * o, 0) / D + eps)
  if FAST_MATH:
    gate_w = 0.5 * tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [0.5 * gate], dtype=tl.float32, is_pure=True, pack=1) + 0.5
    tl.store(OUT + (tok * HQ + head) * D + cols, (o * rstd * gate_w).to(tl.bfloat16))
  else:
    tl.store(OUT + (tok * HQ + head) * D + cols, (o * rstd * tl.sigmoid(gate)).to(tl.bfloat16))
def _split_kv_attention(data, q, qkv, fold=False):
  cfg = data["config"]
  batch, length = cfg["batch"], cfg["q_len"]
  hq, hkv, d, ps = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
  window = cfg["window"]
  device = qkv.device
  tokens = batch * length
  kvh = 2 if hkv % 2 == 0 and length == 1 else 1
  band = _slide_band(length > 1, batch) if window and hq == 16 and hkv == 2 else None
  if band is not None:
    kvh = band[5]
  groups = hq // hkv
  m = max(16, triton.next_power_of_2(kvh * groups * length))
  page_table = data["page_table"]
  max_ctx = page_table.shape[1] * ps
  if window:
    max_ctx = min(max_ctx, window + length - 1)
  ctas = batch * (hkv // kvh)
  verify_full_small = length > 1 and not window and batch < VERIFY_FULL_SMALL_BATCH
  cps, block_n, warps, stages, maxnreg = (VERIFY_FULL_SMALL if verify_full_small
                                          else TUNE[(length > 1, window > 0)])
  if not window and length == 1 and batch < FULL_DECODE_W4_BATCH:
    warps = 4
  if band is not None:
    cps, block_n, warps, stages, maxnreg = band[:5]
  min_chunk = MIN_CHUNK_WINDOW if window else MIN_CHUNK
  if band is not None and len(band) > 7:
    min_chunk = band[7]
  slots = cps * _sms(device)
  target = triton.cdiv(slots, ctas) if window or verify_full_small else slots // ctas
  if not window and length > 1 and VF1_BATCH[0] <= batch <= VF1_BATCH[1]:
    target = slots // ctas
  if band is not None and band[6] == "floorfix":
    target = max(1, slots // ctas)
  nsplit = max(1, min(target, triton.cdiv(max_ctx, min_chunk), MAX_SPLITS))
  if band is not None and band[6] != "ceil":
    nsplit = triton.cdiv(max_ctx, triton.cdiv(triton.cdiv(max_ctx, nsplit), block_n) * block_n)
  if not window and length == 1:
    kcap = triton.cdiv(max_ctx, TRI_KEYS_PER_SPLIT)
    if kcap > nsplit:
      nsplit = max(1, min(triton.cdiv(kcap * ctas, slots) * slots // ctas, MAX_SPLITS))
  vfull = (length == 8 and not window and VFULL_BATCH[0] <= batch <= VFULL_BATCH[1] and d == 64 and groups == 8
           and hkv % 2 == 0 and ps & (ps - 1) == 0)
  _tw = _tws = _ws = 0
  if vfull:
    _vn, _vd = _VF["cps"] * _sms(device), batch * (hkv // 2)
    _vsp = _vn // _vd
    _vkey = triton.cdiv(max_ctx, AVC_KEYS_PER_SPLIT if batch <= AVC_KEYS_MAX_BATCH else AVC_KEYS_PER_SPLIT_HI)
    if _vkey > _vsp:
      _vsp = triton.cdiv(_vkey * _vd, _vn) * _vn // _vd
    nsplit = max(1, min(_vsp, triton.cdiv(max_ctx, MIN_CHUNK), MAX_SPLITS))
    _ws = USE_PDL and batch in WS_BATCH
    _tl = None if _ws else AVC_TAIL.get(batch, AVC_TAIL_DEFAULT if batch >= AVC_TAIL_MIN_BATCH else None)
    if USE_PDL and _tl and _tl[0]:
      _s2 = min(255, MAX_SPLITS - nsplit, _tl[0] if _tl[0] > 0 else max(1, nsplit * -_tl[0] // 2))
      if _s2 > 0:
        nsplit += _s2
        _tw = (_s2 | _tl[1] << 8) << 16
    if batch in STATIC_CELLS and _VF["cps"] >= 2 and hkv == 2 and not _tw:
      nsplit = STATIC_CELLS[batch]
      _tws = (0x8000 | (2 * _sms(device)) | batch << 16) << 16
    if fold and _ws and batch == 32:
      _tw = _sms(device) << 32
  mid_o, mid_lse = _split_ws(tokens, hq, nsplit, d, device)
  if fold and _ws:
    _vfold_run(data, qkv, nsplit, ps | _tw | _tws, mid_o, mid_lse)
  elif vfull:
    (_VF["ext"].vfullh if _ws else _VF["ext"].vfull)(WS_BATCH[batch] if _ws else (8 if _tw else int(USE_PDL)),
                                                     q.data_ptr(), data["k_cache"].data_ptr(), data["v_cache"].data_ptr(),
                                                     page_table.data_ptr(),
                     data["cache_seqlens"].data_ptr(), data["k_scale"].data_ptr(), data["v_scale"].data_ptr(),
                     mid_o.data_ptr(), mid_lse.data_ptr(), cfg["sm_scale"] * cfg["qk_scale_factor"], page_table.stride(0),
                     batch, hq, hkv, nsplit, ps | _tw | _tws, torch.cuda.current_stream(device).cuda_stream, 0)
  else:
    _attn_split_kernel[(batch, nsplit, hkv // kvh)](
      q, data["k_cache"], data["v_cache"], page_table, data["cache_seqlens"], data["k_scale"], data["v_scale"],
      mid_o, mid_lse, cfg["sm_scale"] * cfg["qk_scale_factor"], page_table.stride(0), hq, nsplit,
      HKV=hkv, L=length, G=groups, KVH=kvh, M=m, PS=ps, WINDOW=window, BLOCK_N=block_n, D=d,
      USE_PDL=USE_PDL, num_warps=warps, num_stages=stages, launch_pdl=USE_PDL,
      **({} if maxnreg is None else {"maxnreg": maxnreg}))
  trig = (length == 1 and batch <= MERGE_TRIG_MAX_DECODE_BATCH) or (bool(window) and length == 8 and batch == 1)
  return _merge_out(mid_o, mid_lse, qkv, cfg, nsplit, trig, bool(_tws), vfull)
def _split_ws(tokens, hq, nsplit, d, device):
  return (torch.empty((tokens, hq, nsplit, d), dtype=torch.float32, device=device),
          torch.empty((tokens, hq, nsplit), dtype=torch.float32, device=device))
def _merge_out(mid_o, mid_lse, qkv, cfg, nsplit, trig, skip_empty=False, fast_math=False):
  hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
  tokens = mid_o.shape[0]
  out = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=qkv.device)
  _merge_norm_gate_kernel[(tokens, hq)](
      mid_o, mid_lse, qkv, out, qkv.stride(0), (hq + 2 * hkv) * d, RMS_EPS, hq, nsplit,
      SP=triton.next_power_of_2(nsplit), D=d, USE_PDL=USE_PDL, num_warps=1 if nsplit <= MERGE_W1_MAX else 8,
      TRIG=trig, SKIP_EMPTY=skip_empty, FAST_MATH=fast_math, launch_pdl=USE_PDL)
  return out
MIN_CHUNK = 128
MIN_CHUNK_WINDOW = 64
TUNE = {(False, False): (8, 64, 2, 3, None), (False, True): (2, 64, 4, 2, None),
        (True, False): (4, 64, 4, 3, 128), (True, True): (2, 64, 4, 3, None)}
VERIFY_FULL_SMALL_BATCH = 8
VERIFY_FULL_SMALL = (2, 128, 4, 3, None)
MERGE_W1_MAX = 64
MERGE_TRIG_MAX_DECODE_BATCH = 2
FULL_DECODE_W4_BATCH = 2
VF1_BATCH = (5, 7)
SLIDE_BANDS = (
    (False, 1, 1, (2, 32, 4, 2, None, 2, "ceil", 32)),
    (False, 9, 12, (3, 64, 4, 2, None, 2, "floorfix")),
    (False, 13, 16, (6, 64, 2, 3, None, 2, "floorfix")),
    (False, 17, 40, (3, 64, 4, 2, None, 2, "floorfix")),
    (True, 1, 7, (4, 64, 4, 1, None, 1, "ceil")),
    (True, 8, 47, (3, 64, 4, 3, None, 1, "floorfix")),
)
def _slide_band(verify, batch):
  return next((c for v, lo, hi, c in SLIDE_BANDS if v == verify and lo <= batch <= hi), None)
USE_PDL = True
MAX_SPLITS = 256
_SMS = {}
def _sms(device):
  if device not in _SMS:
    _SMS[device] = torch.cuda.get_device_properties(device).multi_processor_count
  return _SMS[device]
def _post_norm_sum(y, scores, norm_w, ids):
  tokens, topk, hidden = y.shape
  out = torch.empty((tokens, hidden), dtype=y.dtype, device=y.device)
  _post_expert_norm_weighted_sum_kernel[(tokens,)](
      y, norm_w, scores, out, ids, TOPK=topk, H=hidden, eps=POST_NORM_EPS, APPLY_NORM=True,
      HAS_WEIGHT=True, WEIGHT_FIRST=True, HAS_IDS=True, BLOCK_H=triton.next_power_of_2(hidden),
      num_warps=8 if hidden >= 4096 else 4, num_stages=2)
  return out
@triton.jit
def _router_partial_kernel(x_ptr, w_ptr, part_ptr, T, K: tl.constexpr, E: tl.constexpr,
                           BLOCK_T: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_K: tl.constexpr):
  e = tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)
  s = tl.program_id(1)
  k = s * BLOCK_K + tl.arange(0, BLOCK_K)
  w = tl.load(w_ptr + e[:, None] * K + k[None, :])
  for t in tl.static_range(BLOCK_T):
    x = tl.load(x_ptr + t * K + k, mask=(k < K) & (t < T), other=0.0)
    tl.store(part_ptr + (s * BLOCK_T + t) * E + e, tl.sum(w * x[None, :], axis=1))
@triton.jit
def _router_reduce_kernel(part_ptr, out_ptr, E: tl.constexpr, SPLITS: tl.constexpr, BLOCK_T: tl.constexpr):
  t = tl.program_id(0)
  e = tl.arange(0, E)
  acc = tl.zeros([E], dtype=tl.float32)
  for s in tl.static_range(SPLITS):
    acc += tl.load(part_ptr + (s * BLOCK_T + t) * E + e)
  tl.store(out_ptr + t * E + e, acc)
_T = WarpSplitKTactic
WSK_PLAN = {
    (2304, 8192): {8: _T(16, 8, 256, 6, 2), 16: _T(32, 16, 256, 6, 2), 32: _T(32, 32, 256, 6, 2)},
    (8192, 1024): {4: _T(16, 8, 128, 4, 1), 8: _T(16, 8, 256, 2, 2), 16: _T(32, 16, 128, 4, 2)},
    (4096, 8192): {8: _T(16, 8, 256, 7, 2), 16: _T(32, 16, 256, 4, 2), 32: _T(32, 32, 256, 4, 2)},
    (1024, 4096): {8: _T(16, 8, 256, 7, 2)},
    (8192, 4096): {16: _T(32, 16, 256, 4, 2)},
}
_WSK_FNS = {}
def _dyn(t):
  return from_dlpack(t, assumed_align=32).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1))
def _wsk_build(w, tactic, out_dtype=torch.bfloat16):
  m0 = tactic.token_tile
  a = torch.zeros((m0, w.shape[1]), dtype=torch.bfloat16, device=w.device)
  out = torch.empty((m0, w.shape[0]), dtype=out_dtype, device=w.device)
  return _wsk_mod.cute_ext.compile(
      _wsk_mod.CpAsyncWarpSplitKKernel(tactic, USE_PDL, False), from_dlpack(w, assumed_align=32), _dyn(a),
      from_dlpack(out[0], assumed_align=32), _dyn(out),
      _wsk_mod._cuda.CUstream(torch.cuda.current_stream().cuda_stream))
def _dynv(t):
  return from_dlpack(t, assumed_align=32).mark_layout_dynamic(leading_dim=1)
_PAD_BUFS = {}
def _wsk_build_padded(w, tactic, buf):
  a = torch.zeros((tactic.token_tile, w.shape[1]), dtype=torch.bfloat16, device=w.device)
  out = buf[:tactic.token_tile, :w.shape[0]]
  return _wsk_mod.cute_ext.compile(
      _wsk_mod.CpAsyncWarpSplitKKernel(tactic, USE_PDL, False), from_dlpack(w, assumed_align=32), _dyn(a),
      from_dlpack(buf[0, :w.shape[0]], assumed_align=32), _dynv(out),
      _wsk_mod._cuda.CUstream(torch.cuda.current_stream().cuda_stream))
def _unpool_padded(x, w):
  buf, fn = _PAD_BUFS[x.device]
  out = buf[:x.shape[0]]
  fn(from_dlpack(w, assumed_align=32), _dyn(x.contiguous()), from_dlpack(buf[0, :w.shape[0]], assumed_align=32),
     _dynv(out[:, :w.shape[0]]), _wsk_mod._cuda.CUstream(torch.cuda.current_stream().cuda_stream))
  return out
def _range(m):
  return 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 0
WT_MIN_M, WT_MAX_M = 49, 191
def _exp_fields(w):
  b = w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
  s, e, m = b >> 15, (b >> 7) & 0xFF, b & 0x7F
  E = torch.where(e < 255, e, 0).amax(-1).clamp(min=1)
  r = E[:, None] - e
  ok = (e >= 1) & (e <= 254) & (r <= 15)
  t = torch.where(ok, 15 - r, 15)
  s = torch.where(ok, s, 0)
  m = torch.where(ok, m, 0)
  low = ((t & 1) << 7) | m
  hi = t >> 1
  sq, hq = s.view(-1, 4, 8), hi.view(-1, 4, 8)
  N = torch.zeros(sq.shape[:2], dtype=torch.int64, device=w.device)
  for j in range(4):
    N |= (sq[..., j] << (8 * j + 7)) | (hq[..., j] << (8 * j))
    N |= (hq[..., 4 + j] << (8 * j + 4)) | (sq[..., 4 + j] << (8 * ((j + 1) % 4) + 3))
  nb = torch.stack([(N >> (8 * i)) & 0xFF for i in range(4)], -1).view(-1, 16)
  fields = torch.cat([low.view(-1, 32), nb], 1).to(torch.uint8)
  idx = (~ok).nonzero()
  esc = torch.cat([idx, b[idx[:, 0], idx[:, 1]][:, None]], 1)
  return fields, E.to(torch.uint8), esc
def _exp_window_pack(w):
  n, k = w.shape
  C = k // 128
  fields, E, esc = _exp_fields(w)
  T = n // 16
  CK = C // 2
  wl = fields.view(T, 2, 8, CK, 2, 4, 3, 16).permute(3, 0, 4, 1, 6, 2, 5, 7).contiguous().view(-1)
  rsc = (E.to(torch.int32) << 23).view(torch.float32).contiguous()
  rows, korig = esc[:, 0], esc[:, 1]
  order = torch.argsort(rows * k + korig)
  rows, korig, bits = rows[order], korig[order], esc[order, 2]
  tile = rows // 16
  cnt = torch.bincount(tile, minlength=T)
  em = max(8, 1 << (int(cnt.max()) - 1).bit_length()) if rows.numel() else 8
  start = torch.zeros(T + 1, dtype=torch.int64, device=w.device)
  start[1:] = torch.cumsum(cnt, 0)
  slot = torch.arange(rows.numel(), device=w.device) - start[tile]
  tab = torch.zeros((T, em, 4), dtype=torch.int32, device=w.device)
  tab[tile, slot, 0] = (rows % 16).to(torch.int32)
  tab[tile, slot, 1] = korig.to(torch.int32)
  tab[tile, slot, 2] = bits.to(torch.int32) << 16
  tab[tile, slot, 3] = E.to(torch.int32)[rows] << 23
  return {"T": T, "em": em, "w": wl, "rsc": rsc, "etab": tab.view(-1).contiguous(), "ecnt": cnt.to(torch.int32)}
def _lt_auto(x, dense, name, lay, f32):
  out = torch.empty((x.shape[0], dense[name].shape[0]), dtype=torch.float32 if f32 else torch.bfloat16, device=x.device)
  a = dense["wt_" + name] if lay == "wt" else dense[name]
  _LTX["lt"].lt_auto_run(x.contiguous(), a, out, dense["lt_ws"], int(lay == "wt") + 2 * int(f32))
  return out
def _dense_pick(x, dense, name, f32=False):
  m = x.shape[0]
  for lo, hi, lay, lib in DENSE_PICK.get(name, ()):
    if lo <= m <= hi:
      if lib == "cublaslt":
        return _lt_auto(x, dense, name, lay, f32)
      od = {"out_dtype": torch.float32} if f32 else {}
      if lay == "wt":
        return torch.mm(x, dense["wt_" + name], **od)
      if lay == "addnt":
        return torch.addmm(dense["zero_" + name], x, dense[name].t())
      return torch.mm(x, dense[name].t(), **od)
  return None
C4_MAX_T = {"pooler": 8}
C4_MIN_T = {"pooler": 8}
def _c4_run(x, dense, name, m, pct=0):
  st = dense["c4_pkx_" + name]
  out = torch.empty((m, dense[name].shape[0]), dtype=torch.bfloat16, device=x.device)
  st["ext"].pkw9((pct << 8) | ((name == "pooler") << 16), st["w"], st["rsc"], x.contiguous(), out, st["etab"], st["ecnt"], st["T"])
  return out
def _prepare_c4(state):
  d = state["dense"]
  for name in ("qkv_gate", "pooler"):
    w = d[name]
    st = _exp_window_pack(w)
    tab = torch.zeros((st["T"], 64, 4), dtype=torch.int32, device=w.device)
    tab[:, :st["em"]] = st["etab"].view(st["T"], st["em"], 4)
    st["etab"], st["em"], st["ext"] = tab.view(-1).contiguous(), 64, state["mm"]["ext"]
    d["c4_pkx_" + name] = st
LT_SRC = SRC["dense_cublaslt_host"]
_LTX = {}
BATCHN_T = 256
BATCHN_ISO_CFG = [66, 183, 35, 1, 0, 0, 0, 0, 2]
def _bn_run(x, dense):
  if x.shape[0] != BATCHN_T or not x.is_contiguous() or x.data_ptr() % 256:
    return None
  out = torch.empty((x.shape[0], dense["router_pool"].shape[0]), dtype=torch.float32, device=x.device)
  return out if _LTX["lt"].lt_pin_run(x, dense["router_pool"], out, dense["lt_ws"], 2, BATCHN_ISO_CFG) else None
LP134_CFG = [66, 134, 35, 1, 0, 0, 0, 0, 7]
def _lp_run(x, dense):
  if not x.is_contiguous() or x.data_ptr() % 256:
    return None
  out = torch.empty((x.shape[0], dense["router_pool"].shape[0]), dtype=torch.float32, device=x.device)
  return out if _LTX["lt"].lt_pin_run(x, dense["router_pool"], out, dense["lt_ws"], 2, LP134_CFG) else None
def _lt_pick(layer, m):
  for name, lo, hi, cfg, lay in LT_PINS:
    if name == layer and lo <= m <= hi:
      return cfg, lay
  return None
def _prepare_lt(dense):
  _LTX["lt"] = _built(_li_lt)
  dense["lt_ws"] = torch.empty(64 << 20, dtype=torch.uint8, device=dense["qkv_gate"].device)
_RS = []
_XA = []
def _xa_fields(w, signed=False):
  b = w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
  s, e, mt = b >> 15, (b >> 7) & 0xFF, b & 0x7F
  E = torch.where(e < 255, e, 0).amax(-1).clamp(min=1)
  r = E[:, None] - e
  ok = (e >= 1) & (e <= 254) & (r <= 15)
  t = torch.where(ok, 15 - r, 0 if signed else 15)
  s, mt = s if signed else torch.where(ok, s, 0), torch.where(ok, mt, 0)
  return ((t & 1) << 7) | mt, s, t >> 1, ok, E
def _xa_bits3(lo8, s8, h8):
  La = sum(lo8[..., i] << (8 * i) for i in range(4))
  Lb = sum(lo8[..., 4 + i] << (8 * i) for i in range(4))
  Nq = torch.zeros_like(La)
  for j in range(4):
    Nq |= (s8[..., j] << (8 * j + 7)) | (h8[..., j] << (8 * j))
    Nq |= (h8[..., 4 + j] << (8 * j + 4)) | (s8[..., 4 + j] << (8 * ((j + 1) % 4) + 3))
  return torch.stack([La, Lb, Nq], -1)
def _xa_pack(w, rt, cw, ks, kc, signed=False):
  n, k = w.shape
  R, spw = 8 * rt * cw // ks, kc // (16 * ks)
  nr, ns, nct, nch = cw // ks, k // kc, n // R, rt * spw // 8
  low, s, hi, ok, E = _xa_fields(w, signed)
  perm = lambda a: a.view(nct, nr, rt, 8, ns, ks, spw // 2, 2, 2, 4, 2).permute(4, 0, 1, 5, 6, 2, 3, 9, 7, 8, 10).reshape(
      ns, nct, nr * ks, nch, 4, 32, 8)
  words = _xa_bits3(perm(low), perm(s), perm(hi))
  words = words.permute(0, 1, 2, 3, 5, 4, 6).reshape(ns, nct, cw, nch, 32, 3, 4).permute(0, 1, 2, 3, 5, 4, 6)
  W = (words & 0xFFFFFFFF).to(torch.int64)
  Wp = torch.where(W >= 2 ** 31, W - 2 ** 32, W).to(torch.int32).reshape(-1).contiguous()
  del words, W
  rsc = (E.to(torch.int32) << 23).view(torch.float32).contiguous()
  ri, ki = (~ok).nonzero(as_tuple=True)
  b = w.contiguous().view(torch.int16).to(torch.int32)
  ph = torch.where(b[ri, ki] < 0, -2.0 ** -15, 2.0 ** -15).float() * rsc[ri] if signed else None
  etab = torch.stack([(ri % R).int(), ki.int(), b[ri, ki] << 16, ph.view(torch.int32) if signed else (E[ri].to(torch.int32) << 23)], 1)
  if etab.shape[0] == 0:
    etab = torch.zeros((1, 4), dtype=torch.int32, device=w.device)
  eoff = torch.zeros(nct + 1, dtype=torch.int32, device=w.device)
  eoff[1:] = torch.cumsum(torch.bincount(ri // R, minlength=nct), 0).int()
  return Wp, rsc, eoff, etab.contiguous()
def _xa_ebal(w, R):
  n, G = w.shape[0], R // 4
  cnt = (~_xa_fields(w)[3]).view(n // 4, -1).sum(1).tolist()
  load, own = [0] * (n // R), [[] for _ in range(n // R)]
  for g in sorted(range(n // 4), key=lambda g: (-cnt[g], g)):
    c = min((c for c in range(n // R) if len(own[c]) < G), key=lambda c: (load[c], c))
    load[c] += cnt[g]
    own[c].append(g)
  return torch.tensor([g for o in own for g in sorted(o)], dtype=torch.int32)
def _xa_pack_route(w, tac, signed=False):
  if len(tac) > 8 and tac[8]:
    gmap = _xa_ebal(w, 8 * tac[0] * tac[1] // tac[2]).to(w.device)
    n, k = w.shape
    Wp, rsc, eoff, etab = _xa_pack(w.view(n // 4, 4, k)[gmap.long()].reshape(n, k), *tac[:4], signed)
  else:
    Wp, rsc, eoff, etab = _xa_pack(w, *tac[:4], signed)
    gmap = torch.empty(0, dtype=torch.int32, device=w.device)
  return {"W": Wp, "rsc": rsc, "eoff": eoff, "etab": etab, "gmap": gmap, "ebal": int(gmap.numel() > 0)}
O_TAC = (2, 4, 2, 256, 4, 2, 1, 1)
_attn_O_RING_BIT = 28
XH_TACS = ((2, 4, 2, 256, 4, 2, 1), (3, 4, 4, 512, 4, 2, 1))
def _xa_run(x, st, tac, cell, lz=None, d3=None, pw=0, pdl1=None, pf=0):
  d3 = int(cell in _XA3D if d3 is None else d3)
  xh = int(x.shape[0] <= 8 and tuple(tac[:7]) in XH_TACS and not pw and not d3)
  out = torch.empty((x.shape[0], st["rsc"].shape[0]), dtype=torch.bfloat16, device=x.device)
  _XA[0].xa_run(x, st["W"], st["rsc"], st["eoff"], st["etab"], out, *tac[:7], tac[7], st["gmap"], st["ebal"], int(cell in XAPDL_CELLS or _pool1_pdl(cell, pdl1)) | 4 * pw | 8 * xh | 16 * pf,
                *(lz or (st["rsc"], st["rsc"])), int(lz is not None), d3)
  return out
DENSE_CELLS = (("qkv_gate", 8), ("qkv_gate", 16), ("qkv_gate", 32), ("o", 16), ("o", 32), ("unpooler", 16), ("unpooler", 32),
              ("pooler", 32), ("pooler", 16), ("pooler", 8))
_XA3D = frozenset(DENSE_CELLS) - frozenset(XA3D_OFF_CELLS)
DENSE_SRC = SRC["dense_small_t"]
XA_CPP = _declarations(DENSE_SRC, ["xa_run"])
EXPONENT_WINDOW = 8
EXPONENT_VALUES = 128
BASE4_REPLICATE = 0x01010101
def _exponent_window(e71):
  hist = torch.bincount(e71.flatten(), minlength=EXPONENT_VALUES)
  win = torch.stack(
      [hist[b:b + EXPONENT_WINDOW].sum() for b in range(EXPONENT_VALUES - EXPONENT_WINDOW + 1)]
  )
  base = int(win.argmax())
  return base, (e71 - base).clamp(0, EXPONENT_WINDOW - 1)
def _escapes(e71, base):
  return (e71 < base) | (e71 > base + EXPONENT_WINDOW - 1)
CG_CONFIGS = {"qkv_gate": (2, 256), "pooler": (2, 512)}
QKV_CGM_MODE = 2
CGM_ESEL = ((0, 0), (0, 1), (1, 0), (1, 1), (0, 8), (0, 9), (1, 8), (1, 9))
def cgm_pack(cg):
  L, C = cg["L"], cg["C"]
  n, k = L.shape
  nb, c = k // 1024, C.view(n, k // 8, 4)
  code = torch.cat([c & 15, c >> 4], 2).view(n, k)
  a = lambda v, d: torch.arange(v, device=L.device).view([-1 if i == d else 1 for i in range(5)])
  es = torch.tensor(CGM_ESEL, device=L.device)
  lane, e = a(32, 3), a(8, 4)
  row = 2 * a(n // 2, 0) + es[:, 0][e]
  col = (a(8, 1) * nb + a(nb, 2)) * 128 + 16 * (lane // 4) + 2 * (lane % 4) + es[:, 1][e]
  lo, cd = L[row, col], code[row, col]
  lo = lo.view(n // 2, 8, nb // 2, 2, 32, 8).transpose(3, 4).reshape(n // 2, 8, nb // 2, 32, 16)
  cb = (cd[..., :4] | cd[..., 4:] << 4).view(n // 2, 8, nb // 4, 4, 32, 4).transpose(3, 4).reshape(n // 2, 8, nb // 4, 32, 16)
  return torch.cat([lo, cb], 2).contiguous().view(n, -1)
def cg_compress(w, rows_per_cta):
  n, k = w.shape
  bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
  hi, low = bits >> 8, bits & 0xFF
  e71, sign = hi & 0x7F, hi >> 7
  base, o = _exponent_window(e71)
  code = ((sign << 3) | o).to(torch.uint8)
  esc = _escapes(e71, base)
  g = code.view(n, k // 8, 8)
  C = (g[:, :, 0:4] | (g[:, :, 4:8] << 4)).reshape(n, k // 2).contiguous()
  L = low.to(torch.uint8).contiguous()
  rows, cols = esc.nonzero(as_tuple=True)
  ncta = n // rows_per_cta
  cta = rows // rows_per_cta
  counts = torch.bincount(cta, minlength=ncta)
  pmax = int(counts.max()) + 1 if rows.numel() else 1
  start = torch.cumsum(counts, 0) - counts
  pos = torch.arange(rows.numel(), device=w.device) - start[cta] + 1
  tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=w.device)
  tab[:, 0, 0] = counts.to(torch.int32)
  tab[cta, pos, 0] = (((rows - cta * rows_per_cta) << 16) | cols).to(torch.int32)
  tab[cta, pos, 1] = bits[rows, cols].to(torch.int32)
  return {"L": L, "C": C, "tab": tab.contiguous(), "pmax": pmax, "base4": base * BASE4_REPLICATE}
_CGM = []
CG_TU = SRC["dense_t1_gemv"]
CG_CPP = 'void cgemv(torch::Tensor L, torch::Tensor C, torch::Tensor x, torch::Tensor etab, int64_t pmax, torch::Tensor out, int64_t base4, int64_t rows, int64_t nth, int64_t pdl, int64_t mode);'
def _cg_on(name, m):
  return m == 1 and name == "qkv_gate"
def _cg_run(x, dense, name):
  cg = dense["cg"][name]
  rows, nth = CG_CONFIGS[name]
  out = torch.empty((1, dense[name].shape[0]), dtype=torch.bfloat16, device=x.device)
  _CGM[0].cgemv(cg["L"], cg["C"], x.contiguous(), cg["tab"], cg["pmax"], out, cg["base4"], rows, nth, 1, _op_mode(dense, name))
  return out
CG_UNP = (2, 128)
CG_O = (8, 64)
O_POST_MODE = 9
O_CG_MODE = 73
UNP_CG_PCT = 100
UNP_CG_MODE = 73
def _cg_unp(x, dense):
  cg = dense["cg"]["unpooler"]
  buf = _PAD_BUFS[x.device][0]
  _CGM[0].cgemv(cg["L"], cg["C"], x.contiguous(), cg["tab"], cg["pmax"], buf[:1, :UNPOOL_SLICE], cg["base4"], CG_UNP[0],
                CG_UNP[1], 1, _op_mode(dense, "unpooler") | ((UNP_CG_PCT + 1) << 8))
  return buf[:1]
def _cg_o(x, dense, d1s=False):
  cg = dense["cg"]["o"]
  m = O_CG_MODE if d1s else _op_mode(dense, "o")
  out = torch.empty((1, dense["o"].shape[0]), dtype=torch.bfloat16, device=x.device)
  _CGM[0].cgemv(cg["L"], cg["C"], x.contiguous(), cg["tab"], cg["pmax"], out, cg["base4"], CG_O[0], CG_O[1], 1, m | (255 << 8))
  return out
def _prepare_cg(dense):
  _CGM.append(_built(_li_cg))
  dense["cg"] = {"qkv_gate": cg_compress(dense["qkv_gate"].contiguous(), CG_CONFIGS["qkv_gate"][0]),
                 "unpooler": cg_compress(dense["unpooler"][:UNPOOL_SLICE].contiguous(), CG_UNP[0]),
                 "o": cg_compress(dense["o"].contiguous(), CG_O[0])}
  q = dense["cg"]["qkv_gate"]
  q["L"] = q["C"] = cgm_pack(q)
  dense["opost"] = {"o": O_POST_MODE, "unpooler": UNP_CG_MODE, "qkv_gate": QKV_CGM_MODE}
def _li_cg():
  flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
  return build_extension("gemv_t1_" + hashlib.sha1((CG_CPP + CG_TU + repr(flags)).encode()).hexdigest()[:12],
                     cpp_sources=CG_CPP, cuda_sources=[CG_TU], functions=["cgemv"], extra_cuda_cflags=flags)
O_T8_SRC = SRC["dense_t8_o_proj"]
O_T8_CPP = _declarations(O_T8_SRC, ["o8rl_run"])
def _o_t8_cell(cfg):
  return cfg["batch"] == 1 and cfg["q_len"] == 8
def o_proj_t8(o, dense):
  p = dense["o8rl"]
  out = torch.empty((8, 8192), dtype=torch.bfloat16, device=o.device)
  _XA[0].o8rl_run(p["Lp"], p["Cp"], o.contiguous(), p["tab"], p["pmax"], p["rp"], out, p["base4"], int(USE_PDL))
  return out
def _o_t8_pack(cg, n, k):
  dev = cg["L"].device
  a = lambda m, d: torch.arange(m, device=dev).view([m if i == d else 1 for i in range(5)])
  w, s, ln, mt, e = a(8, 0), a(8, 1), a(32, 2), a(2, 3), a(8, 4)
  shp = (8, 8, 32, 2, 8)
  row = (mt * 16 + (ln >> 2) + 8 * ((e >> 1) & 1)).expand(shp)
  col = (w * 128 + (ln & 3) * 32 + 4 * s + (e & 1) + 2 * (e >> 2)).expand(shp)
  nc = n // 32
  c = cg["C"].view(n, k // 8, 4)
  code = torch.cat([c & 0xF, c >> 4], dim=2).reshape(nc, 32, k)
  low = cg["L"].view(nc, 32, k)
  lr = low[:, row, col]
  cr = code[:, row, col].view(nc, 8, 4, 2, 32, 2, 8).permute(0, 1, 2, 4, 3, 5, 6)
  cp = cr[..., :4] | (cr[..., 4:] << 4)
  tab = cg["tab"]
  pos = torch.arange(1, tab.shape[1], device=dev).view(1, -1, 1)
  valid = pos <= tab[:, :1, :1]
  rp = 1 + (((tab[:, 1:, :1] >> 16) < torch.arange(33, device=dev).view(1, 1, -1)) & valid).sum(1)
  return {"Lp": lr.reshape(-1).contiguous(), "Cp": cp.reshape(-1).contiguous(), "tab": tab, "pmax": int(cg["pmax"]),
          "rp": rp.to(torch.int32).contiguous(), "base4": int(cg["base4"])}
def _prepare_o_t8(dense):
  n, k = dense["o"].shape
  dense["o8rl"] = _o_t8_pack(cg_compress(dense["o"].contiguous(), 32), n, k)
def _op_mode(dense, site):
  return dense["opost"].get(site, 0)
def _prepare_dense(dense):
  _XA.append(_RS[0])
  dense["xa_tac"], packs = {}, dense.setdefault("xa_packs", {})
  for layer, m in DENSE_CELLS:
    tac = XA_QKV.get((layer, m)) or XA_ROUTES.get((layer, m))
    key = (layer,) + tac[:4]
    if key not in packs:
      packs[key] = _xa_pack_route(dense[layer].contiguous(), tac)
    dense["xa_tac"][(layer, m)] = tac
QB_TU = SRC["dense_t128_qkv"]
QB_CPP = "int qb_launch(int, int64_t, int64_t, int64_t, int, int64_t);\n"
def _qb_run(x, dense, trig):
  out = torch.empty((x.shape[0], 2304), dtype=torch.bfloat16, device=x.device)
  _RS[0].qb_launch(trig, dense["qkv_gate"].data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream)
  return out
DX_SRC = SRC["dense_port"]
DX_CPP = _declarations(DX_SRC, ["dx_xa", "dx_olayer", "dx_rq", "dx_smallm2"])
_DX = []
DX_XA_TAC = (4, 4, 2, 256, 3, 2, 2, 1)
DX_RQ_KS = 2
SMALLM2_O8 = (2, 8, 2)
SMALLM2_LAYOUT0 = ((0, 4, 8, 12, 16, 20, 24, 28), (3, 19, 7, 23, 11, 27, 15, 31))
def _li_dx():
  flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20", "--expt-relaxed-constexpr", "-DNDEBUG"]
  return build_extension("densesplit_" + hashlib.sha1((DX_CPP + DX_SRC + repr(flags)).encode()).hexdigest()[:12], cpp_sources=DX_CPP,
                         cuda_sources=DX_SRC, functions=["dx_xa", "dx_olayer", "dx_rq", "dx_smallm2"], extra_cuda_cflags=flags)
def _window12(bits):
  hi = bits >> 8 & 255
  e71, sign = hi & 127, hi >> 7
  base, o = _exponent_window(e71)
  return bits & 255, sign, o, base, _escapes(e71, base)
def _escape_table(blk, nblk, entry, value):
  counts = torch.bincount(blk, minlength=nblk)
  pmax = int(counts.max()) + 1 if blk.numel() else 1
  pos = torch.arange(blk.numel(), device=blk.device) - (torch.cumsum(counts, 0) - counts)[blk] + 1
  tab = torch.zeros(nblk, pmax, 2, dtype=torch.int32, device=blk.device)
  tab[:, 0, 0] = counts.to(torch.int32)
  tab[blk, pos, 0] = entry.to(torch.int32)
  tab[blk, pos, 1] = value
  return tab.contiguous(), pmax
def _smallm2_o_pack(w):
  n, k = w.shape
  wr, wk, ku = SMALLM2_O8
  dev = w.device
  bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
  order = torch.arange(n * k, device=dev).view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7).reshape(n // 16, k // 64, 32, 32)
  v = bits.view(-1)[order]
  r, c = v.shape[:2]
  lo, sign, d, base, esc = _window12(v)
  d = torch.where(esc, 0, d)
  nib, pos = torch.tensor(SMALLM2_LAYOUT0[0], device=dev).long(), torch.tensor(SMALLM2_LAYOUT0[1], device=dev).long()
  code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
  code = torch.where(code >= 2 ** 31, code - 2 ** 32, code).to(torch.int32).contiguous().view(torch.uint8).view(r, c, 32, 16)
  lo8 = lo.to(torch.uint8)
  data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
  gx, nw = r // wr, wr * wk
  si, gw = torch.arange(ku, device=dev).view(ku, 1), torch.arange(gx * nw, device=dev).view(1, gx * nw)
  idx = ((gw // nw * wr + gw % nw % wr) * c + (gw % nw // wr) * ku + si).reshape(-1)
  wp = data.view(r * c, 1536)[idx].contiguous().view(-1)
  flat = order[esc]
  row, col = flat // k, flat % k
  dec = (((sign[esc] << 7 | base) << 8 | lo[esc]).to(torch.int16)).view(torch.bfloat16).float()
  delta = (w.reshape(-1)[flat].float() - dec).contiguous()
  cta_idx = row // (16 * wr)
  o = torch.argsort(cta_idx, stable=True)
  tab, pmax = _escape_table(cta_idx[o], n // (16 * wr), ((row % (16 * wr)) << 16 | col)[o], delta.view(torch.int32)[o])
  t01 = sum((base + i) << 8 * i for i in range(8))
  return {"wp": wp, "tab": tab, "pmax": pmax, "t01": t01 - 2 ** 64 if t01 >= 2 ** 63 else t01}
def _olayer_pack(w):
  columns = torch.arange(64, device=w.device)[None, :] ^ (torch.arange(64, device=w.device)[:, None] & 7) * 8
  return w.reshape(128, 64, 16, 64).permute(0, 2, 1, 3).gather(-1, columns.expand(128, 16, 64, 64)).contiguous()
def _rq_pack(w):
  N = w.shape[0]
  data, tab, esc = _unp_t128_compress(_unp_t128_fields(w))
  KC = data.shape[1]
  return data.reshape(N // 128, 8, KC, 1536).permute(2, 0, 1, 3).contiguous().view(N // 128, KC, 8, 1536), tab, esc
def _rq_cursors(esc6, NB, KC, KS, capt):
  slot, ent, rank = _unp_t128_esc_sorted(esc6, NB, KC, KS, esc6.device)
  arr = torch.full((KS * NB * 8 * 32 * capt,), 0xffffffff, dtype=torch.long, device=esc6.device)
  keep = rank < capt
  arr[slot[keep] * capt + rank[keep]] = ent[keep]
  return torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int().contiguous(), int(rank.max()) + 1 if rank.numel() else 0
def _prepare_dx(dense):
  _DX.append(_built(_li_dx))
  packs = dense["dx"] = {}
  for (name, m), route in DX_ROUTES.items():
    w = dense[name].contiguous()
    if route == "xa":
      packs[(name, m)] = _xa_pack_route(w, DX_XA_TAC, signed=True)
    elif route == "olayer":
      packs[(name, m)] = _olayer_pack(w)
    elif route == "smallm2":
      packs[(name, m)] = _smallm2_o_pack(w)
    else:
      lay, tab, esc6 = _rq_pack(w)
      esc2, most = _rq_cursors(esc6, lay.shape[0], lay.shape[1], DX_RQ_KS, 4)
      capt = 4 if most <= 4 else 8
      if capt == 8:
        esc2, _ = _rq_cursors(esc6, lay.shape[0], lay.shape[1], DX_RQ_KS, 8)
      packs[(name, m)] = {"lay": lay, "tab": tab, "esc2": esc2, "capt": capt}
def _dx_run(x, dense, name, cell=None):
  m = x.shape[0]
  route, p = DX_ROUTES.get((name, m)), dense["dx"].get((name, m))
  out = torch.empty((m, dense[name].shape[0]), dtype=torch.bfloat16, device=x.device)
  ext = _DX[0]
  if route == "xa":
    ext.dx_xa(x, p["W"], p["rsc"], p["eoff"], p["etab"], out, 1)
  elif route == "smallm2":
    ext.dx_smallm2(p["wp"], x, out, p["tab"], p["pmax"], p["t01"], 1)
  elif route == "olayer":
    ext.dx_olayer(x, p, out, int(bool(cell[2])))
  else:
    ext.dx_rq(p["lay"], x, out, p["esc2"], DX_RQ_KS, p["tab"], p["capt"], 1)
  return out
R128V_FLAGS = ["-gencode=arch=compute_90a,code=sm_90a", "-O3", "-DNDEBUG", "--expt-relaxed-constexpr"]
R128V_CPP = "int64_t rqrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t);\n"
_O_T128 = []
_NIB_SHIFTS = (0, 8, 16, 24, 4, 12, 20, 28)
_SIGN_SHIFTS = (7, 15, 23, 31, 11, 19, 27, 3)
def _unp_t128_fields(w):
  N, K = w.shape
  W = w.view(N // 16, 2, 8, K // 64, 4, 2, 4, 2)
  return W.permute(0, 3, 4, 2, 6, 5, 1, 7).reshape(N // 16, K // 64, 4, 32, 8).contiguous()
def _unp_t128_compress(fr):
  T, KC = fr.shape[:2]
  dev = fr.device
  b = fr.reshape(T, KC, 4, 32, 8).view(torch.int16).int() & 0xffff
  h7, sg = (b >> 8) & 127, b >> 15
  win = torch.bincount(h7.flatten(), minlength=128).unfold(0, 8, 1).sum(1)
  B = int(win.argmax())
  d = h7 - B
  inw = (d >= 0) & (d < 8)
  d = torch.where(inw, d, 0).long()
  C = ((d << torch.tensor(_NIB_SHIFTS, device=dev)) | (sg.long() << torch.tensor(_SIGN_SHIFTS, device=dev))).sum(-1)
  C = torch.where(C >= 2 ** 31, C - 2 ** 32, C).int()
  lo = (b & 255).to(torch.uint8)
  p0 = lo[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
  p1 = lo[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
  p2 = C.permute(0, 1, 3, 2).contiguous().view(torch.uint8).view(T, KC, 32, 16)
  data = torch.stack((p0, p1, p2), 2).contiguous()
  ei = (~inw).nonzero()
  esc = torch.cat((ei, (h7[tuple(ei.t())] ^ B)[:, None].long()), 1)
  tab = B * 0x01010101
  return data, tab - 2 ** 64 if tab >= 2 ** 63 else tab, esc
def _unp_t128_pack(w):
  N, K = w.shape
  data, tab, esc = _unp_t128_compress(_unp_t128_fields(w))
  T, KC = data.shape[:2]
  lay = data.reshape(N // 128, 8, KC, 1536).permute(0, 2, 1, 3).contiguous()
  return lay, tab, esc
def _unp_t128_esc_sorted(esc6, NB, KC, KS, dev):
  tile, ch, q, ln, v, xr = [t.long() for t in esc6.t()]
  nb, wt = tile // 8, tile % 8
  s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
  ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
  u = ch - s0[ks]
  ent = (u << 17) | (ln << 12) | ((q * 4 + v // 2) << 8) | ((v % 2) << 7) | xr
  slot = ((ks * NB + nb) * 8 + wt) * 32 + ln
  o = torch.argsort(slot * 65536 + u)
  slot, ent = slot[o], ent[o]
  return slot, ent, torch.arange(len(slot), device=dev) - torch.searchsorted(slot, slot)
def _unp_t128_lane_esc(esc6, NB, KC, KS, dev):
  lanes = KS * NB * 8 * 32
  slot, ent, rank = _unp_t128_esc_sorted(esc6, NB, KC, KS, dev)
  extra = (torch.bincount(slot, minlength=lanes) - 2).clamp(min=0) // 3
  first = lanes + extra.cumsum(0) - extra
  arr = torch.full(((lanes + int(extra.sum())) * 4,), 0xffffffff, dtype=torch.long, device=dev)
  chunk = torch.minimum(rank // 3, extra[slot])
  block = torch.where(chunk == 0, slot, first[slot] + chunk - 1)
  arr[block * 4 + rank - 3 * chunk] = ent
  full = (chunk < extra[slot]) & (rank % 3 == 2)
  arr[block[full] * 4 + 3] = (2 << 30) | (first[slot[full]] + chunk[full])
  return torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int().contiguous()
def _unp_t128_call(p, x, out):
  return _UNP_T128[0].rqrun(1, p["lay"], x, out, p["esc2"], p["KS"], p["tab"])
UNP_T128_KS = 2
UNP_T128_SRC = SRC["dense_t128_unpooler"]
_UNP_T128 = []
def _load_unp_t128():
  flags = R128V_FLAGS
  return build_extension("rqcl_" + hashlib.sha1((R128V_CPP + UNP_T128_SRC + repr(flags)).encode()).hexdigest()[:12], cpp_sources=R128V_CPP,
                         cuda_sources=UNP_T128_SRC, functions=["rqrun"], extra_cuda_cflags=flags)
def _rqcl_run(x, dense):
  out = torch.empty((128, dense["unpooler"].shape[0]), dtype=torch.bfloat16, device=x.device)
  _unp_t128_call(dense["rqcl"], x, out)
  return out
def _prepare_unp_t128(dense):
  _UNP_T128.append(_built(_load_unp_t128))
  w = dense["unpooler"]
  dev, KS = w.device, UNP_T128_KS
  lay, tab, esc6 = _unp_t128_pack(w)
  dense["rqcl"] = {"lay": lay, "tab": tab, "esc2": _unp_t128_lane_esc(esc6, lay.shape[0], lay.shape[1], KS, dev), "KS": KS}
O_T128_LAYERS = ('sliding',)
O_T128_SRC = SRC["dense_t128_o_proj"]
O_T128_CPP = _declarations(O_T128_SRC, ["rp128o"])
def _o_t128_inc():
  import flashinfer as _fi
  root = os.path.join(os.path.dirname(_fi.__file__), "data", "cutlass")
  return [os.path.join(root, "include"), os.path.join(root, "tools", "util", "include")]
def _o_t128_jit():
  from sglang.kernels.ops.muse_spark_v12.norm_residual import _cluster_launch_config, _jit_module
  cs = _norm_cluster(HIDDEN, 128)
  return _jit_module(HIDDEN, *_cluster_launch_config(HIDDEN, 128, cs), cs)
def o_proj_t128(o, cfg, dense):
  p = dense["o128in"]
  if not (o.shape[0] == 128 and ("sliding" if cfg["window"] else "full") in O_T128_LAYERS):
    return None
  out = torch.empty((128, dense["o"].shape[0]), dtype=torch.bfloat16, device=o.device)
  _O_T128[0].rp128o(2, o.contiguous(), dense["o"], out, p["ws"], p["sm"])
  return out
def _prepare_o_t128(state):
  d = state["dense"]
  _O_T128.append(_built(_load_o_t128))
  m, w = _O_T128[0], d["o"]
  dev = w.device
  sm = torch.cuda.get_device_properties(dev).multi_processor_count
  x = torch.empty((128, w.shape[1]), dtype=torch.bfloat16, device=dev)
  z = torch.empty(0, dtype=torch.uint8, device=dev)
  o = torch.empty((128, HIDDEN), dtype=torch.bfloat16, device=dev)
  d["o128in"] = {"ws": torch.zeros(max(int(m.rp128o(1, x, w, o, z, sm)), 16), dtype=torch.uint8, device=dev), "sm": sm}
  _built(_o_t128_jit)
def _load_o_t128():
  flags = R128V_FLAGS
  return build_extension("rqunp_" + hashlib.sha1((O_T128_CPP + O_T128_SRC + repr(flags)).encode()).hexdigest()[:12], cpp_sources=O_T128_CPP,
                         cuda_sources=O_T128_SRC, functions=["rp128o"], extra_cuda_cflags=flags,
                         extra_include_paths=_o_t128_inc())
def _gemm_wt(x, dense, name, cell=None, pdl1=None):
  m = x.shape[0]
  if (name, m) in DX_ROUTES:
    return _dx_run(x.contiguous(), dense, name, cell)
  if name == "unpooler" and m == 128:
    return _rqcl_run(x.contiguous(), dense)
  if _cg_on(name, m):
    return _cg_run(x, dense, name)
  if name == "qkv_gate" and m == 128:
    return _qb_run(x.contiguous(), dense, int(cell[:2] == (16, 8)))
  if name == "pooler" and m == 8 and cell == (1, 8, True):
    tac = dense["xa_tac"][(name, m)]
    return _xa_run(x.contiguous(), dense["xa_packs"][(name,) + tac[:4]], tac, (name, m), lz=None, d3=0, pdl1=pdl1)
  if (name, m) in dense["xa_tac"] and (name, m) != ("pooler", 8):
    tac = dense["xa_tac"][(name, m)]
    pf = int(name == "o" and cell in O_L2PF_CELLS)
    if name == "o" and cell in ((16, 1, False), (16, 1, True)):
      return _xa_run(x.contiguous(), dense["xa_packs"][(name,) + tac[:4]], O_TAC, (name, m), pw=1, pf=pf)
    return _xa_run(x.contiguous(), dense["xa_packs"][(name,) + tac[:4]], tac, (name, m), pdl1=pdl1, pf=pf)
  pick = _lt_pick(name, m)
  if pick is not None:
    out = torch.empty((m, dense[name].shape[0]), dtype=torch.bfloat16, device=x.device)
    if _LTX["lt"].lt_pin_run(x.contiguous(), dense["wt_" + name] if pick[1] & 1 else dense[name], out, dense["lt_ws"], pick[1], pick[0]):
      return out
  if C4_MIN_T.get(name, 1) <= m <= C4_MAX_T.get(name, 0):
    return _c4_run(x, dense, name, m, RTR_SMEM_PCT if (name, m, cell) == ("pooler", 8, (1, 8, False)) else 0)
  y = _dense_pick(x, dense, name)
  if y is not None:
    return y
  if WT_MIN_M <= x.shape[0] <= WT_MAX_M:
    return torch.mm(x, dense["wt_" + name])
  return _gemm(x, dense[name])
def _gemm(x, w, out_dtype=torch.bfloat16):
  m = x.shape[0]
  fn = _WSK_FNS.get((w.shape[0], w.shape[1], 4, out_dtype)) if m <= 4 else None
  if fn is None:
    fn = _WSK_FNS.get((w.shape[0], w.shape[1], _range(m), out_dtype))
  if fn is not None:
    out = torch.empty((m, w.shape[0]), dtype=out_dtype, device=x.device)
    fn(from_dlpack(w, assumed_align=32), _dyn(x.contiguous()), from_dlpack(out[0], assumed_align=32), _dyn(out),
       _wsk_mod._cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    return out
  if x.shape[0] == 1 and use_hopper_bf16_gemv(1, w.shape[0], w.shape[1]):
    return hopper_bf16_gemv(x, w)
  return _bf16_gemm_dispatch_impl(x, w, None)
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
  expert_map = torch.full((N_EXPERTS,), -1, dtype=torch.int32, device=device)
  expert_map[:LOCAL_EXPERTS] = torch.arange(LOCAL_EXPERTS, dtype=torch.int32, device=device)
  return {
      "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
      "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
      "expert_map": expert_map, "size_n": layer.intermediate_size_per_partition,
      "ep_table": expert_map[(torch.arange(N_EXPERTS, device=device)[None, :]
                              - torch.arange(N_EXPERTS, device=device)[:, None]) % N_EXPERTS].reshape(-1).contiguous(),
      "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
  }
MM_MAX_TOKENS = 63
F3M_BASE = 128
STAGES = 3
CUDA_SRC = SRC["experts_small_t"]
EXPERT_FUNCTIONS = ["mm", "combine", "combine_tail", "combine_dz", "f1_launch", "f1_fold_launch", "vfull", "vfullh",
                    "vfrx", "pkw9", "pkw9q", "b1mm", "b1mmn", "combine8", "mmbr", "mmbr_lz", "b1lz", "pkw9lz"]
CPP_SRC = _declarations(CUDA_SRC, EXPERT_FUNCTIONS)
F1_MAX_BATCH = 64
F1_CTAS_PER_SM = 2
F1_STAGE_KEYS = 64
F3_DEPTH = 4
F3_CPA_MIN_BATCH = 25
F3_PAD_SMEM_PAIR = 196 * 1024 - 2048
def _f3_smem(cfg, nsplit, page_table, wo_ld=64):
  ring = F3_DEPTH * 2 * 64 * 128 + 2 * 4 * 16 * 4 + 4 * 16 * wo_ld * 4
  keys = page_table.shape[1] * cfg["page_size"]
  if cfg["window"]:
    keys = min(keys, cfg["window"] + 1)
  return ring + 4 * (triton.cdiv(keys, nsplit) + 32)
def _f3_wo_ld(cfg, nsplit, page_table):
  return 68 if 2 * (_f3_smem(cfg, nsplit, page_table, 68) + 1024) <= F3_PAD_SMEM_PAIR else 64
F3_SLIDE_CPS = 2
F3_CPAS_BATCH = 16
F3_SLIDE_BATCH = (25, 64)
def _f1_applies(cfg):
  if cfg["window"] and cfg["q_len"] < 2 and cfg["page_size"] < 2 and \
          (F3_SLIDE_BATCH[0] <= cfg["batch"] <= F3_SLIDE_BATCH[1] or (cfg["batch"] == F3_CPAS_BATCH)) and \
          cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64:
    return True
  return (cfg["q_len"] < 2 and not cfg["window"] and cfg["page_size"] < 2 and cfg["batch"] <= F1_MAX_BATCH
          and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64)
F3_SPLIT4_MIN_KEYS = 2300
F3_SPLIT4_MIN_BATCH = 16
def _f1_nsplit(cfg, device, page_table):
  cps = F1_CTAS_PER_SM
  if cfg["window"]:
    per_req = max(1, min(F3_SLIDE_CPS * _sms(device) // cfg["batch"], MAX_SPLITS))
    return min(per_req, triton.cdiv(cfg["window"], F1_STAGE_KEYS))
  if cfg["batch"] >= F3_SPLIT4_MIN_BATCH:
    keys = page_table.shape[1] * cfg["page_size"]
    if keys // max(1, 4 * _sms(device) // cfg["batch"]) >= F3_SPLIT4_MIN_KEYS:
      cps = 4
  per_req = max(1, min(cps * _sms(device) // cfg["batch"], MAX_SPLITS))
  kcap = triton.cdiv(page_table.shape[1] * cfg["page_size"], F3_KEYS_PER_SPLIT)
  if kcap > per_req:
    slots = cps * _sms(device)
    per_req = max(1, min(triton.cdiv(kcap * cfg["batch"], slots) * slots // cfg["batch"], MAX_SPLITS))
  return per_req
def _f1_attention(data, q, qkv):
  cfg = data["config"]
  batch, hq, hkv, d = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
  device = qkv.device
  nsplit = _f1_nsplit(cfg, device, data["page_table"])
  mid_o, mid_lse = _split_ws(batch, hq, nsplit, d, device)
  k_cache = data["k_cache"].view(torch.uint8).view(-1, hkv * d)
  v_cache = data["v_cache"].view(torch.uint8).view(-1, hkv * d)
  cpa = int((not cfg["window"] and batch >= F3_CPA_MIN_BATCH) or (bool(cfg["window"]) and batch == F3_CPAS_BATCH))
  wo = _f3_wo_ld(cfg, nsplit, data["page_table"])
  _VF["ext"].f1_launch(
      q.view(torch.uint8), k_cache, v_cache, data["page_table"], data["cache_seqlens"], data["k_scale"],
      data["v_scale"], mid_o, mid_lse, float(cfg["sm_scale"] * cfg["qk_scale_factor"]), int(cfg["window"]),
      int(nsplit), int(batch), USE_PDL, _f3_smem(cfg, nsplit, data["page_table"], wo), cpa, wo)
  return _merge_out(mid_o, mid_lse, qkv, cfg, nsplit, batch <= MERGE_TRIG_MAX_DECODE_BATCH)
_VF = {}
VFOLD_ROWS, VFOLD_CNT = 4096, 64
WS_BATCH = {32: 12, 16: 13}
STATIC_CELLS = {16: 24}
VFULL_BATCH = (7, 64)
AVC_KEYS_PER_SPLIT = 10000
AVC_KEYS_MAX_BATCH = 24
AVC_TAIL_MIN_BATCH, AVC_TAIL_DEFAULT = 14, (-1, 6)
AVC_TAIL = {17: (-1, 4), 19: (-2, 10), 25: (0, 0), 27: (0, 0), 31: (0, 0), 35: (-1, 4), 38: (-1, 8), 41: (-2, 10), 49: (-2, 10),
            53: (-2, 10), 64: (-2, 10)}
AVC_KEYS_PER_SPLIT_HI = 27000
TRI_KEYS_PER_SPLIT = 7000
F3_KEYS_PER_SPLIT = 5600
def _vfold_applies(data, cfg, qkv):
  batch = cfg["batch"]
  return bool(USE_PDL and batch in WS_BATCH
              and cfg["q_len"] == 8 and not cfg["window"] and not cfg["rope_theta"]
              and cfg["page_size"] == 1 and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2
              and not _f1_applies(cfg) and batch * 128 <= VFOLD_ROWS and batch <= VFOLD_CNT and qkv.dtype == torch.bfloat16
              and qkv.is_contiguous() and qkv.storage_offset() % 8 == 0 and data["k_cache"].dtype == FP8 and data["v_cache"].dtype == FP8)
def _vfold_run(data, qkv, nsplit, psx, mo, ml):
  cfg, pt = data["config"], data["page_table"]
  batch, hq, hkv = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"]
  _VF["ext"].vfrx(WS_BATCH[batch] + 2, qkv.data_ptr(), data["k_cache"].data_ptr(), data["v_cache"].data_ptr(),
                  pt.data_ptr(), data["cache_seqlens"].data_ptr(), data["k_scale"].data_ptr(), data["v_scale"].data_ptr(),
                  mo.data_ptr(), ml.data_ptr(), cfg["sm_scale"] * cfg["qk_scale_factor"],
                  pt.stride(0), batch, hq, hkv, nsplit, psx, torch.cuda.current_stream(qkv.device).cuda_stream, 0, *(0,) * 7, RMS_EPS)
C8H_T8_NFS = 2
COMB8_HOIST_T = frozenset((1,))
C8EE_T = frozenset((16,))
def build():
  flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20", "--expt-relaxed-constexpr"]
  name = "moe_m_c16l_" + hashlib.sha1((CPP_SRC + CUDA_SRC + repr(flags)).encode()).hexdigest()[:12]
  return build_extension(name, cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=EXPERT_FUNCTIONS, extra_cuda_cflags=flags,
                     verbose=False)
NKB = 64
_PB = [6, 7, 8, 15, 22, 23, 24, 31]
def _reads(r, p):
  return [[p], [p - 6], [(p - 10) % 32], [q for q in (p - 4, p + 4) if 0 <= q < 32]][r]
def _layout_inverse():
  aug = [(sum(1 << q for q in _reads(r, p)), 1 << (8 * r + j)) for r in range(4) for j, p in enumerate(_PB)]
  for col in range(32):
    piv = next(k for k in range(col, 32) if (aug[k][0] >> col) & 1)
    aug[col], aug[piv] = aug[piv], aug[col]
    for k in range(32):
      if k != col and (aug[k][0] >> col) & 1:
        aug[k] = (aug[k][0] ^ aug[col][0], aug[k][1] ^ aug[col][1])
  return [aug[i][1] for i in range(32)]
_INV = _layout_inverse()
_E5M3 = [0, 8, 16, 20, 24, 26, 28, 30] + [b + 24 for b in range(8, 128)]
def _diet_nibbles(w, sf, gated):
  R, KH = w.shape
  if gated:
    idx = torch.arange(R, device=w.device).view(2, R // 16, 8).permute(1, 0, 2).reshape(-1)
    w, sf = w[idx], sf[idx]
  sf = sf.view(torch.uint8)
  nib = torch.stack((w & 15, w >> 4), -1).view(R, KH // 8, 16)
  nib = nib ^ ((sf >> 7).to(torch.uint8) << 3)[..., None]
  nib = torch.where(((sf & 0x7F) == 0)[..., None], nib & 8, nib)
  return nib, torch.tensor(_E5M3, dtype=torch.uint8, device=sf.device)[(sf & 0x7F).long()]
def _gf2_scramble(decoded):
  word = torch.zeros_like(decoded)
  for i, m in enumerate(_INV):
    x = decoded & m
    for s in (16, 8, 4, 2, 1):
      x = x ^ (x >> s)
    word |= (x & 1) << i
  return torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
def _repack(w, sf, gated):
  T = w.shape[0] // 16
  nib, sf = _diet_nibbles(w, sf, gated)
  n = nib.view(T, 2, 8, NKB, 4, 4, 2, 2).to(torch.int64)
  D = torch.zeros((T, NKB, 8, 4, 4), dtype=torch.int64, device=w.device)
  for r in range(4):
    for h in range(2):
      D |= n[:, r & 1, :, :, :, :, r >> 1, h].permute(0, 2, 1, 3, 4) << (8 * r + 4 * h)
  word = _gf2_scramble(D).reshape(T, NKB, 32, 4)
  sfv = sf.view(T, 2, 8, 8, 8, 4).permute(0, 3, 2, 5, 4, 1).reshape(T, 8, 32, 16)
  return word.contiguous(), sfv.contiguous()
SB6_MAX_T = 56
SB6_VERIFY_T = (32, 48)
SB6_BASE = 104
def _pack6(sfv):
  f = torch.where(sfv == 0, SB6_BASE, sfv.to(torch.int64)) - SB6_BASE
  F = lambda u, r: f[..., 4 * (u >> 1) + 2 * (u & 1) + r]
  P = lambda u: (F(u, 0) << 4) | (F(u, 1) << 20)
  Q = lambda u: (F(u, 0) << 10) | (F(u, 1) << 26)
  w0 = P(0) | Q(1) | (F(6, 0) & 15) | ((F(6, 1) & 15) << 16)
  w1 = P(2) | Q(3) | (F(7, 0) & 15) | ((F(7, 1) & 15) << 16)
  w2 = P(4) | Q(5) | (F(6, 0) >> 4) | ((F(7, 0) >> 4) << 2) | ((F(6, 1) >> 4) << 16) | ((F(7, 1) >> 4) << 18)
  T = sfv.shape[0]
  out = torch.empty((T, 8, 96), dtype=torch.int64, device=sfv.device)
  out[..., 0:64:2], out[..., 1:64:2], out[..., 64:] = w0, w1, w2
  out = torch.where(out >= 2 ** 31, out - 2 ** 32, out)
  return out.to(torch.int32).contiguous()
def _sb6_fits(s8):
  return bool(((s8 == 0) | ((s8 >= SB6_BASE) & (s8 < SB6_BASE + 64))).all())
def _pack4(s8):
  T = s8.shape[0]
  v = s8.to(torch.int64).reshape(T * 8, 512)
  win = ((v >= F3M_BASE) & (v < F3M_BASE + 16)) | (v == 0)
  nib = torch.where(win & (v != 0), v - F3M_BASE, torch.zeros_like(v)).view(T * 8, 32, 16)
  esc = ~win
  bad = esc & ((v < 64) | (v >= 191))
  cnt = esc.sum(1)
  flag = (cnt > 16) | bad.any(1)
  slot = esc.cumsum(1) - 1
  rr, cc = (esc & (slot < 16)).nonzero(as_tuple=True)
  ks = torch.full((T * 8, 16), 1024, dtype=torch.int64, device=v.device)
  ks[rr, slot[rr, cc]] = cc
  val = torch.gather(v, 1, ks.clamp(max=511)) - 64
  ent = torch.where(ks < 512, (ks << 7) | val, torch.full_like(ks, 0xFFFF))
  ent = torch.where(flag[:, None], torch.full_like(ent, 0xFFFE), ent)
  n0 = sum((nib[..., i] | (nib[..., 4 + i] << 4)) << (8 * i) for i in range(4))
  n1 = sum((nib[..., 8 + i] | (nib[..., 12 + i] << 4)) << (8 * i) for i in range(4))
  out = torch.empty((T * 8, 72), dtype=torch.int64, device=v.device)
  out[:, 0:64:2], out[:, 1:64:2] = n0, n1
  out[:, 64:] = ent[:, 0::2] | (ent[:, 1::2] << 16)
  out = torch.where(out >= 2 ** 31, out - 2 ** 32, out)
  return out.to(torch.int32).view(T, 8, 72).contiguous()
def _bank4(s8):
  return torch.stack([_pack4(s8[e]) for e in range(s8.shape[0])])
def _bank6(w, sf, gated):
  cs, s8s = zip(*(_repack(w[e], sf[e], gated) for e in range(LOCAL_EXPERTS)))
  return torch.stack(cs), torch.stack(s8s), torch.stack([_pack6(s8) for s8 in s8s])
def _experts_mm(x, ids, wts, nloc, state, lo_t, verify=False, pen=False, lzp=False, rtr_zero=None):
  stages = STAGES
  M, H = x.shape
  P = ids.numel()
  ext = state["mm"]["ext"]
  grid = state["mm"]["grid"] * 2
  sb6 = (M <= SB6_MAX_T or (verify and SB6_VERIFY_T[0] <= M <= SB6_VERIFY_T[1])) and state["mm"]["sb6_ok"]
  if pen and not sb6:
    x, pen = _pre_expert_norm(x, state["pre_expert_w"]), False
  inter = torch.empty((P, 4096), dtype=torch.bfloat16, device=x.device)
  if M in EL_T:
    stages = stages | 16
    if M in AL_T:
      stages = stages | 32
  p64 = M in B1P_T and P <= 64
  b1 = sb6 and ((M in B1_T and P <= 32) or p64)
  if pen:
    y = torch.empty((P, H), dtype=torch.bfloat16, device=x.device)
    ext.b1mmn(x, ids, lo_t, 0, 0, nloc, state["mm"]["w13c"], state["mm"]["w13s6"], state["mm"]["w13_gs"],
                                inter, state["mm"]["w2c"], state["mm"]["w2s6"], state["mm"]["w2_gs"], y, state["mm"]["b1_ctr"],
                                grid, state["pre_expert_w"], RMS_EPS)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
    ext.combine8(y, ids, lo_t, 0, nloc, wts, state["post_expert_raw"], out, _comb8_mode(M), rtr_zero)
    return out
  if b1:
    y = torch.empty((P, H), dtype=torch.bfloat16, device=x.device)
    b1f = ext.b1mm
    if lzp:
      b1f = lambda *a: ext.b1lz(*a[:16], a[17], state["mm"]["lzss"])
    b1f(x, ids, lo_t, 0, 0, nloc, state["mm"]["w13c"], state["mm"]["w13s6"], state["mm"]["w13_gs"],
                               inter, state["mm"]["w2c"], state["mm"]["w2s6"], state["mm"]["w2_gs"], y, state["mm"]["b1_ctr"],
                               grid, 32 if M in B1XS_T else 0, int(bool(p64) and M != 8))
    out = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
    if p64:
      ext.combine8(y, ids, lo_t, 0, nloc, wts, state["post_expert_raw"], out,
                   C8H_T8_NFS if M == 8 else _comb8_mode(M), rtr_zero)
    else:
      ext.combine(y, ids, lo_t, 0, nloc, wts, state["post_expert_raw"], out)
    return out
  mmd = state["mm"]
  if M in BR_T and sb6 and P <= 128 and (stages & 16):
    f3m = int(M in F3M_T)
    bral = int(M in H118_BR_T)
    pair = mmd["mm_pair"] if lzp else None
    c13, c2 = (pair["w13c"], pair["w2c"]) if pair else (mmd["w13c"], mmd["w2c"])
    lzf = pair["ext"].mmbr_pair_lz if pair else ext.mmbr_lz
    mb = (lambda *a: lzf(*a[:13], mmd["lzss"])) if lzp else ext.mmbr
    mb(x, ids, lo_t, 0, 0, nloc, c13, mmd["w13s6"], mmd["w13_gs"], inter, 1, grid, mmd["w13f"], f3m, bral)
    y = torch.empty((P, H), dtype=torch.bfloat16, device=x.device)
    mb(inter, ids, lo_t, 0, 0, nloc, c2, mmd["w2s6"], mmd["w2_gs"], y, 0, mmd["grid"] * 2, mmd["w2f"], f3m, bral)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
    if M in C8MM_T:
      ext.combine8(y, ids, lo_t, 0, nloc, wts, state["post_expert_raw"], out, _comb8_mode(M), rtr_zero)
    else:
      ext.combine(y, ids, lo_t, 0, nloc, wts, state["post_expert_raw"], out)
    return out
  ext.mm(x, ids, lo_t, 0, 0, nloc, state["mm"]["w13c"], state["mm"]["w13s6" if sb6 else "w13s"], state["mm"]["w13_gs"], inter, 1, grid, stages, int(sb6))
  y = torch.empty((P, H), dtype=torch.bfloat16, device=x.device)
  ext.mm(inter, ids, lo_t, 0, 0, nloc, state["mm"]["w2c"], state["mm"]["w2s6" if sb6 else "w2s"], state["mm"]["w2_gs"], y, 0, state["mm"]["grid"] * 2, stages, int(sb6))
  out = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
  ext.combine(y, ids, lo_t, 0, nloc, wts, state["post_expert_raw"], out)
  return out
def _rtr_zero(state, cell, T):
  mm = T <= MM_MAX_TOKENS and T < WG_MIN_M and T not in WG_T and T not in B1_T and T not in B1P_T
  c8 = T in EL_T and T in BR_T and T in C8MM_T and T * TOP_K <= 128 and T <= SB6_MAX_T and state["mm"]["sb6_ok"]
  return state["rtr_zero"][:T] if cell in RTR_ZERO_CELLS and mm and c8 else None
def _mm_bank(weights):
  w13c, w13s, w13s6 = _bank6(weights["w13"], weights["w13_sf"], True)
  w2c, w2s, w2s6 = _bank6(weights["w2"], weights["w2_sf"], False)
  return {"ext": _built(build), "grid": torch.cuda.get_device_properties(weights["w13"].device).multi_processor_count,
          "w13c": w13c, "w13s": w13s, "w2c": w2c, "w2s": w2s, "w13f": _bank4(w13s), "w2f": _bank4(w2s), "w13s6": w13s6, "w2s6": w2s6,
          "sb6_ok": _sb6_fits(w13s) and _sb6_fits(w2s),
          "w13_gs": weights["w13_gs"].float().contiguous(), "w2_gs": weights["w2_gs"].float().contiguous(),
          "b1_ctr": torch.zeros(64, dtype=torch.int32, device=weights["w13"].device)}
WG_B8 = 4
WG_MIN_M = 57
WG_MAX_P = 4096
RT_INTS = 322 + 4096 + 2 + 32 + 128 + 2
WG_CUDA_SRC = SRC["experts_wgmma"]
WG_CPP_SRC = _declarations(WG_CUDA_SRC, ["route_gather", "wgf", "route_norm_tkr", "route_ksn"]) + SRC["experts_wgmma_host"]
WGF_CUDA_SRC = SRC["experts_wgmma_t32_fold"]
WGF_CPP_SRC = SRC["experts_wgmma_t32_fold_host"]
def _nn_route(M, pt):
  return bool(M in NN_T and pt and M in NG_T and M not in RF_T)
def _so_perm(device):
  n = torch.arange(64, device=device)
  return 16 * ((n >> 1) & 3) + 2 * (n >> 3) + (n & 1)
def _so_rows(w, sf, gated):
  if not gated:
    return w, sf
  R = w.shape[0]
  rp = (torch.arange(R // 64, device=w.device)[:, None] * 64 + _so_perm(w.device)).reshape(-1)
  idx = torch.arange(R, device=w.device).view(2, R // 16, 8).permute(1, 0, 2).reshape(-1)
  return w[rp][idx], sf[rp][idx]
def _repack_wg_so(w, sf, gated):
  R, KH = w.shape
  w, sf = _so_rows(w, sf, gated)
  s8 = sf.view(torch.uint8)
  nib = torch.stack((w & 15, w >> 4), -1).view(R, KH // 8, 16)
  nib = nib ^ ((s8 >> 7) << 3)[..., None]
  nib = torch.where(((s8 & 0x7F) == 0)[..., None], nib & 8, nib)
  nib = nib.view(R, KH // 32, 64)[:, :, _so_perm(w.device)].reshape(R, KH, 2)
  one = torch.full_like(s8, 0x38).view(torch.float8_e4m3fn)
  c, _ = _repack_wg(nib[..., 0] | (nib[..., 1] << 4), one, False)
  e5 = torch.tensor(_E5M3, dtype=torch.uint8, device=w.device)[(s8 & 0x7F).long()]
  e5 = torch.where(e5 == 0, torch.full_like(e5, 128), e5)
  return c, e5.view(R // 128, 8, 2, 8, KH // 64, 8).permute(0, 4, 1, 3, 5, 2).contiguous()
def _so_records(s):
  f = s.to(torch.int64) - 96
  RB, KC = f.shape[:2]
  f = f.view(RB, KC, 8, 8, 2, 4, 2).permute(0, 1, 4, 6, 2, 3, 5).reshape(RB, KC, 2, 2, 256)
  le = lambda v, nb: torch.stack([(v >> (8 * b)) & 255 for b in range(nb)], -1).flatten(-2)
  a = f[:, :, 0, 0] | (f[:, :, 1, 0] << 6) | ((f[:, :, 1, 1] >> 2) << 12)
  b = f[:, :, 0, 1] | ((f[:, :, 1, 1] & 3) << 6)
  r128 = torch.cat((le(a, 2), b), -1).to(torch.uint8)
  A, B = f[:, 0::2], f[:, 1::2]
  a0, b0, a1, b1 = A[:, :, 0, 0], A[:, :, 0, 1], A[:, :, 1, 0], A[:, :, 1, 1]
  a2, b2, a3, b3 = B[:, :, 0, 0], B[:, :, 0, 1], B[:, :, 1, 0], B[:, :, 1, 1]
  w = (a0 << 4) | (b0 << 20) | (a1 << 10) | (b1 << 26) | (a3 >> 2) | ((b3 >> 2) << 16)
  h = a2 | ((a3 & 3) << 6) | (b2 << 8) | ((b3 & 3) << 14)
  return torch.cat((le(w, 4), le(h, 2)), -1).to(torch.uint8).contiguous(), r128.contiguous()
def _so_bank(w, sf, gated):
  tab = torch.tensor(_f2w_tables(), dtype=torch.int64, device=w.device)
  RB = w.shape[1] // 128
  out = torch.empty((LOCAL_EXPERTS, RB, 16, 19456), dtype=torch.uint8, device=w.device)
  for e in range(LOCAL_EXPERTS):
    c, s = _repack_wg_so(w[e], sf[e], gated)
    r = _so_records(s)
    cf = _f2w_one(c, tab)
    out[e] = torch.cat((cf.view(torch.uint8).view(RB, 16, 16384), r[0], r[1].view(RB, 16, 1536)), -1)
  return out
def _prepare_own_scales(state, weights):
  wg = state["wg"]
  if wg["ok"]:
    wg["g13so"], wg["g2so"] = _so_bank(weights["w13"], weights["w13_sf"], True), _so_bank(weights["w2"], weights["w2_sf"], False)
  return state
def _wgf_build():
  flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
  name = "moe_wf_" + hashlib.sha1((WGF_CPP_SRC + WGF_CUDA_SRC + repr(flags)).encode()).hexdigest()[:12]
  return build_extension(name, cpp_sources=WGF_CPP_SRC, cuda_sources=WGF_CUDA_SRC, functions=["wgff", "wgffn"],
                     extra_cuda_cflags=flags, verbose=False)
def _wgx_build():
  flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
  name = "moe_w_" + hashlib.sha1((WG_CPP_SRC + WG_CUDA_SRC + repr(flags)).encode()).hexdigest()[:12]
  return build_extension(name, cpp_sources=WG_CPP_SRC, cuda_sources=WG_CUDA_SRC,
                     functions=["route_gather", "wgf", "wgfr2", "route_norm_tkr", "route_ksn"],
                     extra_cuda_cflags=flags, verbose=False)
def _f2w_dec(w0, w1):
  M, P = 0xFFFFFFFF, 0x81C081C0
  rotl = lambda x, k: ((x << k) | (x >> (32 - k))) & M
  by = [(w0 >> 8 * i) & 255 for i in range(4)] + [(w1 >> 8 * i) & 255 for i in range(4)]
  pm = sum(by[(0x2705 >> 4 * j) & 7] << 8 * j for j in range(4))
  r = rotl(w0, 14)
  return [w0 & P, w1 & P, (w0 << 4) & P, rotl(w0, 10) & P, (w1 << 6) & P, rotl(w1, 12) & P, (((w1 << 2) & M) ^ r) & P, (pm ^ r) & P]
def _r17_dec(w):
  M, P = 0xFFFFFFFF, 0x81C081C0
  return [w & P, (w << 6) & P, ((w << 10) | (w >> 22)) & P, (((w << 4) & M) ^ (w >> 4)) & P]
def _f2w_matrix():
  pack = lambda regs: sum(((x >> p) & 1) << (8 * r + j) for r, x in enumerate(regs) for j, p in enumerate(_PB))
  unit = lambda c: (1 << c if c < 32 else 0, 1 << (c - 32) if c >= 32 else 0)
  fcol = [pack(_f2w_dec(*unit(c))) for c in range(64)]
  gcol = [pack(_r17_dec(unit(c)[0]) + _r17_dec(unit(c)[1])) for c in range(64)]
  grow = [sum(((gcol[c] >> t) & 1) << c for c in range(64)) for t in range(64)]
  aug = [(sum(((fcol[c] >> t) & 1) << c for c in range(64)), 1 << t) for t in range(64)]
  for col in range(64):
    piv = next(k for k in range(col, 64) if (aug[k][0] >> col) & 1)
    aug[col], aug[piv] = aug[piv], aug[col]
    for k in range(64):
      if k != col and (aug[k][0] >> col) & 1:
        aug[k] = (aug[k][0] ^ aug[col][0], aug[k][1] ^ aug[col][1])
  out = []
  for i in range(64):
    m = 0
    for t in range(64):
      if (aug[i][1] >> t) & 1:
        m ^= grow[t]
    out.append(m)
  return out
def _f2w_tables():
  mm = _f2w_matrix()
  f = lambda v: sum((bin(v & m).count("1") & 1) << i for i, m in enumerate(mm))
  to64 = lambda x: x - (1 << 64) if x >= 1 << 63 else x
  return [[to64(f(b << 8 * k)) for b in range(256)] for k in range(8)]
def _f2w_one(c, tab):
  v = c.contiguous().view(torch.int64)
  o = torch.zeros_like(v)
  for k in range(8):
    o ^= tab[k][(v >> 8 * k) & 255]
  return o.view(torch.int32).view(c.shape)
def _f2w_bank(c):
  tab = torch.tensor(_f2w_tables(), dtype=torch.int64, device=c.device)
  for e in range(c.shape[0]):
    cf = _f2w_one(c[e], tab)
    c[e].copy_(cf)
    del cf
  return c
MM_PAIR_SRC = SRC["experts_gemv_pair"]
MM_PAIR_CPP = _declarations(MM_PAIR_SRC, ["mmbr_pair_lz"])
def _li_mm_pair():
  flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20", "--expt-relaxed-constexpr"]
  src = MM_PAIR_SRC
  name = "moe_mm_pair_lz_" + hashlib.sha1((MM_PAIR_CPP + src + repr(flags)).encode()).hexdigest()[:12]
  return build_extension(name, cpp_sources=MM_PAIR_CPP, cuda_sources=src, functions=["mmbr_pair_lz"], extra_cuda_cflags=flags, verbose=False)
def _prepare_mm_pair(state):
  mm = state["mm"]
  mm["mm_pair"] = {"ext": _built(_li_mm_pair), "w13c": _f2w_bank(mm["w13c"].clone()), "w2c": _f2w_bank(mm["w2c"].clone())}
def _repack_wg(w, sf, gated):
  RB, KC = w.shape[0] // 128, w.shape[1] // 64
  nib, sf = _diet_nibbles(w, sf, gated)
  n = nib.view(RB, 8, 2, 8, KC, 2, 4, 2, 4, 2)
  dw = torch.zeros((RB, KC, 8, 2, 8, 4, 4), dtype=torch.int64, device=w.device)
  for q in range(2):
    for p in range(2):
      for h in range(2):
        c = n[:, :, q, :, :, :, :, p, :, h].permute(0, 3, 1, 4, 2, 6, 5).to(torch.int64)
        dw |= c << (8 * (q + 2 * p) + 4 * h)
  word = _gf2_scramble(dw).reshape(RB, KC, 2048)
  sfv = sf.view(RB, 8, 2, 8, KC, 8).permute(0, 4, 1, 3, 5, 2).reshape(RB, KC, 1024)
  return word.contiguous(), sfv.contiguous()
def _bank_wg(w, sf, gated):
  cs, ss = zip(*(_repack_wg(w[e], sf[e], gated) for e in range(LOCAL_EXPERTS)))
  return torch.stack(cs), torch.stack(ss)
def _wg_bank(weights):
  ext = _built(_wgx_build)
  g13c, g13s = _bank_wg(weights["w13"], weights["w13_sf"], True)
  g2c, g2s = _bank_wg(weights["w2"], weights["w2_sf"], False)
  return {"ext": ext, "g13c": _f2w_bank(g13c), "g13s": g13s, "g2c": _f2w_bank(g2c), "g2s": g2s, "bext": _built(_bcp_build), "rto_ext": _built(_rto_build)}
@lru_cache(maxsize=1)
def _f3w_pos(device: torch.device):
  b, hh, L, c = torch.meshgrid(*(torch.arange(n, device=device) for n in (2, 2, 32, 16)), indexing="ij")
  return (1024 * b + 8 * L + 256 * (2 * hh + (c >> 3)) + (c & 7)).reshape(-1).to(torch.int64)
def _f3w_pack(v):
  N = v.shape[0]
  x = v.to(torch.int64)
  win = (x >= 128) & (x < 144)
  esc = ~win & (x != 0)
  cnt = esc.sum(1)
  n = torch.where(win, x - 128, torch.zeros_like(x)).view(N, 2, 2, 32, 2, 4, 2)
  w = sum((n[..., a, 0] << (4 * a)) | (n[..., a, 1] << (4 * a + 16)) for a in range(4))
  w = w.permute(0, 1, 3, 2, 4).reshape(N, 256)
  nib = torch.where(w >= 2 ** 31, w - 2 ** 32, w).to(torch.int32).view(torch.uint8).view(N, 1024)
  ent = (_f3w_pos(v.device)[None, :] << 5) | torch.where(x < 128, x - 104, x - 120)
  slot = esc.cumsum(1) - 1
  rr, cc = esc.nonzero(as_tuple=True)
  tab = torch.zeros((N, 64), dtype=torch.int64, device=v.device)
  tab[rr, slot[rr, cc]] = ent[rr, cc]
  tab = torch.where(torch.arange(64, device=v.device)[None, :] < cnt[:, None], tab, tab[:, :1])
  e16 = torch.where(tab >= 2 ** 15, tab - 2 ** 16, tab).to(torch.int16).view(torch.uint8).view(N, 128)
  return torch.cat((nib, e16), 1)
def _f3w_fits(s):
  esc = ((s < 128) | (s >= 144)) & (s != 0)
  return bool((esc.reshape(-1, 2048).sum(1) <= 64).all())
def _blob_wg(c, s):
  B, RB, KC, _ = c.shape
  cb = c.view(torch.uint8).view(B, RB, KC // 2, 2 * 8192)
  sbs = []
  for b in range(B):
    sbs.append(_f3w_pack(s[b].reshape(-1, 2048)).view(RB, KC // 2, 1152))
  return torch.cat((cb, torch.stack(sbs)), -1).contiguous()
RTO_CUDA_SRC = SRC["route_tables"]
RTO_FUNCTIONS = ["route_once_c", "route_once_cn", "route_once_cnt", "route_tk2", "route_once_f2z"]
RTOC_CPP = _declarations(RTO_CUDA_SRC, RTO_FUNCTIONS)
def _rto_build():
  flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
  name = "moe_rto_" + hashlib.sha1((RTOC_CPP + RTO_CUDA_SRC + repr(flags)).encode()).hexdigest()[:12]
  return build_extension(name, cpp_sources=RTOC_CPP, cuda_sources=RTO_CUDA_SRC, functions=RTO_FUNCTIONS, extra_cuda_cflags=flags,
                         verbose=False)
def _route_tk2(rp, state):
  r = state["routing"]
  w = torch.empty((rp.shape[0], TOP_K), dtype=torch.float32, device=rp.device)
  ids = torch.empty((rp.shape[0], TOP_K), dtype=torch.int32, device=rp.device)
  state["wg"]["rto_ext"].route_tk2(rp, r.expert_bias, w, ids, float(r.router_output_multiplier), float(r.route_scale),
                                   float(r.router_score_division_eps))
  return w, ids
def _route_discard(wg, ids, lo_t, rt, rn, w, eps, xg):
  wg["rto_ext"].route_once_f2z(ids, lo_t, rt, rn, w, eps, xg)
def _comb_discard(state, M, bcp, rt, inter, y, ids, lo_t, nloc, wts, nw, out):
  if M == 256 and bcp == 2:
    state["mm"]["ext"].combine_dz(y, ids, lo_t, 0, nloc, wts, nw, out, rt, inter)
  elif y.dtype == torch.float32:
    state["mm"]["ext"].combine8(y, ids, lo_t, 0, nloc, wts, nw, out, 0, None)
  else:
    state["mm"]["ext"].combine(y, ids, lo_t, 0, nloc, wts, nw, out)
UNP_PRE_ST = 8
BCP_SRC = SRC["experts_wgmma_t256_compact"]
_BCP_CPP = _declarations(BCP_SRC, ["bcp_route", "bcp_run"])
def _bcp_build():
  flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
  name = "moe_bcp_" + hashlib.sha1((_BCP_CPP + BCP_SRC + repr(flags)).encode()).hexdigest()[:12]
  return build_extension(name, cpp_sources=_BCP_CPP, cuda_sources=BCP_SRC, functions=["bcp_route", "bcp_run"], extra_cuda_cflags=flags,
                         verbose=False)
def _experts_wg(x, topk_weights, topk_ids, local_start, state, pgn=False, rn=None, bl=None):
  M, H = x.shape
  P = topk_ids.numel()
  wg = state["wg"]
  ids = topk_ids.to(torch.int32).contiguous()
  lo_t = local_start.to(torch.int32).reshape(-1)
  grid = 2 * state["mm"]["grid"]
  rt = torch.empty((RT_INTS,), dtype=torch.int32, device=x.device)
  pt = M in PT_T
  rows = P + 16 * (33 + P // 64) if pt else P
  xg = torch.empty((rows, H), dtype=torch.bfloat16, device=x.device)
  fold = pt and M in T32_FOLD_T and P <= 256
  if pgn and not (fold and M in PG_T and x.dtype == torch.bfloat16 and x.is_contiguous()):
    x, pgn = _pre_expert_norm(x, state["pre_expert_w"]), False
  rf = M in RF_T and pt
  ld_rf = 2 if rf else 0
  bcp = 2 if (M in BCP_T and pt and not fold and (rf if M not in NG_T else not rf)) else 0
  so = bool(pt and not fold and ((M == 128 and rf and not bcp and M in RKS_T)
                                             or (M == 256 and bcp == 2 and not rf and M in RTO_T and _nn_route(M, pt))))
  rks = bool(pt and not fold and not bcp and M not in RTO_T and M in RKS_T and P == 1024)
  nir = rks and rn is not None
  nn = _t128_long_on(so, rf, M, bl)
  tail = M in TAIL_SPLIT_T and (nn or (so and bcp == 2))
  if rn is not None and not nir and (fold or pgn or not (pt and M in RTO_T and bcp == 2 and P == 2048)):
    x, rn = _route_norm(rn, state)[2], None
  if not fold:
    if pt and M in RTO_T and bcp == 2:
      nnc = not rf and _nn_route(M, pt)
      if rn is not None:
        _route_discard(wg, ids, lo_t, rt, rn, state["pre_expert_w"], float(RMS_EPS), xg)
      else:
        (wg["rto_ext"].route_once_cnt if so else wg["rto_ext"].route_once_cn if nnc else wg["rto_ext"].route_once_c)(ids,
            lo_t, rt, x.contiguous(), xg, torch.empty((P,), dtype=torch.int32, device=x.device))
    elif nir:
      wg["ext"].route_ksn(ids, lo_t, LOCAL_EXPERTS, rt, rn, state["pre_expert_w"], float(RMS_EPS), xg, ld_rf | (4 if so else 0) | (8 if nn else 0), 128)
    else:
      (wg["bext"].bcp_route if bcp else wg["ext"].route_gather)(ids, 0, lo_t, LOCAL_EXPERTS, rt, x.contiguous(), xg,
                                                                state["mm"]["grid"],
                                                                int(pt) | ld_rf | (4 if bcp == 2 else 0) | (8 if pt and not bcp and M in RKS_T else 0) | (16 if so else 0) | (64 if nn else 0))
  inter = torch.empty((rows, 4096), dtype=torch.bfloat16, device=x.device)
  y = torch.empty((P, H), dtype=torch.float32 if _y32(pgn, M, bl) else torch.bfloat16, device=x.device)
  c13 = s13 = wg["g13so"] if so else wg["g13b"]
  c2 = s2 = wg["g2so"] if so else wg["g2b"]
  wgf = (lambda *a: wg["fext"].wgff(*a, ids, lo_t, x.contiguous())) if fold else wg["ext"].wgf
  if pgn:
    wgf = lambda *a: wg["fext"].wgffn(*a, ids, lo_t, x, state["pre_expert_w"], RMS_EPS, _t32_a(M, bl))
  if tail:
    tail_partial = wg["tq_zr"]
    tail_hdr = torch.empty((1 + TAIL_SPLIT_EXPERTS,), dtype=torch.int32, device=x.device)
  if rf and not fold and ld_rf & 2:
    wgf = lambda *a: (wg["ext"].wgfr2(*a, ids, lo_t, tail_partial, tail_hdr) if tail else wg["ext"].wgfr2(*a, ids, lo_t, ids, ids))
  if bcp:
    tun = UNP_PRE_ST if bcp == 2 and not rf and M == 256 else 0
    wgf = lambda *a: wg["bext"].bcp_run(*a, ids, lo_t, int(bcp == 2) | ld_rf | (4 if so else 0), state["dense"]["wt_unpooler"], tun,
                                        *((tail_partial, tail_hdr, TAIL_SPLIT_EXPERTS) if tail else (y, rt, 0)))
  wgf(xg, inter, y, wg["fold_cb"] if fold else rt, 0, c13, s13, state["mm"]["w13_gs"], c2, s2, state["mm"]["w2_gs"], grid, 3,
      WG_B8 | (8 if M in NG_T else 0) | (16384 if tail else 0))
  out = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
  wts = topk_weights.to(torch.float32).contiguous()
  if tail:
    state["mm"]["ext"].combine_tail(y, ids, lo_t, 0, LOCAL_EXPERTS, wts, state["post_expert_raw"], out, tail_partial, tail_hdr, rt, inter,
                                    int(M == 256 and bcp == 2))
  else:
    _comb_discard(state, M, bcp, rt, inter, y, ids, lo_t, LOCAL_EXPERTS, wts, state["post_expert_raw"], out)
  return out
def _t128_long_on(so, rf, M, bl):
  return bool(M == 128 and bl == (16, 8) and so and rf)
NPW_T = (16, 8)
_NPW = {"fn": {}, "m": {}}
NORM_RESIDUAL_SRC = (
    _CU_include
    + r"""#include <cstdint> // lint: ok E12
namespace sglang {
"""
    + _CU_NormResidualParams
    + r"""
namespace device::norm_residual {
"""
    + _CU_round_bf16
    + r"""
}
"""
    + _CU_npw_ld
    + r"""
namespace device::norm_residual_cluster {
"""
    + _CU_ReductionStorage4
    + r"""
}
namespace device::ptx {
"""
    + _CU_publish_cluster_barriers
    + r"""
}
namespace device::norm_residual_cluster {
"""
    + _CU_local_reduce
    + r"""
}
"""
    + _CU_nh_ld4
    + r"""
}
""")
def _norm_module(npw, cs, th, pf, r16=False):
  import tempfile
  from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args
  kind = "npw" if npw else "nh"
  src = "#define NPW_MODULE %d\n" % npw + NORM_RESIDUAL_SRC
  d = os.path.join(tempfile.gettempdir(), "%s_%s" % (kind, hashlib.sha1(src.encode()).hexdigest()[:12]))
  os.makedirs(d, exist_ok=True)
  p = os.path.join(d, "norm_residual_%s.cuh" % kind)
  with open(p, "w") as f:
    f.write(src)
  args = make_cpp_args(HIDDEN, th, is_arch_support_pdl(), pf, cs)
  if r16:
    wrappers = [("run_%s_%d" % (k, r), "MuseSparkNormResidualNH<%s, %s, false, %d>::run" % (args, str(k == "scale").lower(), r))
                for k in ("std", "scale") for r in (1, 2)]
  elif npw:
    wrappers = [("run_%s_%d" % (k, v), "MuseSparkNormResidualNPW<%s, %s, false, %d>::run" % (args, str(k == "scale").lower(), v))
                for k in ("std", "scale") for v in (1, 2)]
  else:
    wrappers = [("run_%s%s" % (k, r), "MuseSparkNormResidualNH<%s, %s, %s>::run" % (args, str(k == "scale").lower(), str(bool(r)).lower()))
                for r in ("", "_r") for k in ("std", "scale")]
  return load_jit("muse_spark_v12_norm_residual_" + ("r16" if r16 else "npw" if npw else "nh2"), *args, cuda_files=[p], cuda_wrappers=wrappers)
def _norm_run(fn, mod, stream, branch, router=None, nsd=None):
  out, ns = torch.empty_like(branch), torch.empty_like(stream, dtype=nsd)
  fn(branch.contiguous(), stream.contiguous(), out, ns, router, mod._cc_post_weight if mod._post_norm.has_weight else None,
     mod._cc_pre_weight if mod._pre_norm.has_weight else None, mod._cc_alpha if mod._use_residual_gate else None,
     mod._cc_beta if mod._use_residual_gate else None, float(mod._post_norm.eps), float(mod._pre_norm.eps), False)
  return out, ns, None
def _npw_pick(mod, t, rd, q1, cell):
  k = 1 if mod is _NPW["m"].get(1) else 2 if mod is _NPW["m"].get(2) else 0
  if not k or rd is not None or not (q1 or t == 8) or t not in NPW_T:
    return None
  if t != 16 and cell != (1, 8, True):
    return None
  return _NPW["fn"].get((k, t))
def _prepare_npw(state):
  from sglang.kernels.ops.muse_spark_v12.norm_residual import _cluster_launch_config
  _NPW["m"] = {1: state["attn_boundary"], 2: state["ffn_boundary"]}
  mods = {}
  for t in NPW_T:
    key = (_norm_cluster(HIDDEN, t, True),) + tuple(_cluster_launch_config(HIDDEN, t, _norm_cluster(HIDDEN, t, True)))
    if key not in mods:
      mods[key] = _norm_module(1, *key)
    for k, mod in _NPW["m"].items():
      _NPW["fn"][(k, t)] = getattr(mods[key], "run_%s_%d" % ("scale" if mod._post_norm_is_input_scale else "std", 2 if k == 1 else 1))
  return state
def _boundary(mod, stream, branch, router_dtype=None, q1=False, cell=None, nhk=False, r16=False):
  if r16 or stream.dtype == torch.float16:
    return _norm_run(_R16[(branch.shape[0], 1 if r16 else 2)], mod, stream, branch, nsd=torch.float16 if r16 else torch.float32)
  npw = _npw_pick(mod, branch.shape[0], router_dtype, q1, cell)
  if npw is not None:
    return _norm_run(npw, mod, stream, branch)
  nh = _NH["fn"].get(mod) if nhk and router_dtype is None else None
  if router_dtype is not None and nhk and mod in _NH["fnr"]:
    r = torch.empty_like(stream)
    o, s, _ = _norm_run(_NH["fnr"][mod], mod, stream, branch, r)
    return o, s, r
  if nh is not None:
    return _norm_run(nh, mod, stream, branch)
  out, new_stream, router = fused_norm_residual(
      branch, stream, mod._post_norm.eps, mod._pre_norm.eps,
      post_norm_is_input_scale=mod._post_norm_is_input_scale,
      post_weight=mod._cc_post_weight if mod._post_norm.has_weight else None,
      pre_weight=mod._cc_pre_weight if mod._pre_norm.has_weight else None,
      alpha=mod._cc_alpha if mod._use_residual_gate else None,
      beta=mod._cc_beta if mod._use_residual_gate else None,
      want_router=router_dtype is not None,
      cluster_size=_norm_cluster(branch.shape[1], branch.shape[0], q1))
  return out, new_stream, router
NORM_C8_T = 32
def _norm_cluster(h, t, q1=False):
  if q1 and t in (16, 32):
    return 16
  return 8 if (t == NORM_C8_T) else _cluster_size_for_shape(h, t)
def _cg_pool(x, cg, pdl1=None):
  out = torch.empty((1, cg["n"]), dtype=torch.bfloat16, device=x.device)
  _CGM[0].cgemv(cg["L"], cg["C"], x, cg["tab"], cg["pmax"], out, cg["base4"], *CG_CONFIGS["pooler"], int(_pool1_pdl(("pooler", 1), pdl1)), 0)
  return out
_PREB = {}
def _built(fn):
  f = _PREB.pop(fn, None)
  return fn() if f is None else f.result()
def _prep_workers():
  ncpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
  return max(4, min(16, ncpu))
def _li_lt():
  lname = "l1llt_" + hashlib.sha1(LT_SRC.encode()).hexdigest()[:12]
  return build_extension(lname, cpp_sources=LT_SRC, functions=["lt_pin_run", "lt_auto_run"], with_cuda=True, extra_cflags=["-O2"],
                     extra_ldflags=["-lcublasLt"])
def _li_rs():
  flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
  return build_extension("p10grs_" + hashlib.sha1((XA_CPP + DENSE_SRC + QB_CPP + QB_TU + O_T8_CPP + O_T8_SRC + repr(flags)).encode()).hexdigest()[:12],
                     cpp_sources=XA_CPP + QB_CPP + "\n" + O_T8_CPP, cuda_sources=[DENSE_SRC, QB_TU, O_T8_SRC], functions=["xa_run", "qb_launch", "o8rl_run"], extra_cuda_cflags=flags)
PREP_BUILDERS = (build, _wgx_build, _li_rs, _li_lt)
PREP_BUILDERS += (_wgf_build,)
PREP_BUILDERS += (_load_o_t128,)
PREP_BUILDERS += (_load_unp_t128,)
PREP_BUILDERS += (_li_mm_pair,)
PREP_BUILDERS += (_o_t128_jit,)
PREP_BUILDERS += (_bcp_build,)
PREP_BUILDERS += (_rto_build,)
PREP_BUILDERS += (_li_cg,)
PREP_BUILDERS += (_li_dx,)
DDT_AO = 1024
NORM_T256_SRC = SRC["norm_t256"]
NORM_T256_CPP = _declarations(NORM_T256_SRC, ["t256f_run"])
def _norm_t256_build():
  flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20", "--expt-relaxed-constexpr"]
  name = "t256f_" + hashlib.sha1((NORM_T256_CPP + NORM_T256_SRC + repr(flags)).encode()).hexdigest()[:12]
  return build_extension(name, cpp_sources=NORM_T256_CPP, cuda_sources=NORM_T256_SRC, functions=["t256f_run"], extra_cuda_cflags=flags)
def _prepare_norm_t256(state):
  mod = state["attn_boundary"]
  state["t256f"] = {"fn": _built(_norm_t256_build).t256f_run, "a": mod._cc_alpha.contiguous(), "b": mod._cc_beta.contiguous(),
                    "w": mod._cc_pre_weight.contiguous(), "e1": float(mod._post_norm.eps), "e2": float(mod._pre_norm.eps)}
def _t256f_n1(state, batch, length, stream, branch, ao=None):
  p = state.get("t256f")
  if not (p is not None and (batch, length) in T256F_CELLS and tuple(branch.shape) == (256, HIDDEN)
          and tuple(stream.shape) == (256, HIDDEN) and branch.dtype == torch.bfloat16 and stream.dtype == torch.float32
          and branch.is_contiguous() and stream.is_contiguous() and branch.data_ptr() % 16 == 0 and stream.data_ptr() % 16 == 0):
    return None
  out = torch.empty_like(branch)
  dz = 3
  if not (ao is not None and ao.dtype == torch.bfloat16 and ao.is_contiguous() and tuple(ao.shape) == (256, DDT_AO) and ao.data_ptr() % 128 == 0):
    dz = 1
  if branch.data_ptr() % 128 != 0:
    dz = 0
  ns = torch.empty_like(stream, dtype=torch.float16 if dz == 3 and (256, 1) in _R16 else None)
  p["fn"](branch, stream, out, ns, p["a"], p["b"], p["w"], p["e1"], p["e2"], ao if dz & 2 else branch[:0], dz)
  return out, ns, None
PREP_BUILDERS += (_norm_t256_build,)
RES16_T = (256,)
_R16 = {}
def _r16_build():
  from sglang.kernels.ops.muse_spark_v12.norm_residual import _cluster_launch_config
  return {t: _norm_module(0, 1, *_cluster_launch_config(HIDDEN, t, 1), r16=True) for t in RES16_T}
def _prepare_r16(state):
  ms = _built(_r16_build)
  for t in RES16_T:
    for r, k in ((1, "attn_boundary"), (2, "ffn_boundary")):
      _R16[(t, r)] = getattr(ms[t], "run_%s_%d" % ("scale" if state[k]._post_norm_is_input_scale else "std", r))
  return state
PREP_BUILDERS += (_r16_build,)
def _lz_pool(x, dense, state, kind=None, pdl1=None):
  mm, x = state["mm"], x.contiguous()
  if kind == "xa8":
    tac = dense["xa_tac"][("pooler", 8)]
    return _xa_run(x, dense["xa_packs"][("pooler",) + tac[:4]], tac, ("pooler", 8), (mm["lzw"], mm["lzss"]), d3=0, pdl1=pdl1)
  if kind == "c48":
    st, out = dense["c4_pkx_pooler"], torch.empty((x.shape[0], dense["pooler"].shape[0]), dtype=torch.bfloat16, device=x.device)
    st["ext"].pkw9lz(st["w"], st["rsc"], x, out, st["etab"], st["ecnt"], st["T"] | (RTR_SMEM_PCT << 32) | (int(_pool1_pdl(("pooler", 8), pdl1)) << 40), mm["lzw"], mm["lzss"])
    return out
  tac = dense["xa_tac"][("pooler", 16)]
  return _xa_run(x, dense["xa_packs"][("pooler",) + tac[:4]], tac, ("pooler", 16), (mm["lzw"], mm["lzss"]), pdl1=pdl1)
def _prepare_lz(state):
  mm = state["mm"]
  mm["lzw"] = state["pre_expert_w"].float().contiguous()
  mm["lzss"] = torch.zeros(16 * 32, dtype=torch.float32, device=mm["w13c"].device)
  return state
def _pool_t8_kind(cfg):
  if cfg["batch"] != 1 or cfg["q_len"] != 8:
    return False
  return "xa8" if cfg["window"] else "c48"
def _comb8_mode(M):
  return 4 if M in C8EE_T else 3 if M in COMB8_HOIST_T else 0
def _vendored_routes(device):
  routes = {"vd_mod": None, "workspace": (torch.zeros(_attn_WORKSPACE_MIN_ROWS * _attn_HEAD_DIM, dtype=torch.float32, device=device),
                                          torch.zeros(_attn_WORKSPACE_MIN_ROWS, dtype=torch.float32, device=device),
                                          torch.zeros(_attn_WORKSPACE_MIN_ROWS, dtype=torch.int32, device=device))}
  for theta in (ROPE_THETA, 0.0):
    _attn_inv_freq(theta, device)
  _attn_num_sms(device)
  return routes
def _prepare_noarena(weights, routes):
  with concurrent.futures.ThreadPoolExecutor(max_workers=_prep_workers()) as pool:
    for fn in PREP_BUILDERS:
      _PREB[fn] = pool.submit(fn)
    state = _prepare_host(weights)
    state["routes"] = routes
    routes["vd_mod"] = _built(_li_vj)
    _prepare_mm_pair(state)
  return state
def _prepare_host(weights):
  device = weights["qkv_gate"].device
  router = weights["router"]
  hi = router.to(torch.bfloat16)
  lo = (router - hi.float()).to(torch.bfloat16)
  inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64))
  freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
  pre_ffn = _norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], HIDDEN, RMS_EPS)
  next_pre_attn = _norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS)
  post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True,
                    post_norm_gain_center_type="one", residual_id=1)
  post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
                   is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
  post_expert = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_expert_norm"], D_EXPERT, POST_NORM_EPS,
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
      "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
      "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
      "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
      "pre_expert_norm": _norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], D_EXPERT, RMS_EPS),
      "post_expert_w": post_expert._get_effective_weight().detach().to(torch.bfloat16),
      "bank": _marlin_bank(weights),
      "mm": _mm_bank(weights),
      "wg": _wg_bank(weights),
      "post_expert_raw": weights["post_expert_norm"].contiguous(),
      "side_stream": torch.cuda.Stream(device, priority=-1),
      "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
  }
  del freqs
  for name in ("qkv_gate", "pooler", "unpooler"):
    state["dense"]["wt_" + name] = state["dense"][name].t().contiguous()
  _VF["ext"] = state["mm"]["ext"]
  _VF["cps"] = max(1, _VF["ext"].vfull(int(USE_PDL), *[0] * 9, 0.0, *[0] * 7, 1))
  for v in (8,):
    _VF["ext"].vfull(v, *[0] * 9, 0.0, *[0] * 7, 1)
  for v in (12, 13):
    _VF["ext"].vfullh(v, *[0] * 9, 0.0, *[0] * 7, 1)
  for v in (14, 15):
    _VF["ext"].vfrx(v, *[0] * 9, 0.0, *[0] * 7, 1, *[0] * 7, 0.0)
  for name in ("attn_boundary", "ffn_boundary"):
    state[name]._ensure_cached_weights(torch.bfloat16)
  state["pre_expert_w"] = state["pre_expert_norm"]._get_effective_weight().detach().contiguous()
  for w in (state["dense"]["qkv_gate"], state["dense"]["o"], state["dense"]["pooler"],
            state["dense"]["unpooler"][:UNPOOL_SLICE], state["dense"]["unpooler"]):
    for hi, tactic in WSK_PLAN.get(tuple(w.shape), {}).items():
      _WSK_FNS[(w.shape[0], w.shape[1], hi, torch.bfloat16)] = _wsk_build(w, tactic)
      _gemm(torch.zeros((hi, w.shape[1]), dtype=torch.bfloat16, device=w.device), w)
  sl = state["dense"]["unpooler"][:UNPOOL_SLICE]
  buf = torch.zeros((SLICED_UNPOOL_MAX_TOKENS, HIDDEN), dtype=torch.bfloat16, device=sl.device)
  _PAD_BUFS[sl.device] = (buf, _wsk_build_padded(sl, WSK_PLAN[tuple(sl.shape)][8], buf))
  rp = torch.cat([state["router_hi_t"].t(), state["router_lo_t"].t(), state["dense"]["pooler"]], 0).contiguous()
  state["router_pool"] = rp
  for hi, tactic in WSK_PLAN[(4096, 8192)].items():
    _WSK_FNS[(rp.shape[0], rp.shape[1], hi, torch.float32)] = _wsk_build(rp, tactic, torch.float32)
    _gemm(torch.zeros((hi, rp.shape[1]), dtype=torch.bfloat16, device=rp.device), rp, torch.float32)
  rhi, rlo = state["router_hi_t"].t(), state["router_lo_t"].t()
  state["router_hilo_t"] = torch.cat([rhi, rlo], 0).t().contiguous()
  state["router_cat"] = torch.cat([rhi, rlo], 1).contiguous()
  state["router_cnt"] = torch.zeros(16 * 64, dtype=torch.int32, device=rhi.device)
  state["rtr_zero"] = torch.zeros((16, rhi.shape[0]), dtype=torch.float32, device=rhi.device)
  for nt in (1, 2, 4):
    _RTR_SPLIT[nt] = torch.cuda._compile_kernel(RTR_SPLIT_SRC, f"k1rr<{nt}>", compute_capability="90a")
  _RTR_ACC[:] = [torch.cuda._compile_kernel(RTR_SPLIT_SRC, "k1rr<2, true>", compute_capability="90a")]
  for m in (1, 16, 32):
    _router_k1r(torch.zeros((m, rhi.shape[1]), dtype=torch.bfloat16, device=rhi.device), state["router_cat"],
                state["router_cnt"])
  _prepare_c4(state)
  d = state["dense"]
  d["router_pool"] = state["router_pool"]
  d["wt_router_pool"] = state["router_pool"].t().contiguous()
  d["zero_qkv_gate"] = torch.zeros(d["qkv_gate"].shape[0], dtype=torch.bfloat16, device=d["qkv_gate"].device)
  for m in [lo for lo, _ in RPBIG_BANDS]:
    torch.mm(torch.zeros((m, HIDDEN), dtype=torch.bfloat16, device=state["router_pool"].device), state["router_pool"].t(),
             out_dtype=torch.float32)
  _prepare_wg(state, device)
  _prepare_images(state, weights)
  return state
def _prepare_wg(state, device):
  wg = state["wg"]
  wg["ok"] = state["mm"]["sb6_ok"] and _f3w_fits(wg["g13s"]) and _f3w_fits(wg["g2s"])
  if wg["ok"]:
    wg["g13b"] = _blob_wg(wg.pop("g13c"), wg.pop("g13s"))
    wg["g2b"] = _blob_wg(wg.pop("g2c"), wg.pop("g2s"))
  else:
    for k in ("g13c", "g13s", "g2c", "g2s"):
      del wg[k]
  torch.cuda.empty_cache()
  wg["fext"] = _built(_wgf_build)
  wg["fold_cb"] = torch.zeros((64,), dtype=torch.int32, device=device)
  wg["tq_zr"] = torch.zeros((max(TAIL_SPLIT_T) * TOP_K, 4096), dtype=torch.float32, device=device)
def _prepare_images(state, weights):
  _prepare_lt(state["dense"])
  d = state["dense"]
  for name, bands in DENSE_PICK.items():
    for lo, _, _, _ in bands:
      _dense_pick(torch.zeros((lo, HIDDEN if name != "unpooler" else d["unpooler"].shape[1]), dtype=torch.bfloat16,
                              device=d["qkv_gate"].device), d, name, f32=name == "router_pool")
  _RS.append(_built(_li_rs))
  _prepare_dense(d)
  _prepare_rk1(state)
  _prepare_cg(d)
  _prepare_rop(state, weights)
  _prepare_o_t8(d)
  w = d["pooler"]
  state["poolcg"] = dict(cg_compress(w.contiguous(), CG_CONFIGS["pooler"][0]), n=w.shape[0])
  _prepare_o_t128(state)
  _prepare_unp_t128(d)
  _prepare_dx(d)
  _prepare_norm_t256(state)
def _experts(x, topk_weights, topk_ids, local_start, state, verify=False, pen=False, pgn=False, lzp=False, rn=None, bl=None, rtr_zero=None):
  num_tokens, size_k = x.shape
  wgx = num_tokens in WG_T
  wg_fits = (WG_MIN_M <= num_tokens or wgx) and num_tokens * TOP_K <= WG_MAX_P and state["wg"]["ok"]
  if rn is not None and (pen or pgn or lzp or not wg_fits):
    x, rn = _route_norm(rn, state)[2], None
  if pgn and not wg_fits:
    x, pgn = _pre_expert_norm(x, state["pre_expert_w"]), False
  if num_tokens <= MM_MAX_TOKENS and num_tokens < WG_MIN_M and not wgx:
    return _experts_mm(x.contiguous(), topk_ids.to(torch.int32).contiguous(),
                       topk_weights.to(torch.float32).contiguous(), LOCAL_EXPERTS, state,
                       local_start.to(torch.int32).reshape(-1), verify=verify, pen=pen, lzp=lzp, rtr_zero=rtr_zero)
  if pen:
    x = _pre_expert_norm(x, state["pre_expert_w"])
  if wg_fits:
    return _experts_wg(x, topk_weights, topk_ids, local_start, state, pgn=pgn, rn=rn, bl=bl)
  bank = state["bank"]
  size_n = bank["size_n"]
  gemm1_n = 2 * size_n
  topk_weights = topk_weights.to(torch.float32).contiguous()
  for block_size_m in BLOCK_SIZE_M_CANDIDATES:
    if num_tokens * TOP_K / LOCAL_EXPERTS / block_size_m < 0.9:
      break
  local_ids = bank["ep_table"].index_select(0, torch.add(topk_ids, local_start, alpha=N_EXPERTS).view(-1)).view(topk_ids.shape)
  sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_size_m, N_EXPERTS,
                                                              ignore_invalid_expert=True)
  cache2 = torch.empty((num_tokens * TOP_K, size_n), device=x.device, dtype=x.dtype)
  cache13 = torch.empty((num_tokens * TOP_K * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
  cache1 = cache13[: num_tokens * TOP_K * gemm1_n].view(-1, gemm1_n)
  cache3 = cache13[: num_tokens * TOP_K * size_k].view(-1, size_k)
  common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                use_fp32_reduce=True, is_zp_float=False)
  ws = bank["workspace"]
  cache1 = moe_wna16_marlin_gemm(
      x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
      sorted_ids, block_experts, n_padded, topk_weights, top_k=TOP_K,
      size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
  silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
  y = moe_wna16_marlin_gemm(
      cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
      sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
      size_m=num_tokens * TOP_K, size_n=size_k, size_k=size_n, **common).view(num_tokens, TOP_K, size_k)
  return _post_norm_sum(y, topk_weights, state["post_expert_w"], local_ids)
@triton.jit
def _route_sel(keys, scores, sel, offs):
  m = tl.where(sel, -float("inf"), keys)
  i = tl.argmax(m, axis=0)
  hit = offs == i
  return i, tl.sum(tl.where(hit, scores, 0.0), axis=0), sel | hit
@triton.jit
def _route_norm_part(X, W, Y, eps, stride_x, row, N: tl.constexpr, USE_PDL: tl.constexpr):
  offs = tl.arange(0, N)
  w = tl.load(W + offs).to(tl.float32)
  if USE_PDL:
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
  t = tl.arange(0, 128)
  v = tl.arange(0, 4)
  acc = tl.zeros([128], dtype=tl.float32)
  for k in tl.static_range(N // 512):
    x = tl.load(X + row * stride_x + k * 512 + t[:, None] * 4 + v[None, :]).to(tl.bfloat16).to(tl.float32)
    x02, x13 = tl.split(tl.reshape(x, [128, 2, 2]))
    x0, x2 = tl.split(x02)
    x1, x3 = tl.split(x13)
    acc = tl.fma(x0, x0, acc)
    acc = tl.fma(x1, x1, acc)
    acc = tl.fma(x2, x2, acc)
    acc = tl.fma(x3, x3, acc)
  s = tl.sum(tl.reshape(acc, [4, 2, 16]), axis=1)
  s = tl.sum(tl.reshape(s, [4, 2, 8]), axis=1)
  s = tl.sum(tl.reshape(s, [4, 2, 4]), axis=1)
  s = tl.sum(tl.reshape(s, [4, 2, 2]), axis=1)
  s = tl.sum(s, axis=1)
  s = tl.sum(tl.reshape(s, [2, 2]), axis=0)
  total = tl.sum(s, axis=0)
  rstd = tl.rsqrt(total * (1.0 / N) + eps)
  x = tl.load(X + row * stride_x + offs).to(tl.bfloat16).to(tl.float32)
  tl.store(Y + row * N + offs, (w * (rstd * x)).to(tl.bfloat16))
@triton.jit
def _route_part(RP, WTS, IDS, mult, scale, deps, stride_x, row, eo, bias, E: tl.constexpr):
  rp = RP + row * stride_x
  g = tl.load(rp + eo) + tl.load(rp + E + eo)
  g = g * mult
  sg = tl.sigmoid(g)
  keys = sg + bias
  sel = tl.zeros([E], dtype=tl.int1)
  i0, s0, sel = _route_sel(keys, sg, sel, eo)
  i1, s1, sel = _route_sel(keys, sg, sel, eo)
  i2, s2, sel = _route_sel(keys, sg, sel, eo)
  i3, s3, sel = _route_sel(keys, sg, sel, eo)
  i4, s4, sel = _route_sel(keys, sg, sel, eo)
  i5, s5, sel = _route_sel(keys, sg, sel, eo)
  i6, s6, sel = _route_sel(keys, sg, sel, eo)
  i7, s7, _ = _route_sel(keys, sg, sel, eo)
  ssum = s0 + s1 + s2 + s3 + s4 + s5 + s6 + s7
  ssum = ssum + deps
  inv = scale / ssum
  oi = IDS + row * 8
  ow = WTS + row * 8
  tl.store(oi + 0, i0.to(tl.int32))
  tl.store(oi + 1, i1.to(tl.int32))
  tl.store(oi + 2, i2.to(tl.int32))
  tl.store(oi + 3, i3.to(tl.int32))
  tl.store(oi + 4, i4.to(tl.int32))
  tl.store(oi + 5, i5.to(tl.int32))
  tl.store(oi + 6, i6.to(tl.int32))
  tl.store(oi + 7, i7.to(tl.int32))
  tl.store(ow + 0, s0 * inv)
  tl.store(ow + 1, s1 * inv)
  tl.store(ow + 2, s2 * inv)
  tl.store(ow + 3, s3 * inv)
  tl.store(ow + 4, s4 * inv)
  tl.store(ow + 5, s5 * inv)
  tl.store(ow + 6, s6 * inv)
  tl.store(ow + 7, s7 * inv)
def _router_route_fused(x, w, state, p1=False):
  tokens, k = x.shape
  e = w.shape[0]
  splits = k // 1024
  part = torch.empty((splits, ROUTER_FP32_MAX_TOKENS, e), dtype=torch.float32, device=x.device)
  if tokens == 1:
    if p1:
      _pool1_prog(torch.cuda.current_stream())
    _router_partial_t1_kernel[(e // 2, splits)](x, w, part, tokens, K=k, E=e, ROWS=ROUTER_FP32_MAX_TOKENS, BLOCK_E=2, BLOCK_K=1024, num_warps=4, launch_pdl=True)
    return _reduce_route(part, tokens, state)
  _router_partial_kernel[(e // 2, splits)](x, w, part, tokens, K=k, E=e, BLOCK_T=ROUTER_FP32_MAX_TOKENS,
                                                 BLOCK_E=2, BLOCK_K=1024, num_warps=4, launch_pdl=False)
  return _reduce_route(part, tokens, state)
def _reduce_route(part, tokens, state):
  logits = torch.empty((tokens, part.shape[2]), dtype=torch.float32, device=part.device)
  _router_reduce_kernel[(tokens,)](part, logits, E=part.shape[2], SPLITS=part.shape[0], BLOCK_T=ROUTER_FP32_MAX_TOKENS, num_warps=2)
  return state["routing"](None, logits, TOP_K, True)
@triton.jit
def _router_partial_t1_kernel(x_ptr, w_ptr, part_ptr, T, K: tl.constexpr, E: tl.constexpr, ROWS: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_K: tl.constexpr):
  e = tl.program_id(0) * BLOCK_E + tl.arange(0, BLOCK_E)
  s = tl.program_id(1)
  k = s * BLOCK_K + tl.arange(0, BLOCK_K)
  tl.extra.cuda.gdc_wait()
  w = tl.load(w_ptr + e[:, None] * K + k[None, :])
  x = tl.load(x_ptr + k, mask=(k < K) & (0 < T), other=0.0)
  tl.store(part_ptr + s * ROWS * E + e, tl.sum(w * x[None, :], axis=1))
@triton.jit
def _route_norm_kernel(RP, BIAS, WTS, IDS, mult, scale, deps, X, W, Y, eps, stride_x,
                       E: tl.constexpr, N: tl.constexpr, USE_PDL: tl.constexpr):
  row = tl.program_id(0)
  eo = tl.arange(0, E)
  if tl.program_id(1) == 0:
    _route_norm_part(X, W, Y, eps, stride_x, row, N, USE_PDL)
  else:
    bias = tl.load(BIAS + eo)
    if USE_PDL:
      tl.extra.cuda.gdc_wait()
      tl.extra.cuda.gdc_launch_dependents()
    _route_part(RP, WTS, IDS, mult, scale, deps, stride_x, row, eo, bias, E)
def _route_norm(rp, state):
  r = state["routing"]
  tokens = rp.shape[0]
  w = torch.empty((tokens, TOP_K), dtype=torch.float32, device=rp.device)
  ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=rp.device)
  out = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=rp.device)
  _route_norm_kernel[(tokens, 2)](rp, r.expert_bias, w, ids, r.router_output_multiplier, r.route_scale,
                                r.router_score_division_eps, rp[:, 2 * N_EXPERTS:], state["pre_expert_w"], out, RMS_EPS,
                                rp.stride(0), E=N_EXPERTS, N=D_EXPERT, USE_PDL=USE_PDL, num_warps=4, launch_pdl=USE_PDL)
  return w, ids, out
def _route_tkr(rp, state):
  r = state["routing"]
  w = torch.empty((rp.shape[0], TOP_K), dtype=torch.float32, device=rp.device)
  ids = torch.empty((rp.shape[0], TOP_K), dtype=torch.int32, device=rp.device)
  state["wg"]["ext"].route_norm_tkr(rp, r.expert_bias, w, ids, float(r.router_output_multiplier),
                                    float(r.route_scale), float(r.router_score_division_eps))
  return w, ids
def _qkf_t1(x):
  return x.shape[0] == 1
def _win_fold_on(data, cfg, x_attn):
  return (cfg["q_len"] == 1 and bool(cfg["window"]) and _f1_applies(cfg) and not _qkf_t1(x_attn)
          and data["positions"].dtype == torch.int64 and data["cache_loc"].dtype == torch.int64)
def _f1_attention_fold(data, qkv, state):
  cfg = data["config"]
  batch, hq, hkv, d = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
  device = qkv.device
  nsplit = _f1_nsplit(cfg, device, data["page_table"])
  mid_o, mid_lse = _split_ws(batch, hq, nsplit, d, device)
  k_cache = data["k_cache"].view(torch.uint8).view(-1, hkv * d)
  v_cache = data["v_cache"].view(torch.uint8).view(-1, hkv * d)
  wo = _f3_wo_ld(cfg, nsplit, data["page_table"])
  rope = bool(cfg["rope_theta"])
  _VF["ext"].f1_fold_launch(
      k_cache, v_cache, data["page_table"], data["cache_seqlens"], data["k_scale"], data["v_scale"], mid_o, mid_lse,
      float(cfg["sm_scale"] * cfg["qk_scale_factor"]), int(cfg["window"]), int(nsplit), int(batch), USE_PDL,
      _f3_smem(cfg, nsplit, data["page_table"], wo), wo, qkv, data["positions"],
      state["cos_sin"] if rope else data["k_scale"], data["cache_loc"], float(RMS_EPS), int(rope), 1)
  return _merge_out(mid_o, mid_lse, qkv, cfg, nsplit, batch <= MERGE_TRIG_MAX_DECODE_BATCH)
FA3_MIDQ_MIN_T = 512
def _fa3_attention(data, q, qkv, state):
  cfg = data["config"]
  batch, hq, hkv, d = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
  tokens = batch * cfg["q_len"]
  descale = {}
  if cfg["kv_scale"] != 1.0:
    descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv), v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
  out = flash_attn_with_kvcache(q=q.view(tokens, hq, d), k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"],
                                cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=cfg["q_len"],
                                softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True, window_size=(-1, -1),
                                scheduler_metadata=data["scheduler_metadata"], **descale)
  out = out[0] if isinstance(out, tuple) else out
  return state["o_norm_gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), qkv[:, (hq + 2 * hkv) * d:])
def _qk_norm_store(qkv, q, data, state, cfg, tokens, rope):
  hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
  k_cache, v_cache = data["k_cache"], data["v_cache"]
  n_rows = tokens * (hq + 2 * hkv)
  block_m, num_warps = _triton_config(n_rows)
  _qk_norm_kv_store_kernel[(triton.cdiv(n_rows, block_m),)](
      qkv, q, data["positions"] if rope else qkv, state["cos_sin"] if rope else qkv,
      k_cache.view(-1, hkv * d), v_cache.view(-1, hkv * d), data["cache_loc"],
      data["k_scale"], data["v_scale"], RMS_EPS, qkv.stride(0), n_rows,
      NUM_Q_HEADS=hq, NUM_KV_HEADS=hkv, D=d, BD=triton.next_power_of_2(d), BLOCK_M=block_m,
      HAS_ROPE=rope, USE_PDL=USE_PDL, num_warps=num_warps,
      launch_pdl=USE_PDL)
_NH = {"fn": {}, "fnr": {}}
def _prepare_tail(state):
  from sglang.kernels.ops.muse_spark_v12.norm_residual import _cluster_launch_config
  cs = _norm_cluster(HIDDEN, 16, True)
  m = _norm_module(0, cs, *_cluster_launch_config(HIDDEN, 16, cs))
  mod = state["attn_boundary"]
  _NH["fn"][mod] = m.run_scale if mod._post_norm_is_input_scale else m.run_std
  _NH["fnr"][mod] = m.run_scale_r if mod._post_norm_is_input_scale else m.run_std_r
  return state
def kernel_fn(data, state):
  cfg = data["config"]
  rop = {}
  batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
  cell = (batch, length, cfg["window"] > 0)
  nhk = cell in NH_KEYS
  hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
  dense = state["dense"]
  x_attn = data["attn_input"]
  k_cache, v_cache = data["k_cache"], data["v_cache"]
  rope = bool(cfg["rope_theta"])
  q = torch.empty((tokens, hq * d), dtype=FP8, device=x_attn.device)
  if _vendored_shape(cfg) and _fo3_fits(data, cfg):
    qkv = _gemm_wt(x_attn, dense, "qkv_gate", cell=cell)
    _rop_ls(data, state, tokens, rop)
    o = _vd__launch(state["routes"], {"config": cfg, "qkv": qkv, "seq_lens": data["seq_lens"], "cache_loc": data["cache_loc"],
                     "k_cache": k_cache, "v_cache": v_cache, "page_table": data["page_table"],
                     "k_scale": data["k_scale"], "v_scale": data["v_scale"]}, pdl=tokens <= 32 or cell == (16, 8, True)).view(tokens, hq * d)
  else:
    _vfd = False
    if _qkf_t1(x_attn):
      st = dense["c4_pkx_qkv_gate"]
      qkv = torch.empty((1, dense["qkv_gate"].shape[0]), dtype=torch.bfloat16, device=x_attn.device)
      st["ext"].pkw9q(st["w"], st["rsc"], x_attn.contiguous(), qkv, st["etab"], st["ecnt"], st["T"], q,
                      data["positions"] if rope else data["cache_loc"], state["cos_sin"] if rope else data["k_scale"],
                      k_cache.view(-1, hkv * d), v_cache.view(-1, hkv * d), data["cache_loc"], data["k_scale"],
                      data["v_scale"], RMS_EPS, hq, hkv, int(rope), 1)
    else:
      qkv = _gemm_wt(x_attn, dense, "qkv_gate", cell=(batch, length))
      _vfd = _vfold_applies(data, cfg, qkv)
      if not _win_fold_on(data, cfg, x_attn) and not _vfd:
        _qk_norm_store(qkv, q, data, state, cfg, tokens, rope)
    if _win_fold_on(data, cfg, x_attn):
      o = _f1_attention_fold(data, qkv, state)
    elif not cfg["window"] and (length > 8 and tokens >= 72 or 1 < length < 8 and tokens > FA3_MIDQ_MIN_T):
      o = _fa3_attention(data, q, qkv, state)
    else:
      o = _f1_attention(data, q, qkv) if _f1_applies(cfg) else _split_kv_attention(data, q, qkv, fold=_vfd)
  o128 = _dx_run(o.contiguous(), dense, "o", cell) if ("o", o.shape[0]) in DX_ROUTES else o_proj_t128(o, cfg, dense)
  if o128 is not None:
    attn_output = o128
  elif _o_t8_cell(cfg):
    attn_output = o_proj_t8(o, dense)
  else:
    pick = _lt_pick("o", o.shape[0])
    attn_output = None if pick is None else torch.empty((o.shape[0], dense["o"].shape[0]), dtype=torch.bfloat16, device=o.device)
    if pick is not None and not _LTX["lt"].lt_pin_run(o.contiguous(), dense["o"], attn_output, dense["lt_ws"], pick[1], pick[0]):
      attn_output = None
    if attn_output is None:
      attn_output = _cg_o(o, dense, cfg["window"] > 0) if o.shape[0] == 1 else (_gemm_wt(o, dense, "o", cell=cell) if (("o", o.shape[0]) in dense["xa_tac"]) else _gemm(o, dense["o"]))
  _rop_la(attn_output, state, rop)
  rpbig = any(lo <= tokens <= hi for lo, hi in RPBIG_BANDS)
  pen = False
  pgn = False
  lzp = False
  rn = None
  rtr_zero = None
  if rpbig:
    n1 = _t256f_n1(state, batch, length, data["stream"], attn_output, o.reshape(o.shape[0], -1) if o.is_contiguous() else None)
    ffn_input, stream, _ = n1 or _boundary(state["attn_boundary"], data["stream"], attn_output, router_dtype=None, q1=length == 1, cell=cell, nhk=nhk,
                                          r16=(tokens, 1) in _R16)
    rp = _lp_run(ffn_input, dense) if (batch, length) == (16, 8) else _bn_run(ffn_input, dense)
    if rp is None:
      rp = _dense_pick(ffn_input, dense, "router_pool", f32=True)
    if rp is None:
      rp = torch.mm(ffn_input, state["router_pool"].t(), out_dtype=torch.float32)
    if (batch, length) in TK_CELLS:
      rn = rp
      topk_weights, topk_ids = _route_tk2(rp, state) if tokens == 256 else _route_tkr(rp, state)
      expert_input = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=rp.device)
    else:
      topk_weights, topk_ids, expert_input = _route_norm(rp, state)
  else:
    pen = tokens == 1
    pgn = bool(tokens in PG_T and length == 1 and not pen)
    lzp = state["mm"]["sb6_ok"] and (tokens == 16 or _pool_t8_kind(cfg))
    rtr_zero = _rtr_zero(state, (batch, length), tokens)
    expert_input, stream, topk_weights, topk_ids = _router_pooler(data, attn_output, tokens, dense, state, pen=pen, rop=rop, pgn=pgn, lzp=lzp, cell=cell, nhk=nhk, rtr_zero=rtr_zero)
  expert_output = _experts(expert_input, topk_weights, topk_ids, data["local_start"], state, verify=length > 1,
                           pen=pen, pgn=pgn, lzp=lzp, rn=rn, bl=(batch, length), rtr_zero=rtr_zero)
  return _ffn_tail(expert_output, stream, tokens, dense, state, topk_ids, q1=length == 1, cell=cell, nhk=nhk)
RTR_SPLIT_SRC = SRC["router_splitk"]
_RTR_SPLIT = {}
_RTR_ACC = []
RTR_SMEM_PCT = 76
RTR_SMEM_SRC = SRC["router_splitk_smem"]
_RTR_SMEM = []
def _router_k1s(x, w, cnt, k, p1=False):
  out = torch.empty((x.shape[0], 256), dtype=torch.float32, device=x.device)
  if p1:
    _pool1_prog(torch.cuda.current_stream())
  k(grid=(16, 16, 1), block=(128, 1, 1), args=[x, w, out, cnt, x.shape[0]])
  return out
def _prepare_rtr_smem(state):
  k = torch.cuda._compile_kernel(RTR_SPLIT_SRC + RTR_SMEM_SRC, "k1rs<1>", compute_capability="90a")
  _carveout(k.func, int(RTR_SMEM_PCT))
  _RTR_SMEM[:] = [k]
  return state
def _rtr_split_nt(m):
  return 1 if m <= 8 else 2 if m <= 16 else 4
def _router_k1r(x, w, cnt):
  m = x.shape[0]
  out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
  _RTR_SPLIT[_rtr_split_nt(m)](grid=(16, 16, 1), block=(128, 1, 1), args=[x, w, out, cnt, m])
  return out
def _router_acc(x, w, cnt, rtr_zero):
  _RTR_ACC[0](grid=(16, 16, 1), block=(128, 1, 1), args=[x, w, rtr_zero, cnt, x.shape[0]])
  return rtr_zero
RK1_CFG = {32: (32, 64, 128, 512, 4, (2))}
@triton.jit
def _rk1(x_ptr, hi_ptr, lo_ptr, out_ptr, cnt_ptr, ts_ptr, K: tl.constexpr, E: tl.constexpr, BT: tl.constexpr, BE: tl.constexpr,
         BK: tl.constexpr, KS: tl.constexpr, NS: tl.constexpr, USE_PDL: tl.constexpr):
  pe = tl.program_id(0)
  pt = tl.program_id(1)
  s = tl.program_id(2)
  e = pe * BE + tl.arange(0, BE)
  t = pt * BT + tl.arange(0, BT)
  if USE_PDL:
    tl.extra.cuda.gdc_wait()
  acc = tl.zeros([BE, BT], dtype=tl.float32)
  for kk in tl.range(0, KS, BK, num_stages=NS):
    k = s * KS + kk + tl.arange(0, BK)
    h = tl.load(hi_ptr + e[:, None] * K + k[None, :])
    lo = tl.load(lo_ptr + e[:, None] * K + k[None, :])
    xt = tl.load(x_ptr + t[None, :] * K + k[:, None])
    acc = tl.dot(h, xt, acc, input_precision="ieee")
    acc = tl.dot(lo, xt, acc, input_precision="ieee")
  if USE_PDL:
    tl.extra.cuda.gdc_launch_dependents()
  a = tl.reshape(tl.trans(acc), [BT, BE // 4, 2, 2])
  aj0, aj1 = tl.split(a)
  a0, a2 = tl.split(aj0)
  a1, a3 = tl.split(aj1)
  p = ts_ptr + t[:, None] * E + (pe * BE + 4 * tl.arange(0, BE // 4))[None, :]
  tl.inline_asm_elementwise("red.global.add.v4.f32 [$1], {$2, $3, $4, $5};\n\tmov.u32 $0, 0;", "=r,l,f,f,f,f",
                            [p.to(tl.int64), a0, a1, a2, a3], dtype=tl.int32, is_pure=False, pack=1)
  tl.debug_barrier()
  tk = tl.atomic_add(cnt_ptr + pt * tl.num_programs(0) + pe, 1, sem="acq_rel", scope="gpu")
  q = t[:, None] * E + e[None, :]
  lm = (q >= 0) & (tk % tl.num_programs(2) == tl.num_programs(2) - 1)
  v = tl.load(ts_ptr + q, mask=lm, other=0.0, cache_modifier=".cg")
  tl.store(out_ptr + q, v, mask=lm)
  tl.store(ts_ptr + q, tl.zeros([BT, BE], dtype=tl.float32), mask=lm)
def _router_rk1(x, state):
  m, k = x.shape
  hi, lo = state["router_hi"], state["router_lo"]
  e = hi.shape[0]
  bt, be, bk, ks, warps, stages = RK1_CFG[m]
  grid = (e // be, m // bt, k // ks)
  out = state["rk1_out"][m]
  _rk1[grid](x, hi, lo, out, state["rk1_tk"][m], state["rk1_sc"][m], K=k, E=e, BT=bt, BE=be, BK=bk, KS=ks,
             NS=stages, num_warps=warps, num_stages=stages, USE_PDL=USE_PDL, launch_pdl=USE_PDL)
  return out
ROP_T = (32,)
ROP_LS_CFG = (64, 64, 512, 4, 3)
ROP8_LS_CFG = (64, 64, 256, 4, 3)
ROP_LA_CFG = (64, 64, 128, 4, 3)
LSP_CFG = (64, 64, 256, 4, 3)
ROP_CARVEOUT_PCT = 76
ROP_SL = 512
ROP_FIN_BE = 64
@triton.jit
def _rop_mm(x_ptr, g_ptr, w_ptr, hi_ptr, lo_ptr, part_ptr, K: tl.constexpr, E: tl.constexpr, BT: tl.constexpr, BE: tl.constexpr,
            BK: tl.constexpr, KS: tl.constexpr, NS: tl.constexpr, TP: tl.constexpr):
  pe = tl.program_id(0)
  s = tl.program_id(1)
  e = pe * BE + tl.arange(0, BE)
  t = tl.arange(0, TP)
  tm = t < BT
  acc = tl.zeros([BE, TP], dtype=tl.float32)
  for kk in tl.range(0, KS, BK, num_stages=NS):
    k = s * KS + kk + tl.arange(0, BK)
    h = tl.load(hi_ptr + e[:, None] * K + k[None, :])
    lo = tl.load(lo_ptr + e[:, None] * K + k[None, :])
    xp = x_ptr + t[None, :] * K + k[:, None]
    xt = tl.load(xp, mask=tm[None, :], other=0.0) if TP > BT else tl.load(xp)
    xf = xt.to(tl.float32) * (tl.load(g_ptr + k) * (1.0 + tl.load(w_ptr + k)))[:, None]
    xh = xf.to(tl.bfloat16)
    xl = (xf - xh.to(tl.float32)).to(tl.bfloat16)
    acc = tl.dot(h, xh, acc, input_precision="ieee")
    acc = tl.dot(lo, xh, acc, input_precision="ieee")
    acc = tl.dot(h, xl, acc, input_precision="ieee")
  pp = part_ptr + (s * BT + t[None, :]) * E + e[:, None]
  if TP > BT:
    tl.store(pp, acc, mask=tm[None, :])
  else:
    tl.store(pp, acc)
@triton.jit
def _rop_mom(a_ptr, s1_ptr, mom_ptr, H: tl.constexpr, SL: tl.constexpr, PW: tl.constexpr = 0):
  if PW:
    tl.extra.cuda.gdc_wait()
  t = tl.program_id(0)
  c = tl.program_id(1)
  j = c * SL + tl.arange(0, SL)
  av = tl.load(a_ptr + t * H + j).to(tl.float32)
  sv = tl.load(s1_ptr + t * H + j).to(tl.float32)
  tl.store(mom_ptr + (t * tl.num_programs(1) + c) * 2, tl.sum(av * av, axis=0))
  tl.store(mom_ptr + (t * tl.num_programs(1) + c) * 2 + 1, tl.sum(sv * sv, axis=0))
@triton.jit
def _rop_fin(mom_ptr, ps_ptr, pa_ptr, lg_ptr, post_eps, rms_eps, H: tl.constexpr, E: tl.constexpr, T: tl.constexpr,
             NSS: tl.constexpr, NSA: tl.constexpr, NSL: tl.constexpr, BE: tl.constexpr):
  t = tl.program_id(0)
  e = tl.program_id(1) * BE + tl.arange(0, BE)
  q = tl.arange(0, NSL)
  ra = tl.math.rsqrt(tl.sum(tl.load(mom_ptr + (t * NSL + q) * 2), axis=0) / H + post_eps)
  rs = tl.math.rsqrt(tl.sum(tl.load(mom_ptr + (t * NSL + q) * 2 + 1), axis=0) / H + rms_eps)
  ls = tl.sum(tl.load(ps_ptr + (tl.arange(0, NSS)[:, None] * T + t) * E + e[None, :]), axis=0)
  la = tl.sum(tl.load(pa_ptr + (tl.arange(0, NSA)[:, None] * T + t) * E + e[None, :]), axis=0)
  tl.store(lg_ptr + t * E + e, rs * (ls + ra * la))
def _rop_live(data, tokens):
  if tokens == 8:
    c = data["config"]
    return c["batch"] == 1 and c["q_len"] == 8 and c["window"] > 0
  return tokens in ROP_T
def _rop_ls_launch(x, state, cfg=None, handles=None):
  be, bk, ks, warps, stages = cfg or (ROP8_LS_CFG if x.shape[0] < 16 else ROP_LS_CFG)
  hi = state["router_hi"]
  e, k = hi.shape
  ps = torch.empty((k // ks, x.shape[0], e), dtype=torch.float32, device=x.device)
  h = _rop_mm[(e // be, k // ks)](x, state["rop_al"], state["rop_w"], hi, state["router_lo"], ps, K=k, E=e, BT=x.shape[0], BE=be,
                  BK=bk, KS=ks, NS=stages, TP=max(16, x.shape[0]), num_warps=warps, num_stages=stages)
  if handles is not None:
    handles["lk"] = h
  return ps
def _rop_la_launch(o, state, handles=None):
  be, bk, ks, warps, stages = ROP8_LS_CFG if o.shape[0] < 16 else ROP_LA_CFG
  hi = state["router_hi"]
  e, k = hi.shape
  pa = torch.empty((k // ks, o.shape[0], e), dtype=torch.float32, device=o.device)
  h = _rop_mm[(e // be, k // ks)](o, state["rop_be"], state["rop_w"], hi, state["router_lo"], pa, K=k, E=e, BT=o.shape[0],
                  BE=be, BK=bk, KS=ks, NS=stages, TP=max(16, o.shape[0]), num_warps=warps, num_stages=stages)
  if handles is not None:
    handles["la"] = h
  return pa
def _rop_fin_launch(a, s1, ps, pa, state, out=None, pw=0):
  mod = state["attn_boundary"]
  t, h = a.shape
  e = ps.shape[2]
  nsl = h // ROP_SL
  mom = torch.empty((t, nsl, 2), dtype=torch.float32, device=a.device)
  if pw:
    _pool1_prog(torch.cuda.current_stream())
  _rop_mom[(t, nsl)](a, s1, mom, H=h, SL=ROP_SL, PW=pw, num_warps=4, launch_pdl=pw > 0)
  lg = torch.empty((t, e), dtype=torch.float32, device=a.device) if out is None else out
  _rop_fin[(t, e // ROP_FIN_BE)](mom, ps, pa, lg, float(mod._post_norm.eps), float(mod._pre_norm.eps), H=h, E=e, T=t,
                                 NSS=ps.shape[0], NSA=pa.shape[0], NSL=nsl, BE=ROP_FIN_BE, num_warps=4)
  return lg
def _rop_ls(data, state, tokens, rop):
  x = data["stream"]
  if not _rop_live(data, tokens):
    return
  if not (x.dtype == torch.float32 and x.is_contiguous()):
    return
  c = data["config"]
  cfg = LSP_CFG if c["batch"] == 32 and c["q_len"] == 1 and c["window"] == 0 else None
  main, side = torch.cuda.current_stream(), state["rop_stream"]
  side.wait_stream(main)
  with torch.cuda.stream(side):
    rop["ls"] = _rop_ls_launch(x, state, cfg)
def _rop_la(o, state, rop):
  if "ls" not in rop:
    return
  if not (o.dtype == torch.bfloat16 and o.is_contiguous() and tuple(o.shape[1:]) == (state["router_hi"].shape[1],)):
    torch.cuda.current_stream().wait_stream(state["rop_stream"])
    rop.clear()
    return
  main, side = torch.cuda.current_stream(), state["rop_stream"]
  side.wait_stream(main)
  with torch.cuda.stream(side):
    rop["la"] = _rop_la_launch(o, state)
def _rop_logits(a, s1, tokens, state, rop):
  torch.cuda.current_stream().wait_stream(state["rop_stream"])
  pw = rop.pop("p1", 0)
  return _rop_fin_launch(a.contiguous(), s1.contiguous(), rop["ls"], rop["la"], state, state["rk1_out"].get(tokens), pw=pw)
def _carveout(h, pct):
  from cuda.bindings import driver as cu
  from torch.cuda._utils import _check_cuda_bindings as ck
  f, at = cu.CUfunction(init_value=int(getattr(h, "value", h))), cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
  ck(cu.cuFuncSetAttribute(f, at, pct))
  return ck(cu.cuFuncGetAttribute(at, f))
def _prepare_carveouts(state):
  hs = {}
  _rop_ls_launch(torch.zeros((32, state["router_hi"].shape[1]), device=state["router"].device), state, LSP_CFG, hs)
  _carveout(hs["lk"].function, int(ROP_CARVEOUT_PCT))
  return state
def _prepare_rop(state, weights):
  state["rop_stream"] = torch.cuda.Stream(state["router"].device)
  mod = state["attn_boundary"]
  dev = state["router"].device
  hdim = state["router"].shape[1]
  one = torch.ones(hdim, dtype=torch.float32, device=dev)
  gate = mod._use_residual_gate
  state["rop_al"] = mod._cc_alpha.float().reshape(-1).expand(hdim).contiguous() if gate else one
  state["rop_be"] = mod._cc_beta.float().reshape(-1).expand(hdim).contiguous() if gate else one
  state["rop_w"] = weights["pre_ffn_norm"].float().contiguous()
_LXS_ARENA = {}
def _lxs_take(dev, n_bytes, dtype, shape):
  a = _LXS_ARENA.get(str(dev))
  if a is None:
    a = _LXS_ARENA[str(dev)] = {"buf": torch.zeros(4 << 20, dtype=torch.uint8, device=dev), "off": 0}
  off = (a["off"] + 15) // 16 * 16
  a["off"] = off + n_bytes
  return a["buf"][off:off + n_bytes].view(dtype).view(shape)
def _prepare_rk1(state):
  if "router_hi" not in state:
    kk = state["router_cat"].shape[1] // 2
    state["router_hi"], state["router_lo"] = state["router_cat"][:, :kk].contiguous(), state["router_cat"][:, kk:].contiguous()
  hi = state["router_hi"]
  state["rk1_out"] = {m: _lxs_take(hi.device, m * hi.shape[0] * 4, torch.float32, (m, hi.shape[0])) for m in RK1_CFG}
  e = hi.shape[0]
  state["rk1_sc"] = {m: _lxs_take(hi.device, m * e * 4, torch.float32, (m, e)) for m in RK1_CFG}
  state["rk1_tk"] = {m: _lxs_take(hi.device, (e // c[1]) * (m // c[0]) * 8, torch.int64, ((e // c[1]) * (m // c[0]),)) for m, c in RK1_CFG.items()}
RTR_SPLIT_MIN_T = 8
RTR_SPLIT_MAX_T = 32
def _pool1_pdl(cell, pdl1):
  if pdl1 is not None and cell[0] == "pooler":
    pdl1["hit"] = 1
    return True
  return False
def _pool1_kind(cfg, tokens, rop, use_cg, xs):
  if not ((cfg["batch"], cfg["q_len"], cfg["window"] > 0) in POOL1_CELLS and torch.cuda.is_current_stream_capturing()):
    return ""
  if not all(x is None or x.is_contiguous() for x in xs):
    return ""
  if tokens == 1:
    return "t1" if use_cg and "ls" not in (rop or {}) else ""
  if tokens == 8 and not cfg["window"]:
    return "k1s" if _RTR_SMEM else ""
  return "rop" if RTR_SPLIT_MIN_T <= tokens <= RTR_SPLIT_MAX_T and rop is not None and "la" in rop else ""
def _pool1_prog(s):
  from cuda.bindings import driver as cu
  from torch.cuda._utils import _check_cuda_bindings as ck
  h = cu.CUstream(int(s.cuda_stream))
  deps, eds, n = ck(cu.cuStreamGetCaptureInfo(h))[3:6]
  out = []
  for i in range(n):
    e = cu.CUgraphEdgeData()
    if eds and i < len(eds):
      e.from_port, e.to_port, e.type = eds[i].from_port, eds[i].to_port, eds[i].type
    if ck(cu.cuGraphNodeGetType(deps[i])) == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
      e.from_port, e.to_port, e.type = cu.CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC, 0, cu.CUgraphDependencyType.CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC
    out.append(e)
  ck(cu.cuStreamUpdateCaptureDependencies(h, list(deps), out, n, cu.CUstreamUpdateCaptureDependencies_flags.CU_STREAM_SET_CAPTURE_DEPENDENCIES))
def _router_pooler(data, attn_output, tokens, dense, state, pen=False, rop=None, pgn=False, lzp=False, cell=None, nhk=False, rtr_zero=None):
  split_router = tokens > ROUTER_FP32_MAX_TOKENS
  use_k1r = RTR_SPLIT_MIN_T <= tokens <= RTR_SPLIT_MAX_T
  ffn_input, stream, router_input = _boundary(state["attn_boundary"], data["stream"], attn_output,
                                              router_dtype=None if (split_router or use_k1r) else torch.float32,
                                              q1=data["config"]["q_len"] == 1, cell=cell, nhk=nhk)
  main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
  side_stream.wait_stream(main_stream)
  use_cg = tokens == 1
  p1 = _pool1_kind(data["config"], tokens, rop, use_cg, (ffn_input, router_input, attn_output, stream))
  pdl1 = {"hit": 0} if p1 else None
  expert_input = (_cg_pool(ffn_input.contiguous(), state["poolcg"], pdl1) if use_cg else _gemm_wt(ffn_input, dense, "pooler",
      cell=(data["config"]["batch"], data["config"]["q_len"], data["config"]["window"] > 0), pdl1=pdl1) if not lzp
                  else _lz_pool(ffn_input, dense, state, lzp if isinstance(lzp, str) else None, pdl1))
  p1 = p1 if pdl1 and pdl1["hit"] else ""
  with torch.cuda.stream(side_stream):
    if p1 == "rop":
      rop["p1"] = 1
    if rop is not None and "ls" in rop and "la" not in rop:
      torch.cuda.current_stream().wait_stream(state["rop_stream"])
      rop.clear()
    if use_k1r and rop is not None and "la" in rop:
      logits = _rop_logits(attn_output, stream, tokens, state, rop)
    elif tokens in RK1_CFG:
      logits = _router_rk1(ffn_input.contiguous(), state)
    elif use_k1r:
      cfg = data["config"]
      k1s = tokens == 8 and (cfg["batch"], cfg["q_len"], bool(cfg["window"])) == (1, 8, False)
      logits = (_router_k1s(ffn_input.contiguous(), state["router_cat"], state["router_cnt"], _RTR_SMEM[0], p1 == "k1s") if k1s
                else _router_acc(ffn_input.contiguous(), state["router_cat"], state["router_cnt"], rtr_zero) if rtr_zero is not None
                else _router_k1r(ffn_input.contiguous(), state["router_cat"], state["router_cnt"]))
    elif split_router:
      y = torch.mm(ffn_input, state["router_hilo_t"], out_dtype=torch.float32)
      logits = y[:, :N_EXPERTS] + y[:, N_EXPERTS:]
    else:
      logits = None
      topk_weights, topk_ids = _router_route_fused(router_input.contiguous(), state["router"], state, p1=p1 == "t1")
    if logits is not None:
      topk_weights, topk_ids = state["routing"](None, logits, TOP_K, True)
  if not pen and not pgn and not lzp:
    expert_input = _pre_expert_norm(expert_input, state["pre_expert_w"])
  main_stream.wait_stream(side_stream)
  if not torch.cuda.is_current_stream_capturing():
    for tensor in (topk_weights, topk_ids):
      tensor.record_stream(main_stream)
  return expert_input, stream, topk_weights, topk_ids
def _ffn_tail(expert_output, stream, tokens, dense, state, topk_ids, q1=False, cell=None, nhk=False):
  if tokens == 1:
    ffn_output = _cg_unp(expert_output, dense)
  elif tokens <= SLICED_UNPOOL_MAX_TOKENS:
    ffn_output = _unpool_padded(expert_output, dense["unpooler"][:UNPOOL_SLICE])
  else:
    ffn_output = _gemm_wt(expert_output, dense, "unpooler")
  next_attn_input, stream, _ = _boundary(state["ffn_boundary"], stream, ffn_output, q1=q1, cell=cell, nhk=nhk)
  return next_attn_input, stream, topk_ids
def _vendored_shape(cfg):
  if not (cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64 and cfg["page_size"] == 1 and cfg["q_len"] in (1, 8)):
    return False
  return (cfg["q_len"] > 1, cfg["window"] > 0, cfg["batch"]) in VENDORED_SHAPES
def _fo3_fits(data, cfg):
  t = cfg["batch"] * cfg["q_len"]
  return (t * 2304 < _attn_INDEX_LIMIT and data["page_table"].numel() < _attn_INDEX_LIMIT
          and t * cfg["num_q_heads"] * cfg["head_dim"] < _attn_INDEX_LIMIT)
_attn_HEAD_DIM = 64
_attn_TILE_KEYS = 64
_attn_INDEX_LIMIT = 1 << 31
_attn_WORKSPACE_MIN_ROWS = 1 << 15
_attn_LOG2E = 1.4426950408889634
_attn_COOP_BIT = 1
_attn_PDL_BIT = 16
_attn_D1V1_BIT = 24
_attn_PLAN_HEADROOM_NUM = 21
_attn_PLAN_HEADROOM_DEN = 22
_attn_SL_CPS = {16: 3}
_attn_CUDA_SRC = SRC["attention_vendored"]
_attn_CPP_SRC = _declarations(_attn_CUDA_SRC, ["run"])
_attn_INV_FREQ = {}
_attn_NUM_SMS = {}
def _attn_cached(cache, key, make):
  value = cache.get(key)
  if value is None:
    value = make()
    cache[key] = value
  return value
def _attn_inv_freq(theta, device, n_pairs=_attn_HEAD_DIM // 2):
  def make():
    if theta:
      t = 1.0 / theta ** (torch.arange(0, 2 * n_pairs, 2, device=device).float() / (2 * n_pairs))
    else:
      t = torch.zeros(n_pairs, device=device)
    return t.float().contiguous()
  return _attn_cached(_attn_INV_FREQ, (float(theta), str(device), n_pairs), make)
def _attn_num_sms(device):
  return _attn_cached(_attn_NUM_SMS, str(device), lambda: torch.cuda.get_device_properties(device).multi_processor_count)
def _attn_splits(tiles, quota):
  return max(1, min(tiles, quota))
def _attn_copies(n, cap):
  return max(1, min(n, cap))
def _attn_headroom(target):
  return target * _attn_PLAN_HEADROOM_NUM // _attn_PLAN_HEADROOM_DEN
def _attn_plan(B, L, window, max_pages, device):
  sms = _attn_num_sms(device)
  if not window and B > 1:
    return dict(n_splits=2 * sms, flat=1, nc=1, coop=0)
  if not window and L == 1:
    return dict(n_splits=252, flat=0, nc=8, coop=0)
  if window and L == 8 and B > 1:
    return dict(n_splits=256 // B, flat=0, nc=1, coop=1)
  target = (_attn_SL_CPS.get(B, 2) if window and L == 1 else 2) * sms
  keys_max = min(window + L - 1, max_pages) if window else max_pages
  tiles = max(1, (keys_max + _attn_TILE_KEYS - 1) // _attn_TILE_KEYS)
  if not window:
    n = _attn_splits(tiles, _attn_headroom(target))
    return dict(n_splits=n, flat=0, nc=_attn_copies(n, 8))
  n = _attn_splits(tiles, target // B)
  return dict(n_splits=n, flat=0, nc=1, coop=1) if L == 8 else dict(n_splits=n, flat=0, nc=1)
def _d1v1_cell(L, B):
  return B == 1 and L == 1
def _vd__launch(routes, data, pdl=None):
  cfg = data['config']
  B, L = (cfg['batch'], cfg['q_len'])
  hq, hkv, d, P = (cfg['num_q_heads'], cfg['num_kv_heads'], cfg['head_dim'], cfg['page_size'])
  qkv = data['qkv']
  device = qkv.device
  window = cfg['window']
  page_table = data['page_table']
  out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
  plan = _attn_plan(B, L, window, page_table.shape[1], device)
  n_splits, flat, nc = (plan['n_splits'], plan['flat'], plan['nc'])
  coop = plan.get('coop', int(n_splits >= 64 and n_splits * B <= 2 * _attn_num_sms(device)))
  flags = coop << _attn_COOP_BIT | int(bool(pdl)) << _attn_PDL_BIT
  flags |= int(_d1v1_cell(L, B)) << _attn_D1V1_BIT
  flags |= int(B == 16 and L == 1) << _attn_O_RING_BIT
  ws_acc, ws_l, ws_cnt = routes["workspace"]
  scale_log2 = cfg['sm_scale'] * cfg['qk_scale_factor'] * _attn_LOG2E
  routes["vd_mod"].run(qkv, data['seq_lens'], data['cache_loc'], data['k_cache'], data['v_cache'], page_table, data['k_scale'],
                       data['v_scale'], _attn_inv_freq(cfg['rope_theta'], device), out, ws_acc, ws_l, ws_cnt, B, L, hq, hkv, P,
                       window, 1 if cfg['rope_theta'] else 0, n_splits, flat, nc, scale_log2, flags)
  return out
_ATTN_FLAGS = ('-ftz=true',)
_HDIET_HEAD = ("#include <ATen/core/Tensor.h>\n#include <cuda.h>\n#include <cuda_runtime.h>\n"
               "#include <ATen/ops/empty.h>\n""namespace torch { using at::Tensor; using at::empty; using c10::dtype; "
               "constexpr auto kInt32 = at::kInt, kInt64 = at::kLong, kFloat32 = at::kFloat, kBFloat16 = at::kBFloat16; ""}\n")
def build_extension(name, cpp_sources, cuda_sources=None, *args, **kw):
  if cuda_sources is not None and not args and not kw.get("no_implicit_headers", False):
    cus = [cuda_sources] if isinstance(cuda_sources, str) else list(cuda_sources)
    cps = [cpp_sources] if isinstance(cpp_sources, str) else list(cpp_sources)
    return load_inline(name + "_hd", ["#include <torch/extension.h>\n" + cps[0]] + cps[1:] if cps else ["#include <torch/extension.h>\n"],
                             cuda_sources=[("" if i else _HDIET_HEAD) + c.replace("#include <torch/extension.h>", "") for i, c in enumerate(cus)],
                             no_implicit_headers=True, **kw)
  return load_inline(name, cpp_sources, cuda_sources, *args, **kw)
def _li_vj():
  tag = "_" + hashlib.sha1((_attn_CPP_SRC + _attn_CUDA_SRC + "".join(_ATTN_FLAGS)).encode()).hexdigest()[:12]
  return build_extension(name=f'attention{tag}_90a', cpp_sources=_attn_CPP_SRC, cuda_sources=_attn_CUDA_SRC, functions=['run'],
                         extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '--expt-relaxed-constexpr',
      *_ATTN_FLAGS], verbose=False)
PREP_BUILDERS = (_li_vj,) + PREP_BUILDERS
def _prepare_rop8_carveouts(st):
  dev = st["router"].device
  hs = {}
  _rop_ls_launch(torch.zeros((8, st["router_hi"].shape[1]), device=dev), st, handles=hs)
  _rop_la_launch(torch.zeros((8, st["router_hi"].shape[1]), dtype=torch.bfloat16, device=dev), st, handles=hs)
  for h in (hs["lk"].function, hs["la"].function):
    _carveout(h, 76)
  return st
def _t32_a(M, bl):
  return TAIL_SPLIT_EXPERTS if bl == (32, 1) and M == 32 else 0
def _y32(pgn, M, bl):
  return bool(pgn and _t32_a(M, bl))
def prepare(weights):
  _sms(torch.device("cuda", torch.cuda.current_device()))
  state = _prepare_noarena(weights, _vendored_routes(weights["qkv_gate"].device))
  state = _prepare_own_scales(state, weights)
  state = _prepare_lz(state)
  state = _prepare_tail(state)
  state = _prepare_npw(state)
  state = _prepare_r16(state)
  state = _prepare_carveouts(state)
  state = _prepare_rtr_smem(state)
  state["fb"] = FB
  return _prepare_rop8_carveouts(state)
