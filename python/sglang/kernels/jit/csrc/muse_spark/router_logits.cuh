/**
 * \brief Single-launch FP32 router logits for Muse Spark decode/verify: out[T, E] = x[T, K] @ w[E, K]^T.
 *
 * Each CTA owns kExperts experts over all of K; weights are loaded before the PDL wait and rounded as the
 * replaced GEMM does (kRounding: 0 = FP32, 1 = TF32 round-half-away like CUTLASS, also applied to x,
 * 2 = bf16(w) + bf16(w - bf16(w)) like the hi/lo BF16 GEMM pair). Partial sums are reduced in a fixed
 * order (deterministic); under roundings 1 and 2 products are exact, so only the summation order differs.
 */

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>

#include <cstdint>
#include <type_traits>

namespace sglang {

namespace muse_spark {

struct RouterLogitsParams {
  const void* __restrict__ x;
  const float* __restrict__ w;
  float* __restrict__ out;
  int num_tokens;
  int num_experts;
  int64_t stride_x;
};

template <int kRounding>
SGL_DEVICE float round_router_weight(float w) {
  if constexpr (kRounding == 1) {
    return __uint_as_float((__float_as_uint(w) + 0x1000u) & 0xFFFFE000u);
  } else if constexpr (kRounding == 2) {
    const float hi = __bfloat162float(__float2bfloat16_rn(w));
    return hi + __bfloat162float(__float2bfloat16_rn(w - hi));
  } else {
    return w;
  }
}

// Four consecutive elements of an x row as FP32 (exactly; BF16 widens losslessly).
template <typename T>
SGL_DEVICE float4 load_x4(const T* row, int index) {
  if constexpr (std::is_same_v<T, float>) {
    return reinterpret_cast<const float4*>(row)[index];
  } else {
    const uint2 packed = reinterpret_cast<const uint2*>(row)[index];
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.x));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
  }
}

template <typename T, int kHidden, int kExperts, int kThreads, int kTokenChunk, int kRounding, bool kUsePDL>
__launch_bounds__(kThreads) __global__ void router_logits_kernel(const RouterLogitsParams __grid_constant__ params) {
  using namespace device;
  constexpr int kVec = 4;
  constexpr int kIters = kHidden / (kThreads * kVec);
  constexpr int kWarps = kThreads / 32;
  constexpr int kOutputs = kTokenChunk * kExperts;
  static_assert(kHidden % (kThreads * kVec) == 0);

  __shared__ float red[kWarps][kOutputs];
  const int tid = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid % 32;
  const int e0 = blockIdx.x * kExperts;

  float4 w[kExperts][kIters];
#pragma unroll
  for (int e = 0; e < kExperts; ++e) {
    const float4* row = reinterpret_cast<const float4*>(params.w + static_cast<int64_t>(e0 + e) * kHidden);
#pragma unroll
    for (int i = 0; i < kIters; ++i)
      w[e][i] = row[i * kThreads + tid];
  }
#pragma unroll
  for (int e = 0; e < kExperts; ++e)
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      w[e][i].x = round_router_weight<kRounding>(w[e][i].x);
      w[e][i].y = round_router_weight<kRounding>(w[e][i].y);
      w[e][i].z = round_router_weight<kRounding>(w[e][i].z);
      w[e][i].w = round_router_weight<kRounding>(w[e][i].w);
    }

  PDLWaitPrimary<kUsePDL>();
  PDLTriggerSecondary<kUsePDL>();

  for (int t0 = 0; t0 < params.num_tokens; t0 += kTokenChunk) {
    float acc[kTokenChunk][kExperts];
#pragma unroll
    for (int t = 0; t < kTokenChunk; ++t) {
#pragma unroll
      for (int e = 0; e < kExperts; ++e)
        acc[t][e] = 0.0f;
      if (t0 + t < params.num_tokens) {
        const T* row = static_cast<const T*>(params.x) + (t0 + t) * params.stride_x;
#pragma unroll
        for (int i = 0; i < kIters; ++i) {
          float4 v = load_x4(row, i * kThreads + tid);
          if constexpr (kRounding == 1) {
            v.x = round_router_weight<1>(v.x);
            v.y = round_router_weight<1>(v.y);
            v.z = round_router_weight<1>(v.z);
            v.w = round_router_weight<1>(v.w);
          }
#pragma unroll
          for (int e = 0; e < kExperts; ++e) {
            acc[t][e] = fmaf(v.x, w[e][i].x, acc[t][e]);
            acc[t][e] = fmaf(v.y, w[e][i].y, acc[t][e]);
            acc[t][e] = fmaf(v.z, w[e][i].z, acc[t][e]);
            acc[t][e] = fmaf(v.w, w[e][i].w, acc[t][e]);
          }
        }
      }
    }
#pragma unroll
    for (int t = 0; t < kTokenChunk; ++t)
#pragma unroll
      for (int e = 0; e < kExperts; ++e) {
        float v = acc[t][e];
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
          v += __shfl_xor_sync(0xffffffffu, v, offset);
        if (lane == 0) red[warp][t * kExperts + e] = v;
      }
    __syncthreads();
    if (tid < kOutputs) {
      const int t = t0 + tid / kExperts;
      float total = red[0][tid];
#pragma unroll
      for (int i = 1; i < kWarps; ++i)
        total += red[i][tid];
      if (t < params.num_tokens) params.out[t * params.num_experts + e0 + tid % kExperts] = total;
    }
    __syncthreads();
  }
}

}  // namespace muse_spark

template <bool kBF16Input, int kHidden, int kExperts, int kThreads, int kTokenChunk, int kRounding, bool kUsePDL>
void muse_spark_router_logits(
    tvm::ffi::TensorView x,     // [T, K] bf16 (kBF16Input) or fp32
    tvm::ffi::TensorView w,     // [E, K] fp32
    tvm::ffi::TensorView out) {
  using namespace host;

  SymbolicSize T{"num_tokens"};
  SymbolicSize E{"num_experts"};
  SymbolicSize K{"hidden"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();

  using XT = std::conditional_t<kBF16Input, bf16_t, fp32_t>;
  TensorMatcher({T, K}).with_dtype<XT>().with_device(device_).verify(x);
  TensorMatcher({E, K}).with_dtype<fp32_t>().with_device(device_).verify(w);
  TensorMatcher({T, E}).with_dtype<fp32_t>().with_device(device_).verify(out);

  const int num_tokens = static_cast<int>(T.unwrap());
  const int num_experts = static_cast<int>(E.unwrap());
  RuntimeCheck(num_experts % kExperts == 0, "experts ", num_experts, " not a multiple of ", kExperts);

  const muse_spark::RouterLogitsParams params{
      .x = x.data_ptr(),
      .w = static_cast<const float*>(w.data_ptr()),
      .out = static_cast<float*>(out.data_ptr()),
      .num_tokens = num_tokens,
      .num_experts = num_experts,
      .stride_x = x.stride(0),
  };
  LaunchKernel(dim3(num_experts / kExperts), kThreads, device_.unwrap(), 0)
      .enable_pdl(kUsePDL)(
          muse_spark::router_logits_kernel<XT, kHidden, kExperts, kThreads, kTokenChunk, kRounding, kUsePDL>, params);
}

}  // namespace sglang
