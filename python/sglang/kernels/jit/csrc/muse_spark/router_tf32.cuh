#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include "ptx.cuh"
#include <cooperative_groups.h>
#include <cstdint>
namespace sglang {
struct RouterTf32Params {
 const float* __restrict__ x;
 const float* __restrict__ w;
 float* __restrict__ out;
 int num_tokens;
 int num_experts;
};
namespace router_tf32 {
constexpr int kExperts = 16;
constexpr int kTokens = 8;
constexpr int kStepK = 8;
constexpr int kChunkK = 32;
constexpr int kChunkStride = kChunkK + 4;
constexpr int kPassK = 128;
constexpr int kChunks = kPassK / kChunkK;
constexpr uint32_t kExponentMask = 0x7f800000u;
__device__ __forceinline__ uint32_t to_tf32(float v) {
 const uint32_t u = __float_as_uint(v);
 if ((u & kExponentMask) == kExponentMask) return u;
 return (u + 0xfffu + ((u >> 13) & 1u)) & 0xffffe000u;
}
__device__ __forceinline__ uint4 to_tf32(const float4 v) {
 return make_uint4(to_tf32(v.x), to_tf32(v.y), to_tf32(v.z), to_tf32(v.w));
}
__device__ __forceinline__ void mma_tf32(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
 asm volatile(
   "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
   : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
}
template <int kHidden, int kSlices, int kClusterSize, bool kUsePDL>
__global__ void __launch_bounds__(kSlices / kClusterSize * 32)
  muse_spark_router_tf32_kernel(const __grid_constant__ RouterTf32Params params) {
 using namespace device;
 using namespace router_tf32;
 constexpr int kWarps = kSlices / kClusterSize;
 constexpr int kSliceK = kHidden / kSlices;
 constexpr int kPasses = kSliceK / kPassK;
 constexpr int kOutputs = kExperts * kTokens;
 static_assert(kSlices % kClusterSize == 0 && kSliceK % kPassK == 0);
 static_assert(kOutputs % kClusterSize == 0 && kOutputs / kClusterSize <= kWarps * 32);
 auto cluster = cooperative_groups::this_cluster();
 const int rank = static_cast<int>(cluster.block_rank());
 const int expert0 = static_cast<int>(blockIdx.x) / kClusterSize * kExperts;
 const int warp = threadIdx.x / 32;
 const int lane = threadIdx.x % 32;
 const int k_begin = (rank * kWarps + warp) * kSliceK;
 __shared__ __align__(16) float w_s[kWarps][kExperts][kChunkStride];
 __shared__ __align__(16) float x_s[kWarps][kTokens][kChunkStride];
 __shared__ float partial[kWarps][kTokens][kExperts];
 const int ld_row = lane / 8;
 const int ld_col = lane % 8 * 4;
 const int tile = lane / 8;
 const uint32_t a_addr = muse_ptx::smem_u32(&w_s[warp][lane % 8 + 8 * (tile & 1)][4 * (tile >> 1)]);
 const uint32_t b_addr = muse_ptx::smem_u32(&x_s[warp][lane % 8][4 * tile]);
 float mma_acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
 for (int pass = 0; pass < kPasses; ++pass) {
  const int k_offset = k_begin + pass * kPassK;
  float4 w_vals[kChunks][kExperts / 4];
  float4 x_vals[kChunks][kTokens / 4];
#pragma unroll
  for (int q = 0; q < kChunks; ++q)
#pragma unroll
   for (int i = 0; i < kExperts / 4; ++i)
    w_vals[q][i] = __ldg(
      reinterpret_cast<const float4*>(
        params.w + static_cast<int64_t>(expert0 + ld_row + 4 * i) * kHidden + k_offset + q * kChunkK + ld_col));
  if (pass == 0) PDLWaitPrimary<kUsePDL>();
#pragma unroll
  for (int q = 0; q < kChunks; ++q)
#pragma unroll
   for (int i = 0; i < kTokens / 4; ++i) {
    const int token = ld_row + 4 * i;
    x_vals[q][i] = token < params.num_tokens
              ? *reinterpret_cast<const float4*>(
                 params.x + static_cast<int64_t>(token) * kHidden + k_offset + q * kChunkK + ld_col)
              : make_float4(0.f, 0.f, 0.f, 0.f);
   }
#pragma unroll
  for (int q = 0; q < kChunks; ++q) {
#pragma unroll
   for (int i = 0; i < kExperts / 4; ++i)
    *reinterpret_cast<uint4*>(&w_s[warp][ld_row + 4 * i][ld_col]) = to_tf32(w_vals[q][i]);
#pragma unroll
   for (int i = 0; i < kTokens / 4; ++i)
    *reinterpret_cast<uint4*>(&x_s[warp][ld_row + 4 * i][ld_col]) = to_tf32(x_vals[q][i]);
   __syncwarp();
#pragma unroll
   for (int s = 0; s < kChunkK / kStepK; s += 2) {
    uint32_t a0[4], a1[4], b[4];
    muse_ptx::ldmatrix_x4(a_addr + s * kStepK * 4, a0);
    muse_ptx::ldmatrix_x4(a_addr + (s + 1) * kStepK * 4, a1);
    muse_ptx::ldmatrix_x4(b_addr + s * kStepK * 4, b);
    mma_tf32(mma_acc, a0, {b[0], b[1]});
    mma_tf32(mma_acc, a1, {b[2], b[3]});
   }
   __syncwarp();
  }
 }
 const int group_id = lane / 4;
 const int lane_in_group = lane % 4;
 partial[warp][2 * lane_in_group][group_id] = mma_acc[0];
 partial[warp][2 * lane_in_group + 1][group_id] = mma_acc[1];
 partial[warp][2 * lane_in_group][group_id + 8] = mma_acc[2];
 partial[warp][2 * lane_in_group + 1][group_id + 8] = mma_acc[3];
 cluster.sync();
 constexpr int kPerCta = kOutputs / kClusterSize;
 if (threadIdx.x < kPerCta) {
  const int output = rank * kPerCta + threadIdx.x;
  const int token = output / kExperts;
  const int expert = output % kExperts;
  float vals[kSlices];
#pragma unroll
  for (int r = 0; r < kClusterSize; ++r) {
   const float* remote = cluster.map_shared_rank(&partial[0][0][0], r);
#pragma unroll
   for (int w = 0; w < kWarps; ++w)
    vals[r * kWarps + w] = remote[(w * kTokens + token) * kExperts + expert];
  }
  float acc = 0.f;
#pragma unroll
  for (int s = 0; s < kSlices; ++s)
   acc += vals[s];
  if (token < params.num_tokens)
   params.out[static_cast<int64_t>(token) * params.num_experts + expert0 + expert] = acc;
 }
 PDLTriggerSecondary<kUsePDL>();
 cluster.sync();
}
template <int kHidden, int kSlices, int kClusterSize, bool kUsePDL>
struct MuseSparkRouterTf32 {
 static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView out) {
  using namespace host;
  auto T = SymbolicSize{"num_tokens"};
  auto K = SymbolicSize{"hidden_size"};
  K.set_value(kHidden);
  auto E = SymbolicSize{"num_experts"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  TensorMatcher({T, K}).with_dtype<fp32_t>().with_device(device_).verify(x);
  TensorMatcher({E, K}).with_dtype<fp32_t>().with_device(device_).verify(w);
  TensorMatcher({T, E}).with_dtype<fp32_t>().with_device(device_).verify(out);
  const auto num_tokens = static_cast<int>(T.unwrap());
  const auto num_experts = static_cast<int>(E.unwrap());
  RuntimeCheck(num_tokens >= 1 && num_tokens <= router_tf32::kTokens, "num_tokens must be in [1, 8]");
  RuntimeCheck(num_experts % router_tf32::kExperts == 0, "num_experts must be a multiple of 16");
  const auto params = RouterTf32Params{
    .x = static_cast<const float*>(x.data_ptr()),
    .w = static_cast<const float*>(w.data_ptr()),
    .out = static_cast<float*>(out.data_ptr()),
    .num_tokens = num_tokens,
    .num_experts = num_experts,
  };
  const dim3 grid(num_experts / router_tf32::kExperts * kClusterSize);
  LaunchKernel(grid, kSlices / kClusterSize * 32, device_.unwrap())
    .config({.use_pdl = kUsePDL, .cluster_dim = dim3(kClusterSize)})(
      muse_spark_router_tf32_kernel<kHidden, kSlices, kClusterSize, kUsePDL>, params);
 }
};
}
