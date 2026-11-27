#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include "ptx.cuh"
#include <cooperative_groups.h>
#include <cstdint>
#include <cuda_bf16.h>
namespace sglang {
struct SmallGemmParams {
 const __nv_bfloat16* __restrict__ x;
 const __nv_bfloat16* __restrict__ w;
 __nv_bfloat16* __restrict__ out;
 int m;
 int n;
 int k;
};
namespace small_gemm {
constexpr int kRows = 16;
constexpr int kChunkK = 128;
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
 uint4 v;
 asm volatile("ld.global.nc.L1::no_allocate.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
 return v;
}
template <int kTokens>
__device__ __forceinline__ int x_index(int chunk, int j, int token, int t) {
 return ((chunk * 4 + j) * kTokens + token) * 4 + t;
}
template <int kWarps, int kCluster, int kTiles>
__device__ __forceinline__ void cluster_reduce_store(
  const SmallGemmParams& p, const float (&acc)[kTiles][4], float* partial, int row0, int rank, bool owns_acc) {
 constexpr int kBlockRows = kWarps * kRows;
 constexpr int kOutputs = kTiles * 8 * kBlockRows;
 constexpr int kPerCta = kOutputs / kCluster;
 static_assert(kOutputs % kCluster == 0);
 auto cluster = cooperative_groups::this_cluster();
 auto push = [&](int token, int row, float v) {
  const int output = token * kBlockRows + row;
  cluster.map_shared_rank(partial, output / kPerCta)[rank * kPerCta + output % kPerCta] = v;
 };
 const int lane = threadIdx.x % 32;
 const int row = threadIdx.x / 32 * kRows + lane / 4;
 cluster.barrier_wait();
 if (owns_acc) {
#pragma unroll
  for (int n = 0; n < kTiles; ++n) {
   const int token = n * 8 + 2 * (lane % 4);
   push(token, row, acc[n][0]);
   push(token + 1, row, acc[n][1]);
   push(token, row + 8, acc[n][2]);
   push(token + 1, row + 8, acc[n][3]);
  }
 }
 cluster.barrier_arrive();
 cluster.barrier_wait();
 for (int i = threadIdx.x; i < kPerCta; i += blockDim.x) {
  const int output = rank * kPerCta + i;
  const int token = output / kBlockRows;
  if (token >= p.m) continue;
  float sum = 0.f;
#pragma unroll
  for (int s = 0; s < kCluster; ++s)
   sum += partial[s * kPerCta + i];
  p.out[static_cast<int64_t>(token) * p.n + row0 + output % kBlockRows] = __float2bfloat16_rn(sum);
 }
}
}
template <int kWarps, int kCluster, int kTiles, int kDepth, bool kUsePDL>
__global__ void __launch_bounds__(kWarps * 32, 16 / kWarps)
  muse_spark_small_gemm_kernel(const __grid_constant__ SmallGemmParams p) {
 using namespace device;
 using namespace small_gemm;
 constexpr int kTokens = kTiles * 8;
 constexpr int kBlockRows = kWarps * kRows;
 constexpr int kThreads = kWarps * 32;
 extern __shared__ __align__(16) uint4 smem[];
 auto cluster = cooperative_groups::this_cluster();
 const int rank = static_cast<int>(cluster.block_rank());
 const int row0 = static_cast<int>(blockIdx.x) / kCluster * kBlockRows;
 const int slice_k = p.k / kCluster;
 const int k0 = rank * slice_k;
 const int chunks = slice_k / kChunkK;
 const int warp = threadIdx.x / 32;
 const int lane = threadIdx.x % 32;
 const int group_id = lane / 4;
 const int lane_in_group = lane % 4;
 cluster.barrier_arrive();
 const auto* w_lo =
   reinterpret_cast<const uint4*>(p.w + static_cast<int64_t>(row0 + warp * kRows + group_id) * p.k + k0) +
   lane_in_group;
 const auto* w_hi = w_lo + p.k;
 uint4 w_vals[kDepth][2][4];
 auto load = [&](int chunk, uint4(&dst)[2][4]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
   dst[0][j] = ldg_stream(w_lo + chunk * (kChunkK / 8) + 4 * j);
   dst[1][j] = ldg_stream(w_hi + chunk * (kChunkK / 8) + 4 * j);
  }
 };
#pragma unroll
 for (int d = 0; d < kDepth; ++d)
  if (d < chunks) load(d, w_vals[d]);
 PDLWaitPrimary<kUsePDL>();
 const int units = slice_k / 8;
 auto fill = [&](int begin, int end) {
  for (int i = begin + threadIdx.x; i < end; i += kThreads) {
   const int chunk = i / (kTokens * 16);
   const int token = i / 16 % kTokens;
   const int vec = i % 16;
   const bool live = token < p.m;
   muse_ptx::cp_async_cg_16_zfill<true>(
     muse_ptx::smem_u32(&smem[x_index<kTokens>(chunk, vec / 4, token, vec % 4)]),
     p.x + (live ? static_cast<int64_t>(token) * p.k + k0 + chunk * kChunkK + vec * 8 : 0),
     live ? 16 : 0);
  }
  muse_ptx::cp_async_commit<true>();
 };
 const int first = min(kDepth, chunks) * kTokens * 16;
 fill(0, first);
 fill(first, kTokens * units);
 muse_ptx::cp_async_wait<1, true>();
 __syncthreads();
 float acc[kTiles][4] = {};
 for (int chunk0 = 0; chunk0 < chunks; chunk0 += kDepth) {
  if (chunk0 == kDepth) {
   muse_ptx::cp_async_wait_all();
   __syncthreads();
  }
#pragma unroll
  for (int d = 0; d < kDepth; ++d) {
   const int chunk = chunk0 + d;
   if (chunk >= chunks) break;
#pragma unroll
   for (int j = 0; j < 4; ++j) {
    const uint32_t a0[4] = {w_vals[d][0][j].x, w_vals[d][1][j].x, w_vals[d][0][j].y, w_vals[d][1][j].y};
    const uint32_t a1[4] = {w_vals[d][0][j].z, w_vals[d][1][j].z, w_vals[d][0][j].w, w_vals[d][1][j].w};
#pragma unroll
    for (int n = 0; n < kTiles; ++n) {
     const uint4 x_vals = smem[x_index<kTokens>(chunk, j, n * 8 + group_id, lane_in_group)];
     muse_ptx::mma_bf16(acc[n], a0, x_vals.x, x_vals.y);
     muse_ptx::mma_bf16(acc[n], a1, x_vals.z, x_vals.w);
    }
   }
   if (chunk + kDepth < chunks) load(chunk + kDepth, w_vals[d]);
  }
 }
 auto* partial = reinterpret_cast<float*>(smem + kTokens * units);
 small_gemm::cluster_reduce_store<kWarps, kCluster, kTiles>(p, acc, partial, row0, rank, true);
 PDLTriggerSecondary<kUsePDL>();
}
struct SmallGemmLaunch {
 SmallGemmParams params;
 DLDevice device;
};
inline SmallGemmLaunch small_gemm_launch(
  const tvm::ffi::TensorView x,
  const tvm::ffi::TensorView w,
  const tvm::ffi::TensorView out,
  int max_tokens,
  int row_block,
  int k_block) {
 using namespace host;
 auto M = SymbolicSize{"num_tokens"};
 auto K = SymbolicSize{"in_features"};
 auto N = SymbolicSize{"out_features"};
 auto device_ = SymbolicDevice{};
 device_.set_options<kDLCUDA>();
 TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device_).verify(x);
 TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device_).verify(w);
 TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device_).verify(out);
 const auto m = static_cast<int>(M.unwrap());
 const auto n = static_cast<int>(N.unwrap());
 const auto k = static_cast<int>(K.unwrap());
 RuntimeCheck(m >= 1 && m <= max_tokens, "num_tokens must be in [1, 8 * tiles]");
 RuntimeCheck(n % row_block == 0, "out_features must be a multiple of the CTA rows");
 RuntimeCheck(k % k_block == 0, "in_features must be a multiple of the K split block");
 return {
   .params =
     SmallGemmParams{
       .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
       .w = static_cast<const __nv_bfloat16*>(w.data_ptr()),
       .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
       .m = m,
       .n = n,
       .k = k,
     },
   .device = device_.unwrap(),
 };
}
template <int kWarps, int kCluster, int kTiles, int kDepth, bool kUsePDL>
struct MuseSparkSmallGemm {
 static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView out) {
  using namespace host;
  const auto [params, device] =
    small_gemm_launch(x, w, out, kTiles * 8, kWarps * small_gemm::kRows, kCluster * small_gemm::kChunkK);
  const auto kernel = muse_spark_small_gemm_kernel<kWarps, kCluster, kTiles, kDepth, kUsePDL>;
  const auto smem =
    static_cast<std::size_t>(kTiles * 8) * (params.k / kCluster * 2 + kWarps * small_gemm::kRows * 4);
  runtime::set_max_dynamic_smem(kernel, smem);
  const dim3 grid(params.n / (kWarps * small_gemm::kRows) * kCluster);
  LaunchKernel(grid, kWarps * 32, device, smem)
    .config({.use_pdl = kUsePDL, .cluster_dim = dim3(kCluster)})(kernel, params);
 }
};
}
