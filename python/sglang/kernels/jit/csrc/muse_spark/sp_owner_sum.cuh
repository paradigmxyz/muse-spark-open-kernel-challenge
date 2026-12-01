// Sequence-parallel owner sum for Muse Spark's gathered routed experts (see
// srt/layers/muse_spark/sp_expert_exchange.py).
//
// Every rank writes each token's bf16 partial sum (its experts' share of the token's output) into its own symmetric
// buffer, in token order. The owner of a row reads it from the ranks with a route of the token, sums in FP32 in rank
// order and rounds to bf16 once. A rank without a route of the token holds a zero partial for it, which is not read.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {

namespace muse_spark {

// Ranks an owner sums over (the TP sizes layernorm SP allows are 4 and 8).
constexpr int kOwnerSumMaxWorld = 8;

// One block of 512 threads per row; thread i handles elements [8 i, 8 i + 8) of the 4096. Every present partial is
// loaded first, starting at the next rank's (so that the owners do not all read one rank's links at once), then summed
// in rank order.
__global__ void __launch_bounds__(512) sp_owner_sum_kernel(
    const __nv_bfloat16* const* __restrict__ partials,  // [world] addresses of each rank's [num_tokens][4096]
    const int* __restrict__ topk_ids,                   // [rows_per_rank][8] global expert ids of this rank's rows
    const int* __restrict__ expert_offsets,             // [world] first expert of each rank
    int world,
    int rank,
    int nloc,
    int first_token,
    int num_tokens,
    __nv_bfloat16* __restrict__ out) {
  const int row = blockIdx.x, tid = threadIdx.x;
  const int t = first_token + row;
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    acc[i] = 0.f;
  if (t < num_tokens) {
    int ids[8];
#pragma unroll
    for (int k = 0; k < 8; ++k)
      ids[k] = topk_ids[row * 8 + k];
    uint4 v[kOwnerSumMaxWorld];
    unsigned present = 0;
#pragma unroll
    for (int j = 1; j <= kOwnerSumMaxWorld; ++j) {
      if (j > world) break;
      const int s = (rank + j) % world;
      const int lo = expert_offsets[s];
      bool routed = false;
#pragma unroll
      for (int k = 0; k < 8; ++k)
        routed |= ids[k] - lo >= 0 && ids[k] - lo < nloc;
      if (routed) {
        present |= 1u << s;
        v[s] = reinterpret_cast<const uint4*>(partials[s] + (size_t)t * 4096)[tid];
      }
    }
#pragma unroll
    for (int s = 0; s < kOwnerSumMaxWorld; ++s) {
      if (!(present >> s & 1u)) continue;
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v[s]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 x = __bfloat1622float2(h[i]);
        acc[2 * i] += x.x;
        acc[2 * i + 1] += x.y;
      }
    }
  }
  uint4 o;
  __nv_bfloat162* b = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    b[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
  reinterpret_cast<uint4*>(out + (size_t)row * 4096)[tid] = o;
}

}  // namespace muse_spark

/// \brief Sequence-parallel owner sum: this rank's rows of the routed experts' output, summed in FP32 in rank order
///        from the ranks' partial sums, over the ranks with a route of the row; rows at or past num_tokens are zero.
/// \param partials           [world] int64 addresses of each rank's [num_tokens, 4096] bf16 partial sums, in token
///                           order
/// \param topk_ids           [rows_per_rank, 8] int32 global expert ids of this rank's rows
/// \param expert_offsets     [world] int32 first expert of each rank
/// \param out                [rows_per_rank, 4096] bf16
/// \param rank               this rank's index in partials (its rows are tokens rank * rows_per_rank onwards)
/// \param num_local_experts  experts per rank
/// \param num_tokens         tokens of the forward (rows past it are padding)
void muse_sp_owner_sum(
    tvm::ffi::TensorView partials,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView expert_offsets,
    tvm::ffi::TensorView out,
    int64_t rank,
    int64_t num_local_experts,
    int64_t num_tokens) {
  using namespace host;

  SymbolicSize R{"rows_per_rank"};
  SymbolicSize W{"world"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({W}).with_dtype<int64_t>().with_device(device_).verify(partials);
  TensorMatcher({R, 8}).with_dtype<int32_t>().with_device(device_).verify(topk_ids);
  TensorMatcher({W}).with_dtype<int32_t>().with_device(device_).verify(expert_offsets);
  TensorMatcher({R, 4096}).with_dtype<bf16_t>().with_device(device_).verify(out);
  const int64_t rows = R.unwrap(), world = W.unwrap();
  RuntimeCheck(rows >= 1 && world >= 1, "empty owner sum");
  RuntimeCheck(
      world <= muse_spark::kOwnerSumMaxWorld,
      "owner sum supports at most ",
      muse_spark::kOwnerSumMaxWorld,
      " ranks, got ",
      world);
  RuntimeCheck(
      rank >= 0 && rank < world && num_tokens >= 0 && num_tokens <= world * rows,
      "owner sum out of range: rank ",
      rank,
      " of ",
      world,
      ", ",
      num_tokens,
      " tokens, ",
      rows,
      " rows per rank");
  RuntimeCheck(((uintptr_t)out.data_ptr() & 15) == 0, "out must be 16-byte aligned");
  LaunchKernel(dim3((unsigned)rows), dim3(512), device_.unwrap())(
      muse_spark::sp_owner_sum_kernel,
      static_cast<const __nv_bfloat16* const*>(partials.data_ptr()),
      static_cast<const int*>(topk_ids.data_ptr()),
      static_cast<const int*>(expert_offsets.data_ptr()),
      static_cast<int>(world),
      static_cast<int>(rank),
      static_cast<int>(num_local_experts),
      static_cast<int>(rank * rows),
      static_cast<int>(num_tokens),
      static_cast<__nv_bfloat16*>(out.data_ptr()));
}

}  // namespace sglang
