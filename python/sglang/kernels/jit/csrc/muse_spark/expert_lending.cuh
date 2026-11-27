// Per-pass expert lending bookkeeping (srt/layers/muse_spark/muse_spark_expert_lending.py).
#pragma once

#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace sglang {

namespace device::expert_lending {

inline constexpr int32_t kTopK = 8;
inline constexpr int32_t kSplitUnits = 8;
inline constexpr int32_t kNotLocal = -1;
inline constexpr int32_t kMaxLent = 4;
inline constexpr int32_t kMaxBorrowed = 2;

template <int32_t kPairs>
struct Loans {
  int32_t expert[kPairs];
  int32_t split[kPairs];
};
inline constexpr uint32_t kPackThreads = 256;
inline constexpr uint32_t kPackWarps = kPackThreads / kWarpThreads;
static_assert(kPackThreads % kWarpThreads == 0, "the pack kernels count rows by whole warps");
inline constexpr uint32_t kMaskThreads = 256;

SGL_DEVICE int32_t taken_slot(const int32_t* __restrict__ ids, int64_t row, int32_t expert, int32_t split) {
  if (static_cast<int32_t>(row % kSplitUnits) >= split) return -1;
  int32_t slot = -1;
#pragma unroll
  for (int32_t k = 0; k < kTopK; k++) {
    if (ids[row * kTopK + k] == expert) slot = k;
  }
  return slot;
}

SGL_DEVICE void clear_slot(
    int64_t* __restrict__ rows,
    int32_t* __restrict__ packed_ids,
    float* __restrict__ packed_weights,
    int64_t slot,
    int64_t row) {
  rows[slot] = row;
#pragma unroll
  for (int32_t k = 0; k < kTopK; k++) {
    packed_ids[slot * kTopK + k] = kNotLocal;
    packed_weights[slot * kTopK + k] = 0.0f;
  }
}

}  // namespace device::expert_lending

__global__ void muse_spark_route_histogram_kernel(
    const int32_t* __restrict__ ids, int64_t num_rows, int32_t num_experts, int32_t* __restrict__ histogram) {
  using namespace device::expert_lending;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; row < num_rows; row += stride) {
    const int32_t unit = static_cast<int32_t>(row % kSplitUnits);
#pragma unroll
    for (int32_t k = 0; k < kTopK; k++) {
      const int32_t id = ids[row * kTopK + k];
      if (static_cast<uint32_t>(id) < static_cast<uint32_t>(num_experts))
        atomicAdd(histogram + id * kSplitUnits + unit, 1);
    }
  }
}

__global__ void muse_spark_lent_routes_mask_kernel(
    const int32_t* __restrict__ ids,
    int32_t* __restrict__ out,
    int64_t num_rows,
    device::expert_lending::Loans<device::expert_lending::kMaxLent> lent) {
  using namespace device::expert_lending;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; row < num_rows; row += stride) {
    const int32_t unit = static_cast<int32_t>(row % kSplitUnits);
#pragma unroll
    for (int32_t k = 0; k < kTopK; k++) {
      const int32_t id = ids[row * kTopK + k];
      bool away = false;
#pragma unroll
      for (int32_t loan = 0; loan < kMaxLent; loan++) {
        away |= id == lent.expert[loan] && unit < lent.split[loan];
      }
      out[row * kTopK + k] = away ? kNotLocal : id;
    }
  }
}

__global__ void __launch_bounds__(device::expert_lending::kPackThreads) muse_spark_borrowed_rows_count_kernel(
    const int32_t* __restrict__ ids,
    int64_t num_rows,
    device::expert_lending::Loans<device::expert_lending::kMaxBorrowed> borrowed,
    int32_t* __restrict__ block_taken) {
  using namespace device;
  using namespace device::expert_lending;
  __shared__ int32_t warp_taken[kPackWarps];
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  bool taken = false;
#pragma unroll
  for (int32_t loan = 0; loan < kMaxBorrowed; loan++) {
    taken |= row < num_rows && taken_slot(ids, row, borrowed.expert[loan], borrowed.split[loan]) >= 0;
  }
  const uint32_t ballot = __ballot_sync(0xffffffffu, taken);
  if (threadIdx.x % kWarpThreads == 0) warp_taken[threadIdx.x / kWarpThreads] = __popc(ballot);
  __syncthreads();
  if (threadIdx.x == 0) {
    int32_t total = 0;
#pragma unroll
    for (uint32_t w = 0; w < kPackWarps; w++) {
      total += warp_taken[w];
    }
    block_taken[blockIdx.x] = total;
  }
}

__global__ void __launch_bounds__(device::expert_lending::kPackThreads) muse_spark_borrowed_rows_pack_kernel(
    const int32_t* __restrict__ ids,
    const float* __restrict__ weights,
    int64_t num_rows,
    device::expert_lending::Loans<device::expert_lending::kMaxBorrowed> borrowed,
    const int32_t* __restrict__ block_taken,
    int64_t* __restrict__ rows,
    int32_t* __restrict__ packed_ids,
    float* __restrict__ packed_weights,
    int64_t num_slots) {
  using namespace device;
  using namespace device::expert_lending;
  __shared__ int32_t warp_taken[kPackWarps];
  __shared__ int32_t blocks_before, all_taken;
  const uint32_t warp = threadIdx.x / kWarpThreads, lane = threadIdx.x % kWarpThreads;
  const int64_t thread = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int32_t route[kMaxBorrowed];
  bool taken = false;
#pragma unroll
  for (int32_t loan = 0; loan < kMaxBorrowed; loan++) {
    route[loan] = thread < num_rows ? taken_slot(ids, thread, borrowed.expert[loan], borrowed.split[loan]) : -1;
    taken |= route[loan] >= 0;
  }
  const uint32_t ballot = __ballot_sync(0xffffffffu, taken);
  if (lane == 0) warp_taken[warp] = __popc(ballot);
  if (warp == 0) {
    int32_t before = 0, all = 0;
    for (uint32_t block = lane; block < gridDim.x; block += kWarpThreads) {
      const int32_t in_block = block_taken[block];
      all += in_block;
      if (block < blockIdx.x) before += in_block;
    }
#pragma unroll
    for (uint32_t d = kWarpThreads / 2; d > 0; d >>= 1) {
      before += __shfl_xor_sync(0xffffffffu, before, d);
      all += __shfl_xor_sync(0xffffffffu, all, d);
    }
    if (lane == 0) {
      blocks_before = before;
      all_taken = all;
    }
  }
  __syncthreads();
  if (taken) {
    int64_t slot = blocks_before + __popc(ballot & ((1u << lane) - 1u));
    for (uint32_t w = 0; w < warp; w++) {
      slot += warp_taken[w];
    }
    if (slot < num_slots) {
      clear_slot(rows, packed_ids, packed_weights, slot, thread);
#pragma unroll
      for (int32_t loan = 0; loan < kMaxBorrowed; loan++) {
        if (route[loan] < 0) continue;
        packed_ids[slot * kTopK + loan] = loan;
        packed_weights[slot * kTopK + loan] = weights[thread * kTopK + route[loan]];
      }
    }
  }
  const int64_t threads = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t slot = all_taken + thread; slot < num_slots; slot += threads) {
    clear_slot(rows, packed_ids, packed_weights, slot, min(slot - all_taken, num_rows - 1));
  }
}

namespace host::expert_lending {

template <int32_t kPairs>
inline device::expert_lending::Loans<kPairs> to_loans(const tvm::ffi::Array<int64_t>& pairs) {
  CHECK_HOST(pairs.size() == static_cast<size_t>(2 * kPairs)) << "expected " << kPairs << " (expert, split) pairs";
  device::expert_lending::Loans<kPairs> loans;
  for (int32_t loan = 0; loan < kPairs; loan++) {
    loans.expert[loan] = static_cast<int32_t>(pairs[2 * loan]);
    loans.split[loan] = static_cast<int32_t>(pairs[2 * loan + 1]);
  }
  return loans;
}

}  // namespace host::expert_lending

inline void muse_spark_route_histogram(tvm::ffi::TensorView ids, tvm::ffi::TensorView histogram) {
  using namespace host;
  using namespace device::expert_lending;

  auto num_rows = SymbolicSize{"num_rows"};
  auto num_experts = SymbolicSize{"num_experts"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({num_rows, kTopK}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({num_experts, kSplitUnits}).with_dtype<int32_t>().with_device(device).verify(histogram);
  const int64_t rows = num_rows.unwrap();
  if (rows == 0) return;
  const auto blocks = static_cast<uint32_t>(std::min<int64_t>(1024, div_ceil(rows, kMaskThreads)));
  LaunchKernel(blocks, kMaskThreads, device.unwrap())(
      muse_spark_route_histogram_kernel,
      static_cast<const int32_t*>(ids.data_ptr()),
      rows,
      static_cast<int32_t>(num_experts.unwrap()),
      static_cast<int32_t*>(histogram.data_ptr()));
}

inline void
muse_spark_lent_routes_mask(tvm::ffi::TensorView ids, tvm::ffi::TensorView out, tvm::ffi::Array<int64_t> lent) {
  using namespace host;
  using namespace device::expert_lending;

  auto num_rows = SymbolicSize{"num_rows"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({num_rows, kTopK}).with_dtype<int32_t>().with_device(device).verify(ids).verify(out);
  const int64_t rows = num_rows.unwrap();
  if (rows == 0) return;
  const auto blocks = static_cast<uint32_t>(std::min<int64_t>(1024, div_ceil(rows, kMaskThreads)));
  LaunchKernel(blocks, kMaskThreads, device.unwrap())(
      muse_spark_lent_routes_mask_kernel,
      static_cast<const int32_t*>(ids.data_ptr()),
      static_cast<int32_t*>(out.data_ptr()),
      rows,
      host::expert_lending::to_loans<kMaxLent>(lent));
}

inline void muse_spark_borrowed_rows_pack(
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView weights,
    tvm::ffi::TensorView rows,
    tvm::ffi::TensorView packed_ids,
    tvm::ffi::TensorView packed_weights,
    tvm::ffi::Array<int64_t> borrowed) {
  using namespace host;
  using namespace device::expert_lending;

  auto num_rows = SymbolicSize{"num_rows"};
  auto num_slots = SymbolicSize{"num_slots"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({num_rows, kTopK}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({num_rows, kTopK}).with_dtype<fp32_t>().with_device(device).verify(weights);
  TensorMatcher({num_slots}).with_dtype<int64_t>().with_device(device).verify(rows);
  TensorMatcher({num_slots, kTopK}).with_dtype<int32_t>().with_device(device).verify(packed_ids);
  TensorMatcher({num_slots, kTopK}).with_dtype<fp32_t>().with_device(device).verify(packed_weights);
  if (num_slots.unwrap() == 0) return;
  const auto loans = host::expert_lending::to_loans<kMaxBorrowed>(borrowed);
  const auto blocks = static_cast<uint32_t>(std::max<int64_t>(1, div_ceil(num_rows.unwrap(), kPackThreads)));
  const auto block_taken = ffi::alloc_workspace_tensor(blocks * sizeof(int32_t), device.unwrap());
  LaunchKernel(blocks, kPackThreads, device.unwrap())(
      muse_spark_borrowed_rows_count_kernel,
      static_cast<const int32_t*>(ids.data_ptr()),
      num_rows.unwrap(),
      loans,
      static_cast<int32_t*>(block_taken.data_ptr()));
  LaunchKernel(blocks, kPackThreads, device.unwrap())(
      muse_spark_borrowed_rows_pack_kernel,
      static_cast<const int32_t*>(ids.data_ptr()),
      static_cast<const float*>(weights.data_ptr()),
      num_rows.unwrap(),
      loans,
      static_cast<const int32_t*>(block_taken.data_ptr()),
      static_cast<int64_t*>(rows.data_ptr()),
      static_cast<int32_t*>(packed_ids.data_ptr()),
      static_cast<float*>(packed_weights.data_ptr()),
      num_slots.unwrap());
}

}  // namespace sglang
