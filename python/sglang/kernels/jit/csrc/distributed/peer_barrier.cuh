// SPDX-License-Identifier: Apache-2.0
#pragma once

// A barrier between the ranks of a group that have mapped each other's buffers
// (cudaIpc): one single-thread kernel per rank and barrier, no collective call.

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang::peer_barrier {

struct Params {
  int32_t* counters;       // this rank's array, [world + 1]
  const int64_t* arrays;   // [world]: the address of every rank's array in this process
  uint32_t rank;
  uint32_t world;
};

__global__ void barrier_kernel(const Params params) {
  const uint32_t count = static_cast<uint32_t>(params.counters[params.world]) + 1u;
  params.counters[params.world] = static_cast<int32_t>(count);
  for (uint32_t peer = 0; peer < params.world; ++peer) {
    if (peer == params.rank) continue;
    auto* const theirs = reinterpret_cast<volatile int32_t*>(params.arrays[peer]);
    theirs[params.rank] = static_cast<int32_t>(count);
  }
  __threadfence_system();
  const volatile int32_t* const mine = params.counters;
  for (uint32_t peer = 0; peer < params.world; ++peer) {
    if (peer == params.rank) continue;
    while (static_cast<int32_t>(static_cast<uint32_t>(mine[peer]) - count) < 0) {
    }
  }
  __threadfence_system();
}

/// \param counters this rank's counter array, int32 [world + 1], mapped by its peers
/// \param arrays   int64 [world]: every rank's counter array as mapped here (own entry: `counters`)
inline void barrier(const tvm::ffi::TensorView counters, const tvm::ffi::TensorView arrays, const int64_t rank) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(counters);
  TensorMatcher({-1}).with_dtype<int64_t>().with_device(device).verify(arrays);
  const auto world = static_cast<int64_t>(arrays.size(0));
  RuntimeCheck(counters.size(0) == world + 1 && rank >= 0 && rank < world, "peer barrier: bad counter arrays");
  const auto params = Params{
      .counters = static_cast<int32_t*>(counters.data_ptr()),
      .arrays = static_cast<const int64_t*>(arrays.data_ptr()),
      .rank = static_cast<uint32_t>(rank),
      .world = static_cast<uint32_t>(world),
  };
  LaunchKernel(1, 1, device.unwrap())(barrier_kernel, params);
}

}  // namespace sglang::peer_barrier
