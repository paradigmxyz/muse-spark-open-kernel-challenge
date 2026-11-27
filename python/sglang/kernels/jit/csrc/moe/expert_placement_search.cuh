/*
 * Expert placement search for expert load balancing.
 *
 * Given the expert loads of recorded passes and the rank of every expert, swap two experts of different
 * ranks whenever that lowers the busiest-rank load summed over the passes or, with that unchanged, the
 * sum of squared rank loads.
 *
 * One thread block per layer. For each expert e1 in turn every thread tries the swap with one other
 * expert e2 over all passes; the best swap is applied before the next e1. Integer arithmetic in a fixed
 * order: the result is a function of the inputs alone.
 */

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang {

namespace device::expert_placement {

constexpr int kMaxRanks = 16;

struct Cost {
  int64_t busiest;  // sum over passes of the busiest rank's load
  int64_t squares;  // sum over passes and ranks of the squared rank load
};

__device__ __forceinline__ bool better(const Cost& a, int ea, const Cost& b, int eb) {
  if (a.busiest != b.busiest) return a.busiest < b.busiest;
  if (a.squares != b.squares) return a.squares < b.squares;
  return ea < eb;
}

// load: [layers][steps][experts] int32, non-negative; rank_of: [layers][experts] int32, in and out;
// cost: [layers][2] int64 out, the summed busiest-rank load before and after.
__global__ void expert_placement_search_kernel(
    const int32_t* __restrict__ load,
    int32_t* __restrict__ rank_of_global,
    int64_t* __restrict__ cost_out,
    int num_steps,
    int num_experts,
    int num_ranks,
    int max_sweeps) {
  extern __shared__ int32_t smem[];
  int32_t* rank_load = smem;                                // [steps][ranks]
  int32_t* rank_of = rank_load + num_steps * num_ranks;     // [experts]
  // [warps][3] + [4], 8-byte aligned
  int64_t* scratch = reinterpret_cast<int64_t*>(smem + ((num_steps * num_ranks + num_experts + 1) & ~1));
  const int tid = threadIdx.x;
  const int warps = blockDim.x / 32;
  const int layer = blockIdx.x;
  const int32_t* layer_load = load + static_cast<int64_t>(layer) * num_steps * num_experts;
  int32_t* layer_rank_of = rank_of_global + static_cast<int64_t>(layer) * num_experts;
  int64_t* shared_best = scratch + warps * 3;               // [0] busiest [1] squares [2] expert [3] improved

  for (int e = tid; e < num_experts; e += blockDim.x) rank_of[e] = layer_rank_of[e];
  for (int i = tid; i < num_steps * num_ranks; i += blockDim.x) rank_load[i] = 0;
  __syncthreads();
  // rank loads of every pass under the current placement
  for (int s = tid; s < num_steps; s += blockDim.x) {
    const int32_t* row = layer_load + static_cast<int64_t>(s) * num_experts;
    for (int e = 0; e < num_experts; ++e) rank_load[s * num_ranks + rank_of[e]] += row[e];
  }
  __syncthreads();

  // cost of the current placement, by all threads over the passes
  auto block_cost = [&]() {
    Cost mine{0, 0};
    for (int s = tid; s < num_steps; s += blockDim.x) {
      int32_t top = 0;
      for (int r = 0; r < num_ranks; ++r) {
        const int32_t v = rank_load[s * num_ranks + r];
        top = max(top, v);
        mine.squares += static_cast<int64_t>(v) * v;
      }
      mine.busiest += top;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
      mine.busiest += __shfl_xor_sync(0xffffffffu, mine.busiest, offset);
      mine.squares += __shfl_xor_sync(0xffffffffu, mine.squares, offset);
    }
    if ((tid & 31) == 0) {
      scratch[(tid >> 5) * 3] = mine.busiest;
      scratch[(tid >> 5) * 3 + 1] = mine.squares;
    }
    __syncthreads();
    Cost total{0, 0};
    for (int w = 0; w < warps; ++w) {
      total.busiest += scratch[w * 3];
      total.squares += scratch[w * 3 + 1];
    }
    __syncthreads();
    return total;
  };

  Cost current = block_cost();
  if (tid == 0) cost_out[layer * 2] = current.busiest;

  for (int sweep = 0; sweep < max_sweeps; ++sweep) {
    if (tid == 0) shared_best[3] = 0;
    __syncthreads();
    for (int e1 = 0; e1 < num_experts; ++e1) {
      const int r1 = rank_of[e1];
      const int e2 = tid;
      const int r2 = e2 < num_experts ? rank_of[e2] : r1;
      Cost mine{INT64_MAX, INT64_MAX};
      if (r2 != r1) {
        mine = Cost{0, 0};
        for (int s = 0; s < num_steps; ++s) {
          const int32_t* row = layer_load + static_cast<int64_t>(s) * num_experts;
          const int32_t delta = row[e2] - row[e1];  // e2 joins r1, e1 joins r2
          const int32_t* loads = rank_load + s * num_ranks;
          int32_t top = 0;
          int64_t squares = 0;
          for (int r = 0; r < num_ranks; ++r) {
            const int32_t v = loads[r] + (r == r1 ? delta : 0) - (r == r2 ? delta : 0);
            top = max(top, v);
            squares += static_cast<int64_t>(v) * v;
          }
          mine.busiest += top;
          mine.squares += squares;
        }
      }
      // best candidate of the block; ties go to the lower expert
      int best = e2;
      for (int offset = 16; offset > 0; offset >>= 1) {
        Cost other;
        other.busiest = __shfl_xor_sync(0xffffffffu, mine.busiest, offset);
        other.squares = __shfl_xor_sync(0xffffffffu, mine.squares, offset);
        const int other_expert = __shfl_xor_sync(0xffffffffu, best, offset);
        if (better(other, other_expert, mine, best)) {
          mine = other;
          best = other_expert;
        }
      }
      if ((tid & 31) == 0) {
        scratch[(tid >> 5) * 3] = mine.busiest;
        scratch[(tid >> 5) * 3 + 1] = mine.squares;
        scratch[(tid >> 5) * 3 + 2] = best;
      }
      __syncthreads();
      if (tid == 0) {
        Cost top{scratch[0], scratch[1]};
        int top_expert = static_cast<int>(scratch[2]);
        for (int w = 1; w < warps; ++w) {
          const Cost other{scratch[w * 3], scratch[w * 3 + 1]};
          const int other_expert = static_cast<int>(scratch[w * 3 + 2]);
          if (better(other, other_expert, top, top_expert)) {
            top = other;
            top_expert = other_expert;
          }
        }
        const bool take = top.busiest < current.busiest ||
                          (top.busiest == current.busiest && top.squares < current.squares);
        shared_best[0] = top.busiest;
        shared_best[1] = top.squares;
        shared_best[2] = take ? top_expert : -1;
        if (take) shared_best[3] = 1;
      }
      __syncthreads();
      const int swap = static_cast<int>(shared_best[2]);
      if (swap >= 0) {
        const int r_swap = rank_of[swap];
        for (int s = tid; s < num_steps; s += blockDim.x) {
          const int32_t* row = layer_load + static_cast<int64_t>(s) * num_experts;
          const int32_t delta = row[swap] - row[e1];
          rank_load[s * num_ranks + r1] += delta;
          rank_load[s * num_ranks + r_swap] -= delta;
        }
        current = Cost{shared_best[0], shared_best[1]};
        __syncthreads();
        if (tid == 0) {
          rank_of[e1] = r_swap;
          rank_of[swap] = r1;
        }
      }
      __syncthreads();
    }
    const bool improved = shared_best[3] != 0;
    __syncthreads();  // every thread has read the flag before thread 0 clears it for the next sweep
    if (!improved) break;
  }

  for (int e = tid; e < num_experts; e += blockDim.x) layer_rank_of[e] = rank_of[e];
  if (tid == 0) cost_out[layer * 2 + 1] = current.busiest;
}

}  // namespace device::expert_placement

// Host entry: improves rank_of in place and fills cost (shapes as for the kernel).
inline void expert_placement_search(
    tvm::ffi::TensorView load,
    tvm::ffi::TensorView rank_of,
    tvm::ffi::TensorView cost,
    int64_t num_ranks,
    int64_t max_sweeps) {
  using namespace host;
  namespace ep = device::expert_placement;

  auto device = SymbolicDevice{};
  auto layers = SymbolicSize{"layers"};
  auto experts = SymbolicSize{"experts"};
  device.set_options<kDLCUDA>();
  TensorMatcher({layers, -1, experts}).with_dtype<int32_t>().with_device(device).verify(load);
  TensorMatcher({layers, experts}).with_dtype<int32_t>().with_device(device).verify(rank_of);
  TensorMatcher({layers, 2}).with_dtype<int64_t>().with_device(device).verify(cost);
  const int64_t num_layers = layers.unwrap();
  const int64_t num_experts = experts.unwrap();
  const int64_t num_steps = load.size(1);
  RuntimeCheck(load.is_contiguous() && rank_of.is_contiguous() && cost.is_contiguous(), "tensors must be contiguous");
  RuntimeCheck(num_layers >= 1 && num_steps >= 1, "empty load record");
  RuntimeCheck(num_experts >= 2 && num_experts <= 1024, "unsupported number of experts");
  RuntimeCheck(num_ranks >= 2 && num_ranks <= ep::kMaxRanks, "unsupported number of ranks");
  RuntimeCheck(max_sweeps >= 0 && max_sweeps <= 64, "unsupported number of sweeps");

  const int threads = static_cast<int>((num_experts + 31) / 32 * 32);
  const size_t smem_bytes = sizeof(int32_t) * ((num_steps * num_ranks + num_experts + 1) & ~int64_t{1}) +
                            sizeof(int64_t) * (threads / 32 * 3 + 4);
  DLDevice dl_device = device.unwrap();
  int smem_limit = 0;
  RuntimeDeviceCheck(
      cudaDeviceGetAttribute(&smem_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dl_device.device_id));
  RuntimeCheck(smem_bytes <= static_cast<size_t>(smem_limit), "too many recorded passes for one thread block");
  RuntimeDeviceCheck(cudaFuncSetAttribute(
      ep::expert_placement_search_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
  cudaStream_t stream = LaunchKernel::resolve_device(dl_device);
  ep::expert_placement_search_kernel<<<static_cast<unsigned>(num_layers), threads, smem_bytes, stream>>>(
      static_cast<const int32_t*>(load.data_ptr()),
      static_cast<int32_t*>(rank_of.data_ptr()),
      static_cast<int64_t*>(cost.data_ptr()),
      static_cast<int>(num_steps),
      static_cast<int>(num_experts),
      static_cast<int>(num_ranks),
      static_cast<int>(max_sweeps));
  RuntimeDeviceCheck(cudaGetLastError());
}

}  // namespace sglang
