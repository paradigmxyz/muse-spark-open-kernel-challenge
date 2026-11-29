// Reduce-scatter over symmetric memory: push stores each owner's range of this rank's partial into slot `rank`
// of the owner's staging; after a barrier, fold sums the slots in rank order in FP32 and rounds once to BF16
// (NCCL's ring rounds after every hop).

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {

// 16 B = 8 BF16 per vector.
constexpr int64_t kPushRsVecElems = 8;

template <uint32_t kNumGPU>
__global__ __launch_bounds__(512) void push_rs_push_kernel(
    const __nv_bfloat16* __restrict__ in,  // [numel] this rank's partial
    void* const* __restrict__ stage_ptrs,  // [kNumGPU] each rank's staging base
    const int64_t per_rank,                // elements per owner range and per staging slot
    const int32_t rank,
    const int64_t numel) {
  // Consecutive warps write to consecutive owners, starting after this rank, so no
  // receiver's ingress caps the push; each warp stores 512 contiguous bytes.
  const int64_t vecs_per_owner = per_rank / kPushRsVecElems;
  const int64_t warps_per_owner = (vecs_per_owner + 31) / 32;
  const int64_t num_tasks = warps_per_owner * 32 * kNumGPU;
  for (int64_t t = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; t < num_tasks;
       t += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t w = t / 32;
    const int64_t owner = (rank + 1 + w % kNumGPU) % kNumGPU;
    const int64_t vec = (w / kNumGPU) * 32 + t % 32;
    const int64_t off = vec * kPushRsVecElems;
    const int64_t e = owner * per_rank + off;
    if (vec >= vecs_per_owner || e >= numel) continue;
    __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(stage_ptrs[owner]) + rank * per_rank + off;
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(in + e);
  }
  // Peer stores visible system-wide before the barrier that releases the owners' fold.
  __threadfence_system();
}

template <uint32_t kNumGPU>
__global__ __launch_bounds__(512) void push_rs_fold_kernel(
    const __nv_bfloat16* __restrict__ stage,  // this rank's staging: kNumGPU slots of per_rank elements
    __nv_bfloat16* __restrict__ out,          // [num_vecs * 8]
    const int64_t num_vecs,
    const int64_t per_rank,
    const uint8_t* __restrict__ flags,  // null, or [kNumGPU][rows]: 0 where a source stored no row (all zero)
    const int64_t vecs_per_row) {
  const int64_t rows = flags ? per_rank / (vecs_per_row * kPushRsVecElems) : 0;
  for (int64_t v = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; v < num_vecs;
       v += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    uint4 vals[kNumGPU];
#pragma unroll
    for (uint32_t r = 0; r < kNumGPU; ++r)
      vals[r] = flags && !flags[r * rows + v / vecs_per_row]
                    ? make_uint4(0, 0, 0, 0)  // +0.0 rows: the FP32 sum, started at +0.0, is unchanged
                    : *reinterpret_cast<const uint4*>(stage + r * per_rank + v * kPushRsVecElems);
    float acc[kPushRsVecElems] = {};
#pragma unroll
    for (uint32_t r = 0; r < kNumGPU; ++r) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float2 f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&vals[r])[q]);
        acc[2 * q] += f.x;
        acc[2 * q + 1] += f.y;
      }
    }
    __nv_bfloat162 res[4];
#pragma unroll
    for (int q = 0; q < 4; ++q)
      res[q] = __floats2bfloat162_rn(acc[2 * q], acc[2 * q + 1]);
    *reinterpret_cast<uint4*>(out + v * kPushRsVecElems) = *reinterpret_cast<const uint4*>(res);
  }
}

// Default cap 1024: ~8 blocks per SM on a 132-SM H200, enough to keep NVLink busy (not tuned);
// at least 512 vectors per block, and the grid-stride loops cover any larger message.
inline uint32_t push_rs_num_blocks(int64_t vecs, int64_t num_blocks) {
  return static_cast<uint32_t>(
      std::max<int64_t>(1, std::min<int64_t>(num_blocks > 0 ? num_blocks : 1024, host::div_ceil(vecs, int64_t{512}))));
}

template <uint32_t kNumGPU>
void push_reduce_scatter_push(
    tvm::ffi::TensorView in, int64_t stage_ptrs_dev, int64_t per_rank, int64_t rank, int64_t num_blocks) {
  using namespace host;
  RuntimeCheck(in.IsContiguous() && is_type<bf16_t>(in.dtype()), "in must be contiguous bf16");
  RuntimeCheck(in.numel() % kPushRsVecElems == 0, "numel must be a multiple of 8");
  RuntimeCheck(per_rank > 0 && per_rank % kPushRsVecElems == 0, "per_rank must be a positive multiple of 8");
  RuntimeCheck(per_rank * static_cast<int64_t>(kNumGPU) >= in.numel(), "owner ranges must cover the message");
  RuntimeCheck(std::bit_cast<intptr_t>(in.data_ptr()) % 16 == 0, "in not 16B aligned");
  RuntimeCheck(stage_ptrs_dev != 0, "stage_ptrs_dev is null");
  RuntimeCheck(rank >= 0 && rank < kNumGPU, "rank out of range");
  const auto stream = LaunchKernel::resolve_device(in.device());
  LaunchKernel(push_rs_num_blocks((per_rank / kPushRsVecElems + 31) / 32 * 32 * kNumGPU, num_blocks), 512, stream)(
      push_rs_push_kernel<kNumGPU>,
      reinterpret_cast<const __nv_bfloat16*>(in.data_ptr()),
      reinterpret_cast<void* const*>(stage_ptrs_dev),
      per_rank,
      static_cast<int32_t>(rank),
      in.numel());
}

template <uint32_t kNumGPU>
void push_reduce_scatter_fold(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView stage,
    int64_t per_rank,
    int64_t num_blocks,
    int64_t flags,
    int64_t vecs_per_row) {
  using namespace host;
  RuntimeCheck(out.IsContiguous() && is_type<bf16_t>(out.dtype()), "out must be contiguous bf16");
  RuntimeCheck(stage.IsContiguous() && is_type<bf16_t>(stage.dtype()), "stage must be contiguous bf16");
  RuntimeCheck(out.numel() % kPushRsVecElems == 0, "out must hold a multiple of 8 elements");
  RuntimeCheck(out.numel() <= per_rank && per_rank % kPushRsVecElems == 0, "out must fit a staging slot");
  RuntimeCheck(stage.numel() >= per_rank * static_cast<int64_t>(kNumGPU), "stage smaller than its slots");
  RuntimeCheck(std::bit_cast<intptr_t>(out.data_ptr()) % 16 == 0, "out not 16B aligned");
  RuntimeCheck(std::bit_cast<intptr_t>(stage.data_ptr()) % 16 == 0, "stage not 16B aligned");
  RuntimeCheck(!flags || (vecs_per_row > 0 && per_rank % (vecs_per_row * kPushRsVecElems) == 0), "rows must tile");
  const int64_t num_vecs = out.numel() / kPushRsVecElems;
  const auto stream = LaunchKernel::resolve_device(out.device());
  LaunchKernel(push_rs_num_blocks(num_vecs, num_blocks), 512, stream)(
      push_rs_fold_kernel<kNumGPU>,
      reinterpret_cast<const __nv_bfloat16*>(stage.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      num_vecs,
      per_rank,
      reinterpret_cast<const uint8_t*>(flags),
      vecs_per_row);
}

}  // namespace sglang
