// moe_align_block_size for one EP rank, fused with the global->local id mapping: local routes only, experts
// ascending, each padded to a block_size multiple with `numel`, routes in flat order (deterministic).

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For RuntimeCheck, div_ceil

#include <sgl_kernel/utils.cuh>  // For LaunchKernel, PDL helpers
#include <sgl_kernel/warp.cuh>   // For warp::inclusive_sum

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

constexpr uint32_t kAlignLocalWarps = 32;
constexpr uint32_t kAlignLocalThreads = kAlignLocalWarps * 32;
constexpr uint32_t kAlignLocalMaxExperts = 128;
// 32-route rounds whose ids a warp loads before processing them, to overlap the load latency.
constexpr uint32_t kAlignLocalRounds = 8;

struct AlignLocalExpertsParams {
  const int32_t* __restrict__ topk_ids;  // [numel], global expert ids
  int32_t* __restrict__ local_topk_ids;  // [numel], local ids or -1
  int32_t* __restrict__ sorted_ids;      // [>= numel + E * (block_size - 1)]
  int32_t* __restrict__ expert_ids;      // [>= sorted capacity / block_size]
  int32_t* __restrict__ num_post;        // [2]: padded tokens, inactive blocks
  uint32_t numel;
  int32_t expert_offset;
  uint32_t num_local_experts;
  uint32_t block_size;
  uint32_t warp_chunk;  // routes per warp, a multiple of 32
};

/**
 * \brief Single-CTA EP-local align.
 *
 * Each warp owns a contiguous route range: pass 1 counts per (warp, expert), a scan gives stable offsets,
 * pass 2 scatters. Ranks within a 32-route round come from __match_any_sync, so no atomics.
 */
template <bool kUsePDL>
__global__ void __launch_bounds__(kAlignLocalThreads, 1)
    align_local_experts_kernel(const AlignLocalExpertsParams __grid_constant__ params) {
  using namespace device;
  __shared__ int32_t s_warp_offset[kAlignLocalWarps][kAlignLocalMaxExperts];
  __shared__ int32_t s_expert_base[kAlignLocalMaxExperts + 1];
  __shared__ int32_t s_scan_carry[kAlignLocalMaxExperts / 32];

  const uint32_t warp_id = threadIdx.x / 32;
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t num_experts = params.num_local_experts;
  const uint32_t block_size = params.block_size;
  const uint32_t begin = warp_id * params.warp_chunk;
  const uint32_t end = min(begin + params.warp_chunk, params.numel);
  const uint32_t lanes_below = (1u << lane) - 1u;

  for (uint32_t e = lane; e < num_experts; e += 32) {
    s_warp_offset[warp_id][e] = 0;
  }

  PDLWaitPrimary<kUsePDL>();

  const auto local_id = [&](uint32_t route) -> int32_t {
    const int32_t local = params.topk_ids[route] - params.expert_offset;
    return static_cast<uint32_t>(local) < num_experts ? local : -1;
  };

  const auto load_rounds = [&](uint32_t base, int32_t (&experts)[kAlignLocalRounds]) {
#pragma unroll
    for (uint32_t r = 0; r < kAlignLocalRounds; ++r) {
      const uint32_t route = base + 32 * r + lane;
      experts[r] = route < end ? local_id(route) : -2;
    }
  };

  __syncwarp();
  for (uint32_t base = begin; base < end; base += 32 * kAlignLocalRounds) {
    int32_t experts[kAlignLocalRounds];
    load_rounds(base, experts);
#pragma unroll
    for (uint32_t r = 0; r < kAlignLocalRounds; ++r) {
      const uint32_t route = base + 32 * r + lane;
      const int32_t expert = experts[r];
      if (route < end) params.local_topk_ids[route] = expert;
      const uint32_t peers = __match_any_sync(0xffffffffu, expert);
      if (expert >= 0 && lane == static_cast<uint32_t>(__ffs(peers) - 1)) {
        s_warp_offset[warp_id][expert] += __popc(peers);
      }
      __syncwarp();
    }
  }
  __syncthreads();

  int32_t count = 0;
  int32_t padded = 0;
  if (threadIdx.x < num_experts) {
    for (uint32_t w = 0; w < kAlignLocalWarps; ++w) {
      const int32_t c = s_warp_offset[w][threadIdx.x];
      s_warp_offset[w][threadIdx.x] = count;
      count += c;
    }
    padded = (count + block_size - 1) / block_size * block_size;
  }
  int32_t inclusive = 0;
  if (threadIdx.x < kAlignLocalMaxExperts) {
    inclusive = warp::inclusive_sum<32>(padded);
    if (lane == 31) s_scan_carry[warp_id] = inclusive;
  }
  __syncthreads();
  if (threadIdx.x < num_experts) {
    int32_t carry = 0;
    for (uint32_t w = 0; w < warp_id; ++w) {
      carry += s_scan_carry[w];
    }
    const int32_t expert_base = carry + inclusive - padded;
    s_expert_base[threadIdx.x] = expert_base;
    if (threadIdx.x == num_experts - 1) {
      s_expert_base[num_experts] = expert_base + padded;
      *reinterpret_cast<int2*>(params.num_post) = make_int2(expert_base + padded, 0);
    }
    for (int32_t pos = expert_base + count; pos < expert_base + padded; ++pos) {
      params.sorted_ids[pos] = static_cast<int32_t>(params.numel);
    }
  }
  __syncthreads();

  const int32_t num_blocks = s_expert_base[num_experts] / static_cast<int32_t>(block_size);
  for (int32_t block = threadIdx.x; block < num_blocks; block += kAlignLocalThreads) {
    const int32_t block_start = block * static_cast<int32_t>(block_size);
    uint32_t lo = 0;
    uint32_t hi = num_experts;
    while (lo < hi) {
      const uint32_t mid = (lo + hi) / 2;
      if (s_expert_base[mid + 1] <= block_start) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    params.expert_ids[block] = static_cast<int32_t>(lo);
  }

  for (uint32_t base = begin; base < end; base += 32 * kAlignLocalRounds) {
    int32_t experts[kAlignLocalRounds];
    load_rounds(base, experts);
#pragma unroll
    for (uint32_t r = 0; r < kAlignLocalRounds; ++r) {
      const uint32_t route = base + 32 * r + lane;
      const int32_t expert = experts[r];
      const uint32_t peers = __match_any_sync(0xffffffffu, expert);
      if (expert >= 0) {
        const int32_t pos = s_expert_base[expert] + s_warp_offset[warp_id][expert] + __popc(peers & lanes_below);
        params.sorted_ids[pos] = static_cast<int32_t>(route);
      }
      __syncwarp();
      if (expert >= 0 && lane == static_cast<uint32_t>(__ffs(peers) - 1)) {
        s_warp_offset[warp_id][expert] += __popc(peers);
      }
      __syncwarp();
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct AlignLocalExpertsKernel {
  static constexpr auto kernel = align_local_experts_kernel<kUsePDL>;

  static void
  run(const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView local_topk_ids,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView num_post,
      int64_t expert_offset,
      int64_t num_local_experts,
      int64_t block_size) {
    using namespace host;

    auto M_ = SymbolicSize{"num_tokens"};
    auto K_ = SymbolicSize{"topk"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M_, K_}).with_dtype<int32_t>().with_device(device).verify(topk_ids).verify(local_topk_ids);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(sorted_ids);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
    TensorMatcher({2}).with_dtype<int32_t>().with_device(device).ensure_alignment(8).verify(num_post);

    const int64_t numel = M_.unwrap() * K_.unwrap();
    RuntimeCheck(
        num_local_experts > 0 && num_local_experts <= kAlignLocalMaxExperts,
        "moe_align_local_experts supports 1..",
        kAlignLocalMaxExperts,
        " local experts, got ",
        num_local_experts);
    RuntimeCheck(block_size > 0, "block_size must be positive");
    RuntimeCheck(numel < (int64_t{1} << 31), "too many routes: ", numel);

    const auto warp_chunk =
        static_cast<uint32_t>(div_ceil(div_ceil(numel, int64_t{kAlignLocalWarps}), int64_t{32}) * 32);
    const auto params = AlignLocalExpertsParams{
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .local_topk_ids = static_cast<int32_t*>(local_topk_ids.data_ptr()),
        .sorted_ids = static_cast<int32_t*>(sorted_ids.data_ptr()),
        .expert_ids = static_cast<int32_t*>(expert_ids.data_ptr()),
        .num_post = static_cast<int32_t*>(num_post.data_ptr()),
        .numel = static_cast<uint32_t>(numel),
        .expert_offset = static_cast<int32_t>(expert_offset),
        .num_local_experts = static_cast<uint32_t>(num_local_experts),
        .block_size = static_cast<uint32_t>(block_size),
        .warp_chunk = warp_chunk,
    };

    LaunchKernel(dim3(1), dim3(kAlignLocalThreads), device.unwrap()).enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
