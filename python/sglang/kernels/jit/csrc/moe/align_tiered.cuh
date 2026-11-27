// Tiered moe_align_block_size for Marlin MoE GEMMs.

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicDevice
#include <sgl_kernel/utils.h>   // For RuntimeCheck

#include <sgl_kernel/utils.cuh>  // For LaunchKernel

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace sglang {

struct AlignTieredParams {
  const int32_t* __restrict__ topk_ids;  // [num_tokens, topk]
  int32_t* __restrict__ local_ids;       // [num_tokens, topk]: id - expert_offset, or -1 if not local
  int32_t* __restrict__ lower_ids;       // optional: local_ids with the last tier's routes at -1 too
  int32_t* __restrict__ sorted_ids;      // every tier's rows, tiers back to back
  int32_t* __restrict__ expert_ids;      // every tier's blocks, tiers back to back
  int32_t* __restrict__ num_post;        // [tiers, 2]: padded rows, inactive blocks (0)
  int32_t num_experts;
  int32_t expert_offset;
  int32_t num_tokens;
  int32_t topk;
  int32_t num_tiers;
  int32_t shift[3];  // log2 of each tier's block size, ascending

  __host__ __device__ int32_t block(int tier) const { return 1 << shift[tier]; }

  // `rows` rounded up to whole blocks of a tier.
  __host__ __device__ int32_t padded(int32_t rows, int tier) const {
    return (rows + block(tier) - 1) & -block(tier);
  }

  // Any tier can end up as the largest open one: every whole block, plus one
  // remainder block per expert.
  __host__ __device__ int64_t max_blocks(int tier, int64_t numel) const {
    return (numel >> shift[tier]) + num_experts;
  }
};

constexpr int kMaxTiers = 3;

// On H100 a launch holding one block costs about as much as three blocks added
// to a busy launch; two blocks already cost less than splitting them up.
constexpr int kMinTierBlocks = 2;
// Moving a block of the smallest size up one size costs about a quarter more;
// below four blocks that is less than a launch of their own (H100).
constexpr int kMinBaseBlocks = 4;

struct TieredLayout {
  int32_t top;       // largest open tier
  int32_t top_rows;  // rows in the top tier
  int32_t rem_tier;  // tier of the remainder block; -1 if none or in the top tier
};

__device__ __forceinline__ TieredLayout tiered_layout(const AlignTieredParams& params, int32_t n, uint32_t open) {
  const int32_t top = 31 - __clz(open);
  const int32_t rem = n & (params.block(top) - 1);
  int32_t tier = top;
  for (int t = params.num_tiers - 2; t >= 0; --t) {
    if (t < top && ((open >> t) & 1) && rem <= params.block(t)) tier = t;
  }
  if (rem == 0 || tier == top) return {top, n, -1};
  return {top, n - rem, tier};
}

__global__ void align_tiered_kernel(const AlignTieredParams __grid_constant__ params) {
  const int kTiers = params.num_tiers;

  extern __shared__ int32_t smem[];
  const int32_t num_experts = params.num_experts;
  const int32_t num_tokens = params.num_tokens;
  const int32_t topk = params.topk;
  const int32_t numel = num_tokens * topk;
  const int32_t tid = threadIdx.x;
  const int32_t threads = blockDim.x;
  const int32_t words = (num_tokens + 31) / 32;

  int32_t* count = smem;
  int32_t* top_rows = count + num_experts;
  int32_t* top_begin = top_rows + num_experts;
  int32_t* rem_tier = top_begin + num_experts;
  int32_t* rem_begin = rem_tier + num_experts;
  __shared__ int32_t tier_blocks[kMaxTiers];
  __shared__ int32_t larger_in_use;
  uint32_t* mask = reinterpret_cast<uint32_t*>(rem_begin + num_experts);
  int32_t* before = rem_begin + num_experts + num_experts * words;

  int32_t tier_block[kMaxTiers];
  int32_t tier_row[kMaxTiers];
  int32_t table_blocks = 0;
  int32_t table_rows = 0;
  for (int t = 0; t < kTiers; ++t) {
    tier_block[t] = table_blocks;
    tier_row[t] = table_rows;
    const int32_t blocks = static_cast<int32_t>(params.max_blocks(t, numel));
    table_blocks += blocks;
    table_rows += blocks << params.shift[t];
  }
  for (int32_t i = tid; i < table_rows; i += threads) {
    params.sorted_ids[i] = numel;
  }
  for (int32_t i = tid; i < num_experts * words; i += threads) {
    mask[i] = 0;
  }
  if (tid < kTiers) tier_blocks[tid] = 0;
  if (tid == 0) larger_in_use = 0;
  __syncthreads();

  for (int32_t route = tid; route < numel; route += threads) {
    const int32_t token = route / topk;
    int32_t e = params.topk_ids[route] - params.expert_offset;
    if (static_cast<uint32_t>(e) >= static_cast<uint32_t>(num_experts)) e = -1;
    params.local_ids[route] = e;
    if (params.lower_ids != nullptr) params.lower_ids[route] = e;
    if (e >= 0) atomicOr(&mask[e * words + token / 32], 1u << (token % 32));
  }
  __syncthreads();

  for (int32_t e = tid; e < num_experts; e += threads) {
    int32_t n = 0;
    for (int32_t w = 0; w < words; ++w) {
      before[e * words + w] = n;
      n += __popc(mask[e * words + w]);
    }
    count[e] = n;
  }

  uint32_t open = (1u << kTiers) - 1;
  for (int step = 0; step < kTiers; ++step) {
    const int t = step == 0 ? kTiers - 1 : step == 1 ? 0 : kTiers - step;
    if (kTiers == 1 || (step > 1 && !(open & 1))) break;
    for (int32_t e = tid; e < num_experts; e += threads) {
      const TieredLayout layout = tiered_layout(params, count[e], open);
      const int32_t blocks = (layout.top == t ? params.padded(layout.top_rows, t) >> params.shift[t] : 0) + (layout.rem_tier == t);
      if (blocks > 0) atomicAdd(&tier_blocks[t], blocks);
      if (t == 0 && ((layout.top > 0 && layout.top_rows > 0) || layout.rem_tier > 0)) larger_in_use = 1;
    }
    __syncthreads();
    if (t == 0) {
      if (tier_blocks[0] < kMinBaseBlocks && larger_in_use) open &= ~1u;
    } else if (tier_blocks[t] < kMinTierBlocks) {
      open &= ~(1u << t);
    }
  }
  const int32_t top = 31 - __clz(open);
  for (int32_t e = tid; e < num_experts; e += threads) {
    const TieredLayout layout = tiered_layout(params, count[e], open);
    top_rows[e] = layout.top_rows;
    rem_tier[e] = layout.rem_tier;
  }
  __syncthreads();

  // An expert's rows start after those of the experts before it: per tier, a scan over the
  // experts, 32 to a warp, and then the totals of the warps' groups before it.
  const int32_t groups = (num_experts + 31) / 32;
  int32_t* group_rows = groups == 1 ? tier_blocks : count;  // [groups, kMaxTiers]; both are free by now
  for (int32_t g = tid / 32; g < groups; g += threads / 32) {
    const int32_t e = g * 32 + tid % 32;
    const int32_t t_rem = e < num_experts ? rem_tier[e] : -1;
    for (int t = 0; t < kTiers; ++t) {
      const int32_t own = e >= num_experts ? 0 : t == top ? params.padded(top_rows[e], top) : t == t_rem ? params.block(t) : 0;
      int32_t sum = own;
      for (int d = 1; d < 32; d <<= 1) {
        const int32_t below = __shfl_up_sync(0xffffffffu, sum, d);
        if (tid % 32 >= d) sum += below;
      }
      if (tid % 32 == 31) group_rows[g * kMaxTiers + t] = sum;
      if (e < num_experts && t == top) top_begin[e] = sum - own;
      if (t == t_rem) rem_begin[e] = sum - own;
    }
  }
  __syncthreads();
  for (int32_t g = tid / 32; g < groups; g += threads / 32) {
    const int32_t e = g * 32 + tid % 32;
    if (e >= num_experts) continue;
    const int32_t t_rem = rem_tier[e];
    int32_t first_top = tier_row[top];
    int32_t first_rem = t_rem >= 0 ? tier_row[t_rem] : 0;
    for (int32_t before_g = 0; before_g < g; ++before_g) {
      first_top += group_rows[before_g * kMaxTiers + top];
      if (t_rem >= 0) first_rem += group_rows[before_g * kMaxTiers + t_rem];
    }
    top_begin[e] += first_top;
    if (t_rem >= 0) rem_begin[e] += first_rem;
  }
  if (tid < kTiers) {
    int32_t rows = 0;
    for (int32_t g = 0; g < groups; ++g) rows += group_rows[g * kMaxTiers + tid];
    reinterpret_cast<int2*>(params.num_post)[tid] = make_int2(rows, 0);
  }
  __syncthreads();

  for (int32_t e = tid; e < num_experts; e += threads) {
    const auto first_block = [&](int t) { return tier_block[t] - (tier_row[t] >> params.shift[t]); };
    for (int32_t row = 0; row < top_rows[e]; row += params.block(top)) {
      params.expert_ids[first_block(top) + ((top_begin[e] + row) >> params.shift[top])] = e;
    }
    const int32_t t = rem_tier[e];
    if (t >= 0) params.expert_ids[first_block(t) + (rem_begin[e] >> params.shift[t])] = e;
  }
  for (int32_t route = tid; route < numel; route += threads) {
    const int32_t token = route / topk;
    const int32_t e = params.local_ids[route];
    if (e < 0) continue;
    const int32_t word = e * words + token / 32;
    const int32_t r = before[word] + __popc(mask[word] & ((1u << (token % 32)) - 1));
    const int32_t row = r < top_rows[e] ? top_begin[e] + r : rem_begin[e] + r - top_rows[e];
    params.sorted_ids[row] = route;
    if (params.lower_ids != nullptr && row >= tier_row[kTiers - 1]) params.lower_ids[route] = -1;
  }
}

struct AlignTieredKernel {
  // Shared memory available without opting in to more, less the kernel's static
  // counters; bounds the token count.
  static constexpr int64_t kSharedInts = 48 * 1024 / sizeof(int32_t) - 16;

  static void
  run(const tvm::ffi::TensorView topk_ids,
      int64_t num_experts,
      int64_t expert_offset,
      int64_t block0,
      int64_t block1,
      int64_t block2,
      const tvm::ffi::TensorView local_ids,
      const tvm::ffi::TensorView lower_ids,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView num_post) {
    using namespace host;

    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    RuntimeCheck(topk_ids.is_contiguous(), "topk_ids is not contiguous");
    TensorMatcher({topk_ids.size(0), topk_ids.size(1)}).with_dtype<int32_t>().with_device(device).verify(local_ids);
    RuntimeCheck(local_ids.is_contiguous(), "local_ids is not contiguous");
    const bool with_lower_ids = lower_ids.numel() != 0;
    if (with_lower_ids) {
      TensorMatcher({topk_ids.size(0), topk_ids.size(1)}).with_dtype<int32_t>().with_device(device).verify(lower_ids);
      RuntimeCheck(lower_ids.is_contiguous(), "lower_ids is not contiguous");
    }
    const int64_t num_tokens = topk_ids.size(0);
    const int64_t numel = topk_ids.numel();
    const int64_t smem_ints = (5 + 2 * ((num_tokens + 31) / 32)) * num_experts;
    RuntimeCheck(num_experts > 0 && smem_ints <= kSharedInts, "too many tokens for ", num_experts, " experts");

    auto params = AlignTieredParams{
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .local_ids = static_cast<int32_t*>(local_ids.data_ptr()),
        .lower_ids = with_lower_ids ? static_cast<int32_t*>(lower_ids.data_ptr()) : nullptr,
        .sorted_ids = static_cast<int32_t*>(sorted_ids.data_ptr()),
        .expert_ids = static_cast<int32_t*>(expert_ids.data_ptr()),
        .num_post = static_cast<int32_t*>(num_post.data_ptr()),
        .num_experts = static_cast<int32_t>(num_experts),
        .expert_offset = static_cast<int32_t>(expert_offset),
        .num_tokens = static_cast<int32_t>(num_tokens),
        .topk = static_cast<int32_t>(topk_ids.size(1)),
    };
    const int64_t blocks[kMaxTiers] = {block0, block1, block2};
    int64_t table_blocks = 0;
    int64_t table_rows = 0;
    for (int t = 0; t < kMaxTiers && blocks[t] > 0; ++t) {
      RuntimeCheck((blocks[t] & (blocks[t] - 1)) == 0, "block sizes must be powers of two");
      RuntimeCheck(t == 0 || blocks[t - 1] < blocks[t], "block sizes must ascend");
      params.shift[t] = 63 - __builtin_clzll(static_cast<unsigned long long>(blocks[t]));
      params.num_tiers = t + 1;
      table_blocks += params.max_blocks(t, numel);
      table_rows += params.max_blocks(t, numel) * blocks[t];
    }
    RuntimeCheck(params.num_tiers > 0, "no block size");
    TensorMatcher({table_rows}).with_dtype<int32_t>().with_device(device).verify(sorted_ids);
    TensorMatcher({table_blocks}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
    TensorMatcher({params.num_tiers, 2}).with_dtype<int32_t>().with_device(device).ensure_alignment(8).verify(num_post);
    if (numel == 0) return;

    // One route per thread where they fit: the kernel sits between routing and the experts.
    const int64_t threads = std::clamp<int64_t>((numel + 31) / 32 * 32, 32, 1024);
    LaunchKernel(dim3(1), static_cast<unsigned>(threads), device.unwrap(), smem_ints * sizeof(int32_t))(
        align_tiered_kernel, params);
  }
};

}  // namespace sglang
