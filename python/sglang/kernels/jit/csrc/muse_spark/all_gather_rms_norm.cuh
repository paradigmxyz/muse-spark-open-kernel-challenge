// bf16 all-gather (all_gather_norm_residual.cuh's) fused with the row RMS norm of norm_fp4_quant.cuh, form 1:
// each thread sums the same 16 columns in the same order, so the rows are bitwise equal.
#include "all_gather_norm_residual.cuh"

namespace sglang {

template <int64_t kHidden, uint32_t kWorld, int kNumThreads, bool kUsePDL, bool kHasWeight>
__global__ void __launch_bounds__(kNumThreads)
    muse_spark_all_gather_rms_norm_kernel(const __grid_constant__ muse_ag_norm::Params params) {
  using namespace device;
  using muse_ag_norm::kVec;
  constexpr int kBlock = 2 * kVec;
  constexpr int kPacks = kHidden / (kNumThreads * kBlock);
  constexpr int kNumWarps = kNumThreads / kWarpThreads;
  constexpr uint32_t kNLocal = static_cast<uint32_t>(kHidden) / kWorld;
  static_assert(kHidden % (kNumThreads * kBlock) == 0);
  static_assert(kNLocal % kVec == 0);
  using BF16Vec = AlignedVector<bf16x2_t, 4>;
  const auto weight = static_cast<const bf16_t*>(params.norm.pre_weight);
  // Two regions, alternated by row: reduce_sum has no trailing barrier.
  __shared__ float smem[kNumWarps == 1 ? 2 : 2 * kNumWarps];
  PDLWaitPrimary<kUsePDL>();
  const uint32_t phase = muse_ag_norm::begin_phase<kNumThreads>(params);
  const uint32_t half_off = phase * params.half_bytes;
  muse_ag_norm::push_local_slice<kNLocal, kNumThreads>(params, half_off);
  PDLTriggerSecondary<kUsePDL>();
  const auto gathered = reinterpret_cast<bf16_t*>(params.ws_local + half_off);
  uint32_t turn = 0;
  for (uint32_t row = blockIdx.x; row < params.num_rows; row += gridDim.x, turn ^= 1) {
    const auto out = static_cast<bf16_t*>(params.norm.output) + static_cast<int64_t>(row) * kHidden;
    fp32x2_t vals[kPacks][kBlock / 2];
    BF16Vec w_lo[kHasWeight ? kPacks : 1], w_hi[kHasWeight ? kPacks : 1];
    float sum_sq = 0.0f;
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int blk = threadIdx.x + p * kNumThreads;
      if constexpr (kHasWeight) {
        w_lo[p].load(weight, blk * 2);
        w_hi[p].load(weight, blk * 2 + 1);
      }
      uint4 cache[2];
      const uint4 raw_lo = muse_ag_norm::receive_pack<2, 1, kNLocal>(gathered, params.num_rows, row, blk * kBlock, 0, cache);
      const uint4 raw_hi = muse_ag_norm::receive_pack<2, 1, kNLocal>(gathered, params.num_rows, row, blk * kBlock, 1, cache);
      const auto& lo = *reinterpret_cast<const BF16Vec*>(&raw_lo);
      const auto& hi = *reinterpret_cast<const BF16Vec*>(&raw_hi);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        vals[p][q] = cast<fp32x2_t>(lo[q]);
        vals[p][q + 4] = cast<fp32x2_t>(hi[q]);
      }
#pragma unroll
      for (int q = 0; q < kBlock / 2; ++q) {
        sum_sq = fmaf(vals[p][q].x, vals[p][q].x, sum_sq);
        sum_sq = fmaf(vals[p][q].y, vals[p][q].y, sum_sq);
      }
    }
    sum_sq = cta::reduce_sum<kNumThreads>(sum_sq, kNumWarps == 1 ? smem : smem + turn * kNumWarps);
    const float rstd = math::rsqrt(sum_sq / kHidden + params.norm.pre_eps);
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int blk = threadIdx.x + p * kNumThreads;
      BF16Vec lo, hi;
#pragma unroll
      for (int q = 0; q < kBlock / 2; ++q) {
        fp32x2_t v = vals[p][q];
        v.x *= rstd;
        v.y *= rstd;
        if constexpr (kHasWeight) {
          // Form 1: round, weight, round.
          v = cast<fp32x2_t>(cast<bf16x2_t>(v));
          const auto wf = cast<fp32x2_t>(q < 4 ? w_lo[p][q] : w_hi[p][q - 4]);
          v.x *= wf.x;
          v.y *= wf.y;
        }
        (q < 4 ? lo[q] : hi[q - 4]) = cast<bf16x2_t>(v);
      }
      lo.store(out, blk * 2);
      hi.store(out, blk * 2 + 1);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) params.counter[blockIdx.x].set(phase ^ 1);
}

using host::distributed::CommunicatorRef;

template <int64_t kHidden, uint32_t kWorld, int kNumThreads, bool kUsePDL>
struct MuseSparkAllGatherRmsNorm {
  static void
  run(CommunicatorRef ref,
      const tvm::ffi::TensorView local,
      const tvm::ffi::Optional<tvm::ffi::TensorView> weight,
      const tvm::ffi::TensorView output,
      double eps) {
    using namespace host;
    constexpr int64_t kNLocal = kHidden / kWorld;
    const auto& push = ref.get()->get_push_obj();
    auto M = SymbolicSize{"num_tokens"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    const bool local_f32 = is_type<fp32_t>(local.dtype());
    if (local_f32) {
      TensorMatcher({M, kNLocal}).with_dtype<fp32_t>().with_device(device_).verify(local);
    } else {
      TensorMatcher({M, kNLocal}).with_dtype<bf16_t>().with_device(device_).verify(local);
    }
    TensorMatcher({M, kHidden}).with_dtype<bf16_t>().with_device(device_).verify(output);
    if (weight.has_value()) {
      TensorMatcher({kHidden}).with_dtype<bf16_t>().with_device(device_).verify(weight.value());
    }
    const auto num_rows = static_cast<uint32_t>(M.unwrap());
    RuntimeCheck(num_rows >= 1, "M < 1");
    RuntimeCheck(push.world_size == kWorld, "TP");
    RuntimeCheck(push.mc_workspace != nullptr, "no multicast");
    RuntimeCheck(
        int64_t(num_rows) * kHidden * 2 <= int64_t(push.slot_bytes), "slot size");
    RuntimeCheck(reinterpret_cast<intptr_t>(local.data_ptr()) % 16 == 0, "alignment");
    RuntimeCheck(push.num_blocks >= 1, "no counters");
    const uint32_t grid = std::min<uint32_t>(num_rows, push.num_blocks);
    auto params = muse_ag_norm::Params{};
    params.ws_local = push.workspaces[push.rank];
    params.ws_mc = push.mc_workspace;
    params.counter = push.counter;
    params.num_counters = push.num_blocks;
    params.half_bytes = static_cast<uint32_t>(push.slot_bytes * push.world_size);
    params.rank = push.rank;
    params.num_rows = num_rows;
    params.local = local.data_ptr();
    params.local_f32 = local_f32;
    params.norm.output = output.data_ptr();
    params.norm.pre_weight = weight.has_value() ? weight.value().data_ptr() : nullptr;
    params.norm.pre_eps = static_cast<float>(eps);
    params.norm.num_rows = static_cast<int>(num_rows);
    const auto device = device_.unwrap();
    if (weight.has_value()) {
      LaunchKernel(grid, kNumThreads, device)
          .config({.use_pdl = kUsePDL})(
              muse_spark_all_gather_rms_norm_kernel<kHidden, kWorld, kNumThreads, kUsePDL, true>, params);
    } else {
      LaunchKernel(grid, kNumThreads, device)
          .config({.use_pdl = kUsePDL})(
              muse_spark_all_gather_rms_norm_kernel<kHidden, kWorld, kNumThreads, kUsePDL, false>, params);
    }
  }
};

}  // namespace sglang
