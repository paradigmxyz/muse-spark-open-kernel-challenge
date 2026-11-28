#include "all_gather_norm_residual.cuh"

namespace sglang {

template <int64_t kHidden, uint32_t kWorld, int kNumThreads, bool kUsePDL>
__global__ void __launch_bounds__(kNumThreads)
    muse_spark_all_gather_rms_kernel(const __grid_constant__ muse_ag_norm::Params params) {
  using namespace device;
  using namespace device::norm_residual;
  constexpr int kPacks = kHidden / (kNumThreads * kVec);
  constexpr int kNumWarps = kNumThreads / kWarpThreads;
  constexpr uint32_t kNLocal = static_cast<uint32_t>(kHidden) / kWorld;
  static_assert(kHidden % (kNumThreads * kVec) == 0 && kNLocal % kVec == 0);
  using BF16Vec = AlignedVector<bf16x2_t, kPairs>;

  __shared__ float smem[2 * kNumWarps];
  const auto weight = static_cast<const bf16_t*>(params.norm.post_weight);

  PDLWaitPrimary<kUsePDL>();
  const uint32_t phase = muse_ag_norm::begin_phase<kNumThreads>(params);
  const uint32_t half_off = phase * params.half_bytes;
  muse_ag_norm::push_local_slice<kNLocal, kNumThreads>(params, half_off);
  PDLTriggerSecondary<kUsePDL>();

  const auto gathered = reinterpret_cast<bf16_t*>(params.ws_local + half_off);
  uint32_t slot = 0;
  for (uint32_t row = blockIdx.x; row < params.num_rows; row += gridDim.x, slot ^= kNumWarps) {
    const auto out = static_cast<bf16_t*>(params.norm.output) + static_cast<int64_t>(row) * kHidden;
    fp32x2_t vals[kPacks][kPairs];
    uint4 receive_cache[2];
    float sum_sq = 0.0f;
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int idx = threadIdx.x + p * kNumThreads;
      const uint4 raw = muse_ag_norm::receive_pack<kPacks, kNumThreads, kNLocal>(
          gathered, params.num_rows, row, idx * kVec, p, receive_cache);
      const auto& x = *reinterpret_cast<const BF16Vec*>(&raw);
#pragma unroll
      for (int q = 0; q < kPairs; ++q) {
        const auto v = vals[p][q] = cast<fp32x2_t>(x[q]);
        sum_sq = fmaf(v.x, v.x, sum_sq);
        sum_sq = fmaf(v.y, v.y, sum_sq);
      }
    }
    sum_sq = cta::reduce_sum<kNumThreads>(sum_sq, smem + slot);
    const float rstd = math::rsqrt(sum_sq / kHidden + params.norm.post_eps);
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int idx = threadIdx.x + p * kNumThreads;
      BF16Vec weight_v, out_v;
      weight_v.load(weight, idx);
#pragma unroll
      for (int q = 0; q < kPairs; ++q) {
        const auto normed = muse_ag_norm::mul_pair(vals[p][q], {rstd, rstd});
        out_v[q] = cast<bf16x2_t>(muse_ag_norm::mul_pair(normed, cast<fp32x2_t>(weight_v[q])));
      }
      out_v.store(out, idx);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) params.counter[blockIdx.x].set(phase ^ 1);
}

template <int64_t kHidden, uint32_t kWorld, int kNumThreads, bool kUsePDL>
struct MuseSparkAllGatherRms {
  using TensorView = tvm::ffi::TensorView;

  static void run(CommunicatorRef ref, TensorView local, TensorView output, TensorView weight, double eps) {
    using namespace host;
    const auto& push = ref.get()->get_push_obj();
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, kHidden / kWorld}).with_dtype<bf16_t>().with_device(device).verify(local);
    TensorMatcher({M, kHidden}).with_dtype<bf16_t>().with_device(device).verify(output);
    TensorMatcher({kHidden}).with_dtype<bf16_t>().with_device(device).verify(weight);
    const auto num_rows = static_cast<uint32_t>(M.unwrap());
    RuntimeCheck(num_rows >= 1 && push.world_size == kWorld, "needs M >= 1 on TP", kWorld);
    RuntimeCheck(push.mc_workspace != nullptr, "requires a multicast-capable push plane");
    RuntimeCheck(int64_t(num_rows) * kHidden * 2 <= int64_t(push.slot_bytes), "rows exceed the push slot size");

    const auto params = muse_ag_norm::Params{
        .ws_local = push.workspaces[push.rank],
        .ws_mc = push.mc_workspace,
        .counter = push.counter,
        .num_counters = push.num_blocks,
        .half_bytes = static_cast<uint32_t>(push.slot_bytes * push.world_size),
        .rank = push.rank,
        .num_rows = num_rows,
        .local = static_cast<const bf16_t*>(local.data_ptr()),
        .norm = {.output = output.data_ptr(), .post_weight = weight.data_ptr(), .post_eps = static_cast<float>(eps)},
    };
    LaunchKernel(std::min<uint32_t>(num_rows, push.num_blocks), kNumThreads, device.unwrap())
        .config({.use_pdl = kUsePDL})(muse_spark_all_gather_rms_kernel<kHidden, kWorld, kNumThreads, kUsePDL>, params);
  }
};

}
