// Multicast pooler all-gather fused with the existing RMSNorm before FP4 quantization.
#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace sglang {

namespace muse_ag_rms {

using device::distributed::Counter;

struct Params {
  uint8_t* ws_local;
  uint8_t* ws_mc;
  Counter* counter;
  uint32_t num_counters;
  uint32_t half_bytes;
  uint32_t rank;
  uint32_t num_rows;
  const bf16_t* local;
  const bf16_t* weight;
  bf16_t* normed_out;
  float eps;
};

inline constexpr uint32_t kVec = 8;

template <int kNumThreads>
SGL_DEVICE uint32_t begin_phase(const Params& params) {
  const uint32_t phase = params.counter[blockIdx.x].get() & 1;
  if (blockIdx.x == 0) {
    for (uint32_t i = gridDim.x + threadIdx.x; i < params.num_counters; i += kNumThreads) {
      params.counter[i].set(phase ^ 1);
    }
  }
  return phase;
}

template <uint32_t kNLocal, int kNumThreads>
SGL_DEVICE void push_local_slice(const Params& params, uint32_t half_off) {
  const uint32_t num_local = params.num_rows * kNLocal;
  const uint32_t worker = blockIdx.x * kNumThreads + threadIdx.x;
  const uint32_t stride = gridDim.x * kNumThreads * kVec;
  for (uint32_t elem = worker * kVec; elem < num_local; elem += stride) {
    uint4 raw = *reinterpret_cast<const uint4*>(params.local + elem);
    uint32_t* w = reinterpret_cast<uint32_t*>(&raw);
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      if ((w[j] & 0xffffu) == 0) w[j] |= 0x8000u;
      if ((w[j] >> 16) == 0) w[j] |= 0x80000000u;
    }
    const uint32_t byte_off = half_off + (params.rank * num_local + elem) * sizeof(bf16_t);
    device::ptx::st_multimem_16B(raw, params.ws_mc + byte_off, 0);
  }
}

template <uint32_t kNLocal>
SGL_DEVICE uint4 take_gathered(bf16_t* gathered, uint32_t num_rows, uint32_t row, uint32_t col) {
  bf16_t* src = gathered + ((col / kNLocal) * num_rows + row) * kNLocal + col % kNLocal;
  uint4 raw;
  bool pending;
  do {
    device::ptx::ld_relaxed_16B(raw, src, 0);
    pending = (raw.x & 0xffffu) == 0 || (raw.x >> 16) == 0 || (raw.y & 0xffffu) == 0 ||
              (raw.y >> 16) == 0 || (raw.z & 0xffffu) == 0 || (raw.z >> 16) == 0 ||
              (raw.w & 0xffffu) == 0 || (raw.w >> 16) == 0;
  } while (pending);
  device::AlignedVector<uint32_t, 4> zero;
  zero.fill(0);
  zero.store(src);
  return raw;
}

}  // namespace muse_ag_rms

template <int64_t kHidden, uint32_t kWorld, int kNumThreads, bool kUsePDL>
__global__ void __launch_bounds__(kNumThreads)
    muse_spark_all_gather_rms_norm_kernel(const __grid_constant__ muse_ag_rms::Params params) {
  using namespace device;

  constexpr int kBlock = 16;
  constexpr int kNumWarps = kNumThreads / kWarpThreads;
  constexpr uint32_t kNLocal = static_cast<uint32_t>(kHidden) / kWorld;
  static_assert(kHidden == kNumThreads * kBlock);
  static_assert(kNLocal % kBlock == 0);

  using BF16Vec = AlignedVector<bf16x2_t, muse_ag_rms::kVec / 2>;
  __shared__ float smem[kNumWarps == 1 ? 1 : kNumWarps];

  PDLWaitPrimary<kUsePDL>();
  const uint32_t phase = muse_ag_rms::begin_phase<kNumThreads>(params);
  const uint32_t half_off = phase * params.half_bytes;
  muse_ag_rms::push_local_slice<kNLocal, kNumThreads>(params, half_off);
  PDLTriggerSecondary<kUsePDL>();

  const auto gathered = reinterpret_cast<bf16_t*>(params.ws_local + half_off);
  for (uint32_t row = blockIdx.x; row < params.num_rows; row += gridDim.x) {
    const uint32_t col = threadIdx.x * kBlock;
    const uint4 raw_lo = muse_ag_rms::take_gathered<kNLocal>(gathered, params.num_rows, row, col);
    const uint4 raw_hi = muse_ag_rms::take_gathered<kNLocal>(
        gathered, params.num_rows, row, col + muse_ag_rms::kVec);
    const auto& lo = *reinterpret_cast<const BF16Vec*>(&raw_lo);
    const auto& hi = *reinterpret_cast<const BF16Vec*>(&raw_hi);

    fp32x2_t vals[kBlock / 2];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      vals[q] = cast<fp32x2_t>(lo[q]);
      vals[q + 4] = cast<fp32x2_t>(hi[q]);
    }
    float sum_sq = 0.0f;
#pragma unroll
    for (int q = 0; q < kBlock / 2; ++q) {
      sum_sq = fmaf(vals[q].x, vals[q].x, sum_sq);
      sum_sq = fmaf(vals[q].y, vals[q].y, sum_sq);
    }
    sum_sq = cta::reduce_sum<kNumThreads>(sum_sq, smem);
    const float rstd = math::rsqrt(sum_sq / kHidden + params.eps);

    BF16Vec w_lo, w_hi, out_lo, out_hi;
    w_lo.load(params.weight, threadIdx.x * 2);
    w_hi.load(params.weight, threadIdx.x * 2 + 1);
#pragma unroll
    for (int q = 0; q < kBlock / 2; ++q) {
      fp32x2_t v = vals[q];
      v.x *= rstd;
      v.y *= rstd;
      const auto wf = cast<fp32x2_t>(q < 4 ? w_lo[q] : w_hi[q - 4]);
      v.x *= wf.x;
      v.y *= wf.y;
      const bf16x2_t normed = cast<bf16x2_t>(v);
      if (q < 4) {
        out_lo[q] = normed;
      } else {
        out_hi[q - 4] = normed;
      }
    }
    const auto out = params.normed_out + static_cast<int64_t>(row) * kHidden;
    out_lo.store(out, threadIdx.x * 2);
    out_hi.store(out, threadIdx.x * 2 + 1);
    // reduce_sum has no trailing barrier; a second row must not overwrite
    // smem while other warps are still reading this row's reduction.
    __syncthreads();
  }

  if (threadIdx.x == 0) params.counter[blockIdx.x].set(phase ^ 1);
}

using host::distributed::CommunicatorRef;

template <int64_t kHidden, uint32_t kWorld, int kNumThreads, bool kUsePDL>
struct MuseSparkAllGatherRmsNorm {
  static constexpr int64_t kNLocal = kHidden / kWorld;

  static void run(CommunicatorRef ref,
                  const tvm::ffi::TensorView local,
                  const tvm::ffi::TensorView weight,
                  const tvm::ffi::TensorView normed_out,
                  double eps) {
    using namespace host;
    const auto& push = ref.get()->get_push_obj();

    auto M = SymbolicSize{"num_tokens"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({M, kNLocal}).with_dtype<bf16_t>().with_device(device_).verify(local);
    TensorMatcher({kHidden}).with_dtype<bf16_t>().with_device(device_).verify(weight);
    TensorMatcher({M, kHidden}).with_dtype<bf16_t>().with_device(device_).verify(normed_out);

    const auto num_rows = static_cast<uint32_t>(M.unwrap());
    RuntimeCheck(num_rows >= 1, "fused all-gather norm requires M >= 1");
    RuntimeCheck(push.world_size == kWorld, "the kernel is compiled for TP", kWorld);
    RuntimeCheck(push.mc_workspace != nullptr, "requires a multicast-capable push plane");
    RuntimeCheck(
        int64_t(num_rows) * kHidden * 2 <= int64_t(push.slot_bytes), "gathered rows exceed the push slot size");
    RuntimeCheck(push.num_blocks >= 2, "gather needs at least two push blocks");

    const auto params = muse_ag_rms::Params{
        .ws_local = push.workspaces[push.rank],
        .ws_mc = push.mc_workspace,
        .counter = push.counter,
        .num_counters = push.num_blocks,
        .half_bytes = static_cast<uint32_t>(push.slot_bytes * push.world_size),
        .rank = push.rank,
        .num_rows = num_rows,
        .local = static_cast<const bf16_t*>(local.data_ptr()),
        .weight = static_cast<const bf16_t*>(weight.data_ptr()),
        .normed_out = static_cast<bf16_t*>(normed_out.data_ptr()),
        .eps = static_cast<float>(eps),
    };
    const uint32_t grid = std::min<uint32_t>(num_rows, push.num_blocks);
    LaunchKernel(grid, kNumThreads, device_.unwrap())
        .config({.use_pdl = kUsePDL})(
            muse_spark_all_gather_rms_norm_kernel<kHidden, kWorld, kNumThreads, kUsePDL>, params);
  }
};

}  // namespace sglang
