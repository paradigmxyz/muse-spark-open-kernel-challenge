// bf16 all-gather of [M, N / world] column slices fused with fp32 RMSNorm; all_gather.cuh's protocol, a row per block.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace sglang {

namespace muse_ag_rms_norm {

using device::distributed::Counter;

constexpr uint32_t kVec = 16 / sizeof(bf16_t);  // 8 bf16 (16B) per vector

struct Params {
  uint8_t* ws_local;      // LOCAL VA of the push workspace base (poll + reset)
  uint8_t* ws_mc;         // multicast VA of the push workspace base (push)
  Counter* counter;       // per-block phase counters
  uint32_t num_counters;  // PushPlane::num_blocks
  uint32_t half_bytes;    // world_size * slot_bytes
  uint32_t rank;
  const bf16_t* local;   // [M, N / world]
  const bf16_t* weight;  // [N]
  float eps;
  bf16_t* out;  // [M, N]
  uint32_t num_rows;
};

}  // namespace muse_ag_rms_norm

// Slot layout inside a phase half: dense [world][M][N / world] bf16, as all_gather.cuh.
template <uint32_t N, uint32_t kWorld, uint32_t kNumThreads, bool kUsePDL>
__global__ __launch_bounds__(kNumThreads) void all_gather_rms_norm_kernel(
    const __grid_constant__ muse_ag_rms_norm::Params params) {
  using namespace device;
  using namespace muse_ag_rms_norm;
  using vec_t = AlignedVector<bf16x2_t, kVec / 2>;
  using Lamport = distributed::LamportTrait<bf16_t, kVec, /*kAtom=*/2>;
  constexpr uint32_t kNLocal = N / kWorld;
  constexpr uint32_t kVecs = N / (kNumThreads * kVec);
  constexpr uint32_t kNumWarps = kNumThreads / kWarpThreads;
  constexpr float kInvN = 1.0f / static_cast<float>(N);
  static_assert(N % (kNumThreads * kVec) == 0 && kNLocal % kVec == 0, "a vector must never cross a rank block");
  static_assert(kNumWarps <= kWarpThreads);
  const auto bx = blockIdx.x;
  const auto tx = threadIdx.x;
  PDLWaitPrimary<kUsePDL>();
  const uint32_t phase = params.counter[bx].get() & 1;
  const uint32_t half_off = phase * params.half_bytes;

  // the last block flips its own counter and every one past the grid
  if (const auto num_blocks = gridDim.x; bx == num_blocks - 1) {
    [[unlikely]];
    PDLTriggerSecondary<kUsePDL>();
    __syncthreads();
    for (uint32_t i = num_blocks - 1 + tx; i < params.num_counters; i += kNumThreads) {
      params.counter[i].set(phase ^ 1);
    }
    return void();
  }
  const uint32_t num_work_blocks = gridDim.x - 1;

  const uint32_t stride = num_work_blocks * kNumThreads * kVec;
  for (uint32_t local_elem = (bx * kNumThreads + tx) * kVec; local_elem < params.num_rows * kNLocal;
       local_elem += stride) {
    uint4 raw = *reinterpret_cast<const uint4*>(params.local + local_elem);
    // +0.0 is the "not arrived" marker; -0.0 is numerically identical
    Lamport::clear_pos_zero(&raw);
    const uint32_t byte_off = half_off + (params.rank * params.num_rows * kNLocal + local_elem) * sizeof(bf16_t);
    ptx::st_multimem_16B(raw, params.ws_mc + byte_off, 0);
  }
  PDLTriggerSecondary<kUsePDL>();

  __shared__ float warp_sums[kNumWarps];
  const auto base = reinterpret_cast<bf16_t*>(params.ws_local + half_off);
  for (uint32_t row = bx; row < params.num_rows; row += num_work_blocks) {
    fp32x2_t values[kVecs][kVec / 2];
    float sum = 0.0f;
#pragma unroll
    for (uint32_t v = 0; v < kVecs; ++v) {
      const uint32_t col = (tx + v * kNumThreads) * kVec;
      bf16_t* src = base + ((col / kNLocal) * params.num_rows + row) * kNLocal + col % kNLocal;
      uint4 raw;
      do {
        ptx::ld_relaxed_16B(raw, src, 0);
      } while (Lamport::has_pos_zero(&raw));
      AlignedVector<uint32_t, 4> zero;
      zero.fill(0);
      zero.store(src);
      const auto& gathered = *reinterpret_cast<const vec_t*>(&raw);
#pragma unroll
      for (uint32_t j = 0; j < kVec / 2; ++j) {
        values[v][j] = cast<fp32x2_t>(gathered[j]);
        sum = fmaf(values[v][j].x, values[v][j].x, sum);
        sum = fmaf(values[v][j].y, values[v][j].y, sum);
      }
    }
    const float rstd = math::rsqrt(cta::reduce_sum<kNumThreads>(sum, warp_sums) * kInvN + params.eps);
#pragma unroll
    for (uint32_t v = 0; v < kVecs; ++v) {
      const uint32_t index = tx + v * kNumThreads;
      vec_t weight, out;
      weight.load(params.weight, index);
#pragma unroll
      for (uint32_t j = 0; j < kVec / 2; ++j) {
        const auto w = cast<fp32x2_t>(weight[j]);
        out[j] = cast<bf16x2_t>(fp32x2_t{values[v][j].x * rstd * w.x, values[v][j].y * rstd * w.y});
      }
      out.store(params.out + int64_t(row) * N, index);
    }
    __syncthreads();  // warp_sums is rewritten by the next row
  }
  __syncthreads();
  if (tx == 0) params.counter[bx].set(phase ^ 1);
}

using host::distributed::CommunicatorRef;

template <uint32_t N, uint32_t kWorld, uint32_t kNumThreads, bool kUsePDL>
struct MuseSparkAllGatherRmsNorm {
  static constexpr uint32_t kNLocal = N / kWorld;

  /// \brief Gathers every rank's column slice of each row through the push plane, then RMS-normalizes the rows.
  static void
  run(CommunicatorRef ref,
      tvm::ffi::TensorView local,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView out,
      double eps) {
    using namespace host;
    const auto& push = ref.get()->get_push_obj();
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, kNLocal}).with_dtype<bf16_t>().with_device(device).verify(local);
    TensorMatcher({N}).with_dtype<bf16_t>().with_device(device).verify(weight);
    TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).verify(out);
    const auto num_tokens = static_cast<uint32_t>(M.unwrap());
    RuntimeCheck(num_tokens >= 1, "fused all-gather RMSNorm requires M >= 1");
    RuntimeCheck(push.world_size == kWorld, "the kernel is compiled for TP", kWorld);
    RuntimeCheck(int64_t(num_tokens) * N * 2 <= int64_t(push.slot_bytes), "gathered rows exceed the push slot size");
    RuntimeCheck(push.mc_workspace != nullptr, "requires a multicast-capable push plane");
    RuntimeCheck(push.num_blocks >= 2, "gather needs a work block and a counter-update block");
    RuntimeCheck(int64_t(push.slot_bytes) * kWorld * 2 <= int64_t(UINT32_MAX), "push plane offsets exceed 32 bits");

    const auto params = muse_ag_rms_norm::Params{
        .ws_local = push.workspaces[push.rank],
        .ws_mc = push.mc_workspace,
        .counter = push.counter,
        .num_counters = push.num_blocks,
        .half_bytes = static_cast<uint32_t>(push.slot_bytes * push.world_size),
        .rank = push.rank,
        .local = static_cast<const bf16_t*>(local.data_ptr()),
        .weight = static_cast<const bf16_t*>(weight.data_ptr()),
        .eps = static_cast<float>(eps),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .num_rows = num_tokens,
    };
    const uint32_t num_work_blocks = std::min<uint32_t>(num_tokens, push.num_blocks - 1);
    LaunchKernel(num_work_blocks + 1, kNumThreads, device.unwrap())
        .enable_pdl(kUsePDL)(all_gather_rms_norm_kernel<N, kWorld, kNumThreads, kUsePDL>, params);
  }
};

}  // namespace sglang
