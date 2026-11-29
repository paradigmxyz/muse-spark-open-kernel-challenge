// Fused bf16 multicast all-gather + weighted RMSNorm (MuseSpark pre_expert_norm).
#pragma once

#include <sgl_kernel/ffi.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/distributed/communicator.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace sglang {

namespace muse_ag_rmsnorm {

using device::distributed::Counter;

inline constexpr uint32_t kVec = 8;
inline constexpr int kNumThreads = 256;
inline constexpr int kNumWarps = kNumThreads / 32;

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
  bf16_t* out;
  float eps;
};

template <int64_t kHidden, uint32_t kWorld, bool kUsePDL>
__global__ void __launch_bounds__(kNumThreads, (kHidden <= 4096) ? 8 : 4)
    muse_spark_all_gather_rmsnorm_kernel(const __grid_constant__ Params p) {
  using namespace device;

  constexpr int kPacks = static_cast<int>(kHidden) / (kNumThreads * static_cast<int>(kVec));
  constexpr uint32_t kNLocal = static_cast<uint32_t>(kHidden) / kWorld;
  constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);
  static_assert(kHidden % (kNumThreads * kVec) == 0);
  static_assert(kNLocal % kVec == 0);

  using BF16Vec = AlignedVector<bf16x2_t, 4>;
  using Lamport = distributed::LamportTrait<bf16_t, kVec, /*kAtom=*/4>;

  // Double-buffered warp reduction slots eliminate WAR hazards across persistent rows.
  __shared__ float smem[2][kNumWarps];

  PDLWaitPrimary<kUsePDL>();

  const uint32_t phase = p.counter[blockIdx.x].get() & 1;
  if (blockIdx.x == 0) {
    for (uint32_t i = gridDim.x + threadIdx.x; i < p.num_counters; i += kNumThreads) {
      p.counter[i].set(phase ^ 1);
    }
  }
  const uint32_t half_off = phase * p.half_bytes;

  const uint32_t num_local = p.num_rows * kNLocal;
  const uint32_t worker = blockIdx.x * kNumThreads + threadIdx.x;
  const uint32_t stride = gridDim.x * kNumThreads * kVec;
  for (uint32_t elem = worker * kVec; elem < num_local; elem += stride) {
    BF16Vec lv{};
    lv.load(p.local + elem, 0);
    Lamport::clear_pos_zero(lv.data());
    const uint32_t byte_off = half_off + (p.rank * num_local + elem) * sizeof(bf16_t);
    ptx::st_multimem_16B(lv, p.ws_mc + byte_off, 0);
  }

  bf16_t* gathered = reinterpret_cast<bf16_t*>(p.ws_local + half_off);

  uint32_t iter = 0;
  for (uint32_t row = blockIdx.x; row < p.num_rows; row += gridDim.x, ++iter) {
    BF16Vec v_bf16[kPacks];
    float sum_sq = 0.0f;
#pragma unroll
    for (int pack = 0; pack < kPacks; ++pack) {
      const uint32_t col = (threadIdx.x + pack * kNumThreads) * kVec;
      bf16_t* src = gathered + ((col / kNLocal) * p.num_rows + row) * kNLocal + (col % kNLocal);
      BF16Vec bv{};
      do {
        ptx::ld_relaxed_16B(bv, src, 0);
      } while (Lamport::has_pos_zero(bv.data()));
      BF16Vec zero{};
      Lamport::fill_pos_zero(zero.data());
      ptx::st_global_16B(zero, src, 0);
      v_bf16[pack] = bv;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const auto v = cast<fp32x2_t>(bv[q]);
        sum_sq = fmaf(v.x, v.x, sum_sq);
        sum_sq = fmaf(v.y, v.y, sum_sq);
      }
    }

    sum_sq = cta::reduce_sum<kNumThreads>(sum_sq, smem[iter & 1]);
    const float rstd = math::rsqrt(sum_sq * kInvHidden + p.eps);

    bf16_t* row_out = p.out + static_cast<int64_t>(row) * kHidden;
#pragma unroll
    for (int pack = 0; pack < kPacks; ++pack) {
      const int idx = threadIdx.x + pack * kNumThreads;
      BF16Vec wv;
      wv.load(p.weight, idx);
      BF16Vec ov;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const auto v = cast<fp32x2_t>(v_bf16[pack][q]);
        const auto w = cast<fp32x2_t>(wv[q]);
        ov[q] = cast<bf16x2_t>(fp32x2_t{v.x * rstd * w.x, v.y * rstd * w.y});
      }
      ov.store(row_out, idx);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  if (threadIdx.x == 0) p.counter[blockIdx.x].set(phase ^ 1);
}

}  // namespace muse_ag_rmsnorm

template <int64_t kHidden, uint32_t kWorld, bool kUsePDL>
struct MuseSparkAllGatherRmsNorm {
  static constexpr int64_t kNLocal = kHidden / kWorld;

  static void run(
      host::distributed::CommunicatorRef ref,
      const tvm::ffi::TensorView local,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView out,
      double eps) {
    using namespace host;
    const auto& push = ref.get()->get_push_obj();

    auto M = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"hidden_size"};
    auto dev = SymbolicDevice{};
    H.set_value(kHidden);
    dev.set_options<kDLCUDA>();

    TensorMatcher({M, kNLocal}).with_dtype<bf16_t>().with_device(dev).verify(local);
    TensorMatcher({H}).with_dtype<bf16_t>().with_device(dev).verify(weight);
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(dev).verify(out);

    const auto num_rows = static_cast<uint32_t>(M.unwrap());
    RuntimeCheck(num_rows >= 1, "all_gather_rmsnorm requires M >= 1");
    RuntimeCheck(push.world_size == kWorld, "compiled for TP", kWorld);
    RuntimeCheck(push.mc_workspace != nullptr, "requires multicast-capable push plane");
    RuntimeCheck(
        int64_t(num_rows) * kHidden * 2 <= int64_t(push.slot_bytes),
        "gathered rows exceed push slot size");

    const uint32_t grid = std::min<uint32_t>(num_rows, push.num_blocks);
    const auto params = muse_ag_rmsnorm::Params{
        .ws_local = push.workspaces[push.rank],
        .ws_mc = push.mc_workspace,
        .counter = push.counter,
        .num_counters = push.num_blocks,
        .half_bytes = static_cast<uint32_t>(push.slot_bytes * push.world_size),
        .rank = push.rank,
        .num_rows = num_rows,
        .local = static_cast<const bf16_t*>(local.data_ptr()),
        .weight = static_cast<const bf16_t*>(weight.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .eps = static_cast<float>(eps),
    };
    LaunchKernel(grid, muse_ag_rmsnorm::kNumThreads, dev.unwrap())
        .config({.use_pdl = kUsePDL})(
            muse_ag_rmsnorm::muse_spark_all_gather_rmsnorm_kernel<kHidden, kWorld, kUsePDL>,
            params);
  }
};

}  // namespace sglang
