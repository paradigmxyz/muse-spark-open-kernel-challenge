#pragma once

#include "gather_transport.cuh"
#include "norm_residual.cuh"

#include <algorithm>
#include <array>
#include <limits>

namespace sglang {
namespace muse_ar_norm {

template <uint32_t kWorld>
struct Params {
  std::array<uint8_t*, kWorld> peers;
  device::distributed::Counter* counters;
  uint32_t num_counters;
  uint32_t half_bytes;
  uint32_t ready_off;
  uint32_t rank;
  uint32_t num_vecs;
  bool emulate_push;
  NormResidualParams norm;
};

template <uint32_t kWorld>
struct ReducedBranch {
  uint8_t* base;
  uint32_t ready_off;
  uint32_t num_vecs;
  bool emulate_push;

  template <typename Vec>
  SGL_DEVICE Vec load(int64_t index) const {
    Vec values[kWorld];
#pragma unroll
    for (uint32_t rank = 0; rank < kWorld; ++rank) {
      uint4 raw = muse_gather::take_vector(base, ready_off, rank * num_vecs + index);
      values[rank] = *reinterpret_cast<const Vec*>(&raw);
      // Reproduce stock push arithmetic, not its lossy transport encoding.
      // Pull algorithms instead sum the unmodified BF16 input bits.
      if (emulate_push) device::distributed::LamportTrait<bf16_t, 8, 4>::clear_pos_zero(values[rank].data());
    }
    return device::reduce_vec(values);
  }
};

template <
    int64_t kHidden,
    uint32_t kWorld,
    int kThreads,
    bool kUsePDL,
    bool kPrefetch,
    bool kInputScale,
    bool kRouter,
    bool kPostWeight,
    bool kGate>
__global__ void __launch_bounds__(kThreads) kernel(const __grid_constant__ Params<kWorld> p) {
  device::PDLWaitPrimary<kUsePDL>();
  __shared__ uint32_t epoch;
  if (threadIdx.x == 0) epoch = p.counters[blockIdx.x].get();
  __syncthreads();
  const uint32_t phase = epoch & 1;
  const uint32_t half_off = phase * p.half_bytes;
  const uint32_t work_blocks = gridDim.x - 1;
  if (blockIdx.x == work_blocks) {
    for (uint32_t i = work_blocks + threadIdx.x; i < p.num_counters; i += kThreads) {
      p.counters[i].set(phase ^ 1);
    }
    device::PDLTriggerSecondary<kUsePDL>();
    return;
  }
  const auto input = static_cast<const uint4*>(p.norm.branch);
  for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < p.num_vecs; i += work_blocks * kThreads) {
    muse_gather::publish_vector<kWorld>(p.peers.data(), half_off, p.ready_off, p.rank * p.num_vecs + i, input[i]);
  }
  __syncthreads();
  const ReducedBranch<kWorld> reader{p.peers[p.rank] + half_off, p.ready_off, p.num_vecs, p.emulate_push};
  for (uint32_t row = blockIdx.x; row < p.norm.num_rows; row += work_blocks) {
    norm_residual_row<kHidden, kThreads, kPrefetch, kInputScale, kRouter, kPostWeight, kGate>(p.norm, row, reader);
    // The row helper reuses shared reduction storage on its next iteration.
    __syncthreads();
  }
  if (threadIdx.x == 0) p.counters[blockIdx.x].set(phase ^ 1);
  __syncthreads();
  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace muse_ar_norm

template <
    int64_t kHidden,
    uint32_t kWorld,
    int kThreads,
    bool kUsePDL,
    bool kPrefetch,
    bool kInputScale,
    bool kRouter>
struct MuseSparkAllReduceNormResidual {
  static_assert(kWorld == 8 && (kHidden == 4096 || kHidden == 8192));

  static void run(
      host::distributed::CommunicatorRef ref,
      tvm::ffi::TensorView branch,
      tvm::ffi::TensorView stream,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView new_stream,
      tvm::ffi::Optional<tvm::ffi::TensorView> router,
      tvm::ffi::Optional<tvm::ffi::TensorView> post_weight,
      tvm::ffi::Optional<tvm::ffi::TensorView> pre_weight,
      tvm::ffi::Optional<tvm::ffi::TensorView> alpha,
      tvm::ffi::Optional<tvm::ffi::TensorView> beta,
      double post_eps,
      double pre_eps,
      bool emulate_push) {
    using namespace host;
    const auto& push = ref.get()->get_push_obj();
    SymbolicSize rows{"rows"};
    SymbolicSize gate_dim{"gate_dim"};
    SymbolicDevice device;
    device.set_options<kDLCUDA>();
    const auto matrix = [&]<typename T>(tvm::ffi::TensorView value) {
      TensorMatcher({rows, kHidden})
          .with_strides({kHidden, 1})
          .with_dtype<T>()
          .with_device(device)
          .ensure_alignment(16)
          .verify(value);
    };
    matrix.template operator()<bf16_t>(branch);
    matrix.template operator()<fp32_t>(stream);
    matrix.template operator()<bf16_t>(output);
    matrix.template operator()<fp32_t>(new_stream);
    CHECK_HOST(router.has_value() == kRouter);
    if constexpr (kRouter) matrix.template operator()<fp32_t>(router.value());
    for (auto weight : {post_weight, pre_weight}) {
      if (weight.has_value()) {
        TensorMatcher({kHidden}).with_strides({1}).with_dtype<bf16_t>().with_device(device).verify(weight.value());
      }
    }
    CHECK_HOST(alpha.has_value() == beta.has_value());
    for (auto gate : {alpha, beta}) {
      if (gate.has_value()) {
        TensorMatcher({gate_dim}).with_strides({1}).with_dtype<fp32_t>().with_device(device).verify(gate.value());
      }
    }
    CHECK_HOST(!alpha.has_value() || gate_dim.unwrap() == 1 || gate_dim.unwrap() == kHidden);
    const auto m = rows.unwrap();
    CHECK_HOST(m > 0 && m <= 256);
    CHECK_HOST(push.world_size == kWorld && push.num_blocks >= 2);
    CHECK_HOST(muse_gather::slot_bytes(m * kHidden) <= push.slot_bytes);
    CHECK_HOST(push.slot_bytes <= std::numeric_limits<uint32_t>::max() / kWorld);
    const uint32_t half_bytes = push.slot_bytes * kWorld;
    muse_ar_norm::Params<kWorld> p{
        .counters = push.counter,
        .num_counters = push.num_blocks,
        .half_bytes = half_bytes,
        .ready_off = muse_gather::ready_offset(half_bytes),
        .rank = push.rank,
        .num_vecs = static_cast<uint32_t>(m * kHidden / muse_gather::kVec),
        .emulate_push = emulate_push,
        .norm = {
            .branch = branch.data_ptr(),
            .stream = stream.data_ptr(),
            .output = output.data_ptr(),
            .new_stream = new_stream.data_ptr(),
            .router_out = kRouter ? router.value().data_ptr() : nullptr,
            .post_weight = post_weight.has_value() ? post_weight.value().data_ptr() : nullptr,
            .pre_weight = pre_weight.has_value() ? pre_weight.value().data_ptr() : nullptr,
            .alpha = alpha.has_value() ? alpha.value().data_ptr() : nullptr,
            .beta = beta.has_value() ? beta.value().data_ptr() : nullptr,
            .post_eps = static_cast<float>(post_eps),
            .pre_eps = static_cast<float>(pre_eps),
            .num_rows = static_cast<int>(m),
            .gate_channel_wise = alpha.has_value() && gate_dim.unwrap() == kHidden,
            .has_pre_weight = pre_weight.has_value(),
            .pre_norm_bf16 = false,
        }};
    for (uint32_t rank = 0; rank < kWorld; ++rank) p.peers[rank] = push.workspaces[rank];
    const uint32_t sm_count = host::runtime::get_sm_count(device.unwrap().device_id);
    CHECK_HOST(sm_count >= 2);
    const uint32_t blocks = std::min({static_cast<uint32_t>(m), push.num_blocks - 1, sm_count - 1});
    const auto launch = [&]<bool kPostWeight, bool kGate>() {
      LaunchKernel(blocks + 1, kThreads, device.unwrap()).enable_pdl(kUsePDL)(
          muse_ar_norm::kernel<kHidden, kWorld, kThreads, kUsePDL, kPrefetch, kInputScale, kRouter, kPostWeight, kGate>,
          p);
    };
    if (post_weight.has_value()) {
      if (alpha.has_value()) launch.template operator()<true, true>();
      else launch.template operator()<true, false>();
    } else {
      if (alpha.has_value()) launch.template operator()<false, true>();
      else launch.template operator()<false, false>();
    }
  }
};

}  // namespace sglang
