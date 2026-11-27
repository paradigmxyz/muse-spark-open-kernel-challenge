// Fused bf16 all-gather + RMSNorm for MuseSpark tensor parallelism.
//
// Each rank holds a [M, H / world] column slice of the activations (the output
// of a column-parallel GEMM). Every rank pushes its slice into the push
// workspace of all peers (multicast store when available, else one store per
// peer); each CTA then gathers full rows of H values and applies RMSNorm
// (FP32 sum of squares, optional bf16 weight) to write [M, H] bf16.
//
// Synchronisation is Lamport-style: a bf16 value of +0 is pushed as -0 (same
// number), so an all-zero 16-byte vector means "not arrived yet". Readers spin
// until no lane is zero and then clear the slot for the next use. The
// workspace is double-buffered by a per-CTA phase bit (`begin_phase`).
#pragma once
#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>
#include <algorithm>
#include <cstdint>

#include "all_gather_norm_residual.cuh"

namespace sglang {
namespace muse_ag_rmsnorm {

using device::distributed::Counter;
inline constexpr uint32_t kVec = 8;  // bf16 per 16-byte vector
inline constexpr uint32_t kPairs = kVec / 2;
template <uint32_t kWorld>
struct Params {
  uint8_t* workspaces[kWorld];
  uint8_t* ws_local;
  uint8_t* ws_mc;
  Counter* counter;
  uint32_t num_counters;
  uint32_t half_bytes;
  uint32_t rank;
  uint32_t num_rows;
  const bf16_t* __restrict__ local;
  const bf16_t* __restrict__ weight;
  bf16_t* __restrict__ out;
  float eps;
};

// Reads this CTA's phase and advances the counters no CTA of this grid owns.
template <int kNumThreads, uint32_t kWorld>
SGL_DEVICE uint32_t begin_phase(const Params<kWorld>& params) {
  const uint32_t phase = params.counter[blockIdx.x].get() & 1;
  if (blockIdx.x == 0) {
    for (uint32_t i = gridDim.x + threadIdx.x; i < params.num_counters; i += kNumThreads) {
      params.counter[i].set(phase ^ 1);
    }
  }
  return phase;
}

// Pushes this rank's slice to every peer, tagging +0 halves as -0.
template <uint32_t kNLocal, uint32_t kWorld, int kNumThreads>
SGL_DEVICE void push_local_slice(const Params<kWorld>& params, uint32_t half_off) {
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
    if (params.ws_mc != nullptr) {
      device::ptx::st_multimem_16B(raw, params.ws_mc + byte_off, 0);
    } else {
#pragma unroll
      for (uint32_t peer = 0; peer < kWorld; ++peer) {
        device::ptx::st_relaxed_16B(raw, params.workspaces[peer] + byte_off, 0);
      }
    }
  }
}

using muse_ag_norm::take_gathered;
using muse_ag_norm::vector_pending;

// Like take_gathered, but waits for two vectors per call (pack and pack + 1)
// and returns them from `cache` on alternate calls.
template <int kPacks, int kVectorStride, uint32_t kNLocal>
SGL_DEVICE uint4
receive_pack(bf16_t* gathered, uint32_t num_rows, uint32_t row, uint32_t col, int pack, uint4 (&cache)[2]) {
  if (pack % 2 == 0) {
    if (pack + 1 < kPacks) {
      const uint32_t next_col = col + kVectorStride * kVec;
      bf16_t* src0 = gathered + ((col / kNLocal) * num_rows + row) * kNLocal + col % kNLocal;
      bf16_t* src1 = gathered + ((next_col / kNLocal) * num_rows + row) * kNLocal + next_col % kNLocal;
      do {
        device::ptx::ld_relaxed_16B(cache[0], src0, 0);
        device::ptx::ld_relaxed_16B(cache[1], src1, 0);
      } while (vector_pending(cache[0]) || vector_pending(cache[1]));
      device::AlignedVector<uint32_t, 4> zero;
      zero.fill(0);
      zero.store(src0);
      zero.store(src1);
    } else {
      cache[0] = take_gathered<kNLocal>(gathered, num_rows, row, col);
    }
  }
  return cache[pack % 2];
}

}  // namespace muse_ag_rmsnorm

// One CTA per row (grid-stride): gather H values, RMSNorm, store bf16.
template <int64_t kHidden, uint32_t kWorld, int kNumThreads, bool kUsePDL, bool kHasWeight>
__global__ void __launch_bounds__(kNumThreads)
    muse_spark_all_gather_rmsnorm_row_kernel(const __grid_constant__ muse_ag_rmsnorm::Params<kWorld> params) {
  using namespace device;
  using namespace muse_ag_rmsnorm;
  constexpr int kPacks = kHidden / (kNumThreads * kVec);
  constexpr int kNumWarps = kNumThreads / kWarpThreads;
  constexpr uint32_t kNLocal = static_cast<uint32_t>(kHidden) / kWorld;
  static_assert(kHidden % (kNumThreads * kVec) == 0);
  static_assert(kNLocal % kVec == 0, "a vector must never cross a rank block");
  using BF16Vec = AlignedVector<bf16x2_t, kPairs>;
  __shared__ float smem[kNumWarps == 1 ? 1 : kNumWarps];
  PDLWaitPrimary<kUsePDL>();
  const uint32_t phase = begin_phase<kNumThreads>(params);
  const uint32_t half_off = phase * params.half_bytes;
  push_local_slice<kNLocal, kWorld, kNumThreads>(params, half_off);
  BF16Vec weight_v[kHasWeight ? kPacks : 1];
  if constexpr (kHasWeight) {
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      weight_v[p].load(params.weight, threadIdx.x + p * kNumThreads);
    }
  }
  const auto gathered = reinterpret_cast<bf16_t*>(params.ws_local + half_off);
  for (uint32_t row = blockIdx.x; row < params.num_rows; row += gridDim.x) {
    const int64_t base = static_cast<int64_t>(row) * kHidden;
    bf16_t* const out = params.out + base;
    fp32x2_t vals[kPacks][kPairs];
    uint4 receive_cache[2];
    float sum_sq = 0.0f;
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int idx = threadIdx.x + p * kNumThreads;
      const uint4 raw = receive_pack<kPacks, kNumThreads, kNLocal>(
          gathered, params.num_rows, row, static_cast<uint32_t>(idx) * kVec, p, receive_cache);
      const auto& gathered_v = *reinterpret_cast<const BF16Vec*>(&raw);
#pragma unroll
      for (int q = 0; q < kPairs; ++q) {
        const auto v = cast<fp32x2_t>(gathered_v[q]);
        vals[p][q] = v;
        sum_sq = fmaf(v.x, v.x, sum_sq);
        sum_sq = fmaf(v.y, v.y, sum_sq);
      }
    }
    sum_sq = cta::reduce_sum<kNumThreads>(sum_sq, smem);
    const float rstd = math::rsqrt(sum_sq / static_cast<float>(kHidden) + params.eps);
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int idx = threadIdx.x + p * kNumThreads;
      BF16Vec out_v;
#pragma unroll
      for (int q = 0; q < kPairs; ++q) {
        fp32x2_t v = vals[p][q];
        v.x *= rstd;
        v.y *= rstd;
        if constexpr (kHasWeight) {
          const auto wf = cast<fp32x2_t>(weight_v[p][q]);
          v.x *= wf.x;
          v.y *= wf.y;
        }
        out_v[q] = cast<bf16x2_t>(v);
      }
      out_v.store(out, idx);
    }
    if constexpr (kNumWarps > 1) {
      if (row + gridDim.x < params.num_rows) __syncthreads();
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) params.counter[blockIdx.x].set(phase ^ 1);
  PDLTriggerSecondary<kUsePDL>();
}

using host::distributed::CommunicatorRef;

template <int64_t kHidden, uint32_t kWorld, int kNumThreads, bool kUsePDL>
struct MuseSparkAllGatherRMSNorm {
  static constexpr int64_t kNLocal = kHidden / kWorld;
  static void
  run(CommunicatorRef ref,
      const tvm::ffi::TensorView local,
      const tvm::ffi::Optional<tvm::ffi::TensorView> weight,
      const tvm::ffi::TensorView output,
      double eps) {
    using namespace host;
    const auto& push = ref.get()->get_push_obj();
    auto M = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"hidden_size"};
    auto device_ = SymbolicDevice{};
    H.set_value(kHidden);
    device_.set_options<kDLCUDA>();
    TensorMatcher({M, kNLocal}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(local);
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(output);
    if (weight.has_value()) {
      TensorMatcher({H}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(weight.value());
    }
    const auto num_rows = static_cast<uint32_t>(M.unwrap());
    RuntimeCheck(num_rows >= 1, "all_gather_rmsnorm requires M >= 1");
    RuntimeCheck(push.world_size == kWorld, "the kernel is compiled for TP", kWorld);
    RuntimeCheck(push.num_blocks >= 1, "all_gather_rmsnorm requires at least one counter");
    // The gathered rows are dense from the start of a phase half, which is world_size slots.
    RuntimeCheck(
        int64_t(num_rows) * kHidden * 2 <= int64_t(push.slot_bytes) * kWorld, "gathered rows exceed the push phase");
    const uint32_t grid = std::min<uint32_t>(num_rows, push.num_blocks);
    muse_ag_rmsnorm::Params<kWorld> params{
        .workspaces = {},
        .ws_local = push.workspaces[push.rank],
        .ws_mc = push.mc_workspace,
        .counter = push.counter,
        .num_counters = push.num_blocks,
        .half_bytes = static_cast<uint32_t>(push.slot_bytes * push.world_size),
        .rank = push.rank,
        .num_rows = num_rows,
        .local = static_cast<const bf16_t*>(local.data_ptr()),
        .weight = weight.has_value() ? static_cast<const bf16_t*>(weight.value().data_ptr()) : nullptr,
        .out = static_cast<bf16_t*>(output.data_ptr()),
        .eps = static_cast<float>(eps),
    };
    for (uint32_t i = 0; i < kWorld; ++i) {
      params.workspaces[i] = push.workspaces[i];
    }
    const auto device = device_.unwrap();
    const auto kernel = weight.has_value()
                            ? muse_spark_all_gather_rmsnorm_row_kernel<kHidden, kWorld, kNumThreads, kUsePDL, true>
                            : muse_spark_all_gather_rmsnorm_row_kernel<kHidden, kWorld, kNumThreads, kUsePDL, false>;
    LaunchKernel(grid, kNumThreads, device).config({.use_pdl = kUsePDL})(kernel, params);
  }
};

}  // namespace sglang
