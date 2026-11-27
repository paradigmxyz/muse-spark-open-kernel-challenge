// Fused bf16 one-shot all-reduce + post-norm + gated residual + pre-norm (MuseSpark attention boundary).
//
// Hopper single-CTA rows, for decode and verify. Every rank multicasts its [M, H] partial into slot `rank` of
// each peer's push workspace with the one-shot push all-reduce's Lamport encoding (a 32-bit word of two +0.0
// halves becomes 0x00008000), so each CTA receives exactly the vectors that all-reduce receives, sums them in
// rank order in fp32 (device::reduce_vec) and rounds to bf16, which is the all-reduce's output. That branch then
// goes through muse_spark_norm_residual_kernel's arithmetic unchanged, so the result is bitwise the separate
// all-reduce followed by the norm-residual boundary.
#include <sgl_kernel/distributed/communicator.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include "norm_residual.cuh"
#include <algorithm>
#include <cstdint>

namespace sglang {

namespace muse_ar_norm {

using device::distributed::Counter;

struct Params {
  uint8_t* ws_local;      // LOCAL VA of the push workspace base (poll + reset)
  uint8_t* ws_mc;         // multicast VA of the push workspace base (push)
  Counter* counter;       // per-block phase counters
  uint32_t num_counters;  // PushPlane::num_blocks
  uint32_t half_bytes;    // world_size * slot_bytes
  uint32_t rank;
  uint32_t num_rows;
  const bf16_t* partial;  // [M, H], this rank's partial sum
  NormResidualParams norm;
};

inline constexpr uint32_t kVec = 8;  // bf16 per 16B
// The one-shot push all-reduce's encoding: 4-byte atoms of 8 bf16 values per 16B vector.
using Lamport = device::distributed::LamportTrait<bf16_t, kVec, /*kAtom=*/4>;
using PairVec = device::AlignedVector<bf16x2_t, kVec / 2>;

// Reads this block's phase and advances the counters no block of this grid owns.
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

template <int kNumThreads>
SGL_DEVICE void push_partial(const Params& params, uint32_t half_off, uint32_t num_elems) {
  const uint32_t worker = blockIdx.x * kNumThreads + threadIdx.x;
  const uint32_t stride = gridDim.x * kNumThreads * kVec;
  for (uint32_t elem = worker * kVec; elem < num_elems; elem += stride) {
    uint4 raw = *reinterpret_cast<const uint4*>(params.partial + elem);
    Lamport::clear_pos_zero(&raw);
    const uint32_t byte_off = half_off + (params.rank * num_elems + elem) * sizeof(bf16_t);
    device::ptx::st_multimem_16B(raw, params.ws_mc + byte_off, 0);
  }
}

// Spins until every rank's partial of the vector at `elem` arrived, sums them as the all-reduce does, then
// clears this rank's copies of the slots.
template <uint32_t kWorld>
SGL_DEVICE PairVec take_reduced(bf16_t* gathered, uint32_t num_elems, uint32_t elem) {
  PairVec parts[kWorld];
  bool pending;
  do {
    pending = false;
#pragma unroll
    for (uint32_t i = 0; i < kWorld; ++i) {
      device::ptx::ld_relaxed_16B(parts[i], gathered + i * num_elems + elem, 0);
    }
#pragma unroll
    for (uint32_t i = 0; i < kWorld; ++i) {
      pending |= Lamport::has_pos_zero(parts[i].data());
    }
  } while (pending);
  const PairVec sum = device::reduce_vec(parts);
  device::AlignedVector<uint32_t, 4> zero;
  zero.fill(0);
#pragma unroll
  for (uint32_t i = 0; i < kWorld; ++i) {
    zero.store(gathered + i * num_elems + elem);
  }
  return sum;
}

}  // namespace muse_ar_norm

// Persistent single-CTA rows: block bx owns rows bx, bx + grid, ...
template <
    int64_t kHidden,
    uint32_t kWorld,
    int kNumThreads,
    bool kUsePDL,
    bool kPrefetchWeights,
    bool kPostNormIsInputScale,
    bool kHasRouter,
    bool kPostWeight,
    bool kGate>
__global__ void __launch_bounds__(kNumThreads)
    muse_spark_all_reduce_norm_residual_row_kernel(const __grid_constant__ muse_ar_norm::Params params) {
  using namespace device;
  using namespace device::norm_residual;

  constexpr int kPacks = kHidden / (kNumThreads * kVec);
  constexpr int kNumWarps = kNumThreads / kWarpThreads;
  constexpr int kPreSlots = kPrefetchWeights ? kPacks : 1;
  static_assert(kHidden % (kNumThreads * kVec) == 0);

  using BF16Vec = AlignedVector<bf16x2_t, kPairs>;
  using F32Vec = AlignedVector<fp32x2_t, kFPairs>;
  static_assert(sizeof(BF16Vec) == sizeof(muse_ar_norm::PairVec));

  const auto& norm = params.norm;
  const auto post_weight = static_cast<const bf16_t*>(norm.post_weight);
  const auto pre_weight = static_cast<const bf16_t*>(norm.pre_weight);
  const auto alpha_ptr = static_cast<const fp32_t*>(norm.alpha);
  const auto beta_ptr = static_cast<const fp32_t*>(norm.beta);

  __shared__ float smem[kNumWarps == 1 ? 1 : 2 * kNumWarps];

  const bool channel_wise = kGate && norm.gate_channel_wise;
  const bool has_pre_weight = norm.has_pre_weight;
  const bool pre_bf16 = norm.pre_norm_bf16;

  PDLWaitPrimary<kUsePDL>();
  const uint32_t phase = muse_ar_norm::begin_phase<kNumThreads>(params);
  const uint32_t half_off = phase * params.half_bytes;
  const uint32_t num_elems = params.num_rows * static_cast<uint32_t>(kHidden);
  muse_ar_norm::push_partial<kNumThreads>(params, half_off, num_elems);
  PDLTriggerSecondary<kUsePDL>();

  const auto gathered = reinterpret_cast<bf16_t*>(params.ws_local + half_off);
  for (uint32_t row = blockIdx.x; row < params.num_rows; row += gridDim.x) {
    const int64_t base = static_cast<int64_t>(row) * kHidden;
    const auto stream = static_cast<const fp32_t*>(norm.stream) + base;
    const auto out = static_cast<bf16_t*>(norm.output) + base;
    const auto new_stream = static_cast<fp32_t*>(norm.new_stream) + base;
    const auto router = static_cast<fp32_t*>(norm.router_out) + (kHasRouter ? base : 0);

    fp32x2_t vals[kPacks][kPairs];
    fp32x2_t post_w[kPostWeight ? kPacks : 1][kPairs];
    F32Vec stream_v[kPacks][kFParts];
    F32Vec alpha_pf[kPreSlots][kFParts], beta_pf[kPreSlots][kFParts];
    BF16Vec pre_w_pf[kPreSlots];

    float sum_sq = 0.0f;
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int idx = threadIdx.x + p * kNumThreads;
#pragma unroll
      for (int j = 0; j < kFParts; ++j)
        stream_v[p][j].load(stream, idx * kFParts + j);
      if constexpr (kPrefetchWeights) {
        if (has_pre_weight) pre_w_pf[p].load(pre_weight, idx);
        if constexpr (kGate) {
          if (channel_wise) {
#pragma unroll
            for (int j = 0; j < kFParts; ++j) {
              alpha_pf[p][j].load(alpha_ptr, idx * kFParts + j);
              beta_pf[p][j].load(beta_ptr, idx * kFParts + j);
            }
          }
        }
      }
      if constexpr (kPostWeight) {
        BF16Vec weight_v;
        weight_v.load(post_weight, idx);
#pragma unroll
        for (int q = 0; q < kPairs; ++q)
          post_w[p][q] = cast<fp32x2_t>(weight_v[q]);
      }
      const auto reduced =
          muse_ar_norm::take_reduced<kWorld>(gathered, num_elems, static_cast<uint32_t>(base) + idx * kVec);
      const auto& branch_v = *reinterpret_cast<const BF16Vec*>(&reduced);
#pragma unroll
      for (int q = 0; q < kPairs; ++q) {
        auto v = cast<fp32x2_t>(branch_v[q]);
        if constexpr (kPostNormIsInputScale && kPostWeight) {
          v.x *= post_w[p][q].x;
          v.y *= post_w[p][q].y;
          v = round_bf16(v);
        }
        vals[p][q] = v;
        sum_sq = fmaf(v.x, v.x, sum_sq);
        sum_sq = fmaf(v.y, v.y, sum_sq);
      }
    }

    sum_sq = cta::reduce_sum<kNumThreads>(sum_sq, smem);
    const float post_rstd = math::rsqrt(sum_sq / kHidden + norm.post_eps);

    fp32x2_t gate_a = {1.0f, 1.0f};
    fp32x2_t gate_b = {1.0f, 1.0f};
    if constexpr (kGate) {
      if (!channel_wise) {
        gate_a.x = gate_a.y = *alpha_ptr;
        gate_b.x = gate_b.y = *beta_ptr;
      }
    }

    float pre_sum_sq = 0.0f;
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int idx = threadIdx.x + p * kNumThreads;
      F32Vec alpha_v[kFParts], beta_v[kFParts];
      if constexpr (kGate) {
        if (channel_wise) {
#pragma unroll
          for (int j = 0; j < kFParts; ++j) {
            if constexpr (kPrefetchWeights) {
              alpha_v[j] = alpha_pf[p][j];
              beta_v[j] = beta_pf[p][j];
            } else {
              alpha_v[j].load(alpha_ptr, idx * kFParts + j);
              beta_v[j].load(beta_ptr, idx * kFParts + j);
            }
          }
        }
      }
      F32Vec new_stream_v[kFParts];
#pragma unroll
      for (int q = 0; q < kPairs; ++q) {
        const int h = q / kFPairs;
        const int l = q % kFPairs;
        fp32x2_t normed_b = vals[p][q];
        normed_b.x *= post_rstd;
        normed_b.y *= post_rstd;
        if constexpr (!kPostNormIsInputScale && kPostWeight) {
          normed_b.x *= post_w[p][q].x;
          normed_b.y *= post_w[p][q].y;
        }
        normed_b = round_bf16(normed_b);
        const fp32x2_t s = stream_v[p][h][l];
        fp32x2_t new_s;
        if constexpr (kGate) {
          const fp32x2_t ga = channel_wise ? alpha_v[h][l] : gate_a;
          const fp32x2_t gb = channel_wise ? beta_v[h][l] : gate_b;
          new_s.x = ga.x * s.x + gb.x * normed_b.x;
          new_s.y = ga.y * s.y + gb.y * normed_b.y;
        } else {
          new_s.x = s.x + normed_b.x;
          new_s.y = s.y + normed_b.y;
        }
        new_stream_v[h][l] = new_s;
        const fp32x2_t pre_v = pre_bf16 ? round_bf16(new_s) : new_s;
        vals[p][q] = pre_v;
        pre_sum_sq = fmaf(pre_v.x, pre_v.x, pre_sum_sq);
        pre_sum_sq = fmaf(pre_v.y, pre_v.y, pre_sum_sq);
      }
#pragma unroll
      for (int j = 0; j < kFParts; ++j)
        new_stream_v[j].store(new_stream, idx * kFParts + j);
    }

    pre_sum_sq = cta::reduce_sum<kNumThreads>(pre_sum_sq, kNumWarps == 1 ? smem : smem + kNumWarps);
    const float pre_rstd = math::rsqrt(pre_sum_sq / kHidden + norm.pre_eps);

#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
      const int idx = threadIdx.x + p * kNumThreads;
      BF16Vec weight_v;
      if (has_pre_weight) {
        if constexpr (kPrefetchWeights) {
          weight_v = pre_w_pf[p];
        } else {
          weight_v.load(pre_weight, idx);
        }
      }
      BF16Vec out_v;
      F32Vec router_v[kFParts];
#pragma unroll
      for (int q = 0; q < kPairs; ++q) {
        fp32x2_t v = vals[p][q];
        v.x *= pre_rstd;
        v.y *= pre_rstd;
        if (has_pre_weight) {
          const auto wf = cast<fp32x2_t>(weight_v[q]);
          v.x *= wf.x;
          v.y *= wf.y;
        }
        if (pre_bf16) v = round_bf16(v);
        out_v[q] = cast<bf16x2_t>(v);
        if constexpr (kHasRouter) {
          router_v[q / kFPairs][q % kFPairs] = v;
        }
      }
      out_v.store(out, idx);
      if constexpr (kHasRouter) {
#pragma unroll
        for (int j = 0; j < kFParts; ++j)
          router_v[j].store(router, idx * kFParts + j);
      }
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) params.counter[blockIdx.x].set(phase ^ 1);
}

using host::distributed::CommunicatorRef;

template <
    int64_t kHidden,
    uint32_t kWorld,
    int kNumThreads,
    bool kUsePDL,
    bool kPrefetchWeights,
    bool kPostNormIsInputScale,
    bool kHasRouter,
    bool kHasPostWeight,
    bool kHasGate>
struct MuseSparkAllReduceNormResidual {
  static void
  run(CommunicatorRef ref,
      const tvm::ffi::TensorView partial,
      const tvm::ffi::TensorView stream,
      const tvm::ffi::TensorView output,
      const tvm::ffi::TensorView new_stream,
      const tvm::ffi::Optional<tvm::ffi::TensorView> router_out,
      const tvm::ffi::Optional<tvm::ffi::TensorView> post_weight,
      const tvm::ffi::Optional<tvm::ffi::TensorView> pre_weight,
      const tvm::ffi::Optional<tvm::ffi::TensorView> alpha,
      const tvm::ffi::Optional<tvm::ffi::TensorView> beta,
      double post_eps,
      double pre_eps) {
    using namespace host;
    const auto& push = ref.get()->get_push_obj();

    auto M = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"hidden_size"};
    auto G = SymbolicSize{"gate_dim"};
    auto device_ = SymbolicDevice{};
    H.set_value(kHidden);
    device_.set_options<kDLCUDA>();

    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(partial);
    TensorMatcher({M, H}).with_dtype<fp32_t>().with_device(device_).verify(stream);
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(output);
    TensorMatcher({M, H}).with_dtype<fp32_t>().with_device(device_).verify(new_stream);
    RuntimeCheck(router_out.has_value() == kHasRouter, "router_out presence must match kHasRouter");
    if (router_out.has_value()) {
      TensorMatcher({M, H}).with_dtype<fp32_t>().with_device(device_).verify(router_out.value());
    }
    if (post_weight.has_value()) {
      TensorMatcher({H}).with_dtype<bf16_t>().with_device(device_).verify(post_weight.value());
    }
    if (pre_weight.has_value()) {
      TensorMatcher({H}).with_dtype<bf16_t>().with_device(device_).verify(pre_weight.value());
    }
    const bool gate = alpha.has_value();
    RuntimeCheck(gate == beta.has_value(), "alpha and beta must both be present or both absent");
    RuntimeCheck(post_weight.has_value() == kHasPostWeight, "post_weight presence must match kHasPostWeight");
    RuntimeCheck(gate == kHasGate, "alpha/beta presence must match kHasGate");
    bool gate_channel_wise = false;
    if (gate) {
      TensorMatcher({G}).with_dtype<fp32_t>().with_device(device_).verify(alpha.value());
      TensorMatcher({G}).with_dtype<fp32_t>().with_device(device_).verify(beta.value());
      const auto n = G.unwrap();
      RuntimeCheck(n == 1 || n == kHidden, "alpha/beta must have 1 or hidden_size elements");
      gate_channel_wise = (n == kHidden);
    }

    const auto num_rows = static_cast<uint32_t>(M.unwrap());
    RuntimeCheck(num_rows >= 1, "fused all-reduce norm requires M >= 1");
    RuntimeCheck(push.world_size == kWorld, "the kernel is compiled for TP", kWorld);
    RuntimeCheck(push.mc_workspace != nullptr, "requires a multicast-capable push plane");
    RuntimeCheck(int64_t(num_rows) * kHidden * 2 <= int64_t(push.slot_bytes), "partials exceed the push slot size");
    const uint32_t grid = std::min<uint32_t>(num_rows, push.num_blocks);

    const auto params = muse_ar_norm::Params{
        .ws_local = push.workspaces[push.rank],
        .ws_mc = push.mc_workspace,
        .counter = push.counter,
        .num_counters = push.num_blocks,
        .half_bytes = static_cast<uint32_t>(push.slot_bytes * push.world_size),
        .rank = push.rank,
        .num_rows = num_rows,
        .partial = static_cast<const bf16_t*>(partial.data_ptr()),
        .norm =
            NormResidualParams{
                .branch = nullptr,
                .stream = stream.data_ptr(),
                .output = output.data_ptr(),
                .new_stream = new_stream.data_ptr(),
                .router_out = kHasRouter ? router_out.value().data_ptr() : nullptr,
                .post_weight = post_weight.has_value() ? post_weight.value().data_ptr() : nullptr,
                .pre_weight = pre_weight.has_value() ? pre_weight.value().data_ptr() : nullptr,
                .alpha = gate ? alpha.value().data_ptr() : nullptr,
                .beta = gate ? beta.value().data_ptr() : nullptr,
                .post_eps = static_cast<float>(post_eps),
                .pre_eps = static_cast<float>(pre_eps),
                .num_rows = static_cast<int>(num_rows),
                .gate_channel_wise = gate_channel_wise,
                .has_pre_weight = pre_weight.has_value(),
                .pre_norm_bf16 = false,
            },
    };
    LaunchKernel(grid, kNumThreads, device_.unwrap())
        .config({.use_pdl = kUsePDL})(
            muse_spark_all_reduce_norm_residual_row_kernel<
                kHidden,
                kWorld,
                kNumThreads,
                kUsePDL,
                kPrefetchWeights,
                kPostNormIsInputScale,
                kHasRouter,
                kHasPostWeight,
                kHasGate>,
            params);
  }
};

}  // namespace sglang
