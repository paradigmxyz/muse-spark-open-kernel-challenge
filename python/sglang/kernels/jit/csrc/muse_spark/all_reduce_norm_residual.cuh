// Fused bf16 TP all-reduce + post-norm + gated residual + pre-norm (Muse Spark attention boundary).
#include "all_gather_norm_residual.cuh"

namespace sglang {

namespace muse_ar_norm {

using device::distributed::Counter;
using muse_ag_norm::kVec;

template <uint32_t kWorld>
struct Params {
  uint8_t* ws[kWorld];    // this rank's VA of every rank's push workspace base
  uint8_t* ws_mc;         // multicast VA of the push workspace base, or null
  Counter* counter;       // per-block phase counters
  uint32_t num_counters;  // PushPlane::num_blocks
  uint32_t half_bytes;    // world_size * slot_bytes
  uint32_t rank;
  uint32_t num_rows;
  const bf16_t* partial;  // [M, H], this rank's partial sums
  NormResidualParams norm;
};

// +0.0 marks "not arrived"; -0.0 is numerically identical.
SGL_DEVICE void mark_arrived(uint4& raw) {
  uint32_t* w = reinterpret_cast<uint32_t*>(&raw);
#pragma unroll
  for (uint32_t j = 0; j < 4; ++j) {
    if ((w[j] & 0xffffu) == 0) w[j] |= 0x8000u;
    if ((w[j] >> 16) == 0) w[j] |= 0x80000000u;
  }
}

// Both shots of the reduction; returns once this worker's sums are out.
template <uint32_t kHidden, uint32_t kWorld, int kNumThreads, bool kMulticast>
SGL_DEVICE void reduce_and_publish(const Params<kWorld>& params, uint32_t half_off) {
  using BF16Vec = device::AlignedVector<bf16x2_t, kVec / 2>;
  constexpr uint32_t kNLocal = kHidden / kWorld;
  const uint32_t num_rows = params.num_rows;
  const uint32_t rank = params.rank;
  const uint32_t worker = blockIdx.x * kNumThreads + threadIdx.x;
  const uint32_t stride = gridDim.x * kNumThreads * kVec;
  const uint32_t partial_off = half_off + num_rows * kHidden * sizeof(bf16_t);
  // Shot 1: this rank's partial of every other owner's columns.
  for (uint32_t elem = worker * kVec; elem < num_rows * kHidden; elem += stride) {
    const uint32_t row = elem / kHidden;
    const uint32_t col = elem % kHidden;
    const uint32_t owner = col / kNLocal;
    if (owner == rank) continue;
    uint4 raw = *reinterpret_cast<const uint4*>(params.partial + elem);
    mark_arrived(raw);
    const uint32_t slot = (rank * num_rows + row) * kNLocal + col % kNLocal;
    device::ptx::st_relaxed_16B(raw, params.ws[owner] + partial_off + slot * sizeof(bf16_t), 0);
  }
  // Shot 2: sum the partials of this rank's columns and publish.
  uint8_t* const mine = params.ws[rank];
  for (uint32_t elem = worker * kVec; elem < num_rows * kNLocal; elem += stride) {
    const uint32_t row = elem / kNLocal;
    BF16Vec vec[kWorld];
    BF16Vec own;
    own.load(params.partial + row * kHidden + rank * kNLocal + elem % kNLocal, 0);
    bool pending;
    // Spin until all other ranks' partials arrive.
    do {
      pending = false;
#pragma unroll
      for (uint32_t i = 0; i < kWorld; ++i) {
        if (i != rank) {
          device::ptx::ld_relaxed_16B(vec[i], mine + partial_off + (i * num_rows * kNLocal + elem) * sizeof(bf16_t), 0);
          pending |= muse_ag_norm::vector_pending(*reinterpret_cast<const uint4*>(&vec[i]));
        }
      }
    } while (pending);
    device::AlignedVector<uint32_t, 4> zero;
    zero.fill(0);
#pragma unroll
    for (uint32_t i = 0; i < kWorld; ++i) {
      if (i == rank) {
        vec[i] = own;
      } else {
        zero.store(mine + partial_off + (i * num_rows * kNLocal + elem) * sizeof(bf16_t));
      }
    }
    const BF16Vec sum = device::reduce_vec(vec);
    uint4 raw = *reinterpret_cast<const uint4*>(&sum);
    mark_arrived(raw);
    const uint32_t byte_off = half_off + (rank * num_rows * kNLocal + elem) * sizeof(bf16_t);
    if constexpr (kMulticast) {
      device::ptx::st_multimem_16B(raw, params.ws_mc + byte_off, 0);
    } else {
#pragma unroll
      for (uint32_t i = 0; i < kWorld; ++i) {
        device::ptx::st_relaxed_16B(raw, params.ws[i] + byte_off, 0);
      }
    }
  }
}

}  // namespace muse_ar_norm

// Persistent blocks own rows bx, bx + grid, ...: reduce_and_publish, then the norm chain.
template <
    int64_t kHidden,
    uint32_t kWorld,
    int kNumThreads,
    bool kUsePDL,
    bool kPrefetchWeights,
    bool kPostNormIsInputScale,
    bool kPostWeight,
    bool kGate,
    bool kHasRouter,
    bool kMulticast>
__global__ void __launch_bounds__(kNumThreads)
    muse_spark_all_reduce_norm_residual_kernel(const __grid_constant__ muse_ar_norm::Params<kWorld> params) {
  using namespace device;
  using namespace device::norm_residual;
  constexpr int kPacks = kHidden / (kNumThreads * kVec);
  constexpr int kNumWarps = kNumThreads / kWarpThreads;
  constexpr int kPreSlots = kPrefetchWeights ? kPacks : 1;
  constexpr uint32_t kNLocal = static_cast<uint32_t>(kHidden) / kWorld;
  static_assert(kHidden % (kNumThreads * kVec) == 0);
  static_assert(kNLocal % kVec == 0, "a vector must never cross a rank block");
  using BF16Vec = AlignedVector<bf16x2_t, kPairs>;
  using F32Vec = AlignedVector<fp32x2_t, kFPairs>;
  const auto& norm = params.norm;
  const auto post_weight = static_cast<const bf16_t*>(norm.post_weight);
  const auto pre_weight = static_cast<const bf16_t*>(norm.pre_weight);
  const auto alpha_ptr = static_cast<const fp32_t*>(norm.alpha);
  const auto beta_ptr = static_cast<const fp32_t*>(norm.beta);
  __shared__ float smem[kNumWarps == 1 ? 1 : 2 * kNumWarps];
  const bool channel_wise = kGate && norm.gate_channel_wise;
  const bool has_pre_weight = norm.has_pre_weight;
  // PDL: wait for upstream writes; dependents may launch after publish.
  PDLWaitPrimary<kUsePDL>();
  // Reads this block's phase and advances the counters no grid block owns.
  const uint32_t phase = params.counter[blockIdx.x].get() & 1;
  if (blockIdx.x == 0) {
    for (uint32_t i = gridDim.x + threadIdx.x; i < params.num_counters; i += kNumThreads) {
      params.counter[i].set(phase ^ 1);
    }
  }
  const uint32_t half_off = phase * params.half_bytes;
  muse_ar_norm::reduce_and_publish<static_cast<uint32_t>(kHidden), kWorld, kNumThreads, kMulticast>(params, half_off);
  PDLTriggerSecondary<kUsePDL>();
  const auto gathered = reinterpret_cast<bf16_t*>(params.ws[params.rank] + half_off);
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
    uint4 receive_cache[2];
    // Load inputs and the reduced row (spins until published); post-norm sum.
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
      const uint4 raw = muse_ag_norm::receive_pack<kPacks, kNumThreads, kNLocal>(
          gathered, params.num_rows, row, idx * kVec, p, receive_cache);
      const auto& branch_v = *reinterpret_cast<const BF16Vec*>(&raw);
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
    // Post-norm, bf16 round, (gated) residual -> new_stream; pre-norm sum.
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
        vals[p][q] = new_s;
        pre_sum_sq = fmaf(new_s.x, new_s.x, pre_sum_sq);
        pre_sum_sq = fmaf(new_s.y, new_s.y, pre_sum_sq);
      }
#pragma unroll
      for (int j = 0; j < kFParts; ++j)
        new_stream_v[j].store(new_stream, idx * kFParts + j);
    }
    pre_sum_sq = cta::reduce_sum<kNumThreads>(pre_sum_sq, kNumWarps == 1 ? smem : smem + kNumWarps);
    // Pre-norm (optional weight) -> bf16 output; router_out keeps FP32.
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
        out_v[q] = cast<bf16x2_t>(v);
        if constexpr (kHasRouter) router_v[q / kFPairs][q % kFPairs] = v;
      }
      out_v.store(out, idx);
      if constexpr (kHasRouter) {
#pragma unroll
        for (int j = 0; j < kFParts; ++j)
          router_v[j].store(router, idx * kFParts + j);
      }
    }
  }
  // Every slot this block consumed is reset; publish the next phase.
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
    bool kHasPostWeight,
    bool kHasGate,
    bool kMulticast,
    bool kHasRouter>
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
    RuntimeCheck(router_out.has_value() == kHasRouter, "router_out presence must match the kHasRouter instantiation");
    if constexpr (kHasRouter) {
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
    RuntimeCheck(!kMulticast || push.mc_workspace != nullptr, "requires a multicast-capable push plane");
    // The sums and the partials each take M * H bf16 of a phase half.
    RuntimeCheck(
        int64_t(num_rows) * kHidden * 4 <= int64_t(push.slot_bytes) * kWorld, "rows exceed the push workspace");
    RuntimeCheck(reinterpret_cast<intptr_t>(partial.data_ptr()) % 16 == 0, "partial must be 16B aligned");
    const uint32_t grid = std::min<uint32_t>(num_rows, push.num_blocks);
    auto params = muse_ar_norm::Params<kWorld>{
        .ws = {},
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
    for (uint32_t i = 0; i < kWorld; ++i) {
      params.ws[i] = push.workspaces[i];
    }
    LaunchKernel(grid, kNumThreads, device_.unwrap())
        .config({.use_pdl = kUsePDL})(
            muse_spark_all_reduce_norm_residual_kernel<
                kHidden,
                kWorld,
                kNumThreads,
                kUsePDL,
                kPrefetchWeights,
                kPostNormIsInputScale,
                kHasPostWeight,
                kHasGate,
                kHasRouter,
                kMulticast>,
            params);
  }
};

}  // namespace sglang
