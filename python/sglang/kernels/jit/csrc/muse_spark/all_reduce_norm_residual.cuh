// Fused 1-shot multicast push all-reduce + post-norm + gated residual + pre-norm
// for MuseSpark1xDecoderLayer's post-attention boundary on SM90/SM100.
#pragma once

#include <sgl_kernel/distributed/communicator.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include "norm_residual.cuh"
#include <algorithm>
#include <cstdint>

namespace sglang {

namespace muse_ar_norm {

using device::distributed::Counter;
inline constexpr uint32_t kVec = 8;  // 8 bf16 per 16B

struct Params {
  uint8_t* ws_local;
  uint8_t* ws_mc;
  Counter* counter;
  uint32_t num_counters;
  uint32_t slot_bytes;
  uint32_t half_bytes;
  uint32_t rank;
  uint32_t num_rows;
  const bf16_t* partial;  // [M, H]
  NormResidualParams norm;
};

SGL_DEVICE fp32x2_t mul_pair(fp32x2_t a, fp32x2_t b) {
  return {a.x * b.x, a.y * b.y};
}

SGL_DEVICE bool vector_pending(uint4 raw) {
  return (raw.x & 0xffffu) == 0 || (raw.x >> 16) == 0 ||
         (raw.y & 0xffffu) == 0 || (raw.y >> 16) == 0 ||
         (raw.z & 0xffffu) == 0 || (raw.z >> 16) == 0 ||
         (raw.w & 0xffffu) == 0 || (raw.w >> 16) == 0;
}

template <int kNumThreads>
SGL_DEVICE uint32_t begin_phase(const Params& params) {
  const uint32_t phase = params.counter[blockIdx.x].get() & 1u;
  if (blockIdx.x == 0) {
    for (uint32_t i = gridDim.x + threadIdx.x; i < params.num_counters;
         i += kNumThreads) {
      params.counter[i].set(phase ^ 1u);
    }
  }
  return phase;
}

template <uint32_t kHidden, int kNumThreads>
SGL_DEVICE void push_partial(const Params& params, uint32_t half_off) {
  const uint32_t total_elems = params.num_rows * kHidden;
  const uint32_t worker = blockIdx.x * kNumThreads + threadIdx.x;
  const uint32_t stride = gridDim.x * kNumThreads * kVec;
  const uint32_t rank_base = half_off + params.rank * params.slot_bytes;
  for (uint32_t elem = worker * kVec; elem < total_elems; elem += stride) {
    uint4 raw = *reinterpret_cast<const uint4*>(params.partial + elem);
    uint32_t* w = reinterpret_cast<uint32_t*>(&raw);
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      if ((w[j] & 0xffffu) == 0) w[j] |= 0x8000u;
      if ((w[j] >> 16) == 0) w[j] |= 0x80000000u;
    }
    device::ptx::st_multimem_16B(
        raw, params.ws_mc + rank_base + elem * sizeof(bf16_t), 0);
  }
}

template <uint32_t kHidden, uint32_t kWorld>
SGL_DEVICE device::AlignedVector<bf16x2_t, device::norm_residual::kPairs>
poll_and_reduce(
    const Params& params, uint32_t half_off, uint32_t row, uint32_t col) {
  using namespace device;
  using BF16Vec = AlignedVector<bf16x2_t, norm_residual::kPairs>;
  if constexpr (kWorld == 1) {
    BF16Vec v;
    v.load(params.partial + static_cast<size_t>(row) * kHidden + col, 0);
    return v;
  } else {
    const uint32_t elem_bytes = (row * kHidden + col) * sizeof(bf16_t);
    uint4 raws[kWorld];
    bool pending;
    do {
      pending = false;
#pragma unroll
      for (uint32_t p = 0; p < kWorld; ++p) {
        const uint8_t* src =
            params.ws_local + half_off + p * params.slot_bytes + elem_bytes;
        ptx::ld_relaxed_16B(raws[p], src, 0);
        pending |= vector_pending(raws[p]);
      }
    } while (pending);

    AlignedVector<uint32_t, 4> zero;
    zero.fill(0);
    fp32x2_t acc[norm_residual::kPairs];
#pragma unroll
    for (int q = 0; q < norm_residual::kPairs; ++q) acc[q] = {0.f, 0.f};

#pragma unroll
    for (uint32_t p = 0; p < kWorld; ++p) {
      const auto& pv = *reinterpret_cast<const BF16Vec*>(&raws[p]);
#pragma unroll
      for (int q = 0; q < norm_residual::kPairs; ++q) {
        const auto fv = cast<fp32x2_t>(pv[q]);
        acc[q].x += fv.x;
        acc[q].y += fv.y;
      }
      uint8_t* src =
          params.ws_local + half_off + p * params.slot_bytes + elem_bytes;
      zero.store(src);
    }

    BF16Vec out_v;
#pragma unroll
    for (int q = 0; q < norm_residual::kPairs; ++q) {
      out_v[q] = cast<bf16x2_t>(acc[q]);
    }
    return out_v;
  }
}

}  // namespace muse_ar_norm

template <
    int64_t kHidden,
    uint32_t kWorld,
    int kNumThreads,
    bool kUsePDL,
    bool kPrefetchWeights,
    bool kPostNormIsInputScale,
    bool kPostWeight,
    bool kGate>
__global__ void __launch_bounds__(kNumThreads)
    muse_spark_all_reduce_norm_residual_row_kernel(
        const __grid_constant__ muse_ar_norm::Params params) {
  using namespace device;
  using namespace device::norm_residual;

  constexpr int kPacks = kHidden / (kNumThreads * muse_ar_norm::kVec);
  constexpr int kNumWarps = kNumThreads / kWarpThreads;
  constexpr int kPreSlots = kPrefetchWeights ? kPacks : 1;
  static_assert(kHidden % (kNumThreads * muse_ar_norm::kVec) == 0);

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
  const bool pre_bf16 = norm.pre_norm_bf16;

  PDLWaitPrimary<kUsePDL>();
  uint32_t phase = 0, half_off = 0;
  if constexpr (kWorld > 1) {
    phase = muse_ar_norm::begin_phase<kNumThreads>(params);
    half_off = phase * params.half_bytes;
    muse_ar_norm::push_partial<static_cast<uint32_t>(kHidden), kNumThreads>(
        params, half_off);
  }
  PDLTriggerSecondary<kUsePDL>();

  for (uint32_t row = blockIdx.x; row < params.num_rows; row += gridDim.x) {
    const int64_t base = static_cast<int64_t>(row) * kHidden;
    const auto stream = static_cast<const fp32_t*>(norm.stream) + base;
    const auto out = static_cast<bf16_t*>(norm.output) + base;
    const auto new_stream = static_cast<fp32_t*>(norm.new_stream) + base;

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
      const BF16Vec branch_v =
          muse_ar_norm::poll_and_reduce<static_cast<uint32_t>(kHidden), kWorld>(
              params, half_off, row, idx * muse_ar_norm::kVec);
#pragma unroll
      for (int q = 0; q < kPairs; ++q) {
        auto v = cast<fp32x2_t>(branch_v[q]);
        if constexpr (kPostNormIsInputScale && kPostWeight) {
          v = muse_ar_norm::mul_pair(v, post_w[p][q]);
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
        normed_b = muse_ar_norm::mul_pair(normed_b, {post_rstd, post_rstd});
        if constexpr (!kPostNormIsInputScale && kPostWeight) {
          normed_b = muse_ar_norm::mul_pair(normed_b, post_w[p][q]);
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

    pre_sum_sq = cta::reduce_sum<kNumThreads>(
        pre_sum_sq, kNumWarps == 1 ? smem : smem + kNumWarps);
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
#pragma unroll
      for (int q = 0; q < kPairs; ++q) {
        fp32x2_t v = vals[p][q];
        v = muse_ar_norm::mul_pair(v, {pre_rstd, pre_rstd});
        if (has_pre_weight) {
          const auto wf = cast<fp32x2_t>(weight_v[q]);
          v = muse_ar_norm::mul_pair(v, wf);
        }
        if (pre_bf16) v = round_bf16(v);
        out_v[q] = cast<bf16x2_t>(v);
      }
      out_v.store(out, idx);
    }
  }

  if constexpr (kWorld > 1) {
    __syncthreads();
    if (threadIdx.x == 0) params.counter[blockIdx.x].set(phase ^ 1u);
  }
}

using host::distributed::CommunicatorRef;

template <
    int64_t kHidden,
    uint32_t kWorld,
    int kNumThreads,
    bool kUsePDL,
    bool kPostNormIsInputScale,
    bool kPrefetchWeights,
    bool kHasPostWeight,
    bool kHasGate>
struct MuseSparkAllReduceNormResidual {
  static void run(
      tvm::ffi::Optional<CommunicatorRef> ref,
      const tvm::ffi::TensorView partial,
      const tvm::ffi::TensorView stream,
      const tvm::ffi::TensorView output,
      const tvm::ffi::TensorView new_stream,
      const tvm::ffi::Optional<tvm::ffi::TensorView> post_weight,
      const tvm::ffi::Optional<tvm::ffi::TensorView> pre_weight,
      const tvm::ffi::Optional<tvm::ffi::TensorView> alpha,
      const tvm::ffi::Optional<tvm::ffi::TensorView> beta,
      double post_eps,
      double pre_eps) {
    using namespace host;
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
    if (post_weight.has_value()) {
      TensorMatcher({H}).with_dtype<bf16_t>().with_device(device_).verify(post_weight.value());
    }
    if (pre_weight.has_value()) {
      TensorMatcher({H}).with_dtype<bf16_t>().with_device(device_).verify(pre_weight.value());
    }
    const bool gate = alpha.has_value();
    RuntimeCheck(gate == beta.has_value());
    RuntimeCheck(post_weight.has_value() == kHasPostWeight);
    RuntimeCheck(gate == kHasGate);
    bool gate_channel_wise = false;
    if (gate) {
      TensorMatcher({G}).with_dtype<fp32_t>().with_device(device_).verify(alpha.value());
      TensorMatcher({G}).with_dtype<fp32_t>().with_device(device_).verify(beta.value());
      const auto n = G.unwrap();
      RuntimeCheck(n == 1 || n == kHidden);
      gate_channel_wise = (n == kHidden);
    }

    const auto num_rows = static_cast<uint32_t>(M.unwrap());
    if (num_rows == 0) return;

    muse_ar_norm::Params params{};
    params.num_rows = num_rows;
    params.partial = static_cast<const bf16_t*>(partial.data_ptr());
    params.norm = NormResidualParams{
        .branch = nullptr,
        .stream = stream.data_ptr(),
        .output = output.data_ptr(),
        .new_stream = new_stream.data_ptr(),
        .router_out = nullptr,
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
    };

    uint32_t grid = num_rows;
    if constexpr (kWorld > 1) {
      RuntimeCheck(ref.has_value());
      const auto& push = ref.value().get()->get_push_obj();
      RuntimeCheck(push.world_size == kWorld);
      RuntimeCheck(push.mc_workspace != nullptr);
      RuntimeCheck(int64_t(num_rows) * kHidden * 2 <= int64_t(push.slot_bytes));
      params.ws_local = push.workspaces[push.rank];
      params.ws_mc = push.mc_workspace;
      params.counter = push.counter;
      params.num_counters = push.num_blocks;
      params.slot_bytes = static_cast<uint32_t>(push.slot_bytes);
      params.half_bytes =
          static_cast<uint32_t>(push.slot_bytes * push.world_size);
      params.rank = push.rank;
      grid = std::min<uint32_t>(num_rows, push.num_blocks);
    }

    LaunchKernel(grid, kNumThreads, device_.unwrap())
        .config({.use_pdl = kUsePDL})(
            muse_spark_all_reduce_norm_residual_row_kernel<
                kHidden,
                kWorld,
                kNumThreads,
                kUsePDL,
                kPrefetchWeights,
                kPostNormIsInputScale,
                kHasPostWeight,
                kHasGate>,
            params);
  }
};

}  // namespace sglang
