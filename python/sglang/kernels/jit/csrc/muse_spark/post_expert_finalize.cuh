/**
 * \brief Post-expert RMS norm and weighted sum over each token's live routes.
 *
 * x:      [M, K, H] bf16, the experts' output per route slot; inactive slots are
 *         undefined and never read.
 * weight: [H] bf16, the post-expert norm weight.
 * scores: [M, K] fp32, the routing scores.
 * ids:    [M, K] int32, each slot's local expert id, negative when inactive.
 * out:    [M, H] bf16, the sum over live slots k of norm(x[k]) * scores[k].
 *
 * The arithmetic of the Triton `_post_expert_norm_weighted_sum_kernel`: an FP32
 * sum of squares and one rsqrt per route, FP32 accumulation over the routes in
 * slot order, one rounding to bf16; only the order of a row's sum of squares
 * differs. That kernel walks the slots one at a time, so a token pays a memory
 * round trip per live route. Here the CTA keeps the rows in registers as loaded
 * and requests every live route's row before the first reduction.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

struct PostExpertFinalizeParams {
  const void* __restrict__ x;
  const void* __restrict__ weight;
  const void* __restrict__ scores;
  const void* __restrict__ ids;
  void* __restrict__ out;
  float eps;
  int wait_rounds;  // 1
  const uint64_t* dst;  // send mode: the ranks' buffers
  int shard, rank, world;  // world 0: no send
};

template <int64_t kHidden, int kTopK, int kNumThreads, bool kWeightFirst, bool kUsePDL>
__global__ void __launch_bounds__(kNumThreads)
    muse_spark_post_expert_finalize_kernel(const __grid_constant__ PostExpertFinalizeParams params) {
  using namespace device;

  constexpr int kVec = 8;  // one 16-byte access
  constexpr int kPairs = kVec / 2;
  constexpr int kPacks = kHidden / (kNumThreads * kVec);
  static_assert(kHidden % (kNumThreads * kVec) == 0 && kNumThreads % kWarpThreads == 0);
  using BF16Vec = AlignedVector<bf16x2_t, kPairs>;

  int64_t token = blockIdx.x;
  // Send mode: CTAs take the ranks' row shares in turn, so that every link carries sums at once.
  if (params.world) token = token % params.world * params.shard + token / params.world;
  const auto x = (const bf16_t*)(params.x) + token * kTopK * kHidden;
  const auto ids = (const int32_t*)(params.ids) + token * kTopK;
  const auto scores = (const float*)(params.scores) + token * kTopK;
  const auto weight = (const bf16_t*)(params.weight);
  auto out = (bf16_t*)(params.out) + token * kHidden;

  // Warp sums per route: cta::reduce_sum returns without a trailing __syncthreads().
  __shared__ float warp_sums[kTopK][kNumThreads / kWarpThreads];

  // The weight does not depend on the previous kernel: with PDL, request it ahead of the wait.
  BF16Vec weight_v[kPacks];
  if constexpr (kUsePDL) {
#pragma unroll
    for (int p = 0; p < kPacks; ++p)
      weight_v[p].load(weight, threadIdx.x + p * kNumThreads);
  }

  // The one-round loop is meant to keep the compiler from placing the wait ahead of those loads.
#pragma unroll 1
  for (int i = 0; i < params.wait_rounds; ++i) {
    PDLWaitPrimary<kUsePDL>();
  }
  PDLTriggerSecondary<kUsePDL>();
  int32_t id[kTopK];
  float score[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    id[k] = ids[k];
    score[k] = scores[k];
  }
  if (params.world) {
    // A row with a route here goes to its owner's buffer (dst: the ranks', mapped here), in
    // whole 128-byte lines per warp. The owner reads it behind the barrier of the masked
    // exchange, which every rank's stream launches (without PDL) after this kernel completes.
    bool live = false;
#pragma unroll
    for (int k = 0; k < kTopK; ++k)
      live |= id[k] >= 0;
    if (!live) return;
    out = (bf16_t*)(params.dst[token / params.shard]) +
          ((int64_t)(params.rank) * params.shard + token % params.shard) * kHidden;
  }
  if constexpr (!kUsePDL) {
#pragma unroll
    for (int p = 0; p < kPacks; ++p)
      weight_v[p].load(weight, threadIdx.x + p * kNumThreads);
  }

  BF16Vec x_v[kTopK][kPacks];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    if (id[k] >= 0) {
#pragma unroll
      for (int p = 0; p < kPacks; ++p)
        x_v[k][p].load(x + k * kHidden, threadIdx.x + p * kNumThreads);
    }
  }

  fp32x2_t acc[kPacks][kPairs];
#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
#pragma unroll
    for (int q = 0; q < kPairs; ++q)
      acc[p][q] = fp32x2_t{0.0f, 0.0f};
  }

#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    if (id[k] < 0) continue;
    fp32x2_t y[kPacks][kPairs];
    float sum_sq = 0.0f;
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
#pragma unroll
      for (int q = 0; q < kPairs; ++q) {
        auto v = cast<fp32x2_t>(x_v[k][p][q]);
        if constexpr (kWeightFirst) {
          const auto w = cast<fp32x2_t>(weight_v[p][q]);
          v = fp32x2_t{v.x * w.x, v.y * w.y};
        }
        y[p][q] = v;
        sum_sq = fmaf(v.x, v.x, sum_sq);
        sum_sq = fmaf(v.y, v.y, sum_sq);
      }
    }
    sum_sq = cta::reduce_sum<kNumThreads>(sum_sq, warp_sums[k]);
    const float rstd = math::rsqrt(sum_sq / float(kHidden) + params.eps);
    const float s = score[k];
#pragma unroll
    for (int p = 0; p < kPacks; ++p) {
#pragma unroll
      for (int q = 0; q < kPairs; ++q) {
        auto v = fp32x2_t{y[p][q].x * rstd, y[p][q].y * rstd};
        if constexpr (!kWeightFirst) {
          const auto w = cast<fp32x2_t>(weight_v[p][q]);
          v = fp32x2_t{v.x * w.x, v.y * w.y};
        }
        acc[p][q].x += v.x * s;
        acc[p][q].y += v.y * s;
      }
    }
  }

#pragma unroll
  for (int p = 0; p < kPacks; ++p) {
    BF16Vec out_v;
#pragma unroll
    for (int q = 0; q < kPairs; ++q)
      out_v[q] = cast<bf16x2_t>(acc[p][q]);
    out_v.store(out, threadIdx.x + p * kNumThreads);
  }
}

template <int64_t kHidden, int kTopK, int kNumThreads, bool kWeightFirst, bool kUsePDL>
struct MuseSparkPostExpertFinalize {
  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView ids,
      const tvm::ffi::TensorView out,
      double eps,
      const tvm::ffi::TensorView dst,
      int64_t rank) {
    using namespace host;

    auto M = SymbolicSize{"num_tokens"};
    auto K = SymbolicSize{"top_k"};
    auto H = SymbolicSize{"hidden_size"};
    auto device_ = SymbolicDevice{};
    K.set_value(kTopK);
    H.set_value(kHidden);
    device_.set_options<kDLCUDA>();

    TensorMatcher({M, K, H}).with_dtype<bf16_t>().with_device(device_).verify(x);
    TensorMatcher({H}).with_dtype<bf16_t>().with_device(device_).verify(weight);
    TensorMatcher({M, K}).with_dtype<float>().with_device(device_).verify(scores);
    TensorMatcher({M, K}).with_dtype<int32_t>().with_device(device_).verify(ids);
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(out);

    const auto num_tokens = int(M.unwrap());
    if (num_tokens == 0) return;
    const auto world = rank < 0 ? 0 : int(dst.size(0));
    if (world) {
      auto W = SymbolicSize{"world"};
      TensorMatcher({W}).with_dtype<uint64_t>().with_device(device_).verify(dst);
      RuntimeCheck(num_tokens % world == 0);
    }

    const auto params = PostExpertFinalizeParams{
        .x = x.data_ptr(),
        .weight = weight.data_ptr(),
        .scores = scores.data_ptr(),
        .ids = ids.data_ptr(),
        .out = out.data_ptr(),
        .eps = float(eps),
        .wait_rounds = 1,
        .dst = (const uint64_t*)(dst.data_ptr()),
        .shard = world ? num_tokens / world : 0,
        .rank = int(rank),
        .world = world,
    };
    LaunchKernel(num_tokens, kNumThreads, device_.unwrap())
        .config({.use_pdl = kUsePDL})(
            muse_spark_post_expert_finalize_kernel<kHidden, kTopK, kNumThreads, kWeightFirst, kUsePDL>, params);
  }
};

}  // namespace sglang
