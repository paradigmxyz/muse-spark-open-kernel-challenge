/**
 * \brief Fused post-expert RMSNorm + top-k weighted sum for routed MoE layers.
 *
 * Replaces the serial 1-CTA-per-token loop over topk=8 in
 * ``muse_spark_post_expert_finalize_triton.py`` with an 8-warp parallel-slot
 * kernel (256 threads = 8 warps, 2 CTAs/SM):
 *  - 0 live local slots: immediate 16B vectorized zero store + PDL trigger.
 *  - 1 live local slot: all 8 warps cooperatively normalize and scale that slot
 *    in registers without staging rows through shared memory.
 *  - >=2 live local slots: live warps load & RMS-normalize their slots in
 *    parallel via warp reductions, then combine active slots in ascending
 *    slot order k = 0..7 to preserve exact FP32 summation parity.
 */

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cstdint>

namespace sglang {

namespace muse_spark {

struct PostExpertFinalizeParams {
  const void* __restrict__ expert_output;  // [T, K, H] bf16
  const void* __restrict__ norm_weight;    // [H] bf16
  const float* __restrict__ topk_scores;   // [T, K] fp32
  const int32_t* __restrict__ slot_ids;    // [T, K] int32, nullptr when all live
  void* __restrict__ output;               // [T, H] bf16
  float eps;
  int num_tokens;
};

template <int kHidden, int kTopK, bool kWeightFirst, bool kUsePDL>
__global__ void __launch_bounds__(256, 2)
    post_expert_finalize_kernel(const PostExpertFinalizeParams __grid_constant__ params) {
  using namespace device;

  constexpr int kThreads = 256;
  constexpr int kNumWarps = kThreads / kWarpThreads;
  constexpr int kVec = 8;
  constexpr int kPairs = kVec / 2;
  constexpr int kRowVecs = kHidden / kVec;
  constexpr int kCtaPacks = kRowVecs / kThreads;
  constexpr int kWarpPacks = kRowVecs / kWarpThreads;
  constexpr int kTileFloats = 1024;
  constexpr int kNumTiles = kHidden / kTileFloats;
  constexpr int kTileWarpPacks = kWarpPacks / kNumTiles;
  constexpr int kTileVecs = kTileFloats / kVec;

  static_assert(kTopK == kNumWarps, "8-warp slot kernel expects kTopK == 8");
  static_assert(kHidden >= 2048 && kHidden % 2048 == 0, "kHidden must be a multiple of 2048");

  using BF16Vec = AlignedVector<bf16x2_t, kPairs>;
  using ZeroVec = AlignedVector<uint32_t, 4>;

  const int tok = static_cast<int>(blockIdx.x);
  if (tok >= params.num_tokens) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid / kWarpThreads;
  const int lane = tid % kWarpThreads;

  __shared__ float smem_slots[kTopK][kTileFloats];
  __shared__ float s_scores[kTopK];
  __shared__ uint32_t s_live_mask;

  PDLWaitPrimary<kUsePDL>();

  if (warp_id == 0) {
    bool is_live = false;
    if (lane < kTopK) {
      const int64_t idx = static_cast<int64_t>(tok) * kTopK + lane;
      is_live = (params.slot_ids == nullptr) || (params.slot_ids[idx] >= 0);
      s_scores[lane] = is_live ? params.topk_scores[idx] : 0.0f;
    }
    const uint32_t mask = __ballot_sync(0xffffffffu, is_live);
    if (lane == 0) {
      s_live_mask = mask;
    }
  }
  __syncthreads();

  const uint32_t live_mask = s_live_mask;
  auto* out_row = static_cast<bf16_t*>(params.output) + static_cast<int64_t>(tok) * kHidden;

  // Fast path 0: no local expert routed on this rank (~34.4% under EP8).
  if (live_mask == 0u) {
    ZeroVec zero;
    zero.fill(0u);
    auto* out_u32 = reinterpret_cast<uint32_t*>(out_row);
#pragma unroll
    for (int p = 0; p < kCtaPacks; ++p) {
      zero.store(out_u32, p * kThreads + tid);
    }
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const auto* weight_ptr = static_cast<const bf16_t*>(params.norm_weight);
  const auto* x_base =
      static_cast<const bf16_t*>(params.expert_output) + static_cast<int64_t>(tok) * kTopK * kHidden;
  const int num_live = __popc(live_mask);

  // Fast path 1: single local expert (~39.3% under EP8) -- all 256 threads cooperate.
  if (num_live == 1) {
    const int k_only = __ffs(live_mask) - 1;
    const float score = s_scores[k_only];
    const auto* slot_x = x_base + static_cast<int64_t>(k_only) * kHidden;

    fp32x2_t vals[kCtaPacks][kPairs];
    fp32x2_t w_reg[kCtaPacks][kPairs];
    float sum_sq = 0.0f;

#pragma unroll
    for (int p = 0; p < kCtaPacks; ++p) {
      const int v_idx = p * kThreads + tid;
      BF16Vec xv, wv;
      xv.load(slot_x, v_idx);
      wv.load(weight_ptr, v_idx);
#pragma unroll
      for (int q = 0; q < kPairs; ++q) {
        fp32x2_t x = cast<fp32x2_t>(xv[q]);
        fp32x2_t w = cast<fp32x2_t>(wv[q]);
        w_reg[p][q] = w;
        if constexpr (kWeightFirst) {
          x.x *= w.x;
          x.y *= w.y;
        }
        vals[p][q] = x;
        sum_sq = fmaf(x.x, x.x, sum_sq);
        sum_sq = fmaf(x.y, x.y, sum_sq);
      }
    }

    sum_sq = cta::reduce_sum<kThreads>(sum_sq, smem_slots[0]);
    const float rstd = math::rsqrt(sum_sq * (1.0f / static_cast<float>(kHidden)) + params.eps);

#pragma unroll
    for (int p = 0; p < kCtaPacks; ++p) {
      const int v_idx = p * kThreads + tid;
      BF16Vec out_v;
#pragma unroll
      for (int q = 0; q < kPairs; ++q) {
        fp32x2_t y = vals[p][q];
        if constexpr (kWeightFirst) {
          y.x = (y.x * rstd) * score;
          y.y = (y.y * rstd) * score;
        } else {
          y.x = (y.x * rstd * w_reg[p][q].x) * score;
          y.y = (y.y * rstd * w_reg[p][q].y) * score;
        }
        out_v[q] = cast<bf16x2_t>(y);
      }
      out_v.store(out_row, v_idx);
    }
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  // General path (>=2 live local experts): 1 warp per slot in parallel.
  const bool warp_live = ((live_mask >> warp_id) & 1u) != 0u;
  const float warp_score = s_scores[warp_id];
  BF16Vec x_vecs[kWarpPacks];
  float rstd = 0.0f;

  if (warp_live) {
    const auto* slot_x = x_base + static_cast<int64_t>(warp_id) * kHidden;
    float sum_sq = 0.0f;
#pragma unroll
    for (int p = 0; p < kWarpPacks; ++p) {
      const int v_idx = p * kWarpThreads + lane;
      x_vecs[p].load(slot_x, v_idx);
      BF16Vec wv;
      if constexpr (kWeightFirst) {
        wv.load(weight_ptr, v_idx);
      }
#pragma unroll
      for (int q = 0; q < kPairs; ++q) {
        fp32x2_t y = cast<fp32x2_t>(x_vecs[p][q]);
        if constexpr (kWeightFirst) {
          const fp32x2_t w = cast<fp32x2_t>(wv[q]);
          y.x *= w.x;
          y.y *= w.y;
        }
        sum_sq = fmaf(y.x, y.x, sum_sq);
        sum_sq = fmaf(y.y, y.y, sum_sq);
      }
    }
    sum_sq = warp::reduce_sum(sum_sq);
    rstd = math::rsqrt(sum_sq * (1.0f / static_cast<float>(kHidden)) + params.eps);
  }

#pragma unroll
  for (int tile = 0; tile < kNumTiles; ++tile) {
    if (warp_live) {
#pragma unroll
      for (int lp = 0; lp < kTileWarpPacks; ++lp) {
        const int p = tile * kTileWarpPacks + lp;
        const int v_idx = p * kWarpThreads + lane;
        const int t_col = (lp * kWarpThreads + lane) * kVec;
        BF16Vec wv;
        wv.load(weight_ptr, v_idx);
#pragma unroll
        for (int q = 0; q < kPairs; ++q) {
          fp32x2_t y = cast<fp32x2_t>(x_vecs[p][q]);
          const fp32x2_t w = cast<fp32x2_t>(wv[q]);
          if constexpr (kWeightFirst) {
            y.x = ((y.x * w.x) * rstd) * warp_score;
            y.y = ((y.y * w.y) * rstd) * warp_score;
          } else {
            y.x = (y.x * rstd * w.x) * warp_score;
            y.y = (y.y * rstd * w.y) * warp_score;
          }
          smem_slots[warp_id][t_col + 2 * q] = y.x;
          smem_slots[warp_id][t_col + 2 * q + 1] = y.y;
        }
      }
    }
    __syncthreads();

    if (tid < kTileVecs) {
      const int t_col = tid * kVec;
      fp32x2_t acc[kPairs];
#pragma unroll
      for (int q = 0; q < kPairs; ++q) {
        acc[q] = fp32x2_t{0.0f, 0.0f};
      }
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        if ((live_mask >> k) & 1u) {
#pragma unroll
          for (int q = 0; q < kPairs; ++q) {
            acc[q].x += smem_slots[k][t_col + 2 * q];
            acc[q].y += smem_slots[k][t_col + 2 * q + 1];
          }
        }
      }
      BF16Vec out_v;
#pragma unroll
      for (int q = 0; q < kPairs; ++q) {
        out_v[q] = cast<bf16x2_t>(acc[q]);
      }
      out_v.store(out_row, tile * kTileVecs + tid);
    }
    if (tile + 1 < kNumTiles) {
      __syncthreads();
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

}  // namespace muse_spark

template <int kHidden, int kTopK, bool kWeightFirst, bool kUsePDL>
void fused_muse_spark_post_expert_finalize(
    tvm::ffi::TensorView expert_output,
    tvm::ffi::TensorView norm_weight,
    tvm::ffi::TensorView topk_scores,
    tvm::ffi::Optional<tvm::ffi::TensorView> slot_expert_ids,
    tvm::ffi::TensorView output,
    double eps) {
  using namespace host;

  SymbolicSize T{"num_tokens"};
  SymbolicSize K{"topk"};
  SymbolicSize H{"hidden_size"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();

  TensorMatcher({T, K, H}).with_dtype<bf16_t>().with_device(device_).verify(expert_output);
  TensorMatcher({H}).with_dtype<bf16_t>().with_device(device_).verify(norm_weight);
  TensorMatcher({T, K}).with_dtype<fp32_t>().with_device(device_).verify(topk_scores);
  TensorMatcher({T, H}).with_dtype<bf16_t>().with_device(device_).verify(output);

  const int num_tokens = static_cast<int>(T.unwrap());
  RuntimeCheck(static_cast<int>(K.unwrap()) == kTopK, "topk mismatch: expected ", kTopK);
  RuntimeCheck(static_cast<int>(H.unwrap()) == kHidden, "hidden_size mismatch: expected ", kHidden);

  const int32_t* slot_ids_ptr = nullptr;
  if (slot_expert_ids.has_value()) {
    const auto& ids = slot_expert_ids.value();
    TensorMatcher({T, K}).with_dtype<int32_t>().with_device(device_).verify(ids);
    slot_ids_ptr = static_cast<const int32_t*>(ids.data_ptr());
  }

  if (num_tokens == 0) return;

  muse_spark::PostExpertFinalizeParams params{
      .expert_output = expert_output.data_ptr(),
      .norm_weight = norm_weight.data_ptr(),
      .topk_scores = static_cast<const float*>(topk_scores.data_ptr()),
      .slot_ids = slot_ids_ptr,
      .output = output.data_ptr(),
      .eps = static_cast<float>(eps),
      .num_tokens = num_tokens,
  };

  const DLDevice device = device_.unwrap();
  const dim3 grid(static_cast<unsigned>(num_tokens));
  LaunchKernel(grid, 256, device, 0)
      .enable_pdl(kUsePDL)(
          muse_spark::post_expert_finalize_kernel<kHidden, kTopK, kWeightFirst, kUsePDL>,
          params);
}

}  // namespace sglang
