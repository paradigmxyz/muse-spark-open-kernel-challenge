// Fused MuseSpark MoE routing: sigmoid -> bias -> top-k -> renormalize.
//
// Drop-in replacement for the Triton `fused_muse_spark_routing_kernel_topk8`
// (python/sglang/kernels/ops/moe/muse_spark_routing.py). One warp
// owns one token row. Each lane holds kExpertsPerLane contiguous experts as
// order-preserving u32 keys and sorts them once; every top-k round then only
// reduces the 32 lane heads with integer redux (max key, then the lowest lane
// holding it) and pops the winner. Adapted from the MuseSpark mode of
// `moe_route_warp` (#47641).
//
// Bit-exact with the Triton kernel (same expert ids, same fp32 weights): the
// float helpers below reproduce the PTX Triton emits for `tl.sigmoid` and `/`,
// the weights are summed in selection order with `route_scale / (sum + eps)`
// applied once, and exact ties go to the lowest expert id (tl.argmax). Only NaN
// handling differs: a NaN key ranks last.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/algorithm.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cstdint>

namespace sglang {

namespace muse_spark {

// fp32(log2(e)) == 0x3FB8AA3B, the constant Triton folds into tl.exp.
inline constexpr float kLog2e = 1.4426950408889634f;

SGL_DEVICE float ex2_approx(float x) {
  float r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// Triton lowers `a / b` on fp32 to div.full.f32, not the div.rn.f32 nvcc emits.
SGL_DEVICE float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

// triton/language/standard.py:50 -- `1 / (1 + exp(-x))`, lowered as
// sub.f32 / mul.f32 / ex2.approx.f32 / add.f32 / div.full.f32.
SGL_DEVICE float triton_sigmoid(float x) {
  return div_full(1.0f, ex2_approx((0.0f - x) * kLog2e) + 1.0f);
}

// Larger value -> larger key. NaN is floored and -0 canonicalized before.
SGL_DEVICE uint32_t order_key(float x) {
  const auto u = __float_as_uint(x);
  return u ^ (static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) | 0x80000000u);
}

// Below every real key (the smallest, -inf's, is 0x007fffff).
inline constexpr uint32_t kKeyTaken = 0;

// Lane row pitch in words: an odd number of 16 B units when L is a multiple of 8.
constexpr uint32_t smem_pitch(uint32_t L) {
  return L % 8 == 0 ? L + 4 : L;
}

struct RoutingParams {
  const float* __restrict__ gating_output;
  const float* __restrict__ bias;
  float* __restrict__ topk_weights;
  int32_t* __restrict__ topk_ids;
  int32_t* __restrict__ packed_topk_ids;             // nullptr => not requested
  const int32_t* __restrict__ local_expert_mapping;  // nullptr => identity
  const int32_t* __restrict__ num_valid_tokens;      // nullptr => all rows real
  int num_tokens;
  int64_t stride_gm;
  int64_t stride_wm;
  int64_t stride_im;
  int64_t stride_pm;
  float router_output_multiplier;
  float route_scale;
  float division_eps;
};

/// \brief TRT-LLM packed routing slot: expert id in the high half, the bf16 bits
/// of the weight in the low half. Matches ``_pack_id_weight`` in the Triton op.
SGL_DEVICE int32_t pack_id_weight(int32_t expert_id, float weight) {
  const auto w = DTypeTrait<bf16_t>::from(weight);
  uint16_t bits;
  __builtin_memcpy(&bits, &w, sizeof(bits));
  return (expert_id << 16) | static_cast<int32_t>(bits);
}

template <int kTopK, int kExpertsPerLane, int kWarpsPerBlock, bool kUsePDL>
__global__ void routing_kernel(const RoutingParams __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t L = kExpertsPerLane;
  constexpr uint32_t K = kTopK;
  constexpr uint32_t M = L < K ? L : K;  // pops one lane can take
  constexpr uint32_t kPitch = smem_pitch(L);
  static_assert(L % 4 == 0 && L <= 16, "128-bit loads; the row must fit in registers");
  static_assert(K >= 1 && K <= kWarpThreads);

  __shared__ float s_score[kWarpsPerBlock][kWarpThreads * kPitch];  // unbiased sigmoid
  __shared__ uint32_t s_key[kWarpsPerBlock][kWarpThreads * kPitch];  // unsorted keys

  const uint32_t lane = threadIdx.x % kWarpThreads;
  const uint32_t warp_id = threadIdx.x / kWarpThreads;
  const int token = blockIdx.x * kWarpsPerBlock + static_cast<int>(warp_id);
  if (token >= params.num_tokens) return;

  // Read before the PDL wait: num_valid_tokens comes from an earlier kernel.
  if (params.num_valid_tokens != nullptr && token >= *params.num_valid_tokens) {
    if (lane < K) {
      params.topk_ids[token * params.stride_im + lane] = -1;
      // The Triton op emits the id sentinel with a zero weight half.
      if (params.packed_topk_ids != nullptr) {
        params.packed_topk_ids[token * params.stride_pm + lane] = -1 << 16;
      }
    }
    return;
  }

  PDLWaitPrimary<kUsePDL>();

  const auto row = reinterpret_cast<const float4*>(
      params.gating_output + static_cast<int64_t>(token) * params.stride_gm + lane * L);
  const auto bias = reinterpret_cast<const float4*>(params.bias + lane * L);
  float4 g[L / 4];
  float4 b[L / 4];
#pragma unroll
  for (uint32_t v = 0; v < L / 4; ++v) {
    g[v] = row[v];
    b[v] = bias[v];
  }

  PDLTriggerSecondary<kUsePDL>();

  uint32_t key[L];
#pragma unroll
  for (uint32_t v = 0; v < L / 4; ++v) {
    const float gv[4] = {g[v].x, g[v].y, g[v].z, g[v].w};
    const float bv[4] = {b[v].x, b[v].y, b[v].z, b[v].w};
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
      const uint32_t j = v * 4 + i;
      const float score = triton_sigmoid(gv[i] * params.router_output_multiplier);
      float biased = bv[i] + score;
      // NaN ranks last; + 0 turns -0 into +0.
      biased = (biased == biased) ? biased + 0.0f : -1e30f;
      key[j] = order_key(biased);
      s_score[warp_id][lane * kPitch + j] = score;
      s_key[warp_id][lane * kPitch + j] = key[j];
    }
  }

  // Lane k records round k's (key, lane, earlier pops of the same key from that
  // lane) and looks the expert up after the loop.
  merge_sort(key);
  uint32_t my_key = 0, my_lane = 0, my_run = 0;
  uint32_t prev_key = 0, prev_lane = kWarpThreads, run = 0;
#pragma unroll
  for (uint32_t k = 0; k < K; ++k) {
    const uint32_t m = warp::reduce_max(key[0]);
    const uint32_t winner = warp::reduce_min(key[0] == m ? lane : kWarpThreads);
    const bool pop = lane == winner;
#pragma unroll
    for (uint32_t i = 0; i + 1 < M; ++i) {
      key[i] = pop ? key[i + 1] : key[i];
    }
    key[M - 1] = pop ? kKeyTaken : key[M - 1];
    run = (m == prev_key && winner == prev_lane) ? run + 1 : 0;
    prev_key = m;
    prev_lane = winner;
    my_key = (lane == k) ? m : my_key;
    my_lane = (lane == k) ? winner : my_lane;
    my_run = (lane == k) ? run : my_run;
  }

  __syncwarp();
  int32_t out_id = 0;
  float out_score = 0.0f;
  if (lane < K) {
    uint32_t hits = 0;
#pragma unroll
    for (uint32_t j = 0; j < L; ++j) {
      hits |= (s_key[warp_id][my_lane * kPitch + j] == my_key ? 1u : 0u) << j;
    }
    // Equal keys of one lane pop in id order.
    for (uint32_t r = 0; r < my_run; ++r) {
      hits &= hits - 1;
    }
    const uint32_t j = __ffs(hits) - 1;
    out_id = static_cast<int32_t>(my_lane * L + j);
    out_score = s_score[warp_id][my_lane * kPitch + j];
  }

  // Unbiased scores summed in selection order; `route_scale / (sum + eps)` once.
  float score_sum = __shfl_sync(warp::kFullMask, out_score, 0);
#pragma unroll
  for (uint32_t k = 1; k < K; ++k) {
    score_sum += __shfl_sync(warp::kFullMask, out_score, k);
  }
  const float inv_sum_scaled = div_full(params.route_scale, score_sum + params.division_eps);
  if (lane < K) {
    const int32_t id = (params.local_expert_mapping != nullptr) ? params.local_expert_mapping[out_id] : out_id;
    const float weight = out_score * inv_sum_scaled;
    params.topk_ids[token * params.stride_im + lane] = id;
    params.topk_weights[token * params.stride_wm + lane] = weight;
    if (params.packed_topk_ids != nullptr) {
      params.packed_topk_ids[token * params.stride_pm + lane] = pack_id_weight(id, weight);
    }
  }
}

}  // namespace muse_spark

template <int kTopK, int kExpertsPerLane, int kWarpsPerBlock, bool kUsePDL>
void fused_muse_spark_routing(
    tvm::ffi::TensorView gating_output,                        // [T, E] fp32
    tvm::ffi::TensorView bias,                                 // [E] fp32
    tvm::ffi::TensorView topk_weights,                         // [T, K] fp32 (out)
    tvm::ffi::TensorView topk_ids,                             // [T, K] int32 (out)
    tvm::ffi::Optional<tvm::ffi::TensorView> packed_topk_ids,  // [T, K] int32 (out)
    tvm::ffi::Optional<tvm::ffi::TensorView> local_expert_mapping,
    tvm::ffi::Optional<tvm::ffi::TensorView> num_valid_tokens,
    double router_output_multiplier,
    double route_scale,
    double division_eps) {
  using namespace host;

  SymbolicSize T{"num_tokens"};
  SymbolicSize E{"num_experts"};
  SymbolicSize K{"topk"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();

  TensorMatcher({T, E}).with_dtype<fp32_t>().with_device(device_).verify(gating_output);
  TensorMatcher({E}).with_dtype<fp32_t>().with_device(device_).verify(bias);
  TensorMatcher({T, K}).with_dtype<fp32_t>().with_device(device_).verify(topk_weights);
  TensorMatcher({T, K}).with_dtype<int32_t>().with_device(device_).verify(topk_ids);

  const int num_tokens = static_cast<int>(T.unwrap());
  const int num_experts = static_cast<int>(E.unwrap());
  const DLDevice device = device_.unwrap();

  RuntimeCheck(static_cast<int>(K.unwrap()) == kTopK, "topk mismatch: got ", K.unwrap(), ", compiled for ", kTopK);
  RuntimeCheck(
      num_experts == kExpertsPerLane * 32, "num_experts ", num_experts, " needs ", kExpertsPerLane * 32, " (32 lanes)");
  // 128-bit row loads: rows must stay 16B aligned.
  RuntimeCheck(gating_output.stride(0) % 4 == 0, "gating_output row stride must be a multiple of 4");
  RuntimeCheck(gating_output.stride(1) == 1 && bias.stride(0) == 1, "gating_output / bias must be row-contiguous");
  RuntimeCheck(topk_weights.stride(1) == 1 && topk_ids.stride(1) == 1, "topk outputs must be row-contiguous");

  muse_spark::RoutingParams params{
      .gating_output = static_cast<const float*>(gating_output.data_ptr()),
      .bias = static_cast<const float*>(bias.data_ptr()),
      .topk_weights = static_cast<float*>(topk_weights.data_ptr()),
      .topk_ids = static_cast<int32_t*>(topk_ids.data_ptr()),
      .packed_topk_ids = nullptr,
      .local_expert_mapping = nullptr,
      .num_valid_tokens = nullptr,
      .num_tokens = num_tokens,
      .stride_gm = gating_output.stride(0),
      .stride_wm = topk_weights.stride(0),
      .stride_im = topk_ids.stride(0),
      .stride_pm = 0,
      .router_output_multiplier = static_cast<float>(router_output_multiplier),
      .route_scale = static_cast<float>(route_scale),
      .division_eps = static_cast<float>(division_eps),
  };

  if (packed_topk_ids.has_value()) {
    const auto& packed = packed_topk_ids.value();
    TensorMatcher({T, K}).with_dtype<int32_t>().with_device(device_).verify(packed);
    RuntimeCheck(packed.stride(1) == 1, "packed_topk_ids must be row-contiguous");
    params.packed_topk_ids = static_cast<int32_t*>(packed.data_ptr());
    params.stride_pm = packed.stride(0);
  }
  if (local_expert_mapping.has_value()) {
    TensorMatcher({E}).with_dtype<int32_t>().with_device(device_).verify(local_expert_mapping.value());
    params.local_expert_mapping = static_cast<const int32_t*>(local_expert_mapping.value().data_ptr());
  }
  if (num_valid_tokens.has_value()) {
    SymbolicSize One{"num_valid_numel"};
    TensorMatcher({One}).with_dtype<int32_t>().with_device(device_).verify(num_valid_tokens.value());
    RuntimeCheck(One.unwrap() == 1, "num_valid_tokens must be a 1-element tensor");
    params.num_valid_tokens = static_cast<const int32_t*>(num_valid_tokens.value().data_ptr());
  }

  if (num_tokens == 0) return;

  const dim3 grid(static_cast<unsigned>((num_tokens + kWarpsPerBlock - 1) / kWarpsPerBlock));
  LaunchKernel(grid, kWarpsPerBlock * device::kWarpThreads, device, 0)
      .enable_pdl(kUsePDL)(muse_spark::routing_kernel<kTopK, kExpertsPerLane, kWarpsPerBlock, kUsePDL>, params);
}

}  // namespace sglang
