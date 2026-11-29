// MuseSpark sigmoid routing, one warp per token, after sglang PR #47641 (route_warp).
//
// Same results as routing_kernel (routing.cuh) bit for bit on finite logits: the same
// sigmoid, the same bias + score keys, the lowest expert id wins ties, weights summed
// in selection order and scaled by one div.full. Each lane owns E / 32 contiguous
// experts as order-preserving u32 keys, so a selection round is one redux max over
// the lane heads and one redux min over the lanes holding it.
#pragma once

#include "routing.cuh"

namespace sglang {
namespace muse_spark {

SGL_DEVICE uint32_t order_key(float x) {
  const auto u = __float_as_uint(x);
  return u ^ (static_cast<uint32_t>(static_cast<int32_t>(u) >> 31) | 0x80000000u);
}

// Below every real key (-inf maps to 0x007fffff).
inline constexpr uint32_t kKeyTaken = 0;

// gating_lo: optional low half of a split router GEMM, added to the logits in fp32
// (logits + lo, the same single add as `acc += lo` before the call).
struct RouteWarpParams : RoutingParams {
  const float* __restrict__ gating_lo;
  int64_t stride_lm;
};

template <int kTopK, int kExperts, int kWarpsPerBlock, bool kUsePDL>
__global__ __launch_bounds__(kWarpsPerBlock * 32) void route_warp_kernel(const RouteWarpParams __grid_constant__ params) {
  using namespace device;
  constexpr int L = kExperts / 32;
  constexpr int M = L < kTopK ? L : kTopK;
  constexpr int kPitch = L % 8 == 0 ? L + 4 : L;  // odd 16 B pitch: conflict-free row reads
  static_assert(kExperts % 32 == 0 && L >= 1 && L <= 16 && kTopK >= 1 && kTopK <= 32);
  __shared__ float s_val[kWarpsPerBlock][32 * kPitch];
  __shared__ uint32_t s_key[kWarpsPerBlock][32 * kPitch];
  const int lane = threadIdx.x % kWarpThreads;
  const int warp_id = threadIdx.x / kWarpThreads;
  const int token = blockIdx.x * kWarpsPerBlock + warp_id;
  if (token >= params.num_tokens) return;
  if ((params.num_valid_tokens != nullptr && token >= *params.num_valid_tokens) ||
      (params.live_rows != nullptr && !params.live_rows[token])) {
    if (lane < kTopK) {
      params.topk_ids[token * params.stride_im + lane] = -1;
      if (params.packed_topk_ids != nullptr) params.packed_topk_ids[token * params.stride_pm + lane] = -1 << 16;
    }
    return;
  }
  PDLWaitPrimary<kUsePDL>();
  const int base = lane * L;
  const float* __restrict__ row = params.gating_output + static_cast<int64_t>(token) * params.stride_gm + base;
  const float* __restrict__ lo = params.gating_lo + static_cast<int64_t>(token) * params.stride_lm + base;
  float x[L], b[L], l[L];
  if constexpr (L % 4 == 0) {
#pragma unroll
    for (int j = 0; j < L; j += 4) {
      *reinterpret_cast<float4*>(x + j) = *reinterpret_cast<const float4*>(row + j);
      *reinterpret_cast<float4*>(b + j) = *reinterpret_cast<const float4*>(params.bias + base + j);
      if (params.gating_lo != nullptr) *reinterpret_cast<float4*>(l + j) = *reinterpret_cast<const float4*>(lo + j);
    }
  } else {
#pragma unroll
    for (int j = 0; j < L; ++j) {
      x[j] = row[j];
      b[j] = params.bias[base + j];
      if (params.gating_lo != nullptr) l[j] = lo[j];
    }
  }
  if (params.gating_lo != nullptr) {
#pragma unroll
    for (int j = 0; j < L; ++j)
      x[j] += l[j];
  }
  PDLTriggerSecondary<kUsePDL>();
  uint32_t key[L];
#pragma unroll
  for (int j = 0; j < L; ++j) {
    const float score = triton_sigmoid(x[j] * params.router_output_multiplier);
    s_val[warp_id][lane * kPitch + j] = score;
    key[j] = order_key(b[j] + score + 0.0f);  // + 0 maps -0 to +0, which compare equal as floats
    s_key[warp_id][lane * kPitch + j] = key[j];
  }
#pragma unroll
  for (int r = 0; r < L; ++r) {
#pragma unroll
    for (int i = r % 2; i + 1 < L; i += 2) {
      const uint32_t hi = max(key[i], key[i + 1]);
      key[i + 1] = min(key[i], key[i + 1]);
      key[i] = hi;
    }
  }
  // Lane k keeps round k's key, its lane and how many equal keys that lane popped just before.
  uint32_t my_key = 0, my_lane = 0, my_run = 0, prev_key = 0, prev_lane = 32, run = 0;
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    const uint32_t m = warp::reduce_max(key[0]);
    const uint32_t winner = warp::reduce_min(key[0] == m ? static_cast<uint32_t>(lane) : 32u);
    const bool pop = static_cast<uint32_t>(lane) == winner;
#pragma unroll
    for (int i = 0; i + 1 < M; ++i)
      key[i] = pop ? key[i + 1] : key[i];
    key[M - 1] = pop ? kKeyTaken : key[M - 1];
    run = (m == prev_key && winner == prev_lane) ? run + 1 : 0;
    prev_key = m;
    prev_lane = winner;
    if (lane == k) {
      my_key = m;
      my_lane = winner;
      my_run = run;
    }
  }
  __syncwarp();
  int expert = 0;
  float w = 0.0f;
  if (lane < kTopK) {
    uint32_t hits = 0;
#pragma unroll
    for (int j = 0; j < L; ++j)
      hits |= (s_key[warp_id][my_lane * kPitch + j] == my_key ? 1u : 0u) << j;
    for (uint32_t r = 0; r < my_run; ++r)
      hits &= hits - 1;  // equal keys of one lane pop in id order
    const int j = __ffs(hits) - 1;
    expert = static_cast<int>(my_lane) * L + j;
    w = s_val[warp_id][my_lane * kPitch + j];
  }
  float score_sum = __shfl_sync(warp::kFullMask, w, 0);
#pragma unroll
  for (int k = 1; k < kTopK; ++k)
    score_sum += __shfl_sync(warp::kFullMask, w, k);
  const float inv_sum_scaled = div_full(params.route_scale, score_sum + params.division_eps);
  if (lane < kTopK) {
    const int32_t id = (params.local_expert_mapping != nullptr) ? params.local_expert_mapping[expert] : expert;
    const float weight = w * inv_sum_scaled;
    params.topk_ids[token * params.stride_im + lane] = id;
    params.topk_weights[token * params.stride_wm + lane] = weight;
    if (params.packed_topk_ids != nullptr) params.packed_topk_ids[token * params.stride_pm + lane] = pack_id_weight(id, weight);
  }
}

}  // namespace muse_spark

template <int kTopK, int kExperts, int kWarpsPerBlock, bool kUsePDL>
void fused_muse_spark_route_warp(
    tvm::ffi::TensorView gating_output,
    tvm::ffi::TensorView bias,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::Optional<tvm::ffi::TensorView> packed_topk_ids,
    tvm::ffi::Optional<tvm::ffi::TensorView> local_expert_mapping,
    tvm::ffi::Optional<tvm::ffi::TensorView> num_valid_tokens,
    tvm::ffi::Optional<tvm::ffi::TensorView> live_rows,
    double router_output_multiplier,
    double route_scale,
    double division_eps,
    tvm::ffi::Optional<tvm::ffi::TensorView> gating_lo) {
  using namespace host;
  SymbolicSize T{"num_tokens"};
  SymbolicSize K{"topk"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({T, kExperts}).with_dtype<fp32_t>().with_device(device_).verify(gating_output);
  TensorMatcher({kExperts}).with_dtype<fp32_t>().with_device(device_).verify(bias);
  TensorMatcher({T, K}).with_dtype<fp32_t>().with_device(device_).verify(topk_weights);
  TensorMatcher({T, K}).with_dtype<int32_t>().with_device(device_).verify(topk_ids);
  RuntimeCheck(static_cast<int>(K.unwrap()) == kTopK, "topk mismatch: got ", K.unwrap(), ", compiled for ", kTopK);
  RuntimeCheck(gating_output.stride(1) == 1 && bias.stride(0) == 1, "gating_output / bias must be row-contiguous");
  RuntimeCheck(gating_output.stride(0) % 4 == 0, "gating_output row stride must be a multiple of 4");
  RuntimeCheck(topk_weights.stride(1) == 1 && topk_ids.stride(1) == 1, "topk outputs must be row-contiguous");
  const int num_tokens = static_cast<int>(T.unwrap());
  const DLDevice device = device_.unwrap();
  muse_spark::RouteWarpParams params{};
  static_cast<muse_spark::RoutingParams&>(params) = muse_spark::RoutingParams{
      .gating_output = static_cast<const float*>(gating_output.data_ptr()),
      .bias = static_cast<const float*>(bias.data_ptr()),
      .topk_weights = static_cast<float*>(topk_weights.data_ptr()),
      .topk_ids = static_cast<int32_t*>(topk_ids.data_ptr()),
      .packed_topk_ids = nullptr,
      .local_expert_mapping = nullptr,
      .num_valid_tokens = nullptr,
      .live_rows = nullptr,
      .num_tokens = num_tokens,
      .num_experts = kExperts,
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
    TensorMatcher({kExperts}).with_dtype<int32_t>().with_device(device_).verify(local_expert_mapping.value());
    params.local_expert_mapping = static_cast<const int32_t*>(local_expert_mapping.value().data_ptr());
  }
  if (num_valid_tokens.has_value()) {
    SymbolicSize One{"num_valid_numel"};
    TensorMatcher({One}).with_dtype<int32_t>().with_device(device_).verify(num_valid_tokens.value());
    RuntimeCheck(One.unwrap() == 1, "num_valid_tokens must be a 1-element tensor");
    params.num_valid_tokens = static_cast<const int32_t*>(num_valid_tokens.value().data_ptr());
  }
  if (live_rows.has_value()) {
    TensorMatcher({T}).with_dtype<uint8_t>().with_device(device_).verify(live_rows.value());
    params.live_rows = static_cast<const uint8_t*>(live_rows.value().data_ptr());
  }
  if (gating_lo.has_value()) {
    const auto& lo = gating_lo.value();
    TensorMatcher({T, kExperts}).with_dtype<fp32_t>().with_device(device_).verify(lo);
    RuntimeCheck(lo.stride(1) == 1 && lo.stride(0) % 4 == 0, "gating_lo rows must be contiguous, stride % 4 == 0");
    params.gating_lo = static_cast<const float*>(lo.data_ptr());
    params.stride_lm = lo.stride(0);
  }
  if (num_tokens == 0) return;
  const dim3 grid(static_cast<unsigned>((num_tokens + kWarpsPerBlock - 1) / kWarpsPerBlock));
  LaunchKernel(grid, kWarpsPerBlock * device::kWarpThreads, device, 0)
      .enable_pdl(kUsePDL)(muse_spark::route_warp_kernel<kTopK, kExperts, kWarpsPerBlock, kUsePDL>, params);
}

}  // namespace sglang
