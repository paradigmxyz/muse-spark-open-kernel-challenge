#pragma once

#include "routing.cuh"

namespace sglang {
using tvm::ffi::TensorView;
template <int kTopK, int kExpertsPerLane, int kNormMode, int kWarpsPerBlock, bool kUsePDL>
void fused_muse_spark_routing_split2(
    TensorView gating_output, TensorView bias, TensorView topk_weights, TensorView topk_ids,
    tvm::ffi::Optional<TensorView> packed_topk_ids, tvm::ffi::Optional<TensorView> local_expert_mapping,
    tvm::ffi::Optional<TensorView> num_valid_tokens, double router_output_multiplier, double route_scale,
    double division_eps) {
  using namespace host;
  using Trait = muse_spark::RoutingTrait<kTopK, kExpertsPerLane, kNormMode, kWarpsPerBlock>;

  SymbolicSize T{"num_tokens"};
  SymbolicSize E{"num_experts"};
  SymbolicSize K{"topk"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();

  SymbolicSize E2{"num_split2_logits"};
  TensorMatcher({T, E2}).with_dtype<fp32_t>().with_device(device_).verify(gating_output);
  TensorMatcher({E}).with_dtype<fp32_t>().with_device(device_).verify(bias);
  RuntimeCheck(E2.unwrap() == 2 * E.unwrap(), "gating_output must hold hi | lo: ", E2.unwrap(), " != 2 x ", E.unwrap());
  TensorMatcher({T, K}).with_dtype<fp32_t>().with_device(device_).verify(topk_weights);
  TensorMatcher({T, K}).with_dtype<int32_t>().with_device(device_).verify(topk_ids);

  const int num_tokens = static_cast<int>(T.unwrap());
  const int num_experts = static_cast<int>(E.unwrap());
  const DLDevice device = device_.unwrap();

  RuntimeCheck(static_cast<int>(K.unwrap()) == kTopK, "topk mismatch: got ", K.unwrap(), ", compiled for ", kTopK);
  RuntimeCheck(num_experts <= Trait::kMaxExperts, "num_experts ", num_experts, " exceeds ", Trait::kMaxExperts);
  RuntimeCheck(num_experts % 4 == 0, "num_experts must be a multiple of 4, got ", num_experts);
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
      .num_experts = num_experts,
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
      .enable_pdl(kUsePDL)(muse_spark::routing_kernel<Trait, kUsePDL, true>, params);
}

}
