#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include "verify.cuh"
#include <cstdint>
#include <tvm/ffi/container/tensor.h>

namespace sglang {

/**
 * \brief HopperNvfp4Moe::run for up to 256 tokens, one pass over each hit expert's weights: same weights and
 * rows, FP32 sums in another order. Scratch: x_tiles [rows, hidden] / inter_tiles [rows, inter] BF16 (rows >=
 * 2 routes + 32 kMaxJobs), row_slot [rows], jobs [kMaxJobs, 4], state [32 + kMaxJobs (inter / 64 + hidden / 128
 * + 1)] int32; partials [SMs * 4 * 128 * width] FP32, width the widest job the token count allows.
 */
struct HopperNvfp4MoeVerify {
  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView expert_map,
      const tvm::ffi::TensorView ids,
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView w13_scale,
      const tvm::ffi::TensorView w13_scale_2,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w2_scale,
      const tvm::ffi::TensorView w2_scale_2,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView x_tiles,
      const tvm::ffi::TensorView inter_tiles,
      const tvm::ffi::TensorView row_slot,
      const tvm::ffi::TensorView jobs,
      const tvm::ffi::TensorView state,
      const tvm::ffi::TensorView partials) {
    using namespace host;
    using namespace device::hopper_nvfp4_moe;

    auto T_ = SymbolicSize{"num_tokens"};
    auto H_ = SymbolicSize{"hidden"};
    auto K_ = SymbolicSize{"top_k"};
    auto E_ = SymbolicSize{"num_experts"};
    auto I_ = SymbolicSize{"inter"};
    auto P_ = SymbolicSize{"num_routes"};
    auto R_ = SymbolicSize{"rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({T_, H_}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
    TensorMatcher({T_, K_}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(expert_map);
    TensorMatcher({T_, K_}).with_dtype<int32_t>().with_device(device).verify(ids);
    TensorMatcher({E_, -1, -1}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(w13);
    TensorMatcher({E_, -1, -1}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(w2);
    TensorMatcher({E_}).with_dtype<bf16_t>().with_device(device).verify(w13_scale_2);
    TensorMatcher({E_}).with_dtype<bf16_t>().with_device(device).verify(w2_scale_2);
    TensorMatcher({P_, H_}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(out);
    TensorMatcher({R_, H_}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x_tiles);
    TensorMatcher({R_, I_}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(inter_tiles);
    TensorMatcher({R_}).with_dtype<int32_t>().with_device(device).verify(row_slot);
    TensorMatcher({kMaxJobs, 4}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(jobs);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(state);
    TensorMatcher({-1}).with_dtype<float>().with_device(device).verify(partials);
    device.verify(w13_scale.device());
    device.verify(w2_scale.device());

    const auto num_tokens = static_cast<uint32_t>(T_.unwrap());
    const auto hidden = static_cast<uint32_t>(H_.unwrap());
    const auto inter = static_cast<uint32_t>(I_.unwrap());
    const auto top_k = static_cast<uint32_t>(K_.unwrap());
    const auto num_experts = static_cast<int64_t>(E_.unwrap());
    const auto num_routes = static_cast<int64_t>(P_.unwrap());
    RuntimeCheck(num_tokens >= 1 && num_tokens <= kVerifyMaxTokens, "verify_kernel takes 1 to 256 tokens");
    // Plan's costs are 32-bit, and group counters hold inter / 64 gate/up groups.
    RuntimeCheck(hidden % 2048 == 0 && inter % 2048 == 0 && hidden <= 4096 && inter <= 4096,
                 "hidden and intermediate sizes must be 2048 or 4096");
    RuntimeCheck(num_experts <= kMaxLocalExperts && top_k <= kMaxTopK, "too many local experts or routes per token");
    RuntimeCheck(num_routes == static_cast<int64_t>(num_tokens) * top_k, "out must hold one row per route");
    RuntimeCheck(R_.unwrap() >= 2 * num_routes + 32 * kMaxJobs, "scratch buffers are too small");
    host::hopper_nvfp4_moe::check_weights(w13, w13_scale, w2, w2_scale, num_experts, hidden, inter);
    const uint32_t num_counters = kMaxJobs * (inter / 64 + hidden / 128 + 1);
    RuntimeCheck(state.size(0) >= 32 + num_counters, "state is too small");

    const DLDevice dl_device = device.unwrap();
    int sms = 0;
    RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dl_device.device_id));
    // The widths this token count can need, from few enough instances that each kernel keeps its wgmma pipeline.
    const int max_width = num_tokens <= 64 ? verify_width(static_cast<int>(num_tokens), 8) : kMaxJobRoutes;
    const int min_width = num_tokens <= 64 ? 8 : 32;
    RuntimeCheck(partials.size(0) >= static_cast<int64_t>(sms) * 4 * 128 * max_width, "partials are too small");

    auto* num_jobs = static_cast<int32_t*>(state.data_ptr());
    auto* counters = num_jobs + 32;
    const auto params = VerifyParams{
        .g13 = static_cast<const uint16_t*>(w13_scale_2.data_ptr()),
        .g2 = static_cast<const uint16_t*>(w2_scale_2.data_ptr()),
        .w13 = static_cast<const uint8_t*>(w13.data_ptr()),
        .w13_scale = static_cast<const uint8_t*>(w13_scale.data_ptr()),
        .w2 = static_cast<const uint8_t*>(w2.data_ptr()),
        .w2_scale = static_cast<const uint8_t*>(w2_scale.data_ptr()),
        .x_tiles = static_cast<const uint8_t*>(x_tiles.data_ptr()),
        .inter_tiles = static_cast<uint8_t*>(inter_tiles.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .row_slot = static_cast<const int32_t*>(row_slot.data_ptr()),
        .jobs = static_cast<const int4*>(jobs.data_ptr()),
        .num_jobs = num_jobs,
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .map = expert_map.size(0) > 0 ? static_cast<const int32_t*>(expert_map.data_ptr()) : nullptr,
        .num_tokens = static_cast<int32_t>(num_tokens),
        .top_k = static_cast<int32_t>(top_k),
        .min_width = min_width,
        .group_count = counters,
        .ready = counters + kMaxJobs * (inter / 64 + hidden / 128),
        .partials = static_cast<float*>(partials.data_ptr()),
        .partial_floats = 128 * max_width,
        .hidden = hidden,
        .inter = inter,
    };

    const bool mapped = expert_map.size(0) > 0;
    RuntimeCheck(mapped || ids.data_ptr() == topk_ids.data_ptr(), "without a map the ids are the local ids");
    LaunchKernel(num_tokens, 256, dl_device)
        .enable_pdl()(
        verify_route_kernel,
        static_cast<const bf16_t*>(x.data_ptr()),
        static_cast<const int32_t*>(topk_ids.data_ptr()),
        mapped ? static_cast<const int32_t*>(expert_map.data_ptr()) : nullptr,
        static_cast<int32_t*>(ids.data_ptr()),
        static_cast<uint8_t*>(x_tiles.data_ptr()),
        static_cast<int32_t*>(row_slot.data_ptr()),
        static_cast<int4*>(jobs.data_ptr()),
        num_jobs,
        counters,
        num_counters,
        hidden,
        top_k,
        min_width);
    auto launch = [&](auto kernel, int max_width) {
      const int smem = verify_smem_bytes(max_width);
      RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      LaunchKernel(static_cast<uint32_t>(sms), verify_threads(max_width), dl_device, smem)
          .enable_pdl(max_width <= kVerifyPdlMaxWidth)(kernel, params);
    };
    using Layout = P6SLayout;
    if (max_width <= 8) {
      launch(verify_kernel<Layout, 8, 8>, 8);
    } else if (max_width <= 16) {
      launch(verify_kernel<Layout, 8, 16>, 16);
    } else if (max_width <= 32) {
      launch(verify_kernel<Layout, 8, 32>, 32);
    } else if (max_width <= 64) {
      launch(verify_kernel<Layout, 8, 64>, 64);
    } else {
      launch(verify_kernel<Layout, 32, 128>, 128);
    }
  }
};

}  // namespace sglang
