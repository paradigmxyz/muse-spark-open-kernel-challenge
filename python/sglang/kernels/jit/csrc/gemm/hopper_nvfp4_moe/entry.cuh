#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include "kernel.cuh"
#include <cstdint>
#include <tvm/ffi/container/tensor.h>

namespace sglang {

/**
 * \brief Routed experts of a gated NVFP4 MoE on Hopper: the rows of two `moe_wna16_marlin_gemm` calls with
 * `silu_and_mul` between them, from weights reordered by `repack_nvfp4_experts_to_p6s_`; one row per local
 * route, rows of other ranks' routes unwritten.
 *
 * x [num_tokens, hidden] BF16; topk_ids [num_tokens, top_k] int32, global with `expert_map` ([global] int32
 * local id or -1, empty for none) else local; ids: the local ids (-1 other rank) written with `expert_map`, else
 * `topk_ids`. w13 [E, hidden / 16, 4 inter] int32, w13_scale [E, hidden / 16, 2 inter] bytes, w2 [E, inter / 16,
 * 2 hidden] int32, w2_scale [E, inter / 16, hidden] bytes, *_scale_2 [E] BF16. out [num_tokens * top_k, hidden]
 * BF16. Scratch: x_tiles [rows, hidden] / inter_tiles [rows, inter] BF16 (rows >= routes + 64 E), row_slot [rows]
 * int32 filled with -1, tiles [rows / 32, 4], done [rows / 32], state [128], rank [routes], hist
 * [ceil(routes / 256), 32], all int32. narrow: widths 8-64, 192, 256 in place of 32-256, same output bits.
 */
struct HopperNvfp4Moe {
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
      const tvm::ffi::TensorView tiles,
      const tvm::ffi::TensorView done,
      const tvm::ffi::TensorView state,
      const tvm::ffi::TensorView rank,
      const tvm::ffi::TensorView hist,
      const bool narrow) {
    using namespace host;
    using namespace device::hopper_nvfp4_moe;

    auto T_ = SymbolicSize{"num_tokens"};
    auto H_ = SymbolicSize{"hidden"};
    auto K_ = SymbolicSize{"top_k"};
    auto E_ = SymbolicSize{"num_experts"};
    auto I_ = SymbolicSize{"inter"};
    auto P_ = SymbolicSize{"num_routes"};
    auto R_ = SymbolicSize{"rows"};
    auto M_ = SymbolicSize{"max_tiles"};
    auto C_ = SymbolicSize{"chunks"};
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
    TensorMatcher({M_, 4}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(tiles);
    TensorMatcher({M_}).with_dtype<int32_t>().with_device(device).verify(done);
    TensorMatcher({128}).with_dtype<int32_t>().with_device(device).verify(state);
    TensorMatcher({P_}).with_dtype<int32_t>().with_device(device).verify(rank);
    TensorMatcher({C_, kMaxLocalExperts}).with_dtype<int32_t>().with_device(device).verify(hist);
    device.verify(w13_scale.device());
    device.verify(w2_scale.device());

    const auto num_tokens = static_cast<uint32_t>(T_.unwrap());
    const auto hidden = static_cast<uint32_t>(H_.unwrap());
    const auto inter = static_cast<uint32_t>(I_.unwrap());
    const auto top_k = static_cast<uint32_t>(K_.unwrap());
    const auto num_experts = static_cast<int64_t>(E_.unwrap());
    const auto rows = static_cast<int64_t>(R_.unwrap());
    // A stage is 1, 2 or 4 K blocks of 64 and the 4 ring slots must each be used an even number of times.
    RuntimeCheck(hidden % 2048 == 0 && inter % 2048 == 0, "hidden and intermediate sizes must be multiples of 2048");
    RuntimeCheck(num_experts <= kMaxLocalExperts && top_k <= kMaxTopK, "too many local experts or routes per token");
    RuntimeCheck(P_.unwrap() == static_cast<int64_t>(num_tokens) * top_k, "out must hold one row per route");
    RuntimeCheck(C_.unwrap() * kChunkRoutes >= P_.unwrap(), "hist must hold one row per 256 routes");
    // tail_width pads an expert's last tile by at most 63 rows.
    RuntimeCheck(rows >= P_.unwrap() + 64 * num_experts && M_.unwrap() * 32 >= rows, "scratch buffers are too small");
    host::hopper_nvfp4_moe::check_weights(w13, w13_scale, w2, w2_scale, num_experts, hidden, inter);

    // State: tile count, experts' row offsets, item cursor (own cache line), experts' route counts.
    auto* used = static_cast<int32_t*>(state.data_ptr());
    auto* offsets = used + 16;
    auto* cursor = used + 64;
    auto* counts = used + 96;
    auto* route_rank = static_cast<int32_t*>(rank.data_ptr());
    auto* route_hist = static_cast<int32_t*>(hist.data_ptr());
    const auto num_routes = static_cast<uint32_t>(P_.unwrap());
    const auto chunks = (num_routes + kChunkRoutes - 1) / kChunkRoutes;
    const auto params = MoeParams{
        .g13 = static_cast<const uint16_t*>(w13_scale_2.data_ptr()),
        .g2 = static_cast<const uint16_t*>(w2_scale_2.data_ptr()),
        .x_tiles = static_cast<const uint8_t*>(x_tiles.data_ptr()),
        .inter_tiles = static_cast<uint8_t*>(inter_tiles.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .row_slot = static_cast<const int32_t*>(row_slot.data_ptr()),
        .tiles = static_cast<const int4*>(tiles.data_ptr()),
        .used = used,
        .cursor = cursor,
        .done = static_cast<int32_t*>(done.data_ptr()),
        .w13 = static_cast<const uint8_t*>(w13.data_ptr()),
        .w13_scale = static_cast<const uint8_t*>(w13_scale.data_ptr()),
        .w2 = static_cast<const uint8_t*>(w2.data_ptr()),
        .w2_scale = static_cast<const uint8_t*>(w2_scale.data_ptr()),
        .hidden = hidden,
        .inter = inter,
    };

    const DLDevice dl_device = device.unwrap();
    int sms = 0;
    RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dl_device.device_id));
    const bool mapped = expert_map.size(0) > 0;
    RuntimeCheck(mapped || ids.data_ptr() == topk_ids.data_ptr(), "without a map the ids are the local ids");
    LaunchKernel(chunks, kChunkRoutes, dl_device)(
        rank_kernel,
        static_cast<const int32_t*>(topk_ids.data_ptr()),
        mapped ? static_cast<const int32_t*>(expert_map.data_ptr()) : nullptr,
        static_cast<int32_t*>(ids.data_ptr()),
        route_rank,
        route_hist,
        num_routes);
    const auto launch = [&]<bool kNarrow>() {
      LaunchKernel(1, kPlanWarps * 32, dl_device)
          .enable_pdl()(
              plan_kernel<kNarrow>,
              route_hist,
              chunks,
              counts,
              offsets,
              static_cast<int4*>(tiles.data_ptr()),
              used,
              static_cast<int32_t*>(done.data_ptr()),
              cursor);
      LaunchKernel(num_tokens, 256, dl_device)
          .enable_pdl()(
              gather_kernel<kNarrow>,
              static_cast<const bf16_t*>(x.data_ptr()),
              static_cast<const int32_t*>(ids.data_ptr()),
              static_cast<const int32_t*>(route_rank),
              static_cast<const int32_t*>(route_hist),
              static_cast<const int32_t*>(offsets),
              static_cast<const int32_t*>(counts),
              static_cast<uint8_t*>(x_tiles.data_ptr()),
              static_cast<int32_t*>(row_slot.data_ptr()),
              hidden,
              top_k);
      RuntimeDeviceCheck(cudaFuncSetAttribute(
          moe_kernel<kNarrow>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
      LaunchKernel(static_cast<uint32_t>(sms), 384, dl_device, kSmemBytes)
          .enable_pdl()(moe_kernel<kNarrow>, params);
    };
    if (narrow) {
      launch.template operator()<true>();
    } else {
      launch.template operator()<false>();
    }
  }
};

}  // namespace sglang
