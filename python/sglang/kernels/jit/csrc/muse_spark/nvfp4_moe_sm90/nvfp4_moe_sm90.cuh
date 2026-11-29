// Host entry points for Muse Spark NVFP4 MoE on SM90.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include "expert_gemm.cuh"

namespace sglang {

namespace muse_spark::nvfp4_moe_sm90 {

inline void set_smem_limit(const void* kernel, int which, int device_id) {
  static bool done[3][64] = {};
  host::RuntimeCheck(device_id >= 0 && device_id < 64, "unexpected device id ", device_id);
  if (!done[which][device_id]) {
    CHECK_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes))
        << "muse_spark_nvfp4_moe_sm90: cannot reserve " << kSmemBytes << " bytes of shared memory";
    done[which][device_id] = true;
  }
}

}  // namespace muse_spark::nvfp4_moe_sm90

// Map routes to local experts and rank them within each 128-token block.
// For multiple blocks, block_counts becomes their exclusive prefix in place.
// Callers must join dependencies from other streams into the TVM-FFI stream.
void muse_spark_moe_sm90_route(
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView expert_map,
    tvm::ffi::TensorView local_ids,
    tvm::ffi::TensorView ranks,
    tvm::ffi::TensorView block_counts,
    tvm::ffi::TensorView counts) {
  using namespace host;
  using namespace muse_spark::nvfp4_moe_sm90;
  SymbolicSize T{"num_tokens"}, M{"num_experts"}, NB{"num_route_blocks"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({T, kTopK}).with_dtype<int32_t>().with_device(device_).verify(ids).verify(local_ids).verify(ranks);
  TensorMatcher({M}).with_dtype<int32_t>().with_device(device_).verify(expert_map);
  TensorMatcher({NB, kLocalExperts}).with_dtype<int32_t>().with_device(device_).verify(block_counts);
  TensorMatcher({kLocalExperts}).with_dtype<int32_t>().with_device(device_).verify(counts);
  const int num_tokens = static_cast<int>(T.unwrap());
  const int num_blocks = static_cast<int>(NB.unwrap());
  RuntimeCheck(num_tokens > 0, "muse_spark_moe_sm90_route: empty batch");
  RuntimeCheck(num_blocks == (num_tokens + kRouteBlockTokens - 1) / kRouteBlockTokens, "block_counts rows");
  const DLDevice device = device_.unwrap();
  LaunchKernel(num_blocks, kRouteBlockTokens * kTopK, device)(
      local_route_kernel,
      static_cast<const int32_t*>(ids.data_ptr()),
      static_cast<const int32_t*>(expert_map.data_ptr()),
      static_cast<int>(M.unwrap()),
      static_cast<int32_t*>(local_ids.data_ptr()),
      static_cast<int32_t*>(ranks.data_ptr()),
      static_cast<int32_t*>(block_counts.data_ptr()),
      static_cast<int32_t*>(counts.data_ptr()),
      num_tokens);
  if (num_blocks > 1) {
    LaunchKernel(1, 1024, device)
        (route_scan_kernel,
                          static_cast<int32_t*>(block_counts.data_ptr()),
                          static_cast<int32_t*>(counts.data_ptr()),
                          num_blocks);
  }
}

// Scatter inputs into swizzled tiles and record each route's row (or -1).
// Each expert pads by fewer than 64 rows. Use the same fine value for the GEMMs.
void muse_spark_moe_sm90_gather_plan(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView local_ids,
    tvm::ffi::TensorView ranks,
    tvm::ffi::TensorView block_counts,
    tvm::ffi::TensorView counts,
    tvm::ffi::TensorView xt,
    tvm::ffi::TensorView route_rows,
    tvm::ffi::TensorView tiles,
    tvm::ffi::TensorView num_tiles,
    int64_t fine,
    int64_t first_token,
    int64_t end_token,
    bool plan) {
  using namespace host;
  using namespace muse_spark::nvfp4_moe_sm90;
  SymbolicSize T{"num_tokens"}, R{"rows"}, NT{"max_tiles"}, NB{"num_route_blocks"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(x);
  TensorMatcher({R, kHidden}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(xt);
  TensorMatcher({T, kTopK}).with_dtype<int32_t>().with_device(device_).verify(local_ids).verify(ranks).verify(
      route_rows);
  TensorMatcher({NB, kLocalExperts}).with_dtype<int32_t>().with_device(device_).verify(block_counts);
  TensorMatcher({kLocalExperts}).with_dtype<int32_t>().with_device(device_).verify(counts);
  TensorMatcher({NT, 4}).with_dtype<int32_t>().with_device(device_).ensure_alignment(16).verify(tiles);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(num_tiles);
  const int num_tokens = static_cast<int>(T.unwrap());
  RuntimeCheck(first_token >= 0 && first_token < end_token && end_token <= num_tokens, "invalid gather range");
  RuntimeCheck(R.unwrap() >= int64_t{kTopK} * num_tokens + 2048, "xt has too few rows");
  RuntimeCheck(NT.unwrap() >= int64_t{kTopK} * num_tokens / 32 + 64, "tiles has too few rows");
  RuntimeCheck(fine == 1 || fine == 2, "fine must be 1 or 2, got ", fine);
  const int32_t* prefix = NB.unwrap() > 1 ? static_cast<const int32_t*>(block_counts.data_ptr()) : nullptr;
  const int pad_blocks = plan ? kLocalExperts * kPadFillParts : 0;
  LaunchKernel(end_token - first_token + pad_blocks, 256, device_.unwrap())
      (gather_kernel,
                        static_cast<const __nv_bfloat16*>(x.data_ptr()),
                        static_cast<const int32_t*>(local_ids.data_ptr()),
                        static_cast<const int32_t*>(ranks.data_ptr()),
                        prefix,
                        static_cast<const int32_t*>(counts.data_ptr()),
                        static_cast<uint8_t*>(xt.data_ptr()),
                        static_cast<int32_t*>(route_rows.data_ptr()),
                        static_cast<int4*>(tiles.data_ptr()),
                        static_cast<int32_t*>(num_tiles.data_ptr()),
                        static_cast<int>(first_token),
                        static_cast<int>(end_token),
                        static_cast<int>(fine),
                        plan);
}

// Partition tiles by whether they are ready after gathering the prefix or suffix.
void muse_spark_moe_sm90_partition_tiles(
    tvm::ffi::TensorView counts,
    tvm::ffi::TensorView block_prefix,
    tvm::ffi::TensorView tiles,
    tvm::ffi::TensorView num_tiles,
    tvm::ffi::TensorView early_tiles,
    tvm::ffi::TensorView late_tiles,
    tvm::ffi::TensorView wave_counts,
    int64_t prefix_blocks,
    int64_t fine,
    bool prefix_first) {
  using namespace host;
  using namespace muse_spark::nvfp4_moe_sm90;
  SymbolicSize NT{"max_tiles"}, NB{"num_route_blocks"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({kLocalExperts}).with_dtype<int32_t>().with_device(device_).verify(counts);
  TensorMatcher({NB, kLocalExperts}).with_dtype<int32_t>().with_device(device_).verify(block_prefix);
  TensorMatcher({NT, 4}).with_dtype<int32_t>().with_device(device_).ensure_alignment(16).verify(tiles).verify(
      early_tiles).verify(late_tiles);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(num_tiles);
  TensorMatcher({2}).with_dtype<int32_t>().with_device(device_).verify(wave_counts);
  RuntimeCheck(prefix_blocks > 0 && prefix_blocks < NB.unwrap(), "invalid tile partition");
  RuntimeCheck(fine == 1 || fine == 2, "invalid regular fine");
  LaunchKernel(1, 32, device_.unwrap())(
      partition_tiles_kernel,
      static_cast<const int32_t*>(counts.data_ptr()),
      static_cast<const int32_t*>(block_prefix.data_ptr()) + prefix_blocks * kLocalExperts,
      static_cast<const int4*>(tiles.data_ptr()),
      static_cast<const int32_t*>(num_tiles.data_ptr()),
      static_cast<int4*>(early_tiles.data_ptr()),
      static_cast<int4*>(late_tiles.data_ptr()),
      static_cast<int32_t*>(wave_counts.data_ptr()),
      static_cast<int>(fine),
      prefix_first);
}

// Gather and plan with an optional separate tile list for experts with 1 to 32 routes.
void muse_spark_moe_sm90_gather_plan_small_tiles(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView local_ids,
    tvm::ffi::TensorView ranks,
    tvm::ffi::TensorView block_counts,
    tvm::ffi::TensorView counts,
    tvm::ffi::TensorView xt,
    tvm::ffi::TensorView route_rows,
    tvm::ffi::TensorView tiles,
    tvm::ffi::TensorView num_tiles,
    int64_t fine,
    tvm::ffi::TensorView small_tiles,
    tvm::ffi::TensorView num_small_tiles) {
  using namespace host;
  using namespace muse_spark::nvfp4_moe_sm90;
  SymbolicSize T{"num_tokens"}, R{"rows"}, NT{"max_tiles"}, NB{"num_route_blocks"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(x);
  TensorMatcher({R, kHidden}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(xt);
  TensorMatcher({T, kTopK}).with_dtype<int32_t>().with_device(device_).verify(local_ids).verify(ranks).verify(
      route_rows);
  TensorMatcher({NB, kLocalExperts}).with_dtype<int32_t>().with_device(device_).verify(block_counts);
  TensorMatcher({kLocalExperts}).with_dtype<int32_t>().with_device(device_).verify(counts);
  TensorMatcher({NT, 4}).with_dtype<int32_t>().with_device(device_).ensure_alignment(16).verify(tiles);
  TensorMatcher({kLocalExperts, 4}).with_dtype<int32_t>().with_device(device_).ensure_alignment(16).verify(
      small_tiles);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(num_tiles).verify(num_small_tiles);
  const int num_tokens = static_cast<int>(T.unwrap());
  RuntimeCheck(num_tokens > 0, "muse_spark_moe_sm90_gather_plan_small_tiles: empty batch");
  RuntimeCheck(R.unwrap() >= int64_t{kTopK} * num_tokens + 2048, "xt has too few rows");
  RuntimeCheck(NT.unwrap() >= int64_t{kTopK} * num_tokens / 32 + 64, "tiles has too few rows");
  RuntimeCheck(fine == 1 || fine == 2, "fine must be 1 or 2, got ", fine);
  const int32_t* prefix = NB.unwrap() > 1 ? static_cast<const int32_t*>(block_counts.data_ptr()) : nullptr;
  LaunchKernel(num_tokens + kLocalExperts * kPadFillParts, 256, device_.unwrap())
      (gather_small_kernel,
                        static_cast<const __nv_bfloat16*>(x.data_ptr()),
                        static_cast<const int32_t*>(local_ids.data_ptr()),
                        static_cast<const int32_t*>(ranks.data_ptr()),
                        prefix,
                        static_cast<const int32_t*>(counts.data_ptr()),
                        static_cast<uint8_t*>(xt.data_ptr()),
                        static_cast<int32_t*>(route_rows.data_ptr()),
                        static_cast<int4*>(tiles.data_ptr()),
                        static_cast<int32_t*>(num_tiles.data_ptr()),
                        static_cast<int4*>(small_tiles.data_ptr()),
                        static_cast<int32_t*>(num_small_tiles.data_ptr()),
                        num_tokens,
                        static_cast<int>(fine));
}

// Run both expert GEMMs over a tile list. The row-major output may alias xt
// because GEMM2 waits until GEMM1 has consumed that tile's input.
// Zero counter_done before launch. Use fine=0 only with the small-tile list.
void muse_spark_moe_sm90_expert_gemms(
    tvm::ffi::TensorView w13,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView xt,
    tvm::ffi::TensorView inter,
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView tiles,
    tvm::ffi::TensorView num_tiles,
    tvm::ffi::TensorView gs13,
    tvm::ffi::TensorView gs2,
    tvm::ffi::TensorView counter_done,
    int64_t num_ctas,
    int64_t fine) {
  using namespace host;
  using namespace muse_spark::nvfp4_moe_sm90;
  SymbolicSize R{"rows"}, NT{"max_tiles"}, CD{"counter_done"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({kLocalExperts, kW13Blocks, kKStages, kWeightBlock})
      .with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(w13);
  TensorMatcher({kLocalExperts, kW2Blocks, kKStages, kWeightBlock})
      .with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(w2);
  TensorMatcher({R, kHidden}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(128).verify(xt).verify(
      inter).verify(y);
  TensorMatcher({NT, 4}).with_dtype<int32_t>().with_device(device_).verify(tiles);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(num_tiles);
  TensorMatcher({kLocalExperts}).with_dtype<float>().with_device(device_).verify(gs13).verify(gs2);
  TensorMatcher({CD}).with_dtype<int32_t>().with_device(device_).verify(counter_done);
  RuntimeCheck(CD.unwrap() >= 1 + NT.unwrap(), "counter_done has too few entries");
  RuntimeCheck(num_ctas > 0 && fine >= kSmallTilesOnly && fine <= 2, "bad num_ctas ", num_ctas, " or fine ", fine);
  RuntimeCheck(fine != kSmallTilesOnly || NT.unwrap() == kLocalExperts,
               "fine 0 runs the small-tile list of gather_plan_small_tiles, got a list of ", NT.unwrap(), " tiles");
  const DLDevice device = device_.unwrap();
  auto* counter = static_cast<int32_t*>(counter_done.data_ptr());
  const FusedArgs fa{
      .g1 = {static_cast<const uint8_t*>(w13.data_ptr()), static_cast<const uint8_t*>(xt.data_ptr()),
             static_cast<const int4*>(tiles.data_ptr()), static_cast<const float*>(gs13.data_ptr()),
             static_cast<uint8_t*>(inter.data_ptr())},
      .g2 = {static_cast<const uint8_t*>(w2.data_ptr()), static_cast<const uint8_t*>(inter.data_ptr()),
             static_cast<const int4*>(tiles.data_ptr()), static_cast<const float*>(gs2.data_ptr()),
             static_cast<uint8_t*>(y.data_ptr())},
      .num_tiles = static_cast<const int32_t*>(num_tiles.data_ptr()),
      .counter = counter,
      .done = counter + 1,
      .mul16 = 16u,
      .mul64 = 64u,
  };
  const auto kernel = fine == kSmallTilesOnly ? expert_gemms_kernel<kSmallTilesOnly>
                                              : (fine == 1 ? expert_gemms_kernel<1> : expert_gemms_kernel<2>);
  set_smem_limit(reinterpret_cast<const void*>(kernel), static_cast<int>(fine), device.device_id);
  LaunchKernel(static_cast<uint32_t>(num_ctas), kThreads, device, kSmemBytes)(kernel, fa);
}

}  // namespace sglang
