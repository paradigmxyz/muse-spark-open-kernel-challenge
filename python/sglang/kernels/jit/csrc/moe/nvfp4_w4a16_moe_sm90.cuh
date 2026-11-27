// Host entry for the fused NVFP4 W4A16 routed-experts kernel on SM90; see
// nvfp4_w4a16_moe_sm90_kernel.cuh for what one launch computes.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include "nvfp4_w4a16_moe_sm90_kernel.cuh"
#include <algorithm>
#include <cstdint>

namespace sglang {

namespace nvfp4_w4a16_moe {

inline constexpr int kStageBytes = 36864;
inline constexpr int kMaxDevices = 64;

inline int device_sm_count(int device_id) {
  static int counts[kMaxDevices] = {};
  host::RuntimeCheck(device_id < kMaxDevices, "device id ", device_id, " out of range");
  if (counts[device_id] == 0) {
    host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&counts[device_id], cudaDevAttrMultiProcessorCount, device_id));
  }
  return counts[device_id];
}

// Tokens per launch at each route capacity. A forward runs in launches of kLargeChunk tokens;
// a launch of at most kSmallChunk tokens uses the kEmax kernel, so decode batches run it alone.
inline constexpr int kSmallChunk = kEmax / kTopK;
inline constexpr int kLargeChunk = kEmaxLarge / kTopK;

template <bool kFoldNorm, int kRoutes>
inline constexpr int kSmemBytes = kFoldNorm ? kFoldSmemBytes<kRoutes> : static_cast<int>(sizeof(SmemMain<kRoutes>));

// The attribute is per device and per kernel; set it for both capacities before the first
// launch so a launch inside CUDA graph capture never has to, whatever its token count.
template <bool kFoldNorm>
inline void ensure_smem_attribute(int device_id) {
  static bool ready[kMaxDevices] = {};
  if (!ready[device_id]) {
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(
        moe_main_kernel<kFoldNorm, kEmax>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes<kFoldNorm, kEmax>));
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(
        moe_main_kernel<kFoldNorm, kEmaxLarge>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kSmemBytes<kFoldNorm, kEmaxLarge>));
    ready[device_id] = true;
  }
}

// What one launch at route capacity kRoutes needs from the workspace and the grid.
template <int kRoutes>
inline void check_capacity(
    int sms,
    const tvm::ffi::TensorView& ybuf,
    const tvm::ffi::TensorView& x_tiles,
    const tvm::ffi::TensorView& act_tiles,
    const tvm::ffi::TensorView& x_ready,
    const tvm::ffi::TensorView& stage_done,
    const tvm::ffi::TensorView& route_tables) {
  using host::RuntimeCheck;
  using Smem = SmemMain<kRoutes>;
  const int64_t tile_bytes = (int64_t{kRoutes} / 8 + Smem::kJmax) * 65536;
  const int64_t row_bytes = kRoutes == kEmax ? 4 : 2;
  RuntimeCheck(int64_t{sms} * (Smem::kBqMax - 1) >= int64_t{Smem::kJmax} * 16, sms, " SMs cannot claim every unit");
  RuntimeCheck(ybuf.numel() * 4 >= int64_t{kRoutes} * kH * row_bytes, "ybuf too small");
  RuntimeCheck(x_tiles.numel() >= tile_bytes && act_tiles.numel() >= tile_bytes, "x_tiles or act_tiles too small");
  RuntimeCheck(x_ready.numel() >= Smem::kJmax && stage_done.numel() >= Smem::kJmax * 16, "job tables too small");
  if constexpr (kRoutes != kEmax) {
    RuntimeCheck(route_tables.numel() >= int64_t{sms} * kRoutes * 3, "route_tables too small");
  }
}

template <bool kFoldNorm>
void launch_chunks(
    Params p,
    const tvm::ffi::TensorView& x,
    const tvm::ffi::TensorView& topk_ids,
    const tvm::ffi::TensorView& topk_weights,
    const tvm::ffi::TensorView& out,
    int num_tokens,
    int sms,
    DLDevice device) {
  ensure_smem_attribute<kFoldNorm>(device.device_id);
  for (int m0 = 0; m0 < num_tokens; m0 += kLargeChunk) {
    p.M = std::min(kLargeChunk, num_tokens - m0);
    p.x = static_cast<const __nv_bfloat16*>(x.data_ptr()) + static_cast<size_t>(m0) * kH;
    p.topk_ids = static_cast<const int*>(topk_ids.data_ptr()) + static_cast<size_t>(m0) * kTopK;
    p.topk_w = static_cast<const float*>(topk_weights.data_ptr()) + static_cast<size_t>(m0) * kTopK;
    p.out = static_cast<__nv_bfloat16*>(out.data_ptr()) + static_cast<size_t>(m0) * kH;
    if (p.M <= kSmallChunk) {
      host::LaunchKernel(dim3(sms), dim3(kNTM), device, kSmemBytes<kFoldNorm, kEmax>)(
          moe_main_kernel<kFoldNorm, kEmax>, p);
    } else {
      host::LaunchKernel(dim3(sms), dim3(kNTM), device, kSmemBytes<kFoldNorm, kEmaxLarge>)(
          moe_main_kernel<kFoldNorm, kEmaxLarge>, p);
    }
  }
}

}  // namespace nvfp4_w4a16_moe

void nvfp4_w4a16_moe_sm90(
    tvm::ffi::TensorView x,                 // [M, 4096] bf16
    tvm::ffi::TensorView topk_ids,          // [M, 8] int32, global expert ids
    tvm::ffi::TensorView topk_weights,      // [M, 8] fp32
    tvm::ffi::TensorView w13,               // [E, 32, 16, 36864] uint8, repacked gate and up
    tvm::ffi::TensorView w2,                // [E, 16, 16, 36864] uint8, repacked down
    tvm::ffi::TensorView w13_global_scale,  // [E] fp32
    tvm::ffi::TensorView w2_global_scale,   // [E] fp32
    tvm::ffi::TensorView norm_weight,       // [4096] fp32
    // Workspace sizes for a launch of at most 512 tokens / of up to 4,096 tokens (needed only
    // when num_tokens > 512); check_capacity has the formulas.
    tvm::ffi::TensorView ybuf,          // [>= 4096 * 4096] fp32 / [>= 32768 * 4096 / 2] fp32
    tvm::ffi::TensorView sum_sq,        // [>= 2 * 4096] fp32
    tvm::ffi::TensorView counters,      // [64] int32
    tvm::ffi::TensorView x_tiles,       // [>= 608 * 65536] / [>= 4640 * 65536] uint8
    tvm::ffi::TensorView act_tiles,     // [>= 608 * 65536] / [>= 4640 * 65536] uint8
    tvm::ffi::TensorView x_ready,       // [>= 96] / [>= 544] int32
    tvm::ffi::TensorView stage_done,    // [>= 96 * 16] / [>= 544 * 16] int32
    tvm::ffi::TensorView route_tables,  // unused / [>= num_SMs * 32768 * 3] uint8
    tvm::ffi::TensorView out,           // [M, 4096] bf16
    int64_t local_start,
    int64_t local_count,
    double eps,
    // [4096] bf16; given, x is the un-normalized hidden state and the kernel applies
    // F.rms_norm(x, (4096,), in_norm_weight, in_eps) to it bit for bit as it gathers x
    const tvm::ffi::Optional<tvm::ffi::TensorView> in_norm_weight,
    double in_eps) {
  using namespace host;
  namespace k = nvfp4_w4a16_moe;

  SymbolicSize M{"num_tokens"};
  SymbolicSize E{"num_local_experts"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();

  TensorMatcher({M, k::kH}).with_dtype<bf16_t>().with_device(device_).verify(x);
  TensorMatcher({M, k::kTopK}).with_dtype<int32_t>().with_device(device_).verify(topk_ids);
  TensorMatcher({M, k::kTopK}).with_dtype<fp32_t>().with_device(device_).verify(topk_weights);
  TensorMatcher({M, k::kH}).with_dtype<bf16_t>().with_device(device_).verify(out);
  TensorMatcher({E, 32, 16, k::kStageBytes}).with_dtype<uint8_t>().with_device(device_).verify(w13);
  TensorMatcher({E, 16, 16, k::kStageBytes}).with_dtype<uint8_t>().with_device(device_).verify(w2);
  TensorMatcher({E}).with_dtype<fp32_t>().with_device(device_).verify(w13_global_scale);
  TensorMatcher({E}).with_dtype<fp32_t>().with_device(device_).verify(w2_global_scale);
  TensorMatcher({k::kH}).with_dtype<fp32_t>().with_device(device_).verify(norm_weight);
  const bool fold = in_norm_weight.has_value();
  if (fold) {
    TensorMatcher({k::kH}).with_dtype<bf16_t>().with_device(device_).verify(in_norm_weight.value());
  }

  const int num_tokens = static_cast<int>(M.unwrap());
  const DLDevice device = device_.unwrap();
  const int sms = k::device_sm_count(device.device_id);
  RuntimeCheck(local_count == E.unwrap() && local_count <= k::kLocalMax, "local_count ", local_count, " unsupported");
  k::check_capacity<k::kEmax>(sms, ybuf, x_tiles, act_tiles, x_ready, stage_done, route_tables);
  if (num_tokens > k::kSmallChunk) {
    k::check_capacity<k::kEmaxLarge>(sms, ybuf, x_tiles, act_tiles, x_ready, stage_done, route_tables);
  }
  RuntimeCheck(sum_sq.numel() >= 2 * k::kEmax, "sum_sq too small");
  RuntimeCheck(counters.numel() >= 64, "counters too small");
  if (num_tokens == 0) return;

  k::Params p{};
  p.w13f = static_cast<const unsigned char*>(w13.data_ptr());
  p.w2f = static_cast<const unsigned char*>(w2.data_ptr());
  p.gs13 = static_cast<const float*>(w13_global_scale.data_ptr());
  p.gs2 = static_cast<const float*>(w2_global_scale.data_ptr());
  p.nw = static_cast<const float*>(norm_weight.data_ptr());
  p.ybuf = static_cast<float*>(ybuf.data_ptr());
  p.ss = static_cast<float*>(sum_sq.data_ptr());
  p.ctr = static_cast<int*>(counters.data_ptr());
  p.xa = static_cast<unsigned char*>(x_tiles.data_ptr());
  p.xb = static_cast<unsigned char*>(act_tiles.data_ptr());
  p.xready = static_cast<int*>(x_ready.data_ptr());
  p.done_as = static_cast<int*>(stage_done.data_ptr());
  // pos for every CTA, then eid for every CTA.
  p.route_pos = static_cast<short*>(route_tables.data_ptr());
  p.route_eid = static_cast<signed char*>(route_tables.data_ptr()) + int64_t{sms} * k::kEmaxLarge * 2;
  p.lo = static_cast<int>(local_start);
  p.nloc = static_cast<int>(local_count);
  p.eps = static_cast<float>(eps);

  if (fold) {
    p.xw = static_cast<const __nv_bfloat16*>(in_norm_weight.value().data_ptr());
    p.xeps = static_cast<float>(in_eps);
    k::launch_chunks<true>(p, x, topk_ids, topk_weights, out, num_tokens, sms, device);
  } else {
    k::launch_chunks<false>(p, x, topk_ids, topk_weights, out, num_tokens, sms, device);
  }
}

}  // namespace sglang
