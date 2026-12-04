// sm_90 NVFP4 (W4A16) routed experts: route_kernel, then moe_gather_kernel<true> (tile layout and plan),
// then moe_fused_persistent (GEMM1 + SwiGLU + GEMM2); the caller applies the post-expert norm.
#pragma once

#include <sgl_kernel/tensor.h>  // For TensorMatcher, SymbolicSize, SymbolicDevice
#include <sgl_kernel/utils.h>   // For RuntimeCheck

#include <sgl_kernel/utils.cuh>  // For LaunchKernel, PDLWaitPrimary

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

#include "nvfp4_grouped_sm90_kernels.cuh"

namespace sglang::nvfp4_grouped {

// Fixed by the vendored kernels: one warp lane per local expert (plan_warp), routes indexed as
// token * 8 + slot (gather), K = 64 stages of 64 for both GEMMs, 128-row weight n-tiles.
inline constexpr int kLocalExperts = 32;
inline constexpr int kTopK = 8;
inline constexpr int kHidden = KS * 64;
inline constexpr int kRouteThreads = 1024;
inline constexpr int kGatherPadBlocks = 32 * MOE_PADFILL_PARTS;
// Dynamic shared memory of the fused kernel: 1 KB of barriers, NSLOT ring slots, the epilogue
// staging buffer and up to 1 KB of alignment padding fit; 227 KB is the sm_90 opt-in maximum.
inline constexpr int kFusedSmemBytes = 227 * 1024;
static_assert(1024 + NSLOT * SLOT + STG_BYTES + 1023 <= kFusedSmemBytes, "fused kernel smem");

// Keep this lower bound on arena capacity in sync with Python's _max_padded_rows.
inline constexpr int64_t max_padded_rows(int64_t routes, bool narrow) {
  const auto active_experts = std::min<int64_t>(kLocalExperts, routes);
  const auto bound = routes + 63 * active_experts;
  if (!narrow) return bound;
  return std::min(bound, std::min(8 * routes, 2 * routes + 6 * active_experts));
}

struct RouteParams {
  const int32_t* __restrict__ topk_ids;    // [num_routes] global expert ids, -1 = none
  const int32_t* __restrict__ expert_map;  // [num_experts] global -> local id, -1 = not on this rank
  int32_t* __restrict__ lid;               // [num_routes] local id or -1
  int32_t* __restrict__ pos;               // [num_routes] rank among the routes of the same local expert
  int32_t* __restrict__ counts;            // [kLocalExperts]
  int32_t* __restrict__ zero;              // [num_zero] work counter + per-tile GEMM1 completion
  int num_routes;
  int num_experts;
  int num_zero;
};

// For up to one 32-route segment per warp, preserve route order without a
// second input pass. Each warp retains its expert and within-warp rank.
template <bool kUsePDL>
__global__ void __launch_bounds__(kRouteThreads, 1) route_single_segment(
    const __grid_constant__ RouteParams p) {
  device::PDLWaitPrimary<kUsePDL>();
  device::PDLTriggerSecondary<kUsePDL>();
  __shared__ int prefix[kRouteThreads / 32][kLocalExperts + 1];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  for (int i = threadIdx.x; i < p.num_zero; i += blockDim.x) p.zero[i] = 0;
  int local = -1;
  if (threadIdx.x < p.num_routes) {
    const int global = p.topk_ids[threadIdx.x];
    if (global >= 0 && global < p.num_experts) {
      local = p.expert_map[global];
      if (local < 0 || local >= kLocalExperts) local = -1;
    }
    p.lid[threadIdx.x] = local;
  }
  const unsigned peers = __match_any_sync(0xffffffffu, local);
  prefix[warp][lane] = 0;
  __syncwarp();
  if (local >= 0 && lane == __ffs(peers) - 1) prefix[warp][local] = __popc(peers);
  __syncthreads();
  if (warp == 0) {
    int total = 0;
    for (int w = 0; w < blockDim.x / 32; ++w) {
      const int count = prefix[w][lane];
      prefix[w][lane] = total;
      total += count;
    }
    p.counts[lane] = total;
  }
  __syncthreads();
  if (threadIdx.x < p.num_routes) {
    p.pos[threadIdx.x] = local < 0 ? -1 :
        prefix[warp][local] + __popc(peers & ((1u << lane) - 1u));
  }
}

// One CTA; positions follow route order (token, slot), so no output bit depends on scheduling.
// Each warp counts its run of routes per expert; a scan over warps gives the bases pass 2 hands out.
template <bool kUsePDL>
__global__ void __launch_bounds__(kRouteThreads, 1) route_kernel(const __grid_constant__ RouteParams p) {
  device::PDLWaitPrimary<kUsePDL>();
  device::PDLTriggerSecondary<kUsePDL>();
  __shared__ int base[kRouteThreads / 32][kLocalExperts + 1];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int i = threadIdx.x; i < p.num_zero; i += kRouteThreads) p.zero[i] = 0;
  base[warp][lane] = 0;
  const int per_warp = (p.num_routes + kRouteThreads - 1) / kRouteThreads * 32;
  const int r0 = warp * per_warp, r1 = min(r0 + per_warp, p.num_routes);
  __syncwarp();
  for (int b = r0; b < r1; b += 128) {
    int ids[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) ids[u] = b + 32 * u + lane < r1 ? p.topk_ids[b + 32 * u + lane] : -1;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int r = b + 32 * u + lane;
      int l = ids[u] >= 0 && ids[u] < p.num_experts ? p.expert_map[ids[u]] : -1;
      l = l >= 0 && l < kLocalExperts ? l : -1;
      if (r < r1) p.lid[r] = l;
      const unsigned peers = __match_any_sync(0xffffffffu, l);
      if (l >= 0 && lane == __ffs(peers) - 1) base[warp][l] += __popc(peers);
      __syncwarp();
    }
  }
  __syncthreads();
  if (warp == 0) {
    int run = 0;
    for (int w = 0; w < kRouteThreads / 32; ++w) {
      const int c = base[w][lane];
      base[w][lane] = run;
      run += c;
    }
    p.counts[lane] = run;
  }
  __syncthreads();
  for (int b = r0; b < r1; b += 128) {
    int ls[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) ls[u] = b + 32 * u + lane < r1 ? p.lid[b + 32 * u + lane] : -1;  // this thread's pass-1 stores
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int r = b + 32 * u + lane, l = ls[u];
      const unsigned peers = __match_any_sync(0xffffffffu, l);
      if (r < r1) p.pos[r] = l >= 0 ? base[warp][l] + __popc(peers & ((1u << lane) - 1u)) : -1;
      __syncwarp();
      if (l >= 0 && lane == __ffs(peers) - 1) base[warp][l] += __popc(peers);
      __syncwarp();
    }
  }
}

inline Args gemm_args(const void* w, const void* x, const void* tiles, const int32_t* ntiles, const float* gscale,
                      void* out, int num_ntiles, int32_t* counter, int flags) {
  Args a{};
  a.wrep = static_cast<const uint8_t*>(w);
  a.xt = static_cast<const uint8_t*>(x);
  a.tiles = static_cast<const int4*>(tiles);
  a.ntiles = ntiles;
  a.gscale = gscale;
  a.out = static_cast<uint8_t*>(out);
  a.NT = num_ntiles;
  a.smem_bytes = kFusedSmemBytes;
  a.counter = counter;
  a.flags = flags;
  a.mul16 = 16u;  // host values keep the small-tile shifts on the FMA pipe (see Args)
  a.mul64 = 64u;
  return a;
}

template <bool kUsePDL>
struct GroupedExperts {
  using TensorView = tvm::ffi::TensorView;

  // Routes -> per-expert rows of `hidden` in the expert kernel's tile layout (`xt`), the row of every
  // live route (`rrow`, -1 otherwise) and the tile plan. `fine` and `narrow` (remainder tiles of 160 / 192
  // rows, of 8 / 16 rows; not both) must match the experts() call.
  static void plan(TensorView topk_ids, TensorView expert_map, TensorView hidden, TensorView lid, TensorView pos,
                   TensorView counts, TensorView zero, TensorView xt, TensorView rrow, TensorView offsets,
                   TensorView tiles, TensorView ntiles, TensorView rows, bool fine, bool narrow) {
    using namespace host;
    auto T = SymbolicSize{"num_tokens"};
    auto E = SymbolicSize{"num_experts"};
    auto R = SymbolicSize{"max_rows"};
    auto M = SymbolicSize{"max_tiles"};
    auto Z = SymbolicSize{"num_zero"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    TensorMatcher({T, kTopK}).with_dtype<int32_t>().with_device(dev).verify(topk_ids).verify(lid).verify(pos).verify(rrow);
    TensorMatcher({E}).with_dtype<int32_t>().with_device(dev).verify(expert_map);
    TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device(dev).verify(hidden);
    TensorMatcher({R, kHidden}).with_dtype<bf16_t>().with_device(dev).verify(xt);
    TensorMatcher({kLocalExperts}).with_dtype<int32_t>().with_device(dev).verify(counts).verify(offsets).verify(rows);
    TensorMatcher({M, 4}).with_dtype<int32_t>().with_device(dev).verify(tiles);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(dev).verify(ntiles);
    TensorMatcher({Z}).with_dtype<int32_t>().with_device(dev).verify(zero);
    const int64_t t = T.unwrap();
    RuntimeCheck(t > 0 && t * kTopK < (int64_t{1} << 31), "token count out of range");
    RuntimeCheck(!(fine && narrow), "fine and narrow tile plans are exclusive");
    RuntimeCheck(R.unwrap() >= max_padded_rows(t * kTopK, narrow), "xt rows below the plan's bound");
    RuntimeCheck(M.unwrap() >= t * kTopK / 32 + 64 && Z.unwrap() >= M.unwrap() + 1, "tile buffers below the bound");
    const auto params = RouteParams{
        .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
        .expert_map = static_cast<const int32_t*>(expert_map.data_ptr()),
        .lid = static_cast<int32_t*>(lid.data_ptr()),
        .pos = static_cast<int32_t*>(pos.data_ptr()),
        .counts = static_cast<int32_t*>(counts.data_ptr()),
        .zero = static_cast<int32_t*>(zero.data_ptr()),
        .num_routes = static_cast<int>(t * kTopK),
        .num_experts = static_cast<int>(E.unwrap()),
        .num_zero = static_cast<int>(Z.unwrap()),
    };
    const auto device = dev.unwrap();
    if (params.num_routes <= kRouteThreads) {
      const int threads = (params.num_routes + 31) / 32 * 32;
      LaunchKernel(1, threads, device).enable_pdl(kUsePDL)(route_single_segment<kUsePDL>, params);
    } else {
      LaunchKernel(1, kRouteThreads, device).enable_pdl(kUsePDL)(route_kernel<kUsePDL>, params);
    }
    const int order = 1 | (static_cast<int>(fine) << 8);  // widest tiles first; bit 8: fine remainder tiles
    LaunchKernel(static_cast<uint32_t>(t + kGatherPadBlocks), 256, device)
        .enable_pdl(kUsePDL)(
            narrow ? moe_gather_kernel<true, true> : moe_gather_kernel<true, false>,
            static_cast<const __nv_bfloat16*>(hidden.data_ptr()),
            static_cast<const __nv_bfloat16*>(nullptr),
            params.lid,
            static_cast<const int*>(params.pos),
            static_cast<const int*>(nullptr),
            static_cast<const int*>(params.counts),
            static_cast<uint8_t*>(xt.data_ptr()),
            static_cast<int*>(rrow.data_ptr()),
            static_cast<int>(t),
            static_cast<int*>(offsets.data_ptr()),
            static_cast<int4*>(tiles.data_ptr()),
            static_cast<int*>(ntiles.data_ptr()),
            static_cast<int*>(rows.data_ptr()),
            order,
            static_cast<int*>(nullptr),
            static_cast<int*>(nullptr),
            static_cast<int*>(nullptr));
  }

  // w13: [E, 64, KS, WBLK] gated, w2: [E, 32, KS, WBLK] (repacked); gscale13 / gscale2: [E] FP32.
  // Writes inter (GEMM1 + SwiGLU, tile layout) and y [rows, kHidden] with Marlin's BF16 carrier and scale rounding.
  static void experts(TensorView w13, TensorView w2, TensorView xt, TensorView inter, TensorView y, TensorView tiles,
                      TensorView ntiles, TensorView gscale13, TensorView gscale2, TensorView zero, int64_t num_ctas,
                      bool fine, bool narrow) {
    using namespace host;
    auto R = SymbolicSize{"max_rows"};
    auto M = SymbolicSize{"max_tiles"};
    auto Z = SymbolicSize{"num_zero"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    TensorMatcher({kLocalExperts, 2 * kHidden / 128, KS, WBLK}).with_dtype<uint8_t>().with_device(dev).verify(w13);
    TensorMatcher({kLocalExperts, kHidden / 128, KS, WBLK}).with_dtype<uint8_t>().with_device(dev).verify(w2);
    TensorMatcher({R, kHidden}).with_dtype<bf16_t>().with_device(dev).verify(xt).verify(inter).verify(y);
    TensorMatcher({M, 4}).with_dtype<int32_t>().with_device(dev).verify(tiles);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(dev).verify(ntiles);
    TensorMatcher({kLocalExperts}).with_dtype<float>().with_device(dev).verify(gscale13).verify(gscale2);
    TensorMatcher({Z}).with_dtype<int32_t>().with_device(dev).verify(zero);
    RuntimeCheck(Z.unwrap() >= M.unwrap() + 1 && num_ctas > 0, "invalid work counters or grid");
    RuntimeCheck(!(fine && narrow), "fine and narrow tile plans are exclusive");
    const auto device = dev.unwrap();
    static bool smem_set[64] = {};  // the attribute is per device; set before the first launch (and capture)
    RuntimeCheck(device.device_id >= 0 && device.device_id < 64, "device id out of range");
    if (!smem_set[device.device_id]) {
      RuntimeDeviceCheck(
          cudaFuncSetAttribute(moe_fused_persistent<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, kFusedSmemBytes));
      RuntimeDeviceCheck(
          cudaFuncSetAttribute(moe_fused_persistent<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, kFusedSmemBytes));
      RuntimeDeviceCheck(
          cudaFuncSetAttribute(moe_fused_persistent<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, kFusedSmemBytes));
      smem_set[device.device_id] = true;
    }
    const int flags = static_cast<int>(fine) << 8;
    auto* zp = static_cast<int32_t*>(zero.data_ptr());
    FusedArgs fa{};  // CIT, timeline and experiment fields stay null / zero
    fa.g1 = gemm_args(w13.data_ptr(), xt.data_ptr(), tiles.data_ptr(), static_cast<const int32_t*>(ntiles.data_ptr()),
                      static_cast<const float*>(gscale13.data_ptr()), inter.data_ptr(), 2 * kHidden / 128, zp, flags);
    fa.g2 = gemm_args(w2.data_ptr(), inter.data_ptr(), tiles.data_ptr(), static_cast<const int32_t*>(ntiles.data_ptr()),
                      static_cast<const float*>(gscale2.data_ptr()), y.data_ptr(), kHidden / 128, zp, flags);
    fa.done = zp + 1;
    fa.flags = flags;
    LaunchKernel launch(static_cast<uint32_t>(num_ctas), MOE_FUSED_THREADS, device, kFusedSmemBytes);
    launch.enable_pdl(kUsePDL);
    if (fine) {
      launch(moe_fused_persistent<1>, fa);
    } else if (narrow) {
      launch(moe_fused_persistent<2>, fa);
    } else {
      launch(moe_fused_persistent<0>, fa);
    }
  }
};

}  // namespace sglang::nvfp4_grouped
