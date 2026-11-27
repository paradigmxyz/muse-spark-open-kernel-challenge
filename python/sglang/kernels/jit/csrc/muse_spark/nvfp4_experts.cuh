// Host side of the Muse Spark NVFP4 routed-expert engine (SM90): tensor maps, launches and the two exports.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "nvfp4_experts_kernels.cuh"
#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <type_traits>

namespace sglang::nvfp4_experts {

inline PFN_cuTensorMapEncodeTiled_v12000 tensor_map_encoder() {
  static const auto fn = [] {
    void* sym = nullptr;
    cudaDriverEntryPointQueryResult status;
    host::RuntimeDeviceCheck(
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
    host::RuntimeCheck(status == cudaDriverEntryPointSuccess && sym != nullptr, "cuTensorMapEncodeTiled unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
  }();
  return fn;
}

inline CUtensorMap encode(
    CUtensorMapDataType dtype,
    uint32_t rank,
    void* ptr,
    const cuuint64_t* dims,
    const cuuint64_t* strides,
    const cuuint32_t* box,
    CUtensorMapSwizzle swizzle) {
  const cuuint32_t elem_strides[4] = {1, 1, 1, 1};
  CUtensorMap m;
  const CUresult r = tensor_map_encoder()(
      &m,
      dtype,
      rank,
      ptr,
      dims,
      strides,
      box,
      elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(r));
  return m;
}

// [rows, kHidden] BF16 row-major, boxes of 64 columns x box_rows rows, 128B swizzle, OOB rows zero.
inline CUtensorMap act_map(void* ptr, uint64_t rows, uint32_t box_rows) {
  const cuuint64_t dims[2] = {kHidden, rows};
  const cuuint64_t strides[1] = {kHidden * sizeof(bf16_t)};
  const cuuint32_t box[2] = {64, box_rows};
  return encode(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_128B);
}

#if NVFP4_EXPERTS_ONE_CHAIN
// The bank uint8 [E, chunks, kKSteps, kChunkBytes] as 3D bytes; a box holds a two-chunk unit's sps k steps.
inline CUtensorMap weight_map(void* bank, uint64_t chunks_total, uint32_t sps) {
  static_assert(kChunkBytes % 128 == 0, "128-byte weight rows");
  constexpr uint32_t kRows = kChunkBytes / 128;
  const cuuint64_t dims[3] = {128, kKSteps * kRows, chunks_total};
  const cuuint64_t strides[2] = {128, kKSteps * kChunkBytes};
  const cuuint32_t box[3] = {128, kRows * sps, 2};
  return encode(CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, bank, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_NONE);
}
#else
// The bank uint8 [E, chunks, kKSteps, kChunkBytes] as 3D bytes; a box holds a two-chunk unit's k step kt.
inline CUtensorMap weight_map(void* bank, uint64_t chunks_total) {
  static_assert(kChunkBytes % 128 == 0, "128-byte weight rows");
  constexpr uint32_t kRows = kChunkBytes / 128;
  const cuuint64_t dims[3] = {128, kKSteps * kRows, chunks_total};
  const cuuint64_t strides[2] = {128, kKSteps * kChunkBytes};
  const cuuint32_t box[3] = {128, kRows, 2};
  return encode(CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, bank, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_NONE);
}
#endif

// The bank as 4D bytes, k step major: with rows = kHalfCodeRows at r = 16 h, half h's codes;
// with rows = kHalfScaleRows at r = 32 + 2 h, its scales.
inline CUtensorMap half_weight_map(void* bank, uint64_t chunks_total, uint32_t rows) {
  constexpr uint32_t kRows = kChunkBytes / 128;
  const cuuint64_t dims[4] = {128, kRows, kKSteps, chunks_total};
  const cuuint64_t strides[3] = {128, kChunkBytes, kKSteps * kChunkBytes};
  const cuuint32_t box[4] = {128, rows, kHalfSteps, 1};
  return encode(CU_TENSOR_MAP_DATA_TYPE_UINT8, 4, bank, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_NONE);
}

inline ActMaps act_maps(void* act, uint64_t rows, void* bank, uint64_t chunks_total) {
  ActMaps maps;
  for (int k = 0; k < kNumClasses; ++k)
    maps.m[k] = act_map(act, rows, cls_bn(k));
#if NVFP4_EXPERTS_ONE_CHAIN
  for (uint32_t sps = 1; sps <= 2; ++sps)
    maps.w[sps - 1] = weight_map(bank, chunks_total, sps);
#else
  maps.w = weight_map(bank, chunks_total);
#endif
  maps.h[0] = half_weight_map(bank, chunks_total, kHalfCodeRows);
  maps.h[1] = half_weight_map(bank, chunks_total, kHalfScaleRows);
  return maps;
}

// The GLU (w13) GEMM claims units through plan[kPlanWork], the w2 GEMM through the next word.
template <int kStages, bool kGlu>
void launch_gemm(
    DLDevice device,
    const ActMaps& maps,
    const tvm::ffi::TensorView bank,
    const tvm::ffi::TensorView global_scale,
    int* plan,
    const int4* tiles,
    void* out,
    const int* out_row,
    int grid,
    int h_units) {
  constexpr auto kernel = expert_gemm<kStages, kGlu>;
  constexpr int kSmem = gemm_smem_bytes<kStages, kGlu>();
  static_assert(kSmem <= 227 * 1024, "expert GEMM shared memory exceeds the SM90 limit");
  host::runtime::set_max_dynamic_smem_per_device<kernel>(device, kSmem);
  host::LaunchKernel(grid, kGemmThreads, device, kSmem)(
          kernel,
          maps,
          static_cast<const uint8_t*>(bank.data_ptr()),
          static_cast<const bf16_t*>(global_scale.data_ptr()),
          static_cast<const int*>(plan),
          tiles,
          static_cast<bf16_t*>(out),
          out_row,
          static_cast<int>(bank.size(1)),
          plan + kPlanWork + (kGlu ? 0 : 1),
          h_units);
}

// Calls f(std::integral_constant<int, E>{}) for E local experts: Muse's 256 experts over EP 32 and 8.
template <typename F>
void with_local_experts(int64_t num_experts, F&& f) {
  switch (num_experts) {
    case 8:
      return f(std::integral_constant<int, 8>{});
    case 32:
      return f(std::integral_constant<int, 32>{});
  }
  host::Panic("muse_spark_nvfp4_experts: no route kernels for ", num_experts, " local experts");
}

// ids: int32 [R] flattened global top-8 ids. split_table: [512] tile-class splits (int32 holding the
// uint32 bit fields). counts: int32 [2 * E] for E local experts. plan: int32 [kPlanWords].
// tiles: int32 [R / 128 + 2 * E, 4]. route_pos: int32 [R], out. With one chain: split_table [1024],
// tiles [R / 256 + 2 * E, 4]. The route kernels launch after the stock kernel before them has finished.
void route(
    const tvm::ffi::TensorView ids,
    int64_t local_start,
    const tvm::ffi::TensorView split_table,
    const tvm::ffi::TensorView counts,
    const tvm::ffi::TensorView plan,
    const tvm::ffi::TensorView tiles,
    const tvm::ffi::TensorView route_pos) {
  using namespace host;
  auto R = SymbolicSize{"num_routes"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(ids);
  TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(route_pos);
#if NVFP4_EXPERTS_ONE_CHAIN
  TensorMatcher({1024}).with_dtype<int32_t>().with_device(device_).verify(split_table);
#else
  TensorMatcher({512}).with_dtype<int32_t>().with_device(device_).verify(split_table);
#endif
  auto E2 = SymbolicSize{"two_local_experts"};
  TensorMatcher({E2}).with_dtype<int32_t>().with_device(device_).verify(counts);
  const int64_t num_experts = E2.unwrap() / 2;
  TensorMatcher({kPlanWords}).with_dtype<int32_t>().with_device(device_).verify(plan);
  const int n_routes = static_cast<int>(R.unwrap());
#if NVFP4_EXPERTS_ONE_CHAIN
  TensorMatcher({n_routes / 256 + 2 * num_experts, 4}).with_dtype<int32_t>().with_device(device_).verify(tiles);
#else
  TensorMatcher({n_routes / 128 + 2 * num_experts, 4}).with_dtype<int32_t>().with_device(device_).verify(tiles);
#endif
  if (n_routes == 0) return;

  const DLDevice device = device_.unwrap();
  const auto* ids_ptr = static_cast<const int*>(ids.data_ptr());
  const auto* split_ptr = static_cast<const uint32_t*>(split_table.data_ptr());
  auto* counts_ptr = static_cast<int*>(counts.data_ptr());
  auto* plan_ptr = static_cast<int*>(plan.data_ptr());
  auto* tiles_ptr = static_cast<int4*>(tiles.data_ptr());
  auto* pos_ptr = static_cast<int*>(route_pos.data_ptr());
  const int lo = static_cast<int>(local_start);
  with_local_experts(num_experts, [&](auto e) {
    constexpr int E = decltype(e)::value;
    if (n_routes <= kRoutePlanMax) {
      LaunchKernel(1, kRouteThreads, device)(
          route_plan_kernel<E>, ids_ptr, n_routes, lo, split_ptr, plan_ptr, tiles_ptr, pos_ptr);
      return;
    }
    RuntimeDeviceCheck(
        cudaMemsetAsync(counts_ptr, 0, counts.numel() * sizeof(int), LaunchKernel::resolve_device(device)));
    const auto blocks = static_cast<uint32_t>(div_ceil(n_routes, kRouteChunk));
    LaunchKernel(blocks, kRouteThreads, device)(route_count_kernel<E>, ids_ptr, n_routes, lo, counts_ptr);
    LaunchKernel(blocks, kRouteThreads, device)(
        route_scatter_kernel<E>, ids_ptr, n_routes, lo, split_ptr, counts_ptr, plan_ptr, tiles_ptr, pos_ptr);
  });
}

// route for rank `rank` of a replica bank of num_experts = 32 + k slots (k = 1 or 2; n_routes <=
// kRoutePlanMax): rep_table int32 [kGlobalExperts, 3] of (home rank, replica rank or -1, replica slot), with
// 32 experts homed on each rank; expert_counts, if given, int32
// [kGlobalExperts], gets each expert's routes in this call added. Other arguments as route's.
void route_replica(
    const tvm::ffi::TensorView ids,
    int64_t rank,
    const tvm::ffi::TensorView rep_table,
    int64_t num_experts,
    const tvm::ffi::TensorView split_table,
    const tvm::ffi::TensorView plan,
    const tvm::ffi::TensorView tiles,
    const tvm::ffi::TensorView route_pos,
    const tvm::ffi::Optional<tvm::ffi::TensorView> expert_counts) {
  using namespace host;
  auto R = SymbolicSize{"num_routes"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(ids);
  TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(route_pos);
  TensorMatcher({kGlobalExperts, 3}).with_dtype<int32_t>().with_device(device_).verify(rep_table);
#if NVFP4_EXPERTS_ONE_CHAIN
  TensorMatcher({1024}).with_dtype<int32_t>().with_device(device_).verify(split_table);
#else
  TensorMatcher({512}).with_dtype<int32_t>().with_device(device_).verify(split_table);
#endif
  TensorMatcher({kPlanWords}).with_dtype<int32_t>().with_device(device_).verify(plan);
  int* counts_ptr = nullptr;
  if (expert_counts.has_value()) {
    TensorMatcher({kGlobalExperts}).with_dtype<int32_t>().with_device(device_).verify(expert_counts.value());
    counts_ptr = static_cast<int*>(expert_counts.value().data_ptr());
  }
  const int n_routes = static_cast<int>(R.unwrap());
#if NVFP4_EXPERTS_ONE_CHAIN
  TensorMatcher({n_routes / 256 + 2 * num_experts, 4}).with_dtype<int32_t>().with_device(device_).verify(tiles);
#else
  TensorMatcher({n_routes / 128 + 2 * num_experts, 4}).with_dtype<int32_t>().with_device(device_).verify(tiles);
#endif
  RuntimeCheck(n_routes <= kRoutePlanMax, "route_replica takes at most ", kRoutePlanMax, " routes, not ", n_routes);
  RuntimeCheck(0 <= rank && rank < kRanks, "route_replica: rank ", rank, " of ", kRanks);
  if (n_routes == 0) return;

  const DLDevice device = device_.unwrap();
  const auto* ids_ptr = static_cast<const int*>(ids.data_ptr());
  const auto* table_ptr = static_cast<const int*>(rep_table.data_ptr());
  const auto* split_ptr = static_cast<const uint32_t*>(split_table.data_ptr());
  auto* plan_ptr = static_cast<int*>(plan.data_ptr());
  auto* tiles_ptr = static_cast<int4*>(tiles.data_ptr());
  auto* pos_ptr = static_cast<int*>(route_pos.data_ptr());
  RuntimeCheck(num_experts == kHomeExperts + 1 || num_experts == kHomeExperts + 2,
               "muse_spark_nvfp4_experts_replica: a bank of 33 or 34 slots, not ", num_experts);
  LaunchKernel(1, kRouteThreads, device)(
      num_experts == kHomeExperts + 1 ? route_plan_replica_kernel<kHomeExperts + 1>
                                      : route_plan_replica_kernel<kHomeExperts + 2>,
      ids_ptr,
      n_routes,
      static_cast<int>(rank),
      table_ptr,
      split_ptr,
      plan_ptr,
      tiles_ptr,
      pos_ptr,
      counts_ptr);
}

// Each local route's sorted position records its token slot t * kTopK + k for the w2 GEMM's output.
__global__ void __launch_bounds__(kGatherThreads) gather_kernel(
    const bf16_t* __restrict__ x,
    const int* route_pos,  // not __restrict__, so no .nc load: under PDL its writer may still be running
    bf16_t* __restrict__ xs,
    int* __restrict__ out_row) {
  static_assert(kHidden == kGatherThreads * 16, "two 16-byte vectors per thread");
  const int t = blockIdx.x, tid = threadIdx.x;
  int p[kTopK];
  bool any = false;
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    p[k] = route_pos[t * kTopK + k];
    any |= p[k] >= 0;
  }
  if (!any) return;
  const uint4 v0 = *reinterpret_cast<const uint4*>(x + (size_t)t * kHidden + tid * 8);
  const uint4 v1 = *reinterpret_cast<const uint4*>(x + (size_t)t * kHidden + kHidden / 2 + tid * 8);
#pragma unroll
  for (int k = 0; k < kTopK; ++k)
    if (p[k] >= 0) {
      *reinterpret_cast<uint4*>(xs + (size_t)p[k] * kHidden + tid * 8) = v0;
      *reinterpret_cast<uint4*>(xs + (size_t)p[k] * kHidden + kHidden / 2 + tid * 8) = v1;
      if (tid == 0) out_row[p[k]] = t * kTopK + k;
    }
}

// x: BF16 [T, kHidden]. Banks: uint8 [E, chunks, kKSteps, kChunkBytes] for E local experts, with
// 2 * kHidden / 128 (w13) and kHidden / 128 (w2) chunks; scales: BF16 [E]. xs, inter: BF16 [8T, kHidden]
// scratch; out_row: int32 [8T] scratch; out: BF16 [T, 8, kHidden], rows of non-local routes untouched.
void experts(
    const tvm::ffi::TensorView x,
    const tvm::ffi::TensorView route_pos,
    const tvm::ffi::TensorView w13_bank,
    const tvm::ffi::TensorView w13_scale,
    const tvm::ffi::TensorView w2_bank,
    const tvm::ffi::TensorView w2_scale,
    const tvm::ffi::TensorView plan,
    const tvm::ffi::TensorView tiles,
    const tvm::ffi::TensorView xs,
    const tvm::ffi::TensorView inter,
    const tvm::ffi::TensorView out_row,
    const tvm::ffi::TensorView out,
    int64_t num_sms,
    int64_t h_units) {
  using namespace host;
  auto T = SymbolicSize{"num_tokens"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  TensorMatcher({T, kHidden}).with_dtype<bf16_t>().with_device(device_).verify(x);
  const int64_t tokens = T.unwrap();
  const int64_t n_routes = tokens * kTopK;
  TensorMatcher({n_routes}).with_dtype<int32_t>().with_device(device_).verify(route_pos);
  TensorMatcher({n_routes}).with_dtype<int32_t>().with_device(device_).verify(out_row);
  TensorMatcher({n_routes, kHidden}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(xs);
  TensorMatcher({n_routes, kHidden}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(inter);
  TensorMatcher({tokens, kTopK, kHidden}).with_dtype<bf16_t>().with_device(device_).verify(out);
  auto E = SymbolicSize{"num_local_experts"};
  TensorMatcher({E, 2 * kHidden / 128, kKSteps, kChunkBytes})
      .with_dtype<uint8_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(w13_bank);
  TensorMatcher({E, kHidden / 128, kKSteps, kChunkBytes})
      .with_dtype<uint8_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(w2_bank);
  TensorMatcher({E}).with_dtype<bf16_t>().with_device(device_).verify(w13_scale);
  TensorMatcher({E}).with_dtype<bf16_t>().with_device(device_).verify(w2_scale);
  TensorMatcher({kPlanWords}).with_dtype<int32_t>().with_device(device_).verify(plan);
  const int64_t num_experts = E.unwrap();
#if NVFP4_EXPERTS_ONE_CHAIN
  TensorMatcher({n_routes / 256 + 2 * num_experts, 4}).with_dtype<int32_t>().with_device(device_).verify(tiles);
#else
  TensorMatcher({n_routes / 128 + 2 * num_experts, 4}).with_dtype<int32_t>().with_device(device_).verify(tiles);
#endif
  if (tokens == 0) return;

  const DLDevice device = device_.unwrap();
  auto* xs_ptr = static_cast<bf16_t*>(xs.data_ptr());
  auto* out_row_ptr = static_cast<int*>(out_row.data_ptr());
  auto* plan_ptr = static_cast<int*>(plan.data_ptr());
  const auto* tiles_ptr = static_cast<const int4*>(tiles.data_ptr());
  const int grid = static_cast<int>(num_sms);
  const int halves = static_cast<int>(h_units);

  LaunchKernel(static_cast<uint32_t>(tokens), 256, device)(
      gather_kernel,
          static_cast<const bf16_t*>(x.data_ptr()),
          static_cast<const int*>(route_pos.data_ptr()),
          xs_ptr,
          out_row_ptr);
  const auto rows = static_cast<uint64_t>(n_routes);
  launch_gemm<kStagesW13, true>(
      device,
      act_maps(xs_ptr, rows, w13_bank.data_ptr(), num_experts * w13_bank.size(1)),
      w13_bank,
      w13_scale,
      plan_ptr,
      tiles_ptr,
      inter.data_ptr(),
      nullptr,
      grid,
      halves);
  launch_gemm<kStagesW2, false>(
      device,
      act_maps(inter.data_ptr(), rows, w2_bank.data_ptr(), num_experts * w2_bank.size(1)),
      w2_bank,
      w2_scale,
      plan_ptr,
      tiles_ptr,
      out.data_ptr(),
      out_row_ptr,
      grid,
      halves);
}

}  // namespace sglang::nvfp4_experts
