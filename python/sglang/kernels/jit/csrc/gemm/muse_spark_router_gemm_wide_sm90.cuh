// MuseSpark decode router on SM90 for 33 to 256 tokens: logits[T, 256] = x[T, 8192] @
// w[256, 8192]^T in FP32, with x in BF16 and the FP32 weight split into BF16 hi + lo halves.
//
// The weight is read in the tile order made by `pack_router_weight_wide` in
// muse_spark_router_gemm_sm90.py: for each block of 64 experts and each 64-wide K tile, the hi
// tile and then the lo tile, each 64 x 64 BF16 row-major, so one TMA box of 128 rows loads both.
// One cluster of 8 CTAs owns one block of 64 experts and one tile of 64 tokens; each CTA owns
// 16 consecutive K tiles (8 x 16 x 64 = 8192). A producer warp streams weight and x tiles through
// an 8-stage TMA ring and one warpgroup runs m64n64k16 wgmma on them, hi and lo into the same
// FP32 accumulators. Each CTA then pushes the partial sums of token group j (8 tokens) with
// st.async to cluster rank j, which adds the 8 pieces in rank order and stores the logits. The
// summation order is fixed, so results are deterministic.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda.h>
#include <cuda_bf16.h>

#include <cstdint>

namespace sglang {

namespace muse_spark_router_gemm_wide {

inline constexpr int kHidden = 8192;
inline constexpr int kExperts = 256;
inline constexpr int kMaxTokens = 256;
inline constexpr int kTile = 64;
inline constexpr int kClusterSize = 8;
inline constexpr int kStages = 8;
inline constexpr int kKTiles = kHidden / kTile;
inline constexpr int kKTilesPerCta = kKTiles / kClusterSize;
inline constexpr int kRowBlocks = kExperts / kTile;
inline constexpr int kConsumers = 128;
inline constexpr int kThreads = kConsumers + 32;
inline constexpr int kTileBytes = kTile * kTile * 2;
inline constexpr int kWeightStageBytes = 2 * kTileBytes;
inline constexpr int kStageBytes = kWeightStageBytes + kTileBytes;
inline constexpr int kRingBytes = kStages * kStageBytes;
inline constexpr int kRecvBytes = kClusterSize * kConsumers * 16;
// 1024 bytes of slack to align the ring to the 128-byte swizzle's 1024-byte pattern, then the
// ring, the full and empty barriers, the receive barrier (padded to 16) and the receive slots.
inline constexpr int kSmemBytes = 1024 + kRingBytes + 16 * kStages + 16 + kRecvBytes;
inline constexpr int64_t kPackedRows = int64_t{2} * kExperts * kKTiles;
inline constexpr int64_t kPackedElems = kPackedRows * kTile;
inline constexpr int kMaxDevices = 64;

static_assert(kKTilesPerCta >= kStages, "the prologue fills the whole ring");
static_assert(kTile / 8 == kClusterSize, "one 8-token group per cluster rank");

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

__device__ __forceinline__ void mbarrier_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbarrier_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}

__device__ __forceinline__ void mbarrier_wait(uint32_t bar, uint32_t parity) {
  uint32_t done = 0;
  while (!done) {
    asm volatile(
        "{\n.reg .pred p;\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
        "selp.u32 %0, 1, 0, p;\n}"
        : "=r"(done)
        : "r"(bar), "r"(parity)
        : "memory");
  }
}

// The producer waits a whole k-tile of wgmma for a free stage; the suspend hint (in ns) lets the
// thread sleep instead of competing with the consumers for issue slots.
__device__ __forceinline__ void mbarrier_wait_sleep(uint32_t bar, uint32_t parity) {
  uint32_t done = 0;
  while (!done) {
    asm volatile(
        "{\n.reg .pred p;\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n"
        "selp.u32 %0, 1, 0, p;\n}"
        : "=r"(done)
        : "r"(bar), "r"(parity), "r"(10000000)
        : "memory");
  }
}

// Remote st.async completions release at cluster scope, so the receiving wait acquires there.
__device__ __forceinline__ void mbarrier_wait_cluster(uint32_t bar, uint32_t parity) {
  uint32_t done = 0;
  while (!done) {
    asm volatile(
        "{\n.reg .pred p;\n"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
        "selp.u32 %0, 1, 0, p;\n}"
        : "=r"(done)
        : "r"(bar), "r"(parity)
        : "memory");
  }
}

// The initialized barriers must be visible to the cluster and to the async proxy, which
// completes TMA and st.async transactions, before any of those can land on them.
__device__ __forceinline__ void fence_mbarrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

__device__ __forceinline__ void cluster_wait() {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ uint32_t map_to_rank(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}

__device__ __forceinline__ void store_async(uint32_t remote_addr, float4 v, uint32_t remote_bar) {
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 "
      "[%0], {%1, %2, %3, %4}, [%5];"
      :
      : "r"(remote_addr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(remote_bar)
      : "memory");
}

__device__ __forceinline__ void store_local(uint32_t addr, float4 v) {
  asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" ::"r"(addr), "f"(v.x), "f"(v.y),
               "f"(v.z), "f"(v.w)
               : "memory");
}

__device__ __forceinline__ float4 load_local(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "r"(addr)
               : "memory");
  return v;
}

__device__ __forceinline__ void prefetch_tensor_map(const CUtensorMap* map) {
  asm volatile("prefetch.tensormap [%0];" ::"l"(map) : "memory");
}

__device__ __forceinline__ void tma_load_2d(
    uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
      " [%0], [%1, {%3, %4}], [%2];"
      :
      : "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1)
      : "memory");
}

// K-major operand in the 128-byte swizzle that TMA writes: rows of 128 bytes, 8-row groups 1024
// bytes apart.
__device__ __forceinline__ uint64_t wgmma_desc(uint32_t addr) {
  return static_cast<uint64_t>((addr & 0x3FFFF) >> 4) | (uint64_t{1} << 16) |
         (uint64_t{1024 >> 4} << 32) | (uint64_t{1} << 62);
}

__device__ __forceinline__ void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}

// wgmma writes the accumulators asynchronously; this keeps the compiler from moving their reads
// or writes across the fence and wait instructions.
__device__ __forceinline__ void fence_accumulators(float* d) {
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    asm volatile("" : "+f"(d[i])::"memory");
  }
}

__device__ __forceinline__ void wgmma_m64n64k16(float* d, uint64_t desc_a, uint64_t desc_b) {
  asm volatile(
      "{\n.reg .pred p;\n"
      "setp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1, 0, 0;\n}"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
        "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
        "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
        "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]),
        "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(desc_a), "l"(desc_b), "r"(1));
}

// Grid (kRowBlocks * kClusterSize, ceil(T / 64)), clusters of kClusterSize along x. The weight
// map views the packed copy as [kPackedRows, 64] BF16 with 128-row boxes (hi tile then lo tile);
// the x map views x as [T, 8192] with 64 x 64 boxes, and its rows past T read as zeros.
__global__ void __launch_bounds__(kThreads, 1) router_gemm_wide_kernel(
    const __grid_constant__ CUtensorMap wmap,
    const __grid_constant__ CUtensorMap xmap,
    float* __restrict__ out,
    int num_tokens) {
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t ring = (smem_addr(smem) + 1023) & ~1023u;
  const uint32_t full0 = ring + kRingBytes;
  const uint32_t empty0 = full0 + 8 * kStages;
  const uint32_t recv_bar = empty0 + 8 * kStages;
  const uint32_t recv = recv_bar + 16;
  const int tid = threadIdx.x;
  const uint32_t rank = cluster_rank();
  const int row_block = blockIdx.x / kClusterSize;
  const int tok0 = blockIdx.y * kTile;
  const int kt0 = rank * kKTilesPerCta;

  auto issue = [&](int i) {
    const int s = i % kStages;
    const uint32_t stage = ring + s * kStageBytes;
    const uint32_t bar = full0 + 8 * s;
    mbarrier_arrive_expect_tx(bar, kStageBytes);
    tma_load_2d(stage, &wmap, bar, 0, (row_block * kKTiles + kt0 + i) * 2 * kTile);
    tma_load_2d(stage + kWeightStageBytes, &xmap, bar, (kt0 + i) * kTile, tok0);
  };

  if (tid == kConsumers) {
    prefetch_tensor_map(&wmap);
    prefetch_tensor_map(&xmap);
    for (int s = 0; s < kStages; ++s) {
      mbarrier_init(full0 + 8 * s, 1);
      mbarrier_init(empty0 + 8 * s, kConsumers / 32);
    }
    mbarrier_init(recv_bar, 1);
    fence_mbarrier_init();
    mbarrier_arrive_expect_tx(recv_bar, (kClusterSize - 1) * kConsumers * 16);
    for (int i = 0; i < kStages; ++i) {
      issue(i);
    }
  }
  __syncthreads();
  // Pairs with the wait below: no CTA pushes into a peer before the peer's receive barrier is
  // initialized.
  cluster_arrive_relaxed();

  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    acc[i] = 0.0f;
  }
  if (tid >= kConsumers) {
    if (tid == kConsumers) {
      for (int i = kStages; i < kKTilesPerCta; ++i) {
        mbarrier_wait_sleep(empty0 + 8 * (i % kStages), ((i / kStages) - 1) & 1);
        issue(i);
      }
    }
    __syncwarp();
  } else {
    for (int i = 0; i < kKTilesPerCta; ++i) {
      const int s = i % kStages;
      mbarrier_wait(full0 + 8 * s, (i / kStages) & 1);
      const uint32_t a = ring + s * kStageBytes;
      const uint32_t b = a + kWeightStageBytes;
      fence_accumulators(acc);
      wgmma_fence();
#pragma unroll
      for (int kk = 0; kk < kTile / 16; ++kk) {
        wgmma_m64n64k16(acc, wgmma_desc(a + 32 * kk), wgmma_desc(b + 32 * kk));
        wgmma_m64n64k16(acc, wgmma_desc(a + kTileBytes + 32 * kk), wgmma_desc(b + 32 * kk));
      }
      wgmma_commit();
      fence_accumulators(acc);
      // One group stays in flight; the stage read by the group before it is free.
      wgmma_wait<1>();
      if (i > 0 && (tid & 31) == 0) {
        mbarrier_arrive(empty0 + 8 * ((i - 1) % kStages));
      }
    }
    wgmma_wait<0>();
    fence_accumulators(acc);
  }
  cluster_wait();

  if (tid < kConsumers) {
    // acc[4j .. 4j + 3] holds experts r and r + 8, tokens 8j + c and + 1 of this CTA's tile,
    // with r = 16 * warp + (lane >> 2) and c = 2 * (lane & 3).
    const uint32_t slot = recv + (rank * kConsumers + tid) * 16;
#pragma unroll
    for (int j = 0; j < kClusterSize; ++j) {
      const float4 v = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
      if (j == static_cast<int>(rank)) {
        store_local(slot, v);
      } else {
        store_async(map_to_rank(slot, j), v, map_to_rank(recv_bar, j));
      }
    }
    mbarrier_wait_cluster(recv_bar, 0);
    // Every push into this CTA has landed, so peers may exit once all ranks arrive here.
    __syncwarp();
    cluster_arrive_relaxed();
    float4 sum = load_local(recv + tid * 16);
#pragma unroll
    for (int p = 1; p < kClusterSize; ++p) {
      const float4 v = load_local(recv + (p * kConsumers + tid) * 16);
      sum.x += v.x;
      sum.y += v.y;
      sum.z += v.z;
      sum.w += v.w;
    }
    const int lane = tid & 31;
    const int expert = row_block * kTile + (tid >> 5) * 16 + (lane >> 2);
    const int t = tok0 + 8 * rank + 2 * (lane & 3);
    if (t < num_tokens) {
      out[static_cast<size_t>(t) * kExperts + expert] = sum.x;
      out[static_cast<size_t>(t) * kExperts + expert + 8] = sum.z;
    }
    if (t + 1 < num_tokens) {
      out[static_cast<size_t>(t + 1) * kExperts + expert] = sum.y;
      out[static_cast<size_t>(t + 1) * kExperts + expert + 8] = sum.w;
    }
  } else {
    cluster_arrive_relaxed();
  }
  cluster_wait();
}

using EncodeTiledFn = CUresult (*)(
    CUtensorMap*,
    CUtensorMapDataType,
    cuuint32_t,
    void*,
    const cuuint64_t*,
    const cuuint64_t*,
    const cuuint32_t*,
    const cuuint32_t*,
    CUtensorMapInterleave,
    CUtensorMapSwizzle,
    CUtensorMapL2promotion,
    CUtensorMapFloatOOBfill);

// Resolved through the runtime so the module needs no link against libcuda.
inline EncodeTiledFn resolve_encode_tiled() {
  void* fn = nullptr;
  cudaDriverEntryPointQueryResult status;
#if CUDART_VERSION >= 12050
  host::RuntimeDeviceCheck(cudaGetDriverEntryPointByVersion(
      "cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &status));
#else
  host::RuntimeDeviceCheck(
      cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &status));
#endif
  host::RuntimeCheck(
      status == cudaDriverEntryPointSuccess && fn != nullptr, "cuTensorMapEncodeTiled unavailable");
  return reinterpret_cast<EncodeTiledFn>(fn);
}

// A row-major [rows, cols] BF16 map with 64-column, box_rows-row boxes in the 128-byte swizzle.
inline CUtensorMap make_map(const void* base, int64_t rows, int64_t cols, uint32_t box_rows) {
  static const EncodeTiledFn encode = resolve_encode_tiled();
  CUtensorMap map;
  const cuuint64_t dims[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
  const cuuint64_t strides[1] = {static_cast<cuuint64_t>(cols) * 2};
  const cuuint32_t box[2] = {kTile, box_rows};
  const cuuint32_t element_strides[2] = {1, 1};
  const CUresult r = encode(
      &map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      2,
      const_cast<void*>(base),
      dims,
      strides,
      box,
      element_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_64B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(r));
  return map;
}

// The shared memory attribute is set once per device before the first launch, which keeps that
// host call out of CUDA graph capture. The tensor maps are encoded on the host at every launch
// (no device work) and passed by value, so a captured graph keeps the maps of its capture.
inline void launch(
    const void* w_packed, const void* x, float* out, int num_tokens, DLDevice device) {
  static bool configured[kMaxDevices] = {};
  const int id = device.device_id;
  host::RuntimeCheck(id < kMaxDevices, "device id ", id, " out of range");
  if (!configured[id]) {
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(
        router_gemm_wide_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
    configured[id] = true;
  }
  const CUtensorMap wmap = make_map(w_packed, kPackedRows, kTile, 2 * kTile);
  const CUtensorMap xmap = make_map(x, num_tokens, kHidden, kTile);
  const dim3 grid(kRowBlocks * kClusterSize, (num_tokens + kTile - 1) / kTile);
  host::LaunchKernel(grid, dim3(kThreads), device, kSmemBytes)
      .enable_cluster(dim3(kClusterSize))(router_gemm_wide_kernel, wmap, xmap, out, num_tokens);
}

}  // namespace muse_spark_router_gemm_wide

void muse_spark_router_gemm_wide_sm90(
    tvm::ffi::TensorView x,         // [T, 8192] bf16, 1 <= T <= 256, 16-byte aligned
    tvm::ffi::TensorView w_packed,  // [2 * 256 * 8192] bf16 from pack_router_weight_wide
    tvm::ffi::TensorView out) {     // [T, 256] fp32
  using namespace host;
  namespace k = muse_spark_router_gemm_wide;

  SymbolicSize T{"num_tokens"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({T, k::kHidden}).with_dtype<bf16_t>().with_device(device_).verify(x);
  TensorMatcher({k::kPackedElems}).with_dtype<bf16_t>().with_device(device_).verify(w_packed);
  TensorMatcher({T, k::kExperts}).with_dtype<fp32_t>().with_device(device_).verify(out);

  const int num_tokens = static_cast<int>(T.unwrap());
  RuntimeCheck(num_tokens <= k::kMaxTokens, "num_tokens ", num_tokens, " above ", k::kMaxTokens);
  if (num_tokens == 0) {
    return;
  }
  RuntimeCheck(
      reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 &&
          reinterpret_cast<uintptr_t>(w_packed.data_ptr()) % 16 == 0,
      "TMA needs 16-byte aligned x and weight");
  k::launch(
      w_packed.data_ptr(),
      x.data_ptr(),
      static_cast<float*>(out.data_ptr()),
      num_tokens,
      device_.unwrap());
}

}  // namespace sglang
