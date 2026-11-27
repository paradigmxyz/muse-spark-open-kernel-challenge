/**
 * \brief Muse Spark router logits for verify/decode batches: out[T, N] = x[T, K] @ (hi + lo)[N, K]^T.
 *
 * x:   [T, K] bf16 (the pre-expert-norm hidden state).
 * w:   [N, K] fp32 row-major, the router weight as MuseSpark1xRouter stores it ([experts, hidden]).
 * out: [T, N] fp32.
 *
 * Each FP32 weight is split in registers into hi = bf16(w) and lo = bf16(w - hi), exactly the halves
 * MuseSpark1xRouter.forward_split2 builds, and both products are accumulated in FP32 by BF16 tensor-core
 * MMAs in one pass (stock runs two cuBLAS GEMMs and an add). The weight is read once, 4 bytes per value.
 *
 * Grid (8, N / kExpertTile, ceil(T / kTokenTile)): the 8 CTAs of a cluster split K; each reduces its
 * warps' partial sums in shared memory, then every CTA adds 1/8 of the tile across the cluster through
 * distributed shared memory in a fixed rank order. No workspace and no atomics, so the result is
 * deterministic and the launch is graph-replayable.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cooperative_groups.h>
#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {

namespace device::muse_router {

inline constexpr int kClusterSize = 8;
inline constexpr int kThreads = 128;
// k per pipeline stage; 4 stages keep about 3 chunks of weights and tokens in flight per CTA.
inline constexpr int kChunk = 64;
inline constexpr int kStages = 4;

template <int kTokenTile, int kWarpsN>
struct Tile {
  static constexpr int kWarps = kThreads / 32;
  static constexpr int kWarpsK = kWarps / kWarpsN;
  static constexpr int kExpertTile = 16 * kWarpsN;
  static constexpr int kMTiles = kTokenTile / 16;
  // Padding keeps the 8-byte weight-fragment loads and the ldmatrix row reads bank-conflict free.
  static constexpr int kWStride = kChunk + 4;  // floats per expert row of a weight stage
  static constexpr int kXStride = kChunk + 8;
  static constexpr int kWStageBytes = kExpertTile * kWStride * 4;
  static constexpr int kStageBytes = kWStageBytes + kTokenTile * kXStride * 2;
  static constexpr int kSmemBytes = kStages * kStageBytes;
  static constexpr int kPartialFloats = kWarpsK * kTokenTile * kExpertTile;
  static_assert(kWarps % kWarpsN == 0 && (kChunk / 16) % kWarpsK == 0);
  static_assert(kTokenTile % 16 == 0 && kStageBytes % 16 == 0);
  static_assert(kPartialFloats * 4 <= kSmemBytes);
  static_assert((kTokenTile * kExpertTile / 4) % kClusterSize == 0);
};

SGL_DEVICE uint32_t smem_addr(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

SGL_DEVICE void cp_async_16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}

SGL_DEVICE void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int kPending>
SGL_DEVICE void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending));
}

SGL_DEVICE void ldmatrix_x4(uint32_t (&a)[4], const void* ptr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
               : "r"(smem_addr(ptr)));
}

SGL_DEVICE void mma_bf16_16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

SGL_DEVICE uint32_t as_u32(__nv_bfloat162 v) {
  return *reinterpret_cast<const uint32_t*>(&v);
}

/// Splits the weights at k and k + 1 into packed BF16 high halves and residual low halves (k in the low 16 bits),
/// rounding like torch: hi = w.to(bf16), lo = (w - hi.float()).to(bf16).
SGL_DEVICE void split_pair(float w0, float w1, uint32_t& hi, uint32_t& lo) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(w0, w1);
  const float2 hf = __bfloat1622float2(h);
  hi = as_u32(h);
  lo = as_u32(__floats2bfloat162_rn(w0 - hf.x, w1 - hf.y));
}

template <int kTokenTile, int kWarpsN, int kHidden, int kExperts>
struct Loader {
  using T = Tile<kTokenTile, kWarpsN>;

  /// Copies one K chunk: kExpertTile weight rows of kChunk floats, and kTokenTile token rows of kChunk bf16.
  /// Token rows past the batch re-read its last row; their outputs are never stored.
  SGL_DEVICE static void load(
      uint8_t* stage,
      const float* __restrict__ w,
      const __nv_bfloat16* __restrict__ x,
      int64_t k0,
      int e0,
      int t0,
      int num_tokens) {
    constexpr int kWGranules = kChunk / 4;
    float* ws = reinterpret_cast<float*>(stage);
    for (int i = threadIdx.x; i < T::kExpertTile * kWGranules; i += kThreads) {
      const int row = i / kWGranules;
      const int col = (i % kWGranules) * 4;
      cp_async_16(ws + row * T::kWStride + col, w + static_cast<int64_t>(e0 + row) * kHidden + k0 + col);
    }
    constexpr int kXGranules = kChunk / 8;
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(stage + T::kWStageBytes);
    for (int i = threadIdx.x; i < kTokenTile * kXGranules; i += kThreads) {
      const int row = i / kXGranules;
      const int col = (i % kXGranules) * 8;
      const int64_t token = min(t0 + row, num_tokens - 1);
      cp_async_16(xs + row * T::kXStride + col, x + token * kHidden + k0 + col);
    }
  }
};

}  // namespace device::muse_router

struct MuseSparkRouterParams {
  const __nv_bfloat16* __restrict__ x;
  const float* __restrict__ w;
  float* __restrict__ out;
  int num_tokens;
};

/**
 * \brief One cluster rank's share of the router GEMM; see the file comment for the decomposition.
 *
 * \tparam kTokenTile Tokens per CTA (multiple of 16).
 * \tparam kWarpsN    Warps along the experts (16 experts each); the other warps split each K chunk.
 * \tparam kHidden    K, the hidden size.
 * \tparam kExperts   N, the number of experts.
 */
template <int kTokenTile, int kWarpsN, int kHidden, int kExperts>
__global__ void __launch_bounds__(device::muse_router::kThreads)
    muse_spark_router_split_bf16_kernel(const __grid_constant__ MuseSparkRouterParams params) {
  using namespace device::muse_router;
  using T = Tile<kTokenTile, kWarpsN>;
  using L = Loader<kTokenTile, kWarpsN, kHidden, kExperts>;
  constexpr int kSplitK = kHidden / kClusterSize;
  constexpr int kNumChunks = kSplitK / kChunk;
  static_assert(kHidden % (kClusterSize * kChunk) == 0 && kNumChunks >= kStages - 1);
  static_assert(kExperts % T::kExpertTile == 0);

  extern __shared__ __align__(16) uint8_t smem[];
  const auto cluster = cooperative_groups::this_cluster();
  const int rank = static_cast<int>(cluster.block_rank());
  const int64_t k_base = static_cast<int64_t>(rank) * kSplitK;
  const int e0 = blockIdx.y * T::kExpertTile;
  const int t0 = blockIdx.z * kTokenTile;
  const int num_tokens = params.num_tokens;

  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int warp_n = warp % kWarpsN;
  const int warp_k = warp / kWarpsN;
  const int g = lane / 4;
  const int c = lane % 4;

  float acc[T::kMTiles][2][4];
#pragma unroll
  for (int m = 0; m < T::kMTiles; ++m)
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int r = 0; r < 4; ++r)
        acc[m][j][r] = 0.0f;

#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    L::load(smem + s * T::kStageBytes, params.w, params.x, k_base + s * kChunk, e0, t0, num_tokens);
    cp_async_commit();
  }

  for (int chunk = 0; chunk < kNumChunks; ++chunk) {
    cp_async_wait<kStages - 2>();
    __syncthreads();
    // Refills the stage every warp finished reading in the previous iteration.
    const int next = chunk + kStages - 1;
    if (next < kNumChunks) {
      L::load(smem + (next % kStages) * T::kStageBytes, params.w, params.x, k_base + next * kChunk, e0, t0, num_tokens);
    }
    cp_async_commit();

    const uint8_t* stage = smem + (chunk % kStages) * T::kStageBytes;
    const float* ws = reinterpret_cast<const float*>(stage);
    const __nv_bfloat16* xs = reinterpret_cast<const __nv_bfloat16*>(stage + T::kWStageBytes);
#pragma unroll
    for (int ks = warp_k; ks < kChunk / 16; ks += T::kWarpsK) {
      // B fragments: column g of n-tile j holds expert 16 * warp_n + 2g + j, whose rows k = 2c, 2c+1 (b0) and
      // 2c+8, 2c+9 (b1) are adjacent floats of that expert's weight row.
      const float* wf = ws + (warp_n * 16 + 2 * g) * T::kWStride + ks * 16 + 2 * c;
      const float2 w0 = *reinterpret_cast<const float2*>(wf);
      const float2 w8 = *reinterpret_cast<const float2*>(wf + 8);
      const float2 v0 = *reinterpret_cast<const float2*>(wf + T::kWStride);
      const float2 v8 = *reinterpret_cast<const float2*>(wf + T::kWStride + 8);
      uint32_t hi[2][2], lo[2][2];
      split_pair(w0.x, w0.y, hi[0][0], lo[0][0]);
      split_pair(w8.x, w8.y, hi[0][1], lo[0][1]);
      split_pair(v0.x, v0.y, hi[1][0], lo[1][0]);
      split_pair(v8.x, v8.y, hi[1][1], lo[1][1]);
#pragma unroll
      for (int m = 0; m < T::kMTiles; ++m) {
        uint32_t a[4];
        ldmatrix_x4(a, xs + (m * 16 + lane % 16) * T::kXStride + ks * 16 + (lane / 16) * 8);
        mma_bf16_16816(acc[m][0], a, hi[0][0], hi[0][1]);
        mma_bf16_16816(acc[m][1], a, hi[1][0], hi[1][1]);
        mma_bf16_16816(acc[m][0], a, lo[0][0], lo[0][1]);
        mma_bf16_16816(acc[m][1], a, lo[1][0], lo[1][1]);
      }
    }
  }
  cp_async_wait<0>();
  __syncthreads();

  // Partial sums [kWarpsK][kTokenTile][kExpertTile]; lane (g, c) owns experts 4c..4c+3 of its warp's 16
  // for tokens g and g + 8 of every m-tile.
  float* partial = reinterpret_cast<float*>(smem);
#pragma unroll
  for (int m = 0; m < T::kMTiles; ++m) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int row = m * 16 + g + 8 * h;
      const float4 v = make_float4(acc[m][0][2 * h], acc[m][1][2 * h], acc[m][0][2 * h + 1], acc[m][1][2 * h + 1]);
      float* dst = partial + (warp_k * kTokenTile + row) * T::kExpertTile + warp_n * 16 + 4 * c;
      *reinterpret_cast<float4*>(dst) = v;
    }
  }
  __syncthreads();
  constexpr int kTileVecs = kTokenTile * T::kExpertTile / 4;
  float4* partial4 = reinterpret_cast<float4*>(partial);
  if constexpr (T::kWarpsK > 1) {
    for (int i = threadIdx.x; i < kTileVecs; i += kThreads) {
      float4 s = partial4[i];
#pragma unroll
      for (int q = 1; q < T::kWarpsK; ++q) {
        const float4 o = partial4[q * kTileVecs + i];
        s.x += o.x;
        s.y += o.y;
        s.z += o.z;
        s.w += o.w;
      }
      partial4[i] = s;
    }
  }

  // Makes every rank's partial tile visible cluster-wide.
  cluster.sync();
  constexpr int kRankVecs = kTileVecs / kClusterSize;
#pragma unroll 1  // one iteration at most (kRankVecs <= kThreads); unrolled, the 16-token build spills
  for (int i = threadIdx.x; i < kRankVecs; i += kThreads) {
    const int v = rank * kRankVecs + i;
    float4 s = cluster.map_shared_rank(partial4, 0)[v];
#pragma unroll
    for (int q = 1; q < kClusterSize; ++q) {
      const float4 o = cluster.map_shared_rank(partial4, q)[v];
      s.x += o.x;
      s.y += o.y;
      s.z += o.z;
      s.w += o.w;
    }
    const int row = (v * 4) / T::kExpertTile;
    const int col = (v * 4) % T::kExpertTile;
    if (t0 + row < num_tokens) {
      *reinterpret_cast<float4*>(params.out + static_cast<int64_t>(t0 + row) * kExperts + e0 + col) = s;
    }
  }
  // Keeps this CTA's shared memory alive until every peer has read it.
  cluster.sync();
}

template <int kTokenTile, int kWarpsN, int kHidden, int kExperts>
struct MuseSparkRouterSplitBf16Gemm {
  /**
   * \brief Launches the router GEMM.
   *
   * \param x   bf16 [T, kHidden], contiguous.
   * \param w   fp32 [kExperts, kHidden], contiguous (the router weight as stored).
   * \param out fp32 [T, kExperts], contiguous.
   */
  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView out) {
    using namespace host;
    using device::muse_router::kClusterSize;
    using device::muse_router::kThreads;
    using Cfg = device::muse_router::Tile<kTokenTile, kWarpsN>;

    auto num_tokens_ = SymbolicSize{"num_tokens"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({num_tokens_, kHidden}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(x);
    TensorMatcher({kExperts, kHidden}).with_dtype<fp32_t>().with_device(device_).ensure_alignment(16).verify(w);
    TensorMatcher({num_tokens_, kExperts}).with_dtype<fp32_t>().with_device(device_).ensure_alignment(16).verify(out);
    const int64_t num_tokens = num_tokens_.unwrap();
    CHECK_HOST(num_tokens >= 1 && num_tokens <= (int64_t{1} << 24)) << "num_tokens out of range: " << num_tokens;

    constexpr auto kernel = muse_spark_router_split_bf16_kernel<kTokenTile, kWarpsN, kHidden, kExperts>;
    [[maybe_unused]] static const bool configured = [kernel] {
      RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg::kSmemBytes));
      cudaLaunchConfig_t config{};
      config.gridDim = dim3(kClusterSize);
      config.blockDim = dim3(kThreads);
      config.dynamicSmemBytes = Cfg::kSmemBytes;
      int max_cluster_size = 0;
      RuntimeDeviceCheck(cudaOccupancyMaxPotentialClusterSize(&max_cluster_size, kernel, &config));
      RuntimeCheck(max_cluster_size >= kClusterSize, "cluster of ", kClusterSize, " CTAs not schedulable");
      return true;
    }();

    const auto params = MuseSparkRouterParams{
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .w = static_cast<const float*>(w.data_ptr()),
        .out = static_cast<float*>(out.data_ptr()),
        .num_tokens = static_cast<int>(num_tokens),
    };
    const dim3 grid(
        kClusterSize, kExperts / Cfg::kExpertTile, static_cast<unsigned>(div_ceil(num_tokens, int64_t{kTokenTile})));
    LaunchKernel(grid, kThreads, device_.unwrap(), Cfg::kSmemBytes)
        .config({.cluster_dim = dim3(kClusterSize, 1, 1)})(kernel, params);
  }
};

}  // namespace sglang
