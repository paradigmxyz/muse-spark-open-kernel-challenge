// MuseSpark dense BF16 projections at small token counts (sm_90): out[T, N] = x[T, K] @ w[N, K]^T, the weight
// read once as stored, weight rows on the mma.sync M side, tokens (8 a tile) on N. Each thread cp.asyncs 16 B of
// a w row and the same 8 k of its x row into its own ring slots; one k permutation per 32-wide group on both
// operands pairs w[n][k] with x[t][k]. FP32 accumulation: warp MMAs, then the CTA's K warps in warp order, then
// the cluster's CTAs (split-K over DSMEM) in rank order; one BF16 rounding. No atomics: same bits every call.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <cuda_bf16.h>

#include <tvm/ffi/container/tensor.h>

#include <cooperative_groups.h>
#include <cstdint>

namespace sglang {

namespace muse_spark_dense {

struct DenseGemmParams {
  const bf16_t* __restrict__ x;  // [T, K], row stride x_stride
  const bf16_t* __restrict__ w;  // [N, K]
  bf16_t* __restrict__ out;      // [T, N]
  int64_t x_stride;
  int32_t num_tokens;
};

/// \brief A CTA owns kRows = 16 kMT kWN weight rows over K / kSplit; warp (wn, wk) takes rows wn and 32-wide
/// k groups wk, wk + kWK, ..., kU groups in flight.
template <int kN_, int kK_, int kMT_, int kWN_, int kWK_, int kSplit_, int kNT_, int kU_>
struct DenseTrait {
  static constexpr int kN = kN_;
  static constexpr int kK = kK_;
  static constexpr int kMT = kMT_;
  static constexpr int kWN = kWN_;
  static constexpr int kWK = kWK_;
  static constexpr int kSplit = kSplit_;
  static constexpr int kNT = kNT_;
  static constexpr int kU = kU_;
  static constexpr int kThreads = kWN * kWK * 32;
  static constexpr int kRowsWarp = 16 * kMT;
  static constexpr int kRows = kRowsWarp * kWN;
  static constexpr int kTok = 8 * kNT;
  static constexpr int kKCta = kK / kSplit;
  static constexpr int kGroupsWarp = kKCta / 32 / kWK;
  static constexpr int kTiles = kN / kRows;
  // Row stride of the FP32 partial tiles in shared memory, padded against bank conflicts.
  static constexpr int kLd = kTok + 4;
  static constexpr int kSmemFloats = kWK * kRows * kLd;

  static_assert(kN % kRows == 0 && kK % (kSplit * kWK * 32) == 0);
  static_assert(kGroupsWarp % kU == 0 && kGroupsWarp >= kU);
  static_assert(kSplit >= 1 && kSplit <= 8);
  static_assert(kRows % 2 == 0);
  // Each thread cp.asyncs and reads back its own 16 B chunks (kU groups a stage), so no barrier guards the ring.
  static constexpr int kStages = 4;
  static constexpr int kChunks = 2 * kMT + kNT;
  static constexpr int kStageBytes = kU * kChunks * 512;
  static constexpr int kWarpBytes = kStages * kStageBytes;
  static constexpr int kIters = kGroupsWarp / kU;
  static constexpr int kRingBytes = kWN * kWK * kWarpBytes;
  static constexpr int kSmemBytes = kRingBytes > kSmemFloats * 4 ? kRingBytes : kSmemFloats * 4;
  static_assert(kSmemBytes <= 227 * 1024);
};

SGL_DEVICE uint4 ld_shared_v4(const uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr));
  return v;
}

// The weight bypasses L1 (read once); x stays in L1 for the CTA's other warps.
SGL_DEVICE void cp_async_cg(const uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}

SGL_DEVICE void cp_async_ca_zfill(const uint32_t dst, const void* src, const uint32_t src_bytes) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}

SGL_DEVICE void mma_16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  // volatile keeps every load of a step ahead of its MMAs.
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <typename G, bool kUsePDL>
__global__ void __launch_bounds__(G::kThreads) dense_gemm_kernel(const DenseGemmParams __grid_constant__ p) {
  using namespace device;
  extern __shared__ __align__(16) float part[];

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int wk = warp % G::kWK;
  const int wn = warp / G::kWK;
  const int split = static_cast<int>(blockIdx.x) % G::kSplit;
  const int tile = static_cast<int>(blockIdx.x) / G::kSplit;
  const int g = lane >> 2;
  const int q = lane & 3;
  const int T = p.num_tokens;
  const int64_t k_cta = static_cast<int64_t>(split) * G::kKCta + 8 * q;

  const bf16_t* wrow[G::kMT][2];
#pragma unroll
  for (int mt = 0; mt < G::kMT; ++mt)
#pragma unroll
    for (int h = 0; h < 2; ++h)
      wrow[mt][h] = p.w + static_cast<int64_t>(tile * G::kRows + wn * G::kRowsWarp + mt * 16 + g + 8 * h) * G::kK + k_cta;
  const bf16_t* xrow[G::kNT];
  bool xok[G::kNT];
#pragma unroll
  for (int nt = 0; nt < G::kNT; ++nt) {
    const int t = nt * 8 + g;
    xok[nt] = t < T;
    xrow[nt] = p.x + (xok[nt] ? static_cast<int64_t>(t) * p.x_stride + k_cta : 0);
  }

  float acc[G::kMT][G::kNT][4];
#pragma unroll
  for (int mt = 0; mt < G::kMT; ++mt)
#pragma unroll
    for (int nt = 0; nt < G::kNT; ++nt)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        acc[mt][nt][j] = 0.0f;

  PDLWaitPrimary<kUsePDL>();

  const uint32_t ring = static_cast<uint32_t>(__cvta_generic_to_shared(part)) + warp * G::kWarpBytes + lane * 16;
  const auto issue = [&](const int iter) {
    if (iter < G::kIters) {
      const uint32_t st = ring + (iter % G::kStages) * G::kStageBytes;
#pragma unroll
      for (int u = 0; u < G::kU; ++u) {
        const int koff = ((iter * G::kU + u) * G::kWK + wk) * 32;
        const uint32_t su = st + u * G::kChunks * 512;
#pragma unroll
        for (int mt = 0; mt < G::kMT; ++mt)
#pragma unroll
          for (int h = 0; h < 2; ++h)
            cp_async_cg(su + (2 * mt + h) * 512, wrow[mt][h] + koff);
#pragma unroll
        for (int nt = 0; nt < G::kNT; ++nt)
          cp_async_ca_zfill(su + (2 * G::kMT + nt) * 512, xok[nt] ? xrow[nt] + koff : p.x, xok[nt] ? 16u : 0u);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };
#pragma unroll
  for (int s = 0; s < G::kStages - 1; ++s)
    issue(s);

#pragma unroll 1
  for (int it = 0; it < G::kIters; ++it) {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(G::kStages - 2) : "memory");
    const uint32_t st = ring + (it % G::kStages) * G::kStageBytes;
#pragma unroll
    for (int u = 0; u < G::kU; ++u) {
      const uint32_t su = st + u * G::kChunks * 512;
      uint4 wv[G::kMT][2];
      uint4 xv[G::kNT];
#pragma unroll
      for (int mt = 0; mt < G::kMT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h)
          wv[mt][h] = ld_shared_v4(su + (2 * mt + h) * 512);
#pragma unroll
      for (int nt = 0; nt < G::kNT; ++nt)
        xv[nt] = ld_shared_v4(su + (2 * G::kMT + nt) * 512);
      // k permutation inside the group: MMA step s, register pair j holds k = 8 q + 4 s + 2 j + {0, 1}.
#pragma unroll
      for (int mt = 0; mt < G::kMT; ++mt)
#pragma unroll
        for (int nt = 0; nt < G::kNT; ++nt) {
          const uint4& a = wv[mt][0];
          const uint4& b = wv[mt][1];
          mma_16816(acc[mt][nt], a.x, b.x, a.y, b.y, xv[nt].x, xv[nt].y);
          mma_16816(acc[mt][nt], a.z, b.z, a.w, b.w, xv[nt].z, xv[nt].w);
        }
    }
    // The slot refilled here is the one this thread finished reading in the previous iteration.
    issue(it + G::kStages - 1);
  }
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();

  // part[wk][row][token]: this CTA's per-warp FP32 partials.
#pragma unroll
  for (int mt = 0; mt < G::kMT; ++mt)
#pragma unroll
    for (int nt = 0; nt < G::kNT; ++nt)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = wn * G::kRowsWarp + mt * 16 + g + 8 * h;
        *reinterpret_cast<float2*>(part + (wk * G::kRows + r) * G::kLd + nt * 8 + 2 * q) =
            make_float2(acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]);
      }
  __syncthreads();

  // Fixed-order sum over the CTA's K warps, in place into part[0].
  constexpr int kElems = G::kRows * G::kTok;
  if constexpr (G::kWK > 1) {
    for (int e = static_cast<int>(threadIdx.x); e < kElems; e += G::kThreads) {
      const int r = e % G::kRows;
      const int t = e / G::kRows;
      float s = part[r * G::kLd + t];
#pragma unroll
      for (int w = 1; w < G::kWK; ++w)
        s += part[(w * G::kRows + r) * G::kLd + t];
      part[r * G::kLd + t] = s;
    }
  }

  // Two rows a thread, adjacent in the output row; a CTA of the cluster finalizes 1 / kSplit of the tile.
  constexpr int kPairs = kElems / 2;
  constexpr int kPerRank = (kPairs + G::kSplit - 1) / G::kSplit;
  bf16_t* out = p.out + tile * G::kRows;
  if constexpr (G::kSplit == 1) {
    __syncthreads();
    for (int e = static_cast<int>(threadIdx.x); e < kPairs; e += G::kThreads) {
      const int r = (e % (G::kRows / 2)) * 2;
      const int t = e / (G::kRows / 2);
      if (t < T) {
        const __nv_bfloat162 v = __floats2bfloat162_rn(part[r * G::kLd + t], part[(r + 1) * G::kLd + t]);
        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(t) * G::kN + r) = v;
      }
    }
  } else {
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    cluster.sync();
    const float* peer[G::kSplit];
#pragma unroll
    for (int c = 0; c < G::kSplit; ++c)
      peer[c] = cluster.map_shared_rank(part, c);
    const int lo = split * kPerRank;
    const int hi = lo + kPerRank < kPairs ? lo + kPerRank : kPairs;
    for (int e = lo + static_cast<int>(threadIdx.x); e < hi; e += G::kThreads) {
      const int r = (e % (G::kRows / 2)) * 2;
      const int t = e / (G::kRows / 2);
      if (t < T) {
        float s0 = peer[0][r * G::kLd + t];
        float s1 = peer[0][(r + 1) * G::kLd + t];
#pragma unroll
        for (int c = 1; c < G::kSplit; ++c) {
          s0 += peer[c][r * G::kLd + t];
          s1 += peer[c][(r + 1) * G::kLd + t];
        }
        *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(t) * G::kN + r) = __floats2bfloat162_rn(s0, s1);
      }
    }
    // Peers read this CTA's partials until here.
    cluster.sync();
  }
}

}  // namespace muse_spark_dense

template <int kN, int kK, int kMT, int kWN, int kWK, int kSplit, int kNT, int kU, bool kUsePDL>
struct MuseSparkDenseGemm {
  using G = muse_spark_dense::DenseTrait<kN, kK, kMT, kWN, kWK, kSplit, kNT, kU>;

  /// x [T, K] bf16 (row stride a multiple of 8, T <= 8 kNT), w [N, K] and out [T, N] bf16 contiguous.
  static void run(tvm::ffi::TensorView x, tvm::ffi::TensorView w, tvm::ffi::TensorView out) {
    using namespace host;

    SymbolicSize T{"num_tokens"};
    SymbolicSize XS{"x_stride"};
    SymbolicDevice device_;
    device_.set_options<kDLCUDA>();
    TensorMatcher({T, kK}).with_strides({XS, 1}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(x);
    TensorMatcher({kN, kK}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(w);
    TensorMatcher({T, kN}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(out);

    const int64_t num_tokens = T.unwrap();
    RuntimeCheck(num_tokens <= G::kTok, "dense gemm compiled for at most ", G::kTok, " tokens, got ", num_tokens);
    RuntimeCheck(XS.unwrap() % 8 == 0, "x row stride must be a multiple of 8");
    if (num_tokens == 0) return;

    const auto params = muse_spark_dense::DenseGemmParams{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .w = static_cast<const bf16_t*>(w.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .x_stride = XS.unwrap(),
        .num_tokens = static_cast<int32_t>(num_tokens),
    };
    constexpr auto kernel = muse_spark_dense::dense_gemm_kernel<G, kUsePDL>;
    const uint32_t grid = static_cast<uint32_t>(G::kTiles * G::kSplit);
    if constexpr (G::kSmemBytes > 48 * 1024) {
      static const bool smem_set = [] {
        RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, G::kSmemBytes));
        return true;
      }();
      (void)smem_set;
    }
    if constexpr (kSplit == 1) {
      LaunchKernel(grid, G::kThreads, device_.unwrap(), G::kSmemBytes).config({.use_pdl = kUsePDL})(kernel, params);
    } else {
      LaunchKernel(grid, G::kThreads, device_.unwrap(), G::kSmemBytes)
          .config({.use_pdl = kUsePDL, .cluster_dim = dim3(kSplit, 1, 1)})(kernel, params);
    }
  }
};

}  // namespace sglang
