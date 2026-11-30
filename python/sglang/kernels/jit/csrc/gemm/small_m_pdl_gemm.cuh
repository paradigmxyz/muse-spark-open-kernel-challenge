// bf16 small-M GEMM y[M, N] = x[M, K] @ w[N, K]^T (M <= 64) in one launch: warps (16 weight rows, a K range),
// CTAs and cluster ranks reduce through shared memory and DSMEM in a fixed order, one bf16 rounding; the first
// kRing weight chunks are issued before griddepcontrol.wait. FP32 mma.sync accumulation; each row's result depends only on the
// launch config (K split), not on the other rows.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace small_m_pdl_gemm {

using namespace device;

constexpr uint32_t kChunkK = 32;  // k per chunk: 4 lanes x 8 bf16 (one 16B load per row)

SGL_DEVICE uint4 ld_weight_16B(const bf16_t* ptr) {
  return __ldcs(reinterpret_cast<const uint4*>(ptr));
}

SGL_DEVICE uint4 ld_act_16B(const bf16_t* ptr) {
  return __ldcg(reinterpret_cast<const uint4*>(ptr));
}

/// d += A(16x16, row) * B(16x8, col), bf16 inputs, fp32 accumulate.
SGL_DEVICE void mma_bf16(float (&d)[4], uint4 a_lo, uint4 a_hi, uint32_t b0, uint32_t b1, bool high) {
  const uint32_t a0 = high ? a_lo.z : a_lo.x, a1 = high ? a_hi.z : a_hi.x;
  const uint32_t a2 = high ? a_lo.w : a_lo.y, a3 = high ? a_hi.w : a_hi.y;
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

SGL_DEVICE void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

SGL_DEVICE uint32_t cluster_ctarank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

SGL_DEVICE float ld_peer_f32(const float* local_smem, uint32_t peer) {
  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(local_smem));
  uint32_t remote;
  float v;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(addr), "r"(peer));
  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(remote));
  return v;
}

template <
    uint32_t K,
    uint32_t kWarpsN,
    uint32_t kWarpsK,
    uint32_t kSplit,
    uint32_t kTiles,
    uint32_t kRing,
    uint32_t kRowTiles,
    bool kUsePDL>
__global__ void __launch_bounds__(kWarpsN* kWarpsK * 32) small_m_pdl_gemm_kernel(
    bf16_t* __restrict__ out,
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ w,
    uint32_t num_rows,
    uint32_t n_total) {
  constexpr uint32_t kChunks = K / (kSplit * kWarpsK * kChunkK);  // chunks per warp
  constexpr uint32_t kRingUsed = kRing < kChunks ? kRing : kChunks;
  static_assert(K % (kSplit * kWarpsK * kChunkK) == 0, "K must split into whole 32-wide chunks per warp");
  static_assert(kChunks >= 1);
  constexpr uint32_t kFrag = kRowTiles * kTiles * 4;
  static_assert((kWarpsK + 1) * kWarpsN * kFrag * 32 * sizeof(float) <= 48 * 1024, "static shared memory");

  const uint32_t warp = threadIdx.x / 32;
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t g = lane / 4;  // row of the A fragment / column (x row) of the B fragment
  const uint32_t c = lane % 4;  // 8-element group within the 32-wide chunk
  const uint32_t warp_n = warp % kWarpsN;
  const uint32_t warp_k = warp / kWarpsN;
  const uint32_t split = kSplit == 1 ? 0 : cluster_ctarank();
  const uint32_t tile_n = blockIdx.x / kSplit;
  const uint32_t n0 = (tile_n * kWarpsN + warp_n) * 16 * kRowTiles;
  const uint32_t k0 = (split * kWarpsK + warp_k) * (kChunks * kChunkK) + c * 8;

  const bf16_t* w_row = w + static_cast<size_t>(n0 + g) * K + k0;
  uint4 ring[kRingUsed][kRowTiles][2];
#pragma unroll
  for (uint32_t i = 0; i < kRingUsed; ++i) {
#pragma unroll
    for (uint32_t r = 0; r < kRowTiles; ++r) {
      ring[i][r][0] = ld_weight_16B(w_row + static_cast<size_t>(16 * r) * K + i * kChunkK);
      ring[i][r][1] = ld_weight_16B(w_row + static_cast<size_t>(16 * r + 8) * K + i * kChunkK);
    }
  }
  PDLTriggerSecondary<kUsePDL>();
  PDLWaitPrimary<kUsePDL>();

  float acc[kRowTiles][kTiles][4];
#pragma unroll
  for (uint32_t r = 0; r < kRowTiles; ++r) {
#pragma unroll
    for (uint32_t t = 0; t < kTiles; ++t) {
      acc[r][t][0] = acc[r][t][1] = acc[r][t][2] = acc[r][t][3] = 0.0f;
    }
  }
  const bf16_t* x_row[kTiles];
  bool x_valid[kTiles];
#pragma unroll
  for (uint32_t t = 0; t < kTiles; ++t) {
    const uint32_t row = t * 8 + g;
    x_valid[t] = row < num_rows;
    x_row[t] = x + static_cast<size_t>(x_valid[t] ? row : 0) * K + k0;
  }
  uint4 xb[2][kTiles];
#pragma unroll
  for (uint32_t t = 0; t < kTiles; ++t) {
    xb[0][t] = x_valid[t] ? ld_act_16B(x_row[t]) : make_uint4(0, 0, 0, 0);
  }

#pragma unroll
  for (uint32_t i = 0; i < kChunks; ++i) {
    if (i + 1 < kChunks) {
#pragma unroll
      for (uint32_t t = 0; t < kTiles; ++t) {
        xb[(i + 1) & 1][t] = x_valid[t] ? ld_act_16B(x_row[t] + (i + 1) * kChunkK) : make_uint4(0, 0, 0, 0);
      }
    }
    const uint32_t slot = i % kRingUsed;
    uint4 a[kRowTiles][2];
#pragma unroll
    for (uint32_t r = 0; r < kRowTiles; ++r) {
      a[r][0] = ring[slot][r][0];
      a[r][1] = ring[slot][r][1];
      if (i + kRingUsed < kChunks) {
        ring[slot][r][0] = ld_weight_16B(w_row + static_cast<size_t>(16 * r) * K + (i + kRingUsed) * kChunkK);
        ring[slot][r][1] = ld_weight_16B(w_row + static_cast<size_t>(16 * r + 8) * K + (i + kRingUsed) * kChunkK);
      }
    }
#pragma unroll
    for (uint32_t t = 0; t < kTiles; ++t) {
      const uint4 b = xb[i & 1][t];
#pragma unroll
      for (uint32_t r = 0; r < kRowTiles; ++r) {
        // Lane (g, c) holds physical k = 8c..8c+7 of the chunk for both operands, so both
        // mma steps see the same permutation of k: same products, fp32 sum order of the mma.
        mma_bf16(acc[r][t], a[r][0], a[r][1], b.x, b.y, false);
        mma_bf16(acc[r][t], a[r][0], a[r][1], b.z, b.w, true);
      }
    }
  }

  // Fixed-order reduction: warps along K in index order, then cluster ranks in order. The
  // fragments are spread over every warp of the cluster, so the epilogue is one short pass.
  __shared__ float s_part[kWarpsK][kWarpsN][kFrag][32];
  __shared__ float s_sum[kSplit > 1 ? kWarpsN : 1][kSplit > 1 ? kFrag : 1][32];
#pragma unroll
  for (uint32_t r = 0; r < kRowTiles; ++r) {
#pragma unroll
    for (uint32_t t = 0; t < kTiles; ++t) {
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        s_part[warp_k][warp_n][(r * kTiles + t) * 4 + j][lane] = acc[r][t][j];
      }
    }
  }
  __syncthreads();
  const auto store = [&](uint32_t f, float v) {
    const uint32_t r = f / (kTiles * 4), t = (f / 4) % kTiles, j = f % 4;
    const uint32_t m = t * 8 + 2 * c + (j & 1);
    const uint32_t n = n0 + 16 * r + g + (j >> 1) * 8;
    if (m < num_rows) out[static_cast<size_t>(m) * n_total + n] = cast<bf16_t>(v);
  };
#pragma unroll
  for (uint32_t f = 0; f < kFrag; ++f) {
    if (f % kWarpsK != warp_k) continue;
    float v = s_part[0][warp_n][f][lane];
#pragma unroll
    for (uint32_t wk = 1; wk < kWarpsK; ++wk) {
      v += s_part[wk][warp_n][f][lane];
    }
    if constexpr (kSplit > 1) {
      s_sum[warp_n][f][lane] = v;
    } else {
      store(f, v);
    }
  }
  if constexpr (kSplit > 1) {
    cluster_sync();
#pragma unroll
    for (uint32_t f = 0; f < kFrag; ++f) {
      if (f % (kSplit * kWarpsK) != split * kWarpsK + warp_k) continue;
      float part[kSplit];
#pragma unroll
      for (uint32_t r = 0; r < kSplit; ++r) {
        part[r] = r == split ? s_sum[warp_n][f][lane] : ld_peer_f32(&s_sum[warp_n][f][lane], r);
      }
      float v = part[0];
#pragma unroll
      for (uint32_t r = 1; r < kSplit; ++r) {
        v += part[r];
      }
      store(f, v);
    }
    cluster_sync();  // peers keep their shared memory alive until every rank has read it
  }
}

}  // namespace small_m_pdl_gemm

template <
    uint32_t N,
    uint32_t K,
    uint32_t kWarpsN,
    uint32_t kWarpsK,
    uint32_t kSplit,
    uint32_t kTiles,
    uint32_t kRing,
    uint32_t kRowTiles,
    bool kUsePDL>
struct SmallMPdlGemm {
  static_assert(N % (16 * kRowTiles * kWarpsN) == 0, "N must split into whole CTA row tiles");
  static_assert(kSplit >= 1 && kSplit <= 8, "portable cluster sizes only");

  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView out) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
    TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(w);
    TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).verify(out);
    const auto num_rows = static_cast<uint32_t>(M.unwrap());
    CHECK_HOST(num_rows >= 1 && num_rows <= 8 * kTiles) << "compiled for at most " << 8 * kTiles << " rows";
    constexpr uint32_t kBlocks = N / (16 * kRowTiles * kWarpsN) * kSplit;
    auto launch = LaunchKernel(kBlocks, kWarpsN * kWarpsK * 32, device.unwrap());
    launch.enable_pdl(kUsePDL);
    if constexpr (kSplit > 1) launch.enable_cluster(dim3(kSplit, 1, 1));
    launch(
        small_m_pdl_gemm::small_m_pdl_gemm_kernel<K, kWarpsN, kWarpsK, kSplit, kTiles, kRing, kRowTiles, kUsePDL>,
        static_cast<bf16_t*>(out.data_ptr()),
        static_cast<const bf16_t*>(x.data_ptr()),
        static_cast<const bf16_t*>(w.data_ptr()),
        num_rows,
        N);
  }
};

}  // namespace sglang
