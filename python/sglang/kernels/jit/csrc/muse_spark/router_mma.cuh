// Full MuseSpark fp32 router logits logits[M, N] = x[M, K] @ w[N, K]^T in one launch (M <= 64), with the
// unsharded router's products: kSplitBf16 (M > 8) bf16 x times hi = bf16(w), lo = bf16(w - hi) split in
// registers; else TF32 products, operands rounded half away like CUTLASS's TF32 GEMMs. Fixed-order fp32
// reduction (deterministic); weights are issued before griddepcontrol.wait.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <type_traits>

namespace sglang {

namespace muse_spark_router_mma {

using namespace device;

constexpr uint32_t kChunkK = 32;  // k per chunk: 4 lanes x 8 elements per row

SGL_DEVICE uint4 ld_stream_16B(const void* ptr) {
  return __ldcs(reinterpret_cast<const uint4*>(ptr));
}

SGL_DEVICE uint4 ld_act_16B(const void* ptr) {
  return __ldcg(reinterpret_cast<const uint4*>(ptr));
}

SGL_DEVICE uint32_t to_tf32(uint32_t bits) {
  uint32_t out;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "f"(__uint_as_float(bits)));
  return out;
}

SGL_DEVICE void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

SGL_DEVICE void mma_tf32(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/// hi = bf16(w) and lo = bf16(w - hi) of two fp32 values, packed with the lower k in the low half.
SGL_DEVICE void split_pair(float w0, float w1, uint32_t& hi, uint32_t& lo) {
  const __nv_bfloat162 h = __floats2bfloat162_rn(w0, w1);
  const float2 hf = __bfloat1622float2(h);
  const __nv_bfloat162 l = __floats2bfloat162_rn(w0 - hf.x, w1 - hf.y);
  hi = *reinterpret_cast<const uint32_t*>(&h);
  lo = *reinterpret_cast<const uint32_t*>(&l);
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

/// \tparam K hidden size; \tparam kSplitBf16 bf16 hi + lo products (else TF32);
/// \tparam kWarpsK warps along K in a CTA; \tparam kSplit CTAs along K (one cluster);
/// \tparam kTiles 8-row tiles of x (M <= 8 * kTiles). One CTA column owns 16 weight rows.
template <uint32_t K, bool kSplitBf16, uint32_t kWarpsK, uint32_t kSplit, uint32_t kTiles, bool kUsePDL>
__global__ void __launch_bounds__(kWarpsK * 32) router_mma_kernel(
    float* __restrict__ out, const void* __restrict__ x, const float* __restrict__ w, uint32_t num_rows, uint32_t n_total) {
  constexpr uint32_t kChunks = K / (kSplit * kWarpsK * kChunkK);  // chunks per warp, all in flight
  static_assert(K % (kSplit * kWarpsK * kChunkK) == 0 && kChunks >= 1 && kChunks <= 4);
  constexpr uint32_t kFrag = kTiles * 4;
  static_assert((kWarpsK + 1) * kFrag * 32 * sizeof(float) <= 48 * 1024, "static shared memory");
  using x_t = std::conditional_t<kSplitBf16, bf16_t, float>;
  constexpr uint32_t kXLoads = 8 * sizeof(x_t) / 16;  // 16-byte loads per row per chunk

  const uint32_t warp_k = threadIdx.x / 32;
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t g = lane / 4;  // row of the A fragment / x row of the B fragment
  const uint32_t c = lane % 4;  // 8-element group within the 32-wide chunk
  const uint32_t split = kSplit == 1 ? 0 : cluster_ctarank();
  const uint32_t n0 = blockIdx.x / kSplit * 16;
  const uint32_t k0 = (split * kWarpsK + warp_k) * (kChunks * kChunkK) + c * 8;

  uint4 wr[kChunks][2][2];
  const float* w_row = w + static_cast<size_t>(n0 + g) * K + k0;
#pragma unroll
  for (uint32_t i = 0; i < kChunks; ++i) {
#pragma unroll
    for (uint32_t r = 0; r < 2; ++r) {
      wr[i][r][0] = ld_stream_16B(w_row + static_cast<size_t>(8 * r) * K + i * kChunkK);
      wr[i][r][1] = ld_stream_16B(w_row + static_cast<size_t>(8 * r) * K + i * kChunkK + 4);
    }
  }
  PDLTriggerSecondary<kUsePDL>();
  PDLWaitPrimary<kUsePDL>();

  float acc[kTiles][4];
#pragma unroll
  for (uint32_t t = 0; t < kTiles; ++t) {
    acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;
  }
  const x_t* x_row[kTiles];
  bool x_valid[kTiles];
#pragma unroll
  for (uint32_t t = 0; t < kTiles; ++t) {
    const uint32_t row = t * 8 + g;
    x_valid[t] = row < num_rows;
    x_row[t] = static_cast<const x_t*>(x) + static_cast<size_t>(x_valid[t] ? row : 0) * K + k0;
  }

#pragma unroll
  for (uint32_t i = 0; i < kChunks; ++i) {
    uint4 xb[kTiles][kXLoads];
#pragma unroll
    for (uint32_t t = 0; t < kTiles; ++t) {
#pragma unroll
      for (uint32_t h = 0; h < kXLoads; ++h) {
        xb[t][h] = x_valid[t] ? ld_act_16B(x_row[t] + i * kChunkK + h * (16 / sizeof(x_t))) : make_uint4(0, 0, 0, 0);
      }
    }
    // Lane (g, c) holds physical k = 8c..8c+7 of the chunk for both operands, so every mma
    // pairs the same k of A and B: same products, fp32 sum order of the mma.
    if constexpr (kSplitBf16) {
      uint32_t hi[2][4], lo[2][4];
#pragma unroll
      for (uint32_t r = 0; r < 2; ++r) {
        const uint4 p = wr[i][r][0], q = wr[i][r][1];
        split_pair(__uint_as_float(p.x), __uint_as_float(p.y), hi[r][0], lo[r][0]);
        split_pair(__uint_as_float(p.z), __uint_as_float(p.w), hi[r][1], lo[r][1]);
        split_pair(__uint_as_float(q.x), __uint_as_float(q.y), hi[r][2], lo[r][2]);
        split_pair(__uint_as_float(q.z), __uint_as_float(q.w), hi[r][3], lo[r][3]);
      }
#pragma unroll
      for (uint32_t t = 0; t < kTiles; ++t) {
        const uint4 b = xb[t][0];
        mma_bf16(acc[t], hi[0][0], hi[1][0], hi[0][1], hi[1][1], b.x, b.y);
        mma_bf16(acc[t], hi[0][2], hi[1][2], hi[0][3], hi[1][3], b.z, b.w);
        mma_bf16(acc[t], lo[0][0], lo[1][0], lo[0][1], lo[1][1], b.x, b.y);
        mma_bf16(acc[t], lo[0][2], lo[1][2], lo[0][3], lo[1][3], b.z, b.w);
      }
    } else {
      uint32_t a[2][8];
#pragma unroll
      for (uint32_t r = 0; r < 2; ++r) {
        const uint4 p = wr[i][r][0], q = wr[i][r][1];
        const uint32_t v[8] = {p.x, p.y, p.z, p.w, q.x, q.y, q.z, q.w};
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) a[r][j] = to_tf32(v[j]);
      }
#pragma unroll
      for (uint32_t t = 0; t < kTiles; ++t) {
        const uint4 p = xb[t][0], q = xb[t][kXLoads - 1];
        const uint32_t v[8] = {p.x, p.y, p.z, p.w, q.x, q.y, q.z, q.w};
#pragma unroll
        for (uint32_t s = 0; s < 4; ++s) {
          mma_tf32(
              acc[t],
              a[0][2 * s],
              a[1][2 * s],
              a[0][2 * s + 1],
              a[1][2 * s + 1],
              to_tf32(v[2 * s]),
              to_tf32(v[2 * s + 1]));
        }
      }
    }
  }

  // Fixed-order reduction: warps along K in index order, then cluster ranks in order.
  __shared__ float s_part[kWarpsK][kFrag][32];
  __shared__ float s_sum[kSplit > 1 ? kFrag : 1][32];
#pragma unroll
  for (uint32_t t = 0; t < kTiles; ++t) {
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      s_part[warp_k][t * 4 + j][lane] = acc[t][j];
    }
  }
  __syncthreads();
  const auto store = [&](uint32_t f, float v) {
    const uint32_t t = f / 4, j = f % 4;
    const uint32_t m = t * 8 + 2 * c + (j & 1);
    const uint32_t n = n0 + g + (j >> 1) * 8;
    if (m < num_rows) out[static_cast<size_t>(m) * n_total + n] = v;
  };
#pragma unroll
  for (uint32_t f = 0; f < kFrag; ++f) {
    if (f % kWarpsK != warp_k) continue;
    float v = s_part[0][f][lane];
#pragma unroll
    for (uint32_t wk = 1; wk < kWarpsK; ++wk) {
      v += s_part[wk][f][lane];
    }
    if constexpr (kSplit > 1) {
      s_sum[f][lane] = v;
    } else {
      store(f, v);
    }
  }
  if constexpr (kSplit > 1) {
    cluster_sync();
#pragma unroll
    for (uint32_t f = 0; f < kFrag; ++f) {
      if (f % (kSplit * kWarpsK) != split * kWarpsK + warp_k) continue;
      float v = split == 0 ? s_sum[f][lane] : ld_peer_f32(&s_sum[f][lane], 0);
#pragma unroll
      for (uint32_t r = 1; r < kSplit; ++r) {
        v += r == split ? s_sum[f][lane] : ld_peer_f32(&s_sum[f][lane], r);
      }
      store(f, v);
    }
    cluster_sync();  // peers keep their shared memory alive until every rank has read it
  }
}

}  // namespace muse_spark_router_mma

template <uint32_t N, uint32_t K, bool kSplitBf16, uint32_t kWarpsK, uint32_t kSplit, uint32_t kTiles, bool kUsePDL>
struct MuseSparkRouterMma {
  static_assert(N % 16 == 0, "N must split into 16-row CTA columns");
  static_assert(kSplit >= 1 && kSplit <= 8, "portable cluster sizes only");

  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView out) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    if constexpr (kSplitBf16) {
      TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
    } else {
      TensorMatcher({M, K}).with_dtype<float>().with_device(device).ensure_alignment(16).verify(x);
    }
    TensorMatcher({N, K}).with_dtype<float>().with_device(device).ensure_alignment(16).verify(w);
    TensorMatcher({M, N}).with_dtype<float>().with_device(device).verify(out);
    const auto num_rows = static_cast<uint32_t>(M.unwrap());
    CHECK_HOST(num_rows >= 1 && num_rows <= 8 * kTiles) << "compiled for at most " << 8 * kTiles << " rows";
    auto launch = LaunchKernel(N / 16 * kSplit, kWarpsK * 32, device.unwrap());
    launch.enable_pdl(kUsePDL);
    if constexpr (kSplit > 1) launch.enable_cluster(dim3(kSplit, 1, 1));
    launch(
        muse_spark_router_mma::router_mma_kernel<K, kSplitBf16, kWarpsK, kSplit, kTiles, kUsePDL>,
        static_cast<float*>(out.data_ptr()),
        x.data_ptr(),
        static_cast<const float*>(w.data_ptr()),
        num_rows,
        N);
  }
};

}  // namespace sglang
