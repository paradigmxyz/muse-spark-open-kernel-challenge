/**
 * \brief Exact FP32 MuseSpark router logits for decode-sized batches:
 *        out[T, E] = float(x[T, K]) @ w[E, K]^T.
 *
 * x:   [T, K] bf16 (row stride may exceed K), T <= kMaxTokens.
 * w:   [E, K] fp32, the HF linear layout of the router weight.
 * out: [T, E] fp32.
 *
 * Every product and partial sum is an IEEE fp32 operation: each lane runs FMA chains
 * over its 16 k values, a butterfly sums 8 lanes, then the 8 warps of a CTA and the
 * kSplitK CTAs of a cluster are summed in a fixed order. No tensor cores, so this is
 * at least as accurate as cuBLAS in TF32 or BF16-split mode, and deterministic.
 *
 * A cluster of kSplitK CTAs splits K, each CTA owning kExpertsPerCta experts x 1024 k
 * (a logit's bits do not depend on that count, nor on the other rows of w). All of a
 * CTA's 64 KB of weights is requested up front into registers (before the PDL wait),
 * so the 8 MB weight of an 8192 x 256 router streams from HBM in a single wave.
 * Each CTA pushes its partial sums into the shared memory of the CTA owning the token,
 * which adds them up: no global workspace, counters or second launch.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cooperative_groups.h>
#include <cstdint>

namespace sglang {

struct RouterGemmParams {
  const bf16_t* __restrict__ x;
  const fp32_t* __restrict__ w;
  fp32_t* __restrict__ out;
  int64_t x_stride;
  int64_t num_experts;
  uint32_t num_tokens;
};

namespace device::router_gemm {

inline constexpr uint32_t kThreads = 256;
inline constexpr uint32_t kWarps = kThreads / kWarpThreads;
inline constexpr uint32_t kKPerCta = 1024;
inline constexpr uint32_t kKPerWarp = kKPerCta / kWarps;
// Lane (r, c) holds experts r + 4 * i and k = c * 4 + j * 32 (+0..3) of its warp's k slice.
inline constexpr uint32_t kRowGroups = 4;
inline constexpr uint32_t kColGroups = kWarpThreads / kRowGroups;
inline constexpr uint32_t kVecsPerExpert = kKPerWarp / (kColGroups * 4);
// x is staged through shared memory in double-buffered chunks of this many tokens.
inline constexpr uint32_t kChunkTokens = 16;

SGL_DEVICE void cp_async_16B(void* smem_dst, const void* gmem_src) {
  const auto dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(gmem_src) : "memory");
}

SGL_DEVICE void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int kPending>
SGL_DEVICE void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(kPending) : "memory");
}

SGL_DEVICE void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

SGL_DEVICE void cluster_wait() {
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}

/// \brief Halves the live prefix `v[0, kLen)` with lane `c ^ kOffset`, keeping the upper half if `c & kOffset`.
template <uint32_t kLen, uint32_t kOffset, uint32_t N>
SGL_DEVICE void halve_with_partner(float (&v)[N], uint32_t c) {
  constexpr uint32_t kHalf = kLen / 2;
  const bool upper = c & kOffset;
#pragma unroll
  for (uint32_t k = 0; k < kHalf; ++k) {
    const float keep = upper ? v[kHalf + k] : v[k];
    const float send = upper ? v[k] : v[kHalf + k];
    v[k] = keep + __shfl_xor_sync(0xffffffffu, send, kOffset);
  }
}

/// \brief Recursive halving over 8 lanes: lane `c` ends with the 8-lane sum of `v[c]` in `v[0]`.
SGL_DEVICE float reduce_scatter_8(float (&v)[8], uint32_t c) {
  halve_with_partner<8, 4>(v, c);
  halve_with_partner<4, 2>(v, c);
  halve_with_partner<2, 1>(v, c);
  return v[0];
}

}  // namespace device::router_gemm

/**
 * \brief One CTA computes the fp32 partial logits of kExpertsPerCta experts over 1024 k for all tokens.
 *
 * \tparam kHidden  K; the cluster has kHidden / 1024 CTAs along K.
 * \tparam kExpertsPerCta  4, 8 or 16: fewer spread a short w over more SMs.
 * \tparam kUsePDL  Whether to emit the PDL wait/trigger pair.
 */
template <int64_t kHidden, uint32_t kExpertsPerCta, bool kUsePDL>
__global__ void __cluster_dims__(kHidden / device::router_gemm::kKPerCta, 1, 1)
    __launch_bounds__(device::router_gemm::kThreads, 1)
        muse_spark_router_gemm_kernel(const __grid_constant__ RouterGemmParams params) {
  using namespace device;
  using namespace device::router_gemm;
  constexpr uint32_t kSplitK = kHidden / kKPerCta;
  constexpr uint32_t kExpertsPerLane = kExpertsPerCta / kRowGroups;
  // Tokens accumulated between butterflies: 8 sums leave one per lane of the 8.
  constexpr uint32_t kTokensPerIter = kColGroups / kExpertsPerLane;
  static_assert(kExpertsPerCta == kExpertsPerLane * kRowGroups && kTokensPerIter * kExpertsPerLane == kColGroups);
  static_assert(kChunkTokens % kTokensPerIter == 0);

  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t num_tokens = params.num_tokens;
  const uint32_t tokens_per_rank = (num_tokens + kSplitK - 1) / kSplitK;
  const uint32_t chunk_rows = min(num_tokens, kChunkTokens);
  const uint32_t num_chunks = (num_tokens + kChunkTokens - 1) / kChunkTokens;
  // partials: [kSplitK][tokens_per_rank][kExpertsPerCta] fp32, written by the peers.
  // warp_sums: [kWarps][num_tokens][kExpertsPerCta] fp32.
  // x_smem: [min(num_chunks, 2)][kWarps][chunk_rows][kKPerWarp] bf16.
  auto* partials = reinterpret_cast<fp32_t*>(smem);
  auto* warp_sums = partials + kSplitK * tokens_per_rank * kExpertsPerCta;
  auto* x_smem = reinterpret_cast<bf16_t*>(warp_sums + kWarps * num_tokens * kExpertsPerCta);

  const uint32_t warp = threadIdx.x / kWarpThreads;
  const uint32_t lane = threadIdx.x % kWarpThreads;
  const uint32_t c = lane % kColGroups;
  const uint32_t r = lane / kColGroups;
  const uint32_t rank = blockIdx.x;  // gridDim.x is the cluster size
  const int64_t expert0 = static_cast<int64_t>(blockIdx.y) * kExpertsPerCta;
  const int64_t k0 = static_cast<int64_t>(rank) * kKPerCta + warp * kKPerWarp;

  // Peers push into this CTA's shared memory, so it must be running first.
  cluster_arrive_relaxed();

  AlignedVector<fp32_t, 4> w[kExpertsPerLane][kVecsPerExpert];
#pragma unroll
  for (uint32_t i = 0; i < kExpertsPerLane; ++i) {
    const fp32_t* w_row = params.w + (expert0 + r + i * kRowGroups) * kHidden + k0 + c * 4;
#pragma unroll
    for (uint32_t j = 0; j < kVecsPerExpert; ++j) {
      w[i][j].load(w_row, j * kColGroups);
    }
  }

  PDLWaitPrimary<kUsePDL>();

  // Each warp stages only its own k slice of x.
  constexpr uint32_t kCopiesPerRow = kKPerWarp * sizeof(bf16_t) / 16;
  const auto stage = [&](uint32_t chunk) {
    const uint32_t first = chunk * kChunkTokens;
    const uint32_t rows = min(num_tokens - first, kChunkTokens);
    bf16_t* dst = x_smem + ((chunk % 2) * kWarps + warp) * chunk_rows * kKPerWarp;
    for (uint32_t i = lane; i < rows * kCopiesPerRow; i += kWarpThreads) {
      const uint32_t t = i / kCopiesPerRow;
      const uint32_t part = i % kCopiesPerRow;
      cp_async_16B(dst + t * kKPerWarp + part * 8, params.x + (first + t) * params.x_stride + k0 + part * 8);
    }
    cp_async_commit();
  };
  stage(0);

  for (uint32_t chunk = 0; chunk < num_chunks; ++chunk) {
    if (chunk + 1 < num_chunks) {
      stage(chunk + 1);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncwarp();
    const uint32_t first = chunk * kChunkTokens;
    const uint32_t last = min(first + kChunkTokens, num_tokens);
    const bf16_t* x_chunk = x_smem + ((chunk % 2) * kWarps + warp) * chunk_rows * kKPerWarp;
    for (uint32_t t0 = first; t0 < last; t0 += kTokensPerIter) {
      // acc[s * kExpertsPerLane + i]: token t0 + s, expert r + 4 * i. A tail recomputes the last token.
      float acc[kTokensPerIter * kExpertsPerLane] = {};
      const bf16_t* x_rows[kTokensPerIter];
#pragma unroll
      for (uint32_t s = 0; s < kTokensPerIter; ++s) {
        x_rows[s] = x_chunk + (min(t0 + s, last - 1) - first) * kKPerWarp + c * 4;
      }
#pragma unroll
      for (uint32_t j = 0; j < kVecsPerExpert; ++j) {
        float xs[kTokensPerIter][4];
#pragma unroll
        for (uint32_t s = 0; s < kTokensPerIter; ++s) {
          AlignedVector<bf16x2_t, 2> xv;
          xv.load(x_rows[s] + j * kColGroups * 4);
          const auto [x0, x1] = cast<fp32x2_t>(xv[0]);
          const auto [x2, x3] = cast<fp32x2_t>(xv[1]);
          xs[s][0] = x0;
          xs[s][1] = x1;
          xs[s][2] = x2;
          xs[s][3] = x3;
        }
        // Tokens innermost: 8 independent FMA chains.
#pragma unroll
        for (uint32_t e = 0; e < 4; ++e) {
#pragma unroll
          for (uint32_t i = 0; i < kExpertsPerLane; ++i) {
#pragma unroll
            for (uint32_t s = 0; s < kTokensPerIter; ++s) {
              acc[s * kExpertsPerLane + i] = fmaf(xs[s][e], w[i][j][e], acc[s * kExpertsPerLane + i]);
            }
          }
        }
      }
      const float sum = reduce_scatter_8(acc, c);
      const uint32_t t = t0 + c / kExpertsPerLane;
      if (t < last) {
        const uint32_t expert = r + (c % kExpertsPerLane) * kRowGroups;
        warp_sums[(warp * num_tokens + t) * kExpertsPerCta + expert] = sum;
      }
    }
    // The buffer just read is restaged for chunk + 2.
    __syncwarp();
  }
  __syncthreads();

  // Sum the warps (fixed order) and push 4 experts at a time to the CTA owning the token;
  // rank q owns tokens q, q + kSplitK, ... Few, wide DSMEM stores: they are slow.
  cluster_wait();
  const auto cluster = cooperative_groups::this_cluster();
  using vec_t = AlignedVector<fp32_t, 4>;
  constexpr uint32_t kVecsPerToken = kExpertsPerCta / 4;
  for (uint32_t o = threadIdx.x; o < num_tokens * kVecsPerToken; o += kThreads) {
    const uint32_t t = o / kVecsPerToken;
    const uint32_t v = o % kVecsPerToken;
    vec_t sum;
    sum.load(warp_sums + t * kExpertsPerCta, v);
#pragma unroll
    for (uint32_t wi = 1; wi < kWarps; ++wi) {
      vec_t part;
      part.load(warp_sums + (wi * num_tokens + t) * kExpertsPerCta, v);
#pragma unroll
      for (uint32_t e = 0; e < 4; ++e) {
        sum[e] += part[e];
      }
    }
    fp32_t* dst = partials + (rank * tokens_per_rank + t / kSplitK) * kExpertsPerCta;
    sum.store(cluster.map_shared_rank(dst, t % kSplitK), v);
  }

  // Release the pushes above, acquire the ones into this CTA.
  cluster.sync();

  const uint32_t owned = rank < num_tokens ? (num_tokens - rank + kSplitK - 1) / kSplitK : 0;
  for (uint32_t o = threadIdx.x; o < owned * kExpertsPerCta; o += kThreads) {
    const uint32_t tl = o / kExpertsPerCta;
    const uint32_t expert = o % kExpertsPerCta;
    float total = 0.0f;
#pragma unroll
    for (uint32_t q = 0; q < kSplitK; ++q) {
      total += partials[(q * tokens_per_rank + tl) * kExpertsPerCta + expert];
    }
    const int64_t t = static_cast<int64_t>(tl) * kSplitK + rank;
    params.out[t * params.num_experts + expert0 + expert] = total;
  }

  PDLTriggerSecondary<kUsePDL>();
}

/**
 * \brief Host launcher for `muse_spark_router_gemm_kernel`.
 *
 * \tparam kHidden    K, a multiple of 1024 up to 8192 (the portable cluster limit).
 * \tparam kMaxTokens Largest T accepted; sizes the shared memory opt-in.
 * \tparam kUsePDL    Whether to launch with PDL enabled.
 */
template <int64_t kHidden, int64_t kMaxTokens, uint32_t kExpertsPerCta, bool kUsePDL>
struct MuseSparkRouterGemm {
  static constexpr uint32_t kSplitK = kHidden / device::router_gemm::kKPerCta;
  static_assert(kHidden % device::router_gemm::kKPerCta == 0 && kSplitK >= 1 && kSplitK <= 8);
  static_assert(kMaxTokens >= 1);

  static constexpr std::size_t smem_bytes(int64_t num_tokens) {
    using namespace device::router_gemm;
    const auto tokens_per_rank = (num_tokens + kSplitK - 1) / kSplitK;
    const auto chunk_rows = num_tokens < kChunkTokens ? num_tokens : kChunkTokens;
    const auto num_buffers = num_tokens > kChunkTokens ? 2 : 1;
    return (kSplitK * tokens_per_rank + kWarps * num_tokens) * kExpertsPerCta * sizeof(fp32_t) +
           num_buffers * chunk_rows * kKPerCta * sizeof(bf16_t);
  }

  /**
   * \param x   [T, kHidden] bf16, unit inner stride, 16-byte aligned rows.
   * \param w   [E, kHidden] fp32, contiguous, E a multiple of kExpertsPerCta.
   * \param out [T, E] fp32, contiguous.
   */
  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView out) {
    using namespace host;

    auto T = SymbolicSize{"num_tokens"};
    auto E = SymbolicSize{"num_experts"};
    auto x_stride = SymbolicSize{"x_stride"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();

    TensorMatcher({T, kHidden})
        .with_strides({x_stride, 1})
        .with_dtype<bf16_t>()
        .with_device(device_)
        .ensure_alignment(16)
        .verify(x);
    TensorMatcher({E, kHidden}).with_dtype<fp32_t>().with_device(device_).ensure_alignment(16).verify(w);
    TensorMatcher({T, E}).with_dtype<fp32_t>().with_device(device_).verify(out);

    const int64_t num_tokens = T.unwrap();
    const int64_t num_experts = E.unwrap();
    CHECK_HOST(num_tokens >= 1 && num_tokens <= kMaxTokens)
        << "num_tokens must be in [1, " << kMaxTokens << "], got " << num_tokens;
    CHECK_HOST(num_experts % kExpertsPerCta == 0)
        << "num_experts must be a multiple of " << kExpertsPerCta << ", got " << num_experts;

    constexpr auto kernel = muse_spark_router_gemm_kernel<kHidden, kExpertsPerCta, kUsePDL>;
    [[maybe_unused]] static const bool smem_configured = [kernel] {
      RuntimeDeviceCheck(cudaFuncSetAttribute(
          kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes(kMaxTokens))));
      return true;
    }();

    const auto params = RouterGemmParams{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .w = static_cast<const fp32_t*>(w.data_ptr()),
        .out = static_cast<fp32_t*>(out.data_ptr()),
        .x_stride = x_stride.unwrap(),
        .num_experts = num_experts,
        .num_tokens = static_cast<uint32_t>(num_tokens),
    };
    const dim3 grid(kSplitK, static_cast<uint32_t>(num_experts / kExpertsPerCta));
    LaunchKernel(grid, device::router_gemm::kThreads, device_.unwrap(), smem_bytes(num_tokens))
        .enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
