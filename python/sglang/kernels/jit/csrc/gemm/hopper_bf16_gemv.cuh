#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

using namespace device;

// Single-token (M=1) bf16 GEMV tuned for Hopper decode: y[N] = W[N,K] @ x[K].
//
// Layout: one warp computes kRows consecutive output rows; the activation
// vector is staged once in static shared memory and reused by every warp;
// weights are streamed with evict-first loads (read exactly once). All
// reductions happen in registers + one warp shuffle tree, so there is no
// split-K fixup kernel. Weight traffic dominates (N*K*2 bytes), so the
// design goal is simply maximum sustained DRAM read bandwidth.

constexpr uint32_t kGemvVecSize = 16 / sizeof(bf16_t);  // 8 bf16 per 16B load

__device__ __forceinline__ float dot8_f32(const float4 wv, const float4 xv) {
  const bf16x2_t* w2 = reinterpret_cast<const bf16x2_t*>(&wv);
  const bf16x2_t* x2 = reinterpret_cast<const bf16x2_t*>(&xv);
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const auto [w0, w1] = cast<fp32x2_t>(w2[i]);
    const auto [x0, x1] = cast<fp32x2_t>(x2[i]);
    acc = fmaf(w0, x0, acc);
    acc = fmaf(w1, x1, acc);
  }
  return acc;
}

template <uint32_t N, uint32_t K, uint32_t kRows, uint32_t kUnroll, uint32_t kNumWarps, bool kUsePDL>
__global__ void __launch_bounds__(kNumWarps * 32)
    hopper_bf16_gemv_kernel(bf16_t* __restrict__ out, const bf16_t* __restrict__ x, const bf16_t* __restrict__ w) {
  __shared__ bf16_t sx[K];

  PDLTriggerSecondary<kUsePDL>();
  const uint32_t tid = threadIdx.x;
  PDLWaitPrimary<kUsePDL>();
  for (uint32_t i = tid * kGemvVecSize; i < K; i += kNumWarps * 32 * kGemvVecSize) {
    *reinterpret_cast<float4*>(sx + i) = *reinterpret_cast<const float4*>(x + i);
  }
  __syncthreads();

  const uint32_t warp = tid / 32;
  const uint32_t lane = tid % 32;
  const uint32_t r0 = (blockIdx.x * kNumWarps + warp) * kRows;
  if (r0 >= N) {
    return;
  }

  float acc[kRows];
#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
    acc[r] = 0.0f;
  }

  constexpr uint32_t kStep = 32 * kGemvVecSize * kUnroll;
  if (r0 + kRows <= N) {
    for (uint32_t k = lane * kGemvVecSize * kUnroll; k < K; k += kStep) {
      float4 xv[kUnroll];
#pragma unroll
      for (uint32_t u = 0; u < kUnroll; ++u) {
        xv[u] = *reinterpret_cast<const float4*>(sx + k + u * kGemvVecSize);
      }
#pragma unroll
      for (uint32_t r = 0; r < kRows; ++r) {
        const bf16_t* wr = w + static_cast<size_t>(r0 + r) * K + k;
        float4 wv[kUnroll];
#pragma unroll
        for (uint32_t u = 0; u < kUnroll; ++u) {
          wv[u] = __ldcs(reinterpret_cast<const float4*>(wr + u * kGemvVecSize));
        }
#pragma unroll
        for (uint32_t u = 0; u < kUnroll; ++u) {
          acc[r] += dot8_f32(wv[u], xv[u]);
        }
      }
    }
  } else {
    // Tail block: guard each row (only reached when N % (kRows*kNumWarps) != 0).
    for (uint32_t k = lane * kGemvVecSize * kUnroll; k < K; k += kStep) {
#pragma unroll
      for (uint32_t r = 0; r < kRows; ++r) {
        if (r0 + r < N) {
          const bf16_t* wr = w + static_cast<size_t>(r0 + r) * K + k;
#pragma unroll
          for (uint32_t u = 0; u < kUnroll; ++u) {
            float4 wv = __ldcs(reinterpret_cast<const float4*>(wr + u * kGemvVecSize));
            float4 xv = *reinterpret_cast<const float4*>(sx + k + u * kGemvVecSize);
            acc[r] += dot8_f32(wv, xv);
          }
        }
      }
    }
  }

#pragma unroll
  for (uint32_t r = 0; r < kRows; ++r) {
#pragma unroll
    for (uint32_t off = 16; off > 0; off >>= 1) {
      acc[r] += __shfl_down_sync(0xffffffff, acc[r], off);
    }
  }
  if (lane == 0) {
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) {
      if (r0 + r < N) {
        out[r0 + r] = cast<bf16_t>(acc[r]);
      }
    }
  }
}

template <uint32_t N, uint32_t K, uint32_t kRows, uint32_t kUnroll, uint32_t kNumWarps, bool kUsePDL>
struct HopperBf16GemvKernel {
  static_assert(
      kUnroll == 1 ? (K % kGemvVecSize == 0) : (K % (32 * kGemvVecSize * kUnroll) == 0),
      "K must be 16B-aligned (kUnroll==1) or cover full unrolled warp strides");
  static_assert(K * sizeof(bf16_t) <= 48 * 1024, "activation row must fit static shared memory");

  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView out) {
    using namespace host;

    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({1, K}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device).verify(w);
    TensorMatcher({1, N}).with_dtype<bf16_t>().with_device(device).verify(out);

    constexpr uint32_t kRowsPerBlock = kRows * kNumWarps;
    constexpr uint32_t kNumBlocks = (N + kRowsPerBlock - 1) / kRowsPerBlock;
    LaunchKernel(kNumBlocks, kNumWarps * 32, device.unwrap())
        .enable_pdl(kUsePDL)(
            hopper_bf16_gemv_kernel<N, K, kRows, kUnroll, kNumWarps, kUsePDL>,
            static_cast<bf16_t*>(out.data_ptr()),
            static_cast<const bf16_t*>(x.data_ptr()),
            static_cast<const bf16_t*>(w.data_ptr()));
  }
};

// Decode-sized bf16 GEMM: out[M, N] = x[M, K] @ w[N, K]^T, M <= 8 * kTokenTiles, with fp32
// accumulation on m16n8k16 MMAs. Like the GEMV above it is a weight stream, laid out for
// DRAM throughput: the weight is A (16 rows x 16 K), x^T is B (16 K x 8 tokens), and a lane
// loads 16 bytes of a weight row straight into its A fragment, which permutes K inside a
// 32-wide slice; x is loaded with the same permutation. A CTA owns kRowTiles * 16 weight
// rows; its warps interleave along K in steps of kSlices slices, keep kDepth steps of loads
// in flight, and sum their partials through shared memory in warp order. The first weight
// loads precede the PDL wait: no kernel in flight may write w. x is read only after it.

struct DecodeGemmParams {
  bf16_t* __restrict__ out;  // [M, N]
  const bf16_t* __restrict__ x;
  const bf16_t* __restrict__ w;
  int64_t stride_x;  // row stride of x, in elements
  int64_t stride_out;  // row stride of out, in elements
  uint32_t m;
  uint32_t k;
};

SGL_DEVICE void mma_bf16_16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// This 16-byte load skips L1 (a weight is read once) and hints a 256-byte L2 prefetch.
SGL_DEVICE uint4 ld_stream_u4(const bf16_t* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

template <uint32_t kRowTiles, uint32_t kTokenTiles, uint32_t kWarps, uint32_t kSlices, uint32_t kDepth, bool kUsePDL>
__global__ void __launch_bounds__(kWarps * 32)
    hopper_bf16_decode_gemm_kernel(const DecodeGemmParams p) {
  constexpr uint32_t kChunk = 32 * kSlices;  // K per warp step
  constexpr uint32_t kStride = kWarps * kChunk;  // K per CTA step
  constexpr uint32_t kAcc = kRowTiles * kTokenTiles * 4;
  __shared__ float partial[kWarps][kAcc][32];

  const uint32_t lane = threadIdx.x % 32;
  const uint32_t warp = threadIdx.x / 32;
  const uint32_t g = lane / 4;  // weight row in the tile (and +8); token in each token tile
  const uint32_t t = lane % 4;  // 8 consecutive K of each 32-wide slice
  const uint32_t n0 = blockIdx.x * kRowTiles * 16;
  const uint32_t steps = p.k / kStride;

  const bf16_t* w_lane = p.w + size_t(n0 + g) * p.k + warp * kChunk + t * 8;
  const size_t w_half = size_t(8) * p.k;  // row g -> row g + 8
  const size_t w_tile = size_t(16) * p.k;  // next 16-row tile

  uint4 wv[kDepth][kRowTiles][2][kSlices];
  const auto load_w = [&](uint4 (&dst)[kRowTiles][2][kSlices], uint32_t step) {
    const bf16_t* src = w_lane + size_t(step) * kStride;
#pragma unroll
    for (uint32_t r = 0; r < kRowTiles; ++r) {
#pragma unroll
      for (uint32_t half = 0; half < 2; ++half) {
#pragma unroll
        for (uint32_t h = 0; h < kSlices; ++h) {
          dst[r][half][h] = ld_stream_u4(src + r * w_tile + half * w_half + h * 32);
        }
      }
    }
  };
#pragma unroll
  for (uint32_t d = 0; d < kDepth; ++d) {
    if (d < steps) load_w(wv[d], d);
  }

  PDLWaitPrimary<kUsePDL>();
  PDLTriggerSecondary<kUsePDL>();

  // Tokens past M re-read row M - 1, so no load leaves x, and are never stored.
  const bf16_t* x_lane[kTokenTiles];
#pragma unroll
  for (uint32_t j = 0; j < kTokenTiles; ++j) {
    const uint32_t token = j * 8 + g;
    const uint32_t x_row = token < p.m ? token : p.m - 1;
    x_lane[j] = p.x + int64_t(x_row) * p.stride_x + warp * kChunk + t * 8;
  }
  uint4 xv[kDepth][kTokenTiles][kSlices];
  const auto load_x = [&](uint4 (&dst)[kTokenTiles][kSlices], uint32_t step) {
#pragma unroll
    for (uint32_t j = 0; j < kTokenTiles; ++j) {
#pragma unroll
      for (uint32_t h = 0; h < kSlices; ++h) {
        dst[j][h] = __ldg((const uint4*)(x_lane[j] + size_t(step) * kStride + h * 32));
      }
    }
  };
#pragma unroll
  for (uint32_t d = 0; d < kDepth; ++d) {
    if (d < steps) load_x(xv[d], d);
  }

  float acc[kRowTiles][kTokenTiles][4];
#pragma unroll
  for (uint32_t r = 0; r < kRowTiles; ++r) {
#pragma unroll
    for (uint32_t j = 0; j < kTokenTiles; ++j) {
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        acc[r][j][i] = 0.0f;
      }
    }
  }

  for (uint32_t s0 = 0; s0 < steps; s0 += kDepth) {
#pragma unroll
    for (uint32_t d = 0; d < kDepth; ++d) {
      const uint32_t step = s0 + d;
      if (step < steps) {
#pragma unroll
        for (uint32_t h = 0; h < kSlices; ++h) {
#pragma unroll
          for (uint32_t s = 0; s < 2; ++s) {
#pragma unroll
            for (uint32_t r = 0; r < kRowTiles; ++r) {
              const uint32_t* lo = (const uint32_t*)(&wv[d][r][0][h]);
              const uint32_t* hi = (const uint32_t*)(&wv[d][r][1][h]);
              const uint32_t a[4] = {lo[2 * s], hi[2 * s], lo[2 * s + 1], hi[2 * s + 1]};
#pragma unroll
              for (uint32_t j = 0; j < kTokenTiles; ++j) {
                const uint32_t* xr = (const uint32_t*)(&xv[d][j][h]);
                const uint32_t b[2] = {xr[2 * s], xr[2 * s + 1]};
                mma_bf16_16816(acc[r][j], a, b);
              }
            }
          }
        }
        if (step + kDepth < steps) {
          load_w(wv[d], step + kDepth);
          load_x(xv[d], step + kDepth);
        }
      }
    }
  }

#pragma unroll
  for (uint32_t r = 0; r < kRowTiles; ++r) {
#pragma unroll
    for (uint32_t j = 0; j < kTokenTiles; ++j) {
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        partial[warp][(r * kTokenTiles + j) * 4 + i][lane] = acc[r][j][i];
      }
    }
  }
  __syncthreads();
  // Row and token of each sum follow the m16n8k16 C fragment layout.
  for (uint32_t idx = threadIdx.x; idx < kAcc * 32; idx += kWarps * 32) {
    const uint32_t a = idx / 32;
    const uint32_t l = idx % 32;
    const uint32_t i = a % 4;
    const uint32_t j = (a / 4) % kTokenTiles;
    const uint32_t r = a / (4 * kTokenTiles);
    const uint32_t token = 8 * j + 2 * (l % 4) + (i & 1);
    if (token >= p.m) {
      continue;
    }
    float sum = 0.0f;
#pragma unroll
    for (uint32_t wi = 0; wi < kWarps; ++wi) {
      sum += partial[wi][a][l];
    }
    const uint32_t row = n0 + r * 16 + l / 4 + (i >= 2 ? 8 : 0);
    p.out[int64_t(token) * p.stride_out + row] = cast<bf16_t>(sum);
  }
}

template <uint32_t kRowTiles, uint32_t kTokenTiles, uint32_t kWarps, uint32_t kSlices, uint32_t kDepth, bool kUsePDL>
struct HopperBf16DecodeGemmKernel {
  static constexpr uint32_t kMaxM = 8 * kTokenTiles;
  static_assert(kRowTiles >= 1 && kTokenTiles >= 1 && kWarps >= 1 && kSlices >= 1 && kDepth >= 1, "empty tile");
  static_assert(kWarps * kRowTiles * kTokenTiles * 4 * 32 * sizeof(float) <= 48 * 1024, "partials exceed static smem");

  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView out) {
    using namespace host;

    auto M = SymbolicSize{"num_tokens"};
    auto N = SymbolicSize{"out_features"};
    auto K = SymbolicSize{"in_features"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device).verify(w);
    TensorMatcher({M, N}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(device).verify(out);
    const auto m = uint32_t(M.unwrap());
    const auto n = uint32_t(N.unwrap());
    const auto k = uint32_t(K.unwrap());
    if (m == 0) return;
    CHECK_HOST(m <= kMaxM) << "decode GEMM takes up to " << kMaxM << " rows, got " << m;
    CHECK_HOST(n % (kRowTiles * 16) == 0) << "N=" << n << " must be a multiple of " << kRowTiles * 16;
    CHECK_HOST(k % (kWarps * kSlices * 32) == 0) << "K=" << k << " must be a multiple of " << kWarps * kSlices * 32;
    CHECK_HOST(x.stride(0) % 8 == 0) << "x rows must be 16-byte aligned, got stride " << x.stride(0);
    CHECK_HOST(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0) << "x must be 16-byte aligned";
    CHECK_HOST(reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0) << "w must be 16-byte aligned";

    const auto params = DecodeGemmParams{
        .out = (bf16_t*)(out.data_ptr()),
        .x = (const bf16_t*)(x.data_ptr()),
        .w = (const bf16_t*)(w.data_ptr()),
        .stride_x = int64_t(x.stride(0)),
        .stride_out = int64_t(out.stride(0)),
        .m = m,
        .k = k,
    };
    LaunchKernel(n / (kRowTiles * 16), kWarps * 32, device.unwrap())
        .enable_pdl(kUsePDL)(
            hopper_bf16_decode_gemm_kernel<kRowTiles, kTokenTiles, kWarps, kSlices, kDepth, kUsePDL>, params);
  }
};

}  // namespace sglang
