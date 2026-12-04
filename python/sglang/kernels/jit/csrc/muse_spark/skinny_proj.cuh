/**
 * \brief Skinny dense projections for Muse Spark decode / verify (M <= 32 tokens).
 *
 * Derived from the OKC 2026 kernel-track projection kernels of team adamleex
 * (github.com/adamleex okc-2026-muse-kernels, muse_bf16_proj.py, Apache-2.0), which
 * build on alygg77/okc-muse-spark-kernels (Apache-2.0), on vjeux/okc-2026
 * ("Portions Copyright vjeux, licensed under the Apache License 2.0") and on
 * NathenFernandes/muse-bf16-proj (MIT, Copyright (c) 2026 Nathen Fernandes). The
 * ideas kept: swapped-operand mma.sync.m16n8k16 GEMV / GEMM (weight rows are the
 * MMA's M dimension, the <= 32 tokens its N dimension), every weight byte streamed
 * once from HBM straight into registers, split-K over warps (fixed-order
 * shared-memory sum) and over CTAs (FP32 partials and a self-resetting counter: the
 * last CTA of a row block sums the partials in a fixed order), and an FP32 FMA GEMV
 * for the FP32 router.
 *
 * Changed for serving (none of the kernel-track shortcuts remain):
 *  - the checkpoint's own row-major [N, K] weight is read; there is no repacked,
 *    fragment-ordered or 12-bit compressed copy and no escape table;
 *  - every partial sum stays FP32 (no BF16 split-K partials, no TMA BF16 reduce);
 *  - no L2 persistence / evict_last pinning, no cuBLASLt, no clusters or mbarriers;
 *  - the router keeps FP32 weights and activations (no hi + lo split).
 * Only SM80 PTX is used (mma.sync, ld.global.cs / .ca), so it also runs on A100;
 * on SM90 the launch is programmatic-dependent (PDL): the first weight stages are
 * requested before griddepcontrol.wait, and nothing upstream is read before it.
 * x is the previous kernel's output, so it is read with ordinary coherent loads
 * (ld.global.ca: cached in L1, so a CTA's warps share it), never ld.global.nc:
 * under PDL this kernel is already running while the previous kernel writes x,
 * and the compiler treats ld.global.nc as an invariant load that it may issue
 * before griddepcontrol.wait.
 *
 * bf16: out[M, N] (bf16) = x[M, K] (bf16) @ w[N, K]^T (bf16), FP32 accumulation.
 * fp32: out[M, N] (fp32) = x[M, K] (fp32) @ w[N, K]^T (fp32), FP32 FMA.
 *
 * K order inside one 32-wide K step: thread t of an MMA group loads the 8
 * consecutive elements [8t, 8t + 8) of its weight rows and of its token's x row
 * with one 16-byte load each, and feeds elements 0-3 to the first m16n8k16 and
 * 4-7 to the second. A dot product does not depend on the order of its K terms,
 * so permuting K identically in A and B gives the same products; each output is a
 * sum of exact BF16 x BF16 products accumulated in FP32 by the tensor cores.
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace muse_skinny {

// D += A * B for one m16n8k16 tile: BF16 inputs, FP32 accumulators.
__device__ __forceinline__ void
mma_bf16_m16n8k16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// One register stage: kUnroll 32-wide K steps of weight rows g (lo) and g + 8 (hi).
// Weights are read once per call, so they are loaded evict-first (ld.global.cs).
template <int kUnroll>
__device__ __forceinline__ void
load_weight_stage(uint4 (&lo)[kUnroll], uint4 (&hi)[kUnroll], const bf16_t* w_lo, const bf16_t* w_hi, int k) {
#pragma unroll
  for (int u = 0; u < kUnroll; ++u) {
    lo[u] = __ldcs(reinterpret_cast<const uint4*>(w_lo + k + 32 * u));
    hi[u] = __ldcs(reinterpret_cast<const uint4*>(w_hi + k + 32 * u));
  }
}

// The MMAs of one register stage. x is the previous kernel's output: coherent
// loads (see the header), never the read-only path; padding tokens (>= M) contribute zeros.
template <int kTileTokens, int kUnroll>
__device__ __forceinline__ void mma_stage(
    float (&acc)[kTileTokens][4],
    const uint4 (&lo)[kUnroll],
    const uint4 (&hi)[kUnroll],
    const bf16_t* const (&x_row)[kTileTokens],
    const bool (&x_ok)[kTileTokens],
    int k) {
#pragma unroll
  for (int u = 0; u < kUnroll; ++u) {
#pragma unroll
    for (int mt = 0; mt < kTileTokens; ++mt) {
      uint4 xv = make_uint4(0u, 0u, 0u, 0u);
      if (x_ok[mt]) {
        xv = __ldca(reinterpret_cast<const uint4*>(x_row[mt] + k + 32 * u));
      }
      // A fragment registers: (row g, k 0-1), (row g + 8, k 0-1), (row g, k 2-3),
      // (row g + 8, k 2-3) of this thread's 8-element K slice; B: (k 0-1), (k 2-3).
      mma_bf16_m16n8k16(acc[mt], lo[u].x, hi[u].x, lo[u].y, hi[u].y, xv.x, xv.y);
      mma_bf16_m16n8k16(acc[mt], lo[u].z, hi[u].z, lo[u].w, hi[u].w, xv.z, xv.w);
    }
  }
}

struct Bf16Params {
  const bf16_t* __restrict__ x;
  const bf16_t* __restrict__ w;
  bf16_t* __restrict__ out;
  float* __restrict__ partials;  // [kSplitK, 8 * kTileTokens, n], used when kSplitK > 1
  int* __restrict__ counters;    // [n / kRows], zero between calls, used when kSplitK > 1
  int num_tokens;
  int n;
};

/**
 * Grid (n / (16 * kRowWarps), kSplitK); block kRowWarps * kKWarps warps.
 * Warp (wr, wk) owns weight rows [16 wr, 16 wr + 16) of the CTA's row block and
 * the wk-th 1 / kKWarps of the CTA's K range. Its FP32 accumulators are summed
 * over wk in shared memory in a fixed order; with kSplitK > 1 each CTA stores
 * that FP32 sum as its partial and the last CTA of the row block adds the
 * kSplitK partials in split order and rounds once to BF16.
 */
template <int kTileTokens, int kRowWarps, int kKWarps, int kUnroll, int kSplitK, int kK, bool kUsePDL>
__global__ void __launch_bounds__(kRowWarps* kKWarps * 32, 512 / (kRowWarps * kKWarps * 32))
    skinny_bf16_kernel(const __grid_constant__ Bf16Params p) {
  constexpr int kThreads = kRowWarps * kKWarps * 32;
  constexpr int kRows = 16 * kRowWarps;
  constexpr int kTokens = 8 * kTileTokens;
  constexpr int kKCta = kK / kSplitK;
  constexpr int kKWarp = kKCta / kKWarps;
  constexpr int kStage = 32 * kUnroll;
  constexpr int kStages = kKWarp / kStage;
  constexpr int kOutIters = (kTokens * kRows + kThreads - 1) / kThreads;
  static_assert(kK % kSplitK == 0 && kKCta % kKWarps == 0, "K must split evenly over CTAs and warps");
  static_assert(kKWarp % kStage == 0 && kStages >= 1, "a warp's K range must be whole register stages");

  __shared__ float red[kKWarps][kTokens][kRows];
  __shared__ int is_last;

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int wr = warp % kRowWarps;
  const int wk = warp / kRowWarps;
  const int g = lane >> 2;  // MMA group: weight rows g and g + 8, token g of each 8-token tile
  const int t = lane & 3;   // thread in group: K elements [8t, 8t + 8) of each 32-wide step
  const int num_tokens = p.num_tokens;
  const int n = p.n;
  const int col0 = blockIdx.x * kRows;
  const int k0 = blockIdx.y * kKCta + wk * kKWarp + 8 * t;

  const bf16_t* w_lo = p.w + static_cast<int64_t>(col0 + wr * 16 + g) * kK + k0;
  const bf16_t* w_hi = w_lo + 8 * static_cast<int64_t>(kK);
  const bf16_t* x_row[kTileTokens];
  bool x_ok[kTileTokens];
#pragma unroll
  for (int mt = 0; mt < kTileTokens; ++mt) {
    const int tok = mt * 8 + g;
    x_ok[mt] = tok < num_tokens;
    x_row[mt] = p.x + static_cast<int64_t>(x_ok[mt] ? tok : 0) * kK + k0;
  }

  float acc[kTileTokens][4];
#pragma unroll
  for (int mt = 0; mt < kTileTokens; ++mt) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[mt][j] = 0.0f;
    }
  }

  // Two register stages (A: even, B: odd): one stage's weight loads are in flight
  // while the other's MMAs run. The weights do not depend on the previous kernel,
  // so the first two stages are requested before the PDL wait; x is read after it.
  uint4 a_lo[kUnroll], a_hi[kUnroll], b_lo[kUnroll], b_hi[kUnroll];
  load_weight_stage<kUnroll>(a_lo, a_hi, w_lo, w_hi, 0);
  if (kStages > 1) {
    load_weight_stage<kUnroll>(b_lo, b_hi, w_lo, w_hi, kStage);
  }
  device::PDLWaitPrimary<kUsePDL>();
  for (int s = 0; s < kStages; s += 2) {
    mma_stage<kTileTokens, kUnroll>(acc, a_lo, a_hi, x_row, x_ok, s * kStage);
    if (s + 2 < kStages) {
      load_weight_stage<kUnroll>(a_lo, a_hi, w_lo, w_hi, (s + 2) * kStage);
    }
    if (s + 1 < kStages) {
      mma_stage<kTileTokens, kUnroll>(acc, b_lo, b_hi, x_row, x_ok, (s + 1) * kStage);
      if (s + 3 < kStages) {
        load_weight_stage<kUnroll>(b_lo, b_hi, w_lo, w_hi, (s + 3) * kStage);
      }
    }
  }

  // Accumulator j of tile mt holds (weight row g + 8 * (j >> 1), token 8 mt + 2t + (j & 1)).
  const int r = wr * 16 + g;
#pragma unroll
  for (int mt = 0; mt < kTileTokens; ++mt) {
    const int tok = mt * 8 + 2 * t;
    red[wk][tok][r] = acc[mt][0];
    red[wk][tok + 1][r] = acc[mt][1];
    red[wk][tok][r + 8] = acc[mt][2];
    red[wk][tok + 1][r + 8] = acc[mt][3];
  }
  __syncthreads();

  // Compile-time trip counts so every load of the epilogue is in flight at once.
  if constexpr (kSplitK == 1) {
#pragma unroll
    for (int it = 0; it < kOutIters; ++it) {
      const int i = threadIdx.x + it * kThreads;
      const int tok = i / kRows;
      const int c = i - tok * kRows;
      if (tok < num_tokens) {
        float sum = red[0][tok][c];
#pragma unroll
        for (int q = 1; q < kKWarps; ++q) {
          sum += red[q][tok][c];
        }
        p.out[static_cast<int64_t>(tok) * n + col0 + c] = __float2bfloat16_rn(sum);
      }
    }
  } else {
    float* partial = p.partials + static_cast<int64_t>(blockIdx.y) * kTokens * n;
#pragma unroll
    for (int it = 0; it < kOutIters; ++it) {
      const int i = threadIdx.x + it * kThreads;
      const int tok = i / kRows;
      const int c = i - tok * kRows;
      if (tok < num_tokens) {
        float sum = red[0][tok][c];
#pragma unroll
        for (int q = 1; q < kKWarps; ++q) {
          sum += red[q][tok][c];
        }
        partial[static_cast<int64_t>(tok) * n + col0 + c] = sum;
      }
    }

    // Publish this CTA's partial, then take a ticket; the last of the kSplitK
    // CTAs of this row block reduces and re-arms the counter for the next call.
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      const int prev = atomicAdd(p.counters + blockIdx.x, 1);
      is_last = (prev == kSplitK - 1);
      if (is_last) {
        p.counters[blockIdx.x] = 0;
      }
    }
    __syncthreads();
    if (!is_last) {
      return;
    }
    __threadfence();

    // Fixed split order: the result does not depend on which CTA finished last.
#pragma unroll
    for (int it = 0; it < kOutIters; ++it) {
      const int i = threadIdx.x + it * kThreads;
      const int tok = i / kRows;
      const int c = i - tok * kRows;
      if (tok < num_tokens) {
        const int64_t idx = static_cast<int64_t>(tok) * n + col0 + c;
        float part[kSplitK];
#pragma unroll
        for (int sp = 0; sp < kSplitK; ++sp) {
          part[sp] = __ldcg(p.partials + static_cast<int64_t>(sp) * kTokens * n + idx);
        }
        float sum = part[0];
#pragma unroll
        for (int sp = 1; sp < kSplitK; ++sp) {
          sum += part[sp];
        }
        p.out[idx] = __float2bfloat16_rn(sum);
      }
    }
  }
}

struct Fp32Params {
  const float* __restrict__ x;
  const float* __restrict__ w;
  float* __restrict__ out;
  float* __restrict__ partials;  // [kSplitK, kMaxTokens, n]
  int* __restrict__ counters;    // [n / (kWarps * kRowsPerWarp)], zero between calls
  int num_tokens;
  int n;
};

/**
 * FP32 router GEMV. Grid (n / (kWarps * kRowsPerWarp), kSplitK); each warp owns
 * kRowsPerWarp weight rows over the CTA's K range and issues all of its 16-byte
 * weight loads before the first FMA. Per token: FP32 FMA chains per lane, a
 * butterfly over the warp, then the FP32 split partials are added in split order
 * by the last CTA of the row block.
 */
template <int kMaxTokens, int kRowsPerWarp, int kWarps, int kSplitK, int kK, bool kUsePDL>
__global__ void __launch_bounds__(kWarps * 32, 512 / (kWarps * 32))
    skinny_fp32_kernel(const __grid_constant__ Fp32Params p) {
  constexpr int kThreads = kWarps * 32;
  constexpr int kRows = kWarps * kRowsPerWarp;
  constexpr int kKCta = kK / kSplitK;
  constexpr int kVecs = kKCta / (4 * 32);  // float4 loads per lane per row
  static_assert(kK % kSplitK == 0 && kKCta % (4 * 32) == 0, "K must split into whole warp-wide float4 loads");

  __shared__ int is_last;

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int num_tokens = p.num_tokens;
  const int n = p.n;
  const int row0 = blockIdx.x * kRows + warp * kRowsPerWarp;
  const int kbase = blockIdx.y * kKCta + 4 * lane;

  float4 wv[kRowsPerWarp][kVecs];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
    for (int j = 0; j < kVecs; ++j) {
      wv[r][j] = __ldcs(reinterpret_cast<const float4*>(p.w + static_cast<int64_t>(row0 + r) * kK + kbase + 128 * j));
    }
  }

  device::PDLWaitPrimary<kUsePDL>();  // the weight loads above do not depend on the previous kernel

  float acc[kMaxTokens][kRowsPerWarp];
#pragma unroll
  for (int tok = 0; tok < kMaxTokens; ++tok) {
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      acc[tok][r] = 0.0f;
    }
  }
#pragma unroll
  for (int tok = 0; tok < kMaxTokens; ++tok) {
    if (tok < num_tokens) {
      const float* xr = p.x + static_cast<int64_t>(tok) * kK + kbase;
#pragma unroll
      for (int j = 0; j < kVecs; ++j) {
        const float4 xv = __ldca(reinterpret_cast<const float4*>(xr + 128 * j));  // x: see the header
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
          acc[tok][r] = fmaf(xv.x, wv[r][j].x, acc[tok][r]);
          acc[tok][r] = fmaf(xv.y, wv[r][j].y, acc[tok][r]);
          acc[tok][r] = fmaf(xv.z, wv[r][j].z, acc[tok][r]);
          acc[tok][r] = fmaf(xv.w, wv[r][j].w, acc[tok][r]);
        }
      }
    }
  }
#pragma unroll
  for (int tok = 0; tok < kMaxTokens; ++tok) {
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc[tok][r] += __shfl_xor_sync(0xffffffffu, acc[tok][r], off);
      }
    }
  }

  if constexpr (kSplitK == 1) {
    if (lane == 0) {
#pragma unroll
      for (int tok = 0; tok < kMaxTokens; ++tok) {
        if (tok < num_tokens) {
#pragma unroll
          for (int r = 0; r < kRowsPerWarp; ++r) {
            p.out[static_cast<int64_t>(tok) * n + row0 + r] = acc[tok][r];
          }
        }
      }
    }
  } else {
    float* partial = p.partials + static_cast<int64_t>(blockIdx.y) * kMaxTokens * n;
    if (lane == 0) {
#pragma unroll
      for (int tok = 0; tok < kMaxTokens; ++tok) {
        if (tok < num_tokens) {
#pragma unroll
          for (int r = 0; r < kRowsPerWarp; ++r) {
            partial[static_cast<int64_t>(tok) * n + row0 + r] = acc[tok][r];
          }
        }
      }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
      const int prev = atomicAdd(p.counters + blockIdx.x, 1);
      is_last = (prev == kSplitK - 1);
      if (is_last) {
        p.counters[blockIdx.x] = 0;
      }
    }
    __syncthreads();
    if (!is_last) {
      return;
    }
    __threadfence();
    for (int i = threadIdx.x; i < num_tokens * kRows; i += kThreads) {
      const int tok = i / kRows;
      const int c = i - tok * kRows;
      const int64_t idx = static_cast<int64_t>(tok) * n + blockIdx.x * kRows + c;
      float sum = __ldcg(p.partials + idx);
#pragma unroll
      for (int sp = 1; sp < kSplitK; ++sp) {
        sum += __ldcg(p.partials + static_cast<int64_t>(sp) * kMaxTokens * n + idx);
      }
      p.out[idx] = sum;
    }
  }
}

}  // namespace muse_skinny

template <int kTileTokens, int kRowWarps, int kKWarps, int kUnroll, int kSplitK, int kK, bool kUsePDL>
struct MuseSparkSkinnyBf16 {
  static constexpr int kRows = 16 * kRowWarps;
  static constexpr int kThreads = kRowWarps * kKWarps * 32;

  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView partials,
      const tvm::ffi::TensorView counters) {
    using namespace host;

    auto M = SymbolicSize{"num_tokens"};
    auto K = SymbolicSize{"k"};
    K.set_value(kK);
    auto N = SymbolicSize{"n"};
    auto P = SymbolicSize{"partials"};
    auto C = SymbolicSize{"counters"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();

    TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device_).verify(x);
    TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device_).verify(w);
    TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device_).verify(out);
    TensorMatcher({P}).with_dtype<fp32_t>().with_device(device_).verify(partials);
    TensorMatcher({C}).with_dtype<int32_t>().with_device(device_).verify(counters);

    const auto num_tokens = static_cast<int>(M.unwrap());
    const auto n = static_cast<int>(N.unwrap());
    RuntimeCheck(num_tokens >= 1 && num_tokens <= 8 * kTileTokens, "num_tokens must be in [1, ", 8 * kTileTokens, "]");
    RuntimeCheck(n > 0 && n % kRows == 0, "n must be a multiple of ", kRows);
    RuntimeCheck(
        reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
        "x and w must be 16-byte aligned");
    if constexpr (kSplitK > 1) {
      RuntimeCheck(
          P.unwrap() >= static_cast<int64_t>(kSplitK) * 8 * kTileTokens * n, "partials workspace too small");
      RuntimeCheck(C.unwrap() >= n / kRows, "counter workspace too small");
    }

    const auto params = muse_skinny::Bf16Params{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .w = static_cast<const bf16_t*>(w.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .partials = static_cast<float*>(partials.data_ptr()),
        .counters = static_cast<int*>(counters.data_ptr()),
        .num_tokens = num_tokens,
        .n = n,
    };
    const dim3 grid(static_cast<unsigned>(n / kRows), static_cast<unsigned>(kSplitK));
    LaunchKernel(grid, kThreads, device_.unwrap())
        .enable_pdl(kUsePDL)(
            muse_skinny::skinny_bf16_kernel<kTileTokens, kRowWarps, kKWarps, kUnroll, kSplitK, kK, kUsePDL>, params);
  }
};

template <int kMaxTokens, int kRowsPerWarp, int kWarps, int kSplitK, int kK, bool kUsePDL>
struct MuseSparkSkinnyFp32 {
  static constexpr int kRows = kWarps * kRowsPerWarp;

  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView partials,
      const tvm::ffi::TensorView counters) {
    using namespace host;

    auto M = SymbolicSize{"num_tokens"};
    auto K = SymbolicSize{"k"};
    K.set_value(kK);
    auto N = SymbolicSize{"n"};
    auto P = SymbolicSize{"partials"};
    auto C = SymbolicSize{"counters"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();

    TensorMatcher({M, K}).with_dtype<fp32_t>().with_device(device_).verify(x);
    TensorMatcher({N, K}).with_dtype<fp32_t>().with_device(device_).verify(w);
    TensorMatcher({M, N}).with_dtype<fp32_t>().with_device(device_).verify(out);
    TensorMatcher({P}).with_dtype<fp32_t>().with_device(device_).verify(partials);
    TensorMatcher({C}).with_dtype<int32_t>().with_device(device_).verify(counters);

    const auto num_tokens = static_cast<int>(M.unwrap());
    const auto n = static_cast<int>(N.unwrap());
    RuntimeCheck(num_tokens >= 1 && num_tokens <= kMaxTokens, "num_tokens must be in [1, ", kMaxTokens, "]");
    RuntimeCheck(n > 0 && n % kRows == 0, "n must be a multiple of ", kRows);
    RuntimeCheck(
        reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
        "x and w must be 16-byte aligned");
    if constexpr (kSplitK > 1) {
      RuntimeCheck(P.unwrap() >= static_cast<int64_t>(kSplitK) * kMaxTokens * n, "partials workspace too small");
      RuntimeCheck(C.unwrap() >= n / kRows, "counter workspace too small");
    }

    const auto params = muse_skinny::Fp32Params{
        .x = static_cast<const float*>(x.data_ptr()),
        .w = static_cast<const float*>(w.data_ptr()),
        .out = static_cast<float*>(out.data_ptr()),
        .partials = static_cast<float*>(partials.data_ptr()),
        .counters = static_cast<int*>(counters.data_ptr()),
        .num_tokens = num_tokens,
        .n = n,
    };
    const dim3 grid(static_cast<unsigned>(n / kRows), static_cast<unsigned>(kSplitK));
    LaunchKernel(grid, kWarps * 32, device_.unwrap())
        .enable_pdl(kUsePDL)(muse_skinny::skinny_fp32_kernel<kMaxTokens, kRowsPerWarp, kWarps, kSplitK, kK, kUsePDL>, params);
  }
};

}  // namespace sglang
