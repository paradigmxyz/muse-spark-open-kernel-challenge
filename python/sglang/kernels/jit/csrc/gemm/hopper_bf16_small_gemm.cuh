/// \file hopper_bf16_small_gemm.cuh
/// \brief Small-batch bf16 GEMM for Hopper: `out[M, N] = x[M, K] @ w[N, K]^T` with
/// FP32 accumulation, for the few tokens of a decode or verify step.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstddef>
#include <cstdint>

namespace sglang {

using namespace device;

struct SmallGemmMma {
  static constexpr uint32_t kRows = 16;    // weight rows per MMA
  static constexpr uint32_t kCols = 16;    // columns of K per MMA
  static constexpr uint32_t kTokens = 8;   // tokens per MMA
  static constexpr uint32_t kStepCols = 4 * kCols;  // columns one lane group of four streams per step
};

/// `c[16, 8] += a[16, 16] * b[16, 8]` on bf16 fragments with FP32 accumulation.
__device__ __forceinline__ void mma_m16n8k16_bf16(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

/// \tparam kTokenSets  MMAs per weight fragment: serves up to `8 * kTokenSets` tokens.
template <uint32_t N, uint32_t K, uint32_t kTokenSets, uint32_t kNumWarps, uint32_t kUnroll>
__global__ void __launch_bounds__(kNumWarps * kWarpThreads) hopper_bf16_small_gemm_kernel(
    bf16_t* __restrict__ out, const bf16_t* __restrict__ x, const bf16_t* __restrict__ w, const uint32_t num_tokens) {
  using M = SmallGemmMma;
  constexpr uint32_t kSliceK = K / kNumWarps;
  constexpr uint32_t kSteps = kSliceK / (M::kStepCols * kUnroll);
  __shared__ float partial[kNumWarps][kTokenSets][kWarpThreads][4];

  const uint32_t warp = threadIdx.x / kWarpThreads;
  const uint32_t lane = get_lane_id();
  const uint32_t group = lane / 4;  // weight row within the tile, and token within a set
  const uint32_t pair = lane % 4;   // column pair within an MMA
  const uint32_t row = blockIdx.x * M::kRows + group;

  const size_t k0 = warp * kSliceK + pair * M::kCols;
  const uint4* w_lo = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * K + k0);
  const uint4* w_hi = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row + M::kRows / 2) * K + k0);
  const uint4* x_row[kTokenSets];
  bool live[kTokenSets];
#pragma unroll
  for (uint32_t s = 0; s < kTokenSets; ++s) {
    const uint32_t token = s * M::kTokens + group;
    live[s] = token < num_tokens;
    x_row[s] = reinterpret_cast<const uint4*>(x + static_cast<size_t>(live[s] ? token : 0) * K + k0);
  }

  struct Step {
    uint4 a[kUnroll][4];              // {row, row + 8} x {columns 0..7, 8..15}
    uint4 b[kTokenSets][kUnroll][2];  // columns 0..7, 8..15
  };
  const auto load = [&](Step& step, const uint32_t index) {
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
      const uint32_t at = (index * kUnroll + u) * (M::kStepCols / 8);
      step.a[u][0] = __ldcs(w_lo + at);
      step.a[u][1] = __ldcs(w_hi + at);
      step.a[u][2] = __ldcs(w_lo + at + 1);
      step.a[u][3] = __ldcs(w_hi + at + 1);
#pragma unroll
      for (uint32_t s = 0; s < kTokenSets; ++s) {
        step.b[s][u][0] = live[s] ? x_row[s][at] : uint4{0, 0, 0, 0};
        step.b[s][u][1] = live[s] ? x_row[s][at + 1] : uint4{0, 0, 0, 0};
      }
    }
  };
  const auto word = [](const uint4& v, const uint32_t i) { return reinterpret_cast<const uint32_t*>(&v)[i]; };

  float acc[kTokenSets][4];
#pragma unroll
  for (uint32_t s = 0; s < kTokenSets; ++s) {
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) acc[s][i] = 0.0f;
  }

  Step current;
  load(current, 0);
  for (uint32_t index = 0; index < kSteps; ++index) {
    Step next;
    if (index + 1 < kSteps) load(next, index + 1);
#pragma unroll
    for (uint32_t u = 0; u < kUnroll; ++u) {
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t a[4] = {
            word(current.a[u][0], i), word(current.a[u][1], i), word(current.a[u][2], i), word(current.a[u][3], i)};
#pragma unroll
        for (uint32_t s = 0; s < kTokenSets; ++s) {
          const uint32_t b[2] = {word(current.b[s][u][0], i), word(current.b[s][u][1], i)};
          mma_m16n8k16_bf16(acc[s], a, b);
        }
      }
    }
    current = next;
  }

#pragma unroll
  for (uint32_t s = 0; s < kTokenSets; ++s) {
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) partial[warp][s][lane][i] = acc[s][i];
  }
  __syncthreads();
  if (warp != 0) return;

#pragma unroll
  for (uint32_t s = 0; s < kTokenSets; ++s) {
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
      float sum = partial[0][s][lane][i];
#pragma unroll
      for (uint32_t p = 1; p < kNumWarps; ++p) sum += partial[p][s][lane][i];
      const uint32_t token = s * M::kTokens + pair * 2 + (i & 1);
      const uint32_t out_row = row + (i / 2) * (M::kRows / 2);
      if (token < num_tokens) out[static_cast<size_t>(token) * N + out_row] = cast<bf16_t>(sum);
    }
  }
}

template <uint32_t N, uint32_t K, uint32_t kTokenSets, uint32_t kNumWarps, uint32_t kUnroll>
struct HopperBf16SmallGemmKernel {
  static_assert(N % SmallGemmMma::kRows == 0, "a CTA owns 16 whole weight rows");
  static_assert(K % (kNumWarps * SmallGemmMma::kStepCols * kUnroll) == 0, "a warp streams whole unrolled steps");

  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView out) {
    using namespace host;

    auto device = SymbolicDevice{};
    auto M = SymbolicSize{"num_tokens"};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
    TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(w);
    TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).verify(out);
    const auto num_tokens = static_cast<uint32_t>(M.unwrap());
    RuntimeCheck(
        num_tokens >= 1 && num_tokens <= kTokenSets * SmallGemmMma::kTokens, "num_tokens = ", num_tokens,
        " does not fit ", kTokenSets, " token sets");

    LaunchKernel(N / SmallGemmMma::kRows, kNumWarps * kWarpThreads, device.unwrap())(
        hopper_bf16_small_gemm_kernel<N, K, kTokenSets, kNumWarps, kUnroll>,
        static_cast<bf16_t*>(out.data_ptr()),
        static_cast<const bf16_t*>(x.data_ptr()),
        static_cast<const bf16_t*>(w.data_ptr()),
        num_tokens);
  }
};

}  // namespace sglang
