// SPDX-License-Identifier: Apache-2.0
// Fused w13 epilogue of the Muse grouped prefill MoE
// (srt/layers/muse_spark/muse_spark_marlin_prefill_moe.py): the per-expert
// global scale with one BF16 rounding, the stock SiLU-and-mul and the store
// into a column tile of the activation buffer, in one pass. It replaces the
// scaled row copy, the filtered silu_and_mul and the tile copy, with the same
// rounding points, so the activation bytes do not change.
#pragma once

#include "activation.cuh"

namespace sglang {

struct MusePrefillScaleSiluParams {
  const bf16_t* input;    // [rows, 2 * half]: gate | up of one w13 chunk
  bf16_t* output;         // [rows, output_stride]: the activation buffer
  const bf16_t* scales;   // [experts]: per-expert BF16 global scale
  const int32_t* keys;    // [>= live rows]: expert of each sorted row
  const int32_t* offsets; // [experts]: cumulative routed rows per expert
  int64_t rows, half, output_stride, column, experts;
};

// The Triton row pass computes (x.to(fp32) * g).to(bf16, rtne), which Triton
// lowers to one mul.bf16 on SM90. Issuing that same instruction keeps the
// rounding identical, without depending on fast-math or FTZ settings.
SGL_DEVICE bf16_t muse_scale_bf16(bf16_t x, bf16_t g) {
  unsigned short value;
  asm("mul.bf16 %0, %1, %2;" : "=h"(value) : "h"(__bfloat16_as_ushort(x)), "h"(__bfloat16_as_ushort(g)));
  return __ushort_as_bfloat16(value);
}

__global__ void muse_prefill_scale_silu_kernel(const __grid_constant__ MusePrefillScaleSiluParams p) {
  using namespace device;
  constexpr int64_t kVec = 8;  // 16-byte BF16 vectors
  using V = AlignedVector<bf16_t, kVec>;
  const int64_t v = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t nv = p.half / kVec;
  const int64_t row = v / nv, col = v % nv;
  // Rows at or past offsets[experts - 1] are non-local slots or the spare
  // row: the separate kernels never write them, and neither does this one.
  if (row >= p.rows || row >= p.offsets[p.experts - 1]) return;
  const bf16_t g = p.scales[p.keys[row]];
  const auto gate = load_as<V>(p.input, row * 2 * nv + col);
  const auto up = load_as<V>(p.input, row * 2 * nv + nv + col);
  V out;
#pragma unroll
  for (int64_t j = 0; j < kVec; ++j) {
    const float a = cast<fp32_t>(muse_scale_bf16(gate[j], g));
    const float b = cast<fp32_t>(muse_scale_bf16(up[j], g));
    // act_and_mul_kernel's expression with kRoundActivation = false.
    out[j] = cast<bf16_t>(apply_activation_f32<ActivationKind::kSiLU>(a) * b);
  }
  store_as<V>(p.output, out, (row * p.output_stride + p.column) / kVec + col);
}

struct MusePrefillScaleSilu {
  static void
  run(tvm::ffi::TensorView input,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView scales,
      tvm::ffi::TensorView keys,
      tvm::ffi::TensorView offsets,
      int64_t column) {
    using namespace host;
    auto rows = SymbolicSize{"rows"}, width = SymbolicSize{"width"};
    auto out_width = SymbolicSize{"out_width"}, experts = SymbolicSize{"experts"};
    auto capacity = SymbolicSize{"capacity"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    TensorMatcher({rows, width}).with_dtype<bf16_t>().with_device(dev).verify(input);
    TensorMatcher({rows, out_width}).with_dtype<bf16_t>().with_device(dev).verify(output);
    TensorMatcher({experts}).with_dtype<bf16_t>().with_device(dev).verify(scales);
    TensorMatcher({experts}).with_dtype<int32_t>().with_device(dev).verify(offsets);
    TensorMatcher({capacity}).with_dtype<int32_t>().with_device(dev).verify(keys);
    const int64_t half = width.unwrap() / 2;
    RuntimeCheck(width.unwrap() > 0 && width.unwrap() % 16 == 0, "gate/up width must be a multiple of 16");
    RuntimeCheck(out_width.unwrap() % 8 == 0, "output width must be a multiple of 8");
    RuntimeCheck(column >= 0 && column % 8 == 0 && column + half <= out_width.unwrap(), "invalid output tile");
    RuntimeCheck(experts.unwrap() > 0 && capacity.unwrap() >= rows.unwrap() - 1, "routing keys too short");
    RuntimeCheck(input.data_ptr() != output.data_ptr(), "input and output must not alias");
    const int64_t blocks = (rows.unwrap() * (half / 8) + 255) / 256;
    RuntimeCheck(blocks <= std::numeric_limits<int32_t>::max(), "grid overflow");
    if (blocks == 0) return;
    const MusePrefillScaleSiluParams params{
        static_cast<const bf16_t*>(input.data_ptr()),
        static_cast<bf16_t*>(output.data_ptr()),
        static_cast<const bf16_t*>(scales.data_ptr()),
        static_cast<const int32_t*>(keys.data_ptr()),
        static_cast<const int32_t*>(offsets.data_ptr()),
        rows.unwrap(),
        half,
        out_width.unwrap(),
        column,
        experts.unwrap()};
    // Plain stream order: the grouped GEMM before and after use no PDL.
    LaunchKernel(static_cast<uint32_t>(blocks), 256, dev.unwrap())(muse_prefill_scale_silu_kernel, params);
  }
};

}  // namespace sglang
