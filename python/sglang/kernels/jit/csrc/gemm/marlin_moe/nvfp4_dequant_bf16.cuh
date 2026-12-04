#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/scalar_type.hpp>
#include <tvm/ffi/container/tensor.h>

#include "../marlin/dequant.h"
#include <cstdint>

namespace sglang {

namespace device::marlin_moe {

// Expands one expert of a Marlin-packed NVFP4 weight (the layout gptq_marlin_repack
// writes and the Marlin MoE kernel reads) into the bf16 operand Marlin feeds to mma:
//
//   out[n][k] = dequant(e2m1 nibble of (k, n)) * dequant_fp8_scales(block scale of (k / 16, n))
//
// with Marlin's own dequant routines and the same bf16 multiply (see `scale` in
// marlin_template.h), so every element is bit-identical to what the Marlin kernel
// multiplies by. The values keep Marlin's representation: 2^-119 times the scaled
// weight, with the factor carried by the processed global scale that Marlin (and any
// consumer of `out`) applies to the bf16 GEMM result.
//
// One thread expands one int4 of the packed weight, i.e. what one Marlin thread loads
// per k-tile: fragment rows {2r, 2r+1, 2r+8, 2r+9} of the 16x8 mma B fragment at
// fragment column c, for the eight weight columns 16j + c and 16j + 8 + c (j = 0..3) of
// its 64-column tile. A warp covers the four row pairs of eight consecutive k-tiles, so
// each of its stores fills contiguous 16-byte runs of one output row.
inline constexpr int kNvfp4DequantThreads = 256;  // one warp per fragment column
inline constexpr int kNvfp4DequantKTiles = 8;     // k-tiles per block (4 lanes each)

__global__ void __launch_bounds__(kNvfp4DequantThreads) nvfp4_marlin_dequant_bf16_kernel(
    const int4* __restrict__ b_ptr,  // packed weight of one expert: [size_k / 16][size_n / 2] int4
    const int2* __restrict__ s_ptr,  // block scales of one expert:  [size_k / 16][size_n / 8] int2
    nv_bfloat162* __restrict__ out,  // [size_n][size_k / 2]
    const int size_n,
    const int size_k) {
  using namespace device::marlin;

  const int lane = threadIdx.x % 32;
  const int frag_col = threadIdx.x / 32;  // n within the 16x8 B fragment
  const int frag_row = lane % 4;          // k pair within the fragment
  const int k_tile = blockIdx.y * kNvfp4DequantKTiles + lane / 4;
  const int n_tile = blockIdx.x;
  if (k_tile >= size_k / tile_k_size) return;

  const int4 b_quant = b_ptr[static_cast<int64_t>(k_tile) * (size_n / 2) + n_tile * 32 + frag_col * 4 + frag_row];
  const int2 s_quant = s_ptr[static_cast<int64_t>(k_tile) * (size_n / 8) + n_tile * 8 + frag_col];

  // frag_s[j] holds the scales of weight columns 16j + c (.x) and 16j + 8 + c (.y).
  nv_bfloat162 frag_s[4];
  dequant_fp8_scales<nv_bfloat162, host::kFE4M3fn.id()>(s_quant.x, frag_s);
  dequant_fp8_scales<nv_bfloat162, host::kFE4M3fn.id()>(s_quant.y, frag_s + 2);

  const int b_quant_j[4] = {b_quant.x, b_quant.y, b_quant.z, b_quant.w};
  const int64_t row_stride = size_k / 2;                         // bf16 pairs per output row
  const int64_t k_pair = k_tile * (tile_k_size / 2) + frag_row;  // pair (k_tile * 16 + 2r, + 1)
#pragma unroll
  for (int j = 0; j < 4; j++) {
    nv_bfloat162 frag_b0[2];
    nv_bfloat162 frag_b1[2];
    dequant<nv_bfloat162, host::kFE2M1f.id(), true>(b_quant_j[j] << 8, frag_b0);
    dequant<nv_bfloat162, host::kFE2M1f.id(), true>(b_quant_j[j], frag_b1);
    const nv_bfloat162 s0 = __bfloat162bfloat162(frag_s[j].x);
    const nv_bfloat162 s1 = __bfloat162bfloat162(frag_s[j].y);

    nv_bfloat162* row0 = out + (static_cast<int64_t>(n_tile) * tile_n_size + 16 * j + frag_col) * row_stride + k_pair;
    nv_bfloat162* row1 = row0 + 8 * row_stride;
    row0[0] = __hmul2(frag_b0[0], s0);
    row0[4] = __hmul2(frag_b0[1], s0);
    row1[0] = __hmul2(frag_b1[0], s1);
    row1[4] = __hmul2(frag_b1[1], s1);
  }
}

}  // namespace device::marlin_moe

struct Nvfp4MarlinDequantBf16 {
  /// \param b_q_weight int32 [experts, size_k / 16, 2 * size_n], Marlin-packed e2m1 weights.
  /// \param b_scales   one byte per block scale, [experts, size_k / 16, size_n], as processed for Marlin.
  /// \param out        bf16 [size_n, size_k]: the dense operand of expert `expert_id`.
  static void
  run(const tvm::ffi::TensorView b_q_weight,
      const tvm::ffi::TensorView b_scales,
      const tvm::ffi::TensorView out,
      int64_t expert_id) {
    using namespace host;

    auto N = SymbolicSize{"size_n"};
    auto K = SymbolicSize{"size_k"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device_).verify(out);
    device_.verify(b_q_weight.device());
    device_.verify(b_scales.device());

    const int64_t size_n = N.unwrap();
    const int64_t size_k = K.unwrap();
    const int64_t k_tiles = size_k / device::marlin::tile_k_size;
    RuntimeCheck(
        size_n > 0 && size_n % device::marlin::tile_n_size == 0 && size_k > 0 &&
            size_k % device::marlin::tile_k_size == 0,
        "Marlin tiles need size_n % 64 == 0 and size_k % 16 == 0, got size_n = ",
        size_n,
        ", size_k = ",
        size_k);
    RuntimeCheck(b_q_weight.is_contiguous() && b_scales.is_contiguous(), "packed weight and scales must be contiguous");
    RuntimeCheck(is_type<int32_t>(b_q_weight.dtype()), "b_q_weight must have dtype int32");
    RuntimeCheck(dtype_bytes(b_scales.dtype()) == 1, "b_scales must hold one byte per block scale");
    RuntimeCheck(
        b_q_weight.dim() == 3 && b_q_weight.size(1) == k_tiles && b_q_weight.size(2) == 2 * size_n,
        "b_q_weight must be [experts, size_k / 16, 2 * size_n]");
    RuntimeCheck(
        b_scales.dim() == 3 && b_scales.size(0) == b_q_weight.size(0) && b_scales.size(1) == k_tiles &&
            b_scales.size(2) == size_n,
        "b_scales must be [experts, size_k / 16, size_n]");
    RuntimeCheck(
        expert_id >= 0 && expert_id < b_q_weight.size(0),
        "expert_id out of range: ",
        expert_id,
        " of ",
        b_q_weight.size(0));

    const auto* b_ptr = static_cast<const int4*>(b_q_weight.data_ptr()) + expert_id * k_tiles * (size_n / 2);
    const auto* s_ptr = static_cast<const int2*>(b_scales.data_ptr()) + expert_id * k_tiles * (size_n / 8);
    auto* out_ptr = static_cast<nv_bfloat162*>(out.data_ptr());
    RuntimeCheck(
        reinterpret_cast<std::uintptr_t>(b_ptr) % 16 == 0 && reinterpret_cast<std::uintptr_t>(s_ptr) % 8 == 0 &&
            reinterpret_cast<std::uintptr_t>(out_ptr) % 4 == 0,
        "packed weight, scales and output must be 16-, 8- and 4-byte aligned");

    const dim3 grid(
        static_cast<unsigned>(size_n / device::marlin::tile_n_size),
        static_cast<unsigned>(div_ceil(k_tiles, static_cast<int64_t>(device::marlin_moe::kNvfp4DequantKTiles))));
    LaunchKernel(grid, device::marlin_moe::kNvfp4DequantThreads, device_.unwrap())(
        device::marlin_moe::nvfp4_marlin_dequant_bf16_kernel,
        b_ptr,
        s_ptr,
        out_ptr,
        static_cast<int>(size_n),
        static_cast<int>(size_k));
  }
};

}  // namespace sglang
