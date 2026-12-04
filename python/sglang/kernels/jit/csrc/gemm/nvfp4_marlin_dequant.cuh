/// \file nvfp4_marlin_dequant.cuh
/// \brief Expand one expert's Marlin-packed NVFP4 weight into a dense bf16 matrix.
///
/// The packed layout is the one gptq_marlin_repack and nvfp4_marlin_process_scales
/// produce for moe_wna16_marlin_gemm; the values written are the operands that
/// kernel multiplies with, without its 2^-119 exponent bias.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstddef>
#include <cstdint>

namespace sglang {

struct NvFp4MarlinDequantParams {
  const uint32_t* __restrict__ qweight;  // [size_k / 16, 2 * size_n], 8 E2M1 codes per word
  const uint8_t* __restrict__ scales;    // [size_k / 16, size_n], one processed scale per byte
  uint16_t* __restrict__ out;            // [size_n, size_k] bf16 bits
  uint32_t size_n;
  uint32_t size_k;
};

namespace nvfp4_marlin {

// A Marlin tile is 16 reduction rows by 64 output columns, stored as 128 words.
inline constexpr uint32_t kTileK = 16;
inline constexpr uint32_t kTileN = 64;
inline constexpr uint32_t kTileWords = 128;
// A thread block expands this many tiles along k: 256 values, one 512B run per output row.
inline constexpr uint32_t kBlockTiles = 16;
inline constexpr uint32_t kBlockPairs = kBlockTiles * kTileK / 2;
// Measured on H200 against 4 and 8 warps; re-tune when the block shape changes.
inline constexpr uint32_t kBlockWarps = 16;
// Shared-memory row stride; the 4 spare words put a warp's 32 stores on 32 banks.
inline constexpr uint32_t kRowWords = kBlockPairs + 4;

/// \brief Block scale as the Marlin kernel sees it, with its 2^7 bias removed.
///
/// The byte holds a 5-bit exponent and 3 mantissa bits. Marlin's bf16 decode maps a
/// clear top exponent bit (scales below 2^-6) to about 2^-112 of the value, where the
/// weight product underflows; that case is an exact zero here.
SGL_DEVICE float scale_value(uint32_t byte) {
  const uint32_t bits = ((121u + ((byte >> 3) & 15u)) << 23) | ((byte & 7u) << 20);
  return (byte & 0x80u) ? __uint_as_float(bits) : 0.f;
}

/// \brief bf16 bits of an E2M1 code times its block scale.
///
/// The product has at most 6 significant bits, so dropping the low half of the fp32
/// result is exact.
SGL_DEVICE uint32_t weight_bits(uint32_t code, float scale) {
  // Top half of the fp32 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6.
  const uint32_t index = code & 7u;
  const uint32_t magnitude = index >= 2u ? 0x3F00u + (index << 6) : index * 0x3F00u;
  return (__float_as_uint(__uint_as_float(magnitude << 16) * scale) >> 16) | ((code & 8u) << 12);
}

SGL_DEVICE uint32_t weight_pair(uint32_t code_lo, uint32_t code_hi, float scale) {
  return weight_bits(code_lo, scale) | (weight_bits(code_hi, scale) << 16);
}

}  // namespace nvfp4_marlin

/// \brief One thread block expands 16 tiles of one 64-column strip.
///
/// Tiles interleave columns inside every word, so a strip is decoded into shared
/// memory first; both the 512B tile reads and the 512B row writes are then one
/// contiguous access per warp.
__global__ void nvfp4_marlin_dequant_kernel(const __grid_constant__ NvFp4MarlinDequantParams params) {
  using namespace nvfp4_marlin;
  __shared__ uint32_t rows[kTileN][kRowWords];

  const uint32_t warp = threadIdx.x / device::kWarpThreads;
  const uint32_t lane = device::get_lane_id();
  const uint32_t num_n_tiles = params.size_n / kTileN;
  const uint32_t num_k_tiles = params.size_k / kTileK;
  const uint32_t n_tile = blockIdx.x % num_n_tiles;
  const uint32_t k_tile_begin = (blockIdx.x / num_n_tiles) * kBlockTiles;

  // Words 4 * lane + v of a tile hold k offsets {r, r + 1, r + 8, r + 9}, r = 2 * (lane % 4),
  // of columns 16 * v + lane / 4 and that plus 8; their scales are 8 consecutive bytes.
  const uint32_t pair_offset = lane % 4;
  const uint32_t column_offset = lane / 4;
  for (uint32_t step = warp; step < kBlockTiles; step += kBlockWarps) {
    const uint32_t k_tile = k_tile_begin + step;
    if (k_tile >= num_k_tiles) break;
    const auto* tile = params.qweight + static_cast<size_t>(k_tile) * (2 * params.size_n) + kTileWords * n_tile;
    const auto* tile_scales = params.scales + static_cast<size_t>(k_tile) * params.size_n + kTileN * n_tile;
    const uint4 packed = reinterpret_cast<const uint4*>(tile)[lane];
    const uint64_t scale_bytes = reinterpret_cast<const uint64_t*>(tile_scales)[column_offset];
    const uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
    for (uint32_t v = 0; v < 4; ++v) {
      // Scale bytes are stored 8x8-transposed with the middle pair of every four swapped.
      const uint32_t scale_index = 4 * (v / 2) + (v % 2);
      const float scale_lo = scale_value(static_cast<uint32_t>(scale_bytes >> (8 * scale_index)) & 0xFFu);
      const float scale_hi = scale_value(static_cast<uint32_t>(scale_bytes >> (8 * (scale_index + 2))) & 0xFFu);
      const uint32_t word = words[v];
      uint32_t* lo = rows[16 * v + column_offset] + 8 * step + pair_offset;
      uint32_t* hi = rows[16 * v + column_offset + 8] + 8 * step + pair_offset;
      lo[0] = weight_pair(word, word >> 16, scale_lo);
      lo[4] = weight_pair(word >> 4, word >> 20, scale_lo);
      hi[0] = weight_pair(word >> 8, word >> 24, scale_hi);
      hi[4] = weight_pair(word >> 12, word >> 28, scale_hi);
    }
  }
  __syncthreads();

  // Each lane owns 8 values (16B) of the row; a tail block may run past size_k.
  const size_t k_begin = static_cast<size_t>(kTileK) * k_tile_begin + 8 * lane;
  if (k_begin >= params.size_k) return;
  for (uint32_t row = warp; row < kTileN; row += kBlockWarps) {
    const uint4 values = reinterpret_cast<const uint4*>(rows[row])[lane];
    auto* dst = params.out + static_cast<size_t>(kTileN * n_tile + row) * params.size_k + k_begin;
    *reinterpret_cast<uint4*>(dst) = values;
  }
}

struct NvFp4MarlinDequantKernel {
  /// \brief Write `out[n, k] = e2m1(code) * block_scale` for one expert.
  /// \param qweight int32 `[size_k / 16, 2 * size_n]`, Marlin tile order, 16B-aligned.
  /// \param scales uint8 `[size_k / 16, size_n]`, processed block scales, 8B-aligned.
  /// \param out bf16 `[size_n, size_k]`, contiguous and 16B-aligned.
  static void
  run(const tvm::ffi::TensorView qweight, const tvm::ffi::TensorView scales, const tvm::ffi::TensorView out) {
    using namespace host;
    auto KT = SymbolicSize{"num_k_tiles"};
    auto W = SymbolicSize{"words_per_k_tile"};
    auto N = SymbolicSize{"size_n"};
    auto K = SymbolicSize{"size_k"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();

    TensorMatcher({KT, W}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device_).ensure_alignment(16).verify(
        qweight);
    TensorMatcher({KT, N}).with_strides({-1, 1}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(8).verify(
        scales);
    TensorMatcher({N, K}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(
        out);

    const auto size_n = static_cast<uint32_t>(N.unwrap());
    const auto size_k = static_cast<uint32_t>(K.unwrap());
    CHECK_HOST(W.unwrap() == 2 * N.unwrap());
    CHECK_HOST(K.unwrap() == nvfp4_marlin::kTileK * KT.unwrap());
    CHECK_HOST(size_n % nvfp4_marlin::kTileN == 0);
    CHECK_HOST(qweight.stride(0) == W.unwrap());
    CHECK_HOST(scales.stride(0) == N.unwrap());
    CHECK_HOST(out.stride(0) == K.unwrap());
    if (size_n == 0 || size_k == 0) return;

    const auto params = NvFp4MarlinDequantParams{
        .qweight = static_cast<const uint32_t*>(qweight.data_ptr()),
        .scales = static_cast<const uint8_t*>(scales.data_ptr()),
        .out = static_cast<uint16_t*>(out.data_ptr()),
        .size_n = size_n,
        .size_k = size_k,
    };
    const auto num_k_tiles = size_k / nvfp4_marlin::kTileK;
    const auto num_blocks = (size_n / nvfp4_marlin::kTileN) * div_ceil(num_k_tiles, nvfp4_marlin::kBlockTiles);
    LaunchKernel(num_blocks, nvfp4_marlin::kBlockWarps * device::kWarpThreads, device_.unwrap())(
        nvfp4_marlin_dequant_kernel, params);
  }
};

}  // namespace sglang
