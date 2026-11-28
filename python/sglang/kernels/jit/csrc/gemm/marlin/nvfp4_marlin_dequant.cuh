#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <sgl_kernel/scalar_type.hpp>

#include "dequant.h"
#include "marlin.cuh"

namespace sglang {

namespace device::marlin {

inline constexpr uint32_t kDequantThreads = 256;
/// \brief K tiles per CTA: each warp writes one output row's 512 contiguous bytes at a time.
inline constexpr uint32_t kDequantKTiles = 16;

/// \brief Marlin's NVFP4 operand is e2m1 * 2^-126 times the block scale * 2^7, so it
/// carries 2^-119; nvfp4_marlin_process_global_scale moves 2^119 into the global scale.
inline constexpr float kNvfp4BF16ExponentBias = 0x1p119f;

/**
 * \brief Position of column `n_in_tile`'s block scale within its 64-byte chunk, as
 * laid out by marlin_permute_scales (grouped `scale_perm`) and then
 * nvfp4_marlin_process_scales (the [0, 2, 1, 3] swap within every 4 bytes).
 */
SGL_DEVICE uint32_t nvfp4_marlin_scale_pos(uint32_t n_in_tile) {
  const uint32_t pos = 8 * (n_in_tile % 8) + n_in_tile / 8;
  return (pos & ~3u) | ((pos & 1u) << 1) | ((pos >> 1) & 1u);
}

/**
 * \brief Expand Marlin-packed NVFP4 expert weights to row-major BF16.
 *
 * Inverts gptq_marlin_repack (num_bits = 4): in each 16 (K) x 64 (N) tile,
 * column `n` lives in warp `n / 16`, lanes `4 * (n % 8) + j` for j = 0..3, and
 * each lane's int32 holds K rows {2j, 2j+1, 2j+8, 2j+9}; columns n and n + 8
 * share the int32. The nibbles and scales are decoded with Marlin's own
 * `dequant` / `dequant_fp8_scales`, so every value equals Marlin's operand.
 *
 * A CTA stages kDequantKTiles tiles of one 64-column strip in shared memory,
 * then each warp writes whole output rows: lane l covers K tile l / 2, half l % 2.
 *
 * \param qweight [E, K / 16, 2 * N] int32 Marlin tiles
 * \param scales  [E, K / 16, N] processed NVFP4 block scales (one byte each)
 * \param out     [E, N, K] BF16; `out * global_scale` is Marlin's weight
 */
__global__ void __launch_bounds__(kDequantThreads) nvfp4_marlin_dequant_kernel(
    const int32_t* __restrict__ qweight,
    const uint8_t* __restrict__ scales,
    bf16_t* __restrict__ out,
    uint32_t size_n,
    uint32_t size_k) {
  constexpr uint32_t kTileInts = tile_k_size * tile_n_size / 8;
  constexpr uint32_t kWarps = kDequantThreads / kWarpThreads;
  // One word of padding per row keeps the 16 K tiles a warp reads on distinct banks.
  __shared__ int32_t tiles[kDequantKTiles][kTileInts + 1];
  __shared__ uint32_t tile_scales[kDequantKTiles][tile_n_size / 4 + 1];

  const uint32_t n_tile = blockIdx.x;
  const uint32_t k_tile_begin = blockIdx.y * kDequantKTiles;
  const uint32_t expert = blockIdx.z;
  const uint32_t n_tiles = size_n / tile_n_size;
  const uint32_t k_tiles = min(kDequantKTiles, size_k / tile_k_size - k_tile_begin);
  const int64_t expert_ints = static_cast<int64_t>(size_k) * size_n / 8;
  const int32_t* q_expert = qweight + expert * expert_ints;
  const uint8_t* s_expert = scales + expert * expert_ints / 2;

  constexpr uint32_t kTileInt4s = kTileInts / 4;
  for (uint32_t i = threadIdx.x; i < k_tiles * kTileInt4s; i += kDequantThreads) {
    const uint32_t t = i / kTileInt4s;
    const uint32_t c = i % kTileInt4s;
    const int4 v =
        reinterpret_cast<const int4*>(q_expert + (int64_t(k_tile_begin + t) * n_tiles + n_tile) * kTileInts)[c];
    tiles[t][4 * c + 0] = v.x;
    tiles[t][4 * c + 1] = v.y;
    tiles[t][4 * c + 2] = v.z;
    tiles[t][4 * c + 3] = v.w;
  }
  constexpr uint32_t kScaleWords = tile_n_size / 4;
  for (uint32_t i = threadIdx.x; i < k_tiles * kScaleWords; i += kDequantThreads) {
    const uint32_t t = i / kScaleWords;
    const uint32_t c = i % kScaleWords;
    const uint8_t* chunk = s_expert + int64_t(k_tile_begin + t) * size_n + n_tile * tile_n_size;
    tile_scales[t][c] = reinterpret_cast<const uint32_t*>(chunk)[c];
  }
  __syncthreads();

  const uint32_t lane = threadIdx.x % kWarpThreads;
  const uint32_t t = lane / 2;
  const uint32_t half = lane % 2;
  if (t >= k_tiles) return;
  const bf16x2_t bias = __float2bfloat162_rn(kNvfp4BF16ExponentBias);
  const uint8_t* scale_bytes = reinterpret_cast<const uint8_t*>(tile_scales[t]);

  for (uint32_t n_in_tile = threadIdx.x / kWarpThreads; n_in_tile < tile_n_size; n_in_tile += kWarps) {
    const uint32_t tile_warp = n_in_tile / 16;
    const uint32_t lane_group = n_in_tile % 8;
    const bool high_column = n_in_tile % 16 >= 8;

    bf16x2_t scale_frag[2];
    dequant_fp8_scales<bf16x2_t, host::kFE4M3fn.id()>(
        static_cast<int>(scale_bytes[nvfp4_marlin_scale_pos(n_in_tile)]) << 8, scale_frag);
    const bf16x2_t scale = __bfloat162bfloat162(scale_frag[1].x);

    AlignedVector<bf16x2_t, 4> values;  // K rows 8 * half .. 8 * half + 7 of tile t
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      const int q = tiles[t][16 * lane_group + 4 * j + tile_warp];
      bf16x2_t frag[2];
      // Marlin feeds `q << 8` for the low column and `q` for the high one.
      dequant<bf16x2_t, host::kFE2M1f.id(), true>(high_column ? q : q << 8, frag);
      values[j] = __hmul2(__hmul2(frag[half], scale), bias);
    }
    const int64_t row = static_cast<int64_t>(expert) * size_n + n_tile * tile_n_size + n_in_tile;
    values.store(out + row * size_k + (k_tile_begin + t) * tile_k_size + 8 * half);
  }
}

}  // namespace device::marlin

/**
 * \brief Dequantize Marlin-packed NVFP4 expert weights to BF16 [E, N, K].
 *
 * \param out     [E, N, K] BF16 output
 * \param qweight [E, K / 16, 2 * N] int32, from gptq_marlin_repack
 * \param scales  [E, K / 16, N] float8_e4m3fn, from nvfp4_marlin_process_scales
 */
void nvfp4_marlin_dequant(tvm::ffi::TensorView out, tvm::ffi::TensorView qweight, tvm::ffi::TensorView scales) {
  using namespace host;
  using device::marlin::kDequantKTiles;
  using device::marlin::kDequantThreads;
  using device::marlin::tile_k_size;
  using device::marlin::tile_n_size;

  auto E = SymbolicSize{"num_experts"};
  auto N = SymbolicSize{"size_n"};
  auto K = SymbolicSize{"size_k"};
  auto K_tiles = SymbolicSize{"k_tiles"};
  auto N_packed = SymbolicSize{"packed_n"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  TensorMatcher({E, N, K}).with_dtype<bf16_t>().with_device(device_).verify(out);
  TensorMatcher({E, K_tiles, N_packed}).with_dtype<int32_t>().with_device(device_).verify(qweight);
  TensorMatcher({E, K_tiles, N}).with_dtype<fp8_e4m3_t>().with_device(device_).verify(scales);

  const int64_t size_n = N.unwrap();
  const int64_t size_k = K.unwrap();
  CHECK_HOST(K_tiles.unwrap() * tile_k_size == size_k) << "qweight holds " << K_tiles.unwrap() << " K tiles";
  CHECK_HOST(N_packed.unwrap() == 2 * size_n) << "qweight holds " << N_packed.unwrap() << " packed columns";
  CHECK_HOST(size_n % tile_n_size == 0) << "size_n = " << size_n << " is not a multiple of " << tile_n_size;
  if (E.unwrap() == 0) return;

  const dim3 grid(size_n / tile_n_size, div_ceil(K_tiles.unwrap(), int64_t{kDequantKTiles}), E.unwrap());
  LaunchKernel(grid, kDequantThreads, device_.unwrap())(
      device::marlin::nvfp4_marlin_dequant_kernel,
      static_cast<const int32_t*>(qweight.data_ptr()),
      static_cast<const uint8_t*>(scales.data_ptr()),
      static_cast<bf16_t*>(out.data_ptr()),
      static_cast<uint32_t>(size_n),
      static_cast<uint32_t>(size_k));
}

}  // namespace sglang
