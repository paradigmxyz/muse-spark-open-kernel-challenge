// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace sglang::nvfp4_w4a16_sm90::layout {

#if defined(__CUDACC__)
#define SGL_LAYOUT_INLINE __host__ __device__ __forceinline__
#else
#define SGL_LAYOUT_INLINE inline
#endif

SGL_LAYOUT_INLINE int checkpoint_row(int row, int n, bool gated) {
  if (!gated) return row;
  const int p = row % 64;
  const int k = 16 * ((p / 2) % 4) + 4 * (p / 16) + 2 * ((p / 8) % 2) + p % 2;
  return row / 256 * 128 + ((row / 128) % 2) * 64 + k + ((row / 64) % 2) * (n / 2);
}

// Reverse of the kernel's decode4: word m holds the low/high K value in the
// low/high nibble. Place its magnitude and sign bits in the MMA input order.
SGL_LAYOUT_INLINE uint32_t pack_codes(uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
  constexpr int positions[4][2][4] = {
      {{6, 7, 8, 15}, {22, 23, 24, 31}}, {{3, 4, 5, 12}, {19, 20, 21, 28}},
      {{0, 1, 2, 9}, {16, 17, 18, 25}}, {{30, 26, 27, 29}, {14, 10, 11, 13}}};
  const uint32_t pairs[4] = {a, b, c, d};
  uint32_t bits = 0;
  for (int m = 0; m < 4; ++m)
    for (int j = 0; j < 2; ++j)
      for (int i = 0; i < 4; ++i)
        bits |= ((pairs[m] >> (j * 4 + i)) & 1u) << positions[m][j][i];
  return bits;
}

SGL_LAYOUT_INLINE uint8_t scale_code(uint8_t raw) {
  if (raw == 0) return 255;
  if (raw >= 8) return raw + 16;
  const int p = raw >= 4 ? 2 : (raw >= 2 ? 1 : 0);
  return p * 8 + ((raw << (3 - p)) & 7);
}

// A gated block interleaves 128 rows from each half of the projection.
SGL_LAYOUT_INLINE int dense_tile_row(int row, int n, bool gated) {
  if (!gated) return row % 256;
  return row % 128 + (row >= n / 2 ? 128 : 0);
}

SGL_LAYOUT_INLINE int dense_output_row(int block, int tile_row, int n, bool gated) {
  if (!gated) return block * 256 + tile_row;
  return block * 128 + tile_row % 128 + (tile_row / 128) * (n / 2);
}

// A 16-row x 64-column unit consists of 128 code words followed by 64 scales.
SGL_LAYOUT_INLINE uint32_t unit_word(const uint8_t* weights, int n, int k, int row0, int col0, int lane, bool gated) {
  const int g = lane / 16;
  const int q = lane / 4 % 4;
  const int kk = lane % 4;
  const int byte = (col0 + 16 * q + 4 * kk) / 2;
  const auto* lo = weights + int64_t{checkpoint_row(row0 + g, n, gated)} * (k / 2) + byte;
  const auto* hi = weights + int64_t{checkpoint_row(row0 + g + 8, n, gated)} * (k / 2) + byte;
  return pack_codes(lo[0], hi[0], lo[1], hi[1]);
}

SGL_LAYOUT_INLINE uint8_t unit_scale(const uint8_t* scales, int n, int k, int row0, int col0, int lane, bool gated) {
  const int g = lane / 8;
  const int row = checkpoint_row(row0 + g + 8 * (lane % 2), n, gated);
  return scale_code(scales[int64_t{row} * (k / 16) + col0 / 16 + (lane / 2) % 4]);
}

#undef SGL_LAYOUT_INLINE
}  // namespace sglang::nvfp4_w4a16_sm90::layout
