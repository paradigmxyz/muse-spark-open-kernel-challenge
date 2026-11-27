// Block scales of the Muse Spark W4A16 MoE kernels (muse_spark_w4a16_moe.cuh, muse_spark_w4a16_grouped.cuh).
//
// A k-stage piece (16 rows x 256 K) has 256 e4m3 block scales; lane l reads 8 as two words (_pack_scales in
// muse_spark_w4a16_moe.py). W4A16_SC6 stores v = byte - offset in 6 bits, 192 B per piece (_compact_scales):
//   [128 B low nibbles: lane l's 4 B, byte k = v[k] & 15 | (v[k + 4] & 15) << 4]
//   [ 64 B high bits:   lane l's 2 B, nibble k = v[k] >> 4 | (v[k + 4] >> 4) << 2]
// load_block_scales returns the words of the 8-bit layout.
#pragma once

#include <stdint.h>

#ifndef W4A16_SC6
#define W4A16_SC6 0
#endif

namespace sglang {
namespace muse_w4a16_scales {

constexpr int kPieceScaleBytes = W4A16_SC6 ? 192 : 256;

// `scales`: the piece's scale area; `offset4`: the offset byte replicated into all four bytes.
__device__ __forceinline__ uint2 load_block_scales(const unsigned char* scales, int lane, uint32_t offset4) {
#if W4A16_SC6
  const uint32_t lo = *reinterpret_cast<const uint32_t*>(scales + lane * 4);
  uint32_t hi = *reinterpret_cast<const unsigned short*>(scales + 128 + lane * 2);
  hi = (hi & 0xFFu) | ((hi & 0xFF00u) << 8);
  hi = (hi & 0x000F000Fu) | ((hi & 0x00F000F0u) << 4);  // byte k = nibble k
  return make_uint2(
      ((lo & 0x0F0F0F0Fu) | ((hi & 0x03030303u) << 4)) + offset4,
      (((lo >> 4) & 0x0F0F0F0Fu) | ((hi & 0x0C0C0C0Cu) << 2)) + offset4);
#else
  (void)offset4;
  return *reinterpret_cast<const uint2*>(scales + lane * 8);
#endif
}

}  // namespace muse_w4a16_scales
}  // namespace sglang
