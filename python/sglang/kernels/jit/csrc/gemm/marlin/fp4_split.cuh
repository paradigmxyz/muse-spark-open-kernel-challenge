/**
 * \brief NVFP4 (E2M1) weights in the "split" word layout, for BF16 activations.
 *
 * Marlin packs eight E2M1 codes into a 32-bit word, nibble i holding code i,
 * and its MMA fragments pair code n with code n + 4 (n = 0..3) as the low and
 * high half of a bf16x2. In the word a code's sign sits right above its three
 * magnitude bits; in the bf16 the sign (bit 15) lies seven bits above them
 * (bits 8:6, so that the code's exponent field becomes the low bits of the
 * bf16 exponent and the bf16 holds value * 2^-126, subnormal 0.5 included).
 * Moving the two apart costs Marlin's dequantization 15 integer ops per word.
 *
 * The split layout is a fixed permutation of the bits inside each word (a
 * lossless repack done once at load time, _FP4_SPLIT_SOURCE_BITS in
 * srt/layers/muse_spark/muse_spark_nvfp4_moe.py) that places three of the
 * four bf16x2s so that a shift or rotation and one mask extract each, and the
 * fourth so that a rotation and two masks do: 9 integer ops per word, two of
 * them left shifts the compiler can issue as IMAD. The resulting bf16x2
 * values are bit-identical to Marlin's dequantization of the original word.
 *
 * The block scales get the same treatment. Marlin stores an E4M3 scale s as
 * the byte 0x80 | c with c = ((exponent - 1) << 3) | mantissa when
 * s >= 2^-6 (nvfp4_marlin_process_scales), and dequant_fp8_scales turns a
 * word of four such bytes into two bf16x2 of 0x4000 | (c << 4): two fields
 * with different shifts per bf16x2. In the compact layout (a lossless repack
 * of layers whose scales are all E4M3 normals, _marlin_fp4_scales_to_compact
 * in the same file) a word holds the four 7-bit c alone, two of them where
 * the first bf16x2 wants them and two a rotation away, so a word takes one
 * rotation and two LOP3s.
 */

#pragma once

#include <cstdint>

namespace sglang::device::marlin {

inline constexpr uint32_t kFp4SplitMask = 0x81C081C0u;

// out[n] = the bf16x2 of codes n and n + 4 of the original Marlin word, each value * 2^-126.
__device__ __forceinline__ void dequant_fp4_split_bf16(uint32_t w, uint32_t (&out)[4]) {
  out[0] = (w << 6) & kFp4SplitMask;
  out[1] = __funnelshift_l(w, w, 12) & kFp4SplitMask;
  out[2] = (w << 2) & kFp4SplitMask;
  out[3] = (w & 0x01000100u) | (__funnelshift_l(w, w, 8) & (kFp4SplitMask & ~0x01000100u));
}

inline constexpr uint32_t kFp4ScaleCodeMask = 0x07F007F0u;
inline constexpr uint32_t kFp4ScaleExponentBit = 0x40004000u;

__device__ __forceinline__ uint32_t fp4_compact_scale_pair(uint32_t x, uint32_t exponent_bit) {
  uint32_t out;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(out) : "r"(x), "n"(kFp4ScaleCodeMask), "r"(exponent_bit));
  return out;
}

__device__ __forceinline__ void
dequant_fp4_compact_scales_bf16(uint32_t q, uint32_t exponent_bit, uint32_t (&out)[2]) {
  out[0] = fp4_compact_scale_pair(q, exponent_bit);
  out[1] = fp4_compact_scale_pair(__funnelshift_r(q, q, 7), exponent_bit);
}

}  // namespace sglang::device::marlin
