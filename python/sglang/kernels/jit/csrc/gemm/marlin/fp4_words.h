// NVFP4 words of a Marlin-repacked weight as wgmma A operands.
//
// A word holds 8 E2M1 codes, one lane's mma fragment: nibbles n0..n7, LSB first, are (r, k) (r, k + 8) (r + 8, k)
// (r + 8, k + 8) (r, k + 1) (r, k + 9) (r + 8, k + 1) (r + 8, k + 9). The BF16 patterns (sign at bit 15, code at bits
// 8:6, in each half) go in the A registers {n0, n4}, {n2, n6}, {n1, n5}, {n3, n7}.
//
// Split as stored, a word takes 13 instructions. An invertible GF(2) map of its bits, applied once at load
// (_encode_fp4_words), puts the codes where one shift or rotate and one mask per register recover them: 8 instructions.
// Idea from Bob Ren's public OKC notes (github.com/bobrenjc93/explanations).

#pragma once

#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang {

namespace device::marlin {

// A code at bit 0 of a half, times this: its sign lands on bit 15 and its magnitude on bits 8..6.
inline constexpr uint32_t kFp4MulNibble0 = (1u << 12) | (1u << 6);
// The same for a code at bit 4.
inline constexpr uint32_t kFp4MulNibble1 = (1u << 8) | (1u << 2);

/**
 * \brief The four A-register patterns of one word.
 *
 * \tparam kEncoded The word was re-encoded at load.
 * \param mul0, mul1 kFp4MulNibble0 and kFp4MulNibble1, unknown to ptxas: these stay IMAD on the full-rate FMA pipe
 *        instead of shifts on the half-rate integer pipe. Unused when encoded.
 */
template <bool kEncoded>
SGL_DEVICE void fp4_word_unpack(uint32_t q, uint32_t (&a)[4], uint32_t mul0 = 0, uint32_t mul1 = 0) {
  if constexpr (kEncoded) {
    // Inline PTX: the compiler splits these xor-and pairs into twice the instructions.
    uint32_t x, y, z, t;
    asm volatile("shl.b32 %0, %1, 1;" : "=r"(x) : "r"(q));
    asm volatile("shl.b32 %0, %1, 3;" : "=r"(y) : "r"(q));
    asm volatile("shf.l.wrap.b32 %0, %1, %2, 6;" : "=r"(z) : "r"(q), "r"(q));
    asm volatile("lop3.b32 %0, %1, 0x81c081c0, %2, 0x48;" : "=r"(a[0]) : "r"(x), "r"(z));
    asm volatile("lop3.b32 %0, %1, 0x81c081c0, 0, 0xc0;" : "=r"(a[1]) : "r"(x));
    asm volatile("lop3.b32 %0, %1, 0x81c081c0, %2, 0x48;" : "=r"(a[2]) : "r"(q), "r"(y));
    asm volatile("lop3.b32 %0, %1, 0x040e040e, %2, 0x48;" : "=r"(t) : "r"(q), "r"(z));
    asm volatile("shl.b32 %0, %1, 5;" : "=r"(a[3]) : "r"(t));
  } else {
    constexpr uint32_t kCode0 = 0x000F000Fu, kCode1 = 0x00F000F0u, kPlaced = 0x81C081C0u;
    const uint32_t q8 = q >> 8;
    a[0] = ((q & kCode0) * mul0) & kPlaced;
    a[1] = ((q8 & kCode0) * mul0) & kPlaced;
    a[2] = ((q & kCode1) * mul1) & kPlaced;
    a[3] = ((q8 & kCode1) * mul1) & kPlaced;
  }
}

}  // namespace device::marlin

}  // namespace sglang
