// Licensed under the Apache License, Version 2.0.
// Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e).
// Modified for SGLang's Marlin dequantization and epilogues.

#pragma once

#include "ptx.cuh"

namespace sglang::muse_spark::nvfp4_moe_sm90 {

SGL_DEVICE uint32_t bf162_u32(__nv_bfloat162 v) {
  return *reinterpret_cast<uint32_t*>(&v);
}
SGL_DEVICE __nv_bfloat162 u32_bf162(uint32_t v) {
  return *reinterpret_cast<__nv_bfloat162*>(&v);
}

// For a positive normal E4M3 byte b, (b << 4) + 0x7780 encodes scale * 2^119
// in BF16. The repack clears FP4 magnitudes for zero and subnormal scales.
// hi selects the upper or lower pair of scale bytes.
SGL_DEVICE uint32_t scale_pair(uint32_t w, int hi, uint32_t m16) {
  return __byte_perm(w, 0u, hi ? 0x4342 : 0x4140) * m16 + 0x77807780u;
}

// The sign and magnitude in each masked halfword encode E2M1 * 2^-126 as BF16.
// Multiplying by the scaled E4M3 pair leaves the weight scaled by 2^-7.
// Each row lists the source bits in q for the low and high BF16 halves (m0, m1, m2, sign).
//   a0   (6, 7, 8, 15)    (22, 23, 24, 31)
//   a1   (2, 3, 4, 11)    (18, 19, 20, 27)
//   a2   (28, 29, 30, 5)  (12, 13, 14, 21)
//   a3   (0, 1, 26, 9)    (16, 17, 10, 25)
SGL_DEVICE void convert8(uint32_t q, uint32_t sb, uint32_t (&a)[4], uint32_t m16, uint32_t m64) {
  const __nv_bfloat162 s = u32_bf162(sb);
  const __nv_bfloat162 slo = __low2bfloat162(s), shi = __high2bfloat162(s);
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t r0 = q & M;
  const uint32_t r1 = (q * m16) & M;
  const uint32_t r2 = __funnelshift_l(q, q, 10) & M;
  const uint32_t r3 = ((q * m64) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  a[0] = bf162_u32(__hmul2(u32_bf162(r0), slo));
  a[1] = bf162_u32(__hmul2(u32_bf162(r1), shi));
  a[2] = bf162_u32(__hmul2(u32_bf162(r2), slo));
  a[3] = bf162_u32(__hmul2(u32_bf162(r3), shi));
}

// Match Marlin's BF16 rounding before scaling. The BF16x2 multiply preserves
// subnormals under --use_fast_math. The caller folds 2^7 into the global scale.
SGL_DEVICE __nv_bfloat162 expert_output(float acc0, float acc1, float cs) {
  return __hmul2(__floats2bfloat162_rn(acc0, acc1), __float2bfloat162_rn(cs));
}

// Match silu_and_mul's FP32 expression and round the result to BF16 in the caller.
SGL_DEVICE float silu_mul(float gate, float up) {
  return gate / (1.0f + expf(-gate)) * up;
}

}  // namespace sglang::muse_spark::nvfp4_moe_sm90
