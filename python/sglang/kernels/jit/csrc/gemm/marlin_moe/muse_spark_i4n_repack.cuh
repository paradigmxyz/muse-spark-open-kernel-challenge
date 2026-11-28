// SPDX-License-Identifier: Apache-2.0
// Load-time repack of one ModelOpt NVFP4 expert matrix into gauravjain14/muse-okc-submissions muse_moe_w4a16 11
// (i4)'s "wc" blocks: [kc 16][256-row block][32 KB words | scale bytes].
// SPDX-SnippetBegin: bit placement (_POS), KPERM word order, gate/up row interleave, S6O scale packing and wc
// blocking follow i4's build.py, Copyright gauravjain14, Apache-2.0. Changes: one CUDA pass from the raw tensors;
// subnormal and zero scale blocks become zero bytes with zero codes (Marlin's operand is zero there).
// SPDX-SnippetEnd
// words per (kc, 16-row group rg): [kk][g][tig][jj] u32 (2 KB) holding rows 16 rg + 8 rh + g, k = 256 kc + 64 kk +
// 16 tig + 4 jj + 2 ps + h at POS[2 ps + rh][h]; w13 rows interleave gate / up by 8. Scales: per rg [g][tig][kk][rh]
// bytes, or S6O per rg pair [lane][3 words] of f = byte - 0x40.
#pragma once
#include <stdint.h>

namespace i4n {

constexpr int K = 4096, KC = 16, WBLK_W = 32768;

__device__ __forceinline__ uint32_t sbyte(const uint8_t* sf, int row, int kb) {
  const uint32_t b = sf[(size_t)row * (K / 16) + kb];
  return (b >= 1u && b <= 7u) ? 0u : b;  // subnormal E4M3 scale: Marlin's operand underflows to 0
}

// one CTA per (kc, 256-row block)
__global__ void __launch_bounds__(256) repack_kernel(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ sf,
                                                     uint8_t* __restrict__ out, int nrows, int gated, int s6, int* bad) {
  constexpr uint8_t POS[4][2][4] = {{{15, 8, 7, 6}, {31, 24, 23, 22}}, {{11, 4, 3, 2}, {27, 20, 19, 18}},
                                    {{5, 30, 29, 28}, {21, 14, 13, 12}}, {{9, 26, 1, 0}, {25, 10, 17, 16}}};
  const int kc = blockIdx.x, rb = blockIdx.y, nrb = nrows / 256;
  const int sb = s6 ? 3072 : 4096;
  uint8_t* blk = out + ((size_t)kc * nrb + rb) * (WBLK_W + sb);
  auto orow = [&](int r) { return gated ? (r & 15) < 8 ? 8 * (r >> 4) + (r & 15) : 4096 + 8 * (r >> 4) + (r & 15) - 8 : r; };
  // words: 16 row groups x 512 words
  for (int i = threadIdx.x; i < 16 * 512; i += blockDim.x) {
    const int rgl = i >> 9, kk = (i >> 7) & 3, g = (i >> 4) & 7, tig = (i >> 2) & 3, jj = i & 3;
    const int rg = 16 * rb + rgl, kb = 16 * kc + 4 * kk + tig;
    uint32_t q = 0;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      const int row = orow(16 * rg + 8 * rh + g);
      const uint32_t s = sbyte(sf, row, kb);
      if (s == 0u) continue;  // a zero block: zero codes (sign included), as i4's _repack
      if ((s & 0x80u) || s == 0x7Fu) atomicOr(bad, 1);
      const uint32_t pair = *reinterpret_cast<const uint16_t*>(codes + (size_t)row * (K / 2) + (256 * kc + 64 * kk + 16 * tig + 4 * jj) / 2);
#pragma unroll
      for (int ps = 0; ps < 2; ++ps)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t c = (pair >> (4 * (2 * ps + h))) & 15u;
          const uint8_t* p = POS[2 * ps + rh][h];
          q |= ((c >> 3) & 1u) << p[0] | ((c >> 2) & 1u) << p[1] | ((c >> 1) & 1u) << p[2] | (c & 1u) << p[3];
        }
    }
    reinterpret_cast<uint32_t*>(blk)[i] = q;
  }
  uint8_t* sc = blk + WBLK_W;
  if (!s6) {  // 8-bit: per rg [g][tig][kk][rh]
    for (int i = threadIdx.x; i < 16 * 256; i += blockDim.x) {
      const int rgl = i >> 8, g = (i >> 5) & 7, tig = (i >> 3) & 3, kk = (i >> 1) & 3, rh = i & 1;
      sc[i] = (uint8_t)sbyte(sf, orow(16 * (16 * rb + rgl) + 8 * rh + g), 16 * kc + 4 * kk + tig);
    }
    return;
  }
  // S6O: per row-group pair p and lane (g, tig) three words from P(rgl, kk) = (f row g, f row g + 8)
  for (int i = threadIdx.x; i < 8 * 32; i += blockDim.x) {
    const int pl = i >> 5, lane = i & 31, g = lane >> 2, tig = lane & 3;
    uint32_t f[2][4][2];
#pragma unroll
    for (int rgl = 0; rgl < 2; ++rgl)
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
          const uint32_t b = sbyte(sf, orow(16 * (16 * rb + 2 * pl + rgl) + 8 * rh + g), 16 * kc + 4 * kk + tig);
          if (b != 0u && (b < 0x40u || b > 0x7Fu)) atomicOr(bad, 2);  // not 6-bit encodable
          f[rgl][kk][rh] = b ? b - 0x40u : 0u;
        }
    const uint32_t w0 = f[0][0][0] << 4 | f[0][0][1] << 20 | f[1][0][0] << 10 | f[1][0][1] << 26 | (f[0][3][0] & 15u) | (f[0][3][1] & 15u) << 16;
    const uint32_t w1 = f[0][1][0] << 4 | f[0][1][1] << 20 | f[1][1][0] << 10 | f[1][1][1] << 26 | (f[1][3][0] & 15u) | (f[1][3][1] & 15u) << 16;
    const uint32_t w2 = f[0][2][0] << 4 | f[0][2][1] << 20 | f[1][2][0] << 10 | f[1][2][1] << 26 | f[0][3][0] >> 4 |
                        (f[1][3][0] >> 4) << 2 | (f[0][3][1] >> 4) << 16 | (f[1][3][1] >> 4) << 18;
    uint32_t* d = reinterpret_cast<uint32_t*>(sc + pl * 384 + lane * 12);
    d[0] = w0; d[1] = w1; d[2] = w2;
  }
}

}  // namespace i4n
