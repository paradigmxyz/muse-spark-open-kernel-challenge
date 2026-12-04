/**
 * \brief Team paldee: index and decode functions with which our prefill GEMMs (moe_nvfp4_sm90_gemm.cuh, template flag
 * WGS) read the public kernel's WGS weight copy DIRECTLY, so the single resident copy of flag `moe_public` needs no per-call
 * conversion to layout B (moe_pub_conv.cuh) for large prefills.
 *
 * The WGS layout is defined by the public alygg77 / vjeux file (https://github.com/alygg77/okc-muse-spark-kernels commit
 * 6cae49a, kernels/muse_moe_w4a16.py `_wgs_copy`, `_pack_codes_nat`, `_kperm_src`, `_kperm_rows`, `_stored_pos`, `dq4` DQ7;
 * Portions Copyright vjeux, https://github.com/vjeux/okc-2026, Apache License 2.0). This file only reads that layout; `dq_bits`
 * is the public DQ7 bit extraction (same shifts and masks), the rest is our own derivation, checked bit for bit on the CPU by
 * serving/tools/test_moe_pf_wgs.py (which compiles this header as host C++).
 *
 * WGS copy of one expert matrix: [256-row unit u][256-K stage s (16)][warpgroup q (4)][9216 B chunk]. A chunk = 64 rows x 256 K:
 *   codes: word ((lg * 4 + warp) * 32 + lane) * 4 + j (lg, j 0..3) = the m16k16 A fragment (DQ7 bit order) of k16 step
 *          4 lg + j for rows warp * 16 + {g, g + 8} (lane = 4 g + t); KPERM3 makes lane quarter t of that step hold natural
 *          columns 64 t + 16 j + 4 lg + {0, 1 | 2, 3} (k lo | k hi registers), so a lane's four columns share one 16-K block;
 *   scales: byte 8192 + ((warp * 8 + g) * 4 + t) * 8 + 2 j + h = E4M3 scale of row warp * 16 + g + 8 h, natural block 4 t + j.
 * Hence a 64-K pipeline stage (fixed lg) is a contiguous 2048 B block of codes (+ the chunk's 1024 B of scales, the same for all
 * four lg), and the token operand of that stage is x permuted by KPERM3: position 64 lg + p (p 0..63) of the 256-K stage holds
 * natural column kperm_src(64 lg + p), i.e. a CONTIGUOUS 64-column window of x_perm = x with KPERM3 applied per 256 columns.
 * gate/up rows (`_kperm_rows`): WGS row 16 b + 8 h + g of a 512-row tile is gate (h 0) / up (h 1) of the inter column at
 * permuted position P = 8 b + g, so the GEMM1 epilogue index f = rg * 32 + w * 8 + g (unchanged) IS that permuted position:
 * inter comes out in KPERM3 order, which is exactly the K order of the WGS down projection (GEMM2 reads it unchanged).
 */

#pragma once

#include <stdint.h>

#if defined(__CUDACC__)
#define MOE_SM90_WGS_HD __host__ __device__ __forceinline__
#define MOE_SM90_WGS_CX __host__ __device__ constexpr
#else
#define MOE_SM90_WGS_HD inline
#define MOE_SM90_WGS_CX constexpr
#endif

namespace moe_sm90_wgs {

constexpr int CHUNK = 9216;      // (64 rows, 256 K): 8192 B codes + 1024 B scales
constexpr int CODES = 2048;      // codes of one 64-K pipeline stage of a chunk (one lg block)
constexpr int SCALES = 1024;     // scales of a chunk, used by all four of its 64-K stages
constexpr int SCALE_OFF = 8192;  // scales inside a chunk

/// Byte offset, inside one expert matrix's WGS copy, of the chunk of 64-row group rg at 256-K stage s.
MOE_SM90_WGS_HD long long chunk_off(int rg, int s) {
  return ((long long)((rg >> 2) * 16 + s) * 4 + (rg & 3)) * CHUNK;
}
/// Codes (2048 B) of 64-row group rg for 64-K pipeline stage st (0..63).
MOE_SM90_WGS_HD long long codes_off(int rg, int st) {
  return chunk_off(rg, st >> 2) + (long long)(st & 3) * CODES;
}
/// Scales (1024 B) of 64-row group rg for the 256-K stage holding pipeline stage st.
MOE_SM90_WGS_HD long long scales_off(int rg, int st) {
  return chunk_off(rg, st >> 2) + SCALE_OFF;
}
/// Consumer warp w, lane: its 16 B of codes (words j = 0..3) inside a staged 2048 B block.
MOE_SM90_WGS_HD int lane_code_off(int w, int lane) {
  return (w * 32 + lane) * 16;
}
/// Consumer warp w, lane: its 8 B of scales inside a staged 1024 B block.
MOE_SM90_WGS_HD int lane_scale_off(int w, int lane) {
  return (w * 32 + lane) * 8;
}
/// Byte (0..7) of the lane's 8 scale bytes for k16 step j, row half h (0: row g, 1: row g + 8).
MOE_SM90_WGS_CX int sbyte(int j, int h) {
  return 2 * j + h;
}

MOE_SM90_WGS_HD uint32_t rotl(uint32_t q, int n) {  // n in 1..31
#if defined(__CUDA_ARCH__)
  return __funnelshift_l(q, q, n);
#else
  return (q << n) | (q >> (32 - n));
#endif
}

/// One DQ7 word -> the 4 A-fragment registers (a0 row g k lo, a1 row g + 8 k lo, a2 row g k hi, a3 row g + 8 k hi) with the
/// E2M1 code bits at bf16 bits {6, 7, 8, 15} of each half (value code * 2^-126), the form layout B's dq8 also produces before
/// its scale multiply. Public DQ7: 7 ALU + 2 IMAD.SHL per 8 weights (dq8: 6 ALU + 2 IMAD).
MOE_SM90_WGS_HD void dq_bits(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = (q * 16u) & M;
  r2 = rotl(q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u);
}

/// KPERM3 (public `_kperm_src`): position p (0..255) of a 256-K stage -> natural column inside the stage.
MOE_SM90_WGS_HD int kperm_src(int p) {
  const int s = p >> 4, c = p & 15;
  const int lg = s >> 2, j = s & 3, t = (c >> 1) & 3, i = (c & 1) | ((c >> 3) << 1);
  return 16 * (4 * t + j) + 4 * lg + i;
}
/// Inverse: natural column k (0..255) -> position. Even k -> even position, k + 1 -> position + 1 (bf16 pairs stay together).
MOE_SM90_WGS_HD int kperm_inv(int k) {
  const int t = k >> 6, j = (k >> 4) & 3, lg = (k >> 2) & 3, i = k & 3;
  return 16 * (4 * lg + j) + 2 * t + (i & 1) + 8 * (i >> 1);
}

}  // namespace moe_sm90_wgs
