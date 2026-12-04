// SPDX-License-Identifier: Apache-2.0
// Modified by EdDiboi, 2026-11-05: new file. Hopper (sm_90a) grouped W4A16 MoE for experts held in Marlin's
// NVFP4 layout (gptq_marlin_repack nibbles, nvfp4_marlin_process_scales bytes), used at prefill sizes.
//
// Attribution. The PTX helpers (mbarrier ring, cp.async.bulk wrappers, wgmma fence/commit/wait, the 128B-swizzle
// K-major descriptor and the RS wgmma wrappers) are adapted from Apache-2.0 code in these public repositories,
// whose notices are retained:
//   "Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache
//    License 2.0."
//   "Submitted by alygg77 under the Apache License 2.0 with this notice retained." (alygg77/okc-muse-spark-kernels)
//   muse-open-kernel-challenge, Copyright 2026 team keell0renz (Bohdan Agarkov), Apache License 2.0 (NOTICE).
// The FP4 and FP8-scale decoding is Marlin's own (gemm/marlin/dequant.h, Apache-2.0, IST-DASLab / Neural Magic),
// called unchanged. The swap-AB reading of Marlin words as wgmma A fragments follows the same idea as
// batchgen-project/batchgen PR #560 (marlin_grouped_mxfp4_v3.cuh, Apache-2.0); no code is copied from it.
//
// What it computes (per local expert e, for the routes the moe_align_block_size outputs give it):
//   GEMM1: inter = silu(bf16(bf16(x W13_gate^T) * gs13[e])) * bf16(bf16(x W13_up^T) * gs13[e])   (BF16)
//   GEMM2: y[route] = bf16(bf16(inter W2^T) * gs2[e])                                               (BF16)
// with exactly stock's operand values and rounding points (Marlin moe_wna16_marlin_gemm + silu_and_mul):
//   * weight operand = __hmul2(dequant<bf16, kFE2M1f, skip_flop>(word), broadcast(dequant_fp8_scales(...)))
//   * output = __hmul2(bf16_rn(acc_fp32), gs) (two BF16 roundings), gs = the gate global scale for both halves
//   * SiLU = the --use_fast_math instruction sequence of act_and_mul_kernel<bf16, kSiLU> (see silu_mul_fast_math)
// Only the FP32 summation order differs from Marlin (one wgmma chain over K instead of per-warp chains + reduce).
//
// Kernels (one module per token block size U in {32, 64}):
//   plan_kernel    1 CTA: tile list from expert_ids (runs of equal expert cut into tiles of <= 4 align blocks) and
//                  a compact local row for every align block of a local expert (-1 otherwise).
//   gather_kernel  x rows -> X_t, the stage-major 128B-swizzled K-major layout (zeros for padding slots).
//   gemm_kernel<GATED=true>   X_t -> Inter_t (same layout, one stage per 64 intermediate columns).
//   gemm_kernel<GATED=false>  Inter_t -> y[route, :] rows (only local, non-padding routes are written).
// GEMM kernels: persistent (grid = #SMs), static stride over (tile, row tile) items, no inter-CTA flags.
// 384 threads: warpgroup 0 = producer (its 4 warps share a stage's cp.async.bulk copies), warpgroups 1-2 = consumers.
//
// ---------------------------------------------------------------------------------------------------------------
// Register fragment mapping (from CUTLASS cute/atom/mma_traits_sm90_gmma.hpp, GMMA::ALayout_64x16 / CLayout_64xN):
//
// wgmma.m64nNk16 RS, A = 64 x 16 BF16 in registers. Warp w (0..3) of the warpgroup supplies A rows 16w..16w+15;
// lane L, g = L/4, t = L%4, holds 4 b32 registers a[0..3] (8 BF16):
//   a[0] = (row 16w+g,   k 2t, 2t+1)      a[1] = (row 16w+g+8, k 2t, 2t+1)
//   a[2] = (row 16w+g,   k 2t+8, 2t+9)    a[3] = (row 16w+g+8, k 2t+8, 2t+9)
// (cute: ALayout_64x16 = ((4,8,4),(2,2,2)):((128,1,16),(64,8,512)) over (m + 64 k): t -> k 2t, g -> m, w -> m 16w;
//  values v0 -> k+1, v1 -> m+8, v2 -> k+8, register = v1 + 2 v2.)
//
// Swap-AB: A rows are output channels, B (N = tokens) is the activation tile from shared memory (K-major, 128B
// swizzle). The Marlin word q at int32 index kt*2N + T*128 + 4L + j of the [K/16, 2N] tensor (lane L, sub-block
// j of 64-channel tile T, k16 row kt) holds, read as rows = channels 64T+16j+{g, g+8}:
//   a[0] = Out2(q << 8) = frag_b0[0]  nibbles 0,4  (ch g,   k 2t, 2t+1)   scaled by frag_s[j].x
//   a[1] = Out2(q)      = frag_b1[0]  nibbles 2,6  (ch g+8, k 2t, 2t+1)   scaled by frag_s[j].y
//   a[2] = Out1(q << 8) = frag_b0[1]  nibbles 1,5  (ch g,   k 2t+8, 2t+9) scaled by frag_s[j].x
//   a[3] = Out1(q)      = frag_b1[1]  nibbles 3,7  (ch g+8, k 2t+8, 2t+9) scaled by frag_s[j].y
// i.e. {frag_b0[0], frag_b1[0], frag_b0[1], frag_b1[1]} = stock's mma_trans A operand (marlin_template.h).
// frag_s = dequant_fp8_scales(the lane's scale word j >> 1), element j & 1; the lane's 8 scale bytes sit at byte
// 64T + 8g of scale row kt.
//
// Which (tile, j) a warp holds (so that one warp's 16 A rows are one Marlin (tile, j) group):
//   GEMM1 (row tile nt = 64 intermediate columns: gate tile nt and up tile nt + N/128):
//     consumer warpgroup wg, warp w: half = wg (0 gate, 1 up), j = w (an up warp's gate partner is the same warp
//     and lane of the other warpgroup, on the same SM sub-partition, so the SiLU epilogue spreads over all four)
//   GEMM2 (row tile c = 128 output channels: Marlin tiles 2c, 2c+1):
//     consumer warpgroup wg, warp w: half = wg (tile 2c + wg), j = w
//   Channel of A row (g | g+8) inside the row tile: GEMM1 16j + {g, g+8} (gate or up per half),
//   GEMM2 64 wg + 16 j + {g, g+8}.
//
// Accumulator (cute CLayout_64xN): acc[4 jj + 2 v1 + v0] = (row 16w + g + 8 v1, token 8 jj + 2t + v0).
// One token tile is nb (1..4) chunks of U tokens, computed by one wgmma m64n(nb U)k16 per k16 step over B rows
// [0, nb U) of the stage (k16 step kk at + 32 kk B, descriptor + 2 kk). With N = nb U the register index is
// 4 (c U/8 + jj) + 2 v1 + v0, so chunk c's registers are acc[c U/2 .. c U/2 + U/2) in the layout above.
// ---------------------------------------------------------------------------------------------------------------

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/scalar_type.hpp>
#include <tvm/ffi/container/tensor.h>

#include "../gemm/marlin/dequant.h"
#include <algorithm>
#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {

namespace device::nvfp4_wgmma_moe {

/// \brief Threads per GEMM CTA: one producer warpgroup and two consumer warpgroups.
inline constexpr int kGemmThreads = 384;
/// \brief K elements per ring stage (4 wgmma k16 steps; one 128-byte activation row).
inline constexpr int kStageK = 64;
/// \brief Align blocks per token tile (at most).
inline constexpr int kMaxBlocksPerTile = 4;
/// \brief Bytes of Marlin weight words per stage (4 k16 rows x 2 tiles x 512 B).
inline constexpr int kStageWeightBytes = 4096;
/// \brief Bytes of Marlin scale bytes per stage (4 k16 rows x 2 tiles x 64 B).
inline constexpr int kStageScaleBytes = 512;
/// \brief Row stride (bytes) of the GEMM2 output staging: 256 B of BF16 plus 16 B padding against bank conflicts.
inline constexpr int kYRowBytes = 272;
/// \brief Dynamic shared memory the kernels may use (sm_90 opt-in maximum).
inline constexpr int kMaxSmemBytes = 232448;
inline constexpr int kPlanThreads = 1024;

/// \brief Compile-time shared-memory plan for one (U, GATED) GEMM kernel.
template <int U, bool GATED>
struct GemmConfig {
  static_assert(U == 32 || U == 64, "token block size must be 32 or 64");
  static constexpr int kActBytes = kMaxBlocksPerTile * U * 128;
  static constexpr int kStageBytes = (kActBytes + kStageWeightBytes + kStageScaleBytes + 1023) / 1024 * 1024;
  static constexpr int kStagingBytes = GATED ? kMaxBlocksPerTile * U * 128 : kMaxBlocksPerTile * U * kYRowBytes;
  // 1024 B barrier block + up to 1023 B lost to aligning the dynamic smem base.
  static constexpr int kFixedBytes = 2048 + kStagingBytes;
  static constexpr int kFit = (kMaxSmemBytes - kFixedBytes) / kStageBytes;
  static constexpr int kStages = kFit;
  static_assert(kStages >= 3, "ring too shallow");
  static_assert(2 * kStages * 8 <= 1024, "full + empty barriers must fit the 1024 B barrier block");
  static constexpr int kSmemBytes = kFixedBytes + kStages * kStageBytes;
  static_assert(kSmemBytes <= kMaxSmemBytes, "shared memory plan too large");
};

/// \brief Arguments of the GEMM kernels (passed as a __grid_constant__ struct).
struct GemmParams {
  const uint8_t* __restrict__ act;         ///< stage-major activations [K/64][cap_rows][128 B], 128B-swizzled rows
  const uint8_t* __restrict__ weight;      ///< Marlin int32 words [E][K/16][2N], as bytes
  const uint8_t* __restrict__ scale;       ///< Marlin scale bytes [E][K/16][N]
  const uint16_t* __restrict__ gscale;     ///< BF16 bits of the processed global scale gs * 2^119, [E]
  const int4* __restrict__ tiles;          ///< (expert, first align block, blocks, first compact row)
  const int32_t* __restrict__ ntiles;      ///< device scalar written by plan_kernel
  const int32_t* __restrict__ sorted_ids;  ///< GEMM2 only: moe_align_block_size sorted_token_ids
  uint8_t* __restrict__ out;               ///< GATED: Inter_t (stage-major); else y [numel][N] BF16
  int64_t act_stage_bytes;                 ///< cap_rows * 128
  int64_t out_stage_bytes;                 ///< GATED: cap_rows * 128
  int32_t n;                               ///< output channels of the Marlin GEMM (GEMM1: 2 I, GEMM2: H)
  int32_t k;                               ///< reduction size (multiple of 64)
  int32_t num_experts;                     ///< local experts in the weight tensors
  int32_t max_tiles;                       ///< capacity of tiles[]
  int32_t numel;                           ///< routes = tokens * top_k (GEMM2 row bound)
  int32_t sorted_len;                      ///< length of sorted_ids
};

// ---------------------------------------------------------------------------------------------------------------
// PTX helpers (adapted from the repositories in the attribution above)
// ---------------------------------------------------------------------------------------------------------------

SGL_DEVICE uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

SGL_DEVICE void mbar_init(uint32_t bar, uint32_t count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}

SGL_DEVICE void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile(
      "{\n.reg .pred P1;\nWAIT_%=:\n"
      "mbarrier.try_wait.parity.shared.b64 P1, [%0], %1;\n"
      "@!P1 bra WAIT_%=;\n}\n" ::"r"(bar),
      "r"(parity)
      : "memory");
}

SGL_DEVICE void mbar_arrive(uint32_t bar) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(bar) : "memory");
}

SGL_DEVICE void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}

/// global -> shared bulk copy completing on an mbarrier (async proxy). 16-byte aligned, size % 16 == 0.
SGL_DEVICE void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst),
               "l"(src),
               "r"(bytes),
               "r"(bar)
               : "memory");
}

/// shared -> global bulk copy (async proxy), tracked by this thread's bulk groups.
SGL_DEVICE void bulk_s2g(void* dst, uint32_t src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes)
               : "memory");
}
SGL_DEVICE void bulk_commit() {
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
SGL_DEVICE void bulk_wait_read_all() {
  asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
SGL_DEVICE void bulk_wait_all() {
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}
/// Orders this thread's generic shared-memory writes before later async-proxy reads (bulk store).
SGL_DEVICE void fence_proxy_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

SGL_DEVICE void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
SGL_DEVICE void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int N>
SGL_DEVICE void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}

SGL_DEVICE void named_bar_sync(int id, int n) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}

/// wgmma descriptor of a K-major, 128B-swizzled operand: rows of 128 B, 8-row atoms of 1024 B (SBO), base 1024-aligned.
SGL_DEVICE uint64_t desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= static_cast<uint64_t>((saddr & 0x3FFFF) >> 4);
  d |= static_cast<uint64_t>(1) << 16;          // LBO (unused for swizzled K-major)
  d |= static_cast<uint64_t>(1024 >> 4) << 32;  // SBO: 8 rows x 128 B
  d |= static_cast<uint64_t>(1) << 62;          // SWIZZLE_128B
  return d;
}

template <int N>
SGL_DEVICE void wgmma_rs(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t desc);

/// D[64 x 32] += A[64 x 16] (registers) * B[16 x 32] (shared, K-major), FP32 accumulate.
template <>
SGL_DEVICE void wgmma_rs<32>(float (&d)[16], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
      "{"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
      "}, "
      "{%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

/// D[64 x 64] += A[64 x 16] (registers) * B[16 x 64] (shared, K-major), FP32 accumulate.
template <>
SGL_DEVICE void wgmma_rs<64>(float (&d)[32], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
      "}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

/// D[64 x 96] += A[64 x 16] (registers) * B[16 x 96] (shared, K-major), FP32 accumulate.
template <>
SGL_DEVICE void wgmma_rs<96>(float (&d)[48], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
      "{"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47"
      "}, "
      "{%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31]),
        "+f"(d[32]),
        "+f"(d[33]),
        "+f"(d[34]),
        "+f"(d[35]),
        "+f"(d[36]),
        "+f"(d[37]),
        "+f"(d[38]),
        "+f"(d[39]),
        "+f"(d[40]),
        "+f"(d[41]),
        "+f"(d[42]),
        "+f"(d[43]),
        "+f"(d[44]),
        "+f"(d[45]),
        "+f"(d[46]),
        "+f"(d[47])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

/// D[64 x 128] += A[64 x 16] (registers) * B[16 x 128] (shared, K-major), FP32 accumulate.
template <>
SGL_DEVICE void wgmma_rs<128>(float (&d)[64], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
      "}, "
      "{%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31]),
        "+f"(d[32]),
        "+f"(d[33]),
        "+f"(d[34]),
        "+f"(d[35]),
        "+f"(d[36]),
        "+f"(d[37]),
        "+f"(d[38]),
        "+f"(d[39]),
        "+f"(d[40]),
        "+f"(d[41]),
        "+f"(d[42]),
        "+f"(d[43]),
        "+f"(d[44]),
        "+f"(d[45]),
        "+f"(d[46]),
        "+f"(d[47]),
        "+f"(d[48]),
        "+f"(d[49]),
        "+f"(d[50]),
        "+f"(d[51]),
        "+f"(d[52]),
        "+f"(d[53]),
        "+f"(d[54]),
        "+f"(d[55]),
        "+f"(d[56]),
        "+f"(d[57]),
        "+f"(d[58]),
        "+f"(d[59]),
        "+f"(d[60]),
        "+f"(d[61]),
        "+f"(d[62]),
        "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

/// D[64 x 192] += A[64 x 16] (registers) * B[16 x 192] (shared, K-major), FP32 accumulate.
template <>
SGL_DEVICE void wgmma_rs<192>(float (&d)[96], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 "
      "{"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, "
      "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, "
      "%80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95"
      "}, "
      "{%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31]),
        "+f"(d[32]),
        "+f"(d[33]),
        "+f"(d[34]),
        "+f"(d[35]),
        "+f"(d[36]),
        "+f"(d[37]),
        "+f"(d[38]),
        "+f"(d[39]),
        "+f"(d[40]),
        "+f"(d[41]),
        "+f"(d[42]),
        "+f"(d[43]),
        "+f"(d[44]),
        "+f"(d[45]),
        "+f"(d[46]),
        "+f"(d[47]),
        "+f"(d[48]),
        "+f"(d[49]),
        "+f"(d[50]),
        "+f"(d[51]),
        "+f"(d[52]),
        "+f"(d[53]),
        "+f"(d[54]),
        "+f"(d[55]),
        "+f"(d[56]),
        "+f"(d[57]),
        "+f"(d[58]),
        "+f"(d[59]),
        "+f"(d[60]),
        "+f"(d[61]),
        "+f"(d[62]),
        "+f"(d[63]),
        "+f"(d[64]),
        "+f"(d[65]),
        "+f"(d[66]),
        "+f"(d[67]),
        "+f"(d[68]),
        "+f"(d[69]),
        "+f"(d[70]),
        "+f"(d[71]),
        "+f"(d[72]),
        "+f"(d[73]),
        "+f"(d[74]),
        "+f"(d[75]),
        "+f"(d[76]),
        "+f"(d[77]),
        "+f"(d[78]),
        "+f"(d[79]),
        "+f"(d[80]),
        "+f"(d[81]),
        "+f"(d[82]),
        "+f"(d[83]),
        "+f"(d[84]),
        "+f"(d[85]),
        "+f"(d[86]),
        "+f"(d[87]),
        "+f"(d[88]),
        "+f"(d[89]),
        "+f"(d[90]),
        "+f"(d[91]),
        "+f"(d[92]),
        "+f"(d[93]),
        "+f"(d[94]),
        "+f"(d[95])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

/// D[64 x 256] += A[64 x 16] (registers) * B[16 x 256] (shared, K-major), FP32 accumulate.
template <>
SGL_DEVICE void wgmma_rs<256>(float (&d)[128], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
      "{"
      "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, "
      "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, "
      "%80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, "
      "%96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, "
      "%112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127"
      "}, "
      "{%128, %129, %130, %131}, %132, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31]),
        "+f"(d[32]),
        "+f"(d[33]),
        "+f"(d[34]),
        "+f"(d[35]),
        "+f"(d[36]),
        "+f"(d[37]),
        "+f"(d[38]),
        "+f"(d[39]),
        "+f"(d[40]),
        "+f"(d[41]),
        "+f"(d[42]),
        "+f"(d[43]),
        "+f"(d[44]),
        "+f"(d[45]),
        "+f"(d[46]),
        "+f"(d[47]),
        "+f"(d[48]),
        "+f"(d[49]),
        "+f"(d[50]),
        "+f"(d[51]),
        "+f"(d[52]),
        "+f"(d[53]),
        "+f"(d[54]),
        "+f"(d[55]),
        "+f"(d[56]),
        "+f"(d[57]),
        "+f"(d[58]),
        "+f"(d[59]),
        "+f"(d[60]),
        "+f"(d[61]),
        "+f"(d[62]),
        "+f"(d[63]),
        "+f"(d[64]),
        "+f"(d[65]),
        "+f"(d[66]),
        "+f"(d[67]),
        "+f"(d[68]),
        "+f"(d[69]),
        "+f"(d[70]),
        "+f"(d[71]),
        "+f"(d[72]),
        "+f"(d[73]),
        "+f"(d[74]),
        "+f"(d[75]),
        "+f"(d[76]),
        "+f"(d[77]),
        "+f"(d[78]),
        "+f"(d[79]),
        "+f"(d[80]),
        "+f"(d[81]),
        "+f"(d[82]),
        "+f"(d[83]),
        "+f"(d[84]),
        "+f"(d[85]),
        "+f"(d[86]),
        "+f"(d[87]),
        "+f"(d[88]),
        "+f"(d[89]),
        "+f"(d[90]),
        "+f"(d[91]),
        "+f"(d[92]),
        "+f"(d[93]),
        "+f"(d[94]),
        "+f"(d[95]),
        "+f"(d[96]),
        "+f"(d[97]),
        "+f"(d[98]),
        "+f"(d[99]),
        "+f"(d[100]),
        "+f"(d[101]),
        "+f"(d[102]),
        "+f"(d[103]),
        "+f"(d[104]),
        "+f"(d[105]),
        "+f"(d[106]),
        "+f"(d[107]),
        "+f"(d[108]),
        "+f"(d[109]),
        "+f"(d[110]),
        "+f"(d[111]),
        "+f"(d[112]),
        "+f"(d[113]),
        "+f"(d[114]),
        "+f"(d[115]),
        "+f"(d[116]),
        "+f"(d[117]),
        "+f"(d[118]),
        "+f"(d[119]),
        "+f"(d[120]),
        "+f"(d[121]),
        "+f"(d[122]),
        "+f"(d[123]),
        "+f"(d[124]),
        "+f"(d[125]),
        "+f"(d[126]),
        "+f"(d[127])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}

SGL_DEVICE uint32_t bf162_bits(bf16x2_t v) {
  return *reinterpret_cast<uint32_t*>(&v);
}

/// \brief The A fragment of one Marlin word: Marlin's own FP4 and FP8-scale decoding, then Marlin's scale().
/// \param q      the lane's Marlin word j (int32) of the tile at this k16 row
/// \param sword  the lane's scale word (bytes 4 (j >> 1) .. +3 of its 8 scale bytes), shifted left by 8 when j is
///               even: dequant_fp8_scales gives fs[1] = decode(w) and fs[0] = decode(w << 8) by the same expression,
///               so fs[1] of the pre-shifted word is the pair sub-block j uses, and the other path is dead code
SGL_DEVICE void marlin_word_to_a(uint32_t q, uint32_t sword, uint32_t (&a)[4]) {
  using marlin::dequant;
  using marlin::dequant_fp8_scales;
  bf16x2_t fb0[2], fb1[2], fs[2];
  // marlin_template.h: b_quant_0 = q << 8 -> frag_b0, b_quant_1 = q -> frag_b1 (dequant_skip_flop for FE2M1f+FE4M3fn).
  dequant<bf16x2_t, host::kFE2M1f.id(), true>(static_cast<int>(q << 8), fb0);
  dequant<bf16x2_t, host::kFE2M1f.id(), true>(static_cast<int>(q), fb1);
  dequant_fp8_scales<bf16x2_t, host::kFE4M3fn.id()>(static_cast<int>(sword), fs);
  const bf16x2_t s = fs[1];
  // marlin_template.h scale(): broadcast element 0 (frag_b0) or 1 (frag_b1) and __hmul2.
  const bf16x2_t sx = __bfloat162bfloat162(s.x);
  const bf16x2_t sy = __bfloat162bfloat162(s.y);
  a[0] = bf162_bits(__hmul2(fb0[0], sx));
  a[1] = bf162_bits(__hmul2(fb1[0], sy));
  a[2] = bf162_bits(__hmul2(fb0[1], sx));
  a[3] = bf162_bits(__hmul2(fb1[1], sy));
}

/// \brief silu(gate) * up exactly as act_and_mul_kernel<bf16, kSiLU> computes it when compiled with --use_fast_math
/// on sm_90 (`gate / (1 + expf(-gate)) * up`); the instruction sequence is that kernel's PTX, so this module does not
/// need --use_fast_math (which would also change other FP32 code here).
SGL_DEVICE float silu_mul_fast_math(float gate, float up) {
  float r;
  asm("{\n.reg .f32 t;\n"
      "mul.ftz.f32 t, %1, 0fBFB8AA3B;\n"
      "ex2.approx.ftz.f32 t, t;\n"
      "add.ftz.f32 t, t, 0f3F800000;\n"
      "div.approx.ftz.f32 t, %1, t;\n"
      "mul.ftz.f32 %0, %2, t;\n}\n"
      : "=f"(r)
      : "f"(gate), "f"(up));
  return r;
}

/// Byte offset of element (row, col) of a 128-byte, 128B-swizzled K-major row block (col = BF16 index 0..63).
SGL_DEVICE uint32_t sw128_offset(uint32_t row, uint32_t col) {
  return row * 128u + ((((col >> 3) ^ (row & 7u))) << 4) + (col & 7u) * 2u;
}

// ---------------------------------------------------------------------------------------------------------------
// Block scans for the tile plan (kPlanThreads threads)
// ---------------------------------------------------------------------------------------------------------------

template <bool kMax>
SGL_DEVICE int32_t block_inclusive_scan(int32_t v, int32_t* warp_buf, int32_t& total) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int32_t u = __shfl_up_sync(0xffffffffu, v, o);
    if (lane >= o) v = kMax ? max(v, u) : v + u;
  }
  if (lane == 31) warp_buf[warp] = v;
  __syncthreads();
  if (warp == 0) {
    int32_t w = warp_buf[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int32_t u = __shfl_up_sync(0xffffffffu, w, o);
      if (lane >= o) w = kMax ? max(w, u) : w + u;
    }
    warp_buf[lane] = w;
  }
  __syncthreads();
  if (warp > 0) {
    const int32_t p = warp_buf[warp - 1];
    v = kMax ? max(v, p) : v + p;
  }
  total = warp_buf[31];
  __syncthreads();
  return v;
}

/// \brief Builds the tile list. A tile is up to kMaxBlocksPerTile consecutive align blocks of one local expert
/// (counted from the start of that expert's run). Every block of a local expert gets a compact row base
/// (blk_lrow, multiple of U, -1 for non-local / out-of-range blocks); rows past cap_rows are dropped (bounded).
template <int U>
__global__ void __launch_bounds__(kPlanThreads, 1) plan_kernel(
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    int32_t max_blocks,
    int32_t num_experts,
    int32_t cap_rows,
    int4* __restrict__ tiles,
    int32_t* __restrict__ ntiles,
    int32_t* __restrict__ blk_lrow) {
  __shared__ int32_t warp_buf[32];
  const int32_t ntpp = *num_tokens_post_padded;
  int32_t nblk = ntpp > 0 ? ntpp / U : 0;
  nblk = nblk < max_blocks ? nblk : max_blocks;
  int32_t run_carry = -1, valid_carry = 0, tile_carry = 0;
  for (int32_t base = 0; base < max_blocks; base += kPlanThreads) {
    const int32_t b = base + static_cast<int32_t>(threadIdx.x);
    const int32_t eid = b < nblk ? expert_ids[b] : -1;
    const bool live = eid >= 0 && eid < num_experts;
    const int32_t prev = (b > 0 && b - 1 < nblk) ? expert_ids[b - 1] : -1;
    const bool run_start = live && (b == 0 || prev != eid);
    int32_t tot;
    int32_t rs = block_inclusive_scan<true>(run_start ? b : -1, warp_buf, tot);
    rs = max(rs, run_carry);
    const int32_t vincl = block_inclusive_scan<false>(live ? 1 : 0, warp_buf, tot);
    const int32_t vrow = valid_carry + vincl - (live ? 1 : 0);
    const bool fits = live && (static_cast<int64_t>(vrow) + 1) * U <= cap_rows;
    const int32_t lrow = fits ? vrow * U : -1;
    const bool tstart = fits && ((b - rs) % kMaxBlocksPerTile) == 0;
    int32_t ttot;
    const int32_t tincl = block_inclusive_scan<false>(tstart ? 1 : 0, warp_buf, ttot);
    const int32_t tidx = tile_carry + tincl - (tstart ? 1 : 0);
    if (tstart && tidx < max_blocks) {
      int32_t nb = 1;
#pragma unroll
      for (int i = 1; i < kMaxBlocksPerTile; ++i) {
        const int32_t bi = b + i;
        if (nb == i && bi < nblk && expert_ids[bi] == eid && (static_cast<int64_t>(vrow) + i + 1) * U <= cap_rows) {
          ++nb;
        }
      }
      tiles[tidx] = make_int4(eid, b, nb, lrow);
    }
    if (b < max_blocks) blk_lrow[b] = lrow;
    // carries for the next chunk: the latest run start, valid blocks so far, tiles so far
    int32_t rtot;
    block_inclusive_scan<true>(rs, warp_buf, rtot);
    run_carry = rtot;
    valid_carry += tot;
    tile_carry += ttot;
  }
  if (threadIdx.x == 0) *ntiles = tile_carry < max_blocks ? tile_carry : max_blocks;
}

/// \brief Writes x rows into X_t: row lrow of stage ks at act + ks * stage_bytes + lrow * 128, 16-byte chunk c of the
/// row at chunk c ^ (lrow & 7). Padding slots (sorted id >= numel) get zero rows. One warp per sorted position.
template <int U>
__global__ void __launch_bounds__(256) gather_kernel(
    const bf16_t* __restrict__ x,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    const int32_t* __restrict__ blk_lrow,
    uint8_t* __restrict__ act,
    int64_t stage_bytes,
    int32_t sorted_len,
    int32_t max_blocks,
    int32_t numel,
    int32_t top_k,
    int32_t hidden) {
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t warps = static_cast<int32_t>(gridDim.x * (blockDim.x >> 5));
  int32_t npos = *num_tokens_post_padded;
  npos = npos < sorted_len ? npos : sorted_len;
  const int32_t chunks = hidden >> 3;  // 16-byte chunks per row
  for (int32_t p = static_cast<int32_t>(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)); p < npos; p += warps) {
    const int32_t b = p / U;
    if (b >= max_blocks) break;
    const int32_t lr = blk_lrow[b];
    if (lr < 0) continue;
    const int64_t lrow = lr + p % U;
    const int32_t sid = sorted_ids[p];
    const bool real = sid >= 0 && sid < numel;
    const uint4* src = reinterpret_cast<const uint4*>(x + (real ? static_cast<int64_t>(sid / top_k) * hidden : 0));
    for (int32_t c = lane; c < chunks; c += 32) {
      const uint4 v = real ? src[c] : make_uint4(0u, 0u, 0u, 0u);
      const int64_t off = (c >> 3) * stage_bytes + lrow * 128 + (((c & 7) ^ (lrow & 7)) << 4);
      *reinterpret_cast<uint4*>(act + off) = v;
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// GEMM kernels
// ---------------------------------------------------------------------------------------------------------------

/// Tile fields as both GEMM roles read them: expert clamped to [0, E), blocks to [1, kMaxBlocksPerTile], so the
/// producer's byte count and the consumer's wgmma count can never disagree (a mismatch would hang the ring).
SGL_DEVICE int32_t tile_expert(const int4& ti, int32_t num_experts) {
  return ti.x < 0 ? 0 : (ti.x >= num_experts ? num_experts - 1 : ti.x);
}
SGL_DEVICE int32_t tile_blocks(const int4& ti) {
  return ti.z < 1 ? 1 : (ti.z > kMaxBlocksPerTile ? kMaxBlocksPerTile : ti.z);
}

template <int U, bool GATED, int NB, int NST>
SGL_DEVICE void consumer_item(
    const GemmParams& p,
    uint8_t* ring,
    uint8_t* staging,
    uint32_t bars,
    uint32_t& stage,
    uint32_t& phase,
    uint64_t ring_desc,
    bf16x2_t gs2,
    int32_t first_block,
    int32_t lrow0,
    int32_t rt) {
  using Cfg = GemmConfig<U, GATED>;
  constexpr int kAccN = U / 2;                           // accumulator registers per U-token chunk
  const int ctid = static_cast<int>(threadIdx.x) - 128;  // 0..255
  const int wg = ctid >> 7;
  const int w = (ctid >> 5) & 3;
  const int lane = ctid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int half = wg;  // GEMM1: 0 gate, 1 up tile; GEMM2: Marlin tile 2 rt + wg
  const int j = w;
  const uint32_t wt_lane = static_cast<uint32_t>(Cfg::kActBytes + half * 512 + 16 * lane + 4 * j);
  const uint32_t sc_lane = static_cast<uint32_t>(Cfg::kActBytes + kStageWeightBytes + half * 64 + 8 * g + 4 * (j >> 1));
  const uint32_t sshift = (j & 1) ? 0u : 8u;  // see marlin_word_to_a

  // One m64n(NB U)k16 per k16 step: the NB chunks are consecutive B rows of the stage, and CLayout_64xN puts N/8 in
  // the outermost value mode, so acc[c * kAccN + i] is register i of chunk c (the same per-element k16 chain).
  float acc[NB * kAccN];
#pragma unroll
  for (int i = 0; i < NB * kAccN; ++i)
    acc[i] = 0.f;
  uint32_t afrag[2][4];
  const int ksteps = p.k / kStageK;
  constexpr uint32_t kStageDesc = Cfg::kStageBytes >> 4;  // descriptor start-address units per stage
  const uint8_t* st = ring + stage * Cfg::kStageBytes;
  uint64_t desc = ring_desc + stage * kStageDesc;
  uint32_t prev_stage = 0;
  for (int ks = 0; ks < ksteps; ++ks) {
    mbar_wait(bars + 8 * stage, phase);
    uint32_t q[4], sw[4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      q[kk] = *reinterpret_cast<const uint32_t*>(st + wt_lane + kk * 1024);
      sw[kk] = *reinterpret_cast<const uint32_t*>(st + sc_lane + kk * 128) << sshift;
    }
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      marlin_word_to_a(q[kk], sw[kk], afrag[kk & 1]);
      wg_fence();
      wgmma_rs<NB * U>(acc, afrag[kk & 1], desc + static_cast<uint64_t>(2 * kk));
      wg_commit();
      wg_wait<1>();
      // after wait_group 1 behind this stage's first group, every group of the previous stage is complete
      if (kk == 0 && ks > 0) mbar_arrive(bars + 8 * NST + 8 * prev_stage);
    }
    prev_stage = stage;
    if (++stage == NST) {
      stage = 0;
      phase ^= 1u;
      st = ring;
      desc = ring_desc;
    } else {
      st += Cfg::kStageBytes;
      desc += kStageDesc;
    }
  }
  wg_wait<0>();
  mbar_arrive(bars + 8 * NST + 8 * prev_stage);

  // ---- epilogue: stock's rounding points ----
  // the previous item's bulk store (issued by ctid 128) has read the staging, and every thread is done with it
  if (GATED && ctid == 128) bulk_wait_read_all();
  named_bar_sync(1, 256);
  if constexpr (GATED) {
    // staging = this row tile's 64 intermediate columns per row, in the Inter_t (128B-swizzled) layout.
    const uint32_t ch_lo = 16u * j + g, ch_hi = ch_lo + 8u;
    if (half == 0) {
#pragma unroll
      for (int c = 0; c < NB; ++c) {
#pragma unroll
        for (int jj = 0; jj < U / 8; ++jj) {
          const uint32_t tok = c * U + 8 * jj + 2 * t;
          const int r = c * kAccN + 4 * jj;
          const bf16x2_t lo = __hmul2(__floats2bfloat162_rn(acc[r], acc[r + 1]), gs2);
          const bf16x2_t hi = __hmul2(__floats2bfloat162_rn(acc[r + 2], acc[r + 3]), gs2);
          *reinterpret_cast<bf16_t*>(staging + sw128_offset(tok, ch_lo)) = lo.x;
          *reinterpret_cast<bf16_t*>(staging + sw128_offset(tok + 1, ch_lo)) = lo.y;
          *reinterpret_cast<bf16_t*>(staging + sw128_offset(tok, ch_hi)) = hi.x;
          *reinterpret_cast<bf16_t*>(staging + sw128_offset(tok + 1, ch_hi)) = hi.y;
        }
      }
    }
    named_bar_sync(1, 256);
    if (half == 1) {
      // the gate partner (same warp and lane of warpgroup 0) wrote exactly these elements; loads of a batch of
      // 2 jj go before its stores so the 8 SiLU chains overlap (the bf16 pointers may alias for the compiler)
#pragma unroll
      for (int c = 0; c < NB; ++c) {
#pragma unroll
        for (int jj = 0; jj < U / 8; jj += 2) {
          float up[8], gate[8];
          uint32_t offs[8];
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int jx = jj + h;
            const uint32_t tok = c * U + 8 * jx + 2 * t;
            const int r = c * kAccN + 4 * jx;
            const bf16x2_t lo = __hmul2(__floats2bfloat162_rn(acc[r], acc[r + 1]), gs2);
            const bf16x2_t hi = __hmul2(__floats2bfloat162_rn(acc[r + 2], acc[r + 3]), gs2);
            up[4 * h + 0] = __bfloat162float(lo.x);
            up[4 * h + 1] = __bfloat162float(lo.y);
            up[4 * h + 2] = __bfloat162float(hi.x);
            up[4 * h + 3] = __bfloat162float(hi.y);
            offs[4 * h + 0] = sw128_offset(tok, ch_lo);
            offs[4 * h + 1] = sw128_offset(tok + 1, ch_lo);
            offs[4 * h + 2] = sw128_offset(tok, ch_hi);
            offs[4 * h + 3] = sw128_offset(tok + 1, ch_hi);
          }
#pragma unroll
          for (int i = 0; i < 8; ++i)
            gate[i] = __bfloat162float(*reinterpret_cast<const bf16_t*>(staging + offs[i]));
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            *reinterpret_cast<bf16_t*>(staging + offs[i]) = __float2bfloat16_rn(silu_mul_fast_math(gate[i], up[i]));
          }
        }
      }
      fence_proxy_async_smem();
      // Only the up warpgroup finishes the item: the gate warpgroup is already on the next item's wgmmas (the ring
      // lets it run up to NST - 1 stages ahead), and it touches the staging again only after the next item's first
      // barrier, which waits for ctid 128's read-wait on this store.
      named_bar_sync(2, 128);
      if (ctid == 128) {
        uint8_t* dst = p.out + static_cast<int64_t>(rt) * p.out_stage_bytes + static_cast<int64_t>(lrow0) * 128;
        bulk_s2g(dst, smem_u32(staging), static_cast<uint32_t>(NB * U * 128));
        bulk_commit();
      }
    }
  } else {
    // Each thread scatters 16-byte chunk (ctid & 15) of rows (ctid >> 4) + 16 r; its sorted ids are loaded up front
    // so the loads overlap each other and the staging writes instead of one dependent round trip per row.
    constexpr int kRowsPerThread = NB * U / 16;
    const int chunk = ctid & 15, row0 = ctid >> 4;
    const int64_t pos0 = static_cast<int64_t>(first_block) * U;
    int32_t sid[kRowsPerThread];
#pragma unroll
    for (int r = 0; r < kRowsPerThread; ++r) {
      const int64_t pos = pos0 + row0 + 16 * r;
      sid[r] = pos < p.sorted_len ? p.sorted_ids[pos] : -1;
    }
    // staging rows of kYRowBytes: this row tile's 128 output channels (BF16) per sorted position
    const int ch_lo = 64 * wg + 16 * j + g, ch_hi = ch_lo + 8;
#pragma unroll
    for (int c = 0; c < NB; ++c) {
#pragma unroll
      for (int jj = 0; jj < U / 8; ++jj) {
        const int tok = c * U + 8 * jj + 2 * t;
        const int r = c * kAccN + 4 * jj;
        const bf16x2_t lo = __hmul2(__floats2bfloat162_rn(acc[r], acc[r + 1]), gs2);
        const bf16x2_t hi = __hmul2(__floats2bfloat162_rn(acc[r + 2], acc[r + 3]), gs2);
        bf16_t* r0 = reinterpret_cast<bf16_t*>(staging + tok * kYRowBytes);
        bf16_t* r1 = reinterpret_cast<bf16_t*>(staging + (tok + 1) * kYRowBytes);
        r0[ch_lo] = lo.x;
        r1[ch_lo] = lo.y;
        r0[ch_hi] = hi.x;
        r1[ch_hi] = hi.y;
      }
    }
    named_bar_sync(1, 256);
#pragma unroll
    for (int r = 0; r < kRowsPerThread; ++r) {
      if (sid[r] < 0 || sid[r] >= p.numel) continue;
      const int row = row0 + 16 * r;
      const uint4 v = *reinterpret_cast<const uint4*>(staging + row * kYRowBytes + chunk * 16);
      *reinterpret_cast<uint4*>(p.out + (static_cast<int64_t>(sid[r]) * p.n + rt * 128 + chunk * 8) * 2) = v;
    }
  }
}

/// \brief Persistent grouped W4A16 GEMM over Marlin's NVFP4 layout. GATED: fused SiLU-mul epilogue writing Inter_t;
/// else rows of y. Items i = tile * RT + rt (RT = n / 128 row tiles) are strided over the grid; every CTA reads the
/// tile count from device memory, so no host value and no inter-CTA synchronization is needed.
template <int U, bool GATED>
__global__ void __launch_bounds__(kGemmThreads, 1) gemm_kernel(const __grid_constant__ GemmParams p) {
  using Cfg = GemmConfig<U, GATED>;
  constexpr int NST = Cfg::kStages;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  uint8_t* base = smem_raw + (((raw + 1023u) & ~1023u) - raw);
  const uint32_t bars = smem_u32(base);  // full[NST], then empty[NST]
  uint8_t* ring = base + 1024;
  uint8_t* staging = ring + NST * Cfg::kStageBytes;
  if (threadIdx.x == 0) {
    for (int s = 0; s < NST; ++s) {
      mbar_init(bars + 8 * s, 1);
      mbar_init(bars + 8 * NST + 8 * s, 256);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  int32_t ntiles = *p.ntiles;
  ntiles = ntiles < p.max_tiles ? ntiles : p.max_tiles;
  const int32_t rtiles = p.n / 128;
  const int32_t items = ntiles * rtiles;
  const int32_t ksteps = p.k / kStageK;
  const int64_t w_expert = static_cast<int64_t>(p.k) * p.n / 2;   // bytes of one expert's words
  const int64_t s_expert = static_cast<int64_t>(p.k / 16) * p.n;  // bytes of one expert's scales
  const int64_t w_row = static_cast<int64_t>(p.n) * 8;            // bytes per k16 row of words (2N int32)

  if (threadIdx.x < 128) {
    // ---------------- producer warpgroup ----------------
    // Copy q of a stage (0: activations; GEMM1 1..8 words, 9..16 scales; GEMM2 1..4 words, 5..8 scales) is issued by
    // warp q % 4, lane q / 4. cp.async.bulk takes uniform operands, so a warp issues its active lanes' copies one
    // after another; spread over the 4 warps, they run on all 4 SM sub-partitions instead of one. Only copy 0's
    // thread arms the full barrier (count 1): another warp's complete_tx may land before that arrive (the tx-count
    // goes transiently negative, which PTX allows), and the phase cannot complete before it.
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    const int q = static_cast<int>(threadIdx.x >> 5) + 4 * static_cast<int>(threadIdx.x & 31);
    if (q >= (GATED ? 17 : 9)) return;
    uint32_t stage = 0, phase = 0;
    for (int32_t item = blockIdx.x; item < items; item += gridDim.x) {
      const int32_t tile = item / rtiles, rt = item - tile * rtiles;
      const int4 ti = p.tiles[tile];
      const int32_t e = tile_expert(ti, p.num_experts);
      const int32_t nb = tile_blocks(ti);
      const uint32_t act_bytes = static_cast<uint32_t>(nb * U * 128);
      const uint8_t* act_src = p.act + static_cast<int64_t>(ti.w) * 128;
      const uint8_t* w_src = p.weight + e * w_expert;
      const uint8_t* s_src = p.scale + e * s_expert;
      for (int32_t ks = 0; ks < ksteps; ++ks) {
        mbar_wait(bars + 8 * NST + 8 * stage, phase ^ 1u);
        const uint32_t full = bars + 8 * stage;
        const uint32_t dst = smem_u32(ring + stage * Cfg::kStageBytes);
        if (q == 0) {
          mbar_expect_tx(full, act_bytes + kStageWeightBytes + kStageScaleBytes);
          bulk_g2s(dst, act_src + ks * p.act_stage_bytes, act_bytes, full);
        } else if constexpr (GATED) {
          // copies 1..8: words, 9..16: scales of (k16 row kk, gate | up tile)
          const int idx = (q - 1) & 7, kk = idx >> 1, hf = idx & 1;
          const int64_t kt = static_cast<int64_t>(ks) * 4 + kk;
          const int64_t tcol = rt + (hf ? rtiles : 0);
          if (q <= 8) {
            bulk_g2s(dst + Cfg::kActBytes + (kk * 2 + hf) * 512, w_src + kt * w_row + tcol * 512, 512, full);
          } else {
            bulk_g2s(
                dst + Cfg::kActBytes + kStageWeightBytes + (kk * 2 + hf) * 64, s_src + kt * p.n + tcol * 64, 64, full);
          }
        } else {
          // copies 1..4: words, 5..8: scales of (k16 row kk, tiles 2 rt and 2 rt + 1)
          const int kk = (q - 1) & 3;
          const int64_t kt = static_cast<int64_t>(ks) * 4 + kk;
          if (q <= 4) {
            bulk_g2s(dst + Cfg::kActBytes + kk * 1024, w_src + kt * w_row + rt * 1024, 1024, full);
          } else {
            bulk_g2s(dst + Cfg::kActBytes + kStageWeightBytes + kk * 128, s_src + kt * p.n + rt * 128, 128, full);
          }
        }
        if (++stage == NST) {
          stage = 0;
          phase ^= 1u;
        }
      }
    }
  } else {
    // ---------------- consumer warpgroups ----------------
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
    uint32_t stage = 0, phase = 0;
    const uint64_t ring_desc = desc_sw128(smem_u32(ring));
    // The next item's tile is loaded one item ahead, so the nb switch never waits on a global round trip; the
    // global scale load is issued at item start and first used in the epilogue.
    int4 ti_next = make_int4(0, 0, 1, 0);
    if (static_cast<int32_t>(blockIdx.x) < items) ti_next = p.tiles[blockIdx.x / rtiles];
    for (int32_t item = blockIdx.x; item < items; item += gridDim.x) {
      const int32_t rt = item - (item / rtiles) * rtiles;
      const int4 ti = ti_next;
      const int32_t next = item + static_cast<int32_t>(gridDim.x);
      if (next < items) ti_next = p.tiles[next / rtiles];
      const bf16x2_t gs2 = __bfloat162bfloat162(__ushort_as_bfloat16(p.gscale[tile_expert(ti, p.num_experts)]));
      switch (tile_blocks(ti)) {
        case 1:
          consumer_item<U, GATED, 1, NST>(p, ring, staging, bars, stage, phase, ring_desc, gs2, ti.y, ti.w, rt);
          break;
        case 2:
          consumer_item<U, GATED, 2, NST>(p, ring, staging, bars, stage, phase, ring_desc, gs2, ti.y, ti.w, rt);
          break;
        case 3:
          consumer_item<U, GATED, 3, NST>(p, ring, staging, bars, stage, phase, ring_desc, gs2, ti.y, ti.w, rt);
          break;
        default:
          consumer_item<U, GATED, 4, NST>(p, ring, staging, bars, stage, phase, ring_desc, gs2, ti.y, ti.w, rt);
          break;
      }
    }
    if (GATED && threadIdx.x == 256) bulk_wait_all();  // ctid 128, the thread that issued the bulk stores
  }
}

}  // namespace device::nvfp4_wgmma_moe

namespace host::nvfp4_wgmma_moe {

/// \brief Host entry points of the NVFP4 Marlin-layout wgmma MoE for one token block size U.
template <int U>
struct NvFp4MarlinWgmmaMoe {
  template <bool GATED>
  static void configure() {
    using Cfg = device::nvfp4_wgmma_moe::GemmConfig<U, GATED>;
    static bool done = false;  // a host attribute, set once per instantiation (not a stream operation)
    if (!done) {
      RuntimeDeviceCheck(cudaFuncSetAttribute(
          device::nvfp4_wgmma_moe::gemm_kernel<U, GATED>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          Cfg::kSmemBytes));
      done = true;
    }
  }

  /**
   * \brief Runs plan, gather, GEMM1 (+SiLU) and GEMM2 on the current stream. No host synchronization.
   * \param x            [M, H] BF16 expert input (after the pre-expert norm)
   * \param sorted_ids   moe_align_block_size(.., U, ..) sorted_token_ids, int32
   * \param expert_ids   its expert_ids (local expert per align block, -1 for non-local), int32
   * \param ntpp         its num_tokens_post_padded, int32 [1]
   * \param w13, s13, gs13  Marlin w13 words [E, H/16, 4I] int32, scales [E, H/16, 2I] (1 byte), gs [E] BF16
   * \param w2, s2, gs2     Marlin w2 words [E, I/16, 2H] int32, scales [E, I/16, H], gs [E] BF16
   * \param tiles, ntiles, blk_lrow  plan scratch: int32 [B, 4], [1], [B] with B = expert_ids.size(0)
   * \param act          scratch, at least cap_rows * H * 2 bytes (X_t), 16-byte aligned
   * \param inter        scratch, at least cap_rows * I * 2 bytes (Inter_t), 16-byte aligned
   * \param y            [M * top_k, H] BF16 output (may alias act: GEMM2 runs after GEMM1 has consumed X_t)
   */
  static void
  run(tvm::ffi::TensorView x,
      tvm::ffi::TensorView sorted_ids,
      tvm::ffi::TensorView expert_ids,
      tvm::ffi::TensorView ntpp,
      tvm::ffi::TensorView w13,
      tvm::ffi::TensorView s13,
      tvm::ffi::TensorView gs13,
      tvm::ffi::TensorView w2,
      tvm::ffi::TensorView s2,
      tvm::ffi::TensorView gs2,
      tvm::ffi::TensorView tiles,
      tvm::ffi::TensorView ntiles,
      tvm::ffi::TensorView blk_lrow,
      tvm::ffi::TensorView act,
      tvm::ffi::TensorView inter,
      tvm::ffi::TensorView y,
      int64_t top_k,
      int64_t cap_rows,
      int64_t num_sms) {
    using namespace device::nvfp4_wgmma_moe;
    auto M = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"hidden"};
    auto E = SymbolicSize{"num_experts"};
    auto KT1 = SymbolicSize{"hidden_div16"};
    auto W1 = SymbolicSize{"w13_words"};
    auto N1 = SymbolicSize{"gemm1_n"};
    auto KT2 = SymbolicSize{"inter_div16"};
    auto W2 = SymbolicSize{"w2_words"};
    auto S = SymbolicSize{"sorted_len"};
    auto B = SymbolicSize{"max_blocks"};
    auto R = SymbolicSize{"routes"};
    auto A1 = SymbolicSize{"act_bytes"};
    auto A2 = SymbolicSize{"inter_bytes"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(x);
    TensorMatcher({S}).with_dtype<int32_t>().with_device(device).verify(sorted_ids);
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(expert_ids).verify(blk_lrow);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(ntpp).verify(ntiles);
    TensorMatcher({E, KT1, W1}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(w13);
    TensorMatcher({E, KT1, N1}).with_dtype<fp8_e4m3_t, uint8_t>().with_device(device).ensure_alignment(16).verify(s13);
    TensorMatcher({E}).with_dtype<bf16_t>().with_device(device).verify(gs13).verify(gs2);
    TensorMatcher({E, KT2, W2}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(w2);
    TensorMatcher({E, KT2, H}).with_dtype<fp8_e4m3_t, uint8_t>().with_device(device).ensure_alignment(16).verify(s2);
    TensorMatcher({B, 4}).with_dtype<int32_t>().with_device(device).ensure_alignment(16).verify(tiles);
    // Only cp.async.bulk's 16 B: the X_t / Inter_t swizzle follows the logical row, not the address, and the
    // 1024 B the swizzled stages need is shared-memory alignment, set in the kernel.
    TensorMatcher({A1}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(act);
    TensorMatcher({A2}).with_dtype<uint8_t>().with_device(device).ensure_alignment(16).verify(inter);
    TensorMatcher({R, H}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(y);

    const int64_t m = M.unwrap(), h = H.unwrap(), e = E.unwrap(), n1 = N1.unwrap(), i = n1 / 2;
    const int64_t routes = R.unwrap(), max_blocks = B.unwrap(), sorted_len = S.unwrap();
    CHECK_HOST(top_k > 0 && routes == m * top_k) << "y rows " << routes << " != tokens * top_k";
    CHECK_HOST(h % 128 == 0 && h * 16 == KT1.unwrap() * 256) << "hidden must be a multiple of 128";
    CHECK_HOST(n1 % 128 == 0 && W1.unwrap() == 2 * n1) << "bad w13 shape";
    CHECK_HOST(KT2.unwrap() * 16 == i && W2.unwrap() == 2 * h) << "bad w2 shape";
    CHECK_HOST(i % kStageK == 0) << "intermediate size must be a multiple of 64";
    CHECK_HOST(cap_rows > 0 && cap_rows % 8 == 0) << "cap_rows must be a positive multiple of 8";
    CHECK_HOST(A1.unwrap() >= cap_rows * h * 2 && A2.unwrap() >= cap_rows * i * 2) << "scratch too small";
    CHECK_HOST(cap_rows * h * 2 < (int64_t{1} << 62)) << "scratch too large";
    CHECK_HOST(routes < (int64_t{1} << 31) && max_blocks < (int64_t{1} << 31) && cap_rows < (int64_t{1} << 31))
        << "sizes exceed int32 indexing";
    CHECK_HOST(num_sms > 0) << "num_sms";
    if (m == 0) return;

    const DLDevice dev = device.unwrap();
    configure<true>();
    configure<false>();
    auto* ntpp_p = static_cast<const int32_t*>(ntpp.data_ptr());
    auto* tiles_p = static_cast<int4*>(tiles.data_ptr());
    auto* ntiles_p = static_cast<int32_t*>(ntiles.data_ptr());
    auto* lrow_p = static_cast<int32_t*>(blk_lrow.data_ptr());
    auto* sorted_p = static_cast<const int32_t*>(sorted_ids.data_ptr());

    LaunchKernel(1, kPlanThreads, dev)(
        plan_kernel<U>,
        static_cast<const int32_t*>(expert_ids.data_ptr()),
        ntpp_p,
        static_cast<int32_t>(max_blocks),
        static_cast<int32_t>(e),
        static_cast<int32_t>(cap_rows),
        tiles_p,
        ntiles_p,
        lrow_p);

    const int64_t gather_ctas = std::min<int64_t>((sorted_len + 7) / 8, num_sms * 16);
    LaunchKernel(static_cast<uint32_t>(std::max<int64_t>(gather_ctas, 1)), 256, dev)(
        gather_kernel<U>,
        static_cast<const bf16_t*>(x.data_ptr()),
        sorted_p,
        ntpp_p,
        static_cast<const int32_t*>(lrow_p),
        static_cast<uint8_t*>(act.data_ptr()),
        cap_rows * 128,
        static_cast<int32_t>(sorted_len),
        static_cast<int32_t>(max_blocks),
        static_cast<int32_t>(routes),
        static_cast<int32_t>(top_k),
        static_cast<int32_t>(h));

    GemmParams p1{};
    p1.act = static_cast<const uint8_t*>(act.data_ptr());
    p1.weight = static_cast<const uint8_t*>(w13.data_ptr());
    p1.scale = static_cast<const uint8_t*>(s13.data_ptr());
    p1.gscale = static_cast<const uint16_t*>(gs13.data_ptr());
    p1.tiles = tiles_p;
    p1.ntiles = ntiles_p;
    p1.sorted_ids = sorted_p;
    p1.out = static_cast<uint8_t*>(inter.data_ptr());
    p1.act_stage_bytes = cap_rows * 128;
    p1.out_stage_bytes = cap_rows * 128;
    p1.n = static_cast<int32_t>(n1);
    p1.k = static_cast<int32_t>(h);
    p1.num_experts = static_cast<int32_t>(e);
    p1.max_tiles = static_cast<int32_t>(max_blocks);
    p1.numel = static_cast<int32_t>(routes);
    p1.sorted_len = static_cast<int32_t>(sorted_len);
    LaunchKernel(static_cast<uint32_t>(num_sms), kGemmThreads, dev, GemmConfig<U, true>::kSmemBytes)(
        gemm_kernel<U, true>, p1);

    GemmParams p2 = p1;
    p2.act = static_cast<const uint8_t*>(inter.data_ptr());
    p2.weight = static_cast<const uint8_t*>(w2.data_ptr());
    p2.scale = static_cast<const uint8_t*>(s2.data_ptr());
    p2.gscale = static_cast<const uint16_t*>(gs2.data_ptr());
    p2.out = static_cast<uint8_t*>(y.data_ptr());
    p2.out_stage_bytes = 0;
    p2.n = static_cast<int32_t>(h);
    p2.k = static_cast<int32_t>(i);
    LaunchKernel(static_cast<uint32_t>(num_sms), kGemmThreads, dev, GemmConfig<U, false>::kSmemBytes)(
        gemm_kernel<U, false>, p2);
  }
};

}  // namespace host::nvfp4_wgmma_moe

using host::nvfp4_wgmma_moe::NvFp4MarlinWgmmaMoe;

}  // namespace sglang
