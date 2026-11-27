/**
 * \brief One-pass NVFP4 -> BF16 expansion of Marlin-packed MoE experts.
 *
 * q:      int32 [E, size_k / 16, 2 * size_n], gptq_marlin_repack tiles of 16 (k) x 64 (n) = 128 words.
 * scales: uint8 [E, size_k / 16, size_n], nvfp4_marlin_process_scales bytes.
 * counts: int32 [>= e0 + num], rows routed to each expert; experts with none are skipped.
 * out:    bf16 [>= num, size_n, size_k], expert e0 + i in out[i] (row-major, the layout torch._grouped_mm takes
 *         through a transpose); the per-expert global scale is not applied.
 *
 * The kernel is bound by HBM bytes (per Muse Spark expert 28.3 MB read, 100.7 MB written), so it moves whole tiles:
 * each warp loads one or two Marlin tiles with one 128-bit load per lane (a warp reads 512 contiguous bytes per tile),
 * decodes them in registers, and writes the bf16 pairs into a shared-memory block of 64 rows x (16 * kKTiles) k. The
 * CTA then writes that block back with 128-bit stores, so every warp store covers whole 256- or 512-byte row segments
 * (no partial 32-byte sectors). The k chunk is the fastest grid index, so co-resident CTAs finish whole output rows.
 *
 * Word w = 16c + 4r + wp of a tile holds, in nibble 4a + 2b + h, the element (k = 16kt + 2r + a + 8h,
 * n = 64nt + 16wp + c + 8b); the scale of (kt, n) is byte 64nt + 8c + 4(wp / 2) + (wp % 2) + 2b of row kt, and each
 * byte is the top byte of fp16(s * 2^7) << 1. Lane 4c + r loads words 4(4c + r) .. +3 (wp = 0 .. 3) and the eight
 * scale bytes 8c .. 8c + 7, which are exactly the scales those words need.
 *
 * Numerics: the arithmetic of the Triton dequant this kernel replaces, so the output is bit-identical: the E2M1 value
 * exactly in FP32 (sign included, so code 8 is -0), the scale fp16(byte << 7) in FP32 times 2^-7, one FP32 multiply
 * (exact: at most 6 significant bits), then round-to-nearest to bf16.
 */

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace marlin_nvfp4_dequant {

inline constexpr int kWarps = 8;
inline constexpr int kThreads = kWarps * 32;
inline constexpr int kTileK = 16;
inline constexpr int kTileN = 64;
inline constexpr int kTileWords = 128;

struct Params {
  const uint4* __restrict__ q;
  const uint8_t* __restrict__ scales;
  const int32_t* __restrict__ counts;
  uint4* __restrict__ out;
  int64_t size_n;
  int64_t size_k;
  int64_t e0;
};

/// \brief Element (shift / 4) of a Marlin word as float32: E2M1 0, 0.5, 1, 1.5, 2, 3, 4, 6, negated for sign 1.
template <int kShift>
__device__ __forceinline__ float e2m1_to_f32(uint32_t q) {
  const uint32_t m = (q >> kShift) & 7u;
  // m >= 2: exponent 126 + m / 2, top mantissa bit m % 2; m = 0, 1: 0 and 0.5 (bit pattern 0x3F000000).
  const uint32_t mag = m < 2u ? m * 0x3F000000u : (m << 22) + 0x3F000000u;
  const uint32_t sign = (q >> (kShift + 3)) << 31;
  return __uint_as_float(mag | sign);
}

/// \brief A Marlin scale byte as float32: fp16 bits (byte << 7) times 2^-7 (undoes nvfp4_marlin_process_scales).
__device__ __forceinline__ float marlin_scale_to_f32(uint32_t byte) {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(static_cast<unsigned short>(byte << 7)));
  return f * 0.0078125f;
}

/// \brief bf16x2 of (lo, hi) rounded to nearest; lo lands in the low half (the lower k index).
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}

/// \brief The four bf16 pairs of word `q` for its (wp, b): rows 16wp + c + 8b, pairs r and r + 4 of k tile `tile`.
template <int kWp, int kB, int kPitch>
__device__ __forceinline__ void decode_rows(uint32_t q, float scale, uint32_t* smem, int c, int r, int tile) {
  constexpr int kLo0 = 8 * kB;   // nibble 2b (a = 0, h = 0); a = 1 is 4 nibbles up (16 bits)
  constexpr int kLo1 = kLo0 + 4; // nibble 2b + 1 (h = 1: k + 8)
  uint32_t* row = smem + (16 * kWp + 8 * kB + c) * kPitch + 8 * tile + r;
  row[0] = pack_bf16x2(e2m1_to_f32<kLo0>(q) * scale, e2m1_to_f32<kLo0 + 16>(q) * scale);
  row[4] = pack_bf16x2(e2m1_to_f32<kLo1>(q) * scale, e2m1_to_f32<kLo1 + 16>(q) * scale);
}

/// \brief Expand one block of kTilesPerWarp * kWarps k tiles x one n tile of one expert.
/// \tparam kTilesPerWarp Marlin tiles each warp loads (1 or 2), i.e. 8 or 16 k tiles per CTA.
template <int kTilesPerWarp>
__global__ void __launch_bounds__(kThreads, 4) marlin_nvfp4_dequant_kernel(const __grid_constant__ Params params) {
  constexpr int kKTiles = kTilesPerWarp * kWarps;
  constexpr int kRowWords = kKTiles * kTileK / 2;  // bf16 pairs per block row
  constexpr int kPitch = kRowWords + 4;            // +16 B: lanes 4c + r hit banks 4c + r (STS.32), rows stay 16-B aligned
  constexpr int kChunksPerRow = kRowWords / 4;     // 16-byte chunks per block row
  static_assert(kTilesPerWarp == 1 || kTilesPerWarp == 2, "one or two tiles per warp");
  static_assert(kPitch % 32 == 4, "the row pitch must be 4 words mod 32 for conflict-free stores");
  static_assert((kTileN * kChunksPerRow) % kThreads == 0, "whole store iterations");
  __shared__ __align__(16) uint32_t smem[kTileN * kPitch];

  const int64_t e = params.e0 + blockIdx.y;
  if (params.counts[e] == 0) return;
  const uint4* __restrict__ q_ptr = params.q;
  const uint8_t* __restrict__ s_ptr = params.scales;
  uint4* __restrict__ out_ptr = params.out;
  const int64_t size_n = params.size_n;
  const int64_t size_k = params.size_k;
  const int64_t k_tiles = size_k / kTileK;
  const int64_t k_chunks = k_tiles / kKTiles;
  const int64_t nt = blockIdx.x / k_chunks;
  const int64_t kc = blockIdx.x - nt * k_chunks;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int c = lane >> 2;
  const int r = lane & 3;

  // Issue every load first: one 128-bit load of four words and one 64-bit load of eight scale bytes per tile.
  uint4 words[kTilesPerWarp];
  uint2 bytes[kTilesPerWarp];
#pragma unroll
  for (int i = 0; i < kTilesPerWarp; ++i) {
    const int64_t kt_row = e * k_tiles + kc * kKTiles + warp * kTilesPerWarp + i;
    words[i] = SGLANG_LDG(q_ptr + (kt_row * 2 * size_n + nt * kTileWords) / 4 + lane);
    bytes[i] = SGLANG_LDG(reinterpret_cast<const uint2*>(s_ptr + kt_row * size_n + nt * kTileN + 8 * c));
  }

#pragma unroll
  for (int i = 0; i < kTilesPerWarp; ++i) {
    const int tile = warp * kTilesPerWarp + i;
    const uint32_t lo4 = bytes[i].x;  // scale bytes 8c + 0 .. 3
    const uint32_t hi4 = bytes[i].y;  // scale bytes 8c + 4 .. 7
    // Scale byte of (wp, b): 4(wp / 2) + (wp % 2) + 2b.
    decode_rows<0, 0, kPitch>(words[i].x, marlin_scale_to_f32(lo4 & 0xFFu), smem, c, r, tile);
    decode_rows<0, 1, kPitch>(words[i].x, marlin_scale_to_f32((lo4 >> 16) & 0xFFu), smem, c, r, tile);
    decode_rows<1, 0, kPitch>(words[i].y, marlin_scale_to_f32((lo4 >> 8) & 0xFFu), smem, c, r, tile);
    decode_rows<1, 1, kPitch>(words[i].y, marlin_scale_to_f32(lo4 >> 24), smem, c, r, tile);
    decode_rows<2, 0, kPitch>(words[i].z, marlin_scale_to_f32(hi4 & 0xFFu), smem, c, r, tile);
    decode_rows<2, 1, kPitch>(words[i].z, marlin_scale_to_f32((hi4 >> 16) & 0xFFu), smem, c, r, tile);
    decode_rows<3, 0, kPitch>(words[i].w, marlin_scale_to_f32((hi4 >> 8) & 0xFFu), smem, c, r, tile);
    decode_rows<3, 1, kPitch>(words[i].w, marlin_scale_to_f32(hi4 >> 24), smem, c, r, tile);
  }
  __syncthreads();

  // Write the block back: each warp store covers 32 consecutive 16-byte chunks = whole row segments.
  const int64_t row_chunks = size_k / 8;  // 16-byte chunks per output row
  uint4* __restrict__ dst =
      out_ptr + (static_cast<int64_t>(blockIdx.y) * size_n + nt * kTileN) * row_chunks + kc * kChunksPerRow;
  const uint4* smem4 = reinterpret_cast<const uint4*>(smem);
#pragma unroll
  for (int it = 0; it < kTileN * kChunksPerRow / kThreads; ++it) {
    const int id = it * kThreads + static_cast<int>(threadIdx.x);
    const int row = id / kChunksPerRow;
    const int chunk = id % kChunksPerRow;
    dst[row * row_chunks + chunk] = smem4[row * (kPitch / 4) + chunk];
  }
}

}  // namespace marlin_nvfp4_dequant

/**
 * \brief Expand experts e0 .. e0 + num - 1 of a Marlin NVFP4 bank into out[0 .. num - 1].
 * \tparam kTilesPerWarp Marlin tiles per warp (1 or 2); size_k / 16 must be a multiple of 8 * kTilesPerWarp.
 */
template <int kTilesPerWarp>
struct MarlinNvfp4Dequant {
  static void
  run(const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView scales,
      const tvm::ffi::TensorView counts,
      const tvm::ffi::TensorView out,
      int64_t e0,
      int64_t num) {
    using namespace host;
    namespace dq = marlin_nvfp4_dequant;

    auto E = SymbolicSize{"num_experts"};
    auto KT = SymbolicSize{"size_k / 16"};
    auto N2 = SymbolicSize{"2 * size_n"};
    auto N = SymbolicSize{"size_n"};
    auto K = SymbolicSize{"size_k"};
    auto G = SymbolicSize{"out_experts"};
    auto C = SymbolicSize{"num_counts"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({E, KT, N2}).with_dtype<int32_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(q);
    TensorMatcher({E, KT, N}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).ensure_alignment(8).verify(scales);
    TensorMatcher({C}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(counts);
    TensorMatcher({G, N, K}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(out);

    const int64_t num_experts = E.unwrap();
    const int64_t k_tiles = KT.unwrap();
    const int64_t size_n = N.unwrap();
    const int64_t size_k = K.unwrap();
    constexpr int64_t kKTiles = dq::kWarps * kTilesPerWarp;
    CHECK_HOST(N2.unwrap() == 2 * size_n) << "q's last dim " << N2.unwrap() << " != 2 * size_n " << 2 * size_n;
    CHECK_HOST(size_k == k_tiles * dq::kTileK) << "out's size_k " << size_k << " != 16 * q.shape[1] " << k_tiles;
    CHECK_HOST(size_n % dq::kTileN == 0) << "size_n " << size_n << " is not a multiple of " << dq::kTileN;
    CHECK_HOST(k_tiles % kKTiles == 0) << "size_k / 16 = " << k_tiles << " is not a multiple of " << kKTiles;
    CHECK_HOST(e0 >= 0 && num >= 0 && e0 + num <= num_experts && e0 + num <= C.unwrap() && num <= G.unwrap())
        << "experts [" << e0 << ", " << e0 + num << ") out of range (bank " << num_experts << ", counts "
        << C.unwrap() << ", out " << G.unwrap() << ")";
    const int64_t blocks = (size_n / dq::kTileN) * (k_tiles / kKTiles);
    CHECK_HOST(blocks < (int64_t{1} << 31) && num < 65536) << "grid too large: " << blocks << " x " << num;
    if (num == 0) return;

    const auto params = dq::Params{
        .q = static_cast<const uint4*>(q.data_ptr()),
        .scales = static_cast<const uint8_t*>(scales.data_ptr()),
        .counts = static_cast<const int32_t*>(counts.data_ptr()),
        .out = static_cast<uint4*>(out.data_ptr()),
        .size_n = size_n,
        .size_k = size_k,
        .e0 = e0,
    };
    const dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(num));
    LaunchKernel(grid, dq::kThreads, device.unwrap())(dq::marlin_nvfp4_dequant_kernel<kTilesPerWarp>, params);
  }
};

}  // namespace sglang
