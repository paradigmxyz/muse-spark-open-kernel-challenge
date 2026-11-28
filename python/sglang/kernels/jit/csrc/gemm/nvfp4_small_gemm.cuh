/// \file nvfp4_small_gemm.cuh
/// \brief NVFP4 (W4A16) expert GEMM for routing blocks of eight rows: the batches of a decode
/// step, where an expert holds a handful of routes and a block costs one pass over its weight.
///
/// Same values as Marlin: its dequantization of a word (placed code bits, `dequant_fp4_placed`),
/// its scale multiply, FP32 accumulation, `bf16(acc) * global scale` at the end. The order of the
/// FP32 sums over K differs from Marlin's (as Marlin's own differs with its grid).

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/scalar_type.hpp>
#include <sgl_kernel/utils.cuh>

#include "marlin/dequant.h"
#include "marlin/marlin.cuh"
#include "marlin/marlin_dtypes.cuh"
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

namespace sglang {
namespace nvfp4_small {

using bf16 = bf16_t;

constexpr int kRows = 8;      // rows of a block: the columns of one MMA
constexpr int kTiles = 4;     // 16-column tiles of a warp: the four words of a 16-byte load
constexpr int kColumns = 64;  // output columns of a CTA
// Blocks of a rung's grid: 1,024 CTAs or more for a weight of 4,096 rows.
constexpr int kRungBlocks = 16;

struct Params {
  const bf16* __restrict__ a;
  bf16* __restrict__ c;
  const uint32_t* __restrict__ w;        // [experts][K / 16][2 * N] packed FP4 words, Marlin layout, placed bits
  const uint8_t* __restrict__ scales;    // [experts][K / 16][N] E4M3, Marlin layout
  const uint16_t* __restrict__ scale2;   // [experts] bf16
  const int32_t* __restrict__ sorted_ids;
  const int32_t* __restrict__ expert_ids;
  const int32_t* __restrict__ counts;    // [padded rows, inactive blocks]
  int32_t num_rows;                      // rows of c
  int32_t top_k;                         // row of a = row of c / top_k
};

__device__ __forceinline__ void mma_m16n8k16(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

/// 64 output columns of a block, by one CTA.
template <int N, int K, int kWarps, int kAhead>
__device__ __forceinline__ void block_columns(const Params& params, const int block) {
  constexpr int kBlocksK = K / 16;
  constexpr int kWordsW = 2 * N;  // per 16 columns of K
  constexpr int kWordsS = N / 4;
  constexpr int kStepsWarp = kBlocksK / kWarps;
  static_assert(kBlocksK % kWarps == 0 && kStepsWarp % kAhead == 0);

  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int g = lane / 4;
  const int t = lane % 4;
  const int64_t expert = params.expert_ids[block];
  const int column_tile = blockIdx.x;
  const int k_first = (tid / 32) * kStepsWarp;  // this warp's first 16 columns of K

  const int id = params.sorted_ids[block * kRows + g];
  const bool real = id < params.num_rows;
  const uint32_t x_mask = real ? 0xffffffffu : 0u;
  const uint32_t* x_ptr =
      reinterpret_cast<const uint32_t*>(params.a + static_cast<int64_t>(real ? id / params.top_k : 0) * K) + t;
  const uint4* w_ptr =
      reinterpret_cast<const uint4*>(params.w + expert * kBlocksK * kWordsW + column_tile * 128 + lane * 4);
  const uint64_t* s_ptr = reinterpret_cast<const uint64_t*>(
      reinterpret_cast<const uint32_t*>(params.scales) + expert * kBlocksK * kWordsS + column_tile * 16 + g * 2);

  float acc[kTiles][4];
#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[j][i] = 0.f;
  }

  uint4 w_q[kAhead];
  uint64_t s_q[kAhead];
  uint32_t x_q[kAhead][2];
  const auto load = [&](const int slot, const int step) {
    w_q[slot] = __ldg(w_ptr + static_cast<int64_t>(k_first + step) * (kWordsW / 4));
    s_q[slot] = __ldg(s_ptr + static_cast<int64_t>(k_first + step) * (kWordsS / 2));
    x_q[slot][0] = __ldg(x_ptr + (k_first + step) * 8);
    x_q[slot][1] = __ldg(x_ptr + (k_first + step) * 8 + 4);
  };
#pragma unroll
  for (int slot = 0; slot < kAhead; ++slot) load(slot, slot);
  for (int step = 0; step < kStepsWarp; step += kAhead) {
#pragma unroll
    for (int slot = 0; slot < kAhead; ++slot) {
      const uint32_t words[kTiles] = {w_q[slot].x, w_q[slot].y, w_q[slot].z, w_q[slot].w};
      const uint32_t scale_words[2] = {static_cast<uint32_t>(s_q[slot]), static_cast<uint32_t>(s_q[slot] >> 32)};
      const uint32_t x_now[2] = {x_q[slot][0] & x_mask, x_q[slot][1] & x_mask};
      if (step + kAhead < kStepsWarp) load(slot, step + slot + kAhead);
#pragma unroll
      for (int j = 0; j < kTiles; ++j) {
        bf16x2_t b0[2], b1[2];
        device::marlin::dequant_fp4_placed(words[j], b0, b1);
        const uint32_t scale_word = scale_words[j / 2];
        const uint32_t scale_bits =
            (__funnelshift_l(scale_word, scale_word, j % 2 == 0 ? 4 : 28) & 0x07F007F0) |
            (__funnelshift_l(scale_word, scale_word, j % 2 == 0 ? 7 : 31) & 0x40004000);
        const bf16x2_t scale = *reinterpret_cast<const bf16x2_t*>(&scale_bits);
        const bf16x2_t s0 = __low2bfloat162(scale);
        const bf16x2_t s1 = __high2bfloat162(scale);
        b0[0] = __hmul2(b0[0], s0);
        b0[1] = __hmul2(b0[1], s0);
        b1[0] = __hmul2(b1[0], s1);
        b1[1] = __hmul2(b1[1], s1);
        const uint32_t* r0 = reinterpret_cast<const uint32_t*>(b0);
        const uint32_t* r1 = reinterpret_cast<const uint32_t*>(b1);
        const uint32_t frag[4] = {r0[0], r1[0], r0[1], r1[1]};
        mma_m16n8k16(acc[j], frag, x_now);
      }
    }
  }

  __shared__ float partial[kWarps][32][kTiles * 4];
#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
#pragma unroll
    for (int i = 0; i < 4; ++i) partial[tid / 32][lane][j * 4 + i] = acc[j][i];
  }
  __syncthreads();
  if (tid < 32) {
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float sum = acc[j][i];
#pragma unroll
        for (int warp = 1; warp < kWarps; ++warp) sum += partial[warp][lane][j * 4 + i];
        acc[j][i] = sum;
      }
    }

    const uint16_t scale2_bits = params.scale2[expert];
    const bf16_t global_scale = *reinterpret_cast<const bf16_t*>(&scale2_bits);
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int row = params.sorted_ids[block * kRows + 2 * t + e];
      if (row < params.num_rows) {
        bf16* out = params.c + static_cast<int64_t>(row) * N + column_tile * kColumns + g;
#pragma unroll
        for (int j = 0; j < kTiles; ++j) {
          out[j * 16] = __hmul(__float2bfloat16(acc[j][e]), global_scale);
          out[j * 16 + 8] = __hmul(__float2bfloat16(acc[j][2 + e]), global_scale);
        }
      }
    }
  }
}

/// One CTA per block and 64 output columns, for a tile that takes a whole batch.
template <int N, int K, int kWarps, int kAhead>
__global__ void __launch_bounds__(32 * kWarps) nvfp4_small_gemm_kernel(const Params params) {
  const int block = params.counts[1] + blockIdx.y;
  if (block >= params.counts[0] / kRows) return;
  block_columns<N, K, kWarps, kAhead>(params, block);
}

/// The same for a tile that may turn out empty (the lower rung of a ladder), where a grid over
/// the capacity would cost microseconds in CTAs that return at once: the grid holds kRungBlocks
/// blocks and a CTA takes every kRungBlocks-th block in use.
template <int N, int K, int kWarps, int kAhead>
__global__ void __launch_bounds__(32 * kWarps) nvfp4_small_gemm_rung_kernel(const Params params) {
  const int blocks_end = params.counts[0] / kRows;
  for (int block = params.counts[1] + blockIdx.y; block < blocks_end; block += gridDim.y) {
    block_columns<N, K, kWarps, kAhead>(params, block);
    __syncthreads();  // the next block reuses the shared partial sums
  }
}

template <int N, int K, int kWarps, int kAhead>
struct Nvfp4SmallGemm {
  static_assert(N % kColumns == 0);

  /// `c[row] = a[row / top_k] @ w[expert]^T` for the rows of 8-row blocks in the
  /// moe_align_block_size layout, with the `[padded rows, inactive blocks]` pair of that layout.
  static void run(
      const tvm::ffi::TensorView a,
      const tvm::ffi::TensorView c,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView scales,
      const tvm::ffi::TensorView scale2,
      const tvm::ffi::TensorView sorted_ids,
      const tvm::ffi::TensorView expert_ids,
      const tvm::ffi::TensorView counts,
      const int64_t top_k,
      const int64_t max_blocks,
      const bool rung) {
    using namespace host;
    const auto params = Params{
        .a = static_cast<const bf16*>(a.data_ptr()),
        .c = static_cast<bf16*>(c.data_ptr()),
        .w = static_cast<const uint32_t*>(w.data_ptr()),
        .scales = static_cast<const uint8_t*>(scales.data_ptr()),
        .scale2 = static_cast<const uint16_t*>(scale2.data_ptr()),
        .sorted_ids = static_cast<const int32_t*>(sorted_ids.data_ptr()),
        .expert_ids = static_cast<const int32_t*>(expert_ids.data_ptr()),
        .counts = static_cast<const int32_t*>(counts.data_ptr()),
        .num_rows = static_cast<int32_t>(c.size(0)),
        .top_k = static_cast<int32_t>(top_k),
    };
    RuntimeCheck(c.size(1) == N && a.size(1) == K, "shapes other than the module's");
    RuntimeCheck(sorted_ids.size(0) >= max_blocks * kRows, "fewer sorted ids than blocks of 8 rows");
    if (max_blocks == 0) return;
    const cudaStream_t stream = LaunchKernel::resolve_device(a.device());
    if (rung) {
      const dim3 grid(N / kColumns, static_cast<unsigned>(std::min<int64_t>(max_blocks, kRungBlocks)));
      nvfp4_small_gemm_rung_kernel<N, K, kWarps, kAhead><<<grid, 32 * kWarps, 0, stream>>>(params);
    } else {
      const dim3 grid(N / kColumns, static_cast<unsigned>(max_blocks));
      nvfp4_small_gemm_kernel<N, K, kWarps, kAhead><<<grid, 32 * kWarps, 0, stream>>>(params);
    }
    RuntimeDeviceCheck(cudaGetLastError());
  }
};

}  // namespace nvfp4_small
}  // namespace sglang
