/*
 * Stage order of the activations the SM90 wgmma expert GEMM reads (moe_wna16_wgmma_sm90.cuh).
 *
 * A routing block's rows are stored as [K / kStageK stages][block rows][kStageK values]: one stage is the
 * shared-memory operand of four k16 wgmma steps, each 128-byte row segment in the 128 B swizzle, so a
 * stage is one contiguous copy.
 */

#pragma once

namespace sglang {

namespace device::moe_wgmma {

constexpr int kStageK = 64;  // K per stage: four k16 wgmma steps

// Rows per routing block and tile: 256, the largest wgmma N, or 192 for batches with few rows per expert.
constexpr bool is_block_rows(long long rows) {
  return rows == 256 || rows == 192;
}

// Bytes of one stage of a block of `block_rows` rows in BF16.
constexpr int stage_bytes(int block_rows) {
  return block_rows * kStageK * 2;
}

// Offset of the 16-byte chunk `chunk` (8 values) of row `row` inside a stage, in the 128 B swizzle.
constexpr int stage_chunk_offset(int row, int chunk) {
  return row * 128 + ((chunk ^ (row & 7)) << 4);
}

}  // namespace device::moe_wgmma

}  // namespace sglang
