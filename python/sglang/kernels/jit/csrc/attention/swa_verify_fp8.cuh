// Sliding-window attention for a speculative verify block over a paged FP8
// (E4M3) KV cache with one token per page: every request adds kQLen query
// tokens that sit at the end of its key sequence, causal inside the block, each
// seeing itself and the `window` keys before it.
//
// The block's tokens share one key range, so one pass over it serves all
// kQLen x kGroup queries of a KV head. `partial_kernel` runs a CTA per
// (request, KV head, key split): each warp holds 16 query rows as an m16n8k16
// A operand and walks its split in 16-key tiles (QK^T, masked online softmax,
// PV). `combine_kernel` merges the splits of every output row. Neither kernel
// waits on another CTA or uses shared memory. Queries, keys and values are expanded to BF16 and the
// probabilities stay BF16 with FP32 accumulation.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>

namespace sglang {

namespace swa_verify {

constexpr int kHeadDim = 64;
constexpr int kQLen = 8;    // query tokens per request
constexpr int kGroup = 8;   // query heads per KV head
constexpr int kRows = kQLen * kGroup;  // query rows per (request, KV head)
constexpr int kTileKeys = 16;
// Arbitrary; 16 splits of 9 tiles cover a 2296-key window.
constexpr int kSplits = 16;
constexpr int kTilesPerSplit = 9;
constexpr int kSplitKeys = kTileKeys * kTilesPerSplit;
constexpr int kMaxKeys = kSplits * kSplitKeys;
// Per row and split: the running maximum, the sum of weights, then the values.
constexpr int kPartial = kHeadDim + 2;

struct Params {
  const uint8_t* __restrict__ q;        // [requests * kQLen, q_heads, 64] E4M3
  const uint8_t* __restrict__ k_cache;  // [slots, kv_heads, 64] E4M3
  const uint8_t* __restrict__ v_cache;  // [slots, kv_heads, 64] E4M3
  const int32_t* __restrict__ page_table;  // [requests, table_width] slot of each key
  const int32_t* __restrict__ seq_lens;    // [requests] keys, the block included
  const int32_t* __restrict__ e4m3_bf16;   // [256] BF16 bits of each E4M3 byte
  float* __restrict__ partial;             // [requests, kv_heads, kSplits, kRows, kPartial]
  uint16_t* __restrict__ out;              // [requests * kQLen, q_heads, 64] BF16 bits
  int64_t table_stride;
  int32_t table_width;
  int32_t num_slots;
  int32_t num_requests;
  int32_t kv_heads;
  int32_t window;
  float scale;
};

SGL_DEVICE uint32_t bf16_pair(const int32_t* lut, const uint8_t* bytes) {
  return static_cast<uint32_t>(lut[bytes[0]]) | (static_cast<uint32_t>(lut[bytes[1]]) << 16);
}

// Round to nearest even; the inputs are finite and non-negative.
SGL_DEVICE uint32_t float_to_bf16_bits(float x) {
  uint32_t u = __float_as_uint(x);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return u >> 16;
}

SGL_DEVICE void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

// Maximum over the four lanes that share an m16n8k16 row.
SGL_DEVICE float row_max(float x) {
  x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
  return fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
}

SGL_DEVICE float row_sum(float x) {
  x += __shfl_xor_sync(0xffffffffu, x, 1);
  return x + __shfl_xor_sync(0xffffffffu, x, 2);
}

// m16n8k16 operand layout, lane = 4 * g + t:
//   A regs 0..3: (row g, cols 2t, 2t+1), (row g+8, same), (row g, cols 8+2t, 9+2t), (row g+8, same)
//   B regs 0..1: (k rows 2t, 2t+1, col g), (k rows 8+2t, 9+2t, col g)
//   C regs 0..3: (row g, cols 2t, 2t+1), (row g+8, cols 2t, 2t+1)
__launch_bounds__(128) __global__ void partial_kernel(const Params __grid_constant__ p) {
  const int split = blockIdx.x % kSplits;
  const int head = (blockIdx.x / kSplits) % p.kv_heads;
  const int request = blockIdx.x / (kSplits * p.kv_heads);
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int g = lane / 4;
  const int t = lane % 4;

  // Row g is token g of query head `q_head`, row g + 8 the same token of the next head.
  const int q_heads = p.kv_heads * kGroup;
  const int q_head = head * kGroup + warp * 2;
  const uint8_t* q_lo = p.q + (static_cast<int64_t>(request * kQLen + g) * q_heads + q_head) * kHeadDim;
  const uint8_t* q_hi = q_lo + kHeadDim;
  uint32_t qa[4][4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int d = s * 16 + 2 * t;
    qa[s][0] = bf16_pair(p.e4m3_bf16, q_lo + d);
    qa[s][1] = bf16_pair(p.e4m3_bf16, q_hi + d);
    qa[s][2] = bf16_pair(p.e4m3_bf16, q_lo + d + 8);
    qa[s][3] = bf16_pair(p.e4m3_bf16, q_hi + d + 8);
  }

  int seq_len = p.seq_lens[request];
  seq_len = min(max(seq_len, 0), p.table_width);
  // Token g attends keys [pos - window, pos]; the block's union starts at `first`.
  const int pos = seq_len - kQLen + g;
  const int first = max(seq_len - kQLen - p.window, 0);
  const int split_first = first + split * kSplitKeys;
  const int32_t* table = p.page_table + static_cast<int64_t>(request) * p.table_stride;
  const int64_t head_offset = static_cast<int64_t>(head) * kHeadDim;
  const int64_t slot_stride = static_cast<int64_t>(p.kv_heads) * kHeadDim;

  float acc[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i)
      acc[n][i] = 0.0f;
  float m_lo = -INFINITY;
  float m_hi = -INFINITY;
  float sum_lo = 0.0f;
  float sum_hi = 0.0f;

  for (int tile = 0; tile < kTilesPerSplit; ++tile) {
    const int key0 = split_first + tile * kTileKeys;

    // QK^T for two 8-key halves; this lane supplies key `key0 + 8 * half + g`.
    float score[2][4];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int key = key0 + half * 8 + g;
      const bool live = key < seq_len;
      const int slot = min(max(table[min(key, p.table_width - 1)], 0), p.num_slots - 1);
      const uint8_t* k_row = p.k_cache + slot * slot_stride + head_offset;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        score[half][i] = 0.0f;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int d = s * 16 + 2 * t;
        const uint32_t b0 = live ? bf16_pair(p.e4m3_bf16, k_row + d) : 0u;
        const uint32_t b1 = live ? bf16_pair(p.e4m3_bf16, k_row + d + 8) : 0u;
        mma_bf16(score[half], qa[s], b0, b1);
      }
    }

    // This lane holds the scores of keys key0 + 8 * half + 2t + {0, 1} for both rows.
    float tile_lo_m = -INFINITY;
    float tile_hi_m = -INFINITY;
#pragma unroll
    for (int half = 0; half < 2; ++half)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int key = key0 + half * 8 + 2 * t + (i & 1);
        const bool seen = key <= pos && key >= pos - p.window && key >= 0;
        score[half][i] = seen ? score[half][i] * p.scale : -INFINITY;
        if (i < 2) {
          tile_lo_m = fmaxf(tile_lo_m, score[half][i]);
        } else {
          tile_hi_m = fmaxf(tile_hi_m, score[half][i]);
        }
      }
    const float new_lo_m = fmaxf(m_lo, row_max(tile_lo_m));
    const float new_hi_m = fmaxf(m_hi, row_max(tile_hi_m));
    // Equal maxima cover the all-masked case, where the difference is NaN.
    const float rescale_lo = (m_lo == new_lo_m) ? 1.0f : expf(m_lo - new_lo_m);
    const float rescale_hi = (m_hi == new_hi_m) ? 1.0f : expf(m_hi - new_hi_m);
    m_lo = new_lo_m;
    m_hi = new_hi_m;

    float prob[2][4];
    float tile_lo = 0.0f;
    float tile_hi = 0.0f;
#pragma unroll
    for (int half = 0; half < 2; ++half)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float pivot = i < 2 ? new_lo_m : new_hi_m;
        prob[half][i] = (score[half][i] == -INFINITY) ? 0.0f : expf(score[half][i] - pivot);
        if (i < 2) {
          tile_lo += prob[half][i];
        } else {
          tile_hi += prob[half][i];
        }
      }
    sum_lo = sum_lo * rescale_lo + tile_lo;
    sum_hi = sum_hi * rescale_hi + tile_hi;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      acc[n][0] *= rescale_lo;
      acc[n][1] *= rescale_lo;
      acc[n][2] *= rescale_hi;
      acc[n][3] *= rescale_hi;
    }

    // P as the A operand: its 16 columns are the tile's keys.
    uint32_t pa[4];
    pa[0] = float_to_bf16_bits(prob[0][0]) | (float_to_bf16_bits(prob[0][1]) << 16);
    pa[1] = float_to_bf16_bits(prob[0][2]) | (float_to_bf16_bits(prob[0][3]) << 16);
    pa[2] = float_to_bf16_bits(prob[1][0]) | (float_to_bf16_bits(prob[1][1]) << 16);
    pa[3] = float_to_bf16_bits(prob[1][2]) | (float_to_bf16_bits(prob[1][3]) << 16);

    // V as the B operand: this lane supplies keys key0 + 2t + {0, 1} and
    // key0 + 8 + 2t + {0, 1} at value column 8 n + g.
    const uint8_t* v_row[4];
    bool v_live[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int key = key0 + (i / 2) * 8 + 2 * t + (i & 1);
      v_live[i] = key < seq_len;
      const int slot = min(max(table[min(key, p.table_width - 1)], 0), p.num_slots - 1);
      v_row[i] = p.v_cache + slot * slot_stride + head_offset;
    }
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int d = n * 8 + g;
      uint32_t vb[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        vb[i] = v_live[i] ? static_cast<uint32_t>(p.e4m3_bf16[v_row[i][d]]) : 0u;
      mma_bf16(acc[n], pa, vb[0] | (vb[1] << 16), vb[2] | (vb[3] << 16));
    }
  }

  sum_lo = row_sum(sum_lo);
  sum_hi = row_sum(sum_hi);
  const int64_t block_base =
      ((static_cast<int64_t>(request) * p.kv_heads + head) * kSplits + split) * kRows * kPartial;
  float* out_lo = p.partial + block_base + static_cast<int64_t>(warp * 16 + g) * kPartial;
  float* out_hi = out_lo + 8 * kPartial;
  if (t == 0) {
    out_lo[0] = m_lo;
    out_lo[1] = sum_lo;
    out_hi[0] = m_hi;
    out_hi[1] = sum_hi;
  }
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int d = n * 8 + 2 * t;
    out_lo[2 + d] = acc[n][0];
    out_lo[2 + d + 1] = acc[n][1];
    out_hi[2 + d] = acc[n][2];
    out_hi[2 + d + 1] = acc[n][3];
  }
}

// One CTA per output row (token, query head); a thread per value column.
__launch_bounds__(kHeadDim) __global__ void combine_kernel(const Params __grid_constant__ p) {
  const int q_heads = p.kv_heads * kGroup;
  const int q_head = blockIdx.x % q_heads;
  const int token_row = blockIdx.x / q_heads;
  const int request = token_row / kQLen;
  const int token = token_row % kQLen;
  const int head = q_head / kGroup;
  const int group_head = q_head % kGroup;
  // partial_kernel's row order: warp, then head parity, then token.
  const int row = (group_head / 2) * 16 + (group_head % 2) * 8 + token;
  const int d = threadIdx.x;

  const float* base = p.partial + (static_cast<int64_t>(request) * p.kv_heads + head) * kSplits * kRows * kPartial +
                      static_cast<int64_t>(row) * kPartial;
  const int64_t split_stride = static_cast<int64_t>(kRows) * kPartial;
  float m = -INFINITY;
#pragma unroll
  for (int s = 0; s < kSplits; ++s)
    m = fmaxf(m, base[s * split_stride]);
  float total = 0.0f;
  float value = 0.0f;
#pragma unroll
  for (int s = 0; s < kSplits; ++s) {
    const float split_m = base[s * split_stride];
    const float weight = (split_m == -INFINITY) ? 0.0f : expf(split_m - m);
    total += weight * base[s * split_stride + 1];
    value += weight * base[s * split_stride + 2 + d];
  }
  const float result = total > 0.0f ? value / total : 0.0f;
  // Round to nearest even; NaN and infinities keep their class.
  uint32_t u = __float_as_uint(result);
  if ((u & 0x7F800000u) != 0x7F800000u) u += 0x7FFFu + ((u >> 16) & 1u);
  p.out[(static_cast<int64_t>(token_row) * q_heads + q_head) * kHeadDim + d] = static_cast<uint16_t>(u >> 16);
}

}  // namespace swa_verify

inline void swa_verify_fp8_attention(
    tvm::ffi::TensorView q,           // [requests * 8, q_heads, 64] E4M3
    tvm::ffi::TensorView k_cache,     // [slots, kv_heads, 64] E4M3
    tvm::ffi::TensorView v_cache,     // [slots, kv_heads, 64] E4M3
    tvm::ffi::TensorView page_table,  // [requests, width] int32
    tvm::ffi::TensorView seq_lens,    // [requests] int32
    tvm::ffi::TensorView e4m3_bf16,   // [256] int32
    tvm::ffi::TensorView partial,     // [requests, kv_heads, kSplits, kRows, kPartial] fp32
    tvm::ffi::TensorView out,         // [requests * 8, q_heads, 64] BF16
    int64_t window,
    double scale) {
  using namespace host;
  using namespace swa_verify;

  SymbolicSize T{"tokens"};
  SymbolicSize HQ{"q_heads"};
  SymbolicSize HK{"kv_heads"};
  SymbolicSize S{"slots"};
  SymbolicSize B{"requests"};
  SymbolicSize W{"table_width"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();

  TensorMatcher({T, HQ, kHeadDim}).with_dtype<uint8_t>().with_device(device_).verify(q);
  TensorMatcher({S, HK, kHeadDim}).with_dtype<uint8_t>().with_device(device_).verify(k_cache);
  TensorMatcher({S, HK, kHeadDim}).with_dtype<uint8_t>().with_device(device_).verify(v_cache);
  TensorMatcher({B, W}).with_dtype<int32_t>().with_device(device_).verify(page_table);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device_).verify(seq_lens);
  TensorMatcher({256}).with_dtype<int32_t>().with_device(device_).verify(e4m3_bf16);
  TensorMatcher({B, HK, kSplits, kRows, kPartial}).with_dtype<fp32_t>().with_device(device_).verify(partial);
  TensorMatcher({T, HQ, kHeadDim}).with_dtype<bf16_t>().with_device(device_).verify(out);

  const int64_t requests = B.unwrap();
  const int64_t kv_heads = HK.unwrap();
  RuntimeCheck(T.unwrap() == requests * kQLen, "swa_verify: expected ", kQLen, " query tokens per request");
  RuntimeCheck(HQ.unwrap() == kv_heads * kGroup, "swa_verify: expected ", kGroup, " query heads per KV head");
  RuntimeCheck(window >= 0 && window + kQLen <= kMaxKeys, "swa_verify: window ", window, " exceeds the key splits");
  RuntimeCheck(q.is_contiguous() && k_cache.is_contiguous() && v_cache.is_contiguous(), "swa_verify: q/k/v strides");
  RuntimeCheck(partial.is_contiguous() && out.is_contiguous(), "swa_verify: output strides");
  RuntimeCheck(page_table.stride(1) == 1, "swa_verify: page table rows must be contiguous");
  RuntimeCheck(S.unwrap() >= 1 && W.unwrap() >= 1, "swa_verify: empty cache or page table");
  if (requests == 0) return;

  const Params params{
      .q = static_cast<const uint8_t*>(q.data_ptr()),
      .k_cache = static_cast<const uint8_t*>(k_cache.data_ptr()),
      .v_cache = static_cast<const uint8_t*>(v_cache.data_ptr()),
      .page_table = static_cast<const int32_t*>(page_table.data_ptr()),
      .seq_lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
      .e4m3_bf16 = static_cast<const int32_t*>(e4m3_bf16.data_ptr()),
      .partial = static_cast<float*>(partial.data_ptr()),
      .out = static_cast<uint16_t*>(out.data_ptr()),
      .table_stride = page_table.stride(0),
      .table_width = static_cast<int32_t>(W.unwrap()),
      .num_slots = static_cast<int32_t>(S.unwrap()),
      .num_requests = static_cast<int32_t>(requests),
      .kv_heads = static_cast<int32_t>(kv_heads),
      .window = static_cast<int32_t>(window),
      .scale = static_cast<float>(scale),
  };
  const DLDevice device = device_.unwrap();
  const dim3 partial_grid(static_cast<unsigned>(requests * kv_heads * kSplits));
  LaunchKernel(partial_grid, 128, device, 0)(partial_kernel, params);
  const dim3 combine_grid(static_cast<unsigned>(requests * kQLen * kv_heads * kGroup));
  LaunchKernel(combine_grid, kHeadDim, device, 0)(combine_kernel, params);
}

}  // namespace sglang
