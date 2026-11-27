/// \brief Causal FP8 prefill attention over a paged FP8 KV cache (page size 1) on SM90: head_dim 64, 8 query heads
/// per KV head. P.V runs in BF16; its 65th column of ones is the softmax row sum. Not FA3's bits: FA3 rounds P to FP8.
#pragma once

#define CUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED

#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <cute/arch/mma_sm90_gmma.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <tvm/ffi/container/tensor.h>

#include <climits>
#include <cmath>
#include <utility>

namespace sglang {

namespace device::fp8_prefill {

using ptx::to_shared;
namespace gmma = cute::SM90::GMMA;

constexpr int kHeadDim = 64;
constexpr int kKvHeads = 2;
constexpr int kGroup = 8;  // query heads per KV head
constexpr int kQHeads = kKvHeads * kGroup;
constexpr int kKeys = 128;           // per tile: the N of the QK^T wgmma, the K of the P.V wgmmas
constexpr int kScores = kKeys / 2;   // fp32 scores a thread holds per tile
constexpr int kPSteps = kKeys / 16;  // k16 steps of the P.V wgmma
constexpr int kORegs = 36;           // P.V accumulator of 72 columns: the head dims, the row sum, 7 unused
// A consumer warpgroup owns 64 score rows: 8 tokens x the 8 query heads of one KV head.
constexpr int kConsumers = 3;
constexpr int kTokens = 8 * kConsumers;
constexpr int kConsumerThreads = 128 * kConsumers;
constexpr int kThreads = 128 + kConsumerThreads;
// A staged tile: K [key, dim] e4m3 in 64-byte swizzled rows, then V^T of keys 0-63 and of 64-127, each [72, 64]
// bf16 in 128-byte swizzled rows.
constexpr int kKTileBytes = kKeys * kHeadDim;
constexpr int kVHalfBytes = 72 * 128;
constexpr int kTileBytes = kKTileBytes + 2 * kVHalfBytes;
constexpr int kStages = 4;
constexpr int kQBytes = 64 * kHeadDim;
constexpr int kSmemBytes = 2048 + kConsumers * kQBytes + kStages * kTileBytes;
// P = 2^(score * scale) without a row maximum is exact while every row sum ends in this range; else the block
// finds its row maxima and repeats with P <= 1.
constexpr float kSumMin = 0x1p-80f;
constexpr float kSumMax = 0x1p100f;

// Every sequence starts a tile.
SGL_DEVICE int tiles_of(int keys) {
  return (keys + kKeys - 1) / kKeys;
}

// wgmma descriptor of a K-major, 1024-byte aligned tile in swizzled rows of 64 or 128 bytes.
SGL_DEVICE uint64_t smem_desc(const void* tile, int row_bytes) {
  const uint64_t addr = to_shared(tile);
  return ((addr & 0x3FFFF) >> 4) | (uint64_t(1) << 16) | (uint64_t(row_bytes >> 1) << 32) |
         (uint64_t(row_bytes == 128 ? 1 : 2) << 62);
}

// Byte offset of 16-byte chunk `chunk` of row `row` in a tile of swizzled rows of `chunks` chunks.
SGL_DEVICE int swizzled(int row, int chunk, int chunks) {
  const int x = chunks == 8 ? (row & 7) : ((row >> 1) & 3);
  return row * chunks * 16 + ((chunk ^ x) << 4);
}

// BF16 bits of an e4m3 byte: the top half of its fp32.
SGL_DEVICE uint32_t e4m3_to_bf16(uint32_t b) {
  const uint32_t e = (b >> 3) & 15, m = b & 7;
  const float x = (b & 0x7F) == 0x7F ? NAN : ldexpf(e ? 8 | m : m, (e ? e : 1) - 10);
  return (b & 0x80) << 8 | __float_as_uint(x) >> 16;
}

/// \brief Copies one KV head's keys of one tile from the paged cache into the wgmma layouts.
__global__ void stage_tiles_kernel(
    const uint8_t* __restrict__ k_cache,  // [slots, 2, 64] e4m3
    const uint8_t* __restrict__ v_cache,
    const int32_t* __restrict__ page_table,  // [B, width]
    const int32_t* __restrict__ num_keys,
    uint8_t* __restrict__ tiles,
    int32_t B,
    int32_t width) {
  const int head = blockIdx.x & 1;
  int tile = blockIdx.x >> 1, seq = 0;
  for (; seq < B && tile >= tiles_of(num_keys[seq]); ++seq)
    tile -= tiles_of(num_keys[seq]);
  if (seq == B) return;
  const int nk = num_keys[seq];
  page_table += size_t(seq) * width;
  __shared__ uint4 v_rows[kKeys * 4];
  uint8_t* dst = tiles + size_t(blockIdx.x) * kTileBytes;
  for (int i = threadIdx.x; i < kKeys * 4; i += blockDim.x) {
    const int row = i >> 2, chunk = i & 3, key = tile * kKeys + row;
    uint4 k = make_uint4(0, 0, 0, 0), v = k;
    if (key < nk) {
      const size_t at = (size_t(page_table[key]) * kKvHeads + head) * kHeadDim + chunk * 16;
      k = *reinterpret_cast<const uint4*>(k_cache + at);
      v = *reinterpret_cast<const uint4*>(v_cache + at);
    }
    *reinterpret_cast<uint4*>(dst + swizzled(row, chunk, 4)) = k;
    v_rows[i] = v;
  }
  __syncthreads();
  const uint8_t* v_bytes = reinterpret_cast<const uint8_t*>(v_rows);
  // Chunk `chunk` of row `dim`: keys 8 * chunk ... 8 * chunk + 7; row 64 is the ones that sum P.
  for (int i = threadIdx.x; i < 72 * 16; i += blockDim.x) {
    const int dim = i >> 4, chunk = i & 15;
    uint32_t w[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      uint32_t lo = dim == kHeadDim ? 0x3F80 : 0, hi = lo;
      if (dim < kHeadDim) {
        lo = e4m3_to_bf16(v_bytes[(8 * chunk + 2 * b) * kHeadDim + dim]);
        hi = e4m3_to_bf16(v_bytes[(8 * chunk + 2 * b + 1) * kHeadDim + dim]);
      }
      w[b] = lo | (hi << 16);
    }
    *reinterpret_cast<uint4*>(dst + kKTileBytes + (chunk >> 3) * kVHalfBytes + swizzled(dim, chunk & 7, 8)) =
        make_uint4(w[0], w[1], w[2], w[3]);
  }
}

template <typename T, int kN>
SGL_DEVICE void fence(T (&r)[kN]) {
#pragma unroll
  for (int i = 0; i < kN; ++i)
    cute::warpgroup_fence_operand(r[i]);
}

template <size_t... I>
SGL_DEVICE void qk_fma(uint64_t q, uint64_t k, float (&s)[kScores], gmma::ScaleOut scale, std::index_sequence<I...>) {
  gmma::MMA_64x128x32_F32E4M3E4M3_SS_TN<>::fma(q, k, s[I]..., scale);
}

template <size_t... I>
SGL_DEVICE void pv_fma(const uint32_t* p, uint64_t v, float (&o)[kORegs], std::index_sequence<I...>) {
  gmma::MMA_64x72x16_F32BF16BF16_RS<gmma::Major::K, gmma::Major::K>::fma(
      p[0], p[1], p[2], p[3], v, o[I]..., gmma::ScaleOut::One);
}

SGL_DEVICE float exp2_approx(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// BF16 bits of p0 (low half) and p1.
SGL_DEVICE uint32_t to_bf16x2(float p0, float p1) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(p1), "f"(p0));
  return r;
}

SGL_DEVICE void named_barrier(int id, int threads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
}

/// \brief One CTA per (24-token query block, KV head): sequences by falling key count, the blocks of each latest first.
__global__ __launch_bounds__(kThreads, 1) void fp8_prefill_kernel(
    const uint8_t* __restrict__ q,         // [T, 16, 64] e4m3: the sequences' new tokens, in order
    const uint8_t* __restrict__ tiles,     // [tiles, 2, kTileBytes], written by stage_tiles_kernel
    const int32_t* __restrict__ num_keys,  // [B] keys of each sequence, the new ones included
    const int32_t* __restrict__ cu_q,      // [B + 1] first new token of each sequence
    bf16_t* __restrict__ out,              // [T, 16, 64]
    int32_t B,
    float c) {  // softmax scale * log2(e)
  int block = blockIdx.x >> 1, seq = -1, blocks;
  for (int keys = INT_MAX;;) {
    // The next sequence in the order: fewer keys than the last one, or as many and a higher index.
    int next = -1;
    for (int i = 0; i < B; ++i) {
      const bool later = num_keys[i] < keys || (num_keys[i] == keys && i > seq);
      if (later && (next < 0 || num_keys[i] > num_keys[next])) next = i;
    }
    if (next < 0) return;
    seq = next;
    keys = num_keys[seq];
    blocks = (cu_q[seq + 1] - cu_q[seq] + kTokens - 1) / kTokens;
    if (block < blocks) break;
    block -= blocks;
  }
  const int head = blockIdx.x & 1, tok0 = (blocks - 1 - block) * kTokens;
  const int q0 = cu_q[seq], L = cu_q[seq + 1] - q0, nk = num_keys[seq];
  // Token tok is key nk - L + tok and sees the keys up to itself.
  const int num = (nk - L + min(tok0 + kTokens, L) - 1) / kKeys + 1;

  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - (to_shared(smem_raw) & 1023)) & 1023);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem);
  uint64_t* empty = full + kStages;
  uint64_t* voted = empty + kStages;
  // [0] set: the block repeats; [1] its first row of q and out; [2] its tokens.
  uint32_t* word = reinterpret_cast<uint32_t*>(voted + 1);
  uint8_t* q_tiles = smem + 1024;
  uint8_t* ring = q_tiles + kConsumers * kQBytes;
  if (threadIdx.x == 0) {
    for (int i = 0; i < kStages; ++i) {
      ptx::mbar_init(&full[i], 1);
      ptx::mbar_init(&empty[i], kConsumerThreads / 32);
    }
    ptx::mbar_init(voted, kConsumerThreads / 32);
    word[0] = 0;
    word[1] = q0 + tok0;
    word[2] = L - tok0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();

  // Tile u of the ring is the block's tile u % num.
  if (threadIdx.x < 128) {
    cutlass::arch::warpgroup_reg_dealloc<24>();
    if (threadIdx.x != 0) return;
    int first = 0;
    for (int i = 0; i < seq; ++i)
      first += tiles_of(num_keys[i]);
    const uint8_t* src = tiles + (size_t(first) * kKvHeads + head) * kTileBytes;
    for (int u = 0; u < 3 * num; ++u) {
      if (u == num) {
        ptx::mbar_wait_parity(voted, 0);
        if (!word[0]) break;
      }
      const int stage = u % kStages;
      ptx::mbar_wait_parity(&empty[stage], ((u / kStages) & 1) ^ 1);
      ptx::mbar_arrive_expect_tx(&full[stage], kTileBytes);
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                       to_shared(ring + stage * kTileBytes)),
                   "l"(src + size_t(u % num) * kKvHeads * kTileBytes),
                   "r"(kTileBytes),
                   "r"(to_shared(&full[stage]))
                   : "memory");
    }
    return;
  }

  cutlass::arch::warpgroup_reg_alloc<160>();
  const int ct = threadIdx.x - 128;
  const int group = ct >> 7, warp = (ct >> 5) & 3, lane = ct & 31;
  const int quad = lane & 3;
  // Q row r is (token tok0 + r / 8, query head 8 * head + r % 8).
  for (int i = ct; i < kConsumers * 256; i += kConsumerThreads) {
    const int row = i >> 2, chunk = i & 3, tok = tok0 + (row >> 3);
    uint4 v = make_uint4(0, 0, 0, 0);
    if (tok < L) {
      v = *reinterpret_cast<const uint4*>(
          q + ((size_t(q0 + tok) * kQHeads + kGroup * head + (row & 7)) * 4 + chunk) * 16);
    }
    *reinterpret_cast<uint4*>(q_tiles + swizzled(row, chunk, 4)) = v;
  }
  cutlass::arch::fence_view_async_shared();
  named_barrier(1, kConsumerThreads);

  // This thread's rows: A is token tok0 + 8 * group + 2 * warp, B the next token, both of query head lane / 4;
  // lim0 is row A's last visible key minus 2 * quad. Element i of s is row (i >> 1) & 1, key column
  // 8 * (i >> 2) + 2 * quad + (i & 1); o alike over 72 columns; a BF16 A fragment holds the same pairs in order.
  const int lim0 = nk - L + tok0 + 8 * group + 2 * warp - 2 * quad;
  const uint64_t q_desc = smem_desc(q_tiles + group * kQBytes, 64);
  float s[kScores], o[kORegs];
  uint32_t pr[4 * kPSteps];

  auto wait_tile = [&](int u) { ptx::mbar_wait_parity(&full[u % kStages], (u / kStages) & 1); };
  auto issue_qk = [&](int u) {
    const uint64_t k_desc = smem_desc(ring + (u % kStages) * kTileBytes, 64);
    fence(s);
    cute::warpgroup_arrive();
    qk_fma(q_desc, k_desc, s, gmma::ScaleOut::Zero, std::make_index_sequence<kScores>{});
    qk_fma(q_desc + 2, k_desc + 2, s, gmma::ScaleOut::One, std::make_index_sequence<kScores>{});
    cute::warpgroup_commit_batch();
    fence(s);
  };
  auto issue_pv = [&](int u) {
    const uint8_t* v = ring + (u % kStages) * kTileBytes + kKTileBytes;
    const uint64_t v_lo = smem_desc(v, 128), v_hi = smem_desc(v + kVHalfBytes, 128);
    fence(pr);
    fence(o);
    cute::warpgroup_arrive();
#pragma unroll
    for (int k = 0; k < kPSteps; ++k) {
      pv_fma(pr + 4 * k, (k < 4 ? v_lo : v_hi) + 2 * (k & 3), o, std::make_index_sequence<kORegs>{});
    }
    cute::warpgroup_commit_batch();
    fence(o);
  };
  auto release_tile = [&](int u) {
    if (lane == 0) ptx::mbar_arrive(&empty[u % kStages]);
  };
  // Score i, -inf where the causal mask hides it: row A sees key columns 8j + {0, 1} up to lim, row B one more.
  auto score = [&](int i, int lim, bool masked) {
    return masked && 8 * (i >> 2) + (i & 1) > lim + ((i >> 1) & 1) ? -INFINITY : s[i];
  };
  // s -> P = 2^(score * c - off) in the P.V register layout.
  auto softmax_tile = [&](int lim, bool masked, float off_a, float off_b) {
#pragma unroll
    for (int i = 0; i < kScores; ++i) {
      s[i] = exp2_approx(fmaf(score(i, lim, masked), c, (i & 2) ? -off_b : -off_a));
    }
#pragma unroll
    for (int i = 0; i < 4 * kPSteps; ++i)
      pr[i] = to_bf16x2(s[2 * i], s[2 * i + 1]);
  };
  auto softmax = [&](int t, float off_a, float off_b) {
    const int lim = lim0 - t * kKeys;
    if (lim < kKeys - 7) {
      softmax_tile(lim, true, off_a, off_b);
    } else {
      softmax_tile(lim, false, off_a, off_b);
    }
  };
  // One pass over the block's tiles from ring index u0: QK^T of tile t runs with P.V of tile t - 1.
  auto attend = [&](int u0, float off_a, float off_b) {
#pragma unroll
    for (int i = 0; i < kORegs; ++i)
      o[i] = 0.f;
    wait_tile(u0);
    issue_qk(u0);
    cute::warpgroup_wait<0>();
    fence(s);
    softmax(0, off_a, off_b);
    for (int t = 1; t < num; ++t) {
      wait_tile(u0 + t);
      issue_qk(u0 + t);
      issue_pv(u0 + t - 1);
      cute::warpgroup_wait<0>();
      fence(s);
      fence(pr);
      fence(o);
      release_tile(u0 + t - 1);
      softmax(t, off_a, off_b);
    }
    issue_pv(u0 + num - 1);
    cute::warpgroup_wait<0>();
    fence(pr);
    fence(o);
    release_tile(u0 + num - 1);
  };

  // Per row, scale * the reference score: zero, then the row maximum on a repeated pass.
  float off_a = 0.f, off_b = 0.f;
  for (int u0 = 0;; u0 = 2 * num) {
    attend(u0, off_a, off_b);
    if (u0) break;
    // The row sums are column 64 of the lanes with quad 0.
    const bool bad = quad == 0 && !(o[32] > kSumMin && o[32] < kSumMax && o[34] > kSumMin && o[34] < kSumMax);
    if (__any_sync(~0u, bad) && lane == 0) atomicOr(word, 1u);
    named_barrier(1, kConsumerThreads);
    if (lane == 0) ptx::mbar_arrive(voted);
    if (!word[0]) break;
    // The row maxima, over the tiles once more.
    float max_a = -INFINITY, max_b = -INFINITY;
    for (int t = 0; t < num; ++t) {
      wait_tile(num + t);
      issue_qk(num + t);
      cute::warpgroup_wait<0>();
      fence(s);
#pragma unroll
      for (int i = 0; i < kScores; i += 4) {
        max_a = fmaxf(max_a, fmaxf(score(i, lim0 - t * kKeys, true), score(i + 1, lim0 - t * kKeys, true)));
        max_b = fmaxf(max_b, fmaxf(score(i + 2, lim0 - t * kKeys, true), score(i + 3, lim0 - t * kKeys, true)));
      }
      release_tile(num + t);
    }
    // A row is spread over the four lanes of its quad.
    max_a = fmaxf(max_a, __shfl_xor_sync(~0u, max_a, 1));
    max_a = fmaxf(max_a, __shfl_xor_sync(~0u, max_a, 2));
    max_b = fmaxf(max_b, __shfl_xor_sync(~0u, max_b, 1));
    max_b = fmaxf(max_b, __shfl_xor_sync(~0u, max_b, 2));
    off_a = max_a * c;
    off_b = max_b * c;
  }

  const float sum_a = __shfl_sync(~0u, o[32], lane & ~3), sum_b = __shfl_sync(~0u, o[34], lane & ~3);
  // Opaque copies of the ids: values kept live across the tile loop cost registers (ptxas C7512).
  int et = threadIdx.x - 128, eb = blockIdx.x;
  asm volatile("" : "+r"(et), "+r"(eb));
  const int tok = 8 * (et >> 7) + 2 * ((et >> 5) & 3);
  bf16_t* row =
      out + (size_t(word[1] + tok) * kQHeads + kGroup * (eb & 1) + ((et & 31) >> 2)) * kHeadDim + 2 * (et & 3);
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    if (tok + half >= int(word[2])) continue;
    const float norm = 1.f / (half ? sum_b : sum_a);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      *reinterpret_cast<bf16x2_t*>(row + half * kQHeads * kHeadDim + 8 * j) =
          __floats2bfloat162_rn(o[4 * j + 2 * half] * norm, o[4 * j + 2 * half + 1] * norm);
    }
  }
}

}  // namespace device::fp8_prefill

struct Fp8PrefillSm90 {
  using View = tvm::ffi::TensorView;

  /// \brief out = softmax(scale * q k^T, causal) v for the new tokens of B sequences; see the Python wrapper.
  static void run(View q, View k, View v, View table, View num_keys, View cu_q, View tiles, View out, double c) {
    using namespace host;
    using namespace device::fp8_prefill;
    const auto u8 = [](View t) { return static_cast<uint8_t*>(t.data_ptr()); };
    const auto i32 = [](View t) { return static_cast<const int32_t*>(t.data_ptr()); };
    const auto device = q.device();
    const auto B = static_cast<int32_t>(num_keys.shape()[0]), width = static_cast<int32_t>(table.shape()[1]);
    runtime::set_max_dynamic_smem_per_device<fp8_prefill_kernel>(device, kSmemBytes);
    LaunchKernel(static_cast<unsigned>(kKvHeads * tiles.shape()[0]), 256, device)(
        stage_tiles_kernel, u8(k), u8(v), i32(table), i32(num_keys), u8(tiles), B, width);
    // A sequence may end in a partial block; a block past the last one returns at once.
    const auto blocks = static_cast<unsigned>(q.shape()[0] / kTokens + B);
    const auto rows = static_cast<bf16_t*>(out.data_ptr());
    LaunchKernel(kKvHeads * blocks, kThreads, device, kSmemBytes)(
        fp8_prefill_kernel, u8(q), u8(tiles), i32(num_keys), i32(cu_q), rows, B, static_cast<float>(c));
  }
};

}  // namespace sglang
