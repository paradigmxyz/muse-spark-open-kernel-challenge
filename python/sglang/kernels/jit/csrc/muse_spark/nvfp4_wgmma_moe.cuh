// Muse Spark routed experts with NVFP4 weights on Hopper (sm_90a), as one op:
// expert-local route selection, both expert GEMMs, SwiGLU, and the post-expert
// RMSNorm weighted sum. It replaces the Marlin W4A16 sequence
// (moe_align_block_size, two moe_wna16_marlin_gemm, silu_and_mul, the Triton
// post-expert finalize) behind MuseSpark1xFp4Experts.
//
// A "pair" is one (token, top-k slot) routed to a local expert. Five launches:
//   1. route_count    per-expert pair counts and offsets (`meta`)
//   2. route_scatter  posof[pair] = the pair's row among its expert's run, or -1
//      (1 and 2 are one launch, route_single, when the pairs fit one sort CTA)
//   3. gather         gathered[posof] = x[token]
//   4. gemm<1>, gemm<2>  persistent grouped GEMMs over (expert, pair tile, row block)
//   5. combine        out[token] = sum_slot weight * rmsnorm(y[posof])
//
// The GEMMs keep the weights as 4-bit codes all the way into registers: a
// producer thread streams packed weight words and scale bytes (bulk copies) and
// the tile's activation rows (TMA, 128B swizzle) through a shared-memory ring,
// and two consumer warpgroups decode the words into wgmma A fragments and
// multiply against the activations as the shared-memory B operand. Tiles of a
// few pairs, the usual case in decode, use warp-level mma on the same ring.
//
// Rounding points follow the Marlin path so outputs track it: each GEMM's FP32
// accumulator is rounded to BF16, multiplied by the BF16 global scale and
// rounded again; SwiGLU and the norm then run in FP32 on those BF16 values.
// What remains different is FP32 summation order and the last-ulp behaviour of
// exp / rsqrt.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "nvfp4_wgmma_ptx.cuh"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>

#if SGL_CUDA_ARCH != 900
#error "nvfp4_wgmma_moe.cuh uses register-operand wgmma, which exists only on sm_90a."
#endif

namespace sglang {

namespace muse_spark::nvfp4_moe {

// ---- shared layout constants ----------------------------------------------------

// One warp scans the per-expert counts, so at most 32 local experts.
inline constexpr int kMaxLocalExperts = 32;
// `meta` (int32): [e] pairs of expert e, [32 + e] first row of its run, [64] local pairs.
inline constexpr int kMetaInts = 2 * kMaxLocalExperts + 1;

inline constexpr int kSortThreads = 256;
// Pairs per sort CTA. Arbitrary; carried over from the 16k-token prefill tuning.
inline constexpr int kSortBlockPairs = 2048;
// `sort_state` (int32, zero between calls): [e] running count of expert e,
// [32] sort CTAs arrived, [kSortStateHeader + 32 b + e] CTA b's base in e's run.
inline constexpr int kSortStateHeader = 2 * kMaxLocalExperts;

inline constexpr int kRowThreads = 256;

// GEMM geometry. The weight layout (pack_nvfp4_for_wgmma in
// kernels/ops/moe/muse_spark_nvfp4_wgmma_moe.py) fixes kBlockRows and kGroupK.
inline constexpr int kBlockRows = 128;  // weight rows per item: two warpgroups x 64
inline constexpr int kGroupK = 64;      // reduction columns per ring stage
inline constexpr int kTilePairs = 256;  // pairs per item at most (the widest wgmma N)
inline constexpr int kTmaBoxRows = 32;  // pair rows per TMA box of a wgmma tile
// Tiles up to this many pairs use warp-level mma instead of wgmma. Not tuned:
// 8 is one mma's N, and wgmma issue cost was measured independent of its N.
inline constexpr int kMmaTilePairs = 8;
// Carried over from the 16k-token prefill tuning; a sixth 256-pair stage would not fit in smem.
inline constexpr int kStages = 5;
inline constexpr int kBSlotBytes = kTilePairs * kGroupK * 2;       // bf16 [pairs, 64], swizzled
inline constexpr int kBRowBytes = kGroupK * 2;                     // one pair's bf16 of a K group
inline constexpr int kWSlotBytes = (kBlockRows / 16) * 32 * 16;    // 8 warps x 32 lanes x uint4
inline constexpr int kSSlotBytes = (kBlockRows / 16) * 32 * 2;     // 8 warps x 32 lanes x uint16
inline constexpr int kStagingCols = 64;                            // output columns staged at a time
inline constexpr int kStagingRowBytes = kStagingCols * 2 + 16;     // +16: rows land on different banks
inline constexpr int kStagingBytes = kTilePairs * kStagingRowBytes;
inline constexpr int kSmemAlign = 1024;  // wgmma descriptor core-group stride
// An mma tile's activations leave most of a B slot free, so its ring stages
// carry several K groups, all inside the B slot: the groups' activation rows,
// then their words, then their scale pairs. More weight bytes are then in
// flight per CTA at the same ring depth. Arbitrary: 5 would fit, 4 is untuned.
inline constexpr int kMmaStageGroups = 4;
inline constexpr int kMmaBBytes = kMmaTilePairs * kBRowBytes;  // one K group's activation rows
inline constexpr int kMmaWordsOffset = kMmaStageGroups * kMmaBBytes;
inline constexpr int kMmaScalesOffset = kMmaWordsOffset + kMmaStageGroups * kWSlotBytes;
static_assert(kMmaScalesOffset + kMmaStageGroups * kSSlotBytes <= kBSlotBytes);
static_assert(kMmaBBytes % kSmemAlign == 0, "each group's rows start a swizzle period");
inline constexpr int kRingBytes = kStages * (kBSlotBytes + kWSlotBytes + kSSlotBytes);
inline constexpr int kGemmSmemBytes = kRingBytes + kStagingBytes + 2 * kStages * 8 + kSmemAlign;

inline constexpr int kProducerThreads = 128;  // one warpgroup; only thread 0 issues copies
inline constexpr int kConsumerThreads = 256;  // two warpgroups, 16 weight rows per warp
inline constexpr int kGemmThreads = kProducerThreads + kConsumerThreads;

// ---- route selection ----------------------------------------------------------------

struct RouteParams {
  const int32_t* __restrict__ topk_ids;  // [num_pairs] global expert ids
  int32_t* __restrict__ sort_state;
  int32_t* __restrict__ meta;
  int32_t* __restrict__ posof;  // [num_pairs] (scatter only)
  int32_t num_pairs;
  int32_t local_expert_offset;
};

/// \brief Local expert of a pair, or `kNumLocal` when it is not this rank's.
/// Covers ids below the local range, above it, negative drop sentinels, and
/// the padding past `num_pairs`.
template <int kNumLocal>
SGL_DEVICE int32_t local_expert(const RouteParams& p, int32_t pair) {
  if (pair >= p.num_pairs) return kNumLocal;
  const int32_t id = p.topk_ids[pair];
  const uint32_t local = static_cast<uint32_t>(id) - static_cast<uint32_t>(p.local_expert_offset);
  return (id >= 0 && local < static_cast<uint32_t>(kNumLocal)) ? static_cast<int32_t>(local) : kNumLocal;
}

/// \brief Count pairs per local expert and publish `meta`.
///
/// Each CTA histograms its pairs and claims a base in every expert's run by
/// adding to the running counts. The last CTA to arrive turns the totals into
/// offsets and zeroes the running counts for the next call.
///
/// \tparam kNumLocal Local experts on this rank.
template <int kNumLocal>
__global__ void __launch_bounds__(kSortThreads) route_count_kernel(const RouteParams __grid_constant__ p) {
  using namespace device;
  static_assert(kNumLocal >= 1 && kNumLocal <= kMaxLocalExperts);
  __shared__ int32_t hist[kMaxLocalExperts];
  __shared__ int32_t is_last;
  const int32_t tid = threadIdx.x;
  const int32_t lane = tid % kWarpThreads;

  if (tid < kMaxLocalExperts) hist[tid] = 0;
  __syncthreads();
#pragma unroll
  for (int k = 0; k < kSortBlockPairs / kSortThreads; ++k) {
    const int32_t pair = blockIdx.x * kSortBlockPairs + k * kSortThreads + tid;
    const int32_t e = local_expert<kNumLocal>(p, pair);
    const uint32_t peers = __match_any_sync(warp::kFullMask, e);
    if (e < kNumLocal && lane == __ffs(peers) - 1) atomicAdd(&hist[e], __popc(peers));
  }
  __syncthreads();
  if (tid < kMaxLocalExperts) {
    p.sort_state[kSortStateHeader + blockIdx.x * kMaxLocalExperts + tid] = atomicAdd(p.sort_state + tid, hist[tid]);
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) is_last = atomicAdd(p.sort_state + kMaxLocalExperts, 1) == static_cast<int32_t>(gridDim.x) - 1;
  __syncthreads();
  if (is_last && tid < kMaxLocalExperts) {
    // Every other CTA fenced its counts before arriving; read past this CTA's L1.
    __threadfence();
    const int32_t count = __ldcg(p.sort_state + tid);
    int32_t inclusive = count;
#pragma unroll
    for (int offset = 1; offset < kMaxLocalExperts; offset *= 2) {
      const int32_t below = __shfl_up_sync(warp::kFullMask, inclusive, offset);
      if (lane >= offset) inclusive += below;
    }
    p.meta[tid] = count;
    p.meta[kMaxLocalExperts + tid] = inclusive - count;
    if (tid == kMaxLocalExperts - 1) p.meta[2 * kMaxLocalExperts] = inclusive;
    p.sort_state[tid] = 0;
    if (tid == 0) p.sort_state[kMaxLocalExperts] = 0;
  }
}

/// \brief posof[pair] = row of the pair in the expert-grouped order, -1 if not local.
/// \tparam kNumLocal Local experts on this rank.
template <int kNumLocal>
__global__ void __launch_bounds__(kSortThreads) route_scatter_kernel(const RouteParams __grid_constant__ p) {
  using namespace device;
  __shared__ int32_t cursor[kMaxLocalExperts];
  const int32_t tid = threadIdx.x;
  const int32_t lane = tid % kWarpThreads;

  if (tid < kMaxLocalExperts) {
    cursor[tid] =
        p.meta[kMaxLocalExperts + tid] + p.sort_state[kSortStateHeader + blockIdx.x * kMaxLocalExperts + tid];
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < kSortBlockPairs / kSortThreads; ++k) {
    const int32_t pair = blockIdx.x * kSortBlockPairs + k * kSortThreads + tid;
    const int32_t e = local_expert<kNumLocal>(p, pair);
    const uint32_t peers = __match_any_sync(warp::kFullMask, e);
    if (e < kNumLocal) {
      const int32_t leader = __ffs(peers) - 1;
      int32_t base = 0;
      if (lane == leader) base = atomicAdd(&cursor[e], __popc(peers));
      base = __shfl_sync(peers, base, leader);
      p.posof[pair] = base + __popc(peers & ((1u << lane) - 1u));
    } else if (pair < p.num_pairs) {
      p.posof[pair] = -1;
    }
  }
}

/// \brief `route_count_kernel` then `route_scatter_kernel` as a single CTA, for
/// calls whose pairs fit one sort block. Does not touch `sort_state`.
/// \tparam kNumLocal Local experts on this rank.
template <int kNumLocal>
__global__ void __launch_bounds__(kSortThreads) route_single_kernel(const RouteParams __grid_constant__ p) {
  using namespace device;
  static_assert(kNumLocal >= 1 && kNumLocal <= kMaxLocalExperts);
  __shared__ int32_t hist[kMaxLocalExperts];
  __shared__ int32_t cursor[kMaxLocalExperts];
  const int32_t tid = threadIdx.x;
  const int32_t lane = tid % kWarpThreads;

  if (tid < kMaxLocalExperts) hist[tid] = 0;
  __syncthreads();
  // The bound is the same on every thread, so whole warps stay in the match.
#pragma unroll 1
  for (int32_t first = 0; first < p.num_pairs; first += kSortThreads) {
    const int32_t e = local_expert<kNumLocal>(p, first + tid);
    const uint32_t peers = __match_any_sync(warp::kFullMask, e);
    if (e < kNumLocal && lane == __ffs(peers) - 1) atomicAdd(&hist[e], __popc(peers));
  }
  __syncthreads();
  if (tid < kMaxLocalExperts) {
    const int32_t count = hist[tid];
    int32_t inclusive = count;
#pragma unroll
    for (int offset = 1; offset < kMaxLocalExperts; offset *= 2) {
      const int32_t below = __shfl_up_sync(warp::kFullMask, inclusive, offset);
      if (lane >= offset) inclusive += below;
    }
    p.meta[tid] = count;
    p.meta[kMaxLocalExperts + tid] = inclusive - count;
    if (tid == kMaxLocalExperts - 1) p.meta[2 * kMaxLocalExperts] = inclusive;
    cursor[tid] = inclusive - count;
  }
  __syncthreads();
#pragma unroll 1
  for (int32_t first = 0; first < p.num_pairs; first += kSortThreads) {
    const int32_t pair = first + tid;
    const int32_t e = local_expert<kNumLocal>(p, pair);
    const uint32_t peers = __match_any_sync(warp::kFullMask, e);
    if (e < kNumLocal) {
      const int32_t leader = __ffs(peers) - 1;
      int32_t base = 0;
      if (lane == leader) base = atomicAdd(&cursor[e], __popc(peers));
      base = __shfl_sync(peers, base, leader);
      p.posof[pair] = base + __popc(peers & ((1u << lane) - 1u));
    } else if (pair < p.num_pairs) {
      p.posof[pair] = -1;
    }
  }
}

/// \brief Copy each token's activation row to the rows of its local pairs.
/// \tparam kHidden Expert input width.
/// \tparam kTopK   Routed slots per token.
template <int kHidden, int kTopK>
__global__ void __launch_bounds__(kRowThreads)
    gather_kernel(const bf16_t* __restrict__ x, const int32_t* __restrict__ posof, bf16_t* __restrict__ gathered) {
  static_assert(kHidden % 8 == 0);
  const std::size_t token = blockIdx.x;
  const uint4* src = reinterpret_cast<const uint4*>(x + token * kHidden);
  for (int unit = threadIdx.x; unit < kHidden / 8; unit += kRowThreads) {
    const uint4 value = src[unit];
#pragma unroll 1
    for (int slot = 0; slot < kTopK; ++slot) {
      const int32_t pos = posof[token * kTopK + slot];
      if (pos >= 0) reinterpret_cast<uint4*>(gathered + static_cast<std::size_t>(pos) * kHidden)[unit] = value;
    }
  }
}

// ---- grouped GEMM ---------------------------------------------------------------------

struct GemmParams {
  const uint4* __restrict__ words;           // [experts, blocks, K / 64, 8 warps, 32 lanes]
  const uint16_t* __restrict__ scale_pairs;  // same leading shape, one pair per lane
  const float* __restrict__ global_scale;    // [experts], see `apply_global_scale`
  const int32_t* __restrict__ meta;
  bf16_t* __restrict__ out;  // [pair rows, kOutWidth]
};

/// \brief Shape of one of the two GEMMs.
/// \tparam kPhase  1: [gate|up] x hidden -> SwiGLU -> intermediate; 2: down x intermediate -> hidden.
/// \tparam kHidden Expert hidden width.
/// \tparam kInter  Expert intermediate width.
template <int kPhase, int kHidden, int kInter>
struct GemmShape {
  static_assert(kPhase == 1 || kPhase == 2);
  static_assert(kHidden % kBlockRows == 0 && kInter % kGroupK == 0);
  static constexpr int kK = kPhase == 1 ? kHidden : kInter;
  // Phase 1 rows interleave 8 gate rows with their 8 up rows, so a 128-row
  // block yields 64 intermediate columns; phase 2 yields 128 hidden columns.
  static constexpr int kBlocks = kPhase == 1 ? (2 * kInter) / kBlockRows : kHidden / kBlockRows;
  static constexpr int kOutColsPerBlock = kPhase == 1 ? kBlockRows / 2 : kBlockRows;
  static constexpr int kOutWidth = kPhase == 1 ? kInter : kHidden;
  static constexpr int kGroups = kK / kGroupK;
};

struct Ring {
  uint8_t* b;        // kStages x kBSlotBytes: activation rows, K-major, 128B swizzle; or a whole mma stage
  uint8_t* w;        // kStages x kWSlotBytes: packed weight words
  uint8_t* s;        // kStages x kSSlotBytes: scale pairs
  uint8_t* staging;  // kStagingBytes: epilogue transpose buffer
  uint64_t* full;    // producer -> consumers, count 1 (the stage's tx bytes)
  uint64_t* empty;   // consumers -> producer, count = consumer warps
};

SGL_DEVICE Ring ring_layout(uint8_t* smem_raw) {
  const uint32_t raw = device::ptx::to_shared(smem_raw);
  uint8_t* base = smem_raw + ((kSmemAlign - (raw % kSmemAlign)) % kSmemAlign);
  Ring ring;
  ring.b = base;
  ring.w = ring.b + kStages * kBSlotBytes;
  ring.s = ring.w + kStages * kWSlotBytes;
  ring.staging = ring.s + kStages * kSSlotBytes;
  ring.full = reinterpret_cast<uint64_t*>(ring.staging + kStagingBytes);
  ring.empty = ring.full + kStages;
  return ring;
}

struct Item {
  int32_t expert;
  int32_t block;      // 128-row block of the expert's weights
  int32_t rows;       // pairs in this tile, 1..kTilePairs
  int32_t pair_base;  // first pair row of the tile
};

/// \brief Ring stages one item takes: one per K group, or per kMmaStageGroups groups for an mma tile.
SGL_DEVICE int32_t item_stages(const Item& item, int32_t groups) {
  return item.rows <= kMmaTilePairs ? (groups + kMmaStageGroups - 1) / kMmaStageGroups : groups;
}

SGL_DEVICE int32_t num_pair_tiles(const int32_t* counts) {
  int32_t tiles = 0;
#pragma unroll 1
  for (int e = 0; e < kMaxLocalExperts; ++e)
    tiles += (counts[e] + kTilePairs - 1) / kTilePairs;
  return tiles;
}

// Items enumerate (expert, pair tile, row block) with the block fastest.
SGL_DEVICE Item describe_item(int32_t item, int32_t blocks, const int32_t* counts, const int32_t* offsets) {
  int32_t tile = item / blocks;
  int32_t e = 0;
#pragma unroll 1
  for (; e < kMaxLocalExperts - 1; ++e) {
    const int32_t tiles = (counts[e] + kTilePairs - 1) / kTilePairs;
    if (tile < tiles) break;
    tile -= tiles;
  }
  return Item{e, item % blocks, min(kTilePairs, counts[e] - tile * kTilePairs), offsets[e] + tile * kTilePairs};
}

/// \brief Marlin's output scaling: round the FP32 accumulator to BF16, multiply
/// by the BF16 global scale, round to BF16. `global_scale` is that BF16 scale
/// times an exact power of two (the decode bias), so the FP32 product of the
/// two BF16 values is exact and the final rounding is the BF16 product's.
SGL_DEVICE float apply_global_scale(float acc, float global_scale) {
  const float rounded = __bfloat162float(__float2bfloat16(acc));
  return __bfloat162float(__float2bfloat16(rounded * global_scale));
}

// The stock activation kernel is built with --use_fast_math; these intrinsics
// are what its `x / (1 + expf(-x))` lowers to there.
SGL_DEVICE float silu_fast(float x) {
  return __fdividef(x, 1.0f + __expf(-x));
}

/// \brief Scale, activate and store one item's accumulators.
///
/// Goes through `staging` to turn the row-per-thread accumulators into
/// pair-major 16-byte stores. Runs on all consumer threads.
///
/// \tparam kPhase,kHidden,kInter See `GemmShape`.
/// \tparam kCols Pair columns held: `acc` has kCols / 2 values in mma D
///               fragment order, 4 per 8 pairs.
template <int kPhase, int kHidden, int kInter, int kCols>
SGL_DEVICE void store_item(const GemmParams& p, const Item& item, const float* acc, const Ring& ring) {
  using namespace device;
  using Shape = GemmShape<kPhase, kHidden, kInter>;
  const int32_t ctid = threadIdx.x - kProducerThreads;
  const int32_t lane = ctid % kWarpThreads;
  const int32_t row_tile = ctid / kWarpThreads;  // this warp's 16 rows of the block
  const int32_t g = lane / 4, t = lane % 4;

  // The previous item's copy-out is done; staging is free.
  nvfp4_wgmma::named_barrier_sync<kConsumerThreads>();
  const float global_scale = p.global_scale[item.expert];
  constexpr int kUnitsPerRow = kStagingCols / 8;  // uint4 per staged row
  auto stage_out = [&](int32_t pair, int32_t col, float value) {
    *reinterpret_cast<bf16_t*>(ring.staging + pair * kStagingRowBytes + col * 2) = __float2bfloat16(value);
  };
  auto copy_out = [&](int32_t first_col) {
#pragma unroll
    for (int k = 0; k < (kCols + 31) / 32; ++k) {
      const int32_t idx = ctid + k * kConsumerThreads;
      const int32_t row = idx / kUnitsPerRow, unit = idx % kUnitsPerRow;
      if (row < item.rows) {
        bf16_t* dst = p.out + static_cast<std::size_t>(item.pair_base + row) * Shape::kOutWidth + first_col + unit * 8;
        *reinterpret_cast<uint4*>(dst) =
            *reinterpret_cast<const uint4*>(ring.staging + row * kStagingRowBytes + unit * 16);
      }
    }
  };
  // Accumulator (row g | g + 8 of this warp's tile, pair chunk * 8 + 2 t + v) per the mma D fragment.
  if constexpr (kPhase == 1) {
    const int32_t col = row_tile * 8 + g;  // rows g / g + 8 are this column's gate / up
#pragma unroll
    for (int chunk = 0; chunk < kCols / 8; ++chunk)
#pragma unroll
      for (int v = 0; v < 2; ++v) {
        const float gate = apply_global_scale(acc[chunk * 4 + v], global_scale);
        const float up = apply_global_scale(acc[chunk * 4 + 2 + v], global_scale);
        stage_out(chunk * 8 + 2 * t + v, col, silu_fast(gate) * up);
      }
    nvfp4_wgmma::named_barrier_sync<kConsumerThreads>();
    copy_out(item.block * Shape::kOutColsPerBlock);
  } else {
#pragma unroll 1
    for (int half = 0; half < 2; ++half) {  // each warpgroup's 64 output columns in turn
      if (row_tile / 4 == half) {
        const int32_t col = (row_tile % 4) * 16 + g;
#pragma unroll
        for (int chunk = 0; chunk < kCols / 8; ++chunk)
#pragma unroll
          for (int v = 0; v < 2; ++v) {
            const int32_t pair = chunk * 8 + 2 * t + v;
            stage_out(pair, col, apply_global_scale(acc[chunk * 4 + v], global_scale));
            stage_out(pair, col + 8, apply_global_scale(acc[chunk * 4 + 2 + v], global_scale));
          }
      }
      nvfp4_wgmma::named_barrier_sync<kConsumerThreads>();
      copy_out(item.block * Shape::kOutColsPerBlock + half * kStagingCols);
      if (half == 0) nvfp4_wgmma::named_barrier_sync<kConsumerThreads>();
    }
  }
}

/// \brief Run one item on the consumer warpgroups.
///
/// Per ring stage (one 64-wide K group) each warp reads its 16 rows' packed
/// words and scale pairs, decodes four m16k16 A fragments and issues four
/// wgmma against the stage's B rows. Two fragment buffers alternate so decode
/// overlaps the previous wgmma group.
///
/// \tparam kPhase,kHidden,kInter See `GemmShape`.
/// \tparam kCols  wgmma N: the tile's pair count rounded up to 32/64/128/256.
/// \param it0     Ring iteration of the item's first stage on this CTA.
template <int kPhase, int kHidden, int kInter, int kCols>
SGL_DEVICE void consume_item(const GemmParams& p, const Item& item, int32_t it0, const Ring& ring) {
  using namespace device;
  using Shape = GemmShape<kPhase, kHidden, kInter>;
  constexpr int kAcc = kCols / 2;
  const int32_t ctid = threadIdx.x - kProducerThreads;
  const int32_t lane = ctid % kWarpThreads;
  const int32_t row_tile = ctid / kWarpThreads;  // this warp's 16 rows of the block
  const int32_t lane_slot = row_tile * kWarpThreads + lane;

  float acc[kAcc];
#pragma unroll
  for (int i = 0; i < kAcc; ++i)
    acc[i] = 0.0f;
  uint32_t frag[2][4];
#pragma unroll
  for (int b = 0; b < 2; ++b)
#pragma unroll
    for (int i = 0; i < 4; ++i)
      frag[b][i] = 0u;

#pragma unroll 1
  for (int group = 0; group < Shape::kGroups; ++group) {
    const int32_t it = it0 + group;
    const int32_t stage = it % kStages;
    ptx::mbar_wait_parity(&ring.full[stage], (it / kStages) & 1);
    const uint4 words = reinterpret_cast<const uint4*>(ring.w + stage * kWSlotBytes)[lane_slot];
    const uint32_t scale_pair = reinterpret_cast<const uint16_t*>(ring.s + stage * kSSlotBytes)[lane_slot];
    const uint32_t word[4] = {words.x, words.y, words.z, words.w};
    const uint8_t* b_slot = ring.b + stage * kBSlotBytes;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int buf = i & 1;
      // All but the latest group are done: frag[buf]'s readers, and at i == 1 the previous stage.
      nvfp4_wgmma::wgmma_wait_group<1>();
      if (i == 1 && group > 0 && lane == 0) ptx::mbar_arrive(&ring.empty[(it - 1) % kStages]);
      nvfp4_wgmma::keep_alive(frag[buf]);
      // Lane (g, i) holds the scale pair of this fragment's 16-column block.
      uint32_t scale_lo, scale_hi;
      nvfp4_wgmma::decode_scale_pair(__shfl_sync(warp::kFullMask, scale_pair, (lane & ~3) | i), scale_lo, scale_hi);
      nvfp4_wgmma::decode_fragment(word[i], scale_lo, scale_hi, frag[buf]);
      nvfp4_wgmma::wgmma_fence();
      // 16 K columns are 32 bytes of each 128-byte swizzled B row.
      nvfp4_wgmma::wgmma_bf16<kCols>(acc, frag[buf], nvfp4_wgmma::wgmma_smem_desc(b_slot + i * 32));
      nvfp4_wgmma::wgmma_commit_group();
    }
  }
  nvfp4_wgmma::wgmma_wait_group<0>();
  nvfp4_wgmma::keep_alive(frag[0]);
  nvfp4_wgmma::keep_alive(frag[1]);
  nvfp4_wgmma::keep_alive_acc<kAcc>(acc);
  if (lane == 0) ptx::mbar_arrive(&ring.empty[(it0 + Shape::kGroups - 1) % kStages]);
  store_item<kPhase, kHidden, kInter, kCols>(p, item, acc, ring);
}

/// \brief `consume_item` for tiles of at most kMmaTilePairs pairs, with warp-level mma.
///
/// A wgmma costs the same however few pair columns it carries, so these tiles
/// run one m16n8k16 mma per fragment instead: the same A fragments, B loaded
/// from the stage's swizzled rows with ldmatrix, and the same K order into
/// the same FP32 accumulators. A ring stage holds kMmaStageGroups K groups
/// (see the layout constants). Nothing is in flight after a stage's last mma,
/// so each stage is released as soon as it is read.
///
/// \tparam kPhase,kHidden,kInter See `GemmShape`.
/// \param it0     Ring iteration of the item's first stage on this CTA.
template <int kPhase, int kHidden, int kInter>
SGL_DEVICE void consume_item_mma(const GemmParams& p, const Item& item, int32_t it0, const Ring& ring) {
  using namespace device;
  using Shape = GemmShape<kPhase, kHidden, kInter>;
  static_assert(kMmaTilePairs == 8, "one n8 mma per fragment; one 8-row swizzle period of B");
  const int32_t ctid = threadIdx.x - kProducerThreads;
  const int32_t lane = ctid % kWarpThreads;
  const int32_t lane_slot = (ctid / kWarpThreads) * kWarpThreads + lane;
  // ldmatrix takes the addresses of its two 8x8 matrices from lanes 0..7 and
  // 8..15: pair rows 0..7 at K columns 0..7 and 8..15 of the fragment. Each
  // is one 16-byte chunk of the 128-byte row, at the chunk index xor the row.
  const int32_t b_row = lane % 8, b_k_half = (lane / 8) % 2;

  float acc[kMmaTilePairs / 2];
#pragma unroll
  for (int i = 0; i < kMmaTilePairs / 2; ++i)
    acc[i] = 0.0f;

  int32_t it = it0;
#pragma unroll 1
  for (int first = 0; first < Shape::kGroups; first += kMmaStageGroups, ++it) {
    const int32_t stage = it % kStages;
    ptx::mbar_wait_parity(&ring.full[stage], (it / kStages) & 1);
    const uint8_t* slot = ring.b + stage * kBSlotBytes;
    const int32_t groups = min(kMmaStageGroups, Shape::kGroups - first);
#pragma unroll 1
    for (int group = 0; group < groups; ++group) {
      const uint4 words = reinterpret_cast<const uint4*>(slot + kMmaWordsOffset + group * kWSlotBytes)[lane_slot];
      const uint32_t scale_pair =
          reinterpret_cast<const uint16_t*>(slot + kMmaScalesOffset + group * kSSlotBytes)[lane_slot];
      const uint32_t word[4] = {words.x, words.y, words.z, words.w};
      const uint8_t* b_rows = slot + group * kMmaBBytes + b_row * kBRowBytes;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t b[2];
        nvfp4_wgmma::ldmatrix_x2(b, b_rows + ((2 * i + b_k_half) ^ b_row) * 16);
        // Lane (g, i) holds the scale pair of this fragment's 16-column block.
        uint32_t scale_lo, scale_hi, frag[4];
        nvfp4_wgmma::decode_scale_pair(__shfl_sync(warp::kFullMask, scale_pair, (lane & ~3) | i), scale_lo, scale_hi);
        nvfp4_wgmma::decode_fragment(word[i], scale_lo, scale_hi, frag);
        nvfp4_wgmma::mma_bf16_m16n8k16(acc, frag, b);
      }
    }
    // The refill is an async-proxy write over slots this warp read through the generic proxy.
    nvfp4_wgmma::fence_proxy_async_shared();
    __syncwarp();
    if (lane == 0) ptx::mbar_arrive(&ring.empty[stage]);
  }
  store_item<kPhase, kHidden, kInter, kMmaTilePairs>(p, item, acc, ring);
}

/// \brief Persistent grouped GEMM over (expert, pair tile, row block) items.
///
/// Items go round-robin over CTAs. Thread 0 feeds the ring: per stage, TMA
/// boxes of the tile's activation rows and bulk copies of the block's packed
/// words and scale pairs, all counted on one mbarrier.
///
/// \tparam kPhase,kHidden,kInter See `GemmShape`.
/// \param p         Weights, routing meta and the output rows.
/// \param b_map     Tensor map over the bf16 [pair rows, kK] activations, kTmaBoxRows-row boxes.
/// \param b_map_mma The same tensor in kMmaTilePairs-row boxes, for the mma tiles.
template <int kPhase, int kHidden, int kInter>
__global__ void __launch_bounds__(kGemmThreads, 1) gemm_kernel(
    const GemmParams p, const __grid_constant__ CUtensorMap b_map, const __grid_constant__ CUtensorMap b_map_mma) {
  using namespace device;
  using Shape = GemmShape<kPhase, kHidden, kInter>;
  extern __shared__ uint8_t smem_raw[];
  __shared__ int32_t counts[kMaxLocalExperts];
  __shared__ int32_t offsets[kMaxLocalExperts];
  const Ring ring = ring_layout(smem_raw);
  const int32_t tid = threadIdx.x;

  if (tid < kMaxLocalExperts) {
    counts[tid] = p.meta[tid];
    offsets[tid] = p.meta[kMaxLocalExperts + tid];
  }
  if (tid == 0) {
    for (int s = 0; s < kStages; ++s) {
      ptx::mbar_init(&ring.full[s], 1);
      ptx::mbar_init(&ring.empty[s], kConsumerThreads / kWarpThreads);
    }
    nvfp4_wgmma::fence_mbarrier_init();
  }
  __syncthreads();
  const int32_t num_items = num_pair_tiles(counts) * Shape::kBlocks;

  if (tid < kProducerThreads) {
    // Hand this warpgroup's registers to the consumers, which hold up to 128 accumulators.
    nvfp4_wgmma::setmaxnreg_dec<40>();
    if (tid != 0) return;
    int32_t it = 0;
#pragma unroll 1
    for (int32_t i = blockIdx.x; i < num_items; i += gridDim.x) {
      const Item item = describe_item(i, Shape::kBlocks, counts, offsets);
      // An mma tile reads only its first kMmaTilePairs rows of the slot.
      const bool mma_tile = item.rows <= kMmaTilePairs;
      const CUtensorMap* map = mma_tile ? &b_map_mma : &b_map;
      const int32_t box_rows = mma_tile ? kMmaTilePairs : kTmaBoxRows;
      const int32_t boxes = (item.rows + box_rows - 1) / box_rows;
      const int32_t box_bytes = box_rows * kBRowBytes;
      const std::size_t block = static_cast<std::size_t>(item.expert) * Shape::kBlocks + item.block;
      const uint8_t* words = reinterpret_cast<const uint8_t*>(p.words) + block * Shape::kGroups * kWSlotBytes;
      const uint8_t* pairs = reinterpret_cast<const uint8_t*>(p.scale_pairs) + block * Shape::kGroups * kSSlotBytes;
      const int32_t stage_groups = mma_tile ? kMmaStageGroups : 1;
#pragma unroll 1
      for (int first = 0; first < Shape::kGroups; first += stage_groups, ++it) {
        const int32_t stage = it % kStages;
        const int32_t groups = min(stage_groups, Shape::kGroups - first);
        uint8_t* slot = ring.b + stage * kBSlotBytes;
        uint8_t* w_slot = mma_tile ? slot + kMmaWordsOffset : ring.w + stage * kWSlotBytes;
        uint8_t* s_slot = mma_tile ? slot + kMmaScalesOffset : ring.s + stage * kSSlotBytes;
        uint64_t* full = &ring.full[stage];
        ptx::mbar_wait_parity(&ring.empty[stage], ((it / kStages) & 1) ^ 1);  // fresh on the first ring pass
        ptx::mbar_arrive_expect_tx(full, groups * (boxes * box_bytes + kWSlotBytes + kSSlotBytes));
        for (int group = 0; group < groups; ++group) {
          for (int box = 0; box < boxes; ++box) {
            nvfp4_wgmma::bulk_tensor_2d_g2s(
                slot + (group * boxes + box) * box_bytes,
                map,
                (first + group) * kGroupK,
                item.pair_base + box * box_rows,
                full);
          }
        }
        // The stage's groups are contiguous in the weights.
        nvfp4_wgmma::bulk_g2s(w_slot, words + first * kWSlotBytes, groups * kWSlotBytes, full);
        nvfp4_wgmma::bulk_g2s(s_slot, pairs + first * kSSlotBytes, groups * kSSlotBytes, full);
      }
    }
  } else {
    nvfp4_wgmma::setmaxnreg_inc<232>();
    int32_t it = 0;
#pragma unroll 1
    for (int32_t i = blockIdx.x; i < num_items; i += gridDim.x) {
      const Item item = describe_item(i, Shape::kBlocks, counts, offsets);
      const int32_t it0 = it;
      it += item_stages(item, Shape::kGroups);
      if (item.rows <= kMmaTilePairs) {
        consume_item_mma<kPhase, kHidden, kInter>(p, item, it0, ring);
      } else if (item.rows <= 32) {
        consume_item<kPhase, kHidden, kInter, 32>(p, item, it0, ring);
      } else if (item.rows <= 64) {
        consume_item<kPhase, kHidden, kInter, 64>(p, item, it0, ring);
      } else if (item.rows <= 128) {
        consume_item<kPhase, kHidden, kInter, 128>(p, item, it0, ring);
      } else {
        consume_item<kPhase, kHidden, kInter, 256>(p, item, it0, ring);
      }
    }
  }
}

// ---- post-expert norm + weighted sum -------------------------------------------------

/// \brief out[token] = sum over its local slots of weight * rmsnorm(y[posof]).
///
/// Mirrors the Triton finalize it replaces: FP32 on the BF16 expert outputs,
/// `(y * rsqrt(mean(y^2) + eps)) * weight` accumulated in slot order. The sum
/// of squares is reduced in a different order, and nvcc may contract the
/// accumulate into an FMA, so results agree to FP32 rounding, not bitwise.
///
/// \tparam kHidden      Expert hidden width.
/// \tparam kTopK        Routed slots per token.
/// \tparam kWeightFirst True: rmsnorm(w * y); false: rmsnorm(y) * w.
template <int kHidden, int kTopK, bool kWeightFirst>
__global__ void __launch_bounds__(kRowThreads) combine_kernel(
    const bf16_t* __restrict__ y,
    const int32_t* __restrict__ posof,
    const float* __restrict__ topk_weights,
    const bf16_t* __restrict__ norm_weight,
    bf16_t* __restrict__ out,
    float eps) {
  using namespace device;
  constexpr int kElems = kHidden / kRowThreads;  // per thread
  constexpr int kWarps = kRowThreads / kWarpThreads;
  static_assert(kHidden % (kRowThreads * 8) == 0, "each thread owns whole 16-byte units");
  __shared__ float partial[2][kWarps];
  const std::size_t token = blockIdx.x;
  const int32_t tid = threadIdx.x;

  auto load = [&](const bf16_t* row, float* dst) {
#pragma unroll
    for (int u = 0; u < kElems / 8; ++u) {
      const uint4 raw = reinterpret_cast<const uint4*>(row)[tid * (kElems / 8) + u];
      const bf16x2_t* halves = reinterpret_cast<const bf16x2_t*>(&raw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 v = __bfloat1622float2(halves[i]);
        dst[u * 8 + 2 * i] = v.x;
        dst[u * 8 + 2 * i + 1] = v.y;
      }
    }
  };

  float w[kElems], acc[kElems];
  load(norm_weight, w);
#pragma unroll
  for (int i = 0; i < kElems; ++i)
    acc[i] = 0.0f;

  int parity = 0;
#pragma unroll 1
  for (int slot = 0; slot < kTopK; ++slot) {
    const int32_t pos = posof[token * kTopK + slot];
    if (pos < 0) continue;  // uniform across the CTA, so the barrier below stays balanced
    float f[kElems];
    load(y + static_cast<std::size_t>(pos) * kHidden, f);
    float sum_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      if constexpr (kWeightFirst) f[i] *= w[i];
      sum_sq += f[i] * f[i];
    }
    sum_sq = warp::reduce_sum(sum_sq);
    if (tid % kWarpThreads == 0) partial[parity][tid / kWarpThreads] = sum_sq;
    __syncthreads();
    sum_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < kWarps; ++i)
      sum_sq += partial[parity][i];
    parity ^= 1;  // the next slot writes the other buffer: one barrier per slot
    const float inv_rms = rsqrtf(sum_sq / kHidden + eps);
    const float weight = topk_weights[token * kTopK + slot];
#pragma unroll
    for (int i = 0; i < kElems; ++i) {
      const float normed = kWeightFirst ? f[i] * inv_rms : f[i] * inv_rms * w[i];
      acc[i] += normed * weight;
    }
  }

  uint4* dst = reinterpret_cast<uint4*>(out + token * kHidden) + tid * (kElems / 8);
#pragma unroll
  for (int u = 0; u < kElems / 8; ++u) {
    uint4 raw;
    bf16x2_t* halves = reinterpret_cast<bf16x2_t*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      halves[i] = __floats2bfloat162_rn(acc[u * 8 + 2 * i], acc[u * 8 + 2 * i + 1]);
    dst[u] = raw;
  }
}

// ---- host ----------------------------------------------------------------------------

inline auto tensor_map_encode_fn() -> PFN_cuTensorMapEncodeTiled_v12000 {
  static const auto fn = [] {
    void* sym = nullptr;
    cudaDriverEntryPointQueryResult status;
    host::RuntimeDeviceCheck(
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
    host::RuntimeCheck(status == cudaDriverEntryPointSuccess && sym != nullptr, "cuTensorMapEncodeTiled unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
  }();
  return fn;
}

/// \brief Tensor map over bf16 [rows, width], read as box_rows x 64-column boxes
/// with the 128-byte swizzle the wgmma B descriptor expects.
inline CUtensorMap make_activation_map(const void* data, int64_t rows, int64_t width, int box_rows) {
  CUtensorMap map;
  const cuuint64_t dims[2] = {static_cast<cuuint64_t>(width), static_cast<cuuint64_t>(rows)};
  const cuuint64_t strides[1] = {static_cast<cuuint64_t>(width) * sizeof(bf16_t)};
  const cuuint32_t box[2] = {kGroupK, static_cast<cuuint32_t>(box_rows)};
  const cuuint32_t element_strides[2] = {1, 1};
  const CUresult res = tensor_map_encode_fn()(
      &map,
      CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
      2,
      const_cast<void*>(data),
      dims,
      strides,
      box,
      element_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(res));
  return map;
}

template <int kPhase, int kHidden, int kInter>
inline void launch_gemm(const GemmParams& params, const void* activations, int64_t pair_rows, DLDevice device) {
  using namespace host;
  using Shape = GemmShape<kPhase, kHidden, kInter>;
  constexpr auto kernel = gemm_kernel<kPhase, kHidden, kInter>;
  runtime::init_per_device(device, [=] { runtime::set_max_dynamic_smem(kernel, kGemmSmemBytes); });
  const CUtensorMap map = make_activation_map(activations, pair_rows, Shape::kK, kTmaBoxRows);
  const CUtensorMap map_mma = make_activation_map(activations, pair_rows, Shape::kK, kMmaTilePairs);
  // One persistent CTA per SM (launch bound); CTAs past the item count exit after setup.
  LaunchKernel(runtime::get_sm_count(device.device_id), kGemmThreads, device, kGemmSmemBytes)(
      kernel, params, map, map_mma);
}

}  // namespace muse_spark::nvfp4_moe

/**
 * \brief Routed NVFP4 experts for one rank: route selection, both GEMMs,
 *        SwiGLU, post-expert RMSNorm and the top-k weighted sum.
 *
 * Every scratch tensor is caller-owned so the op allocates nothing and is
 * CUDA-graph capturable; nothing here reads device data on the host.
 *
 * \tparam kHidden      Expert hidden width (multiple of 2048).
 * \tparam kInter       Expert intermediate width (multiple of 64).
 * \tparam kNumLocal    Experts held by this rank (<= 32).
 * \tparam kTopK        Routed slots per token.
 * \tparam kWeightFirst Post-expert norm form: rmsnorm(w * y) when true, rmsnorm(y) * w otherwise.
 * \param x             [M, kHidden] bf16, after the pre-expert norm.
 * \param topk_ids      [M, kTopK] int32 global expert ids; ids outside
 *                      [offset, offset + kNumLocal), including negatives, are skipped.
 * \param topk_weights  [M, kTopK] fp32.
 * \param w13_words     [kNumLocal, kInter / 64, kHidden / 64, 8, 32, 4] int32 packed gate/up codes.
 * \param w13_scales    [kNumLocal, kInter / 64, kHidden / 64, 8, 32] int16 scale pairs.
 * \param w13_global_scale [kNumLocal] fp32, see `apply_global_scale`.
 * \param w2_words      [kNumLocal, kHidden / 128, kInter / 64, 8, 32, 4] int32 packed down codes.
 * \param w2_scales     [kNumLocal, kHidden / 128, kInter / 64, 8, 32] int16.
 * \param w2_global_scale  [kNumLocal] fp32.
 * \param norm_weight   [kHidden] bf16 effective post-expert norm weight.
 * \param sort_state    int32, persistent and zero between calls; at least
 *                      64 + 32 * ceil(M * kTopK / 2048) entries. Calls sharing it must not overlap.
 * \param meta          [65] int32 scratch.
 * \param posof         [M * kTopK] int32 scratch.
 * \param gathered      [>= M * kTopK + 32, kHidden] bf16 scratch: GEMM1 input, then GEMM2 output.
 * \param inter         [>= M * kTopK + 32, kInter] bf16 scratch.
 * \param out           [M, kHidden] bf16; tokens with no local expert get zeros.
 * \param local_expert_offset First global id held by this rank.
 * \param eps           Post-expert norm epsilon.
 */
template <int kHidden, int kInter, int kNumLocal, int kTopK, bool kWeightFirst>
void muse_spark_nvfp4_wgmma_moe(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView topk_weights,
    tvm::ffi::TensorView w13_words,
    tvm::ffi::TensorView w13_scales,
    tvm::ffi::TensorView w13_global_scale,
    tvm::ffi::TensorView w2_words,
    tvm::ffi::TensorView w2_scales,
    tvm::ffi::TensorView w2_global_scale,
    tvm::ffi::TensorView norm_weight,
    tvm::ffi::TensorView sort_state,
    tvm::ffi::TensorView meta,
    tvm::ffi::TensorView posof,
    tvm::ffi::TensorView gathered,
    tvm::ffi::TensorView inter,
    tvm::ffi::TensorView out,
    int64_t local_expert_offset,
    double eps) {
  using namespace host;
  using namespace muse_spark::nvfp4_moe;
  static_assert(kNumLocal >= 1 && kNumLocal <= kMaxLocalExperts);
  static_assert(kTopK >= 1);
  using Up = GemmShape<1, kHidden, kInter>;
  using Down = GemmShape<2, kHidden, kInter>;

  SymbolicSize M{"num_tokens"};
  SymbolicSize P{"num_pairs"};
  SymbolicSize R{"pair_rows"};
  SymbolicSize S{"sort_state_size"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();

  TensorMatcher({M, kHidden}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(x).verify(out);
  TensorMatcher({M, kTopK}).with_dtype<int32_t>().with_device(device_).verify(topk_ids);
  TensorMatcher({M, kTopK}).with_dtype<fp32_t>().with_device(device_).verify(topk_weights);
  constexpr int kWarps = kBlockRows / 16;
  TensorMatcher({kNumLocal, Up::kBlocks, Up::kGroups, kWarps, 32, 4})
      .with_dtype<int32_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(w13_words);
  TensorMatcher({kNumLocal, Up::kBlocks, Up::kGroups, kWarps, 32})
      .with_dtype<int16_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(w13_scales);
  TensorMatcher({kNumLocal, Down::kBlocks, Down::kGroups, kWarps, 32, 4})
      .with_dtype<int32_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(w2_words);
  TensorMatcher({kNumLocal, Down::kBlocks, Down::kGroups, kWarps, 32})
      .with_dtype<int16_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(w2_scales);
  TensorMatcher({kNumLocal}).with_dtype<fp32_t>().with_device(device_).verify(w13_global_scale).verify(w2_global_scale);
  TensorMatcher({kHidden}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(norm_weight);
  TensorMatcher({S}).with_dtype<int32_t>().with_device(device_).verify(sort_state);
  TensorMatcher({kMetaInts}).with_dtype<int32_t>().with_device(device_).verify(meta);
  TensorMatcher({P}).with_dtype<int32_t>().with_device(device_).verify(posof);
  TensorMatcher({R, kHidden}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(gathered);
  TensorMatcher({R, kInter}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(inter);

  const int64_t num_tokens = M.unwrap();
  const int64_t num_pairs = num_tokens * kTopK;
  const int64_t pair_rows = R.unwrap();
  const DLDevice device = device_.unwrap();
  if (num_tokens == 0) return;

  const int64_t sort_blocks = div_ceil(num_pairs, static_cast<int64_t>(kSortBlockPairs));
  CHECK_HOST(P.unwrap() == num_pairs) << "posof must hold one entry per (token, slot)";
  // The GEMMs read whole 32-row TMA boxes starting at any pair row.
  CHECK_HOST(pair_rows >= num_pairs + kTmaBoxRows) << "pair scratch needs " << kTmaBoxRows << " padding rows";
  CHECK_HOST(pair_rows <= INT32_MAX) << "pair rows are indexed with int32";
  CHECK_HOST(S.unwrap() >= kSortStateHeader + sort_blocks * kMaxLocalExperts)
      << "sort_state too small for " << num_tokens << " tokens";

  const RouteParams route{
      .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
      .sort_state = static_cast<int32_t*>(sort_state.data_ptr()),
      .meta = static_cast<int32_t*>(meta.data_ptr()),
      .posof = static_cast<int32_t*>(posof.data_ptr()),
      .num_pairs = static_cast<int32_t>(num_pairs),
      .local_expert_offset = static_cast<int32_t>(local_expert_offset),
  };
  const auto sort_grid = static_cast<uint32_t>(sort_blocks);
  if (sort_grid == 1) {
    LaunchKernel(sort_grid, kSortThreads, device)(route_single_kernel<kNumLocal>, route);
  } else {
    LaunchKernel(sort_grid, kSortThreads, device)(route_count_kernel<kNumLocal>, route);
    LaunchKernel(sort_grid, kSortThreads, device)(route_scatter_kernel<kNumLocal>, route);
  }

  const auto token_grid = static_cast<uint32_t>(num_tokens);
  auto* gathered_ptr = static_cast<bf16_t*>(gathered.data_ptr());
  auto* inter_ptr = static_cast<bf16_t*>(inter.data_ptr());
  LaunchKernel(token_grid, kRowThreads, device)(
      gather_kernel<kHidden, kTopK>, static_cast<const bf16_t*>(x.data_ptr()), route.posof, gathered_ptr);

  const GemmParams up{
      .words = static_cast<const uint4*>(w13_words.data_ptr()),
      .scale_pairs = static_cast<const uint16_t*>(w13_scales.data_ptr()),
      .global_scale = static_cast<const float*>(w13_global_scale.data_ptr()),
      .meta = route.meta,
      .out = inter_ptr,
  };
  launch_gemm<1, kHidden, kInter>(up, gathered_ptr, pair_rows, device);
  // GEMM1 has consumed `gathered`, so GEMM2 writes the expert outputs back into it.
  const GemmParams down{
      .words = static_cast<const uint4*>(w2_words.data_ptr()),
      .scale_pairs = static_cast<const uint16_t*>(w2_scales.data_ptr()),
      .global_scale = static_cast<const float*>(w2_global_scale.data_ptr()),
      .meta = route.meta,
      .out = gathered_ptr,
  };
  launch_gemm<2, kHidden, kInter>(down, inter_ptr, pair_rows, device);

  LaunchKernel(token_grid, kRowThreads, device)(
      combine_kernel<kHidden, kTopK, kWeightFirst>,
      static_cast<const bf16_t*>(gathered_ptr),
      static_cast<const int32_t*>(route.posof),
      static_cast<const float*>(topk_weights.data_ptr()),
      static_cast<const bf16_t*>(norm_weight.data_ptr()),
      static_cast<bf16_t*>(out.data_ptr()),
      static_cast<float>(eps));
}

}  // namespace sglang
