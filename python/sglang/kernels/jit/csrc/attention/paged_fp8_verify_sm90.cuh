/*
 * FP8 (E4M3) attention over a paged KV cache for a few query rows per request, on SM90: per request and KV
 * head, at most 64 packed query rows (rows x query heads of the KV head) against the whole context.
 *
 *   - one single-warpgroup block per (request, KV head, split of the key range);
 *   - K and V tiles are fetched two ahead: 128 keys on consecutive cache rows by two bulk tensor copies,
 *     any other tile row by row through the page table (cp.async);
 *   - rows beyond the packed query rows do no softmax work.
 * Sliding-window layers are not routed here today; the window bound (window_left) is kept for them.
 * Precision and rounding points are FlashAttention-3's FP8 path's: QK^T by wgmma (e4m3 x e4m3, FP32
 * accumulation), online softmax in FP32 (exp2 of scaled scores), P x 2^8 rounded to e4m3, PV by wgmma
 * (FP32), division by the FP32 row sum, FP32 combination of split key ranges by log-sum-exp, one rounding
 * to BF16. Tiles (64 x 128, head dimension 64) and key splits are this kernel's, so the FP32 summation
 * order differs from FA3's. V is transposed in shared memory for the PV wgmma.
 */

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/cuda_host_adapter.hpp>
#include <cutlass/array.h>
#include <cutlass/bfloat16.h>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

// The FP8 helpers use the cute names unqualified (see sparse_mla_q8kv8_prefill_sm90/kernel.cuh).
using namespace cute;
#include "../sparse_mla_q8kv8_prefill_sm90/dense_fp8_transpose_v.h"
#include "../sparse_mla_q8kv8_prefill_sm90/dense_fp8_utils.h"
#include "../sparse_mla_q8kv8_prefill_sm90/helpers.h"

namespace sglang {

namespace device::paged_fp8_attn {

using fp8_t = cutlass::float_e4m3_t;
using bf16_t = cutlass::bfloat16_t;

inline constexpr int kBlockM = 64;     // packed query rows of one KV head
inline constexpr int kBlockN = 128;    // keys per tile
inline constexpr int kHeadDim = 64;
inline constexpr int kStages = 3;      // tiles held in shared memory: the one in use and two on their way
inline constexpr int kThreads = 128;   // one warpgroup
inline constexpr int kMaxOffset = 8;   // P is scaled by 2^8 before its e4m3 rounding, as FlashAttention-3 does
inline constexpr int kMaxSplits = 64;
inline constexpr int kCombineRows = 8;       // rows of one combine block
inline constexpr int kCombineThreads = 64;  // a thread per row and eight values of it
inline constexpr int kBoundsThreads = 128;
// A tile's cost to a block, in eighths of a bulk-copied tile: gathered row by row, 1.9 times on SM90.
inline constexpr int kBulkCost = 8;
inline constexpr int kGatherCost = 15;

using SmemLayoutQ = decltype(coalesce(
    tile_to_shape(GMMA::Layout_K_SW64_Atom<fp8_t>{}, Shape<Int<kBlockM>, Int<kHeadDim>>{}, Step<_1, _2>{}),
    Shape<_1, _1>{}));
using SmemLayoutK = decltype(coalesce(
    tile_to_shape(GMMA::Layout_K_SW64_Atom<fp8_t>{}, Shape<Int<kBlockN>, Int<kHeadDim>>{}, Step<_1, _2>{}),
    Shape<_1, _1>{}));
using TransposeV = SmemTransposeFp8_64x64<kBlockN, kHeadDim>;
using SmemLayoutV = TransposeV::SmemLayoutV;     // (keys, head dimension) as fetched
using SmemLayoutVt = TransposeV::SmemLayoutVt;   // (head dimension, keys) for the PV wgmma

using TiledMmaQK = decltype(make_tiled_mma(GMMA::MMA_64x128x32_F32E4M3E4M3_SS_TN<>{}, Layout<Shape<_1, _1, _1>>{}));
using TiledMmaPV = decltype(make_tiled_mma(GMMA::MMA_64x64x32_F32E4M3E4M3_RS_TN<>{}, Layout<Shape<_1, _1, _1>>{}));

struct SharedMemoryPlan {
  array_aligned<fp8_t, cosize_v<SmemLayoutQ>> q;
  array_aligned<fp8_t, cosize_v<SmemLayoutK>> k[kStages];
  array_aligned<fp8_t, cosize_v<SmemLayoutV>> v[kStages];
  array_aligned<fp8_t, cosize_v<SmemLayoutVt>> vt;
  cutlass::arch::ClusterTransactionBarrier ready[kStages];   // the K and V tile of a stage have arrived
};

struct Params {
  const fp8_t* q;               // [rows, q_heads, 64]
  const fp8_t* k_cache;         // token rows kv_row_stride bytes apart, KV head h at byte h * 64
  const fp8_t* v_cache;
  const int32_t* page_table;    // [batch, table_stride] page of each key position
  const int32_t* seqlens_k;     // [batch] keys of each request, the new rows included
  const int32_t* cu_seqlens_q;  // [batch + 1] first row of each request
  bf16_t* out;                  // [rows, q_heads, 64]
  float* o_partial;             // [batch, kv_heads, splits, 64, 64] when splits > 1
  float* lse_partial;           // [batch, kv_heads, splits, 64] when splits > 1
  const int32_t* tile_base;     // [batch, plan_stride] first cache row of each key tile, or -1 (plan_kernel)
  const int32_t* split_bounds;  // [batch, splits + 1] first tile of each split of a request's tiles (bounds_kernel)
  CUtensorMap k_map;            // (64 bytes of a head, KV heads, cache rows) with boxes of one key tile
  CUtensorMap v_map;
  int64_t plan_stride;
  int64_t kv_row_stride;
  int64_t table_stride;
  int32_t q_heads;
  int32_t kv_heads;
  int32_t group;                // query heads per KV head
  int32_t splits;
  int32_t window_left;          // keys visible to the left of a row's own position, -1: all
  int32_t page_size;
  float scale_log2;             // softmax scale * log2(e)
};

__forceinline__ __device__ void cp_async_16(const void* src, void* dst, bool pred) {
  const uint32_t dst_addr = cute::cast_smem_ptr_to_uint(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst_addr), "l"(src), "r"(pred ? 16 : 0));
}

// A 16-byte piece of a K or V row; `size` is 16, or 0 for a zero-filled piece.
__forceinline__ __device__ void cp_async_kv(const void* src, uint32_t dst_addr, int size, int64_t policy) {
  asm volatile(
      "cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2, %3;\n" ::"r"(dst_addr),
      "l"(src),
      "r"(size),
      "l"(policy));
}

// One block computes the packed rows of (request, KV head) against one split of the request's key tiles.
// UnitPages: every page holds one token, so a key's row is its page-table entry.
template <bool UnitPages>
__global__ void __launch_bounds__(kThreads) verify_kernel(__grid_constant__ const Params params) {
  extern __shared__ char smem_buf[];
  SharedMemoryPlan& plan = *reinterpret_cast<SharedMemoryPlan*>(smem_buf);
  const int tid = threadIdx.x;
  const int split = blockIdx.x, kvh = blockIdx.y, req = blockIdx.z;
  const int group = params.group;
  const int seqlen_k = params.seqlens_k[req];
  const int q_begin = params.cu_seqlens_q[req];
  const int seqlen_q = params.cu_seqlens_q[req + 1] - q_begin;
  const int rows = seqlen_q * group;                 // at most kBlockM, the caller checks
  const int diag = seqlen_k - seqlen_q;              // row i sees the keys up to diag + i
  const int window = params.window_left;
  const int key_lo = window < 0 ? 0 : (diag - window > 0 ? diag - window : 0);
  const int n_lo = key_lo / kBlockN;
  const int n_hi = (seqlen_k + kBlockN - 1) / kBlockN;
  const int n_tiles = n_hi > n_lo ? n_hi - n_lo : 0;
  // This block's tiles, from the highest keys down: [t_lo, t_hi). Over a whole context the splits are the
  // planned ones of equal cost; over a window, equal shares of its tiles.
  const bool planned = window < 0;
  const int32_t* bound = params.split_bounds + static_cast<int64_t>(req) * (params.splits + 1) + split;
  const int t_lo =
      planned ? __ldg(bound) : n_lo + static_cast<int>(static_cast<int64_t>(n_tiles) * split / params.splits);
  const int t_hi =
      planned ? __ldg(bound + 1) : n_lo + static_cast<int>(static_cast<int64_t>(n_tiles) * (split + 1) / params.splits);

  const float scale_log2 = params.scale_log2;
  // A thread's two rows in a 64-row wgmma fragment, and the first of its two columns in a group of eight.
  const int row0 = 16 * (tid / 32) + (tid % 32) / 4;
  const int col0 = 2 * (tid % 4);

  Tensor sQ = make_tensor(make_smem_ptr(plan.q.data()), SmemLayoutQ{});
  Tensor sVt = make_tensor(make_smem_ptr(plan.vt.data()), SmemLayoutVt{});
  const int64_t policy = sm90::createpolicy_evict_first();

  // A stage is ready when all threads have arrived on its barrier and its copies have landed.
  if (tid == 0) {
#pragma unroll
    for (int stage = 0; stage < kStages; ++stage) plan.ready[stage].init(kThreads);
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();

  // Q: two threads per row, two 16-byte pieces each; rows past the packed rows are zero.
  {
    const int row = tid / 2;
    const bool live = row < rows;
    const int pos = live ? row / group : 0, head = live ? kvh * group + row % group : 0;
    const fp8_t* src = params.q + (static_cast<int64_t>(q_begin + pos) * params.q_heads + head) * kHeadDim;
#pragma unroll
    for (int piece = 0; piece < 2; ++piece) {
      const int col = 16 * (2 * (tid % 2) + piece);
      cp_async_16(src + col, &sQ(row, col), live);
    }
    asm volatile("cp.async.commit_group;\n" ::);
  }

  // K and V of a tile: thread t fetches key row t; rows past the sequence are zero (and masked below).
  // Where the thread's four 16-byte pieces go in the first K and V stage (the swizzle moves them in a row).
  uint32_t k_dst[kHeadDim / 16], v_dst[kHeadDim / 16];
  {
    Tensor sK0 = make_tensor(make_smem_ptr(plan.k[0].data()), SmemLayoutK{});
    Tensor sV0 = make_tensor(make_smem_ptr(plan.v[0].data()), SmemLayoutV{});
#pragma unroll
    for (int piece = 0; piece < kHeadDim / 16; ++piece) {
      k_dst[piece] = cute::cast_smem_ptr_to_uint(&sK0(tid, 16 * piece));
      v_dst[piece] = cute::cast_smem_ptr_to_uint(&sV0(tid, 16 * piece));
    }
  }
  const int32_t* table = params.page_table + static_cast<int64_t>(req) * params.table_stride;
  auto token_of = [&](int n) -> int64_t {
    int p = n * kBlockN + tid;
    p = p < seqlen_k ? p : seqlen_k - 1;
    if constexpr (UnitPages) {
      return static_cast<int64_t>(__ldg(table + p));
    } else {
      const int page = params.page_size;
      return static_cast<int64_t>(__ldg(table + p / page)) * page + p % page;
    }
  };
  auto fetch = [&](int n, int64_t token) {
    const uint32_t stage_bytes = static_cast<uint32_t>(n % kStages) * static_cast<uint32_t>(sizeof(plan.k[0]));
    const int size = n * kBlockN + tid < seqlen_k ? 16 : 0;
    const int64_t row_bytes = token * params.kv_row_stride + kvh * kHeadDim;
    const fp8_t* gk = params.k_cache + row_bytes;
    const fp8_t* gv = params.v_cache + row_bytes;
#pragma unroll
    for (int piece = 0; piece < kHeadDim / 16; ++piece) {
      cp_async_kv(gk + 16 * piece, k_dst[piece] + stage_bytes, size, policy);
      cp_async_kv(gv + 16 * piece, v_dst[piece] + stage_bytes, size, policy);
    }
  };
  // The next tile down: by bulk copies if the plan says its keys are consecutive cache rows, else row by row.
  const int32_t* tile_base = params.tile_base + static_cast<int64_t>(req) * params.plan_stride;
  constexpr uint64_t kBulkHint = static_cast<uint64_t>(TMA::CacheHintSm90::EVICT_NORMAL);
  int n_fetch = t_hi - 1;
  auto fetch_next = [&]() {
    if (n_fetch >= t_lo) {
      const int stage = n_fetch % kStages;
      uint64_t* ready = reinterpret_cast<uint64_t*>(&plan.ready[stage]);
      int base = tid % 32 == 0 ? __ldg(tile_base + n_fetch) : 0;   // one load per warp
      base = __shfl_sync(0xffffffff, base, 0);
      if (base >= 0) {
        if (tid == 0) {
          plan.ready[stage].arrive_and_expect_tx(2 * kBlockN * kHeadDim);
          SM90_TMA_LOAD_3D::copy(&params.k_map, ready, kBulkHint, plan.k[stage].data(), 0, kvh, base);
          SM90_TMA_LOAD_3D::copy(&params.v_map, ready, kBulkHint, plan.v[stage].data(), 0, kvh, base);
        } else {
          plan.ready[stage].arrive();
        }
      } else {
        fetch(n_fetch, token_of(n_fetch));
        cutlass::arch::cpasync_barrier_arrive_noinc(ready);
      }
    }
    --n_fetch;
  };
#pragma unroll
  for (int i = 0; i < kStages - 1; ++i) fetch_next();
  // Q is in shared memory for every thread before the first tile.
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();
  uint32_t phases = 0;   // bit s: parity of the next arrival of stage s

  // The thread's two rows: whether each is a packed row, and its position among the request's rows.
  const bool row_live[2] = {row0 < rows, row0 + 8 < rows};
  const int row_pos[2] = {row0 / group, (row0 + 8) / group};

  Tensor rS = partition_fragment_C(TiledMmaQK{}, Shape<Int<kBlockM>, Int<kBlockN>>{});
  Tensor rO = partition_fragment_C(TiledMmaPV{}, Shape<Int<kBlockM>, Int<kHeadDim>>{});
  using PLayout = decltype(flash::convert_layout_acc_Aregs<TiledMmaPV>(
      partition_fragment_C(TiledMmaQK{}, Shape<Int<kBlockM>, Int<kBlockN>>{}).layout()));
  Tensor rP = make_tensor<fp8_t>(PLayout{});
  cute::fill(rO, 0.f);
  float row_max[2] = {-INFINITY, -INFINITY};
  float row_sum[2] = {0.f, 0.f};
  TransposeV transpose_v;

  CUTE_NO_UNROLL
  for (int n = t_hi - 1; n >= t_lo; --n) {
    fetch_next();
    const int stage = n % kStages;
    plan.ready[stage].wait((phases >> stage) & 1);
    phases ^= 1u << stage;

    // V^T of the tile.
    {
      Tensor sV_src = as_position_independent_swizzle_tensor(
          make_tensor(make_smem_ptr(plan.v[stage].data()), TransposeV::SmemLayoutTransposeV{}));
      Tensor sVt_dst = as_position_independent_swizzle_tensor(
          make_tensor(make_smem_ptr(plan.vt.data()), TransposeV::SmemLayoutTransposeVt{}));
      transpose_v.transpose_pair(
          flatten(sV_src(_, 0, 0)), flatten(sVt_dst(_, 0, 0)), flatten(sV_src(_, 1, 0)), flatten(sVt_dst(_, 1, 0)));
    }

    // S = Q K^T.
    {
      Tensor sK = make_tensor(make_smem_ptr(plan.k[stage].data()), SmemLayoutK{});
      sm90::gemm_ss(true, TiledMmaQK{}, sQ, sK, rS, tid);
      warpgroup_commit_batch();
      warpgroup_wait<0>();
      warpgroup_fence_operand(rS);
    }

    // Online softmax of the thread's two rows; element 4 g + 2 r + c is (row0 + 8 r, 8 g + col0 + c).
    const int key0 = n * kBlockN;
    const bool edge = key0 + kBlockN - 1 > diag || (window >= 0 && key0 < diag + seqlen_q - 1 - window);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const bool live = row_live[r];
      float tile_max = -INFINITY;
      if (live) {
        if (edge) {
          const int last = diag + row_pos[r];                     // the row's own position
          const int first = window >= 0 ? last - window : INT_MIN;
#pragma unroll
          for (int g = 0; g < kBlockN / 8; ++g) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
              const int key = key0 + 8 * g + col0 + c;
              if (key > last || key < first) rS(4 * g + 2 * r + c) = -INFINITY;
            }
          }
        }
#pragma unroll
        for (int g = 0; g < kBlockN / 8; ++g) {
          tile_max = fmaxf(tile_max, fmaxf(rS(4 * g + 2 * r), rS(4 * g + 2 * r + 1)));
        }
      }
      tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, 1));
      tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffff, tile_max, 2));
      if (live) {
        const float previous = row_max[r];
        const float current = fmaxf(previous, tile_max);
        row_max[r] = current;
        const bool none = current == -INFINITY;                   // nothing visible so far
        const float rescale = exp2f((previous - (none ? 0.f : current)) * scale_log2);
        const float max_scaled = none ? 0.f : current * scale_log2 - static_cast<float>(kMaxOffset);
        float sum = row_sum[r] * rescale;
#pragma unroll
        for (int g = 0; g < kBlockN / 8; ++g) {
#pragma unroll
          for (int c = 0; c < 2; ++c) {
            const float p = exp2f(rS(4 * g + 2 * r + c) * scale_log2 - max_scaled);
            rS(4 * g + 2 * r + c) = p;
            sum += p;
          }
        }
        row_sum[r] = sum;
#pragma unroll
        for (int g = 0; g < kHeadDim / 8; ++g) {
          rO(4 * g + 2 * r) *= rescale;
          rO(4 * g + 2 * r + 1) *= rescale;
        }
      } else {
#pragma unroll
        for (int g = 0; g < kBlockN / 8; ++g) {
          rS(4 * g + 2 * r) = 0.f;
          rS(4 * g + 2 * r + 1) = 0.f;
        }
      }
    }

    // P in e4m3, in the register layout of the PV wgmma's first operand.
    if (row_live[0] || row_live[1]) {
      flash::permute_Cregs_fp8(rS);
      Tensor rP_acc = make_tensor(rS.data(), flash::convert_layout_acc_Aregs<TiledMmaPV>(rS.layout()));
      flash::convert_type_out(rP_acc, rP);
    } else {
      cute::fill(rP, fp8_t(0.f));
    }

    // O += P V.
    __syncthreads();   // V^T is complete
    sm90::gemm_rs(false, TiledMmaPV{}, rP, sVt, rO, tid);
    warpgroup_commit_batch();
    warpgroup_wait<0>();
    warpgroup_fence_operand(rO);
  }
  asm volatile("cp.async.wait_group 0;\n" ::);

  // Row sums over the four threads of a row, then the normalized rows and their log-sum-exp.
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    float sum = row_sum[r];
    sum += __shfl_xor_sync(0xffffffff, sum, 1);
    sum += __shfl_xor_sync(0xffffffff, sum, 2);
    row_sum[r] = sum;
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int row = row0 + 8 * r;
    if (!row_live[r]) continue;
    const float sum = row_sum[r];
    const bool empty = sum == 0.f || sum != sum;
    const float inverse = empty ? 0.f : 1.f / sum;
    if (params.splits == 1) {
      const int pos = row_pos[r], head = kvh * group + row - row_pos[r] * group;
      bf16_t* dst = params.out + (static_cast<int64_t>(q_begin + pos) * params.q_heads + head) * kHeadDim + col0;
#pragma unroll
      for (int g = 0; g < kHeadDim / 8; ++g) {
        const bf16_t pair[2] = {
            static_cast<bf16_t>(rO(4 * g + 2 * r) * inverse), static_cast<bf16_t>(rO(4 * g + 2 * r + 1) * inverse)};
        *reinterpret_cast<uint32_t*>(dst + 8 * g) = *reinterpret_cast<const uint32_t*>(pair);
      }
    } else {
      const int64_t slot = ((static_cast<int64_t>(req) * params.kv_heads + kvh) * params.splits + split) * kBlockM + row;
      float* dst = params.o_partial + slot * kHeadDim + col0;
#pragma unroll
      for (int g = 0; g < kHeadDim / 8; ++g) {
        *reinterpret_cast<float2*>(dst + 8 * g) =
            make_float2(rO(4 * g + 2 * r) * inverse, rO(4 * g + 2 * r + 1) * inverse);
      }
      if (tid % 4 == 0) {
        const float scaled = sum * (1.f / static_cast<float>(1 << kMaxOffset));
        params.lse_partial[slot] =
            empty ? -INFINITY : row_max[r] * (scale_log2 * static_cast<float>(M_LN2)) + logf(scaled);
      }
    }
  }
}

// One block per (key tile, request): the tile's first cache row if the tile is 128 keys of the request on
// consecutive cache rows, else -1 (also for a tile the request does not fill: rows behind its last key
// need not be backed memory).
template <bool UnitPages>
__global__ void __launch_bounds__(kBlockN) plan_kernel(
    const int32_t* page_table,
    const int32_t* seqlens_k,
    int32_t* tile_base,
    int64_t table_stride,
    int64_t plan_stride,
    int32_t page_size) {
  const int n = blockIdx.x, req = blockIdx.y;
  const int seqlen_k = seqlens_k[req];
  const int key0 = n * kBlockN;
  if (key0 >= seqlen_k) return;
  const int32_t* table = page_table + static_cast<int64_t>(req) * table_stride;
  auto row_of = [&](int p) -> int {
    if constexpr (UnitPages) {
      return __ldg(table + p);
    } else {
      return __ldg(table + p / page_size) * page_size + p % page_size;
    }
  };
  const int key = key0 + static_cast<int>(threadIdx.x);
  const int first = row_of(key0);
  const bool in_line = key < seqlen_k && row_of(key) == first + static_cast<int>(threadIdx.x);
  const int all_in_line = __syncthreads_and(in_line);
  if (threadIdx.x == 0) tile_base[static_cast<int64_t>(req) * plan_stride + n] = all_in_line ? first : -1;
}

// One block per request: the first tile of each split, for splits of about equal cost (a tile gathered
// row by row costs more than a bulk-copied one, and such tiles sit together at the end).
__global__ void __launch_bounds__(kBoundsThreads) bounds_kernel(
    const int32_t* seqlens_k, const int32_t* tile_base, int32_t* bounds, int64_t plan_stride, int32_t splits) {
  __shared__ int chunk_cost[kBoundsThreads];
  const int req = blockIdx.x, tid = threadIdx.x;
  const int tiles_k = (seqlens_k[req] + kBlockN - 1) / kBlockN;
  const int n_tiles = tiles_k < plan_stride ? tiles_k : static_cast<int>(plan_stride);
  const int chunk = (n_tiles + kBoundsThreads - 1) / kBoundsThreads;   // tiles of a thread
  const int32_t* base = tile_base + static_cast<int64_t>(req) * plan_stride;
  int32_t* out = bounds + static_cast<int64_t>(req) * (splits + 1);
  const int first = tid * chunk;
  const int last = first + chunk < n_tiles ? first + chunk : n_tiles;
  auto cost_of = [&](int n) { return __ldg(base + n) >= 0 ? kBulkCost : kGatherCost; };
  int own = 0;
  for (int n = first; n < last; ++n) own += cost_of(n);
  chunk_cost[tid] = own;
  __syncthreads();
  int before = 0, total = 0;   // cost of the tiles below this thread's, and of all tiles
  for (int t = 0; t < kBoundsThreads; ++t) {
    const int c = chunk_cost[t];
    before += t < tid ? c : 0;
    total += c;
  }
  if (tid == 0) {
    out[0] = 0;
    out[splits] = n_tiles;
  }
  if (total == 0) {   // a request without a tile: every split is empty
    if (tid >= 1 && tid < splits) out[tid] = 0;
    return;
  }
  // Split j begins behind the first tile at which the cost so far reaches j / splits of the total.
  int cost = before;
  for (int n = first; n < last; ++n) {
    const int next = cost + cost_of(n);
    const int reached = static_cast<int>(static_cast<int64_t>(cost) * splits / total);
    const int reaches = static_cast<int>(static_cast<int64_t>(next) * splits / total);
    for (int j = reached + 1; j <= reaches && j < splits; ++j) out[j] = n + 1;
    cost = next;
  }
}

// Shared memory of a combine block: for each split the eight rows' values, then their log-sum-exp, then a barrier.
__forceinline__ __host__ __device__ constexpr std::size_t combine_smem_bytes(int splits) {
  return static_cast<std::size_t>(splits) * kCombineRows * (kHeadDim + 1) * sizeof(float) + 16;
}

// One block per (eight rows, KV head, request): the splits' rows, each weighted by its share of the
// softmax sum; they come to shared memory by bulk copies.
__global__ void __launch_bounds__(kCombineThreads) combine_kernel(const Params params) {
  extern __shared__ char smem_buf[];
  const int row0 = blockIdx.x * kCombineRows, kvh = blockIdx.y, req = blockIdx.z;
  const int q_begin = params.cu_seqlens_q[req];
  const int seqlen_q = params.cu_seqlens_q[req + 1] - q_begin;
  const int group = params.group;
  if (row0 >= seqlen_q * group) return;
  const int splits = params.splits;
  constexpr int kRowBytes = kHeadDim * sizeof(float);
  float* values = reinterpret_cast<float*>(smem_buf);                       // [splits][8 rows][64]
  float* lse_rows = values + static_cast<std::size_t>(splits) * kCombineRows * kHeadDim;   // [splits][8 rows]
  auto& arrived = *reinterpret_cast<cutlass::arch::ClusterTransactionBarrier*>(lse_rows + splits * kCombineRows);
  if (threadIdx.x == 0) {
    arrived.init(1);
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const int64_t slot = (static_cast<int64_t>(req) * params.kv_heads + kvh) * splits * kBlockM + row0;
    arrived.arrive_and_expect_tx(static_cast<uint32_t>(splits) * kCombineRows * (kRowBytes + sizeof(float)));
    uint64_t* bar = reinterpret_cast<uint64_t*>(&arrived);
    for (int s = 0; s < splits; ++s) {
      const int64_t at = slot + static_cast<int64_t>(s) * kBlockM;
      SM90_BULK_COPY_G2S::copy(
          params.o_partial + at * kHeadDim, bar, values + s * kCombineRows * kHeadDim, kCombineRows * kRowBytes);
      SM90_BULK_COPY_G2S::copy(
          params.lse_partial + at, bar, lse_rows + s * kCombineRows, kCombineRows * static_cast<int>(sizeof(float)));
    }
  }
  arrived.wait(0);

  const int local = threadIdx.x / 8, part = threadIdx.x % 8;   // row of the block, eight values of it
  const int row = row0 + local;
  if (row >= seqlen_q * group) return;
  float lse_max = -INFINITY;
  for (int s = 0; s < splits; ++s) lse_max = fmaxf(lse_max, lse_rows[s * kCombineRows + local]);
  lse_max = lse_max == -INFINITY ? 0.f : lse_max;
  float lse_sum = 0.f;
  for (int s = 0; s < splits; ++s) lse_sum += expf(lse_rows[s * kCombineRows + local] - lse_max);
  const float lse_total = (lse_sum == 0.f || lse_sum != lse_sum) ? INFINITY : logf(lse_sum) + lse_max;
  float acc[8];
#pragma unroll
  for (int d = 0; d < 8; ++d) acc[d] = 0.f;
  for (int s = 0; s < splits; ++s) {
    const float weight = expf(lse_rows[s * kCombineRows + local] - lse_total);
    if (weight == 0.f) continue;   // a split that saw no key of the row adds nothing
    const float4* v = reinterpret_cast<const float4*>(values + (s * kCombineRows + local) * kHeadDim + 8 * part);
    const float4 lo = v[0], hi = v[1];
    acc[0] += weight * lo.x;
    acc[1] += weight * lo.y;
    acc[2] += weight * lo.z;
    acc[3] += weight * lo.w;
    acc[4] += weight * hi.x;
    acc[5] += weight * hi.y;
    acc[6] += weight * hi.z;
    acc[7] += weight * hi.w;
  }
  const int pos = row / group, head = kvh * group + row % group;
  bf16_t* dst = params.out + (static_cast<int64_t>(q_begin + pos) * params.q_heads + head) * kHeadDim + 8 * part;
#pragma unroll
  for (int d = 0; d < 8; ++d) dst[d] = static_cast<bf16_t>(acc[d]);
}

}  // namespace device::paged_fp8_attn

// tile_base [batch, tiles] int32 for a page table [batch, pages] and its key counts (see plan_kernel), and
// split_bounds [batch, splits + 1] int32 for that many splits of each request's tiles (see bounds_kernel).
inline void paged_fp8_tile_plan(
    tvm::ffi::TensorView page_table,
    tvm::ffi::TensorView seqlens_k,
    tvm::ffi::TensorView tile_base,
    tvm::ffi::TensorView split_bounds,
    int64_t page_size) {
  using namespace host;
  namespace attn = device::paged_fp8_attn;

  auto device = SymbolicDevice{};
  auto batch = SymbolicSize{"batch"};
  device.set_options<kDLCUDA>();
  TensorMatcher({batch}).with_dtype<int32_t>().with_device(device).verify(seqlens_k);
  TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(page_table);
  TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(tile_base);
  TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(split_bounds);
  const int64_t num_requests = batch.unwrap();
  if (num_requests == 0) return;
  RuntimeCheck(page_table.is_contiguous() && tile_base.is_contiguous(), "the page table and the plan must be contiguous");
  RuntimeCheck(page_table.size(0) >= num_requests && tile_base.size(0) >= num_requests, "a row per request");
  const int64_t splits = split_bounds.size(1) - 1;
  RuntimeCheck(split_bounds.is_contiguous() && split_bounds.size(0) >= num_requests, "a row of bounds per request");
  RuntimeCheck(splits >= 1 && splits <= attn::kMaxSplits, "unsupported number of splits");
  RuntimeCheck(page_size >= 1, "unsupported page size");
  const int64_t tiles = tile_base.size(1);
  RuntimeCheck(tiles * attn::kBlockN >= page_table.size(1) * page_size, "the plan has too few tiles for the page table");
  cudaStream_t stream = LaunchKernel::resolve_device(device.unwrap());
  const dim3 grid(static_cast<unsigned>(tiles), static_cast<unsigned>(num_requests));
  const auto table_ptr = static_cast<const int32_t*>(page_table.data_ptr());
  const auto seqlens_ptr = static_cast<const int32_t*>(seqlens_k.data_ptr());
  const auto plan_ptr = static_cast<int32_t*>(tile_base.data_ptr());
  if (page_size == 1) {
    attn::plan_kernel<true><<<grid, attn::kBlockN, 0, stream>>>(table_ptr, seqlens_ptr, plan_ptr, page_table.size(1), tiles, 1);
  } else {
    attn::plan_kernel<false><<<grid, attn::kBlockN, 0, stream>>>(
        table_ptr, seqlens_ptr, plan_ptr, page_table.size(1), tiles, static_cast<int32_t>(page_size));
  }
  attn::bounds_kernel<<<static_cast<unsigned>(num_requests), attn::kBoundsThreads, 0, stream>>>(
      seqlens_ptr, plan_ptr, static_cast<int32_t*>(split_bounds.data_ptr()), tiles, static_cast<int32_t>(splits));
}

// q [rows, q_heads, 64] e4m3; k_cache / v_cache token rows of kv_row_stride bytes with kv_heads heads of 64;
// page_table [batch, pages] int32; seqlens_k [batch] int32; cu_seqlens_q [batch + 1] int32; out [rows, q_heads, 64]
// bf16; o_partial / lse_partial FP32 scratch for splits > 1. Every request has at most 64 / (q_heads / kv_heads) rows.
inline void paged_fp8_verify_attention(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k_cache,
    tvm::ffi::TensorView v_cache,
    tvm::ffi::TensorView page_table,
    tvm::ffi::TensorView seqlens_k,
    tvm::ffi::TensorView cu_seqlens_q,
    tvm::ffi::TensorView tile_base,
    tvm::ffi::TensorView split_bounds,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView o_partial,
    tvm::ffi::TensorView lse_partial,
    int64_t kv_heads,
    int64_t kv_rows,
    int64_t kv_row_stride,
    int64_t page_size,
    int64_t splits,
    int64_t window_left,
    double softmax_scale) {
  using namespace host;
  namespace attn = device::paged_fp8_attn;

  auto device = SymbolicDevice{};
  auto batch = SymbolicSize{"batch"};
  device.set_options<kDLCUDA>();
  TensorMatcher({batch}).with_dtype<int32_t>().with_device(device).verify(seqlens_k);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(cu_seqlens_q);
  TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(page_table);
  const int64_t num_requests = batch.unwrap();
  if (num_requests == 0) return;
  const int64_t q_heads = q.size(1);
  RuntimeCheck(q.ndim() == 3 && out.ndim() == 3 && q.size(2) == attn::kHeadDim, "q and out are [rows, heads, 64]");
  RuntimeCheck(out.size(0) == q.size(0) && out.size(1) == q_heads && out.size(2) == attn::kHeadDim, "out must match q");
  RuntimeCheck(q.is_contiguous() && out.is_contiguous() && page_table.is_contiguous(), "q, out and the page table must be contiguous");
  RuntimeCheck(kv_heads >= 1 && q_heads % kv_heads == 0, "query heads must be a multiple of the KV heads");
  RuntimeCheck(q_heads / kv_heads <= attn::kBlockM, "too many query heads per KV head");
  RuntimeCheck(cu_seqlens_q.size(0) == num_requests + 1, "cu_seqlens_q holds batch + 1 entries");
  RuntimeCheck(page_table.size(0) >= num_requests, "the page table has a row per request");
  RuntimeCheck(page_size >= 1 && kv_row_stride >= kv_heads * attn::kHeadDim, "unsupported KV layout");
  RuntimeCheck(kv_row_stride % 16 == 0 && kv_rows >= 1, "unsupported KV layout");
  TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(tile_base);
  RuntimeCheck(tile_base.is_contiguous() && tile_base.size(0) >= num_requests, "the tile plan has a row per request");
  RuntimeCheck(tile_base.size(1) * attn::kBlockN >= page_table.size(1) * page_size, "the tile plan is too short");
  RuntimeCheck(splits >= 1 && splits <= attn::kMaxSplits, "unsupported number of splits");
  TensorMatcher({-1, -1}).with_dtype<int32_t>().with_device(device).verify(split_bounds);
  RuntimeCheck(split_bounds.is_contiguous() && split_bounds.size(0) >= num_requests, "a row of bounds per request");
  RuntimeCheck(split_bounds.size(1) == splits + 1, "the split bounds are for another number of splits");
  if (splits > 1) {
    const int64_t slots = num_requests * kv_heads * splits * attn::kBlockM;
    TensorMatcher({-1}).with_dtype<float>().with_device(device).verify(o_partial);
    TensorMatcher({-1}).with_dtype<float>().with_device(device).verify(lse_partial);
    RuntimeCheck(o_partial.size(0) >= slots * attn::kHeadDim && lse_partial.size(0) >= slots, "split scratch is too small");
  }

  attn::Params params;
  params.q = static_cast<const attn::fp8_t*>(q.data_ptr());
  params.k_cache = static_cast<const attn::fp8_t*>(k_cache.data_ptr());
  params.v_cache = static_cast<const attn::fp8_t*>(v_cache.data_ptr());
  params.page_table = static_cast<const int32_t*>(page_table.data_ptr());
  params.seqlens_k = static_cast<const int32_t*>(seqlens_k.data_ptr());
  params.cu_seqlens_q = static_cast<const int32_t*>(cu_seqlens_q.data_ptr());
  params.out = static_cast<attn::bf16_t*>(out.data_ptr());
  params.o_partial = splits > 1 ? static_cast<float*>(o_partial.data_ptr()) : nullptr;
  params.lse_partial = splits > 1 ? static_cast<float*>(lse_partial.data_ptr()) : nullptr;
  params.tile_base = static_cast<const int32_t*>(tile_base.data_ptr());
  params.split_bounds = static_cast<const int32_t*>(split_bounds.data_ptr());
  params.plan_stride = tile_base.size(1);
  // Bulk tensor copies of one key tile of one head: (64 bytes, 1 head, 128 rows) of the cache, 64-byte swizzle.
  auto tile_map = [&](const void* cache) {
    CUtensorMap map;
    uint64_t size[3] = {attn::kHeadDim, static_cast<uint64_t>(kv_heads), static_cast<uint64_t>(kv_rows)};
    uint64_t stride[2] = {attn::kHeadDim, static_cast<uint64_t>(kv_row_stride)};
    uint32_t box[3] = {attn::kHeadDim, 1, attn::kBlockN};
    uint32_t step[3] = {1, 1, 1};
    const CUresult status = CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(
        &map,
        CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT8,
        3,
        const_cast<void*>(cache),
        size,
        stride,
        box,
        step,
        CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B,
        CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    RuntimeCheck(status == CUresult::CUDA_SUCCESS, "cannot describe the KV cache for bulk copies");
    return map;
  };
  params.k_map = tile_map(k_cache.data_ptr());
  params.v_map = tile_map(v_cache.data_ptr());
  params.kv_row_stride = kv_row_stride;
  params.table_stride = page_table.size(1);
  params.q_heads = static_cast<int32_t>(q_heads);
  params.kv_heads = static_cast<int32_t>(kv_heads);
  params.group = static_cast<int32_t>(q_heads / kv_heads);
  params.splits = static_cast<int32_t>(splits);
  params.window_left = static_cast<int32_t>(window_left);
  params.page_size = static_cast<int32_t>(page_size);
  params.scale_log2 = static_cast<float>(softmax_scale) * static_cast<float>(M_LOG2E);

  cudaStream_t stream = LaunchKernel::resolve_device(device.unwrap());
  constexpr std::size_t smem_bytes = sizeof(attn::SharedMemoryPlan);
  static const cudaError_t smem_status = [] {
    const cudaError_t unit = cudaFuncSetAttribute(
        attn::verify_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
    const cudaError_t paged = cudaFuncSetAttribute(
        attn::verify_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
    return unit != cudaSuccess ? unit : paged;
  }();
  RuntimeCheck(smem_status == cudaSuccess, "cannot reserve the kernel's shared memory");
  const dim3 grid(static_cast<unsigned>(splits), static_cast<unsigned>(kv_heads), static_cast<unsigned>(num_requests));
  if (page_size == 1) {
    attn::verify_kernel<true><<<grid, attn::kThreads, smem_bytes, stream>>>(params);
  } else {
    attn::verify_kernel<false><<<grid, attn::kThreads, smem_bytes, stream>>>(params);
  }
  if (splits > 1) {
    static const cudaError_t combine_status = cudaFuncSetAttribute(
        attn::combine_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(attn::combine_smem_bytes(attn::kMaxSplits)));
    RuntimeCheck(combine_status == cudaSuccess, "cannot reserve the combine kernel's shared memory");
    const dim3 combine_grid(attn::kBlockM / attn::kCombineRows, static_cast<unsigned>(kv_heads), static_cast<unsigned>(num_requests));
    attn::combine_kernel<<<combine_grid, attn::kCombineThreads, attn::combine_smem_bytes(static_cast<int>(splits)), stream>>>(
        params);
  }
}

}  // namespace sglang
