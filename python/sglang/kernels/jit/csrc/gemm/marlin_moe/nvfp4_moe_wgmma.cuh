/// \brief Grouped NVFP4 x BF16 MoE GEMM for prefill-size batches on SM90, as moe_wna16_marlin_gemm up to fp32 order.
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/mbarrier.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <cute/arch/mma_sm90_gmma.hpp>
#include <cutlass/arch/reg_reconfig.h>
#include <sgl_kernel/scalar_type.hpp>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/cuda/device_guard.h>

#include "../../elementwise/activation.cuh"
#include "../marlin/dequant.h"
#include "../marlin/marlin_dtypes.cuh"
#include "nvfp4_decode_layout.cuh"
#include <cstdint>
#include <cudaTypedefs.h>
#include <utility>

namespace sglang {

namespace device::nvfp4_moe_wgmma {

using Types = marlin::ScalarType<bf16_t>;
using FragS = Types::FragS;
using ptx::to_shared;
namespace gmma_sm90 = cute::SM90::GMMA;

// Weight columns per job: 16 decode-layout blocks of 16 columns, in four regions of 64.
constexpr int kTileCols = 256;
constexpr int kRegionCols = 64;
// K per pipeline stage: one K group of the decode layout, one 128-byte swizzle row of bf16 activations.
constexpr int kStageK = 64;
constexpr int kK16PerStage = kStageK / 16;
constexpr int kConsumerGroups = 2;
constexpr int kThreads = 128 * (1 + kConsumerGroups);
constexpr int kConsumerThreads = 128 * kConsumerGroups;
// setmaxnreg budget for 384 threads (168 registers each at launch): 40 + 2 * 232 = 3 * 168.
constexpr uint32_t kProducerRegs = 40;
constexpr uint32_t kConsumerRegs = 232;
// Staged output rows are padded by 16 bytes, so the 8 rows of an stmatrix fall in distinct banks.
constexpr int kOutStride = kTileCols + 8;
// 128-route blocks store tiles from producer warps 1-3; 64-route blocks store from the consumers (faster on H200).
constexpr int kStoreThreads = 96;
constexpr int kStoreSyncThreads = kConsumerThreads + kStoreThreads;
constexpr int kStagedBar = 2;
constexpr int kFreeBar = 3;
// Blocks in the job order, 4 bytes of shared memory each; later blocks run in place at full width. Arbitrary.
constexpr int kOrderBlocks = 1024;
// A job order entry: a block index and, above it, the quarters (1-4) its job computes.
constexpr int kQuartersShift = 12;
constexpr int kOrderIndexMask = (1 << kQuartersShift) - 1;
static_assert(kOrderBlocks <= 1 << kQuartersShift, "a job order entry keeps its block index below its quarters");

struct Params {
  CUtensorMap a_map;  // [rows, K] bf16, routes in sorted order; box (kStageK, kBlockM), 128B swizzle
  // [E * W / 16, K / 64, 64] decode-layout views: uint64 codes, e4m3 scales.
  CUtensorMap w_map;
  CUtensorMap s_map;
  bf16_t* c;                   // plain: [num_routes, W]; gate/up: [rows, W / 2]
  const bf16_t* global_scale;  // [E], as nvfp4_marlin_process_global_scale leaves it
  // [>= num_padded] route ids; ids >= num_routes are padding, which moe_align_block_size puts after a block's routes.
  const int32_t* sorted_ids;
  const int32_t* expert_ids;  // [num_padded / kBlockM] local expert per block
  const int32_t* num_padded;  // [1]
  int32_t num_routes;
  // Plain mode with rows_per_owner > 0: route token * top_k + k goes to owner_rows[token / rows_per_owner].
  const int64_t* owner_rows;  // [num_owners] peer-mapped buffer addresses
  int32_t num_owners;
  int32_t rows_per_owner;
  int32_t top_k;
  // Blocks of spare_expert (-1: none) read this one-expert copy, laid out as one expert of w_map / s_map.
  CUtensorMap spare_w_map;
  CUtensorMap spare_s_map;
  const bf16_t* spare_global_scale;  // [1]
  int32_t spare_expert;
};

SGL_DEVICE void tensor_copy_2d_g2s(void* smem, const CUtensorMap* map, int32_t x, int32_t y, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::
          "r"(to_shared(smem)),
      "l"(map),
      "r"(x),
      "r"(y),
      "r"(to_shared(bar))
      : "memory");
}

SGL_DEVICE void tensor_copy_3d_g2s(void* smem, const CUtensorMap* map, int32_t x, int32_t y, int32_t z, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], "
      "[%5];" ::"r"(to_shared(smem)),
      "l"(map),
      "r"(x),
      "r"(y),
      "r"(z),
      "r"(to_shared(bar))
      : "memory");
}

SGL_DEVICE void named_barrier(int id, int threads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
}

// Stores four 8 x 8 bf16 accumulator blocks transposed: lane l gives the address of row l % 8 of block l / 8.
SGL_DEVICE void stmatrix_x4_trans(void* row, const uint32_t (&v)[4]) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(to_shared(row)),
               "r"(v[0]),
               "r"(v[1]),
               "r"(v[2]),
               "r"(v[3])
               : "memory");
}

// Two 8 x 8 bf16 accumulator blocks as stmatrix_x4_trans (lanes 0-15 give the addresses).
SGL_DEVICE void stmatrix_x2_trans(void* row, const uint32_t (&v)[4]) {
  asm volatile(
      "stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" ::"r"(to_shared(row)), "r"(v[0]), "r"(v[1])
      : "memory");
}

// bf16(sum) x global scale as Marlin's epilogue, transposed into tile[route][16 columns]; rows are `stride` apart.
template <int kN>
SGL_DEVICE void stage_out(const float (&sum)[kN / 2], bf16x2_t gs, bf16_t* tile, int stride, int lane) {
  const int m = lane / 8;
#pragma unroll
  for (int i = 0; i < kN / 8; i += 2) {
    uint32_t v[4];
#pragma unroll
    for (int q = 0; q < 2 && i + q < kN / 8; ++q) {
      const float* c4 = &sum[4 * (i + q)];
      const bf16x2_t cols_lo = __hmul2(__floats2bfloat162_rn(c4[0], c4[1]), gs);
      const bf16x2_t cols_hi = __hmul2(__floats2bfloat162_rn(c4[2], c4[3]), gs);
      v[2 * q] = reinterpret_cast<const uint32_t&>(cols_lo);
      v[2 * q + 1] = reinterpret_cast<const uint32_t&>(cols_hi);
    }
    // Block m is route octet i + m / 2 at columns 8 (m % 2).
    bf16_t* row = tile + (8 * (i + m / 2) + lane % 8) * stride + 8 * (m % 2);
    if (i + 1 < kN / 8) {
      stmatrix_x4_trans(row, v);
    } else {
      stmatrix_x2_trans(row, v);
    }
  }
}

// res = silu_and_mul(gate, up), 8 bf16 each.
SGL_DEVICE void silu_and_mul_x8(const int4& gate_v, const int4& up_v, int4& res_v) {
  const bf16_t* gate = reinterpret_cast<const bf16_t*>(&gate_v);
  const bf16_t* up = reinterpret_cast<const bf16_t*>(&up_v);
  bf16_t* res = reinterpret_cast<bf16_t*>(&res_v);
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    res[e] = __float2bfloat16_rn(
        apply_activation_f32<ActivationKind::kSiLU>(__bfloat162float(gate[e])) * __bfloat162float(up[e]));
  }
}

template <int kN>
struct Gmma;
#define SGL_GMMA_OP(N, F) gmma_sm90::MMA_64x##N##x16_F32BF16BF16_##F<gmma_sm90::Major::K, gmma_sm90::Major::K>
#define SGL_GMMA(N)                  \
  template <>                        \
  struct Gmma<N> {                   \
    using Op = SGL_GMMA_OP(N, RS);   \
    using OpSs = SGL_GMMA_OP(N, SS); \
  }
SGL_GMMA(8);
SGL_GMMA(16);
SGL_GMMA(32);
SGL_GMMA(64);
SGL_GMMA(96);
SGL_GMMA(128);
#undef SGL_GMMA
#undef SGL_GMMA_OP

template <int kN, size_t... I>
SGL_DEVICE void gmma_impl(
    const uint32_t (&a)[4], uint64_t desc, float (&acc)[kN / 2], gmma_sm90::ScaleOut scale, std::index_sequence<I...>) {
  Gmma<kN>::Op::fma(a[0], a[1], a[2], a[3], desc, acc[I]..., scale);
}

template <int kN, size_t... I>
SGL_DEVICE void
gmma_impl(uint64_t a_desc, uint64_t desc, float (&acc)[kN / 2], gmma_sm90::ScaleOut scale, std::index_sequence<I...>) {
  Gmma<kN>::OpSs::fma(a_desc, desc, acc[I]..., scale);
}

// acc[64 x kN] (+)= a[64 x 16] * b[16 x kN]: a from this warpgroup's registers or at a descriptor, b at `desc`.
template <int kN, typename A>
SGL_DEVICE void gmma(const A& a, uint64_t desc, float (&acc)[kN / 2], bool accumulate) {
  const auto scale = accumulate ? gmma_sm90::ScaleOut::One : gmma_sm90::ScaleOut::Zero;
  gmma_impl<kN>(a, desc, acc, scale, std::make_index_sequence<kN / 2>{});
}

template <int kAccN>
SGL_DEVICE void fence_accumulators(float (&acc)[2][kAccN]) {
#pragma unroll
  for (int j = 0; j < 2; ++j)
#pragma unroll
    for (int i = 0; i < kAccN; ++i)
      cute::warpgroup_fence_operand(acc[j][i]);
}

SGL_DEVICE void named_barrier_arrive(int id, int threads) {
  asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(threads) : "memory");
}

// wgmma descriptor of a K-major, 128B-swizzled bf16 TMA tile; the tile base must be 1024-byte aligned.
SGL_DEVICE uint64_t smem_desc_k_sw128(const void* tile) {
  const uint64_t addr = to_shared(tile);
  return ((addr & 0x3FFFF) >> 4) | (uint64_t(1) << 16) | (uint64_t(1024 >> 4) << 32) | (uint64_t(1) << 62);
}

template <int kWCols, int kK, int kBlockM, int kStages, bool kGateUp, bool kBf16>
struct Config {
  static_assert(kBlockM == 64 || kBlockM == 128, "routes per block are a full job's wgmma N: 64 or 128");
  static_assert(kWCols % kTileCols == 0 && kK % kStageK == 0);
  static constexpr int kNumTiles = kWCols / kTileCols;
  static constexpr int kStagesPerJob = kK / kStageK;
  // Weight columns per TMA box: the whole tile, or the gate half and the up half separately.
  static constexpr int kBoxCols = kGateUp ? kTileCols / 2 : kTileCols;
  static constexpr uint32_t kABytes = kBlockM * kStageK * 2;
  static constexpr uint32_t kWBytes = kBf16 ? kTileCols * kStageK * 2 : kK16PerStage * kTileCols * 8;
  static constexpr uint32_t kSBytes = kBf16 ? 0 : kK16PerStage * kTileCols;
  static constexpr uint32_t kStageBytes = kABytes + kWBytes + kSBytes;
  static_assert(kStageBytes % 1024 == 0, "every stage's activation tile must stay 1024-byte aligned");
  static constexpr uint32_t kOutBytes = kBlockM * kOutStride * 2;
  static constexpr bool kStoreWarps = kBlockM == 128;
  static constexpr uint32_t kBarBytes = 1024;
  // 1024 bytes of slack to align the stages, which the runtime does not guarantee for dynamic shared memory.
  static constexpr uint32_t kSmemBytes = 1024 + kBarBytes + kStages * kStageBytes + kOutBytes + 4 * kOrderBlocks;
};

// The A fragments of one stage for blocks j = 2g, 2g + 1 of this warp's region,
// dequantized and scaled bitwise as Marlin does; gate/up stages hold 8 gate blocks, then 8 up blocks.
SGL_DEVICE void load_weights_decode_layout(
    const uint8_t* w_tile, const uint8_t* s_tile, int r, int g, int lane, uint32_t (&a)[kK16PerStage][2][4]) {
#pragma unroll
  for (int jj = 0; jj < 2; ++jj) {
    const int block = 4 * r + 2 * g + jj;
    const uint4 q = *reinterpret_cast<const uint4*>(w_tile + (block * 32 + lane) * 16);
    const uint2 sq = *reinterpret_cast<const uint2*>(s_tile + block * 64 + (lane / 4) * 8);
    FragS frag_s[4];
    marlin::dequant_fp8_scales<bf16x2_t, host::kFE4M3fn.id()>(int(sq.x), reinterpret_cast<bf16x2_t*>(&frag_s[0]));
    marlin::dequant_fp8_scales<bf16x2_t, host::kFE4M3fn.id()>(int(sq.y), reinterpret_cast<bf16x2_t*>(&frag_s[2]));
    const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int kk = 0; kk < kK16PerStage; ++kk) {
      uint32_t w[4];
      nvfp4_decode_layout::dequant_dq6(qw[kk], 8u, w);
      const bf16x2_t s = reinterpret_cast<const bf16x2_t&>(frag_s[kk]);
      const bf16x2_t s0 = __bfloat162bfloat162(s.x);
      const bf16x2_t s1 = __bfloat162bfloat162(s.y);
      bf16x2_t* wv = reinterpret_cast<bf16x2_t*>(w);
      wv[0] = __hmul2(wv[0], s0);
      wv[1] = __hmul2(wv[1], s1);
      wv[2] = __hmul2(wv[2], s0);
      wv[3] = __hmul2(wv[3], s1);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        a[kk][jj][i] = w[i];
    }
  }
}

// Writes the first `rows` routes of a staged tile: gate/up mode as silu_and_mul in sorted route order,
// plain mode to route or owner rows.
template <int kWCols, int kBlockM, bool kGateUp>
SGL_DEVICE void store_tile(const Params& p, const bf16_t* out, int blk, int tile, int rows, int tid, int threads) {
  if constexpr (kGateUp) {
    // Gate columns 0-127, up columns 128-255.
    constexpr int kOutCols = kTileCols / 2;
    constexpr int kChunks = kOutCols / 8;
    for (int i = tid; i < rows * kChunks; i += threads) {
      const int t = i / kChunks;
      const int ch = i - t * kChunks;
      const int4 gate_v = *reinterpret_cast<const int4*>(out + t * kOutStride + ch * 8);
      const int4 up_v = *reinterpret_cast<const int4*>(out + t * kOutStride + kOutCols + ch * 8);
      int4 res_v;
      silu_and_mul_x8(gate_v, up_v, res_v);
      *reinterpret_cast<int4*>(p.c + int64_t(blk * kBlockM + t) * (kWCols / 2) + tile * kOutCols + ch * 8) = res_v;
    }
  } else {
    constexpr int kChunks = kTileCols / 8;
    // floor(route / top_k / rows_per_owner) as one division.
    const int routes_per_owner = p.rows_per_owner * p.top_k;
    const bool to_owners = routes_per_owner > 0;
    for (int i = tid; i < rows * kChunks; i += threads) {
      const int t = i / kChunks;
      const int ch = i - t * kChunks;
      const int route = p.sorted_ids[blk * kBlockM + t];
      if (route >= p.num_routes) continue;
      const int4 v = *reinterpret_cast<const int4*>(out + t * kOutStride + ch * 8);
      if (to_owners) {
        const int owner = route / routes_per_owner;
        if (owner >= p.num_owners) continue;
        bf16_t* row =
            reinterpret_cast<bf16_t*>(p.owner_rows[owner]) + int64_t(route - owner * routes_per_owner) * kWCols;
        *reinterpret_cast<int4*>(row + tile * kTileCols + ch * 8) = v;
      } else {
        *reinterpret_cast<int4*>(p.c + int64_t(route) * kWCols + tile * kTileCols + ch * 8) = v;
      }
    }
  }
}

template <int kWCols, int kK, int kBlockM, int kStages, bool kGateUp, bool kBf16>
__global__ __launch_bounds__(kThreads, 1) void nvfp4_moe_wgmma_kernel(const __grid_constant__ Params p) {
  static_assert((kK / kStageK) % 2 == 0, "the consumer loop alternates two A buffers over a job's stages");
  static_assert(kStages > 2, "the producer must be able to fill a stage while the consumers hold two");
  using Cfg = Config<kWCols, kK, kBlockM, kStages, kGateUp, kBf16>;
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - (to_shared(smem_raw) & 1023)) & 1023);
  uint64_t* full = reinterpret_cast<uint64_t*>(smem);
  uint64_t* empty = full + kStages;
  uint8_t* stages = smem + Cfg::kBarBytes;
  bf16_t* out = reinterpret_cast<bf16_t*>(stages + kStages * Cfg::kStageBytes);
  uint16_t* order = reinterpret_cast<uint16_t*>(out + kBlockM * kOutStride);

  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  if (threadIdx.x == 0) {
    for (int i = 0; i < kStages; ++i) {
      ptx::mbar_init(&full[i], 1);
      ptx::mbar_init(&empty[i], kConsumerThreads / 32);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  const int num_blocks = p.num_padded[0] / kBlockM;
  const int num_jobs = num_blocks * Cfg::kNumTiles;
  auto quarters_of = [&](int blk) {
    const int32_t* ids = p.sorted_ids + blk * kBlockM;
    const int quarters = 1 + (ids[kBlockM / 4] < p.num_routes) + (ids[kBlockM / 2] < p.num_routes) +
                         (ids[3 * kBlockM / 4] < p.num_routes);
    // N = 48 is among cute's extended shapes only.
    return quarters == 3 && kBlockM == 64 ? 4 : quarters;
  };
  // order[i] is the i-th block to run, with its quarters: widest jobs first,
  // so that every CTA ends on its share of the cheaper jobs.
  const int num_ordered = min(num_blocks, kOrderBlocks);
  if (!kBf16 && warp == 0) {
    // A counting sort by width; the consumers wait for it.
    uint16_t* ranks = order + kOrderBlocks;
    int count[5] = {};
    for (int base = 0; base < num_ordered; base += 32) {
      const int blk = base + lane;
      int quarters = 0;
      if (blk < num_ordered) quarters = quarters_of(blk);
      const uint32_t lower_lanes = (1u << lane) - 1;
      int rank = 0;
#pragma unroll
      for (int q = 1; q <= 4; ++q) {
        const uint32_t lanes = __ballot_sync(0xffffffff, quarters == q);
        if (quarters == q) rank = count[q] + __popc(lanes & lower_lanes);
        count[q] += __popc(lanes);
      }
      if (quarters) ranks[blk] = rank | quarters << kQuartersShift;
    }
    for (int blk = lane; blk < num_ordered; blk += 32) {
      const int quarters = ranks[blk] >> kQuartersShift;
      int first = 0;
#pragma unroll
      for (int q = 4; q > quarters; --q)
        first += count[q];
      order[first + (ranks[blk] & kOrderIndexMask)] = blk | quarters << kQuartersShift;
    }
  }
  __syncthreads();

  // Job order: NVFP4 keeps a route block's column tiles adjacent, so concurrent CTAs share its rows through L2.
  // Rows of gridDim.x jobs alternate direction; at a plain stride CTA 0 would take the widest job of every sorted row.
  auto job_at = [&](int row) {
    return row * int(gridDim.x) + (row & 1 ? int(gridDim.x) - 1 - int(blockIdx.x) : int(blockIdx.x));
  };
  auto job_coords = [&](int job, int& blk, int& tile, int& rows) {
    blk = job / Cfg::kNumTiles;
    tile = job - blk * Cfg::kNumTiles;
    rows = kBlockM;
    if (blk < num_ordered) {
      if constexpr (kBf16) {
        // An expert's jobs run tile-major over its blocks, which then take a weight tile from L2 together.
        const int expert = p.expert_ids[blk];
        int first = blk, end = blk + 1;
        while (first > 0 && p.expert_ids[first - 1] == expert)
          --first;
        while (end < num_ordered && p.expert_ids[end] == expert)
          ++end;
        tile = (job - first * Cfg::kNumTiles) / (end - first);
        blk = first + (job - first * Cfg::kNumTiles) % (end - first);
        rows = quarters_of(blk) * (kBlockM / 4);
      } else {
        rows = (order[blk] >> kQuartersShift) * (kBlockM / 4);
        blk = order[blk] & kOrderIndexMask;
      }
    }
  };

  if (warp < 4) {
    cutlass::arch::warpgroup_reg_dealloc<kProducerRegs>();
    if constexpr (Cfg::kStoreWarps) {
      if (warp != 0) {
        named_barrier_arrive(kFreeBar, kStoreSyncThreads);
        for (int row = 0, job; (job = job_at(row)) < num_jobs; ++row) {
          int blk, tile, rows;
          job_coords(job, blk, tile, rows);
          if (p.expert_ids[blk] < 0) continue;
          named_barrier(kStagedBar, kStoreSyncThreads);
          store_tile<kWCols, kBlockM, kGateUp>(p, out, blk, tile, rows, threadIdx.x - 32, kStoreThreads);
          named_barrier_arrive(kFreeBar, kStoreSyncThreads);
        }
        // The owners read the pushed rows after a cross-GPU barrier that follows this kernel.
        if (p.rows_per_owner > 0) __threadfence_system();
        return;
      }
    }
    if (warp != 0 || lane != 0) return;
    int slot = 0;
    uint32_t phase = 0;
    for (int row = 0, job; (job = job_at(row)) < num_jobs; ++row) {
      int blk, tile, rows;
      job_coords(job, blk, tile, rows);
      const int expert = p.expert_ids[blk];
      if (expert < 0) continue;
      const bool spare = expert == p.spare_expert;
      const CUtensorMap* w_map = spare ? &p.spare_w_map : &p.w_map;
      const CUtensorMap* s_map = spare ? &p.spare_s_map : &p.s_map;
      const int slot_expert = spare ? 0 : expert;
      for (int st = 0; st < Cfg::kStagesPerJob; ++st) {
        ptx::mbar_wait_parity(&empty[slot], phase ^ 1);
        uint64_t* bar = &full[slot];
        uint8_t* a_dst = stages + slot * Cfg::kStageBytes;
        uint8_t* w_dst = a_dst + Cfg::kABytes;
        uint8_t* s_dst = w_dst + Cfg::kWBytes;
        ptx::mbar_arrive_expect_tx(bar, Cfg::kStageBytes);
        tensor_copy_2d_g2s(a_dst, &p.a_map, st * kStageK, blk * kBlockM, bar);
        // Boxes of whole 16-column blocks at K group st: the tile's blocks, or its gate and its up blocks.
        // A BF16 weight map counts single columns.
        constexpr int kBlocks = kWCols / (kBf16 ? 1 : 16);
        constexpr int kBoxBlocks = Cfg::kBoxCols / (kBf16 ? 1 : 16);
        const int block0 = slot_expert * kBlocks + tile * kBoxBlocks;
        tensor_copy_3d_g2s(w_dst, w_map, 0, st, block0, bar);
        if constexpr (!kBf16) tensor_copy_3d_g2s(s_dst, s_map, 0, st, block0, bar);
        if constexpr (kGateUp) {
          tensor_copy_3d_g2s(w_dst + Cfg::kWBytes / 2, w_map, 0, st, block0 + kBlocks / 2, bar);
          if constexpr (!kBf16) tensor_copy_3d_g2s(s_dst + Cfg::kSBytes / 2, s_map, 0, st, block0 + kBlocks / 2, bar);
        }
        if (++slot == kStages) {
          slot = 0;
          phase ^= 1;
        }
      }
    }
    return;
  }

  cutlass::arch::warpgroup_reg_alloc<kConsumerRegs>();
  const int g = warp / 4 - 1;
  const int r = warp % 4;
  const int ctid = threadIdx.x - 128;
  int slot = 0;
  uint32_t phase = 0;
  // One job with wgmmas over the first kN routes of its block. Instantiated per width:
  // ptxas serializes wgmmas whose width is picked at run time, per wgmma or per stage (C7519, C7512).
  auto run_job = [&]<int kN>(Gmma<kN>, int blk, int tile, int expert) {
    float acc[2][kN / 2];

    // A is double-buffered: stage s + 1 decodes while stage s's wgmmas run, in the same wgmma order.
    uint32_t a[2][kK16PerStage][2][4];
    int stage_slot[2];
    auto decode = [&](int buf) {
      const uint8_t* w_tile = stages + slot * Cfg::kStageBytes + Cfg::kABytes;
      const uint8_t* s_tile = w_tile + Cfg::kWBytes;
      ptx::mbar_wait_parity(&full[slot], phase);
      if constexpr (!kBf16) load_weights_decode_layout(w_tile, s_tile, r, g, lane, a[buf]);
      stage_slot[buf] = slot;
      if (++slot == kStages) {
        slot = 0;
        phase ^= 1;
      }
    };
    auto issue = [&](int buf, bool first) {
      fence_accumulators(acc);
      cute::warpgroup_arrive();
      const uint8_t* a_tile = stages + stage_slot[buf] * Cfg::kStageBytes;
#pragma unroll
      for (int kk = 0; kk < kK16PerStage; ++kk) {
        // Advancing the start address by 32 bytes selects the next 16 K columns of each swizzled 128-byte row.
        const uint64_t desc = smem_desc_k_sw128(a_tile) + (kk * 32 >> 4);
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          if constexpr (kBf16) {
            // Columns 64 (2 g + jj) onward of the stage's weight tile, one swizzled 128-byte row each.
            const uint8_t* w_rows = a_tile + Cfg::kABytes + 64 * (2 * g + jj) * (kStageK * 2);
            gmma<kN>(smem_desc_k_sw128(w_rows) + (kk * 32 >> 4), desc, acc[jj], !first || kk > 0);
          } else {
            gmma<kN>(a[buf][kk][jj], desc, acc[jj], !first || kk > 0);
          }
        }
      }
      cute::warpgroup_commit_batch();
    };
    auto release = [&](int buf) {
      __syncwarp();
      if (lane == 0) ptx::mbar_arrive(&empty[stage_slot[buf]]);
    };
    // Retires every group but the newest; `buf` is the retired group's buffer.
    auto retire_older = [&](int buf) {
      cute::warpgroup_wait<1>();
      fence_accumulators(acc);
      release(buf);
    };
    decode(0);
    issue(0, true);
    decode(1);
    issue(1, false);
    retire_older(0);
    for (int st = 2; st < Cfg::kStagesPerJob; st += 2) {
      decode(0);
      issue(0, false);
      retire_older(1);
      decode(1);
      issue(1, false);
      retire_older(0);
    }
    cute::warpgroup_wait<0>();
    fence_accumulators(acc);
    release(1);

    if constexpr (Cfg::kStoreWarps) named_barrier(kFreeBar, kStoreSyncThreads);
    // BF16 weights have no scale: the product with 1 is exact.
    bf16_t scale = __float2bfloat16(1.0f);
    if constexpr (!kBf16) scale = expert == p.spare_expert ? p.spare_global_scale[0] : p.global_scale[expert];
    const bf16x2_t gs = __bfloat162bfloat162(scale);
#pragma unroll
    for (int jj = 0; jj < 2; ++jj) {
      const int col0 = kBf16 ? 64 * (2 * g + jj) + 16 * r : r * kRegionCols + 16 * (2 * g + jj);
      stage_out<kN>(acc[jj], gs, out + col0, kOutStride, lane);
    }
    if constexpr (Cfg::kStoreWarps) {
      named_barrier_arrive(kStagedBar, kStoreSyncThreads);
    } else {
      named_barrier(1, kConsumerThreads);
      store_tile<kWCols, kBlockM, kGateUp>(p, out, blk, tile, kN, ctid, kConsumerThreads);
      named_barrier(1, kConsumerThreads);
    }
  };
  // A loop per width: one loop with a branch per width costs gate-up 0.5% (ptxas). The for is for unsorted orders.
  int row = 0, blk, tile, rows;
  auto next_job = [&] {
    const int job = job_at(row++);
    rows = 0;
    if (job < num_jobs) job_coords(job, blk, tile, rows);
  };
  auto run_width = [&]<int kN>(Gmma<kN> width) {
    for (; rows == kN; next_job()) {
      const int expert = p.expert_ids[blk];
      if (expert >= 0) run_job(width, blk, tile, expert);
    }
  };
  for (next_job(); rows;) {
    // Measured order: half-width jobs 4% faster (H200).
    if constexpr (kBlockM == 64) run_width(Gmma<kBlockM / 4>{});
    run_width(Gmma<kBlockM>{});
    if constexpr (kBlockM == 128) run_width(Gmma<3 * kBlockM / 4>{});
    run_width(Gmma<kBlockM / 2>{});
    if constexpr (kBlockM == 128) run_width(Gmma<kBlockM / 4>{});
  }
  // Pairs the store warps' arrive after the last tile.
  if constexpr (Cfg::kStoreWarps) named_barrier(kFreeBar, kStoreSyncThreads);
  // The owners read the pushed rows after a cross-GPU barrier that follows this kernel.
  if (p.rows_per_owner > 0) __threadfence_system();
}

// a_sorted[p] = a[sorted_ids[p] / a_row_div] for every p < num_padded (zero for padding), one warp per row.
// Only the rows of a whose index is inside [a_lo, a_hi) (`inside`) or outside it: two launches cover a in two parts.
template <int kK>
__global__ void gather_rows_kernel(
    const bf16_t* a,
    bf16_t* a_sorted,
    const int32_t* sorted_ids,
    const int32_t* num_padded,
    int32_t num_routes,
    int32_t a_row_div,
    int32_t a_lo,
    int32_t a_hi,
    bool inside) {
  constexpr int kChunks = kK / 8;
  const int warps = gridDim.x * blockDim.x / 32;
  const int rows = num_padded[0];
  for (int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32; row < rows; row += warps) {
    const int route = sorted_ids[row];
    const int a_row = route / a_row_div;
    if (route < num_routes && (a_row >= a_lo && a_row < a_hi) != inside) continue;
    int4* dst = reinterpret_cast<int4*>(a_sorted + int64_t(row) * kK);
    const int4* src = reinterpret_cast<const int4*>(a + int64_t(a_row) * kK);
    for (int ch = threadIdx.x % 32; ch < kChunks; ch += 32) {
      dst[ch] = route < num_routes ? src[ch] : make_int4(0, 0, 0, 0);
    }
  }
}

}  // namespace device::nvfp4_moe_wgmma

namespace host::nvfp4_wgmma {

inline auto encode_tiled_fn() -> PFN_cuTensorMapEncodeTiled_v12000 {
  static const auto fn = [] {
    void* sym = nullptr;
    cudaDriverEntryPointQueryResult status;
    RuntimeDeviceCheck(
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
    RuntimeCheck(status == cudaDriverEntryPointSuccess && sym != nullptr, "cuTensorMapEncodeTiled unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
  }();
  return fn;
}

// 3D [outer][middle][inner] view, contiguous inner rows of `inner` elements; box (inner, box_middle, box_outer).
inline CUtensorMap encode_3d(
    const void* base,
    CUtensorMapDataType type,
    int64_t outer,
    int64_t middle,
    int64_t inner,
    int64_t elem_bytes,
    uint32_t box_outer,
    CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_NONE,
    uint32_t box_middle = 1) {
  CUtensorMap map{};
  const cuuint64_t gdim[3] = {
      static_cast<cuuint64_t>(inner), static_cast<cuuint64_t>(middle), static_cast<cuuint64_t>(outer)};
  const cuuint64_t gstride[2] = {
      static_cast<cuuint64_t>(inner * elem_bytes), static_cast<cuuint64_t>(middle * inner * elem_bytes)};
  const cuuint32_t box[3] = {static_cast<cuuint32_t>(inner), box_middle, box_outer};
  const cuuint32_t estride[3] = {1, 1, 1};
  const CUresult res = encode_tiled_fn()(
      &map,
      type,
      3,
      const_cast<void*>(base),
      gdim,
      gstride,
      box,
      estride,
      CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  RuntimeCheck(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(res));
  return map;
}

}  // namespace host::nvfp4_wgmma

template <int kWCols, int kK, int kBlockM, int kStages, bool kGateUp, bool kBf16>
struct Nvfp4MoeWgmma {
  using Cfg = device::nvfp4_moe_wgmma::Config<kWCols, kK, kBlockM, kStages, kGateUp, kBf16>;
  static constexpr auto kernel =
      device::nvfp4_moe_wgmma::nvfp4_moe_wgmma_kernel<kWCols, kK, kBlockM, kStages, kGateUp, kBf16>;

  // 2D [rows][cols] view with a (box_cols, box_rows) box.
  static CUtensorMap encode_2d(
      const void* base,
      CUtensorMapDataType type,
      int64_t rows,
      int64_t cols,
      int64_t row_bytes,
      uint32_t box_cols,
      uint32_t box_rows,
      CUtensorMapSwizzle swizzle) {
    CUtensorMap map{};
    const cuuint64_t gdim[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
    const cuuint64_t gstride[1] = {static_cast<cuuint64_t>(row_bytes)};
    const cuuint32_t box[2] = {box_cols, box_rows};
    const cuuint32_t estride[2] = {1, 1};
    const CUresult res = host::nvfp4_wgmma::encode_tiled_fn()(
        &map,
        type,
        2,
        const_cast<void*>(base),
        gdim,
        gstride,
        box,
        estride,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    host::RuntimeCheck(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(res));
    return map;
  }

  /// \brief Raises the kernel's shared-memory limit, once per device.
  static void configure(int device_id) {
    using namespace host;
    static runtime::DeviceCacheMap<bool, false> configured;
    configured.get_cached(device_id, /*use_cache=*/true, [](int32_t device_id) {
      tvm::ffi::CUDADeviceGuard guard(device_id);
      RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg::kSmemBytes));
      return true;
    });
  }

  /// \brief Sorted activation rows for the expert GEMMs, as gather_rows_kernel (a_row_div = top_k).
  static void gather(
      tvm::ffi::TensorView a,
      tvm::ffi::TensorView a_sorted,
      tvm::ffi::TensorView sorted_ids,
      tvm::ffi::TensorView num_padded,
      int64_t num_routes,
      int64_t a_row_div,
      int64_t num_ctas,
      int64_t a_lo,
      int64_t a_hi,
      int64_t inside) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({-1, kK}).with_dtype<bf16_t>().with_device(device).verify(a);
    TensorMatcher({-1, kK}).with_dtype<bf16_t>().with_device(device).verify(a_sorted);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(sorted_ids);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(num_padded);
    LaunchKernel(static_cast<unsigned>(num_ctas), 256, device.unwrap())(
        device::nvfp4_moe_wgmma::gather_rows_kernel<kK>,
        static_cast<const bf16_t*>(a.data_ptr()),
        static_cast<bf16_t*>(a_sorted.data_ptr()),
        static_cast<const int32_t*>(sorted_ids.data_ptr()),
        static_cast<const int32_t*>(num_padded.data_ptr()),
        static_cast<int32_t>(num_routes),
        static_cast<int32_t>(a_row_div),
        static_cast<int32_t>(a_lo),
        static_cast<int32_t>(a_hi),
        inside != 0);
  }

  static void verify_weights(
      tvm::ffi::TensorView w,
      tvm::ffi::TensorView s,
      tvm::ffi::TensorView global_scale,
      host::SymbolicSize& experts,
      host::SymbolicDevice& device) {
    using namespace host;
    if constexpr (kBf16) {
      TensorMatcher({experts, kWCols, kK}).with_dtype<bf16_t>().with_device(device).verify(w);
      return;
    }
    TensorMatcher({experts, kWCols / 16, kK / 64, 32, 4}).with_dtype<int32_t>().with_device(device).verify(w);
    TensorMatcher({experts, kWCols / 16, kK / 64, 8, 8}).with_device(device).verify(s);
    TensorMatcher({experts}).with_dtype<bf16_t>().with_device(device).verify(global_scale);
  }

  static void encode_weights(
      tvm::ffi::TensorView w, tvm::ffi::TensorView s, int64_t experts, CUtensorMap& w_map, CUtensorMap& s_map) {
    using host::nvfp4_wgmma::encode_3d;
    if constexpr (kBf16) {
      // The weight as [E * W columns][K / 64 groups][64]: a box is one group of kBoxCols columns, swizzled.
      const auto type = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
      s_map = w_map =
          encode_3d(w.data_ptr(), type, experts * kWCols, kK / 64, 64, 2, Cfg::kBoxCols, CU_TENSOR_MAP_SWIZZLE_128B);
      return;
    }
    // [blocks][K / 64 groups][64] views: a box is one group of kBoxCols / 16 consecutive blocks.
    const int64_t blocks = experts * (kWCols / 16);
    w_map = encode_3d(w.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT64, blocks, kK / 64, 64, 8, Cfg::kBoxCols / 16);
    s_map = encode_3d(s.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, blocks, kK / 64, 64, 1, Cfg::kBoxCols / 16);
  }

  /// \brief One expert GEMM over routes sorted by expert (gate/up with SiLU, or plain).
  static void
  run(tvm::ffi::TensorView a_sorted,
      tvm::ffi::TensorView c,
      tvm::ffi::TensorView w,
      tvm::ffi::TensorView s,
      tvm::ffi::TensorView global_scale,
      tvm::ffi::TensorView sorted_ids,
      tvm::ffi::TensorView expert_ids,
      tvm::ffi::TensorView num_padded,
      int64_t num_routes,
      int64_t num_ctas,
      tvm::ffi::TensorView owner_rows,
      int64_t rows_per_owner,
      int64_t top_k,
      tvm::ffi::TensorView spare_w,
      tvm::ffi::TensorView spare_s,
      tvm::ffi::TensorView spare_global_scale,
      int64_t spare_expert) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto rows = SymbolicSize{"sorted_rows"};
    auto experts = SymbolicSize{"experts"};
    TensorMatcher({rows, kK}).with_dtype<bf16_t>().with_device(device).verify(a_sorted);
    if constexpr (kGateUp) {
      TensorMatcher({rows, kWCols / 2}).with_dtype<bf16_t>().with_device(device).verify(c);
    } else {
      TensorMatcher({-1, kWCols}).with_dtype<bf16_t>().with_device(device).verify(c);
    }
    auto spare_experts = SymbolicSize{"spare_experts"};
    verify_weights(w, s, global_scale, experts, device);
    verify_weights(spare_w, spare_s, spare_global_scale, spare_experts, device);
    RuntimeCheck(spare_expert < 0 || spare_experts.unwrap() == 1, "the spare tensors hold one expert");
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(sorted_ids);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(num_padded);
    RuntimeCheck(sorted_ids.size(0) <= rows.unwrap(), "sorted rows must cover every padded route");
    RuntimeCheck(num_ctas >= 1, "num_ctas must be positive");
    TensorMatcher({-1}).with_dtype<int64_t>().with_device(device).verify(owner_rows);
    RuntimeCheck(rows_per_owner == 0 || (!kGateUp && top_k > 0), "owner rows apply to the plain GEMM only");
    if (rows_per_owner > 0) {
      RuntimeCheck(c.size(0) >= rows_per_owner * top_k, "the receive buffer must hold rows_per_owner * top_k rows");
      RuntimeCheck(
          num_routes <= owner_rows.size(0) * rows_per_owner * top_k, "routes past the last owner's rows have no owner");
    }

    configure(device.unwrap().device_id);

    CUtensorMap w_map, s_map, spare_w_map, spare_s_map;
    encode_weights(w, s, experts.unwrap(), w_map, s_map);
    if (spare_expert >= 0) {
      encode_weights(spare_w, spare_s, 1, spare_w_map, spare_s_map);
    } else {
      spare_w_map = w_map;
      spare_s_map = s_map;
    }
    const auto params = device::nvfp4_moe_wgmma::Params{
        .a_map = encode_2d(
            a_sorted.data_ptr(),
            CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
            rows.unwrap(),
            kK,
            int64_t(kK) * 2,
            device::nvfp4_moe_wgmma::kStageK,
            kBlockM,
            CU_TENSOR_MAP_SWIZZLE_128B),
        .w_map = w_map,
        .s_map = s_map,
        .c = static_cast<bf16_t*>(c.data_ptr()),
        .global_scale = static_cast<const bf16_t*>(global_scale.data_ptr()),
        .sorted_ids = static_cast<const int32_t*>(sorted_ids.data_ptr()),
        .expert_ids = static_cast<const int32_t*>(expert_ids.data_ptr()),
        .num_padded = static_cast<const int32_t*>(num_padded.data_ptr()),
        .num_routes = static_cast<int32_t>(num_routes),
        .owner_rows = static_cast<const int64_t*>(owner_rows.data_ptr()),
        .num_owners = static_cast<int32_t>(owner_rows.size(0)),
        .rows_per_owner = static_cast<int32_t>(rows_per_owner),
        .top_k = static_cast<int32_t>(top_k),
        .spare_w_map = spare_w_map,
        .spare_s_map = spare_s_map,
        .spare_global_scale = static_cast<const bf16_t*>(spare_global_scale.data_ptr()),
        .spare_expert = static_cast<int32_t>(spare_expert),
    };
    LaunchKernel(static_cast<unsigned>(num_ctas), device::nvfp4_moe_wgmma::kThreads, device.unwrap(), Cfg::kSmemBytes)(
        kernel, params);
  }
};

}  // namespace sglang
