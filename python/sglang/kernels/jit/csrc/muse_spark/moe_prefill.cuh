#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/tensor_map.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/container/tuple.h>
#include "moe_fused_common.cuh"
#include <cuda.h>
#define PF_ACC4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])
#define PF_ACC16(i) PF_ACC4(i), PF_ACC4(i + 4), PF_ACC4(i + 8), PF_ACC4(i + 12)
#define PF_ACC32(i) PF_ACC16(i), PF_ACC16(i + 16)
#define PF_ACC64 PF_ACC32(0), PF_ACC32(32)
#define PF_D_0_15 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
#define PF_D_16_31 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
#define PF_D_32_47 "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47"
#define PF_D_48_63 "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
#define PF_D_64_79 "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79"
#define PF_D_80_95 "%80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95"
#define PF_D_96_111 "%96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111"
#define PF_D_112_127 \
 "%112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, " \
 "%124, %125, %126, %127"
#define PF_D_0_31 PF_D_0_15 ", " PF_D_16_31
#define PF_D_0_63 PF_D_0_31 ", " PF_D_32_47 ", " PF_D_48_63
#define PF_WGMMA_SPEC(N, P, A0, A1, A2, A3, D, D_STR, ...) \
 template <> \
 __device__ __forceinline__ void wgmma_rs<N>(Acc & d, const uint32_t(&a)[4], uint64_t desc) { \
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %" #P \
         ", 0;\nwgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" D_STR "}, {%" #A0 \
         ", %" #A1 ", %" #A2 ", %" #A3 "}, %" #D ", p, 1, 1, 0;\n}\n" \
         : __VA_ARGS__ \
         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1)); \
 }
namespace {
namespace muse_moe_prefill {
using namespace muse_moe;
constexpr int KBLOCKS = HD / 64;
constexpr int TILE_COLS = 128;
constexpr int TILE_STRIPS = TILE_COLS / 16;
constexpr int CODE_CHUNK = STRIP_CODES / 4;
constexpr int GATE_UP_COL_TILES_LOG2 = 6;
constexpr int DOWN_COL_TILES_LOG2 = 5;
static_assert(
  (1 << GATE_UP_COL_TILES_LOG2) * TILE_COLS == 2 * HD && (1 << DOWN_COL_TILES_LOG2) * TILE_COLS == HD,
  "column tiles cover gate/up and down rows");
constexpr int MAX_TILE_ROWS = MUSE_PREFILL_TILE_ROWS;
constexpr int ACT_ROW_BYTES = HD * 2;
constexpr int ACC_FLOATS = 128;
using Acc = float[ACC_FLOATS];
constexpr int SLOT_BYTES = 43008;
constexpr int SLOTS = 4;
constexpr int FULL_BARS = 0;
constexpr int EMPTY_BARS = 8 * SLOTS;
constexpr int ITEM_BARS = 16 * SLOTS;
constexpr int PUBLISH_BAR = 128;
constexpr int PUBLISH_COUNT = 240;
constexpr int ENQUEUE_COUNT = 244;
constexpr int DRAIN_COUNT = 248;
constexpr int PUBLISH_QUEUE = 256;
constexpr int PUBLISH_DEPTH = 8;
constexpr int ITEM_RING = 512;
constexpr int RING_OFFSET = 1024;
constexpr int SMEM_ALIGN = 1024;
constexpr int STAGING_PITCH = 272;
constexpr int SMEM_BYTES = 227 * 1024;
constexpr int CONSUMER_THREADS = 256;
constexpr int CONSUMER_BARRIER = 1;
constexpr int PUBLISHER_BARRIER = 2;
constexpr int WIDE_TILE_ROWS = 160;
constexpr int LATE_REFILL_MAX_ROWS = 32;
constexpr int OPAQUE_SCALE_MAX_ROWS = 96;
constexpr int DOWN_SPLIT_ROWS = 192;
constexpr int DOWN_SPLIT_GROUPS = 6;
__device__ constexpr int TILE_ROW_CLASSES[] = {32, 64, 128, 160, 192, MAX_TILE_ROWS};
static_assert(MAX_TILE_ROWS == 256, "the tile classes and the down split assume 256-row tiles");
__host__ __device__ constexpr int k_blocks_per_stage(int n) {
 return n >= WIDE_TILE_ROWS ? 1 : (n <= 32 ? 4 : 2);
}
__host__ __device__ constexpr bool refill_late(int n) {
 return n >= WIDE_TILE_ROWS || n <= LATE_REFILL_MAX_ROWS;
}
__host__ __device__ constexpr int stage_code_bytes(int n) {
 return TILE_STRIPS * k_blocks_per_stage(n) * CODE_CHUNK;
}
__host__ __device__ constexpr int stage_bytes(int n) {
 return k_blocks_per_stage(n) * n * 128 + stage_code_bytes(n) + TILE_STRIPS * STRIP_SC;
}
__host__ __device__ constexpr int down_first_half_groups(int n) {
 return n > DOWN_SPLIT_ROWS ? DOWN_SPLIT_GROUPS : n / 8;
}
__host__ __device__ constexpr int accumulator_count(int n) {
 return n > 128 ? 1 : (n < 64 ? 4 : 2);
}
static_assert(
  stage_bytes(32) <= SLOT_BYTES && stage_bytes(64) <= SLOT_BYTES && stage_bytes(128) <= SLOT_BYTES &&
    stage_bytes(160) <= SLOT_BYTES && stage_bytes(192) <= SLOT_BYTES && stage_bytes(256) <= SLOT_BYTES,
  "a stage does not fit a ring slot");
static_assert(KBLOCKS % (2 * SLOTS * k_blocks_per_stage(32)) == 0, "stages split the K blocks evenly");
static_assert(
  RING_OFFSET + SLOTS * SLOT_BYTES + (MAX_TILE_ROWS - 8 * DOWN_SPLIT_GROUPS) * STAGING_PITCH + SMEM_ALIGN <=
    SMEM_BYTES,
  "ring and staging exceed shared memory");
__device__ __forceinline__ void st_release_shared(uint32_t addr, int value) {
 asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(addr), "r"(value) : "memory");
}
__device__ __forceinline__ int ld_acquire_shared(uint32_t addr) {
 int value;
 asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(value) : "r"(addr) : "memory");
 return value;
}
__device__ __forceinline__ void
tma_load_4d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, int c3, uint32_t bar) {
 asm volatile(
   "cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], "
   "[%6];" ::"r"(dst),
   "l"(map),
   "r"(c0),
   "r"(c1),
   "r"(c2),
   "r"(c3),
   "r"(bar)
   : "memory");
}
__device__ __forceinline__ void prefetch_l2(const void* src, uint32_t bytes) {
 asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) {
 return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
template <int N>
__device__ __forceinline__ void wgmma_rs(Acc& d, const uint32_t (&a)[4], uint64_t desc);
PF_WGMMA_SPEC(32, 21, 16, 17, 18, 19, 20, PF_D_0_15, PF_ACC16(0))
PF_WGMMA_SPEC(64, 37, 32, 33, 34, 35, 36, PF_D_0_31, PF_ACC32(0))
PF_WGMMA_SPEC(128, 69, 64, 65, 66, 67, 68, PF_D_0_63, PF_ACC64)
PF_WGMMA_SPEC(160, 85, 80, 81, 82, 83, 84, PF_D_0_63 ", " PF_D_64_79, PF_ACC64, PF_ACC16(64))
PF_WGMMA_SPEC(
  192, 101, 96, 97, 98, 99, 100, PF_D_0_63 ", " PF_D_64_79 ", " PF_D_80_95, PF_ACC64, PF_ACC32(64))
PF_WGMMA_SPEC(
  256,
  133,
  128,
  129,
  130,
  131,
  132,
  PF_D_0_63 ", " PF_D_64_79 ", " PF_D_80_95 ", " PF_D_96_111 ", " PF_D_112_127,
  PF_ACC64,
  PF_ACC32(64),
  PF_ACC32(96))
struct Lane {
 int ctid, wg, warp, lane, group, quad;
};
__device__ __forceinline__ Lane consumer_lane(int ctid) {
 const int lane = ctid & 31;
 return {ctid, ctid >> 7, (ctid >> 5) & 3, lane, lane >> 2, lane & 3};
}
struct Ring {
 int slot;
 uint32_t phase;
 __device__ __forceinline__ void advance() {
  if (++slot == SLOTS) {
   slot = 0;
   phase ^= 1;
  }
 }
};
enum class PublishKind : uint8_t { kGateUpTile = 0, kDownRows = 1 };
struct PublishEntry {
 uint8_t* dst;
 int* done;
 PublishKind kind;
 int amount;
};
static_assert(
  PUBLISH_QUEUE + PUBLISH_DEPTH * sizeof(PublishEntry) <= ITEM_RING, "publish queue overlaps the item ring");
struct Smem {
 uint8_t* base;
 uint32_t bars;
 uint32_t item_bars;
 volatile int* items;
 uint8_t* ring;
 uint8_t* staging;
 volatile PublishEntry* queue;
 __device__ __forceinline__ uint32_t addr(int offset) const {
  return smem_u32(base + offset);
 }
};
template <int N>
struct TileAcc {
 static constexpr int COUNT = accumulator_count(N);
 Acc v[4];
 __device__ __forceinline__ Acc& for_block(int kk, int j) {
  if constexpr (COUNT > 2)
   return v[(kk & 1) + 2 * (j & 1)];
  else if constexpr (COUNT > 1)
   return v[kk & 1];
  else
   return v[0];
 }
};
template <int N>
__device__ __forceinline__ void zero_acc(TileAcc<N>& acc) {
 constexpr int C = TileAcc<N>::COUNT;
#pragma unroll
 for (int c = 0; c < C; ++c)
#pragma unroll
  for (int i = 0; i < N / 2; ++i)
   acc.v[c][i] = 0.f;
}
template <int N>
__device__ __forceinline__ void sum_acc(TileAcc<N>& acc) {
 constexpr int C = TileAcc<N>::COUNT;
 if constexpr (C > 3) {
#pragma unroll
  for (int i = 0; i < N / 2; ++i)
   acc.v[0][i] = (acc.v[0][i] + acc.v[2][i]) + (acc.v[1][i] + acc.v[3][i]);
 } else if constexpr (C > 1) {
#pragma unroll
  for (int i = 0; i < N / 2; ++i)
   acc.v[0][i] += acc.v[1][i];
 }
}
struct Cursor {
 uint32_t weights;
 uint32_t scales;
 uint4 next_weights;
 uint2 next_scales;
};
struct Decode {
 uint32_t m16;
 uint32_t bias;
};
__host__ __device__ constexpr bool stage_has_scales(int stage, int sb) {
 return (stage * sb) % (KBLOCKS / K_CHUNKS) == 0;
}
__device__ __forceinline__ void
load_next_slot(const Smem& s, const Ring& ring, int lane, Cursor& cur, bool scales = true) {
 const int next = ring.slot + 1 == SLOTS ? 0 : ring.slot + 1;
 mbar_wait(s.bars + FULL_BARS + 8 * next, ring.slot + 1 == SLOTS ? ring.phase ^ 1 : ring.phase);
 cur.next_weights = lds_u4(cur.weights + next * SLOT_BYTES);
 if (scales) cur.next_scales = lane_scale_words(cur.scales + next * SLOT_BYTES, lane);
}
template <int FRAGS>
__device__ __forceinline__ void afrag_fence(uint32_t (&afrag)[8][4], int first) {
#pragma unroll
 for (int i = 0; i < 4 * FRAGS; ++i)
  afrag[first + (i >> 2)][i & 3] = opaque(afrag[first + (i >> 2)][i & 3]);
}
__device__ __forceinline__ void block_afrag(uint4 wq, uint2 sc, Decode dec, uint32_t (&afrag)[8][4], int buf) {
 uint32_t r[4][4];
 dq_pair(wq.x, wq.y, r[0], r[1]);
 dq_pair(wq.z, wq.w, r[2], r[3]);
#pragma unroll
 for (int j = 0; j < 4; ++j)
  scale_afrag(r[j], lane_scale(sc, j, dec.bias, dec.m16), afrag[buf * 4 + j]);
}
template <int N>
__device__ __forceinline__ void issue_grouped(
  const Smem& s,
  const Ring& ring,
  int lane,
  Decode dec,
  int it,
  int kk,
  uint4 wq,
  uint2 sc,
  uint64_t desc,
  uint32_t (&afrag)[8][4],
  TileAcc<N>& acc,
  Cursor& cur,
  int prev) {
 constexpr int SB = k_blocks_per_stage(N);
 constexpr bool LATE = refill_late(N);
 const int buf = SB == 1 ? (it & 1) : (kk & 1);
 block_afrag(wq, sc, dec, afrag, buf);
 wg_fence();
#pragma unroll
 for (int j = 0; j < 4; ++j)
  wgmma_rs<N>(acc.for_block(kk, j), afrag[buf * 4 + j], desc + static_cast<uint64_t>(2 * j));
 wg_commit();
 if (LATE && kk == SB - 1 && it + 1 < KBLOCKS / SB) load_next_slot(s, ring, lane, cur, stage_has_scales(it + 1, SB));
 wg_wait<1>();
 afrag_fence<4>(afrag, (buf ^ 1) * 4);
 if (kk == 0 && prev >= 0) mbar_arrive1(s.bars + EMPTY_BARS + 8 * prev);
}
template <int N>
__device__ __forceinline__ void issue_serial(
  const Smem& s,
  const Ring& ring,
  int lane,
  Decode dec,
  int it,
  int kk,
  uint4 wq,
  uint2 sc,
  uint64_t desc,
  uint32_t (&afrag)[8][4],
  TileAcc<N>& acc,
  Cursor& cur,
  int prev) {
 constexpr int SB = k_blocks_per_stage(N);
 constexpr bool LATE = refill_late(N);
 block_afrag(wq, sc, dec, afrag, it & 1);
#pragma unroll
 for (int j = 0; j < 4; ++j) {
  wg_fence();
  wgmma_rs<N>(acc.v[0], afrag[(it & 1) * 4 + j], desc + static_cast<uint64_t>(2 * j));
  if (j & 1) {
   wg_commit();
   if (LATE && kk == SB - 1 && j == 3 && it + 1 < KBLOCKS / SB)
    load_next_slot(s, ring, lane, cur, stage_has_scales(it + 1, SB));
   wg_wait<1>();
   afrag_fence<2>(afrag, j == 1 ? ((it + 1) & 1) * 4 + 2 : (it & 1) * 4);
  }
  if (kk == 0 && j == 1 && prev >= 0) mbar_arrive1(s.bars + EMPTY_BARS + 8 * prev);
 }
}
template <int N>
__device__ __forceinline__ void mainloop(const Smem& s, Ring& ring, Lane id, Decode dec, TileAcc<N>& acc) {
 constexpr int SB = k_blocks_per_stage(N);
 constexpr int ACT = N * 128;
 constexpr bool EARLY = !refill_late(N);
 uint32_t afrag[8][4];
 int prev = -1;
 const int strip = id.wg * 4 + id.warp;
 const uint32_t ring_addr = smem_u32(s.ring);
 Cursor cur;
 cur.weights = ring_addr + SB * ACT + strip * CODE_CHUNK + id.lane * 16;
 cur.scales = ring_addr + SB * ACT + stage_code_bytes(N) + strip * STRIP_SC;
 mbar_wait(s.bars + FULL_BARS + 8 * ring.slot, ring.phase);
 cur.next_weights = lds_u4(cur.weights + ring.slot * SLOT_BYTES);
 cur.next_scales = lane_scale_words(cur.scales + ring.slot * SLOT_BYTES, id.lane);
#pragma unroll 2
 for (int it = 0; it < KBLOCKS / SB; ++it) {
  const uint32_t slot_addr = ring_addr + ring.slot * SLOT_BYTES;
  const uint32_t slot_weights = cur.weights + ring.slot * SLOT_BYTES;
  const uint64_t slot_desc = desc_sw128(slot_addr);
  const uint2 sc = cur.next_scales;
#pragma unroll
  for (int kk = 0; kk < SB; ++kk) {
   const uint4 wq = cur.next_weights;
   if (kk + 1 < SB)
    cur.next_weights = lds_u4(slot_weights + (kk + 1) * TILE_STRIPS * CODE_CHUNK);
   else if (EARLY && it + 1 < KBLOCKS / SB)
    load_next_slot(s, ring, id.lane, cur, stage_has_scales(it + 1, SB));
   const uint64_t desc = slot_desc + (uint64_t)((kk * ACT) >> 4);
   if constexpr (N <= 128)
    issue_grouped<N>(s, ring, id.lane, dec, it, kk, wq, sc, desc, afrag, acc, cur, prev);
   else
    issue_serial<N>(s, ring, id.lane, dec, it, kk, wq, sc, desc, afrag, acc, cur, prev);
  }
  prev = ring.slot;
  ring.advance();
 }
 wg_wait<0>();
 mbar_arrive1(s.bars + EMPTY_BARS + 8 * prev);
}
}
}
#undef PF_WGMMA_SPEC
#undef PF_D_0_63
#undef PF_D_0_31
#undef PF_D_0_15
#undef PF_D_16_31
#undef PF_D_32_47
#undef PF_D_48_63
#undef PF_D_64_79
#undef PF_D_80_95
#undef PF_D_96_111
#undef PF_D_112_127
#undef PF_ACC64
#undef PF_ACC32
#undef PF_ACC16
#undef PF_ACC4
#include "moe_prefill_kernel.cuh"
namespace {
namespace muse_moe_prefill {
constexpr int ROUTE_THREADS = MUSE_PREFILL_ROUTE_PAIRS;
static_assert(ROUTE_THREADS % 32 == 0 && ROUTE_THREADS <= 1024, "a route block is whole warps");
constexpr int GATHER_WARPS = 4;
constexpr int SCAN_PARTS = 32;
constexpr int TILE_CLASSES = sizeof(TILE_ROW_CLASSES) / sizeof(int);
constexpr int SMALL_CLASSES = 2;
constexpr int PLAN_COUNTERS = TILE_CLASSES + 2;
constexpr int ROW_CHUNKS = HD / 8 / 32;
static_assert(ROW_CHUNKS * 32 * 8 == HD, "one warp holds one token row");
__global__ void __launch_bounds__(ROUTE_THREADS) moe_prefill_rank(
  const int* __restrict__ topk_ids, int* __restrict__ ranks, int* __restrict__ block_counts, int pairs, int ebase) {
 __shared__ int warp_counts[ROUTE_THREADS / 32][LOCAL_EXPERTS];
 const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
 warp_counts[warp][lane] = 0;
 __syncwarp();
 const int pair = static_cast<int>(blockIdx.x) * ROUTE_THREADS + tid;
 const int e = pair < pairs ? local_expert(topk_ids[pair], ebase, LOCAL_EXPERTS) : -1;
 const unsigned same = __match_any_sync(~0u, e);
 if (e >= 0 && lane == __ffs(static_cast<int>(same)) - 1) warp_counts[warp][e] = __popc(same);
 __syncthreads();
 if (e >= 0) {
  int rank = __popc(same & ((1u << lane) - 1u));
  for (int w = 0; w < warp; ++w)
   rank += warp_counts[w][e];
  ranks[pair] = rank;
 }
 if (tid < LOCAL_EXPERTS) {
  int total = 0;
#pragma unroll
  for (int w = 0; w < ROUTE_THREADS / 32; ++w)
   total += warp_counts[w][tid];
  block_counts[blockIdx.x * LOCAL_EXPERTS + tid] = total;
 }
}
__global__ void __launch_bounds__(SCAN_PARTS* LOCAL_EXPERTS)
  moe_prefill_scan(int* __restrict__ block_counts, int* __restrict__ counts, int blocks) {
 __shared__ int part_start[SCAN_PARTS][LOCAL_EXPERTS];
 const int e = static_cast<int>(threadIdx.x) % LOCAL_EXPERTS, part = static_cast<int>(threadIdx.x) / LOCAL_EXPERTS;
 const int per_part = (blocks + SCAN_PARTS - 1) / SCAN_PARTS;
 const int b0 = min(blocks, part * per_part), b1 = min(blocks, b0 + per_part);
 int sum = 0;
 for (int b = b0; b < b1; ++b)
  sum += block_counts[b * LOCAL_EXPERTS + e];
 part_start[part][e] = sum;
 __syncthreads();
 if (part == 0) {
  int run = 0;
  for (int q = 0; q < SCAN_PARTS; ++q) {
   const int v = part_start[q][e];
   part_start[q][e] = run;
   run += v;
  }
  counts[e] = run;
 }
 __syncthreads();
 int start = part_start[part][e];
 for (int b = b0; b < b1; ++b) {
  const int c = block_counts[b * LOCAL_EXPERTS + e];
  block_counts[b * LOCAL_EXPERTS + e] = start;
  start += c;
 }
}
__device__ __forceinline__ int remainder_tile(int r) {
 if (r == 0) return 0;
#pragma unroll
 for (const int rows : TILE_ROW_CLASSES)
  if (r <= rows) return rows;
 return MAX_TILE_ROWS;
}
struct TileMix {
 int big, small;
};
__device__ __forceinline__ int big_tile_position(int k, TileMix mix) {
 return mix.big == 0 ? k : k + min(mix.small, (3 * k * mix.small) / (5 * mix.big));
}
__device__ __forceinline__ int small_tile_position(int j, TileMix mix) {
 if (mix.big == 0) return j;
 const int spread_limit = (3 * mix.small) / 5;
 return j + (j < spread_limit ? (5 * mix.big * (j + 1) + 3 * mix.small - 1) / (3 * mix.small) : mix.big);
}
__noinline__ __device__ void
plan_expert_tiles(const int* __restrict__ counts, int4* __restrict__ tiles, int* __restrict__ ntiles, int e) {
 const int count = counts[e];
 const int full = count / MAX_TILE_ROWS, tail = count % MAX_TILE_ROWS;
 const int tail_rows = remainder_tile(tail), rows = full * MAX_TILE_ROWS + tail_rows;
 int counters[PLAN_COUNTERS];
 counters[0] = rows;
#pragma unroll
 for (int k = 0; k < TILE_CLASSES; ++k)
  counters[1 + k] = (k == TILE_CLASSES - 1 ? full : 0) + static_cast<int>(tail_rows == TILE_ROW_CLASSES[k]);
 counters[PLAN_COUNTERS - 1] = full + static_cast<int>(tail_rows > 0);
 int inclusive[PLAN_COUNTERS], totals[PLAN_COUNTERS];
#pragma unroll
 for (int k = 0; k < PLAN_COUNTERS; ++k) {
  inclusive[k] = inclusive_sum(counters[k], e);
  totals[k] = __shfl_sync(~0u, inclusive[k], 31);
 }
 const int row0 = inclusive[0] - rows;
 if (e == 31) *ntiles = totals[PLAN_COUNTERS - 1];
 int class_base[TILE_CLASSES], running = 0;
#pragma unroll
 for (int k = 0; k < TILE_CLASSES; ++k) {
  if (k == SMALL_CLASSES) running = 0;
  class_base[k] = running;
  running += totals[1 + k];
 }
 const TileMix mix = {
   totals[3] + totals[4] + totals[5] + totals[6], totals[1] + totals[2]};
 const int full_base = class_base[TILE_CLASSES - 1] + inclusive[TILE_CLASSES] - counters[TILE_CLASSES];
 const int tail_row = row0 + MAX_TILE_ROWS * full;
 for (int i = 0; i < full; ++i)
  tiles[big_tile_position(full_base + i, mix)] =
    make_int4(e, row0 + MAX_TILE_ROWS * i, MAX_TILE_ROWS, MAX_TILE_ROWS);
#pragma unroll
 for (int k = 0; k < TILE_CLASSES; ++k)
  if (tail_rows == TILE_ROW_CLASSES[k]) {
   const int idx = k == TILE_CLASSES - 1 ? full_base + full : class_base[k] + inclusive[1 + k] - 1;
   tiles[k < SMALL_CLASSES ? small_tile_position(idx, mix) : big_tile_position(idx, mix)] =
     make_int4(e, tail_row, tail_rows, tail);
  }
}
struct RouteRow {
 int tile_row0, row_in_tile, tile_rows;
};
__device__ __forceinline__ RouteRow locate_route_row(int count, int expert, int slot, int lane) {
 const int tail_rows = remainder_tile(count % MAX_TILE_ROWS);
 const int rows = (count / MAX_TILE_ROWS) * MAX_TILE_ROWS + tail_rows;
 const int row_start = inclusive_sum(rows, lane) - rows;
 const int src = expert < 0 ? 0 : expert;
 const int expert_count = __shfl_sync(~0u, count, src);
 const int expert_offset = __shfl_sync(~0u, row_start, src);
 const int expert_tail = __shfl_sync(~0u, tail_rows, src);
 const int tile = slot / MAX_TILE_ROWS;
 return {
   expert_offset + MAX_TILE_ROWS * tile,
   slot % MAX_TILE_ROWS,
   tile < expert_count / MAX_TILE_ROWS ? MAX_TILE_ROWS : expert_tail};
}
__device__ __forceinline__ uint4 kernel_order_chunk(const uint32_t* __restrict__ row, int j, int lane) {
 const uint32_t* src = row + 128 * j + 8 * ((lane >> 1) & 3) + 2 * (lane >> 3) + (lane & 1);
 return make_uint4(__ldg(src), __ldg(src + 32), __ldg(src + 64), __ldg(src + 96));
}
__global__ void __launch_bounds__(GATHER_WARPS * 32) moe_prefill_gather(
  const __nv_bfloat16* __restrict__ x,
  const int* __restrict__ topk_ids,
  const int* __restrict__ ranks,
  const int* __restrict__ block_starts,
  const int* __restrict__ counts,
  uint8_t* __restrict__ xt,
  int* __restrict__ route_rows,
  int4* __restrict__ tiles,
  int* __restrict__ ntiles,
  int tokens,
  int ebase) {
 const int lane = static_cast<int>(threadIdx.x & 31);
 if (blockIdx.x == 0 && threadIdx.x < 32) plan_expert_tiles(counts, tiles, ntiles, lane);
 const int token = static_cast<int>(blockIdx.x) * GATHER_WARPS + static_cast<int>(threadIdx.x >> 5);
 if (token >= tokens) return;
 const int count = counts[lane];
 int expert = -1, slot = 0;
 if (lane < TOP_K) {
  expert = local_expert(topk_ids[token * TOP_K + lane], ebase, LOCAL_EXPERTS);
  const int pair = token * TOP_K + lane;
  if (expert >= 0) slot = ranks[pair] + block_starts[(pair / ROUTE_THREADS) * LOCAL_EXPERTS + expert];
 }
 const unsigned routes = __ballot_sync(~0u, lane < TOP_K && expert >= 0);
 const RouteRow dst = locate_route_row(count, expert, slot, lane);
 if (lane < TOP_K) route_rows[token * TOP_K + lane] = expert >= 0 ? dst.tile_row0 + dst.row_in_tile : -1;
 if (routes == 0) return;
 const uint32_t* row = reinterpret_cast<const uint32_t*>(x + (size_t)token * HD);
 uint4 chunk[ROW_CHUNKS];
#pragma unroll
 for (int j = 0; j < ROW_CHUNKS; ++j)
  chunk[j] = kernel_order_chunk(row, j, lane);
 const int row_offset = dst.tile_row0 * 64 + dst.row_in_tile;
 for (unsigned pending = routes; pending != 0u; pending &= pending - 1) {
  const int k = __ffs(static_cast<int>(pending)) - 1;
  const int tile_rows = __shfl_sync(~0u, dst.tile_rows, k);
  const int offset = __shfl_sync(~0u, row_offset, k);
  uint8_t* out = xt + (size_t)(offset + (lane >> 3) * tile_rows) * 128 + (((lane & 7) ^ (offset & 7)) << 4);
#pragma unroll
  for (int j = 0; j < ROW_CHUNKS; ++j)
   __stcs(reinterpret_cast<uint4*>(out + (size_t)j * tile_rows * 512), chunk[j]);
 }
}
}
}
#include <cstdint>
namespace {
namespace muse_moe_prefill {
constexpr int64_t PLAN_HEADER_INTS = 4;
constexpr int64_t PLAN_TILE_INTS = 4;
struct ScratchSizes {
 int64_t pairs;
 int64_t rows;
 int64_t tiles;
 int64_t route_blocks;
 int64_t plan;
 int64_t zeroed;
};
inline constexpr ScratchSizes scratch_sizes(int64_t tokens) {
 const int64_t pairs = tokens * MUSE_TOP_K;
 const int64_t tiles = pairs / MUSE_PREFILL_TILE_ROWS + MUSE_LOCAL_EXPERTS;
 const int64_t route_blocks = (pairs + MUSE_PREFILL_ROUTE_PAIRS - 1) / MUSE_PREFILL_ROUTE_PAIRS;
 return {
   pairs,
   pairs + int64_t{MUSE_LOCAL_EXPERTS} * MUSE_PREFILL_TILE_ROWS,
   tiles,
   route_blocks,
   PLAN_HEADER_INTS + PLAN_TILE_INTS * tiles + MUSE_LOCAL_EXPERTS * route_blocks,
   MUSE_LOCAL_EXPERTS + 1 + tiles};
}
}
}
namespace sglang {
namespace {
struct MuseSparkMoePrefill {
 using TensorView = tvm::ffi::TensorView;
 using Operands = muse_moe_prefill::Operands;
 static void encode(CUtensorMap* map, const void* weights, int64_t bytes, uint32_t box_elems) {
  using namespace muse_moe_prefill;
  constexpr int64_t unit_kc_bytes = int64_t{K_CHUNKS} * UNIT_BYTES;
  host::RuntimeCheck(bytes % unit_kc_bytes == 0, "expert weights are not whole 256-row units");
  const cuuint64_t dims[4] = {STRIP_BYTES / 8, UNIT_STRIPS, K_CHUNKS, static_cast<cuuint64_t>(bytes / unit_kc_bytes)};
  const cuuint64_t strides[3] = {STRIP_BYTES, UNIT_BYTES, static_cast<cuuint64_t>(unit_kc_bytes)};
  const cuuint32_t box[4] = {box_elems, TILE_STRIPS, 1, 1};
  const cuuint32_t steps[4] = {1, 1, 1, 1};
  const CUresult res = host::tensor_map_encode_tiled()(
    map,
    CU_TENSOR_MAP_DATA_TYPE_UINT64,
    4,
    const_cast<void*>(weights),
    dims,
    strides,
    box,
    steps,
    CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_NONE,
    CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  host::RuntimeCheck(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(res));
 }
 static void operands(Operands& op, TensorView weights, TensorView scale, const void* act, void* out, int strips) {
  using namespace muse_moe_prefill;
  const int64_t bytes = weights.size(0);
  encode(&op.codes, weights.data_ptr(), bytes, CODE_CHUNK / 8);
  encode(&op.scales, weights.data_ptr(), bytes, STRIP_SC / 8);
  op.weights = static_cast<const uint8_t*>(weights.data_ptr());
  op.activations = static_cast<const uint8_t*>(act);
  op.global_scale = static_cast<const float*>(scale.data_ptr());
  op.out = static_cast<uint8_t*>(out);
  op.strips = strips;
 }
 static tvm::ffi::Tuple<int64_t, int64_t, int64_t, int64_t> sizes(int64_t tokens) {
  const muse_moe_prefill::ScratchSizes s = muse_moe_prefill::scratch_sizes(tokens);
  return tvm::ffi::Tuple<int64_t, int64_t, int64_t, int64_t>(s.pairs, s.rows, s.plan, s.zeroed);
 }
 static void
 run(TensorView w13_scale,
   TensorView w2_scale,
   TensorView w13,
   TensorView w2,
   TensorView x,
   TensorView topk_ids,
   TensorView plan,
   TensorView routes,
   TensorView zeroed,
   TensorView xt,
   TensorView inter,
   int64_t expert_base,
   int64_t scale_base,
   int64_t grid) {
  using namespace host;
  using namespace muse_moe_prefill;
  auto M = SymbolicSize{"num_tokens"};
  auto R = SymbolicSize{"rows"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({M, HD}).with_dtype<bf16_t>().with_device(device).verify(x);
  TensorMatcher({M, TOP_K}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
  TensorMatcher({2, M, TOP_K}).with_dtype<int32_t>().with_device(device).verify(routes);
  TensorMatcher({R, HD}).with_dtype<bf16_t>().with_device(device).verify(xt);
  TensorMatcher({R, HD}).with_dtype<bf16_t>().with_device(device).verify(inter);
  const int tokens = static_cast<int>(M.unwrap());
  const ScratchSizes need = scratch_sizes(tokens);
  const int64_t pairs = need.pairs;
  const int64_t max_tiles = need.tiles;
  const int64_t route_blocks = need.route_blocks;
  CHECK_HOST(tokens >= 1) << "num_tokens must be positive";
  CHECK_HOST(R.unwrap() >= need.rows) << "row scratch is too small";
  CHECK_HOST(plan.size(0) >= need.plan) << "tile plan is too small";
  CHECK_HOST(zeroed.size(0) >= need.zeroed) << "counters are too small";
  CHECK_HOST((reinterpret_cast<uintptr_t>(plan.data_ptr()) & 15) == 0) << "tile plan must be 16 B aligned";
  CHECK_HOST(scale_base_fits(scale_base)) << "scale base does not match this build";
  CHECK_HOST(grid >= 1) << "grid must be positive";
  runtime::set_max_dynamic_smem_per_device<moe_prefill>(device.unwrap(), SMEM_BYTES);
  const DLDevice dev = device.unwrap();
  int* counts = static_cast<int*>(zeroed.data_ptr());
  int* ranks = static_cast<int*>(routes.data_ptr());
  int* route_rows = ranks + pairs;
  int* ntiles = static_cast<int*>(plan.data_ptr());
  int4* tiles = reinterpret_cast<int4*>(ntiles + PLAN_HEADER_INTS);
  int* block_counts = ntiles + PLAN_HEADER_INTS + PLAN_TILE_INTS * max_tiles;
  RuntimeDeviceCheck(cudaMemsetAsync(counts, 0, sizeof(int) * need.zeroed, LaunchKernel::resolve_device(dev)));
  LaunchKernel(static_cast<int>(route_blocks), ROUTE_THREADS, dev)(
    moe_prefill_rank,
    static_cast<const int*>(topk_ids.data_ptr()),
    ranks,
    block_counts,
    static_cast<int>(pairs),
    static_cast<int>(expert_base));
  LaunchKernel(1, SCAN_PARTS * LOCAL_EXPERTS, dev)(
    moe_prefill_scan, block_counts, counts, static_cast<int>(route_blocks));
  LaunchKernel((tokens + GATHER_WARPS - 1) / GATHER_WARPS, GATHER_WARPS * 32, dev)(
    moe_prefill_gather,
    static_cast<const __nv_bfloat16*>(x.data_ptr()),
    static_cast<const int*>(topk_ids.data_ptr()),
    static_cast<const int*>(ranks),
    static_cast<const int*>(block_counts),
    static_cast<const int*>(counts),
    static_cast<uint8_t*>(xt.data_ptr()),
    route_rows,
    tiles,
    ntiles,
    tokens,
    static_cast<int>(expert_base));
  Params p{};
  operands(p.gate_up, w13, w13_scale, xt.data_ptr(), inter.data_ptr(), 2 * HD / 16);
  operands(p.down, w2, w2_scale, inter.data_ptr(), xt.data_ptr(), HD / 16);
  p.tiles = tiles;
  p.ntiles = ntiles;
  p.counter = counts + LOCAL_EXPERTS;
  p.gate_up_done = counts + LOCAL_EXPERTS + 1;
  p.scale_bias = scale_bias(static_cast<int>(scale_base));
  LaunchKernel(static_cast<int>(grid), THREADS, dev, SMEM_BYTES)(moe_prefill, p);
 }
};
}
}
