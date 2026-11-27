#pragma once
namespace {
namespace muse_moe_prefill {
struct Operands {
 CUtensorMap codes;
 CUtensorMap scales;
 const uint8_t* weights;
 const uint8_t* activations;
 const float* global_scale;
 uint8_t* out;
 int strips;
};
struct Params {
 Operands gate_up;
 Operands down;
 const int4* tiles;
 const int* ntiles;
 int* counter;
 int* gate_up_done;
 uint32_t scale_bias;
};
constexpr int ITEM_SLOTS = 2;
constexpr int GATE_UP_DONE_TARGET = 1 << GATE_UP_COL_TILES_LOG2;
constexpr int DONE_SPIN_BEFORE_SLEEP = 16;
constexpr int DONE_SLEEP_NS = 32;
constexpr int WEIGHT_PRODUCER = 32;
constexpr int PUBLISHER_BASE = 96;
constexpr int PUBLISHER_THREADS = 32;
constexpr int CONSUMER_BASE = 128;
constexpr int THREADS = 384;
constexpr int PRODUCER_REGISTERS = 40;
constexpr int CONSUMER_REGISTERS = 232;
static_assert(THREADS - CONSUMER_BASE == CONSUMER_THREADS, "two consumer warpgroups");
__device__ __forceinline__ void publish_tile(const Smem& s, void* dst, int* done, PublishKind kind, int amount) {
 volatile int* count = reinterpret_cast<volatile int*>(s.base + ENQUEUE_COUNT);
 const int index = *count;
 volatile PublishEntry* entry = s.queue + (index & (PUBLISH_DEPTH - 1));
 entry->dst = static_cast<uint8_t*>(dst);
 entry->done = done;
 entry->kind = kind;
 entry->amount = amount;
 *count = index + 1;
 st_release_shared(s.addr(PUBLISH_COUNT), index + 1);
 mbar_arrive1(s.bars + PUBLISH_BAR);
}
__device__ __forceinline__ void wait_staging_drained(const Smem& s) {
 const int enqueued = *reinterpret_cast<volatile int*>(s.base + ENQUEUE_COUNT);
 // SAFETY: bounded spin; the publisher warp advances the drain count for every entry it stores.
 wait_until([&] { return ld_acquire_shared(s.addr(DRAIN_COUNT)) >= enqueued; });
}
__device__ __forceinline__ float silu_fast(float gate) {
 const float den = 1.f + expf(-gate);
 const float shrink = den < 0x1p64f ? 1.f : 0x1p-64f;
 const float a = gate * shrink, b = den * shrink;
 float r;
 asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(b));
 r = __fmaf_rn(r, __fmaf_rn(-b, r, 1.f), r);
 const float q0 = __fmaf_rn(a, r, 0.f);
 const float q = __fmaf_rn(r, __fmaf_rn(-b, q0, a), q0);
 if (den == 1.f || gate == 0.f) return gate;
 if (den == 2.f) return gate * 0.5f;
 return den < INFINITY ? q : gate * 0.f;
}
template <int N>
__device__ __forceinline__ void gate_up_pack(const Acc& acc, float scale, uint32_t (&packed)[N / 32][4]) {
#pragma unroll
 for (int j4 = 0; j4 < N / 32; ++j4)
#pragma unroll
  for (int u = 0; u < 4; ++u) {
   const int j = 4 * j4 + u;
   packed[j4][u] = bf16x2(
     silu_fast(scale * acc[4 * j]) * (scale * acc[4 * j + 2]),
     silu_fast(scale * acc[4 * j + 1]) * (scale * acc[4 * j + 3]));
  }
}
template <int N>
__device__ __forceinline__ void store_gate_up_tile(
  const Smem& s, const Params& p, Lane id, const Acc& acc, float scale, int row0, int ntile, int* done) {
 const int warp_index = id.wg * 4 + id.warp;
 const int row_in_group = id.lane & 7;
 const uint32_t staging_addr =
   smem_u32(s.staging) + (8 * (id.lane >> 3) + row_in_group) * 128 + ((warp_index ^ row_in_group) << 4);
 uint32_t packed[N / 32][4];
 gate_up_pack<N>(acc, scale, packed);
 if (id.ctid == 0) wait_staging_drained(s);
 bar_sync(CONSUMER_BARRIER, CONSUMER_THREADS);
#pragma unroll
 for (int j4 = 0; j4 < N / 32; ++j4)
  stmatrix_x4_trans(staging_addr + j4 * (32 * 128), packed[j4]);
 proxy_async_shared();
 bar_sync(CONSUMER_BARRIER, CONSUMER_THREADS);
 if (id.ctid == 0)
  publish_tile(
    s,
    p.gate_up.out + (size_t)row0 * ACT_ROW_BYTES + (size_t)ntile * N * 128,
    done,
    PublishKind::kGateUpTile,
    N * 128);
}
template <int N, int Half, int Groups>
__device__ __forceinline__ void store_down_half(
  const Smem& s,
  const Params& p,
  Lane id,
  const Acc& acc,
  float scale,
  uint32_t staging_addr,
  int row0,
  int ntile,
  int nreal) {
 static_assert(Groups >= 2, "down half uses 16-row stmatrix blocks");
 constexpr int FIRST = down_first_half_groups(N);
 constexpr int HALF_TOKENS = 8 * Groups;
 if (Half) bar_sync(CONSUMER_BARRIER, CONSUMER_THREADS);
#pragma unroll
 for (int j2 = 0; j2 < Groups / 2; ++j2) {
  uint32_t r[4];
#pragma unroll
  for (int u = 0; u < 2; ++u) {
   const int a = 4 * (2 * j2 + u + Half * FIRST);
   r[2 * u] = bf16x2(acc[a] * scale, acc[a + 1] * scale);
   r[2 * u + 1] = bf16x2(acc[a + 2] * scale, acc[a + 3] * scale);
  }
  stmatrix_x4_trans(staging_addr + j2 * (16 * STAGING_PITCH), r);
 }
 bar_sync(CONSUMER_BARRIER, CONSUMER_THREADS);
 uint8_t* tile_out = p.down.out + ((size_t)(row0 + Half * 8 * FIRST) * HD + (size_t)ntile * TILE_COLS) * 2;
 if (Half == (N > DOWN_SPLIT_ROWS ? 1 : 0)) {
  if (id.ctid == 0) {
   const int rows = (min(HALF_TOKENS, max(0, nreal - Half * 8 * FIRST)) + 1) & ~1;
   publish_tile(s, tile_out, nullptr, PublishKind::kDownRows, rows);
  }
  return;
 }
 const uint32_t src = smem_u32(s.staging) + (id.ctid >> 4) * STAGING_PITCH + (id.ctid & 15) * 16;
 uint8_t* dst = tile_out + (size_t)(id.ctid >> 4) * ACT_ROW_BYTES + (id.ctid & 15) * 16;
 uint4 chunks[HALF_TOKENS / 16];
#pragma unroll
 for (int u = 0; u < HALF_TOKENS / 16; ++u)
  chunks[u] = lds_u4(src + (u * 16) * STAGING_PITCH);
#pragma unroll
 for (int u = 0; u < HALF_TOKENS / 16; ++u)
  *reinterpret_cast<uint4*>(dst + (size_t)(u * 16) * ACT_ROW_BYTES) = chunks[u];
}
template <int N>
__device__ __forceinline__ void store_down_tile(
  const Smem& s, const Params& p, Lane id, const Acc& acc, float scale, int row0, int ntile, int nreal) {
 constexpr int FIRST = down_first_half_groups(N);
 if (id.ctid == 0) wait_staging_drained(s);
 bar_sync(CONSUMER_BARRIER, CONSUMER_THREADS);
 const int warp_index = id.wg * 4 + id.warp;
 const int lane_group = id.lane >> 3;
 const uint32_t staging_addr = smem_u32(s.staging) + (8 * (lane_group >> 1) + (id.lane & 7)) * STAGING_PITCH +
                (warp_index * 16 + 8 * (lane_group & 1)) * 2;
 store_down_half<N, 0, FIRST>(s, p, id, acc, scale, staging_addr, row0, ntile, nreal);
 if constexpr (N > DOWN_SPLIT_ROWS)
  store_down_half<N, 1, (N - 8 * FIRST) / 8>(s, p, id, acc, scale, staging_addr, row0, ntile, nreal);
}
template <int N>
__device__ __forceinline__ void
consume_tile(const Smem& s, const Params& p, Ring& ring, Lane id, int4 tile, int ntile, bool gated, int* done) {
 const Decode dec{N <= OPAQUE_SCALE_MAX_ROWS ? opaque(16u) : 16u, p.scale_bias};
 const float scale = __ldg((gated ? p.gate_up : p.down).global_scale + tile.x) * TWO62;
 TileAcc<N> acc;
 zero_acc(acc);
 mainloop<N>(s, ring, id, dec, acc);
 sum_acc(acc);
 if (gated)
  store_gate_up_tile<N>(s, p, id, acc.v[0], scale, tile.y, ntile, done);
 else
  store_down_tile<N>(s, p, id, acc.v[0], scale, tile.y, ntile, tile.w);
}
template <int Class = 0>
__device__ __forceinline__ void
consume_class(const Smem& s, const Params& p, Ring& ring, Lane id, int4 tile, int ntile, bool gated, int* done) {
 constexpr int ROWS = TILE_ROW_CLASSES[Class];
 constexpr bool LAST = Class + 1 == static_cast<int>(sizeof(TILE_ROW_CLASSES) / sizeof(int));
 if (LAST || tile.z == ROWS)
  consume_tile<ROWS>(s, p, ring, id, tile, ntile, gated, done);
 else if constexpr (!LAST)
  consume_class<Class + 1>(s, p, ring, id, tile, ntile, gated, done);
}
struct Item {
 bool down;
 int tile;
 int ntile;
};
__device__ __forceinline__ Item decode_item(int item, int gate_up_items) {
 if (item >= gate_up_items) {
  const int index = item - gate_up_items;
  return {true, index >> DOWN_COL_TILES_LOG2, index & ((1 << DOWN_COL_TILES_LOG2) - 1)};
 }
 return {false, item >> GATE_UP_COL_TILES_LOG2, item & ((1 << GATE_UP_COL_TILES_LOG2) - 1)};
}
__device__ __forceinline__ void init_smem(const Smem& s, int lane) {
 if (lane == 0) {
  *reinterpret_cast<volatile int*>(s.base + PUBLISH_COUNT) = 0;
  *reinterpret_cast<volatile int*>(s.base + ENQUEUE_COUNT) = 0;
  *reinterpret_cast<volatile int*>(s.base + DRAIN_COUNT) = 0;
  mbar_init(s.bars + PUBLISH_BAR, 1);
 }
 if (lane < SLOTS) {
  mbar_init(s.bars + FULL_BARS + 8 * lane, 1);
  mbar_init(s.bars + EMPTY_BARS + 8 * lane, CONSUMER_THREADS);
 }
 if (lane < ITEM_SLOTS) {
  mbar_init(s.item_bars + 8 * lane, 1);
  mbar_init(s.item_bars + 16 + 8 * lane, CONSUMER_THREADS + 1);
 }
 cuda::ptx::fence_mbarrier_init(cuda::ptx::sem_release, cuda::ptx::scope_cluster);
}
__device__ __forceinline__ void wait_gate_up_done(const int* done) {
 // SAFETY: bounded spin; gate/up consumers publish every column tile of this row tile.
 wait_until(
   [&] { return load_acquire_s32(done) >= GATE_UP_DONE_TARGET; },
   [](uint32_t poll) {
    if (poll >= DONE_SPIN_BEFORE_SLEEP) __nanosleep(DONE_SLEEP_NS);
   });
 proxy_async_global();
}
__device__ __forceinline__ uint32_t claim_slot(const Smem& s, const Ring& ring) {
 mbar_wait(s.bars + EMPTY_BARS + 8 * ring.slot, ring.phase ^ 1);
 return smem_u32(s.ring) + ring.slot * SLOT_BYTES;
}
__device__ __forceinline__ void load_act_stages(const Smem& s, Ring& ring, const uint8_t* act, int n) {
 const int sb = k_blocks_per_stage(n);
 const uint32_t act_step = sb * n * 128;
 for (int it = 0; it < KBLOCKS / sb; ++it) {
  const uint32_t dst = claim_slot(s, ring);
  const uint32_t full = s.bars + FULL_BARS + 8 * ring.slot;
  mbar_expect(full, stage_bytes(n) - (stage_has_scales(it, sb) ? 0 : TILE_STRIPS * STRIP_SC));
  bulk_load(dst, act, act_step, full);
  act += act_step;
  ring.advance();
 }
}
__device__ __forceinline__ void
load_weight_stages(const Smem& s, Ring& ring, const Operands& op, int expert, int ntile, int n) {
 const int sb = k_blocks_per_stage(n);
 const uint32_t act_step = sb * n * 128;
 const int strip0 = TILE_STRIPS * ntile, unit = expert * (op.strips / UNIT_STRIPS) + (strip0 / UNIT_STRIPS);
 for (int it = 0; it < KBLOCKS / sb; ++it) {
  const int kc = (it * sb) >> 2, lg = (it * sb) & 3;
  if (lg == 0 && kc + 1 < K_CHUNKS)
   prefetch_l2(op.weights + strip_offset(expert, op.strips, strip0, kc + 1), TILE_STRIPS * STRIP_BYTES);
  const uint32_t dst = claim_slot(s, ring) + act_step;
  const uint32_t full = s.bars + FULL_BARS + 8 * ring.slot;
  for (int kk = 0; kk < sb; ++kk)
   tma_load_4d(
     dst + kk * TILE_STRIPS * CODE_CHUNK, &op.codes, (lg + kk) * (CODE_CHUNK / 8), strip0 & 15, kc, unit, full);
  if (stage_has_scales(it, sb))
   tma_load_4d(dst + stage_code_bytes(n), &op.scales, STRIP_CODES / 8, strip0 & 15, kc, unit, full);
  ring.advance();
 }
}
__device__ __forceinline__ void produce(const Params& p, const Smem& s, Ring& ring, int gate_up_items, int nitems) {
 int k = 0, ready_tile = -1;
 uint32_t item_phase = 0;
 while (true) {
  mbar_wait(s.item_bars + 16 + 8 * k, item_phase ^ 1);
  const int item = atomicAdd(p.counter, 1);
  s.items[k] = item;
  mbar_arrive1(s.item_bars + 8 * k);
  if (item >= nitems) break;
  const Item work = decode_item(item, gate_up_items);
  const Operands& op = work.down ? p.down : p.gate_up;
  const int4 tile = p.tiles[work.tile];
  if (work.down && work.tile != ready_tile) {
   wait_gate_up_done(p.gate_up_done + work.tile);
   ready_tile = work.tile;
  }
  load_act_stages(s, ring, op.activations + (size_t)tile.y * ACT_ROW_BYTES, tile.z);
  k ^= 1;
  if (k == 0) item_phase ^= 1;
 }
}
__device__ __forceinline__ void
produce_weights(const Params& p, const Smem& s, Ring& ring, int gate_up_items, int nitems) {
 int k = 0;
 uint32_t item_phase = 0;
 while (true) {
  mbar_wait(s.item_bars + 8 * k, item_phase);
  const int item = s.items[k];
  mbar_arrive1(s.item_bars + 16 + 8 * k);
  if (item >= nitems) break;
  const Item work = decode_item(item, gate_up_items);
  const Operands& op = work.down ? p.down : p.gate_up;
  const int4 tile = p.tiles[work.tile];
  prefetch_l2(op.weights + strip_offset(tile.x, op.strips, TILE_STRIPS * work.ntile, 0), TILE_STRIPS * STRIP_BYTES);
  load_weight_stages(s, ring, op, tile.x, work.ntile, tile.z);
  k ^= 1;
  if (k == 0) item_phase ^= 1;
 }
}
__device__ __forceinline__ void signal_drained(const Smem& s, int seen) {
 st_release_shared(s.addr(DRAIN_COUNT), seen + 1);
}
__device__ __forceinline__ void store_gate_up_entry(const Smem& s, uint8_t* dst, int* done, int amount, int seen) {
 cuda::ptx::cp_async_bulk(cuda::ptx::space_global, cuda::ptx::space_shared, dst, s.staging, amount);
 cuda::ptx::cp_async_bulk_commit_group();
 cuda::ptx::cp_async_bulk_wait_group_read(cuda::ptx::n32_t<0>{});
 signal_drained(s, seen);
 if (done != nullptr) {
  cuda::ptx::cp_async_bulk_wait_group(cuda::ptx::n32_t<0>{});
  proxy_async_global();
  red_release_add_s32(done, 1);
 }
}
__device__ __forceinline__ void store_down_entry(const Smem& s, uint8_t* dst, int amount, int ptid, int seen) {
 const int row0 = ptid >> 4, col0 = (ptid & 15) * 16;
 const uint32_t src = smem_u32(s.staging) + row0 * STAGING_PITCH + col0;
 uint8_t* out = dst + (size_t)row0 * ACT_ROW_BYTES + col0;
 const int rows = amount - row0;
 int row = 0;
 for (; row + 6 < rows; row += 8) {
  uint4 v[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) v[k] = lds_u4(src + (row + 2 * k) * STAGING_PITCH);
#pragma unroll
  for (int k = 0; k < 4; ++k)
   __stcs(reinterpret_cast<uint4*>(out + (size_t)(row + 2 * k) * ACT_ROW_BYTES), v[k]);
 }
 for (; row < rows; row += 2)
  __stcs(reinterpret_cast<uint4*>(out + (size_t)row * ACT_ROW_BYTES), lds_u4(src + row * STAGING_PITCH));
 bar_sync(PUBLISHER_BARRIER, PUBLISHER_THREADS);
 if (ptid == 0) signal_drained(s, seen);
}
__device__ __forceinline__ void drain_publish_queue(const Smem& s, int ptid) {
 int seen = 0;
 for (uint32_t phase = 0;; phase ^= 1) {
  mbar_wait(s.bars + PUBLISH_BAR, phase);
  int published = ptid == 0 ? ld_acquire_shared(s.addr(PUBLISH_COUNT)) : 0;
  published = __shfl_sync(~0u, published, 0);
  const int available = published < 0 ? -published - 1 : published;
  while (seen < available) {
   volatile PublishEntry* entry = s.queue + (seen & (PUBLISH_DEPTH - 1));
   uint8_t* dst = entry->dst;
   int* done = entry->done;
   const PublishKind kind = entry->kind;
   const int amount = entry->amount;
   if (kind == PublishKind::kGateUpTile) {
    if (ptid == 0) store_gate_up_entry(s, dst, done, amount, seen);
   } else {
    store_down_entry(s, dst, amount, ptid, seen);
   }
   ++seen;
  }
  if (published < 0) break;
 }
 if (ptid == 0) cuda::ptx::cp_async_bulk_wait_group(cuda::ptx::n32_t<0>{});
}
__device__ __forceinline__ void close_publish_queue(const Smem& s) {
 wait_staging_drained(s);
 const int enqueued = *reinterpret_cast<volatile int*>(s.base + ENQUEUE_COUNT);
 st_release_shared(s.addr(PUBLISH_COUNT), -(enqueued + 1));
 mbar_arrive1(s.bars + PUBLISH_BAR);
}
__device__ __forceinline__ void
consume(const Params& p, const Smem& s, Ring& ring, Lane id, int gate_up_items, int nitems) {
 int k = 0;
 uint32_t item_phase = 0;
 while (true) {
  mbar_wait(s.item_bars + 8 * k, item_phase);
  const int item = s.items[k];
  bar_sync(CONSUMER_BARRIER, CONSUMER_THREADS);
  mbar_arrive1(s.item_bars + 16 + 8 * k);
  if (item >= nitems) {
   if (id.ctid == 0) close_publish_queue(s);
   break;
  }
  k ^= 1;
  if (k == 0) item_phase ^= 1;
  const Item work = decode_item(item, gate_up_items);
  const bool gated = !work.down;
  consume_class(s, p, ring, id, p.tiles[work.tile], work.ntile, gated, gated ? p.gate_up_done + work.tile : nullptr);
 }
}
__global__ void __launch_bounds__(THREADS, 1) moe_prefill(const __grid_constant__ Params p) {
 extern __shared__ __align__(1024) uint8_t smem_raw[];
 const uint32_t raw = smem_u32(smem_raw);
 const uint32_t pad = ((raw + SMEM_ALIGN - 1) & ~(uint32_t)(SMEM_ALIGN - 1)) - raw;
 Smem s;
 s.base = smem_raw + pad;
 s.bars = smem_u32(s.base);
 s.item_bars = s.bars + ITEM_BARS;
 s.items = reinterpret_cast<volatile int*>(s.base + ITEM_RING);
 s.ring = s.base + RING_OFFSET;
 s.staging = s.ring + static_cast<ptrdiff_t>(SLOTS * SLOT_BYTES);
 s.queue = reinterpret_cast<volatile PublishEntry*>(s.base + PUBLISH_QUEUE);
 if (threadIdx.x < 32) init_smem(s, static_cast<int>(threadIdx.x));
 __syncthreads();
 pdl_go();
 pdl_wait();
 const int tile_count = *p.ntiles;
 const int gate_up_items = tile_count << GATE_UP_COL_TILES_LOG2;
 const int nitems = gate_up_items + (tile_count << DOWN_COL_TILES_LOG2);
 Ring ring = {0, 0};
 if (threadIdx.x < CONSUMER_BASE) {
  setmaxnreg_dec<PRODUCER_REGISTERS>();
  if (threadIdx.x == 0)
   produce(p, s, ring, gate_up_items, nitems);
  else if (threadIdx.x == WEIGHT_PRODUCER)
   produce_weights(p, s, ring, gate_up_items, nitems);
  else if (threadIdx.x >= PUBLISHER_BASE)
   drain_publish_queue(s, static_cast<int>(threadIdx.x - PUBLISHER_BASE));
 } else {
  setmaxnreg_inc<CONSUMER_REGISTERS>();
  consume(p, s, ring, consumer_lane(static_cast<int>(threadIdx.x - CONSUMER_BASE)), gate_up_items, nitems);
 }
}
}
}
