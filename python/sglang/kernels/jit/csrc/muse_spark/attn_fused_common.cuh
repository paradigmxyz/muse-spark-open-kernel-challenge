#pragma once
#include <sgl_kernel/math.cuh>
#include "ptx.cuh"
#include <cstdint>
#include <cuda_bf16.h>
namespace muse_attn_fused {
using namespace muse_ptx;
using muse_ptx::stmatrix_x4;
using sglang::device::PDLTriggerSecondary;
using sglang::device::PDLWaitPrimary;
using sglang::device::warp::inclusive_sum;
constexpr int kQueryLen = MUSE_ATTN_Q_LEN;
constexpr int kNumQHeads = MUSE_ATTN_Q_HEADS;
constexpr int kNumKvHeads = MUSE_ATTN_KV_HEADS;
constexpr int kHeadDim = MUSE_ATTN_HEAD_DIM;
constexpr int kRowBytes = kNumKvHeads * kHeadDim;
constexpr int kRowsPerRequest = kQueryLen * kNumQHeads;
constexpr int kVHeadOffset = kNumQHeads + kNumKvHeads;
constexpr int kGateHeadOffset = kVHeadOffset + kNumKvHeads;
constexpr uint32_t kHalfWarpMask = 0x0000ffffu;
constexpr int kLastLane = 31;
constexpr int kLog2WarpSize = 5;
constexpr float kLog2e = sglang::device::math::log2e;
constexpr float kExp2Max = 126.f;
constexpr float kPLog2 = 8.f;
constexpr float kPScale = 256.f;
static_assert(kPScale == static_cast<float>(1 << static_cast<int>(kPLog2)), "kPScale must be 2^kPLog2");
constexpr float kRescaleThreshold = 0.5f;
constexpr float kInvHeadDim = 1.f / kHeadDim;
constexpr uint32_t kNegInfBits = 0xff800000u;
constexpr uint32_t kE4m3x4One = 0x38383838u;
constexpr uint32_t kPrmtEvenBytes = 0x6420u;
constexpr uint32_t kPrmtOddBytes = 0x7531u;
constexpr int kChunkBytes = 16;
constexpr int kChunksPerRow = kRowBytes / kChunkBytes;
constexpr uint32_t kSmemAlign = 1024u;
constexpr int kRowsPerSwizzle = 8;
constexpr int kBarWarpgroup = 3;
constexpr uint32_t kSmemAddrMask = 0x3FFFFu;
SGL_DEVICE uint32_t desc_lo(uint32_t addr) {
 return ((addr & kSmemAddrMask) >> 4) | (1u << 16);
}
__host__ __device__ constexpr uint32_t desc_hi(uint32_t stride_bytes, uint32_t swizzle) {
 return (stride_bytes >> 4) | (swizzle << 30);
}
constexpr uint32_t kSwizzleNone = 0, kSwizzle128B = 1, kSwizzle64B = 2;
constexpr uint32_t kDescHi128B = desc_hi(1024, kSwizzle128B);
constexpr uint32_t kDescHi64B = desc_hi(512, kSwizzle64B);
SGL_DEVICE uint64_t desc_sw64(uint32_t addr) {
 return ((uint64_t)kDescHi64B << 32) | desc_lo(addr);
}
SGL_DEVICE uint64_t desc_pack(uint32_t lo, uint32_t hi) {
 uint64_t r;
 asm("mov.b64 %0, {%1, %2};" : "=l"(r) : "r"(lo), "r"(hi));
 return r;
}
SGL_DEVICE float bf16_rt(float x) {
 return __bfloat162float(__float2bfloat16_rn(x));
}
SGL_DEVICE float ex2_approx(float x) {
 float y;
 asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
 return y;
}
SGL_DEVICE float sigmoid(float x) {
 return __fdividef(1.f, 1.f + ex2_approx(x * -kLog2e));
}
SGL_DEVICE float neg_inf() {
 return __uint_as_float(kNegInfBits);
}
SGL_DEVICE uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
 uint32_t d;
 asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
 return d;
}
SGL_DEVICE unsigned short cvt_e4m3x2(float lo, float hi) {
 unsigned short d;
 asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(d) : "f"(hi), "f"(lo));
 return d;
}
SGL_DEVICE uint32_t cvt_e4m3x4(float x0, float x1, float x2, float x3) {
 const uint16_t lo = cvt_e4m3x2(x0, x1);
 const uint16_t hi = cvt_e4m3x2(x2, x3);
 uint32_t d;
 asm("mov.b32 %0, {%1, %2};" : "=r"(d) : "h"(lo), "h"(hi));
 return d;
}
SGL_DEVICE uint32_t cvt_e4m3x4(const float* x) {
 return cvt_e4m3x4(x[0], x[1], x[2], x[3]);
}
SGL_DEVICE uint32_t p_fp8(float a, float b, float c, float d) {
 return cvt_e4m3x4(ex2_approx(a), ex2_approx(b), ex2_approx(c), ex2_approx(d));
}
SGL_DEVICE void rope_rotate(float& x0, float& x1, float c, float s) {
 const float a0 = x0;
 const float a1 = x1;
 x0 = a0 * c - a1 * s;
 x1 = a0 * s + a1 * c;
}
SGL_DEVICE float quad_sum(float v) {
 v += __shfl_xor_sync(~0u, v, 1);
 return v + __shfl_xor_sync(~0u, v, 2);
}
SGL_DEVICE float quad_max(float x) {
#pragma unroll
 for (int o = 1; o <= 2; o <<= 1) {
  x = fmaxf(x, __shfl_xor_sync(~0u, x, o));
 }
 return x;
}
SGL_DEVICE void stmatrix_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
 const uint32_t r[4] = {r0, r1, r2, r3};
 stmatrix_x4(addr, r);
}
SGL_DEVICE void reg_fence(float& r) {
 asm volatile("" : "+f"(r)::"memory");
}
template <int N>
SGL_DEVICE void reg_fence(float (&r)[N]) {
#pragma unroll
 for (int i = 0; i < N; ++i) {
  reg_fence(r[i]);
 }
}
template <int N>
SGL_DEVICE void reg_fence(float (&d)[N][4]) {
#pragma unroll
 for (int i = 0; i < 4 * N; ++i) {
  asm volatile("" : "+f"(d[i >> 2][i & 3])::"memory");
 }
}
SGL_DEVICE void warpgroup_sync(int wg) {
 bar_sync<128>(kBarWarpgroup + wg);
}
#define WGMMA_ACC_ROW(i) "+f"(d[i][0]), "+f"(d[i][1]), "+f"(d[i][2]), "+f"(d[i][3])
#define WGMMA_ACC_FLAT(i) "+f"(d[4 * (i)]), "+f"(d[4 * (i) + 1]), "+f"(d[4 * (i) + 2]), "+f"(d[4 * (i) + 3])
#define WGMMA_ACC8(ROW, i) \
 ROW(i), ROW(i + 1), ROW(i + 2), ROW(i + 3), ROW(i + 4), ROW(i + 5), ROW(i + 6), ROW(i + 7)
#define WGMMA_ACC_8X4 WGMMA_ACC8(WGMMA_ACC_ROW, 0)
#define WGMMA_ACC_8X4_E4 WGMMA_ACC_8X4, "+f"(e[0]), "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
#define WGMMA_D0_15 "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15"
#define WGMMA_D16_31 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
#define WGMMA_D32_47 "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47"
#define WGMMA_D48_63 "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
#define WGMMA_D32 WGMMA_D0_15 ", " WGMMA_D16_31
#define WGMMA_D36 WGMMA_D32 ", %32, %33, %34, %35"
#define WGMMA_D64 WGMMA_D32 ", " WGMMA_D32_47 ", " WGMMA_D48_63
#define WGMMA_N72_OP(s) \
 "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {" WGMMA_D36 "}, {%36, %37, %38, %39}, %40, " s ", 1, 1;"
SGL_DEVICE void wgmma_m64n64k32_e4m3_ss(float (&d)[32], uint64_t da, uint64_t db, int scale_d) {
 asm volatile(
   "{ .reg .pred p; setp.ne.b32 p, %34, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {" WGMMA_D32 "}, %32, %33, p, 1, 1; }"
   : WGMMA_ACC8(WGMMA_ACC_FLAT, 0)
   : "l"(da), "l"(db), "r"(scale_d));
}
template <bool ZeroInit = false>
SGL_DEVICE void
wgmma_m64n72k32_e4m3_rs(float (&d)[8][4], float (&e)[4], const uint32_t (&a)[4], uint64_t desc, int scale_d = 1) {
 if constexpr (ZeroInit) {
  asm volatile(
    "{\n.reg .pred p; setp.ne.b32 p, %41, 0;\n" WGMMA_N72_OP("p") "\n}\n"
    : WGMMA_ACC_8X4_E4
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
 } else {
  asm volatile(
    WGMMA_N72_OP("1")
    : WGMMA_ACC_8X4_E4
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
 }
}
SGL_DEVICE void wgmma_m64n128k32_e4m3_ss(float (&d)[16][4], uint64_t da, uint64_t db, int acc) {
 asm volatile(
   "{.reg .pred p; setp.ne.b32 p, %66, 0; wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
   "{" WGMMA_D64 "}, %64, %65, p, 1, 1;}"
   : WGMMA_ACC_8X4, WGMMA_ACC8(WGMMA_ACC_ROW, 8)
   : "l"(da), "l"(db), "r"(acc));
}
SGL_DEVICE void wgmma_m64n64k32_e4m3_rs(float (&d)[8][4], const uint32_t (&a)[4], uint64_t db) {
 asm volatile(
   "{.reg .pred p; setp.ne.b32 p, %37, 0; wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
   "{" WGMMA_D32 "}, {%32, %33, %34, %35}, %36, p, 1, 1;}"
   : WGMMA_ACC_8X4
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
#undef WGMMA_N72_OP
#undef WGMMA_D64
#undef WGMMA_D36
#undef WGMMA_D32
#undef WGMMA_D48_63
#undef WGMMA_D32_47
#undef WGMMA_D16_31
#undef WGMMA_D0_15
#undef WGMMA_ACC_8X4_E4
#undef WGMMA_ACC_8X4
#undef WGMMA_ACC8
#undef WGMMA_ACC_FLAT
#undef WGMMA_ACC_ROW
SGL_DEVICE void wgmma_m64n8k32_e4m3_rs(float (&d)[1][4], const uint32_t (&a)[4], uint64_t db) {
 asm volatile(
   "{.reg .pred p; setp.ne.b32 p, %9, 0; wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
   "{%0, %1, %2, %3}, {%4, "
   "%5, %6, %7}, %8, p, 1, 1;}"
   : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(1));
}
}
namespace muse_attn_fused {
namespace decode {
constexpr int kTileKeys = 64;
constexpr int kLog2TileKeys = 6;
static_assert(1 << kLog2TileKeys == kTileKeys, "tile keys must be a power of two");
constexpr int kLog2RowBytes = 7;
static_assert(1 << kLog2RowBytes == kRowBytes, "row bytes must be a power of two");
constexpr int kStageBytes = kTileKeys * kRowBytes;
constexpr int kVtBytes = kTileKeys * kHeadDim;
constexpr int kVtTileBytes = kVtBytes + kTileKeys * 8;
constexpr int kLog2WarpgroupThreads = 7;
constexpr int kWarpgroupThreads = 1 << kLog2WarpgroupThreads;
constexpr int kWarpsPerCta = 8;
constexpr int kLog2QChunksPerRow = 7;
constexpr int kQChunksPerRow = 1 << kLog2QChunksPerRow;
constexpr int kLog2HalfRowChunks = kLog2QChunksPerRow - 1;
constexpr int kHalfRowChunks = 1 << kLog2HalfRowChunks;
constexpr int kTidCacheLoc = 16;
constexpr float kRowSumScale = 0.25f;
enum class Mode : int {
 kSplitKv = MUSE_ATTN_PATH_SPLIT_KV,
 kPipeline = MUSE_ATTN_PATH_PIPELINE,
 kTail = MUSE_ATTN_PATH_TAIL,
};
constexpr int kSmemPad = 1024;
constexpr int kQHeadBytes = 4096;
struct Params {
 const __nv_bfloat16* qkv;
 const int* page_table;
 uint8_t* k_cache;
 uint8_t* v_cache;
 int batch, page_stride, window, n_splits;
 int qkv_stride;
 float scale_log2;
 const int* cache_seqlens;
 const int64_t* positions;
 const float* cos_sin;
 const int64_t* cache_loc;
 float eps;
 __nv_bfloat16* out;
 float* o_part;
 float* l_part;
 int balanced;
};
template <int L, int Stages, int IndexSlots>
struct SharedStorage {
 uint8_t k[Stages * kStageBytes];
 uint8_t v[Stages * kStageBytes];
 int tile_pages[2 * IndexSlots * kTileKeys];
 alignas(1024) uint8_t q_fp8[kNumKvHeads * L * (kNumQHeads / kNumKvHeads) * kHeadDim];
 union {
  struct {
   alignas(1024) uint8_t vt_tiles[4 * kVtTileBytes];
  };
  struct {
   __nv_bfloat16 q_bf16[L * kNumQHeads * kHeadDim];
   __nv_bfloat16 new_kv_bf16[L * 2 * kNumKvHeads * kHeadDim];
  };
 };
 uint8_t new_k_fp8[L * kRowBytes];
 uint8_t new_v_fp8[L * kRowBytes];
 float rope_cos[L * kHeadDim / 2];
 float rope_sin[L * kHeadDim / 2];
 int64_t new_slots[L];
};
template <int L, Mode MODE>
struct SplitKvLaunch {
 static constexpr bool kOneTile = MODE == Mode::kTail;
 static constexpr bool kSpeculative = MODE != Mode::kSplitKv;
 static constexpr bool kHeadSplit = !kSpeculative || kOneTile;
 static constexpr bool kTwoWarpgroups = !kHeadSplit;
 static constexpr int kThreads = kTwoWarpgroups ? 256 : 128;
 static constexpr int kMinBlocks = 2;
 static constexpr int kGridZ = kHeadSplit ? kNumKvHeads : 1;
 static constexpr int kStages = kOneTile ? 2 : (kSpeculative ? 4 : 3);
 static constexpr int kIndexSlots = kSpeculative && !kOneTile ? 8 : 4;
 static_assert(kIndexSlots > kStages && (kIndexSlots & (kIndexSlots - 1)) == 0, "page-index ring");
 using Storage = SharedStorage<L, kStages, kIndexSlots>;
 static constexpr size_t kSmemBytes = sizeof(Storage) + kSmemPad;
};
struct KeyRange {
 int seq;
 int key_lo;
 int n_keys;
 int n_tiles;
};
SGL_DEVICE KeyRange key_range(int cache_seqlen, int q_len, int window) {
 const int seq = cache_seqlen - q_len;
 const int key_lo = window ? max(0, seq + 1 - window) : 0;
 const int n_keys = seq + q_len - key_lo;
 return KeyRange{seq, key_lo, n_keys, (n_keys + kTileKeys - 1) >> kLog2TileKeys};
}
SGL_DEVICE int split_chunk(int n_tiles, int n_splits) {
 return ((n_tiles + n_splits - 1) / n_splits) << kLog2TileKeys;
}
SGL_DEVICE int tail_slot(const KeyRange& r, int q_len) {
 return (r.n_keys - q_len + kTileKeys - 1) >> kLog2TileKeys;
}
template <int Count, int Threads, class F>
SGL_DEVICE void strided_for(int tid, F&& f) {
#pragma unroll
 for (int e0 = 0; e0 < Count; e0 += Threads) {
  const int e = e0 + tid;
  if ((Count % Threads) == 0 || e < Count) {
   f(e);
  }
 }
}
SGL_DEVICE uint8_t* cache_row(uint8_t* base, int64_t row, int col) {
 return base + ((uint64_t)row << kLog2RowBytes) + col;
}
SGL_DEVICE uint32_t valid_page(uint32_t page) {
 return (int)page < 0 ? 0u : page;
}
}
}
namespace muse_attn_fused {
namespace verify {
struct VerifyParams {
 const __nv_bfloat16* qkv;
 const int *cache_seqlens, *page_table;
 const int64_t* cache_loc;
 uint8_t *k_cache, *v_cache, *q_scratch;
 float *o_part, *l_part;
 __nv_bfloat16* out;
 int qkv_stride, page_stride, q_len;
 float eps, scale_log2, p_scale;
 int batch, ctas, seg_cost;
 int slot_stride, n_splits, window, balanced, tail;
};
constexpr int kAppendThreads = kGateHeadOffset * 32;
SGL_DEVICE int swizzle_offset(int row, int byte) {
 return row * kRowBytes + ((((byte >> 4) ^ row) & (kRowsPerSwizzle - 1)) << 4) + (byte & (kChunkBytes - 1));
}
template <int Pairs>
SGL_DEVICE void rms_norm(float (&x)[2 * Pairs], float eps) {
 float sumsq = x[0] * x[0];
#pragma unroll
 for (int i = 1; i < 2 * Pairs; ++i) {
  sumsq += x[i] * x[i];
 }
#pragma unroll
 for (int o = 16 / Pairs; o; o >>= 1) {
  sumsq += __shfl_xor_sync(~0u, sumsq, o);
 }
 const float rstd = rsqrtf(sumsq * kInvHeadDim + eps);
#pragma unroll
 for (int i = 0; i < 2 * Pairs; ++i) {
  x[i] *= rstd;
 }
}
struct SegmentScan {
 int seq, tiles, unit0, units_per_cta;
};
template <int TileKeys>
SGL_DEVICE SegmentScan scan_segments(const VerifyParams& args) {
 const int lane = static_cast<int>(threadIdx.x & 31);
 const int live = lane < args.batch;
 const int seq = live ? __ldg(args.cache_seqlens + lane) - args.q_len : 0;
 const int tiles = live ? (seq + args.q_len + TileKeys - 1) / TileKeys : 0;
 const int cost = live ? args.seg_cost + tiles : 0;
 const int cost_end = inclusive_sum(cost, lane);
 return SegmentScan{
   seq,
   tiles,
   cost_end - cost,
   (__shfl_sync(~0u, cost_end, kLastLane) + args.ctas - 1) / args.ctas,
 };
}
struct CtaPlan {
 unsigned mask;
 int seq, first_tile_index, n_seg_tiles, job_base, n_jobs;
};
template <int TileKeys>
SGL_DEVICE CtaPlan plan_cta(const VerifyParams& args, int cta_index) {
 const SegmentScan scan = scan_segments<TileKeys>(args);
 const int lane = static_cast<int>(threadIdx.x & 31);
 const int unit_lo = cta_index * scan.units_per_cta;
 const int unit_first = scan.unit0;
 const int first_tile_index = max(0, unit_lo - unit_first);
 const int n_seg_tiles = max(0, min(scan.tiles, unit_lo + scan.units_per_cta - unit_first) - first_tile_index);
 const int tiles_end = inclusive_sum(n_seg_tiles, lane);
 return CtaPlan{
   __ballot_sync(~0u, n_seg_tiles > 0),
   scan.seq,
   first_tile_index,
   n_seg_tiles,
   tiles_end - n_seg_tiles,
   __shfl_sync(~0u, tiles_end, kLastLane),
 };
}
SGL_DEVICE int next_segment(unsigned mask, int seg) {
 const unsigned rest = mask & ~((2u << seg) - 1u);
 return (rest != 0u) ? __ffs(static_cast<int>(rest)) - 1 : -1;
}
SGL_DEVICE int2 segment_slots(const VerifyParams& args, int b) {
 const SegmentScan scan = scan_segments<128>(args);
 const unsigned unit_first = (unsigned)__shfl_sync(~0u, scan.unit0, b);
 const unsigned units_per_cta = (unsigned)scan.units_per_cta;
 const unsigned cta0 = unit_first / units_per_cta;
 return make_int2(
   (int)(cta0 + (unsigned)b),
   (int)((unit_first + (unsigned)__shfl_sync(~0u, scan.tiles, b) - 1u) / units_per_cta - cta0 + 1u));
}
template <int Stages, int TileKeys, int Threads>
struct KvGather {
 static constexpr int kRowsPerPass = Threads / kChunksPerRow, kPasses = TileKeys / kRowsPerPass,
            kTileBytes = TileKeys * 2 * kRowBytes;
 static_assert(Stages >= 2 && TileKeys % kRowsPerPass == 0 && TileKeys <= Threads, "gather stages");
 const uint8_t *k_cache, *v_cache;
 const int *req_pages, *page_ring;
 uint32_t ring_addr, index_addr;
 int key_begin, key_end, n_tiles, tid, ring0;
 SGL_DEVICE void copy_pages(int tile) const {
  const int key = key_begin + tile * TileKeys + tid;
  const int key_safe = key < key_end ? key : key_begin;
  if (tid < TileKeys && tile < n_tiles) {
   cp_async_ca_4_zfill(
     index_addr + (((tile + ring0) % Stages) * TileKeys + tid) * 4, req_pages + key_safe, key < key_end ? 4 : 0);
  }
 }
 SGL_DEVICE void load_pages(int tile, int (&pages)[kPasses]) const {
#pragma unroll
  for (int j = 0; j < kPasses; ++j) {
   pages[j] = page_ring[((tile + ring0) % Stages) * TileKeys + chunk_row() + kRowsPerPass * j];
  }
 }
 SGL_DEVICE int chunk_row() const {
  return (int)((unsigned)tid / kChunksPerRow);
 }
 SGL_DEVICE int chunk_col() const {
  return (int)((unsigned)tid % kChunksPerRow) * kChunkBytes;
 }
 SGL_DEVICE void copy_kv(int tile, const int (&pages)[kPasses]) const {
  const int row_key = key_begin + tile * TileKeys + chunk_row();
  const int rows_left = tile < n_tiles ? key_end - row_key : 0;
  const uint8_t* k_src = k_cache + chunk_col();
  const uint8_t* v_src = v_cache + chunk_col();
  const uint32_t dst0 = ring_addr + ((tile + ring0) % Stages) * kTileBytes + swizzle_offset(chunk_row(), chunk_col());
#pragma unroll
  for (int j = 0; j < kPasses; ++j) {
   const bool in_range = kRowsPerPass * j < rows_left;
   const uint32_t page_offset = in_range ? (uint32_t)max(pages[j], 0) * (uint32_t)kRowBytes : 0u;
   const uint32_t dst_row = dst0 + kRowsPerPass * j * kRowBytes;
   cp_async_cg_16_zfill(dst_row, k_src + page_offset, in_range ? 16 : 0);
   cp_async_cg_16_zfill(dst_row + TileKeys * kRowBytes, v_src + page_offset, in_range ? 16 : 0);
  }
 }
};
template <int Stages, int TileKeys, int Threads>
SGL_DEVICE KvGather<Stages, TileKeys, Threads> make_gather(
  const VerifyParams& args,
  int b,
  int key_begin,
  int key_end,
  int n_tiles,
  uint32_t ring_addr,
  const uint8_t* ring_smem,
  int ring0) {
 constexpr int kTileBytes = KvGather<Stages, TileKeys, Threads>::kTileBytes;
 return KvGather<Stages, TileKeys, Threads>{
   args.k_cache,
   args.v_cache,
   args.page_table + (size_t)b * args.page_stride,
   reinterpret_cast<const int*>(ring_smem + (Stages * kTileBytes)),
   ring_addr,
   ring_addr + Stages * kTileBytes,
   key_begin,
   key_end,
   n_tiles,
   (int)threadIdx.x,
   ring0,
 };
}
__global__ void __launch_bounds__(kAppendThreads) qk_norm_append_kv(VerifyParams args) {
 PDLTriggerSecondary<true>();
 const int token = static_cast<int>(blockIdx.x);
 const int row_head = static_cast<int>(threadIdx.x >> 5);
 const int lane = static_cast<int>(threadIdx.x & 31);
 const int64_t slot = row_head >= kNumQHeads ? __ldg(args.cache_loc + token) : 0;
 const size_t cache_off = (size_t)slot * kRowBytes + static_cast<size_t>(2 * lane);
 const uint32_t raw = *reinterpret_cast<const uint32_t*>(
   args.qkv + (size_t)token * args.qkv_stride + (row_head * kHeadDim) + (2 * lane));
 if (row_head >= kVHeadOffset) {
  const size_t v_dst = cache_off + static_cast<size_t>((row_head - kVHeadOffset) * kHeadDim);
  if (slot != 0) {
   *reinterpret_cast<unsigned short*>(args.v_cache + v_dst) = cvt_e4m3x2(bf16_lo(raw), bf16_hi(raw));
  }
  return;
 }
 float x[2] = {bf16_lo(raw), bf16_hi(raw)};
 rms_norm<1>(x, args.eps);
 const unsigned short fp8 = cvt_e4m3x2(bf16_rt(x[0]), bf16_rt(x[1]));
 if (row_head < kNumQHeads) {
  reinterpret_cast<unsigned short*>(args.q_scratch)[((size_t)token * kNumQHeads + row_head) * 32 + lane] = fp8;
 } else if (slot != 0) {
  const size_t k_dst = cache_off + static_cast<size_t>((row_head - kNumQHeads) * kHeadDim);
  *reinterpret_cast<unsigned short*>(args.k_cache + k_dst) = fp8;
 }
}
SGL_DEVICE int split_slots(const VerifyParams& args, int b) {
 const decode::KeyRange keys = decode::key_range(__ldg(args.cache_seqlens + b), args.q_len, args.window);
 if (args.tail != 0) {
  return decode::tail_slot(keys, args.q_len) + 1;
 }
 if (args.balanced != 0 && keys.n_tiles >= args.n_splits) {
  return args.n_splits;
 }
 const int chunk = decode::split_chunk(keys.n_tiles, args.n_splits);
 return (keys.n_keys + chunk - 1) / chunk;
}
constexpr int kMergeThreads = 256, kMergeWarps = kMergeThreads / 32;
template <int Groups>
__global__ void __launch_bounds__(kMergeThreads) merge_states(VerifyParams args) {
 static_assert(Groups >= 2 && Groups <= 2 * kMergeWarps && (Groups & (Groups - 1)) == 0, "slot groups");
 constexpr int kWarpsPerPair = Groups / 2;
 const int warp = static_cast<int>(threadIdx.x >> 5);
 const int part = warp % kWarpsPerPair;
 const int row = static_cast<int>(blockIdx.x) * (kMergeWarps / kWarpsPerPair) + warp / kWarpsPerPair;
 const int token = row >> 4;
 const int q_head = row & 15;
 const int b = token >> 3;
 const int query = token & 7;
 const int lane = static_cast<int>(threadIdx.x & 31);
 const int slot_group = 2 * part + (lane >> 4);
 const int quad = lane & 15;
 const int2 slots = args.n_splits != 0 ? make_int2(b, split_slots(args, b)) : segment_slots(args, b);
 uint2 gate_raw = make_uint2(0u, 0u);
 float gates[4] = {0.f, 0.f, 0.f, 0.f};
 if (lane < 16 && part == 0) {
  gate_raw = *reinterpret_cast<const uint2*>(
    args.qkv + (size_t)token * args.qkv_stride + (kGateHeadOffset * kHeadDim) + (q_head * kHeadDim) + (4 * quad));
  const float gate_logits[4] = {bf16_lo(gate_raw.x), bf16_hi(gate_raw.x), bf16_lo(gate_raw.y), bf16_hi(gate_raw.y)};
#pragma unroll
  for (int c = 0; c < 4; ++c) {
   gates[c] = sigmoid(gate_logits[c]);
  }
 }
 int n_slots = slots.y;
 const unsigned slot_stride = args.slot_stride;
 const size_t base = (size_t)slots.x * 8 * kNumQHeads + static_cast<size_t>(query * kNumQHeads) + q_head;
 const float* l_part = args.l_part + base;
 const float4* o_part = reinterpret_cast<const float4*>(args.o_part) + base * 16 + quad;
 asm volatile("griddepcontrol.wait;"
        : "+l"(o_part),
         "+l"(l_part),
         "+r"(n_slots),
         "+f"(gates[0]),
         "+f"(gates[1]),
         "+f"(gates[2]),
         "+f"(gates[3])::"memory");
 float lsum = 0.f;
 float o[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
 for (int s = slot_group; s < n_slots; s += Groups) {
  const unsigned slot_offset = (unsigned)s * slot_stride;
  const float4 v = o_part[static_cast<size_t>(slot_offset * 16)];
  lsum += l_part[slot_offset];
  o[0] += v.x;
  o[1] += v.y;
  o[2] += v.z;
  o[3] += v.w;
 }
 lsum += __shfl_xor_sync(~0u, lsum, 16);
#pragma unroll
 for (int c = 0; c < 4; ++c) {
  o[c] += __shfl_xor_sync(~0u, o[c], 16);
 }
 if constexpr (kWarpsPerPair > 1) {
  __shared__ float4 red_o[kMergeWarps][16];
  __shared__ float red_l[kMergeWarps];
  if (lane < 16 && part != 0) {
   red_o[warp][quad] = make_float4(o[0], o[1], o[2], o[3]);
   red_l[warp] = lsum;
  }
  __syncthreads();
  if (part != 0) {
   return;
  }
#pragma unroll
  for (int w = 1; w < kWarpsPerPair; ++w) {
   const float4 v = red_o[warp + w][quad];
   lsum += red_l[warp + w];
   o[0] += v.x;
   o[1] += v.y;
   o[2] += v.z;
   o[3] += v.w;
  }
 }
 if (lane >= 16) {
  return;
 }
 const float inv_lsum = lsum > 0.f ? __fdividef(1.f, lsum) : 0.f;
 float sumsq = 0.f;
 float y[4];
#pragma unroll
 for (int c = 0; c < 4; ++c) {
  y[c] = bf16_rt(o[c] * inv_lsum);
  sumsq += y[c] * y[c];
 }
#pragma unroll
 for (int o2 = 8; o2; o2 >>= 1) {
  sumsq += __shfl_xor_sync(kHalfWarpMask, sumsq, o2);
 }
 const float rstd = rsqrtf(sumsq * kInvHeadDim + args.eps);
#pragma unroll
 for (int c = 0; c < 4; ++c) {
  y[c] = y[c] * rstd * gates[c];
 }
 reinterpret_cast<uint2*>(args.out)[((size_t)token * kNumQHeads + q_head) * 16 + quad] =
   make_uint2(bf16x2(y[0], y[1]), bf16x2(y[2], y[3]));
}
}
}
