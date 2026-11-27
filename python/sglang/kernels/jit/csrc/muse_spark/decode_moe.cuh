// Decode-size NVFP4 W4A16 routed experts for Muse Spark, reading Marlin's
// repacked MoE weights in place.
//
// Marlin pads every expert's tokens to an m-block and runs m16 tensor-core
// tiles over them, which at decode (1-8 routes per local expert) spends most of
// its time on padding. Here the weights are the m16 operand ("swap AB"): one
// Marlin tile (16 k x 64 n, 512 B) is exactly one 16-byte load per lane, and
// each of its four 32-bit words is the A fragment of an m16n8k16 MMA over 16
// output channels; the expert's tokens are the n8 operand.
//
// Numerics follow Marlin's NVFP4 path step for step: codes and E4M3 scales are
// expanded to the same bf16 bits as Marlin's (gemm/marlin/dequant.h), with
// fewer ALU instructions since decode is the bottleneck; code * scale is
// one bf16 multiply (exact: 2 x 4 significant bits), products accumulate in
// fp32, and each output is rounded to bf16 before and after the per-expert
// global scale (marlin_template.h `write`). Only the fp32 summation order
// differs from Marlin's, which is fixed here: K is split across the warps of a
// CTA and their partials are added in warp order through shared memory.
//
// Launches: route (map global ids, list each local expert's slots, cut them
// into work items of 8 or 16 routes), gemm1 (gate and up tiles of W13 in one
// CTA, SiLU-and-mul in the epilogue), gemm2 (W2). On SM90, experts with more
// than `fat_min_routes` routes go instead to fat_gemm_kernel (gemm1 and gemm2
// again), which decodes each weight once per 64 routes into the register A
// operand of wgmma; the host runs that pair on a second stream beside the
// split-K pair. Grids depend on shapes only, so the path is CUDA-graph safe.
// With kOverlap (SM90), gemm2 need not wait for the whole gemm1 grid: gemm1
// counts the finished column tiles of each work item, and gemm2 starts an item
// once all are in, filling the SMs gemm1's last wave leaves idle. It does so
// only when no fat item runs beside: its waiting CTAs would hold SMs those need.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cstdint>

namespace sglang {

namespace muse_spark {

namespace decode_moe {

// One Marlin tile is 16 (k) x 64 (n) e2m1 codes: 128 words, 32 x uint4.
inline constexpr int kTileK = 16;
inline constexpr int kTileN = 64;
inline constexpr int kTileVecs = kTileK * kTileN / 8 / 4;
// fp32 row stride of the split-K reduction buffer; +4 keeps the MMA-layout
// stores conflict-free.
inline constexpr int kRedStride = kTileN + 4;
inline constexpr int kRouteThreads = 1024;
// The route kernel's slot table lives in dynamic shared memory: up to 16384
// slots (2048 tokens at top-8).
inline constexpr int kRouteMaxSmem = 64 * 1024;
inline constexpr int kMaxLocalExperts = 256;
// Routes per work item: one n8 MMA column block, or two for experts with more
// than 8 routes so their codes are decoded once per 16 routes.
inline constexpr int kItemRoutes = 8;
inline constexpr int kWideItemRoutes = 16;

SGL_DEVICE_HOST constexpr int item_routes(int expert_routes) {
  return expert_routes > kItemRoutes ? kWideItemRoutes : kItemRoutes;
}

// Hot experts (more than `fat_min_routes` routes) go to the wgmma kernel instead, in
// items of up to kFatRoutes routes (its N), so their codes are decoded once per 64.
inline constexpr int kFatRoutes = 64;
inline constexpr int kFatThreads = 128;  // one warpgroup
inline constexpr int kFatStageK = 64;    // k per pipeline stage: one 128-byte bf16 row
inline constexpr int kFatStages = 5;
inline constexpr int kFatTokBytes = kFatRoutes * kFatStageK * 2;
inline constexpr int kFatChunkTiles = kFatStageK / kTileK;
inline constexpr int kFatTileBytes = kFatChunkTiles * (kTileVecs * 16 + kTileN);  // one n-tile's codes + scales

/// Ring stage: the routes' [64][128 B] activations, then `tiles` n-tiles' codes
/// and scales, rounded up to the swizzle's 1 KB atom.
SGL_DEVICE_HOST constexpr int fat_stage_bytes(int tiles) {
  return (kFatTokBytes + tiles * kFatTileBytes + 1023) / 1024 * 1024;
}

/// \brief Expand one word of Marlin-packed e2m1 codes into the four bf16x2
/// registers dequant.h (kFE2M1f, bf16) produces: `out[j]` holds nibbles j and
/// j + 4, as sign at bit 15 and exponent/mantissa at bits 8..6 (code * 2^-126;
/// Marlin's scales carry the bias). Same bits as Marlin, but each register is
/// mask, multiply, mask: the multiply places the sign and the magnitude at once
/// and runs on the FMA pipe instead of the busier ALU pipe.
///
/// kDecodeOrder: the word's bits were permuted at load time (to_decode_order in
/// muse_spark_decode_moe.py) so that each register is a shift and a mask of the
/// word (one needs two of each): 9 instructions per word instead of 13.
template <bool kDecodeOrder>
SGL_DEVICE void e2m1x8_to_bf16(uint32_t q, uint32_t (&out)[4]) {
  constexpr uint32_t kKeep = 0x81C081C0u;
  if constexpr (kDecodeOrder) {
    out[0] = q & kKeep;
    out[1] = (q * 16u) & kKeep;
    out[2] = __funnelshift_l(q, q, 10) & kKeep;
    out[3] = ((q * 64u) & 0x80C080C0u) | ((q >> 2) & 0x01000100u);
  } else {
    const uint32_t q8 = q >> 8;
    out[0] = ((q & 0x000F000Fu) * 0x1040u) & kKeep;
    out[1] = ((q & 0x00F000F0u) * 0x0104u) & kKeep;
    out[2] = ((q8 & 0x000F000Fu) * 0x1040u) & kKeep;
    out[3] = ((q8 & 0x00F000F0u) * 0x0104u) & kKeep;
  }
}

/// \brief Marlin's processed-E4M3 scales -> bf16, the bits of dequant.h
/// `dequant_fp8_scales` (kFE4M3fn, bf16): bytes 0, 2 (`odd = false`) or 1, 3,
/// each as bit 7 -> 14 and bits 6..0 -> 10..4, with multiplies in place of
/// shifts as in `e2m1x8_to_bf16`. kDecodeOrder: the scale word's bits were
/// permuted at load time like the codes.
template <bool kDecodeOrder>
SGL_DEVICE uint32_t scale_pair_to_bf16(uint32_t q, bool odd) {
  if constexpr (kDecodeOrder) {
    return odd ? (__funnelshift_l(q, q, 8) & 0x07B007B0u) | ((q * 8u) & 0x40404040u) : q & 0x47F047F0u;
  } else {
    const uint32_t q8 = odd ? q >> 8 : q;
    return (q8 & 0x007F007Fu) * 16u + (q8 & 0x00800080u) * 128u;
  }
}

/// \brief Both pairs of `scale_pair_to_bf16`: bytes 0, 2 to `out[0]` and 1, 3 to `out[1]`.
template <bool kDecodeOrder>
SGL_DEVICE void scale_to_bf16(uint32_t q, uint32_t* out) {
  out[0] = scale_pair_to_bf16<kDecodeOrder>(q, false);
  out[1] = scale_pair_to_bf16<kDecodeOrder>(q, true);
}

/// \brief bf16x2 `a` times the low (`kHigh = false`) or high half of `s`.
template <bool kHigh>
SGL_DEVICE uint32_t scale_bf16x2(uint32_t a, uint32_t s) {
  const bf16x2_t& s2 = reinterpret_cast<const bf16x2_t&>(s);
  const bf16x2_t r = __hmul2(reinterpret_cast<const bf16x2_t&>(a), kHigh ? __high2bfloat162(s2) : __low2bfloat162(s2));
  return reinterpret_cast<const uint32_t&>(r);
}

SGL_DEVICE void mma_bf16_16816(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

/// Activations: the read-only path, or an ordinary coherent load for act rows
/// gemm1 may still be writing while an overlapped gemm2 runs.
template <bool kReadOnly>
SGL_DEVICE uint32_t load_act(const uint32_t* ptr) {
  if constexpr (kReadOnly) {
    return __ldg(ptr);
  } else {
    return __ldca(ptr);
  }
}

/// Weights stream through once per work item: keep them out of L1.
SGL_DEVICE uint4 load_weights(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

/// Release-add for the per-item counters: orders this CTA's prior stores
/// (after a __syncthreads) before the count, at GPU scope.
SGL_DEVICE void count_release(int32_t* ptr) {
  asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(ptr) : "memory");
}

/// Spin until `*ptr >= target` with acquire semantics, then sync the CTA so
/// every thread's later loads see what the counted CTAs stored.
SGL_DEVICE void await_count(const int32_t* ptr, int target) {
  if (threadIdx.x == 0) {
    int v;
    while (true) {
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
      if (v >= target) break;
      __nanosleep(64);
    }
  }
  __syncthreads();
}

struct RouteParams {
  const int32_t* __restrict__ topk_ids;    // [num_slots] global expert ids, -1 = dropped
  const int32_t* __restrict__ expert_map;  // [num_global_experts] -> local id or -1; nullptr = identity
  int32_t* __restrict__ local_ids;         // [num_slots]
  int32_t* __restrict__ counts;            // [num_local_experts]
  int32_t* __restrict__ routes;            // [num_local_experts, num_slots] ascending slot ids
  int32_t* __restrict__ items;             // [num_local_experts + num_slots / 8] expert << 16 | first route
  int32_t* __restrict__ num_items;         // [1]
  int32_t* __restrict__ fat_items;         // [num_local_experts + num_slots / kFatRoutes] expert << 16 | first route
  int32_t* __restrict__ num_fat_items;     // [1]
  int32_t* __restrict__ item_done;         // [max_items] zeroed here; see GemmParams::item_done
  int32_t max_items;
  int32_t num_slots;
  int32_t num_local_experts;
  int32_t fat_min_routes;
};

/// \brief One CTA: map ids to local experts, list each expert's slots in
/// ascending order (one warp per expert, ballot compaction), and emit the work
/// items: every 8- or 16-route chunk of every expert, busiest expert first, so
/// the GEMM grids start the experts with the most chunks first. Experts with
/// more than `fat_min_routes` routes get kFatRoutes-route items in `fat_items`
/// instead.
template <bool kUsePDL>
__global__ __launch_bounds__(kRouteThreads) void route_kernel(const RouteParams __grid_constant__ p) {
  using namespace device;
  extern __shared__ int32_t s_local[];  // [num_slots]
  __shared__ int32_t s_count[kMaxLocalExperts];

  PDLWaitPrimary<kUsePDL>();
  for (int i = threadIdx.x; i < p.max_items; i += kRouteThreads)
    p.item_done[i] = 0;
  for (int i = threadIdx.x; i < p.num_slots; i += kRouteThreads) {
    const int32_t id = p.topk_ids[i];
    const int32_t local = id < 0 ? -1 : (p.expert_map != nullptr ? p.expert_map[id] : id);
    s_local[i] = local;
    p.local_ids[i] = local;
  }
  __syncthreads();

  const int lane = threadIdx.x % kWarpThreads;
  for (int e = threadIdx.x / kWarpThreads; e < p.num_local_experts; e += kRouteThreads / kWarpThreads) {
    int32_t* routes = p.routes + static_cast<int64_t>(e) * p.num_slots;
    int n = 0;
    for (int base = 0; base < p.num_slots; base += kWarpThreads) {
      const int i = base + lane;
      const bool hit = i < p.num_slots && s_local[i] == e;
      const uint32_t mask = __ballot_sync(0xffffffffu, hit);
      if (hit) routes[n + __popc(mask & ((1u << lane) - 1))] = i;
      n += __popc(mask);
    }
    if (lane == 0) {
      s_count[e] = n;
      p.counts[e] = n;
    }
  }
  __syncthreads();

  PDLTriggerSecondary<kUsePDL>();
  // Chunks of the expert at each rank, then each expert writes its items at
  // the prefix over the busier ranks.
  __shared__ int32_t s_chunks[kMaxLocalExperts];
  __shared__ int32_t s_fat_chunks[kMaxLocalExperts];
  int32_t rank[(kMaxLocalExperts + kRouteThreads - 1) / kRouteThreads];
  for (int e = threadIdx.x, j = 0; e < p.num_local_experts; e += kRouteThreads, ++j) {
    const int n = s_count[e];
    rank[j] = 0;
    for (int o = 0; o < p.num_local_experts; ++o)
      rank[j] += s_count[o] > n || (s_count[o] == n && o < e);
    const bool fat = n > p.fat_min_routes;
    s_chunks[rank[j]] = fat ? 0 : (n + item_routes(n) - 1) / item_routes(n);
    s_fat_chunks[rank[j]] = fat ? (n + kFatRoutes - 1) / kFatRoutes : 0;
  }
  __syncthreads();
  for (int e = threadIdx.x, j = 0; e < p.num_local_experts; e += kRouteThreads, ++j) {
    int offset = 0, fat_offset = 0;
    for (int r = 0; r < rank[j]; ++r) {
      offset += s_chunks[r];
      fat_offset += s_fat_chunks[r];
    }
    for (int c = 0; c < s_chunks[rank[j]]; ++c)
      p.items[offset + c] = (e << 16) | (c * item_routes(s_count[e]));
    for (int c = 0; c < s_fat_chunks[rank[j]]; ++c)
      p.fat_items[fat_offset + c] = (e << 16) | (c * kFatRoutes);
    if (rank[j] == p.num_local_experts - 1) {
      *p.num_items = offset + s_chunks[rank[j]];
      *p.num_fat_items = fat_offset + s_fat_chunks[rank[j]];
    }
  }
}

struct GemmParams {
  const bf16_t* __restrict__ act;           // gemm1: hidden [T, K]; gemm2: SiLU output [num_slots, K]
  const uint4* __restrict__ weight;         // Marlin tiles [E, K / 16, n_w * 2] int32
  const uint8_t* __restrict__ scale;        // Marlin-processed E4M3 [E, K / 16, n_w]
  const bf16_t* __restrict__ global_scale;  // Marlin-processed [E]
  const int32_t* __restrict__ counts;
  const int32_t* __restrict__ routes;
  const int32_t* __restrict__ items;
  const int32_t* __restrict__ num_items;
  // Overlap only (else unused, and nullptr for the fat kernels): gemm1 adds 1
  // per finished (column tile, item); gemm2 reads an item's act rows once its
  // count reaches K / 64. Overlap is on when *num_side_items (fat items) is 0.
  int32_t* __restrict__ item_done;
  const int32_t* __restrict__ num_side_items;
  bf16_t* __restrict__ out;  // [num_slots, n_out]
  int32_t num_slots;         // also the routes row stride
  int32_t act_row_div;       // slot -> act row: gemm1 topk, gemm2 1
};

/// \brief A fragment of one Marlin word (16 columns x 16 k) times its scales
/// `sf` (scale_to_bf16 output for that word); see `dequant_tile`.
template <bool kDecodeOrder>
SGL_DEVICE void dequant_word(uint32_t word, uint32_t sf, uint32_t (&a)[4]) {
  uint32_t v[4];
  e2m1x8_to_bf16<kDecodeOrder>(word, v);
  a[0] = scale_bf16x2<false>(v[0], sf);
  a[1] = scale_bf16x2<true>(v[2], sf);
  a[2] = scale_bf16x2<false>(v[1], sf);
  a[3] = scale_bf16x2<true>(v[3], sf);
}

/// \brief Dequantize one Marlin tile held by a lane (16 B of codes, 8 B of
/// scales) into the A fragments of its four m16n8k16 MMAs. Word w holds channels
/// 16w + g (nibbles 0, 4, 1, 5) and 16w + g + 8 (nibbles 2, 6, 3, 7) at
/// k = 2t, 2t + 1, 2t + 8, 2t + 9; each code is multiplied by its scale in bf16
/// as Marlin does (exact: 2 x 4 significant bits).
template <bool kDecodeOrder>
SGL_DEVICE void dequant_tile(const uint4& codes, const uint2& scales, uint32_t (&a)[4][4]) {
  // sf[w] = (scale of channel 16w + g, scale of channel 16w + g + 8).
  uint32_t sf[4];
  scale_to_bf16<kDecodeOrder>(scales.x, sf);
  scale_to_bf16<kDecodeOrder>(scales.y, sf + 2);
  dequant_word<kDecodeOrder>(codes.x, sf[0], a[0]);
  dequant_word<kDecodeOrder>(codes.y, sf[1], a[1]);
  dequant_word<kDecodeOrder>(codes.z, sf[2], a[2]);
  dequant_word<kDecodeOrder>(codes.w, sf[3], a[3]);
}

/// \brief Park an MMA C fragment (channels 16w + g, + 8 x tokens 2t, 2t + 1)
/// as fp32 rows `red[token][channel]`.
SGL_DEVICE void stash_tile(float* red, const float (&acc)[4][4], int g, int t) {
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    float* c = red + 2 * t * kRedStride + 16 * w + g;
    c[0] = acc[w][0];
    c[kRedStride] = acc[w][1];
    c[8] = acc[w][2];
    c[kRedStride + 8] = acc[w][3];
  }
}

/// \brief Finish `num_tokens` routes from stashed fp32 rows laid out as
/// [group][part][kRows][kRedStride]: sum the parts in order, round like
/// Marlin's epilogue (bf16, then times the bf16 global scale), and for the
/// gated GEMM apply the SiLU-and-mul kernel's math. Thread `idx` of `stride`.
template <int kGroups, int kParts, int kRows>
SGL_DEVICE void finish_rows(
    const float* red,
    int num_tokens,
    const int32_t* routes,
    uint32_t gscale,
    bf16_t* out,
    int n_out,
    int col0,
    int idx,
    int stride) {
  for (int i = idx; i < num_tokens * (kTileN / 2); i += stride) {
    const int tok = i / (kTileN / 2);
    const int col = (i % (kTileN / 2)) * 2;
    float2 sum[kGroups];
#pragma unroll
    for (int grp = 0; grp < kGroups; ++grp) {
      sum[grp] = make_float2(0.0f, 0.0f);
#pragma unroll
      for (int s = 0; s < kParts; ++s) {
        const float2 v = *reinterpret_cast<const float2*>(red + ((grp * kParts + s) * kRows + tok) * kRedStride + col);
        sum[grp].x += v.x;
        sum[grp].y += v.y;
      }
    }
    const bf16x2_t& gs = reinterpret_cast<const bf16x2_t&>(gscale);
    bf16x2_t res = __hmul2(__float22bfloat162_rn(sum[0]), gs);
    if constexpr (kGroups == 2) {
      const float2 gate = __bfloat1622float2(res);
      const float2 up = __bfloat1622float2(__hmul2(__float22bfloat162_rn(sum[1]), gs));
      // activation.cuh apply_activation_f32<kSiLU>, same expression and flags.
      res = __floats2bfloat162_rn(gate.x / (1.0f + expf(-gate.x)) * up.x, gate.y / (1.0f + expf(-gate.y)) * up.y);
    }
    *reinterpret_cast<bf16x2_t*>(out + static_cast<int64_t>(routes[tok]) * n_out + col0 + col) = res;
  }
}

/**
 * \brief One CTA computes a 64-column output tile (grid x) for one work item
 * (8 or 16 routes of one expert); grid row y takes items y, y + gridDim.y, ...
 * Rows past the live items exit; they launch last.
 *
 * K is split across the warps; each warp streams its Marlin tiles through
 * registers with two batches in flight, and the partials meet in shared memory
 * in warp order. An expert with more routes has more items, which re-read its
 * tiles (mostly from L2: its items are adjacent) and decode them again.
 *
 * Overlap (kOverlap and no fat items): gemm1 lets gemm2 launch once all its
 * CTAs have started, so gemm2's waiting CTAs cannot starve it. gemm2 then
 * skips the grid wait: route's tables are complete (gemm1 triggers after its
 * own wait on route), and it waits per item for its act rows (`item_done`).
 *
 * \tparam kK      reduction size.
 * \tparam kNW     weight columns (gemm1: gate and up, 2 * n_out).
 * \tparam kWarps  warps per CTA (gated: half run the gate tile, half the up tile).
 * \tparam kUnroll Marlin tiles per register batch.
 * \tparam kGated  gemm1: gate tile n and up tile n + n_out / 64, SiLU(gate) * up.
 * \tparam kOverlap gemm1 -> gemm2 per-item overlap is allowed (needs PDL).
 * \tparam kDecodeOrder the weights' words are in decode order (e2m1x8_to_bf16).
 */
template <int kK, int kNW, int kWarps, int kUnroll, bool kGated, bool kOverlap, bool kDecodeOrder, bool kUsePDL>
// Streaming needs ~24 resident warps per SM; cap registers so the two-block
// path does not cost the one-block path that occupancy.
__global__
__launch_bounds__(kWarps* device::kWarpThreads, 24 / kWarps) void gemm_kernel(const GemmParams __grid_constant__ p) {
  using namespace device;
  constexpr int kGroups = kGated ? 2 : 1;
  constexpr int kSplit = kWarps / kGroups;  // warps per weight tile column
  constexpr int kNOut = kNW / kGroups;
  constexpr int kKTiles = kK / kTileK;
  constexpr int kWarpTiles = kKTiles / kSplit;
  // Tile (kt, n) of an expert sits at (kt * n_tiles + n) * kTileVecs and lane l
  // owns its l-th uint4; the tile's 64 scale bytes sit at kt * kNW + n * 64.
  constexpr int kWStride = kNW / kTileN * kTileVecs;  // uint4 per k tile
  constexpr int kSStride = kNW / 8;                   // uint2 per k tile
  static_assert(kWarps % kGroups == 0 && kKTiles % kSplit == 0 && kNOut % kTileN == 0);
  static_assert(kWarpTiles % (2 * kUnroll) == 0);
  extern __shared__ float s_red[];  // [group][split][16][kRedStride] partials

  // gemm2 may read route's output before its wait; see the overlap note above.
  if constexpr (kGated) PDLWaitPrimary<kUsePDL>();
  const bool overlap = kOverlap && *p.num_side_items == 0;
  if constexpr (kGated) {
    if (overlap) PDLTriggerSecondary<kUsePDL>();
  } else {
    if (!overlap) PDLWaitPrimary<kUsePDL>();
  }
  const int num_items = *p.num_items;
  if (static_cast<int>(blockIdx.y) >= num_items) return;

  const int warp = threadIdx.x / kWarpThreads;
  const int lane = threadIdx.x % kWarpThreads;
  const int g = lane / 4;  // MMA groupID: output channel (A row) / token (B column)
  const int t = lane % 4;  // MMA threadID_in_group
  const int split = warp % kSplit;
  const int n_tile = blockIdx.x + (warp / kSplit) * (kNOut / kTileN);

  for (int item = blockIdx.y; item < num_items; item += gridDim.y) {
    const int expert = p.items[item] >> 16;
    const int first = p.items[item] & 0xFFFF;
    const int expert_routes = p.counts[expert];
    const int count = min(item_routes(expert_routes), expert_routes - first);
    const int32_t* routes = p.routes + static_cast<int64_t>(expert) * p.num_slots + first;
    const uint32_t gscale = reinterpret_cast<const uint16_t*>(p.global_scale)[expert] * 0x10001u;
    if (!kGated && overlap) await_count(p.item_done + item, kK / kTileN);

    // This warp owns k tiles [split * kWarpTiles, + kWarpTiles) for kBlocks n8
    // route blocks. Lane l needs the scales of channels 16w + g and 16w + g + 8:
    // the eight bytes at 8g of the tile's Marlin-permuted 64. Columns past
    // `count` reuse route 0; they are never stored.
    auto run = [&]<int kBlocks>() {
      // Same registers per batch whatever the route blocks.
      constexpr int kU = kUnroll / kBlocks;
      static_assert(kU >= 1 && kUnroll % kBlocks == 0);
      const int kt0 = split * kWarpTiles;
      const uint4* w_ptr =
          p.weight + (static_cast<int64_t>(expert) * kKTiles + kt0) * kWStride + n_tile * kTileVecs + lane;
      const uint2* s_ptr =
          reinterpret_cast<const uint2*>(p.scale + (static_cast<int64_t>(expert) * kKTiles + kt0) * kNW) +
          n_tile * (kTileN / 8) + g;
      const uint32_t* x_ptr[kBlocks];
#pragma unroll
      for (int b = 0; b < kBlocks; ++b) {
        const int r = b * 8 + g;
        x_ptr[b] = reinterpret_cast<const uint32_t*>(p.act) +
                   static_cast<int64_t>(routes[r < count ? r : 0] / p.act_row_div) * (kK / 2) + kt0 * (kTileK / 2) + t;
      }
      struct Batch {
        uint4 w[kU];
        uint2 s[kU];
        uint32_t x[kU][kBlocks][2];
      };
      auto load = [&](Batch& bt) {
#pragma unroll
        for (int u = 0; u < kU; ++u) {
          bt.w[u] = load_weights(w_ptr + u * kWStride);
          bt.s[u] = __ldg(s_ptr + u * kSStride);
#pragma unroll
          for (int b = 0; b < kBlocks; ++b) {
            bt.x[u][b][0] = load_act<kGated || !kOverlap>(x_ptr[b] + u * (kTileK / 2));
            bt.x[u][b][1] = load_act<kGated || !kOverlap>(x_ptr[b] + u * (kTileK / 2) + 4);
          }
        }
        w_ptr += kU * kWStride;
        s_ptr += kU * kSStride;
#pragma unroll
        for (int b = 0; b < kBlocks; ++b)
          x_ptr[b] += kU * (kTileK / 2);
      };
      float acc[kBlocks][4][4] = {};
      auto consume = [&](const Batch& bt) {
#pragma unroll
        for (int u = 0; u < kU; ++u) {
          uint32_t a[4][4];
          dequant_tile<kDecodeOrder>(bt.w[u], bt.s[u], a);
#pragma unroll
          for (int w = 0; w < 4; ++w)
#pragma unroll
            for (int b = 0; b < kBlocks; ++b)
              mma_bf16_16816(acc[b][w], a[w], bt.x[u][b][0], bt.x[u][b][1]);
        }
      };
      // Two batches in registers: one loads while the other is consumed.
      Batch even, odd;
      load(even);
      for (int it = 0; it < kWarpTiles / kU; it += 2) {
        load(odd);
        consume(even);
        if (it + 2 < kWarpTiles / kU) load(even);
        consume(odd);
      }
#pragma unroll
      for (int b = 0; b < kBlocks; ++b)
        stash_tile(s_red + (warp * kBlocks + b) * 8 * kRedStride, acc[b], g, t);
      __syncthreads();
      finish_rows<kGroups, kSplit, kBlocks * 8>(
          s_red, count, routes, gscale, p.out, kNOut, blockIdx.x * kTileN, threadIdx.x, kWarps * kWarpThreads);
      __syncthreads();
      if (kGated && overlap && threadIdx.x == 0) count_release(p.item_done + item);
    };
    if (count > kItemRoutes) {
      run.template operator()<2>();
    } else {
      run.template operator()<1>();
    }
  }
  PDLTriggerSecondary<kUsePDL>();
}

SGL_DEVICE uint32_t smem_addr(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

SGL_DEVICE void cp_async_16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}

SGL_DEVICE void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int kPending>
SGL_DEVICE void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(kPending) : "memory");
}

SGL_DEVICE void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}

SGL_DEVICE void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

template <int kPending>
SGL_DEVICE void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(kPending) : "memory");
}

/// \brief wgmma shared-memory descriptor of a K-major bf16 tile stored as
/// 128-byte rows with the 128-byte swizzle (8-row, 1 KB atoms).
SGL_DEVICE uint64_t swizzle128_desc(uint32_t addr) {
  return static_cast<uint64_t>((addr & 0x3FFFF) >> 4) | (uint64_t{1} << 16) | (uint64_t{1024 >> 4} << 32) |
         (uint64_t{1} << 62);
}

/// \brief d (64 x kN fp32) += a (64 x 16 bf16, registers) * b (16 x kN bf16,
/// `desc`). Each warp's a fragment is the m16n8k16 A fragment of its 16 rows.
template <int kN>
SGL_DEVICE void wgmma_rs(float (&d)[kN / 2], const uint32_t (&a)[4], uint64_t desc);

template <>
SGL_DEVICE void wgmma_rs<64>(float (&d)[32], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}

template <>
SGL_DEVICE void wgmma_rs<32>(float (&d)[16], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
      "{%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}

template <>
SGL_DEVICE void wgmma_rs<128>(float (&d)[64], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, "
      "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "
      "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, "
      "{%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}

/**
 * \brief Hot-expert GEMM: one warpgroup computes one 64-column output tile for
 * one fat item (up to kFatRoutes routes of one expert); grid row y takes fat items
 * y, y + gridDim.y, ...
 *
 * Swap AB on wgmma: lane word w of a Marlin tile is the A fragment of its
 * columns 16 w .. 16 w + 15, so warp w decodes word w into the 16 rows it owns
 * of an RS-wgmma m64nNk16 (N = 32 or 64 routes), and the routes' activations are
 * the shared B operand, gathered by cp.async into 128-byte-swizzled K-major
 * rows. Weights and activations share a kFatStages ring, refilled two stages
 * behind; the decode of each stage overlaps the previous stage's wgmmas. Decode, fp32
 * accumulation and the epilogue (finish_rows) are those of gemm_kernel, with
 * no split-K.
 *
 * \tparam kGated gemm1: the CTA runs gate tile x and up tile x + n_out / 64 as
 *                two wgmmas; the epilogue writes SiLU(gate) * up.
 * \tparam kDecodeOrder the weights' words are in decode order (e2m1x8_to_bf16).
 */
template <int kK, int kNW, bool kGated, bool kDecodeOrder, bool kUsePDL>
// Two CTAs per SM: capping registers for a third (145 instead of 209 for gemm1)
// measured slower.
__global__ __launch_bounds__(kFatThreads, 2) void fat_gemm_kernel(const GemmParams __grid_constant__ p) {
#if defined(__CUDA_ARCH__) && !(__CUDA_ARCH__ == 900 && defined(__CUDA_ARCH_FEAT_SM90_ALL))
  __trap();  // wgmma needs sm_90a; the host only launches this kernel on SM90.
#else
  using namespace device;
  constexpr int kGroups = kGated ? 2 : 1;
  constexpr int kNOut = kNW / kGroups;
  constexpr int kKTiles = kK / kTileK;
  constexpr int kChunks = kK / kFatStageK;
  constexpr int kStageBytes = fat_stage_bytes(kGroups);
  constexpr int kWStride = kNW / kTileN * kTileVecs;  // uint4 per k tile
  static_assert(kK % kFatStageK == 0 && kChunks >= kFatStages && kNOut % kTileN == 0);
  static_assert(kGroups * kFatRoutes * kRedStride * 4 <= kFatStages * kStageBytes);
  extern __shared__ uint8_t s_raw[];
  uint8_t* smem = s_raw + (1024 - smem_addr(s_raw) % 1024) % 1024;

  PDLWaitPrimary<kUsePDL>();
  const int num_items = *p.num_items;
  if (static_cast<int>(blockIdx.y) >= num_items) return;

  const int tid = threadIdx.x;
  const int warp = tid / kWarpThreads;
  const int lane = tid % kWarpThreads;
  const int g = lane / 4;
  const int t = lane % 4;
  const uint32_t ring = smem_addr(smem);

  for (int item = blockIdx.y; item < num_items; item += gridDim.y) {
    const int expert = p.items[item] >> 16;
    const int first = p.items[item] & 0xFFFF;
    const int count = min(kFatRoutes, p.counts[expert] - first);
    const int32_t* routes = p.routes + static_cast<int64_t>(expert) * p.num_slots + first;
    const uint32_t gscale = reinterpret_cast<const uint16_t*>(p.global_scale)[expert] * 0x10001u;

    auto run = [&]<int kN>() {
      // Thread `tid` copies 16-byte pieces tid + 128 q of each stage's
      // activation tile: route row tid / 8 + 16 q, k chunk tid % 8 (so the same
      // swizzle for every q). Rows past `count` repeat route 0; their columns
      // are never stored.
      constexpr int kPieces = kN * kFatStageK * 2 / 16 / kFatThreads;
      const int x_chunk = tid % 8;
      const bf16_t* x_base = p.act + x_chunk * 8;
      int32_t x_row[kPieces];
#pragma unroll
      for (int q = 0; q < kPieces; ++q) {
        const int row = tid / 8 + 16 * q;
        x_row[q] = routes[row < count ? row : 0] / p.act_row_div;
      }
      const uint32_t x_dst = tid / 8 * 128 + ((x_chunk ^ (tid / 8 % 8)) << 4);
      // Thread `tid` copies the 16 code bytes of lane tid % 32 of k tile
      // tid / 32 of each group's n-tile, and 16 scale bytes for tid < 16.
      const int64_t expert_tiles = static_cast<int64_t>(expert) * kKTiles;
      const uint4* w_src[kGroups];
      const uint8_t* s_src[kGroups];
#pragma unroll
      for (int grp = 0; grp < kGroups; ++grp) {
        const int n_tile = blockIdx.x + grp * (kNOut / kTileN);
        w_src[grp] = p.weight + (expert_tiles + tid / 32) * kWStride + n_tile * kTileVecs + lane;
        s_src[grp] = p.scale + (expert_tiles + tid / 4 % kFatChunkTiles) * kNW + n_tile * kTileN + tid % 4 * 16;
      }
      auto issue = [&](int chunk) {
        const uint32_t st = ring + (chunk % kFatStages) * kStageBytes;
#pragma unroll
        for (int q = 0; q < kPieces; ++q)
          cp_async_16(st + x_dst + q * 16 * 128, x_base + static_cast<int64_t>(x_row[q]) * kK + chunk * kFatStageK);
#pragma unroll
        for (int grp = 0; grp < kGroups; ++grp) {
          const uint32_t wst = st + kFatTokBytes + grp * kFatTileBytes;
          cp_async_16(wst + tid * 16, w_src[grp] + chunk * kFatChunkTiles * kWStride);
          if (tid < 4 * kFatChunkTiles)
            cp_async_16(
                wst + kFatChunkTiles * kTileVecs * 16 + tid * 16,
                s_src[grp] + static_cast<int64_t>(chunk * kFatChunkTiles) * kNW);
        }
      };

      float acc[kGroups][kN / 2];
#pragma unroll
      for (int grp = 0; grp < kGroups; ++grp)
#pragma unroll
        for (int i = 0; i < kN / 2; ++i)
          acc[grp][i] = 0.0f;
#pragma unroll
      for (int s = 0; s < kFatStages - 2; ++s) {
        issue(s);
        cp_async_commit();
      }
      // One wgmma group per stage, decoded while the previous stage's group
      // runs (its fragments in the other register set). Refills go two stages
      // behind the one in use: that group may still be reading its buffer.
      uint32_t a0[kFatChunkTiles][kGroups][4], a1[kFatChunkTiles][kGroups][4];
      auto stage = [&](int chunk, uint32_t(&ac)[kFatChunkTiles][kGroups][4]) {
        cp_async_wait<kFatStages - 3>();
        __syncthreads();
        if (chunk + kFatStages - 2 < kChunks) issue(chunk + kFatStages - 2);
        cp_async_commit();
        const uint8_t* st = smem + (chunk % kFatStages) * kStageBytes;
#pragma unroll
        for (int j = 0; j < kFatChunkTiles; ++j)
#pragma unroll
          for (int grp = 0; grp < kGroups; ++grp) {
            const uint8_t* wst = st + kFatTokBytes + grp * kFatTileBytes;
            const uint32_t word = *reinterpret_cast<const uint32_t*>(wst + j * kTileVecs * 16 + lane * 16 + warp * 4);
            // Word w's scales are pair w % 2 of scale word w / 2 (scale_to_bf16).
            const uint32_t sq = *reinterpret_cast<const uint32_t*>(
                wst + kFatChunkTiles * kTileVecs * 16 + j * kTileN + 8 * g + warp / 2 * 4);
            dequant_word<kDecodeOrder>(word, scale_pair_to_bf16<kDecodeOrder>(sq, warp % 2), ac[j][grp]);
          }
        const uint64_t desc = swizzle128_desc(smem_addr(st));
        wgmma_fence();
#pragma unroll
        for (int j = 0; j < kFatChunkTiles; ++j)
#pragma unroll
          for (int grp = 0; grp < kGroups; ++grp)
            wgmma_rs<kN>(acc[grp], ac[j][grp], desc + 2 * j);
        wgmma_commit();
        wgmma_wait<1>();
      };
      static_assert(kChunks % 2 == 0);
      for (int chunk = 0; chunk < kChunks; chunk += 2) {
        stage(chunk, a0);
        stage(chunk + 1, a1);
      }
      wgmma_wait<0>();
      cp_async_wait<0>();
      __syncthreads();

      // acc[grp][4 j + {0, 1, 2, 3}]: column 16 warp + g (+ 8 for 2, 3) of the
      // group's tile, routes 8 j + 2 t (+ 1 for 1, 3).
      float* red = reinterpret_cast<float*>(smem);
#pragma unroll
      for (int grp = 0; grp < kGroups; ++grp)
#pragma unroll
        for (int j = 0; j < kN / 8; ++j) {
          float* c = red + (grp * kFatRoutes + 8 * j + 2 * t) * kRedStride + 16 * warp + g;
          c[0] = acc[grp][4 * j];
          c[kRedStride] = acc[grp][4 * j + 1];
          c[8] = acc[grp][4 * j + 2];
          c[kRedStride + 8] = acc[grp][4 * j + 3];
        }
      __syncthreads();
      finish_rows<kGroups, 1, kFatRoutes>(
          red, count, routes, gscale, p.out, kNOut, blockIdx.x * kTileN, tid, kFatThreads);
      __syncthreads();
    };
    if (count > 32) {
      run.template operator()<64>();
    } else {
      run.template operator()<32>();
    }
  }
  PDLTriggerSecondary<kUsePDL>();
#endif
}

}  // namespace decode_moe

}  // namespace muse_spark

/// \brief Route kernel launcher; see `decode_moe::route_kernel`.
template <bool kUsePDL>
void muse_spark_decode_moe_route(
    tvm::ffi::TensorView topk_ids,                        // [S] int32
    tvm::ffi::Optional<tvm::ffi::TensorView> expert_map,  // [E_global] int32
    tvm::ffi::TensorView local_ids,                       // [S] int32 (out)
    tvm::ffi::TensorView counts,                          // [E] int32 (out)
    tvm::ffi::TensorView routes,                          // [E, S] int32 (out)
    tvm::ffi::TensorView items,                           // [E + S / 8] int32 (out)
    tvm::ffi::TensorView num_items,                       // [1] int32 (out)
    tvm::ffi::TensorView fat_items,                       // [E + S / 64] int32 (out)
    tvm::ffi::TensorView num_fat_items,                   // [1] int32 (out)
    tvm::ffi::TensorView item_done,                       // [E + S / 8] int32 (out, zeroed)
    int64_t fat_min_routes) {
  using namespace host;
  using namespace muse_spark::decode_moe;
  SymbolicSize S{"num_slots"}, E{"num_local_experts"}, G{"num_global_experts"}, I{"max_items"}, F{"max_fat_items"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({S}).with_dtype<int32_t>().with_device(device_).verify(topk_ids).verify(local_ids);
  TensorMatcher({F}).with_dtype<int32_t>().with_device(device_).verify(fat_items);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(num_fat_items);
  TensorMatcher({E}).with_dtype<int32_t>().with_device(device_).verify(counts);
  TensorMatcher({E, S}).with_dtype<int32_t>().with_device(device_).verify(routes);
  TensorMatcher({I}).with_dtype<int32_t>().with_device(device_).verify(items).verify(item_done);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(num_items);
  const int32_t* map_ptr = nullptr;
  if (expert_map.has_value()) {
    TensorMatcher({G}).with_dtype<int32_t>().with_device(device_).verify(expert_map.value());
    map_ptr = static_cast<const int32_t*>(expert_map.value().data_ptr());
  }
  const int64_t num_slots = S.unwrap(), num_experts = E.unwrap();
  CHECK_HOST(num_experts <= kMaxLocalExperts)
      << "at most " << kMaxLocalExperts << " local experts, got " << num_experts;
  const int64_t smem = num_slots * sizeof(int32_t);
  CHECK_HOST(smem <= kRouteMaxSmem && num_slots < (1 << 16)) << "too many slots for the route kernel: " << num_slots;
  CHECK_HOST(I.unwrap() >= num_experts + div_ceil(num_slots, int64_t{kItemRoutes})) << "items buffer too small";
  CHECK_HOST(F.unwrap() >= num_experts + div_ceil(num_slots, int64_t{kFatRoutes})) << "fat items buffer too small";
  const RouteParams params{
      .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
      .expert_map = map_ptr,
      .local_ids = static_cast<int32_t*>(local_ids.data_ptr()),
      .counts = static_cast<int32_t*>(counts.data_ptr()),
      .routes = static_cast<int32_t*>(routes.data_ptr()),
      .items = static_cast<int32_t*>(items.data_ptr()),
      .num_items = static_cast<int32_t*>(num_items.data_ptr()),
      .fat_items = static_cast<int32_t*>(fat_items.data_ptr()),
      .num_fat_items = static_cast<int32_t*>(num_fat_items.data_ptr()),
      .item_done = static_cast<int32_t*>(item_done.data_ptr()),
      .max_items = static_cast<int32_t>(I.unwrap()),
      .num_slots = static_cast<int32_t>(num_slots),
      .num_local_experts = static_cast<int32_t>(num_experts),
      .fat_min_routes = static_cast<int32_t>(fat_min_routes),
  };
  // With the kernel's static tables, more than ~45 KB needs the opt-in.
  if (smem > 32 * 1024) {
    RuntimeDeviceCheck(
        cudaFuncSetAttribute(route_kernel<kUsePDL>, cudaFuncAttributeMaxDynamicSharedMemorySize, kRouteMaxSmem));
  }
  LaunchKernel(1, kRouteThreads, device_.unwrap(), smem).enable_pdl(kUsePDL)(route_kernel<kUsePDL>, params);
}

/// \brief Grouped GEMM launcher; see `decode_moe::gemm_kernel`. `item_rows` is
/// the grid height: rows beyond the live items exit, items beyond it loop.
template <int kK, int kNW, int kWarps, int kUnroll, bool kGated, bool kOverlap, bool kDecodeOrder, bool kUsePDL>
void muse_spark_decode_moe_gemm(
    tvm::ffi::TensorView act,           // [rows, kK] bf16
    tvm::ffi::TensorView weight,        // [E, kK / 16, kNW * 2] int32
    tvm::ffi::TensorView scale,         // [E, kK / 16, kNW] fp8 (Marlin-processed)
    tvm::ffi::TensorView global_scale,  // [E] bf16
    tvm::ffi::TensorView counts,        // [E] int32
    tvm::ffi::TensorView routes,        // [E, S] int32
    tvm::ffi::TensorView items,         // [I] int32
    tvm::ffi::TensorView num_items,     // [1] int32
    tvm::ffi::TensorView item_done,     // [I] int32: gemm1 counts, gemm2 waits
    tvm::ffi::TensorView num_fat_items, // [1] int32: no overlap while fat items run
    tvm::ffi::TensorView out,           // [S, n_out] bf16
    int64_t act_row_div,
    int64_t item_rows) {
  using namespace host;
  using namespace muse_spark::decode_moe;
  constexpr int kNOut = kGated ? kNW / 2 : kNW;
  SymbolicSize Rows{"act_rows"}, E{"num_local_experts"}, S{"num_slots"}, I{"max_items"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({Rows, kK}).with_dtype<bf16_t>().with_device(device_).verify(act);
  TensorMatcher({E, kK / kTileK, 2 * kNW}).with_dtype<int32_t>().with_device(device_).verify(weight);
  TensorMatcher({E, kK / kTileK, kNW}).with_dtype<fp8_e4m3_t>().with_device(device_).verify(scale);
  TensorMatcher({E}).with_dtype<bf16_t>().with_device(device_).verify(global_scale);
  TensorMatcher({E}).with_dtype<int32_t>().with_device(device_).verify(counts);
  TensorMatcher({E, S}).with_dtype<int32_t>().with_device(device_).verify(routes);
  TensorMatcher({I}).with_dtype<int32_t>().with_device(device_).verify(items).verify(item_done);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(num_items).verify(num_fat_items);
  TensorMatcher({S, kNOut}).with_dtype<bf16_t>().with_device(device_).verify(out);
  CHECK_HOST(item_rows >= 1 && item_rows <= I.unwrap()) << "bad item_rows " << item_rows;

  const GemmParams params{
      .act = static_cast<const bf16_t*>(act.data_ptr()),
      .weight = static_cast<const uint4*>(weight.data_ptr()),
      .scale = static_cast<const uint8_t*>(scale.data_ptr()),
      .global_scale = static_cast<const bf16_t*>(global_scale.data_ptr()),
      .counts = static_cast<const int32_t*>(counts.data_ptr()),
      .routes = static_cast<const int32_t*>(routes.data_ptr()),
      .items = static_cast<const int32_t*>(items.data_ptr()),
      .num_items = static_cast<const int32_t*>(num_items.data_ptr()),
      .item_done = static_cast<int32_t*>(item_done.data_ptr()),
      .num_side_items = static_cast<const int32_t*>(num_fat_items.data_ptr()),
      .out = static_cast<bf16_t*>(out.data_ptr()),
      .num_slots = static_cast<int32_t>(S.unwrap()),
      .act_row_div = static_cast<int32_t>(act_row_div),
  };
  constexpr int kSmem = kWarps * kWideItemRoutes * kRedStride * sizeof(float);
  static_assert(kSmem <= 48 * 1024);
  const dim3 grid(kNOut / kTileN, static_cast<unsigned>(item_rows));
  LaunchKernel(grid, kWarps * device::kWarpThreads, device_.unwrap(), kSmem)
      .enable_pdl(kUsePDL)(gemm_kernel<kK, kNW, kWarps, kUnroll, kGated, kOverlap, kDecodeOrder, kUsePDL>, params);
}

/// \brief Hot-expert GEMM launcher; see `decode_moe::fat_gemm_kernel`. Same
/// tensors as `muse_spark_decode_moe_gemm`, with the fat item list.
template <int kK, int kNW, bool kGated, bool kDecodeOrder, bool kUsePDL>
void muse_spark_decode_moe_fat_gemm(
    tvm::ffi::TensorView act,           // [rows, kK] bf16
    tvm::ffi::TensorView weight,        // [E, kK / 16, kNW * 2] int32
    tvm::ffi::TensorView scale,         // [E, kK / 16, kNW] fp8 (Marlin-processed)
    tvm::ffi::TensorView global_scale,  // [E] bf16
    tvm::ffi::TensorView counts,        // [E] int32
    tvm::ffi::TensorView routes,        // [E, S] int32
    tvm::ffi::TensorView fat_items,     // [F] int32
    tvm::ffi::TensorView num_fat_items, // [1] int32
    tvm::ffi::TensorView out,           // [S, n_out] bf16
    int64_t act_row_div,
    int64_t item_rows) {
  using namespace host;
  using namespace muse_spark::decode_moe;
  constexpr int kNOut = kGated ? kNW / 2 : kNW;
  SymbolicSize Rows{"act_rows"}, E{"num_local_experts"}, S{"num_slots"}, F{"max_fat_items"};
  SymbolicDevice device_;
  device_.set_options<kDLCUDA>();
  TensorMatcher({Rows, kK}).with_dtype<bf16_t>().with_device(device_).verify(act);
  TensorMatcher({E, kK / kTileK, 2 * kNW}).with_dtype<int32_t>().with_device(device_).verify(weight);
  TensorMatcher({E, kK / kTileK, kNW}).with_dtype<fp8_e4m3_t>().with_device(device_).verify(scale);
  TensorMatcher({E}).with_dtype<bf16_t>().with_device(device_).verify(global_scale);
  TensorMatcher({E}).with_dtype<int32_t>().with_device(device_).verify(counts);
  TensorMatcher({E, S}).with_dtype<int32_t>().with_device(device_).verify(routes);
  TensorMatcher({F}).with_dtype<int32_t>().with_device(device_).verify(fat_items);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(num_fat_items);
  TensorMatcher({S, kNOut}).with_dtype<bf16_t>().with_device(device_).verify(out);
  CHECK_HOST(item_rows >= 1 && item_rows <= F.unwrap()) << "bad item_rows " << item_rows;

  const GemmParams params{
      .act = static_cast<const bf16_t*>(act.data_ptr()),
      .weight = static_cast<const uint4*>(weight.data_ptr()),
      .scale = static_cast<const uint8_t*>(scale.data_ptr()),
      .global_scale = static_cast<const bf16_t*>(global_scale.data_ptr()),
      .counts = static_cast<const int32_t*>(counts.data_ptr()),
      .routes = static_cast<const int32_t*>(routes.data_ptr()),
      .items = static_cast<const int32_t*>(fat_items.data_ptr()),
      .num_items = static_cast<const int32_t*>(num_fat_items.data_ptr()),
      .item_done = nullptr,
      .num_side_items = nullptr,
      .out = static_cast<bf16_t*>(out.data_ptr()),
      .num_slots = static_cast<int32_t>(S.unwrap()),
      .act_row_div = static_cast<int32_t>(act_row_div),
  };
  constexpr auto kernel = fat_gemm_kernel<kK, kNW, kGated, kDecodeOrder, kUsePDL>;
  // +1 KB to align the ring to the swizzle atom.
  constexpr int kSmem = kFatStages * fat_stage_bytes(kGated ? 2 : 1) + 1024;
  RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
  const dim3 grid(kNOut / kTileN, static_cast<unsigned>(item_rows));
  LaunchKernel(grid, kFatThreads, device_.unwrap(), kSmem).enable_pdl(kUsePDL)(kernel, params);
}

}  // namespace sglang
