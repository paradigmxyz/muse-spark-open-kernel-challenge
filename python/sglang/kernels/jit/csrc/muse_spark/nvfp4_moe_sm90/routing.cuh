// Licensed under the Apache License, Version 2.0.
// Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e).
// Modified for SGLang's local routing, tile planning and row gathering.

#pragma once

#include "ptx.cuh"

namespace sglang::muse_spark::nvfp4_moe_sm90 {

constexpr int kLocalExperts = 32;
constexpr int kTopK = 8;
constexpr int kHidden = 4096;
constexpr int kRowBytes = kHidden * 2;
constexpr int kRouteBlockTokens = 128;  // One thread per route fits a 1024-thread CTA.
constexpr int kPadFillParts = 8;
constexpr int kMinRegularTile = 32;
constexpr int kMinSmallTile = 8;
constexpr int kMaxSmallTileRows = 32;
// Hopper tuning for the cost of launching a separate small-tile kernel.
constexpr int kSmallGain8 = 5, kSmallGain16 = 3, kSmallLaunchMinGain = 64;

SGL_DEVICE int remainder_tile(int r, int fine) {
  if (r == 0) return 0;
  if (r <= 32) return 32;
  if (r <= 64) return 64;
  if (r <= 128) return 128;
  if (fine == 1 && r <= 160) return 160;
  if (r <= 192) return 192;
  if (fine == 2 && r <= 224) return 224;
  return 256;
}

// Tile planning, partitioning, and gathering must agree on each expert's padded row count.
template <int MIN_TILE>
SGL_DEVICE void split_rows(int c, int fine, bool small, int& full, int& r, int& nr, int& nb) {
  full = c >> 8;
  r = c & 255;
  // In mode 2, split 289 to 384 rows into two remainder tiles to balance their widths.
  if (fine == 2 && c > 288 && c <= 384) {
    full = 0;
    r = c;
    nr = c <= 320 ? 192 : (c <= 352 ? 224 : 192);
    nb = c <= 352 ? 128 : 192;
  } else {
    nr = remainder_tile(r, fine);
    nb = 0;
  }
  if constexpr (MIN_TILE < kMinRegularTile) {
    if (small && c > 0 && c <= 16) nr = c <= 8 ? 8 : 16;
  }
}

// One lane per expert. Charge the launch cost only when both tile lists contain work.
SGL_DEVICE bool small_tiles_pay(int c) {
  const int n8 = __popc(__ballot_sync(0xffffffffu, c > 0 && c <= 8));
  const int n16 = __popc(__ballot_sync(0xffffffffu, c > 8 && c <= 16));
  const bool regular_work = __ballot_sync(0xffffffffu, c > kMaxSmallTileRows) != 0;
  const int gain = kSmallGain8 * n8 + kSmallGain16 * n16;
  return gain > 0 && (!regular_work || gain >= kSmallLaunchMinGain);
}

// Rank local routes by (token, slot) within each expert and route block.
// For one block, also write the per-expert totals so the scan can be skipped.
__global__ void __launch_bounds__(kRouteBlockTokens* kTopK) local_route_kernel(
    const int32_t* __restrict__ ids,
    const int32_t* __restrict__ expert_map,
    int num_map,
    int32_t* __restrict__ local_ids,
    int32_t* __restrict__ ranks,
    int32_t* __restrict__ block_counts,
    int32_t* __restrict__ counts,
    int num_tokens) {
  __shared__ int warp_counts[32][33];  // Counts, then exclusive prefixes across warps.
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  for (int i = tid; i < 32 * 33; i += kRouteBlockTokens * kTopK) (&warp_counts[0][0])[i] = 0;
  const int r = blockIdx.x * (kRouteBlockTokens * kTopK) + tid;
  int l = -1;
  if (r < num_tokens * kTopK) {
    const int g = ids[r];
    if (g >= 0 && g < num_map) {
      const int v = expert_map[g];
      if (v >= 0 && v < kLocalExperts) l = v;
    }
    local_ids[r] = l;
  }
  const unsigned same = __match_any_sync(0xffffffffu, l);
  const int before = __popc(same & ((1u << lane) - 1u));
  __syncthreads();
  if (l >= 0 && before == 0) warp_counts[warp][l] = __popc(same);
  __syncthreads();
  if (tid < 32) {
    int run = 0;
#pragma unroll 4
    for (int w = 0; w < 32; ++w) {
      const int c = warp_counts[w][tid];
      warp_counts[w][tid] = run;
      run += c;
    }
    block_counts[blockIdx.x * kLocalExperts + tid] = run;
    if (gridDim.x == 1) counts[tid] = run;
  }
  __syncthreads();
  if (r < num_tokens * kTopK) ranks[r] = l >= 0 ? warp_counts[warp][l] + before : 0;
}

// One warp per expert scans route-block counts in place and writes the total.
__global__ void __launch_bounds__(1024) route_scan_kernel(int32_t* __restrict__ block_counts,
                                                          int32_t* __restrict__ counts,
                                                          int num_blocks) {
  const int lane = threadIdx.x & 31, e = threadIdx.x >> 5;
  int carry = 0;
  for (int b0 = 0; b0 < num_blocks; b0 += 32) {
    const int b = b0 + lane;
    const int v = b < num_blocks ? block_counts[b * kLocalExperts + e] : 0;
    int s = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, s, o);
      if (lane >= o) s += u;
    }
    if (b < num_blocks) block_counts[b * kLocalExperts + e] = carry + s - v;
    carry += __shfl_sync(0xffffffffu, s, 31);
  }
  if (lane == 0) counts[e] = carry;
}

// One lane per expert emits (expert, first row, width, real rows) descriptors.
template <int MIN_TILE>
SGL_DEVICE void plan_tiles(const int32_t* __restrict__ counts,
                           int4* __restrict__ tiles,
                           int32_t* __restrict__ num_tiles,
                           int4* __restrict__ small_tiles,
                           int32_t* __restrict__ num_small_tiles,
                           int fine,
                           bool small_plan,
                           int e) {
  const int c = counts[e];
  int full, r, nr, nb;
  split_rows<MIN_TILE>(c, fine, small_plan, full, r, nr, nb);
  const int rows = full * 256 + nr + nb;
  const bool small = MIN_TILE < kMinRegularTile && small_plan && c > 0 && c <= kMaxSmallTileRows;
  const int nq = small ? 0 : nr;
  const int nt = full + (nq > 0) + (nb > 0);
  // Scan the padded row count, tile counts by width (256 - 32 * k), and total tile count together.
  int cnt[10];
  cnt[0] = rows;
#pragma unroll
  for (int k = 0; k < 8; ++k) cnt[1 + k] = (k == 0 ? full : 0) + (nq == 256 - 32 * k) + (nb == 256 - 32 * k);
  cnt[9] = nt;
  int incl[10];
#pragma unroll
  for (int k = 0; k < 10; ++k) {
    int v = cnt[k];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (e >= o) v += a2;
    }
    incl[k] = v;
  }
  int tot[10];
#pragma unroll
  for (int k = 0; k < 10; ++k) tot[k] = __shfl_sync(0xffffffffu, incl[k], 31);
  const int r0 = incl[0] - rows;
  if (e == 31) *num_tiles = tot[9];
  // Place 64- and 32-row tiles after all wider tiles.
  int cbase[8];
  {
    int acc = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      cbase[k] = (k == 6) ? 0 : acc;
      acc = (k == 5) ? 0 : acc + tot[1 + k];
    }
  }
  const int big = tot[1] + tot[2] + tot[3] + tot[4] + tot[5] + tot[6];
  const int p256 = cbase[0] + incl[1] - cnt[1];
  for (int i = 0; i < full; ++i) tiles[p256 + i] = make_int4(e, r0 + 256 * i, 256, 256);
  if (nq == 256) tiles[p256 + full] = make_int4(e, r0 + 256 * full, 256, r);
#pragma unroll
  for (int k = 1; k < 6; ++k) {
    if (nq == 256 - 32 * k)
      tiles[cbase[k] + incl[1 + k] - 1 - (nb == nr ? 1 : 0)] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
    if (nb == 256 - 32 * k) tiles[cbase[k] + incl[1 + k] - 1] = make_int4(e, r0 + 256 * full + nr, nb, r - nr);
  }
  if (nq == 64) tiles[big + cbase[6] + incl[7] - 1] = make_int4(e, r0 + 256 * full, 64, r);
  if (nq == 32) tiles[big + cbase[7] + incl[8] - 1] = make_int4(e, r0 + 256 * full, 32, r);
  if constexpr (MIN_TILE < kMinRegularTile) {
    int v = small;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (e >= o) v += a2;
    }
    if (e == 31) *num_small_tiles = v;
    if (small) small_tiles[v - 1] = make_int4(e, r0, nr, r);
  }
}

// Routes are in token order within each expert. A tile is ready when all
// its real rows belong to the first gathered range (prefix or suffix).
__global__ void partition_tiles_kernel(const int32_t* __restrict__ counts,
                                       const int32_t* __restrict__ prefix_counts,
                                       const int4* __restrict__ tiles,
                                       const int32_t* __restrict__ num_tiles,
                                       int4* __restrict__ early_tiles,
                                       int4* __restrict__ late_tiles,
                                       int32_t* __restrict__ wave_counts,
                                       int fine,
                                       bool prefix_first) {
  const int lane = threadIdx.x;
  const int c = counts[lane];
  int full, r, nr, nb;
  split_rows<kMinRegularTile>(c, fine, false, full, r, nr, nb);
  const int rows = full * 256 + nr + nb;
  int inclusive = rows;
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, inclusive, o);
    if (lane >= o) inclusive += v;
  }
  const int offset = inclusive - rows, prefix = prefix_counts[lane];
  int early = 0, late = 0;
  const int nt = *num_tiles;
  for (int base = 0; base < nt; base += 32) {
    const bool valid = base + lane < nt;
    const int4 tile = valid ? tiles[base + lane] : make_int4(0, 0, 0, 0);
    const int e = tile.x;
    const int cut = __shfl_sync(0xffffffffu, offset + prefix, e);
    const bool is_early = valid && (prefix_first ? tile.y + tile.w <= cut : tile.y >= cut);
    const unsigned early_mask = __ballot_sync(0xffffffffu, is_early);
    const unsigned late_mask = __ballot_sync(0xffffffffu, valid && !is_early);
    const unsigned lanes_before = (1u << lane) - 1;
    if (is_early)
      early_tiles[early + __popc(early_mask & lanes_before)] = tile;
    else if (valid)
      late_tiles[late + __popc(late_mask & lanes_before)] = tile;
    early += __popc(early_mask);
    late += __popc(late_mask);
  }
  if (lane == 0) {
    wave_counts[0] = early;
    wave_counts[1] = late;
  }
}

// Plan tiles and zero padding on the first range only. Later ranges
// write just their own routed rows so completed GEMM2 output can alias xt.
template <int MIN_TILE>
SGL_DEVICE void gather_rows(const __nv_bfloat16* __restrict__ x,
                            const int32_t* __restrict__ local_ids,
                            const int32_t* __restrict__ ranks,
                            const int32_t* __restrict__ block_prefix,
                            const int32_t* __restrict__ counts,
                            uint8_t* __restrict__ xt,
                            int32_t* __restrict__ route_rows,
                            int4* __restrict__ tiles,
                            int32_t* __restrict__ num_tiles,
                            int4* __restrict__ small_tiles,
                            int32_t* __restrict__ num_small_tiles,
                            int first_token,
                            int end_token,
                            int fine,
                            bool plan) {
  const int tok = first_token + blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ int offsets[32 + (MIN_TILE < kMinRegularTile)];  // Slot 32 broadcasts the small-tile decision.
  bool small = false;
  if (tid < 32) {
    const int c = counts[tid];
    if constexpr (MIN_TILE < kMinRegularTile) {
      small = small_tiles_pay(c);
      if (tid == 0) offsets[32] = small;
    }
    int full, r, nr, nb;
    split_rows<MIN_TILE>(c, fine, small, full, r, nr, nb);
    const int rows = full * 256 + nr + nb;
    int v = rows;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int a2 = __shfl_up_sync(0xffffffffu, v, o);
      if (tid >= o) v += a2;
    }
    offsets[tid] = v - rows;
    if (plan && blockIdx.x == 0)
      plan_tiles<MIN_TILE>(counts, tiles, num_tiles, small_tiles, num_small_tiles, fine, small, tid);
  }
  __syncthreads();
  if constexpr (MIN_TILE < kMinRegularTile) small = offsets[32] != 0;
  if (tok >= end_token) {
    const int idx = tok - end_token, e = idx / kPadFillParts, part = idx % kPadFillParts;
    int full, r, nr, nb;
    split_rows<MIN_TILE>(counts[e], fine, small, full, r, nr, nb);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int n = q ? nb : nr;
      if (n == 0) continue;
      const int r0 = offsets[e] + 256 * full + (q ? nr : 0);
      const int used = q ? r - nr : (r < nr ? r : nr);
      for (int lr = used + part; lr < n; lr += kPadFillParts) {
        for (int i = tid; i < 64 * 8; i += 256) {
          const int stage = i >> 3, ch = i & 7;
          *reinterpret_cast<uint4*>(xt + static_cast<size_t>(r0) * kRowBytes + static_cast<size_t>(stage) * n * 128 +
                                    lr * 128 + ch * 16) = make_uint4(0, 0, 0, 0);
        }
      }
    }
    return;
  }
  const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<size_t>(tok) * kHidden + tid * 16);
  const uint4 v0 = src[0], v1 = src[1];
  __shared__ long long route_base[8];
  __shared__ int route_width[8], route_lr[8];
  if (tid < kTopK) {
    const int k = tid;
    const int l = local_ids[tok * kTopK + k];
    if (l < 0) {
      route_rows[tok * kTopK + k] = -1;
      route_width[k] = 0;
    } else {
      const int ps = ranks[tok * kTopK + k] + (block_prefix != nullptr ? block_prefix[(tok / kRouteBlockTokens) * 32 + l] : 0);
      int full, r, nr, nb;
      split_rows<MIN_TILE>(counts[l], fine, small, full, r, nr, nb);
      // Clamp to the remainder group before selecting either of its tiles.
      const int tl = min(ps >> 8, full);
      int row0 = offsets[l] + 256 * tl, lr = ps - 256 * tl, n = tl < full ? 256 : nr;
      if (tl >= full && nb && lr >= nr) {
        row0 += nr;
        lr -= nr;
        n = nb;
      }
      route_rows[tok * kTopK + k] = row0 + lr;
      route_base[k] = static_cast<long long>(row0) * kRowBytes + lr * 128;
      route_width[k] = n;
      route_lr[k] = lr;
    }
  }
  __syncthreads();
  const int stage = tid >> 2, ch0 = 2 * (tid & 3);
  // Each K stage stores 128 bytes per row. Swizzle 16-byte chunks by the tile row.
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    const int n = route_width[k];
    if (n == 0) continue;
    const int swz = route_lr[k] & 7;
    uint8_t* rowp = xt + route_base[k] + static_cast<size_t>(stage) * n * 128;
    *reinterpret_cast<uint4*>(rowp + ((ch0 ^ swz) << 4)) = v0;
    *reinterpret_cast<uint4*>(rowp + (((ch0 + 1) ^ swz) << 4)) = v1;
  }
}

__global__ void __launch_bounds__(256) gather_kernel(const __nv_bfloat16* __restrict__ x,
                                                     const int32_t* __restrict__ local_ids,
                                                     const int32_t* __restrict__ ranks,
                                                     const int32_t* __restrict__ block_prefix,
                                                     const int32_t* __restrict__ counts,
                                                     uint8_t* __restrict__ xt,
                                                     int32_t* __restrict__ route_rows,
                                                     int4* __restrict__ tiles,
                                                     int32_t* __restrict__ num_tiles,
                                                     int first_token,
                                                     int end_token,
                                                     int fine,
                                                     bool plan) {
  gather_rows<kMinRegularTile>(x, local_ids, ranks, block_prefix, counts, xt, route_rows, tiles, num_tiles, nullptr,
                               nullptr, first_token, end_token, fine, plan);
}

__global__ void __launch_bounds__(256) gather_small_kernel(const __nv_bfloat16* __restrict__ x,
                                                           const int32_t* __restrict__ local_ids,
                                                           const int32_t* __restrict__ ranks,
                                                           const int32_t* __restrict__ block_prefix,
                                                           const int32_t* __restrict__ counts,
                                                           uint8_t* __restrict__ xt,
                                                           int32_t* __restrict__ route_rows,
                                                           int4* __restrict__ tiles,
                                                           int32_t* __restrict__ num_tiles,
                                                           int4* __restrict__ small_tiles,
                                                           int32_t* __restrict__ num_small_tiles,
                                                           int num_tokens,
                                                           int fine) {
  gather_rows<kMinSmallTile>(x, local_ids, ranks, block_prefix, counts, xt, route_rows, tiles, num_tiles, small_tiles,
                             num_small_tiles, 0, num_tokens, fine, true);
}

}  // namespace sglang::muse_spark::nvfp4_moe_sm90
