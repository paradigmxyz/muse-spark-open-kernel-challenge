// Muse Spark NVFP4 routed experts on Hopper: the steps around the expert kernel (moe_pf2.cuh), built as their
// own JIT module without fast math, so the norms and the weighted sum keep IEEE fp32 as stock's do.
//   route_map  global top-k ids -> (local expert, row position) per route and per-expert route counts
//   gather     pre-expert RMSNorm of each token into its routes' rows (tile layout), plus the tile plan
//   combine    per-route weight-first post-expert RMSNorm and the routing-weighted sum
//   repack     the load-time weight layout the expert kernel reads
//
// Derived from the Muse Spark kernel-challenge prefill layer (kernels/muse_prefill_layer.py of
// keell0renz/muse-open-kernel-challenge, commit 8e30e1b), Apache License 2.0. Upstream notices, verbatim:
// Copyright 2026 team keell0renz (Bohdan Agarkov)
// Copyright 2026 alygg77
// clang-format off
// Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
// clang-format on
// Submitted by alygg77 under the Apache License 2.0 with this notice retained.
//
// modifications Copyright (c) 2026 apNV (pf2 MoE kernel by Juho Marttila), Apache License 2.0.

#pragma once

#include "moe_pf2_common.cuh"

namespace sglang {

namespace muse_pf2 {

// ---------------------------------------------------------------------------------------------------------------
// Routing bookkeeping, tile plan and gather
// ---------------------------------------------------------------------------------------------------------------

// An expert's last (remainder) tile: 32 or 64 rows when they fit, else the rows rounded up to 128 / 256, or to 32
// rows (160, 192, 256) with fine widths. Without them 129..192 rows become 128 + 32 / 64 (cheaper than 256).
SGL_DEVICE int remainder_tile(int r, bool fine) {
  if (r == 0) return 0;
  if (r <= 32) return 32;
  if (r <= 64) return 64;
  if (r <= 128) return 128;
  if (!fine) return 256;
  if (r <= 160) return 160;
  if (r <= 192) return 192;
  return 256;
}

SGL_DEVICE void remainder_tiles(int r, bool fine, int& na, int& nb) {
  if (!fine && r > 128 && r <= 192) {
    na = 128;
    nb = remainder_tile(r - 128, false);
  } else {
    na = remainder_tile(r, fine);
    nb = 0;
  }
}

// An expert's padded rows: 256-row tiles plus its remainder tile(s).
SGL_DEVICE int expert_rows(int count, bool fine) {
  int nr, nb;
  remainder_tiles(count & 255, fine, nr, nb);
  return (count >> 8) * 256 + nr + nb;
}

// The tile list, one warp (lane e = expert e). Each expert's rows stay contiguous; the expert kernel takes items
// in list order. order 1: biggest tiles first (longest processing time first). order 2: the 128..256-row
// (compute-bound) tiles biggest first, with the 32/64-row (weight-streaming) tiles spread between them and their
// last fifth at the end.
SGL_DEVICE void plan_tiles(const int* counts, int4* tiles, int* num_tiles, int order, bool fine, int e) {
  const int c = counts[e];
  const int full = c >> 8, r = c & 255;
  int nr, nb;
  remainder_tiles(r, fine, nr, nb);
  const int rows = full * 256 + nr + nb;
  const int nt = full + (nr > 0) + (nb > 0);
  // cnt: [0] rows, [1 + k] tiles of width 256 - 32 k (k = 0..7), [9] tiles
  int cnt[10];
  cnt[0] = rows;
#pragma unroll
  for (int k = 0; k < 8; ++k)
    cnt[1 + k] = (k == 0 ? full : 0) + (nr == 256 - 32 * k) + (nb == 256 - 32 * k);
  cnt[9] = nt;
  int incl[10], tot[10];
#pragma unroll
  for (int k = 0; k < 10; ++k) {
    int v = cnt[k];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int up = __shfl_up_sync(0xffffffffu, v, o);
      if (e >= o) v += up;
    }
    incl[k] = v;
    tot[k] = __shfl_sync(0xffffffffu, v, 31);
  }
  const int r0 = incl[0] - rows;
  if (e == 31) *num_tiles = tot[9];
  // class bases in widest-first order: big classes 0..5 (256..96 rows), small classes 6, 7 (64, 32 rows)
  int cbase[8];
  int acc = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    cbase[k] = (k == 6) ? 0 : acc;
    acc = (k == 5) ? 0 : acc + tot[1 + k];
  }
  const int B = tot[1] + tot[2] + tot[3] + tot[4] + tot[5] + tot[6], S = tot[7] + tot[8];
  auto pos_big = [&](int k) -> int {
    if (order == 1 || B == 0) return k;
    return k + min(S, (4 * k * S) / (5 * B));
  };
  auto pos_small = [&](int j) -> int {
    if (order == 1) return B + j;
    if (B == 0) return j;
    const int lim = (4 * S) / 5;
    const int bb = j < lim ? (5 * B * (j + 1) + 4 * S - 1) / (4 * S) : B;
    return j + bb;
  };
  const int p256 = cbase[0] + incl[1] - cnt[1];
  for (int i = 0; i < full; ++i)
    tiles[pos_big(p256 + i)] = make_int4(e, r0 + 256 * i, 256, 256);
  if (nr == 256) tiles[pos_big(p256 + full)] = make_int4(e, r0 + 256 * full, 256, r);
#pragma unroll
  for (int k = 1; k < 6; ++k) {
    if (nr == 256 - 32 * k) tiles[pos_big(cbase[k] + incl[1 + k] - 1)] = make_int4(e, r0 + 256 * full, nr, nb ? nr : r);
  }
  if (nr == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full, 64, r);
  if (nr == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full, 32, r);
  // a split remainder's second tile (32 or 64 rows; its 128-row first tile was placed above)
  if (nb == 64) tiles[pos_small(cbase[6] + incl[7] - 1)] = make_int4(e, r0 + 256 * full + nr, 64, r - nr);
  if (nb == 32) tiles[pos_small(cbase[7] + incl[8] - 1)] = make_int4(e, r0 + 256 * full + nr, 32, r - nr);
}

// Global top-k ids -> local expert (-1: another rank's) and row position per route, in route (token, slot) order.
// Each block ranks its contiguous range of routes: warp w ranks its segment with match_any, then a scan over warps
// per expert adds the earlier segments. Each lane loads kRouteMapBatch chunks of 32 routes at once, so the loads
// overlap instead of one per dependent step. Up to kRouteMapOneBlock routes one block does all of them and writes
// the expert counts; above that, blocks of kRouteMapChunk routes write per-block counts and route_offset_kernel adds
// the earlier blocks' counts. The blocks also zero the expert kernel's work counter and per-tile done counters.
constexpr int kRouteMapThreads = 1024;
constexpr int kRouteMapBatch = 8;
constexpr int kRouteMapChunk = 4096;
// Estimated from H100 timings (one block ~6 us + 0.7 ns per route; the offset launch ~3 us): below this a second
// launch costs more than it saves. Re-tune when the kernels change.
constexpr int kRouteMapOneBlock = 16384;

inline int route_map_blocks(int num_routes) {
  return num_routes > kRouteMapOneBlock ? (num_routes + kRouteMapChunk - 1) / kRouteMapChunk : 1;
}

__global__ void __launch_bounds__(kRouteMapThreads) route_map_kernel(
    const int* __restrict__ topk_ids,
    int* __restrict__ local_ids,
    int* __restrict__ positions,
    int* __restrict__ counts,
    int* __restrict__ counters,
    int num_counters,
    int num_routes,
    int expert_offset) {
  pdl_enter();
  constexpr int kWarps = kRouteMapThreads / 32;
  __shared__ int warp_count[kWarps][kLocalExperts + 1];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int i = blockIdx.x * kRouteMapThreads + threadIdx.x; i < num_counters; i += gridDim.x * kRouteMapThreads) {
    counters[i] = 0;
  }
  warp_count[warp][lane] = 0;
  __syncwarp();
  const int per_block = gridDim.x == 1 ? num_routes : kRouteMapChunk;
  const int block_begin = blockIdx.x * per_block, block_end = min(block_begin + per_block, num_routes);
  const int per_warp = (block_end - block_begin + kRouteMapThreads - 1) / kRouteMapThreads * 32;
  const int begin = block_begin + warp * per_warp, end = min(begin + per_warp, block_end);
  for (int r0 = begin; r0 < end; r0 += 32 * kRouteMapBatch) {
    int e[kRouteMapBatch];
#pragma unroll
    for (int u = 0; u < kRouteMapBatch; ++u) {
      const int r = r0 + 32 * u + lane;
      const int local = r < end ? topk_ids[r] - expert_offset : -1;
      e[u] = (local >= 0 && local < kLocalExperts) ? local : -1;
    }
#pragma unroll
    for (int u = 0; u < kRouteMapBatch; ++u) {
      const int r = r0 + 32 * u + lane;
      const unsigned peers = __match_any_sync(0xffffffffu, e[u]);
      const int rank = __popc(peers & ((1u << lane) - 1u));
      const int before = e[u] >= 0 ? warp_count[warp][e[u]] : 0;
      __syncwarp();
      if (e[u] >= 0 && rank == 0) warp_count[warp][e[u]] = before + __popc(peers);
      __syncwarp();
      if (r < end) {
        local_ids[r] = e[u];
        positions[r] = before + rank;  // within this warp's segment for now
      }
    }
  }
  __syncthreads();
  {  // warp e: exclusive scan of expert e's counts over the warps (lane = warp index)
    const int e = warp;
    const int v = warp_count[lane][e];
    int incl = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int up = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += up;
    }
    warp_count[lane][e] = incl - v;
    if (lane == 31) counts[blockIdx.x * kLocalExperts + e] = incl;
  }
  __syncthreads();
  for (int r0 = begin + lane; r0 < end; r0 += 32 * kRouteMapBatch) {
    int e[kRouteMapBatch], pos[kRouteMapBatch];
#pragma unroll
    for (int u = 0; u < kRouteMapBatch; ++u) {
      const int r = r0 + 32 * u;
      e[u] = r < end ? local_ids[r] : -1;
      pos[u] = r < end ? positions[r] : 0;
    }
#pragma unroll
    for (int u = 0; u < kRouteMapBatch; ++u) {
      if (e[u] >= 0) positions[r0 + 32 * u] = pos[u] + warp_count[warp][e[u]];
    }
  }
}

// Multi-block route map, second step: block b adds blocks 0..b-1's per-expert counts to its routes' positions;
// block 0 writes the expert counts.
__global__ void __launch_bounds__(kRouteMapThreads) route_offset_kernel(
    const int* __restrict__ local_ids,
    int* __restrict__ positions,
    const int* __restrict__ block_counts,
    int* __restrict__ counts,
    int num_routes) {
  pdl_enter();
  __shared__ int offset[kLocalExperts];
  if (threadIdx.x < kLocalExperts) {
    int before = 0, total = 0;
    for (int b = 0; b < (int)gridDim.x; ++b) {
      const int c = block_counts[b * kLocalExperts + threadIdx.x];
      before += b < (int)blockIdx.x ? c : 0;
      total += c;
    }
    offset[threadIdx.x] = before;
    if (blockIdx.x == 0) counts[threadIdx.x] = total;
  }
  __syncthreads();
  if (blockIdx.x == 0) return;
  const int end = min((int)(blockIdx.x + 1) * kRouteMapChunk, num_routes);
  for (int r = blockIdx.x * kRouteMapChunk + threadIdx.x; r < end; r += kRouteMapThreads) {
    const int e = local_ids[r];
    if (e >= 0) positions[r] += offset[e];
  }
}

// One block per token: its pre-expert RMSNorm (fp32 x * rsqrt(mean(x^2) + eps) * weight, rounded to bf16 once, as the
// fused pre-expert norm in muse_spark/norm_fp4_quant.cuh does), written into each local route's row of the tile
// layout (rows 128B-swizzled in 64-wide k-blocks);
// rrow[t, k] = that row or -1. Block T writes the tile plan. Pad rows stay unwritten: they only meet pad outputs.
__global__ void __launch_bounds__(256, 6) gather_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm_weight,
    const int* __restrict__ local_ids,
    const int* __restrict__ positions,
    const int* __restrict__ counts,
    uint8_t* __restrict__ xt,
    int* __restrict__ rrow,
    int4* __restrict__ tiles,
    int* __restrict__ num_tiles,
    int num_tokens,
    int order,
    bool fine,
    float eps) {
  pdl_enter();
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tok == num_tokens) {
    if (warp == 0) plan_tiles(counts, tiles, num_tiles, order, fine, lane);
    return;
  }
  const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)tok * kHidden + tid * 16);
  const uint4 v0 = src[0], v1 = src[1];
  const int c = counts[lane];
  int l = -1, ps = 0;
  if (lane < kTopK) {
    l = local_ids[tok * kTopK + lane];
    ps = positions[tok * kTopK + lane];
  }
  // every warp: exclusive row offsets of the experts (lane e = expert e)
  const int rows = expert_rows(c, fine);
  int incl = rows;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int up = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) incl += up;
  }
  const int off = incl - rows;
  // lanes 0..7: route k = lane -> (tile row base, tile rows, row in tile)
  const int lc = __shfl_sync(0xffffffffu, c, l & 31), loff = __shfl_sync(0xffffffffu, off, l & 31);
  long long row_byte = 0;
  int width = 0, row_in_tile = 0, row = -1;
  if (lane < kTopK && l >= 0) {
    const int lfull = lc >> 8;
    int lnr, lnb;
    remainder_tiles(lc & 255, fine, lnr, lnb);
    const int tl = ps >> 8;
    int row0 = loff + 256 * tl, lr = ps & 255, n = tl < lfull ? 256 : lnr;
    if (tl >= lfull && lnb && lr >= lnr) {  // a split remainder's second tile
      row0 += lnr;
      lr -= lnr;
      n = lnb;
    }
    row = row0 + lr;
    row_byte = (long long)row0 * kRowBytes + lr * 128;
    width = n;
    row_in_tile = lr;
  }
  if (warp == 0 && lane < kTopK) rrow[tok * kTopK + lane] = row;
  __shared__ float red[8];
  float f[16];
  const __nv_bfloat162* h0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
  const __nv_bfloat162* h1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 a = __bfloat1622float2(h0[i]), b = __bfloat1622float2(h1[i]);
    f[2 * i] = a.x;
    f[2 * i + 1] = a.y;
    f[8 + 2 * i] = b.x;
    f[8 + 2 * i + 1] = b.y;
  }
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i)
    ss += f[i] * f[i];
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    tot += red[i];
  const float rstd = rsqrtf(tot / kHidden + eps);
  uint32_t out[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float2 w = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(norm_weight + tid * 16)[i]);
    out[i] = bf162_u32(__floats2bfloat162_rn(f[2 * i] * rstd * w.x, f[2 * i + 1] * rstd * w.y));
  }
  const int stage = tid >> 2, ch0 = 2 * (tid & 3);
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    const int n = __shfl_sync(0xffffffffu, width, k);
    if (n == 0) continue;
    const int lr = __shfl_sync(0xffffffffu, row_in_tile, k);
    const long long rb = __shfl_sync(0xffffffffu, row_byte, k);
    uint8_t* rowp = xt + rb + (size_t)stage * n * 128;
    const int sw = lr & 7;
    *reinterpret_cast<uint4*>(rowp + ((ch0 ^ sw) << 4)) = make_uint4(out[0], out[1], out[2], out[3]);
    *reinterpret_cast<uint4*>(rowp + (((ch0 + 1) ^ sw) << 4)) = make_uint4(out[4], out[5], out[6], out[7]);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Combine: stock fused_post_expert_norm_weighted_sum (weight first) in the form of its Triton kernel: per local
// route k of token t, in k order, v = y[rrow[t, k]] * w and acc = fma(v * rsqrt(mean(v^2) + eps), topw[t, k], acc),
// all fp32; one bf16 row per token. The sum of squares is reduced in a different order than Triton's tl.sum.
// ---------------------------------------------------------------------------------------------------------------

// One block of 128 threads per token (small T): G local routes' rows in flight, one block reduction per group.
// Thread t's v-th 16-byte chunk is elements (v * 128 + t) * 8 .. + 7. The norm weight loads before the PDL wait.
template <int G>
__global__ void __launch_bounds__(128) combine_kernel(
    const __nv_bfloat16* __restrict__ y,
    const int* __restrict__ rrow,
    const float* __restrict__ topw,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out,
    float eps) {
  constexpr int kThreads = 128, NV = kHidden / (kThreads * 8), NW = kThreads / 32;
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[kTopK + G][NW];
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  float w[NV * 8];
#pragma unroll
  for (int v = 0; v < NV; ++v) {
    const uint4 q = __ldg(reinterpret_cast<const uint4*>(norm_weight + (v * kThreads + tid) * 8));
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&q);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(h[i]);
      w[v * 8 + 2 * i] = f.x;
      w[v * 8 + 2 * i + 1] = f.y;
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  int rr = -1;
  float s = 0.f;
  if (lane < kTopK) {
    rr = rrow[tok * kTopK + lane];
    s = topw[tok * kTopK + lane];
  }
  unsigned m = __ballot_sync(0xffffffffu, rr >= 0);
  const int nl = __popc(m);
  float acc[NV * 8];
#pragma unroll
  for (int i = 0; i < NV * 8; ++i)
    acc[i] = 0.f;
  for (int j0 = 0; j0 < nl; j0 += G) {
    uint4 v[G][NV];
    float ws[G];
    bool on[G];
#pragma unroll
    for (int u = 0; u < G; ++u) {
      on[u] = m != 0u;
      const int k = on[u] ? __ffs(m) - 1 : 0;
      m &= m - 1u;
      const int row = __shfl_sync(0xffffffffu, rr, k);
      ws[u] = __shfl_sync(0xffffffffu, s, k);
#pragma unroll
      for (int q = 0; q < NV; ++q) {
        v[u][q] = on[u] ? reinterpret_cast<const uint4*>(y + (size_t)row * kHidden)[q * kThreads + tid]
                        : make_uint4(0, 0, 0, 0);
      }
    }
    float ss[G];
#pragma unroll
    for (int u = 0; u < G; ++u) {
      ss[u] = 0.f;
#pragma unroll
      for (int q = 0; q < NV; ++q) {
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v[u][q]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(h[i]);
          const float x0 = f.x * w[q * 8 + 2 * i], x1 = f.y * w[q * 8 + 2 * i + 1];
          ss[u] += x0 * x0 + x1 * x1;
        }
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
        ss[u] += __shfl_xor_sync(0xffffffffu, ss[u], o);
    }
    if (lane == 0) {
#pragma unroll
      for (int u = 0; u < G; ++u)
        red[j0 + u][warp] = ss[u];
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < G; ++u) {
      if (on[u]) {
        float tot = 0.f;
#pragma unroll
        for (int i = 0; i < NW; ++i)
          tot += red[j0 + u][i];
        const float rstd = rsqrtf(tot / kHidden + eps);
#pragma unroll
        for (int q = 0; q < NV; ++q) {
          const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v[u][q]);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 f = __bfloat1622float2(h[i]);
            acc[q * 8 + 2 * i] = __fmaf_rn(f.x * w[q * 8 + 2 * i] * rstd, ws[u], acc[q * 8 + 2 * i]);
            acc[q * 8 + 2 * i + 1] = __fmaf_rn(f.y * w[q * 8 + 2 * i + 1] * rstd, ws[u], acc[q * 8 + 2 * i + 1]);
          }
        }
      }
    }
  }
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)tok * kHidden);
#pragma unroll
  for (int q = 0; q < NV; ++q) {
    uint4 o;
    __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      b2[i] = __floats2bfloat162_rn(acc[q * 8 + 2 * i], acc[q * 8 + 2 * i + 1]);
    dst[q * kThreads + tid] = o;
  }
}

SGL_DEVICE void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
SGL_DEVICE void cp_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int N>
SGL_DEVICE void cp_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// Pipelined combine for large T: a block takes 8 tokens (one warp each in the route scan), flattens their local
// routes token-major and streams the rows through a kStages-slot shared-memory ring with cp.async, so kStages - 1
// rows stay in flight while the current one is normalized. Each thread copies and reads only its own chunks.
template <int kStages>
__global__ void __launch_bounds__(256, 4) combine_pipelined_kernel(
    const __nv_bfloat16* __restrict__ y,
    const int* __restrict__ rrow,
    const float* __restrict__ topw,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    float eps) {
  constexpr int kTokens = 8, kThreads = 256, NV = 2, NW = 8;
  extern __shared__ __align__(16) uint8_t row_ring[];  // kStages x 8 KB
  __shared__ int s_row[kTokens * kTopK], s_tok[kTokens * kTopK], s_cnt[kTokens];
  __shared__ float s_w[kTokens * kTopK];
  __shared__ float red[2][NW];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int t0 = blockIdx.x * kTokens;
  pdl_enter();
  const int tk = t0 + warp;
  int rr = -1;
  float s = 0.f;
  if (tk < num_tokens && lane < kTopK) {
    rr = rrow[tk * kTopK + lane];
    s = topw[tk * kTopK + lane];
  }
  const unsigned m = __ballot_sync(0xffffffffu, rr >= 0);
  if (lane == 0) s_cnt[warp] = tk < num_tokens ? __popc(m) : -1;
  __syncthreads();
  int base = 0, R = 0;
#pragma unroll
  for (int i = 0; i < kTokens; ++i) {
    const int c = s_cnt[i] > 0 ? s_cnt[i] : 0;
    if (i < warp) base += c;
    R += c;
  }
  if (rr >= 0) {
    const int j = base + __popc(m & ((1u << lane) - 1u));
    s_row[j] = rr;
    s_w[j] = s;
    s_tok[j] = warp;
  }
  if (tk < num_tokens && m == 0u) {  // no local route: a zero row
    uint4* dst = reinterpret_cast<uint4*>(out + (size_t)tk * kHidden);
#pragma unroll
    for (int q = 0; q < 16; ++q)
      dst[q * 32 + lane] = make_uint4(0, 0, 0, 0);
  }
  __syncthreads();
  const uint32_t ring_s = smem_u32(row_ring);
  auto issue = [&](int r) {
    const uint4* src = reinterpret_cast<const uint4*>(y + (size_t)s_row[r] * kHidden);
    const uint32_t sl = ring_s + (r % kStages) * kRowBytes;
#pragma unroll
    for (int q = 0; q < NV; ++q)
      cp_async16(sl + (q * kThreads + tid) * 16, src + q * kThreads + tid);
  };
#pragma unroll
  for (int r = 0; r < kStages - 1; ++r) {
    if (r < R) issue(r);
    cp_commit();
  }
  float w[NV * 8];
#pragma unroll
  for (int q = 0; q < NV; ++q) {
    const uint4 g = __ldg(reinterpret_cast<const uint4*>(norm_weight + (q * kThreads + tid) * 8));
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&g);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(h[i]);
      w[q * 8 + 2 * i] = f.x;
      w[q * 8 + 2 * i + 1] = f.y;
    }
  }
  float acc[NV * 8];
#pragma unroll
  for (int i = 0; i < NV * 8; ++i)
    acc[i] = 0.f;
  for (int r = 0; r < R; ++r) {
    if (r + kStages - 1 < R) issue(r + kStages - 1);
    cp_commit();
    cp_wait<kStages - 1>();
    const uint4* sl = reinterpret_cast<const uint4*>(row_ring + (r % kStages) * kRowBytes);
    uint4 v[NV];
#pragma unroll
    for (int q = 0; q < NV; ++q)
      v[q] = sl[q * kThreads + tid];
    float ss = 0.f;
#pragma unroll
    for (int q = 0; q < NV; ++q) {
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v[q]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(h[i]);
        const float x0 = f.x * w[q * 8 + 2 * i], x1 = f.y * w[q * 8 + 2 * i + 1];
        ss += x0 * x0 + x1 * x1;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[r & 1][warp] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int i = 0; i < NW; ++i)
      tot += red[r & 1][i];
    const float rstd = rsqrtf(tot / kHidden + eps);
#pragma unroll
    for (int q = 0; q < NV; ++q) {
      const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v[q]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(h[i]);
        acc[q * 8 + 2 * i] = __fmaf_rn(f.x * w[q * 8 + 2 * i] * rstd, s_w[r], acc[q * 8 + 2 * i]);
        acc[q * 8 + 2 * i + 1] = __fmaf_rn(f.y * w[q * 8 + 2 * i + 1] * rstd, s_w[r], acc[q * 8 + 2 * i + 1]);
      }
    }
    if (r + 1 == R || s_tok[r + 1] != s_tok[r]) {  // the token's last route: write its row
      uint4* dst = reinterpret_cast<uint4*>(out + (size_t)(t0 + s_tok[r]) * kHidden);
#pragma unroll
      for (int q = 0; q < NV; ++q) {
        uint4 o;
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
        for (int i = 0; i < 4; ++i)
          b2[i] = __floats2bfloat162_rn(acc[q * 8 + 2 * i], acc[q * 8 + 2 * i + 1]);
        dst[q * kThreads + tid] = o;
      }
#pragma unroll
      for (int i = 0; i < NV * 8; ++i)
        acc[i] = 0.f;
    }
  }
  cp_wait<0>();
}

// ---------------------------------------------------------------------------------------------------------------
// Load-time repack of one expert: checkpoint NVFP4 [N, K / 2] codes (element 2i in the low nibble) and [N, K / 16]
// e4m3 scales -> [N / 128][64] weight blocks of 4096 code bytes then 512 scale bytes. Within an n-tile, consumer warp
// q's 16 rows are rows g (half 0) and g + 8 (half 1); for w13 those are gate row 64 nt + 8 q + g and the matching up
// row. One 32-bit word holds the 8 codes of (warp q, lane (g, t), k16 step j): (half, k half hk, element b).
// Scales are stored the way stock's Marlin path reads them, so the kernel's one decode is exact for every byte but
// NaN (rejected on the host): a negative scale acts as its magnitude, and an exponent-field-0 scale (zero or
// subnormal) as 0, stored as the normal byte 0x08 with its 16 codes zeroed.
// ---------------------------------------------------------------------------------------------------------------

// Bit positions of (m0, m1, m2, sign) for each nibble slot of a word, and the slot of (half, hk, b): see dequant8.
__constant__ uint8_t kCodeBitPos[8][4] = {
    {30, 26, 27, 29},
    {3, 4, 5, 12},
    {0, 1, 2, 9},
    {6, 7, 8, 15},
    {14, 10, 11, 13},
    {19, 20, 21, 28},
    {16, 17, 18, 25},
    {22, 23, 24, 31}};
__constant__ uint8_t kCodeSlot[8] = {3, 7, 1, 5, 2, 6, 0, 4};

SGL_DEVICE int repacked_source_row(int nt, int q, int half, int g, int n_rows, bool gated) {
  return gated ? half * (n_rows / 2) + 64 * nt + 8 * q + g : nt * 128 + q * 16 + half * 8 + g;
}

SGL_DEVICE bool scale_reads_zero(uint8_t b) {
  return (b & 0x78) == 0;
}

__global__ void repack_kernel(
    const uint8_t* __restrict__ codes_in,
    const uint8_t* __restrict__ scales_in,
    uint8_t* __restrict__ weights_out,
    int n_rows,
    bool gated) {
  const int n_words = n_rows / 128 * kKBlocks * (kCodeBytes / 4);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_words; i += gridDim.x * blockDim.x) {
    const int block = i / 1024, nt = block / kKBlocks, ks = block % kKBlocks, w = i % 1024;
    const int q = w >> 7, g = (w >> 4) & 7, t = (w >> 2) & 3, j = w & 3;
    uint32_t word = 0;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int src = repacked_source_row(nt, q, half, g, n_rows, gated);
      if (scale_reads_zero(scales_in[(size_t)src * (kHidden / 16) + ks * 4 + j])) continue;
#pragma unroll
      for (int hk = 0; hk < 2; ++hk) {
        const uint8_t byte = codes_in[(size_t)src * (kHidden / 2) + ks * 32 + j * 8 + hk * 4 + t];
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          const uint32_t code = (byte >> (4 * b)) & 15u;
          const uint8_t* pos = kCodeBitPos[kCodeSlot[half * 4 + hk * 2 + b]];
#pragma unroll
          for (int bit = 0; bit < 4; ++bit)
            word |= ((code >> bit) & 1u) << pos[bit];
        }
      }
    }
    *reinterpret_cast<uint32_t*>(weights_out + (size_t)block * kWeightBytes + w * 4) = word;
  }
  const int n_scales = n_rows / 128 * kKBlocks * kScaleBytes;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_scales; i += gridDim.x * blockDim.x) {
    const int block = i / kScaleBytes, nt = block / kKBlocks, ks = block % kKBlocks, s = i % kScaleBytes;
    const int half = s & 1, j = (s >> 1) & 3, g = (s >> 3) & 7, q = s >> 6;
    const int src = repacked_source_row(nt, q, half, g, n_rows, gated);
    const uint8_t b = scales_in[(size_t)src * (kHidden / 16) + ks * 4 + j];
    weights_out[(size_t)block * kWeightBytes + kCodeBytes + s] = scale_reads_zero(b) ? 0x08 : (b & 0x7F);
  }
}

}  // namespace muse_pf2

// ---------------------------------------------------------------------------------------------------------------
// Host entry points
// ---------------------------------------------------------------------------------------------------------------

/// \brief Route map, gather, combine and repack of the Muse Spark pf2 MoE (one EP rank's 32 local experts).
struct MusePf2Glue {
  /// \brief Local expert and row position of every route, per-expert counts; zeroes `counters`.
  /// \param topk_ids [T, 8] int32 global expert ids.
  /// \param local_ids [T, 8] int32 out: local expert, or -1 for another rank's expert.
  /// \param positions [T, 8] int32 out: the route's row within its expert, in route order.
  /// \param counts [32] int32 out: routes per local expert.
  /// \param block_counts [B, 32] int32 scratch: per-block counts when T * 8 > 16384 (B >= ceil(T * 8 / 4096)).
  /// \param counters [1 + max tiles] int32 out: zeroed (expert kernel work counter and per-tile done counts).
  /// \param expert_offset Global id of local expert 0.
  static void route_map(
      tvm::ffi::TensorView topk_ids,
      tvm::ffi::TensorView local_ids,
      tvm::ffi::TensorView positions,
      tvm::ffi::TensorView counts,
      tvm::ffi::TensorView block_counts,
      tvm::ffi::TensorView counters,
      int64_t expert_offset) {
    using namespace host;
    auto T = SymbolicSize{"num_tokens"};
    auto B = SymbolicSize{"route_map_blocks"};
    auto Z = SymbolicSize{"num_counters"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({T, muse_pf2::kTopK}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
    TensorMatcher({T, muse_pf2::kTopK}).with_dtype<int32_t>().with_device(device).verify(local_ids);
    TensorMatcher({T, muse_pf2::kTopK}).with_dtype<int32_t>().with_device(device).verify(positions);
    TensorMatcher({muse_pf2::kLocalExperts}).with_dtype<int32_t>().with_device(device).verify(counts);
    TensorMatcher({B, muse_pf2::kLocalExperts}).with_dtype<int32_t>().with_device(device).verify(block_counts);
    TensorMatcher({Z}).with_dtype<int32_t>().with_device(device).verify(counters);
    const int num_routes = static_cast<int>(T.unwrap() * muse_pf2::kTopK);
    const int blocks = muse_pf2::route_map_blocks(num_routes);
    RuntimeCheck(blocks == 1 || static_cast<int>(B.unwrap()) >= blocks, "route_map needs ", blocks, " block counts");
    LaunchKernel(blocks, muse_pf2::kRouteMapThreads, device.unwrap())
        .enable_pdl(true)(
            muse_pf2::route_map_kernel,
            static_cast<const int*>(topk_ids.data_ptr()),
            static_cast<int*>(local_ids.data_ptr()),
            static_cast<int*>(positions.data_ptr()),
            static_cast<int*>(blocks == 1 ? counts.data_ptr() : block_counts.data_ptr()),
            static_cast<int*>(counters.data_ptr()),
            static_cast<int>(Z.unwrap()),
            num_routes,
            static_cast<int>(expert_offset));
    if (blocks == 1) return;
    LaunchKernel(blocks, muse_pf2::kRouteMapThreads, device.unwrap())
        .enable_pdl(true)(
            muse_pf2::route_offset_kernel,
            static_cast<const int*>(local_ids.data_ptr()),
            static_cast<int*>(positions.data_ptr()),
            static_cast<const int*>(block_counts.data_ptr()),
            static_cast<int*>(counts.data_ptr()),
            num_routes);
  }

  /// \brief Pre-expert RMSNorm of every token into its routes' rows (tile layout), and the tile plan.
  /// \param x [T, 4096] bf16 expert input.
  /// \param norm_weight [4096] bf16 effective pre-expert norm weight.
  /// \param xt [rows, 4096] bf16 out: the routed rows in tile layout.
  /// \param rrow [T, 8] int32 out: each route's row, or -1.
  /// \param tiles [max tiles, 4] int32 out; num_tiles [1] int32 out.
  static void gather(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView norm_weight,
      tvm::ffi::TensorView local_ids,
      tvm::ffi::TensorView positions,
      tvm::ffi::TensorView counts,
      tvm::ffi::TensorView xt,
      tvm::ffi::TensorView rrow,
      tvm::ffi::TensorView tiles,
      tvm::ffi::TensorView num_tiles,
      int64_t order,
      bool fine,
      double eps) {
    using namespace host;
    auto T = SymbolicSize{"num_tokens"};
    auto R = SymbolicSize{"rows"};
    auto M = SymbolicSize{"max_tiles"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({T, muse_pf2::kHidden}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({muse_pf2::kHidden}).with_dtype<bf16_t>().with_device(device).verify(norm_weight);
    TensorMatcher({T, muse_pf2::kTopK}).with_dtype<int32_t>().with_device(device).verify(local_ids);
    TensorMatcher({T, muse_pf2::kTopK}).with_dtype<int32_t>().with_device(device).verify(positions);
    TensorMatcher({T, muse_pf2::kTopK}).with_dtype<int32_t>().with_device(device).verify(rrow);
    TensorMatcher({muse_pf2::kLocalExperts}).with_dtype<int32_t>().with_device(device).verify(counts);
    TensorMatcher({R, muse_pf2::kHidden}).with_dtype<bf16_t>().with_device(device).verify(xt);
    TensorMatcher({M, 4}).with_dtype<int32_t>().with_device(device).verify(tiles);
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(num_tiles);
    const int num_tokens = static_cast<int>(T.unwrap());
    LaunchKernel(num_tokens + 1, 256, device.unwrap())
        .enable_pdl(true)(
            muse_pf2::gather_kernel,
            static_cast<const bf16_t*>(x.data_ptr()),
            static_cast<const bf16_t*>(norm_weight.data_ptr()),
            static_cast<const int*>(local_ids.data_ptr()),
            static_cast<const int*>(positions.data_ptr()),
            static_cast<const int*>(counts.data_ptr()),
            static_cast<uint8_t*>(xt.data_ptr()),
            static_cast<int*>(rrow.data_ptr()),
            static_cast<int4*>(tiles.data_ptr()),
            static_cast<int*>(num_tiles.data_ptr()),
            num_tokens,
            static_cast<int>(order),
            fine,
            static_cast<float>(eps));
  }

  /// \brief Weight-first post-expert RMSNorm per route and the routing-weighted sum.
  /// \param y [rows, 4096] bf16 expert outputs; rrow [T, 8] int32 from gather; topk_weights [T, 8] fp32.
  /// \param norm_weight [4096] bf16 effective post-expert norm weight; out [T, 4096] bf16.
  static void combine(
      tvm::ffi::TensorView y,
      tvm::ffi::TensorView rrow,
      tvm::ffi::TensorView topk_weights,
      tvm::ffi::TensorView norm_weight,
      tvm::ffi::TensorView out,
      double eps) {
    using namespace host;
    auto T = SymbolicSize{"num_tokens"};
    auto R = SymbolicSize{"rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({R, muse_pf2::kHidden}).with_dtype<bf16_t>().with_device(device).verify(y);
    TensorMatcher({T, muse_pf2::kTopK}).with_dtype<int32_t>().with_device(device).verify(rrow);
    TensorMatcher({T, muse_pf2::kTopK}).with_dtype<fp32_t>().with_device(device).verify(topk_weights);
    TensorMatcher({muse_pf2::kHidden}).with_dtype<bf16_t>().with_device(device).verify(norm_weight);
    TensorMatcher({T, muse_pf2::kHidden}).with_dtype<bf16_t>().with_device(device).verify(out);
    const int num_tokens = static_cast<int>(T.unwrap());
    const auto* y_ptr = static_cast<const bf16_t*>(y.data_ptr());
    const auto* rrow_ptr = static_cast<const int*>(rrow.data_ptr());
    const auto* w_ptr = static_cast<const float*>(topk_weights.data_ptr());
    const auto* g_ptr = static_cast<const bf16_t*>(norm_weight.data_ptr());
    auto* out_ptr = static_cast<bf16_t*>(out.data_ptr());
    // Measured on H200 (prefill layer): one block per token below 2048 tokens, the pipelined kernel from there.
    if (num_tokens < 2048) {
      LaunchKernel(num_tokens, 128, device.unwrap())
          .enable_pdl(true)(
              muse_pf2::combine_kernel<2>, y_ptr, rrow_ptr, w_ptr, g_ptr, out_ptr, static_cast<float>(eps));
    } else {
      constexpr int kStages = 4;
      LaunchKernel((num_tokens + 7) / 8, 256, device.unwrap(), kStages * muse_pf2::kRowBytes)
          .enable_pdl(true)(
              muse_pf2::combine_pipelined_kernel<kStages>,
              y_ptr,
              rrow_ptr,
              w_ptr,
              g_ptr,
              out_ptr,
              num_tokens,
              static_cast<float>(eps));
    }
  }

  /// \brief Load-time repack of one expert matrix into the kernel's weight blocks (no e4m3 NaN scale bytes).
  /// \param codes_in [N, 2048] uint8; scales_in [N, 256] uint8 (e4m3 bytes).
  /// \param weights_out [N, 2304] uint8: [N / 128][64] blocks of 4096 code bytes then 512 scale bytes.
  /// \param gated w13: interleave gate rows [0, N / 2) and up rows [N / 2, N) in groups of 8.
  static void
  repack(tvm::ffi::TensorView codes_in, tvm::ffi::TensorView scales_in, tvm::ffi::TensorView weights_out, bool gated) {
    using namespace host;
    auto N = SymbolicSize{"rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({N, muse_pf2::kHidden / 2}).with_dtype<uint8_t>().with_device(device).verify(codes_in);
    TensorMatcher({N, muse_pf2::kHidden / 16}).with_dtype<uint8_t>().with_device(device).verify(scales_in);
    TensorMatcher({N, muse_pf2::kHidden / 2 + muse_pf2::kHidden / 16})
        .with_dtype<uint8_t>()
        .with_device(device)
        .verify(weights_out);
    const int n_rows = static_cast<int>(N.unwrap());
    RuntimeCheck(n_rows % 128 == 0, "repack needs whole 128-row n-tiles, got ", n_rows);
    LaunchKernel(1024, 256, device.unwrap())(
        muse_pf2::repack_kernel,
        static_cast<const uint8_t*>(codes_in.data_ptr()),
        static_cast<const uint8_t*>(scales_in.data_ptr()),
        static_cast<uint8_t*>(weights_out.data_ptr()),
        n_rows,
        gated);
  }
};

}  // namespace sglang
