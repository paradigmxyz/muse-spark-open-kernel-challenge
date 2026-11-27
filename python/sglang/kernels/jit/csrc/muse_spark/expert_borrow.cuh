// Expert borrow for the Muse Spark NVFP4 bank in SP prefill (the one-chain form): every rank holds
// all rows and global top-8 ids, so every rank plans the same moves from the same integers.
// All integer work: no output depends on thread or launch order.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include "nvfp4_experts_kernels.cuh"
#include <cstdint>

namespace sglang::expert_borrow {

using nvfp4_experts::cls_mt;
using nvfp4_experts::kChunkBytes;
using nvfp4_experts::kClassFull;
using nvfp4_experts::kHidden;
using nvfp4_experts::kKSteps;
using nvfp4_experts::kNumClasses;
using nvfp4_experts::kRouteChunk;
using nvfp4_experts::kRouteMultiPerThread;
using nvfp4_experts::kRouteThreads;

inline constexpr int kRanks = 8;
inline constexpr int kExperts = 256;
inline constexpr int kRankExperts = kExperts / kRanks;
inline constexpr int kMaxSlots = 3;  // receptions per rank (k)
inline constexpr int kMaxMoves = kRanks * kMaxSlots;
inline constexpr int kMoveCols = 5;  // expert, donor, receiver, tiles, receiver slot
inline constexpr int kScratchSlots = 8;
inline constexpr int kMaxTiles = 128;  // tiles moved per plan
inline constexpr int kFull = nvfp4_experts::cls_bn(kClassFull);
inline constexpr int kW13Chunks = 2 * kHidden / 128;
inline constexpr int kW2Chunks = kHidden / 128;
inline constexpr int64_t kW13Bytes = int64_t{kW13Chunks} * kKSteps * kChunkBytes;
inline constexpr int64_t kW2Bytes = int64_t{kW2Chunks} * kKSteps * kChunkBytes;
inline constexpr int kPullThreads = 512;
inline constexpr int kPlanThreads = kExperts;
inline constexpr int kSegs = kRouteChunk / 32;  // 32-route warp segments of a chunk, in token order

static_assert(kFull == 256 && cls_mt(kClassFull) == 1, "the plan moves one-chain 256-route tiles");
static_assert(kSegs == 2 * 32 && kMaxMoves <= kRouteThreads / 32, "remap: two segments a lane, one warp a move");
static_assert(
    kPlanThreads == kExperts && kPlanThreads == kFull && kRanks == 8 && kMaxMoves * kMoveCols <= kPlanThreads,
    "plan: 256 threads (8 warps = 8 receivers x 32 experts)");
static_assert(kW13Bytes % 16 == 0 && kW2Bytes % 16 == 0, "16-byte pulls");

// SM cost of an expert's cnt routes in the one-chain call: its tiles as the route kernels form them.
SGL_DEVICE int64_t expert_cost(int cnt, const uint32_t* __restrict__ split_table, const int64_t* tile_cost) {
  int peel = 0, ntab = 0;
  uint32_t code = 0;
  nvfp4_experts::expert_tiles(cnt, split_table, peel, ntab, code);
  int64_t c = peel * tile_cost[kClassFull];
  for (int j = 0; j < ntab; ++j)
    c += tile_cost[(code >> (4 * j)) & 15];
  return c;
}

// SM cost of a receiver's separate call over `tiles` full tiles: whole waves of the persistent grid.
SGL_DEVICE int64_t borrowed_cost(int tiles, int64_t c13, int64_t c2, int sms) {
  const int u13 = tiles * kW13Chunks / cls_mt(kClassFull), u2 = tiles * kW2Chunks / cls_mt(kClassFull);
  return int64_t{sms} * (device::div_ceil(u13, sms) * c13 + device::div_ceil(u2, sms) * c2);
}

// The plan's time model, in the costs' units: kUnitsPerUs a microsecond (an H200's measured slope); a receiver of
// `slots` copies pulls them in 92 + 78 slots us on kPullCtas CTAs (muse_spark_nvfp4_moe._BORROW_PULL_CTAS) taken
// from its home call, then runs its separate call, whose first rounds cost 6.4 us.
inline constexpr int64_t kUnitsPerUs = 20872;
inline constexpr int kPullCtas = 24;
inline constexpr int64_t kCallRounds = (64 * kUnitsPerUs + 5) / 10;

SGL_DEVICE int64_t pull_time(int slots) {
  return kUnitsPerUs * (92 + 78 * slots);
}

SGL_DEVICE int64_t pull_tax(int slots, int sms) {
  return (pull_time(slots) * min(kPullCtas, sms) + sms - 1) / sms;
}

template <typename T>
SGL_DEVICE T warp_sum(T v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Routes per global expert of each kRouteChunk-route chunk into its row of counts_rows.
__global__ void __launch_bounds__(kRouteThreads)
    count_kernel(const int* __restrict__ ids, int n_routes, int* __restrict__ counts_rows) {
  __shared__ int s_cnt[kExperts];
  const int tid = threadIdx.x;
  if (tid < kExperts) s_cnt[tid] = 0;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < kRouteMultiPerThread; ++i) {
    const int r = blockIdx.x * kRouteChunk + i * kRouteThreads + tid;
    if (r < n_routes) {
      const int id = ids[r];
      if (static_cast<unsigned>(id) < kExperts) atomicAdd(&s_cnt[id], 1);
    }
  }
  __syncthreads();
  if (tid < kExperts) counts_rows[blockIdx.x * kExperts + tid] = s_cnt[tid];
}

// Lexicographic order of the plan's 3-word keys.
SGL_DEVICE bool key_less(const uint64_t (&a)[3], const uint64_t (&b)[3]) {
  return a[0] != b[0] ? a[0] < b[0] : a[1] != b[1] ? a[1] < b[1] : a[2] < b[2];
}

template <int kStart = 16>
SGL_DEVICE void warp_min_key(uint64_t (&v)[3]) {
#pragma unroll
  for (int o = kStart; o > 0; o >>= 1) {
    uint64_t w[3];
#pragma unroll
    for (int i = 0; i < 3; ++i)
      w[i] = __shfl_xor_sync(0xffffffffu, v[i], o);
    if (key_less(w, v))
#pragma unroll
      for (int i = 0; i < 3; ++i)
        v[i] = w[i];
  }
}

// One CTA. Rank r owns experts 32 r .. 32 r + 31. Costs are SM time in hundredths of kilocycles, summed over
// the SMs. A rank finishes at its home cost H, or as a receiver of b tiles in a slots at
// max(pull_time(a), H + pull_tax(a)) + borrowed_cost(b) + kCallRounds. Below min_routes routes in all every move row
// is -1. Each update, from one snapshot: donors by finish descending (ties lower rank); the first donor s with
// any candidate gives the update. A candidate is an expert e of s with a whole tile at home, a receiver h != s
// (e's holder if it has one, else a rank with fewer than k slots) and d tiles, d one of the two around the first
// d where s's finish X(d) is at most h's Y(d), both below s's finish; the least (max, min, new copy, -routes
// left, e, h, d) wins. At most kMaxTiles tiles move. Rows: experts in order of their first update, the slot
// the receiver's next.
__global__ void __launch_bounds__(kPlanThreads) plan_kernel(
    const int* __restrict__ counts_rows,
    int num_rows,
    const uint32_t* __restrict__ split_table,
    const int* __restrict__ unit_cost,
    int sms,
    int min_routes,
    int k,
    int num_moves,
    int* __restrict__ moves) {
  __shared__ int s_left[kExperts], s_row[kExperts];
  __shared__ int64_t s_tile[kNumClasses], s_ecost[4 * kFull], s_bcost[kMaxTiles + 1], s_cost[kExperts];
  __shared__ int64_t s_pt[kMaxSlots + 2], s_px[kMaxSlots + 2];
  __shared__ int64_t s_home[kRanks], s_fin[kRanks], s_xpull[kRanks], s_xtax[kRanks], s_xadd[kRanks];
  __shared__ int64_t s_ybase[kRanks][2];
  __shared__ int s_tiles[kRanks], s_slots[kRanks], s_order[kRanks], s_routes[kRanks];
  __shared__ int s_rows[kMaxMoves][kMoveCols];
  __shared__ uint64_t s_win[kRanks][3];
  __shared__ int s_used, s_nrows, s_found;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int64_t c13 = unit_cost[2 * kClassFull], c2 = unit_cost[2 * kClassFull + 1];
  const auto ecost = [&](int n) {
    return n < 4 * kFull ? s_ecost[n] : (n / kFull - 3) * s_tile[kClassFull] + s_ecost[n % kFull + 3 * kFull];
  };
  const auto rank_terms = [&] {
    if (lane < kRanks) {
      const int a = s_slots[lane], b = s_tiles[lane];
      const int64_t h = s_home[lane];
      s_xpull[lane] = s_pt[a];
      s_xtax[lane] = s_px[a];
      s_xadd[lane] = a ? s_bcost[b] + kCallRounds : 0;
      s_fin[lane] = max(s_xpull[lane], h + s_xtax[lane]) + s_xadd[lane];
      s_ybase[lane][0] = a ? max(s_pt[a], h + s_px[a]) + kCallRounds : 0;
      s_ybase[lane][1] = max(s_pt[a + 1], h + s_px[a + 1]) + kCallRounds;
    }
    __syncwarp();
    if (lane < kRanks) {
      int p = 0;
      for (int r = 0; r < kRanks; ++r)
        p += s_fin[r] > s_fin[lane] || (s_fin[r] == s_fin[lane] && r < lane);
      s_order[p] = lane;
    }
  };

  int c = 0, r = 0;
  for (; r + 3 < num_rows; r += 4)
    c += counts_rows[r * kExperts + tid] + counts_rows[(r + 1) * kExperts + tid] +
         counts_rows[(r + 2) * kExperts + tid] + counts_rows[(r + 3) * kExperts + tid];
  for (; r < num_rows; ++r)
    c += counts_rows[r * kExperts + tid];
  if (tid < kNumClasses) {
    const int mt = cls_mt(tid);
    s_tile[tid] = int64_t{kW13Chunks / mt} * unit_cost[2 * tid] + int64_t{kW2Chunks / mt} * unit_cost[2 * tid + 1];
  }
  if (tid <= kMaxTiles) s_bcost[tid] = borrowed_cost(tid, c13, c2, sms);
  if (tid <= kMaxSlots + 1) {
    s_pt[tid] = tid ? pull_time(tid) : 0;
    s_px[tid] = tid ? pull_tax(tid, sms) : 0;
  }
  if (tid < kMaxMoves * kMoveCols) s_rows[tid / kMoveCols][tid % kMoveCols] = -1;
  __syncthreads();
#pragma unroll
  for (int m = 0; m < 4; ++m)
    s_ecost[m * kExperts + tid] = expert_cost(m * kExperts + tid, split_table, s_tile);
  __syncthreads();
  s_left[tid] = c;
  s_row[tid] = -1;
  s_cost[tid] = ecost(c);
  const int64_t home = warp_sum(s_cost[tid]);
  const int routes = warp_sum(c);
  if (lane == 0) {
    s_home[warp] = home;
    s_routes[warp] = routes;
    s_tiles[warp] = 0;
    s_slots[warp] = 0;
  }
  if (tid == 0) s_used = s_nrows = 0;
  __syncthreads();
  int total = 0;
  for (int i = 0; i < kRanks; ++i)
    total += s_routes[i];
  if (warp == 0) rank_terms();
  __syncthreads();

  const int64_t tfull = s_tile[kClassFull];
  while (total >= min_routes && s_used < kMaxTiles) {
    for (int p = 0; p < kRanks; ++p) {
      const int s = s_order[p];
      const int e = s * kRankExperts + lane;
      const int h = warp;
      uint64_t best[3] = {~0ull, ~0ull, ~0ull};
      if (h != s) {
        const int left = s_left[e], row = s_row[e];
        const int n = min(left / kFull, kMaxTiles - s_used);
        const int fresh = row < 0;
        if (n > 0 && (fresh ? s_slots[h] < k : s_rows[row][2] == h)) {
          const int64_t top = s_fin[s], rest = s_home[s] - s_cost[e];
          const int64_t ybase = s_ybase[h][fresh];
          const int b = s_tiles[h];
          if (ybase + s_bcost[b + 1] < top) {
            const int64_t xpull = s_xpull[s], xtax = s_xtax[s], xadd = s_xadd[s];
            const int rem = left & (kFull - 1), q0 = left >> 8;
            const int64_t e3 = s_ecost[rem + 3 * kFull];
            const auto X = [&](int d) {
              const int q = q0 - d;
              const int64_t ec = q < 4 ? s_ecost[q * kFull + rem] : (q - 3) * tfull + e3;
              return max(xpull, rest + ec + xtax) + xadd;
            };
            const auto Y = [&](int d) { return ybase + s_bcost[b + d]; };
            int lo = 1, hi = n + 1;
            while (lo < hi) {
              const int mid = (lo + hi) >> 1;
              if (X(mid) <= Y(mid))
                hi = mid;
              else
                lo = mid + 1;
            }
            for (int d = max(1, lo - 1); d <= min(lo, n); ++d) {
              const int64_t x = X(d), y = Y(d), hi_t = max(x, y);
              if (hi_t >= top) continue;
              const uint64_t key[3] = {
                  uint64_t(hi_t),
                  uint64_t(min(x, y)) << 1 | uint64_t(fresh),
                  uint64_t(0x7fffffff - left) << 32 | uint64_t(e) << 16 | uint64_t(h) << 8 | uint64_t(d)};
              if (key_less(key, best))
                for (int j = 0; j < 3; ++j)
                  best[j] = key[j];
            }
          }
        }
      }
      if (__any_sync(0xffffffffu, best[0] != ~0ull)) warp_min_key(best);
      if (lane == 0)
        for (int j = 0; j < 3; ++j)
          s_win[warp][j] = best[j];
      __syncthreads();
      if (warp == 0) {
        uint64_t w[3] = {
            lane < kRanks ? s_win[lane][0] : ~0ull,
            lane < kRanks ? s_win[lane][1] : ~0ull,
            lane < kRanks ? s_win[lane][2] : ~0ull};
        warp_min_key<4>(w);
        if (lane == 0) {
          s_found = w[0] != ~0ull;
          if (s_found) {
            const int we = (w[2] >> 16) & 255, wh = (w[2] >> 8) & 255, wd = w[2] & 255, ws = we / kRankExperts;
            int mr = s_row[we];
            if (mr < 0) {
              mr = s_row[we] = s_nrows++;
              s_rows[mr][0] = we;
              s_rows[mr][1] = ws;
              s_rows[mr][2] = wh;
              s_rows[mr][3] = 0;
              s_rows[mr][4] = s_slots[wh]++;
            }
            s_rows[mr][3] += wd;
            s_tiles[wh] += wd;
            s_used += wd;
            s_left[we] -= wd * kFull;
            const int64_t now = ecost(s_left[we]);
            s_home[ws] += now - s_cost[we];
            s_cost[we] = now;
          }
        }
        __syncwarp();
        if (s_found) rank_terms();
      }
      __syncthreads();
      if (s_found) break;
    }
    if (!s_found) break;
  }
  if (tid < num_moves * kMoveCols) moves[tid] = s_rows[tid / kMoveCols][tid % kMoveCols];
}

// A route of a moved expert moves when its ordinal among that expert's routes in token order is
// at least the expert's count less its moved routes.
__global__ void __launch_bounds__(kRouteThreads) remap_kernel(
    const int* __restrict__ ids,
    int n_routes,
    const int* __restrict__ counts_rows,
    int num_rows,
    const int* __restrict__ moves,
    int num_moves,
    int rank,
    int* __restrict__ home_ids,
    int* __restrict__ borrowed_ids) {
  __shared__ int s_move[kExperts];
  __shared__ int s_seg[kSegs][kMaxMoves];
  __shared__ int s_base[kMaxMoves], s_first[kMaxMoves], s_drop[kMaxMoves], s_slot[kMaxMoves];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tid < kExperts) s_move[tid] = -1;
  for (int i = tid; i < kSegs * kMaxMoves; i += kRouteThreads)
    s_seg[i / kMaxMoves][i % kMaxMoves] = 0;
  __syncthreads();
  if (warp < num_moves) {
    const int* mv = moves + warp * kMoveCols;
    const int e = mv[0];
    if (e >= 0) {
      int before = 0, total = 0;
      for (int c = lane; c < num_rows; c += 32) {
        const int v = counts_rows[c * kExperts + e];
        total += v;
        before += c < static_cast<int>(blockIdx.x) ? v : 0;
      }
      before = warp_sum(before);
      total = warp_sum(total);
      if (lane == 0) {
        s_move[e] = warp;
        s_base[warp] = before;
        s_first[warp] = total - mv[3] * kFull;
        s_drop[warp] = mv[1] == rank;
        s_slot[warp] = mv[2] == rank ? mv[4] : -1;
      }
    }
  }
  __syncthreads();

  int id[kRouteMultiPerThread], m[kRouteMultiPerThread], ord[kRouteMultiPerThread];
#pragma unroll
  for (int i = 0; i < kRouteMultiPerThread; ++i) {
    const int r = blockIdx.x * kRouteChunk + i * kRouteThreads + tid;
    id[i] = r < n_routes ? ids[r] : -1;
    m[i] = static_cast<unsigned>(id[i]) < kExperts ? s_move[id[i]] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, m[i]);
    ord[i] = __popc(peers & ((1u << lane) - 1));
    if (m[i] >= 0 && ord[i] == 0) s_seg[i * 32 + warp][m[i]] = __popc(peers);
  }
  __syncthreads();
  if (warp < num_moves) {
    const int a = s_seg[2 * lane][warp], b = s_seg[2 * lane + 1][warp];
    int incl = a + b;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += v;
    }
    s_seg[2 * lane][warp] = incl - a - b;
    s_seg[2 * lane + 1][warp] = incl - b;
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < kRouteMultiPerThread; ++i) {
    const int r = blockIdx.x * kRouteChunk + i * kRouteThreads + tid;
    if (r >= n_routes) continue;
    const int mi = m[i];
    const bool moved = mi >= 0 && s_base[mi] + s_seg[i * 32 + warp][mi] + ord[i] >= s_first[mi];
    home_ids[r] = moved && s_drop[mi] ? -1 : id[i];
    borrowed_ids[r] = moved ? s_slot[mi] : -1;
  }
}

SGL_DEVICE void copy16(const int4* src, int4* dst, int64_t n) {
  const int64_t stride = int64_t{gridDim.x} * kPullThreads;
  int64_t i = int64_t{blockIdx.x} * kPullThreads + threadIdx.x;
  for (; i + 3 * stride < n; i += 4 * stride) {
    int4 v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      v[j] = src[i + j * stride];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      dst[i + j * stride] = v[j];
  }
  for (; i < n; i += stride)
    dst[i] = src[i];
}

__global__ void __launch_bounds__(kPullThreads) pull_kernel(
    const int* __restrict__ moves,
    int num_moves,
    int rank,
    const int64_t* __restrict__ peer_w13,
    const int64_t* __restrict__ peer_w2,
    const int64_t* __restrict__ peer_s13,
    const int64_t* __restrict__ peer_s2,
    uint8_t* scratch_w13,
    uint8_t* scratch_w2,
    bf16_t* scratch_s13,
    bf16_t* scratch_s2,
    int* __restrict__ pulls) {
  const bool lead = blockIdx.x == 0 && threadIdx.x == 0;
  int done = 0;
  for (int i = 0; i < num_moves; ++i) {
    const int* mv = moves + i * kMoveCols;
    if (mv[0] < 0 || mv[2] != rank) continue;
    const int d = mv[1], slot = mv[4];
    const int64_t local = mv[0] - d * kRankExperts;
    const auto* w13 = reinterpret_cast<const uint8_t*>(peer_w13[d]) + local * kW13Bytes;
    const auto* w2 = reinterpret_cast<const uint8_t*>(peer_w2[d]) + local * kW2Bytes;
    copy16(reinterpret_cast<const int4*>(w13), reinterpret_cast<int4*>(scratch_w13 + slot * kW13Bytes), kW13Bytes / 16);
    copy16(reinterpret_cast<const int4*>(w2), reinterpret_cast<int4*>(scratch_w2 + slot * kW2Bytes), kW2Bytes / 16);
    if (lead) {
      scratch_s13[slot] = reinterpret_cast<const bf16_t*>(peer_s13[d])[local];
      scratch_s2[slot] = reinterpret_cast<const bf16_t*>(peer_s2[d])[local];
    }
    ++done;
  }
  if (lead) pulls[0] += done;
}

/// \brief Routes per global expert of each 2,048-route chunk.
/// \param ids int32 [R] flattened global top-8 ids.
/// \param counts_rows int32 [ceil(R / 2048), 256], out.
inline void count(const tvm::ffi::TensorView ids, const tvm::ffi::TensorView counts_rows) {
  using namespace host;
  auto R = SymbolicSize{"num_routes"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(ids);
  const int64_t n_routes = R.unwrap();
  const int64_t chunks = div_ceil(n_routes, int64_t{kRouteChunk});
  TensorMatcher({chunks, kExperts}).with_dtype<int32_t>().with_device(device_).verify(counts_rows);
  if (n_routes == 0) return;
  LaunchKernel(static_cast<uint32_t>(chunks), kRouteThreads, device_.unwrap())(
      count_kernel,
      static_cast<const int*>(ids.data_ptr()),
      static_cast<int>(n_routes),
      static_cast<int*>(counts_rows.data_ptr()));
}

/// \brief The moves of one call (plan_kernel).
/// \param counts_rows int32 [C, 256] route counts (rows are summed).
/// \param k receptions per rank, 1 to 3.
/// \param split_table int32 [1024], the one-chain route kernels' tail splits.
/// \param unit_cost int32 [13, 2] hundredths of SM kilocycles per (w13, w2) unit, per tile class.
/// \param moves int32 [8 k, 5], out.
inline void plan(
    const tvm::ffi::TensorView counts_rows,
    int64_t k,
    const tvm::ffi::TensorView split_table,
    const tvm::ffi::TensorView unit_cost,
    int64_t num_sms,
    int64_t min_routes,
    const tvm::ffi::TensorView moves) {
  using namespace host;
  auto C = SymbolicSize{"num_rows"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  TensorMatcher({C, kExperts}).with_dtype<int32_t>().with_device(device_).verify(counts_rows);
  TensorMatcher({4 * kFull}).with_dtype<int32_t>().with_device(device_).verify(split_table);
  TensorMatcher({kNumClasses, 2}).with_dtype<int32_t>().with_device(device_).verify(unit_cost);
  CHECK_HOST(k >= 1 && k <= kMaxSlots) << "expert borrow: k = " << k << ", 1 to " << kMaxSlots;
  TensorMatcher({kRanks * k, kMoveCols}).with_dtype<int32_t>().with_device(device_).verify(moves);
  CHECK_HOST(num_sms > 0) << "expert borrow: num_sms = " << num_sms;
  LaunchKernel(1, kPlanThreads, device_.unwrap())(
      plan_kernel,
      static_cast<const int*>(counts_rows.data_ptr()),
      static_cast<int>(C.unwrap()),
      static_cast<const uint32_t*>(split_table.data_ptr()),
      static_cast<const int*>(unit_cost.data_ptr()),
      static_cast<int>(num_sms),
      static_cast<int>(min_routes),
      static_cast<int>(k),
      static_cast<int>(kRanks * k),
      static_cast<int*>(moves.data_ptr()));
}

/// \brief Rank `rank`'s home ids (donated routes -1) and borrowed ids (received routes: their scratch slot).
/// \param ids int32 [R]; counts_rows int32 [ceil(R / 2048), 256] from count; moves int32 [M, 5], M <= 24.
/// \param home_ids int32 [R], out; borrowed_ids int32 [R], out.
inline void remap(
    const tvm::ffi::TensorView ids,
    const tvm::ffi::TensorView counts_rows,
    const tvm::ffi::TensorView moves,
    int64_t rank,
    const tvm::ffi::TensorView home_ids,
    const tvm::ffi::TensorView borrowed_ids) {
  using namespace host;
  auto R = SymbolicSize{"num_routes"};
  auto M = SymbolicSize{"num_moves"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(ids).verify(home_ids).verify(borrowed_ids);
  const int64_t n_routes = R.unwrap();
  const int64_t chunks = div_ceil(n_routes, int64_t{kRouteChunk});
  TensorMatcher({chunks, kExperts}).with_dtype<int32_t>().with_device(device_).verify(counts_rows);
  TensorMatcher({M, kMoveCols}).with_dtype<int32_t>().with_device(device_).verify(moves);
  CHECK_HOST(M.unwrap() <= kMaxMoves) << "expert borrow: " << M.unwrap() << " move rows, at most " << kMaxMoves;
  CHECK_HOST(rank >= 0 && rank < kRanks) << "expert borrow: rank " << rank;
  if (n_routes == 0) return;
  LaunchKernel(static_cast<uint32_t>(chunks), kRouteThreads, device_.unwrap())(
      remap_kernel,
      static_cast<const int*>(ids.data_ptr()),
      static_cast<int>(n_routes),
      static_cast<const int*>(counts_rows.data_ptr()),
      static_cast<int>(chunks),
      static_cast<const int*>(moves.data_ptr()),
      static_cast<int>(M.unwrap()),
      static_cast<int>(rank),
      static_cast<int*>(home_ids.data_ptr()),
      static_cast<int*>(borrowed_ids.data_ptr()));
}

/// \brief The receiver's pulls of its moves (pull_kernel) on num_ctas CTAs.
/// \param peer_w13, peer_w2, peer_s13, peer_s2 int64 [8]: each rank's bank and scale addresses.
/// \param scratch_w13 uint8 [8, 64, 64, 4608]; scratch_w2 uint8 [8, 32, 64, 4608]; scratch_s13, scratch_s2
/// bf16 [8]; pulls int32 [1].
inline void pull(
    const tvm::ffi::TensorView moves,
    int64_t rank,
    const tvm::ffi::TensorView peer_w13,
    const tvm::ffi::TensorView peer_w2,
    const tvm::ffi::TensorView peer_s13,
    const tvm::ffi::TensorView peer_s2,
    const tvm::ffi::TensorView scratch_w13,
    const tvm::ffi::TensorView scratch_w2,
    const tvm::ffi::TensorView scratch_s13,
    const tvm::ffi::TensorView scratch_s2,
    const tvm::ffi::TensorView pulls,
    int64_t num_ctas) {
  using namespace host;
  auto M = SymbolicSize{"num_moves"};
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  TensorMatcher({M, kMoveCols}).with_dtype<int32_t>().with_device(device_).verify(moves);
  CHECK_HOST(M.unwrap() <= kMaxMoves) << "expert borrow: " << M.unwrap() << " move rows, at most " << kMaxMoves;
  CHECK_HOST(rank >= 0 && rank < kRanks) << "expert borrow: rank " << rank;
  CHECK_HOST(num_ctas > 0) << "expert borrow: num_ctas = " << num_ctas;
  TensorMatcher({kRanks}).with_dtype<int64_t>().with_device(device_).verify(peer_w13).verify(peer_w2);
  TensorMatcher({kRanks}).with_dtype<int64_t>().with_device(device_).verify(peer_s13).verify(peer_s2);
  TensorMatcher({kScratchSlots, kW13Chunks, kKSteps, kChunkBytes})
      .with_dtype<uint8_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(scratch_w13);
  TensorMatcher({kScratchSlots, kW2Chunks, kKSteps, kChunkBytes})
      .with_dtype<uint8_t>()
      .with_device(device_)
      .ensure_alignment(16)
      .verify(scratch_w2);
  TensorMatcher({kScratchSlots}).with_dtype<bf16_t>().with_device(device_).verify(scratch_s13).verify(scratch_s2);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device_).verify(pulls);
  LaunchKernel(static_cast<uint32_t>(num_ctas), kPullThreads, device_.unwrap())(
      pull_kernel,
      static_cast<const int*>(moves.data_ptr()),
      static_cast<int>(M.unwrap()),
      static_cast<int>(rank),
      static_cast<const int64_t*>(peer_w13.data_ptr()),
      static_cast<const int64_t*>(peer_w2.data_ptr()),
      static_cast<const int64_t*>(peer_s13.data_ptr()),
      static_cast<const int64_t*>(peer_s2.data_ptr()),
      static_cast<uint8_t*>(scratch_w13.data_ptr()),
      static_cast<uint8_t*>(scratch_w2.data_ptr()),
      static_cast<bf16_t*>(scratch_s13.data_ptr()),
      static_cast<bf16_t*>(scratch_s2.data_ptr()),
      static_cast<int*>(pulls.data_ptr()));
}

}  // namespace sglang::expert_borrow
