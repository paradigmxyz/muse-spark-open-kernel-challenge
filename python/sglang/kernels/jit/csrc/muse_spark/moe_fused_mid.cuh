#pragma once
#include "moe_fused_common.cuh"
namespace {
namespace muse_moe_mid {
using namespace muse_moe;
constexpr int kKTile = 256, ROWS = MUSE_MID_ROWS, kNTiles = ROWS / 8, kRowPadBytes = 2 * MUSE_MID_ROW_PAD;
constexpr int RING_ST = 2, kStripsPerUnit = 8, kConsumerWarps = kStripsPerUnit, RING_R = MUSE_MID_TILE_PAIR / kKTile;
constexpr int RING_CPS = 2, RING_SPIN = 64;
constexpr int kRingThreads = 32 * (1 + kConsumerWarps);
constexpr int kPermuteThreads = 256, kEpilogueThreads = 512;
constexpr int kMaxTokens = MUSE_MID_MAX_TOKENS, kMaxPairs = kMaxTokens * TOP_K;
static_assert(kMaxPairs <= kRingThreads && ROWS % 8 == 0 && RING_R * kKTile == MUSE_MID_TILE_PAIR, "mid kernel shape");
constexpr int kWeightBytes = kStripsPerUnit * RING_R * STRIP_BYTES;
constexpr int kActRowBytes = RING_R * kKTile * 2 + kRowPadBytes;
constexpr int kStageBytes = kWeightBytes + ROWS * kActRowBytes;
constexpr int kPairTiles = HD / kKTile / RING_R;
constexpr int NB_MAX = (kMaxPairs + LOCAL_EXPERTS * (ROWS - 1) + ROWS - 1) / ROWS;
constexpr int CTR_INTS = NB_MAX * (kPairTiles + 1) + 2;
constexpr int kRows13 = 2 * HD, kRows2 = HD, K_TILES = HD / kKTile;
constexpr int kGroups13 = kRows13 / 16 / kStripsPerUnit, kGroups2 = kRows2 / 16 / kStripsPerUnit;
static_assert(kStageBytes % 16 == 0 && kActRowBytes % 16 == 0, "TMA destinations stay 16 B aligned");
static_assert(kStripsPerUnit % 2 == 0 && kPairTiles * RING_R * kKTile == HD, "tile split");
extern __shared__ __align__(16) uint8_t ring_smem[];
__device__ __forceinline__ void
ring_weights(uint32_t dst, const uint8_t* w, int expert, int strips, int grp, int tp, int hf, uint32_t bar) {
 const int half = hf > 0 ? kStripsPerUnit / 2 : 0;
 const uint32_t bytes = (uint32_t)((hf >= 0 ? kStripsPerUnit / 2 : kStripsPerUnit) * STRIP_BYTES);
#pragma unroll
 for (int r = 0; r < RING_R; ++r)
  bulk_load_hint(
    dst + (uint32_t)((r * kStripsPerUnit + half) * STRIP_BYTES),
    w + strip_offset(expert, strips, grp * kStripsPerUnit + half, tp * RING_R + r),
    bytes,
    bar,
    L2_EVICT_FIRST);
}
__device__ __forceinline__ int act_position(int k) {
 return (k & ~255) | (((k >> 4) & 3) << 6) | (((k >> 6) & 3) << 4) | (k & 15);
}
struct RingUnit {
 bool ph2;
 int b, grp, e, first, live, hf;
};
__device__ __forceinline__ RingUnit
ring_unit(int uu, int U, int H, int B, int nloc, const int* cnt, const int* off, const int* bst) {
 RingUnit r;
 int u = uu;
 r.hf = -1;
 if (uu >= U - H) {
  const int k = uu - (U - H);
  u = U - H + (k >> 1);
  r.hf = k & 1;
 }
 r.ph2 = u >= B * kGroups13;
 const int v = r.ph2 ? u - B * kGroups13 : u;
 r.b = r.ph2 ? (v >> 5) : (v >> 6);
 r.grp = r.ph2 ? (v & 31) : (v & 63);
 const int ln = threadIdx.x & 31;
 const int lo = __popc(__ballot_sync(~0u, ln < nloc && bst[ln] <= r.b)) - 1;
 const int j = r.b - bst[lo];
 r.e = lo;
 r.first = off[lo] + j * ROWS;
 r.live = min(ROWS, cnt[lo] - j * ROWS);
 return r;
}
__device__ __forceinline__ int ring_scan(const int* cnt, int* off, int* bst, int nloc, int lane) {
 const int c = lane < nloc ? cnt[lane] : 0;
 const int o = inclusive_sum(c, lane), q = inclusive_sum((c + ROWS - 1) / ROWS, lane);
 if (lane == 0) {
  off[0] = 0;
  bst[0] = 0;
 }
 if (lane < nloc) {
  off[lane + 1] = o;
  bst[lane + 1] = q;
 }
 return o - c;
}
template <int NL>
__device__ __forceinline__ void ring_tile(
  uint32_t strip,
  uint32_t sa,
  float (&acc)[kNTiles][4],
  float (&acc2)[kNTiles][4],
  uint32_t empty,
  bool release,
  uint32_t bias) {
 const int lane = threadIdx.x & 31;
 uint32_t sgp[4];
 strip_scales(strip, lane, bias, 16u, sgp);
 const uint32_t sw = strip + (uint32_t)(lane * 16);
#pragma unroll
 for (int h = 0; h < 2; ++h) {
  uint4 xb[4][NL];
#pragma unroll
  for (int js = 0; js < 4; ++js)
#pragma unroll
   for (int nt = 0; nt < NL; ++nt)
    xb[js][nt] = lds_u4(sa + (uint32_t)(nt * (8 * kActRowBytes) + js * 128 + h * 16));
#pragma unroll
  for (int lgl = 0; lgl < 2; ++lgl) {
   const uint4 q = lds_u4(sw + (uint32_t)((2 * h + lgl) * 512));
   if (release && h == 1 && lgl == 1) {
    __syncwarp();
    if (lane == 0) mbar_arrive1(empty);
   }
   uint32_t a[4][4];
   strip_afrag(q, sgp, a);
#pragma unroll
   for (int js = 0; js < 4; ++js)
#pragma unroll
    for (int nt = 0; nt < NL; ++nt) {
     const uint4 v = xb[js][nt];
     mma_bf16((js & 1) ? acc2[nt] : acc[nt], a[js], lgl ? v.z : v.x, lgl ? v.w : v.y);
    }
  }
 }
}
template <int NL>
__device__ __forceinline__ void ring_kloop(
  int T,
  int& it,
  uint32_t full,
  uint32_t empty,
  uint32_t strip0,
  uint32_t saoff,
  float (&acc)[kNTiles][4],
  float (&acc2)[kNTiles][4],
  bool tail,
  uint32_t bias) {
 for (int k = 0; k < T; k += RING_R, ++it) {
  const int s = it % RING_ST;
  mbar_wait(full + s * 8, (it / RING_ST) & 1);
  const uint32_t off_s = (uint32_t)(s * kStageBytes);
  if (tail) {
   ring_tile<NL>(strip0 + off_s, saoff + off_s, acc, acc2, empty + s * 8, true, bias);
  } else {
#pragma unroll
   for (int r = 0; r < RING_R; ++r)
    ring_tile<NL>(
      strip0 + off_s + (uint32_t)(r * kStripsPerUnit * STRIP_BYTES),
      saoff + off_s + (uint32_t)(r * kKTile * 2),
      acc,
      acc2,
      empty + s * 8,
      r == RING_R - 1,
      bias);
  }
 }
}
template <int NL>
__device__ __forceinline__ void ring_kdispatch(
  int nl,
  int T,
  int& it,
  uint32_t full,
  uint32_t empty,
  uint32_t strip0,
  uint32_t saoff,
  float (&acc)[kNTiles][4],
  float (&acc2)[kNTiles][4],
  bool tail,
  uint32_t bias) {
 if constexpr (NL > 1) {
  if (nl >= NL) {
   ring_kloop<NL>(T, it, full, empty, strip0, saoff, acc, acc2, tail, bias);
   return;
  }
  ring_kdispatch<NL - 1>(nl, T, it, full, empty, strip0, saoff, acc, acc2, tail, bias);
 } else {
  ring_kloop<1>(T, it, full, empty, strip0, saoff, acc, acc2, tail, bias);
 }
}
__global__ void __launch_bounds__(kPermuteThreads)
  mid_permute_x(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ xp) {
 pdl_go();
 const size_t row = (size_t)blockIdx.x * HD;
#pragma unroll
 for (int i = 0; i < HD / 4 / kPermuteThreads; ++i) {
  const int k = (threadIdx.x + kPermuteThreads * i) * 4;
  *reinterpret_cast<uint2*>(xp + row + act_position(k)) = __ldg(reinterpret_cast<const uint2*>(x + row + k));
 }
}
}
}
namespace {
namespace muse_moe_mid {
struct RingParams {
 const uint8_t* w13;
 const float* gs13;
 const uint8_t* w2;
 const float* gs2;
 const uint8_t* x;
 const int* ids;
 unsigned short* inter_ring;
 unsigned short* y;
 int* ready;
 int* done;
 int* dyn;
 int P, nloc, ebase;
 uint32_t scale_bias;
};
__host__ __device__ inline int ring_tred_offset(int nloc, int P) {
 return (RING_ST * kStageBytes + RING_ST * 16 + (3 * nloc + 2 + 2 * P + 4) * 4 + 15) & ~15;
}
__host__ __device__ inline int ring_smem_bytes(int nloc, int P) {
 return ring_tred_offset(nloc, P) + (kConsumerWarps / 2) * 32 * kNTiles * 4 * 4;
}
__device__ __forceinline__ void ring_producer(
  const RingParams& p,
  uint32_t sb,
  uint32_t full,
  uint32_t empty,
  const int* cnt,
  const int* off,
  const int* bst,
  const int* lst,
  int* uq,
  int U0,
  int H,
  int B,
  int pdl_skip) {
 const int U = U0 + H, lane = threadIdx.x & 31;
 int it = 0;
 int j = 0, nxt = blockIdx.x;
 for (int u = blockIdx.x; u < U; u = nxt, ++j) {
  const RingUnit r = ring_unit(u, U0, H, B, p.nloc, cnt, off, bst);
  int nxt_val = 0;
  if (lane == 0) {
   nxt_val = (int)gridDim.x + atomicAdd(p.dyn, 1);
   *reinterpret_cast<volatile int*>(uq + ((j + 1) & 3)) = nxt_val;
   __threadfence_block();
  }
  if (r.ph2) {
   const uint8_t* ab =
     reinterpret_cast<const uint8_t*>(p.inter_ring) + (size_t)r.b * kPairTiles * ROWS * kActRowBytes;
   const int n0 = min(RING_ST, K_TILES / RING_R);
   const int g0 = n0 * (kGroups13 / kPairTiles);
   const uint32_t wn = r.hf >= 0 ? kWeightBytes / 2 : kWeightBytes;
   const uint32_t bytes = wn + r.live * kActRowBytes;
   if (lane == 0) {
    for (int j0 = 0; j0 < n0; ++j0) {
     const int s = (it + j0) % RING_ST;
     mbar_wait(empty + s * 8, (((it + j0) / RING_ST) & 1) ^ 1u);
     mbar_expect(full + s * 8, bytes);
     ring_weights(sb + s * kStageBytes, p.w2, r.e, kRows2 / 16, r.grp, j0, r.hf, full + s * 8);
    }
    spin_ge(p.ready + r.b * 2, g0, RING_SPIN);
    proxy_async_global();
    for (int j0 = 0; j0 < n0; ++j0) {
     const int s = (it + j0) % RING_ST;
     bulk_load_hint(
       sb + s * kStageBytes + kWeightBytes,
       ab + (size_t)j0 * ROWS * kActRowBytes,
       r.live * kActRowBytes,
       full + s * 8,
       L2_EVICT_LAST);
    }
    spin_ge(p.ready + r.b * 2 + 1, kGroups13 - g0, RING_SPIN);
    proxy_async_global();
    int it_l = it + n0;
    for (int t = n0 * RING_R; t < K_TILES; t += RING_R, ++it_l) {
     const int s = it_l % RING_ST;
     const uint32_t dst = sb + s * kStageBytes;
     mbar_wait(empty + s * 8, ((it_l / RING_ST) & 1) ^ 1u);
     mbar_expect(full + s * 8, bytes);
     ring_weights(dst, p.w2, r.e, kRows2 / 16, r.grp, t / RING_R, r.hf, full + s * 8);
     bulk_load_hint(
       dst + kWeightBytes,
       ab + (size_t)(t / RING_R) * ROWS * kActRowBytes,
       r.live * kActRowBytes,
       full + s * 8,
       L2_EVICT_LAST);
    }
   }
   it += K_TILES / RING_R;
   __syncwarp();
  } else {
   const uint8_t* xr[(ROWS + 31) / 32];
#pragma unroll
   for (int uu = 0; uu < (ROWS + 31) / 32; ++uu) {
    const int rw = lane + uu * 32;
    xr[uu] = (rw < r.live) ? p.x + (size_t)(lst[r.first + rw] / TOP_K) * HD * 2 : p.x;
   }
   int t0 = 0;
   if (pdl_skip && u == (int)blockIdx.x) {
    t0 = RING_R;
    it = 1;
    pdl_skip = 0;
   }
   const uint32_t bytes = kWeightBytes + r.live * (RING_R * kKTile * 2);
   for (int t = t0; t < K_TILES; t += RING_R, ++it) {
    const int s = it % RING_ST;
    const uint32_t dst = sb + s * kStageBytes;
    if (lane == 0) {
     mbar_wait(empty + s * 8, ((it / RING_ST) & 1) ^ 1u);
     mbar_expect(full + s * 8, bytes);
     ring_weights(dst, p.w13, r.e, kRows13 / 16, r.grp, t / RING_R, -1, full + s * 8);
    }
    __syncwarp();
#pragma unroll
    for (int uu = 0; uu < (ROWS + 31) / 32; ++uu) {
     const int rw = lane + uu * 32;
     if (rw < r.live)
      bulk_load_hint(
        dst + kWeightBytes + rw * kActRowBytes,
        xr[uu] + (size_t)t * (kKTile * 2),
        RING_R * kKTile * 2,
        full + s * 8,
        L2_EVICT_LAST);
    }
   }
  }
  nxt = __shfl_sync(~0u, nxt_val, 0);
 }
 if (lane == 0 && atomicAdd(p.dyn + 1, 1) == (int)gridDim.x - 1) {
  atomicExch(p.dyn, 0);
  atomicExch(p.dyn + 1, 0);
 }
}
__device__ __forceinline__ void ring_consumer(
  const RingParams& p,
  uint32_t sb,
  uint32_t full,
  uint32_t empty,
  const int* cnt,
  const int* off,
  const int* bst,
  const int* lst,
  const int* uq,
  float* tred,
  int U0,
  int H,
  int B) {
 const int U = U0 + H, lane = threadIdx.x & 31, ci = (threadIdx.x >> 5) - 1, g = lane >> 2, t = lane & 3;
 const int tk = ci & 1, tsl = ci >> 1;
 const uint32_t saoff = sb + (uint32_t)(kWeightBytes + g * kActRowBytes + t * 32);
 int it = 0;
 for (int j = 0;; ++j) {
  const int u = *reinterpret_cast<const volatile int*>(uq + (j & 3));
  if (u >= U) break;
  const RingUnit r = ring_unit(u, U0, H, B, p.nloc, cnt, off, bst);
  float acc[kNTiles][4] = {}, acc2[kNTiles][4] = {};
  const float gsr = __ldg((r.ph2 ? p.gs2 : p.gs13) + r.e);
  const int nl = (r.live + 7) / 8;
  const bool tail = r.hf >= 0;
  const int usi = tail ? r.hf * (kStripsPerUnit / 2) + tsl : ci;
  if (tail) {
   ring_kdispatch<kNTiles>(
     nl,
     K_TILES,
     it,
     full,
     empty,
     sb + (uint32_t)((tk * kStripsPerUnit + usi) * STRIP_BYTES),
     saoff + (uint32_t)(tk * kKTile * 2),
     acc,
     acc2,
     true,
     p.scale_bias);
  } else {
   ring_kdispatch<kNTiles>(
     nl, K_TILES, it, full, empty, sb + (uint32_t)(ci * STRIP_BYTES), saoff, acc, acc2, false, p.scale_bias);
  }
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt)
#pragma unroll
   for (int i = 0; i < 4; ++i)
    acc[nt][i] += acc2[nt][i];
  if (tail) {
   float* tr = tred + (size_t)(tsl * 32 + lane) * (kNTiles * 4);
   if (tk == 1) {
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt)
#pragma unroll
     for (int i = 0; i < 4; ++i)
      tr[nt * 4 + i] = acc[nt][i];
   }
   bar_sync_id<14>(kConsumerWarps * 32);
   if (tk == 0) {
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt)
#pragma unroll
     for (int i = 0; i < 4; ++i)
      acc[nt][i] += tr[nt * 4 + i];
   }
   bar_sync_id<14>(kConsumerWarps * 32);
  }
  const bool act = !tail || tk == 0;
  const float gsc = gsr * TWO62;
  const int s = r.grp * kStripsPerUnit + usi;
  const int q = s * 8 / (RING_R * kKTile);
  unsigned short* ib =
    p.inter_ring + ((size_t)r.b * kPairTiles + q) * ROWS * (kActRowBytes / 2) - (size_t)q * RING_R * kKTile;
  const int src_lane = 4 * (lane & 7) + (lane >> 3);
  const int tg = lane & 7, tt = lane >> 3;
  if (r.ph2) {
#pragma unroll
   for (int nt = 0; nt < kNTiles; ++nt)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
     const uint32_t my_pair = bf16x2(acc[nt][i] * gsc, acc[nt][2 + i] * gsc);
     const uint32_t pair_shfl = __shfl_sync(~0u, my_pair, src_lane);
     const int to = nt * 8 + 2 * tt + i;
     if (act && to < r.live) {
      const int pair = lst[r.first + to];
      p.y[(size_t)pair * kRows2 + s * 16 + tg] = (unsigned short)(pair_shfl & 0xffffu);
      p.y[(size_t)pair * kRows2 + s * 16 + tg + 8] = (unsigned short)(pair_shfl >> 16);
     }
    }
  } else {
   const int col = act_position(gate_column(s * 8 + tg));
#pragma unroll
   for (int nt = 0; nt < kNTiles; ++nt) {
    const uint32_t my_pair =
      bf16x2(silu_mul(acc[nt][0] * gsc, acc[nt][2] * gsc), silu_mul(acc[nt][1] * gsc, acc[nt][3] * gsc));
    const uint32_t pair_shfl = __shfl_sync(~0u, my_pair, src_lane);
    const int to = nt * 8 + 2 * tt;
    if (to < r.live) ib[(size_t)to * (kActRowBytes / 2) + col] = (unsigned short)(pair_shfl & 0xffffu);
    if (to + 1 < r.live) ib[(size_t)(to + 1) * (kActRowBytes / 2) + col] = (unsigned short)(pair_shfl >> 16);
   }
  }
  __syncwarp();
  bar_sync_id<15>(kConsumerWarps * 32);
  if (ci == 0 && lane == 0) {
   if (!r.ph2) {
    red_release_add_s32(p.ready + r.b * 2 + (q >= RING_ST), 1);
   } else if (
     atom_acq_rel_add(p.done + r.b, 1) ==
     kGroups2 - 1 + min(max((r.b + 1) * kGroups2 - (B * kGroups2 - H), 0), kGroups2)) {
    p.ready[r.b * 2] = 0;
    p.ready[r.b * 2 + 1] = 0;
    p.done[r.b] = 0;
   }
  }
 }
}
__global__ void __launch_bounds__(kRingThreads, RING_CPS) mid_ring(RingParams p) {
 const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, P = p.P, nloc = p.nloc;
 const uint32_t sb = smem_u32(ring_smem);
 const uint32_t full = sb + RING_ST * kStageBytes, empty = full + RING_ST * 8;
 int* cnt = reinterpret_cast<int*>(ring_smem + RING_ST * kStageBytes + RING_ST * 16);
 int* off = cnt + nloc;
 int* bst = off + nloc + 1;
 int* lst = bst + nloc + 1;
 int* uq = lst + P;
 if (tid == 0) uq[0] = blockIdx.x;
 if (tid < RING_ST) {
  mbar_init(full + tid * 8, 1);
  mbar_init(empty + tid * 8, kConsumerWarps);
  cuda::ptx::fence_mbarrier_init(cuda::ptx::sem_release, cuda::ptx::scope_cluster);
  proxy_async_shared();
 }
 {
  uint8_t* const wrank = reinterpret_cast<uint8_t*>(uq + 4);
  const int pr = warp * 32 + lane;
  int e = -1, below = 0;
  bool hit = false;
  if (warp * 32 < P) {
   if (lane < nloc) wrank[warp * nloc + lane] = 0;
   e = pr < P ? local_expert(__ldg(p.ids + pr), p.ebase, nloc) : -1;
   hit = e >= 0;
   const uint32_t same = __match_any_sync(~0u, hit ? e : -1);
   below = __popc(same & ((1u << lane) - 1u));
   __syncwarp();
   if (hit && below == 0) wrank[warp * nloc + e] = (uint8_t)__popc(same);
  }
  __syncthreads();
  if (warp == 0) {
   int tot = 0;
   const int nw = (P + 31) >> 5;
   if (lane < nloc) {
    for (int w = 0; w < nw; ++w)
     tot += wrank[w * nloc + lane];
    cnt[lane] = tot;
   }
   ring_scan(cnt, off, bst, nloc, lane);
  }
  if (hit)
   for (int w = 0; w < warp; ++w)
    below += wrank[w * nloc + e];
  __syncthreads();
  if (hit) lst[off[e] + below] = pr;
 }
 const int B = bst[nloc];
 const int U0 = B * (kGroups13 + kGroups2);
 const int H = min(U0 % (int)gridDim.x, B * kGroups2);
 const int U = U0 + H;
 int pdl_skip = 0;
 RingUnit r0;
 if ((int)blockIdx.x < U && warp == 0) {
  r0 = ring_unit(blockIdx.x, U0, H, B, nloc, cnt, off, bst);
  if (!r0.ph2) {
   if (lane == 0) {
    mbar_expect(full, kWeightBytes + r0.live * RING_R * kKTile * 2);
    ring_weights(sb, p.w13, r0.e, kRows13 / 16, r0.grp, 0, -1, full);
   }
   pdl_skip = 1;
  }
 }
 __syncthreads();
 pdl_wait();
 if (pdl_skip) {
#pragma unroll
  for (int u = 0; u < (ROWS + 31) / 32; ++u) {
   const int rw = lane + u * 32;
   if (rw < r0.live)
    bulk_load_hint(
      sb + kWeightBytes + rw * kActRowBytes,
      p.x + (size_t)(lst[r0.first + rw] / TOP_K) * HD * 2,
      RING_R * kKTile * 2,
      full,
      L2_EVICT_LAST);
  }
 }
 if (warp == 0) {
  ring_producer(p, sb, full, empty, cnt, off, bst, lst, uq, U0, H, B, pdl_skip);
 } else {
  float* tred = reinterpret_cast<float*>(ring_smem + ring_tred_offset(nloc, P));
  ring_consumer(p, sb, full, empty, cnt, off, bst, lst, uq, tred, U0, H, B);
 }
 pdl_go();
}
__global__ void __launch_bounds__(kEpilogueThreads, 1) mid_epilogue(
  const unsigned short* __restrict__ y,
  const int* __restrict__ ids,
  const float* __restrict__ tw,
  const __nv_bfloat16* __restrict__ normw,
  unsigned short* __restrict__ out,
  int nloc,
  int ebase,
  float eps) {
 __shared__ __align__(16) float red[kEpilogueThreads / 32 * TOP_K];
 const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
 const int col = tid * 8;
 const int p0 = tok * TOP_K;
 uint4* const out_ptr = reinterpret_cast<uint4*>(out + (size_t)tok * HD + col);
 const int e = lane < TOP_K ? local_expert(__ldg(ids + p0 + lane), ebase, nloc) : -1;
 const bool hit = e >= 0;
 const uint32_t hit_mask = __ballot_sync(~0u, hit);
 if (hit_mask == 0u) {
  *out_ptr = make_uint4(0u, 0u, 0u, 0u);
  pdl_wait();
  pdl_go();
  return;
 }
 const uint4 nwv = __ldg(reinterpret_cast<const uint4*>(normw + col));
 const uint32_t nwu[4] = {nwv.x, nwv.y, nwv.z, nwv.w};
 float w1[8];
#pragma unroll
 for (int i = 0; i < 4; ++i) {
  w1[2 * i] = __uint_as_float(nwu[i] << 16);
  w1[2 * i + 1] = __uint_as_float(nwu[i] & 0xffff0000u);
 }
 const float my_tw = hit ? __ldg(tw + p0 + lane) : 0.f;
 const int nhit = __popc(hit_mask);
 int s_arr[TOP_K];
 uint32_t m_cur = hit_mask;
#pragma unroll
 for (int k = 0; k < TOP_K; ++k) {
  s_arr[k] = __ffs(m_cur) - 1;
  m_cur &= m_cur - 1;
 }
 uint4 y0[TOP_K];
 pdl_wait();
#pragma unroll
 for (int k = 0; k < TOP_K; ++k)
  if (k < nhit) y0[k] = *reinterpret_cast<const uint4*>(y + (size_t)(p0 + s_arr[k]) * HD + col);
#pragma unroll
 for (int k = 0; k < TOP_K; ++k) {
  if (k < nhit) {
   const uint32_t u0[4] = {y0[k].x, y0[k].y, y0[k].z, y0[k].w};
   float ss = 0.f;
#pragma unroll
   for (int i = 0; i < 4; ++i) {
    const float vx = __uint_as_float(u0[i] << 16) * w1[2 * i];
    const float vy = __uint_as_float(u0[i] & 0xffff0000u) * w1[2 * i + 1];
    ss = fmaf(vx, vx, ss);
    ss = fmaf(vy, vy, ss);
   }
   ss = reduce_sum(ss);
   if (lane == 0) red[warp * TOP_K + k] = ss;
  }
 }
 __syncthreads();
 static_assert(kEpilogueThreads / 32 * TOP_K == 128, "slot_sum_squares reads 16 warps");
 const float tsum = slot_sum_squares(red, lane, true);
 const float rsq_lane = (lane < nhit) ? rsqrtf(tsum * (1.0f / HD) + eps) : 0.f;
 float acc[8] = {};
#pragma unroll
 for (int k = 0; k < TOP_K; ++k) {
  if (k < nhit) {
   const float scale = __shfl_sync(~0u, my_tw, s_arr[k]) * __shfl_sync(~0u, rsq_lane, k);
   const uint32_t u0[4] = {y0[k].x, y0[k].y, y0[k].z, y0[k].w};
#pragma unroll
   for (int i = 0; i < 4; ++i) {
    acc[2 * i] = fmaf(__uint_as_float(u0[i] << 16), scale, acc[2 * i]);
    acc[2 * i + 1] = fmaf(__uint_as_float(u0[i] & 0xffff0000u), scale, acc[2 * i + 1]);
   }
  }
 }
 *out_ptr = make_uint4(
   bf16x2(acc[0] * w1[0], acc[1] * w1[1]),
   bf16x2(acc[2] * w1[2], acc[3] * w1[3]),
   bf16x2(acc[4] * w1[4], acc[5] * w1[5]),
   bf16x2(acc[6] * w1[6], acc[7] * w1[7]));
 pdl_go();
}
}
}
namespace sglang {
namespace {
struct MuseSparkMoeMid : MuseMoeEntry<MuseSparkMoeMid, muse_moe_mid::kMaxTokens> {
 static auto resident_ctas(DLDevice device) -> int {
  using namespace muse_moe_mid;
  static host::runtime::DeviceCacheMap<int, -1> resident;
  return resident.get_cached(device.device_id, [](int32_t) {
   const int smem = ring_smem_bytes(32, kMaxPairs);
   host::runtime::set_max_dynamic_smem(mid_ring, smem);
   return static_cast<int>(host::runtime::get_blocks_per_sm(mid_ring, kRingThreads, smem));
  });
 }
 static auto sizes() -> MoeScratch {
  using namespace muse_moe_mid;
  const int64_t ring_elems = int64_t{NB_MAX} * kPairTiles * ROWS * kActRowBytes / 2;
  return {CTR_INTS, 0, 2 * int64_t{kMaxPairs} * HD + ring_elems};
 }
 static void launch(const MoeRunArgs& a) {
  using namespace host;
  using namespace muse_moe_mid;
  const int resident = resident_ctas(a.call.device);
  CHECK_HOST(resident >= 1) << "the mid kernel does not fit on one SM";
  const int num_tokens = static_cast<int>(a.call.num_tokens);
  const int P = num_tokens * TOP_K;
  const int nloc = static_cast<int>(a.num_local_experts);
  unsigned short* scratch = ptr<unsigned short*>(a.bf16s);
  int* ctr = ptr<int*>(a.ints);
  RingParams p{};
  p.w13 = ptr<const uint8_t*>(a.w13);
  p.gs13 = ptr<const float*>(a.w13_scale);
  p.w2 = ptr<const uint8_t*>(a.w2);
  p.gs2 = ptr<const float*>(a.w2_scale);
  p.x = reinterpret_cast<const uint8_t*>(scratch);
  p.ids = ptr<const int*>(a.topk_ids);
  p.y = scratch + size_t{kMaxPairs} * HD;
  p.inter_ring = p.y + size_t{kMaxPairs} * HD;
  p.ready = ctr;
  p.done = ctr + NB_MAX * kPairTiles;
  p.dyn = ctr + NB_MAX * (kPairTiles + 1);
  p.P = P;
  p.nloc = nloc;
  p.ebase = static_cast<int>(a.expert_base);
  p.scale_bias = scale_bias(static_cast<int>(a.scale_base));
  const DLDevice dev = a.call.device;
  LaunchKernel(num_tokens, kPermuteThreads, dev)(
    mid_permute_x, ptr<const bf16_t*>(a.x), reinterpret_cast<bf16_t*>(scratch));
  const int grid = static_cast<int>(a.grid) * std::min(RING_CPS, resident);
  LaunchKernel(grid, kRingThreads, dev, ring_smem_bytes(nloc, P)).enable_pdl(true)(mid_ring, p);
  LaunchKernel(num_tokens, kEpilogueThreads, dev)
    .enable_pdl(true)(
      mid_epilogue,
      static_cast<const unsigned short*>(p.y),
      p.ids,
      ptr<const float*>(a.topk_weights),
      ptr<const bf16_t*>(a.norm_weight),
      ptr<unsigned short*>(a.out),
      nloc,
      p.ebase,
      static_cast<float>(a.eps));
 }
};
}
}
