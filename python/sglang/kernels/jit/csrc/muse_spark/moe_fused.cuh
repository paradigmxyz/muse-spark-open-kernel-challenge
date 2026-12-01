#pragma once
#include "moe_fused_stream.cuh"
#include <type_traits>
namespace {
namespace muse_moe_fused {
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G);
__device__ __forceinline__ int wgs_edge(const Smem& S, int pb, int c, int G);
enum PendKind : int {
 kPendNone = 0,
 kPendPublish = 1,
 kPendAddPartial = 2,
 kPendReduce = 3,
};
struct WgsPend {
 int kind, u, slot, nst;
};
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
 const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
 const int cnt = S.job_count[j], jst = S.job_start[j], e = S.job_expert[j];
 if (!PB) {
  const int ntt = (cnt + 7) >> 3, tk0 = nt * 8 + 2 * t;
  const float gsc = __ldg(p.gs13 + e) * TWO62;
  float v0 = 0.f, v1 = 0.f;
  if (tk0 < cnt) {
   v0 = silu_mul(gsc * d4[0], gsc * d4[2]);
  }
  if (tk0 + 1 < cnt) {
   v1 = silu_mul(gsc * d4[1], gsc * d4[3]);
  }
  const uint32_t pair01 = bf16x2(v0, v1);
  const uint32_t peer = __shfl_xor_sync(~0u, pair01, 4);
  const uint32_t out_b32 = (g & 1) ? __byte_perm(peer, pair01, 0x7632u) : __byte_perm(pair01, peer, 0x5410u);
  __nv_bfloat16* tile_base = p.xB + (size_t)S.jrow[j] * HD + (size_t)(((r16 >> 5) * ntt + nt) * 32 + (r16 & 31)) * 64;
  st_keep_b32(reinterpret_cast<uint32_t*>(tile_base + (2 * t + (g & 1)) * 8 + (g & ~1)), out_b32);
 } else {
  const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
  const float gsc = __ldg(p.gs2 + e) * TWO62;
  const float w0 = __bfloat162float(__ldg(p.normw + n0)) * gsc, w1 = __bfloat162float(__ldg(p.normw + n0 + 8)) * gsc;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
   const int tk = tok0 + h;
   if (tk < cnt) {
    st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
    st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
   }
  }
 }
}
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
 if (pd.kind == kPendNone) return;
 const int tid = threadIdx.x, warp = uniform_warp_index(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
 constexpr int UBL = job_units_log2(PB);
 const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
 bar_sync<128>(WG_BARRIER_BASE + wg);
 if (pd.kind == kPendPublish) {
  if (wt == 0) red_release_add_s32(p.done13 + j * kDoneFlagsPerJob + (ub >> 1), 1);
  pd.kind = kPendNone;
  return;
 }
 int* fc = wgs_cnt(p, PB) + pd.slot * kWarpGroups + wg;
 if constexpr (PB) {
  if (pd.kind == kPendAddPartial) {
   if (wt == 0) red_release_add_s32(fc, pd.nst);
   pd.kind = kPendNone;
   return;
  }
  if (wt == 0) {
   spin_ge(fc, K_CHUNKS - pd.nst, 32);
  }
  bar_sync<128>(WG_BARRIER_BASE + wg);
  pd.kind = kPendNone;
 } else {
  if (wt == 0) S.wglast[wg] = atom_acq_rel_add(fc, pd.nst) + pd.nst == K_CHUNKS;
  bar_sync<128>(WG_BARRIER_BASE + wg);
  const bool last = S.wglast[wg];
  pd.kind = kPendNone;
  if (!last) return;
 }
 asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
 const int ntt = (S.job_count[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
 const int G = gridDim.x, us = pd.u << 4, c0 = wgs_cta_of(S, PB, us, G), c1 = wgs_cta_of(S, PB, us + 15, G);
 const float* fix = wgs_fix(p, PB) + (size_t)wg * kFixupWidth + wt * 4;
 const int e0 = wgs_edge(S, PB, c0, G);
 const float* f0 = fix + (size_t)(2 * c0 + (e0 >= us ? 0 : 1)) * kWarpGroups * kFixupWidth;
 const float* f1 = fix + (size_t)(2 * c1) * kWarpGroups * kFixupWidth;
 for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
  float4 v[2];
#pragma unroll
  for (int k = 0; k < 2; ++k)
   if (nt0 + k < ntt) {
    const float4 a = __ldcg(reinterpret_cast<const float4*>(f0 + (nt0 + k) * kFixupTileFloats));
    const float4 b = __ldcg(reinterpret_cast<const float4*>(f1 + (nt0 + k) * kFixupTileFloats));
    v[k] = a;
    if (c1 == c0 + 1) v[k] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
   }
  if (c1 > c0 + 1)
   for (int c = c0 + 1, lo = wgs_edge(S, PB, c, G); c <= c1; ++c) {
    const int hi = wgs_edge(S, PB, c + 1, G);
    if (hi > lo) {
     const float* fb = fix + (size_t)(2 * c) * kWarpGroups * kFixupWidth;
#pragma unroll
     for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) {
       const float4 t = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * kFixupTileFloats));
       v[k] = make_float4(v[k].x + t.x, v[k].y + t.y, v[k].z + t.z, v[k].w + t.w);
      }
    }
    lo = hi;
   }
#pragma unroll
  for (int k = 0; k < 2; ++k)
   if (nt0 + k < ntt) {
    const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
    wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
   }
 }
 if (wt == 0) *fc = 0;
 if (!PB) {
  bar_sync<128>(WG_BARRIER_BASE + wg);
  if (wt == 0) red_release_add_s32(p.done13 + j * kDoneFlagsPerJob + (ub >> 1), 1);
 }
}
template <bool PB, int NTT>
__device__ __forceinline__ void
wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot, int& seq, WgsPend& pd) {
 const int tid = threadIdx.x, lane = tid & 31;
 const int warp = uniform_warp_index(tid);
 const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
 constexpr int UBL = job_units_log2(PB);
 const uint32_t bars_addr = smem_u32(S.bars);
 const uint32_t ring_smem = smem_u32(ring);
 const uint32_t xring_s = ring_smem + (uint32_t)(kWeightStages * UNIT_BYTES);
 float d[NTT][4];
 constexpr int GS = 2;
 uint32_t af[GS][4];
 int prev = -1;
 const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
 const uint32_t strip = ring_smem + (uint32_t)(wg * PIECE_BYTES + wp * STRIP_BYTES);
 const uint32_t swoff = strip + (uint32_t)(lane * 16);
 const uint32_t k16c = opaque(16u);
 auto stage = [&](auto first) {
  constexpr bool FIRST = decltype(first)::value;
  const int ws = seq % kWeightStages, xs = seq % kXStages;
  mbar_wait(bars_addr + (uint32_t)(kWeightFullBar + ws) * 8u, (uint32_t)(seq / kWeightStages) & 1u);
  const uint32_t ws_off = (uint32_t)(ws * UNIT_BYTES);
  const uint32_t swb = swoff + ws_off;
  const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (kXStageBytes >> 4));
  uint4 cwn = lds_u4(swb);
  uint32_t sgp[4];
  strip_scales(strip + ws_off, lane, p.scale_bias, k16c, sgp);
  __nv_bfloat162 sgp_lo[4], sgp_hi[4];
#pragma unroll
  for (int js = 0; js < 4; ++js) {
   sgp_lo[js] = bdup_lo(sgp[js]);
   sgp_hi[js] = bdup_hi(sgp[js]);
  }
#pragma unroll
  for (int lg = 0; lg < 4; ++lg) {
   const uint4 cwg = cwn;
   if (lg < 3) {
    cwn = lds_u4(swb + (uint32_t)((lg + 1) * 512));
   } else if (lane == 0) {
    mbar_arrive1(bars_addr + (uint32_t)(kWeightEmptyBar + ws) * 8u);
   }
#pragma unroll
   for (int h = 0; h < 4 / GS; ++h) {
    const int ci = lg * (4 / GS) + h;
    static_assert(GS == 2);
    uint32_t rr[2][4];
    dq_pair(h == 0 ? cwg.x : cwg.z, h == 0 ? cwg.y : cwg.w, rr[0], rr[1]);
#pragma unroll
    for (int jj = 0; jj < GS; ++jj) {
     const int js = h * GS + jj;
     af[jj][0] = bmul2_pair(rr[jj][0], sgp_lo[js]);
     af[jj][1] = bmul2_pair(rr[jj][1], sgp_hi[js]);
     af[jj][2] = bmul2_pair(rr[jj][2], sgp_lo[js]);
     af[jj][3] = bmul2_pair(rr[jj][3], sgp_hi[js]);
    }
    if (ci == 0) {
     mbar_wait(bars_addr + (uint32_t)(kXFullBar + xs) * 8u, (uint32_t)(seq / kXStages) & 1u);
    }
    wg_fence();
    const uint64_t xd_ci = xd + (uint64_t)(ci * 32);
#pragma unroll
    for (int jj = 0; jj < GS; ++jj) {
     if (FIRST && ci == 0 && jj == 0)
      WGSMMA<NTT>::mma0(d, af[0][0], af[0][1], af[0][2], af[0][3], xd);
     else
      WGSMMA<NTT>::mma(d, af[jj][0], af[jj][1], af[jj][2], af[jj][3], xd_ci + (uint64_t)(jj * 16));
    }
    wg_commit();
    wg_wait<1>();
    if (ci == 0) {
     if (prev >= 0) {
      if (lane == 0) mbar_arrive1(bars_addr + (uint32_t)(kXEmptyBar + prev) * 8u);
      prev = -1;
     }
    }
    if (FIRST && ci == 3 && pd.kind) wgs_flush<PB>(p, S, pd);
   }
  }
  prev = xs;
  ++seq;
 };
 stage(std::true_type{});
#pragma unroll 1
 for (int st = s0 + 1; st < s1; ++st)
  stage(std::false_type{});
 wg_wait<0>();
 if (lane == 0) mbar_arrive1(bars_addr + (uint32_t)(kXEmptyBar + prev) * 8u);
 if (slot >= 0) {
  const int fslot = 2 * (int)blockIdx.x + ((u << 4) + s0 == S.wgr[2 * PB] ? 0 : 1);
  float* fb = wgs_fix(p, PB) + (size_t)(fslot * kWarpGroups + wg) * kFixupWidth + wt * 4;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt)
   __stcg(
     reinterpret_cast<float4*>(fb + nt * kFixupTileFloats), make_float4(d[nt][0], d[nt][1], d[nt][2], d[nt][3]));
  pd = WgsPend{(PB && s0 == 0) ? kPendReduce : kPendAddPartial, u, slot, s1 - s0};
  return;
 }
 const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
 for (int nt = 0; nt < NTT; ++nt)
  wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
 if (!PB) pd = WgsPend{kPendPublish, u, -1, 0};
}
template <bool PB, int N = 1>
__device__ __forceinline__ void wgs_seg_dispatch(
  const Params& p,
  Smem& S,
  unsigned char* ring,
  int u,
  int s0,
  int s1,
  int slot,
  int& seq,
  WgsPend& pd,
  int ntt) {
 if constexpr (N < 8) {
  if (ntt == N) {
   wgs_seg<PB, N>(p, S, ring, u, s0, s1, slot, seq, pd);
   return;
  }
  wgs_seg_dispatch<PB, N + 1>(p, S, ring, u, s0, s1, slot, seq, pd, ntt);
 } else {
  wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd);
 }
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
 constexpr int UBL = job_units_log2(PB);
 WgsPend pd{kPendNone, 0, 0, 0};
#pragma unroll 1
 for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
  if (gs >= ge) {
   const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
   if (ge == a1 && sp > a0) {
    gs = a0;
    ge = sp;
   } else
    break;
  }
  const int u = gs >> 4, s0 = gs & 15, s1 = min(K_CHUNKS, s0 + (ge - gs));
  const int slot = (s1 - s0 == K_CHUNKS) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
  const int ntt = (S.job_count[u >> UBL] + 7) >> 3;
  wgs_seg_dispatch<PB>(p, S, ring, u, s0, s1, slot, seq, pd, ntt);
  gs += s1 - s0;
 }
 wgs_flush<PB>(p, S, pd);
}
constexpr int kH200Ctas = 132;
static __constant__ const uint32_t kH200CtaEdges[kH200Ctas + 1] = {
  0,     506,   1002,  1495,  1992,  2484,  2980,  3473,  3971,  4469,  4968,  5464,  5960,  6454,  6951,
  7448,  7946,  8445,  8945,  9443,  9937,  10429, 10925, 11424, 11924, 12423, 12920, 13419, 13917, 14413,
  14912, 15411, 15909, 16407, 16903, 17402, 17897, 18393, 18884, 19379, 19876, 20372, 20867, 21358, 21852,
  22345, 22837, 23333, 23832, 24328, 24827, 25322, 25820, 26318, 26815, 27313, 27809, 28306, 28804, 29298,
  29797, 30291, 30786, 31279, 31777, 32275, 32772, 33265, 33764, 34262, 34757, 35247, 35740, 36238, 36735,
  37229, 37728, 38227, 38722, 39220, 39719, 40219, 40717, 41213, 41710, 42207, 42704, 43199, 43699, 44196,
  44693, 45190, 45689, 46188, 46685, 47183, 47679, 48174, 48672, 49175, 49671, 50168, 50668, 51165, 51658,
  52154, 52655, 53150, 53647, 54144, 54638, 55130, 55623, 56120, 56616, 57113, 57610, 58107, 58603, 59101,
  59599, 60094, 60588, 61084, 61577, 62069, 62565, 63058, 63551, 64047, 64544, 65037, 65536};
__device__ __forceinline__ uint32_t wgs_bound(uint32_t tot, int c, int G) {
 return G == kH200Ctas ? (uint32_t)(((uint64_t)tot * kH200CtaEdges[c]) >> 16) : tot * (uint32_t)c / (uint32_t)G;
}
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
 if (nj == 0) return 0;
 const int* pre = pb ? S.cost2 : S.cost13;
 int lo = 0, hi = nj;
 while (hi - lo > 1) {
  const int mid = (lo + hi) >> 1;
  if ((uint32_t)pre[mid] <= x)
   lo = mid;
  else
   hi = mid;
 }
 const uint32_t cs = (uint32_t)wgs_cost(pb, S.job_count[lo]);
 return (lo << job_stages_log2(pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __noinline__ void wgs_ranges(Smem& S) {
 const int lane = threadIdx.x & 31;
 const int nj = S.full_jobs + S.small_jobs;
 uint32_t carry = 0, carryB = 0;
 for (int b = 0; b < nj; b += 32) {
  const int j = b + lane;
  const int cnt = j < nj ? S.job_count[j] : 0;
  const uint32_t ca = j < nj ? ((uint32_t)wgs_cost(0, cnt) << job_stages_log2(0)) : 0u;
  const uint32_t cb = j < nj ? ((uint32_t)wgs_cost(1, cnt) << job_stages_log2(1)) : 0u;
  const uint32_t ia = inclusive_sum(ca, lane), ib = inclusive_sum(cb, lane);
  if (j < nj) {
   S.cost13[j] = (int)(carry + ia - ca);
   S.cost2[j] = (int)(carryB + ib - cb);
  }
  carry += __shfl_sync(~0u, ia, 31);
  carryB += __shfl_sync(~0u, ib, 31);
 }
 if (lane == 0) {
  S.cost13[nj] = (int)carry;
  S.cost2[nj] = (int)carryB;
  S.total13 = carry;
  S.total2 = carryB;
 }
 __syncwarp();
 if (lane < 4) S.wgr[lane] = wgs_edge(S, lane >> 1, (int)blockIdx.x + (lane & 1), (int)gridDim.x);
}
__device__ __forceinline__ int wgs_edge(const Smem& S, int pb, int c, int G) {
 const int nj = S.full_jobs + S.small_jobs;
 return c == G ? (nj << job_stages_log2(pb)) : wgs_stage_at(S, nj, pb, wgs_bound(pb ? S.total2 : S.total13, c, G));
}
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
 const uint32_t tot = pb ? S.total2 : S.total13;
 const int j = s >> job_stages_log2(pb);
 const uint32_t xe = (uint32_t)(pb ? S.cost2 : S.cost13)[j] +
           (uint32_t)((s & ((1 << job_stages_log2(pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.job_count[j]);
 int c = __float2int_rz(__fdividef((float)((xe - 1u) * (uint32_t)G), (float)tot));
 if (c > G - 1) c = G - 1;
 while (c + 1 < G && wgs_bound(tot, c + 1, G) < xe)
  ++c;
 while (c > 0 && wgs_bound(tot, c, G) >= xe)
  --c;
 return c;
}
__device__ __forceinline__ void publish_gathered_rows(const Params& p, const Smem& S, int lane) {
 const int nj = S.full_jobs + S.small_jobs;
 const int2 rows = gather_rows(S);
 for (int j = lane; j < nj; j += 32) {
  const int a = max(rows.x, S.jrow[j]), b = min(rows.y, S.jrow[j + 1]);
  const int ready = min(b, S.jrow[j] + S.job_count[j]) - a;
  if (ready > 0) red_release_add_s32(p.xready + j, ready);
 }
}
__device__ __forceinline__ void combine_token(const Params& p, const Smem& S, float* red, int tk) {
 static_assert(HD == NT * 8, "8 columns per thread");
 constexpr int kRowFloat4Log2 = 10;
 static_assert((4 << kRowFloat4Log2) == HD, "float4 row stride");
 const int tid = threadIdx.x, lane = tid & 31, w_off = (tid >> 5) * TOP_K;
 const int col0 = (tid >> 5) * 256 + lane * 4;
 const float4* yp0 = reinterpret_cast<const float4*>(p.ybuf + col0);
 uint2* op = reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col0);
 const int q_lane = (lane < TOP_K) ? (int)S.pos[tk * TOP_K + lane] : -1;
 const uint32_t amask = __ballot_sync(~0u, q_lane >= 0);
 if (amask == 0u) {
  op[0] = make_uint2(0u, 0u);
  op[32] = make_uint2(0u, 0u);
  return;
 }
 float4 va[TOP_K], vb[TOP_K];
#pragma unroll
 for (int sl = 0; sl < TOP_K; ++sl) {
  const int q = __shfl_sync(~0u, q_lane, sl);
  if (q >= 0) {
   const float4* rp = yp0 + ((uint32_t)q << kRowFloat4Log2);
   va[sl] = __ldcg(rp);
   vb[sl] = __ldcg(rp + 32);
  }
 }
#pragma unroll
 for (int sl = 0; sl < TOP_K; ++sl)
  if (amask & (1u << sl)) {
   const float ps = reduce_sum(
     va[sl].x * va[sl].x + va[sl].y * va[sl].y + va[sl].z * va[sl].z + va[sl].w * va[sl].w + vb[sl].x * vb[sl].x +
     vb[sl].y * vb[sl].y + vb[sl].z * vb[sl].z + vb[sl].w * vb[sl].w);
   if (lane == 0) red[w_off + sl] = ps;
  }
 bar_sync<CTA_BARRIER, NT>();
 const float tsum = slot_sum_squares(red, lane, (amask & (1u << (lane & 7))) != 0);
 const float r_lane = (lane < TOP_K && (amask & (1u << lane)))
              ? (__ldg(p.topk_w + tk * TOP_K + lane) * rsqrtf(tsum * (1.f / HD) + p.eps))
              : 0.f;
 float acc[8] = {};
#pragma unroll
 for (int sl = 0; sl < TOP_K; ++sl)
  if (amask & (1u << sl)) {
   const float r = __shfl_sync(~0u, r_lane, sl);
   acc[0] += r * va[sl].x;
   acc[1] += r * va[sl].y;
   acc[2] += r * va[sl].z;
   acc[3] += r * va[sl].w;
   acc[4] += r * vb[sl].x;
   acc[5] += r * vb[sl].y;
   acc[6] += r * vb[sl].z;
   acc[7] += r * vb[sl].w;
  }
 op[0] = make_uint2(bf16x2(acc[0], acc[1]), bf16x2(acc[2], acc[3]));
 op[32] = make_uint2(bf16x2(acc[4], acc[5]), bf16x2(acc[6], acc[7]));
}
__global__ void __launch_bounds__(kCtaThreads, 1) moe_fused(Params p) {
 Smem& S = *reinterpret_cast<Smem*>(smem_raw);
 unsigned char* ring = smem_raw + smem_header_bytes<Smem>();
 const int tid = threadIdx.x;
 pdl_wait();
 if (tid >= NT) {
  if (tid < NT + 32)
   wgs_wproducer(p, S, ring);
  else
   wgs_xproducer(p, S, ring);
  return;
 }
 prefetch_rows_l2<NT>(p.x, p.M);
 int gen = 0;
 if (tid == 0) gen = read_generation(p.ctr);
 if (tid < kXEmptyBar + kXStages) {
  mbar_init(S.bars + tid, tid < kWeightEmptyBar ? 1 : tid < kXFullBar ? NW : tid < kXEmptyBar ? 1 : NW);
  cuda::ptx::fence_mbarrier_init(cuda::ptx::sem_release, cuda::ptx::scope_cluster);
 }
 route(p, S);
 if (tid == 0) {
  S.gen = gen;
  clear_next_generation(p.ctr, gen);
 }
 wgs_gather(p, S);
 bar_sync<CTA_BARRIER, NT>();
 if (tid < 32) publish_gathered_rows(p, S, tid);
 bar_sync<JOIN_BARRIER, kCtaThreads>();
 int seq = 0;
 wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
 wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
 pdl_go();
 constexpr int kDoneFlags = kMaxJobs * kDoneFlagsPerJob;
 constexpr int kResetBlocks = (kDoneFlags + NT - 1) / NT;
 const bool finish = (int)blockIdx.x < max(p.M, kResetBlocks);
 bar_sync<CTA_BARRIER, NT>();
 if (tid == 0) grid_arrive(p.ctr, S.gen, finish, 32);
 bar_sync<CTA_BARRIER, NT>();
 if (!finish) return;
 float* red = reinterpret_cast<float*>(ring);
 for (int tk = blockIdx.x, step = 0; tk < p.M; tk += gridDim.x, ++step)
  combine_token(p, S, red + (step & 1) * 128, tk);
 const int i0 = blockIdx.x * NT + tid;
 if (i0 < kMaxJobs) p.xready[i0] = 0;
 if (i0 < kDoneFlags) p.done13[i0] = 0;
}
}
}
namespace sglang {
namespace {
struct MuseSparkMoeFused : MuseMoeEntry<MuseSparkMoeFused, muse_moe_fused::kMaxTokens> {
 static auto shared_memory_bytes() -> size_t {
  using namespace muse_moe_fused;
  return smem_header_bytes<Smem>() + size_t{kWeightStages} * UNIT_BYTES + size_t{kXStages} * kXStageBytes;
 }
 static auto sizes() -> MoeScratch {
  using namespace muse_moe_fused;
  return {INDEX_HEADER_INTS + kMaxJobs, int64_t{kMaxPairs} * HD + int64_t{kFixupFloats}, 2 * int64_t{kXRows} * HD};
 }
 static void launch(const MoeRunArgs& a) {
  using namespace host;
  using namespace muse_moe_fused;
  CHECK_HOST((reinterpret_cast<uintptr_t>(a.topk_ids.data_ptr()) & 15) == 0) << "topk_ids must be 16 B aligned";
  CHECK_HOST(a.grid >= 1 && a.grid <= kFixupSlots) << "grid exceeds the fixup slots";
  runtime::set_max_dynamic_smem_per_device<moe_fused>(a.call.device, shared_memory_bytes());
  Params p{};
  init_moe_params(p, a);
  p.xready = p.ctr + INDEX_HEADER_INTS;
  p.done13 = wgs_cnt(p, 0) + kFixupCounters;
  p.xA = ptr<bf16_t*>(a.bf16s);
  p.xB = p.xA + size_t{kXRows} * HD;
  LaunchKernel(static_cast<int>(a.grid), kCtaThreads, a.call.device, shared_memory_bytes())(moe_fused, p);
 }
};
}
}
