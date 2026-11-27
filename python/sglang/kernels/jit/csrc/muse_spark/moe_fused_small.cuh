#pragma once
#include "moe_fused_common.cuh"
namespace {
namespace muse_moe_small {
using namespace muse_moe;
template <bool KEEP>
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
 if constexpr (KEEP)
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a),
         "h"(*reinterpret_cast<unsigned short*>(&v)),
         "l"(L2_EVICT_LAST)
         : "memory");
 else
  *a = v;
}
constexpr int kStages = 4, NW = 8, NT = NW * 32, PREISSUE_UNITS = 2, RED_SLOTS = 4;
static_assert(RED_SLOTS == 4, "partial-sum slot phases use q >> 2");
constexpr int kCtaThreads = NT + 64;
template <bool kMultiToken>
constexpr int kTailUnits = kMultiToken ? 1 : 2;
constexpr int kChunks = 64 / NW;
constexpr int RED_W = 4;
constexpr int kBlocks13 = 2 * HD / 16, kBlocks2 = HD / 16;
constexpr int kBlocks13Log2 = 9, kBlocks2Log2 = 8;
static_assert((1 << kBlocks13Log2) == kBlocks13 && (1 << kBlocks2Log2) == kBlocks2, "row blocks are powers of two");
static_assert(NW * 2 == K_CHUNKS, "each warp owns two 256-wide K chunks");
constexpr int kMaxTokens = MUSE_SMALL_MAX_TOKENS, kMaxPairs = kMaxTokens * TOP_K, kMaxJobs = LOCAL_EXPERTS + kSpareJobs;
constexpr int INPUT_READY_BARRIER = 12;
static_assert(kMaxPairs <= 64, "routing covers two entries per lane");
static_assert(NW == TOP_K && kBlocks2 == 32 * 8, "one warp sums one slot's 256 partial squares");
struct Params : MoeCommonParams {
 __nv_bfloat16* inter;
 float* ssu;
};
struct Smem {
 float red[RED_SLOTS][NW][32][RED_W];
 uint64_t stage_empty[8], ws_ring_full[8], ws_ring_empty[8];
 int unit_range[4];
 uint64_t bars[12];
 int preissued;
 int cnt[64];
 int job_expert[kMaxJobs], job_start[kMaxJobs], job_count[kMaxJobs];
 int full_jobs, small_jobs;
 int gen;
 float sum_squares[TOP_K];
 short ent[kMaxPairs];
 short pos[kMaxPairs];
};
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ float4 sum_partials(const Smem& S, uint32_t bb, int lane) {
 float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
 for (int w = 0; w < NW; ++w) {
  const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
  sm.x += t.x;
  sm.y += t.y;
  sm.z += t.z;
  sm.w += t.w;
 }
 return sm;
}
template <bool kMultiToken>
__device__ __forceinline__ void
store_y(const Params& p, const Smem& S, int j, int rb, float4 sm, float gsc, uint32_t lnw0, uint32_t lnw1, int lane) {
 const int gg = lane >> 2, tt = lane & 3;
 const int cnt = S.job_count[j], st = S.job_start[j];
 const int n0 = rb * 16 + gg;
 const float nw0 = __uint_as_float(lnw0 << 16), nw1 = __uint_as_float(lnw1 << 16);
 float sq0 = 0.f, sq1 = 0.f;
#pragma unroll
 for (int h = 0; h < 2; ++h) {
  const int tk = 2 * tt + h;
  const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
  const float sqh = v0f * v0f + v1f * v1f;
  if (h == 0)
   sq0 = sqh;
  else
   sq1 = sqh;
  if (tk < cnt) {
   st_keep_f32<kMultiToken>(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
   st_keep_f32<kMultiToken>(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
  }
 }
 const float s_pair = (gg & 1) ? sq0 : sq1;
 const float sq = reduce_sum<8, 32>(((gg & 1) ? sq1 : sq0) + __shfl_xor_sync(~0u, s_pair, 4));
 const int tk_l = 2 * tt + (gg & 1);
 if (gg < 2 && tk_l < cnt) st_keep_f32<kMultiToken>(p.ssu + (size_t)(st + tk_l) * kBlocks2 + rb, sq);
}
__device__ __forceinline__ bool route_distinct(Smem& S, int e0, int lane, int E) {
 const uint32_t experts = __reduce_or_sync(~0u, e0 >= 0 ? 1u << e0 : 0u);
 const uint32_t active = __ballot_sync(~0u, e0 >= 0);
 if (__popc(experts) != __popc(active)) return false;
 if (e0 >= 0) {
  const int q = __popc(experts & ((1u << e0) - 1u));
  S.job_expert[q] = e0;
  S.job_start[q] = q;
  S.job_count[q] = 1;
  S.ent[q] = (short)lane;
  S.pos[lane] = (short)q;
 } else if (lane < E) {
  S.pos[lane] = -1;
 }
 if (lane == 0) {
  S.full_jobs = 0;
  S.small_jobs = __popc(experts);
 }
 return true;
}
__device__ __forceinline__ void route_shared(Smem& S, int e0, int e1, int lane, int E) {
 const unsigned lt = (1u << lane) - 1u;
 const unsigned p0 = __match_any_sync(~0u, e0);
 const int r0 = __popc(p0 & lt);
 S.cnt[lane] = 0;
 __syncwarp();
 if (e0 >= 0 && r0 == 0) S.cnt[e0] = __popc(p0);
 __syncwarp();
 unsigned p1 = 0u;
 int r1 = 0, c1 = 0;
 if (E > 32) {
  p1 = __match_any_sync(~0u, e1);
  r1 = __popc(p1 & lt);
  if (e1 >= 0) c1 = S.cnt[e1];
  __syncwarp();
  if (e1 >= 0 && r1 == 0) S.cnt[e1] = c1 + __popc(p1);
  __syncwarp();
 }
 const int tot = S.cnt[lane];
 const int nsj = tot > 0 ? 1 : 0;
 const uint32_t packed = inclusive_sum(((uint32_t)nsj << 16) | (uint32_t)tot, lane);
 const int incl = (int)(packed & 0xffffu);
 const int si = (int)(packed >> 16);
 const int off = incl - tot;
 const int nsTot = __shfl_sync(~0u, si, 31);
 const int sj = si - nsj;
 if (nsj) {
  S.job_expert[sj] = lane;
  S.job_start[sj] = off;
  S.job_count[sj] = tot;
 }
 if (lane == 0) {
  S.full_jobs = 0;
  S.small_jobs = nsTot;
 }
 __syncwarp();
 const int o0 = __shfl_sync(~0u, off, e0 & 31);
 if (e0 >= 0) {
  const int q = o0 + r0;
  S.ent[q] = (short)lane;
  S.pos[lane] = (short)q;
 } else if (lane < E) {
  S.pos[lane] = -1;
 }
 if (E > 32) {
  const int o1 = __shfl_sync(~0u, off, e1 & 31);
  if (e1 >= 0) {
   const int q = o1 + c1 + r1;
   S.ent[q] = (short)(lane + 32);
   S.pos[lane + 32] = (short)q;
  } else if (lane + 32 < E) {
   S.pos[lane + 32] = -1;
  }
 }
}
template <bool kMultiToken>
__device__ void route(const Params& p, Smem& S) {
 const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
 const int E = p.M * TOP_K;
 if (warp == 0) {
  int e0 = -1, e1 = -1;
  if (lane < E) {
   e0 = local_expert(__ldg(p.topk_ids + lane), p.ebase, p.nloc);
  }
  if (lane + 32 < E) {
   e1 = local_expert(__ldg(p.topk_ids + lane + 32), p.ebase, p.nloc);
  }
  if (kMultiToken || !route_distinct(S, e0, lane, E)) route_shared(S, e0, e1, lane, E);
 }
 bar_sync<CTA_BARRIER, NT>();
}
template <bool kMultiToken, bool PB>
__device__ __forceinline__ void ring_issue(
  const Params& p, int expert, int strip, uint32_t slot_s, uint32_t bar_s, uint32_t empty = 0, uint32_t phase = 0) {
 const unsigned char* base = PB ? p.w2 : p.w13;
 if (empty) mbar_wait(empty, phase);
 mbar_expect(bar_s, UNIT_BYTES);
#pragma unroll 4
 for (int kc = 0; kc < K_CHUNKS; ++kc) {
  const uint32_t dst = slot_s + (uint32_t)(kc * STRIP_BYTES);
  const unsigned char* src = base + strip_offset(expert, PB ? kBlocks2 : kBlocks13, strip, kc);
  if constexpr (kMultiToken)
   bulk_load_hint(dst, src, STRIP_BYTES, bar_s, L2_EVICT_FIRST);
  else
   bulk_load(dst, src, STRIP_BYTES, bar_s);
 }
}
__device__ __forceinline__ uint4 ld_ca_u4(const uint4* p) {
 uint4 v;
 asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
 return v;
}
template <bool kMultiToken, bool PB>
__device__ __forceinline__ void
load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp, uint4 (&x)[2 * kChunks]) {
 const int g = lane >> 2, t = lane & 3;
 if (kMultiToken ? g < S.job_count[j] : g == 0) {
  const int st = S.job_start[j];
  const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + g) * HD : p.x + (size_t)(S.ent[st + g] / TOP_K) * HD;
  const uint4* src = reinterpret_cast<const uint4*>(row + warp * 512 + 64 * t);
#pragma unroll
  for (int i = 0; i < 2 * kChunks; ++i) {
   const uint4* a = src + (i >> 3) * 32 + (i & 7);
   x[i] = PB ? ld_ca_u4(a) : __ldg(a);
  }
 } else {
#pragma unroll
  for (int i = 0; i < 2 * kChunks; ++i)
   x[i] = make_uint4(0, 0, 0, 0);
 }
}
__device__ __forceinline__ uint32_t chunk_offset(int c) {
 return (uint32_t)((c >> 2) * STRIP_BYTES + (c & 3) * 512);
}
template <bool kMultiToken>
__device__ __forceinline__ void ws_issue(
  const Params& p,
  Smem& S,
  int q,
  int nA,
  int a0,
  int b0,
  uint32_t ring_addr,
  uint32_t bars_addr,
  uint32_t empty = 0,
  uint32_t phase = 0) {
 const int sl = q % kStages;
 const uint32_t slot_s = ring_addr + (uint32_t)(sl * UNIT_BYTES), bar_s = bars_addr + (uint32_t)(sl * 8);
 if (q < nA) {
  const int v = a0 + q, j = S.full_jobs + v / kBlocks13;
  ring_issue<kMultiToken, false>(p, S.job_expert[j], v % kBlocks13, slot_s, bar_s, empty, phase);
 } else {
  const int v = b0 + q - nA, j = S.full_jobs + v / kBlocks2;
  ring_issue<kMultiToken, true>(p, S.job_expert[j], v % kBlocks2, slot_s, bar_s, empty, phase);
 }
}
template <bool kMultiToken, bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring) {
 const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
 const uint32_t bars_addr = smem_u32(S.bars), ws_empty_addr = smem_u32(S.ws_ring_empty),
         ws_full_addr = smem_u32(S.ws_ring_full), ring_addr = smem_u32(ring);
 const uint32_t warp_addr = ring_addr + (uint32_t)(2 * warp * STRIP_BYTES);
 constexpr int rbs = PB ? kBlocks2 : kBlocks13;
 const int full_jobs = S.full_jobs;
 const int nU = v1 - v0;
 const int nA = S.unit_range[1] - S.unit_range[0];
 const int seq0 = PB ? nA : 0;
 uint4 x0[2 * kChunks];
 int curj = -1;
 float lgs = 0.f;
 uint32_t lnw0 = 0u, lnw1 = 0u;
 if (PB && warp < kTailUnits<kMultiToken> && warp < nU) {
  const int vl = v0 + nU - 1 - warp, jl = full_jobs + vl / kBlocks2, rbl = vl - (vl / kBlocks2) * kBlocks2,
       n0l = rbl * 16 + (lane >> 2);
  lgs = __ldg(p.gs2 + S.job_expert[jl]);
  lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
  lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
 }
 if (!PB && nU > 0) {
  load_x_regs<kMultiToken, false>(p, S, full_jobs + v0 / rbs, lane, warp, x0);
  curj = full_jobs + v0 / rbs;
 }
 for (int i = 0; i < nU; ++i) {
  const int v = v0 + i;
  const int j = full_jobs + v / rbs;
  if (PB && j != curj && lane < 8) {
   const __nv_bfloat16* row = p.inter + (size_t)S.job_start[j] * HD;
   prefetch_global_l2(row + warp * 512 + lane * 64);
  }
  const int q = seq0 + i;
  const int sl = q % kStages;
  mbar_wait(bars_addr + (uint32_t)(sl * 8), (uint32_t)((q / kStages) & 1));
  const uint32_t swb = warp_addr + (uint32_t)(sl * UNIT_BYTES) + (uint32_t)(lane * 16);
  uint32_t sgp[2][4];
  strip_scales(warp_addr + (uint32_t)(sl * UNIT_BYTES), lane, p.scale_bias, 16u, sgp[0]);
  strip_scales(warp_addr + (uint32_t)(sl * UNIT_BYTES + STRIP_BYTES), lane, p.scale_bias, 16u, sgp[1]);
  uint4 cwn = lds_u4(swb + chunk_offset(0));
  uint4 codes_ahead = lds_u4(swb + chunk_offset(1));
  if (PB && j != curj) {
   if (tid == 0) spin_ge(p.done13 + j, kBlocks13, 16);
   bar_sync<INPUT_READY_BARRIER, NT>();
  }
  if (j != curj) {
   curj = j;
   load_x_regs<kMultiToken, PB>(p, S, j, lane, warp, x0);
  }
  float acc[4][4] = {};
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
   const uint4 w = cwn;
   if (c + 1 < kChunks) cwn = codes_ahead;
   if (c + 2 < kChunks) codes_ahead = lds_u4(swb + chunk_offset(c + 2));
   if (c == kChunks - 3) {
    __syncwarp();
    if (lane == 0) mbar_arrive1(smem_u32(S.stage_empty) + (uint32_t)(sl * 8));
   }
   uint32_t a[4][4];
   strip_afrag(w, sgp[c >> 2], a);
#pragma unroll
   for (int st = 0; st < 4; ++st) {
    const uint4 xv = x0[(c >> 2) * 8 + 2 * st + ((c & 3) >> 1)];
    mma_bf16(acc[st], a[st], (c & 1) ? xv.z : xv.x, (c & 1) ? xv.w : xv.y);
   }
  }
#pragma unroll
  for (int k = 0; k < 4; ++k)
   acc[0][k] += acc[1][k] + acc[2][k] + acc[3][k];
  const uint32_t bb = (uint32_t)q & (uint32_t)(RED_SLOTS - 1);
  mbar_wait(ws_empty_addr + bb * 8u, (((uint32_t)q >> 2) & 1u) ^ 1u);
  *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
  if (!(PB && i >= nU - kTailUnits<kMultiToken>)) {
   __syncwarp();
   if (lane == 0) mbar_arrive1(ws_full_addr + bb * 8u);
  }
 }
 if (PB && nU > 0) bar_sync<CTA_BARRIER, NT>();
 if (PB && warp < kTailUnits<kMultiToken> && warp < nU) {
  const int ul = nU - 1 - warp;
  const int q = seq0 + ul;
  const uint32_t bb = (uint32_t)q & (uint32_t)(RED_SLOTS - 1);
  const int v = v0 + ul, j = full_jobs + v / kBlocks2, rb = v - (v / kBlocks2) * kBlocks2;
  const float4 sm = sum_partials(S, bb, lane);
  store_y<kMultiToken>(p, S, j, rb, sm, lgs * TWO62, lnw0, lnw1, lane);
 }
}
template <bool kMultiToken>
__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
 const int lane = threadIdx.x & 31;
 bar_sync<JOIN_BARRIER, kCtaThreads>();
 const uint32_t ws_empty_addr = smem_u32(S.ws_ring_empty), ws_full_addr = smem_u32(S.ws_ring_full);
 const int a0 = S.unit_range[0], a1 = S.unit_range[1], b0 = S.unit_range[2], b1 = S.unit_range[3];
 const int nA = a1 - a0, N = nA + (b1 - b0);
 const int full_jobs = S.full_jobs;
 const int gg = lane >> 2, tt = lane & 3;
 const int Nh = N - min(kTailUnits<kMultiToken>, b1 - b0);
 for (int q = 0; q < Nh; ++q) {
  const bool PB = q >= nA;
  const int v = PB ? b0 + (q - nA) : a0 + q;
  const int rbs_s = PB ? kBlocks2Log2 : kBlocks13Log2;
  const int j = full_jobs + (v >> rbs_s), rb = v & ((1 << rbs_s) - 1);
  const int cnt = S.job_count[j], st = S.job_start[j], ce = S.job_expert[j];
  const float gsc = __ldg(PB ? p.gs2 + ce : p.gs13 + ce) * TWO62;
  const int n0 = rb * 16 + gg;
  uint32_t lnw0 = 0u, lnw1 = 0u;
  if (PB) {
   lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0);
   lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0 + 8);
  }
  const uint32_t bb = (uint32_t)q & (uint32_t)(RED_SLOTS - 1);
  mbar_wait(ws_full_addr + bb * 8u, ((uint32_t)q >> 2) & 1u);
  const float4 sm = sum_partials(S, bb, lane);
  __syncwarp();
  if (lane == 0) mbar_arrive1(ws_empty_addr + bb * 8u);
  if (!PB) {
   const int col = gate_column(rb * 8 + gg);
#pragma unroll
   for (int h = 0; h < 2; ++h) {
    const int tk = 2 * tt + h;
    if (tk < cnt)
     st_keep_bf16<kMultiToken>(
       p.inter + ((size_t)(st + tk) * HD + col),
       __float2bfloat16(silu_mul((h ? sm.y : sm.x) * gsc, (h ? sm.w : sm.z) * gsc)));
   }
   if (v + 1 == a1 || rb == kBlocks13 - 1) {
    __syncwarp();
    if (lane == 0) {
     const int a = max(a0, (j - full_jobs) * kBlocks13);
     red_release_add_s32(p.done13 + j, v + 1 - a);
    }
   }
  } else {
   store_y<kMultiToken>(p, S, j, rb, sm, gsc, lnw0, lnw1, lane);
  }
 }
 __threadfence();
 bar_sync<JOIN_BARRIER, kCtaThreads>();
}
template <bool kMultiToken>
__device__ void ws_producer(const Params& p, Smem& S, unsigned char* ring) {
 bar_sync<JOIN_BARRIER, kCtaThreads>();
 if ((threadIdx.x & 31) == 0) {
  const int a0 = S.unit_range[0], b0 = S.unit_range[2], nA = S.unit_range[1] - a0;
  const int count = nA + S.unit_range[3] - b0;
  const uint32_t empty = smem_u32(S.stage_empty), full = smem_u32(S.bars), base = smem_u32(ring);
  proxy_async_shared();
  for (int q = S.preissued; q < count; ++q)
   ws_issue<kMultiToken>(
     p,
     S,
     q,
     nA,
     a0,
     b0,
     base,
     full,
     q >= kStages ? empty + (uint32_t)(q % kStages) * 8u : 0u,
     (uint32_t)(q / kStages - 1) & 1u);
 }
 bar_sync<JOIN_BARRIER, kCtaThreads>();
}
template <bool kMultiToken>
__global__ void __launch_bounds__(kCtaThreads, 1) moe_small(Params p) {
 Smem& S = *reinterpret_cast<Smem*>(smem_raw);
 unsigned char* ring = smem_raw + smem_header_bytes<Smem>();
 const int tid = threadIdx.x;
 if (tid >= NT) {
  if (tid >= NT + 32)
   ws_producer<kMultiToken>(p, S, ring);
  else
   ws_helper<kMultiToken>(p, S, ring);
  return;
 }
 if (tid >= NT - 32) {
  const int ln = tid & 31;
  if (ln < kStages) mbar_init(S.bars + ln, 1);
  if (ln < kStages) mbar_init(S.stage_empty + ln, NW);
  if (ln < RED_SLOTS) {
   mbar_init(S.ws_ring_full + ln, NW);
   mbar_init(S.ws_ring_empty + ln, 1);
  }
  cuda::ptx::fence_mbarrier_init(cuda::ptx::sem_release, cuda::ptx::scope_cluster);
  uint32_t m = 0;
  const int E8 = p.M * TOP_K;
  const int ev0 = ln < E8 ? local_expert(__ldg(p.topk_ids + ln), p.ebase, p.nloc) : -1;
  const int ev1 = ln + 32 < E8 ? local_expert(__ldg(p.topk_ids + ln + 32), p.ebase, p.nloc) : -1;
  if (ev0 >= 0) m |= 1u << ev0;
  if (ev1 >= 0) m |= 1u << ev1;
  m = __reduce_or_sync(~0u, m);
  if (ln == 0) {
   const int nJ = __popc(m), nA = nJ * kBlocks13, nB = nJ * kBlocks2;
   const int G = gridDim.x, c = blockIdx.x;
   const float rG = __fdividef(1.f, (float)G);
   const int v0 = muldiv_g(nA, c, G, rG), v1 = muldiv_g(nA, c + 1, G, rG);
   const int n = min(PREISSUE_UNITS, v1 - v0);
   const uint32_t bars_addr = smem_u32(S.bars), ring_addr = smem_u32(ring);
   proxy_async_shared();
   for (int i = 0; i < n; ++i) {
    const int v = v0 + i;
    const int e = (int)__fns(m, 0, (v >> kBlocks13Log2) + 1);
    ring_issue<kMultiToken, false>(
      p, e, v & (kBlocks13 - 1), ring_addr + (uint32_t)(i * UNIT_BYTES), bars_addr + (uint32_t)(i * 8));
   }
   S.preissued = n > 0 ? n : 0;
   S.unit_range[0] = v0;
   S.unit_range[1] = v1;
   S.unit_range[2] = muldiv_g(nB, c, G, rG);
   S.unit_range[3] = muldiv_g(nB, c + 1, G, rG);
  }
 }
 prefetch_rows_l2<NT>(p.x, p.M);
 if (tid == 32) {
  const int gen = read_generation(p.ctr);
  S.gen = gen;
  clear_next_generation(p.ctr, gen);
 }
 route<kMultiToken>(p, S);
 bar_sync<JOIN_BARRIER, kCtaThreads>();
 skinny_ring_ws<kMultiToken, false>(p, S, S.unit_range[0], S.unit_range[1], ring);
 skinny_ring_ws<kMultiToken, true>(p, S, S.unit_range[2], S.unit_range[3], ring);
 bar_sync<JOIN_BARRIER, kCtaThreads>();
 constexpr int FSEGP = HD / (NT * 4);
 const int itp = blockIdx.x, lane = tid & 31;
 const bool hasp = itp < p.M * FSEGP;
 const int tkp = hasp ? itp / FSEGP : 0;
 const int col = (itp % FSEGP) * (NT * 4) + tid * 4;
 const int q_lane = (hasp && lane < TOP_K) ? (int)S.pos[tkp * TOP_K + lane] : -1;
 const uint32_t amask = __ballot_sync(~0u, q_lane >= 0);
 const float w_lane = (q_lane >= 0) ? __ldg(p.topk_w + tkp * TOP_K + lane) : 0.f;
 if (hasp && amask == 0u) *reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = make_uint2(0u, 0u);
 const bool need_sync = (amask != 0u) || (blockIdx.x == 0);
 if (tid == 0) grid_arrive(p.ctr, S.gen, need_sync, 64);
 if (!need_sync) return;
 bar_sync<CTA_BARRIER, NT>();
 if (blockIdx.x == 0 && tid < 32) p.done13[tid] = 0;
 if (amask == 0u) return;
 float4 yv[TOP_K];
#pragma unroll
 for (int s = 0; s < TOP_K; ++s) {
  const int q = __shfl_sync(~0u, q_lane, s);
  yv[s] = q >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col))
          : make_float4(0.f, 0.f, 0.f, 0.f);
 }
 const int q_warp = __shfl_sync(~0u, q_lane, tid >> 5);
 if (q_warp >= 0) {
  const float4* part = reinterpret_cast<const float4*>(p.ssu + (size_t)q_warp * kBlocks2) + 2 * lane;
  const float4 a = __ldcg(part), b = __ldcg(part + 1);
  const float sum = reduce_sum(((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w)));
  if (lane == 0) S.sum_squares[tid >> 5] = sum;
 }
 bar_sync<CTA_BARRIER, NT>();
 const float ss_lane = (q_lane >= 0) ? S.sum_squares[lane] : 0.f;
 const float r_lane = (q_lane >= 0) ? (w_lane * rsqrtf(ss_lane * (1.f / HD) + p.eps)) : 0.f;
 float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
 for (int s = 0; s < TOP_K; ++s) {
  const float r = __shfl_sync(~0u, r_lane, s);
  acc.x += r * yv[s].x;
  acc.y += r * yv[s].y;
  acc.z += r * yv[s].z;
  acc.w += r * yv[s].w;
 }
 *reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = make_uint2(bf16x2(acc.x, acc.y), bf16x2(acc.z, acc.w));
}
}
}
namespace sglang {
namespace {
template <bool kMultiToken>
struct MuseSparkMoeSmall : MuseMoeEntry<MuseSparkMoeSmall<kMultiToken>, kMultiToken ? muse_moe_small::kMaxTokens : 1> {
 static auto shared_memory_bytes() -> size_t {
  using namespace muse_moe_small;
  return smem_header_bytes<Smem>() + size_t{kStages} * UNIT_BYTES;
 }
 static auto sizes() -> MoeScratch {
  using namespace muse_moe_small;
  return {INDEX_HEADER_INTS + LOCAL_EXPERTS, int64_t{kMaxPairs} * (kBlocks2 + HD), int64_t{kMaxPairs} * HD};
 }
 static void launch(const MoeRunArgs& a) {
  using namespace host;
  using namespace muse_moe_small;
  runtime::set_max_dynamic_smem_per_device<moe_small<kMultiToken>>(a.call.device, shared_memory_bytes());
  Params p{};
  init_moe_params(p, a);
  p.done13 = p.ctr + INDEX_HEADER_INTS;
  p.ssu = p.ybuf;
  p.ybuf = p.ssu + size_t{kMaxPairs} * kBlocks2;
  p.inter = ptr<bf16_t*>(a.bf16s);
  LaunchKernel(static_cast<int>(a.grid), kCtaThreads, a.call.device, shared_memory_bytes())(
    moe_small<kMultiToken>, p);
 }
};
}
}
