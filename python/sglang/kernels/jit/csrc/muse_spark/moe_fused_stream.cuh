#pragma once
#include "moe_fused_common.cuh"
namespace {
namespace muse_moe_fused {
using namespace muse_moe;
constexpr int NW = 16, NT = NW * 32;
constexpr int kCtaThreads = NT + 64;
constexpr int PRODUCER_THREADS = kCtaThreads - NT;
constexpr int PLAN_BARRIER = 7, RANGES_BARRIER = 8, WG_BARRIER_BASE = 3;
constexpr int kSmallJobTokens = 8;
constexpr int kJobTokens = MUSE_JOB_TOKENS;
constexpr int kMaxTokens = MUSE_LARGE_MAX_TOKENS, kMaxPairs = kMaxTokens * TOP_K;
constexpr int kMaxJobs = LOCAL_EXPERTS + kMaxPairs / kJobTokens + kSpareJobs;
static_assert(TOP_K == 8, "the large kernel routes 8 experts per token");
extern __shared__ __align__(16) unsigned char smem_raw[];
struct Params : MoeCommonParams {
 __nv_bfloat16* xA;
 __nv_bfloat16* xB;
 int* xready;
};
struct Smem {
 uint64_t bars[24];
 int wglast[4];
 int cost13[kMaxJobs + 1];
 int cost2[kMaxJobs + 1];
 int jrow[kMaxJobs + 1];
 uint32_t total13;
 uint32_t total2;
 int wgr[4];
 int wc[NW][32];
 int job_expert[kMaxJobs], job_start[kMaxJobs], job_count[kMaxJobs];
 int full_jobs, small_jobs;
 int gen;
 signed char eid[kMaxPairs];
 short ent[kMaxPairs];
 short pos[kMaxPairs];
};
__device__ void route(const Params& p, Smem& S) {
 const int tid = threadIdx.x, lane = tid & 31, warp = uniform_warp_index(tid);
 const int E = p.M * TOP_K;
 const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
 const int i0 = warp * CH, i1 = min(E, i0 + CH);
 S.wc[warp][lane] = 0;
 {
  constexpr int LPW = (kMaxPairs + NT - 1) / NT;
  int ev[LPW];
#pragma unroll
  for (int k = 0; k < LPW; ++k) {
   const int i = i0 + k * 32 + lane;
   ev[k] = i < i1 ? __ldg(p.topk_ids + i) : -1;
  }
  __syncwarp();
#pragma unroll
  for (int k = 0; k < LPW; ++k) {
   if (i0 + k * 32 < i1) {
    const int i = i0 + k * 32 + lane;
    const int e = local_expert(ev[k], p.ebase, p.nloc);
    if (i < i1) S.eid[i] = (signed char)e;
    const unsigned peers = __match_any_sync(~0u, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
    __syncwarp();
   }
  }
 }
 bar_sync<CTA_BARRIER, NT>();
 if (warp == 0) {
  int c[NW];
  int tot = 0;
#pragma unroll
  for (int w = 0; w < NW; ++w) {
   c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0;
   tot += c[w];
  }
  const int incl = inclusive_sum(tot, lane);
  const int off = incl - tot;
  int o2 = off;
#pragma unroll
  for (int w = 0; w < NW; ++w) {
   S.wc[w][lane] = o2;
   o2 += c[w];
  }
  const int nfj = tot > kSmallJobTokens ? (tot + kJobTokens - 1) / kJobTokens : 0;
  const int nsj = (tot > 0 && tot <= kSmallJobTokens) ? 1 : 0;
  const uint32_t packed = inclusive_sum(((uint32_t)nsj << 16) | (uint32_t)nfj, lane);
  const uint32_t pTot = __shfl_sync(~0u, packed, 31);
  const int nfTot = (int)(pTot & 0xffffu);
  const int nsTot = (int)(pTot >> 16);
  const int fi = (int)(packed & 0xffffu);
  const int si = (int)(packed >> 16);
  int fj = fi - nfj, sj = nfTot + si - nsj;
  for (int q = 0; q < nfj; ++q) {
   S.job_expert[fj + q] = lane;
   S.job_start[fj + q] = off + q * kJobTokens;
   S.job_count[fj + q] = min(kJobTokens, tot - q * kJobTokens);
  }
  if (nsj) {
   S.job_expert[sj] = lane;
   S.job_start[sj] = off;
   S.job_count[sj] = tot;
  }
  if (lane == 0) {
   S.full_jobs = nfTot;
   S.small_jobs = nsTot;
  }
  bar_arrive<PLAN_BARRIER, PRODUCER_THREADS>();
  const int nj = nfTot + nsTot;
  int carry = 0;
  for (int j0 = 0; j0 < nj; j0 += 32) {
   const int j = j0 + lane;
   const int v = j < nj ? (((S.job_count[j] + 7) >> 3) << 3) : 0;
   const int incl = inclusive_sum(v, lane);
   if (j < nj) S.jrow[j] = carry + incl - v;
   carry += __shfl_sync(~0u, incl, 31);
  }
  if (lane == 0) S.jrow[nj] = carry;
  __syncwarp();
 }
 bar_sync<CTA_BARRIER, NT>();
 for (int base = i0; base < i1; base += 32) {
  const int i = base + lane;
  const int e = (i < i1) ? (int)S.eid[i] : -1;
  const unsigned peers = __match_any_sync(~0u, e);
  int b = 0;
  if (e >= 0) {
   const int ldr = __ffs(peers) - 1;
   if (lane == ldr) {
    b = S.wc[warp][e];
    S.wc[warp][e] = b + __popc(peers);
   }
   b = __shfl_sync(peers, b, ldr);
   const int q = b + __popc(peers & ((1u << lane) - 1u));
   S.ent[q] = (short)i;
   S.pos[i] = (short)q;
  } else if (i < i1) {
   S.pos[i] = -1;
  }
  __syncwarp();
 }
 bar_sync<CTA_BARRIER, NT>();
}
}
}
namespace {
namespace muse_moe_fused {
constexpr int kWeightStages = 3;
constexpr int kXStages = 3;
constexpr int kJobNTiles = kJobTokens / 8;
constexpr int kXStageBytes = kJobNTiles * 4096;
constexpr int kWeightFullBar = 0, kWeightEmptyBar = 3, kXFullBar = 6, kXEmptyBar = 6 + kXStages;
static_assert(kXEmptyBar + kXStages <= 24, "WGS barriers");
constexpr int kFixupSlots = MUSE_FIXUP_SLOTS;
constexpr int kWarpGroups = NT / 128;
constexpr int kFixupTileFloats = 128 * 4;
constexpr int kFixupWidth = kJobNTiles * kFixupTileFloats;
constexpr size_t kFixupPhase = (size_t)2 * kFixupSlots * kWarpGroups * kFixupWidth;
constexpr int kFixupCounters = 2 * kFixupSlots * kWarpGroups;
constexpr int kDoneFlagsPerJob = K_CHUNKS;
constexpr size_t kFixupFloats = 2 * kFixupPhase + kFixupCounters + kMaxJobs * kDoneFlagsPerJob;
__host__ __device__ constexpr int job_units_log2(int pb) {
 return pb ? 4 : 5;
}
__host__ __device__ constexpr int job_stages_log2(int pb) {
 return 9 - pb;
}
static_assert(
  (1 << job_units_log2(0)) * 256 == 2 * HD && (1 << job_units_log2(1)) * 256 == HD && K_CHUNKS == 16 &&
    job_stages_log2(0) == job_units_log2(0) + 4 && job_stages_log2(1) == job_units_log2(1) + 4,
  "job layout matches the model shape");
__host__ __device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
 return p.ybuf + (size_t)kMaxPairs * HD + (size_t)pb * kFixupPhase;
}
__host__ __device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
 return reinterpret_cast<int*>(p.ybuf + (size_t)kMaxPairs * HD + 2 * kFixupPhase) + pb * kFixupSlots * kWarpGroups;
}
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
 unsigned long long r = 0;
 for (int i = 0; i < 8; ++i)
  r |= (unsigned long long)(c[i] & 255) << (8 * i);
 return r;
}
constexpr int kW13Cost[8] = {122, 135, 140, 158, 173, 185, 200, 207};
constexpr int kW2Cost[8] = {92, 104, 115, 123, 132, 144, 156, 174};
constexpr unsigned long long kW13CostPacked = wgs_pack8(kW13Cost), kW2CostPacked = wgs_pack8(kW2Cost);
static_assert(kW13Cost[0] > 0 && kW13Cost[7] < 256 && kW2Cost[0] > 0 && kW2Cost[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
 return (int)(((pb ? kW2CostPacked : kW13CostPacked) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#define MUSE_WGS_OUT(i) "=f"(d[i][0]), "=f"(d[i][1]), "=f"(d[i][2]), "=f"(d[i][3])
#define MUSE_WGS_INOUT(i) "+f"(d[i][0]), "+f"(d[i][1]), "+f"(d[i][2]), "+f"(d[i][3])
#define MUSE_WGS_ACC1(M) M(0)
#define MUSE_WGS_ACC2(M) MUSE_WGS_ACC1(M), M(1)
#define MUSE_WGS_ACC3(M) MUSE_WGS_ACC2(M), M(2)
#define MUSE_WGS_ACC4(M) MUSE_WGS_ACC3(M), M(3)
#define MUSE_WGS_ACC5(M) MUSE_WGS_ACC4(M), M(4)
#define MUSE_WGS_ACC6(M) MUSE_WGS_ACC5(M), M(5)
#define MUSE_WGS_ACC7(M) MUSE_WGS_ACC6(M), M(6)
#define MUSE_WGS_ACC8(M) MUSE_WGS_ACC7(M), M(7)
#define MUSE_WGS_OP(SHAPE, OP, ACC, INOUT, S) \
 asm volatile("wgmma.mma_async.sync.aligned." SHAPE ".f32.bf16.bf16 " OP ", " #S ", 1, 1, 0;\n" \
        : ACC(INOUT) \
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc))
#define MUSE_WGS_MMA(NTT, SHAPE, OP) \
 template <> \
 struct WGSMMA<NTT> { \
  static __device__ __forceinline__ void \
  mma0(float (&d)[NTT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) { \
   MUSE_WGS_OP(SHAPE, OP, MUSE_WGS_ACC##NTT, MUSE_WGS_OUT, 0); \
  } \
  static __device__ __forceinline__ void \
  mma(float (&d)[NTT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) { \
   MUSE_WGS_OP(SHAPE, OP, MUSE_WGS_ACC##NTT, MUSE_WGS_INOUT, 1); \
  } \
 };
#define MUSE_D1 "%0, %1, %2, %3"
#define MUSE_D2 MUSE_D1 ", %4, %5, %6, %7"
#define MUSE_D3 MUSE_D2 ", %8, %9, %10, %11"
#define MUSE_D4 MUSE_D3 ", %12, %13, %14, %15"
#define MUSE_D5 MUSE_D4 ", %16, %17, %18, %19"
#define MUSE_D6 MUSE_D5 ", %20, %21, %22, %23"
#define MUSE_D7 MUSE_D6 ", %24, %25, %26, %27"
#define MUSE_D8 MUSE_D7 ", %28, %29, %30, %31"
template <int NTT>
struct WGSMMA;
MUSE_WGS_MMA(1, "m64n8k16", "{" MUSE_D1 "}, {%4, %5, %6, %7}, %8")
MUSE_WGS_MMA(2, "m64n16k16", "{" MUSE_D2 "}, {%8, %9, %10, %11}, %12")
MUSE_WGS_MMA(3, "m64n24k16", "{" MUSE_D3 "}, {%12, %13, %14, %15}, %16")
MUSE_WGS_MMA(4, "m64n32k16", "{" MUSE_D4 "}, {%16, %17, %18, %19}, %20")
MUSE_WGS_MMA(5, "m64n40k16", "{" MUSE_D5 "}, {%20, %21, %22, %23}, %24")
MUSE_WGS_MMA(6, "m64n48k16", "{" MUSE_D6 "}, {%24, %25, %26, %27}, %28")
MUSE_WGS_MMA(7, "m64n56k16", "{" MUSE_D7 "}, {%28, %29, %30, %31}, %32")
MUSE_WGS_MMA(8, "m64n64k16", "{" MUSE_D8 "}, {%32, %33, %34, %35}, %36")
#undef MUSE_D8
#undef MUSE_D7
#undef MUSE_D6
#undef MUSE_D5
#undef MUSE_D4
#undef MUSE_D3
#undef MUSE_D2
#undef MUSE_D1
#undef MUSE_WGS_MMA
#undef MUSE_WGS_OP
#undef MUSE_WGS_ACC1
#undef MUSE_WGS_ACC2
#undef MUSE_WGS_ACC3
#undef MUSE_WGS_ACC4
#undef MUSE_WGS_ACC5
#undef MUSE_WGS_ACC6
#undef MUSE_WGS_ACC7
#undef MUSE_WGS_ACC8
#undef MUSE_WGS_OUT
#undef MUSE_WGS_INOUT
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
 const int up_end = ((g1 - 1) >> 4) << 4;
 return (pb == 0 && (g1 & 15) != 0 && up_end > g0) ? up_end : g0;
}
__device__ void wgs_ranges(Smem& S);
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
 bar_sync<RANGES_BARRIER, PRODUCER_THREADS>();
 bar_arrive<JOIN_BARRIER, kCtaThreads>();
 if ((threadIdx.x & 31) != 0) return;
 proxy_async_shared();
 const uint32_t bars_addr = smem_u32(S.bars), ring_smem = smem_u32(ring);
 int ws = 0, n = 0;
 uint32_t wph = 0;
#pragma unroll 1
 for (int pb = 0; pb < 2; ++pb) {
  const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
  const int ubl = job_units_log2(pb);
  const unsigned char* base = pb ? p.w2 : p.w13;
#pragma unroll 1
  for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
   if (gs == g1) gs = g0;
   const int u = gs >> 4, st = gs & 15;
   const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
   const uint32_t bar_s = bars_addr + (uint32_t)(kWeightFullBar + ws) * 8u;
   const unsigned char* src = base + ((size_t)(((S.job_expert[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
   if (n >= kWeightStages) mbar_wait(bars_addr + (uint32_t)(kWeightEmptyBar + ws) * 8u, wph ^ 1);
   mbar_expect(bar_s, UNIT_BYTES);
   bulk_load_hint(ring_smem + (uint32_t)(ws * UNIT_BYTES), src, UNIT_BYTES, bar_s, L2_EVICT_FIRST);
   if (++ws == kWeightStages) {
    ws = 0;
    wph ^= 1;
   }
  }
 }
}
constexpr int kXRows = kMaxPairs + 8 * kMaxJobs;
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
 bar_sync<PLAN_BARRIER, PRODUCER_THREADS>();
 wgs_ranges(S);
 bar_sync<RANGES_BARRIER, PRODUCER_THREADS>();
 bar_arrive<JOIN_BARRIER, kCtaThreads>();
 if ((threadIdx.x & 31) != 0) return;
 const uint32_t bars_addr = smem_u32(S.bars), x_ring_addr = smem_u32(ring + kWeightStages * UNIT_BYTES);
 int xs = 0, n = 0;
 uint32_t xph = 0;
#pragma unroll 1
 for (int pb = 0; pb < 2; ++pb) {
  const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
  const int ubl = job_units_log2(pb);
  const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
  int curj = -1, npad = 8;
  uint32_t ready = 0u;
  const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
  for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
   if (gs == g1) gs = g0;
   const int u = gs >> 4, st = gs & 15;
   const int j = u >> ubl;
   if (j != curj) {
    curj = j;
    ready = 0u;
    npad = ((S.job_count[j] + 7) >> 3) << 3;
    jb = xsrc + (size_t)S.jrow[j] * HD;
    if (!pb) {
     spin_ge(p.xready + j, S.job_count[j], 32);
     proxy_async_global();
    }
   }
   const __nv_bfloat16* src = opaque(jb + (size_t)st * npad * 256);
   const uint32_t bytes = opaque((uint32_t)npad * 512u);
   if (pb && !(ready & (1u << st))) {
    spin_ge(p.done13 + j * kDoneFlagsPerJob + st, 8, 32);
    proxy_async_global();
    ready |= 1u << st;
   }
   mbar_wait(bars_addr + (uint32_t)(kXEmptyBar + xs) * 8u, xph ^ 1);
   const uint32_t bar_s = bars_addr + (uint32_t)(kXFullBar + xs) * 8u;
   mbar_expect(bar_s, bytes);
   bulk_load(x_ring_addr + (uint32_t)(xs * kXStageBytes), src, bytes, bar_s);
   if (++xs == kXStages) {
    xs = 0;
    xph ^= 1;
   }
  }
 }
}
__device__ __forceinline__ int2 gather_rows(const Smem& S) {
 const int R = S.jrow[S.full_jobs + S.small_jobs];
 const float rG = __fdividef(1.f, (float)gridDim.x);
 return make_int2(
   2 * muldiv_g(R >> 1, blockIdx.x, gridDim.x, rG), 2 * muldiv_g(R >> 1, blockIdx.x + 1, gridDim.x, rG));
}
__device__ void wgs_gather(const Params& p, Smem& S) {
 const int tid = threadIdx.x, nj = S.full_jobs + S.small_jobs;
 const int2 rows = gather_rows(S);
 const int q0 = rows.x, q1 = rows.y;
 int j = 0;
 if (q0 < q1) {
  int hi = nj;
  while (hi - j > 1) {
   const int mid = (j + hi) >> 1;
   if (S.jrow[mid] <= q0)
    j = mid;
   else
    hi = mid;
  }
 }
 static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
 constexpr int GB = 8;
 const int lane = tid & 31, warp = tid >> 5, odd = lane & 1;
 const int xoff = warp * 256 + 2 * (8 * ((lane >> 1) & 3) + 2 * (lane >> 3) + odd);
 for (int qb = q0; qb < q1; qb += GB) {
  uint4 v0[GB / 2], v1[GB / 2];
  uint4* d[GB / 2];
#pragma unroll
  for (int k = 0; k < GB / 2; ++k) {
   const int q = qb + 2 * k;
   d[k] = nullptr;
   if (q < q1) {
    while (S.jrow[j + 1] <= q)
     ++j;
    const int r = q - S.jrow[j], cnt = S.job_count[j];
    if (r < cnt) {
     const int ntt = (cnt + 7) >> 3, jst = S.job_start[j];
     d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) +
         (((warp * ntt + (r >> 3)) * 32 + (lane & ~1)) * 8 + (r & 7) + odd);
     const unsigned* xs0 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[jst + r] >> 3) * HD + xoff);
     v0[k] = make_uint4(__ldg(xs0), __ldg(xs0 + 32), __ldg(xs0 + 64), __ldg(xs0 + 96));
     if (r + 1 < cnt) {
      const unsigned* xs1 =
        reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[jst + r + 1] >> 3) * HD + xoff);
      v1[k] = make_uint4(__ldg(xs1), __ldg(xs1 + 32), __ldg(xs1 + 64), __ldg(xs1 + 96));
     } else {
      v1[k] = make_uint4(0u, 0u, 0u, 0u);
     }
    }
   }
  }
#pragma unroll
  for (int k = 0; k < GB / 2; ++k)
   if (d[k]) {
    const uint4 src = odd ? v0[k] : v1[k];
    const uint4 shf = make_uint4(
      __shfl_xor_sync(~0u, src.x, 1),
      __shfl_xor_sync(~0u, src.y, 1),
      __shfl_xor_sync(~0u, src.z, 1),
      __shfl_xor_sync(~0u, src.w, 1));
    __stcs(d[k], odd ? shf : v0[k]);
    __stcs(d[k] + 8, odd ? v1[k] : shf);
   }
 }
}
}
}
