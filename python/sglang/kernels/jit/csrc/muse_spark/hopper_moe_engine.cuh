// Based on the muse_moe_w4a16 board engine of team LDD19 (Open Kernel Challenge 2026), parts adapted from
// Madhavan113/kerneloptimizer and keell0renz/muse-open-kernel-challenge (Apache License 2.0).
#pragma once

#include <sgl_kernel/tensor.h>

#ifndef MOE_ENGINE_FT_T
#define MOE_ENGINE_FT_T 64
#endif

namespace sglang {
using tvm::ffi::TensorView;
namespace muse_moe_engine {
SGL_DEVICE int warp_index(int t) { return __shfl_sync(0xffffffffu, t >> 5, 0); }
SGL_DEVICE float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
constexpr uint64_t L2_EVICT_FIRST = 0x12F0000000000000ull, L2_EVICT_LAST = 0x14F0000000000000ull;
constexpr int GATHER_BATCH = 8;
constexpr int B_HOLD_STAGES = 1;

constexpr int HD = 4096, ID = 4096;
constexpr int NLOC = 32;
constexpr int NW = 16, NT = NW * 32;
constexpr int NTL = NT + 64;
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
constexpr int SK_T = 8;
constexpr int FT_T = MOE_ENGINE_FT_T;
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr float TWO62 = 4.611686018427388e18f;
constexpr float PRE_NORM_EPS = 1e-5f;
SGL_DEVICE float marlin_out(float acc, float gsc) {
  return __bfloat162float(__float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(acc)) * gsc));
}
constexpr int WBLK = 4608, WBLK_CODES = 4096, WBLK_SC = 512, KBLOCKS = 64;
constexpr int NT_A = 2 * ID / 128, NT_B = HD / 128;
constexpr int UNIT_BYTES = 36864;
constexpr int CE_OFF = 0, XREADY_OFF = 32, XREADY_INTS = 160, DONEAS_OFF = XREADY_OFF + XREADY_INTS;
constexpr int DONEAS_INTS = (32 + EMAX / 32 + 8) * 16, GRID_OFF = DONEAS_OFF + DONEAS_INTS, FLAG_INTS = GRID_OFF + 4;
constexpr int GRID_STARTED = 0, GRID_NEXT_PAIR = 1, GRID_NEXT_CHUNK = 2, GRID_NEXT_B = 3;
constexpr int B_QUEUE = 8, B_DONE = -1, B_LEAVE = -2;
constexpr int FIX_FLOATS_PER_WG = 8 * 512;

struct Params {
  const float* gsA; const float* gsB;
  const __nv_bfloat16* normw;
  const __nv_bfloat16* pre_norm_w;
  const unsigned char* w13; const unsigned char* w2;
  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  const int* local_start;
  __nv_bfloat16* xA; __nv_bfloat16* xB;
  float* ybuf;
  float* fix; int* fixcnt;
  int* xready; int* doneAs; int* ce;
  int* grid_ctr;
  __nv_bfloat16* out;
  int M;
  uint32_t zero;
};

struct Smem {
  uint64_t bars[24];
  int wglast[4];
  int wcp[JMAX + 1];
  int wcpB[JMAX + 1];
  int jrow[JMAX + 1];
  uint32_t wtot;
  uint32_t wtotB;
  unsigned long long wpk[2];
  int wgr[2];
  int seq;
  int preissued;
  int preissuedB;
  int fpair;
  int rank;
  int gchunk;
  int bqn;
  int4 bq[B_QUEUE];
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX];
  int njF, njS;
  float nred[2][GATHER_BATCH][NW];
  signed char eid[EMAX];
  short ent[EMAX];
  short pos[EMAX];
};

SGL_DEVICE int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p) --q;
  else if ((q + 1) * G <= p) ++q;
  return q;
}
SGL_DEVICE uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
SGL_DEVICE uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
SGL_DEVICE void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(L2_EVICT_LAST) : "memory");
}
SGL_DEVICE void st_keep_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(L2_EVICT_LAST) : "memory");
}
extern __shared__ __align__(16) unsigned char smem_raw[];
SGL_DEVICE int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
SGL_DEVICE uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
SGL_DEVICE void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
SGL_DEVICE void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
SGL_DEVICE void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
SGL_DEVICE void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
SGL_DEVICE void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
SGL_DEVICE void wg_bar_sync(int wg) { asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory"); }
SGL_DEVICE void slot_proxy_fence() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
SGL_DEVICE uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
SGL_DEVICE void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
SGL_DEVICE void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
SGL_DEVICE void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }

SGL_DEVICE void dq3(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_l(q, q, 13) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q & 0x001B001Bu) * 0x1084u) & M;
}

SGL_DEVICE void wgs_dequant(const uint4& cw, const uint2& sc, int js, uint32_t k16c, uint32_t (&a)[4]) {
  const uint32_t q = js == 0 ? cw.x : js == 1 ? cw.y : js == 2 ? cw.z : cw.w;
  uint32_t r0, r1, r2, r3;
  dq3(q, r0, r1, r2, r3);
  const uint32_t sw = js < 2 ? sc.x : sc.y, sb = (uint32_t)(js & 1) * 2u;
  const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
  a[0] = bmul2l(r0, sgp); a[1] = bmul2h(r1, sgp);
  a[2] = bmul2l(r2, sgp); a[3] = bmul2h(r3, sgp);
}
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = warp_index(tid);
  const int E = p.M * 8;
  const int lo = __ldg(p.local_start);
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
  {
    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;
    int4 ev[LPT];
    const int E4 = E >> 2;
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
    }
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      if (i4 < E4) {
        const int v[4] = {ev[k].x - lo, ev[k].y - lo, ev[k].z - lo, ev[k].w - lo};
        const auto local_eid = [](int e) { return (signed char)((e >= 0 && e < NLOC) ? e : -1); };
        char4 c;
        c.x = local_eid(v[0]);
        c.y = local_eid(v[1]);
        c.z = local_eid(v[2]);
        c.w = local_eid(v[3]);
        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;
      }
    }
  }
  CTA_SYNC();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    const int lead = __ffs(peers) - 1;
    int old = 0;
    if (e >= 0 && lane == lead) { old = S.wc[warp][e]; S.wc[warp][e] = old + __popc(peers); }
    old = __shfl_sync(0xffffffffu, old, lead);
    if (e >= 0) S.pos[i] = (short)(old + __popc(peers & ((1u << lane) - 1u)));
  }
  CTA_SYNC();
  if (warp == 0) {
    int c[NW];
    int tot = 0;
    for (int w = 0; w < NW; ++w) { c[w] = (lane < NLOC) ? S.wc[w][lane] : 0; tot += c[w]; }
    int incl = tot;
    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
    int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
    int fi = nfj, si = nsj;
    for (int d = 1; d < 32; d <<= 1) {
      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) { fi += v1; si += v2; }
    }
    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
    int fj = fi - nfj, sj = nfTot + si - nsj;
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);
    }
    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
    {
      const int pr = ((tot + 7) >> 3) << 3;
      const int rf = nfj ? pr : 0, rs = nsj ? pr : 0;
      int incF = rf, incS = rs;
      for (int d = 1; d < 32; d <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, incF, d), b = __shfl_up_sync(0xffffffffu, incS, d);
        if (lane >= d) { incF += a; incS += b; }
      }
      const int TF = __shfl_sync(0xffffffffu, incF, 31), TS = __shfl_sync(0xffffffffu, incS, 31);
      for (int q = 0; q < nfj; ++q) S.jrow[fj + q] = incF - rf + q * FT_T;
      if (nsj) S.jrow[sj] = TF + incS - rs;
      if (lane == 0) S.jrow[nfTot + nsTot] = TF + TS;
    }
    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
    __syncwarp();
  }
  CTA_SYNC();
  for (int i = i0 + lane; i < i1; i += 32) {
    const int e = (int)S.eid[i];
    if (e >= 0) {
      const int q = S.wc[warp][e] + (int)S.pos[i];
      S.ent[q] = (short)i;
      S.pos[i] = (short)q;
    } else {
      S.pos[i] = -1;
    }
  }
  CTA_SYNC();
}
constexpr int WGS_NS = 3;
constexpr int WGS_NX = 3;
constexpr int WGS_NT = FT_T / 8;
constexpr int WGS_TILE_STG = 4 * WBLK;
constexpr int WGS_STG = 2 * WGS_TILE_STG;
constexpr int WGS_XS = WGS_NT * 4096;
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;
constexpr int WGS_SLOTS = 160;
constexpr int WGS_FIXW = WGS_NT * 512;
SGL_DEVICE float* wgs_fix(const Params& p, int pb) {
  return p.fix + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
SGL_DEVICE int* wgs_cnt(const Params& p, int pb) { return p.fixcnt + pb * WGS_SLOTS * 4; }
#if MOE_ENGINE_FT_T == 32
constexpr int WGS_CA[8] = {104, 126, 130, 158, 173, 185, 200, 207};
constexpr int WGS_CB[8] = {100, 118, 130, 135, 144, 156, 168, 180};
constexpr int WGS_CB2[8] = {100, 118, 130, 135, 144, 156, 168, 180};
#else
constexpr int WGS_CA[8] = {112, 132, 137, 156, 167, 180, 195, 203};
constexpr int WGS_CB[8] = {100, 113, 121, 130, 139, 166, 184, 211};
constexpr int WGS_CB2[8] = {100, 113, 126, 129, 140, 150, 163, 176};
#endif
constexpr int WGS_LARGE_BATCH_TOKENS = 192;
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB), WGS_PB2 = wgs_pack8(WGS_CB2);
SGL_DEVICE int wgs_cost(const Smem& S, int pb, int cnt) {
  return (int)((S.wpk[pb] >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
constexpr bool WGS_REORDER_A = MOE_ENGINE_FT_T == 64;
constexpr int WGS_GROUP_STEPS = 2;
constexpr int WGS_FLUSH_GROUP = 4;
template <int NTT> struct WGSMMA;
#define WGS_ACC4(C, i) C(d[i][0]), C(d[i][1]), C(d[i][2]), C(d[i][3])
#define WGS_ACC_1(C) WGS_ACC4(C, 0)
#define WGS_ACC_2(C) WGS_ACC_1(C), WGS_ACC4(C, 1)
#define WGS_ACC_3(C) WGS_ACC_2(C), WGS_ACC4(C, 2)
#define WGS_ACC_4(C) WGS_ACC_3(C), WGS_ACC4(C, 3)
#define WGS_ACC_5(C) WGS_ACC_4(C), WGS_ACC4(C, 4)
#define WGS_ACC_6(C) WGS_ACC_5(C), WGS_ACC4(C, 5)
#define WGS_ACC_7(C) WGS_ACC_6(C), WGS_ACC4(C, 6)
#define WGS_ACC_8(C) WGS_ACC_7(C), WGS_ACC4(C, 7)
#define WGS_D8 "%0, %1, %2, %3, %4, %5, %6, %7"
#define WGS_D12 WGS_D8 ", %8, %9, %10, %11"
#define WGS_D16 WGS_D12 ", %12, %13, %14, %15"
#define WGS_D20 WGS_D16 ", %16, %17, %18, %19"
#define WGS_D24 WGS_D20 ", %20, %21, %22, %23"
#define WGS_D28 WGS_D24 ", %24, %25, %26, %27"
#define WGS_D32 WGS_D28 ", %28, %29, %30, %31"
#define WGS_MMA_FN(NAME, NTT, N, D, AB, SCALE, C) \
  static SGL_DEVICE void NAME(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, \
      uint32_t a3, uint64_t desc) { \
    asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" D "}, " AB ", " SCALE ", 1, 1, 0;\n" \
        : WGS_ACC_##NTT(C) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); \
  }
#define WGS_DEFINE_MMA(NTT, N, D, AB) \
  template <> struct WGSMMA<NTT> { \
    WGS_MMA_FN(mma0, NTT, N, D, AB, "0", "=f") \
    WGS_MMA_FN(mma, NTT, N, D, AB, "1", "+f") \
  };
WGS_DEFINE_MMA(2, 16, WGS_D8, "{%8, %9, %10, %11}, %12")
WGS_DEFINE_MMA(3, 24, WGS_D12, "{%12, %13, %14, %15}, %16")
WGS_DEFINE_MMA(4, 32, WGS_D16, "{%16, %17, %18, %19}, %20")
WGS_DEFINE_MMA(5, 40, WGS_D20, "{%20, %21, %22, %23}, %24")
WGS_DEFINE_MMA(6, 48, WGS_D24, "{%24, %25, %26, %27}, %28")
WGS_DEFINE_MMA(7, 56, WGS_D28, "{%28, %29, %30, %31}, %32")
WGS_DEFINE_MMA(8, 64, WGS_D32, "{%32, %33, %34, %35}, %36")
SGL_DEVICE int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;
  return (WGS_REORDER_A && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ void wgs_ranges_warp(const Params& p, Smem& S);
__device__ int4 wgs_claim_b(const Params& p, const Smem& S);
__device__ void wgs_gather_warp(const Params& p, const Smem& S, int c);
SGL_DEVICE void wgs_publish_b(Smem& S, int i, int4 e) {
  volatile int* q = reinterpret_cast<volatile int*>(&S.bq[i & (B_QUEUE - 1)]);
  q[0] = e.x; q[1] = e.y; q[2] = e.z;
  __threadfence_block();
  *reinterpret_cast<volatile int*>(&S.bqn) = i + 1;
}
SGL_DEVICE int4 wgs_read_b(const Smem& S, int i) {
  while (*reinterpret_cast<const volatile int*>(&S.bqn) <= i) __nanosleep(20);
  __threadfence_block();
  const volatile int* q = reinterpret_cast<const volatile int*>(&S.bq[i & (B_QUEUE - 1)]);
  return make_int4(q[0], q[1], q[2], 0);
}
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0, nq = 0;
  uint32_t wph = 0;
  auto issue = [&](int pb, int gs, int i) {
    const int ubl = pb ? 4 : 5;
    const unsigned char* base = pb ? p.w2 : p.w13;
    const int ntiles = pb ? NT_B : NT_A;
    const int u = gs >> 4, st = gs & 15;
    const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
    if (n >= WGS_NS) mbar_wait(S.bars + BW_E + ws, wph ^ 1);
    if (pb == 1 && i >= WGS_NS - B_HOLD_STAGES && i < WGS_NS) {
      int bsp = 0;
      while (*reinterpret_cast<volatile int*>(&S.preissued) < 4 && bsp < 65536) { __nanosleep(20); ++bsp; }
    }
    uint64_t* bar = S.bars + BW_F + ws;
    const unsigned char* src = base + (((size_t)S.jE[j] * ntiles + 2 * ub) * KBLOCKS + 4 * st) * (size_t)WBLK;
    slot_proxy_fence();
    mbar_expect_tx(bar, WGS_STG);
    for (int t = 0; t < 2; ++t)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
          ::"r"(smem_u32(ring + ws * UNIT_BYTES + t * WGS_TILE_STG)), "l"(src + (size_t)t * KBLOCKS * WBLK),
          "r"(WGS_TILE_STG), "r"(smem_u32(bar)), "l"(L2_EVICT_FIRST) : "memory");
    if (pb == 0 && n == 0) { while (*reinterpret_cast<volatile int*>(&S.preissuedB) == 0) __nanosleep(20); }
    if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    ++n;
  };
  int4 cur = make_int4(B_LEAVE, 0, 0, 0);
  bool decided = false;
  auto try_join = [&](bool last_chance) {
    if (ld_acquire(p.grid_ctr + GRID_STARTED) == (int)gridDim.x) cur = wgs_claim_b(p, S);
    else if (!last_chance) return;
    wgs_publish_b(S, nq++, cur);
    decided = true;
  };
  {
    const int g0 = S.wgr[0], g1 = S.wgr[1], sp = wgs_split(0, g0, g1);
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs) {
      if (gs == g1) gs = g0;
      if (i == WGS_NS) try_join(false);
      issue(0, gs, i);
    }
  }
  if (!decided) try_join(true);
#pragma unroll 1
  for (int i = 0; cur.x >= 0;) {
#pragma unroll 1
    for (int gs = cur.y; gs < cur.z; ++gs, ++i) issue(1, gs, i);
    cur = wgs_claim_b(p, S);
    wgs_publish_b(S, nq++, cur);
  }
}
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  const int lane = threadIdx.x & 31;
  int chunk = 0;
  if (threadIdx.x == NT + 32) chunk = atomicAdd(p.grid_ctr + GRID_NEXT_CHUNK, 1);
  if (lane == 0) {
    const bool large = p.M > WGS_LARGE_BATCH_TOKENS;
    S.wpk[0] = WGS_PA;
    S.wpk[1] = large ? WGS_PB2 : WGS_PB;
  }
  __syncwarp();
  wgs_ranges_warp(p, S);
  __syncwarp();
  WS_JOIN();
#pragma unroll 1
  for (;;) {
    chunk = __shfl_sync(0xffffffffu, chunk, 0);
    if (chunk >= (int)gridDim.x) break;
    wgs_gather_warp(p, S, chunk);
    if (lane == 0) chunk = atomicAdd(p.grid_ctr + GRID_NEXT_CHUNK, 1);
  }
  if (lane != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
  int curj = -1, npad = 8;
  const __nv_bfloat16* jb = p.xA;
  auto issue = [&](int pb, int gs) {
    const int u = gs >> 4, st = gs & 15;
    const int j = u >> (pb ? 4 : 5);
    if (n >= WGS_NX) mbar_wait(S.bars + BX_E + xs, xph ^ 1);
    if (j != curj) {
      curj = j;
      npad = ((S.jC[j] + 7) >> 3) << 3;
      jb = (pb ? p.xB : p.xA) + (size_t)S.jrow[j] * HD;
      if (!pb) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }
    }
    if (pb) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }
    uint64_t* bar = S.bars + BX_F + xs;
    slot_proxy_fence();
    const uint32_t bytes = (uint32_t)npad * 512u;
    mbar_expect_tx(bar, bytes);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
        ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
    if (n == 0) *reinterpret_cast<volatile int*>(&S.preissuedB) = 1;
    if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    ++n;
  };
  {
    const int g0 = S.wgr[0], g1 = S.wgr[1], sp = wgs_split(0, g0, g1);
    if (g1 == g0) *reinterpret_cast<volatile int*>(&S.preissuedB) = 1;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs) {
      if (gs == g1) gs = g0;
      issue(0, gs);
    }
  }
  curj = -1;
#pragma unroll 1
  for (int q = 0;; ++q) {
    const int4 r = wgs_read_b(S, q);
    if (r.x < 0) break;
#pragma unroll 1
    for (int gs = r.y; gs < r.z; ++gs) issue(1, gs);
  }
}
SGL_DEVICE int gath_job(const Smem& S, int nj, int q) {
  int lo = 0, hi = nj;
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (S.jrow[mid] <= q) lo = mid; else hi = mid; }
  return lo;
}
SGL_DEVICE void gath_rows(const Smem& S, int nj, int c, int& q0, int& q1) {
  const int R = S.jrow[nj];
  const float rG = __fdividef(1.f, (float)gridDim.x);
  q0 = muldiv_g(R, c, gridDim.x, rG);
  q1 = muldiv_g(R, c + 1, gridDim.x, rG);
}
SGL_DEVICE void gath_count(const Params& p, const Smem& S, int nj, int q0, int q1) {
  int jj = q0 < S.jrow[nj] ? gath_job(S, nj, q0) : 0;
  for (int q = q0; q < q1;) {
    while (S.jrow[jj + 1] <= q) ++jj;
    const int e = min(q1, S.jrow[jj + 1]);
    red_release_add(p.xready + jj, e - q);
    q = e;
  }
}
SGL_DEVICE float gath_ss8(const uint4& v) {
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
  float s = 0.f;
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(h[i]);
    s += f.x * f.x + f.y * f.y;
  }
  return s;
}
SGL_DEVICE float gath_rr(float tot) { return rsqrtf(tot * (1.f / HD) + PRE_NORM_EPS); }
SGL_DEVICE void gath_g1p(const Params& p, int t, float* g1p) {
  const uint4 gw = __ldg(reinterpret_cast<const uint4*>(p.pre_norm_w) + t);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&gw);
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(h[i]);
    g1p[2 * i] = 1.f + f.x;
    g1p[2 * i + 1] = 1.f + f.y;
  }
}
SGL_DEVICE void gath_norm8(uint4& v, float rr, const float* g1p) {
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&v);
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(h[i]);
    h[i] = __floats2bfloat162_rn(f.x * rr * g1p[2 * i], f.y * rr * g1p[2 * i + 1]);
  }
}
__device__ void wgs_gather(const Params& p, Smem& S, int c) {
  const int tid = threadIdx.x, nj = S.njF + S.njS;
  const int R = S.jrow[nj];
  int q0, q1;
  gath_rows(S, nj, c, q0, q1);
  int j = q0 < R ? gath_job(S, nj, q0) : 0;
  constexpr int GB = GATHER_BATCH;
  const int lane = tid & 31, warp = warp_index(tid);
  float g1p[8];
  gath_g1p(p, tid, g1p);
  int nb = 0;
  for (int qb = q0; qb < q1; qb += GB, nb ^= 1) {
    uint4 v[GB];
    uint4* d[GB];
    for (int k = 0; k < GB; ++k) {
      const int q = qb + k;
      d[k] = nullptr;
      if (q < q1) {
        while (S.jrow[j + 1] <= q) ++j;
        const int r = q - S.jrow[j], cnt = S.jC[j];
        if (r < cnt) {
          const int ntt = (cnt + 7) >> 3;
          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
          v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD) + tid);
        }
      }
    }
    float ps[GB];
    for (int k = 0; k < GB; ++k) {
      ps[k] = d[k] ? gath_ss8(v[k]) : 0.f;
      for (int o = 16; o > 0; o >>= 1) ps[k] += __shfl_xor_sync(0xffffffffu, ps[k], o);
    }
    if (lane == 0) {
      for (int k = 0; k < GB; ++k) S.nred[nb][k][warp] = ps[k];
    }
    CTA_SYNC();
    for (int k = 0; k < GB; ++k)
      if (d[k]) {
        float tot = 0.f;
        for (int w = 0; w < NW; ++w) tot += S.nred[nb][k][w];
        gath_norm8(v[k], gath_rr(tot), g1p);
        *d[k] = v[k];
      }
  }
  CTA_SYNC();
  if (tid == 0) gath_count(p, S, nj, q0, q1);
}
__device__ __noinline__ void wgs_gather_warp(const Params& p, const Smem& S, int c) {
  const int lane = threadIdx.x & 31, nj = S.njF + S.njS;
  int q0, q1;
  gath_rows(S, nj, c, q0, q1);
  int j = q0 < S.jrow[nj] ? gath_job(S, nj, q0) : 0;
#pragma unroll 1
  for (int q = q0; q < q1; ++q) {
    while (S.jrow[j + 1] <= q) ++j;
    const int r = q - S.jrow[j], cnt = S.jC[j];
    if (r >= cnt) continue;
    const int ntt = (cnt + 7) >> 3;
    const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD);
    uint4* dst = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD);
    float tot = 0.f;
#pragma unroll 1
    for (int w = 0; w < NW; ++w) {
      float s = gath_ss8(__ldg(src + w * 32 + lane));
      for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      tot += s;
    }
    const float rr = gath_rr(tot);
#pragma unroll 1
    for (int w = 0; w < NW; ++w) {
      uint4 v = __ldg(src + w * 32 + lane);
      float g1p[8];
      gath_g1p(p, w * 32 + lane, g1p);
      gath_norm8(v, rr, g1p);
      dst[((w * ntt + (r >> 3)) * 32 + lane) * 8 + (r & 7)] = v;
    }
  }
  __syncwarp();
  if (lane == 0) {
    __threadfence();
    gath_count(p, S, nj, q0, q1);
  }
  __syncwarp();
}
struct WgsPend { int kind, u, slot, nst; };
template <bool PB>
SGL_DEVICE void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4,
    bool pre = false, float c0 = 0.f, float c1 = 0.f) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  if (!PB) {
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
    const float gsc = pre ? c0 : p.gsA[e] * TWO62;
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float gt = marlin_out(d4[h], gsc), up = marlin_out(d4[2 + h], gsc);
        const float v = gt / (1.0f + expf(-gt)) * up;
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
            __float2bfloat16(v));
      }
    }
  } else {
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = p.gsB[e] * TWO62;
    float w0 = c0, w1 = c1;
    if (!pre) {
      w0 = 1.f + __bfloat162float(__ldg(p.normw + n0)); w1 = 1.f + __bfloat162float(__ldg(p.normw + n0 + 8));
    }
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), marlin_out(d4[h], gsc) * w0);
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), marlin_out(d4[2 + h], gsc) * w1);
      }
    }
  }
}
template <bool PB>
SGL_DEVICE void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
  if (pd.kind == 0) return;
  const int tid = threadIdx.x, warp = warp_index(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
  wg_bar_sync(wg);
  if (pd.kind == 4) {
    if (wt == 0) red_release_add(p.ce + pd.slot, 1);
    pd.kind = 0;
    return;
  }
  if (pd.kind == 1) {
    if (wt == 0) red_release_add(p.doneAs + j * 16 + (ub >> 1), 1);
    pd.kind = 0;
    return;
  }
  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  if (wt == 0) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");
    S.wglast[wg] = old + pd.nst == 16;
  }
  wg_bar_sync(wg);
  const bool last = S.wglast[wg];
  pd.kind = 0;
  if (!last) return;
  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
    float4 v[2];
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) {
        *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
        wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
      }
  }
  if (wt == 0) *fc = 0;
  wg_bar_sync(wg);
  if (wt == 0) red_release_add(PB ? p.ce + S.jE[j] : p.doneAs + j * 16 + (ub >> 1), 1);
}
template <bool PB, int NTT>
SGL_DEVICE void wgs_seg_out(const Params& p, const Smem& S, int u, int s0, int s1, int slot, int wg,
    int wp, int wt, const float (&d)[WGS_NT][4], WgsPend& pd, bool pre = false, float c0 = 0.f, float c1 = 0.f) {
  constexpr int UBL = PB ? 4 : 5;
  if (slot >= 0) {
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
          "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
    pd = WgsPend{2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt], pre, c0, c1);
  if (!PB) pd = WgsPend{1, u, -1, 0};
  else pd = WgsPend{4, u, S.jE[j], 0};
}
template <bool PB, int NTT>
SGL_DEVICE void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
    int& seq, WgsPend& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = warp_index(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = 16u + p.zero;
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];
  constexpr int GS = WGS_GROUP_STEPS;
  uint32_t af[2][GS][4];
  int prev = -1;
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + (wg >> 1) * WGS_TILE_STG + (wg & 1) * (WBLK_CODES / 2);
  const unsigned char* ps0 = ring + (wg >> 1) * WGS_TILE_STG + WBLK_CODES + (wg & 1) * (WBLK_SC / 2);
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    mbar_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u);
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
    const unsigned char* psc = ps0 + ws * UNIT_BYTES;
    mbar_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u);
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
    uint2 scn = *reinterpret_cast<const uint2*>(psc + (wp * 8 + g) * 8);
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      const uint2 scg = scn;
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (lg + 1) * WBLK + (wp * 32 + lane) * 16);
        scn = *reinterpret_cast<const uint2*>(psc + (lg + 1) * WBLK + (wp * 8 + g) * 8);
      } else if (lane == 0) {
        mbar_arrive1(S.bars + BW_E + ws);
      }
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = lg * (4 / GS) + h;
        for (int jj = 0; jj < GS; ++jj) {
          wgs_dequant(cwg, scg, h * GS + jj, k16c, af[ci & 1][jj]);
        }
        wg_fence();
        for (int jj = 0; jj < GS; ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          else
            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
                xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
        }
        wg_commit();
        wg_wait<1>();
        if (ci == 0) {
          if (prev >= 0) {
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
            prev = -1;
          }
        }
        if (FIRST && ci == WGS_FLUSH_GROUP && pd.kind) wgs_flush<PB>(p, S, pd);
      }
    }
    prev = xs;
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  float epc0 = 0.f, epc1 = 0.f;
  if (slot < 0) {
    const int ej = u >> UBL, ee = S.jE[ej];
    if (!PB) {
      epc0 = p.gsA[ee] * TWO62;
    } else {
      const int en0 = ((u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp) * 16 + g;
      epc0 = 1.f + __bfloat162float(__ldg(p.normw + en0)); epc1 = 1.f + __bfloat162float(__ldg(p.normw + en0 + 8));
    }
  }
  wg_wait<0>();
  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
  wgs_seg_out<PB, NTT>(p, S, u, s0, s1, slot, wg, wp, wt, d, pd, true, epc0, epc1);
}
SGL_DEVICE void mma_sync_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
SGL_DEVICE void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
constexpr int WGS_XNT_BYTES = 32 * 128;
template <bool PB, int NTT>
SGL_DEVICE void wgs_seg_sync(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1,
    int slot, int& seq, WgsPend& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = warp_index(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = 16u + p.zero;
  const uint32_t xl = smem_u32(ring + WGS_NS * UNIT_BYTES) + (uint32_t)((lane >> 3) * 128 + (lane & 7) * 16);
  float d[WGS_NT][4];
  for (int nt = 0; nt < NTT; ++nt) d[nt][0] = d[nt][1] = d[nt][2] = d[nt][3] = 0.f;
  const unsigned char* pc0 = ring + (wg >> 1) * WGS_TILE_STG + (wg & 1) * (WBLK_CODES / 2);
  const unsigned char* ps0 = ring + (wg >> 1) * WGS_TILE_STG + WBLK_CODES + (wg & 1) * (WBLK_SC / 2);
#pragma unroll 1
  for (int st = s0; st < s1; ++st) {
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    mbar_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u);
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
    const unsigned char* psc = ps0 + ws * UNIT_BYTES;
    mbar_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u);
    const uint32_t xa = xl + (uint32_t)(xs * WGS_XS);
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
    uint2 scn = *reinterpret_cast<const uint2*>(psc + (wp * 8 + g) * 8);
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      const uint2 scg = scn;
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (lg + 1) * WBLK + (wp * 32 + lane) * 16);
        scn = *reinterpret_cast<const uint2*>(psc + (lg + 1) * WBLK + (wp * 8 + g) * 8);
      } else if (lane == 0) {
        mbar_arrive1(S.bars + BW_E + ws);
      }
      for (int h = 0; h < 2; ++h) {
        uint32_t b[NTT][4];
        for (int nt = 0; nt < NTT; ++nt)
          ldsm_x4(xa + (uint32_t)(nt * WGS_XNT_BYTES + (lg * 4 + h * 2) * 256), b[nt][0], b[nt][1], b[nt][2], b[nt][3]);
        for (int jj = 0; jj < 2; ++jj) {
          uint32_t a[4];
          wgs_dequant(cwg, scg, h * 2 + jj, k16c, a);
          for (int nt = 0; nt < NTT; ++nt)
            mma_sync_bf16(d[nt], a[0], a[1], a[2], a[3], b[nt][2 * jj], b[nt][2 * jj + 1]);
        }
      }
      if (lg == 1 && st == s0 && pd.kind) wgs_flush<PB>(p, S, pd);
    }
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.bars + BX_E + xs);
    ++seq;
  }
  wgs_seg_out<PB, NTT>(p, S, u, s0, s1, slot, wg, wp, wt, d, pd);
}
template <bool PB>
SGL_DEVICE bool wgs_phase(const Params& p, Smem& S, unsigned char* ring, int& seq) {
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
  bool joined = true;
#pragma unroll 1
  for (int piece = 0, k = 0, gs = 0, ge = 0;;) {
    if (gs >= ge) {
      if (!PB) {
        const int a0 = S.wgr[0], a1 = S.wgr[1], sp = wgs_split(0, a0, a1);
        if (piece == 0) { gs = sp; ge = a1; }
        else if (piece == 1 && sp > a0) { gs = a0; ge = sp; }
        else break;
        k = S.rank;
      } else {
        const int4 r = wgs_read_b(S, piece);
        if (r.x < 0) { joined = r.x == B_DONE; break; }
        k = r.x; gs = r.y; ge = r.z;
      }
      ++piece;
      continue;
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? k : wgs_cta_of(S, PB, u << 4, gridDim.x));
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
#define WGS_SEG(NTT) wgs_seg<PB, NTT>(p, S, ring, u, s0, s1, slot, seq, pd)
    switch (ntt) {
      case 1: wgs_seg_sync<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 2: WGS_SEG(2); break;
      case 3: WGS_SEG(3); break;
#if MOE_ENGINE_FT_T == 64
      case 4: WGS_SEG(4); break;
      case 5: WGS_SEG(5); break;
      case 6: WGS_SEG(6); break;
      case 7: WGS_SEG(7); break;
      default: WGS_SEG(8); break;
#else
      default: WGS_SEG(4); break;
#endif
    }
    gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);
  return joined;
}
SGL_DEVICE int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  if (nj == 0) return 0;
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)wgs_cost(S, pb, S.jC[lo]);
  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
SGL_DEVICE int wgs_bound(const Smem& S, int nj, int pb, int c, int G) {
  return c == G ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, (pb ? S.wtotB : S.wtot) * (uint32_t)c / (uint32_t)G);
}
SGL_DEVICE void wgs_ranges_warp(const Params& p, Smem& S) {
  const int lane = threadIdx.x & 31, nj = S.njF + S.njS;
  uint32_t carA = 0, carB = 0;
  for (int j0 = 0; j0 < nj; j0 += 32) {
    const int j = j0 + lane;
    const int c = j < nj ? S.jC[j] : 0;
    const uint32_t a = j < nj ? (uint32_t)wgs_cost(S, 0, c) << 9 : 0u, b = j < nj ? (uint32_t)wgs_cost(S, 1, c) << 8 : 0u;
    uint32_t ia = a, ib = b;
    for (int d = 1; d < 32; d <<= 1) {
      const uint32_t ta = __shfl_up_sync(0xffffffffu, ia, d), tb = __shfl_up_sync(0xffffffffu, ib, d);
      if (lane >= d) { ia += ta; ib += tb; }
    }
    if (j < nj) { S.wcp[j] = (int)(carA + ia - a); S.wcpB[j] = (int)(carB + ib - b); }
    carA += __shfl_sync(0xffffffffu, ia, 31);
    carB += __shfl_sync(0xffffffffu, ib, 31);
  }
  if (lane == 0) {
    S.wcp[nj] = (int)carA; S.wcpB[nj] = (int)carB;
    S.wtot = carA; S.wtotB = carB;
  }
  __syncwarp();
  if (lane < 2) S.wgr[lane] = wgs_bound(S, nj, 0, S.rank + lane, gridDim.x);
  __syncwarp();
}
__device__ __noinline__ int4 wgs_claim_b(const Params& p, const Smem& S) {
  const int nj = S.njF + S.njS, G = gridDim.x;
  for (;;) {
    const int k = atomicAdd(p.grid_ctr + GRID_NEXT_B, 1);
    if (k >= G) return make_int4(B_DONE, 0, 0, 0);
    const int g0 = wgs_bound(S, nj, 1, k, G), g1 = wgs_bound(S, nj, 1, k + 1, G);
    if (g1 > g0) return make_int4(k, g0, g1, 0);
  }
}
SGL_DEVICE int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(S, pb, S.jC[j]);
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}
__global__ void __launch_bounds__(NTL, 1) moe_engine_kernel(const __grid_constant__ Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = threadIdx.x;
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (tid >= NT) {
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  int rank = 0, chunk = 0;
  if (tid == 0) {
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    S.preissued = 0;
    S.seq = 0;
    S.preissuedB = 0;
    S.bqn = 0;
    rank = atomicAdd(p.grid_ctr + GRID_STARTED, 1);
    chunk = atomicAdd(p.grid_ctr + GRID_NEXT_CHUNK, 1);
  }
  route(p, S);
  if (tid == 0) { S.rank = rank; S.gchunk = chunk; }
  CTA_SYNC();
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");
  if (S.gchunk < (int)gridDim.x) wgs_gather(p, S, S.gchunk);
  WS_JOIN();
  bool joined;
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0;
    wgs_phase<false>(p, S, ring, seq);
    if ((threadIdx.x & 127) == 0) atomicAdd(&S.preissued, 1);
    joined = wgs_phase<true>(p, S, ring, seq);
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  if (joined) {
    constexpr int FBR = 4;
    constexpr int FIN_TOKENS = 1;
    float* red = reinterpret_cast<float*>(xbuf);
    int* lst = reinterpret_cast<int*>(red + 16 * NW);
    float* lsw = red + 16 * NW + 32;
    const int lane = tid & 31, warp = warp_index(tid);
    for (;;) {
      if (tid == 0) S.fpair = atomicAdd(p.grid_ctr + GRID_NEXT_PAIR, 1);
      CTA_SYNC();
      const int tk = FIN_TOKENS * S.fpair;
      if (tk >= p.M) break;
      if (tid < 32) {
        const int t = tk + (lane >> 3);
        int q = -1;
        if (lane < 8 * FIN_TOKENS && t < p.M) q = S.pos[t * 8 + (lane & 7)];
        const unsigned bal = __ballot_sync(0xffffffffu, q >= 0);
        if (q >= 0) {
          const int r = __popc(bal & ((1u << lane) - 1u));
          const float wv = __ldg(p.topk_w + t * 8 + (lane & 7));
          lst[r] = (q << 4) | lane;
          const int e = S.eid[t * 8 + (lane & 7)], tot = S.cnt[e];
          const int target = 64 * (tot > SK_T ? (tot + FT_T - 1) / FT_T : 1);
          const int* cp = p.ce + e;
          while (ld_acquire(cp) < target) {
          }
          lsw[r] = wv;
        }
        if (lane == 0) lst[16] = __popc(bal);
      }
      CTA_SYNC();
      const int n = lst[16];
      auto sum_sq8 = [](const float4& a, const float4& b) {
        return a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
      };
      const auto ysrc = [&](int k) {
        return reinterpret_cast<const float4*>(p.ybuf + (size_t)(lst[k] >> 4) * HD) + tid * 2;
      };
      float4 ya[FBR], yb[FBR];
      float ps[FBR];
      for (int k = 0; k < FBR; ++k) {
        ps[k] = 0.f;
        ya[k] = make_float4(0.f, 0.f, 0.f, 0.f);
        yb[k] = ya[k];
        if (k < n) {
          const float4* src = ysrc(k);
          ya[k] = __ldcg(src); yb[k] = __ldcg(src + 1);
        }
      }
      for (int k = FBR; k < n; ++k) {
        const float4* src = ysrc(k);
        const float4 a = __ldcg(src), b = __ldcg(src + 1);
        const float v = warp_sum(sum_sq8(a, b));
        if (lane == 0) red[k * NW + warp] = v;
      }
      for (int k = 0; k < FBR; ++k)
        if (k < n) ps[k] = warp_sum(sum_sq8(ya[k], yb[k]));
      if (lane == 0) {
        for (int k = 0; k < FBR; ++k) if (k < n) red[k * NW + warp] = ps[k];
      }
      CTA_SYNC();
      float acc0[8], acc1[8];
      for (int i = 0; i < 8; ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }
      auto add_route = [](float (&acc)[8], const float4& a, const float4& b, float rs, float sw) {
        acc[0] += a.x * rs * sw; acc[1] += a.y * rs * sw; acc[2] += a.z * rs * sw; acc[3] += a.w * rs * sw;
        acc[4] += b.x * rs * sw; acc[5] += b.y * rs * sw; acc[6] += b.z * rs * sw; acc[7] += b.w * rs * sw;
      };
      const auto route_rs = [&](int k) {
        float tsum = 0.f;
        for (int w = 0; w < NW; ++w) tsum += red[k * NW + w];
        return rsqrtf(tsum * (1.f / HD) + 1e-8f);
      };
      for (int k = 0; k < FBR; ++k)
        if (k < n) {
          const float rs = route_rs(k), sw = lsw[k];
          const float4 a = ya[k], b = yb[k];
          if ((lst[k] & 8) == 0) add_route(acc0, a, b, rs, sw);
          else add_route(acc1, a, b, rs, sw);
        }
      for (int k = FBR; k < n; ++k) {
        const float rs = route_rs(k), sw = lsw[k];
        const float4* src = ysrc(k);
        const float4 a = __ldcg(src), b = __ldcg(src + 1);
        if ((lst[k] & 8) == 0) add_route(acc0, a, b, rs, sw);
        else add_route(acc1, a, b, rs, sw);
      }
      for (int h = 0; h < FIN_TOKENS; ++h) {
        const int t = tk + h;
        if (t < p.M) {
          uint4 o;
          uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
          for (int i = 0; i < 4; ++i) {
            __nv_bfloat162 v = h ? __floats2bfloat162_rn(acc1[2 * i], acc1[2 * i + 1])
                : __floats2bfloat162_rn(acc0[2 * i], acc0[2 * i + 1]);
            ow[i] = *reinterpret_cast<uint32_t*>(&v);
          }
          *reinterpret_cast<uint4*>(p.out + (size_t)t * HD + tid * 8) = o;
        }
      }
    }
  }
}

inline size_t engine_smem_bytes() {
  return ((sizeof(Smem) + 127) / 128) * 128 + (size_t)WGS_NS * UNIT_BYTES + (size_t)WGS_NX * WGS_XS;
}

inline int64_t engine_xrows(int64_t M) { return 8 * M + 8 * (32 + 8 * M / FT_T + 8); }

template <typename T>
inline T* ptr(const TensorView& t) {
  return static_cast<T*>(t.data_ptr());
}

}

inline void hopper_moe_engine(TensorView x, TensorView ids, TensorView tw, TensorView local_start, TensorView w13,
    TensorView w2, TensorView gs13, TensorView gs2, TensorView pre_w, TensorView post_w, TensorView flags,
    TensorView ybuf, TensorView xbuf, TensorView fix, TensorView fixcnt, TensorView out, int64_t grid,
    int64_t flags_zeroed) {
  using namespace muse_moe_engine;
  const int64_t M = x.size(0);
  CHECK_HOST(M >= 1 && M <= MMAX) << "hopper_moe_engine: " << M << " tokens (1.." << MMAX << ")";
  CHECK_HOST(x.size(1) == HD && x.stride(0) == HD && x.stride(1) == 1) << "hopper_moe_engine: x must be [M, 4096] contiguous";
  CHECK_HOST(ids.size(0) == M && ids.size(1) == 8 && ids.stride(0) == 8 && ids.stride(1) == 1) << "hopper_moe_engine: ids";
  CHECK_HOST((reinterpret_cast<uintptr_t>(ids.data_ptr()) & 15) == 0) << "hopper_moe_engine: ids must be 16-byte aligned";
  CHECK_HOST(tw.size(0) == M && tw.size(1) == 8 && tw.stride(0) == 8 && tw.stride(1) == 1) << "hopper_moe_engine: weights";
  CHECK_HOST(w13.numel() == (int64_t)NLOC * NT_A * KBLOCKS * WBLK && w2.numel() == (int64_t)NLOC * NT_B * KBLOCKS * WBLK)
      << "hopper_moe_engine: expert layout";
  CHECK_HOST(gs13.numel() == NLOC && gs2.numel() == NLOC && pre_w.numel() == HD && post_w.numel() == HD)
      << "hopper_moe_engine: scales / norm weights";
  CHECK_HOST(flags.numel() >= FLAG_INTS && ybuf.numel() >= 8 * M * HD && xbuf.numel() >= 2 * engine_xrows(M) * HD)
      << "hopper_moe_engine: scratch sizes";
  CHECK_HOST(fix.numel() >= (int64_t)2 * WGS_SLOTS * 4 * FIX_FLOATS_PER_WG && fixcnt.numel() >= 2 * WGS_SLOTS * 4)
      << "hopper_moe_engine: stream-K buffers";
  CHECK_HOST(out.size(0) == M && out.size(1) == HD && out.stride(0) == HD) << "hopper_moe_engine: out";
  CHECK_HOST(grid >= 1 && grid < WGS_SLOTS) << "hopper_moe_engine: grid " << grid;
  Params p;
  p.gsA = ptr<const float>(gs13); p.gsB = ptr<const float>(gs2);
  p.normw = ptr<const __nv_bfloat16>(post_w); p.pre_norm_w = ptr<const __nv_bfloat16>(pre_w);
  p.w13 = ptr<const unsigned char>(w13); p.w2 = ptr<const unsigned char>(w2);
  p.x = ptr<const __nv_bfloat16>(x); p.topk_ids = ptr<const int>(ids); p.topk_w = ptr<const float>(tw);
  p.local_start = ptr<const int>(local_start);
  p.xA = ptr<__nv_bfloat16>(xbuf);
  p.xB = p.xA + (size_t)engine_xrows(M) * HD;
  p.ybuf = ptr<float>(ybuf);
  p.fix = ptr<float>(fix); p.fixcnt = ptr<int>(fixcnt);
  int* fl = ptr<int>(flags);
  p.ce = fl + CE_OFF; p.xready = fl + XREADY_OFF; p.doneAs = fl + DONEAS_OFF; p.grid_ctr = fl + GRID_OFF;
  p.out = ptr<__nv_bfloat16>(out);
  p.M = static_cast<int>(M);
  p.zero = 0;
  const auto stream = host::LaunchKernel::resolve_device(x.device());
  if (!flags_zeroed) {
    CHECK_CUDA(cudaMemsetAsync(fl, 0, sizeof(int) * FLAG_INTS, stream)) << "hopper_moe_engine: flags";
  }
  const size_t smem = engine_smem_bytes();
  CHECK_CUDA(cudaFuncSetAttribute(moe_engine_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem))
      << "hopper_moe_engine: smem attribute";
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(static_cast<unsigned>(grid));
  cfg.blockDim = dim3(NTL);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  CHECK_CUDA(cudaLaunchKernelEx(&cfg, moe_engine_kernel, p)) << "hopper_moe_engine launch";
}

inline void hopper_moe_engine_zero_flags(TensorView flags) {
  using namespace muse_moe_engine;
  CHECK_HOST(flags.numel() >= FLAG_INTS) << "hopper_moe_engine_zero_flags: flags size";
  const auto stream = host::LaunchKernel::resolve_device(flags.device());
  CHECK_CUDA(cudaMemsetAsync(ptr<int>(flags), 0, sizeof(int) * FLAG_INTS, stream)) << "hopper_moe_engine: flags";
}

}
