// Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
//
// Routed experts of one Muse Spark layer at decode sizes (1 to 256 tokens per call) on Hopper, from the weights that
// muse_spark_grouped_moe.cu packs: NVFP4 codes and E4M3 block scales in 9,216-byte stages, one copy for every size.
//
// Provenance. The WGS expert kernel of the Open Kernel Challenge's decode-layer problem as team maxgrev shipped it
// (builds "main" and, with DM_B4, "b4", which here serves 1-32 tokens).
// That source is a copy, with changes, of kernels/muse_decode_layer.py from
// https://github.com/alygg77/okc-muse-spark-kernels (commit 6cae49a), Apache License 2.0; its notices are retained:
//   Submitted by alygg77 under the Apache License 2.0 with this notice retained.
//   Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache
//   License 2.0.
//   Changed by team maxgrev (moe-wgs): WGS expert kernel: natural phase A order, designated finisher in both phases
//   that keeps its partial in registers, joined stage barrier and one-read final pass. The last two follow
//   rohanarun/Auto-research-agent@51e240a (MIT License, Copyright (c) 2026 Rohan Arun).
//   Warp-parallel stage ranges, BF16 y and weight-ring pacing after keell0renz/muse-open-kernel-challenge
//   (Apache License 2.0). The column-split final pass with fixed-order sums of squares (DM_B4) is bet4_claude's.
//   Changed by team maxgrev (DMOE2s, Nov 16): barrier and flag inits by the release warp, off the compute warps' path; the x gather takes rows
//   two at a time. Same sums.
// Modified by team maxgrev (Muse Spark Open Kernel Challenge, Nov 2026): the kernel reads Patch A's stages (F1 code bits;
// gate/up in Patch A's K order with a block scale per lane quad and piece; down in natural order with a scale per 16-K step)
// and rounds where stock SGLang's Marlin path rounds.
//
// Rounding, step by step as stock: each GEMM's dot product is rounded to BF16 and then multiplied in BF16 by the
// expert's global scale, itself rounded to BF16 at load (Marlin's output step); SiLU(gate) * up is formed in FP32 with
// a fast divide and exp and rounded once (SGLang's act_and_mul with --use_fast_math); the post-expert norm and the
// weighted top-8 sum run in FP32 in slot order and round once (SGLang's Triton finalize). Only the order of the FP32
// sums inside each GEMM differs from stock.
// Modified by team maxgrev, Nov 19 (part D3Y): DM_REP=1 runs REPRT's copies in verify steps.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>
#ifndef DM_B4
#define DM_B4 0
#endif
namespace dmoe {
constexpr int HD = 4096;
constexpr int PA_STAGE = 9216;
constexpr float POST_EPS = 1e-8f;
constexpr int SK_T = 8;
constexpr int FT_T = 64;
constexpr int L_JMAX = 72, L_EMAX = 2048, L_XROWS = L_EMAX + 8 * L_JMAX, L_SLOTS = 160, L_FIXW = 4096;
constexpr int NW = 16, NT = NW * 32;
constexpr int NTL = NT + 96;
constexpr int MMAX = 256;
constexpr int EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr int UNIT_BYTES = 36864;
constexpr int WGS_NS = 3;
constexpr int WGS_NX = 3;
constexpr int WGS_NT = FT_T / 8;
constexpr int WGS_XS = WGS_NT * 4096;
constexpr int BW_F = 0, BW_E = WGS_NS, BX_E = 2 * WGS_NS;
constexpr int BFP = BX_E + WGS_NX;
constexpr int NBARS = BFP + 2;
constexpr int WGS_SLOTS = L_SLOTS;
constexpr int WGS_FIXW = WGS_NT * 512;
struct Params {
  const unsigned char* w1;
  const unsigned char* w2;
  const float* gs1;          // per expert: gate/up global scale, rounded to BF16 as Marlin keeps it
  const float* gs2;
  const float* gain;
  const __nv_bfloat16* x;
  const float* normw;
  const int* topk_ids;
  const float* topk_w;
  const int* keep;           // patch NARB: rows kept a request of 8 (null: all)
  int M, lo, nloc;
  int* ctr;
  int* xready;
  int* doneAs;
  int* fcnt;
  float* fix;
  __nv_bfloat16* xA;
  __nv_bfloat16* xB;
  __nv_bfloat16* ybuf;       // expert outputs [EMAX][HD], BF16 as Marlin writes them
  float* sspart;
  __nv_bfloat16* out;
#if DM_REP
  const int* tab;
  const int64_t* w1r;
  const int64_t* w2r;
#endif
};
struct Smem {
  uint64_t bars[NBARS];
  int wcp[JMAX + 1];
  int wcpB[JMAX + 1];
  int jrow[JMAX + 1];
  int wst[2];
  uint32_t wtot, wtotB;
  int wgr[4];
  unsigned rdone[4];
  int wfp[2];
  int frank;
  int gen;
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX];
  float jgs[JMAX][2];
  int njF, njS;
  float nred[8][NW];
  signed char eid[EMAX];
  short ent[EMAX];
  short pos[EMAX];
#if DM_REP
  unsigned am[8];
  signed char xm[32], rm[256];
  int tb[164];
#endif
};
#define DM_TID() ((int)threadIdx.x)
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
extern __shared__ __align__(1024) unsigned char smem_raw[];
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p) --q;
  else if ((q + 1) * G <= p) ++q;
  return q;
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
// Marlin's output step: the dot product rounded to BF16, then times the BF16 global scale in BF16 (acc * 256 is the plain dot product).
__device__ __forceinline__ float stock_y(float acc, float gs) { return bf16r(bf16r(acc * 256.f) * gs); }
__device__ __forceinline__ float stock_silu(float x) { return __fdividef(x, 1.f + __expf(-x)); }
__device__ __forceinline__ void decode_f1(uint32_t W, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  r0 = W & 0x81C081C0u;
  r1 = (W << 3) & 0x81C081C0u;
  r2 = ((W >> 3) & 0x01C001C0u) | ((W << 2) & 0x80008000u);
  r3 = ((W << 6) & 0x01C001C0u) | ((W << 1) & 0x80008000u);
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
#if DM_REP
// warp 0, the same moves on every GPU
__device__ __noinline__ void rep_choose(Smem& S) {
  const int lane = threadIdx.x & 31, *t = S.tb, me = t[2];
  int e = -1, o = 0, best = -1, bj = 0, cb = 1 << 30;
  if (lane < min(t[0], 16)) {
    const int* b = t + 4 + lane * 10;
    e = b[0];
    if (e >= 0 && e < 256 && ((S.am[e >> 5] >> (e & 31)) & 1u)) {
      o = e >> 5;
      for (int j = 1; j < min(b[1], 4); ++j) {
        const int h = b[2 + j];
        if (h >= 0 && h < 8 && h != o && __popc(S.am[h]) < cb) { cb = __popc(S.am[h]); best = h; bj = j; }
      }
      if (__popc(S.am[o]) - cb < 2) best = -1;
    }
  }
  int k = 0;
#pragma unroll
  for (int h = 0; h < 8; ++h) {
    const unsigned m = __ballot_sync(0xffffffffu, best == h);
    if (best == h) k = __popc(m & ((1u << lane) - 1u));
  }
  if (best < 0 || k >= 32 - __popc(S.am[best])) return;
  if (me == o) {
    S.rm[e] = -1;
  } else if (me == best) {
    const int ci = t[4 + lane * 10 + 6 + bj] - 32;
    unsigned idle = ~S.am[best];
    for (int q = 0; q < k; ++q) idle &= ~(1u << (31 - __clz(idle)));
    if (ci >= 0 && ci < 4) { const int sl = 31 - __clz(idle); S.rm[e] = (signed char)sl; S.xm[sl] = (signed char)ci; }
  }
}
#endif
__device__ void route(const Params& p, Smem& S) {
  const int tid = DM_TID(), lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
  {
    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;
    int4 ev[LPT];
    const int E4 = E >> 2;
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
    }
#if DM_REP
    CTA_SYNC();
    if (S.tb[0] > 0) {
#pragma unroll
      for (int k = 0; k < LPT; ++k) {
        const int i4 = tid + k * NT;
        if (i4 < E4 && (p.keep == nullptr || ((i4 >> 1) & 7) < __ldg(p.keep + (i4 >> 4)))) {
          const int* v = &ev[k].x;
#pragma unroll
          for (int q = 0; q < 4; ++q) atomicOr(&S.am[(v[q] >> 5) & 7], 1u << (v[q] & 31));
        }
      }
      CTA_SYNC();
      if (tid < 32) rep_choose(S);
      CTA_SYNC();
    }
#endif
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      if (i4 < E4) {
        const int v[4] = {ev[k].x - p.lo, ev[k].y - p.lo, ev[k].z - p.lo, ev[k].w - p.lo};
        char4 c;
        c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);
        c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);
        c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);
        c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);
#if DM_REP
        const int* u = &ev[k].x;
        signed char* cq = &c.x;
#pragma unroll
        for (int q = 0; q < 4; ++q) if (S.rm[u[q] & 255] != 127) cq[q] = S.rm[u[q] & 255];
#endif
        // patch NARB: token i4 / 2 is row (i4 / 2) % 8 of request i4 / 16; a row past the cut routes nowhere
        if (p.keep != nullptr && ((i4 >> 1) & 7) >= __ldg(p.keep + (i4 >> 4))) c = make_char4(-1, -1, -1, -1);
        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;
      }
    }
  }
  CTA_SYNC();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  CTA_SYNC();
  if (warp == 0) {
    int c[NW];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
    const int off = incl - tot;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
    int fi = nfj, si = nsj;
#pragma unroll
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
    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
    __syncwarp();
  }
  CTA_SYNC();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));
      S.ent[q] = (short)i;
      S.pos[i] = (short)q;
    } else if (i < i1) {
      S.pos[i] = -1;
    }
    __syncwarp();
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
    __syncwarp();
  }
  CTA_SYNC();
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
// D[64 x 8 NTT] (+)= A (registers, BF16) * B (shared memory, BF16), FP32 accumulators; mma0 overwrites D, mma adds.
#define WGS_Q(K, j) K(d[j][0]), K(d[j][1]), K(d[j][2]), K(d[j][3])
#define WGS_R1(K) WGS_Q(K, 0)
#define WGS_R2(K) WGS_R1(K), WGS_Q(K, 1)
#define WGS_R3(K) WGS_R2(K), WGS_Q(K, 2)
#define WGS_R4(K) WGS_R3(K), WGS_Q(K, 3)
#define WGS_R5(K) WGS_R4(K), WGS_Q(K, 4)
#define WGS_R6(K) WGS_R5(K), WGS_Q(K, 5)
#define WGS_R7(K) WGS_R6(K), WGS_Q(K, 6)
#define WGS_R8(K) WGS_R7(K), WGS_Q(K, 7)
#define WGS_WO(x) "=f"(x)
#define WGS_RW(x) "+f"(x)
#define WGS_S1 "%0, %1, %2, %3"
#define WGS_S2 WGS_S1 ", %4, %5, %6, %7"
#define WGS_S3 WGS_S2 ", %8, %9, %10, %11"
#define WGS_S4 WGS_S3 ", %12, %13, %14, %15"
#define WGS_S5 WGS_S4 ", %16, %17, %18, %19"
#define WGS_S6 WGS_S5 ", %20, %21, %22, %23"
#define WGS_S7 WGS_S6 ", %24, %25, %26, %27"
#define WGS_S8 WGS_S7 ", %28, %29, %30, %31"
#define WGS_MMA(NTT, N, AB) \
  template <> struct WGSMMA<NTT> { \
    static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, \
                                               uint64_t desc) { \
      asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" WGS_S##NTT "}, {" AB ", 0, 1, 1, 0;\n" \
                   : WGS_R##NTT(WGS_WO) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); \
    } \
    static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, \
                                              uint64_t desc) { \
      asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" WGS_S##NTT "}, {" AB ", 1, 1, 1, 0;\n" \
                   : WGS_R##NTT(WGS_RW) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); \
    } \
  }
template <int NTT> struct WGSMMA;
WGS_MMA(1, 8, "%4, %5, %6, %7}, %8");
WGS_MMA(2, 16, "%8, %9, %10, %11}, %12");
WGS_MMA(3, 24, "%12, %13, %14, %15}, %16");
WGS_MMA(4, 32, "%16, %17, %18, %19}, %20");
WGS_MMA(5, 40, "%20, %21, %22, %23}, %24");
WGS_MMA(6, 48, "%24, %25, %26, %27}, %28");
WGS_MMA(7, 56, "%28, %29, %30, %31}, %32");
WGS_MMA(8, 64, "%32, %33, %34, %35}, %36");
#if DM_B4
constexpr int WGS_CA[8] = {97, 135, 140, 158, 173, 185, 200, 207};
#else
constexpr int WGS_CA[8] = {112, 135, 140, 158, 173, 185, 200, 207};
#endif
constexpr int WGS_CB[8] = {100, 104, 115, 123, 132, 144, 156, 174};
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);
  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __noinline__ void wgs_ranges_wp(const Params& p, Smem& S) {
  const int lane = threadIdx.x & 31;
  const int nj = S.njF + S.njS;
  const int G = gridDim.x, c = blockIdx.x;
  uint32_t carryA = 0, carryB = 0, mxa = 0, mxb = 0;
  for (int j0 = 0; j0 < nj; j0 += 32) {
    const int j = j0 + lane;
    uint32_t ia = 0, ib = 0;
    if (j < nj) {
      const uint32_t ca = (uint32_t)wgs_cost(0, S.jC[j]), cb = (uint32_t)wgs_cost(1, S.jC[j]);
      ia = (ca * 16u) << 5;
      ib = (cb * 16u) << 4;
      mxa = max(mxa, ca); mxb = max(mxb, cb);
    }
    uint32_t sa = ia, sb = ib;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const uint32_t va = __shfl_up_sync(0xffffffffu, sa, d), vb = __shfl_up_sync(0xffffffffu, sb, d);
      if (lane >= d) { sa += va; sb += vb; }
    }
    if (j < nj) { S.wcp[j] = (int)(carryA + sa - ia); S.wcpB[j] = (int)(carryB + sb - ib); }
    carryA += __shfl_sync(0xffffffffu, sa, 31);
    carryB += __shfl_sync(0xffffffffu, sb, 31);
  }
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    mxa = max(mxa, __shfl_xor_sync(0xffffffffu, mxa, d));
    mxb = max(mxb, __shfl_xor_sync(0xffffffffu, mxb, d));
  }
  if (lane == 0) {
    S.wcp[nj] = (int)carryA; S.wcpB[nj] = (int)carryB; S.wtot = carryA; S.wtotB = carryB;
    S.wst[0] = carryA >= (17u * mxa) * (uint32_t)G;
    S.wst[1] = carryB >= (17u * mxb) * (uint32_t)G;
  }
  __syncwarp();
  const int l4 = lane & 3, pbl = l4 >> 1, kk = l4 & 1;
  const uint32_t tot = pbl ? carryB : carryA;
  int res;
  if (nj == 0 || (kk == 1 && c == G - 1)) res = nj << (9 - pbl);
  else res = wgs_stage_at(S, nj, pbl, tot * (uint32_t)(c + kk) / (uint32_t)G);
  if (lane < 4) S.wgr[lane] = res;
  __syncwarp();
}
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) { return p.fix + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW; }
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) { return p.fcnt + pb * WGS_SLOTS * 4; }
#if DM_B4
__device__ __forceinline__ unsigned char* wgs_fp_stage(unsigned char* ring, int wg) {
  return ring + WGS_NS * UNIT_BYTES + (wg >> 1) * WGS_XS + 16384 + (wg & 1) * 8192;
}
__device__ __noinline__ void wgs_fp_issue(float* fix, const int* cnt, Smem& S, unsigned char* ring, int pb, int nst, int ntt) {
  int c[4];
#pragma unroll
  for (int wg = 0; wg < 4; ++wg)
    asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\n" : "=r"(c[wg]) : "l"(cnt + blockIdx.x * 4 + wg) : "memory");
  const bool ok = c[0] >= 16 - nst && c[1] >= 16 - nst && c[2] >= 16 - nst && c[3] >= 16 - nst && ntt <= 4;
  if (ok) {
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    asm volatile("fence.proxy.async.global;\n" ::: "memory");
    uint64_t* bar = S.bars + BFP + pb;
    const uint32_t bytes = (uint32_t)ntt * 2048u;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(4u * bytes) : "memory");
#pragma unroll
    for (int wg = 0; wg < 4; ++wg)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(wgs_fp_stage(ring, wg))), "l"(fix + (size_t)(blockIdx.x * 4 + wg) * WGS_FIXW), "r"(bytes),
                     "r"(smem_u32(bar)) : "memory");
  }
  asm volatile("st.release.cta.shared::cta.s32 [%0], %1;\n" ::"r"(smem_u32(&S.wfp[pb])), "r"(ok ? 1 : 2) : "memory");
}
#endif
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1];
    const int ubl = pb ? 4 : 5;
    const unsigned char* base = pb ? p.w2 : p.w1;
#pragma unroll 1
    for (int gs = g0; gs < g1; ++gs, ++n) {
      const int u = gs >> 4;
      const int st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) mbar_wait(S.bars + BW_E + ws, wph ^ 1);
      if (n >= 2 && p.M <= (DM_B4 ? 64 : 256)) { const int pn = n - 2; mbar_wait(S.bars + BW_F + pn % WGS_NS, (uint32_t)(pn / WGS_NS) & 1u); }
#if DM_B4
      if (st == 0 && g1 - gs < 16) wgs_fp_issue(wgs_fix(p, pb), wgs_cnt(p, pb), S, ring, pb, g1 - gs, (S.jC[j] + 7) >> 3);
#endif
      uint64_t* bar = S.bars + BW_F + ws;
#if DM_REP
      const int xs = S.xm[S.jE[j]];
      const unsigned char* src = (xs < 0 ? base + ((size_t)S.jE[j] << ubl) * 16 * UNIT_BYTES : (const unsigned char*)(pb ? p.w2r : p.w1r)[xs]) + (size_t)(ub * 16 + st) * UNIT_BYTES;
#else
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
#endif
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)), "l"(0x12F0000000000000ull) : "memory");
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
  }
}
__device__ void wgs_rwarp(const Params& p, Smem& S) {
  if ((threadIdx.x & 31) == 0) {
    for (int k = 0; k < BFP; ++k) mbar_init(S.bars + k, k < BW_E ? 2 : NW);  // stage full: weights + x (after rohanarun, MIT)
    mbar_init(S.bars + BFP, 1); mbar_init(S.bars + BFP + 1, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    for (int k = 0; k < 4; ++k) S.rdone[k] = 0u;
    S.wfp[0] = S.wfp[1] = 0;
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
    S.gen = gen;
    if (blockIdx.x == 0) p.ctr[4 + ((gen + 1) & 1)] = 0;
  }
  __syncwarp();
  WS_JOIN();
  if ((threadIdx.x & 31) != 0) return;
  const int g0 = S.wgr[0], g1 = S.wgr[1];
  if (g1 <= g0) return;
  const int ua = (g0 + 15) >> 4, ub = (g1 - 1) >> 4;
  unsigned rk = 0;
#pragma unroll 1
  for (int u = ua; u <= ub; ++u) {
    for (;;) {
      unsigned m = 0xFFFFFFFFu;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        unsigned v;
        asm volatile("ld.acquire.cta.shared::cta.u32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.rdone[w])) : "memory");
        m = min(m, v);
      }
      if (m > rk) break;
      __nanosleep(64);
    }
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + (u >> 5) * 16 + ((u & 31) >> 1)), "r"(4) : "memory");
    ++rk;
  }
}
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  wgs_ranges_wp(p, S);
  __syncwarp();
  WS_JOIN();
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1];
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
    for (int gs = g0; gs < g1; ++gs, ++n) {
      const int u = gs >> 4;
      const int st = gs & 15;
      const int j = u >> ubl;
      if (n >= WGS_NX) mbar_wait(S.bars + BX_E + xs, xph ^ 1);
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb) while (ld_acquire(p.xready + j) < npad) __nanosleep(32);
      }
      if (pb) while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32);
      uint64_t* bar = S.bars + BW_F + xs;  // joined stage barrier (after rohanarun, MIT)
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
}
// ---- phase A's x gather: padded rows into xA's wgmma B layout, counted into xready. With normw set it also applies the pre-expert
// RMSNorm as PyTorch's fused rms_norm does: w * (rstd * x) in FP32, rstd = rsqrt(mean(x^2) + 1e-5), rounded once.
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = threadIdx.x, nj = S.njF + S.njS;
  const int R = S.jrow[nj];
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;
  constexpr int GB = 2;
  float nw[8];
  if (p.normw) {
    const float4 a = __ldg(reinterpret_cast<const float4*>(p.normw) + tid * 2), b = __ldg(reinterpret_cast<const float4*>(p.normw) + tid * 2 + 1);
    nw[0] = a.x; nw[1] = a.y; nw[2] = a.z; nw[3] = a.w; nw[4] = b.x; nw[5] = b.y; nw[6] = b.z; nw[7] = b.w;
  }
  for (int qb = q0; qb < q1; qb += GB) {
    uint4 v[GB];
    uint32_t* d[GB];
#pragma unroll
    for (int k = 0; k < GB; ++k) {
      const int q = qb + k;
      d[k] = nullptr;
      if (q < q1) {
        while (S.jrow[j + 1] <= q) ++j;
        const int r = q - S.jrow[j], cnt = S.jC[j];
        if (r < cnt) {
          const int ntt = (cnt + 7) >> 3;
          d[k] = reinterpret_cast<uint32_t*>(p.xA + (size_t)S.jrow[j] * HD) + (((tid >> 5) * ntt + (r >> 3)) * 1024 + (r & 7) * 4);
          v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD) + tid);
        }
      }
    }
    if (p.normw) {
      const int lane = tid & 31, warp = tid >> 5;
      float ss[GB];
#pragma unroll
      for (int k = 0; k < GB; ++k) {
        ss[k] = 0.f;
        if (d[k]) {
          const uint32_t w[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float lo = __uint_as_float(w[i] << 16), hi = __uint_as_float(w[i] & 0xFFFF0000u);
            ss[k] += lo * lo + hi * hi;
          }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], o);
      }
      if (lane == 0) {
#pragma unroll
        for (int k = 0; k < GB; ++k) S.nred[k][warp] = ss[k];
      }
      CTA_SYNC();
#pragma unroll
      for (int k = 0; k < GB; ++k)
        if (d[k]) {
          float tot = 0.f;
#pragma unroll
          for (int w = 0; w < NW; ++w) tot += S.nred[k][w];
          const float inv = rsqrtf(tot * (1.f / HD) + 1e-5f);
          uint32_t w[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float lo = __uint_as_float(w[i] << 16), hi = __uint_as_float(w[i] & 0xFFFF0000u);
            const __nv_bfloat162 o = __floats2bfloat162_rn(lo * inv * nw[2 * i], hi * inv * nw[2 * i + 1]);
            w[i] = *reinterpret_cast<const uint32_t*>(&o);
          }
          v[k] = make_uint4(w[0], w[1], w[2], w[3]);
        }
      CTA_SYNC();
    }
    const int kq = tid & 31, kpiece = kq >> 3, kc = kq & 7;
    const int kbase = (kpiece * 8 + 4 * (kc & 1)) * 32 + (kc >> 1);
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) {
        d[k][kbase] = v[k].x;
        d[k][kbase + 32] = v[k].y;
        d[k][kbase + 64] = v[k].z;
        d[k][kbase + 96] = v[k].w;
      }
  }
  CTA_SYNC();
  if (tid == 0) {
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");
      q = e;
    }
  }
}
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j];
  if (!PB) {
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
    const float ks = S.jgs[j][0];
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float v = stock_silu(stock_y(d4[h], ks)) * stock_y(d4[2 + h], ks);
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16(v));
      }
    }
  } else {
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float ks = S.jgs[j][1];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
        st_keep_bf16(p.ybuf + ((size_t)(jst + tk) * HD + n0), __float2bfloat16(stock_y(d4[h], ks)));
        st_keep_bf16(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), __float2bfloat16(stock_y(d4[2 + h], ks)));
      }
    }
#if DM_B4
    {
      const float w0 = __ldg(p.gain + n0), w1 = __ldg(p.gain + n0 + 8);
      float q0 = 0.f, q1 = 0.f;
      if (tok0 < cnt) { const float a = stock_y(d4[0], ks) * w0, b = stock_y(d4[2], ks) * w1; q0 = a * a + b * b; }
      if (tok0 + 1 < cnt) { const float a = stock_y(d4[1], ks) * w0, b = stock_y(d4[3], ks) * w1; q1 = a * a + b * b; }
#pragma unroll
      for (int o = 4; o < 32; o <<= 1) {
        q0 += __shfl_xor_sync(0xffffffffu, q0, o);
        q1 += __shfl_xor_sync(0xffffffffu, q1, o);
      }
      if (g == 0) {
        if (tok0 < cnt) p.sspart[(size_t)(jst + tok0) * 256 + r16] = q0;
        if (tok0 + 1 < cnt) p.sspart[(size_t)(jst + tok0 + 1) * 256 + r16] = q1;
      }
    }
#endif
  }
}
struct WgsPend { int kind, u, slot, nst; };
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
  if (pd.kind == 0) return;
  const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wt = tid & 127;
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  if (pd.kind == 1) {
    if (wt == 0) asm volatile("red.release.cta.shared::cta.add.u32 [%0], 1;\n" ::"r"(smem_u32(&S.rdone[wg])) : "memory");
  } else {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(wgs_cnt(p, PB) + pd.slot * 4 + wg), "r"(pd.nst) : "memory");
  }
  pd.kind = 0;
}
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = 16u + (uint32_t)(p.M >> 30);  // an opaque 16: the scale decode's multiply stays an IMAD
  const uint32_t qc = (uint32_t)(lane & 3), qsel = qc | ((8 + qc) << 4) | ((4 + qc) << 8) | ((12 + qc) << 12);
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];
  constexpr int GS = 2;
  uint32_t af[2][GS][4];
  int prev = -1;
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + (wg * 4 + wp) * 512 + lane * 16;
  const unsigned char* ps0 = ring + 8192 + (wg * 4 + wp) * 64 + g * 8;
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    mbar_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u);
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
    const unsigned char* ps = ps0 + ws * UNIT_BYTES;
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
    uint4 cwn = *reinterpret_cast<const uint4*>(pc);
    uint2 sc = *reinterpret_cast<const uint2*>(ps);
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      const uint32_t sgq = PB ? 0u : prmt(sc.x, sc.y, qsel) * k16c + 0x77007700u;
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (lg + 1) * PA_STAGE);
      } else if (lane == 0) {
        mbar_arrive1(S.bars + BW_E + ws);
      }
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = lg * (4 / GS) + h;
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          const int js = h * GS + jj;
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          decode_f1(q, r0, r1, r2, r3);
          // both rows' block scales as BF16 times 2^118 (the E4M3 scale byte's exponent and mantissa put in place); low half row g, high half row g + 8.
          const uint32_t sgp = PB ? prmt(sc.x, sc.y, (uint32_t)(js | ((8 + js) << 4) | ((4 + js) << 8) | ((12 + js) << 12))) * k16c + 0x77007700u
                                  : sgq;
          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);
          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);
        }
        if (h == 4 / GS - 1 && lg < 3) sc = *reinterpret_cast<const uint2*>(ps + (lg + 1) * PA_STAGE);
        wg_fence();
#pragma unroll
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
        if (FIRST && ci == 3 && pd.kind) wgs_flush<PB>(p, S, pd);
      }
    }
    prev = xs;
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  wg_wait<0>();
  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
  if (slot >= 0) {
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
    if (s0 != 0) {
      if (S.wst[PB]) {
#pragma unroll
        for (int nt = 0; nt < NTT; ++nt) __stcg(reinterpret_cast<float4*>(fb + nt * 512), make_float4(d[nt][0], d[nt][1], d[nt][2], d[nt][3]));
      } else {
#pragma unroll
        for (int nt = 0; nt < NTT; ++nt)
          asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                       "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
      }
      pd = WgsPend{2, u, slot, s1 - s0};
      return;
    }
    int* fc = wgs_cnt(p, PB) + slot * 4 + wg;
    float4 v[NTT];
#if DM_B4
    int fpm;
    do { asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];\n" : "=r"(fpm) : "r"(smem_u32(&S.wfp[PB])) : "memory"); } while (fpm == 0);
    if (fpm == 1) {
      asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
      mbar_wait(S.bars + BFP + PB, 0u);
      const unsigned char* stg = wgs_fp_stage(smem_raw + ((sizeof(Smem) + 127) / 128) * 128, wg) + wt * 16;
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) v[nt] = *reinterpret_cast<const float4*>(stg + nt * 2048);
    } else
#endif
    {
      if (wt == 0) while (ld_acquire(fc) < 16 - (s1 - s0)) __nanosleep(32);
      asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) v[nt] = __ldcg(reinterpret_cast<const float4*>(fb + nt * 512));
    }
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) {
      *reinterpret_cast<float4*>(fb + nt * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
      d[nt][0] += v[nt].x; d[nt][1] += v[nt].y; d[nt][2] += v[nt].z; d[nt][3] += v[nt].w;
    }
    if (wt == 0) *fc = 0;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (!PB) pd = WgsPend{1, u, -1, 0};
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = g0; gs < g1;) {
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (g1 - gs));
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
    switch (ntt) {
      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;
#if !DM_B4
      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;
#endif
    }
    gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);
}
__global__ void __launch_bounds__(NTL, 1) moe_decode(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  unsigned char* ring = smem_raw + ((sizeof(Smem) + 127) / 128) * 128;
  const int tid = threadIdx.x;
#if DM_REP
  if (tid < 256) {
    if (tid < 8) S.am[tid] = 0u;
    if (tid < 32) S.xm[tid] = -1;
    S.rm[tid] = 127;
    if (tid < 164) S.tb[tid] = p.tab != nullptr ? __ldg(p.tab + tid) : 0;
  }
#endif
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (tid >= NT) {
    if (tid < NT + 32) wgs_wproducer(p, S, ring);
    else if (tid >= NT + 64) wgs_rwarp(p, S);
    else wgs_xproducer(p, S, ring);
    return;
  }
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  route(p, S);
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");
  if (tid < 32) {
    const int nj = S.njF + S.njS;
    int carry = 0;
    for (int j0 = 0; j0 < nj; j0 += 32) {
      const int j = j0 + tid;
      const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
      int incl = v;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (tid >= d) incl += t; }
      if (j < nj) S.jrow[j] = carry + incl - v;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (tid == 0) S.jrow[nj] = carry;
  }
  CTA_SYNC();
  float wcs0 = 0.f, wcs1 = 0.f;
#if DM_REP
  if (tid < S.njF + S.njS) { const int e = S.jE[tid], g = S.xm[e] < 0 ? e : 32 + S.xm[e]; wcs0 = p.gs1[g]; wcs1 = p.gs2[g]; }
#else
  if (tid < S.njF + S.njS) { const int e = S.jE[tid]; wcs0 = p.gs1[e]; wcs1 = p.gs2[e]; }
#endif
  wgs_gather(p, S);
  if (tid < S.njF + S.njS) { S.jgs[tid][0] = wcs0; S.jgs[tid][1] = wcs1; }
  WS_JOIN();
  {
    int seq = 0;
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
  }
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  CTA_SYNC();
  int* const fbc = p.ctr + 4 + (S.gen & 1);
  if (tid == 0) {
    __threadfence();
    const int old = atomicAdd(fbc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    S.frank = old;
  }
  CTA_SYNC();
  // The final pass, as SGLang's post-expert finalize: weighted sum over the token's local slots in slot order, in FP32, rounded once.
  // CTAs that arrive early first run their first item dry (y loads off, L2 prefetches on).
  {
    float* red = reinterpret_cast<float*>(ring);
    const int lane = tid & 31, warp = WARP_IDX(tid), G = gridDim.x, rank = S.frank;
#if DM_B4
    constexpr int SEG = 1024, NSEG = HD / SEG;
    const int nitem = p.M * NSEG;
#else
    const int nitem = p.M;
#endif
#pragma unroll 1
    for (int run = (rank < G - 1 && rank < nitem) ? 0 : 1; run < 2; ++run) {
      const uint32_t live = run;
      int ntk = 1;
      if (live) {
        if (tid == 0) while (ld_acquire(fbc) < G) __nanosleep(64);
        CTA_SYNC();
        for (int i = blockIdx.x * NT + tid; i < JMAX * 16; i += G * NT) {
          if (i < JMAX) p.xready[i] = 0;
          p.doneAs[i] = 0;
        }
        ntk = rank < nitem ? (nitem - 1 - rank) / G + 1 : 0;
      }
#pragma unroll 1
      for (int k = 0; k < ntk; ++k) {
#if DM_B4
        const int it = rank + k * G;
        const int tk = it / NSEG, col = (it % NSEG) * SEG + tid * 2;
        const float2 gw = *reinterpret_cast<const float2*>(p.gain + col);
        float2 yv[8];
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
          const int q = S.pos[tk * 8 + sl];
          const uint32_t ld = (live && q >= 0) ? 1u : 0u, pf = (!live && q >= 0) ? 1u : 0u;
          const __nv_bfloat16* src = p.ybuf + (size_t)(q >= 0 ? q : 0) * HD + col;
          uint32_t r;
          asm volatile("{\n .reg .pred q, f;\n setp.ne.u32 q, %1, 0;\n setp.ne.u32 f, %2, 0;\n"
                       " mov.b32 %0, 0;\n @q ld.global.cg.u32 %0, [%3];\n @f prefetch.global.L2 [%3];\n}\n"
                       : "=r"(r) : "r"(ld), "r"(pf), "l"(src) : "memory");
          yv[sl] = make_float2(__uint_as_float(r << 16) * gw.x, __uint_as_float(r & 0xFFFF0000u) * gw.y);
        }
        {
          const int sl = warp >> 1, hh = warp & 1;
          const int q = S.pos[tk * 8 + sl];
          const uint32_t ld = (live && q >= 0) ? 1u : 0u;
          const float* src = p.sspart + (size_t)(q >= 0 ? q : 0) * 256 + hh * 128 + lane * 4;
          float4 a;
          asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %4, 0;\n"
                       " mov.b32 %0, 0;\n mov.b32 %1, 0;\n mov.b32 %2, 0;\n mov.b32 %3, 0;\n"
                       " @q ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%5];\n}\n"
                       : "=f"(a.x), "=f"(a.y), "=f"(a.z), "=f"(a.w) : "r"(ld), "l"(src) : "memory");
          float v = (a.x + a.y) + (a.z + a.w);
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
          if (lane == 0) red[warp] = v;
        }
        CTA_SYNC();
        float2 acc = make_float2(0.f, 0.f);
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
          if (S.pos[tk * 8 + sl] >= 0) {
            const float rs = rsqrtf((red[2 * sl] + red[2 * sl + 1]) * (1.f / HD) + POST_EPS), sw = p.topk_w[tk * 8 + sl];
            acc.x += (yv[sl].x * rs) * sw;
            acc.y += (yv[sl].y * rs) * sw;
          }
        }
        if (live) *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)tk * HD + col) = __floats2bfloat162_rn(acc.x, acc.y);
#else
        const int tk = rank + k * G;
        int qv[8];
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
        // the 8 routes' columns as raw BF16 pairs, kept for the second pass (after rohanarun, MIT)
        uint32_t yr[8][4];
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
          const uint32_t ld = (live && qv[sl] >= 0) ? 1u : 0u, pf = (!live && qv[sl] >= 0) ? 1u : 0u;
          const uint4* srch = reinterpret_cast<const uint4*>(p.ybuf + (size_t)(qv[sl] >= 0 ? qv[sl] : 0) * HD) + tid;
          asm volatile("{\n .reg .pred q, f;\n setp.ne.u32 q, %4, 0;\n setp.ne.u32 f, %5, 0;\n"
                       " mov.b32 %0, 0;\n mov.b32 %1, 0;\n mov.b32 %2, 0;\n mov.b32 %3, 0;\n"
                       " @q ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%6];\n"
                       " @f prefetch.global.L2 [%6];\n}\n"
                       : "=r"(yr[sl][0]), "=r"(yr[sl][1]), "=r"(yr[sl][2]), "=r"(yr[sl][3]) : "r"(ld), "r"(pf), "l"(srch) : "memory");
        }
        float gw[8];
        {
          const float4 g0 = *reinterpret_cast<const float4*>(p.gain + tid * 8), g1 = *reinterpret_cast<const float4*>(p.gain + tid * 8 + 4);
          gw[0] = g0.x; gw[1] = g0.y; gw[2] = g0.z; gw[3] = g0.w; gw[4] = g1.x; gw[5] = g1.y; gw[6] = g1.z; gw[7] = g1.w;
        }
        auto yw = [&](int sl, int i) {
          const uint32_t r = yr[sl][i >> 1];
          return __uint_as_float((i & 1) ? (r & 0xFFFF0000u) : (r << 16)) * gw[i];
        };
        float ps[8];
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
          float s = 0.f;
#pragma unroll
          for (int i = 0; i < 8; ++i) s += yw(sl, i) * yw(sl, i);
          ps[sl] = s;
        }
#pragma unroll
        for (int sl = 0; sl < 8; ++sl)
          if (qv[sl] >= 0) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);
          }
        if (lane == 0) {
#pragma unroll
          for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];
        }
        CTA_SYNC();
        if (tid < 8) {
          float tsum = 0.f;
          for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];
          red[NW * 8 + tid] = rsqrtf(tsum * (1.f / HD) + POST_EPS);
        }
        CTA_SYNC();
        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
        for (int sl = 0; sl < 8; ++sl)
          if (qv[sl] >= 0) {
            const float rs = red[NW * 8 + sl], sw = p.topk_w[tk * 8 + sl];
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] += (yw(sl, i) * rs) * sw;
          }
        uint4 o;
        uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
          ow[i] = *reinterpret_cast<uint32_t*>(&v);
        }
        if (live) *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
#endif
        if (k + 1 < ntk) CTA_SYNC();
      }
    }
  }
}
}
namespace {
constexpr size_t align256(size_t v) { return (v + 255) & ~(size_t)255; }
struct Layout {
  size_t ctr, xready, doneAs, fcnt, fix, sspart, ybuf, xA, xB, total;
};
constexpr Layout layout() {
  Layout L{};
  size_t o = 0;
  L.ctr = o; o = align256(o + 16 * sizeof(int));
  L.xready = o; o = align256(o + dmoe::L_JMAX * sizeof(int));
  L.doneAs = o; o = align256(o + dmoe::L_JMAX * 16 * sizeof(int));
  L.fcnt = o; o = align256(o + 2 * dmoe::L_SLOTS * 4 * sizeof(int));
  L.fix = o; o = align256(o + (size_t)2 * dmoe::L_SLOTS * 4 * dmoe::L_FIXW * sizeof(float));
  L.sspart = o; o = align256(o + (size_t)32 * 8 * 256 * sizeof(float));
  L.ybuf = o; o = align256(o + (size_t)dmoe::L_EMAX * dmoe::HD * sizeof(__nv_bfloat16));
  L.xA = o; o = align256(o + (size_t)dmoe::L_XROWS * dmoe::HD * sizeof(__nv_bfloat16));
  L.xB = o; o = align256(o + (size_t)dmoe::L_XROWS * dmoe::HD * sizeof(__nv_bfloat16));
  L.total = o;
  return L;
}
size_t smem_bytes() {
  return ((sizeof(dmoe::Smem) + 127) / 128) * 128 + (size_t)dmoe::WGS_NS * dmoe::UNIT_BYTES + (size_t)dmoe::WGS_NX * dmoe::WGS_XS;
}
int g_grid = 0;
}
int64_t dmoe_scratch_bytes() { return (int64_t)layout().total; }
int dmoe_init() {
  if (g_grid > 0) return g_grid;
  int dev = 0, sms = 0, per_sm = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return -1;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return -2;
  if (cudaFuncSetAttribute(dmoe::moe_decode, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes()) != cudaSuccess)
    return -3;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, dmoe::moe_decode, dmoe::NTL, smem_bytes()) != cudaSuccess ||
      per_sm < 1)
    return -4;
  g_grid = sms < dmoe::L_SLOTS ? sms : dmoe::L_SLOTS;
  return g_grid;
}
// out [T][4096] = this GPU's routed experts (lo .. lo + nloc - 1) of one layer for x, as stock's Marlin path with its fused post-expert norm
// and weighted sum. x is after the pre-expert norm, or before it when normw (FP32) is given; ids and tw are [T][8]. Returns 0 or an error code.
int dmoe_run(int T, int64_t x, int64_t normw, int64_t ids, int64_t tw, int lo, int nloc, int64_t w1, int64_t w2, int64_t gs1,
             int64_t gs2, int64_t gain, int64_t scratch, int64_t out, int64_t stream_, int64_t keep, int64_t tab, int64_t w1r,
             int64_t w2r) {
  if (T < 1 || T > (DM_B4 ? 32 : dmoe::MMAX)) return -10;
  if (nloc < 1 || nloc > 32) return -11;
  if ((ids & 15) != 0 || (x & 15) != 0 || (w1 & 15) != 0 || (w2 & 15) != 0 || (scratch & 255) != 0) return -12;
  const int grid = dmoe_init();
  if (grid <= 0) return grid - 100;
  constexpr Layout L = layout();
  unsigned char* sb = reinterpret_cast<unsigned char*>(scratch);
  dmoe::Params p;
  p.w1 = reinterpret_cast<const unsigned char*>(w1);
  p.w2 = reinterpret_cast<const unsigned char*>(w2);
  p.xready = reinterpret_cast<int*>(sb + L.xready);
  p.doneAs = reinterpret_cast<int*>(sb + L.doneAs);
  p.fcnt = reinterpret_cast<int*>(sb + L.fcnt);
  p.fix = reinterpret_cast<float*>(sb + L.fix);
  p.xA = reinterpret_cast<__nv_bfloat16*>(sb + L.xA);
  p.xB = reinterpret_cast<__nv_bfloat16*>(sb + L.xB);
  p.normw = reinterpret_cast<const float*>(normw);
  p.gs1 = reinterpret_cast<const float*>(gs1);
  p.gs2 = reinterpret_cast<const float*>(gs2);
  p.gain = reinterpret_cast<const float*>(gain);
  p.x = reinterpret_cast<const __nv_bfloat16*>(x);
  p.topk_ids = reinterpret_cast<const int*>(ids);
  p.topk_w = reinterpret_cast<const float*>(tw);
  p.keep = reinterpret_cast<const int*>(keep);
  p.M = T;
  p.lo = lo;
  p.nloc = nloc;
  p.ctr = reinterpret_cast<int*>(sb + L.ctr);
  p.sspart = reinterpret_cast<float*>(sb + L.sspart);
  p.ybuf = reinterpret_cast<__nv_bfloat16*>(sb + L.ybuf);
  p.out = reinterpret_cast<__nv_bfloat16*>(out);
#if DM_REP
  p.tab = reinterpret_cast<const int*>(tab);
  p.w1r = reinterpret_cast<const int64_t*>(w1r);
  p.w2r = reinterpret_cast<const int64_t*>(w2r);
#endif
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(dmoe::NTL);
  cfg.dynamicSmemBytes = smem_bytes();
  cfg.stream = reinterpret_cast<cudaStream_t>(stream_);
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeCooperative;
  at[0].val.cooperative = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, dmoe::moe_decode, p);
  return e == cudaSuccess ? 0 : (int)e;
}
