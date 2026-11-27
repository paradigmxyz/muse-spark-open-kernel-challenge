// SPDX-License-Identifier: Apache-2.0
//
// Routed NVFP4 W4A16 experts for Muse Spark on Hopper, as one persistent kernel.
//
// Derived from the Muse Spark Open Kernel Challenge submission by Adarsha Aryal, built on:
//   alygg77/okc-muse-spark-kernels kernels/muse_moe_w4a16.py (Apache-2.0, commit 6cae49a),
//   vjeux/okc-2026 (Apache-2.0, commit f35a41e), Copyright vjeux,
//   keell0renz/muse-open-kernel-challenge (Apache-2.0: 6-bit scales, per-expert completion counters).
// The GF(2) 8-operation decode follows an idea in a public write-up by bobrenjc93; code is ours.
// Modified 2026-11 for SGLang: fixed the tuned configuration, removed the other kernels and tuning code.
//
// A job is (expert, up to FT_T tokens); a unit is (job, 256 weight rows), 32 in phase A (gate + up)
// and 16 in phase B (down), each 16 stages of 256 K. Everything that reads the previous kernel's
// output follows griddepcontrol.wait.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <stdint.h>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <type_traits>

// MOE_PF 1: the prefill route-path build (128-token jobs, 2 + 2 ring slots, 112 registers), loaded as
#ifndef MOE_PF
#define MOE_PF 0
#endif
// MOE_MAXNT n < 8: a smaller token-launch build for M <= 8 n (every job has at most n n-tiles).
#ifndef MOE_MAXNT
#define MOE_MAXNT 8
#endif
#if MOE_PF
#define MOE_NS wgmma_moe_pf
#define MOE_HOST muse_spark_wgmma_moe_pf
#elif MOE_MAXNT == 1
#define MOE_NS wgmma_moe_n1
#define MOE_HOST muse_spark_wgmma_moe_n1
#elif MOE_MAXNT == 4
#define MOE_NS wgmma_moe_n4
#define MOE_HOST muse_spark_wgmma_moe_n4
#else
#define MOE_NS wgmma_moe
#define MOE_HOST muse_spark_wgmma_moe
#endif

namespace sglang {
namespace muse_spark {
namespace MOE_NS {

constexpr int HD = 4096;                    // d_hidden = d_expert
constexpr int NW = 16, NT = NW * 32;        // compute warps and threads
// launched: + weights producer, x producer, release warp; the PF build adds an idle 4th warp so the
constexpr int NTL = NT + (MOE_PF ? 128 : 96);
constexpr int NUM_LOCAL_MAX = 32;           // experts on this rank
constexpr int TOP_K = 8;
constexpr int MMAX = 384, EMAX = MMAX * TOP_K;
constexpr int SK_T = 8;
constexpr int FT_T = MOE_PF ? 128 : 64;
// The 64-token job bound: both builds share the flags and x scratch layout.
constexpr int JMAX = NUM_LOCAL_MAX + EMAX / 64 + 8;
constexpr int XROWS = EMAX + 8 * JMAX;      // padded rows of all jobs, upper bound
constexpr float TWO62 = 4.611686018427388e18f;

constexpr int RING_SLOT = 36864;            // bytes of a weight ring slot
constexpr int KS_LOG = 2;                   // K-shares per phase B tail unit, log2
constexpr int QSLOT = 504;
constexpr int QMAX_T = 16;
constexpr int WGS_NS = MOE_PF ? 2 : 3, WGS_NX = MOE_PF ? 2 : 3;  // weight ring and x ring slots
constexpr int WGS_NT = FT_T / 8;            // max n-tiles of a job
constexpr int WGS_PIECE = 8960;             // one warpgroup's weights in a stage
constexpr int WGS_STG = 4 * WGS_PIECE;      // bytes of a stage
constexpr int WGS_XS = WGS_NT * 4096;       // an x slot: up to FT_T rows x 256 K
// S.bars: stages landed / freed in both rings, release ring full / empty, item ring
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 9, RW_F = 12, RW_E = 16, BQ = 20;

// Launch-state ints, double buffered by launch parity: each launch zeroes the other parity's set.
constexpr int F_CE = 0;                     // [2][32] per-expert completion count
constexpr int F_EXIT = 64;                  // launch counter that yields the parity
constexpr int F_XR = 128, F_XRS = 96;       // [2][JMAX] rows gathered per job
constexpr int F_DA = 384;
constexpr int F_Q = F_DA + 2 * JMAX * 16;
constexpr int NUM_FLAGS = F_Q + 32;
constexpr int F_ARD = 2;
constexpr int AR_WORLD = 8;                 // TP ranks of the fused all-reduce
static_assert(JMAX <= F_XRS && F_XR + 2 * F_XRS <= F_DA, "flag layout");

// L2 hints (the CUTLASS CacheHintSm90 policies): weights stream through once (evict first), xB and ybuf
#define MOE_L2_EVICT_FIRST "l"(0x12F0000000000000ull)
#define MOE_L2_EVICT_LAST 0x14F0000000000000ull

struct Params {
  const unsigned char* wA;
  const unsigned char* wB;
  const float* gsA;            // global scale per expert
  const float* gsB;
  const __nv_bfloat16* normw;
  __nv_bfloat16* xA;
  __nv_bfloat16* xB;           // phase A's output in the same layout
  float* ybuf;
  int* flags;                  // see F_*
  uint32_t zero;               // always 0, opaque to the compiler
  const __nv_bfloat16* x;
  const int* topk_ids;
  const float* topk_w;
  __nv_bfloat16* out;
  int M, lo, nloc;
  float eps;
  int route_rows;
  int later;
  const int* route_tok;
  // Fused TP all-reduce of `out` (token rows only), on custom all-reduce v2's one-shot push plane:
  unsigned long long ar_peers[8];
  unsigned* ar_counter;
  int ar_on, ar_rank, ar_nblk;
  unsigned ar_slot;            // bytes of one push slot
  // PF build, expert balancing: slot e's weights come from staging copy stg[e] (stA / stB) when
  const unsigned char* stA;
  const unsigned char* stB;
  const int* stg;
};

struct Smem {
  uint64_t bars[24];
  int rwq[2 * 4];         // release ring: (count, flag offset)
  int qd[4];
  int jrow[JMAX + 1];
  int cnt[NUM_LOCAL_MAX], off[NUM_LOCAL_MAX];
  long long wof[2][NUM_LOCAL_MAX];
  int wc[NW][NUM_LOCAL_MAX];
  int jE[JMAX], jS[JMAX], jC[JMAX];   // job: expert, first entry, tokens
  int njF, njS;
  int aW, aQ;
  int bW, bQ, bT;
  int zip;
  float gsq[2 * NUM_LOCAL_MAX];
  int gen;                // launch parity
  signed char eid[EMAX];
  short ent[EMAX];        // sorted entries by expert
  short pos[EMAX];        // entry -> sorted position, or -1
};

extern __shared__ __align__(16) unsigned char smem_raw[];

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ int warp_index(int tid) { return __shfl_sync(0xffffffffu, tid >> 5, 0); }
__device__ __forceinline__ void cta_sync() { asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory"); }
__device__ __forceinline__ void cta_join() { asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory"); }

// floor(a * c / G) without an integer divide: the divide subroutines run from a cold instruction
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p) --q;
  else if ((q + 1) * G <= p) ++q;
  return q;
}

// a x (b.lo, b.lo) and a x (b.hi, b.hi): the broadcast folds into the HMUL2 operand
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

// A stuck count must stop the run (a trap shows at once in the log) instead of hanging it.
__device__ __forceinline__ void spin_until_ge(const int* p, int target) {
  for (int n = 0; ld_acquire(p) < target; ++n) {
    if (n == 4000000) __trap();
    __nanosleep(32);
  }
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
// A TMA copy into shared memory that completes `bar`.
__device__ __forceinline__ void mbar_expect(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
// Bulk copy into shared memory completing `bar`, from a producer's single lane; under elect.sync (always
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint64_t* bar, bool evict_first) {
  uint32_t e;
  asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0x1;\nselp.u32 %0, 1, 0, P;\n}\n" : "=r"(e));
  if (!e) return;
  if (evict_first)
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                 ::"r"(dst), "l"(src), "r"(bytes), "r"(smem_u32(bar)), MOE_L2_EVICT_FIRST : "memory");
  else
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 ::"r"(dst), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}

// Launch parity, as a volatile load: a plain S.gen load is loop-invariant and would stay live in a
__device__ __forceinline__ int launch_gen(const Smem& S) {
  int v;
  asm volatile("ld.volatile.shared.s32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.gen)));
  return v;
}
__device__ __forceinline__ int* flag_rows(const Params& p, const Smem& S) { return p.flags + F_XR + launch_gen(S) * F_XRS; }
__device__ __forceinline__ int flag_done_a(const Smem& S) { return F_DA + launch_gen(S) * (JMAX * 16); }
__device__ __forceinline__ int* flag_q(const Params& p, const Smem& S) { return p.flags + F_Q + launch_gen(S) * 16; }

// Decode one word of 8 E2M1 codes (s = C q, C applied by weight repacking) into 4 bf16x2 registers:
__device__ __forceinline__ void decode_codes(uint32_t s, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t a = s * 2u, c = s * 8u, b = s >> 3;
  uint32_t t;
  r0 = s & M;
  r1 = c & M;
  asm("lop3.b32 %0, %1, %2, 0x81C081C0, 0x28;" : "=r"(r2) : "r"(a), "r"(b));
  asm("lop3.b32 %0, %1, %2, 0x040E040E, 0x28;" : "=r"(t) : "r"(a), "r"(b));
  r3 = t * 32u;
}

// Routing: every CTA redundantly builds the same per-expert entry lists, job table and job row bases.
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = warp_index(tid);
  const int E = p.M * TOP_K;
  const int CH = ((E + NT - 1) / NT) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  constexpr int KPT = (EMAX + NT - 1) / NT;  // CH <= 32 KPT
  int e[KPT];
  unsigned peers[KPT];
  S.wc[warp][lane] = 0;
#pragma unroll
  for (int k = 0; k < KPT; ++k) {  // all loads first
    const int i = i0 + k * 32 + lane;
    const int v = i < i1 ? __ldg(p.topk_ids + i) - p.lo : -1;
    e[k] = (v >= 0 && v < p.nloc) ? v : -1;
  }
  __syncwarp();
#pragma unroll
  for (int k = 0; k < KPT; ++k) {
    if (i0 + k * 32 < i1) {  // warp-uniform
      peers[k] = __match_any_sync(0xffffffffu, e[k]);
      if (e[k] >= 0 && lane == __ffs(peers[k]) - 1) S.wc[warp][e[k]] += __popc(peers[k]);
      const int i = i0 + k * 32 + lane;
      if (i < i1) S.eid[i] = (signed char)e[k];
      __syncwarp();
    }
  }
  cta_sync();
  if (warp == 0) {
    int c[NW];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
    const int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
    // split experts first, then whole ones; expert order within each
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
    // padded-row base of every job in xA / xB
    const int nj = nfTot + nsTot;
    int carry = 0;
    for (int j0 = 0; j0 < nj; j0 += 32) {
      const int j = j0 + lane;
      const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
      int jin = v;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, jin, d); if (lane >= d) jin += t; }
      if (j < nj) S.jrow[j] = carry + jin - v;
      carry += __shfl_sync(0xffffffffu, jin, 31);
    }
    if (lane == 0) S.jrow[nj] = carry;
    // Phase tails. With few jobs, whole units leave many CTAs idle at the end of a phase: the last
    int big = -1;
    for (int j0 = 0; j0 < nj; j0 += 32) {
      const unsigned b = __ballot_sync(0xffffffffu, j0 + lane < nj && S.jC[j0 + lane] > QMAX_T);
      if (b) big = j0 + 31 - __clz((int)b);
    }
    if (lane == 0) {
      const int G = gridDim.x, NA = nj << 5, NU = nj << 4;
      auto quarter = [&](int units, int ubl) {
        if (nj > 16) return 0;
        int r = units;
        while (r >= G) r -= G;
        return (r > 0 && 4 * r <= 3 * G && ((units - r) >> ubl) > big) ? r : 0;
      };
      // M <= 32: phase B as K-shares, never quarters; every unit shared when they fit one wave
      const bool small = !MOE_PF && p.M <= 32;
      const int aQ = quarter(NA, 5), bQ = small ? 0 : quarter(NU, 4);
      const int bT = bQ ? 0 : min(small && NU <= G ? NU : NU >> KS_LOG, 500);
      S.aW = NA - aQ; S.aQ = aQ; S.bW = NU - bQ - bT; S.bQ = bQ; S.bT = bT;
      // Zipper only without quarters (the quarter rule takes the last units in job order) and when the
      S.zip = (aQ == 0 && nj > 16 && S.jC[0] > 3 * 8) ? 1 : 0;
    }
    __syncwarp();
  }
  cta_sync();
#pragma unroll
  for (int k = 0; k < KPT; ++k) {
    if (i0 + k * 32 < i1) {  // warp-uniform
      const int i = i0 + k * 32 + lane;
      if (e[k] >= 0) {
        const int q = S.wc[warp][e[k]] + __popc(peers[k] & ((1u << lane) - 1u));
        S.ent[q] = (short)i;
        S.pos[i] = (short)q;
      } else if (i < i1) {
        S.pos[i] = -1;
      }
      __syncwarp();
      if (e[k] >= 0 && lane == __ffs(peers[k]) - 1) S.wc[warp][e[k]] += __popc(peers[k]);
      __syncwarp();
    }
  }
  cta_sync();
}

// wgmma with A from registers and B from shared memory, for each n-tile count. mma0 starts the
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }

#define MOE_D4(i, a, b, c, e) "%" #a ", %" #b ", %" #c ", %" #e
#define MOE_D1 MOE_D4(0, 0, 1, 2, 3)
#define MOE_D2 MOE_D1 ", " MOE_D4(1, 4, 5, 6, 7)
#define MOE_D3 MOE_D2 ", " MOE_D4(2, 8, 9, 10, 11)
#define MOE_D4_ MOE_D3 ", " MOE_D4(3, 12, 13, 14, 15)
#define MOE_D5 MOE_D4_ ", " MOE_D4(4, 16, 17, 18, 19)
#define MOE_D6 MOE_D5 ", " MOE_D4(5, 20, 21, 22, 23)
#define MOE_D7 MOE_D6 ", " MOE_D4(6, 24, 25, 26, 27)
#define MOE_D8 MOE_D7 ", " MOE_D4(7, 28, 29, 30, 31)
#define MOE_O(C, i) C(d[i][0]), C(d[i][1]), C(d[i][2]), C(d[i][3])
#define MOE_O1(C) MOE_O(C, 0)
#define MOE_O2(C) MOE_O1(C), MOE_O(C, 1)
#define MOE_O3(C) MOE_O2(C), MOE_O(C, 2)
#define MOE_O4(C) MOE_O3(C), MOE_O(C, 3)
#define MOE_O5(C) MOE_O4(C), MOE_O(C, 4)
#define MOE_O6(C) MOE_O5(C), MOE_O(C, 5)
#define MOE_O7(C) MOE_O6(C), MOE_O(C, 6)
#define MOE_O8(C) MOE_O7(C), MOE_O(C, 7)
#define MOE_WGMMA(NTT, N, DREGS, FIRST, A0, A1, A2, A3, DESC)                                                       \
  template <> struct Wgmma<NTT> {                                                                                    \
    static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2,       \
                                                uint32_t a3, uint64_t desc) {                                        \
      asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" DREGS "}, {%" #A0 ", %" #A1 ", %" #A2 \
                   ", %" #A3 "}, %" #DESC ", 0, 1, 1, 0;\n"                                                          \
                   : FIRST("=f") : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));                                   \
    }                                                                                                                \
    static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2,        \
                                               uint32_t a3, uint64_t desc) {                                         \
      asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" DREGS "}, {%" #A0 ", %" #A1 ", %" #A2 \
                   ", %" #A3 "}, %" #DESC ", 1, 1, 1, 0;\n"                                                          \
                   : FIRST("+f") : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));                                   \
    }                                                                                                                \
  }
template <int NTT> struct Wgmma;
MOE_WGMMA(1, 8, MOE_D1, MOE_O1, 4, 5, 6, 7, 8);
MOE_WGMMA(2, 16, MOE_D2, MOE_O2, 8, 9, 10, 11, 12);
MOE_WGMMA(3, 24, MOE_D3, MOE_O3, 12, 13, 14, 15, 16);
MOE_WGMMA(4, 32, MOE_D4_, MOE_O4, 16, 17, 18, 19, 20);
MOE_WGMMA(5, 40, MOE_D5, MOE_O5, 20, 21, 22, 23, 24);
MOE_WGMMA(6, 48, MOE_D6, MOE_O6, 24, 25, 26, 27, 28);
MOE_WGMMA(7, 56, MOE_D7, MOE_O7, 28, 29, 30, 31, 32);
MOE_WGMMA(8, 64, MOE_D8, MOE_O8, 32, 33, 34, 35, 36);
#if MOE_PF
#define MOE_D9 MOE_D8 ", " MOE_D4(8, 32, 33, 34, 35)
#define MOE_D10 MOE_D9 ", " MOE_D4(9, 36, 37, 38, 39)
#define MOE_D11 MOE_D10 ", " MOE_D4(10, 40, 41, 42, 43)
#define MOE_D12 MOE_D11 ", " MOE_D4(11, 44, 45, 46, 47)
#define MOE_D13 MOE_D12 ", " MOE_D4(12, 48, 49, 50, 51)
#define MOE_D14 MOE_D13 ", " MOE_D4(13, 52, 53, 54, 55)
#define MOE_D15 MOE_D14 ", " MOE_D4(14, 56, 57, 58, 59)
#define MOE_D16 MOE_D15 ", " MOE_D4(15, 60, 61, 62, 63)
#define MOE_O9(C) MOE_O8(C), MOE_O(C, 8)
#define MOE_O10(C) MOE_O9(C), MOE_O(C, 9)
#define MOE_O11(C) MOE_O10(C), MOE_O(C, 10)
#define MOE_O12(C) MOE_O11(C), MOE_O(C, 11)
#define MOE_O13(C) MOE_O12(C), MOE_O(C, 12)
#define MOE_O14(C) MOE_O13(C), MOE_O(C, 13)
#define MOE_O15(C) MOE_O14(C), MOE_O(C, 14)
#define MOE_O16(C) MOE_O15(C), MOE_O(C, 15)
MOE_WGMMA(9, 72, MOE_D9, MOE_O9, 36, 37, 38, 39, 40);
MOE_WGMMA(10, 80, MOE_D10, MOE_O10, 40, 41, 42, 43, 44);
MOE_WGMMA(11, 88, MOE_D11, MOE_O11, 44, 45, 46, 47, 48);
MOE_WGMMA(12, 96, MOE_D12, MOE_O12, 48, 49, 50, 51, 52);
MOE_WGMMA(13, 104, MOE_D13, MOE_O13, 52, 53, 54, 55, 56);
MOE_WGMMA(14, 112, MOE_D14, MOE_O14, 56, 57, 58, 59, 60);
MOE_WGMMA(15, 120, MOE_D15, MOE_O15, 60, 61, 62, 63, 64);
MOE_WGMMA(16, 128, MOE_D16, MOE_O16, 64, 65, 66, 67, 68);
#endif

// Item = (phase, unit, stage range, K-share slot or quarter), claimed in order by the weights
struct Item {
  int pb, u, s0, s1, slot, q;
  __device__ __forceinline__ explicit Item(int d)
      : pb((d >> 30) & 1), u((d >> 9) & 4095), s0((d >> 5) & 15), s1(d & 31) {
    const int v = (d >> 21) & 511;
    slot = v > 0 && v < QSLOT ? v - 1 : -1;
    q = v >= QSLOT ? v - QSLOT : -1;
  }
};
// Order: phase A whole units, A quarters, phase B whole units, B quarters, B K-shares.
__device__ __forceinline__ int item_at(int c, const Smem& S) {
  const int aW = S.aW, aQ = S.aQ, bW = S.bW, bQ = S.bQ, bT = S.bT;
  if (c < aW) {
    if (!S.zip) return (c << 9) | 16;
    const int nj = S.njF + S.njS, k = c >> 6, sub = c & 63;
    if (2 * k + 1 >= nj) return ((((k << 5) | (c - (k << 6))) << 9) | 16);  // odd middle job, whole
    return (((((sub & 1) ? nj - 1 - k : k) << 5) | (sub >> 1)) << 9) | 16;
  }
  c -= aW;
  if (c < aQ * 4) return ((QSLOT + (c & 3)) << 21) | ((aW + (c >> 2)) << 9) | 4;
  c -= aQ * 4;
  if (c < bW) return (1 << 30) | (c << 9) | 16;
  c -= bW;
  if (c < bQ * 4) return (1 << 30) | ((QSLOT + (c & 3)) << 21) | ((bW + (c >> 2)) << 9) | 4;
  c -= bQ * 4;
  if (c >= bT << KS_LOG) return -1;
  const int sh = (1 << KS_LOG) - 1, sl = 16 >> KS_LOG;
  const int s0 = (sh - (c & sh)) * sl;
  return (1 << 30) | (((c >> KS_LOG) + 1) << 21) | ((bW + (c >> KS_LOG)) << 9) | (s0 << 5) | (s0 + sl);
}
// Every CTA takes item blockIdx.x first without a claim (no round trip before the first copy); later claims number from gridDim.x.
__device__ __forceinline__ int claim(const Params& p, const Smem& S) { return atomicAdd(flag_q(p, S), 1) + (int)gridDim.x; }

// Streams every claimed stage's weights through the weight ring (TMA from lane 0); claims the next item late.
__device__ void weights_producer(const Params& p, Smem& S, unsigned char* ring) {
  cta_join();  // routing tables are ready
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0, qn = 0;
  uint32_t wph = 0;
  bool tail_zeroed = false;
  int d = item_at((int)blockIdx.x, S);
#pragma unroll 1
  for (;;) {
    S.qd[qn & 3] = d;
    mbar_arrive1(S.bars + BQ + (qn & 3));
    ++qn;
    if (d < 0) break;
    const Item it(d);
    const int ubl = it.pb ? 4 : 5;  // log2 of units per job
    const int j = it.u >> ubl, ub = it.u & ((1 << ubl) - 1);
#if MOE_PF
    const unsigned char* base = (it.pb ? p.wB : p.wA) + S.wof[it.pb][S.jE[j]];  // the slot's expert
    const size_t ue = (size_t)ub * 16;
#else
    const unsigned char* base = it.pb ? p.wB : p.wA;
    const size_t ue = (size_t)((S.jE[j] << ubl) + ub) * 16;
#endif
    const int cst = it.q >= 0 ? it.s0 : max(it.s0, it.s1 - (it.pb ? 3 : 15));
    if (it.slot >= 0 && !tail_zeroed) {
      spin_until_ge(flag_q(p, S) + 1, (int)gridDim.x);
      tail_zeroed = true;
    }
    int nc = 0;
#pragma unroll 1
    for (int st = it.s0; st < it.s1; ++st, ++n) {
      if (n >= WGS_NS) mbar_wait(S.bars + BW_E + ws, wph ^ 1);
      // In small launches stage n is issued only once stage n - 2 has landed: no 3-stage burst.
      if (n >= 2 && p.M <= 64) { const int pn = n - 2; mbar_wait(S.bars + BW_F + pn % WGS_NS, (uint32_t)(pn / WGS_NS) & 1u); }
      uint64_t* bar = S.bars + BW_F + ws;
      mbar_expect(bar, WGS_STG);
      if (it.q < 0) {
        const unsigned char* src = base + (ue + st) * (size_t)WGS_STG;
        bulk_g2s(smem_u32(ring + ws * RING_SLOT), src, WGS_STG, bar, true);
      } else {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const unsigned char* src = base + (ue + 4 * st + w) * (size_t)WGS_STG + it.q * WGS_PIECE;
          bulk_g2s(smem_u32(ring + ws * RING_SLOT + w * WGS_PIECE), src, WGS_PIECE, bar, true);
        }
      }
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
      if (st == cst) nc = claim(p, S);
    }
    d = item_at(nc, S);
  }
}

// Streams every claimed stage's x slice through the x ring; phase B waits for the published phase A units.
__device__ void x_producer(const Params& p, Smem& S, unsigned char* ring) {
  cta_join();  // routing tables are ready
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * RING_SLOT;
  int xs = 0, n = 0;
  uint32_t xph = 0;
  int curj = -1, curp = -1, npad = 8;
  const __nv_bfloat16* jb = p.xA;
#pragma unroll 1
  for (int qn = 0;; ++qn) {
    mbar_wait(S.bars + BQ + (qn & 3), (uint32_t)(qn >> 2) & 1u);
    const int d = *reinterpret_cast<volatile const int*>(&S.qd[qn & 3]);
    if (d < 0) break;
    const Item it(d);
    const int j = it.u >> (it.pb ? 4 : 5);
    if (j != curj || it.pb != curp) {
      curj = j; curp = it.pb;
      npad = ((S.jC[j] + 7) >> 3) << 3;
      jb = (it.pb ? p.xB : p.xA) + (size_t)S.jrow[j] * HD;
      if (!it.pb) spin_until_ge(flag_rows(p, S) + j, npad);
    }
#pragma unroll 1
    for (int st = it.s0; st < it.s1; ++st, ++n) {
      // a quarter item's stage st holds K stages 4 st .. 4 st + 3, one per warpgroup
      const int k0 = it.q >= 0 ? 4 * st : st, nk = it.q >= 0 ? 4 : 1;
      // phase B stage k reads columns 256 k .. +255: 2 phase A units wrote them, 4 counts each
      if (it.pb) {
        for (int k = k0; k < k0 + nk; ++k)
          spin_until_ge(p.flags + flag_done_a(S) + j * 16 + k, 8);
      }
      if (n >= WGS_NX) mbar_wait(S.bars + BX_E + xs, xph ^ 1);
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)(npad * nk) * 512u;
      mbar_expect(bar, bytes);
      bulk_g2s(smem_u32(xring + xs * WGS_XS), jb + (size_t)k0 * npad * 256, bytes, bar, false);
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
}

// Release ring entries: (count, flag offset). A whole unit counts 4, a quarter or a K-share 1;
constexpr int REL_END = -1;

// full slots (TMA), empty slots (one arrival per warp), x slots likewise, the release ring, the item ring
__device__ __forceinline__ void init_bars(Smem& S) {
  for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
  for (int k = 0; k < 4; ++k) { mbar_init(S.bars + RW_F + k, NT); mbar_init(S.bars + RW_E + k, 1); }
  for (int k = 0; k < 4; ++k) mbar_init(S.bars + BQ + k, 1);
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

// Zeroes this CTA's share of the K-share rows, then publishes the units the compute threads hand it.
__device__ void release_warp(const Params& p, Smem& S) {
  if ((threadIdx.x & 31) == 0) {
    // Launch parity: the counter wraps at 2 G and every CTA bumps it once at its start, so it reads
    S.gen = atomicInc(reinterpret_cast<unsigned*>(p.flags + F_EXIT), 2u * gridDim.x - 1u) >= gridDim.x ? 1 : 0;
  }
  cta_join();
  {
    const int lane = threadIdx.x & 31, nj = S.njF + S.njS, T = S.bT, W = S.bW;
    const float rG = __fdividef(1.f, (float)gridDim.x);
    if (lane == 0) {
      const int R = S.jrow[nj];
      const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
      int jj = 0;
      for (int q = q0; q < q1;) {
        while (S.jrow[jj + 1] <= q) ++jj;
        const int e = min(q1, S.jrow[jj + 1]);
        red_release_add(flag_rows(p, S) + jj, e - q);
        q = e;
      }
    }
    __syncwarp();
    const int t0 = muldiv_g(T, blockIdx.x, gridDim.x, rG), t1 = muldiv_g(T, blockIdx.x + 1, gridDim.x, rG);
    for (int ti = t0; ti < t1; ++ti) {
      const int u = W + ti, j = u >> 4, ub = u & 15, cnt = S.jC[j], jst = S.jS[j];
      for (int tk = 0; tk < cnt; ++tk) {
        float4* b = reinterpret_cast<float4*>(p.ybuf + ((size_t)(jst + tk) * HD + ub * 256));
        b[lane * 2] = make_float4(0.f, 0.f, 0.f, 0.f);
        b[lane * 2 + 1] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    __syncwarp();
    if (lane == 0) {
      __threadfence();
      atomicAdd(flag_q(p, S) + 1, 1);
    }
    __syncwarp();
  }
  if ((threadIdx.x & 31) != 0) return;
#pragma unroll 1
  for (int n = 0;; ++n) {
    const int r = n % 4;
    mbar_wait(S.bars + RW_F + r, (uint32_t)(n / 4) & 1u);
    const int cnt = S.rwq[2 * r], off = S.rwq[2 * r + 1];
    mbar_arrive1(S.bars + RW_E + r);
    if (cnt == REL_END) break;
    red_release_add(p.flags + off, cnt);
  }
}

// Phase A's x gather: this CTA's share of the jobs' rows into xA (wgmma B layout). Padding rows are counted, not written.
__device__ void gather_x(const Params& p, Smem& S) {
  const int tid = threadIdx.x, nj = S.njF + S.njS;
  const int R = S.jrow[nj];
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;
  // A batch's row loads first, then its stores: the next row's load cannot pass a store that may
  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
  constexpr int GB = 8;
  for (int qb = q0; qb < q1; qb += GB) {
    uint4 v[GB];
    uint4* d[GB];
#pragma unroll
    for (int k = 0; k < GB; ++k) {
      const int q = qb + k;
      d[k] = nullptr;
      if (q < q1) {
        while (S.jrow[j + 1] <= q) ++j;
        const int r = q - S.jrow[j], cnt = S.jC[j];
        if (r < cnt) {
          const int ntt = (cnt + 7) >> 3;
          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
          // k8 group G of a stage holds the bf16 pairs at stage offsets 2 B(G) + 64 t
          const int G = tid & 31;
          const int en = S.ent[S.jS[j] + r];
          const int xr = p.route_rows ? __ldg(p.route_tok + en) : en >> 3;
          const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)xr * HD + (tid >> 5) * 256)
                                 + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
          v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) *d[k] = v[k];
  }
  // The x producer reads these rows with TMA (async proxy): order the generic stores first.
  asm volatile("fence.proxy.async.global;\n" ::: "memory");
  // The release warp publishes these rows after the kernel's cta_join.
}

// Epilogues of one item, one thread: d[nt] holds rows g (gate / down row n0) and g + 8 (up / n0 + 8)
__device__ __forceinline__ void st_pred_bf16(__nv_bfloat16* a, float v, int pred, uint64_t pol) {
  const unsigned short h = __bfloat16_as_ushort(__float2bfloat16(v));
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %3, 0;\n @p st.global.L2::cache_hint.b16 [%0], %1, %2;\n}\n"
               ::"l"(a), "h"(h), "l"(pol), "r"(pred) : "memory");
}
__device__ __forceinline__ void st_pred_f32(float* a, float v, int pred, uint64_t pol) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %3, 0;\n @p st.global.L2::cache_hint.b32 [%0], %1, %2;\n}\n"
               ::"l"(a), "f"(v), "l"(pol), "r"(pred) : "memory");
}
__device__ __forceinline__ void red_pred_f32(float* a, float v, int pred) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %2, 0;\n @p red.global.add.f32 [%0], %1;\n}\n"
               ::"l"(a), "f"(v), "r"(pred) : "memory");
}
template <int NTT>
__device__ __forceinline__ void epi_swiglu(const Params& p, const Smem& S, int j, int r16, const float (&d)[WGS_NT][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], e = S.jE[j];
  // SwiGLU straight into xB: phase B's per-stage wgmma B layout. Token tk = 8 nt + 2 t + h lands at
  const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
  const float gsc = S.gsq[e] * TWO62;
  const uint64_t pol = MOE_L2_EVICT_LAST ^ (uint64_t)p.zero;
  __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7) + (size_t)((col >> 8) * ntt * 32 + ((col & 255) >> 3)) * 64 + 2 * t * 8;
  const int lim = cnt - 2 * t;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      // BF16 gate / up as stock's Marlin output feeds silu_and_mul (activation.cuh).
      const float gt = __bfloat162float(__float2bfloat16_rn(d[nt][h] * gsc));
      const float up = __bfloat162float(__float2bfloat16_rn(d[nt][2 + h] * gsc));
      const float sg = __bfloat162float(__float2bfloat16_rn(__fdividef(gt, 1.f + __expf(-gt))));  // stock act_and_mul, fast math
      st_pred_bf16(xb + nt * 2048 + h * 8, sg * up, (nt * 8 + h) < lim, pol);
    }
  }
}
// Stores the down output times the global scale, in FP32; `SHARE` adds into rows that several K-shares
template <bool SHARE, int NTT>
__device__ __forceinline__ void epi_down(const Params& p, const Smem& S, int j, int r16, const float (&d)[WGS_NT][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], n0 = r16 * 16 + g;
  const float gsc = S.gsq[NUM_LOCAL_MAX + S.jE[j]] * TWO62;
  const uint64_t pol = MOE_L2_EVICT_LAST ^ (uint64_t)p.zero;
  float* y = p.ybuf + (size_t)(jst + 2 * t) * HD + n0;
  const int lim = cnt - 2 * t;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int ok = (nt * 8 + h) < lim;
      float* yy = y + (nt * 8 + h) * HD;
      if constexpr (SHARE) {
        red_pred_f32(yy, d[nt][h] * gsc, ok);
        red_pred_f32(yy + 8, d[nt][2 + h] * gsc, ok);
      } else {
        st_pred_f32(yy, d[nt][h] * gsc, ok, pol);
        st_pred_f32(yy + 8, d[nt][2 + h] * gsc, ok, pol);
      }
    }
  }
}

// One item on NTT n-tiles: accumulate stages [s0, s1), then run the epilogue and hand the unit over.
template <bool PB, int NTT, bool QA>
__device__ __forceinline__ void run_item(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                         int q, int& seq, int& rwn) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = warp_index(tid);
  const int wg = warp >> 2, wp = warp & 3;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k4 = 4u + p.zero;
  const uint32_t xring_s = smem_u32(ring + WGS_NS * RING_SLOT);
  float d[WGS_NT][4];
  // k16 steps per commit group: the whole function shares one register budget (96 at 608 threads,
  constexpr int GS = MOE_PF ? 1 : 2;
  uint32_t af[2][GS][4];
  int prev = -1;
  constexpr bool qa = QA;
  static_assert(!QA || NTT <= 2, "a quarter's x slot holds 4 K stages of at most 2 n-tiles");
  // A quarter's x slot holds 4 K stages of NTT n-tiles (4096 B each): warpgroup wg reads stage wg.
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096) + (uint64_t)(qa ? wg * NTT * 256 : 0);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    mbar_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u);
    const unsigned char* pc = pc0 + ws * RING_SLOT;
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
    // Scales: 12 values in the high 6 bits of a word and a half, the other 4 spread over their low 2
    uint32_t sgs[4];
    {
      const int tt = wp * 32 + lane;
      const uint32_t W = *reinterpret_cast<const uint32_t*>(pc + 8192 + tt * 4);
      const uint32_t H = static_cast<uint32_t>(*reinterpret_cast<const unsigned short*>(pc + 8192 + 512 + tt * 2));
      const uint32_t X = W & 0xFCFCFCFCu, Hm = H & 0xFCFCu;
      const uint32_t p6 = (W & 0x00030303u) * 0x04104000u;
      const uint32_t p7 = ((H & 0x0303u) | (W & 0x03000000u)) * 0x10400004u;
      sgs[0] = __byte_perm(X, 0u, 0x4140u) * k4 + 0x60006000u;
      sgs[1] = __byte_perm(X, 0u, 0x4342u) * k4 + 0x60006000u;
      sgs[2] = __byte_perm(Hm, 0u, 0x4140u) * k4 + 0x60006000u;
      sgs[3] = __byte_perm(p6, p7, 0x0703u) * k4 + 0x60006000u;
    }
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
      } else if (lane == 0) {
        mbar_arrive1(S.bars + BW_E + ws);
      }
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = lg * (4 / GS) + h;  // commit group index in the stage
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          const int js = h * GS + jj;      // k16 step within the load group
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          decode_codes(q, r0, r1, r2, r3);
          const uint32_t sgp = sgs[js];
          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);
          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);
        }
        if (lg == 0 && h == 0) mbar_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u);
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            Wgmma<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          else
            Wgmma<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
                            xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
        }
        wg_commit();
        wg_wait<1>();
        if (ci == 0 && prev >= 0) {
          if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
          prev = -1;
        }
      }
    }
    prev = xs;
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  wg_wait<0>();
  // Before the index math below: placed after it, ptxas gives every stage loop 2 more instructions.
  if (!qa && lane == 0) mbar_arrive1(S.bars + BX_E + prev);
  const int j = u >> UBL, ub = u & ((1 << UBL) - 1);
  const bool share = PB && slot >= 0;
  if (qa) {
    // The last x slot is the scratch: nothing reads it once every warpgroup's wgmmas retired, and
    float* red = reinterpret_cast<float*>(ring + WGS_NS * RING_SLOT + prev * WGS_XS);
    const int tw = tid & 127;
    cta_sync();
    if (wg > 0) {
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) red[((wg - 1) * NTT * 4 + nt * 4 + k) * 128 + tw] = d[nt][k];
    }
    cta_sync();
    if (wg == 0) {
#pragma unroll
      for (int w = 1; w < 4; ++w)
#pragma unroll
        for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
          for (int k = 0; k < 4; ++k) d[nt][k] += red[((w - 1) * NTT * 4 + nt * 4 + k) * 128 + tw];
      const int r16 = ub * 16 + q * 4 + wp;
      if constexpr (!PB) epi_swiglu<NTT>(p, S, j, r16, d);
      else epi_down<false, NTT>(p, S, j, r16, d);
    }
    // generic-proxy accesses of the slot before the TMA (async proxy) refills it
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
  } else {
    const int r16 = ub * 16 + wg * 4 + wp;
    if constexpr (!PB) epi_swiglu<NTT>(p, S, j, r16, d);
    else if (share) epi_down<true, NTT>(p, S, j, r16, d);
    else epi_down<false, NTT>(p, S, j, r16, d);
  }
  // Phase A's xB rows feed phase B's TMA (async proxy) in other CTAs.
  if constexpr (!PB) asm volatile("fence.proxy.async.global;\n" ::: "memory");
  // Every thread arrives after its own stores; the release warp publishes the unit.
  const int r = rwn % 4;
  mbar_wait(S.bars + RW_E + r, ((uint32_t)(rwn / 4) & 1u) ^ 1u);
  if (tid == 0) {
    S.rwq[2 * r] = qa || share ? 1 : 4;
    S.rwq[2 * r + 1] = PB ? F_CE + launch_gen(S) * 32 + S.jE[j] : flag_done_a(S) + j * 16 + (ub >> 1);
  }
  mbar_arrive1(S.bars + RW_F + r);
  ++rwn;
}

// Items of one phase, in claim order: whole units and K-shares (QL false), then quarters (QL true).
template <bool PB, bool QL>
__device__ __forceinline__ void run_phase(const Params& p, Smem& S, unsigned char* ring, int& seq, int& rwn, int& qn) {
  // __forceinline__: outlined by NVVM when it grows, a CALL makes ptxas serialize every wgmma (C7510).
  constexpr int UBL = PB ? 4 : 5;
#pragma unroll 1
  for (;;) {
    mbar_wait(S.bars + BQ + (qn & 3), (uint32_t)(qn >> 2) & 1u);
    const int d = *reinterpret_cast<volatile const int*>(&S.qd[qn & 3]);
    if (d < 0 || ((d >> 30) & 1) != (int)PB) break;
    const Item it(d);
    if ((it.q >= 0) != QL) break;
    ++qn;
    const int ntt = (S.jC[it.u >> UBL] + 7) >> 3;
    if constexpr (QL) {
      if (MOE_MAXNT == 1 || ntt == 1) run_item<PB, 1, true>(p, S, ring, it.u, it.s0, it.s1, -1, it.q, seq, rwn);
      else run_item<PB, 2, true>(p, S, ring, it.u, it.s0, it.s1, -1, it.q, seq, rwn);
    } else if constexpr (MOE_MAXNT == 1) {
      run_item<PB, 1, false>(p, S, ring, it.u, it.s0, it.s1, it.slot, -1, seq, rwn);
    } else if constexpr (MOE_MAXNT == 4) {
      switch (ntt) {
        case 1: run_item<PB, 1, false>(p, S, ring, it.u, it.s0, it.s1, it.slot, -1, seq, rwn); break;
        case 2: run_item<PB, 2, false>(p, S, ring, it.u, it.s0, it.s1, it.slot, -1, seq, rwn); break;
        case 3: run_item<PB, 3, false>(p, S, ring, it.u, it.s0, it.s1, it.slot, -1, seq, rwn); break;
        default: run_item<PB, 4, false>(p, S, ring, it.u, it.s0, it.s1, it.slot, -1, seq, rwn); break;
      }
    } else {
      switch (ntt) {
        case 1: run_item<PB, 1, false>(p, S, ring, it.u, it.s0, it.s1, it.slot, -1, seq, rwn); break;
        case 2: run_item<PB, 2, false>(p, S, ring, it.u, it.s0, it.s1, it.slot, -1, seq, rwn); break;
        case 3: run_item<PB, 3, false>(p, S, ring, it.u, it.s0, it.s1, it.slot, -1, seq, rwn); break;
        case 4: run_item<PB, 4, false>(p, S, ring, it.u, it.s0, it.s1, it.slot, -1, seq, rwn); break;
        case 5: run_item<PB, 5, false>(p, S, ring, it.u, it.s0, it.s1, it.slot, -1, seq, rwn); break;
        case 6: run_item<PB, 6, false>(p, S, ring, it.u, it.s0, it.s1, it.slot, -1, seq, rwn); break;
        case 7: run_item<PB, 7, false>(p, S, ring, it.u, it.s0, it.s1, it.slot, -1, seq, rwn); break;
#if MOE_PF
        case 8: run_item<PB, 8, false>(p, S, ring, it.u, it.s0, it.s1, it.slot, -1, seq, rwn); break;
        case 9: run_item<PB, 9, false>(p, S, ring, it.u, it.s0, it.s1, it.slot, -1, seq, rwn); break;
        case 10: run_item<PB, 10, false>(p, S, ring, it.u, it.s0, it.s1, it.slot, -1, seq, rwn); break;
        case 11: run_item<PB, 11, false>(p, S, ring, it.u, it.s0, it.s1, it.slot, -1, seq, rwn); break;
        case 12: run_item<PB, 12, false>(p, S, ring, it.u, it.s0, it.s1, it.slot, -1, seq, rwn); break;
        case 13: run_item<PB, 13, false>(p, S, ring, it.u, it.s0, it.s1, it.slot, -1, seq, rwn); break;
        case 14: run_item<PB, 14, false>(p, S, ring, it.u, it.s0, it.s1, it.slot, -1, seq, rwn); break;
        case 15: run_item<PB, 15, false>(p, S, ring, it.u, it.s0, it.s1, it.slot, -1, seq, rwn); break;
        default: run_item<PB, 16, false>(p, S, ring, it.u, it.s0, it.s1, it.slot, -1, seq, rwn); break;
#else
        default: run_item<PB, 8, false>(p, S, ring, it.u, it.s0, it.s1, it.slot, -1, seq, rwn); break;
#endif
      }
    }
  }
}

// The fused all-reduce follows custom all-reduce v2's one-shot push (custom_all_reduce.cuh) on its
__device__ __forceinline__ unsigned char* ar_slot_ptr(const Params& p, unsigned epoch, int dst, int src) {
  return reinterpret_cast<unsigned char*>(p.ar_peers[dst]) + (size_t)((epoch & 1u) * AR_WORLD + src) * p.ar_slot;
}
__device__ __forceinline__ void ar_push(const Params& p, unsigned epoch, int vid, uint4 v) {
  uint32_t* w = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) if (w[i] == 0u) w[i] = 0x8000u;
#pragma unroll
  for (int d = 0; d < AR_WORLD; ++d)
    asm volatile("st.relaxed.sys.global.v4.b32 [%4], {%0, %1, %2, %3};\n"
                 ::"r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(ar_slot_ptr(p, epoch, d, p.ar_rank) + (size_t)vid * 16) : "memory");
}
// Sums this CTA's token rows from every rank once they arrive, then the last CTA flips the epochs.
__device__ __forceinline__ void ar_reduce(const Params& p, const Smem& S, unsigned epoch) {
  const int tid = threadIdx.x;
  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
    const int vid = tk * (HD / 8) + tid;
    uint4 v[AR_WORLD];
    for (int n = 0;; ++n) {
      bool empty = false;
#pragma unroll
      for (int s = 0; s < AR_WORLD; ++s) {
        asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(v[s].x), "=r"(v[s].y), "=r"(v[s].z), "=r"(v[s].w)
                     : "l"(ar_slot_ptr(p, epoch, p.ar_rank, s) + (size_t)vid * 16) : "memory");
        empty |= v[s].x == 0u || v[s].y == 0u || v[s].z == 0u || v[s].w == 0u;
      }
      if (!empty) break;
      // A peer that never pushes must stop the run, as a stuck expert count does.
      if (n == 4000000) __trap();
    }
    uint4 o;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 acc;
#pragma unroll
      for (int s = 0; s < AR_WORLD; ++s) {
        const uint32_t w = (&v[s].x)[i];
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w));
        acc.x = s == 0 ? f.x : acc.x + f.x;
        acc.y = s == 0 ? f.y : acc.y + f.y;
      }
      const __nv_bfloat162 b = __floats2bfloat162_rn(acc.x, acc.y);
      ow[i] = *reinterpret_cast<const uint32_t*>(&b);
    }
    *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
#pragma unroll
    for (int s = 0; s < AR_WORLD; ++s)
      asm volatile("st.global.v4.b32 [%0], {%1, %1, %1, %1};\n" ::"l"(ar_slot_ptr(p, epoch, p.ar_rank, s) + (size_t)vid * 16), "r"(0u) : "memory");
  }
  // Every CTA read the epoch at its start; the next all-reduce on this plane reads it after this
  cta_sync();
  if (tid == 0 && atomicAdd(p.flags + F_Q + S.gen * 16 + F_ARD, 1) == (int)gridDim.x - 1) {
    for (int k = 0; k < p.ar_nblk; ++k) p.ar_counter[k] = epoch ^ 1u;
  }
}

// Two-shot push on the same plane and sentinel rule, for rows past the one-shot size. Column chunk j
constexpr int AR2_V = HD / 8 / AR_WORLD;
static_assert(NT == AR_WORLD * AR2_V, "one thread per (chunk, vector) of a row");
__device__ __forceinline__ void ar_store16(unsigned char* ptr, uint4 v) {
  asm volatile("st.relaxed.sys.global.v4.b32 [%4], {%0, %1, %2, %3};\n"
               ::"r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(ptr) : "memory");
}
__device__ __forceinline__ uint4 ar_wait16(unsigned char* ptr) {
  uint4 v;
  for (int n = 0;; ++n) {
    asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr) : "memory");
    if (v.x != 0u && v.y != 0u && v.z != 0u && v.w != 0u) return v;
    if (n == 4000000) __trap();
  }
}
__device__ __forceinline__ void ar_zero16(unsigned char* ptr) {
  asm volatile("st.global.v4.b32 [%0], {%1, %1, %1, %1};\n" ::"l"(ptr), "r"(0u) : "memory");
}
// Reduce-scatter store of this thread's vector `tid` of row `tk` (chunk tid / AR2_V).
__device__ __noinline__ void ar2_push(const Params& p, unsigned epoch, int tk, int tid, uint4 v) {
  uint32_t* w = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) if (w[i] == 0u) w[i] = 0x8000u;
  const int owner = tid / AR2_V, j = tid % AR2_V;
  ar_store16(ar_slot_ptr(p, epoch, owner, p.ar_rank) + ((size_t)tk * AR2_V + j) * 16, v);
}
__device__ __noinline__ void ar2_reduce(const Params& p, const Smem& S, unsigned epoch) {
  const int tid = threadIdx.x;
  const size_t ag = (size_t)p.M * AR2_V * 16;
  // Owner pass: threads 0..AR2_V-1 sum this rank's chunk of the row.
  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
    if (tid < AR2_V) {
      const size_t off = ((size_t)tk * AR2_V + tid) * 16;
      float acc[8];
#pragma unroll 1
      for (int s = 0; s < AR_WORLD; ++s) {
        const uint4 v = ar_wait16(ar_slot_ptr(p, epoch, p.ar_rank, s) + off);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint32_t w = (&v.x)[i];
          const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w));
          acc[2 * i] = s == 0 ? f.x : acc[2 * i] + f.x;
          acc[2 * i + 1] = s == 0 ? f.y : acc[2 * i + 1] + f.y;
        }
      }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const __nv_bfloat162 b = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<const uint32_t*>(&b);
        if (ow[i] == 0u) ow[i] = 0x8000u;
      }
#pragma unroll
      for (int s = 0; s < AR_WORLD; ++s) ar_zero16(ar_slot_ptr(p, epoch, p.ar_rank, s) + off);
#pragma unroll
      for (int d = 0; d < AR_WORLD; ++d) ar_store16(ar_slot_ptr(p, epoch, d, p.ar_rank) + ag + off, o);
    }
  }
  // Gather pass: thread tid takes vector tid of the row from its owner tid / AR2_V.
  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
    const int owner = tid / AR2_V, j = tid % AR2_V;
    unsigned char* src = ar_slot_ptr(p, epoch, p.ar_rank, owner) + ag + ((size_t)tk * AR2_V + j) * 16;
    uint4 v = ar_wait16(src);
    uint32_t* w = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) if (w[i] == 0x8000u) w[i] = 0u;
    ar_zero16(src);
    *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = v;
  }
  cta_sync();
  if (tid == 0 && atomicAdd(p.flags + F_Q + S.gen * 16 + F_ARD, 1) == (int)gridDim.x - 1) {
    for (int k = 0; k < p.ar_nblk; ++k) p.ar_counter[k] = epoch ^ 1u;
  }
}

// 8 BF16 values of this thread's columns (tid * 8 ..) from 8 floats, as the stores below write them.
__device__ __forceinline__ uint4 pack_bf16x8(const float (&v)[8]) {
  uint4 o;
  uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    __nv_bfloat162 b = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
    ow[i] = *reinterpret_cast<uint32_t*>(&b);
  }
  return o;
}
// This thread's 8 columns of route row q as stock's finalize sees them: the expert output rounded to BF16
__device__ __forceinline__ void load_y8(const Params& p, int q, int tid, float (&y)[8]) {
  const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD) + tid * 2;
  const float4 a = __ldcg(src), b = __ldcg(src + 1);
  uint32_t w0, w1, w2, w3;
  asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3) : "l"(p.normw + tid * 8));
  const float x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  const uint32_t w[4] = {w0, w1, w2, w3};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float xb = __bfloat162float(__float2bfloat16_rn(x[i]));
    const float nw = __uint_as_float((i & 1) ? (w[i >> 1] & 0xFFFF0000u) : (w[i >> 1] << 16));
    y[i] = xb * nw;
  }
}

// Stock's finalize per token: x = bf16(expert output), y = x * norm_w, out = sum_slot (y * rsqrt(mean(y^2) + eps)) * w
#define MOE_AR_ON (MOE_PF ? 0 : p.ar_on)
__device__ __forceinline__ void final_pass(const Params& p, Smem& S, float* red) {
  static_assert(HD == NT * 8, "8 columns per thread");
  const int tid = threadIdx.x;
#if !MOE_PF
  const int lane = tid & 31, warp = warp_index(tid);
#else
  (void)red;
#endif
  // Only scheduling: the next kernel's griddepcontrol.wait still waits for this grid to complete.
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const unsigned epoch = MOE_AR_ON ? *reinterpret_cast<volatile const unsigned*>(p.ar_counter) : 0u;
  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
    int qv[TOP_K];
#pragma unroll
    for (int sl = 0; sl < TOP_K; ++sl) qv[sl] = S.pos[tk * 8 + sl];  // loaded before the wait below
#if !MOE_PF
    float tw[TOP_K];
#pragma unroll
    for (int sl = 0; sl < TOP_K; ++sl) tw[sl] = qv[sl] >= 0 ? __ldg(p.topk_w + tk * 8 + sl) : 0.f;
#endif
    if (tid < 32) {
      // Warp-uniform poll: every lane loads (target 0 without a route) and the warp leaves on one vote.
      const int* cp = p.flags + F_CE + S.gen * 32;
      int target = 0;
      if (tid < TOP_K && S.pos[tk * 8 + tid] >= 0) {
        const int e = S.eid[tk * 8 + tid], tot = S.cnt[e];
        target = 64 * (tot > SK_T ? (tot + FT_T - 1) / FT_T : 1);
        cp += e;
      }
      // A stuck count must stop the run: going on would read partial rows and return wrong output.
      for (int n = 0; !__all_sync(0xffffffffu, ld_acquire(cp) >= target); ++n)
        if (n == 4000000) __trap();
    }
    // Also orders the previous token's reads of red before this token's writes.
    cta_sync();
    if (MOE_PF || (MOE_MAXNT == 8 && p.route_rows)) {
#pragma unroll
      for (int sl = 0; sl < TOP_K; ++sl) {
        if (qv[sl] >= 0) {
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          const float x[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
          *reinterpret_cast<uint4*>(p.out + (size_t)(tk * 8 + sl) * HD + tid * 8) = pack_bf16x8(x);
        }
      }
      continue;
    }
#if !MOE_PF
    float ps[TOP_K];
#pragma unroll
    for (int sl = 0; sl < TOP_K; ++sl) {
      ps[sl] = 0.f;
      if (qv[sl] >= 0) {
        float y[8];
        load_y8(p, qv[sl], tid, y);
        ps[sl] = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3] + y[4] * y[4] + y[5] * y[5] + y[6] * y[6] + y[7] * y[7];
      }
    }
#pragma unroll
    for (int sl = 0; sl < TOP_K; ++sl)
      if (qv[sl] >= 0) {  // uniform over the CTA (one token)
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);
      }
    if (lane == 0) {
#pragma unroll
      for (int sl = 0; sl < TOP_K; ++sl) red[warp * 8 + sl] = ps[sl];
    }
    cta_sync();
    float tsum = 0.f;
    if (lane < TOP_K)
      for (int w = 0; w < NW; ++w) tsum += red[w * 8 + lane];
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
    for (int sl = 0; sl < TOP_K; ++sl) {
      const float ss = __shfl_sync(0xffffffffu, tsum, sl);
      if (qv[sl] >= 0) {
        // mean(y^2): HD is a power of two, so the multiply is the finalize kernel's division.
        const float rstd = rsqrtf(ss * (1.f / HD) + p.eps);
        // A second read of the row (an L2 hit): holding all 8 rows in registers costs the
        float y[8];
        load_y8(p, qv[sl], tid, y);
        // stock: product = (y * rsqrt(var + eps)) * s; acc += product
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] += (y[i] * rstd) * tw[sl];
      }
    }
    if (MOE_AR_ON == 1) ar_push(p, epoch, tk * (HD / 8) + tid, pack_bf16x8(acc));
    else if (MOE_AR_ON == 2) ar2_push(p, epoch, tk, tid, pack_bf16x8(acc));
    else *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = pack_bf16x8(acc);
#endif
  }
  if (MOE_AR_ON == 1) ar_reduce(p, S, epoch);
  else if (MOE_AR_ON == 2) ar2_reduce(p, S, epoch);
}

// A predicated PDL wait, not a branch: a runtime branch here costs the PF build its 112-register
__device__ __forceinline__ void pdl_wait_if(bool c) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %0, 0;\n @p griddepcontrol.wait;\n}\n" ::"r"((int)c) : "memory");
}

__global__ void __launch_bounds__(NTL, 1) moe_kernel(const Params __grid_constant__ p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  unsigned char* ring = smem_raw + ((sizeof(Smem) + 127) / 128) * 128;
  const int tid = threadIdx.x;
  // Global scales come from weight repacking, not from the previous kernel: load them before the
  const bool bal = MOE_PF && p.stg != nullptr;
  if (!bal && tid < 2 * NUM_LOCAL_MAX) S.gsq[tid] = tid < NUM_LOCAL_MAX ? __ldg(p.gsA + tid) : __ldg(p.gsB + tid - NUM_LOCAL_MAX);
  if (tid == NT + 64) init_bars(S);
#if MOE_PF
  // A later route launch of a layer starts only after the previous launch has passed its own wait, so
  const bool early = p.later != 0;
#else
  constexpr bool early = false;
#endif
  // Sorted routes put local ones first, so a launch whose first entry is not local has no work. It is
  pdl_wait_if(!early);
#if MOE_PF
  // A later launch of a layer passed the first launch's wait: the balancing kernels are complete.
  float bal_gs = 0.f;
  int bal_sk = -1;
  if (bal && tid < 2 * NUM_LOCAL_MAX) {
    bal_gs = tid < NUM_LOCAL_MAX ? p.gsA[tid] : p.gsB[tid - NUM_LOCAL_MAX];
    bal_sk = p.stg[tid & (NUM_LOCAL_MAX - 1)];
  }
#endif
  if (p.route_rows && __ldg(p.topk_ids) < 0) {
    pdl_wait_if(early);
    return;
  }
  if (tid >= NT) {
#if MOE_PF
    // The producer warpgroup hands registers to the compute warpgroups: 128 x (96 - 32) = 512 x (112 - 96).
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
#endif
    pdl_wait_if(early);
    if (tid < NT + 32) weights_producer(p, S, ring);
    else if (tid < NT + 64) x_producer(p, S, ring);
#if MOE_PF
    else if (tid < NT + 96) release_warp(p, S);
    else cta_join();
#else
    else release_warp(p, S);
#endif
    return;
  }
#if MOE_PF
  asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
#endif
  // every token row of x into L2, one line per thread iteration; route rows are scattered over x
  for (int li = blockIdx.x * NT + tid; li < (p.route_rows ? 0 : p.M) * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  route(p, S);
  gather_x(p, S);
  pdl_wait_if(early);
#if MOE_PF
  if (tid < 2 * NUM_LOCAL_MAX) {
    const int pb = tid >= NUM_LOCAL_MAX, e = tid & (NUM_LOCAL_MAX - 1);
    const long long unit = (long long)(pb ? 16 : 32) * 16 * WGS_STG;  // bytes of one expert
    S.wof[pb][e] = bal_sk >= 0 ? (long long)((pb ? p.stB : p.stA) - (pb ? p.wB : p.wA)) + bal_sk * unit : e * unit;
    if (bal) S.gsq[tid] = bal_gs;
  }
#endif
  cta_join();
  {
    const int o = 1 - S.gen;
    if (blockIdx.x == 0 && tid == 0) {
      p.flags[F_Q + o * 16 + 1] = 0; p.flags[F_Q + o * 16] = 0; p.flags[F_Q + o * 16 + F_ARD] = 0;
    }
    for (int i = blockIdx.x * NT + tid; i < NUM_LOCAL_MAX + F_XRS + JMAX * 16; i += gridDim.x * NT) {
      if (i < NUM_LOCAL_MAX) p.flags[F_CE + o * 32 + i] = 0;
      else if (i < NUM_LOCAL_MAX + F_XRS) p.flags[F_XR + o * F_XRS + (i - NUM_LOCAL_MAX)] = 0;
      else p.flags[F_DA + o * (JMAX * 16) + (i - NUM_LOCAL_MAX - F_XRS)] = 0;
    }
  }
  int seq = 0, rwn = 0, qn = 0;
  run_phase<false, false>(p, S, ring, seq, rwn, qn);
  run_phase<false, true>(p, S, ring, seq, rwn, qn);
  run_phase<true, false>(p, S, ring, seq, rwn, qn);
  run_phase<true, true>(p, S, ring, seq, rwn, qn);
  {
    const int r = rwn % 4;
    mbar_wait(S.bars + RW_E + r, ((uint32_t)(rwn / 4) & 1u) ^ 1u);
    if (tid == 0) { S.rwq[2 * r] = REL_END; S.rwq[2 * r + 1] = 0; }
    mbar_arrive1(S.bars + RW_F + r);
  }
  final_pass(p, S, reinterpret_cast<float*>(ring));
}

}  // namespace MOE_NS
}  // namespace muse_spark

template <typename T>
inline auto* wgmma_moe_ptr(tvm::ffi::TensorView t) {
  return static_cast<T*>(t.data_ptr());
}

// One launch of at most MMAX tokens. With `route_rows`, the entries are routes sorted by local expert
void MOE_HOST(
    tvm::ffi::TensorView w_a, tvm::ffi::TensorView w_b, tvm::ffi::TensorView gs_a, tvm::ffi::TensorView gs_b,
    tvm::ffi::TensorView norm_weight, tvm::ffi::TensorView scratch_x, tvm::ffi::TensorView scratch_y,
    tvm::ffi::TensorView flags, tvm::ffi::TensorView x, tvm::ffi::TensorView topk_ids, tvm::ffi::TensorView topk_w,
    tvm::ffi::TensorView out, tvm::ffi::TensorView route_tok, int64_t lo, int64_t nloc, double eps, bool route_rows,
    tvm::ffi::TensorView ar_peers, tvm::ffi::TensorView ar_counter, int64_t ar_slot_bytes, int64_t ar_rank, int64_t ar_mode,
    int64_t x_slot, bool later, tvm::ffi::TensorView stage_a, tvm::ffi::TensorView stage_b, tvm::ffi::TensorView slot_stage,
    bool balanced) {
  using namespace host;
  using namespace muse_spark::MOE_NS;

  const int M = static_cast<int>(topk_ids.size(0));
  RuntimeCheck(M > 0 && M <= MMAX, "muse_spark_wgmma_moe: M ", M, " outside 1..", MMAX);
  RuntimeCheck(route_rows ? out.size(0) == M * TOP_K && route_tok.numel() == M * TOP_K : x.size(0) == M && out.size(0) == M,
               "muse_spark_wgmma_moe: x rows ", x.size(0), ", out rows ", out.size(0));
  RuntimeCheck(nloc > 0 && nloc <= NUM_LOCAL_MAX, "muse_spark_wgmma_moe: nloc ", nloc);
  RuntimeCheck(!MOE_PF || route_rows, "muse_spark_wgmma_moe_pf: route launches only");
  RuntimeCheck(MOE_MAXNT == 8 || (!route_rows && M <= 8 * MOE_MAXNT), "muse_spark_wgmma_moe: small-batch build, M ", M);
  RuntimeCheck((reinterpret_cast<uintptr_t>(topk_ids.data_ptr()) & 15) == 0, "topk_ids must be 16 B aligned");
  RuntimeCheck(flags.numel() >= NUM_FLAGS, "flags too small");
  const bool ar_on = ar_mode != 0;
  // One-shot: a whole row block per slot. Two-shot: the reduce-scatter and all-gather chunks.
  const int64_t ar_need = ar_mode == 2 ? static_cast<int64_t>(M) * HD * 2 * 2 / AR_WORLD : static_cast<int64_t>(M) * HD * 2;
  RuntimeCheck(ar_mode >= 0 && ar_mode <= 2, "muse_spark_wgmma_moe: ar_mode ", ar_mode);
  RuntimeCheck(!ar_on || (!route_rows && ar_peers.numel() == AR_WORLD && ar_peers.device().device_type == kDLCPU &&
                          ar_rank >= 0 && ar_rank < AR_WORLD && ar_need <= ar_slot_bytes &&
                          ar_slot_bytes % 16 == 0),
               "muse_spark_wgmma_moe: fused all-reduce arguments");
  // scratch_x: [xA slot 0 | xB | xA slot 1]; route launches of a layer alternate the xA slots.
  RuntimeCheck(x_slot == 0 || x_slot == 1, "muse_spark_wgmma_moe: x_slot ", x_slot);
  RuntimeCheck(!later || (MOE_PF && route_rows), "muse_spark_wgmma_moe: later launches are PF route launches");
  RuntimeCheck(scratch_x.numel() >= static_cast<int64_t>(2 + x_slot) * XROWS * HD, "scratch_x too small");
  RuntimeCheck(scratch_y.numel() >= static_cast<int64_t>(EMAX) * HD, "scratch_y too small");

  auto* x_a = wgmma_moe_ptr<__nv_bfloat16>(scratch_x);
  Params p{
      .wA = wgmma_moe_ptr<const unsigned char>(w_a),
      .wB = wgmma_moe_ptr<const unsigned char>(w_b),
      .gsA = wgmma_moe_ptr<const float>(gs_a),
      .gsB = wgmma_moe_ptr<const float>(gs_b),
      .normw = wgmma_moe_ptr<const __nv_bfloat16>(norm_weight),
      .xA = x_a + static_cast<size_t>(2 * x_slot) * XROWS * HD,
      .xB = x_a + static_cast<size_t>(XROWS) * HD,
      .ybuf = wgmma_moe_ptr<float>(scratch_y),
      .flags = wgmma_moe_ptr<int>(flags),
      .zero = 0,
      .x = wgmma_moe_ptr<const __nv_bfloat16>(x),
      .topk_ids = wgmma_moe_ptr<const int>(topk_ids),
      .topk_w = wgmma_moe_ptr<const float>(topk_w),
      .out = wgmma_moe_ptr<__nv_bfloat16>(out),
      .M = M,
      .lo = static_cast<int>(lo),
      .nloc = static_cast<int>(nloc),
      .eps = static_cast<float>(eps),
      .route_rows = route_rows ? 1 : 0,
      .later = later ? 1 : 0,
      .route_tok = route_rows ? wgmma_moe_ptr<const int>(route_tok) : nullptr,
      .ar_counter = ar_on ? wgmma_moe_ptr<unsigned>(ar_counter) : nullptr,
      .ar_on = static_cast<int>(ar_mode),
      .ar_rank = static_cast<int>(ar_rank),
      .ar_nblk = ar_on ? static_cast<int>(ar_counter.numel()) : 0,
      .ar_slot = static_cast<unsigned>(ar_slot_bytes),
      .stA = balanced ? wgmma_moe_ptr<const unsigned char>(stage_a) : nullptr,
      .stB = balanced ? wgmma_moe_ptr<const unsigned char>(stage_b) : nullptr,
      .stg = balanced ? wgmma_moe_ptr<const int>(slot_stage) : nullptr,
  };
  RuntimeCheck(!balanced || (MOE_PF && route_rows && slot_stage.numel() >= NUM_LOCAL_MAX), "balancing: PF route launches");
  if (ar_on) {
    const auto* peers = static_cast<const int64_t*>(ar_peers.data_ptr());
    for (int r = 0; r < AR_WORLD; ++r) p.ar_peers[r] = static_cast<unsigned long long>(peers[r]);
  }

  static_assert(((sizeof(Smem) + 127) / 128) * 128 + WGS_NS * RING_SLOT + WGS_NX * WGS_XS <= 227 * 1024, "smem");
  constexpr size_t kSmem = ((sizeof(Smem) + 127) / 128) * 128 + WGS_NS * RING_SLOT + WGS_NX * WGS_XS;
  static const bool attr_set = [] {
    RuntimeDeviceCheck(cudaFuncSetAttribute(moe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSmem)));
    return true;
  }();
  (void)attr_set;
  const DLDevice device = x.device();
  cudaDeviceProp props;
  static const int grid = [&] {
    RuntimeDeviceCheck(cudaGetDeviceProperties(&props, device.device_id));
    return props.multiProcessorCount;
  }();
  // PDL: the kernel's griddepcontrol.wait orders it after the previous kernel on the stream.
  LaunchKernel(dim3(grid), NTL, device, kSmem).enable_pdl()(moe_kernel, p);
}

}  // namespace sglang
