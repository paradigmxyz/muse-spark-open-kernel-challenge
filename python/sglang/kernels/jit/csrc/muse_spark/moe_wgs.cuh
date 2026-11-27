// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 vjeux
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Derived from vjeux/okc-2026 commit f35a41ee1c13 (muse_moe_w4a16.py). Changed for SGLang (2026): moved from the
// Python source into a JIT kernel file, one resident weight bank per layer and a single RS-wgmma build.
// The 6-bit block-scale encoding (ld_scales: field = byte - 0x40, decoded by mask and OR) follows
// gauravjain14/muse-okc-submissions commit 30a2bcf (muse_moe_w4a16 build.py, MOE_S6O), Apache-2.0.

// One persistent sm_90a MoE kernel: routing, stream-K wgmma phase A (gate/up) and B (down), final.
#define MSP_NW 16
#define MSP_PRMTSC 1
#ifndef MSP_SCALE_BITS
#define MSP_SCALE_BITS 8
#endif
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
#define MSP_FT_T 64
#define MSP_BIGM 64
#define PDLR_ON p.pdlr
#define SILU_DIV(a, b) __fdividef((a), (b))
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)

namespace sglang::msp {

// L2 hints (CUTLASS CacheHintSm90): weights evict first, inter / ybuf last
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a),
               "h"(*reinterpret_cast<unsigned short*>(&v)),
               "l"(0x14F0000000000000ull)
               : "memory");
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}

constexpr int HD = 4096, ID = 4096;
constexpr int NW = MSP_NW, NT = NW * 32;
constexpr int NTL = NT + 64;  // + weight and x producer warps
// named barrier 1: compute warps; 2: plus producers
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
#define MSP_SKT 8
constexpr int SK_T = MSP_SKT;
constexpr int RED_W = MSP_SKT > 8 ? 8 : 4;
constexpr int FT_T = MSP_FT_T;
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
constexpr int MMAX = 384, EMAX = MMAX * 8;
constexpr int JMAX = 32 + EMAX / FT_T + 8;
constexpr float TWO62 = 4.611686018427388e18f;

struct Params {
  const uint4* wA;
  const uint4* sA;
  const float* gsA;
  const uint4* wB;
  const uint4* sB;
  const float* gsB;
  const uint32_t* lut;
  const __nv_bfloat16* normw;
  const unsigned char* wAf;  // wAf .. wBn: not read (parameter layout)
  const unsigned char* wBf;
  const unsigned char* wAu;
  const unsigned char* wBu;
  const unsigned char* wAn;
  const unsigned char* wBn;
  const unsigned char* wAs;
  const unsigned char* wBs;
  __nv_bfloat16* xA;
  __nv_bfloat16* xB;  // per job, wgmma B layout [stage][n8][k8][8][8]
  int* xready;
  int* doneAs;
  uint32_t zero;
  const __nv_bfloat16* x;
  const int* topk_ids;
  const float* topk_w;
  const unsigned char* keep;  // per token: 0 drops all its routes (nullptr: every token)
  int M, lo, nloc;
  int* ctr;
  int* doneA;
  __nv_bfloat16* inter;
  float* ybuf;
  float* ss;
  float* ss1;
  __nv_bfloat16* out;
  unsigned long long* dbg;
  int pdlr;  // chained launch: route before griddepcontrol.wait
};

struct Smem {
  uint32_t lut[256];
  float red[1][1][1][RED_W];  // red, fcnt, uslot: not used (layout)
  uint64_t bars[24];
  int wglast[4];
  int wcp[JMAX + 1];
  int wcpB[JMAX + 1];
  int jrow[JMAX + 1];
  uint32_t wtot;
  uint32_t wtotB;
  int wgr[4];
  int fticket;
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
  int njF, njS;
  int gen;  // at launch start: picks the ss copy
  float* ssp;
  int uslot[8];
  int dync[JMAX];
  signed char eid[EMAX];
  short ent[EMAX];
  short pos[EMAX];  // entry -> pair position, -1 if not local
};

// floor(a * c / G) without a divide: a * c < 2^24, +-1 fix-up
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p)
    --q;
  else if ((q + 1) * G <= p)
    ++q;
  return q;
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r =
      __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r =
      __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

// 8 E2M1 codes -> 4 bf16x2 A registers (* 2^-126); shifts as multiplies (FMA pipe)
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;  // dead, but ptxas allocates registers differently without them
  r1 = __funnelshift_r(q, q, 6) & M;
  r2 = __funnelshift_r(q, q, 10) & M;
  r0 = (q ^ (q * 256u)) & M;
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = __funnelshift_l(q, q, 14) & M;
}

// scale_pair: k-block kb's scales (rows g, g + 8) as bf16x2 scale * 2^64 (PRMT + IMAD), exact for positive normal
// E4M3 (prepare() checks); 6-bit OR 0x6000 = 8-bit (b << 4) + 0x5C00.
constexpr bool S6 = MSP_SCALE_BITS == 6;
static_assert(MSP_SCALE_BITS == 6 || MSP_SCALE_BITS == 8, "block scales are stored in 6 or 8 bits");
__device__ __forceinline__ uint2 ld_scales(const unsigned char* s, const unsigned char* h, uint32_t k16c) {
  if constexpr (S6) {
    const uint32_t w = *reinterpret_cast<const uint32_t*>(s);
    return make_uint2(w, __byte_perm(w * k16c, *reinterpret_cast<const uint16_t*>(h), 0x5240u));
  } else {
    return *reinterpret_cast<const uint2*>(s);
  }
}
__device__ __forceinline__ uint32_t scale_pair(uint2 sc, int kb, uint32_t k16c) {
  const uint32_t sw = kb < 2 ? sc.x : sc.y;
  if constexpr (S6) {
    return ((sw >> (6 * (kb & 1))) & 0x03F003F0u) | 0x60006000u;
  } else {
    const uint32_t sb = (uint32_t)(kb & 1) * 2u;
    return __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
  }
}

// routing: every CTA builds the same tables
__device__ __noinline__ void wgs_ranges_warp(Smem& S, int lane);
#define RSYNC() CTA_SYNC()
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
  {  // 16 B loads (run() checks alignment) before the stores
    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;
    int4 ev[LPT];
    const int E4 = E >> 2;
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);
    }
#pragma unroll
    for (int k = 0; k < LPT; ++k) {
      const int i4 = tid + k * NT;
      if (i4 < E4) {
        const int nl = (p.keep == nullptr || p.keep[i4 >> 1]) ? p.nloc : 0;  // 8 ids = 2 int4 per token
        const int v[4] = {ev[k].x - p.lo, ev[k].y - p.lo, ev[k].z - p.lo, ev[k].w - p.lo};
        char4 c;
        c.x = (signed char)((v[0] >= 0 && v[0] < nl) ? v[0] : -1);
        c.y = (signed char)((v[1] >= 0 && v[1] < nl) ? v[1] : -1);
        c.z = (signed char)((v[2] >= 0 && v[2] < nl) ? v[2] : -1);
        c.w = (signed char)((v[3] >= 0 && v[3] < nl) ? v[3] : -1);
        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;
      }
    }
  }
  RSYNC();
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  RSYNC();
  if (warp == 0) {
    int c[NW];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0;
      tot += c[w];
    }
    int incl = tot;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, incl, d);
      if (lane >= d) incl += v;
    }
    int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      S.wc[w][lane] = o2;
      o2 += c[w];
    }
    // jobs: fat (> SK_T tokens, FT_T chunks), then skinny; expert order
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
    int fi = nfj, si = nsj;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
      if (lane >= d) {
        fi += v1;
        si += v2;
      }
    }
    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
    int fj = fi - nfj, sj = nfTot + si - nsj;
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane;
      S.jS[fj + q] = off + q * FT_T;
      S.jC[fj + q] = min(FT_T, tot - q * FT_T);
    }
    if (nsj) {
      S.jE[sj] = lane;
      S.jS[sj] = off;
      S.jC[sj] = tot;
    }
    if (lane == 0) {
      S.njF = nfTot;
      S.njS = nsTot;
    }
    __syncwarp();
  }
  RSYNC();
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
  RSYNC();
}

constexpr int UNIT_CODES = 32768, UNIT_SC = 512 * MSP_SCALE_BITS, UNIT_BYTES = UNIT_CODES + UNIT_SC;
constexpr int WGS_PIECE = UNIT_BYTES / 4;  // one warpgroup's weights in a stage

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n" ::
          "r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}

__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wg_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}

// Unit = (job, 256-row block), 32 per job in phase A, 16 in B, of 16 stages x 256 K; a warpgroup's stage piece is
// 64 rows' codes then scales (rows g / g + 8: gate / up). Split units sum into a fixup slot.
#define MSP_WGSNX 3
constexpr int WGS_NS = 3;          // weight slots, freed once the codes are in registers
constexpr int WGS_NX = MSP_WGSNX;  // x slots, freed when the stage's last wgmma retires
constexpr int WGS_NT = FT_T / 8;
constexpr int WGS_XS = WGS_NT * 4096;
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int WGS_SLOTS = 160;          // fixup slots per phase (>= grid + 1)
constexpr int WGS_FIXW = WGS_NT * 512;  // [n-tile][128 threads][4] floats
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;  // + doneAs
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}
// relative per-stage cost of n = ceil(tokens / 8) n-tiles: 100 + K (n - 1), K from measured stage times
constexpr int WGS_COST_KA = 11, WGS_COST_KB = 11;
constexpr unsigned long long wgs_cost_pack(int k) {
  unsigned long long r = 0;
  for (int n = 1; n <= 8; ++n)
    r |= (unsigned long long)(100 + k * (n - 1)) << (8 * (n - 1));
  return r;
}
constexpr unsigned long long WGS_PA = wgs_cost_pack(WGS_COST_KA), WGS_PB = wgs_cost_pack(WGS_COST_KB);
static_assert(100 + 7 * WGS_COST_KA < 256 && 100 + 7 * WGS_COST_KB < 256, "WGS stage costs fit 8 bits");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#define MSP_GATHB 8
#define MSP_WGSDFIN 2  // designated-finisher phases: bit0 A, bit1 B
#define MSP_WGSFCI 3
#define MSP_WGSGS 2  // k16 steps per wgmma commit group (4 serializes every wgmma at 96 registers: C7512)
#define WGD(c, k) c(d[k][0]), c(d[k][1]), c(d[k][2]), c(d[k][3])
#define WGO1(c) WGD(c, 0)
#define WGO2(c) WGO1(c), WGD(c, 1)
#define WGO3(c) WGO2(c), WGD(c, 2)
#define WGO4(c) WGO3(c), WGD(c, 3)
#define WGO5(c) WGO4(c), WGD(c, 4)
#define WGO6(c) WGO5(c), WGD(c, 5)
#define WGO7(c) WGO6(c), WGD(c, 6)
#define WGO8(c) WGO7(c), WGD(c, 7)
#define WGR1 "%0,%1,%2,%3"
#define WGR2 WGR1 ",%4,%5,%6,%7"
#define WGR3 WGR2 ",%8,%9,%10,%11"
#define WGR4 WGR3 ",%12,%13,%14,%15"
#define WGR5 WGR4 ",%16,%17,%18,%19"
#define WGR6 WGR5 ",%20,%21,%22,%23"
#define WGR7 WGR6 ",%24,%25,%26,%27"
#define WGR8 WGR7 ",%28,%29,%30,%31"
#define WGSMMA_N(n, N, A)                                                                                        \
  template <>                                                                                                    \
  struct WGSMMA<n> {                                                                                             \
    static __device__ __forceinline__ void                                                                       \
    mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {             \
      asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" WGR##n "}, " A ", 0, 1, 1, 0;\n" \
                   : WGO##n("=f")                                                                                \
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));                                             \
    }                                                                                                            \
    static __device__ __forceinline__ void                                                                       \
    mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {              \
      asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" WGR##n "}, " A ", 1, 1, 1, 0;\n" \
                   : WGO##n("+f")                                                                                \
                   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));                                             \
    }                                                                                                            \
  };
template <int NTT>
struct WGSMMA;
WGSMMA_N(1, 8, "{%4,%5,%6,%7},%8")
WGSMMA_N(2, 16, "{%8,%9,%10,%11},%12")
WGSMMA_N(3, 24, "{%12,%13,%14,%15},%16")
WGSMMA_N(4, 32, "{%16,%17,%18,%19},%20")
WGSMMA_N(5, 40, "{%20,%21,%22,%23},%24")
WGSMMA_N(6, 48, "{%24,%25,%26,%27},%28")
WGSMMA_N(7, 56, "{%28,%29,%30,%31},%32")
WGSMMA_N(8, 64, "{%32,%33,%34,%35},%36")
// Phase A runs the trailing partial unit first so none finishes exposed; B waits for A in order.
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ul = ((g1 - 1) >> 4) << 4;  // first stage of the unit holding the range's last stage
  return (pb == 0 && (g1 & 15) != 0 && ul > g0) ? ul : g0;
}
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();  // routing tables and stage ranges are ready (the gather's x reads went first)
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job
    const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) mbar_wait(S.bars + BW_E + ws, wph ^ 1);
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES)
                   : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX
                   " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n" ::"r"(smem_u32(ring + ws * UNIT_BYTES)),
                   "l"(src),
                   "r"(UNIT_BYTES),
                   "r"(smem_u32(bar))L2H_ARG
                   : "memory");
      if (++ws == WGS_NS) {
        ws = 0;
        wph ^= 1;
      }
    }
  }
}
// x producer: one bulk copy per stage from xA (phase A) or xB (phase B)
constexpr int WGS_XROWS = EMAX + 8 * JMAX;  // padded rows of all jobs, upper bound
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  // barrier 7: routing is done; this warp computes the stage ranges while the consumers gather phase A's x
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  wgs_ranges_warp(S, threadIdx.x & 31);
  WS_JOIN();
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
      if (n >= WGS_NX) mbar_wait(S.bars + BX_E + xs, xph ^ 1);
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb) {
          while (ld_acquire(p.xready + j) < npad)
            __nanosleep(32);
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
      }
      // phase-B stage st waits for 2 phase-A units x 4 warpgroups
      if (pb) {
        while (ld_acquire(p.doneAs + j * 16 + st) < 8)
          __nanosleep(32);
        asm volatile("fence.proxy.async.global;" ::: "memory");
      }
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes)
                   : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
                       smem_u32(xring + xs * WGS_XS)),
                   "l"(jb + (size_t)st * npad * 256),
                   "r"(bytes),
                   "r"(smem_u32(bar))
                   : "memory");
      if (++xs == WGS_NX) {
        xs = 0;
        xph ^= 1;
      }
    }
  }
}
// this CTA's share of phase A's padded x rows, counted in xready
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = threadIdx.x, nj = S.njF + S.njS;
  const int R = S.jrow[nj];  // R * G < 2^24, as muldiv_g needs
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;
  // loads before stores (else each load waits for the previous store)
  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
  constexpr int GB = MSP_GATHB;
  for (int qb = q0; qb < q1; qb += GB) {
    uint4 v[GB];
    uint4* d[GB];
#pragma unroll
    for (int k = 0; k < GB; ++k) {
      const int q = qb + k;
      d[k] = nullptr;
      if (q < q1) {
        while (S.jrow[j + 1] <= q)
          ++j;
        const int r = q - S.jrow[j], cnt = S.jC[j];
        if (r < cnt) {
          const int ntt = (cnt + 7) >> 3;
          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) +
                 ((((tid >> 5) * ntt + (r >> 3)) * 32 + 8 * ((tid >> 3) & 3) + 4 * (tid & 1)) * 8 + (r & 7));
          v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD) + tid);
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) {
        const int tt = (tid & 7) >> 1;
        reinterpret_cast<uint32_t*>(d[k])[tt] = v[k].x;
        reinterpret_cast<uint32_t*>(d[k] + 8)[tt] = v[k].y;
        reinterpret_cast<uint32_t*>(d[k] + 16)[tt] = v[k].z;
        reinterpret_cast<uint32_t*>(d[k] + 24)[tt] = v[k].w;
      }
  }
  CTA_SYNC();
  if (tid == 0) {  // release: the barrier orders this CTA's stores before
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q)
        ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");
      q = e;
    }
  }
}
// run after the next segment's first groups: 1 releases doneAs; 2 / 3 count / finish a split unit
struct WgsPend {
  int kind, u, slot, nst;
};
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  if (!PB) {
    // SwiGLU straight into xB (phase B's per-stage wgmma B layout) instead of row-major inter
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
    const float gsc = p.gsA[e] * TWO62;
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
        st_keep_bf16(
            xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
            __float2bfloat16(v));
      }
    }
  } else {
    // y rows only: the final pass forms the per-route sums of squares
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = p.gsB[e] * TWO62;
    const float w0 = __bfloat162float(__ldg(p.normw + n0)) * gsc;
    const float w1 = __bfloat162float(__ldg(p.normw + n0 + 8)) * gsc;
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
  if (pd.kind == 0) return;
  const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  if (pd.kind == 1) {
    // barrier orders the epilogue stores; unit ub is half of stage ub / 2
    if (wt == 0)
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1)
                   : "memory");
    pd.kind = 0;
    return;
  }
  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  constexpr bool DF = (MSP_WGSDFIN >> (PB ? 1 : 0)) & 1;
  if constexpr (DF) {
    // kind 3 (processed last by construction) waits for the other shares' counts
    if (pd.kind == 2) {
      if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(fc), "r"(pd.nst) : "memory");
      pd.kind = 0;
      return;
    }
    if (wt == 0) {
      while (ld_acquire(fc) < 16 - pd.nst)
        __nanosleep(32);
    }
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    pd.kind = 0;
  } else {
    if (wt == 0) {
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");
      S.wglast[wg] = old + pd.nst == 16;
    }
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    const bool last = S.wglast[wg];
    pd.kind = 0;
    if (!last) return;
  }
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
  // two n-tiles' loads before their zeroing stores and epilogues
  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
    float4 v[2];
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) {
        *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
        wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
      }
  }
  if (wt == 0) *fc = 0;
  if (!PB) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0)
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1)
                   : "memory");
  }
}
// stages [s0, s1) of unit u: epilogue if whole, else fixup add
template <bool PB, int NTT>
__device__ __forceinline__ void
wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot, int& seq, WgsPend& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = 16u + p.zero;  // opaque 16: the scale decode's multiply stays an IMAD (FMA pipe)
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (zeroing makes ptxas serialize the wgmmas, C7513)
  constexpr int GS = MSP_WGSGS;
  uint32_t af[2][GS][4];
  int prev = -1;  // x slot the last committed group may still read
  // slot-0 descriptor and code pointer; a stage adds its slot's offset (no carry: smem >> 4 < 2^14)
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    mbar_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u);
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
    mbar_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u);
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
    // codes and scales one 4-step group at a time (fewer live registers)
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
    const int si = (wp * 8 + g) * 4 + (lane & 3);
    const uint2 scs = ld_scales(pc + 8192 + si * (S6 ? 4 : 8), pc + 8192 + 512 + si * 2, k16c);
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
      } else if (lane == 0) {
        mbar_arrive1(S.bars + BW_E + ws);  // codes in registers: free the weight slot
      }
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = lg * (4 / GS) + h;
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          const int js = h * GS + jj;
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
          const uint32_t sgp = scale_pair(scs, lg, k16c);
          af[ci & 1][jj][0] = bmul2l(r0, sgp);
          af[ci & 1][jj][1] = bmul2h(r1, sgp);
          af[ci & 1][jj][2] = bmul2l(r2, sgp);
          af[ci & 1][jj][3] = bmul2h(r3, sgp);
        }
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          else
            WGSMMA<NTT>::mma(
                d,
                af[ci & 1][jj][0],
                af[ci & 1][jj][1],
                af[ci & 1][jj][2],
                af[ci & 1][jj][3],
                xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
        }
        wg_commit();
        wg_wait<1>();
        if (ci == 0) {
          if (prev >= 0) {  // previous stage's last group retired: free its x slot
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
            prev = -1;
          }
        }
        // deferred work after group MSP_WGSFCI so this WG's stores drain first
        if (FIRST && ci == MSP_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);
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
  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
  if (slot >= 0) {  // split share: add now, count later (wgs_flush)
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512),
                   "f"(d[nt][0]),
                   "f"(d[nt][1]),
                   "f"(d[nt][2]),
                   "f"(d[nt][3])
                   : "memory");
    // kind 3: designated finisher, the share with stage 15 (A) or 0 (B)
    pd = WgsPend{(((MSP_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt)
    wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (!PB) pd = WgsPend{1, u, -1, 0};  // doneAs release deferred until the stores drain
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
  // __forceinline__: an outlined CALL makes ptxas serialize every wgmma (C7510)
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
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
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    // split unit: fixup slot of the CTA holding its first stage
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
    switch (ntt) {
      case 1:
        wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 2:
        wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 3:
        wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 4:
        wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 5:
        wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 6:
        wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      case 7:
        wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
      default:
        wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd);
        break;
    }
    gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);
}  // stage whose cost interval holds x
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x);
// cost prefixes per job (warp scan); lanes 0..3 then find this CTA's stage bounds
__device__ __noinline__ void wgs_ranges_warp(Smem& S, int lane) {
  const int nj = S.njF + S.njS;
  uint32_t carry = 0, carryB = 0;
  for (int j0 = 0; j0 < nj; j0 += 32) {
    const int j = j0 + lane;
    const uint32_t c = j < nj ? (uint32_t)wgs_cost(0, S.jC[j]) << 9 : 0u,
                   cB = j < nj ? (uint32_t)wgs_cost(1, S.jC[j]) << 8 : 0u;
    uint32_t inc = c, incB = cB;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const uint32_t t = __shfl_up_sync(0xffffffffu, inc, d), tB = __shfl_up_sync(0xffffffffu, incB, d);
      if (lane >= d) {
        inc += t;
        incB += tB;
      }
    }
    if (j < nj) {
      S.wcp[j] = (int)(carry + inc - c);
      S.wcpB[j] = (int)(carryB + incB - cB);
    }
    carry += __shfl_sync(0xffffffffu, inc, 31);
    carryB += __shfl_sync(0xffffffffu, incB, 31);
  }
  if (lane == 0) {
    S.wcp[nj] = (int)carry;
    S.wcpB[nj] = (int)carryB;
    S.wtot = carry;
    S.wtotB = carryB;
  }
  __syncwarp();
  if (lane < 4) {
    const int pb = lane >> 1, c = (int)blockIdx.x + (lane & 1), G = (int)gridDim.x;
    const uint32_t tot = pb ? carryB : carry;
    S.wgr[lane] = (c == G || nj == 0) ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  }
  __syncwarp();
}
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;  // job: last j with prefix(j) <= x
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if ((uint32_t)pre[mid] <= x)
      lo = mid;
    else
      hi = mid;
  }
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);
  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}  // CTA whose range holds stage s
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] +
                      (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
  // largest c with floor(tot * c / G) < xe
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe)
    ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe)
    --c;
  return c;
}
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = threadIdx.x;
  // PDL: everything below reads the previous kernel's outputs or writes scratch
  if (!PDLR_ON) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (tid >= NT) {
    if (tid < NT + 32)
      wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else
      wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
  if (!PDLR_ON)
    for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
      asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  // E4M3 LUT (value * 2^64): no trips under MSP_PRMTSC, but ptxas keeps the loop
  for (int i = tid; i < (MSP_PRMTSC ? 0 : 256); i += NT) {
    const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;
    uint32_t b;
    if (ex == 15 && mt == 7) {
      b = 0xFFFFu;
    } else {
      float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);
      v *= 0x1p64f;
      b = __float_as_uint(sgn ? -v : v) >> 16;
    }
    S.lut[i] = b | (b << 16);
  }
  if (tid == 0) {
    // full: one expect_tx arrival; empty: one arrival per consumer warp
    for (int k = 0; k < BX_E + WGS_NX; ++k)
      mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    S.preissued = 0;
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
    // bumped only at this launch's grid barrier
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
  }
  for (int i = tid; i < JMAX; i += NT)
    S.dync[i] = 0;
  route(p, S);
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");  // the x producer computes the stage ranges
  {  // zero the other ss copy and barrier counter for the next launch
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT)
      other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
  if (tid < 32) {
    const int nj = S.njF + S.njS;
    int carry = 0;
    for (int j0 = 0; j0 < nj; j0 += 32) {
      const int j = j0 + tid;
      const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
      int incl = v;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, incl, d);
        if (tid >= d) incl += t;
      }
      if (j < nj) S.jrow[j] = carry + incl - v;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (tid == 0) S.jrow[nj] = carry;
  }
  CTA_SYNC();
  // PDL: routing ran before this wait; x is read after it
  if (PDLR_ON) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  wgs_gather(p, S);
  WS_JOIN();
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0;
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
  }
  // PDL: let the next kernel's prologue start
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // grid barrier (counter per generation); at M <= 64 the first M arrivals pre-run the final unstored (warm I-cache)
  CTA_SYNC();
  int* bc = p.ctr + 4 + (S.gen & 1);
  if (tid == 0) {
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    S.fticket = old;
  }
  CTA_SYNC();
  const bool tick = p.M <= 64;
  const int tk0 = tick ? S.fticket : (int)blockIdx.x;
#pragma unroll 1
  for (int pass = (tick && tk0 < p.M) ? 0 : 1; pass < 2; ++pass) {
    if (pass) {
      if (tid == 0) {
        while (ld_acquire(bc) < (int)gridDim.x)
          __nanosleep(64);
      }
      CTA_SYNC();
      // zero the flags for the next launch (at M <= 64: CTAs without a token)
      {
        const int G = tick ? (int)gridDim.x - p.M : (int)gridDim.x,
                  i0 = (tick ? tk0 - p.M : (int)blockIdx.x) * NT + tid;
        if (i0 >= 0) {
          if (i0 < 2) p.ctr[i0] = 0;  // dynamic pool counters
          for (int i = i0; i < JMAX; i += G * NT)
            p.doneA[i] = 0;
          for (int i = i0; i < JMAX; i += G * NT)
            p.xready[i] = 0;
          for (int i = i0; i < JMAX * 16; i += G * NT)
            p.doneAs[i] = 0;
        }
      }
    }
    // final, one CTA per token: out = sum_s w_s * rsqrt(ss_s / HD + eps) * y_s
    {
      static_assert(HD == NT * 8, "8 columns per thread");
      float* red = reinterpret_cast<float*>(xbuf);
      const int lane = tid & 31, warp = WARP_IDX(tid);
      for (int tk = tk0; tk < p.M; tk += gridDim.x) {
        int qv[8];
#pragma unroll
        for (int sl = 0; sl < 8; ++sl)
          qv[sl] = S.pos[tk * 8 + sl];
        float ps[8];
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
          ps[sl] = 0.f;
          if (qv[sl] >= 0) {
            const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
            const float4 a = __ldcg(src), b = __ldcg(src + 1);
            ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
          }
        }
#pragma unroll
        for (int sl = 0; sl < 8; ++sl)
          if (qv[sl] >= 0) {  // uniform over the CTA (one token)
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
              ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);
          }
        if (lane == 0) {
#pragma unroll
          for (int sl = 0; sl < 8; ++sl)
            red[warp * 8 + sl] = ps[sl];
        }
        CTA_SYNC();
        if (tid < 8) {
          float tsum = 0.f;
          for (int w = 0; w < NW; ++w)
            tsum += red[w * 8 + tid];
          red[NW * 8 + tid] = tsum;
        }
        CTA_SYNC();
        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
          acc[i] = 0.f;
#pragma unroll
        for (int sl = 0; sl < 8; ++sl)
          if (qv[sl] >= 0) {
            const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
            const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
            const float4 a = __ldcg(src), b = __ldcg(src + 1);
            acc[0] += r * a.x;
            acc[1] += r * a.y;
            acc[2] += r * a.z;
            acc[3] += r * a.w;
            acc[4] += r * b.x;
            acc[5] += r * b.y;
            acc[6] += r * b.z;
            acc[7] += r * b.w;
          }
        uint4 o;
        uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
          ow[i] = *reinterpret_cast<uint32_t*>(&v);
        }
        if (pass) *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
        CTA_SYNC();  // red is reused by the next token
      }
    }
  }
  // no exit reset: flags zeroed after the barrier, ss double buffered
}

inline size_t smem_bytes() {
  return ((sizeof(Smem) + 127) / 128) * 128 + (size_t)WGS_NS * UNIT_BYTES + (size_t)WGS_NX * WGS_XS;
}

void init() {
  const int sm = (int)smem_bytes();
  cudaError_t e = cudaFuncSetAttribute(moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
  if (e == cudaSuccess) e = cudaFuncSetAttribute(moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
  if (e != cudaSuccess) (void)cudaGetLastError();  // clear it: the layer keeps stock Marlin
  CHECK_HOST(e == cudaSuccess) << "dynamic shared memory (" << sm << " B): " << cudaGetErrorString(e);
}
using tvm::ffi::TensorView;
// one call on at most MMAX tokens; scratch as _make_scratch lays it out
void run(
    TensorView bank_a,
    TensorView bank_b,
    TensorView gs13,
    TensorView gs2,
    TensorView normw,
    TensorView sc_i,
    TensorView sc_f,
    TensorView sc_h,
    TensorView x,
    TensorView ids,
    TensorView tw,
    TensorView out,
    int64_t lo,
    int64_t keep,
    bool use_pdl) {
  using namespace host;
  auto M = SymbolicSize{"tokens"}, E = SymbolicSize{"local_experts"}, NA = SymbolicSize{"bank_a"},
       NB = SymbolicSize{"bank_b"};
  auto NI = SymbolicSize{"scratch_i"}, NF = SymbolicSize{"scratch_f"}, NH = SymbolicSize{"scratch_h"};
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  TensorMatcher({M, HD}).with_dtype<bf16_t>().with_device(dev).verify(x).verify(out);
  TensorMatcher({M, 8}).with_dtype<int32_t>().with_device(dev).ensure_alignment(16).verify(ids);
  TensorMatcher({M, 8}).with_dtype<fp32_t>().with_device(dev).verify(tw);
  TensorMatcher({E}).with_dtype<fp32_t>().with_device(dev).verify(gs13).verify(gs2);
  TensorMatcher({HD}).with_dtype<bf16_t>().with_device(dev).verify(normw);
  TensorMatcher({NA}).with_dtype<uint8_t>().with_device(dev).verify(bank_a);
  TensorMatcher({NB}).with_dtype<uint8_t>().with_device(dev).verify(bank_b);
  TensorMatcher({NI}).with_dtype<int32_t>().with_device(dev).verify(sc_i);
  TensorMatcher({NF}).with_dtype<fp32_t>().with_device(dev).verify(sc_f);
  TensorMatcher({NH}).with_dtype<bf16_t>().with_device(dev).verify(sc_h);
  CHECK_HOST(M.unwrap() <= MMAX) << "at most " << MMAX << " tokens per call";
  CHECK_HOST(NA.unwrap() == E.unwrap() * RB_A * UNIT_BYTES && NB.unwrap() == E.unwrap() * RB_B * UNIT_BYTES)
      << "bank not in this module's layout (" << MSP_SCALE_BITS << "-bit block scales)";
  CHECK_HOST(
      NI.unwrap() >= 8 + 1024 + EMAX && NF.unwrap() >= (int64_t)(EMAX + (size_t)EMAX * HD + WGS_FIXF) &&
      NH.unwrap() >= (int64_t)(EMAX + 2 * WGS_XROWS) * HD)
      << "scratch smaller than _make_scratch's";
  Params p{};
  p.gsA = (const float*)gs13.data_ptr();
  p.gsB = (const float*)gs2.data_ptr();
  p.normw = (const __nv_bfloat16*)normw.data_ptr();
  p.wAu = p.wAn = p.wAs = (const unsigned char*)bank_a.data_ptr();
  p.wBu = p.wBn = p.wBs = (const unsigned char*)bank_b.data_ptr();
  p.pdlr = use_pdl;
  p.x = (const __nv_bfloat16*)x.data_ptr();
  p.topk_ids = (const int*)ids.data_ptr();
  p.topk_w = (const float*)tw.data_ptr();
  p.keep = reinterpret_cast<const unsigned char*>(keep);
  p.M = (int)M.unwrap();
  p.lo = (int)lo;
  p.nloc = (int)E.unwrap();
  int* ib = (int*)sc_i.data_ptr();
  p.ctr = ib;
  p.doneA = ib + 8;
  p.xready = ib + 8 + 512;
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
  p.ss = (float*)sc_f.data_ptr();
  p.ybuf = p.ss + EMAX;
  p.doneAs =
      reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + 2 * WGS_SLOTS * 4;
  p.inter = (__nv_bfloat16*)sc_h.data_ptr();
  p.xA = p.inter + (size_t)EMAX * HD;
  p.xB = p.xA + (size_t)WGS_XROWS * HD;
  p.out = (__nv_bfloat16*)out.data_ptr();
  const auto device = dev.unwrap();
  LaunchKernel(runtime::get_sm_count(device.device_id), NTL, device, smem_bytes())
      .enable_pdl(use_pdl)(p.M >= MSP_BIGM ? moe_fused<true> : moe_fused<false>, p);
}

}  // namespace sglang::msp
