// NVFP4 MoE experts for decode, verify and prefill batches on Hopper: one persistent kernel per launch of at most
// muse_wgs::MMAX (384) tokens does the routing, gate/up GEMM with SiLU, down GEMM, post-expert RMSNorm and top-k sum.
// Warpgroup-specialized (WGS) consumers decode the NVFP4 weights in registers for RS-wgmma while producer warps stream
// weights and activations into shared-memory rings; jobs are balanced by stream-K.
//
// Derived from vjeux/okc-2026 (commit f35a41e, Apache-2.0, https://github.com/vjeux/okc-2026), with changes by the
// Open Kernel Challenge team pegasus1134 (in-register weight decode, amortized scales, the heavy-expert path and the
// streamed final). The weights use their own layout; ``sglang.kernels.ops.moe.moe_nvfp4_wgs`` writes it from the
// checkpoint's NVFP4 tensors and compiles this file once per token range with the MUSE_WGS_* flags below.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>

// Build variants: moe_nvfp4_wgs passes some as -D flags; the rest take the defaults below.
#ifndef MUSE_WGS_POST_EPS
#define MUSE_WGS_POST_EPS 1e-8f  // the post-expert RMSNorm epsilon
#endif
// Tokens per job (64 or 96); 96 adds the m64n72..m64n96 wgmma shapes.
#ifndef MUSE_WGS_JOB_TOKENS
#define MUSE_WGS_JOB_TOKENS 64
#endif
// N-tiles (8 tokens each) per job; 4 caps a launch at 32 tokens (1..4 n-tile stage loops only).
#ifndef MUSE_WGS_MAX_NTILES
#define MUSE_WGS_MAX_NTILES (MUSE_WGS_JOB_TOKENS / 8)
#endif
// Phases A and B share one segment loop, the phase a run-time value (MUSE_WGS_MAX_NTILES == 4 builds).
#ifndef MUSE_WGS_FUSED_PHASES
#define MUSE_WGS_FUSED_PHASES 0
#endif
// Cross-CTA waits spin without the 2^26-poll trap.
#ifndef MUSE_WGS_UNBOUNDED_POLLS
#define MUSE_WGS_UNBOUNDED_POLLS 0
#endif
// A publisher warp does the consumers' GPU-scope release adds of the WGS counters, one fence per batch.
#ifndef MUSE_WGS_PUBLISHER
#define MUSE_WGS_PUBLISHER 0
#endif
// The fence before reading back split partials runs only with flag bit 21 (thread 0's acquire + the barrier suffice).
#ifndef MUSE_WGS_OPTIONAL_FIXUP_FENCE
#define MUSE_WGS_OPTIONAL_FIXUP_FENCE 0
#endif
// x slices complete on the stage's weights full barrier (two arrivals): one consumer wait per stage.
#ifndef MUSE_WGS_SHARED_FULL_BARRIER
#define MUSE_WGS_SHARED_FULL_BARRIER 0
#endif
// One helper warpgroup per CTA (weights producer, x producer, publisher, idle warp) at 32 registers, consumers at 112.
#ifndef MUSE_WGS_SETMAXNREG
#define MUSE_WGS_SETMAXNREG 0
#endif
// Jobs of more than 6 n-tiles copy each stage's x slice as two K halves into two x slots.
#ifndef MUSE_WGS_X_HALVES
#define MUSE_WGS_X_HALVES 0
#endif
// Slots in the x ring.
#ifndef MUSE_WGS_X_SLOTS
#define MUSE_WGS_X_SLOTS 3
#endif
// Bit n set: jobs of n n-tiles run phase A on n + 1 n-tiles (no phase-A stage loop for n); phase B keeps n.
#ifndef MUSE_WGS_PHASE_A_PAD
#define MUSE_WGS_PHASE_A_PAD 0
#endif
// Streamed final: with launch flag bit 24 (>= 128 tokens) the final combine runs without a grid barrier; it waits for
// each route row it reads (the scratch starts as NaN) and resets it to NaN.
#ifndef MUSE_WGS_STREAMED_FINAL
#define MUSE_WGS_STREAMED_FINAL 0
#endif
#define SILU_DIV(a, b) __fdividef((a), (b))
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)

namespace muse_wgs {

// L2 policies (CUTLASS CacheHintSm90): weights evict first; inter and ybuf (re-read in the call) evict last.
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
#if MUSE_WGS_STREAMED_FINAL
  asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(a), "r"(__float_as_uint(v)) : "memory");
#else
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
#endif
}

constexpr int HD = 4096;  // the MoE width, which is also the expert intermediate size
constexpr int NW = 16, NT = NW * 32;
#if MUSE_WGS_SETMAXNREG
#define WGS_FINAL_BATCH 8
#else
#define WGS_FINAL_BATCH 4
#endif
#define WGS_CTA_REMAP (MUSE_WGS_PUBLISHER || MUSE_WGS_OPTIONAL_FIXUP_FENCE)
#if MUSE_WGS_SETMAXNREG
constexpr int NTL = NT + 128;
#else
constexpr int NTL = NT + (MUSE_WGS_PUBLISHER ? 96 : 64);
#endif
// CTA barrier over the NT compute threads only (helper warps sync through mbarriers and barrier 2)
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#if MUSE_WGS_SETMAXNREG
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NT + (MUSE_WGS_PUBLISHER ? 96 : 64)) : "memory")
#else
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
#endif
constexpr int SK_T = 8;  // an expert with at most SK_T routes is one job, larger ones are cut into jobs of FT_T
constexpr int FT_T = MUSE_WGS_JOB_TOKENS;
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;  // tokens, routes and jobs per launch
constexpr float TWO62 = 4.611686018427388e18f;  // 2^62: the decode yields codes * 2^-126 and scales * 2^64

// Kernel parameters; only the WGS weight copy (wAs / wBs) is read (the other weight pointers, lut, inter, dbg: unused).
struct Params {
  const uint4* wA; const uint4* sA; const float* gsA;
  const uint4* wB; const uint4* sB; const float* gsB;
  const uint32_t* lut; const __nv_bfloat16* normw;
  const unsigned char* wAf; const unsigned char* wBf;
  const unsigned char* wAu; const unsigned char* wBu;
  const unsigned char* wAn; const unsigned char* wBn;
  const unsigned char* wAs; const unsigned char* wBs;
  __nv_bfloat16* xA; __nv_bfloat16* xB;
  int* xready;
  int* doneAs;
  uint32_t zero;
  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  int M, lo, nloc;
#if MUSE_WGS_STREAMED_FINAL
  int streamed_final;
#endif
  int* ctr;
  int* doneA;
  __nv_bfloat16* inter;
  float* ybuf;
  float* ss;
  float* ss1;
  __nv_bfloat16* out;
  unsigned long long* dbg;
  int ef;
  unsigned long long wcA, wcB;
#if MUSE_WGS_PUBLISHER || MUSE_WGS_OPTIONAL_FIXUP_FENCE
  int switches;
#endif
};

// Per-CTA shared state (some fields unused, kept so the layout and generated code stay the same).
struct Smem {
  uint32_t lut[256];
  float red[4];
  uint64_t bars[24];
  int wglast[4];
  int wcp[JMAX + 1];
  int wcpB[JMAX + 1];
  int jrow[JMAX + 1];
  uint32_t wtot;
  uint32_t wtotB;
  int wgr[4];
  unsigned long long wcA, wcB;
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
  int njF, njS, unit;
  int gen;
  float* ssp;
  int uslot[8];
  int dync[JMAX];
  int unit_next, unit_next2;
  signed char eid[EMAX];
  short ent[EMAX];
  short pos[EMAX];
#if WGS_CTA_REMAP
  int cta_rank;
#endif
#if MUSE_WGS_PUBLISHER
  int pubn[4];
  int pubd[4];
#endif
};

// floor(a * c / G) without an integer divide: a * c < 2^24, rG ~ 1 / G, then an exact +-1 fix-up
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p) --q;
  else if ((q + 1) * G <= p) ++q;
  return q;
}
// a x (b.lo, b.lo) and a x (b.hi, b.hi): the broadcast folds into the HMUL2 operand (.H0_H0 / .H1_H1)
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}

extern __shared__ __align__(16) unsigned char smem_raw[];
// Cross-CTA waits trap after 2^26 polls (>= 2 s) instead of hanging (plain loops with MUSE_WGS_UNBOUNDED_POLLS)
#if MUSE_WGS_UNBOUNDED_POLLS
#define POLL_GE(expr, target, ns) do { while ((expr) < (target)) __nanosleep(ns); } while (0)
#define POLL_FLAG_GE(ptr, mask, target, ns) do { while ((ld_acquire(ptr) & (mask)) < (target)) __nanosleep(ns); } while (0)
#else
#define POLL_GE(expr, target, ns) do { unsigned poll_it_ = 0u; while ((expr) < (target)) { __nanosleep(ns); if (++poll_it_ == (1u << 26)) asm volatile("trap;"); } } while (0)
#define POLL_FLAG_GE(ptr, mask, target, ns) do { if ((ld_acquire(ptr) & (mask)) < (target)) poll_slowpath((ptr), (target), (ns), (mask)); } while (0)
#endif
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
#if !MUSE_WGS_UNBOUNDED_POLLS
__device__ __noinline__ void poll_slowpath(const int* p, int target, int ns, int mask) {
  for (unsigned it = 0u;; ++it) {
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
    if ((v & mask) >= target) return;
    __nanosleep(ns);
    if (it == (1u << 26)) asm volatile("trap;");
  }
}
#endif

// Dequantize one 32-bit word (8 E2M1 codes) into the 4 bf16x2 A-fragment registers (values e2m1 * 2^-126):
// u = rotl(q, 10); r0 = (q ^ q << 8) & M; r1 = (q << 4) & M; r2 = u & M; r3 = (u << 4) & M, M = 0x81C081C0, with
// the code bits placed by moe_nvfp4_wgs._pack_codes; the shifts are multiplies ptxas cannot fold (IMAD, FMA pipe).
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  // opaque multipliers without a memory load (blockDim.x >= 16 in every caller)
  const uint32_t m16 = min((uint32_t)blockDim.x, 16u), m256 = m16 * m16;
  const uint32_t u = __funnelshift_l(q, q, 10);
  r0 = (q ^ (q * m256)) & M;
  r1 = (q * m16) & M;
  r2 = u & M;
  r3 = (u * m16) & M;
}

// ---- routing prologue (every CTA, identical result) ----
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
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
    int off = incl - tot;
    S.cnt[lane] = tot;
    S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
    // jobs: fat (cnt > SK_T, chunks of FT_T) first, then skinny (0 < cnt <= SK_T); expert order within each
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
    if (blockDim.x == NTL) {
      __threadfence_block();
      asm volatile("bar.arrive 7, 64;\n" ::: "memory");
    }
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

constexpr int STAGE_BYTES = 4 * (8192 + 1024);  // one stage of a unit: 4 warpgroups x (8 KB codes + 1 KB scales)
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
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

// ---- wgmma (sm90a): A from registers, B (x) from shared memory ----
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }

// ---- WGS: RS-wgmma for every job (row split, stream-K) ----
// Unit = (job, 256-row block): phase A 32 per job, phase B 16, each 16 stages of 256 K; a stage holds 36 KB of weights
// (per warpgroup q: its 64 rows as 8 KB codes [grp][warp][lane][4 words] + 1 KB scales [grp][warp][g][h][j]) and an x
// slice in its own ring. Warpgroup q accumulates its 64 rows (g / g + 8 = gate / up) and runs its own epilogue; a unit
// cut between two CTAs adds partial sums into a global buffer and the second contributor finishes it.
constexpr int WGS_NS = 3;
constexpr int WGS_NX = MUSE_WGS_X_SLOTS;
constexpr int WGS_NT = FT_T / 8;
constexpr int WGS_PIECE = 9216;
#if MUSE_WGS_SHARED_FULL_BARRIER && !MUSE_WGS_X_HALVES
static_assert(WGS_NX == WGS_NS, "with a shared full barrier, x slot = weights slot");
#endif
constexpr int WGS_XS = (MUSE_WGS_X_HALVES ? 6 : WGS_NT) * 4096;
#if MUSE_WGS_X_HALVES
static_assert(WGS_NX == 4 && WGS_NT <= 12, "MUSE_WGS_X_HALVES: 4 x slots of 24 KB");
static_assert(MUSE_WGS_SHARED_FULL_BARRIER, "MUSE_WGS_X_HALVES: builds with MUSE_WGS_SHARED_FULL_BARRIER");
constexpr int X_HALVES_NT = 6;  // jobs of more than this many n-tiles copy their x slices as two K halves
#endif
#if MUSE_WGS_PHASE_A_PAD
static_assert(MUSE_WGS_X_HALVES, "MUSE_WGS_PHASE_A_PAD: builds with MUSE_WGS_X_HALVES");
static_assert((MUSE_WGS_PHASE_A_PAD & ~0xFBE) == 0 && (MUSE_WGS_PHASE_A_PAD & (MUSE_WGS_PHASE_A_PAD >> 1)) == 0,
              "MUSE_WGS_PHASE_A_PAD: bits 1..11 except 6, never two adjacent");
#endif
// phase-A n-tiles of a job of n_ n-tiles (n_ itself unless phase A has no stage loop for n_)
#define WGS_NTT_A(n_) ((n_) + (int)(((unsigned)MUSE_WGS_PHASE_A_PAD >> (n_)) & 1u))
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int WGS_SLOTS = 160;
constexpr int WGS_FIXW = WGS_NT * 512;
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}
// Per-stage cost by n-tiles (1..8) for phases A and B (1..255, fitted to measured phase times), one byte each
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
#if MUSE_WGS_JOB_TOKENS > 64
__device__ __forceinline__ int wgs_cost(const Smem& S, int pb, int cnt) {
  const int n = pb ? (cnt + 7) >> 3 : WGS_NTT_A((cnt + 7) >> 3);
  const unsigned long long t = pb ? S.wcB : S.wcA;
  if (n <= 8) return (int)((t >> (8 * (n - 1))) & 255ull);
  const int c8 = (int)(t >> 56);
  const int sl = pb ? 15 : 18;  // cost per n-tile beyond 8, phase B / phase A
  const int c = c8 + (n - 8) * sl;
  return c > 400 ? 400 : c;
}
#else
__device__ __forceinline__ int wgs_cost(const Smem& S, int pb, int cnt) {
  return (int)(((pb ? S.wcB : S.wcA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#endif
template <int NTT> struct WGSMMA;
template <> struct WGSMMA<1> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<2> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<3> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<4> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<5> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<6> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]),
                   "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]),
                   "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
                   "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]),
                   "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<7> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]),
                   "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
                   "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
                   "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
                   "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<8> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]),
                   "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
                   "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
                   "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
                   "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
#if MUSE_WGS_JOB_TOKENS > 64
template <> struct WGSMMA<9> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]),
                   "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
                   "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]), "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]),
                   "=f"(d[8][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
                   "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
                   "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]),
                   "+f"(d[8][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<10> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]),
                   "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
                   "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]), "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]),
                   "=f"(d[9][0]), "=f"(d[9][1]), "=f"(d[9][2]), "=f"(d[9][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, %44, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
                   "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
                   "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]),
                   "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<11> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43}, {%44, %45, %46, %47}, %48, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]),
                   "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
                   "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]), "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]),
                   "=f"(d[9][0]), "=f"(d[9][1]), "=f"(d[9][2]), "=f"(d[9][3]), "=f"(d[10][0]), "=f"(d[10][1]), "=f"(d[10][2]), "=f"(d[10][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43}, {%44, %45, %46, %47}, %48, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
                   "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
                   "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]),
                   "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<12> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]),
                   "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]),
                   "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]), "=f"(d[8][0]), "=f"(d[8][1]), "=f"(d[8][2]), "=f"(d[8][3]),
                   "=f"(d[9][0]), "=f"(d[9][1]), "=f"(d[9][2]), "=f"(d[9][3]), "=f"(d[10][0]), "=f"(d[10][1]), "=f"(d[10][2]), "=f"(d[10][3]), "=f"(d[11][0]), "=f"(d[11][1]), "=f"(d[11][2]),
                   "=f"(d[11][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
                   "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
                   "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]),
                   "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]),
                   "+f"(d[11][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
#endif
// phase A runs a CTA's trailing partial unit first (else it finishes last, exposed); returns sp: [sp, g1) then [g0, sp)
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;
  return (pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ void wgs_ranges_w(Smem& S);
// weights producer warp: every stage's 36 KB through the weight ring (TMA, lane 0), ahead of x by the whole ring
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)STAGE_BYTES;
      if (n >= WGS_NS) mbar_wait(S.bars + BW_E + ws, wph ^ 1);
      uint64_t* bar = S.bars + BW_F + ws;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(STAGE_BYTES) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * STAGE_BYTES)), "l"(src), "r"(STAGE_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
  }
}
// x producer: one bulk copy per stage (lane 0) of the job's x slice (N_pad x 512 B) from xA (phase A) or xB (phase B)
#if MUSE_WGS_PHASE_A_PAD
constexpr int WGS_XROWS = EMAX + 15 * JMAX;
#else
constexpr int WGS_XROWS = EMAX + 8 * JMAX;
#endif
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  // routing done (consumers arrive on barrier 7 after it): this idle warp computes the stage ranges during the x gather
  if ((threadIdx.x & 31) == 0) {
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
  }
  if ((threadIdx.x & 31) == 0) { S.wcA = p.wcA; S.wcB = p.wcB; }
  asm volatile("bar.sync 7, 64;\n" ::: "memory");
  __syncwarp();
  wgs_ranges_w(S);
  WS_JOIN();
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * STAGE_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#if MUSE_WGS_SHARED_FULL_BARRIER
  int wfn = 0, wfs = 0;  // weights full barrier: stages arrived on, slot, phase
  uint32_t wfph = 0;
#endif
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
#if MUSE_WGS_X_HALVES
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs) {
      if (gs == g1) gs = g0;
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
      if (j != curj) {
        curj = j;
        npad = (pb ? (S.jC[j] + 7) >> 3 : WGS_NTT_A((S.jC[j] + 7) >> 3)) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb) { POLL_GE(ld_acquire(p.xready + j), npad, 32); }
      }
      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
      if (pb) { POLL_GE(ld_acquire(p.doneAs + j * 16 + st), 8, 32); }
      // more than X_HALVES_NT n-tiles: K half h (ntt x 2 KB, contiguous in xA / xB) goes to the h-th of two x slots
      const int nh = npad > 8 * X_HALVES_NT ? 2 : 1;
      const uint32_t bytes = (uint32_t)npad * (nh == 2 ? 256u : 512u);
      // x arrives on the stage's weights full barrier, whose previous phase (stage wfn - 3) must complete first
      if (wfn >= WGS_NS) mbar_wait(S.bars + BW_F + wfs, wfph ^ 1);
      uint64_t* bar = S.bars + BW_F + wfs;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes * nh) : "memory");
      ++wfn;
      if (++wfs == WGS_NS) { wfs = 0; wfph ^= 1; }
#pragma unroll 1
      for (int h = 0; h < nh; ++h, ++n) {
        if (n >= WGS_NX) mbar_wait(S.bars + BX_E + xs, xph ^ 1);
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                     ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256 + (size_t)h * npad * 128), "r"(bytes),
                       "r"(smem_u32(bar)) : "memory");
        if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
      }
    }
#else
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
      if (n >= WGS_NX) mbar_wait(S.bars + BX_E + xs, xph ^ 1);
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb) { POLL_GE(ld_acquire(p.xready + j), npad, 32); }
      }
      // wait for the phase-A units that wrote stage st's inter columns
      if (pb) { POLL_GE(ld_acquire(p.doneAs + j * 16 + st), 8, 32); }
#if MUSE_WGS_SHARED_FULL_BARRIER
      // as above: the barrier's previous phase (stage n - 3) must complete first (implied by the x empty wait)
      if (n >= WGS_NS) mbar_wait(S.bars + BW_F + xs, xph ^ 1);
      uint64_t* bar = S.bars + BW_F + xs;
#else
      uint64_t* bar = S.bars + BX_F + xs;
#endif
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
#endif
  }
}
// Phase A's x gather (all consumer threads, once): this CTA's share of the jobs' padded rows into xA, counted in xready
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = threadIdx.x, nj = S.njF + S.njS;
  const int R = S.jrow[nj];
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;
  // a batch's row loads first, then the stores (a load cannot move above a possibly aliasing store)
  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
  constexpr int GB = 2;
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
#if MUSE_WGS_PHASE_A_PAD
          const int ntt = WGS_NTT_A((cnt + 7) >> 3);
#else
          const int ntt = (cnt + 7) >> 3;
#endif
#if MUSE_WGS_X_HALVES
          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + (ntt > X_HALVES_NT
                     ? ((((tid >> 4) * ntt + (r >> 3)) * 16 + (tid & 15)) * 8 + (r & 7))
                     : ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7)));
#else
          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
#endif
          {
            // words t, t + 8, t + 16, t + 24 of the group's 128 B (one 32 B sector per load), then one 16 B store
            const uint32_t* xr = reinterpret_cast<const uint32_t*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD) + (tid & ~7) * 4 + (tid & 7);
            v[k] = make_uint4(__ldg(xr), __ldg(xr + 8), __ldg(xr + 16), __ldg(xr + 24));
          }
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) *d[k] = v[k];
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
// Work deferred past the next segment's first wgmma group: kind 1 = release doneA for job j (phase A), kind 2 = add a
// split unit's stage count, finishing the unit if complete.
struct WgsPend { int kind, u, slot, nst; };
#if MUSE_WGS_PUBLISHER
// the WGS counters: [0, 640) phase-A split counts, [640, 1280) phase-B split counts, [1280, ...) doneAs (16 per job)
__device__ __forceinline__ int* wgs_cbase(const Params& p) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW);
}
// publisher queue in S.wc (route() is over by then): 128 entries per warpgroup, index << 8 | value, never reused
static_assert(NW * 32 >= 4 * 128, "the publisher queue aliases S.wc");
#define WGS_PUB_QUEUE(S_) (&(S_).wc[0][0])
#define WGS_PUB_ON (!(p.switches & 1))
// GPU-scope release add of a WGS counter (address a_, index i_, value v_) by thread 0 of warpgroup wg after its
// bar.sync: posted to the publisher, or (flag bit 20, or > 128 releases) a red.release.gpu here
#define WGS_RELEASE_ADD(a_, i_, v_) do { \
    const int xk_ = *reinterpret_cast<volatile int*>(&S.pubn[wg]); \
    if (WGS_PUB_ON && xk_ < 128) { \
      WGS_PUB_QUEUE(S)[wg * 128 + xk_] = ((i_) << 8) | (v_); \
      asm volatile("st.release.cta.shared.u32 [%0], %1;\n" ::"r"(smem_u32(&S.pubn[wg])), "r"(xk_ + 1) : "memory"); \
    } else { \
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(a_), "r"(v_) : "memory"); \
    } } while (0)
#else
#define WGS_RELEASE_ADD(a_, i_, v_) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(a_), "r"(v_) : "memory")
#endif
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
#if MUSE_WGS_X_HALVES
        st_keep_bf16(xb + (size_t)(ntt > X_HALVES_NT ? ((((col >> 7) * ntt + (tk >> 3)) * 16 + ((col & 127) >> 3)) * 64 + (tk & 7) * 8)
                                               : ((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8)),
                     __float2bfloat16(v));
#else
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16(v));
#endif
      }
    }
  } else {
    // y rows only (the final pass forms the sums of squares); normw is SGLang's effective weight (+ 0.f maps -0 to +0)
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = p.gsB[e] * TWO62;
    const float w0 = (0.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (0.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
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
    // release (cumulative over the barrier-ordered epilogue stores) for the producer; ub wrote half of B stage ub / 2
    if (wt == 0) WGS_RELEASE_ADD(p.doneAs + j * 16 + (ub >> 1), 1280 + j * 16 + (ub >> 1), 1);
    pd.kind = 0;
    return;
  }
  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  constexpr bool DF = PB;
  // phase B: the share holding stage 0 (processed last by its CTA) is the designated finisher (kind 3) and waits for
  // the other shares' fire-and-forget counts; in phase A the share whose acq_rel count completes the unit finishes it
  if constexpr (DF) {
    if (pd.kind == 2) {
      if (wt == 0) WGS_RELEASE_ADD(fc, PB * 640 + pd.slot * 4 + wg, pd.nst);
      pd.kind = 0;
      return;
    }
    if (wt == 0) { POLL_GE(ld_acquire(fc), 16 - pd.nst, 32); }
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
#if MUSE_WGS_OPTIONAL_FIXUP_FENCE
  if (p.switches & 2) asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#else
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#endif
  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
#if MUSE_WGS_PHASE_A_PAD
  const int ntt = PB ? (S.jC[j] + 7) >> 3 : WGS_NTT_A((S.jC[j] + 7) >> 3), r16 = ub * 16 + wg * 4 + wp;
#else
  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
#endif
  // two n-tiles' loads in flight before their zeroing stores (each load would wait behind possibly aliasing stores)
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
    if (wt == 0) WGS_RELEASE_ADD(p.doneAs + j * 16 + (ub >> 1), 1280 + j * 16 + (ub >> 1), 1);
  }
}
#if MUSE_WGS_PUBLISHER
// The publisher warp: lane w < 4 serves warpgroup w's queue; each batch of ready requests is published behind one
// fence.acq_rel.gpu (acquire of the posts, release for the red.relaxed adds).
__device__ __noinline__ void wgs_publisher(Smem& S, int* const cb) {
  WS_JOIN();
  const int lane = threadIdx.x & 31;
  const int* const q = WGS_PUB_QUEUE(S) + (lane & 3) * 128;
  int c = 0;
#pragma unroll 1
  for (;;) {
    int dn = 1, n = c;
    if (lane < 4) {
      asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(dn) : "r"(smem_u32(&S.pubd[lane])) : "memory");
      asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(n) : "r"(smem_u32(&S.pubn[lane])) : "memory");
    }
    const bool has = n != c;
    if (!__any_sync(0xffffffffu, has)) {
      if (__all_sync(0xffffffffu, dn != 0)) break;
      __nanosleep(64);
      continue;
    }
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#pragma unroll 1
    for (; c != n; ++c) {
      const int r = q[c];
      asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" ::"l"(cb + (r >> 8)), "r"(r & 255) : "memory");
    }
  }
}
#endif
#if MUSE_WGS_FUSED_PHASES
__device__ __forceinline__ void wgs_flush_rt(const Params& p, Smem& S, WgsPend& pd, const int pb) {
  if (pd.kind == 0) return;
  const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  const int UBL = pb ? 4 : 5;
  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  if (pd.kind == 1) {
    // release, as in wgs_flush
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
  int* fc = wgs_cnt(p, pb) + pd.slot * 4 + wg;
  const bool DF = pb;
  // designated finisher, as in wgs_flush
  if (DF) {
    if (pd.kind == 2) {
      if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(fc), "r"(pd.nst) : "memory");
      pd.kind = 0;
      return;
    }
    if (wt == 0) { POLL_GE(ld_acquire(fc), 16 - pd.nst, 32); }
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
  float* fb = wgs_fix(p, pb) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
  // two n-tiles' loads in flight, as in wgs_flush
  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
    float4 v[2];
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));
#pragma unroll 1
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) {
        *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
        const float4 vk = k ? v[1] : v[0];
        const float d4[4] = {vk.x, vk.y, vk.z, vk.w};
        if (pb) wgs_epi_tile<true>(p, S, j, r16, nt0 + k, d4); else wgs_epi_tile<false>(p, S, j, r16, nt0 + k, d4);
      }
  }
  if (wt == 0) *fc = 0;
  if (!pb) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
  }
}
#endif
// one segment (stages [s0, s1) of unit u) on NTT n-tiles: accumulate, then finish (whole unit) or hand off (split)
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
#if MUSE_WGS_X_HALVES
                                        int& seq, int& xseq, WgsPend& pd) {
#else
                                        int& seq, WgsPend& pd) {
#endif
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = 16u + p.zero;
  const uint32_t xring_s = smem_u32(ring + WGS_NS * STAGE_BYTES);
  float d[WGS_NT][4];
  // k16 steps per commit group: 2 fits every pipeline in the 96-register budget (else ptxas serializes them, C7512)
  constexpr int GS = 2;
  uint32_t af[2][GS][4];
  int prev = -1;
  // slot-0 descriptor and code pointer per segment; stages add their slot offset (no carry: smem address >> 4 < 2^14)
#if MUSE_WGS_X_HALVES
  constexpr bool HALVES = NTT > X_HALVES_NT;
  const uint64_t xd0 = wg_desc(xring_s, 128, HALVES ? 2048 : 4096);
#else
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
#endif
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
  const unsigned char* const sc0 = pc0 + 8192 + (wp * 32 + lane) * 8;
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
#if MUSE_WGS_X_HALVES
    const int ws = seq % WGS_NS, xs = xseq & 3;
    mbar_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u);
    const unsigned char* pc = pc0 + ws * STAGE_BYTES;
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
    int xs2 = xs;
    uint64_t xd2 = xd;
    if constexpr (HALVES) {
      xs2 = (xseq + 1) & 3;
      xd2 = xd0 + (uint64_t)(uint32_t)(xs2 * (WGS_XS >> 4));
    }
#else
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    mbar_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u);
    const unsigned char* pc = pc0 + ws * STAGE_BYTES;
#if !MUSE_WGS_SHARED_FULL_BARRIER
    mbar_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u);
#endif
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
#endif
    // codes and scales one 4-step group at a time (fewer live registers)
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
    // the lane's 8 scale bytes of the stage, [grp][h] (rows g / g + 8 per 64-K group); word 1 loads with group 1
    const uint32_t* const scp = reinterpret_cast<const uint32_t*>(sc0 + ws * STAGE_BYTES);
    uint32_t scw = scp[0];
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      const uint32_t sga = __byte_perm(scw, 0u, (lg & 1) ? 0x4342u : 0x4140u) * k16c + 0x5C005C00u;
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
        if (lg == 1) scw = scp[1];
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
          dq4(q, r0, r1, r2, r3);
          // scales stored [j][h]: one PRMT + one IMAD build both rows' scales; HMUL2 .H0_H0 / .H1_H1 broadcast them
          const uint32_t sgp = sga;
          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);
          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);
        }
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          else
            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
#if MUSE_WGS_X_HALVES
                             (HALVES && lg >= 2) ? xd2 + (uint64_t)(((lg - 2) * 4 + h * GS + jj) * 16)
                                              : xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
#else
                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
#endif
        }
        wg_commit();
        wg_wait<1>();
#if MUSE_WGS_X_HALVES
        if constexpr (HALVES) {
          if (ci == 2 * (4 / GS) && lane == 0) mbar_arrive1(S.bars + BX_E + xs);
        }
#endif
        if (ci == 0) {
          if (prev >= 0) {
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
            prev = -1;
          }
        }
        // the previous segment's deferred work, after commit group 3 of the first stage
        if (FIRST && ci == 3 && pd.kind) wgs_flush<PB>(p, S, pd);
      }
    }
#if MUSE_WGS_X_HALVES
    prev = xs2;
    ++seq;
    xseq += HALVES ? 2 : 1;
#else
    prev = xs;
    ++seq;
#endif
  };
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  wg_wait<0>();
  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
  if (slot >= 0) {
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
    // kind 3: this share is the unit's designated finisher (phase B, the share holding stage 0)
    pd = WgsPend{(PB && s0 == 0) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (!PB) pd = WgsPend{1, u, -1, 0};
}
#if MUSE_WGS_FUSED_PHASES
// wgs_seg with the phase as a run-time value (MUSE_WGS_FUSED_PHASES)
template <int NTT>
__device__ __forceinline__ void wgs_seg_rt(const Params& p, Smem& S, unsigned char* ring, const int pb, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  const int UBL = pb ? 4 : 5;
  const uint32_t k16c = 16u + p.zero;
  const uint32_t xring_s = smem_u32(ring + WGS_NS * STAGE_BYTES);
  float d[WGS_NT][4];
  // (as in wgs_seg)
  constexpr int GS = 2;
  uint32_t af[2][GS][4];
  int prev = -1;
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
  const unsigned char* const sc0 = pc0 + 8192 + (wp * 32 + lane) * 8;
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    mbar_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u);
    const unsigned char* pc = pc0 + ws * STAGE_BYTES;
    mbar_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u);
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
    const uint32_t* const scp = reinterpret_cast<const uint32_t*>(sc0 + ws * STAGE_BYTES);
    uint32_t scw = scp[0];
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      const uint32_t sga = __byte_perm(scw, 0u, (lg & 1) ? 0x4342u : 0x4140u) * k16c + 0x5C005C00u;
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
        if (lg == 1) scw = scp[1];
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
          dq4(q, r0, r1, r2, r3);
          const uint32_t sgp = sga;
          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);
          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);
        }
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
        if (FIRST && ci == 3 && pd.kind) {
          wgs_flush_rt(p, S, pd, pb);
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
  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
  if (slot >= 0) {
    float* fb = wgs_fix(p, pb) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
    pd = WgsPend{(pb && s0 == 0) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  if (pb) {
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<true>(p, S, j, r16, nt, d[nt]);
  } else {
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<false>(p, S, j, r16, nt, d[nt]);
    pd = WgsPend{1, u, -1, 0};
  }
}
#endif
template <bool PB>
#if MUSE_WGS_X_HALVES
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq,
                                          int& xseq) {
#else
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
#endif
  // (__forceinline__: an outlined CALL makes ptxas serialize every wgmma, C7510)
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    // a unit split between CTAs: its fixup slot is the CTA holding its first stage
#if WGS_CTA_REMAP
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? S.cta_rank : wgs_cta_of(S, PB, u << 4, gridDim.x));
#else
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
#endif
#if MUSE_WGS_PHASE_A_PAD
    const int ntt = PB ? (S.jC[u >> UBL] + 7) >> 3 : WGS_NTT_A((S.jC[u >> UBL] + 7) >> 3);
#else
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
#endif
#if MUSE_WGS_X_HALVES
    int xq = xseq;
#define WGS_SQ seq, xq
#else
#define WGS_SQ seq
#endif
#if MUSE_WGS_PHASE_A_PAD
    switch (ntt) {
      case 1: if constexpr (PB || !((MUSE_WGS_PHASE_A_PAD >> 1) & 1)) wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, WGS_SQ, pd); break;
      case 2: if constexpr (PB || !((MUSE_WGS_PHASE_A_PAD >> 2) & 1)) wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, WGS_SQ, pd); break;
      case 3: if constexpr (PB || !((MUSE_WGS_PHASE_A_PAD >> 3) & 1)) wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, WGS_SQ, pd); break;
      case 4: if constexpr (PB || !((MUSE_WGS_PHASE_A_PAD >> 4) & 1)) wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, WGS_SQ, pd); break;
      case 5: if constexpr (PB || !((MUSE_WGS_PHASE_A_PAD >> 5) & 1)) wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, WGS_SQ, pd); break;
      case 6: if constexpr (PB || !((MUSE_WGS_PHASE_A_PAD >> 6) & 1)) wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, WGS_SQ, pd); break;
      case 7: if constexpr (PB || !((MUSE_WGS_PHASE_A_PAD >> 7) & 1)) wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, WGS_SQ, pd); break;
      case 8: if constexpr (PB || !((MUSE_WGS_PHASE_A_PAD >> 8) & 1)) wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, WGS_SQ, pd); break;
      case 9: if constexpr (PB || !((MUSE_WGS_PHASE_A_PAD >> 9) & 1)) wgs_seg<PB, 9>(p, S, ring, u, s0, s1, slot, WGS_SQ, pd); break;
      case 10: if constexpr (PB || !((MUSE_WGS_PHASE_A_PAD >> 10) & 1)) wgs_seg<PB, 10>(p, S, ring, u, s0, s1, slot, WGS_SQ, pd); break;
      case 11: if constexpr (PB || !((MUSE_WGS_PHASE_A_PAD >> 11) & 1)) wgs_seg<PB, 11>(p, S, ring, u, s0, s1, slot, WGS_SQ, pd); break;
      default: wgs_seg<PB, 12>(p, S, ring, u, s0, s1, slot, WGS_SQ, pd); break;
    }
#else
    switch (ntt) {
      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, WGS_SQ, pd); break;
      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, WGS_SQ, pd); break;
      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, WGS_SQ, pd); break;
#if MUSE_WGS_MAX_NTILES == 4
      default: wgs_seg<PB, MUSE_WGS_MAX_NTILES>(p, S, ring, u, s0, s1, slot, WGS_SQ, pd); break;
#else
      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, WGS_SQ, pd); break;
      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, WGS_SQ, pd); break;
      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, WGS_SQ, pd); break;
      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, WGS_SQ, pd); break;
      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, WGS_SQ, pd); break;
#endif
    }
#endif
#if MUSE_WGS_X_HALVES
    xseq += ntt > X_HALVES_NT ? 2 * (s1 - s0) : s1 - s0;
#endif
#undef WGS_SQ
    gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);
}
#if MUSE_WGS_FUSED_PHASES
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G);
// MUSE_WGS_FUSED_PHASES: one segment loop over per-n-tile cases shared by phases A and B (opaque ntt copies keep them)
static_assert(MUSE_WGS_MAX_NTILES == 4, "MUSE_WGS_FUSED_PHASES: the 1..4 n-tile build");
__device__ __forceinline__ void wgs_phases_fused(const Params& p, Smem& S, unsigned char* ring, int& seq) {
  WgsPend pd{0, 0, 0, 0};
  int pb = 0;
  int gs = wgs_split(0, S.wgr[0], S.wgr[1]), ge = S.wgr[1];
#pragma unroll 1
  for (;;) {
    if (gs >= ge) {
      const int a0 = S.wgr[2 * pb], a1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; }
      else if (pb == 0) { wgs_flush<false>(p, S, pd); pb = 1; gs = wgs_split(1, S.wgr[2], S.wgr[3]); ge = S.wgr[3]; continue; }
      else break;
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, pb, u << 4, gridDim.x));
    const int ntt = (S.jC[u >> (pb ? 4 : 5)] + 7) >> 3;
    int k2 = ntt, k3 = ntt, k4 = ntt;
    asm volatile("" : "+r"(k2));
    asm volatile("" : "+r"(k3));
    asm volatile("" : "+r"(k4));
    if (k4 >= 4) wgs_seg_rt<4>(p, S, ring, pb, u, s0, s1, slot, seq, pd);
    else if (k3 == 3) wgs_seg_rt<3>(p, S, ring, pb, u, s0, s1, slot, seq, pd);
    else if (k2 == 2) wgs_seg_rt<2>(p, S, ring, pb, u, s0, s1, slot, seq, pd);
    else wgs_seg_rt<1>(p, S, ring, pb, u, s0, s1, slot, seq, pd);
    gs += s1 - s0;
  }
  wgs_flush<true>(p, S, pd);
}
#endif
// cost-weighted stage ranges: per-stage cost by the job's n-tiles, prefixes per job and phase (S.wcp, S.wcpB), all
// 32-bit (tot * c < 2^32: tot <= 136 jobs x 512 stages x 255 x 132)
// the stage whose cost interval holds position x (phase pb)
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)wgs_cost(S, pb, S.jC[lo]);
  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
// this CTA's stage ranges by the x producer warp: costs and prefixes by warp scans, then lanes 0..3 search the 4 bounds
__device__ __noinline__ void wgs_ranges_w(Smem& S) {
  const int lane = threadIdx.x & 31, nj = S.njF + S.njS;
  uint32_t ca = 0, cb = 0;
  for (int j0 = 0; j0 < nj; j0 += 32) {
    const int j = j0 + lane;
    const int c = j < nj ? S.jC[j] : 1;
    const uint32_t a = j < nj ? (uint32_t)wgs_cost(S, 0, c) << 9 : 0u;
    const uint32_t b = j < nj ? (uint32_t)wgs_cost(S, 1, c) << 8 : 0u;
    uint32_t ia = a, ib = b;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const uint32_t ta = __shfl_up_sync(0xffffffffu, ia, d), tb = __shfl_up_sync(0xffffffffu, ib, d);
      if (lane >= d) { ia += ta; ib += tb; }
    }
    if (j < nj) { S.wcp[j] = (int)(ca + ia - a); S.wcpB[j] = (int)(cb + ib - b); }
    ca += __shfl_sync(0xffffffffu, ia, 31);
    cb += __shfl_sync(0xffffffffu, ib, 31);
  }
  if (lane == 0) { S.wcp[nj] = (int)ca; S.wcpB[nj] = (int)cb; S.wtot = ca; S.wtotB = cb; }
  __syncwarp();
  if (lane < 4) {
#if WGS_CTA_REMAP
    const int pb = lane >> 1, c = S.cta_rank + (lane & 1), G = (int)gridDim.x;
#else
    const int pb = lane >> 1, c = (int)blockIdx.x + (lane & 1), G = (int)gridDim.x;
#endif
    const uint32_t tot = pb ? cb : ca;
    // nj == 0 (no local routes): every range is empty and the final pass writes zeros (wgs_stage_at would read jC[0])
    S.wgr[lane] = (c == G || nj == 0) ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  }
  __syncwarp();
}
// the CTA whose range holds stage s (the fixup slot of a split unit is the CTA holding its first stage)
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(S, pb, S.jC[j]);
  // largest c with floor(tot * c / G) < xe
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}
#if MUSE_WGS_STREAMED_FINAL
// Streamed final: every ybuf element is a single-use message whose value (the scratch starts as NaN) marks it ready.
__device__ __forceinline__ float4 ld_relaxed_f4(const float4* p) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return make_float4(__uint_as_float(v.x), __uint_as_float(v.y),
                     __uint_as_float(v.z), __uint_as_float(v.w));
}
__device__ __forceinline__ bool not_nan4(float4 v) {
  return !isnan(v.x) && !isnan(v.y) && !isnan(v.z) && !isnan(v.w);
}
__device__ __forceinline__ void st_nan4(float4* p) {
  const unsigned n = 0x7fc00000u;
  asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%1,%1,%1};"
               :: "l"(p), "r"(n) : "memory");
}

__device__ __forceinline__ void final_streamed(const Params& p, Smem& S, __nv_bfloat16* xbuf) {
  static_assert(HD == NT * 8, "8 columns per thread");
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  float* red = reinterpret_cast<float*>(xbuf);
  float4* stg = reinterpret_cast<float4*>(reinterpret_cast<unsigned char*>(xbuf) + 1024);
  CTA_SYNC();
  for (;;) {
    if (tid == 0) S.unit_next2 = atomicAdd(p.ctr + 6, 1);
    CTA_SYNC();
    const int tk = S.unit_next2;
    if (tk >= p.M) break;
    int* qv = reinterpret_cast<int*>(red + NW * 8 + 8);
    float* wv = red + NW * 8 + 16;
    float ps[8];
    if (tid < 8) {
      qv[tid] = S.pos[tk * 8 + tid];
      wv[tid] = p.topk_w[tk * 8 + tid];
    }
    CTA_SYNC();
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      ps[sl] = 0.f;
      if (qv[sl] >= 0) {
        float4* src = reinterpret_cast<float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
        float4 a, b;
        for (unsigned it = 0;; ++it) {
          a = ld_relaxed_f4(src); b = ld_relaxed_f4(src + 1);
          if (__all_sync(0xffffffffu, not_nan4(a) && not_nan4(b))) break;
          // Fail closed: never consume an unfinished row after a timeout.
          if (it == (1u << 20)) asm volatile("trap;");
          __nanosleep(64);
        }
        ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w
                 + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        stg[(2 * sl) * NT + tid] = a;
        stg[(2 * sl + 1) * NT + tid] = b;
        // This token is the sole reader of this route. Pass two uses stg only.
        st_nan4(src); st_nan4(src + 1);
      }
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
      red[NW * 8 + tid] = tsum;
    }
    CTA_SYNC();
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
    for (int sl = 0; sl < 8; ++sl)
      if (qv[sl] >= 0) {
        const float r = wv[sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + MUSE_WGS_POST_EPS);
        const float4 a = stg[(2 * sl) * NT + tid], b = stg[(2 * sl + 1) * NT + tid];
        acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
        acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
      }
    uint4 o;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      ow[i] = *reinterpret_cast<uint32_t*>(&v);
    }
    *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
    CTA_SYNC();
  }
  // Every token was claimed once and every used row reset before arrival.
  // Other CTAs can exit; only the last resets flags after all producers/finals.
  __threadfence();
  CTA_SYNC();
  if (tid == 0) {
    const int old = atomicAdd(p.ctr + 4 + (S.gen & 1), 1);
    S.unit_next2 = old == (int)gridDim.x - 1;
  }
  CTA_SYNC();
  if (S.unit_next2) {
    for (int i = tid; i < JMAX; i += NT) { p.doneA[i] = 0; p.xready[i] = 0; }
    for (int i = tid; i < JMAX * 16; i += NT) p.doneAs[i] = 0;
    if (tid < 2) p.ctr[tid] = 0;
    if (tid == 0) p.ctr[6] = 0;
    CTA_SYNC();
    if (tid == 0) atomicAdd(p.ctr + 3, 1);
  }
}
#endif

template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = threadIdx.x;
  // PDL: everything below reads the previous kernel's outputs (routing, x) or writes scratch, so wait here
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (tid >= NT) {
#if MUSE_WGS_SETMAXNREG
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(32) : "memory");
    if (tid >= NT + 64) { if (tid < NT + 96) wgs_publisher(S, wgs_cbase(p)); return; }
#elif MUSE_WGS_PUBLISHER
    if (tid >= NT + 64) { wgs_publisher(S, wgs_cbase(p)); return; }
#endif
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
#if MUSE_WGS_SETMAXNREG
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(112) : "memory");
#endif
  // prefetch x into L2 (one 128 B line per thread-iteration) for the x gather
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  // The table-decode path's E4M3 scale table: empty here; the loop stays (dropping it changes the generated code).
  constexpr int LUT_ENTRIES = 0;
  for (int i = tid; i < LUT_ENTRIES; i += NT) {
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
    // full slots (TMA tx), empty slots (one arrival per consumer warp), partials ready (every consumer thread),
    // partial buffer free (the epilogue warpgroup)
#if MUSE_WGS_SHARED_FULL_BARRIER
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 2 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#else
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#endif
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    S.preissued = 0;
#if WGS_CTA_REMAP
    {
      const bool rp_ = (p.switches & 8) != 0;
      S.cta_rank = (rp_ && (gridDim.x % 137u) != 0u) ? (int)((blockIdx.x * 137u) % gridDim.x) : (int)blockIdx.x;
    }
#endif
#if MUSE_WGS_PUBLISHER
    for (int k = 0; k < 4; ++k) { S.pubn[k] = 0; S.pubd[k] = 0; }
#endif
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
    // the generation can only change at this launch's grid barrier, which every CTA reaches after this point
  }
  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
  route(p, S);
  if (tid < 32) {
    const int nj = S.njF + S.njS;
    int carry = 0;
    for (int j0 = 0; j0 < nj; j0 += 32) {
      const int j = j0 + tid;
#if MUSE_WGS_PHASE_A_PAD
      const int v = j < nj ? (WGS_NTT_A((S.jC[j] + 7) >> 3) << 3) : 0;
#else
      const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
#endif
      int incl = v;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (tid >= d) incl += t; }
      if (j < nj) S.jrow[j] = carry + incl - v;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (tid == 0) S.jrow[nj] = carry;
  }
  CTA_SYNC();
  // phase A's x into xA (this CTA's share) before the producers start, so its reads do not queue behind the weights
  wgs_gather(p, S);
  WS_JOIN();
  {
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
#if MUSE_WGS_X_HALVES
    int seq = 0, xseq = 0;
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq, xseq);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq, xseq);
#else
    int seq = 0;
#if MUSE_WGS_FUSED_PHASES
    wgs_phases_fused(p, S, ring, seq);
#else
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
#endif
#endif
#if MUSE_WGS_PUBLISHER
    if ((tid & 127) == 0)
      asm volatile("st.release.cta.shared.u32 [%0], %1;\n" ::"r"(smem_u32(&S.pubd[tid >> 7])), "r"(1) : "memory");
#endif
  }
  // PDL: the next kernel may start its prologue (its griddepcontrol.wait still waits for this whole grid)
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // p.ef launches (<= 64 tokens): moe_final (the PDL dependent) runs the final combine and the flag zeroing
  if (p.ef) return;
#if MUSE_WGS_STREAMED_FINAL
  if (p.streamed_final) { final_streamed(p, S, xbuf); return; }
#endif
  // grid barrier on this launch's counter (two by generation, the other zeroed); last arriver bumps the generation
  CTA_SYNC();
  // arrive now; the final pass waits after one dry iteration (so its code is warm); the arrival rank picks the tokens
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    S.unit_next2 = old;
  }
  CTA_SYNC();
  const int frank = S.unit_next2;
  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos] per token row; pass 1 sums y^2 per route, pass 2 re-reads
  {
    static_assert(HD == NT * 8, "8 columns per thread");
    float* red = reinterpret_cast<float*>(xbuf);
    float4* stg = reinterpret_cast<float4*>(reinterpret_cast<unsigned char*>(xbuf) + 1024);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    // tokens by arrival rank (r, r + G, ...); all but the last CTA (bit 22: last 8) run one dry iteration (warm code)
    const int G = gridDim.x;
    bool fwait = true;
#pragma unroll 1
#if MUSE_WGS_PUBLISHER || MUSE_WGS_OPTIONAL_FIXUP_FENCE
    for (int tk = frank >= G - ((p.switches & 4) ? 8 : 1) ? frank : -1;;) {
#else
    for (int tk = frank == G - 1 ? frank : -1;;) {
#endif
      if (tk >= 0 && fwait) {
        if (tid == 0) {
          const int* bc = p.ctr + 4 + (S.gen & 1);
          POLL_FLAG_GE(bc, -1, G, 64);
        }
        CTA_SYNC();
        // phases A and B are over everywhere: zero the per-launch flags for the next launch (this CTA's share)
        {
          const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
          if (i0 < 2) p.ctr[i0] = 0;
          for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
          for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
          for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
        }
        fwait = false;
      }
      if (tk >= p.M) break;
      const bool dry = tk < 0;
      const int tkx = dry ? 0 : tk;
      int qv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) qv[sl] = dry ? (int)blockIdx.x : (int)S.pos[tkx * 8 + sl];
      float wv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) wv[sl] = p.topk_w[tkx * 8 + sl];
      float ps[8];
#if MUSE_WGS_PUBLISHER
      static_assert(8 % WGS_FINAL_BATCH == 0, "the final pass loads a token's 8 routes in equal batches");
#pragma unroll
      for (int s0 = 0; s0 < 8; s0 += WGS_FINAL_BATCH) {
        float4 la[WGS_FINAL_BATCH], lb[WGS_FINAL_BATCH];
#pragma unroll
        for (int k = 0; k < WGS_FINAL_BATCH; ++k) {
          const int sl = s0 + k;
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)(qv[sl] >= 0 ? qv[sl] : 0) * HD) + tid * 2;
          la[k] = make_float4(0.f, 0.f, 0.f, 0.f);
          lb[k] = la[k];
          if (qv[sl] >= 0 && (!dry || lane == 0)) { la[k] = __ldcg(src); lb[k] = __ldcg(src + 1); }
        }
#pragma unroll
        for (int k = 0; k < WGS_FINAL_BATCH; ++k) {
          const int sl = s0 + k;
          const float4 a = la[k], b = lb[k];
          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
          if (qv[sl] >= 0) {
            stg[(2 * sl) * NT + tid] = a;
            stg[(2 * sl + 1) * NT + tid] = b;
          }
        }
      }
#else
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        ps[sl] = 0.f;
        if (qv[sl] >= 0) {
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = a;
          if (!dry || lane == 0) { a = __ldcg(src); b = __ldcg(src + 1); }
          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
          stg[(2 * sl) * NT + tid] = a;
          stg[(2 * sl + 1) * NT + tid] = b;
        }
      }
#endif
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
        red[NW * 8 + tid] = tsum;
      }
      CTA_SYNC();
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {
          const float r = wv[sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + MUSE_WGS_POST_EPS);
          const float4 a = stg[(2 * sl) * NT + tid], b = stg[(2 * sl + 1) * NT + tid];
          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
        }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
      if (!dry) *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();
      tk = dry ? frank : tk + G;
    }
  }
}

__global__ void __launch_bounds__(NT, 1) moe_final(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  float* red = reinterpret_cast<float*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  float4* stg = reinterpret_cast<float4*>(reinterpret_cast<unsigned char*>(red) + 1024);
  const int tid = threadIdx.x;
  // no grid barrier here: let the next kernel start as early as moe_fused would
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // routing tables: route() reads only topk_ids (complete before moe_fused started, which preceded this launch)
  route(p, S);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;
    for (int i = i0; i < JMAX; i += G * NT) { p.doneA[i] = 0; p.xready[i] = 0; }
    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
  }
  const int lane = tid & 31, warp = WARP_IDX(tid);
  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
      int qv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
      float wv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) wv[sl] = p.topk_w[tk * 8 + sl];
      float ps[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        ps[sl] = 0.f;
        if (qv[sl] >= 0) {
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
          stg[(2 * sl) * NT + tid] = a;
          stg[(2 * sl + 1) * NT + tid] = b;
        }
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
        red[NW * 8 + tid] = tsum;
      }
      CTA_SYNC();
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {
          const float r = wv[sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + MUSE_WGS_POST_EPS);
          const float4 a = stg[(2 * sl) * NT + tid], b = stg[(2 * sl + 1) * NT + tid];
          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
        }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();
  }
}
}

// ---- host side ----

static size_t wgs_smem_bytes() {
  const size_t base = ((sizeof(muse_wgs::Smem) + 127) / 128) * 128;
  return base + (size_t)muse_wgs::WGS_NS * muse_wgs::STAGE_BYTES + (size_t)muse_wgs::WGS_NX * muse_wgs::WGS_XS;
}

// Stage-cost tables (phase A, phase B) for launches of up to 64, 65..192 and more tokens, tuned on the model's routing
namespace muse_wgs {
constexpr int WGS_CA0[8] = {112, 160, 165, 170, 175, 185, 200, 207}, WGS_CB0[8] = {100, 104, 115, 123, 132, 144, 156, 174}, WGS_CA1[8] = {112, 136, 141, 160, 176, 189, 204, 212}, WGS_CB1[8] = {100, 104, 115, 123, 132, 144, 156, 174},
              WGS_CA2[8] = {112, 123, 138, 149, 159, 170, 198, 200}, WGS_CB2[8] = {100, 114, 121, 132, 147, 157, 171, 185};
static_assert(WGS_CA0[0] > 0 && WGS_CA1[0] > 0 && WGS_CA2[0] > 0 && WGS_CB0[0] > 0 && WGS_CB1[0] > 0 && WGS_CB2[0] > 0 &&
              WGS_CA0[7] < 256 && WGS_CA1[7] < 256 && WGS_CA2[7] < 256 && WGS_CB0[7] < 256 && WGS_CB1[7] < 256 &&
              WGS_CB2[7] < 256, "WGS cost tables: 1..255");
}
static unsigned long long g_wgs_cost[3][2] = {{muse_wgs::wgs_pack8(muse_wgs::WGS_CA0), muse_wgs::wgs_pack8(muse_wgs::WGS_CB0)},
                                            {muse_wgs::wgs_pack8(muse_wgs::WGS_CA1), muse_wgs::wgs_pack8(muse_wgs::WGS_CB1)},
                                            {muse_wgs::wgs_pack8(muse_wgs::WGS_CA2), muse_wgs::wgs_pack8(muse_wgs::WGS_CB2)}};

namespace sglang {

namespace muse_wgs_host {

inline int64_t numel(const tvm::ffi::TensorView& t) {
  int64_t n = 1;
  for (int i = 0; i < t.ndim(); ++i) n *= t.size(i);
  return n;
}

}

// One MoE layer (<= muse_wgs::MMAX tokens) into out [M, HD] BF16; routes to experts outside [lo, lo + nloc) are
// skipped (out is this rank's partial sum). flags: bit 0 PDL; switches 20: no publisher, 21: fence before reading
// back split partials, 22: last 8 CTAs skip the dry iteration, 23: permute stream-K positions; 24: streamed final
// (MUSE_WGS_STREAMED_FINAL builds, own scratch).
void moe_nvfp4_wgs_run(tvm::ffi::TensorView w13, tvm::ffi::TensorView w2, tvm::ffi::TensorView gs13,
                       tvm::ffi::TensorView gs2, tvm::ffi::TensorView lut, tvm::ffi::TensorView norm_w,
                       tvm::ffi::TensorView scratch0, tvm::ffi::TensorView scratch1, tvm::ffi::TensorView scratch2,
                       tvm::ffi::TensorView x, tvm::ffi::TensorView ids, tvm::ffi::TensorView tw,
                       tvm::ffi::TensorView out, int64_t lo, int64_t nloc, int64_t grid, int64_t flags) {
  using host::RuntimeCheck;
  RuntimeCheck(x.ndim() == 2 && x.size(1) == muse_wgs::HD, "x must be [M, ", muse_wgs::HD, "]");
  RuntimeCheck(ids.ndim() == 2 && ids.size(0) == x.size(0) && ids.size(1) == 8, "topk_ids must be [M, 8]");
  RuntimeCheck(tw.ndim() == 2 && tw.size(0) == x.size(0) && tw.size(1) == 8, "topk_weights must be [M, 8]");
  RuntimeCheck(out.ndim() == 2 && out.size(0) == x.size(0) && out.size(1) == muse_wgs::HD, "out must be [M, HD]");
  RuntimeCheck(x.size(0) <= muse_wgs::MMAX, "at most ", muse_wgs::MMAX, " tokens per launch");
  muse_wgs::Params p;
  // The WGS variants read only the WGS weight copies; the other copies' pointers alias them.
  const auto* wa = static_cast<const unsigned char*>(w13.data_ptr());
  const auto* wb = static_cast<const unsigned char*>(w2.data_ptr());
  p.wA = reinterpret_cast<const uint4*>(wa); p.sA = reinterpret_cast<const uint4*>(wa);
  p.gsA = static_cast<const float*>(gs13.data_ptr());
  p.wB = reinterpret_cast<const uint4*>(wb); p.sB = reinterpret_cast<const uint4*>(wb);
  p.gsB = static_cast<const float*>(gs2.data_ptr());
  p.lut = static_cast<const uint32_t*>(lut.data_ptr()); p.normw = static_cast<const __nv_bfloat16*>(norm_w.data_ptr());
  p.wAf = wa; p.wBf = wb; p.wAu = wa; p.wBu = wb; p.wAn = wa; p.wBn = wb;
  p.wAs = wa; p.wBs = wb;
  RuntimeCheck(muse_wgs_host::numel(scratch1) >= (int64_t)muse_wgs::EMAX + (int64_t)muse_wgs::EMAX * muse_wgs::HD + (int64_t)muse_wgs::WGS_FIXF,
               "scratch1 needs the stream-K fixup area after ybuf");
  p.zero = 0;
#if MUSE_WGS_PUBLISHER || MUSE_WGS_OPTIONAL_FIXUP_FENCE
  p.switches = (int)((flags >> 20) & 15);
#endif
  p.x = static_cast<const __nv_bfloat16*>(x.data_ptr()); p.topk_ids = static_cast<const int*>(ids.data_ptr());
  p.topk_w = static_cast<const float*>(tw.data_ptr());
  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
#if MUSE_WGS_STREAMED_FINAL
  p.streamed_final = ((flags >> 24) & 1) && p.M >= 128;
#endif
#if MUSE_WGS_MAX_NTILES == 4
  RuntimeCheck(p.M <= 8 * MUSE_WGS_MAX_NTILES, "this build takes at most ", 8 * MUSE_WGS_MAX_NTILES, " tokens per launch");
#endif
  RuntimeCheck(((uintptr_t)ids.data_ptr() & 15) == 0, "topk_ids must be 16 B aligned");
  int* ib = static_cast<int*>(scratch0.data_ptr());
  p.ctr = ib; p.doneA = ib + 8;
  p.ss = static_cast<float*>(scratch1.data_ptr());
  RuntimeCheck(muse_wgs_host::numel(scratch0) >= 8 + 1024 + muse_wgs::EMAX, "scratch0 needs the second ss copy");
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
  p.ybuf = p.ss + muse_wgs::EMAX;
  p.inter = static_cast<__nv_bfloat16*>(scratch2.data_ptr());
  RuntimeCheck(muse_wgs_host::numel(scratch2) >= ((int64_t)muse_wgs::EMAX + 2 * (int64_t)muse_wgs::WGS_XROWS) * muse_wgs::HD,
               "scratch2 needs xA / xB after inter");
  p.xA = p.inter + (size_t)muse_wgs::EMAX * muse_wgs::HD;
  p.xB = p.xA + (size_t)muse_wgs::WGS_XROWS * muse_wgs::HD;
  p.xready = ib + 8 + 512;
  p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)muse_wgs::EMAX * muse_wgs::HD + (size_t)2 * muse_wgs::WGS_SLOTS * 4 * muse_wgs::WGS_FIXW) +
             2 * muse_wgs::WGS_SLOTS * 4;
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.dbg = nullptr;
  p.ef = p.M <= 64 ? 1 : 0;
  {
    const int bk = p.M <= 64 ? 0 : (p.M <= 192 ? 1 : 2);
    p.wcA = g_wgs_cost[bk][0]; p.wcB = g_wgs_cost[bk][1];
  }
  const bool pdl = (flags & 1) != 0;
  static bool attr = false;
  const size_t sm = wgs_smem_bytes();
  if (!attr) {
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(muse_wgs::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(muse_wgs::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm));
    attr = true;
  }
  cudaStream_t st = host::LaunchKernel::resolve_device(x.device());
  if (pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)grid);
    cfg.blockDim = dim3(muse_wgs::NTL);
    cfg.dynamicSmemBytes = sm;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (p.M >= 64) host::RuntimeDeviceCheck(cudaLaunchKernelEx(&cfg, muse_wgs::moe_fused<true>, p));
    else host::RuntimeDeviceCheck(cudaLaunchKernelEx(&cfg, muse_wgs::moe_fused<false>, p));
  } else {
    if (p.M >= 64) muse_wgs::moe_fused<true><<<(int)grid, muse_wgs::NTL, sm, st>>>(p);
    else muse_wgs::moe_fused<false><<<(int)grid, muse_wgs::NTL, sm, st>>>(p);
    host::RuntimeDeviceCheck(cudaGetLastError());
  }
  if (p.ef) {
    const size_t smF = ((sizeof(muse_wgs::Smem) + 127) / 128) * 128 + 1024 + (size_t)16 * muse_wgs::NT * 16;
    static bool attrF = false;
    if (!attrF) {
      host::RuntimeDeviceCheck(cudaFuncSetAttribute(muse_wgs::moe_final, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smF));
      attrF = true;
    }
    cudaLaunchConfig_t cf = {};
    cf.gridDim = dim3((unsigned)(p.M < (int)grid ? (p.M > 0 ? p.M : 1) : (int)grid));
    cf.blockDim = dim3(muse_wgs::NT);
    cf.dynamicSmemBytes = smF;
    cf.stream = st;
    cudaLaunchAttribute af[1];
    af[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    af[0].val.programmaticStreamSerializationAllowed = 1;
    cf.attrs = af;
    cf.numAttrs = 1;
    host::RuntimeDeviceCheck(cudaLaunchKernelEx(&cf, muse_wgs::moe_final, p));
  }
}

}
