// SPDX-License-Identifier: Apache-2.0
//
// Adapted from vjeux's muse_moe_w4a16 kernel for the Open Kernel Challenge (Apache License 2.0); trimmed to its
// RS-wgmma ("WGS") build and wrapped for SGLang's JIT.
//
// MuseSpark NVFP4 W4A16 routed experts on Hopper, one persistent kernel per chunk of <= 2048 tokens:
//
//   out[t] = sum_s topk_w[t, s] * rms_norm(norm_w * y[t, s])     (local routes only; BF16 [M, 4096] partial)
//   y[t, s] = down_e(silu(gate_e(x[t])) * up_e(x[t])),  e = topk_ids[t, s] - local_expert_offset
//
// 1. Routing: every CTA redundantly sorts the chunk's (token, slot) entries by local expert and cuts each expert's
//    tokens into jobs of <= 64 tokens.
// 2. Phase A (gate/up GEMM + SwiGLU) and phase B (down GEMM) split their work, (job, 256-row unit, 16 K stages of
//    256), over the persistent grid by modeled cost (stream-K). Each stage's 36 KB of packed NVFP4 weights is streamed
//    by a TMA producer warp; a second producer warp copies the stage's activation slice. Four consumer warpgroups
//    dequantize the E2M1 codes and E4M3 block scales into BF16 registers and run wgmma m64nNk16 (A from registers,
//    x from shared memory), 64 rows each. A unit cut between CTAs is summed from their stored partial sums in CTA
//    order, so the result does not depend on timing (the output is bitwise repeatable).
//    Phase A writes the SwiGLU output straight into phase B's activation layout and releases it per K stage, so
//    phase B starts while phase A is still running elsewhere.
// 3. A grid barrier, then each token's routes are normalized (weight-first post-expert RMSNorm) and summed.
//
// The weights are the checkpoint's NVFP4 bytes permuted into the layout below at load time (see
// sglang/kernels/ops/moe/muse_spark_moe_w4a16_wgs.py); nothing is requantized. Numerics follow SGLang's Marlin path:
// FP32 accumulation, BF16 GEMM1 output and SwiGLU, BF16 GEMM2 output, FP32 norm and route sum.
//
// Large chunks: a batch over 384 tokens runs a second instantiation (Smem<true>) with no per-route table in shared
// memory, so an expert is streamed once per FT_T tokens rather than once per 384 tokens. Each CTA routes only the tokens
// it finishes and pushes their x rows into xA itself; the CTAs exchange per-expert route counts through scratch to agree
// on the sort. Scratch holds every route of a chunk (a token may have all 8 local), which sets the chunk limit.
//
// The launch must have every CTA resident (cross-CTA waits), so it is a cooperative launch of one CTA per SM. All
// state that survives a launch lives in one zero-initialised scratch buffer per device; every launch leaves its flags
// zeroed and bumps a generation counter, so any number of layers and CUDA graphs can share it on one stream.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace sglang::moe_w4a16 {

constexpr int HD = 4096, ID = 4096;        // hidden and expert intermediate size
constexpr int TOP_K = 8;
constexpr int MAX_LOCAL_EXPERTS = 32;      // one lane per local expert in the routing scans
constexpr int NW = 16, NT = NW * 32;       // consumer warps: 4 warpgroups
constexpr int NTL = NT + 64;               // + the weight and activation producer warps
constexpr int FT_T = 64, SK_T = 8;         // max tokens of a job (an expert with <= SK_T tokens is one job)
constexpr int MMAX = 384, EMAX = MMAX * TOP_K, JMAX = MAX_LOCAL_EXPERTS + EMAX / FT_T + 8;
constexpr int MMAX_L = 2048, EMAX_L = MMAX_L * TOP_K, JMAX_L = MAX_LOCAL_EXPERTS + EMAX_L / FT_T + 8;  // large chunks
constexpr int UNIT_BYTES = 36864;          // one K stage of a 256-row unit: 4 warpgroups x WGS_PIECE
constexpr int WGS_PIECE = 9216;            // one warpgroup's stage: 8 KB codes + 1 KB scales
constexpr int WGS_NS = 3;                  // weight ring slots
constexpr int WGS_NX = 3;                  // activation ring slots
// Prefetch tuning (compile-time; prefetches only, so the output does not depend on either value): the L2 prefetch
// depth in stages, and the largest small chunk whose weight warp prefetches ahead (0 = never). Off: on an H200 with cold
// weights the prefetch-ahead cost 9-23 us per layer at M <= 64 (extra HBM traffic ahead of the ring it competes with).
#ifndef MOE_W4A16_PREFETCH_STAGES
#define MOE_W4A16_PREFETCH_STAGES 4
#endif
#ifndef MOE_W4A16_PREFETCH_MAX_TOKENS
#define MOE_W4A16_PREFETCH_MAX_TOKENS 0
#endif
constexpr int WGS_PF = MOE_W4A16_PREFETCH_STAGES;         // weight stages prefetched into L2 ahead of the ring
constexpr int WGS_PF_T = MOE_W4A16_PREFETCH_MAX_TOKENS;   // chunks of up to this many tokens prefetch
static_assert(WGS_PF >= 1 && WGS_PF_T >= 0, "prefetch tuning");
constexpr int WGS_NT = FT_T / 8;           // max n-tiles of a job
constexpr int WGS_XS = WGS_NT * 4096;      // an activation slot: up to FT_T rows x 256 K
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;  // mbarriers: weights full / empty, x full / empty
constexpr int WGS_SLOTS = 160;             // per-CTA split-unit slots per phase (> grid)
constexpr int WGS_FIXW = WGS_NT * 512;     // partial-sum floats per (CTA, share, warpgroup): [n-tile][128 threads][4]
constexpr int WGS_XROWS = EMAX + 8 * JMAX; // padded activation rows of all jobs, upper bound
constexpr int WGS_XROWS_L = EMAX_L + 8 * JMAX_L;
constexpr float TWO62 = 4.611686018427388e18f;  // the dequantized codes carry 2^-126, the decoded scales 2^64
constexpr int W13_EXPERT_BYTES = 2 * ID / 256 * 16 * UNIT_BYTES;  // 32 units x 16 stages
constexpr int W2_EXPERT_BYTES = HD / 256 * 16 * UNIT_BYTES;       // 16 units x 16 stages

// Byte offsets into the per-device scratch buffer (zero-initialised; every launch restores the zeros it relies on).
struct Scratch {
  // int32 [8]: 3 generation, 4-5 grid barrier, 6 large chunks' routing exchange
  static constexpr size_t kCtr = 0;
  static constexpr size_t kXReady = 256;                                 // int32 [JMAX]: rows of xA gathered per job
  static constexpr size_t kDoneAs = kXReady + 512;                       // int32 [JMAX][16]: phase-A units per stage
  static constexpr size_t kFixCnt = kDoneAs + (size_t)JMAX * 16 * 4;     // int32 [2][WGS_SLOTS][4]: split-unit counts
  // fp32 [2 phases][WGS_SLOTS CTAs][2: head, tail share][4][WGS_FIXW]: partial sums of split units (need no zeroing)
  static constexpr size_t kFix = kFixCnt + 2 * WGS_SLOTS * 4 * 4;
  static constexpr size_t kY = kFix + (size_t)2 * WGS_SLOTS * 2 * 4 * WGS_FIXW * 4;  // fp32 [EMAX][HD]: GEMM2 rows
  static constexpr size_t kXA = kY + (size_t)EMAX * HD * 4;              // bf16 [WGS_XROWS][HD]: phase-A x, per job
  static constexpr size_t kXB = kXA + (size_t)WGS_XROWS * HD * 2;        // bf16 [WGS_XROWS][HD]: phase-B x (SwiGLU)
  // large chunks: the same kCtr, kFixCnt, kFix and kY; their own xA, xB, then flags past both layouts
  static constexpr size_t kXAL = kY + (size_t)EMAX_L * HD * 4;
  static constexpr size_t kXBL = kXAL + (size_t)WGS_XROWS_L * HD * 2;
  static constexpr size_t kXReadyL = kXBL + (size_t)WGS_XROWS_L * HD * 2;
  static constexpr size_t kDoneAsL = kXReadyL + JMAX_L * 4;
  static constexpr size_t kCntL = kDoneAsL + (size_t)JMAX_L * 16 * 4;    // int32 [WGS_SLOTS][32]: routes per CTA, expert
  static constexpr size_t kBytes = kCntL + WGS_SLOTS * 32 * 4;
};
static_assert(JMAX * 4 <= 512 && Scratch::kFixCnt % 16 == 0 && Scratch::kFix % 16 == 0, "scratch layout");
static_assert(Scratch::kXReadyL >= Scratch::kXB + (size_t)WGS_XROWS * HD * 2, "scratch layout");

// One fixup slot per CTA (and the cost model's 32-bit math, see wgs_prefix, holds well beyond this).
constexpr int MAX_GRID = WGS_SLOTS - 1;

struct Params {
  const unsigned char* wA;  // gate/up weights, per expert [32 units][16 stages][4 warpgroups][WGS_PIECE]
  const unsigned char* wB;  // down weights, per expert [16 units][16 stages][4 warpgroups][WGS_PIECE]
  const float* gsA;         // [E] NVFP4 global scale of gate/up (the gate column)
  const float* gsB;         // [E] NVFP4 global scale of down
  const __nv_bfloat16* normw;  // [HD] effective post-expert norm weight
  const __nv_bfloat16* x;      // [M, HD]
  const int* topk_ids;         // [M, 8] global expert ids; ids outside [lo, lo + nloc) are skipped
  const float* topk_w;         // [M, 8]
  __nv_bfloat16* out;          // [M, HD]
  int M, lo, nloc;
  uint32_t zero;  // always 0, opaque to the compiler
  float eps;
  int* ctr;
  int* xready;
  int* doneAs;
  int* fixcnt;
  float* fix;  // split-unit partial sums
  float* ybuf;
  __nv_bfloat16* xA;  // per job and stage, the job's x rows as wgmma B core matrices [n8][32 k8][8 rows][8]
  __nv_bfloat16* xB;  // the same for phase B, written by phase A's epilogue
};

template <bool kL>
struct Smem {
  static constexpr bool kLarge = kL;
  static constexpr int JM = kL ? JMAX_L : JMAX;
  static constexpr int EN = kL ? NT : EMAX;  // route tables: small chunks every route, large ones per consumer thread
  uint64_t bars[24];
  int wglast[4];       // phase A: this warpgroup's share completed a split unit
  int wcp[JM + 1];     // phase-A cost prefix per job
  int wcpB[JM + 1];    // phase-B cost prefix per job
  int jrow[JM + 1];    // first padded row of each job in xA / xB (rows padded to 8 per job)
  uint32_t wtot, wtotB;
  int wgr[4];          // this CTA's phase-A and phase-B stage ranges
  int wc[NW][32];
  int jE[JM], jS[JM], jC[JM];  // job: local expert, first sorted entry, token count
  int njF, njS;
  int gen;             // launch generation, read at start (bumped at the grid barrier)
  // small chunks: the weight warp's own token count per local expert; large chunks: each local expert's first job
  int pcnt[MAX_LOCAL_EXPERTS];
  // entry -> local expert, -1 if not local (entry = token * 8 + slot; large chunks: the CTA's n-th token instead)
  signed char eid[EN];
  short ent[kL ? 1 : EN];  // small chunks: sorted entries by expert
  short pos[EN];           // entry -> sorted position, -1 if not local
};

template <bool kL>
constexpr size_t SMEM_BYTES =
    (sizeof(Smem<kL>) + 127) / 128 * 128 + (size_t)WGS_NS * UNIT_BYTES + (size_t)WGS_NX * WGS_XS;
static_assert(SMEM_BYTES<false> <= 232448 && SMEM_BYTES<true> <= 232448, "dynamic shared memory exceeds sm_90's limit");

extern __shared__ __align__(128) unsigned char moe_smem[];

// CTA barrier over the consumer threads only; the producers join on barrier 2
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
// warp index through a shuffle, so ptxas keeps warp-derived values in uniform registers
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)

// L2 policies: weights stream through once (evict first); the activation slices and GEMM2 rows are re-read within
// the launch (evict last).
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n"
               ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}

// floor(a * c / G) without an integer divide routine (a * c < 2^24): float estimate, then an exact +-1 fix-up
__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {
  const int p = a * c;
  int q = __float2int_rz((float)p * rG);
  if (q * G > p) --q;
  else if ((q + 1) * G <= p) ++q;
  return q;
}
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}
// a x (b.lo, b.lo) and a x (b.hi, b.hi): the broadcast folds into the HMUL2 operand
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
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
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
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
// one TMA bulk copy global -> shared, completing on `bar`
template <bool kEvictFirst>
__device__ __forceinline__ void tma_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
  if constexpr (kEvictFirst)
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]"
                 L2H_OPERAND ";\n" ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) L2H_ARG : "memory");
  else
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}

// Dequantize one 32-bit word (8 E2M1 codes) into the 4 bf16x2 A-fragment registers (values e2m1 * 2^-126). The
// packer scatters each code's bits so that every register is one shift or rotate plus a mask: 7 ALU ops and
// 2 IMAD.SHL (FMA pipe) per 8 weights.
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
}

// ---------------------------------------------------------------- routing (every CTA, identical result)
// lane = expert: experts' first sorted positions, from the routes per expert (inclusive scan)
__device__ __forceinline__ int route_offset(int lane, int tot) {
  int incl = tot;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }
  return incl - tot;
}
// lane = expert: the job table; returns the expert's first job
template <class SM>
__device__ __forceinline__ int route_jobs(SM& S, int lane, int tot, int off) {
  // jobs: experts with more than SK_T tokens first, cut into chunks of FT_T, then the others; expert order within
  const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
  const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
  int fi = nfj, si = nsj;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);
    if (lane >= d) { fi += v1; si += v2; }
  }
  const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);
  const int fj = fi - nfj, sj = nfTot + si - nsj;
  for (int q = 0; q < nfj; ++q) {
    S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);
  }
  if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
  if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
  return nsj ? sj : fj;
}
__device__ void route(const Params& p, Smem<false>& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * TOP_K;
  const int CH = ((E + NT - 1) / NT) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  S.wc[tid >> 5][tid & 31] = 0;
  {  // 16 B loads of topk_ids (E = 8 M; the launcher checks the alignment), all issued before the stores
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
        // non-local ids, including -1, become -1 (unsigned compare: negative offsets wrap above nloc)
        const int v[4] = {ev[k].x - p.lo, ev[k].y - p.lo, ev[k].z - p.lo, ev[k].w - p.lo};
        char4 c;
        c.x = (signed char)((unsigned)v[0] < (unsigned)p.nloc ? v[0] : -1);
        c.y = (signed char)((unsigned)v[1] < (unsigned)p.nloc ? v[1] : -1);
        c.z = (signed char)((unsigned)v[2] < (unsigned)p.nloc ? v[2] : -1);
        c.w = (signed char)((unsigned)v[3] < (unsigned)p.nloc ? v[3] : -1);
        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;
      }
    }
  }
  CTA_SYNC();
  // per-warp entry counts per expert
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  CTA_SYNC();
  if (warp == 0) {  // lane = expert: offsets, per-warp bases, and the job table
    int c[NW];
    int tot = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }
    const int off = route_offset(lane, tot);
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
    route_jobs(S, lane, tot, off);
  }
  CTA_SYNC();
  // entries sorted by expert (stable in entry order)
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

// Large chunks: this CTA owns tokens blockIdx.x + n * G, n < 64, one consumer thread per (n, slot). Sorted order:
// expert, CTA, warp, lane. The ring is free until the producers start: wb holds the exchange's per-warp sums.
__device__ void route_large(const Params& p, Smem<true>& S, unsigned char* ring) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int c = blockIdx.x, G = gridDim.x;
  const int t = c + (tid >> 3) * G;
  // non-local ids, including -1, become -1
  const int v = (t < p.M ? __ldg(p.topk_ids + t * TOP_K + (tid & 7)) : -1) - p.lo;
  const int e = (unsigned)v < (unsigned)p.nloc ? v : -1;
  const unsigned peers = __match_any_sync(0xffffffffu, e);
  S.eid[tid] = (signed char)e;
  S.wc[warp][lane] = 0;
  __syncwarp();
  if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] = __popc(peers);
  CTA_SYNC();
  int* const cnt = p.doneAs + JMAX_L * 16;
  if (warp == 0) {  // lane = expert: per-warp bases within the CTA, and the CTA's routes published
    int own = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) { const int n = S.wc[w][lane]; S.wc[w][lane] = own; own += n; }
    cnt[c * 32 + lane] = own;
  }
  CTA_SYNC();
  if (tid == 0) {  // release: the CTA's stores are ordered before by the barrier
    red_release_add(p.ctr + 6, 1);
    while (ld_acquire(p.ctr + 6) < G) __nanosleep(32);
  }
  CTA_SYNC();
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
  // warp w reads CTAs w, w + NW, ... (lane = expert): routes of the earlier CTAs << 16 | routes of all
  constexpr int RD = (MAX_GRID + NW - 1) / NW;
  int* const wb = reinterpret_cast<int*>(ring);
  int cn[RD];
#pragma unroll
  for (int k = 0; k < RD; ++k) cn[k] = warp + k * NW < G ? __ldcg(cnt + (warp + k * NW) * 32 + lane) : 0;
  int pk = 0;
#pragma unroll
  for (int k = 0; k < RD; ++k) pk += cn[k] + (warp + k * NW < c ? cn[k] << 16 : 0);
  wb[warp * 32 + lane] = pk;
  CTA_SYNC();
  if (warp == 0) {
    int all = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) all += wb[w * 32 + lane];
    const int tot = all & 0xffff, off = route_offset(lane, tot);
    S.pcnt[lane] = route_jobs(S, lane, tot, off);
#pragma unroll
    for (int w = 0; w < NW; ++w) S.wc[w][lane] += off + (all >> 16);
  }
  CTA_SYNC();
  S.pos[tid] = e >= 0 ? (short)(S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u))) : (short)-1;
  CTA_SYNC();
}

// ---------------------------------------------------------------- wgmma (sm_90a): A from registers, B from smem
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }

// wgmma m64nNk16 with N = 8 * NTT: mma0 overwrites the accumulators (scale-d = 0, so they need no zeroing, which
// would make ptxas serialize the wgmmas), mma accumulates.
#define MOE_ACC1(F) F(d[0][0]), F(d[0][1]), F(d[0][2]), F(d[0][3])
#define MOE_ACC2(F) MOE_ACC1(F), F(d[1][0]), F(d[1][1]), F(d[1][2]), F(d[1][3])
#define MOE_ACC3(F) MOE_ACC2(F), F(d[2][0]), F(d[2][1]), F(d[2][2]), F(d[2][3])
#define MOE_ACC4(F) MOE_ACC3(F), F(d[3][0]), F(d[3][1]), F(d[3][2]), F(d[3][3])
#define MOE_ACC5(F) MOE_ACC4(F), F(d[4][0]), F(d[4][1]), F(d[4][2]), F(d[4][3])
#define MOE_ACC6(F) MOE_ACC5(F), F(d[5][0]), F(d[5][1]), F(d[5][2]), F(d[5][3])
#define MOE_ACC7(F) MOE_ACC6(F), F(d[6][0]), F(d[6][1]), F(d[6][2]), F(d[6][3])
#define MOE_ACC8(F) MOE_ACC7(F), F(d[7][0]), F(d[7][1]), F(d[7][2]), F(d[7][3])
#define MOE_OUT(x) "=f"(x)
#define MOE_INOUT(x) "+f"(x)
#define MOE_WGMMA(NTT, N, DREGS, AREGS, DESC)                                                                      \
  template <>                                                                                                     \
  struct WGSMMA<NTT> {                                                                                            \
    static __device__ __forceinline__ void mma0(                                                                  \
        float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {               \
      asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" DREGS "}, {" AREGS "}, " DESC    \
                   ", 0, 1, 1, 0;\n"                                                                              \
                   : MOE_ACC##NTT(MOE_OUT) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));                      \
    }                                                                                                             \
    static __device__ __forceinline__ void mma(                                                                   \
        float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {               \
      asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" DREGS "}, {" AREGS "}, " DESC    \
                   ", 1, 1, 1, 0;\n"                                                                              \
                   : MOE_ACC##NTT(MOE_INOUT) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));                    \
    }                                                                                                             \
  };
template <int NTT>
struct WGSMMA;
MOE_WGMMA(1, 8, "%0, %1, %2, %3", "%4, %5, %6, %7", "%8")
MOE_WGMMA(2, 16, "%0, %1, %2, %3, %4, %5, %6, %7", "%8, %9, %10, %11", "%12")
MOE_WGMMA(3, 24, "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11", "%12, %13, %14, %15", "%16")
MOE_WGMMA(4, 32, "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15", "%16, %17, %18, %19", "%20")
MOE_WGMMA(5, 40,
          "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19",
          "%20, %21, %22, %23", "%24")
MOE_WGMMA(6, 48,
          "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, "
          "%23",
          "%24, %25, %26, %27", "%28")
MOE_WGMMA(7, 56,
          "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, "
          "%23, %24, %25, %26, %27",
          "%28, %29, %30, %31", "%32")
MOE_WGMMA(8, 64,
          "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, "
          "%23, %24, %25, %26, %27, %28, %29, %30, %31",
          "%32, %33, %34, %35", "%36")
#undef MOE_WGMMA
#undef MOE_INOUT
#undef MOE_OUT
#undef MOE_ACC8
#undef MOE_ACC7
#undef MOE_ACC6
#undef MOE_ACC5
#undef MOE_ACC4
#undef MOE_ACC3
#undef MOE_ACC2
#undef MOE_ACC1

// ---------------------------------------------------------------- stage scheduling (stream-K by modeled cost)
// Work item = stage: phase A has 32 units x 16 stages per job, phase B 16 x 16. A stage's cost depends on the job's
// n-tiles (1..8), fit on per-CTA phase times; each CTA takes an equal share of the total cost.
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr int WGS_CA[8] = {112, 135, 140, 158, 173, 185, 200, 207};
constexpr int WGS_CB[8] = {100, 104, 115, 123, 132, 144, 156, 174};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
// per-job cost prefixes; all 32-bit (tot * G < 2^32 for G <= MAX_GRID: no 64-bit divide routines, which would run
// from a cold instruction cache at the start of every launch; large chunks need wgs_cut's two divides instead)
template <class SM>
__device__ __forceinline__ void wgs_prefix(SM& S, int nj) {
  uint32_t acc = 0, accB = 0;
  for (int j = 0; j < nj; ++j) {
    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
    acc += (uint32_t)wgs_cost(0, S.jC[j]) << 9;
    accB += (uint32_t)wgs_cost(1, S.jC[j]) << 8;
  }
  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
  S.wtot = acc; S.wtotB = accB;
}
// floor(tot * c / G), 0 <= c <= G
template <class SM>
__device__ __forceinline__ uint32_t wgs_cut(uint32_t tot, uint32_t c, uint32_t G) {
  if constexpr (SM::kLarge) return (tot / G) * c + (tot % G) * c / G;
  else return tot * c / G;
}
// the stage whose cost interval holds cost position x (phase pb)
template <class SM>
__device__ __forceinline__ int wgs_stage_at(const SM& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;  // job: last j with prefix(j) <= x
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);
  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
template <class SM>
__device__ __forceinline__ void wgs_range(const SM& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  g0 = wgs_stage_at(S, nj, pb, wgs_cut<SM>(tot, c, G));
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, wgs_cut<SM>(tot, c + 1, G));
}
// this CTA's stage ranges (one thread); a chunk without local routes has no work at all
template <class SM>
__device__ __noinline__ void wgs_ranges(SM& S) {
  const int nj = S.njF + S.njS;
  if (nj == 0) {
    S.wgr[0] = S.wgr[1] = S.wgr[2] = S.wgr[3] = 0;
    return;
  }
  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
}
// the CTA whose range holds stage s (a split unit's fixup slot is the CTA holding its first stage)
template <class SM>
__device__ __forceinline__ int wgs_cta_of(const SM& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] +
                      (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
  // largest c with floor(tot * c / G) < xe
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && wgs_cut<SM>(tot, c + 1, G) < xe) ++c;
  while (c > 0 && wgs_cut<SM>(tot, c, G) >= xe) --c;
  return c;
}
// Phase A runs a CTA's trailing partial unit first, then the rest of its range in order: the CTA holding a unit's
// first stages would otherwise reach them last and pay the unit's fixup exposed at the phase end. Returns where the
// first sub-range starts: [sp, g1) then [g0, sp). Phase B keeps the order (its stages wait for phase A in order).
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;  // first stage of the unit holding the range's last stage
  return (pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}

// ---------------------------------------------------------------- producers
// The weight warp streams every stage's 36 KB through the weight ring (TMA, lane 0); the x warp copies each stage's
// activation slice into the x ring, waiting in phase B for the phase-A units that write it. The weights thereby run
// ahead by the whole ring even while x waits.
//
// Small chunks (M <= WGS_PF_T) stream so little per CTA that the start of the stream and every consumer stall show: there
// the weight warp also prefetches into L2 WGS_PF stages beyond the ring, and, before the CTA has routed, the first
// ones from its own quick routing. Prefetches only: what the ring loads is unchanged.
__device__ __forceinline__ void l2_prefetch(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ const unsigned char* wgs_wsrc(const Params& p, int pb, int e, int gs) {
  const int ubl = pb ? 4 : 5;  // log2 of 256-row units per expert
  return (pb ? p.wB : p.wA) + (size_t)((((e << ubl) + ((gs >> 4) & ((1 << ubl) - 1))) << 4) + (gs & 15)) * UNIT_BYTES;
}
// the n-th stage this CTA streams: phase A's [sp, g1) then [g0, sp), then phase B's range
template <class SM>
__device__ __forceinline__ const unsigned char* wgs_stage_src(const Params& p, const SM& S, int n) {
  const int nA = S.wgr[1] - S.wgr[0];
  if (n >= nA) {
    const int gs = S.wgr[2] + n - nA;
    return wgs_wsrc(p, 1, S.jE[gs >> 8], gs);
  }
  int gs = wgs_split(0, S.wgr[0], S.wgr[1]) + n;
  if (gs >= S.wgr[1]) gs -= nA;
  return wgs_wsrc(p, 0, S.jE[gs >> 9], gs);
}
// M <= FT_T: every local expert is one job, so the weight warp can redo route() + wgs_ranges() for phase A alone
// (lane = expert) and prefetch this CTA's first WGS_PF stages while the consumers route and gather.
__device__ void wgs_prefetch_head(const Params& p, Smem<false>& S) {
  const int lane = threadIdx.x & 31;
  S.pcnt[lane] = 0;
  __syncwarp();
  constexpr int LPL = FT_T * TOP_K / 4 / 32;  // 16-byte id loads per lane
  int4 v[LPL];
#pragma unroll
  for (int k = 0; k < LPL; ++k) {
    const int i4 = lane + 32 * k;
    v[k] = i4 < p.M * TOP_K / 4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(-1, -1, -1, -1);
  }
#pragma unroll
  for (int k = 0; k < LPL; ++k) {
    const int ev[4] = {v[k].x - p.lo, v[k].y - p.lo, v[k].z - p.lo, v[k].w - p.lo};
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if ((unsigned)ev[i] < (unsigned)p.nloc) atomicAdd(&S.pcnt[ev[i]], 1);
  }
  __syncwarp();
  // jobs as route() orders them: experts with more than SK_T tokens first, then the others
  const int cnt = S.pcnt[lane];
  const bool fat = cnt > SK_T;
  const unsigned fm = __ballot_sync(~0u, fat), sm = __ballot_sync(~0u, cnt > 0 && !fat);
  const int nj = __popc(fm) + __popc(sm);
  if (nj == 0) return;
  const unsigned below = (1u << lane) - 1u;
  const int jl = fat ? __popc(fm & below) : __popc(fm) + __popc(sm & below);
  const uint32_t cs = cnt ? (uint32_t)wgs_cost(0, cnt) : 0u;
  uint32_t a = fat ? cs : 0u, b = fat ? 0u : cs;  // inclusive scans of both groups' stage costs
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const uint32_t ta = __shfl_up_sync(~0u, a, d), tb = __shfl_up_sync(~0u, b, d);
    if (lane >= d) { a += ta; b += tb; }
  }
  const uint32_t fsum = __shfl_sync(~0u, a, 31), tot = (fsum + __shfl_sync(~0u, b, 31)) << 9;
  const uint32_t pre = (fat ? a - cs : fsum + b - cs) << 9;  // the job's first cost position
  const int c = blockIdx.x, G = gridDim.x;
  auto stage_at = [&](uint32_t x) {  // wgs_stage_at
    const int L = __ffs(__ballot_sync(~0u, cnt > 0 && pre <= x && x - pre < (cs << 9))) - 1;
    const uint32_t pL = __shfl_sync(~0u, pre, L), cL = __shfl_sync(~0u, cs, L);
    return (__shfl_sync(~0u, jl, L) << 9) + (int)((x - pL) / cL);
  };
  const int g0 = stage_at(tot * (uint32_t)c / (uint32_t)G);
  const int g1 = c == G - 1 ? nj << 9 : stage_at(tot * (uint32_t)(c + 1) / (uint32_t)G);
  const int sp = wgs_split(0, g0, g1);
  for (int i = 0; i < WGS_PF && i < g1 - g0; ++i) {
    const int gs = sp + i < g1 ? sp + i : sp + i - (g1 - g0);
    const int e = __ffs(__ballot_sync(~0u, cnt > 0 && jl == (gs >> 9))) - 1;
    if (lane == 0 && e >= 0) l2_prefetch(wgs_wsrc(p, 0, e, gs), UNIT_BYTES);
  }
}
template <class SM>
__device__ void wgs_wproducer(const Params& p, SM& S, unsigned char* ring) {
  const bool ahead = !SM::kLarge && p.M <= WGS_PF_T;
  if constexpr (!SM::kLarge) {
    if (ahead && p.M <= FT_T) wgs_prefetch_head(p, S);  // the head's quick routing holds up to FT_T tokens
  }
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  const int n_st = (S.wgr[1] - S.wgr[0]) + (S.wgr[3] - S.wgr[2]);
  int ws = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int n = 0; n < n_st; ++n) {
    // the prefetch first: it keeps the HBM stream going while this warp waits for a free slot
    if (ahead && n + WGS_PF < n_st) l2_prefetch(wgs_stage_src(p, S, n + WGS_PF), UNIT_BYTES);
    if (n >= WGS_NS) mbar_wait(S.bars + BW_E + ws, wph ^ 1);
    tma_load<true>(ring + ws * UNIT_BYTES, wgs_stage_src(p, S, n), UNIT_BYTES, S.bars + BW_F + ws);
    if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
  }
}
// x producer: one bulk copy per stage (lane 0): the job's slice for the stage is contiguous in xA (phase A, written by
// every CTA's gather pass at the start) or xB (phase B, written by the phase-A epilogues), N_pad x 512 B
template <class SM>
__device__ void wgs_xproducer(const Params& p, SM& S, unsigned char* ring) {
  // the consumers arrive on barrier 7 right after routing: this otherwise idle warp computes the stage ranges while
  // they gather phase A's x
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  if ((threadIdx.x & 31) == 0) wgs_ranges(S);
  __syncwarp();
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
        // every row gathered (large chunks count no padding rows)
        if (!pb) { while (ld_acquire(p.xready + j) < (SM::kLarge ? S.jC[j] : npad)) __nanosleep(32); }
      }
      // phase B stage st reads SwiGLU columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
      if (pb) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }
      tma_load<false>(xring + xs * WGS_XS, jb + (size_t)st * npad * 256, (uint32_t)npad * 512u, S.bars + BX_F + xs);
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
}

// ---------------------------------------------------------------- consumers
// Phase A's x gather (all consumer threads of every CTA, once): this CTA's share of the jobs' padded rows copied into
// xA's per-stage wgmma layout, then counted into xready (padding rows are counted, not written).
__device__ void wgs_gather(const Params& p, Smem<false>& S) {
  const int tid = threadIdx.x, nj = S.njF + S.njS;
  const int R = S.jrow[nj];  // R * G < 2^24: exact float muldiv
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;
  // a batch's row loads first, then its stores (a store may alias the next load, so one row at a time would be one
  // dependent HBM round trip per row)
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
          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) +
                 ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
          v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD) + tid);
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) *d[k] = v[k];
  }
  CTA_SYNC();
  if (tid == 0) {  // count this CTA's rows per job (release: the CTA's stores are ordered before by the barrier)
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      red_release_add(p.xready + jj, e - q);
      q = e;
    }
  }
}

// Large chunks: every CTA pushes its own tokens' rows, one load per token whatever its local routes. An expert's jobs
// are consecutive and FT_T tokens each, so a route's job follows from the expert's first one.
__device__ __forceinline__ int wgs_job_of(const Smem<true>& S, int i) {
  const int j0 = S.pcnt[S.eid[i]];
  return j0 + ((S.pos[i] - S.jS[j0]) >> 6);
}
__device__ void wgs_gather_large(const Params& p, Smem<true>& S) {
  static_assert(FT_T == 64 && NT * 8 == HD, "wgs_job_of; one 16 B chunk per thread per row");
  const int tid = threadIdx.x, c = blockIdx.x, G = gridDim.x;
  const int own = (p.M - c + G - 1) / G;
  constexpr int GB = 8;
  for (int n0 = 0; n0 < own; n0 += GB) {
    uint4 v[GB];
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (n0 + k < own) v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(c + (n0 + k) * G) * HD) + tid);
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (n0 + k < own) {
#pragma unroll
        for (int sl = 0; sl < TOP_K; ++sl) {
          const int i = (n0 + k) * TOP_K + sl;
          if (S.pos[i] >= 0) {
            const int j = wgs_job_of(S, i), r = S.pos[i] - S.jS[j], ntt = (S.jC[j] + 7) >> 3;
            *(reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) +
              (((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7)) = v[k];
          }
        }
      }
  }
  CTA_SYNC();
  if (tid == 0) {  // release: the CTA's stores are ordered before by the barrier
    for (int i = 0; i < own * TOP_K; ++i)
      if (S.pos[i] >= 0) red_release_add(p.xready + wgs_job_of(S, i), 1);
  }
}

// SGLang's Marlin path rounds the GEMM2 output to BF16 before the BF16 norm weight multiplies it.
__device__ __forceinline__ float stock_y(float dot, float scale, float norm) {
  return __bfloat162float(__float2bfloat16(dot * scale)) * norm;
}
// One n-tile's epilogue for this thread's rows g / g + 8 and tokens 2t, 2t + 1. Phase A: rows g / g + 8 are gate / up
// of SwiGLU column col, written straight into xB (phase B's wgmma layout). Phase B: y rows into ybuf (the final pass
// forms each route's sum of squares from them).
template <bool PB, class SM>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const SM& S, int j, int r16, int nt, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  if (!PB) {
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
    const float gsc = p.gsA[e] * TWO62;
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float gt = __bfloat162float(__float2bfloat16(d4[h] * gsc));
        const float up = __bfloat162float(__float2bfloat16(d4[2 + h] * gsc));
        const float v = __fdividef(gt, 1.f + __expf(-gt)) * up;
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16(v));
      }
    }
  } else {
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = p.gsB[e] * TWO62;
    const float w0 = __bfloat162float(__ldg(p.normw + n0)), w1 = __bfloat162float(__ldg(p.normw + n0 + 8));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), stock_y(d4[h], gsc, w0));
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), stock_y(d4[2 + h], gsc, w1));
      }
    }
  }
}

// A split unit's shares are stored per CTA: a CTA shares at most two units per phase, as its head (a share starting
// past stage 0, its first segment) and its tail (a share from stage 0, its last segment).
__device__ __forceinline__ float* wgs_part(const Params& p, int pb, int cta, int tail, int wg) {
  return p.fix + (size_t)((((pb * WGS_SLOTS + cta) * 2 + tail) * 4 + wg) * WGS_FIXW);
}

// Work left from the previous segment, done after the next segment's first wgmma groups (so the stores and atomics
// it waits for have long completed): kind 1 = release a phase-A unit to phase B; kind 2 = count a split unit's
// share and, in phase A, run the epilogue if that completes the unit; kind 3 (phase B) = this share finishes the unit.
// slot = the CTA holding the unit's stage 0 (its first share and its counters).
struct WgsPend { int kind, u, slot, nst; };
template <bool PB, class SM>
__device__ __forceinline__ void wgs_flush(const Params& p, SM& S, WgsPend& pd) {
  if (pd.kind == 0) return;
  const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  if (pd.kind == 1) {
    // release (cumulative over the warpgroup's epilogue stores ordered by the barrier); pairs with the x producer's
    // acquire. Unit ub wrote SwiGLU columns ub*128 .. +127: half of phase-B stage ub / 2
    if (wt == 0) red_release_add(p.doneAs + j * 16 + (ub >> 1), 1);
    pd.kind = 0;
    return;
  }
  int* fc = p.fixcnt + (PB * WGS_SLOTS + pd.slot) * 4 + wg;
  if constexpr (PB) {
    // designated finisher: the share holding stage 0, processed last in time (at its CTA's end); the other shares
    // only count with a fire-and-forget release and the finisher waits for their counts
    if (pd.kind == 2) {
      if (wt == 0) red_release_add(fc, pd.nst);
      pd.kind = 0;
      return;
    }
    if (wt == 0) { while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32); }
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    pd.kind = 0;
  } else {
    // the last share to count finishes the unit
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
  // the shares in CTA order: the first CTA's tail, then the following CTAs' heads (every CTA's range is non-empty:
  // a CTA's cost share exceeds any stage's cost for grids <= MAX_GRID). A fixed order: the same rounding whoever
  // finishes the unit.
  const int c1 = wgs_cta_of(S, PB, (pd.u << 4) + 15, gridDim.x);
  const float* f0 = wgs_part(p, PB, pd.slot, 1, wg) + wt * 4;
  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {  // two n-tiles of the first two shares in flight
    float4 v[2], w[2];
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (nt0 + k < ntt) {
        const int o = (nt0 + k) * 512;
        v[k] = __ldcg(reinterpret_cast<const float4*>(f0 + o));
        w[k] = __ldcg(reinterpret_cast<const float4*>(wgs_part(p, PB, pd.slot + 1, 0, wg) + wt * 4 + o));
      }
    for (int c = pd.slot + 2;; ++c) {
#pragma unroll
      for (int k = 0; k < 2; ++k)
        if (nt0 + k < ntt) { v[k].x += w[k].x; v[k].y += w[k].y; v[k].z += w[k].z; v[k].w += w[k].w; }
      if (c > c1) break;
#pragma unroll
      for (int k = 0; k < 2; ++k)
        if (nt0 + k < ntt)
          w[k] = __ldcg(reinterpret_cast<const float4*>(wgs_part(p, PB, c, 0, wg) + wt * 4 + (nt0 + k) * 512));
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
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) red_release_add(p.doneAs + j * 16 + (ub >> 1), 1);
  }
}

// One segment (stages [s0, s1) of unit u) on NTT n-tiles: accumulate, then run the epilogue (whole unit) or store the
// partial sums as this CTA's head or tail share (split unit).
//
// Scale decode: each stage word holds the e4m3 scales of rows g / g + 8 side by side, and one bf16x2 carries both
// rows' scales x 2^64 (the HMUL2s broadcast its halves). The fast decode, (byte << 4) + rebias, is exact for positive
// normal bytes 0x08..0x7E only; the exact decode, (byte << 4) = scale x 2^-120 (zero and subnormals included) times
// 2^92 twice, covers 0x00..0x7E for two more FMA-pipe ops per k16 step. The loader picks one per layer.
template <bool PB, int NTT, bool kExactScales, class SM>
__device__ __forceinline__ void wgs_seg(const Params& p, SM& S, unsigned char* ring, int u, int s0, int s1,
                                        int slot, int& seq, WgsPend& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  constexpr uint32_t K92 = 0x6D806D80u;  // bf16x2(2^92, 2^92)
  const uint32_t k16c = 16u + p.zero;    // opaque 16: the scale decode's multiply stays an IMAD (FMA pipe)
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma
  // k16 steps per commit group: every wgmma pipeline must fit the shared register budget, or ptxas serializes them
  constexpr int GS = 2;
  uint32_t af[2][GS][4];
  int prev = -1;  // x slot the last committed group may still read
  // slot-0 descriptor and code pointer, once per segment: a stage adds its slot's offset (the address field cannot
  // carry: shared addresses >> 4 stay below 2^14)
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
    uint2 scn = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 8 + g) * 8);
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      const uint2 scg = scn;
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
        scn = *reinterpret_cast<const uint2*>(pc + 8192 + (((lg + 1) * 4 + wp) * 8 + g) * 8);
      } else if (lane == 0) {
        mbar_arrive1(S.bars + BW_E + ws);  // every code and scale of this stage is in registers: weights slot free
      }
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = lg * (4 / GS) + h;  // commit group index in the stage
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          const int js = h * GS + jj;  // k16 step within the 4-step load group
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
          uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c;
          if constexpr (kExactScales) sgp = bmul2(bmul2(sgp, K92), K92);
          else sgp += 0x5C005C00u;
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
        if (ci == 0 && prev >= 0) {  // the previous stage's last group just retired: its x slot is free
          if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
          prev = -1;
        }
        // the previous segment's deferred work, behind group 3 of the first stage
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
  if (slot >= 0) {  // a share of a unit split between CTAs: store it now, count it later (deferred)
    float* fb = wgs_part(p, PB, blockIdx.x, s0 == 0, wg) + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
    pd = WgsPend{(PB && s0 == 0) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (!PB) pd = WgsPend{1, u, -1, 0};  // the phase-B release waits until the stores are done: deferred
}

// (__forceinline__: an outlined call makes ptxas serialize every wgmma)
template <bool PB, bool kExactScales, class SM>
__device__ __forceinline__ void wgs_phase(const Params& p, SM& S, unsigned char* ring, int g0, int g1, int& seq) {
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {  // [sp, g1) done: then [g0, sp); the bounds come back from smem (no extra live state)
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
    switch (ntt) {
      case 1: wgs_seg<PB, 1, kExactScales>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 2: wgs_seg<PB, 2, kExactScales>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 3: wgs_seg<PB, 3, kExactScales>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 4: wgs_seg<PB, 4, kExactScales>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 5: wgs_seg<PB, 5, kExactScales>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 6: wgs_seg<PB, 6, kExactScales>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 7: wgs_seg<PB, 7, kExactScales>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      default: wgs_seg<PB, 8, kExactScales>(p, S, ring, u, s0, s1, slot, seq, pd); break;
    }
    gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);
}

template <bool kExactScales, bool kLarge>
__global__ void __launch_bounds__(NTL, 1) moe_w4a16_wgs_kernel(Params p) {
  using SM = Smem<kLarge>;
  SM& S = *reinterpret_cast<SM*>(moe_smem);
  unsigned char* ring = moe_smem + (sizeof(SM) + 127) / 128 * 128;
  const int tid = threadIdx.x;
  if (tid >= NT) {
    if (tid < NT + 32) wgs_wproducer(p, S, ring);
    else wgs_xproducer(p, S, ring);
    return;
  }
  // pull every token row of x into L2 now; the gather reads them right after routing
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  if (tid == 0) {
    // weights / x full: one TMA arrival; weights / x empty: one arrival per consumer warp
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    // the generation only changes at this launch's grid barrier, which every CTA reaches after this point
    S.gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
  }
  if constexpr (kLarge) route_large(p, S, ring);
  else route(p, S);
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");  // the x producer computes the stage ranges
  // the grid barrier alternates between two counters by generation: zero the next launch's one
  if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  if (tid < 32) {  // padded-row base of every job in xA / xB (warp scan)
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
  // phase A's x into xA before the producers start, so its reads do not queue behind every CTA's first weight stages
  if constexpr (kLarge) wgs_gather_large(p, S);
  else wgs_gather(p, S);
  WS_JOIN();
  {
    int seq = 0;
    wgs_phase<false, kExactScales>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    wgs_phase<true, kExactScales>(p, S, ring, S.wgr[2], S.wgr[3], seq);
  }
  // grid barrier on this launch's counter; the last arriver bumps the generation, which no CTA of this launch reads
  // again
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
  }
  CTA_SYNC();
  // both phases are over everywhere: zero the per-launch flags for the next launch (this CTA's share)
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    for (int i = i0; i < SM::JM; i += G * NT) p.xready[i] = 0;
    for (int i = i0; i < SM::JM * 16; i += G * NT) p.doneAs[i] = 0;
    if constexpr (kLarge) {
      if (i0 == 0) p.ctr[6] = 0;  // the routing exchange's arrivals
    }
  }
  // final: out[t] = sum_s w[t, s] * rsqrt(mean(y[t, s]^2) + eps) * y[t, s], one token per CTA iteration, thread = 8
  // columns: pass 1 sums each local route's y^2 over the row (warp shuffles, then the warps' partials through the
  // now free ring), pass 2 re-reads the rows (L2 hits)
  {
    static_assert(HD == NT * 8, "8 columns per thread");
    float* red = reinterpret_cast<float*>(ring);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
      int qv[TOP_K];
#pragma unroll
      for (int sl = 0; sl < TOP_K; ++sl) qv[sl] = S.pos[(kLarge ? tk / (int)gridDim.x : tk) * TOP_K + sl];
      float ps[TOP_K];
#pragma unroll
      for (int sl = 0; sl < TOP_K; ++sl) {
        ps[sl] = 0.f;
        if (qv[sl] >= 0) {
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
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
        for (int sl = 0; sl < TOP_K; ++sl) red[warp * TOP_K + sl] = ps[sl];
      }
      CTA_SYNC();
      if (tid < TOP_K) {
        float tsum = 0.f;
        for (int w = 0; w < NW; ++w) tsum += red[w * TOP_K + tid];
        red[NW * TOP_K + tid] = tsum;
      }
      CTA_SYNC();
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < TOP_K; ++sl)
        if (qv[sl] >= 0) {
          const float r = p.topk_w[tk * TOP_K + sl] * rsqrtf(red[NW * TOP_K + sl] * (1.f / HD) + p.eps);
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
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
      CTA_SYNC();  // red is reused by the next token
    }
  }
}

#undef CTA_SYNC
#undef WS_JOIN
#undef WARP_IDX
#undef L2H_SUFFIX
#undef L2H_OPERAND
#undef L2H_ARG

}  // namespace sglang::moe_w4a16

namespace sglang {

template <bool kExactScales>
struct MuseSparkMoeW4A16 {
  static auto scratch_bytes() -> int64_t { return static_cast<int64_t>(moe_w4a16::Scratch::kBytes); }

  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView topk_ids,
      const tvm::ffi::TensorView topk_weights,
      const tvm::ffi::TensorView w13,
      const tvm::ffi::TensorView w13_scale_2,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView w2_scale_2,
      const tvm::ffi::TensorView norm_weight,
      const tvm::ffi::TensorView scratch,
      const tvm::ffi::TensorView out,
      int64_t local_expert_offset,
      double eps) {
    using namespace host;
    namespace k = moe_w4a16;

    auto M = SymbolicSize{"num_tokens"};
    auto E = SymbolicSize{"num_local_experts"};
    auto S = SymbolicSize{"scratch_bytes"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({M, k::HD}).with_dtype<bf16_t>().with_device(device_).verify(x);
    TensorMatcher({M, k::TOP_K}).with_dtype<int32_t>().with_device(device_).verify(topk_ids);
    TensorMatcher({M, k::TOP_K}).with_dtype<fp32_t>().with_device(device_).verify(topk_weights);
    TensorMatcher({E, k::W13_EXPERT_BYTES}).with_dtype<uint8_t>().with_device(device_).verify(w13);
    TensorMatcher({E}).with_dtype<fp32_t>().with_device(device_).verify(w13_scale_2);
    TensorMatcher({E, k::W2_EXPERT_BYTES}).with_dtype<uint8_t>().with_device(device_).verify(w2);
    TensorMatcher({E}).with_dtype<fp32_t>().with_device(device_).verify(w2_scale_2);
    TensorMatcher({k::HD}).with_dtype<bf16_t>().with_device(device_).verify(norm_weight);
    TensorMatcher({S}).with_dtype<uint8_t>().with_device(device_).verify(scratch);
    TensorMatcher({M, k::HD}).with_dtype<bf16_t>().with_device(device_).verify(out);

    const auto num_tokens = M.unwrap();
    const auto num_local = static_cast<int>(E.unwrap());
    RuntimeCheck(num_local >= 1 && num_local <= k::MAX_LOCAL_EXPERTS, "num_local_experts must be in [1, 32]");
    RuntimeCheck(S.unwrap() >= static_cast<int64_t>(k::Scratch::kBytes), "scratch too small");
    // TMA and the vector loads / stores need 16-byte alignment
    for (const auto* t : {&x, &topk_ids, &w13, &w2, &scratch, &out})
      RuntimeCheck((reinterpret_cast<uintptr_t>(t->data_ptr()) & 15) == 0, "tensor not 16-byte aligned");
    if (num_tokens == 0) return;

    const DLDevice device = device_.unwrap();
    int grid = 0;
    RuntimeDeviceCheck(cudaDeviceGetAttribute(&grid, cudaDevAttrMultiProcessorCount, device.device_id));
    RuntimeCheck(grid <= k::MAX_GRID, "too many SMs for the fixup area");

    auto* ws = static_cast<unsigned char*>(scratch.data_ptr());
    k::Params p{};
    p.wA = static_cast<const unsigned char*>(w13.data_ptr());
    p.wB = static_cast<const unsigned char*>(w2.data_ptr());
    p.gsA = static_cast<const float*>(w13_scale_2.data_ptr());
    p.gsB = static_cast<const float*>(w2_scale_2.data_ptr());
    p.normw = static_cast<const __nv_bfloat16*>(norm_weight.data_ptr());
    p.lo = static_cast<int>(local_expert_offset);
    p.nloc = num_local;
    p.zero = 0;
    p.eps = static_cast<float>(eps);
    p.ctr = reinterpret_cast<int*>(ws + k::Scratch::kCtr);
    p.fixcnt = reinterpret_cast<int*>(ws + k::Scratch::kFixCnt);
    p.fix = reinterpret_cast<float*>(ws + k::Scratch::kFix);
    p.ybuf = reinterpret_cast<float*>(ws + k::Scratch::kY);

    // Cooperative launch: the kernel waits across CTAs (grid barrier, phase-B on phase-A flags), so all of them must
    // be resident; this turns a non-resident grid into a launch error instead of a hang.
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeCooperative;
    attr.val.cooperative = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(static_cast<unsigned>(grid));
    config.blockDim = dim3(k::NTL);
    config.stream = LaunchKernel::resolve_device(device);
    config.attrs = &attr;
    config.numAttrs = 1;

    const auto* x_ptr = static_cast<const __nv_bfloat16*>(x.data_ptr());
    const auto* ids_ptr = static_cast<const int*>(topk_ids.data_ptr());
    const auto* w_ptr = static_cast<const float*>(topk_weights.data_ptr());
    auto* out_ptr = static_cast<__nv_bfloat16*>(out.data_ptr());
    const auto launch = [&](auto kernel, size_t smem_bytes, int64_t max_tokens) {
      RuntimeDeviceCheck(
          cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)));
      config.dynamicSmemBytes = smem_bytes;
      const int64_t chunks = (num_tokens + max_tokens - 1) / max_tokens;  // equal sizes: no small last chunk's passes
      for (int64_t i = 0; i < chunks; ++i) {
        const int64_t m0 = num_tokens * i / chunks;
        p.M = static_cast<int>(num_tokens * (i + 1) / chunks - m0);
        p.x = x_ptr + m0 * k::HD;
        p.topk_ids = ids_ptr + m0 * k::TOP_K;
        p.topk_w = w_ptr + m0 * k::TOP_K;
        p.out = out_ptr + m0 * k::HD;
        RuntimeDeviceCheck(cudaLaunchKernelEx(&config, kernel, p));
      }
    };
    // a large chunk gives each CTA at most one consumer thread per route (n < 64 owned tokens)
    const int64_t large_tokens = grid * (k::NT / k::TOP_K) < k::MMAX_L ? grid * (k::NT / k::TOP_K) : k::MMAX_L;
    if (num_tokens > k::MMAX && large_tokens > k::MMAX) {
      p.xready = reinterpret_cast<int*>(ws + k::Scratch::kXReadyL);
      p.doneAs = reinterpret_cast<int*>(ws + k::Scratch::kDoneAsL);
      p.xA = reinterpret_cast<__nv_bfloat16*>(ws + k::Scratch::kXAL);
      p.xB = reinterpret_cast<__nv_bfloat16*>(ws + k::Scratch::kXBL);
      launch(k::moe_w4a16_wgs_kernel<kExactScales, true>, k::SMEM_BYTES<true>, large_tokens);
    } else {
      p.xready = reinterpret_cast<int*>(ws + k::Scratch::kXReady);
      p.doneAs = reinterpret_cast<int*>(ws + k::Scratch::kDoneAs);
      p.xA = reinterpret_cast<__nv_bfloat16*>(ws + k::Scratch::kXA);
      p.xB = reinterpret_cast<__nv_bfloat16*>(ws + k::Scratch::kXB);
      launch(k::moe_w4a16_wgs_kernel<kExactScales, false>, k::SMEM_BYTES<false>, k::MMAX);
    }
  }
};

}  // namespace sglang
