# Adapted from kernels/muse_moe_w4a16.py of https://github.com/keell0renz/muse-open-kernel-challenge (commit 890809c;
# Copyright 2026 team keell0renz (Bohdan Agarkov); Apache License 2.0), which is based on kernels/muse_moe_w4a16.py of
# alygg77/okc-muse-spark-kernels (commit 6cae49a). Notices retained from the source file:
#   Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache
#   License 2.0.
#   Submitted by alygg77 under the Apache License 2.0 with this notice retained.
# (The source file's notice for Matsvei's CUDA-context bind helper and cuBLASLt plan pins does not apply here: that code
# is not included.)
# Changes for SGLang: only the routed-expert kernel of the large-batch build is kept, with the other builds' code
# paths, unused functions and the benchmark harness removed (the kept kernel's generated machine code is unchanged), a
# new host launcher, and the weight packing reduced to the layout this kernel reads.
"""Fused NVFP4 routed-expert kernel (W4A16) for Muse Spark on Hopper.

One CUDA kernel computes a layer's routed experts for a slice of at most ``CHUNK_TOKENS`` tokens: it routes the
slice's top-8 ids to this rank's 32 local experts, runs the gate/up GEMM with SiLU-and-mul and the down GEMM, and
returns the fully combined output: per token, the post-expert RMSNorm of each route's row (weight first, eps 1e-8),
times its routing weight, summed over the token's routes. Larger batches run as evenly sized slices.

Where it applies: SM90, 32 local experts, hidden size and expert intermediate size 4096, top-8 routing, and NVFP4
block-scale bytes that are positive normal E4M3 values (0x08..0x7E, which the kernel's scale decode handles exactly);
``prepare_weights`` returns None otherwise. When every scale byte is in 0x40..0x7F the copy stores 6-bit block scales
(lossless) and the kernel is built with ``SCALES_6BIT=1``.

Layout: the kernel reads one layout for every batch size, built once at load from the NVFP4 tensors by bit and byte
permutations only (``prepare_weights``): per expert and 256-row unit, 16 stages of 256 K, each split into the four
warpgroups' 64 rows (codes in the order of the wgmma register fragments, then the rows' block scales).

Numerics: codes and block scales are decoded exactly to bf16 in registers (the product of an E2M1 value and an E4M3
scale is exact in bf16) and multiplied with bf16 activations by wgmma with FP32 accumulation; the per-expert global
scales are applied in FP32 in the epilogues; SiLU is ``x / (1 + exp(-x))``; the SwiGLU output and the down
projection's rows are rounded to bf16, the norm and the weighted sum run in FP32.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import uuid

import torch

HIDDEN = 4096  # hidden size == expert intermediate size
TOP_K = 8
LOCAL_EXPERTS = 32
CHUNK_TOKENS = 384  # tokens per kernel launch (the kernel's MMAX)

CUDA_SRC = r"""// Fused W4A16 routed-expert MoE for Muse Spark on Hopper (sm_90a): NVFP4 expert weights, BF16 activations.
// One persistent launch per slice of at most MMAX tokens. Every CTA builds the same routing table (the slice's routes
// to this rank's local experts, grouped into jobs of at most FT_T tokens of one expert) and gathers its share of x into
// xA. Phase A (gate/up GEMM, SiLU-and-mul epilogue into xB) and phase B (down GEMM; epilogue: bf16 y rows times the
// expert's global scale and 1 + w of the post-expert norm) split their stages (256 weight rows x 256 K) over the CTAs
// by modeled cost (stream-K: the partial sums of a unit split between two CTAs meet in a global fix-up area). A final
// pass applies, per token, the post-expert RMSNorm (eps 1e-8), the routing weights and the sum over its routes.
// Weights are decoded exactly in registers (E2M1 code times E4M3 block scale is exact in bf16) and feed wgmma as the
// register A operand (FP32 accumulation); x and the SwiGLU output stream through shared memory as the B operand.
// "WGS" names this kernel's weight layout and its stream-K GEMM below.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <type_traits>

#ifndef SCALES_6BIT
#define SCALES_6BIT 0  // 1: the weight copies carry 6-bit block scales (see the host packer)
#endif

#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)

namespace fused_moe_w4a16 {

// L2 policies (CUTLASS CacheHintSm90): weights stream through once (evict first); inter and ybuf are re-read later in
// the same call (evict last). Hints only: the math and the memory traffic's results are unchanged.
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}

constexpr int HD = 4096;
constexpr int ID = 4096;
constexpr int NW = 16;  // consumer warps (4 warpgroups)
constexpr int NT = NW * 32;
constexpr int NTL = NT + 64;  // launched: NT consumer threads, then the weights producer warp and the x producer warp
// barrier 1: the NT consumer threads; barrier 2: every thread of the CTA (consumers and both producer warps)
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define CTA_SYNC_ALL() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
constexpr int SK_T = 8;   // an expert with at most SK_T routes is one job
constexpr int FT_T = 64;  // max tokens of a job (an expert with more routes is split into jobs of FT_T)
constexpr int RB_A = 2 * ID / 16;
constexpr int RB_B = HD / 16;   // 16-row blocks
constexpr int RB_A_LOG = 9;
constexpr int RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
constexpr int MMAX = 384;
constexpr int EMAX = MMAX * 8;
constexpr int JMAX = 32 + EMAX / FT_T + 8;
constexpr float TWO62 = 4.611686018427388e18f;

// Kernel parameters. Members marked (unused) are not read by this kernel: the layout, and with it the generated code,
// is kept as validated.
struct Params {
  const uint4* unused0; const uint4* unused1; const float* gs13;  // gs13: gate/up global scale per local expert
  const uint4* unused2; const uint4* unused3; const float* gs2;    // gs2: down global scale per local expert
  const uint32_t* unused4; const __nv_bfloat16* norm_w;  // post-expert norm weight (bf16), multiplied in FP32
  const unsigned char* unused5; const unsigned char* unused6;
  const unsigned char* unused7; const unsigned char* unused8;
  const unsigned char* unused9; const unsigned char* unused10;
  const unsigned char* w13; const unsigned char* w2;  // weights: [expert][256-row unit][stage][warpgroup][piece]
  __nv_bfloat16* xA; __nv_bfloat16* xB;  // per job, per stage: x / the SwiGLU output in wgmma B layout [stage][n8][k8][8][8]
  int* xready;                           // per job (and launch parity): rows of xA written
  int* doneAs;                           // per (job, phase-B stage) (and parity): phase-A warpgroup epilogues done (8 = ready)
  int* mfl;                              // flag region: expert counters, launch counter, xready, doneAs (two parities)
  uint32_t zero;  // always 0 (opaque to the compiler)
  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  int M, lo, nloc;
  int* unused11;
  int* unused12;
  __nv_bfloat16* unused13;
  float* ybuf;     // [EMAX, HD] bf16 y rows, then the stream-K fix-up area
  float* ss;       // (unused: only stored to Smem::ssp)
  float* ss1;      // (unused: only stored to Smem::ssp)
  __nv_bfloat16* out;
  unsigned long long* unused14;
};

// Shared memory. Members marked (unused) are not read by this kernel (some are written); they stay for the same reason.
struct Smem {
  uint32_t lut[256];  // (unused)
  float red[4];       // (unused)
  uint64_t bars[24];  // 0..2 weights full, 3..5 weights empty, 6..8 x full, 9..11 x empty
  int wglast[4];      // this warpgroup completed a split unit (phase A)
  int wcp[JMAX + 1];  // phase-A cost prefix per job
  int wcpB[JMAX + 1]; // phase-B cost prefix per job
  int jrow[JMAX + 1]; // first padded row of each job in xA / xB (rows padded to 8 per job)
  uint32_t wtot;      // phase-A total cost
  uint32_t wtotB;     // phase-B total cost
  int wgr[4];         // this CTA's phase-A and phase-B stage ranges
  int seq, fseq, preissued, preissuedB;  // (unused)
  int fcnt[32];       // (unused)
  void* xbuf_ptr;     // (unused)
  int cnt[64], off[64];  // routes per local expert and their first sorted entry
  int wc[NW][32];     // per (warp, expert) route counts, then insertion offsets
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];  // per job: expert, first sorted entry, routes; forder (unused)
  int njF, njS;       // jobs of experts with more than SK_T routes, and of the others
  int gen;            // launch parity: selects the flag and counter set of this launch
  float* ssp;         // (unused)
  int uslot[8];       // (unused)
  int dync[JMAX];     // (unused)
  signed char eid[EMAX];  // route -> local expert, -1 if not local
  short ent[EMAX];    // sorted entries (token * 8 + slot) by expert
  short pos[EMAX];    // route -> sorted position, -1 if not local
};

// floor(a * c / G) without an integer divide (per-launch code runs from a cold instruction cache, where the divide
// subroutines cost ~1 us): a * c < 2^24, rG ~ 1 / G, then an exact +-1 fix-up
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
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

// Dequantize one 32-bit word (8 E2M1 codes) into the 4 bf16x2 A-fragment registers (values e2m1 * 2^-126). The
// host packs each code's bits so that 7 ALU ops and 2 shifts (as multiplies, on the FMA pipe) extract them:
// r0 = q & M, r1 = (q << 4) & M, r2 = rotl(q, 10) & M, r3 = ((q << 6) & 0x80C080C0) | (rotl(q, 14) & 0x01000100),
// M = 0x81C081C0 (sign, exponent and mantissa bits of both bf16 halves).
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  // Overwritten just below: these two assignments are redundant, but removing them changes the code ptxas
  // schedules for the validated build, so they stay.
  r1 = __funnelshift_r(q, q, 6) & M;
  r2 = __funnelshift_r(q, q, 10) & M;
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
}

// ---------------------------------------------------------------- routing prologue (every CTA, identical result)
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
  {  // 16 B loads (E = 8 M; the launcher checks the alignment): one or two per thread, all issued before the stores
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
    // jobs: experts with more than SK_T routes first (in chunks of at most FT_T), then the others (one job each);
    // expert order within each group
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

// ---------------------------------------------------------------- shared-memory ring slots and mbarriers
constexpr int UNIT_BYTES = 36864;  // a weight ring slot: one stage (32 KB of codes + 4 KB of scales, or 3 KB with SC6W)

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

__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
// ---------------------------------------------------------------- WGS: RS-wgmma for every job (stream-K)
// Unit = (job, 256-row block): phase A 32 per job, phase B 16, each 16 stages of 256 K. Stage = 36 KB of weights,
// for each warpgroup q its 64 rows: 8 KB codes [grp][warp][lane][4 words] (natural mma k order) + 1 KB scales
// [grp][warp][g][h][j]; the stage's x slice (the job's token rows, rounded up to 8, x 256 K as wgmma B core matrices
// [n8][32 k8][8 rows][16 B]) sits in its own ring. Warpgroup q accumulates its 64 rows over K with wgmma m64nNk16
// (A = dequantized codes in registers, N = 8 * n-tiles) and runs its own epilogue (rows g / g + 8 are gate / up).
// Work is split by cost-weighted stage ranges (stream-K): a unit cut between two CTAs adds its partial sums into a
// global buffer (indexed by the CTA boundary) and the second contributor runs the epilogue.
constexpr int WGS_NS = 3;                       // weight ring slots (36 KB; freed as soon as the codes are in registers)
constexpr int WGS_NX = 3;                       // x ring slots (freed when the stage's last wgmma retired)
constexpr int WGS_NT = FT_T / 8;                // max n-tiles of a job
constexpr int WGS_PIECE = SCALES_6BIT ? 8960 : 9216;  // one warpgroup's weights in a stage: 8 KB codes + 1 KB (768 B) scales
constexpr int WGS_STG = SCALES_6BIT ? 35840 : 36864;  // bytes of a stage in global memory (the smem slot keeps UNIT_BYTES)
constexpr int WGS_XS = WGS_NT * 4096;           // an x slot: up to FT_T rows x 256 K
constexpr int BW_F = 0;
constexpr int BW_E = 3;
constexpr int BX_F = 6;
constexpr int BX_E = 6 + WGS_NX;  // barrier indices
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int WGS_SLOTS = 160;                  // fixup slots per phase (>= grid + 1)
constexpr int WGS_FIXW = WGS_NT * 512;          // floats per (slot, warpgroup): [n-tile][128 threads][4]
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4;  // partial sums, then counters
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}
constexpr int MF_CE = 0;
constexpr int MF_EXIT = 64;
constexpr int MF_XR = 128;
constexpr int MF_XRS = 96;
constexpr int MF_DA = 384;
constexpr int MF_INTS = 4096;
static_assert(JMAX <= MF_XRS && MF_DA + 2 * JMAX * 16 <= MF_INTS, "flag region");
// hand-off flags and counters: one set per launch parity (a launch zeroes the other parity's set for the next one)
// (volatile shared load: a plain S.gen load is loop-invariant and would stay live in a register across the stage loops)
__device__ __forceinline__ int mf_gen(const Smem& S) {
  int v;
  asm volatile("ld.volatile.shared.s32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(&S.gen)));
  return v;
}
__device__ __forceinline__ int* mf_xr(const Params& p, const Smem& S) { return p.xready + mf_gen(S) * MF_XRS; }
__device__ __forceinline__ int* mf_da(const Params& p, const Smem& S) { return p.doneAs + mf_gen(S) * (JMAX * 16); }
// per-stage cost by n-tiles (1..8), phase A and phase B (relative units, <= 255), fit to measured per-CTA phase
// times: the stream-K split balances these modeled costs
#define WGS_STAGE_COST_A 112, 135, 140, 158, 173, 185, 200, 207
#define WGS_STAGE_COST_B 100, 104, 115, 123, 132, 144, 156, 174
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr int WGS_CA[8] = {WGS_STAGE_COST_A};
constexpr int WGS_CB[8] = {WGS_STAGE_COST_B};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA);
constexpr unsigned long long WGS_PB = wgs_pack8(WGS_CB);
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#define GATHER_ROWS 8  // x rows gathered per batch (loads first, then stores)
#define WGS_FLUSH_GROUP 4  // the commit group of a segment's first stage after which the previous segment's deferred work runs
#define WGS_GROUP_STEPS 2  // k16 steps per wgmma commit group (4 serializes the N=16..32 variants at 96 registers: C7512)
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
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1),
                 "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1),
                 "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<7> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]),
                 "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]),
                 "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<8> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]),
                 "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]),
                 "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
// two producer warps: the weights warp streams every stage's 36 KB through the weight ring (TMA, lane 0), the x warp
// gathers every stage's x slice into the x ring (cp.async) and, in phase B, first waits for the job's phase-A units;
// so the weights run ahead by the whole ring even while x waits
// Phase A runs a CTA's trailing partial unit FIRST, then the rest of its range in order: the CTA that holds a unit's
// first stages otherwise reaches them last, finishes the unit (read back + epilogue) and pays it exposed at the phase
// end. Returns where the first sub-range starts: [sp, g1) then [g0, sp) (sp == g0: no reordering). Phase B keeps the
// order (its first stages wait for phase A's units in order).
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {
  const int last_unit = ((g1 - 1) >> 4) << 4;  // first stage of the unit holding the range's last stage
  return (pb == 0 && (g1 & 15) != 0 && last_unit > g0) ? last_unit : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  CTA_SYNC_ALL();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job
    const unsigned char* base = pb ? p.w2 : p.w13;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) mbar_wait(S.bars + BW_E + ws, wph ^ 1);
      // at M <= 64, stage n is issued only once stage n - 2 has landed (no 3-stage burst at the start)
      if (n >= 2 && p.M <= 64) { const int pn = n - 2; mbar_wait(S.bars + BW_F + pn % WGS_NS, (uint32_t)(pn / WGS_NS) & 1u); }
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_STG;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(WGS_STG) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(WGS_STG), "r"(smem_u32(bar)) L2H_ARG : "memory");
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
  }
}
// x producer: one bulk copy per stage (lane 0): the job's x slice for the stage is contiguous in xA (phase A, written
// by every CTA's gather pass at the start) or xB (phase B, written by the phase-A epilogues), N_pad x 512 B
constexpr int WGS_XROWS = EMAX + 8 * JMAX;  // padded rows of all jobs, upper bound
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the
  // stage ranges while the consumers gather phase A's x
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
  CTA_SYNC_ALL();  // routing tables and this CTA's stage ranges are ready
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
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
      if (n >= WGS_NX) mbar_wait(S.bars + BX_E + xs, xph ^ 1);
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb) { while (ld_acquire(mf_xr(p, S) + j) < npad) __nanosleep(32); }  // every row gathered
      }
      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
      if (pb) { while (ld_acquire(mf_da(p, S) + j * 16 + st) < 8) __nanosleep(32); }
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
}
// phase A's x gather (all consumer threads of every CTA, once, at the start): this CTA's share of the jobs' padded rows
// copied into xA's per-stage wgmma layout, then counted into xready (padding rows are counted, not written)
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = threadIdx.x, nj = S.njF + S.njS;
  const int R = S.jrow[nj];  // R * G < 2^24: exact float muldiv, no divide routine
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;
  // all of a batch's row loads first, then the stores: one x row at a time was one dependent HBM round trip per row
  // (the next row's load could not move above the previous row's store: they may alias), 1.3-7 us at 256 tokens
  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
  constexpr int GB = GATHER_ROWS;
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
          {  // K permutation: k8 group G = tid & 31 of stage tid >> 5 holds the bf16 pairs at stage offsets 2 B(G) + 64 t,
             // B(G) = 8 ((G >> 1) & 3) + 2 (G >> 3) + (G & 1)
            const int G = tid & 31;
            const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256)
                                   + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
            v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
          }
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
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_xr(p, S) + jj), "r"(e - q) : "memory");
      q = e;
    }
  }
}
// Work left from the previous segment, done after the next segment's first wgmma group (so the stores and atomics it
// waits for have long completed): kind 1 = release doneA for job j (phase A), kind 2 = add the stage count of a split
// unit's share and, if that completes the unit, read the summed partials back and run its epilogue.
struct WgsPend { int kind, u, slot, nst; };
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  if (!PB) {
    // SwiGLU straight into xB (phase B's per-stage wgmma B layout) instead of row-major inter
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
    const float gsc = p.gs13[e] * TWO62;
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
        const float v = __fdividef(gt, 1.f + __expf(-gt)) * up;
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16(v));
      }
    }
  } else {
    // y rows only: the per-route sum of squares is formed by the final pass from these rows (no shuffles / atomics)
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = p.gs2[e] * TWO62;
    const float w0 = __bfloat162float(__ldg(p.norm_w + n0)) * gsc, w1 = __bfloat162float(__ldg(p.norm_w + n0 + 8)) * gsc;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
        st_keep_bf16(reinterpret_cast<__nv_bfloat16*>(p.ybuf) + ((size_t)(jst + tk) * HD + n0), __float2bfloat16(d4[h] * w0));
        st_keep_bf16(reinterpret_cast<__nv_bfloat16*>(p.ybuf) + ((size_t)(jst + tk) * HD + n0 + 8), __float2bfloat16(d4[2 + h] * w1));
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
  if (pd.kind == 4) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.mfl + MF_CE + pd.slot), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
  if (pd.kind == 1) {
    // release (cumulative over the warpgroup's epilogue stores ordered by the barrier); pairs with the producer's
    // acquire. Unit ub wrote inter columns ub*128 .. +127: half of phase B stage ub / 2
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_da(p, S) + j * 16 + (ub >> 1)), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  if constexpr (PB) {
  // phase B: the share holding stage 0 (processed last in time, at its CTA's end) finishes the unit (kind 3); the
  // others just count with a fire-and-forget release (no atomic round trip, no drain wait) and the finisher waits
  // for their counts. Phase A: the share whose count completes the unit finishes it.
  if (pd.kind == 2) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(fc), "r"(pd.nst) : "memory");
    pd.kind = 0;
    return;
  }
  if (wt == 0) { while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32); }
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
  // two n-tiles' loads in flight before their zeroing stores and epilogues: one at a time, each load
  // waits behind the previous tile's stores (they may alias), ntt serialized L2 round trips under full HBM load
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
  if (PB) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.mfl + MF_CE + mf_gen(S) * 32 + S.jE[j]), "r"(1) : "memory");
  }
  if (!PB) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(mf_da(p, S) + j * 16 + (ub >> 1)), "r"(1) : "memory");
  }
}
// one segment (stages [s0, s1) of unit u) on NTT n-tiles: accumulate, then finish (whole unit) or hand off (split)
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = (SCALES_6BIT ? 4u : 16u) + p.zero;  // opaque 16 (4 with SC6W): the scale decode's multiply stays an IMAD (FMA pipe)
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)
  // k16 steps per commit group: the whole function shares one register budget (96 at 544 threads) and ptxas
  // serializes every wgmma if any pipeline does not fit (C7512), so the wide-N variants commit 2 steps at a time
  constexpr int GS = WGS_GROUP_STEPS;
  uint32_t af[2][GS][4];
  int prev = -1;  // x slot the last committed group may still read
  // slot-0 descriptor and code pointer, once per segment: a stage adds its slot's offset (the address field cannot
  // carry: shared addresses >> 4 stay below 2^14) instead of rebuilding the descriptor (~8 uniform ops per stage)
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
    // K is permuted inside the stage so that step j of every load group is scale block 4 t + j for this lane:
    // the 4 scale pairs ([j][h] bytes) come from one 8-byte load per stage and are built once per stage
#if SCALES_6BIT
    // SC6: 768 B of scales per piece: plane W (uint32 per thread) | plane H (uint16 per thread); the 4 scale pairs of the stage
    // (bytes 4 v | 2 bits of v6 / v7, see the host packer) are built here once and stay in registers for the 4 load groups
    uint32_t sgs[4];
    {
      const int tt = wp * 32 + lane;
      const uint32_t W = *reinterpret_cast<const uint32_t*>(pc + 8192 + tt * 4);
      const uint32_t H = static_cast<uint32_t>(*reinterpret_cast<const unsigned short*>(pc + 8192 + 512 + tt * 2));
      const uint32_t X = W & 0xFCFCFCFCu, Hm = H & 0xFCFCu;
      const uint32_t p6 = (W & 0x00030303u) * 0x04104000u;
      const uint32_t p7 = ((H & 0x0303u) | (W & 0x03000000u)) * 0x10400004u;
      sgs[0] = __byte_perm(X, 0u, 0x4140u) * k16c + 0x60006000u;
      sgs[1] = __byte_perm(X, 0u, 0x4342u) * k16c + 0x60006000u;
      sgs[2] = __byte_perm(Hm, 0u, 0x4140u) * k16c + 0x60006000u;
      sgs[3] = __byte_perm(p6, p7, 0x0703u) * k16c + 0x60006000u;
    }
#else
    const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#endif
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
#if !SCALES_6BIT
      const uint2 scg = scs;
#endif
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
      } else if (lane == 0) {
        mbar_arrive1(S.bars + BW_E + ws);  // every code and scale of this stage is in registers: weights slot free
      }
#pragma unroll
      for (int h = 0; h < 4 / GS; ++h) {
        const int ci = lg * (4 / GS) + h;  // commit group index in the stage
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          const int js = h * GS + jj;      // k16 step within the 4-step load group
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
          // scales stored [j][h] (rows g, g+8 of step j side by side): one PRMT + one IMAD build both rows' scales in
          // one bf16x2, and the multiplies broadcast its halves (HMUL2 .H0_H0 / .H1_H1): 2 instructions per k16 fewer
#if SCALES_6BIT
          const uint32_t sgp = sgs[js];
#else
          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
#endif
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
          if (prev >= 0) {  // the previous stage's last group just retired: its x slot is free
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
            prev = -1;
          }
        }
        // the previous segment's deferred work, behind group WGS_FLUSH_GROUP of the first stage (this warpgroup's own
        // red.adds / epilogue stores drain a little longer before the count / release atomics)
        if (FIRST && ci == WGS_FLUSH_GROUP && pd.kind) wgs_flush<PB>(p, S, pd);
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
  if (slot >= 0) {  // a share of a unit split between CTAs: add it now, count it later (deferred)
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
    // kind 3: this share finishes the unit (phase B's designated finisher: the share holding stage 0)
    pd = WgsPend{(PB && s0 == 0) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred
  else pd = WgsPend{4, u, (int)(mf_gen(S) * 32 + S.jE[j]), 0};  // phase B: the expert's counter, same deferral
}
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
  // (__forceinline__: outlined by NVVM when it grows, a CALL that makes ptxas serialize every wgmma, C7510)
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {  // [sp, g1) done: then [g0, sp); the bounds come back from smem (no extra live state)
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    // a unit split between CTAs: its fixup slot is the CTA holding its first stage
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
    switch (ntt) {
      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;
    }
    gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);
}
// cost-weighted stage ranges: per-stage cost by the job's n-tiles, a prefix per job and phase (S.wcp, S.wcpB)
// all 32-bit (tot * c < 2^32: tot <= 136 jobs x 512 stages x 255 x 132): no 64-bit divide subroutine calls, which run
// from a cold instruction cache at the start of every launch
#define WGS_UNIT_COST_A 80   // per-unit cost (the epilogue), phase A
#define WGS_UNIT_COST_B 70  // per-unit cost (the epilogue), phase B
__device__ __forceinline__ int wgs_unitc(int pb) { return pb ? WGS_UNIT_COST_B : WGS_UNIT_COST_A; }
__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {
  uint32_t acc = 0, accB = 0;
  for (int j = 0; j < nj; ++j) {
    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
    acc += ((uint32_t)wgs_cost(0, S.jC[j]) * 16u + WGS_UNIT_COST_A) << 5;  // 32 units x (16 stages + unit cost)
    accB += ((uint32_t)wgs_cost(1, S.jC[j]) * 16u + WGS_UNIT_COST_B) << 4;
  }
  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
  S.wtot = acc; S.wtotB = accB;
}
// stage at cost position x (phase pb), the stage whose cost interval holds x
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;  // job: last j with prefix(j) <= x
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]), U = (uint32_t)wgs_unitc(pb), cu = 16u * cs + U;
  const uint32_t r = x - (uint32_t)pre[lo], un = r / cu, rem = r - un * cu;
  const uint32_t st = rem < U ? 0u : min(15u, (rem - U) / cs);  // the unit cost sits before its stage 0
  return (lo << (9 - pb)) + (int)(un * 16u + st);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
// this CTA's stage ranges (stream-K over 256-row units x 16 stages), one thread: the producers stream the same
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
}
// the CTA whose range holds stage s (the fixup slot of a split unit is the CTA holding its first stage)
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t sj = (uint32_t)(s & ((1 << (9 - pb)) - 1)), cs = (uint32_t)wgs_cost(pb, S.jC[j]), U = (uint32_t)wgs_unitc(pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (sj >> 4) * (16u * cs + U) + U + ((sj & 15u) + 1u) * cs;
  // largest c with floor(tot * c / G) < xe
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}

__global__ void __launch_bounds__(NTL, 1) fused_moe_w4a16_kernel(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = threadIdx.x;
  // programmatic dependent launch: everything below reads the previous kernel's outputs (routing, x) or writes
  // scratch, so wait for it here; without the launch attribute this returns at once
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (tid >= NT) {
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
  // pull every token row of x into L2 now (one 128 B line per thread-iteration); the gather pass reads them next
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
  // Zero iterations: this loop filled S.lut (fp8 e4m3 code -> bf16x2 value * 2^64) for a scale decode this kernel
  // does not use. It is kept because the compiler still emits it (it does not prove tid >= 0) and removing it changes
  // the generated code of the validated build.
  for (int i = tid; i < 0; i += NT) {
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
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    S.preissued = 0;
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
    // the generation can only change at this launch's grid barrier, which every CTA reaches after this point
    // launch parity: the exit counter wraps at 2 G and every CTA bumps it once at its start, so it reads G * n (mod 2 G) plus
    // the CTAs of this launch that got here first (< G): >= G exactly in odd launches
    const int gen = atomicInc(reinterpret_cast<unsigned*>(p.mfl + MF_EXIT), 2u * gridDim.x - 1u) >= gridDim.x ? 1 : 0;
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
  }
  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
  route(p, S);
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");  // the x producer computes the stage ranges
  {  // the other parity's counters and hand-off flags belong to the next launch (the previous launch is over): zero them
    const int o = 1 - S.gen;
    for (int i = blockIdx.x * NT + tid; i < 32 + MF_XRS + JMAX * 16; i += gridDim.x * NT) {
      if (i < 32) p.mfl[MF_CE + o * 32 + i] = 0;
      else if (i < 32 + MF_XRS) p.mfl[MF_XR + o * MF_XRS + (i - 32)] = 0;
      else p.mfl[MF_DA + o * (JMAX * 16) + (i - 32 - MF_XRS)] = 0;
    }
  }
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
  // phase A's x into xA (this CTA's share of the rows), before the producers start: its x reads do not queue behind
  // every CTA's first weight stages
  wgs_gather(p, S);
  CTA_SYNC_ALL();
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0;
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
  }
  // programmatic dependent launch: the next kernel may start its own prologue now (its griddepcontrol.wait still
  // waits for this whole grid to finish and its writes to be visible)
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // grid barrier on this launch's counter (two, by generation: the other one was zeroed by this launch for the next);
  // the last arriver bumps the generation, which no CTA of this launch reads again
  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]
  // item = one token's whole row (thread = 8 columns): pass 1 sums each local route's y^2 over the row (warp
  // shuffles, then the 16 warps' partials through smem: the ring is free now), pass 2 re-reads the rows (L2 hits)
  {
    static_assert(HD == NT * 8, "8 columns per thread");
    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
      if (tid < 8) {  // the token's local experts are complete when all their jobs' units were counted by all 4 warpgroups
        if (S.pos[tk * 8 + tid] >= 0) {
          const int e = S.eid[tk * 8 + tid], tot = S.cnt[e];
          const int target = 64 * (tot > SK_T ? (tot + FT_T - 1) / FT_T : 1);
          const int* cp = p.mfl + MF_CE + S.gen * 32 + e;
          for (int n = 0; ld_acquire(cp) < target && n < 4000000; ++n) {
          }
        }
      }
      CTA_SYNC();
      int qv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
      float ps[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        ps[sl] = 0.f;
        if (qv[sl] >= 0) {
          const uint4 yr = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.ybuf) + (size_t)qv[sl] * HD) + tid);
          const float2 y0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.x)), y1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.y));
          const float2 y2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.z)), y3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.w));
          const float4 a = make_float4(y0.x, y0.y, y1.x, y1.y), b = make_float4(y2.x, y2.y, y3.x, y3.y);
          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        }
      }
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {  // uniform over the CTA (one token)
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
          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
          const uint4 yr = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.ybuf) + (size_t)qv[sl] * HD) + tid);
          const float2 y0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.x)), y1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.y));
          const float2 y2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.z)), y3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.w));
          const float4 a = make_float4(y0.x, y0.y, y1.x, y1.y), b = make_float4(y2.x, y2.y, y3.x, y3.y);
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
  // nothing to reset at exit: the flags were zeroed after the barrier, ss is double buffered
}

}  // namespace fused_moe_w4a16

// ------------------------------------------------------------------------------------------------ host side
// Sizes the caller allocates (see fused_moe_w4a16_sizes) and the launch. Both return plain values / CUDA error codes;
// the C++ wrapper checks the tensors and turns a non-zero code into an exception.
using namespace fused_moe_w4a16;

static constexpr size_t kSmemBytes =
    ((sizeof(Smem) + 127) / 128) * 128 + (size_t)WGS_NS * UNIT_BYTES + (size_t)WGS_NX * WGS_XS;

// [max tokens per launch, gate/up weight bytes per expert, down weight bytes per expert, flag ints, ybuf floats,
//  x staging elements (bf16), dynamic shared memory bytes, max grid]
void fused_moe_w4a16_sizes(long long* out) {
  out[0] = MMAX;
  out[1] = (long long)(2 * ID / 256) * 16 * 4 * WGS_PIECE;
  out[2] = (long long)(HD / 256) * 16 * 4 * WGS_PIECE;
  out[3] = MF_INTS;
  out[4] = (long long)EMAX * HD + (long long)WGS_FIXF;
  out[5] = 2LL * WGS_XROWS * HD;
  out[6] = (long long)kSmemBytes;
  out[7] = WGS_SLOTS - 1;
}

int fused_moe_w4a16_launch(const void* w13, const void* w2, const float* gs13, const float* gs2, const void* norm_w,
                           const void* x, const int* topk_ids, const float* topk_w, void* out, int* flags, float* ybuf,
                           void* xstage, int M, int lo, int nloc, int grid, cudaStream_t stream) {
  static unsigned configured = 0;  // per device: the kernel's dynamic shared memory limit is set
  int dev = 0;
  cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess) return (int)e;
  if (dev < 32 && !((configured >> dev) & 1u)) {
    e = cudaFuncSetAttribute(fused_moe_w4a16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kSmemBytes);
    if (e != cudaSuccess) return (int)e;
    configured |= 1u << dev;
  }
  Params p = {};
  p.w13 = (const unsigned char*)w13;
  p.w2 = (const unsigned char*)w2;
  p.gs13 = gs13;
  p.gs2 = gs2;
  p.norm_w = (const __nv_bfloat16*)norm_w;
  p.x = (const __nv_bfloat16*)x;
  p.topk_ids = topk_ids;
  p.topk_w = topk_w;
  p.out = (__nv_bfloat16*)out;
  p.M = M;
  p.lo = lo;
  p.nloc = nloc;
  p.zero = 0;
  p.mfl = flags;
  p.xready = flags + MF_XR;
  p.doneAs = flags + MF_DA;
  p.ybuf = ybuf;
  p.xA = (__nv_bfloat16*)xstage;
  p.xB = p.xA + (size_t)WGS_XROWS * HD;
  // The launch's own status (not cudaGetLastError, which may hold an unrelated earlier error).
  void* args[] = {&p};
  return (int)cudaLaunchKernel((const void*)fused_moe_w4a16_kernel, dim3((unsigned)grid), dim3(NTL), args, kSmemBytes,
                               stream);
}
"""

CPP_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

void fused_moe_w4a16_sizes(long long* out);
int fused_moe_w4a16_launch(const void* w13, const void* w2, const float* gs13, const float* gs2, const void* norm_w,
                           const void* x, const int* topk_ids, const float* topk_w, void* out, int* flags, float* ybuf,
                           void* xstage, int M, int lo, int nloc, int grid, cudaStream_t stream);

// [max tokens, gate/up weight bytes per expert, down weight bytes per expert, flag ints, ybuf floats, x staging
//  elements, dynamic shared memory bytes, max grid]
std::vector<int64_t> sizes() {
  long long v[8];
  fused_moe_w4a16_sizes(v);
  return std::vector<int64_t>(v, v + 8);
}

static void check_tensor(const torch::Tensor& t, const torch::Tensor& like, torch::ScalarType dtype, int64_t numel,
                         const char* what) {
  TORCH_CHECK(t.is_cuda() && t.get_device() == like.get_device() && t.scalar_type() == dtype && t.is_contiguous() &&
                  t.numel() >= numel,
              what, ": needs a contiguous ", dtype, " tensor of at least ", numel, " elements on the device of x");
}

static void check_align16(const torch::Tensor& t, const char* what) {
  TORCH_CHECK(((uintptr_t)t.data_ptr() & 15) == 0, what, ": needs a 16-byte aligned data pointer");
}

void run(torch::Tensor w13, torch::Tensor w2, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor norm_w,
         torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_weights, torch::Tensor out, torch::Tensor flags,
         torch::Tensor ybuf, torch::Tensor xstage, int64_t lo, int64_t nloc, int64_t grid) {
  long long s[8];
  fused_moe_w4a16_sizes(s);
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 4096 && x.size(0) >= 1 && x.size(0) <= s[0],
              "x: needs [M, 4096] with 1 <= M <= ", s[0]);
  const int64_t M = x.size(0);
  TORCH_CHECK(topk_ids.dim() == 2 && topk_ids.size(0) == M && topk_ids.size(1) == 8, "topk_ids: needs [M, 8]");
  TORCH_CHECK(topk_weights.dim() == 2 && topk_weights.size(0) == M && topk_weights.size(1) == 8,
              "topk_weights: needs [M, 8]");
  TORCH_CHECK(nloc >= 1 && nloc <= 32, "nloc must be in 1..32");
  TORCH_CHECK(grid >= 1 && grid <= s[7], "grid must be in 1..", s[7]);
  check_tensor(x, x, torch::kBFloat16, M * 4096, "x");
  check_tensor(topk_ids, x, torch::kInt32, M * 8, "topk_ids");
  check_tensor(topk_weights, x, torch::kFloat32, M * 8, "topk_weights");
  check_tensor(out, x, torch::kBFloat16, M * 4096, "out");
  check_tensor(w13, x, torch::kUInt8, nloc * s[1], "w13");
  check_tensor(w2, x, torch::kUInt8, nloc * s[2], "w2");
  check_tensor(gs13, x, torch::kFloat32, nloc, "gs13");
  check_tensor(gs2, x, torch::kFloat32, nloc, "gs2");
  check_tensor(norm_w, x, torch::kBFloat16, 4096, "norm_w");
  check_tensor(flags, x, torch::kInt32, s[3], "flags");
  check_tensor(ybuf, x, torch::kFloat32, s[4], "ybuf");
  check_tensor(xstage, x, torch::kBFloat16, s[5], "xstage");
  check_align16(x, "x");
  check_align16(topk_ids, "topk_ids");
  check_align16(out, "out");
  check_align16(w13, "w13");
  check_align16(w2, "w2");
  check_align16(ybuf, "ybuf");
  check_align16(xstage, "xstage");
  const int err = fused_moe_w4a16_launch(
      w13.data_ptr(), w2.data_ptr(), gs13.data_ptr<float>(), gs2.data_ptr<float>(), norm_w.data_ptr(), x.data_ptr(),
      topk_ids.data_ptr<int>(), topk_weights.data_ptr<float>(), out.data_ptr(), flags.data_ptr<int>(),
      ybuf.data_ptr<float>(), xstage.data_ptr(), (int)M, (int)lo, (int)nloc, (int)grid,
      c10::cuda::getCurrentCUDAStream());
  TORCH_CHECK(err == 0, "fused_moe_w4a16: ", cudaGetErrorString((cudaError_t)err));
}
"""

_FUNCTIONS = ["sizes", "run"]
# Compiled extensions by build (6-bit block scales or not); compiled code only.
_EXTENSIONS = {}
# Device index -> scratch shared by every layer on that device (layers run one after another on one stream).
_SCRATCH = {}


def load_inline_isolated(**kwargs):
    """``load_inline`` into a private build directory.

    torch builds JIT extensions under the user cache directory and serialises builds of one module with a lock file
    that is left behind if a build is interrupted. A per-process directory under the system temp directory is writable
    in a read-only container and can never meet a stale lock. Fall back to torch's default location only if it cannot
    be created.
    """
    from torch.utils.cpp_extension import load_inline

    build_dir = os.path.join(
        tempfile.gettempdir(),
        "sglang_fused_moe_w4a16",
        "%s_%d_%s" % (kwargs["name"], os.getpid(), uuid.uuid4().hex[:8]),
    )
    try:
        os.makedirs(build_dir, exist_ok=True)
    except OSError:
        return load_inline(**kwargs)
    return load_inline(build_directory=build_dir, **kwargs)


def _extension(scales_6bit: bool):
    """Compile (once per process and build) and return the extension; sm_90 only."""
    if scales_6bit not in _EXTENSIONS:
        major, minor = torch.cuda.get_device_capability()
        if major != 9:
            raise RuntimeError("the fused W4A16 MoE kernel needs an sm_90 GPU")
        arch = "%d%da" % (major, minor)
        tag = hashlib.sha1((CUDA_SRC + CPP_SRC).encode()).hexdigest()[:12]
        _EXTENSIONS[scales_6bit] = load_inline_isolated(
            name="fused_moe_w4a16_%s_sc%d_sm%s" % (tag, int(scales_6bit), arch),
            cpp_sources=CPP_SRC,
            cuda_sources=CUDA_SRC,
            functions=_FUNCTIONS,
            extra_cuda_cflags=[
                "-O3",
                "-gencode=arch=compute_%s,code=sm_%s" % (arch, arch),
                "-DSCALES_6BIT=%d" % int(scales_6bit),
            ],
            verbose=False,
        )
    return _EXTENSIONS[scales_6bit]


def _scratch(dev, sizes):
    """Scratch shared by every layer on ``dev``: the kernel's flags and counters (two sets, by launch parity), the y
    rows plus the stream-K fix-up area, and the x / SwiGLU staging rows. Zeroed once: the kernel returns the flags,
    counters and fix-up sums to zero for the next launch."""
    key = torch.device(dev).index
    if key not in _SCRATCH:
        _SCRATCH[key] = (
            torch.zeros((sizes[3],), dtype=torch.int32, device=dev),
            torch.zeros((sizes[4],), dtype=torch.float32, device=dev),
            torch.zeros((sizes[5],), dtype=torch.bfloat16, device=dev),
        )
    return _SCRATCH[key]


# ---------------------------------------------------------------------------------------------------- weight packing
def _decodable_scales(*sfs) -> bool:
    """True if every block-scale byte is a positive normal E4M3 value (0x08..0x7E): the kernel decodes those exactly."""
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True


def _scales_fit_6bit(*sfs) -> bool:
    """True if every block-scale byte is in 0x40..0x7F, so byte - 0x40 is a lossless 6-bit value."""
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x40) | (b > 0x7F)).any()):
            return False
    return True


def _code_bit_positions():
    """(register, upper half, code bit) -> bit of the packed 32-bit word.

    A word holds the 8 E2M1 codes of one lane's wgmma A fragment for one k16 step: register R (0..3), lower and upper
    bf16 half. dq4() in the kernel extracts register R's code bits (m, e0, e1, s at bf16 bits 6, 7, 8, 15 of each half)
    from the word as stored (R = 0), shifted left by 4 (R = 1), rotated left by 10 (R = 2) and, for R = 3, shifted
    left by 6, except the e1 bits, rotated left by 14. The positions are a permutation of 0..31 (asserted).
    """
    pos = {}
    for reg in range(4):
        for up in range(2):
            out_bits = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
            for b, o in out_bits.items():
                d = (0, 28, 22, 18 if b == 2 else 26)[reg]
                pos[(reg, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_POS = _code_bit_positions()


def _split_nibbles(codes, rows):
    """Packed uint8 codes (2 per byte, low nibble first) of the given rows -> ([R, K] 4-bit codes, R)."""
    c = codes.index_select(0, rows)
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
    return nib, c.shape[0]


def _scatter_code_bits(word, code, reg, up):
    """OR one code's 4 bits into ``word`` at the positions for (reg, up)."""
    for b in range(4):
        word |= ((code >> b) & 1) << _POS[(reg, up, b)]
    return word


def _pack_codes(codes, rows):
    """Codes of one expert in the given row order -> int32 words [16-row block][warp 8][chunk 8][g][t][s]: word
    (rb, w, c, g, t, s) holds k = 64 c + 16 s + 8 q + 2 t + e of rows g (h = 0) and g + 8 (h = 1), as the wgmma A
    fragment registers (h, q) = (0, 0), (1, 0), (0, 1), (1, 1) and halves e = 0, 1."""
    nib, R = _split_nibbles(codes, rows)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)  # rb, h, g, w, c, s, q, t, e
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(
        torch.int64
    )  # rb, w, c, g, t, s, h, q, e
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for reg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            word = _scatter_code_bits(word, n[..., h, q, up], reg, up)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _k_permutation():
    """Stage position p -> stage column k (256 columns per stage). p = 16 s + c (k16 step s = 4 lg + j, fragment
    column c of lane t = (c >> 1) & 3, i = (c & 1) | ((c >> 3) << 1)); k = 16 (4 t + j) + 4 lg + i, so lane t's
    columns of step j in all four load groups lie in block-scale block 4 t + j."""
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k


def _permute_k(codes):
    """Codes uint8 [R, K/2] -> the same codes with K permuted inside every 256-column stage."""
    R, K = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)
    nib = nib.index_select(2, _k_permutation().to(codes.device)).reshape(R, K // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _gate_up_rows(intermediate, dev):
    """Gate/up row order: gate and up rows interleaved in 8-row groups (rows g / g + 8 of a 16-row block), with the
    gate/up pair of 16-row block r16, lane g producing SwiGLU column colmap(8 r16 + g), where colmap(P) = 256 (P >> 8) +
    _k_permutation()[P & 255] is the column the down GEMM reads at K position P."""
    rb = torch.arange(intermediate // 8, device=dev)
    g = torch.arange(8, device=dev)
    rows = torch.stack(
        (8 * rb[:, None] + g[None, :], intermediate + 8 * rb[:, None] + g[None, :]), 1
    ).reshape(-1)
    r = rows.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    P = torch.arange(gate.numel(), device=dev)
    cm = (P >> 8) * 256 + _k_permutation().to(dev)[P & 255]
    return torch.stack(
        (gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1
    ).reshape(-1)


def _scales_6bit(s):
    """6-bit block scales of a piece: [..., 1024] bytes (thread t: 8 bytes s0..s7 = [j][h]) -> [..., 768]: plane W
    (4 bytes per thread: 4 v_n | piece_n, n = 0..3) then plane H (2 bytes per thread: 4 v_(4+n) | piece_(4+n)), with
    v = byte - 0x40 and v6 = pieces 0..2, v7 = pieces 3..5 (2 bits each)."""
    lead = s.shape[:-1]
    v = s.view(*lead, 128, 8).to(torch.int32) - 0x40
    assert int(v.min()) >= 0 and int(v.max()) <= 63
    v6, v7 = v[..., 6], v[..., 7]
    piece = [
        (v6 >> 0) & 3,
        (v6 >> 2) & 3,
        (v6 >> 4) & 3,
        v7 & 3,
        (v7 >> 2) & 3,
        (v7 >> 4) & 3,
    ]
    wb = torch.stack([(v[..., n] << 2) | piece[n] for n in range(4)], -1).to(
        torch.uint8
    )
    hb = torch.stack([(v[..., 4 + n] << 2) | piece[4 + n] for n in range(2)], -1).to(
        torch.uint8
    )
    return torch.cat([wb.reshape(*lead, 512), hb.reshape(*lead, 256)], -1).contiguous()


def _pack_expert(codes, sf, rows, scales_6bit):
    """One expert's weights in the kernel's layout: [256-row unit][stage (16)][warpgroup q (4)][piece]. Warpgroup q
    owns rows 64 q .. 64 q + 63 of the unit; stage st holds k16 steps 16 st .. 16 st + 15: codes [group (4)][warp (4)]
    [lane (32)][4 words] (word (group, j) = k16 step 16 st + 4 group + j), then the scales [warp][g][t][j][h] (1024
    bytes, or 768 with 6-bit scales)."""
    wn = _pack_codes(_permute_k(codes), rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)  # rb16, w8, c8, g, t, s
    w = (
        w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
    )  # rb16, k16 step (w8, c8, s), lane (g, t)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)  # ub, q, warp, st, group, j, lane
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()  # ub, st, q, group, warp, lane, j
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(
        0, rows
    )  # [R, 256]: one byte per row per 16 K
    s = s.view(
        nub, 4, 4, 2, 8, 16, 4, 4
    )  # ub, q, warp, h, g, st, t, j (block 16 st + 4 t + j)
    s = (
        s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
    )  # ub, st, q, warp, g, t, j, h
    if scales_6bit:
        s = _scales_6bit(s)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


# ------------------------------------------------------------------------------------------------------- entry points
def prepare_weights(weights):
    """Pack one layer's local NVFP4 experts into the kernel's layout and build the kernel.

    weights: ``w13`` uint8 [32, 8192, 2048] (gate rows, then up rows), ``w13_sf`` E4M3 [32, 8192, 256], ``w13_gs``
    fp32 [32] (one global scale per expert for gate and up), ``w2`` uint8 [32, 4096, 2048], ``w2_sf`` E4M3
    [32, 4096, 256], ``w2_gs`` fp32 [32], ``post_norm_w`` bf16 [4096] (the post-expert norm weight as the Marlin
    path binds it). Returns the state for ``routed_experts``, or None when the block-scale bytes rule out the kernel's
    exact scale decode. Codes and scales are permuted bit-exactly, never requantized.
    """
    dev = weights["w13"].device
    intermediate = weights["w13"].shape[1] // 2
    hidden = weights["w2"].shape[1]
    assert intermediate == HIDDEN and hidden == HIDDEN
    assert (
        weights["w13"].shape[0] == LOCAL_EXPERTS
        and weights["w2"].shape[0] == LOCAL_EXPERTS
    )
    assert weights["post_norm_w"].dtype == torch.bfloat16
    assert (
        weights["w13_gs"].dtype == torch.float32
        and weights["w2_gs"].dtype == torch.float32
    )
    sf13, sf2 = weights["w13_sf"], weights["w2_sf"]
    if not _decodable_scales(sf13, sf2):
        return None
    scales_6bit = _scales_fit_6bit(sf13, sf2)
    rows13 = _gate_up_rows(intermediate, dev)
    rows2 = torch.arange(hidden, device=dev)
    w13 = w2 = None
    for e in range(LOCAL_EXPERTS):
        a = _pack_expert(weights["w13"][e], sf13[e], rows13, scales_6bit)
        b = _pack_expert(weights["w2"][e], sf2[e], rows2, scales_6bit)
        if w13 is None:  # filled expert by expert: no list of copies to concatenate
            w13 = torch.empty((LOCAL_EXPERTS, a.numel()), dtype=a.dtype, device=dev)
            w2 = torch.empty((LOCAL_EXPERTS, b.numel()), dtype=b.dtype, device=dev)
        w13[e].copy_(a)
        w2[e].copy_(b)
        del a, b
    ext = _extension(scales_6bit)
    sizes = ext.sizes()
    return {
        "w13": w13.view(-1),
        "w2": w2.view(-1),
        "gs13": weights["w13_gs"].contiguous(),
        "gs2": weights["w2_gs"].contiguous(),
        "norm_w": weights["post_norm_w"].contiguous(),
        "scratch": _scratch(dev, sizes),
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
        "ext": ext,
        "bytes": w13.numel() * w13.element_size() + w2.numel() * w2.element_size(),
        "scales_6bit": scales_6bit,
    }


def routed_experts(hidden, topk_ids, topk_weights, state, lo, nloc):
    """Routed experts of one layer for any number of tokens: ``out[M, 4096]`` bf16.

    hidden: [M, 4096] bf16 (after the pre-expert norm); topk_ids: [M, 8] global expert ids (this rank owns
    ``lo .. lo + nloc - 1``); topk_weights: [M, 8] routing weights. The output is fully combined: the post-expert norm
    and the routing weights are applied and the routes summed. Runs on the current stream without host
    synchronisation (CUDA-graph capturable).
    """
    x = hidden.contiguous()
    M = x.shape[0]
    if topk_ids.shape[-1] != TOP_K:
        raise ValueError(f"routed_experts: top-k {topk_ids.shape[-1]} != {TOP_K}")
    if not (0 < nloc <= LOCAL_EXPERTS):
        raise ValueError(
            f"routed_experts: nloc={nloc} out of range (1..{LOCAL_EXPERTS})"
        )
    out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=x.device)
    if M == 0:
        return out
    if x.data_ptr() & 15:
        x = x.clone()
    ids = topk_ids.to(torch.int32).contiguous()
    if ids.data_ptr() & 15:  # the routing loads topk_ids 16 bytes at a time
        ids = ids.clone()
    tw = topk_weights.to(torch.float32).contiguous()
    pieces = -(-M // CHUNK_TOKENS)
    step = -(-M // pieces)
    ext, (flags, ybuf, xstage) = state["ext"], state["scratch"]
    for m0 in range(0, M, step):
        m1 = min(M, m0 + step)
        ext.run(
            state["w13"],
            state["w2"],
            state["gs13"],
            state["gs2"],
            state["norm_w"],
            x[m0:m1],
            ids[m0:m1],
            tw[m0:m1],
            out[m0:m1],
            flags,
            ybuf,
            xstage,
            lo,
            nloc,
            state["grid"],
        )
    return out
