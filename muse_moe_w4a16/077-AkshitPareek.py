# okc: problem=muse_moe_w4a16
# Third-party code, submitted with attribution: this file is Madhavan113's muse_moe_w4a16 entry from
# https://github.com/Madhavan113/kerneloptimizer (muse_moe_w4a16/submission.py), itself a derived work of
# https://github.com/vjeux/okc-2026 (muse_moe_w4a16.py), Copyright (c) 2026 vjeux; modifications Copyright (c) 2026
# Madhavan113; licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# Modifications by team AkshitPareek (marked "mo" / "s5"): OKC_DQ8 (an 8-op E2M1 decode after lee101/openkernels,
# Apache-2.0, https://github.com/lee101/openkernels), a 17..32-token WGS build with WGSREORD=0, and OKC_S5 (lossless
# 5-bit block-scale codes in the skinny-unit and WGS weight copies, checked and repacked in prepare()).
# More by team AkshitPareek (the lk / mb block at the end): a second copy of vjeux's moe_fused (https://github.com/vjeux/okc-2026,
# Apache-2.0, http://www.apache.org/licenses/LICENSE-2.0) as our decode layer runs it (local_start on device, DQ8 after
# lee101/openkernels (Apache-2.0), 5-bit scales, OKC_BF after FlashInfer's MonoMoE (Apache-2.0), WGS cost table and
# start-up changes, OKC_DK3 6-bit WGS scale layout, OKC_KPERM = KPERM3 K re-layout after alygg77/okc-muse-spark-kernels
# (Apache-2.0, Copyright 2026 alygg77)) and our own 1-token MoE kernel (x2); kernel_fn picks per token-count bucket.
# Derived work. Base: https://github.com/vjeux/okc-2026 (muse_moe_w4a16.py), Copyright (c) 2026 vjeux,
# licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# Modifications Copyright (c) 2026 Madhavan113, same license. See NOTICE in the repository root.
"""Routed experts (NVFP4 W4A16 MoE) as one persistent CUDA kernel plus two tiny ones.

route_kernel builds the per-expert token lists on device; moe_main streams each touched expert's
prepacked NVFP4 weights once (GEMM1 + SwiGLU, then GEMM2 + scaled output + sum of squares for the
post-expert RMSNorm); final_kernel applies the norm and the routing weights and sums per token.
Weights are only repacked (bit/byte permutations), never requantized.
"""

from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline


class Weights(TypedDict):
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_norm_w: torch.Tensor


class Config(TypedDict):
    bs: int
    d_hidden: int
    d_expert: int
    n_experts: int
    local_start: int
    local_count: int
    top_k: int
    sharding: str


class Inputs(TypedDict):
    hidden_states: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    config: Config


CUDA_SRC = r'''
// muse_moe_w4a16 v2: one persistent kernel: routing prologue, GEMM1+SwiGLU, GEMM2+norm stats, final norm/sum.
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#ifndef OKC_DEBUG
#define OKC_DEBUG 0
#endif
#ifndef OKC_NS
#define OKC_NS 4
#endif
#ifndef OKC_FNST
#define OKC_FNST 4
#endif
#ifndef OKC_USE_TMA
#define OKC_USE_TMA 1
#endif
#ifndef OKC_TWOACC
#define OKC_TWOACC 1
#endif
#ifndef OKC_NACC
#define OKC_NACC 2
#endif
#ifndef OKC_BEPI
#define OKC_BEPI 0
#endif
#ifndef OKC_FPF
#define OKC_FPF 4
#endif
#ifndef OKC_RLOAD
#define OKC_RLOAD 1  // routing: all topk_ids loads issued before the smem stores
#endif
#ifndef OKC_SKSC2
#define OKC_SKSC2 0  // skinny dequant: one scale build per row pair, HMUL2 half broadcasts (MID: +0.8% at bs16 with
                     // OKC_FTSC2; the TINY builds measured -0.5%, so off by default)
#endif
#ifndef OKC_FTSC2
#define OKC_FTSC2 0  // fat dequant (WGALU scales): HMUL2 half broadcasts instead of byte_perm duplicates
#endif
#ifndef OKC_F1EARLY
#define OKC_F1EARLY 1  // tiny builds: FAST1 warp issues its topk loads before lane 0's barrier inits
#endif
#ifndef OKC_WGSFINSS
#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)
#endif
#ifndef OKC_WGSDESC0
#define OKC_WGSDESC0 1  // WGS: x descriptor / code pointer from a per-segment slot-0 base + slot offset
#endif
#ifndef OKC_WGSSC2
#define OKC_WGSSC2 1  // WGS: scale layout [j][h] (template_v34 _wgs_copy) and one scale build per k16 step
#endif
#ifndef OKC_FINCOL
#define OKC_FINCOL 1
#endif
#ifndef OKC_WGMIN
#define OKC_WGMIN 9
#endif
#ifndef OKC_WGALU
#define OKC_WGALU 1
#endif
#ifndef OKC_XPRE
#define OKC_XPRE 1
#endif
#ifndef OKC_PROBE
#define OKC_PROBE 0
#endif
#ifndef OKC_EPI4
#define OKC_EPI4 1
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define FAST1_ARCH 1
#else
#define FAST1_ARCH 0
#endif
#ifndef OKC_FAST1
#define OKC_FAST1 3
#endif
#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY && FAST1_ARCH && OKC_USE_TMA)
#ifndef OKC_CPFF
#define OKC_CPFF 1
#endif
#ifndef OKC_FCOSTBB
#define OKC_FCOSTBB OKC_FCOSTB
#endif
#ifndef OKC_FCOSTSB
#define OKC_FCOSTSB OKC_FCOST
#endif
#ifndef OKC_DYN
#define OKC_DYN 1
#endif
#ifndef OKC_DYNK
#define OKC_DYNK 4
#endif
#ifndef OKC_TDYN
#define OKC_TDYN 0
#endif
#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)
#ifndef OKC_FT_T
#define OKC_FT_T 64
#endif
#ifndef OKC_SPLIT
#define OKC_SPLIT 0  // skinny-only build with experts of > SK_T tokens split into <= SK_T-token jobs (MID, Oct 26)
#endif
#ifndef OKC_DQ8
#define OKC_DQ8 0  // (mo) lee101's 8-op E2M1 decode (needs the DQ8 repack on the host)
#endif
#ifndef OKC_S5
#define OKC_S5 0  // (s5) 5-bit block-scale codes per lane group (team AkshitPareek; needs the host's s5 repack)
#endif
#ifndef OKC_S5B0
#define OKC_S5B0 0x50  // (s5) the smallest e4m3 code a group base can take (host: the tensors' smallest code)
#endif
#ifndef OKC_S5SH
#define OKC_S5SH 1  // (s5) slots 1 / 2 as (masked word >> 1 / 6) + K (LOP3 + LEA.HI) instead of IMAD.HI (0: ptxas pairs {0, K} per use)
#endif
#ifndef OKC_S5HI
#define OKC_S5HI 0  // (s5) slots 1 / 2: 1 = mad.wide with a 64-bit {K, K} addend (else mad.hi: ptxas pairs {0, K} per use)
#endif
#ifndef OKC_S5LD
#define OKC_S5LD 0  // (s5) WGS scale-word loads: 0 = words 2-3 in lg 0, 4-5 in lg 2; 1 = all at the stage start; 2 = lg 1 / 2
#endif
#ifndef OKC_TINY
#define OKC_TINY 0
#endif
#ifndef OKC_NW
#define OKC_NW 8
#endif
#ifndef OKC_EARLYN
#define OKC_EARLYN 1
#endif
#ifndef OKC_BIGM
#define OKC_BIGM 64
#endif
#ifndef OKC_XPF2
#define OKC_XPF2 1
#endif
#ifndef OKC_XPF
#define OKC_XPF 0
#endif
#ifndef OKC_CPF
#define OKC_CPF 1
#endif
#ifndef OKC_FATSTATIC
#define OKC_FATSTATIC 1
#endif
#ifndef OKC_FCOST
#define OKC_FCOST 40
#endif
#ifndef OKC_FCOST2
#define OKC_FCOST2 OKC_FCOST
#endif
#ifndef OKC_FCOSTB
#define OKC_FCOSTB 40
#endif
#ifndef OKC_FCOSTB2
#define OKC_FCOSTB2 OKC_FCOSTB
#endif
#ifndef OKC_WS
#define OKC_WS 0  // tiny build: one extra helper warp issues the ring's TMA copies and runs every skinny epilogue
#endif
#ifndef OKC_WSDYN
#define OKC_WSDYN 0  // WS: dynamic unit claiming: each phase = static equal slices of the first units, then a pool
                     // of the last max(G, nS >> OKC_WSDYNS) units claimed one at a time (one atomic in flight) by the
                     // helper warp, which owns the whole unit sequence (both phases) and publishes it in S.uid
#endif
#ifndef OKC_WSDYNS
#define OKC_WSDYNS 2
#endif
#ifndef OKC_LAUNCHCHK
#define OKC_LAUNCHCHK 0  // dev: check the launch and synchronize after it (reports smem size and the CUDA error)
#endif
#ifndef OKC_WGSX
#define OKC_WGSX 0  // dev: 1 = WGS without the wgmma, 2 = WGS phases skipped
#endif
#ifndef OKC_WGSREL32
#define OKC_WGSREL32 0  // WGS: every consumer lane arrives on the empty slot (else lane 0 of each warp)
#endif
#ifndef OKC_WGS
#define OKC_WGS 0  // tiny build on RS-wgmma: 4 consumer warpgroups split K of 64-row units, plus a TMA producer warp
#endif
#if OKC_WGS && !(OKC_NW == 16 && !OKC_FAST1 && OKC_PRMTSC && !OKC_WS && OKC_FINCOL)
#error "OKC_WGS: 16 warps, PRMT scales, column final pass, no FAST1 / WS"
#endif
#ifndef OKC_FDIV
#define OKC_FDIV 1  // SwiGLU's divide as MUFU.RCP + FMUL (no IEEE div.rn slow-path call in the epilogue)
#endif
#if OKC_FDIV
#define SILU_DIV(a, b) __fdividef((a), (b))
#else
#define SILU_DIV(a, b) ((a) / (b))
#endif
#ifndef OKC_UWARP
#define OKC_UWARP 1  // warp index through a shuffle, so ptxas can keep warp-derived values in uniform registers
#endif
#if OKC_UWARP
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#else
#define WARP_IDX(t) ((t) >> 5)
#endif
#ifndef OKC_DQ7
#define OKC_DQ7 0
#endif
#ifndef OKC_DQIMAD
#define OKC_DQIMAD 1
#endif
#ifndef OKC_PRMTSC
#define OKC_PRMTSC 0
#endif
#ifndef OKC_FINPF
#define OKC_FINPF 0   // skinny builds: final item's topk_w / pos before the barrier, ss + ybuf loads batched (Oct 26, bf16)
#endif
#ifndef OKC_XNOLUT
#define OKC_XNOLUT 0
#endif
#ifndef OKC_XNODQ
#define OKC_XNODQ 0
#endif
#ifndef OKC_XNOMMA
#define OKC_XNOMMA 0
#endif
#ifndef OKC_WSNR
#define OKC_WSNR 4  // partial-sum buffers between the compute warps and the helper warp
#endif
#if OKC_WS && !(OKC_TINY && OKC_FAST1 && OKC_USE_TMA && OKC_FATSTATIC)
#error "OKC_WS: tiny TMA build with FAST1 only"
#endif
#ifndef OKC_NOLOAD
#define OKC_NOLOAD 0
#endif
#ifndef OKC_NOCOMPUTE
#define OKC_NOCOMPUTE 0
#endif

namespace okc {

#ifndef OKC_L2H
#define OKC_L2H 1
#endif
#if OKC_L2H
// L2 policies (CUTLASS CacheHintSm90): weights stream through once (evict first); inter and ybuf are re-read later in
// the same call (evict last). Hints only: the math and the memory traffic's results are unchanged.
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}
#else
#define L2H_SUFFIX ""
#define L2H_OPERAND ""
#define L2H_ARG
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) { *a = v; }
__device__ __forceinline__ void st_keep_f32(float* a, float v) { *a = v; }
#endif

constexpr int HD = 4096, ID = 4096;
constexpr int NW = OKC_NW, NT = NW * 32;
constexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 : 0);  // + helper warp (WS) | weights and x producer warps (WGS)  // launched: NT compute threads (+ helper warp | WGS producer warp + epilogue warpgroup)
constexpr int NRB = OKC_WS ? OKC_WSNR : 2;   // cross-warp partial-sum buffers
#if OKC_WS || OKC_WGS
// CTA barrier over the NT compute threads only (the helper warp syncs with them through mbarriers and barrier 2)
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
#else
#define CTA_SYNC() __syncthreads()
#endif
constexpr int NCH = 64 / NW;     // 64-K chunks per warp in a skinny unit (4096 / NW K per warp)
#ifndef OKC_SKT
#define OKC_SKT 8
#endif
#if OKC_SKT > 8 && OKC_EPI4
#error "OKC_EPI4 assumes single-tile skinny jobs"
#endif
constexpr int SK_T = OKC_SKT;   // max tokens of a skinny job (8: 1 n-tile; 16: 2 n-tiles via smem x)
constexpr int RED_W = OKC_SKT > 8 ? 8 : 4;
static_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");
constexpr int FT_T = OKC_FT_T;   // max tokens of a fat job (longer jobs are split into chunks)
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;   // 16-row blocks
constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
constexpr int BFLAG = 1 << 30;  // uslot: a phase-B unit prefetched at the end of phase A
// dynamic tail: the last pool units of a phase's skinny work are claimed at run time (OKC_DYNK per CTA)
__device__ __forceinline__ int dyn_pool(int nS, int G) {
#if OKC_WSDYN
  const int d = max(G, nS >> OKC_WSDYNS);
  return d < nS ? d : nS;
#else
  const int d = G * OKC_DYNK;
  return SKDYN ? (d < nS ? d : nS) : 0;
#endif
}
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(OKC_NSF <= 7 && OKC_NS <= 5, "barrier slots");   // 256-row blocks (fat units)
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr int XP_SK = HD + 8;   // skinny x row pitch (bf16)
constexpr int KS = 256;         // fat: K per x stage (4 chunks)
constexpr int XP_FT = KS + 8;   // fat x row pitch (bf16)
constexpr int NST = 3;          // fat x stages
constexpr float TWO62 = 4.611686018427388e18f;

struct Params {
  const uint4* wA; const uint4* sA; const float* gsA;
  const uint4* wB; const uint4* sB; const float* gsB;
  const uint32_t* lut; const __nv_bfloat16* normw;  // post_norm_w as given (bf16); 1 + w is formed in FP32 here
  const unsigned char* wAf; const unsigned char* wBf;  // fat-order weight copies (36 KB per k-stage)
  const unsigned char* wAu; const unsigned char* wBu;  // unit-contiguous copies (36 KB per 16-row block)
  const unsigned char* wAn; const unsigned char* wBn;  // natural-k fat copies (wgmma path)
  const unsigned char* wAs; const unsigned char* wBs;  // WGS copies: [256-row unit][stage][warpgroup][9 KB]
  __nv_bfloat16* xA; __nv_bfloat16* xB;  // WGS: per job, per stage x / inter in wgmma B layout [stage][n8][k8][8][8]
  int* xready;                           // WGS: per job, rows of xA written
  int* doneAs;                           // WGS: per (job, phase-B stage), phase-A warpgroup epilogues done (8 = ready)
  uint32_t zero;  // always 0 (opaque to the compiler)
  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  int M, lo, nloc;
  int* ctr;        // [8]: 0 ctrA, 1 ctrB, 2 barrier, 3 exit
  int* doneA;      // [JMAX]
  __nv_bfloat16* inter;  // [EMAX, ID]
  float* ybuf;     // [EMAX, HD]
  float* ss;       // [EMAX] copy 0 of the per-token sums of squares (copy 1: ss1); a launch uses copy gen & 1
  float* ss1;      // [EMAX]
  __nv_bfloat16* out;
  unsigned long long* dbg;
};

struct Smem {
  uint32_t lut[256];
#if !OKC_WGS
  float red[NRB][NW][32][RED_W];  // per-unit cross-warp partial sums
#else
  float red[1][1][1][RED_W];      // (the skinny paths that use it are not run in WGS builds)
#endif
#if OKC_WS
  uint64_t wse[8], wsrf[8], wsre[8];  // WS: ring slot released by all compute warps / partials ready / buffer free
  int wsr[4];                          // WS: this CTA's phase A and phase B unit ranges
  int wsd[4];                          // WSDYN: pool bounds [nAs, nA) and [nBs, nB)
  int uid[8];                          // WSDYN: unit of sequence index q at q & 7: (q << 16) | (PB << 15) | v
#endif
#if OKC_WGS
  uint64_t bars[24];  // WGS: 0..3 weights full, 4..7 weights empty, 8..15 x full, 16..23 x empty
  int wglast[4];      // WGS: this warpgroup completed a split unit
  int wcp[JMAX + 1];  // WGS: phase-A cost prefix per job
  int wcpB[JMAX + 1]; // WGS: phase-B cost prefix per job
  int jrow[JMAX + 1]; // WGS: first padded row of each job in xA / xB (rows padded to 8 per job)
  uint32_t wtot;      // WGS: phase-A total cost
  uint32_t wtotB;     // WGS: phase-B total cost
#else
  uint64_t bars[12];  // 0..4 skinny ring (NS <= 5), 5..11 fat ring (NSF <= 7)
#endif
#if OKC_WGS
  int wgr[4];         // WGS: this CTA's phase A and phase B unit ranges
  int wgd[4];         // WGSDYN: pool stage ranges [Ts, T) per phase
  int wseg[16];       // WGSDYN: published pieces (tag << 20 | u << 8 | s0 << 4 | s1 - 1), index k & 15
#endif
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];     // OKC_SPLIT: FAST1 per-expert entry counts (the preissue's job -> expert map)
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
  int njF, njS, unit;
  int gen;          // the grid barrier's generation at launch start (+1 per launch): picks this launch's ss copy
  float* ssp;       // this launch's ss copy
  int uslot[8];    // unit id per skinny ring slot (-1: none; BFLAG | v: phase-B unit prefetched in phase A)
  int dync[JMAX];  // phase A: pool units this CTA processed, per job (credited to doneA at the end of phase A)
  int unit_next, unit_next2;
  signed char eid[EMAX];
  short ent[EMAX];   // sorted entries (token*8+slot) by expert
  short pos[EMAX];   // entry -> pair position, -1 if not local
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
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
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
__device__ __forceinline__ uint32_t dq_hi(uint32_t q) { return (q & 0x80008000u) | ((q & 0x70007000u) >> 6); }

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#define DBG(k) do { if (OKC_DEBUG && threadIdx.x == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ float* ss_cur();  // this launch's ss copy (defined after Smem users)
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

// Dequantize one 32-bit word (8 E2M1 codes) into the 4 bf16x2 A-fragment registers (values e2m1 * 2^-126).
// Prepacked bit layout (see _pack_codes): r0 = q & M, r1 = rotr(q,6) & M, r2 = rotr(q,10) & M,
// r3 = (rotl(q,4) & 0x81808180) | (rotr(q,4) & 0x00400040), M = 0x81C081C0.
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_r(q, q, 6) & M;
  r2 = __funnelshift_r(q, q, 10) & M;
#if OKC_DQ8
  // (mo) DQ8 layout, after lee101/openkernels (Apache-2.0): 7 ALU + 1 IMAD per 8 weights; the masked
  // word's three copies (x 2^2 + 2^7 + 2^12) land on M without carries
  r1 = __funnelshift_l(q, q, 10) & M;
  r2 = __funnelshift_l(q, q, 13) & M;
  r3 = ((q & 0x001B001Bu) * 0x1084u) & M;
  return;
#endif
#if OKC_DQ7
  // DQ7 bit layout (template DQ7 = True): 7 ALU + 2 IMAD.SHL per 8 weights. Register sources partition the word:
  // r0 bits as stored, r1 = word << 4, r2 = rotl 10, r3 = word << 6 (6 bits) | rotl 14 (the two e1 bits)
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  return;
#endif
#if OKC_DQIMAD
  // bits kept by 0x81808180 never wrap, so the left rotate is a plain shift: as a multiply it runs on the FMA pipe
  // (IMAD.SHL) instead of the ALU pipe the rest of the decode saturates
  r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
#else
  r3 = (__funnelshift_l(q, q, 4) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
#endif
}

// dequantize one 16-row x 64-K chunk word set and multiply-accumulate against b regs
__device__ __forceinline__ void chunk_mma(uint4 w, uint32_t sg, uint32_t sg8, const uint32_t* b, float* acc) {
  const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    uint32_t r0, r1, r2, r3;
    dq4(ww[st], r0, r1, r2, r3);
    mma_bf16(acc, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
  }
}

// ---------------------------------------------------------------- routing prologue (every CTA, identical result)
__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#if OKC_RLOAD && OKC_WGS  // (the small builds lose 1-2% with it: their E is at most 256)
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
#else
#pragma unroll 8
  for (int i = tid; i < E; i += NT) {
    int e = __ldg(p.topk_ids + i) - p.lo;
    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
  }
#endif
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
#if OKC_SPLIT
    static_assert(OKC_TINY, "OKC_SPLIT: skinny-only (tiny-style) build");
    const int nfj = 0;
    const int nsj = (tot + SK_T - 1) / SK_T;   // ceil(tot / 8) jobs of <= 8 tokens; a split expert re-streams its weights
#else
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
#endif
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
#if OKC_SPLIT
    for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); }
#else
    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
#endif
    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
    __syncwarp();
#if !OKC_WGS  // (the WGS build has no fat queue)
    // fat queue order: largest n-tile count first (LPT), stable by job index
    int pos = 0;
    for (int key = FT_T / 8; key >= 1; --key) {
      for (int f0 = 0; f0 < nfTot; f0 += 32) {
        const int f = f0 + lane;
        const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;
        const unsigned bal = __ballot_sync(0xffffffffu, m);
        if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;
        pos += __popc(bal);
      }
    }
#endif
  }
  CTA_SYNC();
  early_issue(p, S);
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

// ---------------------------------------------------------------- skinny unit: CTA = 16 rows x full K, warps split K
template <bool PB>
__device__ __forceinline__ void sk_load_w(const Params& p, int e, int rb, int lane, int warp, uint4 (&w)[NCH], uint4& s) {
  const int rbs = PB ? RB_B : RB_A;
  const uint4* wb = (PB ? p.wB : p.wA) + ((size_t)(e * rbs + rb) * NW + warp) * (NCH * 32) + lane;
  const uint4* sb = (PB ? p.sB : p.sA) + ((size_t)(e * rbs + rb) * NW + warp) * 32 + lane;
#pragma unroll
  for (int c = 0; c < NCH; ++c) w[c] = ldg_stream(wb + c * 32);
  s = ldg_stream(sb);
}

// stage x rows of a skinny job into xs [nrows][XP_SK] (rows >= cnt zero-filled)
template <bool PB>
__device__ __forceinline__ void sk_stage_x(const Params& p, const Smem& S, int j, __nv_bfloat16* xs, int nrows) {
  const int tid = threadIdx.x;
  const int cnt = S.jC[j], st = S.jS[j];
  const int tot = nrows * (HD / 8);
#pragma unroll 4
  for (int i = tid; i < tot; i += NT) {
    int r = i >> 9, c = i & 511;
    bool v = r < cnt;
    const __nv_bfloat16* src;
    if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;
    else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;
    cp_async16(xs + r * XP_SK + c * 8, src, v);
  }
  cp_commit();
}

// ---------------------------------------------------------------- epilogues (one 16-row block, tokens 2t,2t+1 of n-tile)
// r[0..1] rows g (gate / out row n0), r[2..3] rows g+8 (up / out row n1), tokens tk0 = 2t, 2t+1 relative to tile
__device__ __forceinline__ float probe_q(float v) {
#if OKC_PROBE
  // sensitivity probe for the precision check: keep only E4M3's 3 mantissa bits (round to nearest even)
  uint32_t b = __float_as_uint(v);
  b += 0x7FFFFu + ((b >> 20) & 1u);
  return __uint_as_float(b & 0xFFF00000u);
#else
  return v;
#endif
}
__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc, const float* r) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    if (tk < ntok) {
      float gt = r[h] * gsc, up = r[2 + h] * gsc;
      float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
      st_keep_bf16(p.inter + ((size_t)(pstart + tk) * ID + col), __float2bfloat16(probe_q(v)));
    }
  }
}
// returns per-token partial sum of squares (2 values) for this lane's two tokens
__device__ __forceinline__ void epi_B(const Params& p, int pstart, int ntok, int tok0, int n0, float gsc, const float* r,
                                      float* sq) {
  const float w0 = 1.f + __bfloat162float(p.normw[n0]), w1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    float v0 = r[h] * gsc * w0, v1 = r[2 + h] * gsc * w1;
    sq[h] = v0 * v0 + v1 * v1;
    if (tk < ntok) {
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0), v0);
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0 + 8), v1);
    }
  }
}
__device__ __forceinline__ void ss_reduce_add(const Params& p, int pstart, int ntok, int tok0, float* sq, int g) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 4);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 8);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 16);
  }
  if (g == 0) {
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (tok0 + h < ntok) atomicAdd(&ss_cur()[pstart + tok0 + h], sq[h]);
  }
}

// ---------------------------------------------------------------- the persistent kernel
// cost of one unit in quarter skinny-units: skinny = 4; fat (128 rows, nt n-tiles) ~ max(8, 5.5 + 2 nt) skinny units
__device__ __forceinline__ int fat_cost(int cnt) {
  int nt = (cnt + 7) >> 3;
  int c = 22 + 8 * nt;
  return c < 32 ? 32 : c;
}

struct UnitIter {
  int j, nj, njF, ubs, rbs, ul, uh;
  long long Jc, lo, hi;
  __device__ int cost(const Smem& S, int jj) const { return jj < njF ? fat_cost(S.jC[jj]) : 4; }
  __device__ int count(int jj) const { return jj < njF ? ubs : rbs; }
  __device__ bool seek(const Smem& S) {
    while (j < nj && Jc < hi) {
      int c = cost(S, j), n = count(j);
      long long a = lo - Jc, b = hi - Jc;
      int l = a <= 0 ? 0 : (int)min((long long)n, (a + c - 1) / c);
      int h = b <= 0 ? 0 : (int)min((long long)n, (b + c - 1) / c);
      if (l < h) { ul = l; uh = h; return true; }
      Jc += (long long)c * n;
      ++j;
    }
    j = nj;
    return false;
  }
  // advance to the unit after (j, u); returns false at the end
  __device__ bool next(const Smem& S, int u, int& jn, int& un) {
    if (u + 1 < uh) { jn = j; un = u + 1; return true; }
    Jc += (long long)cost(S, j) * count(j);
    ++j;
    if (seek(S)) { jn = j; un = ul; return true; }
    return false;
  }
};

// ---------------------------------------------------------------- skinny path: shared-memory weight ring
// A unit = (job <= 16 tokens, 16-row block) x full K = 32 KB codes + 4 KB scales, contiguous in global memory.
// Units of the CTA's range stream through OKC_NS smem slots (TMA bulk copies on sm_90, cp.async elsewhere).
// All 8 warps work on the same unit, each on its own 512-K range, with x for that K range held in registers.
constexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;

// (s5) 5-bit scales (rewrite/s5_patch.py): unit / WGS stage size in global memory (smem slots keep UNIT_BYTES)
constexpr int UNIT_G = OKC_S5 ? UNIT_CODES + 3072 : UNIT_BYTES;
#if OKC_S5
#if !OKC_PRMTSC
#error "OKC_S5: needs the PRMT scale range (codes 0x08..0x7E)"
#endif
#if !(OKC_WGS || (OKC_WS && OKC_NW == 8))
#error "OKC_S5: the WS skinny builds (8 warps) or the WGS build only"
#endif
#if defined(OKC_WSDYN) && defined(OKC_WGSDYN) && defined(OKC_WGSMMAN)
#if OKC_WSDYN || OKC_WGSDYN || OKC_WGSMMAN
#error "OKC_S5: not with the board copy's dynamic / mma.sync variants"
#endif
#endif
// slot k of word w -> bf16x2 (scale_a, scale_b) * 2^64 with the group's addend K: one LOP3 + one IMAD / IMAD.HI
// (the multipliers 2^31 + 1 / 2^26 + 1 give the same high word as 2^31 / 2^26 on the masked word, and stay IMAD.HI)
__device__ __forceinline__ uint32_t s5pair(uint32_t w, int k, uint32_t k16, uint32_t K) {
  uint32_t r;
  if (k == 0) {
    r = (w & 0x001F001Fu) * k16 + K;
  } else {
#if OKC_S5SH
    // shift-and-add (ptxas: LOP3 + LEA.HI / SHF + IADD3 on the ALU pipe; no 64-bit addend pair)
    r = (k == 1 ? (w & 0x03E003E0u) >> 1 : (w & 0x7C007C00u) >> 6) + K;
#elif OKC_S5HI
    // 64-bit addend {K, K}: the low word cannot carry (masked word + K < 2^32), the high word adds K
    unsigned long long r64;
    const unsigned long long kk = ((unsigned long long)K << 32) | K;
    if (k == 1) asm("mad.wide.u32 %0, %1, %2, %3;\n" : "=l"(r64) : "r"(w & 0x03E003E0u), "n"(0x80000001u), "l"(kk));
    else asm("mad.wide.u32 %0, %1, %2, %3;\n" : "=l"(r64) : "r"(w & 0x7C007C00u), "n"(0x04000001u), "l"(kk));
    r = (uint32_t)(r64 >> 32);
#else
    if (k == 1) asm("mad.hi.u32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(w & 0x03E003E0u), "n"(0x80000001u), "r"(K));
    else asm("mad.hi.u32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(w & 0x7C007C00u), "n"(0x04000001u), "r"(K));
#endif
  }
  return r;
}
constexpr uint32_t S5_K0 = 0x5C005C00u + (uint32_t)OKC_S5B0 * 0x00100010u;  // base slot (base - B0) -> K
#endif


__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#if OKC_PRMTSC
// e4m3 scale byte b of `word` -> bf16x2(scale * 2^64) in both halves with one PRMT and one IMAD: (byte << 4) puts the
// e4m3 exponent and mantissa into the bf16 fields, + 184 << 7 rebiases the exponent. Exact for positive normal bytes
// 0x08..0x7E only; prepare() checks every scale byte and uses the LUT build otherwise.
#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)
// same, with the multiplier opaque to ptxas (k16 = 16 + p.zero): an IMAD on the FMA pipe instead of a LEA on the
// ALU pipe, which the FP4 decode saturates
#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)
#endif
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
#else
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.test_wait.parity.shared.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
#endif
}

template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
  const size_t blk = (size_t)S.jE[j] * rbs + rb;
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_G;  // [32 KB codes | 4 KB scales] ((s5) 3 KB)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_G) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_G), "r"(smem_u32(bar)) L2H_ARG : "memory");
#else
  for (int i = threadIdx.x; i < UNIT_G / 16; i += NT)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(slot + i * 16)), "l"(src + i * 16));
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}

template <bool PB>
__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  if (threadIdx.x == 0) ring_issue<PB>(p, S, v, slot, bar);
#else
  ring_issue<PB>(p, S, v, slot, bar);
#endif
}

template <bool PB>
__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp,
                                            uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], st = S.jS[j];
  {
    const int r = g;
    if (r < cnt) {
      const __nv_bfloat16* row;
      if (PB) row = p.inter + (size_t)(st + r) * ID;
      else row = p.x + (size_t)(S.ent[st + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        x[2 * c] = PB ? __ldcg(src + c * 8) : __ldg(src + c * 8);
        x[2 * c + 1] = PB ? __ldcg(src + c * 8 + 1) : __ldg(src + c * 8 + 1);
      }
    } else {
#pragma unroll
      for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);
    }
  }
}

constexpr int X1P = 512 + 8;  // per-warp smem x rows for the 2nd n-tile (tokens 8..15), pitch in bf16
template <bool PB>
__device__ __forceinline__ void load_x1_smem(const Params& p, const Smem& S, int j, int lane, int warp,
                                             __nv_bfloat16* x1s) {
  // warp-private: rows 8..15 of the job, K range [512*warp, +512): 8 rows x 64 uint4
  const int cnt = S.jC[j], st = S.jS[j];
  for (int i = lane; i < 8 * 64; i += 32) {
    const int r = i >> 6, c = i & 63;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (8 + r < cnt) {
      const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + 8 + r) * ID : p.x + (size_t)(S.ent[st + 8 + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * 512) + c;
      v = PB ? __ldcg(src) : __ldg(src);
    }
    *reinterpret_cast<uint4*>(x1s + r * X1P + c * 8) = v;
  }
  __syncwarp();
}

#if SKDYN
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;  // static units [v0, v1); the run-time pool [poolBase, nSall) follows
  const int rsh = PB ? RB_B_LOG : RB_A_LOG;
  const int seq0 = seq;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
  // cross-phase prefill: with no fat jobs, phase A's last ring refills already fetch this CTA's first B units
  int preB = 0;
  const bool cpf = OKC_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  // thread 0 owns the unit source: static units first, then pool units claimed with one atomic in flight
  int snext = v0 + pre, pend = -2, jdmin = 1 << 30, jdmax = -1;
  bool exh = poolBase >= nSall;
  int* pctr = p.ctr + (PB ? 1 : 0);
  auto take = [&]() -> int {
    if (snext < v1) return snext++;
    if (exh) return -1;
    const int cl = pend >= 0 ? pend : atomicAdd(pctr, 1);
    const int v = poolBase + cl;
    if (v >= nSall) { exh = true; pend = -2; return -1; }
    pend = atomicAdd(pctr, 1);  // the next claim; its value is first needed at the next refill
    if (!PB) {
      const int jj = njF + (v >> rsh);
      S.dync[jj] += 1;
      jdmin = min(jdmin, jj); jdmax = max(jdmax, jj);
    }
    return v;
  };
  auto refill = [&](int sl) {
    const int v = take();
    if (v >= 0) { ring_issue<PB>(p, S, v, ring + sl * UNIT_BYTES, bars + sl); S.uslot[sl] = v; }
    else if (cpf && preB < nB) {
      ring_issue<true>(p, S, v0B + preB, ring + sl * UNIT_BYTES, bars + sl);
      S.uslot[sl] = BFLAG | (v0B + preB);
      ++preB;
    } else {
      S.uslot[sl] = -1;
    }
  };
  if (tid == 0)
    for (int i = pre; i < OKC_NS; ++i) {
      const int sl = (seq0 + i) % OKC_NS;
      if (i < nU) { ring_issue<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
  if (nU < OKC_NS) CTA_SYNC();  // pool slots filled by the prologue: their unit ids must be visible
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit's rows one unit ahead
  float nwc0 = 0.f, nwc1 = 0.f;
#if OKC_EPI4
  const int egg = ((tid >> 5) & 1) * 4 + ((tid & 15) >> 2);  // epilogue row group of this thread (4-warp layout)
#else
  const int egg = (tid & 31) >> 2;
#endif
  if (PB && tid < 128) {
    const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % OKC_NS] & ~BFLAG);
    const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);
    nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
  }
  int nproc = 0;
  for (int i = 0;; ++i) {
    int v;
    if (i < nU) {
      v = v0 + i;  // static units: no slot lookup
    } else {
      v = S.uslot[(seq0 + i) % OKC_NS];
      if (v < 0 || (!PB && (v & BFLAG))) break;  // pool exhausted (or phase B's prefetched units follow)
      v &= ~BFLAG;
    }
    const int j = njF + (v >> rsh), rb = v & (rbs - 1);
    float nwn0 = 0.f, nwn1 = 0.f;
    int vn = -1;
    if (PB) vn = i + 1 < nU ? v + 1 : S.uslot[(seq0 + i + 1) % OKC_NS];
    if (PB && tid < 128 && vn >= 0) {
      const int rbq = (vn & ~BFLAG) & (rbs - 1);
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
#if OKC_XPF
    if (!PB) {  // L2 prefetch of the x rows of the job starting OKC_NS units ahead
      const int va = v + OKC_NS;
      if (i + OKC_NS < nU && va / rbs != v / rbs) {
        const int ja = njF + va / rbs;
        const int ga = lane >> 2, ta = lane & 3;
        if (ga < S.jC[ja]) {
          // the warp's 1 KB slice of this token row = 8 lines; lanes t take lines 2t, 2t+1
          const char* row = reinterpret_cast<const char*>(p.x + (size_t)(S.ent[S.jS[ja] + ga] >> 3) * HD + warp * 512) + 256 * ta;
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row));
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row + 128));
        }
      }
    }
#endif
    if (j != curj) {
      curj = j;
      two = (OKC_SKT > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % OKC_NS;
    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
#if !OKC_NOLOAD
    mbar_wait(bars + sl, par);
#else
    if (i < OKC_NS) mbar_wait(bars + sl, par);
#endif
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_NW == 16
    // a warp covers half of an 8-warp K slice: its 4 chunks' scale bytes are 8 of the slice lane's 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#if OKC_NACC == 4
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#endif
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#if !OKC_NOCOMPUTE
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
#if OKC_SKSC2
      // rows g / g+8 of this chunk are adjacent scale bytes: one PRMT + one IMAD build both, the multiplies take the
      // halves (HMUL2 .H0_H0 / .H1_H1)
      const uint32_t sgp = __byte_perm(swd, 0u, (c & 1) ? 0x4342u : 0x4140u) * k16 + 0x5C005C00u;
#define MULG(r) bmul2l((r), sgp)
#define MULG8(r) bmul2h((r), sgp)
#else
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
#if OKC_NACC == 4
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#elif OKC_TWOACC
          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#else
          mma_bf16(acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#endif
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);
          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
        }
      }
    }
#endif
#undef MULG
#undef MULG8
#if OKC_NACC == 4
    if (!two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
#elif OKC_TWOACC
    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
#endif
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#if OKC_SKT > 8
    if (two) *reinterpret_cast<float4*>(rd + 4) = make_float4(acc2[0], acc2[1], acc2[2], acc2[3]);
#endif
    CTA_SYNC();  // slot sl fully consumed; partials visible
    if (tid == 0) {
      if (i + OKC_NS < nU) { ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
#if OKC_BEPI
    {
      // balanced epilogue: every thread reduces 4 of the 8 warp partials of one (output pair, half)
      const int hw = tid >> 5, h = hw >> 2, tt = hw & 3, gg = (tid >> 2) & 7, q = tid & 3;
      const int ln = gg * 4 + tt;
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int ntiles = two ? 2 : 1;
      for (int nt = 0; nt < ntiles; ++nt) {
        const int kk = nt * 4 + h + ((q & 2) ? 2 : 0);
        const int w0 = (q & 1) * 4;
        float v = S.red[i & 1][w0][ln][kk] + S.red[i & 1][w0 + 1][ln][kk] + S.red[i & 1][w0 + 2][ln][kk] +
                  S.red[i & 1][w0 + 3][ln][kk];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        const float s1 = __shfl_xor_sync(0xffffffffu, v, 2);
        const float s0 = v;
        const int tk = nt * 8 + 2 * tt + h;
        if (!PB) {
          if (q == 0 && tk < cnt) {
            const float gsc = p.gsA[ce] * TWO62;
            const float gt = s0 * gsc, up = s1 * gsc;
            st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
          }
        } else {
          const float gsc = p.gsB[ce] * TWO62;
          const int n0 = rb * 16 + gg;
          const float v0f = s0 * gsc * (1.f + __bfloat162float(p.normw[n0])), v1f = s1 * gsc * (1.f + __bfloat162float(p.normw[n0 + 8]));
          float sq = v0f * v0f + v1f * v1f;
          if (q == 0 && tk < cnt) {
            st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
            st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
          }
          sq += __shfl_xor_sync(0xffffffffu, sq, 4);
          sq += __shfl_xor_sync(0xffffffffu, sq, 8);
          sq += __shfl_xor_sync(0xffffffffu, sq, 16);
          if (q == 0 && gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
        }
      }
    }
#elif OKC_EPI4
    // epilogue on 4 warps: each output's 8 warp partials are split over a lane pair (lane, lane ^ 16)
    if (tid < 128) {
      const int half = (tid >> 4) & 1;
      const int o = (tid >> 5) * 16 + (tid & 15);
      const int h = o >> 5, ln = o & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int k = 0; k < NW / 2; ++k) {
        const float* q = &S.red[i & 1][half * (NW / 2) + k][ln][0];
        s0 += q[h];
        s1 += q[2 + h];
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = 2 * tt + h;
      if (!PB) {
        if (half == 0 && tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (half == 0 && tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        if (half == 0 && (tid & 12) == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);  // two warps per token
      }
    }
#else
    if (tid < (two ? 128 : 64)) {
      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) {
        const float* q = &S.red[i & 1][ww][ln][nt * 4];
        s0 += q[h];
        s1 += q[2 + h];
      }
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = nt * 8 + 2 * tt + h;
      if (!PB) {
        if (tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
#endif
    nwc0 = nwn0; nwc1 = nwn1;
    ++nproc;
  }
  seq = seq0 + nproc;
  if (!PB) {
    __threadfence();
    CTA_SYNC();
    if (tid == 0) {
      if (nU > 0) {
        const int jf = njF + (v0 >> rsh), jl = njF + ((v1 - 1) >> rsh);
        for (int jj = jf; jj <= jl; ++jj) {
          const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
          atomicAdd(p.doneA + jj, b - a);
        }
      }
      for (int jj = jdmin; jj <= jdmax; ++jj) {  // pool units
        const int k = S.dync[jj];
        if (k) { atomicAdd(p.doneA + jj, k); S.dync[jj] = 0; }
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
#else
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  if (nU <= 0) return;
  const int seq0 = seq;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
  // cross-phase prefill: with no fat jobs, phase A's last ring refills already fetch this CTA's first B units
  int preB = 0;
  const bool cpf = OKC_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  for (int i = pre; i < OKC_NS; ++i) {
    const int sl = (seq0 + i) % OKC_NS;
    if (i < nU) ring_issue_all<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i - nU < nB) { ring_issue_all<true>(p, S, v0B + (i - nU), ring + sl * UNIT_BYTES, bars + sl); ++preB; }
  }
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit's rows one unit ahead
  float nwc0 = 0.f, nwc1 = 0.f;
#if OKC_EPI4
  const int egg = ((tid >> 5) & 1) * 4 + ((tid & 15) >> 2);  // epilogue row group of this thread (4-warp layout)
#else
  const int egg = (tid & 31) >> 2;
#endif
  if (PB && tid < 128) { const int rbq = v0 % rbs; nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)); }
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    float nwn0 = 0.f, nwn1 = 0.f;
    if (PB && tid < 128 && i + 1 < nU) {
      const int rbq = (v + 1) % rbs;
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
#if OKC_XPF
    if (!PB) {  // L2 prefetch of the x rows of the job starting OKC_NS units ahead
      const int va = v + OKC_NS;
      if (i + OKC_NS < nU && va / rbs != v / rbs) {
        const int ja = njF + va / rbs;
        const int ga = lane >> 2, ta = lane & 3;
        if (ga < S.jC[ja]) {
          // the warp's 1 KB slice of this token row = 8 lines; lanes t take lines 2t, 2t+1
          const char* row = reinterpret_cast<const char*>(p.x + (size_t)(S.ent[S.jS[ja] + ga] >> 3) * HD + warp * 512) + 256 * ta;
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row));
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row + 128));
        }
      }
    }
#endif
    if (j != curj) {
      curj = j;
      two = (OKC_SKT > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % OKC_NS;
    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
#if !OKC_NOLOAD
    mbar_wait(bars + sl, par);
#else
    if (i < OKC_NS) mbar_wait(bars + sl, par);
#endif
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_NW == 16
    // a warp covers half of an 8-warp K slice: its 4 chunks' scale bytes are 8 of the slice lane's 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#if OKC_NACC == 4
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#endif
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#if !OKC_NOCOMPUTE
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
#if OKC_SKSC2
      // rows g / g+8 of this chunk are adjacent scale bytes: one PRMT + one IMAD build both, the multiplies take the
      // halves (HMUL2 .H0_H0 / .H1_H1)
      const uint32_t sgp = __byte_perm(swd, 0u, (c & 1) ? 0x4342u : 0x4140u) * k16 + 0x5C005C00u;
#define MULG(r) bmul2l((r), sgp)
#define MULG8(r) bmul2h((r), sgp)
#else
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
#if OKC_NACC == 4
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#elif OKC_TWOACC
          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#else
          mma_bf16(acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#endif
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);
          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
        }
      }
    }
#endif
#undef MULG
#undef MULG8
#if OKC_NACC == 4
    if (!two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
#elif OKC_TWOACC
    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
#endif
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#if OKC_SKT > 8
    if (two) *reinterpret_cast<float4*>(rd + 4) = make_float4(acc2[0], acc2[1], acc2[2], acc2[3]);
#endif
    CTA_SYNC();  // slot sl fully consumed; partials visible
#if !OKC_NOLOAD
    if (i + OKC_NS < nU) ring_issue_all<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i + OKC_NS - nU < nB) {
      ring_issue_all<true>(p, S, v0B + (i + OKC_NS - nU), ring + sl * UNIT_BYTES, bars + sl);
      ++preB;
    }
#endif
#if OKC_BEPI
    {
      // balanced epilogue: every thread reduces 4 of the 8 warp partials of one (output pair, half)
      const int hw = tid >> 5, h = hw >> 2, tt = hw & 3, gg = (tid >> 2) & 7, q = tid & 3;
      const int ln = gg * 4 + tt;
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int ntiles = two ? 2 : 1;
      for (int nt = 0; nt < ntiles; ++nt) {
        const int kk = nt * 4 + h + ((q & 2) ? 2 : 0);
        const int w0 = (q & 1) * 4;
        float v = S.red[i & 1][w0][ln][kk] + S.red[i & 1][w0 + 1][ln][kk] + S.red[i & 1][w0 + 2][ln][kk] +
                  S.red[i & 1][w0 + 3][ln][kk];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        const float s1 = __shfl_xor_sync(0xffffffffu, v, 2);
        const float s0 = v;
        const int tk = nt * 8 + 2 * tt + h;
        if (!PB) {
          if (q == 0 && tk < cnt) {
            const float gsc = p.gsA[ce] * TWO62;
            const float gt = s0 * gsc, up = s1 * gsc;
            st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
          }
        } else {
          const float gsc = p.gsB[ce] * TWO62;
          const int n0 = rb * 16 + gg;
          const float v0f = s0 * gsc * (1.f + __bfloat162float(p.normw[n0])), v1f = s1 * gsc * (1.f + __bfloat162float(p.normw[n0 + 8]));
          float sq = v0f * v0f + v1f * v1f;
          if (q == 0 && tk < cnt) {
            st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
            st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
          }
          sq += __shfl_xor_sync(0xffffffffu, sq, 4);
          sq += __shfl_xor_sync(0xffffffffu, sq, 8);
          sq += __shfl_xor_sync(0xffffffffu, sq, 16);
          if (q == 0 && gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
        }
      }
    }
#elif OKC_EPI4
    // epilogue on 4 warps: each output's 8 warp partials are split over a lane pair (lane, lane ^ 16)
    if (tid < 128) {
      const int half = (tid >> 4) & 1;
      const int o = (tid >> 5) * 16 + (tid & 15);
      const int h = o >> 5, ln = o & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int k = 0; k < NW / 2; ++k) {
        const float* q = &S.red[i & 1][half * (NW / 2) + k][ln][0];
        s0 += q[h];
        s1 += q[2 + h];
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = 2 * tt + h;
      if (!PB) {
        if (half == 0 && tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (half == 0 && tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        if (half == 0 && (tid & 12) == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);  // two warps per token
      }
    }
#else
    if (tid < (two ? 128 : 64)) {
      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) {
        const float* q = &S.red[i & 1][ww][ln][nt * 4];
        s0 += q[h];
        s1 += q[2 + h];
      }
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = nt * 8 + 2 * tt + h;
      if (!PB) {
        if (tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
#endif
    nwc0 = nwn0; nwc1 = nwn1;
  }
#if OKC_NOLOAD
  seq = seq0 + min(nU, OKC_NS);
#else
  seq = seq0 + nU;
#endif
  if (!PB) {
    __threadfence();
    CTA_SYNC();
    if (tid == 0) {
      const int jf = njF + v0 / rbs, jl = njF + (v1 - 1) / rbs;
      for (int jj = jf; jj <= jl; ++jj) {
        const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
        atomicAdd(p.doneA + jj, b - a);
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
#endif

// ---------------------------------------------------------------- fat unit: CTA = 256 rows (warp = 2 x 16 rows) x full K, <=64 tokens
// ---------------------------------------------------------------- fat unit through the smem ring
// A fat unit is 256 rows x full K for <= 64 tokens. Its weights arrive in 16 k-stages of 36 KB (16 row blocks x
// 4 chunks + their scales, contiguous in the fat-order copy) through slots 0..2 of the ring region; the x tile
// for the stage is staged by cp.async into two buffers that live in slots 3..4.
#ifndef OKC_NSF
#define OKC_NSF 3
#endif
constexpr int NSF = OKC_NSF;
template <bool PB>
__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {
  const int nub = PB ? UB_B : UB_A;
  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
  }
#else
  for (int i = threadIdx.x; i < UNIT_BYTES / 16; i += NT)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(slot + i * 16)), "l"(src + i * 16));
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}

// ---------------------------------------------------------------- fat units: one continuous stream per CTA
// Units come from a dynamic queue; the next unit is claimed when the current one starts, so the ring keeps
// streaming across unit boundaries (the refills of the last k-stages already fetch the next unit's weights).
// ---------------------------------------------------------------- wgmma (sm90a): A from registers, B (x) from smem
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {  // K-major, 128 B swizzle, 8-row groups 1 KB apart
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_pin(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("" : "+r"(a), "+r"(b), "+r"(c), "+r"(d));
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
template <int NTT> struct WG;
template <> struct WG<1> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<2> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<3> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<4> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<5> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<6> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<7> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<8> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};

// one 36 KB k-stage of a fat unit with wgmma: A = dequantized weights (natural k order) from registers, B = x tile from
// shared memory in the K-major no-swizzle core-matrix layout [n8][k8][8 rows][16 B] (LBO 128 B along K, SBO 4 KB along N)
template <int NTT>
__device__ __forceinline__ void fat_compute_wg(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                               int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4], uint32_t zero) {
  // x stage: [kb 4][64 rows][128 B], 128 B swizzle (chunk c of row n at c ^ (n & 7)); k-step st of chunk cc reads
  // k block cc at byte offset 32 st
  const int g = lane >> 2;
  const uint32_t xb = smem_u32(xs);
  uint32_t A[2][8][4];  // [chunk parity][k-step x rb][fragment]; a set stays untouched until its group retired
  uint32_t keep = 0;    // folds every fragment after its group retired, so ptxas keeps the registers live (no reuse)
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const int sb = cc & 1;
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
    const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp * 4 + cc) * 8 + g) * 8);
    const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (((warp + 8) * 4 + cc) * 8 + g) * 8);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
#if OKC_WGALU
      // e4m3 -> bf16 without the LUT: bf16 bits (b << 4) hold value * 2^-120 (subnormal codes included), two exact
      // multiplies by 2^92 give value * 2^64 like the LUT; rows g | g+8 travel as one bf16x2
      const uint32_t K92 = 0x6D806D80u;  // bf16x2(2^92, 2^92)
      const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
#if OKC_FTSC2
#define FMG0(r) bmul2l((r), p0)
#define FMG80(r) bmul2h((r), p0)
#define FMG1(r) bmul2l((r), p1)
#define FMG81(r) bmul2h((r), p1)
#else
      const uint32_t sg0 = __byte_perm(p0, p0, 0x1010u), sg80 = __byte_perm(p0, p0, 0x3232u);
      const uint32_t sg1 = __byte_perm(p1, p1, 0x1010u), sg81 = __byte_perm(p1, p1, 0x3232u);
#define FMG0(r) bmul2((r), sg0)
#define FMG80(r) bmul2((r), sg80)
#define FMG1(r) bmul2((r), sg1)
#define FMG81(r) bmul2((r), sg81)
#endif
#else
      const uint32_t sg0 = S.lut[(sc0.x >> (8 * st)) & 0xff], sg80 = S.lut[(sc0.y >> (8 * st)) & 0xff];
      const uint32_t sg1 = S.lut[(sc1.x >> (8 * st)) & 0xff], sg81 = S.lut[(sc1.y >> (8 * st)) & 0xff];
#define FMG0(r) bmul2((r), sg0)
#define FMG80(r) bmul2((r), sg80)
#define FMG1(r) bmul2((r), sg1)
#define FMG81(r) bmul2((r), sg81)
#endif
      uint32_t r0, r1, r2, r3, q0, q1, q2, q3;
      dq4((&w0.x)[st], r0, r1, r2, r3);
      dq4((&w1.x)[st], q0, q1, q2, q3);
      A[sb][2 * st][0] = FMG0(r0); A[sb][2 * st][1] = FMG80(r1);
      A[sb][2 * st][2] = FMG0(r2); A[sb][2 * st][3] = FMG80(r3);
      A[sb][2 * st + 1][0] = FMG1(q0); A[sb][2 * st + 1][1] = FMG81(q1);
      A[sb][2 * st + 1][2] = FMG1(q2); A[sb][2 * st + 1][3] = FMG81(q3);
#undef FMG0
#undef FMG80
#undef FMG1
#undef FMG81
    }
    wg_fence();
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint64_t dk = wg_desc_sw128(xb + cc * 8192 + st * 32);
      WG<NTT>::mma(acc0, A[sb][2 * st][0], A[sb][2 * st][1], A[sb][2 * st][2], A[sb][2 * st][3], dk);
      WG<NTT>::mma(acc1, A[sb][2 * st + 1][0], A[sb][2 * st + 1][1], A[sb][2 * st + 1][2], A[sb][2 * st + 1][3], dk);
    }
    wg_commit();
    if (cc >= 1) {
      wg_wait<1>();  // the previous chunk's group retired: its register set may be rewritten
#pragma unroll
      for (int k = 0; k < 8; ++k) keep ^= A[sb ^ 1][k][0] ^ A[sb ^ 1][k][1] ^ A[sb ^ 1][k][2] ^ A[sb ^ 1][k][3];
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int k = 0; k < 8; ++k) keep ^= A[1][k][0] ^ A[1][k][1] ^ A[1][k][2] ^ A[1][k][3];
  acc0[0][0] += __uint_as_float(keep & zero);  // adds +0.0f
}

// one 36 KB k-stage of a fat unit: 2 row blocks per warp x NTT token tiles (exact tile count, no predicated MMAs)
template <int NTT>
__device__ __forceinline__ void fat_compute(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                            int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4]) {
  const int g = lane >> 2, t = lane & 3;
  const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * 32 + lane) * 8);
#if OKC_NW == 8
  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);
#endif
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
#if OKC_NW == 8
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
#endif
#if OKC_PRMTSC
    const uint32_t sg0 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2), sg80 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1);
#if OKC_NW == 8
    const uint32_t sg1 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2), sg81 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2 + 1);
#endif
#else
    const int sh = (cc & 1) * 16;
    const uint32_t sw0 = (cc < 2 ? sc0.x : sc0.y) >> sh;
#if OKC_NW == 8
    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;
#endif
    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];
#if OKC_NW == 8
    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];
#endif
#endif
    const __nv_bfloat16* xr = xs + g * XP_FT + cc * 64 + 16 * t;
#pragma unroll
    for (int sp = 0; sp < 2; ++sp) {
      uint32_t a0[2][4], a1[2][4];
      (void)a1;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s2 = 2 * sp + h;
        uint32_t r0, r1, r2, r3;
        dq4((&w0.x)[s2], r0, r1, r2, r3);
        a0[h][0] = bmul2(r0, sg0); a0[h][1] = bmul2(r1, sg80); a0[h][2] = bmul2(r2, sg0); a0[h][3] = bmul2(r3, sg80);
#if OKC_NW == 8
        dq4((&w1.x)[s2], r0, r1, r2, r3);
        a1[h][0] = bmul2(r0, sg1); a1[h][1] = bmul2(r1, sg81); a1[h][2] = bmul2(r2, sg1); a1[h][3] = bmul2(r3, sg81);
#endif
      }
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);
        mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);
#if OKC_NW == 8
        mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);
#endif
        mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);
#if OKC_NW == 8
        mma_bf16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);
#endif
      }
    }
  }
}

template <bool PB, bool BIG>
__device__ __forceinline__ void fat_stream(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int g = lane >> 2, t = lane & 3;
  int* ctr = p.ctr + (PB ? 1 : 0);
  unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
  uint64_t* fb = S.bars + 5;
  __nv_bfloat16* xs0 = reinterpret_cast<__nv_bfloat16*>(ring + NSF * UNIT_BYTES);
  constexpr int NKS = HD / KS;  // 16
#if OKC_FATSTATIC
  int u = blockIdx.x;
  (void)ctr;
#else
  if (tid == 0) S.unit = atomicAdd(ctr, 1);
  CTA_SYNC();
  int u = S.unit;
  CTA_SYNC();
#endif
  if (u >= nF) return;
  constexpr int UBS = PB ? UB_B : UB_A;  // == ubs, as a constant (shift instead of a divide)
  (void)ubs;
  auto job_of = [&](int uu, int& j, int& ub) { const int jq = uu / UBS; ub = uu - jq * UBS; j = S.forder[jq]; };
  auto wait_A = [&](int j) {  // phase B: inter rows of job j complete
    if (PB) {
      if (tid == 0) { while (ld_acquire(p.doneA + j) < UB_A) __nanosleep(64); }
      CTA_SYNC();
    }
  };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  auto is_nat = [&](int j) { return BIG && OKC_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= OKC_WGMIN; };
#else
  auto is_nat = [&](int j) { (void)j; return false; };  // wgmma needs sm90a
#endif
  auto stage_x = [&](int j, int ks, int xsl) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int ntl = (cnt + 7) >> 3;
    const int nrow = ntl * 8;
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
    const int per = nrow * (KS / 8);
    if (is_nat(j)) {
      // 128 B swizzled K-major layout [kb 4][64 rows][128 B]: a warp copies one 512 B row (conflict-free)
      unsigned char* xsb = reinterpret_cast<unsigned char*>(xs);
      for (int i = tid; i < per; i += NT) {
        const int r = i >> 5, ch = i & 31;
        const bool v = r < cnt;
        const __nv_bfloat16* src;
        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + ch * 8;
        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + ch * 8;
        cp_async16(reinterpret_cast<__nv_bfloat16*>(xsb + (ch >> 3) * 8192 + r * 128 + (((ch & 7) ^ (r & 7)) << 4)), src, v);
      }
    } else {
      for (int i = tid; i < per; i += NT) {
        int r = i / (KS / 8), c = i - r * (KS / 8);
        bool v = r < cnt;
        const __nv_bfloat16* src;
        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + c * 8;
        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + c * 8;
        cp_async16(xs + r * XP_FT + c * 8, src, v);
      }
    }
    cp_commit();
  };
  // BIG kernel: per-thread x staging addresses computed once per unit (a stage only adds its k offset)
  const __nv_bfloat16* xsrc[8];
  uint32_t xdst[8];
  uint32_t xval = 0;
  int xn = 0;
  auto prep_x = [&](int j) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int per = ((cnt + 7) >> 3) * 8 * (KS / 8);
    xval = 0;
    xn = per > tid ? min(8, (per - tid + NT - 1) / NT) : 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = tid + k * NT;
      const int r = i >> 5, c = i & 31;
      const bool v = i < per && r < cnt;
      if (PB) xsrc[k] = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;
      else xsrc[k] = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;
      xdst[k] = r * XP_FT + c * 8;
      if (v) xval |= 1u << k;
    }
  };
  auto stage_xp = [&](int ks, int xsl) {
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (k < xn) cp_async16(xs + xdst[k], xsrc[k] + ks * KS, (xval >> k) & 1u);
    cp_commit();
  };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
  int f = S.fseq;  // ring position of the current unit's k-stage 0
  int xq = 0;      // x stage parity counter
  int j, ub;
  job_of(u, j, ub);
#pragma unroll
  for (int k = 0; k < NSF; ++k) fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF, is_nat(j));
  wait_A(j);
  if (OKC_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);
  while (true) {
#if OKC_FATSTATIC
    const int un = u + gridDim.x;
#else
    if (tid == 0) S.unit_next = atomicAdd(ctr, 1);
    CTA_SYNC();
    const int un = S.unit_next;
#endif
    int jn = 0, ubn = 0;
    if (un < nF) job_of(un, jn, ubn);
    const int e = S.jE[j], cnt = S.jC[j], st = S.jS[j];
    const int ntile = (cnt + 7) >> 3;
    const int ntc = ntile;  // exact token-tile count (rows past cnt are zero-filled)
    const bool nat = is_nat(j);
    const int rb0 = ub * 16 + warp, rb1 = rb0 + 8;
    float acc0[FT_T / 8][4], acc1[FT_T / 8][4];
#pragma unroll
    for (int i = 0; i < FT_T / 8; ++i)
#pragma unroll
      for (int k = 0; k < 4; ++k) { acc0[i][k] = 0.f; acc1[i][k] = 0.f; }
    for (int ks = 0; ks < NKS; ++ks) {
      if (OKC_XPRE) {
        if (ks + 1 < NKS) stage_xp(ks + 1, (xq + 1) & 1);
        else if (un < nF) { wait_A(jn); prep_x(jn); stage_xp(0, (xq + 1) & 1); }
        else cp_commit();
      } else {
        if (ks + 1 < NKS) stage_x(j, ks + 1, (xq + 1) & 1);
        else if (un < nF) { wait_A(jn); stage_x(jn, 0, (xq + 1) & 1); }
        else cp_commit();
      }
      cp_wait<1>();
      const int q = f + ks, sl = q % NSF;
      mbar_wait(fb + sl, (uint32_t)((q / NSF) & 1));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if (nat) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // cp.async x writes -> wgmma reads
#endif
      CTA_SYNC();  // x stage visible to every warp
      const unsigned char* slot = ring + sl * UNIT_BYTES;
      const __nv_bfloat16* xs = xs0 + (xq & 1) * (FT_T * XP_FT);
      if (nat) {
        switch (ntc) {
          case 1: fat_compute_wg<1>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 2: fat_compute_wg<2>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 3: fat_compute_wg<3>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 4: fat_compute_wg<4>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 5: fat_compute_wg<5>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 6: fat_compute_wg<6>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 7: fat_compute_wg<7>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          default: fat_compute_wg<8>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
        }
      } else {
        switch (ntc) {
          case 1: fat_compute<1>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 2: fat_compute<2>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 3: fat_compute<3>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 4: fat_compute<4>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 5: fat_compute<5>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 6: fat_compute<6>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 7: fat_compute<7>(S, slot, xs, warp, lane, acc0, acc1); break;
          default: fat_compute<8>(S, slot, xs, warp, lane, acc0, acc1); break;
        }
      }
      CTA_SYNC();  // slot sl and the x stage consumed
      ++xq;
      // refill: the stage NSF ahead, in this unit or the next one
      const int kn = ks + NSF;
      if (kn < NKS) fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl, nat);
      else if (un < nF) fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl, is_nat(jn));
    }
    // epilogue of unit u (registers -> global)
    const float gsc = (PB ? p.gsB[e] : p.gsA[e]) * TWO62;
    if (!PB) {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);
#if OKC_NW == 8
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);
#endif
        }
      __threadfence();
      CTA_SYNC();
      if (tid == 0) atomicAdd(p.doneA + j, 1);
    } else {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          float sq0[2], sq1[2];
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq0);
#if OKC_NW == 8
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq1);
          sq0[0] += sq1[0]; sq0[1] += sq1[1];
#else
          (void)sq1;
#endif
          ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g);
        }
    }
    f += NKS;
    if (un >= nF) break;
    u = un; j = jn; ub = ubn;
  }
  cp_wait<0>();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
  if (tid == 0) S.fseq = f;
  CTA_SYNC();
}

template <bool PB>
__device__ __noinline__ void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  fat_stream<PB, false>(p, S, xbuf, nF, ubs);
}



// issue the phase-A skinny ring prologue as soon as the job table exists (before the positions pass)
__device__ void early_issue(const Params& p, Smem& S) {
#if FAST1_ON || OKC_WGS
  return;  // the first units were issued at kernel start (FAST1), or the WGS producer warp owns the ring
#endif
  if (OKC_FATSTATIC && S.njF > 0) {  // fat units run first and own the ring region
    if (threadIdx.x == 0) S.preissued = 0;
    return;
  }
  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);  // static part (the pool tail is claimed at run time)
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  // only the first unit, issued by the last warp so warp 0 (routing) is not held up; the ring prologue in
  // skinny_ring issues the rest after routing, so every CTA's first unit is served ahead of the second ones
  const int n = min(OKC_EARLYN, v1 - v0);
  if (threadIdx.x == NT - 32) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
    S.preissued = n > 0 ? n : 0;
  }
#else
  const int n = min(OKC_NS, v1 - v0);
  for (int i = 0; i < n; ++i) ring_issue_all<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i);
  if (threadIdx.x == 0) S.preissued = n > 0 ? n : 0;
#endif
}

// skinny share [v0, v1) of CTA c when nF fat units go round robin first: every CTA ends at the same modeled cost
#if OKC_WS
// ---------------------------------------------------------------- warp-specialized skinny ring (tiny build)
// The NW compute warps only wait for data, compute, release the slot and hand their partial sums over; the helper
// warp (threads NT..NT+31) issues every TMA copy as soon as all compute warps released a slot and runs every unit's
// epilogue, so no CTA-wide barrier sits in the per-unit loop.
#ifndef OKC_WSBL
#define OKC_WSBL 0
#endif
#ifndef OKC_WSBLK
#define OKC_WSBLK 1
#endif
// the last WSBLK units keep their partial buffers until the compute warps' own epilogues: WSBLK > WSNR deadlocks the
// partial ring (tuner, Oct 26: every WSNR=2 / WSBLK=3 config hung)
static_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");
#ifndef OKC_WSB
#define OKC_WSB 0
#endif
#ifndef OKC_WSRF
#define OKC_WSRF 0
#endif
#ifndef OKC_WSER
#define OKC_WSER 0  // WSB: release the ring slot as soon as every warp holds the unit's codes and scales in registers
                    // (warp 0 refills it before the compute), so OKC_NS units stream while a unit is computed, not NS-1
#endif
static_assert(!OKC_WSER || OKC_WSB, "OKC_WSER needs the WSB loop");
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  const int seq0 = seq;
  uint4 x0[2 * NCH];
  int curj = -1;
#if OKC_WSB && OKC_WSBL
  float lgs = 0.f;                             // the last phase-B unit's epilogue constants (warp 0)
  uint32_t lnw0 = 0u, lnw1 = 0u;                // (norm weights as raw bf16 bits)
#endif
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs;
#if OKC_WSB && OKC_WSBL == 2
    if (PB && warp < OKC_WSBLK && i == nU - 1 - warp) {
      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);
      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
    }
#endif
    if (j != curj) {
      curj = j;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
    }
    const int q = seq0 + i;
    const int sl = q % OKC_NS;
#if OKC_NOLOAD
    if (q < OKC_NS)
#endif
    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_S5
    // (s5) this lane's 8 pairs + base: words 0 / 1 at [warp][lane][2], word 2 at [warp][lane] (384 B per warp)
    const uint2 s5a = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + warp * 384 + lane * 8);
    const uint32_t s5c = *reinterpret_cast<const uint32_t*>(slot + UNIT_CODES + warp * 384 + 256 + lane * 4);
    const uint32_t s5K = s5pair(s5c, 2, k16, S5_K0);
#elif OKC_NW == 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#if OKC_NACC == 4
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#endif
#if OKC_WSER
    // the unit's codes into registers first, then the slot is released (mbarrier arrive: release semantics order the
    // loads before it) and warp 0 refills it with unit q + NS while every warp computes
    uint4 wq[NCH];
#pragma unroll
    for (int c = 0; c < NCH; ++c) wq[c] = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wse + sl);
    if (warp == 0 && lane == 0) {
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + OKC_NS < N) {
        mbar_wait(S.wse + sl, (uint32_t)((q / OKC_NS) & 1));  // every warp holds its codes and scales
        ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
      }
    }
#endif
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
#if OKC_WSER
      const uint4 w = wq[c];
#else
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#endif
#if OKC_S5
      // (s5) rows g / g+8 of chunk c in one bf16x2 (pair slot c), halves broadcast by the multiplies
      const uint32_t sgp = s5pair(c < 3 ? s5a.x : c < 6 ? s5a.y : s5c, c % 3, k16, s5K);
#define S5MG(r) bmul2l((r), sgp)
#define S5MG8(r) bmul2h((r), sgp)
#elif OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
#if OKC_XNOLUT
      const uint32_t sg = 0x3F803F80u ^ (sw & 1), sg8 = 0x3F803F80u ^ (sw & 2);
#else
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#endif
#endif
#if !OKC_S5
#define S5MG(r) bmul2((r), sg)
#define S5MG8(r) bmul2((r), sg8)
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        uint32_t r0, r1, r2, r3;
#if OKC_XNODQ
        r0 = ww[st]; r1 = ww[st] >> 1; r2 = ww[st] >> 2; r3 = ww[st] >> 3;
#else
        dq4(ww[st], r0, r1, r2, r3);
#endif
#if OKC_XNOMMA
        float* aa = (st & 1) ? acc2 : acc;
        aa[0] += __uint_as_float(S5MG(r0) ^ b[2 * st]); aa[1] += __uint_as_float(S5MG8(r1) ^ b[2 * st + 1]);
        aa[2] += __uint_as_float(S5MG(r2)); aa[3] += __uint_as_float(S5MG8(r3));
#elif OKC_NACC == 4
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, S5MG(r0), S5MG8(r1), S5MG(r2), S5MG8(r3), b[2 * st], b[2 * st + 1]);
#else
        mma_bf16((st & 1) ? acc2 : acc, S5MG(r0), S5MG8(r1), S5MG(r2), S5MG8(r3), b[2 * st], b[2 * st + 1]);
#endif
      }
    }
#undef S5MG
#undef S5MG8
#if OKC_NACC == 4 && !OKC_XNOMMA
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
#else
    acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3];
#endif
#if OKC_WSB
    // WSB: the compute warps keep the base loop's CTA barrier per unit (slot consumed + partials visible), thread 0
    // refills the slot (unless OKC_WSER refilled it before the compute) and hands the partial buffer to the helper
    // warp, which runs every epilogue off this loop
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer's previous unit
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();
    if (tid == 0) {
#if !OKC_WSER
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
#endif
      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);   // WSBL: the last units stay with warps 0..K-1
    }
#else
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wse + sl);  // this warp is done reading the slot
#if OKC_WSRF
    if (warp == 0 && lane == 0) {  // refill this slot as soon as every compute warp released it (not the helper)
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + OKC_NS < N) { mbar_wait(S.wse + sl, (uint32_t)((q / OKC_NS) & 1)); ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring); }
    }
#endif
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer's previous unit
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsrf + bb);
#endif
  }
#if OKC_WSB && OKC_WSBL
  if (PB && warp < OKC_WSBLK && warp < nU) {  // the CTA's last units: epilogues here, not behind the helper's queue
    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
    const int v = v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
    const int gg = lane >> 2, tt = lane & 3;
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    const int n0 = rb * 16 + gg;
#if OKC_WSBL == 2
    const float gsc = lgs * TWO62;
    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);
#else
    (void)lgs; (void)lnw0; (void)lnw1;
    const float gsc = p.gsB[ce] * TWO62;
    const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#endif
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = 2 * tt + h;
      const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
      float sq = v0f * v0f + v1f * v1f;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
      }
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 8);
      sq += __shfl_xor_sync(0xffffffffu, sq, 16);
      if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
    }
  }
#endif
  seq = seq0 + nU;
}

__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {
  const int sl = q % OKC_NS;
  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);
  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
}

__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = threadIdx.x & 31;
  WS_JOIN();  // routing tables and this CTA's ranges are ready
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0);
  const int njF = S.njF;
  if (lane == 0)
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;
  for (int q = 0; q < Nh; ++q) {
#if !OKC_NOLOAD
    if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {  // unit q + NS goes into unit q's slot once every compute warp released it
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);
    }
#endif
    const bool PB = q >= nA;
    const int v = PB ? b0 + (q - nA) : a0 + q;
    const int rbs = PB ? RB_B : RB_A;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    const int bb = q % NRB;
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsre + bb);  // buffer free again
    // sm: (row gg, token 2tt), (row gg, token 2tt+1), (row gg+8, token 2tt), (row gg+8, token 2tt+1)
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    if (!PB) {
      const float gsc = p.gsA[ce] * TWO62;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        if (tk < cnt) {
          const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      }
      if (q == nA - 1) {  // this CTA's phase A is done: credit its units to the jobs' counters
        __threadfence();
        __syncwarp();
        if (lane == 0) {
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
            atomicAdd(p.doneA + jj, b - a);
          }
        }
      }
    } else {
      const float gsc = p.gsB[ce] * TWO62;
      const int n0 = rb * 16 + gg;
      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
  }
  __threadfence();
  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier
}
#endif

#if OKC_WSDYN
// ---------------------------------------------------------------- WSDYN: dynamic unit claiming on the WS ring
// A CTA's unit sequence q = 0, 1, ... is: its static phase-A slice [wsr[0], wsr[1]), then phase-A pool units claimed
// from p.ctr[0] (pool = [wsd[0], wsd[1])), then its static phase-B slice, then phase-B pool units (p.ctr[1]). The
// helper warp's lane 0 owns the sequence: it claims (one atomic kept in flight), publishes S.uid[q & 7] and issues the
// TMA into slot q % NS as soon as every compute warp holds unit q's codes (S.wse). The compute warps follow S.uid and
// never issue. Phase-A credits to doneA[j] come from the helper (per-job counts in S.dync) once its last phase-A
// epilogue is done. The last sequence entry is WSD_END.
static_assert(!OKC_WSDYN || (OKC_WS && OKC_WSB && OKC_NW == 8 && OKC_SKT == 8 && OKC_FAST1 > 0 && OKC_TINY), "OKC_WSDYN: WSB tiny build");
constexpr int WSD_END = 0x7FFF;
__device__ __forceinline__ int wsd_uid_read(const Smem& S, int q) {
  const volatile int* u = &S.uid[q & 7];
  int x;
  while (((x = *u) >> 16) != q) __nanosleep(20);
  return x & 0xFFFF;
}
__device__ __forceinline__ void wsd_publish(Smem& S, int q, int pb, int v) {
  *reinterpret_cast<volatile int*>(&S.uid[q & 7]) = (q << 16) | (pb << 15) | v;
}
#ifndef OKC_WSDYNC
#define OKC_WSDYNC 1  // pool units per claim
#endif
#ifndef OKC_WSDYNLATE
#define OKC_WSDYNLATE 0  // dev: release the ring slot after the compute (as the static WSB loop) instead of after the loads
#endif
struct WsdSrc {       // the helper lane's claim state
  int ph;             // 0 static A, 1 pool A, 2 static B, 3 pool B, 4 done
  int vnext, vend;    // static cursor (also the current claimed chunk in the pool phases)
  int pend;           // pool claim in flight (-1: none)
  __device__ __forceinline__ bool next(const Params& p, const Smem& S, int& pb, int& v) {
    for (;;) {
      if (ph == 0 || ph == 2) {
        if (vnext < vend) { pb = ph >> 1; v = vnext++; return true; }
        ++ph;
        pend = -1;
        vnext = vend = 0;
      } else if (ph == 1 || ph == 3) {
        if (vnext < vend) { pb = ph >> 1; v = vnext++; return true; }  // rest of the claimed chunk
        const int base = S.wsd[ph == 1 ? 0 : 2], end = S.wsd[ph == 1 ? 1 : 3];
        if (base < end) {
          int* ctr = p.ctr + (ph >> 1);
          const int cl = pend >= 0 ? pend : atomicAdd(ctr, 1);
          pend = atomicAdd(ctr, 1);  // the next claim: its value is first needed one chunk later
          const int a = base + cl * OKC_WSDYNC;
          if (a < end) { pb = ph >> 1; v = a; vnext = a + 1; vend = min(end, a + OKC_WSDYNC); return true; }
        }
        ++ph;
        if (ph == 2) { vnext = S.wsr[2]; vend = S.wsr[3]; }
      } else {
        return false;
      }
    }
  }
};
__device__ __forceinline__ void wsd_issue(const Params& p, Smem& S, int q, int pb, int v, unsigned char* ring) {
  const int sl = q % OKC_NS;
  wsd_publish(S, q, pb, v);
  if (pb) ring_issue<true>(p, S, v, ring + sl * UNIT_BYTES, S.bars + sl);
  else ring_issue<false>(p, S, v, ring + sl * UNIT_BYTES, S.bars + sl);
}
// compute warps: follow the published sequence; per unit: x for the job (registers), wait the slot, codes to registers,
// release the slot, 32 MMAs, partials to the helper
__device__ void skinny_ring_wsd(const Params& p, Smem& S, unsigned char* ring) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)
  (void)k16;
  const int njF = S.njF;
  uint4 x0[2 * NCH];
  int curj = -1;
  bool curpb = false;
  for (int q = 0;; ++q) {
    const int u = wsd_uid_read(S, q);
    if ((u & 0x7FFF) == WSD_END) break;
    const bool PB = (u >> 15) & 1;
    const int v = u & 0x7FFF;
    const int j = njF + (PB ? (v >> RB_B_LOG) : (v >> RB_A_LOG));
    if (j != curj || PB != curpb) {
      curj = j; curpb = PB;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
        load_x_regs<true>(p, S, j, lane, warp, x0);
      } else {
        load_x_regs<false>(p, S, j, lane, warp, x0);
      }
    }
    const int sl = q % OKC_NS;
    mbar_wait(S.bars + sl, (uint32_t)((q / OKC_NS) & 1));
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
    uint4 wq[NCH];
#pragma unroll
    for (int c = 0; c < NCH; ++c) wq[c] = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if !OKC_WSDYNLATE
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wse + sl);  // codes and scales in registers: the helper may refill the slot
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#if OKC_NACC == 4
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#endif
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = wq[c];
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        uint32_t r0, r1, r2, r3;
        dq4(ww[st], r0, r1, r2, r3);
#if OKC_NACC == 4
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
#else
        mma_bf16((st & 1) ? acc2 : acc, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
#endif
      }
    }
#if OKC_NACC == 4
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
#else
    acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3];
#endif
#if OKC_WSDYNLATE
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wse + sl);  // this warp is done with the slot
#endif
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer's previous unit
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();  // partials visible
    if (tid == 0) mbar_arrive1(S.wsrf + bb);
  }
}
// helper warp: claims and issues the sequence (lane 0), runs every epilogue, credits doneA
__device__ void ws_helper_d(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = threadIdx.x & 31;
  WS_JOIN();  // routing tables, ranges and pool bounds are ready
  const int njF = S.njF;
  WsdSrc src{0, S.wsr[0] + S.preissued, S.wsr[1], -1};
  bool ended = false;
  if (lane == 0) {
    for (int q = S.preissued; q < OKC_NS && !ended; ++q) {
      int pb, v;
      if (src.next(p, S, pb, v)) wsd_issue(p, S, q, pb, v, ring);
      else { wsd_publish(S, q, 0, WSD_END); ended = true; }
    }
  }
  const int gg = lane >> 2, tt = lane & 3;
  bool credited = false;
  auto credit = [&]() {  // this CTA's phase-A units, per job, into doneA (after its epilogue stores)
    __threadfence();
    __syncwarp();
    for (int jj = lane; jj < S.njS; jj += 32) {
      const int k = S.dync[njF + jj];
      if (k) atomicAdd(p.doneA + njF + jj, k);
    }
    credited = true;
  };
  for (int q = 0;; ++q) {
    const int u = wsd_uid_read(S, q);
    if ((u & 0x7FFF) == WSD_END) break;
    const bool PB = (u >> 15) & 1;
    const int v = u & 0x7FFF;
    if (lane == 0 && !ended) {  // unit q + NS into unit q's slot once every compute warp holds unit q's codes
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      int pb, v2;
      if (src.next(p, S, pb, v2)) wsd_issue(p, S, q + OKC_NS, pb, v2, ring);
      else { wsd_publish(S, q + OKC_NS, 0, WSD_END); ended = true; }
    }
    const int rbs = PB ? RB_B : RB_A;
    const int j = njF + (PB ? (v >> RB_B_LOG) : (v >> RB_A_LOG)), rb = v & (rbs - 1);
    const int bb = q % NRB;
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsre + bb);  // buffer free again
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    if (!PB) {
      const float gsc = p.gsA[ce] * TWO62;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        if (tk < cnt) {
          const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      }
      if (lane == 0) S.dync[j] += 1;
      if (!credited) {  // last phase-A unit of this CTA (the next entry is phase B or the end): credit now, before
        const int un = wsd_uid_read(S, q + 1);  // the compute warps block on doneA for the first phase-B unit
        if ((un & 0x7FFF) == WSD_END || ((un >> 15) & 1)) credit();
      }
    } else {
      const float gsc = p.gsB[ce] * TWO62;
      const int n0 = rb * 16 + gg;
      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
  }
  if (!credited) credit();
  __threadfence();
  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier
}
#endif

template <bool BIG, bool PB>
__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {
  const float rG = __fdividef(1.f, (float)G);
  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;
  auto fcost = [](long long k) -> long long {
    // phase-specific cost of one fat unit in skinny-unit equivalents (phase B's skinny units are slower, so its ratio is lower)
    const int fc = BIG ? (PB ? OKC_FCOSTBB : OKC_FCOSTB) : (PB ? OKC_FCOSTSB : OKC_FCOST);
    return k > 0 ? (long long)fc * k : 0;
  };
  const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);  // total cost = G x level
  long long wA = T - (long long)G * fcost(q + 1); if (wA < 0) wA = 0;
  long long wB = T - (long long)G * fcost(q); if (wB < 0) wB = 0;
  auto W = [&](int cc) -> long long { return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB; };
  const long long WG = W(G);
  if (nF > 0 && WG > 0) {
    // split point of CTA x: floor(nS * W(x) / WG) in float (one formula for both neighbours, so the shares tile [0, nS))
    const float sc = __fdividef((float)nS, (float)WG);
    auto split = [&](int x) -> int {
      if (x >= G) return nS;
      const int v = __float2int_rz((float)W(x) * sc);
      return v < nS ? v : nS;
    };
    v0 = split(c); v1 = split(c + 1);
  } else {
    v0 = muldiv_g(nS, c, G, rG); v1 = muldiv_g(nS, c + 1, G, rG);
  }
}

#if OKC_WGS
// ---------------------------------------------------------------- WGS: RS-wgmma for every job (row split, stream-K)
// Unit = (job, 256-row block): phase A 32 per job, phase B 16, each 16 stages of 256 K. Stage = 36 KB of weights,
// for each warpgroup q its 64 rows: 8 KB codes [grp][warp][lane][4 words] (natural mma k order) + 1 KB scales
// [grp][warp][g][h][j]; the stage's x slice (the job's token rows, rounded up to 8, x 256 K as wgmma B core matrices
// [n8][32 k8][8 rows][16 B]) sits in its own ring. Warpgroup q accumulates its 64 rows over K with wgmma m64nNk16
// (A = dequantized codes in registers, N = 8 * n-tiles) and runs its own epilogue (rows g / g + 8 are gate / up).
// Work is split by cost-weighted stage ranges (stream-K): a unit cut between two CTAs adds its partial sums into a
// global buffer (indexed by the CTA boundary) and the second contributor runs the epilogue.
#ifndef OKC_WGSNX
#define OKC_WGSNX 3                             // x ring slots
#endif
#ifndef OKC_WGSNS
#define OKC_WGSNS 3
#endif
#ifndef OKC_WGSEARLY
#define OKC_WGSEARLY 0  // WGS: the producers start right after routing (+ ranges), not after the consumers' x gather
#endif
constexpr int WGS_NS = OKC_WGSNS;               // weight ring slots (36 KB; freed as soon as the codes are in registers)
constexpr int WGS_NX = OKC_WGSNX;               // x ring slots (freed when the stage's last wgmma retired)
constexpr int WGS_NT = FT_T / 8;                // max n-tiles of a job
constexpr int WGS_PIECE = 9216;                 // one warpgroup's weights in a stage
constexpr int WGS_PIECE_G = OKC_S5 ? 8192 + 768 : WGS_PIECE;  // (s5) in the stage as copied
constexpr int WGS_XS = WGS_NT * 4096;           // an x slot: up to FT_T rows x 256 K
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;  // barrier indices
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
#ifndef OKC_WGSDYN
#define OKC_WGSDYN 0  // WGS: dynamic stage claiming: cost-weighted static ranges over the first (1 - 2^-WGSDYNS) of
                      // each phase's cost, then OKC_WGSSEG-stage segments claimed from a global counter by the weights
                      // producer, which publishes the (unit, stage range) pieces for the consumers and the x producer;
                      // cut units use unit-indexed fixup slots and the last-arriving share runs the epilogue
#endif
#ifndef OKC_WGSDYNS
#define OKC_WGSDYNS 2
#endif
#ifndef OKC_WGSSEG
#define OKC_WGSSEG 4
#endif
constexpr int WGS_SLOTS = OKC_WGSDYN ? JMAX * 32 : 160;  // fixup slots per phase (>= grid + 1 | one per unit)
constexpr int WGS_FIXW = WGS_NT * 512;          // floats per (slot, warpgroup): [n-tile][128 threads][4]
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;  // + doneAs
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}
// per-stage cost by n-tiles (1..8), phase A and phase B (relative units, <= 255; fit on per-CTA phase times at
// bs 96..256, t_fit2.py): tuner knobs OKC_WGSA / OKC_WGSB = 8 comma-separated values each
#ifndef OKC_WGSA
#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207  // tuner combo_m798 on v182x (Oct 26: bs32 +0.45, bs128 +0.94, bs256 +0.17%)
#endif
#ifndef OKC_WGSB
#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174
#endif
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr int WGS_CA[8] = {OKC_WGSA};
constexpr int WGS_CB[8] = {OKC_WGSB};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#ifndef OKC_WGSPROF
#define OKC_WGSPROF 0  // dev: per-warpgroup cycle counters (drain, fixup, epilogue) in p.dbg after the timeline slots
#endif
#ifndef OKC_WGSREORD
#define OKC_WGSREORD 1  // WGS: phase A starts with the trailing partial unit (see wgs_split)
#endif
#ifndef OKC_GATHB
#define OKC_GATHB 8  // WGS: x rows gathered per batch (loads first, then stores); 0 = one row at a time
#endif
#ifndef OKC_WGSPR
#define OKC_WGSPR 1  // WGS: the x producer warp computes the stage ranges while the consumers gather
#endif
#if OKC_WGSDYN
#undef OKC_WGSDFIN
#define OKC_WGSDFIN 3  // (shares are claimed in stage order: the share holding the last stage finishes, both phases)
#endif
#ifndef OKC_WGSDFIN
#define OKC_WGSDFIN 2  // WGS: stream-K split units finished by a designated share (see wgs_flush): bit0 phase A, bit1 phase B
#endif
#ifndef OKC_WGSFCI
#define OKC_WGSFCI 3
#endif
#ifndef OKC_WGSMMAN
#define OKC_WGSMMAN 0  // WGS: jobs with <= this many n-tiles run on per-warp mma.sync (wgs_seg_mma) instead of wgmma
#endif
#ifndef OKC_WGSMMANA
#define OKC_WGSMMANA 4  // wgs_seg_mma: accumulator chains for 1-n-tile jobs
#endif
#ifndef OKC_WGSGS4N
#define OKC_WGSGS4N 0  // WGS: jobs with <= this many n-tiles commit 4 k16 steps per wgmma group (small accumulators)
#endif
#ifndef OKC_WGSWD
#define OKC_WGSWD 1    // WGS: wgmma groups kept in flight (wait_group depth); OKC_WGSWD + 1 A-fragment buffers
#endif
#ifndef OKC_XNOSC
#define OKC_XNOSC 0    // dev: WGS without the block-scale multiplies (timing only)
#endif
#ifndef OKC_WGSGS
#define OKC_WGSGS 2  // WGS: k16 steps per wgmma commit group (4 serializes the N=16..32 variants at 96 registers: C7512)
#endif
#ifndef OKC_WGSFIT
#define OKC_WGSFIT 0  // dev (debug builds): dbg slots 6/7 = per-phase stage counts by n-tiles (else: ranges / gather times)
#endif
#ifndef OKC_WGSDBG
#define OKC_WGSDBG 0  // dev: WGS waits time out with a printf + trap (tag says which wait)
#endif
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {
#if OKC_WGSDBG
  uint32_t ok = 0;
  for (long long it = 0; it < (1ll << 22); ++it) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
    if (ok) return;
  }
  printf("WGS hang: block %d thread %d tag %d parity %u\n", (int)blockIdx.x, (int)threadIdx.x, tag, parity);
  __trap();
#else
  (void)tag;
  mbar_wait(bar, parity);
#endif
}
template <int NTT> struct WGSMMA;
template <> struct WGSMMA<1> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<2> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<3> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<4> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<5> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<6> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<7> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<8> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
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
  const int ue = ((g1 - 1) >> 4) << 4;  // first stage of the unit holding the range's last stage
  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)
#if OKC_WGSDYN
// piece ring: entry k = (k & 0xFFF) << 20 | u << 8 | s0 << 4 | (s1 - 1); the end of a phase is u = 0xFFF
constexpr int WGS_PEND = 0xFFF00;
__device__ __forceinline__ void wgs_pub(Smem& S, int k, int u, int s0, int s1) {
  *reinterpret_cast<volatile uint32_t*>(&S.wseg[k & 15]) = ((uint32_t)(k & 0xFFF) << 20) | ((uint32_t)u << 8) | ((uint32_t)s0 << 4) | (uint32_t)(s1 - 1);
}
__device__ __forceinline__ int wgs_piece(const Smem& S, int k) {
  const volatile uint32_t* e = reinterpret_cast<const volatile uint32_t*>(&S.wseg[k & 15]);
  uint32_t x;
  while (((x = *e) >> 20) != (uint32_t)(k & 0xFFF)) __nanosleep(20);
  return (int)(x & 0xFFFFFu);
}
// weights producer: walks the static ranges, then claims pool segments; publishes every (unit, s0, s1) piece before
// issuing its stages
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
#if OKC_WGSEARLY
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 64) : "memory");  // routing tables
  asm volatile("bar.sync 8, 64;\n" ::: "memory");               // ranges (from the x producer warp)
#else
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
#endif
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0, k = 0;
  uint32_t wph = 0;
  unsigned long long wring_wait = 0;
  auto stage = [&](int pb, int gs) {
    const int ubl = pb ? 4 : 5;
    const unsigned char* base = pb ? p.wBs : p.wAs;
    const int u = gs >> 4, st = gs & 15;
    const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
    if (n >= WGS_NS) {
      unsigned long long tr0 = 0;
      if (OKC_DEBUG) tr0 = gtimer();
      wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
      if (OKC_DEBUG) wring_wait += gtimer() - tr0;
    }
    uint64_t* bar = S.bars + BW_F + ws;
    const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
#if OKC_WGSX & 32
    (void)src;
    mbar_arrive1(bar);
#else
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                 ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
#endif
    if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    ++n;
  };
  auto range = [&](int pb, int a, int b) {  // stages [a, b) as unit pieces
    for (int gs = a; gs < b;) {
      const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (b - gs));
      wgs_pub(S, k++, u, s0, s1);
      for (int st = s0; st < s1; ++st) stage(pb, (u << 4) + st);
      gs += s1 - s0;
    }
  };
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    range(pb, sp, g1);
    if (sp > g0) range(pb, g0, sp);
    const int Ts = S.wgd[2 * pb], T = S.wgd[2 * pb + 1];
    if (Ts < T) {
      int* ctr = p.ctr + pb;
      int pend = atomicAdd(ctr, 1);
      for (;;) {
        const int cl = pend;
        pend = atomicAdd(ctr, 1);  // the next claim, in flight while this segment streams
        const int a = Ts + cl * OKC_WGSSEG;
        if (a >= T) break;
        range(pb, a, min(T, a + OKC_WGSSEG));
      }
    }
    wgs_pub(S, k++, 0xFFF, 0, 1);  // end of phase pb
  }
  if (OKC_DEBUG && p.dbg) p.dbg[(size_t)gridDim.x * 8 + (size_t)gridDim.x * 4 + blockIdx.x] = wring_wait;
}
#else
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
#if OKC_WGSEARLY
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 64) : "memory");  // routing tables
  asm volatile("bar.sync 8, 64;\n" ::: "memory");               // ranges (from the x producer warp)
#else
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
#endif
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
  unsigned long long wring_wait = 0;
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
      if (n >= WGS_NS) {
        unsigned long long tr0 = 0;
        if (OKC_DEBUG) tr0 = gtimer();
        wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
        if (OKC_DEBUG) wring_wait += gtimer() - tr0;
      }
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_G;  // (s5)
#if OKC_WGSX & 32
      (void)src;
      mbar_arrive1(bar);  // dev: no weight copy (the consumers decode whatever the slot holds)
#else
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_G) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_G), "r"(smem_u32(bar)) L2H_ARG : "memory");
#endif
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
  }
  if (OKC_DEBUG && p.dbg) p.dbg[(size_t)gridDim.x * 8 + (size_t)gridDim.x * 4 + blockIdx.x] = wring_wait;  // weight-ring empty waits (ns)
}
#endif
// x producer: one bulk copy per stage (lane 0): the job's x slice for the stage is contiguous in xA (phase A, written
// by every CTA's gather pass at the start) or xB (phase B, written by the phase-A epilogues), N_pad x 512 B
constexpr int WGS_XROWS = EMAX + 8 * JMAX;  // padded rows of all jobs, upper bound
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
#if OKC_WGSPR
  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the
  // stage ranges while the consumers gather phase A's x
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + (OKC_WGSEARLY ? 64 : 32)) : "memory");
  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
#endif
#if OKC_WGSEARLY
  asm volatile("bar.arrive 9, %0;\n" ::"n"(NT + 32) : "memory");  // ranges ready for the consumers (they sync after the gather)
  asm volatile("bar.sync 8, 64;\n" ::: "memory");                 // ranges ready: both producers go (the x stages wait on xready)
#else
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
#endif
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
  unsigned long long xwaitA = 0, xwaitB = 0, xstallB = 0, xring_wait = 0;
#if OKC_WGSDYN
  int k = 0;  // piece sequence (published by the weights producer)
#endif
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
#if OKC_WGSDYN
    (void)g0; (void)g1; (void)sp;
    int ps0 = 0, ps1 = 0, pu = 0;  // current piece
#pragma unroll 1
    for (int st = 0;; ++st, ++n) {
      if (st >= ps1) {
        const int e = wgs_piece(S, k++);
        if (e == WGS_PEND) break;
        pu = e >> 8; ps0 = (e >> 4) & 15; ps1 = (e & 15) + 1;
        st = ps0;
      }
      const int u = pu;
      const int j = u >> ubl;
      const int gs = (u << 4) + st;
#else
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
#endif
      if (n >= WGS_NX) {
        unsigned long long tr0 = 0;
        if (OKC_DEBUG) tr0 = gtimer();
        wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
        if (OKC_DEBUG) xring_wait += gtimer() - tr0;
      }
      unsigned long long tw0 = 0;
      if (OKC_DEBUG) tw0 = gtimer();
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }  // every row gathered
      }
      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }
      if (OKC_DEBUG) { const unsigned long long dt = gtimer() - tw0; if (pb) { xwaitB += dt; xstallB += dt > 500; } else xwaitA += dt; }
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
#if OKC_WGSX & 16
      (void)bytes; (void)jb;
      mbar_arrive1(bar);  // dev: no x copy (the consumers read whatever the slot holds)
#else
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
#endif
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
  if (OKC_DEBUG && p.dbg) {  // x producer stalls: dbg[G * 8 + cta * 4 + (0 phase-A gating ns, 1 phase-B gating ns, 2 phase-B stalls > 0.5 us, 3 x-ring empty waits ns)]
    unsigned long long* d = p.dbg + (size_t)gridDim.x * 8 + (size_t)blockIdx.x * 4;
    d[0] = xwaitA; d[1] = xwaitB; d[2] = xstallB; d[3] = xring_wait;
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
#if OKC_GATHB
  // all of a batch's row loads first, then the stores: one x row at a time was one dependent HBM round trip per row
  // (the next row's load could not move above the previous row's store: they may alias), 1.3-7 us at bs256
  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
  constexpr int GB = OKC_GATHB;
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
          v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD) + tid);
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) *d[k] = v[k];
  }
#else
  for (int q = q0; q < q1; ++q) {
    while (S.jrow[j + 1] <= q) ++j;
    const int r = q - S.jrow[j], cnt = S.jC[j];
    if (r < cnt) {
      const int ntt = (cnt + 7) >> 3;
      const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD);
      uint4* dst = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD);
      for (int kc = tid; kc < HD / 8; kc += NT) {  // 16 B chunk kc: stage kc >> 5, k8 kc & 31
        const uint4 v = __ldg(src + kc);
        dst[(((kc >> 5) * ntt + (r >> 3)) * 32 + (kc & 31)) * 8 + (r & 7)] = v;
      }
    }
  }
#endif
  CTA_SYNC();
  if (tid == 0) {  // count this CTA's rows per job (release: the CTA's stores are ordered before by the barrier)
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");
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
    const float gsc = p.gsA[e] * TWO62;
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16(probe_q(v)));
      }
    }
  } else {
#if OKC_WGSFINSS
    // y rows only: the per-route sum of squares is formed by the final pass from these rows (no shuffles / atomics)
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = p.gsB[e] * TWO62;
    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
      }
    }
#else
    float sq[2];
    epi_B(p, jst, cnt, nt * 8 + 2 * t, r16 * 16 + g, p.gsB[e] * TWO62, d4, sq);
    ss_reduce_add(p, jst, cnt, nt * 8 + 2 * t, sq, g);
#endif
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
    // release (cumulative over the warpgroup's epilogue stores ordered by the barrier); pairs with the producer's
    // acquire. Unit ub wrote inter columns ub*128 .. +127: half of phase B stage ub / 2
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;  // designated finisher in this phase
  if constexpr (DF) {
  // designated finisher (kind 3): the share processed last in time by construction (phase A: the one holding the
  // unit's last stage, run early by the reorder; phase B: the one holding stage 0, at its CTA's end). The others just
  // count with a fire-and-forget release (no atomic round trip, no drain wait); the finisher waits for their counts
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
  // two n-tiles' loads in flight before their zeroing stores and epilogues (the scout): one at a time, each load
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
  if (!PB) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
  }
}
// one segment (stages [s0, s1) of unit u) on NTT n-tiles: accumulate, then finish (whole unit) or hand off (split)
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = 16u + p.zero;  // opaque 16: the scale decode's multiply stays an IMAD (FMA pipe)
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)
  // k16 steps per commit group: the whole function shares one register budget (96 at 544 threads) and ptxas
  // serializes every wgmma if any pipeline does not fit (C7512), so the wide-N variants commit 2 steps at a time
  constexpr int GS = (NTT <= OKC_WGSGS4N) ? 4 : OKC_WGSGS;  // 4 steps per commit group where the accumulators are small
  constexpr int NB = OKC_WGSWD + 1;                           // A-fragment buffers: OKC_WGSWD groups stay in flight
  uint32_t af[NB][GS][4];
  int prev = -1;  // x slot the last committed group may still read
#if OKC_WGSDESC0
  // slot-0 descriptor and code pointer, once per segment: a stage adds its slot's offset (the address field cannot
  // carry: shared addresses >> 4 stay below 2^14) instead of rebuilding the descriptor (~8 uniform ops per stage)
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE_G;
#endif
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
#if OKC_WGSDESC0
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
#else
    const unsigned char* pc = ring + ws * UNIT_BYTES + wg * WGS_PIECE_G;
#endif
    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
#if OKC_WGSDESC0
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
#else
    const uint64_t xd = wg_desc(xring_s + xs * WGS_XS, 128, 4096);
#endif
    // codes and scales one 4-step group at a time (fewer live registers)
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
#if OKC_S5
    // (s5) rows (g, g+8): 6 words [wp][g] = slot 0 base, slot 1 + 4 lg + js the pair of k16 step (lg, js)
#define S5P(o) (*reinterpret_cast<const uint2*>(pc + 8192 + (wp * 8 + g) * 24 + (o)))
    const uint2 s5w01 = S5P(0);
    uint2 s5w23 = OKC_S5LD == 1 ? S5P(8) : make_uint2(0u, 0u), s5w45 = OKC_S5LD == 1 ? S5P(16) : make_uint2(0u, 0u);
    const uint32_t s5K = s5pair(s5w01.x, 0, k16c, S5_K0);
#else
    uint2 scn = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 8 + g) * 8);
#endif
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
#if OKC_S5
      if (OKC_S5LD != 1 && lg == (OKC_S5LD == 2 ? 1 : 0)) s5w23 = S5P(8);  // (s5) slots 6..11: lg 1 / 2
      if (OKC_S5LD != 1 && lg == 2) s5w45 = S5P(16);  // (s5) slots 12..17: lg 2 (js 3) / 3
#else
      const uint2 scg = scn;
#endif
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
#if !OKC_S5
        scn = *reinterpret_cast<const uint2*>(pc + 8192 + (((lg + 1) * 4 + wp) * 8 + g) * 8);
#endif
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
#if OKC_XNODQ
          r0 = q; r1 = q >> 1; r2 = q >> 2; r3 = q >> 3;  // dev: no decode
#else
          dq4(q, r0, r1, r2, r3);
#endif
#if OKC_S5
          {
            constexpr int s5s = 1;  // (s5) slot of this step's pair: 1 + 4 lg + js
            const int sl5 = s5s + lg * 4 + js, wi = sl5 / 3;
            const uint32_t s5w = wi == 0 ? s5w01.x : wi == 1 ? s5w01.y : wi == 2 ? s5w23.x : wi == 3 ? s5w23.y : wi == 4 ? s5w45.x : s5w45.y;
            const uint32_t sgp = s5pair(s5w, sl5 % 3, k16c, s5K);
            af[ci % NB][jj][0] = bmul2l(r0, sgp); af[ci % NB][jj][1] = bmul2h(r1, sgp);
            af[ci % NB][jj][2] = bmul2l(r2, sgp); af[ci % NB][jj][3] = bmul2h(r3, sgp);
          }
#elif OKC_WGSSC2
          // scales stored [j][h] (rows g, g+8 of step j side by side): one PRMT + one IMAD build both rows' scales in
          // one bf16x2, and the multiplies broadcast its halves (HMUL2 .H0_H0 / .H1_H1): 2 instructions per k16 fewer
          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
#if OKC_XNOSC
          (void)sgp;
          af[ci % NB][jj][0] = r0; af[ci % NB][jj][1] = r1; af[ci % NB][jj][2] = r2; af[ci % NB][jj][3] = r3;  // dev: no scale
#else
          af[ci % NB][jj][0] = bmul2l(r0, sgp); af[ci % NB][jj][1] = bmul2h(r1, sgp);
          af[ci % NB][jj][2] = bmul2l(r2, sgp); af[ci % NB][jj][3] = bmul2h(r3, sgp);
#endif
#else
          const uint32_t sg = SCDK(scg.x, js, k16c), s8 = SCDK(scg.y, js, k16c);
          af[ci % NB][jj][0] = bmul2(r0, sg); af[ci % NB][jj][1] = bmul2(r1, s8);
          af[ci % NB][jj][2] = bmul2(r2, sg); af[ci % NB][jj][3] = bmul2(r3, s8);
#endif
        }
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);
          else
            WGSMMA<NTT>::mma(d, af[ci % NB][jj][0], af[ci % NB][jj][1], af[ci % NB][jj][2], af[ci % NB][jj][3],
                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));
        }
        wg_commit();
        wg_wait<OKC_WGSWD>();
        if (ci == OKC_WGSWD - 1) {  // the previous stage's last group has retired: its x slot is free
          if (prev >= 0) {  // the previous stage's last group just retired: its x slot is free
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
            prev = -1;
          }
        }
        // the previous segment's deferred work, behind group OKC_WGSFCI of the first stage (scout: CI 3 lets this WG's
        // own red.adds / epilogue stores drain a little longer before the count / release atomics: +0.5-1%)
        if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);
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
  if (OKC_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }
  if (slot >= 0) {  // a share of a unit split between CTAs: add it now, count it later (deferred)
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
    // kind 3: this share finishes the unit (designated finisher, OKC_WGSDFIN): phase A the share holding stage 15,
    // phase B the one holding stage 0
    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (OKC_WGSDYN ? s1 == 16 : (PB ? s0 == 0 : s1 == 16))) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred
}
#if OKC_WGSMMAN > 0
// wgs_seg on per-warp mma.sync (m16n8k16) for jobs of <= OKC_WGSMMAN n-tiles: the same loads, dequant, scales and
// epilogue / fixup paths as the wgmma version (the dequantized registers are an m16n8k16 A fragment, warp wp of the
// warpgroup owns rows 16 wp.. of its 64; the wgmma D fragment of a warp is the mma.sync C fragment), but no
// warpgroup-wide synchronization, descriptor or commit/wait per step: B fragments are 32-bit LDS from the x ring's
// core matrices ([n8][k8][8 rows][16 B]: row g at +16 g, k = 2t at +4 t), 4 independent accumulator chains
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg_mma(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                            int& seq, WgsPend& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, t = lane & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  constexpr int NA = NTT == 1 ? OKC_WGSMMANA : 2;  // independent accumulator chains per n-tile
  const uint32_t k16c = 16u + p.zero;
  const unsigned char* xring = ring + WGS_NS * UNIT_BYTES + g * 16 + t * 4;
  float acc[NA][NTT][4];
#pragma unroll
  for (int a = 0; a < NA; ++a)
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) { acc[a][nt][0] = 0.f; acc[a][nt][1] = 0.f; acc[a][nt][2] = 0.f; acc[a][nt][3] = 0.f; }
#pragma unroll 1
  for (int st = s0; st < s1; ++st) {
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
    const unsigned char* pc = ring + ws * UNIT_BYTES + wg * WGS_PIECE;
    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
    const unsigned char* xb = xring + xs * WGS_XS;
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
      for (int js = 0; js < 4; ++js) {
        const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
        uint32_t r0, r1, r2, r3;
        dq4(q, r0, r1, r2, r3);
        const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
        const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
        const uint32_t a0 = bmul2l(r0, sgp), a1 = bmul2h(r1, sgp), a2 = bmul2l(r2, sgp), a3 = bmul2h(r3, sgp);
        const int step = lg * 4 + js;  // k16 step in the stage: k8 blocks 2 step, 2 step + 1 (128 B each)
#pragma unroll
        for (int nt = 0; nt < NTT; ++nt) {
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb + nt * 4096 + step * 256);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(xb + nt * 4096 + step * 256 + 128);
          mma_bf16(acc[step % NA][nt], a0, a1, a2, a3, b0, b1);
        }
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.bars + BX_E + xs);  // the stage's x slot is free (mma.sync is synchronous)
    if (st == s0 && pd.kind) wgs_flush<PB>(p, S, pd);  // the previous segment's deferred work
    ++seq;
  }
  float d[NTT][4];
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt)
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      float v = acc[0][nt][kk];
#pragma unroll
      for (int a = 1; a < NA; ++a) v += acc[a][nt][kk];
      d[nt][kk] = v;
    }
  if (slot >= 0) {  // a share of a unit split between CTAs: add it now, count it later (deferred)
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (OKC_WGSDYN ? s1 == 16 : (PB ? s0 == 0 : s1 == 16))) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (!PB) pd = WgsPend{1, u, -1, 0};
}
#endif
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq, int& k) {
  // (__forceinline__: outlined by NVVM when it grows, a CALL that makes ptxas serialize every wgmma, C7510)
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#if OKC_WGSDYN
  (void)g0; (void)g1;
#pragma unroll 1
  for (;;) {
    const int e = wgs_piece(S, k++);  // the weights producer's published piece
    if (e == WGS_PEND) break;
    const int u = e >> 8, s0 = (e >> 4) & 15, s1 = (e & 15) + 1;
    const int slot = (s1 - s0 == 16) ? -1 : u;  // a unit split between CTAs: fixup slot = the unit
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
#else
  (void)k;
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
#endif
    switch (ntt) {
#if OKC_WGSMMAN >= 1
      case 1: wgs_seg_mma<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
#else
      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;
#endif
#if OKC_FT_T > 8
#if OKC_WGSMMAN >= 2
      case 2: wgs_seg_mma<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;
#else
      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;
#endif
      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;
#endif
#if OKC_FT_T > 32
      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;
#endif
    }
#if !OKC_WGSDYN
    gs += s1 - s0;
#endif
  }
  wgs_flush<PB>(p, S, pd);
}
// cost-weighted stage ranges: per-stage cost by the job's n-tiles, a prefix per job and phase (S.wcp, S.wcpB)
// all 32-bit (tot * c < 2^32: tot <= 136 jobs x 512 stages x 255 x 132): no 64-bit divide subroutine calls, which run
// from a cold instruction cache at the start of every launch
__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {
  uint32_t acc = 0, accB = 0;
  for (int j = 0; j < nj; ++j) {
    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
    acc += (uint32_t)wgs_cost(0, S.jC[j]) << 9;
    accB += (uint32_t)wgs_cost(1, S.jC[j]) << 8;
  }
  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
  S.wtot = acc; S.wtotB = accB;
}
// stage at cost position x (phase pb), the stage whose cost interval holds x
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;  // job: last j with prefix(j) <= x
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);
  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
#if OKC_WGSDYN
  // static ranges over the first (1 - 2^-WGSDYNS) of the cost; the stages from stage_at(tots) on are the pool
  if (nj == 0) { g0 = g1 = 0; return; }
  const uint32_t tots = tot - (tot >> OKC_WGSDYNS);
  g0 = wgs_stage_at(S, nj, pb, tots * (uint32_t)c / (uint32_t)G);
  g1 = wgs_stage_at(S, nj, pb, tots * (uint32_t)(c + 1) / (uint32_t)G);
#else
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
#endif
}
// this CTA's stage ranges (stream-K over 256-row units x 16 stages), one thread: the producers stream the same
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
#if OKC_WGSDYN
  S.wgd[0] = nj ? wgs_stage_at(S, nj, 0, S.wtot - (S.wtot >> OKC_WGSDYNS)) : 0;
  S.wgd[1] = nj << 9;
  S.wgd[2] = nj ? wgs_stage_at(S, nj, 1, S.wtotB - (S.wtotB >> OKC_WGSDYNS)) : 0;
  S.wgd[3] = nj << 8;
#endif
#if OKC_DEBUG && OKC_WGSFIT
  if (p.dbg) {  // per-phase stage counts by n-tiles (bytes 0..7), for the cost-model fit
    for (int pb = 0; pb < 2; ++pb) {
      unsigned long long pk = 0;
      for (int gs = S.wgr[2 * pb]; gs < S.wgr[2 * pb + 1]; ++gs) {
        const int nt = (S.jC[gs >> (9 - pb)] + 7) >> 3;
        pk += 1ull << (8 * (nt - 1));
      }
      p.dbg[blockIdx.x * 8 + 6 + pb] = pk;
    }
  }
#endif
}
// padded-row base of every job in xA / xB (one warp: lanes = jobs)
__device__ __forceinline__ void wgs_jrow(Smem& S) {
  const int tid = threadIdx.x;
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
// the CTA whose range holds stage s (the fixup slot of a split unit is the CTA holding its first stage)
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
  // largest c with floor(tot * c / G) < xe
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}
#endif

template <bool PB, bool BIG>
__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {
  const int njF = S.njF, njS = S.njS;
  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;
  const int nS = njS * rbs, nF = njF * ubs;
#if OKC_FATSTATIC
  // fat units first (round robin over CTAs), then a skinny share sized so every CTA carries the same cost
#if OKC_TINY
  if (nF > 0) __trap();  // tiny build (M <= 8): a job never has more than 8 tokens, so there are no fat units
#else
  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
#endif
  const int G = gridDim.x, c = blockIdx.x;
  int v0, v1;
  const int nSs = nS - dyn_pool(nS, G);  // static skinny units; [nSs, nS) is the run-time pool
  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);
  // cross-phase prefill: a CTA without phase-B fat units starts phase B with its skinny share, so phase A's last ring
  // refills already fetch those units (same split function as phase B uses)
  int cB0 = 0, cBn = 0;
  bool cpf = false;
  if (!PB) {
    const int nFB = njF * UB_B;
    if (c >= nFB) {
      int b1;
      skinny_split<BIG, true>(njS * RB_B - dyn_pool(njS * RB_B, G), nFB, G, c, cB0, b1);
      cBn = b1 - cB0;
      cpf = OKC_CPFF || njF == 0;
    }
  }
#if OKC_WSDYN
  (void)cpf; (void)cBn; (void)v0; (void)v1;
  if (!PB) skinny_ring_wsd(p, S, reinterpret_cast<unsigned char*>(xbuf));  // both phases in one dynamic sequence
#elif OKC_WS
  (void)cpf; (void)cBn;
  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);
#else
  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);
#endif
#else
  const int v0 = (int)((long long)nS * blockIdx.x / gridDim.x), v1 = (int)((long long)nS * (blockIdx.x + 1) / gridDim.x);
  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), false, 0, 0, nS, nS);
#if OKC_TINY
  if (nF > 0) __trap();  // tiny build (M <= 8): a job never has more than 8 tokens, so there are no fat units
#else
  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
#endif
#endif
}

// a volatile shared load at every use: hoisted, the pointer would stay live across the accumulate loops (96-register
// cap: spills)
__device__ __forceinline__ float* ss_cur() {
#if OKC_WGS
  unsigned long long v;
  asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));
  return reinterpret_cast<float*>(v);
#else
  return reinterpret_cast<const Smem*>(smem_raw)->ssp;  // the skinny / fat builds have registers to spare: let it hoist
#endif
}
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = threadIdx.x;
  DBG(0);
  // programmatic dependent launch: everything below reads the previous kernel's outputs (routing, x) or writes
  // scratch, so wait for it here; without the launch attribute this returns at once
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if OKC_WSDYN
  if (tid >= NT) { ws_helper_d(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#elif OKC_WS
  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#endif
#if OKC_WGS
  if (tid >= NT) {
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
#endif
#if FAST1_ON
  // tiny build (M <= 8): every touched expert is one skinny job, in expert order, so this CTA's first units follow
  // from the touched-expert mask alone; the last warp issues them before routing, off the cold-start critical path
  if (tid >= NT - 32) {
    const int ln = tid & 31;
#if OKC_SPLIT
    // per-expert entry counts -> jobs per expert (ceil(c / 8)) -> inclusive prefix over experts (lane = expert)
    S.fcnt[ln] = 0;
    __syncwarp();
    for (int i0 = 0; i0 < p.M * 8; i0 += 32) {
      const int i = i0 + ln;
      int e = -1;
      if (i < p.M * 8) { e = __ldg(p.topk_ids + i) - p.lo; if (e < 0 || e >= p.nloc) e = -1; }
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && ln == __ffs(peers) - 1) atomicAdd(&S.fcnt[e], __popc(peers));
    }
    __syncwarp();
    int jincl = (S.fcnt[ln] + SK_T - 1) / SK_T;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jincl, d); if (ln >= d) jincl += v; }
    const int njob = __shfl_sync(0xffffffffu, jincl, 31);
    const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);
    const float rG1 = __fdividef(1.f, (float)gridDim.x);
    const int v01 = muldiv_g(nS1, blockIdx.x, gridDim.x, rG1), v11 = muldiv_g(nS1, blockIdx.x + 1, gridDim.x, rG1);
    const int n1 = min(OKC_FAST1, v11 - v01);
    int fex[OKC_FAST1 > 0 ? OKC_FAST1 : 1];
#pragma unroll
    for (int i = 0; i < OKC_FAST1; ++i) {
      const int jj = (v01 + i) >> RB_A_LOG;   // (n1 is warp-uniform: every lane runs the same ballots)
      fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;
    }
#elif OKC_F1EARLY
    // the topk loads go out first (E <= 64 in the tiny builds: two per lane at most) and lane 0 initializes the
    // barriers while they are in flight (the inits used to wait behind the cold loads)
    uint32_t m = 0;
    const int E8 = p.M * 8;
    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;
    if (ln == 0) {
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#if OKC_WS
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
#endif
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    for (int i = ln + 64; i < E8; i += 32) {  // (never in the tiny builds: M <= 8)
      const int e = __ldg(p.topk_ids + i) - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    m = __reduce_or_sync(0xffffffffu, m);
#else
    uint32_t m = 0;
    for (int i = ln; i < p.M * 8; i += 32) {
      const int e = __ldg(p.topk_ids + i) - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    m = __reduce_or_sync(0xffffffffu, m);
#endif
    if (ln == 0) {
#if OKC_SPLIT || !OKC_F1EARLY
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#if OKC_WS
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
#endif
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
#if OKC_SPLIT
      const int v0 = v01, n = n1;
#else
      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);  // static part (pool tail claimed at run time)
      const float rG = __fdividef(1.f, (float)gridDim.x);
      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
      const int n = min(OKC_FAST1, v1 - v0);
#endif
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#if OKC_WSDYN
      for (int k = 0; k < 8; ++k) *reinterpret_cast<volatile int*>(&S.uid[k]) = -1;  // no stale sequence tags
#endif
#if OKC_SPLIT
#pragma unroll
      for (int i = 0; i < OKC_FAST1; ++i) {
        if (i >= n) break;
        const int v = v0 + i;
        const int e = fex[i];
#else
      for (int i = 0; i < n; ++i) {
        const int v = v0 + i;
        const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);
#endif
        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_G;  // (s5)
        unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;
#if OKC_WSDYN
        *reinterpret_cast<volatile int*>(&S.uid[i]) = (i << 16) | v;  // sequence index i = phase-A unit v
#endif
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_G) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_G), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");
      }
      S.preissued = n > 0 ? n : 0;
    }
  }
#endif
#if OKC_XPF2
  // pull every token row of x into L2 now (one 128 B line per thread-iteration); the skinny jobs read them later
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
#endif
  for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {  // fp8 e4m3 code -> bf16x2(value * 2^64), computed (no global load)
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
#if !FAST1_ON
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
#if OKC_WGS
    // full slots (TMA tx), empty slots (one arrival per consumer warp), partials ready (every consumer thread),
    // partial buffer free (the epilogue warpgroup)
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#else
    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#endif
#else
    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, NT);
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
    S.preissued = 0;
#endif
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
#if OKC_WGSDYN
    for (int k = 0; k < 16; ++k) S.wseg[k] = -1;  // no stale piece tags from an earlier launch
#endif
    // the generation can only change at this launch's grid barrier, which every CTA reaches after this point
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);  // launch generation (bumped at the barrier)
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
  }
#if SKDYN || OKC_WSDYN
  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
#endif
  route(p, S);
#if OKC_WGS && OKC_WGSEARLY
  static_assert(OKC_WGSPR, "OKC_WGSEARLY: the x producer computes the ranges");
  if (tid < 32) wgs_jrow(S);  // (the x producer needs jrow; the gather below needs it too)
  CTA_SYNC();
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 64) : "memory");  // both producers start now: weights stream during the gather
#elif OKC_WGS && OKC_WGSPR
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");  // the x producer computes the stage ranges
#endif
  DBG(1);
  {  // the previous launch's ss copy and barrier counter are the next launch's: zero them now (this CTA's share)
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
#if OKC_WS
  if (tid == 0) {  // this CTA's unit ranges for the helper warp (the same exact split run_phase uses: no fat jobs)
    const int G = gridDim.x, c = blockIdx.x;
    const float rG = __fdividef(1.f, (float)G);
    const int nA = S.njS * RB_A, nB = S.njS * RB_B;
#if OKC_WSDYN
    const int nAs = nA - dyn_pool(nA, G), nBs = nB - dyn_pool(nB, G);  // static parts (the same split FAST1 used)
    S.wsr[0] = muldiv_g(nAs, c, G, rG); S.wsr[1] = muldiv_g(nAs, c + 1, G, rG);
    S.wsr[2] = muldiv_g(nBs, c, G, rG); S.wsr[3] = muldiv_g(nBs, c + 1, G, rG);
    S.wsd[0] = nAs; S.wsd[1] = nA; S.wsd[2] = nBs; S.wsd[3] = nB;
#else
    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
#endif
  }
  WS_JOIN();
#endif
#if OKC_WGS
#if !OKC_WGSEARLY
  if (tid < 32) wgs_jrow(S);
  CTA_SYNC();
#endif
  // phase A's x into xA (this CTA's share of the rows), before the producers start: its x reads do not queue behind
  // every CTA's first weight stages (OKC_WGSEARLY: the producers are already streaming)
  wgs_gather(p, S);
#if !OKC_WGSFIT
  DBG(7);
#endif
#if !OKC_WGSPR
  if (tid == 0) wgs_ranges(p, S);
#endif
#if OKC_WGSEARLY
  asm volatile("bar.sync 9, %0;\n" ::"n"(NT + 32) : "memory");  // the x producer's stage ranges (S.wgr, cost prefix) are written
#else
  WS_JOIN();
#endif
#if !OKC_WGSFIT
  DBG(6);
#endif
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0, wk = 0;
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq, wk);
    DBG(2);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq, wk);
    DBG(3);
  }
#else
  run_phase<false, BIG>(p, S, xbuf);
  DBG(2);
  run_phase<true, BIG>(p, S, xbuf);
  DBG(3);
#endif
#if OKC_WS
  WS_JOIN();  // the helper's last epilogue stores are visible
#endif
  // programmatic dependent launch: the next kernel may start its own prologue now (its griddepcontrol.wait still
  // waits for this whole grid to finish and its writes to be visible)
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // grid barrier on this launch's counter (two, by generation: the other one was zeroed by this launch for the next);
  // the last arriver bumps the generation, which no CTA of this launch reads again
#if OKC_FINPF && OKC_FINCOL && !OKC_WGS
  // the CTA's first final item: its routing (pos) and route weights are inputs, so they load before the barrier
  constexpr int FSEGP = HD / (NT * 4);
  const int itp = blockIdx.x;
  const bool hasp = itp < p.M * FSEGP;
  const int tkp = hasp ? itp / FSEGP : 0;
  int qvp[8];
  float wvp[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;
    wvp[s] = (qvp[s] >= 0) ? __ldg(p.topk_w + tkp * 8 + s) : 0.f;
  }
#endif
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
  }
  CTA_SYNC();
  DBG(4);
  // phases A and B are over everywhere: zero the per-launch flags for the next launch (this CTA's share)
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;  // dynamic pool counters
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
#if OKC_WGS
    for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
#endif
  }
  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]
#if OKC_WGS && OKC_WGSFINSS
  // item = one token's whole row (thread = 8 columns): pass 1 sums each local route's y^2 over the row (warp
  // shuffles, then the 16 warps' partials through smem: the ring is free now), pass 2 re-reads the rows (L2 hits)
  {
    static_assert(HD == NT * 8, "8 columns per thread");
    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
      int qv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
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
#elif OKC_FINCOL
  // column-parallel: item = (token, 1024-column segment); thread = 4 columns
  constexpr int FSEG = HD / (NT * 4);  // column segments per token (thread = 4 columns)
  int it0 = blockIdx.x;
#if OKC_FINPF
  if (hasp) {   // first item: weights / positions from before the barrier; all 16 loads issued before the math
    const int col = (itp % FSEG) * (NT * 4) + tid * 4;
    float ssv[8];
    float4 yv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      ssv[s] = qvp[s] >= 0 ? __ldcg(ss_cur() + qvp[s]) : 0.f;
      yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HD + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (qvp[s] >= 0) {
        const float r = wvp[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);
        acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = o;
  }
  it0 += gridDim.x;
#endif
  for (int it = it0; it < p.M * FSEG; it += gridDim.x) {
    const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + tid * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col));
        acc.x += r * v.x; acc.y += r * v.y; acc.z += r * v.z; acc.w += r * v.w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;
  }
#else
  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD) + tid * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float4 v = __ldcg(src + i);
          acc[4 * i] += r * v.x; acc[4 * i + 1] += r * v.y; acc[4 * i + 2] += r * v.z; acc[4 * i + 3] += r * v.w;
        }
      }
    }
    uint4 o[2];
    uint32_t* ow = reinterpret_cast<uint32_t*>(o);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      ow[i] = *reinterpret_cast<uint32_t*>(&v);
    }
    uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 16);
    dst[0] = o[0]; dst[1] = o[1];
  }
#endif
  DBG(5);  // nothing to reset at exit: the flags were zeroed after the barrier, ss is double buffered
}

}  // namespace okc

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

static size_t okc_smem_bytes() {
  size_t base = ((sizeof(okc::Smem) + 127) / 128) * 128;
#if OKC_WGS
  return base + (size_t)okc::WGS_NS * okc::UNIT_BYTES + (size_t)okc::WGS_NX * okc::WGS_XS;
#endif
  size_t xa = (size_t)OKC_NS * okc::UNIT_BYTES + (OKC_SKT > 8 ? (size_t)okc::NW * 8 * okc::X1P * 2 : 0);
  size_t xb = (size_t)okc::NSF * okc::UNIT_BYTES + 2 * (size_t)okc::FT_T * okc::XP_FT * 2;
  return base + (xa > xb ? xa : xb);
}

static int g_okc_pdl = 0;  // launch with programmatic stream serialization (PDL); off unless okc_set_pdl(1)

void okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }

void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
  okc::Params p;
  p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();
  p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();
  p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();
  p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();
  p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();
  if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }
  else { p.wAn = p.wAf; p.wBn = p.wBf; }  // no natural copies: the wgmma path must stay off (OKC_WGMIN 9)
#if OKC_WGS
  TORCH_CHECK(w.size() > 13, "OKC_WGS needs the WGS weight copies (w[12], w[13])");
  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)okc::EMAX + (size_t)okc::EMAX * okc::HD + okc::WGS_FIXF,
              "OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])");
  p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();
#else
  p.wAs = nullptr; p.wBs = nullptr;
#endif
  p.zero = 0;
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();
  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
#if OKC_WGS && OKC_RLOAD
  TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");
#endif
  int* ib = (int*)scratch[0].data_ptr();
  p.ctr = ib; p.doneA = ib + 8;
  p.ss = (float*)scratch[1].data_ptr();
  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX, "scratch[0] needs the second ss copy");
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
  p.ybuf = p.ss + okc::EMAX;
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
#if OKC_WGS
  TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)okc::EMAX + 2 * (size_t)okc::WGS_XROWS) * okc::HD,
              "OKC_WGS needs xA / xB after inter (scratch[2])");
  p.xA = p.inter + (size_t)okc::EMAX * okc::HD;
  p.xB = p.xA + (size_t)okc::WGS_XROWS * okc::HD;
  p.xready = ib + 8 + 512;
  p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)okc::EMAX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) + 2 * okc::WGS_SLOTS * 4;
#else
  p.xA = p.xB = nullptr;
  p.xready = nullptr;
  p.doneAs = nullptr;
#endif
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;
  static bool attr = false;
  size_t sm = okc_smem_bytes();
  if (!attr) {
    cudaError_t e0 = cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    cudaError_t e1 = cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
#if OKC_LAUNCHCHK
    TORCH_CHECK(e0 == cudaSuccess && e1 == cudaSuccess, "smem attribute ", (int)sm, ": ", cudaGetErrorString(e0 != cudaSuccess ? e0 : e1));
#else
    (void)e0; (void)e1;
#endif
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  // large batches run the variant with the fat path inlined (and wgmma); small ones keep it out of line, which
  // leaves the skinny loop's code and registers as tuned
  if (g_okc_pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)grid);
    cfg.blockDim = dim3(okc::NTL);
    cfg.dynamicSmemBytes = sm;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (p.M >= OKC_BIGM) cudaLaunchKernelEx(&cfg, okc::moe_fused<true>, p);
    else cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);
    return;
  }
  if (p.M >= OKC_BIGM) okc::moe_fused<true><<<(int)grid, okc::NTL, sm, st>>>(p);
  else okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p);
#if OKC_LAUNCHCHK
  {
    cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "launch (smem ", (int)sm, ", threads ", okc::NTL, "): ", cudaGetErrorString(e));
    e = cudaStreamSynchronize(st);
    TORCH_CHECK(e == cudaSuccess, "kernel (smem ", (int)sm, ", threads ", okc::NTL, "): ", cudaGetErrorString(e));
  }
#endif
}


'''

BW_SRC = r'''
// H200 memory-pipeline microbenchmarks (diagnostics only).
#include <cuda_runtime.h>
#include <stdint.h>

namespace bw {

__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}

// per-warp contiguous streaming with a register ring of PF 512-byte chunks (like the MoE kernel)
template <int PF>
__global__ void __launch_bounds__(256, 1) ring_kernel(const uint4* __restrict__ src, size_t n16, unsigned* out) {
  const int lane = threadIdx.x & 31;
  const size_t warps = (size_t)gridDim.x * 8;
  const size_t wid = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  const size_t chunks = n16 / 32;                // 512-byte chunks
  const size_t per = (chunks + warps - 1) / warps;
  const size_t c0 = wid * per, c1 = c0 + per < chunks ? c0 + per : chunks;
  unsigned acc = 0;
  uint4 ring[PF];
#pragma unroll
  for (int r = 0; r < PF; ++r) ring[r] = (c0 + r < c1) ? ldg_stream(src + (c0 + r) * 32 + lane) : make_uint4(0, 0, 0, 0);
  for (size_t c = c0; c < c1; c += PF) {
#pragma unroll
    for (int r = 0; r < PF; ++r) {
      uint4 v = ring[r];
      if (c + PF + r < c1) ring[r] = ldg_stream(src + (c + PF + r) * 32 + lane);
      acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
  }
  if (acc == 0x12345678u) out[0] = acc;
}

// high occupancy grid-stride copy-like reader
__global__ void __launch_bounds__(256) occ_kernel(const uint4* __restrict__ src, size_t n16, unsigned* out) {
  unsigned acc = 0;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  for (; i + 3 * stride < n16; i += 4 * stride) {
    uint4 a = ldg_stream(src + i), b = ldg_stream(src + i + stride), c = ldg_stream(src + i + 2 * stride),
          d = ldg_stream(src + i + 3 * stride);
    acc ^= a.x ^ b.y ^ c.z ^ d.w ^ a.w ^ b.x ^ c.y ^ d.z;
  }
  for (; i < n16; i += stride) { uint4 a = ldg_stream(src + i); acc ^= a.x ^ a.w; }
  if (acc == 0x12345678u) out[0] = acc;
}

// cp.async (LDGSTS) ring into shared memory: 1 CTA/SM, NS stages of 16 KB (each thread copies 64 B per stage)
template <int NS>
__global__ void __launch_bounds__(256, 1) cpasync_kernel(const uint4* __restrict__ src, size_t n16, unsigned* out) {
  extern __shared__ __align__(16) uint4 sm[];
  const int tid = threadIdx.x;
  constexpr int ST16 = 1024;  // 16 KB per stage
  const size_t stages = n16 / ST16;
  const size_t per = (stages + gridDim.x - 1) / gridDim.x;
  const size_t s0 = blockIdx.x * per, s1 = s0 + per < stages ? s0 + per : stages;
  unsigned acc = 0;
  auto issue = [&](size_t s, int slot) {
    if (s < s1) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + slot * ST16 + k * 256 + tid);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src + s * ST16 + k * 256 + tid));
      }
    }
    asm volatile("cp.async.commit_group;\n" ::);
  };
#pragma unroll
  for (int k = 0; k < NS - 1; ++k) issue(s0 + k, k);
  for (size_t s = s0; s < s1; ++s) {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(NS - 2));
    __syncthreads();
    issue(s + NS - 1, (int)((s - s0 + NS - 1) % NS));
    const uint4* st = sm + ((s - s0) % NS) * ST16;
#pragma unroll
    for (int k = 0; k < 4; ++k) { uint4 v = st[k * 256 + tid]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
  }
  if (acc == 0x12345678u) out[0] = acc;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define BW_HAS_TMA 1
#endif

// TMA bulk (cp.async.bulk) ring: thread 0 issues 16 KB bulk copies into NS stages, full/empty mbarriers.
template <int NS>
__global__ void __launch_bounds__(256, 1) tma_kernel(const uint4* __restrict__ src, size_t n16, unsigned* out) {
#ifdef BW_HAS_TMA
  extern __shared__ __align__(128) uint4 sm[];
  __shared__ __align__(8) uint64_t full[NS];
  const int tid = threadIdx.x;
  constexpr int ST16 = 1024;
  const size_t stages = n16 / ST16;
  const size_t per = (stages + gridDim.x - 1) / gridDim.x;
  const size_t s0 = blockIdx.x * per, s1 = s0 + per < stages ? s0 + per : stages;
  if (tid == 0) {
    for (int k = 0; k < NS; ++k) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[k]);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(b));
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::);
  }
  __syncthreads();
  auto issue = [&](size_t s, int slot) {
    if (s < s1) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
      uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + slot * ST16);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(b), "r"(16384));
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(d), "l"(src + s * ST16), "r"(16384), "r"(b) : "memory");
    }
  };
  if (tid == 0)
    for (int k = 0; k < NS; ++k) issue(s0 + k, k);
  unsigned acc = 0;
  for (size_t s = s0; s < s1; ++s) {
    const int slot = (int)((s - s0) % NS);
    const uint32_t phase = (uint32_t)(((s - s0) / NS) & 1);
    uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
    asm volatile(
        "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
        ::"r"(b), "r"(phase));
    const uint4* st = sm + slot * ST16;
#pragma unroll
    for (int k = 0; k < 4; ++k) { uint4 v = st[k * 256 + tid]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    __syncthreads();
    if (tid == 0) issue(s + NS, slot);
  }
  if (acc == 0x12345678u) out[0] = acc;
#endif
}


template <int SB, int NS, int P, bool MIX>
__global__ void __launch_bounds__(256) tma2_kernel(const uint4* __restrict__ src, size_t n16, unsigned* out) {
#ifdef BW_HAS_TMA
  extern __shared__ __align__(128) uint4 sm[];
  __shared__ __align__(8) uint64_t full[NS];
  const int tid = threadIdx.x;
  constexpr int ST16 = SB / 16;
  const size_t stages = n16 / ST16;
  const size_t per = (stages + gridDim.x - 1) / gridDim.x;
  const size_t s0 = blockIdx.x * per, s1 = s0 + per < stages ? s0 + per : stages;
  if (tid == 0) {
    for (int k = 0; k < NS; ++k) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[k]);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(b), "r"(MIX ? 257 : 1));
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::);
  }
  __syncthreads();
  auto issue = [&](size_t s, int slot) {
    if (s < s1) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
      constexpr int TB = MIX ? SB / 2 : SB;  // bytes via TMA
      if (tid == 0) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(b), "r"(TB));
        for (int k = 0; k < P; ++k) {
          uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + slot * ST16 + k * (TB / 16 / P));
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                       ::"r"(d), "l"(src + s * ST16 + k * (TB / 16 / P)), "r"(TB / P), "r"(b) : "memory");
        }
      }
      if (MIX) {
        for (int i = tid; i < (SB - TB) / 16; i += 256) {
          uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + slot * ST16 + TB / 16 + i);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src + s * ST16 + TB / 16 + i));
        }
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(b) : "memory");
      }
    } else if (MIX) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
      (void)b;
    }
  };
  for (int k = 0; k < NS; ++k) issue(s0 + k, k);
  unsigned acc = 0;
  for (size_t s = s0; s < s1; ++s) {
    const int slot = (int)((s - s0) % NS);
    const uint32_t phase = (uint32_t)(((s - s0) / NS) & 1);
    uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
    asm volatile(
        "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
        ::"r"(b), "r"(phase));
    const uint4* st = sm + slot * ST16;
    for (int k = tid; k < ST16; k += 256) { uint4 v = st[k]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    __syncthreads();
    issue(s + NS, slot);
  }
  if (acc == 0x12345678u) out[0] = acc;
#endif
}


template <int SB, int NS, int PD>
__global__ void __launch_bounds__(256) tmapf_kernel(const uint4* __restrict__ src, size_t n16, unsigned* out) {
#ifdef BW_HAS_TMA
  extern __shared__ __align__(128) uint4 sm[];
  __shared__ __align__(8) uint64_t full[NS];
  const int tid = threadIdx.x;
  constexpr int ST16 = SB / 16;
  const size_t stages = n16 / ST16;
  const size_t per = (stages + gridDim.x - 1) / gridDim.x;
  const size_t s0 = blockIdx.x * per, s1 = s0 + per < stages ? s0 + per : stages;
  if (tid == 0) {
    for (int k = 0; k < NS; ++k) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[k]);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(b), "r"(1));
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::);
  }
  __syncthreads();
  auto issue = [&](size_t s, int slot) {
    if (tid == 0 && s < s1) {
      uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
      uint32_t d = (uint32_t)__cvta_generic_to_shared(sm + slot * ST16);
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(b), "r"(SB));
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(d), "l"(src + s * ST16), "r"(SB), "r"(b) : "memory");
      if (s + PD < s1) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(src + (s + PD) * ST16), "r"(SB) : "memory");
    }
  };
  if (tid == 0) for (size_t s = s0 + NS; s < s0 + PD && s < s1; ++s)
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(src + s * ST16), "r"(SB) : "memory");
  for (int k = 0; k < NS; ++k) issue(s0 + k, k);
  unsigned acc = 0;
  for (size_t s = s0; s < s1; ++s) {
    const int slot = (int)((s - s0) % NS);
    const uint32_t phase = (uint32_t)(((s - s0) / NS) & 1);
    uint32_t b = (uint32_t)__cvta_generic_to_shared(&full[slot]);
    asm volatile(
        "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
        ::"r"(b), "r"(phase));
    const uint4* st = sm + slot * ST16;
    for (int k = tid; k < ST16; k += 256) { uint4 v = st[k]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    __syncthreads();
    issue(s + NS, slot);
  }
  if (acc == 0x12345678u) out[0] = acc;
#endif
}

}  // namespace bw

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

void bw_run(torch::Tensor src, torch::Tensor out, int64_t mode, int64_t grid) {
  const uint4* p = (const uint4*)src.data_ptr();
  size_t n16 = src.numel() * src.element_size() / 16;
  unsigned* o = (unsigned*)out.data_ptr();
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  switch (mode) {
    case 0: bw::ring_kernel<16><<<(int)grid, 256, 0, st>>>(p, n16, o); break;
    case 1: bw::ring_kernel<32><<<(int)grid, 256, 0, st>>>(p, n16, o); break;
    case 2: bw::occ_kernel<<<(int)grid * 8, 256, 0, st>>>(p, n16, o); break;
    case 3: {
      size_t sm = 6 * 16384;
      cudaFuncSetAttribute(bw::cpasync_kernel<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::cpasync_kernel<6><<<(int)grid, 256, sm, st>>>(p, n16, o); break;
    }
    case 4: {
      size_t sm = 10 * 16384;
      cudaFuncSetAttribute(bw::cpasync_kernel<10>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::cpasync_kernel<10><<<(int)grid, 256, sm, st>>>(p, n16, o); break;
    }
    case 5: {
      size_t sm = 6 * 16384;
      cudaFuncSetAttribute(bw::tma_kernel<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma_kernel<6><<<(int)grid, 256, sm, st>>>(p, n16, o); break;
    }
    case 6: {
      size_t sm = 12 * 16384;
      cudaFuncSetAttribute(bw::tma_kernel<12>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma_kernel<12><<<(int)grid, 256, sm, st>>>(p, n16, o); break;
    }
    case 7: bw::ring_kernel<8><<<(int)grid * 2, 256, 0, st>>>(p, n16, o); break;

    case 8: { constexpr int SB = 32768, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 9: { constexpr int SB = 8192, NS = 12; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 10: { constexpr int SB = 16384, NS = 6; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 16, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 16, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 11: { constexpr int SB = 32768, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, true><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 12: { constexpr int SB = 16384, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid * 2, 256, sm, st>>>(p, n16, o); break; }
    case 14: { constexpr int SB = 16384, NS = 6; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tmapf_kernel<SB, NS, 12>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tmapf_kernel<SB, NS, 12><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 15: { constexpr int SB = 36864, NS = 5; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tmapf_kernel<SB, NS, 9>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tmapf_kernel<SB, NS, 9><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 16: { constexpr int SB = 36864, NS = 5; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 17: { constexpr int SB = 36864, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 18: { constexpr int SB = 36864, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 2, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 2, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 19: { constexpr int SB = 36864, NS = 3; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 20: { constexpr int SB = 32768, NS = 5; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 21: { constexpr int SB = 16384, NS = 8; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 22: { constexpr int SB = 16384, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 23: { constexpr int SB = 16384, NS = 6; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 24: { constexpr int SB = 36864, NS = 2; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid * 2, 256, sm, st>>>(p, n16, o); break; }
    case 13: { constexpr int SB = 36864, NS = 3; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, true><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
  }
}

'''

CPP_SRC = r'''
#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
'''
# Programmatic dependent launch for embedders whose graph runs this kernel right after other kernels (the kernel
# waits on griddepcontrol.wait before touching their outputs). Off here: one launch per call gains nothing.
PDL = False
# Scale decode with PRMT + IMAD instead of the smem LUT; exact only when every block-scale byte of the local experts
# is a positive normal e4m3 value (0x08..0x7E). prepare() checks the actual weights and keeps the LUT build otherwise.
PRMT_SCALES = True


def _scales_prmt_exact(*sfs):
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True

_EXTS = {}
MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1")          # compile-time variant used by kernel_fn
# M <= TINY_MAX_M runs a skinny-only build with 16 warps per CTA (a job never has more than M tokens, so no fat units)
TINY_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_EPI4=0", "-DOKC_FAST1=2", "-DOKC_L2H=0", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1", "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2", "-DOKC_FINPF=1")  # bf16 WSB at NW=8 + WSBL tail (Oct 26: bs1 +2.5% / +3.5%)
TINY_MAX_M = 4
# TINY_MAX_M < M <= TINY2_MAX_M runs a second skinny-only build (empty: skipped); TINY2_MAX_M must stay <= 8
TINY2_DEFINES = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=1', '-DOKC_FINPF=1')  # bf16 WSB (Oct 26: bs8 +2.0..2.5%)
TINY2_MAX_M = 8
# TINY_MAX_M < M <= MID_MAX_M runs MID_DEFINES (empty: the main module)
MID_DEFINES = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_SPLIT=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=2', '-DOKC_FINPF=1')  # bf16 split-job MID (Oct 26): tiny-style, experts > 8 tokens split
MID_MAX_M = 16  # M 17..63 runs on the WGS MAIN build (v179: faster than the v122c MID kernel at bs32)
DIAG = False               # prepare() prints an H200 timing/diagnostic table (untimed; for development only)
DIAG_SET = "I"             # which variant set below (a copy of this file with another set runs as a second check)
_WGS_SHAPES = [32, 128, 256]
# name -> defines (all DIAG_SHAPES) or {"defines": ..., "shapes": [...]}, compiled and timed in diag mode
DIAG_VARIANT_SETS = {
    "A": {  # WGS attribution: weight stream / x stream / wgmma / decode, producer stall timers
        "main": MAIN_DEFINES,
        "wgs_dbg": {"defines": MAIN_DEFINES + ("-DOKC_DEBUG=1",), "shapes": _WGS_SHAPES},
        "wgs_nox": {"defines": MAIN_DEFINES + ("-DOKC_WGSX=16",), "shapes": _WGS_SHAPES},
        "wgs_now": {"defines": MAIN_DEFINES + ("-DOKC_WGSX=32",), "shapes": _WGS_SHAPES},
        "wgs_nomma": {"defines": MAIN_DEFINES + ("-DOKC_WGSX=1",), "shapes": _WGS_SHAPES},
        "wgs_nodq": {"defines": MAIN_DEFINES + ("-DOKC_XNODQ=1",), "shapes": _WGS_SHAPES},
    },
    "I": {  # WGS: per-warp mma.sync for small-N jobs (no warpgroup sync / descriptor / commit per step) vs wgmma
        "main": {"defines": MAIN_DEFINES, "shapes": _WGS_SHAPES},
        "wgs_mma1": {"defines": MAIN_DEFINES + ("-DOKC_WGSMMAN=1",), "shapes": _WGS_SHAPES},
        "wgs_mma2": {"defines": MAIN_DEFINES + ("-DOKC_WGSMMAN=2",), "shapes": _WGS_SHAPES},
        "wgs_mma2_dbg": {"defines": MAIN_DEFINES + ("-DOKC_WGSMMAN=2", "-DOKC_DEBUG=1"), "shapes": _WGS_SHAPES},
        "wgs_mma2_na2": {"defines": MAIN_DEFINES + ("-DOKC_WGSMMAN=2", "-DOKC_WGSMMANA=2"), "shapes": _WGS_SHAPES},
    },
    "H": {  # WGS for M <= 64: FT_T=32 frees accumulator registers (x slots 16 KB): deeper wgmma pipeline / weight ring
        "main": {"defines": MAIN_DEFINES, "shapes": [32, 128]},
        "wgs_ft32": {"defines": MAIN_DEFINES + ("-DOKC_FT_T=32",), "shapes": [32, 128]},
        "wgs_ft32_wd2": {"defines": MAIN_DEFINES + ("-DOKC_FT_T=32", "-DOKC_WGSWD=2"), "shapes": [32]},
        "wgs_ft32_gs4": {"defines": MAIN_DEFINES + ("-DOKC_FT_T=32", "-DOKC_WGSGS4N=4"), "shapes": [32]},
        "wgs_ft32_ns4": {"defines": MAIN_DEFINES + ("-DOKC_FT_T=32", "-DOKC_WGSNS=4"), "shapes": [32]},
        "wgs_ft32_ns4_wd2": {"defines": MAIN_DEFINES + ("-DOKC_FT_T=32", "-DOKC_WGSNS=4", "-DOKC_WGSWD=2"), "shapes": [32]},
    },
    "G": {  # WGS wgmma pipeline: commit-group length for small N, wait depth, no-scale ablation (bs32/128/256)
        "main": {"defines": MAIN_DEFINES, "shapes": _WGS_SHAPES},
        "wgs_gs4n2": {"defines": MAIN_DEFINES + ("-DOKC_WGSGS4N=2",), "shapes": _WGS_SHAPES},
        "wgs_wd2": {"defines": MAIN_DEFINES + ("-DOKC_WGSWD=2",), "shapes": _WGS_SHAPES},
        "wgs_gs4n2_wd2": {"defines": MAIN_DEFINES + ("-DOKC_WGSGS4N=2", "-DOKC_WGSWD=2"), "shapes": _WGS_SHAPES},
        "wgs_gs4": {"defines": MAIN_DEFINES + ("-DOKC_WGSGS=4",), "shapes": _WGS_SHAPES},
        "wgs_noscale": {"defines": MAIN_DEFINES + ("-DOKC_XNOSC=1",), "shapes": _WGS_SHAPES},
    },
    "F": {  # WGS early producer start (fixed consumer/range sync), bs32/128/256
        "main": {"defines": MAIN_DEFINES, "shapes": _WGS_SHAPES},
        "wgs_early_dbg": {"defines": MAIN_DEFINES + ("-DOKC_WGSEARLY=1", "-DOKC_DEBUG=1", "-DOKC_WGSDBG=1"), "shapes": _WGS_SHAPES},
        "wgs_early": {"defines": MAIN_DEFINES + ("-DOKC_WGSEARLY=1",), "shapes": _WGS_SHAPES},
    },
    "E": {  # WSDYN cause split (pool off / chunked claims / late slot release) + WGS early producer start
        "tiny": {"defines": TINY_DEFINES, "shapes": [1]},
        "tiny_dyn_s30": {"defines": TINY_DEFINES + ("-DOKC_WSDYN=1", "-DOKC_WSDYNS=30"), "shapes": [1]},
        "mid": {"defines": MID_DEFINES, "shapes": [16]},
        "mid_dyn_s30": {"defines": MID_DEFINES + ("-DOKC_WSDYN=1", "-DOKC_WSDYNS=30"), "shapes": [16]},
        "mid_dyn_c4": {"defines": MID_DEFINES + ("-DOKC_WSDYN=1", "-DOKC_WSDYNC=4"), "shapes": [16]},
        "mid_dyn_late": {"defines": MID_DEFINES + ("-DOKC_WSDYN=1", "-DOKC_WSDYNLATE=1"), "shapes": [16]},
        "main": {"defines": MAIN_DEFINES, "shapes": _WGS_SHAPES},
        "wgs_early": {"defines": MAIN_DEFINES + ("-DOKC_WGSEARLY=1",), "shapes": _WGS_SHAPES},
        "wgs_early_dbg": {"defines": MAIN_DEFINES + ("-DOKC_WGSEARLY=1", "-DOKC_DEBUG=1"), "shapes": _WGS_SHAPES},
    },
    "D": {  # WGS: dynamic stage claiming (WGSDYN) vs stream-K static ranges, pool size / segment length, timelines
        "main": {"defines": MAIN_DEFINES, "shapes": _WGS_SHAPES},
        "wgs_dyn": {"defines": MAIN_DEFINES + ("-DOKC_WGSDYN=1",), "shapes": _WGS_SHAPES},
        "wgs_dyn_s1": {"defines": MAIN_DEFINES + ("-DOKC_WGSDYN=1", "-DOKC_WGSDYNS=1"), "shapes": _WGS_SHAPES},
        "wgs_dyn_seg8": {"defines": MAIN_DEFINES + ("-DOKC_WGSDYN=1", "-DOKC_WGSSEG=8"), "shapes": _WGS_SHAPES},
        "wgs_dyn_dbg": {"defines": MAIN_DEFINES + ("-DOKC_WGSDYN=1", "-DOKC_DEBUG=1"), "shapes": _WGS_SHAPES},
    },
    "C": {  # tiny builds: dynamic unit claiming (WSDYN) vs static slices, pool size, timelines
        "tiny": {"defines": TINY_DEFINES, "shapes": [1]},
        "tiny_dyn": {"defines": TINY_DEFINES + ("-DOKC_WSDYN=1",), "shapes": [1]},
        "tiny_dyn_s1": {"defines": TINY_DEFINES + ("-DOKC_WSDYN=1", "-DOKC_WSDYNS=1"), "shapes": [1]},
        "tiny_dyn_dbg": {"defines": TINY_DEFINES + ("-DOKC_WSDYN=1", "-DOKC_DEBUG=1"), "shapes": [1]},
        "tiny2": {"defines": TINY2_DEFINES, "shapes": [8]},
        "tiny2_dyn": {"defines": TINY2_DEFINES + ("-DOKC_WSDYN=1",), "shapes": [8]},
        "mid": {"defines": MID_DEFINES, "shapes": [8, 16]},
        "mid_dyn": {"defines": MID_DEFINES + ("-DOKC_WSDYN=1",), "shapes": [8, 16]},
        "mid_dyn_s1": {"defines": MID_DEFINES + ("-DOKC_WSDYN=1", "-DOKC_WSDYNS=1"), "shapes": [16]},
        "mid_dyn_dbg": {"defines": MID_DEFINES + ("-DOKC_WSDYN=1", "-DOKC_DEBUG=1"), "shapes": [16]},
    },
    "B": {  # tiny builds: early slot release (WSER), ring depth, timelines
        "main": {"defines": MAIN_DEFINES, "shapes": [8, 16]},
        "tiny": {"defines": TINY_DEFINES, "shapes": [1]},
        "tiny_wser": {"defines": TINY_DEFINES + ("-DOKC_WSER=1",), "shapes": [1]},
        "tiny_dbg": {"defines": TINY_DEFINES + ("-DOKC_DEBUG=1",), "shapes": [1]},
        "tiny2": {"defines": TINY2_DEFINES, "shapes": [8]},
        "mid": {"defines": MID_DEFINES, "shapes": [8, 16]},
        "mid_wser": {"defines": MID_DEFINES + ("-DOKC_WSER=1",), "shapes": [8, 16]},
        "mid_ns4": {"defines": MID_DEFINES + ("-DOKC_NS=4",), "shapes": [8, 16]},
        "mid_dbg": {"defines": MID_DEFINES + ("-DOKC_DEBUG=1",), "shapes": [16]},
    },
}
DIAG_VARIANTS = DIAG_VARIANT_SETS[DIAG_SET]
DIAG_SHAPES = [1, 8, 16, 32, 128, 256] if DIAG_SET == "A" else _WGS_SHAPES if DIAG_SET in ("D", "F", "G", "I") else [32, 128] if DIAG_SET == "H" else [1, 16, 32, 128, 256] if DIAG_SET == "E" else [1, 8, 16]
DIAG_SEED = 1234
DIAG_BW = DIAG_SET == "A"  # also run the bandwidth microbenchmarks
DIAG_BW_MODES = (8, 16, 17, 19, 24)


ALT_SRCS = {}
MAIN_NS = 3


def _ext(defines=None):
    defines = tuple(MAIN_DEFINES if defines is None else defines)
    if DQ7 and "-DOKC_DQ7=1" not in defines:
        defines = defines + ("-DOKC_DQ7=1",)
    if defines not in _EXTS:
        src = CUDA_SRC
        defs = [d for d in defines if not d.startswith("@")]
        if torch.cuda.get_device_capability()[0] < 9:  # small-smem dev GPUs: keep the ring at 1 slot
            defs = [d for d in defs if not d.startswith("-DOKC_NS=") and not d.startswith("-DOKC_NSF=")]
        for d in defines:
            if d.startswith("@"):
                src = ALT_SRCS[d[1:]]
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        import hashlib  # short unique name: a ~190-char module name produced a .so without its PyInit symbol
        tag = hashlib.sha1("_".join(defines).encode()).hexdigest()[:16]
        _EXTS[defines] = load_inline(
            name=f"okc_moe_w4a16_v216x_{tag}_sm{arch}",
            cpp_sources=CPP_SRC,
            cuda_sources=src,
            functions=["okc_run", "okc_set_pdl"],
            extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo",
                               *([] if any(d.startswith("-DOKC_NS=") for d in defs) else [f"-DOKC_NS={MAIN_NS if major >= 9 else 1}"]),
                               f"-DOKC_FNST={4 if major >= 9 else 3}",
                               *([] if any(d.startswith("-DOKC_NSF=") for d in defs) else [f"-DOKC_NSF={3 if major >= 9 else 1}"]), *defs],
            verbose=False,
        )
        _EXTS[defines].okc_set_pdl(1 if PDL else 0)
    return _EXTS[defines]


# Bit layout of a 32-bit word holding 8 E2M1 codes for one MMA k-step of one lane: register R (0..3) is
# (h, j0) = (0,0) (1,0) (0,2) (1,2): rows g+8h, k = base + 4s + j0 (+1 for the upper bf16). Code bits (m, e0, e1, s)
# land at output bits (6, 7, 8, 15) (+16 for the upper half) after the per-register rotation used by dq4().
_REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]


# DQ7: a bit layout whose decode is 7 ALU ops + 2 IMAD.SHL per 8 weights (the kernel gets -DOKC_DQ7=1)
DQ7 = True


def _stored_pos():
    pos = {}
    for R in range(4):
        for up in range(2):
            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}  # code bit -> output bit
            for b, o in outb.items():
                if DQ7:
                    # register R reads source bit (o + d) mod 32: r0 as stored, r1 = word << 4, r2 = rotl 10,
                    # r3 = word << 6 except the e1 bits (output 8 / 24), which come from rotl 14
                    d = (0, 28, 22, 18 if b == 2 else 26)[R]
                elif R == 0:
                    d = 0
                elif R == 1:
                    d = 6
                elif R == 2:
                    d = 10
                else:
                    d = 4 if b == 0 else 28   # m via rotr 4, (e0, e1, s) via rotl 4 == rotr 28
                pos[(R, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_POS = _stored_pos()


def _pack_codes(codes, rows):
    """codes uint8 [R0, K/2] (one expert), rows: LongTensor row order (R). Returns int32 words
    laid out [rb][w][c][g][t][s] (uint4 per lane per chunk)."""
    c = codes.index_select(0, rows)
    R = c.shape[0]
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, -1)  # [R, K]
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4)  # rb, h, g, w, c, t, s, j
    n = n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)  # rb, w, c, g, t, s, h, j
    word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
    for Rg, (h, j0) in enumerate(_REG_HJ):
        for up in range(2):
            code = n[..., h, j0 + up]
            for b in range(4):
                word |= ((code >> b) & 1) << _POS[(Rg, up, b)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _pack_scales(sf, rows):
    """sf fp8 [R0, K/16] -> bytes [rb][w][g][t][c][h]."""
    s = sf.view(torch.uint8).index_select(0, rows)
    R = s.shape[0]
    nb = R // 16
    s = s.view(nb, 2, 8, 8, 8, 4)  # rb, h, g, w, c, t
    s = s.permute(0, 3, 2, 5, 4, 1)  # rb, w, g, t, c, h
    return s.contiguous().view(-1)


def _fat_order(codes, scales):
    """Packed per-expert codes (int32 [rb][w][c][lane][4]) and scales (uint8 [rb][w][lane][c][h]) -> fat order:
    [ub (256-row unit)][ks (16 k-stages of 256)][32 KB codes [rb16][cc][lane][16 B] + 4 KB scales [rb16][lane][cc][h]]."""
    nub = codes.numel() // (16 * 8 * 8 * 32 * 4)
    c = codes.view(nub, 16, 8, 2, 4, 32, 4).permute(0, 2, 3, 1, 4, 5, 6).contiguous()
    c = c.view(torch.uint8).view(nub, 16, 32768)
    s = scales.view(nub, 16, 8, 32, 2, 4, 2).permute(0, 2, 4, 1, 3, 5, 6).contiguous().view(nub, 16, 4096)
    return torch.cat([c, s], dim=2).contiguous().view(-1)


def _unit_order(codes, scales):
    """Per 16-row block: its 32 KB of codes followed by its 4 KB of scales (one TMA copy per skinny unit)."""
    nblk = codes.numel() // (8 * 8 * 32 * 4)
    c = codes.contiguous().view(torch.uint8).view(nblk, 32768)
    s = scales.contiguous().view(nblk, 4096)
    return torch.cat([c, s], dim=1).contiguous().view(-1)


def _pack_codes_nat(codes, rows):
    """Like _pack_codes but with the natural mma k order inside each 16-k step (for the wgmma fat path):
    word (rb, w, c, g, t, s) holds k = 64c + 16s + 8q + 2t + e of rows g (h=0) / g+8 (h=1)."""
    c = codes.index_select(0, rows)
    R = c.shape[0]
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, -1)  # [R, K]
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)  # rb, h, g, w, c, s, q, t, e
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)  # rb, w, c, g, t, s, h, q, e
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            for b in range(4):
                word |= ((code >> b) & 1) << _POS[(Rg, up, b)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _wgs_copy(codes, sf, rows):
    """WGS copy (RS-wgmma tiny band, moe -DOKC_WGS=1): [256-row unit][stage (16)][warpgroup q (4)][9216 B]. Warpgroup q
    owns rows 64q..64q+63 of the unit; stage st holds k16 steps st*16 + (0..15): codes [grp (4)][warp (4)][lane (32)]
    [4 words] (word (grp, j) = k16 step st*16 + grp*4 + j, natural mma k order), then scales [grp][warp][g][j][h] (the kernel's OKC_WGSSC2 layout)."""
    wn = _pack_codes_nat(codes, rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)                                    # rb16, w8, c8, g, t, s
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)   # rb16, k16 step (w8, c8, s), lane (g, t)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)                               # ub, q, warp, st, grp, j, lane
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()                   # ub, st, q, grp, warp, lane, j
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)                    # [R, 256]: one byte per row per 16 K
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)                             # ub, q, warp, h, g, st, grp, j
    s = s.permute(0, 5, 1, 6, 2, 4, 7, 3).contiguous().view(nub, 16, 4, 1024)  # ub, st, q, grp, warp, g, j, h (OKC_WGSSC2)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


# the M >= 64 build when the scale bytes rule out the PRMT decode (the WGS kernel needs it): the mma.sync kernel
MAIN_FALLBACK_DEFINES = ("-DOKC_CPF=0", "-DOKC_CPFF=0", "-DOKC_DYNK=7", "-DOKC_EARLYN=2", "-DOKC_EPI4=0", "-DOKC_FCOSTB=35",
                         "-DOKC_FCOSTBB=36", "-DOKC_FINCOL=0", "-DOKC_FPF=5")


def _main_defines(sfx):
    if not sfx and "-DOKC_WGS=1" in tuple(MAIN_DEFINES):
        return MAIN_FALLBACK_DEFINES
    return MAIN_DEFINES


def _wgs_on():
    return any("-DOKC_WGS=1" in tuple(d) for d in (MAIN_DEFINES, TINY_DEFINES, TINY2_DEFINES, MID_DEFINES))


def prepare(weights):
    import time as _s5_tm
    _s5_t0 = _s5_tm.time()
    dev = weights["w13"].device
    lo, cnt = 0, 32
    I = weights["w13"].shape[1] // 2
    H = weights["w2"].shape[1]
    assert I == 4096 and H == 4096
    assert weights["post_norm_w"].dtype == torch.bfloat16  # kept as given (TASK.md: BF16 weights stay BF16)
    assert weights["w13_gs"].dtype == torch.float32 and weights["w2_gs"].dtype == torch.float32  # stored as given
    rb = torch.arange(I // 8, device=dev)
    g = torch.arange(8, device=dev)
    rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rowsB = torch.arange(H, device=dev)
    wA, sA, wB, sB = [], [], [], []
    for e in range(lo, lo + cnt):
        wA.append(_pack_codes(weights["w13"][e], rowsA))
        sA.append(_pack_scales(weights["w13_sf"][e], rowsA))
        wB.append(_pack_codes(weights["w2"][e], rowsB))
        sB.append(_pack_scales(weights["w2_sf"][e], rowsB))
    lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()
           * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    lut = (lut | (lut << 16)).to(torch.int32)
    state = {
        "w": [torch.cat(wA), torch.cat(sA), weights["w13_gs"][lo:lo + cnt].contiguous(),
              torch.cat(wB), torch.cat(sB), weights["w2_gs"][lo:lo + cnt].contiguous(),
              lut.contiguous(), weights["post_norm_w"].contiguous(),  # bf16 as given; the kernel forms 1 + w in FP32
              torch.cat([_fat_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_fat_order(a, b) for a, b in zip(wB, sB)]),
              torch.cat([_unit_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_unit_order(a, b) for a, b in zip(wB, sB)])],
        "lo": lo, "cnt": cnt, "scratch": _make_scratch(dev),
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
    }
    if _wgs_on():  # w[12], w[13]: the WGS copies (one more copy of the weights, laid out per 64-row unit)
        state["w"].append(torch.cat([_wgs_copy(weights["w13"][e], weights["w13_sf"][e], rowsA) for e in range(lo, lo + cnt)]))
        state["w"].append(torch.cat([_wgs_copy(weights["w2"][e], weights["w2_sf"][e], rowsB) for e in range(lo, lo + cnt)]))
    prmt = PRMT_SCALES and _scales_prmt_exact(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    state["sfx"] = ("-DOKC_PRMTSC=1",) if prmt else ()
    _s5_extra = _s5_prepare(state, weights)  # (s5)
    mods = [tuple(_main_defines(state["sfx"])) + state["sfx"]]
    for d in (TINY_DEFINES, TINY2_DEFINES, MID_DEFINES):
        if d and (state["sfx"] or "-DOKC_WGS=1" not in tuple(d)):  # the WGS build needs the PRMT scale decode
            mods.append(tuple(d) + state["sfx"])
    extra = []
    if DIAG:  # the diagnostic variants compile alongside (one pool; nvcc runs in subprocesses); a variant that fails
        for v in DIAG_VARIANTS.values():  # to build only loses its column
            d = tuple(v["defines"] if isinstance(v, dict) else v) + state["sfx"]
            if d not in mods and d not in extra:
                extra.append(d)

    def _build(d):
        try:
            _ext(d)
        except Exception as ex:
            if d in mods:
                raise
            print(f"[diag] variant {d} failed to build: {str(ex)[-300:]}", flush=True)

    mods = _s5_mods(state)  # (s5) the builds kernel_fn runs (5-bit scales where repacked)
    extra = [d for d in extra + _s5_extra if d not in mods]
    import concurrent.futures
    _s5_t1 = _s5_tm.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(8, len(mods + extra))) as ex:
        list(ex.map(_build, mods + extra))
    print(f"s5: {len(mods)} + {len(extra)} builds in {_s5_tm.time() - _s5_t1:.0f}s (prepare at {_s5_tm.time() - _s5_t0:.0f}s)", flush=True)
    torch.cuda.synchronize()
    if DIAG:
        _diag(state, weights)
    if S5_SWEEP:
        try:
            _s5_sweep(state, _s5_t0)
        except Exception as ex:
            print(f"s5 sweep failed: {type(ex).__name__}: {str(ex)[:300]}", flush=True)
            if "CUDA" in str(ex) or "Accelerator" in type(ex).__name__:
                raise
        torch.cuda.synchronize()
    return state


MMAX = 384
EMAX = MMAX * 8
JMAX = 32 + EMAX // 64 + 8


def _wgs_fixf():
    """moe WGS_FIXF: stream-K fixups + doneAs after ybuf (zero between calls); unit-indexed fixup slots (JMAX * 32) only
    when a selected build uses OKC_WGSDYN, else the 160 CTA-indexed slots."""
    sets = [MAIN_DEFINES, TINY_DEFINES, TINY2_DEFINES, MID_DEFINES]
    if DIAG:
        sets += [v["defines"] if isinstance(v, dict) else v for v in DIAG_VARIANTS.values()]
    slots = JMAX * 32 if any("-DOKC_WGSDYN=1" in tuple(d) for d in sets) else 160
    return 2 * slots * 4 * 4096 + 2 * slots * 4 + 136 * 16


WGS_FIXF = _wgs_fixf()
WGS_XROWS = EMAX + 8 * (32 + EMAX // 32 + 8)  # >= moe WGS_XROWS for FT_T >= 32


def _make_scratch(dev):
    return [torch.zeros(8 + 1024 + EMAX, dtype=torch.int32, device=dev),  # counters + doneA (>= any build's JMAX) + ss copy 1
            torch.zeros(EMAX + EMAX * 4096 + WGS_FIXF, dtype=torch.float32, device=dev),
            torch.zeros((EMAX + 2 * WGS_XROWS) * 4096, dtype=torch.bfloat16, device=dev)]  # inter, then WGS xA / xB


def kernel_fn(data, state):
    cfg = data["config"]
    x = data["hidden_states"].contiguous()
    M = x.shape[0]
    assert cfg["local_start"] == state["lo"] and cfg["local_count"] == state["cnt"]
    ids = data["topk_ids"].to(torch.int32).contiguous()
    if ids.data_ptr() & 15:  # the WGS routing loads topk_ids 16 B at a time (an offset view gets an aligned copy)
        ids = ids.clone()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
    sfx = state.get("sfx", ())
    ext = _ext(_s5_defs(M, sfx if M <= MID_MAX_M else state.get("sfx_wgs", sfx)))  # (s5; mo: 17..32 on WGSREORD=0)
    for m0 in range(0, M, MMAX):
        m1 = min(M, m0 + MMAX)
        ext.okc_run(state["w"], state["scratch"], x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1],
                    state["lo"], state["cnt"], state["grid"])
    return out


# ---------------------------------------------------------------------------------------------- diagnostics
def _gen_input(bs, seed, dev):
    """Same distribution as the task's generate_input (normal dist, busiest-GPU relabel), written here."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((bs, 4096), generator=gen, device=dev).to(torch.bfloat16)
    scores = torch.rand((bs, 256), generator=gen, device=dev)
    z = torch.randn((256,), generator=gen, device=dev)
    u = torch.rand((256,), generator=gen, device=dev).clamp(min=1e-12)
    scores = scores + 0.03 * z / (-u.log()).sqrt()
    routed = scores.topk(8, dim=-1)
    ids = routed.indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=8)
    ids = (ids - 32 * pairs.argmax()) % 256
    return {"hidden_states": x, "topk_ids": ids.to(torch.int32),
            "topk_weights": (routed.values / routed.values.sum(-1, keepdim=True)).float(),
            "config": {"bs": bs, "d_hidden": 4096, "d_expert": 4096, "n_experts": 256, "local_start": 0,
                       "local_count": 32, "top_k": 8, "sharding": "ep8"}}


def _time_graph(fn, reps=40):
    dev = torch.device("cuda")
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=dev)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for _ in range(reps):
        flush.add_(1)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000.0)
    ts.sort()
    del g
    return ts[len(ts) // 2], ts[0]


def _diag_bw(state):
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major == 9 else "")
    ext = load_inline(name=f"okc_bw_v216x_sm{arch}", cpp_sources="#include <torch/extension.h>\nvoid bw_run(torch::Tensor src, torch::Tensor out, int64_t mode, int64_t grid);",
                      cuda_sources=BW_SRC, functions=["bw_run"],
                      extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
    src = state["w"][0]
    nbytes = src.numel() * src.element_size()
    out = torch.zeros(4, dtype=torch.int32, device=src.device)
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=src.device)
    names = {0: "ring16 1cta/sm", 1: "ring32 1cta/sm", 2: "occ 8cta/sm", 3: "cp.async 6x16KB", 4: "cp.async 10x16KB",
             5: "tma 6x16KB", 6: "tma 12x16KB", 7: "ring8 2cta/sm", 8: "tma 4x32KB", 9: "tma 12x8KB",
             10: "tma 6x16KB as 16x1KB", 11: "mix 4x32KB half tma", 12: "tma 4x16KB 2cta/sm", 13: "mix 3x36KB half tma",
             14: "tma 6x16KB + L2 pf 12 ahead", 15: "tma 5x36KB + L2 pf 9 ahead", 16: "tma 5x36KB",
             17: "tma 4x36KB", 18: "tma 4x36KB as 2x18KB", 19: "tma 3x36KB", 20: "tma 5x32KB", 21: "tma2 8x16KB",
             22: "tma2 4x16KB", 23: "tma2 6x16KB", 24: "tma 2x36KB 2cta/sm"}
    for mode in DIAG_BW_MODES:
        if mode >= 5 and mode != 7 and major < 9:
            continue
        ts = []
        for _ in range(5):
            flush.add_(1)
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            ext.bw_run(src, out, mode, state["grid"])
            e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1000.0)
        ts.sort()
        print(f"[diag-bw] {names[mode]:18s}: {ts[2]:8.1f} us  {nbytes / ts[2] / 1e6:6.2f} TB/s", flush=True)


def _diag(state, weights):
    """Untimed development table (DIAG): every variant in DIAG_VARIANTS is compiled (concurrently), checked against the
    shipped build on the same input (relative L2) and timed as a CUDA graph replay with a cold L2, per shape."""
    import time
    dev = weights["w13"].device
    t0 = time.time()
    if DIAG_BW:
        try:
            _diag_bw(state)
        except Exception as ex:  # diagnostics must never break the run
            print(f"[diag-bw] failed: {ex}", flush=True)
    sfx = state.get("sfx", ())
    try:  # block-scale statistics (E4M3 bytes): share of powers of two (mantissa 0), exponent span
        for nm in ("w13_sf", "w2_sf"):
            b = weights[nm][:32].contiguous().view(torch.uint8)
            pow2 = float(((b & 7) == 0).float().mean())
            ex = (b.int() >> 3) & 15
            print(f"[diag] {nm}: power-of-two scales {pow2:.3f}, exponent min/max {int(ex.min())}/{int(ex.max())}, "
                  f"bytes min/max {int(b.min()):#x}/{int(b.max()):#x}", flush=True)
    except Exception as ex:
        print(f"[diag] scale stats failed: {ex}", flush=True)
    shapes = list(DIAG_SHAPES)
    variants = {}  # name -> (defines, shapes)
    for name, v in DIAG_VARIANTS.items():
        if isinstance(v, dict):
            variants[name] = (tuple(v["defines"]) + sfx, list(v.get("shapes") or shapes))
        else:
            variants[name] = (tuple(v) + sfx, shapes)
    # compile the variants concurrently (separate extension dirs; nvcc runs in subprocesses)
    import concurrent.futures
    todo = []
    for d, _ in variants.values():
        if d not in todo and (d + (("-DOKC_DQ7=1",) if DQ7 and "-DOKC_DQ7=1" not in d else ())) not in _EXTS:
            todo.append(d)
    def _try_ext(d):
        try:
            _ext(d)
        except Exception as ex:
            print(f"[diag] variant {d} failed to build: {str(ex)[-200:]}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_try_ext, todo))
    print(f"[diag] compiled {len(todo)} extra variants in {time.time() - t0:.0f}s", flush=True)

    def _built(d):  # (an unbuilt variant only loses its column)
        return (d + (("-DOKC_DQ7=1",) if DQ7 and "-DOKC_DQ7=1" not in d else ())) in _EXTS
    for bs in shapes:
        d = _gen_input(bs, DIAG_SEED + bs, dev)
        ids = d["topk_ids"]
        touched = int(torch.unique(ids[(ids >= 0) & (ids < 32)]).numel())
        ref = kernel_fn(d, state)  # the shipped policy's output for this input
        torch.cuda.synchronize()
        row = [f"bs={bs:3d} touched={touched:2d}"]
        for name, (defs, vshapes) in variants.items():
            if bs not in vshapes or not _built(defs):
                continue
            try:
                ext = _ext(defs)
                x = d["hidden_states"]
                idt = ids.to(torch.int32).contiguous()
                tw = d["topk_weights"].float().contiguous()
                out = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)

                def fn():
                    ext.okc_run(state["w"], state["scratch"], x, idt, tw, out, 0, 32, state["grid"])

                fn()
                torch.cuda.synchronize()
                err = float((out.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-20))
                med, mn = _time_graph(fn)
                row.append(f"{name}: {med:7.1f}us ({touched * 28.31 / med:4.2f} TB/s, min {mn:6.1f}, err {err:.1e})")
            except Exception as ex:
                row.append(f"{name}: FAILED {str(ex)[:80]}")
                torch.cuda.synchronize()
        print("[diag] " + "  ".join(row), flush=True)
    # timeline of the debug variants (-DOKC_DEBUG=1): per-CTA %globaltimer stamps, min-max over CTAs
    for dbgname in [k for k, (v, _) in variants.items() if "-DOKC_DEBUG=1" in v and _built(v)]:
        defs, vshapes = variants[dbgname]
        ext = _ext(defs)
        G = state["grid"]
        dbg = torch.zeros(G * 8 + G * 8 * 4, dtype=torch.int64, device=dev)
        sc = list(state["scratch"]) + [dbg]
        names = ["start", "routed", "A done", "B done", "barrier", "final", "ranges", "gathered"]
        for bs in vshapes:
            d = _gen_input(bs, DIAG_SEED + bs, dev)
            x = d["hidden_states"]
            idt = d["topk_ids"].to(torch.int32).contiguous()
            tw = d["topk_weights"].float().contiguous()
            out = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)
            flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=dev)
            for _ in range(3):
                flush.add_(1)
                dbg.zero_()
                torch.cuda.synchronize()
                ext.okc_run(state["w"], sc, x, idt, tw, out, 0, 32, G)
                torch.cuda.synchronize()
            tt = dbg[:G * 8].view(G, 8).cpu().double()
            t00 = tt[:, 0][tt[:, 0] > 0].min()
            parts = []
            for k, n in enumerate(names):
                col = tt[:, k][tt[:, k] > 0]
                if col.numel():
                    parts.append(f"{n} {(col.min() - t00) / 1000:.1f}-{(col.max() - t00) / 1000:.1f}")
            if "-DOKC_WGS=1" in defs:  # producer stall counters (us): x gating phase A / B, phase-B stalls > 0.5 us, x-ring empty, weight-ring empty
                xs_ = dbg[G * 8:G * 12].view(G, 4).cpu().double() / 1000
                ws_ = dbg[G * 12:G * 13].cpu().double() / 1000
                parts.append(f"xgateA mean/max {xs_[:, 0].mean():.1f}/{xs_[:, 0].max():.1f}  xgateB {xs_[:, 1].mean():.1f}/{xs_[:, 1].max():.1f}"
                             f" (stalls {xs_[:, 2].mean() * 1000:.0f}/{xs_[:, 2].max() * 1000:.0f})  xring {xs_[:, 3].mean():.1f}/{xs_[:, 3].max():.1f}  wring {ws_.mean():.1f}/{ws_.max():.1f}")
            print(f"[diag] timeline {dbgname} bs={bs}: " + "  ".join(parts), flush=True)
    print(f"[diag] total {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------------------------- mo (team AkshitPareek)
# Our additions: OKC_DQ8 (lee101/openkernels' 8-op E2M1 decode, Apache-2.0, https://github.com/lee101/openkernels
# docs/fp4_dequant_survey.md; needs the _MO_POS8 repack; MO_KFN_DQ8 puts kernel_fn on it), a 17..32-token WGS build
# with WGSREORD=0 (MO_MAIN32), and a prepare()-time A/B sweep (MO_SWEEP, judge checks only): CUDA graph replays after
# an L2 flush on the task's routings and on decode-layer-like (agentic, hot-expert) routings. The experiment variants
# (OKC_L2ROT, OKC_WGSXD, OKC_WGSFINR, OKC_CPFB) need mo_patch.apply(src, exp=True); all lost (NOTES_mo.md).
MO_SWEEP = False
MO_MAIN32 = True  # (mo) kernel_fn: 17..32 tokens on a WGS build with WGSREORD=0 (board checks 5/6: -0.7..-1.1%)
MO_DEADLINE = 285


def _mo_pos8():
    pos = {}
    for R in range(4):
        for up in range(2):
            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
            for b, o in outb.items():
                d = (0, 22, 19, (30, 25, 25, 20)[b])[R]  # DQ8 (mo_dq8_cpucheck.py: same registers as DQ7)
                pos[(R, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_MO_POS8 = _mo_pos8()
_MO_DQ8 = ("-DOKC_DQ8=1",)
_MO_V = {  # name -> (defines without sfx, weights set)
    "main": (MAIN_DEFINES, "w"), "main_dq8": (MAIN_DEFINES + _MO_DQ8, "w8"),
    "finr1": (MAIN_DEFINES + _MO_DQ8 + ("-DOKC_WGSFINR=1",), "w8"),
    "finr2": (MAIN_DEFINES + _MO_DQ8 + ("-DOKC_WGSFINR=2",), "w8"),
    "reord0": (MAIN_DEFINES + _MO_DQ8 + ("-DOKC_WGSREORD=0",), "w8"),
    "finr1_r0": (MAIN_DEFINES + _MO_DQ8 + ("-DOKC_WGSFINR=1", "-DOKC_WGSREORD=0"), "w8"),
    "finr1_dbg": (MAIN_DEFINES + _MO_DQ8 + ("-DOKC_WGSFINR=1", "-DOKC_DEBUG=1"), "w8"),
}
# decode-layer routings seen on the judge (local routes / distinct experts / hottest), from the mx in-layer sweeps
_MO_DEC = {
    8: [(15, 7, 4), (14, 5, 6), (13, 8, 3), (17, 6, 7), (11, 5, 5), (16, 8, 5), (13, 6, 6), (21, 8, 6)],
    16: [(28, 10, 12), (32, 7, 15), (32, 8, 11), (29, 5, 14), (29, 7, 12), (31, 4, 15), (29, 12, 11), (25, 8, 13),
         (27, 9, 12), (39, 8, 14), (33, 10, 10), (30, 7, 13), (27, 7, 7), (31, 8, 13)],
    128: [(210, 19, 59), (219, 21, 60), (198, 18, 51), (191, 17, 52), (220, 18, 57), (201, 19, 57), (187, 21, 67),
          (199, 20, 51)] * 2,
    256: [(382, 21, 102), (416, 22, 115), (437, 19, 121), (417, 21, 112), (434, 19, 119), (415, 20, 118),
          (413, 21, 97), (410, 20, 122), (430, 21, 105), (417, 22, 101), (382, 23, 93), (424, 18, 97), (436, 22, 109),
          (421, 21, 101)],
    32: [(53, 5, 27), (59, 6, 30), (58, 7, 29), (58, 6, 28), (54, 10, 23), (63, 11, 21), (55, 9, 19), (61, 7, 24),
         (64, 8, 22), (56, 10, 15), (67, 10, 19), (57, 9, 12), (60, 9, 22), (56, 8, 19)],
}
_MO_SETS = {  # pass -> (kind, T) -> variants (first = reference), or a debug build's timeline pass
    1: {("d", 128): ["main", "main_dq8"], ("d", 256): ["main", "main_dq8"], ("b", 256): ["main", "main_dq8"],
        ("b", 128): ["main", "main_dq8"], ("d", 32): ["main", "main_dq8", "reord0"]},
    2: {}, 3: {}, 4: {},
}
_MO_TL_CASES = []


def _mo_wlist(weights, dev):
    """the w list as prepare() builds it, packed with the module's current _POS"""
    lo, cnt = 0, 32
    I, H = 4096, 4096
    rb = torch.arange(I // 8, device=dev)
    g = torch.arange(8, device=dev)
    rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rowsB = torch.arange(H, device=dev)
    wA, sA, wB, sB = [], [], [], []
    for e in range(lo, lo + cnt):
        wA.append(_pack_codes(weights["w13"][e], rowsA))
        sA.append(_pack_scales(weights["w13_sf"][e], rowsA))
        wB.append(_pack_codes(weights["w2"][e], rowsB))
        sB.append(_pack_scales(weights["w2_sf"][e], rowsB))
    lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()
           * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    lut = (lut | (lut << 16)).to(torch.int32)
    w = [torch.cat(wA), torch.cat(sA), weights["w13_gs"][lo:lo + cnt].contiguous(),
         torch.cat(wB), torch.cat(sB), weights["w2_gs"][lo:lo + cnt].contiguous(),
         lut.contiguous(), weights["post_norm_w"].contiguous(),
         torch.cat([_fat_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_fat_order(a, b) for a, b in zip(wB, sB)]),
         torch.cat([_unit_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_unit_order(a, b) for a, b in zip(wB, sB)])]
    w.append(torch.cat([_wgs_copy(weights["w13"][e], weights["w13_sf"][e], rowsA) for e in range(lo, lo + cnt)]))
    w.append(torch.cat([_wgs_copy(weights["w2"][e], weights["w2_sf"][e], rowsB) for e in range(lo, lo + cnt)]))
    return w


def _mo_extra_defines(sfx):
    used = set()
    for v in _MO_SETS.values():
        if isinstance(v, str):
            used.add(v)
        else:
            for names in v.values():
                used.update(names)
    return [tuple(_MO_V[n][0]) + sfx for n in _MO_V if n in used]


def _mo_dec_input(T, tup, seed, dev):
    """decode-layer-like routing: tup = (local routes, distinct local experts, hottest expert's tokens)"""
    import random
    rng = random.Random(seed)
    r, e, h = tup
    h = min(h, T)
    rest = max(r - h, e - 1)
    w = [rng.uniform(0.6, 1.4) * 0.62 ** i for i in range(e - 1)]
    cnt = [1] * (e - 1)
    extra = rest - (e - 1)
    for _ in range(extra):  # weighted fill, capped at h
        k = rng.choices(range(e - 1), weights=[wi if cnt[i] < h else 0.0 for i, wi in enumerate(w)])[0]
        cnt[k] += 1
    counts = [h] + sorted(cnt, reverse=True)
    experts = rng.sample(range(32), e)
    nloc = [0] * T
    ids = [[] for _ in range(T)]
    for ex, c in zip(experts, counts):
        toks = sorted(range(T), key=lambda t: (nloc[t] >= 8, nloc[t] + rng.random() * 0.5))[:c]
        for t in toks:
            ids[t].append(ex)
            nloc[t] += 1
    rows = []
    for t in range(T):
        far = rng.sample(range(32, 256), 8 - len(ids[t]))
        row = ids[t] + far
        rng.shuffle(row)
        rows.append(row)
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((T, 4096), generator=gen, device=dev).to(torch.bfloat16)
    tw = torch.rand((T, 8), generator=gen, device=dev) + 0.1
    tw = (tw / tw.sum(-1, keepdim=True)).float()
    info = f"r{sum(counts)}/e{e}/" + ",".join(str(c) for c in counts[:4])
    return {"hidden_states": x, "topk_ids": torch.tensor(rows, dtype=torch.int32, device=dev), "topk_weights": tw,
            "config": {"bs": T, "local_start": 0, "local_count": 32}}, info


def _mo_case(kind, T, s, dev):
    if kind == "b":
        d = _gen_input(T, 7100 + 31 * s + T, dev)
        ids = d["topk_ids"]
        loc = ids[(ids >= 0) & (ids < 32)].long()
        c = torch.bincount(loc, minlength=32)
        return d, f"r{int(c.sum())}/e{int((c > 0).sum())}/h{int(c.max())}"
    return _mo_dec_input(T, _MO_DEC[T][s], 8800 + 13 * s + T, dev)


def _mo_timeline(state, name, dev, sfx):
    """-DOKC_DEBUG=1 build: per-CTA %globaltimer stamps (us from the earliest start; min / median / max over CTAs) and
    Madhavan's x producer stall counters (phase-A x gating, phase-B gating, x-ring waits; mean / max)"""
    defs, wk = _MO_V[name]
    try:
        ext = _ext(tuple(defs) + sfx)
    except Exception as ex:
        print(f"mo tl {name}: FAILED {str(ex)[:120]}", flush=True)
        return
    G = state["grid"]
    dbg = torch.zeros(G * 8 + G * 8 * 4, dtype=torch.int64, device=dev)
    sc = list(state["scratch"]) + [dbg]
    flush = torch.empty(64 * 2**20, dtype=torch.float32, device=dev).fill_(1.0)
    names = ["start", "routed", "Adone", "Bdone", "barrier", "final", "ranges", "gathered"]
    for kind, T, s in _MO_TL_CASES:
        d, info = _mo_case(kind, T, s, dev)
        x = d["hidden_states"].contiguous()
        idt = d["topk_ids"].to(torch.int32).contiguous()
        tw = d["topk_weights"].float().contiguous()
        out = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)
        rows = []
        for _ in range(3):
            flush.sum()
            dbg.zero_()
            ext.okc_run(state[wk], sc, x, idt, tw, out, 0, 32, G)
            torch.cuda.synchronize()
            rows.append(dbg.clone())
        tt = torch.stack([r[:G * 8].view(G, 8) for r in rows]).cpu().double()  # [3, G, 8]
        parts = []
        for k in (7, 2, 3, 4, 5):
            v = []
            for r in range(3):
                t0 = tt[r, :, 0][tt[r, :, 0] > 0].min()
                col = tt[r, :, k][tt[r, :, k] > 0]
                if col.numel():
                    v.append(((col - t0) / 1000).sort().values)
            if v:
                c = v[len(v) // 2]
                parts.append(f"{names[k]} {c[0]:.1f}/{c[len(c) // 2]:.1f}/{c[-1]:.1f}")
        r1 = tt[1]
        t01 = r1[:, 0][r1[:, 0] > 0].min()
        dec = []
        for q in range(6):  # CTA sixths (stage ranges run in job order: the job table is fat jobs first, expert order)
            sl = r1[q * G // 6:(q + 1) * G // 6]
            dec.append(f"{(sl[:, 2].median() - t01) / 1000:.0f}/{(sl[:, 3].median() - t01) / 1000:.0f}")
        parts.append("A/B by sixth " + " ".join(dec))
        xs_ = rows[1][G * 8:G * 12].view(G, 4).cpu().double() / 1000
        parts.append(f"xgA {xs_[:, 0].mean():.1f}/{xs_[:, 0].max():.1f} xgB {xs_[:, 1].mean():.1f}/{xs_[:, 1].max():.1f} "
                     f"xr {xs_[:, 3].mean():.1f}/{xs_[:, 3].max():.1f}")
        print(f"mo tl {name} {kind}{T} s{s} {info}: " + " ".join(parts), flush=True)


def _mo_sweep(state, weights, t0):
    import math
    import time
    dev = weights["w13"].device
    sfx = state.get("sfx", ())
    if not sfx:
        print("mo: no PRMT scales, sweep skipped", flush=True)
        return
    g0 = globals()
    old = g0["_POS"]
    g0["_POS"] = _MO_POS8
    try:
        state["w8"] = _mo_wlist(weights, dev)
    finally:
        g0["_POS"] = old
    torch.cuda.synchronize()
    print(f"mo: dq8 repack done at {time.time() - t0:.0f}s", flush=True)
    flush = torch.empty(64 * 2**20, dtype=torch.float32, device=dev).fill_(1.0)
    acc = {}
    bad = set()
    cases = []
    for ps in (1, 2, 3, 4):
        if isinstance(_MO_SETS[ps], str):
            cases.append((ps, "tl", 0, 0))
            continue
        cl = []
        for s in range(6):
            for T in (1, 8, 16, 32, 128, 256):
                cl.append(("b", T, s))
        for T, tups in _MO_DEC.items():
            for i in range(len(tups)):
                cl.append(("d", T, i))
        cl = [c for c in cl if (c[0], c[1]) in _MO_SETS[ps]]
        cl.sort(key=lambda c: (c[2], c[0], c[1]))  # interleave so a deadline cut keeps every group sampled
        cases += [(ps,) + c for c in cl]
    for ps, kind, T, s in cases:
        if kind == "tl":
            if time.time() - t0 < MO_DEADLINE:
                _mo_timeline(state, _MO_SETS[ps], dev, sfx)
            continue
        if time.time() - t0 > MO_DEADLINE:
            print("mo: out of time", flush=True)
            break
        d, info = _mo_case(kind, T, s, dev)
        x = d["hidden_states"].contiguous()
        idt = d["topk_ids"].to(torch.int32).contiguous()
        tw = d["topk_weights"].float().contiguous()
        names, graphs, outs, errs = [], [], [], []
        ref = None
        for v in _MO_SETS[ps][(kind, T)]:
            if v in bad:
                continue
            defs, wk = _MO_V[v]
            try:
                ext = _ext(tuple(defs) + sfx)
                out = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)

                def fn(ext=ext, out=out, wk=wk):
                    ext.okc_run(state[wk], state["scratch"], x, idt, tw, out, 0, 32, state["grid"])

                fn()
                fn()
                torch.cuda.synchronize()
                if ref is None:
                    ref = out.float().clone()
                    err = 0.0
                else:
                    err = float((out.float() - ref).norm() / ref.norm().clamp(min=1e-20))
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    fn()
                torch.cuda.synchronize()
            except Exception as ex:
                print(f"mo {v}: FAILED {type(ex).__name__}: {str(ex)[:150]}", flush=True)
                bad.add(v)
                torch.cuda.synchronize()
                continue
            names.append(v)
            graphs.append(g)
            outs.append(out)
            errs.append(err)
        times = [[] for _ in graphs]
        for _ in range(3):
            for i, g in enumerate(graphs):
                st = [torch.cuda.Event(enable_timing=True) for _ in range(15)]
                en = [torch.cuda.Event(enable_timing=True) for _ in range(15)]
                for r in range(15):
                    flush.sum()
                    st[r].record()
                    g.replay()
                    en[r].record()
                torch.cuda.synchronize()
                times[i] += [a.elapsed_time(b) * 1000 for a, b in zip(st, en)]
        us = [sorted(t)[len(t) // 2] for t in times]
        cells = []
        for n, u, e in zip(names, us, errs):
            flag = "" if e < 1e-3 or n.endswith("noload") else f"!{e:.0e}"
            cells.append(f"{n}={u:.1f}{flag}")
            if e >= 1e-3 and not n.endswith("noload"):
                bad.add(n)
        if True:
            print(f"mo p{ps} {kind}{T} s{s} {info}: " + " ".join(cells), flush=True)
        if names:
            for n, u in zip(names, us):
                acc.setdefault((ps, kind, T, n), []).append(math.log(u / us[0]))
        del graphs
    rows = {}
    for (ps, kind, T, n), v in acc.items():
        rows.setdefault((ps, kind, T), []).append(f"{n}={math.exp(sum(v) / len(v)):.4f}[{len(v)}]")
    for k in sorted(rows):
        print(f"mo sum p{k[0]} {k[1]}{k[2]}: " + " ".join(rows[k]), flush=True)
    print(f"mo: sweep done at {time.time() - t0:.0f}s; bad={sorted(bad)}", flush=True)
    state.pop("w8", None)
    torch.cuda.empty_cache()


# (mo) kernel_fn on the DQ8 decode: every build gets -DOKC_DQ8=1 and prepare() packs with the DQ8 table
MO_KFN_DQ8 = True
if MO_KFN_DQ8:
    _POS = _MO_POS8
    TINY_DEFINES = tuple(TINY_DEFINES) + ("-DOKC_DQ8=1",)
    TINY2_DEFINES = tuple(TINY2_DEFINES) + ("-DOKC_DQ8=1",)
    MID_DEFINES = tuple(MID_DEFINES) + ("-DOKC_DQ8=1",)
    MAIN_DEFINES = tuple(MAIN_DEFINES) + ("-DOKC_DQ8=1",)
    MAIN_FALLBACK_DEFINES = tuple(MAIN_FALLBACK_DEFINES) + ("-DOKC_DQ8=1",)


# ---------------------------------------------------------------------------------------------- s5 (team AkshitPareek)
# Our addition: lossless 5-bit block-scale codes (OKC_S5, muse_decode_layer/rewrite/s5_patch.py) in the skinny-unit and
# WGS weight copies: every lane group of scales stored as a 5-bit base + 5-bit offsets, three row pairs per 32-bit word
# (35 KB instead of 36 KB per unit / stage). prepare() repacks after checking that every group fits and keeps the 8-bit
# copies and builds otherwise (held-out weights, wide scales). S5_SWEEP (judge checks only) times the 8-bit and the
# 5-bit builds paired (CUDA graph replays after an L2 flush) on the task's and on decode-layer-like routings.
S5_ON = True
S5_SKINNY_ONLY = True  # (s5) only the skinny builds (M <= 16) on 5-bit scales; the WGS builds keep the 8-bit copies
S5_SWEEP = False
S5_DEADLINE = 280
S5_LD = 2
S5_REPS = 3
# decode-layer-like routings at T = 1 (local routes / distinct experts / hottest): the busiest 32-expert group of 8 routes
_S5_DEC1 = [(1, 1, 1), (2, 2, 1), (2, 2, 1), (3, 3, 1), (1, 1, 1), (2, 2, 1), (4, 4, 1), (2, 2, 1), (3, 3, 1), (2, 2, 1)]
def _s5_groups(pairs, b0):
    """(s5) pairs int64 [..., P, 2] of e4m3 codes -> (base - b0 [...], offsets [..., P, 2], ok): base = min(group min,
    b0 + 31), every offset 0..31 (the kernel adds base * 16 + 0x5C00 back: the PRMT decode's exact bits)"""
    mn = pairs.amin((-1, -2))
    mx = pairs.amax((-1, -2))
    base = torch.clamp(mn, max=b0 + 31)
    ok = bool((mn >= b0).all()) and bool((mx - base <= 31).all())
    return base - b0, pairs - base[..., None, None], ok

def _s5_words(slots):
    """(s5) slots int64 [..., 3 W, 2] (5-bit rows a / b) -> int32 [..., W]: slot k of a word at bits 5k / 16 + 5k"""
    s = slots.reshape(*slots.shape[:-2], slots.shape[-2] // 3, 3, 2)
    w = torch.zeros(s.shape[:-2], dtype=torch.int64, device=s.device)
    for k in range(3):
        w |= (s[..., k, 0] << (5 * k)) | (s[..., k, 1] << (16 + 5 * k))
    return w.to(torch.int32)

def _s5_unit(u, b0):
    """(s5) unit-order copy (36864 B per 16-row block: 32 KB codes | 4 KB scales [warp][lane][chunk c][row g / g+8]) ->
    35840 B units: codes | per warp [lane][words 0, 1] + [lane][word 2]; lane slots 0..7 = chunk c, slot 8 = base"""
    U = u.view(torch.uint8).view(-1, 36864)
    nb = U.shape[0]
    pairs = U[:, 32768:].reshape(nb, 8, 32, 8, 2).to(torch.int64)
    bp, idx, ok = _s5_groups(pairs, b0)
    slots = torch.cat([idx, bp[..., None, None].expand(nb, 8, 32, 1, 2)], dim=3)
    w = _s5_words(slots)  # [nb, 8, 32, 3]
    sc = torch.cat([w[..., :2].reshape(nb, 8, 64), w[..., 2]], dim=2).contiguous().view(torch.uint8).view(nb, 3072)
    return torch.cat([U[:, :32768], sc], dim=1).contiguous().view(-1), ok

def _s5_wgs(n, b0):
    """(s5) WGS copy (per stage and warpgroup 9216 B: 8 KB codes | 1 KB scales [lg][wp][g][js][row g / g+8]) -> 8960 B
    pieces: codes | [wp][g][6 words]; slot 0 = base, slot 1 + 4 lg + js = the pair of k16 step (lg, js), slot 17 spare"""
    N = n.view(torch.uint8).view(-1, 9216)
    npc = N.shape[0]
    pairs = N[:, 8192:].reshape(npc, 4, 4, 8, 4, 2).permute(0, 2, 3, 1, 4, 5).reshape(npc, 4, 8, 16, 2).to(torch.int64)
    bp, idx, ok = _s5_groups(pairs, b0)
    bs = bp[..., None, None].expand(npc, 4, 8, 1, 2)
    w = _s5_words(torch.cat([bs, idx, bs], dim=3))  # [npc, 4, 8, 6]
    sc = w.contiguous().view(torch.uint8).view(npc, 768)
    return torch.cat([N[:, :8192], sc], dim=1).contiguous().view(-1), ok


def _s5_defs(M, sfx):
    """the build kernel_fn runs for M tokens with the given suffix"""
    if TINY_DEFINES and M <= TINY_MAX_M:
        return tuple(TINY_DEFINES) + sfx
    if TINY2_DEFINES and M <= TINY2_MAX_M and (sfx or "-DOKC_WGS=1" not in tuple(TINY2_DEFINES)):
        return tuple(TINY2_DEFINES) + sfx
    if MID_DEFINES and M <= MID_MAX_M:
        return tuple(MID_DEFINES) + sfx
    if MO_MAIN32 and sfx and M <= 32:
        return tuple(MAIN_DEFINES) + ("-DOKC_WGSREORD=0",) + sfx
    return tuple(_main_defines(sfx)) + sfx


def _s5_prepare(state, weights):
    """(s5) repack state["w"]'s skinny-unit (10, 11) and WGS (12, 13) copies; state["sfx"] gets the S5 defines (and
    state["sfx_wgs"] the WGS builds' own suffix when S5_SKINNY_ONLY). Returns the extra (8-bit) builds the sweep needs."""
    import time
    t = time.time()
    if not S5_ON or "-DOKC_PRMTSC=1" not in state["sfx"] or len(state["w"]) < 14:
        print("s5: off (no PRMT scales or no WGS copies)", flush=True)
        return []
    lo, cnt = state["lo"], state["cnt"]
    sfs = (weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    b0 = min(int(sf.contiguous().view(torch.uint8).min()) for sf in sfs)
    new, ok = [], True
    for i in (10, 11):
        tt, o = _s5_unit(state["w"][i], b0)
        new.append(tt)
        ok = ok and o
    for i in (12, 13):
        if S5_SKINNY_ONLY:
            new.append(state["w"][i])
            continue
        tt, o = _s5_wgs(state["w"][i], b0)
        new.append(tt)
        ok = ok and o
    torch.cuda.synchronize()
    print(f"s5: repack b0=0x{b0:02x} {'ok' if ok else 'DOES NOT FIT: 8-bit builds'} in {time.time() - t:.1f}s", flush=True)
    if not ok:
        return []
    base_w, base_sfx = list(state["w"]), state["sfx"]
    state["w"] = list(state["w"][:10]) + new + list(state["w"][14:])
    state["sfx"] = base_sfx + ("-DOKC_S5=1", f"-DOKC_S5B0={b0}", f"-DOKC_S5LD={S5_LD}")
    if S5_SKINNY_ONLY:
        state["sfx_wgs"] = base_sfx
    extra = []
    if S5_SWEEP:
        state["s5_base"] = (base_w, base_sfx)
        for M in (1, 8, 16, 32, 128):
            d = _s5_defs(M, base_sfx)
            if d not in extra:
                extra.append(d)
    return extra


def _s5_sweep(state, t0):
    import math
    import time
    if "s5_base" not in state:
        print("s5: sweep skipped (no 5-bit state)", flush=True)
        return
    dev = state["w"][0].device
    base_w, base_sfx = state["s5_base"]
    s5_sfx = state["sfx"]
    flush = torch.empty(64 * 2**20, dtype=torch.float32, device=dev).fill_(1.0)
    cases = []
    for rep in range(S5_REPS):  # (rep: fresh routings / x for the same decode-like shape tuples)
        for s in range(16):
            for T in (1, 8, 16, 32, 128, 256):
                cases.append(("b", T, s + 16 * rep, rep))
                tups = _S5_DEC1 if T == 1 else _MO_DEC[T]
                if s < len(tups):
                    cases.append(("d", T, s, rep))
    acc, errs, bad = {}, {}, False
    for kind, T, s, rep in cases:
        if time.time() - t0 > S5_DEADLINE:
            print("s5: out of time", flush=True)
            break
        if kind == "b":
            d, info = _mo_case(kind, T, s, dev)
        else:
            d, info = _mo_dec_input(T, (_S5_DEC1 if T == 1 else _MO_DEC[T])[s], 8800 + 13 * s + T + 1000 * rep, dev)
        x = d["hidden_states"].contiguous()
        idt = d["topk_ids"].to(torch.int32).contiguous()
        tw = d["topk_weights"].float().contiguous()
        graphs, outs = [], []
        for w, sfx in ((base_w, base_sfx), (state["w"], s5_sfx)):
            if sfx is s5_sfx and S5_SKINNY_ONLY and T > MID_MAX_M:
                sfx = state.get("sfx_wgs", sfx)
            ext = _ext(_s5_defs(T, sfx))
            out = torch.empty((T, 4096), dtype=torch.bfloat16, device=dev)

            def fn(ext=ext, out=out, w=w):
                ext.okc_run(w, state["scratch"], x, idt, tw, out, 0, 32, state["grid"])

            fn()
            fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            torch.cuda.synchronize()
            graphs.append(g)
            outs.append(out)
        a, b = outs[0].float(), outs[1].float()
        err = float((b - a).norm() / a.norm().clamp(min=1e-20))
        neq = int((outs[0].view(torch.int16) != outs[1].view(torch.int16)).sum())
        errs.setdefault((kind, T), []).append((err, neq))
        if err > 1e-3:
            bad = True
        times = [[] for _ in graphs]
        for _ in range(3):
            for i, g in enumerate(graphs):
                st = [torch.cuda.Event(enable_timing=True) for _ in range(15)]
                en = [torch.cuda.Event(enable_timing=True) for _ in range(15)]
                for r in range(15):
                    flush.sum()
                    st[r].record()
                    g.replay()
                    en[r].record()
                torch.cuda.synchronize()
                times[i] += [p.elapsed_time(q) * 1000 for p, q in zip(st, en)]
        us = [sorted(tm)[len(tm) // 2] for tm in times]
        print(f"s5 {kind}{T} s{s}r{rep} {info}: base={us[0]:.1f} s5={us[1]:.1f} ({us[1] / us[0]:.4f}) err={err:.1e} neq={neq}",
              flush=True)
        acc.setdefault((kind, T), []).append(math.log(us[1] / us[0]))
        del graphs
    for k in sorted(acc):
        v = acc[k]
        e = errs[k]
        print(f"s5 sum {k[0]}{k[1]}: s5/base={math.exp(sum(v) / len(v)):.4f} [{sum(x < 0 for x in v)}/{len(v)} faster] "
              f"maxerr={max(x[0] for x in e):.1e} bitwise-equal {sum(x[1] == 0 for x in e)}/{len(e)}", flush=True)
    print(f"s5: sweep done at {time.time() - t0:.0f}s{' BAD OUTPUT' if bad else ''}", flush=True)
    state.pop("s5_base", None)
    torch.cuda.empty_cache()


def _s5_mods(state):
    """the builds kernel_fn runs (5-bit suffix where repacked)"""
    out = []
    for M in (1, 8, 16, 32, 128):
        sfx = state["sfx"] if M <= MID_MAX_M else state.get("sfx_wgs", state["sfx"])
        d = _s5_defs(M, sfx)
        if d not in out:
            out.append(d)
    return out


# ---------------------------------------------------------------------------------------------- lk source
# _lk_MO_CU: vjeux's okc::moe_fused + our patches (header notice inside). Host below: adapted from vjeux's
# muse_moe_w4a16.py (Apache-2.0), see its notice.
_lk_MO_CU = r'''// (mg3) team AkshitPareek, rewrite/mg3_patch.py: OKC_MGNORM (the pre-expert RMSNorm folded into the MID / main32
// x loads from the raw pooler output + per-CTA ss partials; OKC_MGNORM2: rs in the phase-A epilogue on
// x = bf16(p * nw); switches off = sw_moe.cu's code)
// (mg) team AkshitPareek, rewrite/mg_patch.py: OKC_MGWSI (dedicated ring-issuer warp in the skinny WS builds, after
// keell0renz/muse-open-kernel-challenge OKC_WSI, Apache-2.0; switch off = sb_moe.cu's code)
// Third-party code: this file is vjeux's MoE kernel (okc::moe_fused) from https://github.com/vjeux/okc-2026,
// muse_moe_w4a16.py (v216x). Copyright (c) vjeux. Licensed under the Apache License, Version 2.0
// (http://www.apache.org/licenses/LICENSE-2.0); used here under that license, with attribution.
// Modifications by team AkshitPareek: Params.lo_ptr (the first local expert is read on the device from the
// decode layer's local_start tensor instead of a host integer) and okc_run taking that tensor.
// More modifications by team AkshitPareek (rewrite/mo_patch.py, marked (mo)): OKC_DQ8, an 8-op E2M1 decode
// after lee101/openkernels (Apache-2.0, https://github.com/lee101/openkernels), with its host repack table.
// (bf) team AkshitPareek, rewrite/bf_patch.py: OKC_BF / OKC_BFTRIG, the final pass without the grid barrier
// (per-job arrival counters, launch-alternating flag copies), after the structure of FlashInfer's MonoMoE
// (Apache-2.0, https://github.com/flashinfer-ai/flashinfer csrc/fused_moe/monomoe). Off by default.
// More modifications by team AkshitPareek (rewrite/s5_patch.py, marked (s5)): OKC_S5, lossless 5-bit
// block-scale codes (base + offset per lane group) in the skinny-unit and WGS copies.
// (sx) team AkshitPareek, rewrite/sx_patch.py: OKC_SXEW / SXDX / SXREL, the WGS build's start-up (producers
// start after the stage ranges, the first x stages straight from x, the gather's release off the consumers'
// path). Off by default.
// (m1) team AkshitPareek, rewrite/m1_patch.py: OKC_WSH0 (WS helper = hardware warp 0) and OKC_M1EPI (phase-B
// epilogue statement order), re-implemented after Madhavan113/kerneloptimizer (Apache-2.0). Off by default.
// (hx) team AkshitPareek, rewrite/hx_patch.py apply_tab: OKC_HXTAB selects alternative compiled WGS cost tables
// (the 17..32-token build uses table 1, fit on per-CTA timelines at T=32). Default 0 = the original tables.
// (dk) team AkshitPareek, rewrite/dk_patch.py: OKC_DK1 (32-bit WGS x-descriptor advance), OKC_DK2 (relaxed flag
// polls + one acquire load), OKC_DK3 (WGS scale decode from a nibble-aligned 6-bit scale layout). Off by default.
// (m23) team AkshitPareek, rewrite/m23_patch.py: + dk's OKC_DK1/2/3 switches (all off by default; DK3=2 used on
// the WGS main build). An OKC_FT_T=32 build changes JMAX and the scratch layout: give it its own scratch (NOTES_m23.md).

// muse_moe_w4a16 v2: one persistent kernel: routing prologue, GEMM1+SwiGLU, GEMM2+norm stats, final norm/sum.
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#ifndef OKC_DEBUG
#define OKC_DEBUG 0
#endif
#ifndef OKC_NS
#define OKC_NS 4
#endif
#ifndef OKC_FNST
#define OKC_FNST 4
#endif
#ifndef OKC_USE_TMA
#define OKC_USE_TMA 1
#endif
#ifndef OKC_TWOACC
#define OKC_TWOACC 1
#endif
#ifndef OKC_NACC
#define OKC_NACC 2
#endif
#ifndef OKC_BEPI
#define OKC_BEPI 0
#endif
#ifndef OKC_FPF
#define OKC_FPF 4
#endif
#ifndef OKC_RLOAD
#define OKC_RLOAD 1  // routing: all topk_ids loads issued before the smem stores
#endif
#ifndef OKC_SKSC2
#define OKC_SKSC2 0  // skinny dequant: one scale build per row pair, HMUL2 half broadcasts (MID: +0.8% at bs16 with
                     // OKC_FTSC2; the TINY builds measured -0.5%, so off by default)
#endif
#ifndef OKC_FTSC2
#define OKC_FTSC2 0  // fat dequant (WGALU scales): HMUL2 half broadcasts instead of byte_perm duplicates
#endif
#ifndef OKC_F1EARLY
#define OKC_F1EARLY 1  // tiny builds: FAST1 warp issues its topk loads before lane 0's barrier inits
#endif
#ifndef OKC_WGSFINSS
#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)
#endif
#ifndef OKC_DK1
#define OKC_DK1 0  // (dk) WGS: x descriptor advanced in its low 32-bit word only
#endif
#ifndef OKC_DK2
#define OKC_DK2 0  // (dk) flag polls: relaxed loads, then one acquire load (1) / one fence.acq_rel (2)
#endif
#ifndef OKC_DK3
#define OKC_DK3 0  // (dk) WGS scales in the nibble-aligned 6-bit layout (host: dk_host.dk_wgs_scales); 2: odd step by SHF
#endif
#ifndef OKC_KPERM
#define OKC_KPERM 0  // (ag) WGS: K permuted inside every 256-K stage so lane t's columns of k16 step j in all four load groups
                     // are scale block 4 t + j: one 8-byte scale load + 4 scale builds per stage instead of 4 + 16 (KPERM3
                     // after alygg77/okc-muse-spark-kernels, Apache-2.0; host: ag_kp_host.py; needs DK3 or WGSSC2, GATHB)
#endif
#ifndef OKC_WGSDESC0
#define OKC_WGSDESC0 1  // WGS: x descriptor / code pointer from a per-segment slot-0 base + slot offset
#endif
#ifndef OKC_WGSSC2
#define OKC_WGSSC2 1  // WGS: scale layout [j][h] (template_v34 _wgs_copy) and one scale build per k16 step
#endif
#ifndef OKC_FINCOL
#define OKC_FINCOL 1
#endif
#ifndef OKC_WGMIN
#define OKC_WGMIN 9
#endif
#ifndef OKC_WGALU
#define OKC_WGALU 1
#endif
#ifndef OKC_XPRE
#define OKC_XPRE 1
#endif
#ifndef OKC_PROBE
#define OKC_PROBE 0
#endif
#ifndef OKC_EPI4
#define OKC_EPI4 1
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define FAST1_ARCH 1
#else
#define FAST1_ARCH 0
#endif
#ifndef OKC_FAST1
#define OKC_FAST1 3
#endif
#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY && FAST1_ARCH && OKC_USE_TMA)
#ifndef OKC_CPFF
#define OKC_CPFF 1
#endif
#ifndef OKC_FCOSTBB
#define OKC_FCOSTBB OKC_FCOSTB
#endif
#ifndef OKC_FCOSTSB
#define OKC_FCOSTSB OKC_FCOST
#endif
#ifndef OKC_DYN
#define OKC_DYN 1
#endif
#ifndef OKC_DYNK
#define OKC_DYNK 4
#endif
#ifndef OKC_TDYN
#define OKC_TDYN 0
#endif
#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)
#ifndef OKC_FT_T
#define OKC_FT_T 64
#endif
#ifndef OKC_SPLIT
#define OKC_SPLIT 0  // skinny-only build with experts of > SK_T tokens split into <= SK_T-token jobs (MID, Oct 26)
#endif
#ifndef OKC_DQ8
#define OKC_DQ8 0  // (mo) lee101's 8-op E2M1 decode (needs the DQ8 repack on the host)
#endif
#ifndef OKC_S5
#define OKC_S5 0  // (s5) 5-bit block-scale codes per lane group (team AkshitPareek; needs the host's s5 repack)
#endif
#ifndef OKC_S5B0
#define OKC_S5B0 0x50  // (s5) the smallest e4m3 code a group base can take (host: the tensors' smallest code)
#endif
#ifndef OKC_S5SH
#define OKC_S5SH 1  // (s5) slots 1 / 2 as (masked word >> 1 / 6) + K (LOP3 + LEA.HI) instead of IMAD.HI (0: ptxas pairs {0, K} per use)
#endif
#ifndef OKC_S5HI
#define OKC_S5HI 0  // (s5) slots 1 / 2: 1 = mad.wide with a 64-bit {K, K} addend (else mad.hi: ptxas pairs {0, K} per use)
#endif
#ifndef OKC_S5LD
#define OKC_S5LD 0  // (s5) WGS scale-word loads: 0 = words 2-3 in lg 0, 4-5 in lg 2; 1 = all at the stage start; 2 = lg 1 / 2
#endif
#ifndef OKC_BF
#define OKC_BF 0  // (bf) 1: no grid barrier (per-job phase-B arrivals; final items wait for their token's jobs); 2: the
                  // CTA crediting the last phase-B unit runs the whole final pass at M <= OKC_BFLA (else as 1)
#endif
#ifndef OKC_BFLA
#define OKC_BFLA 1
#endif
#ifndef OKC_BFTRIG
#define OKC_BFTRIG 0  // (bf) 1: launch_dependents right after the kernel's own griddepcontrol.wait
#endif
#ifndef OKC_BFWD
#define OKC_BFWD (1 << 22)  // (bf) polls before a spin traps (each poll is an L2 round trip + 32 ns sleep)
#endif
#ifndef OKC_TINY
#define OKC_TINY 0
#endif
#ifndef OKC_NW
#define OKC_NW 8
#endif
#ifndef OKC_EARLYN
#define OKC_EARLYN 1
#endif
#ifndef OKC_BIGM
#define OKC_BIGM 64
#endif
#ifndef OKC_XPF2
#define OKC_XPF2 1
#endif
#ifndef OKC_XPF
#define OKC_XPF 0
#endif
#ifndef OKC_CPF
#define OKC_CPF 1
#endif
#ifndef OKC_FATSTATIC
#define OKC_FATSTATIC 1
#endif
#ifndef OKC_FCOST
#define OKC_FCOST 40
#endif
#ifndef OKC_FCOST2
#define OKC_FCOST2 OKC_FCOST
#endif
#ifndef OKC_FCOSTB
#define OKC_FCOSTB 40
#endif
#ifndef OKC_FCOSTB2
#define OKC_FCOSTB2 OKC_FCOSTB
#endif
#ifndef OKC_WS
#define OKC_WS 0  // tiny build: one extra helper warp issues the ring's TMA copies and runs every skinny epilogue
#endif
#ifndef OKC_LAUNCHCHK
#define OKC_LAUNCHCHK 0  // dev: check the launch and synchronize after it (reports smem size and the CUDA error)
#endif
#ifndef OKC_WGSX
#define OKC_WGSX 0  // dev: 1 = WGS without the wgmma, 2 = WGS phases skipped
#endif
#ifndef OKC_WGSREL32
#define OKC_WGSREL32 0  // WGS: every consumer lane arrives on the empty slot (else lane 0 of each warp)
#endif
#ifndef OKC_WGS
#define OKC_WGS 0  // tiny build on RS-wgmma: 4 consumer warpgroups split K of 64-row units, plus a TMA producer warp
#endif
#if OKC_BF && !((OKC_WS && OKC_TINY && !OKC_WGS && OKC_FINCOL && OKC_USE_TMA) || (OKC_WGS && OKC_WGSFINSS))
#error "OKC_BF: the WS tiny builds (TINY / TINY2 / MID) and the WGS build with WGSFINSS only"
#endif
#if OKC_WGS && !(OKC_NW == 16 && !OKC_FAST1 && OKC_PRMTSC && !OKC_WS && OKC_FINCOL)
#error "OKC_WGS: 16 warps, PRMT scales, column final pass, no FAST1 / WS"
#endif
#ifndef OKC_FDIV
#define OKC_FDIV 1  // SwiGLU's divide as MUFU.RCP + FMUL (no IEEE div.rn slow-path call in the epilogue)
#endif
#if OKC_FDIV
#define SILU_DIV(a, b) __fdividef((a), (b))
#else
#define SILU_DIV(a, b) ((a) / (b))
#endif
#ifndef OKC_UWARP
#define OKC_UWARP 1  // warp index through a shuffle, so ptxas can keep warp-derived values in uniform registers
#endif
#if OKC_UWARP
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#else
#define WARP_IDX(t) ((t) >> 5)
#endif
#ifndef OKC_SWYBF
#define OKC_SWYBF 0  // (sw) WGS ybuf in BF16 (after keell0renz OKC_YBF, Apache-2.0)
#endif
#ifndef OKC_SWWP
#define OKC_SWWP 0  // (sw) WGS weights warp: stage n issues once stage n - OKC_SWWP has landed
#endif
#ifndef OKC_MGNORM
#define OKC_MGNORM 0  // (mg3) the pre-expert RMSNorm folded into the x loads (raw px + ssp partials + pnw), rewrite/mg3_patch.py
#endif
#ifndef OKC_MGNORM2
#define OKC_MGNORM2 0  // (mg3) v2: x = q = bf16(p_bf * nw) from the pooler, rs_t applied in the phase-A epilogue
#endif
#if OKC_MGNORM && OKC_MGNORM2
#error "(mg3) OKC_MGNORM and OKC_MGNORM2 are exclusive"
#endif
#ifndef OKC_MGNP
#define OKC_MGNP 128  // (mg3) max ss partials per token (the pooler's CTAs; the launch passes NP)
#endif
#ifndef OKC_MGOV
#define OKC_MGOV 0  // (mg3) (measured slower on MID / TINY2, check 5547f63a) 1: the rs sums leave the join (MID: the helper loads ssp before its first WS_JOIN, sums after
                    // it and arrives on S.mgbar, waited at phase A's start; main32: the gather syncs with the weights
                    // producer after its first row loads); 0: rs complete before the first WS_JOIN / the gather
#endif
#ifndef OKC_MGG
#define OKC_MGG 4  // (mg3) MID: x words (uint4) normalized per weight-load group (1, 2, 4, 8 or 16)
#endif
#ifndef OKC_BMFR
#define OKC_BMFR 0  // (bm) WGS final pass: route rows kept in registers between the passes
#endif
#ifndef OKC_NOFENCE
#define OKC_NOFENCE 0  // (ag2) 1: no fence.acq_rel.gpu before the WGS split-unit read-back
#endif
#ifndef OKC_DQ7
#define OKC_DQ7 0
#endif
#ifndef OKC_DQIMAD
#define OKC_DQIMAD 1
#endif
#ifndef OKC_PRMTSC
#define OKC_PRMTSC 0
#endif
#ifndef OKC_FINPF
#define OKC_FINPF 0   // skinny builds: final item's topk_w / pos before the barrier, ss + ybuf loads batched (Oct 26, bf16)
#endif
#ifndef OKC_XNOLUT
#define OKC_XNOLUT 0
#endif
#ifndef OKC_XNODQ
#define OKC_XNODQ 0
#endif
#ifndef OKC_XNOMMA
#define OKC_XNOMMA 0
#endif
#ifndef OKC_WSNR
#define OKC_WSNR 4  // partial-sum buffers between the compute warps and the helper warp
#endif
#if OKC_WS && !(OKC_TINY && OKC_FAST1 && OKC_USE_TMA && OKC_FATSTATIC)
#error "OKC_WS: tiny TMA build with FAST1 only"
#endif
#ifndef OKC_NOLOAD
#define OKC_NOLOAD 0
#endif
#ifndef OKC_NOCOMPUTE
#define OKC_NOCOMPUTE 0
#endif

namespace okc {

#ifndef OKC_L2H
#define OKC_L2H 1
#endif
#if OKC_L2H
// L2 policies (CUTLASS CacheHintSm90): weights stream through once (evict first); inter and ybuf are re-read later in
// the same call (evict last). Hints only: the math and the memory traffic's results are unchanged.
#define L2H_SUFFIX ".L2::cache_hint"
#define L2H_OPERAND ", %4"
#define L2H_ARG , "l"(0x12F0000000000000ull)
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {
  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");
}
__device__ __forceinline__ void st_keep_f32(float* a, float v) {
  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");
}
#else
#define L2H_SUFFIX ""
#define L2H_OPERAND ""
#define L2H_ARG
__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) { *a = v; }
__device__ __forceinline__ void st_keep_f32(float* a, float v) { *a = v; }
#endif

constexpr int HD = 4096, ID = 4096;
constexpr int NW = OKC_NW, NT = NW * 32;
#ifndef OKC_MGWSI
#define OKC_MGWSI 0  // (mg) skinny WS builds: dedicated ring-issuer warp (rewrite/mg_patch.py)
#endif
#if OKC_MGWSI && !(OKC_WS && OKC_WSB)
#error "(mg) OKC_MGWSI needs OKC_WS and OKC_WSB"
#endif
constexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? (OKC_MGWSI ? 64 : 32) : 0);  // + helper warp (WS) | weights and x producer warps (WGS)  // launched: NT compute threads (+ helper warp | WGS producer warp + epilogue warpgroup)
constexpr int NRB = OKC_WS ? OKC_WSNR : 2;   // cross-warp partial-sum buffers
#ifndef OKC_WSH0
#define OKC_WSH0 0  // (m1) WS builds: the helper warp is hardware warp 0 (logical thread index TIDX rotated by NT)
#endif
#ifndef OKC_M1EPI
#define OKC_M1EPI OKC_WSH0  // (m1) helper phase-B epilogue: n0 before gsc
#endif
#if OKC_WSH0 && !OKC_WS
#error "(m1) OKC_WSH0 needs the WS helper warp"
#endif
#if OKC_WSH0
#define TIDX ((threadIdx.x + NT) % NTL)
#else
#define TIDX threadIdx.x
#endif
#if OKC_WS || OKC_WGS
// CTA barrier over the NT compute threads only (the helper warp syncs with them through mbarriers and barrier 2)
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
#else
#define CTA_SYNC() __syncthreads()
#endif
constexpr int NCH = 64 / NW;     // 64-K chunks per warp in a skinny unit (4096 / NW K per warp)
#ifndef OKC_SKT
#define OKC_SKT 8
#endif
#if OKC_SKT > 8 && OKC_EPI4
#error "OKC_EPI4 assumes single-tile skinny jobs"
#endif
constexpr int SK_T = OKC_SKT;   // max tokens of a skinny job (8: 1 n-tile; 16: 2 n-tiles via smem x)
constexpr int RED_W = OKC_SKT > 8 ? 8 : 4;
static_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");
constexpr int FT_T = OKC_FT_T;   // max tokens of a fat job (longer jobs are split into chunks)
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;   // 16-row blocks
constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
constexpr int BFLAG = 1 << 30;  // uslot: a phase-B unit prefetched at the end of phase A
// dynamic tail: the last pool units of a phase's skinny work are claimed at run time (OKC_DYNK per CTA)
__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * OKC_DYNK; return SKDYN ? (d < nS ? d : nS) : 0; }
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(OKC_NSF <= 7 && OKC_NS <= 5, "barrier slots");   // 256-row blocks (fat units)
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;
constexpr int XP_SK = HD + 8;   // skinny x row pitch (bf16)
constexpr int KS = 256;         // fat: K per x stage (4 chunks)
constexpr int XP_FT = KS + 8;   // fat x row pitch (bf16)
constexpr int NST = 3;          // fat x stages
constexpr float TWO62 = 4.611686018427388e18f;

struct Params {
  const uint4* wA; const uint4* sA; const float* gsA;
  const uint4* wB; const uint4* sB; const float* gsB;
  const uint32_t* lut; const __nv_bfloat16* normw;  // post_norm_w as given (bf16); 1 + w is formed in FP32 here
  const unsigned char* wAf; const unsigned char* wBf;  // fat-order weight copies (36 KB per k-stage)
  const unsigned char* wAu; const unsigned char* wBu;  // unit-contiguous copies (36 KB per 16-row block)
  const unsigned char* wAn; const unsigned char* wBn;  // natural-k fat copies (wgmma path)
  const unsigned char* wAs; const unsigned char* wBs;  // WGS copies: [256-row unit][stage][warpgroup][9 KB]
  __nv_bfloat16* xA; __nv_bfloat16* xB;  // WGS: per job, per stage x / inter in wgmma B layout [stage][n8][k8][8][8]
  int* xready;                           // WGS: per job, rows of xA written
  int* doneAs;                           // WGS: per (job, phase-B stage), phase-A warpgroup epilogues done (8 = ready)
  uint32_t zero;  // always 0 (opaque to the compiler)
  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  int M, lo, nloc;
  const int* lo_ptr;  // vjmoe (ours): this GPU's first expert, read on device (the layer's local_start tensor)
  int* ctr;        // [8]: 0 ctrA, 1 ctrB, 2 barrier, 3 exit
  int* doneA;      // [JMAX]
  __nv_bfloat16* inter;  // [EMAX, ID]
  float* ybuf;     // [EMAX, HD]
  float* ss;       // [EMAX] copy 0 of the per-token sums of squares (copy 1: ss1); a launch uses copy gen & 1
  float* ss1;      // [EMAX]
  __nv_bfloat16* out;
  unsigned long long* dbg;
#if OKC_MGNORM || OKC_MGNORM2
  const float* mgss;  // (mg3) ss partials [T][mgld] FP32 (OKC_MGNP used per token)
  const float* mgw;   // (mg3) pre-expert norm weight (1 + w) FP32 [HD]
  int mgld;           // (mg3) row stride of mgss in floats
  int mgnp;           // (mg3) partials per token (NP, the pooler grid; <= OKC_MGNP, a multiple of 8)
  float mgeps;        // (mg3) RMS eps
#endif
};

struct Smem {
  uint32_t lut[256];
#if !OKC_WGS
  float red[NRB][NW][32][RED_W];  // per-unit cross-warp partial sums
#else
  float red[1][1][1][RED_W];      // (the skinny paths that use it are not run in WGS builds)
#endif
#if OKC_WS
  uint64_t wse[8], wsrf[8], wsre[8];  // WS: ring slot released by all compute warps / partials ready / buffer free
  int wsr[4];                          // WS: this CTA's phase A and phase B unit ranges
#endif
#if OKC_WGS
  uint64_t bars[24];  // WGS: 0..3 weights full, 4..7 weights empty, 8..15 x full, 16..23 x empty
  int wglast[4];      // WGS: this warpgroup completed a split unit
  int wcp[JMAX + 1];  // WGS: phase-A cost prefix per job
  int wcpB[JMAX + 1]; // WGS: phase-B cost prefix per job
  int jrow[JMAX + 1]; // WGS: first padded row of each job in xA / xB (rows padded to 8 per job)
  uint32_t wtot;      // WGS: phase-A total cost
  uint32_t wtotB;     // WGS: phase-B total cost
#else
  uint64_t bars[12];  // 0..4 skinny ring (NS <= 5), 5..11 fat ring (NSF <= 7)
#endif
#if OKC_WGS
  int wgr[4];         // WGS: this CTA's phase A and phase B unit ranges
#endif
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];     // OKC_SPLIT: FAST1 per-expert entry counts (the preissue's job -> expert map)
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
  int njF, njS, unit;
  int gen;          // the grid barrier's generation at launch start (+1 per launch): picks this launch's ss copy
  float* ssp;       // this launch's ss copy
  int uslot[8];    // unit id per skinny ring slot (-1: none; BFLAG | v: phase-B unit prefetched in phase A)
  int dync[JMAX];  // phase A: pool units this CTA processed, per job (credited to doneA at the end of phase A)
  int unit_next, unit_next2;
  int bfl;          // (bf) this CTA credited the last phase-B unit
  signed char eid[EMAX];
  short ent[EMAX];   // sorted entries (token*8+slot) by expert
  short pos[EMAX];   // entry -> pair position, -1 if not local
#if OKC_MGNORM || OKC_MGNORM2
  float mgrs[32];    // (mg3) per-token rsqrt(mean(p^2) + eps) (M <= 2 NW <= 32)
#endif
#if OKC_MGNORM
#if OKC_WS
  alignas(16) float mgw[HD];  // (mg3) skinny builds: the pre-norm weight, staged by the helper warp
  uint64_t mgbar;    // (mg3) skinny builds, OKC_MGOV: S.mgw / S.mgrs ready (the helper's one arrival)
#endif
#endif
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
#if OKC_MGNORM
// (mg3) bounded wait for phase 0 of an mbarrier (traps instead of hanging)
__device__ __forceinline__ void mg3_wait(uint64_t* bar) {
  for (int it = 0;; ++it) {
    uint32_t ok;
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"((uint32_t)__cvta_generic_to_shared(bar)) : "memory");
    if (ok) return;
    if (it > (1 << 22)) __trap();
  }
}
// (mg3) bf16x2 word u (elements k, k + 1) -> bf16x2((p * rs) * w) per element, FP32 math (rp_glue.cu's formula)
__device__ __forceinline__ uint32_t mg_nrm2(uint32_t u, float rs, float w0, float w1) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(__uint_as_float(u << 16) * rs * w0, __uint_as_float(u & 0xffff0000u) * rs * w1);
  return *reinterpret_cast<const uint32_t*>(&v);
}
#endif
__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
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
__device__ __forceinline__ uint32_t dq_hi(uint32_t q) { return (q & 0x80008000u) | ((q & 0x70007000u) >> 6); }

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 ldg_stream(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
  int sz = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#define DBG(k) do { if (OKC_DEBUG && TIDX == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ float* ss_cur();  // this launch's ss copy (defined after Smem users)
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}

// (dk) poll predicate: true while *p < t. OKC_DK2: relaxed loads while the flag is not there (no L1 invalidation per
// iteration), then one acquire load; true is returned until an acquire load has observed >= t.
__device__ __forceinline__ bool dk_lt(const int* p, int t) {
#if OKC_DK2 == 2  // relaxed poll; once the flag is seen, fence.acq_rel (relaxed read + fence = acquire pattern)
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  if (v < t) return true;
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
  return false;
#elif OKC_DK2
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v < t || ld_acquire(p) < t;
#else
  return ld_acquire(p) < t;
#endif
}

// ---------------------------------------------------------------- (bf) barrier-free tail (team AkshitPareek)
// bf area (ints after the second ss copy in scratch[0]): generation, arrival counts [2], error word, phase-B job
// counters [2][JMAX], sums of squares [2][EMAX] (floats). The phase-A job counters stay vjeux's single p.doneA copy:
// a job's counter is zeroed by the CTAs that saw all of its phase-B units credited (every reader of it is past its
// wait by then), so builds with and without OKC_BF can share the scratch and the hot loops are unchanged.
constexpr int BF_GEN = 0, BF_CNT = 4, BF_ERR = 8, BF_DB = 16, BF_SS = ((BF_DB + 2 * JMAX + 3) / 4) * 4;
constexpr int BF_INTS = BF_SS + 2 * EMAX;
__device__ __forceinline__ int* bf_base(const Params& p) { return reinterpret_cast<int*>(p.ss1) + EMAX; }
__device__ __forceinline__ void bf_fail(const Params& p, int code) {
  asm volatile("st.relaxed.gpu.global.s32 [%0], %1;\n" ::"l"(bf_base(p) + BF_ERR), "r"(code) : "memory");
  asm volatile("membar.gl;\n" ::: "memory");
  __trap();
}
// wait until *c >= target (acquire); bounded
__device__ __forceinline__ void bf_wait_ge(const Params& p, const int* c, int target, int code) {
  int n = 0;
  while (dk_lt(c, target)) {
    if (++n > OKC_BFWD) bf_fail(p, code);
    __nanosleep(32);
  }
}

// Dequantize one 32-bit word (8 E2M1 codes) into the 4 bf16x2 A-fragment registers (values e2m1 * 2^-126).
// Prepacked bit layout (see _pack_codes): r0 = q & M, r1 = rotr(q,6) & M, r2 = rotr(q,10) & M,
// r3 = (rotl(q,4) & 0x81808180) | (rotr(q,4) & 0x00400040), M = 0x81C081C0.
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_r(q, q, 6) & M;
  r2 = __funnelshift_r(q, q, 10) & M;
#if OKC_DQ8
  // (mo) DQ8 layout, after lee101/openkernels (Apache-2.0): 7 ALU + 1 IMAD per 8 weights; the masked
  // word's three copies (x 2^2 + 2^7 + 2^12) land on M without carries
  r1 = __funnelshift_l(q, q, 10) & M;
  r2 = __funnelshift_l(q, q, 13) & M;
  r3 = ((q & 0x001B001Bu) * 0x1084u) & M;
  return;
#endif
#if OKC_DQ7
  // DQ7 bit layout (template DQ7 = True): 7 ALU + 2 IMAD.SHL per 8 weights. Register sources partition the word:
  // r0 bits as stored, r1 = word << 4, r2 = rotl 10, r3 = word << 6 (6 bits) | rotl 14 (the two e1 bits)
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  return;
#endif
#if OKC_DQIMAD
  // bits kept by 0x81808180 never wrap, so the left rotate is a plain shift: as a multiply it runs on the FMA pipe
  // (IMAD.SHL) instead of the ALU pipe the rest of the decode saturates
  r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
#else
  r3 = (__funnelshift_l(q, q, 4) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
#endif
}

// dequantize one 16-row x 64-K chunk word set and multiply-accumulate against b regs
__device__ __forceinline__ void chunk_mma(uint4 w, uint32_t sg, uint32_t sg8, const uint32_t* b, float* acc) {
  const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    uint32_t r0, r1, r2, r3;
    dq4(ww[st], r0, r1, r2, r3);
    mma_bf16(acc, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
  }
}

// ---------------------------------------------------------------- routing prologue (every CTA, identical result)
__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#if OKC_RLOAD && OKC_WGS  // (the small builds lose 1-2% with it: their E is at most 256)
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
        const int v[4] = {ev[k].x - __ldg(p.lo_ptr), ev[k].y - __ldg(p.lo_ptr), ev[k].z - __ldg(p.lo_ptr), ev[k].w - __ldg(p.lo_ptr)};
        char4 c;
        c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);
        c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);
        c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);
        c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);
        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;
      }
    }
  }
#else
#pragma unroll 8
  for (int i = tid; i < E; i += NT) {
    int e = __ldg(p.topk_ids + i) - __ldg(p.lo_ptr);
    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);
  }
#endif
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
#if OKC_SPLIT
    static_assert(OKC_TINY, "OKC_SPLIT: skinny-only (tiny-style) build");
    const int nfj = 0;
    const int nsj = (tot + SK_T - 1) / SK_T;   // ceil(tot / 8) jobs of <= 8 tokens; a split expert re-streams its weights
#else
    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
#endif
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
#if OKC_SPLIT
    for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); }
#else
    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
#endif
    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
    __syncwarp();
#if !OKC_WGS  // (the WGS build has no fat queue)
    // fat queue order: largest n-tile count first (LPT), stable by job index
    int pos = 0;
    for (int key = FT_T / 8; key >= 1; --key) {
      for (int f0 = 0; f0 < nfTot; f0 += 32) {
        const int f = f0 + lane;
        const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;
        const unsigned bal = __ballot_sync(0xffffffffu, m);
        if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;
        pos += __popc(bal);
      }
    }
#endif
  }
  CTA_SYNC();
  early_issue(p, S);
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

// ---------------------------------------------------------------- skinny unit: CTA = 16 rows x full K, warps split K
template <bool PB>
__device__ __forceinline__ void sk_load_w(const Params& p, int e, int rb, int lane, int warp, uint4 (&w)[NCH], uint4& s) {
  const int rbs = PB ? RB_B : RB_A;
  const uint4* wb = (PB ? p.wB : p.wA) + ((size_t)(e * rbs + rb) * NW + warp) * (NCH * 32) + lane;
  const uint4* sb = (PB ? p.sB : p.sA) + ((size_t)(e * rbs + rb) * NW + warp) * 32 + lane;
#pragma unroll
  for (int c = 0; c < NCH; ++c) w[c] = ldg_stream(wb + c * 32);
  s = ldg_stream(sb);
}

// stage x rows of a skinny job into xs [nrows][XP_SK] (rows >= cnt zero-filled)
template <bool PB>
__device__ __forceinline__ void sk_stage_x(const Params& p, const Smem& S, int j, __nv_bfloat16* xs, int nrows) {
  const int tid = TIDX;
  const int cnt = S.jC[j], st = S.jS[j];
  const int tot = nrows * (HD / 8);
#pragma unroll 4
  for (int i = tid; i < tot; i += NT) {
    int r = i >> 9, c = i & 511;
    bool v = r < cnt;
    const __nv_bfloat16* src;
    if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;
    else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;
    cp_async16(xs + r * XP_SK + c * 8, src, v);
  }
  cp_commit();
}

// ---------------------------------------------------------------- epilogues (one 16-row block, tokens 2t,2t+1 of n-tile)
// r[0..1] rows g (gate / out row n0), r[2..3] rows g+8 (up / out row n1), tokens tk0 = 2t, 2t+1 relative to tile
__device__ __forceinline__ float probe_q(float v) {
#if OKC_PROBE
  // sensitivity probe for the precision check: keep only E4M3's 3 mantissa bits (round to nearest even)
  uint32_t b = __float_as_uint(v);
  b += 0x7FFFFu + ((b >> 20) & 1u);
  return __uint_as_float(b & 0xFFF00000u);
#else
  return v;
#endif
}
__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc, const float* r) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    if (tk < ntok) {
      float gt = r[h] * gsc, up = r[2 + h] * gsc;
      float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
      st_keep_bf16(p.inter + ((size_t)(pstart + tk) * ID + col), __float2bfloat16(probe_q(v)));
    }
  }
}
// returns per-token partial sum of squares (2 values) for this lane's two tokens
__device__ __forceinline__ void epi_B(const Params& p, int pstart, int ntok, int tok0, int n0, float gsc, const float* r,
                                      float* sq) {
  const float w0 = 1.f + __bfloat162float(p.normw[n0]), w1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    float v0 = r[h] * gsc * w0, v1 = r[2 + h] * gsc * w1;
    sq[h] = v0 * v0 + v1 * v1;
    if (tk < ntok) {
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0), v0);
      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0 + 8), v1);
    }
  }
}
__device__ __forceinline__ void ss_reduce_add(const Params& p, int pstart, int ntok, int tok0, float* sq, int g) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 4);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 8);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 16);
  }
  if (g == 0) {
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (tok0 + h < ntok) atomicAdd(&ss_cur()[pstart + tok0 + h], sq[h]);
  }
}

// ---------------------------------------------------------------- the persistent kernel
// cost of one unit in quarter skinny-units: skinny = 4; fat (128 rows, nt n-tiles) ~ max(8, 5.5 + 2 nt) skinny units
__device__ __forceinline__ int fat_cost(int cnt) {
  int nt = (cnt + 7) >> 3;
  int c = 22 + 8 * nt;
  return c < 32 ? 32 : c;
}

struct UnitIter {
  int j, nj, njF, ubs, rbs, ul, uh;
  long long Jc, lo, hi;
  __device__ int cost(const Smem& S, int jj) const { return jj < njF ? fat_cost(S.jC[jj]) : 4; }
  __device__ int count(int jj) const { return jj < njF ? ubs : rbs; }
  __device__ bool seek(const Smem& S) {
    while (j < nj && Jc < hi) {
      int c = cost(S, j), n = count(j);
      long long a = lo - Jc, b = hi - Jc;
      int l = a <= 0 ? 0 : (int)min((long long)n, (a + c - 1) / c);
      int h = b <= 0 ? 0 : (int)min((long long)n, (b + c - 1) / c);
      if (l < h) { ul = l; uh = h; return true; }
      Jc += (long long)c * n;
      ++j;
    }
    j = nj;
    return false;
  }
  // advance to the unit after (j, u); returns false at the end
  __device__ bool next(const Smem& S, int u, int& jn, int& un) {
    if (u + 1 < uh) { jn = j; un = u + 1; return true; }
    Jc += (long long)cost(S, j) * count(j);
    ++j;
    if (seek(S)) { jn = j; un = ul; return true; }
    return false;
  }
};

// ---------------------------------------------------------------- skinny path: shared-memory weight ring
// A unit = (job <= 16 tokens, 16-row block) x full K = 32 KB codes + 4 KB scales, contiguous in global memory.
// Units of the CTA's range stream through OKC_NS smem slots (TMA bulk copies on sm_90, cp.async elsewhere).
// All 8 warps work on the same unit, each on its own 512-K range, with x for that K range held in registers.
constexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;

// (s5) 5-bit scales (rewrite/s5_patch.py): unit / WGS stage size in global memory (smem slots keep UNIT_BYTES)
constexpr int UNIT_G = OKC_S5 ? UNIT_CODES + 3072 : UNIT_BYTES;
#if OKC_S5
#if !OKC_PRMTSC
#error "OKC_S5: needs the PRMT scale range (codes 0x08..0x7E)"
#endif
#if !(OKC_WGS || (OKC_WS && OKC_NW == 8))
#error "OKC_S5: the WS skinny builds (8 warps) or the WGS build only"
#endif
#if defined(OKC_WSDYN) && defined(OKC_WGSDYN) && defined(OKC_WGSMMAN)
#if OKC_WSDYN || OKC_WGSDYN || OKC_WGSMMAN
#error "OKC_S5: not with the board copy's dynamic / mma.sync variants"
#endif
#endif
// slot k of word w -> bf16x2 (scale_a, scale_b) * 2^64 with the group's addend K: one LOP3 + one IMAD / IMAD.HI
// (the multipliers 2^31 + 1 / 2^26 + 1 give the same high word as 2^31 / 2^26 on the masked word, and stay IMAD.HI)
__device__ __forceinline__ uint32_t s5pair(uint32_t w, int k, uint32_t k16, uint32_t K) {
  uint32_t r;
  if (k == 0) {
    r = (w & 0x001F001Fu) * k16 + K;
  } else {
#if OKC_S5SH
    // shift-and-add (ptxas: LOP3 + LEA.HI / SHF + IADD3 on the ALU pipe; no 64-bit addend pair)
    r = (k == 1 ? (w & 0x03E003E0u) >> 1 : (w & 0x7C007C00u) >> 6) + K;
#elif OKC_S5HI
    // 64-bit addend {K, K}: the low word cannot carry (masked word + K < 2^32), the high word adds K
    unsigned long long r64;
    const unsigned long long kk = ((unsigned long long)K << 32) | K;
    if (k == 1) asm("mad.wide.u32 %0, %1, %2, %3;\n" : "=l"(r64) : "r"(w & 0x03E003E0u), "n"(0x80000001u), "l"(kk));
    else asm("mad.wide.u32 %0, %1, %2, %3;\n" : "=l"(r64) : "r"(w & 0x7C007C00u), "n"(0x04000001u), "l"(kk));
    r = (uint32_t)(r64 >> 32);
#else
    if (k == 1) asm("mad.hi.u32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(w & 0x03E003E0u), "n"(0x80000001u), "r"(K));
    else asm("mad.hi.u32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(w & 0x7C007C00u), "n"(0x04000001u), "r"(K));
#endif
  }
  return r;
}
constexpr uint32_t S5_K0 = 0x5C005C00u + (uint32_t)OKC_S5B0 * 0x00100010u;  // base slot (base - B0) -> K
#endif


__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#if OKC_PRMTSC
// e4m3 scale byte b of `word` -> bf16x2(scale * 2^64) in both halves with one PRMT and one IMAD: (byte << 4) puts the
// e4m3 exponent and mantissa into the bf16 fields, + 184 << 7 rebiases the exponent. Exact for positive normal bytes
// 0x08..0x7E only; prepare() checks every scale byte and uses the LUT build otherwise.
#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)
// same, with the multiplier opaque to ptxas (k16 = 16 + p.zero): an IMAD on the FMA pipe instead of a LEA on the
// ALU pipe, which the FP4 decode saturates
#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)
#endif
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
#else
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.test_wait.parity.shared.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
#endif
}
#if OKC_MGNORM2
// (mg3 v2) one warp, tokens t0 .. t0 + 15: lanes 2u, 2u + 1 load the two halves of token t0 + u's ss partials (one round
// trip); mg2_rs_sum: a fixed tree (per-lane per-component sums in k order, (x + y) + (z + w), the pair by one xor
// shuffle) -> S.mgrs[t] = rsqrtf(ss_t / HD + eps)
__device__ __forceinline__ void mg2_rs_load(const Params& p, int t0, float4 (&v)[OKC_MGNP / 8]) {
  const int lane = TIDX & 31;
  constexpr int H = OKC_MGNP / 8;
  static_assert(OKC_MGNP % 8 == 0, "(mg3) OKC_MGNP: a multiple of 8");
  const int t = t0 + (lane >> 1), hq = p.mgnp >> 3;
  const float4* src = reinterpret_cast<const float4*>(p.mgss + (size_t)t * p.mgld) + (lane & 1) * hq;
#pragma unroll
  for (int k = 0; k < H; ++k) v[k] = (t < p.M && k < hq) ? __ldg(src + k) : make_float4(0.f, 0.f, 0.f, 0.f);
}
__device__ __forceinline__ void mg2_rs_sum(const Params& p, Smem& S, int t0, const float4 (&v)[OKC_MGNP / 8]) {
  const int lane = TIDX & 31;
  constexpr int H = OKC_MGNP / 8;
  const int t = t0 + (lane >> 1);
  float4 a = v[0];
#pragma unroll
  for (int k = 1; k < H; ++k) { a.x += v[k].x; a.y += v[k].y; a.z += v[k].z; a.w += v[k].w; }
  float s = (a.x + a.y) + (a.z + a.w);
  s += __shfl_xor_sync(0xffffffffu, s, 1);
  if (!(lane & 1) && t < p.M) S.mgrs[t] = rsqrtf(s / (float)HD + p.mgeps);
}
#endif
#if OKC_MGNORM
// (mg3) skinny builds: the pre-norm weight (a weight, not the previous kernel's output) into smem by cp.async, issued
// by the helper warp BEFORE its PDL wait; completed by the helper's cp.async.wait_all after mg_rs16
__device__ __forceinline__ void mg_w_issue(const Params& p, Smem& S) {
#if OKC_WS
  const int lane = TIDX & 31;
#pragma unroll 4
  for (int i = lane; i < HD / 4; i += 32) cp_async16(S.mgw + 4 * i, p.mgw + 4 * i, true);
#if OKC_MGOV
  if (lane == 0) {  // (seen by the compute warps through the first WS_JOIN, before any wait)
    mbar_init(&S.mgbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
#endif
#endif
}
// (mg3) S.mgrs[t] = rsqrtf((ssp[t][0] + ssp[t][1] + ... + ssp[t][NP - 1]) / HD + eps) for tokens
// t0 <= t < min(M, t0 + 16) (one warp): ascending c, one running FP32 sum (NOTES_mg.md section 6, "Stable interface"). Lanes 2u and
// 2u + 1 load the two halves of token t0 + u's row (all loads in flight: one round trip); the even lane sums the first
// half from 0, the odd lane continues that running sum over the second half.
__device__ __forceinline__ void mg_rs_load(const Params& p, int t0, float4 (&v)[OKC_MGNP / 8]) {
  const int lane = TIDX & 31;
  constexpr int H = OKC_MGNP / 8;  // max float4 a half row
  static_assert(OKC_MGNP % 8 == 0, "(mg3) OKC_MGNP: a multiple of 8");
  const int t = t0 + (lane >> 1), hq = p.mgnp >> 3;  // float4 a half row
  const float4* src = reinterpret_cast<const float4*>(p.mgss + (size_t)t * p.mgld) + (lane & 1) * hq;
#pragma unroll
  for (int k = 0; k < H; ++k) v[k] = (t < p.M && k < hq) ? __ldg(src + k) : make_float4(0.f, 0.f, 0.f, 0.f);
}
__device__ __forceinline__ void mg_rs_sum(const Params& p, Smem& S, int t0, const float4 (&v)[OKC_MGNP / 8]) {
  const int lane = TIDX & 31;
  constexpr int H = OKC_MGNP / 8;
  const int t = t0 + (lane >> 1), hq = p.mgnp >> 3;
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < H; ++k)
    if (k < hq) { s += v[k].x; s += v[k].y; s += v[k].z; s += v[k].w; }
  float s2 = __shfl_sync(0xffffffffu, s, lane & ~1);  // the first half's running sum
#pragma unroll
  for (int k = 0; k < H; ++k)
    if (k < hq) { s2 += v[k].x; s2 += v[k].y; s2 += v[k].z; s2 += v[k].w; }
  if ((lane & 1) && t < p.M) S.mgrs[t] = rsqrtf(s2 / (float)HD + p.mgeps);
}
__device__ __forceinline__ void mg_rs16(const Params& p, Smem& S, int t0) {
  float4 v[OKC_MGNP / 8];
  mg_rs_load(p, t0, v);
  mg_rs_sum(p, S, t0, v);
}
#endif

template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
  const size_t blk = (size_t)S.jE[j] * rbs + rb;
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_G;  // [32 KB codes | 4 KB scales] ((s5) 3 KB)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_G) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_G), "r"(smem_u32(bar)) L2H_ARG : "memory");
#else
  for (int i = TIDX; i < UNIT_G / 16; i += NT)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(slot + i * 16)), "l"(src + i * 16));
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}

template <bool PB>
__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  if (TIDX == 0) ring_issue<PB>(p, S, v, slot, bar);
#else
  ring_issue<PB>(p, S, v, slot, bar);
#endif
}

template <bool PB>
__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp,
                                            uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], st = S.jS[j];
  {
    const int r = g;
    if (r < cnt) {
      const __nv_bfloat16* row;
      if (PB) row = p.inter + (size_t)(st + r) * ID;
      else row = p.x + (size_t)(S.ent[st + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        x[2 * c] = PB ? __ldcg(src + c * 8) : __ldg(src + c * 8);
        x[2 * c + 1] = PB ? __ldcg(src + c * 8 + 1) : __ldg(src + c * 8 + 1);
      }
#if OKC_MGNORM && OKC_WS
      if (!PB) {  // (mg3) the pre-expert norm of this row's K slice, OKC_MGG words of x at a time: weights from smem, each
        // group's loads chained to the previous group's last result (opaque zero), so they cannot all be hoisted (regs)
        const float rs = S.mgrs[S.ent[st + r] >> 3];
        const float* wrow = S.mgw + warp * (64 * NCH) + 16 * t;
        uint32_t dep = 0u;
#pragma unroll
        for (int c0 = 0; c0 < 2 * NCH; c0 += OKC_MGG) {
          const float4* wq = reinterpret_cast<const float4*>(wrow + (dep & p.zero));
#pragma unroll
          for (int c = c0; c < c0 + OKC_MGG; ++c) {
            const float4 a = wq[(c >> 1) * 16 + (c & 1) * 2], b = wq[(c >> 1) * 16 + (c & 1) * 2 + 1];
            x[c].x = mg_nrm2(x[c].x, rs, a.x, a.y); x[c].y = mg_nrm2(x[c].y, rs, a.z, a.w);
            x[c].z = mg_nrm2(x[c].z, rs, b.x, b.y); x[c].w = mg_nrm2(x[c].w, rs, b.z, b.w);
          }
          dep = x[c0 + OKC_MGG - 1].w;
        }
      }
#endif
    } else {
#pragma unroll
      for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);
    }
  }
}

constexpr int X1P = 512 + 8;  // per-warp smem x rows for the 2nd n-tile (tokens 8..15), pitch in bf16
template <bool PB>
__device__ __forceinline__ void load_x1_smem(const Params& p, const Smem& S, int j, int lane, int warp,
                                             __nv_bfloat16* x1s) {
  // warp-private: rows 8..15 of the job, K range [512*warp, +512): 8 rows x 64 uint4
  const int cnt = S.jC[j], st = S.jS[j];
  for (int i = lane; i < 8 * 64; i += 32) {
    const int r = i >> 6, c = i & 63;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (8 + r < cnt) {
      const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + 8 + r) * ID : p.x + (size_t)(S.ent[st + 8 + r] >> 3) * HD;
      const uint4* src = reinterpret_cast<const uint4*>(row + warp * 512) + c;
      v = PB ? __ldcg(src) : __ldg(src);
    }
    *reinterpret_cast<uint4*>(x1s + r * X1P + c * 8) = v;
  }
  __syncwarp();
}

#if SKDYN
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;  // static units [v0, v1); the run-time pool [poolBase, nSall) follows
  const int rsh = PB ? RB_B_LOG : RB_A_LOG;
  const int seq0 = seq;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
  // cross-phase prefill: with no fat jobs, phase A's last ring refills already fetch this CTA's first B units
  int preB = 0;
  const bool cpf = OKC_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  // thread 0 owns the unit source: static units first, then pool units claimed with one atomic in flight
  int snext = v0 + pre, pend = -2, jdmin = 1 << 30, jdmax = -1;
  bool exh = poolBase >= nSall;
  int* pctr = p.ctr + (PB ? 1 : 0);
  auto take = [&]() -> int {
    if (snext < v1) return snext++;
    if (exh) return -1;
    const int cl = pend >= 0 ? pend : atomicAdd(pctr, 1);
    const int v = poolBase + cl;
    if (v >= nSall) { exh = true; pend = -2; return -1; }
    pend = atomicAdd(pctr, 1);  // the next claim; its value is first needed at the next refill
    if (!PB) {
      const int jj = njF + (v >> rsh);
      S.dync[jj] += 1;
      jdmin = min(jdmin, jj); jdmax = max(jdmax, jj);
    }
    return v;
  };
  auto refill = [&](int sl) {
    const int v = take();
    if (v >= 0) { ring_issue<PB>(p, S, v, ring + sl * UNIT_BYTES, bars + sl); S.uslot[sl] = v; }
    else if (cpf && preB < nB) {
      ring_issue<true>(p, S, v0B + preB, ring + sl * UNIT_BYTES, bars + sl);
      S.uslot[sl] = BFLAG | (v0B + preB);
      ++preB;
    } else {
      S.uslot[sl] = -1;
    }
  };
  if (tid == 0)
    for (int i = pre; i < OKC_NS; ++i) {
      const int sl = (seq0 + i) % OKC_NS;
      if (i < nU) { ring_issue<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
  if (nU < OKC_NS) CTA_SYNC();  // pool slots filled by the prologue: their unit ids must be visible
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit's rows one unit ahead
  float nwc0 = 0.f, nwc1 = 0.f;
#if OKC_EPI4
  const int egg = ((tid >> 5) & 1) * 4 + ((tid & 15) >> 2);  // epilogue row group of this thread (4-warp layout)
#else
  const int egg = (tid & 31) >> 2;
#endif
  if (PB && tid < 128) {
    const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % OKC_NS] & ~BFLAG);
    const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);
    nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
  }
  int nproc = 0;
  for (int i = 0;; ++i) {
    int v;
    if (i < nU) {
      v = v0 + i;  // static units: no slot lookup
    } else {
      v = S.uslot[(seq0 + i) % OKC_NS];
      if (v < 0 || (!PB && (v & BFLAG))) break;  // pool exhausted (or phase B's prefetched units follow)
      v &= ~BFLAG;
    }
    const int j = njF + (v >> rsh), rb = v & (rbs - 1);
    float nwn0 = 0.f, nwn1 = 0.f;
    int vn = -1;
    if (PB) vn = i + 1 < nU ? v + 1 : S.uslot[(seq0 + i + 1) % OKC_NS];
    if (PB && tid < 128 && vn >= 0) {
      const int rbq = (vn & ~BFLAG) & (rbs - 1);
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
#if OKC_XPF
    if (!PB) {  // L2 prefetch of the x rows of the job starting OKC_NS units ahead
      const int va = v + OKC_NS;
      if (i + OKC_NS < nU && va / rbs != v / rbs) {
        const int ja = njF + va / rbs;
        const int ga = lane >> 2, ta = lane & 3;
        if (ga < S.jC[ja]) {
          // the warp's 1 KB slice of this token row = 8 lines; lanes t take lines 2t, 2t+1
          const char* row = reinterpret_cast<const char*>(p.x + (size_t)(S.ent[S.jS[ja] + ga] >> 3) * HD + warp * 512) + 256 * ta;
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row));
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row + 128));
        }
      }
    }
#endif
    if (j != curj) {
      curj = j;
      two = (OKC_SKT > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) { while (dk_lt(p.doneA + j, RB_A)) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % OKC_NS;
    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
#if !OKC_NOLOAD
    mbar_wait(bars + sl, par);
#else
    if (i < OKC_NS) mbar_wait(bars + sl, par);
#endif
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_NW == 16
    // a warp covers half of an 8-warp K slice: its 4 chunks' scale bytes are 8 of the slice lane's 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#if OKC_NACC == 4
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#endif
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#if !OKC_NOCOMPUTE
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
#if OKC_SKSC2
      // rows g / g+8 of this chunk are adjacent scale bytes: one PRMT + one IMAD build both, the multiplies take the
      // halves (HMUL2 .H0_H0 / .H1_H1)
      const uint32_t sgp = __byte_perm(swd, 0u, (c & 1) ? 0x4342u : 0x4140u) * k16 + 0x5C005C00u;
#define MULG(r) bmul2l((r), sgp)
#define MULG8(r) bmul2h((r), sgp)
#else
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
#if OKC_NACC == 4
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#elif OKC_TWOACC
          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#else
          mma_bf16(acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#endif
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);
          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
        }
      }
    }
#endif
#undef MULG
#undef MULG8
#if OKC_NACC == 4
    if (!two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
#elif OKC_TWOACC
    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
#endif
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#if OKC_SKT > 8
    if (two) *reinterpret_cast<float4*>(rd + 4) = make_float4(acc2[0], acc2[1], acc2[2], acc2[3]);
#endif
    CTA_SYNC();  // slot sl fully consumed; partials visible
    if (tid == 0) {
      if (i + OKC_NS < nU) { ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
#if OKC_BEPI
    {
      // balanced epilogue: every thread reduces 4 of the 8 warp partials of one (output pair, half)
      const int hw = tid >> 5, h = hw >> 2, tt = hw & 3, gg = (tid >> 2) & 7, q = tid & 3;
      const int ln = gg * 4 + tt;
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int ntiles = two ? 2 : 1;
      for (int nt = 0; nt < ntiles; ++nt) {
        const int kk = nt * 4 + h + ((q & 2) ? 2 : 0);
        const int w0 = (q & 1) * 4;
        float v = S.red[i & 1][w0][ln][kk] + S.red[i & 1][w0 + 1][ln][kk] + S.red[i & 1][w0 + 2][ln][kk] +
                  S.red[i & 1][w0 + 3][ln][kk];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        const float s1 = __shfl_xor_sync(0xffffffffu, v, 2);
        const float s0 = v;
        const int tk = nt * 8 + 2 * tt + h;
        if (!PB) {
          if (q == 0 && tk < cnt) {
            const float gsc = p.gsA[ce] * TWO62;
            const float gt = s0 * gsc, up = s1 * gsc;
            st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
          }
        } else {
          const float gsc = p.gsB[ce] * TWO62;
          const int n0 = rb * 16 + gg;
          const float v0f = s0 * gsc * (1.f + __bfloat162float(p.normw[n0])), v1f = s1 * gsc * (1.f + __bfloat162float(p.normw[n0 + 8]));
          float sq = v0f * v0f + v1f * v1f;
          if (q == 0 && tk < cnt) {
            st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
            st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
          }
          sq += __shfl_xor_sync(0xffffffffu, sq, 4);
          sq += __shfl_xor_sync(0xffffffffu, sq, 8);
          sq += __shfl_xor_sync(0xffffffffu, sq, 16);
          if (q == 0 && gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
        }
      }
    }
#elif OKC_EPI4
    // epilogue on 4 warps: each output's 8 warp partials are split over a lane pair (lane, lane ^ 16)
    if (tid < 128) {
      const int half = (tid >> 4) & 1;
      const int o = (tid >> 5) * 16 + (tid & 15);
      const int h = o >> 5, ln = o & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int k = 0; k < NW / 2; ++k) {
        const float* q = &S.red[i & 1][half * (NW / 2) + k][ln][0];
        s0 += q[h];
        s1 += q[2 + h];
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = 2 * tt + h;
      if (!PB) {
        if (half == 0 && tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (half == 0 && tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        if (half == 0 && (tid & 12) == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);  // two warps per token
      }
    }
#else
    if (tid < (two ? 128 : 64)) {
      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) {
        const float* q = &S.red[i & 1][ww][ln][nt * 4];
        s0 += q[h];
        s1 += q[2 + h];
      }
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = nt * 8 + 2 * tt + h;
      if (!PB) {
        if (tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
#endif
    nwc0 = nwn0; nwc1 = nwn1;
    ++nproc;
  }
  seq = seq0 + nproc;
  if (!PB) {
    __threadfence();
    CTA_SYNC();
    if (tid == 0) {
      if (nU > 0) {
        const int jf = njF + (v0 >> rsh), jl = njF + ((v1 - 1) >> rsh);
        for (int jj = jf; jj <= jl; ++jj) {
          const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
          atomicAdd(p.doneA + jj, b - a);
        }
      }
      for (int jj = jdmin; jj <= jdmax; ++jj) {  // pool units
        const int k = S.dync[jj];
        if (k) { atomicAdd(p.doneA + jj, k); S.dync[jj] = 0; }
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
#else
template <bool PB>
__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,
                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  if (nU <= 0) return;
  const int seq0 = seq;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
  // cross-phase prefill: with no fat jobs, phase A's last ring refills already fetch this CTA's first B units
  int preB = 0;
  const bool cpf = OKC_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  for (int i = pre; i < OKC_NS; ++i) {
    const int sl = (seq0 + i) % OKC_NS;
    if (i < nU) ring_issue_all<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i - nU < nB) { ring_issue_all<true>(p, S, v0B + (i - nU), ring + sl * UNIT_BYTES, bars + sl); ++preB; }
  }
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit's rows one unit ahead
  float nwc0 = 0.f, nwc1 = 0.f;
#if OKC_EPI4
  const int egg = ((tid >> 5) & 1) * 4 + ((tid & 15) >> 2);  // epilogue row group of this thread (4-warp layout)
#else
  const int egg = (tid & 31) >> 2;
#endif
  if (PB && tid < 128) { const int rbq = v0 % rbs; nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)); }
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    float nwn0 = 0.f, nwn1 = 0.f;
    if (PB && tid < 128 && i + 1 < nU) {
      const int rbq = (v + 1) % rbs;
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
#if OKC_XPF
    if (!PB) {  // L2 prefetch of the x rows of the job starting OKC_NS units ahead
      const int va = v + OKC_NS;
      if (i + OKC_NS < nU && va / rbs != v / rbs) {
        const int ja = njF + va / rbs;
        const int ga = lane >> 2, ta = lane & 3;
        if (ga < S.jC[ja]) {
          // the warp's 1 KB slice of this token row = 8 lines; lanes t take lines 2t, 2t+1
          const char* row = reinterpret_cast<const char*>(p.x + (size_t)(S.ent[S.jS[ja] + ga] >> 3) * HD + warp * 512) + 256 * ta;
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row));
          asm volatile("prefetch.global.L2 [%0];\n" ::"l"(row + 128));
        }
      }
    }
#endif
    if (j != curj) {
      curj = j;
      two = (OKC_SKT > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) { while (dk_lt(p.doneA + j, RB_A)) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % OKC_NS;
    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);
#if !OKC_NOLOAD
    mbar_wait(bars + sl, par);
#else
    if (i < OKC_NS) mbar_wait(bars + sl, par);
#endif
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_NW == 16
    // a warp covers half of an 8-warp K slice: its 4 chunks' scale bytes are 8 of the slice lane's 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#if OKC_NACC == 4
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#endif
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#if !OKC_NOCOMPUTE
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
#if OKC_SKSC2
      // rows g / g+8 of this chunk are adjacent scale bytes: one PRMT + one IMAD build both, the multiplies take the
      // halves (HMUL2 .H0_H0 / .H1_H1)
      const uint32_t sgp = __byte_perm(swd, 0u, (c & 1) ? 0x4342u : 0x4140u) * k16 + 0x5C005C00u;
#define MULG(r) bmul2l((r), sgp)
#define MULG8(r) bmul2h((r), sgp)
#else
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
      if (!two) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
#if OKC_NACC == 4
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#elif OKC_TWOACC
          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#else
          mma_bf16(acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#endif
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);
          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);
        }
      }
    }
#endif
#undef MULG
#undef MULG8
#if OKC_NACC == 4
    if (!two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
#elif OKC_TWOACC
    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
#endif
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#if OKC_SKT > 8
    if (two) *reinterpret_cast<float4*>(rd + 4) = make_float4(acc2[0], acc2[1], acc2[2], acc2[3]);
#endif
    CTA_SYNC();  // slot sl fully consumed; partials visible
#if !OKC_NOLOAD
    if (i + OKC_NS < nU) ring_issue_all<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i + OKC_NS - nU < nB) {
      ring_issue_all<true>(p, S, v0B + (i + OKC_NS - nU), ring + sl * UNIT_BYTES, bars + sl);
      ++preB;
    }
#endif
#if OKC_BEPI
    {
      // balanced epilogue: every thread reduces 4 of the 8 warp partials of one (output pair, half)
      const int hw = tid >> 5, h = hw >> 2, tt = hw & 3, gg = (tid >> 2) & 7, q = tid & 3;
      const int ln = gg * 4 + tt;
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int ntiles = two ? 2 : 1;
      for (int nt = 0; nt < ntiles; ++nt) {
        const int kk = nt * 4 + h + ((q & 2) ? 2 : 0);
        const int w0 = (q & 1) * 4;
        float v = S.red[i & 1][w0][ln][kk] + S.red[i & 1][w0 + 1][ln][kk] + S.red[i & 1][w0 + 2][ln][kk] +
                  S.red[i & 1][w0 + 3][ln][kk];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        const float s1 = __shfl_xor_sync(0xffffffffu, v, 2);
        const float s0 = v;
        const int tk = nt * 8 + 2 * tt + h;
        if (!PB) {
          if (q == 0 && tk < cnt) {
            const float gsc = p.gsA[ce] * TWO62;
            const float gt = s0 * gsc, up = s1 * gsc;
            st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
          }
        } else {
          const float gsc = p.gsB[ce] * TWO62;
          const int n0 = rb * 16 + gg;
          const float v0f = s0 * gsc * (1.f + __bfloat162float(p.normw[n0])), v1f = s1 * gsc * (1.f + __bfloat162float(p.normw[n0 + 8]));
          float sq = v0f * v0f + v1f * v1f;
          if (q == 0 && tk < cnt) {
            st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
            st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
          }
          sq += __shfl_xor_sync(0xffffffffu, sq, 4);
          sq += __shfl_xor_sync(0xffffffffu, sq, 8);
          sq += __shfl_xor_sync(0xffffffffu, sq, 16);
          if (q == 0 && gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
        }
      }
    }
#elif OKC_EPI4
    // epilogue on 4 warps: each output's 8 warp partials are split over a lane pair (lane, lane ^ 16)
    if (tid < 128) {
      const int half = (tid >> 4) & 1;
      const int o = (tid >> 5) * 16 + (tid & 15);
      const int h = o >> 5, ln = o & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int k = 0; k < NW / 2; ++k) {
        const float* q = &S.red[i & 1][half * (NW / 2) + k][ln][0];
        s0 += q[h];
        s1 += q[2 + h];
      }
      s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
      s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = 2 * tt + h;
      if (!PB) {
        if (half == 0 && tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (half == 0 && tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        if (half == 0 && (tid & 12) == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);  // two warps per token
      }
    }
#else
    if (tid < (two ? 128 : 64)) {
      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;
      const int gg = ln >> 2, tt = ln & 3;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) {
        const float* q = &S.red[i & 1][ww][ln][nt * 4];
        s0 += q[h];
        s1 += q[2 + h];
      }
      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
      const int tk = nt * 8 + 2 * tt + h;
      if (!PB) {
        if (tk < cnt) {
          const float gsc = p.gsA[ce] * TWO62;
          const float gt = s0 * gsc, up = s1 * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
#endif
    nwc0 = nwn0; nwc1 = nwn1;
  }
#if OKC_NOLOAD
  seq = seq0 + min(nU, OKC_NS);
#else
  seq = seq0 + nU;
#endif
  if (!PB) {
    __threadfence();
    CTA_SYNC();
    if (tid == 0) {
      const int jf = njF + v0 / rbs, jl = njF + (v1 - 1) / rbs;
      for (int jj = jf; jj <= jl; ++jj) {
        const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);
        atomicAdd(p.doneA + jj, b - a);
      }
    }
  }
  if (!PB && tid == 0) S.preissuedB = preB;
  if (PB && tid == 0) S.preissuedB = 0;
  CTA_SYNC();
}
#endif

// ---------------------------------------------------------------- fat unit: CTA = 256 rows (warp = 2 x 16 rows) x full K, <=64 tokens
// ---------------------------------------------------------------- fat unit through the smem ring
// A fat unit is 256 rows x full K for <= 64 tokens. Its weights arrive in 16 k-stages of 36 KB (16 row blocks x
// 4 chunks + their scales, contiguous in the fat-order copy) through slots 0..2 of the ring region; the x tile
// for the stage is staged by cp.async into two buffers that live in slots 3..4.
#ifndef OKC_NSF
#define OKC_NSF 3
#endif
constexpr int NSF = OKC_NSF;
template <bool PB>
__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {
  const int nub = PB ? UB_B : UB_A;
  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  if (TIDX == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
  }
#else
  for (int i = TIDX; i < UNIT_BYTES / 16; i += NT)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(slot + i * 16)), "l"(src + i * 16));
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}

// ---------------------------------------------------------------- fat units: one continuous stream per CTA
// Units come from a dynamic queue; the next unit is claimed when the current one starts, so the ring keeps
// streaming across unit boundaries (the refills of the last k-stages already fetch the next unit's weights).
// ---------------------------------------------------------------- wgmma (sm90a): A from registers, B (x) from smem
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {  // K-major, 128 B swizzle, 8-row groups 1 KB apart
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_pin(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) {
  asm volatile("" : "+r"(a), "+r"(b), "+r"(c), "+r"(d));
}
__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);
}
// (dk) wgmma descriptor + o, added to the low 32-bit word only (start address >> 4 | LBO << 16): exact while the
// address field does not carry (shared addresses >> 4 < 2^14). In one asm block so ptxas keeps the high word in place
// (a C-level {lo + o, hi} rebuild made it re-materialize the high word next to every add).
__device__ __forceinline__ uint64_t dk_lo_add(uint64_t d, uint32_t o) {
  uint64_t r;
  asm("{\n.reg .b32 lo, hi;\nmov.b64 {lo, hi}, %1;\nadd.u32 lo, lo, %2;\nmov.b64 %0, {lo, hi};\n}\n" : "=l"(r) : "l"(d), "r"(o));
  return r;
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
template <int NTT> struct WG;
template <> struct WG<1> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<2> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<3> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<4> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<5> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<6> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<7> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};
template <> struct WG<8> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
#endif
  }
};

// one 36 KB k-stage of a fat unit with wgmma: A = dequantized weights (natural k order) from registers, B = x tile from
// shared memory in the K-major no-swizzle core-matrix layout [n8][k8][8 rows][16 B] (LBO 128 B along K, SBO 4 KB along N)
template <int NTT>
__device__ __forceinline__ void fat_compute_wg(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                               int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4], uint32_t zero) {
  // x stage: [kb 4][64 rows][128 B], 128 B swizzle (chunk c of row n at c ^ (n & 7)); k-step st of chunk cc reads
  // k block cc at byte offset 32 st
  const int g = lane >> 2;
  const uint32_t xb = smem_u32(xs);
  uint32_t A[2][8][4];  // [chunk parity][k-step x rb][fragment]; a set stays untouched until its group retired
  uint32_t keep = 0;    // folds every fragment after its group retired, so ptxas keeps the registers live (no reuse)
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const int sb = cc & 1;
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
    const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp * 4 + cc) * 8 + g) * 8);
    const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (((warp + 8) * 4 + cc) * 8 + g) * 8);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
#if OKC_WGALU
      // e4m3 -> bf16 without the LUT: bf16 bits (b << 4) hold value * 2^-120 (subnormal codes included), two exact
      // multiplies by 2^92 give value * 2^64 like the LUT; rows g | g+8 travel as one bf16x2
      const uint32_t K92 = 0x6D806D80u;  // bf16x2(2^92, 2^92)
      const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
#if OKC_FTSC2
#define FMG0(r) bmul2l((r), p0)
#define FMG80(r) bmul2h((r), p0)
#define FMG1(r) bmul2l((r), p1)
#define FMG81(r) bmul2h((r), p1)
#else
      const uint32_t sg0 = __byte_perm(p0, p0, 0x1010u), sg80 = __byte_perm(p0, p0, 0x3232u);
      const uint32_t sg1 = __byte_perm(p1, p1, 0x1010u), sg81 = __byte_perm(p1, p1, 0x3232u);
#define FMG0(r) bmul2((r), sg0)
#define FMG80(r) bmul2((r), sg80)
#define FMG1(r) bmul2((r), sg1)
#define FMG81(r) bmul2((r), sg81)
#endif
#else
      const uint32_t sg0 = S.lut[(sc0.x >> (8 * st)) & 0xff], sg80 = S.lut[(sc0.y >> (8 * st)) & 0xff];
      const uint32_t sg1 = S.lut[(sc1.x >> (8 * st)) & 0xff], sg81 = S.lut[(sc1.y >> (8 * st)) & 0xff];
#define FMG0(r) bmul2((r), sg0)
#define FMG80(r) bmul2((r), sg80)
#define FMG1(r) bmul2((r), sg1)
#define FMG81(r) bmul2((r), sg81)
#endif
      uint32_t r0, r1, r2, r3, q0, q1, q2, q3;
      dq4((&w0.x)[st], r0, r1, r2, r3);
      dq4((&w1.x)[st], q0, q1, q2, q3);
      A[sb][2 * st][0] = FMG0(r0); A[sb][2 * st][1] = FMG80(r1);
      A[sb][2 * st][2] = FMG0(r2); A[sb][2 * st][3] = FMG80(r3);
      A[sb][2 * st + 1][0] = FMG1(q0); A[sb][2 * st + 1][1] = FMG81(q1);
      A[sb][2 * st + 1][2] = FMG1(q2); A[sb][2 * st + 1][3] = FMG81(q3);
#undef FMG0
#undef FMG80
#undef FMG1
#undef FMG81
    }
    wg_fence();
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint64_t dk = wg_desc_sw128(xb + cc * 8192 + st * 32);
      WG<NTT>::mma(acc0, A[sb][2 * st][0], A[sb][2 * st][1], A[sb][2 * st][2], A[sb][2 * st][3], dk);
      WG<NTT>::mma(acc1, A[sb][2 * st + 1][0], A[sb][2 * st + 1][1], A[sb][2 * st + 1][2], A[sb][2 * st + 1][3], dk);
    }
    wg_commit();
    if (cc >= 1) {
      wg_wait<1>();  // the previous chunk's group retired: its register set may be rewritten
#pragma unroll
      for (int k = 0; k < 8; ++k) keep ^= A[sb ^ 1][k][0] ^ A[sb ^ 1][k][1] ^ A[sb ^ 1][k][2] ^ A[sb ^ 1][k][3];
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int k = 0; k < 8; ++k) keep ^= A[1][k][0] ^ A[1][k][1] ^ A[1][k][2] ^ A[1][k][3];
  acc0[0][0] += __uint_as_float(keep & zero);  // adds +0.0f
}

// one 36 KB k-stage of a fat unit: 2 row blocks per warp x NTT token tiles (exact tile count, no predicated MMAs)
template <int NTT>
__device__ __forceinline__ void fat_compute(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
                                            int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4]) {
  const int g = lane >> 2, t = lane & 3;
  const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * 32 + lane) * 8);
#if OKC_NW == 8
  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);
#endif
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
#if OKC_NW == 8
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
#endif
#if OKC_PRMTSC
    const uint32_t sg0 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2), sg80 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1);
#if OKC_NW == 8
    const uint32_t sg1 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2), sg81 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2 + 1);
#endif
#else
    const int sh = (cc & 1) * 16;
    const uint32_t sw0 = (cc < 2 ? sc0.x : sc0.y) >> sh;
#if OKC_NW == 8
    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;
#endif
    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];
#if OKC_NW == 8
    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];
#endif
#endif
    const __nv_bfloat16* xr = xs + g * XP_FT + cc * 64 + 16 * t;
#pragma unroll
    for (int sp = 0; sp < 2; ++sp) {
      uint32_t a0[2][4], a1[2][4];
      (void)a1;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s2 = 2 * sp + h;
        uint32_t r0, r1, r2, r3;
        dq4((&w0.x)[s2], r0, r1, r2, r3);
        a0[h][0] = bmul2(r0, sg0); a0[h][1] = bmul2(r1, sg80); a0[h][2] = bmul2(r2, sg0); a0[h][3] = bmul2(r3, sg80);
#if OKC_NW == 8
        dq4((&w1.x)[s2], r0, r1, r2, r3);
        a1[h][0] = bmul2(r0, sg1); a1[h][1] = bmul2(r1, sg81); a1[h][2] = bmul2(r2, sg1); a1[h][3] = bmul2(r3, sg81);
#endif
      }
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);
        mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);
#if OKC_NW == 8
        mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);
#endif
        mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);
#if OKC_NW == 8
        mma_bf16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);
#endif
      }
    }
  }
}

template <bool PB, bool BIG>
__device__ __forceinline__ void fat_stream(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const int g = lane >> 2, t = lane & 3;
  int* ctr = p.ctr + (PB ? 1 : 0);
  unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
  uint64_t* fb = S.bars + 5;
  __nv_bfloat16* xs0 = reinterpret_cast<__nv_bfloat16*>(ring + NSF * UNIT_BYTES);
  constexpr int NKS = HD / KS;  // 16
#if OKC_FATSTATIC
  int u = blockIdx.x;
  (void)ctr;
#else
  if (tid == 0) S.unit = atomicAdd(ctr, 1);
  CTA_SYNC();
  int u = S.unit;
  CTA_SYNC();
#endif
  if (u >= nF) return;
  constexpr int UBS = PB ? UB_B : UB_A;  // == ubs, as a constant (shift instead of a divide)
  (void)ubs;
  auto job_of = [&](int uu, int& j, int& ub) { const int jq = uu / UBS; ub = uu - jq * UBS; j = S.forder[jq]; };
  auto wait_A = [&](int j) {  // phase B: inter rows of job j complete
    if (PB) {
      if (tid == 0) { while (dk_lt(p.doneA + j, UB_A)) __nanosleep(64); }
      CTA_SYNC();
    }
  };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  auto is_nat = [&](int j) { return BIG && OKC_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= OKC_WGMIN; };
#else
  auto is_nat = [&](int j) { (void)j; return false; };  // wgmma needs sm90a
#endif
  auto stage_x = [&](int j, int ks, int xsl) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int ntl = (cnt + 7) >> 3;
    const int nrow = ntl * 8;
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
    const int per = nrow * (KS / 8);
    if (is_nat(j)) {
      // 128 B swizzled K-major layout [kb 4][64 rows][128 B]: a warp copies one 512 B row (conflict-free)
      unsigned char* xsb = reinterpret_cast<unsigned char*>(xs);
      for (int i = tid; i < per; i += NT) {
        const int r = i >> 5, ch = i & 31;
        const bool v = r < cnt;
        const __nv_bfloat16* src;
        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + ch * 8;
        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + ch * 8;
        cp_async16(reinterpret_cast<__nv_bfloat16*>(xsb + (ch >> 3) * 8192 + r * 128 + (((ch & 7) ^ (r & 7)) << 4)), src, v);
      }
    } else {
      for (int i = tid; i < per; i += NT) {
        int r = i / (KS / 8), c = i - r * (KS / 8);
        bool v = r < cnt;
        const __nv_bfloat16* src;
        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + c * 8;
        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + c * 8;
        cp_async16(xs + r * XP_FT + c * 8, src, v);
      }
    }
    cp_commit();
  };
  // BIG kernel: per-thread x staging addresses computed once per unit (a stage only adds its k offset)
  const __nv_bfloat16* xsrc[8];
  uint32_t xdst[8];
  uint32_t xval = 0;
  int xn = 0;
  auto prep_x = [&](int j) {
    const int cnt = S.jC[j], st = S.jS[j];
    const int per = ((cnt + 7) >> 3) * 8 * (KS / 8);
    xval = 0;
    xn = per > tid ? min(8, (per - tid + NT - 1) / NT) : 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = tid + k * NT;
      const int r = i >> 5, c = i & 31;
      const bool v = i < per && r < cnt;
      if (PB) xsrc[k] = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;
      else xsrc[k] = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;
      xdst[k] = r * XP_FT + c * 8;
      if (v) xval |= 1u << k;
    }
  };
  auto stage_xp = [&](int ks, int xsl) {
    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);
#pragma unroll
    for (int k = 0; k < 8; ++k)
      if (k < xn) cp_async16(xs + xdst[k], xsrc[k] + ks * KS, (xval >> k) & 1u);
    cp_commit();
  };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
  int f = S.fseq;  // ring position of the current unit's k-stage 0
  int xq = 0;      // x stage parity counter
  int j, ub;
  job_of(u, j, ub);
#pragma unroll
  for (int k = 0; k < NSF; ++k) fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF, is_nat(j));
  wait_A(j);
  if (OKC_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);
  while (true) {
#if OKC_FATSTATIC
    const int un = u + gridDim.x;
#else
    if (tid == 0) S.unit_next = atomicAdd(ctr, 1);
    CTA_SYNC();
    const int un = S.unit_next;
#endif
    int jn = 0, ubn = 0;
    if (un < nF) job_of(un, jn, ubn);
    const int e = S.jE[j], cnt = S.jC[j], st = S.jS[j];
    const int ntile = (cnt + 7) >> 3;
    const int ntc = ntile;  // exact token-tile count (rows past cnt are zero-filled)
    const bool nat = is_nat(j);
    const int rb0 = ub * 16 + warp, rb1 = rb0 + 8;
    float acc0[FT_T / 8][4], acc1[FT_T / 8][4];
#pragma unroll
    for (int i = 0; i < FT_T / 8; ++i)
#pragma unroll
      for (int k = 0; k < 4; ++k) { acc0[i][k] = 0.f; acc1[i][k] = 0.f; }
    for (int ks = 0; ks < NKS; ++ks) {
      if (OKC_XPRE) {
        if (ks + 1 < NKS) stage_xp(ks + 1, (xq + 1) & 1);
        else if (un < nF) { wait_A(jn); prep_x(jn); stage_xp(0, (xq + 1) & 1); }
        else cp_commit();
      } else {
        if (ks + 1 < NKS) stage_x(j, ks + 1, (xq + 1) & 1);
        else if (un < nF) { wait_A(jn); stage_x(jn, 0, (xq + 1) & 1); }
        else cp_commit();
      }
      cp_wait<1>();
      const int q = f + ks, sl = q % NSF;
      mbar_wait(fb + sl, (uint32_t)((q / NSF) & 1));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if (nat) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // cp.async x writes -> wgmma reads
#endif
      CTA_SYNC();  // x stage visible to every warp
      const unsigned char* slot = ring + sl * UNIT_BYTES;
      const __nv_bfloat16* xs = xs0 + (xq & 1) * (FT_T * XP_FT);
      if (nat) {
        switch (ntc) {
          case 1: fat_compute_wg<1>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 2: fat_compute_wg<2>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 3: fat_compute_wg<3>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 4: fat_compute_wg<4>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 5: fat_compute_wg<5>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 6: fat_compute_wg<6>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          case 7: fat_compute_wg<7>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
          default: fat_compute_wg<8>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;
        }
      } else {
        switch (ntc) {
          case 1: fat_compute<1>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 2: fat_compute<2>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 3: fat_compute<3>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 4: fat_compute<4>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 5: fat_compute<5>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 6: fat_compute<6>(S, slot, xs, warp, lane, acc0, acc1); break;
          case 7: fat_compute<7>(S, slot, xs, warp, lane, acc0, acc1); break;
          default: fat_compute<8>(S, slot, xs, warp, lane, acc0, acc1); break;
        }
      }
      CTA_SYNC();  // slot sl and the x stage consumed
      ++xq;
      // refill: the stage NSF ahead, in this unit or the next one
      const int kn = ks + NSF;
      if (kn < NKS) fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl, nat);
      else if (un < nF) fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl, is_nat(jn));
    }
    // epilogue of unit u (registers -> global)
    const float gsc = (PB ? p.gsB[e] : p.gsA[e]) * TWO62;
    if (!PB) {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);
#if OKC_NW == 8
          epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);
#endif
        }
      __threadfence();
      CTA_SYNC();
      if (tid == 0) atomicAdd(p.doneA + j, 1);
    } else {
#pragma unroll
      for (int nt = 0; nt < FT_T / 8; ++nt)
        if (nt < ntile) {
          float sq0[2], sq1[2];
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq0);
#if OKC_NW == 8
          epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq1);
          sq0[0] += sq1[0]; sq0[1] += sq1[1];
#else
          (void)sq1;
#endif
          ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g);
        }
    }
    f += NKS;
    if (un >= nF) break;
    u = un; j = jn; ub = ubn;
  }
  cp_wait<0>();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
  if (tid == 0) S.fseq = f;
  CTA_SYNC();
}

template <bool PB>
__device__ __noinline__ void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {
  fat_stream<PB, false>(p, S, xbuf, nF, ubs);
}



// issue the phase-A skinny ring prologue as soon as the job table exists (before the positions pass)
__device__ void early_issue(const Params& p, Smem& S) {
#if FAST1_ON || OKC_WGS
  return;  // the first units were issued at kernel start (FAST1), or the WGS producer warp owns the ring
#endif
  if (OKC_FATSTATIC && S.njF > 0) {  // fat units run first and own the ring region
    if (TIDX == 0) S.preissued = 0;
    return;
  }
  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);  // static part (the pool tail is claimed at run time)
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  // only the first unit, issued by the last warp so warp 0 (routing) is not held up; the ring prologue in
  // skinny_ring issues the rest after routing, so every CTA's first unit is served ahead of the second ones
  const int n = min(OKC_EARLYN, v1 - v0);
  if (TIDX == NT - 32) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
    S.preissued = n > 0 ? n : 0;
  }
#else
  const int n = min(OKC_NS, v1 - v0);
  for (int i = 0; i < n; ++i) ring_issue_all<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i);
  if (TIDX == 0) S.preissued = n > 0 ? n : 0;
#endif
}

// skinny share [v0, v1) of CTA c when nF fat units go round robin first: every CTA ends at the same modeled cost
#if OKC_WS
// ---------------------------------------------------------------- warp-specialized skinny ring (tiny build)
// The NW compute warps only wait for data, compute, release the slot and hand their partial sums over; the helper
// warp (threads NT..NT+31) issues every TMA copy as soon as all compute warps released a slot and runs every unit's
// epilogue, so no CTA-wide barrier sits in the per-unit loop.
#ifndef OKC_WSBL
#define OKC_WSBL 0
#endif
#ifndef OKC_WSBLK
#define OKC_WSBLK 1
#endif
// the last WSBLK units keep their partial buffers until the compute warps' own epilogues: WSBLK > WSNR deadlocks the
// partial ring (tuner, Oct 26: every WSNR=2 / WSBLK=3 config hung)
static_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");
#ifndef OKC_WSB
#define OKC_WSB 0
#endif
#ifndef OKC_WSRF
#define OKC_WSRF 0
#endif
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {
#if OKC_MGNORM && OKC_MGOV
  if (!PB) mg3_wait(&S.mgbar);  // (mg3) the helper's arrival: pnw in smem, S.mgrs written
#endif
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  const int seq0 = seq;
  uint4 x0[2 * NCH];
  int curj = -1;
#if OKC_WSB && OKC_WSBL
  float lgs = 0.f;                             // the last phase-B unit's epilogue constants (warp 0)
  uint32_t lnw0 = 0u, lnw1 = 0u;                // (norm weights as raw bf16 bits)
#endif
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs;
#if OKC_WSB && OKC_WSBL == 2
    if (PB && warp < OKC_WSBLK && i == nU - 1 - warp) {
      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);
      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
    }
#endif
    if (j != curj) {
      curj = j;
      if (PB) {
        if (lane == 0) { while (dk_lt(p.doneA + j, RB_A)) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
    }
    const int q = seq0 + i;
    const int sl = q % OKC_NS;
#if OKC_NOLOAD
    if (q < OKC_NS)
#endif
    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_S5
    // (s5) this lane's 8 pairs + base: words 0 / 1 at [warp][lane][2], word 2 at [warp][lane] (384 B per warp)
    const uint2 s5a = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + warp * 384 + lane * 8);
    const uint32_t s5c = *reinterpret_cast<const uint32_t*>(slot + UNIT_CODES + warp * 384 + 256 + lane * 4);
    const uint32_t s5K = s5pair(s5c, 2, k16, S5_K0);
#elif OKC_NW == 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#if OKC_NACC == 4
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#endif
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_S5
      // (s5) rows g / g+8 of chunk c in one bf16x2 (pair slot c), halves broadcast by the multiplies
      const uint32_t sgp = s5pair(c < 3 ? s5a.x : c < 6 ? s5a.y : s5c, c % 3, k16, s5K);
#define S5MG(r) bmul2l((r), sgp)
#define S5MG8(r) bmul2h((r), sgp)
#elif OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
#if OKC_XNOLUT
      const uint32_t sg = 0x3F803F80u ^ (sw & 1), sg8 = 0x3F803F80u ^ (sw & 2);
#else
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#endif
#endif
#if !OKC_S5
#define S5MG(r) bmul2((r), sg)
#define S5MG8(r) bmul2((r), sg8)
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        uint32_t r0, r1, r2, r3;
#if OKC_XNODQ
        r0 = ww[st]; r1 = ww[st] >> 1; r2 = ww[st] >> 2; r3 = ww[st] >> 3;
#else
        dq4(ww[st], r0, r1, r2, r3);
#endif
#if OKC_XNOMMA
        float* aa = (st & 1) ? acc2 : acc;
        aa[0] += __uint_as_float(S5MG(r0) ^ b[2 * st]); aa[1] += __uint_as_float(S5MG8(r1) ^ b[2 * st + 1]);
        aa[2] += __uint_as_float(S5MG(r2)); aa[3] += __uint_as_float(S5MG8(r3));
#elif OKC_NACC == 4
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, S5MG(r0), S5MG8(r1), S5MG(r2), S5MG8(r3), b[2 * st], b[2 * st + 1]);
#else
        mma_bf16((st & 1) ? acc2 : acc, S5MG(r0), S5MG8(r1), S5MG(r2), S5MG8(r3), b[2 * st], b[2 * st + 1]);
#endif
      }
    }
#undef S5MG
#undef S5MG8
#if OKC_NACC == 4 && !OKC_XNOMMA
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
#else
    acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3];
#endif
#if OKC_MGWSI
    // (mg) this warp is done with the slot: every MMA of the unit has consumed its LDS results (warp-collective HMMA),
    // and the arrive's address depends on the reduced accumulator, so the arrive cannot be hoisted above them
    if (lane == 0) {
      const uint32_t mgz = __float_as_uint(acc[0]) & p.zero;
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(S.wse + sl) + mgz) : "memory");
    }
#endif
#if OKC_WSB
    // WSB: the compute warps keep the base loop's CTA barrier per unit (slot consumed + partials visible), thread 0
    // refills the slot and hands the partial buffer to the helper warp, which runs every epilogue off this loop
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer's previous unit
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();
    if (tid == 0) {
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (!OKC_MGWSI && q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);   // WSBL: the last units stay with warps 0..K-1
    }
#else
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wse + sl);  // this warp is done reading the slot
#if OKC_WSRF
    if (warp == 0 && lane == 0) {  // refill this slot as soon as every compute warp released it (not the helper)
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + OKC_NS < N) { mbar_wait(S.wse + sl, (uint32_t)((q / OKC_NS) & 1)); ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring); }
    }
#endif
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer's previous unit
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsrf + bb);
#endif
  }
#if OKC_WSB && OKC_WSBL
  if (PB && warp < OKC_WSBLK && warp < nU) {  // the CTA's last units: epilogues here, not behind the helper's queue
    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
    const int v = v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
    const int gg = lane >> 2, tt = lane & 3;
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    const int n0 = rb * 16 + gg;
#if OKC_WSBL == 2
    const float gsc = lgs * TWO62;
    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);
#else
    (void)lgs; (void)lnw0; (void)lnw1;
    const float gsc = p.gsB[ce] * TWO62;
    const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#endif
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = 2 * tt + h;
      const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
      float sq = v0f * v0f + v1f * v1f;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
      }
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 8);
      sq += __shfl_xor_sync(0xffffffffu, sq, 16);
      if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
    }
  }
#endif
  seq = seq0 + nU;
}

__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {
  const int sl = q % OKC_NS;
  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);
  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
}

__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = TIDX & 31;
#if OKC_MGNORM && OKC_MGOV
  float4 mgv[OKC_MGNP / 8];  // (mg3) this warp's ss partials (M <= 16: one pass), loaded under the routing
  mg_rs_load(p, 0, mgv);
#endif
#if OKC_MGNORM2
  float4 mgv2[OKC_MGNP / 8];  // (mg3 v2) this warp's ss partials (M <= 16: one pass), loaded under the routing
  mg2_rs_load(p, 0, mgv2);
#endif
  WS_JOIN();  // routing tables and this CTA's ranges are ready
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0);
  const int njF = S.njF;
  if (!OKC_MGWSI && lane == 0)
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
#if OKC_MGNORM && OKC_MGOV
  mg_rs_sum(p, S, 0, mgv);  // (mg3) after the initial ring fill; the compute warps wait on S.mgbar at their first x
  asm volatile("cp.async.wait_all;\n" ::: "memory");  // (the pnw copy)
  __syncwarp();
  if (lane == 0) mbar_arrive1(&S.mgbar);
#endif
#if OKC_MGNORM2
  mg2_rs_sum(p, S, 0, mgv2);  // (mg3 v2) after the initial ring fill; read by this warp's own epilogues only
  __syncwarp();
#endif
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;
  for (int q = 0; q < Nh; ++q) {
#if !OKC_NOLOAD
    if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {  // unit q + NS goes into unit q's slot once every compute warp released it
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);
    }
#endif
    const bool PB = q >= nA;
    const int v = PB ? b0 + (q - nA) : a0 + q;
    const int rbs = PB ? RB_B : RB_A;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    const int bb = q % NRB;
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsre + bb);  // buffer free again
    // sm: (row gg, token 2tt), (row gg, token 2tt+1), (row gg+8, token 2tt), (row gg+8, token 2tt+1)
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    if (!PB) {
      const float gsc = p.gsA[ce] * TWO62;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        if (tk < cnt) {
#if OKC_MGNORM2
          const float mrs = S.mgrs[S.ent[st + tk] >> 3];  // (mg3 v2) the token's rs: gate and up, before SiLU
          const float gt = (h ? sm.y : sm.x) * gsc * mrs, up = (h ? sm.w : sm.z) * gsc * mrs;
#else
          const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;
#endif
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      }
      if (q == nA - 1) {  // this CTA's phase A is done: credit its units to the jobs' counters
        __threadfence();
        __syncwarp();
        if (lane == 0) {
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
            atomicAdd(p.doneA + jj, b - a);
          }
        }
      }
    } else {
#if OKC_M1EPI
      const int n0 = rb * 16 + gg;  // (m1) statement order of Madhavan's measured MID build
      const float gsc = p.gsB[ce] * TWO62;
#else
      const float gsc = p.gsB[ce] * TWO62;
      const int n0 = rb * 16 + gg;
#endif
      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
      }
    }
  }
  __threadfence();
  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier
}
#if OKC_MGWSI
// (mg) bounded parity wait (traps instead of hanging)
__device__ __forceinline__ void mg_wait(uint64_t* bar, uint32_t parity) {
  for (int it = 0;; ++it) {
    uint32_t ok;
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
    if (ok) return;
    if (it > (1 << 22)) __trap();
  }
}
// (mg) the ring-issuer warp: fills the ring after FAST1's pre-issued units, then refills unit u's slot as soon as every
// compute warp released it from unit u - NS
__device__ void mg_ws_issuer(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = TIDX & 31;
  WS_JOIN();  // routing tables and this CTA's ranges are ready (the helper's and compute warps' first join)
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0);
  if (lane == 0) {
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
    for (int u = OKC_NS; u < N; ++u) {
      const int q = u - OKC_NS;
      mg_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      ws_issue(p, S, u, nA, a0, b0, ring);
    }
  }
  __syncwarp();
  WS_JOIN();  // pairs with the compute warps' and the helper's last join
}
#endif
#endif

template <bool BIG, bool PB>
__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {
  const float rG = __fdividef(1.f, (float)G);
  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;
  auto fcost = [](long long k) -> long long {
    // phase-specific cost of one fat unit in skinny-unit equivalents (phase B's skinny units are slower, so its ratio is lower)
    const int fc = BIG ? (PB ? OKC_FCOSTBB : OKC_FCOSTB) : (PB ? OKC_FCOSTSB : OKC_FCOST);
    return k > 0 ? (long long)fc * k : 0;
  };
  const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);  // total cost = G x level
  long long wA = T - (long long)G * fcost(q + 1); if (wA < 0) wA = 0;
  long long wB = T - (long long)G * fcost(q); if (wB < 0) wB = 0;
  auto W = [&](int cc) -> long long { return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB; };
  const long long WG = W(G);
  if (nF > 0 && WG > 0) {
    // split point of CTA x: floor(nS * W(x) / WG) in float (one formula for both neighbours, so the shares tile [0, nS))
    const float sc = __fdividef((float)nS, (float)WG);
    auto split = [&](int x) -> int {
      if (x >= G) return nS;
      const int v = __float2int_rz((float)W(x) * sc);
      return v < nS ? v : nS;
    };
    v0 = split(c); v1 = split(c + 1);
  } else {
    v0 = muldiv_g(nS, c, G, rG); v1 = muldiv_g(nS, c + 1, G, rG);
  }
}

#if OKC_WGS
// ---------------------------------------------------------------- WGS: RS-wgmma for every job (row split, stream-K)
// Unit = (job, 256-row block): phase A 32 per job, phase B 16, each 16 stages of 256 K. Stage = 36 KB of weights,
// for each warpgroup q its 64 rows: 8 KB codes [grp][warp][lane][4 words] (natural mma k order) + 1 KB scales
// [grp][warp][g][h][j]; the stage's x slice (the job's token rows, rounded up to 8, x 256 K as wgmma B core matrices
// [n8][32 k8][8 rows][16 B]) sits in its own ring. Warpgroup q accumulates its 64 rows over K with wgmma m64nNk16
// (A = dequantized codes in registers, N = 8 * n-tiles) and runs its own epilogue (rows g / g + 8 are gate / up).
// Work is split by cost-weighted stage ranges (stream-K): a unit cut between two CTAs adds its partial sums into a
// global buffer (indexed by the CTA boundary) and the second contributor runs the epilogue.
#ifndef OKC_WGSNX
#define OKC_WGSNX 3                             // x ring slots
#endif
constexpr int WGS_NS = 3;                       // weight ring slots (36 KB; freed as soon as the codes are in registers)
constexpr int WGS_NX = OKC_WGSNX;               // x ring slots (freed when the stage's last wgmma retired)
constexpr int WGS_NT = FT_T / 8;                // max n-tiles of a job
constexpr int WGS_PIECE = 9216;                 // one warpgroup's weights in a stage
constexpr int WGS_PIECE_G = OKC_S5 ? 8192 + 768 : WGS_PIECE;  // (s5) in the stage as copied
constexpr int WGS_XS = WGS_NT * 4096;           // an x slot: up to FT_T rows x 256 K
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;  // barrier indices
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int WGS_SLOTS = 160;                  // fixup slots per phase (>= grid + 1)
constexpr int WGS_FIXW = WGS_NT * 512;          // floats per (slot, warpgroup): [n-tile][128 threads][4]
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;  // + doneAs
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}
// per-stage cost by n-tiles (1..8), phase A and phase B (relative units, <= 255; fit on per-CTA phase times at
// bs 96..256, t_fit2.py): tuner knobs OKC_WGSA / OKC_WGSB = 8 comma-separated values each
#ifndef OKC_HXTAB
#define OKC_HXTAB 0  // (hx) 0: the tables below; k > 0: hx_patch.HXTABS[k]
#endif
#if OKC_HXTAB == 1 && !defined(OKC_WGSA)
#define OKC_WGSA 111, 142, 142, 186, 186, 186, 200, 207
#define OKC_WGSB 98, 117, 128, 154, 154, 154, 156, 174
#endif
#ifndef OKC_WGSA
#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207  // tuner combo_m798 on v182x (Oct 26: bs32 +0.45, bs128 +0.94, bs256 +0.17%)
#endif
#ifndef OKC_WGSB
#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174
#endif
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr int WGS_CA[8] = {OKC_WGSA};
constexpr int WGS_CB[8] = {OKC_WGSB};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#ifndef OKC_WGSPROF
#define OKC_WGSPROF 0  // dev: per-warpgroup cycle counters (drain, fixup, epilogue) in p.dbg after the timeline slots
#endif
#ifndef OKC_WGSREORD
#define OKC_WGSREORD 1  // WGS: phase A starts with the trailing partial unit (see wgs_split)
#endif
#ifndef OKC_GATHB
#define OKC_GATHB 8  // WGS: x rows gathered per batch (loads first, then stores); 0 = one row at a time
#endif
#ifndef OKC_WGSPR
#define OKC_WGSPR 1  // WGS: the x producer warp computes the stage ranges while the consumers gather
#endif
#ifndef OKC_WGSDFIN
#define OKC_WGSDFIN 2  // WGS: stream-K split units finished by a designated share (see wgs_flush): bit0 phase A, bit1 phase B
#endif
#ifndef OKC_WGSFCI
#define OKC_WGSFCI 3
#endif
#ifndef OKC_WGSGS
#define OKC_WGSGS 2  // WGS: k16 steps per wgmma commit group (4 serializes the N=16..32 variants at 96 registers: C7512)
#endif
#ifndef OKC_WGSFIT
#define OKC_WGSFIT 0  // dev (debug builds): dbg slots 6/7 = per-phase stage counts by n-tiles (else: ranges / gather times)
#endif
#ifndef OKC_WGSDBG
#define OKC_WGSDBG 0  // dev: WGS waits time out with a printf + trap (tag says which wait)
#endif
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {
#if OKC_WGSDBG
  uint32_t ok = 0;
  for (long long it = 0; it < (1ll << 22); ++it) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
    if (ok) return;
  }
  printf("WGS hang: block %d thread %d tag %d parity %u\n", (int)blockIdx.x, (int)TIDX, tag, parity);
  __trap();
#else
  (void)tag;
  mbar_wait(bar, parity);
#endif
}
template <int NTT> struct WGSMMA;
template <> struct WGSMMA<1> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<2> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<3> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<4> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<5> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<6> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<7> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<8> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(OKC_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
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
  const int ue = ((g1 - 1) >> 4) << 4;  // first stage of the unit holding the range's last stage
  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)

#ifndef OKC_SXEW
#define OKC_SXEW 0  // (sx) weights / x producers start right after the stage ranges, not after the x gather
#endif
#ifndef OKC_SXDX
#define OKC_SXDX 0  // (sx) the CTA's first OKC_SXDX phase-A x stages straight from x (x producer, cp.async)
#endif
#ifndef OKC_SXREL
#define OKC_SXREL 0  // (sx) the gather's xready release by the x producer, not on the consumers' path
#endif
#ifndef OKC_SXDBG
#define OKC_SXDBG 0  // (sx, dev) start-up stamps (with OKC_DEBUG)
#endif
#ifndef OKC_SXWR
#define OKC_SXWR 0  // (sx) the stage ranges by the whole x producer warp (scan + parallel searches), same values
#endif
#ifndef OKC_SXEWK
#define OKC_SXEWK 3  // (sx) with OKC_SXEW: weight stages issued before the consumers' gather is done (3 = no gate)
#endif
#ifndef OKC_SXGJ
#define OKC_SXGJ 0  // (sx) gather: the first row's job by binary search (not a scan from job 0)
#endif
#ifndef OKC_SXW0F
#define OKC_SXW0F 0  // (sx) weights warp: after K (1..2) stages, wait until stage 0 has landed before the next
#endif
#ifndef OKC_SXPF
#define OKC_SXPF 0  // (sx) x warp, right after the ranges: one L2 prefetch line in each of the first K weight stages
#endif
#ifndef OKC_SXWARM
#define OKC_SXWARM 0  // (sx) 1: the x warp runs the stage-range code on a dummy table before its PDL wait (i-cache warm-up)
#endif
#if OKC_SXWR && !(OKC_WGS && OKC_WGSPR)
#error "(sx) OKC_SXWR needs the WGS build with OKC_WGSPR"
#endif
#define SXT2(k) do { if (OKC_DEBUG && OKC_SXDBG && p.dbg) p.dbg[(2 * gridDim.x + blockIdx.x) * 8 + (k)] = gtimer(); } while (0)
__device__ void sx_ranges_warp(Smem& S);  // (sx) below
#if (OKC_SXEW && !(OKC_WGS && OKC_WGSPR)) || ((OKC_SXDX || OKC_SXREL) && !OKC_SXEW) || OKC_SXDX < 0 || OKC_SXDX > 3
#error "(sx) OKC_SXEW needs the WGS build with OKC_WGSPR; OKC_SXDX (0..3) / OKC_SXREL need OKC_SXEW"
#endif
#define SXT(k) do { if (OKC_DEBUG && OKC_SXDBG && p.dbg) p.dbg[(gridDim.x + blockIdx.x) * 8 + (k)] = gtimer(); } while (0)
#if OKC_SXEW
// (sx) the x producer warp (all lanes): this CTA's first OKC_SXDX phase-A x stages, straight from the row-major x into
// the x ring's wgmma B layout, landed and fenced for the async proxy, then the slots' full barriers (count 1) arrived.
// Returns how many stages it filled (the issue loop skips them).
__device__ __forceinline__ int sx_direct(const Params& p, Smem& S, unsigned char* xring) {
#if OKC_SXDX
  const int lane = TIDX & 31;
  const int g0 = S.wgr[0], g1 = S.wgr[1], sp = wgs_split(0, g0, g1);
  // (every job keeps at least one x-ring stage, so xready of every job is complete before its phase-B credits and its
  // reset at the launch's end: a job has 512 phase-A stages, at most OKC_SXDX of them direct per CTA)
  const int nd = (int)gridDim.x * OKC_SXDX < 512 ? min(OKC_SXDX, g1 - g0) : 0;
#pragma unroll 1
  for (int i = 0, gs = sp; i < nd; ++i, ++gs) {
    if (gs == g1) gs = g0;  // the same stage order as the issue loop
    const int j = gs >> 9, st = gs & 15;
    const int cnt = S.jC[j], jst = S.jS[j];
    const uint32_t slot = smem_u32(xring + i * WGS_XS) + (uint32_t)lane * 128u;
    const __nv_bfloat16* src = p.x + st * 256 + lane * 8;
#pragma unroll 4
    for (int r = 0; r < cnt; ++r) {
      const int tok = S.ent[jst + r] >> 3;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                   ::"r"(slot + (uint32_t)(((r >> 3) * 32 * 8 + (r & 7)) * 16)), "l"(src + (size_t)tok * HD) : "memory");
    }
  }
  asm volatile("cp.async.wait_all;\n" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // generic-proxy smem writes -> wgmma (async proxy)
  __syncwarp();
  if (lane == 0) {
    for (int i = 0; i < nd; ++i) mbar_arrive1(S.bars + BX_F + i);
    SXT(2);
  }
  return nd;
#else
  (void)p; (void)S; (void)xring;
  return 0;
#endif
}
#endif
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
#if OKC_SXEW
  asm volatile("bar.sync 9, 64;\n" ::: "memory");  // (sx) the x producer has computed the stage ranges
#else
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
#endif
#if OKC_SXEW && OKC_SXEWK < 3
  bool gated = false;  // (sx) every lane follows the loop to the barrier-12 gate (bar.sync is warp-aligned)
#else
  if ((TIDX & 31) != 0) return;
#endif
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
#if OKC_SXEW && OKC_SXEWK < 3
      if (n == OKC_SXEWK && !gated) {  // (sx) the consumers' gather is done
        __syncwarp();
        asm volatile("bar.sync 12, %0;\n" ::"n"(NT + 32) : "memory");
        gated = true;
      }
      if ((TIDX & 31) != 0) continue;  // (sx: lanes 1..31 only follow the loop for barrier 12)
#endif
#if OKC_SXW0F
      if (n == OKC_SXW0F) mbar_wait(S.bars + BW_F, 0);  // (sx) stage 0 has landed
#endif
#if OKC_SWWP
      static_assert(OKC_SWWP >= 1 && OKC_SWWP <= 2, "(sw) OKC_SWWP: 1..2 stages in flight (WGS_NS = 3)");
      if (n >= OKC_SWWP) {  // (sw) stage n - K has landed (its slot cannot have been re-armed: n - K + WGS_NS > n)
        const int pn = n - OKC_SWWP;
        mbar_wait(S.bars + BW_F + pn % WGS_NS, (uint32_t)(pn / WGS_NS) & 1u);
      }
#endif
      if (n >= WGS_NS) {
        wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
        if (n == WGS_NS) SXT(5);
      }
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_G;  // (s5)
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_G) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_G), "r"(smem_u32(bar)) L2H_ARG : "memory");
      if (n == 0) SXT(4);
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
  }
#if OKC_SXEW && OKC_SXEWK < 3
  if (!gated) {
    __syncwarp();
    asm volatile("bar.sync 12, %0;\n" ::"n"(NT + 32) : "memory");
  }
#endif
}
// x producer: one bulk copy per stage (lane 0): the job's x slice for the stage is contiguous in xA (phase A, written
// by every CTA's gather pass at the start) or xB (phase B, written by the phase-A epilogues), N_pad x 512 B
constexpr int WGS_XROWS = EMAX + 8 * JMAX;  // padded rows of all jobs, upper bound
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
#if OKC_WGSPR
  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the
  // stage ranges while the consumers gather phase A's x
#if OKC_SXWARM
  // (sx) one call site, two passes: pass 0 (before this warp's PDL wait) runs the range code on a 1-job table in
  // scratch smem in the x ring (instruction-cache warm-up), pass 1 the real ranges after barrier 7
  {
    Smem& F = *reinterpret_cast<Smem*>(ring + 32768);
    if ((TIDX & 31) == 0) { F.njF = 0; F.njS = 1; F.jC[0] = 64; }
    __syncwarp();
  }
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    if (pass) {
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("griddepcontrol.wait;\n" ::: "memory");
      asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
    }
    Smem& T = pass ? S : *reinterpret_cast<Smem*>(ring + 32768);
#if OKC_SXWR
    sx_ranges_warp(T);
#else
    if ((TIDX & 31) == 0) wgs_ranges(p, T);
    __syncwarp();
#endif
  }
  if ((TIDX & 31) == 0) SXT2(3);
#else
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  if ((TIDX & 31) == 0) SXT2(2);
#if OKC_SXWR
  sx_ranges_warp(S);  // (sx)
#else
  if ((TIDX & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
#endif
  if ((TIDX & 31) == 0) SXT2(3);
#endif
#endif
#if OKC_SXPF
  if ((TIDX & 31) < OKC_SXPF) {  // (sx) lane i: phase-A stage i of this CTA
    const int g0 = S.wgr[0], g1 = S.wgr[1], i = TIDX & 31;
    if (i < g1 - g0) {
      int gs = wgs_split(0, g0, g1) + i;
      if (gs >= g1) gs = g0 + (gs - g1);
      const int u = gs >> 4, j = u >> 5;
      const unsigned char* src = p.wAs + ((size_t)(((S.jE[j] << 5) + (u & 31)) * 16 + (gs & 15))) * (size_t)UNIT_G;
      asm volatile("prefetch.global.L2 [%0];\n" ::"l"(src));
    }
  }
  __syncwarp();
#endif
#if OKC_SXEW
  // (sx) the ranges go to the weights producer (barrier 9) and the consumers (barrier 10) at once
  if ((TIDX & 31) == 0) SXT(1);
  asm volatile("bar.arrive 9, 64;\n" ::: "memory");
  asm volatile("bar.arrive 10, %0;\n" ::"n"(NT + 32) : "memory");
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  const int nd = sx_direct(p, S, xring);
  // jrow (consumers arrive after their scan, or after their gather stores with OKC_SXREL)
  asm volatile("bar.sync 11, %0;\n" ::"n"(NT + 32) : "memory");
  if ((TIDX & 31) != 0) return;
#if OKC_SXREL
  {  // (sx) this CTA's gathered rows per job into xready (as wgs_gather's thread 0 did)
    const int nj = S.njF + S.njS, R = S.jrow[nj];
    const float rG = __fdividef(1.f, (float)gridDim.x);
    const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");
      q = e;
    }
  }
#endif
#else
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((TIDX & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  constexpr int nd = 0;
#endif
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
      if (!pb && i < nd) {  // (sx) filled by sx_direct
        if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
        continue;
      }
      if (n >= WGS_NX) {
        wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
        if (n == WGS_NX) SXT(6);
      }
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb && !(OKC_WGSX & 8)) { while (dk_lt(p.xready + j, npad)) __nanosleep(32); }  // every row gathered
      }
      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
      if (!pb && i == nd) SXT(3);
      if (pb && !(OKC_WGSX & 8)) { while (dk_lt(p.doneAs + j * 16 + st, 8)) __nanosleep(32); }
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
  const int tid = TIDX, nj = S.njF + S.njS;
  const int R = S.jrow[nj];  // R * G < 2^24: exact float muldiv, no divide routine
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;
#if OKC_SXGJ
  {  // (sx) last j with jrow[j] <= q0 (q0 < R = jrow[nj] when the CTA has rows)
    int lo = 0, hi = nj;
    while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (S.jrow[mid] <= q0) lo = mid; else hi = mid; }
    j = lo;
  }
#endif
#if OKC_GATHB
  // all of a batch's row loads first, then the stores: one x row at a time was one dependent HBM round trip per row
  // (the next row's load could not move above the previous row's store: they may alias), 1.3-7 us at bs256
  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
  constexpr int GB = OKC_GATHB;
#if OKC_MGNORM
  static_assert(OKC_KPERM, "(mg3) OKC_MGNORM: the WGS gather fold is in the KPERM path only");
  float2 mgw4[4];  // (mg3) this thread's pre-norm weights (the same K columns in every row)
  if (q0 < q1) {
    const int G = tid & 31;
    const float2* wq = reinterpret_cast<const float2*>(p.mgw) + (tid >> 5) * 128 + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
#pragma unroll
    for (int i = 0; i < 4; ++i) mgw4[i] = __ldg(wq + 32 * i);
  }
#endif
  for (int qb = q0; qb < q1; qb += GB) {
    uint4 v[GB];
    uint4* d[GB];
#if OKC_MGNORM
    int mtk[GB];
#endif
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
#if OKC_KPERM
          {  // (ag, KPERM) chunk G of stage tid >> 5 holds bf16 pairs (u32) at 8 ((G >> 1) & 3) + 2 (G >> 3) + (G & 1) + 32 i
            const int G = tid & 31;
            const unsigned* xs = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256)
                                 + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));
            v[k] = make_uint4(__ldg(xs), __ldg(xs + 32), __ldg(xs + 64), __ldg(xs + 96));
#if OKC_MGNORM
            mtk[k] = S.ent[S.jS[j] + r] >> 3;
#endif
          }
#else
          v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD) + tid);
#endif
        }
      }
    }
#if OKC_MGNORM && OKC_MGOV
    if (qb == q0) asm volatile("bar.sync 13, %0;\n" ::"n"(NT + 32) : "memory");  // (mg3) S.mgrs (first loads in flight)
#endif
#pragma unroll
    for (int k = 0; k < GB; ++k)
#if OKC_MGNORM
      if (d[k]) {
        const float rs = S.mgrs[mtk[k]];
        *d[k] = make_uint4(mg_nrm2(v[k].x, rs, mgw4[0].x, mgw4[0].y), mg_nrm2(v[k].y, rs, mgw4[1].x, mgw4[1].y),
                           mg_nrm2(v[k].z, rs, mgw4[2].x, mgw4[2].y), mg_nrm2(v[k].w, rs, mgw4[3].x, mgw4[3].y));
      }
#else
      if (d[k]) *d[k] = v[k];
#endif
  }
#if OKC_MGNORM && OKC_MGOV
  if (q0 >= q1) asm volatile("bar.sync 13, %0;\n" ::"n"(NT + 32) : "memory");  // (mg3) (a CTA without rows)
#endif
  if (tid == 0) SXT(7);
#else
  static_assert(!OKC_KPERM, "OKC_KPERM: the permuted x gather is in the OKC_GATHB path only");
  for (int q = q0; q < q1; ++q) {
    while (S.jrow[j + 1] <= q) ++j;
    const int r = q - S.jrow[j], cnt = S.jC[j];
    if (r < cnt) {
      const int ntt = (cnt + 7) >> 3;
      const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD);
      uint4* dst = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD);
      for (int kc = tid; kc < HD / 8; kc += NT) {  // 16 B chunk kc: stage kc >> 5, k8 kc & 31
        const uint4 v = __ldg(src + kc);
        dst[(((kc >> 5) * ntt + (r >> 3)) * 32 + (kc & 31)) * 8 + (r & 7)] = v;
      }
    }
  }
#endif
#if OKC_SXREL
  asm volatile("bar.arrive 11, %0;\n" ::"n"(NT + 32) : "memory");  // (sx) the x producer releases them
  return;
#endif
  CTA_SYNC();
  if (tid == 0) {  // count this CTA's rows per job (release: the CTA's stores are ordered before by the barrier)
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.jrow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.jrow[jj + 1]);
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");
      q = e;
    }
  }
}
// Work left from the previous segment, done after the next segment's first wgmma group (so the stores and atomics it
// waits for have long completed): kind 1 = release doneA for job j (phase A), kind 2 = add the stage count of a split
// unit's share and, if that completes the unit, read the summed partials back and run its epilogue.
struct WgsPend { int kind, u, slot, nst; };
#if OKC_SWYBF
__device__ __forceinline__ float sw_bf_lo(uint32_t w) { return __uint_as_float(w << 16); }  // (sw)
__device__ __forceinline__ float sw_bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ void sw_unpack8(const uint4 v, float4& a, float4& b) {
  a = make_float4(sw_bf_lo(v.x), sw_bf_hi(v.x), sw_bf_lo(v.y), sw_bf_hi(v.y));
  b = make_float4(sw_bf_lo(v.z), sw_bf_hi(v.z), sw_bf_lo(v.w), sw_bf_hi(v.w));
}
#endif
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = TIDX & 31, g = lane >> 2, t = lane & 3;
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
#if OKC_MGNORM2
        const float mrs = S.mgrs[S.ent[jst + tk] >> 3];  // (mg3 v2) the token's rs: gate and up, before SiLU
        const float gt = d4[h] * gsc * mrs, up = d4[2 + h] * gsc * mrs;
#else
        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
#endif
        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16(probe_q(v)));
      }
    }
  } else {
#if OKC_WGSFINSS
    // y rows only: the per-route sum of squares is formed by the final pass from these rows (no shuffles / atomics)
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = p.gsB[e] * TWO62;
    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
#if OKC_SWYBF == 2
    float rv[2];  // (sw) the partner's value this lane stores: even g gets column n0 + 1, odd g column n0 + 7
#pragma unroll
    for (int h = 0; h < 2; ++h) rv[h] = __shfl_xor_sync(0xffffffffu, (g & 1) ? d4[h] * w0 : d4[2 + h] * w1, 4);
#endif
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
#if OKC_SWYBF == 1
        __nv_bfloat16* yb16 = reinterpret_cast<__nv_bfloat16*>(p.ybuf) + (size_t)(jst + tk) * HD + n0;  // (sw)
        st_keep_bf16(yb16, __float2bfloat16(d4[h] * w0));
        st_keep_bf16(yb16 + 8, __float2bfloat16(d4[2 + h] * w1));
#elif OKC_SWYBF == 2
        // (sw) one BF16 pair per token: even g holds columns n0, n0 + 1 (its own and the partner's), odd g n0 + 7, n0 + 8
        const __nv_bfloat162 pr = (g & 1) ? __floats2bfloat162_rn(rv[h], d4[2 + h] * w1) : __floats2bfloat162_rn(d4[h] * w0, rv[h]);
        st_keep_f32(reinterpret_cast<float*>(reinterpret_cast<__nv_bfloat16*>(p.ybuf) + (size_t)(jst + tk) * HD + n0 + ((g & 1) ? 7 : 0)),
                    __uint_as_float(*reinterpret_cast<const uint32_t*>(&pr)));
#else
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
#endif
      }
    }
#else
    float sq[2];
    epi_B(p, jst, cnt, nt * 8 + 2 * t, r16 * 16 + g, p.gsB[e] * TWO62, d4, sq);
    ss_reduce_add(p, jst, cnt, nt * 8 + 2 * t, sq, g);
#endif
  }
}
template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
  if (pd.kind == 0) return;
  const int tid = TIDX, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  if (pd.kind == 1) {
    // release (cumulative over the warpgroup's epilogue stores ordered by the barrier); pairs with the producer's
    // acquire. Unit ub wrote inter columns ub*128 .. +127: half of phase B stage ub / 2
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;  // designated finisher in this phase
  if constexpr (DF) {
  // designated finisher (kind 3): the share processed last in time by construction (phase A: the one holding the
  // unit's last stage, run early by the reorder; phase B: the one holding stage 0, at its CTA's end). The others just
  // count with a fire-and-forget release (no atomic round trip, no drain wait); the finisher waits for their counts
  if (pd.kind == 2) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(fc), "r"(pd.nst) : "memory");
    pd.kind = 0;
    return;
  }
  if (wt == 0) { while (dk_lt(fc, 16 - pd.nst)) __nanosleep(32); }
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
#if !OKC_NOFENCE  // (ag2) NOFENCE after alygg77/okc-muse-spark-kernels (Apache-2.0, Copyright 2026 alygg77, docs/NEGATIVE_RESULTS.md
  // MoE 3): wt 0's acquire (atom.acq_rel / the acquire poll) + the warpgroup bar.sync already order the peers' partials
  // before these __ldcg reads (PTX: release -> acquire -> bar.sync is causality order); the per-thread GPU fence is redundant
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#endif
  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
  // two n-tiles' loads in flight before their zeroing stores and epilogues (the scout): one at a time, each load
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
  if (!PB) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
  }
}
// one segment (stages [s0, s1) of unit u) on NTT n-tiles: accumulate, then finish (whole unit) or hand off (split)
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd) {
  const int tid = TIDX, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = 16u + p.zero;  // opaque 16: the scale decode's multiply stays an IMAD (FMA pipe)
#if OKC_DK3  // (dk) the OR constant, opaque: one register (k16c's, now unused) instead of a
  // second LOP3 per step
  static_assert(OKC_WGSSC2 && !OKC_S5, "OKC_DK3: WGSSC2 8-bit scales");
  const uint32_t dkC = 0x60006000u + p.zero;
#endif
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)
  // k16 steps per commit group: the whole function shares one register budget (96 at 544 threads) and ptxas
  // serializes every wgmma if any pipeline does not fit (C7512), so the wide-N variants commit 2 steps at a time
  constexpr int GS = OKC_WGSGS;
  uint32_t af[2][GS][4];
  int prev = -1;  // x slot the last committed group may still read
#if OKC_WGSDESC0
  // slot-0 descriptor and code pointer, once per segment: a stage adds its slot's offset (the address field cannot
  // carry: shared addresses >> 4 stay below 2^14) instead of rebuilding the descriptor (~8 uniform ops per stage)
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE_G;
#endif
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
#if OKC_WGSDESC0
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
#else
    const unsigned char* pc = ring + ws * UNIT_BYTES + wg * WGS_PIECE_G;
#endif
    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
#if OKC_WGSDESC0
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
#else
    const uint64_t xd = wg_desc(xring_s + xs * WGS_XS, 128, 4096);
#endif
#if OKC_DK1  // (dk)
    static_assert(OKC_WGSDESC0, "OKC_DK1 needs OKC_WGSDESC0");
#define DK_XD(o) dk_lo_add(xd, (uint32_t)(o))
#else
#define DK_XD(o) (xd + (uint64_t)(o))
#endif
    // codes and scales one 4-step group at a time (fewer live registers)
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
#if OKC_S5
    // (s5) rows (g, g+8): 6 words [wp][g] = slot 0 base, slot 1 + 4 lg + js the pair of k16 step (lg, js)
#define S5P(o) (*reinterpret_cast<const uint2*>(pc + 8192 + (wp * 8 + g) * 24 + (o)))
    const uint2 s5w01 = S5P(0);
    uint2 s5w23 = OKC_S5LD == 1 ? S5P(8) : make_uint2(0u, 0u), s5w45 = OKC_S5LD == 1 ? S5P(16) : make_uint2(0u, 0u);
    const uint32_t s5K = s5pair(s5w01.x, 0, k16c, S5_K0);
#elif OKC_KPERM
    static_assert(OKC_WGSSC2 && !OKC_S5, "OKC_KPERM: 8-bit [j][h] scales");
    const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);  // (ag, KPERM) this lane's 4 steps
#else
    uint2 scn = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 8 + g) * 8);
#endif
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
#if OKC_S5
      if (OKC_S5LD != 1 && lg == (OKC_S5LD == 2 ? 1 : 0)) s5w23 = S5P(8);  // (s5) slots 6..11: lg 1 / 2
      if (OKC_S5LD != 1 && lg == 2) s5w45 = S5P(16);  // (s5) slots 12..17: lg 2 (js 3) / 3
#elif OKC_KPERM
      const uint2 scg = scs;  // (ag, KPERM) the same 4 scale pairs in every load group: built once per stage
#else
      const uint2 scg = scn;
#endif
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
#if !OKC_S5 && !OKC_KPERM
        scn = *reinterpret_cast<const uint2*>(pc + 8192 + (((lg + 1) * 4 + wp) * 8 + g) * 8);
#endif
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
#if OKC_S5
          {
            constexpr int s5s = 1;  // (s5) slot of this step's pair: 1 + 4 lg + js
            const int sl5 = s5s + lg * 4 + js, wi = sl5 / 3;
            const uint32_t s5w = wi == 0 ? s5w01.x : wi == 1 ? s5w01.y : wi == 2 ? s5w23.x : wi == 3 ? s5w23.y : wi == 4 ? s5w45.x : s5w45.y;
            const uint32_t sgp = s5pair(s5w, sl5 % 3, k16c, s5K);
            af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);
            af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);
          }
#elif OKC_WGSSC2
          // scales stored [j][h] (rows g, g+8 of step j side by side): one PRMT + one IMAD build both rows' scales in
          // one bf16x2, and the multiplies broadcast its halves (HMUL2 .H0_H0 / .H1_H1): 2 instructions per k16 fewer
#if OKC_DK3  // (dk) word = steps (2i, 2i+1): code & 0x3F of rows (g, g+8) at bits (4, 20) / (10, 26). Every code
          // has bit 6 set and bit 7 clear (host-checked), so code * 16 + 0x5C00 = 0x6000 | (code & 0x3F) << 4: one LOP3
          // (even step) or IMAD.HI (x 2^26 = >> 6, FMA pipe; an asm immediate, so ptxas keeps the multiply) + LOP3
          // (odd step) give the PRMT + IMAD decode's exact bits: 1.5 instead of 2 instructions, ALU-pipe count unchanged
          const uint32_t sw = js < 2 ? scg.x : scg.y;
          uint32_t s6 = sw;
          if (js & 1) {
#if OKC_DK3 == 2  // (odd step by SHF: ALU pipe)
            s6 = sw >> 6;
#else
            asm("mul.hi.u32 %0, %1, 67108864;" : "=r"(s6) : "r"(sw));
#endif
          }
          const uint32_t sgp = (s6 & 0x03F003F0u) | dkC;
#else
          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
#endif
          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);
          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);
#else
          const uint32_t sg = SCDK(scg.x, js, k16c), s8 = SCDK(scg.y, js, k16c);
          af[ci & 1][jj][0] = bmul2(r0, sg); af[ci & 1][jj][1] = bmul2(r1, s8);
          af[ci & 1][jj][2] = bmul2(r2, sg); af[ci & 1][jj][3] = bmul2(r3, s8);
#endif
        }
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < GS; ++jj) {
          if (FIRST && ci == 0 && jj == 0)
            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], DK_XD(0));  // (dk)
          else
            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],
                             DK_XD((lg * 4 + h * GS + jj) * 16));  // (dk)
        }
        wg_commit();
        wg_wait<1>();
        if (ci == 0) {
          if (prev >= 0) {  // the previous stage's last group just retired: its x slot is free
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
            prev = -1;
          }
        }
        // the previous segment's deferred work, behind group OKC_WGSFCI of the first stage (scout: CI 3 lets this WG's
        // own red.adds / epilogue stores drain a little longer before the count / release atomics: +0.5-1%)
        if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);
      }
    }
#undef DK_XD
    prev = xs;
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  wg_wait<0>();
  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
  if (OKC_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }
  if (slot >= 0) {  // a share of a unit split between CTAs: add it now, count it later (deferred)
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
    // kind 3: this share finishes the unit (designated finisher, OKC_WGSDFIN): phase A the share holding stage 15,
    // phase B the one holding stage 0
    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred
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
#if OKC_FT_T > 8
      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;
#endif
#if OKC_FT_T > 32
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
// cost-weighted stage ranges: per-stage cost by the job's n-tiles, a prefix per job and phase (S.wcp, S.wcpB)
// all 32-bit (tot * c < 2^32: tot <= 136 jobs x 512 stages x 255 x 132): no 64-bit divide subroutine calls, which run
// from a cold instruction cache at the start of every launch
__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {
  uint32_t acc = 0, accB = 0;
  for (int j = 0; j < nj; ++j) {
    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;
    acc += (uint32_t)wgs_cost(0, S.jC[j]) << 9;
    accB += (uint32_t)wgs_cost(1, S.jC[j]) << 8;
  }
  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
  S.wtot = acc; S.wtotB = accB;
}
// stage at cost position x (phase pb), the stage whose cost interval holds x
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;  // job: last j with prefix(j) <= x
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);
  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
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
#if OKC_DEBUG && OKC_WGSFIT
  if (p.dbg) {  // per-phase stage counts by n-tiles (bytes 0..7), for the cost-model fit
    for (int pb = 0; pb < 2; ++pb) {
      unsigned long long pk = 0;
      for (int gs = S.wgr[2 * pb]; gs < S.wgr[2 * pb + 1]; ++gs) {
        const int nt = (S.jC[gs >> (9 - pb)] + 7) >> 3;
        pk += 1ull << (8 * (nt - 1));
      }
      p.dbg[blockIdx.x * 8 + 6 + pb] = pk;
    }
  }
#endif
}
// (sx) wgs_ranges by a whole warp: per-job costs in lanes (inclusive warp scan, 32 jobs a round), then the 4 range
// ends (phase A / B, this CTA's start / end) by wgs_stage_at in lanes 0..3. Same values as wgs_ranges.
__device__ __noinline__ void sx_ranges_warp(Smem& S) {
  const int lane = TIDX & 31, nj = S.njF + S.njS;
  uint32_t ca = 0, cb = 0;
  for (int j0 = 0; j0 < nj; j0 += 32) {
    const int j = j0 + lane;
    const int cnt = j < nj ? S.jC[j] : 1;
    const uint32_t a = j < nj ? (uint32_t)wgs_cost(0, cnt) << 9 : 0u, b = j < nj ? (uint32_t)wgs_cost(1, cnt) << 8 : 0u;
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
    const int pb = lane >> 1, c = (int)blockIdx.x + (lane & 1), G = gridDim.x;
    const uint32_t tot = pb ? cb : ca;
    S.wgr[lane] = (lane & 1) && c == G ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  }
  __syncwarp();
}
// the CTA whose range holds stage s (the fixup slot of a split unit is the CTA holding its first stage)
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
  // largest c with floor(tot * c / G) < xe
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}
#endif

template <bool PB, bool BIG>
__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {
  const int njF = S.njF, njS = S.njS;
  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;
  const int nS = njS * rbs, nF = njF * ubs;
#if OKC_FATSTATIC
  // fat units first (round robin over CTAs), then a skinny share sized so every CTA carries the same cost
#if OKC_TINY
  if (nF > 0) __trap();  // tiny build (M <= 8): a job never has more than 8 tokens, so there are no fat units
#else
  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
#endif
  const int G = gridDim.x, c = blockIdx.x;
  int v0, v1;
  const int nSs = nS - dyn_pool(nS, G);  // static skinny units; [nSs, nS) is the run-time pool
  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);
  // cross-phase prefill: a CTA without phase-B fat units starts phase B with its skinny share, so phase A's last ring
  // refills already fetch those units (same split function as phase B uses)
  int cB0 = 0, cBn = 0;
  bool cpf = false;
  if (!PB) {
    const int nFB = njF * UB_B;
    if (c >= nFB) {
      int b1;
      skinny_split<BIG, true>(njS * RB_B - dyn_pool(njS * RB_B, G), nFB, G, c, cB0, b1);
      cBn = b1 - cB0;
      cpf = OKC_CPFF || njF == 0;
    }
  }
#if OKC_WS
  (void)cpf; (void)cBn;
  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);
#else
  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);
#endif
#else
  const int v0 = (int)((long long)nS * blockIdx.x / gridDim.x), v1 = (int)((long long)nS * (blockIdx.x + 1) / gridDim.x);
  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), false, 0, 0, nS, nS);
#if OKC_TINY
  if (nF > 0) __trap();  // tiny build (M <= 8): a job never has more than 8 tokens, so there are no fat units
#else
  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
#endif
#endif
}

// a volatile shared load at every use: hoisted, the pointer would stay live across the accumulate loops (96-register
// cap: spills)
__device__ __forceinline__ float* ss_cur() {
#if OKC_WGS
  unsigned long long v;
  asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));
  return reinterpret_cast<float*>(v);
#else
  return reinterpret_cast<const Smem*>(smem_raw)->ssp;  // the skinny / fat builds have registers to spare: let it hoist
#endif
}
#if OKC_BF
// (bf) this CTA's phase-B arrivals; warp 0, after a CTA barrier that follows every epilogue store of the CTA (the WS
// helper warp also fenced its own): per-job credits of its phase-B units / stages [b0, b1) (256 a job in both
// numberings; red.release, cumulative over the stores the barrier ordered) unless la, then (lane 0) the arrival count
// ((units << 8) + 1 CTA), whose old value is returned: bf_bump checks it at the CTA's end (no wait here), and with la
// it is awaited now for S.bfl (this CTA credited the last of nSB units).
__device__ __forceinline__ int bf_credit(const Params& p, Smem& S, int b0, int b1, int nSB, bool la) {
  const int tid = TIDX, G = gridDim.x;
  int* bb = bf_base(p);
  const int par = S.gen & 1;
  int* dB = bb + BF_DB + par * JMAX;
  int old = 0;
  if (!la && b1 > b0) {
    const int jf = b0 >> RB_B_LOG, jl = (b1 - 1) >> RB_B_LOG;
    for (int jj = jf + tid; jj <= jl; jj += 32) {
      const int k = min(b1, (jj + 1) * RB_B) - max(b0, jj * RB_B);
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(dB + jj), "r"(k) : "memory");
    }
  }
  if (tid == 0) {
    if (G > 255) bf_fail(p, 1);
    const int add = ((b1 - b0) << 8) + 1;
    asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(bb + BF_CNT + par), "r"(add) : "memory");
    if (la) S.bfl = (old + add == (nSB << 8) + G) ? 1 : 0;
  }
  return old;
}
// (bf) thread 0 at the CTA's end: the CTA that counted itself in last bumps the bf generation (every CTA read it at
// its start, before counting itself in)
__device__ __forceinline__ void bf_bump(const Params& p, const Smem& S, int old) {
  if (TIDX == 0 && (old & 255) == (int)gridDim.x - 1)
    asm volatile("st.relaxed.gpu.global.s32 [%0], %1;\n" ::"l"(bf_base(p) + BF_GEN), "r"(S.gen + 1) : "memory");
}
// (bf) wait until every job holding a route of token tk has all of its phase-B units / stages credited (warp w < 8 takes
// route w: the job is found by a warp ballot over the job table), then reset that job's phase-A flags for the next
// launch (every reader of them is past its wait by then). The caller syncs the CTA before reading the rows.
__device__ __forceinline__ void bf_wait_token(const Params& p, const Smem& S, int tk) {
  const int tid = TIDX, lane = tid & 31, warp = tid >> 5;
  if (warp < 8) {
    const int q = S.pos[tk * 8 + warp];
    if (q >= 0) {  // (warp-uniform)
      const int nj = S.njF + S.njS;
      int j = -1;
      for (int j0 = 0; j0 < nj; j0 += 32) {
        const int jj = j0 + lane;
        const unsigned b = __ballot_sync(0xffffffffu, jj < nj && S.jS[jj] <= q && q < S.jS[jj] + S.jC[jj]);
        if (b) { j = j0 + __ffs(b) - 1; break; }
      }
      if (j < 0) bf_fail(p, 3);
      if (lane == 0) bf_wait_ge(p, bf_base(p) + BF_DB + (S.gen & 1) * JMAX + j, RB_B, 2);
      __syncwarp();
#if OKC_WGS
      if (lane < 16) p.doneAs[j * 16 + lane] = 0;
      if (lane == 0) p.xready[j] = 0;
#else
      if (lane == 0) p.doneA[j] = 0;
#endif
    }
  }
}
#endif
#if OKC_BF && !OKC_WGS
// (bf) one final item: token tk, columns [col, col + 4) of this thread (vjeux's column final pass, same arithmetic)
__device__ __forceinline__ void bf_item(const Params& p, const Smem& S, int tk, int col, const float* wv) {
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  float ssv[8];
  float4 yv[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int q = S.pos[tk * 8 + s];
    ssv[s] = q >= 0 ? __ldcg(ss_cur() + q) : 0.f;
    yv[s] = q >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
  }
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (S.pos[tk * 8 + s] >= 0) {
      const float r = wv[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);
      acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w;
    }
  }
  __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
  uint2 o;
  o.x = *reinterpret_cast<uint32_t*>(&o0);
  o.y = *reinterpret_cast<uint32_t*>(&o1);
  *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;
}

// (bf) skinny builds: arrivals, then the final items of this CTA (each after its token's jobs), or (la) the whole final
// pass on the CTA that credited the last unit; CTAs without final items exit at once
__device__ __forceinline__ void bf_tail(const Params& p, Smem& S) {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // (no-op if OKC_BFTRIG triggered at the start)
  const int tid = TIDX, G = gridDim.x;
  constexpr int FSEG = HD / (NT * 4);
  static_assert(FSEG * NT * 4 == HD, "column final pass");
  const int nItems = p.M * FSEG;
  const bool la = OKC_BF == 2 && p.M <= OKC_BFLA;
  // the first item's route weights (inputs) before any wait
  const int it0 = la ? 0 : (int)blockIdx.x;
  const int tk0 = it0 < nItems ? it0 / FSEG : 0;
  float wv[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) wv[s] = (it0 < nItems && S.pos[tk0 * 8 + s] >= 0) ? __ldg(p.topk_w + tk0 * 8 + s) : 0.f;
  int old = 0;
  if (tid < 32) old = bf_credit(p, S, S.wsr[2], S.wsr[3], S.njS * RB_B, la);
  if (la) {
    CTA_SYNC();  // S.bfl
    DBG(4);
    if (S.bfl) {
      for (int j = tid; j < S.njS; j += NT) p.doneA[j] = 0;  // every phase-B unit is credited: no reader is left
      for (int tk = 0; tk < p.M; ++tk) {  // thread = 4 columns in each of the FSEG segments, 4 routes' loads at a time
        int qa[8], nv = 0;
        float wa[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) { qa[s] = -1; wa[s] = 0.f; }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
          const int q = S.pos[tk * 8 + s];
          if (q >= 0) {
            const float w = tk == tk0 ? wv[s] : __ldg(p.topk_w + tk * 8 + s);
#pragma unroll
            for (int k = 0; k < 8; ++k) if (k == nv) { qa[k] = q; wa[k] = w; }
            ++nv;
          }
        }
        float4 acc[FSEG];
#pragma unroll
        for (int f = 0; f < FSEG; ++f) acc[f] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c0 = 0; c0 < 8; c0 += 4) {
          if (c0 >= nv) break;
          float ssv[4];
          float4 yv[4][FSEG];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int q = qa[c0 + k];
            ssv[k] = q >= 0 ? __ldcg(ss_cur() + q) : 0.f;
#pragma unroll
            for (int f = 0; f < FSEG; ++f)
              yv[k][f] = q >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + f * (NT * 4) + tid * 4))
                                : make_float4(0.f, 0.f, 0.f, 0.f);
          }
#pragma unroll
          for (int k = 0; k < 4; ++k)
            if (qa[c0 + k] >= 0) {
              const float r = wa[c0 + k] * rsqrtf(ssv[k] * (1.f / HD) + 1e-8f);
#pragma unroll
              for (int f = 0; f < FSEG; ++f) {
                acc[f].x += r * yv[k][f].x; acc[f].y += r * yv[k][f].y; acc[f].z += r * yv[k][f].z; acc[f].w += r * yv[k][f].w;
              }
            }
        }
#pragma unroll
        for (int f = 0; f < FSEG; ++f) {
          __nv_bfloat162 o0 = __floats2bfloat162_rn(acc[f].x, acc[f].y), o1 = __floats2bfloat162_rn(acc[f].z, acc[f].w);
          uint2 o;
          o.x = *reinterpret_cast<uint32_t*>(&o0);
          o.y = *reinterpret_cast<uint32_t*>(&o1);
          *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + f * (NT * 4) + tid * 4) = o;
        }
      }
      DBG(5);
    }
    bf_bump(p, S, old);
    return;
  }
  // (no CTA barrier after the credits: warps 1..7 start their token's waits while warp 0's release completes)
  for (int it = blockIdx.x; it < nItems; it += G) {
    const int tk = it / FSEG;
    bf_wait_token(p, S, tk);
    CTA_SYNC();
    DBG(4);
    float w2[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) w2[s] = tk == tk0 ? wv[s] : (S.pos[tk * 8 + s] >= 0 ? __ldg(p.topk_w + tk * 8 + s) : 0.f);
    bf_item(p, S, tk, (it % FSEG) * (NT * 4) + tid * 4, w2);
    DBG(5);
  }
  bf_bump(p, S, old);
}
#endif
#if OKC_MGNORM
#endif
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = TIDX;
  DBG(0);
#if OKC_WGS && OKC_SXWARM
  static_assert(sizeof(Smem) <= 32768, "(sx) the warm-up's scratch Smem in the x ring");
#endif
  // programmatic dependent launch: everything below reads the previous kernel's outputs (routing, x) or writes
  // scratch, so wait for it here; without the launch attribute this returns at once
#if OKC_MGNORM && OKC_WS
  if (tid >= NT && tid < NT + 32) mg_w_issue(p, S);  // (mg3) the helper warp: pnw -> smem, before the PDL wait
#endif
#if OKC_WGS && OKC_SXWARM
  if (tid < NT + 32)  // (sx) the x producer warp waits in wgs_xproducer, after its warm-up
#endif
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if OKC_WGS
  if (tid == 0) SXT(0);
#endif
#if OKC_BFTRIG
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");  // (bf)
#endif
#if OKC_MGNORM
#if !((OKC_WS && OKC_TINY && !OKC_WGS) || (OKC_WGS && OKC_KPERM && OKC_GATHB && !(OKC_SXEW && OKC_SXDX)))
#error "(mg3) OKC_MGNORM: the skinny WS tiny-style builds (MID) or the WGS KPERM + GATHB builds (main32) only"
#endif
  if (tid >= NT && tid < NT + 32) {
#if OKC_WS && OKC_MGOV
    // (skinny: ws_helper loads the partials before its first WS_JOIN and sums them after its initial ring fill)
#else
#pragma unroll 1
    for (int t0 = 0; t0 < p.M; t0 += 16) mg_rs16(p, S, t0);  // 16 tokens a pass (MID: one pass)
#if OKC_WS
    asm volatile("cp.async.wait_all;\n" ::: "memory");  // (the pnw copy, before this warp's first WS_JOIN)
    __syncwarp();
#elif OKC_MGOV
    asm volatile("bar.arrive 13, %0;\n" ::"n"(NT + 32) : "memory");  // (mg3) S.mgrs for the gather's stores
#else
    asm volatile("bar.arrive 13, %0;\n" ::"n"(NT + 32) : "memory");  // (mg3) S.mgrs for the gather
#endif
#endif
  }
#endif
#if OKC_WS
#if OKC_MGWSI
  if (tid >= NT + 32) { mg_ws_issuer(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#endif
  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#endif
#if OKC_MGNORM2
#if !((OKC_WS && OKC_WSB && OKC_TINY && !OKC_WGS) || (OKC_WGS && !OKC_SXEW))
#error "(mg3) OKC_MGNORM2: the skinny WS (WSB) tiny-style builds or the WGS builds without SXEW only"
#endif
#if OKC_WGS
  if (tid >= NT && tid < NT + 32) {
#pragma unroll 1
    for (int t0 = 0; t0 < p.M; t0 += 16) {  // (mg3 v2) before this warp's first WS_JOIN in wgs_wproducer
      float4 v[OKC_MGNP / 8];
      mg2_rs_load(p, t0, v);
      mg2_rs_sum(p, S, t0, v);
    }
  }
#endif
#endif
#if OKC_WGS
  if (tid >= NT) {
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
#endif
#if FAST1_ON
  // tiny build (M <= 8): every touched expert is one skinny job, in expert order, so this CTA's first units follow
  // from the touched-expert mask alone; the last warp issues them before routing, off the cold-start critical path
  if (tid >= NT - 32) {
    const int ln = tid & 31;
#if OKC_SPLIT
    // per-expert entry counts -> jobs per expert (ceil(c / 8)) -> inclusive prefix over experts (lane = expert)
    S.fcnt[ln] = 0;
    __syncwarp();
    for (int i0 = 0; i0 < p.M * 8; i0 += 32) {
      const int i = i0 + ln;
      int e = -1;
      if (i < p.M * 8) { e = __ldg(p.topk_ids + i) - __ldg(p.lo_ptr); if (e < 0 || e >= p.nloc) e = -1; }
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && ln == __ffs(peers) - 1) atomicAdd(&S.fcnt[e], __popc(peers));
    }
    __syncwarp();
    int jincl = (S.fcnt[ln] + SK_T - 1) / SK_T;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jincl, d); if (ln >= d) jincl += v; }
    const int njob = __shfl_sync(0xffffffffu, jincl, 31);
    const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);
    const float rG1 = __fdividef(1.f, (float)gridDim.x);
    const int v01 = muldiv_g(nS1, blockIdx.x, gridDim.x, rG1), v11 = muldiv_g(nS1, blockIdx.x + 1, gridDim.x, rG1);
    const int n1 = min(OKC_FAST1, v11 - v01);
    int fex[OKC_FAST1 > 0 ? OKC_FAST1 : 1];
#pragma unroll
    for (int i = 0; i < OKC_FAST1; ++i) {
      const int jj = (v01 + i) >> RB_A_LOG;   // (n1 is warp-uniform: every lane runs the same ballots)
      fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;
    }
#elif OKC_F1EARLY
    // the topk loads go out first (E <= 64 in the tiny builds: two per lane at most) and lane 0 initializes the
    // barriers while they are in flight (the inits used to wait behind the cold loads)
    uint32_t m = 0;
    const int E8 = p.M * 8;
    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;
    if (ln == 0) {
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#if OKC_WS
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
#endif
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (ln < E8) { const int e = ev0 - __ldg(p.lo_ptr); if (e >= 0 && e < p.nloc) m |= 1u << e; }
    if (ln + 32 < E8) { const int e = ev1 - __ldg(p.lo_ptr); if (e >= 0 && e < p.nloc) m |= 1u << e; }
    for (int i = ln + 64; i < E8; i += 32) {  // (never in the tiny builds: M <= 8)
      const int e = __ldg(p.topk_ids + i) - __ldg(p.lo_ptr);
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    m = __reduce_or_sync(0xffffffffu, m);
#else
    uint32_t m = 0;
    for (int i = ln; i < p.M * 8; i += 32) {
      const int e = __ldg(p.topk_ids + i) - __ldg(p.lo_ptr);
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
    m = __reduce_or_sync(0xffffffffu, m);
#endif
    if (ln == 0) {
#if OKC_SPLIT || !OKC_F1EARLY
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#if OKC_WS
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
#endif
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
#if OKC_SPLIT
      const int v0 = v01, n = n1;
#else
      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);  // static part (pool tail claimed at run time)
      const float rG = __fdividef(1.f, (float)gridDim.x);
      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
      const int n = min(OKC_FAST1, v1 - v0);
#endif
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#if OKC_SPLIT
#pragma unroll
      for (int i = 0; i < OKC_FAST1; ++i) {
        if (i >= n) break;
        const int v = v0 + i;
        const int e = fex[i];
#else
      for (int i = 0; i < n; ++i) {
        const int v = v0 + i;
        const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);
#endif
        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_G;  // (s5)
        unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_G) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_G), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");
      }
      S.preissued = n > 0 ? n : 0;
    }
  }
#endif
#if OKC_XPF2
  // pull every token row of x into L2 now (one 128 B line per thread-iteration); the skinny jobs read them later
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
#endif
  for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {  // fp8 e4m3 code -> bf16x2(value * 2^64), computed (no global load)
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
#if !FAST1_ON
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
#if OKC_WGS
    // full slots (TMA tx), empty slots (one arrival per consumer warp), partials ready (every consumer thread),
    // partial buffer free (the epilogue warpgroup)
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#else
    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#endif
#else
    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, NT);
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
    S.preissued = 0;
#endif
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
    // the generation can only change at this launch's grid barrier, which every CTA reaches after this point
#if OKC_BF
    // (bf) bf launch generation (bumped by the last CTA to count itself in, after every CTA read it here)
    const int gen = ld_acquire(bf_base(p) + BF_GEN);
    S.gen = gen;
    S.ssp = reinterpret_cast<float*>(bf_base(p) + BF_SS) + (gen & 1) * EMAX;
#else
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);  // launch generation (bumped at the barrier)
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
#endif
  }
#if SKDYN
  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
#endif
  route(p, S);
#if OKC_WGS && OKC_WGSPR
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");  // the x producer computes the stage ranges
#endif
  DBG(1);
  {  // the previous launch's ss copy and barrier counter are the next launch's: zero them now (this CTA's share)
#if OKC_BF
    // (bf) the other copy of every bf flag (used by the previous bf launch, complete) for the next one
    {
      const int o = (S.gen + 1) & 1;
      int* bb = bf_base(p);
      float* oss = reinterpret_cast<float*>(bb + BF_SS) + o * EMAX;
      for (int i = blockIdx.x * NT + tid; i < EMAX + JMAX + 1; i += gridDim.x * NT) {
        if (i < EMAX) oss[i] = 0.f;
        else if (i < EMAX + JMAX) bb[BF_DB + o * JMAX + (i - EMAX)] = 0;
        else bb[BF_CNT + o] = 0;
      }
    }
#else
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
#endif
  }
#if OKC_WS
  if (tid == 0) {  // this CTA's unit ranges for the helper warp (the same exact split run_phase uses: no fat jobs)
    const int G = gridDim.x, c = blockIdx.x;
    const float rG = __fdividef(1.f, (float)G);
    const int nA = S.njS * RB_A, nB = S.njS * RB_B;
    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
  }
  WS_JOIN();
#endif
#if OKC_WGS
  if (tid == 0) SXT2(0);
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
  if (tid == 0) SXT2(1);
#if OKC_SXEW && !OKC_SXREL
  asm volatile("bar.arrive 11, %0;\n" ::"n"(NT + 32) : "memory");  // (sx) jrow for the x producer
#endif
  // phase A's x into xA (this CTA's share of the rows), before the producers start: its x reads do not queue behind
  // every CTA's first weight stages
#if OKC_MGNORM && !OKC_MGOV
  asm volatile("bar.sync 13, %0;\n" ::"n"(NT + 32) : "memory");  // (mg3) the weights producer wrote S.mgrs
#endif
  wgs_gather(p, S);
#if !OKC_WGSFIT
  DBG(7);
#endif
#if OKC_SXEW && OKC_SXEWK < 3
  asm volatile("bar.arrive 12, %0;\n" ::"n"(NT + 32) : "memory");  // (sx) gather done: the rest of the weights
#endif
#if !OKC_WGSPR
  if (tid == 0) wgs_ranges(p, S);
#endif
#if OKC_SXEW
  asm volatile("bar.sync 10, %0;\n" ::"n"(NT + 32) : "memory");  // (sx) the stage ranges (x producer)
#else
  WS_JOIN();
#endif
#if !OKC_WGSFIT
  DBG(6);
#endif
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0;
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    DBG(2);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
    DBG(3);
  }
#else
  run_phase<false, BIG>(p, S, xbuf);
  DBG(2);
  run_phase<true, BIG>(p, S, xbuf);
  DBG(3);
#endif
#if OKC_WS
  WS_JOIN();  // the helper's last epilogue stores are visible
#endif
#if OKC_BF && !OKC_WGS
  bf_tail(p, S);  // (bf) no grid barrier: arrivals + per-token waits (or the last arriver's final pass)
  return;
#endif
  // programmatic dependent launch: the next kernel may start its own prologue now (its griddepcontrol.wait still
  // waits for this whole grid to finish and its writes to be visible)
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // grid barrier on this launch's counter (two, by generation: the other one was zeroed by this launch for the next);
  // the last arriver bumps the generation, which no CTA of this launch reads again
#if OKC_FINPF && OKC_FINCOL && !OKC_WGS
  // the CTA's first final item: its routing (pos) and route weights are inputs, so they load before the barrier
  constexpr int FSEGP = HD / (NT * 4);
  const int itp = blockIdx.x;
  const bool hasp = itp < p.M * FSEGP;
  const int tkp = hasp ? itp / FSEGP : 0;
  int qvp[8];
  float wvp[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;
    wvp[s] = (qvp[s] >= 0) ? __ldg(p.topk_w + tkp * 8 + s) : 0.f;
  }
#endif
  CTA_SYNC();
#if OKC_BF && OKC_WGS  // (bf) no grid barrier: this CTA's phase-B stage credits (final tokens wait for their jobs)
  if (tid < 32) bf_bump(p, S, bf_credit(p, S, S.wgr[2], S.wgr[3], 0, false));  // (the bump waits here: 96-register cap)
#else
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    while (dk_lt(bc, (int)gridDim.x)) __nanosleep(64);
  }
  CTA_SYNC();
#endif
  DBG(4);
#if !(OKC_BF && OKC_WGS)  // (bf: reset per job by the token waits)
  // phases A and B are over everywhere: zero the per-launch flags for the next launch (this CTA's share)
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;  // dynamic pool counters
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
#if OKC_WGS
    for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
#endif
  }
#endif
  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]
#if OKC_WGS && OKC_WGSFINSS
  // item = one token's whole row (thread = 8 columns): pass 1 sums each local route's y^2 over the row (warp
  // shuffles, then the 16 warps' partials through smem: the ring is free now), pass 2 re-reads the rows (L2 hits)
  {
    static_assert(HD == NT * 8, "8 columns per thread");
    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
#if OKC_BMFR
      float twv[8];  // (bm) route weights (an input) before the token's wait
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) twv[sl] = S.pos[tk * 8 + sl] >= 0 ? __ldg(p.topk_w + tk * 8 + sl) : 0.f;
#endif
#if OKC_BF
      bf_wait_token(p, S, tk);  // (bf) this token's jobs are complete
      CTA_SYNC();
#endif
      int qv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
      float ps[8];
#if OKC_BMFR && OKC_SWYBF
      uint4 yr[8];  // (sw) the packed BF16 rows, kept for pass 2
#elif OKC_BMFR
      float4 ya[8], yb[8];  // (bm) the rows, kept for pass 2
#endif
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        ps[sl] = 0.f;
#if OKC_BMFR && OKC_SWYBF
        yr[sl] = make_uint4(0u, 0u, 0u, 0u);
#elif OKC_BMFR
        ya[sl] = make_float4(0.f, 0.f, 0.f, 0.f);
        yb[sl] = make_float4(0.f, 0.f, 0.f, 0.f);
#endif
        if (qv[sl] >= 0) {
#if OKC_SWYBF
          const uint4 y8 = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.ybuf) + (size_t)qv[sl] * HD) + tid);
          float4 a, b;
          sw_unpack8(y8, a, b);
#if OKC_BMFR
          yr[sl] = y8;
#endif
#else
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
#endif
          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
#if OKC_BMFR && !OKC_SWYBF
          ya[sl] = a;
          yb[sl] = b;
#endif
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
#if OKC_BMFR && OKC_SWYBF
          const float r = twv[sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
          float4 a, b;
          sw_unpack8(yr[sl], a, b);
#elif OKC_BMFR
          const float r = twv[sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
          const float4 a = ya[sl], b = yb[sl];
#elif OKC_SWYBF
          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
          float4 a, b;
          sw_unpack8(__ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.ybuf) + (size_t)qv[sl] * HD) + tid), a, b);
#else
          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
#endif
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
#elif OKC_FINCOL
  // column-parallel: item = (token, 1024-column segment); thread = 4 columns
  constexpr int FSEG = HD / (NT * 4);  // column segments per token (thread = 4 columns)
  int it0 = blockIdx.x;
#if OKC_FINPF
  if (hasp) {   // first item: weights / positions from before the barrier; all 16 loads issued before the math
    const int col = (itp % FSEG) * (NT * 4) + tid * 4;
    float ssv[8];
    float4 yv[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      ssv[s] = qvp[s] >= 0 ? __ldcg(ss_cur() + qvp[s]) : 0.f;
      yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HD + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (qvp[s] >= 0) {
        const float r = wvp[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);
        acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = o;
  }
  it0 += gridDim.x;
#endif
  for (int it = it0; it < p.M * FSEG; it += gridDim.x) {
    const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + tid * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col));
        acc.x += r * v.x; acc.y += r * v.y; acc.z += r * v.z; acc.w += r * v.w;
      }
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 o;
    o.x = *reinterpret_cast<uint32_t*>(&o0);
    o.y = *reinterpret_cast<uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;
  }
#else
  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
        const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD) + tid * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float4 v = __ldcg(src + i);
          acc[4 * i] += r * v.x; acc[4 * i + 1] += r * v.y; acc[4 * i + 2] += r * v.z; acc[4 * i + 3] += r * v.w;
        }
      }
    }
    uint4 o[2];
    uint32_t* ow = reinterpret_cast<uint32_t*>(o);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
      ow[i] = *reinterpret_cast<uint32_t*>(&v);
    }
    uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 16);
    dst[0] = o[0]; dst[1] = o[1];
  }
#endif
  DBG(5);  // nothing to reset at exit: the flags were zeroed after the barrier, ss is double buffered
}

}  // namespace okc

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

static size_t okc_smem_bytes() {
  size_t base = ((sizeof(okc::Smem) + 127) / 128) * 128;
#if OKC_WGS
  return base + (size_t)okc::WGS_NS * okc::UNIT_BYTES + (size_t)okc::WGS_NX * okc::WGS_XS;
#endif
  size_t xa = (size_t)OKC_NS * okc::UNIT_BYTES + (OKC_SKT > 8 ? (size_t)okc::NW * 8 * okc::X1P * 2 : 0);
  size_t xb = (size_t)okc::NSF * okc::UNIT_BYTES + 2 * (size_t)okc::FT_T * okc::XP_FT * 2;
  return base + (xa > xb ? xa : xb);
}

static int g_okc_pdl = 0;  // launch with programmatic stream serialization (PDL); off unless okc_set_pdl(1)
#if OKC_MGNORM || OKC_MGNORM2
struct MgIn { const float* ss; const float* w; int ld, np; float eps; };
static MgIn g_mg3 = {nullptr, nullptr, 0, 0, 0.f};  // (mg3) set by okc_run_mg for the one okc_run call it makes
#endif

void okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }

void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, torch::Tensor lot, int64_t nloc, int64_t grid) {
  okc::Params p;
  p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();
  p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();
  p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();
  p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();
  p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();
  if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }
  else { p.wAn = p.wAf; p.wBn = p.wBf; }  // no natural copies: the wgmma path must stay off (OKC_WGMIN 9)
#if OKC_WGS
  TORCH_CHECK(w.size() > 13, "OKC_WGS needs the WGS weight copies (w[12], w[13])");
  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)okc::EMAX + (size_t)okc::EMAX * okc::HD + okc::WGS_FIXF,
              "OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])");
  p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();
#else
  p.wAs = nullptr; p.wBs = nullptr;
#endif
  p.zero = 0;
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();
  p.M = (int)x.size(0); p.lo = 0; p.lo_ptr = (const int*)lot.data_ptr(); p.nloc = (int)nloc;
#if OKC_WGS && OKC_RLOAD
  TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");
#endif
  int* ib = (int*)scratch[0].data_ptr();
  p.ctr = ib; p.doneA = ib + 8;
  p.ss = (float*)scratch[1].data_ptr();
  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX, "scratch[0] needs the second ss copy");
#if OKC_BF
  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX + okc::BF_INTS, "(bf) scratch[0] needs the bf area");
#endif
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
  p.ybuf = p.ss + okc::EMAX;
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
#if OKC_WGS
  TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)okc::EMAX + 2 * (size_t)okc::WGS_XROWS) * okc::HD,
              "OKC_WGS needs xA / xB after inter (scratch[2])");
  p.xA = p.inter + (size_t)okc::EMAX * okc::HD;
  p.xB = p.xA + (size_t)okc::WGS_XROWS * okc::HD;
  p.xready = ib + 8 + 512;
  p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)okc::EMAX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) + 2 * okc::WGS_SLOTS * 4;
#else
  p.xA = p.xB = nullptr;
  p.xready = nullptr;
  p.doneAs = nullptr;
#endif
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;
#if OKC_MGNORM || OKC_MGNORM2
  TORCH_CHECK(g_mg3.ss != nullptr, "(mg3) an OKC_MGNORM build runs through okc_run_mg");
  TORCH_CHECK(p.M >= 1 && p.M <= (OKC_WGS ? 32 : 16), "(mg3) OKC_MGNORM: at most 16 (skinny) / 32 (WGS) tokens");
  p.mgss = g_mg3.ss; p.mgw = g_mg3.w; p.mgld = g_mg3.ld; p.mgnp = g_mg3.np; p.mgeps = g_mg3.eps;
#endif
  static bool attr = false;
  size_t sm = okc_smem_bytes();
  if (!attr) {
    cudaError_t e0 = cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    cudaError_t e1 = cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
#if OKC_LAUNCHCHK
    TORCH_CHECK(e0 == cudaSuccess && e1 == cudaSuccess, "smem attribute ", (int)sm, ": ", cudaGetErrorString(e0 != cudaSuccess ? e0 : e1));
#else
    (void)e0; (void)e1;
#endif
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  // large batches run the variant with the fat path inlined (and wgmma); small ones keep it out of line, which
  // leaves the skinny loop's code and registers as tuned
  if (g_okc_pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)grid);
    cfg.blockDim = dim3(okc::NTL);
    cfg.dynamicSmemBytes = sm;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (p.M >= OKC_BIGM) cudaLaunchKernelEx(&cfg, okc::moe_fused<true>, p);
    else cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);
    return;
  }
  if (p.M >= OKC_BIGM) okc::moe_fused<true><<<(int)grid, okc::NTL, sm, st>>>(p);
  else okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p);
#if OKC_LAUNCHCHK
  {
    cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "launch (smem ", (int)sm, ", threads ", okc::NTL, "): ", cudaGetErrorString(e));
    e = cudaStreamSynchronize(st);
    TORCH_CHECK(e == cudaSuccess, "kernel (smem ", (int)sm, ", threads ", okc::NTL, "): ", cudaGetErrorString(e));
  }
#endif
}
#if OKC_MGNORM || OKC_MGNORM2
// (mg3) OKC_MGNORM2: x = q = bf16(p_bf * nw) (the pooler's), pnw unused (any tensor; pass state["pre_norm_w"]).
// (mg3) x = the RAW pooler output [M][HD] BF16, ssp [>= M][NP] FP32 (NP = ssp.size(1), row stride ssp.stride(0)),
// pnw FP32 [HD]. Any OKC_MGNORM build (skinny WS TINY-style: TINY / TINY2 / MID; WGS KPERM: main32), M <= 2 NW.
void okc_run_mg(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
                torch::Tensor tw, torch::Tensor out, torch::Tensor lot, int64_t nloc, int64_t grid, torch::Tensor ssp,
                torch::Tensor pnw, double eps) {
  TORCH_CHECK(ssp.scalar_type() == torch::kFloat32 && ssp.dim() == 2 && ssp.stride(1) == 1 && ssp.size(0) >= x.size(0)
              && ssp.size(1) >= 8 && ssp.size(1) <= OKC_MGNP && ssp.size(1) % 8 == 0 && ssp.stride(0) % 4 == 0
              && ((uintptr_t)ssp.data_ptr() & 15) == 0 && ssp.is_cuda(),
              "(mg3) ssp: FP32 [>= M][NP], NP a multiple of 8 <= OKC_MGNP, row stride a multiple of 4, 16 B aligned");
#if OKC_MGNORM
  TORCH_CHECK(pnw.scalar_type() == torch::kFloat32 && pnw.is_contiguous() && pnw.numel() == okc::HD
              && ((uintptr_t)pnw.data_ptr() & 15) == 0, "(mg3) pnw: FP32 [HD], 16 B aligned");
#endif
  g_mg3 = {(const float*)ssp.data_ptr(), (const float*)pnw.data_ptr(), (int)ssp.stride(0), (int)ssp.size(1), (float)eps};
  okc_run(w, scratch, x, ids, tw, out, lot, nloc, grid);
  g_mg3 = {nullptr, nullptr, 0, 0, 0.f};
}
#endif
'''

# vjmoe host side. Third-party code, used with attribution: adapted from vjeux's muse_moe_w4a16.py
# (https://github.com/vjeux/okc-2026, v216x; Copyright (c) vjeux; Apache License 2.0,
# http://www.apache.org/licenses/LICENSE-2.0): his weight repack functions,
# build variants and launcher, renamed with a _vj prefix; ours: local_start as a device tensor, the builds in
# parallel threads, PDL on, the decode layer's weight names.
# mo (team AkshitPareek) changes, marked "(mo)": the source is rewrite/mo_moe.cu (vjmoe.cu + mo_patch.py); lk_MO_DQ8
# selects the 8-op E2M1 decode after lee101/openkernels (Apache-2.0, https://github.com/lee101/openkernels) with its
# repack table; lk_MO_ROT adds OKC_L2ROT to the MID build; lk_MO_MID_MAX = largest token count run on MID.
# s5 (team AkshitPareek) changes, marked "(s5)": the source is rewrite/s5_moe.cu (mo_moe.cu + s5_patch.py); lk_vj_prepare(s5=True)
# repacks the skinny-unit and WGS copies with 5-bit block-scale codes (lk_s5_pack) and adds -DOKC_S5=1 when every group fits.
# bf (team AkshitPareek) changes, marked "(bf)": the source is rewrite/bfs5_moe.cu (s5_moe.cu + bf_patch.py: OKC_BF, the final
# pass without the grid barrier, after the structure of FlashInfer's MonoMoE, Apache-2.0); scratch[0] carries the bf area;
# extensions are named okc_mb_v1_*.

import concurrent.futures  # (lk host)
import os  # (lk host)
import torch

_lk_VJ_CPP = r'''
#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, torch::Tensor lot, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
'''
_lk_VJ_EXTS = {}
lk_S5_LD = 2  # (s5) WGS scale-word load placement (OKC_S5LD; 2: no spills in the 17..32 build, one reload per segment in main)
lk_MO_DQ8 = True    # (mo) DQ8 decode + repack in every build
lk_MO_ROT = False   # (mo) MID build with OKC_L2ROT (experiment, lost; mo_moe.cu = DQ8 only ignores it)
lk_MO_MID_MAX = 16  # (mo) 9..MO_MID_MAX tokens run the MID build, more the WGS build
_lk_VJ_MAIN = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1")
_lk_VJ_TINY = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_EPI4=0", "-DOKC_FAST1=2", "-DOKC_L2H=0", "-DOKC_NACC=4", "-DOKC_UWARP=0",
            "-DOKC_WS=1", "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2", "-DOKC_FINPF=1")
_lk_VJ_TINY2 = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_CPF=0", "-DOKC_EPI4=0", "-DOKC_FAST1=2", "-DOKC_NACC=4", "-DOKC_UWARP=0",
             "-DOKC_WS=1", "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=1", "-DOKC_FINPF=1")
_lk_VJ_MID = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_SPLIT=1", "-DOKC_CPF=0", "-DOKC_EPI4=0", "-DOKC_FAST1=2", "-DOKC_NACC=4",
           "-DOKC_UWARP=0", "-DOKC_WS=1", "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2", "-DOKC_FINPF=1")
_lk_VJ_FALLBACK = ("-DOKC_CPF=0", "-DOKC_CPFF=0", "-DOKC_DYNK=7", "-DOKC_EARLYN=2", "-DOKC_EPI4=0", "-DOKC_FCOSTB=35",
                "-DOKC_FCOSTBB=36", "-DOKC_FINCOL=0", "-DOKC_FPF=5")
_lk_VJ_MMAX = 384
_lk_VJ_EMAX = _lk_VJ_MMAX * 8
_lk_VJ_FIXF = 2 * 160 * 4 * 4096 + 2 * 160 * 4 + 136 * 16
_lk_VJ_XROWS = _lk_VJ_EMAX + 8 * (32 + _lk_VJ_EMAX // 32 + 8)


def _lk_vj_ext(defines):
    defines = tuple(defines) + ("-DOKC_DQ7=1",)  # (mo: a -DOKC_DQ8=1 in defines overrides DQ7)
    if defines not in _lk_VJ_EXTS:
        from torch.utils.cpp_extension import load_inline
        tag = "_".join(d.replace("=", "").replace("-D", "").lower() for d in defines)
        import hashlib
        tag = hashlib.md5(tag.encode()).hexdigest()[:10]
        _lk_VJ_EXTS[defines] = load_inline(
            name=f"okc_mb_v1_{tag}", cpp_sources=_lk_VJ_CPP, cuda_sources=_lk_MO_CU,  # (bf: _lk_MO_CU = bfs5_moe.cu)
            functions=["okc_run", "okc_set_pdl"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", "-DOKC_NS=3", "-DOKC_FNST=4",
                               "-DOKC_NSF=3", *defines], verbose=False)
        _lk_VJ_EXTS[defines].okc_set_pdl(1)
    return _lk_VJ_EXTS[defines]


_lk_VJ_REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]


def _lk_vj_stored_pos(dq8=False):
    pos = {}
    for R in range(4):
        for up in range(2):
            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
            for b, o in outb.items():
                d = (0, 22, 19, (30, 25, 25, 20)[b])[R] if dq8 else (0, 28, 22, 18 if b == 2 else 26)[R]  # DQ8 | DQ7
                pos[(R, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_lk_VJ_POS = _lk_vj_stored_pos()
_lk_MO_POS8 = _lk_vj_stored_pos(True)  # (mo) DQ8 table (mo_dq8_cpucheck.py: same registers as DQ7)


def _lk_vj_pack_codes(codes, rows, pos=_lk_VJ_POS):
    c = codes.index_select(0, rows)
    R = c.shape[0]
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, -1)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4).permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)
    word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
    for Rg, (h, j0) in enumerate(_lk_VJ_REG_HJ):
        for up in range(2):
            code = n[..., h, j0 + up]
            for b in range(4):
                word |= ((code >> b) & 1) << pos[(Rg, up, b)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _lk_vj_pack_scales(sf, rows):
    s = sf.view(torch.uint8).index_select(0, rows)
    nb = s.shape[0] // 16
    return s.view(nb, 2, 8, 8, 8, 4).permute(0, 3, 2, 5, 4, 1).contiguous().view(-1)


def _lk_vj_fat_order(codes, scales):
    nub = codes.numel() // (16 * 8 * 8 * 32 * 4)
    c = codes.view(nub, 16, 8, 2, 4, 32, 4).permute(0, 2, 3, 1, 4, 5, 6).contiguous()
    c = c.view(torch.uint8).view(nub, 16, 32768)
    s = scales.view(nub, 16, 8, 32, 2, 4, 2).permute(0, 2, 4, 1, 3, 5, 6).contiguous().view(nub, 16, 4096)
    return torch.cat([c, s], dim=2).contiguous().view(-1)


def _lk_vj_unit_order(codes, scales):
    nblk = codes.numel() // (8 * 8 * 32 * 4)
    c = codes.contiguous().view(torch.uint8).view(nblk, 32768)
    s = scales.contiguous().view(nblk, 4096)
    return torch.cat([c, s], dim=1).contiguous().view(-1)


def _lk_vj_pack_codes_nat(codes, rows, pos=_lk_VJ_POS):
    c = codes.index_select(0, rows)
    R = c.shape[0]
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, -1)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2).permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            for b in range(4):
                word |= ((code >> b) & 1) << pos[(Rg, up, b)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _lk_vj_wgs_copy(codes, sf, rows, pos=_lk_VJ_POS):
    wn = _lk_vj_pack_codes_nat(codes, rows, pos)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4).permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
    w = w.view(nub, 4, 4, 16, 4, 4, 32).permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4).permute(0, 5, 1, 6, 2, 4, 7, 3).contiguous().view(nub, 16, 4, 1024)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


def _lk_vj_prmt_exact(*sfs):
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True


def _lk_s5_groups(pairs, b0):
    """(s5) pairs int64 [..., P, 2] of e4m3 codes -> (base - b0 [...], offsets [..., P, 2], ok): base = min(group min,
    b0 + 31), every offset 0..31 (the kernel adds base * 16 + 0x5C00 back: the PRMT decode's exact bits)"""
    mn = pairs.amin((-1, -2))
    mx = pairs.amax((-1, -2))
    base = torch.clamp(mn, max=b0 + 31)
    ok = bool((mn >= b0).all()) and bool((mx - base <= 31).all())
    return base - b0, pairs - base[..., None, None], ok


def _lk_s5_words(slots):
    """(s5) slots int64 [..., 3 W, 2] (5-bit rows a / b) -> int32 [..., W]: slot k of a word at bits 5k / 16 + 5k"""
    s = slots.reshape(*slots.shape[:-2], slots.shape[-2] // 3, 3, 2)
    w = torch.zeros(s.shape[:-2], dtype=torch.int64, device=s.device)
    for k in range(3):
        w |= (s[..., k, 0] << (5 * k)) | (s[..., k, 1] << (16 + 5 * k))
    return w.to(torch.int32)


def _lk_s5_unit(u, b0):
    """(s5) unit-order copy (36864 B per 16-row block: 32 KB codes | 4 KB scales [warp][lane][chunk c][row g / g+8]) ->
    35840 B units: codes | per warp [lane][words 0, 1] + [lane][word 2]; lane slots 0..7 = chunk c, slot 8 = base"""
    U = u.view(torch.uint8).view(-1, 36864)
    nb = U.shape[0]
    pairs = U[:, 32768:].reshape(nb, 8, 32, 8, 2).to(torch.int64)
    bp, idx, ok = _lk_s5_groups(pairs, b0)
    slots = torch.cat([idx, bp[..., None, None].expand(nb, 8, 32, 1, 2)], dim=3)
    w = _lk_s5_words(slots)  # [nb, 8, 32, 3]
    sc = torch.cat([w[..., :2].reshape(nb, 8, 64), w[..., 2]], dim=2).contiguous().view(torch.uint8).view(nb, 3072)
    return torch.cat([U[:, :32768], sc], dim=1).contiguous().view(-1), ok


def _lk_s5_wgs(n, b0):
    """(s5) WGS copy (per stage and warpgroup 9216 B: 8 KB codes | 1 KB scales [lg][wp][g][js][row g / g+8]) -> 8960 B
    pieces: codes | [wp][g][6 words]; slot 0 = base, slot 1 + 4 lg + js = the pair of k16 step (lg, js), slot 17 spare"""
    N = n.view(torch.uint8).view(-1, 9216)
    npc = N.shape[0]
    pairs = N[:, 8192:].reshape(npc, 4, 4, 8, 4, 2).permute(0, 2, 3, 1, 4, 5).reshape(npc, 4, 8, 16, 2).to(torch.int64)
    bp, idx, ok = _lk_s5_groups(pairs, b0)
    bs = bp[..., None, None].expand(npc, 4, 8, 1, 2)
    w = _lk_s5_words(torch.cat([bs, idx, bs], dim=3))  # [npc, 4, 8, 6]
    sc = w.contiguous().view(torch.uint8).view(npc, 768)
    return torch.cat([N[:, :8192], sc], dim=1).contiguous().view(-1), ok


def lk_s5_pack(vst, sfs):
    """(s5) vst (packed by lk_vj_prepare) -> (vst with 5-bit-scale skinny-unit / WGS copies and the OKC_S5 defines, info);
    None if any scale group does not fit (then the 8-bit builds stay)"""
    b0 = min(int(sf.contiguous().view(torch.uint8).min()) for sf in sfs)
    out, ok = [], True
    for i in (10, 11):
        t, o = _lk_s5_unit(vst["w"][i], b0)
        out.append(t)
        ok = ok and o
    for i in (12, 13):
        t, o = _lk_s5_wgs(vst["w"][i], b0)
        out.append(t)
        ok = ok and o
    info = f"b0=0x{b0:02x} " + ("ok" if ok else "DOES NOT FIT")
    if not ok or "-DOKC_PRMTSC=1" not in vst["sfx"]:
        return None, info
    v = dict(vst)
    v["w"] = list(vst["w"][:10]) + out + list(vst["w"][14:])
    sfx = vst["sfx"] + ("-DOKC_S5=1", f"-DOKC_S5B0={b0}", f"-DOKC_S5LD={lk_S5_LD}")
    v["sfx"] = sfx
    v["mods"] = {k: tuple(d for d in m if d not in vst["sfx"]) + sfx for k, m in vst["mods"].items()}
    return v, info


def lk_vj_prepare(weights, n_local=32, dq8=None, rot=None, mid_max=None, build=True):
    """weights: the decode layer's (w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_expert_norm) of the local experts."""
    dev = weights["w13"].device
    I = weights["w13"].shape[1] // 2
    H = weights["w2"].shape[1]
    assert I == 4096 and H == 4096
    rb = torch.arange(I // 8, device=dev)
    g = torch.arange(8, device=dev)
    rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rowsB = torch.arange(H, device=dev)
    dq8 = lk_MO_DQ8 if dq8 is None else dq8  # (mo) this vst's decode, MID rotation and MID token range
    rot = lk_MO_ROT if rot is None else rot
    mid_max = lk_MO_MID_MAX if mid_max is None else mid_max
    pos = _lk_MO_POS8 if dq8 else _lk_VJ_POS
    wA, sA, wB, sB, fA, fB, uA, uB, nA, nB = [], [], [], [], [], [], [], [], [], []
    for e in range(n_local):
        a, s = _lk_vj_pack_codes(weights["w13"][e], rowsA, pos), _lk_vj_pack_scales(weights["w13_sf"][e], rowsA)
        b, t = _lk_vj_pack_codes(weights["w2"][e], rowsB, pos), _lk_vj_pack_scales(weights["w2_sf"][e], rowsB)
        wA.append(a); sA.append(s); wB.append(b); sB.append(t)
        fA.append(_lk_vj_fat_order(a, s)); fB.append(_lk_vj_fat_order(b, t))
        uA.append(_lk_vj_unit_order(a, s)); uB.append(_lk_vj_unit_order(b, t))
        nA.append(_lk_vj_wgs_copy(weights["w13"][e], weights["w13_sf"][e], rowsA, pos))
        nB.append(_lk_vj_wgs_copy(weights["w2"][e], weights["w2_sf"][e], rowsB, pos))
    lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()
           * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    lut = (lut | (lut << 16)).to(torch.int32)
    nw = weights["post_expert_norm"]
    assert nw.dtype == torch.bfloat16
    vst = {"w": [torch.cat(wA), torch.cat(sA), weights["w13_gs"][:n_local].float().contiguous(),
                 torch.cat(wB), torch.cat(sB), weights["w2_gs"][:n_local].float().contiguous(),
                 lut.contiguous(), nw.contiguous(), torch.cat(fA), torch.cat(fB), torch.cat(uA), torch.cat(uB),
                 torch.cat(nA), torch.cat(nB)],
           "grid": torch.cuda.get_device_properties(dev).multi_processor_count}
    del wA, sA, wB, sB, fA, fB, uA, uB, nA, nB
    prmt = _lk_vj_prmt_exact(weights["w13_sf"][:n_local], weights["w2_sf"][:n_local])
    sfx = ("-DOKC_PRMTSC=1",) if prmt else ()
    sfx += ("-DOKC_DQ8=1",) if dq8 else ()  # (mo)
    vst["sfx"] = sfx
    vst["mid_max"] = mid_max
    vst["mods"] = {"tiny": _lk_VJ_TINY + sfx, "tiny2": _lk_VJ_TINY2 + sfx,
                   "mid": _lk_VJ_MID + (("-DOKC_L2ROT=1",) if rot else ()) + sfx,
                   "main": (_lk_VJ_MAIN if prmt else _lk_VJ_FALLBACK) + sfx}
    if not prmt:  # (his WGS tiny builds need the PRMT decode; the skinny ones without WGS are fine)
        pass
    vst["scratch"] = [torch.zeros(8 + 1024 + _lk_VJ_EMAX + 8192, dtype=torch.int32, device=dev),  # (bf) + the bf area
                      torch.zeros(_lk_VJ_EMAX + _lk_VJ_EMAX * 4096 + _lk_VJ_FIXF, dtype=torch.float32, device=dev),
                      torch.zeros((_lk_VJ_EMAX + 2 * _lk_VJ_XROWS) * 4096, dtype=torch.bfloat16, device=dev)]
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    if build:
        with concurrent.futures.ThreadPoolExecutor(4) as ex:
            list(ex.map(_lk_vj_ext, vst["mods"].values()))
    torch.cuda.synchronize()
    return vst


def lk_vj_run(xn, ids, tw, ls, vst):
    """xn [T, 4096] BF16 (pre-expert-normed), ids int32 [T, 8] global ids, tw [T, 8], ls int32 [1] device tensor ->
    [T, 4096] BF16: sum over the local routes of w x post_norm(expert(x)) (his kernel, one launch per 384 tokens)."""
    M = xn.shape[0]
    ids = ids.to(torch.int32).contiguous()
    if ids.data_ptr() & 15:
        ids = ids.clone()
    tw = tw.to(torch.float32).contiguous()
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=xn.device)
    m = vst["mods"]
    ext = _lk_vj_ext(m["tiny"] if M <= 4 else m["tiny2"] if M <= 8 else m["mid"] if M <= vst["mid_max"]
                  else m["main32"] if M <= 32 and "main32" in m else m["main"])  # (mo: optional 17..32-token build)
    for m0 in range(0, M, _lk_VJ_MMAX):
        m1 = min(M, m0 + _lk_VJ_MMAX)
        ext.okc_run(vst["w_tiny"] if M <= 4 and "w_tiny" in vst else vst["w"], vst["scratch"], xn[m0:m1], ids[m0:m1],
                    tw[m0:m1], out[m0:m1], ls, 32, vst["grid"])  # (s5: optional TINY-only 5-bit weights)
    return out


# (lk2) from the decode layer's rewrite/dk_host.py (team AkshitPareek): OKC_DK3 host side
def lk_dk_wgs_bytes(b):
    """b: uint8 [..., 4] = one scale word (bytes: step 2i rows g / g+8, step 2i+1 rows g / g+8, e4m3 codes in
    0x40..0x7F) -> uint8 [..., 4]: code & 0x3F of (2i, g) / (2i, g+8) / (2i+1, g) / (2i+1, g+8) at word bits 4 / 20 /
    10 / 26 (little-endian bytes)"""
    b = b.to(torch.int32) & 63
    out = torch.stack(((b[..., 0] << 4) & 0xF0, (b[..., 0] >> 4) | (b[..., 2] << 2),
                       (b[..., 1] << 4) & 0xF0, (b[..., 1] >> 4) | (b[..., 3] << 2)), -1)
    return out.to(torch.uint8)


# (lk2) from the decode layer's rewrite/dk_host.py (team AkshitPareek): OKC_DK3 host side
def _lk_dk_is3(d):
    return d.startswith("-DOKC_DK3=") and d != "-DOKC_DK3=0"


# (mb) from the decode layer's rewrite/ag_kp_host.py (team AkshitPareek): OKC_KPERM host side. KPERM3 is
# alygg77's (github.com/alygg77/okc-muse-spark-kernels, Apache-2.0, Copyright 2026 alygg77); rewritten for our packer.
def _lk_ag_kperm_src(dev):
    """stage position p -> stage column k: p = 16 s + c (k16 step s = 4 lg + j; fragment column c of lane t = (c >> 1) & 3,
    i = (c & 1) | ((c >> 3) << 1)), k = 16 (4 t + j) + 4 lg + i"""
    p = torch.arange(256, device=dev)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    return 16 * (4 * t + j) + 4 * lg + i


def _lk_ag_kperm_codes(codes):
    """uint8 [R, K / 2] (low nibble first) -> the same codes with K permuted inside every 256-K stage"""
    R, K = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)
    nib = nib.index_select(2, _lk_ag_kperm_src(codes.device)).reshape(R, K // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _lk_ag_kperm_rows(rowsA):
    """gate / up row order (blocks of 8 gate + 8 up rows) whose block r16, lane g computes intermediate column
    256 (P >> 8) + kperm[P & 255], P = 8 r16 + g: phase A's epilogue stores at P, which phase B's permuted K reads"""
    r = rowsA.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    P = torch.arange(gate.numel(), device=rowsA.device)
    cm = (P >> 8) * 256 + _lk_ag_kperm_src(rowsA.device)[P & 255]
    return torch.stack((gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1).reshape(-1)


def _lk_ag_kp_wgs_copy(codes, sf, rows, pos):
    """_lk_vj_wgs_copy with K-permuted codes and the per-lane scale order [st][q][warp][g][t][j][h] (block 16 st + 4 t + j)"""
    wn = _lk_vj_pack_codes_nat(_lk_ag_kperm_codes(codes), rows, pos)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4).permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
    w = w.view(nub, 4, 4, 16, 4, 4, 32).permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4).permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


# ---------------------------------------------------------------------------------------------- x2 source
# (team AkshitPareek, agents x1 / x2: muse_decode_layer/rewrite/x2_moe.cu + x2_host.py) our 1-token MoE kernel: items of
# 32 inter rows (gate/up over the full K, then the partial down projection) streamed by bulk copies, FP32 reductions,
# the last CTA applies the post-expert norm. The DQ8 code layout is lee101/openkernels' 8-op E2M1 decode (Apache-2.0).
_X1_CU = r'''// x2_moe.cu = x1_moe.cu + agent x2's changes (rewrite/NOTES_x2.md), marked (x2).
// x1_moe.cu (team AkshitPareek, agent x1; rewrite/NOTES_x1.md): NVFP4 routed experts for T <= 8 tokens, written from
// scratch around a split-K fused gate/up -> down schedule:
//  - an item = (local expert, 32 inter rows j0..j0+31): gate/up rows (64 x 4096) then the down columns
//    w2[:, j0:j0+32] (4096 x 32), 216 KB of packed NVFP4 + scales, contiguous in global memory (repacked in prepare);
//  - each CTA runs its items with no grid-wide wait: gate/up over the full K, silu(g) * u for its 32 rows, then the
//    partial down projection, added into an FP32 per-route accumulator with red.global.add.v4.f32;
//  - weights reach shared memory by one bulk copy per 18 KB stage through an NS-slot mbarrier ring fed by one producer
//    lane (every byte the ring can hold is requested at once); 16 consumer warps, no CTA barrier in the stage loop
//    (two named barriers per item for the gate/up combine);
//  - the last CTA to finish (arrival counter) applies the post-expert norm, the routing weights and writes BF16, then
//    zeroes the accumulators and the counter for the next launch.
// The 8-op E2M1 decode (DQ8) bit layout follows lee101/openkernels (Apache-2.0, https://github.com/lee101/openkernels);
// the PRMT e4m3 scale decode and the e2m1 * 2^-126 BF16 trick follow vjeux/okc-2026 (Apache-2.0,
// https://github.com/vjeux/okc-2026). Everything else is team AkshitPareek's.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#ifndef X1_NTOK
#define X1_NTOK 1  // largest token count of this build (1 or 8)
#endif
#ifndef X1_NCW
#define X1_NCW 16  // consumer warps
#endif
#ifndef X1_CPS
#define X1_CPS 32  // 576-byte chunks per stage
#endif
#ifndef X1_NS
#define X1_NS 4  // ring slots
#endif
#ifndef X1_MAXG
#define X1_MAXG 8  // groups (32 inter rows) of one expert per CTA sub-range: the down phase runs once over the range
#endif
#ifndef X1_S5A
#define X1_S5A 0  // gate/up scales as 5-bit codes: per lane and 4-stage half, 8 chunk pairs + a base in 3 words, carried
                  // by stages 0 and 4 (x1_host.x1_pack_expert(s5a=True)); X1_S5B0 = the smallest code
#endif
#ifndef X1_S5B0
#define X1_S5B0 0
#endif
#ifndef X1_POOLP
#define X1_POOLP 100  // % of the groups dealt statically (contiguous ranges); the rest is a dynamic pool (atomic tickets)
#endif
#ifndef X1_BOUND
#define X1_BOUND (1 << 20)  // spin bound on every mbarrier wait (then trap)
#endif
#ifndef X1_EARLY
#define X1_EARLY 0  // 1: weight copies issued before griddepcontrol.wait (topk ids must be complete at launch)
#endif
#ifndef X1_L2EF
#define X1_L2EF 1  // weight bulk copies with an L2 evict-first policy
#endif
#ifndef X1_NORED
#define X1_NORED 0  // diagnostic: no reductions (wrong output)
#endif
#ifndef X1_PROF
#define X1_PROF 0  // per-CTA globaltimer stamps into x1_prof_buf (x1_set_prof)
#endif
#ifndef X2_DIAG
#define X2_DIAG 0  // (x2) timing diagnostics, output wrong: 1 = no epilogue (arrival atomic only), 2 = no arrival either
#endif
#ifndef X2_DB
#define X2_DB 1  // (x2) T=1: two accumulator buffers (rows 0..7 / 80..87 of y), selected by cnt[2]; each launch zeroes the
                 // other buffer early (spread over the grid) instead of the last CTA zeroing its rows in the tail
#endif
#ifndef X2_PWARM
#define X2_PWARM 0  // (x2) T=1: the producer warp runs the epilogue code dry after its last copy (warms every SM's I-cache)
#endif
#ifndef X1_EPIWARM
#define X1_EPIWARM (X2_PWARM ? 0 : 2)  // 1: every non-last CTA, 2: only the first CTA to arrive, runs the epilogue code on dummy
                      // outputs (warms L2 with its instructions before the last CTA needs them); 0: off
#endif
#ifndef X2_EPI
#define X2_EPI 2  // (x2) T=1 epilogue: 2 = x1's with raw y loads hoisted + per-warp partials (no smem CAS);
                 // 1 = __noinline__ code specialised on the route count (lost in the layer); 0 = x1's
#endif
#ifndef X2_PFIRST
#define X2_PFIRST 0  // (x2) the producer's code as a separate function (x2_producer) (it is on the critical path to the
                     // first stage; nvcc otherwise places the early-return block at the end of the kernel, behind
                     // the whole epilogue: cold instruction fetch from far away)
#endif
#ifndef X1_NOCOMP
#define X1_NOCOMP 0  // diagnostic: stream only, no MMA (wrong output)
#endif

namespace x1 {
constexpr int NTOK = X1_NTOK, NCW = X1_NCW, CPS = X1_CPS, NS = X1_NS, MAXG = X1_MAXG;
constexpr int CPW = CPS / NCW;          // chunks per warp per stage
constexpr int CHUNK = 576;              // 512 B codes (32 lanes x 4 words) + 64 B scales
constexpr int STAGE_B = CPS * CHUNK;
constexpr int KW = NCW / 4;             // phase-A warps per 16-row tile
constexpr int NSA = 256 / CPS;          // gate/up stages per item (4 tiles x 64 k-chunks)
constexpr int NSB = 128 / CPS;          // down stages per item (128 chunks of 32 rows x 32 k)
constexpr int NST = NSA + NSB;
constexpr int S5W_B = NCW * 3 * 32 * 4;  // (S5A) 5-bit scale words of one half (4 stages) of phase A
constexpr int STA_B = X1_S5A ? CPS * 512 : STAGE_B;  // phase-A stage without / with 8-bit scales
// stage st of an item: offset and size in global memory (S5A: stages 0 and 4 carry the words, the others codes only)
__host__ __device__ constexpr int st_off(int st) {
  return st < NSA ? st * STA_B + (X1_S5A ? (st > 0) * S5W_B + (st > 4) * S5W_B : 0) : NSA * STA_B + (X1_S5A ? 2 * S5W_B : 0) + (st - NSA) * STAGE_B;
}
__host__ __device__ constexpr int st_size(int st) { return st < NSA ? STA_B + ((X1_S5A && (st == 0 || st == 4)) ? S5W_B : 0) : STAGE_B; }
constexpr int ITEM_B = st_off(NST);     // 221184 (S5A: 217088)
constexpr int SLOT_B = X1_S5A ? (STA_B + S5W_B > STAGE_B ? STA_B + S5W_B : STAGE_B) : STAGE_B;
constexpr long long EXP_B = 128LL * ITEM_B;
constexpr int H = 4096;
constexpr int XP = H + 8;               // x row pitch in smem (bf16): rows of a column group hit different banks
constexpr int NTH = (NCW + 1) * 32;
constexpr int NC = NCW * 32;            // consumer threads
constexpr int RSW = NTOK * 32 * CPW;    // red staging floats per warp
static_assert(CPS % NCW == 0 && (CPW == 2 || CPW == 4), "CPW 2 or 4");
static_assert(CPS == 32 && NSA == 8, "phase A: stage = one 16-row tile x half of K, warp = CPW k-chunks of each half");

struct Meta {
  unsigned long long full[NS], empty[NS];
  int emask, nr, flag, pad;
  int exps[32];        // local expert of item group i (sorted by id)
  int ecnt[32];        // routes per expert
  int eroute[32][8];   // routes (t * 8 + k) per expert column
  int rl[64];          // local routes (t * 8 + k)
  float ss[64];
  float rsc[64];       // w2 global scale (x 2^62) of each local route's expert
  float rtw[64];       // its routing weight
  float gsa[32], gsb[32];  // global scales (x 2^62) of the 32 local experts
  int dyn[16];         // pool groups taken by the producer, in order (-1: no more)
  int tcnt[8], trl[8][8];  // per token: its local routes (indices into rl)
  uint4 zero[2];       // 32 B of zeros: the x fragments of lanes without a route column
  float dpart[8 * NCW];  // (x2) partials of the producer warp's dry epilogue (X2_PWARM)
  int gb;              // (x2, X2_DB) this launch's accumulator buffer
};
constexpr int OFF_X = NS * SLOT_B;
constexpr int OFF_P = OFF_X + ((NTOK * XP * 2 + 127) / 128) * 128;
constexpr int PB = NTOK == 1 ? 2 : 1;  // P buffers: 2 = the inter computation of group g overlaps group g + 1
constexpr int PSZ = NCW * 4 * 16 * NTOK;  // floats per buffer: [warp][tile][16 rows][NTOK] gate/up partials
constexpr int OFF_IB = OFF_P + PB * PSZ * 4;
constexpr int OFF_RS = OFF_IB + MAXG * 8 * 32 * 2;
constexpr int OFF_META = OFF_RS + NCW * RSW * 4;
constexpr int SMEM = OFF_META + ((int)sizeof(Meta) + 127) / 128 * 128;
static_assert(SMEM <= 232448, "smem");

struct Params {
  const uint8_t* w;
  const float* gsA;   // [32] w13 global scale * 2^62
  const float* gsB;   // [32] w2 global scale * 2^62
  const __nv_bfloat16* pw;
  const __nv_bfloat16* x;
  const int* ids;
  const float* tw;
  const int* ls;
  __nv_bfloat16* out;
  float* y;           // [64][4096] per-route accumulators, zero between launches, + [16][4096] dummy (EPIWARM)
  int* cnt;           // arrival counter, zero between launches
  int M;
  const float* nw;    // (x2) T=1: x is the raw pooler row and the kernel applies the pre-expert RMSNorm itself (nw = the
  float eps;          // FP32 (1 + w), layer_prenorm's exact operation order); nullptr: x is already normalized
};

#if X1_PROF
__device__ unsigned long long* x1_prof_buf;
__device__ __forceinline__ void stamp(int k) {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  x1_prof_buf[blockIdx.x * 16 + k] = t;
}
#define STAMP(k, cond) do { if (cond) stamp(k); } while (0)
#else
#define STAMP(k, cond) do { } while (0)
#endif
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(unsigned long long* b, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(b)), "r"(n));
}
__device__ __forceinline__ void mbar_wait(unsigned long long* b, uint32_t par) {
  uint32_t ok = 0;
  int n = 0;
  while (true) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(b)), "r"(par) : "memory");
    if (ok) return;
    if (++n > X1_BOUND) __trap();
  }
}
__device__ __forceinline__ void mbar_arrive(unsigned long long* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_expect(unsigned long long* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, unsigned long long* b,
                                         uint64_t pol) {
#if X1_L2EF
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)), "l"(pol) : "memory");
#else
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)) : "memory");
#endif
}
__device__ __forceinline__ void bar_c() { asm volatile("bar.sync 1, %0;\n" ::"n"(NC) : "memory"); }
__device__ __forceinline__ uint4 lds128(const void* p) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(smem_u32(p)));
  return v;
}
__device__ __forceinline__ void red4(float* a, float4 v) {
  asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};\n" ::"l"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
// one 32-bit word = 8 E2M1 codes -> the 4 bf16x2 A registers (values e2m1 * 2^-126); DQ8 layout (lee101)
__device__ __forceinline__ void dq8(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_l(q, q, 10) & M;
  r2 = __funnelshift_l(q, q, 13) & M;
  r3 = ((q & 0x001B001Bu) * 0x1084u) & M;
}
__device__ __forceinline__ uint32_t bm_lo(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bm_hi(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// e4m3 bytes (row g, row g + 8) at byte offsets o, o + 1 of w -> bf16x2 (s_g * 2^64, s_g8 * 2^64); positive normal codes
__device__ __forceinline__ uint32_t scd(uint32_t w, uint32_t sel) { return __byte_perm(w, 0u, sel) * 16u + 0x5C005C00u; }
// 16 rows x 4 k16 steps of one A chunk word set against 8 b registers
__device__ __forceinline__ void chunk4(const uint4& q, uint32_t sg, const uint32_t* b, float (*acc)[4]) {
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    uint32_t r0, r1, r2, r3;
    dq8(w[st], r0, r1, r2, r3);
    mma(acc[st], bm_lo(r0, sg), bm_hi(r1, sg), bm_lo(r2, sg), bm_hi(r3, sg), b[2 * st], b[2 * st + 1]);
  }
}

// static part of the (expert, group) items: <= one group per CTA: all static (muldiv ranges); else the same number
// k = floor(POOLP % of the items / G) of contiguous groups per CTA, the rest [G k, nitems) is the dynamic pool
__device__ __forceinline__ void x1_split(int nitems, int G, int& lo, int& hi, int& nst) {
  if (nitems <= G || X1_POOLP >= 100) {
    lo = (int)((long long)blockIdx.x * nitems / G);
    hi = (int)((long long)(blockIdx.x + 1) * nitems / G);
    nst = nitems;
  } else {
    const int k = max(1, nitems * X1_POOLP / 100 / G);
    lo = blockIdx.x * k;
    hi = lo + k;
    nst = G * k;
  }
}

// (x2) T=1 epilogue, straight-line code specialised on the route count NR: every route's y loads unconditional and
// back to back (x1's guarded per-route blocks serialised one L2 round trip per route), shuffle trees interleaved,
// per-warp partial sums of squares [route][warp] in smem summed in a fixed order by every thread (no smem float
// atomics: CAS loops contended by 16 warps). Thread tid owns elements 8 tid .. 8 tid + 7; barid / nthr: the named
// barrier of the calling threads (the consumers: 1 / 512; the producer warp's dry run, X2_PWARM: 2 / 32).
template <int NR>
__device__ __forceinline__ void x2_epi1_nr(const float* __restrict__ y, float* ydst, __nv_bfloat16* odst, const Meta& S,
                                           float* part, const float (&w1)[8], const int tid, const int nthr,
                                           const int barid, const int dry) {
  constexpr int NRA = NR > 0 ? NR : 1;
  const int lane = tid & 31, warp = tid >> 5, n0 = tid * 8;
  float4 a[NRA][2];
  int rr[NRA];
#pragma unroll
  for (int r = 0; r < NR; ++r) rr[r] = S.rl[r] & 63;
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    const float4* yr = reinterpret_cast<const float4*>(y + (long long)rr[r] * H + n0);
    a[r][0] = __ldcg(yr);
    a[r][1] = __ldcg(yr + 1);
  }
  float s[NRA];
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    const float sc = S.rsc[r];
    s[r] = 0.f;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      a[r][q].x *= sc * w1[4 * q]; a[r][q].y *= sc * w1[4 * q + 1];
      a[r][q].z *= sc * w1[4 * q + 2]; a[r][q].w *= sc * w1[4 * q + 3];
      s[r] += a[r][q].x * a[r][q].x + a[r][q].y * a[r][q].y + a[r][q].z * a[r][q].z + a[r][q].w * a[r][q].w;
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1)
#pragma unroll
    for (int r = 0; r < NR; ++r) s[r] += __shfl_xor_sync(0xffffffffu, s[r], o);
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < NR; ++r) part[r * NCW + (warp & (NCW - 1))] = s[r];
  }
  STAMP(8, tid == 0 && !dry);
  asm volatile("bar.sync %0, %1;\n" ::"r"(barid), "r"(nthr) : "memory");
  STAMP(9, tid == 0 && !dry);
  float o[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = 0.f;
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    float ssr = 0.f;
#pragma unroll
    for (int k = 0; k < NCW / 4; ++k) {
      const float4 v4 = *reinterpret_cast<const float4*>(part + r * NCW + 4 * k);
      ssr += (v4.x + v4.y) + (v4.z + v4.w);
    }
    const float c = S.rtw[r] * rsqrtf(ssr * (1.f / H) + 1e-8f);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      o[4 * q] += c * a[r][q].x; o[4 * q + 1] += c * a[r][q].y;
      o[4 * q + 2] += c * a[r][q].z; o[4 * q + 3] += c * a[r][q].w;
    }
  }
  uint4 ov;
  __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
  for (int i = 0; i < 4; ++i) ob[i] = __floats2bfloat162_rn(o[2 * i], o[2 * i + 1]);
  *reinterpret_cast<uint4*>(odst + n0) = ov;
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    float4* yz = reinterpret_cast<float4*>(ydst + (dry ? 0 : (long long)rr[r] * H) + n0);
    __stcg(yz, make_float4(0.f, 0.f, 0.f, 0.f));
    __stcg(yz + 1, make_float4(0.f, 0.f, 0.f, 0.f));
  }
}

// (x2) one out-of-line copy (the consumers' epilogue and the producer warp's dry run execute the same instructions)
__device__ __noinline__ void x2_epi1(const float* __restrict__ y, float* ydst, __nv_bfloat16* odst, const Meta& S,
                                     float* part, const uint4 pvw, const int tid, const int nthr, const int barid,
                                     const int dry) {
  float w1[8];
  const uint32_t pw4[4] = {pvw.x, pvw.y, pvw.z, pvw.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    w1[2 * i] = 1.f + __uint_as_float(pw4[i] << 16);
    w1[2 * i + 1] = 1.f + __uint_as_float(pw4[i] & 0xffff0000u);
  }
  switch (S.nr) {
    case 0: x2_epi1_nr<0>(y, ydst, odst, S, part, w1, tid, nthr, barid, dry); break;
    case 1: x2_epi1_nr<1>(y, ydst, odst, S, part, w1, tid, nthr, barid, dry); break;
    case 2: x2_epi1_nr<2>(y, ydst, odst, S, part, w1, tid, nthr, barid, dry); break;
    case 3: x2_epi1_nr<3>(y, ydst, odst, S, part, w1, tid, nthr, barid, dry); break;
    case 4: x2_epi1_nr<4>(y, ydst, odst, S, part, w1, tid, nthr, barid, dry); break;
    case 5: x2_epi1_nr<5>(y, ydst, odst, S, part, w1, tid, nthr, barid, dry); break;
    case 6: x2_epi1_nr<6>(y, ydst, odst, S, part, w1, tid, nthr, barid, dry); break;
    case 7: x2_epi1_nr<7>(y, ydst, odst, S, part, w1, tid, nthr, barid, dry); break;
    default: x2_epi1_nr<8>(y, ydst, odst, S, part, w1, tid, nthr, barid, dry); break;
  }
}

// (x2) the producer warp as its own function: nvcc lays an early-return producer block out at the END of the kernel
// (after the whole epilogue), i.e. the code on the critical path to the first weight stage is fetched last
__device__ __noinline__ void x2_producer(const uint8_t* __restrict__ w, const int* __restrict__ ids,
                                         const int* __restrict__ ls, int* cnt, const int E, uint8_t* ring, Meta& S,
                                         float* y) {
  const int lane = threadIdx.x & 31, G = gridDim.x;
  const int lsv = __ldg(ls);
  uint32_t m = 0;
  if (lane < E) { const int e = (__ldg(ids + lane) - lsv + 512) & 255; if (e < 32) m |= 1u << e; }
  if (lane + 32 < E) { const int e = (__ldg(ids + lane + 32) - lsv + 512) & 255; if (e < 32) m |= 1u << e; }
  m = __reduce_or_sync(0xffffffffu, m);
  const int nitems = __popc(m) * 128;
  int lo, hi, nst;
  x1_split(nitems, G, lo, hi, nst);
  if (lane == 0) {
    uint64_t pol = 0;
#if X1_L2EF
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
#endif
    int slot = 0;
    uint32_t ph = 0;
    auto issue = [&](const uint8_t* item, int st) {
      mbar_wait(&S.empty[slot], ph ^ 1u);
      mbar_expect(&S.full[slot], st_size(st));
      bulk_g2s(ring + slot * SLOT_B, item + st_off(st), st_size(st), &S.full[slot], pol);
      if (++slot == NS) { slot = 0; ph ^= 1u; }
    };
    for (int a = lo; a < hi;) {
      const int b = min(min(hi, ((a >> 7) + 1) << 7), a + MAXG);
      const uint8_t* src = w + (long long)__fns(m, 0, (a >> 7) + 1) * EXP_B + (long long)(a & 127) * ITEM_B;
      for (int it = 0; it < b - a; ++it)
        for (int st = 0; st < NSA; ++st) issue(src + (long long)it * ITEM_B, st);
      for (int ri = 0; ri < NSB; ++ri) {  // row blocks rotated by CTA: concurrent reductions hit different lines
        const int rb = (ri + blockIdx.x) % NSB;
        for (int it = 0; it < b - a; ++it) issue(src + (long long)it * ITEM_B, NSA + rb);
      }
      a = b;
    }
    if (nst < nitems) {  // dynamic pool: one ticket ahead; each pool group is a one-group sub-range
      int cur = atomicAdd(cnt + 1, 1) + nst;
      for (int k = 0;; ++k) {
        if (cur >= nitems) {  // stop signal: a phase of the next slot's full barrier without bytes
          mbar_wait(&S.empty[slot], ph ^ 1u);
          S.dyn[k & 15] = -1;
          mbar_arrive(&S.full[slot]);
          break;
        }
        S.dyn[k & 15] = cur;
        const uint8_t* src = w + (long long)__fns(m, 0, (cur >> 7) + 1) * EXP_B + (long long)(cur & 127) * ITEM_B;
        for (int st = 0; st < NSA; ++st) issue(src, st);
        const int nxt = atomicAdd(cnt + 1, 1) + nst;  // the next ticket only now: no work reserved ahead
        for (int ri = 0; ri < NSB; ++ri) issue(src, NSA + (ri + blockIdx.x) % NSB);
        cur = nxt;
      }
    }
  }
#if X2_PWARM
  if (NTOK == 1 && X2_EPI) {  // (x2) the warp is idle now (all stages issued, the consumers still have ~NS to go): run
    // the epilogue's code dry so this SM's instruction cache holds it when (if) this CTA arrives last
    __syncwarp();
    x2_epi1(y, y + 64 * H, reinterpret_cast<__nv_bfloat16*>(y + 72 * H), S, S.dpart, make_uint4(0u, 0u, 0u, 0u), lane,
            32, 2, 1);
  }
#endif
}

__global__ void __launch_bounds__(NTH, 1) x1_moe(const Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* ring = smem;
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + OFF_X);
  float* P = reinterpret_cast<float*>(smem + OFF_P);
  __nv_bfloat16* IB = reinterpret_cast<__nv_bfloat16*>(smem + OFF_IB);
  float* RS = reinterpret_cast<float*>(smem + OFF_RS);
  Meta& S = *reinterpret_cast<Meta*>(smem + OFF_META);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x;
  const int M = p.M, E = M * 8;

  STAMP(0, tid == 0);
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NS; ++s) { mbar_init(&S.full[s], 1); mbar_init(&S.empty[s], NCW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    S.emask = 0;
    S.nr = 0;
    S.flag = 0;
  }
  if (tid < 32) S.ecnt[tid] = 0;
  if (tid < 64) S.ss[tid] = 0.f;
  if (tid < 8) S.tcnt[tid] = 0;
  if (tid < 2) S.zero[tid] = make_uint4(0u, 0u, 0u, 0u);
#if !X1_EARLY
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  // consumers issue every global load they need before the producer floods DRAM with the weight stream:
  // (1 + post_expert_norm) for the epilogue, x (unless X1_EARLY: after the wait), routing inputs
  constexpr int EPT = H / NC;  // epilogue elements per thread (8 or 16), contiguous
  constexpr int XI = (NTOK * (H / 8) + NC - 1) / NC;
  const int n0 = tid * EPT;
  float w1[EPT];
  uint4 pv[EPT / 8];
  uint4 xv[XI];
  const bool fnorm = NTOK == 1 && p.nw != nullptr;  // (x2)
  float4 nwa = make_float4(0.f, 0.f, 0.f, 0.f), nwb = nwa;
  int rid = 0, rls = 0;
  float rtw = 0.f;
  if (warp < NCW) {
#pragma unroll
    for (int q = 0; q < EPT / 8; ++q) pv[q] = __ldg(reinterpret_cast<const uint4*>(p.pw + n0) + q);
    if (fnorm) {  // (x2) the norm weight of elements 4 tid.. and 2048 + 4 tid.. (prenorm's virtual threads tid, tid + 512)
      nwa = __ldg(reinterpret_cast<const float4*>(p.nw) + tid);
      nwb = __ldg(reinterpret_cast<const float4*>(p.nw) + tid + NC);
    }
#if !X1_EARLY
#pragma unroll
    for (int k = 0; k < XI; ++k) {
      const int i = tid + k * NC;
      if (!fnorm && i < M * (H / 8)) xv[k] = __ldg(reinterpret_cast<const uint4*>(p.x) + i);
    }
#endif
    if (tid < E) { rid = __ldg(p.ids + tid); rls = __ldg(p.ls); rtw = __ldg(p.tw + tid); }
    if (tid >= 64 && tid < 96) S.gsa[tid - 64] = __ldg(p.gsA + tid - 64);
    if (tid >= 96 && tid < 128) S.gsb[tid - 96] = __ldg(p.gsB + tid - 96);
  }
  __syncthreads();
  if (warp == NCW) {  // producer: routes on its own (warp ballots), then one lane streams the CTA's stages
#if X2_PFIRST
    x2_producer(p.w, p.ids, p.ls, p.cnt, E, ring, S, p.y);
#else
    const int lsv = __ldg(p.ls);
    uint32_t m = 0;
    if (lane < E) { const int e = (__ldg(p.ids + lane) - lsv + 512) & 255; if (e < 32) m |= 1u << e; }
    if (lane + 32 < E) { const int e = (__ldg(p.ids + lane + 32) - lsv + 512) & 255; if (e < 32) m |= 1u << e; }
    m = __reduce_or_sync(0xffffffffu, m);
    const int nitems = __popc(m) * 128;
    int lo, hi, nst;
    x1_split(nitems, G, lo, hi, nst);
    if (lane == 0) {
      uint64_t pol = 0;
#if X1_L2EF
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
#endif
      int slot = 0;
      uint32_t ph = 0;
      auto issue = [&](const uint8_t* item, int st) {
        mbar_wait(&S.empty[slot], ph ^ 1u);
        mbar_expect(&S.full[slot], st_size(st));
        bulk_g2s(ring + slot * SLOT_B, item + st_off(st), st_size(st), &S.full[slot], pol);
        if (++slot == NS) { slot = 0; ph ^= 1u; }
      };
      for (int a = lo; a < hi;) {
        const int b = min(min(hi, ((a >> 7) + 1) << 7), a + MAXG);
        const uint8_t* src = p.w + (long long)__fns(m, 0, (a >> 7) + 1) * EXP_B + (long long)(a & 127) * ITEM_B;
        for (int it = 0; it < b - a; ++it)
          for (int st = 0; st < NSA; ++st) issue(src + (long long)it * ITEM_B, st);
        for (int ri = 0; ri < NSB; ++ri) {  // row blocks rotated by CTA: concurrent reductions hit different lines
          const int rb = (ri + blockIdx.x) % NSB;
          for (int it = 0; it < b - a; ++it) issue(src + (long long)it * ITEM_B, NSA + rb);
        }
        a = b;
      }
      if (nst < nitems) {  // dynamic pool: one ticket ahead; each pool group is a one-group sub-range
        int cur = atomicAdd(p.cnt + 1, 1) + nst;
        for (int k = 0;; ++k) {
          if (cur >= nitems) {  // stop signal: a phase of the next slot's full barrier without bytes
            mbar_wait(&S.empty[slot], ph ^ 1u);
            S.dyn[k & 15] = -1;
            mbar_arrive(&S.full[slot]);
            break;
          }
          S.dyn[k & 15] = cur;
          const uint8_t* src = p.w + (long long)__fns(m, 0, (cur >> 7) + 1) * EXP_B + (long long)(cur & 127) * ITEM_B;
          for (int st = 0; st < NSA; ++st) issue(src, st);
          const int nxt = atomicAdd(p.cnt + 1, 1) + nst;  // the next ticket only now: no work reserved ahead
          for (int ri = 0; ri < NSB; ++ri) issue(src, NSA + (ri + blockIdx.x) % NSB);
          cur = nxt;
        }
      }
    }
#endif
#if !X2_PFIRST
    return;
  }
  {
#else
  } else {  // (x2) consumers: an else branch (not code after an early return) keeps the producer's code first
#endif
  // consumers' routing: local routes -> experts (sorted by id), each expert's route columns
  int le = -1;
  if (tid < E) {
    const int e = (rid - rls + 512) & 255;
    if (e < 32) { le = e; atomicOr(&S.emask, 1 << e); }
  }
  bar_c();
  const uint32_t emask = (uint32_t)S.emask;
  if (le >= 0) {
    const int ei = __popc(emask & ((1u << le) - 1u));
    const int c = atomicAdd(&S.ecnt[ei], 1);
    S.eroute[ei][c] = tid;
    const int ri = atomicAdd(&S.nr, 1);
    S.rl[ri] = tid;
    S.rsc[ri] = S.gsb[le];
    S.rtw[ri] = rtw;
    S.trl[tid >> 3][atomicAdd(&S.tcnt[tid >> 3], 1)] = ri;
  }
  if (tid < 32 && ((emask >> tid) & 1u)) S.exps[__popc(emask & ((1u << tid) - 1u))] = tid;
  const int nitems = __popc(emask) * 128;
  int lo, hi, nst;
  x1_split(nitems, G, lo, hi, nst);
  STAMP(1, tid == 0);
#if X1_EARLY
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#pragma unroll
  for (int k = 0; k < XI; ++k) {
    const int i = tid + k * NC;
    if (!fnorm && i < M * (H / 8)) xv[k] = __ldg(reinterpret_cast<const uint4*>(p.x) + i);
  }
#endif
  uint2 xra = make_uint2(0u, 0u), xrb = xra;
  constexpr bool DB = NTOK == 1 && X2_DB;
  int gbr = 0;
  if (DB && tid == 0) gbr = __ldcg(p.cnt + 2);  // (x2) written by the previous launch's last CTA (complete)
  if (fnorm) {  // (x2) the raw row (complete after the wait)
    xra = __ldcg(reinterpret_cast<const uint2*>(p.x) + tid);
    xrb = __ldcg(reinterpret_cast<const uint2*>(p.x) + tid + NC);
  }
#pragma unroll
  for (int q = 0; q < EPT / 8; ++q) {
    const __nv_bfloat16* pb = reinterpret_cast<const __nv_bfloat16*>(&pv[q]);
#pragma unroll
    for (int i = 0; i < 8; ++i) w1[8 * q + i] = 1.f + __bfloat162float(pb[i]);
  }
  if (fnorm) {
    // (x2) layer_prenorm (lg_glue.cu prenorm_kernel, 1024 threads x 4 values, block_sum) bit for bit: this thread is
    // its virtual threads tid (virtual warp = warp) and tid + 512 (virtual warp + 16), same lanes, same trees
    const float va[4] = {__uint_as_float(xra.x << 16), __uint_as_float(xra.x & 0xffff0000u),
                         __uint_as_float(xra.y << 16), __uint_as_float(xra.y & 0xffff0000u)};
    const float vb[4] = {__uint_as_float(xrb.x << 16), __uint_as_float(xrb.x & 0xffff0000u),
                         __uint_as_float(xrb.y << 16), __uint_as_float(xrb.y & 0xffff0000u)};
    float sa = va[0] * va[0] + va[1] * va[1] + va[2] * va[2] + va[3] * va[3];
    float sb = vb[0] * vb[0] + vb[1] * vb[1] + vb[2] * vb[2] + vb[3] * vb[3];
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      sa += __shfl_xor_sync(0xffffffffu, sa, o);
      sb += __shfl_xor_sync(0xffffffffu, sb, o);
    }
    if (lane == 0) { RS[warp] = sa; RS[warp + NCW] = sb; }
    bar_c();
    float tt = RS[lane];
#pragma unroll
    for (int o = 16; o; o >>= 1) tt += __shfl_xor_sync(0xffffffffu, tt, o);
    const float rs = rsqrtf(tt / (float)H + p.eps);
    __nv_bfloat162 o2[4] = {__floats2bfloat162_rn(va[0] * rs * nwa.x, va[1] * rs * nwa.y),
                            __floats2bfloat162_rn(va[2] * rs * nwa.z, va[3] * rs * nwa.w),
                            __floats2bfloat162_rn(vb[0] * rs * nwb.x, vb[1] * rs * nwb.y),
                            __floats2bfloat162_rn(vb[2] * rs * nwb.z, vb[3] * rs * nwb.w)};
    *reinterpret_cast<uint2*>(xs + 4 * tid) = *reinterpret_cast<const uint2*>(&o2[0]);
    *reinterpret_cast<uint2*>(xs + 4 * (tid + NC)) = *reinterpret_cast<const uint2*>(&o2[2]);
  } else {
#pragma unroll
    for (int k = 0; k < XI; ++k) {
      const int i = tid + k * NC;
      if (i < M * (H / 8)) *reinterpret_cast<uint4*>(xs + (i / (H / 8)) * XP + (i % (H / 8)) * 8) = xv[k];
    }
  }
  if (DB && tid == 0) S.gb = gbr & 1;
  bar_c();
  if (DB) {  // (x2) zero the other buffer (the previous launch's 8 route rows): 8192 float4, one per thread of CTAs 0..15
    const int i = blockIdx.x * NC + tid;
    if (i < 8 * H / 4)
      __stcg(reinterpret_cast<float4*>(p.y + (S.gb ? 0 : 80 * H)) + i, make_float4(0.f, 0.f, 0.f, 0.f));
  }

  const int g8 = lane >> 2, t = lane & 3;
  int slot = 0;
  uint32_t ph = 0;
  bool first = true;
  // one sub-range [a, b) of one expert: gate/up of every group, then the down row blocks over the range's k
  auto do_range = [&](const int a, const int b, const bool skip0) {
   const int ei = a >> 7, ne = S.ecnt[ei], e = S.exps[ei];
   for (int it = a; it < b; ++it) {
    const bool hasx = g8 < ne;
    // this warp's x fragments for the whole item (k-chunks h * CPS + warp * CPW + c); lanes without a route column
    // read the zero block
    uint32_t xf[2][CPW][8];
    {
      const uint32_t xb0 = hasx ? smem_u32(xs + (S.eroute[ei][g8] >> 3) * XP + 16 * t) : smem_u32(&S.zero[0]);
      const uint32_t xst = hasx ? 128u : 0u;
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
          const uint32_t a_ = xb0 + (uint32_t)(h * CPS + warp * CPW + c) * xst;
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(xf[h][c][0]), "=r"(xf[h][c][1]), "=r"(xf[h][c][2]), "=r"(xf[h][c][3]) : "r"(a_));
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+16];\n"
                       : "=r"(xf[h][c][4]), "=r"(xf[h][c][5]), "=r"(xf[h][c][6]), "=r"(xf[h][c][7]) : "r"(a_));
        }
    }
    uint32_t s5w[3] = {0u, 0u, 0u}, s5K = 0u;
    float acc[4][2][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int j = 0; j < 2; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
    // ---- phase A: stage sa = tile sa >> 1, K half sa & 1 (unrolled: the tile index is compile-time)
#pragma unroll
    for (int sa = 0; sa < NSA; ++sa) {
      const int m = sa >> 1, h = sa & 1;
      if (!(skip0 && sa == 0 && it == a)) mbar_wait(&S.full[slot], ph);
      STAMP(2, first && tid == 0);
      first = false;
      const uint8_t* sb = ring + slot * SLOT_B;
      uint32_t scw[CPW / 2];
      if constexpr (X1_S5A) {
        if (sa == 0 || sa == 4) {  // this half's 3 words; K = the base slot's bf16x2 addend
#pragma unroll
          for (int k = 0; k < 3; ++k) s5w[k] = *reinterpret_cast<const uint32_t*>(sb + STA_B + (warp * 3 + k) * 128 + lane * 4);
          s5K = ((s5w[2] & 0x7C007C00u) >> 6) + (0x5C005C00u + (uint32_t)X1_S5B0 * 0x00100010u);
        }
      } else if constexpr (CPW == 2) {
        scw[0] = *reinterpret_cast<const uint32_t*>(sb + CPS * 512 + warp * 64 * CPW + lane * 4);
      } else {
        const uint2 v = *reinterpret_cast<const uint2*>(sb + CPS * 512 + warp * 64 * CPW + lane * 8);
        scw[0] = v.x;
        scw[1] = v.y;
      }
#pragma unroll
      for (int c = 0; c < CPW; ++c) {
        const uint4 q = lds128(sb + (warp * CPW + c) * 512 + lane * 16);
        uint32_t sg;
        if constexpr (X1_S5A) {
          const int j = (sa & 3) * CPW + c;  // chunk pair j of the half: word j / 3, slot j % 3
          const uint32_t wd = s5w[j / 3];
          sg = (j % 3 == 0) ? (wd & 0x001F001Fu) * 16u + s5K
             : (j % 3 == 1) ? ((wd & 0x03E003E0u) >> 1) + s5K : ((wd & 0x7C007C00u) >> 6) + s5K;
        } else {
          sg = scd(scw[c >> 1], (c & 1) ? 0x4342u : 0x4140u);
        }
        const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq8(w[st], r0, r1, r2, r3);
          if (!X1_NOCOMP)
            mma(acc[m][st & 1], bm_lo(r0, sg), bm_hi(r1, sg), bm_lo(r2, sg), bm_hi(r3, sg), xf[h][c][2 * st], xf[h][c][2 * st + 1]);
          else acc[m][0][0] += __uint_as_float(r0 & r1 & r2 & r3 & sg & xf[h][c][2 * st]);
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&S.empty[slot]);
      if (++slot == NS) { slot = 0; ph ^= 1u; }
    }
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      float* pp = P + ((it - a) % PB) * PSZ + (warp * 4 + m) * 16 * NTOK;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int col = 2 * t + (k & 1), row = g8 + 8 * (k >> 1);
        if (col < NTOK) pp[row * NTOK + col] = acc[m][0][k] + acc[m][1][k];
      }
    }
    bar_c();
    STAMP(3, tid == 0);
    if (tid < 256) {  // inter[j][n] = silu(gate) * up, j = this item's 32 rows, n = the expert's route columns
      const int j = tid >> 3, n = tid & 7;
      float v = 0.f;
      if (n < ne && n < NTOK) {
        const int gm = j >> 4, r = j & 15;
        float gt = 0.f, up = 0.f;
#pragma unroll
        const float* pq = P + ((it - a) % PB) * PSZ;
        for (int k = 0; k < NCW; ++k) {
          gt += pq[((k * 4 + gm) * 16 + r) * NTOK + n];
          up += pq[((k * 4 + gm + 2) * 16 + r) * NTOK + n];
        }
        const float sA = S.gsa[e];
        gt *= sA;
        up *= sA;
        v = gt / (1.f + __expf(-gt)) * up;
      }
      IB[(it - a) * 256 + n * 32 + j] = __float2bfloat16_rn(v);
    }
    if (PB == 1 || it == b - 1) bar_c();  // P free for the next group / IB complete for phase B
   }
    float* rs = RS + warp * RSW;
    // ---- phase B: rows 32 * (sb * CPS + warp * CPW + c) .. + 32 of the partial down projection over the range's k
    for (int sri = 0; sri < NSB; ++sri) {
     const int sbi = (sri + blockIdx.x) % NSB;
     float d[CPW][2][4];
#pragma unroll
     for (int c = 0; c < CPW; ++c)
#pragma unroll
       for (int m2 = 0; m2 < 2; ++m2) d[c][m2][0] = d[c][m2][1] = d[c][m2][2] = d[c][m2][3] = 0.f;
     for (int it = a; it < b; ++it) {
      const uint4 ib = lds128(IB + (it - a) * 256 + g8 * 32 + 8 * t);
      mbar_wait(&S.full[slot], ph);
      const uint8_t* sb = ring + slot * SLOT_B;
      uint32_t scw[CPW];
      if constexpr (CPW == 2) {
        const uint2 v = *reinterpret_cast<const uint2*>(sb + CPS * 512 + warp * 64 * CPW + (g8 * 2 + (t >> 1)) * 8);
        scw[0] = v.x;
        scw[1] = v.y;
      } else {
        const uint4 v = *reinterpret_cast<const uint4*>(sb + CPS * 512 + warp * 64 * CPW + (g8 * 2 + (t >> 1)) * 16);
        scw[0] = v.x; scw[1] = v.y; scw[2] = v.z; scw[3] = v.w;
      }
#pragma unroll
      for (int c = 0; c < CPW; ++c) {
        const uint4 q = lds128(sb + (warp * CPW + c) * 512 + lane * 16);
        const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
        for (int m2 = 0; m2 < 2; ++m2) {
          const uint32_t sg = scd(scw[c], m2 ? 0x4342u : 0x4140u);
#pragma unroll
          for (int st = 0; st < 2; ++st) {
            uint32_t r0, r1, r2, r3;
            dq8(w[m2 * 2 + st], r0, r1, r2, r3);
            if (!X1_NOCOMP) mma(d[c][m2], bm_lo(r0, sg), bm_hi(r1, sg), bm_lo(r2, sg), bm_hi(r3, sg), st ? ib.z : ib.x, st ? ib.w : ib.y);
            else d[c][m2][0] += __uint_as_float(r0 & r1 & r2 & r3 & sg & ib.x);
          }
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&S.empty[slot]);
      if (++slot == NS) { slot = 0; ph ^= 1u; }
     }
      const int rowbase = 32 * (sbi * CPS + warp * CPW);
      if constexpr (NTOK == 1) {  // one route column: lanes t = 0 hold rows g8, g8 + 8 of every tile
        if (t == 0) {
#pragma unroll
          for (int c = 0; c < CPW; ++c)
#pragma unroll
            for (int m2 = 0; m2 < 2; ++m2) {
              rs[(c * 2 + m2) * 16 + g8] = d[c][m2][0];
              rs[(c * 2 + m2) * 16 + g8 + 8] = d[c][m2][2];
            }
        }
        __syncwarp();
        if (lane < 8 * CPW && !X1_NORED)
          red4(p.y + (DB && S.gb ? 80 * H : 0) + (long long)S.eroute[ei][0] * H + rowbase + 4 * lane,
               *reinterpret_cast<const float4*>(rs + 4 * lane));
      } else {
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
#pragma unroll
          for (int m2 = 0; m2 < 2; ++m2) {
            const int row = (c * 2 + m2) * 16 + g8;
            if (2 * t < ne) { rs[(2 * t) * (32 * CPW) + row] = d[c][m2][0]; rs[(2 * t) * (32 * CPW) + row + 8] = d[c][m2][2]; }
            if (2 * t + 1 < ne) {
              rs[(2 * t + 1) * (32 * CPW) + row] = d[c][m2][1];
              rs[(2 * t + 1) * (32 * CPW) + row + 8] = d[c][m2][3];
            }
          }
        }
        __syncwarp();
        for (int f = lane; f < ne * 8 * CPW; f += 32) {
          const int n = f / (8 * CPW), r4 = f % (8 * CPW);
          const float4 v = *reinterpret_cast<const float4*>(rs + n * (32 * CPW) + 4 * r4);
          if (!X1_NORED) red4(p.y + (long long)S.eroute[ei][n] * H + rowbase + 4 * r4, v);
        }
      }
      __syncwarp();
    }
  };
  for (int a = lo; a < hi;) {
    const int b = min(min(hi, ((a >> 7) + 1) << 7), a + MAXG);
    do_range(a, b, false);
    a = b;
  }
  if (nst < nitems) {
    for (int k = 0;; ++k) {
      mbar_wait(&S.full[slot], ph);  // the pool group's first stage, or the stop signal
      const int g = S.dyn[k & 15];
      if (g < 0) break;
      do_range(g, g + 1, true);
    }
  }
  // ---- arrival; the last CTA applies the post-expert norm and the routing weights
  STAMP(4, tid == 0);
  bar_c();  // (CTA barrier, then one acq_rel atomic: releases every thread's reductions, acquires the others')
#if X2_DIAG == 2
  if (tid == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  return;  // (x2 diagnostic: no arrival, no epilogue; output wrong)
#endif
  STAMP(5, tid == 0);
  if (tid == 0) {
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    int old;
    asm volatile("atom.add.acq_rel.gpu.global.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(p.cnt) : "memory");
    S.flag = (old == G - 1) ? 1 : (old == 0 ? 2 : 0);
    STAMP(7, true);
  }
  bar_c();
#if X2_DIAG == 1
  if (tid == 0 && S.flag == 1) { p.cnt[0] = 0; p.cnt[1] = 0; }
  return;  // (x2 diagnostic: arrival only, no epilogue; output wrong)
#endif
  const bool dry = S.flag != 1;  // a non-last CTA (X1_EPIWARM): same code, writes go to the dummy rows
  if (dry && !(X1_EPIWARM == 1 || (X1_EPIWARM == 2 && S.flag == 2))) return;
  float* const ydst = dry ? p.y + 64 * H : p.y;
  __nv_bfloat16* const odst = dry ? reinterpret_cast<__nv_bfloat16*>(p.y + 72 * H) : p.out;
  const int nr = S.nr;
  auto ld = [&](int rt, float sc, float* v) {
    const float* yr = p.y + (long long)rt * H + n0;
#pragma unroll
    for (int q = 0; q < EPT / 4; ++q) {
#if X2_DIAG == 4
      const float4 a = make_float4(1.f * rt, 2.f * q, 1.f, 0.5f);  // (diagnostic: no y loads)
#else
      const float4 a = __ldcg(reinterpret_cast<const float4*>(yr) + q);
#endif
      v[4 * q] = a.x * sc * w1[4 * q]; v[4 * q + 1] = a.y * sc * w1[4 * q + 1];
      v[4 * q + 2] = a.z * sc * w1[4 * q + 2]; v[4 * q + 3] = a.w * sc * w1[4 * q + 3];
    }
  };
  auto zero = [&](int rt) {
    float* yr = ydst + (dry ? 0 : (long long)rt * H) + n0;
#pragma unroll
    if (X2_DIAG != 3)  // (diagnostic 3: y not zeroed)
      for (int q = 0; q < EPT / 4; ++q) __stcg(reinterpret_cast<float4*>(yr) + q, make_float4(0.f, 0.f, 0.f, 0.f));
  };
  auto ssum = [&](int r, const float* v) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < EPT; ++i) s += v[i] * v[i];
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (X2_DIAG == 5) { if (lane == 0 && warp == 0) S.ss[r] = 16.f * s; }  // (diagnostic 5: no smem CAS loops)
    else if (lane == 0) atomicAdd(&S.ss[r], s);
  };
  auto store = [&](int tk, const float* o) {
#pragma unroll
    for (int q = 0; q < EPT / 8; ++q) {
      uint4 ov;
      __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
      for (int i = 0; i < 4; ++i) ob[i] = __floats2bfloat162_rn(o[8 * q + 2 * i], o[8 * q + 2 * i + 1]);
      *(reinterpret_cast<uint4*>(odst + (long long)tk * H + n0) + q) = ov;
    }
  };
  if constexpr (NTOK == 1 && X2_EPI == 2) {
    // (x2) x1's epilogue with the raw loads of every route issued before any use (x1's ld() consumed each route's loads
    // in its own guarded block: one L2 round trip per route), per-warp partials [route][warp] in the idle red staging
    // smem summed in a fixed order (x1: smem float atomicAdd = CAS loops contended by 16 warps), and with X2_DB no
    // zeroing stores in the tail
    const float* yb = p.y + (DB && S.gb ? 80 * H : 0);
    float4 a[8][EPT / 4];
#pragma unroll
    for (int r = 0; r < 8; ++r)
      if (r < nr) {
        const float4* yr = reinterpret_cast<const float4*>(yb + (long long)S.rl[r] * H + n0);
#pragma unroll
        for (int q = 0; q < EPT / 4; ++q) {
#if X2_DIAG == 4
          a[r][q] = make_float4(1.f * r, 2.f * q, 1.f, 0.5f);
#else
          a[r][q] = __ldcg(yr + q);
#endif
        }
      }
    float sr[8];
#pragma unroll
    for (int r = 0; r < 8; ++r)
      if (r < nr) {
        const float sc = S.rsc[r];
        sr[r] = 0.f;
#pragma unroll
        for (int q = 0; q < EPT / 4; ++q) {
          a[r][q].x *= sc * w1[4 * q]; a[r][q].y *= sc * w1[4 * q + 1];
          a[r][q].z *= sc * w1[4 * q + 2]; a[r][q].w *= sc * w1[4 * q + 3];
          sr[r] += a[r][q].x * a[r][q].x + a[r][q].y * a[r][q].y + a[r][q].z * a[r][q].z + a[r][q].w * a[r][q].w;
        }
      }
#pragma unroll
    for (int o = 16; o; o >>= 1)
#pragma unroll
      for (int r = 0; r < 8; ++r)
        if (r < nr) sr[r] += __shfl_xor_sync(0xffffffffu, sr[r], o);
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < 8; ++r)
        if (r < nr) RS[r * NCW + warp] = sr[r];
    }
    STAMP(8, tid == 0);
    bar_c();
    STAMP(9, tid == 0);
    float o[EPT];
#pragma unroll
    for (int i = 0; i < EPT; ++i) o[i] = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r)
      if (r < nr) {
        float ssr = 0.f;
#pragma unroll
        for (int k = 0; k < NCW / 4; ++k) {
          const float4 v4 = *reinterpret_cast<const float4*>(RS + r * NCW + 4 * k);
          ssr += (v4.x + v4.y) + (v4.z + v4.w);
        }
        const float c = S.rtw[r] * rsqrtf(ssr * (1.f / H) + 1e-8f);
#pragma unroll
        for (int q = 0; q < EPT / 4; ++q) {
          o[4 * q] += c * a[r][q].x; o[4 * q + 1] += c * a[r][q].y;
          o[4 * q + 2] += c * a[r][q].z; o[4 * q + 3] += c * a[r][q].w;
        }
        if (!DB) zero(S.rl[r]);
      }
    store(0, o);
  } else if constexpr (NTOK == 1 && X2_EPI == 1) {
    x2_epi1(p.y, ydst, odst, S, RS, pv[0], tid, NC, 1, dry ? 1 : 0);
  } else if constexpr (NTOK == 1) {
    float v[8][EPT];
#pragma unroll
    for (int r = 0; r < 8; ++r)  // every route's loads in flight before the first reduction
      if (r < nr) ld(S.rl[r], S.rsc[r], v[r]);
#pragma unroll
    for (int r = 0; r < 8; ++r)
      if (r < nr) ssum(r, v[r]);
    STAMP(8, tid == 0);
    bar_c();
    STAMP(9, tid == 0);
    float o[EPT];
#pragma unroll
    for (int i = 0; i < EPT; ++i) o[i] = 0.f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      if (r < nr) {
        const float c = S.rtw[r] * rsqrtf(S.ss[r] * (1.f / H) + 1e-8f);
#pragma unroll
        for (int i = 0; i < EPT; ++i) o[i] += c * v[r][i];
        zero(S.rl[r]);
      }
    }
    store(0, o);
  } else {
    // warps work on (route, quarter row) units for the sums of squares, then on (token, quarter row) units for the
    // output; (1 + w) goes through smem (the ring is free now); every unit's loads are in flight together
    float* w1s = reinterpret_cast<float*>(ring);
#pragma unroll
    for (int i = 0; i < EPT; ++i) w1s[n0 + i] = w1[i];
    bar_c();
    for (int u = warp; u < nr * 4; u += NCW) {
      const int r = u >> 2, q0 = (u & 3) * 1024 + lane * 4;
      const float* yr = p.y + (long long)S.rl[r] * H;
      float4 v[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) v[k] = __ldcg(reinterpret_cast<const float4*>(yr + q0 + 128 * k));
      const float sc = S.rsc[r];
      float sacc = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float* w = w1s + q0 + 128 * k;
        const float a0 = v[k].x * sc * w[0], a1 = v[k].y * sc * w[1], a2 = v[k].z * sc * w[2], a3 = v[k].w * sc * w[3];
        sacc += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) sacc += __shfl_xor_sync(0xffffffffu, sacc, o);
      if (lane == 0) atomicAdd(&S.ss[r], sacc);
    }
    bar_c();
    for (int u = warp; u < M * 4; u += NCW) {
      const int tk = u >> 2, q0 = (u & 3) * 1024 + lane * 4, nt = S.tcnt[tk];
      float4 o[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) o[k] = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int j = 0; j < nt; ++j) {
        const int r = S.trl[tk][j];
        const float c = S.rtw[r] * rsqrtf(S.ss[r] * (1.f / H) + 1e-8f) * S.rsc[r];
        float* yr = p.y + (long long)S.rl[r] * H;
        float4 v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = __ldcg(reinterpret_cast<const float4*>(yr + q0 + 128 * k));
        float* yz = dry ? ydst : yr;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          o[k].x += c * v[k].x; o[k].y += c * v[k].y; o[k].z += c * v[k].z; o[k].w += c * v[k].w;
          __stcg(reinterpret_cast<float4*>(yz + q0 + 128 * k), make_float4(0.f, 0.f, 0.f, 0.f));
        }
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float* w = w1s + q0 + 128 * k;
        __nv_bfloat162 b2[2] = {__floats2bfloat162_rn(o[k].x * w[0], o[k].y * w[1]),
                                __floats2bfloat162_rn(o[k].z * w[2], o[k].w * w[3])};
        *reinterpret_cast<uint2*>(odst + (long long)tk * H + q0 + 128 * k) = *reinterpret_cast<uint2*>(b2);
      }
    }
  }
  if (tid == 0 && !dry) {
    p.cnt[0] = 0;
    p.cnt[1] = 0;
    if (DB) p.cnt[2] = S.gb ^ 1;  // (x2) the next launch accumulates into the buffer zeroed during this one
  }
  STAMP(6, tid == 0);
  }  // (x2) consumers
}
}  // namespace x1

#ifndef X1_NO_HOST
#include <torch/extension.h>
static bool g_x1_attr = false;
int64_t x1_run(int64_t w, int64_t gsA, int64_t gsB, int64_t pw, int64_t x, int64_t ids, int64_t tw, int64_t ls,
               int64_t out, int64_t y, int64_t cnt, int64_t M, int64_t grid, int64_t pdl, int64_t stream, int64_t nw,
               double eps) {
  if (nw && (M != 1 || x1::NTOK != 1 || x1::NC != 512)) return -3;
  if (M < 1 || M > x1::NTOK) return -1;
  if (!g_x1_attr) {
    if (cudaFuncSetAttribute(x1::x1_moe, cudaFuncAttributeMaxDynamicSharedMemorySize, x1::SMEM) != cudaSuccess) return -2;
    g_x1_attr = true;
  }
  x1::Params p;
  p.w = reinterpret_cast<const uint8_t*>(w);
  p.gsA = reinterpret_cast<const float*>(gsA);
  p.gsB = reinterpret_cast<const float*>(gsB);
  p.pw = reinterpret_cast<const __nv_bfloat16*>(pw);
  p.x = reinterpret_cast<const __nv_bfloat16*>(x);
  p.ids = reinterpret_cast<const int*>(ids);
  p.tw = reinterpret_cast<const float*>(tw);
  p.ls = reinterpret_cast<const int*>(ls);
  p.out = reinterpret_cast<__nv_bfloat16*>(out);
  p.y = reinterpret_cast<float*>(y);
  p.cnt = reinterpret_cast<int*>(cnt);
  p.M = (int)M;
  p.nw = reinterpret_cast<const float*>(nw);
  p.eps = (float)eps;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(x1::NTH);
  cfg.dynamicSmemBytes = x1::SMEM;
  cfg.stream = reinterpret_cast<cudaStream_t>(stream);
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return (int64_t)cudaLaunchKernelEx(&cfg, x1::x1_moe, p);
}
int64_t x1_set_prof(int64_t ptr) {
#if X1_PROF
  unsigned long long* p = reinterpret_cast<unsigned long long*>(ptr);
  return (int64_t)cudaMemcpyToSymbol(x1::x1_prof_buf, &p, sizeof(p));
#else
  return -1;
#endif
}
std::vector<int64_t> x1_info() {
  cudaFuncAttributes a;
  cudaFuncGetAttributes(&a, x1::x1_moe);
  return {(int64_t)a.numRegs, (int64_t)a.localSizeBytes, (int64_t)x1::SMEM, (int64_t)x1::NS, (int64_t)x1::NTH};
}
#endif
'''

# x2 host side = x1_host.py + agent x2's changes (rewrite/NOTES_x2.md: x1_run's nw / eps = the fused pre-expert norm).
# x1 host side (team AkshitPareek, agent x1; rewrite/NOTES_x1.md): the item repack, builds and launcher of x1_moe.cu.
# The DQ8 code layout (_X1_POS) is lee101/openkernels' 8-op E2M1 decode table (Apache-2.0), as rewrite/bfs5_host.py.

X1_EXTS = {}
X1_CPP = r'''
#include <torch/extension.h>
int64_t x1_run(int64_t w, int64_t gsA, int64_t gsB, int64_t pw, int64_t x, int64_t ids, int64_t tw, int64_t ls,
               int64_t out, int64_t y, int64_t cnt, int64_t M, int64_t grid, int64_t pdl, int64_t stream, int64_t nw,
               double eps);
std::vector<int64_t> x1_info();
int64_t x1_set_prof(int64_t ptr);
'''
X1_CFG = {1: ("-DX1_NTOK=1", "-DX1_NS=4"), 8: ("-DX1_NTOK=8", "-DX1_NS=5")}
X1_NCW, X1_CPS = 16, 32


def _x1_pos():
    """(register R, half up, nibble bit b) -> stored bit of the 32-bit word (DQ8: r0 = q & M, r1 = rotl 10, r2 = rotl 13,
    r3 = ((q & 0x001B001B) * 0x1084) & M, M = 0x81C081C0; nibble bits m, e0, e1, s -> bf16 bits 6, 7, 8, 15)"""
    pos = {}
    for R in range(4):
        for up in range(2):
            for b, o in {0: 6, 1: 7, 2: 8, 3: 15}.items():
                o += 16 * up
                d = (0, 22, 19, (30, 25, 25, 20)[b])[R]
                pos[(R, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_X1_POS = _x1_pos()


def _x1_words(nib):
    """nib int64 [..., 2 (row g / g+8), 4 v] -> int32 words [...]: R0 = (g, v0 v1), R1 = (g+8, v0 v1), R2 = (g, v2 v3),
    R3 = (g+8, v2 v3)"""
    w = torch.zeros(nib.shape[:-2], dtype=torch.int64, device=nib.device)
    for R, (h, v0) in enumerate(((0, 0), (1, 0), (0, 2), (1, 2))):
        for up in range(2):
            code = nib[..., h, v0 + up]
            for b in range(4):
                w |= ((code >> b) & 1) << _X1_POS[(R, up, b)]
    return torch.where(w >= 2**31, w - 2**32, w).to(torch.int32)


def _x1_nibbles(packed):
    p = packed.to(torch.int64)
    return torch.stack((p & 0xF, p >> 4), -1).reshape(packed.shape[0], -1)


def _x1_s5_words(SA, b0):
    """(S5A) SA [g, 8 stages, ncw, 32 lanes, 2 chunks, 2 rows] e4m3 codes -> (words int32 [g, 2 halves, ncw, 3, 32], ok):
    per lane and half, 8 chunk pairs j = (stage % 4) * 2 + c at word j // 3, slot j % 3 (bits 5 s / 16 + 5 s) and the
    base - b0 at word 2, slot 2; every code - base and base - b0 must fit 5 bits"""
    g, ns, ncw = SA.shape[:3]
    P = SA.view(g, 2, 4, ncw, 32, 2, 2).permute(0, 1, 3, 4, 2, 5, 6).reshape(g, 2, ncw, 32, 8, 2)
    base = P.amin((-1, -2))
    ok = bool(((P.amax((-1, -2)) - base) <= 31).all()) and bool(((base - b0) <= 31).all()) and bool((base >= b0).all())
    off = (P - base[..., None, None]).clamp(0, 31)
    bo = (base - b0).clamp(0, 31)
    slots = torch.cat([off, torch.stack([bo, bo], -1)[..., None, :]], -2)  # [g, 2, ncw, 32, 9, 2]
    w = torch.zeros((g, 2, ncw, 32, 3), dtype=torch.int64, device=SA.device)
    for k in range(3):
        for sl in range(3):
            w[..., k] |= (slots[..., 3 * k + sl, 0] << (5 * sl)) | (slots[..., 3 * k + sl, 1] << (16 + 5 * sl))
    return w.to(torch.int32).permute(0, 1, 2, 4, 3).contiguous(), ok


def x1_pack_expert(w13, s13, w2, s2, ncw=X1_NCW, cps=X1_CPS, s5b0=None):
    """one expert -> uint8 [128 items x item bytes]: per item NSA gate/up stages then NSB down stages, each stage
    [cps chunks x 512 B codes][ncw warps x 64 cpw B scales]"""
    cpw = cps // ncw
    nsa, nsb = 256 // cps, 128 // cps
    dev = w13.device
    n13 = _x1_nibbles(w13)              # [8192, 4096]
    sc13 = s13.contiguous().view(torch.uint8).to(torch.int64)  # [8192, 256]
    n2 = _x1_nibbles(w2)                # [4096, 4096]
    sc2 = s2.contiguous().view(torch.uint8).to(torch.int64)    # [4096, 256]
    # ---- gate/up: item g rows = gate 32g..32g+31 (tiles 0, 1), up 4096 + 32g.. (tiles 2, 3)
    gi = torch.arange(128, device=dev)
    r32 = torch.arange(32, device=dev)
    rows = torch.cat([(32 * gi[:, None] + r32[None, :]), 4096 + 32 * gi[:, None] + r32[None, :]], 1)  # [128, 64]
    A = n13[rows.reshape(-1)].view(128, 4, 2, 8, 64, 4, 4, 4)  # [g, mt, h, g8, kc, t, st, v]
    A = A.permute(0, 1, 4, 3, 5, 6, 2, 7)                      # [g, mt, kc, g8, t, st, h, v]
    WA = _x1_words(A)                                           # [g, mt, kc, g8, t, st] -> lane = g8 * 4 + t
    SA = sc13[rows.reshape(-1)].view(128, 4, 2, 8, 64, 4)       # [g, mt, h, g8, kc, t]
    SA = SA.permute(0, 1, 4, 3, 5, 2)                           # [g, mt, kc, g8, t, h]
    # stage sa = mt * 2 + kh (tile mt, K half kh), warp w, chunk c: kc = kh * cps + w * cpw + c
    assert cps == 32 and nsa == 8
    WA = WA.reshape(128, 4, 2, ncw, cpw, 32, 4).reshape(128, nsa, ncw, cpw, 32, 4)  # [g, (mt, kh), w, c, lane, st]
    SA = SA.reshape(128, 4, 2, ncw, cpw, 32, 2).permute(0, 1, 2, 3, 5, 4, 6)       # [g, mt, kh, w, lane, c, h]
    SA = SA.reshape(128, nsa, ncw, 32, cpw, 2)
    stA_codes = WA.contiguous().view(torch.uint8).view(128, nsa, cps * 512)
    stA_sc = SA.to(torch.uint8).contiguous().view(128, nsa, ncw * 64 * cpw)
    # ---- down: item g = w2[:, 32g..32g+32]; chunk idx = rows 32 idx..+32 (2 tiles x 2 steps); lane k = 8t + 4st + v
    B = n2.view(128, 2, 2, 8, 128, 4, 2, 4)          # rows [idx, m2, h, g8], k [g, t, st, v]
    B = B.permute(4, 0, 3, 5, 1, 6, 2, 7)            # [g, idx, g8, t, m2, st, h, v]
    WB = _x1_words(B)                                 # [g, idx, g8, t, m2, st]
    WB = WB.reshape(128, nsb, ncw, cpw, 32, 4)        # idx = sb * cps + w * cpw + c; words (m2, st)
    SB = sc2.view(128, 2, 2, 8, 128, 2)               # rows [idx, m2, h, g8], blocks [g, tb]
    SB = SB.permute(4, 0, 3, 5, 1, 2)                 # [g, idx, g8, tb, m2, h]
    SB = SB.reshape(128, nsb, ncw, cpw, 8, 2, 4).permute(0, 1, 2, 4, 5, 3, 6)  # [g, sb, w, g8, tb, c, 4]
    stB_codes = WB.contiguous().view(torch.uint8).view(128, nsb, cps * 512)
    stB_sc = SB.to(torch.uint8).contiguous().view(128, nsb, ncw * 64 * cpw)
    stB = torch.cat([stB_codes, stB_sc], 2)
    if s5b0 is not None:  # (S5A) stages 0 / 4: codes + the half's 5-bit scale words; other gate/up stages: codes only
        wds, ok = _x1_s5_words(SA, s5b0)
        if not ok:
            return None
        wb = wds.contiguous().view(torch.uint8).view(128, 2, -1)
        parts = []
        for st in range(nsa):
            parts.append(stA_codes[:, st])
            if st % 4 == 0:
                parts.append(wb[:, st // 4])
        return torch.cat(parts + [stB.reshape(128, -1)], 1).contiguous().view(-1)
    stA = torch.cat([stA_codes, stA_sc], 2)
    return torch.cat([stA, stB], 1).contiguous().view(-1)


def x1_prepare(weights, n_local=32, ncw=X1_NCW, cps=X1_CPS, s5a=False):
    """weights: w13 [32, 8192, 2048] u8, w13_sf [32, 8192, 256] e4m3, w13_gs [32], w2 [32, 4096, 2048], w2_sf, w2_gs,
    post_expert_norm [4096] bf16 -> state (None if a scale byte is outside the PRMT decode's range 0x08..0x7E)"""
    for k in ("w13_sf", "w2_sf"):
        b = weights[k][:n_local].contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return None
    dev = weights["w13"].device
    item = (256 // cps + 128 // cps) * cps * 576
    b0 = None
    if s5a:  # (S5A) the smallest gate/up scale code; 5-bit gate/up scales: 2 KB less per stage, 6 KB more in 2 stages
        b0 = int(weights["w13_sf"][:n_local].contiguous().view(torch.uint8).min())
        item = item - 8 * 2048 + 2 * ncw * 3 * 32 * 4
    w = torch.empty(n_local * 128 * item, dtype=torch.uint8, device=dev)
    for e in range(n_local):
        pe = x1_pack_expert(weights["w13"][e], weights["w13_sf"][e], weights["w2"][e], weights["w2_sf"][e], ncw, cps, b0)
        if pe is None:
            return None
        w[e * 128 * item:(e + 1) * 128 * item] = pe
    return {"w": w, "gsA": (weights["w13_gs"][:n_local].float() * 2.0**62).contiguous(),
            "gsB": (weights["w2_gs"][:n_local].float() * 2.0**62).contiguous(),
            "pw": weights["post_expert_norm"].to(torch.bfloat16).contiguous(),
            "y": torch.zeros(88 * 4096, dtype=torch.float32, device=dev),  # 64 routes + EPIWARM dummy rows
            # + (x2, X2_DB) the second T=1 buffer (rows 80..87)
            "cnt": torch.zeros(64, dtype=torch.int32, device=dev),
            "grid": torch.cuda.get_device_properties(dev).multi_processor_count, "ncw": ncw, "cps": cps,
            "defs": (("-DX1_S5A=1", f"-DX1_S5B0={b0}") if s5a else ())}


def x1_ext(ntok, extra=()):
    key = (ntok, tuple(extra))
    if key not in X1_EXTS:
        from torch.utils.cpp_extension import load_inline
        import hashlib
        keys = {d.split("=")[0] for d in extra}
        defs = tuple(d for d in X1_CFG[ntok] if d.split("=")[0] not in keys) + tuple(extra)
        tag = hashlib.md5(("|".join(defs) + _X1_CU).encode()).hexdigest()[:10]
        X1_EXTS[key] = load_inline(name=f"x2_moe_{tag}", cpp_sources=X1_CPP, cuda_sources=_X1_CU,
                                   functions=["x1_run", "x1_info", "x1_set_prof"],
                                   extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a",
                                                      "-lineinfo", *defs], verbose=False)
    return X1_EXTS[key]


def x1_run(xn, ids, tw, ls, st, ext=None, pdl=0, out=None, nw=None, eps=0.0):
    """xn [M, 4096] bf16, ids int32 [M, 8] (global ids), tw fp32 [M, 8], ls int32 [1] -> out [M, 4096] bf16;
    (x2) nw FP32 [4096] (1 + pre-expert norm weight), M = 1: xn is the raw row, the kernel normalizes it"""
    M = xn.shape[0]
    if out is None:
        out = torch.empty((M, 4096), dtype=torch.bfloat16, device=xn.device)
    ext = ext if ext is not None else x1_ext(1 if M == 1 else 8)
    rc = ext.x1_run(st["w"].data_ptr(), st["gsA"].data_ptr(), st["gsB"].data_ptr(), st["pw"].data_ptr(),
                    xn.data_ptr(), ids.data_ptr(), tw.data_ptr(), ls.data_ptr(), out.data_ptr(), st["y"].data_ptr(),
                    st["cnt"].data_ptr(), M, st["grid"], pdl, torch.cuda.current_stream().cuda_stream,
                    nw.data_ptr() if nw is not None else 0, float(eps))
    assert rc == 0, f"x1_run rc={rc}"
    return out


# ---------------------------------------------------------------------------------------------- lk / mb (team AkshitPareek)
# (mb, 2026-10-31) = the lk2 block + OKC_KPERM builds (KPERM3 after alygg77/okc-muse-spark-kernels, Apache-2.0: the WGS
# copies re-packed with K permuted inside every 256-K stage, lossless; _lk_kp below) + x2 at 1 token (bucket t1) + the
# OKC_WSH0 skinny builds (helper warp 0, after Madhavan113) as the decode layer runs them.
# A second copy of the MoE kernel, as our decode layer runs it: vjeux's okc::moe_fused (https://github.com/vjeux/okc-2026,
# muse_moe_w4a16.py v216x, Copyright (c) vjeux, Apache License 2.0, http://www.apache.org/licenses/LICENSE-2.0) with
# our patches: local_start read on device, OKC_DQ8 (lee101/openkernels' 8-op E2M1 decode, Apache-2.0,
# https://github.com/lee101/openkernels), OKC_S5 (5-bit block-scale codes, skinny builds), OKC_BF (final pass without
# the grid barrier, after FlashInfer's MonoMoE, Apache-2.0), OKC_HXTAB (17..32-token cost table), OKC_SX* (WGS
# start-up), (lk2) OKC_DK3 (dk's nibble-aligned 6-bit WGS scale layout, decoded by SHF; m23's main build).
# Source _lk_MO_CU = muse_decode_layer/rewrite/m23_moe.cu (= sx_moe.cu + the m1 / dk switches, off unless defined); host =
# rewrite/bfs5_host.py + dk_host.py's dk_wgs_bytes / _dk_is3 (renamed _lk* / lk_*).
# kernel_fn picks, per token-count bucket, a build of this copy (LK_KFN) or the production path above ("prod").
# LK_SWEEP (judge checks only): paired CUDA-graph timing in prepare() of production vs the lk builds on the task's
# routings, production in the first slot and a second production slot as the position-bias control.
import time as _lk_time

LK_BF = ("-DOKC_BF=1",)
LK_HX = ("-DOKC_HXTAB=1",)
LK_SX32 = ("-DOKC_SXWR=1", "-DOKC_SXW0F=1", "-DOKC_SXWARM=1")
LK_SXM = ("-DOKC_SXWR=1", "-DOKC_SXW0F=1")
LK_KP = ("-DOKC_KPERM=1",)
LK_W0 = ("-DOKC_WSH0=1",)
LK_VARS = {  # name -> (decode-layer build, extra defines)
    "tiny": ("tiny", ()), "tiny2": ("tiny2", ()), "mid": ("mid", ()),
    "m32bf": ("main32", LK_BF), "m32bfh": ("main32", LK_BF + LK_HX), "m32bfhs": ("main32", LK_BF + LK_HX + LK_SX32),
    "m32bfs": ("main32", LK_BF + LK_SX32), "mbf": ("main", LK_BF), "mbfs": ("main", LK_BF + LK_SXM),
    "mbfsd": ("main", LK_BF + LK_SXM + ("-DOKC_DK3=2",)),  # (lk2) = the decode layer's m23 main build (s5kbfhsAmtD)
    # (mb) the decode layer's current builds (s5kbfhsAmtD with KPERM on main32 / main, WSH0 on tiny2 / mid)
    "m32bfhsk": ("main32", LK_BF + LK_HX + LK_SX32 + LK_KP), "mbfsdk": ("main", LK_BF + LK_SXM + ("-DOKC_DK3=2",) + LK_KP),
    "m32bfhskg4": ("main32", LK_BF + LK_HX + LK_SX32 + LK_KP + ("-DOKC_GATHB=4",)),
    "tiny2w": ("tiny2", LK_W0), "midw": ("mid", LK_W0),
    "x2": ("x2", ()),  # (mb) our 1-token kernel (x2_moe.cu), M = 1 only
    # (mb, check 2) define re-tunes on the board's (lighter) routings; all 96 regs / 0 spills in okc-cuda
    "x2ns6": ("x2", ("-DX1_NS=6",)), "x2ns3": ("x2", ("-DX1_NS=3",)), "tinyw": ("tiny", LK_W0),
    "m32bfsk": ("main32", LK_BF + LK_SX32 + LK_KP), "m32bfhsknx4": ("main32", LK_BF + LK_HX + LK_SX32 + LK_KP + ("-DOKC_WGSNX=4",)),
    "mbfsdknx4": ("main", LK_BF + LK_SXM + ("-DOKC_DK3=2",) + LK_KP + ("-DOKC_WGSNX=4",)),
    "mbfsdkw": ("main", LK_BF + LK_SXM + ("-DOKC_DK3=2",) + LK_KP + ("-DOKC_SXWARM=1",)),
    "mbfsdkf3": ("main", LK_BF + LK_SXM + ("-DOKC_DK3=2",) + LK_KP + ("-DOKC_WGSDFIN=3",)),
    "mbfsdkg4": ("main", LK_BF + LK_SXM + ("-DOKC_DK3=2",) + LK_KP + ("-DOKC_GATHB=4",)),
    # (ag2) NOFENCE (alygg77, Apache-2.0): no fence.acq_rel.gpu before the WGS split-unit read-back (ag2_moe.cu)
    "m32bfhskn": ("main32", LK_BF + LK_HX + LK_SX32 + LK_KP + ("-DOKC_NOFENCE=1",)),
    "mbfsdkn": ("main", LK_BF + LK_SXM + ("-DOKC_DK3=2",) + LK_KP + ("-DOKC_NOFENCE=1",)),
}
LK_PAIR = {"m32bfhskn": "m32bfhsk", "mbfsdkn": "mbfsdk"}  # (ag2) variant -> reference: paired per-rep ratio printed
LK_KFN = {"t1": "x2", "t": "prod", "t2": "tiny2w", "m": "midw", "w32": "m32bfhskn", "w": "mbfsdkn"}  # bucket -> LK_VARS name or "prod"
LK_SWEEP = False
_LK_NL = 32  # (mb) local experts (the CPU mock sets 1)
LK_SWEEP_VARS = {1: ["tiny", "x2"], 8: ["tiny2", "tiny2w"], 16: ["mid", "midw"], 32: ["m32bfhs", "m32bfhsk"], 128: ["mbfsd", "mbfsdk"], 256: ["mbfsd", "mbfsdk"]}
LK_DEADLINE = 268
LK_SEEDS = 80
LK_REPS = 30
_lk_prepare_prod = prepare
_lk_kernel_fn_prod = kernel_fn


def _lk_bucket(M):
    return "t1" if M == 1 else "t" if M <= 4 else "t2" if M <= 8 else "m" if M <= 16 else "w32" if M <= 32 else "w"


def _lk_pack(weights):
    """the decode layer's s5k packing (DQ8 everywhere, 5-bit scales in the skinny copies, 17..32 on WGSREORD=0)"""
    sub = {k: weights[k] for k in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs")}
    sub["post_expert_norm"] = weights["post_norm_w"]  # (bf16 as given; the kernel forms 1 + w in FP32)
    v = lk_vj_prepare(sub, dq8=True, rot=False, mid_max=16, build=False)
    wgs = "-DOKC_WGS=1" in v["mods"]["main"]
    if wgs:
        v["mods"]["main32"] = v["mods"]["main"] + ("-DOKC_WGSREORD=0",)
    v5, info = lk_s5_pack(v, (weights["w13_sf"][:32], weights["w2_sf"][:32]))
    if v5 is not None:  # skinny builds only: the WGS copies / builds keep the 8-bit scales
        v5["w"] = list(v5["w"][:12]) + list(v["w"][12:14]) + list(v5["w"][14:])
        v5["mods"] = dict(v5["mods"], main=v["mods"]["main"], **({"main32": v["mods"]["main32"]} if wgs else {}))
        v = v5
    v["ls"] = torch.zeros(1, dtype=torch.int32, device=weights["w13"].device)
    v["wgs"] = wgs
    v["dk3defs"] = set()
    return v, info


def _lk_dk3(v, defs):
    """(lk2) the decode layer's m23_finish for the DK3 builds: one copy of the weight list whose WGS copies (w[12] / w[13],
    per stage and warpgroup 8192 code bytes + 1024 scale bytes) carry dk's 6-bit scale layout (w_dk3), read by the builds
    in v["dk3defs"]; the other builds keep v["w"]. A scale code outside 0x40..0x7F: those builds without DK3."""
    d3 = [n for n, d in defs.items() if d is not None and any(_lk_dk_is3(x) for x in d)]
    if not d3:
        return defs, "no DK3 build"
    ws = []
    for i in (12, 13):
        s = v["w"][i].view(-1, 9216)[:, 8192:]
        if bool(((s & 0xC0) != 0x40).any()):
            return dict(defs, **{n: tuple(x for x in defs[n] if not _lk_dk_is3(x)) for n in d3}), "dk3 off (codes)"
        w = v["w"][i].clone()
        w.view(-1, 9216)[:, 8192:] = lk_dk_wgs_bytes(s.reshape(-1, 256, 4)).view(-1, 1024)
        ws.append(w)
    v["w_dk3"] = list(v["w"][:12]) + ws + list(v["w"][14:])
    v["dk3defs"] = {defs[n] for n in d3}
    return defs, "dk3 copy (" + ", ".join(d3) + ")"


def _lk_kp(v, defs, weights):
    """(mb) KPERM: the K-permuted 8-bit WGS copies (ag_kp_host's _ag_kp_wgs_copy, gate/up rows reordered by the
    permutation) for KPERM builds, and their DK3 re-layout for KPERM + DK3 builds; v["wmap"]: build defines -> weight
    list (DK3 -> w_dk3, KPERM -> w_kp, both -> w_kpd, else v["w"]). Same codes / scales, permuted: lossless."""
    kp = "-DOKC_KPERM=1"
    wm = {}
    on = [d for d in defs.values() if d is not None and kp in d]
    info = "no KPERM build"
    if on:
        dev = weights["w13"].device
        I = weights["w13"].shape[1] // 2
        rb, g = torch.arange(I // 8, device=dev), torch.arange(8, device=dev)
        rowsA = _lk_ag_kperm_rows(torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1))
        rowsB = torch.arange(weights["w2"].shape[1], device=dev)
        need_w = any(not any(_lk_dk_is3(x) for x in d) for d in on)
        need_d = any(any(_lk_dk_is3(x) for x in d) for d in on)
        kw, kd = [], []
        for i, (key, rows) in enumerate((("w13", rowsA), ("w2", rowsB))):
            w = torch.cat([_lk_ag_kp_wgs_copy(weights[key][e], weights[key + "_sf"][e], rows, _lk_MO_POS8) for e in range(_LK_NL)])
            assert w.numel() == v["w"][12 + i].numel()
            if need_d:
                wd = w.clone() if need_w else w
                s = wd.view(-1, 9216)[:, 8192:]
                wd.view(-1, 9216)[:, 8192:] = lk_dk_wgs_bytes(s.reshape(-1, 256, 4)).view(-1, 1024)
                kd.append(wd)
            if need_w:
                kw.append(w)
            del w
        if need_w:
            v["w_kp"] = list(v["w"][:12]) + kw + list(v["w"][14:])
        if need_d:
            v["w_kpd"] = list(v["w"][:12]) + kd + list(v["w"][14:])
        info = "kperm copies" + (" 8-bit" if need_w else "") + (" dk3" if need_d else "")
    for d in defs.values():
        if d is None or d[0] == "x2":
            continue
        k3, kk = any(_lk_dk_is3(x) for x in d), kp in d
        if k3 or kk:
            wm[d] = v["w_kpd"] if (k3 and kk) else v["w_kp"] if kk else v["w_dk3"]
    v["wmap"] = wm
    return info


def _lk_x2(weights):
    """(mb) our 1-token kernel's weights (x2_host.x1_prepare, S5A 5-bit gate/up scales); None if a scale byte is outside
    its decode range (bucket t1 then runs TINY / production)"""
    try:
        sub = {k: weights[k] for k in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs")}
        sub["post_expert_norm"] = weights["post_norm_w"]
        st = x1_prepare(sub, s5a=True)
        if st is not None:
            st["defs"] = ("-DX1_EARLY=1",) + tuple(st["defs"])
        return st
    except Exception as exc:
        print(f"mb: x2 prepare failed: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
        if "CUDA" in str(exc) or "Accelerator" in type(exc).__name__:
            raise
        return None


def _lk_ext(d):
    return x1_ext(1, d[1:]) if d[0] == "x2" else _lk_vj_ext(d)


def _lk_defs(v, name):
    base, extra = LK_VARS[name]
    if base == "x2":
        return ("x2",) + tuple(v["x2"]["defs"]) + tuple(extra) if v.get("x2") is not None else None
    if base.startswith("main") and not v["wgs"]:
        return None  # (no PRMT scale decode: the WGS builds are off, production runs these buckets)
    return tuple(v["mods"][base]) + tuple(extra)


def _lk_call(data, st, defs):
    x = data["hidden_states"].contiguous()
    if defs[0] == "x2":  # (mb) our 1-token kernel
        return x1_run(x, data["topk_ids"].to(torch.int32).contiguous(), data["topk_weights"].to(torch.float32).contiguous(),
                      st["ls"], st["x2"], ext=x1_ext(1, defs[1:]), pdl=0)
    M = x.shape[0]
    ids = data["topk_ids"].to(torch.int32).contiguous()
    if ids.data_ptr() & 15:  # the WGS routing loads topk_ids 16 B at a time
        ids = ids.clone()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
    ext = _lk_vj_ext(defs)
    w = st["wmap"].get(defs, st["w"])  # (lk2 / mb) DK3 / KPERM builds read their own WGS copies
    for m0 in range(0, M, _lk_VJ_MMAX):
        m1 = min(M, m0 + _lk_VJ_MMAX)
        ext.okc_run(w, st["scratch"], x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1], st["ls"], 32, st["grid"])
    return out


def kernel_fn(data, state):
    lk = state.get("lk")
    if lk is not None:
        b = _lk_bucket(data["hidden_states"].shape[0])
        d = lk["kfn"].get(b) if b != "t1" or "t1" in lk["kfn"] else lk["kfn"].get("t")
        if d is not None:
            cfg = data["config"]
            assert cfg["local_start"] == 0 and cfg["local_count"] == 32
            return _lk_call(data, lk, d)
    return _lk_kernel_fn_prod(data, state)


def prepare(weights):
    import concurrent.futures
    import threading
    t0 = _lk_time.time()
    lk, info = _lk_pack(weights)
    names = [n for n in dict.fromkeys(LK_KFN.values()) if n != "prod"]
    if LK_SWEEP:
        names += [n for v in LK_SWEEP_VARS.values() for n in v if n not in names]
    lk["x2"] = _lk_x2(weights) if "x2" in names else None
    defs = {n: _lk_defs(lk, n) for n in names}
    defs = {n: d for n, d in defs.items() if d is not None}
    defs, dinfo = _lk_dk3(lk, defs)
    dinfo += "; " + _lk_kp(lk, defs, weights)
    mods = list(dict.fromkeys(defs.values()))
    print(f"lk: packed at {_lk_time.time() - t0:.0f}s (s5 {info}; {dinfo}), {len(mods)} builds", flush=True)
    err = []

    def _build():
        try:
            with concurrent.futures.ThreadPoolExecutor(max(1, len(mods))) as ex:
                list(ex.map(_lk_ext, mods))
        except Exception as exc:
            err.append(exc)
    th = threading.Thread(target=_build)
    th.start()
    kfn = {b: defs.get(n) for b, n in LK_KFN.items() if n != "prod"}
    need_prod = LK_SWEEP or any(kfn.get(b) is None for b in ("t1", "t", "t2", "m", "w32", "w"))
    state = _lk_prepare_prod(weights) if need_prod else {}
    th.join()
    for d in mods:
        _lk_ext(d)  # (raises here if a build failed)
    lk["kfn"] = kfn
    state["lk"] = lk
    torch.cuda.synchronize()
    print(f"lk: prepare done at {_lk_time.time() - t0:.0f}s, kernel_fn " +
          " ".join(f"{b}={LK_KFN[b] if kfn.get(b) is not None else 'prod'}" for b in ("t1", "t", "t2", "m", "w32", "w")),
          flush=True)
    if LK_SWEEP:
        try:
            _lk_sweep(state, t0, defs)
        except Exception as exc:
            print(f"lk sweep failed: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
            if "CUDA" in str(exc) or "Accelerator" in type(exc).__name__:
                raise
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return state


def _lk_gen(bs, seed, dev):
    """the task's generate_input (dist normal, busiest-GPU relabel), written here"""
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((bs, 4096), generator=gen, device=dev).to(torch.bfloat16)
    scores = torch.rand((bs, 256), generator=gen, device=dev)
    z = torch.randn((256,), generator=gen, device=dev)
    u = torch.rand((256,), generator=gen, device=dev).clamp(min=1e-12)
    scores = scores + 0.03 * z / (-u.log()).sqrt()
    routed = scores.topk(8, dim=-1)
    ids = routed.indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=8)
    ids = (ids - 32 * pairs.argmax()) % 256
    return {"hidden_states": x, "topk_ids": ids.to(torch.int32),
            "topk_weights": (routed.values / routed.values.sum(-1, keepdim=True)).float(),
            "config": {"bs": bs, "d_hidden": 4096, "d_expert": 4096, "n_experts": 256, "local_start": 0,
                       "local_count": 32, "top_k": 8, "sharding": "ep8"}}


def _lk_sweep(state, t0, defs):
    import math
    dev = state["lk"]["ls"].device
    lk = state["lk"]
    flush = torch.empty(64 * 2**20, dtype=torch.float32, device=dev).fill_(1.0)
    acc, us, errs = {}, {}, {}
    done = False
    for seed in range(LK_SEEDS):
        for bs in sorted(LK_SWEEP_VARS):
            if _lk_time.time() - t0 > LK_DEADLINE:
                print(f"lk sweep: out of time at seed {seed}", flush=True)
                done = True
                break
            data = _lk_gen(bs, 7700 + 31 * seed + bs, dev)
            ids = data["topk_ids"].long()
            loc = ids[ids < 32]
            cnt = torch.bincount(loc, minlength=32).sort(descending=True).values
            rinfo = f"r{int(cnt.sum())}/e{int((cnt > 0).sum())}/{int(cnt[0])}"
            names = ["prod", "prodB"] + [n for n in LK_SWEEP_VARS[bs] if n in defs]
            fns = [(lambda dd=data: _lk_kernel_fn_prod(dd, state)) if n.startswith("prod") else
                   (lambda dd=data, d=defs[n]: _lk_call(dd, lk, d)) for n in names]
            outs = []
            for f in fns:
                f()
                outs.append(f())  # (twice: counters / flags must reset between calls)
            torch.cuda.synchronize()
            ref = outs[0].float()
            rn = float(ref.norm())
            for n, o in zip(names, outs):
                e = float((o.float() - ref).norm()) / max(rn, 1e-30)
                errs.setdefault((bs, n), []).append(e)
            graphs, gouts = [], []
            for f in fns:
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    f()
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    o = f()
                graphs.append(g)
                gouts.append(o)
            n = len(graphs)
            tm = [[] for _ in range(n)]
            for r in range(LK_REPS):
                order = [0] + [1 + (r + k) % (n - 1) for k in range(n - 1)]  # production first, the rest rotated
                ev = []
                for i in order:
                    flush.sum()
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record()
                    graphs[i].replay()
                    b.record()
                    ev.append((i, a, b))
                torch.cuda.synchronize()
                for i, a, b in ev:
                    tm[i].append(a.elapsed_time(b) * 1000.0)
            g0 = gouts[0].float()
            for k in range(1, n):
                e = float((gouts[k].float() - g0).norm()) / max(float(g0.norm()), 1e-30)
                errs.setdefault((bs, names[k]), []).append(e)
            med = [sorted(t)[len(t) // 2] for t in tm]
            row = [f"prod={med[0]:.1f}us"]
            for k in range(n):
                us.setdefault((bs, names[k]), []).append(med[k])
                if k:
                    rr = sorted(a / b for a, b in zip(tm[k], tm[0]))[len(tm[0]) // 2]
                    acc.setdefault((bs, names[k]), []).append(math.log(rr))
                    row.append(f"{names[k]}={rr:.4f}")
                    if names[k] in LK_PAIR and LK_PAIR[names[k]] in names:  # (ag2) direct pair vs its reference
                        k0 = names.index(LK_PAIR[names[k]])
                        rp = sorted(a / c for a, c in zip(tm[k], tm[k0]))[len(tm[k0]) // 2]
                        acc.setdefault((bs, names[k] + "/" + names[k0]), []).append(math.log(rp))
            if seed < 2:
                print(f"lk bs{bs} s{seed} {rinfo}: " + " ".join(row), flush=True)
            del graphs, gouts, outs, fns
            torch.cuda.empty_cache()
        if done:
            break
    print(f"lk sweep: done at {_lk_time.time() - t0:.0f}s", flush=True)
    for bs in sorted(LK_SWEEP_VARS):
        if (bs, "prodB") not in acc:
            continue
        b = acc[(bs, "prodB")]
        mb = sum(b) / len(b)
        parts = [f"prod {sorted(us[(bs, 'prod')])[len(us[(bs, 'prod')]) // 2]:.1f}us"]
        for (bb, nm), v in acc.items():
            if bb != bs:
                continue
            if "/" in nm:  # (ag2)
                parts.append(f"PAIR {nm}={math.exp(sum(v) / len(v)):.4f}[{sum(z < 0 for z in v)}/{len(v)}]")
                continue
            m = sum(v) / len(v)
            emax = max(errs.get((bs, nm), [0.0]))
            parts.append(f"{nm}={math.exp(m):.4f}[{sum(z < 0 for z in v)}/{len(v)}]" +
                         ("" if nm == "prodB" else f"/B={math.exp(m - mb):.4f}") + (f" ERR{emax:.1e}" if emax > 1e-2 else ""))
        print(f"lk summary bs={bs} (time / prod, geomean [faster/n]; /B = vs the prodB control): " + " ".join(parts), flush=True)
    print("lk errs (max rel L2 vs prod): " + " ".join(f"{bs}:{nm}={max(v):.1e}" for (bs, nm), v in sorted(errs.items())
                                                      if nm != "prod"), flush=True)


# (cbd) agent m1x's row-split 1-token MoE: muse_decode_layer/rewrite/m1x_rs.cu (team AkshitPareek)
_M1X_RS_CU = r'''// m1x_rs.cu (team AkshitPareek, agent m1x; rewrite/NOTES_m1x.md): NVFP4 routed experts for ONE token, row-split down
// projection. Derived from x2_moe.cu (agents x1 / x2: the gate/up stage loop, ring, routing and prologue are theirs).
//  - phase A items = (local expert, 32 inter rows): gate/up rows 64 x 4096, 8 stages of 16 KB codes + 5-bit scale words
//    (S5A), dealt strided (virtual item vi -> CTA vi mod G, position vi / G); each item's 32 inter values are published
//    as generation-tagged 64-bit words (tag << 32 | bf16 pair): no fences, no counters;
//  - phase B: CTA b < 128 owns output rows 32 b .. 32 b + 31 of every local expert's down projection, w2[rows, 0:4096]
//    packed exactly like a gate/up tile pair (4 stages, S5 words in the first); a gather warp polls the tagged inter
//    words into shared memory (two 64-item halves per expert, an mbarrier each); each expert's unit is scheduled one A
//    position after the position holding its last item, so the waits are short;
//  - y stays in the row owner: per expert (1 + w) * y and its partial sum of squares, published as a tagged word; the
//    row owners poll the 128 partials (fixed-order sum: deterministic), scale and write their 32 output rows.
// No red.add, no arrival counter, no last-CTA epilogue, no scratch to zero. One counter (atomicAdd at start, its
// result / G = the launch's generation) makes the tags unique per launch.
// The 8-op E2M1 decode (DQ8) bit layout follows lee101/openkernels (Apache-2.0, https://github.com/lee101/openkernels);
// the PRMT e4m3 scale decode and the e2m1 * 2^-126 BF16 trick follow vjeux/okc-2026 (Apache-2.0,
// https://github.com/vjeux/okc-2026). Everything else is team AkshitPareek's.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#ifndef X1_NS
#define X1_NS 4  // ring slots
#endif
#ifndef X1_S5B0
#define X1_S5B0 0  // the smallest scale code (gate/up and down)
#endif
#ifndef X1_BOUND
#define X1_BOUND (1 << 22)  // spin bound on every wait (then trap)
#endif
#ifndef X1_EARLY
#define X1_EARLY 0  // 1: weight copies issued before griddepcontrol.wait (topk ids complete at launch)
#endif
#ifndef X1_L2EF
#define X1_L2EF 1
#endif
#ifndef X1_PROF
#define X1_PROF 0
#endif
#ifndef M1X_FPA
#define M1X_FPA 3  // ring-slot release ordering. ptxas hoists the empty-barrier arrive above the MMAs that consume the
                   // slot's last LDS (x2's SASS too), so a delayed LDS can read the next bulk copy (measured: whole 16-row
                   // tiles wrong under heavy concurrent global loads). 1 = fence.proxy.async in every lane (~0.5 us),
                   // 2 = in lane 0, 3 = lane 0's arrive address depends on its last MMA result through an opaque zero
                   // (the warp-wide MMA has read every lane's fragments), 0 = none (x2's)
#endif
#ifndef M1X_SLEEP
#define M1X_SLEEP 200  // ns between polls of not-yet-published tagged words (per lane)
#endif
#ifndef X1_NOCOMP
#define X1_NOCOMP 0
#endif
#ifndef M1X_TIB
#define M1X_TIB 0  // 1: no gather warp: the producer bulk-copies a unit's 16 KB of tagged inter words into a double-buffered
                   // staging area before its weight stages; consumers check the tags of the words they read (stale words,
                   // rare, are re-polled from global by that lane)
#endif
#ifndef M1X_GEARLY
#define M1X_GEARLY 0  // the gather starts this many A positions earlier
#endif
#ifndef M1X_TRIG0
#define M1X_TRIG0 0  // 1: launch_dependents at the kernel start (as x2's QF 3 in the layer), else after the CTA's walk
#endif
#ifndef M1X_CNT
#define M1X_CNT 0  // 1: per (expert, half) publish counters (red.release after an item's words; they only grow, 64 per
                   // launch): the gather polls one word, then loads the half once
#endif
#ifndef M1X_GL
#define M1X_GL 0  // 1: per-lane gather (each lane polls its own two items whole)
#endif
#ifndef M1X_GW
#define M1X_GW 0  // 1: the gather fetches a unit's whole 16 KB in one round (both halves ready together)
#endif
#ifndef M1X_DYN
#define M1X_DYN 0  // 1: B units (expert, row block) from a per-launch ticket counter in readiness order (any CTA); each
                   // unit publishes its 32 scaled rows, row block r's writer (CTA r) combines them
#endif

namespace m1x {
constexpr int NCW = 16, CPS = 32, NS = X1_NS, CPW = 2;
constexpr int NSA = 8;                   // gate/up stages per item
constexpr int STA_B = CPS * 512;         // codes of one stage (16 KB)
constexpr int S5W_B = NCW * 3 * 32 * 4;  // 5-bit scale words of one 4-stage group (6 KB)
__host__ __device__ constexpr int st_off(int st) { return st * STA_B + (st > 0) * S5W_B + (st > 4) * S5W_B; }
__host__ __device__ constexpr int st_size(int st) { return STA_B + ((st == 0 || st == 4) ? S5W_B : 0); }
constexpr int ITEM_A = st_off(NSA);      // 143360
constexpr int BLK_B = st_off(4);         // 71680: one row block (stages 0..3 of the gate/up format)
constexpr long long EXP_B = 128LL * (ITEM_A + BLK_B);
constexpr int SLOT_B = STA_B + S5W_B;    // 22528
constexpr int H = 4096;
constexpr int XP = H + 8;
constexpr int NRB = 128;                 // row owners (32 rows each)
constexpr int NTH = (NCW + 2) * 32;      // consumers, producer warp, gather warp
constexpr int NC = NCW * 32;
constexpr int MAXE = 8;                  // local experts of one token
constexpr int IBP = H + 8;               // gathered inter row pitch (bf16)

struct Meta {
  unsigned long long full[NS], empty[NS], ready[MAXE][2], ibf[2], ibe[2];
  int emask, gen, flag, pos;
  int exps[32];
  float gsa[32], gsb[32];
  float etw[MAXE];       // routing weight of each local expert's route (sorted expert order)
  float ss[MAXE];
  uint4 zero[2];
  int ops[16];           // (DYN) the producer's op sequence: A item vi, 1024 + B ticket, -1 = stop
};
constexpr int OFF_X = NS * SLOT_B;
constexpr int OFF_IBG = OFF_X + ((XP * 2 + 127) / 128) * 128;
constexpr int OFF_P = OFF_IBG + (M1X_TIB ? 2 * 16384 : MAXE * IBP * 2);
constexpr int PSZ = NCW * 4 * 16;        // floats per P buffer: [warp][tile][16 rows]
constexpr int OFF_Y = OFF_P + 2 * PSZ * 4;
constexpr int OFF_PW = OFF_Y + MAXE * 32 * 4;  // (DYN) 1 + post_expert_norm, fp32 [4096]
constexpr int OFF_META = OFF_PW + (M1X_DYN ? H * 4 : 0);
constexpr int SMEM = OFF_META + ((int)sizeof(Meta) + 127) / 128 * 128;
static_assert(SMEM <= 232448, "smem");

struct Params {
  const uint8_t* w;
  const float* gsA;
  const float* gsB;
  const __nv_bfloat16* pw;
  const __nv_bfloat16* x;
  const int* ids;
  const float* tw;
  const int* ls;
  __nv_bfloat16* out;
  unsigned long long* inter;  // [32 experts][128 items][16] tagged words
  unsigned long long* ssg;    // [32 experts][128 row owners] tagged words
  unsigned int* gctr;         // launch counter (grows by G per launch)
  const float* nw;            // fused pre-expert norm (as x2), nullptr = x already normalized
  float eps;
  int* tick;                  // (DYN) [2] ticket counters (launch parity; the other one is reset by CTA 0)
  unsigned long long* av;     // (DYN) [32 experts][128 row blocks][32] tagged scaled rows
  unsigned int* icnt;         // (CNT) [32 experts][2 halves] published-item counters
};

#if X1_PROF
__device__ unsigned long long* x1_prof_buf;
__device__ __forceinline__ void stamp(int k) {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  x1_prof_buf[blockIdx.x * 16 + k] = t;
}
__device__ __forceinline__ void stamp_v(int k, unsigned long long v) { x1_prof_buf[blockIdx.x * 16 + k] = v; }
#define STAMP(k, cond) do { if (cond) stamp(k); } while (0)
#else
#define STAMP(k, cond) do { } while (0)
#endif
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(unsigned long long* b, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(b)), "r"(n));
}
__device__ __forceinline__ void mbar_wait(unsigned long long* b, uint32_t par) {
  uint32_t ok = 0;
  int n = 0;
  while (true) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(b)), "r"(par) : "memory");
    if (ok) return;
    if (++n > X1_BOUND) __trap();
  }
}
__device__ __forceinline__ void mbar_arrive(unsigned long long* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_expect(unsigned long long* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, unsigned long long* b, uint64_t pol) {
#if X1_L2EF
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)), "l"(pol) : "memory");
#else
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(b)) : "memory");
#endif
}
__device__ __forceinline__ void bar_c() { asm volatile("bar.sync 1, %0;\n" ::"n"(NC) : "memory"); }
__device__ __forceinline__ uint4 lds128(const void* p) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(smem_u32(p)));
  return v;
}
__device__ __forceinline__ unsigned long long ld_relaxed(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_relaxed(unsigned long long* p, unsigned long long v) {
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;\n" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ void dq8(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_l(q, q, 10) & M;
  r2 = __funnelshift_l(q, q, 13) & M;
  r3 = ((q & 0x001B001Bu) * 0x1084u) & M;
}
__device__ __forceinline__ uint32_t bm_lo(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bm_hi(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// the CTA's work sequence (producer and consumers walk the same one): A items at positions p (vi = b + p G), each
// expert's B unit right after the A position following the one that holds its last item (or at the end)
template <class FA, class FB>
__device__ __forceinline__ void walk(int b, int G, int E, FA&& fa, FB&& fb) {
  const int NI = 128 * E;
  const int P = b < NI ? (NI - 1 - b) / G + 1 : 0;
#if defined(M1X_NOB) || defined(M1X_NOBC)
  const int NU = 0;  // (debug: phase A only)
#else
  const int NU = b < NRB ? E : 0;
#endif
  int u = 0;
  for (int p = 0; p < P; ++p) {
    fa(b + p * G);
    while (u < NU && (128 * (u + 1) - 1) / G <= p - 1) fb(u++);
  }
  while (u < NU) fb(u++);
}

// one ring stage of 32 chunks (16 rows x 64 k each, warp = chunks 2 w, 2 w + 1): S5A scale code, 4 k16 MMAs per chunk.
// rel(dep) is called once every shared-memory read of the stage is issued (M1X_FPA 5: with dep = the loaded values, so
// the slot is released as soon as the loads have returned, before the MMAs); it returns nothing
template <int SA, class REL>
__device__ __forceinline__ uint32_t stage_mma(const uint8_t* sb, uint32_t (&s5w)[3], uint32_t& s5K, const uint32_t (&xf)[CPW][8],
                                          float (&acc)[2][4], int warp, int lane, REL&& rel) {
  if constexpr (SA == 0 || SA == 4) {
#pragma unroll
    for (int k = 0; k < 3; ++k) s5w[k] = *reinterpret_cast<const uint32_t*>(sb + STA_B + (warp * 3 + k) * 128 + lane * 4);
    s5K = ((s5w[2] & 0x7C007C00u) >> 6) + (0x5C005C00u + (uint32_t)X1_S5B0 * 0x00100010u);
  }
  uint4 qs[CPW];
  uint32_t dep = 0u;
#pragma unroll
  for (int c = 0; c < CPW; ++c) {
    qs[c] = lds128(sb + (warp * CPW + c) * 512 + lane * 16);
    dep |= qs[c].x;
  }
  dep |= s5w[0] | s5w[1] | s5w[2];
  rel(dep);
#pragma unroll
  for (int c = 0; c < CPW; ++c) {
    const uint4 q = qs[c];
    constexpr int jb = (SA & 3) * CPW;
    const int j = jb + c;
    const uint32_t wd = s5w[j / 3];
    const uint32_t sg = (j % 3 == 0) ? (wd & 0x001F001Fu) * 16u + s5K
                      : (j % 3 == 1) ? ((wd & 0x03E003E0u) >> 1) + s5K : ((wd & 0x7C007C00u) >> 6) + s5K;
    const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      uint32_t r0, r1, r2, r3;
      dq8(w[st], r0, r1, r2, r3);
      if (!X1_NOCOMP)
        mma(acc[st & 1], bm_lo(r0, sg), bm_hi(r1, sg), bm_lo(r2, sg), bm_hi(r3, sg), xf[c][2 * st], xf[c][2 * st + 1]);
      else acc[0][0] += __uint_as_float(r0 & r1 & r2 & r3 & sg & xf[c][2 * st]);
    }
  }
  return dep;
}

__global__ void __launch_bounds__(NTH, 1) m1x_rs(const Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* ring = smem;
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + OFF_X);
  __nv_bfloat16* ibg = reinterpret_cast<__nv_bfloat16*>(smem + OFF_IBG);
  float* P = reinterpret_cast<float*>(smem + OFF_P);
  float* Yv = reinterpret_cast<float*>(smem + OFF_Y);
  Meta& S = *reinterpret_cast<Meta*>(smem + OFF_META);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x, b = blockIdx.x;

  STAMP(0, tid == 0);
#if X1_PROF
  if (tid == 0) { uint32_t sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); stamp_v(15, sm); }
#endif
#if M1X_TRIG0
  if (tid == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NS; ++s) { mbar_init(&S.full[s], 1); mbar_init(&S.empty[s], NCW); }
#pragma unroll
    for (int e = 0; e < MAXE; ++e) { mbar_init(&S.ready[e][0], 32); mbar_init(&S.ready[e][1], 32); }
    mbar_init(&S.ibf[0], 1); mbar_init(&S.ibf[1], 1); mbar_init(&S.ibe[0], NCW); mbar_init(&S.ibe[1], NCW);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    S.emask = 0;
    S.pos = 0;
  }
  if (tid < 2) S.zero[tid] = make_uint4(0u, 0u, 0u, 0u);
#if !X1_EARLY
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  // consumer prologue loads, all issued before the stream starts (x1 c4): (1 + w) of this owner's rows, routing, scales,
  // the launch counter (its result / G = this launch's generation; consumed much later)
  const bool fnorm = p.nw != nullptr;
  float4 nwa = make_float4(0.f, 0.f, 0.f, 0.f), nwb = nwa;
  int rid = 0, rls = 0;
  float rtw = 0.f, w1r = 0.f;
  uint4 xv = make_uint4(0u, 0u, 0u, 0u);
  if (warp < NCW) {
    if (warp == 0 && b < NRB) w1r = 1.f + __bfloat162float(p.pw[32 * b + lane]);
    if (fnorm) {
      nwa = __ldg(reinterpret_cast<const float4*>(p.nw) + tid);
      nwb = __ldg(reinterpret_cast<const float4*>(p.nw) + tid + NC);
    }
#if !X1_EARLY
    if (!fnorm) xv = __ldg(reinterpret_cast<const uint4*>(p.x) + tid);
#endif
    if (tid < 8) { rid = __ldg(p.ids + tid); rls = __ldg(p.ls); rtw = __ldg(p.tw + tid); }
    if (tid >= 64 && tid < 96) S.gsa[tid - 64] = __ldg(p.gsA + tid - 64);
    if (tid >= 96 && tid < 128) S.gsb[tid - 96] = __ldg(p.gsB + tid - 96);
    if (tid == 128) {
      S.gen = (int)(atomicAdd(p.gctr, 1u) / (unsigned)G) + 1;  // tag (never 0 = zeroed memory)
#if M1X_DYN
      if (b == 0) p.tick[(S.gen + 1) & 1] = 0;  // the next launch's counter (this launch uses tick[gen & 1])
#endif
#if M1X_CNT
      if (b == 0) {
        unsigned* nc = p.icnt + ((S.gen + 1) & 1) * 64;  // the next launch's counters
        for (int i = 0; i < 64; ++i) nc[i] = 0u;
      }
#endif
    }
#if M1X_DYN
    {
      const uint4 pv = __ldg(reinterpret_cast<const uint4*>(p.pw) + tid);
      const __nv_bfloat16* pb_ = reinterpret_cast<const __nv_bfloat16*>(&pv);
      float* pws = reinterpret_cast<float*>(smem + OFF_PW);
#pragma unroll
      for (int i = 0; i < 8; ++i) pws[8 * tid + i] = 1.f + __bfloat162float(pb_[i]);
    }
#endif
  }
  __syncthreads();
  const unsigned long long tag = (unsigned long long)(unsigned)S.gen << 32;
  if (warp == NCW) {  // ---------------- producer
    const int lsv = __ldg(p.ls);
    uint32_t m = 0;
    if (lane < 8) { const int e = (__ldg(p.ids + lane) - lsv + 512) & 255; if (e < 32) m |= 1u << e; }
    m = __reduce_or_sync(0xffffffffu, m);
    const int E = __popc(m);
    if (lane == 0) {
      STAMP(10, true);
      uint64_t pol = 0;
#if X1_L2EF
      asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
#endif
      int slot = 0;
      uint32_t ph = 0;
      auto issue = [&](const uint8_t* src, int bytes) {
        mbar_wait(&S.empty[slot], ph ^ 1u);
        mbar_expect(&S.full[slot], bytes);
        bulk_g2s(ring + slot * SLOT_B, src, bytes, &S.full[slot], pol);
        if (++slot == NS) { slot = 0; ph ^= 1u; }
      };
      auto issue_a = [&](int vi) {
        const uint8_t* src = p.w + (long long)__fns(m, 0, (vi >> 7) + 1) * EXP_B + (long long)(vi & 127) * ITEM_A;
#pragma unroll 1
        for (int st = 0; st < NSA; ++st) issue(src + st_off(st), st_size(st));
      };
      int nub = 0;
      auto issue_b = [&](int u, int r) {
        const int exu = __fns(m, 0, u + 1);
#if M1X_TIB
        {  // the expert's 128 x 16 tagged inter words (L2-resident, no evict hint)
          const int bi = nub & 1;
          const uint32_t bph = (nub >> 1) & 1;
          ++nub;
          mbar_wait(&S.ibe[bi], bph ^ 1u);
          mbar_expect(&S.ibf[bi], 16384);
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                       ::"r"(smem_u32(smem + OFF_IBG + bi * 16384)), "l"(p.inter + (long long)exu * 128 * 16), "r"(16384),
                       "r"(smem_u32(&S.ibf[bi])) : "memory");
        }
#endif
        const uint8_t* src = p.w + (long long)exu * EXP_B + 128LL * ITEM_A + (long long)r * BLK_B;
        issue(src + st_off(0), st_size(0));  // order: tile 0 / K half 0, tile 1 / half 0, tile 0 / half 1, tile 1 / half 1
        issue(src + st_off(2), st_size(2));
        issue(src + st_off(1), st_size(1));
        issue(src + st_off(3), st_size(3));
      };
#if M1X_DYN
      {
        const int NI = 128 * E, P = b < NI ? (NI - 1 - b) / G + 1 : 0, NBT = 128 * E;
        int* tk = p.tick + (S.gen & 1);
        int t = NBT > 0 ? atomicAdd(tk, 1) : NBT;  // one ticket held ahead
        int pi = 0, k = 0;
        while (true) {
          const bool bok = t < NBT && (pi >= P || (128 * ((t >> 7) + 1) - 1) / G + 1 < pi);
          if (pi < P && !bok) {
            S.ops[k++ & 15] = b + pi * G;  // (written before the op's first copy: the consumers read it after that stage)
            issue_a(b + pi * G);
            ++pi;
          } else if (t < NBT) {
            S.ops[k++ & 15] = 1024 + t;
            const int tc = t;
            t = atomicAdd(tk, 1);  // the next ticket (its round trip hides under this unit's copies)
            issue_b(tc >> 7, tc & 127);
          } else {
            S.ops[k & 15] = -1;  // stop: a phase of the next slot's full barrier without bytes
            mbar_wait(&S.empty[slot], ph ^ 1u);
            mbar_arrive(&S.full[slot]);
            break;
          }
        }
      }
#else
      walk(b, G, E, [&](int vi) { issue_a(vi); }, [&](int u) { issue_b(u, b); });
#endif
      STAMP(11, true);
    }
    return;
  }
  if (warp == NCW + 1) {  // ---------------- gather warp (row owners): tagged inter words -> ibg, half by half
#if defined(M1X_NOB) || defined(M1X_NOG)
    return;
#endif
    if (M1X_TIB || (b >= NRB && !M1X_DYN)) return;
    const int lsv = __ldg(p.ls);
    uint32_t m = 0;
    if (lane < 8) { const int e = (__ldg(p.ids + lane) - lsv + 512) & 255; if (e < 32) m |= 1u << e; }
    m = __reduce_or_sync(0xffffffffu, m);
    const int E = __popc(m);
    for (int u = 0; u < E; ++u) {
      const int ex = __fns(m, 0, u + 1);
      // start polling only once this CTA has finished the A position holding the unit's last item (S.pos counts this
      // CTA's finished A items): before that the words cannot all be there, and global polls compete with the stream
      const int qn = (128 * (u + 1) - 1) / G + 1 - M1X_GEARLY, P = b < 128 * E ? (128 * E - 1 - b) / G + 1 : 0;
      {
        int n = 0;
        while (*reinterpret_cast<volatile int*>(&S.pos) < min(qn, P)) {
          if (++n > X1_BOUND) __trap();
          __nanosleep(M1X_SLEEP);
        }
      }
      constexpr int GH = M1X_GW ? 1 : 2, GK = 32 / GH;  // pieces per unit, 512 B loads per lane-row per piece
      for (int h = 0; h < GH; ++h) {
        const unsigned long long* src = p.inter + ((long long)ex * 128 + (128 / GH) * h) * 16;
        uint32_t* dst = reinterpret_cast<uint32_t*>(ibg + u * IBP + (128 / GH) * h * 32);
        int n = 0;
#if M1X_CNT
        {  // wait for this half's 64 items of this launch (counters of the launch's parity, reset by the previous launch)
          while (true) {
            unsigned c;
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(p.icnt + (S.gen & 1) * 64 + ex * 2 + h) : "memory");
            if (c >= 64u) break;
            if (++n > X1_BOUND) __trap();
            __nanosleep(M1X_SLEEP);
          }
        }
#endif
#if M1X_GL
        // per lane: its two items (lane, lane + 32), each re-polled whole (128 B) until its tags show: the data comes with
        // the detection (one round trip), lanes whose items are there are done at once
#pragma unroll 1
        for (int it = 0; it < 2; ++it) {
          const unsigned long long* si = src + (lane + 32 * it) * 16;
          uint32_t* di = dst + (lane + 32 * it) * 16;
          while (true) {
            unsigned long long v[16];
            bool ok = true;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              asm volatile("ld.relaxed.gpu.global.v2.u64 {%0,%1}, [%2];\n" : "=l"(v[2 * k]), "=l"(v[2 * k + 1]) : "l"(si + 2 * k) : "memory");
            }
#pragma unroll
            for (int k = 0; k < 16; ++k) ok &= (v[k] & 0xffffffff00000000ull) == tag;
            if (ok) {
#pragma unroll
              for (int k = 0; k < 4; ++k)
                *reinterpret_cast<uint4*>(di + 4 * k) = make_uint4((uint32_t)v[4 * k], (uint32_t)v[4 * k + 1], (uint32_t)v[4 * k + 2], (uint32_t)v[4 * k + 3]);
              break;
            }
            if (++n > X1_BOUND) __trap();
            __nanosleep(M1X_SLEEP);
          }
        }
        if (false)
#endif
        while (true) {  // the piece's tagged words, coalesced (16 B per lane per load), every tag checked
          bool ok = true;
#pragma unroll
          for (int k = 0; k < GK; ++k) {
            unsigned long long v0, v1;
            asm volatile("ld.relaxed.gpu.global.v2.u64 {%0,%1}, [%2];\n" : "=l"(v0), "=l"(v1) : "l"(src + k * 64 + lane * 2) : "memory");
            ok &= ((v0 & 0xffffffff00000000ull) == tag) && ((v1 & 0xffffffff00000000ull) == tag);
            *reinterpret_cast<uint2*>(dst + k * 64 + lane * 2) = make_uint2((uint32_t)v0, (uint32_t)v1);
          }
          if (__all_sync(0xffffffffu, ok)) break;
          // not all there yet: poll word 0 of each item (64 sectors, not 256) until every item's tag shows, then reload
          while (true) {
            if (++n > X1_BOUND) __trap();
            __nanosleep(M1X_SLEEP);
            bool ok0 = true;
#pragma unroll
            for (int k = 0; k < 4 / GH; ++k) ok0 &= (ld_relaxed(src + (lane + 32 * k) * 16) & 0xffffffff00000000ull) == tag;
            if (__all_sync(0xffffffffu, ok0)) break;
          }
        }
        mbar_arrive(&S.ready[u][h]);
        if (GH == 1) mbar_arrive(&S.ready[u][1]);
      }
    }
    return;
  }
  // ---------------- consumers: routing (local experts sorted by id; at T=1 one route each)
  int le = -1;
  if (tid < 8) {
    const int e = (rid - rls + 512) & 255;
    if (e < 32) { le = e; atomicOr(&S.emask, 1 << e); }
  }
  bar_c();
  const uint32_t emask = (uint32_t)S.emask;
  const int E = __popc(emask);
  if (le >= 0) S.etw[__popc(emask & ((1u << le) - 1u))] = rtw;
  if (tid < 32 && ((emask >> tid) & 1u)) S.exps[__popc(emask & ((1u << tid) - 1u))] = tid;
  STAMP(1, tid == 0);
#if X1_EARLY
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  if (!fnorm) xv = __ldg(reinterpret_cast<const uint4*>(p.x) + tid);
#endif
  uint2 xra = make_uint2(0u, 0u), xrb = xra;
  if (fnorm) {
    xra = __ldcg(reinterpret_cast<const uint2*>(p.x) + tid);
    xrb = __ldcg(reinterpret_cast<const uint2*>(p.x) + tid + NC);
  }
  if (fnorm) {  // (x2) layer_prenorm bit for bit (see x2_moe.cu)
    float* RS = P;
    const float va[4] = {__uint_as_float(xra.x << 16), __uint_as_float(xra.x & 0xffff0000u),
                         __uint_as_float(xra.y << 16), __uint_as_float(xra.y & 0xffff0000u)};
    const float vb[4] = {__uint_as_float(xrb.x << 16), __uint_as_float(xrb.x & 0xffff0000u),
                         __uint_as_float(xrb.y << 16), __uint_as_float(xrb.y & 0xffff0000u)};
    float sa = va[0] * va[0] + va[1] * va[1] + va[2] * va[2] + va[3] * va[3];
    float sb = vb[0] * vb[0] + vb[1] * vb[1] + vb[2] * vb[2] + vb[3] * vb[3];
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      sa += __shfl_xor_sync(0xffffffffu, sa, o);
      sb += __shfl_xor_sync(0xffffffffu, sb, o);
    }
    if (lane == 0) { RS[warp] = sa; RS[warp + NCW] = sb; }
    bar_c();
    float tt = RS[lane];
#pragma unroll
    for (int o = 16; o; o >>= 1) tt += __shfl_xor_sync(0xffffffffu, tt, o);
    const float rs = rsqrtf(tt / (float)H + p.eps);
    __nv_bfloat162 o2[4] = {__floats2bfloat162_rn(va[0] * rs * nwa.x, va[1] * rs * nwa.y),
                            __floats2bfloat162_rn(va[2] * rs * nwa.z, va[3] * rs * nwa.w),
                            __floats2bfloat162_rn(vb[0] * rs * nwb.x, vb[1] * rs * nwb.y),
                            __floats2bfloat162_rn(vb[2] * rs * nwb.z, vb[3] * rs * nwb.w)};
    *reinterpret_cast<uint2*>(xs + 4 * tid) = *reinterpret_cast<const uint2*>(&o2[0]);
    *reinterpret_cast<uint2*>(xs + 4 * (tid + NC)) = *reinterpret_cast<const uint2*>(&o2[2]);
  } else {
    *reinterpret_cast<uint4*>(xs + tid * 8) = xv;
  }
  bar_c();

  const int g8 = lane >> 2, t = lane & 3;
  int slot = 0, pb = 0;
  uint32_t ph = 0;
  bool first = true, pre = false;
  auto wait_full = [&]() -> const uint8_t* {
    if (pre) { pre = false; return ring + slot * SLOT_B; }  // (DYN: the op's first stage was waited for to read the op)
    mbar_wait(&S.full[slot], ph);
    STAMP(2, first && tid == 0);
    first = false;
    return ring + slot * SLOT_B;
  };
  const uint32_t zr = S.zero[0].x;  // (opaque zero for M1X_FPA 3)
  auto release_dep = [&](uint32_t dep) {  // (the arrive's address depends on dep: issued after dep's loads returned;
    __syncwarp();                         // an LDS completes for the whole warp at once, so lane 0's value suffices)
    if (lane == 0) mbar_arrive(&S.empty[slot] + (dep & zr));
    if (++slot == NS) { slot = 0; ph ^= 1u; }
  };
  auto release = [&]() {
#if M1X_FPA == 1
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // (generic reads of the slot before its next TMA)
#endif
    __syncwarp();
#if M1X_FPA == 2
    if (lane == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
    if (lane == 0) mbar_arrive(&S.empty[slot]);
    if (++slot == NS) { slot = 0; ph ^= 1u; }
  };
  // this warp's B-operand fragments of one K half: chunks h * CPS + warp * CPW + c of a 4096-vector in smem (lanes
  // g8 > 0 read zeros: one real column)
  auto load_frag = [&](uint32_t (&f)[CPW][8], const __nv_bfloat16* vec, int h) {
    const uint32_t xb0 = g8 == 0 ? smem_u32(vec + 16 * t) : smem_u32(&S.zero[0]);
    const uint32_t xst = g8 == 0 ? 128u : 0u;
#pragma unroll
    for (int c = 0; c < CPW; ++c) {
      const uint32_t a_ = xb0 + (uint32_t)(h * CPS + warp * CPW + c) * xst;
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(f[c][0]), "=r"(f[c][1]), "=r"(f[c][2]), "=r"(f[c][3]) : "r"(a_));
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+16];\n" : "=r"(f[c][4]), "=r"(f[c][5]), "=r"(f[c][6]), "=r"(f[c][7]) : "r"(a_));
    }
  };
  auto do_a = [&](int vi) {  // ---- phase A item: gate / up rows of 32 inter rows over K, silu(g) * u, publish
         const int ei = vi >> 7, ex = S.exps[ei];
         uint32_t xf0[CPW][8], xf1[CPW][8];
         load_frag(xf0, xs, 0);
         load_frag(xf1, xs, 1);
         uint32_t s5w[3] = {0u, 0u, 0u}, s5K = 0u;
         float acc[4][2][4];
#pragma unroll
         for (int i = 0; i < 4; ++i)
#pragma unroll
           for (int j = 0; j < 2; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
#if M1X_FPA == 3 && !X1_NOCOMP
#define M1X_REL(A, D) release_dep(__float_as_uint((A)[1][0]))
#elif M1X_FPA == 4
#define M1X_REL(A, D) release_dep(D)
#elif M1X_FPA == 5
#define M1X_REL(A, D)
#else
#define M1X_REL(A, D) release()
#endif
#if M1X_FPA == 5
#define M1X_RL [&](uint32_t d) { release_dep(d); }
#else
#define M1X_RL [](uint32_t) {}
#endif
#define M1X_A(SA) { const uint8_t* sb = wait_full(); const uint32_t d_ = stage_mma<SA>(sb, s5w, s5K, (SA & 1) ? xf1 : xf0, acc[SA >> 1], warp, lane, M1X_RL); M1X_REL(acc[SA >> 1], d_); }
         M1X_A(0) M1X_A(1) M1X_A(2) M1X_A(3) M1X_A(4) M1X_A(5) M1X_A(6) M1X_A(7)
#undef M1X_A
         float* pp = P + pb * PSZ;
         if (t == 0) {
#pragma unroll
           for (int mt = 0; mt < 4; ++mt) {
             pp[(warp * 4 + mt) * 16 + g8] = acc[mt][0][0] + acc[mt][1][0];
             pp[(warp * 4 + mt) * 16 + g8 + 8] = acc[mt][0][2] + acc[mt][1][2];
           }
         }
         bar_c();
         STAMP(3, tid == 0);
#ifdef M1X_NOPUB
         if (false) {
#else
         if (warp == 0) {  // lane j = inter row j: gate tile j >> 4, up tile 2 + (j >> 4)
#endif
           const int gm = lane >> 4, r = lane & 15;
           float gt = 0.f, up = 0.f;
#pragma unroll
           for (int k = 0; k < NCW; ++k) {
             gt += pp[(k * 4 + gm) * 16 + r];
             up += pp[(k * 4 + gm + 2) * 16 + r];
           }
           const float sA = S.gsa[ex];
           gt *= sA;
           up *= sA;
           const float v = gt / (1.f + __expf(-gt)) * up;
           const uint32_t bv = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(v));
           const uint32_t hi = __shfl_down_sync(0xffffffffu, bv, 1);
           if ((lane & 1) == 0)
             st_relaxed(p.inter + ((long long)ex * 128 + (vi & 127)) * 16 + (lane >> 1), tag | (bv | (hi << 16)));
#if M1X_CNT
           __syncwarp();
           if (lane == 0)
             asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" ::"l"(p.icnt + (S.gen & 1) * 64 + ex * 2 + ((vi & 127) >> 6)) : "memory");
#endif
         }
         if (tid == 0) *reinterpret_cast<volatile int*>(&S.pos) = (vi - b) / G + 1;  // (this CTA's A progress)
         pb ^= 1;
       };
  int nub = 0;
  // (TIB) fragments of one K half from the tagged staging copy; a stale word (published after the copy) is re-polled
  auto load_frag_t = [&](uint32_t (&f)[CPW][8], const unsigned long long* tb, const unsigned long long* gsrc, int h) -> uint32_t {
    uint32_t dep = 0u;
#pragma unroll
    for (int c = 0; c < CPW; ++c) {
      const int wb = (h * CPS + warp * CPW + c) * 32 + 8 * t;  // 8 words = this lane's 16 k values
      unsigned long long wv[8];
      bool ok = true;
      if (g8 == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint4 q = lds128(tb + wb + 2 * i);
          wv[2 * i] = (unsigned long long)q.x | ((unsigned long long)q.y << 32);
          wv[2 * i + 1] = (unsigned long long)q.z | ((unsigned long long)q.w << 32);
          dep |= q.x;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) ok &= (wv[i] & 0xffffffff00000000ull) == tag;
        int n = 0;
        while (!ok) {
          if (++n > X1_BOUND) __trap();
          __nanosleep(M1X_SLEEP);
          ok = true;
#pragma unroll
          for (int i = 0; i < 8; ++i) { wv[i] = ld_relaxed(gsrc + wb + i); ok &= (wv[i] & 0xffffffff00000000ull) == tag; }
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) wv[i] = 0ull;
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) f[c][i] = (uint32_t)wv[i];
    }
    return dep;
  };
  auto do_b = [&](int u, int rb) {  // ---- phase B unit: rows 32 rb .. + 31 of expert u's down projection, K = inter
         const int ex = S.exps[u];
#if M1X_TIB
         const int tbi = nub & 1;
         const uint32_t tbph = (nub >> 1) & 1;
         ++nub;
         const unsigned long long* tb = reinterpret_cast<const unsigned long long*>(smem + OFF_IBG + tbi * 16384);
         const unsigned long long* gsrc = p.inter + (long long)ex * 128 * 16;
         uint32_t tdep = 0u;
#endif
         const __nv_bfloat16* vec = ibg + u * IBP;
         uint32_t s5w[3] = {0u, 0u, 0u}, s5K = 0u;
         float acc[2][2][4];
#pragma unroll
         for (int i = 0; i < 2; ++i)
#pragma unroll
           for (int j = 0; j < 2; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
         {
           STAMP(u == 0 ? 7 : 12, tid == 0);
           uint32_t f[CPW][8];
#if M1X_TIB
           mbar_wait(&S.ibf[tbi], tbph);
           tdep |= load_frag_t(f, tb, gsrc, 0);
#else
#ifndef M1X_NOG
           mbar_wait(&S.ready[u][0], 0);
#endif
           load_frag(f, vec, 0);
#endif
           STAMP(u == 0 ? 8 : 13, tid == 0);
           { const uint8_t* sb = wait_full(); const uint32_t d_ = stage_mma<0>(sb, s5w, s5K, f, acc[0], warp, lane, M1X_RL); M1X_REL(acc[0], d_); }
           { const uint8_t* sb = wait_full(); const uint32_t d_ = stage_mma<2>(sb, s5w, s5K, f, acc[1], warp, lane, M1X_RL); M1X_REL(acc[1], d_); }
         }
         {
           uint32_t f[CPW][8];
#if M1X_TIB
           tdep |= load_frag_t(f, tb, gsrc, 1);
           __syncwarp();
           if (lane == 0) mbar_arrive(&S.ibe[tbi] + (tdep & zr));  // (after this warp's staging reads returned)
#else
#ifndef M1X_NOG
           mbar_wait(&S.ready[u][1], 0);
#endif
           load_frag(f, vec, 1);
#endif
           { const uint8_t* sb = wait_full(); const uint32_t d_ = stage_mma<1>(sb, s5w, s5K, f, acc[0], warp, lane, M1X_RL); M1X_REL(acc[0], d_); }
           { const uint8_t* sb = wait_full(); const uint32_t d_ = stage_mma<3>(sb, s5w, s5K, f, acc[1], warp, lane, M1X_RL); M1X_REL(acc[1], d_); }
         }
         float* pp = P + pb * PSZ;
         if (t == 0) {
#pragma unroll
           for (int mt = 0; mt < 2; ++mt) {
             pp[(warp * 4 + mt) * 16 + g8] = acc[mt][0][0] + acc[mt][1][0];
             pp[(warp * 4 + mt) * 16 + g8 + 8] = acc[mt][0][2] + acc[mt][1][2];
           }
         }
         bar_c();
         if (warp == 0) {  // lane = row 32 b + lane: (1 + w) * y, its sum of squares over the 32 rows
           const int mt = lane >> 4, r = lane & 15;
           float s = 0.f;
#pragma unroll
           for (int k = 0; k < NCW; ++k) s += pp[(k * 4 + mt) * 16 + r];
#if M1X_DYN
           const float a = s * S.gsb[ex] * reinterpret_cast<const float*>(smem + OFF_PW)[32 * rb + lane];
           st_relaxed(p.av + ((long long)ex * 128 + rb) * 32 + lane, tag | __float_as_uint(a));
#else
           const float a = s * S.gsb[ex] * w1r;
           Yv[u * 32 + lane] = a;
#endif
           float q = a * a;
#pragma unroll
           for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
           if (lane == 0) st_relaxed(p.ssg + (long long)ex * NRB + rb, tag | __float_as_uint(q));
         }
         STAMP(u == 0 ? 9 : 14, tid == 0);
         pb ^= 1;
       };
#if M1X_DYN
  for (int k = 0;; ++k) {  // the producer's op sequence
    mbar_wait(&S.full[slot], ph);  // the op's first stage (or the stop phase)
    const int op = S.ops[k & 15];
    if (op < 0) break;
    pre = true;
    if (op < 1024) do_a(op);
    else do_b((op - 1024) >> 7, (op - 1024) & 127);
  }
#else
  walk(b, G, E, [&](int vi) { do_a(vi); }, [&](int u) { do_b(u, b); });
#endif
  STAMP(4, tid == 0);
  if (!M1X_TRIG0 && tid == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#if defined(M1X_NOB) || defined(M1X_NOBC)
  return;
#endif
  if (b >= NRB || warp != 0) return;
  // ---------------- row owner, warp 0: every owner's partial sums of squares (fixed order), scale, write 32 rows
  float o = 0.f;
  for (int u = 0; u < E; ++u) {
    const unsigned long long* src = p.ssg + (long long)S.exps[u] * NRB;
    unsigned long long v[4], av = 0ull;
    bool ok;
    int n = 0;
    while (true) {
#pragma unroll
      for (int k = 0; k < 4; ++k) v[k] = ld_relaxed(src + lane + 32 * k);
#if M1X_DYN
      av = ld_relaxed(p.av + ((long long)S.exps[u] * 128 + b) * 32 + lane);
#endif
      ok = true;
#pragma unroll
      for (int k = 0; k < 4; ++k) ok &= (v[k] & 0xffffffff00000000ull) == tag;
#if M1X_DYN
      ok &= (av & 0xffffffff00000000ull) == tag;
#endif
      if (ok) break;
      if (++n > X1_BOUND) __trap();
      __nanosleep(M1X_SLEEP / 4);
    }
    __syncwarp();
    float s = (__uint_as_float((uint32_t)v[0]) + __uint_as_float((uint32_t)v[1])) +
              (__uint_as_float((uint32_t)v[2]) + __uint_as_float((uint32_t)v[3]));
#pragma unroll
    for (int k = 16; k; k >>= 1) s += __shfl_xor_sync(0xffffffffu, s, k);
    const float c = S.etw[u] * rsqrtf(s * (1.f / H) + 1e-8f);
#if M1X_DYN
    o += c * __uint_as_float((uint32_t)av);
#else
    o += c * Yv[u * 32 + lane];
#endif
  }
  STAMP(5, lane == 0);
  p.out[32 * b + lane] = __float2bfloat16_rn(o);
  STAMP(6, lane == 0);
}
}  // namespace m1x

#ifndef X1_NO_HOST
#include <torch/extension.h>
static bool g_m1x_attr = false;
int64_t m1x_run(int64_t w, int64_t gsA, int64_t gsB, int64_t pw, int64_t x, int64_t ids, int64_t tw, int64_t ls,
                int64_t out, int64_t inter, int64_t ssg, int64_t gctr, int64_t grid, int64_t pdl, int64_t stream,
                int64_t nw, double eps, int64_t tick, int64_t av, int64_t icnt) {
  if (grid < m1x::NRB) return -1;
  if (M1X_DYN && (!tick || !av)) return -4;
  if (!g_m1x_attr) {
    if (cudaFuncSetAttribute(m1x::m1x_rs, cudaFuncAttributeMaxDynamicSharedMemorySize, m1x::SMEM) != cudaSuccess) return -2;
    g_m1x_attr = true;
  }
  m1x::Params p;
  p.w = reinterpret_cast<const uint8_t*>(w);
  p.gsA = reinterpret_cast<const float*>(gsA);
  p.gsB = reinterpret_cast<const float*>(gsB);
  p.pw = reinterpret_cast<const __nv_bfloat16*>(pw);
  p.x = reinterpret_cast<const __nv_bfloat16*>(x);
  p.ids = reinterpret_cast<const int*>(ids);
  p.tw = reinterpret_cast<const float*>(tw);
  p.ls = reinterpret_cast<const int*>(ls);
  p.out = reinterpret_cast<__nv_bfloat16*>(out);
  p.inter = reinterpret_cast<unsigned long long*>(inter);
  p.ssg = reinterpret_cast<unsigned long long*>(ssg);
  p.gctr = reinterpret_cast<unsigned int*>(gctr);
  p.nw = reinterpret_cast<const float*>(nw);
  p.eps = (float)eps;
  p.tick = reinterpret_cast<int*>(tick);
  p.av = reinterpret_cast<unsigned long long*>(av);
  p.icnt = reinterpret_cast<unsigned int*>(icnt);
  if (M1X_CNT && !icnt) return -5;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(m1x::NTH);
  cfg.dynamicSmemBytes = m1x::SMEM;
  cfg.stream = reinterpret_cast<cudaStream_t>(stream);
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  return (int64_t)cudaLaunchKernelEx(&cfg, m1x::m1x_rs, p);
}
int64_t m1x_set_prof(int64_t ptr) {
#if X1_PROF
  unsigned long long* q = reinterpret_cast<unsigned long long*>(ptr);
  return (int64_t)cudaMemcpyToSymbol(m1x::x1_prof_buf, &q, sizeof(q));
#else
  return -1;
#endif
}
std::vector<int64_t> m1x_info() {
  cudaFuncAttributes a;
  cudaFuncGetAttributes(&a, m1x::m1x_rs);
  return {(int64_t)a.numRegs, (int64_t)a.localSizeBytes, (int64_t)m1x::SMEM, (int64_t)m1x::NS, (int64_t)m1x::NTH};
}
#endif
'''


# m1x_rs host side (team AkshitPareek, agent m1x; rewrite/NOTES_m1x.md): repack, build and launcher of m1x_rs.cu.
# Uses x1_pack_expert / _x1_* from x2_host.py (agents x1 / x2): a w2 row block (32 rows x 4096 K) is packed as the gate
# tile pair of a gate/up item (stages 0..3 incl. the S5 words), i.e. the same chunk / scale format as phase A.
import torch

M1X_RS_EXTS = {}
M1X_RS_CPP = r'''
#include <torch/extension.h>
int64_t m1x_run(int64_t w, int64_t gsA, int64_t gsB, int64_t pw, int64_t x, int64_t ids, int64_t tw, int64_t ls,
                int64_t out, int64_t inter, int64_t ssg, int64_t gctr, int64_t grid, int64_t pdl, int64_t stream,
                int64_t nw, double eps, int64_t tick, int64_t av, int64_t icnt);
std::vector<int64_t> m1x_info();
int64_t m1x_set_prof(int64_t ptr);
'''
M1X_ITEM_A = 8 * 16384 + 2 * 6144   # gate/up item: 8 stages + 2 S5 word groups
M1X_BLK_B = 4 * 16384 + 6144        # one 32-row w2 block: 4 stages + 1 S5 word group


def m1x_rs_prepare(weights, n_local=32):
    """weights: w13 [n, 8192, 2048] u8, w13_sf e4m3, w13_gs, w2 [n, 4096, 2048] u8, w2_sf, w2_gs, post_expert_norm ->
    state, or None (scale codes outside the S5 / PRMT ranges)"""
    for k in ("w13_sf", "w2_sf"):
        bb = weights[k][:n_local].contiguous().view(torch.uint8)
        if bool(((bb < 0x08) | (bb > 0x7E)).any()):
            return None
    dev = weights["w13"].device
    b0 = min(int(weights["w13_sf"][:n_local].contiguous().view(torch.uint8).min()),
             int(weights["w2_sf"][:n_local].contiguous().view(torch.uint8).min()))
    full_item = 8 * 16384 + 2 * 6144 + 4 * 18432  # x1_pack_expert's S5A item (gate/up stages + 4 down stages)
    exp_b = 128 * (M1X_ITEM_A + M1X_BLK_B)
    w = torch.empty(n_local * exp_b, dtype=torch.uint8, device=dev)
    for e in range(n_local):
        w13, s13, w2, s2 = weights["w13"][e], weights["w13_sf"][e], weights["w2"][e], weights["w2_sf"][e]
        pa = x1_pack_expert(w13, s13, w2, s2, s5b0=b0)
        if pa is None:
            return None
        pa = pa.view(128, full_item)[:, :M1X_ITEM_A]
        s2u = s2.contiguous().view(torch.uint8)
        pb = x1_pack_expert(torch.cat([w2, w2], 0), torch.cat([s2u, s2u], 0), w2, s2, s5b0=b0)
        if pb is None:
            return None
        pb = pb.view(128, full_item)[:, :M1X_BLK_B]
        w[e * exp_b:e * exp_b + 128 * M1X_ITEM_A] = pa.reshape(-1)
        w[e * exp_b + 128 * M1X_ITEM_A:(e + 1) * exp_b] = pb.reshape(-1)
        del pa, pb
    return {"w": w, "gsA": (weights["w13_gs"][:n_local].float() * 2.0**62).contiguous(),
            "gsB": (weights["w2_gs"][:n_local].float() * 2.0**62).contiguous(),
            "pw": weights["post_expert_norm"].to(torch.bfloat16).contiguous(),
            "inter": torch.zeros(32 * 128 * 16, dtype=torch.int64, device=dev),
            "ssg": torch.zeros(32 * 128, dtype=torch.int64, device=dev),
            "gctr": torch.zeros(4, dtype=torch.int32, device=dev),
            "tick": torch.zeros(4, dtype=torch.int32, device=dev),
            "av": torch.zeros(32 * 128 * 32, dtype=torch.int64, device=dev),
            "icnt": torch.zeros(128, dtype=torch.int32, device=dev),
            "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
            "defs": (f"-DX1_S5B0={b0}",)}


def m1x_rs_ext(defs=()):
    key = tuple(defs)
    if key not in M1X_RS_EXTS:
        from torch.utils.cpp_extension import load_inline
        import hashlib
        tag = hashlib.md5(("|".join(key) + _M1X_RS_CU).encode()).hexdigest()[:10]
        M1X_RS_EXTS[key] = load_inline(name=f"m1x_rs_{tag}", cpp_sources=M1X_RS_CPP, cuda_sources=_M1X_RS_CU,
                                       functions=["m1x_run", "m1x_info", "m1x_set_prof"],
                                       extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a",
                                                          "-lineinfo", *key], verbose=False)
    return M1X_RS_EXTS[key]


def m1x_rs_run(xn, ids, tw, ls, st, ext, pdl=0, out=None, nw=None, eps=0.0):
    """xn [1, 4096] bf16, ids int32 [1, 8] global ids, tw fp32 [1, 8], ls int32 [1] -> out [1, 4096] bf16"""
    assert xn.shape[0] == 1
    if out is None:
        out = torch.empty((1, 4096), dtype=torch.bfloat16, device=xn.device)
    rc = ext.m1x_run(st["w"].data_ptr(), st["gsA"].data_ptr(), st["gsB"].data_ptr(), st["pw"].data_ptr(),
                     xn.data_ptr(), ids.data_ptr(), tw.data_ptr(), ls.data_ptr(), out.data_ptr(), st["inter"].data_ptr(),
                     st["ssg"].data_ptr(), st["gctr"].data_ptr(), st["grid"], pdl, torch.cuda.current_stream().cuda_stream,
                     nw.data_ptr() if nw is not None else 0, float(eps), st["tick"].data_ptr(), st["av"].data_ptr(),
                     st["icnt"].data_ptr())
    assert rc == 0, f"m1x_run rc={rc}"
    return out


# ---------------------------------------------------------------------------------------------- cbd (team AkshitPareek)
# (cbd, 2026-10-31) two measured wins on top of the board entry (rewrite/ag2_moe_sub1.py = mb_sub1 + NOFENCE):
#  1. bs 1 (bucket t1): our row-split 1-token MoE (agent m1x, muse_decode_layer/rewrite/m1x_rs.cu + m1x_rs_host.py,
#     NOTES_m1x.md) in place of x2: phase A = x2's gate/up items strided over the CTAs, each item's inter values
#     published as generation-tagged words; 128 row-owner CTAs run the down projection of 32 output rows per local
#     expert, the post-expert norm from tagged per-owner partial sums (fixed order: deterministic), and store their rows
#     (no red.add / arrival counter / last-CTA epilogue). M1X_FPA 3 (slot release ordered after the stage's last MMA),
#     poll sleep 50 ns. prepare() self-tests it against x2 (random rows / routings + the task's routings, determinism);
#     on any failure bucket t1 keeps x2.
#  2. the WGS main32 / main builds (17..32 and > 32 tokens) with -DOKC_BMFR=1 (agent bm, decode NOTES_bm.md 7a /
#     NOTES_sb.md): the final pass keeps the pass-1 route rows in registers and loads topk_w before the token wait.
#     _lk_MO_CU is muse_decode_layer/rewrite/sb_moe.cu (= ag2_moe.cu / nf_moe.cu + BMFR, off unless defined).
CBD_RS_ON = True
CBD_RS_DEFS = ("-DX1_NS=4", "-DX1_EARLY=1", "-DM1X_FPA=3", "-DM1X_SLEEP=50")
LK_VARS.update({
    "m32bfhsknr": ("main32", LK_VARS["m32bfhskn"][1] + ("-DOKC_BMFR=1",)),
    "mbfsdknr": ("main", LK_VARS["mbfsdkn"][1] + ("-DOKC_BMFR=1",)),
    "rs": ("rs", ()),
})
# "x2ref" is not a bucket: it keeps x2 built as the RS self-test reference / fallback
LK_KFN = {"t1": "rs", "t": "prod", "t2": "tiny2w", "m": "midw", "w32": "m32bfhsknr", "w": "mbfsdknr", "x2ref": "x2"}
LK_PAIR = {"rs": "x2", "m32bfhsknr": "m32bfhskn", "mbfsdknr": "mbfsdkn"}  # new -> the entry's build (paired ratio)
LK_SWEEP_VARS = {1: ["x2", "rs"], 32: ["m32bfhskn", "m32bfhsknr"], 128: ["mbfsdkn", "mbfsdknr"],
                 256: ["mbfsdkn", "mbfsdknr"]}
LK_SWEEP = False
LK_SEEDS = 48
_cbd_lk_pack_prev = _lk_pack
_cbd_lk_defs_prev = _lk_defs
_cbd_lk_ext_prev = _lk_ext
_cbd_lk_call_prev = _lk_call
_cbd_prepare_prev = prepare


def _lk_pack(weights):
    v, info = _cbd_lk_pack_prev(weights)
    v["rs"] = None
    if CBD_RS_ON:
        try:
            sub = {k: weights[k] for k in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs")}
            sub["post_expert_norm"] = weights["post_norm_w"]
            v["rs"] = m1x_rs_prepare(sub, n_local=_LK_NL)
            info += f"; rs {'packed ' + str(v['rs']['defs']) if v['rs'] is not None else 'off (scale codes)'}"
        except Exception as exc:
            print(f"cbd: rs prepare failed: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
            if "CUDA" in str(exc) or "Accelerator" in type(exc).__name__:
                raise
    return v, info


def _lk_defs(v, name):
    base, extra = LK_VARS[name]
    if base == "rs":
        return ("rs",) + CBD_RS_DEFS + tuple(v["rs"]["defs"]) + tuple(extra) if v.get("rs") is not None else None
    return _cbd_lk_defs_prev(v, name)


def _lk_ext(d):
    return m1x_rs_ext(d[1:]) if d[0] == "rs" else _cbd_lk_ext_prev(d)


def _lk_call(data, st, defs):
    if defs[0] == "rs":
        x = data["hidden_states"].contiguous()
        assert x.shape[0] == 1
        return m1x_rs_run(x, data["topk_ids"].to(torch.int32).contiguous(),
                          data["topk_weights"].to(torch.float32).contiguous(), st["ls"], st["rs"], m1x_rs_ext(defs[1:]))
    return _cbd_lk_call_prev(data, st, defs)


def _cbd_rs_selftest(lk):
    """RS vs x2 (outputs differ only by FP32 summation order): random rows at 4 scales with random routings (>= 1 local
    expert), the task's routings, repeated launches bitwise equal; max rel L2 < 2e-3 and finite -> on."""
    rsd, x2d = lk["kfn"]["t1"], lk["kfn"].get("x2ref")
    if x2d is None:
        return False, "no x2 reference"
    dev = lk["ls"].device
    g = torch.Generator(device=dev).manual_seed(4243)
    worst, det, fin, n = 0.0, True, True, 0
    for trial in range(16):
        if trial < 8:
            x = (torch.randn((1, 4096), generator=g, device=dev) * (0.01, 1.0, 30.0, 3.0)[trial % 4]).to(torch.bfloat16)
            k = 1 + trial % 5 if trial < 6 else 8 if trial == 6 else 2  # local experts (>= 1, as every task routing)
            ids = torch.cat((torch.randperm(32, generator=g, device=dev)[:k],
                             32 + torch.randperm(224, generator=g, device=dev)[:8 - k]))
            ids = ids[torch.randperm(8, generator=g, device=dev)].to(torch.int32).view(1, 8)
            tw = torch.rand((1, 8), generator=g, device=dev).float()
            data = {"hidden_states": x, "topk_ids": ids, "topk_weights": tw}
        else:
            data = _lk_gen(1, 5300 + 17 * trial, dev)
        a = _lk_call(data, lk, x2d)
        b = _lk_call(data, lk, rsd)
        b2 = _lk_call(data, lk, rsd)
        torch.cuda.synchronize()
        det &= bool(torch.equal(b, b2))
        fin &= bool(torch.isfinite(b.float()).all())
        an = float(a.float().norm())
        worst = max(worst, float((a.float() - b.float()).norm()) / an if an > 0 else float(b.float().norm()))
        n += 1
    ok = det and fin and worst < 2e-3
    return ok, f"{n} cases, max rel L2 vs x2 {worst:.1e}, deterministic {det}, finite {fin}"


def prepare(weights):
    state = _cbd_prepare_prev(weights)
    lk = state.get("lk")
    if lk is not None:
        d = lk["kfn"].get("t1")
        if d is not None and d[0] == "rs":
            try:
                ok, msg = _cbd_rs_selftest(lk)
            except Exception as exc:
                ok, msg = False, f"{type(exc).__name__}: {str(exc)[:300]}"
                if "CUDA" in str(exc) or "Accelerator" in type(exc).__name__:
                    raise
            print(f"cbd: rs self-test {msg} -> {'rs' if ok else 'x2'} at bs 1", flush=True)
            if not ok:
                lk["kfn"]["t1"] = lk["kfn"].get("x2ref")
        else:
            print("cbd: rs not built -> bucket t1 runs x2", flush=True)
            lk["kfn"]["t1"] = lk["kfn"].get("x2ref")
        torch.cuda.synchronize()
    return state


# ---------------------------------------------------------------------------------------------- mg (team AkshitPareek)
# (mg, 2026-11-01) OKC_MGWSI: a dedicated ring-issuer warp in the skinny WS builds (TINY2 at bs 8, MID at 9..16): each
# compute warp releases its ring slot right after the unit's last MMA (data-dependent arrive), and the issuer warp
# refills it at once, instead of thread 0 after the partial store + CTA barrier. Source muse_decode_layer/rewrite/
# mg_moe.cu (= sb_moe.cu + rewrite/mg_patch.py; switch off = sb_moe.cu's SASS). Idea after keell0renz/
# muse-open-kernel-challenge OKC_WSI (Apache-2.0).
LK_VARS.update({
    "tiny2wi": ("tiny2", LK_W0 + ("-DOKC_MGWSI=1",)),
    "midwi": ("mid", LK_W0 + ("-DOKC_MGWSI=1",)),
})
LK_KFN = dict(LK_KFN, t2="tiny2wi", m="midwi")
LK_PAIR = dict(LK_PAIR, tiny2wi="tiny2w", midwi="midw")
LK_SWEEP_VARS = {8: ["tiny2w", "tiny2wi"], 16: ["midw", "midwi"]}
LK_SWEEP = True
LK_SEEDS = 80
LK_KFN = dict(LK_KFN, t2="tiny2w")
LK_SWEEP = False


# --------------------------------------------------------------------------------------------- mg3 (team AkshitPareek)
# (mg3, agent mgn, 2026-11-01) OKC_MGNORM: the decode layer's pre-expert RMSNorm folded into the MID (9..16 tokens) and
# main32 (17..32) MoE builds: they take the RAW BF16 pooler output + per-pooler-CTA ss partials (FP32 [T][128]) + the
# FP32 pre-norm weight and apply rp_glue.cu's formula x' = bf16((p * rs_t) * w), rs_t = rsqrtf(ss_t / 4096 + eps), in
# their x loads (source muse_decode_layer/rewrite/mg3_moe.cu = sw_moe.cu + mg3_patch.py; switch off = sw_moe.cu's SASS).
# In-check measurement only (kernel_fn unchanged): the board's x plays the pooler output, ssp = 128 contiguous 32-element
# slices of x^2 per row, pnw = 1 + bf16 weights (seeded), xn = rp's formula in torch. Pairs at each bs:
#   ref  = production build (MID: midwi, main32: m32bfhsknr) fed xn;   refB = the same again (noise control);
#   fold = the MGNORM build fed x + ssp + pnw.
# Reports: paired per-rep median ratio fold / ref per seed -> geomean [faster/n], with the refB control; output rel L2
# fold vs ref; main32: the gathered xA (wgmma layout, scratch) of the fold run vs the ref run (x' vs xn, bitwise).
import time as _mg3_time

MG3_N = ("-DOKC_MGNORM=1",)
MG3_EPS = 1e-5  # (the decode layer's RMS_EPS)
MG3_BS = [8, 9, 12, 16, 24, 32]
MG3_SEEDS = 80
MG3_REPS = 40
MG3_DEADLINE = 268
MG3_SWEEP = True
MG3_V2 = False  # (mg3 v2) fold = the OKC_MGNORM2 builds fed q = bf16(x * pnw) + ssp (rs in the phase-A epilogue)
MG3_OV1 = ("-DOKC_MGOV=1",)  # (check 5547f63a: "fold" = MGOV=1, "fold0" = MGOV=0, now mg3_moe.cu's default)
LK_VARS.update({"tiny2wn": ("tiny2", LK_W0 + MG3_N + MG3_OV1), "midwin": ("mid", LK_W0 + ("-DOKC_MGWSI=1",) + MG3_N + MG3_OV1),
                "m32n": ("main32", LK_VARS["m32bfhsknr"][1] + MG3_N + MG3_OV1)})
LK_VARS.update({"midwin0": ("mid", LK_W0 + ("-DOKC_MGWSI=1",) + MG3_N + ("-DOKC_MGOV=0",)),
                "m32n0": ("main32", LK_VARS["m32bfhsknr"][1] + MG3_N + ("-DOKC_MGOV=0",))})
LK_KFN = dict(LK_KFN, mg3t="tiny2wn", mg3tr="tiny2w", mg3m="midwin", mg3w="m32n", mg3mr="midwi", mg3wr="m32bfhsknr",
              mg3m0="midwin0", mg3w0="m32n0")
MG3_N2 = ("-DOKC_MGNORM2=1",)
LK_VARS.update({"tiny2wn2": ("tiny2", LK_W0 + MG3_N2), "midwin2": ("mid", LK_W0 + ("-DOKC_MGWSI=1",) + MG3_N2),
                "m32n2": ("main32", LK_VARS["m32bfhsknr"][1] + MG3_N2)})


def _mg3_v2_kfn():
    global LK_KFN
    LK_KFN = {k: v for k, v in LK_KFN.items() if k not in ("mg3m0", "mg3w0")}
    LK_KFN.update(mg3t="tiny2wn2", mg3m="midwin2", mg3w="m32n2")  # (not buckets: built for mg3)
_MG3_CPP = _lk_VJ_CPP + r'''
void okc_run_mg(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
                torch::Tensor tw, torch::Tensor out, torch::Tensor lot, int64_t nloc, int64_t grid, torch::Tensor ssp,
                torch::Tensor pnw, double eps);
'''
_MG3_EXTS = {}
_mg3_lk_ext_prev = _lk_ext
_mg3_prepare_prev = prepare


def _mg3_ext(defines):
    defines = tuple(defines) + ("-DOKC_DQ7=1",)
    if defines not in _MG3_EXTS:
        import hashlib
        from torch.utils.cpp_extension import load_inline
        tag = hashlib.md5("_".join(d.replace("=", "").replace("-D", "").lower() for d in defines).encode()).hexdigest()[:10]
        _MG3_EXTS[defines] = load_inline(
            name=f"okc_mg3_v1_{tag}", cpp_sources=_MG3_CPP, cuda_sources=_lk_MO_CU, functions=["okc_run_mg", "okc_set_pdl"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", "-DOKC_NS=3", "-DOKC_FNST=4",
                               "-DOKC_NSF=3", *defines], verbose=False)
        _MG3_EXTS[defines].okc_set_pdl(1)
    return _MG3_EXTS[defines]


_MG3_FAIL = {}


def _lk_ext(d):
    if "-DOKC_MGNORM=1" not in d and "-DOKC_MGNORM2=1" not in d:
        return _mg3_lk_ext_prev(d)
    if d in _MG3_FAIL:
        return None
    try:
        return _mg3_ext(d)
    except Exception as exc:  # (a failed fold build must not fail the check: the sweep skips it)
        _MG3_FAIL[d] = True
        print(f"mg3: build failed {d[-3:]}: {type(exc).__name__}: {str(exc)[-3000:]}", flush=True)
        return None


def _mg3_call(x, ids, tw, st, defs, ssp=None, pnw=None):
    M = x.shape[0]
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
    w = st["wmap"].get(defs, st["w"])
    if ssp is None:
        _lk_vj_ext(defs).okc_run(w, st["scratch"], x, ids, tw, out, st["ls"], 32, st["grid"])
    else:
        _mg3_ext(defs).okc_run_mg(w, st["scratch"], x, ids, tw, out, st["ls"], 32, st["grid"], ssp, pnw, MG3_EPS)
    return out


def _mg3_inputs(bs, seed, dev, pnw):
    data = _lk_gen(bs, seed, dev)
    x = data["hidden_states"].contiguous()
    ids = data["topk_ids"].to(torch.int32).contiguous().clone()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    xf = x.float()
    ssp = (xf * xf).view(bs, 128, 32).sum(-1).contiguous()  # (the pooler's per-CTA partials: 32 columns each)
    rs = torch.rsqrt((xf * xf).sum(-1, keepdim=True) / 4096 + MG3_EPS)  # rp: one pass over the row
    xn = ((xf * rs) * pnw).to(torch.bfloat16)
    # the kernel's order (the stable interface): ssp[t][0] + ... + ssp[t][127], one running FP32 sum
    a = ssp[:, 0].clone()
    for c in range(1, 128):
        a = a + ssp[:, c]
    rk = torch.rsqrt(a[:, None] / 4096 + MG3_EPS)
    xk = ((xf * rk) * pnw).to(torch.bfloat16)  # x' emulated (torch rsqrt for rsqrtf)
    if MG3_V2:  # (v2) the pooler's q = bf16(p_bf * nw); ssp from p_bf^2 as before
        x = (xf * pnw).to(torch.bfloat16).contiguous()
    return x, ids, tw, ssp, xn, xk


def _mg3_sweep(state, t0):
    import math
    lk = state["lk"]
    dev = lk["ls"].device
    kfn = lk["kfn"]
    g = torch.Generator(device=dev).manual_seed(991)
    pnw = (1.0 + (torch.randn(4096, generator=g, device=dev) * 0.1).to(torch.bfloat16).float()).contiguous()
    flush = torch.empty(64 * 2**20, dtype=torch.float32, device=dev).fill_(1.0)
    acc, us, err, xa = {}, {}, {}, {}
    med = lambda v: sorted(v)[len(v) // 2]
    xnd = {}
    sc2 = lk["scratch"][2]
    xa0 = (_lk_VJ_EMAX) * 4096
    xa1 = xa0 + _lk_VJ_XROWS * 4096
    for seed in range(MG3_SEEDS):
        if _mg3_time.time() - t0 > MG3_DEADLINE:
            print(f"mg3 sweep: out of time at seed {seed}", flush=True)
            break
        for bs in MG3_BS:
            ref, fold = ((kfn.get("mg3tr"), kfn.get("mg3t")) if bs <= 8 else (kfn.get("mg3mr"), kfn.get("mg3m")) if bs <= 16
                         else (kfn.get("mg3wr"), kfn.get("mg3w")))
            if ref is None or fold is None or fold in _MG3_FAIL:
                continue
            x, ids, tw, ssp, xn, xk = _mg3_inputs(bs, 8800 + 37 * seed + bs, dev, pnw)
            d = (xk.float() - xn.float()).abs()
            rel = d / xn.float().abs().clamp(min=1e-30)
            o = xnd.setdefault(bs, [0.0, 0.0, 0, 0])
            o[0] = max(o[0], float(d.max())); o[1] = max(o[1], float(rel[xn.float() != 0].max()) if bool((d > 0).any()) else 0.0)
            o[2] += int((d > 0).sum()); o[3] += d.numel()
            fold0 = None if (bs <= 8 or MG3_V2) else kfn.get("mg3m0") if bs <= 16 else kfn.get("mg3w0")
            if fold0 in _MG3_FAIL:
                fold0 = None
            names = ["ref", "refB", "fold"] + (["fold0"] if fold0 is not None else [])
            fns = [lambda: _mg3_call(xn, ids, tw, lk, ref), lambda: _mg3_call(xn, ids, tw, lk, ref),
                   lambda: _mg3_call(x, ids, tw, lk, fold, ssp, pnw)]
            if fold0 is not None:
                fns.append(lambda: _mg3_call(x, ids, tw, lk, fold0, ssp, pnw))
            touch = [lambda: xn.sum(), lambda: xn.sum(), lambda: (x.sum(), ssp.sum()), lambda: (x.sum(), ssp.sum())]
            outs = []
            for i, f in enumerate(fns):
                f()
                outs.append(f())
                torch.cuda.synchronize()
                if bs > 16 and i == 0 and not MG3_V2:
                    xr = sc2[xa0:xa1].clone()
                if bs > 16 and i == 2 and not MG3_V2:  # gathered x' vs xn rows (same routing: same positions; padding rows untouched)
                    xf_ = sc2[xa0:xa1].float()
                    xd = (xf_ - xr.float()).abs()
                    q = xa.setdefault(bs, [0, 0, 0.0, 0.0])
                    q[0] += int((xd > 0).sum()); q[1] += int((xr != 0).sum())
                    q[2] = max(q[2], float(xd.max()))
                    nz = xr.float() != 0
                    q[3] = max(q[3], float((xd[nz] / xr.float()[nz].abs()).max()) if bool(nz.any()) else 0.0)
                    del xf_, xd, nz
                    xfold = sc2[xa0:xa1].clone()
            ok_ = _mg3_call(xk, ids, tw, lk, ref)  # the production build fed the emulated x'
            ok_ = _mg3_call(xk, ids, tw, lk, ref)
            torch.cuda.synchronize()
            if bs > 16 and not MG3_V2:  # the kernel's x' vs the emulation: bitwise?
                q = xa.setdefault(bs, [0, 0, 0.0, 0.0])
                xa.setdefault((bs, "k"), [0])[0] += int((sc2[xa0:xa1] != xfold).sum())
                del xfold
            r0 = outs[0].float()
            rn = max(float(r0.norm()), 1e-30)
            for nm, ok in (("refB", outs[1]), ("fold", outs[2]), ("fold~refk", None)) + ((("fold0", outs[3]),) if fold0 is not None else ()):
                if ok is None:  # fold vs the production build on the emulated x'
                    e = err.setdefault((bs, nm), [0.0, True])
                    e[0] = max(e[0], float((outs[2].float() - ok_.float()).norm()) / max(float(ok_.float().norm()), 1e-30))
                    continue
                e = err.setdefault((bs, nm), [0.0, True])
                e[0] = max(e[0], float((ok.float() - r0).norm()) / rn)
                e[1] = e[1] and bool(torch.isfinite(ok.float()).all())
            graphs = []
            for f in fns:
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    f()
                torch.cuda.current_stream().wait_stream(s)
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    f()
                graphs.append(gr)
            n = len(graphs)
            med = lambda v: sorted(v)[len(v) // 2]
            for mode in ("cold", "warm"):  # warm: the inputs (x / xn, ssp) in L2 after the flush, as a pooler just wrote them
                tm = [[] for _ in range(n)]
                for r in range(MG3_REPS):
                    order = [(r + k) % n for k in range(n)]  # rotated slots
                    ev = []
                    for i in order:
                        flush.sum()
                        if mode == "warm":
                            touch[i]()
                        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        a.record()
                        graphs[i].replay()
                        b.record()
                        ev.append((i, a, b))
                    torch.cuda.synchronize()
                    for i, a, b in ev:
                        tm[i].append(a.elapsed_time(b) * 1000.0)
                for k in range(1, n):
                    acc.setdefault((bs, mode, names[k]), []).append(math.log(med([a / b for a, b in zip(tm[k], tm[0])])))
                    us.setdefault((bs, mode, names[k]), []).append(med(tm[k]) - med(tm[0]))
                us.setdefault((bs, mode, "ref"), []).append(med(tm[0]))
                if seed < 1:
                    print(f"mg3 bs{bs} s{seed} {mode}: " + " ".join(f"{names[k]} {med(tm[k]):.2f}" for k in range(n)) + " us", flush=True)
            del graphs, outs, fns
        torch.cuda.empty_cache()
    print(f"mg3 sweep: done at {_mg3_time.time() - t0:.0f}s", flush=True)
    for bs in MG3_BS:
        for mode in ("cold", "warm"):
            if (bs, mode, "ref") not in us:
                continue
            parts = [f"ref {med(us[(bs, mode, 'ref')]):.2f} us"]
            for nm in ("fold", "fold0", "refB"):
                v = acc.get((bs, mode, nm))
                if not v:
                    continue
                n = len(v)
                m = sum(v) / n
                sd = (sum((z - m) ** 2 for z in v) / max(n - 1, 1)) ** 0.5
                ci = 1.96 * sd / n ** 0.5
                parts.append(f"{nm}/ref={math.exp(m):.4f} [{math.exp(m - ci):.4f}, {math.exp(m + ci):.4f}] faster "
                             f"{sum(z < 0 for z in v)}/{n} (d {med(us[(bs, mode, nm)]):+.2f} us)")
            print(f"mg3 summary bs={bs} {mode}: " + "; ".join(parts), flush=True)
        if (bs, "fold") in err:
            print(f"mg3 err bs={bs} (max rel L2 vs ref on xn): fold {err[(bs, 'fold')][0]:.1e} refB {err[(bs, 'refB')][0]:.1e}"
                  + (f" fold0 {err[(bs, 'fold0')][0]:.1e}" if (bs, "fold0") in err else "")
                  + f"; fold vs ref on the emulated x' {err[(bs, 'fold~refk')][0]:.1e}; finite {err[(bs, 'fold')][1]}", flush=True)
    for bs, o in sorted(xnd.items()):
        print(f"mg3 x' (torch emulation of the kernel order) vs xn bs={bs}: max abs {o[0]:.3e} max rel {o[1]:.3e} "
              f"differing {o[2]}/{o[3]}", flush=True)
    for bs, q in sorted((k, v) for k, v in xa.items() if not isinstance(k, tuple)):
        print(f"mg3 main32 xA (+ xB) area fold vs ref(xn) bs={bs}: differing {q[0]} (of {q[1]} nonzero in the area), "
              f"max abs {q[2]:.3e} max rel {q[3]:.3e}; fold vs ref(emulated x'): differing {xa[(bs, 'k')][0]}", flush=True)


def prepare(weights):
    t0 = _mg3_time.time()
    state = _mg3_prepare_prev(weights)
    lk = state.get("lk")
    if MG3_SWEEP and lk is not None:
        try:
            _mg3_sweep(state, t0)
        except Exception as exc:
            print(f"mg3 sweep failed: {type(exc).__name__}: {str(exc)[:400]}", flush=True)
            if "CUDA" in str(exc) or "Accelerator" in type(exc).__name__:
                raise
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return state
MG3_V2 = True
_mg3_v2_kfn()
