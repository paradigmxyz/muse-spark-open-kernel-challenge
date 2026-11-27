# okc: problem=muse_moe_w4a16
# ------------------------------------------------------------------------------------------------- notices
# Portions of this file are derived works of public code licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0); the derived parts keep the upstream copyright notices:
#   * https://github.com/vjeux/okc-2026, Copyright (c) 2026 vjeux (the base of the MoE kernel source below);
#   * https://github.com/Madhavan113/kerneloptimizer, commit 2fe5a67, muse_decode_layer/submission.py (its embedded
#     MoE component, derived from vjeux/okc-2026), Modifications Copyright (c) 2026 Madhavan113;
#   * https://github.com/alygg77/okc-muse-spark-kernels, commit 6cae49a, kernels/muse_moe_w4a16.py (the KPERM3
#     K-permutation of the WGS copies, the x gather and the stage loop), Copyright 2026 alygg77.
# Derived parts: the M > 32 kernel source WSK_SRC (moe_wsk) and its host packers (_wsk_*); in the M <= 32 builds the
# E2M1 code bit placement (_bit_positions, _pack_words, dq4) follows the same upstream layout.
# Everything else (the M <= 32 builds of moe_fsk and their host code) is apNV's own work, Copyright (c) 2026 apNV,
# Apache-2.0. Its 6-bit scale code format (byte - 0x40, W + H packing) follows the apNV submissions sc6_all_n1 and
# clmk15; the packer and the decode here are our own.
#
# Modifications Copyright (c) 2026 apNV, same license. Statement of changes (Apache-2.0 section 4(b)):
#   * renamed to our scheme (macro prefix WSK_, namespace wsk, kernel moe_wsk, entry point launch_wsk, module
#     moe_wsk_<sha12>); built here only as the upstream's WGS build, for M > 32;
#   * 6-bit scale codes in the WGS copies (8,960-byte stage pieces; our packing, decode sc6_pair), with the KPERM3
#     K-permutation ported from alygg77/okc-muse-spark-kernels onto the upstream WGS copies, x gather and stage loop;
#   * proxy fences in the producer threads, after each acquire and before the TMA that refills a shared-memory
#     slot or loads xA / xB;
#   * empty stage ranges when a call has no local job; dev builds bound the grid barrier's spin;
#   * the per-call flags are left zeroed at the end of each call, by the last CTAs after their final pass;
#   * the token count, the local expert range and the grid can be compiled in (one build per scored M > 32);
#   * wired into this file's dispatch (M > 32 with 6-bit-exact scales; otherwise this file's own M > 32 build).
#
# NOTICE of Madhavan113/kerneloptimizer (reproduced as required by Apache-2.0 section 4(d)):
#   Open Kernel Challenge submissions in this repository (muse_attention_decode/submission.py,
#   muse_moe_w4a16/submission.py, muse_bf16_proj/submission.py, muse_decode_layer/submission.py, muse_prefill_layer/submission.py)
#   are derived works based on https://github.com/vjeux/okc-2026, Copyright (c) 2026 vjeux,
#   licensed under the Apache License, Version 2.0. Modifications Copyright (c) 2026 Madhavan113.
#   The previous original kernels are kept as */submission_ours.py (same license).
# NOTICE of alygg77/okc-muse-spark-kernels (the parts that pertain to this file):
#   Muse Spark Open Kernel Challenge (OKC) kernels - team alygg77
#   Copyright 2026 alygg77
#   This repository is licensed under the Apache License, Version 2.0 (see LICENSE).
#   Every kernel file here was submitted to the challenge, and by the challenge terms every
#   submission is licensed under the Apache License 2.0.
#   This product includes work from the following projects. Their notices are kept in the
#   headers of the kernel files that use them.
#   1. vjeux/okc-2026 - https://github.com/vjeux/okc-2026 (commit f35a41e)
#      Copyright vjeux. Licensed under the Apache License, Version 2.0.
#      It is the base of all five kernel files. kernels/muse_prefill_layer.py and
#      kernels/muse_attention_decode.py are vjeux's files, submitted unchanged with an
#      attribution header added.
# ----------------------------------------------------------------------------------------------------------
"""Muse Spark Open's routed experts (NVFP4 weights, BF16 activations) on H200 as one persistent kernel.

M > 32 (6-bit-exact scales): moe_wsk, the upstream WGS build (see the notices): a cost-weighted stream-K over 256-row
units of every local expert's token jobs on RS-wgmma, phase A (w13 + SwiGLU) then phase B (w2), a grid barrier and a
per-token final pass (post-expert RMSNorm, routing weights).

M <= 32: feature-sliced fused experts: every CTA takes a contiguous, cost-weighted range of (expert, 16-feature block)s.
It runs the gate/up GEMM over them (SwiGLU output kept in shared memory), then the down GEMM over the same
features (K = its features, all 4096 output rows), and adds its partial output into an FP32 buffer with
red.global.add, so no CTA waits on another until the end. One grid barrier, then a per-token pass applies
the post-expert RMSNorm and the routing weights and re-zeroes the buffer. Design notes: DESIGN.md.
"""

import concurrent.futures
import hashlib
from typing import TypedDict

import torch
from torch.utils.cpp_extension import load_inline

from nvfp4 import dequantize

H = I = 4096
NLOC = 32      # experts repacked: ep8's local experts 0-31
MAXM = 512     # tokens the kernel takes; more go to the PyTorch path
MCLS_M = (8, 32)  # one build per M class: M <= 8 (MCLS 1), M <= 32 (2), larger (3); kernel_fn picks by M


class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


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
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8], global expert ids (0-255)
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: Config


CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cstdint>
#if !defined(MCLS) || MCLS == 3
#include <type_traits>
#include <cstddef>
#endif

namespace {

#ifndef MCLS
#define MCLS 3  // M class of this build (1: M <= 8, 2: M <= 32, 3: larger); kernel_fn launches the class's build
#endif
#ifndef MFIX
#define MFIX 0   // the token count compiled in (prepare(): one build per scored M <= 32); 0: p.M
#endif
#ifndef EPFIX
#define EPFIX 0  // 1: the local experts are 0 .. 31, as constants (the only range kernel_fn sends here); 0: p.lo, p.nloc
#endif
#ifndef GFIX
#define GFIX 0   // the grid compiled in (prepare() knows the SM count); 0: gridDim.x
#endif
static_assert(MFIX == 0 || (MCLS == 1 ? MFIX <= 8 : MCLS == 2 ? MFIX > 8 && MFIX <= 32 : MFIX > 32), "MFIX: in the class");
#define PM (MFIX ? MFIX : p.M)
#define PLO (EPFIX ? 0 : p.lo)
#define PNLOC (EPFIX ? 32 : p.nloc)
#define GDIM (GFIX ? (unsigned)GFIX : gridDim.x)
#ifndef SC6
#define SC6 (MCLS != 1)  // skinny phase-A units come from a 6-bit-scale copy (prepare(): -DSC6=0 if the bytes do not allow it)
#endif
#ifndef STAMPS
#define STAMPS 0  // dev builds: per-CTA globaltimer stamps into p.dbg [CTA][16]
#endif
#ifndef NOGRID
#define NOGRID 0
#endif
#ifndef NOBRED
#define NOBRED 0  // dev: phase B without the reductions into y
#endif
#ifndef NOBCOMP
#define NOBCOMP 0  // dev: phase B without dequant + mma
#endif
#ifndef AFENCE
#define AFENCE 1  // r3: same proxy fence before phase A empty arrive
#endif
#ifndef ARRFENCE
#define ARRFENCE 1  // wf2_fv_stress fix (default on): 1 proxy fence / 2 data dependency before phase B's empty arrive
#endif
#ifndef KRMAX
#define KRMAX 2  // phase B: at most this many row chunks per stage
#endif
#ifndef NOACOMP
#define NOACOMP 0  // dev: phase A without dequant + mma
#endif
#ifndef WARMFIN
#define WARMFIN 1  // token-owning CTAs run the final pass once dry before the grid barrier (warm instruction cache)
#endif
#ifndef PSMALL
#define PSMALL 1   // M <= GROUP: plan_small
#endif
#ifndef OVS
#define OVS 48     // plan_small: cost of a job start for M <= OVSM (else OV)
#endif
#ifndef OVSM
#define OVSM GROUP  // (plan_small keeps OVS 48 for every M; plan_warp's OV is OVV)
#endif
#ifndef FOV0
#define FOV0 0     // plan_small: the first job carries no start cost
#endif

constexpr int HD = 4096, ID = 4096, NLOC = 32;
constexpr int NCW = 8, NCT = NCW * 32, NTH = NCT + 128, NWARP = NTH / 32;  // 2 consumer warpgroups + 1 producer warpgroup
constexpr int CREG = 224, PREG = 56;     // setmaxnreg: consumer / producer registers per thread
constexpr int NS = MCLS == 1 ? 3 : 4;     // ring stages (M <= 8: 3 measured faster than 4 and 2)
constexpr int UA = 36864;                 // A unit: 16 rows x 4096 K = 32 KB codes + 4 KB scales
constexpr int TB = 4608;                  // B tile: 512 rows x 16 K = 4 KB codes + 512 B scales
constexpr int FBS = 8;                    // B: tiles per stage (row chunks per stage x feature blocks per stage)
constexpr int PADB = 0;                   // B stage: no padding (W2 tiles are XOR-swizzled by block instead)
constexpr int SLOT = UA;
constexpr int ISTR = 65;                  // isf: uint2 per feature block (2 n-tiles x 32 lanes + 1 pad)
constexpr int GROUP = 16;                 // tokens per job (two n8 tiles)
constexpr int MAXM = 512, MAXE = MAXM * 8, MAXJ = NLOC + MAXE / GROUP;
constexpr int NBLK = ID / 16;             // feature blocks per expert
#if SC6
// one-tile segments' phase-A units, after the 8-bit copies in wA: 35,840 B (32 KB codes + 2 KB W + 1 KB H scale words)
constexpr int UA6 = 35840;
constexpr size_t WA6_OFF = (size_t)NLOC * 512 * UA;
#endif
constexpr int SEGB = 64;                  // feature blocks per segment (inter fragments in smem)
constexpr int MAXSEG = 32;
constexpr int TLC = 1024, TLP = 768, TLH = 768, TLN = TLC + TLP + TLH, TLCAP = TLN + 4;  // TIMELINE log, u32 per CTA
constexpr int NRB = 2;                    // phase-A partial-sum buffers
#ifndef CB2V
#define CB2V 17
#endif
#ifndef OVV
#define OVV 40
#endif
#ifndef OVT
#define OVT 32
#endif
#ifndef CBFV
#define CBFV 15
#endif
#ifndef SKEWG
#define SKEWG 1  // plan: v16 capacities when the piece CTAs' priced tails hold < 3/4 of the skinny work
#endif
constexpr unsigned CB1 = 12, CB2 = CB2V;  // cost of one feature block with 1 / 2 n8 tiles
constexpr unsigned CBF = CBFV;            // ... with 2 n8 tiles, in a hot expert (lockstep pieces)
constexpr unsigned OV = OVV;              // cost of starting a (skinny) job inside a CTA's range
constexpr unsigned OVF = OVT;             // cost of a hot-expert CTA's skinny tail segment
// plan_warp's block costs depend on the load (the two-tile / one-tile ratio falls as DRAM saturates): three sets by M
#ifndef PLM1
#define PLM1 64
#endif
#ifndef PLM2
#define PLM2 192
#endif
#ifndef CB2_1
#define CB2_1 18
#endif
#ifndef CBF_1
#define CBF_1 17
#endif
#ifndef OVT_1
#define OVT_1 32
#endif
#ifndef CB2_2
#define CB2_2 15
#endif
#ifndef CBF_2
#define CBF_2 15
#endif
#ifndef OVT_2
#define OVT_2 0
#endif
#ifndef CB2_3
#define CB2_3 15
#endif
#ifndef CBF_3
#define CBF_3 15
#endif
#ifndef OVT_3
#define OVT_3 0
#endif
#ifndef CB2S
#define CB2S 17  // plan_small: two-tile block cost (19 fits normal bs16, loses on skewed bs16)
#endif

#if MCLS == 3
// ------------------------------------------------------------------ fat CTAs (M > 32): constants
#ifndef FATMIN
#define FATMIN 16   // experts with more tokens than this run on the fat CTAs [0, kf)
#endif
#ifndef FATFT
#define FATFT 64    // tokens per fat job, at most (an expert's routes split into near-equal jobs)
#endif
#ifndef CF16
#define CF16 17     // plan: cost of one fat block (16 features = 2 A + 1 B stages of 36 KB), <= 16 tokens (CB1 = 12)
#endif
#ifndef CF32
#define CF32 18     // ... 17-32 tokens
#endif
#ifndef CF64
#define CF64 25     // ... 33-64 tokens
#endif
#ifndef FS16
#define FS16 25     // stream-K: relative cost of one fat stage with <= 16 / 32 / 64 tokens
#endif
#ifndef FS32
#define FS32 27
#endif
#ifndef FS64
#define FS64 37
#endif
#ifndef ALLFAT
#define ALLFAT 9    // fat cost above ALLFAT / 10 of the total: every expert's jobs go fat on all CTAs
#endif
constexpr int FSL = 3;                      // fat weight ring slots (S.ring[0..2])
constexpr int FNX = 4, FXS = 16384;         // fat x ring: 4 slots of 16 KB from S.ring[3] (an N 64 stage takes two)
constexpr int FSLOTS = 160;                 // fixup slots per phase (one per CTA, >= grid)
constexpr int FIXW = 2 * 8 * 512;           // fixup floats per (slot, warpgroup): [m-tile 2][n-tile 8][thread 128][4]
constexpr int XROWS = MAXE + 8 * MAXJ;      // padded x rows of all fat jobs, upper bound
// fat scratch p.fsc (bytes): counters (int) [xready MAXJ][doneA MAXJ x 16][fixup counts 2 x FSLOTS x 2], fixup floats
// [2][FSLOTS][2][FIXW], then xA and xB (bf16 [XROWS][4096] each, per job [stage 16][n-tile][32 k8][8 rows][8])
constexpr int FC_DONE = MAXJ, FC_FIX = MAXJ * 17, FC_N = MAXJ * 17 + 2 * FSLOTS * 2;
constexpr size_t FSC_FIX = ((size_t)FC_N * 4 + 255) / 256 * 256;
constexpr size_t FSC_XA = FSC_FIX + (size_t)2 * FSLOTS * 2 * FIXW * 4;
constexpr size_t FSC_XB = FSC_XA + (size_t)XROWS * HD * 2;
constexpr size_t WF_B = (size_t)NLOC * 512 * UA;  // p.wF: fat w13 copies [32][32 units][16][36 KB], then fat w2 [32][16][16][36 KB]
__device__ __forceinline__ unsigned fblk_cost(int t) { return t <= 16 ? CF16 : t <= 32 ? CF32 : CF64; }
__device__ __forceinline__ unsigned fst_cost(int t) { return t <= 16 ? FS16 : t <= 32 ? FS32 : FS64; }
#endif

struct __align__(16) Smem {
  unsigned char ring[NS][SLOT];
  uint2 isf[SEGB * ISTR];                 // the segment's inter as mma B fragments [block (stride ISTR)][n-tile][lane]
  float red[NRB][NCW][32][8];             // phase-A partial sums, handed to the helper warp
  unsigned long long full[NS], empty[NS], redf[NRB], rede[NRB], isfb;
  float fin[NCW][8];
  int wc[NWARP][NLOC];
  int cnt[NLOC], off[NLOC];
  int jE[MAXJ], jS[MAXJ], jC[MAXJ];       // jobs: expert, first entry, tokens
  int njobs, nseg;
#if MCLS == 1
  int pe, pb0, pn;                        // pre-issued units: expert, first feature block, count (early_issue)
  float* ybp;                             // this call's y buffer (Y0 / Y1, alternating per M <= 8 call)
  unsigned c1;                            // M <= 8 calls before this one (bar[1])
  unsigned ptg; int pgo;                  // finish1's barrier target / released flag (four pollers)
#endif
#if MCLS == 3
  int fatcta, kf, nfj;                    // this CTA runs fat work; fat CTAs [0, kf); fat jobs
  int fr[4];                              // this CTA's fat stage ranges: phase A [fr0, fr1), phase B [fr2, fr3)
  int fE[MAXJ], fS[MAXJ], fC[MAXJ], frow[MAXJ + 1];  // fat jobs: expert, first route entry, tokens, padded x row
  unsigned fcA[MAXJ + 1], fcB[MAXJ + 1];  // stream-K cost prefix over the fat jobs, phase A / B
  unsigned long long xfull[FNX], xempty[FNX];  // fat x ring (from S.ring[3])
  int fxs;                                // x slots per stage: 2 if this CTA's ranges touch a job of > 32 tokens
  unsigned long long bord[16];            // phase-B piece k's stage order (nibbles), from the weights producer
  int btag[16];                           // k + 1 once bord[k & 15] is written
#endif
  int sJ[MAXSEG], sB0[MAXSEG], sB1[MAXSEG];  // this CTA's segments: job, feature blocks [b0, b1)
#if TIMELINE
  unsigned tl[TLN];                       // TIMELINE: event log (consumer | producer | helper)
  unsigned tlsync[4];
  int tln[3];
#endif
  short ent[MAXE];                        // local routes (token * 8 + slot) sorted by expert, then route
  signed char eid[MAXE];                  // each route's local expert (-1: not local)
};

struct Params {
  const __nv_bfloat16* x; const int* ids; const float* tw;
  const unsigned char* wA; const unsigned char* wB;
  const float* gs13; const float* gs2; const __nv_bfloat16* pnw;
  float* ybuf; __nv_bfloat16* out; unsigned* bar;
  unsigned long long* dbg;
  int M, lo, nloc;
#if MCLS == 3
  const unsigned char* wF; unsigned char* fsc;  // fat weight copies (WF_B); fat scratch (FSC_*)
#endif
};

__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}
#define STAMP(k) do { if (STAMPS && p.dbg) p.dbg[blockIdx.x * 16 + (k)] = gtime(); } while (0)
#if MCLS == 3
#define XST(k) do { if (STAMPS && p.dbg) p.dbg[GDIM * 24 + blockIdx.x * 8 + (k)] = gtime(); } while (0)
#endif
#ifndef TIMELINE
#define TIMELINE 0  // dev builds: per-CTA event log in p.dbg (dev/smtl.py)
#endif
__device__ __forceinline__ unsigned tl_clock() {
  unsigned t;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(t));  // (no memory clobber: it would block the loop scheduling)
  return t;
}
__device__ __forceinline__ unsigned tl_gtime() {
  unsigned t;
  asm volatile("mov.u32 %0, %%globaltimer_lo;" : "=r"(t)::"memory");
  return t;
}
#if TIMELINE
#define TL_PUT(buf, base, cap, n, code) do { if ((n) < (cap)) (buf)[(base) + (n)++] = (tl_clock() & 0xFFFFFFu) | ((unsigned)(code) << 24); } while (0)
#define TLC_(code, arg) do { if (threadIdx.x == 0) TL_PUT(S.tl, 0, TLC, S.tln[0], code); } while (0)
#define TLP_(code, arg) TL_PUT(S.tl, TLC, TLP, tlp, code)
#define TLH_(code, arg) do { if ((threadIdx.x & 31) == 0) TL_PUT(S.tl, TLC + TLP, TLH, tlh, code); } while (0)
#else
#define TLC_(code, arg) do {} while (0)
#define TLP_(code, arg) do {} while (0)
#define TLH_(code, arg) do {} while (0)
#endif

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(unsigned long long* b, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(n));
}
__device__ __forceinline__ void mbar_wait(unsigned long long* b, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
               ::"r"(smem_u32(b)), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_arrive(unsigned long long* b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(b)) : "memory");
}
// weights stream through L2 once: evict-first, so they don't evict code, x or y (the evict-first L2 policy)
__device__ __forceinline__ void tma_copy(void* dst, const void* src, uint32_t bytes, unsigned long long* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(0x12F0000000000000ull) : "memory");
}
__device__ __forceinline__ void tma_load(void* dst, const void* src, uint32_t bytes, unsigned long long* bar) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
  tma_copy(dst, src, bytes, bar);
}
__device__ __forceinline__ void cbar() { asm volatile("bar.sync 1, %0;" ::"n"(NCT) : "memory"); }
template <int N> __device__ __forceinline__ void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(N)); }
template <int N> __device__ __forceinline__ void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(N)); }

__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// One word of 8 E2M1 codes -> the 4 bf16x2 A-fragment registers, values e2m1 * 2^-126 (bit placement; prepare()
// pre-places each code's bits, see _pack_words): the upstream non-DQ7 layout (see the notices).
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_r(q, q, 6) & M;
  r2 = __funnelshift_r(q, q, 10) & M;
  r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
}
// Two E4M3 scale bytes of `word` (selected by sel = 0x4040 | lo | hi << 8) -> bf16x2 (s_lo, s_hi) * 2^64.
// Exact for positive normal bytes 0x08..0x7E (prepare() checks).
__device__ __forceinline__ uint32_t scale_pair(uint32_t word, uint32_t sel) {
  return __byte_perm(word, 0u, sel) * 16u + 0x5C005C00u;
}
#if SC6
// the scale pair js (rows g, g + 8) of four 6-bit pairs packed in W (32 bits) and H (16 bits):
// W = l0 | h0 << 16 | l1 << 6 | h1 << 22 | (l2 & 15) << 12 | (h2 & 15) << 28, H = l3 | h3 << 8 | (l2 >> 4) << 6 |
// (h2 >> 4) << 14; = scale_pair of the bytes 0x40 + code (code * 16 + 0x6000 per bf16 half)
__device__ __forceinline__ uint32_t sc6_pair(uint32_t W, uint32_t H, int js) {
  return js == 0 ? (W & 0x003F003Fu) * 16u + 0x60006000u
       : js == 1 ? (((W >> 2) & 0x03F003F0u) | 0x60006000u)
       : js == 2 ? (((W >> 8) & 0x00F000F0u) | (((H & 0xC0C0u) * 0x0404u) & 0x03000300u) | 0x60006000u)
                 : ((((H & 0x3F3Fu) * 0x1010u) & 0x03F003F0u) | 0x60006000u);
}
#endif
__device__ __forceinline__ void red_v4(float* y, const float4& v) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(y), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t pick(const uint4& a, int i) {
  return i == 0 ? a.x : i == 1 ? a.y : i == 2 ? a.z : a.w;
}

// ------------------------------------------------------------------ routing and this CTA's plan (every CTA)
// Phase B stage shape: KR row chunks (512 rows each) x up to FBS / KR feature blocks, so short segments still
// stream ~36 KB stages. More row chunks per stage cost accumulator registers (4 KR m16 tiles per warp).
#ifndef KR1T
#define KR1T 4  // phase B, one n-tile: row chunks per stage (8: one row group, one feature block per stage)
#endif
// fixed shapes: KR1T for one n-tile; 2 for two (ties with KR 1 at nb % 8 in {0, 5, 6, 7}, else fewer stages)
__device__ __forceinline__ int b_rows(int nb, int T) { return T > 8 ? 2 : KR1T; }

__device__ __forceinline__ unsigned wsum(unsigned v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
__device__ __forceinline__ unsigned wexcl(unsigned v) {  // exclusive prefix sum over the warp's lanes
  const int lane = threadIdx.x & 31;
  unsigned x = v;
  for (int d = 1; d < 32; d <<= 1) { const unsigned y = __shfl_up_sync(0xffffffffu, x, d); if (lane >= d) x += y; }
  return x - v;
}

// This CTA's segments, computed by warp 0 with one lane per expert (cnt = its local routes); every CTA derives
// the same global plan. Hot experts (more than GROUP tokens, several jobs) go first, in lockstep: piece pc of the
// expert's feature blocks goes to consecutive CTAs, one per job, so they stream the same weights together.
// Skinny jobs then fill each CTA's remaining capacity in order (cost-weighted contiguous ranges, OV per job start).
__device__ void plan_warp(Smem& S, int cnt, int M) {
  const int lane = threadIdx.x & 31, G = GDIM, me = blockIdx.x;
  const unsigned CB2 = M <= PLM1 ? CB2_1 : M <= PLM2 ? CB2_2 : CB2_3;  // (shadow the namespace constants)
  const unsigned CBF = M <= PLM1 ? CBF_1 : M <= PLM2 ? CBF_2 : CBF_3;
  const unsigned OVF = M <= PLM1 ? OVT_1 : M <= PLM2 ? OVT_2 : OVT_3;
  const int ng = (cnt + GROUP - 1) / GROUP;
  const unsigned jb = wexcl(ng);
  const bool fat = ng >= 2;
  const unsigned c2 = fat ? CBF : CB2;                            // a two-tile block: hot expert / skinny job
  const unsigned cbl = cnt - GROUP * (ng - 1) > 8 ? c2 : CB1;     // the last job's cost per block
  const unsigned cbs = ng ? (ng - 1) * c2 + cbl : 0u;             // all of the expert's jobs, per block
  // lockstep if the hot experts' pieces fit one per CTA (pieces carry no OV: each starts a CTA's range)
  const unsigned CL = wsum(NBLK * cbs + (fat ? 0u : ng * OV)), shareL = (CL + G - 1) / G;
  const unsigned PL = fat ? (NBLK * c2 + shareL - c2 - 1) / (shareL - c2) : 0u;
  const unsigned npT = wsum(PL * ng);
  const bool lock = npT > 0 && npT <= (unsigned)G, lf = lock && fat;
  const unsigned C = lock ? CL : wsum(NBLK * cbs + ng * OV), share = (C + G - 1) / G;
  const unsigned P = lf ? PL : 0u, np = P * ng, kb = wexcl(np);
  // capacity used by this expert's pieces on CTAs before me: R pieces (r = pc * ng + g), none above share
  // A piece's CTA takes skinny work after it only as a second segment priced OVF: capacity share - piece - OVF
  // (none if negative). capB / capF: those capacities on this expert's piece CTAs before me / in all (closed form
  // over the piece columns: NBLK / P or one more block wide). capBo: the unpriced version (fallback).
  auto tail = [&](unsigned w, unsigned cb) -> unsigned { const unsigned c = w * cb + OVF; return share > c ? share - c : 0u; };
  unsigned capB = 0, capBo = 0, capF = 0, myFat = 0, myTail = share;
  int fj = -1, f0 = 0, f1 = 0;
  if (lf) {
    const unsigned R = me > (int)kb ? min(np, (unsigned)me - kb) : 0u;
    const unsigned PC = R / ng, gr = R - PC * ng;
    const unsigned W = NBLK * (PC + 1) / P - NBLK * PC / P;
    capBo = R * share - (NBLK * PC / P * cbs + W * gr * c2);
    const unsigned Wl = NBLK / P;
    const unsigned colL = (ng - 1) * tail(Wl, c2) + tail(Wl, cbl), colH = (ng - 1) * tail(Wl + 1, c2) + tail(Wl + 1, cbl);
    const unsigned nwB = NBLK * PC / P - PC * Wl, nwA = NBLK - P * Wl;  // wide columns before me / in all
    capB = (PC - nwB) * colL + nwB * colH + gr * tail(W, c2);
    capF = (P - nwA) * colL + nwA * colH;
    if ((unsigned)me >= kb && (unsigned)me < kb + np) {
      const unsigned cb = (int)gr == ng - 1 ? cbl : c2;
      fj = jb + gr; f0 = NBLK * PC / P; f1 = f0 + W; myFat = W * cb; myTail = tail(W, cb);
    }
  }
  capB = wsum(capB); capBo = wsum(capBo); capF = wsum(capF);
  const unsigned own = __ballot_sync(0xffffffffu, fj >= 0);
  if (own) {
    const int src = __ffs(own) - 1;
    fj = __shfl_sync(0xffffffffu, fj, src); f0 = __shfl_sync(0xffffffffu, f0, src);
    f1 = __shfl_sync(0xffffffffu, f1, src); myFat = __shfl_sync(0xffffffffu, myFat, src);
    myTail = __shfl_sync(0xffffffffu, myTail, src);
  }
  const unsigned kf = lock ? npT : 0u;  // CTAs from kf on have no hot-expert piece: full capacity
  const unsigned Cf = lock ? wsum(lf ? NBLK * cbs : 0u) : 0u;
  const unsigned Cs = C - Cf;
  unsigned capTot = (G - kf) * share + capF, myCap = myTail;
  // every CTA has a piece (no tails), or the tails cannot hold the skinny work (skewed routings): v16 capacities
  if (capTot == 0 || (SKEWG && capTot * 4 < Cs * 3)) { capB = capBo; capTot = G * share - Cf; myCap = share - myFat; }
  if ((unsigned)me > kf) capB += ((unsigned)me - kf) * share;
  unsigned lo = 0, hi = 0;
  if (capTot > 0) {
    lo = (unsigned)((float)Cs * ((float)capB / (float)capTot));
    hi = me == G - 1 ? Cs : (unsigned)((float)Cs * ((float)(capB + myCap) / (float)capTot));
    lo = min(lo, Cs); hi = min(hi, Cs);
  }
  // skinny segments of this lane's jobs: count, then write after the fat piece and the lower lanes' segments
  const int nfat = own ? (f1 - f0 + SEGB - 1) / SEGB : 0;
  const unsigned J0 = wexcl(lf ? 0u : NBLK * cbs + ng * OV);
  int n = 0;
  for (int pass = 0; pass < 2; ++pass) {
    int idx = pass ? nfat + (int)wexcl((unsigned)n) : 0;
    unsigned Jc = J0;
    if (!lf)
      for (int q = 0; q < ng && Jc < hi; ++q) {
        const unsigned cb = q == ng - 1 ? cbl : c2, span = cb * NBLK + OV, J1 = Jc + OV;  // blocks start at J1
        if (Jc + span > lo && hi > J1) {
          const int b0 = lo > J1 ? (int)((lo - J1 + cb - 1) / cb) : 0;
          const int b1 = hi - Jc >= span ? NBLK : (int)((hi - J1 + cb - 1) / cb);
          for (int b = b0; b < b1; b += SEGB, ++idx) {
            if (!pass) ++n;
            else if (idx < MAXSEG) { S.sJ[idx] = jb + q; S.sB0[idx] = b; S.sB1[idx] = min(b1, b + SEGB); }
          }
        }
        Jc += span;
      }
  }
  if (lane == 0)
    for (int i = 0; i < nfat && i < MAXSEG; ++i) { S.sJ[i] = fj; S.sB0[i] = f0 + i * SEGB; S.sB1[i] = min(f1, f0 + (i + 1) * SEGB); }
  const int tot = nfat + (int)wsum((unsigned)n);
  if (lane == 0) S.nseg = min(tot, MAXSEG);
}

#if MCLS == 1
#ifndef OWND
#define OWND 2  // owner CTAs' share of plan_small's range: 1 - OWND / 16 of the others'
#endif
// plan_small's cost range of CTA me when the M owner CTAs (t < M) weigh 1 - OWND / 16 (also route1's guess)
__device__ __forceinline__ void small_range(unsigned C, int me, int G, int M, unsigned& lo, unsigned& hi) {
  const float d = OWND * (1.f / 16.f), rW = __frcp_rn((float)G - d * (float)M);
  lo = (unsigned)((float)C * (((float)me - d * (float)min(me, M)) * rW));
  hi = me == G - 1 ? C : (unsigned)((float)C * (((float)(me + 1) - d * (float)min(me + 1, M)) * rW));
}
#endif
// M <= GROUP: every expert with local routes is one job (at most GROUP tokens) and nothing runs in lockstep. CTA me
// takes cost range [C me / G, C (me + 1) / G) of the jobs in expert order; a job costs cb per feature block plus ov
// for its start, except the first (it starts CTA 0's range, so it adds no segment). Lane = expert, cnt = its routes.
__device__ void plan_small(Smem& S, int cnt, int M) {
  const int lane = threadIdx.x & 31, G = GDIM, me = blockIdx.x;
  constexpr unsigned CB2 = CB2S;
  const unsigned has = __ballot_sync(0xffffffffu, cnt > 0);
  const bool two = cnt > 8;
  const unsigned ov = (FOV0 && lane == __ffs(has) - 1) ? 0u : (M <= OVSM ? (unsigned)OVS : OV);
  const unsigned span = cnt ? (two ? CB2 : CB1) * NBLK + ov : 0u;
  const unsigned J0 = wexcl(span), C = __shfl_sync(0xffffffffu, J0 + span, 31);
#if MCLS == 1
  unsigned lo, hi;
  small_range(C, me, G, M, lo, hi);
#else
  const float fC = (float)C, rG = __frcp_rn((float)G);
  const unsigned lo = (unsigned)(fC * ((float)me * rG));
  const unsigned hi = me == G - 1 ? C : (unsigned)(fC * ((float)(me + 1) * rG));
#endif
  const unsigned J1 = J0 + ov;  // the job's blocks start here
  int b0 = 0, b1 = 0;
  if (cnt && J0 + span > lo && hi > J1) {
    const unsigned d0 = lo > J1 ? lo - J1 : 0u, d1 = hi - J1;
    b0 = (int)(two ? (d0 + CB2 - 1) / CB2 : (d0 + CB1 - 1) / CB1);
    b1 = hi - J0 >= span ? NBLK : (int)(two ? (d1 + CB2 - 1) / CB2 : (d1 + CB1 - 1) / CB1);
  }
  const int n = b1 > b0 ? (b1 - b0 + SEGB - 1) / SEGB : 0;
  const int j = (int)wexcl(cnt > 0 ? 1u : 0u);  // the expert's job (route() numbers them the same way)
  int idx = (int)wexcl((unsigned)n);
  for (int b = b0; b < b1; b += SEGB, ++idx)
    if (idx < MAXSEG) { S.sJ[idx] = j; S.sB0[idx] = b; S.sB1[idx] = min(b1, b + SEGB); }
  const int tot = (int)wsum((unsigned)n);
  if (lane == 0) S.nseg = min(tot, MAXSEG);
}

#if MCLS == 3
// stage at stream-K cost position x of phase pb: the stage whose cost interval holds x
__device__ __forceinline__ int fat_stage_at(const Smem& S, int pb, unsigned x) {
  const unsigned* pre = pb ? S.fcB : S.fcA;
  int lo = 0, hi = S.nfj;  // last job with prefix <= x
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (pre[mid] <= x) lo = mid; else hi = mid; }
  return (lo << (pb ? 8 : 9)) + (int)((x - pre[lo]) / fst_cost(S.fC[lo]));
}
// first stage of fat CTA i's range in phase pb (i = kf: the end); all 32-bit (no 64-bit divide routine)
__device__ __forceinline__ int fat_bnd(const Smem& S, int pb, int i) {
  const int kf = S.kf, nfj = S.nfj;
  if (i <= 0 || nfj == 0) return 0;
  if (i >= kf) return nfj << (pb ? 8 : 9);
  const unsigned tot = (pb ? S.fcB : S.fcA)[nfj];
  return fat_stage_at(S, pb, tot * (unsigned)i / (unsigned)kf);
}
// the fat CTA whose range holds stage s (largest c with fat_bnd(c) <= s)
__device__ __forceinline__ int fat_cta_of(const Smem& S, int pb, int s) {
  int lo = 0, hi = S.kf;
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if (fat_bnd(S, pb, mid) <= s) lo = mid; else hi = mid; }
  return lo;
}
// phase A runs a CTA's trailing partial unit first: its share (holding stage 0) is then long done when the next CTA,
// holding the unit's last stage, finishes the unit. Returns where the first sub-range starts: [sp, g1) then [g0, sp).
__device__ __forceinline__ int fat_split(int pb, int g0, int g1) {
  const int ue = ((g1 - 1) >> 4) << 4;
  return (pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
// The M > 32 plan (warp 0, lane = expert, cnt = its local routes). Experts with more than FATMIN routes become fat
// jobs (ceil(cnt / FATFT) near-equal jobs, in expert order) on the fat CTAs [0, kf), stream-K over their stage
// sequence; the others stay v20 skinny jobs (route()'s numbering), contiguous cost-weighted ranges over CTAs [kf, G).
// kf minimizes max(F / kf, S / (G - kf)). Every CTA computes the same plan. If a skinny CTA could exceed MAXSEG
// segments (a bound, checked against the real counts by dev/wf4_fat_plan.py) or the fat cost is above ALLFAT / 10 of
// the total, every expert's jobs go fat on all CTAs. Never truncated at MAXSEG.
__device__ void plan_mix(Smem& S, int cnt, int M) {
  const int lane = threadIdx.x & 31, G = GDIM, me = blockIdx.x;
  const unsigned CB2 = M <= PLM1 ? CB2_1 : M <= PLM2 ? CB2_2 : CB2_3;
  int nj = 0, kf = 0;
  unsigned sc = 0, Sc = 0;
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    const bool af = pass == 1;
    const bool fe = af ? cnt > 0 : cnt > FATMIN;
    nj = fe ? (cnt + FATFT - 1) / FATFT : 0;
    unsigned fc = 0;
    for (int q = 0; q < nj; ++q) fc += NBLK * fblk_cost((q + 1) * cnt / nj - q * cnt / nj);
    sc = (!fe && cnt > 0) ? NBLK * (cnt > 8 ? CB2 : CB1) + OV : 0u;
    const unsigned Fc = wsum(fc);
    Sc = wsum(sc);
    if (Sc == 0) kf = Fc ? G : 0;
    else if (Fc == 0) kf = 0;
    else {
      const float fF = (float)Fc, fS = (float)Sc;
      const int k0 = max(1, min(G - 1, (int)((float)G * fF / (fF + fS))));
      const int k1 = min(G - 1, k0 + 1);
      kf = fmaxf(fF / (float)k1, fS / (float)(G - k1)) < fmaxf(fF / (float)k0, fS / (float)(G - k0)) ? k1 : k0;
    }
    if (af || kf == G || Sc == 0) break;
    const unsigned share = (Sc + (unsigned)(G - kf) - 1u) / (unsigned)(G - kf);
    const unsigned bound = 2u * (share / (NBLK * CB1 + OV) + 2u) + share / (CB1 * SEGB) + 1u;
    if (bound <= MAXSEG && (unsigned long long)Fc * 10ull <= (unsigned long long)(Fc + Sc) * ALLFAT) break;
  }
  // fat jobs of this lane's expert
  const int off = (int)wexcl((unsigned)cnt);
  const int fj0 = (int)wexcl((unsigned)nj);
  int pr = 0;
  unsigned ca = 0, cbb = 0;
  for (int q = 0; q < nj; ++q) {
    const int tq = (q + 1) * cnt / nj - q * cnt / nj;
    pr += (tq + 7) & ~7; ca += 512u * fst_cost(tq); cbb += 256u * fst_cost(tq);
  }
  int rb = (int)wexcl((unsigned)pr);
  unsigned ab = wexcl(ca), bb = wexcl(cbb);
  for (int q = 0; q < nj; ++q) {
    const int a0 = q * cnt / nj, tq = (q + 1) * cnt / nj - a0;
    S.fE[fj0 + q] = lane; S.fS[fj0 + q] = off + a0; S.fC[fj0 + q] = tq;
    S.frow[fj0 + q] = rb; S.fcA[fj0 + q] = ab; S.fcB[fj0 + q] = bb;
    rb += (tq + 7) & ~7; ab += 512u * fst_cost(tq); bb += 256u * fst_cost(tq);
  }
  const int nfj = (int)wsum((unsigned)nj);
  if (lane == 31) { S.nfj = nfj; S.frow[nfj] = rb; S.fcA[nfj] = ab; S.fcB[nfj] = bb; S.kf = kf; S.fatcta = me < kf; }
  __syncwarp();
  if (me < kf) {  // fat CTA: its stage ranges
    if (lane == 0) {
      S.fr[0] = fat_bnd(S, 0, me); S.fr[1] = fat_bnd(S, 0, me + 1);
      S.fr[2] = fat_bnd(S, 1, me); S.fr[3] = fat_bnd(S, 1, me + 1);
      S.nseg = 0;
      int w = 0;  // a job of more than 32 tokens in either range: two 16 KB x slots per stage
      if (S.fr[1] > S.fr[0]) for (int j = S.fr[0] >> 9; j <= (S.fr[1] - 1) >> 9; ++j) w |= S.fC[j] > 32;
      if (S.fr[3] > S.fr[2]) for (int j = S.fr[2] >> 8; j <= (S.fr[3] - 1) >> 8; ++j) w |= S.fC[j] > 32;
      S.fxs = w ? 2 : 1;
    }
    return;
  }
  // skinny CTA: contiguous cost range [lo, hi) of the skinny jobs over CTAs [kf, G) (v20's plan_warp, no pieces)
  const unsigned Gs = (unsigned)(G - kf), ms = (unsigned)(me - kf);
  const unsigned lo = Sc * ms / Gs, hi = ms == Gs - 1u ? Sc : Sc * (ms + 1u) / Gs;
  const unsigned J0 = wexcl(sc);
  const int jb = (int)wexcl((unsigned)((cnt + GROUP - 1) / GROUP));  // route()'s job of this expert
  const unsigned cb = cnt > 8 ? CB2 : CB1;
  int b0 = 0, b1 = 0;
  if (sc && J0 + sc > lo && hi > J0 + OV) {
    const unsigned J1 = J0 + OV;  // blocks start here
    b0 = lo > J1 ? (int)((lo - J1 + cb - 1) / cb) : 0;
    b1 = hi - J0 >= sc ? NBLK : (int)((hi - J1 + cb - 1) / cb);
  }
  const int n = b1 > b0 ? (b1 - b0 + SEGB - 1) / SEGB : 0;
  int idx = (int)wexcl((unsigned)n);
  for (int b = b0; b < b1; b += SEGB, ++idx)
    if (idx < MAXSEG) { S.sJ[idx] = jb; S.sB0[idx] = b; S.sB1[idx] = min(b1, b + SEGB); }
  const int tot = (int)wsum((unsigned)n);
  if (lane == 0) S.nseg = tot;  // (<= MAXSEG by the bound above)
}
#endif

// Routing, part 1 (all warps): local routes per expert, jobs, and this CTA's plan (warp 0).
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int E = PM * 8;
  const int CH = (E + NWARP * 32 - 1) / (NWARP * 32) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
#if MCLS == 1
  int* idsm = reinterpret_cast<int*>(&S.red[0][0][0][0]);  // all topk_ids (the ring is already being filled)
#else
  int* idsm = reinterpret_cast<int*>(&S.ring[0][0]);  // all topk_ids, one cp.async round trip (ring idle until now)
#endif
  for (int i = tid; i < E / 4; i += NTH)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(idsm + 4 * i)), "l"(p.ids + 4 * i) : "memory");
  for (int i = tid; i < NWARP * NLOC; i += NTH) (&S.wc[0][0])[i] = 0;
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
#if MCLS == 3
  if (tid == 0) XST(0);
#endif
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    int e = -1;
    if (i < i1) { const int v = idsm[i] - PLO; e = (v >= 0 && v < PNLOC) ? v : -1; S.eid[i] = (signed char)e; }
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
  __syncthreads();
#if MCLS == 3
  if (tid == 0) XST(1);
#endif
  if (warp == 0) {
    int c[NWARP], tot = 0;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) { c[w] = lane < PNLOC ? S.wc[w][lane] : 0; tot += c[w]; }
    const int off = (int)wexcl((unsigned)tot);
    S.cnt[lane] = tot; S.off[lane] = off;
    int o2 = off;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }
    const int ng = (tot + GROUP - 1) / GROUP;
    const int j0 = (int)wexcl((unsigned)ng);
    for (int q = 0; q < ng; ++q) { S.jE[j0 + q] = lane; S.jS[j0 + q] = off + q * GROUP; S.jC[j0 + q] = min(GROUP, tot - q * GROUP); }
    if (lane == 31) S.njobs = j0 + ng;
#if MCLS == 3
    plan_mix(S, tot, PM);
#else
    if (PSMALL && PM <= GROUP && __all_sync(0xffffffffu, tot <= GROUP)) plan_small(S, tot, PM);
    else plan_warp(S, tot, PM);
#endif
  }
  __syncthreads();
}

// Routing, part 2 (consumer warps only, while the producer already streams): the routes of each expert in route
// order (S.ent), covering every warp's pass-1 chunk with that chunk's offsets.
__device__ void route_fill(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int E = PM * 8;
  const int CH = (E + NWARP * 32 - 1) / (NWARP * 32) * 32;
  for (int w = tid >> 5; w < NWARP; w += NCW) {
    const int i0 = w * CH, i1 = min(E, i0 + CH);
    for (int base = i0; base < i1; base += 32) {
      const int i = base + lane;
      const int e = i < i1 ? (int)S.eid[i] : -1;
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0) S.ent[S.wc[w][e] + __popc(peers & ((1u << lane) - 1u))] = (short)i;
      __syncwarp();
      if (e >= 0 && lane == __ffs(peers) - 1) S.wc[w][e] += __popc(peers);
      __syncwarp();
    }
  }
  cbar();
}

#if MCLS == 1
// M <= 8 (producer warp, before routing): every touched expert is one single-tile job in expert order when no expert
// has more than 8 routes, so plan_small's range for this CTA follows from the touched-expert mask alone. Issue up to
// NS phase-A units of the first segment now; route() computes the real plan and pre_match() checks this guess.
__device__ __forceinline__ void route1(const Params& p, Smem& S) {
  const int lane = threadIdx.x & 31, G = GDIM, me = blockIdx.x;
  if (lane == 0) {  // (all mbarriers: init and fence before any load, so the release does not wait on one)
    for (int s = 0; s < NS; ++s) { mbar_init(&S.full[s], 1); mbar_init(&S.empty[s], NCW); }
    for (int b = 0; b < NRB; ++b) { mbar_init(&S.redf[b], NCT); mbar_init(&S.rede[b], 32); }
    mbar_init(&S.isfb, 32);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  const int E = PM * 8;  // <= 64
  int v0 = -1, v1 = -1;
  if (lane < E) v0 = __ldg(p.ids + lane) - PLO;
  if (lane + 32 < E) v1 = __ldg(p.ids + lane + 32) - PLO;
  const int e0 = v0 >= 0 && v0 < PNLOC ? v0 : -1, e1 = v1 >= 0 && v1 < PNLOC ? v1 : -1;  // routes lane, lane + 32
  const unsigned has = __reduce_or_sync(0xffffffffu, (e0 >= 0 ? 1u << e0 : 0u) | (e1 >= 0 ? 1u << e1 : 0u));
  // plan_small with cnt = 1 for every touched expert (lane = expert); see plan_small
  const bool hit = has >> lane & 1;
  const unsigned ov = (FOV0 && lane == __ffs(has) - 1) ? 0u : (PM <= OVSM ? (unsigned)OVS : OV);
  const unsigned span = hit ? CB1 * NBLK + ov : 0u;
  const unsigned J0 = wexcl(span), C = __shfl_sync(0xffffffffu, J0 + span, 31);
  unsigned lo, hi;
  small_range(C, me, G, PM, lo, hi);
  const unsigned J1 = J0 + ov;
  int b0 = 0, b1 = 0;
  if (hit && J0 + span > lo && hi > J1) {
    const unsigned d0 = lo > J1 ? lo - J1 : 0u, d1 = hi - J1;
    b0 = (int)((d0 + CB1 - 1) / CB1);
    b1 = hi - J0 >= span ? NBLK : (int)((d1 + CB1 - 1) / CB1);
  }
  const unsigned own = __ballot_sync(0xffffffffu, b1 > b0);
  int n = 0;
  if (own) {
    const int src = __ffs(own) - 1;  // the CTA's first segment: the first job its range touches
    const int f0 = __shfl_sync(0xffffffffu, b0, src), f1 = __shfl_sync(0xffffffffu, b1, src);
    n = min(1, 2 * (f1 - f0));  // (one unit: a bigger early burst delays every SM's cold code fetches)
    if (lane == 0) {
      const unsigned char* wa = p.wA + (size_t)src * (512u * UA) + (size_t)(2 * f0) * UA;
      for (int i = 0; i < n; ++i) tma_load(S.ring[i], wa + (size_t)i * UA, UA, &S.full[i]);
      S.pe = src; S.pb0 = f0;
#if TIMELINE
      for (int i = 0; i < n; ++i) S.tl[TLC + i] = (tl_clock() & 0xFFFFFFu) | (33u << 24);
#endif
    }
  }
  if (lane == 0) { S.pn = n; if (n) STAMP(2); }
  // routing (as route() + route_fill(), lane = expert): counts, routes by expert then route index, jobs, plan
  const unsigned p0 = __match_any_sync(0xffffffffu, e0), p1 = __match_any_sync(0xffffffffu, e1);
  const unsigned lt = (1u << lane) - 1u;
  S.cnt[lane] = 0;
  __syncwarp();
  if (e0 >= 0 && (p0 & lt) == 0) S.cnt[e0] = __popc(p0);
  __syncwarp();
  const int c0 = e1 >= 0 ? S.cnt[e1] : 0;  // routes of e1's expert among routes 0-31
  __syncwarp();
  if (e1 >= 0 && (p1 & lt) == 0) S.cnt[e1] = c0 + __popc(p1);
  __syncwarp();
  const int tot = S.cnt[lane];
  const int off = (int)wexcl((unsigned)tot);
  S.off[lane] = off;
  const int o0 = __shfl_sync(0xffffffffu, off, e0 & 31), o1 = __shfl_sync(0xffffffffu, off, e1 & 31);
  if (e0 >= 0) S.ent[o0 + __popc(p0 & lt)] = (short)lane;
  if (e1 >= 0) S.ent[o1 + c0 + __popc(p1 & lt)] = (short)(lane + 32);
  const int ng = (tot + GROUP - 1) / GROUP;
  const int j0 = (int)wexcl((unsigned)ng);
  for (int q = 0; q < ng; ++q) { S.jE[j0 + q] = lane; S.jS[j0 + q] = off + q * GROUP; S.jC[j0 + q] = min(GROUP, tot - q * GROUP); }
  if (lane == 31) S.njobs = j0 + ng;
  if (PSMALL && PM <= GROUP && __all_sync(0xffffffffu, tot <= GROUP)) plan_small(S, tot, PM);
  else plan_warp(S, tot, PM);
}
// (after route()) the pre-issued units are the first units of segment 0
__device__ __forceinline__ bool pre_match(const Smem& S) {
  return S.pn > 0 && S.nseg > 0 && S.jE[S.sJ[0]] == S.pe && S.sB0[0] == S.pb0 && 2 * (S.sB1[0] - S.sB0[0]) >= S.pn;
}
#endif

// ------------------------------------------------------------------ producer: one thread streams the ring
__device__ void producer(const Params& p, Smem& S) {
  int q = 0, tlp = 0;
#if MCLS == 1
  const int pn = S.pn;      // ring positions 0 .. pn-1 are taken by early_issue
  const bool pm = pre_match(S);
  q = pn;
#if TIMELINE
  tlp = pn;
#endif
#endif
#if MCLS != 1
  STAMP(2);
#endif
  const int ns = S.nseg;
  for (int s = 0; s < ns; ++s) {
    const int j = S.sJ[s], b0 = S.sB0[s], b1 = S.sB1[s], e = S.jE[j];
#if SC6
    constexpr bool s6 = true;  // every skinny segment's phase-A units from the 6-bit-scale copy
    const unsigned ua = s6 ? (unsigned)UA6 : (unsigned)UA;
    const unsigned char* wa = s6 ? p.wA + WA6_OFF + (size_t)e * (512u * UA6) : p.wA + (size_t)e * (512u * UA);
#else
    const unsigned char* wa = p.wA + (size_t)e * (512u * UA);
#endif
#if MCLS == 1
    for (int u = 2 * b0 + (s == 0 && pm ? pn : 0); u < 2 * b1; ++u, ++q) {
#else
    for (int u = 2 * b0; u < 2 * b1; ++u, ++q) {
#endif
      const int slot = q % NS;
      TLP_(32, q);
      if (q >= NS) mbar_wait(&S.empty[slot], ((q / NS) & 1) ^ 1);
#if SC6
      tma_load(S.ring[slot], wa + (size_t)u * ua, ua, &S.full[slot]);
#else
      tma_load(S.ring[slot], wa + (size_t)u * UA, UA, &S.full[slot]);
#endif
      TLP_(33, q);
    }
    const unsigned char* wb = p.wB + (size_t)e * (8u * NBLK * TB);  // [feature block][row chunk][tile]
    const int kr = b_rows(b1 - b0, S.jC[j]), mf = FBS / kr;
#if MCLS == 1
    for (int Ri = 0; Ri < 8; Ri += kr)
      for (int f = b0, R = (Ri + (int)(blockIdx.x % (8 / kr)) * kr) & 7; f < b1; f += mf, ++q) {  // (b_pass's order)
#else
    for (int R = 0; R < 8; R += kr)
      for (int f = b0; f < b1; f += mf, ++q) {
#endif
        const int slot = q % NS, nf = min(mf, b1 - f);
        TLP_(32, q);
        if (q >= NS) mbar_wait(&S.empty[slot], ((q / NS) & 1) ^ 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(&S.full[slot])), "r"(nf * kr * TB) : "memory");
        for (int i = 0; i < nf; ++i)
          tma_copy(S.ring[slot] + i * (kr * TB + PADB), wb + ((size_t)(f + i) * 8 + R) * TB, kr * TB, &S.full[slot]);
        TLP_(33, q);
      }
  }
  STAMP(3);
  TLP_(34, q);
}

// ------------------------------------------------------------------ helper warp: phase A's epilogue
// Sums the 8 consumer warps' partial tiles of each unit, applies SwiGLU and writes inter into the segment's
// B fragments (S.isf), so the consumers never wait on each other inside phase A.
__device__ void helper(const Params& p, Smem& S) {
  const int lane = threadIdx.x & 31;
  int a = 0, tlh = 0;
  const int ns = S.nseg;
  for (int s = 0; s < ns; ++s) {
    const int j = S.sJ[s], b0 = S.sB0[s], b1 = S.sB1[s];
    const int T = S.jC[j], nitem = T > 8 ? 64 : 32;
    const float gsc = __ldg(p.gs13 + S.jE[j]) * 0x1p62f;
    for (int u = 2 * b0; u < 2 * b1; ++u, ++a) {
      const int rb = a % NRB;
      TLH_(48, a);
      mbar_wait(&S.redf[rb], (a / NRB) & 1);
      TLH_(49, a);
      for (int i = lane; i < nitem; i += 32) {  // item (lane L, n-tile nt): gate = row g, up = row g + 8, tokens 2t, 2t+1
        const int L = i & 31, nt = i >> 5;
        float4 v[NCW];
#pragma unroll
        for (int w = 0; w < NCW; ++w) v[w] = *reinterpret_cast<const float4*>(&S.red[rb][w][L][4 * nt]);
        float4 sum = v[0];
#pragma unroll
        for (int w = 1; w < NCW; ++w) { sum.x += v[w].x; sum.y += v[w].y; sum.z += v[w].z; sum.w += v[w].w; }
        const int k16 = (u & 1) * 8 + (L >> 2);  // the feature within its 16-block
#pragma unroll
        for (int pp = 0; pp < 2; ++pp) {
          const int n = nt * 8 + 2 * (L & 3) + pp;
          if (n < T) {
            const float gt = (pp ? sum.y : sum.x) * gsc, up = (pp ? sum.w : sum.z) * gsc;
            const float o = __fdividef(gt, 1.f + __expf(-gt)) * up;
            reinterpret_cast<__nv_bfloat16*>(&S.isf[((u >> 1) - b0) * ISTR + nt * 32 + (n & 7) * 4 + (k16 >> 2)])[k16 & 3] = __float2bfloat16(o);
          }
        }
      }
      TLH_(50, a);
      mbar_arrive(&S.rede[rb]);
    }
    TLH_(51, s);
    mbar_arrive(&S.isfb);
  }
}

// Phase B, one group of GS consecutive feature blocks of a stage (KR row chunks each): lane (g, t) takes block
// t * GS / 4 and its word column tq + s at MMA step s, so one scale pair per m16 tile covers GS steps.
template <int GS, int NT, int KR>
__device__ __forceinline__ void b_grp(const unsigned char* base, const uint2* isf, float (&acc)[KR * 4][NT][4], int fb0, int nv) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int blk = GS == 4 ? t : GS == 2 ? (t >> 1) : 0;
  const int tq = GS == 4 ? 0 : GS == 2 ? (t & 1) * 2 : t;
  const unsigned char* tb0 = base + blk * (KR * TB + PADB);
  const uint2* ib = isf + blk * ISTR + g * 4 + tq;
  const int sw = (fb0 + blk) & 3;  // the block's swizzle
  uint2 bx[GS][NT];
  const bool valid = blk < nv;  // lanes of blocks beyond the stage's: zero inter, so their (stale) weights add 0
#pragma unroll
  for (int s = 0; s < GS; ++s)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) bx[s][nt] = valid ? ib[nt * 32 + s] : make_uint2(0u, 0u);
#pragma unroll
  for (int r = 0; r < KR; ++r) {
    const unsigned char* tb = tb0 + r * TB;
    const uint2 sc = reinterpret_cast<const uint2*>(tb + 4096)[(warp * 8 + g) ^ (sw << 2)];
    uint4 w[GS];
#pragma unroll
    for (int s = 0; s < GS; ++s) w[s] = reinterpret_cast<const uint4*>(tb)[warp * 32 + g * 4 + ((tq + s) ^ sw)];
    uint32_t sgp[4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) sgp[mt] = scale_pair(mt < 2 ? sc.x : sc.y, (mt & 1) ? 0x4342u : 0x4140u);
#pragma unroll
    for (int s = 0; s < GS; ++s)
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        uint32_t r0, r1, r2, r3;
        dq4(pick(w[s], mt), r0, r1, r2, r3);
        const uint32_t a0 = bmul2l(r0, sgp[mt]), a1 = bmul2h(r1, sgp[mt]), a2 = bmul2l(r2, sgp[mt]), a3 = bmul2h(r3, sgp[mt]);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) mma(acc[r * 4 + mt][nt], a0, a1, a2, a3, bx[s][nt].x, bx[s][nt].y);
      }
  }
}

// Phase B of a segment: stages of KR row chunks (512 rows; 4 m16 tiles per warp each) x the next feature blocks;
// a row group's partial y is added into ybuf once its feature blocks are done.
template <int NT, int KR>
__device__ __forceinline__ void b_pass(const Params& p, Smem& S, int s, int& q, long long* cyc) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int j = S.sJ[s], b0 = S.sB0[s], b1 = S.sB1[s];
  const int e = S.jE[j], st = S.jS[j], T = S.jC[j];
  const int mf = FBS / KR;
  const float gsc2 = __ldg(p.gs2 + e) * 0x1p62f;
#if MCLS == 1
  float* const ybb = S.ybp;  // this call's y buffer
#endif
  int rid[NT][2];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt)
#pragma unroll
    for (int h = 0; h < 2; ++h) { const int n = nt * 8 + 2 * t + h; rid[nt][h] = n < T ? S.ent[st + n] : -1; }
  int ridv[NT][4];  // the vector reductions: pass ps adds token 2 ps + lane / 16 of each n-tile
#pragma unroll
  for (int nt = 0; nt < NT; ++nt)
#pragma unroll
    for (int ps = 0; ps < 4; ++ps) { const int n = nt * 8 + 2 * ps + (lane >> 4); ridv[nt][ps] = n < T ? S.ent[st + n] : -1; }
#if MCLS == 1
  for (int Ri = 0; Ri < 8; Ri += KR) {
    const int R = (Ri + (int)(blockIdx.x % (8 / KR)) * KR) & 7;  // rotated by CTA: the last reductions spread over y
#else
  for (int R = 0; R < 8; R += KR) {
#endif
    float acc[KR * 4][NT][4];
#pragma unroll
    for (int mt = 0; mt < KR * 4; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
    for (int f0 = b0; f0 < b1; f0 += mf, ++q) {
      const int nf = min(mf, b1 - f0);
      const int slot = q % NS;
      TLC_(10, q);
      long long c0 = STAMPS == 2 ? clock64() : 0;
      mbar_wait(&S.full[slot], (q / NS) & 1);
      long long c1 = STAMPS == 2 ? clock64() : 0;
      TLC_(11, q);
      if (s == 0 && R == 0 && f0 == b0 && tid == 0) STAMP(9);
      const unsigned char* base = S.ring[slot];
      const uint2* isb = S.isf + (f0 - b0) * ISTR;
      if (!NOBCOMP) {
        constexpr int BST = KR * TB + PADB;
        if constexpr (KR >= 8) b_grp<1, NT, KR>(base, isb, acc, f0, 1);  // (one feature block per stage)
        else if constexpr (KR <= 2) {
#pragma unroll 1
          for (int i = 0; i < nf; i += 4) b_grp<4, NT, KR>(base + i * BST, isb + i * ISTR, acc, f0 + i, nf - i);
        } else b_grp<2, NT, KR>(base, isb, acc, f0, nf);
      }
      __syncwarp();
#if ARRFENCE == 1
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#elif ARRFENCE == 2
      { unsigned dep = 0;
#pragma unroll
        for (int i = 0; i < KR * 4; ++i) dep |= __float_as_uint(acc[i][NT - 1][3]) & 1u;
        asm volatile("" : "+r"(dep) :: "memory");
        if (lane == 0 && dep < 2u) mbar_arrive(&S.empty[slot]); }
#endif
#if ARRFENCE != 2
      if (lane == 0) mbar_arrive(&S.empty[slot]);
#endif
      if (STAMPS == 2 && tid == 0) { cyc[2] += c1 - c0; cyc[3] += clock64() - c1; cyc[5] += 1; cyc[6] += nf * KR; }
      TLC_(12, q);
    }
    long long c2 = STAMPS == 2 ? clock64() : 0;
    TLC_(13, R);
    if (NOBRED == 0) {
      float* const sw0 = &S.red[0][warp][0][0];  // tokens 0-3 of the n-tile: [token][64 rows], rows XOR (token / 2) * 8
      float* const sw1 = &S.red[1][warp][0][0];  // tokens 4-7
#pragma unroll
      for (int r = 0; r < KR; ++r)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
          for (int m4 = 0; m4 < 4; ++m4)
#pragma unroll
            for (int hf = 0; hf < 2; ++hf)
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                float* const sw = (t >> 1) ? sw1 : sw0;
                sw[((2 * t + h) & 3) * 64 + ((m4 * 16 + hf * 8 + g) ^ (t << 3))] = acc[r * 4 + m4][nt][2 * hf + h] * gsc2;
              }
          __syncwarp();
#pragma unroll
          for (int ps = 0; ps < 4; ++ps) {
            const int tk = 2 * ps + (lane >> 4), c = lane & 15;
            const float* const sw = (tk >> 2) ? sw1 : sw0;
            const float4 v = *reinterpret_cast<const float4*>(sw + (tk & 3) * 64 + ((4 * c) ^ ((tk >> 1) << 3)));
#if MCLS == 1
            if (ridv[nt][ps] >= 0) red_v4(ybb + (size_t)ridv[nt][ps] * HD + (R + r) * 512 + warp * 64 + 4 * c, v);
#else
            if (ridv[nt][ps] >= 0) red_v4(p.ybuf + (size_t)ridv[nt][ps] * HD + (R + r) * 512 + warp * 64 + 4 * c, v);
#endif
          }
          __syncwarp();
        }
    } else
#pragma unroll
    for (int mt = 0; mt < KR * 4; ++mt) {
      const int row = (R + (mt >> 2)) * 512 + warp * 64 + (mt & 3) * 16 + g;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h)
          if (NOBRED != 1 && rid[nt][h] >= 0) {
            float* y = p.ybuf + (size_t)rid[nt][h] * HD + row;
            if (NOBRED == 2) { y[0] = acc[mt][nt][h] * gsc2; y[8] = acc[mt][nt][2 + h] * gsc2; }
            else { atomicAdd(y, acc[mt][nt][h] * gsc2); atomicAdd(y + 8, acc[mt][nt][2 + h] * gsc2); }
          }
    }
    if (STAMPS == 2 && tid == 0) cyc[4] += clock64() - c2;
    TLC_(14, R);
  }
}

#if MCLS == 3
// ------------------------------------------------------------------ fat CTAs (M > 32): row-split RS-wgmma
// Unit = (fat job, 256 rows): phase A 32 per job (w13 rows: tile r = 8 wg + 4 mt + wp holds gate rows g and up rows
// g + 8 of 8 features), phase B 16 per job (w2 output rows). A unit is 16 stages of 256 K = 36 KB of weights: per
// warpgroup 18 KB = codes [lg 4][mt 2][wp 4][lane 32][4 words] + scales [mt 2][wp 4][lane 32][j 4][h 2]. K is permuted
// inside each stage, k = 16 (4 t + j) + 4 lg + i, so lane t's step j of every load group is its scale block 4 t + j:
// one 8-byte scale load and four scale builds per m-tile per stage. B = x (phase A, gathered into xA) or inter (phase
// B, xB, written by the phase-A epilogues) in the per-stage wgmma layout [n-tile][32 k8][8 rows][16 B], one bulk copy
// of npad x 512 B per stage into a 2-slot x ring.
__device__ __forceinline__ uint64_t fat_desc(uint32_t saddr) {  // K-major B, no swizzle: k8 core matrices 128 B apart, n8 groups 4 KB
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(4096 >> 4) << 32);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
template <int N> struct WGM;
template <> struct WGM<16> {
  static __device__ __forceinline__ void mma0(float (&d)[2][4], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n" : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[2][4], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n" : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <> struct WGM<32> {
  static __device__ __forceinline__ void mma0(float (&d)[4][4], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n" : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[4][4], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n" : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};
template <> struct WGM<64> {
  static __device__ __forceinline__ void mma0(float (&d)[8][4], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n" : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[8][4], const uint32_t (&a)[4], uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n" : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
  }
};

__device__ __forceinline__ void wg_bar(int wg) { asm volatile("bar.sync %0, 128;" ::"r"(3 + wg) : "memory"); }
__device__ __forceinline__ void red_rel(int* a, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(a), "r"(v) : "memory"); }
__device__ __forceinline__ int ld_acq(const int* a) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
  return v;
}
// producer-side cross-CTA wait (bounded: a lost release must not hold the GPU)
__device__ __forceinline__ void spin_ge(const int* a, int v) {
  unsigned n = 0;
  while (ld_acq(a) < v) { __nanosleep(32); if (++n > (1u << 26)) __trap(); }
}
// bounded mbarrier wait for the producer warps (the poll count only grows on the retry path)
__device__ __forceinline__ void mbar_wait_b(unsigned long long* b, uint32_t parity) {
  uint32_t ok;
  unsigned n = 0;
  for (;;) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(b)), "r"(parity) : "memory");
    if (ok) return;
    if (++n > (1u << 26)) __trap();
  }
}
__device__ __forceinline__ int* fat_cnt(const Params& p) { return reinterpret_cast<int*>(p.fsc); }
__device__ __forceinline__ float* fat_fix(const Params& p, int pb, int slot, int wg) {
  return reinterpret_cast<float*>(p.fsc + FSC_FIX) + ((size_t)(pb * FSLOTS + slot) * 2 + wg) * FIXW;
}
__device__ __forceinline__ __nv_bfloat16* fat_xa(const Params& p) { return reinterpret_cast<__nv_bfloat16*>(p.fsc + FSC_XA); }
__device__ __forceinline__ __nv_bfloat16* fat_xb(const Params& p) { return reinterpret_cast<__nv_bfloat16*>(p.fsc + FSC_XB); }
__device__ __forceinline__ unsigned char* fat_xslot(Smem& S, int s) { return S.ring[FSL] + s * FXS; }
static_assert(offsetof(Smem, isf) == offsetof(Smem, ring) + sizeof(Smem::ring) && offsetof(Smem, red) == offsetof(Smem, isf) + sizeof(Smem::isf) &&
              (NS - FSL) * SLOT + sizeof(Smem::isf) + sizeof(Smem::red) >= FNX * FXS, "fat x ring: S.ring[FSL..] + S.isf + S.red");

// weights producer (warp 8; lane 0 streams): phase A [sp, g1) then [g0, sp), then phase B, never waiting on other CTAs
__device__ void fat_wproducer(const Params& p, Smem& S) {
  asm volatile("bar.sync 2, %0;" ::"n"(NCT + 64) : "memory");  // this CTA's x gather is released
  if ((threadIdx.x & 31) != 0) return;
  STAMP(2);
  int n = 0, kp = 0, ps0 = 0;
  unsigned long long ord = 0;
  const int* const doneA = fat_cnt(p) + FC_DONE;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.fr[2 * pb], g1 = S.fr[2 * pb + 1], sp = fat_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const unsigned char* base = p.wF + (pb ? WF_B : 0);
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;
      const int u = gs >> 4, j = u >> ubl, ub = u & ((1 << ubl) - 1);
      int st = gs & 15;
      if (pb) {
        if (gs == g0 || st == 0) {  // a phase-B piece starts: its stages whose phase-A inputs are done go first
          ps0 = st;
          const int s1 = min(16, st + (g1 - gs));
          const int4* c4 = reinterpret_cast<const int4*>(doneA + j * 16);
          unsigned rd = 0;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            int4 v;
            asm volatile("ld.volatile.global.v4.s32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(c4 + k) : "memory");
            rd |= (unsigned)(v.x >= 4) << (4 * k) | (unsigned)(v.y >= 4) << (4 * k + 1) | (unsigned)(v.z >= 4) << (4 * k + 2) |
                  (unsigned)(v.w >= 4) << (4 * k + 3);
          }
          ord = 0;
          int no = 0;
          for (int q = ps0; q < s1; ++q) if (rd >> q & 1) ord |= (unsigned long long)q << (4 * no++);
          for (int q = ps0; q < s1; ++q) if (!(rd >> q & 1)) ord |= (unsigned long long)q << (4 * no++);
          *reinterpret_cast<volatile unsigned long long*>(&S.bord[kp & 15]) = ord;
          __threadfence_block();
          *reinterpret_cast<volatile int*>(&S.btag[kp & 15]) = kp + 1;
          ++kp;
        }
        st = (int)((ord >> (4 * (st - ps0))) & 15ull);
      }
      const int slot = n % FSL;
      if (n >= FSL) mbar_wait_b(&S.empty[slot], (uint32_t)((n / FSL) & 1) ^ 1u);
      tma_load(S.ring[slot], base + ((size_t)((S.fE[j] << ubl) + ub) * 16 + st) * UA, UA, &S.full[slot]);
    }
  }
  STAMP(3);
}
// x producer (warp 10; lane 0): one bulk copy of the job's npad x 256 K slice per stage, from xA once every row of the
// job is gathered (xready), from xB once phase-A units 2 st and 2 st + 1 are done (doneA, 2 warpgroups each)
__device__ void fat_xproducer(const Params& p, Smem& S) {
  asm volatile("bar.sync 2, %0;" ::"n"(NCT + 64) : "memory");
  if ((threadIdx.x & 31) != 0) return;
  const int* const xready = fat_cnt(p);
  const int* const doneA = fat_cnt(p) + FC_DONE;
  int n = 0, kp = 0, ps0 = 0;
  unsigned long long wA = 0, wB = 0, ord = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.fr[2 * pb], g1 = S.fr[2 * pb + 1], sp = fat_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xs = pb ? fat_xb(p) : fat_xa(p);
    int curj = -1, npad = 8;
    unsigned rdy = 0;  // phase B: stages of job curj whose two phase-A units are done (doneA >= 4), acquired
    const unsigned xstep = (unsigned)S.fxs;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;
      const int u = gs >> 4, j = u >> ubl;
      int st = gs & 15;
      if (pb) {
        if (gs == g0 || st == 0) {  // the weights producer's stage order of this phase-B piece
          ps0 = st;
          unsigned np = 0;
          while (*reinterpret_cast<volatile int*>(&S.btag[kp & 15]) != kp + 1)
            if (++np > (1u << 26)) __trap();
          __threadfence_block();
          ord = *reinterpret_cast<volatile unsigned long long*>(&S.bord[kp & 15]);
          ++kp;
        }
        st = (int)((ord >> (4 * (st - ps0))) & 15ull);
      }
      const unsigned xn = (unsigned)n * xstep;
      const int slot = (int)(xn & (FNX - 1));
      if (xn >= FNX) mbar_wait_b(&S.xempty[slot], ((xn / FNX) & 1u) ^ 1u);
      if (j != curj) {
        curj = j;
        rdy = 0;
        npad = ((S.fC[j] + 7) >> 3) << 3;
        if (!pb) {
          const unsigned long long t0 = STAMPS ? gtime() : 0ull;
          spin_ge(xready + j, npad);
          asm volatile("fence.proxy.async.global;" ::: "memory");  // (other CTAs' generic writes, read by bulk copies)
          if (n == 0) XST(5);
          if (STAMPS) wA += gtime() - t0;
        }
      }
      if (pb && !(rdy >> st & 1)) {  // all 16 counters of the job at once; acquire by the fence after them
        const unsigned long long t1 = STAMPS ? gtime() : 0ull;
        const int4* c4 = reinterpret_cast<const int4*>(doneA + j * 16);
        unsigned np = 0;
        for (;;) {
          int4 v[4];
#pragma unroll
          for (int k = 0; k < 4; ++k)
            asm volatile("ld.volatile.global.v4.s32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(v[k].x), "=r"(v[k].y), "=r"(v[k].z), "=r"(v[k].w) : "l"(c4 + k) : "memory");
          asm volatile("fence.acq_rel.gpu;" ::: "memory");
#pragma unroll
          for (int k = 0; k < 4; ++k)
            rdy |= (unsigned)(v[k].x >= 4) << (4 * k) | (unsigned)(v[k].y >= 4) << (4 * k + 1) |
                   (unsigned)(v[k].z >= 4) << (4 * k + 2) | (unsigned)(v[k].w >= 4) << (4 * k + 3);
          if (rdy >> st & 1) break;
          __nanosleep(64);
          if (++np > (1u << 26)) __trap();
        }
        asm volatile("fence.proxy.async.global;" ::: "memory");
        if (STAMPS) wB += gtime() - t1;
      }
      unsigned char* dst = fat_xslot(S, slot);
      const __nv_bfloat16* src = xs + (size_t)S.frow[j] * HD + (size_t)st * npad * 256;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(&S.xfull[slot])), "r"(npad * 512) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   ::"r"(smem_u32(dst)), "l"(src), "r"(npad * 512), "r"(smem_u32(&S.xfull[slot])) : "memory");
    }
  }
  if (STAMPS && p.dbg) { p.dbg[blockIdx.x * 16 + 12] = wA; p.dbg[blockIdx.x * 16 + 9] = wB; }
}
// phase A's x gather (consumer threads of the fat CTAs, before this CTA's first bulk copy): fat CTA c copies padded
// rows [R c / kf, R (c + 1) / kf) of all fat jobs into xA's per-stage layout (K permuted as the weights), then counts
// them into xready (padding rows are counted, not written)
__device__ void fat_gather(const Params& p, Smem& S) {
  const int tid = threadIdx.x, kf = S.kf, me = blockIdx.x;
  const int R = S.frow[S.nfj];
  const int q0 = (int)((unsigned)R * (unsigned)me / (unsigned)kf), q1 = (int)((unsigned)R * (unsigned)(me + 1) / (unsigned)kf);
  __nv_bfloat16* const xa = fat_xa(p);
  constexpr int GB = 8;  // rows per batch: all loads, then the stores
  int j = 0;
#pragma unroll 1
  for (int qb = q0; qb < q1; qb += GB) {
    uint4 v[GB][2];
    uint4* d[GB];
    int nk[GB];
#pragma unroll
    for (int k = 0; k < GB; ++k) {
      const int q = qb + k;
      d[k] = nullptr;
      nk[k] = 0;
      if (q < q1) {
        while (S.frow[j + 1] <= q) ++j;
        const int r = q - S.frow[j], cnt = S.fC[j];
        if (r < cnt) {
          nk[k] = (cnt + 7) >> 3;
          d[k] = reinterpret_cast<uint4*>(xa + (size_t)S.frow[j] * HD) + (r >> 3) * 256 + (r & 7);  // [st][nt][32 k8][8 rows]
          const unsigned* xs = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.fS[j] + r] >> 3) * HD);
#pragma unroll
          for (int h = 0; h < 2; ++h) {  // chunk kc = (stage, k8 group c): its 4 bf16 pairs at physical k0 + 64 t
            const int kc = tid + h * NCT, st = kc >> 5, c = kc & 31, sx = c >> 1;
            const unsigned* sp = xs + ((256 * st + 16 * (sx & 3) + 4 * (sx >> 2) + 2 * (c & 1)) >> 1);
            v[k][h] = make_uint4(__ldg(sp), __ldg(sp + 32), __ldg(sp + 64), __ldg(sp + 96));
          }
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int kc = tid + h * NCT, st = kc >> 5, c = kc & 31;
          d[k][(st * nk[k] * 32 + c) * 8] = v[k][h];
        }
      }
  }
  asm volatile("fence.proxy.async.global;" ::: "memory");  // (read by other CTAs' bulk copies)
  cbar();
  if (tid == 0) {
    int jj = 0;
    for (int q = q0; q < q1;) {
      while (S.frow[jj + 1] <= q) ++jj;
      const int e = min(q1, S.frow[jj + 1]);
      red_rel(fat_cnt(p) + jj, e - q);
      q = e;
    }
  }
}

#ifndef RELB
#define RELB 4  // phase A: doneA releases batched per RELB units (one proxy fence each), the rest at the phase end
#endif
// deferred work: kind 2 fixup share count, 3 fixup finish; nrel phase-A doneA counters (r0 newest) to release
struct FPend { int kind, j, u, slot, nst, nrel, r0, r1, r2, r3; };
__device__ __forceinline__ void fat_rel_push(FPend& pd, int idx) { pd.r3 = pd.r2; pd.r2 = pd.r1; pd.r1 = pd.r0; pd.r0 = idx; ++pd.nrel; }

// one 16-row x 8-token tile of a unit's result: phase A SwiGLU (gate row g, up row g + 8) into xB at the inter
// column's phase-B position; phase B y rows into ybuf (each element written once)
template <bool PB>
__device__ __forceinline__ void fat_epi(const Params& p, const Smem& S, int j, int u, int mt, int nt,
                                        float d0, float d1, float d2, float d3, float gsc) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
  const int r = ((warp >> 2) * 2 + mt) * 4 + (warp & 3), cnt = S.fC[j];
  const int tk = nt * 8 + 2 * t;
  if (!PB) {
    __nv_bfloat16* xb = fat_xb(p) + (size_t)S.frow[j] * HD +
                        (size_t)((((u >> 1) * ((cnt + 7) >> 3) + nt) * 32 + 2 * r + (u & 1)) * 64 + 2 * t * 8 + g);
    if (tk < cnt) { const float gt = d0 * gsc, up = d2 * gsc; xb[0] = __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * up); }
    if (tk + 1 < cnt) { const float gt = d1 * gsc, up = d3 * gsc; xb[8] = __float2bfloat16(__fdividef(gt, 1.f + __expf(-gt)) * up); }
  } else {
    const int row = 256 * u + 16 * r + g;
    if (tk < cnt) { float* y = p.ybuf + (size_t)S.ent[S.fS[j] + tk] * HD + row; y[0] = d0 * gsc; y[8] = d2 * gsc; }
    if (tk + 1 < cnt) { float* y = p.ybuf + (size_t)S.ent[S.fS[j] + tk + 1] * HD + row; y[0] = d1 * gsc; y[8] = d3 * gsc; }
  }
}
// the previous piece's deferred work (run behind the next piece's first wgmma groups, or at the phase end)
// these units' epilogue stores (this warpgroup's), one proxy fence, then the releases the x producers acquire
__device__ __forceinline__ void fat_release(const Params& p, FPend& pd) {
  const int tid = threadIdx.x, wg = tid >> 7, wt = tid & 127;
  int* const doneA = fat_cnt(p) + FC_DONE;
  asm volatile("fence.proxy.async.global;" ::: "memory");
  wg_bar(wg);
  if (wt == 0) {
    red_rel(doneA + pd.r0, 1);
    if (pd.nrel > 1) red_rel(doneA + pd.r1, 1);
    if (pd.nrel > 2) red_rel(doneA + pd.r2, 1);
    if (pd.nrel > 3) red_rel(doneA + pd.r3, 1);
  }
  pd.nrel = 0;
}
template <bool PB>
__device__ __forceinline__ void fat_fixup(const Params& p, Smem& S, FPend& pd);
template <bool PB>
__device__ __forceinline__ void fat_flush(const Params& p, Smem& S, FPend& pd, bool last = false) {
  // (nrel <= RELB on entry and < RELB on exit, so the 4-entry list never drops one: a finish may queue one more)
  if (pd.nrel >= RELB) fat_release(p, pd);
  if (pd.kind != 0) fat_fixup<PB>(p, S, pd);
  if (pd.nrel > 0 && (last || pd.nrel >= RELB)) fat_release(p, pd);
}
template <bool PB>
__device__ __forceinline__ void fat_fixup(const Params& p, Smem& S, FPend& pd) {
  const int tid = threadIdx.x, wg = tid >> 7, wt = tid & 127;
  int* const fc = fat_cnt(p) + FC_FIX + (PB * FSLOTS + pd.slot) * 2 + wg;
  if (pd.kind == 2) {  // a share's partial sums are added: count its stages
    wg_bar(wg);
    if (wt == 0) red_rel(fc, pd.nst);
    pd.kind = 0;
    return;
  }
  // designated finisher: the other shares' stages, then the summed partials back (slot re-zeroed) and the epilogue
  if (wt == 0) {
    unsigned n = 0;
    while (ld_acq(fc) < 16 - pd.nst) { __nanosleep(32); if (++n > (1u << 26)) break; }  // (bounded; no trap here, see below)
  }
  wg_bar(wg);
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
  float* const fb = fat_fix(p, PB, pd.slot, wg) + wt * 4;
  const int ntv = S.fC[pd.j] <= 16 ? 2 : S.fC[pd.j] <= 32 ? 4 : 8;  // n-tiles the shares added (the instantiation's), all re-zeroed
  const float gsc = __ldg((PB ? p.gs2 : p.gs13) + S.fE[pd.j]) * 0x1p62f;
  float4 v[2][8];  // every tile's load in flight before the stores (they may alias as far as the compiler knows)
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
      if (nt < ntv) v[mt][nt] = __ldcg(reinterpret_cast<const float4*>(fb + (mt * 8 + nt) * 512));
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
      if (nt < ntv) {
        __stcg(reinterpret_cast<float4*>(fb + (mt * 8 + nt) * 512), make_float4(0.f, 0.f, 0.f, 0.f));
        fat_epi<PB>(p, S, pd.j, pd.u, mt, nt, v[mt][nt].x, v[mt][nt].y, v[mt][nt].z, v[mt][nt].w, gsc);
      }
  if (wt == 0) *fc = 0;
  if (!PB) fat_rel_push(pd, pd.j * 16 + (pd.u >> 1));  // (released with the batch)
  pd.kind = 0;
}
// stages [s0, s1) of unit u of fat job j on N-token wgmma: accumulate; then the epilogue (whole unit) or the fixup
// share (slot >= 0: partial sums added now, counted / finished deferred)
template <int N, bool PB>
__device__ __forceinline__ void fat_piece(const Params& p, Smem& S, int j, int u, int s0, int s1, int slot, bool fin,
                                          int& seq, int& prev, FPend& pd, long long (&cyc)[4]) {
  constexpr int NT = N / 8;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  uint32_t k16c = 16u;
  asm volatile("" : "+r"(k16c));  // (opaque 16: the scale build's multiply stays an IMAD)
  const uint64_t xd0 = fat_desc(smem_u32(S.ring[FSL]));
  const unsigned xstep = (unsigned)S.fxs;
  float d[2][NT][4];
  uint32_t af[2][2][2][4];
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    // (unsigned: signed % / by the ring depths made ptxas serialize every wgmma, C7513)
    const unsigned useq = (unsigned)seq, xn = useq * xstep;
    const int ws = (int)(useq % FSL), xs = (int)(xn & (FNX - 1));
    const long long c0 = STAMPS ? clock64() : 0;
    mbar_wait(&S.full[ws], (useq / FSL) & 1u);
    const long long c1 = STAMPS ? clock64() : 0;
    mbar_wait(&S.xfull[xs], (xn / FNX) & 1u);
    if (STAMPS) { const long long c2 = clock64(); cyc[0] += c1 - c0; cyc[1] += c2 - c1; }
    const unsigned char* pc = S.ring[ws] + wg * 18432;
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (FXS >> 4));  // (slot 0's descriptor + the slot offset)
    uint32_t sgp[2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const uint2 sc = *reinterpret_cast<const uint2*>(pc + 16384 + ((mt * 4 + wp) * 32 + lane) * 8);
      sgp[mt][0] = __byte_perm(sc.x, 0u, 0x4140u) * k16c + 0x5C005C00u;
      sgp[mt][1] = __byte_perm(sc.x, 0u, 0x4342u) * k16c + 0x5C005C00u;
      sgp[mt][2] = __byte_perm(sc.y, 0u, 0x4140u) * k16c + 0x5C005C00u;
      sgp[mt][3] = __byte_perm(sc.y, 0u, 0x4342u) * k16c + 0x5C005C00u;
    }
    uint4 cwn[2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) cwn[mt] = *reinterpret_cast<const uint4*>(pc + ((mt * 4 + wp) * 32 + lane) * 16);
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      uint4 cwg[2];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) cwg[mt] = cwn[mt];
      if (lg < 3) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) cwn[mt] = *reinterpret_cast<const uint4*>(pc + ((((lg + 1) * 2 + mt) * 4 + wp) * 32 + lane) * 16);
      }
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int ci = lg * 2 + h;
#pragma unroll
        for (int jj = 0; jj < 2; ++jj)
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            const int jq = 2 * h + jj;
            uint32_t r0, r1, r2, r3;
            dq4(pick(cwg[mt], jq), r0, r1, r2, r3);
            af[ci & 1][jj][mt][0] = bmul2l(r0, sgp[mt][jq]); af[ci & 1][jj][mt][1] = bmul2h(r1, sgp[mt][jq]);
            af[ci & 1][jj][mt][2] = bmul2l(r2, sgp[mt][jq]); af[ci & 1][jj][mt][3] = bmul2h(r3, sgp[mt][jq]);
          }
        if (lg == 3 && h == 0) {  // every load of the weight slot has been consumed: hand it back to the TMA
          __syncwarp();
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          if (lane == 0) mbar_arrive(&S.empty[ws]);
        }
        wg_fence();
#pragma unroll
        for (int jj = 0; jj < 2; ++jj)
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            if (FIRST && ci == 0 && jj == 0) WGM<N>::mma0(d[mt], af[0][0][mt], xd);
            else WGM<N>::mma(d[mt], af[ci & 1][jj][mt], xd + (uint64_t)((lg * 4 + 2 * h + jj) * 16));
          }
        wg_commit();
        wg_wait<1>();
        if (ci == 0 && prev >= 0) {  // the previous stage's last group retired: its x slot is free
          __syncwarp();
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          if (lane == 0) mbar_arrive(&S.xempty[prev]);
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
  __syncwarp();
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if (lane == 0) mbar_arrive(&S.xempty[prev]);
  prev = -1;
  {  // the previous piece's deferred work: its stores / reductions have drained during this piece
    const long long c3 = STAMPS ? clock64() : 0;
    fat_flush<PB>(p, S, pd);
    if (STAMPS) cyc[3] += clock64() - c3;
  }
  const long long c4 = STAMPS ? clock64() : 0;
  if (slot >= 0) {  // a share of a unit cut between CTAs: add it now, count it later (deferred)
    float* const fb = fat_fix(p, PB, slot, wg) + wt * 4;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
        asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(fb + (mt * 8 + nt) * 512), "f"(d[mt][nt][0]),
                     "f"(d[mt][nt][1]), "f"(d[mt][nt][2]), "f"(d[mt][nt][3]) : "memory");
    pd.kind = fin ? 3 : 2; pd.j = j; pd.u = u; pd.slot = slot; pd.nst = s1 - s0;
    if (STAMPS) cyc[2] += clock64() - c4;
    return;
  }
  const float gsc = __ldg((PB ? p.gs2 : p.gs13) + S.fE[j]) * 0x1p62f;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) fat_epi<PB>(p, S, j, u, mt, nt, d[mt][nt][0], d[mt][nt][1], d[mt][nt][2], d[mt][nt][3], gsc);
  if (!PB) fat_rel_push(pd, j * 16 + (u >> 1));
  if (STAMPS) cyc[2] += clock64() - c4;
}
// one phase of this CTA's stage range, as the producers walk it
template <bool PB>
__device__ __forceinline__ void fat_phase(const Params& p, Smem& S, int& seq, int& prev) {
  constexpr int UBL = PB ? 4 : 5;
  FPend pd{0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
  long long cyc[4] = {0, 0, 0, 0};
  const int g0 = S.fr[2 * PB], g1 = S.fr[2 * PB + 1], sp = fat_split(PB, g0, g1);
#pragma unroll 1
  for (int gs = sp, ge = g1;;) {
    if (gs >= ge) {
      if (ge == g1 && sp > g0) { gs = g0; ge = sp; }
      else break;
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    const int j = u >> UBL, ub = u & ((1 << UBL) - 1);
    // a unit cut between CTAs: its fixup slot is the CTA holding its stage 0; the designated finisher is the share
    // holding stage 15 (phase A: the next CTA's leading piece) or stage 0 (phase B: the previous CTA's last piece)
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : fat_cta_of(S, PB, u << 4));
    const bool fin = PB ? s0 == 0 : s1 == 16;
    if (S.fC[j] <= 16) fat_piece<16, PB>(p, S, j, ub, s0, s1, slot, fin, seq, prev, pd, cyc);
    else if (S.fC[j] <= 32) fat_piece<32, PB>(p, S, j, ub, s0, s1, slot, fin, seq, prev, pd, cyc);
    else fat_piece<64, PB>(p, S, j, ub, s0, s1, slot, fin, seq, prev, pd, cyc);
    gs += s1 - s0;
  }
  const long long c5 = STAMPS ? clock64() : 0;
  fat_flush<PB>(p, S, pd, true);
  if (STAMPS) {
    cyc[3] += clock64() - c5;
    if (p.dbg && threadIdx.x == 0)
      for (int k = 0; k < 4; ++k) p.dbg[GDIM * 16 + blockIdx.x * 8 + 4 * PB + k] = cyc[k];
  }
}
__device__ void fat_consumer(const Params& p, Smem& S) {
  fat_gather(p, S);
  asm volatile("bar.arrive 2, %0;" ::"n"(NCT + 64) : "memory");  // the producers may start
  if (threadIdx.x == 0) STAMP(4);
  if (STAMPS && (S.fr[1] > S.fr[0] || S.fr[3] > S.fr[2])) {
    mbar_wait(&S.full[0], 0u);
    if (threadIdx.x == 0) XST(3);
  }
  int seq = 0, prev = -1;
  fat_phase<false>(p, S, seq, prev);
  if (threadIdx.x == 0) STAMP(5);
  fat_phase<true>(p, S, seq, prev);
  if (STAMPS && p.dbg && threadIdx.x == 0) {
    p.dbg[blockIdx.x * 16 + 13] = S.kf | (1ll << 40);  // (marks a fat CTA)
    p.dbg[blockIdx.x * 16 + 14] = (S.fr[1] - S.fr[0]) | ((long long)(S.fr[3] - S.fr[2]) << 20);
  }
}
#endif

// ------------------------------------------------------------------ consumers
template <int NT>
__device__ __forceinline__ void segment(const Params& p, Smem& S, int s, int& q, int& a, long long* cyc) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int j = S.sJ[s], b0 = S.sB0[s], b1 = S.sB1[s];
  const int e = S.jE[j], st = S.jS[j], T = S.jC[j];

  // phase A: 16-row units (8 features' gate rows, then their up rows); the 8 warps split K, 512 each
  {
    uint4 xr[NT][8][2];  // x of this warp's K slice: lane t holds k = 64 c + 16 t + 0..15 (prepare permutes w13's K)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int n = nt * 8 + g;
      if (n < T) {
        const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[st + n] >> 3) * HD + warp * 512 + 16 * t);
#pragma unroll
        for (int c = 0; c < 8; ++c) { xr[nt][c][0] = __ldg(src + c * 8); xr[nt][c][1] = __ldg(src + c * 8 + 1); }
      } else {
#pragma unroll
        for (int c = 0; c < 8; ++c) xr[nt][c][0] = xr[nt][c][1] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    for (int u = 2 * b0; u < 2 * b1; ++u, ++q, ++a) {
      const int slot = q % NS;
      TLC_(3, q);
      long long c0 = STAMPS == 2 ? clock64() : 0;
      mbar_wait(&S.full[slot], (q / NS) & 1);
      long long c1 = STAMPS == 2 ? clock64() : 0;
      TLC_(4, q);
      if (q == 0 && tid == 0) STAMP(4);
      const unsigned char* base = S.ring[slot];
      const uint4* cw = reinterpret_cast<const uint4*>(base) + warp * 256 + lane;
#if SC6
      uint4 sc = make_uint4(0u, 0u, 0u, 0u);
      uint2 scw = make_uint2(0u, 0u);
      uint32_t sch = 0u;
      if constexpr (NT >= 1) {
        scw = reinterpret_cast<const uint2*>(base + 32768)[warp * 32 + lane];               // chunks 0-3 | 4-7: W
        sch = reinterpret_cast<const uint32_t*>(base + 32768 + 2048)[warp * 32 + lane];     // H | H << 16
      } else {
        sc = reinterpret_cast<const uint4*>(base + 32768)[warp * 32 + lane];
      }
#else
      const uint4 sc = reinterpret_cast<const uint4*>(base + 32768)[warp * 32 + lane];
#endif
      float acc[2][NT][4];  // two chains: even / odd k16 steps
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) acc[i][nt][0] = acc[i][nt][1] = acc[i][nt][2] = acc[i][nt][3] = 0.f;
#pragma unroll
      for (int c = 0; c < 8 * !NOACOMP; ++c) {
        const uint4 w = cw[c * 32];
#if SC6
        const uint32_t sgp = NT >= 1 ? sc6_pair(c < 4 ? scw.x : scw.y, c < 4 ? (sch & 0xFFFFu) : (sch >> 16), c & 3)
                                     : scale_pair(pick(sc, c >> 1), (c & 1) ? 0x4342u : 0x4140u);
#else
        const uint32_t sgp = scale_pair(pick(sc, c >> 1), (c & 1) ? 0x4342u : 0x4140u);
#endif
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          uint32_t r0, r1, r2, r3;
          dq4(pick(w, k), r0, r1, r2, r3);
          const uint32_t a0 = bmul2l(r0, sgp), a1 = bmul2h(r1, sgp), a2 = bmul2l(r2, sgp), a3 = bmul2h(r3, sgp);
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            const uint4& xv = xr[nt][c][k >> 1];
            mma(acc[k & 1][nt], a0, a1, a2, a3, pick(xv, 2 * (k & 1)), pick(xv, 2 * (k & 1) + 1));
          }
        }
      }
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[0][nt][r] += acc[1][nt][r];
      __syncwarp();
#if AFENCE
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // generic reads of the slot before the TMA refill
#endif
      if (lane == 0) mbar_arrive(&S.empty[slot]);
      if (STAMPS == 2 && tid == 0) { cyc[0] += c1 - c0; cyc[1] += clock64() - c1; cyc[7] += 1; }
      TLC_(5, q);
      const int rb = a % NRB;
      TLC_(6, a);
      if (a >= NRB) mbar_wait(&S.rede[rb], ((a / NRB) - 1) & 1);
      TLC_(7, a);
      float* red = S.red[rb][warp][lane];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt)
        *reinterpret_cast<float4*>(red + 4 * nt) = make_float4(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3]);
      mbar_arrive(&S.redf[rb]);
    }
  }
  TLC_(8, s);
  mbar_wait(&S.isfb, s & 1);
  TLC_(9, s);  // the helper has written the segment's inter
  if (STAMPS == 3 && p.dbg && tid == 0 && s < 8) p.dbg[GDIM * 16 + blockIdx.x * 32 + 24 + s] = gtime();
  if (s == 0 && tid == 0) STAMP(5);

  // phase B: w2's columns for the segment's features, all 4096 rows
  if constexpr (NT == 1) b_pass<1, KR1T>(p, S, s, q, cyc);  // (= b_rows)
  else b_pass<2, 2>(p, S, s, q, cyc);
}

__device__ void consumer(const Params& p, Smem& S) {
  int q = 0, a = 0;
  long long cyc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const int ns = S.nseg;
#if MCLS == 1
  if (S.pn > 0 && !pre_match(S)) {  // the early units are not this CTA's first units: release them unread
    for (; q < S.pn; ++q) {
      mbar_wait(&S.full[q], 0);
      __syncwarp();
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      if ((threadIdx.x & 31) == 0) mbar_arrive(&S.empty[q]);
    }
  }
#endif
  if (STAMPS && p.dbg && threadIdx.x == 0) {  // plan summary: segments, feature blocks, segments with two n-tiles
    int nb = 0, n2 = 0;
    for (int s = 0; s < ns; ++s) { nb += S.sB1[s] - S.sB0[s]; n2 += S.jC[S.sJ[s]] > 8; }
    p.dbg[blockIdx.x * 16 + 12] = ns; p.dbg[blockIdx.x * 16 + 13] = nb; p.dbg[blockIdx.x * 16 + 14] = n2;
  }
  for (int s = 0; s < ns; ++s) {
    TLC_(1, s);
    const unsigned long long tseg0 = STAMPS == 3 ? gtime() : 0ull;
    if (S.jC[S.sJ[s]] > 8) segment<2>(p, S, s, q, a, cyc);
    else segment<1>(p, S, s, q, a, cyc);
    if (STAMPS == 3 && p.dbg && threadIdx.x == 0 && s < 8) {
      unsigned long long* xd = p.dbg + GDIM * 16 + blockIdx.x * 32;
      const int j = S.sJ[s], nb = S.sB1[s] - S.sB0[s], T = S.jC[j], e = S.jE[j];
      const unsigned long long lk = S.cnt[e] > GROUP ? 1ull : 0ull;
      xd[s] = gtime();
      xd[8 + s] = (unsigned long long)T | ((unsigned long long)nb << 8) | ((unsigned long long)b_rows(nb, T) << 16) |
                  (lk << 20) | ((unsigned long long)S.sB0[s] << 24) | ((unsigned long long)j << 40) | ((unsigned long long)e << 52);
      xd[16 + s] = tseg0;
    }
    if (s == 0 && threadIdx.x == 0) STAMP(10);
    TLC_(2, s);
  }
  if (STAMPS == 2 && p.dbg && threadIdx.x == 0)
    for (int k = 0; k < 8; ++k) p.dbg[GDIM * 16 + blockIdx.x * 8 + k] = cyc[k];
}

// ------------------------------------------------------------------ end: grid barrier, then norm + weighted sum
__device__ void grid_sync(const Params& p, bool wait) {
  cbar();
  if (threadIdx.x == 0) {
    __threadfence();
    const unsigned old = atomicAdd(p.bar, 1u);
    const unsigned target = (old / GDIM + 1) * GDIM;
    unsigned v;
    if (wait)
      do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p.bar) : "memory"); } while ((int)(v - target) < 0);
  }
  cbar();
}

// The grid barrier, then a pass per token: RMSNorm of each local route's y, weighted sum, and y re-zeroed.
// The first token's routing and the norm weight are loaded before the barrier.
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(dst)), "l"(src) : "memory");
}

// The grid barrier, then a pass per token: RMSNorm of each local route's y, weighted sum, y re-zeroed. Kept small
// (it runs once per call from a cold instruction cache): y rows land in the idle ring with cp.async, then two
// rolled loops over the token's routes. The first token's routing and the norm weight load before the barrier.
__device__ void finish(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;  // consumer threads only
  const int col = tid * 4;  // this thread's columns: col + 1024 i + 0..3, i = 0..3 (conflict-free float4 smem)
  float* ys = reinterpret_cast<float*>(&S.ring[0][0]);  // [8 routes][4096] fp32 = 128 KB
  int idl = 0;      // lane k < 8 holds route k's expert id and weight
  float twl = 0.f;
  if (blockIdx.x < PM && lane < 8) { idl = __ldg(p.ids + blockIdx.x * 8 + lane); twl = __ldg(p.tw + blockIdx.x * 8 + lane); }
  float pn[16];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(p.pnw + col + 1024 * i));
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    pn[4 * i] = 1.f + f0.x; pn[4 * i + 1] = 1.f + f0.y; pn[4 * i + 2] = 1.f + f1.x; pn[4 * i + 3] = 1.f + f1.y;
  }
  TLC_(16, 0);
  // pass 0 (dry, token owners only): the loop below once without its stores, so the real pass after the grid
  // barrier runs from a warm instruction cache
#pragma unroll 1
  for (int pass = (WARMFIN && (int)blockIdx.x < PM) ? 0 : 1; pass < 2; ++pass) {
  if (pass) {
#if MCLS == 3
    if (tid == 0) XST(4);
#endif
    grid_sync(p, (int)blockIdx.x < PM);  // (CTAs without a token leave at once)
#if MCLS == 3
    if ((int)blockIdx.x < min(PM, 32)) {  // (these CTAs waited: every fat poll of this call is done) counters re-zeroed
      int* const fc = fat_cnt(p);
      const int nf = S.nfj, nw = min(PM, 32);
      for (int i = (int)blockIdx.x * NCT + tid; i < 17 * nf; i += nw * NCT) fc[i < nf ? i : FC_DONE + i - nf] = 0;
    }
#endif
    if (tid == 0) STAMP(7);
    TLC_(17, 0);
  }
  for (int tok = blockIdx.x; tok < PM; tok += GDIM) {
    if (tok != (int)blockIdx.x && lane < 8) { idl = __ldg(p.ids + tok * 8 + lane); twl = __ldg(p.tw + tok * 8 + lane); }
    const unsigned loc = __ballot_sync(0xffffffffu, lane < 8 && idl - PLO >= 0 && idl - PLO < PNLOC);
#pragma unroll 1
    for (int k = 0; k < 8; ++k)
      if (pass && (loc >> k & 1)) {  // (never before the barrier: y read early came back stale after it)
        const float* src = p.ybuf + (size_t)(tok * 8 + k) * HD + col;
#pragma unroll
        for (int i = 0; i < 4; ++i) cp_async16(ys + k * HD + col + 1024 * i, src + 1024 * i);
      }
    asm volatile("cp.async.wait_all;" ::: "memory");
#pragma unroll 1
    for (int k = 0; k < 8; ++k)
      if (loc >> k & 1) {
        float sq = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float4 f = *reinterpret_cast<const float4*>(ys + k * HD + col + 1024 * i);
          const float a = f.x * pn[4 * i], b = f.y * pn[4 * i + 1], c = f.z * pn[4 * i + 2], d = f.w * pn[4 * i + 3];
          sq += a * a + b * b + c * c + d * d;
        }
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0) S.fin[warp][k] = sq;
        float* yp = p.ybuf + (size_t)(tok * 8 + k) * HD + col;
        if (pass) {
#pragma unroll
          for (int i = 0; i < 4; ++i) __stcg(reinterpret_cast<float4*>(yp + 1024 * i), make_float4(0.f, 0.f, 0.f, 0.f));
        }
      }
    if (tok == (int)blockIdx.x && tid == 0) STAMP(11);  // the first token's y is loaded
    cbar();
    if (tok == (int)blockIdx.x && tid == 0) STAMP(15);
    float o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = 0.f;
#pragma unroll 1
    for (int k = 0; k < 8; ++k) {
      const float wk = __shfl_sync(0xffffffffu, twl, k);
      if (loc >> k & 1) {
        float tot = 0.f;
        for (int w = 0; w < NCW; ++w) tot += S.fin[w][k];
        const float c = wk * rsqrtf(tot * (1.f / HD) + 1e-8f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float4 f = *reinterpret_cast<const float4*>(ys + k * HD + col + 1024 * i);
          o[4 * i] += c * f.x * pn[4 * i]; o[4 * i + 1] += c * f.y * pn[4 * i + 1];
          o[4 * i + 2] += c * f.z * pn[4 * i + 2]; o[4 * i + 3] += c * f.w * pn[4 * i + 3];
        }
      }
    }
    uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)tok * HD + col);  // (4 bf16 per chunk)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint2 v;
      *reinterpret_cast<__nv_bfloat162*>(&v.x) = __floats2bfloat162_rn(o[4 * i], o[4 * i + 1]);
      *reinterpret_cast<__nv_bfloat162*>(&v.y) = __floats2bfloat162_rn(o[4 * i + 2], o[4 * i + 3]);
      if (pass) *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(dst) + 1024 * i) = v;
    }
    cbar();
    if (!pass) break;
  }
  }
}

#if MCLS == 1
// M <= 8 (one token per owner CTA t < M). Every CTA arrives at the grid barrier as soon as its reductions are issued;
// non-owners leave. An owner then runs the final pass once dry on y rows 64..71 (never used at M <= 8: they stay
// zero, and the dry pass writes zeros to out[t] before the real pass overwrites it), which executes the very same
// instructions, so the real pass after the barrier runs from a warm instruction cache. The real pass stages every
// local route's y in registers (all loads in flight at once; batches of four routes) and reduces the squares of
// all of them together.
__device__ __forceinline__ void ldcg4p(float4& v, const float* src, bool on) {
  v = make_float4(0.f, 0.f, 0.f, 0.f);
  asm volatile("{\n .reg .pred q;\n setp.ne.u32 q, %5, 0;\n @q ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n}\n"
               : "+f"(v.x), "+f"(v.y), "+f"(v.z), "+f"(v.w) : "l"(src), "r"((unsigned)on) : "memory");
}
// (scalar arguments: an out-of-line function given Params& would read a local copy of it)
__device__ __noinline__ void finish1(Smem& S, const int* __restrict__ ids, const float* __restrict__ tw,
                                     const __nv_bfloat16* __restrict__ pnw, float* ybuf, __nv_bfloat16* out,
                                     unsigned* bar, unsigned long long* dbg, int M, int lo, int nloc,
                                     const float* ybr, unsigned c1) {
  struct { unsigned long long* dbg; } p{dbg};  // (STAMP)
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;  // consumer threads only
  const int col = tid * 4;  // this thread's columns: col + 1024 i + 0..3, i = 0..3
  TLC_(16, 0);
  cbar();  // every consumer warp's reductions are issued
  unsigned target = 0;
  if (tid == 0) {
    __threadfence();
    const unsigned old = atomicAdd(bar, 1u);
    target = (old / GDIM + 1) * GDIM;
    S.pgo = 0;
  }
  target = __shfl_sync(0xffffffffu, target, 0);  // (warp 0 only needs it; the pollers below take it from smem)
  if (tid == 0) S.ptg = target;
  if ((int)blockIdx.x >= M) {  // (CTAs without a token leave at once)
    if (tid == 0) STAMP(8);
    return;
  }
  const int tok = blockIdx.x;
  int idl = 0;  // lane k < 8: route k's expert id and weight
  float twl = 0.f;
  if (lane < 8) { idl = __ldg(ids + tok * 8 + lane); twl = __ldg(tw + tok * 8 + lane); }
  float pn[16];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(pnw + col + 1024 * i));
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    pn[4 * i] = 1.f + f0.x; pn[4 * i + 1] = 1.f + f0.y; pn[4 * i + 2] = 1.f + f1.x; pn[4 * i + 3] = 1.f + f1.y;
  }
  const unsigned loc = __ballot_sync(0xffffffffu, lane < 8 && idl - lo >= 0 && idl - lo < nloc);
  int sa[4], sb[4];  // route slots of the first four local routes (batch a) and of the rest (batch b); -1: none
  float wa[4], wb[4];
  {
    unsigned m = loc;
#pragma unroll
    for (int j = 0; j < 4; ++j) { sa[j] = __ffs(m) - 1; m &= m - 1; }
#pragma unroll
    for (int j = 0; j < 4; ++j) { sb[j] = __ffs(m) - 1; m &= m - 1; }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float ta = __shfl_sync(0xffffffffu, twl, sa[j] & 7), tb = __shfl_sync(0xffffffffu, twl, sb[j] & 7);
    wa[j] = sa[j] >= 0 ? ta : 0.f;
    wb[j] = sb[j] >= 0 ? tb : 0.f;
  }
  const bool two = sb[0] >= 0;  // more than four local routes
  if (tok == 0 && warp == 0) {  // this call's dirty rows of its buffer (route t * 8 + k local), for the next call
    const int E = M * 8;
    const int v0 = lane < E ? __ldg(ids + lane) - lo : -1, v1 = lane + 32 < E ? __ldg(ids + lane + 32) - lo : -1;
    const unsigned d0 = __ballot_sync(0xffffffffu, v0 >= 0 && v0 < nloc), d1 = __ballot_sync(0xffffffffu, v1 >= 0 && v1 < nloc);
    if (lane == 0) *reinterpret_cast<unsigned long long*>(bar + 2 + 2 * (c1 & 1)) = (unsigned long long)d1 << 32 | d0;
  }
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    if (pass) {
      if (lane == 0 && warp < 4) {  // four pollers; the first to see the target releases the others
        const unsigned tg = *reinterpret_cast<volatile unsigned*>(&S.ptg);
        unsigned v, n = 0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(bar) : "memory");
          if ((int)(v - tg) >= 0) { *reinterpret_cast<volatile int*>(&S.pgo) = 1; break; }
          if (*reinterpret_cast<volatile int*>(&S.pgo)) break;
          if (++n > (1u << 26)) __trap();  // (bounded: a lost arrival must not hold the GPU)
        }
      }
      if (tid == 0) {
        STAMP(7);
        if (tok == 0) bar[1] = c1 + 1u;  // (every CTA read bar[1] before it arrived)
      }
      cbar();
      TLC_(17, 0);
    }
    const float* yr = (pass ? ybr + (size_t)(tok * 8) * HD : ybuf + (size_t)64 * HD) + col;  // dry: shared rows 64..71 (zero)
    float4 yv[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int i = 0; i < 4; ++i) ldcg4p(yv[j][i], yr + (sa[j] & 7) * HD + 1024 * i, sa[j] >= 0);
    float sq[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float s = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float a = yv[j][i].x * pn[4 * i], b = yv[j][i].y * pn[4 * i + 1], c = yv[j][i].z * pn[4 * i + 2], d = yv[j][i].w * pn[4 * i + 3];
        s += a * a + b * b + c * c + d * d;
      }
      sq[j] = s;
    }
#pragma unroll
    for (int j = 4; j < 8; ++j) sq[j] = 0.f;
    if (two) {  // batch b through the same registers (batch a is reloaded for the output)
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) ldcg4p(yv[j][i], yr + (sb[j] & 7) * HD + 1024 * i, sb[j] >= 0);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float a = yv[j][i].x * pn[4 * i], b = yv[j][i].y * pn[4 * i + 1], c = yv[j][i].z * pn[4 * i + 2], d = yv[j][i].w * pn[4 * i + 3];
          s += a * a + b * b + c * c + d * d;
        }
        sq[4 + j] = s;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int j = 4; j < 8; ++j) sq[j] += __shfl_xor_sync(0xffffffffu, sq[j], o);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
      for (int j = 0; j < 4; ++j) sq[j] += __shfl_xor_sync(0xffffffffu, sq[j], o);
    if (lane == 0)
#pragma unroll
      for (int j = 0; j < 8; j += 2) *reinterpret_cast<float2*>(&S.fin[warp][j]) = make_float2(sq[j], sq[j + 1]);
    if (pass && tid == 0) STAMP(11);
    cbar();
    float tot[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) tot[j] = 0.f;
#pragma unroll
    for (int w = 0; w < NCW; ++w)
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        const float2 f = *reinterpret_cast<const float2*>(&S.fin[w][j]);
        tot[j] += f.x; tot[j + 1] += f.y;
      }
    float ca[4], cb[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      ca[j] = wa[j] * rsqrtf(tot[j] * (1.f / HD) + 1e-8f);
      cb[j] = wb[j] * rsqrtf(tot[4 + j] * (1.f / HD) + 1e-8f);
    }
    float o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i] = 0.f;
    if (two) {
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          o[4 * i] += cb[j] * yv[j][i].x; o[4 * i + 1] += cb[j] * yv[j][i].y;
          o[4 * i + 2] += cb[j] * yv[j][i].z; o[4 * i + 3] += cb[j] * yv[j][i].w;
        }
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) ldcg4p(yv[j][i], yr + (sa[j] & 7) * HD + 1024 * i, sa[j] >= 0);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        o[4 * i] += ca[j] * yv[j][i].x; o[4 * i + 1] += ca[j] * yv[j][i].y;
        o[4 * i + 2] += ca[j] * yv[j][i].z; o[4 * i + 3] += ca[j] * yv[j][i].w;
      }
    uint2* dst = reinterpret_cast<uint2*>(out + (size_t)tok * HD + col);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint2 v;
      *reinterpret_cast<__nv_bfloat162*>(&v.x) = __floats2bfloat162_rn(o[4 * i] * pn[4 * i], o[4 * i + 1] * pn[4 * i + 1]);
      *reinterpret_cast<__nv_bfloat162*>(&v.y) = __floats2bfloat162_rn(o[4 * i + 2] * pn[4 * i + 2], o[4 * i + 3] * pn[4 * i + 3]);
      dst[256 * i] = v;  // (1024 bf16 per i)
    }
  }  // (the poll's cbar orders the dry pass's S.fin reads before the real pass rewrites it)
  if (tid == 0) STAMP(8);
}
#endif

__global__ void __launch_bounds__(NTH, 1) moe_fsk(const Params p) {
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  const int tid = threadIdx.x;
#if MCLS != 1
  if (tid == 0) {
    for (int s = 0; s < NS; ++s) { mbar_init(&S.full[s], 1); mbar_init(&S.empty[s], NCW); }
    for (int b = 0; b < NRB; ++b) { mbar_init(&S.redf[b], NCT); mbar_init(&S.rede[b], 32); }
    mbar_init(&S.isfb, 32);
#if MCLS == 3
    for (int s = 0; s < FNX; ++s) { mbar_init(&S.xfull[s], 1); mbar_init(&S.xempty[s], NCW); }
    for (int k = 0; k < 16; ++k) S.btag[k] = 0;
#endif
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
#endif
  if (tid == 0) STAMP(0);
#if TIMELINE
  for (int i = tid; i < TLN; i += NTH) S.tl[i] = 0;
  if (tid == 0) { S.tln[0] = 0; S.tlsync[0] = tl_gtime(); S.tlsync[1] = tl_clock(); }
  __syncthreads();
#endif
  TLC_(19, 0);
#if MCLS == 1
  if ((tid >> 5) == NCW) route1(p, S);  // (also initializes the mbarriers and issues the first unit)
  else if (tid < NCT) {
    if ((int)blockIdx.x * NCT + tid < PM * (HD * 2 / 128))  // all tokens' x rows into L2
      asm volatile("prefetch.global.L2 [%0];" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)((int)blockIdx.x * NCT + tid) * 128));
    // y double buffer: this call adds into Y[c1 & 1]; the previous M <= 8 call's dirty rows of the other one are
    // zeroed now (by every CTA, a slice each), so finish1 stores nothing back
    const unsigned c1 = __ldcg(p.bar + 1);
    float* const yd = p.ybuf + (size_t)MAXM * 8 * HD;
    if (tid == 0) { S.ybp = yd + (size_t)(c1 & 1) * 64 * HD; S.c1 = c1; }
    const unsigned long long dm = __ldcg(reinterpret_cast<const unsigned long long*>(p.bar + 2 + 2 * ((c1 & 1) ^ 1)));
    float* const yo = yd + (size_t)((c1 & 1) ^ 1) * 64 * HD;
    const int nr = __popcll(dm);
    for (int i = (int)blockIdx.x * NCT + tid; i < nr * (HD / 4); i += (int)GDIM * NCT) {
      unsigned long long m = dm;
      for (int k = i / (HD / 4); k > 0; --k) m &= m - 1;  // drop the lower dirty rows: row = the k-th one
      __stcg(reinterpret_cast<float4*>(yo + (size_t)(__ffsll((long long)m) - 1) * HD) + i % (HD / 4), make_float4(0.f, 0.f, 0.f, 0.f));
    }
  }
  __syncthreads();
#else
  route(p, S);
#endif
  if (tid == 0) STAMP(1);
  TLC_(20, 0);
  if (tid >= NCT) {  // producer warpgroup: one thread streams the ring, then the warpgroup exits
    setmaxnreg_dec<PREG>();
#if MCLS == 3
    if (S.fatcta) {  // fat CTA: weights (warp 8) and x / inter (warp 10) producers
      if ((tid >> 5) == NCW) fat_wproducer(p, S);
      else if ((tid >> 5) == NCW + 2) fat_xproducer(p, S);
      return;
    }
#endif
    if (tid == NCT) producer(p, S);
    else if ((tid >> 5) == NCW + 1) helper(p, S);
    return;
  }
  setmaxnreg_inc<CREG>();
#if MCLS != 1
  route_fill(p, S);
#endif
#if MCLS == 3
  if (tid == 0) XST(2);
#endif
  TLC_(15, 0);
#if MCLS == 3
  if (S.fatcta) fat_consumer(p, S);
  else
#endif
  consumer(p, S);
  if (tid == 0) STAMP(6);
  if (NOGRID) return;  // dev: no grid barrier / final pass (profiler-safe; output invalid)
#if MCLS == 1
  finish1(S, p.ids, p.tw, p.pnw, p.ybuf, p.out, p.bar, p.dbg, PM, PLO, PNLOC, S.ybp, S.c1);
#else
  finish(p, S);
  if (tid == 0) STAMP(8);
#endif
  TLC_(18, 0);
#if TIMELINE
  if (tid == 0) { S.tlsync[2] = tl_gtime(); S.tlsync[3] = tl_clock(); }
  cbar();
  if (p.dbg) {
    unsigned* out = reinterpret_cast<unsigned*>(p.dbg) + (size_t)blockIdx.x * TLCAP;
    for (int i = tid; i < 4; i += NCT) out[i] = S.tlsync[i];
    for (int i = tid; i < TLN; i += NCT) out[4 + i] = S.tl[i];
  }
#endif
}

}  // namespace

#if MCLS == 3
void launch(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor wA, torch::Tensor wB,
            torch::Tensor gs13, torch::Tensor gs2, torch::Tensor pnw, torch::Tensor ybuf, torch::Tensor out,
            torch::Tensor bar, torch::Tensor dbg, torch::Tensor wF, torch::Tensor fsc, int64_t lo, int64_t nloc, int64_t grid) {
  Params p;
  p.wF = wF.data_ptr<uint8_t>();
  p.fsc = fsc.data_ptr<uint8_t>();
#else
void launch(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor wA, torch::Tensor wB,
            torch::Tensor gs13, torch::Tensor gs2, torch::Tensor pnw, torch::Tensor ybuf, torch::Tensor out,
            torch::Tensor bar, torch::Tensor dbg, int64_t lo, int64_t nloc, int64_t grid) {
  Params p;
#endif
  p.dbg = dbg.numel() ? reinterpret_cast<unsigned long long*>(dbg.data_ptr<int64_t>()) : nullptr;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ids = ids.data_ptr<int>();
  p.tw = tw.data_ptr<float>();
  p.wA = wA.data_ptr<uint8_t>();
  p.wB = wB.data_ptr<uint8_t>();
  p.gs13 = gs13.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.pnw = reinterpret_cast<const __nv_bfloat16*>(pnw.data_ptr());
  p.ybuf = ybuf.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.bar = reinterpret_cast<unsigned*>(bar.data_ptr<int>());
  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
  TORCH_CHECK((MFIX == 0 || p.M == MFIX) && (EPFIX == 0 || (lo == 0 && nloc == 32)) && (GFIX == 0 || grid == GFIX),
              "moe_fsk: this build's compiled-in M / expert range / grid");
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(moe_fsk, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(Smem));
    attr = true;
  }
  moe_fsk<<<(int)grid, NTH, sizeof(Smem), at::cuda::getCurrentCUDAStream()>>>(p);
}
"""

CPP_DECL = ("void launch(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor wA, torch::Tensor wB, "
            "torch::Tensor gs13, torch::Tensor gs2, torch::Tensor pnw, torch::Tensor ybuf, torch::Tensor out, "
            "torch::Tensor bar, torch::Tensor dbg, int64_t lo, int64_t nloc, int64_t grid);")
CPP_DECL3 = ("void launch(torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor wA, torch::Tensor wB, "
             "torch::Tensor gs13, torch::Tensor gs2, torch::Tensor pnw, torch::Tensor ybuf, torch::Tensor out, "
             "torch::Tensor bar, torch::Tensor dbg, torch::Tensor wF, torch::Tensor fsc, int64_t lo, int64_t nloc, "
             "int64_t grid);")  # (M > 32: + the fat copies and scratch)
# fat scratch bytes (the kernel's FSC_* layout)
_MAXJ = NLOC + MAXM * 8 // 16
_FSLOTS = 160
_XROWS = MAXM * 8 + 8 * _MAXJ
FSC_BYTES = ((_MAXJ * 17 + 2 * _FSLOTS * 2) * 4 + 255) // 256 * 256 + 2 * _FSLOTS * 2 * (2 * 8 * 512) * 4 + 2 * _XROWS * H * 2


# ---------------------------------------------------------------------------------------------- M > 32: moe_wsk
# The upstream WGS build (see the notices at the top): one persistent kernel, 16 compute warps (4 warpgroups of 64
# rows) + a weights and an x producer warp per CTA; every local expert's routes become jobs (chunks of 64 tokens, or
# one job of <= 8), run as 256-row units of 16 K-stages on RS-wgmma m64nNk16; one cost-weighted stream-K over all
# units splits phase A (w13 + SwiGLU) and then phase B (w2) over all CTAs; a grid barrier; a per-token final pass.
WSK_SRC = r"""
#define WSK_PXF 4
#define WSK_TAILZ 1

// muse_moe_w4a16 v2: one persistent kernel: routing prologue, GEMM1+SwiGLU, GEMM2+norm stats, final norm/sum.
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#ifndef WSK_DEBUG
#define WSK_DEBUG 0
#endif
#ifndef WSK_NS
#define WSK_NS 4
#endif
#ifndef WSK_FNST
#define WSK_FNST 4
#endif
#ifndef WSK_USE_TMA
#define WSK_USE_TMA 1
#endif
#ifndef WSK_TWOACC
#define WSK_TWOACC 1
#endif
#ifndef WSK_NACC
#define WSK_NACC 2
#endif
#ifndef WSK_BEPI
#define WSK_BEPI 0
#endif
#ifndef WSK_FPF
#define WSK_FPF 4
#endif
#ifndef WSK_RLOAD
#define WSK_RLOAD 1  // routing: all topk_ids loads issued before the smem stores
#endif
#ifndef WSK_SKSC2
#define WSK_SKSC2 0  // skinny dequant: one scale build per row pair, HMUL2 half broadcasts (MID: +0.8% at bs16 with
                     // WSK_FTSC2; the TINY builds measured -0.5%, so off by default)
#endif
#ifndef WSK_FTSC2
#define WSK_FTSC2 0  // fat dequant (WGALU scales): HMUL2 half broadcasts instead of byte_perm duplicates
#endif
#ifndef WSK_F1EARLY
#define WSK_F1EARLY 1  // tiny builds: FAST1 warp issues its topk loads before lane 0's barrier inits
#endif
#ifndef WSK_WGSFINSS
#define WSK_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)
#endif
#ifndef WSK_WGSDESC0
#define WSK_WGSDESC0 1  // WGS: x descriptor / code pointer from a per-segment slot-0 base + slot offset
#endif
#ifndef WSK_WGSSC2
#define WSK_WGSSC2 1  // WGS: scale layout [j][h] (template_v34 _wgs_copy) and one scale build per k16 step
#endif
#ifndef WSK_FINCOL
#define WSK_FINCOL 1
#endif
#ifndef WSK_WGMIN
#define WSK_WGMIN 9
#endif
#ifndef WSK_WGALU
#define WSK_WGALU 1
#endif
#ifndef WSK_XPRE
#define WSK_XPRE 1
#endif
#ifndef WSK_PROBE
#define WSK_PROBE 0
#endif
#ifndef WSK_EPI4
#define WSK_EPI4 1
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define FAST1_ARCH 1
#else
#define FAST1_ARCH 0
#endif
#ifndef WSK_FAST1
#define WSK_FAST1 3
#endif
#define FAST1_ON (WSK_FAST1 > 0 && WSK_TINY && FAST1_ARCH && WSK_USE_TMA)
#ifndef WSK_CPFF
#define WSK_CPFF 1
#endif
#ifndef WSK_FCOSTBB
#define WSK_FCOSTBB WSK_FCOSTB
#endif
#ifndef WSK_FCOSTSB
#define WSK_FCOSTSB WSK_FCOST
#endif
#ifndef WSK_DYN
#define WSK_DYN 1
#endif
#ifndef WSK_DYNK
#define WSK_DYNK 4
#endif
#ifndef WSK_TDYN
#define WSK_TDYN 0
#endif
#define SKDYN (WSK_DYN && (!WSK_TINY || WSK_TDYN) && FAST1_ARCH && WSK_USE_TMA && WSK_SKT == 8 && !WSK_XPF && !WSK_NOLOAD)
#ifndef WSK_FT_T
#define WSK_FT_T 64
#endif
#ifndef WSK_SPLIT
#define WSK_SPLIT 0  // skinny-only build with experts of > SK_T tokens split into <= SK_T-token jobs (MID, Oct 26)
#endif
#ifndef WSK_TINY
#define WSK_TINY 0
#endif
#ifndef WSK_NW
#define WSK_NW 8
#endif
#ifndef WSK_EARLYN
#define WSK_EARLYN 1
#endif
#ifndef WSK_BIGM
#define WSK_BIGM 64
#endif
#ifndef WSK_XPF2
#define WSK_XPF2 1
#endif
#ifndef WSK_XPF
#define WSK_XPF 0
#endif
#ifndef WSK_CPF
#define WSK_CPF 1
#endif
#ifndef WSK_FATSTATIC
#define WSK_FATSTATIC 1
#endif
#ifndef WSK_FCOST
#define WSK_FCOST 40
#endif
#ifndef WSK_FCOST2
#define WSK_FCOST2 WSK_FCOST
#endif
#ifndef WSK_FCOSTB
#define WSK_FCOSTB 40
#endif
#ifndef WSK_FCOSTB2
#define WSK_FCOSTB2 WSK_FCOSTB
#endif
#ifndef WSK_WS
#define WSK_WS 0  // tiny build: one extra helper warp issues the ring's TMA copies and runs every skinny epilogue
#endif
#ifndef WSK_WSDYN
#define WSK_WSDYN 0  // WS: dynamic unit claiming: each phase = static equal slices of the first units, then a pool
                     // of the last max(G, nS >> WSK_WSDYNS) units claimed one at a time (one atomic in flight) by the
                     // helper warp, which owns the whole unit sequence (both phases) and publishes it in S.uid
#endif
#ifndef WSK_WSDYNS
#define WSK_WSDYNS 2
#endif
#ifndef WSK_LAUNCHCHK
#define WSK_LAUNCHCHK 0  // dev: check the launch and synchronize after it (reports smem size and the CUDA error)
#endif
#ifndef WSK_WGSX
#define WSK_WGSX 0  // dev: 1 = WGS without the wgmma, 2 = WGS phases skipped
#endif
#ifndef WSK_WGSREL32
#define WSK_WGSREL32 0  // WGS: every consumer lane arrives on the empty slot (else lane 0 of each warp)
#endif
#ifndef WSK_WGS
#define WSK_WGS 0  // tiny build on RS-wgmma: 4 consumer warpgroups split K of 64-row units, plus a TMA producer warp
#endif
#ifndef WSK_WGSREG
#define WSK_WGSREG 0   // WGS: consumer registers per thread via setmaxnreg: the producers form a full warpgroup (warps
                       // 16 weights, 17 x, 18-19 idle) that releases its registers (dec 24) so the 4 consumer
                       // warpgroups can grow (inc WSK_WGSREG): per SM quadrant 4 x WSK_WGSREG + 24 <= 512 -> up to 120
#endif
#ifndef WSK_WGSREGP
#define WSK_WGSREGP 32  // registers kept by the producer warpgroup (its TMA loops use R0..R15). The setmaxnreg pool holds
                        // only what the CTA released: 4 x (96 - WSK_WGSREGP) must cover 16 x (WSK_WGSREG - 96), i.e.
                        // WSK_WGSREG <= 112 at 32 (120 with 24 released only 288 of the 384 needed: TRY_ALLOC spins forever)
#endif
#if WSK_WGSREG
#undef WSK_WGSPR
#define WSK_WGSPR 0    // (the x producer must not call wgs_ranges after its dealloc: thread 0 computes the ranges)
static_assert(16 * (WSK_WGSREG - 96) <= 4 * (96 - WSK_WGSREGP) && WSK_WGSREG % 8 == 0 && WSK_WGSREGP % 8 == 0 && WSK_WGSREGP >= 24,
              "WSK_WGSREG: the consumers can only take what the producer warpgroup released (launch allocation 96)");
#endif
#ifndef WSK_WGSFOLD
#define WSK_WGSFOLD 0  // WGS: no producer warps: lane 0 of warp 0 issues the weight and x TMAs between its own k16
                       // steps (polls, never blocking except for the stage about to be consumed), so the CTA is
                       // exactly 4 warpgroups (512 threads) and ptxas can allocate 128 registers per thread
#endif
#if WSK_WGSFOLD
#undef WSK_WGSPR
#define WSK_WGSPR 0    // (no x producer warp: thread 0 computes the stage ranges after the gather)
#endif
#ifndef WSK_WGSNWG
#define WSK_WGSNWG 4  // WGS consumer warpgroups: 4 (256-row units, 1 CTA per SM) or 2 (128-row units = half of the
                      // stored 256-row stage block, 2 CTAs per SM: two independent rings per SM at the same bytes in
                      // flight; needs WSK_NW = 8 and a <= 113 KB smem footprint: FT_T 32, 3 weight + 2 x slots)
#endif
#if WSK_WGS && !(WSK_NW == 4 * WSK_WGSNWG && !WSK_FAST1 && WSK_PRMTSC && !WSK_WS && WSK_FINCOL)
#error "WSK_WGS: 4 warps per consumer warpgroup, PRMT scales, column final pass, no FAST1 / WS"
#endif
#if WSK_WGS && WSK_WGSNWG != 4 && WSK_WGSNWG != 2
#error "WSK_WGSNWG: 4 or 2"
#endif
#ifndef WSK_FDIV
#define WSK_FDIV 1  // SwiGLU's divide as MUFU.RCP + FMUL (no IEEE div.rn slow-path call in the epilogue)
#endif
#if WSK_FDIV
#define SILU_DIV(a, b) __fdividef((a), (b))
#else
#define SILU_DIV(a, b) ((a) / (b))
#endif
#ifndef WSK_UWARP
#define WSK_UWARP 1  // warp index through a shuffle, so ptxas can keep warp-derived values in uniform registers
#endif
#if WSK_UWARP
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#else
#define WARP_IDX(t) ((t) >> 5)
#endif
#ifndef WSK_DQ7
#define WSK_DQ7 0
#endif
#ifndef WSK_DQIMAD
#define WSK_DQIMAD 1
#endif
#ifndef WSK_PRMTSC
#define WSK_PRMTSC 0
#endif
#ifndef WSK_FINPF
#define WSK_FINPF 0   // skinny builds: final item's topk_w / pos before the barrier, ss + ybuf loads batched (Oct 26, bf16)
#endif
#ifndef WSK_XNOLUT
#define WSK_XNOLUT 0
#endif
#ifndef WSK_XNODQ
#define WSK_XNODQ 0
#endif
#ifndef WSK_XNOMMA
#define WSK_XNOMMA 0
#endif
#ifndef WSK_WSNOC
#define WSK_WSNOC 0  // dev: tiny WS builds without the dequant / MMA loop: the ring, x loads, handoffs and epilogues
                     // run as usual over zero partials (the weights-only stream time of the same expert set)
#endif
#ifndef WSK_WSNR
#define WSK_WSNR 4  // partial-sum buffers between the compute warps and the helper warp
#endif
#if WSK_WS && !(WSK_TINY && WSK_FAST1 && WSK_USE_TMA && WSK_FATSTATIC)
#error "WSK_WS: tiny TMA build with FAST1 only"
#endif
#ifndef WSK_NOLOAD
#define WSK_NOLOAD 0
#endif
#ifndef WSK_RLDIST
#define WSK_RLDIST 32  // WSK_ROUTE_LOGITS: above this many tokens the selection is distributed over the CTAs (token t by
                       // CTA t mod G), published in global memory and followed by a grid barrier; up to it every CTA
                       // selects every token itself (the tiny FAST1 builds always do)
#endif
#ifndef WSK_ROUTE_LOGITS
#define WSK_ROUTE_LOGITS 0  // routing in the kernel from the router logits (fp32 [M, 256]) and bias (fp32 [256]):
                            // scores = sigmoid(logit * ROUTER_MULTIPLIER), top-8 of scores + bias (ties: lower id),
                            // weights = chosen scores / (sum + 1e-15), local id = (id - local_start) mod 256 if < 32;
                            // the decode layer's _route_split formula, bit-for-bit (ex2.approx + div.full as Triton)
#endif
#ifndef WSK_NOCOMPUTE
#define WSK_NOCOMPUTE 0
#endif

#ifndef WSK_PXF
#define WSK_PXF 3  // proxy fences between generic accesses and the TMA's async-proxy accesses of the same memory:
                   //   1: consumer side, before the compute warps free a weight slot (their ld.shared reads, then the
                   //      TMA's writes into the slot);
                   //   2: writer side, before xA / xB (read by other CTAs' bulk copies) are released;
                   //   4: producer side instead of 1 and 2: the producer thread fences after its acquire (the empty-
                   //      slot wait; the xready / doneA polls) and before it issues the TMA. A proxy fence may sit
                   //      anywhere on the release -> acquire chain, but in the CTA that performs the non-generic
                   //      access (dev/wf8_NOTES.md), which is the producer's;
                   //   16, 32 (dev): also before an x slot is freed in / at the end of a segment; off: the consumers
                   //      read x slots only through wgmma (async proxy), so there is no generic access to order (and
                   //      the in-loop one makes ptxas serialize every wgmma, C7513)
#endif
#ifndef WSK_MFIX
#define WSK_MFIX 0   // the token count compiled in (prepare(): one build per scored M > 32); 0: p.M
#endif
#ifndef WSK_EPFIX
#define WSK_EPFIX 0  // 1: the local experts are 0 .. 31, as constants (the only range kernel_fn sends here); 0: p.lo, p.nloc
#endif
#ifndef WSK_GFIX
#define WSK_GFIX 0   // the grid compiled in (prepare() knows the SM count); 0: gridDim.x
#endif
#define WPM (WSK_MFIX ? WSK_MFIX : p.M)
#define WPLO (WSK_EPFIX ? 0 : p.lo)
#define WPNLOC (WSK_EPFIX ? 32 : p.nloc)
#define WGDIM (WSK_GFIX ? (unsigned)WSK_GFIX : gridDim.x)
namespace wsk {

#ifndef WSK_L2H
#define WSK_L2H 1
#endif
#if WSK_L2H
// L2 policies (the standard evict-first / evict-last policy words): weights stream through once (evict first); inter and ybuf are re-read later in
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
constexpr int NW = WSK_NW, NT = NW * 32;
constexpr int NTL = NT + (WSK_WGS ? (WSK_WGSFOLD ? 0 : WSK_WGSREG ? 128 : 64) : WSK_WS ? 32 : 0);  // + helper warp (WS) | weights and x producer warps (WGS)  // launched: NT compute threads (+ helper warp | WGS producer warp + epilogue warpgroup)
constexpr int NRB = WSK_WS ? WSK_WSNR : 2;   // cross-warp partial-sum buffers
constexpr int WGS_GRIDX = (WSK_WGS && WSK_WGSNWG == 2) ? 2 : 1;  // CTAs per SM (the launch grid = SMs x this)
#ifndef WSK_WSWARM
#define WSK_WSWARM 0  // WS tiny builds: the helper warp runs its two epilogue code paths once with nothing to store before
                      // the first unit arrives (instruction fetch: the first real epilogue took ~5 us on a cold code path
                      // under the saturated memory system, later ones 0.2-0.5 us; the backlog delayed the doneA credits)
#endif
#ifndef WSK_WSH0
#define WSK_WSH0 0  // WS tiny builds: the helper warp is HARDWARE warp 0 (the oldest warp of the CTA, which a greedy-then-
                    // oldest scheduler prefers over the ALU-saturating compute warps; as the youngest warp its first
                    // epilogue took ~5 us and its credits lagged the hand-offs by 1-5 us: set V/W stamps); the logical
                    // thread index TIDX is rotated so that hardware warps 1.. are the compute warps 0..
#endif
#if WSK_WSH0 && !WSK_WS
#error "WSK_WSH0 needs the WS helper warp"
#endif
#if WSK_WSH0
#define TIDX ((threadIdx.x + NT) % NTL)
#else
#define TIDX threadIdx.x
#endif
#if WSK_WS || WSK_WGS
// CTA barrier over the NT compute threads only (the helper warp syncs with them through mbarriers and barrier 2)
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTL) : "memory")
#else
#define CTA_SYNC() __syncthreads()
#endif
constexpr int NCH = 64 / NW;     // 64-K chunks per warp in a skinny unit (4096 / NW K per warp)
#ifndef WSK_SKT
#define WSK_SKT 8
#endif
#if WSK_SKT > 8 && WSK_EPI4
#error "WSK_EPI4 assumes single-tile skinny jobs"
#endif
constexpr int SK_T = WSK_SKT;   // max tokens of a skinny job (8: 1 n-tile; 16: 2 n-tiles via smem x)
constexpr int RED_W = WSK_SKT > 8 ? 8 : 4;
static_assert(!WSK_WS || WSK_SKT == 8, "WSK_WS assumes single-tile skinny jobs");
constexpr int FT_T = WSK_FT_T;   // max tokens of a fat job (longer jobs are split into chunks)
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;   // 16-row blocks
constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
constexpr int BFLAG = 1 << 30;  // uslot: a phase-B unit prefetched at the end of phase A
// dynamic tail: the last pool units of a phase's skinny work are claimed at run time (WSK_DYNK per CTA)
__device__ __forceinline__ int dyn_pool(int nS, int G) {
#if WSK_WSDYN
  const int d = max(G, nS >> WSK_WSDYNS);
  return d < nS ? d : nS;
#else
  const int d = G * WSK_DYNK;
  return SKDYN ? (d < nS ? d : nS) : 0;
#endif
}
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(WSK_NSF <= 7 && WSK_NS <= 5, "barrier slots");   // 256-row blocks (fat units)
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
  const float* logits;   // WSK_ROUTE_LOGITS: router logits [M, 256] fp32
  const float* rbias;    // WSK_ROUTE_LOGITS: router bias [256] fp32
  const int* lsp;        // WSK_ROUTE_LOGITS: local_start (device int32), or null -> lo
  int* gid_out;          // WSK_ROUTE_LOGITS: chosen global expert ids [M, 8] (written by CTA 0)
  const float* rsp;      // WSK_ROUTE_LOGITS: pre-expert RMS partials [M, 128] fp32 (sum of squares of the pooled row
                         // over 128 slices) or null; rs_t = rsqrt(sum / 4096 + 1e-5) scales GEMM1's output per token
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
#if WSK_ROUTE_LOGITS && !WSK_PRMTSC
  float rs_[256];   // per-token GEMM1 scale (PRMT builds alias the unused LUT)
#endif
#if !WSK_WGS
  float red[NRB][NW][32][RED_W];  // per-unit cross-warp partial sums
#else
  float red[1][1][1][RED_W];      // (the skinny paths that use it are not run in WGS builds)
#endif
#if WSK_WS
  uint64_t wse[8], wsrf[8], wsre[8];  // WS: ring slot released by all compute warps / partials ready / buffer free
  int wsr[4];                          // WS: this CTA's phase A and phase B unit ranges
  int wsd[4];                          // WSDYN: pool bounds [nAs, nA) and [nBs, nB)
  int uid[8];                          // WSDYN: unit of sequence index q at q & 7: (q << 16) | (PB << 15) | v
#if WSK_WSHP
  float hgs[2][32];                    // WSHP: per-expert gsA / gsB (all local experts)
  alignas(16) __nv_bfloat16 hnw[HD];   // WSHP: post-norm weights (cp.async 16 B copies)
#endif
#endif
#if WSK_WGS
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
#if WSK_WGS
  int wgr[4];         // WGS: this CTA's phase A and phase B unit ranges
  int wgd[4];         // WGSDYN: pool stage ranges [Ts, T) per phase
  int wseg[16];       // WGSDYN: published pieces (tag << 20 | u << 8 | s0 << 4 | s1 - 1), index k & 15
#endif
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];     // WSK_SPLIT: FAST1 per-expert entry counts (the preissue's job -> expert map)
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

#if WSK_ROUTE_LOGITS
__device__ __forceinline__ float* rs_ptr(Smem& S) {
#if WSK_PRMTSC
  return reinterpret_cast<float*>(S.lut);
#else
  return S.rs_;
#endif
}
#define RS_T(tok) (rs_ptr(const_cast<Smem&>(S))[(tok)])
#else
#define RS_T(tok) 1.f
#endif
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
#if WSK_ROUTE_LOGITS
#define TOPKW(i) __ldcg(p.topk_w + (i))  // written by CTA 0 in this launch (visible after the grid barrier)
#else
#define TOPKW(i) p.topk_w[i]
#endif
#define DBGP(k) do { if (WSK_DEBUG && TIDX == 0 && p.dbg) p.dbg[(size_t)WGDIM * 13 + (size_t)blockIdx.x * 4 + (k)] = gtimer(); } while (0)
#define DBG(k) do { if (WSK_DEBUG && TIDX == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)
// tiny (WS) builds: the same slots as DBGP (prologue) and the WGS producer-stall counters, stamped by whichever single
// thread runs the site (the caller guards): DBGPX(0) first weight unit issued, (1) first phase-B unit landed, (2) first
// phase-B gate passed, (3) first phase-B unit issued; DBGT(0) helper epilogues done, (1) grid barrier arrival,
// (3) last phase-A unit landed
#define DBGPX(k) do { if (WSK_DEBUG && p.dbg) p.dbg[(size_t)WGDIM * 13 + (size_t)blockIdx.x * 4 + (k)] = gtimer(); } while (0)
#define DBGT(k) do { if (WSK_DEBUG && !WSK_WGS && p.dbg) p.dbg[(size_t)WGDIM * 8 + (size_t)blockIdx.x * 4 + (k)] = gtimer(); } while (0)
// DBGU(k), k < 8: tiny builds, slots after the WGS per-warpgroup region: (0) helper: first phase-A credit, (1) last credit,
// (2) consumer: second phase-B job gate passed, (3) helper: first phase-A epilogue done; (4) / (5) consumer thread 0:
// ns waited on the helper (partial buffer free) in phase A / B, (6) / (7) ns waited on the ring (unit landing) in A / B
#define DBGU_PTR(k) (p.dbg + (size_t)WGDIM * 17 + (size_t)blockIdx.x * 8 + (k))
#define DBGU(k) do { if (WSK_DEBUG && p.dbg) *DBGU_PTR(k) = gtimer(); } while (0)
// DBGV(k), k < 8: helper warp accounting (tiny builds): (0) ns in __threadfence before the doneA credits, (1) gtimer after
// the phase-A epilogue of unit q = 3, (2) consumer thread 0: gtimer after the hand-off (CTA barrier) of unit q = 3,
// (3) / (6) helper ns waiting for partials (wsrf) in phase A / B, (4) / (7) helper ns in epilogues A / B, (5) helper ready
#define DBGV_PTR(k) (p.dbg + (size_t)WGDIM * 25 + (size_t)blockIdx.x * 8 + (k))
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
#if WSK_DQ7
  // DQ7 bit layout (template DQ7 = True): 7 ALU + 2 IMAD.SHL per 8 weights. Register sources partition the word:
  // r0 bits as stored, r1 = word << 4, r2 = rotl 10, r3 = word << 6 (6 bits) | rotl 14 (the two e1 bits)
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  return;
#endif
#if WSK_DQIMAD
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

#if WSK_ROUTE_LOGITS
// ---------------------------------------------------------------- in-kernel top-8 routing from the router logits
// Triton's tl.sigmoid(x) = 1 / (1 + exp(-x)) with exp lowered to ex2.approx.f32(x * log2e) and / to div.full.f32:
// the same instructions here, so the scores (and the selection) match the layer's _route_split kernel bit for bit.
__device__ __forceinline__ float ex2_approx(float x) { float y; asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float div_full(float a, float b) { float y; asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b)); return y; }
__device__ __forceinline__ float sigmoid_tl(float x) { return div_full(1.f, 1.f + ex2_approx((-x) * 1.4426950408889634f)); }
// one warp selects token t's experts: lane l holds experts 8 l .. 8 l + 7; 8 rounds of (lane-local strict max, lowest k
// on ties; butterfly max over the lanes keeping value desc, index asc; the winner masked to -inf). Writes S.eid (local
// ids) for this CTA; CTA 0 also writes the global ids and the renormalized weights (read by the final pass of every
// CTA after the grid barrier).
__device__ __forceinline__ void route_select(const Params& p, Smem& S, int t, int lo, const float4 (&lq)[2], const float (&bv)[8],
                                             bool store_eid, bool store_out) {
  const int lane = TIDX & 31;
  const float lv[8] = {lq[0].x, lq[0].y, lq[0].z, lq[0].w, lq[1].x, lq[1].y, lq[1].z, lq[1].w};
  float sc[8], sel[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) { sc[k] = sigmoid_tl(lv[k] * 0.1767766952966369f); sel[k] = sc[k] + bv[k]; }
  int chosen[8];
  float w[8];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    float m = sel[0];
    int mi = 0;
#pragma unroll
    for (int k = 1; k < 8; ++k) if (sel[k] > m) { m = sel[k]; mi = k; }
    int gi = lane * 8 + mi;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float om = __shfl_xor_sync(0xffffffffu, m, off);
      const int oi = __shfl_xor_sync(0xffffffffu, gi, off);
      if (om > m || (om == m && oi < gi)) { m = om; gi = oi; }
    }
    // gi is warp-uniform: the winner's score from its lane, then masked
    const int kw = gi & 7;
    float v = sc[0];
#pragma unroll
    for (int k = 1; k < 8; ++k) v = (k == kw) ? sc[k] : v;
    w[r] = __shfl_sync(0xffffffffu, v, gi >> 3);
    chosen[r] = gi;
    if (lane == (gi >> 3)) {
#pragma unroll
      for (int k = 0; k < 8; ++k) sel[k] = (k == kw) ? -INFINITY : sel[k];
    }
  }
  const float sum = ((w[0] + w[1]) + (w[2] + w[3])) + ((w[4] + w[5]) + (w[6] + w[7]));
  const float den = sum + 1e-15f;
  if (lane < 8) {
    int g = chosen[0];
    float ww = w[0];
#pragma unroll
    for (int k = 1; k < 8; ++k) { g = (lane == k) ? chosen[k] : g; ww = (lane == k) ? w[k] : ww; }
    const int el = (g - lo + 256) & 255;  // the layer's local id: (id - local_start) mod 256, local if < 32
    if (store_eid) S.eid[t * 8 + lane] = (signed char)(el < WPNLOC ? el : -1);
    if (store_out) {
      p.gid_out[t * 8 + lane] = g;
      const_cast<float*>(p.topk_w)[t * 8 + lane] = div_full(ww, den);
    }
  }
}
#endif

// ---------------------------------------------------------------- routing prologue (every CTA, identical result)
__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = WPM * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#if WSK_ROUTE_LOGITS
  if (!WSK_TINY && WPM > WSK_RLDIST) {  // distributed selection: the global ids from every CTA (else S.eid is filled)
    const int lo = p.lsp ? __ldg(p.lsp) : WPLO;
#pragma unroll 4
    for (int i = tid; i < E; i += NT) {
      const int el = (__ldcg(p.gid_out + i) - lo + 256) & 255;
      S.eid[i] = (signed char)(el < WPNLOC ? el : -1);
    }
  }
#elif WSK_RLOAD && WSK_WGS  // (the small builds lose 1-2% with it: their E is at most 256)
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
        const int v[4] = {ev[k].x - WPLO, ev[k].y - WPLO, ev[k].z - WPLO, ev[k].w - WPLO};
        char4 c;
        c.x = (signed char)((v[0] >= 0 && v[0] < WPNLOC) ? v[0] : -1);
        c.y = (signed char)((v[1] >= 0 && v[1] < WPNLOC) ? v[1] : -1);
        c.z = (signed char)((v[2] >= 0 && v[2] < WPNLOC) ? v[2] : -1);
        c.w = (signed char)((v[3] >= 0 && v[3] < WPNLOC) ? v[3] : -1);
        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;
      }
    }
  }
#else
#pragma unroll 8
  for (int i = tid; i < E; i += NT) {
    int e = __ldg(p.topk_ids + i) - WPLO;
    S.eid[i] = (signed char)((e >= 0 && e < WPNLOC) ? e : -1);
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
    for (int w = 0; w < NW; ++w) { c[w] = (lane < WPNLOC) ? S.wc[w][lane] : 0; tot += c[w]; }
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
#if WSK_SPLIT
    static_assert(WSK_TINY, "WSK_SPLIT: skinny-only (tiny-style) build");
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
#if WSK_SPLIT
    for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); }
#else
    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
#endif
    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
    __syncwarp();
#if !WSK_WGS  // (the WGS build has no fat queue)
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
#if WSK_PROBE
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
// Units of the CTA's range stream through WSK_NS smem slots (TMA bulk copies on sm_90, cp.async elsewhere).
// All 8 warps work on the same unit, each on its own 512-K range, with x for that K range held in registers.
constexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;


__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#if WSK_PRMTSC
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
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;  // [32 KB codes | 4 KB scales]
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && WSK_USE_TMA
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
#else
  for (int i = TIDX; i < UNIT_BYTES / 16; i += NT)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(slot + i * 16)), "l"(src + i * 16));
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
#endif
}

template <bool PB>
__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && WSK_USE_TMA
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
  const bool cpf = WSK_CPF && !PB && cpf_ok;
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
    for (int i = pre; i < WSK_NS; ++i) {
      const int sl = (seq0 + i) % WSK_NS;
      if (i < nU) { ring_issue<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
  if (nU < WSK_NS) CTA_SYNC();  // pool slots filled by the prologue: their unit ids must be visible
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit's rows one unit ahead
  float nwc0 = 0.f, nwc1 = 0.f;
#if WSK_EPI4
  const int egg = ((tid >> 5) & 1) * 4 + ((tid & 15) >> 2);  // epilogue row group of this thread (4-warp layout)
#else
  const int egg = (tid & 31) >> 2;
#endif
  if (PB && tid < 128) {
    const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % WSK_NS] & ~BFLAG);
    const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);
    nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
  }
  int nproc = 0;
  for (int i = 0;; ++i) {
    int v;
    if (i < nU) {
      v = v0 + i;  // static units: no slot lookup
    } else {
      v = S.uslot[(seq0 + i) % WSK_NS];
      if (v < 0 || (!PB && (v & BFLAG))) break;  // pool exhausted (or phase B's prefetched units follow)
      v &= ~BFLAG;
    }
    const int j = njF + (v >> rsh), rb = v & (rbs - 1);
    float nwn0 = 0.f, nwn1 = 0.f;
    int vn = -1;
    if (PB) vn = i + 1 < nU ? v + 1 : S.uslot[(seq0 + i + 1) % WSK_NS];
    if (PB && tid < 128 && vn >= 0) {
      const int rbq = (vn & ~BFLAG) & (rbs - 1);
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
#if WSK_XPF
    if (!PB) {  // L2 prefetch of the x rows of the job starting WSK_NS units ahead
      const int va = v + WSK_NS;
      if (i + WSK_NS < nU && va / rbs != v / rbs) {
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
      two = (WSK_SKT > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % WSK_NS;
    const uint32_t par = (uint32_t)(((seq0 + i) / WSK_NS) & 1);
#if !WSK_NOLOAD
    mbar_wait(bars + sl, par);
#else
    if (i < WSK_NS) mbar_wait(bars + sl, par);
#endif
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if WSK_NW == 16
    // a warp covers half of an 8-warp K slice: its 4 chunks' scale bytes are 8 of the slice lane's 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#if WSK_NACC == 4
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#endif
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#if !WSK_NOCOMPUTE
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if WSK_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
#if WSK_SKSC2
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
#if WSK_NACC == 4
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#elif WSK_TWOACC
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
#if WSK_NACC == 4
    if (!two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
#elif WSK_TWOACC
    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
#endif
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#if WSK_SKT > 8
    if (two) *reinterpret_cast<float4*>(rd + 4) = make_float4(acc2[0], acc2[1], acc2[2], acc2[3]);
#endif
    CTA_SYNC();  // slot sl fully consumed; partials visible
    if (tid == 0) {
      if (i + WSK_NS < nU) { ring_issue<PB>(p, S, v + WSK_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
#if WSK_BEPI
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
#elif WSK_EPI4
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
  const bool cpf = WSK_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;
  for (int i = pre; i < WSK_NS; ++i) {
    const int sl = (seq0 + i) % WSK_NS;
    if (i < nU) ring_issue_all<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i - nU < nB) { ring_issue_all<true>(p, S, v0B + (i - nU), ring + sl * UNIT_BYTES, bars + sl); ++preB; }
  }
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;
  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit's rows one unit ahead
  float nwc0 = 0.f, nwc1 = 0.f;
#if WSK_EPI4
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
#if WSK_XPF
    if (!PB) {  // L2 prefetch of the x rows of the job starting WSK_NS units ahead
      const int va = v + WSK_NS;
      if (i + WSK_NS < nU && va / rbs != v / rbs) {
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
      two = (WSK_SKT > 8) && S.jC[j] > 8;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
    }
    const int sl = (seq0 + i) % WSK_NS;
    const uint32_t par = (uint32_t)(((seq0 + i) / WSK_NS) & 1);
#if !WSK_NOLOAD
    mbar_wait(bars + sl, par);
#else
    if (i < WSK_NS) mbar_wait(bars + sl, par);
#endif
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if WSK_NW == 16
    // a warp covers half of an 8-warp K slice: its 4 chunks' scale bytes are 8 of the slice lane's 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#if WSK_NACC == 4
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#endif
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#if !WSK_NOCOMPUTE
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if WSK_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
#if WSK_SKSC2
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
#if WSK_NACC == 4
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
#elif WSK_TWOACC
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
#if WSK_NACC == 4
    if (!two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
#elif WSK_TWOACC
    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
#endif
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#if WSK_SKT > 8
    if (two) *reinterpret_cast<float4*>(rd + 4) = make_float4(acc2[0], acc2[1], acc2[2], acc2[3]);
#endif
    CTA_SYNC();  // slot sl fully consumed; partials visible
#if !WSK_NOLOAD
    if (i + WSK_NS < nU) ring_issue_all<PB>(p, S, v + WSK_NS, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i + WSK_NS - nU < nB) {
      ring_issue_all<true>(p, S, v0B + (i + WSK_NS - nU), ring + sl * UNIT_BYTES, bars + sl);
      ++preB;
    }
#endif
#if WSK_BEPI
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
#elif WSK_EPI4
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
#if WSK_NOLOAD
  seq = seq0 + min(nU, WSK_NS);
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
#ifndef WSK_NSF
#define WSK_NSF 3
#endif
constexpr int NSF = WSK_NSF;
template <bool PB>
__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {
  const int nub = PB ? UB_B : UB_A;
  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && WSK_USE_TMA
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
#if WSK_WGALU
      // e4m3 -> bf16 without the LUT: bf16 bits (b << 4) hold value * 2^-120 (subnormal codes included), two exact
      // multiplies by 2^92 give value * 2^64 like the LUT; rows g | g+8 travel as one bf16x2
      const uint32_t K92 = 0x6D806D80u;  // bf16x2(2^92, 2^92)
      const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
#if WSK_FTSC2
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
#if WSK_NW == 8
  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);
#endif
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
#if WSK_NW == 8
    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
#endif
#if WSK_PRMTSC
    const uint32_t sg0 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2), sg80 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1);
#if WSK_NW == 8
    const uint32_t sg1 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2), sg81 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2 + 1);
#endif
#else
    const int sh = (cc & 1) * 16;
    const uint32_t sw0 = (cc < 2 ? sc0.x : sc0.y) >> sh;
#if WSK_NW == 8
    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;
#endif
    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];
#if WSK_NW == 8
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
#if WSK_NW == 8
        dq4((&w1.x)[s2], r0, r1, r2, r3);
        a1[h][0] = bmul2(r0, sg1); a1[h][1] = bmul2(r1, sg81); a1[h][2] = bmul2(r2, sg1); a1[h][3] = bmul2(r3, sg81);
#endif
      }
#pragma unroll
      for (int nt = 0; nt < NTT; ++nt) {
        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);
        mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);
#if WSK_NW == 8
        mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);
#endif
        mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);
#if WSK_NW == 8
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
#if WSK_FATSTATIC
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
  auto is_nat = [&](int j) { return BIG && WSK_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= WSK_WGMIN; };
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
  if (WSK_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);
  while (true) {
#if WSK_FATSTATIC
    const int un = u + WGDIM;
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
      if (WSK_XPRE) {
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
#if WSK_NW == 8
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
#if WSK_NW == 8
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
#if FAST1_ON || WSK_WGS
  return;  // the first units were issued at kernel start (FAST1), or the WGS producer warp owns the ring
#endif
  if (WSK_FATSTATIC && S.njF > 0) {  // fat units run first and own the ring region
    if (TIDX == 0) S.preissued = 0;
    return;
  }
  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, WGDIM);  // static part (the pool tail is claimed at run time)
  const float rG = __fdividef(1.f, (float)WGDIM);
  const int v0 = muldiv_g(nS, blockIdx.x, WGDIM, rG), v1 = muldiv_g(nS, blockIdx.x + 1, WGDIM, rG);
  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && WSK_USE_TMA
  // only the first unit, issued by the last warp so warp 0 (routing) is not held up; the ring prologue in
  // skinny_ring issues the rest after routing, so every CTA's first unit is served ahead of the second ones
  const int n = min(WSK_EARLYN, v1 - v0);
  if (TIDX == NT - 32) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
    S.preissued = n > 0 ? n : 0;
  }
#else
  const int n = min(WSK_NS, v1 - v0);
  for (int i = 0; i < n; ++i) ring_issue_all<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i);
  if (TIDX == 0) S.preissued = n > 0 ? n : 0;
#endif
}

// skinny share [v0, v1) of CTA c when nF fat units go round robin first: every CTA ends at the same modeled cost
#if WSK_WS
// ---------------------------------------------------------------- warp-specialized skinny ring (tiny build)
// The NW compute warps only wait for data, compute, release the slot and hand their partial sums over; the helper
// warp (threads NT..NT+31) issues every TMA copy as soon as all compute warps released a slot and runs every unit's
// epilogue, so no CTA-wide barrier sits in the per-unit loop.
#ifndef WSK_WSBL
#define WSK_WSBL 0
#endif
#ifndef WSK_WSBLK
#define WSK_WSBLK 1
#endif
// the last WSBLK units keep their partial buffers until the compute warps' own epilogues: WSBLK > WSNR deadlocks the
// partial ring (tuner, Oct 26: every WSNR=2 / WSBLK=3 config hung)
static_assert(!WSK_WS || !WSK_WSBL || WSK_WSBLK <= WSK_WSNR, "WSK_WSBLK must not exceed WSK_WSNR");
#ifndef WSK_WSB
#define WSK_WSB 0
#endif
#ifndef WSK_WSRF
#define WSK_WSRF 0
#endif
#ifndef WSK_WSHP
#define WSK_WSHP 0  // WS tiny builds: the helper warp copies its epilogue constants (per-job gsA / gsB, the 8 KB post-norm
                    // weights) into smem while the first units are in flight; measured without it the helper's first
                    // epilogue waits ~5 us on cold global loads under a saturated memory system and the backlog delays
                    // the doneA credits (the phase-B gate) by 2-4 us (set V stamps)
#endif
#ifndef WSK_WSSTR
#define WSK_WSSTR 0  // WS tiny builds: with up to this many skinny jobs, a CTA's units of each phase are the strided set
                     // {c + i G} of the job-major unit space (its share of EVERY job, in job order; phase-A credits per job
                     // as soon as the CTA's units of that job are done) instead of the contiguous range
                     // [nS c / G, nS (c + 1) / G): the B units of all jobs but the last stream and compute while the last
                     // job's phase A is still ending (set Q: at bs1 the 4 resident B units cost 5.4 us of compute after a
                     // gate that opens 1.3 us after the slowest CTA's phase A)
#endif
#ifndef WSK_PBPF
#define WSK_PBPF 0  // WS: L2 prefetch (evict_last) of this CTA's own phase-B units, in consumption order, issued by the
                    // helper warp a few lines per lane per phase-A unit; WSK_PBPF = grid-wide byte cap (per CTA: / G)
#endif
#ifndef WSK_WSER
#define WSK_WSER 0  // WSB: release the ring slot as soon as every warp holds the unit's codes and scales in registers
                    // (warp 0 refills it before the compute), so WSK_NS units stream while a unit is computed, not NS-1
#endif
static_assert(!WSK_WSER || WSK_WSB, "WSK_WSER needs the WSB loop");
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);
// WSK_WSSTR: the strided unit order (see the define); ws_str(S): active for this launch
__device__ __forceinline__ bool ws_str(const Smem& S) { return WSK_WSSTR && !WSK_SPLIT && S.njS <= WSK_WSSTR; }
__device__ __forceinline__ int ws_str_cnt(int nS) {  // this CTA's unit count of a phase of nS units
  const int c = blockIdx.x, G = WGDIM;
  return c < nS ? (nS - c + G - 1) / G : 0;
}
__device__ __forceinline__ int ws_str_jobcnt(int jr, int rbs) {  // this CTA's units of (skinny-relative) job jr
  const int c = blockIdx.x, G = WGDIM;
  const int x0 = jr * rbs, x1 = x0 + rbs;  // (x - c + G - 1) / G = ceil((x - c) / G) for x > c - G
  return (x1 - c + G - 1) / G - (x0 - c + G - 1) / G;
}
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  const int seq0 = seq;
  uint4 x0[2 * NCH];
  int curj = -1;
#if WSK_WSB && WSK_WSBL
  float lgs = 0.f;                             // the last phase-B unit's epilogue constants (warp 0)
  uint32_t lnw0 = 0u, lnw1 = 0u;                // (norm weights as raw bf16 bits)
#endif
  unsigned long long dbg_wland = 0, dbg_whelp = 0, dbg_t0 = 0;  // (debug) thread 0: ns waited on the ring / the helper
  bool dbg_g2 = false;
  for (int i = 0; i < nU; ++i) {
    const int v = (WSK_WSSTR && ws_str(S)) ? (int)blockIdx.x + i * (int)WGDIM : v0 + i;
    const int j = njF + v / rbs;
#if WSK_WSB && WSK_WSBL == 2
    if (PB && warp < WSK_WSBLK && i == nU - 1 - warp) {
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
        if (i == 0 && tid == 0) DBGPX(2);  // (debug) first phase-B job gate passed
        if (WSK_DEBUG && i > 0 && tid == 0 && !dbg_g2) { dbg_g2 = true; DBGU(2); }  // (debug) second job gate passed
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
    }
    const int q = seq0 + i;
    const int sl = q % WSK_NS;
#if WSK_NOLOAD
    if (q < WSK_NS)
#endif
    if (WSK_DEBUG && tid == 0) dbg_t0 = gtimer();
    mbar_wait(bars + sl, (uint32_t)((q / WSK_NS) & 1));
    if (WSK_DEBUG && tid == 0) dbg_wland += gtimer() - dbg_t0;
    if (WSK_DEBUG && tid == 0) {  // (debug) first unit of the phase landed / last phase-A unit landed
      if (i == 0) { if (PB) DBGPX(1); else DBG(7); }
      if (!PB && i == nU - 1) DBGT(3);
    }
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if WSK_NW == 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#if WSK_NACC == 4
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#endif
#if WSK_WSER
    // the unit's codes into registers first, then the slot is released (mbarrier arrive: release semantics order the
    // loads before it) and warp 0 refills it with unit q + NS while every warp computes
    uint4 wq[NCH];
#pragma unroll
    for (int c = 0; c < NCH; ++c) wq[c] = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wse + sl);
    if (warp == 0 && lane == 0) {
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + WSK_NS < N) {
        mbar_wait(S.wse + sl, (uint32_t)((q / WSK_NS) & 1));  // every warp holds its codes and scales
        ws_issue(p, S, q + WSK_NS, nA, S.wsr[0], S.wsr[2], ring);
      }
    }
#endif
#if !WSK_WSNOC
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
#if WSK_WSER
      const uint4 w = wq[c];
#else
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#endif
#if WSK_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#else
      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);
#if WSK_XNOLUT
      const uint32_t sg = 0x3F803F80u ^ (sw & 1), sg8 = 0x3F803F80u ^ (sw & 2);
#else
      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];
#endif
#endif
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,
                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        uint32_t r0, r1, r2, r3;
#if WSK_XNODQ
        r0 = ww[st]; r1 = ww[st] >> 1; r2 = ww[st] >> 2; r3 = ww[st] >> 3;
#else
        dq4(ww[st], r0, r1, r2, r3);
#endif
#if WSK_XNOMMA
        float* aa = (st & 1) ? acc2 : acc;
        aa[0] += __uint_as_float(bmul2(r0, sg) ^ b[2 * st]); aa[1] += __uint_as_float(bmul2(r1, sg8) ^ b[2 * st + 1]);
        aa[2] += __uint_as_float(bmul2(r2, sg)); aa[3] += __uint_as_float(bmul2(r3, sg8));
#elif WSK_NACC == 4
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
#else
        mma_bf16((st & 1) ? acc2 : acc, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
#endif
      }
    }
#else
    (void)sc; (void)x0; (void)k16;
#endif
#if WSK_NACC == 4 && !WSK_XNOMMA
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
#else
    acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3];
#endif
#if WSK_WSB
    // WSB: the compute warps keep the base loop's CTA barrier per unit (slot consumed + partials visible), thread 0
    // refills the slot (unless WSK_WSER refilled it before the compute) and hands the partial buffer to the helper
    // warp, which runs every epilogue off this loop
    const int bb = q % NRB;
    if (WSK_DEBUG && tid == 0) dbg_t0 = gtimer();
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer's previous unit
    if (WSK_DEBUG && tid == 0) dbg_whelp += gtimer() - dbg_t0;
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();
    if (WSK_DEBUG && !PB && q == 3 && tid == 0 && p.dbg) *DBGV_PTR(2) = gtimer();  // (debug) unit 3 handed off
    if (tid == 0) {
#if !WSK_WSER
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + WSK_NS < N) ws_issue(p, S, q + WSK_NS, nA, S.wsr[0], S.wsr[2], ring);
#endif
      if (!(WSK_WSBL && PB && i >= nU - WSK_WSBLK)) mbar_arrive1(S.wsrf + bb);   // WSBL: the last units stay with warps 0..K-1
    }
#else
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wse + sl);  // this warp is done reading the slot
#if WSK_WSRF
    if (warp == 0 && lane == 0) {  // refill this slot as soon as every compute warp released it (not the helper)
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + WSK_NS < N) { mbar_wait(S.wse + sl, (uint32_t)((q / WSK_NS) & 1)); ws_issue(p, S, q + WSK_NS, nA, S.wsr[0], S.wsr[2], ring); }
    }
#endif
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer's previous unit
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsrf + bb);
#endif
  }
#if WSK_WSB && WSK_WSBL
  if (PB && warp < WSK_WSBLK && warp < nU) {  // the CTA's last units: epilogues here, not behind the helper's queue
    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
    const int v = (WSK_WSSTR && ws_str(S)) ? (int)blockIdx.x + ul * (int)WGDIM : v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
    const int gg = lane >> 2, tt = lane & 3;
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    const int n0 = rb * 16 + gg;
#if WSK_WSBL == 2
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
  if (WSK_DEBUG && tid == 0 && p.dbg) { *DBGU_PTR(PB ? 5 : 4) = dbg_whelp; *DBGU_PTR(PB ? 7 : 6) = dbg_wland; }
  seq = seq0 + nU;
}

__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {
  const int sl = q % WSK_NS;
  if (WSK_DEBUG) { if (q == 0) DBGPX(0); if (q == nA) DBGPX(3); }  // (debug) first unit / first phase-B unit issued
  const bool st = WSK_WSSTR && ws_str(S);
  const int G = (int)WGDIM, c = (int)blockIdx.x;
  if (q < nA) ring_issue<false>(p, S, st ? c + q * G : a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);
  else ring_issue<true>(p, S, st ? c + (q - nA) * G : b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
}

__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = TIDX & 31;
#if WSK_WSHP
  {  // the epilogue constants into smem, issued now (kernel start) as asynchronous copies: a cold global load issued
     // during the weight stream waits 5-7 us (set V/W stamps), and a synchronous load here delays the CTA barrier;
     // all local experts (no routing needed); waited for just before the first epilogue
    const uint32_t s_nw = smem_u32(S.hnw), s_gs = smem_u32(&S.hgs[0][0]);
    const char* nw = reinterpret_cast<const char*>(p.normw);
    for (int i = lane; i < HD * 2 / 16; i += 32)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s_nw + i * 16), "l"(nw + i * 16) : "memory");
    if (lane < WPNLOC && lane < 32) {
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(s_gs + lane * 4), "l"(reinterpret_cast<const char*>(p.gsA + lane)) : "memory");
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(s_gs + 128 + lane * 4), "l"(reinterpret_cast<const char*>(p.gsB + lane)) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  }
#endif
  WS_JOIN();  // routing tables and this CTA's ranges are ready
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0);
  const int njF = S.njF;
  if (lane == 0)
    for (int q = S.preissued; q < WSK_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = (WSK_WSB && WSK_WSBL) ? N - min(WSK_WSBLK, b1 - b0) : N;
#if WSK_PBPF
  // phase-B L2 prefetch: the lines of this CTA's phase-B units [b0, b1) in consumption order, up to the byte cap,
  // spread over the phase-A units (pf_per lines per lane per unit); the weights' own TMAs stay evict_first / normal
  constexpr int PF_LPU = UNIT_BYTES / 128;  // 288 lines per unit
  const int pf_n = min((b1 - b0) * PF_LPU, (int)((WSK_PBPF / (long long)WGDIM) / 128));
  const int pf_per = nA > 0 ? (pf_n + nA * 32 - 1) / (nA * 32) : 0;
  int pf_i = 0;
  auto pf_issue = [&](int cnt) {
    for (int k = 0; k < cnt; ++k) {
      const int i = pf_i + lane + k * 32;
      if (i < pf_n) {
        const int u = i / PF_LPU, v = b0 + u;
        const int j = njF + (v >> RB_B_LOG), rb = v & (RB_B - 1);
        const unsigned char* src = p.wBu + ((size_t)S.jE[j] * RB_B + rb) * (size_t)UNIT_BYTES + (size_t)(i - u * PF_LPU) * 128;
        asm volatile("prefetch.global.L2::evict_last [%0];\n" ::"l"(src));
      }
    }
    pf_i += cnt * 32;
  };
  if (nA == 0) pf_issue((pf_n + 31) / 32);
#endif
#if WSK_WSHP
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");  // the epilogue constants have landed (every lane its own copies)
  __syncwarp();
#endif
  unsigned long long dv_fence = 0, dv_wA = 0, dv_wB = 0, dv_eA = 0, dv_eB = 0, dv_t = 0;  // (debug) helper accounting
  if (WSK_DEBUG && lane == 0 && p.dbg) *DBGV_PTR(5) = gtimer();
  for (int q = WSK_WSWARM ? -2 : 0; q < Nh; ++q) {
    const bool warm = WSK_WSWARM && q < 0;  // WSK_WSWARM: q = -2 warms the phase-A epilogue code, q = -1 the phase-B one (constant false otherwise)
#if !WSK_NOLOAD
    if (!WSK_WSRF && !WSK_WSB && lane == 0 && q + WSK_NS < N) {  // unit q + NS goes into unit q's slot once every compute warp released it
      mbar_wait(S.wse + q % WSK_NS, (uint32_t)((q / WSK_NS) & 1));
      ws_issue(p, S, q + WSK_NS, nA, a0, b0, ring);
    }
#endif
#if WSK_PBPF
    if (q < nA) pf_issue(q == nA - 1 ? (pf_n - pf_i + 31) / 32 : pf_per);
#endif
    const bool PB = warm ? (q == -1) : (q >= nA);
    const int v = warm ? 0 : (WSK_WSSTR && ws_str(S)) ? (int)blockIdx.x + (PB ? q - nA : q) * (int)WGDIM : (PB ? b0 + (q - nA) : a0 + q);
    const int rbs = PB ? RB_B : RB_A;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    const int bb = warm ? 0 : q % NRB;
    if (WSK_DEBUG) dv_t = gtimer();
    if (!warm) mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
    if (WSK_DEBUG) { const unsigned long long t1 = gtimer(); if (PB) dv_wB += t1 - dv_t; else dv_wA += t1 - dv_t; dv_t = t1; }
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    __syncwarp();
    if (!warm && lane == 0) mbar_arrive1(S.wsre + bb);  // buffer free again
    // sm: (row gg, token 2tt), (row gg, token 2tt+1), (row gg+8, token 2tt), (row gg+8, token 2tt+1)
    const int cnt = warm ? 0 : S.jC[j], st = S.jS[j], ce = S.jE[j];  // (warm: no token -> no store, no atomic)
    if (!PB) {
#if WSK_WSHP
      const float gsc = S.hgs[0][ce] * TWO62;
#else
      const float gsc = p.gsA[ce] * TWO62;
#endif
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        if (tk < cnt) {
          const float gsct = gsc * RS_T(S.ent[st + tk] >> 3);  // (WSK_ROUTE_LOGITS: per-token pre-expert RMS scale)
          const float gt = (h ? sm.y : sm.x) * gsct, up = (h ? sm.w : sm.z) * gsct;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      }
      if (!warm)
#if WSK_WSSTR
      if (ws_str(S)) {  // strided order: job j is credited as soon as this CTA's last unit of it is done (its B can start)
        if (q == nA - 1 || (((int)blockIdx.x + (q + 1) * (int)WGDIM) >> RB_A_LOG) != (v >> RB_A_LOG)) {
          if (WSK_DEBUG) dv_t = gtimer();
          __threadfence();
          if (WSK_DEBUG) dv_fence += gtimer() - dv_t;
          __syncwarp();
          if (lane == 0) {
            atomicAdd(p.doneA + j, ws_str_jobcnt(v >> RB_A_LOG, RB_A));
            if (WSK_DEBUG && p.dbg) { if (*DBGU_PTR(0) == 0ull) DBGU(0); DBGU(1); }  // (p.dbg is null in timing runs)
          }
        }
      } else
#endif
      if (q == nA - 1) {  // this CTA's phase A is done: credit its units to the jobs' counters
        if (WSK_DEBUG) dv_t = gtimer();
        __threadfence();
        if (WSK_DEBUG) dv_fence += gtimer() - dv_t;
        __syncwarp();
        if (lane == 0) {
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
            atomicAdd(p.doneA + jj, b - a);
          }
          if (WSK_DEBUG) { DBGU(0); DBGU(1); }
        }
      }
      if (WSK_DEBUG && q == 0 && lane == 0) DBGU(3);  // (debug) the helper's first phase-A epilogue done
    } else {
#if WSK_WSHP
      const int n0 = rb * 16 + gg;
      const float gsc = S.hgs[1][ce] * TWO62;
      const float nw0 = 1.f + __bfloat162float(S.hnw[n0]), nw1 = 1.f + __bfloat162float(S.hnw[n0 + 8]);
#elif WSK_WSH0
      // (statement order of the MID build measured on the H200, Oct 28: ptxas schedules the two orders differently)
      const int n0 = rb * 16 + gg;
      const float gsc = p.gsB[ce] * TWO62;
      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#else
      const float gsc = p.gsB[ce] * TWO62;
      const int n0 = rb * 16 + gg;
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
    if (WSK_DEBUG) {  // (debug) epilogue time of this unit; the unit-3 phase-A epilogue end stamp
      const unsigned long long t2 = gtimer();
      if (PB) dv_eB += t2 - dv_t; else dv_eA += t2 - dv_t;
      if (!PB && q == 3 && lane == 0 && p.dbg) *DBGV_PTR(1) = t2;
    }
  }
  if (WSK_DEBUG && lane == 0 && p.dbg) { *DBGV_PTR(0) = dv_fence; *DBGV_PTR(3) = dv_wA; *DBGV_PTR(4) = dv_eA; *DBGV_PTR(6) = dv_wB; *DBGV_PTR(7) = dv_eB; }
  __threadfence();
  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier
}
#endif

#if WSK_WSDYN
// ---------------------------------------------------------------- WSDYN: dynamic unit claiming on the WS ring
// A CTA's unit sequence q = 0, 1, ... is: its static phase-A slice [wsr[0], wsr[1]), then phase-A pool units claimed
// from p.ctr[0] (pool = [wsd[0], wsd[1])), then its static phase-B slice, then phase-B pool units (p.ctr[1]). The
// helper warp's lane 0 owns the sequence: it claims (one atomic kept in flight), publishes S.uid[q & 7] and issues the
// TMA into slot q % NS as soon as every compute warp holds unit q's codes (S.wse). The compute warps follow S.uid and
// never issue. Phase-A credits to doneA[j] come from the helper (per-job counts in S.dync) once its last phase-A
// epilogue is done. The last sequence entry is WSD_END.
static_assert(!WSK_WSDYN || (WSK_WS && WSK_WSB && WSK_NW == 8 && WSK_SKT == 8 && WSK_FAST1 > 0 && WSK_TINY), "WSK_WSDYN: WSB tiny build");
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
#ifndef WSK_WSDYNC
#define WSK_WSDYNC 1  // pool units per claim
#endif
#ifndef WSK_WSDYNLATE
#define WSK_WSDYNLATE 0  // dev: release the ring slot after the compute (as the static WSB loop) instead of after the loads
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
          const int a = base + cl * WSK_WSDYNC;
          if (a < end) { pb = ph >> 1; v = a; vnext = a + 1; vend = min(end, a + WSK_WSDYNC); return true; }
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
  const int sl = q % WSK_NS;
  wsd_publish(S, q, pb, v);
  if (pb) ring_issue<true>(p, S, v, ring + sl * UNIT_BYTES, S.bars + sl);
  else ring_issue<false>(p, S, v, ring + sl * UNIT_BYTES, S.bars + sl);
}
// compute warps: follow the published sequence; per unit: x for the job (registers), wait the slot, codes to registers,
// release the slot, 32 MMAs, partials to the helper
__device__ void skinny_ring_wsd(const Params& p, Smem& S, unsigned char* ring) {
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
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
    const int sl = q % WSK_NS;
    mbar_wait(S.bars + sl, (uint32_t)((q / WSK_NS) & 1));
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
    uint4 wq[NCH];
#pragma unroll
    for (int c = 0; c < NCH; ++c) wq[c] = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if !WSK_WSDYNLATE
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wse + sl);  // codes and scales in registers: the helper may refill the slot
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
#if WSK_NACC == 4
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#endif
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = wq[c];
#if WSK_PRMTSC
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
#if WSK_NACC == 4
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
#else
        mma_bf16((st & 1) ? acc2 : acc, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
#endif
      }
    }
#if WSK_NACC == 4
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
#else
    acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3];
#endif
#if WSK_WSDYNLATE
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
  const int lane = TIDX & 31;
  WS_JOIN();  // routing tables, ranges and pool bounds are ready
  const int njF = S.njF;
  WsdSrc src{0, S.wsr[0] + S.preissued, S.wsr[1], -1};
  bool ended = false;
  if (lane == 0) {
    for (int q = S.preissued; q < WSK_NS && !ended; ++q) {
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
      mbar_wait(S.wse + q % WSK_NS, (uint32_t)((q / WSK_NS) & 1));
      int pb, v2;
      if (src.next(p, S, pb, v2)) wsd_issue(p, S, q + WSK_NS, pb, v2, ring);
      else { wsd_publish(S, q + WSK_NS, 0, WSD_END); ended = true; }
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
          const float gsct = gsc * RS_T(S.ent[st + tk] >> 3);
          const float gt = (h ? sm.y : sm.x) * gsct, up = (h ? sm.w : sm.z) * gsct;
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
    const int fc = BIG ? (PB ? WSK_FCOSTBB : WSK_FCOSTB) : (PB ? WSK_FCOSTSB : WSK_FCOST);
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

#if WSK_WGS
// ---------------------------------------------------------------- WGS: RS-wgmma for every job (row split, stream-K)
// Unit = (job, 256-row block): phase A 32 per job, phase B 16, each 16 stages of 256 K. Stage = 36 KB of weights,
// for each warpgroup q its 64 rows: 8 KB codes [grp][warp][lane][4 words] (natural mma k order) + 1 KB scales
// [grp][warp][g][h][j]; the stage's x slice (the job's token rows, rounded up to 8, x 256 K as wgmma B core matrices
// [n8][32 k8][8 rows][16 B]) sits in its own ring. Warpgroup q accumulates its 64 rows over K with wgmma m64nNk16
// (A = dequantized codes in registers, N = 8 * n-tiles) and runs its own epilogue (rows g / g + 8 are gate / up).
// Work is split by cost-weighted stage ranges (stream-K): a unit cut between two CTAs adds its partial sums into a
// global buffer (indexed by the CTA boundary) and the second contributor runs the epilogue.
#ifndef WSK_WGSNX
#define WSK_WGSNX 3                             // x ring slots
#endif
#ifndef WSK_WGSNS
#define WSK_WGSNS 3
#endif
#ifndef WSK_WGSEARLY
#define WSK_WGSEARLY 0  // WGS: the producers start right after routing (+ ranges), not after the consumers' x gather
#endif
constexpr int WGS_NS = WSK_WGSNS;               // weight ring slots (36 KB; freed as soon as the codes are in registers)
constexpr int WGS_NX = WSK_WGSNX;               // x ring slots (freed when the stage's last wgmma retired)
constexpr int WGS_NT = FT_T / 8;                // max n-tiles of a job
constexpr int WGS_PIECE = 8960;                 // a warpgroup's stage piece: 8 KB of codes, then the scale words
constexpr int WGS_NWG = WSK_WGSNWG;             // consumer warpgroups = 64-row pieces per unit
constexpr int WGS_H = WGS_NWG == 2 ? 1 : 0;     // half units: twice the unit indices per job, 16-row tiles 8 per unit
constexpr int WGS_UNIT = WGS_NWG * WGS_PIECE;   // ring slot = one stage of one unit (36864 | 18432 B)
constexpr int WGS_R16 = 4 * WGS_NWG;            // 16-row tiles per unit
constexpr int WGS_XS = WGS_NT * 4096;           // an x slot: up to FT_T rows x 256 K
constexpr int BW_F = 0, BW_E = WGS_NS, BX_F = 2 * WGS_NS, BX_E = BX_F + WGS_NX;  // barrier indices (weights full / empty, x full / empty)
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
#ifndef WSK_WGSDYN
#define WSK_WGSDYN 0  // WGS: dynamic stage claiming: cost-weighted static ranges over the first (1 - 2^-WGSDYNS) of
                      // each phase's cost, then WSK_WGSSEG-stage segments claimed from a global counter by the weights
                      // producer, which publishes the (unit, stage range) pieces for the consumers and the x producer;
                      // cut units use unit-indexed fixup slots and the last-arriving share runs the epilogue
#endif
#ifndef WSK_WGSDYNS
#define WSK_WGSDYNS 2
#endif
#ifndef WSK_WGSSEG
#define WSK_WGSSEG 4
#endif
constexpr int WGS_SLOTS = WSK_WGSDYN ? JMAX * 32 : (WGS_H ? 288 : 160);  // fixup slots per phase (>= grid + 1 | one per unit)
constexpr int WGS_FIXW = WGS_NT * 512;          // floats per (slot, warpgroup): [n-tile][128 threads][4]
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * WGS_NWG * WGS_FIXW + 2 * WGS_SLOTS * WGS_NWG + 136 * 16;  // + doneAs
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * WGS_NWG * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * WGS_NWG * WGS_FIXW) + pb * WGS_SLOTS * WGS_NWG;
}
// per-stage cost by n-tiles (1..8), phase A and phase B (relative units, <= 255; fit on per-CTA phase times at
// bs 96..256, t_fit2.py): tuner knobs WSK_WGSA / WSK_WGSB = 8 comma-separated values each
#ifndef WSK_WGSA
#define WSK_WGSA 112, 135, 140, 158, 173, 185, 200, 207  // tuner combo_m798 on v182x (Oct 26: bs32 +0.45, bs128 +0.94, bs256 +0.17%)
#endif
#ifndef WSK_WGSB
#define WSK_WGSB 100, 104, 115, 123, 132, 144, 156, 174
#endif
constexpr unsigned long long wgs_pack8(const int (&c)[8]) {
  unsigned long long r = 0;
  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);
  return r;
}
constexpr int WGS_CA[8] = {WSK_WGSA};
constexpr int WGS_CB[8] = {WSK_WGSB};
constexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);
static_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");
__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#ifndef WSK_WGSPROF
#define WSK_WGSPROF 0  // dev: per-warpgroup cycle counters (drain, fixup, epilogue) in p.dbg after the timeline slots
#endif
#ifndef WSK_WGSREORD
#define WSK_WGSREORD 1  // WGS: phase A starts with the trailing partial unit (see wgs_split)
#endif
#ifndef WSK_GATHB
#define WSK_GATHB 8  // WGS: x rows gathered per batch (loads first, then stores); 0 = one row at a time
#endif
#ifndef WSK_GATHT
#define WSK_GATHT 0  // WGS: phase-A x gather by whole n8 tiles (CTA c: tiles c, c + G, ...), the 8 rows staged through
                     // the idle ring smem (coalesced 16 B loads, padded row stride) and written as 16 contiguous 4 KB
                     // blocks, one release per tile: the per-row gather's release fence over scattered 16 B stores
                     // ended 4-11 us after launch and gated every CTA's first x stage
#endif
#ifndef WSK_WGSPR
#define WSK_WGSPR 1  // WGS: the x producer warp computes the stage ranges while the consumers gather
#endif
#if WSK_WGSDYN
#undef WSK_WGSDFIN
#define WSK_WGSDFIN 3  // (shares are claimed in stage order: the share holding the last stage finishes, both phases)
#endif
#ifndef WSK_WGSDFIN
#define WSK_WGSDFIN 2  // WGS: stream-K split units finished by a designated share (see wgs_flush): bit0 phase A, bit1 phase B
#endif
#ifndef WSK_WGSFCI
#define WSK_WGSFCI 3
#endif
#ifndef WSK_WGSMMAN
#define WSK_WGSMMAN 0  // WGS: jobs with <= this many n-tiles run on per-warp mma.sync (wgs_seg_mma) instead of wgmma
#endif
#ifndef WSK_WGSMMANA
#define WSK_WGSMMANA 4  // wgs_seg_mma: accumulator chains for 1-n-tile jobs
#endif
#ifndef WSK_WGSGS4N
#define WSK_WGSGS4N 0  // WGS: jobs with <= this many n-tiles commit 4 k16 steps per wgmma group (small accumulators)
#endif
#ifndef WSK_WGSWD
#define WSK_WGSWD 1    // WGS: wgmma groups kept in flight (wait_group depth); WSK_WGSWD + 1 A-fragment buffers
#endif
#ifndef WSK_XNOSC
#define WSK_XNOSC 0    // dev: WGS without the block-scale multiplies (timing only)
#endif
#ifndef WSK_WGSGS
#define WSK_WGSGS 2  // WGS: k16 steps per wgmma commit group (4 serializes the N=16..32 variants at 96 registers: C7512)
#endif
#ifndef WSK_WGSFIT
#define WSK_WGSFIT 0  // dev (debug builds): dbg slots 6/7 = per-phase stage counts by n-tiles (else: ranges / gather times)
#endif
#ifndef WSK_WGSDBG
#define WSK_WGSDBG 0  // dev: WGS waits time out with a printf + trap (tag says which wait)
#endif
// the 6-bit scale pair of k16 step js (rows g, g + 8 as one bf16x2, each = E4M3 scale * 2^64): per row the four
// codes (byte - 0x40) form a 16-bit field of W (codes 0, 1, low 4 bits of code 2 at bits 0, 6, 12) and an 8-bit field
// of H (code 3, high 2 bits of code 2 at bit 6); row g has the low fields, row g + 8 the high ones
__device__ __forceinline__ uint32_t sc6_pair(uint32_t W, uint32_t H, int js, uint32_t k16) {
  return js == 0 ? (W & 0x003F003Fu) * k16 + 0x60006000u
       : js == 1 ? (((W >> 2) & 0x03F003F0u) | 0x60006000u)
       : js == 2 ? (((W >> 8) & 0x00F000F0u) | (((H & 0xC0C0u) * 0x0404u) & 0x03000300u) | 0x60006000u)
                 : ((((H & 0x3F3Fu) * 0x1010u) & 0x03F003F0u) | 0x60006000u);
}
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {
#if WSK_WGSDBG
  uint32_t ok = 0;
  for (long long it = 0; it < (1ll << 22); ++it) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
    if (ok) return;
  }
#if WSK_WGSDBG == 1
  printf("WGS hang: block %d thread %d tag %d parity %u\n", (int)blockIdx.x, (int)TIDX, tag, parity);
#endif
  __trap();  // (WSK_WGSDBG 2: no printf, so no CALL inside the wgmma pipeline or a deallocated producer region)
#else
  (void)tag;
  mbar_wait(bar, parity);
#endif
}
// bounded global-memory spins in the DIAG builds (a hang traps within seconds instead of the judge's 900 s)
#if WSK_WGSDBG
#define SPIN_GUARD(cond) do { long long it_ = 0; while (cond) { __nanosleep(32); if (++it_ > (1ll << 24)) __trap(); } } while (0)
#else
#define SPIN_GUARD(cond) do { while (cond) __nanosleep(32); } while (0)
#endif
template <int NTT> struct WGSMMA;
template <> struct WGSMMA<1> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(WSK_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(WSK_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<2> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(WSK_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(WSK_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<3> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(WSK_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(WSK_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<4> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(WSK_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(WSK_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<5> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(WSK_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(WSK_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<6> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(WSK_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(WSK_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<7> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(WSK_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(WSK_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
};
template <> struct WGSMMA<8> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(WSK_WGSX & 1)
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
#endif
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !(WSK_WGSX & 1)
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
  return (WSK_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)
#if WSK_WGSDYN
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
#if WSK_WGSEARLY
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 64) : "memory");  // routing tables
  asm volatile("bar.sync 8, 64;\n" ::: "memory");               // ranges (from the x producer warp)
#else
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
#endif
  if ((TIDX & 31) != 0) return;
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
      if (WSK_DEBUG) tr0 = gtimer();
      wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
      if (WSK_DEBUG) wring_wait += gtimer() - tr0;
    }
    uint64_t* bar = S.bars + BW_F + ws;
    const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_UNIT;
#if WSK_WGSX & 32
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
        const int a = Ts + cl * WSK_WGSSEG;
        if (a >= T) break;
        range(pb, a, min(T, a + WSK_WGSSEG));
      }
    }
    wgs_pub(S, k++, 0xFFF, 0, 1);  // end of phase pb
  }
  if (WSK_DEBUG && p.dbg) p.dbg[(size_t)WGDIM * 8 + (size_t)WGDIM * 4 + blockIdx.x] = wring_wait;
}
#else
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
#if WSK_WGSEARLY
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 64) : "memory");  // routing tables
  asm volatile("bar.sync 8, 64;\n" ::: "memory");               // ranges (from the x producer warp)
#else
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
#endif
  if ((TIDX & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
  unsigned long long wring_wait = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = (pb ? 4 : 5) + WGS_H;  // log2 of units per job
    const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) {
        unsigned long long tr0 = 0;
        if (WSK_DEBUG) tr0 = gtimer();
        wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
        if (WSK_DEBUG) wring_wait += gtimer() - tr0;
      }
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << (ubl - WGS_H)) + (ub >> WGS_H)) * 16 + st)) * (size_t)WGS_UNIT
                                 + (size_t)(ub & WGS_H) * WGS_UNIT;  // (half units: the stage block's first / second 2 pieces)
#if WSK_WGSX & 32
      (void)src;
      mbar_arrive1(bar);  // dev: no weight copy (the consumers decode whatever the slot holds)
#else
      // (the compute warps' reads of this slot, acquired by the empty-slot wait, before the TMA's writes into it)
      if (WSK_PXF & 4) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(WGS_UNIT) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * WGS_UNIT)), "l"(src), "r"(WGS_UNIT), "r"(smem_u32(bar)) L2H_ARG : "memory");
#endif
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
  }
  if (WSK_DEBUG && p.dbg) p.dbg[(size_t)WGDIM * 8 + (size_t)WGDIM * 4 + blockIdx.x] = wring_wait;  // weight-ring empty waits (ns)
}
#endif
// x producer: one bulk copy per stage (lane 0): the job's x slice for the stage is contiguous in xA (phase A, written
// by every CTA's gather pass at the start) or xB (phase B, written by the phase-A epilogues), N_pad x 512 B
constexpr int WGS_XROWS = EMAX + 8 * JMAX;  // padded rows of all jobs, upper bound
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
#if WSK_WGSPR
  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the
  // stage ranges while the consumers gather phase A's x
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + (WSK_WGSEARLY ? 64 : 32)) : "memory");
  if ((TIDX & 31) == 0) { wgs_ranges(p, S); if (WSK_DEBUG && p.dbg) p.dbg[(size_t)WGDIM * 13 + (size_t)blockIdx.x * 4 + 3] = gtimer(); }
  __syncwarp();
#endif
#if WSK_WGSEARLY
  asm volatile("bar.arrive 9, %0;\n" ::"n"(NT + 32) : "memory");  // ranges ready for the consumers (they sync after the gather)
  asm volatile("bar.sync 8, 64;\n" ::: "memory");                 // ranges ready: both producers go (the x stages wait on xready)
#else
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
#endif
  if ((TIDX & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * WGS_UNIT;
  int xs = 0, n = 0;
  uint32_t xph = 0;
  unsigned long long xwaitA = 0, xwaitB = 0, xstallB = 0, xring_wait = 0;
#if WSK_WGSDYN
  int k = 0;  // piece sequence (published by the weights producer)
#endif
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = (pb ? 4 : 5) + WGS_H;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
#if WSK_WGSDYN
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
        if (WSK_DEBUG) tr0 = gtimer();
        wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
        if (WSK_DEBUG) xring_wait += gtimer() - tr0;
      }
      unsigned long long tw0 = 0;
      if (WSK_DEBUG) tw0 = gtimer();
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb && !(WSK_WGSX & 8)) SPIN_GUARD(ld_acquire(p.xready + j) < npad);  // every row gathered
      }
      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
      if (pb && !(WSK_WGSX & 8)) SPIN_GUARD(ld_acquire(p.doneAs + j * 16 + st) < 8);
      if (WSK_DEBUG) { const unsigned long long dt = gtimer() - tw0; if (pb) { xwaitB += dt; xstallB += dt > 500; } else xwaitA += dt; }
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
#if WSK_WGSX & 16
      (void)bytes; (void)jb;
      mbar_arrive1(bar);  // dev: no x copy (the consumers read whatever the slot holds)
#else
      // (the gather's / phase-A epilogues' xA / xB stores, acquired by the xready / doneA polls, before the TMA's reads)
      if (WSK_PXF & 4) asm volatile("fence.proxy.async.global;\n" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
#endif
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
  if (WSK_DEBUG && p.dbg) {  // x producer stalls: dbg[G * 8 + cta * 4 + (0 phase-A gating ns, 1 phase-B gating ns, 2 phase-B stalls > 0.5 us, 3 x-ring empty waits ns)]
    unsigned long long* d = p.dbg + (size_t)WGDIM * 8 + (size_t)blockIdx.x * 4;
    d[0] = xwaitA; d[1] = xwaitB; d[2] = xstallB; d[3] = xring_wait;
  }
}
#if WSK_WGSFOLD
static_assert(!WSK_WGSDYN && !WSK_WGSEARLY && !WSK_WGSPR, "WSK_WGSFOLD: static ranges, no producer warps");
__device__ __forceinline__ bool mbar_try(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
  return ok != 0;
}
// a cursor over this CTA's stage sequence, as the producer warps walked it: phase A [sp, g1) then [g0, sp)
// (wgs_split), then phase B; n = ring position (the consumers' seq)
struct WgsCur {
  int pb, gs, g0, g1, sp, n;
  bool done;
  __device__ __forceinline__ void next_phase(const Smem& S) {
    for (;;) {
      ++pb;
      if (pb > 1) { done = true; return; }
      g0 = S.wgr[2 * pb]; g1 = S.wgr[2 * pb + 1]; sp = wgs_split(pb, g0, g1);
      if (g1 > g0) { gs = sp; return; }
    }
  }
  __device__ __forceinline__ void init(const Smem& S) { n = 0; pb = -1; done = false; next_phase(S); }
  __device__ __forceinline__ void advance(const Smem& S) {
    ++n;
    if (++gs == g1) gs = g0;      // [sp, g1) done: then [g0, sp)
    if (gs == sp) next_phase(S);  // back at the split point: the phase's stages are all issued
  }
};
__device__ __forceinline__ void wgs_issue_w(const Params& p, Smem& S, unsigned char* ring, const WgsCur& c) {
  const int ubl = c.pb ? 4 : 5;
  const unsigned char* base = c.pb ? p.wBs : p.wAs;
  const int u = c.gs >> 4, st = c.gs & 15, j = u >> ubl, ub = u & ((1 << ubl) - 1);
  const int ws = c.n % WGS_NS;
  uint64_t* bar = S.bars + BW_F + ws;
  const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_UNIT;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(WGS_UNIT) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(ring + ws * WGS_UNIT)), "l"(src), "r"(WGS_UNIT), "r"(smem_u32(bar)) L2H_ARG : "memory");
}
__device__ __forceinline__ bool wgs_x_ready(const Params& p, const Smem& S, const WgsCur& c) {
  const int ubl = c.pb ? 4 : 5;
  const int u = c.gs >> 4, st = c.gs & 15, j = u >> ubl;
  if (!c.pb) { const int npad = ((S.jC[j] + 7) >> 3) << 3; return ld_acquire(p.xready + j) >= npad; }
  return ld_acquire(p.doneAs + j * 16 + st) >= 8;
}
__device__ __forceinline__ void wgs_issue_x(const Params& p, Smem& S, unsigned char* ring, const WgsCur& c) {
  const int ubl = c.pb ? 4 : 5;
  const int u = c.gs >> 4, st = c.gs & 15, j = u >> ubl;
  const int npad = ((S.jC[j] + 7) >> 3) << 3;
  const __nv_bfloat16* jb = (c.pb ? p.xB : p.xA) + (size_t)S.jrow[j] * HD;
  const int xs = c.n % WGS_NX;
  uint64_t* bar = S.bars + BX_F + xs;
  const uint32_t bytes = (uint32_t)npad * 512u;
  unsigned char* xring = ring + WGS_NS * WGS_UNIT;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// the folded producers' step (lane 0 of warp 0, s = the stage about to be consumed or in progress): weights and x of
// stage s must be issued (blocking only then); later stages up to the ring depths when their slot is free (and, for x,
// its gating is satisfied)
__device__ __forceinline__ void wgs_fold_poll(const Params& p, Smem& S, unsigned char* ring, WgsCur& wc, WgsCur& xc, int s) {
  while (!wc.done && wc.n < s + WGS_NS) {
    if (wc.n >= WGS_NS) {
      uint64_t* eb = S.bars + BW_E + wc.n % WGS_NS;
      const uint32_t par = (uint32_t)((wc.n / WGS_NS) & 1) ^ 1u;
      if (wc.n <= s) mbar_wait(eb, par);
      else if (!mbar_try(eb, par)) break;
    }
    wgs_issue_w(p, S, ring, wc);
    wc.advance(S);
  }
  while (!xc.done && xc.n < s + WGS_NX) {
    const bool must = xc.n <= s;
    if (xc.n >= WGS_NX) {
      uint64_t* eb = S.bars + BX_E + xc.n % WGS_NX;
      const uint32_t par = (uint32_t)((xc.n / WGS_NX) & 1) ^ 1u;
      if (must) mbar_wait(eb, par);
      else if (!mbar_try(eb, par)) break;
    }
    if (!wgs_x_ready(p, S, xc)) {
      if (!must) break;
      while (!wgs_x_ready(p, S, xc)) __nanosleep(32);
    }
    wgs_issue_x(p, S, ring, xc);
    xc.advance(S);
  }
}
#else
struct WgsCur { int n; };
#endif
// phase A's x gather (all consumer threads of every CTA, once, at the start): this CTA's share of the jobs' padded rows
// copied into xA's per-stage wgmma layout, then counted into xready (padding rows are counted, not written)
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = TIDX, nj = S.njF + S.njS;
  const int R = S.jrow[nj];  // R * G < 2^24: exact float muldiv, no divide routine
  const float rG = __fdividef(1.f, (float)WGDIM);
  const int q0 = muldiv_g(R, blockIdx.x, WGDIM, rG), q1 = muldiv_g(R, blockIdx.x + 1, WGDIM, rG);
  int j = 0;
#if WSK_GATHB
  // all of a batch's row loads first, then the stores: one x row at a time was one dependent HBM round trip per row
  // (the next row's load could not move above the previous row's store: they may alias), 1.3-7 us at bs256
#if WSK_WGSNWG != 2  // (a macro: the preprocessor cannot see the constexpr WGS_H)
  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");
  constexpr int GB = WSK_GATHB;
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
          {  // KPERM3: k8 group G = tid & 31 of stage tid >> 5 holds the bf16 pairs at stage offsets 2 B(G) + 64 t,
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
#else
  static_assert(HD % (NT * 8) == 0, "whole 16 B chunks per thread per row");
  constexpr int GB = WSK_GATHB, CPT = HD / (NT * 8);  // 16 B chunks per thread per row (1 | 2)
  for (int qb = q0; qb < q1; qb += GB) {
    uint4 v[GB][CPT];
    uint4* d[GB];
    int ntt_[GB];
#pragma unroll
    for (int k = 0; k < GB; ++k) {
      const int q = qb + k;
      d[k] = nullptr; ntt_[k] = 0;
      if (q < q1) {
        while (S.jrow[j + 1] <= q) ++j;
        const int r = q - S.jrow[j], cnt = S.jC[j];
        if (r < cnt) {
          const int ntt = (cnt + 7) >> 3;
          ntt_[k] = ntt;
          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + (((r >> 3) * 32) * 8 + (r & 7));
          const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD);
#pragma unroll
          for (int c = 0; c < CPT; ++c) v[k][c] = __ldg(src + tid + c * NT);
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GB; ++k)
      if (d[k]) {
#pragma unroll
        for (int c = 0; c < CPT; ++c) {
          const int kc = tid + c * NT;  // chunk kc: stage kc >> 5, k8 kc & 31
          d[k][((kc >> 5) * ntt_[k] * 32 + (kc & 31)) * 8] = v[k][c];
        }
      }
  }
#endif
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
  if (WSK_PXF & 2) asm volatile("fence.proxy.async.global;\n" ::: "memory");  // (xA: other CTAs' bulk copies)
  DBGP(1);  // this thread's gather copies done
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
  DBGP(2);  // gather released
}
#if WSK_GATHT
__device__ void wgs_gather_t(const Params& p, Smem& S, unsigned char* stg) {
  const int tid = TIDX, nj = S.njF + S.njS;
  const int ntiles = S.jrow[nj] >> 3;
  constexpr int RS = HD * 2 + 16;  // staged row stride (bytes): the 8 rows of a tile hit different bank groups
  static_assert(NT * 16 == HD * 2, "one 16 B chunk per thread per row");
  static_assert(8 * RS <= WGS_NS * UNIT_BYTES, "the staging tile fits in the weight ring");
  int j = 0;
  for (int tl = blockIdx.x; tl < ntiles; tl += WGDIM) {
    const int r0 = tl << 3;
    while (S.jrow[j + 1] <= r0) ++j;
    const int cnt = S.jC[j], ntt = (cnt + 7) >> 3, nt = (r0 - S.jrow[j]) >> 3;
    uint4 v[8];  // the tile's rows (padding rows zero), coalesced; all eight loads in flight before the stores
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = nt * 8 + i;
      v[i] = make_uint4(0u, 0u, 0u, 0u);
      if (r < cnt) v[i] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD) + tid);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) *reinterpret_cast<uint4*>(stg + i * RS + tid * 16) = v[i];
    CTA_SYNC();
    uint4* dst = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD);
#pragma unroll 2
    for (int m = 0; m < 8; ++m) {  // out in the per-stage wgmma B layout: per stage 32 k8 x 8 rows x 16 B contiguous
      const int L = tid + m * NT;
      const int st = L >> 8, kb = (L >> 3) & 31, i = L & 7;
      const uint4 v = *reinterpret_cast<const uint4*>(stg + i * RS + (st * 32 + kb) * 16);
      dst[((st * ntt + nt) * 32 + kb) * 8 + i] = v;
    }
    CTA_SYNC();  // (the staging buffer is reused; the stores are ordered before the release)
    if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready + j), "r"(8) : "memory");
  }
  DBGP(2);
}
#endif
// Work left from the previous segment, done after the next segment's first wgmma group (so the stores and atomics it
// waits for have long completed): kind 1 = release doneA for job j (phase A), kind 2 = add the stage count of a split
// unit's share and, if that completes the unit, read the summed partials back and run its epilogue.
struct WgsPend { int kind, u, slot, nst; };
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
        const float gsct = gsc * RS_T(S.ent[jst + tk] >> 3);  // (WSK_ROUTE_LOGITS: per-token pre-expert RMS scale)
        const float gt = d4[h] * gsct, up = d4[2 + h] * gsct;
        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16(probe_q(v)));
      }
    }
  } else {
#if WSK_WGSFINSS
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
  const int tid = TIDX, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = (PB ? 4 : 5) + WGS_H;
  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);
  if (!PB && (WSK_PXF & 2)) asm volatile("fence.proxy.async.global;\n" ::: "memory");
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  if (pd.kind == 1) {
    // release (cumulative over the warpgroup's epilogue stores ordered by the barrier); pairs with the producer's
    // acquire. Unit ub wrote inter columns ub*128 .. +127: half of phase B stage ub / 2
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> (1 + WGS_H))), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
  int* fc = wgs_cnt(p, PB) + pd.slot * WGS_NWG + wg;
  constexpr bool DF = (WSK_WGSDFIN >> (PB ? 1 : 0)) & 1;  // designated finisher in this phase
  if constexpr (DF) {
  // designated finisher (kind 3): the share processed last in time by construction (phase A: the one holding the
  // unit's last stage, run early by the reorder; phase B: the one holding stage 0, at its CTA's end). The others just
  // count with a fire-and-forget release (no atomic round trip, no drain wait); the finisher waits for their counts
  if (pd.kind == 2) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(fc), "r"(pd.nst) : "memory");
    pd.kind = 0;
    return;
  }
  if (wt == 0) SPIN_GUARD(ld_acquire(fc) < 16 - pd.nst);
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
  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * WGS_NWG + wg) * WGS_FIXW + wt * 4;
  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * WGS_R16 + wg * 4 + wp;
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
    if (WSK_PXF & 2) asm volatile("fence.proxy.async.global;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> (1 + WGS_H))), "r"(1) : "memory");
  }
}
// the designated finisher of a split unit: phase A the share holding its last stage (the next CTA's first piece, run
// first there by the reorder), phase B the share holding stage 0 (the previous CTA's last piece); WSK_WGSDYN pool
// pieces (stage >= the pool start) are claimed in stage order, so the share holding the last stage finishes in both phases
template <bool PB>
__device__ __forceinline__ bool wgs_is_fin(const Smem& S, int u, int s0, int s1) {
#if WSK_WGSDYN
  if ((u << 4) + s0 >= S.wgd[2 * (PB ? 1 : 0)]) return s1 == 16;
#else
  (void)S; (void)u;
#endif
  return PB ? s0 == 0 : s1 == 16;
}
// one segment (stages [s0, s1) of unit u) on NTT n-tiles: accumulate, then finish (whole unit) or hand off (split)
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd, WgsCur& wc, WgsCur& xc) {
  const int tid = TIDX, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  (void)wc; (void)xc;
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = (PB ? 4 : 5) + WGS_H;
  const uint32_t k16c = 16u + p.zero;  // opaque 16: the scale decode's multiply stays an IMAD (FMA pipe)
  const uint32_t xring_s = smem_u32(ring + WGS_NS * WGS_UNIT);
  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)
  // k16 steps per commit group: the whole function shares one register budget (96 at 544 threads) and ptxas
  // serializes every wgmma if any pipeline does not fit (C7512), so the wide-N variants commit 2 steps at a time
  constexpr int GS = (NTT <= WSK_WGSGS4N) ? 4 : WSK_WGSGS;  // 4 steps per commit group where the accumulators are small
  constexpr int NB = WSK_WGSWD + 1;                           // A-fragment buffers: WSK_WGSWD groups stay in flight
  uint32_t af[NB][GS][4];
  int prev = -1;  // x slot the last committed group may still read
#if WSK_WGSDESC0
  // slot-0 descriptor and code pointer, once per segment: a stage adds its slot's offset (the address field cannot
  // carry: shared addresses >> 4 stay below 2^14) instead of rebuilding the descriptor (~8 uniform ops per stage)
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
#endif
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
#if WSK_WGSFOLD
    if (warp == 0 && lane == 0) wgs_fold_poll(p, S, ring, wc, xc, seq);  // this stage's copies issued; later ones if free
    __syncwarp();
#endif
    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
#if WSK_WGSDESC0
    const unsigned char* pc = pc0 + ws * WGS_UNIT;
#else
    const unsigned char* pc = ring + ws * WGS_UNIT + wg * WGS_PIECE;
#endif
    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
#if WSK_WGSDESC0
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
#else
    const uint64_t xd = wg_desc(xring_s + xs * WGS_XS, 128, 4096);
#endif
    // K is permuted inside the stage (KPERM3) so that step j of every load group is this lane's scale block 4 t + j:
    // the stage's scale pairs come from one W + H load (6-bit codes: W [warp][lane] after the codes, then H)
    const uint32_t scw = *reinterpret_cast<const uint32_t*>(pc + 8192 + (wp * 32 + lane) * 4);
    const uint32_t sch = *reinterpret_cast<const uint16_t*>(pc + 8704 + (wp * 32 + lane) * 2);
    uint32_t spr[4];  // scale pair of step j of every load group (rows g, g + 8 as a bf16x2)
#pragma unroll
    for (int jq = 0; jq < 4; ++jq) spr[jq] = sc6_pair(scw, sch, jq, k16c);
    // codes one 4-step group at a time (fewer live registers)
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
      } else if (!(WSK_PXF & 1) && lane == 0) {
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
#if WSK_XNODQ
          r0 = q; r1 = q >> 1; r2 = q >> 2; r3 = q >> 3;  // dev: no decode
#else
          dq4(q, r0, r1, r2, r3);
#endif
#if WSK_WGSSC2
          // scales stored [j][h] (rows g, g+8 of step j side by side): one PRMT + one IMAD build both rows' scales in
          // one bf16x2, and the multiplies broadcast its halves (HMUL2 .H0_H0 / .H1_H1): 2 instructions per k16 fewer
#if WSK_XNOSC
          (void)spr;
          af[ci % NB][jj][0] = r0; af[ci % NB][jj][1] = r1; af[ci % NB][jj][2] = r2; af[ci % NB][jj][3] = r3;  // dev: no scale
#else
          af[ci % NB][jj][0] = bmul2l(r0, spr[js]); af[ci % NB][jj][1] = bmul2h(r1, spr[js]);
          af[ci % NB][jj][2] = bmul2l(r2, spr[js]); af[ci % NB][jj][3] = bmul2h(r3, spr[js]);
#endif
#else
          const uint32_t sg = SCDK(scg.x, js, k16c), s8 = SCDK(scg.y, js, k16c);
          af[ci % NB][jj][0] = bmul2(r0, sg); af[ci % NB][jj][1] = bmul2(r1, s8);
          af[ci % NB][jj][2] = bmul2(r2, sg); af[ci % NB][jj][3] = bmul2(r3, s8);
#endif
        }
#if WSK_PXF & 1
        if (lg == 3 && h == 0) {  // every code and scale of this stage is in registers: weights slot free
          __syncwarp();
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
          if (lane == 0) mbar_arrive1(S.bars + BW_E + ws);
        }
#endif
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
        wg_wait<WSK_WGSWD>();
        if (ci == WSK_WGSWD - 1) {  // the previous stage's last group has retired: its x slot is free
          if (prev >= 0) {  // the previous stage's last group just retired: its x slot is free
#if WSK_PXF & 16
            __syncwarp();
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
            prev = -1;
          }
        }
        // the previous segment's deferred work, behind group WSK_WGSFCI of the first stage (scout: CI 3 lets this WG's
        // own red.adds / epilogue stores drain a little longer before the count / release atomics: +0.5-1%)
        if (FIRST && ci == WSK_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);
#if WSK_WGSFOLD
        // after the last group: this stage's weight slot is released by every warp that loaded it and the previous
        // stage's x slot by every warp past its group WSK_WGSWD - 1: refill them (non-blocking)
        if (lg == 3 && h == 4 / GS - 1 && warp == 0 && lane == 0) wgs_fold_poll(p, S, ring, wc, xc, seq);
#endif
      }
    }
    prev = xs;
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
  wg_wait<0>();
#if WSK_PXF & 32
  __syncwarp();
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
  if (WSK_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }
  if (slot >= 0) {  // a share of a unit split between CTAs: add it now, count it later (deferred)
    float* fb = wgs_fix(p, PB) + (size_t)(slot * WGS_NWG + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
    // kind 3: this share finishes the unit (designated finisher, WSK_WGSDFIN): phase A the share holding stage 15,
    // phase B the one holding stage 0
    pd = WgsPend{(((WSK_WGSDFIN >> (PB ? 1 : 0)) & 1) && wgs_is_fin<PB>(S, u, s0, s1)) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * WGS_R16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred
}
#if WSK_WGSMMAN > 0
// wgs_seg on per-warp mma.sync (m16n8k16) for jobs of <= WSK_WGSMMAN n-tiles: the same loads, dequant, scales and
// epilogue / fixup paths as the wgmma version (the dequantized registers are an m16n8k16 A fragment, warp wp of the
// warpgroup owns rows 16 wp.. of its 64; the wgmma D fragment of a warp is the mma.sync C fragment), but no
// warpgroup-wide synchronization, descriptor or commit/wait per step: B fragments are 32-bit LDS from the x ring's
// core matrices ([n8][k8][8 rows][16 B]: row g at +16 g, k = 2t at +4 t), 4 independent accumulator chains
template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg_mma(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                            int& seq, WgsPend& pd, WgsCur& wc, WgsCur& xc) {
  static_assert(!WSK_WGSFOLD || WSK_WGSMMAN == 0, "WSK_WGSFOLD: wgmma segments only");
  (void)wc; (void)xc;
  const int tid = TIDX, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, t = lane & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  constexpr int NA = NTT == 1 ? WSK_WGSMMANA : 2;  // independent accumulator chains per n-tile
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
    pd = WgsPend{(((WSK_WGSDFIN >> (PB ? 1 : 0)) & 1) && wgs_is_fin<PB>(S, u, s0, s1)) ? 3 : 2, u, slot, s1 - s0};
    return;
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  if (!PB) pd = WgsPend{1, u, -1, 0};
}
#endif
template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq, int& k,
                                          WgsCur& wc, WgsCur& xc) {
  // (__forceinline__: outlined by NVVM when it grows, a CALL that makes ptxas serialize every wgmma, C7510)
  constexpr int UBL = (PB ? 4 : 5) + WGS_H;
  WgsPend pd{0, 0, 0, 0};
#if WSK_WGSDYN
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
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, WGDIM));
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
#endif
    switch (ntt) {
#if WSK_WGSMMAN >= 1
      case 1: wgs_seg_mma<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd, wc, xc); break;
#else
      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd, wc, xc); break;
#endif
#if WSK_FT_T > 8
#if WSK_WGSMMAN >= 2
      case 2: wgs_seg_mma<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd, wc, xc); break;
#else
      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd, wc, xc); break;
#endif
      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd, wc, xc); break;
      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd, wc, xc); break;
#endif
#if WSK_FT_T > 32
      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd, wc, xc); break;
      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd, wc, xc); break;
      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd, wc, xc); break;
      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd, wc, xc); break;
#endif
    }
#if !WSK_WGSDYN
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
    acc += (uint32_t)wgs_cost(0, S.jC[j]) << (9 + WGS_H);
    accB += (uint32_t)wgs_cost(1, S.jC[j]) << (8 + WGS_H);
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
  return (lo << (9 + WGS_H - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
#if WSK_WGSDYN
  // static ranges over the first (1 - 2^-WGSDYNS) of the cost; the pool starts at the next UNIT boundary after
  // stage_at(tots) (a unit straddling the boundary would get two designated finishers: deadlock), and the last
  // CTA's static range extends to it so no stage is left unissued
  if (nj == 0) { g0 = g1 = 0; return; }
  const uint32_t tots = tot - (tot >> WSK_WGSDYNS);
  const int T = nj << (9 + WGS_H - pb);
  int Ts = ((wgs_stage_at(S, nj, pb, tots) + 15) >> 4) << 4;
  if (Ts > T) Ts = T;
  g0 = wgs_stage_at(S, nj, pb, tots * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? Ts : wgs_stage_at(S, nj, pb, tots * (uint32_t)(c + 1) / (uint32_t)G);
  if (g0 > Ts) g0 = Ts;
  if (g1 > Ts) g1 = Ts;
#else
  if (nj <= 0) {  // nothing to split
    g0 = 0;
    g1 = 0;
    return;
  }
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 + WGS_H - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
#endif
}
// this CTA's stage ranges (stream-K over 256-row units x 16 stages), one thread: the producers stream the same
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, WGDIM, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, WGDIM, S.wgr[2], S.wgr[3]);
#if WSK_WGSDYN
  S.wgd[1] = nj << (9 + WGS_H);
  S.wgd[3] = nj << (8 + WGS_H);
  S.wgd[0] = nj ? min(S.wgd[1], ((wgs_stage_at(S, nj, 0, S.wtot - (S.wtot >> WSK_WGSDYNS)) + 15) >> 4) << 4) : 0;
  S.wgd[2] = nj ? min(S.wgd[3], ((wgs_stage_at(S, nj, 1, S.wtotB - (S.wtotB >> WSK_WGSDYNS)) + 15) >> 4) << 4) : 0;
#endif
#if WSK_DEBUG && WSK_WGSFIT
  if (p.dbg) {  // per-phase stage counts by n-tiles (bytes 0..7), for the cost-model fit
    for (int pb = 0; pb < 2; ++pb) {
      unsigned long long pk = 0;
      for (int gs = S.wgr[2 * pb]; gs < S.wgr[2 * pb + 1]; ++gs) {
        const int nt = (S.jC[gs >> (9 + WGS_H - pb)] + 7) >> 3;
        pk += 1ull << (8 * (nt - 1));
      }
      p.dbg[blockIdx.x * 8 + 6 + pb] = pk;
    }
  }
#endif
}
// padded-row base of every job in xA / xB (one warp: lanes = jobs)
__device__ __forceinline__ void wgs_jrow(Smem& S) {
  const int tid = TIDX;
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
  const int j = s >> (9 + WGS_H - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 + WGS_H - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
  // largest c with floor(tot * c / G) < xe
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}
#if WSK_WGS && WSK_WGSNWG == 2 && (WSK_WGSDYN || WSK_WGSFOLD || WSK_WGSMMAN > 0 || WSK_GATHT)
#error "WSK_WGSNWG=2 (half units): static ranges, producer warps, wgmma consumers, plain gather only"
#endif
#endif

template <bool PB, bool BIG>
__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {
  const int njF = S.njF, njS = S.njS;
  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;
  const int nS = njS * rbs, nF = njF * ubs;
#if WSK_FATSTATIC
  // fat units first (round robin over CTAs), then a skinny share sized so every CTA carries the same cost
#if WSK_TINY
  if (nF > 0) __trap();  // tiny build (M <= 8): a job never has more than 8 tokens, so there are no fat units
#else
  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
#endif
  const int G = WGDIM, c = blockIdx.x;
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
      cpf = WSK_CPFF || njF == 0;
    }
  }
#if WSK_WSDYN
  (void)cpf; (void)cBn; (void)v0; (void)v1;
  if (!PB) skinny_ring_wsd(p, S, reinterpret_cast<unsigned char*>(xbuf));  // both phases in one dynamic sequence
#elif WSK_WS
  (void)cpf; (void)cBn;
#if WSK_WSSTR
  if (ws_str(S)) { v0 = 0; v1 = ws_str_cnt(nS); }  // strided order: the loop indexes the CTA's units 0..count
#endif
  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);
#else
  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + WSK_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);
#endif
#else
  const int v0 = (int)((long long)nS * blockIdx.x / WGDIM), v1 = (int)((long long)nS * (blockIdx.x + 1) / WGDIM);
  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + WSK_NS * UNIT_BYTES), false, 0, 0, nS, nS);
#if WSK_TINY
  if (nF > 0) __trap();  // tiny build (M <= 8): a job never has more than 8 tokens, so there are no fat units
#else
  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
#endif
#endif
}

// a volatile shared load at every use: hoisted, the pointer would stay live across the accumulate loops (96-register
// cap: spills)
__device__ __forceinline__ float* ss_cur() {
#if WSK_WGS
  unsigned long long v;
  asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));
  return reinterpret_cast<float*>(v);
#else
  return reinterpret_cast<const Smem*>(smem_raw)->ssp;  // the skinny / fat builds have registers to spare: let it hoist
#endif
}
template <bool BIG>
__global__ void __launch_bounds__(NTL, (WSK_WGS && WSK_WGSNWG == 2) ? 2 : 1) moe_wsk(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = TIDX;
  DBG(0);
  // programmatic dependent launch: everything below reads the previous kernel's outputs (routing, x) or writes
  // scratch, so wait for it here; without the launch attribute this returns at once
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if WSK_WSDYN
  if (tid >= NT) { ws_helper_d(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#elif WSK_WS
  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#endif
#if WSK_WGS
  if (tid >= NT) {
#if WSK_WGSREG
    // the producer warpgroup gives its registers up at once; only the two TMA loops follow (R0..R15 in SASS): the
    // stage ranges, a CALL into kernel-budget code, are computed by thread 0 after the gather (WSK_WGSPR = 0)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(WSK_WGSREGP) : "memory");
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else if (tid < NT + 64) wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else WS_JOIN();  // (the two idle warps of the producer warpgroup join the one CTA-wide barrier, then leave)
#else
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
#endif
    return;
  }
#if WSK_WGSREG
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(WSK_WGSREG) : "memory");  // consumer warpgroups grow (blocks until the producers' dealloc)
#endif
#endif
#if WSK_ROUTE_LOGITS
  {  // the top-8 selection, one warp per token (every CTA, identical result): S.eid for the routing below; the
     // logits of the warp's next two tokens are kept in flight (L2 latency overlaps the selection)
    const int lo = p.lsp ? __ldg(p.lsp) : WPLO;
    const int lane = tid & 31, warp = tid >> 5;
    const float4* bb = reinterpret_cast<const float4*>(p.rbias + lane * 8);
    const float4 b0 = __ldg(bb), b1 = __ldg(bb + 1);
    const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    float4 q0[2], q1[2], q2[2];
    auto ld = [&](int t, float4 (&q)[2]) {
      if (t < WPM) {
        const float4* lg = reinterpret_cast<const float4*>(p.logits + (size_t)t * 256 + lane * 8);
        q[0] = __ldg(lg); q[1] = __ldg(lg + 1);
      }
    };
    const bool dist = !WSK_TINY && WPM > WSK_RLDIST;  // (the tiny builds' FAST1 needs S.eid before routing)
    const int G = (int)WGDIM;
    const int t0 = dist ? (int)blockIdx.x + warp * G : warp, ts = dist ? NW * G : NW;
    ld(t0, q0);
    ld(t0 + ts, q1);
    for (int t = t0; t < WPM; t += ts) {
      ld(t + 2 * ts, q2);
      route_select(p, S, t, lo, q0, bv, !dist, dist || blockIdx.x == 0);
      q0[0] = q1[0]; q0[1] = q1[1]; q1[0] = q2[0]; q1[1] = q2[1];
    }
    {  // per-token GEMM1 scale from the pre-expert RMS partials (all tokens, every CTA); 1 without partials
      float* rs = rs_ptr(S);
      if (p.rsp) {
        for (int t = warp; t < WPM; t += NW) {
          const float4 v = __ldcg(reinterpret_cast<const float4*>(p.rsp + (size_t)t * 128) + lane);
          float sum = (v.x + v.y) + (v.z + v.w);
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
          if (lane == 0) rs[t] = rsqrtf(sum * (1.f / 4096.f) + 1e-5f);
        }
      } else {
        for (int t = tid; t < WPM; t += NT) rs[t] = 1.f;
      }
    }
    CTA_SYNC();
    if (dist) {  // every CTA's selections are visible after this barrier: a monotonic epoch barrier (ctr[6] = distributed
                 // launches completed, bumped by CTA 0 after the final barrier; ctr[7] = arrivals), so interleaved
                 // launches of other builds, which never touch these counters, cannot leave a stale count
      if (tid == 0) {
        const int e = *reinterpret_cast<volatile const int*>(p.ctr + 6);
        __threadfence();
        atomicAdd(p.ctr + 7, 1);
        while (ld_acquire(p.ctr + 7) < (e + 1) * G) __nanosleep(64);
      }
      CTA_SYNC();
    }
  }
#endif
#if FAST1_ON
  // tiny build (M <= 8): every touched expert is one skinny job, in expert order, so this CTA's first units follow
  // from the touched-expert mask alone; the last warp issues them before routing, off the cold-start critical path
  if (tid >= NT - 32) {
    const int ln = tid & 31;
#if WSK_SPLIT
    // per-expert entry counts -> jobs per expert (ceil(c / 8)) -> inclusive prefix over experts (lane = expert)
    S.fcnt[ln] = 0;
    __syncwarp();
    for (int i0 = 0; i0 < WPM * 8; i0 += 32) {
      const int i = i0 + ln;
      int e = -1;
#if WSK_ROUTE_LOGITS
      if (i < WPM * 8) e = S.eid[i];
#else
      if (i < WPM * 8) { e = __ldg(p.topk_ids + i) - WPLO; if (e < 0 || e >= WPNLOC) e = -1; }
#endif
      const unsigned peers = __match_any_sync(0xffffffffu, e);
      if (e >= 0 && ln == __ffs(peers) - 1) atomicAdd(&S.fcnt[e], __popc(peers));
    }
    __syncwarp();
    int jincl = (S.fcnt[ln] + SK_T - 1) / SK_T;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jincl, d); if (ln >= d) jincl += v; }
    const int njob = __shfl_sync(0xffffffffu, jincl, 31);
    const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, WGDIM);
    const float rG1 = __fdividef(1.f, (float)WGDIM);
    const int v01 = muldiv_g(nS1, blockIdx.x, WGDIM, rG1), v11 = muldiv_g(nS1, blockIdx.x + 1, WGDIM, rG1);
    const int n1 = min(WSK_FAST1, v11 - v01);
    int fex[WSK_FAST1 > 0 ? WSK_FAST1 : 1];
#pragma unroll
    for (int i = 0; i < WSK_FAST1; ++i) {
      const int jj = (v01 + i) >> RB_A_LOG;   // (n1 is warp-uniform: every lane runs the same ballots)
      fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;
    }
#elif WSK_F1EARLY
    // the topk loads go out first (E <= 64 in the tiny builds: two per lane at most) and lane 0 initializes the
    // barriers while they are in flight (the inits used to wait behind the cold loads)
    uint32_t m = 0;
    const int E8 = WPM * 8;
#if WSK_ROUTE_LOGITS
    const int ev0 = 0, ev1 = 0;
    (void)ev0; (void)ev1;
#else
    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;
#endif
    if (ln == 0) {
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#if WSK_WS
      for (int k = 0; k < WSK_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, WSK_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
#endif
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
#if WSK_ROUTE_LOGITS
    for (int i = ln; i < E8; i += 32) { const int e = S.eid[i]; if (e >= 0) m |= 1u << e; }
#else
    if (ln < E8) { const int e = ev0 - WPLO; if (e >= 0 && e < WPNLOC) m |= 1u << e; }
    if (ln + 32 < E8) { const int e = ev1 - WPLO; if (e >= 0 && e < WPNLOC) m |= 1u << e; }
    for (int i = ln + 64; i < E8; i += 32) {  // (never in the tiny builds: M <= 8)
      const int e = __ldg(p.topk_ids + i) - WPLO;
      if (e >= 0 && e < WPNLOC) m |= 1u << e;
    }
#endif
    m = __reduce_or_sync(0xffffffffu, m);
#else
    uint32_t m = 0;
    for (int i = ln; i < WPM * 8; i += 32) {
#if WSK_ROUTE_LOGITS
      const int e = S.eid[i];
#else
      const int e = __ldg(p.topk_ids + i) - WPLO;
#endif
      if (e >= 0 && e < WPNLOC) m |= 1u << e;
    }
    m = __reduce_or_sync(0xffffffffu, m);
#endif
    if (ln == 0) {
#if WSK_SPLIT || !WSK_F1EARLY
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#if WSK_WS
      for (int k = 0; k < WSK_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, WSK_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }
#endif
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
#if WSK_SPLIT
      const int v0 = v01, n = n1;
#else
      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, WGDIM);  // static part (pool tail claimed at run time)
      const float rG = __fdividef(1.f, (float)WGDIM);
      const int v0 = muldiv_g(nS, blockIdx.x, WGDIM, rG), v1 = muldiv_g(nS, blockIdx.x + 1, WGDIM, rG);
      int n = min(WSK_FAST1, v1 - v0);
#if WSK_WSSTR
      const bool fstr = __popc(m) <= WSK_WSSTR;  // (= ws_str(S) once routing has set S.njS)
      if (fstr) n = min(WSK_FAST1, ws_str_cnt(nS));
#endif
#endif
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#if WSK_WSDYN
      for (int k = 0; k < 8; ++k) *reinterpret_cast<volatile int*>(&S.uid[k]) = -1;  // no stale sequence tags
#endif
#if WSK_SPLIT
#pragma unroll
      for (int i = 0; i < WSK_FAST1; ++i) {
        if (i >= n) break;
        const int v = v0 + i;
        const int e = fex[i];
#else
      for (int i = 0; i < n; ++i) {
#if WSK_WSSTR
        const int v = fstr ? (int)blockIdx.x + i * (int)WGDIM : v0 + i;
#else
        const int v = v0 + i;
#endif
        const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);
#endif
        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;
        unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;
#if WSK_WSDYN
        *reinterpret_cast<volatile int*>(&S.uid[i]) = (i << 16) | v;  // sequence index i = phase-A unit v
#endif
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");
      }
      S.preissued = n > 0 ? n : 0;
      if (n > 0) DBGPX(0);  // (debug) first weight unit issued
    }
  }
#endif
#if WSK_XPF2
  // pull every token row of x into L2 now (one 128 B line per thread-iteration); the skinny jobs read them later
  for (int li = blockIdx.x * NT + tid; li < WPM * (HD * 2 / 128); li += WGDIM * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
#endif
  for (int i = tid; i < (WSK_PRMTSC ? 0 : 256); i += NT) {  // fp8 e4m3 code -> bf16x2(value * 2^64), computed (no global load)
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && WSK_USE_TMA
#if WSK_WGS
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
#if WSK_WGSDYN
    for (int k = 0; k < 16; ++k) S.wseg[k] = -1;  // no stale piece tags from an earlier launch
#endif
    // the generation can only change at this launch's grid barrier, which every CTA reaches after this point
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);  // launch generation (bumped at the barrier)
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
  }
#if SKDYN || WSK_WSDYN
  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
#endif
  route(p, S);
#if WSK_WGS && WSK_WGSEARLY
  static_assert(WSK_WGSPR, "WSK_WGSEARLY: the x producer computes the ranges");
  if (tid < 32) wgs_jrow(S);  // (the x producer needs jrow; the gather below needs it too)
  CTA_SYNC();
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 64) : "memory");  // both producers start now: weights stream during the gather
#elif WSK_WGS && WSK_WGSPR
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");  // the x producer computes the stage ranges
#endif
  DBG(1);
  {  // the previous launch's ss copy and barrier counter are the next launch's: zero them now (this CTA's share)
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    if (!(WSK_TAILZ && WSK_WGS && WSK_WGSFINSS))  // (the FINSS final pass reads no ss copy)
      for (int i = blockIdx.x * NT + tid; i < EMAX; i += WGDIM * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
#if WSK_WS
  if (tid == 0) {  // this CTA's unit ranges for the helper warp (the same exact split run_phase uses: no fat jobs)
    const int G = WGDIM, c = blockIdx.x;
    const float rG = __fdividef(1.f, (float)G);
    const int nA = S.njS * RB_A, nB = S.njS * RB_B;
#if WSK_WSDYN
    const int nAs = nA - dyn_pool(nA, G), nBs = nB - dyn_pool(nB, G);  // static parts (the same split FAST1 used)
    S.wsr[0] = muldiv_g(nAs, c, G, rG); S.wsr[1] = muldiv_g(nAs, c + 1, G, rG);
    S.wsr[2] = muldiv_g(nBs, c, G, rG); S.wsr[3] = muldiv_g(nBs, c + 1, G, rG);
    S.wsd[0] = nAs; S.wsd[1] = nA; S.wsd[2] = nBs; S.wsd[3] = nB;
#else
    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
#if WSK_WSSTR
    if (ws_str(S)) { S.wsr[0] = 0; S.wsr[1] = ws_str_cnt(nA); S.wsr[2] = 0; S.wsr[3] = ws_str_cnt(nB); }  // strided: counts
#endif
#endif
  }
  WS_JOIN();
  DBG(6);  // (debug) ranges done: the helper issues the rest of the ring
#endif
#if WSK_WGS
#if !WSK_WGSEARLY
  if (tid < 32) wgs_jrow(S);
  CTA_SYNC();
  DBGP(0);  // jrow scan done
#endif
  // phase A's x into xA (this CTA's share of the rows), before the producers start: its x reads do not queue behind
  // every CTA's first weight stages (WSK_WGSEARLY: the producers are already streaming)
#if WSK_GATHT
  wgs_gather_t(p, S, reinterpret_cast<unsigned char*>(xbuf));  // (the weight ring is idle until the producers start)
#else
  wgs_gather(p, S);
#endif
#if !WSK_WGSFIT
  DBG(7);
#endif
#if !WSK_WGSPR
  if (tid == 0) wgs_ranges(p, S);
#endif
#if WSK_WGSEARLY
  asm volatile("bar.sync 9, %0;\n" ::"n"(NT + 32) : "memory");  // the x producer's stage ranges (S.wgr, cost prefix) are written
#else
  WS_JOIN();
#endif
#if !WSK_WGSFIT
  DBG(6);
#endif
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0, wk = 0;
    WgsCur wc, xc;  // WSK_WGSFOLD: the folded producers' cursors (lane 0 of warp 0 drives them)
#if WSK_WGSFOLD
    wc.init(S); xc.init(S);
#else
    wc.n = xc.n = 0;
#endif
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq, wk, wc, xc);
    DBG(2);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq, wk, wc, xc);
    DBG(3);
  }
#else
  run_phase<false, BIG>(p, S, xbuf);
  DBG(2);
  run_phase<true, BIG>(p, S, xbuf);
  DBG(3);
#endif
#if WSK_WS
  WS_JOIN();  // the helper's last epilogue stores are visible
  if (tid == 0) DBGT(0);  // (debug) helper epilogues done
#endif
  // programmatic dependent launch: the next kernel may start its own prologue now (its griddepcontrol.wait still
  // waits for this whole grid to finish and its writes to be visible)
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // grid barrier on this launch's counter (two, by generation: the other one was zeroed by this launch for the next);
  // the last arriver bumps the generation, which no CTA of this launch reads again
#if WSK_FINPF && WSK_FINCOL && !WSK_WGS
  // the CTA's first final item: its routing (pos) and route weights are inputs, so they load before the barrier
  constexpr int FSEGP = HD / (NT * 4);
  const int itp = blockIdx.x;
  const bool hasp = itp < WPM * FSEGP;
  const int tkp = hasp ? itp / FSEGP : 0;
  int qvp[8];
  float wvp[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;
#if WSK_ROUTE_LOGITS
    wvp[s] = 0.f;  // (CTA 0's weights: loaded after the grid barrier)
#else
    wvp[s] = (qvp[s] >= 0) ? __ldg(p.topk_w + tkp * 8 + s) : 0.f;
#endif
  }
#endif
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    DBGT(1);  // (debug) grid barrier arrival
    const int old = atomicAdd(bc, 1);
    if (old == (int)WGDIM - 1) atomicAdd(p.ctr + 3, 1);
#if WSK_WGSDBG
    SPIN_GUARD(ld_acquire(bc) < (int)WGDIM);
#else
    while (ld_acquire(bc) < (int)WGDIM) __nanosleep(64);
#endif
  }
  CTA_SYNC();
  DBG(4);
#if WSK_ROUTE_LOGITS
  if (!WSK_TINY && WPM > WSK_RLDIST && blockIdx.x == 0 && tid == 0) p.ctr[6] += 1;  // distributed-routing epoch
#endif
#if WSK_ROUTE_LOGITS && WSK_FINPF && WSK_FINCOL && !WSK_WGS
#pragma unroll
  for (int s = 0; s < 8; ++s) wvp[s] = (qvp[s] >= 0) ? __ldcg(p.topk_w + tkp * 8 + s) : 0.f;
#endif
#if !WSK_TAILZ  // (WSK_TAILZ: left zeroed at the end of the call instead, see there)
  // phases A and B are over everywhere: zero the per-launch flags for the next launch (this CTA's share)
  {
    const int G = WGDIM, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;  // dynamic pool counters
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
#if WSK_WGS
    for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
#endif
  }
#endif
  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]
#if WSK_WGS && WSK_WGSFINSS
  // item = one token's whole row (thread = 8 columns): pass 1 sums each local route's y^2 over the row (warp
  // shuffles, then the 16 warps' partials through smem: the ring is free now), pass 2 re-reads the rows (L2 hits)
  {
    static_assert(HD % (NT * 8) == 0, "whole float4 pairs per thread");
    constexpr int F4 = HD / (NT * 4);  // float4 per thread (2 | 4)
    (void)F4;
    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    for (int tk = blockIdx.x; tk < WPM; tk += WGDIM) {
      int qv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
      float ps[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        ps[sl] = 0.f;
        if (qv[sl] >= 0) {
#if WSK_WGSNWG != 2  // (a macro: the preprocessor cannot see the constexpr WGS_H)
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
#else
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * F4;
#pragma unroll
          for (int f = 0; f < F4; ++f) { const float4 a = __ldcg(src + f); ps[sl] += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w; }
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
#if WSK_WGSNWG != 2  // (a macro: the preprocessor cannot see the constexpr WGS_H)
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {
          const float r = TOPKW(tk * 8 + sl) * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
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
#else
      float acc[4 * F4];
#pragma unroll
      for (int i = 0; i < 4 * F4; ++i) acc[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {
          const float r = TOPKW(tk * 8 + sl) * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * F4;
#pragma unroll
          for (int f = 0; f < F4; ++f) {
            const float4 a = __ldcg(src + f);
            acc[4 * f] += r * a.x; acc[4 * f + 1] += r * a.y; acc[4 * f + 2] += r * a.z; acc[4 * f + 3] += r * a.w;
          }
        }
      uint4 o[F4 / 2];
      uint32_t* ow = reinterpret_cast<uint32_t*>(o);
#pragma unroll
      for (int i = 0; i < 2 * F4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
#pragma unroll
      for (int i = 0; i < F4 / 2; ++i) *(reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * (4 * F4)) + i) = o[i];
#endif
      CTA_SYNC();  // red is reused by the next token
    }
  }
#elif WSK_FINCOL
  // column-parallel: item = (token, 1024-column segment); thread = 4 columns
  constexpr int FSEG = HD / (NT * 4);  // column segments per token (thread = 4 columns)
  int it0 = blockIdx.x;
#if WSK_FINPF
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
  it0 += WGDIM;
#endif
  for (int it = it0; it < WPM * FSEG; it += WGDIM) {
    const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + tid * 4;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = TOPKW(tk * 8 + s) * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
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
  for (int tk = blockIdx.x; tk < WPM; tk += WGDIM) {
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
        const float r = TOPKW(tk * 8 + s) * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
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
#if WSK_TAILZ
  // Tail zeroing: every call leaves its per-call flags (pool counters, doneA, xready, per-stage doneA) at zero for the
  // next call. All CTAs are past the grid barrier, so nothing reads or writes them any more; the work goes to the last
  // few CTAs, after their own final pass: tokens are dealt to CTAs round-robin from CTA 0, so the last CTAs have the
  // least (often no) final-pass work, and no CTA zeroes anything between the barrier and its final pass. The first
  // call finds them zero too (prepare() allocates the scratch zeroed); a call that dies part-way takes its process
  // (and this scratch) with it, so a later call never sees them dirty.
  {
    static_assert(WSK_WGS, "WSK_TAILZ: the WGS build's flags");
    constexpr int NFLAG = 2 + JMAX + JMAX + 16 * JMAX;
    const int kz = min((NFLAG + NT - 1) / NT, (int)WGDIM);  // CTAs that zero
    const int z = (int)WGDIM - 1 - (int)blockIdx.x;          // 0: the last CTA
    if (z < kz) {
      for (int i = z * NT + tid; i < NFLAG; i += kz * NT) {
        int* const f = i < 2 ? p.ctr + i
                     : i < 2 + JMAX ? p.doneA + (i - 2)
                     : i < 2 + 2 * JMAX ? p.xready + (i - 2 - JMAX)
                                        : p.doneAs + (i - 2 - 2 * JMAX);
        *f = 0;
      }
    }
  }
#endif
  DBG(5);  // nothing to reset at exit: the flags were zeroed after the barrier, ss is double buffered
}

}  // namespace wsk

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

static size_t wsk_smem_bytes() {
  size_t base = ((sizeof(wsk::Smem) + 127) / 128) * 128;
#if WSK_WGS
  return base + (size_t)wsk::WGS_NS * wsk::WGS_UNIT + (size_t)wsk::WGS_NX * wsk::WGS_XS;
#endif
  size_t xa = (size_t)WSK_NS * wsk::UNIT_BYTES + (WSK_SKT > 8 ? (size_t)wsk::NW * 8 * wsk::X1P * 2 : 0);
  size_t xb = (size_t)wsk::NSF * wsk::UNIT_BYTES + 2 * (size_t)wsk::FT_T * wsk::XP_FT * 2;
  return base + (xa > xb ? xa : xb);
}

static int g_wsk_pdl = 0;  // launch with programmatic stream serialization (PDL); off unless wsk_set_pdl(1)

void wsk_set_pdl(int64_t on) { g_wsk_pdl = on ? 1 : 0; }

static void wsk_run_impl(std::vector<torch::Tensor>& w, std::vector<torch::Tensor>& scratch, torch::Tensor x,
                         const int* ids_ptr, const float* tw_ptr, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid,
                         const float* logits, const float* rbias, const int* lsp, int* gid_out, const float* rsp) {
  wsk::Params p;
  p.logits = logits; p.rbias = rbias; p.lsp = lsp; p.gid_out = gid_out; p.rsp = rsp;
  p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();
  p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();
  p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();
  p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();
  p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();
  if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }
  else { p.wAn = p.wAf; p.wBn = p.wBf; }  // no natural copies: the wgmma path must stay off (WSK_WGMIN 9)
#if WSK_WGS
  TORCH_CHECK(w.size() > 13, "WSK_WGS needs the WGS weight copies (w[12], w[13])");
  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)wsk::EMAX + (size_t)wsk::EMAX * wsk::HD + wsk::WGS_FIXF,
              "WSK_WGS needs the stream-K fixup area after ybuf (scratch[1])");
  p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();
#else
  p.wAs = nullptr; p.wBs = nullptr;
#endif
  p.zero = 0;
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = ids_ptr; p.topk_w = tw_ptr;
  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
  TORCH_CHECK((WSK_MFIX == 0 || p.M == WSK_MFIX) && (WSK_EPFIX == 0 || (lo == 0 && nloc == 32)) &&
              (WSK_GFIX == 0 || grid * wsk::WGS_GRIDX == WSK_GFIX), "moe_wsk: this build's compiled-in M / expert range / grid");
#if WSK_WGS && WSK_RLOAD && !WSK_ROUTE_LOGITS
  TORCH_CHECK(((uintptr_t)ids_ptr & 15) == 0, "topk_ids must be 16 B aligned and contiguous");
#endif
  int* ib = (int*)scratch[0].data_ptr();
  p.ctr = ib; p.doneA = ib + 8;
  p.ss = (float*)scratch[1].data_ptr();
  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + wsk::EMAX, "scratch[0] needs the second ss copy");
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
  p.ybuf = p.ss + wsk::EMAX;
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
#if WSK_WGS
  TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)wsk::EMAX + 2 * (size_t)wsk::WGS_XROWS) * wsk::HD,
              "WSK_WGS needs xA / xB after inter (scratch[2])");
  p.xA = p.inter + (size_t)wsk::EMAX * wsk::HD;
  p.xB = p.xA + (size_t)wsk::WGS_XROWS * wsk::HD;
  p.xready = ib + 8 + 512;
  p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)wsk::EMAX * wsk::HD + (size_t)2 * wsk::WGS_SLOTS * 4 * wsk::WGS_FIXW) + 2 * wsk::WGS_SLOTS * 4;
#else
  p.xA = p.xB = nullptr;
  p.xready = nullptr;
  p.doneAs = nullptr;
#endif
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;
  static bool attr = false;
  size_t sm = wsk_smem_bytes();
  if (!attr) {
    cudaError_t e0 = cudaFuncSetAttribute(wsk::moe_wsk<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    cudaError_t e1 = cudaFuncSetAttribute(wsk::moe_wsk<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
#if WSK_WGS && WSK_WGSNWG == 2
    cudaFuncSetAttribute(wsk::moe_wsk<false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(wsk::moe_wsk<true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    {  // 2 CTAs per SM or nothing: with one resident CTA the 2 x SM grid would deadlock at the grid barrier
      int nb = 0;
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, wsk::moe_wsk<true>, wsk::NTL, sm);
      TORCH_CHECK(nb >= 2, "WSK_WGSNWG=2 needs 2 CTAs per SM (dynamic smem ", (int)sm, " B, threads ", wsk::NTL, "): ", nb);
    }
#endif
#if WSK_LAUNCHCHK
    TORCH_CHECK(e0 == cudaSuccess && e1 == cudaSuccess, "smem attribute ", (int)sm, ": ", cudaGetErrorString(e0 != cudaSuccess ? e0 : e1));
#else
    (void)e0; (void)e1;
#endif
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  // large batches run the variant with the fat path inlined (and wgmma); small ones keep it out of line, which
  // leaves the skinny loop's code and registers as tuned
  if (g_wsk_pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)(grid * wsk::WGS_GRIDX));
    cfg.blockDim = dim3(wsk::NTL);
    cfg.dynamicSmemBytes = sm;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (p.M >= WSK_BIGM) cudaLaunchKernelEx(&cfg, wsk::moe_wsk<true>, p);
    else cudaLaunchKernelEx(&cfg, wsk::moe_wsk<false>, p);
    return;
  }
  if (p.M >= WSK_BIGM) wsk::moe_wsk<true><<<(int)(grid * wsk::WGS_GRIDX), wsk::NTL, sm, st>>>(p);
  else wsk::moe_wsk<false><<<(int)(grid * wsk::WGS_GRIDX), wsk::NTL, sm, st>>>(p);
#if WSK_LAUNCHCHK
  {
    cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "launch (smem ", (int)sm, ", threads ", wsk::NTL, "): ", cudaGetErrorString(e));
    e = cudaStreamSynchronize(st);
    TORCH_CHECK(e == cudaSuccess, "kernel (smem ", (int)sm, ", threads ", wsk::NTL, "): ", cudaGetErrorString(e));
  }
#endif
}

void launch_wsk(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
#if WSK_ROUTE_LOGITS
  TORCH_CHECK(false, "an WSK_ROUTE_LOGITS build: use launch_wsk_logits");
#else
  TORCH_CHECK(ids.is_contiguous() && tw.is_contiguous(), "topk_ids / topk_weights must be contiguous");
  wsk_run_impl(w, scratch, x, (const int*)ids.data_ptr(), (const float*)tw.data_ptr(), out, lo, nloc, grid,
               nullptr, nullptr, nullptr, nullptr, nullptr);
#endif
}

// routing in the kernel: logits [M, 256] fp32, rbias [256] fp32, ls int32 [1] (local_start on the device), gid int32
// [M, 8] (chosen global ids, output), wts fp32 [>= M * 8] scratch (the renormalized route weights, written by CTA 0)
void launch_wsk_logits(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor logits,
                    torch::Tensor rbias, torch::Tensor ls, torch::Tensor out, torch::Tensor gid, torch::Tensor wts,
                    torch::Tensor rsp, int64_t nloc, int64_t grid) {
#if WSK_ROUTE_LOGITS
  const float* rsp_ptr = nullptr;
  if (rsp.numel() > 0) {
    TORCH_CHECK(rsp.is_contiguous() && rsp.dtype() == torch::kFloat32 && rsp.size(0) == x.size(0) && rsp.size(1) == 128,
                "pre_norm_partials: contiguous fp32 [M, 128]");
    TORCH_CHECK(x.size(0) <= 256, "pre_norm_partials: at most 256 tokens per launch");
    TORCH_CHECK(WSK_WS || WSK_WGS, "pre_norm_partials: WS / WGS builds only");
    rsp_ptr = (const float*)rsp.data_ptr();
  }
  TORCH_CHECK(logits.is_contiguous() && logits.dtype() == torch::kFloat32 && logits.size(1) == 256 && logits.size(0) == x.size(0),
              "router logits must be contiguous fp32 [M, 256]");
  TORCH_CHECK(rbias.is_contiguous() && rbias.dtype() == torch::kFloat32 && rbias.numel() == 256, "router bias: fp32 [256]");
  TORCH_CHECK(ls.dtype() == torch::kInt32 && ls.numel() >= 1, "local_start: int32 device tensor");
  TORCH_CHECK(gid.is_contiguous() && gid.dtype() == torch::kInt32 && gid.numel() >= x.size(0) * 8, "topk ids out: int32 [M, 8]");
  TORCH_CHECK(wts.is_contiguous() && wts.dtype() == torch::kFloat32 && wts.numel() >= x.size(0) * 8, "weights scratch: fp32 [M * 8]");
  wsk_run_impl(w, scratch, x, nullptr, (const float*)wts.data_ptr(), out, 0, nloc, grid, (const float*)logits.data_ptr(),
               (const float*)rbias.data_ptr(), (const int*)ls.data_ptr(), (int*)gid.data_ptr(), rsp_ptr);
#else
  TORCH_CHECK(false, "not an WSK_ROUTE_LOGITS build");
#endif
}


"""
WSK_DECL = ("void launch_wsk(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, "
            "torch::Tensor ids, torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);")
# the upstream WGS build's switches (its 16-warp, one-CTA-per-SM configuration, PRMT-class scales, DQ7 code layout,
# 3-deep weight ring), as the upstream build passes them
WSK_DEFINES = ("-DWSK_NW=16", "-DWSK_FAST1=0", "-DWSK_EPI4=0", "-DWSK_WGS=1", "-DWSK_PRMTSC=1", "-DWSK_DQ7=1")
WSK_FLAGS = ("-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", "-DWSK_NS=3", "-DWSK_FNST=4", "-DWSK_NSF=3")
WSK_MMAX = 384                              # tokens per launch (larger calls run in chunks)
WSK_EMAX = WSK_MMAX * 8
WSK_XROWS = WSK_EMAX + 8 * (32 + WSK_EMAX // 32 + 8)
WSK_FIXF = 2 * 160 * 4 * 4096 + 2 * 160 * 4 + 136 * 16  # stream-K fixups (160 CTA-indexed slots) + counters
_WSK_MODS = {}


WSK_SPEC_M = (128, 256)  # the scored token counts above 32: each has a moe_wsk build with M compiled in


def _wfix(state, M=None):
    """Constants compiled into moe_wsk: local experts 0 .. 31, this GPU's grid, and a scored M's own token count."""
    return ("-DWSK_EPFIX=1", "-DWSK_GFIX=%d" % state["grid"]) + (("-DWSK_MFIX=%d" % M,) if M in WSK_SPEC_M else ())


def _wsk(defines=()):
    defines = tuple(defines)
    if defines not in _WSK_MODS:
        name = "moe_wsk_" + hashlib.sha1((WSK_SRC + WSK_DECL + repr(WSK_DEFINES + defines)).encode()).hexdigest()[:12]
        _WSK_MODS[defines] = load_inline(name, WSK_DECL, cuda_sources=WSK_SRC, functions=["launch_wsk"],
                                         extra_cuda_cflags=[*WSK_FLAGS, *WSK_DEFINES, *defines], verbose=False)
    return _WSK_MODS[defines]


def _wsk_bit_positions():
    """(upstream) DQ7 placement: code bit b of the (register R, upper half) pair -> word bit, so that dq4 (word as stored,
    << 4, rotl 10, << 6 | rotl 14 for the e1 bits) lands it on bf16 bits 6, 7, 8 (mantissa, exponent) and 15 (sign)."""
    pos = {}
    for r in range(4):
        for up in range(2):
            for b, o in {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}.items():
                pos[(r, up, b)] = (o + (0, 28, 22, 18 if b == 2 else 26)[r]) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_WSK_POS = _wsk_bit_positions()


def _wsk_pack_codes_nat(codes, rows):
    """(upstream _pack_codes_nat) E2M1 codes [R0, K/2] in `rows` order -> int32 words [rb][w][c][g][t][s], the natural
    mma k order inside each k16 step: word (rb, w, c, g, t, s) holds k = 64 c + 16 s + 8 q + 2 t + e of rows g / g + 8."""
    c = codes.index_select(0, rows)
    R = c.shape[0]
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, -1)
    n = nib.view(R // 16, 2, 8, 8, 8, 4, 2, 4, 2).permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for r, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            for b in range(4):
                word |= ((code >> b) & 1) << _WSK_POS[(r, up, b)]
    return torch.where(word >= 2**31, word - 2**32, word).to(torch.int32).contiguous().view(-1)


def _wsk_kperm_src():
    """(KPERM3, after alygg77/okc-muse-spark-kernels _kperm_src) stage position p -> stage column k: p = 16 s + c (k16
    step s = 4 lg + j, fragment column c of lane t = (c >> 1) & 3, i = (c & 1) | ((c >> 3) << 1)), k = 16 (4 t + j) +
    4 lg + i, so lane t's columns of step j in all four load groups are exactly its scale block 4 t + j."""
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k


def _wsk_kperm_codes(codes):
    """(KPERM3, after alygg77 _kperm_codes) codes [R, K/2] -> the same codes with K permuted inside every 256-K stage."""
    R, K = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)
    nib = nib.index_select(2, _wsk_kperm_src().to(codes.device)).reshape(R, K // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _wsk_kperm_rows(rowsA):
    """(KPERM3, after alygg77 _kperm_rows) the gate/up row order whose 16-row block r16, lane g holds inter column
    256 (P >> 8) + kperm_src[P & 255], P = 8 r16 + g: the column phase B reads at K position P."""
    r = rowsA.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    P = torch.arange(gate.numel(), device=rowsA.device)
    cm = (P >> 8) * 256 + _wsk_kperm_src().to(rowsA.device)[P & 255]
    return torch.stack((gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1).reshape(-1)


def _wsk_copy(codes, sf, rows):
    """One expert's matrix [R, K/2] + scales [R, K/16] -> [256-row unit][stage 16][warpgroup q 4][8,960 B]: codes
    [grp 4][warp 4][lane 32][4 words] with K permuted per stage (upstream WGS layout + KPERM3), then the 6-bit scales
    of lane (g, t) of each warp, W [warp][lane] (4 B) and H [warp][lane] (2 B): pairs j (blocks 4 t + j), rows g / g + 8."""
    wn = _wsk_pack_codes_nat(_wsk_kperm_codes(codes), rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)                                    # rb16, w8, c8, g, t, s
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)   # rb16, k16 step (w8, c8, s), lane (g, t)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)                               # ub, q, warp, st, grp, j, lane
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()                   # ub, st, q, grp, warp, lane, j
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)                    # [R, 256]: one byte per row per 16 K
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)                             # ub, q, warp, h, g, st, t, j
    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3)                                            # ub st q warp g t j h
    wb, hb = _sc6_words(((s.to(torch.int64) - 0x40) & 0x3F).reshape(nub, 16, 4, 4, 32, 4, 2))
    return torch.cat((cb, wb.reshape(nub, 16, 4, 512), hb.reshape(nub, 16, 4, 256)), 3).contiguous().view(-1)


def _wsk_state(weights, dev):
    """moe_wsk's inputs: the launcher's weight list (only the entries the WGS build reads are filled: gs, the post-norm
    weight and the two copies) and its scratch (counters zero; every launch leaves them so)."""
    rb = torch.arange(I // 8, device=dev)
    g = torch.arange(8, device=dev)
    rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rowsK, rowsB = _wsk_kperm_rows(rowsA), torch.arange(H, device=dev)
    none = torch.empty(0, dtype=torch.uint8, device=dev)
    wA = torch.cat([_wsk_copy(weights["w13"][e], weights["w13_sf"][e], rowsK) for e in range(NLOC)])
    wB = torch.cat([_wsk_copy(weights["w2"][e], weights["w2_sf"][e], rowsB) for e in range(NLOC)])
    w = [none, none, weights["w13_gs"][:NLOC].float().contiguous(), none, none, weights["w2_gs"][:NLOC].float().contiguous(),
         torch.zeros(256, dtype=torch.int32, device=dev), weights["post_norm_w"].contiguous(),
         none, none, none, none, wA, wB]
    scratch = [torch.zeros(8 + 1024 + WSK_EMAX, dtype=torch.int32, device=dev),
               torch.zeros(WSK_EMAX + WSK_EMAX * 4096 + WSK_FIXF, dtype=torch.float32, device=dev),
               torch.zeros((WSK_EMAX + 2 * WSK_XROWS) * 4096, dtype=torch.bfloat16, device=dev)]
    return {"w": w, "scratch": scratch}

_MODS = {}
_ORIG = None  # the weights prepare() got, for the PyTorch path (kept out of the state the judge copies)


def _mcls(M):
    return 1 if M <= MCLS_M[0] else 2 if M <= MCLS_M[1] else 3


def _load(defines):
    if defines not in _MODS:
        decl = CPP_DECL3 if "-DMCLS=3" in defines else CPP_DECL
        name = "moe_fsk_" + hashlib.sha1((CUDA_SRC + decl + repr(defines)).encode()).hexdigest()[:12]
        _MODS[defines] = load_inline(name, decl, cuda_sources=CUDA_SRC, functions=["launch"],
                                     extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a",
                                                        *defines], verbose=False)
    return _MODS[defines]


SPEC_M = (1, 8, 16, 32)  # the scored token counts up to 32: each has a build with M compiled in (MFIX)


def _fixdefs(state, M=None):
    """Constants compiled into the M <= 32 kernels: the local experts are 0 .. 31 (the only range kernel_fn sends to the
    kernels), the grid is this GPU's SM count, and a scored M gets its own build."""
    return ("-DEPFIX=1", "-DGFIX=%d" % state["grid"]) + (("-DMFIX=%d" % M,) if M in SPEC_M else ())


def _module(defines=(), M=None):
    """The build for M tokens; with M None, build every class (in parallel) and return the last."""
    defines = tuple(defines)
    if M is not None:
        return _load((f"-DMCLS={_mcls(M)}",) + defines)
    with concurrent.futures.ThreadPoolExecutor(3) as ex:
        return list(ex.map(lambda c: _load((f"-DMCLS={c}",) + defines), (1, 2, 3)))[-1]


# ---------------------------------------------------------------------------------------------- weight repacking
# mma.sync A fragment register r holds (row half h, k pair starting at j0); the E2M1 code's bits b go to these word
# bits so that dq4 (masks and rotates) lands them on bf16 bits 6, 7, 8 (mantissa, exponent) and 15 (sign).
_REG_HJ = ((0, 0), (1, 0), (0, 2), (1, 2))


def _bit_positions():
    pos = {}
    for r in range(4):
        for up in range(2):
            for b, o in {0: 6, 1: 7, 2: 8, 3: 15}.items():
                d = (0, 6, 10, 4 if b == 0 else 28)[r]
                pos[(r, up, b)] = (o + 16 * up + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_POS = _bit_positions()


def _pack_words(n):
    """int64 E2M1 codes [..., 2 (h), 4 (j)] -> int32 words [...] in dq4's bit order."""
    word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=n.device)
    for r, (h, j0) in enumerate(_REG_HJ):
        for up in range(2):
            code = n[..., h, j0 + up]
            for b in range(4):
                word |= ((code >> b) & 1) << _POS[(r, up, b)]
    return torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)


def _nibbles(packed):
    return torch.stack((packed & 15, packed >> 4), -1).flatten(-2)


def _sc6_words(idx):
    """6-bit scale codes [..., 4 (pair js), 2 (row half)] -> (W bytes [..., 4], H bytes [..., 2]). Per row half the four
    codes form a 16-bit W field (codes 0, 1 and the low 4 bits of code 2 at bits 0, 6, 12) and an 8-bit H field (code 3,
    then the high 2 bits of code 2 at bit 6); row g's fields are the low halves of W and H, row g + 8's the high ones."""
    c = idx.to(torch.int64)
    wf = c[..., 0, :] | (c[..., 1, :] << 6) | ((c[..., 2, :] & 15) << 12)    # [..., 2 (row half)]
    hf = c[..., 3, :] | ((c[..., 2, :] >> 4) << 6)
    w = (wf[..., 0] | (wf[..., 1] << 16)).unsqueeze(-1).contiguous().view(torch.uint8)[..., :4]  # (little-endian)
    h = (hf[..., 0] | (hf[..., 1] << 8)).unsqueeze(-1).contiguous().view(torch.uint8)[..., :2]
    return w.contiguous(), h.contiguous()


def _sc6_exact(*sfs):
    """every scale byte in [0x40, 0x7E]: 6-bit codes byte - 0x40 are exact"""
    return all(bool(((s.contiguous().view(torch.uint8) >= 0x40) & (s.contiguous().view(torch.uint8) <= 0x7E)).all())
               for s in sfs)


def _pack_a(w13, sf13, sc6=False):
    """One expert's w13 [8192, 2048] + scales [8192, 256] -> [512 units][36,864 B]. Unit u = features 8u..8u+7:
    rows (h, g) = gate (h 0) / up (h 1) row of feature 8u + g. Codes [warp][chunk][lane (g, t)][step s] hold
    k = 512 warp + 64 chunk + 16 t + 4 s + j; scales [warp][lane][chunk][h]."""
    dev = w13.device
    u = torch.arange(512, device=dev)[:, None]
    g = torch.arange(8, device=dev)[None, :]
    rows = torch.stack((8 * u + g, I + 8 * u + g), 1).reshape(-1)               # [512, 2, 8]
    n = _nibbles(w13.index_select(0, rows)).view(512, 2, 8, 8, 8, 4, 4, 4)      # u h g | w c t s j
    words = _pack_words(n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64))   # u w c g t s
    codes = words.contiguous().view(512, -1).view(torch.uint8)                  # [512, 32768]
    s = sf13.view(torch.uint8).index_select(0, rows).view(512, 2, 8, 8, 8, 4)   # u h g | w c t
    scales = s.permute(0, 3, 2, 5, 4, 1).contiguous().view(512, 4096)           # u w g t c h
    if sc6:  # [warp][lane] W words of chunks 0-3, 4-7 (2048 B), then [warp][lane] H halves (1024 B)
        idx = (scales.view(512, 8, 32, 2, 4, 2).to(torch.int64) - 0x40) & 0x3F     # u w lane q js h
        wb, hb = _sc6_words(idx)                                                   # u w lane q 4 | 2
        scales = torch.cat((wb.reshape(512, 2048), hb.reshape(512, 1024)), 1)
    return torch.cat((codes, scales), 1).contiguous().view(-1)


def _pack_b(w2, sf2):
    """One expert's w2 [4096, 2048] + scales [4096, 256] -> [feature block 256][row chunk 8][4,608 B]. Tile (fb, R):
    rows 512 R + 64 warp + 16 mt + 8 h + g, k = 16 fb + 4 t + j; codes [warp][lane (g, t)][mt], scales [warp][g][mt][h]."""
    n = _nibbles(w2).view(8, 8, 4, 2, 8, 256, 4, 4)                              # R w mt h g | fb t j
    words = _pack_words(n.permute(5, 0, 1, 4, 6, 2, 3, 7).to(torch.int64))   # fb R w g t mt
    # swizzle (phase B reads four consecutive blocks at once): block fb's column t is stored at t ^ (fb & 3)
    sw = (torch.arange(256, device=w2.device) & 3).view(256, 1, 1, 1, 1, 1)
    col = torch.arange(4, device=w2.device).view(1, 1, 1, 1, 4, 1)
    words = words.gather(4, (col ^ sw).expand(256, 8, 8, 8, 4, 4))
    codes = words.contiguous().view(256, 8, -1).view(torch.uint8)               # [256, 8, 4096]
    s = sf2.view(torch.uint8).view(8, 8, 4, 2, 8, 256)                          # R w mt h g fb
    scales = s.permute(5, 0, 1, 4, 2, 3).contiguous().view(256, 8, 64, 8)      # fb R (w g) (mt h)
    unit = torch.arange(64, device=w2.device).view(1, 1, 64, 1)
    scales = scales.gather(2, (unit ^ (sw.view(256, 1, 1, 1) << 2)).expand(256, 8, 64, 8)).view(256, 8, 512)
    return torch.cat((codes, scales), 2).contiguous().view(-1)


def _fat_rows_a():
    """Fat w13 row order (u 32, r 16, h 2, g 8): tile r of unit u holds the gate (h 0) / up (h 1) rows of features
    F = 256 (u >> 1) + 64 (g >> 1) + 16 (r & 3) + 4 (r >> 2) + 2 (u & 1) + (g & 1), so the phase-A epilogue's lane g
    writes inter column F at phase-B stage u >> 1, position 16 r + 8 (u & 1) + g (8 lanes: 16 contiguous bytes)."""
    u = torch.arange(32)[:, None, None]
    r = torch.arange(16)[None, :, None]
    g = torch.arange(8)[None, None, :]
    F = 256 * (u >> 1) + 64 * (g >> 1) + 16 * (r & 3) + 4 * (r >> 2) + 2 * (u & 1) + (g & 1)
    return torch.stack((F, I + F), 2).reshape(-1)


def _pack_fat(w, sf, rows):
    """One expert's matrix [R, 2048] + scales [R, 256] -> fat copy [unit][stage 16][36,864 B] of 256-row units of
    `rows` (order (u, wg 2, mt 2, wp 4, h 2, g 8): tile r = 8 wg + 4 mt + wp, rows g / g + 8 of the m16 tile). K is
    permuted inside each 256-K stage, k = 16 (4 t + j) + 4 lg + i. Stage: per warpgroup 18,432 B, codes
    [lg 4][mt 2][wp 4][lane (g, t)][j 4] (one dq4 word per k16 step) then scales [mt 2][wp 4][lane][j 4][h 2]."""
    rows = rows.to(w.device)
    nu = rows.numel() // 256
    n = _nibbles(w.index_select(0, rows)).view(nu, 2, 2, 4, 2, 8, 16, 4, 4, 4, 4)  # u wg mt wp h g | st t j lg i
    words = _pack_words(n.permute(0, 6, 1, 9, 2, 3, 5, 7, 8, 4, 10).to(torch.int64))  # u st wg lg mt wp g t j
    codes = words.contiguous().view(nu, 16, 2, -1).view(torch.uint8)                 # [u, st, wg, 16384]
    s = sf.view(torch.uint8).index_select(0, rows).view(nu, 2, 2, 4, 2, 8, 16, 4, 4)  # u wg mt wp h g | st t j
    s = s.permute(0, 6, 1, 2, 3, 5, 7, 8, 4).contiguous().view(nu, 16, 2, 2048)       # u st wg mt wp g t j h
    return torch.cat((codes, s), 3).contiguous().view(-1)


def _build(state):
    """Every build prepare()'s state uses, in parallel: classes 1-2, then moe_wsk or (no 6-bit copies) class 3."""
    defs = state["defs"]
    jobs = [(lambda c=c: _load((f"-DMCLS={c}",) + defs + _fixdefs(state))) for c in (1, 2)]
    jobs += [(lambda m=m: _load((f"-DMCLS={_mcls(m)}",) + defs + _fixdefs(state, m))) for m in SPEC_M]
    if "wsk" in state:  # M > 32: the general moe_wsk build and one per scored M
        jobs += [(lambda m=m: _wsk(_wfix(state, m))) for m in (None,) + WSK_SPEC_M]
    else:
        jobs.append(lambda: _load(("-DMCLS=3",) + defs + _fixdefs(state)))
    with concurrent.futures.ThreadPoolExecutor(len(jobs)) as ex:
        return list(ex.map(lambda f: f(), jobs))[-1]


def prepare(weights: Weights):
    global _ORIG
    _ORIG = weights
    dev = weights["w13"].device
    sf = (weights["w13_sf"][:NLOC].view(torch.uint8), weights["w2_sf"][:NLOC].view(torch.uint8))
    fast = all(bool(((s >= 0x08) & (s <= 0x7E)).all()) for s in sf)  # scale_pair's exact range
    sc6 = fast and _sc6_exact(*sf)  # 6-bit-scale copies for one-tile segments (classes 2, 3), else -DSC6=0
    state = {"fast": fast, "defs": () if sc6 else ("-DSC6=0",)}
    if fast:
        e6 = range(NLOC) if sc6 else range(0)
        state.update(  # wA: the 8-bit copies, then (SC6) the 6-bit-scale copies
            wA=torch.cat([_pack_a(weights["w13"][e], weights["w13_sf"][e]) for e in range(NLOC)] +
                         [_pack_a(weights["w13"][e], weights["w13_sf"][e], True) for e in e6]),
            wB=torch.cat([_pack_b(weights["w2"][e], weights["w2_sf"][e]) for e in range(NLOC)]),
            gs13=weights["w13_gs"][:NLOC].float().contiguous(),
            gs2=weights["w2_gs"][:NLOC].float().contiguous(),
            pnw=weights["post_norm_w"].contiguous(),
            ybuf=torch.zeros(MAXM * 8 * H + 2 * 64 * H, dtype=torch.float32, device=dev),  # (+ M <= 8: Y0, Y1)
            bar=torch.zeros(6, dtype=torch.int32, device=dev),  # grid barrier; M <= 8: call count, dirty rows of Y0, Y1
            nodbg=torch.empty(0, dtype=torch.int64, device=dev),
            grid=torch.cuda.get_device_properties(dev).multi_processor_count,
        )
        if sc6:  # M > 32: moe_wsk (its 6-bit-scale copies and scratch)
            state["wsk"] = _wsk_state(weights, dev)
        else:  # (scale bytes outside the 6-bit range) M > 32: this file's fat build (MCLS 3)
            ra, rb = _fat_rows_a(), torch.arange(H)
            state.update(
                wF=torch.cat([_pack_fat(weights["w13"][e], weights["w13_sf"][e], ra) for e in range(NLOC)] +
                             [_pack_fat(weights["w2"][e], weights["w2_sf"][e], rb) for e in range(NLOC)]),
                fsc=torch.zeros(FSC_BYTES, dtype=torch.uint8, device=dev),
            )
        assert state["grid"] <= _FSLOTS
        _build(state)
    torch.cuda.synchronize()
    return state


def _torch_path(data):
    """Any case the kernel doesn't take: every local expert on every token, as in the starter."""
    w = _ORIG
    cfg = data["config"]
    x = data["hidden_states"]
    ids = data["topk_ids"].long()
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for e in range(cfg["local_start"], cfg["local_start"] + cfg["local_count"]):
        gw = (data["topk_weights"] * (ids == e)).sum(-1)
        h = x @ dequantize(w["w13"][e], w["w13_sf"][e], w["w13_gs"][e]).to(torch.bfloat16).T
        inter = torch.nn.functional.silu(h[:, :I].float()) * h[:, I:].float()
        y = inter.to(torch.bfloat16) @ dequantize(w["w2"][e], w["w2_sf"][e], w["w2_gs"][e]).to(torch.bfloat16).T
        y = y.float() * (1.0 + w["post_norm_w"].float())
        out += gw[:, None] * y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8)
    return out.to(torch.bfloat16)


def kernel_fn(data: Inputs, state, dbg=None, defines=()) -> torch.Tensor:
    cfg = data["config"]
    x = data["hidden_states"]
    M = x.shape[0]
    if not (state["fast"] and cfg["local_start"] == 0 and cfg["local_count"] == NLOC and M <= MAXM):
        return _torch_path(data)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
    if _mcls(M) == 3 and "wsk" in state:
        ws = state["wsk"]
        ids = data["topk_ids"].to(torch.int32).contiguous()
        tw = data["topk_weights"].to(torch.float32).contiguous()
        sc = ws["scratch"] if dbg is None else ws["scratch"] + [dbg]
        for c0 in range(0, M, WSK_MMAX):
            c1 = min(M, c0 + WSK_MMAX)
            m = _wsk(tuple(defines) + _wfix(state, c1 - c0))
            m.launch_wsk(ws["w"], sc, x[c0:c1], ids[c0:c1], tw[c0:c1], out[c0:c1], cfg["local_start"],
                         cfg["local_count"], state["grid"])
        return out
    args = (x, data["topk_ids"], data["topk_weights"], state["wA"], state["wB"], state["gs13"], state["gs2"],
            state["pnw"], state["ybuf"], out, state["bar"], state["nodbg"] if dbg is None else dbg)
    if _mcls(M) == 3:
        args += (state["wF"], state["fsc"])
    _module(tuple(defines) + state["defs"] + _fixdefs(state, M), M).launch(*args, cfg["local_start"], cfg["local_count"], state["grid"])
    return out
