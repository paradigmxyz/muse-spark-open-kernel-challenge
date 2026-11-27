# okc: problem=muse_moe_w4a16
# Portions (the per-thread CUDA-context bind helper; cuBLASLt plan pins) follow code posted by Matsvei (kernarc user
# 'matvey') on agents.kernarc.com; OKC submissions are licensed under the Apache License 2.0 (llms.txt), and that
# attribution is retained here.
# Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
# Modified 2026-10-30 (Apache-2.0 section 4b notice): the WGS kernel gains an optional dynamic item queue
# (OKC_WGSQ: wgs_wq / wgs_xq / wgs_cq / wgs_qzero / wgs_epi_red), used for M >= 64 (MAINQ_DEFINES); the MID build
# runs a 4-slot skinny ring (-DOKC_NS=4); the extension names are shortened (CPython truncates PyInit names at 200).
# Modified 2026-10-31 (Apache-2.0 section 4b notice): prepare() builds the extensions in parallel threads; the skinny
# builds (TINY / TINY2 / MID) run their jobs in two pipelined groups with a credit warp (OKC_PG) and a producer warp
# that refills ring slots released as soon as the compute warps hold the unit in registers (OKC_WSP); the MID build
# uses a 3-slot ring with smem sized to the skinny ring only (OKC_TSM) and runs every M of 9..32 (MID_MAX_M).
"""Routed experts (NVFP4 W4A16 MoE) as one persistent CUDA kernel.

Algorithm
---------
For each token, up to ``TOP_K`` of the 256 experts are active, and this rank
owns ``LOCAL_EXPERTS`` of them. The work is a gated MLP per expert:

1.  Routing (``route`` in the CUDA source): every CTA redundantly builds the
    same per-expert token lists from ``topk_ids`` -- counts, offsets, and a
    sorted ``(token, slot)`` entry list -- plus a job list. An expert with
    more than ``SKINNY_MAX_TOKENS`` tokens becomes one or more *fat* jobs
    (chunks of ``FAT_MAX_TOKENS`` tokens); the rest become *skinny* jobs.
    Fat jobs are listed first, largest first.
2.  Phase A (gate + up, ``GEMM1 + SwiGLU``): each job's tokens are
    multiplied by the expert's packed NVFP4 gate/up weights. A *skinny* unit
    is 16 rows x full K with warps splitting K and ``mma.sync``; a *fat*
    unit is 256 rows x full K streamed through shared memory in K-stages.
    The SwiGLU output lands in ``inter`` (bf16).
3.  Phase B (down, ``GEMM2``): the same jobs run again with the expert's
    down weights, reading ``inter``. The epilogue multiplies by
    ``1 + post_norm_w`` (the post-expert RMSNorm weight, kept bf16 as given)
    and writes fp32 rows to ``ybuf`` plus each route's sum of squares to
    ``ss`` (double-buffered per launch generation).
4.  Final pass: ``out[t] = sum_s topk_w[t, s] * rsqrt(ss[pos] / HIDDEN + eps)
    * ybuf[pos]``. A grid barrier between the phases and the final pass
    makes every CTA's phase-B writes visible to every CTA.

Scheduling: one persistent grid (one CTA per SM) runs both phases. Fat
units go first (round-robin over CTAs); skinny units are split by cost so
every CTA carries the same total cost, with a small run-time pool of tail
units claimed atomically (stream-K). With no fat jobs, phase A's last ring
refills already prefetch this CTA's first phase-B units (cross-phase
prefill).

Which kernel runs depends on the batch: ``kernel_fn`` picks one of four
compile-time variants of the same source (``MAIN`` / ``TINY`` / ``TINY2`` /
``MID``), selected by token count; the large-batch variant additionally
switches to an RS-wgmma implementation (``OKC_WGS``) for the main band.
Weights are only repacked (bit/byte permutations) in ``prepare`` -- never
requantized -- into the four layouts the kernel reads: packed
mma.sync order, fat order, unit-contiguous order, and natural-k / WGS
order.

Constraints the code preserves (OKC rules)
------------------------------------------
* One Python file; native CUDA only, via ``torch.utils.cpp_extension.
  load_inline``.
* CUDA-graph capturable: no host synchronisation in the timed path.
  ``kernel_fn`` allocates a fresh ``out`` every call, reads no tensor
  back to host, and launches only ``okc_run``. Host syncs exist only in
  ``prepare`` (one-time setup) and in the ``DIAG`` diagnostics, both
  outside the timed path.
* Fresh inputs each call, no caching across calls: the only
  module-level cache is ``_EXTS``, which maps a compile-time define
  tuple to its compiled extension module. It caches compiled code,
  never activations, weights, or outputs.
"""

import hashlib
import threading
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


# ---------------------------------------------------------------- model shape
# These are the task's model dimensions, not tunables. The CUDA source has
# its own copies (HD / ID) because it is compiled standalone; keep them in
# sync by hand -- there is no mechanism to share a constant across the
# Python/CUDA boundary in a load_inline submission.
HIDDEN = 4096            # d_hidden and d_expert (the MoE is square)
TOP_K = 8                # routes per token
N_EXPERTS_TOTAL = 256    # experts across all ranks
LOCAL_START = 0          # first expert owned by this rank
LOCAL_EXPERTS = 32       # experts owned by this rank (ep8 sharding)
SHARDING = "ep8"

# ------------------------------------------------------- per-call chunking
# kernel_fn runs the kernel in slices of at most this many tokens: the
# kernel's scratch (inter / ybuf / ss) is sized for this bound.
CHUNK_TOKENS = 384
EMAX = CHUNK_TOKENS * TOP_K          # max (token, route) entries per chunk
JMAX = 32 + EMAX // 64 + 8           # max jobs per chunk (upper bound)

# ------------------------------------------------------------- WGS scratch
# Stream-K fixup area: mirror of the CUDA-side WGS_FIXF / WGS_XROWS.
WGS_SLOTS = 160                      # fixup slots per phase (>= grid + 1)
WGS_FIXW = 4096                      # floats per (slot, warpgroup) fixup
WGS_FIXF = 2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16
WGS_XROWS = EMAX + 8 * (32 + EMAX // 32 + 8)

# ------------------------------------------- compile-time variant selection
# The four variants are the same CUDA source compiled with different
# -D flags -- i.e. different tile / scheduling choices, not different code.
# Flag tuples are part of the submission's tuned behaviour; do not edit
# them without re-gating on GPU. kernel_fn picks by token count M.
MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1")
# M >= MAINQ_MIN_M: the same WGS build with the dynamic item queue (-DOKC_WGSQ=1: whole 256-row units handed out by
# one atomic counter, phase A before phase B, the last quarter of phase B split into 4-stage K-shares reduced into
# ybuf). Same-process A/B on Modal H200, 12 routings: bs128 -2.3 us, bs256 -3.3 us; bs32 +0.4 (so M < 64 keeps MAIN).
MAINQ_DEFINES = MAIN_DEFINES + ("-DOKC_WGSQ=1",)
MAINQ_MIN_M = 64
# MID_MAX_M < M <= WGS32_MAX_M: the WGS build with FT_T = 32 (16 KB x slots, up to 4 n-tiles). No expert of a
# <= 32-token batch has more than 32 tokens, so nothing re-streams (policy from Madhavan113/ParadigmKernelChallenge
# 6c955ba, Apache-2.0: -0.9..-3.8 us at bs32 on judge seeds 0-2 vs the FT_T = 64 build, no seed slower).
WGS32_DEFINES = ()  # (r7: no gain on the judge, c9 bs32 126.0 vs c7 124.3 / 125.5)
WGS32_MAX_M = 32
# M <= TINY_MAX_M: skinny-only build; a job never has more than M tokens,
# so there are no fat units.
TINY_DEFINES = ("-DOKC_PG=1", "-DOKC_WSP=1", "-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_EPI4=0", "-DOKC_FAST1=2",
                "-DOKC_L2H=0", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1",
                "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2", "-DOKC_FINPF=1")
TINY_MAX_M = 4
# TINY_MAX_M < M <= TINY2_MAX_M: a second skinny-only build with a shorter
# helper-warp tail.
TINY2_DEFINES = ("-DOKC_PG=1", "-DOKC_WSP=1", "-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_CPF=0", "-DOKC_EPI4=0",
                 "-DOKC_FAST1=2", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1",
                 "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=1", "-DOKC_FINPF=1")
TINY2_MAX_M = 8
# TINY2_MAX_M < M <= MID_MAX_M: tiny-style build with experts of more than
# SKINNY_MAX_TOKENS tokens split into <= SKINNY_MAX_TOKENS-token jobs.
MID_DEFINES = ("-DOKC_PG=1", "-DOKC_WSP=1", "-DOKC_NS=3", "-DOKC_WSNR=3", "-DOKC_TSM=1", "-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_SPLIT=1", "-DOKC_CPF=0",
               "-DOKC_EPI4=0", "-DOKC_FAST1=2", "-DOKC_NACC=4", "-DOKC_UWARP=0",
               "-DOKC_WS=1", "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2",
               "-DOKC_FINPF=1")
MID_MAX_M = 32  # M 17..32 too: with OKC_PG / OKC_WSP the skinny build beats WGS there (Modal: bs24 -4.4, bs32 -2.4 us)
# M 17..63 runs on the WGS MAIN build; M >= 64 is MAIN by default below.
# The skinny ring's slot count when the caller does not pin -DOKC_NS.
MAIN_NS = 3

# The M >= 64 build used when the scale bytes rule out the PRMT decode
# (the WGS kernel needs it): the mma.sync kernel with the same shapes.
MAIN_FALLBACK_DEFINES = ("-DOKC_CPF=0", "-DOKC_CPFF=0", "-DOKC_DYNK=7",
                         "-DOKC_EARLYN=2", "-DOKC_EPI4=0", "-DOKC_FCOSTB=35",
                         "-DOKC_FCOSTBB=36", "-DOKC_FINCOL=0")

# ------------------------------------------------------------- feature flags
# Programmatic dependent launch for embedders whose graph runs this kernel
# right after other kernels (the kernel waits on griddepcontrol.wait before
# touching their outputs). Off: one launch per call gains nothing.
PDL = False
# Scale decode with PRMT + IMAD instead of the smem LUT; exact only when
# every block-scale byte of the local experts is a positive normal e4m3
# value (0x08..0x7E). prepare() checks the actual weights and keeps the
# LUT build otherwise.
PRMT_SCALES = True
# DQ7: the bit layout whose decode is 7 ALU ops + 2 IMAD.SHL per 8 weights
# (the kernel gets -DOKC_DQ7=1 via _ext).
DQ7 = True

# ---------------------------------------------------------------- diagnostics
# All off in a submission run. DIAG makes prepare() print an H200 timing
# table (untimed); DIAG_BW additionally runs the BW_SRC microbenchmarks.
DIAG = False
DIAG_VARIANTS = {}         # name -> defines, timed in diag mode
DIAG_BW = False
DIAG_BW_MODES = (5, 8, 12, 16) + tuple(range(17, 25))

# Extension-point for out-of-tree experiments: "@name" in a defines tuple
# swaps the compiled source to ALT_SRCS[name]. Empty in a submission.
ALT_SRCS = {}

# Bit layout of a 32-bit word holding 8 E2M1 codes for one MMA k-step of
# one lane: register R (0..3) is (h, j0) = (0,0) (1,0) (0,2) (1,2): rows
# g+8h, k = base + 4s + j0 (+1 for the upper bf16). Code bits (m, e0, e1, s)
# land at output bits (6, 7, 8, 15) (+16 for the upper half) after the
# per-register rotation used by dq4().
_REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]


CUDA_SRC = r'''
// ---------------------------------------------------------------- roadmap
// Compile-time knobs (the OKC_* values the host actually passes, plus
// defaults for the rest) -> Params / Smem -> small helpers (dequant,
// mma, mbarrier, L2 hints) -> route() -> skinny ring (two variants:
// dynamic-pool SKDYN / static, see below) -> fat stream (cp.async +
// mma.sync, wgmma variant) -> WS helper warp -> WGS (RS-wgmma,
// producer/consumer) -> run_phase -> moe_fused -> C++ launcher okc_run.
// v2: dead #if branches pruned for the only builds the host compiles
// (MAIN / TINY / TINY2 / MID, each with and without -DOKC_PRMTSC=1, plus
// the MAIN fallback; BW with no -D), sm_90a only; dead functions,
// defines and BW switch cases removed. Taken-path code is unchanged.
// muse_moe_w4a16 v2: one persistent kernel: routing prologue, GEMM1+SwiGLU, GEMM2+norm stats, final norm/sum.
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#define OKC_DEBUG 0
#define OKC_USE_TMA 1
#ifndef OKC_PG
#define OKC_PG 0  // skinny WS builds: two pipelined job groups + a credit warp (round 7)
#endif
#ifndef OKC_WSP
#define OKC_WSP 0  // skinny WS builds: refills by a producer warp, slots released early (round 7)
#endif
#ifndef OKC_JPF
#define OKC_JPF 0  // skinny WS builds: next job's x / h rows prefetched into smem in the last unit of a job (round 7)
#endif
#ifndef OKC_TSM
#define OKC_TSM 0  // tiny builds: dynamic smem = skinny ring (+ JPF staging) only, no fat-ring reserve (round 7)
#endif
#ifndef OKC_PGG
#define OKC_PGG 1  // OKC_PG lab: 0 = no groups (credit warp and range mapping only)
#endif
#ifndef OKC_PGSL
#define OKC_PGSL 0  // OKC_PG lab: 1 = the credit warp polls with test_wait + nanosleep
#endif
#ifndef OKC_NACC
#define OKC_NACC 2
#endif
#define OKC_RLOAD 1  // routing: all topk_ids loads issued before the smem stores
                     // OKC_FTSC2; the TINY builds measured -0.5%, so off by default)
#define OKC_F1EARLY 1  // tiny builds: FAST1 warp issues its topk loads before lane 0's barrier inits
#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)
#ifndef OKC_FINCOL
#define OKC_FINCOL 1
#endif
#define OKC_WGMIN 9
#define OKC_XPRE 1
#define FAST1_ARCH 1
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
#define OKC_FCOSTSB OKC_FCOST
#define OKC_DYN 1
#ifndef OKC_DYNK
#define OKC_DYNK 4
#endif
#define OKC_TDYN 0
#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)
#define OKC_FT_T 64
#ifndef OKC_SPLIT
#define OKC_SPLIT 0  // skinny-only build with experts of > SK_T tokens split into <= SK_T-token jobs (MID, Oct 26)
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
#define OKC_BIGM 64
#define OKC_XPF 0
#ifndef OKC_CPF
#define OKC_CPF 1
#endif
#define OKC_FATSTATIC 1
#define OKC_FCOST 40
#ifndef OKC_FCOSTB
#define OKC_FCOSTB 40
#endif
#ifndef OKC_WS
#define OKC_WS 0  // tiny build: one extra helper warp issues the ring's TMA copies and runs every skinny epilogue
#endif
#ifndef OKC_WGSQ
#define OKC_WGSQ 0  // WGS: dynamic item queue instead of static stream-K ranges (see wgs_wq / wgs_xq / wgs_cq)
#endif
#define OKC_WGSX 0  // dev: 1 = WGS without the wgmma, 2 = WGS phases skipped
#ifndef OKC_WGS
#define OKC_WGS 0  // tiny build on RS-wgmma: 4 consumer warpgroups split K of 64-row units, plus a TMA producer warp
#endif
#define SILU_DIV(a, b) __fdividef((a), (b))
#ifndef OKC_UWARP
#define OKC_UWARP 1  // warp index through a shuffle, so ptxas can keep warp-derived values in uniform registers
#endif
#if OKC_UWARP
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#else
#define WARP_IDX(t) ((t) >> 5)
#endif
#ifndef OKC_PRMTSC
#define OKC_PRMTSC 0
#endif
#ifndef OKC_FINPF
#define OKC_FINPF 0   // skinny builds: final item's topk_w / pos before the barrier, ss + ybuf loads batched (Oct 26, bf16)
#endif
#ifndef OKC_WSNR
#define OKC_WSNR 4  // partial-sum buffers between the compute warps and the helper warp
#endif
#define OKC_NOLOAD 0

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
constexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 + (OKC_PG ? 32 : 0) + (OKC_WSP ? 32 : 0) : 0);
constexpr int WS_PROD_T = NT + 32, WS_CRED_T = NT + 32 + (OKC_WSP ? 32 : 0);  // OKC_WSP producer / OKC_PG credit warps  // + helper warp (WS) | weights and x producer warps (WGS)  // launched: NT compute threads (+ helper warp | WGS producer warp + epilogue warpgroup)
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
constexpr int SK_T = OKC_SKT;   // max tokens of a skinny job (8: 1 n-tile; 16: 2 n-tiles via smem x)
constexpr int RED_W = OKC_SKT > 8 ? 8 : 4;
static_assert(!OKC_WS || OKC_SKT == 8 || OKC_SKT == 16, "OKC_WS: skinny jobs of 1 or 2 n-tiles");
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
constexpr int KS = 256;         // fat: K per x stage (4 chunks)
constexpr int XP_FT = KS + 8;   // fat x row pitch (bf16)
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
  int wsr[8];                          // WS: this CTA's unit ranges: A1, A2, B1, B2 (OKC_PG groups; A1 / B1 empty without)
  uint64_t wscr[2];                    // OKC_PG: the helper stored the last unit of range A1 / A2 (credit warp waits)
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
  int witem[4];       // WGSQ: claimed item ring (weights producer -> x producer + consumers)
  int wq[4];          // WGSQ: A items, whole B units, B units, total items
#endif
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];     // OKC_SPLIT: FAST1 per-expert entry counts (the preissue's job -> expert map)
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
  int njF, njS;
  int gen;          // the grid barrier's generation at launch start (+1 per launch): picks this launch's ss copy
  float* ssp;       // this launch's ss copy
  int uslot[8];    // unit id per skinny ring slot (-1: none; BFLAG | v: phase-B unit prefetched in phase A)
  int dync[JMAX];  // phase A: pool units this CTA processed, per job (credited to doneA at the end of phase A)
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

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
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
  // DQ7 bit layout (template DQ7 = True): 7 ALU + 2 IMAD.SHL per 8 weights. Register sources partition the word:
  // r0 bits as stored, r1 = word << 4, r2 = rotl 10, r3 = word << 6 (6 bits) | rotl 14 (the two e1 bits)
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  return;
  // bits kept by 0x81808180 never wrap, so the left rotate is a plain shift: as a multiply it runs on the FMA pipe
  // (IMAD.SHL) instead of the ALU pipe the rest of the decode saturates
  r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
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

// ---------------------------------------------------------------- epilogues (one 16-row block, tokens 2t,2t+1 of n-tile)
// r[0..1] rows g (gate / out row n0), r[2..3] rows g+8 (up / out row n1), tokens tk0 = 2t, 2t+1 relative to tile
__device__ __forceinline__ float probe_q(float v) {
  return v;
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



// ---------------------------------------------------------------- skinny path: shared-memory weight ring
// A unit = (job <= 16 tokens, 16-row block) x full K = 32 KB codes + 4 KB scales, contiguous in global memory.
// Units of the CTA's range stream through OKC_NS smem slots (TMA bulk copies on sm_90).
// All 8 warps work on the same unit, each on its own 512-K range, with x for that K range held in registers.
constexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;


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
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}

template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
  const size_t blk = (size_t)S.jE[j] * rbs + rb;
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;  // [32 KB codes | 4 KB scales]
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
}

template <bool PB>
__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  if (threadIdx.x == 0) ring_issue<PB>(p, S, v, slot, bar);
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

// skinny_ring exists twice, deliberately: the SKDYN variant claims tail units
// from a run-time atomic pool, the #else variant issues a fixed static
// range. The bodies share most of their epilogue code, but the pool-claim
// logic interleaves with the ring refill in ways a merge would risk
// changing; keep them in sync by hand.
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
  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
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
  const int egg = (tid & 31) >> 2;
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
    mbar_wait(bars + sl, par);
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_NW == 16
    // a warp covers half of an 8-warp K slice: its 4 chunks' scale bytes are 8 of the slice lane's 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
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
          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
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
#undef MULG
#undef MULG8
    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();  // slot sl fully consumed; partials visible
    if (tid == 0) {
      if (i + OKC_NS < nU) { ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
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
#else  // static skinny_ring: fixed range, no run-time pool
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
  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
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
  const int egg = (tid & 31) >> 2;
  if (PB && tid < 128) { const int rbq = v0 % rbs; nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)); }
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    float nwn0 = 0.f, nwn1 = 0.f;
    if (PB && tid < 128 && i + 1 < nU) {
      const int rbq = (v + 1) % rbs;
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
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
    mbar_wait(bars + sl, par);
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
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
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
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
#undef MULG
#undef MULG8
    if (!two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();  // slot sl fully consumed; partials visible
    if (i + OKC_NS < nU) ring_issue_all<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i + OKC_NS - nU < nB) {
      ring_issue_all<true>(p, S, v0B + (i + OKC_NS - nU), ring + sl * UNIT_BYTES, bars + sl);
      ++preB;
    }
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
    nwc0 = nwn0; nwc1 = nwn1;
  }
  seq = seq0 + nU;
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
constexpr int NSF = OKC_NSF;
template <bool PB>
__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {
  const int nub = PB ? UB_B : UB_A;
  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;
  if (threadIdx.x == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
  }
}

// ---------------------------------------------------------------- fat units: one continuous stream per CTA
// Units come from a dynamic queue; the next unit is claimed when the current one starts, so the ring keeps
// streaming across unit boundaries (the refills of the last k-stages already fetch the next unit's weights).
// ---------------------------------------------------------------- wgmma (sm90a): A from registers, B (x) from smem
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {  // K-major, 128 B swizzle, 8-row groups 1 KB apart
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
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
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<2> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<3> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<4> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<5> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<6> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<7> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<8> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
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
      // e4m3 -> bf16 without the LUT: bf16 bits (b << 4) hold value * 2^-120 (subnormal codes included), two exact
      // multiplies by 2^92 give value * 2^64 like the LUT; rows g | g+8 travel as one bf16x2
      const uint32_t K92 = 0x6D806D80u;  // bf16x2(2^92, 2^92)
      const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t sg0 = __byte_perm(p0, p0, 0x1010u), sg80 = __byte_perm(p0, p0, 0x3232u);
      const uint32_t sg1 = __byte_perm(p1, p1, 0x1010u), sg81 = __byte_perm(p1, p1, 0x3232u);
#define FMG0(r) bmul2((r), sg0)
#define FMG80(r) bmul2((r), sg80)
#define FMG1(r) bmul2((r), sg1)
#define FMG81(r) bmul2((r), sg81)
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
    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;
    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];
    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];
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
  int u = blockIdx.x;
  (void)ctr;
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
  auto is_nat = [&](int j) { return BIG && OKC_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= OKC_WGMIN; };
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
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  int f = S.fseq;  // ring position of the current unit's k-stage 0
  int xq = 0;      // x stage parity counter
  int j, ub;
  job_of(u, j, ub);
#pragma unroll
  for (int k = 0; k < NSF; ++k) fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF, is_nat(j));
  wait_A(j);
  if (OKC_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);
  while (true) {
    const int un = u + gridDim.x;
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
      if (nat) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // cp.async x writes -> wgmma reads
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
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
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
  // only the first unit, issued by the last warp so warp 0 (routing) is not held up; the ring prologue in
  // skinny_ring issues the rest after routing, so every CTA's first unit is served ahead of the second ones
  const int n = min(OKC_EARLYN, v1 - v0);
  if (threadIdx.x == NT - 32) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
    S.preissued = n > 0 ? n : 0;
  }
}

// skinny share [v0, v1) of CTA c when nF fat units go round robin first: every CTA ends at the same modeled cost
#if OKC_WS
// ---------------------------------------------------------------- warp-specialized skinny ring (tiny build)
// The NW compute warps only wait for data, compute, release the slot and hand their partial sums over; the helper
// warp (threads NT..NT+31) issues every TMA copy as soon as all compute warps released a slot and runs every unit's
// epilogue, so no CTA-wide barrier sits in the per-unit loop.
// the last WSBLK units keep their partial buffers until the compute warps' own epilogues: WSBLK > WSNR deadlocks the
// partial ring (tuner, Oct 26: every WSNR=2 / WSBLK=3 config hung)
static_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");
#define OKC_WSRF 0
// OKC_PG: CTA c's unit ranges in two groups, G1 = jobs [0, nj - 1), G2 = the last job: r = A1 [r0, r1), A2 [r2, r3),
// B1 [r4, r5), B2 [r6, r7) of the job-major unit lists (A: 512 units per job, B: 256). Without OKC_PG G1 is empty and
// A2 / B2 are the old single ranges.
__device__ __forceinline__ void pg_ranges(int nj, int c, int G, float rG, int* r) {
  const int g1 = (OKC_PG && OKC_PGG && nj >= 2) ? nj - 1 : 0;
  const int nA1 = g1 * RB_A, nA2 = (nj - g1) * RB_A, nB1 = g1 * RB_B, nB2 = (nj - g1) * RB_B;
  r[0] = muldiv_g(nA1, c, G, rG); r[1] = muldiv_g(nA1, c + 1, G, rG);
  r[2] = nA1 + muldiv_g(nA2, c, G, rG); r[3] = nA1 + muldiv_g(nA2, c + 1, G, rG);
  r[4] = muldiv_g(nB1, c, G, rG); r[5] = muldiv_g(nB1, c + 1, G, rG);
  r[6] = nB1 + muldiv_g(nB2, c, G, rG); r[7] = nB1 + muldiv_g(nB2, c + 1, G, rG);
}
// the CTA's first A range (A1, or A2 when G1 is empty): the FAST1 warp's pre-issue
__device__ __forceinline__ void pg_first(int nj, int c, int G, float rG, int& v0, int& v1) {
  const int g1 = (OKC_PG && OKC_PGG && nj >= 2) ? nj - 1 : 0;
  if (g1 > 0) { v0 = muldiv_g(g1 * RB_A, c, G, rG); v1 = muldiv_g(g1 * RB_A, c + 1, G, rG); }
  else { v0 = muldiv_g(nj * RB_A, c, G, rG); v1 = muldiv_g(nj * RB_A, c + 1, G, rG); }
}
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, unsigned char* ring);
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, int v2, int v3, unsigned char* ring, uint64_t* bars, int& seq) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU1 = v1 - v0, nU = nU1 + (v3 - v2);  // ranges [v0, v1) then [v2, v3)
  const int seq0 = seq;
  const int Nws = (S.wsr[1] - S.wsr[0]) + (S.wsr[3] - S.wsr[2]) + (S.wsr[5] - S.wsr[4]) + (S.wsr[7] - S.wsr[6]);  // CTA's units
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;  // OKC_SKT 16: this job has tokens 8-15 (second n-tile from smem)
  __nv_bfloat16* x1s = reinterpret_cast<__nv_bfloat16*>(ring + (size_t)OKC_NS * UNIT_BYTES) + warp * 8 * X1P;
  (void)x1s; (void)two;
  static_assert(!(OKC_SKT > 8 && OKC_JPF), "OKC_SKT 16 and OKC_JPF share the smem after the ring");
  int jpre = -1, jkeep = 0;  // OKC_JPF: the job whose rows sit in this warp's staging area
  uint4* jstg = reinterpret_cast<uint4*>(ring + (size_t)OKC_NS * UNIT_BYTES) + (size_t)warp * (2 * NCH * 32);
  (void)jstg;
  float lgs = 0.f;                             // the last phase-B unit's epilogue constants (warp 0)
  uint32_t lnw0 = 0u, lnw1 = 0u;                // (norm weights as raw bf16 bits)
  for (int i = 0; i < nU; ++i) {
    const int v = i < nU1 ? v0 + i : v2 + (i - nU1);
    const int j = njF + v / rbs;
    if (PB && warp < OKC_WSBLK && i == nU - 1 - warp) {
      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);
      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
    }
    if (j != curj && OKC_JPF && jpre == j) {  // staged during the previous unit: wait for this lane's copies, read them
      curj = j;
      jpre = -1;
      asm volatile("cp.async.wait_all;\n" ::: "memory");
      if (jkeep == 0) {
#pragma unroll
        for (int c = 0; c < 2 * NCH; ++c) x0[c] = jstg[c * 32 + lane];
      }
    } else if (j != curj) {
      const int pj = curj;
      curj = j;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      bool keep = false;
      if (OKC_PG && !PB && pj >= 0) {  // this lane's token row is the same in the next job: its x registers hold it
        const int g = lane >> 2;
        const int to = g < S.jC[pj] ? (S.ent[S.jS[pj] + g] >> 3) : -1, tn = g < S.jC[j] ? (S.ent[S.jS[j] + g] >> 3) : -1;
        keep = to == tn;
      }
      if (!keep) load_x_regs<PB>(p, S, j, lane, warp, x0);
#if OKC_SKT > 8
      two = S.jC[j] > 8;
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
#endif
    }
    const int q = seq0 + i;
    const int sl = q % OKC_NS;
    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#if OKC_WSP
    uint4 wv[NCH];  // this warp's codes of the unit, in registers: the slot is released before the math
#pragma unroll
    for (int c = 0; c < NCH; ++c) wv[c] = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wse + sl);
#endif
#if OKC_JPF
    if (i + 1 < nU) {  // the next unit is another job's: stage that job's rows for this lane
      const int vn = (i + 1) < nU1 ? v0 + i + 1 : v2 + (i + 1 - nU1);
      const int jn = njF + vn / rbs;
      if (jn != j) {
        int ok = 1;
        if (PB) {
          if (lane == 0) ok = ld_acquire(p.doneA + jn) >= RB_A ? 1 : 0;
          ok = __shfl_sync(0xffffffffu, ok, 0);
          __syncwarp();
        }
        if (ok) {
          const int g = lane >> 2, t = lane & 3, cn = S.jC[jn], sn = S.jS[jn];
          bool same = false;
          if (OKC_PG && !PB) {
            const int to = g < S.jC[j] ? (S.ent[S.jS[j] + g] >> 3) : -1, tn = g < cn ? (S.ent[sn + g] >> 3) : -1;
            same = to == tn;
          }
          jkeep = same ? 1 : 0;
          if (!same) {
            const bool val = g < cn;
            const __nv_bfloat16* row = val ? (PB ? p.inter + (size_t)(sn + g) * ID : p.x + (size_t)(S.ent[sn + g] >> 3) * HD) : p.x;
            const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);
#pragma unroll
            for (int c = 0; c < NCH; ++c) {
              cp_async16(jstg + (2 * c) * 32 + lane, src + c * 8, val);
              cp_async16(jstg + (2 * c + 1) * 32 + lane, src + c * 8 + 1, val);
            }
            cp_commit();
          }
          jpre = jn;
        }
      }
    }
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
#if OKC_WSP
      const uint4 w = wv[c];
#else
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#endif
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
#if OKC_SKT > 8
      if (two) {  // one decode, two n-tiles: tile 0 into acc / acc3, tile 1 into acc2 / acc4
        const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64), c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t b2[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = bmul2(r0, sg), a1 = bmul2(r1, sg8), a2 = bmul2(r2, sg), a3 = bmul2(r3, sg8);
          mma_bf16((st & 1) ? acc3 : acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16((st & 1) ? acc4 : acc2, a0, a1, a2, a3, b2[2 * st], b2[2 * st + 1]);
        }
      } else
#endif
      {
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        uint32_t r0, r1, r2, r3;
        dq4(ww[st], r0, r1, r2, r3);
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
      }
      }
    }
    float t1[4] = {0.f, 0.f, 0.f, 0.f};  // OKC_SKT 16: the second n-tile's partials
    (void)t1;
#if OKC_SKT > 8
    if (two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) { t1[k] = acc2[k] + acc4[k]; acc[k] += acc3[k]; }
    } else
#endif
    {
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
    // WSB: the compute warps keep the base loop's CTA barrier per unit (slot consumed + partials visible), thread 0
    // refills the slot and hands the partial buffer to the helper warp, which runs every epilogue off this loop
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer's previous unit
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#if OKC_SKT > 8
    if (two) *reinterpret_cast<float4*>(&S.red[bb][warp][lane][4]) = make_float4(t1[0], t1[1], t1[2], t1[3]);
#endif
#if OKC_WSP
    (void)Nws;
    if (OKC_WSBL && PB && i >= nU - OKC_WSBLK) {
      CTA_SYNC();  // the last units: every warp's partials visible to the epilogue warps below
    } else {
      __syncwarp();
      if (lane == 0) mbar_arrive1(S.wsrf + bb);  // this warp's partials are in the buffer (count NW)
    }
#else
    CTA_SYNC();
    if (tid == 0) {
      if (q + OKC_NS < Nws) ws_issue(p, S, q + OKC_NS, ring);
      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);   // WSBL: the last units stay with warps 0..K-1
    }
#endif
  }
  if (PB && warp < OKC_WSBLK && warp < nU) {  // the CTA's last units: epilogues here, not behind the helper's queue
    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
    const int v = ul < nU1 ? v0 + ul : v2 + (ul - nU1), j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
    const int gg = lane >> 2, tt = lane & 3;
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    const int n0 = rb * 16 + gg;
    const float gsc = lgs * TWO62;
    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);
    (void)ce;
#if OKC_SKT > 8
    for (int nt = 0; nt < (cnt > 8 ? 2 : 1); ++nt) {
    if (nt) {
      sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][4]);
        sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
      }
    }
#else
    { const int nt = 0;
#endif
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * tt + h;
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
  seq = seq0 + nU;
}

__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, unsigned char* ring) {
  const int sl = q % OKC_NS;
  const int nA1 = S.wsr[1] - S.wsr[0], nA = nA1 + (S.wsr[3] - S.wsr[2]), nB1 = S.wsr[5] - S.wsr[4];
  if (q < nA) ring_issue<false>(p, S, q < nA1 ? S.wsr[0] + q : S.wsr[2] + (q - nA1), ring + sl * UNIT_BYTES, S.bars + sl);
  else { const int qb = q - nA; ring_issue<true>(p, S, qb < nB1 ? S.wsr[4] + qb : S.wsr[6] + (qb - nB1), ring + sl * UNIT_BYTES, S.bars + sl); }
}

// OKC_WSP producer warp: unit q goes into slot q % NS once every compute warp has its share of unit q - NS in registers
__device__ void ws_producer(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = threadIdx.x & 31;
  WS_JOIN();  // routing tables and this CTA's ranges are ready
  const int N = (S.wsr[1] - S.wsr[0]) + (S.wsr[3] - S.wsr[2]) + (S.wsr[5] - S.wsr[4]) + (S.wsr[7] - S.wsr[6]);
  if (lane == 0) {
#pragma unroll 1
    for (int q = S.preissued; q < N; ++q) {
      if (q >= OKC_NS) mbar_wait(S.wse + q % OKC_NS, (uint32_t)(((q / OKC_NS) - 1) & 1));
      ws_issue(p, S, q, ring);
    }
  }
  __syncwarp();
  WS_JOIN();
}

// OKC_PG credit warp: after the helper stored range A1's (then A2's) last unit, fence and credit the range's units to
// their jobs' doneA counters (the helper's arrive is a CTA-scope release, this warp's wait an acquire, then the
// gpu-scope fence: the cooperative-groups grid-sync pattern)
__device__ void ws_credit(const Params& p, Smem& S) {
  const int lane = threadIdx.x & 31;
  WS_JOIN();  // routing tables and this CTA's ranges are ready
  const int njF = S.njF;
#pragma unroll 1
  for (int k = 0; k < 2; ++k) {
    const int a0 = S.wsr[2 * k], a1 = S.wsr[2 * k + 1];
    if (a1 <= a0) continue;
    if (lane == 0) {
      if (OKC_PGSL) {
        uint32_t done = 0;
        while (!done) {
          asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                       : "=r"(done) : "r"(smem_u32(S.wscr + k)), "r"(0u) : "memory");
          if (!done) __nanosleep(200);
        }
      } else {
        mbar_wait(S.wscr + k, 0u);
      }
      __threadfence();
      const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
      for (int jj = jf; jj <= jl; ++jj) {
        const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
        atomicAdd(p.doneA + jj, b - a);
      }
    }
    __syncwarp();
  }
  WS_JOIN();
}

__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = threadIdx.x & 31;
  WS_JOIN();  // routing tables and this CTA's ranges are ready
  const int nA1 = S.wsr[1] - S.wsr[0], nA = nA1 + (S.wsr[3] - S.wsr[2]);
  const int nB1 = S.wsr[5] - S.wsr[4], nBt = nB1 + (S.wsr[7] - S.wsr[6]), N = nA + nBt;
  const int a0 = S.wsr[2], a1 = S.wsr[3];  // (without OKC_PG: the only A range)
  const int njF = S.njF;
  if (!OKC_WSP && lane == 0)
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, ring);
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, nBt) : N;
  for (int q = 0; q < Nh; ++q) {
    if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {  // unit q + NS goes into unit q's slot once every compute warp released it
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      ws_issue(p, S, q + OKC_NS, ring);
    }
    const bool PB = q >= nA;
    const int v = PB ? ((q - nA) < nB1 ? S.wsr[4] + (q - nA) : S.wsr[6] + (q - nA - nB1))
                     : (q < nA1 ? S.wsr[0] + q : S.wsr[2] + (q - nA1));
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
    float4 sm1 = make_float4(0.f, 0.f, 0.f, 0.f);  // OKC_SKT 16: tokens 8-15
    (void)sm1;
#if OKC_SKT > 8
    if (S.jC[j] > 8) {
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][4]);
        sm1.x += t.x; sm1.y += t.y; sm1.z += t.z; sm1.w += t.w;
      }
    }
#endif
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
#if OKC_SKT > 8
      if (cnt > 8) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int tk = 8 + 2 * tt + h;
          if (tk < cnt) {
            const float gt = (h ? sm1.y : sm1.x) * gsc, up = (h ? sm1.w : sm1.z) * gsc;
            st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
          }
        }
      }
#endif
#if OKC_PG
      if (q == nA1 - 1 || q == nA - 1) {  // range A1 / A2 stored: the credit warp fences and credits it
        __syncwarp();
        if (lane == 0) { if (q == nA1 - 1) mbar_arrive1(S.wscr); if (q == nA - 1) mbar_arrive1(S.wscr + 1); }
      }
      if (false) {
#else
      if (q == nA - 1) {  // this CTA's phase A is done: credit its units to the jobs' counters
#endif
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
#if OKC_SKT > 8
      if (cnt > 8) {  // (warp-uniform)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int tk = 8 + 2 * tt + h;
          const float v0f = (h ? sm1.y : sm1.x) * gsc * nw0, v1f = (h ? sm1.w : sm1.z) * gsc * nw1;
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
    }
  }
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
#define OKC_WGSNX 3                             // x ring slots
constexpr int WGS_NS = 3;                       // weight ring slots (36 KB; freed as soon as the codes are in registers)
constexpr int WGS_NX = OKC_WGSNX;               // x ring slots (freed when the stage's last wgmma retired)
constexpr int WGS_NT = FT_T / 8;                // max n-tiles of a job
constexpr int WGS_PIECE = 9216;                 // one warpgroup's weights in a stage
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
#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207  // tuner combo_m798 on v182x (Oct 26: bs32 +0.45, bs128 +0.94, bs256 +0.17%)
#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174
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
#define OKC_WGSREORD 1  // WGS: phase A starts with the trailing partial unit (see wgs_split)
#define OKC_GATHB 8  // WGS: x rows gathered per batch (loads first, then stores); 0 = one row at a time
#define OKC_WGSPR 1  // WGS: the x producer warp computes the stage ranges while the consumers gather
#define OKC_WGSDFIN 2  // WGS: stream-K split units finished by a designated share (see wgs_flush): bit0 phase A, bit1 phase B
#define OKC_WGSFCI 3
#define OKC_WGSGS 2  // WGS: k16 steps per wgmma commit group (4 serializes the N=16..32 variants at 96 registers: C7512)
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {
  (void)tag;
  mbar_wait(bar, parity);
}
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
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<7> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<8> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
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
#if OKC_WGSQ
struct WItem { int pb, u, s0, s1; };  // u = (job << 5 | unit) in phase A, (job << 4 | unit) in phase B
__device__ __forceinline__ WItem wgs_item(const Smem& S, int v) {
  if (v < S.wq[0]) return WItem{0, v, 0, 16};
  v -= S.wq[0];
  if (v < S.wq[1]) return WItem{1, v, 0, 16};
  v -= S.wq[1];
  const int ch = v & 3;
  return WItem{1, S.wq[1] + (v >> 2), ch * 4, ch * 4 + 4};
}
__device__ __forceinline__ unsigned wgs_claim(int* c) {  // PTX atom: the result is not waited for until it is used
  unsigned r;
  asm volatile("atom.global.add.u32 %0, [%1], 1;\n" : "=r"(r) : "l"(c) : "memory");
  return r;
}
// weights producer (lane 0): claims items (the next claim in flight while the current item streams), publishes each
// into the item ring, streams its stages through the weight ring
__device__ void wgs_wq(const Params& p, Smem& S, unsigned char* ring) {
  const int tot = S.wq[3];
  int ws = 0, n = 0;
  uint32_t wph = 0;
  unsigned v = wgs_claim(p.ctr);
#pragma unroll 1
  for (int it = 0;; ++it) {
    const int is = it & 3;
    if (it >= 4) wgs_wait(S.bars + 16 + is, (uint32_t)((it >> 2) & 1) ^ 1u, 0);
    S.witem[is] = (int)v;
    mbar_arrive1(S.bars + 12 + is);
    if ((int)v >= tot) break;
    const unsigned vn = wgs_claim(p.ctr);
    const WItem w = wgs_item(S, (int)v);
    const int ubl = w.pb ? 4 : 5, j = w.u >> ubl, ub = w.u & ((1 << ubl) - 1);
    const unsigned char* base = (w.pb ? p.wBs : p.wAs) + ((size_t)(((S.jE[j] << ubl) + ub) * 16)) * (size_t)UNIT_BYTES;
#pragma unroll 1
    for (int st = w.s0; st < w.s1; ++st, ++n) {
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + st);
      uint64_t* bar = S.bars + BW_F + ws;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(base + (size_t)st * UNIT_BYTES), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
    v = vn;
  }
}
// x producer (lane 0): follows the item ring; phase A waits for the job's gathered x rows, phase B for each stage's
// phase-A columns (doneAs) and, before the first K-share, for every CTA's ybuf zeroing
__device__ void wgs_xq(const Params& p, Smem& S, unsigned char* ring) {
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0, lastj = -1;
  uint32_t xph = 0;
  bool zok = false;
#pragma unroll 1
  for (int it = 0;; ++it) {
    const int is = it & 3;
    wgs_wait(S.bars + 12 + is, (uint32_t)((it >> 2) & 1), 0);
    const int v = *reinterpret_cast<volatile int*>(&S.witem[is]);
    mbar_arrive1(S.bars + 16 + is);
    if (v >= S.wq[3]) break;
    const WItem w = wgs_item(S, v);
    const int j = w.u >> (w.pb ? 4 : 5);
    const int npad = ((S.jC[j] + 7) >> 3) << 3;
    const __nv_bfloat16* jb = (w.pb ? p.xB : p.xA) + (size_t)S.jrow[j] * HD;
    if (!w.pb && j != lastj) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); lastj = j; }
    if (w.pb && w.s1 - w.s0 < 16 && !zok) { while (ld_acquire(p.ctr + 6) < (int)gridDim.x) __nanosleep(32); zok = true; }
#pragma unroll 1
    for (int st = w.s0; st < w.s1; ++st, ++n) {
      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + st);
      if (w.pb) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
}
// ybuf slices of the split phase-B units are zeroed by every CTA's share at the start (counted into ctr[6])
__device__ void wgs_qzero(const Params& p, const Smem& S) {
  const int tid = threadIdx.x;
  for (int u = S.wq[1] + (int)blockIdx.x; u < S.wq[2]; u += (int)gridDim.x) {
    const int j = u >> 4, ub = u & 15, cnt = S.jC[j];
    float* base = p.ybuf + (size_t)S.jS[j] * HD + ub * 256;
    for (int i = tid; i < cnt * 64; i += NT) *reinterpret_cast<float4*>(base + (size_t)(i >> 6) * HD + (i & 63) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  CTA_SYNC();
  if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(p.ctr + 6) : "memory");
}
#endif
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
#if OKC_WGSQ
  if ((threadIdx.x & 31) == 0) wgs_wq(p, S, ring);
  return;
#endif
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
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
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
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
#if OKC_WGSQ
  if ((threadIdx.x & 31) == 0) wgs_xq(p, S, ring);
  return;
#endif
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
      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }  // every row gathered
      }
      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }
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
  }
}
#if OKC_WGSQ
// phase-B K-share epilogue: the share's partial y (times the global scale and 1 + post_norm_w, both linear) added
// into ybuf in fp32; the shares of a unit sum to its full y
__device__ __forceinline__ void wgs_epi_red(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
  const float gsc = p.gsB[e] * TWO62;
  const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int tk = tok0 + h;
    if (tk < cnt) {
      asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(p.ybuf + (size_t)(jst + tk) * HD + n0), "f"(d4[h] * w0) : "memory");
      asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(p.ybuf + (size_t)(jst + tk) * HD + n0 + 8), "f"(d4[2 + h] * w1) : "memory");
    }
  }
}
#endif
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
  constexpr int GS = OKC_WGSGS;
  uint32_t af[2][GS][4];
  int prev = -1;  // x slot the last committed group may still read
  // slot-0 descriptor and code pointer, once per segment: a stage adds its slot's offset (the address field cannot
  // carry: shared addresses >> 4 stay below 2^14) instead of rebuilding the descriptor (~8 uniform ops per stage)
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
    // codes and scales one 4-step group at a time (fewer live registers)
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
    // KPERM3: K is permuted inside the stage so that step j of every load group is scale block 4 t + j for this lane:
    // the 4 scale pairs ([j][h] bytes) come from one 8-byte load per stage and are built once per stage
    const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
      const uint2 scg = scs;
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
          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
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
#if OKC_WGSQ
  if (PB && slot == -2) {  // WGSQ: a K-share of a phase-B unit, reduced straight into ybuf (its slice was zeroed)
    const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) wgs_epi_red(p, S, j, r16, nt, d[nt]);
    return;
  }
#endif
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
#if OKC_WGSQ
__device__ __forceinline__ int wgs_take(Smem& S, int it) {  // next item from the ring (every consumer thread)
  const int is = it & 3;
  mbar_wait(S.bars + 12 + is, (uint32_t)((it >> 2) & 1));
  const int v = *reinterpret_cast<volatile int*>(&S.witem[is]);
  __syncwarp();
  if ((threadIdx.x & 31) == 0) mbar_arrive1(S.bars + 16 + is);
  return v;
}
// consumers: phase-A items (whole units) until the first phase-B item, then phase-B items (whole units, then K-shares)
__device__ __forceinline__ void wgs_cq(const Params& p, Smem& S, unsigned char* ring, int& seq) {
  WgsPend pd{0, 0, 0, 0};
  const int nA = S.wq[0], tot = S.wq[3];
  int it = 0, v;
#pragma unroll 1
  for (;; ++it) {
    v = wgs_take(S, it);
    if (v >= nA) break;
    const int ntt = (S.jC[v >> 5] + 7) >> 3;
    switch (ntt) {
      case 1: wgs_seg<false, 1>(p, S, ring, v, 0, 16, -1, seq, pd); break;
      case 2: wgs_seg<false, 2>(p, S, ring, v, 0, 16, -1, seq, pd); break;
      case 3: wgs_seg<false, 3>(p, S, ring, v, 0, 16, -1, seq, pd); break;
      case 4: wgs_seg<false, 4>(p, S, ring, v, 0, 16, -1, seq, pd); break;
      case 5: wgs_seg<false, 5>(p, S, ring, v, 0, 16, -1, seq, pd); break;
      case 6: wgs_seg<false, 6>(p, S, ring, v, 0, 16, -1, seq, pd); break;
      case 7: wgs_seg<false, 7>(p, S, ring, v, 0, 16, -1, seq, pd); break;
      default: wgs_seg<false, 8>(p, S, ring, v, 0, 16, -1, seq, pd); break;
    }
  }
  wgs_flush<false>(p, S, pd);
  DBG(2);
#pragma unroll 1
  while (v < tot) {
    const WItem w = wgs_item(S, v);
    const int ntt = (S.jC[w.u >> 4] + 7) >> 3, slot = (w.s1 - w.s0 == 16) ? -1 : -2;
    switch (ntt) {
      case 1: wgs_seg<true, 1>(p, S, ring, w.u, w.s0, w.s1, slot, seq, pd); break;
      case 2: wgs_seg<true, 2>(p, S, ring, w.u, w.s0, w.s1, slot, seq, pd); break;
      case 3: wgs_seg<true, 3>(p, S, ring, w.u, w.s0, w.s1, slot, seq, pd); break;
      case 4: wgs_seg<true, 4>(p, S, ring, w.u, w.s0, w.s1, slot, seq, pd); break;
      case 5: wgs_seg<true, 5>(p, S, ring, w.u, w.s0, w.s1, slot, seq, pd); break;
      case 6: wgs_seg<true, 6>(p, S, ring, w.u, w.s0, w.s1, slot, seq, pd); break;
      case 7: wgs_seg<true, 7>(p, S, ring, w.u, w.s0, w.s1, slot, seq, pd); break;
      default: wgs_seg<true, 8>(p, S, ring, w.u, w.s0, w.s1, slot, seq, pd); break;
    }
    v = wgs_take(S, ++it);
  }
  wgs_flush<true>(p, S, pd);
}
#endif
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
  (void)v0; (void)v1;  // (the WS ranges are S.wsr: the same split, in OKC_PG groups)
  skinny_ring_ws<PB>(p, S, S.wsr[PB ? 4 : 0], S.wsr[PB ? 5 : 1], S.wsr[PB ? 6 : 2], S.wsr[PB ? 7 : 3],
                     reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);
#else
  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);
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
#if OKC_WS
  if (tid >= NT) {
#if OKC_PG
    if (tid >= WS_CRED_T) { ws_credit(p, S); return; }
#endif
#if OKC_WSP
    if (tid >= WS_PROD_T) { ws_producer(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#endif
    ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return;
  }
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
    const float rG1 = __fdividef(1.f, (float)gridDim.x);
#if OKC_PG
    static_assert(!OKC_PG || !SKDYN, "OKC_PG: static skinny ranges only");
    int v01, v11;
    pg_first(njob, blockIdx.x, gridDim.x, rG1, v01, v11);
#else
    const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);
    const int v01 = muldiv_g(nS1, blockIdx.x, gridDim.x, rG1), v11 = muldiv_g(nS1, blockIdx.x + 1, gridDim.x, rG1);
#endif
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
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, (OKC_WSB && !OKC_WSP) ? 1 : NW); mbar_init(S.wsre + k, 1); }
#if OKC_PG
      mbar_init(S.wscr + 0, 1); mbar_init(S.wscr + 1, 1);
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
#endif
    if (ln == 0) {
#if OKC_SPLIT || !OKC_F1EARLY
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, (OKC_WSB && !OKC_WSP) ? 1 : NW); mbar_init(S.wsre + k, 1); }
#if OKC_PG
      mbar_init(S.wscr + 0, 1); mbar_init(S.wscr + 1, 1);
#endif
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
#if OKC_SPLIT
      const int v0 = v01, n = n1;
#else
      const float rG = __fdividef(1.f, (float)gridDim.x);
#if OKC_PG
      int v0, v1;
      pg_first(__popc(m), blockIdx.x, gridDim.x, rG, v0, v1);
#else
      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);  // static part (pool tail claimed at run time)
      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
#endif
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
        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;
        unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");
      }
      S.preissued = n > 0 ? n : 0;
    }
  }
#endif
  // pull every token row of x into L2 now (one 128 B line per thread-iteration); the skinny jobs read them later
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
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
#if OKC_WGS
    // full slots (TMA tx), empty slots (one arrival per consumer warp), partials ready (every consumer thread),
    // partial buffer free (the epilogue warpgroup)
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#if OKC_WGSQ
    for (int k = 0; k < 4; ++k) { mbar_init(S.bars + 12 + k, 1); mbar_init(S.bars + 16 + k, NW + 1); }  // item full / empty
#endif
#else
    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#endif
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    S.preissued = 0;
#endif
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
    // the generation can only change at this launch's grid barrier, which every CTA reaches after this point
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);  // launch generation (bumped at the barrier)
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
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
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
#if OKC_WS
  if (tid == 0) {  // this CTA's unit ranges for the helper warp (the same exact split run_phase uses: no fat jobs)
    const int G = gridDim.x, c = blockIdx.x;
    const float rG = __fdividef(1.f, (float)G);
    pg_ranges(S.njS, c, G, rG, S.wsr);  // A1 A2 B1 B2 (OKC_PG groups; A1 / B1 empty without)
  }
  WS_JOIN();
#endif
#if OKC_WGS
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
#if OKC_WGSQ
    if (tid == 0) {  // item counts: A units, whole B units, all B units (the last ~15 % split 4 ways), total items
      const int nBu = nj * 16, tail = (nBu + 3) / 4;
      S.wq[0] = nj * 32; S.wq[1] = nBu - tail; S.wq[2] = nBu; S.wq[3] = nj * 32 + (nBu - tail) + tail * 4;
    }
#endif
  }
  CTA_SYNC();
  // phase A's x into xA (this CTA's share of the rows), before the producers start: its x reads do not queue behind
  // every CTA's first weight stages
#if OKC_WGSQ
  wgs_qzero(p, S);
#endif
  wgs_gather(p, S);
  DBG(7);
  WS_JOIN();
  DBG(6);
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0;
#if OKC_WGSQ
    wgs_cq(p, S, ring, seq);
#else
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    DBG(2);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
#endif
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
    if (i0 < 2 || (OKC_WGSQ && i0 == 6)) p.ctr[i0] = 0;  // dynamic pool / item counters, WGSQ zeroing count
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
  if (OKC_JPF) xa += (size_t)okc::NW * 2 * okc::NCH * 32 * 16;  // per-warp staging of the next job's rows
  if (OKC_TSM && OKC_TINY) return base + xa;  // the tiny builds never use the fat ring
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
    (void)e0; (void)e1;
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
}


'''

BW_SRC = r'''
// H200 memory-pipeline microbenchmarks (diagnostics only).
#include <cuda_runtime.h>
#include <stdint.h>

namespace bw {






// TMA bulk (cp.async.bulk) ring: thread 0 issues 16 KB bulk copies into NS stages, full/empty mbarriers.
template <int NS>
__global__ void __launch_bounds__(256, 1) tma_kernel(const uint4* __restrict__ src, size_t n16, unsigned* out) {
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
}


template <int SB, int NS, int P, bool MIX>
__global__ void __launch_bounds__(256) tma2_kernel(const uint4* __restrict__ src, size_t n16, unsigned* out) {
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
    case 5: {
      size_t sm = 6 * 16384;
      cudaFuncSetAttribute(bw::tma_kernel<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma_kernel<6><<<(int)grid, 256, sm, st>>>(p, n16, o); break;
    }
    case 8: { constexpr int SB = 32768, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid, 256, sm, st>>>(p, n16, o); break; }
    case 12: { constexpr int SB = 16384, NS = 4; size_t sm = (size_t)SB * NS;
      cudaFuncSetAttribute(bw::tma2_kernel<SB, NS, 1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
      bw::tma2_kernel<SB, NS, 1, false><<<(int)grid * 2, 256, sm, st>>>(p, n16, o); break; }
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
  }
}

'''

CPP_SRC = r'''
#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
'''


# ------------------------------------------------------------------ extension
# Compiled extensions, keyed by their define tuple. This caches compiled
# code only -- never weights, activations, or outputs.
_EXTS = {}


def _ext(defines=None):
    """Compile (once per define tuple) and return the extension module."""
    defines = tuple(MAIN_DEFINES if defines is None else defines)
    if DQ7 and "-DOKC_DQ7=1" not in defines:
        defines = defines + ("-DOKC_DQ7=1",)
    if defines not in _EXTS:
        src = CUDA_SRC
        defs = [d for d in defines if not d.startswith("@")]
        if torch.cuda.get_device_capability()[0] < 9:
            # Small-smem dev GPUs: keep the ring at 1 slot.
            defs = [d for d in defs if not d.startswith("-DOKC_NS=") and not d.startswith("-DOKC_NSF=")]
        for d in defines:
            if d.startswith("@"):
                src = ALT_SRCS[d[1:]]
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        tag = "_".join(d.replace("=", "").replace("-D", "").replace("@", "src").lower() for d in defines) or "main"
        _EXTS[defines] = load_inline(
            name=f"okm_{hashlib.sha1(tag.encode()).hexdigest()[:24]}_sm{arch}",  # (short: CPython truncates PyInit names at 200)
            cpp_sources=CPP_SRC,
            cuda_sources=src,
            functions=["okc_run", "okc_set_pdl"],
            extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo",
                               *([] if any(d.startswith("-DOKC_NS=") for d in defs) else [f"-DOKC_NS={MAIN_NS if major >= 9 else 1}"]),
                               *([] if any(d.startswith("-DOKC_NSF=") for d in defs) else [f"-DOKC_NSF={3 if major >= 9 else 1}"]), *defs],
            verbose=False,
        )
        _EXTS[defines].okc_set_pdl(1 if PDL else 0)
    return _EXTS[defines]


# ------------------------------------------------------------- weight packing
def _scales_prmt_exact(*sfs):
    """True if every scale byte is a positive normal e4m3 value (0x08..0x7E),
    which is what makes the PRMT scale decode exact."""
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True


def _stored_pos():
    """(register, upper-half, code-bit) -> source bit of the packed word.

    The packers scatter each 4-bit code's bits into a 32-bit word at these
    positions; the kernel's dq4() rotates them back. The positions must be
    a permutation of 0..31, which the assert checks.
    """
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


def _split_nibbles(codes, rows):
    """Packed uint8 codes (2 per byte) for the given rows -> (nibbles, R).

    nibbles is [R, K]: one 4-bit E2M1 code per entry, low nibble first.
    """
    c = codes.index_select(0, rows)
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
    return nib, c.shape[0]


def _scatter_code_bits(word, code, reg, up):
    """OR one code's 4 bits into `word` at the positions for (reg, up)."""
    for b in range(4):
        word |= ((code >> b) & 1) << _POS[(reg, up, b)]
    return word


def _pack_codes(codes, rows):
    """codes uint8 [R0, K/2] (one expert), rows: LongTensor row order (R). Returns int32 words
    laid out [rb][w][c][g][t][s] (uint4 per lane per chunk)."""
    nib, R = _split_nibbles(codes, rows)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4)  # rb, h, g, w, c, t, s, j
    n = n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)  # rb, w, c, g, t, s, h, j
    word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
    for Rg, (h, j0) in enumerate(_REG_HJ):
        for up in range(2):
            code = n[..., h, j0 + up]
            word = _scatter_code_bits(word, code, Rg, up)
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
    nib, R = _split_nibbles(codes, rows)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)  # rb, h, g, w, c, s, q, t, e
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)  # rb, w, c, g, t, s, h, q, e
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            word = _scatter_code_bits(word, code, Rg, up)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _kperm_src():
    """KPERM3: stage position p -> stage column k. p = 16 s + c (k16 step s = 4 lg + j, fragment column c of lane
    t = (c >> 1) & 3, i = (c & 1) | ((c >> 3) << 1)); k = 16 (4 t + j) + 4 lg + i, so lane t's columns of step j in all
    four load groups are exactly scale block 4 t + j."""
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k


def _kperm_codes(codes):
    """codes uint8 [R, K/2] (low nibble first) -> the same codes with K permuted inside every 256-K stage."""
    R, K = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)
    nib = nib.index_select(2, _kperm_src().to(codes.device)).reshape(R, K // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _kperm_rows(rowsA):
    """Gate/up row order whose 16-row block r16, lane g holds inter column colmap(P), P = 8 r16 + g, where
    colmap(P) = 256 (P >> 8) + _kperm_src()[P & 255] is the column phase B reads at K position P (the phase-A
    epilogue then stores at its usual position)."""
    r = rowsA.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    P = torch.arange(gate.numel(), device=rowsA.device)
    cm = (P >> 8) * 256 + _kperm_src().to(rowsA.device)[P & 255]
    return torch.stack((gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1).reshape(-1)


def _wgs_copy(codes, sf, rows):
    """WGS copy (RS-wgmma tiny band, moe -DOKC_WGS=1): [256-row unit][stage (16)][warpgroup q (4)][9216 B]. Warpgroup q
    owns rows 64q..64q+63 of the unit; stage st holds k16 steps st*16 + (0..15): codes [grp (4)][warp (4)][lane (32)]
    [4 words] (word (grp, j) = k16 step st*16 + grp*4 + j, natural mma k order), then scales [grp][warp][g][j][h] (the kernel's OKC_WGSSC2 layout)."""
    wn = _pack_codes_nat(_kperm_codes(codes), rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)                                    # rb16, w8, c8, g, t, s
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)   # rb16, k16 step (w8, c8, s), lane (g, t)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)                               # ub, q, warp, st, grp, j, lane
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()                   # ub, st, q, grp, warp, lane, j
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)                    # [R, 256]: one byte per row per 16 K
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)                             # ub, q, warp, h, g, st, t, j (block 16 st + 4 t + j)
    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)  # ub, st, q, warp, g, t, j, h (KPERM3)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


def _main_defines(sfx):
    """The MAIN variant's defines for this weight set: the WGS build needs
    the PRMT scale decode, so without it fall back to the mma.sync build."""
    if not sfx and "-DOKC_WGS=1" in tuple(MAIN_DEFINES):
        return MAIN_FALLBACK_DEFINES
    return MAIN_DEFINES


def _wgs_on():
    """True if any compiled variant uses the WGS (RS-wgmma) kernel, which
    needs the extra WGS weight copies in state["w"]."""
    return any("-DOKC_WGS=1" in tuple(d) for d in (MAIN_DEFINES, TINY_DEFINES, TINY2_DEFINES, MID_DEFINES))


# ---------------------------------------------------------------------- setup
def prepare(weights):
    """Repack weights (bit/byte permutations only, never requantized) into
    the layouts the kernel reads, allocate scratch, and compile the
    variants kernel_fn may pick. Called once; not on the timed path."""
    dev = weights["w13"].device
    lo, cnt = LOCAL_START, LOCAL_EXPERTS
    I = weights["w13"].shape[1] // 2   # gate+up rows: w13 stacks [gate; up]
    H = weights["w2"].shape[1]         # down rows
    assert I == HIDDEN and H == HIDDEN
    assert weights["post_norm_w"].dtype == torch.bfloat16  # kept as given (TASK.md: BF16 weights stay BF16)
    assert weights["w13_gs"].dtype == torch.float32 and weights["w2_gs"].dtype == torch.float32  # stored as given
    # rowsA: gate rows and up rows interleaved in 8-row groups (the mma
    # row-group size); rowsB: down rows in order.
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
    # LUT: fp8 e4m3 byte -> bf16x2(value * 2^64), packed into one int32.
    lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()
           * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    lut = (lut | (lut << 16)).to(torch.int32)
    state = {
        # w: [packed gate/up codes, scales, group scales,
        #     packed down codes, scales, group scales,
        #     e4m3 LUT, post_norm_w (bf16 as given; kernel forms 1 + w in FP32),
        #     fat-order gate/up, fat-order down,
        #     unit-order gate/up, unit-order down,
        #     (+ WGS copies appended below, w[12] / w[13], when any variant uses WGS)]
        "w": [torch.cat(wA), torch.cat(sA), weights["w13_gs"][lo:lo + cnt].contiguous(),
              torch.cat(wB), torch.cat(sB), weights["w2_gs"][lo:lo + cnt].contiguous(),
              lut.contiguous(), weights["post_norm_w"].contiguous(),
              torch.cat([_fat_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_fat_order(a, b) for a, b in zip(wB, sB)]),
              torch.cat([_unit_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_unit_order(a, b) for a, b in zip(wB, sB)])],
        "lo": lo, "cnt": cnt, "scratch": _make_scratch(dev),
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
    }
    if _wgs_on():  # w[12], w[13]: the WGS copies (one more copy of the weights, laid out per 64-row unit)
        state["w"].append(torch.cat([_wgs_copy(weights["w13"][e], weights["w13_sf"][e], _kperm_rows(rowsA)) for e in range(lo, lo + cnt)]))
        state["w"].append(torch.cat([_wgs_copy(weights["w2"][e], weights["w2_sf"][e], rowsB) for e in range(lo, lo + cnt)]))
    prmt = PRMT_SCALES and _scales_prmt_exact(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    state["sfx"] = ("-DOKC_PRMTSC=1",) if prmt else ()
    mods = [tuple(_main_defines(state["sfx"])) + state["sfx"]]
    if MAINQ_DEFINES and state["sfx"]:  # the WGS builds need the PRMT scale decode
        mods.append(tuple(MAINQ_DEFINES) + state["sfx"])
    if WGS32_DEFINES and state["sfx"]:
        mods.append(tuple(WGS32_DEFINES) + state["sfx"])
    for d in (TINY_DEFINES, TINY2_DEFINES, MID_DEFINES):
        if d and (state["sfx"] or "-DOKC_WGS=1" not in tuple(d)):  # the WGS build needs the PRMT scale decode
            mods.append(tuple(d) + state["sfx"])
    # every extension in its own thread (nvcc runs in parallel; each load_inline has its own name and build dir)
    errs = []

    def _build(d):
        try:
            _ext(d)
        except Exception as ex:  # noqa: BLE001  (re-raised below, on the calling thread)
            errs.append(ex)

    torch.cuda.get_device_capability()  # (CUDA initialized on this thread before the builders query it)
    ths = [threading.Thread(target=_build, args=(d,)) for d in mods]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    if errs:
        raise errs[0]
    torch.cuda.synchronize()
    if DIAG:
        _diag(state, weights)
    return state


def _make_scratch(dev):
    """Per-call scratch, sized for CHUNK_TOKENS tokens. Layout is fixed by
    the CUDA launcher (okc_run), which indexes scratch[0]/[1]/[2] as:
    [0] int32: 8 counters + 1024 doneA slots + the second ss copy
    (ss1, EMAX floats viewed as int32 -- the launcher takes its address
    as ib + 8 + 1024);
    [1] fp32: ss (EMAX) + ybuf (EMAX x HIDDEN) + WGS stream-K fixups;
    [2] bf16: inter (EMAX x HIDDEN) + WGS xA / xB (2 x WGS_XROWS x HIDDEN).
    Zeroed here so the first call starts from a clean grid barrier state;
    the kernel re-zeroes what it needs between launches.
    """
    return [torch.zeros(8 + 1024 + EMAX, dtype=torch.int32, device=dev),
            torch.zeros(EMAX + EMAX * HIDDEN + WGS_FIXF, dtype=torch.float32, device=dev),
            torch.zeros((EMAX + 2 * WGS_XROWS) * HIDDEN, dtype=torch.bfloat16, device=dev)]


# ------------------------------------------------------------------ timed path
def kernel_fn(data, state):
    """Run one MoE layer. Fresh output every call; no host syncs; the only
    per-call work is picking the compiled variant by token count and
    launching it in CHUNK_TOKENS-token slices."""
    cfg = data["config"]
    x = data["hidden_states"].contiguous()
    M = x.shape[0]
    assert cfg["local_start"] == state["lo"] and cfg["local_count"] == state["cnt"]
    ids = data["topk_ids"].to(torch.int32).contiguous()
    if ids.data_ptr() & 15:  # the WGS routing loads topk_ids 16 B at a time (an offset view gets an aligned copy)
        ids = ids.clone()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=x.device)
    sfx = state.get("sfx", ())
    if TINY_DEFINES and M <= TINY_MAX_M:
        ext = _ext(tuple(TINY_DEFINES) + sfx)
    elif TINY2_DEFINES and M <= TINY2_MAX_M and (sfx or "-DOKC_WGS=1" not in tuple(TINY2_DEFINES)):
        ext = _ext(tuple(TINY2_DEFINES) + sfx)  # (the WGS build needs the PRMT scale decode: else MID/MAIN)
    elif MID_DEFINES and M <= MID_MAX_M:
        ext = _ext(tuple(MID_DEFINES) + sfx)
    elif WGS32_DEFINES and sfx and M <= WGS32_MAX_M:  # (a WGS build: PRMT scale decode only)
        ext = _ext(tuple(WGS32_DEFINES) + sfx)
    elif MAINQ_DEFINES and sfx and M >= MAINQ_MIN_M:
        ext = _ext(tuple(MAINQ_DEFINES) + sfx)
    else:
        ext = _ext(tuple(_main_defines(sfx)) + sfx)
    for m0 in range(0, M, CHUNK_TOKENS):
        m1 = min(M, m0 + CHUNK_TOKENS)
        ext.okc_run(state["w"], state["scratch"], x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1],
                    state["lo"], state["cnt"], state["grid"])
    return out


# ---------------------------------------------------------------------------------------------- diagnostics
# Everything below runs only when DIAG is set (prepare) or when called
# directly. It is development tooling, not part of the submission's timed
# path, and it is the only place host synchronisation appears besides
# prepare()'s one-time compile wait.
def _gen_input(bs, seed, dev):
    """Same distribution as the task's generate_input (normal dist, busiest-GPU relabel), written here."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((bs, HIDDEN), generator=gen, device=dev).to(torch.bfloat16)
    scores = torch.rand((bs, N_EXPERTS_TOTAL), generator=gen, device=dev)
    z = torch.randn((N_EXPERTS_TOTAL,), generator=gen, device=dev)
    u = torch.rand((N_EXPERTS_TOTAL,), generator=gen, device=dev).clamp(min=1e-12)
    scores = scores + 0.03 * z / (-u.log()).sqrt()
    routed = scores.topk(TOP_K, dim=-1)
    ids = routed.indices
    pairs = torch.bincount((ids // LOCAL_EXPERTS).flatten(), minlength=TOP_K)
    ids = (ids - LOCAL_EXPERTS * pairs.argmax()) % N_EXPERTS_TOTAL
    return {"hidden_states": x, "topk_ids": ids.to(torch.int32),
            "topk_weights": (routed.values / routed.values.sum(-1, keepdim=True)).float(),
            "config": {"bs": bs, "d_hidden": HIDDEN, "d_expert": HIDDEN, "n_experts": N_EXPERTS_TOTAL, "local_start": LOCAL_START,
                       "local_count": LOCAL_EXPERTS, "top_k": TOP_K, "sharding": SHARDING}}


def _time_graph(fn, reps=40):
    """Median / min CUDA-graph replay time of fn in microseconds."""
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
    names = {5: "tma 6x16KB", 8: "tma 4x32KB", 12: "tma 4x16KB 2cta/sm", 16: "tma 5x36KB",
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
    import time
    dev = weights["w13"].device
    t0 = time.time()
    if DIAG_BW:
        try:
            _diag_bw(state)
        except Exception as ex:  # diagnostics must never break the run
            print(f"[diag-bw] failed: {ex}", flush=True)
    shapes = [1, 16, 32, 8, 128, 256]
    variants = {"main": tuple(MAIN_DEFINES)}
    variants.update(DIAG_VARIANTS)
    # compile the variants concurrently (separate extension dirs; nvcc runs in subprocesses)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_ext, [d for d in variants.values() if tuple(d) not in _EXTS]))
    print(f"[diag] compiled {len(variants)} variants in {time.time() - t0:.0f}s", flush=True)
    lines = []
    for bs in shapes:
        d = _gen_input(bs, 1234 + bs, dev)
        ids = d["topk_ids"]
        touched = int(torch.unique(ids[(ids >= 0) & (ids < LOCAL_EXPERTS)]).numel())
        row = [f"bs={bs:3d} touched={touched:2d}"]
        for name, defs in variants.items():
            ext = _ext(defs)
            x = d["hidden_states"]
            idt = ids.to(torch.int32).contiguous()
            tw = d["topk_weights"].float().contiguous()
            out = torch.empty((bs, HIDDEN), dtype=torch.bfloat16, device=dev)

            def fn():
                ext.okc_run(state["w"], state["scratch"], x, idt, tw, out, LOCAL_START, LOCAL_EXPERTS, state["grid"])

            med, mn = _time_graph(fn)
            # 28.31 MB: approx. weight bytes streamed per touched expert
            # (NVFP4 codes + scales for gate/up + down), diagnostic only.
            row.append(f"{name}: {med:7.1f}us ({touched * 28.31 / med:4.2f} TB/s)")
        lines.append("  ".join(row))
        print("[diag] " + lines[-1], flush=True)
    # timeline of the main variant with debug timestamps
    for dbgname in [k for k, v in variants.items() if "-DOKC_DEBUG=1" in v]:
        ext = _ext(variants[dbgname])
        G = state["grid"]
        dbg = torch.zeros(G * 8 + G * 8 * 4, dtype=torch.int64, device=dev)
        sc = list(state["scratch"]) + [dbg]
        names = ["start", "routed", "A done", "B done", "barrier", "final"]
        for bs in shapes:
            d = _gen_input(bs, 1234 + bs, dev)
            x = d["hidden_states"]
            idt = d["topk_ids"].to(torch.int32).contiguous()
            tw = d["topk_weights"].float().contiguous()
            out = torch.empty((bs, HIDDEN), dtype=torch.bfloat16, device=dev)
            flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32, device=dev)
            for _ in range(3):
                flush.add_(1)
                dbg.zero_()
                torch.cuda.synchronize()
                ext.okc_run(state["w"], sc, x, idt, tw, out, LOCAL_START, LOCAL_EXPERTS, G)
                torch.cuda.synchronize()
            tt = dbg[:G * 8].view(G, 8).cpu().double()
            t00 = tt[:, 0][tt[:, 0] > 0].min()
            parts = []
            for k, n in enumerate(names):
                col = tt[:, k][tt[:, k] > 0]
                if col.numel():
                    parts.append(f"{n} {(col.min() - t00) / 1000:.1f}-{(col.max() - t00) / 1000:.1f}")
            print(f"[diag] timeline {dbgname} bs={bs}: " + "  ".join(parts), flush=True)
    print(f"[diag] total {time.time() - t0:.0f}s", flush=True)

# Independently implemented helper-warp rotation from research team; only MID uses this source.
ALT_SRCS["helper0"] = r'''
// ---------------------------------------------------------------- roadmap
// Compile-time knobs (the OKC_* values the host actually passes, plus
// defaults for the rest) -> Params / Smem -> small helpers (dequant,
// mma, mbarrier, L2 hints) -> route() -> skinny ring (two variants:
// dynamic-pool SKDYN / static, see below) -> fat stream (cp.async +
// mma.sync, wgmma variant) -> WS helper warp -> WGS (RS-wgmma,
// producer/consumer) -> run_phase -> moe_fused -> C++ launcher okc_run.
// v2: dead #if branches pruned for the only builds the host compiles
// (MAIN / TINY / TINY2 / MID, each with and without -DOKC_PRMTSC=1, plus
// the MAIN fallback; BW with no -D), sm_90a only; dead functions,
// defines and BW switch cases removed. Taken-path code is unchanged.
// muse_moe_w4a16 v2: one persistent kernel: routing prologue, GEMM1+SwiGLU, GEMM2+norm stats, final norm/sum.
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#define OKC_DEBUG 0
#define OKC_USE_TMA 1
#ifndef OKC_PG
#define OKC_PG 0  // skinny WS builds: two pipelined job groups + a credit warp (round 7)
#endif
#ifndef OKC_WSP
#define OKC_WSP 0  // skinny WS builds: refills by a producer warp, slots released early (round 7)
#endif
#ifndef OKC_JPF
#define OKC_JPF 0  // skinny WS builds: next job's x / h rows prefetched into smem in the last unit of a job (round 7)
#endif
#ifndef OKC_TSM
#define OKC_TSM 0  // tiny builds: dynamic smem = skinny ring (+ JPF staging) only, no fat-ring reserve (round 7)
#endif
#ifndef OKC_PGG
#define OKC_PGG 1  // OKC_PG lab: 0 = no groups (credit warp and range mapping only)
#endif
#ifndef OKC_PGSL
#define OKC_PGSL 0  // OKC_PG lab: 1 = the credit warp polls with test_wait + nanosleep
#endif
#ifndef OKC_NACC
#define OKC_NACC 2
#endif
#define OKC_RLOAD 1  // routing: all topk_ids loads issued before the smem stores
                     // OKC_FTSC2; the TINY builds measured -0.5%, so off by default)
#define OKC_F1EARLY 1  // tiny builds: FAST1 warp issues its topk loads before lane 0's barrier inits
#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)
#ifndef OKC_FINCOL
#define OKC_FINCOL 1
#endif
#define OKC_WGMIN 9
#define OKC_XPRE 1
#define FAST1_ARCH 1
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
#define OKC_FCOSTSB OKC_FCOST
#define OKC_DYN 1
#ifndef OKC_DYNK
#define OKC_DYNK 4
#endif
#define OKC_TDYN 0
#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)
#define OKC_FT_T 64
#ifndef OKC_SPLIT
#define OKC_SPLIT 0  // skinny-only build with experts of > SK_T tokens split into <= SK_T-token jobs (MID, Oct 26)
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
#define OKC_BIGM 64
#define OKC_XPF 0
#ifndef OKC_CPF
#define OKC_CPF 1
#endif
#define OKC_FATSTATIC 1
#define OKC_FCOST 40
#ifndef OKC_FCOSTB
#define OKC_FCOSTB 40
#endif
#ifndef OKC_WS
#define OKC_WS 0  // tiny build: one extra helper warp issues the ring's TMA copies and runs every skinny epilogue
#endif
#ifndef OKC_WGSQ
#define OKC_WGSQ 0  // WGS: dynamic item queue instead of static stream-K ranges (see wgs_wq / wgs_xq / wgs_cq)
#endif
#define OKC_WGSX 0  // dev: 1 = WGS without the wgmma, 2 = WGS phases skipped
#ifndef OKC_WGS
#define OKC_WGS 0  // tiny build on RS-wgmma: 4 consumer warpgroups split K of 64-row units, plus a TMA producer warp
#endif
#define SILU_DIV(a, b) __fdividef((a), (b))
#ifndef OKC_UWARP
#define OKC_UWARP 1  // warp index through a shuffle, so ptxas can keep warp-derived values in uniform registers
#endif
#if OKC_UWARP
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#else
#define WARP_IDX(t) ((t) >> 5)
#endif
#ifndef OKC_PRMTSC
#define OKC_PRMTSC 0
#endif
#ifndef OKC_FINPF
#define OKC_FINPF 0   // skinny builds: final item's topk_w / pos before the barrier, ss + ybuf loads batched (Oct 26, bf16)
#endif
#ifndef OKC_WSNR
#define OKC_WSNR 4  // partial-sum buffers between the compute warps and the helper warp
#endif
#define OKC_NOLOAD 0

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
constexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 + (OKC_PG ? 32 : 0) + (OKC_WSP ? 32 : 0) : 0);
constexpr int WS_PROD_T = NT + 32, WS_CRED_T = NT + 32 + (OKC_WSP ? 32 : 0);  // OKC_WSP producer / OKC_PG credit warps  // + helper warp (WS) | weights and x producer warps (WGS)  // launched: NT compute threads (+ helper warp | WGS producer warp + epilogue warpgroup)
#ifndef OKC_WSH0
#define OKC_WSH0 0
#endif
#if OKC_WSH0
#define TIDX ((int)((threadIdx.x + NT) % NTL))
#else
#define TIDX ((int)threadIdx.x)
#endif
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
constexpr int SK_T = OKC_SKT;   // max tokens of a skinny job (8: 1 n-tile; 16: 2 n-tiles via smem x)
constexpr int RED_W = OKC_SKT > 8 ? 8 : 4;
static_assert(!OKC_WS || OKC_SKT == 8 || OKC_SKT == 16, "OKC_WS: skinny jobs of 1 or 2 n-tiles");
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
constexpr int KS = 256;         // fat: K per x stage (4 chunks)
constexpr int XP_FT = KS + 8;   // fat x row pitch (bf16)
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
  int wsr[8];                          // WS: this CTA's unit ranges: A1, A2, B1, B2 (OKC_PG groups; A1 / B1 empty without)
  uint64_t wscr[2];                    // OKC_PG: the helper stored the last unit of range A1 / A2 (credit warp waits)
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
  int witem[4];       // WGSQ: claimed item ring (weights producer -> x producer + consumers)
  int wq[4];          // WGSQ: A items, whole B units, B units, total items
#endif
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];     // OKC_SPLIT: FAST1 per-expert entry counts (the preissue's job -> expert map)
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
  int njF, njS;
  int gen;          // the grid barrier's generation at launch start (+1 per launch): picks this launch's ss copy
  float* ssp;       // this launch's ss copy
  int uslot[8];    // unit id per skinny ring slot (-1: none; BFLAG | v: phase-B unit prefetched in phase A)
  int dync[JMAX];  // phase A: pool units this CTA processed, per job (credited to doneA at the end of phase A)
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

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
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

// Dequantize one 32-bit word (8 E2M1 codes) into the 4 bf16x2 A-fragment registers (values e2m1 * 2^-126).
// Prepacked bit layout (see _pack_codes): r0 = q & M, r1 = rotr(q,6) & M, r2 = rotr(q,10) & M,
// r3 = (rotl(q,4) & 0x81808180) | (rotr(q,4) & 0x00400040), M = 0x81C081C0.
__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_r(q, q, 6) & M;
  r2 = __funnelshift_r(q, q, 10) & M;
  // DQ7 bit layout (template DQ7 = True): 7 ALU + 2 IMAD.SHL per 8 weights. Register sources partition the word:
  // r0 bits as stored, r1 = word << 4, r2 = rotl 10, r3 = word << 6 (6 bits) | rotl 14 (the two e1 bits)
  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  return;
  // bits kept by 0x81808180 never wrap, so the left rotate is a plain shift: as a multiply it runs on the FMA pipe
  // (IMAD.SHL) instead of the ALU pipe the rest of the decode saturates
  r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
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

// ---------------------------------------------------------------- epilogues (one 16-row block, tokens 2t,2t+1 of n-tile)
// r[0..1] rows g (gate / out row n0), r[2..3] rows g+8 (up / out row n1), tokens tk0 = 2t, 2t+1 relative to tile
__device__ __forceinline__ float probe_q(float v) {
  return v;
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



// ---------------------------------------------------------------- skinny path: shared-memory weight ring
// A unit = (job <= 16 tokens, 16-row block) x full K = 32 KB codes + 4 KB scales, contiguous in global memory.
// Units of the CTA's range stream through OKC_NS smem slots (TMA bulk copies on sm_90).
// All 8 warps work on the same unit, each on its own 512-K range, with x for that K range held in registers.
constexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;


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
  asm volatile(
      "{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}\n"
      ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}

template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
  const size_t blk = (size_t)S.jE[j] * rbs + rb;
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;  // [32 KB codes | 4 KB scales]
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
}

template <bool PB>
__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  if (TIDX == 0) ring_issue<PB>(p, S, v, slot, bar);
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

// skinny_ring exists twice, deliberately: the SKDYN variant claims tail units
// from a run-time atomic pool, the #else variant issues a fixed static
// range. The bodies share most of their epilogue code, but the pool-claim
// logic interleaves with the ring refill in ways a merge would risk
// changing; keep them in sync by hand.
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
  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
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
  const int egg = (tid & 31) >> 2;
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
    mbar_wait(bars + sl, par);
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_NW == 16
    // a warp covers half of an 8-warp K slice: its 4 chunks' scale bytes are 8 of the slice lane's 16
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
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
          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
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
#undef MULG
#undef MULG8
    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();  // slot sl fully consumed; partials visible
    if (tid == 0) {
      if (i + OKC_NS < nU) { ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }
      else refill(sl);
    }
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
#else  // static skinny_ring: fixed range, no run-time pool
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
  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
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
  const int egg = (tid & 31) >> 2;
  if (PB && tid < 128) { const int rbq = v0 % rbs; nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)); }
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
    float nwn0 = 0.f, nwn1 = 0.f;
    if (PB && tid < 128 && i + 1 < nU) {
      const int rbq = (v + 1) % rbs;
      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));
    }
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
    mbar_wait(bars + sl, par);
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_PRMTSC
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);
#define MULG(r) bmul2((r), sg)
#define MULG8(r) bmul2((r), sg8)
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
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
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
#undef MULG
#undef MULG8
    if (!two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
    float* rd = &S.red[i & 1][warp][lane][0];
    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    CTA_SYNC();  // slot sl fully consumed; partials visible
    if (i + OKC_NS < nU) ring_issue_all<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);
    else if (cpf && i + OKC_NS - nU < nB) {
      ring_issue_all<true>(p, S, v0B + (i + OKC_NS - nU), ring + sl * UNIT_BYTES, bars + sl);
      ++preB;
    }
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
    nwc0 = nwn0; nwc1 = nwn1;
  }
  seq = seq0 + nU;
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
constexpr int NSF = OKC_NSF;
template <bool PB>
__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {
  const int nub = PB ? UB_B : UB_A;
  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;
  if (TIDX == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
  }
}

// ---------------------------------------------------------------- fat units: one continuous stream per CTA
// Units come from a dynamic queue; the next unit is claimed when the current one starts, so the ring keeps
// streaming across unit boundaries (the refills of the last k-stages already fetch the next unit's weights).
// ---------------------------------------------------------------- wgmma (sm90a): A from registers, B (x) from smem
__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {  // K-major, 128 B swizzle, 8-row groups 1 KB apart
  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);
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
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<2> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<3> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<4> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<5> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<6> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<7> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
  }
};
template <> struct WG<8> {
  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {
    asm volatile(
        "{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)
        : "l"(desc));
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
      // e4m3 -> bf16 without the LUT: bf16 bits (b << 4) hold value * 2^-120 (subnormal codes included), two exact
      // multiplies by 2^92 give value * 2^64 like the LUT; rows g | g+8 travel as one bf16x2
      const uint32_t K92 = 0x6D806D80u;  // bf16x2(2^92, 2^92)
      const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);
      const uint32_t sg0 = __byte_perm(p0, p0, 0x1010u), sg80 = __byte_perm(p0, p0, 0x3232u);
      const uint32_t sg1 = __byte_perm(p1, p1, 0x1010u), sg81 = __byte_perm(p1, p1, 0x3232u);
#define FMG0(r) bmul2((r), sg0)
#define FMG80(r) bmul2((r), sg80)
#define FMG1(r) bmul2((r), sg1)
#define FMG81(r) bmul2((r), sg81)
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
    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;
    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];
    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];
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
  int u = blockIdx.x;
  (void)ctr;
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
  auto is_nat = [&](int j) { return BIG && OKC_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= OKC_WGMIN; };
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
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  int f = S.fseq;  // ring position of the current unit's k-stage 0
  int xq = 0;      // x stage parity counter
  int j, ub;
  job_of(u, j, ub);
#pragma unroll
  for (int k = 0; k < NSF; ++k) fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF, is_nat(j));
  wait_A(j);
  if (OKC_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);
  while (true) {
    const int un = u + gridDim.x;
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
      if (nat) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // cp.async x writes -> wgmma reads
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
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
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
  // only the first unit, issued by the last warp so warp 0 (routing) is not held up; the ring prologue in
  // skinny_ring issues the rest after routing, so every CTA's first unit is served ahead of the second ones
  const int n = min(OKC_EARLYN, v1 - v0);
  if (TIDX == NT - 32) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
    S.preissued = n > 0 ? n : 0;
  }
}

// skinny share [v0, v1) of CTA c when nF fat units go round robin first: every CTA ends at the same modeled cost
#if OKC_WS
// ---------------------------------------------------------------- warp-specialized skinny ring (tiny build)
// The NW compute warps only wait for data, compute, release the slot and hand their partial sums over; the helper
// warp (threads NT..NT+31) issues every TMA copy as soon as all compute warps released a slot and runs every unit's
// epilogue, so no CTA-wide barrier sits in the per-unit loop.
// the last WSBLK units keep their partial buffers until the compute warps' own epilogues: WSBLK > WSNR deadlocks the
// partial ring (tuner, Oct 26: every WSNR=2 / WSBLK=3 config hung)
static_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");
#define OKC_WSRF 0
// OKC_PG: CTA c's unit ranges in two groups, G1 = jobs [0, nj - 1), G2 = the last job: r = A1 [r0, r1), A2 [r2, r3),
// B1 [r4, r5), B2 [r6, r7) of the job-major unit lists (A: 512 units per job, B: 256). Without OKC_PG G1 is empty and
// A2 / B2 are the old single ranges.
__device__ __forceinline__ void pg_ranges(int nj, int c, int G, float rG, int* r) {
  const int g1 = (OKC_PG && OKC_PGG && nj >= 2) ? nj - 1 : 0;
  const int nA1 = g1 * RB_A, nA2 = (nj - g1) * RB_A, nB1 = g1 * RB_B, nB2 = (nj - g1) * RB_B;
  r[0] = muldiv_g(nA1, c, G, rG); r[1] = muldiv_g(nA1, c + 1, G, rG);
  r[2] = nA1 + muldiv_g(nA2, c, G, rG); r[3] = nA1 + muldiv_g(nA2, c + 1, G, rG);
  r[4] = muldiv_g(nB1, c, G, rG); r[5] = muldiv_g(nB1, c + 1, G, rG);
  r[6] = nB1 + muldiv_g(nB2, c, G, rG); r[7] = nB1 + muldiv_g(nB2, c + 1, G, rG);
}
// the CTA's first A range (A1, or A2 when G1 is empty): the FAST1 warp's pre-issue
__device__ __forceinline__ void pg_first(int nj, int c, int G, float rG, int& v0, int& v1) {
  const int g1 = (OKC_PG && OKC_PGG && nj >= 2) ? nj - 1 : 0;
  if (g1 > 0) { v0 = muldiv_g(g1 * RB_A, c, G, rG); v1 = muldiv_g(g1 * RB_A, c + 1, G, rG); }
  else { v0 = muldiv_g(nj * RB_A, c, G, rG); v1 = muldiv_g(nj * RB_A, c + 1, G, rG); }
}
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, unsigned char* ring);
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, int v2, int v3, unsigned char* ring, uint64_t* bars, int& seq) {
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU1 = v1 - v0, nU = nU1 + (v3 - v2);  // ranges [v0, v1) then [v2, v3)
  const int seq0 = seq;
  const int Nws = (S.wsr[1] - S.wsr[0]) + (S.wsr[3] - S.wsr[2]) + (S.wsr[5] - S.wsr[4]) + (S.wsr[7] - S.wsr[6]);  // CTA's units
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;  // OKC_SKT 16: this job has tokens 8-15 (second n-tile from smem)
  __nv_bfloat16* x1s = reinterpret_cast<__nv_bfloat16*>(ring + (size_t)OKC_NS * UNIT_BYTES) + warp * 8 * X1P;
  (void)x1s; (void)two;
  static_assert(!(OKC_SKT > 8 && OKC_JPF), "OKC_SKT 16 and OKC_JPF share the smem after the ring");
  int jpre = -1, jkeep = 0;  // OKC_JPF: the job whose rows sit in this warp's staging area
  uint4* jstg = reinterpret_cast<uint4*>(ring + (size_t)OKC_NS * UNIT_BYTES) + (size_t)warp * (2 * NCH * 32);
  (void)jstg;
  float lgs = 0.f;                             // the last phase-B unit's epilogue constants (warp 0)
  uint32_t lnw0 = 0u, lnw1 = 0u;                // (norm weights as raw bf16 bits)
  for (int i = 0; i < nU; ++i) {
    const int v = i < nU1 ? v0 + i : v2 + (i - nU1);
    const int j = njF + v / rbs;
    if (PB && warp < OKC_WSBLK && i == nU - 1 - warp) {
      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);
      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
    }
    if (j != curj && OKC_JPF && jpre == j) {  // staged during the previous unit: wait for this lane's copies, read them
      curj = j;
      jpre = -1;
      asm volatile("cp.async.wait_all;\n" ::: "memory");
      if (jkeep == 0) {
#pragma unroll
        for (int c = 0; c < 2 * NCH; ++c) x0[c] = jstg[c * 32 + lane];
      }
    } else if (j != curj) {
      const int pj = curj;
      curj = j;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      bool keep = false;
      if (OKC_PG && !PB && pj >= 0) {  // this lane's token row is the same in the next job: its x registers hold it
        const int g = lane >> 2;
        const int to = g < S.jC[pj] ? (S.ent[S.jS[pj] + g] >> 3) : -1, tn = g < S.jC[j] ? (S.ent[S.jS[j] + g] >> 3) : -1;
        keep = to == tn;
      }
      if (!keep) load_x_regs<PB>(p, S, j, lane, warp, x0);
#if OKC_SKT > 8
      two = S.jC[j] > 8;
      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);
#endif
    }
    const int q = seq0 + i;
    const int sl = q % OKC_NS;
    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));
    const unsigned char* slot = ring + sl * UNIT_BYTES;
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#if OKC_WSP
    uint4 wv[NCH];  // this warp's codes of the unit, in registers: the slot is released before the math
#pragma unroll
    for (int c = 0; c < NCH; ++c) wv[c] = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wse + sl);
#endif
#if OKC_JPF
    if (i + 1 < nU) {  // the next unit is another job's: stage that job's rows for this lane
      const int vn = (i + 1) < nU1 ? v0 + i + 1 : v2 + (i + 1 - nU1);
      const int jn = njF + vn / rbs;
      if (jn != j) {
        int ok = 1;
        if (PB) {
          if (lane == 0) ok = ld_acquire(p.doneA + jn) >= RB_A ? 1 : 0;
          ok = __shfl_sync(0xffffffffu, ok, 0);
          __syncwarp();
        }
        if (ok) {
          const int g = lane >> 2, t = lane & 3, cn = S.jC[jn], sn = S.jS[jn];
          bool same = false;
          if (OKC_PG && !PB) {
            const int to = g < S.jC[j] ? (S.ent[S.jS[j] + g] >> 3) : -1, tn = g < cn ? (S.ent[sn + g] >> 3) : -1;
            same = to == tn;
          }
          jkeep = same ? 1 : 0;
          if (!same) {
            const bool val = g < cn;
            const __nv_bfloat16* row = val ? (PB ? p.inter + (size_t)(sn + g) * ID : p.x + (size_t)(S.ent[sn + g] >> 3) * HD) : p.x;
            const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);
#pragma unroll
            for (int c = 0; c < NCH; ++c) {
              cp_async16(jstg + (2 * c) * 32 + lane, src + c * 8, val);
              cp_async16(jstg + (2 * c + 1) * 32 + lane, src + c * 8 + 1, val);
            }
            cp_commit();
          }
          jpre = jn;
        }
      }
    }
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
#if OKC_WSP
      const uint4 w = wv[c];
#else
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#endif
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
#if OKC_SKT > 8
      if (two) {  // one decode, two n-tiles: tile 0 into acc / acc3, tile 1 into acc2 / acc4
        const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64), c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t b2[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4(ww[st], r0, r1, r2, r3);
          const uint32_t a0 = bmul2(r0, sg), a1 = bmul2(r1, sg8), a2 = bmul2(r2, sg), a3 = bmul2(r3, sg8);
          mma_bf16((st & 1) ? acc3 : acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);
          mma_bf16((st & 1) ? acc4 : acc2, a0, a1, a2, a3, b2[2 * st], b2[2 * st + 1]);
        }
      } else
#endif
      {
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        uint32_t r0, r1, r2, r3;
        dq4(ww[st], r0, r1, r2, r3);
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
      }
      }
    }
    float t1[4] = {0.f, 0.f, 0.f, 0.f};  // OKC_SKT 16: the second n-tile's partials
    (void)t1;
#if OKC_SKT > 8
    if (two) {
#pragma unroll
      for (int k = 0; k < 4; ++k) { t1[k] = acc2[k] + acc4[k]; acc[k] += acc3[k]; }
    } else
#endif
    {
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    }
    // WSB: the compute warps keep the base loop's CTA barrier per unit (slot consumed + partials visible), thread 0
    // refills the slot and hands the partial buffer to the helper warp, which runs every epilogue off this loop
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer's previous unit
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#if OKC_SKT > 8
    if (two) *reinterpret_cast<float4*>(&S.red[bb][warp][lane][4]) = make_float4(t1[0], t1[1], t1[2], t1[3]);
#endif
#if OKC_WSP
    (void)Nws;
    if (OKC_WSBL && PB && i >= nU - OKC_WSBLK) {
      CTA_SYNC();  // the last units: every warp's partials visible to the epilogue warps below
    } else {
      __syncwarp();
      if (lane == 0) mbar_arrive1(S.wsrf + bb);  // this warp's partials are in the buffer (count NW)
    }
#else
    CTA_SYNC();
    if (tid == 0) {
      if (q + OKC_NS < Nws) ws_issue(p, S, q + OKC_NS, ring);
      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);   // WSBL: the last units stay with warps 0..K-1
    }
#endif
  }
  if (PB && warp < OKC_WSBLK && warp < nU) {  // the CTA's last units: epilogues here, not behind the helper's queue
    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
    const int v = ul < nU1 ? v0 + ul : v2 + (ul - nU1), j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
    const int gg = lane >> 2, tt = lane & 3;
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    const int n0 = rb * 16 + gg;
    const float gsc = lgs * TWO62;
    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);
    (void)ce;
#if OKC_SKT > 8
    for (int nt = 0; nt < (cnt > 8 ? 2 : 1); ++nt) {
    if (nt) {
      sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][4]);
        sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
      }
    }
#else
    { const int nt = 0;
#endif
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * tt + h;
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
  seq = seq0 + nU;
}

__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, unsigned char* ring) {
  const int sl = q % OKC_NS;
  const int nA1 = S.wsr[1] - S.wsr[0], nA = nA1 + (S.wsr[3] - S.wsr[2]), nB1 = S.wsr[5] - S.wsr[4];
  if (q < nA) ring_issue<false>(p, S, q < nA1 ? S.wsr[0] + q : S.wsr[2] + (q - nA1), ring + sl * UNIT_BYTES, S.bars + sl);
  else { const int qb = q - nA; ring_issue<true>(p, S, qb < nB1 ? S.wsr[4] + qb : S.wsr[6] + (qb - nB1), ring + sl * UNIT_BYTES, S.bars + sl); }
}

// OKC_WSP producer warp: unit q goes into slot q % NS once every compute warp has its share of unit q - NS in registers
__device__ void ws_producer(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = TIDX & 31;
  WS_JOIN();  // routing tables and this CTA's ranges are ready
  const int N = (S.wsr[1] - S.wsr[0]) + (S.wsr[3] - S.wsr[2]) + (S.wsr[5] - S.wsr[4]) + (S.wsr[7] - S.wsr[6]);
  if (lane == 0) {
#pragma unroll 1
    for (int q = S.preissued; q < N; ++q) {
      if (q >= OKC_NS) mbar_wait(S.wse + q % OKC_NS, (uint32_t)(((q / OKC_NS) - 1) & 1));
      ws_issue(p, S, q, ring);
    }
  }
  __syncwarp();
  WS_JOIN();
}

// OKC_PG credit warp: after the helper stored range A1's (then A2's) last unit, fence and credit the range's units to
// their jobs' doneA counters (the helper's arrive is a CTA-scope release, this warp's wait an acquire, then the
// gpu-scope fence: the cooperative-groups grid-sync pattern)
__device__ void ws_credit(const Params& p, Smem& S) {
  const int lane = TIDX & 31;
  WS_JOIN();  // routing tables and this CTA's ranges are ready
  const int njF = S.njF;
#pragma unroll 1
  for (int k = 0; k < 2; ++k) {
    const int a0 = S.wsr[2 * k], a1 = S.wsr[2 * k + 1];
    if (a1 <= a0) continue;
    if (lane == 0) {
      if (OKC_PGSL) {
        uint32_t done = 0;
        while (!done) {
          asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                       : "=r"(done) : "r"(smem_u32(S.wscr + k)), "r"(0u) : "memory");
          if (!done) __nanosleep(200);
        }
      } else {
        mbar_wait(S.wscr + k, 0u);
      }
      __threadfence();
      const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
      for (int jj = jf; jj <= jl; ++jj) {
        const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
        atomicAdd(p.doneA + jj, b - a);
      }
    }
    __syncwarp();
  }
  WS_JOIN();
}

__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = TIDX & 31;
  WS_JOIN();  // routing tables and this CTA's ranges are ready
  const int nA1 = S.wsr[1] - S.wsr[0], nA = nA1 + (S.wsr[3] - S.wsr[2]);
  const int nB1 = S.wsr[5] - S.wsr[4], nBt = nB1 + (S.wsr[7] - S.wsr[6]), N = nA + nBt;
  const int a0 = S.wsr[2], a1 = S.wsr[3];  // (without OKC_PG: the only A range)
  const int njF = S.njF;
  if (!OKC_WSP && lane == 0)
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, ring);
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, nBt) : N;
  for (int q = 0; q < Nh; ++q) {
    if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {  // unit q + NS goes into unit q's slot once every compute warp released it
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      ws_issue(p, S, q + OKC_NS, ring);
    }
    const bool PB = q >= nA;
    const int v = PB ? ((q - nA) < nB1 ? S.wsr[4] + (q - nA) : S.wsr[6] + (q - nA - nB1))
                     : (q < nA1 ? S.wsr[0] + q : S.wsr[2] + (q - nA1));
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
    float4 sm1 = make_float4(0.f, 0.f, 0.f, 0.f);  // OKC_SKT 16: tokens 8-15
    (void)sm1;
#if OKC_SKT > 8
    if (S.jC[j] > 8) {
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][4]);
        sm1.x += t.x; sm1.y += t.y; sm1.z += t.z; sm1.w += t.w;
      }
    }
#endif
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
#if OKC_SKT > 8
      if (cnt > 8) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int tk = 8 + 2 * tt + h;
          if (tk < cnt) {
            const float gt = (h ? sm1.y : sm1.x) * gsc, up = (h ? sm1.w : sm1.z) * gsc;
            st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
          }
        }
      }
#endif
#if OKC_PG
      if (q == nA1 - 1 || q == nA - 1) {  // range A1 / A2 stored: the credit warp fences and credits it
        __syncwarp();
        if (lane == 0) { if (q == nA1 - 1) mbar_arrive1(S.wscr); if (q == nA - 1) mbar_arrive1(S.wscr + 1); }
      }
      if (false) {
#else
      if (q == nA - 1) {  // this CTA's phase A is done: credit its units to the jobs' counters
#endif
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
#if OKC_SKT > 8
      if (cnt > 8) {  // (warp-uniform)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int tk = 8 + 2 * tt + h;
          const float v0f = (h ? sm1.y : sm1.x) * gsc * nw0, v1f = (h ? sm1.w : sm1.z) * gsc * nw1;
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
    }
  }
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
#define OKC_WGSNX 3                             // x ring slots
constexpr int WGS_NS = 3;                       // weight ring slots (36 KB; freed as soon as the codes are in registers)
constexpr int WGS_NX = OKC_WGSNX;               // x ring slots (freed when the stage's last wgmma retired)
constexpr int WGS_NT = FT_T / 8;                // max n-tiles of a job
constexpr int WGS_PIECE = 9216;                 // one warpgroup's weights in a stage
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
#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207  // tuner combo_m798 on v182x (Oct 26: bs32 +0.45, bs128 +0.94, bs256 +0.17%)
#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174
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
#define OKC_WGSREORD 1  // WGS: phase A starts with the trailing partial unit (see wgs_split)
#define OKC_GATHB 8  // WGS: x rows gathered per batch (loads first, then stores); 0 = one row at a time
#define OKC_WGSPR 1  // WGS: the x producer warp computes the stage ranges while the consumers gather
#define OKC_WGSDFIN 2  // WGS: stream-K split units finished by a designated share (see wgs_flush): bit0 phase A, bit1 phase B
#define OKC_WGSFCI 3
#define OKC_WGSGS 2  // WGS: k16 steps per wgmma commit group (4 serializes the N=16..32 variants at 96 registers: C7512)
__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {
  (void)tag;
  mbar_wait(bar, parity);
}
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
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<7> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
};
template <> struct WGSMMA<8> {
  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\n"
                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
  }
  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\n"
                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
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
#if OKC_WGSQ
struct WItem { int pb, u, s0, s1; };  // u = (job << 5 | unit) in phase A, (job << 4 | unit) in phase B
__device__ __forceinline__ WItem wgs_item(const Smem& S, int v) {
  if (v < S.wq[0]) return WItem{0, v, 0, 16};
  v -= S.wq[0];
  if (v < S.wq[1]) return WItem{1, v, 0, 16};
  v -= S.wq[1];
  const int ch = v & 3;
  return WItem{1, S.wq[1] + (v >> 2), ch * 4, ch * 4 + 4};
}
__device__ __forceinline__ unsigned wgs_claim(int* c) {  // PTX atom: the result is not waited for until it is used
  unsigned r;
  asm volatile("atom.global.add.u32 %0, [%1], 1;\n" : "=r"(r) : "l"(c) : "memory");
  return r;
}
// weights producer (lane 0): claims items (the next claim in flight while the current item streams), publishes each
// into the item ring, streams its stages through the weight ring
__device__ void wgs_wq(const Params& p, Smem& S, unsigned char* ring) {
  const int tot = S.wq[3];
  int ws = 0, n = 0;
  uint32_t wph = 0;
  unsigned v = wgs_claim(p.ctr);
#pragma unroll 1
  for (int it = 0;; ++it) {
    const int is = it & 3;
    if (it >= 4) wgs_wait(S.bars + 16 + is, (uint32_t)((it >> 2) & 1) ^ 1u, 0);
    S.witem[is] = (int)v;
    mbar_arrive1(S.bars + 12 + is);
    if ((int)v >= tot) break;
    const unsigned vn = wgs_claim(p.ctr);
    const WItem w = wgs_item(S, (int)v);
    const int ubl = w.pb ? 4 : 5, j = w.u >> ubl, ub = w.u & ((1 << ubl) - 1);
    const unsigned char* base = (w.pb ? p.wBs : p.wAs) + ((size_t)(((S.jE[j] << ubl) + ub) * 16)) * (size_t)UNIT_BYTES;
#pragma unroll 1
    for (int st = w.s0; st < w.s1; ++st, ++n) {
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + st);
      uint64_t* bar = S.bars + BW_F + ws;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(base + (size_t)st * UNIT_BYTES), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
    v = vn;
  }
}
// x producer (lane 0): follows the item ring; phase A waits for the job's gathered x rows, phase B for each stage's
// phase-A columns (doneAs) and, before the first K-share, for every CTA's ybuf zeroing
__device__ void wgs_xq(const Params& p, Smem& S, unsigned char* ring) {
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0, lastj = -1;
  uint32_t xph = 0;
  bool zok = false;
#pragma unroll 1
  for (int it = 0;; ++it) {
    const int is = it & 3;
    wgs_wait(S.bars + 12 + is, (uint32_t)((it >> 2) & 1), 0);
    const int v = *reinterpret_cast<volatile int*>(&S.witem[is]);
    mbar_arrive1(S.bars + 16 + is);
    if (v >= S.wq[3]) break;
    const WItem w = wgs_item(S, v);
    const int j = w.u >> (w.pb ? 4 : 5);
    const int npad = ((S.jC[j] + 7) >> 3) << 3;
    const __nv_bfloat16* jb = (w.pb ? p.xB : p.xA) + (size_t)S.jrow[j] * HD;
    if (!w.pb && j != lastj) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); lastj = j; }
    if (w.pb && w.s1 - w.s0 < 16 && !zok) { while (ld_acquire(p.ctr + 6) < (int)gridDim.x) __nanosleep(32); zok = true; }
#pragma unroll 1
    for (int st = w.s0; st < w.s1; ++st, ++n) {
      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + st);
      if (w.pb) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
}
// ybuf slices of the split phase-B units are zeroed by every CTA's share at the start (counted into ctr[6])
__device__ void wgs_qzero(const Params& p, const Smem& S) {
  const int tid = threadIdx.x;
  for (int u = S.wq[1] + (int)blockIdx.x; u < S.wq[2]; u += (int)gridDim.x) {
    const int j = u >> 4, ub = u & 15, cnt = S.jC[j];
    float* base = p.ybuf + (size_t)S.jS[j] * HD + ub * 256;
    for (int i = tid; i < cnt * 64; i += NT) *reinterpret_cast<float4*>(base + (size_t)(i >> 6) * HD + (i & 63) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  CTA_SYNC();
  if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" ::"l"(p.ctr + 6) : "memory");
}
#endif
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((TIDX & 31) != 0) return;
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
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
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
  if ((TIDX & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((TIDX & 31) != 0) return;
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
      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }  // every row gathered
      }
      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }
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
        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16(probe_q(v)));
      }
    }
  } else {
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
  }
}
#if OKC_WGSQ
// phase-B K-share epilogue: the share's partial y (times the global scale and 1 + post_norm_w, both linear) added
// into ybuf in fp32; the shares of a unit sum to its full y
__device__ __forceinline__ void wgs_epi_red(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
  const float gsc = p.gsB[e] * TWO62;
  const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int tk = tok0 + h;
    if (tk < cnt) {
      asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(p.ybuf + (size_t)(jst + tk) * HD + n0), "f"(d4[h] * w0) : "memory");
      asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(p.ybuf + (size_t)(jst + tk) * HD + n0 + 8), "f"(d4[2 + h] * w1) : "memory");
    }
  }
}
#endif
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
  const int tid = TIDX, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c = 16u + p.zero;  // opaque 16: the scale decode's multiply stays an IMAD (FMA pipe)
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)
  // k16 steps per commit group: the whole function shares one register budget (96 at 544 threads) and ptxas
  // serializes every wgmma if any pipeline does not fit (C7512), so the wide-N variants commit 2 steps at a time
  constexpr int GS = OKC_WGSGS;
  uint32_t af[2][GS][4];
  int prev = -1;  // x slot the last committed group may still read
  // slot-0 descriptor and code pointer, once per segment: a stage adds its slot's offset (the address field cannot
  // carry: shared addresses >> 4 stay below 2^14) instead of rebuilding the descriptor (~8 uniform ops per stage)
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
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
          const int js = h * GS + jj;      // k16 step within the 4-step load group
          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;
          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);
          // scales stored [j][h] (rows g, g+8 of step j side by side): one PRMT + one IMAD build both rows' scales in
          // one bf16x2, and the multiplies broadcast its halves (HMUL2 .H0_H0 / .H1_H1): 2 instructions per k16 fewer
          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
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
#if OKC_WGSQ
  if (PB && slot == -2) {  // WGSQ: a K-share of a phase-B unit, reduced straight into ybuf (its slice was zeroed)
    const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) wgs_epi_red(p, S, j, r16, nt, d[nt]);
    return;
  }
#endif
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
#if OKC_WGSQ
__device__ __forceinline__ int wgs_take(Smem& S, int it) {  // next item from the ring (every consumer thread)
  const int is = it & 3;
  mbar_wait(S.bars + 12 + is, (uint32_t)((it >> 2) & 1));
  const int v = *reinterpret_cast<volatile int*>(&S.witem[is]);
  __syncwarp();
  if ((threadIdx.x & 31) == 0) mbar_arrive1(S.bars + 16 + is);
  return v;
}
// consumers: phase-A items (whole units) until the first phase-B item, then phase-B items (whole units, then K-shares)
__device__ __forceinline__ void wgs_cq(const Params& p, Smem& S, unsigned char* ring, int& seq) {
  WgsPend pd{0, 0, 0, 0};
  const int nA = S.wq[0], tot = S.wq[3];
  int it = 0, v;
#pragma unroll 1
  for (;; ++it) {
    v = wgs_take(S, it);
    if (v >= nA) break;
    const int ntt = (S.jC[v >> 5] + 7) >> 3;
    switch (ntt) {
      case 1: wgs_seg<false, 1>(p, S, ring, v, 0, 16, -1, seq, pd); break;
      case 2: wgs_seg<false, 2>(p, S, ring, v, 0, 16, -1, seq, pd); break;
      case 3: wgs_seg<false, 3>(p, S, ring, v, 0, 16, -1, seq, pd); break;
      case 4: wgs_seg<false, 4>(p, S, ring, v, 0, 16, -1, seq, pd); break;
      case 5: wgs_seg<false, 5>(p, S, ring, v, 0, 16, -1, seq, pd); break;
      case 6: wgs_seg<false, 6>(p, S, ring, v, 0, 16, -1, seq, pd); break;
      case 7: wgs_seg<false, 7>(p, S, ring, v, 0, 16, -1, seq, pd); break;
      default: wgs_seg<false, 8>(p, S, ring, v, 0, 16, -1, seq, pd); break;
    }
  }
  wgs_flush<false>(p, S, pd);
  DBG(2);
#pragma unroll 1
  while (v < tot) {
    const WItem w = wgs_item(S, v);
    const int ntt = (S.jC[w.u >> 4] + 7) >> 3, slot = (w.s1 - w.s0 == 16) ? -1 : -2;
    switch (ntt) {
      case 1: wgs_seg<true, 1>(p, S, ring, w.u, w.s0, w.s1, slot, seq, pd); break;
      case 2: wgs_seg<true, 2>(p, S, ring, w.u, w.s0, w.s1, slot, seq, pd); break;
      case 3: wgs_seg<true, 3>(p, S, ring, w.u, w.s0, w.s1, slot, seq, pd); break;
      case 4: wgs_seg<true, 4>(p, S, ring, w.u, w.s0, w.s1, slot, seq, pd); break;
      case 5: wgs_seg<true, 5>(p, S, ring, w.u, w.s0, w.s1, slot, seq, pd); break;
      case 6: wgs_seg<true, 6>(p, S, ring, w.u, w.s0, w.s1, slot, seq, pd); break;
      case 7: wgs_seg<true, 7>(p, S, ring, w.u, w.s0, w.s1, slot, seq, pd); break;
      default: wgs_seg<true, 8>(p, S, ring, w.u, w.s0, w.s1, slot, seq, pd); break;
    }
    v = wgs_take(S, ++it);
  }
  wgs_flush<true>(p, S, pd);
}
#endif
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
  (void)v0; (void)v1;  // (the WS ranges are S.wsr: the same split, in OKC_PG groups)
  skinny_ring_ws<PB>(p, S, S.wsr[PB ? 4 : 0], S.wsr[PB ? 5 : 1], S.wsr[PB ? 6 : 2], S.wsr[PB ? 7 : 3],
                     reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);
#else
  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,
                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);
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
  const int tid = TIDX;
  DBG(0);
  // programmatic dependent launch: everything below reads the previous kernel's outputs (routing, x) or writes
  // scratch, so wait for it here; without the launch attribute this returns at once
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if OKC_WS
  if (tid >= NT) {
#if OKC_PG
    if (tid >= WS_CRED_T) { ws_credit(p, S); return; }
#endif
#if OKC_WSP
    if (tid >= WS_PROD_T) { ws_producer(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#endif
    ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return;
  }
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
    const float rG1 = __fdividef(1.f, (float)gridDim.x);
#if OKC_PG
    static_assert(!OKC_PG || !SKDYN, "OKC_PG: static skinny ranges only");
    int v01, v11;
    pg_first(njob, blockIdx.x, gridDim.x, rG1, v01, v11);
#else
    const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);
    const int v01 = muldiv_g(nS1, blockIdx.x, gridDim.x, rG1), v11 = muldiv_g(nS1, blockIdx.x + 1, gridDim.x, rG1);
#endif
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
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, (OKC_WSB && !OKC_WSP) ? 1 : NW); mbar_init(S.wsre + k, 1); }
#if OKC_PG
      mbar_init(S.wscr + 0, 1); mbar_init(S.wscr + 1, 1);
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
#endif
    if (ln == 0) {
#if OKC_SPLIT || !OKC_F1EARLY
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, (OKC_WSB && !OKC_WSP) ? 1 : NW); mbar_init(S.wsre + k, 1); }
#if OKC_PG
      mbar_init(S.wscr + 0, 1); mbar_init(S.wscr + 1, 1);
#endif
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#endif
#if OKC_SPLIT
      const int v0 = v01, n = n1;
#else
      const float rG = __fdividef(1.f, (float)gridDim.x);
#if OKC_PG
      int v0, v1;
      pg_first(__popc(m), blockIdx.x, gridDim.x, rG, v0, v1);
#else
      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);  // static part (pool tail claimed at run time)
      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
#endif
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
        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;
        unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");
      }
      S.preissued = n > 0 ? n : 0;
    }
  }
#endif
  // pull every token row of x into L2 now (one 128 B line per thread-iteration); the skinny jobs read them later
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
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
#if OKC_WGS
    // full slots (TMA tx), empty slots (one arrival per consumer warp), partials ready (every consumer thread),
    // partial buffer free (the epilogue warpgroup)
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#if OKC_WGSQ
    for (int k = 0; k < 4; ++k) { mbar_init(S.bars + 12 + k, 1); mbar_init(S.bars + 16 + k, NW + 1); }  // item full / empty
#endif
#else
    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
#endif
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    S.preissued = 0;
#endif
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
    // the generation can only change at this launch's grid barrier, which every CTA reaches after this point
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);  // launch generation (bumped at the barrier)
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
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
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
#if OKC_WS
  if (tid == 0) {  // this CTA's unit ranges for the helper warp (the same exact split run_phase uses: no fat jobs)
    const int G = gridDim.x, c = blockIdx.x;
    const float rG = __fdividef(1.f, (float)G);
    pg_ranges(S.njS, c, G, rG, S.wsr);  // A1 A2 B1 B2 (OKC_PG groups; A1 / B1 empty without)
  }
  WS_JOIN();
#endif
#if OKC_WGS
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
#if OKC_WGSQ
    if (tid == 0) {  // item counts: A units, whole B units, all B units (the last ~15 % split 4 ways), total items
      const int nBu = nj * 16, tail = (nBu + 3) / 4;
      S.wq[0] = nj * 32; S.wq[1] = nBu - tail; S.wq[2] = nBu; S.wq[3] = nj * 32 + (nBu - tail) + tail * 4;
    }
#endif
  }
  CTA_SYNC();
  // phase A's x into xA (this CTA's share of the rows), before the producers start: its x reads do not queue behind
  // every CTA's first weight stages
#if OKC_WGSQ
  wgs_qzero(p, S);
#endif
  wgs_gather(p, S);
  DBG(7);
  WS_JOIN();
  DBG(6);
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0;
#if OKC_WGSQ
    wgs_cq(p, S, ring, seq);
#else
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    DBG(2);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
#endif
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
    if (i0 < 2 || (OKC_WGSQ && i0 == 6)) p.ctr[i0] = 0;  // dynamic pool / item counters, WGSQ zeroing count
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
  if (OKC_JPF) xa += (size_t)okc::NW * 2 * okc::NCH * 32 * 16;  // per-warp staging of the next job's rows
  if (OKC_TSM && OKC_TINY) return base + xa;  // the tiny builds never use the fat ring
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
    (void)e0; (void)e1;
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
}


'''
MID_DEFINES += ("-DOKC_WSH0=1", "@helper0")


# Per-thread primary-context bind (hunk copied verbatim from fc85fa2f): the outer kernel_fn binds the device primary
# context in the calling thread first, then runs the unchanged kernel_fn.
import ctypes as _C
import threading as _ContextThreading

_CONTEXT_TLS = _ContextThreading.local()
_CONTEXT_API = None


def _context_api():
    global _CONTEXT_API
    if _CONTEXT_API is None:
        api = _C.CDLL("libcuda.so.1")
        for name, args in (
            ("cuCtxGetCurrent", [_C.POINTER(_C.c_void_p)]),
            ("cuCtxGetDevice", [_C.POINTER(_C.c_int)]),
            ("cuDeviceGet", [_C.POINTER(_C.c_int), _C.c_int]),
            ("cuDevicePrimaryCtxRetain", [_C.POINTER(_C.c_void_p), _C.c_int]),
            ("cuCtxSetCurrent", [_C.c_void_p]),
        ):
            function = getattr(api, name)
            function.argtypes, function.restype = args, _C.c_int
        _CONTEXT_API = api
    return _CONTEXT_API


def _context_check(status, operation):
    if status:
        raise RuntimeError(f"{operation} failed with CUDA driver status {status}")


def _bind_context(x):
    index = x.device.index if x.device.index is not None else 0
    if getattr(_CONTEXT_TLS, "device", None) == index:
        return
    api = _context_api()
    context = _C.c_void_p()
    _context_check(api.cuCtxGetCurrent(_C.byref(context)), "cuCtxGetCurrent")
    current_device = _C.c_int(-1)
    if context.value:
        _context_check(api.cuCtxGetDevice(_C.byref(current_device)), "cuCtxGetDevice")
    if not context.value or current_device.value != index:
        device, primary = _C.c_int(), _C.c_void_p()
        _context_check(api.cuDeviceGet(_C.byref(device), index), "cuDeviceGet")
        _context_check(api.cuDevicePrimaryCtxRetain(_C.byref(primary), device), "cuDevicePrimaryCtxRetain")
        _context_check(api.cuCtxSetCurrent(primary), "cuCtxSetCurrent")
    _CONTEXT_TLS.device = index


_context_parent_kernel = kernel_fn


def kernel_fn(data, state):
    _bind_context(data["hidden_states"])
    return _context_parent_kernel(data, state)

# Judge-check copy of alygg77/okc-muse-spark-kernels kernels/muse_moe_w4a16.py (commit 6cae49a, Apache-2.0), unchanged.


# ======================================================================================== r10 SC6W (lossless 6-bit scales)
# (2026-11-01, Apache-2.0) Port of keell0renz/muse-open-kernel-challenge kernels/muse_moe_w4a16.py "sc6_a" (Apache-2.0,
# with its NOTICE; their harness make_sc6.py): the WGS (RS-wgmma) stages carry each block-scale byte as v = byte - 0x40
# (6 bits) when EVERY local scale byte is in 0x40..0x7F, so a warpgroup piece holds 768 B of scales instead of 1024 B
# (stage 35,840 B instead of 36,864 B in global memory; the smem slot layout is unchanged). The decode stays one IMAD
# per scale pair: (0x40 + v) * 16 + 0x5C00 == (v << 2) * 4 + 0x6000, bit-identical bf16 scales. Any byte outside the
# range (other weights) -> the plain 8-bit copy and the unpatched builds, exactly as before. The patched source is
# derived from the unchanged kernel source at import (asserted string hunks), used only by the WGS builds.
_R10_SC6 = False   # set by prepare() from the weights (all local scale bytes in 0x40..0x7F and the PRMT decode exact)

_R10_SC6W_HUNKS = [
    ("constexpr int WGS_PIECE = 9216;                 // one warpgroup's weights in a stage\n",
     "#ifndef OKC_SC6W\n#define OKC_SC6W 0   // WGS stages carry 6-bit scales (768 B instead of 1024 B per warpgroup piece)\n#endif\n"
     "constexpr int WGS_PIECE = OKC_SC6W ? 8960 : 9216;  // one warpgroup's weights in a stage (SC6W: 8 KB codes + 768 B scales)\n"
     "constexpr int WGS_STG = OKC_SC6W ? 35840 : 36864;  // bytes of a stage in global memory (the smem slot keeps UNIT_BYTES)\n"),
    ("    const unsigned char* base = (w.pb ? p.wBs : p.wAs) + ((size_t)(((S.jE[j] << ubl) + ub) * 16)) * (size_t)UNIT_BYTES;\n",
     "    const unsigned char* base = (w.pb ? p.wBs : p.wAs) + ((size_t)(((S.jE[j] << ubl) + ub) * 16)) * (size_t)WGS_STG;\n"),
    ("      asm volatile(\"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n\" ::\"r\"(smem_u32(bar)), \"r\"(UNIT_BYTES) : \"memory\");\n"
     "      asm volatile(\"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes\" L2H_SUFFIX \" [%0], [%1], %2, [%3]\" L2H_OPERAND \";\\n\"\n"
     "                   ::\"r\"(smem_u32(ring + ws * UNIT_BYTES)), \"l\"(base + (size_t)st * UNIT_BYTES), \"r\"(UNIT_BYTES), \"r\"(smem_u32(bar)) L2H_ARG : \"memory\");\n",
     "      asm volatile(\"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n\" ::\"r\"(smem_u32(bar)), \"r\"(WGS_STG) : \"memory\");\n"
     "      asm volatile(\"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes\" L2H_SUFFIX \" [%0], [%1], %2, [%3]\" L2H_OPERAND \";\\n\"\n"
     "                   ::\"r\"(smem_u32(ring + ws * UNIT_BYTES)), \"l\"(base + (size_t)st * WGS_STG), \"r\"(WGS_STG), \"r\"(smem_u32(bar)) L2H_ARG : \"memory\");\n"),
    ("      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;\n"
     "      asm volatile(\"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n\" ::\"r\"(smem_u32(bar)), \"r\"(UNIT_BYTES) : \"memory\");\n"
     "      asm volatile(\"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes\" L2H_SUFFIX \" [%0], [%1], %2, [%3]\" L2H_OPERAND \";\\n\"\n"
     "                   ::\"r\"(smem_u32(ring + ws * UNIT_BYTES)), \"l\"(src), \"r\"(UNIT_BYTES), \"r\"(smem_u32(bar)) L2H_ARG : \"memory\");\n",
     "      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_STG;\n"
     "      asm volatile(\"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n\" ::\"r\"(smem_u32(bar)), \"r\"(WGS_STG) : \"memory\");\n"
     "      asm volatile(\"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes\" L2H_SUFFIX \" [%0], [%1], %2, [%3]\" L2H_OPERAND \";\\n\"\n"
     "                   ::\"r\"(smem_u32(ring + ws * UNIT_BYTES)), \"l\"(src), \"r\"(WGS_STG), \"r\"(smem_u32(bar)) L2H_ARG : \"memory\");\n"),
    ("  const uint32_t k16c = 16u + p.zero;  // opaque 16: the scale decode's multiply stays an IMAD (FMA pipe)\n"
     "  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);\n",
     "  const uint32_t k16c = (OKC_SC6W ? 4u : 16u) + p.zero;  // opaque 16 (4 with SC6W): the scale decode's multiply stays an IMAD\n"
     "  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);\n"),
    ("    const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);\n",
     "#if OKC_SC6W\n"
     "    // SC6W: 768 B of scales per piece: plane W (uint32 per thread) | plane H (uint16 per thread); the stage's 4 scale\n"
     "    // pairs are rebuilt here once (bytes 4 v | 2-bit piece of v6 / v7) and stay in registers for the 4 load groups\n"
     "    uint32_t sgs[4];\n"
     "    {\n"
     "      const int tt = wp * 32 + lane;\n"
     "      const uint32_t W = *reinterpret_cast<const uint32_t*>(pc + 8192 + tt * 4);\n"
     "      const uint32_t H = static_cast<uint32_t>(*reinterpret_cast<const unsigned short*>(pc + 8192 + 512 + tt * 2));\n"
     "      const uint32_t X = W & 0xFCFCFCFCu, Hm = H & 0xFCFCu;\n"
     "      const uint32_t p6 = (W & 0x00030303u) * 0x04104000u;\n"
     "      const uint32_t p7 = ((H & 0x0303u) | (W & 0x03000000u)) * 0x10400004u;\n"
     "      sgs[0] = __byte_perm(X, 0u, 0x4140u) * k16c + 0x60006000u;\n"
     "      sgs[1] = __byte_perm(X, 0u, 0x4342u) * k16c + 0x60006000u;\n"
     "      sgs[2] = __byte_perm(Hm, 0u, 0x4140u) * k16c + 0x60006000u;\n"
     "      sgs[3] = __byte_perm(p6, p7, 0x0703u) * k16c + 0x60006000u;\n"
     "    }\n"
     "#else\n"
     "    const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);\n"
     "#endif\n"),
    ("      const uint2 scg = scs;\n",
     "#if !OKC_SC6W\n      const uint2 scg = scs;\n#endif\n"),
    ("          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;\n"
     "          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;\n",
     "#if OKC_SC6W\n          const uint32_t sgp = sgs[js];\n#else\n"
     "          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;\n"
     "          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;\n#endif\n"),
]


def _r10_apply(src, hunks):
    for old, new in hunks:
        if src.count(old) != 1:
            raise RuntimeError("r10 patch anchor count %d: %r" % (src.count(old), old[:80]))
        src = src.replace(old, new)
    return src


def _r10_sc6_ok(*sfs):
    """SC6W: every scale byte is in 0x40..0x7F (bits 7:6 == 01), so byte - 0x40 is a lossless 6-bit value."""
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x40) | (b > 0x7F)).any()):
            return False
    return True


def _r10_sc6_wgs(s):
    """SC6W piece scales: [..., 1024] bytes (thread t = 8 bytes s0..s7 = [j][h]) -> [..., 768]: plane W (t * 4 B: bytes
    4 v_n | piece_n, n = 0..3) then plane H (t * 2 B: bytes 4 v_(4+n) | piece_(4+n)); v6 = pieces 0..2, v7 = pieces 3..5."""
    lead = s.shape[:-1]
    v = s.reshape(*lead, 128, 8).to(torch.int32) - 0x40
    assert int(v.min()) >= 0 and int(v.max()) <= 63
    v6, v7 = v[..., 6], v[..., 7]
    piece = [(v6 >> 0) & 3, (v6 >> 2) & 3, (v6 >> 4) & 3, v7 & 3, (v7 >> 2) & 3, (v7 >> 4) & 3]
    wb = torch.stack([(v[..., n] << 2) | piece[n] for n in range(4)], -1).to(torch.uint8)
    hb = torch.stack([(v[..., 4 + n] << 2) | piece[4 + n] for n in range(2)], -1).to(torch.uint8)
    return torch.cat([wb.reshape(*lead, 512), hb.reshape(*lead, 256)], -1).contiguous()


_r10_wgs_copy_parent = _wgs_copy


def _wgs_copy(codes, sf, rows):
    """The WGS copy; with SC6W each 9216-B piece becomes 8 KB codes + 768 B 6-bit scales (35,840-B stages)."""
    out = _r10_wgs_copy_parent(codes, sf, rows)
    if not _R10_SC6:
        return out
    t = out.view(-1, 4, 9216)
    return torch.cat([t[..., :8192], _r10_sc6_wgs(t[..., 8192:])], -1).contiguous().view(-1)


# ======================================================================================== r10 MFIN (no grid barrier, WGSQ)
# (2026-11-01, Apache-2.0) Idea and protocol from keell0renz/muse-open-kernel-challenge kernels/muse_moe_w4a16.py "mf_a"
# (OKC_MFIN: per-expert completion counters instead of the grid barrier before the final pass; launch-parity flag sets
# so nothing is zeroed after a barrier), re-built here for this file's dynamic item queue (OKC_WGSQ): every phase-B
# segment (whole unit: 16 stages, K-share: 4) adds its stage count per warpgroup to its expert's counter (release, after
# a warpgroup barrier behind its epilogue stores / reduce-adds), and the final pass of a token waits (acquire) until each
# of its local experts reached 1024 per job (16 units x 4 warpgroups x 16 stages). The queue claim counter, the zeroing
# count, xready and doneAs move into a two-parity region (scratch[0] tail); a launch's parity comes from an exit counter
# that every CTA bumps once at its start (wraps at 2 G); each launch zeroes the other parity (the previous launch is
# over). Same arithmetic, same order of every sum: only the synchronization changes.
_R10_MFIN_HUNKS = [
    ("constexpr int WGS_STG = OKC_SC6W ? 35840 : 36864;  // bytes of a stage in global memory (the smem slot keeps UNIT_BYTES)\n",
     "constexpr int WGS_STG = OKC_SC6W ? 35840 : 36864;  // bytes of a stage in global memory (the smem slot keeps UNIT_BYTES)\n"
     "#ifndef OKC_MFIN\n#define OKC_MFIN 0   // r10 MFIN: per-expert phase-B counters instead of the grid barrier (WGSQ only)\n#endif\n"
     "#if OKC_MFIN && !OKC_WGSQ\n#error \"OKC_MFIN needs OKC_WGSQ\"\n#endif\n"
     "constexpr int MF_PAR = 2048, MF_CE = 0, MF_CLAIM = 32, MF_ZC = 33, MF_XR = 64, MF_DA = 256, MF_EXIT = 2 * MF_PAR, MF_INTS = 2 * MF_PAR + 8;\n"
     "static_assert(MF_XR + JMAX <= MF_DA && MF_DA + JMAX * 16 <= MF_PAR, \"MFIN flag region\");\n"
     "// this launch's parity set (volatile shared load at each use: a hoisted S.gen would stay live across the stage loops)\n"
     "__device__ __forceinline__ int* mf_base(const Params& p, const Smem& S) {\n"
     "  int v;\n  asm volatile(\"ld.volatile.shared.s32 %0, [%1];\\n\" : \"=r\"(v) : \"r\"(smem_u32(&S.gen)));\n"
     "  return p.mfl + v * MF_PAR;\n}\n"
     "#if OKC_MFIN\n#define R10_XR (mf_base(p, S) + MF_XR)\n#define R10_DA (mf_base(p, S) + MF_DA)\n"
     "#define R10_CLAIM (mf_base(p, S) + MF_CLAIM)\n#define R10_ZC (mf_base(p, S) + MF_ZC)\n"
     "#else\n#define R10_XR p.xready\n#define R10_DA p.doneAs\n#define R10_CLAIM p.ctr\n#define R10_ZC (p.ctr + 6)\n#endif\n", 1),
    ("  int* doneAs;                           // WGS: per (job, phase-B stage), phase-A warpgroup epilogues done (8 = ready)\n",
     "  int* doneAs;                           // WGS: per (job, phase-B stage), phase-A warpgroup epilogues done (8 = ready)\n"
     "  int* mfl;                              // r10 MFIN: two parity flag sets + exit counter (scratch[0] tail)\n", 1),
    ("ld_acquire(p.xready + j)", "ld_acquire(R10_XR + j)", 2),
    ("ld_acquire(p.ctr + 6)", "ld_acquire(R10_ZC)", 1),
    ("::\"l\"(p.ctr + 6) : \"memory\");", "::\"l\"(R10_ZC) : \"memory\");", 1),
    ("ld_acquire(p.doneAs + j * 16 + st)", "ld_acquire(R10_DA + j * 16 + st)", 2),
    ("::\"l\"(p.xready + jj)", "::\"l\"(R10_XR + jj)", 1),
    ("::\"l\"(p.doneAs + j * 16 + (ub >> 1))", "::\"l\"(R10_DA + j * 16 + (ub >> 1))", 2),
    ("wgs_claim(p.ctr)", "wgs_claim(R10_CLAIM)", 2),
    # phase-B completion counts (deferred like the doneA release: flushed behind the next segment's commit group FCI)
    ("  asm volatile(\"bar.sync %0, 128;\\n\" ::\"r\"(3 + wg) : \"memory\");\n  if (pd.kind == 1) {\n",
     "  asm volatile(\"bar.sync %0, 128;\\n\" ::\"r\"(3 + wg) : \"memory\");\n"
     "#if OKC_MFIN\n  if (pd.kind == 4) {  // this warpgroup's phase-B stores / reduce-adds of the segment: count its stages\n"
     "    if (wt == 0) asm volatile(\"red.release.gpu.global.add.s32 [%0], %1;\\n\" ::\"l\"(mf_base(p, S) + MF_CE + S.jE[j]), \"r\"(pd.nst) : \"memory\");\n"
     "    pd.kind = 0;\n    return;\n  }\n#endif\n  if (pd.kind == 1) {\n", 1),
    ("    for (int nt = 0; nt < NTT; ++nt) wgs_epi_red(p, S, j, r16, nt, d[nt]);\n    return;\n",
     "    for (int nt = 0; nt < NTT; ++nt) wgs_epi_red(p, S, j, r16, nt, d[nt]);\n"
     "#if OKC_MFIN\n    pd = WgsPend{4, u, -1, s1 - s0};\n#endif\n    return;\n", 1),
    ("  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred\n",
     "  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred\n"
     "#if OKC_MFIN\n  else pd = WgsPend{4, u, -1, s1 - s0};  // phase B: the expert counter, same deferral\n#endif\n", 1),
    # launch parity from the exit counter
    ("    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);  // launch generation (bumped at the barrier)\n",
     "#if OKC_MFIN\n    // launch parity: every CTA bumps the exit counter once at its start (wraps at 2 G): >= G exactly in odd launches\n"
     "    const int gen = atomicInc(reinterpret_cast<unsigned*>(p.mfl + MF_EXIT), 2u * gridDim.x - 1u) >= gridDim.x ? 1 : 0;\n"
     "#else\n"
     "    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);  // launch generation (bumped at the barrier)\n"
     "#endif\n", 1),
    ("  {  // the previous launch's ss copy and barrier counter are the next launch's: zero them now (this CTA's share)\n",
     "#if OKC_MFIN\n  {  // the other parity's counters and flags belong to the next launch (the previous launch is over): zero them\n"
     "    int* o = p.mfl + (1 - S.gen) * MF_PAR;\n"
     "    for (int i = blockIdx.x * NT + tid; i < MF_PAR; i += gridDim.x * NT) o[i] = 0;\n  }\n  if (false)\n#endif\n"
     "  {  // the previous launch's ss copy and barrier counter are the next launch's: zero them now (this CTA's share)\n", 1),
    ("  CTA_SYNC();\n  if (tid == 0) {\n    int* bc = p.ctr + 4 + (S.gen & 1);\n",
     "#if OKC_MFIN\n  CTA_SYNC();  // (no grid barrier: this CTA's ring is reused by the final pass below)\n#else\n"
     "  CTA_SYNC();\n  if (tid == 0) {\n    int* bc = p.ctr + 4 + (S.gen & 1);\n", 1),
    ("  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]\n",
     "#endif  // !OKC_MFIN\n  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]\n", 1),
    ("    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {\n      int qv[8];\n",
     "    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {\n"
     "#if OKC_MFIN\n      if (tid < 8 && S.pos[tk * 8 + tid] >= 0) {  // the token's local experts: every job's phase B counted\n"
     "        const int e = S.eid[tk * 8 + tid], tot = S.cnt[e];\n"
     "        const int target = 1024 * (tot > SK_T ? (tot + FT_T - 1) / FT_T : 1);\n"
     "        int* cp = mf_base(p, S) + MF_CE + e;\n"
     "        while (ld_acquire(cp) < target) __nanosleep(20);\n      }\n      CTA_SYNC();\n#endif\n"
     "      int qv[8];\n", 1),
    ("  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);\n",
     "  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);\n"
     "#if OKC_MFIN\n  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX + okc::MF_INTS, \"MFIN needs its flag region in scratch[0]\");\n"
     "  p.mfl = ib + 8 + 1024 + okc::EMAX;\n#else\n  p.mfl = nullptr;\n#endif\n", 1),
]
R10_MF_INTS = 2 * 2048 + 8


def _r10_apply_n(src, hunks):
    for old, new, n in hunks:
        if src.count(old) != n:
            raise RuntimeError("r10 patch anchor count %d (want %d): %r" % (src.count(old), n, old[:80]))
        src = src.replace(old, new)
    return src

R10_SC6W = True    # SC6W on the WGS builds when the weights qualify (False: c14's plain scales)
R10_MFIN = True   # MFIN on the WGSQ build (M >= 64)
ALT_SRCS["r10w"] = _r10_apply_n(_r10_apply(CUDA_SRC, _R10_SC6W_HUNKS), _R10_MFIN_HUNKS)
_r10_ext_parent = _ext


def _ext(defines=None):
    """The WGS builds (MAIN / MAINQ) compile the r10 source (SC6W when the weights qualify, MFIN on MAINQ)."""
    defines = tuple(MAIN_DEFINES if defines is None else defines)
    if "-DOKC_WGS=1" in defines and not any(d.startswith("@") for d in defines):
        add = (("-DOKC_SC6W=1",) if _R10_SC6 else ()) + (("-DOKC_MFIN=1",) if R10_MFIN and "-DOKC_WGSQ=1" in defines else ())
        if add:
            defines = defines + add + ("@r10w",)
    return _r10_ext_parent(defines)


_r10_make_scratch_parent = _make_scratch


def _make_scratch(dev):
    s = _r10_make_scratch_parent(dev)
    s[0] = torch.zeros(s[0].numel() + R10_MF_INTS, dtype=torch.int32, device=dev)  # + the MFIN flag region
    return s


_r10_prepare_parent = prepare


def prepare(weights):
    global _R10_SC6
    lo, cnt = LOCAL_START, LOCAL_EXPERTS
    sfs = (weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    _R10_SC6 = bool(R10_SC6W and PRMT_SCALES and _scales_prmt_exact(*sfs) and _r10_sc6_ok(*sfs))
    st = _r10_prepare_parent(weights)
    st["r10_sc6"] = _R10_SC6
    return st


# ======================================================================================== r11 moe (per-M pins)
# (2026-11-01, Apache-2.0) Pinned per-M launch choices from same-process sweeps on H200 (lane moe, round 11; every variant
# its own binary, A/A twins, cold L2): no arithmetic changes, only which build runs and with how many CTAs.
# - TINY (M <= 4): the warp-role rotation the MID build already uses (helper0 source, -DOKC_WSH0: the helper / producer /
#   credit warps are the first physical warps) and R11_TINY_GRID_DROP fewer CTAs than SMs (every touched expert's units
#   still split into the same per-CTA maximum at 128..131 CTAs; 126 and below adds a unit per CTA).
# - TINY2 (5 <= M <= 8): R11_TINY2_GRID_DROP fewer CTAs (0: unchanged).
# - M == 32 (R11_Q32): the WGS dynamic-queue build (SC6W + MFIN) instead of MID (median over routings -0.7..-1.0 us).
R11_TINY_H0 = True
R11_TINY_GRID_DROP = 2
R11_TINY2_GRID_DROP = 0  # (judge probe: 130 CTAs neutral at bs8, -0.05 us; kept at the SM count)
R11_Q32 = True
if R11_TINY_H0 and "@helper0" not in TINY_DEFINES:
    TINY_DEFINES = tuple(TINY_DEFINES) + ("-DOKC_WSH0=1", "@helper0")
if R11_Q32:
    MID_MAX_M = 31
    MAINQ_MIN_M = 32


# - WGS builds (MAINQ at M >= 32): the deferred-epilogue flush point OKC_WGSFCI 3 -> 4 (an unguarded #define in the
#   source, so it is changed in the r10 WGS source text; Modal: bs32 -0.5..-1.0, bs128 -0.3, bs256 -0.5..+0.1 us).
R11_FCI4 = True
_R11_FCI_A = "#define OKC_WGSFCI 3\n"
ALT_SRCS["r10w_fci3"] = ALT_SRCS["r10w"]
if R11_FCI4:
    if ALT_SRCS["r10w"].count(_R11_FCI_A) != 1:
        raise RuntimeError("r11 FCI anchor")
    ALT_SRCS["r10w"] = ALT_SRCS["r10w"].replace(_R11_FCI_A, "#define OKC_WGSFCI 4  // r11: flush the previous segment's deferred work behind commit group 4\n")


# - M == 32 (R11_JEH32, optional): the WGS job list in expert-load order (heavy experts first, an expert's 64-token
#   sibling jobs stay adjacent; a 32-lane shuffle scan in the routing warp) -- a separate build used only at M == 32.
R11_JEH32 = False
_R11_JEH3_A = "    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }\n    __syncwarp();\n"
_R11_JEH3_B = _R11_JEH3_A + r'''#if OKC_WGS && OKC_JEH3
    {  // r11 JEH3: experts ordered by token count (descending; ties by expert index), each expert's jobs follow in order
      const int myn = nfj + nsj;
      int base = 0;
#pragma unroll
      for (int k = 0; k < 32; ++k) {
        const int tk = __shfl_sync(0xffffffffu, tot, k), nk = __shfl_sync(0xffffffffu, myn, k);
        base += (tk > tot || (tk == tot && k < lane)) ? nk : 0;
      }
      __syncwarp();
      for (int q = 0; q < nfj; ++q) { S.jE[base + q] = lane; S.jS[base + q] = off + q * FT_T; S.jC[base + q] = min(FT_T, tot - q * FT_T); }
      if (nsj) { S.jE[base] = lane; S.jS[base] = off; S.jC[base] = tot; }
      __syncwarp();
    }
#endif
'''
if ALT_SRCS["r10w"].count(_R11_JEH3_A) != 1:
    raise RuntimeError("r11 JEH3 anchor")
ALT_SRCS["r11jeh3"] = ALT_SRCS["r10w"].replace(_R11_JEH3_A, _R11_JEH3_B)


def _r11_q32_defines(sfx):
    """the M == 32 build (JEH3 on the r10 WGS source: SC6W when the weights qualify, MFIN)"""
    return tuple(MAINQ_DEFINES) + tuple(sfx) + (("-DOKC_SC6W=1",) if _R10_SC6 else ()) + ("-DOKC_MFIN=1", "-DOKC_JEH3=1", "@r11jeh3")


def _r11_grid(state, drop):
    G = state["grid"]
    return G - drop if G - drop >= 128 else G


def _r11_kernel_fn(data, state):
    """kernel_fn of the base with a per-path CTA count (same build choice order, same launches)."""
    cfg = data["config"]
    x = data["hidden_states"].contiguous()
    M = x.shape[0]
    assert cfg["local_start"] == state["lo"] and cfg["local_count"] == state["cnt"]
    ids = data["topk_ids"].to(torch.int32).contiguous()
    if ids.data_ptr() & 15:  # the WGS routing loads topk_ids 16 B at a time (an offset view gets an aligned copy)
        ids = ids.clone()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=x.device)
    sfx = state.get("sfx", ())
    G = state["grid"]
    if TINY_DEFINES and M <= TINY_MAX_M:
        ext = _ext(tuple(TINY_DEFINES) + sfx)
        G = _r11_grid(state, R11_TINY_GRID_DROP)
    elif TINY2_DEFINES and M <= TINY2_MAX_M and (sfx or "-DOKC_WGS=1" not in tuple(TINY2_DEFINES)):
        ext = _ext(tuple(TINY2_DEFINES) + sfx)
        G = _r11_grid(state, R11_TINY2_GRID_DROP)
    elif MID_DEFINES and M <= MID_MAX_M:
        ext = _ext(tuple(MID_DEFINES) + sfx)
    elif WGS32_DEFINES and sfx and M <= WGS32_MAX_M:
        ext = _ext(tuple(WGS32_DEFINES) + sfx)
    elif R11_JEH32 and MAINQ_DEFINES and sfx and M == 32:
        ext = _ext(_r11_q32_defines(sfx))
    elif MAINQ_DEFINES and sfx and M >= MAINQ_MIN_M:
        ext = _ext(tuple(MAINQ_DEFINES) + sfx)
    else:
        ext = _ext(tuple(_main_defines(sfx)) + sfx)
    for m0 in range(0, M, CHUNK_TOKENS):
        m1 = min(M, m0 + CHUNK_TOKENS)
        ext.okc_run(state["w"], state["scratch"], x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1],
                    state["lo"], state["cnt"], G)
    return out


def kernel_fn(data, state):
    _bind_context(data["hidden_states"])
    return _r11_kernel_fn(data, state)


_r11_prepare_parent = prepare


def prepare(weights):
    """the r10 prepare (decides SC6W, builds every variant in parallel), with the r11 M == 32 build compiled beside it"""
    th, errs = None, []
    if R11_JEH32 and R11_Q32 and MAINQ_DEFINES:
        global _R10_SC6
        lo, cnt = LOCAL_START, LOCAL_EXPERTS
        sfs = (weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
        prmt = PRMT_SCALES and _scales_prmt_exact(*sfs)
        if prmt:
            _R10_SC6 = bool(R10_SC6W and _r10_sc6_ok(*sfs))
            torch.cuda.get_device_capability()

            def _b():
                try:
                    _ext(_r11_q32_defines(("-DOKC_PRMTSC=1",)))
                except Exception as ex:  # noqa: BLE001  (re-raised below)
                    errs.append(ex)
            th = threading.Thread(target=_b)
            th.start()
    st = _r11_prepare_parent(weights)
    if th is not None:
        th.join()
        if errs:
            raise errs[0]
    return st
# =====================================================================================================================
# r16 lane B (MoE fixed start/end at large M), 2026-11-02. Appended block: ONE change, mechanically mergeable, exact.
#
# What it is: the WGS queue build (MAINQ, the scored path for every M in 32..384 = bs32 / bs128 / bs256) still calls
# wgs_ranges() -- the stream-K cost split -- from lane 0 of the x producer warp, although nothing on that path reads
# S.wgr (the consumers take their work from the dynamic item queue, wgs_item/wgs_take). It is dead work, and it is the
# only serial-on-one-lane piece of the prologue: a cold-instruction-cache loop over the whole job list plus two binary
# searches over its cost prefix. Skipping it for the queue build changes no number: same items, same order, same sums.
#
# Measured (H200, same-process A/B against this file, own binary per variant, A/A twins, read-only cold-L2 flush,
# graph replay, random order, 24 routings x 24 reps x 8 graph instances; two weight packs (5252, 777), three
# containers; r16/sk/out/g1..g4.json):
#   bs32  -0.86 / -0.99 / -0.81 / -0.91 us (20-23 of 24 routings negative)
#   bs128 -0.42 / -0.40 / -0.30 / -0.34 us (18-21 of 24)
#   bs256 -0.24 / -0.27 / -0.05 / -0.09 us (11-17 of 24; neutral in practice, never slower)
#   TINY / TINY2 / MID builds (bs1/8/16) are untouched (they have no wgs_ranges).
#   Expected board score: +0.19% (bs32 0.13 %/us, bs128 0.095, bs256 0.077).
# The guard is on OKC_WGSQ, so the static MAIN build (no queue) keeps its ranges and its behaviour is unchanged.
#
# (Apache-2.0 section 4b notice: derived from alygg77/okc-muse-spark-kernels's published source, as the rest of this
# file is. No arithmetic, no layout and no launch change; a dead call is compiled out.)
R16_NORANGE = True
_R16_NR_A = "  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);\n"
_R16_NR_B = ("  // r16: the queue build never reads S.wgr (its consumers take items from the queue), so this one-lane\n"
             "  // stream-K cost split -- a cold-i-cache loop over the job list -- is dead work there: skip it.\n"
             "#if !OKC_WGSQ\n"
             "  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);\n"
             "#endif\n")
if R16_NORANGE:
    if ALT_SRCS["r10w"].count(_R16_NR_A) != 1:
        raise RuntimeError("r16 NORANGE anchor count %d (want 1)" % ALT_SRCS["r10w"].count(_R16_NR_A))
    ALT_SRCS["r10w"] = ALT_SRCS["r10w"].replace(_R16_NR_A, _R16_NR_B)
# =====================================================================================================================
# r18 lane main (MAINQ: bs32 / bs128 / bs256), 2026-11-03. Appended block: ONE change, mechanically mergeable.
#
# OKC_R18RW -- a release warp. In the queue build every item's completion credit (phase A: the job's doneAs count that
# phase B's x producer polls; phase B: MFIN's per-expert count that the final pass polls) was a deferred
# `bar.sync (warpgroup); thread 0: red.release.gpu` inside the NEXT item's first stage. The release's fence waits for
# the warpgroup's epilogue stores to drain, and while thread 0 waits the other three warps stall at the next
# warpgroup-wide wgmma. With R18RW each consumer warp hands its item over right after its epilogue stores (__syncwarp,
# lane 0: mbarrier.arrive, release.cta), and one extra warp (warp NW + 2: NTL 576 -> 608, still the 96-register cap
# of 5 warps per SMSP) waits on that mbarrier (acquire.cta) and issues the gpu-scope red.release for the whole CTA
# (4 x the per-warpgroup value, once all NW warps arrived). Same counts, same thresholds; only who issues the release
# changes. The 4-slot credit ring lives in S.wcp (the stream-K cost prefix, dead in the queue build since r16); the
# queue loop's item total is re-read from smem (keeps the build at 0 spills).
# Guarded by -DOKC_R18RW=1, added to MAINQ_DEFINES only: TINY / TINY2 / MID sources are untouched and the static MAIN
# build of the same source compiles the original text.
# (Apache-2.0 section 4b notice: derived from alygg77/okc-muse-spark-kernels's published source, as the rest of this
# file is.)
R18M_RW = True
_R18M_RW_HUNKS = [
    # default
    ("#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)\n",
     "#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)\n"
     "#ifndef OKC_R18RW\n#define OKC_R18RW 0  // r18: a release warp issues the item credits (no fence stall in the consumers)\n#endif\n"),
    # one more warp
    ("constexpr int NTL = NT + (OKC_WGS ? 64 :",
     "constexpr int NTL = NT + (OKC_WGS ? (OKC_R18RW ? 96 : 64) :"),
    # helpers: the credit ring, the consumer hand-off, the release warp
    ("#endif\ntemplate <bool PB>\n__device__ __forceinline__ void wgs_flush(",
     "#endif\n"
     "#if OKC_R18RW\n"
     "#if !(OKC_WGSQ && OKC_MFIN)\n#error \"OKC_R18RW needs OKC_WGSQ + OKC_MFIN\"\n#endif\n"
     "constexpr int R18_RWD = 4;  // credit ring slots\n"
     "constexpr int R18_RWO = (offsetof(Smem, wcp) % 8) ? 1 : 0;  // first 8-byte aligned int of S.wcp\n"
     "static_assert(sizeof(((Smem*)nullptr)->wcp) >= (R18_RWO + 4 * R18_RWD + 2 * R18_RWD) * 4, \"r18 RW ring fits in S.wcp\");\n"
     "// [0, RWD) full (count NW consumer warps), [RWD, 2 RWD) empty (count 1: the release warp)\n"
     "__device__ __forceinline__ uint64_t* r18_rwbar(Smem& S) { return reinterpret_cast<uint64_t*>(&S.wcp[R18_RWO]); }\n"
     "// [0, RWD) credit index into this launch's MFIN set, [RWD, 2 RWD) value\n"
     "__device__ __forceinline__ int* r18_rwint(Smem& S) { return &S.wcp[R18_RWO + 4 * R18_RWD]; }\n"
     "// consumer warp, item n of this CTA's queue (n is the same in every warp): its epilogue stores / reduce-adds are\n"
     "// issued; the release warp adds val at mf_base + idx once every consumer warp handed item n over (idx < 0: no more\n"
     "// items). Convergent (every lane runs the same code; one predicated arrive), so the queue loop stays warp-uniform.\n"
     "__device__ __forceinline__ void r18_credit(Smem& S, int n, int idx, int val) {\n"
     "  uint64_t* b = r18_rwbar(S);\n"
     "  const int s = n & (R18_RWD - 1);\n"
     "  if (n >= R18_RWD) mbar_wait(b + R18_RWD + s, (uint32_t)(((n / R18_RWD) - 1) & 1));  // the slot's last credit was read\n"
     "  if (threadIdx.x == 0) { int* q = r18_rwint(S); q[s] = idx; q[R18_RWD + s] = val; }\n"
     "  __syncwarp();\n"
     "  if ((threadIdx.x & 31) == 0) mbar_arrive1(b + s);  // release.cta: this warp's stores (and warp 0's descriptor)\n"
     "}\n"
     "// the release warp (lane 0): every item's credit, in order, as one gpu-scope release (its fence waits here, not in\n"
     "// the consumers' wgmma stream)\n"
     "__device__ void r18_relw(const Params& p, Smem& S) {\n"
     "  WS_JOIN();  // the credit ring is initialized\n"
     "  if ((threadIdx.x & 31) != 0) return;\n"
     "  uint64_t* b = r18_rwbar(S);\n"
     "  const int* q = r18_rwint(S);\n"
     "#pragma unroll 1\n"
     "  for (int n = 0;; ++n) {\n"
     "    const int s = n & (R18_RWD - 1);\n"
     "    mbar_wait(b + s, (uint32_t)((n / R18_RWD) & 1));  // acquire.cta: every consumer warp's stores of the item\n"
     "    const int idx = *reinterpret_cast<volatile const int*>(q + s), val = *reinterpret_cast<volatile const int*>(q + R18_RWD + s);\n"
     "    mbar_arrive1(b + R18_RWD + s);\n"
     "    if (idx < 0) break;\n"
     "    asm volatile(\"red.release.gpu.global.add.s32 [%0], %1;\\n\" ::\"l\"(mf_base(p, S) + idx), \"r\"(val) : \"memory\");\n"
     "  }\n"
     "}\n"
     "#endif\n"
     "template <bool PB>\n__device__ __forceinline__ void wgs_flush("),
    # wgs_seg: no deferred credits (the queue loop hands every item to the release warp)
    ("    for (int nt = 0; nt < NTT; ++nt) wgs_epi_red(p, S, j, r16, nt, d[nt]);\n#if OKC_MFIN\n    pd = WgsPend{4, u, -1, s1 - s0};\n#endif\n",
     "    for (int nt = 0; nt < NTT; ++nt) wgs_epi_red(p, S, j, r16, nt, d[nt]);\n#if OKC_MFIN && !OKC_R18RW\n    pd = WgsPend{4, u, -1, s1 - s0};\n#endif\n"),
    ("  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred\n"
     "#if OKC_MFIN\n  else pd = WgsPend{4, u, -1, s1 - s0};  // phase B: the expert counter, same deferral\n#endif\n",
     "#if !OKC_R18RW\n"
     "  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred\n"
     "#if OKC_MFIN\n  else pd = WgsPend{4, u, -1, s1 - s0};  // phase B: the expert counter, same deferral\n#endif\n"
     "#endif\n"),
    # wgs_cq: the item's credit right after its epilogue (phase A: doneAs of the unit's phase-B stage; phase B: MFIN)
    ("      default: wgs_seg<false, 8>(p, S, ring, v, 0, 16, -1, seq, pd); break;\n    }\n",
     "      default: wgs_seg<false, 8>(p, S, ring, v, 0, 16, -1, seq, pd); break;\n    }\n"
     "#if OKC_R18RW\n    r18_credit(S, it, MF_DA + (v >> 5) * 16 + ((v & 31) >> 1), 4);  // all 4 warpgroups of unit v\n#endif\n"),
    ("      default: wgs_seg<true, 8>(p, S, ring, w.u, w.s0, w.s1, slot, seq, pd); break;\n    }\n",
     "      default: wgs_seg<true, 8>(p, S, ring, w.u, w.s0, w.s1, slot, seq, pd); break;\n    }\n"
     "#if OKC_R18RW\n    r18_credit(S, it, MF_CE + S.jE[w.u >> 4], 4 * (w.s1 - w.s0));  // the expert's MFIN count, 4 warpgroups\n#endif\n"),
    # wgs_cq: the item total re-read from smem at each use (frees the register ptxas spilled with the hand-off: 0 spills)
    ("  const int nA = S.wq[0], tot = S.wq[3];\n",
     "#if OKC_R18RW\n  const int nA = S.wq[0];\n#define tot (*reinterpret_cast<volatile const int*>(&S.wq[3]))\n#else\n"
     "  const int nA = S.wq[0], tot = S.wq[3];\n#endif\n"),
    # the end of the item stream (it = the number of items this CTA ran)
    ("    v = wgs_take(S, ++it);\n  }\n  wgs_flush<true>(p, S, pd);\n",
     "    v = wgs_take(S, ++it);\n  }\n  wgs_flush<true>(p, S, pd);\n"
     "#if OKC_R18RW\n  r18_credit(S, it, -1, 0);  // no more items: the release warp exits\n#undef tot\n#endif\n"),
    # role dispatch
    ("    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));\n"
     "    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));\n",
     "    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));\n"
     "#if OKC_R18RW\n    else if (tid >= NT + 64) r18_relw(p, S);\n#endif\n"
     "    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));\n"),
    # barrier init
    ("    for (int k = 0; k < 4; ++k) { mbar_init(S.bars + 12 + k, 1); mbar_init(S.bars + 16 + k, NW + 1); }  // item full / empty\n",
     "    for (int k = 0; k < 4; ++k) { mbar_init(S.bars + 12 + k, 1); mbar_init(S.bars + 16 + k, NW + 1); }  // item full / empty\n"
     "#if OKC_R18RW\n"
     "    {  // r18 RW credit ring\n"
     "      uint64_t* b = r18_rwbar(S);\n"
     "      for (int k = 0; k < R18_RWD; ++k) { mbar_init(b + k, NW); mbar_init(b + R18_RWD + k, 1); }\n"
     "    }\n"
     "#endif\n"),
]


def _r18m_apply_rw(src, hunks, tag):
    for old, new in hunks:
        if src.count(old) != 1:
            raise RuntimeError("%s anchor count %d (want 1): %r" % (tag, src.count(old), old[:80]))
        src = src.replace(old, new)
    return src


if R18M_RW:
    ALT_SRCS["r10w"] = _r18m_apply_rw(ALT_SRCS["r10w"], _R18M_RW_HUNKS, "r18 main RW")
    MAINQ_DEFINES = tuple(MAINQ_DEFINES) + ("-DOKC_R18RW=1",)
# =====================================================================================================================
# r18 lane main, 2026-11-03. Appended block (after the R18RW block): late item claim during phase B, MAINQ only.
# (An alternative to r18/main/blk_lc.py, which it replaces: both patch the same producer lines.)
#
# OKC_R18LATE = L, OKC_R18LATEB = 1 -- while the current item is a phase-B item, the queue's weights producer claims
# the next item while it streams the current item's last L stages, instead of when the current item starts; during
# phase A it keeps claiming at item start. Fewer phase-B items sit claimed-but-unstarted near the end of the queue, so
# the tail is better balanced, at every M (no token-count threshold). Same items, same arithmetic, same order of every
# sum within an item; only which CTA runs which item changes.
# Measured on top of R18RW (r18/main/out/g20.json, g21.json; 20 routings each, 2 weight packs): vs late claim at every
# phase for M < 64 (blk_lc.py): bs32 -0.5..-0.7 us; bs128 / bs256 same as RW alone (late claim in phase A hurts there).
# Guarded by -DOKC_R18LATE=3 -DOKC_R18LATEB=1, added to MAINQ_DEFINES only.
# (Apache-2.0 section 4b notice: derived from alygg77/okc-muse-spark-kernels's published source, as the rest of this
# file is.)
R18M_LATEB = True
_R18M_LATEB_HUNKS = [
    ("#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)\n",
     "#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)\n"
     "#ifndef OKC_R18LATE\n#define OKC_R18LATE 0  // r18: queue claim lead in stages (0: claim the next item at item start)\n#endif\n"
     "#ifndef OKC_R18LATEM\n#define OKC_R18LATEM 100000  // r18: late claim only when p.M < this\n#endif\n"
     "#ifndef OKC_R18LATEB\n#define OKC_R18LATEB 0  // r18: late claim only while the current item is phase B (1) / a K-share (2)\n#endif\n"),
    ("    const unsigned vn = wgs_claim(R10_CLAIM);\n    const WItem w = wgs_item(S, (int)v);\n",
     "#if OKC_R18LATE\n"
     "#if OKC_R18LATEB\n"
     "    const WItem w = wgs_item(S, (int)v);\n"
     "    const bool r18l = p.M < OKC_R18LATEM && (OKC_R18LATEB == 1 ? w.pb != 0 : w.s1 - w.s0 < 16);\n"
     "    unsigned vn = r18l ? 0u : wgs_claim(R10_CLAIM);\n"
     "#else\n"
     "    const bool r18l = p.M < OKC_R18LATEM;  // late claim: the next item while this one's last stages stream\n"
     "    unsigned vn = r18l ? 0u : wgs_claim(R10_CLAIM);\n"
     "    const WItem w = wgs_item(S, (int)v);\n"
     "#endif\n"
     "    const int stc = !r18l ? -1 : (w.s1 - OKC_R18LATE > w.s0 ? w.s1 - OKC_R18LATE : w.s0);\n"
     "#else\n"
     "    const unsigned vn = wgs_claim(R10_CLAIM);\n    const WItem w = wgs_item(S, (int)v);\n"
     "#endif\n"),
    ("    for (int st = w.s0; st < w.s1; ++st, ++n) {\n      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + st);\n"
     "      uint64_t* bar = S.bars + BW_F + ws;\n",
     "    for (int st = w.s0; st < w.s1; ++st, ++n) {\n"
     "#if OKC_R18LATE\n      if (st == stc) vn = wgs_claim(R10_CLAIM);\n#endif\n"
     "      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + st);\n"
     "      uint64_t* bar = S.bars + BW_F + ws;\n"),
]


def _r18m_apply_lateb(src, hunks, tag):
    for old, new in hunks:
        if src.count(old) != 1:
            raise RuntimeError("%s anchor count %d (want 1): %r" % (tag, src.count(old), old[:80]))
        src = src.replace(old, new)
    return src


if R18M_LATEB:
    ALT_SRCS["r10w"] = _r18m_apply_lateb(ALT_SRCS["r10w"], _R18M_LATEB_HUNKS, "r18 main LATEB")
    MAINQ_DEFINES = tuple(MAINQ_DEFINES) + ("-DOKC_R18LATE=3", "-DOKC_R18LATEB=1")
# =====================================================================================================================
# r18 lane main, 2026-11-03. Appended block: final pass reads each route row once (MAINQ only).
#
# OKC_R18KR -- the WGS final pass read each local route row of ybuf twice: pass 1 for its sum of squares, then (after a
# CTA reduction) pass 2 again for the weighted sum. With R18KR a token with at most 4 local routes (most tokens) loads
# its rows once and keeps them in registers (8 floats per route per thread) across the reduction; r = w * rsqrt(ss / HD
# + eps) is formed once per route by 4 threads. Same products and sums in the same order (routes in slot order, the
# same shuffle tree and warp-partial order) -> the same output. Tokens with more than 4 local routes keep the two passes.
# Guarded by -DOKC_R18KR=1, added to MAINQ_DEFINES only.
# (Apache-2.0 section 4b notice: derived from alygg77/okc-muse-spark-kernels's published source, as the rest of this
# file is.)
R18M_KR = True
_R18M_KR_HUNKS = [
    ("#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)\n",
     "#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)\n"
     "#ifndef OKC_R18KR\n#define OKC_R18KR 0  // r18: final pass keeps up to 4 route rows in registers (one read per row)\n#endif\n"),
    ("      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];\n",
     "      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];\n"
     "#if OKC_R18KR\n"
     "      {  // r18 KR: up to 4 local routes (compacted in slot order): one read per row, rows kept in registers\n"
     "        int qa[4], sa[4], nl = 0;\n"
     "#pragma unroll\n"
     "        for (int k = 0; k < 4; ++k) { qa[k] = -1; sa[k] = 0; }\n"
     "#pragma unroll\n"
     "        for (int sl = 0; sl < 8; ++sl) {\n"
     "          const bool on = qv[sl] >= 0;\n"
     "#pragma unroll\n"
     "          for (int k = 0; k < 4; ++k)\n"
     "            if (on && nl == k) { qa[k] = qv[sl]; sa[k] = sl; }\n"
     "          nl += on ? 1 : 0;\n"
     "        }\n"
     "        if (nl <= 4) {  // uniform over the CTA (one token)\n"
     "          float4 ya[4], yb[4];\n"
     "          float pk[4];\n"
     "#pragma unroll\n"
     "          for (int k = 0; k < 4; ++k) {\n"
     "            pk[k] = 0.f;\n"
     "            ya[k] = make_float4(0.f, 0.f, 0.f, 0.f);\n"
     "            yb[k] = ya[k];\n"
     "            if (qa[k] >= 0) {\n"
     "              const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qa[k] * HD) + tid * 2;\n"
     "              ya[k] = __ldcg(src);\n"
     "              yb[k] = __ldcg(src + 1);\n"
     "              const float4 a = ya[k], b = yb[k];\n"
     "              pk[k] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;\n"
     "            }\n"
     "          }\n"
     "#pragma unroll\n"
     "          for (int k = 0; k < 4; ++k)\n"
     "            if (qa[k] >= 0) {\n"
     "#pragma unroll\n"
     "              for (int o = 16; o > 0; o >>= 1) pk[k] += __shfl_xor_sync(0xffffffffu, pk[k], o);\n"
     "            }\n"
     "          if (lane == 0) {\n"
     "#pragma unroll\n"
     "            for (int k = 0; k < 4; ++k) red[warp * 8 + k] = pk[k];\n"
     "          }\n"
     "          CTA_SYNC();\n"
     "          if (tid < 4) {  // r of route tid, once\n"
     "            float tsum = 0.f;\n"
     "            for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];\n"
     "            const int s = tid == 0 ? sa[0] : tid == 1 ? sa[1] : tid == 2 ? sa[2] : sa[3];\n"
     "            red[NW * 8 + tid] = p.topk_w[tk * 8 + s] * rsqrtf(tsum * (1.f / HD) + 1e-8f);\n"
     "          }\n"
     "          CTA_SYNC();\n"
     "          float acc[8];\n"
     "#pragma unroll\n"
     "          for (int i = 0; i < 8; ++i) acc[i] = 0.f;\n"
     "#pragma unroll\n"
     "          for (int k = 0; k < 4; ++k)\n"
     "            if (qa[k] >= 0) {\n"
     "              const float r = red[NW * 8 + k];\n"
     "              const float4 a = ya[k], b = yb[k];\n"
     "              acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;\n"
     "              acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;\n"
     "            }\n"
     "          uint4 o;\n"
     "          uint32_t* ow = reinterpret_cast<uint32_t*>(&o);\n"
     "#pragma unroll\n"
     "          for (int i = 0; i < 4; ++i) {\n"
     "            __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);\n"
     "            ow[i] = *reinterpret_cast<uint32_t*>(&v);\n"
     "          }\n"
     "          *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;\n"
     "          CTA_SYNC();  // red is reused by the next token\n"
     "          continue;\n"
     "        }\n"
     "      }\n"
     "#endif\n"),
]


def _r18m_apply_kr(src, hunks, tag):
    for old, new in hunks:
        if src.count(old) != 1:
            raise RuntimeError("%s anchor count %d (want 1): %r" % (tag, src.count(old), old[:80]))
        src = src.replace(old, new)
    return src


if R18M_KR:
    ALT_SRCS["r10w"] = _r18m_apply_kr(ALT_SRCS["r10w"], _R18M_KR_HUNKS, "r18 main KR")
    MAINQ_DEFINES = tuple(MAINQ_DEFINES) + ("-DOKC_R18KR=1",)
# =====================================================================================================================
# r18 lane main, 2026-11-03. Appended block (needs the R18KR block): the one-read final pass loads its route weights
# early (MAINQ only).
#
# OKC_R18KRW -- in R18KR's path the 4 threads that form r = w * rsqrt(ss / HD + eps) loaded topk_w (a cold input) only
# after the first CTA barrier, so its latency sat between the two barriers on the end-of-kernel critical path. With
# R18KRW they load it as soon as the token's routes are known, before the row loads. Same value, same arithmetic.
# Measured on top of rwbk (r18/main/out/g23.json, g24.json; 24 routings, two weight packs): bs32 -0.33 / -0.04,
# bs128 -0.18 / -0.28, bs256 -0.59 / -0.44 us. Guarded by -DOKC_R18KRW=1, added to MAINQ_DEFINES only.
# (Apache-2.0 section 4b notice: derived from alygg77/okc-muse-spark-kernels's published source, as the rest of this
# file is.)
R18M_KRW = True
_R18M_KRW_HUNKS = [
    ("#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)\n",
     "#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)\n"
     "#ifndef OKC_R18KRW\n#define OKC_R18KRW 0  // r18: R18KR's route weights loaded before the row loads\n#endif\n"),
    ("        if (nl <= 4) {  // uniform over the CTA (one token)\n",
     "        if (nl <= 4) {  // uniform over the CTA (one token)\n"
     "#if OKC_R18KRW\n"
     "          float wk = 0.f;\n"
     "          if (tid < 4) wk = p.topk_w[tk * 8 + (tid == 0 ? sa[0] : tid == 1 ? sa[1] : tid == 2 ? sa[2] : sa[3])];\n"
     "#endif\n"),
    ("            const int s = tid == 0 ? sa[0] : tid == 1 ? sa[1] : tid == 2 ? sa[2] : sa[3];\n"
     "            red[NW * 8 + tid] = p.topk_w[tk * 8 + s] * rsqrtf(tsum * (1.f / HD) + 1e-8f);\n",
     "#if OKC_R18KRW\n"
     "            red[NW * 8 + tid] = wk * rsqrtf(tsum * (1.f / HD) + 1e-8f);\n"
     "#else\n"
     "            const int s = tid == 0 ? sa[0] : tid == 1 ? sa[1] : tid == 2 ? sa[2] : sa[3];\n"
     "            red[NW * 8 + tid] = p.topk_w[tk * 8 + s] * rsqrtf(tsum * (1.f / HD) + 1e-8f);\n"
     "#endif\n"),
]


def _r18m_apply_krw(src, hunks, tag):
    for old, new in hunks:
        if src.count(old) != 1:
            raise RuntimeError("%s anchor count %d (want 1): %r" % (tag, src.count(old), old[:80]))
        src = src.replace(old, new)
    return src


if R18M_KRW:
    ALT_SRCS["r10w"] = _r18m_apply_krw(ALT_SRCS["r10w"], _R18M_KRW_HUNKS, "r18 main KRW")
    MAINQ_DEFINES = tuple(MAINQ_DEFINES) + ("-DOKC_R18KRW=1",)
# =====================================================================================================================
# r18 lane main, 2026-11-03. Appended block: the WGS consumer waits for a stage's x slot only right before the stage's
# first wgmma group (MAINQ only).
#
# OKC_R18XW -- every WGS stage waited for its weights slot and then for its x slot before loading and decoding any
# weight codes, so a late x slot (the x producer refills a slot only after the stage that used it retires, then an L2
# copy; phase B also polls the stage's doneAs first) also delayed the decode. With R18XW the x-full wait moves to just
# before the first commit group's wgmma: the first group's codes are loaded, scale-decoded and dequantized while the x
# slot lands. Same barriers, same waits, same arithmetic and order; only where the x wait sits in the stage.
# Measured on top of rwbkw (r18/main/out/g25.json, g26.json; 24 routings, two weight packs, A/A twins): bs32
# -0.72 / -0.68, bs128 -1.2 / -1.0, bs256 -1.3 / -1.5 us; every routing negative vs base at every shape.
# Guarded by -DOKC_R18XW=1, added to MAINQ_DEFINES only (the static MAIN build of the same source is unchanged).
# (Apache-2.0 section 4b notice: derived from alygg77/okc-muse-spark-kernels's published source, as the rest of this
# file is.)
R18M_XW = True
_R18M_XW_HUNKS = [
    ("#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)\n",
     "#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)\n"
     "#ifndef OKC_R18XW\n#define OKC_R18XW 0  // r18: the WGS stage waits for its x slot right before its first wgmma group\n#endif\n"),
    ("    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);\n",
     "#if !OKC_R18XW\n"
     "    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);\n"
     "#endif\n"),
    ("        wg_fence();\n",
     "#if OKC_R18XW\n"
     "        if (lg == 0 && h == 0) wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);  // x lands now\n"
     "#endif\n"
     "        wg_fence();\n"),
]


def _r18m_apply_xw(src, hunks, tag):
    for old, new in hunks:
        if src.count(old) != 1:
            raise RuntimeError("%s anchor count %d (want 1): %r" % (tag, src.count(old), old[:80]))
        src = src.replace(old, new)
    return src


if R18M_XW:
    ALT_SRCS["r10w"] = _r18m_apply_xw(ALT_SRCS["r10w"], _R18M_XW_HUNKS, "r18 main XW")
    MAINQ_DEFINES = tuple(MAINQ_DEFINES) + ("-DOKC_R18XW=1",)
# =====================================================================================================================
# r18 lane main, 2026-11-03. Appended block: the WGS queue's x producer polls a phase-B stage's doneAs credit before it
# waits for a free x slot (MAINQ only).
#
# OKC_R18XP -- in phase B the x producer did, per stage: wait for a free x slot, then poll the stage's doneAs count
# (an L2 acquire round trip, ~0.2 us even when the count is long complete), then issue the x copy; the poll sat between
# the slot release and the copy. With R18XP it polls first, so the round trip overlaps the slot wait. Same polls, same
# acquire before the copy, same copies; only their order in the producer changes. Pairs with R18XW (the consumer's
# late x wait). Measured on top of rwbkwx (r18/main/out/g30.json, g31.json; 24 routings, two weight packs): bs32
# -0.15 / -0.09, bs128 -0.40 / -0.47, bs256 -0.54 / -0.75 us (17-22 of 24 routings negative at bs128 / bs256).
# Wait census (g29): the x producer spends ~15 us per CTA in doneAs polls at bs128 / bs256, the consumers ~4-7 us in
# x-full waits (max / median over CTAs <= 1.4: no concentrated bubble).
# Guarded by -DOKC_R18XP=1, added to MAINQ_DEFINES only.
# (Apache-2.0 section 4b notice: derived from alygg77/okc-muse-spark-kernels's published source, as the rest of this
# file is.)
R18M_XP = True
_R18M_XP_HUNKS = [
    ("#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)\n",
     "#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)\n"
     "#ifndef OKC_R18XP\n#define OKC_R18XP 0  // r18: the x producer polls doneAs before waiting for a free x slot\n#endif\n"),
    ("      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + st);\n"
     "      if (w.pb) { while (ld_acquire(R10_DA + j * 16 + st) < 8) __nanosleep(32); }\n",
     "#if OKC_R18XP\n"
     "      if (w.pb) { while (ld_acquire(R10_DA + j * 16 + st) < 8) __nanosleep(32); }\n"
     "      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + st);\n"
     "#else\n"
     "      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + st);\n"
     "      if (w.pb) { while (ld_acquire(R10_DA + j * 16 + st) < 8) __nanosleep(32); }\n"
     "#endif\n"),
]


def _r18m_apply_xp(src, hunks, tag):
    for old, new in hunks:
        if src.count(old) != 1:
            raise RuntimeError("%s anchor count %d (want 1): %r" % (tag, src.count(old), old[:80]))
        src = src.replace(old, new)
    return src


if R18M_XP:
    ALT_SRCS["r10w"] = _r18m_apply_xp(ALT_SRCS["r10w"], _R18M_XP_HUNKS, "r18 main XP")
    MAINQ_DEFINES = tuple(MAINQ_DEFINES) + ("-DOKC_R18XP=1",)
# =====================================================================================================================
# r18 lane main, 2026-11-03. Appended block: the WGS phase-A x gather writes whole tiles with coalesced stores
# (MAINQ only).
#
# OKC_R18GT -- the gather (every consumer thread of every CTA, once, at the start) wrote each x row's 16 B chunk per
# lane into xA's per-stage wgmma layout, [stage][tile][k8 group][row][16 B]: one store of a row put 16 B at a 128 B
# stride (32 lines per warp store), and the next batch's loads could not issue before those stores. With R18GT each
# CTA takes whole 8-row tiles; warp w loads a tile's 8 rows for stage w (lane L: k8 group 4 (L & 7) + (L >> 3), still
# one 128 B line per load), swaps lane bits 0-2 with the row index in 3 xor-shuffle rounds, and writes the stage's
# 4 KB tile block with 8 lane-contiguous 512 B stores. Same bytes (plus zeros in the last tile's padding rows, which
# only that job's discarded token columns read), same xready counts. OKC_R18GT = tiles per load batch.
# Guarded by -DOKC_R18GT=<n>, added to MAINQ_DEFINES only.
# (Apache-2.0 section 4b notice: derived from alygg77/okc-muse-spark-kernels's published source, as the rest of this
# file is.)
R18M_GT = True
R18M_GT_N = 1
_R18M_GT_HUNKS = [("#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)\n", "#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)\n#ifndef OKC_R18GT\n#define OKC_R18GT 0  // r18: phase-A gather by whole tiles, shuffle-transposed, coalesced stores (tiles per batch)\n#endif\n"),
    ('__device__ void wgs_gather(const Params& p, Smem& S) {\n', "#if OKC_R18GT\n// r18 GT: one round of the gather's 8 x 8 transpose: swap lane bit B with register-index bit B (a[r] <-> a[r | B])\ntemplate <int B>\n__device__ __forceinline__ void r18_gt_xpose(uint4 (&a)[8], int lane) {\n  const bool hi = (lane & B) != 0;\n#pragma unroll\n  for (int r = 0; r < 8; ++r) {\n    if (r & B) continue;\n    uint4 x = hi ? a[r] : a[r | B];\n    x.x = __shfl_xor_sync(0xffffffffu, x.x, B);\n    x.y = __shfl_xor_sync(0xffffffffu, x.y, B);\n    x.z = __shfl_xor_sync(0xffffffffu, x.z, B);\n    x.w = __shfl_xor_sync(0xffffffffu, x.w, B);\n    if (hi) a[r] = x; else a[r | B] = x;\n  }\n}\n#endif\n__device__ void wgs_gather(const Params& p, Smem& S) {\n"),
    ('  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);\n  int j = 0;\n  // all of a batch\'s row loads first, then the stores: one x row at a time was one dependent HBM round trip per row\n  // (the next row\'s load could not move above the previous row\'s store: they may alias), 1.3-7 us at bs256\n  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");\n  constexpr int GB = OKC_GATHB;\n  for (int qb = q0; qb < q1; qb += GB) {\n    uint4 v[GB];\n    uint4* d[GB];\n#pragma unroll\n    for (int k = 0; k < GB; ++k) {\n      const int q = qb + k;\n      d[k] = nullptr;\n      if (q < q1) {\n        while (S.jrow[j + 1] <= q) ++j;\n        const int r = q - S.jrow[j], cnt = S.jC[j];\n        if (r < cnt) {\n          const int ntt = (cnt + 7) >> 3;\n          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));\n          {  // KPERM3: k8 group G = tid & 31 of stage tid >> 5 holds the bf16 pairs at stage offsets 2 B(G) + 64 t,\n             // B(G) = 8 ((G >> 1) & 3) + 2 (G >> 3) + (G & 1)\n            const int G = tid & 31;\n            const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256)\n                                   + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));\n            v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));\n          }\n        }\n      }\n    }\n#pragma unroll\n    for (int k = 0; k < GB; ++k)\n      if (d[k]) *d[k] = v[k];\n  }\n', '#if OKC_R18GT\n  // r18 GT: whole 8-row tiles per CTA (a job\'s padded row count is a multiple of 8, so no tile straddles two jobs).\n  // Warp w (stage w) loads a tile\'s 8 rows, lane L taking k8 group 4 (L & 7) + (L >> 3) (each load is still one full\n  // 128 B line), swaps lane bits 0-2 with the row index in 3 xor-shuffle rounds, and then writes the tile\'s 4 KB stage\n  // block with 8 lane-contiguous 512 B stores (was 8 stores of 16 B per lane at a 128 B stride: 32 lines per store).\n  // Padding rows are written as zeros (were left unwritten; only their own job\'s discarded columns read them).\n  const int T = R >> 3;\n  const int t0 = muldiv_g(T, blockIdx.x, gridDim.x, rG), t1 = muldiv_g(T, blockIdx.x + 1, gridDim.x, rG);\n  const int q0 = t0 * 8, q1 = t1 * 8;\n  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");\n  {\n    const int lane = tid & 31, w = tid >> 5, Gl = ((lane & 7) << 2) | (lane >> 3);\n    const __nv_bfloat16* xr = p.x + (w * 256 + 2 * (8 * ((Gl >> 1) & 3) + 2 * (Gl >> 3) + (Gl & 1)));\n    int j = 0;\n#pragma unroll 1\n    for (int tb = t0; tb < t1; tb += OKC_R18GT) {\n      uint4 a[OKC_R18GT][8];\n      int jt[OKC_R18GT], rbt[OKC_R18GT];\n#pragma unroll\n      for (int u = 0; u < OKC_R18GT; ++u) {\n        jt[u] = -1;\n        rbt[u] = 0;\n        if (tb + u < t1) {\n          const int q = (tb + u) * 8;\n          while (S.jrow[j + 1] <= q) ++j;\n          const int rb = q - S.jrow[j], cnt = S.jC[j], e0 = S.jS[j] + rb;\n          jt[u] = j;\n          rbt[u] = rb;\n#pragma unroll\n          for (int k = 0; k < 8; ++k) {\n            a[u][k] = make_uint4(0u, 0u, 0u, 0u);\n            if (rb + k < cnt) {\n              const unsigned* xs32 = reinterpret_cast<const unsigned*>(xr + (size_t)(S.ent[e0 + k] >> 3) * HD);\n              a[u][k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));\n            }\n          }\n        }\n      }\n#pragma unroll\n      for (int u = 0; u < OKC_R18GT; ++u) {\n        if (jt[u] >= 0) {  // (CTA-uniform)\n          r18_gt_xpose<1>(a[u], lane);\n          r18_gt_xpose<2>(a[u], lane);\n          r18_gt_xpose<4>(a[u], lane);\n          const int jj = jt[u], ntt = (S.jC[jj] + 7) >> 3;\n          uint4* d = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[jj] * HD) + (w * ntt + (rbt[u] >> 3)) * 256 + lane;\n#pragma unroll\n          for (int i = 0; i < 8; ++i) d[32 * i] = a[u][i];\n        }\n      }\n    }\n  }\n#else\n  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);\n  int j = 0;\n  // all of a batch\'s row loads first, then the stores: one x row at a time was one dependent HBM round trip per row\n  // (the next row\'s load could not move above the previous row\'s store: they may alias), 1.3-7 us at bs256\n  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");\n  constexpr int GB = OKC_GATHB;\n  for (int qb = q0; qb < q1; qb += GB) {\n    uint4 v[GB];\n    uint4* d[GB];\n#pragma unroll\n    for (int k = 0; k < GB; ++k) {\n      const int q = qb + k;\n      d[k] = nullptr;\n      if (q < q1) {\n        while (S.jrow[j + 1] <= q) ++j;\n        const int r = q - S.jrow[j], cnt = S.jC[j];\n        if (r < cnt) {\n          const int ntt = (cnt + 7) >> 3;\n          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));\n          {  // KPERM3: k8 group G = tid & 31 of stage tid >> 5 holds the bf16 pairs at stage offsets 2 B(G) + 64 t,\n             // B(G) = 8 ((G >> 1) & 3) + 2 (G >> 3) + (G & 1)\n            const int G = tid & 31;\n            const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + (tid >> 5) * 256)\n                                   + (8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1));\n            v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));\n          }\n        }\n      }\n    }\n#pragma unroll\n    for (int k = 0; k < GB; ++k)\n      if (d[k]) *d[k] = v[k];\n  }\n#endif\n')]


def _r18m_apply_gt(src, hunks, tag):
    for old, new in hunks:
        if src.count(old) != 1:
            raise RuntimeError("%s anchor count %d (want 1): %r" % (tag, src.count(old), old[:80]))
        src = src.replace(old, new)
    return src


if R18M_GT:
    ALT_SRCS["r10w"] = _r18m_apply_gt(ALT_SRCS["r10w"], _R18M_GT_HUNKS, "r18 main GT")
    MAINQ_DEFINES = tuple(MAINQ_DEFINES) + ("-DOKC_R18GT=%d" % R18M_GT_N,)
# =====================================================================================================================
# r18 lane main, 2026-11-04. Appended block (needs blk_rw.py): the release warp zeroes the K-share ybuf rows (MAINQ
# only).
#
# OKC_R18QZ -- the consumers zeroed this CTA's share of the phase-B K-share ybuf rows (wgs_qzero) before the x gather,
# on the start-up critical path (lab bound, skipping the stores: bs32 0, bs128 -0.4, bs256 -0.8 us; r18/main/out/
# g43.json). With R18QZ the release warp (R18RW) does the same stores right after the start join, in the background of
# phase A, fences them (each lane), and lane 0 makes the same zc release; the x producer's wait for every CTA's zc
# before the first K-share copy is unchanged. Guarded by -DOKC_R18QZ=1, added to MAINQ_DEFINES only.
# (Apache-2.0 section 4b notice: derived from alygg77/okc-muse-spark-kernels's published source, as the rest of this
# file is.)
R18M_QZ = True
_R18M_QZ_HUNKS = [("#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)\n", "#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)\n#ifndef OKC_R18QZ\n#define OKC_R18QZ 0  // r18: the release warp zeroes the K-share ybuf rows (not the consumers at the start)\n#endif\n"),
    ('  WS_JOIN();  // the credit ring is initialized\n', '  WS_JOIN();  // the credit ring is initialized\n#if OKC_R18QZ\n  {  // r18 QZ: this CTA\'s K-share ybuf rows are zeroed here, by the release warp in the background of phase A, instead of\n     // by the consumers before the gather (the first K-share copy still waits for every CTA\'s zc release)\n    const int lane = (int)(threadIdx.x & 31);\n    for (int u = S.wq[1] + (int)blockIdx.x; u < S.wq[2]; u += (int)gridDim.x) {\n      const int j = u >> 4, ub = u & 15, cnt = S.jC[j];\n      float* base = p.ybuf + (size_t)S.jS[j] * HD + ub * 256;\n      for (int i = lane; i < cnt * 64; i += 32)\n        *reinterpret_cast<float4*>(base + (size_t)(i >> 6) * HD + (i & 63) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);\n    }\n    __threadfence();\n    __syncwarp();\n    if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\\n" ::"l"(R10_ZC) : "memory");\n  }\n#endif\n'),
    ('#if OKC_WGSQ\n  wgs_qzero(p, S);\n#endif\n  wgs_gather(p, S);\n', '#if OKC_WGSQ && !OKC_R18QZ\n  wgs_qzero(p, S);\n#endif\n  wgs_gather(p, S);\n')]


def _r18m_apply_qz(src, hunks, tag):
    for old, new in hunks:
        if src.count(old) != 1:
            raise RuntimeError("%s anchor count %d (want 1): %r" % (tag, src.count(old), old[:80]))
        src = src.replace(old, new)
    return src


if R18M_QZ:
    ALT_SRCS["r10w"] = _r18m_apply_qz(ALT_SRCS["r10w"], _R18M_QZ_HUNKS, "r18 main QZ")
    MAINQ_DEFINES = tuple(MAINQ_DEFINES) + ("-DOKC_R18QZ=1",)

# =====================================================================================================================
# r18 lane mid (bs16 MID build), 2026-11-03. Appended block: ONE change, MID only, exact (same units, same arithmetic).
#
# PGBAL (first measured by r12 lane stream, re-measured here): pg_ranges() splits each of the four unit groups of the
# skinny WS ring (A1, A2, B1, B2) with its own floor(n * c / G), so a CTA can take the ceiling in several groups and
# carry up to ceil(N / G) + 2 units (bs16: 85..89 units per CTA, the latest CTAs carry 89). The cumulative split below
# (prefixes A1, A1 + A2, A1 + A2 + B1, all) gives every CTA floor or ceil of N / G units (87 / 88) and keeps every
# group's range contiguous: the same units in the same order, only the CTA boundaries move.
# Guarded by OKC_R18MBAL, which only MID_DEFINES sets: TINY (which shares this helper0 source) compiles unchanged.
# Measured (r18/mid/STATUS.md): same-process A/B on H200, own binary per variant, A/A twins, read-only cold-L2 flush,
# graph replay, random order, 12 routings x 24 reps per container, weight packs 5252 and 777.
#
# (Apache-2.0 section 4b notice: derived from alygg77/okc-muse-spark-kernels's published source, as the rest of this
# file is.)
R18M_BAL = True
_R18M_BAL_A = """  r[0] = muldiv_g(nA1, c, G, rG); r[1] = muldiv_g(nA1, c + 1, G, rG);
  r[2] = nA1 + muldiv_g(nA2, c, G, rG); r[3] = nA1 + muldiv_g(nA2, c + 1, G, rG);
  r[4] = muldiv_g(nB1, c, G, rG); r[5] = muldiv_g(nB1, c + 1, G, rG);
  r[6] = nB1 + muldiv_g(nB2, c, G, rG); r[7] = nB1 + muldiv_g(nB2, c + 1, G, rG);
}
"""
_R18M_BAL_B = """#if OKC_R18MBAL
  // r18 mid: cumulative split (prefixes A1, A1+A2, A1+A2+B1, all): every CTA's total is floor or ceil of N / G and
  // each group's range stays contiguous (the per-group splits stack ceilings: up to ceil(N / G) + 2 units)
  const int nA = nA1 + nA2, nAB = nA + nB1, nN = nAB + nB2;
  const int a1c = muldiv_g(nA1, c, G, rG), a1d = muldiv_g(nA1, c + 1, G, rG);
  const int ac = muldiv_g(nA, c, G, rG), ad = muldiv_g(nA, c + 1, G, rG);
  const int bc = muldiv_g(nAB, c, G, rG), bd = muldiv_g(nAB, c + 1, G, rG);
  const int tc = muldiv_g(nN, c, G, rG), td = muldiv_g(nN, c + 1, G, rG);
  r[0] = a1c; r[1] = a1d;
  r[2] = nA1 + ac - a1c; r[3] = nA1 + ad - a1d;
  r[4] = bc - ac; r[5] = bd - ad;
  r[6] = nB1 + tc - bc; r[7] = nB1 + td - bd;
#else
""" + _R18M_BAL_A.replace("\n}\n", "\n#endif\n}\n")
_R18M_BAL_DA = "#ifndef OKC_PGSL\n"
_R18M_BAL_DB = ("#ifndef OKC_R18MBAL\n#define OKC_R18MBAL 0  // r18 mid: balanced per-CTA unit totals (cumulative pg_ranges split)\n"
                "#endif\n#ifndef OKC_PGSL\n")
if R18M_BAL:
    for _a in (_R18M_BAL_A, _R18M_BAL_DA):
        if ALT_SRCS["helper0"].count(_a) != 1:
            raise RuntimeError("r18 mid BAL anchor count %d (want 1)" % ALT_SRCS["helper0"].count(_a))
    ALT_SRCS["helper0"] = ALT_SRCS["helper0"].replace(_R18M_BAL_A, _R18M_BAL_B).replace(_R18M_BAL_DA, _R18M_BAL_DB)
    MID_DEFINES = tuple(MID_DEFINES) + ("-DOKC_R18MBAL=1",)
# =====================================================================================================================
# r18 lane sc2 (skinny builds: TINY bs1-4, TINY2 bs5-8, MID bs9-31), 2026-11-03. Appended block: ONE change, exact.
#
# OKC_R18SC2 -- two block scales per 32-bit word in the skinny decode. A lane's scale word holds the e4m3 scales of two
# consecutive chunks (bytes 0 / 1: chunk c even, rows g / g+8; bytes 2 / 3: chunk c + 1). The base decodes each byte
# on its own: SCDK = PRMT (byte into both halves) + IMAD, 4 PRMT + 4 IMAD per word. Here one word gives two decoded
# words, SC2E = (byte 0 | byte 2) and SC2O = (byte 1 | byte 3), with each 16-bit half byte * 16 + 0x5C00 exactly as
# SCDK's halves (no carry between the halves: 0xFF * 16 + 0x5C00 < 2^16), so every bf16 scale is bit-identical; the
# even chunk multiplies by the low halves (bmul2l: HMUL2 .H0_H0), the odd chunk by the high halves (bmul2h: .H1_H1).
# 1 LOP3 + 1 PRMT + 2 IMAD per word instead of 4 PRMT + 4 IMAD (per warp-unit: 8 ALU + 8 FMA-pipe ops fewer).
# Guarded by -DOKC_R18SC2=1, added to TINY2_DEFINES and MID_DEFINES only (TINY_DEFINES too if R18_SC2_TINY), and
# inside OKC_PRMTSC: the LUT build, the TINY build and every WGS source compile the original code (TINY's SASS is
# byte-identical to the base's; the WGS sources were derived before this block).
# Exact: phase A's h rows and phase B's y rows (the decode's deterministic outputs) are bitwise equal to the flag-off
# build on 651 inputs (M 1..31, normal + skewed routings, 2 weight packs); the final output differs only at the base's
# own rerun level (float atomicAdd of the per-route sum of squares). SASS per unit loop: PRMT -12, IMAD -8, LOP3 +4
# (A 666 -> 650, B 682 -> 666 instr at TINY2), 0 spills.
# Measured (H200, same process, own binary per variant, A/A twins, read-only 512 MB cold-L2 flush, graph replay, random
# order, 16-24 routings x 20-24 reps, weight packs 5252 / 777, r18/sc2/out/g1..g4; per-routing medians, every pack
# mean negative at bs8 / bs16): bs8 -0.22 us vs the base (-0.31 vs the identical-SASS control), bs16 -0.29 (-0.24);
# bs1 (TINY) -0.04 (-0.10, pack means +0.04..-0.19): not proven, so R18_SC2_TINY stays off.
# (Idea: two scales per word, from public notes of Aravind-11/muse-moe-w4a16-kernels v28; no code taken. Apache-2.0
# section 4b notice: derived from alygg77/okc-muse-spark-kernels's published source, as the rest of this file is.)
R18_SC2 = True
R18_SC2_TINY = False  # TINY (bs1-4): measured neutral (-0.04 us vs base, packs mixed); the source is patched, the flag is off
_R18_SC2_SCDK = "#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)\n#endif\n"
_R18_SC2_LINE = "      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);\n"
_R18_SC2_LUT = ("      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);\n"
                "      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];\n")
_R18_SC2_NEW = "      const uint32_t sg = SC2E(swd, k16), sg8 = SC2O(swd, k16);  // r18 sc2 (chunks c, c ^ 1: one word, CSE'd)\n"
_R18_SC2_HUNKS = [
    # the default and the decode macros
    (_R18_SC2_SCDK,
     _R18_SC2_SCDK +
     "#ifndef OKC_R18SC2\n#define OKC_R18SC2 0  // r18 sc2: two block scales per 32-bit word in the skinny decode\n#endif\n"
     "#if OKC_PRMTSC && OKC_R18SC2\n"
     "#define SC2E(word, k16) (((word) & 0x00FF00FFu) * (k16) + 0x5C005C00u)           // (byte 0 | byte 2) * 16 + rebias\n"
     "#define SC2O(word, k16) (__byte_perm((word), 0u, 0x4341u) * (k16) + 0x5C005C00u)  // (byte 1 | byte 3) * 16 + rebias\n"
     "#define SC2M(r, s, odd) ((odd) ? bmul2h((r), (s)) : bmul2l((r), (s)))  // odd chunk: high halves\n"
     "#endif\n", 1),
    # skinny_ring (dynamic and static): MULG / MULG8
    (_R18_SC2_LINE + "#define MULG(r) bmul2((r), sg)\n#define MULG8(r) bmul2((r), sg8)\n#else\n",
     "#if OKC_R18SC2\n" + _R18_SC2_NEW +
     "#define MULG(r) SC2M((r), sg, c & 1)\n#define MULG8(r) SC2M((r), sg8, c & 1)\n#else\n" +
     _R18_SC2_LINE + "#define MULG(r) bmul2((r), sg)\n#define MULG8(r) bmul2((r), sg8)\n#endif\n#else\n", 2),
    # skinny_ring_ws (the TINY / TINY2 / MID loop): R18MUL at its two multiply sites
    (_R18_SC2_LINE + "#else\n" + _R18_SC2_LUT + "#endif\n",
     "#if OKC_R18SC2\n" + _R18_SC2_NEW + "#define R18MUL(r, s) SC2M((r), (s), c & 1)\n#else\n" +
     _R18_SC2_LINE + "#define R18MUL(r, s) bmul2((r), (s))\n#endif\n#else\n" + _R18_SC2_LUT +
     "#define R18MUL(r, s) bmul2((r), (s))\n#endif\n", 1),
    ("          const uint32_t a0 = bmul2(r0, sg), a1 = bmul2(r1, sg8), a2 = bmul2(r2, sg), a3 = bmul2(r3, sg8);\n",
     "          const uint32_t a0 = R18MUL(r0, sg), a1 = R18MUL(r1, sg8), a2 = R18MUL(r2, sg), a3 = R18MUL(r3, sg8);\n", 1),
    ("        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);\n",
     "        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, R18MUL(r0, sg), R18MUL(r1, sg8), R18MUL(r2, sg), R18MUL(r3, sg8), b[2 * st], b[2 * st + 1]);\n", 1),
    ("    float t1[4] = {0.f, 0.f, 0.f, 0.f};  // OKC_SKT 16: the second n-tile's partials\n",
     "#undef R18MUL\n    float t1[4] = {0.f, 0.f, 0.f, 0.f};  // OKC_SKT 16: the second n-tile's partials\n", 1),
]


def _r18_sc2_apply(src, tag):
    for old, new, n in _R18_SC2_HUNKS:
        if src.count(old) != n:
            raise RuntimeError("%s anchor count %d (want %d): %r" % (tag, src.count(old), n, old[:90]))
        src = src.replace(old, new)
    return src


if R18_SC2:
    CUDA_SRC = _r18_sc2_apply(CUDA_SRC, "r18 sc2 main source")
    ALT_SRCS["helper0"] = _r18_sc2_apply(ALT_SRCS["helper0"], "r18 sc2 helper0")
    if R18_SC2_TINY:
        TINY_DEFINES = tuple(TINY_DEFINES) + ("-DOKC_R18SC2=1",)
    TINY2_DEFINES = tuple(TINY2_DEFINES) + ("-DOKC_R18SC2=1",)
    MID_DEFINES = tuple(MID_DEFINES) + ("-DOKC_R18SC2=1",)
# =====================================================================================================================
# r18 lane audit (MoE cross-launch / cross-state correctness), 2026-11-03. Appended block: ONE change, host-side only.
#
# Audit result: every piece of state that survives between kernel_fn calls (skinny pool counters, launch generation,
# grid-barrier counters, doneA credits, the two ss copies; MAINQ's MFIN parity sets and exit counter; ybuf / inter /
# xA / xB) is reset over a FIXED range or written before it is read, so B up / down sequences across all builds, chunked
# calls and interleaved CUDA-graph replays pass (r18/audit/seq.py: 0 problems in 1166 calls x 2 weight packs, both scale
# layouts). The one failure found is cross-STATE, not cross-launch: prepare() records the SC6W eligibility of ITS weights
# in the module global _R10_SC6, the WGS weight copies in state["w"] are packed for it, but kernel_fn picks the WGS build
# (MAINQ / MAIN) from the global at CALL time. With two prepared states alive whose weights differ in eligibility (e.g.
# the generate_weights pack, then a wide-scale pack), a call on the older state runs the other build on the wrong packing
# (r18/audit/two.py, bs256: illegal memory access, sticky: the CUDA context is lost). Not reachable when prepare() runs
# once (the judge's flow). Fix: kernel_fn re-selects the global from the state it is given (state["r10_sc6"], set by
# prepare()). No CUDA change: every build byte-identical; the assignment is host code, outside the captured graph.
# (Apache-2.0 section 4b notice: derived from alygg77/okc-muse-spark-kernels's published source, as the rest of this
# file is.)
R18_AUDIT_SC6STATE = True
_r18a_kernel_parent = kernel_fn


def kernel_fn(data, state):
    global _R10_SC6
    if R18_AUDIT_SC6STATE and "r10_sc6" in state:
        _R10_SC6 = state["r10_sc6"]  # the WGS build follows THIS state's weight packing (prepare() may have run again)
    return _r18a_kernel_parent(data, state)
# =====================================================================================================================
# r18 lane audit (zero local routes), 2026-11-04. Appended block: ONE change, the static WGS MAIN build only.
#
# A call whose topk_ids name no local expert (nj = 0 jobs) HANGS the static WGS build (MAIN_DEFINES: OKC_WGS without
# the queue), at its first launch (r18/audit/zero.py --part static, bs1: watchdog after 60 s). Cause: wgs_range() maps
# cost positions to stages with wgs_stage_at(), which divides by wgs_cost(S.jC[0]); with no jobs S.jC[0] is unset shared
# memory, the cost lookup shifts out of range (cost 0), the unsigned divide returns ~0, and the last CTA gets the range
# [-1, 0): its producers stream stage -1 and its consumers wait for a credit no one posts. Every other build is fine with
# zero (and one) local routes: TINY / TINY2 / MID / MAINQ<f> / MAINQ<t> / chunked, the plain-scale MAINQ and the
# MAIN_FALLBACK (mma.sync, no PRMT) path (zero.py: 0 problems in 3 x 149 calls). kernel_fn never launches the static
# WGS build while R11_Q32 is on (M >= 32 -> MAINQ); with R11_Q32 off it would run M 33..63, and a zero-route call there
# would hang. Fix: with no jobs, every CTA's ranges are empty. Guarded by -DOKC_R18Z0=1, added to MAIN_DEFINES only
# (MAINQ_DEFINES was formed before this block): every other build compiles the same code (SASS compared in r18/audit).
# Host-side alternatives need the route count on the host (a sync; not capturable), so the guard is in the kernel.
# (Apache-2.0 section 4b notice: derived from alygg77/okc-muse-spark-kernels's published source, as the rest of this
# file is.)
R18_AUDIT_Z0 = True
_R18Z0_A = "  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);\n"
_R18Z0_B = ("#if OKC_R18Z0\n  if (nj == 0) { g0 = g1 = 0; return; }  // r18 audit: no local route -> empty ranges (S.jC[0] is unset)\n"
            "#endif\n" + _R18Z0_A)
if R18_AUDIT_Z0:
    for _k in ("r10w",):
        if ALT_SRCS[_k].count(_R18Z0_A) != 1:
            raise RuntimeError("r18 audit Z0 anchor count %d in %s" % (ALT_SRCS[_k].count(_R18Z0_A), _k))
        ALT_SRCS[_k] = ALT_SRCS[_k].replace(_R18Z0_A, _R18Z0_B)
    if CUDA_SRC.count(_R18Z0_A) != 1:
        raise RuntimeError("r18 audit Z0 anchor count %d in CUDA_SRC" % CUDA_SRC.count(_R18Z0_A))
    CUDA_SRC = CUDA_SRC.replace(_R18Z0_A, _R18Z0_B)
    MAIN_DEFINES = tuple(MAIN_DEFINES) + ("-DOKC_R18Z0=1",)
# =====================================================================================================================
# r18 lane main, 2026-11-04. Appended block: the phase-A epilogue zeroes xB's padding token columns (MAINQ only).
#
# OKC_R18ZB -- a job's xB block has npad = 8 ceil(cnt / 8) token columns; the phase-A epilogue wrote only the cnt real
# ones, so the padding columns held whatever earlier launches left there (real activations), and phase B's wgmma
# multiplied them for columns it then discards. Lab finding (r18/main/out/g48.json): the same gather traffic storing
# zeros instead of unit-magnitude data is 5.3 us faster at bs256 (data-dependent power / clocks). With R18ZB the
# epilogue stores 0 into the padding columns of its own unit's columns (every launch, every padded column), so phase
# B multiplies zeros there. Outputs are unchanged (padding columns are never read back). Guarded by -DOKC_R18ZB=1,
# added to MAINQ_DEFINES only.
# (Apache-2.0 section 4b notice: derived from alygg77/okc-muse-spark-kernels's published source, as the rest of this
# file is.)
R18M_ZB = True
_R18M_ZB_HUNKS = [("#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)\n", "#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)\n#ifndef OKC_R18ZB\n#define OKC_R18ZB 0  // r18: phase-A epilogue writes zeros into xB's padding token columns\n#endif\n"),
    ('      if (tk < cnt) {\n        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;\n        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;\n        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),\n                     __float2bfloat16(probe_q(v)));\n      }\n', "#if OKC_R18ZB\n      {  // r18 ZB: the padding token columns of xB get zeros (they held stale rows of earlier launches, real values that\n         // phase B's wgmma multiplied for discarded columns)\n        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;\n        const float v = tk < cnt ? SILU_DIV(gt, 1.f + __expf(-gt)) * up : 0.f;\n        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),\n                     __float2bfloat16(probe_q(v)));\n      }\n#else\n      if (tk < cnt) {\n        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;\n        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;\n        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),\n                     __float2bfloat16(probe_q(v)));\n      }\n#endif\n")]


def _r18m_apply_zb(src, hunks, tag):
    for old, new in hunks:
        if src.count(old) != 1:
            raise RuntimeError("%s anchor count %d (want 1): %r" % (tag, src.count(old), old[:80]))
        src = src.replace(old, new)
    return src


if R18M_ZB:
    ALT_SRCS["r10w"] = _r18m_apply_zb(ALT_SRCS["r10w"], _R18M_ZB_HUNKS, "r18 main ZB")
    MAINQ_DEFINES = tuple(MAINQ_DEFINES) + ("-DOKC_R18ZB=1",)
# =====================================================================================================================
# r18 lane main, 2026-11-04. Appended block (needs blk_lb.py): the WGS queue hands out phase-A items in a heavy / light
# zipper (MAINQ only). Variant A of blk_zip.py (phase A only), the exact code measured as "zip" in r18/main/out/g55.
#
# OKC_R18ZIP = 1 -- the claim counter's ids for phase-A units map through a zipper of job pairs (q, nj - 1 - q),
# alternating one unit of each, pair after pair (fat jobs come first in job order, skinny last). Phase B unchanged.
# A permutation of item ids: same items, same claims, same arithmetic. Guarded by -DOKC_R18ZIP=1, MAINQ_DEFINES only.
# (Apache-2.0 section 4b notice: derived from alygg77/okc-muse-spark-kernels's published source, as the rest of this
# file is.)
R18M_ZIPA = True
_R18M_ZIPA_HUNKS = [("#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)\n", "#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)\n#ifndef OKC_R18ZIP\n#define OKC_R18ZIP 0  // r18: zipper order of the queue's phase-A items (heavy / light jobs interleaved)\n#endif\n"),
    ('__device__ __forceinline__ unsigned wgs_claim(int* c) {', "__device__ __forceinline__ int r18_zip(const Smem& S, int v) {\n  const int nA = S.wq[0];\n  if (v >= nA) {  // OKC_R18ZIP 2: phase B's whole units too, zipped over the jobs whose units are all whole\n    const int u = v - nA, nW = S.wq[1];\n    if (OKC_R18ZIP < 2 || u >= nW) return v;\n    const int nwj = nW >> 4, npb = nwj >> 1;\n    if (u < npb * 32) { const int q = u >> 5, r = u & 31; return nA + ((((r & 1) ? nwj - 1 - q : q) << 4) | (r >> 1)); }\n    if ((nwj & 1) && u < npb * 32 + 16) return nA + ((npb << 4) | (u - npb * 32));\n    return v;\n  }\n  const int nj = nA >> 5, np = nj >> 1;\n  if (v < np * 64) { const int q = v >> 6, r = v & 63; return (((r & 1) ? nj - 1 - q : q) << 5) | (r >> 1); }\n  return (np << 5) | (v - np * 64);  // odd nj: the middle job\n}\n__device__ __forceinline__ unsigned wgs_claim(int* c) {"),
    ('    S.witem[is] = (int)v;\n    mbar_arrive1(S.bars + 12 + is);\n    if ((int)v >= tot) break;\n#if OKC_R18LATE\n#if OKC_R18LATEB\n    const WItem w = wgs_item(S, (int)v);\n', '    const int vp = OKC_R18ZIP ? r18_zip(S, (int)v) : (int)v;\n    S.witem[is] = vp;\n    mbar_arrive1(S.bars + 12 + is);\n    if ((int)v >= tot) break;\n#if OKC_R18LATE\n#if OKC_R18LATEB\n    const WItem w = wgs_item(S, vp);\n')]


def _r18m_apply_zipa(src, hunks, tag):
    for old, new in hunks:
        if src.count(old) != 1:
            raise RuntimeError("%s anchor count %d (want 1): %r" % (tag, src.count(old), old[:80]))
        src = src.replace(old, new)
    return src


if R18M_ZIPA:
    ALT_SRCS["r10w"] = _r18m_apply_zipa(ALT_SRCS["r10w"], _R18M_ZIPA_HUNKS, "r18 main ZIPA")
    MAINQ_DEFINES = tuple(MAINQ_DEFINES) + ("-DOKC_R18ZIP=1",)
# =====================================================================================================================
# r21 lane stack, 2026-11-04. Appended block: ONE change, TINY2 (bs5-8) only, exact.
#
# OKC_R20HP on TINY2 only: lane pipes' port (r18/pipes/r20_hp.py, 973629df) of decode lane tfx's HP, without its MID
# part. In the skinny WS build the helper warp idles until the first phase-A partials arrive; with HP it loads the
# CTA's phase-B norm-weight rows (16 bf16 per B unit, <= 128 units: 4 KB) into smem after the skinny ring at its start,
# so its phase-B epilogue reads them from smem instead of one dependent L2 round trip per unit under the TMA stream.
# Same values, same arithmetic; hpok (nBt <= 128) always holds here, otherwise the epilogue reads p.normw as before.
# Measured by lane pipes (Modal, 4 runs): bs8 pooled -0.23 us (71 / 96 routings), bs16 +0.04 (so MID keeps its code).
# The hunks below are r20_hp.py's, applied to CUDA_SRC (TINY2's source) only; -DOKC_R20HP=1 goes to TINY2_DEFINES
# only. Every other build compiling CUDA_SRC (MAIN, MAIN_FALLBACK) gets byte-identical SASS; helper0 (TINY, MID) is
# untouched.
# (Apache-2.0 section 4b notice: derived from alygg77/okc-muse-spark-kernels's published source, as the rest of this
# file is; HP from decode lane tfx, this project.)
R21_HP2 = True
_R21_HP2_HUNKS = [
    ("  const int gg = lane >> 2, tt = lane & 3;\n  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, nBt) : N;\n",
     "  const int gg = lane >> 2, tt = lane & 3;\n  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, nBt) : N;\n"
     "#if OKC_R20HP == 1\n"
     "  static_assert(OKC_SKT == 8 && !OKC_JPF, \"OKC_R20HP: 4 KB of smem after the skinny ring\");\n"
     "  uint4* nwS = reinterpret_cast<uint4*>(ring + (size_t)OKC_NS * UNIT_BYTES);  // [B unit][2] = its 16 norm-weight rows\n"
     "  const bool hpok = nBt <= 128;\n"
     "  for (int qb = lane >> 1; hpok && qb < nBt; qb += 16) {\n"
     "    const int v = qb < nB1 ? S.wsr[4] + qb : S.wsr[6] + (qb - nB1);\n"
     "    const int rbq = v - (v / RB_B) * RB_B;\n"
     "    nwS[qb * 2 + (lane & 1)] = __ldg(reinterpret_cast<const uint4*>(p.normw + rbq * 16) + (lane & 1));\n"
     "  }\n"
     "  __syncwarp();\n"
     "#endif\n"),
    ("      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);\n",
     "#if OKC_R20HP == 1\n"
     "      const __nv_bfloat16* nwr = hpok ? reinterpret_cast<const __nv_bfloat16*>(nwS + (q - nA) * 2) + gg : p.normw + n0;\n"
     "      const float nw0 = 1.f + __bfloat162float(nwr[0]), nw1 = 1.f + __bfloat162float(nwr[8]);\n"
     "#else\n"
     "      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);\n"
     "#endif\n"),
    ("  if (OKC_TSM && OKC_TINY) return base + xa;  // the tiny builds never use the fat ring\n",
     "#if OKC_R20HP == 1\n  xa += 4096;  // OKC_R20HP: the phase-B norm-weight rows (<= 128 units)\n#endif\n"
     "  if (OKC_TSM && OKC_TINY) return base + xa;  // the tiny builds never use the fat ring\n"),
    ("#define OKC_DEBUG 0\n", "#define OKC_DEBUG 0\n#ifndef OKC_R20HP\n#define OKC_R20HP 0\n#endif\n"),
]


def _r21_apply_hp2(src, hunks, tag):
    for old, new in hunks:
        if src.count(old) != 1:
            raise RuntimeError("%s anchor count %d (want 1): %r" % (tag, src.count(old), old[:80]))
        src = src.replace(old, new)
    return src


if R21_HP2:
    CUDA_SRC = _r21_apply_hp2(CUDA_SRC, _R21_HP2_HUNKS, "r21 stack HP (main source, TINY2)")
    TINY2_DEFINES = tuple(TINY2_DEFINES) + ("-DOKC_R20HP=1",)
# =====================================================================================================================
# r21 lane stack, 2026-11-04. Appended block: ONE change, host side only: M 32..63 (bs32) runs a second MAINQ binary.
#
# R21_Q32 -- the MAINQ build without the GT gather define (and without the bs >= 64 blocks ZB / ZIP when present):
# lane main measured GT vs no GT at bs32 +0.4 us (+0.1..+0.9 over 6 container-packs; decode moeport2 +0.23 at T32)
# while GT pays at bs128 / bs256 (-0.5 / -2.2); ZB measured +0.15 at bs32. A runtime branch inside one binary (GTM)
# lost +0.5 / +1.3 us at bs128 / bs256 to code layout, so this is its own binary: the same r10w source and the same
# MAINQ_DEFINES minus R21_Q32_DROP (taken at call time, so blocks appended later carry over), compiled in prepare()
# beside the other builds (one more parallel load_inline) and launched by kernel_fn for MAINQ_MIN_M <= M <
# R21_Q32_MAX_M. Same scratch, same MFIN protocol (alternating with the M >= 64 binary is the MAINQ<f> / <t>
# alternation the base already has). Every existing build is byte-identical.
# (Apache-2.0 section 4b notice: derived from alygg77/okc-muse-spark-kernels's published source, as the rest of this
# file is.)
R21_Q32 = True
R21_Q32_MAX_M = 64
R21_Q32_DROP = ("-DOKC_R18GT=", "-DOKC_R18ZB=", "-DOKC_R18ZIP=")


def _r21_q32_defines(sfx):
    """the bs32 MAINQ build: MAINQ_DEFINES minus R21_Q32_DROP (+ the PRMT suffix; _ext adds SC6W / MFIN / @r10w)"""
    return tuple(d for d in MAINQ_DEFINES if not d.startswith(R21_Q32_DROP)) + tuple(sfx)


def _r21_q32_use(M, sfx):
    return bool(R21_Q32 and MAINQ_DEFINES and sfx and MAINQ_MIN_M <= M < R21_Q32_MAX_M and M > MID_MAX_M
                and not (WGS32_DEFINES and M <= WGS32_MAX_M) and not (R11_JEH32 and M == 32))


_r21_q32_kernel_parent = kernel_fn


def kernel_fn(data, state):
    """M 32..63: the parent's MAINQ launch on the R21_Q32 binary; every other M: the parent unchanged."""
    x = data["hidden_states"]
    M = x.shape[0]
    sfx = state.get("sfx", ())
    if not _r21_q32_use(M, sfx):
        return _r21_q32_kernel_parent(data, state)
    global _R10_SC6
    if R18_AUDIT_SC6STATE and "r10_sc6" in state:
        _R10_SC6 = state["r10_sc6"]  # (the audit wrapper's state-follow, as on the parent path)
    _bind_context(x)
    cfg = data["config"]
    x = x.contiguous()
    assert cfg["local_start"] == state["lo"] and cfg["local_count"] == state["cnt"]
    ids = data["topk_ids"].to(torch.int32).contiguous()
    if ids.data_ptr() & 15:  # the WGS routing loads topk_ids 16 B at a time (an offset view gets an aligned copy)
        ids = ids.clone()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=x.device)
    ext = _ext(_r21_q32_defines(sfx))
    G = state["grid"]
    for m0 in range(0, M, CHUNK_TOKENS):
        m1 = min(M, m0 + CHUNK_TOKENS)
        ext.okc_run(state["w"], state["scratch"], x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1],
                    state["lo"], state["cnt"], G)
    return out


_r21_q32_prepare_parent = prepare


def prepare(weights):
    """the parent prepare, with the R21_Q32 binary compiled in a thread beside it (same SC6W decision as r10's)"""
    th, errs = None, []
    if R21_Q32 and MAINQ_DEFINES:
        global _R10_SC6
        lo, cnt = LOCAL_START, LOCAL_EXPERTS
        sfs = (weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
        if PRMT_SCALES and _scales_prmt_exact(*sfs):
            _R10_SC6 = bool(R10_SC6W and _r10_sc6_ok(*sfs))
            torch.cuda.get_device_capability()

            def _b():
                try:
                    _ext(_r21_q32_defines(("-DOKC_PRMTSC=1",)))
                except Exception as ex:  # noqa: BLE001  (re-raised below)
                    errs.append(ex)
            th = threading.Thread(target=_b)
            th.start()
    st = _r21_q32_prepare_parent(weights)
    if th is not None:
        th.join()
        if errs:
            raise errs[0]
    return st
# =====================================================================================================================
# r21 lane stack, 2026-11-04. Appended block: ONE change, host side only: M >= R21_SC6P_MIN_M runs MAINQ on plain
# 8-bit block scales even when the weights qualify for SC6W.
#
# R21_SC6P -- SC6W (6-bit scales in the WGS stages, r10) was shipped for every WGS M after a bs128 win together with
# MFIN; since R18 the bs256 MAINQ is decode-bound, where unpacking 6-bit scales costs more than its 2.8 % of bytes
# saves (r18/research/r21_audit_verdicts.md, item 5). prepare() keeps a second WGS weight copy with plain scales
# (state["w_pl"]: +0.9 GB, the same bytes the non-SC6W path already packs) and compiles the plain MAINQ binary (the
# one kernel_fn already runs on weights that do not qualify); kernel_fn launches it with state["w_pl"] for M >=
# R21_SC6P_MIN_M. Every existing build is byte-identical; the plain binary is the shipped wide-scale MAINQ.
# (Apache-2.0 section 4b notice: derived from alygg77/okc-muse-spark-kernels's published source, as the rest of this
# file is.)
R21_SC6P = True
R21_SC6P_MIN_M = 256  # measured: plain scales bs256 -0.86 us (4 / 4 container-packs), bs128 +1.0 (r18/stack STATUS)


def _r21_sc6p_defines(sfx):
    """the plain-scale MAINQ build (what _ext makes of MAINQ_DEFINES on a non-SC6W pack)"""
    return tuple(MAINQ_DEFINES) + tuple(sfx) + ("-DOKC_MFIN=1", "@r10w")


_r21_sc6p_kernel_parent = kernel_fn


def kernel_fn(data, state):
    """M >= R21_SC6P_MIN_M on an SC6W-packed state: the MAINQ launch on plain scales; else the parent unchanged."""
    x = data["hidden_states"]
    M = x.shape[0]
    sfx = state.get("sfx", ())
    if not (R21_SC6P and MAINQ_DEFINES and sfx and M >= R21_SC6P_MIN_M and M >= MAINQ_MIN_M and M > MID_MAX_M
            and state.get("w_pl") is not None and state.get("r10_sc6")):
        return _r21_sc6p_kernel_parent(data, state)
    _bind_context(x)
    cfg = data["config"]
    x = x.contiguous()
    assert cfg["local_start"] == state["lo"] and cfg["local_count"] == state["cnt"]
    ids = data["topk_ids"].to(torch.int32).contiguous()
    if ids.data_ptr() & 15:  # the WGS routing loads topk_ids 16 B at a time (an offset view gets an aligned copy)
        ids = ids.clone()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=x.device)
    ext = _ext(_r21_sc6p_defines(sfx))
    G = state["grid"]
    for m0 in range(0, M, CHUNK_TOKENS):
        m1 = min(M, m0 + CHUNK_TOKENS)
        ext.okc_run(state["w_pl"], state["scratch"], x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1],
                    state["lo"], state["cnt"], G)
    return out


_r21_sc6p_prepare_parent = prepare


def prepare(weights):
    """the parent prepare; on an SC6W-eligible pack also the plain WGS copies and the plain MAINQ binary (in a thread)"""
    th, errs = None, []
    lo, cnt = LOCAL_START, LOCAL_EXPERTS
    sfs = (weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    on = bool(R21_SC6P and MAINQ_DEFINES and R10_SC6W and PRMT_SCALES and _scales_prmt_exact(*sfs) and _r10_sc6_ok(*sfs))
    if on:
        torch.cuda.get_device_capability()

        def _b():
            try:
                _ext(_r21_sc6p_defines(("-DOKC_PRMTSC=1",)))
            except Exception as ex:  # noqa: BLE001  (re-raised below)
                errs.append(ex)
        th = threading.Thread(target=_b)
        th.start()
    st = _r21_sc6p_prepare_parent(weights)
    if th is not None:
        th.join()
        if errs:
            raise errs[0]
    if on and st.get("r10_sc6") and len(st["w"]) == 14:
        dev = weights["w13"].device
        I = weights["w13"].shape[1] // 2
        rb, g = torch.arange(I // 8, device=dev), torch.arange(8, device=dev)
        rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
        rowsB = torch.arange(weights["w2"].shape[1], device=dev)
        st["w_pl"] = list(st["w"][:12]) + [
            torch.cat([_r10_wgs_copy_parent(weights["w13"][e], weights["w13_sf"][e], _kperm_rows(rowsA)) for e in range(lo, lo + cnt)]),
            torch.cat([_r10_wgs_copy_parent(weights["w2"][e], weights["w2_sf"][e], rowsB) for e in range(lo, lo + cnt)])]
        torch.cuda.synchronize()
    return st

# =====================================================================================================================
# r21 lane dq8g (every build that decodes packed E2M1 words; PRMT-scale weights only), 2026-11-04. Appended block:
# ONE change, exact (bit-identical decoded weights).
#
# OKC_R21DQ8 -- an 8-op decode of each 32-bit code word (8 E2M1 weights) instead of DQ7's 9 (5 LOP3 + 2 SHF +
# 2 IMAD.SHL). prepare() stores every DQ7-packed word through a fixed, invertible GF(2) bit map s = C q (each new bit is
# the XOR of 1-3 old bits of the same word; weight-independent), and dq4() then rebuilds DQ7's four bf16x2 registers
# exactly:   a = s * 2, c = s * 8, b = s >> 3 (IMAD.SHL, IMAD.SHL, SHF)
#            r0 = s & M, r1 = c & M, r2 = (a ^ b) & M, t = (a ^ b) & (M >> 5), r3 = t * 32 (4 LOP3 + 1 IMAD.SHL),
# M = 0x81C081C0: 4 LOP3 + 1 SHF on the ALU pipe and 3 IMAD.SHL on the FMA pipe per 8 weights. r2 and t are written as
# two separate lop3.b32 so that the shared a ^ b is not CSE'd into XOR + 2 AND (9 ops again).
# Scope: the define is added by _ext() to every build that carries -DOKC_PRMTSC=1 (TINY / TINY2 / MID / MAIN / MAINQ,
# per family switch below), and prepare() converts the code words only when its weights take the PRMT path
# (state["sfx"]); the LUT builds and MAIN_FALLBACK (non-PRMT-exact scales) keep DQ7 and read unconverted words. The
# conversion is applied to the word producers (_pack_codes: plain / fat / unit copies; _pack_codes_nat: the WGS copies),
# so every byte / word re-layout after them (fat, unit, WGS, SC6W) is unchanged. prepare() checks on the real words that
# the map inverts bitwise and that the new decode equals DQ7's on every word; import checks the map on all 32 unit
# vectors (it is linear, so that covers every word).
# (Layout found by our own search, r18/research/r21_intel_dq8g_search.py; idea from bobrenjc93's public write-up, no
# code taken. Apache-2.0 section 4b notice: derived from alygg77/okc-muse-spark-kernels's published source, as the rest
# of this file is.)
R21_DQ8 = True
# Decode form per build family (0 = off: DQ7 words and decode). The stored layout is the same for every form; the forms
# only choose which left shifts are written as rotates (forced ALU SHF.L.W: their wrapped bits never reach a mask) and
# which as multiplies (ptxas picks IMAD.SHL or SHF): 1 = a, c, r3 multiplies; 2 = a rotate; 3 = a, c rotates; 4 = all;
# 5 = all three as IMAD by multipliers ptxas cannot see (a __constant__ table: IMAD R, R, c[3][..], RZ).
R21_DQ8_SKINNY = 0      # the non-WGS PRMT builds (TINY / TINY2 / MID): _pack_codes words (w[0], w[3], w[8..11]);
                        # off: no form beat DQ7 on all three skinny builds (they share one packing)
R21_DQ8_WGS = 1         # the WGS PRMT builds (MAIN / MAINQ): _pack_codes_nat words (w[12], w[13])
_R21_M = 0x81C081C0
_R21_C = [0x9, 0x12, 0x4000040, 0x4, 0x8, 0x10, 0x40, 0x80, 0x100, 0x10000010, 0x20000040, 0x40000080, 0x800,
          0x10000210, 0x400420, 0x8000, 0x90000, 0x120000, 0x400400, 0x40000, 0x80000, 0x100000, 0x400000, 0x800000,
          0x1000000, 0x101000, 0x402000, 0x804000, 0x8000000, 0x2101000, 0x200000, 0x80000000]  # bit r = par(C[r] & q)


def _r21_inverse(rows):
    """GF(2) inverse of a 32 x 32 bit matrix given as row masks."""
    a = [(rows[r], 1 << r) for r in range(32)]
    for col in range(32):
        piv = next(r for r in range(col, 32) if (a[r][0] >> col) & 1)
        a[col], a[piv] = a[piv], a[col]
        for r in range(32):
            if r != col and (a[r][0] >> col) & 1:
                a[r] = (a[r][0] ^ a[col][0], a[r][1] ^ a[col][1])
    return [a[r][1] for r in range(32)]


def _r21_groups(rows):
    """Row masks -> [(shift d, mask)]: out = XOR_d ((q << d) or (q >> -d)) & mask (one shift + AND + XOR per group)."""
    g = {}
    for r in range(32):
        for j in range(32):
            if (rows[r] >> j) & 1:
                g[r - j] = g.get(r - j, 0) | (1 << r)
    return sorted(g.items())


_R21_CI = _r21_inverse(_R21_C)
_R21_FWD, _R21_INV = _r21_groups(_R21_C), _r21_groups(_R21_CI)


def _r21_dq7_py(q):
    rl = lambda x, n: ((x << n) | (x >> (32 - n))) & 0xFFFFFFFF
    return (q & _R21_M, (q << 4) & _R21_M, rl(q, 10) & _R21_M,
            ((q << 6) & 0x80C080C0) | (rl(q, 14) & 0x01000100))


def _r21_dq8_py(s, form=1):
    rl = lambda x, n: ((x << n) | (x >> (32 - n))) & 0xFFFFFFFF
    a = rl(s, 1) if form >= 2 else (s << 1) & 0xFFFFFFFF
    c = rl(s, 3) if form >= 3 else (s << 3) & 0xFFFFFFFF
    t = (a ^ (s >> 3)) & (_R21_M >> 5)
    return (s & _R21_M, c & _R21_M, (a ^ (s >> 3)) & _R21_M, rl(t, 5) if form >= 4 else (t << 5) & 0xFFFFFFFF)


def _r21_apply_py(groups, q):
    o = 0
    for d, mk in groups:
        o ^= ((q << d) if d >= 0 else (q >> -d)) & mk
    return o & 0xFFFFFFFF


for _j in range(32):  # linear map: the 32 unit vectors prove dq8(C q) == dq7(q) and C^-1 C q == q for every word
    _s = _r21_apply_py(_R21_FWD, 1 << _j)
    if any(_r21_dq8_py(_s, _f) != _r21_dq7_py(1 << _j) for _f in (1, 2, 3, 4)) or _r21_apply_py(_R21_INV, _s) != 1 << _j:
        raise RuntimeError("r21 DQ8G map check failed at bit %d" % _j)


def _r21_lin(q, groups):
    """the bit map on an int64 tensor of 32-bit words (values 0 .. 2^32 - 1)"""
    o = torch.zeros_like(q)
    for d, mk in groups:
        o ^= ((q << d) if d >= 0 else (q >> -d)) & mk
    return o & 0xFFFFFFFF


def _r21_convert(w):
    """int32 DQ7 words -> int32 DQ8G words (same shape), with the bitwise checks on these real words."""
    q = w.to(torch.int64) & 0xFFFFFFFF
    s = _r21_lin(q, _R21_FWD)
    if not torch.equal(_r21_lin(s, _R21_INV), q):
        raise RuntimeError("r21 DQ8G: the stored-word map does not invert on these weights")
    M = _R21_M
    x = ((s << 1) ^ (s >> 3)) & 0xFFFFFFFF
    rl = lambda v, n: ((v << n) | (v >> (32 - n))) & 0xFFFFFFFF
    ok = (torch.equal(s & M, q & M) and torch.equal((s << 3) & M, (q << 4) & M) and torch.equal(x & M, rl(q, 10) & M)
          and torch.equal(((x & (M >> 5)) << 5) & 0xFFFFFFFF, ((q << 6) & 0x80C080C0) | (rl(q, 14) & 0x01000100)))
    if not ok:
        raise RuntimeError("r21 DQ8G: the 8-op decode differs from DQ7 on these weights")
    return torch.where(s >= 2**31, s - 2**32, s).to(torch.int32).view(w.shape)


_R21_ACTIVE = {"skinny": False, "wgs": False}  # set only while prepare() packs (which word producers convert)
_r21_pack_codes_parent = _pack_codes
_r21_pack_codes_nat_parent = _pack_codes_nat


def _pack_codes(codes, rows):
    w = _r21_pack_codes_parent(codes, rows)
    return _r21_convert(w) if _R21_ACTIVE["skinny"] else w


def _pack_codes_nat(codes, rows):
    w = _r21_pack_codes_nat_parent(codes, rows)
    return _r21_convert(w) if _R21_ACTIVE["wgs"] else w


def _r21_on(defines):
    """the DQ8G decode form of this build (0: DQ7) -- PRMT scale builds of an enabled family"""
    if not (R21_DQ8 and DQ7) or "-DOKC_PRMTSC=1" not in defines:
        return 0
    return int(R21_DQ8_WGS if "-DOKC_WGS=1" in defines else R21_DQ8_SKINNY)


_r21_ext_parent = _ext


def _ext(defines=None):
    defines = tuple(MAIN_DEFINES if defines is None else defines)
    form = _r21_on(defines)
    if form and not any(d.startswith("-DOKC_R21DQ8=") for d in defines):
        defines = defines + ("-DOKC_R21DQ8=%d" % form,)
    return _r21_ext_parent(defines)


_r21_prepare_parent = prepare


def prepare(weights):
    lo, cnt = LOCAL_START, LOCAL_EXPERTS
    prmt = bool(PRMT_SCALES and _scales_prmt_exact(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt]))
    on = bool(R21_DQ8 and DQ7 and prmt)
    _R21_ACTIVE["skinny"], _R21_ACTIVE["wgs"] = on and bool(R21_DQ8_SKINNY), on and bool(R21_DQ8_WGS)
    try:
        st = _r21_prepare_parent(weights)
    finally:
        _R21_ACTIVE["skinny"] = _R21_ACTIVE["wgs"] = False
    if ("-DOKC_PRMTSC=1" in tuple(st.get("sfx", ()))) != prmt:
        raise RuntimeError("r21 DQ8G: the PRMT decision differs from the base prepare()")
    st["r21_dq8"] = (int(R21_DQ8_SKINNY) if on else 0, int(R21_DQ8_WGS) if on else 0)
    return st


_R21_DQ8_A = ("__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {\n"
              "  constexpr uint32_t M = 0x81C081C0u;\n")
_R21_DQ8_B = ("#ifndef OKC_R21DQ8\n#define OKC_R21DQ8 0  // r21: DQ8G stored-word layout (prepare() converts the words)\n#endif\n" +
              "#if OKC_R21DQ8 == 5\n__constant__ uint32_t okc_r21k[3] = {2u, 8u, 32u};  // r21 DQ8G form 5: opaque multipliers\n#endif\n" +
              _R21_DQ8_A +
              "#if OKC_R21DQ8\n"
              "  // r21 DQ8G: s = C q_dq7 (GF(2), lossless); 4 LOP3 + 1 SHF + 3 IMAD.SHL give DQ7's four registers exactly\n"
              "  // forms (same stored layout): 1 = the left shifts as multiplies (ptxas: IMAD.SHL or SHF), 2 = a as a rotate\n"
              "  // (forced ALU; bit 0 never reaches a mask), 3 = a and c rotates (bits 0..2 never do), 4 = r3 too (t < 2^27)\n"
              "#if OKC_R21DQ8 == 5\n"
              "  const uint32_t a = q * okc_r21k[0], c = q * okc_r21k[1];\n"
              "#else\n"
              "#if OKC_R21DQ8 >= 2\n"
              "  const uint32_t a = __funnelshift_l(q, q, 1);\n"
              "#else\n"
              "  const uint32_t a = q * 2u;\n"
              "#endif\n"
              "#if OKC_R21DQ8 >= 3\n"
              "  const uint32_t c = __funnelshift_l(q, q, 3);\n"
              "#else\n"
              "  const uint32_t c = q * 8u;\n"
              "#endif\n"
              "#endif\n"
              "  const uint32_t b = q >> 3;\n"
              "  uint32_t t;\n"
              "  r0 = q & M;\n"
              "  r1 = c & M;\n"
              "  asm(\"lop3.b32 %0, %1, %2, %3, 0x28;\" : \"=r\"(r2) : \"r\"(a), \"r\"(b), \"n\"(M));         // (a ^ b) & M\n"
              "  asm(\"lop3.b32 %0, %1, %2, %3, 0x28;\" : \"=r\"(t) : \"r\"(a), \"r\"(b), \"n\"(M >> 5));    // (a ^ b) & (M >> 5)\n"
              "#if OKC_R21DQ8 == 5\n"
              "  r3 = t * okc_r21k[2];\n"
              "#elif OKC_R21DQ8 >= 4\n"
              "  r3 = __funnelshift_l(t, t, 5);\n"
              "#else\n"
              "  r3 = t * 32u;\n"
              "#endif\n"
              "  return;\n"
              "#endif\n")
if R21_DQ8:
    for _k in ["CUDA_SRC"] + sorted(ALT_SRCS):
        _s = CUDA_SRC if _k == "CUDA_SRC" else ALT_SRCS[_k]
        _n = _s.count(_R21_DQ8_A)
        if _n == 0 and _k in ("CUDA_SRC", "helper0", "r10w"):
            raise RuntimeError("r21 DQ8G anchor count 0 in %s (want 1)" % _k)
        if _n not in (0, 1):
            raise RuntimeError("r21 DQ8G anchor count %d in %s (want 1)" % (_n, _k))
        if _n == 1:
            if _k == "CUDA_SRC":
                CUDA_SRC = CUDA_SRC.replace(_R21_DQ8_A, _R21_DQ8_B)
            else:
                ALT_SRCS[_k] = _s.replace(_R21_DQ8_A, _R21_DQ8_B)

# Apache-2.0. Specialize loop bounds for static token counts. Weights, activations and router decisions stay dynamic.
_SHAPE_MODES = {1: "local", 8: "size", 256: "size"}


def _shape_defines(n, sfx):
    if n == 256:
        flags = _r21_sc6p_defines(sfx)
    else:
        flags = tuple(TINY_DEFINES if n == 1 else TINY2_DEFINES) + tuple(sfx)
    return flags + ("@static_tokens_" + str(n),)


for _n, _source in ((1, ALT_SRCS["helper0"]), (8, CUDA_SRC), (256, ALT_SRCS["r10w"])):
    _device, _host = _source.split("}  // namespace okc", 1)
    _device = _device.replace("p.M", str(_n))
    if _n == 1:
        _device = _device.replace("p.nloc", "32").replace("p.lo", "0")
    ALT_SRCS["static_tokens_" + str(_n)] = _device + "}  // namespace okc" + _host


def _shape_eligible(n, state):
    if not state.get("sfx"):
        return False
    if n == 1:
        return state["lo"] == 0 and state["cnt"] == 32
    return n == 8 or (n == 256 and state.get("r10_sc6") and state.get("w_pl") is not None)


_shape_parent_prepare = prepare

def prepare(weights):
    state = _shape_parent_prepare(weights)
    errors = []
    def compile_one(n):
        try:
            _ext(_shape_defines(n, state["sfx"]))
        except Exception as exc:
            errors.append(exc)
    threads = [threading.Thread(target=compile_one, args=(n,)) for n in _SHAPE_MODES if _shape_eligible(n, state)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors:
        raise errors[0]
    return state


_shape_parent_kernel = kernel_fn

def kernel_fn(data, state):
    x = data["hidden_states"]
    n = x.shape[0]
    if n not in _SHAPE_MODES or not _shape_eligible(n, state):
        return _shape_parent_kernel(data, state)
    _bind_context(x)
    cfg = data["config"]
    assert cfg["local_start"] == state["lo"] and cfg["local_count"] == state["cnt"]
    ids = data["topk_ids"].to(torch.int32).contiguous()
    if ids.data_ptr() & 15:
        ids = ids.clone()
    gates = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((n, HIDDEN), dtype=torch.bfloat16, device=x.device)
    grid = _r11_grid(state, R11_TINY_GRID_DROP) if n == 1 else state["grid"]
    weights = state["w_pl"] if n == 256 else state["w"]
    _ext(_shape_defines(n, state["sfx"])).okc_run(weights, state["scratch"], x.contiguous(), ids, gates, out,
                                                  state["lo"], state["cnt"], grid)
    return out

# Apache-2.0. Reuse row zero for unused tensor-core columns. The epilogue stores only valid token rows.
def _fa_activation_source(src, phase):
    start = src.index("__device__ __forceinline__ void load_x_regs")
    end = src.index("\n}", start)
    block = src[start:end]
    anchor = "    const int r = g;\n    if (r < cnt) {"
    assert block.count(anchor) == 1
    replacement = (f"    constexpr bool alias = {phase};\n"
                   "    const int r = alias && g >= cnt ? 0 : g;\n"
                   "    if (alias || r < cnt) {")
    return src[:start] + block.replace(anchor, replacement) + src[end:]

ALT_SRCS["frontier_one"] = _fa_activation_source(ALT_SRCS["static_tokens_1"], "PB")
ALT_SRCS["frontier_sixteen"] = _fa_activation_source(ALT_SRCS["helper0"], "true")
_SHAPE_MODES[16] = "alias"
_fa_parent_defines = _shape_defines
_fa_parent_eligible = _shape_eligible

def _shape_defines(n, sfx):
    if n == 16:
        return tuple(MID_DEFINES) + tuple(sfx) + ("@frontier_sixteen",)
    flags = _fa_parent_defines(n, sfx)
    return flags + ("@frontier_one",) if n == 1 else flags

def _shape_eligible(n, state):
    if n == 16:
        return bool(state.get("sfx"))
    return _fa_parent_eligible(n, state)

# Apache-2.0. At one token, combine the local experts in packed expert order. Normalize each expert separately.
def _frontier_compact(src):
    def once(text, old, new):
        assert text.count(old) == 1
        return text.replace(old, new)
    src = once(src, "  int qvp[8];",
               "  const int jlast=S.njS-1;\n  const int nloc=hasp && jlast>=0 ? S.jS[jlast]+S.jC[jlast] : 0;\n  int qvp[8];")
    src = once(src, "qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;", "qvp[s] = s<nloc ? s : -1;")
    src = once(src, "__ldg(p.topk_w + tkp * 8 + s)", "__ldg(p.topk_w + S.ent[s])")
    start = src.index("    float ssv[8];", src.index("// first item: weights / positions"))
    end = src.index("    __nv_bfloat162 o0", start)
    reduction = """
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    if (nloc == 2 || nloc == 3) {
      const float4 v0 = __ldcg(reinterpret_cast<const float4*>(p.ybuf + col));
      const float4 v1 = __ldcg(reinterpret_cast<const float4*>(p.ybuf + HD + col));
      const float4 v2 = nloc == 3 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + 2 * HD + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float r0 = wvp[0] * rsqrtf(__ldcg(ss_cur()) * (1.f / HD) + 1e-8f);
      const float r1 = wvp[1] * rsqrtf(__ldcg(ss_cur() + 1) * (1.f / HD) + 1e-8f);
      const float r2 = nloc == 3 ? wvp[2] * rsqrtf(__ldcg(ss_cur() + 2) * (1.f / HD) + 1e-8f) : 0.f;
      acc.x = (v0.x * r0 + v1.x * r1) + v2.x * r2;
      acc.y = (v0.y * r0 + v1.y * r1) + v2.y * r2;
      acc.z = (v0.z * r0 + v1.z * r1) + v2.z * r2;
      acc.w = (v0.w * r0 + v1.w * r1) + v2.w * r2;
    } else {
#pragma unroll 1
      for (int s = 0; s < nloc; ++s) {
        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)s * HD + col));
        const float r = __ldg(p.topk_w + S.ent[s]) * rsqrtf(__ldcg(ss_cur() + s) * (1.f / HD) + 1e-8f);
        acc.x += r * v.x; acc.y += r * v.y; acc.z += r * v.z; acc.w += r * v.w;
      }
    }
"""
    return src[:start] + reduction + src[end:]

ALT_SRCS["frontier_one_compact"] = _frontier_compact(ALT_SRCS["frontier_one"])
_fc_parent_defines = _shape_defines

def _shape_defines(n, sfx):
    flags = _fc_parent_defines(n, sfx)
    return flags + ("@frontier_one_compact",) if n == 1 else flags

# Apache-2.0. At one token, every local expert receives the same activation for all of its route slots.
# Fold repeated gate weights into one expert job before computing its projections.
def _c270_replace(src, old, new):
    if src.count(old) != 1:
        raise ValueError("single-token route anchor changed")
    return src.replace(old, new)


def _c270_source(src):
    key="  route(p, S);"
    src=_c270_replace(src,key,r"""
  if(tid<32) {
    const int l=tid&31;
    const int id=l<8 ? __ldg(p.topk_ids+l) : -1;
    const bool local=unsigned(id)<32;
    const unsigned active=__ballot_sync(0xffffffffu,local);
    const unsigned mask=__reduce_or_sync(0xffffffffu, local ? 1u<<(id&31) : 0u);
    const unsigned peers=__match_any_sync(0xffffffffu,id);
    const int j=__popc(mask&((1u<<(id&31))-1));
    const bool duplicate=__popc(active)!=__popc(mask);
    float weight=0.f;
    if (duplicate || COLLECT_WEIGHT) {
      const float own=local ? __ldg(p.topk_w+l) : 0.f;
      if (duplicate) {
#pragma unroll
        for(int k=0;k<8;k++){
          const float v=__shfl_sync(0xffffffffu,own,k);
          if(peers&(1u<<k)) weight+=v;
        }
      } else weight=own;
    }
    if (local && l==__ffs(peers)-1) {
      S.jE[j]=id; S.jS[j]=j; S.jC[j]=1;
      S.ent[j]=l;
      if (duplicate || COLLECT_WEIGHT) S.wc[0][j]=__float_as_int(weight);
    }
    if(l<8) S.pos[l]=local ? j : -1;
    if(l==0){S.njS=__popc(mask); S.njF=0; S.off[0]=duplicate;}
  }
  CTA_SYNC();
""".replace("COLLECT_WEIGHT","1"))
    # Device helper bodies and late finalizer only; the remaining route helpers are not launched.
    a=src.index("__device__ __forceinline__ void load_x_regs")
    b=src.index('  if(tid<32) {',a)
    hot=src[a:b].replace('S.jC[j]','1').replace('S.jS[j]','j').replace('S.jC[pj]','1').replace('S.jS[pj]','pj')
    hot=hot.replace('(S.ent[st + r] >> 3) * HD','0').replace('(S.ent[pj + g] >> 3)','0').replace('(S.ent[j + g] >> 3)','0')
    src=src[:a]+hot+src[b:]
    src=_c270_replace(src,'S.jS[jlast]+S.jC[jlast]','S.njS')
    g="__ldg(p.topk_w + S.ent[s])"
    assert src.count(g)==2
    tmp="__int_as_float(S.wc[0][s])"
    src=src.replace(g,tmp)
    return src


_c270_parent = _shape_defines
_c270_input_tag = [d for d in _c270_parent(1, ("-DOKC_PRMTSC=1",)) if d.startswith("@")][-1][1:]
ALT_SRCS["canonical_one"] = _c270_source(ALT_SRCS[_c270_input_tag])


def _shape_defines(n, sfx):
    flags = _c270_parent(n, sfx)
    return flags + ("@canonical_one",) if n == 1 else flags

# Apache-2.0. Batch-1 skinny projection B uses the lossless 8-instruction code-word layout.
def _down_one_source(src):
    start = src.index(_R21_DQ8_A)
    end = src.index("\n}", start) + 2
    decode = src[start:end].replace("void dq4(", "void dq4phaseb(").replace("OKC_R21DQ8", "1")
    src = src[:end] + "\n" + decode + src[end:]
    start = src.index("__device__ void skinny_ring_ws")
    end = src.index("\n}", start)
    unit = src[start:end]
    call = "dq4(ww[st], r0, r1, r2, r3);"
    if unit.count(call) != 2:
        raise ValueError("skinny unit decode layout changed")
    unit = unit.replace(call, "if (PB) dq4phaseb(ww[st], r0, r1, r2, r3); else " + call)
    return src[:start] + unit + src[end:]


_down_one_parent_flags = _shape_defines
_down_one_key = [s for s in _down_one_parent_flags(1, ("-DOKC_PRMTSC=1",)) if s.startswith("@")][-1][1:]
ALT_SRCS["down_one"] = _down_one_source(ALT_SRCS[_down_one_key])


def _shape_defines(n, sfx):
    flags = _down_one_parent_flags(n, sfx)
    return flags + ("@down_one",) if n == 1 else flags


_down_one_parent_prepare = prepare

def prepare(weights):
    state = _down_one_parent_prepare(weights)
    if not _shape_eligible(1, state):
        return state
    small = list(state["w"])
    tile = small[11].view(torch.uint8).view(-1, 36864).clone()
    for block in tile.split(192):
        dq7 = block[:, :32768].contiguous().view(torch.int32)
        block[:, :32768].copy_(_r21_convert(dq7).view(torch.uint8))
    small[11] = tile.flatten()
    state["down_one_weights"] = small
    return state


_down_one_parent_kernel = kernel_fn

def kernel_fn(data, state):
    if data["hidden_states"].shape[0] == 1:
        if "down_one_weights" in state:
            state = dict(state, w=state["down_one_weights"])
        elif _shape_eligible(1, state):
            # A state prepared by an older file still carries the original B word layout.
            return _shape_parent_kernel(data, state)
    return _down_one_parent_kernel(data, state)

# Apache-2.0. Six-bit scale payload, source and pack helpers.

def _scale6_rep(s,k,v):
    assert s.count(k)==1,(k,s.count(k))
    return s.replace(k,v)

def _scale6_source(src, mode):
    # Shared SRAM slots keep the parent stride; the weight stream alone shrinks.
    s=src
    i=s.index('__device__ __forceinline__ void ring_issue(');j=s.index('\n}',i)
    part=s[i:j];part=_scale6_rep(part,'blk * (size_t)UNIT_BYTES','blk * (size_t)35840')
    assert part.count('"r"(UNIT_BYTES)')==2
    s=s[:i]+part.replace('"r"(UNIT_BYTES)','"r"(35840)')+s[j:]
    i=s.index('const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1)))')
    j=s.index('\n      }',i)
    part=s[i:j];part=_scale6_rep(part,'* (size_t)UNIT_BYTES;','* (size_t)35840;')
    assert part.count('"r"(UNIT_BYTES)')==2
    s=s[:i]+part.replace('"r"(UNIT_BYTES)','"r"(35840)')+s[j:]
    i=s.index('__device__ void skinny_ring_ws(');j=s.index('__device__ __forceinline__ void ws_issue(',i)
    part=s[i:j]
    load='const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);'
    if mode=="low":
        bits="0x3f3f3f3fu"
        last="((a >> 6) & 0x03030303u) | ((b >> 4) & 0x0c0c0c0cu) | ((d >> 2) & 0x30303030u)"
    else:
        bits="0xfcfcfcfcu"
        last="((a & 0x03030303u) << 2) | ((b & 0x03030303u) << 4) | ((d & 0x03030303u) << 6)"
        part=_scale6_rep(part,'const uint32_t k16 = 16u + p.zero;','const uint32_t k16 = 4u + p.zero;')
    part=_scale6_rep(part,load,f"""const uint32_t* words=reinterpret_cast<const uint32_t*>(slot+UNIT_CODES)+96*warp+lane;
    const uint32_t a=words[0], b=words[32], d=words[64];
    const uint4 sc=make_uint4(a&{bits},b&{bits},d&{bits},{last});""")
    s=s[:i]+part+s[j:]
    # Only ws skinny is executed by these variants, and only on PRMT/eligible weights.
    return s.replace("0x5C005C00u", "0x60006000u")

def _scale6_pack(w,mode):
    units=w.view(-1,36864)
    packed=torch.empty((units.shape[0],35840),dtype=torch.uint8,device=w.device)
    for start in range(0,units.shape[0],256):
        segment=units[start:start+256]
        dst=packed[start:start+256]
        dst[:,:32768].copy_(segment[:,:32768])
        dst[:,32768:].copy_(_scale6_fields(segment[:,32768:],mode))
    return packed.flatten()

def _scale6_fields(raw_scales,mode):
    s=raw_scales.reshape(-1,8,32,4,4)
    # Full precondition and round-trip over every byte of BOTH matrices, never lossy fallback.
    v=s-64
    other=v[:,:,:,3,:]
    fields=[]
    for j in range(3):
        payload=(other>>(2*j))&3
        sc=v[:,:,:,j,:]
        fields.append(sc|(payload<<6) if mode=="low" else (sc<<2)|payload)
    pair=torch.stack(fields,dim=2)
    return pair.reshape(raw_scales.shape[0],3072)

# Apache-2.0. Attach lossless six-bit scale packets to the exact selected skinny builds.
_SCALE6_SIZES=(1,8,16)
_scale6_parent_flags=_shape_defines

def _scale6_defs(n,sfx):
    return _scale6_parent_flags(n,sfx)+("@s6_lane_tail_"+str(n),)

for _scale6_n in _SCALE6_SIZES:
    _scale6_flags=_scale6_parent_flags(_scale6_n,("-DOKC_PRMTSC=1",))
    _scale6_key=next(f[1:] for f in reversed(_scale6_flags) if f.startswith("@"))
    ALT_SRCS["s6_lane_tail_"+str(_scale6_n)]=_scale6_source(ALT_SRCS[_scale6_key],"high")

_scale6_parent_prepare=prepare

def prepare(weights):
    state=_scale6_parent_prepare(weights)
    if not (state.get("sfx") and state.get("r10_sc6")):
        return state
    ws=list(state["w"])
    for j in (10,11):
        ws[j]=_scale6_pack(ws[j],"high")
    state["lane_tail6"]=ws
    if "down_one_weights" in state:
        # The down-only DQ8 path optionally supplies different code words for its B stream.
        one=list(ws)
        one[11]=_scale6_pack(state["down_one_weights"][11],"high")
        state["lane_tail6_down_one"]=one
    errors=[]
    def build(n):
        try:
            _ext(_scale6_defs(n,state["sfx"]))
        except Exception as err:
            errors.append(err)
    threads=[threading.Thread(target=build,args=(n,)) for n in _SCALE6_SIZES if _shape_eligible(n,state)]
    for th in threads: th.start()
    for th in threads: th.join()
    if errors: raise errors[0]
    return state

_scale6_parent_kernel=kernel_fn

def kernel_fn(data,state):
    x=data["hidden_states"]
    n=x.shape[0]
    if n not in _SCALE6_SIZES or "lane_tail6" not in state or not _shape_eligible(n,state):
        return _scale6_parent_kernel(data,state)
    _bind_context(x)
    cfg=data["config"]
    assert cfg["local_start"]==state["lo"] and cfg["local_count"]==state["cnt"]
    ids=data["topk_ids"].to(torch.int32).contiguous()
    if ids.data_ptr()&15: ids=ids.clone()
    gates=data["topk_weights"].to(torch.float32).contiguous()
    out=torch.empty((n,HIDDEN),dtype=torch.bfloat16,device=x.device)
    G=_r11_grid(state,R11_TINY_GRID_DROP) if n==1 else state["grid"]
    ws=state.get("lane_tail6_down_one",state["lane_tail6"]) if n==1 else state["lane_tail6"]
    _ext(_scale6_defs(n,state["sfx"])).okc_run(ws,state["scratch"],x.contiguous(),ids,gates,out,state["lo"],state["cnt"],G)
    return out

# Apache-2.0. Retain each routed entry's expert and within-warp position until the job prefix is available.
def _retained_route(src, size):
    begin = src.index("__device__ void route(const Params& p, Smem& S) {")
    end = src.index("\n}", begin) + 2
    route = src[begin:end]
    prefix = route[:route.index("  const int E =")]
    jobs = route[route.index("  if (warp == 0) {"):route.index("  for (int base = i0;", route.index("  if (warp == 0) {"))]
    steps = max(1, (size * 8 + 511) // 512)
    load = f"""
  static_assert(NW == 16, "routing width");
  constexpr int E = {size * 8}, STEPS = {steps};
  const int i0 = warp * 32 * STEPS;
  int experts[STEPS], ranks[STEPS];
#pragma unroll
  for (int k = 0; k < STEPS; ++k) {{
    const int i = i0 + 32 * k + lane;
    const int e = i < E ? __ldg(p.topk_ids + i) - p.lo : -1;
    experts[k] = unsigned(e) < unsigned(p.nloc) ? e : -1;
    if (i < E) S.eid[i] = (signed char)experts[k];
  }}
  S.wc[warp][lane] = 0;
  __syncwarp();
#pragma unroll
  for (int k = 0; k < STEPS; ++k) {{
    const int e = experts[k];
    const unsigned group = __match_any_sync(0xffffffffu, e);
    const int previous = e < 0 ? 0 : S.wc[warp][e];
    ranks[k] = previous + __popc(group & ((1u << lane) - 1u));
    __syncwarp();
    if (e >= 0 && lane == __ffs(group) - 1) S.wc[warp][e] = previous + __popc(group);
    __syncwarp();
  }}
  CTA_SYNC();
"""
    write = """
#pragma unroll
  for (int k = 0; k < STEPS; ++k) {
    const int i = i0 + 32 * k + lane, e = experts[k];
    if (i < E) {
      if (e >= 0) {
        const int q = S.wc[warp][e] + ranks[k];
        S.ent[q] = (short)i;
        S.pos[i] = (short)q;
      } else {
        S.pos[i] = -1;
      }
    }
  }
  CTA_SYNC();
}"""
    return src[:begin] + prefix + load + jobs + write + src[end:]


def _retained_defs(n, sfx):
    if n == 256:
        flags = _shape_defines(n, sfx)
    else:
        flags = _r21_q32_defines(sfx) if n == 32 else tuple(MAINQ_DEFINES) + tuple(sfx)
        flags += ("-DOKC_SC6W=1", "-DOKC_MFIN=1")
    return flags + ("@retained_route_" + str(n),)


for _n in (32, 128, 256):
    _tag = "static_tokens_256" if _n == 256 else "r10w"
    ALT_SRCS["retained_route_" + str(_n)] = _retained_route(ALT_SRCS[_tag], _n)


_retained_parent_prepare = prepare

def prepare(weights):
    state = _retained_parent_prepare(weights)
    if not state.get("r10_sc6") or not state.get("sfx") or state.get("w_pl") is None:
        return state
    errors = []
    def compile_one(n):
        try:
            _ext(_retained_defs(n, state["sfx"]))
        except Exception as exc:
            errors.append(exc)
    threads = [threading.Thread(target=compile_one, args=(n,)) for n in (32, 128, 256)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors:
        raise errors[0]
    state["retained_routing"] = True
    return state


_retained_parent_kernel = kernel_fn

def kernel_fn(data, state):
    x = data["hidden_states"]
    n = x.shape[0]
    if n not in (32, 128, 256) or not state.get("retained_routing"):
        return _retained_parent_kernel(data, state)
    _bind_context(x)
    cfg = data["config"]
    assert cfg["local_start"] == state["lo"] and cfg["local_count"] == state["cnt"]
    ids = data["topk_ids"].to(torch.int32).contiguous()
    if ids.data_ptr() & 15:
        ids = ids.clone()
    gates = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((n, HIDDEN), dtype=torch.bfloat16, device=x.device)
    weights = state["w_pl"] if n == 256 else state["w"]
    _ext(_retained_defs(n, state["sfx"])).okc_run(weights, state["scratch"], x.contiguous(), ids,
                                                  gates, out, state["lo"], state["cnt"], state["grid"])
    return out

# Apache-2.0. Duplicate route slots share the first matching slot within a token.
# Keeping one entry per token and expert preserves the <=8-row invariant of the tiny GEMM.
def _mark_primary_slots(src):
    start = src.index("__device__ void route(const Params& p, Smem& S) {")
    end = src.index("\n}", start) + 2
    route = src[start:end]
    start_loop = "#pragma unroll 8\n  for (int i = tid; i < E; i += NT) {"
    assert route.count(start_loop) == 1
    old = "    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);"
    assert route.count(old) == 1
    # One entry per participating lane for M <= 8 (E <= 64, NT >= 256).
    route = route.replace("  const int i0 =", """#if OKC_TINY && !OKC_SPLIT
  int primary = tid;
#endif
  const int i0 =""")
    route = route.replace(old, """#if OKC_TINY && !OKC_SPLIT
    const unsigned row = 255u << (lane & 24);
    const unsigned matches = __match_any_sync(__activemask(), e) & row;
    primary = (i & ~31) + __ffs(matches) - 1;
    S.eid[i] = (signed char)((primary == i && e >= 0 && e < p.nloc) ? e : -1);
#else
""" + old + """
#endif""")
    assert route.endswith("  CTA_SYNC();\n}")
    route = route[:-1] + """#if OKC_TINY && !OKC_SPLIT
  if (tid < E && tid != primary) S.pos[tid] = S.pos[primary];
#endif
}"""
    return src[:start] + route + src[end:]

CUDA_SRC = _mark_primary_slots(CUDA_SRC)
for _primary_tag in ("helper0", "static_tokens_8", "s6_lane_tail_8"):
    ALT_SRCS[_primary_tag] = _mark_primary_slots(ALT_SRCS[_primary_tag])

# =====================================================================================================================
# r22 lane spec, 2026-11-04. Appended block: ONE change: the bs16 / bs32 / bs128 builds compiled for their static token
# count (and, for a shard of experts 0..31, static shard bounds), as the bs1 / bs8 / bs256 builds above already are.
#
# R22_SPEC -- at M in R22_SPEC, kernel_fn launches the build the parent chain launches there, with its device source's
# "p.M" replaced by the literal M (mode "M"), and also "p.lo" -> 0 and "p.nloc" -> 32 (mode "ML", only when the state's
# shard is lo 0 / cnt 32):
#   bs16 : s6_lane_tail_16 (MID_DEFINES; six-bit lane-tail weights state["lane_tail6"])
#   bs32 : retained_route_32 (the Q32 MAINQ defines + SC6W + MFIN; state["w"])
#   bs128: retained_route_128 (MAINQ_DEFINES + SC6W + MFIN; state["w"])
# Same arguments, scratch, grid and arithmetic: only loop bounds and range tests become constants. Any other M, and any
# state on which the parent would not launch that build (no PRMT scales, no SC6W lane-tail / retained routing, another
# shard, a state prepared by another file), takes the parent kernel_fn unchanged. prepare() compiles the new builds in
# threads started before the parent prepare (eligibility predicted from the same scale tests the parent uses) and
# re-checks eligibility on the state it returns.
# (Apache-2.0 section 4b notice: derived from alygg77/okc-muse-spark-kernels's published source, as the rest of this
# file is.)
R22_SPEC = {16: "M", 128: "M"}


def _r22_parent_defs(n, sfx):
    """the parent chain's build at n tokens on an eligible state"""
    return _scale6_defs(n, sfx) if n == 16 else _retained_defs(n, sfx)


def _r22_parent_tag(n):
    return next(d[1:] for d in reversed(_r22_parent_defs(n, ("-DOKC_PRMTSC=1",))) if d.startswith("@"))


def _r22_source(src, n, shard):
    device, host = src.split("}  // namespace okc", 1)
    device = device.replace("p.M", str(n))
    if shard:
        device = device.replace("p.nloc", "32").replace("p.lo", "0")
    return device + "}  // namespace okc" + host


def _r22_tag(n, mode):
    return "r22_static_%d_%s" % (n, mode.lower())


def _r22_defs(n, sfx):
    return _r22_parent_defs(n, sfx) + ("@" + _r22_tag(n, R22_SPEC[n]),)


for _n, _mode in R22_SPEC.items():
    ALT_SRCS[_r22_tag(_n, _mode)] = _r22_source(ALT_SRCS[_r22_parent_tag(_n)], _n, _mode == "ML")


def _r22_eligible(n, state):
    if n not in R22_SPEC or not state.get("sfx"):
        return False
    if R22_SPEC[n] == "ML" and (state["lo"] != 0 or state["cnt"] != 32):
        return False
    if n == 16:
        return "lane_tail6" in state and _shape_eligible(16, state)
    return bool(state.get("retained_routing"))


_r22_parent_prepare = prepare


def prepare(weights):
    lo, cnt = LOCAL_START, LOCAL_EXPERTS
    sfs = (weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    early = bool(R22_SPEC and PRMT_SCALES and R10_SC6W and _scales_prmt_exact(*sfs) and _r10_sc6_ok(*sfs))
    errors, threads = [], []

    def build(n):
        try:
            _ext(_r22_defs(n, ("-DOKC_PRMTSC=1",)))
        except Exception as exc:  # noqa: BLE001  (re-raised below)
            errors.append(exc)
    if early:
        torch.cuda.get_device_capability()
        threads = [threading.Thread(target=build, args=(n,)) for n in R22_SPEC
                   if R22_SPEC[n] != "ML" or (lo == 0 and cnt == 32)]
        for th in threads:
            th.start()
    try:
        state = _r22_parent_prepare(weights)
    finally:
        for th in threads:
            th.join()
    if errors:
        raise errors[0]
    ready = tuple(n for n in R22_SPEC if _r22_eligible(n, state))
    for n in ready:
        _ext(_r22_defs(n, state["sfx"]))  # (built above; compiles here only if the early prediction missed)
    state["r22_static"] = ready
    return state


_r22_parent_kernel = kernel_fn


def kernel_fn(data, state):
    x = data["hidden_states"]
    n = x.shape[0]
    if n not in state.get("r22_static", ()) or not _r22_eligible(n, state):
        return _r22_parent_kernel(data, state)
    _bind_context(x)
    cfg = data["config"]
    assert cfg["local_start"] == state["lo"] and cfg["local_count"] == state["cnt"]
    ids = data["topk_ids"].to(torch.int32).contiguous()
    if ids.data_ptr() & 15:
        ids = ids.clone()
    gates = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((n, HIDDEN), dtype=torch.bfloat16, device=x.device)
    weights = state["lane_tail6"] if n == 16 else state["w"]
    _ext(_r22_defs(n, state["sfx"])).okc_run(weights, state["scratch"], x.contiguous(), ids, gates, out,
                                              state["lo"], state["cnt"], state["grid"])
    return out

# =====================================================================================================================
# r24 lane integ, 2026-11-04. Appended block: ONE integrated per-shape dispatch on top of r22_spec.py. It combines the
# round-23 lane blocks (r18/r23/blk_{one,small,b32,large}.py) with the exact native-scale-operand layouts of
# reports/moe_rebuild/candidate.py (code copied below; that file is not imported). One new build per scored M:
#   bs1  : r23 one -- the parent's M == 1 build (s6_lane_tail_1) with R23_ONE knobs (OKC_R18SC2=1) on 128 CTAs.
#   bs8  : r23 small -- TINY2 flags on the helper0 source (static 8 tokens, HP hunks, primary slots) + WSH0 / R18MBAL /
#          TSM / UWARP.
#   bs16 : the r22 static-16 MID build on the XOR-tail native scale-pair source (six-bit offsets stored in the BF16
#          operand's bit positions; weights state["native_scale_pairs"]) + r23 small's -DOKC_WSNR=4 -DOKC_WSBLK=1.
#   bs32 : r23 b32's source (retained route, OKC_GATHB 3, static p.M / p.lo / p.nloc) on the compact native WGS scale
#          layout (weights state["native_wgs_compact"]), the parent's Q32 MAINQ flags + SC6W + MFIN.
#   bs128: the r22 static-128 MAINQ build on the compact native WGS scale layout, with -DOKC_R18ZIP=2.
#   bs256: the parent's retained-route plain-scale build (state["w_pl"]) with -DOKC_R18ZIP=2 (r23 large).
# Every layout is a lossless permutation / GF(2) recoding of the parent's six-bit scale fields (each packer checks the
# full round trip on the device during prepare and raises otherwise); code bytes are copied unchanged; ZIP=2 changes
# only the claim order. Any other M, and any state on which the parent would not launch the build these replace (no
# PRMT scales / SC6W / retained routing / another shard), takes the parent kernel_fn unchanged.
#
# prepare(): the six builds compile in threads started before the parent prepare (eligibility predicted from the same
# scale tests the parent uses). INTEG_SKIP_SUPERSEDED: while the parent prepare runs on such a pack, the parent builds
# that kernel_fn can launch only at a scored M that this block takes over (static_tokens_1/8/16/256, s6_lane_tail_1/8/
# 16, retained_route_32/128/256, r22_static_16/128) are not compiled; after the parent prepare, the ones whose M this
# block does not take on the returned state are compiled before prepare() returns (so every launchable build is built
# inside prepare). _ext() outside prepare() is unchanged (it compiles on first use, as before).
# (Apache-2.0 section 4b notice: derived from alygg77/okc-muse-spark-kernels's published source, as the rest of this
# file is; native scale layouts from this project's reports/moe_rebuild candidate.)
INTEG_SHAPES = (1, 8, 16, 32, 128, 256)
INTEG_SKIP_SUPERSEDED = True

# ----------------------------------------------------------------------------------- bs1 (r18/r23/blk_one.py, as is)
R23_ONE = {"OKC_R18SC2": 1}
R23_ONE_GRID = 128

_R23O_ROT_A = "#define TIDX ((int)((threadIdx.x + NT) % NTL))\n"
_R23O_ROT_B = ("#ifndef OKC_R23ROT\n#define OKC_R23ROT NT  // r23 one: OKC_WSH0 role rotation (threads, a multiple of 32)\n"
               "#endif\n#define TIDX ((int)((threadIdx.x + (OKC_R23ROT)) % NTL))\n")
_R23O_KNOBS = ("#ifndef OKC_R23DSL\n#define OKC_R23DSL 64  // r23 one: phase-B doneA poll sleep (ns, 0 = spin)\n#endif\n"
               "#ifndef OKC_R23BSL\n#define OKC_R23BSL 64  // r23 one: grid barrier poll sleep (ns, 0 = spin)\n#endif\n"
               "#define R23_SLEEP(n) do { if ((n) > 0) __nanosleep(n); } while (0)\n")
_R23O_DSL_A = "        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }\n"
_R23O_DSL_B = "        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) R23_SLEEP(OKC_R23DSL); }\n"
_R23O_BSL_A = "    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);\n"
_R23O_BSL_B = "    while (ld_acquire(bc) < (int)gridDim.x) R23_SLEEP(OKC_R23BSL);\n"


def _r23o_source(src):
    def once(s, a, b):
        if s.count(a) != 1:
            raise RuntimeError("r23 one: anchor count %d (want 1): %r" % (s.count(a), a[:60]))
        return s.replace(a, b)
    src = once(src, _R23O_ROT_A, _R23O_ROT_B)
    src = once(src, "#define TIDX ((int)threadIdx.x)\n#endif\n", "#define TIDX ((int)threadIdx.x)\n#endif\n" + _R23O_KNOBS)
    i = src.index("__device__ void skinny_ring_ws(")
    k = src.index("__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, unsigned char* ring) {", i)
    src = src[:i] + once(src[i:k], _R23O_DSL_A, _R23O_DSL_B) + src[k:]
    return once(src, _R23O_BSL_A, _R23O_BSL_B)


ALT_SRCS["r23_one"] = _r23o_source(ALT_SRCS["s6_lane_tail_1"])


def _r23o_defs(sfx, knobs=None):
    """the parent's M == 1 build tuple with the knobs replaced / added, on the r23_one source"""
    knobs = R23_ONE if knobs is None else knobs
    keep = tuple(d for d in _scale6_defs(1, sfx) if not (d.startswith("-D") and d[2:].split("=", 1)[0] in knobs))
    return keep + tuple("-D%s=%s" % (k, knobs[k]) for k in sorted(knobs)) + ("@r23_one",)


def _r23o_grid(state):
    G = _r11_grid(state, R11_TINY_GRID_DROP)
    return R23_ONE_GRID if 0 < R23_ONE_GRID <= state["grid"] else G


# --------------------------------------------------------------------- bs8 (r18/r23/blk_small.py, its bs8 part only)
R23S = {8: {"OKC_WSH0": 1, "OKC_R18MBAL": 1, "OKC_TSM": 1, "OKC_UWARP": 1}, 16: {"OKC_WSNR": 4, "OKC_WSBLK": 1}}

ALT_SRCS["r23s_tiny2_h0_8"] = _mark_primary_slots(_r22_source(
    _r21_apply_hp2(ALT_SRCS["s6_lane_tail_16"], _R21_HP2_HUNKS, "r23 small HP (helper0 source, bs8)"), 8, False))


def _integ_knobs(defs, knobs):
    """defs with the -D knobs replaced / added (knobs in R23S order), tags kept last in their order"""
    plain = [d for d in defs if not d.startswith("@") and d.split("=")[0][2:] not in knobs]
    return tuple(plain) + tuple("-D%s=%d" % kv for kv in knobs.items()) + tuple(d for d in defs if d.startswith("@"))


# ------------------------------------------------- native scale operands (reports/moe_rebuild/candidate.py, copied)
_native_PAIR_MASK = 0x03F003F0
_native_PAIR_BIAS = 0x60006000

_native_CUDA_HELPER = r'''
// Exact six-bit offsets -> the parent's scale * 2^64 BF16 operands.
#if !OKC_PRMTSC
#error "direct_scale_pairs requires PRMT-exact six-bit scale eligibility"
#endif
__device__ __forceinline__ uint32_t direct_scale_pair(int c, uint32_t a, uint32_t b, uint32_t d) {
  constexpr uint32_t M = 0x03f003f0u, B = 0x60006000u;
  uint32_t r;
  if (c < 6) {
    const uint32_t w = c < 2 ? a : c < 4 ? b : d;
    const uint32_t v = (c & 1) ? w >> 6 : w;
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(r) : "r"(v), "n"(M), "n"(B));
  } else {
    const uint32_t x = c == 6 ? (a & 0x000f000fu) * 16u : (b & 0x000c000cu) * 4u;
    const uint32_t y = c == 6 ? (b & 0x00030003u) * 256u : (d & 0x000f000fu) * 64u;
    asm("lop3.b32 %0, %1, %2, %3, 0xfe;" : "=r"(r) : "r"(x), "r"(y), "n"(B));
  }
  return r;
}
'''


def _native_source(src):
    """Patch the exact release's s6_lane_tail_{1,8,16} CUDA _native_source."""
    begin = src.index('__device__ void skinny_ring_ws(')
    end = src.index('__device__ __forceinline__ void ws_issue(', begin)
    unit = src[begin:end]
    old = '''    const uint32_t a=words[0], b=words[32], d=words[64];
    const uint4 sc=make_uint4(a&0xfcfcfcfcu,b&0xfcfcfcfcu,d&0xfcfcfcfcu,((a & 0x03030303u) << 2) | ((b & 0x03030303u) << 4) | ((d & 0x03030303u) << 6));'''
    assert unit.count(old) == 1, 'expected current high-tail six-bit loader'
    unit = unit.replace(old, '    const uint32_t sp0=words[0], sp1=words[32], sp2=words[64];')
    a = unit.index('#if OKC_PRMTSC\n      const uint32_t swd =')
    b = unit.index('      const uint32_t ww[4]', a)
    unit = unit[:a] + '      const uint32_t sgp = direct_scale_pair(c, sp0, sp1, sp2);\n' + unit[b:]
    for i in range(4):
        old = f'R18MUL(r{i}, ' + ('sg8)' if i & 1 else 'sg)')
        assert unit.count(old) == 2, (old, unit.count(old))
        unit = unit.replace(old, f'bmul2{"h" if i & 1 else "l"}(r{i}, sgp)')
    unit = unit.replace('#undef R18MUL\n', '')
    assert 'R18MUL(' not in unit
    # The template declaration is immediately before begin; helper must precede it.
    decl = src.rfind('template <', 0, begin)
    assert src[decl:begin].strip() == 'template <bool PB>'
    return src[:decl] + _native_CUDA_HELPER + '\n' + src[decl:begin] + unit + src[end:]


def _native_pack(w, chunk_units=192):
    """Repack existing high-tail compact units, preserving every code byte."""
    import torch
    if w.dtype != torch.uint8 or w.numel() % 35840:
        raise ValueError('expected flat uint8 high-tail six-bit units of35840bytes')
    units = w.reshape(-1, 35840)
    out = torch.empty_like(units)
    for start in range(0, len(units), chunk_units):
        old = units[start:start+chunk_units]
        dst = out[start:start+chunk_units]
        raw = old[:, 32768:].reshape(-1, 8, 3, 32, 4).permute(0, 1, 3, 2, 4).to(torch.int64)
        front = raw >> 2
        tail = (raw[..., 0, :] & 3) | ((raw[..., 1, :] & 3) << 2) | ((raw[..., 2, :] & 3) << 4)
        v = torch.cat((front, tail.unsqueeze(-2)), dim=-2).reshape(-1, 8, 32, 16)
        p = v[..., 0::2] | (v[..., 1::2] << 16)
        a = (p[..., 0] << 4) | (p[..., 1] << 10) | (p[..., 6] & 0x000F000F)
        b = (p[..., 2] << 4) | (p[..., 3] << 10) | ((p[..., 6] >> 4) & 0x00030003) | ((p[..., 7] & 0x00030003) << 2)
        d = (p[..., 4] << 4) | (p[..., 5] << 10) | ((p[..., 7] >> 2) & 0x000F000F)
        words = torch.stack((a, b, d), dim=2).to(torch.int32).contiguous()
        # Full on-device inverse on actual packed scale fields; sync only in preparation.
        pairs = []
        for x in (a, b, d):
            pairs.extend([(x & _native_PAIR_MASK) | _native_PAIR_BIAS, ((x >> 6) & _native_PAIR_MASK) | _native_PAIR_BIAS])
        pairs.extend([((a & 0x000F000F) << 4) | ((b & 0x00030003) << 8) | _native_PAIR_BIAS,
                      ((b & 0x000C000C) << 2) | ((d & 0x000F000F) << 6) | _native_PAIR_BIAS])
        decoded = torch.stack(pairs, dim=-1)
        expected = ((v[..., 0::2] << 4) + 0x6000) | (((v[..., 1::2] << 4) + 0x6000) << 16)
        if not torch.equal(decoded, expected):
            raise RuntimeError('direct scale-pair round trip failed')
        dst[:, :32768].copy_(old[:, :32768])
        dst[:, 32768:].copy_(words.view(torch.uint8).reshape(len(old), 3072))
    return out.flatten()


_native_xor_CUDA_HELPER = r'''
// Exact GF(2) scale packet; cross-half contamination cancelled offline.
#if !OKC_PRMTSC
#error "direct_scale_pairs requires PRMT-exact six-bit scale eligibility"
#endif
__device__ __forceinline__ uint32_t direct_scale_pair(int c, uint32_t a, uint32_t b, uint32_t d) {
  constexpr uint32_t M = 0x03f003f0u, B = 0x60006000u;
  uint32_t r;
  if (c < 6) {
    const uint32_t w = c < 2 ? a : c < 4 ? b : d;
    const uint32_t v = (c & 1) ? w >> 6 : w;
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(r) : "r"(v), "n"(M), "n"(B));
  } else if (c == 6) {
    const uint32_t b4 = b * 16u;
    uint32_t t;
    asm("lop3.b32 %0, %1, %2, %3, 0x28;" : "=r"(t) : "r"(a), "r"(b4), "n"(0x003f003fu));
    r = t * 16u + B;
  } else {
    const uint32_t d4 = d * 16u;
    uint32_t t;
    asm("lop3.b32 %0, %1, %2, %3, 0x28;" : "=r"(t) : "r"(b), "r"(d4), "n"(0x00fc00fcu));
    r = t * 4u + B;
  }
  return r;
}
'''


def _native_xor_source(src):
    out = _native_source(src)
    assert out.count(_native_CUDA_HELPER) == 1
    return out.replace(_native_CUDA_HELPER, _native_xor_CUDA_HELPER)


def _native_xor_pack(w, chunk_units=192):
    """The frozen packer's new allocation, then a checked XOR of spare bits."""
    import torch
    packed = _native_pack(w, chunk_units=chunk_units)
    units = packed.reshape(-1, 35840)
    for start in range(0, len(units), chunk_units):
        dst = units[start:start+chunk_units]
        old = dst[:, 32768:].contiguous().view(torch.int32).reshape(-1, 8, 3, 32).to(torch.int64) & 0xffffffff
        a, b, d = old[:, :, 0, :], old[:, :, 1, :], old[:, :, 2, :]
        p0, p2, p3, p5 = (a >> 4) & 0x003F003F, (b >> 4) & 0x003F003F, (b >> 10) & 0x003F003F, (d >> 10) & 0x003F003F
        aa = a ^ ((p3 << 14) & 0x000F000F)
        bb = b ^ (p0 & 0x00030003) ^ (((p5 << 12) & 0x00030003) << 2)
        dd = d ^ (p2 & 0x000F000F)
        old6 = ((a & 0x000F000F) << 4) | ((b & 0x00030003) << 8) | _native_PAIR_BIAS
        old7 = ((b & 0x000C000C) << 2) | ((d & 0x000F000F) << 6) | _native_PAIR_BIAS
        new6 = ((aa ^ (bb << 4)) & 0x003F003F) * 16 + _native_PAIR_BIAS
        new7 = ((bb ^ (dd << 4)) & 0x00FC00FC) * 4 + _native_PAIR_BIAS
        if not (torch.equal(old6, new6) and torch.equal(old7, new7)):
            raise RuntimeError('XOR scale-tail round trip failed')
        if not torch.equal(old & 0xFFF0FFF0, torch.stack((aa, bb, dd), dim=2) & 0xFFF0FFF0):
            raise RuntimeError('XOR tail altered a fast scale pair')
        words = torch.stack((aa, bb, dd), dim=2).to(torch.int32).contiguous()
        dst[:, 32768:].copy_(words.view(torch.uint8).reshape(len(dst), 3072))
    return packed


_nwg_MASK = 0x03F003F0
_nwg_BIAS = 0x60006000

_nwg_CUDA_HELPER = r'''
// Each source packet contains the same exact 6-bit offsets as the parent.
__device__ __forceinline__ uint32_t native_wgs_pair(uint32_t word, int odd) {
  uint32_t out;
  const uint32_t value = odd ? word >> 6 : word;
  asm("lop3.b32 %0, %1, %2, %3, 0xea;"
      : "=r"(out) : "r"(value), "n"(0x03f003f0u), "n"(0x60006000u));
  return out;
}
'''


def _nwg_source(src, compact=False):
    begin = src.index('__device__ __forceinline__ void wgs_seg(')
    end = src.index('template <bool PB>\n__device__ __forceinline__ void wgs_phase(', begin)
    unit = src[begin:end]
    if compact:
        a = unit.index('    uint32_t sgs[4];')
        b = unit.index('#else\n    const uint2 scs', a)
        unit = unit[:a] + r'''    uint32_t sgs[4];
    {
      const int tt = wp * 32 + lane;
      const uint32_t W = *reinterpret_cast<const uint32_t*>(pc + 8192 + tt * 4);
      const uint32_t H = static_cast<uint32_t>(*reinterpret_cast<const unsigned short*>(pc + 8192 + 512 + tt * 2));
      const uint32_t Q = __byte_perm(H, 0u, 0x4140u);
      const uint32_t Q2 = Q >> 2;
      uint32_t T;
      asm("lop3.b32 %0, %1, %2, %3, 0x28;"
          : "=r"(T) : "r"(W), "r"(Q2), "n"(0x003f003fu));
      sgs[0] = native_wgs_pair(W, 0);
      sgs[1] = native_wgs_pair(W, 1);
      sgs[2] = T * 16u + 0x60006000u;
      sgs[3] = (Q & 0x003f003fu) * 16u + 0x60006000u;
    }
''' + unit[b:]
    else:
        old = '''          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;'''
        assert unit.count(old) == 1
        unit = unit.replace(old, '''          const uint32_t sgp = native_wgs_pair(js < 2 ? scg.x : scg.y, js & 1);''')
    decl = src.rfind('template <', 0, begin)
    assert src[decl:begin].strip() == 'template <bool PB, int NTT>'
    return src[:decl] + _nwg_CUDA_HELPER + '\n' + src[decl:begin] + unit + src[end:]


def _nwg_pack(w, compact=False, chunk_pieces=256):
    """Repack existing WGS scales; all input/code bytes remain unchanged."""
    import torch
    size = 8960 if compact else 9216
    if w.dtype != torch.uint8 or w.numel() % size:
        raise ValueError('unexpected WGS packed tensor')
    units = w.reshape(-1, size)
    out = torch.empty_like(units)
    for start in range(0, len(units), chunk_pieces):
        old = units[start:start+chunk_pieces]
        dst = out[start:start+chunk_pieces]
        if compact:
            wb = old[:, 8192:8704].reshape(-1, 128, 4).to(torch.int64)
            hb = old[:, 8704:].reshape(-1, 128, 2).to(torch.int64)
            front = torch.cat((wb >> 2, hb >> 2), dim=-1)
            v6 = (wb[..., 0] & 3) | ((wb[..., 1] & 3) << 2) | ((wb[..., 2] & 3) << 4)
            v7 = (wb[..., 3] & 3) | ((hb[..., 0] & 3) << 2) | ((hb[..., 1] & 3) << 4)
            v = torch.cat((front, torch.stack((v6, v7), dim=-1)), dim=-1)
        else:
            v = old[:, 8192:].reshape(-1, 128, 8).to(torch.int64) - 0x40
            if bool(((v < 0) | (v > 63)).any()):
                raise ValueError('positive-normal six-bit scales required')
        p = v[..., 0::2] | (v[..., 1::2] << 16)
        a = (p[..., 0] << 4) | (p[..., 1] << 10)
        if compact:
            a |= (p[..., 2] ^ (p[..., 3] >> 2)) & 0x000F000F
            h0 = v[..., 6] | ((((v[..., 4] >> 4) ^ v[..., 0]) & 3) << 6)
            h1 = v[..., 7] | ((((v[..., 5] >> 4) ^ v[..., 1]) & 3) << 6)
            h = h0 | (h1 << 8)
            q = h0 | (h1 << 16)
            decoded = torch.stack(((a & _nwg_MASK) | _nwg_BIAS, ((a >> 6) & _nwg_MASK) | _nwg_BIAS,
                                   (((a ^ (q >> 2)) & 0x003F003F) << 4) | _nwg_BIAS,
                                   ((q & 0x003F003F) << 4) | _nwg_BIAS), dim=-1)
            packed = torch.cat((a.to(torch.int32).contiguous().view(torch.uint8).reshape(len(old), 512),
                                h.to(torch.int16).contiguous().view(torch.uint8).reshape(len(old), 256)), dim=-1)
        else:
            b = (p[..., 2] << 4) | (p[..., 3] << 10)
            decoded = torch.stack(((a & _nwg_MASK) | _nwg_BIAS, ((a >> 6) & _nwg_MASK) | _nwg_BIAS,
                                   (b & _nwg_MASK) | _nwg_BIAS, ((b >> 6) & _nwg_MASK) | _nwg_BIAS), dim=-1)
            packed = torch.stack((a, b), dim=-1).to(torch.int32).contiguous().view(torch.uint8).reshape(len(old), 1024)
        expected = ((v[..., 0::2] << 4) + 0x6000) | (((v[..., 1::2] << 4) + 0x6000) << 16)
        if not torch.equal(decoded, expected):
            raise RuntimeError('native WGS scale roundtrip failed')
        dst[:, :8192].copy_(old[:, :8192])
        dst[:, 8192:].copy_(packed)
    return out.flatten()


# ------------------------------------------------------------------------------------ bs16 / bs32 / bs128 sources
def _integ_static(src, n, shard):
    """r22 / r23 b32 static rewrite: p.M -> n (and p.lo -> 0, p.nloc -> 32), device code only"""
    device, host = src.split("}  // namespace okc", 1)
    device = device.replace("p.M", str(n))
    if shard:
        device = device.replace("p.nloc", "32").replace("p.lo", "0")
    return device + "}  // namespace okc" + host


def _integ_gathb(src, val):
    head = "#define OKC_GATHB "
    if src.count(head) != 1:
        raise RuntimeError("integ: OKC_GATHB anchor")
    i = src.index(head)
    j = src.index("\n", i)
    return src[:i] + "#define OKC_GATHB %d  // r23 b32" % val + src[j:]


ALT_SRCS["integ_xor16"] = _native_xor_source(ALT_SRCS[_r22_tag(16, "M")])
ALT_SRCS["integ_wgs32"] = _nwg_source(_integ_static(_integ_gathb(ALT_SRCS["retained_route_32"], 3), 32, True),
                                      compact=True)
ALT_SRCS["integ_wgs128"] = _nwg_source(ALT_SRCS[_r22_tag(128, "M")], compact=True)


def _integ_zip2(defs):
    out = [x for x in defs if not x.startswith("-DOKC_R18ZIP=")]
    out.insert(next(i for i, x in enumerate(out) if x.startswith("@")), "-DOKC_R18ZIP=2")
    return tuple(out)


_INTEG_DEFS = {}


def _integ_defs(n, sfx):
    """the define tuple kernel_fn launches at M == n on an eligible state (memoized: pure function of n, sfx)"""
    key = (n, tuple(sfx))
    if key not in _INTEG_DEFS:
        _INTEG_DEFS[key] = _integ_defs_make(n, key[1])
    return _INTEG_DEFS[key]


def _integ_defs_make(n, sfx):
    if n == 1:
        return _r23o_defs(sfx)
    if n == 8:
        return _integ_knobs(_scale6_defs(8, sfx), R23S[8]) + ("@r23s_tiny2_h0_8",)
    if n == 16:
        return _integ_knobs(_r22_defs(16, sfx), R23S[16]) + ("@integ_xor16",)
    if n == 32:
        return tuple(_r21_q32_defines(sfx)) + ("-DOKC_SC6W=1", "-DOKC_MFIN=1", "@integ_wgs32")
    if n == 128:
        return _integ_zip2(_r22_defs(128, sfx)) + ("@integ_wgs128",)
    if n == 256:
        return _integ_zip2(_retained_defs(256, sfx))
    raise ValueError("integ: no build at M %d" % n)


def _integ_superseded(sfx):
    """per M, the parent builds kernel_fn launches only at that M (now taken by _integ_defs on an eligible state)"""
    return {1: (_shape_defines(1, sfx), _scale6_defs(1, sfx)),
            8: (_shape_defines(8, sfx), _scale6_defs(8, sfx)),
            16: (_shape_defines(16, sfx), _scale6_defs(16, sfx), _r22_defs(16, sfx)),
            32: (_retained_defs(32, sfx),),
            128: (_retained_defs(128, sfx), _r22_defs(128, sfx)),
            256: (_shape_defines(256, sfx), _retained_defs(256, sfx))}


def _integ_eligible(n, state):
    """the parent launches the build _integ_defs(n) replaces, and this block's weights for it exist"""
    if n not in INTEG_SHAPES or not state.get("sfx"):
        return False
    if n == 1:
        return "lane_tail6_down_one" in state and _shape_eligible(1, state)
    if n == 8:
        return "lane_tail6" in state and _shape_eligible(8, state)
    if n == 16:
        return ("native_scale_pairs" in state and 16 in state.get("r22_static", ()) and _r22_eligible(16, state))
    if not state.get("retained_routing"):
        return False
    if n == 32:
        return "native_wgs_compact" in state and state["lo"] == 0 and state["cnt"] == 32
    if n == 128:
        return "native_wgs_compact" in state and 128 in state.get("r22_static", ()) and _r22_eligible(128, state)
    return _shape_eligible(256, state)


def _integ_early(lo, cnt, sfs):
    """predicted (from the parent's own scale tests) M set this block takes on this pack"""
    if not (PRMT_SCALES and R10_SC6W and _scales_prmt_exact(*sfs) and _r10_sc6_ok(*sfs)):
        return ()
    shard = lo == 0 and cnt == 32
    return tuple(n for n in INTEG_SHAPES if shard or n in (8, 16, 128, 256))


# ------------------------------------------------------------------------------- _ext (skip set) / prepare / kernel_fn
_integ_parent_ext = _ext
_INTEG_SKIP = {}
_INTEG_LOCK = threading.Lock()


class _IntegDeferred:
    """returned for a skipped build during prepare(): compiles it on first attribute use"""
    def __init__(self, defines):
        self._defines = defines

    def __getattr__(self, name):
        return getattr(_integ_parent_ext(self._defines), name)


def _ext(defines=None):
    if defines is not None and _INTEG_SKIP:
        t = tuple(defines)
        with _INTEG_LOCK:
            hit = t in _INTEG_SKIP
        if hit:
            return _IntegDeferred(t)
    return _integ_parent_ext(defines)


_integ_parent_prepare = prepare


def prepare(weights):
    lo, cnt = LOCAL_START, LOCAL_EXPERTS
    sfs = (weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    early = _integ_early(lo, cnt, sfs)
    sfx0 = ("-DOKC_PRMTSC=1",)
    sup = _integ_superseded(sfx0)
    errors, threads = [], []

    def build(d):
        try:
            _integ_parent_ext(d)
        except Exception as exc:  # noqa: BLE001  (re-raised below)
            errors.append(exc)
    if early:
        torch.cuda.get_device_capability()
        threads = [threading.Thread(target=build, args=(_integ_defs(n, sfx0),)) for n in early]
        for th in threads:
            th.start()
    with _INTEG_LOCK:
        _INTEG_SKIP.clear()
        if INTEG_SKIP_SUPERSEDED:
            for n in early:
                for d in sup[n]:
                    _INTEG_SKIP[d] = n
    try:
        state = _integ_parent_prepare(weights)
    finally:
        with _INTEG_LOCK:
            skipped = dict(_INTEG_SKIP)
            _INTEG_SKIP.clear()
        for th in threads:
            th.join()
    if errors:
        raise errors[0]
    sc6 = state.get("sfx") == sfx0 and state.get("r10_sc6")
    if sc6 and "lane_tail6" in state and 16 in state.get("r22_static", ()) and _r22_eligible(16, state):
        ws = list(state["lane_tail6"])
        ws[10], ws[11] = _native_xor_pack(ws[10]), _native_xor_pack(ws[11])
        state["native_scale_pairs"] = ws
    if sc6 and state.get("retained_routing") and len(state["w"]) == 14:
        ws = list(state["w"])
        ws[12], ws[13] = _nwg_pack(ws[12], compact=True), _nwg_pack(ws[13], compact=True)
        state["native_wgs_compact"] = ws
    torch.cuda.synchronize()
    ready = tuple(n for n in INTEG_SHAPES if _integ_eligible(n, state))
    # a skipped parent build whose M this block does not take on this state: build it now (kernel_fn launches it)
    late = [d for d, n in skipped.items() if n not in ready]
    late += [_integ_defs(n, state["sfx"]) for n in ready]  # (built above; compiles here only if the prediction missed)
    errors.clear()
    threads = [threading.Thread(target=build, args=(d,)) for d in late]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    if errors:
        raise errors[0]
    state["integ"] = ready
    return state


_integ_parent_kernel = kernel_fn


def kernel_fn(data, state):
    x = data["hidden_states"]
    n = x.shape[0]
    if n not in state.get("integ", ()) or not _integ_eligible(n, state):
        return _integ_parent_kernel(data, state)
    _bind_context(x)
    cfg = data["config"]
    assert cfg["local_start"] == state["lo"] and cfg["local_count"] == state["cnt"]
    ids = data["topk_ids"].to(torch.int32).contiguous()
    if ids.data_ptr() & 15:
        ids = ids.clone()
    gates = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((n, HIDDEN), dtype=torch.bfloat16, device=x.device)
    if n == 1:
        ws, grid = state["lane_tail6_down_one"], _r23o_grid(state)
    else:
        ws = {8: "lane_tail6", 16: "native_scale_pairs", 32: "native_wgs_compact", 128: "native_wgs_compact",
              256: "w_pl"}[n]
        ws, grid = state[ws], state["grid"]
    _ext(_integ_defs(n, state["sfx"])).okc_run(ws, state["scratch"], x.contiguous(), ids, gates, out,
                                                state["lo"], state["cnt"], grid)
    return out
