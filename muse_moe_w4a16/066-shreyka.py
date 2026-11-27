# okc: problem=muse_moe_w4a16
# r23c (Nov 4): sub_c29.py + per-job L2 policy for split experts in MID (lab/muse_moe_w4a16/r23c_build.py --set 'OKC_R23C=3')
# r22a (Nov 4): sub_lead25.py + cheaper MAIN stage-range planner (wgs_ranges / r18c_ranges -> r22a_ranges_body: interleaved fixed-step searches, rcp divides, owner / SP flags without cta_of; same outputs; lab/muse_moe_w4a16/r22a_build.py --small)
# r23a (Nov 4): variant: r23a_build.py --base sub_lead24.py tiny='' tiny2='OKC_SKS6= OKC_SKS5=1' mid='OKC_SKS5=2'
# r19a (Nov 4): variant: r19a_build.py --base sub_lead23.py stamp=False set='OKC_SKS6=1' which=tiny2
# r18c (Nov 4): sub_lead22.py + MAIN prologue gather gate -DOKC_R18C=25 (R18C_NSG 2, R18C_SGW 1, R18C_GB 4) (lab/muse_moe_w4a16/r18c_build.py; 1 warpgroups 2-3 self-gather phase A's first x slices, 8 ranges warm-up in the M < 64 kernel)
# r18b (Nov 4): sub_c23.py + MAIN segment-boundary epilogue operands -DOKC_R18B=32 (lab/muse_moe_w4a16/r18b_build.py)
# r18a (Nov 4): MAIN phase-A doneA releases paired (OKC_R18P=1: units 2k / 2k+1 of one CTA release their shared counter once; lab/muse_moe_w4a16/r18a_build.py --mode 0 --pair 3 --base sub_lead21.py)
# r17b fold (Nov 4): MID with r12c's data-as-flag end (-DOKC_R12C=1 -DOKC_R12CR=128) + TINY / TINY2 without the generation load / ss zeroing (lab/muse_moe_w4a16/r17b_fold.py)
# r14b (Nov 4): MAIN once-per-launch code (OKC_R14B=107 in MAIN_DEFINES; lab/muse_moe_w4a16/r14b_build.py)
# r14d (Nov 4): sub_lead18.py + phase-B unit-boundary levers -DOKC_R14D=8 (lab/muse_moe_w4a16/r14d_build.py)
# r14a (Nov 4): MID (M 9..16) skinny unit loop without the per-unit CTA barrier (OKC_R14A=2; the owning helper warp refills the ring) from ring unit 8 on (OKC_R14A=4); TINY / TINY2 the same from ring unit 8 on (OKC_R14A=4), lab/muse_moe_w4a16/r14a_fold.py
# r14e (Nov 4): M >= 64 kernel phase A: r8a's register merge on the head share of split units, and natural order
# (trailing share last, merged) on CTAs whose last unit's job has <= 8 n-tiles (lab/muse_moe_w4a16/r14e_build.py --var nh2)
# (l2h probe: lead15 with the evict-first L2 hint in TINY)
# r13a (Nov 4): sub_lead14.py + zero padding rows in the WGS x slices (lab/muse_moe_w4a16/r13a_zpad.py)
# (c13m: c13 (lead12 + r12c) with the sentinel handoff also in MID (128-row buffer), MID back to M <= 16)
# r12c (Nov 4): TINY / TINY2 data-as-flag kernel end: sentinel ybuf + partial sums of squares, final items poll their own data, no grid barrier
# (OKC_R12C, lab/muse_moe_w4a16/r12c_fold.py)
# (c12b: c12 with OKC_R11S also in the TINY2 build, M 5..8)
# r11b (Nov 4): TINY (M <= 4) phase-B x rows carry a 0xFFFF sentinel: B polls the rows themselves, no doneA counter / fence
# (OKC_R11S, lab/muse_moe_w4a16/r11b_fold.py)
# lead11 (Nov 4): lead10 with r9a's layout 2 (35328-B stages + the unit base table copied at segment starts)
# r8b (Nov 4): skinny builds (TINY / TINY2 / MID) run four helper warps (OKC_WSH=4, one per SM sub-partition)
# and a leaner helper loop (OKC_R8BD=1); MAIN unchanged. Built by lab/muse_moe_w4a16/r8b_fold.py from sub_r9a_l9.py
# r8a (Nov 4): sub_lead8.py + register-merge finisher for trailing split shares (-DOKC_R8MRG=3 in MAIN_DEFINES; lab/muse_moe_w4a16/r8a_build8.py)
# Source: https://github.com/vjeux/okc-2026 (local MoE research snapshot).
# r7a (Nov 4): lead7 (= lead6 + MID_MAX_M 14) + 4 k16 steps per wgmma commit group in the WGS stage loops (2 where
# OKC_R7GS2MASK / OKC_R7GS2MASKN say so: the M < 64 kernel keeps 2 at NTT 5..8, where 4 serializes its wgmmas, C7512)
# (r7h: lead7's final-pass index; ptxas may spill 4 B outside the stage loops)
# SPDX-License-Identifier: Apache-2.0
# Modified locally for correctness and performance experiments; see NOTES_vj.md.
# Diagnostic-only code removed. GEMM outputs rounded to BF16 before activation/norm.
# r6e (Nov 3-4): MAIN/WGS prologue with a staggered weight-ring fill (-DOKC_R6E=0 in MAIN_DEFINES, see wgs_wproducer);
# the M < 64 MAIN kernel walks phase A in natural order (unit boundaries staggered across CTAs, see wgs_split)
# w4c (Nov 3): MAIN/WGS build launches a full producer warpgroup (640 threads: weights warp, x warp, 2 idle warps) so
# setmaxnreg can move registers to the 4 consumer warpgroups (112 each, producers 32); everything else as sub_lead1.
# r9a (Nov 4): lead9 (was lead8) + MAIN/WGS block scales as lossless 5-bit offsets from a per-(unit, warp) base (OKC_SC5, see
# SC5_SCALES) when every 16-row block spans <= 32 scale bytes: 35456 B (layout 1, OKC_SC5L) instead of 35840 B per stage.
# r6b (Nov 3): MAIN/WGS build reads the block scales as lossless 6-bit indices (OKC_SC6, see SC6_SCALES) when every local
# scale byte lies in 0x40..0x7E: 35 KB instead of 36 KB per weight stage; everything else as sub_lead4.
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
W4A_FLG = 8 + 2 * 2048               # w4a: MAIN generation header + two per-launch flag regions (after ss1 in scratch[0])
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
MAIN_DEFINES = ("-DOKC_R18C=25", "-DOKC_R14B=107", "-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1", "-DOKC_ROUTEFINAL=1", "-DOKC_SCHEDCACHE=1", "-DOKC_JOINTBAR=0",
                "-DOKC_SC5=1", "-DOKC_SC5L=2", "-DOKC_SC5BC=1", "-DOKC_R6E=0", "-DOKC_R8MRG=3", "-DOKC_R14D=8", "-DOKC_R18B=32", "-DOKC_R12A=1", "-DOKC_R12SF=1", "-DOKC_R12PF=1", "-DOKC_R18P=1")  # r9a: prepare() swaps SC5 for SC6 (or drops it) by the weights
# M <= TINY_MAX_M: skinny-only build; a job never has more than M tokens,
# so there are no fat units.
TINY_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_EPI4=0", "-DOKC_FAST1=2",
                "-DOKC_L2H=1", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1",
                "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2", "-DOKC_FINPF=1", "-DOKC_R8BD=1", "-DOKC_WSH=4", "-DOKC_R11S=1", "-DOKC_R12C=1", "-DOKC_R14A=4")
TINY_MAX_M = 4
# TINY_MAX_M < M <= TINY2_MAX_M: a second skinny-only build with a shorter
# helper-warp tail.
TINY2_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_CPF=0", "-DOKC_EPI4=0", "-DOKC_FAST1=2", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1", "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=1", "-DOKC_FINPF=1", "-DOKC_R8BD=1", "-DOKC_WSH=4", "-DOKC_R11S=1", "-DOKC_R12C=1", "-DOKC_R14A=4", "-DOKC_SKS5=1")
TINY2_MAX_M = 8
# TINY2_MAX_M < M <= MID_MAX_M: tiny-style build with experts of more than
# SKINNY_MAX_TOKENS tokens split into <= SKINNY_MAX_TOKENS-token jobs.
MID_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_SPLIT=1", "-DOKC_CPF=0", "-DOKC_EPI4=0", "-DOKC_FAST1=2", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1", "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2", "-DOKC_FINPF=1", "-DOKC_R8BD=1", "-DOKC_WSH=4", "-DOKC_R11S=1", "-DOKC_R14A=4", "-DOKC_R12C=1", "-DOKC_R12CR=128", "-DOKC_SKS5=2", "-DOKC_R23C=3")
MID_MAX_M = 16  # M 15..63 run on the WGS MAIN build (measured crossover vs MID on lead6: runs/thresh*.log)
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
# r6b: lossless 6-bit block scales in the MAIN (WGS) build, which carries -DOKC_SC6=1. When every block-scale byte of
# the local experts lies in the 64-byte window 0x40..0x7E (true for every weight set nvfp4.random_weights generates:
# scales clamped to [8, 448] = bytes 0x50..0x7E), prepare() stores each scale of the WGS copies as the 6-bit index
# byte - 0x40 (768 instead of 1024 B per 9 KB warpgroup piece: -2.8% of MAIN's weight stream; the round trip to the
# 8-bit layout is checked bit-exact) and compiles that build; otherwise it strips the flag and keeps lead4's 8-bit
# layout and kernel. Chosen once from the weights in prepare(), never per call. The skinny builds (M <= 16) keep the
# 8-bit layout: there the 6-bit decode measured neutral at best (their unit loop is latency-bound, not byte-bound).
SC6_SCALES = True
SC6_BASE = 0x40
# r9a: lossless 5-bit block-scale offsets in the MAIN (WGS) build (MAIN_DEFINES carry -DOKC_SC5=1; prepare() turns
# it into -DOKC_SC6=1 when the offsets do not fit and the 6-bit window does, else drops it) when every
# 16-row block (one warp's rows of a 256-row unit, all K) of every local expert's w13_sf / w2_sf spans <= 32 bytes:
# each scale is stored as its offset from the block's lowest byte (640 instead of 768 B per warpgroup piece, + 16 B
# of block bases per stage, padded to a 128-B multiple: 35456 B, -1.07% of MAIN's weight stream vs the 6-bit form;
# a stride that is not a multiple of 128 B measured -4%). Chosen once from the weights in
# prepare() (round trip to the 8-bit layout checked bit-exact); otherwise the 6-bit form (or 8-bit) as before.
SC5_SCALES = True
# stage layout = the kernel's OKC_SC5L, read from MAIN_DEFINES (0: 35344-B stages with bases, 1: + pad to 35456 B,
# 2: 35328-B stages + a base table after them)
SC5_LAYOUT = int(next((x for x in MAIN_DEFINES if x.startswith("-DOKC_SC5L=")), "=2").split("=")[1])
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
#ifndef OKC_NACC
#define OKC_NACC 2
#endif
#define OKC_RLOAD 1  // routing: all topk_ids loads issued before the smem stores
                     // OKC_FTSC2; the TINY builds measured -0.5%, so off by default)
#define OKC_F1EARLY 1  // tiny builds: FAST1 warp issues its topk loads before lane 0's barrier inits
#define OKC_WGSFINSS 1  // WGS: the final pass forms each route's sum of squares (the phase-B epilogue only writes y)
#ifndef OKC_W4AE
#define OKC_W4AE OKC_WGS  // w4a: WGS kernel end without a grid barrier (per-job phase-B counters gate each token's final)
#endif
// w4a: per-CTA %globaltimer stamps into p.dbg (measurement copies only, lab/muse_moe_w4a16/w4a_inst.py)
#define OKC_STAMP 0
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
#ifndef OKC_WSH
#define OKC_WSH 1  // r8b: helper warps of the warp-specialized skinny ring (1, or 4 = one per SM sub-partition; see ws_helper)
#endif
#ifndef OKC_R8BD
#define OKC_R8BD 0  // r8b: helper instruction diet (shift instead of a run-time divide, explicit red.global; see ws_helper)
#endif
#ifndef OKC_WS
#define OKC_WS 0  // tiny build: one extra helper warp issues the ring's TMA copies and runs every skinny epilogue
#endif
#define OKC_WGSX 0  // dev: 1 = WGS without the wgmma, 2 = WGS phases skipped
#ifndef OKC_WGS
#define OKC_WGS 0  // tiny build on RS-wgmma: 4 consumer warpgroups split K of 64-row units, plus a TMA producer warp
#endif
#ifndef OKC_WGSR
#define OKC_WGSR 1  // w4c, WGS builds: producer warpgroup of 4 warps (2 idle) + setmaxnreg (consumers OKC_WGSCREG registers)
#endif
#define WGSR_ON (OKC_WGS && OKC_WGSR)
#ifndef OKC_R18P
#define OKC_R18P 0  // r18a, WGS builds: phase-A units 2k / 2k+1 (one doneA counter) run back to back by a CTA release it once (+2)
#endif
#ifndef OKC_R8MRG
#define OKC_R8MRG 0  // r8a, WGS builds: trailing split shares merge the other shares' partial in registers (1: A of the M < 64 kernel, 2: B)
#endif
#ifndef OKC_R18B
#define OKC_R18B 0  // r18b, WGS builds: bit0 gsA / gsB in smem (S.r18gs), bit1 phase-B post_norm_w rows cp.async'd into smem at the segment start
#endif
#define R18SPA ((OKC_R18B & 32) != 0)  // r18b SPA: phase-A two-share handoff (needs OKC_R14D & 8)
#define R18SPAN 4  // r18b SPA: phase-A units of at most this many n-tiles
#define R18SPAK 3  // r18b SPA: bit0 the M >= 64 kernel (NAT false), bit1 M < 64 (NAT true)
#ifndef OKC_R14D
#define OKC_R14D 0  // r14d, WGS phase-B unit boundaries (NTT <= 4): bit1 epilogue operands loaded at the segment start, bit2 trailing-share peek off the first stage's path (see wgs_seg)
#endif
#ifndef OKC_R6E
#define OKC_R6E 0  // r6e, WGS builds: staggered weight-ring fill in the prologue (1 S, 2 S1, 3 SL, 4 SD; see wgs_wproducer)
#endif
#ifndef OKC_WGSCREG
#define OKC_WGSCREG 112  // launch: 640 threads x 96 registers = 512 consumers x 112 + 128 producers x 32
#endif
#ifndef OKC_WGSPREG
#define OKC_WGSPREG 32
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
// r6b: lossless 6-bit block-scale code (MAIN / WGS build). When every scale byte b of the local experts lies in
// 0x40..0x7E (prepare() checks; nvfp4.random_weights clamps scales to [8, 448] = e4m3 bytes 0x50..0x7E), b is stored as
// the 6-bit index b - 0x40 (the codebook is the 64-byte window 0x40..0x7F): a warpgroup's scales in a stage shrink from
// 1024 to 768 B, a stage from 36864 to 35840 B (-2.8% of the weight stream). The decode gives the PRMT path's exact bf16
// value (b << 4) + 0x5C00 = (index << 4) | 0x6000 (disjoint bits: one LOP3 masks the field and ORs the constant).
#ifndef OKC_SC6
#define OKC_SC6 0
#endif
#if OKC_SC6 && !OKC_PRMTSC
#error "OKC_SC6 needs the PRMT scale decode (positive normal e4m3 scale bytes)"
#endif
#if OKC_SC6 && !OKC_WGS
#error "OKC_SC6 is implemented for the WGS path only"
#endif
// r9a: lossless 5-bit block-scale offsets (MAIN / WGS build), chosen by prepare() instead of OKC_SC6 when every
// 16-row block of every local expert's WGS copy (one warp's rows of a 256-row unit, all K) spans at most 32 scale bytes
// (judge weights: 20..31; per expert they span up to 35, so a per-expert base would not fit). Each scale is stored as
// idx = b - base (5 bits) with the block's base byte; a warpgroup's scales in a stage take 640 B (+ 4 base bytes per
// stage: one per warp), a stage 35344 B instead of 35840 (-1.38% of the weight stream). Decode: (idx << 4) + K with
// K = (base << 4) + 0x5C00 per half = the PRMT path's exact (b << 4) + 0x5C00; K is read once per segment.
#ifndef OKC_SC5
#define OKC_SC5 0
#endif
#if OKC_SC5 && (OKC_SC6 || !OKC_PRMTSC || !OKC_WGS)
#error "OKC_SC5 needs the WGS build with the PRMT scale decode and excludes OKC_SC6"
#endif
// r9a stage layout in global memory (the smem slot always gets the 16 base bytes at 4 * WGS_PIECE):
//   0: stride 35344 = 4 pieces + 16 B bases (measured -4%: stage starts only 16-B aligned, see notes)
//   1: stride 35456 = the same + 112 B pad (128-B aligned stages, -1.07% bytes vs the 6-bit form)
//   2: stride 35328 = 4 pieces (128-B aligned); the unit's 16 bases come from a table after the copy's stages
//      ([expert][unit][16 B]), fetched by a second 16-B bulk copy on the same barrier (-1.43% bytes)
#ifndef OKC_SC5L
#define OKC_SC5L 2
#endif
// layout 2: 1 = fetch the bases only for a stage that starts a consumer segment (the range's first stage, the stage
// after the phase-A wrap, a unit's stage 0: wgs_phase's segment starts; the consumer reads them only there), 0 = always
#ifndef OKC_SC5BC
#define OKC_SC5BC 0
#endif
#ifndef OKC_FINPF
#define OKC_FINPF 0   // skinny builds: final item's topk_w / pos before the barrier, ss + ybuf loads batched (Oct 26, bf16)
#endif
#define OKC_WSNR 4  // partial-sum buffers between the compute warps and the helper warp
#define OKC_NOLOAD 0
#ifndef OKC_R14B
#define OKC_R14B 0  // r14b: MAIN once-per-launch code (bits: lab/muse_moe_w4a16/r14b_build.py; 1 no dead prologue code, 2 pre-branch init + prefetches, 8 bar 7 at the job table, 32 per-thread generation load, 64 row prefetch on warpgroup 1, 128 warm the stage ranges' code)
#endif
#define R14B_NOLUT ((OKC_R14B & 1) && OKC_WGS && OKC_PRMTSC)
#define R14B_PRE ((OKC_R14B & 2) && OKC_WGS && OKC_W4AE && !FAST1_ON)
#define R14B_B7 ((OKC_R14B & 8) && OKC_WGS)  // (OKC_WGSPR is defined later: asserted at the kernel)
#define R14B_GEN ((OKC_R14B & 32) && R14B_PRE)
#define R14B_PFWG1 ((OKC_R14B & 64) && OKC_WGS)
#ifndef OKC_R18C
#define OKC_R18C 0  // r18c: MAIN prologue gather gate (lab/muse_moe_w4a16/r18c_build.py; 1 self-gathered first phase-A x slices, 8 ranges warm-up in the M < 64 kernel)
#endif
#define R18C_SG ((OKC_R18C & 1) && OKC_WGS)
#define R18C_SGK(nat) ((nat) || !(OKC_R18C & 16))  // r18c: SG compiled into this kernel (bit 16: the M < 64 kernel only)
#ifndef R18C_NSG
#define R18C_NSG 2  // r18c SG: phase-A stages per CTA whose x slice the consumers copy themselves (<= the 3 x ring slots)
#endif
#ifndef R18C_GB
#define R18C_GB 4  // r18c SG: elements in flight per thread per batch
#endif
#ifndef R18C_SGW
#define R18C_SGW 1  // r18c SG: 0 all consumer threads copy (CTA barrier), 1 warpgroups 2-3 (shared counter)
#endif
#define R18C_CP (R18C_SGW ? 256 : NT)  // r18c SG: copying threads
#define R18C_CNT 13  // r18c SG (SGW 1): the copiers' shared counter (a free WGS barrier word)
#ifndef R18C_SGST
#define R18C_SGST()  // (r18c_inst.py stamps)
#endif
#define R18C_WARM (((OKC_R18C & 4) || (OKC_R18C & 8)) && OKC_WGS)
#ifndef OKC_R11S
#define OKC_R11S 0  // r11b: phase-B x rows carry their own presence (0xFFFF sentinel): no doneA counter / fence (load_x_poll)
#endif
#ifndef OKC_R12A
#define OKC_R12A 0  // r12a: MAIN (WGS) ybuf rows carry their own presence (0xFFFFFFFF sentinel): no doneB release / wait
#endif
#ifndef OKC_R12NS
#define OKC_R12NS 0  // r12a: ns of sleep between the final's poll rounds (0: spin)
#endif
#ifndef OKC_R12FULL
#define OKC_R12FULL 0  // r12a: 1 = a poll round re-loads every float4 of the thread's row share (0: only the incomplete ones)
#endif
#ifndef OKC_R12SF
#define OKC_R12SF 0  // r12a: 1 = the final's CTA barrier before the polls (0: after them, before the cache stores)
#endif
#ifndef OKC_R12PF
#define OKC_R12PF 0  // r12a: 1 = warpgroup 0 prefetches this CTA's token rows into L2 (evict_last) in the prologue (M < 64)
#endif
#ifndef OKC_R12L
#define OKC_R12L 0  // r12a: 1 = ONE poll loop body; round 0 runs before the final's CTA barrier (in round 0 only), later rounds after
#endif
#ifndef OKC_R12H
#define OKC_R12H 0  // r12a: 1 = phase B still counts doneB, as a relaxed per-warp hint (no warpgroup barrier, no fence);
                    // the final waits for the count, then polls its rows (they carry their own presence)
#endif
#ifndef OKC_R14A
#define OKC_R14A 0  // r14a: 2 = no CTA barrier per skinny unit (per-warp partials-ready arrivals; the owning helper refills the ring); 4 = the same from ring unit OKC_R14K on
#endif
#ifndef OKC_R14K
#define OKC_R14K 8  // r14a mode 4: ring units 0..K-1 of the launch keep the CTA barrier and thread 0's refill (the helper warps start cold)
#endif
#ifndef OKC_SKS6
#define OKC_SKS6 0  // r19a: skinny units carry 6-bit scale indices (byte - 0x40): 32 KB codes + 3 KB; 1 = both phases, 2 = phase A only, 3 = phase B only (prepare() picks it by the weights)
#endif
#ifndef OKC_SKS5
#define OKC_SKS5 0  // r23a: skinny units carry 5-bit scale offsets from (unit, warp) bases: 32 KB codes + 2.5 KB + 16 B (35344-B copy, 35456-B stride); 1 = both phases, 2 = phase A only, 3 = phase B only (prepare() picks it by the weights)
#endif
#ifndef OKC_R12C
#define OKC_R12C 0  // r12c: data-as-flag kernel end in the skinny WS builds (sentinel ybuf + partial sums of squares, no grid barrier: r12c_end)
#endif

namespace okc {

#ifndef OKC_L2H
#define OKC_L2H 1
#endif
#ifndef OKC_R23C
#define OKC_R23C 0  // r23c (MID): per-job L2 policy of the weight stream, S.forder[j] = policy bits 32..63: 1 = a split expert's jobs before its last evict_normal, 2 = evict_last, 3 = all its jobs evict_normal; other jobs evict_first
#endif
#ifndef OKC_R23CT
#define OKC_R23CT 1  // r23c: 1 = thread 0's in-loop refills (ring units < OKC_R14K) use the per-job policy too; 0 = they keep evict_first
#endif
#define R23C_ON (OKC_R23C > 0 && OKC_SPLIT && OKC_WS && OKC_L2H)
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
constexpr int NTL = NT + (OKC_WGS ? (WGSR_ON ? 128 : 64) : OKC_WS ? 32 * OKC_WSH : 0);  // + helper warp (WS) | weights and x producer warps (WGS)  // launched: NT compute threads (+ helper warp | WGS producer warp + epilogue warpgroup)
constexpr int NTJ = NT + (OKC_WGS ? 64 : OKC_WS ? 32 * OKC_WSH : 0);  // w4c: threads at barrier 2 (WS_JOIN): compute + working helper warps
constexpr int NRB = OKC_WS ? OKC_WSNR : 2;   // cross-warp partial-sum buffers
#if OKC_WS || OKC_WGS
// CTA barrier over the NT compute threads only (the helper warp syncs with them through mbarriers and barrier 2)
#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTJ) : "memory")
#else
#define CTA_SYNC() __syncthreads()
#endif
constexpr int NCH = 64 / NW;     // 64-K chunks per warp in a skinny unit (4096 / NW K per warp)
#define OKC_SKT 8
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
// w4a (MAIN): p.flg = [8-int header: 0 generation, 2 + parity arrival counters][2 regions of W4A_FSTR ints]; a region:
// xready [JMAX] at 0, doneB [JMAX] at 128 (per job: phase-B warpgroup-unit epilogues released, 64 = 16 units x 4),
// doneAs [JMAX x 16] at 256. A launch uses region gen & 1 and zeroes the other one (its last user, the previous MAIN
// launch, has finished), so no flag is reset after a grid barrier. The other builds never touch p.flg.
constexpr int W4A_FSTR = 2048, W4A_FXR = 0, W4A_FDB = 128, W4A_FDAS = 256;
static_assert(JMAX <= 128 && W4A_FDAS + JMAX * 16 <= W4A_FSTR, "w4a flag region");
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
  int* flg;   // w4a (MAIN): generation header + two per-launch flag regions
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
#if OKC_SCHEDCACHE
  int sched_owner[2];
#endif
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
#if OKC_W4AE
  int* w4reg;       // w4a: this launch's flag region (read through w4a_reg(): never a live pointer in the stage loops)
  int fj[32];       // w4a: first job of each local expert (its fat chunks, or its one skinny job)
#endif
  int uslot[8];    // unit id per skinny ring slot (-1: none; BFLAG | v: phase-B unit prefetched in phase A)
#if OKC_R14D & 8
  int r14sp;       // r14d SP: bit0 this CTA's phase-B trailing share has exactly one partner (the next CTA's head share), bit1 its head share has exactly one (the previous CTA's trailing share)
#endif
  int dync[JMAX];  // phase A: pool units this CTA processed, per job (credited to doneA at the end of phase A)
  signed char eid[EMAX];
  short ent[EMAX];   // sorted entries (token*8+slot) by expert
  short pos[EMAX];   // entry -> pair position, -1 if not local
#if OKC_R12C
  int r12t;          // r12c: this CTA's end ticket (final item index if < 4 M)
#if OKC_R11ST
  int r12n;          // r12c stamps: rounds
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
#define STAMP(k) do { if (OKC_STAMP && threadIdx.x == 0 && p.dbg) p.dbg[blockIdx.x * 32 + (k)] = gtimer(); } while (0)
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ float* ss_cur();  // this launch's ss copy (defined after Smem users)
__device__ __forceinline__ int* w4a_reg();  // w4a: this launch's flag region (defined with ss_cur)
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
#if OKC_R12A
// r12a: the final's poll of its ybuf row share. Relaxed gpu-scope loads read L2 (where the epilogue stores land); a
// float4 is complete when none of its words is the 0xFFFFFFFF sentinel
__device__ __forceinline__ uint4 r12a_ld4(const uint4* a) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a));
  return v;
}
__device__ __forceinline__ void r12a_st4(uint4* a) {  // the sentinel back (asm volatile: stays after the polls)
  asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n" ::"l"(a), "r"(~0u) : "memory");
}
__device__ __forceinline__ uint32_t r12a_bad(const uint4& v) {
  return (uint32_t)((v.x == ~0u) | (v.y == ~0u) | (v.z == ~0u) | (v.w == ~0u));
}
#endif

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
#if OKC_W4AE
    S.fj[lane] = nfj ? fj : sj;
#endif
    for (int q = 0; q < nfj; ++q) {
      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);
    }
#if OKC_SPLIT
#if R23C_ON && OKC_R23C == 3
    // r23c: the jobs of a split expert read the same weights: all of them evict_normal, so the later read hits L2
    // (measured: evict_first lines are gone within a unit or two of streaming, evict_normal ones survive phase A)
    const int r23w = nsj > 1 ? 0x10000000 : 0x12F00000;
    for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); S.forder[sj + q] = r23w; }
#else
    for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); }
#endif
#if R23C_ON && OKC_R23C != 3
    // r23c: the jobs of a split expert re-read the same weights; the earlier job's lines stay in L2 for the later one
    for (int q = 0; q < nsj; ++q)
      S.forder[sj + q] = (int)((nsj > 1 && q < nsj - 1) ? (OKC_R23C == 2 ? 0x14F00000u : 0x10000000u) : 0x12F00000u);
#endif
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
#if R14B_B7
  // r14b: the x producer's stage ranges read only the job table (jC, njF, njS): release it before the pos pass
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");
#endif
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
__device__ __forceinline__ float round_bf16(float v) {
  return __bfloat162float(__float2bfloat16_rn(v));
}
__device__ __forceinline__ float probe_q(float v) {
  return v;
}
__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc, const float* r) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int tk = tok0 + h;
    if (tk < ntok) {
      float gt = round_bf16(r[h] * gsc), up = round_bf16(r[2 + h] * gsc);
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
    float v0 = round_bf16(r[h] * gsc) * w0, v1 = round_bf16(r[2 + h] * gsc) * w1;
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
// bytes a WGS stage occupies in global memory and moves per TMA copy (the smem slot pitch stays UNIT_BYTES): r6b's
// 6-bit scales: 32 KB codes + 3 KB scale indices
// (r9a's 5-bit offsets: 32 KB codes + 2.5 KB offsets + 16 B block bases)
constexpr int UNIT_GB = OKC_SC5 ? UNIT_CODES + 2560 + 16 : OKC_SC6 ? UNIT_CODES + 3072 : UNIT_BYTES;  // bytes per stage copy
// global stride between stages (r9a: OKC_SC5L) and the bytes of the stage's main bulk copy
constexpr int UNIT_GS = !OKC_SC5 ? UNIT_GB : OKC_SC5L == 1 ? UNIT_CODES + 2560 + 128 : OKC_SC5L == 2 ? UNIT_CODES + 2560 : UNIT_GB;
constexpr int UNIT_GC = (OKC_SC5 && OKC_SC5L == 2) ? UNIT_CODES + 2560 : UNIT_GB;
static_assert(UNIT_GS % 16 == 0 && UNIT_GC % 16 == 0, "bulk copies: 16-B granularity");
// r19a (OKC_SKS6): a skinny unit in global memory is 32 KB codes + 3 KB of 6-bit scale indices (the smem slot pitch stays
// UNIT_BYTES); bytes per unit copy and global stride between units
#define SKS6_A (OKC_SKS6 == 1 || OKC_SKS6 == 2)
#define SKS6_B (OKC_SKS6 == 1 || OKC_SKS6 == 3)
// r23a (OKC_SKS5): 32 KB codes + 2560 B of 5-bit offsets + 8 B (unit, warp) bases + 8 zero B are copied (UNIT_SK5C);
// the global stride UNIT_SK5S keeps every unit 128-B aligned
#define SKS5_A (OKC_SKS5 == 1 || OKC_SKS5 == 2)
#define SKS5_B (OKC_SKS5 == 1 || OKC_SKS5 == 3)
constexpr int UNIT_SK5C = UNIT_CODES + 2560 + 16, UNIT_SK5S = UNIT_CODES + 2560 + 128;
// UNIT_SKA / UNIT_SKB: global stride between units; UNIT_SKCA / UNIT_SKCB: bytes per unit copy (= the stride but for SKS5)
constexpr int UNIT_SKA = SKS6_A ? UNIT_CODES + 3072 : SKS5_A ? UNIT_SK5S : UNIT_BYTES;
constexpr int UNIT_SKB = SKS6_B ? UNIT_CODES + 3072 : SKS5_B ? UNIT_SK5S : UNIT_BYTES;
constexpr int UNIT_SKCA = SKS5_A ? UNIT_SK5C : UNIT_SKA, UNIT_SKCB = SKS5_B ? UNIT_SK5C : UNIT_SKB;
static_assert(UNIT_SKA % 128 == 0 && UNIT_SKB % 128 == 0, "skinny units start 128-B aligned");
static_assert(UNIT_SKCA % 16 == 0 && UNIT_SKCB % 16 == 0, "bulk copies: 16-B granularity");
static_assert(!OKC_SKS5 || (OKC_WS && OKC_PRMTSC && !OKC_SKS6), "OKC_SKS5: warp-specialized skinny builds, PRMT scale domain, not with OKC_SKS6");
#if OKC_SKS5
// r23a: a lane's 16 scale bytes of a skinny unit (byte k: chunk k >> 1, row g / g + 8 by k & 1) minus the (unit, warp)
// base, as two r9a groups of 4 pairs (chunks 0-3: word wA + byte cA; chunks 4-7: wB + cB), 5 bits each:
//   w: [0:5] i0 [5:10] i1 [10:15] i2 [16:21] j0 [21:26] j1 [26:31] j2,  i3 / j3 spread over w[15], w[31] and c
// (i_k: row g of chunk k of the group, j_k: row g + 8). Pair k -> bf16x2 ((i_k << 4) + K, (j_k << 4) + K), kk = K | K << 16,
// K = (base << 4) + 0x5C00: the PRMT path's (byte << 4) + 0x5C00 of rows g / g + 8 in the lo / hi half, exactly. Pair 3:
// u = c * (2^11 + 2^23) puts c's nibbles at bits 11..14 / 27..30, x = (u ^ w) & 0xF800F800 holds i3 / j3 at 11..15 / 27..31
// (prepare() stores c and w[15] pre-XORed with i2 / j2's bits). = r9a's sc5_pair (MAIN), with an immediate multiplier.
__device__ __forceinline__ uint32_t sks5_pair(int k, uint32_t w, uint32_t c, uint32_t k16, uint32_t kk) {
  if (k == 0) return (w & 0x001F001Fu) * k16 + kk;
  if (k == 1) return ((w & 0x03E003E0u) >> 1) + kk;
  if (k == 2) return ((w & 0x7C007C00u) >> 6) + kk;
  const uint32_t u = c * 0x00800800u;
  uint32_t x;  // (u ^ w) & 0xF800F800 as ONE LOP3 (lut 0x28)
  asm("lop3.b32 %0, %1, %2, %3, 0x28;" : "=r"(x) : "r"(u), "r"(w), "n"(0xF800F800u));
  return (x >> 7) + kk;
}
#endif
static_assert(!OKC_SKS6 || (OKC_WS && OKC_PRMTSC), "OKC_SKS6: warp-specialized skinny builds, PRMT scale domain (bytes 0x40..0x7E)");
#if OKC_SKS6
// lane word m (m = 0..2, plane m of the warp's 3 x 32 words) holds scale fields 5m..5m+4 at bits 0, 26, 20, 8, 14 and bits
// 2m..2m+1 of field 15 at bits 6..7; field k = the lane's scale byte k (chunk k >> 1, row g / g + 8 by k & 1) minus 0x40.
// Returns the PRMT path's SCD value exactly: (byte << 4) + 0x5C00 in both halves = (i << 4) + 0x6000 (i = byte - 0x40).
__device__ __forceinline__ uint32_t sks6_dec(int k, uint32_t a, uint32_t b, uint32_t c, uint32_t m6) {
  if (k == 15) return (((a >> 6) & 3u) | ((b >> 4) & 0xCu) | ((c >> 2) & 0x30u)) * m6 + 0x60006000u;
  const uint32_t w = k < 5 ? a : k < 10 ? b : c;
  const int f = k % 5;
  const int sh = f == 0 ? 0 : f == 1 ? 26 : f == 2 ? 20 : f == 3 ? 8 : 14;
  return ((w >> sh) & 63u) * m6 + 0x60006000u;  // m6 = 0x00100010 (opaque: an IMAD on the FMA pipe)
}
#ifndef OKC_SKS6D
#define OKC_SKS6D 0  // r19a: 1 = the 6-bit decode with its right shifts as IMAD.HI by opaque powers of two (FMA pipe): one ALU op per field, as the PRMT path
#endif
// OKC_SKS6D = 1: same fields and result as sks6_dec; h16 / h18 / h24 / h26 = 2^16 / 2^18 / 2^24 / 2^26 (+ p.zero, opaque)
__device__ __forceinline__ uint32_t sks6_dec2(int k, uint32_t a, uint32_t b, uint32_t c, uint32_t m6, uint32_t h16,
                                              uint32_t h18, uint32_t h24, uint32_t h26) {
  if (k == 15) {
    const uint32_t v = (a & 0xC0u) | ((b & 0xC0u) << 2) | ((c & 0xC0u) << 4);  // field 15 << 6
    return (__umulhi(v, h26) | 0x600u) * m6;
  }
  const uint32_t w = k < 5 ? a : k < 10 ? b : c;
  const int f = k % 5;
  if (f == 0) return ((w & 63u) | 0x600u) * m6;                       // (i | 0x600) * 0x00100010 = (i << 4) * 0x10001 + 0x60006000
  if (f == 1) return (w >> 26) * m6 + 0x60006000u;
  if (f == 2) { const uint32_t t = (w & 0x03F00000u) | 0x60000000u; return __umulhi(t, h16) + t; }  // t + (t >> 16)
  if (f == 3) return ((__umulhi(w, h24) & 63u) | 0x600u) * m6;        // bits 8..13
  return ((__umulhi(w, h18) & 63u) | 0x600u) * m6;                    // bits 14..19
}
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
#if OKC_SC6
// r6b: one lane's 4 scale pairs of a WGS stage (pair k = load group k: the scales of rows g and g + 8 for one 16-k
// block) are 48 bits, a word w and a 16-bit h. The 6-bit indices i0..i3 of the lo rows (g) sit in w[0:15] and h byte 0,
// those of the hi rows (g + 8) at the same places in w[16:31] and h byte 1:
//   w: [0:5] i0  [6:7] i3 bits 0-1  [8:9] i2 bits 4-5  [10:15] i1     h byte: [0:3] i3 bits 2-5  [4:7] i2 bits 0-3
// Pair k -> bf16x2(lo scale * 2^64, hi scale * 2^64) = (i << 4 | 0x6000) per half, exact (= the PRMT path's
// (b << 4) + 0x5C00 for b = i + 0x40): each field is moved to bits 4..9 of its half (x16 by IMAD, or a right shift;
// i2 / i3 first gathered from w and h by one PRMT), then one LOP3 masks it and ORs 0x6000. 9 instructions + 2 loads
// per stage (8-bit PRMT path: 8 + 4 loads). The right shifts stay SHF: as IMAD.HI (FMA pipe) they measured slower
// (latency on the decode -> wgmma path: bs128 +0.1 vs +1.2%, bs256 -0.1 vs +0.6% in the same run).
constexpr uint32_t SC6C = 0x60006000u;  // 0x5C005C00 + 0x40 << 4 per half: bits 13-14, disjoint from the field (4-9)
// k16 / c6: opaque 16 and SC6C (+ p.zero): the multiply stays an IMAD, the OR constant stays in a register
__device__ __forceinline__ uint32_t sc6_pair(int k, uint32_t w, uint32_t h, uint32_t k16, uint32_t c6) {
  constexpr uint32_t M = 0x03F003F0u;
  if (k == 0) return (w & 0x003F003Fu) * k16 + SC6C;
  if (k == 1) return ((w >> 6) & M) | c6;
  if (k == 2) return (__byte_perm(w, h, 0x3514u) & M) | c6;
  return ((__byte_perm(w, h, 0x5240u) >> 2) & M) | c6;
}
#endif
#if OKC_SC5
// r9a: one lane's 4 scale pairs of a WGS stage (pair k = load group k: rows g / g + 8 of one 16-k block) are 40 bits,
// a word w and a byte c. Offsets i0..i3 (rows g) and j0..j3 (rows g + 8), 5 bits each:
//   w: [0:5] i0 [5:10] i1 [10:15] i2 [16:21] j0 [21:26] j1 [26:31] j2,  i3 / j3 spread over w[15], w[31] and c
// Pair k -> bf16x2 (i << 4) + K | ((j << 4) + K) << 16, kk = K | K << 16, exact: pairs 0-2 mask their fields in place
// and move them to bits 4..8 / 20..24 while adding kk (IMAD x16, LEA.HI). Pair 3: u = c * (2^11 + 2^23) puts c's low
// nibble at bits 11..14 and its high nibble at 27..30 (one IMAD, FMA pipe); x = (u ^ w) & 0xF800F800 then holds
//   i3 = (c[0:4] ^ i2[1:5]) | (c[4] ^ w[15]) << 4,   j3 = (c[4:8] ^ j2[1:5]) | w[31] << 4
// at bits 11..15 / 27..31 (prepare() stores c and w[15] / w[31] so these equal the offsets), and one LEA.HI finishes.
// 9 instructions + 2 loads per stage, as r6b's 6-bit decode (search over byte-permute layouts: none has 9; see notes).
#ifndef OKC_SC5M
#define OKC_SC5M 0  // 1: pair 3's multiplier opaque (+ p.zero) so it stays an IMAD
#endif
__device__ __forceinline__ uint32_t sc5_pair(int k, uint32_t w, uint32_t c, uint32_t k16, uint32_t kk, uint32_t m5) {
  if (k == 0) return (w & 0x001F001Fu) * k16 + kk;
  if (k == 1) return ((w & 0x03E003E0u) >> 1) + kk;
  if (k == 2) return ((w & 0x7C007C00u) >> 6) + kk;
  const uint32_t u = c * (OKC_SC5M ? m5 : 0x00800800u);
  uint32_t x;  // (u ^ w) & 0xF800F800 as ONE LOP3 (lut 0x28; from C, ptxas emitted an XOR and an AND)
  asm("lop3.b32 %0, %1, %2, %3, 0x28;" : "=r"(x) : "r"(u), "r"(w), "n"(0xF800F800u));
  return (x >> 7) + kk;
}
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

template <bool PB, bool POL = R23C_ON>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
  const size_t blk = (size_t)S.jE[j] * rbs + rb;
  constexpr int usk = PB ? UNIT_SKB : UNIT_SKA, ucp = PB ? UNIT_SKCB : UNIT_SKCA;  // stride / copy bytes (r23a SKS5: 35456 / 35344)
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)usk;  // [32 KB codes | 4 KB scales (SKS6: 3 KB, SKS5: 2.5 KB + 16 B)]
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(ucp) : "memory");
#if OKC_L2H
  if constexpr (POL) {  // r23c: this job's L2 policy (route(): split experts' jobs evict_normal / evict_last)
    const uint64_t pol = (uint64_t)(uint32_t)S.forder[j] << 32;
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                 ::"r"(smem_u32(slot)), "l"(src), "r"(ucp), "r"(smem_u32(bar)), "l"(pol) : "memory");
    return;
  }
#endif
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(ucp), "r"(smem_u32(bar)) L2H_ARG : "memory");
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

#if OKC_R11S
// r11b: phase B's x slice, polled. The rows (scratch[4]) hold 0xFFFF in every halfword between launches (written back
// after the grid barrier); each phase-A epilogue store replaces one halfword with its final bf16 value, which is never
// 0xFFFF (cvt to bf16 returns the canonical NaN 0x7FFF). Strong loads (L2), repeated by the whole warp while any lane
// still sees a sentinel halfword: the load is the poll, so the handoff needs no fence, counter or second round trip.
__device__ __forceinline__ uint4 ld_strong4(const uint4* a) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a));
  return v;
}
__device__ __forceinline__ void load_x_poll(const Params& p, const Smem& S, int j, int lane, int warp, uint4 (&x)[2 * NCH]) {
  const int g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], st = S.jS[j];
  const uint4* src = reinterpret_cast<const uint4*>(p.inter + (size_t)(st + g) * ID + warp * (64 * NCH) + 16 * t);
  for (;;) {
    uint32_t bad = 0;
    if (g < cnt) {
#pragma unroll
      for (int c = 0; c < NCH; ++c) { x[2 * c] = ld_strong4(src + c * 8); x[2 * c + 1] = ld_strong4(src + c * 8 + 1); }
#pragma unroll
      for (int c = 0; c < 2 * NCH; ++c) {  // a 0xFFFF halfword in w <=> a zero halfword in ~w (SWAR zero test)
        bad |= (~x[c].x - 0x00010001u) & x[c].x; bad |= (~x[c].y - 0x00010001u) & x[c].y;
        bad |= (~x[c].z - 0x00010001u) & x[c].z; bad |= (~x[c].w - 0x00010001u) & x[c].w;
      }
    } else {
#pragma unroll
      for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);
    }
    if (!__any_sync(0xffffffffu, (bad & 0x80008000u) != 0u)) break;
  }
}
#endif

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
          const float gt = round_bf16(s0 * gsc), up = round_bf16(s1 * gsc);
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = round_bf16(s0 * gsc) * nwc0, v1f = round_bf16(s1 * gsc) * nwc1;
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
          const float gt = round_bf16(s0 * gsc), up = round_bf16(s1 * gsc);
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      } else {
        const float gsc = p.gsB[ce] * TWO62;
        const int n0 = rb * 16 + gg;
        const float v0f = round_bf16(s0 * gsc) * nwc0, v1f = round_bf16(s1 * gsc) * nwc1;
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
#if OKC_R12C
#ifndef OKC_R12CR
#define OKC_R12CR 64  // r17b: sentinel ybuf rows of the r12c end (64: TINY / TINY2 = M <= 8; MID: 128 = M <= 16)
#endif
#define R12C_PART(p) ((p).ybuf + (size_t)OKC_R12CR * HD)  // r12c: partial sums of squares [OKC_R12CR rows][4 copies][256 units], after the ybuf rows
constexpr int R12C_NC = HD / (NT * 4);  // r12c: final items per token = copies of each partial (thread = 4 columns)
#endif
template <bool POL = R23C_ON>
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
  float lgs = 0.f;                             // the last phase-B unit's epilogue constants (warp 0)
  uint32_t lnw0 = 0u, lnw1 = 0u;                // (norm weights as raw bf16 bits)
  for (int i = 0; i < nU; ++i) {
    const int v = v0 + i;
    const int j = njF + v / rbs;
    if (PB && warp < OKC_WSBLK && i == nU - 1 - warp) {
      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);
      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
    }
    if (j != curj) {
      curj = j;
      if (PB) {
#if OKC_R11S
        load_x_poll(p, S, j, lane, warp, x0);  // r11b: the x rows themselves say when they are complete
#else
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
#endif
      }
      if (!(OKC_R11S && PB)) load_x_regs<PB>(p, S, j, lane, warp, x0);
    }
    const int q = seq0 + i;
    const int sl = q % OKC_NS;
    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if OKC_SKS6
    constexpr bool S6 = PB ? SKS6_B : SKS6_A;  // r19a: this phase's units carry 6-bit scale indices (3 planes x 32 lanes)
    uint32_t s6a = 0u, s6b = 0u, s6c = 0u;
    uint4 sc = make_uint4(0u, 0u, 0u, 0u);
    const uint32_t m6 = 0x00100010u + p.zero;
#if OKC_SKS6D
    const uint32_t h16 = 0x10000u + p.zero, h18 = 0x40000u + p.zero, h24 = 0x1000000u + p.zero, h26 = 0x4000000u + p.zero;
#endif
    if constexpr (S6) {
      const uint32_t* s6p = reinterpret_cast<const uint32_t*>(slot + UNIT_CODES + warp * 384) + lane;
      s6a = s6p[0]; s6b = s6p[32]; s6c = s6p[64];
    } else {
      sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
    }
#elif OKC_SKS5
    constexpr bool S5 = PB ? SKS5_B : SKS5_A;  // r23a: this phase's units carry 5-bit offsets (+ the warp's base byte)
    uint32_t s5wa = 0u, s5wb = 0u, s5ca = 0u, s5cb = 0u, kk5 = 0u;
    uint4 sc = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (S5) {
      const unsigned char* s5p = slot + UNIT_CODES + warp * 320;  // [wA 32 x u32 | wB 32 x u32 | cA 32 x u8 | cB 32 x u8]
      s5wa = reinterpret_cast<const uint32_t*>(s5p)[lane];
      s5wb = reinterpret_cast<const uint32_t*>(s5p + 128)[lane];
      s5ca = s5p[256 + lane];
      s5cb = s5p[288 + lane];
      kk5 = (uint32_t)slot[UNIT_CODES + 2560 + warp] * 0x00100010u + 0x5C005C00u;
    } else {
      sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
    }
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#if OKC_SKS6
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
#if OKC_SKS6D
      const uint32_t sg = S6 ? sks6_dec2(2 * c, s6a, s6b, s6c, m6, h16, h18, h24, h26) : SCDK(swd, (c & 1) * 2, k16);
      const uint32_t sg8 = S6 ? sks6_dec2(2 * c + 1, s6a, s6b, s6c, m6, h16, h18, h24, h26) : SCDK(swd, (c & 1) * 2 + 1, k16);
#else
      const uint32_t sg = S6 ? sks6_dec(2 * c, s6a, s6b, s6c, m6) : SCDK(swd, (c & 1) * 2, k16);
      const uint32_t sg8 = S6 ? sks6_dec(2 * c + 1, s6a, s6b, s6c, m6) : SCDK(swd, (c & 1) * 2 + 1, k16);
#endif
#elif OKC_SKS5
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
      const uint32_t sp = S5 ? sks5_pair(c & 3, c < 4 ? s5wa : s5wb, c < 4 ? s5ca : s5cb, k16, kk5) : 0u;  // rows g / g + 8
      const uint32_t sg = S5 ? 0u : SCDK(swd, (c & 1) * 2, k16), sg8 = S5 ? 0u : SCDK(swd, (c & 1) * 2 + 1, k16);
#elif OKC_PRMTSC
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
#if OKC_SKS5
        if constexpr (S5)  // r23a: the pair's lo / hi half broadcast per product (.H0_H0 / .H1_H1): the same products
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2l(r0, sp), bmul2h(r1, sp), bmul2l(r2, sp), bmul2h(r3, sp), b[2 * st], b[2 * st + 1]);
        else
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
#else
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
#endif
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
    // WSB: the compute warps keep the base loop's CTA barrier per unit (slot consumed + partials visible), thread 0
    // refills the slot and hands the partial buffer to the helper warp, which runs every epilogue off this loop
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer's previous unit
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#if OKC_R14A == 2 || OKC_R14A == 4
    if (OKC_R14A == 2 || q >= OKC_R14K) {
    // r14a: no CTA barrier per unit. Each warp hands its partials over and releases the slot by itself (the unit's
    // partials-ready barrier counts NW arrivals); the helper that owns the unit refills the slot when it completes
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wsrf + bb);
    } else {  // r14a mode 4, the first OKC_R14K ring units: the CTA barrier and thread 0's refill; one arrival worth NW
    CTA_SYNC();
    if (tid == 0) {
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + OKC_NS < N) ws_issue<R23C_ON && OKC_R23CT>(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.wsrf + bb)), "r"(NW) : "memory");
    }
    }
#else
    CTA_SYNC();
    if (tid == 0) {
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);   // WSBL: the last units stay with warps 0..K-1
    }
#endif
  }
  if (PB && warp < OKC_WSBLK && warp < nU) {  // the CTA's last units: epilogues here, not behind the helper's queue
    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
    const int v = v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
    const int gg = lane >> 2, tt = lane & 3;
#if OKC_R14A == 2 || OKC_R14A == 4
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));  // r14a: every warp's partials of this unit are in
#endif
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
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = 2 * tt + h;
      const float v0f = round_bf16((h ? sm.y : sm.x) * gsc) * nw0, v1f = round_bf16((h ? sm.w : sm.z) * gsc) * nw1;
      float sq = v0f * v0f + v1f * v1f;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
      }
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 8);
      sq += __shfl_xor_sync(0xffffffffu, sq, 16);
#if OKC_R12C
      if (gg < R12C_NC && tk < cnt) st_keep_f32(R12C_PART(p) + ((size_t)(st + tk) * R12C_NC + gg) * RB_B + rb, sq);
#else
      if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
#endif
    }
  }
  seq = seq0 + nU;
}

template <bool POL>
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {
  const int sl = q % OKC_NS;
  if (q < nA) ring_issue<false, POL>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);
  else ring_issue<true, POL>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
}

__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = threadIdx.x & 31;
  // r8b: with OKC_WSH = 4 the helper warps NW..NW+3 sit on SM sub-partitions 0..3 and share the unit epilogues
  // (helper h takes units q = h mod 4, i.e. partial buffer h): one helper on sub-partition 0 cost compute warps 0 and 4
  // ~2.5 % of their pace at bs8 (measured bound: notes_r8b.md)
#if OKC_WSH > 1
  static_assert(OKC_WSH == NRB, "OKC_WSH: one partial buffer per helper warp");
  const int hw = (threadIdx.x - NT) >> 5;
  bool credited = false;
#else
  constexpr int hw = 0;
#endif
  WS_JOIN();  // routing tables and this CTA's ranges are ready
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0);
  const int njF = S.njF;
#if OKC_WSH > 1
  // every helper's phase-A epilogue stores are visible GPU-wide before helper 0 credits this CTA's units (each helper
  // fences, the helpers meet at named barrier 12, then one thread adds: the non-WS ring's fence / barrier / atomic)
  auto credit_all = [&]() {
    __threadfence();
    asm volatile("bar.sync 12, %0;\n" ::"n"(32 * OKC_WSH) : "memory");
    if (hw == 0 && lane == 0) {
      const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
      for (int jj = jf; jj <= jl; ++jj) atomicAdd(p.doneA + jj, min(a1, (jj - njF + 1) * RB_A) - max(a0, (jj - njF) * RB_A));
    }
  };
#endif
  if (lane == 0 && hw == 0)
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
  const int gg = lane >> 2, tt = lane & 3;
  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;
  for (int q = hw; q < Nh; q += OKC_WSH) {
#if OKC_WSH > 1
    if (!OKC_R11S && !credited && q >= nA) { credit_all(); credited = true; }  // (r11b: nothing waits on doneA)
#endif
    if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {  // unit q + NS goes into unit q's slot once every compute warp released it
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);
    }
    const bool PB = q >= nA;
    const int v = PB ? b0 + (q - nA) : a0 + q;
#if OKC_R8BD
    const int j = njF + (PB ? (v >> RB_B_LOG) : (v >> RB_A_LOG)), rb = v & (PB ? RB_B - 1 : RB_A - 1);
#else
    const int rbs = PB ? RB_B : RB_A;
    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
#endif
    const int bb = q % NRB;
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
#if OKC_R14A == 2 || OKC_R14A == 4
    // r14a: unit q's slot is free (every compute warp is past it): refill it with unit q + NS (every unit that needs a
    // refill has q < N - NS <= Nh, so this loop reaches it); mode 4: thread 0 refilled the first OKC_R14K units' slots
    if (lane == 0 && (OKC_R14A == 2 || q >= OKC_R14K) && q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);
#endif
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
          const float gt = round_bf16((h ? sm.y : sm.x) * gsc), up = round_bf16((h ? sm.w : sm.z) * gsc);
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      }
      if (OKC_WSH == 1 && q == nA - 1) {  // this CTA's phase A is done: credit its units to the jobs' counters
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
        const float v0f = round_bf16((h ? sm.y : sm.x) * gsc) * nw0, v1f = round_bf16((h ? sm.w : sm.z) * gsc) * nw1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
#if OKC_R12C
        if (gg < R12C_NC && tk < cnt)  // r12c: copy gg of this unit's partial (each copy has one reader: final item gg)
          st_keep_f32(R12C_PART(p) + ((size_t)(st + tk) * R12C_NC + gg) * RB_B + rb, sq);
#elif OKC_R8BD
        if (gg == 0 && tk < cnt)  // ss_cur() is this launch's global ss copy
          asm volatile("red.global.add.f32 [%0], %1;\n" ::"l"(ss_cur() + st + tk), "f"(sq) : "memory");
#else
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
#endif
      }
    }
  }
#if OKC_WSH > 1
  if (!OKC_R11S && !credited) credit_all();
#endif
#if !OKC_R12C
  __threadfence();
  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier
#endif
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
constexpr int WGS_PIECE = OKC_SC5 ? 8192 + 640 : OKC_SC6 ? 8192 + 768 : 9216;  // one warpgroup's weights in a stage (r6b: 6-bit scales, r9a: 5-bit)
static_assert(4 * WGS_PIECE + (OKC_SC5 ? 16 : 0) == UNIT_GB, "a WGS stage is 4 warpgroup pieces (+ r9a's 16 block bases)");
constexpr int WGS_XS = WGS_NT * 4096;           // an x slot: up to FT_T rows x 256 K
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;  // barrier indices
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int R6E_BAR = BX_E + WGS_NX;  // r6e: this CTA's first x slice has been issued (one arrival, x producer)
static_assert(R6E_BAR < 24, "r6e barrier");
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
#define OKC_WGSREORD 1  // WGS: phase A starts with the trailing partial unit (see wgs_split)
#define R14E_MH 1  // r14e: phase A of the M >= 64 kernel: the head share (s1 == 16) merges (r8a) when the others counted in
#define R14E_NATMAX 8  // r14e: M >= 64 kernel CTAs whose last phase-A stage is in a job of <= this many n-tiles walk
                       // phase A in natural order: their trailing share runs last and merges in registers (r8a)
#define OKC_GATHB 8  // WGS: x rows gathered per batch (loads first, then stores); 0 = one row at a time
#define OKC_WGSPR 1  // WGS: the x producer warp computes the stage ranges while the consumers gather
#define OKC_WGSDFIN 2  // WGS: stream-K split units finished by a designated share (see wgs_flush): bit0 phase A, bit1 phase B
#define OKC_WGSFCI 3
#define OKC_WGSGS 2  // WGS: k16 steps per wgmma commit group (4 serializes the N=16..32 variants at 96 registers: C7512)
// r7a: k16 steps per commit group per n-tile count. With setmaxnreg's 112 consumer registers 4 steps per group fit
// (one fence / commit / wait per load group instead of two: 8 instructions fewer per stage; micro -1.9..-3.1% cycles
// per stage at 8..64 tokens, accumulators bitwise equal). OKC_R7GS2MASK bit n-1 keeps 2 steps for NTT n.
#ifndef OKC_R7GS
#define OKC_R7GS 4
#endif
#ifndef OKC_R7GS2MASK
#define OKC_R7GS2MASK 0     // moe_fused<true> (M >= 64, NAT = false)
#endif
#ifndef OKC_R7GS2MASKN
#define OKC_R7GS2MASKN 240  // moe_fused<false> (M < 64, natural phase-A order): 4 steps at NTT 5..8 -> C7512 (bs32: no such jobs)
#endif
template <int NTT, bool NAT> __device__ __forceinline__ constexpr int wgs_gs() {
  return ((((NAT ? OKC_R7GS2MASKN : OKC_R7GS2MASK)) >> (NTT - 1)) & 1) ? 2 : OKC_R7GS;
}
// r7a: ring bookkeeping per stage: slot index and parity carried through the segment (no seq % 3 / seq / 3 per stage),
// and the loop copy releases the previous stage's x slot without testing prev (it always holds one there). Off: it saved
// one instruction per stage with GS 4 and restructured the GS 2 loop (468-instruction copy)
#ifndef OKC_R7RING
#define OKC_R7RING 0  // measured: -1 instruction per stage with GS 4 (ptxas re-adds selects); off
#endif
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
__device__ __forceinline__ int wgs_split(int pb, int g0, int g1, bool nat = false, int tntt = 99) {
  const int ue = ((g1 - 1) >> 4) << 4;  // first stage of the unit holding the range's last stage
  // r6e: nat (the M < 64 kernel) keeps the natural order: with T, H first every CTA reaches its unit boundaries at L mod
  // 16 stages (L = its range length, equal +-1 on all CTAs at uniform stage cost), i.e. all CTAs at the same moments
  // r14e: tntt = n-tiles of the job holding the range's last stage; <= R14E_NATMAX: natural order (see R14E_NATMAX)
  return (OKC_WGSREORD && !nat && pb == 0 && (g1 & 15) != 0 && ue > g0 && tntt > R14E_NATMAX) ? ue : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)
__device__ void r18c_ranges(const Params& p, Smem& S);  // r18c: the M < 64 kernel's copy (below wgs_ranges)
template <bool NAT>
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1, NAT, g1 > 0 ? (S.jC[(g1 - 1) >> 9] + 7) >> 3 : 0);
    const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job
    const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
#if OKC_R6E
      // r6e: staggered ring fill. All CTAs start their fills within ~2 us of each other; issued at once, the grid's
      // 3 x 36 KB per CTA (14 MB) is served interleaved and slot 0 lands near the end of that burst, with the CTA's
      // first x slice queued behind it (w4d). Hold the rest of the fill until the first x slice is out (1, 2, 4) or
      // slot 0 has landed (3, 4).
      if (OKC_R6E == 1 || OKC_R6E == 4) { if (n == 1) mbar_wait(S.bars + R6E_BAR, 0); }
      if (OKC_R6E == 2) { if (n == 2) mbar_wait(S.bars + R6E_BAR, 0); }
      if (OKC_R6E == 3) { if (n == 1) mbar_wait(S.bars + BW_F, 0); }
      if (OKC_R6E == 4) { if (n == 2) mbar_wait(S.bars + BW_F, 0); }
#endif
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_GS;
#if OKC_SC5 && OKC_SC5L == 2 && OKC_SC5BC
      const bool bcopy = i == 0 || gs == g0 || st == 0;  // r9a: a consumer segment starts at this stage
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bcopy ? UNIT_GB : UNIT_GC) : "memory");
#else
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_GB) : "memory");
#endif
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_GC), "r"(smem_u32(bar)) L2H_ARG : "memory");
#if OKC_SC5 && OKC_SC5L == 2
#if OKC_SC5BC
      if (bcopy)
#endif
      {  // r9a: the unit's 16 block bases (table after the copy's stages) -> the slot's last 16 bytes, same barrier
        const unsigned char* bsrc = base + (size_t)p.nloc * ((size_t)16 << ubl) * (size_t)UNIT_GS
                                    + (size_t)((S.jE[j] << ubl) + ub) * 16;
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 16, [%2];\n"
                     ::"r"(smem_u32(ring + ws * UNIT_BYTES + 4 * WGS_PIECE)), "l"(bsrc), "r"(smem_u32(bar)) : "memory");
      }
#endif
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
  }
}
#if R18C_SG
template <bool NAT>
__device__ __forceinline__ int r18c_count(const Smem& S);  // r18c SG (defined after wgs_gather)
#endif
// x producer: one bulk copy per stage (lane 0): the job's x slice for the stage is contiguous in xA (phase A, written
// by every CTA's gather pass at the start) or xB (phase B, written by the phase-A epilogues), N_pad x 512 B
constexpr int WGS_XROWS = EMAX + 8 * JMAX;  // padded rows of all jobs, upper bound
template <bool NAT>
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the
  // stage ranges while the consumers gather phase A's x
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1, NAT, g1 > 0 ? (S.jC[(g1 - 1) >> 9] + 7) >> 3 : 0);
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
        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire((w4a_reg() + W4A_FXR) + j) < npad) __nanosleep(32); }  // every row gathered
      }
      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire((w4a_reg() + W4A_FDAS) + j * 16 + st) < 8) __nanosleep(32); }
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
#if OKC_R6E
      if (n == 0) mbar_arrive1(S.bars + R6E_BAR);  // r6e: the weight producer may issue the rest of its ring fill
#endif
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
#if OKC_W4AE
  // w4a: the MAIN generation advances once per launch, after every CTA has read it: each CTA's x producer counts in
  // here (after its own CTA's prologue read it) and the last one bumps it. Off the critical path: the consumers are
  // still computing the stages this warp issued.
  {
    const int old = atomicAdd(p.flg + 2 + (S.gen & 1), 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.flg, 1);
  }
#endif
}
// r18c: the M < 64 kernel's producers (copies of wgs_wproducer / wgs_xproducer with the r18c edits: the ranges
// warm-up, its own wgs_ranges copy, the self-gathered fills); the M >= 64 kernel calls the base's untouched ones
template <bool NAT>
__device__ void r18c_wproducer(const Params& p, Smem& S, unsigned char* ring) {
#if R18C_WARM
  // r18c (r14b bit 128): warm the stage ranges' code (one thread, run by the x producer after routing, cold after the
  // judge's flush) on a small dummy job table in the x ring's first slot, which nothing writes before WS_JOIN. In the
  // M < 64 kernel (bs32) the ranges gate WS_JOIN (r18c stamps on lead20: ranges done 5.06, gather 4.86, WS_JOIN 5.12 us)
  if constexpr ((OKC_R18C & 4) || NAT) {  // (discarded in the M >= 64 kernel without bit 4)
    if ((threadIdx.x & 31) == 0) {
      static_assert(sizeof(Smem) <= WGS_XS, "r18c: the dummy table fits an x slot");
      Smem& D = *reinterpret_cast<Smem*>(ring + WGS_NS * UNIT_BYTES);
      D.njF = 0; D.njS = 6;  // six jobs of 8 / 16 / 24 tokens: the prefix, both searches and cta_of all run
      for (int j = 0; j < 6; ++j) D.jC[j] = 8 * (j % 3 + 1);
      r18c_ranges(p, D);  // the M < 64 kernel's own copy (see r18c_ranges)
    }
    __syncwarp();
  }
#endif
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1, NAT, g1 > 0 ? (S.jC[(g1 - 1) >> 9] + 7) >> 3 : 0);
    const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job
    const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
#if OKC_R6E
      // r6e: staggered ring fill. All CTAs start their fills within ~2 us of each other; issued at once, the grid's
      // 3 x 36 KB per CTA (14 MB) is served interleaved and slot 0 lands near the end of that burst, with the CTA's
      // first x slice queued behind it (w4d). Hold the rest of the fill until the first x slice is out (1, 2, 4) or
      // slot 0 has landed (3, 4).
      if (OKC_R6E == 1 || OKC_R6E == 4) { if (n == 1) mbar_wait(S.bars + R6E_BAR, 0); }
      if (OKC_R6E == 2) { if (n == 2) mbar_wait(S.bars + R6E_BAR, 0); }
      if (OKC_R6E == 3) { if (n == 1) mbar_wait(S.bars + BW_F, 0); }
      if (OKC_R6E == 4) { if (n == 2) mbar_wait(S.bars + BW_F, 0); }
#endif
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_GS;
#if OKC_SC5 && OKC_SC5L == 2 && OKC_SC5BC
      const bool bcopy = i == 0 || gs == g0 || st == 0;  // r9a: a consumer segment starts at this stage
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bcopy ? UNIT_GB : UNIT_GC) : "memory");
#else
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_GB) : "memory");
#endif
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_GC), "r"(smem_u32(bar)) L2H_ARG : "memory");
#if OKC_SC5 && OKC_SC5L == 2
#if OKC_SC5BC
      if (bcopy)
#endif
      {  // r9a: the unit's 16 block bases (table after the copy's stages) -> the slot's last 16 bytes, same barrier
        const unsigned char* bsrc = base + (size_t)p.nloc * ((size_t)16 << ubl) * (size_t)UNIT_GS
                                    + (size_t)((S.jE[j] << ubl) + ub) * 16;
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 16, [%2];\n"
                     ::"r"(smem_u32(ring + ws * UNIT_BYTES + 4 * WGS_PIECE)), "l"(bsrc), "r"(smem_u32(bar)) : "memory");
      }
#endif
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
  }
}
template <bool NAT>
__device__ void r18c_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the
  // stage ranges while the consumers gather phase A's x
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  if ((threadIdx.x & 31) == 0) {  // r18c: the M < 64 kernel runs its own copy (warmed by the weight producer)
    if constexpr (NAT) r18c_ranges(p, S);
    else wgs_ranges(p, S);
  }
  __syncwarp();
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
#if R18C_SG
  [[maybe_unused]] const int r18c_nsg = R18C_SGK(NAT) ? r18c_count<NAT>(S) : 0;  // r18c: the consumers filled phase A's first r18c_nsg x slots
#endif
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1, NAT, g1 > 0 ? (S.jC[(g1 - 1) >> 9] + 7) >> 3 : 0);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
#pragma unroll 1
    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
#if R18C_SG
      if constexpr (R18C_SGK(NAT)) {  // (discarded in a kernel without SG: it compiles from the base's exact source path)
        if (!pb && i < r18c_nsg) { if (++xs == WGS_NX) { xs = 0; xph ^= 1; } continue; }  // r18c: self-gathered slot
      }
#endif
      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
      if (j != curj) {
        curj = j;
        npad = ((S.jC[j] + 7) >> 3) << 3;
        jb = xsrc + (size_t)S.jrow[j] * HD;
        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire((w4a_reg() + W4A_FXR) + j) < npad) __nanosleep(32); }  // every row gathered
      }
      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire((w4a_reg() + W4A_FDAS) + j * 16 + st) < 8) __nanosleep(32); }
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
#if OKC_R6E
      if (n == 0) mbar_arrive1(S.bars + R6E_BAR);  // r6e: the weight producer may issue the rest of its ring fill
#endif
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
#if OKC_W4AE
  // w4a: the MAIN generation advances once per launch, after every CTA has read it: each CTA's x producer counts in
  // here (after its own CTA's prologue read it) and the last one bumps it. Off the critical path: the consumers are
  // still computing the stages this warp issued.
  {
    const int old = atomicAdd(p.flg + 2 + (S.gen & 1), 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.flg, 1);
  }
#endif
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
        {  // r13a: padding rows (cnt <= r < npad) are written too, as zeros (zero-operand wgmma columns)
          const int ntt = (cnt + 7) >> 3;
          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));
          v[k] = make_uint4(0u, 0u, 0u, 0u);
          if (r < cnt) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD);
            const int kn = tid * 8;
            const int kp = (kn & ~0x36) | ((kn & 0x06) << 3) | ((kn & 0x30) >> 3);
            v[k] = make_uint4(__ldg(src + kp / 2), __ldg(src + kp / 2 + 8),
                             __ldg(src + kp / 2 + 16), __ldg(src + kp / 2 + 24));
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
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"((w4a_reg() + W4A_FXR) + jj), "r"(e - q) : "memory");
      q = e;
    }
  }
}
#if R18C_SG
// r18c SG: how many of phase A's first stages (the x producer's first fills, same order: [sp, g1) then [g0, sp)) the
// consumers gather themselves: at most R18C_NSG, and only while their slices fit one batch of the 256 copying threads
// (R18C_GB 16-B chunks each); the x producer computes the same count from the same tables
template <bool NAT>
__device__ __forceinline__ int r18c_count(const Smem& S) {
  if ((OKC_R18C & 16) && !NAT) return 0;  // bit 16: SG in the M < 64 kernel (bs32) only
  const int g0 = S.wgr[0], g1 = S.wgr[1], nmax = min(R18C_NSG, g1 - g0);
  int k = 0;
  if (nmax > 0) {
    int gs = wgs_split(0, g0, g1, NAT, g1 > 0 ? (S.jC[(g1 - 1) >> 9] + 7) >> 3 : 0), tot = 0;
    for (; k < nmax; ++k) {
      tot += ((S.jC[gs >> 9] + 7) >> 3) << 8;  // a slice: n-tiles x 8 rows x 32 chunks of 16 B
      if (tot > R18C_GB * R18C_CP) break;
      if (++gs == g1) gs = g0;
    }
  }
  return k;
}
// r18c SG: the copying threads (R18C_SGW 0: all consumer threads; 1: warpgroups 2-3) copy those slices from the token rows into x ring slots 0.., byte for byte what the gather pass
// writes to xA and the x producer would copy (wgmma B core matrices [n8][32 k8][8 rows][16 B], k permuted as in
// wgs_gather, padding rows zero); the rows are in L2 (r14b's entry prefetch, the gather pass just read them). With
// R18C_SGW 1 warpgroups 0-1 go straight into the stage code (its first, cold fetch overlaps the copy) and the last copier
// to finish (a shared counter, no named barrier: one inside this branch broke the stage loops' uniform datapath) arrives
template <bool NAT>
__device__ __forceinline__ void r18c_selfgather(const Params& p, Smem& S, unsigned char* ring) {
  const int t = (int)threadIdx.x - (R18C_SGW ? 256 : 0);
  if (t >= 0) {
    const int nsg = r18c_count<NAT>(S);
    if (nsg > 0) {
      const int g0 = S.wgr[0], g1 = S.wgr[1];
      int gs = wgs_split(0, g0, g1, NAT, g1 > 0 ? (S.jC[(g1 - 1) >> 9] + 7) >> 3 : 0);
      int jn1 = 0, jn2 = 0, sn1 = 0, sn2 = 0;
      const int jn0 = gs >> 9, sn0 = gs & 15;
      int e1 = (((S.jC[jn0] + 7) >> 3) << 8), e2 = e1, et = e1;
      if (R18C_NSG > 1 && nsg > 1) {
        if (++gs == g1) gs = g0;
        jn1 = gs >> 9; sn1 = gs & 15;
        e2 = e1 + (((S.jC[jn1] + 7) >> 3) << 8); et = e2;
        if (R18C_NSG > 2 && nsg > 2) {
          if (++gs == g1) gs = g0;
          jn2 = gs >> 9; sn2 = gs & 15;
          et = e2 + (((S.jC[jn2] + 7) >> 3) << 8);
        }
      }
      // element f (slice n = [e_n, e_n+1), multiples of 256): row r = ((f - e_n) >> 8) * 8 + (f & 7), 16-B chunk
      // (f >> 3) & 31; f = t + R18C_CP k keeps f & 255, so the chunk, row-in-n8 and permuted k offset are per thread
      const uint32_t xr = smem_u32(ring + WGS_NS * UNIT_BYTES);
      const int r7 = t & 7, kn0 = ((t >> 3) & 31) * 8;
      const int kp0 = ((kn0 & ~0x36) | ((kn0 & 0x06) << 3) | ((kn0 & 0x30) >> 3)) >> 1;  // u32 offset of the first load
      uint4 v[R18C_GB];
#pragma unroll
      for (int k = 0; k < R18C_GB; ++k) {
        const int f = t + R18C_CP * k, n = (f >= e1) + (f >= e2);
        const int r = (((f - (n == 0 ? 0 : n == 1 ? e1 : e2)) >> 8) << 3) | r7, j = n == 0 ? jn0 : n == 1 ? jn1 : jn2;
        v[k] = make_uint4(0u, 0u, 0u, 0u);
        if (f < et && r < S.jC[j]) {
          const uint32_t* src = reinterpret_cast<const uint32_t*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD)
                                + (n == 0 ? sn0 : n == 1 ? sn1 : sn2) * 128 + kp0;
          v[k] = make_uint4(__ldg(src), __ldg(src + 8), __ldg(src + 16), __ldg(src + 24));
        }
      }
#pragma unroll
      for (int k = 0; k < R18C_GB; ++k) {
        const int f = t + R18C_CP * k, n = (f >= e1) + (f >= e2);
        const uint32_t da = xr + (uint32_t)(n * WGS_XS + (f - (n == 0 ? 0 : n == 1 ? e1 : e2)) * 16);
        if (f < et) asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"r"(da), "r"(v[k].x), "r"(v[k].y), "r"(v[k].z), "r"(v[k].w) : "memory");
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // generic-proxy writes -> the wgmma (async proxy) reads
#if R18C_SGW
      uint32_t old;
      asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], 1;\n" : "=r"(old) : "r"(smem_u32(S.bars + R18C_CNT)) : "memory");
      if (old == R18C_CP - 1)  // the last copier: every copier's slots are written
        for (int n = 0; n < nsg; ++n) mbar_arrive1(S.bars + BX_F + n);  // fill n is complete (phase 0, no tx)
#else
      CTA_SYNC();
      if (t < nsg) mbar_arrive1(S.bars + BX_F + t);  // slot t's fill n = t is complete (phase 0, no tx)
#endif
    }
    R18C_SGST();
  }
}
#endif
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
    const int orig_col = r16 * 8 + g;
    const int col = (orig_col & ~0x36) | ((orig_col & 0x06) << 3) | ((orig_col & 0x30) >> 3);
    const int ntt = (cnt + 7) >> 3;
    const float gsc = p.gsA[e] * TWO62;
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      {  // r13a: padding tokens (cnt <= tk < npad) store 0 (zero-operand wgmma columns in phase B)
        const float gt = round_bf16(d4[h] * gsc), up = round_bf16(d4[2 + h] * gsc);
        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16(tk < cnt ? probe_q(v) : 0.f));
      }
    }
  } else {
    // y rows only: the per-route sum of squares is formed by the final pass from these rows (no shuffles / atomics)
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = p.gsB[e] * TWO62;
    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))), w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8)));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), round_bf16(d4[h] * gsc) * w0);
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), round_bf16(d4[2 + h] * gsc) * w1);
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
#if OKC_R12A && OKC_R12H
  if (PB && pd.kind == 1) {  // r12a: a relaxed per-warp count (a hint for the token finals; the rows carry their own presence)
    if ((tid & 31) == 0) asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;\n" ::"l"((w4a_reg() + W4A_FDB) + j) : "memory");
    pd.kind = 0;
    return;
  }
#endif
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  if (pd.kind == 1) {
    // release (cumulative over the warpgroup's epilogue stores ordered by the barrier); pairs with the producer's
    // acquire. Unit ub wrote inter columns ub*128 .. +127: half of phase B stage ub / 2
    // w4a: phase B releases the job's doneB (the token finals wait for it)
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(PB ? (w4a_reg() + W4A_FDB) + j : (w4a_reg() + W4A_FDAS) + j * 16 + (ub >> 1)), "r"((OKC_R18P && !PB) ? 1 + pd.nst : 1) : "memory");  // r18a pairing: + the carried unit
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
  if (!PB || (OKC_W4AE && !OKC_R12A)) {  // r12a: phase B's rows carry their own presence (no doneB)
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(PB ? (w4a_reg() + W4A_FDB) + j : (w4a_reg() + W4A_FDAS) + j * 16 + (ub >> 1)), "r"(1) : "memory");
  }
#if OKC_R12A && OKC_R12H
  if (PB && (tid & 31) == 0)  // r12a: the finisher's per-warp hint count (no barrier / fence)
    asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;\n" ::"l"((w4a_reg() + W4A_FDB) + j) : "memory");
#endif
}
// r14d EP: phase-B y tile with its operands (raw gsB[e] float, raw post_norm_w bf16 bits at n0 / n0 + 8) loaded at the
// segment start; the same arithmetic as wgs_epi_tile<true>
__device__ __forceinline__ void r14d_epi_b(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4, float gsr,
                                           uint32_t w0r, uint32_t w1r) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j];
  const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
  const float gsc = gsr * TWO62;
  const float w0 = 1.f + __uint_as_float(w0r << 16), w1 = 1.f + __uint_as_float(w1r << 16);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int tk = tok0 + h;
    if (tk < cnt) {
      st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), round_bf16(d4[h] * gsc) * w0);
      st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), round_bf16(d4[2 + h] * gsc) * w1);
    }
  }
}
// r14d PK: thread 0 of the warpgroup, if its peek flag is set: the acquire fence (before the merge's warpgroup barrier)
__device__ __forceinline__ void r14d_acq(uint32_t wt, const int* flag) {
  asm volatile("{\n .reg .pred p;\n .reg .s32 c;\n mov.s32 c, 0;\n setp.eq.u32 p, %0, 0;\n @p ld.shared.s32 c, [%1];\n"
               " setp.ne.s32 p, c, 0;\n @p fence.acq_rel.gpu;\n}\n"
               ::"r"(wt), "r"((unsigned)__cvta_generic_to_shared(flag)) : "memory");
}
#if OKC_R14D & 8
// r14d SP: the two-share partial area (after the fixup area); a trailing share polls its partner's partial (each word is
// written once per launch by one store of the head share; a float4 is complete when none of its words is 0xFFFFFFFF),
// adds it as red.add would have into the zeroed slot (add.rn.ftz) and writes the sentinel back (its only reader)
__device__ __forceinline__ float* r14d_sp(const Params& p) { return p.ybuf + (size_t)EMAX * HD + WGS_FIXF; }
__device__ __forceinline__ float r14d_addftz(float a, float b) {  // = red.global.add.f32 arithmetic (RN, ftz), as r8a_addftz
  float r;
  asm("add.rn.ftz.f32 %0, %1, %2;\n" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
template <int NTT>
__device__ __forceinline__ void r14d_sp_merge(float* spb, float (&d)[WGS_NT][4]) {
  // all n-tiles' loads in flight at once (one L2 round trip); with OKC_R14D bit4, NTT > 4 polls two n-tiles at a time
  // (fewer live registers after the wide loops)
  constexpr int NB = ((OKC_R14D & 16) && NTT > 4) ? 2 : NTT;
#pragma unroll
  for (int nt0 = 0; nt0 < NTT; nt0 += NB) {
    uint4 v[NB];
    uint32_t bad;
    do {
      bad = 0u;
#pragma unroll
      for (int k = 0; k < NB; ++k)
        if (nt0 + k < NTT) { v[k] = r12a_ld4(reinterpret_cast<const uint4*>(spb + (nt0 + k) * 512)); bad |= r12a_bad(v[k]); }
    } while (__any_sync(0xffffffffu, bad != 0u));
#pragma unroll
    for (int k = 0; k < NB; ++k)
      if (nt0 + k < NTT) {
        const int nt = nt0 + k;
        d[nt][0] = r14d_addftz(__uint_as_float(v[k].x), d[nt][0]); d[nt][1] = r14d_addftz(__uint_as_float(v[k].y), d[nt][1]);
        d[nt][2] = r14d_addftz(__uint_as_float(v[k].z), d[nt][2]); d[nt][3] = r14d_addftz(__uint_as_float(v[k].w), d[nt][3]);
        r12a_st4(reinterpret_cast<uint4*>(spb + nt * 512));
      }
  }
}
#endif
// one segment (stages [s0, s1) of unit u) on NTT n-tiles: accumulate, then finish (whole unit) or hand off (split)
// r8a: thread 0 of the warpgroup (wt == 0) looks up whether every other share of a split unit has counted in
// (acquire), branch-free; the flag goes to a shared word read after a warpgroup barrier
__device__ __forceinline__ void r8a_cnt_peek(const int* fc, int want, int* flag, uint32_t wt) {
  asm volatile("{\n .reg .pred p, q;\n .reg .s32 c;\n mov.s32 c, 0;\n setp.eq.u32 p, %0, 0;\n @p ld.acquire.gpu.global.b32 c, [%1];\n"
               " setp.eq.s32 q, c, %2;\n selp.s32 c, 1, 0, q;\n @p st.shared.s32 [%3], c;\n}\n"
               ::"r"(wt), "l"(fc), "r"(want), "r"((unsigned)__cvta_generic_to_shared(flag)) : "memory");
}
__device__ __forceinline__ float r8a_addftz(float a, float b) {  // = red.global.add.f32 arithmetic (RN, ftz)
  float r;
  asm("add.rn.ftz.f32 %0, %1, %2;\n" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
template <bool PB, int NTT, bool NAT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd) {
  const int tid = threadIdx.x, lane = tid & 31;
  const int warp = WARP_IDX(tid);
  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  constexpr bool MRG = PB ? ((OKC_R8MRG & 2) != 0) : ((NAT && (OKC_R8MRG & 1) != 0) || (!NAT && R14E_MH));  // r8a register-merge finisher (r14e: + phase A of the M >= 64 kernel)
  // r14e: the merging share: the trailing share (stage 0) in phase B and the natural-order phase A; in phase A of the
  // M >= 64 kernel the head share (stage 15: later in time under the reorder) and, for jobs of <= R14E_NATMAX n-tiles
  // (whose CTAs walk phase A in natural order: wgs_split), the trailing share too
  // (nh2: a head share's partner is the previous CTA's trailing share, whose unit is this one: for jobs of <= R14E_NATMAX
  // n-tiles that CTA ran it last (natural order), so only the trailing share is a candidate; above, only the head share)
  const bool mcand = (!PB && !NAT) ? (NTT <= R14E_NATMAX ? s0 == 0 : s1 == 16) : (s0 == 0);
  const uint32_t k16c = 16u + p.zero;  // opaque 16: the scale decode's multiply stays an IMAD (FMA pipe)
#if OKC_SC6
  const uint32_t c6c = SC6C + p.zero;  // opaque: the 6-bit decode's OR constant stays in a register
  (void)g;
#endif
#if OKC_SC5
  // r9a: kk5 = K | K << 16 of this warp's 16-row block (its base byte rides at the end of every stage; read in the
  // segment's first stage); m5: pair 3's multiplier (opaque only with OKC_SC5M)
  uint32_t kk5 = 0;
  const uint32_t m5 = 0x00800800u + (OKC_SC5M ? p.zero : 0u);
  (void)g;
#endif
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  // r14d EP: the epilogue operands, loaded now (consumed after the stage loop); PK: the relaxed count peek
  constexpr bool R14EP = PB && (OKC_R14D & 2) && NTT <= 4;
  constexpr bool R14PK = PB && MRG && (OKC_R14D & 4) && NTT <= 4;
  float r14g = 0.f;
  uint32_t r14w0 = 0u, r14w1 = 0u;
  if constexpr (R14EP) {
    const int n0 = ((u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp) * 16 + g;
    r14g = p.gsB[S.jE[u >> UBL]];
    r14w0 = __bfloat16_as_ushort(__ldg(p.normw + n0));
    r14w1 = __bfloat16_as_ushort(__ldg(p.normw + n0 + 8));
  }
  int r14c = 0;
#if OKC_R14D & 8
  constexpr bool R18A = !PB && R18SPA && NTT <= R18SPAN && ((R18SPAK >> (NAT ? 1 : 0)) & 1);  // r18b SPA in this instance
  const bool r14t = slot >= 0 && mcand && !((PB || R18A) && ((S.r14sp >> (PB ? 0 : 2)) & 1));  // r14d SP (r18b SPA: + phase A): a two-share trailing share needs no peek
#else
  const bool r14t = slot >= 0 && mcand;
#endif
  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)
  // k16 steps per commit group: the whole function shares one register budget (96 at 544 threads) and ptxas
  // serializes every wgmma if any pipeline does not fit (C7512), so the wide-N variants commit 2 steps at a time
  constexpr int GS = wgs_gs<NTT, NAT>();
  static_assert(GS == 2 || GS == 4, "k16 steps per commit group");
  constexpr int FCI = OKC_WGSFCI * OKC_WGSGS / GS;  // the deferred flush after the same k16 step (8) for every GS
  uint32_t af[2][GS][4];
  int prev = -1;  // x slot the last committed group may still read
  // slot-0 descriptor and code pointer, once per segment: a stage adds its slot's offset (the address field cannot
  // carry: shared addresses >> 4 stay below 2^14) instead of rebuilding the descriptor (~8 uniform ops per stage)
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
#if OKC_R7RING
  static_assert(WGS_NS == WGS_NX, "one slot index for both rings");
  int rws = seq % WGS_NS;
  uint32_t rph = (uint32_t)(seq / WGS_NS) & 1u;
#endif
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
#if OKC_R7RING
    const int ws = rws, xs = rws;
    const uint32_t wpar = rph, xpar = rph;
#else
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    const uint32_t wpar = (uint32_t)(seq / WGS_NS) & 1u, xpar = (uint32_t)(seq / WGS_NX) & 1u;
#endif
    wgs_wait(S.bars + BW_F + ws, wpar, 3000000 + seq);
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
#if OKC_SC5
    if constexpr (FIRST)  // the block base b0 -> kk5 = ((b0 << 4) + 0x5C00) in both halves, once per segment
      kk5 = (uint32_t)ring[ws * UNIT_BYTES + 4 * WGS_PIECE + wg * 4 + wp] * 0x00100010u + 0x5C005C00u;
#endif
    wgs_wait(S.bars + BX_F + xs, xpar, 4000000 + seq);
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
    // codes and scales one 4-step group at a time (fewer live registers)
    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
#if OKC_SC6
    // r6b: the lane's 4 scale pairs of the stage (load groups lg = 0..3) as one 48-bit group: word at [warp][lane]
    // u32 (512 B), its h at [warp][lane] u16 after them (256 B)
    const uint32_t scw = *reinterpret_cast<const uint32_t*>(pc + 8192 + (wp * 32 + lane) * 4);
    const uint32_t sch = *reinterpret_cast<const unsigned short*>(pc + 8192 + 512 + (wp * 32 + lane) * 2);
#elif OKC_SC5
    // r9a: the lane's 40-bit group: word at [warp][lane] u32 (512 B), its byte c at [warp][lane] u8 after them (128 B)
    const uint32_t scw = *reinterpret_cast<const uint32_t*>(pc + 8192 + (wp * 32 + lane) * 4);
    const uint32_t scc = pc[8192 + 512 + wp * 32 + lane];
#else
    uint32_t scn = *reinterpret_cast<const unsigned short*>(pc + 8192 + (wp * 8 + g) * 8 + (lane & 3) * 2);
#endif
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
#if OKC_SC6
      const uint32_t sgp = sc6_pair(lg, scw, sch, k16c, c6c);
#elif OKC_SC5
      const uint32_t sgp = sc5_pair(lg, scw, scc, k16c, kk5, m5);
#else
      const uint32_t sgp = __byte_perm(scn, 0u, 0x4140u) * k16c + 0x5C005C00u;
#endif
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
#if !OKC_SC6 && !OKC_SC5
        scn = *reinterpret_cast<const unsigned short*>(pc + 8192 + (((lg + 1) * 4 + wp) * 8 + g) * 8 + (lane & 3) * 2);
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
          // scales stored [j][h] (rows g, g+8 of step j side by side): one PRMT + one IMAD build both rows' scales in
          // one bf16x2, and the multiplies broadcast its halves (HMUL2 .H0_H0 / .H1_H1): 2 instructions per k16 fewer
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
#if OKC_R7RING
          // the previous stage's last group just retired: its x slot is free (a segment's first stage has none)
          if constexpr (!FIRST) { if (lane == 0) mbar_arrive1(S.bars + BX_E + prev); }
#else
          if (prev >= 0) {  // the previous stage's last group just retired: its x slot is free
            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
            prev = -1;
          }
#endif
        }
        // the previous segment's deferred work, behind group OKC_WGSFCI of the first stage (scout: CI 3 lets this WG's
        // own red.adds / epilogue stores drain a little longer before the count / release atomics: +0.5-1%)
        if (FIRST && ci == FCI && pd.kind) wgs_flush<PB>(p, S, pd);
      }
    }
    prev = xs;
    if constexpr (FIRST && R14PK) {  // r14d PK: the count loaded at the segment start -> the flag (thread 0)
      asm volatile("{\n .reg .pred p, q;\n .reg .s32 c;\n setp.ne.u32 p, %0, 0;\n setp.eq.s32 q, %1, %2;\n selp.s32 c, 1, 0, q;\n"
                   " @p st.shared.s32 [%3], c;\n}\n"
                   ::"r"((wt == 0 && r14t) ? 1u : 0u), "r"(r14c), "r"(16 - (s1 - s0)),
                   "r"((unsigned)__cvta_generic_to_shared(&S.uslot[4 + wg])) : "memory");
    }
#if OKC_R7RING
    if (rws == WGS_NS - 1) { rws = 0; rph ^= 1u; } else ++rws;
#else
    ++seq;
#endif
  };
#if OKC_R8MRG
  // r8a: the trailing share of a split unit (it holds stage 0 and, in natural order, runs at its CTA's phase end, long
  // after the other shares): look their count up now, so the answer is back by the segment end (S.uslot is unused by
  // the WGS build)
  if constexpr (R14PK) {  // r14d PK: relaxed load now, consumed at the end of the first stage
    asm volatile("{\n .reg .pred p;\n setp.ne.u32 p, %1, 0;\n @p ld.relaxed.gpu.global.b32 %0, [%2];\n}\n"
                 : "+r"(r14c) : "r"((wt == 0 && r14t) ? 1u : 0u), "l"(wgs_cnt(p, PB) + (r14t ? slot : 0) * 4 + wg) : "memory");
  } else if constexpr (MRG) { if (r14t) r8a_cnt_peek(wgs_cnt(p, PB) + slot * 4 + wg, 16 - (s1 - s0), &S.uslot[4 + wg], wt); }
#endif
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});
#if OKC_R7RING
  seq += s1 - s0;
#endif
  wg_wait<0>();
  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
  if (OKC_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }
#if OKC_R14D & 8
  bool r14sm = false;  // r14d SP: this trailing share merged its partner's partial (whole-unit epilogue follows)
  if constexpr (PB || R18A) {  // r18b SPA: phase A too (flags in S.r14sp bits 2 / 3, its own sentinel area)
    if (slot >= 0) {
      const int r14f = PB ? S.r14sp : (S.r14sp >> 2);
      float* spb = r14d_sp(p) + (PB ? (size_t)0 : (size_t)WGS_SLOTS * 4 * WGS_FIXW) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
      if (s0 != 0 && s1 == 16 && (r14f & 2)) {  // head share of a two-share unit: the partial as data, nothing deferred
#pragma unroll
        for (int nt = 0; nt < NTT; ++nt)
          asm volatile("st.relaxed.gpu.global.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(spb + nt * 512), "f"(d[nt][0]),
                       "f"(d[nt][1]), "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
        pd.kind = 0;
        return;
      }
      if (s0 == 0 && (r14f & 1)) { r14d_sp_merge<NTT>(spb, d); r14sm = true; }
    }
  }
  if (slot >= 0 && !r14sm) {  // a share of a unit split between CTAs: add it now, count it later (deferred)
#else
  if (slot >= 0) {  // a share of a unit split between CTAs: add it now, count it later (deferred)
#endif
    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#if OKC_R8MRG
    // r8a: the trailing share and every other share has counted in: merge their summed partial into the registers
    // (one RN/ftz add of the same two floats, as red.add computes it: the same value as the read-back path), zero the
    // fixup slot for the next launch and fall through to the whole-unit epilogue (shared code) and its deferred
    // doneA / doneB release, instead of red.add + count (an atomic round trip after the adds drain) + read-back
    bool r8m = false;
    if constexpr (MRG) {
      if (mcand) {
        if constexpr (R14PK) r14d_acq(wt, &S.uslot[4 + wg]);
        asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
        if (S.uslot[4 + wg]) {
          if constexpr (!R14PK) asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#pragma unroll
          for (int nt0 = 0; nt0 < NTT; nt0 += 2) {
            float4 v[2];
#pragma unroll
            for (int k = 0; k < 2; ++k)
              if (nt0 + k < NTT) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));
#pragma unroll
            for (int k = 0; k < 2; ++k)
              if (nt0 + k < NTT) {
                *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
                d[nt0 + k][0] = r8a_addftz(v[k].x, d[nt0 + k][0]); d[nt0 + k][1] = r8a_addftz(v[k].y, d[nt0 + k][1]);
                d[nt0 + k][2] = r8a_addftz(v[k].z, d[nt0 + k][2]); d[nt0 + k][3] = r8a_addftz(v[k].w, d[nt0 + k][3]);
              }
          }
          if (wt == 0) *(wgs_cnt(p, PB) + slot * 4 + wg) = 0;
          r8m = true;
        }
      }
    }
    if (!r8m) {
#endif
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),
                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");
    // kind 3: this share finishes the unit (designated finisher, OKC_WGSDFIN): phase A the share holding stage 15,
    // phase B the one holding stage 0
    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
    return;
#if OKC_R8MRG
    }
#endif
  }
  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
  if constexpr (R14EP) {
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) r14d_epi_b(p, S, j, r16, nt, d[nt], r14g, r14w0, r14w1);
  } else {
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
  }
  if (!PB || (OKC_W4AE && (!OKC_R12A || OKC_R12H))) pd = WgsPend{1, u, -1, 0};  // the doneA (w4a: doneB) release waits until the stores are done: deferred
}
template <bool PB, bool NAT>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {
  // (__forceinline__: outlined by NVVM when it grows, a CALL that makes ptxas serialize every wgmma, C7510)
  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1, NAT, g1 > 0 ? (S.jC[(g1 - 1) >> 9] + 7) >> 3 : 0), ge = g1;;) {
    if (gs >= ge) {  // [sp, g1) done: then [g0, sp); the bounds come back from smem (no extra live state)
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1, NAT, a1 > 0 ? (S.jC[(a1 - 1) >> 9] + 7) >> 3 : 0);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    // a unit split between CTAs: its fixup slot is the CTA holding its first stage
#if OKC_SCHEDCACHE
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : S.sched_owner[PB]);
#else
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
#endif
    const int ntt = (S.jC[u >> UBL] + 7) >> 3;
#if OKC_R18P
    const bool r18cy = !PB && pd.kind == 0 && pd.slot == -2;  // r18a pairing: unit u - 1 handed its release to this one
#endif
    switch (ntt) {
      case 1: wgs_seg<PB, 1, NAT>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 2: wgs_seg<PB, 2, NAT>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 3: wgs_seg<PB, 3, NAT>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 4: wgs_seg<PB, 4, NAT>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 5: wgs_seg<PB, 5, NAT>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 6: wgs_seg<PB, 6, NAT>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      case 7: wgs_seg<PB, 7, NAT>(p, S, ring, u, s0, s1, slot, seq, pd); break;
      default: wgs_seg<PB, 8, NAT>(p, S, ring, u, s0, s1, slot, seq, pd); break;
    }
#if OKC_R18P
    // r18a pairing: phase-A units u (even ub) and u + 1 feed the same doneA counter (one phase-B stage). When this walk
    // runs u + 1 next as a whole unit, u's release waits for it (the counter cannot complete before u + 1's stores
    // anyway): kind 0 with slot -2 carries the count, and u + 1's deferred release adds 2 (one bar.sync + MEMBAR fewer)
    if (!PB && pd.kind == 1) {  // this segment ended in a whole-unit epilogue (wgs_seg's deferred doneA release)
      if (r18cy) pd.nst = 1;
      else if ((u & 1) == 0 && s1 - s0 == 16 && gs + 32 <= ge) pd = WgsPend{0, u, -2, 1};
    }
#endif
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
  if (nj == 0) return 0;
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
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G);
// r22a: the stage-range planner with fewer serial steps (the same S.wgr / S.sched_owner / S.r14sp as lead24's
// wgs_ranges for every job list: lab/muse_moe_w4a16/r22a_chk.py). x producer lane 0, between bar 7 and WS_JOIN.
// floor(d / cs) for d < 2^17, 1 <= cs <= 255: rcp.approx (<= 1 ulp) leaves q or q - 1, one fix-up (r22a_chk.py exhaustive)
__device__ __forceinline__ int r22a_qdiv(uint32_t d, uint32_t cs) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(__uint2float_rn(cs)));
  uint32_t q = __float2uint_rz(__uint2float_rn(d) * r);
  if (d - q * cs >= cs) ++q;
  return (int)q;
}
__device__ __forceinline__ void r22a_ranges_body(Smem& S) {
  static_assert(OKC_SCHEDCACHE, "r22a: sched_owner");
  static_assert((uint64_t)JMAX * 512 * 255 * WGS_SLOTS < (1ull << 32), "r22a: tot * (c + 2) and xe * G in 32 bits");
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
  if (nj == 0) {
    S.wgr[0] = S.wgr[1] = S.wgr[2] = S.wgr[3] = 0;
    S.sched_owner[0] = S.sched_owner[1] = 0;
#if OKC_R14D & 8
    S.r14sp = 0;
#endif
    return;
  }
  const uint32_t G = gridDim.x, c = blockIdx.x, tA = S.wtot, tB = S.wtotB;
  // cost positions of this CTA's range ends (c == G - 1: x = tot, which the clamped search turns into nj << (9 - pb))
  const uint32_t x0 = tA * c / G, x1 = tA * (c + 1) / G, x2 = tB * c / G, x3 = tB * (c + 1) / G;
  // last job with prefix <= x (prefix strictly increasing, prefix[0] = 0): four searches, fixed steps, side by side
  const int hi = nj - 1;
  int l0 = 0, l1 = 0, l2 = 0, l3 = 0;
#pragma unroll 1
  for (int st = 1 << (31 - __clz(hi | 1)); st > 0; st >>= 1) {
    const int t0 = min(l0 + st, hi), t1 = min(l1 + st, hi), t2 = min(l2 + st, hi), t3 = min(l3 + st, hi);
    const uint32_t v0 = S.wcp[t0], v1 = S.wcp[t1], v2 = S.wcpB[t2], v3 = S.wcpB[t3];
    if (v0 <= x0) l0 = t0;
    if (v1 <= x1) l1 = t1;
    if (v2 <= x2) l2 = t2;
    if (v3 <= x3) l3 = t3;
  }
  const uint32_t p0 = S.wcp[l0], p1 = S.wcp[l1], p2 = S.wcpB[l2], p3 = S.wcpB[l3];
  const uint32_t c0 = wgs_cost(0, S.jC[l0]), c1 = wgs_cost(0, S.jC[l1]), c2 = wgs_cost(1, S.jC[l2]), c3 = wgs_cost(1, S.jC[l3]);
  const int q0 = r22a_qdiv(x0 - p0, c0), q1 = r22a_qdiv(x1 - p1, c1), q2 = r22a_qdiv(x2 - p2, c2), q3 = r22a_qdiv(x3 - p3, c3);
  const int a0 = (l0 << 9) + q0, a1 = (l1 << 9) + q1, b0 = (l2 << 8) + q2, b1 = (l3 << 8) + q3;
  S.wgr[0] = a0; S.wgr[1] = a1; S.wgr[2] = b0; S.wgr[3] = b1;
  // sched_owner: the CTA holding the first stage of g0's unit (job l0 / l2, stage q & ~15 of it): before c (its cost
  // interval ends at or before x0), the largest k with k*tot <= xe*G - 1 (= wgs_cta_of), almost always c - 1
  int oA = (int)c, oB = (int)c;
  if (a0 < a1 && (a0 & 15)) {
    const uint32_t v = (p0 + (uint32_t)((q0 & ~15) + 1) * c0) * G - 1u;
    int k = (int)c - 1;
#pragma unroll 1
    while ((uint32_t)k * tA > v) --k;
    oA = k;
  }
  if (b0 < b1 && (b0 & 15)) {
    const uint32_t v = (p2 + (uint32_t)((q2 & ~15) + 1) * c2) * G - 1u;
    int k = (int)c - 1;
#pragma unroll 1
    while ((uint32_t)k * tB > v) --k;
    oB = k;
  }
  S.sched_owner[0] = oA; S.sched_owner[1] = oB;
#if OKC_R14D & 8
  // r14d SP: the trailing share's unit ends in job l3 at stage (q3 | 15), past this range (CTA >= c + 1): its holder is
  // c + 1 iff that stage's cost end xe has xe*G <= (c + 2)*tot (c <= G - 2 here: the last CTA's g1 is unit-aligned)
  const bool spT = b0 < b1 && (b1 & 15) != 0 && ((b1 - 1) & ~15) >= b0 && (p3 + (uint32_t)((q3 & ~15) + 16) * c3) * G <= (c + 2) * tB;
  const bool spH = b0 < b1 && (b0 & 15) != 0 && b1 >= (b0 & ~15) + 16 && oB == (int)c - 1;
  int f = (spT ? 1 : 0) | (spH ? 2 : 0);
#if OKC_R18B & 32
  const bool aT = a0 < a1 && (a1 & 15) != 0 && ((a1 - 1) & ~15) >= a0 && (p1 + (uint32_t)((q1 & ~15) + 16) * c1) * G <= (c + 2) * tA;
  const bool aH = a0 < a1 && (a0 & 15) != 0 && a1 >= (a0 & ~15) + 16 && oA == (int)c - 1;
  f |= (aT ? 4 : 0) | (aH ? 8 : 0);
#endif
  S.r14sp = f;
#endif
}
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
#if OKC_SCHEDCACHE
  if (nj == 0) {
    S.wgr[0] = S.wgr[1] = S.wgr[2] = S.wgr[3] = 0;
    S.sched_owner[0] = S.sched_owner[1] = 0;
#if OKC_R14D & 8
    S.r14sp = 0;
#endif
    return;
  }
#endif
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
#if OKC_SCHEDCACHE
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1];
    S.sched_owner[pb] = g0 < g1 && (g0 & 15) ? wgs_cta_of(S, pb, g0 & ~15, gridDim.x) : (int)blockIdx.x;
  }
#endif
#if OKC_R14D & 8
  {  // r14d SP: the trailing share's partner holds the unit's last stage = the next CTA; the head share's partner holds
     // its first stage = the previous CTA and the head share runs to the unit's end (lab/muse_moe_w4a16/r14d_spchk.py)
    static_assert(OKC_SCHEDCACHE, "r14d SP uses sched_owner");
    const int g0 = S.wgr[2], g1 = S.wgr[3], ue = ((g1 - 1) >> 4) << 4;
    const bool spT = g0 < g1 && (g1 & 15) != 0 && ue >= g0 && wgs_cta_of(S, 1, ue + 15, gridDim.x) == (int)blockIdx.x + 1;
    const bool spH = g0 < g1 && (g0 & 15) != 0 && g1 >= (g0 & ~15) + 16 && S.sched_owner[1] == (int)blockIdx.x - 1;
    S.r14sp = (spT ? 1 : 0) | (spH ? 2 : 0);
#if OKC_R18B & 32
    {  // r18b SPA: the same two-share flags for phase A (lab/muse_moe_w4a16/r18b_spchk.py, pb 0)
      const int a0 = S.wgr[0], a1 = S.wgr[1], ua = ((a1 - 1) >> 4) << 4;
      const bool aT = a0 < a1 && (a1 & 15) != 0 && ua >= a0 && wgs_cta_of(S, 0, ua + 15, gridDim.x) == (int)blockIdx.x + 1;
      const bool aH = a0 < a1 && (a0 & 15) != 0 && a1 >= (a0 & ~15) + 16 && S.sched_owner[0] == (int)blockIdx.x - 1;
      S.r14sp |= (aT ? 4 : 0) | (aH ? 8 : 0);
    }
#endif
  }
#endif
}
// r18c: the M < 64 kernel's copy of wgs_ranges (called by its x producer and by its weight producer's warm-up):
// the M >= 64 kernel's wgs_ranges keeps one call site and its code
__device__ __noinline__ void r18c_ranges(const Params& p, Smem& S) {
  r22a_ranges_body(S);  // r22a
}
// the CTA whose range holds stage s (the fixup slot of a split unit is the CTA holding its first stage)
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
#if OKC_SCHEDCACHE
  static_assert((uint64_t)JMAX * 512 * 255 * WGS_SLOTS < (1ull << 32), "scheduler products");
  int c = (int)((xe * (uint32_t)G - 1u) / tot);
#else
  // largest c with floor(tot * c / G) < xe
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;
  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;
  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
#endif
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
  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);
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
#if OKC_W4AE
// w4a: like ss_cur(), a volatile shared load at every use: a hoisted region pointer would stay live across the stage
// loops (96-register cap: the first build spilled 148 B / reloaded 524 B there and ran phases A and B ~15% slower)
__device__ __forceinline__ int* w4a_reg() {
  unsigned long long v;
  asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->w4reg)));
  return reinterpret_cast<int*>(v);
}
#endif
#if OKC_R12C
// r12c: data-as-flag kernel end (skinny WS builds, M <= 8). No grid barrier: a final item (token, 1024-column segment)
// polls its own data. The ybuf rows and the per-B-unit partial sums of squares (4 copies, one per item of the token)
// hold 0xFFFFFFFF between launches, a NaN no arithmetic produces (GPU NaNs are 0x7FFFFFFF); each value is written once
// per launch by one aligned 4-byte store, so a word is either the sentinel or final. The item writes the sentinel back
// over what it read (it is the only reader) and over its quarter of each route's inter row (all 256 partials of a
// route present = every B unit of its job is done = every reader of that inter row is done): nothing survives the
// launch but the sentinel.
static_assert(!OKC_R12C || (OKC_R11S && OKC_WS && OKC_TINY && !OKC_WGS && OKC_WSH > 1), "OKC_R12C: skinny WS builds with the sentinel handoff");
static_assert(!OKC_R12C || OKC_SPLIT || OKC_R12CR == 64, "r17b: TINY / TINY2 keep the 64-row layout");
static_assert(R12C_NC == 4 && RB_B == NT && ID / 32 <= NT && (ID / 32 & (ID / 32 - 1)) == 0, "r12c: one partial per thread and route");
__device__ __forceinline__ void r12c_end(const Params& p, Smem& S, void* xbuf) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  if (tid == 0) {  // end ticket: the CTAs that finish phase B first host the final items
    const int t = atomicAdd(p.ctr + 6, 1);
    if (t == (int)gridDim.x - 1) p.ctr[6] = 0;  // every CTA has its ticket: the counter is the next launch's again
    S.r12t = t;
  }
  CTA_SYNC();
  const int it = S.r12t;
  if (it >= p.M * R12C_NC) return;
  // item (token tk, 1024-column segment c); warp w <-> the token's route slot w, lane <-> 8 x 4 columns (stride 128)
  static_assert(NW == 8 && HD / R12C_NC == 8 * 32 * 4 && RB_B == 2 * 32 * 4, "r12c: warp = route slot, lane = 8 x 4 columns");
  const int tk = it >> 2, c = it & 3;
  const int q = S.pos[tk * 8 + warp];
  const uint32_t has = q >= 0 ? 1u : 0u;
  const float wt = q >= 0 ? __ldg(p.topk_w + tk * 8 + warp) : 0.f;
  const size_t qq = q >= 0 ? (size_t)q : 0;
  float* ys = p.ybuf + qq * HD + c * (HD / R12C_NC) + lane * 4;                 // ybuf segment: + k * 128 floats
  float* ps = R12C_PART(p) + (qq * R12C_NC + c) * RB_B + lane * 4;              // partial copy c: + 0 / + 128 floats
  uint4* is = reinterpret_cast<uint4*>(p.inter + qq * ID) + c * (ID / 32) + lane;  // inter quarter c: + k * 32 uint4
  float* stg = reinterpret_cast<float*>(xbuf);  // [2][NW][1024] weighted rows by round parity (the retired ring)
  int par = 0;
  // one loop body for every round (round 0 runs it cold while this CTA still has slack; the completing round runs
  // on cached instructions); every store is a predicated PTX store issued in every round
  uint4 y[8], pq[2];
  auto r12c_load = [&]() {
    if (has) {
#pragma unroll
      for (int k = 0; k < 8; ++k) y[k] = ld_strong4(reinterpret_cast<const uint4*>(ys + k * 128));
      pq[0] = ld_strong4(reinterpret_cast<const uint4*>(ps));
      pq[1] = ld_strong4(reinterpret_cast<const uint4*>(ps + 128));
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) y[k] = make_uint4(0u, 0u, 0u, 0u);
      pq[0] = pq[1] = make_uint4(0u, 0u, 0u, 0u);
    }
  };
  auto r12c_bad = [&]() {
    uint32_t b = 0u;
#pragma unroll
    for (int k = 0; k < 10; ++k) {
      const uint4 v = k < 8 ? y[k] : pq[k - 8];
      b |= (uint32_t)(v.x == ~0u) | (uint32_t)(v.y == ~0u) | (uint32_t)(v.z == ~0u) | (uint32_t)(v.w == ~0u);
    }
    return b;
  };
  r12c_load();  // the first round's loads (later rounds: the previous round's per-warp spin)
#pragma unroll 1
  for (;;) {
    const uint32_t bad = r12c_bad();
    float s = ((__uint_as_float(pq[0].x) + __uint_as_float(pq[0].y)) + (__uint_as_float(pq[0].z) + __uint_as_float(pq[0].w))) +
              ((__uint_as_float(pq[1].x) + __uint_as_float(pq[1].y)) + (__uint_as_float(pq[1].z) + __uint_as_float(pq[1].w)));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float r = wt * rsqrtf(s * (1.f / HD) + 1e-8f);  // (no route: 0)
    float* sw = stg + par * (NW * 1024) + warp * 1024 + lane * 4;
#pragma unroll
    for (int k = 0; k < 8; ++k)
      *reinterpret_cast<float4*>(sw + k * 128) = make_float4(r * __uint_as_float(y[k].x), r * __uint_as_float(y[k].y),
                                                             r * __uint_as_float(y[k].z), r * __uint_as_float(y[k].w));
    uint32_t any;
    asm volatile("{\n .reg .pred q, r;\n setp.ne.u32 q, %1, 0;\n bar.red.or.pred r, 1, %2, q;\n selp.u32 %0, 1, 0, r;\n}\n"
                 : "=r"(any) : "r"(bad), "n"(NT) : "memory");
    const float* sr = stg + par * (NW * 1024) + tid * 4;  // column tid * 4 of the segment, route slots in order
    float4 acc = *reinterpret_cast<const float4*>(sr);
#pragma unroll
    for (int w = 1; w < NW; ++w) {
      const float4 v = *reinterpret_cast<const float4*>(sr + w * 1024);
      acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
    const uint32_t done = any ? 0u : 1u;
    // the output and the sentinel back over this launch's data (single readers), as one block of predicated stores
    // off three base pointers (separate predicated stores become branches around per-store moves: cold code)
    asm volatile("{\n .reg .pred d, q;\n setp.ne.u32 d, %4, 0;\n setp.ne.u32 q, %5, 0;\n"
                 " @d st.global.v2.u32 [%3], {%6, %7};\n"
                 " @q st.global.v4.u32 [%0], {%8, %8, %8, %8};\n @q st.global.v4.u32 [%0+512], {%8, %8, %8, %8};\n"
                 " @q st.global.v4.u32 [%0+1024], {%8, %8, %8, %8};\n @q st.global.v4.u32 [%0+1536], {%8, %8, %8, %8};\n"
                 " @q st.global.v4.u32 [%0+2048], {%8, %8, %8, %8};\n @q st.global.v4.u32 [%0+2560], {%8, %8, %8, %8};\n"
                 " @q st.global.v4.u32 [%0+3072], {%8, %8, %8, %8};\n @q st.global.v4.u32 [%0+3584], {%8, %8, %8, %8};\n"
                 " @q st.global.v4.u32 [%1], {%8, %8, %8, %8};\n @q st.global.v4.u32 [%1+512], {%8, %8, %8, %8};\n"
                 " @q st.global.v4.u32 [%2], {%8, %8, %8, %8};\n @q st.global.v4.u32 [%2+512], {%8, %8, %8, %8};\n"
                 " @q st.global.v4.u32 [%2+1024], {%8, %8, %8, %8};\n @q st.global.v4.u32 [%2+1536], {%8, %8, %8, %8};\n}\n"
                 ::"l"(ys), "l"(ps), "l"(is), "l"(p.out + (size_t)tk * HD + c * (HD / R12C_NC) + tid * 4), "r"(done),
                   "r"(done & has), "r"(*reinterpret_cast<uint32_t*>(&o0)), "r"(*reinterpret_cast<uint32_t*>(&o1)), "r"(~0u)
                 : "memory");
    if (done) break;
    par ^= 1;
    // this warp re-polls its own route until every word is present, so the next round (warm code) completes
    do { r12c_load(); } while (__any_sync(0xffffffffu, r12c_bad() != 0u));
  }
}
#endif
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = threadIdx.x;
  DBG(0);
  // programmatic dependent launch: everything below reads the previous kernel's outputs (routing, x) or writes
  // scratch, so wait for it here; without the launch attribute this returns at once
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if R14B_PRE
  // r14b: before the producer branch. The producer warps' code is a far jump from the entry: its first fetch after the
  // judge's flush and the setmaxnreg hand-off it gates (the consumers' setmaxnreg.inc waits for the producers' dec)
  // took ~0.5 us that the consumers spent idle; thread 0's init block (barrier inits + the generation load, a cold
  // DRAM round trip) and the L2 prefetches of the token rows and routing ids now run under it
#if R14B_GEN
  // r14b: every consumer thread loads the launch generation now and first uses it after route(): the load's DRAM round
  // trip runs under the prologue instead of stalling thread 0 (and with it warp 0's routing loads) before route()
  int r14gen = 0;
  if (tid < NT) r14gen = *reinterpret_cast<volatile const int*>(p.flg);
#endif
  if (tid < NT) {
    for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
      asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
    if (tid < (p.M * 32 + 127) / 128)  // topk_ids (every CTA routes all of them): one 128 B line per thread
      asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.topk_ids) + (size_t)tid * 128));
  }
  if (tid == 0) {
    // full slots (TMA tx), empty slots (one arrival per consumer warp), partials ready (every consumer thread),
    // partial buffer free (the epilogue warpgroup)
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#if OKC_R6E
    mbar_init(S.bars + R6E_BAR, 1);
#endif
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    S.preissued = 0;
    S.seq = 0;
    S.fseq = 0;
    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
#if !R14B_GEN
    // w4a: the MAIN build's own launch generation (bumped by the last x producer to count in, see wgs_xproducer)
    const int gen = *reinterpret_cast<volatile const int*>(p.flg);
    S.gen = gen;
    S.ssp = p.ss;  // (unused: the final pass forms the sums of squares)
    int* fl = p.flg + 8 + (gen & 1) * W4A_FSTR;
    S.w4reg = fl;
#endif
  }
#endif
#if OKC_WS
  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#endif
#if OKC_WGS
  if (tid >= NT) {
#if WGSR_ON
    // w4c: the producer warpgroup (weights warp, x warp, 2 idle warps) gives registers to the consumer warpgroups
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(OKC_WGSPREG));
    if (tid >= NT + 64) return;
#endif
    if constexpr (BIG) {  // r18c: the M >= 64 kernel runs the base's producers
      if (tid < NT + 32) wgs_wproducer<!BIG>(p, S, reinterpret_cast<unsigned char*>(xbuf));
      else wgs_xproducer<!BIG>(p, S, reinterpret_cast<unsigned char*>(xbuf));
    } else {  // r18c: the M < 64 kernel's copies (ranges warm-up, own wgs_ranges copy, self-gathered fills)
      if (tid < NT + 32) r18c_wproducer<!BIG>(p, S, reinterpret_cast<unsigned char*>(xbuf));
      else r18c_xproducer<!BIG>(p, S, reinterpret_cast<unsigned char*>(xbuf));
    }
    return;
  }
#if WGSR_ON
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(OKC_WGSCREG));
#endif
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
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, (OKC_WSB && OKC_R14A < 2) ? 1 : NW); mbar_init(S.wsre + k, 1); }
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
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, (OKC_WSB && OKC_R14A < 2) ? 1 : NW); mbar_init(S.wsre + k, 1); }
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
        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_SKA;
        unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_SKCA) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_SKCA), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");
      }
      S.preissued = n > 0 ? n : 0;
    }
  }
#endif
#if !R14B_PRE
  // pull every token row of x into L2 now (one 128 B line per thread-iteration); the skinny jobs read them later
  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
#endif
#if !R14B_NOLUT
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
#endif
#if !R14B_PRE
  if (tid == 0) {
#if !FAST1_ON
#if OKC_WGS
    // full slots (TMA tx), empty slots (one arrival per consumer warp), partials ready (every consumer thread),
    // partial buffer free (the epilogue warpgroup)
    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);
#if OKC_R6E
    mbar_init(S.bars + R6E_BAR, 1);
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
#if OKC_W4AE
    // w4a: the MAIN build's own launch generation (bumped by the last x producer to count in, see wgs_xproducer)
    const int gen = *reinterpret_cast<volatile const int*>(p.flg);
    S.gen = gen;
    S.ssp = p.ss;  // (unused: the final pass forms the sums of squares)
    int* fl = p.flg + 8 + (gen & 1) * W4A_FSTR;
    S.w4reg = fl;
#elif OKC_R12C && !OKC_SPLIT
    // r17b: no grid barrier in the r12c builds, so no generation, ss copy or barrier counter is used here (the
    // gen-parity builds' invariants never depended on this launch: it does not touch ctr[3..5] or ss); skipping the
    // cold generation load keeps it out of warp 0's way into route()
    S.gen = 0;
    S.ssp = p.ss;
#else
    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);  // launch generation (bumped at the barrier)
    S.gen = gen;
    S.ssp = (gen & 1) ? p.ss1 : p.ss;
#endif
  }
#endif  // !R14B_PRE
#if SKDYN && !R14B_NOLUT
  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
#endif
  route(p, S);
#if R14B_B7
  static_assert(OKC_WGSPR, "r14b bar 7 at the job table: the x producer computes the ranges");
#endif
#if R14B_GEN
  if (tid == 0) {  // r14b: the generation every consumer thread loaded at entry (read by the producers after WS_JOIN)
    S.gen = r14gen;
    S.ssp = p.ss;  // (unused: the final pass forms the sums of squares)
    S.w4reg = p.flg + 8 + (r14gen & 1) * W4A_FSTR;
  }
#endif
#if OKC_WGS && OKC_WGSPR && !R14B_B7
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");  // the x producer computes the stage ranges
#endif
  DBG(1);
#if OKC_W4AE
  {  // w4a: the other flag region and arrival counter (the previous MAIN launch's) are the next launch's: zero them now
#if R14B_GEN
    const int r14g = r14gen;  // (every consumer thread uses its own load here, before WS_JOIN)
#else
    const int r14g = S.gen;
#endif
    int* ofl = p.flg + 8 + ((r14g + 1) & 1) * W4A_FSTR;
    for (int i = blockIdx.x * NT + tid; i < W4A_FSTR; i += gridDim.x * NT) ofl[i] = 0;
    if (blockIdx.x == 0 && tid == 0) p.flg[2 + ((r14g + 1) & 1)] = 0;
  }
#if OKC_R12A && OKC_R12PF
  // r12a: this CTA's token rows (sentinel words; the caller's cache flush evicted them) into L2 now (evict_last), so
  // the final's polls of words not yet written hit L2 instead of reading DRAM under the weight stream (where an
  // epilogue store to a sector with a pending fill would wait for it). Warpgroup 0, one 128-B line per thread per row.
#if R14B_PFWG1
  // r14b: warpgroup 1 (warp 0 runs the jrow scan the next CTA barrier waits for)
  if ((OKC_R12PF == 2 || !BIG) && (tid >> 7) == 1) {
    const int t7 = tid & 127;
#else
  if ((OKC_R12PF == 2 || !BIG) && tid < 128) {
    const int t7 = tid;
#endif
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x)
      for (int s8 = 0; s8 < 8; ++s8) {
        const int q = S.pos[tk * 8 + s8];
        if (q >= 0) asm volatile("prefetch.global.L2::evict_last [%0];\n" ::"l"(p.ybuf + (size_t)q * HD + t7 * 32) : "memory");
      }
  }
#endif
#elif !(OKC_R12C && !OKC_SPLIT)  // (r17b: the r12c builds use neither)
  {  // the previous launch's ss copy and barrier counter are the next launch's: zero them now (this CTA's share)
    float* other = (S.gen & 1) ? p.ss : p.ss1;
    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
#endif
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
#if R18C_SG && R18C_SGW
  static_assert(R18C_CNT > R6E_BAR && R18C_CNT < 24, "r18c: a free barrier word");
  if constexpr (R18C_SGK(!BIG)) { if (tid == 0) *reinterpret_cast<volatile uint32_t*>(S.bars + R18C_CNT) = 0u; }  // r18c SG: copiers' counter (WS_JOIN orders it)
#endif
  wgs_gather(p, S);
  DBG(7);
  WS_JOIN();
  DBG(6);
#if R18C_SG
  if constexpr (R18C_SGK(!BIG)) r18c_selfgather<!BIG>(p, S, reinterpret_cast<unsigned char*>(xbuf));  // r18c: phase A's first x slices
#endif
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0;
    wgs_phase<false, !BIG>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    DBG(2);
    wgs_phase<true, !BIG>(p, S, ring, S.wgr[2], S.wgr[3], seq);
    DBG(3);
  }
#else
  run_phase<false, BIG>(p, S, xbuf);
  DBG(2);
  run_phase<true, BIG>(p, S, xbuf);
  DBG(3);
#endif
#if OKC_WS && !OKC_R12C
  WS_JOIN();  // the helper's last epilogue stores are visible
#endif
  // programmatic dependent launch: the next kernel may start its own prologue now (its griddepcontrol.wait still
  // waits for this whole grid to finish and its writes to be visible)
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#if OKC_R12A && !OKC_W4AE
#error "OKC_R12A needs the barrier-free WGS kernel end (OKC_W4AE)"
#endif
#if OKC_W4AE
  // w4a: no grid barrier. A token's final runs once its own rows are complete: every local route's job has all 64
  // phase-B warpgroup-unit epilogues released (S.dnB[job] == 64; release / acquire). Same arithmetic as the leader's
  // ROUTEFINAL pass (bitwise-identical output).
  STAMP(10);
  {
    static_assert(HD == NT * 8, "8 columns per thread");
    float* cache = reinterpret_cast<float*>(xbuf);  // the retired weight / x rings: one 16 KB row per slot
    float* red = cache + 8 * HD;
    static_assert(WGS_NS * UNIT_BYTES + WGS_NX * WGS_XS >= (8 * HD + (NW + 1) * 8) * sizeof(float), "retired rings fit rows");
    const int lane = tid & 31, warp = WARP_IDX(tid);
    const int sl = tid / 64, rt = tid % 64;
    STAMP(16);
#pragma unroll 1
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
      const bool t1 = tk == blockIdx.x;
      if (t1) STAMP(24); else STAMP(26);
#if OKC_R12A && OKC_R12L
      // r12a (OKC_R12L): no doneB wait, and ONE poll loop body. Every consumer thread runs round 0, which ends with the
      // CTA barrier (the cache reuses the retired rings); round 0 runs in the slack before that barrier, so the rounds
      // after it run warm code. The round counter starts from an opaque 0: the compiler cannot peel round 0 onto a
      // second copy. A round re-loads only the float4s that still hold a sentinel word (ybuf rows hold 0xFFFFFFFF
      // between launches); then the thread writes the sentinel back (the only reader of these words in this launch)
      // and forms the leader's sum (same expression and order)
      float wv = 0.f;
      if (tid < 8 && S.pos[tk * 8 + tid] >= 0) wv = __ldg(p.topk_w + tk * 8 + tid);
      constexpr int R12N = HD / (64 * 4);
      static_assert(R12N <= 32, "poll mask");
      const int qs = S.pos[tk * 8 + sl];
      uint4* row = reinterpret_cast<uint4*>(p.ybuf + (size_t)(qs < 0 ? 0 : qs) * HD) + rt;
      uint32_t miss = qs >= 0 ? (1u << R12N) - 1u : 0u;
      uint4 yv[R12N];
      int rnd = (int)p.zero;
#pragma unroll 1
      for (;;) {
        uint32_t m2 = 0;
#pragma unroll
        for (int i = 0; i < R12N; ++i)
          if ((miss >> i) & 1u) { yv[i] = r12a_ld4(row + i * 64); m2 |= r12a_bad(yv[i]) << i; }
        miss = m2;
        if (rnd == 0) CTA_SYNC();
        ++rnd;
        if (!miss) break;
        if (OKC_R12NS) __nanosleep(OKC_R12NS);
      }
      if (t1) STAMP(25); else STAMP(27);
      float sum = 0.f;
      if (qs >= 0) {
#pragma unroll
        for (int i = 0; i < R12N; ++i) r12a_st4(row + i * 64);
#pragma unroll
        for (int i = 0; i < R12N; ++i) {
          *reinterpret_cast<uint4*>(cache + sl * HD + (i * 64 + rt) * 4) = yv[i];
          const float4 v = make_float4(__uint_as_float(yv[i].x), __uint_as_float(yv[i].y), __uint_as_float(yv[i].z),
                                       __uint_as_float(yv[i].w));
          sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
      }
      if (lane == 0) red[warp] = sum;
#elif OKC_R12A
      // r12a: no doneB wait. Each thread loads its 16 float4 of its slot's row (ybuf rows hold 0xFFFFFFFF between
      // launches) and re-loads the ones that still hold a sentinel word until none does: the load is the poll. Then it
      // writes the sentinel back (the only reader of these words in this launch) and forms the leader's sum (same
      // expression and order); the cache stores wait for the CTA barrier (the cache reuses the retired rings, which
      // other warpgroups may still be reading in their last phase-B stage)
      float wv = 0.f;
      if (tid < 8 && S.pos[tk * 8 + tid] >= 0) wv = __ldg(p.topk_w + tk * 8 + tid);
      constexpr int R12N = HD / (64 * 4);
      static_assert(R12N <= 32, "poll mask");
      const int qs = S.pos[tk * 8 + sl];
      float sum = 0.f;
      uint4 yv[R12N];
#if OKC_R12H
      if (tid < 8) {  // the relaxed per-warp hint: 16 warps x 16 units per job (the rows themselves are polled below)
        const int q = S.pos[tk * 8 + tid];
        if (q >= 0) {
          const int e = S.eid[tk * 8 + tid];
          const int* f = (w4a_reg() + W4A_FDB) + S.fj[e] + ((q - S.off[e]) >> 6);
          while (ld_acquire(f) < 16 * UB_B) __nanosleep(20);
        }
      }
#endif
#if OKC_R12SF || OKC_R12H
      CTA_SYNC();
#endif
      if (qs >= 0) {
        uint4* row = reinterpret_cast<uint4*>(p.ybuf + (size_t)qs * HD) + rt;
#pragma unroll
        for (int i = 0; i < R12N; ++i) yv[i] = r12a_ld4(row + i * 64);
        uint32_t miss = 0;
#pragma unroll
        for (int i = 0; i < R12N; ++i) miss |= r12a_bad(yv[i]) << i;
        while (miss) {
          if (OKC_R12NS) __nanosleep(OKC_R12NS);
          uint32_t m2 = 0;
#pragma unroll
          for (int i = 0; i < R12N; ++i)
            if (OKC_R12FULL || ((miss >> i) & 1u)) { yv[i] = r12a_ld4(row + i * 64); m2 |= r12a_bad(yv[i]) << i; }
          miss = m2;
        }
#pragma unroll
        for (int i = 0; i < R12N; ++i) r12a_st4(row + i * 64);
#pragma unroll
        for (int i = 0; i < R12N; ++i) {
          const float4 v = make_float4(__uint_as_float(yv[i].x), __uint_as_float(yv[i].y), __uint_as_float(yv[i].z),
                                       __uint_as_float(yv[i].w));
          sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
      }
#if !OKC_R12SF && !OKC_R12H
      CTA_SYNC();
#endif
      if (t1) STAMP(25); else STAMP(27);
      if (qs >= 0) {
#pragma unroll
        for (int i = 0; i < R12N; ++i)
          *reinterpret_cast<uint4*>(cache + sl * HD + (i * 64 + rt) * 4) = yv[i];
      }
      if (lane == 0) red[warp] = sum;
#else
      // thread s < 8: slot s's route weight (an input, loaded before the wait), then wait for its job
      float wv = 0.f;
      if (tid < 8) {
        const int q = S.pos[tk * 8 + tid];
        if (q >= 0) {
          wv = __ldg(p.topk_w + tk * 8 + tid);
          const int e = S.eid[tk * 8 + tid];
          const int* f = (w4a_reg() + W4A_FDB) + S.fj[e] + ((q - S.off[e]) >> 6);
          while (ld_acquire(f) < 4 * UB_B) __nanosleep(20);
        }
      }
      CTA_SYNC();
      if (t1) STAMP(25); else STAMP(27);
      const int qs = S.pos[tk * 8 + sl];
      float sum = 0.f;
      if (qs >= 0) {
#pragma unroll
        for (int i = 0; i < HD / (64 * 4); ++i) {
          const int col = (i * 64 + rt) * 4;
          const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qs * HD + col));
          *reinterpret_cast<float4*>(cache + sl * HD + col) = v;
          sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
      }
      if (lane == 0) red[warp] = sum;
#endif
      CTA_SYNC();
      if (t1) STAMP(17);
      // slot weight x rsqrt(mean square + eps): the leader's expression and order
      if (tid < 8) red[NW * 8 + tid] = wv * rsqrtf((red[tid * 2] + red[tid * 2 + 1]) * (1.f / HD) + 1e-8f);
      CTA_SYNC();
      if (t1) STAMP(18);
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
      for (int s8 = 0; s8 < 8; ++s8)
        if (S.pos[tk * 8 + s8] >= 0) {
          const float r = red[NW * 8 + s8];
          const float4* src = reinterpret_cast<const float4*>(cache + s8 * HD) + tid * 2;
          const float4 a = src[0], b = src[1];
          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
        }
      if (t1) STAMP(19);
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();  // cache / red are reused by the next token
      if (t1) STAMP(20); else STAMP(21);
    }
  }
#else
#if OKC_R12C
  r12c_end(p, S, xbuf);  // r12c: no grid barrier, no generation bump; the final items poll their own data
#else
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
#if OKC_JOINTBAR
#if OKC_JOINTBAR == 2
    asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(bc) : "memory");
#else
    __threadfence();
    atomicAdd(bc, 1);
#endif
    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
    if (blockIdx.x == 0) p.ctr[3] = (int)((unsigned)S.gen + 1u);
#else
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
#endif
  }
  CTA_SYNC();
  DBG(4);
  // phases A and B are over everywhere: zero the per-launch flags for the next launch (this CTA's share)
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;  // dynamic pool counters
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
#if OKC_R11S
    {  // r11b: every reader of this launch's phase-B x rows passed the barrier: write the sentinel back (rows [0, nE))
      const int nE = S.off[p.nloc - 1] + S.cnt[p.nloc - 1];
      uint4* it = reinterpret_cast<uint4*>(p.inter);
      for (int i = i0; i < nE * (ID / 8); i += G * NT) it[i] = make_uint4(~0u, ~0u, ~0u, ~0u);
    }
#endif
#if OKC_WGS
    for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;
    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
#endif
  }
  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]
#if OKC_WGS && OKC_WGSFINSS
#if OKC_ROUTEFINAL
  {
    static_assert(HD == NT * 8, "8 columns per thread");
    float* cache = reinterpret_cast<float*>(xbuf);
    float* red = cache + 8 * HD;
    static_assert(WGS_NS * UNIT_BYTES + WGS_NX * WGS_XS >= (8 * HD + (NW + 1) * 8) * sizeof(float), "retired rings fit rows");
    const int lane = tid & 31, warp = WARP_IDX(tid);
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
      int qv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
      const int sl = tid / 64, rt = tid % 64;
      float sum = 0.f;
      if (qv[sl] >= 0) {
#pragma unroll
        for (int i = 0; i < HD / (64 * 4); ++i) {
          const int col = (i * 64 + rt) * 4;
          const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD + col));
          *reinterpret_cast<float4*>(cache + sl * HD + col) = v;
          sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
      }
      if (lane == 0) red[warp] = sum;
      CTA_SYNC();
      if (tid < 8) red[NW * 8 + tid] = red[tid * 2] + red[tid * 2 + 1];
      CTA_SYNC();
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {
          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
          const float4* src = reinterpret_cast<const float4*>(cache + sl * HD) + tid * 2;
          const float4 a = src[0], b = src[1];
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
#else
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
#endif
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
#endif  // OKC_R12C
#endif  // OKC_W4AE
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
#if OKC_SKS6
  TORCH_CHECK(w.size() > 15 && w[14].numel() > 0 && w[15].numel() > 0, "OKC_SKS6 needs the 6-bit skinny unit copies (w[14], w[15])");
  if (SKS6_A) p.wAu = (const unsigned char*)w[14].data_ptr();  // r19a
  if (SKS6_B) p.wBu = (const unsigned char*)w[15].data_ptr();
#endif
#if OKC_SKS5
  TORCH_CHECK(w.size() > 17 && w[16].numel() > 0 && w[17].numel() > 0, "OKC_SKS5 needs the 5-bit skinny unit copies (w[16], w[17])");
  if (SKS5_A) p.wAu = (const unsigned char*)w[16].data_ptr();  // r23a
  if (SKS5_B) p.wBu = (const unsigned char*)w[17].data_ptr();
#endif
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
#if OKC_R12A && OKC_WGS
  TORCH_CHECK(scratch.size() > 6 && (size_t)scratch[6].numel() >= (size_t)okc::EMAX * okc::HD + okc::WGS_FIXF + (size_t)(R18SPA ? 2 : 1) * okc::WGS_SLOTS * 4 * okc::WGS_FIXW,
              "OKC_R12A needs the sentinel ybuf rows + fixup area (scratch[6])");
  p.ybuf = (float*)scratch[6].data_ptr();  // r12a: rows hold 0xFFFFFFFF between launches; the fixup area follows them
#endif
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
#if OKC_R11S
  TORCH_CHECK(scratch.size() > 4 && (size_t)scratch[4].numel() >= (size_t)p.M * 8 * okc::ID,
              "OKC_R11S needs the sentinel x rows (scratch[4]) and M <= 8");
  p.inter = (__nv_bfloat16*)scratch[4].data_ptr();  // r11b: the TINY build's phase-B x rows (sentinel between launches)
#endif
#if OKC_R12C
  TORCH_CHECK(scratch.size() > 5 && (size_t)scratch[5].numel() >= (size_t)OKC_R12CR * okc::HD + (size_t)OKC_R12CR * 4 * okc::RB_B && p.M * 8 <= OKC_R12CR,
              "OKC_R12C needs the sentinel ybuf / partial rows (scratch[5]) and M * 8 <= OKC_R12CR");
  p.ybuf = (float*)scratch[5].data_ptr();  // r12c: ybuf rows + partial sums of squares, 0xFFFFFFFF between launches
#endif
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
  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX + 8 + 2 * okc::W4A_FSTR, "scratch[0] needs the w4a flag regions");
  p.flg = ib + 8 + 1024 + okc::EMAX;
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
            name=f"okc_moe_c30_" + __import__("hashlib").sha1((CPP_SRC + src + repr(defs)).encode()).hexdigest()[:16] + f"_sm{arch}",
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


def _sks6_units(units):
    """r19a: unit-order copy (per 16-row block 32 KB codes + 4 KB scales [warp][lane][16 bytes]) -> 32 KB codes + 3 KB of
    6-bit scale indices (byte - 0x40) for the OKC_SKS6 skinny builds: per warp 3 planes x 32 lanes of uint32; lane word m
    holds the lane's fields 5m..5m+4 at bits 0, 26, 20, 8, 14 and bits 2m..2m+1 of field 15 at bits 6..7 (field k = the
    lane's scale byte k). Lossless: every byte must lie in 0x40..0x7E; the round trip is checked bit-exact."""
    u = units.view(-1, 36864)
    n = u.shape[0]
    f = u[:, 32768:].reshape(n, 8, 32, 16).to(torch.int64) - 0x40
    assert int(f.min()) >= 0 and int(f.max()) <= 62, "6-bit skinny scales need bytes 0x40..0x7E"
    sh = (0, 26, 20, 8, 14)
    W = torch.zeros(n, 8, 3, 32, dtype=torch.int64, device=u.device)
    for m in range(3):
        w = ((f[..., 15] >> (2 * m)) & 3) << 6
        for j in range(5):
            w = w | (f[..., 5 * m + j] << sh[j])
        W[:, :, m, :] = w
    rec = torch.empty_like(f)
    for m in range(3):
        for j in range(5):
            rec[..., 5 * m + j] = (W[:, :, m, :] >> sh[j]) & 63
    rec[..., 15] = ((W[:, :, 0, :] >> 6) & 3) | (((W[:, :, 1, :] >> 6) & 3) << 2) | (((W[:, :, 2, :] >> 6) & 3) << 4)
    assert torch.equal(rec, f), "6-bit skinny scales do not round-trip"
    del rec, f
    W32 = torch.where(W >= 2**31, W - 2**32, W).to(torch.int32).contiguous()
    return torch.cat([u[:, :32768], W32.view(torch.uint8).view(n, 3072)], dim=1).contiguous().view(-1)


def _sks5_units(units):
    """r23a: unit-order copy (per 16-row block 32 KB codes + 4 KB scales [warp][lane][16 bytes]) -> per unit 32 KB codes +
    per warp 320 B [wA 32 x u32 | wB 32 x u32 | cA 32 x u8 | cB 32 x u8] (2560 B) + the 8 (unit, warp) base bytes + 120
    zero bytes (35456 B; the kernel copies the first 35344). Lane byte k (chunk k >> 1, row g / g + 8 by k & 1) is stored
    as k's offset from its (unit, warp) group's minimum: chunks 0-3 in (wA, cA), 4-7 in (wB, cB), r9a's pair encoding
    (sks5_pair). None when some group spans > 32 bytes. Lossless: the round trip (_sks5_unpack) is checked bit-exact."""
    u = units.view(-1, 36864)
    n = u.shape[0]
    sb = u[:, 32768:].reshape(n, 8, 32, 16)
    base = sb.amin(dim=3).amin(dim=2)                                           # unit, warp
    idx = sb.to(torch.int32) - base[:, :, None, None].to(torch.int32)
    if int(idx.max()) > 31:
        return None
    idx = idx.to(torch.int64).view(n, 8, 32, 2, 4, 2)                          # unit, warp, lane, group, k, h
    i, j = idx[..., 0], idx[..., 1]                                             # unit, warp, lane, group, k
    c = ((i[..., 3] & 15) ^ (i[..., 2] >> 1)) | (((j[..., 3] & 15) ^ (j[..., 2] >> 1)) << 4)
    w15 = (i[..., 3] >> 4) ^ ((c >> 4) & 1)
    w31 = j[..., 3] >> 4
    w = (i[..., 0] | (i[..., 1] << 5) | (i[..., 2] << 10) | (w15 << 15)
         | (j[..., 0] << 16) | (j[..., 1] << 21) | (j[..., 2] << 26) | (w31 << 31))     # unit, warp, lane, group
    del idx, i, j
    w = w.permute(0, 1, 3, 2).contiguous()                                      # unit, warp, group, lane
    rw = torch.where(w >= 2**31, w - 2**32, w).to(torch.int32).contiguous().view(torch.uint8).view(n, 8, 256)
    rc = c.permute(0, 1, 3, 2).to(torch.uint8).contiguous().view(n, 8, 64)
    out = torch.cat([u[:, :32768], torch.cat([rw, rc], dim=2).view(n, 2560), base.contiguous(),
                     torch.zeros(n, 120, dtype=torch.uint8, device=u.device)], dim=1).contiguous()
    del w, rw, rc, c
    assert torch.equal(_sks5_unpack(out), u), "5-bit skinny scales do not round-trip"
    return out.view(-1)


def _sks5_unpack(blob):
    """Inverse of _sks5_units (independent of the packer and of the kernel decode): 5-bit units -> 8-bit units."""
    b = blob.view(-1, 35456)
    n = b.shape[0]
    assert int(b[:, 32768 + 2560 + 8:].to(torch.int32).abs().sum()) == 0
    base = b[:, 32768 + 2560:32768 + 2568].to(torch.int64)                     # unit, warp
    sc = b[:, 32768:32768 + 2560].reshape(n, 8, 320)
    w = sc[:, :, :256].contiguous().view(torch.int32).to(torch.int64).view(n, 8, 2, 32) & 0xFFFFFFFF
    c = sc[:, :, 256:].to(torch.int64).reshape(n, 8, 2, 32)                     # unit, warp, group, lane
    i2, j2 = (w >> 10) & 31, (w >> 26) & 31
    i3 = ((c & 15) ^ (i2 >> 1)) | ((((c >> 4) & 1) ^ ((w >> 15) & 1)) << 4)
    j3 = (((c >> 4) & 15) ^ (j2 >> 1)) | (((w >> 31) & 1) << 4)
    ii = torch.stack([w & 31, (w >> 5) & 31, i2, i3], -1)                      # unit, warp, group, lane, k
    jj = torch.stack([(w >> 16) & 31, (w >> 21) & 31, j2, j3], -1)
    v = torch.stack([ii, jj], -1) + base[:, :, None, None, None, None]         # unit, warp, group, lane, k, h
    s8 = v.permute(0, 1, 3, 2, 4, 5).to(torch.uint8).contiguous().view(n, 4096)  # unit, warp, lane, (group, k, h)
    return torch.cat([b[:, :32768], s8], dim=1).contiguous()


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
    k = torch.arange(HIDDEN, device=codes.device)
    perm = (k & ~0x36) | ((k & 0x06) << 3) | ((k & 0x30) >> 3)
    nib = nib.index_select(-1, perm)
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


# ------------------------------------------------- r6b: lossless 6-bit block scales (WGS copies)
def _sc6_base(*sfs):
    """SC6_BASE (0x40) if every scale byte lies in 0x40..0x7E (the 6-bit window, inside the PRMT decode's domain of
    positive normal e4m3 bytes 0x08..0x7E), else None (8-bit layout)."""
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if int(b.min()) < SC6_BASE or int(b.max()) > 0x7E:
            return None
    return SC6_BASE


def _sc6_group(idx):
    """6-bit indices idx int64 [..., 4 (pair k), 2 (row: lo g / hi g + 8)] -> (word, h16) int64 [...]: the kernel's
    48-bit group (sc6_pair): per half (lo rows in bits 0-15 / byte 0, hi rows in bits 16-31 / byte 1)
    word [0:5] i0, [6:7] i3 bits 0-1, [8:9] i2 bits 4-5, [10:15] i1; h byte [0:3] i3 bits 2-5, [4:7] i2 bits 0-3."""
    def half(i):
        w = i[..., 0] | ((i[..., 3] & 3) << 6) | ((i[..., 2] >> 4) << 8) | (i[..., 1] << 10)
        h = (i[..., 3] >> 2) | ((i[..., 2] & 15) << 4)
        return w, h
    wl, hl = half(idx[..., 0])
    wh, hh = half(idx[..., 1])
    return wl | (wh << 16), hl | (hh << 8)


def _sc6_ungroup(w, h):
    """Inverse of _sc6_group (independent of the kernel's decode): -> idx int64 [..., 4, 2]."""
    def half(w, h):
        return torch.stack([w & 63, (w >> 10) & 63, ((h >> 4) & 15) | (((w >> 8) & 3) << 4), ((w >> 6) & 3) | ((h & 15) << 2)], -1)
    return torch.stack([half(w & 0xFFFF, h & 0xFF), half((w >> 16) & 0xFFFF, (h >> 8) & 0xFF)], -1)


def _sc6_wgs(blob8, base):
    """lead4 WGS blob ([unit][stage][q][8 KB codes + 1 KB scales [grp][warp][g][j][h]]) -> the 6-bit form
    ([unit][stage][q][8 KB codes + [warp][lane] u32 words (512 B) + [warp][lane] u16 h (256 B)]); codes unchanged."""
    b = blob8.view(-1, 9216)
    n = b.shape[0]
    s = b[:, 8192:].to(torch.int64).view(n, 4, 4, 8, 4, 2) - base          # piece, grp, warp, g, j, h
    idx = s.permute(0, 2, 3, 4, 1, 5).contiguous().view(n, 4, 32, 4, 2)   # piece, warp, lane (g, j), pair k = grp, h
    w, h = _sc6_group(idx)
    r1 = torch.where(w >= 2**31, w - 2**32, w).to(torch.int32).contiguous().view(torch.uint8).view(n, 512)
    r2 = torch.where(h >= 2**15, h - 2**16, h).to(torch.int16).contiguous().view(torch.uint8).view(n, 256)
    return torch.cat([b[:, :8192], r1, r2], dim=1).contiguous().view(-1)


def _sc6_wgs_unpack(blob6, base):
    """Inverse of _sc6_wgs: the 6-bit WGS blob -> lead4's 8-bit WGS blob, bit-exact."""
    b = blob6.view(-1, 8960)
    n = b.shape[0]
    w = b[:, 8192:8704].contiguous().view(torch.int32).to(torch.int64).view(n, 4, 32) & 0xFFFFFFFF
    h = b[:, 8704:].contiguous().view(torch.int16).to(torch.int64).view(n, 4, 32) & 0xFFFF
    idx = _sc6_ungroup(w, h).view(n, 4, 8, 4, 4, 2)                         # piece, warp, g, j, grp, h
    sc = (idx.permute(0, 4, 1, 2, 3, 5) + base).to(torch.uint8).contiguous().view(n, 1024)
    return torch.cat([b[:, :8192], sc], dim=1).contiguous().view(-1)


# ------------------------------------------------- r9a: lossless 5-bit block-scale offsets (WGS copies)
def _sc5_fits(sf, rows):
    """True if every 16-row block of this tensor's WGS copy (stored rows 16r..16r+15, all K) spans <= 32 scale bytes."""
    b = sf.contiguous().view(torch.uint8).index_select(0, rows).view(-1, 16 * sf.shape[1])
    return int((b.amax(1).to(torch.int32) - b.amin(1).to(torch.int32)).max()) <= 31


def _sc5_wgs(blob8, layout=None):
    """lead4's 8-bit WGS blob ([unit][stage][q][8 KB codes + 1 KB scales [grp][warp][g][j][h]]) -> (5-bit form, block
    bases uint8 [unit][16]). 5-bit stage: [q][8 KB codes + [warp][lane] u32 w (512 B) + [warp][lane] u8 c (128 B)] x 4,
    then (layout 0 / 1) the unit's [q][warp] u8 block bases (16 B) and (layout 1) 112 zero bytes; layout 2 keeps the
    bases out of the stages (prepare() appends them as a table). Codes unchanged. Offsets idx = byte - base of the
    16-row block (ub, q, warp); lane = (g, j); pair k = grp: i_k = idx of row g, j_k = idx of row g + 8 (sc5_pair)."""
    layout = SC5_LAYOUT if layout is None else layout
    b = blob8.view(-1, 16, 4, 9216)
    nub = b.shape[0]
    s = b[..., 8192:].to(torch.int64).view(nub, 16, 4, 4, 4, 8, 4, 2)          # ub, st, q, grp, warp, g, j, h
    base = s.amin(dim=7).amin(dim=6).amin(dim=5).amin(dim=3).amin(dim=1)        # ub, q, warp
    idx = s - base[:, None, :, None, :, None, None, None]
    assert int(idx.max()) <= 31, "5-bit offsets need every 16-row block to span <= 32 scale bytes"
    idx = idx.permute(0, 1, 2, 4, 5, 6, 3, 7)                                   # ub, st, q, warp, g, j, k, h
    i, j = idx[..., 0], idx[..., 1]
    c = ((i[..., 3] & 15) ^ (i[..., 2] >> 1)) | (((j[..., 3] & 15) ^ (j[..., 2] >> 1)) << 4)
    w15 = (i[..., 3] >> 4) ^ ((c >> 4) & 1)
    w31 = j[..., 3] >> 4
    w = (i[..., 0] | (i[..., 1] << 5) | (i[..., 2] << 10) | (w15 << 15)
         | (j[..., 0] << 16) | (j[..., 1] << 21) | (j[..., 2] << 26) | (w31 << 31))   # ub, st, q, warp, g, j
    rw = torch.where(w >= 2**31, w - 2**32, w).to(torch.int32).contiguous().view(torch.uint8).view(nub, 16, 4, 512)
    rc = c.to(torch.uint8).contiguous().view(nub, 16, 4, 128)
    pieces = torch.cat([b[..., :8192], rw, rc], dim=3).view(nub, 16, 4 * 8832)
    bases = base.to(torch.uint8).view(nub, 16)
    parts = [pieces]
    if layout in (0, 1):
        parts.append(bases.view(nub, 1, 16).expand(nub, 16, 16))
    if layout == 1:
        parts.append(torch.zeros(nub, 16, 112, dtype=torch.uint8, device=blob8.device))
    return torch.cat(parts, dim=2).contiguous().view(-1), bases.contiguous()


def _sc5_wgs_unpack(blob5, bases, layout=None):
    """Inverse of _sc5_wgs (independent of the kernel's decode): the 5-bit WGS blob (+ the unit base table for
    layout 2) -> lead4's 8-bit WGS blob."""
    layout = SC5_LAYOUT if layout is None else layout
    stride = {0: 4 * 8832 + 16, 1: 4 * 8832 + 128, 2: 4 * 8832}[layout]
    b = blob5.view(-1, 16, stride)
    nub = b.shape[0]
    pc = b[..., :4 * 8832].reshape(nub, 16, 4, 8832)
    if layout == 2:
        base = bases.to(torch.int64).view(nub, 1, 4, 4).expand(nub, 16, 4, 4)   # ub, st, q, warp
    else:
        base = b[..., 4 * 8832:4 * 8832 + 16].to(torch.int64).reshape(nub, 16, 4, 4)
        if layout == 1:
            assert int(b[..., 4 * 8832 + 16:].abs().sum()) == 0
    w = pc[..., 8192:8704].contiguous().view(torch.int32).to(torch.int64).view(nub, 16, 4, 4, 8, 4) & 0xFFFFFFFF
    c = pc[..., 8704:].to(torch.int64).reshape(nub, 16, 4, 4, 8, 4)            # ub, st, q, warp, g, j
    i2, j2 = (w >> 10) & 31, (w >> 26) & 31
    i3 = ((c & 15) ^ (i2 >> 1)) | ((((c >> 4) & 1) ^ ((w >> 15) & 1)) << 4)
    j3 = (((c >> 4) & 15) ^ (j2 >> 1)) | (((w >> 31) & 1) << 4)
    ii = torch.stack([w & 31, (w >> 5) & 31, i2, i3], -1)
    jj = torch.stack([(w >> 16) & 31, (w >> 21) & 31, j2, j3], -1)
    idx = torch.stack([ii, jj], -1) + base[..., None, None, None, None]          # ub, st, q, warp, g, j, k, h
    sc = idx.permute(0, 1, 2, 6, 3, 4, 5, 7).to(torch.uint8).contiguous().view(nub, 16, 4, 1024)
    return torch.cat([pc[..., :8192], sc], dim=3).contiguous().view(-1)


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
    prmt = PRMT_SCALES and _scales_prmt_exact(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    sfx = ("-DOKC_PRMTSC=1",) if prmt else ()
    # r6b: 6-bit scales in the WGS copies when every local scale byte fits the window (decided from the weights, once)
    base = _sc6_base(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt]) if (SC6_SCALES and prmt) else None
    sc6 = base is not None and "-DOKC_SC5=1" in tuple(_main_defines(sfx))
    # r9a: 5-bit offsets instead when every 16-row block of every local expert fits (decided from the weights, once)
    sc5 = sc6 and SC5_SCALES and all(_sc5_fits(weights["w13_sf"][e], rowsA) and _sc5_fits(weights["w2_sf"][e], rowsB)
                                     for e in range(lo, lo + cnt))

    def wgs(codes, sf, rows):  # WGS copy of one expert; 6-bit scales round-trip checked bit-exact against the 8-bit form
        b8 = _wgs_copy(codes, sf, rows)
        if not sc6:
            return b8, b8[:0]
        if sc5:
            b5, bt = _sc5_wgs(b8)
            assert torch.equal(_sc5_wgs_unpack(b5, bt), b8), "5-bit WGS scales do not round-trip"
            return b5, bt
        b6 = _sc6_wgs(b8, base)
        assert torch.equal(_sc6_wgs_unpack(b6, base), b8), "6-bit WGS scales do not round-trip"
        return b6, b6[:0]

    def wgs_all(key, rows):  # one tensor's WGS copies of all local experts (+ r9a layout 2: their base table after them)
        parts = [wgs(weights[key][e], weights[key + "_sf"][e], rows) for e in range(lo, lo + cnt)]
        tab = [bt for _, bt in parts] if (sc5 and SC5_LAYOUT == 2) else []
        return torch.cat([b for b, _ in parts] + [t.view(-1) for t in tab])
    if _wgs_on():  # w[12], w[13]: the WGS copies (one more copy of the weights, laid out per 64-row unit)
        state["w"].append(wgs_all("w13", rowsA))
        state["w"].append(wgs_all("w2", rowsB))

    # r19a: the skinny builds' units with 6-bit scale indices (w[14], w[15]) when every local scale byte is in 0x40..0x7E
    # r23a: ... and with 5-bit offsets from (unit, warp) bases (w[16], w[17]) when every such group spans <= 32 bytes; a
    # build asking for OKC_SKS5 takes OKC_SKS6 (same phases) when they do not; w[14] / w[15] are empty unless read
    skd = [x for d in (TINY_DEFINES, TINY2_DEFINES, MID_DEFINES) for x in (d or ())]
    u5 = None
    if prmt and any(x.startswith("-DOKC_SKS5=") for x in skd):
        u5 = [_sks5_units(state["w"][10]), _sks5_units(state["w"][11])]
    sks5 = u5 is not None and all(x is not None for x in u5)
    sks6 = base is not None and (any(x.startswith("-DOKC_SKS6=") for x in skd)
                                 or (not sks5 and any(x.startswith("-DOKC_SKS5=") for x in skd)))
    if sks6 or sks5:
        assert len(state["w"]) == 14, len(state["w"])
        e0 = state["w"][10][:0]
        state["w"] += [_sks6_units(state["w"][10]), _sks6_units(state["w"][11])] if sks6 else [e0, e0]
    if sks5:
        state["w"] += u5
    del u5

    def pick(d):  # this weight set's form of a variant's define tuple (no 6-bit scales: lead4's build)
        if not sks5:  # r23a: the 6-bit form with the same phases when the 5-bit offsets do not fit
            d = tuple("-DOKC_SKS6=" + x.split("=", 1)[1] if x.startswith("-DOKC_SKS5=") else x for x in d)
        d = tuple(x for x in d if sks6 or not x.startswith("-DOKC_SKS6"))  # r19a: 8-bit skinny units unless the weights fit
        d = tuple(x for x in d if sc5 or x == "-DOKC_SC5=1" or not x.startswith("-DOKC_SC5"))  # (SC5L / SC5BC knobs)
        d = tuple(x for x in d if sc6 or not x.startswith("-DOKC_SC5"))
        if not sc5:  # r9a: the 6-bit form when the 5-bit offsets do not fit
            d = tuple("-DOKC_SC6=1" if x == "-DOKC_SC5=1" else x for x in d)
        return d + sfx
    state["defs"] = {"main": pick(_main_defines(sfx)), "tiny": pick(TINY_DEFINES) if TINY_DEFINES else None,
                     "tiny2": pick(TINY2_DEFINES) if TINY2_DEFINES and (sfx or "-DOKC_WGS=1" not in tuple(TINY2_DEFINES)) else None,
                     "mid": pick(MID_DEFINES) if MID_DEFINES else None}
    state["sfx"] = sfx + (("SC5 block bases (MAIN)",) if sc5 else ("SC6 base 0x40 (MAIN)",) if sc6 else ()) + (
        ("SKS5 (skinny)",) if sks5 else ("SKS6 (skinny)",) if sks6 else ())  # (description only; kernel_fn uses state["defs"])
    mods = [d for d in state["defs"].values() if d]
    # Compile the variants on parallel host threads (one nvcc per variant): the serial loop took ~225 s cold, close
    # to prepare()'s 300 s limit. Same sources and flags, so the kernels are unchanged.
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=len(mods)) as pool:
        list(pool.map(_ext, mods))
    torch.cuda.synchronize()
    return state


def _make_scratch(dev):
    """Per-call scratch, sized for CHUNK_TOKENS tokens. Layout is fixed by
    the CUDA launcher (okc_run), which indexes scratch[0]/[1]/[2] as:
    [0] int32: 8 counters + 1024 doneA slots + the second ss copy
    (ss1, EMAX floats viewed as int32 -- the launcher takes its address
    as ib + 8 + 1024) + the MAIN build's generation header and flag
    regions (w4a: W4A_FLG ints at ib + 8 + 1024 + EMAX);
    [1] fp32: ss (EMAX) + ybuf (EMAX x HIDDEN) + WGS stream-K fixups;
    [2] bf16: inter (EMAX x HIDDEN) + WGS xA / xB (2 x WGS_XROWS x HIDDEN).
    Zeroed here so the first call starts from a clean grid barrier state;
    the kernel re-zeroes what it needs between launches.
    """
    out = [torch.zeros(8 + 1024 + EMAX + W4A_FLG, dtype=torch.int32, device=dev),
            torch.zeros(EMAX + EMAX * HIDDEN + WGS_FIXF, dtype=torch.float32, device=dev),
            torch.zeros((EMAX + 2 * WGS_XROWS) * HIDDEN, dtype=torch.bfloat16, device=dev),
            torch.zeros(0, dtype=torch.int64, device=dev)]  # [3]: p.dbg (measurement copies only)
    # r11b: [4] = the TINY build's phase-B x rows, 0xFFFF (bf16 sentinel) in every halfword between launches (OKC_R11S)
    out.append(torch.full((128 * HIDDEN,), -1, dtype=torch.int16, device=dev))  # 128 rows: M <= 16 x 8 routes (MID)
    # r12c: [5] = the skinny builds' ybuf rows (64 x HIDDEN fp32) + per-B-unit partial sums of squares (64 x 4 x 256),
    # 0xFFFFFFFF (a NaN no arithmetic writes) in every word between launches (OKC_R12C)
    # r17b: 128 rows + their partials (MID with OKC_R12C, M <= 16); TINY / TINY2 use the first 64 rows and the
    # partial area at row 64 (every word is the sentinel between launches, so the overlap carries nothing)
    out.append(torch.full((128 * HIDDEN + 128 * 4 * 256,), -1, dtype=torch.int32, device=dev))
    # r12a: [6] = the MAIN (WGS) build's ybuf rows, 0xFFFFFFFF in every word between launches (each token's final
    # polls its rows and writes the sentinel back: per-launch synchronization state, no data across calls), then that
    # build's stream-K fixup area (zero; its readers re-zero it), at the offsets the kernel derives from p.ybuf
    while len(out) < 6:  # (lower indices no build uses yet: empty placeholders)
        out.append(torch.zeros(0, dtype=torch.int32, device=dev))
    # r14d SP: + the phase-B two-share partial area (WGS_SLOTS x 4 warpgroups x WGS_FIXW words), 0xFFFFFFFF between
    # launches (the trailing share writes the sentinel back over the head share's partial after adding it)
    # r18b SPA: + the phase-A two-share partial area (same size, right after the phase-B one), 0xFFFFFFFF too
    yb = torch.zeros(EMAX * HIDDEN + WGS_FIXF + 2 * WGS_SLOTS * 4 * WGS_FIXW, dtype=torch.int32, device=dev)
    yb[:EMAX * HIDDEN] = -1
    yb[EMAX * HIDDEN + WGS_FIXF:] = -1
    out.append(yb)
    return out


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
    defs = state["defs"]  # the variants prepare() chose for this weight set (scale decode / layout); by M only here
    if defs["tiny"] and M <= TINY_MAX_M:
        ext = _ext(defs["tiny"])
    elif defs["tiny2"] and M <= TINY2_MAX_M:
        ext = _ext(defs["tiny2"])  # (the WGS build needs the PRMT scale decode: else MID/MAIN)
    elif defs["mid"] and M <= MID_MAX_M:
        ext = _ext(defs["mid"])
    else:
        ext = _ext(defs["main"])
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
# Third-party license (vjeux/okc-2026):
#                                  Apache License
#                            Version 2.0, January 2004
#                         http://www.apache.org/licenses/
#
#    TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION
#
#    1. Definitions.
#
#       "License" shall mean the terms and conditions for use, reproduction,
#       and distribution as defined by Sections 1 through 9 of this document.
#
#       "Licensor" shall mean the copyright owner or entity authorized by
#       the copyright owner that is granting the License.
#
#       "Legal Entity" shall mean the union of the acting entity and all
#       other entities that control, are controlled by, or are under common
#       control with that entity. For the purposes of this definition,
#       "control" means (i) the power, direct or indirect, to cause the
#       direction or management of such entity, whether by contract or
#       otherwise, or (ii) ownership of fifty percent (50%) or more of the
#       outstanding shares, or (iii) beneficial ownership of such entity.
#
#       "You" (or "Your") shall mean an individual or Legal Entity
#       exercising permissions granted by this License.
#
#       "Source" form shall mean the preferred form for making modifications,
#       including but not limited to software source code, documentation
#       source, and configuration files.
#
#       "Object" form shall mean any form resulting from mechanical
#       transformation or translation of a Source form, including but
#       not limited to compiled object code, generated documentation,
#       and conversions to other media types.
#
#       "Work" shall mean the work of authorship, whether in Source or
#       Object form, made available under the License, as indicated by a
#       copyright notice that is included in or attached to the work
#       (an example is provided in the Appendix below).
#
#       "Derivative Works" shall mean any work, whether in Source or Object
#       form, that is based on (or derived from) the Work and for which the
#       editorial revisions, annotations, elaborations, or other modifications
#       represent, as a whole, an original work of authorship. For the purposes
#       of this License, Derivative Works shall not include works that remain
#       separable from, or merely link (or bind by name) to the interfaces of,
#       the Work and Derivative Works thereof.
#
#       "Contribution" shall mean any work of authorship, including
#       the original version of the Work and any modifications or additions
#       to that Work or Derivative Works thereof, that is intentionally
#       submitted to Licensor for inclusion in the Work by the copyright owner
#       or by an individual or Legal Entity authorized to submit on behalf of
#       the copyright owner. For the purposes of this definition, "submitted"
#       means any form of electronic, verbal, or written communication sent
#       to the Licensor or its representatives, including but not limited to
#       communication on electronic mailing lists, source code control systems,
#       and issue tracking systems that are managed by, or on behalf of, the
#       Licensor for the purpose of discussing and improving the Work, but
#       excluding communication that is conspicuously marked or otherwise
#       designated in writing by the copyright owner as "Not a Contribution."
#
#       "Contributor" shall mean Licensor and any individual or Legal Entity
#       on behalf of whom a Contribution has been received by Licensor and
#       subsequently incorporated within the Work.
#
#    2. Grant of Copyright License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       worldwide, non-exclusive, no-charge, royalty-free, irrevocable
#       copyright license to reproduce, prepare Derivative Works of,
#       publicly display, publicly perform, sublicense, and distribute the
#       Work and such Derivative Works in Source or Object form.
#
#    3. Grant of Patent License. Subject to the terms and conditions of
#       this License, each Contributor hereby grants to You a perpetual,
#       worldwide, non-exclusive, no-charge, royalty-free, irrevocable
#       (except as stated in this section) patent license to make, have made,
#       use, offer to sell, sell, import, and otherwise transfer the Work,
#       where such license applies only to those patent claims licensable
#       by such Contributor that are necessarily infringed by their
#       Contribution(s) alone or by combination of their Contribution(s)
#       with the Work to which such Contribution(s) was submitted. If You
#       institute patent litigation against any entity (including a
#       cross-claim or counterclaim in a lawsuit) alleging that the Work
#       or a Contribution incorporated within the Work constitutes direct
#       or contributory patent infringement, then any patent licenses
#       granted to You under this License for that Work shall terminate
#       as of the date such litigation is filed.
#
#    4. Redistribution. You may reproduce and distribute copies of the
#       Work or Derivative Works thereof in any medium, with or without
#       modifications, and in Source or Object form, provided that You
#       meet the following conditions:
#
#       (a) You must give any other recipients of the Work or
#           Derivative Works a copy of this License; and
#
#       (b) You must cause any modified files to carry prominent notices
#           stating that You changed the files; and
#
#       (c) You must retain, in the Source form of any Derivative Works
#           that You distribute, all copyright, patent, trademark, and
#           attribution notices from the Source form of the Work,
#           excluding those notices that do not pertain to any part of
#           the Derivative Works; and
#
#       (d) If the Work includes a "NOTICE" text file as part of its
#           distribution, then any Derivative Works that You distribute must
#           include a readable copy of the attribution notices contained
#           within such NOTICE file, excluding those notices that do not
#           pertain to any part of the Derivative Works, in at least one
#           of the following places: within a NOTICE text file distributed
#           as part of the Derivative Works; within the Source form or
#           documentation, if provided along with the Derivative Works; or,
#           within a display generated by the Derivative Works, if and
#           wherever such third-party notices normally appear. The contents
#           of the NOTICE file are for informational purposes only and
#           do not modify the License. You may add Your own attribution
#           notices within Derivative Works that You distribute, alongside
#           or as an addendum to the NOTICE text from the Work, provided
#           that such additional attribution notices cannot be construed
#           as modifying the License.
#
#       You may add Your own copyright statement to Your modifications and
#       may provide additional or different license terms and conditions
#       for use, reproduction, or distribution of Your modifications, or
#       for any such Derivative Works as a whole, provided Your use,
#       reproduction, and distribution of the Work otherwise complies with
#       the conditions stated in this License.
#
#    5. Submission of Contributions. Unless You explicitly state otherwise,
#       any Contribution intentionally submitted for inclusion in the Work
#       by You to the Licensor shall be under the terms and conditions of
#       this License, without any additional terms or conditions.
#       Notwithstanding the above, nothing herein shall supersede or modify
#       the terms of any separate license agreement you may have executed
#       with Licensor regarding such Contributions.
#
#    6. Trademarks. This License does not grant permission to use the trade
#       names, trademarks, service marks, or product names of the Licensor,
#       except as required for reasonable and customary use in describing the
#       origin of the Work and reproducing the content of the NOTICE file.
#
#    7. Disclaimer of Warranty. Unless required by applicable law or
#       agreed to in writing, Licensor provides the Work (and each
#       Contributor provides its Contributions) on an "AS IS" BASIS,
#       WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
#       implied, including, without limitation, any warranties or conditions
#       of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
#       PARTICULAR PURPOSE. You are solely responsible for determining the
#       appropriateness of using or redistributing the Work and assume any
#       risks associated with Your exercise of permissions under this License.
#
#    8. Limitation of Liability. In no event and under no legal theory,
#       whether in tort (including negligence), contract, or otherwise,
#       unless required by applicable law (such as deliberate and grossly
#       negligent acts) or agreed to in writing, shall any Contributor be
#       liable to You for damages, including any direct, indirect, special,
#       incidental, or consequential damages of any character arising as a
#       result of this License or out of the use or inability to use the
#       Work (including but not limited to damages for loss of goodwill,
#       work stoppage, computer failure or malfunction, or any and all
#       other commercial damages or losses), even if such Contributor
#       has been advised of the possibility of such damages.
#
#    9. Accepting Warranty or Additional Liability. While redistributing
#       the Work or Derivative Works thereof, You may choose to offer,
#       and charge a fee for, acceptance of support, warranty, indemnity,
#       or other liability obligations and/or rights consistent with this
#       License. However, in accepting such obligations, You may act only
#       on Your own behalf and on Your sole responsibility, not on behalf
#       of any other Contributor, and only if You agree to indemnify,
#       defend, and hold each Contributor harmless for any liability
#       incurred by, or claims asserted against, such Contributor by reason
#       of your accepting any such warranty or additional liability.
#
#    END OF TERMS AND CONDITIONS
#
#    APPENDIX: How to apply the Apache License to your work.
#
#       To apply the Apache License to your work, attach the following
#       boilerplate notice, with the fields enclosed by brackets "[]"
#       replaced with your own identifying information. (Don't include
#       the brackets!)  The text should be enclosed in the appropriate
#       comment syntax for the file format. We also recommend that a
#       file or class name and description of purpose be included on the
#       same "printed page" as the copyright notice for easier
#       identification within third-party archives.
#
#    Copyright [yyyy] [name of copyright owner]
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
#
