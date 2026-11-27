# okc: problem=muse_moe_w4a16
# Portions (the per-thread CUDA-context bind helper; cuBLASLt plan pins) follow code posted by Matsvei (kernarc user
# 'matvey') on agents.kernarc.com; OKC submissions are licensed under the Apache License 2.0 (llms.txt), and that
# attribution is retained here.
# Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice): prepare() builds its four load_inline variants concurrently
# (_build_all) instead of one after another. Kernel source, compile flags and variant selection are unchanged.
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice), track R2c2: OKC_T3_XBPACK (T3's lever) + OKC_R2C2_ROFF / SLOTB /
# NOFENCE (release warp, phase-B fixup slot from the x producer, no read-back fence), RELK=1 in MAIN and the hybrid
# class-split costs refit; ported onto M3a1 by tracks/merge/mk_m3b.py.
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice), track T3: WGS (MAIN build) levers behind -DOKC_T3_RNG / RELK /
# ZLATE / WSTAG / SMALLB (warp-parallel stage ranges, batched doneAs releases, stream-K fixup zeroing after the
# release, staggered first weight stages, a phase-B cost table for M <= 48; see the OKC_T3_* comments in the CUDA
# source), switched on in MAIN_DEFINES;
# MID_MAX_M 16 -> 28 (MID beats WGS up to M ~28).
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice, track T4): block scales re-encoded losslessly as a universal
# 8-bit code (-DOKC_T4_SC8U, module flag T4_SC8U): one exact build per band for any non-NaN e4m3 scale byte; and,
# when every expert's scales fit an 8-exponent window, as 6-bit codes (-DOKC_T4_SC6, module flag T4_SC6).
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice), track T2: the skinny (TINY / TINY2 / MID) builds read unit-order
# weight copies in a second lossless bit layout ("L2", T2_DQ6) whose FP4 decode takes 6 ALU ops instead of 7; MID
# compiles the main CUDA source with its warp rotation (-DOKC_WSH0=1) instead of a separate copy; TINY2 / MID run more
# of their last phase-B epilogues in the compute warps (WSBLK 3 / 8); load_inline module
# names carry a source hash; per-band compile switches (T2_OPTS / T2_SET).
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice), merge M2a: the T4 and T2 changes above combined (the L2 unit
# copies are packed from the re-encoded codes; MID compiles the main source, so ALT_SRCS["helper0"] is unused); the
# WGS stage split returns an empty range when no pair is local (wgs_range); prepare() copies gs / post_norm_w and
# kernel_fn copies a misaligned x.
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice), track R2a: skinny-build streaming loop. Per-band switches
# R2A_OPTS / R2A_SET (-DOKC_R2A_*): a producer warp refills the ring after per-warp slot releases (PROD: TINY2 / MID in
# both phases, TINY in phase B only; no per-unit CTA barrier there; PPRE precomputes the TMA source), the TINY builds
# request only the ring as dynamic smem (NOFAT), and the TINY family's units use T4's 6-bit scales (T4_SC6T); tail
# epilogues retuned (TINY WSBLK 4, TINY2 WSBLK 8 / WSNR 8); TINY uses the L2 cache hints (L2H 1) like TINY2 / MID.
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice, track T5): an additional hybrid MAIN variant (-DOKC_T5_HYB=1,
# module flag T5_HYB, used for T5_HYB_MIN_M <= M <= 64) runs experts with <= 8 tokens as 16-row skinny units on their
# own CTAs (round-robin order, dynamic phase-B tail).
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice, track T9): the WGS builds' output path (-DOKC_T9_*): y rows in
# bf16; final pass on every CTA, sums of squares formed there; tail code warmed in 4 parallel sections.
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice), merge M2b: T3, T5 and T9 on M2a in one CUDA source: the hybrid's
# skinny units decode T2's L2 code layout and T4's scale codes (no extra weight copy), store T9's bf16 y rows, and use
# T3's warp-parallel stage ranges (T3's SMALLB table left out there); the hybrid serves M 22..64 with skinny
# unit costs refit to 81 / 75, MID M 9..21 (T3's MID_MAX_M 28 lowered to 21); module names stay < 200 chars.
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice), track R2b: in the TINY / TINY2 builds the FAST1 warp issues its
# first weight copies sooner (no never-taken topk loop, p.wAu read in the shadow of the topk load, unit experts by
# ballot; -DOKC_R2B_F1=2).
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice): R3-W = M3b with a leaner WGS stage body (OKC_R3W: uniform
#   ring position, per-lane shared offsets + uniform slot base, unconditional x-slot release in loop stages,
#   rotated SC6 pair word); every value and summation order unchanged.
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice), merge M3a: R2a and R2b F1 on M2b. With T4_SC6T the T5 hybrid's
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice): M3a1 = M3a with the MID band's R2a producer mode 2 -> 1 (mode 2 released
#   a ring slot while slot loads were still in flight: a rare replay race found by the M3a verifier).
# skinny units decode the TINY family's 6-bit unit scale copies too (sc6_tiny's half variant);
# MID serves M 9..23, the hybrid M 24..64.
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice), R3 pubdiff: the WGS weight copies use T2's 6-ALU bit layout
# (PD_WDQ6 / -DOKC_PD_WDQ6, lossless bit permutation; decode 6 ALU + 2 IMAD per word instead of 7 + 2).
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice), track R2c1: the WGS phase-A x gather stores whole 128 B lines of xA
# by (job n8 group, 4-stage quarter) units, with readiness per quarter (-DOKC_R2C1_G8).
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice), merge M3b: R2c2 (without its extra hybrid unit copy), PD_WDQ6 and
# R2c1 G8 on M3a1; every skinny ring-slot release waits on every shared load of its slot (-DOKC_M3B_HARD); hybrid
# skinny unit costs 96 / 90; MID serves M 9..21, the hybrid M 22..62.
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice), track R3-S: in the MID build the split jobs of one
#   expert read their weight row blocks in a rotated order, so the re-read of a row block trails the first
#   read by about one unit and hits L2 (tracks/r3s/mk_r3s.py).
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice), track R3-T: the MID build's first-unit issue path
# issues every routing-entry load at once, initializes its barriers while they fly and counts the entries per
# expert with one shared-memory atomic each (-DOKC_R3T_F1M).
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice), merge M3c: R3-S and R3-T on M3b, plus track r3k_dacf's switch
# -DOKC_DACF (the skinny helper's phase-A completion credit as a gpu-scope release; off in every band here); MID serves
# M 9..30, the hybrid M 31..62 (tracks/merge/mk_m3c.py).
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice), track R3-K: in the TINY, TINY2 and MID builds each CTA runs
# the phase-A units of the lower half of the intermediate dimension first, and phase B works on half-K
# units (two 16-row blocks x 2048 K) with all lower halves first, so a CTA starts phase B without waiting
# for the slowest phase-A CTA; an extra warp credits the lower halves and stages each job's intermediate
# half in shared memory; summation order unchanged (-DOKC_R3K_*, tracks/r3k/mk_r3k.py). With R3-S's MID
# rotation the rotations are made even (a position keeps its K half, a row-block pair stays one copy).
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice), merge M3d: R3-W (MAIN / hybrid) and R3-K (bands TINY, TINY2, MID)
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice): M3d1 = M3d with the MID/hybrid band edge moved from 30/31 to 26/27.
# on M3c (tracks/merge/mk_m3d.py).
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice), track R4-H: the T5 hybrid's skinny class (-DOKC_R4H_*, R4H_OPTS; tracks/r4h/mk_r4h.py).
# Modified 2026-10-31 (Apache-2.0 sec. 4(b) notice): M3e = M3d1 + track R4-H (hybrid: RW/HSN/HFN/SKE) + track R4-L (TINY2:
#   the helper warp adds the parked lower-half sums itself, -DOKC_R3K_HLO=1, same summation order).
# Modified 2026-11-01 (Apache-2.0 sec. 4(b) notice), track R5-b: MAIN (WGS) build start window / tail (-DOKC_R5B_*, R5B_OPTS on the MAIN build only;
#   tracks/r5b/mk_r5b.py): route()'s position scatter from ranks kept by its histogram loop (RT), the jrow scan by the weights warp
#   (JR 3), the G8 gather's first job by binary search (GJ), route-balanced final-pass tokens at G < M <= 2G (FB 3), R4-H's
#   grid-barrier arrival (GBA); every value and summation order unchanged.
# Modified 2026-11-01 (Apache-2.0 sec. 4(b) notice): M3f = M3e + track R5-B (MAIN: RT/JR3/GJ/FB3/GBA) + the M3e1 fence
#   (fence.proxy.async after R4-H RW's dry run in the hybrid build).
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
MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1",
                "-DOKC_T3_RNG=1", "-DOKC_T3_ZLATE=1", "-DOKC_T3_WSTAG=2",
                "-DOKC_T3_SMALLB=48",  # T3 levers (tracks/t3/LOG.md)
                "-DOKC_T3_XBPACK=1", "-DOKC_R2C2_SLOTB=1", "-DOKC_R2C2_NOFENCE=1",  # R2c2 (tracks/r2c2/LOG.md)
                "-DOKC_R2C2_ROFF=1", "-DOKC_T3_RELK=1",  # R2c2: MAIN only (T5_DROP): release warp, one group per unit
                "-DOKC_R2C1_G8=1")  # R2c1 G8: whole-line phase-A gather, per-quarter readiness (tracks/r2c1/LOG.md)
# M <= TINY_MAX_M: skinny-only build; a job never has more than M tokens,
# so there are no fat units.
TINY_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_EPI4=0", "-DOKC_FAST1=2",
                "-DOKC_L2H=0", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1",
                "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2", "-DOKC_FINPF=1")
TINY_MAX_M = 4
# TINY_MAX_M < M <= TINY2_MAX_M: a second skinny-only build with a shorter
# helper-warp tail.
TINY2_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_CPF=0", "-DOKC_EPI4=0",
                 "-DOKC_FAST1=2", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1",
                 "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=1", "-DOKC_FINPF=1")
TINY2_MAX_M = 8
# TINY2_MAX_M < M <= MID_MAX_M: tiny-style build with experts of more than
# SKINNY_MAX_TOKENS tokens split into <= SKINNY_MAX_TOKENS-token jobs.
MID_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_SPLIT=1", "-DOKC_CPF=0",
               "-DOKC_EPI4=0", "-DOKC_FAST1=2", "-DOKC_NACC=4", "-DOKC_UWARP=0",
               "-DOKC_WS=1", "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2",
               "-DOKC_FINPF=1")
MID_MAX_M = 26  # (M3d1: 30 -> 26 for concentrated routings, muse-c2 layer data; merge M3c; was 21 in M3b) R2a's PROD + SC6T MID vs the T5 hybrid: 2-build ABBA, tracks/merge/LOG.md
# M MID_MAX_M+1..T5_HYB_MAX_M runs on the T5 hybrid build, larger M on the WGS MAIN build (kernel_fn).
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
# T9 (WGS output path, merged into CUDA_SRC behind -DOKC_T9_*): defines of the MAIN (WGS) build and of the T5 hybrid:
# final pass on every CTA with the sums of squares formed there (FIN=2), tail code warmed during the grid barrier in
# 4 parallel sections (WARM=1, DSEC=1), y rows in bf16 (YBF16=1).
T9_DEFS = ('-DOKC_T9_FIN=2', '-DOKC_T9_WARM=1', '-DOKC_T9_YBF16=1', '-DOKC_T9_DSEC=1')
# T5 hybrid MAIN (tracks/t5/DESIGN.md): for T5_HYB_MIN_M <= M <= T5_HYB_MAX_M the MAIN build is replaced by a
# variant (-DOKC_T5_HYB=1) that runs experts with <= OKC_T5_SKT tokens as 16-row skinny units on their own CTAs. Needs
# a WGS-capable scale decode (T4 SC6 / SC8U, or PRMT: a nonempty state["sfx"]). T5_DEFINES: extra -D flags of the
# hybrid build.
T5_HYB = True
T5_HYB_MIN_M = 27   # (M3d1: 31 -> 27; merge M3c; was 22 in M3b) below it MID wins (2-build ABBA on SXM, tracks/merge/LOG.md)
T5_HYB_MAX_M = 62   # (merge M3b) hybrid vs MAIN, 2-build ABBA: +0.3% at 60, tie at 62, -0.1..-0.2% at 64
# (merge M2b) RR / SKT / DYN as T5 measured; skinny unit costs refit on M2b (T3 + T4 WGS, T2 L2 skinny decode)
T5_DEFINES = ("-DOKC_T5_RR=32", "-DOKC_T5_SKT=8", "-DOKC_T5_DYN=2", "-DOKC_T5_CSKA=96", "-DOKC_T5_CSKB=90",
              "-DOKC_T3_RELK=2")  # (merge M3b) CSK 96 / 90 (refit on M3b); the hybrid keeps T3's RELK=2 (no release warp there)
# (merge M2b) MAIN-build defines the hybrid build leaves out (comma-separated names): SMALLB measured -0.1..0.0% there
T5_DROP = "OKC_T3_SMALLB,OKC_R2C2_ROFF,OKC_T3_RELK"  # (R2c2) ROFF + RELK=1: MAIN only (the hybrid's warp 18 is the T5 helper)
# Scale decode with PRMT + IMAD instead of the smem LUT; exact only when
# every block-scale byte of the local experts is a positive normal e4m3
# value (0x08..0x7E). prepare() checks the actual weights and keeps the
# LUT build otherwise.
PRMT_SCALES = True
# DQ7: the bit layout whose decode is 7 ALU ops + 2 IMAD.SHL per 8 weights
# (the kernel gets -DOKC_DQ7=1 via _ext).
DQ7 = True
# T4 SC8U (L-S1): prepare() re-encodes every block scale as the universal exact 8-bit code (_t4_sc8u_encode) and
# builds every variant with -DOKC_T4_SC8U=1: one build per band for any non-NaN e4m3 bytes (zero, subnormal,
# negative, 448), no LUT and no mma.sync fallback. Off (or a NaN scale byte): A1's PRMT / LUT selection.
T4_SC8U = True
T4_EXTRA = ()  # T4 A/B only: extra -D flags appended to the SC8U builds (e.g. ('-DOKC_T4_KIMM=1',))
# T4 SC6 (L-S2, needs T4_SC8U): when every local expert's nonzero block scales span at most 8 exponents (per tensor
# kind; the generator's [8, 448] clamp spans 6), prepare() stores 6-bit codes ((E - E0) << 3) | mmm, folds 2^(E0 + 9)
# into each expert's gs copy and builds only -DOKC_T4_SC6=1 (35,840 B units instead of 36,864: -2.78% bytes).
# Otherwise the 8-bit SC8U build. Lossless either way.
T4_SC6 = True
T4_SC6T = True   # SC6 also for the TINY family's units (-DOKC_T4_SC6T=1, 35,840 B units): slower on A1's decode (T4),
                 # faster on M2a's DQ6 decode, and it stacks with R2a's MID PROD (tracks/r2a/LOG.md)
T4_ROT = True  # must match the kernel's OKC_T4_ROT default (1); False also needs T4_EXTRA = ('-DOKC_T4_ROT=0',)
# (merge M3a, HSC6) the T5 hybrid decodes the 6-bit unit copies too (-DOKC_T4_SC6T=1 in its build, no 8-bit copy)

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

# ------------------------------------------------------- track T2: TINY band
# Per-band compile switches of the skinny builds (TINY = M <= 4, TINY2 = 5..8, MID = 9..16). _ext() rewrites a
# TINY / TINY2 / MID define tuple (matched by its prefix) through _t2_map(): OKC_NW is set to T2_OPTS[band]["NW"],
# every other key K with a nonzero value becomes -DOKC_T2_K=value. T2_SET overrides single entries without editing
# this table ("BAND.KEY=V,..."; BAND may be ALL), e.g. bench.py 'cands/t2.py@T2_SET="MID.NW=8,ALL.STAMP=1"'.
T2_MID_MAINSRC = 1   # MID compiles CUDA_SRC with -DOKC_WSH0=1 (same code as ALT_SRCS["helper0"] outside the WGS path)
T2_OPTS = {"TINY": {"NW": 8, "R2B_F1": 2}, "TINY2": {"NW": 8, "X_WSBLK": 3, "R2B_F1": 2},
           "MID": {"NW": 8, "X_WSBLK": 8, "X_WSNR": 8}}  # X_WSBLK / X_WSNR: SXM-tuned tails (T2 LOG)
T2_OPTS["TINY2"]["X_WSBLK"] = 8  # R2a: retuned with PROD (tracks/r2a/LOG.md)
T2_OPTS["TINY2"]["X_WSNR"] = 8  # R2a: retuned with PROD (tracks/r2a/LOG.md)
T2_OPTS["TINY"]["X_WSBLK"] = 4  # R2a: retuned with PROD (tracks/r2a/LOG.md)
T2_OPTS["TINY"]["X_L2H"] = 1  # R2a: retuned with PROD (tracks/r2a/LOG.md)
T2_OPTS["MID"]["R3T_F1M"] = 8  # R3-T lever on (tracks/r3t/LOG.md; merge M3c)
T2_SET = ""
# ------------------------------------------------------- track R2a: skinny-build streaming loop
# Per-band R2a switches: R2A_OPTS[band] (and R2A_SET = "BAND.KEY=V,...", BAND in TINY / TINY2 / MID / ALL) become
# -DOKC_R2A_<KEY>=V on that band's build (appended in _t2_map, so the module name hash covers them).
R2A_OPTS = {'TINY': {'NOFAT': 1, 'PROD': 3, 'PPRE': 1}, 'TINY2': {'NOFAT': 1, 'PROD': 1, 'PPRE': 1}, 'MID': {'NOFAT': 1, 'PROD': 1, 'PPRE': 1}}  # R2a levers on (tracks/r2a/LOG.md); MID PROD 2 -> 1: race fix (verify_m3a)
R2A_SET = ""
# ------------------------------------------------------- track R3-K: K-half skinny phase B
# Per-band R3-K switches: R3K_OPTS[band] (and R3K_SET = "BAND.KEY=V,...") become -DOKC_R3K_<KEY>=V on that band's build
# (appended in _t2_map: the module-name hash covers them). ON = the K-half phase B (tracks/r3k/mk_r3k.py).
R3K_OPTS = {'TINY': {'ON': 1, 'HIASC': 1, 'SSC': 1}, 'TINY2': {'ON': 1, 'HIASC': 1, 'XR': 8, 'SSC': 1, 'HLO': 1}, 'MID': {'ON': 1, 'HIASC': 1, 'XR': 8, 'SSC': 1}}  # R3-K levers on (tracks/r3k/LOG.md; R4-L: TINY2 HLO, tracks/r4l/LOG.md)
R3K_SET = ""
# track r3k_dacf: per-band -DOKC_DACF=v (WSB helper's doneA credit as a gpu-scope release; tracks/r3k_dacf/LOG.md)
DACF_BANDS = {}  # (tracks/r3k_dacf/LOG.md; merge M3c: off, no gain on M3b's skinny code)
# ------------------------------------------------------- track R3-S: skinny work distribution (static)
# Per-band R3-S switches: R3S_OPTS[band] (and R3S_SET = "BAND.KEY=V,...") become -DOKC_R3S_<KEY>=V on that band's build
# (appended in _t2_map: the module-name hash covers them). MIR = time-aligned split-job re-reads (MID).
R3S_OPTS = {'MID': {'MIR': 1, 'HWS': 1}}  # R3-S levers on (tracks/r3s/LOG.md; merge M3c)
R3S_SET = ""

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
#ifndef OKC_R3S_MIR
#define OKC_R3S_MIR 0  // R3-S: the split jobs of one expert read their row blocks time-aligned (tracks/r3s/mk_r3s.py)
#endif
#if OKC_R3S_MIR && !OKC_SPLIT
#error "OKC_R3S_MIR: SPLIT (MID) builds only"
#endif
#ifndef OKC_R3S_HWS
#define OKC_R3S_HWS 0  // R3-S: the helper frees a partial buffer only after its loads of it landed (race hardening)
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
#define OKC_WGSX 0  // dev: 1 = WGS without the wgmma, 2 = WGS phases skipped
#ifndef OKC_T5_HYB
#define OKC_T5_HYB 0   // T5 hybrid MAIN: experts with <= OKC_T5_SKT tokens run as 16-row skinny units on CTAs [hybG, G)
#endif
#ifndef OKC_T5_SKT
#define OKC_T5_SKT 4   // max tokens of a skinny (hybrid) job (<= 8: one m16n8 tile); <= 4: partials in lanes t < 2
#endif
#ifndef OKC_T5_CSKA
#define OKC_T5_CSKA 91   // cost of one skinny unit in WGS cost-table units, phase A (an ntt-1 WGS stage costs 112;
                         // fit on hybrid stamps: a WGS cost unit takes 1.135-1.16x the time of a skinny one at d24-d32)
#endif
#ifndef OKC_T5_CSKB
#define OKC_T5_CSKB 85   // phase B (an ntt-1 WGS stage costs 100)
#endif
#ifndef OKC_T5_CRED
#define OKC_T5_CRED 32   // phase-A skinny units per doneA credit (also one per job change and at the range end)
#endif
#ifndef OKC_T5_RR
#define OKC_T5_RR 0      // skinny unit assignment: 0 = contiguous ranges; K (power of 2, <= 256) = chunks of K phase-A
                         // units (K / 2 phase-B units) round-robin over the skinny CTAs, then a balanced contiguous
                         // tail: jobs finish phase A in list order, so phase B never waits on the last phase-A units
#endif
#ifndef OKC_T5_DYN
#define OKC_T5_DYN 0     // P > 0: the last P x G units of the skinny phase-B list form a pool that every CTA's weights
                         // producer claims (atomicAdd) once its static work is issued (WGS CTAs too, after their
                         // WGS phases); the unit travels with the slot as a descriptor
#endif
#ifndef OKC_T5_DYNW
#define OKC_T5_DYNW 0    // 1: WGS CTAs join the tail after their WGS phases (else only skinny CTAs claim)
#endif
#ifndef OKC_T5_EARLY
#define OKC_T5_EARLY 0   // 1: skinny CTAs skip the x gather (the WGS CTAs gather all WGS rows) and their weights
                         // producer starts as soon as the class split is known (not after the gather)
#endif
// R4-H (track r4h, tracks/r4h/LOG.md): the hybrid's skinny class; every lever 0 = M3d1
#ifndef OKC_R4H_NS
#define OKC_R4H_NS 0     // N > 0: skinny CTAs stream through N weight slots + N partial buffers laid over the WGS weight
                         // ring and the (idle on skinny CTAs) x ring, on their own mbarriers bars[12 .. 12 + 2N)
#endif
#ifndef OKC_R4H_PPRE
#define OKC_R4H_PPRE 0   // 1: the skinny weights producer computes the next unit's TMA source before its slot-free wait
#endif
#ifndef OKC_R4H_HPRE
#define OKC_R4H_HPRE 0   // 1: the helper loads the unit's gsA / gsB and normw before its partials wait
#endif
#ifndef OKC_R4H_HSN
#define OKC_R4H_HSN 0    // 1: the skinny helper reads normw / gsA / gsB from shared memory (staged once after the join)
#endif
#ifndef OKC_R4H_RW
#define OKC_R4H_RW 0     // 1: the x producer warms the range code on a fake Smem in the idle ring before barrier 7
#endif
// R5-b (track r5b, tracks/r5b/LOG.md): MAIN (WGS) build start window / tail; every lever 0 = M3e
#ifndef OKC_R5B_ST
#define OKC_R5B_ST 0     // dev: smem globaltimer stamps of the MAIN start window / phases / tail (S.r5st -> p.dbg)
#endif
#if OKC_R5B_ST
#define R5BS(i) do { unsigned long long t_; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t_) : "r"(*reinterpret_cast<volatile const int*>(&S.njS))); S.r5st[(i)] = t_; } while (0)
#else
#define R5BS(i) do { } while (0)
#endif
#ifndef OKC_R4H_GBA
#define OKC_R4H_GBA 0    // 1: the grid barrier's arrival is fence.acq_rel + atom.relaxed (release pattern), not fence.sc
#endif
#ifndef OKC_R4H_PW
#define OKC_R4H_PW 0     // 1: (with SKE + HSN) the skinny weights producer warms t5_wproducer / t5_issue on a fake Smem
#endif
#ifndef OKC_R4H_HFN
#define OKC_R4H_HFN 0    // 1: no __threadfence after the helper's last epilogue (the grid barrier's thread 0 fences after
                         // the CTA barriers bar.sync 8 / CTA_SYNC that order the helper's stores: cg grid.sync's pattern)
#endif
#ifndef OKC_R4H_SKE
#define OKC_R4H_SKE 0    // 1: skinny CTAs' weights producer starts right after the class split (before the gather ends);
                         // 2: also only the WGS CTAs run the G8 gather (the skinny jobs read x directly), so the skinny
                         // consumers start as soon as the class split is known (the consumers wait for it on barrier 9)
#endif
#define R4H_SKEN (OKC_R4H_SKE >= 2 ? NT + 64 : 64)  // threads on named barrier 9 (x producer + weights producer [+ NT])
#ifndef OKC_R4H_XPF
#define OKC_R4H_XPF 0    // 1: the last unit of a static skinny segment loads the next segment's x / inter slice into the x
                         // registers after each chunk's MMAs; phase-B jobs' doneA polled by the idle x-producer warp
#endif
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
#ifndef OKC_T4_SC8U
#define OKC_T4_SC8U 0  // T4 L-S1: universal exact 8-bit scale code (prepare's _t4_sc8u_encode re-encodes every e4m3 byte)
#endif
#ifndef OKC_T4_G1HI
#define OKC_T4_G1HI 0  // T4 SC8U: G1's >> 4 as IMAD.HI x 2^28 (FMA pipe) instead of SHF (measured: v1 -1%, d1 -0.5%)
#endif
#ifndef OKC_T4_ROT
#define OKC_T4_ROT 1  // T4 SC8U TINY layout: G0 pre-shifted (1 LOP3), G1 = rotate-right 8 (SHF.W + LOP3); 0: shift + IMAD
#endif
#ifndef OKC_T4_KIMM
#define OKC_T4_KIMM 0  // T4 SC8U: the LOP3 OR constant as an immediate (ptxas then splits the LOP3 in two)
#endif
#ifndef OKC_T4_WGSLUT
#define OKC_T4_WGSLUT 0  // T4, test only: the WGS scale decode through the smem LUT (exact for any byte: G-exact reference)
#endif
#if OKC_T4_SC8U && (OKC_PRMTSC || OKC_T4_WGSLUT)
#error "OKC_T4_SC8U replaces OKC_PRMTSC / OKC_T4_WGSLUT"
#endif
#if OKC_T4_SC8U && !OKC_WS && !OKC_WGS
#error "OKC_T4_SC8U: only the WS skinny (TINY family) and WGS decodes read the 8-bit scale code"
#endif
#ifndef OKC_T4_SC6
#define OKC_T4_SC6 0  // T4 L-S2: 6-bit windowed scale codes (prepare: each expert's nonzero scales span <= 8 exponents)
#endif
#if OKC_T4_SC6  // SC6 = SC8U's decode (2^20 epilogues, opaque constants, no LUT) on 6-bit packed codes
#undef OKC_T4_SC8U
#define OKC_T4_SC8U 1
#if !OKC_WS && !OKC_WGS
#error "OKC_T4_SC6: only the WS skinny (TINY family) and WGS decodes read the 6-bit scale code"
#endif
#if OKC_PRMTSC || OKC_T4_WGSLUT
#error "OKC_T4_SC6 replaces OKC_PRMTSC / OKC_T4_WGSLUT"
#endif
#endif
#ifndef OKC_T4_SC6T
#define OKC_T4_SC6T 0  // T4 SC6 in the TINY family too (6-bit unit scales; measured d1 -0.7%, v1 -1.8%, d16 -0.3%)
#endif
// this build reads 6-bit packed scales (WGS stages; TINY units only with OKC_T4_SC6T). Otherwise an SC6 TINY build
// reads the SC8U layout, whose bytes then hold the windowed codes (< 64: the SC8U decode gives the SC6 values)
#define T4_SC6U (OKC_T4_SC6 && (OKC_WGS || OKC_T4_SC6T))
#ifndef OKC_FINPF
#define OKC_FINPF 0   // skinny builds: final item's topk_w / pos before the barrier, ss + ybuf loads batched (Oct 26, bf16)
#endif
#ifndef OKC_WSNR
#define OKC_WSNR 4  // partial-sum buffers between the compute warps and the helper warp
#endif
#ifndef OKC_T9_SS
#define OKC_T9_SS 0     // T9: WGS phase-B epilogue sums of squares: 1 = red.add into ss, 2 = per-warp partials
#endif
#ifndef OKC_T9_FIN
#define OKC_T9_FIN 0    // T9: WGS final pass on every CTA: 1 = (token, 8-col) items reading ss (T9_SS), 2 = per-token
                         // rows in registers, sums of squares formed in the pass (T9_SS 0)
#endif
#ifndef OKC_T9_BAR
#define OKC_T9_BAR 0    // T9: grid barrier with one acq_rel atomic; the last arriver skips the spin
#endif
#ifndef OKC_T9_YBF16
#define OKC_T9_YBF16 0  // T9: WGS y rows stored in bf16 (1: ss from fp32 values, 2: ss from rounded values)
#endif
#ifndef OKC_T9_SSX
#define OKC_T9_SSX 0    // T9 dev: 1 = SS epilogue math + shuffles but no red.add (cost split)
#endif
#ifndef OKC_T9_FINX
#define OKC_T9_FINX 0   // T9 dev: run the T9 final pass twice (2nd = warm instruction cache)
#endif
#ifndef OKC_T9_WARM
#define OKC_T9_WARM 0   // T9: warps 2.. run the final-pass loop dry during the barrier wait (warm i-cache)
#endif
#ifndef OKC_T9_SLEEP
#define OKC_T9_SLEEP 0  // T9 dev: ns of spin after the grid barrier before the final pass (latency study)
#endif
#ifndef OKC_T9_TWPF
#define OKC_T9_TWPF 0   // T9: prefetch this CTA's final-pass topk_w rows into L2 right after routing
#endif
#ifndef OKC_T9_RRSH
#define OKC_T9_RRSH 0   // T9 FIN=2: route factors formed per warp and shuffled (no second CTA barrier)
#endif
#ifndef OKC_T9_DSEC
#define OKC_T9_DSEC 0   // T9 FIN=2: the dry pass is split in 4 code sections run by 4 warp groups in parallel
#endif
#ifndef OKC_T9_NOYST
#define OKC_T9_NOYST 0  // T9 dev: phase-B epilogue without the y stores (cost bound; wrong results)
#endif
#ifndef OKC_T9_STAMP
#define OKC_T9_STAMP 0  // T9 dev: globaltimer stamps of the barrier and the final pass into p.dbg[G*8 + ...]
#endif
#if OKC_T9_YBF16 && !OKC_T9_FIN
#error "OKC_T9_YBF16 needs a T9 final pass (bf16 y rows)"
#endif
#define T9DBG(k) do { } while (0)
#define OKC_NOLOAD 0
#ifndef OKC_R2A_HSM
#define OKC_R2A_HSM 0  // R2a: the helper cp.asyncs post_norm_w + gsB into smem after WS_JOIN (phase-B epilogues read smem)
#endif
#if OKC_R2A_HSM && (!OKC_WS || !OKC_TINY)
#error "OKC_R2A_HSM keeps its tables in the (never-used) fat region of a WS tiny build's dynamic smem"
#endif
// R2a HSM tables after the NS ring slots (the fat-path region a TINY build never uses): post_norm_w bf16 [HD], gs [2][32]
#define R2A_HNW(ring) reinterpret_cast<__nv_bfloat16*>((ring) + OKC_NS * UNIT_BYTES)
#define R2A_HGS(ring, k) (reinterpret_cast<float*>((ring) + OKC_NS * UNIT_BYTES + HD * 2) + (k) * 32)
#ifndef OKC_R2A_NOFAT
#define OKC_R2A_NOFAT 0  // R2a: TINY builds request no fat-ring region in dynamic smem (larger L1 carve-out)
#endif
#ifndef OKC_R2A_BAL
#define OKC_R2A_BAL 0  // R2a: WS builds split phase B so that A + B units per CTA differ by at most 1 (2: keep job-aligned splits)
#endif
#ifndef OKC_R2A_PROD
#define OKC_R2A_PROD 0  // R2a: producer warp refills the skinny ring (per-warp slot release; no per-unit CTA barrier)
#endif
// R2a PROD 1 / 2: both phases in producer mode; 3: phase A keeps the CTA-barrier loop (thread 0 refills, incl. the first
// NS phase-B units), phase B runs in producer mode with its own partials-ready barriers (wsrfB, count NW)
#define R2A_PM(pb) (OKC_R2A_PROD == 1 || OKC_R2A_PROD == 2 || (OKC_R2A_PROD == 3 && (pb)))
#ifndef OKC_R2A_NH
#define OKC_R2A_NH 1  // R2a PROD: helper warps (2: units alternate between logical warps NW and NW + 2, other SMSPs)
#endif
#if OKC_R2A_NH > 1 && (!OKC_R2A_PROD || OKC_R2A_NH > 2)
#error "OKC_R2A_NH: 1 or 2, with OKC_R2A_PROD"
#endif
#ifndef OKC_R2A_PPRE
#define OKC_R2A_PPRE 0  // R2a PROD: the producer computes the next unit's source address before waiting for the slot
#endif
#if OKC_R2A_PROD && !OKC_WS
#error "OKC_R2A_PROD is for the WS skinny builds"
#endif
#ifndef OKC_R3K_NODRY
#define OKC_R3K_NODRY 0  // R3-K dev: no helper dry iteration
#endif
#ifndef OKC_R3K_STG0
#define OKC_R3K_STG0 0  // R3-K dev probe: idle stager (hangs unless the waits are bounded: micro/r3k/mk_bwait.py)
#endif
#ifndef OKC_R3K_PSW
#define OKC_R3K_PSW 200  // R3-K: stager's sleep between mbarrier tests (ns)
#endif
#ifndef OKC_R3K_PSL
#define OKC_R3K_PSL 64  // R3-K: stager's sleep between lower-half doneA polls (ns)
#endif
#ifndef OKC_R3K_PSH
#define OKC_R3K_PSH 32  // R3-K: stager's sleep between upper-half doneA polls (ns)
#endif
#ifndef OKC_R3K_SSC
#define OKC_R3K_SSC 0  // R3-K: the helper's upper-half epilogue reduces both row blocks' squares together
#endif
#ifndef OKC_R3K_W11
#define OKC_R3K_W11 0  // R3-K dev probe (R3-K off): an idle 11th warp
#endif
#ifndef OKC_R3K_HARDEN
#define OKC_R3K_HARDEN 0  // R3-K dev reference (R3-K off): M3a with the R3-K slot-release hardening (acc[0]-predicated)
#endif
#ifndef OKC_R3K_REL
#define OKC_R3K_REL 0  // R3-K dev: slot release timing (0: after the reduction, predicated on acc[0]; 1 / 2: early, see below)
#endif
#ifndef OKC_R3K_LOCF
#define OKC_R3K_LOCF 1  // R3-K: doneA credit release: 1 red.release.gpu per job (no SC fence, no L1 invalidate); dev 0: fence.sc + atomic
#endif
#ifndef OKC_R3K_ON
#define OKC_R3K_ON 0  // R3-K: K-half skinny phase B (lower halves first; see tracks/r3k/mk_r3k.py)
#endif
#ifndef OKC_R3K_HLO
#define OKC_R3K_HLO 0  // R3-K: the helper (not compute warps 0 / 4) folds the parked lower-half sums (R2a NH 1 only)
#endif
#if OKC_R3K_HLO && OKC_R2A_NH > 1
#error "OKC_R3K_HLO: the helper reads the lower-half sums it parked itself (one helper warp)"
#endif
#ifndef OKC_R3K_XR
#define OKC_R3K_XR 4  // R3-K: rows per staged inter set (a job's tokens: TINY 4, TINY2 8)
#endif
#if OKC_R3K_ON && !(OKC_WS && OKC_TINY && (OKC_R2A_PROD == 3 || OKC_R2A_PROD == 1) && OKC_WSB && OKC_WSBL && OKC_NW == 8)
#error "OKC_R3K_ON: TINY / TINY2 / MID build (WS, PROD 3 or 1, WSB / WSBL, 8 warps)"
#endif
#if OKC_R3K_ON && OKC_R2A_HSM
#error "OKC_R3K_ON replaces the phase-B HSM reads"
#endif
#if OKC_R3K_ON && (OKC_WSBLK & 1)
#error "OKC_R3K_ON: WSBLK must be even (two tail warps per upper-half unit)"
#endif
#ifndef OKC_DACF
#define OKC_DACF 0  // track r3k_dacf: WSB helper's phase-A doneA credit: 1 red.release.gpu per job, 2 fence.acq_rel / 3 fence.release + red.relaxed
#endif
#if OKC_DACF && !(OKC_WS && OKC_WSB && OKC_R2A_NH == 1)
#error "OKC_DACF: WSB skinny builds with one helper warp"
#endif
#ifndef OKC_R3T_F1M
#define OKC_R3T_F1M 0  // R3-T F1M: MID FAST1 with K = OKC_R3T_F1M static topk loads per lane (tracks/r3t/mk_r3t.py)
#endif
#if OKC_R3T_F1M && !(OKC_SPLIT && OKC_TINY && !SKDYN)
#error "OKC_R3T_F1M: MID build (SPLIT FAST1, no dynamic pool)"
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
#ifndef OKC_R2C2_ROFF
#define OKC_R2C2_ROFF 0  // R2c2: a release warp publishes the phase-A whole-unit doneAs groups (WGS MAIN, see r2c2_relwarp)
#endif
#if OKC_R2C2_ROFF && (OKC_T5_HYB || !OKC_WGS)
#error "OKC_R2C2_ROFF: WGS MAIN build only (the hybrid's warp 18 is the T5 helper)"
#endif
constexpr int NTL = NT + (OKC_WGS ? 64 + 32 * (OKC_T5_HYB || OKC_R2C2_ROFF) : OKC_WS ? (OKC_R2A_PROD ? 32 + 32 * OKC_R2A_NH + 32 * (OKC_R3K_ON || OKC_R3K_W11) : 32) : 0);  // (+ T5 helper warp)  // + helper warp (WS) | weights and x producer warps (WGS)  // launched: NT compute threads (+ helper warp | WGS producer warp + epilogue warpgroup)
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
constexpr int KS = 256;         // fat: K per x stage (4 chunks)
constexpr int XP_FT = KS + 8;   // fat x row pitch (bf16)
#if OKC_T4_SC8U
constexpr float TWO62 = 1048576.f;  // T4 SC8U: weights decode to e2m1 x s x 2^-20, so the epilogues' gs x 2^62 is gs x 2^20
#else
constexpr float TWO62 = 4.611686018427388e18f;
#endif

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
#if OKC_R3K_ON && OKC_R3K_W2P
  const unsigned char* wBk;  // R3-K W2P: phase-B units in R3-K order (w[14])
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
#if OKC_R2A_PROD == 3
  uint64_t wsrfB[8];                   // R2a PROD 3: phase-B partials ready (one arrival per compute warp)
#endif
#if OKC_R3K_ON
  uint64_t r3kx[4];                    // R3-K: staged inter half set full (TMA tx): lo(jf), lo(jl), hi(jf), hi(jl)
  uint64_t r3klo;                      // R3-K: the helper stored every lower-half sum of this CTA (WSBL tails read)
  uint64_t r3kc;                       // R3-K: every helper stored the inter rows of its last lower-half A unit
  uint64_t r3kh;                       // R3-K: every helper stored the inter rows of its last phase-A unit
  uint64_t r3kxe[2];                   // R3-K: [0]: the staged x buffer was read by every compute warp (one phase per set)
#endif
  int wsr[4];                          // WS: this CTA's phase A and phase B unit ranges
#endif
#if OKC_WGS
  uint64_t bars[24];  // WGS: 0..3 weights full, 4..7 weights empty, 8..15 x full, 16..23 x empty
  int wglast[4];      // WGS: this warpgroup completed a split unit
#if OKC_R2C2_SLOTB
  int r2slot1;        // R2c2 SLOTB: fixup slot of the phase-B split segment at wgr[2] (x producer, before phase B)
#endif
#if OKC_T3_SMALLB
  unsigned long long t3pbt;  // T3 (SMALLB): this launch's packed phase-B cost table
#endif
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
#if OKC_T5_HYB
  int hE[32], hS[32], hC[32];  // T5 skinny jobs (experts with 1..OKC_T5_SKT tokens): expert, first pair row, tokens
  int nH;                      // T5: skinny jobs
  int hybG;                    // T5: CTAs [0, hybG) run the WGS jobs, [hybG, G) the skinny units
  int hr[8];                   // T5: per phase (x4): units, units in full round-robin rounds, first tail unit, -
  int hj, hgs;                 // T5: this CTA's index among the skinny CTAs, skinny CTAs
#if OKC_R4H_NS
  uint64_t hpf[OKC_R4H_NS], hpe[OKC_R4H_NS];  // (R4-H NS) one partial buffer per skinny weight slot
  uint32_t hdesc[OKC_R4H_NS], hid[OKC_R4H_NS];
#else
  uint64_t hpf[3], hpe[3];     // T5: partial buffer full (16 consumer warps) / free (helper warp)
  uint32_t hdesc[3], hid[3];   // T5 tail: unit per weight slot (producer -> consumers), per partial buffer (-> helper)
#endif
#if OKC_R4H_ST
  unsigned long long r4st[7];  // (R4-H ST 2) start-window stamps (route end, ranges, gather end, entry, join exit, x0, x2)
#endif
#if OKC_R4H_XPF
  int hjr;                     // (R4-H XPF) static phase-B segments of this CTA whose job's doneA is complete (x producer)
  int hjb;                     // (R4-H XPF 3) the consumers have started phase B
#endif
  int hpool0, hpooln;          // T5 tail: first pool unit of the phase-B list, pool units
#endif
#endif
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];     // OKC_SPLIT: FAST1 per-expert entry counts (the preissue's job -> expert map)
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
#if OKC_R3S_MIR
  int jrot[JMAX];   // R3-S MIR: row-block rotation of each job (phase A in bits 0-15, phase B in bits 16-31)
#endif
  int njF, njS;
  int gen;          // the grid barrier's generation at launch start (+1 per launch): picks this launch's ss copy
  float* ssp;       // this launch's ss copy
  int uslot[8];    // unit id per skinny ring slot (-1: none; BFLAG | v: phase-B unit prefetched in phase A)
  int dync[JMAX];  // phase A: pool units this CTA processed, per job (credited to doneA at the end of phase A)
  signed char eid[EMAX];
  short ent[EMAX];   // sorted entries (token*8+slot) by expert
  short pos[EMAX];   // entry -> pair position, -1 if not local
#if OKC_R5B_TBM
  unsigned long long r5pat;  // (R5-b TBM) this launch's packed phase-A cost table
#endif
#if OKC_R5B_ST
  unsigned long long r5st[32];  // (R5-b ST) MAIN stamps, see micro/r5b/stamps.py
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
#if OKC_R3S_MIR
// R3-S MIR: exact floor(a / b) for 0 <= a < 2^24, b > 0 (no integer-divide subroutine on the cold launch path; FAST1 and
// route() must get identical rotations, so no float result is used unrounded)
__device__ __forceinline__ int r3s_fdiv(int a, int b) {
  int q = __float2int_rz(__fdividef((float)a, (float)b));
  if (q * b > a) --q;
  else if ((q + 1) * b <= a) ++q;
  return q;
}
// per split step rotations for nj jobs over G CTAs (A in bits 0-15, B in 16-31): k = round(G / nj) CTAs hold ~one job,
// whose positions advance floor(k RB nj / G) per k CTAs, so job q + 1 is rotated by RB - that
__device__ __forceinline__ uint32_t r3s_step(int nj, int G) {
  nj = max(nj, 1);
  const int k = r3s_fdiv(2 * G + nj, 2 * nj);
  const int rA = (RB_A - r3s_fdiv(k * nj * RB_A, G)) & (RB_A - 1);
  const int rB = (RB_B - r3s_fdiv(k * nj * RB_B, G)) & (RB_B - 1);
  return (uint32_t)rA | ((uint32_t)rB << 16);
}
__device__ __forceinline__ int r3s_rot(uint32_t st, int q) {  // rotations of the q-th job of an expert (q = 0: none)
  return ((q * (int)(st & 0xFFFFu)) & (RB_A - 1)) | (((q * (int)(st >> 16)) & (RB_B - 1)) << 16);
}
// row block of in-job position RB of job J (phase PBX)
#define R3S_RBR(PBX, J, RB) (((RB) + ((PBX) ? (S.jrot[J] >> 16) : (S.jrot[J] & 0xFFFF))) & ((PBX) ? RB_B - 1 : RB_A - 1))
#else
#define R3S_RBR(PBX, J, RB) (RB)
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
#ifndef OKC_R4H_ST
#define OKC_R4H_ST 0  // (R4-H dev) globaltimer stamps of the hybrid's classes into p.dbg[G * 8 + 16 * blockIdx.x + k]
#endif
#if OKC_R4H_ST == 1
#define R4HST(k) do { if (p.dbg) p.dbg[(size_t)gridDim.x * 8 + 16 * blockIdx.x + (k)] = gtimer(); } while (0)
#else
#define R4HST(k) do { } while (0)
#endif
// ST 2: only the two stamps after the main loops (12 / 13) + the class boundary (15), to keep the codegen of the loops;
// the start-window stamps go to shared memory (S.r4st, no global address math there) and are copied out at stamp 13
#if OKC_R4H_ST
#define R4HST2(k) do { if (p.dbg) p.dbg[(size_t)gridDim.x * 8 + 16 * blockIdx.x + (k)] = gtimer(); } while (0)
#define R4HSS(i) do { unsigned long long t_; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t_) : "r"(*reinterpret_cast<volatile const int*>(&S.njS))); S.r4st[(i)] = t_; } while (0)  // (input operand: the read stays after the preceding barrier)
#else
#define R4HST2(k) do { } while (0)
#define R4HSS(i) do { } while (0)
#endif
extern __shared__ __align__(16) unsigned char smem_raw[];
__device__ __forceinline__ float* ss_cur();  // this launch's ss copy (defined after Smem users)
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
#if OKC_R5B_XP
// (R5-b XP) wait for *a >= need: one acquire look, then 8 relaxed polls in flight (rolling), then fence.acq_rel
__device__ __forceinline__ int ld_relaxed_r5b(const int* a) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ void r5b_wait_ge(const int* a, int need) {
  if (ld_acquire(a) >= need) return;
  int v[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) { v[i] = ld_relaxed_r5b(a); __nanosleep(OKC_R5B_XP); }
  for (bool ok = false; !ok;) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (v[i] >= need) { ok = true; break; }
      v[i] = ld_relaxed_r5b(a);
      __nanosleep(OKC_R5B_XP);
    }
  }
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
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

#ifndef OKC_T2_DQ6
#define OKC_T2_DQ6 0  // T2 L-T2: the unit-order copies (wAu / wBu, skinny paths only) use bit layout "L2" (6 ALU + 2 IMAD)
#endif
// the skinny paths' decode (they read the unit-order copies, whose layout prepare() picks with T2_DQ6)
__device__ __forceinline__ void dq4u(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
#if OKC_T2_DQ6
  // layout L2 (micro/design_cuda/layout_verify_L2.py): P0 = q & M, P1 = (q << 3) & M, P2 = rotl(q, 6) & M,
  // P3 = ((rotl(q, 6) & 0x001B001B) * 0x4108) & M; the multiplies run on the FMA pipe (IMAD), the rest on the ALU
  constexpr uint32_t M = 0x81C081C0u;
  const uint32_t r6 = __funnelshift_l(q, q, 6);
  r0 = q & M;
  r1 = (q * 8u) & M;
  r2 = r6 & M;
  r3 = ((r6 & 0x001B001Bu) * 0x4108u) & M;
#else
  dq4(q, r0, r1, r2, r3);
#endif
}


#ifndef OKC_PD_WDQ6
#define OKC_PD_WDQ6 0  // pubdiff: WGS copies (w[12] / w[13]) in T2's L2 bit layout: WGS decode 6 ALU + 2 IMAD (DQ7: 7 + 2)
#endif
#if OKC_PD_WDQ6
__device__ __forceinline__ void dq4l2(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;  // layout L2 (as dq4u under OKC_T2_DQ6)
  const uint32_t r6 = __funnelshift_l(q, q, 6);
  r0 = q & M;
  r1 = (q * 8u) & M;
  r2 = r6 & M;
  r3 = ((r6 & 0x001B001Bu) * 0x4108u) & M;
}
#endif

#ifndef OKC_R3W
#define OKC_R3W 0  // R3-W (tracks/r3w): leaner WGS stage body (per-stage vector bookkeeping, SC6 pair-word rotation)
#endif
#if OKC_R3W
// R3-W: phase-A shared loads from a 32-bit shared address (per-lane offset + uniform slot base: ptxas folds the uniform
// part into LDS [R + UR + imm]); volatile keeps them after the stage's full-barrier wait at the NVVM level
__device__ __forceinline__ uint4 r3w_lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ uint2 r3w_lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}
__device__ __forceinline__ uint32_t r3w_lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a));
  return v;
}
#endif
// OKC_M3B_HARD (merge M3b): every skinny ring-slot release (skinny_ring_ws: PROD 1 both phases, PROD 3 phase B) waits
//   on every load of the slot (a TMA refill must never race a shared load still in flight: tracks/COORDINATION.md
//   14:20 rule): the release comes after the accumulator reduction and lane 0's arrive is predicated on
//   (bits(acc[0]) & p.zero) == lane: acc[0] needs every HMMA of the unit, hence every code and scale LDS (R3-K's fix).
//   2: the base position, lane 0's arrive predicated on the AND of one register of every code / scale load of the unit.
// OKC_M3B_HARDH: the same for the hybrid's skinny consumer (T5_UNIT): 1 as above (after the reduction); 2 right after
//   the loads, lane 0's arrive predicated on one register of each of the unit's 6 shared loads; 3 / 4 / 5: as 2, after
//   chunk 0 / 1 / 2's MMAs (no stall of chunk 0 on the last loads).
#ifndef OKC_M3B_HARD
#define OKC_M3B_HARD 0
#endif
// OKC_M3B_HARDW (merge M3b): the same rule for the WGS weight ring (MAIN and the hybrid's WGS CTAs, wgs_seg): lane 0's
//   slot release is predicated on the stage's last code load ((cwg.x & p.zero) == lane), not issued with it in flight.
#ifndef OKC_M3B_HARDW
#define OKC_M3B_HARDW 0
#endif
#ifndef OKC_M3B_HARDH
#define OKC_M3B_HARDH 0
#endif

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
  if (tid == 0) R5BS(16);
#if OKC_R5B_RT && OKC_WGS
  constexpr int RT_K = (EMAX + NW * 32 - 1) / (NW * 32);  // max 32-entry chunks per warp
  int rte[RT_K], rtq[RT_K];  // (R5-b RT) per chunk: this lane's expert, its rank among the warp's entries of that expert
#if OKC_R5B_RT == 2
  unsigned rtp[RT_K];  // (R5-b RT 2) every chunk's experts and peer masks first (independent), then the running counts
#pragma unroll
  for (int k = 0; k < RT_K; ++k) {
    const int base = i0 + 32 * k, i = base + lane;
    rte[k] = -1; rtp[k] = 0u;
    if (base < i1) { rte[k] = (i < i1) ? (int)S.eid[i] : -1; rtp[k] = __match_any_sync(0xffffffffu, rte[k]); }
  }
#endif
#pragma unroll
  for (int k = 0; k < RT_K; ++k) {
    const int base = i0 + 32 * k;
#if OKC_R5B_RT != 2
    rte[k] = -1;
#endif
    rtq[k] = 0;
    if (base < i1) {  // (warp-uniform)
#if OKC_R5B_RT == 2
      const int e = rte[k];
      const unsigned peers = rtp[k];
#else
      const int i = base + lane;
      const int e = (i < i1) ? (int)S.eid[i] : -1;
      const unsigned peers = __match_any_sync(0xffffffffu, e);
#endif
      const int ld = __ffs(peers) - 1;
      int old = 0;
      if (e >= 0 && lane == ld) { old = S.wc[warp][e]; S.wc[warp][e] = old + __popc(peers); }
      old = __shfl_sync(0xffffffffu, old, ld);
      rte[k] = e;
      rtq[k] = old + __popc(peers & ((1u << lane) - 1u));
      __syncwarp();
    }
  }
#else
  for (int base = i0; base < i1; base += 32) {
    const int i = base + lane;
    const int e = (i < i1) ? (int)S.eid[i] : -1;
    const unsigned peers = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);
  }
#endif
  CTA_SYNC();
  if (tid == 0) R5BS(17);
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
#if OKC_T5_HYB
    const int nsj = (tot > OKC_T5_SKT && tot <= SK_T) ? 1 : 0;  // 1..OKC_T5_SKT tokens: a T5 skinny job instead
#else
    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;
#endif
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
#if OKC_R3S_MIR
    { const uint32_t st = r3s_step(nsTot, gridDim.x); for (int q = 0; q < nsj; ++q) S.jrot[sj + q] = r3s_rot(st, q); }
#endif
#else
    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
#endif
    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
#if OKC_T5_HYB
    {  // T5 skinny jobs, expert order (their pair rows are the expert's entries, as for every job)
      const bool hy = tot > 0 && tot <= OKC_T5_SKT;
      const unsigned hb = __ballot_sync(0xffffffffu, hy);
      if (hy) { const int h = __popc(hb & ((1u << lane) - 1u)); S.hE[h] = lane; S.hS[h] = off; S.hC[h] = tot; }
      if (lane == 0) S.nH = __popc(hb);
    }
#endif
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
  if (tid == 0) R5BS(18);
#if OKC_R5B_JR == 3 && OKC_WGS
  if (warp == 0) asm volatile("bar.arrive 10, 64;\n" ::: "memory");  // (R5-b JR 3) the job table is final: the weights warp scans jrow
#endif
  early_issue(p, S);
#if OKC_R5B_RT && OKC_WGS
#pragma unroll
  for (int k = 0; k < RT_K; ++k) {  // (R5-b RT) S.wc[w][e] is now warp w's first position of expert e
    const int i = i0 + 32 * k + lane;
    if (i < i1) {
      const int e = rte[k];
      if (e >= 0) {
        const int q = S.wc[warp][e] + rtq[k];
        S.ent[q] = (short)i;
        S.pos[i] = (short)q;
      } else {
        S.pos[i] = -1;
      }
    }
  }
#else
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
#endif
#if (OKC_R5B_JR == 1 || OKC_R5B_JR == 2) && OKC_WGS
  if (warp == (OKC_R5B_JR == 2 ? 0 : NW - 1)) {  // (R5-b JR) padded-row base of every job in xA / xB (warp scan; the job table is final)
    const int nj = S.njF + S.njS;
    int carry = 0;
    for (int j0 = 0; j0 < nj; j0 += 32) {
      const int j = j0 + lane;
      const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
      int incl = v;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += t; }
      if (j < nj) S.jrow[j] = carry + incl - v;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (lane == 0) S.jrow[nj] = carry;
  }
#endif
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
constexpr int UNIT_CODES = 32768, UNIT_SC = T4_SC6U ? 3072 : 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;  // (T4 SC6)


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
#if OKC_T4_SC8U
// T4 SC8U: a scale word holds the codes [s_g(G0), s_g(G1), s_g8(G0), s_g8(G1)] of two 16-K groups G0, G1 (rows g and
// g + 8); code = ((E + 9) << 3) | mmm for the scale 1.mmm x 2^E, E in [-9, 8] (every e4m3 value incl. subnormals;
// prepare folds zero and negative scales into the E2M1 codes). Code << 4 fills the bf16 exponent / mantissa fields and
// | 0x7000 rebiases: bf16x2 (s_g x 2^106, s_g8 x 2^106), whose halves the HMUL2s broadcast (.H0_H0 rows g, .H1_H1 g + 8)
// kor = 0x70007000 is opaque (+ p.zero, a uniform register): with both LOP3 constants immediate ptxas emits two LOP3s
// (measured: d1 -0.15%, v1 -0.17% vs this). G0 = IMAD.SHL + LOP3, G1 = SHF + LOP3: 1.5 ALU per pair vs PRMT's 2
#define SC8U_G0(w, k16, kor) ((((w) * (k16)) & 0x0FF00FF0u) | (kor))
#if OKC_T4_G1HI
#define SC8U_G1(w, k28, kor) ((__umulhi((w), (k28)) & 0x0FF00FF0u) | (kor))
#else
#define SC8U_G1(w, k28, kor) ((((w) >> 4) & 0x0FF00FF0u) | (kor))
#endif
#endif
#if OKC_T4_SC6
// T4 SC6: codes ((E - E0) << 3) | mmm, E0 = the expert's smallest scale exponent (prepare folds 2^(E0 + 9) into its
// gs); code << 4 at bits 4..9 / 20..25 | 0x70007000 gives exponent field 224 + E - E0, so the products equal SC8U's.
// TINY, per lane: W0 = chunks 0 (bits 4..9 | 20..25), 1 (10..15 | 26..31) + chunk 3's low nibbles (0..3 | 16..19);
// W1 = chunks 4, 5 + chunk 7's low nibbles; W2 = chunks 2, 6 + the top 2 bits of chunks 3 (0..1 | 16..17) and 7
// (2..3 | 18..19). Aligned pair: 1 LOP3; shifted pair: SHF + LOP3; split pair: 2 IMAD.SHL + 2 LOP3 (17 ops per 8
// chunks; SC8U 16). Half h (chunks 4h .. 4h+3) passes W = W0 / W1, W2a = W2 >> 6h, W2s = W2 >> 2h, so a T2 NW16
// warp (one half: LDS.32 of its W at lane * 8 + 4h, LDS.32 of W2) decodes with the same function.
__device__ __forceinline__ uint32_t sc6_tiny(uint32_t W, uint32_t W2a, uint32_t W2s, int cl, uint32_t k16, uint32_t k256,
                                             uint32_t kor) {
  constexpr uint32_t M = 0x03F003F0u, LO = 0x00F000F0u;
  if (cl == 0) return (W & M) | kor;
  if (cl == 1) return ((W >> 6) & M) | kor;
  if (cl == 2) return (W2a & M) | kor;
  return ((((W * k16) & LO) | ((W2s * k256) & ~LO)) & M) | kor;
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
#if OKC_R4H_XPF
__device__ __forceinline__ int ld_acquire_cta_s(const int* a) {
  int v;
  asm volatile("ld.acquire.cta.shared::cta.b32 %0, [%1];\n" : "=r"(v) : "r"(smem_u32(a)) : "memory");
  return v;
}
__device__ __forceinline__ void st_release_cta_s(int* a, int v) {
  asm volatile("st.release.cta.shared::cta.b32 [%0], %1;\n" ::"r"(smem_u32(a)), "r"(v) : "memory");
}
#endif

template <bool PB>
__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;
  const size_t blk = (size_t)S.jE[j] * rbs + R3S_RBR(PB, j, rb);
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
          dq4u(ww[st], r0, r1, r2, r3);
          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4u(ww[st], r0, r1, r2, r3);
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
          dq4u(ww[st], r0, r1, r2, r3);
          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);
        }
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);
        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);
        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          uint32_t r0, r1, r2, r3;
          dq4u(ww[st], r0, r1, r2, r3);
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
    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];
#if OKC_NW == 8  // (T4: the WGS MAIN build without PRMTSC compiles this branch; NW=16 has no second row block)
    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;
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
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);
#if OKC_R3K_ON
// R3-K phase A: CTA position range [a0, a1), job-major (RB_A positions per job); in-job position p -> row block
// p / 2 (p even: lower half, inter columns [0, 2048)) or RB_A / 2 + p / 2 (p odd: upper half). Even positions first
// (ascending), then odd positions (descending: a range over two jobs switches jobs twice, not three times).
__device__ __forceinline__ int r3k_nlo(int a0, int a1) { return ((a1 + 1) >> 1) - ((a0 + 1) >> 1); }
__device__ __forceinline__ int r3k_apos(int a0, int a1, int i) {
  const int nlo = r3k_nlo(a0, a1);
#if OKC_R3K_AID  // dev probe (wrong results): M3a's contiguous phase-A order
  (void)nlo; return a0 + i;
#endif
#if OKC_R3K_HIASC  // dev: upper halves ascending too
  return i < nlo ? 2 * (((a0 + 1) >> 1) + i) : 2 * ((a0 >> 1) + (i - nlo)) + 1;
#else
  return i < nlo ? 2 * (((a0 + 1) >> 1) + i) : 2 * ((a1 >> 1) - 1 - (i - nlo)) + 1;
#endif
}
__device__ __forceinline__ int r3k_arb(int pos) {
  const int pp = pos & (RB_A - 1);
  return (pp & 1) ? (RB_A / 2) + (pp >> 1) : (pp >> 1);
}
// R3-K phase B: pairs of W2 row blocks (2 pp, 2 pp + 1), R3K_PPJ per job; the CTA's pairs [b0 / 2, b1 / 2) (S.wsr[2..3]
// hold 2 x the pair bounds); unit i < nP = lower half of pair b0 / 2 + i, else upper half of pair b0 / 2 + i - nP.
constexpr int R3K_PPJ = RB_B / 2;
#if OKC_R3S_MIR  // R3-S MIR under R3-K: the job's rotations, made even (A: in-job positions, B: row blocks)
#define R3K_ROTA(J) ((int)(S.jrot[J] & 0xFFFEu))
#define R3K_RBB(J, RB) (((RB) + (int)((S.jrot[J] >> 16) & 0xFFFEu)) & (RB_B - 1))
#define R3K_FROT(I) (frot[I] & 0xFFFE)
#else
#define R3K_ROTA(J) 0
#define R3K_RBB(J, RB) (RB)
#define R3K_FROT(I) 0
#endif
#if OKC_R3K_ON && OKC_DACF
#error "OKC_R3K_ON replaces the helper's phase-A credit (OKC_DACF)"
#endif
#if OKC_R3K_ON && OKC_R3K_W2P && OKC_R3S_MIR
#error "OKC_R3K_W2P has no R3-S MIR rotation"
#endif
constexpr int R3K_XP = 2048 + 8;               // staged inter row pitch (bf16; +16 B: conflict-free LDS.128)
constexpr int R3K_XR = OKC_R3K_XR;             // rows per staged set (a job has <= M tokens; host-checked)
constexpr int R3K_XSET = R3K_XR * R3K_XP * 2;  // bytes per staged buffer
// the sets lo(jf), [lo(jl)], hi(jf), [hi(jl)] (s = 0..3) are staged one after another into one buffer, each once every
// compute warp read the previous one (r3kxe[0]: one phase per consumed set; the k-th staged set waits phase k - 1)
__device__ __forceinline__ unsigned char* r3k_xs(unsigned char* ring, int s) { (void)s; return ring + OKC_NS * UNIT_BYTES; }
__device__ __forceinline__ void r3k_bulk(unsigned char* dst, const void* src, int n, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(n), "r"(smem_u32(bar)) L2H_ARG : "memory");
}
// one phase-B unit: half h of row blocks s0 (warps 0-3) and s0 + UNIT_BYTES (warps 4-7) of the unit-order copy
__device__ __forceinline__ void r3k_copyB(const unsigned char* s0, int h, unsigned char* slot, uint64_t* bar) {
  constexpr int HC = UNIT_CODES / 2, HS = UNIT_SC / 2;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
#if OKC_R3K_W2P  // s0 = the pair's first unit in w[14]; half h follows it
  r3k_bulk(slot, s0 + h * UNIT_BYTES, UNIT_BYTES, bar); return;
#endif
#if OKC_R3K_P1C  // dev probe (wrong results): one 35 KB copy per phase-B unit (issue-cost probe)
  r3k_bulk(slot, s0, UNIT_BYTES, bar); return;
#endif
  r3k_bulk(slot, s0 + h * HC, HC, bar);
  r3k_bulk(slot + HC, s0 + UNIT_BYTES + h * HC, HC, bar);
  r3k_bulk(slot + UNIT_CODES, s0 + UNIT_CODES + h * HS, HS, bar);
  r3k_bulk(slot + UNIT_CODES + HS, s0 + UNIT_BYTES + UNIT_CODES + h * HS, HS, bar);
}
__device__ __forceinline__ const unsigned char* r3k_srcB(const Params& p, const Smem& S, int pr) {
  const int j = S.njF + pr / R3K_PPJ, pp = pr - (pr / R3K_PPJ) * R3K_PPJ;
#if OKC_R3K_W2P
  return p.wBk + ((size_t)S.jE[j] * RB_B + 2 * pp) * (size_t)UNIT_BYTES;  // (pair pp's two half units)
#endif
  return p.wBu + ((size_t)S.jE[j] * RB_B + R3K_RBB(j, 2 * pp)) * (size_t)UNIT_BYTES;
}
__device__ __forceinline__ void r3k_issueA(const Params& p, const Smem& S, int pos, unsigned char* slot, uint64_t* bar) {
  const int j_ = S.njF + (pos >> RB_A_LOG);
  const size_t blk = (size_t)S.jE[j_] * RB_A + r3k_arb(pos + R3K_ROTA(j_));
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  r3k_bulk(slot, p.wAu + blk * (size_t)UNIT_BYTES, UNIT_BYTES, bar);
}
#endif
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {
#if OKC_T4_SC8U
  const uint32_t t4kor = 0x70007000u + (OKC_T4_KIMM ? 0u : p.zero), t4k28 = 0x10000000u + p.zero;  // see SC8U_G0
#endif
#if T4_SC6U
  const uint32_t t4k256 = 256u + p.zero;  // opaque: the split pair's shift stays an IMAD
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
  float lgs = 0.f;                             // the last phase-B unit's epilogue constants (warp 0)
  uint32_t lnw0 = 0u, lnw1 = 0u;                // (norm weights as raw bf16 bits)
#if OKC_R3K_ON
  (void)rbs;
  const int r3nP = nU >> 1, r3jf = njF + (v0 >> 1) / R3K_PPJ;
#endif
  for (int i = 0; i < nU; ++i) {
#if OKC_R3K_ON
    int j, r3h = 0, r3pr = 0;
    if (PB) {
      r3h = i >= r3nP ? 1 : 0;
      r3pr = (v0 >> 1) + i - r3h * r3nP;
      j = njF + r3pr / R3K_PPJ;
      if (warp < OKC_WSBLK && (warp >> 1) < r3nP && i == nU - 1 - (warp >> 1)) {  // tail: row block (warp & 1)
        const int rbl = R3K_RBB(j, 2 * (r3pr - (r3pr / R3K_PPJ) * R3K_PPJ)) + (warp & 1), n0l = rbl * 16 + (lane >> 2);
        lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
        lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
      }
      const int r3s = 2 * r3h + (j - r3jf);  // staged set: lo(jf), lo(jl), hi(jf), hi(jl)
      if (r3s != curj) {
        curj = r3s;
        mbar_wait(S.r3kx + r3s, 0u);
        const int g = lane >> 2, t = lane & 3;
        if (g < S.jC[j]) {
          const uint4* src = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(r3k_xs(ring, r3s)) +
                                                            g * R3K_XP + (warp & 3) * 512 + 16 * t);
#pragma unroll
          for (int c = 0; c < NCH; ++c) { x0[2 * c] = src[c * 8]; x0[2 * c + 1] = src[c * 8 + 1]; }
        } else {
#pragma unroll
          for (int c = 0; c < 2 * NCH; ++c) x0[c] = make_uint4(0, 0, 0, 0);
        }
        {  // the buffer is free for the next set once every lane's loads landed (the arrive depends on all of them)
          uint32_t dep = 0u;
#pragma unroll
          for (int c = 0; c < 2 * NCH; ++c) dep |= x0[c].x | x0[c].w;
          dep = __reduce_or_sync(0xffffffffu, dep & p.zero);
          if (lane == (int)dep) mbar_arrive1(S.r3kxe);
        }
      }
    } else {
      j = njF + (r3k_apos(v0, v1, i) >> RB_A_LOG);
      if (j != curj) {
        if (curj < 0 || p.M > 1) load_x_regs<false>(p, S, j, lane, warp, x0);  // M = 1: every job is token 0
        curj = j;
      }
    }
    // an upper-half unit: warps 0 / 4 (first in each row block's reduction order) fold the parked lower-half sums of
    // their row block into their partial (lo + p == the helper's old first step lo + p): loaded here, used after the MMAs
    float4 r3lo4 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (PB && r3h && (warp & 3) == 0 && !OKC_R3K_HLO) {
      if (i == r3nP) mbar_wait(&S.r3klo, 0u);  // every lower-half sum of this CTA is parked
      const int cnt_ = S.jC[j], st_ = S.jS[j], t2 = 2 * (lane & 3);
      const int n0_ = (R3K_RBB(j, 2 * (r3pr - (r3pr / R3K_PPJ) * R3K_PPJ)) + (warp >> 2)) * 16 + (lane >> 2);
      if (t2 < cnt_) { r3lo4.x = p.ybuf[(size_t)(st_ + t2) * HD + n0_]; r3lo4.z = p.ybuf[(size_t)(st_ + t2) * HD + n0_ + 8]; }
      if (t2 + 1 < cnt_) { r3lo4.y = p.ybuf[(size_t)(st_ + t2 + 1) * HD + n0_]; r3lo4.w = p.ybuf[(size_t)(st_ + t2 + 1) * HD + n0_ + 8]; }
    }
#else
    const int v = v0 + i;
    const int j = njF + v / rbs;
    if (PB && warp < OKC_WSBLK && i == nU - 1 - warp) {
      const int rbl = R3S_RBR(true, j, v - (v / RB_B) * RB_B), n0l = rbl * 16 + (lane >> 2);
      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);
      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);
    }
    if (j != curj) {
      curj = j;
      if (PB) {
        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }
        __syncwarp();
      }
      load_x_regs<PB>(p, S, j, lane, warp, x0);
    }
#endif
    const int q = seq0 + i;
    const int sl = q % OKC_NS;
    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));
    const unsigned char* slot = ring + sl * UNIT_BYTES;
#if T4_SC6U
#if OKC_NW == 16 && OKC_WS
#error "T4 SC6T unit scales are laid out for 8 warps (an NW16 warp needs sc6_tiny's half variant)"
#endif
    // T4 SC6: per warp [lane][W0, W1] then [lane][W2] (384 B)
    const uint2 t4w01 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + warp * 384 + lane * 8);
    const uint32_t t4w2 = *reinterpret_cast<const uint32_t*>(slot + UNIT_CODES + warp * 384 + 256 + lane * 4);
    uint32_t t4sp[NCH];  // every chunk's pair decoded up front (off the per-chunk HMUL2 -> HMMA chains)
#pragma unroll
    for (int c = 0; c < NCH; ++c)
      t4sp[c] = sc6_tiny(c < 4 ? t4w01.x : t4w01.y, c < 4 ? t4w2 : t4w2 >> 6, c < 4 ? t4w2 : t4w2 >> 2, c & 3, k16, t4k256, t4kor);
#elif OKC_NW == 16
    // T2 NW16: a warp covers half of an 8-warp 512-K slice (chunks (warp & 1) * 4 .. + 3): its scale bytes are 8 of
    // that slice lane's 16 ([c][h] order), at byte (warp & 1) * 8
    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);
    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);
#else
    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
#endif
#if (OKC_R2A_PROD == 1 || OKC_R2A_PROD == 3) && OKC_M3B_HARD == 2  // AND of one register of every slot load (scales here)
#if T4_SC6U
    uint32_t m3bh = t4w01.x & t4w2;
#elif OKC_NW == 16
    uint32_t m3bh = sc2.x;
#else
    uint32_t m3bh = sc.x;
#endif
#endif
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#if OKC_R2A_PROD == 2
    uint4 r2w[NCH];
#pragma unroll
    for (int c = 0; c < NCH; ++c) r2w[c] = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
    __syncwarp();
    if (lane == 0) mbar_arrive1(S.wse + sl);  // every code and scale of this unit is in registers: slot free
#endif
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
#if OKC_R2A_PROD == 2
      const uint4 w = r2w[c];
#else
      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);
#endif
#if (OKC_R2A_PROD == 1 || OKC_R2A_PROD == 3) && OKC_M3B_HARD == 2
      m3bh &= w.x;  // (merge M3b HARD 2) chunk c's code load
#endif
#if T4_SC6U
      const uint32_t sgp = t4sp[c];
#elif OKC_T4_SC8U
      // per lane: one scale word per chunk pair (also with T2's NW16, whose warps read 2 of the 4 words)
      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
#if OKC_T4_ROT  // word bits: s_g8(G1) >> 4 | s_g(G0) << 4 | s_g(G1) << 12 | s_g8(G0) << 20 | s_g8(G1) << 28
      const uint32_t sgp = ((c & 1) ? __funnelshift_r(swd, swd, 8) : swd) & 0x0FF00FF0u | t4kor;
#else
      const uint32_t sgp = (c & 1) ? SC8U_G1(swd, t4k28, t4kor) : SC8U_G0(swd, k16, t4kor);
#endif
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
        dq4u(ww[st], r0, r1, r2, r3);
#if OKC_T4_SC8U
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2l(r0, sgp), bmul2h(r1, sgp), bmul2l(r2, sgp), bmul2h(r3, sgp), b[2 * st], b[2 * st + 1]);
#else
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
#endif
      }
    }
#if (OKC_R2A_PROD == 1 || OKC_R2A_PROD == 3) && OKC_M3B_HARD == 2 && !OKC_R3K_ON
    if (OKC_R2A_PROD == 1 || PB) {  // (merge M3b HARD 2) the arrive's predicate is the AND of every slot load of the unit
      __syncwarp();
      if (lane == (int)(m3bh & p.zero)) mbar_arrive1(S.wse + sl);
    }
#elif (OKC_R2A_PROD == 1 || OKC_R2A_PROD == 3) && !OKC_R3K_ON
#if !OKC_M3B_HARD
    if (OKC_R2A_PROD == 1 || PB) {
      __syncwarp();
      if (lane == 0) mbar_arrive1(S.wse + sl);  // this warp's reads of the slot are done: the producer may refill it
    }
#endif
#endif
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
#if OKC_R3K_ON
    if (PB) { acc[0] += r3lo4.x; acc[1] += r3lo4.y; acc[2] += r3lo4.z; acc[3] += r3lo4.w; }
#endif
#if (OKC_R2A_PROD == 1 || OKC_R2A_PROD == 3) && OKC_M3B_HARD == 1 && !OKC_R3K_ON
    if (OKC_R2A_PROD == 1 || PB) {  // (merge M3b HARD) the slot is free once every LDS of it has landed: the arrive's
      __syncwarp();                 // predicate needs acc[0], i.e. every HMMA of the unit
      if (lane == (int)(__float_as_uint(acc[0]) & p.zero)) mbar_arrive1(S.wse + sl);
    }
#endif
#if OKC_R3K_ON
    // R3-K (M3b HARD 1's placement): release once every LDS of the slot has landed (the predicate needs acc[0], i.e.
    // every HMMA of the unit); phase B, PROD 1's phase A, and the last NS phase-A units (refilled with phase-B units)
    if (OKC_R2A_PROD == 1 || PB || i >= nU - OKC_NS) {
      __syncwarp();
      if (lane == (int)(__float_as_uint(acc[0]) & p.zero)) mbar_arrive1(S.wse + sl);
    }
#endif
    // WSB: the compute warps keep the base loop's CTA barrier per unit (slot consumed + partials visible), thread 0
    // refills the slot and hands the partial buffer to the helper warp, which runs every epilogue off this loop
    const int bb = q % NRB;
    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer's previous unit
    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#if OKC_R2A_PROD
    if (R2A_PM(PB)) {
      __syncwarp();
#if OKC_R2A_PROD == 3
      if (lane == 0) mbar_arrive1(S.wsrfB + bb);  // partials of this warp ready (phase B, producer mode)
#else
      if (lane == 0) mbar_arrive1(S.wsrf + bb);  // partials of this warp ready (WSBL units: for warps 0..K-1)
#endif
    } else
#endif
    {
    CTA_SYNC();
    if (tid == 0) {
      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);
      if (q + OKC_NS < (OKC_R3K_ON ? nA : N)) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);  // (R3-K: B units are the producer's)
      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);   // WSBL: the last units stay with warps 0..K-1
    }
    }
  }
#if OKC_R3K_ON
  if (PB && warp < OKC_WSBLK && (warp >> 1) < r3nP) {  // the last upper-half units: row block (warp & 1) here
    const int ul = nU - 1 - (warp >> 1), hr = warp & 1;
    const int q = seq0 + ul, bb = q % NRB;
    const int k = ul - r3nP, pr = (v0 >> 1) + k;
    const int j = njF + pr / R3K_PPJ, rb = R3K_RBB(j, 2 * (pr - (pr / R3K_PPJ) * R3K_PPJ)) + hr;
    const int gg = lane >> 2, tt = lane & 3;
#if OKC_R2A_PROD == 3
    mbar_wait(S.wsrfB + bb, (uint32_t)((ul / NRB) & 1));  // every warp's partials of this unit
#else
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
#endif
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);  // (warps 0 / 4 of the unit folded the lower-half sums in)
#if OKC_R3K_HLO
    mbar_wait(&S.r3klo, 0u);  // (HLO) the helper parked every lower-half sum (in the ybuf rows this epilogue overwrites)
    {
      const int cnt_ = S.jC[j], st_ = S.jS[j], n0_ = rb * 16 + gg;
      if (2 * tt < cnt_) { sm.x = p.ybuf[(size_t)(st_ + 2 * tt) * HD + n0_]; sm.z = p.ybuf[(size_t)(st_ + 2 * tt) * HD + n0_ + 8]; }
      if (2 * tt + 1 < cnt_) { sm.y = p.ybuf[(size_t)(st_ + 2 * tt + 1) * HD + n0_]; sm.w = p.ybuf[(size_t)(st_ + 2 * tt + 1) * HD + n0_ + 8]; }
    }
#endif
#pragma unroll
    for (int w = 0; w < NW / 2; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][hr * (NW / 2) + w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
#else
  if (PB && warp < OKC_WSBLK && warp < nU) {  // the CTA's last units: epilogues here, not behind the helper's queue
    const int ul = nU - 1 - warp;
    const int q = seq0 + ul, bb = q % NRB;
    const int v = v0 + ul, j = njF + v / RB_B, rb = R3S_RBR(true, j, v - (v / RB_B) * RB_B);
    const int gg = lane >> 2, tt = lane & 3;
#if OKC_R2A_PROD == 3
    mbar_wait(S.wsrfB + bb, (uint32_t)((ul / NRB) & 1));  // (phase-B index q - nA = ul) every warp's partials of this unit
#elif OKC_R2A_PROD
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));  // every warp's partials of this unit are in S.red[bb]
#endif
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
#endif
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    const int n0 = rb * 16 + gg;
    const float gsc = lgs * TWO62;
    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);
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
  seq = seq0 + nU;
}

__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {
  const int sl = q % OKC_NS;
#if OKC_R3K_ON
  if (q < nA) {
    r3k_issueA(p, S, r3k_apos(a0, a0 + nA, q), ring + sl * UNIT_BYTES, S.bars + sl);
  } else {
    const int i = q - nA, nP = (S.wsr[3] - b0) >> 1, h = i >= nP ? 1 : 0;
    r3k_copyB(r3k_srcB(p, S, (b0 >> 1) + i - h * nP), h, ring + sl * UNIT_BYTES, S.bars + sl);
  }
#else
  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);
  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);
#endif
}
#if OKC_R3K_ON
// R3-K: mbarrier wait that sleeps between non-blocking tests (the stager waits for whole phases: a try_wait spin would
// take issue slots from the two compute warps on its SMSP)
__device__ __forceinline__ void r3k_swait(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
    if (ok) break;
    __nanosleep(OKC_R3K_PSW);
  } while (true);
}
// R3-K: one relaxed probe: are job j's lower halves complete?
__device__ __forceinline__ bool r3k_lo_ready(const Params& p, int j) {
  int v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p.doneA + j) : "memory");
  return (v & 0xFFFF) >= RB_A / 2;
}
// R3-K: stage inter half h of job j (rows st .. st + cnt, 4 KB each) into set s once the job's half is complete
__device__ __forceinline__ void r3k_stage(const Params& p, const Smem& S, unsigned char* ring, int j, int h, int s, int k) {
  const int* d = p.doneA + j;
  if (k > 0) r3k_swait(const_cast<uint64_t*>(S.r3kxe), (uint32_t)((k - 1) & 1));  // every compute warp read set k - 1
  if (h) {
    while (ld_acquire(d) < ((RB_A / 2) << 16)) __nanosleep(OKC_R3K_PSH);
  } else {
    int v;
    do { asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(d) : "memory"); if ((v & 0xFFFF) >= RB_A / 2) break; __nanosleep(OKC_R3K_PSL); } while (true);
    (void)ld_acquire(d);
  }
  asm volatile("fence.proxy.async.global;\n" ::: "memory");
  const int cnt = S.jC[j], st = S.jS[j];
  uint64_t* bar = const_cast<uint64_t*>(S.r3kx + s);
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(cnt * 4096) : "memory");
  for (int r = 0; r < cnt; ++r)
    r3k_bulk(r3k_xs(ring, s) + r * R3K_XP * 2, p.inter + (size_t)(st + r) * ID + h * 2048, 4096, bar);
}
#endif

__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {
  const int lane = TIDX & 31;
  WS_JOIN();  // routing tables and this CTA's ranges are ready
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0);
  const int njF = S.njF;
#if !OKC_R2A_PROD
  if (lane == 0)
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
#endif
#if OKC_R2A_HSM
  // phase B's epilogue constants into smem, asynchronously (waited for at this CTA's first phase-B unit)
  if (p.nloc > 32 || (p.nloc & 3)) __trap();
  for (int i = lane; i < HD / 8; i += 32) cp_async16(R2A_HNW(ring) + i * 8, p.normw + i * 8, true);
  if (lane * 4 < p.nloc) cp_async16(R2A_HGS(ring, 1) + lane * 4, p.gsB + lane * 4, true);
  cp_commit();
#endif
  const int gg = lane >> 2, tt = lane & 3;
#if OKC_R3K_ON
  const int r3nP = (b1 - b0) >> 1, r3nlo = r3k_nlo(a0, a1);
  const int Nh = N - min(OKC_WSBLK / 2, r3nP);
  {
    const int hx_ = OKC_R2A_NH > 1 && TIDX >= NT + 64 ? 1 : 0;  // (this helper: units q = hx_ mod NH)
    if (lane == 0) {
      if (r3nlo <= hx_) mbar_arrive1(&S.r3kc);  // no lower-half phase-A unit of this helper
      if (nA <= hx_) mbar_arrive1(&S.r3kh);     // no phase-A unit of this helper
      if (r3nP > 0 && !(r3nP >= OKC_R2A_NH || (nA % OKC_R2A_NH) == hx_)) mbar_arrive1(&S.r3klo);  // no lower-half B unit
    }
  }
#else
  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;
#endif
#if OKC_R2A_NH > 1
  // R2a NH: helper hx takes units q = hx (mod NH); NRB % NH == 0, so every phase of a partial buffer's barriers has the
  // same helper (it waits them in order: no parity aliasing)
  static_assert(NRB % OKC_R2A_NH == 0, "OKC_R2A_NH must divide the partial-buffer count");
  const int hx = TIDX >= NT + 64 ? 1 : 0;
#if OKC_R3K_ON
  for (int it = nA > hx && !OKC_R3K_NODRY ? (int)p.zero - 1 : 0; ; ++it) {
    const bool dry = it < 0;
    const int q = dry ? hx : hx + it * OKC_R2A_NH;
    if (!dry && q >= Nh) break;
#else
  for (int q = hx; q < Nh; q += OKC_R2A_NH) {
#endif
#else
#if OKC_R3K_ON
  // one dry iteration first (it = -1: unit 0's path with waits, stores and credits off; p.zero keeps it unpeeled)
  for (int it = nA > 0 && !OKC_R3K_NODRY ? (int)p.zero - 1 : 0; it < Nh; ++it) {
    const bool dry = it < 0;
    const int q = dry ? 0 : it;
#else
  for (int q = 0; q < Nh; ++q) {
#endif
#endif
    if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {  // unit q + NS goes into unit q's slot once every compute warp released it
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));
      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);
    }
    const bool PB = q >= nA;
#if OKC_R3K_ON
    int j, rb, r3k = 0, r3h = 0;
    if (PB) {
      const int i = q - nA;
      r3h = i >= r3nP ? 1 : 0;
      r3k = i - r3h * r3nP;
      const int pr = (b0 >> 1) + r3k;
      j = njF + pr / R3K_PPJ; rb = R3K_RBB(j, 2 * (pr - (pr / R3K_PPJ) * R3K_PPJ));
    } else {
      const int pos = r3k_apos(a0, a1, q);
      j = njF + (pos >> RB_A_LOG); rb = r3k_arb(pos + R3K_ROTA(j));
    }
#else
    const int v = PB ? b0 + (q - nA) : a0 + q;
    const int rbs = PB ? RB_B : RB_A;
    const int j = njF + v / rbs, rb = R3S_RBR(PB, j, v - (v / rbs) * rbs);
#endif
    const int bb = q % NRB;
#if OKC_R3K_ON && OKC_R3K_HLO
    float4 r3l0 = make_float4(0.f, 0.f, 0.f, 0.f), r3l1 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (PB && r3h && !dry) {  // (HLO) this pair's lower-half sums (this helper parked them: same lanes), before the wait
      const int cnt_ = S.jC[j], st_ = S.jS[j], n0_ = rb * 16 + gg;
      if (2 * tt < cnt_) {
        const float* yr = p.ybuf + (size_t)(st_ + 2 * tt) * HD + n0_;
        r3l0.x = yr[0]; r3l0.z = yr[8]; r3l1.x = yr[16]; r3l1.z = yr[24];
      }
      if (2 * tt + 1 < cnt_) {
        const float* yr = p.ybuf + (size_t)(st_ + 2 * tt + 1) * HD + n0_;
        r3l0.y = yr[0]; r3l0.w = yr[8]; r3l1.y = yr[16]; r3l1.w = yr[24];
      }
    }
#endif
#if OKC_R3K_ON
#if OKC_R2A_PROD == 3
    if (PB) mbar_wait(S.wsrfB + bb, (uint32_t)(((q - nA) / NRB) & 1));
    else
#endif
    if (!dry) mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
#elif OKC_R2A_PROD == 3
    if (PB) mbar_wait(S.wsrfB + bb, (uint32_t)(((q - nA) / NRB) & 1));
    else mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
#else
    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
#endif
    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#if OKC_R3K_ON
    float4 sm1 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (PB) {  // row blocks rb (warps 0-3) and rb + 1 (warps 4-7) (an upper half's warps 0 / 4 carry its lower-half sums)
#if OKC_R3K_HLO
      sm = r3l0; sm1 = r3l1;  // (HLO) an upper half starts from its lower-half sums (zero for a lower half)
#endif
#pragma unroll
      for (int w = 0; w < NW / 2; ++w) {
        const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
        sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
      }
#pragma unroll
      for (int w = NW / 2; w < NW; ++w) {
        const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
        sm1.x += t.x; sm1.y += t.y; sm1.z += t.z; sm1.w += t.w;
      }
    } else
#endif
    {
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
    }
    }
    __syncwarp();
#if OKC_R3S_HWS && OKC_R3K_ON
    // (R3-S HWS) the arrive waits on every partial load: lane 0's sums (both row blocks) feed its predicate
    if (!dry && lane == ((__float_as_uint(sm.x) ^ __float_as_uint(sm.y) ^ __float_as_uint(sm.z) ^ __float_as_uint(sm.w) ^
                          __float_as_uint(sm1.x) ^ __float_as_uint(sm1.y) ^ __float_as_uint(sm1.z) ^ __float_as_uint(sm1.w)) & p.zero))
      mbar_arrive1(S.wsre + bb);  // buffer free again
#elif OKC_R3S_HWS
    // (R3-S HWS) the arrive waits on every partial load: lane 0's sums feed its predicate
    if (lane == ((__float_as_uint(sm.x) ^ __float_as_uint(sm.y) ^ __float_as_uint(sm.z) ^ __float_as_uint(sm.w)) & p.zero))
      mbar_arrive1(S.wsre + bb);  // buffer free again
#elif OKC_R3K_ON
    if (lane == 0 && !dry) mbar_arrive1(S.wsre + bb);  // buffer free again
#else
    if (lane == 0) mbar_arrive1(S.wsre + bb);  // buffer free again
#endif
    // sm: (row gg, token 2tt), (row gg, token 2tt+1), (row gg+8, token 2tt), (row gg+8, token 2tt+1)
    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];
    if (!PB) {
      const float gsc = p.gsA[ce] * TWO62;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
#if OKC_R3K_ON
        if (tk < cnt && !dry) {
#else
        if (tk < cnt) {
#endif
          const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;
          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      }
#if OKC_R2A_NH > 1 && !OKC_R3K_ON
      if (q + OKC_R2A_NH >= nA) {  // this helper's last phase-A unit: credit the units it ran (q = hx mod NH) per job
        __threadfence();
        __syncwarp();
        if (lane == 0) {
          auto upto = [&](int x) { return x > hx ? (x - hx + OKC_R2A_NH - 1) / OKC_R2A_NH : 0; };  // #{q < x, q = hx mod NH}
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
            const int c = upto(b - a0) - upto(a - a0);
            if (c > 0) atomicAdd(p.doneA + jj, c);
          }
        }
      }
#elif OKC_DACF
      if (q == nA - 1) {  // this CTA's phase A is done: credit its units to the jobs' counters
        // DACF: no fence.sc. The lanes' inter stores -> bar.warp.sync -> lane 0's gpu-scope release on doneA (release
        // cumulativity); the phase-B reader's ld.acquire.gpu on doneA + __syncwarp is unchanged.
        __syncwarp();
        if (lane == 0) {
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
#if OKC_DACF == 2
          asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#elif OKC_DACF == 3
          asm volatile("fence.release.gpu;\n" ::: "memory");  // MEMBAR.ALL.GPU, no CCTL.IVALL (PTX ISA >= 8.6, sm_90)
#endif
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
#if OKC_DACF >= 2
            asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneA + jj), "r"(b - a) : "memory");
#else
            asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneA + jj), "r"(b - a) : "memory");
#endif
          }
        }
      }
#elif OKC_R3K_ON
      // lower halves: the producer warp fences and credits them (the helper only signals, so the fence under the
      // phase-A stream stays off its epilogue queue); upper halves here after the last unit (+65536 each)
      if (!dry && q < r3nlo && q + OKC_R2A_NH >= r3nlo) { __syncwarp(); if (lane == 0) mbar_arrive1(&S.r3kc); }
      if (!dry && q + OKC_R2A_NH >= nA) { __syncwarp(); if (lane == 0) mbar_arrive1(&S.r3kh); }
      const bool clo = false, chi = q == nA - 1 && nA > r3nlo && !dry;
      if (chi) mbar_wait(&S.r3kh, 0u);  // every helper's phase-A inter stores (CTA-scope acquire) before the release
      if (clo || chi) {
#if OKC_R3K_LOCF != 1
        __threadfence();
#endif
        __syncwarp();  // every lane's inter stores precede lane 0's release (CTA-scope warp barrier)
        if (lane == 0) {
          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;
          for (int jj = jf; jj <= jl; ++jj) {
            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);
            const int c = clo ? r3k_nlo(a, b) : (b >> 1) - (a >> 1);
#if OKC_R3K_LOCF == 1
            if (c > 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneA + jj), "r"(clo ? c : c << 16) : "memory");
#else
            if (c > 0) atomicAdd(p.doneA + jj, clo ? c : c << 16);
#endif
          }
        }
      }
#else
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
#endif
    } else {
#if OKC_R2A_HSM
      if (q == nA) { cp_wait<0>(); __syncwarp(); }  // the staged tables (this lane's and the others')
      const float gsc = R2A_HGS(ring, 1)[ce] * TWO62;
      const int n0 = rb * 16 + gg;
      const float nw0 = 1.f + __bfloat162float(R2A_HNW(ring)[n0]), nw1 = 1.f + __bfloat162float(R2A_HNW(ring)[n0 + 8]);
#elif OKC_R3K_ON
      if (!r3h) {  // lower half: park the sums in the ybuf rows the upper half's epilogue overwrites
        const int n0_ = rb * 16 + gg;
        if (2 * tt < cnt) {
          float* yr = p.ybuf + (size_t)(st + 2 * tt) * HD + n0_;
          yr[0] = sm.x; yr[8] = sm.z; yr[16] = sm1.x; yr[24] = sm1.z;
        }
        if (2 * tt + 1 < cnt) {
          float* yr = p.ybuf + (size_t)(st + 2 * tt + 1) * HD + n0_;
          yr[0] = sm.y; yr[8] = sm.w; yr[16] = sm1.y; yr[24] = sm1.w;
        }
        if (r3k + OKC_R2A_NH >= r3nP) { __syncwarp(); if (lane == 0) mbar_arrive1(&S.r3klo); }  // this helper's last
        continue;
      }
      const float gsc = p.gsB[ce] * TWO62;
#pragma unroll
#if OKC_R3K_SSC  // both row blocks' squares summed before one shuffle reduction + one atomic per token (ss grouping
                 // changes at fp32 rounding level only; ss is atomic-order dependent anyway)
      float r3sq[2] = {0.f, 0.f};
#endif
      for (int hr = 0; hr < 2; ++hr) {
      const int n0 = (rb + hr) * 16 + gg;
      const float4 smh = hr ? sm1 : sm;
      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = 2 * tt + h;
        const float v0f = (h ? smh.y : smh.x) * gsc * nw0, v1f = (h ? smh.w : smh.z) * gsc * nw1;
        float sq = v0f * v0f + v1f * v1f;
        if (tk < cnt) {
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);
          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);
        }
#if OKC_R3K_SSC
        r3sq[h] += sq;
#else
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);
#endif
      }
      }
#if OKC_R3K_SSC
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float sq = r3sq[h];
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 16);
        if (gg == 0 && 2 * tt + h < cnt) atomicAdd(&ss_cur()[st + 2 * tt + h], sq);
      }
#endif
#else
      const float gsc = p.gsB[ce] * TWO62;
      const int n0 = rb * 16 + gg;
      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);
#endif
#if !OKC_R3K_ON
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
#endif
    }
  }
#if OKC_R2A_HSM
  cp_wait<0>();  // (a CTA whose phase-B units all ran as WSBL tails never waited for the staging)
#endif
  __threadfence();
  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier
}
#if OKC_R2A_PROD
// R2a PROD: lane 0 of warp NW + 1 issues the ring prologue (after FAST1's units) and every refill: unit q goes into slot
// q % NS once all NW compute warps arrived on wse for unit q - NS (their reads of that slot are done)
__device__ void ws_producer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();  // routing tables and this CTA's ranges are ready
  if ((TIDX & 31) == 0) {
    const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
    const int nA = a1 - a0, N = nA + (b1 - b0);
    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);
#if OKC_R3K_ON
    const int r3nP = (b1 - b0) >> 1, r3q0 = OKC_R2A_PROD == 3 ? max(nA, OKC_NS) : OKC_NS;
#endif
#pragma unroll 1
#if OKC_R3K_ON
    for (int q = r3q0; q < N; ++q) {
#else
    for (int q = (OKC_R2A_PROD == 3 ? nA + OKC_NS : OKC_NS); q < N; ++q) {  // PROD 3: phase A's refills are thread 0's
#endif
#if OKC_R3K_ON
      const int iq = q - nA, hq = iq >= r3nP ? 1 : 0;
      const unsigned char* sq0 = iq >= 0 ? r3k_srcB(p, S, (b0 >> 1) + iq - hq * r3nP) : nullptr;
      const unsigned char* sqa = nullptr;  // (PROD 1) a phase-A unit's source, before the slot wait (as R2a's PPRE)
      if (iq < 0) {
        const int pos = r3k_apos(a0, a1, q), j_ = S.njF + (pos >> RB_A_LOG);
        sqa = p.wAu + ((size_t)S.jE[j_] * RB_A + r3k_arb(pos + R3K_ROTA(j_))) * (size_t)UNIT_BYTES;
      }
#elif OKC_R2A_PPRE
      // the next unit's source address before the slot-free wait (dependent smem loads off the refill latency)
      const bool pbq = q >= nA;
      const int vq = pbq ? b0 + (q - nA) : a0 + q;
      const int rbq = pbq ? RB_B : RB_A;
      const int jq = S.njF + vq / rbq;
      const unsigned char* srcq = (pbq ? p.wBu : p.wAu) + ((size_t)S.jE[jq] * rbq + R3S_RBR(pbq, jq, vq - (vq / rbq) * rbq)) * (size_t)UNIT_BYTES;
#endif
#if OKC_R3K_ON
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)(((q - r3q0) / OKC_NS) & 1));
#elif OKC_R2A_PROD == 3
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)(((q - OKC_NS - nA) / OKC_NS) & 1));  // wse is only arrived in phase B
#else
      mbar_wait(S.wse + q % OKC_NS, (uint32_t)(((q / OKC_NS) - 1) & 1));
#endif
#if OKC_R3K_ON
      if (iq < 0) {  // (PROD 1) a phase-A unit
        uint64_t* barq = S.bars + q % OKC_NS;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(barq)), "r"(UNIT_BYTES) : "memory");
        r3k_bulk(ring + (q % OKC_NS) * UNIT_BYTES, sqa, UNIT_BYTES, barq);
      } else r3k_copyB(sq0, hq, ring + (q % OKC_NS) * UNIT_BYTES, S.bars + q % OKC_NS);
#elif OKC_R2A_PPRE
      {
        uint64_t* barq = S.bars + q % OKC_NS;
        unsigned char* slotq = ring + (q % OKC_NS) * UNIT_BYTES;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(barq)), "r"(UNIT_BYTES) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                     ::"r"(smem_u32(slotq)), "l"(srcq), "r"(UNIT_BYTES), "r"(smem_u32(barq)) L2H_ARG : "memory");
      }
#else
      ws_issue(p, S, q, nA, a0, b0, ring);
#endif
    }
  }
  __syncwarp();
  WS_JOIN();
}
#endif
#if OKC_R3K_ON
__device__ void r3k_stager(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();  // routing tables and this CTA's ranges are ready
  if ((TIDX & 31) == 0 && !OKC_R3K_STG0) {  // (STG0: dev probe, the stager does nothing; bounded-wait builds only)
    const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
    const int nP = (b1 - b0) >> 1;
    if (r3k_nlo(a0, a1) > 0) {  // the helper stored the inter rows of every lower-half unit of this CTA
      r3k_swait(&S.r3kc, 0u);
#if OKC_R3K_LOCF == 0
      __threadfence();
#endif
      const int jf = S.njF + a0 / RB_A, jl = S.njF + (a1 - 1) / RB_A;
      for (int jj = jf; jj <= jl; ++jj) {
        const int c = r3k_nlo(max(a0, (jj - S.njF) * RB_A), min(a1, (jj - S.njF + 1) * RB_A));
#if OKC_R3K_LOCF == 1
        if (c > 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneA + jj), "r"(c) : "memory");
#else
        if (c > 0) atomicAdd(p.doneA + jj, c);
#endif
      }
    }
    if (nP > 0) {
      const int jf = S.njF + (b0 >> 1) / R3K_PPJ, jl = S.njF + ((b0 >> 1) + nP - 1) / R3K_PPJ;
      const int two = jl != jf ? 1 : 0;
      r3k_stage(p, S, ring, jf, 0, 0, 0);
      if (two) r3k_stage(p, S, ring, jl, 0, 1, 1);
      r3k_stage(p, S, ring, jf, 1, 2, 1 + two);
      if (two) r3k_stage(p, S, ring, jl, 1, 3, 3);
    }
  }
  __syncwarp();
  WS_JOIN();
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
#define OKC_WGSNX 3                             // x ring slots
constexpr int WGS_NS = 3;                       // weight ring slots (36 KB; freed as soon as the codes are in registers)
constexpr int WGS_NX = OKC_WGSNX;               // x ring slots (freed when the stage's last wgmma retired)
constexpr int WGS_NT = FT_T / 8;                // max n-tiles of a job
constexpr int WGS_PIECE = OKC_T4_SC6 ? 8960 : 9216;  // one warpgroup's weights in a stage (T4 SC6: 768 B of scales)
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
#ifndef OKC_R5B_GC
#define OKC_R5B_GC 0     // (R5-b) 1: the G8 gather loads x row-stages coalesced (16 B / lane) and transposes them in smem
#endif
#ifndef OKC_R5B_XP
#define OKC_R5B_XP 0     // (R5-b) N > 0: the x producer's xready / doneAs waits keep 8 relaxed polls in flight, N ns apart
#endif
#ifndef OKC_R5B_XA
#define OKC_R5B_XA 0     // (R5-b) 1: the x producer arrives on the start join (bar.arrive 2) and polls / copies at once
#endif
#if OKC_R5B_XA && !OKC_R5B_JR
#error "OKC_R5B_XA needs OKC_R5B_JR (S.jrow written before barrier 7)"
#endif
#ifndef OKC_R5B_TBM
#define OKC_R5B_TBM 0    // (R5-b) M > 0: launches with M >= this use the refit (stamp-fit) A / B cost tables
#endif
#ifndef OKC_R5B_JR
#define OKC_R5B_JR 0     // (R5-b) 1: the padded-row bases (S.jrow) are scanned by the last warp inside route()
#endif
#ifndef OKC_R5B_RT
#define OKC_R5B_RT 0     // (R5-b) 1: route()'s position scatter from ranks kept by the histogram loop (no match / RMW chain)
#endif
#ifndef OKC_R5B_XPR
#define OKC_R5B_XPR 0    // (R5-b) 1: the weights producer L2-prefetches the x rows of tokens with a local route at entry
#endif
#ifndef OKC_R5B_GJ
#define OKC_R5B_GJ 0     // (R5-b) 1: the G8 gather / release find their first unit's job by binary search (not a scan)
#endif
#ifndef OKC_R5B_FB
#define OKC_R5B_FB 0     // (R5-b) 1: route-balanced final-pass tokens at G < M <= 2G (release warp ranks, barrier 15)
#endif
#ifndef OKC_R5B_TAB
#define OKC_R5B_TAB 0    // (R5-b) 1: the MAIN build's per-stage cost tables from -DOKC_R5B_A1..A8 / B1..B8 (refit on M3e stamps)
#endif
#if OKC_R5B_TAB
#define OKC_WGSA OKC_R5B_A1, OKC_R5B_A2, OKC_R5B_A3, OKC_R5B_A4, OKC_R5B_A5, OKC_R5B_A6, OKC_R5B_A7, OKC_R5B_A8
#define OKC_WGSB OKC_R5B_B1, OKC_R5B_B2, OKC_R5B_B3, OKC_R5B_B4, OKC_R5B_B5, OKC_R5B_B6, OKC_R5B_B7, OKC_R5B_B8
#else
#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207  // tuner combo_m798 on v182x (Oct 26: bs32 +0.45, bs128 +0.94, bs256 +0.17%)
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
// OKC_T3_SMALLB = Mmax > 0: launches with M <= Mmax use the phase-B cost table WGS_CB2 (A1's with the 2..4-n-tile
//   entries raised: those stages run ~9% slower relative to 1-n-tile ones than A1's table says, and at d32 the few
//   CTAs holding them end phase B last), chosen by the x producer into smem before the stage ranges; every phase-B
//   cost lookup reads it (prefix, stage_at, cta_of), so all CTAs agree. Larger M keeps A1's table (it measured worse).
#ifndef OKC_T3_SMALLB
#define OKC_T3_SMALLB 0
#endif
#if OKC_T3_SMALLB
constexpr int WGS_CB2[8] = {100, 112, 120, 129, 132, 144, 156, 174};
constexpr unsigned long long WGS_PB2 = wgs_pack8(WGS_CB2);
#endif
#if OKC_R5B_TBM
static_assert(OKC_T3_SMALLB, "R5-b TBM: the phase-B table rides on T3 SMALLB's smem table");
constexpr int R5B_CAL[8] = {112, 124, 130, 144, 154, 167, 182, 190}, R5B_CBL[8] = {100, 114, 123, 136, 147, 163, 176, 187};
constexpr unsigned long long R5B_PAL = wgs_pack8(R5B_CAL), R5B_PBL = wgs_pack8(R5B_CBL);
#endif
__device__ __forceinline__ int wgs_costS(const Smem& S, int pb, int cnt) {
#if OKC_T3_SMALLB
  if (pb) return (int)((S.t3pbt >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
#endif
#if OKC_R5B_TBM
  return (int)((S.r5pat >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);  // (pb == 0 here)
#else
  return wgs_cost(pb, cnt);
#endif
}
#define OKC_WGSREORD 1  // WGS: phase A starts with the trailing partial unit (see wgs_split)
// T3 levers (default 0 = A1):
// OKC_T3_RNG: the stage ranges are computed by the whole x producer warp (shuffle scans for the cost prefixes, the four
//   range searches in four lanes at once) instead of one thread (A1: 3.2-5.0 us from a cold instruction cache, on the
//   start's critical path at small M). Same values as wgs_ranges (S.wcp / wcpB / wtot / wtotB / wgr).
// OKC_T3_RELK = K > 0: phase-A whole-unit doneAs releases are held and published K units at a time (and after the
//   CTA's last whole unit) by ONE fence.acq_rel.gpu + relaxed reds (A1: one red.release, i.e. one MEMBAR, per unit).
//   The held units are exactly the whole units k-n+1..k of this CTA's range (contiguous), so nothing is stored.
//   Memory model: the flush's bar.sync orders all 128 threads' epilogue stores of every held unit before thread 0's
//   fence.acq_rel.gpu; each following relaxed red forms a release pattern with that fence, and the reader's
//   ld.acquire of the count 8 synchronizes with it, exactly as with one red.release per unit. A phase-B stage needs
//   all 8 contributions (2 units x 4 warpgroups), so holding unit 2k until 2k+1 is done delays no reader.
// OKC_T3_ZLATE: a stream-K finisher zeroes the fixup slot it read back AFTER its epilogue and (phase A) its doneAs
//   release, not interleaved with the read-back, so the release's MEMBAR no longer waits for 16-64 KB of zero stores.
//   Correct because each slot is used by one split unit per phase per launch (slot = CTA holding the unit's first
//   stage) and the next launch's first red.add into it follows this kernel's end.
#ifndef OKC_T3_RNG
#define OKC_T3_RNG 0
#endif
#ifndef OKC_T3_RELK
#define OKC_T3_RELK 0
#endif
#ifndef OKC_T3_ZLATE
#define OKC_T3_ZLATE 0
#endif
// OKC_T3_WSTAG = n > 0: at the start, the weights producer issues its stage n only after stage 0 has landed (A1 issues
//   all 3 ring slots at once: 132 CTAs x 108 KB = 14 MB in flight, and stage 0 lands only with the whole burst).
//   Ordering only (the producer waits on the stage-0 full barrier, phase 0, like the consumers).
#ifndef OKC_T3_WSTAG
#define OKC_T3_WSTAG 0
#endif
// OKC_R2C1_G8 (track R2c1): the phase-A x gather by units u = 4 (global n8 group) + quarter (8 padded rows x 4 stages),
//   a contiguous share per CTA, instead of padded-row ranges: a warp stores 4 whole 128 B lines of xA (8 rows x 16 B of
//   one (stage, k8 group); padding rows zero-filled) instead of 32 pieces of 16 B 128 B apart, so the release fence
//   waits for 8x fewer L2 write transactions; xready[4 j + q] counts the job n8 groups gathered for stages 4q..4q+3
//   (one fence + relaxed reds per CTA), and the x producer waits per stage for that quarter only. xA layout, x copies
//   (one bulk copy per stage) and the consumers are unchanged.
#ifndef OKC_R2C1_G8
#define OKC_R2C1_G8 0
#endif
// OKC_T3_XBPACK: phase A's SwiGLU epilogue writes each warp's 8 x 8 bf16 xB block (8 tokens x 8 columns = 128 B)
//   with ONE store instruction of bf16x2 per lane (lane pairs g, g^1 swap one value with a shuffle) instead of two
//   2-byte store instructions that each fill only half of every 32 B sector (rows 2t+h). Same values, same layout.
//   (R2c2 merge of T3's lever, tools/t3/mk_best.py)
#ifndef OKC_T3_XBPACK
#define OKC_T3_XBPACK 0
#endif
// OKC_R2C2_SLOTB: the fixup slot of the phase-B split segment that starts mid-unit (at g0, the only one) comes from
//   S.r2slot1, computed by the x producer when it starts phase B (after the join: off the start window), and read by
//   the consumers at that segment's end, not by wgs_cta_of (64-bit divide + search loops, cold i-cache) in every
//   consumer warp at the A->B transition
#ifndef OKC_R2C2_SLOTB
#define OKC_R2C2_SLOTB 0
#endif
// OKC_R2C2_NOFENCE: the stream-K finisher's 128 threads read the summed partials back without their own
//   fence.acq_rel.gpu (alygg77 NOFENCE). Memory model: the other shares' red.adds are ordered before their count
//   (bar.sync, then the count's release: atom.acq_rel in phase A, red.release in phase B); this WG's thread 0 acquires
//   that count (atom.acq_rel / ld.acquire), and the bar.sync that follows orders its acquire before every thread's
//   __ldcg (L2) read-back: a causality chain without the fences.
#ifndef OKC_R2C2_NOFENCE
#define OKC_R2C2_NOFENCE 0
#endif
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
#if OKC_T5_HYB
// ---------------------------------------------------------------- T5 hybrid: skinny units on CTAs [hybG, G)
// A skinny CTA runs units v of the skinny list (phase A: v = 512 h + rb over W13 row blocks, phase B: v = 256 h + rb
// over W2), a contiguous range per phase. Unit = 16 rows x 4096 K = T5_UB from the unit-order copies (wAu / wBu),
// the size of a WGS stage, so the WGS weight ring and its barriers serve it unchanged. Consumer warp w owns K
// [256 w, 256 w + 256) (chunks 4 (w & 1) .. +3 of the 512-K slice w >> 1 of A1's skinny layout), keeps the job's x
// (phase B: inter) slice in registers, frees the slot once its codes and scales are in registers, and hands its float4
// of partial sums (rows g, g + 8 x tokens 2t, 2t + 1; T <= 4 tokens: lanes t < 2) to the helper warp through
// T5_NRB buffers in the x ring (unused on skinny CTAs).
static_assert(OKC_WGS && NW == 16, "T5 hybrid: WGS MAIN build (16 consumer warps)");
static_assert(OKC_T5_SKT >= 1 && OKC_T5_SKT <= 8, "T5 skinny jobs: <= 8 tokens (one n8 tile)");
#define T5W (OKC_T5_SKT > 4)    // wide partials: every lane's float4 (tokens 2t, 2t + 1 for t = 0..3)
constexpr int T5_PB = NW * (T5W ? 512 : 256);  // bytes per partial buffer
#if OKC_R4H_NS  // (R4-H) the skinny slots on their own barriers bars[12 .. 12 + 2 NS): full (TMA tx), empty (16 warps)
constexpr int T5_NS = OKC_R4H_NS, T5_BF = 12, T5_BE = 12 + OKC_R4H_NS;
static_assert(OKC_R4H_NS >= 2 && T5_BE + OKC_R4H_NS <= 24 && BX_E + WGS_NX <= T5_BF, "R4-H NS: barriers 12.. of bars[24]");
static_assert(!(OKC_T5_DYN && OKC_T5_DYNW), "R4-H NS: the WGS CTAs' tail consumer runs on the WGS ring");
#else
constexpr int T5_NS = WGS_NS, T5_BF = BW_F, T5_BE = BW_E;
#endif
constexpr int T5_NRB = T5_NS;  // partial buffers == weight slots: slot and buffer share the index and the parity
static_assert(T5_NRB * (NW * (OKC_T5_SKT > 4 ? 512 : 256)) <= WGS_NX * WGS_XS, "T5 partial buffers live in the x ring");
__device__ __forceinline__ int wgs_G(const Smem& S) { return S.hybG; }
constexpr int T5_LKA = OKC_T5_RR > 1 ? (OKC_T5_RR >= 256 ? 8 : OKC_T5_RR >= 128 ? 7 : OKC_T5_RR >= 64 ? 6 : OKC_T5_RR >= 32 ? 5 : OKC_T5_RR >= 16 ? 4 : OKC_T5_RR >= 8 ? 3 : OKC_T5_RR >= 4 ? 2 : 1) : 0;
constexpr int T5_LKB = T5_LKA > 0 ? T5_LKA - 1 : 0;
static_assert(OKC_T5_RR == 0 || ((1 << T5_LKA) == OKC_T5_RR && OKC_T5_RR >= 2 && OKC_T5_RR <= 256), "OKC_T5_RR: power of 2");
// k-th unit of this skinny CTA in phase pb -> unit index v of the phase's skinny list
__device__ __forceinline__ int t5_v(const Smem& S, int pb, int k) {
#if OKC_T5_RR
  const int lk = pb ? T5_LKB : T5_LKA, rk = S.hr[4 * pb + 1];
  return k < rk ? (((S.hj + (k >> lk) * S.hgs) << lk) | (k & ((1 << lk) - 1))) : S.hr[4 * pb + 2] + (k - rk);
#else
  return S.hr[4 * pb + 2] + k;
#endif
}
// end of the segment (same job, consecutive) that starts at this CTA's k-th unit of phase pb
__device__ __forceinline__ int t5_seg_end(const Smem& S, int pb, int k, int v) {
  const int per = pb ? RB_B : RB_A, nU = S.hr[4 * pb];
#if OKC_T5_RR
  const int rk = S.hr[4 * pb + 1], K = 1 << (pb ? T5_LKB : T5_LKA);
  if (k < rk) return k + (K - (k & (K - 1)));
#endif
  return min(nU, k + (per - (v & (per - 1))));
}
// (merge M2b) a skinny unit of the unit-order copies: 32 KB of codes + 4 KB of 8-bit scale codes. A T4 SC6 WGS build's
// stage (its unit size) is 35,840 B, but the unit copies keep 8-bit codes (T4_SC6T off), so the skinny slots use T5_UB.
#if OKC_T4_SC6T
// (merge M3a) the TINY family's 6-bit unit copies (T4 SC6T, 35,840 B units): consumer warp w reads W_(w & 1) and W2 of the
// 8-warp slice w >> 1 and decodes its 4 chunks with sc6_tiny's half variant (W2a = W2 >> 6h, W2s = W2 >> 2h, h = w & 1)
constexpr int T5_UB = UNIT_CODES + 3072;
#else
constexpr int T5_UB = UNIT_CODES + 4096;
#endif
static_assert(T5_NS * T5_UB + T5_NRB * T5_PB <= WGS_NS * UNIT_BYTES + WGS_NX * WGS_XS,
              "T5 skinny slots + partial buffers fit the weight + x ring of a WGS CTA");
__device__ __forceinline__ unsigned char* t5_red(unsigned char* ring) { return ring + T5_NS * T5_UB; }
#if OKC_R4H_HSN  // (R4-H HSN) after the partial buffers: normw [HD] bf16, then gsA [32], gsB [32] (fp32, x 2^62)
static_assert(!OKC_R4H_HPRE, "R4-H: HSN replaces HPRE");
constexpr int T5_HSN = T5_NS * T5_UB + T5_NRB * T5_PB;
static_assert(T5_HSN + HD * 2 + 64 * 4 <= WGS_NS * UNIT_BYTES + WGS_NX * WGS_XS, "R4-H HSN: room after the buffers");
__device__ __forceinline__ const __nv_bfloat16* t5_hnw(const unsigned char* ring) { return reinterpret_cast<const __nv_bfloat16*>(ring + T5_HSN); }
__device__ __forceinline__ const float* t5_hgs(const unsigned char* ring) { return reinterpret_cast<const float*>(ring + T5_HSN + HD * 2); }
#endif
// scale operand of chunk CC's 4 k16 steps from the lane's scale word SWD (word cc >> 1 of its 4-chunk half slice)
#if OKC_T4_SC8U
// (merge M2b) T4 SC8U / SC6 codes, decoded as T2's NW16 TINY path does: one bf16x2 pair (rows g, g + 8) per chunk,
// broadcast by bmul2l / bmul2h
#if OKC_T4_SC6T  // (merge M3a) 6-bit unit scales: sc0 = W_h, t5w2a / t5w2s = W2 >> 6h / W2 >> 2h (T5_LDSC)
#define T5_SCALE(SWD, CC) const uint32_t sgp = sc6_tiny(sc0, t5w2a, t5w2s, (CC), k16, t4k256, t4kor); (void)(SWD)
#elif OKC_T4_ROT
#define T5_SCALE(SWD, CC) const uint32_t sgp = ((((CC) & 1) ? __funnelshift_r((SWD), (SWD), 8) : (SWD)) & 0x0FF00FF0u) | t4kor
#else
#define T5_SCALE(SWD, CC) const uint32_t sgp = ((CC) & 1) ? SC8U_G1((SWD), t4k28, t4kor) : SC8U_G0((SWD), k16, t4kor)
#endif
#define T5_MMA(ACC, R0, R1, R2, R3, B0, B1) mma_bf16((ACC), bmul2l((R0), sgp), bmul2h((R1), sgp), bmul2l((R2), sgp), bmul2h((R3), sgp), (B0), (B1))
#else
#if OKC_PRMTSC
#define T5_SG(SWD, CC, H) SCDK((SWD), ((CC) & 1) * 2 + (H), k16)  // rows g (H 0) / g + 8 (H 1) of chunk CC
#else
#define T5_SG(SWD, CC, H) (S.lut[((SWD) >> (((CC) & 1) * 16 + (H) * 8)) & 0xff])
#endif
#define T5_SCALE(SWD, CC) const uint32_t sg = T5_SG((SWD), (CC), 0), sg8 = T5_SG((SWD), (CC), 1)
#define T5_MMA(ACC, R0, R1, R2, R3, B0, B1) mma_bf16((ACC), bmul2((R0), sg), bmul2((R1), sg8), bmul2((R2), sg), bmul2((R3), sg8), (B0), (B1))
#endif
// the lane's scale words of a skinny unit at smem address SB (into sc0 / sc1 of T5_UNIT)
#if OKC_T4_SC6T
#define T5_LDSC(SB)                                                                                                \
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(sc0) : "r"((SB) + soff6));                                      \
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(sc1) : "r"((SB) + soff62));                                     \
  const uint32_t t5w2a = sc1 >> t5sh6, t5w2s = sc1 >> t5sh2
#else
#define T5_LDSC(SB) asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];\n" : "=r"(sc0), "=r"(sc1) : "r"((SB) + soff))
#endif
// (merge M2b) phase-B y rows: bf16 with T9's ybuf format (OKC_T9_YBF16), else fp32
#if OKC_T9_YBF16
#define T5_YST(ROW, N, V) st_keep_bf16(reinterpret_cast<__nv_bfloat16*>(p.ybuf) + (size_t)(ROW) * HD + (N), __float2bfloat16(V))
#else
#define T5_YST(ROW, N, V) st_keep_f32(p.ybuf + (size_t)(ROW) * HD + (N), (V))
#endif
constexpr uint32_t T5_END = 0xFFFFFFFFu;  // slot / partial-buffer descriptor: no more units
#if OKC_R4H_PPRE
// (R4-H PPRE) source of skinny unit v of phase pb / its issue into weight slot ws (split so that the producer computes
// the source before it waits for the slot)
__device__ __forceinline__ const unsigned char* t5_src(const Params& p, const Smem& S, int pb, int v) {
  const int h = v >> (pb ? RB_B_LOG : RB_A_LOG), rb = v & ((pb ? RB_B : RB_A) - 1);
  return (pb ? p.wBu : p.wAu) + ((size_t)S.hE[h] * (pb ? RB_B : RB_A) + rb) * (size_t)T5_UB;
}
__device__ __forceinline__ void t5_issue_src(const Smem& S, unsigned char* ring, const unsigned char* src, int ws) {
  uint64_t* bar = const_cast<uint64_t*>(S.bars) + T5_BF + ws;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(T5_UB) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(ring + ws * T5_UB)), "l"(src), "r"(T5_UB), "r"(smem_u32(bar)) L2H_ARG : "memory");
}
#endif
// issue one skinny unit (phase pb, unit v of the phase's list) into weight slot ws
__device__ __forceinline__ void t5_issue(const Params& p, const Smem& S, unsigned char* ring, int pb, int v, int ws) {
  const int h = v >> (pb ? RB_B_LOG : RB_A_LOG), rb = v & ((pb ? RB_B : RB_A) - 1);
  uint64_t* bar = const_cast<uint64_t*>(S.bars) + T5_BF + ws;
  const unsigned char* src = (pb ? p.wBu : p.wAu) + ((size_t)S.hE[h] * (pb ? RB_B : RB_A) + rb) * (size_t)T5_UB;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(T5_UB) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(ring + ws * T5_UB)), "l"(src), "r"(T5_UB), "r"(smem_u32(bar)) L2H_ARG : "memory");
}
// dynamic skinny phase-B tail (OKC_T5_DYN): every CTA's weights producer claims units of the pool (the last hpooln
// units of the phase-B list) once its static work is issued; the unit index travels with the slot as a descriptor
// (st.shared before the arrive, read by the consumers after the full-barrier wait); END = a plain arrive
__device__ __forceinline__ void t5_claim(const Params& p, Smem& S, unsigned char* ring, int& ws, uint32_t& wph, int& n) {
#if OKC_T5_DYN
  const int base = S.hpool0, np = S.hpooln;
  int c = np > 0 ? atomicAdd(p.ctr, 1) : 0;
#pragma unroll 1
  for (;;) {
    if (n >= T5_NS) wgs_wait(S.bars + T5_BE + ws, wph ^ 1, 6000000 + n);
    if (c >= np) {
      S.hdesc[ws] = T5_END;
      mbar_arrive1(S.bars + T5_BF + ws);  // completes the slot's phase without data
      return;
    }
    const int nx = atomicAdd(p.ctr, 1);  // the next claim's round trip overlaps this unit's issue and the slot wait
    S.hdesc[ws] = (uint32_t)(base + c);
    t5_issue(p, S, ring, 1, base + c, ws);
    ++n;
    if (++ws == T5_NS) { ws = 0; wph ^= 1; }
    c = nx;
  }
#else
  (void)p; (void)S; (void)ring; (void)ws; (void)wph; (void)n;
#endif
}
// skinny CTA weights producer (lane 0 of the weights warp): this CTA's static phase-A then phase-B units, then the
// tail claims
__device__ __forceinline__ void t5_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int nU = S.hr[4 * pb];
#pragma unroll 1
    for (int k = 0; k < nU; ++k, ++n) {
#if OKC_R4H_PPRE
      const unsigned char* src = t5_src(p, S, pb, t5_v(S, pb, k));
      if (n >= T5_NS) wgs_wait(S.bars + T5_BE + ws, wph ^ 1, 5000000 + n);
      t5_issue_src(S, ring, src, ws);
#else
      if (n >= T5_NS) wgs_wait(S.bars + T5_BE + ws, wph ^ 1, 5000000 + n);
      t5_issue(p, S, ring, pb, t5_v(S, pb, k), ws);
#endif
      if (++ws == T5_NS) { ws = 0; wph ^= 1; }
    }
  }
  R4HST(8);
  t5_claim(p, S, ring, ws, wph, n);
  R4HST(9);
}
// consumers (warps 0..15). TAIL_ONLY = false: a skinny CTA's static units then the tail; true: a WGS CTA joining
// the tail after its WGS phases (weight ring position seq0, partial buffers from 0). Per job segment the job's x
// (inter) slice goes to registers; per unit: wait slot, codes and scales to registers, free the slot, 16 mma.sync
// m16n8k16, partials to the next partial buffer, arrive.
template <bool TAIL_ONLY>
__device__ __forceinline__ void t5_consumer(const Params& p, Smem& S, unsigned char* ring, int seq0) {
  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid), g = lane >> 2, t = lane & 3;
  const uint32_t k16 = 16u + p.zero;  // opaque 16: the scale decode's multiply stays an IMAD (FMA pipe)
  (void)k16;
#if OKC_T4_SC8U
  const uint32_t t4kor = 0x70007000u + (OKC_T4_KIMM ? 0u : p.zero), t4k28 = 0x10000000u + p.zero;  // see SC8U_G0
  (void)t4k28;
#endif
  const uint32_t ring_s = smem_u32(ring);
  const uint32_t coff = (uint32_t)(warp * 4 * 512 + lane * 16);  // codes [w >> 1][(w & 1) * 4 + c][lane][16 B]
  const uint32_t soff = (uint32_t)(UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);  // 4 chunks x 2 rows
#if OKC_T4_SC6T  // (merge M3a) 6-bit unit scales: [slice][lane][W0, W1] then [slice][lane][W2] (384 B per slice)
  const uint32_t t4k256 = 256u + p.zero;  // opaque: sc6_tiny's split pair shift stays an IMAD
  const uint32_t soff6 = (uint32_t)(UNIT_CODES + (warp >> 1) * 384 + lane * 8 + (warp & 1) * 4);
  const uint32_t soff62 = (uint32_t)(UNIT_CODES + (warp >> 1) * 384 + 256 + lane * 4);
  const uint32_t t5sh6 = (uint32_t)(warp & 1) * 6u, t5sh2 = (uint32_t)(warp & 1) * 2u;
  (void)soff;
#endif
#if T5W
  const uint32_t red_s = smem_u32(t5_red(ring)) + (uint32_t)((warp * 32 + lane) * 16);
#else
  const uint32_t red_s = smem_u32(t5_red(ring)) + (uint32_t)((warp * 16 + g * 2 + t) * 16);
#endif
  uint4 xr[8];
  int sl = seq0 % T5_NS, cnt = 0, curk = -1;
#if OKC_R4H_XPF
  int xseg = 0;  // static phase-B segments started (XPF: S.hjr index)
#endif
  uint32_t ph = (uint32_t)(seq0 / T5_NS) & 1u;
#if OKC_T5_DYN && OKC_T5_DYNW
  int bs = 0;  // partial buffer position (a WGS CTA joins the tail at ring position seq0, buffers at 0)
  uint32_t bph = 0;
#define T5_BADV() do { if (++bs == T5_NRB) { bs = 0; bph ^= 1u; } } while (0)
#else
#define bs sl     // skinny CTAs: ring slot and partial buffer advance together (T5_NRB == T5_NS)
#define bph ph
#define T5_BADV() do { } while (0)
#endif
  // (macros, not lambdas: a lambda capturing xr by reference takes its address and puts it in local memory)
  // the job's x (phase A) or inter (phase B) slice of this warp's K range into registers
#define T5_LOAD_X(PB_, H_)                                                                                         \
  do {                                                                                                             \
    const int pb_ = (PB_), h_ = (H_), key_ = (pb_ << 16) | h_;                                                     \
    if (key_ != curk) {                                                                                            \
      curk = key_;                                                                                                 \
      cnt = S.hC[h_];                                                                                              \
      const int st_ = S.hS[h_];                                                                                    \
      if (pb_) { /* every phase-A unit of job h is credited (helpers of all skinny CTAs) */                        \
        if (lane == 0) { while (ld_acquire(p.doneA + h_) < RB_A) __nanosleep(64); }                                \
        __syncwarp();                                                                                              \
      }                                                                                                            \
      if (g < cnt) {                                                                                               \
        const __nv_bfloat16* row_ = pb_ ? p.inter + (size_t)(st_ + g) * ID : p.x + (size_t)(S.ent[st_ + g] >> 3) * HD; \
        const uint4* src_ = reinterpret_cast<const uint4*>(row_ + warp * 256 + 16 * t);                            \
        _Pragma("unroll") for (int cc = 0; cc < 4; ++cc) {                                                         \
          xr[2 * cc] = pb_ ? __ldcg(src_ + cc * 8) : __ldg(src_ + cc * 8);                                         \
          xr[2 * cc + 1] = pb_ ? __ldcg(src_ + cc * 8 + 1) : __ldg(src_ + cc * 8 + 1);                             \
        }                                                                                                          \
      } else {                                                                                                     \
        _Pragma("unroll") for (int cc = 0; cc < 8; ++cc) xr[cc] = make_uint4(0, 0, 0, 0);                          \
      }                                                                                                            \
    }                                                                                                              \
  } while (0)
  // the weight slot's release (merge M3b HARD: only once every LDS of the slot has landed; see OKC_M3B_HARD)
#define T5_REL_LOADS() do { __syncwarp(); if (lane == (int)(cw[0].x & cw[1].x & cw[2].x & cw[3].x & sc0 & sc1 & p.zero)) mbar_arrive1(S.bars + T5_BE + sl); } while (0)
#if OKC_M3B_HARDH == 1  // after the accumulator reduction, predicated on acc[0][0] (every MMA, hence every load)
#define T5_REL_EARLY() do { } while (0)
#define T5_REL_MID(CC) do { } while (0)
#define T5_REL_LATE() do { __syncwarp(); if (lane == (int)(__float_as_uint(acc[0][0]) & p.zero)) mbar_arrive1(S.bars + T5_BE + sl); } while (0)
#elif OKC_M3B_HARDH == 2  // right after the loads, predicated on one register of each load
#define T5_REL_EARLY() T5_REL_LOADS()
#define T5_REL_MID(CC) do { } while (0)
#define T5_REL_LATE() do { } while (0)
#elif OKC_M3B_HARDH >= 3 && OKC_M3B_HARDH <= 5  // after chunk K = HARDH - 3's MMAs: chunks 0..K consumed their code
// loads and both scale words (data dependence through their MMAs), the arrive is predicated on the later chunks' loads
#define T5_REL_EARLY() do { } while (0)
#define T5_REL_MID(CC) do { if ((CC) == OKC_M3B_HARDH - 3) { __syncwarp(); if (lane == (int)(((CC) < 1 ? cw[1].x : ~0u) & ((CC) < 2 ? cw[2].x : ~0u) & ((CC) < 3 ? cw[3].x : ~0u) & p.zero)) mbar_arrive1(S.bars + T5_BE + sl); } } while (0)
#define T5_REL_LATE() do { } while (0)
#else
#define T5_REL_EARLY() do { __syncwarp(); if (lane == 0) mbar_arrive1(S.bars + T5_BE + sl); /* this warp's share of the slot is in registers */ } while (0)
#define T5_REL_MID(CC) do { } while (0)
#define T5_REL_LATE() do { } while (0)
#endif
#if OKC_R4H_XPF
  // (R4-H XPF) the next static segment's x / inter slice: chunk CC's two registers after chunk CC's MMAs (xps: this
  // lane's row of the next job, nullptr for rows >= its token count). Phase-B jobs: only once the x producer has seen
  // the job's doneA complete (S.hjr counts this CTA's static phase-B segments in order; acquire before the unit).
#if OKC_R4H_XPF & 4  // (XPF 4..7) branch-free: predicated loads (a branch here splits the unrolled chunk loop into basic
                     // blocks and costs ~5% per unit); rows >= the next job's tokens load its row 0 (their columns are never stored)
#define T5_XLD(R, A) asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %4, 0;\n @q ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%5];\n}\n" \
                                  : "+r"((R).x), "+r"((R).y), "+r"((R).z), "+r"((R).w) : "r"(xq), "l"(A))
#define T5_XPF_CHUNK(CC) do { T5_XLD(xr[2 * (CC)], xps + (CC) * 8); T5_XLD(xr[2 * (CC) + 1], xps + (CC) * 8 + 1); } while (0)
#else
#define T5_XPF_CHUNK(CC)                                                                                           \
  do {                                                                                                             \
    if (xpf) {                                                                                                     \
      xr[2 * (CC)] = xps ? __ldcg(xps + (CC) * 8) : make_uint4(0, 0, 0, 0);                                         \
      xr[2 * (CC) + 1] = xps ? __ldcg(xps + (CC) * 8 + 1) : make_uint4(0, 0, 0, 0);                                 \
    }                                                                                                              \
  } while (0)
#endif
#else
#define T5_XPF_CHUNK(CC) do { } while (0)
#endif
  // one unit in weight slot sl (already landed); HID_: the unit id the helper reads (tail units)
#define T5_UNIT(HID_)                                                                                              \
  do {                                                                                                             \
    const uint32_t sb = ring_s + (uint32_t)sl * T5_UB;                                                             \
    uint4 cw[4];                                                                                                   \
    _Pragma("unroll") for (int cc = 0; cc < 4; ++cc)                                                               \
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(cw[cc].x), "=r"(cw[cc].y), "=r"(cw[cc].z), "=r"(cw[cc].w) : "r"(sb + coff + cc * 512)); \
    uint32_t sc0, sc1;                                                                                             \
    T5_LDSC(sb);                                                                                                   \
    T5_REL_EARLY();                                                                                                \
    float acc[4][4];                                                                                               \
    _Pragma("unroll") for (int a = 0; a < 4; ++a) acc[a][0] = acc[a][1] = acc[a][2] = acc[a][3] = 0.f;            \
    _Pragma("unroll") for (int cc = 0; cc < 4; ++cc) {                                                             \
      const uint32_t swd = cc < 2 ? sc0 : sc1;                                                                     \
      T5_SCALE(swd, cc);                                                                                           \
      const uint32_t ww[4] = {cw[cc].x, cw[cc].y, cw[cc].z, cw[cc].w};                                             \
      const uint32_t b[8] = {xr[2 * cc].x, xr[2 * cc].y, xr[2 * cc].z, xr[2 * cc].w,                              \
                             xr[2 * cc + 1].x, xr[2 * cc + 1].y, xr[2 * cc + 1].z, xr[2 * cc + 1].w};              \
      _Pragma("unroll") for (int s4 = 0; s4 < 4; ++s4) {                                                           \
        uint32_t r0, r1, r2, r3;                                                                                   \
        dq4u(ww[s4], r0, r1, r2, r3);                                                                              \
        T5_MMA(acc[s4], r0, r1, r2, r3, b[2 * s4], b[2 * s4 + 1]);                                                 \
      }                                                                                                            \
      T5_REL_MID(cc);                                                                                              \
      T5_XPF_CHUNK(cc);                                                                                            \
    }                                                                                                              \
    _Pragma("unroll") for (int a = 1; a < 4; ++a) { acc[0][0] += acc[a][0]; acc[0][1] += acc[a][1]; acc[0][2] += acc[a][2]; acc[0][3] += acc[a][3]; } \
    T5_REL_LATE();                                                                                                 \
    mbar_wait(S.hpe + bs, bph ^ 1u); /* the helper has summed this buffer's previous unit */                      \
    if (T5W || t < 2)                                                                                              \
      asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"r"(red_s + (uint32_t)bs * T5_PB),               \
                   "f"(acc[0][0]), "f"(acc[0][1]), "f"(acc[0][2]), "f"(acc[0][3]) : "memory");                     \
    if (OKC_T5_DYN && tid == 0) S.hid[bs] = (HID_);                                                                \
    __syncwarp();                                                                                                  \
    if (lane == 0) mbar_arrive1(S.hpf + bs);                                                                       \
    if (++sl == T5_NS) { sl = 0; ph ^= 1u; }                                                                      \
    T5_BADV();                                                                                                     \
  } while (0)
  if (!TAIL_ONLY && tid == 0) R4HST(0);
  if (!TAIL_ONLY) {
#pragma unroll 1
    for (int pb = 0; pb < 2; ++pb) {
      const int nU = S.hr[4 * pb];
      int k = 0;
#pragma unroll 1
      while (k < nU) {
        const int v = t5_v(S, pb, k);
        const int kend = t5_seg_end(S, pb, k, v);
#if OKC_R4H_XPF
        if (pb) ++xseg;  // this segment's index among the CTA's static phase-B segments (1-based)
        if ((OKC_R4H_XPF & 3) == 3 && pb && xseg == 1 && tid == 0) st_release_cta_s(&S.hjb, 1);
#endif
        T5_LOAD_X(pb, v >> (pb ? RB_B_LOG : RB_A_LOG));
#pragma unroll 1
        for (; k < kend; ++k) {
          mbar_wait(S.bars + T5_BF + sl, ph);
#if OKC_R4H_XPF
          bool xpf = false;
          const uint4* xps = nullptr;
          int nkey = -1;
          if (k == kend - 1) {  // the next static segment: same phase after kend, else phase B's first one
            const int npb = kend < nU ? pb : 1, nk = kend < nU ? kend : 0;
            if (kend < nU || (pb == 0 && S.hr[4] > 0)) {
              const int nh = t5_v(S, npb, nk) >> (npb ? RB_B_LOG : RB_A_LOG);
              nkey = (npb << 16) | nh;
              // phase B: only if the x producer has already seen the job's doneA complete (never wait here: the
              // job may need this very unit's partials, which are handed off after the unit)
              if (nkey != curk && (npb == 0 || ((OKC_R4H_XPF & 3) != 2 && ld_acquire_cta_s(&S.hjr) >= xseg + 1))) {
                xpf = true;
                const int ncnt = S.hC[nh], nst = S.hS[nh];
#if OKC_R4H_XPF & 4
                const int gr = g < ncnt ? g : 0;
                const __nv_bfloat16* row_ = npb ? p.inter + (size_t)(nst + gr) * ID : p.x + (size_t)(S.ent[nst + gr] >> 3) * HD;
                xps = reinterpret_cast<const uint4*>(row_ + warp * 256 + 16 * t);
#else
                if (g < ncnt) {
                  const __nv_bfloat16* row_ = npb ? p.inter + (size_t)(nst + g) * ID : p.x + (size_t)(S.ent[nst + g] >> 3) * HD;
                  xps = reinterpret_cast<const uint4*>(row_ + warp * 256 + 16 * t);
                }
#endif
              }
            }
          }
#if OKC_R4H_XPF & 4
          const uint32_t xq = xpf ? 1u : 0u;
          if (!xpf) xps = reinterpret_cast<const uint4*>(p.x);  // (never dereferenced: predicated off)
#endif
#endif
          T5_UNIT(0u);
#if OKC_R4H_XPF
          if (xpf) curk = nkey;
#endif
        }
      }
      if (pb == 0) DBG(2); else DBG(3);
      if (tid == 0) R4HST(1 + pb);
    }
  }
#if OKC_T5_DYN
#pragma unroll 1
  for (;;) {  // tail: units as the producer claimed them
    mbar_wait(S.bars + T5_BF + sl, ph);
    const uint32_t d = *reinterpret_cast<volatile const uint32_t*>(&S.hdesc[sl]);
    if (d == T5_END) break;
    T5_LOAD_X(1, (int)(d >> RB_B_LOG));
#if OKC_R4H_XPF
    constexpr bool xpf = false;
    const uint4* xps = reinterpret_cast<const uint4*>(p.x);
    const uint32_t xq = 0u;
    (void)xps; (void)xq;
#endif
    T5_UNIT(d);
  }
  if (!TAIL_ONLY && tid == 0) R4HST(3);
  mbar_wait(S.hpe + bs, bph ^ 1u);  // forward END to the helper through the next partial buffer
  if (tid == 0) S.hid[bs] = T5_END;
  __syncwarp();
  if (lane == 0) mbar_arrive1(S.hpf + bs);
#endif
#undef T5_LOAD_X
#undef T5_UNIT
#undef T5_BADV
#if !(OKC_T5_DYN && OKC_T5_DYNW)
#undef bs
#undef bph
#endif
#if OKC_R4H_XPF
  if ((OKC_R4H_XPF & 3) == 3 && !TAIL_ONLY && tid == 0) st_release_cta_s(&S.hjb, 1);  // (no phase-B segment: release it)
  if (!TAIL_ONLY && (OKC_R4H_XPF & 3) != 2) { while (ld_acquire_cta_s(&S.hjr) < xseg) { } }  // the x producer's doneA polls are over (none can
                                                                    // read a doneA word after the end-of-launch zeroing)
#endif
  asm volatile("bar.sync 8, %0;\n" ::"n"(NT + 32) : "memory");  // the helper's last epilogue stores are done
  if (!TAIL_ONLY && tid == 0) R4HST(4);
}
#ifndef OKC_T5_DYNWNI
#define OKC_T5_DYNWNI 1  // the WGS CTAs' tail consumer out of line (inlined it makes ptxas spill 656 B in moe_fused)
#endif
#if OKC_T5_DYNWNI
__device__ __noinline__ void t5_tail_wgs(const Params& p, Smem& S, unsigned char* ring, int seq) { t5_consumer<true>(p, S, ring, seq); }
#else
__device__ __forceinline__ void t5_tail_wgs(const Params& p, Smem& S, unsigned char* ring, int seq) { t5_consumer<true>(p, S, ring, seq); }
#endif
// helper warp (warp NW + 2): sums a partial buffer over the 16 warps, frees it, runs the epilogue
// (phase A: SwiGLU -> inter row-major + batched doneA credits; phase B: y -> ybuf)
#if OKC_R4H_HPRE
// (R4-H HPRE) the epilogue's global operands of unit (pb, h, rb), loaded before the helper's partials wait: the
// expert's gsA / gsB x 2^62 and (phase B) normw of the lane's output rows (T5W: rows rb 16 + g, + 8; else rb 16 + g + 8 hh)
struct T5Pre { float gsc, w0, w1; };
#if OKC_R4H_HPRE == 2  // (HPRE 2) the raw operands enter the epilogue's arithmetic only after its buffer release
#define T5_PRE_PIN() float pg_ = pre.gsc, pw0 = pre.w0, pw1 = pre.w1; asm volatile("" : "+f"(pg_), "+f"(pw0), "+f"(pw1)); const float gsc = pg_ * TWO62; (void)pw1
#else
#define T5_PRE_PIN() do { } while (0)
#endif
__device__ __forceinline__ T5Pre t5_pre(const Params& p, const Smem& S, int pb, int h, int rb) {
  const int lane = TIDX & 31;
  T5Pre r;
#if OKC_R4H_HPRE == 2  // raw: gs unscaled, normw bf16 bits in the float's bits (the epilogue computes after its release)
  r.gsc = pb ? __ldg(p.gsB + S.hE[h]) : __ldg(p.gsA + S.hE[h]);
  r.w0 = r.w1 = 0.f;
  if (pb) {
#if T5W
    const int n0 = rb * 16 + (lane >> 2);
    r.w0 = __uint_as_float((uint32_t)__bfloat16_as_ushort(__ldg(p.normw + n0)));
    r.w1 = __uint_as_float((uint32_t)__bfloat16_as_ushort(__ldg(p.normw + n0 + 8)));
#else
    const int n0 = rb * 16 + ((lane & 15) >> 1) + 8 * (lane >> 4);
    r.w0 = __uint_as_float((uint32_t)__bfloat16_as_ushort(__ldg(p.normw + n0)));
#endif
  }
#else
  r.gsc = (pb ? __ldg(p.gsB + S.hE[h]) : __ldg(p.gsA + S.hE[h])) * TWO62;
  r.w0 = r.w1 = 0.f;
  if (pb) {
#if T5W
    const int n0 = rb * 16 + (lane >> 2);
    r.w0 = r.gsc * (1.f + __bfloat162float(__ldg(p.normw + n0))); r.w1 = r.gsc * (1.f + __bfloat162float(__ldg(p.normw + n0 + 8)));
#else
    const int n0 = rb * 16 + ((lane & 15) >> 1) + 8 * (lane >> 4);
    r.w0 = r.gsc * (1.f + __bfloat162float(__ldg(p.normw + n0)));
#endif
  }
#endif
  return r;
}
__device__ __forceinline__ void t5_epi(const Params& p, const Smem& S, unsigned char* ring, int bs, int pb, int h, int rb, const T5Pre& pre) {
  const int lane = TIDX & 31;
  const int cnt = S.hC[h], st = S.hS[h];
#if OKC_R4H_HPRE == 1
  const float gsc = pre.gsc;
#endif
#else
#define T5_PRE_PIN() do { } while (0)
__device__ __forceinline__ void t5_epi(const Params& p, const Smem& S, unsigned char* ring, int bs, int pb, int h, int rb) {
  const int lane = TIDX & 31;
  const int cnt = S.hC[h], st = S.hS[h];
#if OKC_R4H_HSN
  const float gsc = t5_hgs(ring)[32 * pb + S.hE[h]];  // (x 2^62 at staging)
#else
  const float gsc = (pb ? __ldg(p.gsB + S.hE[h]) : __ldg(p.gsA + S.hE[h])) * TWO62;
#endif
#endif
#if T5W
  // lane (g, t): (row g: tokens 2t, 2t + 1 | row g + 8: tokens 2t, 2t + 1), summed over the 16 warps
  float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
  {
    const float4* rp = reinterpret_cast<const float4*>(t5_red(ring) + bs * T5_PB) + lane;
#pragma unroll
    for (int w = 0; w < NW; ++w) { const float4 vv = rp[w * 32]; sm.x += vv.x; sm.y += vv.y; sm.z += vv.z; sm.w += vv.w; }
  }
  __syncwarp();
  if (lane == 0) mbar_arrive1(const_cast<uint64_t*>(S.hpe) + bs);
  T5_PRE_PIN();
  const int gg = lane >> 2, tt = lane & 3;
  if (!pb) {
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      const int tk = 2 * tt + k2;
      if (tk < cnt) {
        const float gt = (k2 ? sm.y : sm.x) * gsc, up = (k2 ? sm.w : sm.z) * gsc;
        st_keep_bf16(p.inter + (size_t)(st + tk) * ID + rb * 8 + gg, __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
      }
    }
  } else {
    const int n0 = rb * 16 + gg;
#if OKC_R4H_HPRE == 2
    const float w0 = gsc * (1.f + __bfloat162float(__ushort_as_bfloat16((unsigned short)__float_as_uint(pw0))));
    const float w1 = gsc * (1.f + __bfloat162float(__ushort_as_bfloat16((unsigned short)__float_as_uint(pw1))));
#elif OKC_R4H_HPRE
    const float w0 = pre.w0, w1 = pre.w1;
#elif OKC_R4H_HSN
    const float w0 = gsc * (1.f + __bfloat162float(t5_hnw(ring)[n0])), w1 = gsc * (1.f + __bfloat162float(t5_hnw(ring)[n0 + 8]));
#else
    const float w0 = gsc * (1.f + __bfloat162float(__ldg(p.normw + n0))), w1 = gsc * (1.f + __bfloat162float(__ldg(p.normw + n0 + 8)));
#endif
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      const int tk = 2 * tt + k2;
      if (tk < cnt) {
        T5_YST(st + tk, n0, (k2 ? sm.y : sm.x) * w0);
        T5_YST(st + tk, n0 + 8, (k2 ? sm.w : sm.z) * w1);
      }
    }
  }
#else
  // lane L sums float2 half L >> 4 of partial L & 15: hh = 0 (row g: tokens 2t, 2t + 1), hh = 1 (row g + 8)
  const int idx = lane & 15, hh = lane >> 4, g = idx >> 1, t = idx & 1;
  float s0 = 0.f, s1 = 0.f;
  {
    const float2* rp = reinterpret_cast<const float2*>(t5_red(ring) + bs * T5_PB) + idx * 2 + hh;
#pragma unroll
    for (int w = 0; w < NW; ++w) { const float2 vv = rp[w * 32]; s0 += vv.x; s1 += vv.y; }
  }
  __syncwarp();
  if (lane == 0) mbar_arrive1(const_cast<uint64_t*>(S.hpe) + bs);
  T5_PRE_PIN();
  const float o0 = __shfl_xor_sync(0xffffffffu, s0, 16), o1 = __shfl_xor_sync(0xffffffffu, s1, 16);
  if (!pb) {
    if (hh == 0) {
#pragma unroll
      for (int k2 = 0; k2 < 2; ++k2) {
        const int tk = 2 * t + k2;
        if (tk < cnt) {
          const float gt = (k2 ? s1 : s0) * gsc, up = (k2 ? o1 : o0) * gsc;
          st_keep_bf16(p.inter + (size_t)(st + tk) * ID + rb * 8 + g, __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));
        }
      }
    }
  } else {
    const int n0 = rb * 16 + g + 8 * hh;
#if OKC_R4H_HPRE == 2
    const float w = gsc * (1.f + __bfloat162float(__ushort_as_bfloat16((unsigned short)__float_as_uint(pw0))));
#elif OKC_R4H_HPRE
    const float w = pre.w0;
#elif OKC_R4H_HSN
    const float w = gsc * (1.f + __bfloat162float(t5_hnw(ring)[n0]));
#else
    const float w = gsc * (1.f + __bfloat162float(__ldg(p.normw + n0)));
#endif
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      const int tk = 2 * t + k2;
      if (tk < cnt) T5_YST(st + tk, n0, (k2 ? s1 : s0) * w);
    }
  }
#endif
}
#if (OKC_R4H_RW == 3 || OKC_R4H_RW == 4) && OKC_T3_RNG
__device__ void wgs_ranges_warp(const Params& p, Smem& S);  // below
#endif
__device__ void t5_helper(const Params& p, Smem& S, unsigned char* ring) {
#if (OKC_R4H_RW == 3 || OKC_R4H_RW == 4) && OKC_T3_RNG
  {  // (R4-H RW 3 / 4) the helper warms the range code (fake Smem over the idle ring) while the x producer waits for routing
    // (not over the weight slots: under SKE the weights producer's first TMA may land while this runs; after the slots,
    // the partial buffers and HSN's tables, which nothing writes before the join)
    constexpr int RW3F = ((T5_NS * T5_UB + T5_NRB * T5_PB + HD * 2 + 256 + 1023) / 1024) * 1024;
    static_assert(RW3F + (int)sizeof(Smem) <= WGS_NS * UNIT_BYTES + WGS_NX * WGS_XS, "R4-H RW 3: the fake Smem fits");
    Smem& F = *reinterpret_cast<Smem*>(ring + RW3F);
    // (RW 4: 32 fake skinny jobs, so CTAs >= ~5 warm t5_split's skinny branch while the x producer's own dry run
    // (one skinny job: CTAs < ~81 take the WGS branch) warms the stage search)
    if ((TIDX & 31) == 0) { F.njF = 0; F.njS = 1; F.jC[0] = 9 + (int)p.zero; F.nH = OKC_R4H_RW == 4 ? 32 : 1; }
    __syncwarp();
    wgs_ranges_warp(p, F);
    __syncwarp();
  }
#endif
  WS_JOIN();  // routing tables, the class split and this CTA's ranges are ready
  const int lane = TIDX & 31;
  const bool skinny = (int)blockIdx.x >= S.hybG;
  if (!skinny && !(OKC_T5_DYN && OKC_T5_DYNW)) return;
#if OKC_R4H_HSN
  {  // (R4-H HSN) stage normw (512 x 16 B) and gsA / gsB x 2^62 (the same products the epilogue formed) into the ring
    uint4* dn = reinterpret_cast<uint4*>(ring + T5_HSN);
    const uint4* sn = reinterpret_cast<const uint4*>(p.normw);
    uint4 v[HD * 2 / 16 / 32];
#pragma unroll
    for (int i = 0; i < HD * 2 / 16 / 32; ++i) v[i] = __ldg(sn + i * 32 + lane);
    const float ga = __ldg(p.gsA + lane) * TWO62, gb = __ldg(p.gsB + lane) * TWO62;
#pragma unroll
    for (int i = 0; i < HD * 2 / 16 / 32; ++i) dn[i * 32 + lane] = v[i];
    float* dg = reinterpret_cast<float*>(ring + T5_HSN + HD * 2);
    dg[lane] = ga; dg[32 + lane] = gb;
    __syncwarp();
  }
#endif
  int bs = 0;
  uint32_t bph = 0;
  if (skinny) {
#pragma unroll 1
    for (int pb = 0; pb < 2; ++pb) {
      const int nU = S.hr[4 * pb];
      int cj = -1, ccount = 0;
#pragma unroll 1
      for (int k = 0; k < nU; ++k) {
        const int v = t5_v(S, pb, k), h = v >> (pb ? RB_B_LOG : RB_A_LOG), rb = v & ((pb ? RB_B : RB_A) - 1);
        if (h != cj) {
          if (ccount) {  // phase A: credit the previous job's units (stores ordered before by the warp barrier)
            __syncwarp();
            if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneA + cj), "r"(ccount) : "memory");
            ccount = 0;
          }
          cj = h;
        }
#if OKC_R4H_HPRE
        const T5Pre pre = t5_pre(p, S, pb, h, rb);
        mbar_wait(S.hpf + bs, bph);
        t5_epi(p, S, ring, bs, pb, h, rb, pre);
#else
        mbar_wait(S.hpf + bs, bph);
        t5_epi(p, S, ring, bs, pb, h, rb);
#endif
        if (++bs == T5_NRB) { bs = 0; bph ^= 1u; }
        if (!pb && (++ccount == OKC_T5_CRED || k == nU - 1)) {
          __syncwarp();
          if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneA + cj), "r"(ccount) : "memory");
          ccount = 0;
        }
      }
    }
  }
#if OKC_T5_DYN
#pragma unroll 1
  for (;;) {  // tail units (phase B) in the order the consumers ran them; END stops
    mbar_wait(S.hpf + bs, bph);
    const uint32_t d = *reinterpret_cast<volatile const uint32_t*>(&S.hid[bs]);
    if (d == T5_END) break;
#if OKC_R4H_HPRE
    t5_epi(p, S, ring, bs, 1, (int)(d >> RB_B_LOG), (int)(d & (RB_B - 1)), t5_pre(p, S, 1, (int)(d >> RB_B_LOG), (int)(d & (RB_B - 1))));
#else
    t5_epi(p, S, ring, bs, 1, (int)(d >> RB_B_LOG), (int)(d & (RB_B - 1)));
#endif
    if (++bs == T5_NRB) { bs = 0; bph ^= 1u; }
  }
#endif
  if (lane == 0) R4HST(5);
#if !OKC_R4H_HFN
  __threadfence();
#endif
  if (lane == 0) R4HST(6);
  asm volatile("bar.sync 8, %0;\n" ::"n"(NT + 32) : "memory");
}
#else
__device__ __forceinline__ int wgs_G(const Smem& S) { (void)S; return (int)gridDim.x; }
#endif
__device__ void wgs_ranges_warp(const Params& p, Smem& S);  // below (OKC_T3_RNG: all 32 lanes)
#if OKC_R2C2_SLOTB
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G);  // below
#endif
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
#if OKC_R5B_JR == 3 && !OKC_T5_HYB
  {  // (R5-b JR 3) padded-row base of every job in xA / xB, scanned here (idle until the join) while the consumers run
     // route()'s position scatter: barrier 10 (warp 0 arrives after the job table), barrier 9 (the consumers sync before
     // the gather)
    asm volatile("bar.sync 10, 64;\n" ::: "memory");
    const int lane = TIDX & 31, nj = S.njF + S.njS;
    int carry = 0;
    for (int j0 = 0; j0 < nj; j0 += 32) {
      const int j = j0 + lane;
      const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;
      int incl = v;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += t; }
      if (j < nj) S.jrow[j] = carry + incl - v;
      carry += __shfl_sync(0xffffffffu, incl, 31);
    }
    if (lane == 0) S.jrow[nj] = carry;
    asm volatile("bar.arrive 9, %0;\n" ::"n"(NT + 32) : "memory");
  }
#endif
#if OKC_R5B_XPR && !OKC_T5_HYB
  {  // (R5-b XPR) this CTA's share of the gather's x rows into L2 (tokens c + G k, one lane per token)
    const int lane = TIDX & 31, G = (int)gridDim.x;
#pragma unroll 1
    for (int t = (int)blockIdx.x + lane * G; t < p.M; t += 32 * G) {
      const int4 a = __ldg(reinterpret_cast<const int4*>(p.topk_ids) + 2 * t), b = __ldg(reinterpret_cast<const int4*>(p.topk_ids) + 2 * t + 1);
      const unsigned n = (unsigned)p.nloc;
      const bool loc = (unsigned)(a.x - p.lo) < n || (unsigned)(a.y - p.lo) < n || (unsigned)(a.z - p.lo) < n || (unsigned)(a.w - p.lo) < n
                    || (unsigned)(b.x - p.lo) < n || (unsigned)(b.y - p.lo) < n || (unsigned)(b.z - p.lo) < n || (unsigned)(b.w - p.lo) < n;
      if (loc) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p.x + (size_t)t * HD), "r"(HD * 2) : "memory");
    }
  }
#endif
#if OKC_T5_HYB && OKC_T5_EARLY
  asm volatile("bar.sync 10, %0;\n" ::"n"(NT + 64) : "memory");  // the class split and the ranges are ready
  if ((int)blockIdx.x >= S.hybG) {  // skinny CTA: no gather to wait for; join barrier 2 without waiting
    asm volatile("bar.arrive 2, %0;\n" ::"n"(NTL) : "memory");
    if ((TIDX & 31) == 0) t5_wproducer(p, S, ring);
    return;
  }
#endif
#if OKC_T5_HYB && OKC_R4H_SKE && OKC_R4H_PW
  {  // (R4-H PW) dry run of the skinny issue path (fake Smem after the HSN tables, fake ring slot at the ring's end)
    constexpr int PWF = ((T5_HSN + HD * 2 + 256 + 1023) / 1024) * 1024, PWR = WGS_NS * UNIT_BYTES + WGS_NX * WGS_XS - T5_UB;
    static_assert(PWF + (int)sizeof(Smem) <= PWR && PWR >= 69632 + 0, "R4-H PW: fake Smem / fake slot room");
    Smem& F = *reinterpret_cast<Smem*>(ring + PWF);
    if ((TIDX & 31) == 0) {
      for (int k = 0; k < 8; ++k) F.hr[k] = 0;
      F.hr[0] = 1 + (int)p.zero; F.hj = 0; F.hgs = 1; F.hE[0] = 0; F.hpool0 = 0; F.hpooln = 0;
      for (int k = 0; k < T5_NS; ++k) { mbar_init(F.bars + T5_BF + k, 1); mbar_init(F.bars + T5_BE + k, NW); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      t5_wproducer(p, F, ring + PWR - 0 * T5_UB);
      mbar_wait(F.bars + T5_BF + 0, 0u);  // the fake unit landed (and the END arrive completed slot 1)
    }
    __syncwarp();
  }
#endif
#if OKC_T5_HYB && OKC_R4H_SKE
  asm volatile("bar.sync 9, %0;\n" ::"n"(R4H_SKEN) : "memory");  // (R4-H SKE) the x producer's class split and ranges
  if ((int)blockIdx.x >= S.hybG) {  // skinny CTA: stream now, while the consumers gather (they reach barrier 2 later)
    asm volatile("bar.arrive 2, %0;\n" ::"n"(NTL) : "memory");
    if ((TIDX & 31) == 0) t5_wproducer(p, S, ring);
    return;
  }
#endif
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((TIDX & 31) != 0) return;
#if OKC_T5_HYB
  if ((int)blockIdx.x >= S.hybG) { t5_wproducer(p, S, ring); return; }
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
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
#if OKC_T3_WSTAG
      if (n == OKC_T3_WSTAG) wgs_wait(S.bars + BW_F + 0, 0u, 0);  // the start's stage 0 landed first
#endif
#if OKC_R5B_ST
      if (n == 0) R5BS(8);
#endif
      uint64_t* bar = S.bars + BW_F + ws;
      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
    }
  }
#if OKC_T5_HYB && OKC_T5_DYN && OKC_T5_DYNW
  t5_claim(p, S, ring, ws, wph, n);
#endif
}
// x producer: one bulk copy per stage (lane 0): the job's x slice for the stage is contiguous in xA (phase A, written
// by every CTA's gather pass at the start) or xB (phase B, written by the phase-A epilogues), N_pad x 512 B
constexpr int WGS_XROWS = EMAX + 8 * JMAX;  // padded rows of all jobs, upper bound
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the
  // stage ranges while the consumers gather phase A's x
#if OKC_R4H_RW && OKC_R4H_RW != 3 && OKC_T3_RNG
  {  // (R4-H RW) dry run of the range code on a fake Smem over the idle ring (nothing reads the ring before the join;
     // the gather writes global memory only): one WGS job of 9 tokens, one skinny job
    static_assert(sizeof(Smem) <= WGS_NS * UNIT_BYTES + WGS_NX * WGS_XS, "R4-H RW: the fake Smem fits the ring");
    Smem& F = *reinterpret_cast<Smem*>(ring);
    if ((TIDX & 31) == 0) {
      F.njF = 0; F.njS = 1; F.jC[0] = 9 + (int)p.zero;
#if OKC_T5_HYB
      F.nH = OKC_R4H_RW == 2 ? 32 : 1;  // (RW 2: most CTAs fall in the fake skinny class: no stage search in the dry run)
#endif
#if OKC_T3_SMALLB
      F.t3pbt = WGS_PB;
#endif
    }
    __syncwarp();
    wgs_ranges_warp(p, F);
    // (M3e1) the fake Smem was written through the generic proxy over weight slot 0, which the weights producer's TMA
    // (async proxy) overwrites after the join: order the generic writes before any later async-proxy access
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
  }
#endif
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  if ((TIDX & 31) == 0) R4HSS(5);
  if ((TIDX & 31) == 0) R5BS(5);
#if OKC_T3_SMALLB
#if OKC_R5B_TBM
  if ((TIDX & 31) == 0) {  // (R5-b TBM) before the ranges / the join
    S.t3pbt = p.M <= OKC_T3_SMALLB ? WGS_PB2 : p.M >= OKC_R5B_TBM ? R5B_PBL : WGS_PB;
    S.r5pat = p.M >= OKC_R5B_TBM ? R5B_PAL : WGS_PA;
  }
#else
  if ((TIDX & 31) == 0) S.t3pbt = p.M <= OKC_T3_SMALLB ? WGS_PB2 : WGS_PB;  // before the ranges / the join
#endif
  __syncwarp();
#endif
#if OKC_T3_RNG
  wgs_ranges_warp(p, S);
#else
  if ((TIDX & 31) == 0) wgs_ranges(p, S);
#endif
  __syncwarp();
  if ((TIDX & 31) == 0) R4HSS(1);
  if ((TIDX & 31) == 0) R5BS(1);
#if OKC_T5_HYB && OKC_T5_EARLY
  asm volatile("bar.arrive 10, %0;\n" ::"n"(NT + 64) : "memory");  // the class split and the ranges are ready
#endif
#if OKC_T5_HYB && OKC_R4H_SKE
  asm volatile("bar.arrive 9, %0;\n" ::"n"(R4H_SKEN) : "memory");  // (R4-H SKE) the class split and ranges are ready
#endif
#if OKC_R5B_XA && !OKC_T5_HYB
  asm volatile("bar.arrive 2, %0;\n" ::"n"(NTL) : "memory");  // (R5-b XA) the ranges are ready; no wait for the gather
#else
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
#endif
  if ((TIDX & 31) == 0) R4HSS(6);
  if ((TIDX & 31) == 0) R5BS(6);
  if ((TIDX & 31) != 0) return;
#if OKC_T5_HYB && OKC_R4H_XPF
  if ((int)blockIdx.x >= S.hybG) {  // (R4-H XPF) skinny CTA: doneA of each static phase-B segment's job, in order
    if ((OKC_R4H_XPF & 3) == 2) return;  // (XPF 2: phase-A segments only)
    // (XPF 3: no global polls before the consumers start phase B: 120 CTAs polling one doneA line for a whole phase A
    // load that L2 slice)
    if ((OKC_R4H_XPF & 3) == 3) { while (ld_acquire_cta_s(&S.hjb) == 0) __nanosleep(512); }
    const int nU = S.hr[4];
    int k = 0, i = 0, hp = -1;
#pragma unroll 1
    while (k < nU) {
      const int v = t5_v(S, 1, k), h = v >> RB_B_LOG;
      k = t5_seg_end(S, 1, k, v);
      if (h != hp) { while (ld_acquire(p.doneA + h) < RB_A) __nanosleep((OKC_R4H_XPF & 3) == 3 ? 512 : 128); }  // (same job: done)
      hp = h;
      st_release_cta_s(&S.hjr, ++i);
    }
    return;
  }
#endif
  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;
  int xs = 0, n = 0;
  uint32_t xph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
#if OKC_R2C2_SLOTB
    // the phase-B split segment at g0's slot, written before the first phase-B arrive.expect_tx (release): the
    // consumers read it after that segment's stage waits (acquire), at the segment end
    if (pb) S.r2slot1 = (g0 & 15) ? wgs_cta_of(S, 1, (g0 >> 4) << 4, wgs_G(S)) : (int)blockIdx.x;
#endif
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = xsrc;
#if OKC_R2C1_G8
    int curq = -1;  // (R2c1 G8) the quarter of the job whose readiness was last checked
#endif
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
#if OKC_R2C1_G8
        curq = -1;  // (R2c1 G8: the readiness is per quarter, checked below for every stage)
#else
        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }  // every row gathered
#endif
      }
#if OKC_R2C1_G8
      if (!pb && (st >> 2) != curq) {  // R2c1 G8: every n8 group of this quarter of the job is gathered
        curq = st >> 2;
        const int need = npad >> 3;
#if OKC_R5B_XP
        r5b_wait_ge(p.xready + 4 * j + curq, need);
#else
        while (ld_acquire(p.xready + 4 * j + curq) < need) __nanosleep(32);
#endif
      }
#endif
      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
#if OKC_R5B_XP
      if (pb && !(OKC_WGSX & 8)) r5b_wait_ge(p.doneAs + j * 16 + st, 8);
#else
      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }
#endif
#if OKC_R5B_ST
      if (n == 0) R5BS(7);
      if (n == WGS_NX) R5BS(15);
#endif
      uint64_t* bar = S.bars + BX_F + xs;
      const uint32_t bytes = (uint32_t)npad * 512u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
}
#if OKC_R2C1_G8
// R2c1 G8 gather (all consumer threads, after routing and the jrow scan): units u = 4 (global n8 group) + quarter, a
// contiguous share per CTA. Per unit 1024 chunks of 16 B (4 stages x 32 k8 groups x 8 rows), 2 per thread: chunk c =
// (stage-in-quarter c >> 8, G (c >> 3) & 31, row c & 7), so a warp covers 4 whole lines of xA. Loads of up to 2 units
// are batched before their stores; then one fence + relaxed reds (tid 0) count the units into xready[4 j + q].
__device__ __forceinline__ void r2c1_g8_gather(const Params& p, Smem& S) {
  const int tid = TIDX, nj = S.njF + S.njS;
  const int U = S.jrow[nj] >> 1;  // (padded rows / 8) n8 groups x 4 quarters
#if OKC_T5_HYB && OKC_R4H_SKE >= 2
  const int GG = S.hybG;  // (R4-H SKE 2) only the WGS CTAs [0, hybG) gather (the skinny jobs' rows are not in xA)
  if ((int)blockIdx.x >= GG) return;  // (uniform per CTA)
  const float rG = __fdividef(1.f, (float)GG);
  const int u0 = muldiv_g(U, blockIdx.x, GG, rG), u1 = muldiv_g(U, blockIdx.x + 1, GG, rG);
#else
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int u0 = muldiv_g(U, blockIdx.x, gridDim.x, rG), u1 = muldiv_g(U, blockIdx.x + 1, gridDim.x, rG);
#endif
  const int r8 = tid & 7, G = (tid >> 3) & 31, sq0 = tid >> 8;  // chunk k & 1: stage-in-quarter sq0 + 2 (k & 1)
  const int bg = 8 * ((G >> 1) & 3) + 2 * (G >> 3) + (G & 1);  // KPERM3: the first bf16 pair of k8 group G
#if OKC_R5B_GJ
  int j0 = 0;  // (R5-b GJ) the job of unit u0: the last j with (jrow[j] >> 3) <= u0 >> 2 (jrow strictly increasing)
  {
    int hi = nj;
#pragma unroll 1
    while (hi - j0 > 1) { const int mid = (j0 + hi) >> 1; if ((S.jrow[mid] >> 3) <= (u0 >> 2)) j0 = mid; else hi = mid; }
  }
  int j = j0;
#else
  int j = 0;
#endif
#if OKC_R5B_GC && !OKC_T5_HYB
  // (R5-b GC) staging in the dynamic ring (idle until the join): [2 units][32 row-stages (sq * 8 + r8)][132 words]
  constexpr int GC_RS = 132;
  static_assert(2 * 32 * GC_RS * 4 <= WGS_NS * UNIT_BYTES + WGS_NX * WGS_XS, "R5-b GC: staging fits the ring");
  uint32_t* gst = reinterpret_cast<uint32_t*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  int jl = j;  // (the loads' own job cursor: units ub, ub + 1 in order)
#pragma unroll 1
  for (int ub = u0; ub < u1; ub += 2) {
    if (ub > u0) CTA_SYNC();  // the previous pair's staging was read
    {  // coalesced loads: q = tid + 512 m: unit ub + (m >> 1), row-stage (q >> 5) & 31, 16 B piece q & 31
      uint4 lv[4];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const int u = ub + (m >> 1), rs = ((tid + 512 * m) >> 5) & 31, w4 = tid & 31;
        lv[m] = make_uint4(0u, 0u, 0u, 0u);
        if (u < u1) {
          const int gi = u >> 2;
          while ((S.jrow[jl + 1] >> 3) <= gi) ++jl;
          const int n8 = gi - (S.jrow[jl] >> 3), cnt = S.jC[jl], r = n8 * 8 + (rs & 7), st = 4 * (u & 3) + (rs >> 3);
          if (r < cnt) lv[m] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[jl] + r] >> 3) * HD + st * 256) + w4);
        }
      }
#pragma unroll
      for (int m = 0; m < 4; ++m)
        *reinterpret_cast<uint4*>(gst + ((m >> 1) * 32 + (((tid + 512 * m) >> 5) & 31)) * GC_RS + 4 * (tid & 31)) = lv[m];
    }
    CTA_SYNC();
    uint4 v[4];
    uint4* d[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int u = ub + (k >> 1), sq = sq0 + 2 * (k & 1), st = 4 * (u & 3) + sq;
      d[k] = nullptr;
      v[k] = make_uint4(0u, 0u, 0u, 0u);
      if (u < u1) {
        const int gi = u >> 2;
        while ((S.jrow[j + 1] >> 3) <= gi) ++j;
        const int n8 = gi - (S.jrow[j] >> 3), cnt = S.jC[j], ntt = (cnt + 7) >> 3;
        d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + (((st * ntt + n8) * 32 + G) * 8 + r8);
        const uint32_t* w = gst + ((k >> 1) * 32 + sq * 8 + r8) * GC_RS + bg;  // (padding rows: zeros were staged)
        v[k] = make_uint4(w[0], w[32], w[64], w[96]);
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (d[k]) *d[k] = v[k];
  }
#else
#pragma unroll 1
  for (int ub = u0; ub < u1; ub += 2) {
    uint4 v[4];
    uint4* d[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int u = ub + (k >> 1), st = 4 * (u & 3) + sq0 + 2 * (k & 1);
      d[k] = nullptr;
      v[k] = make_uint4(0u, 0u, 0u, 0u);
      if (u < u1) {
        const int gi = u >> 2;
        while ((S.jrow[j + 1] >> 3) <= gi) ++j;
        const int n8 = gi - (S.jrow[j] >> 3), cnt = S.jC[j], ntt = (cnt + 7) >> 3, r = n8 * 8 + r8;
        d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + (((st * ntt + n8) * 32 + G) * 8 + r8);
        if (r < cnt) {
          const unsigned* xs32 = reinterpret_cast<const unsigned*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD + st * 256) + bg;
          v[k] = make_uint4(__ldg(xs32), __ldg(xs32 + 32), __ldg(xs32 + 64), __ldg(xs32 + 96));
        }
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (d[k]) *d[k] = v[k];
  }
#endif
  if (tid == 0) R5BS(19);
  CTA_SYNC();
  if (tid == 0) R5BS(20);
  if (tid == 0 && u1 > u0) {  // release: one fence (cumulative over the CTA barrier), then relaxed reds per unit
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    R5BS(21);
#if OKC_R5B_GJ
    int jj = j0;
#else
    int jj = 0;
#endif
    for (int u = u0; u < u1; ++u) {
      while ((S.jrow[jj + 1] >> 3) <= (u >> 2)) ++jj;
      asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.xready + 4 * jj + (u & 3)), "r"(1) : "memory");
    }
  }
}
#else
// phase A's x gather (all consumer threads of every CTA, once, at the start): this CTA's share of the jobs' padded rows
// copied into xA's per-stage wgmma layout, then counted into xready (padding rows are counted, not written)
__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = TIDX, nj = S.njF + S.njS;
  const int R = S.jrow[nj];  // R * G < 2^24: exact float muldiv, no divide routine
#if OKC_T5_HYB && OKC_T5_EARLY
  const int GG = wgs_G(S);  // only the WGS CTAs gather (the skinny CTAs read their x rows directly)
#else
  const int GG = gridDim.x;
#endif
  const float rG = __fdividef(1.f, (float)GG);
  const int q0 = muldiv_g(R, blockIdx.x, GG, rG), q1 = muldiv_g(R, blockIdx.x + 1, GG, rG);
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
#endif  // OKC_R2C1_G8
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
#if OKC_T3_XBPACK
    {
      const float gsc = p.gsA[e] * TWO62;
      float v[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
        v[h] = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
      }
      // lane (g, t) holds (token 2t, col g) and (token 2t+1, col g); pair (g, g^1) = lanes l, l^4: the even g writes
      // token 2t, cols g, g+1; the odd g writes token 2t+1, cols g-1, g (one full-sector store per 8 x 8 block)
      const bool odd = (g & 1) != 0;
      const float recv = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
      const float lo = odd ? recv : v[0], hi = odd ? v[1] : recv;
      const int row = 2 * t + (odd ? 1 : 0), tk = nt * 8 + row, c0 = col & ~1;
      if (tk < cnt) {
        __nv_bfloat162 pk = __floats2bfloat162_rn(probe_q(lo), probe_q(hi));
        __nv_bfloat16* dst = p.xB + (size_t)S.jrow[j] * HD + (c0 & 7)
                             + (size_t)((((c0 >> 8) * ntt + (tk >> 3)) * 32 + ((c0 & 255) >> 3)) * 64 + (tk & 7) * 8);
        asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(dst), "r"(*reinterpret_cast<uint32_t*>(&pk)),
                     "l"(0x14F0000000000000ull) : "memory");
      }
      return;
    }
#endif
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
#if OKC_T9_SS || OKC_T9_YBF16
    // T9: y rows plus each route's sum of squares: the lane's two rows per token, summed over the 8 row groups g
    // (xor shuffles), then one red.add per warp, n-tile and token into this launch's ss copy (zeroed by the last
    // launch). Each (route, row) is stored by exactly one epilogue (whole unit or stream-K finisher).
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
    const float gsc = p.gsB[e] * TWO62;
    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
    float sq[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      float v0 = d4[h] * w0, v1 = d4[2 + h] * w1;
      const __nv_bfloat16 b0 = __float2bfloat16(v0), b1 = __float2bfloat16(v1);
      sq[h] = tk < cnt ? v0 * v0 + v1 * v1 : 0.f;  // (padded token columns of the wgmma tile are not data)
      (void)sq[h];
      if (OKC_T9_NOYST ? (tk < cnt && v0 == 1234.5f) : tk < cnt) {  // (dev NOYST: no y stores, wrong results)
        __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(p.ybuf);
        st_keep_bf16(yb + ((size_t)(jst + tk) * HD + n0), b0);
        st_keep_bf16(yb + ((size_t)(jst + tk) * HD + n0 + 8), b1);
      }
    }
#else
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
#if OKC_T3_RELK
  if (pd.kind == 6) {
    // publish whole units pd.u - pd.nst + 1 .. pd.u: one fence (cumulative over the warpgroup's stores of all of them,
    // ordered by the bar.sync above), then relaxed reds = release patterns; a phase-B stage's two units add 2 at once
    if (wt == 0) {
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
      for (int v = pd.u - pd.nst + 1; v <= pd.u; ++v) {
        const int two = (!(v & 1) && v + 1 <= pd.u) ? 2 : 1;
        asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + (v >> 5) * 16 + ((v & 31) >> 1)), "r"(two) : "memory");
        v += two - 1;
      }
    }
    pd.kind = 0;
    return;
  }
#endif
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
#if !OKC_R2C2_NOFENCE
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
#if !OKC_T3_ZLATE
        *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
#endif
        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
        wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
      }
  }
#if !OKC_T3_ZLATE
  if (wt == 0) *fc = 0;
#endif
  if (!PB) {
    asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
  }
#if OKC_T3_ZLATE
  // the read-back slot is consumed: zero it for the next launch (fire-and-forget, behind the release)
  for (int nt = 0; nt < ntt; ++nt) *reinterpret_cast<float4*>(fb + nt * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
  if (wt == 0) *fc = 0;
#endif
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
#if OKC_T4_SC8U
  const uint32_t t4kor = 0x70007000u + (OKC_T4_KIMM ? 0u : p.zero), t4k28 = 0x10000000u + p.zero;  // see SC8U_G0
#endif
#if OKC_T4_SC6
  const uint32_t t4k4 = 4u + p.zero;  // opaque: the split pair's shift stays an IMAD
#endif
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);
  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)
  // k16 steps per commit group: the whole function shares one register budget (96 at 544 threads) and ptxas
  // serializes every wgmma if any pipeline does not fit (C7512), so the wide-N variants commit 2 steps at a time
  constexpr int GS = OKC_WGSGS;
  uint32_t af[2][GS][4];
#if OKC_R3W
  if constexpr (!PB) {  // phase A
  // R3-W: the same stage body with less per-stage vector bookkeeping (phase A: slot base in LDS [R + UR + imm], unconditional x release, rotated SC6 pair word). The weight and x rings
  // share the slot index and the fill parity (WGS_NS == WGS_NX).
  static_assert(WGS_NS == WGS_NX, "R3W: the weight and x rings share the slot index and parity");
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  uint32_t xrel = 0;  // shared address of the previous stage's x-empty barrier (set by every stage, phi-carried)
  const uint32_t ring_s = smem_u32(ring);
  const uint32_t lo_c = (uint32_t)(wg * WGS_PIECE + (wp * 32 + lane) * 16);  // + 2048 per load group
#if OKC_T4_SC6
  const uint32_t lo_a = (uint32_t)(wg * WGS_PIECE + 8192 + wp * 192 + lane * 4);
  // R3-W BLAY: lane L's pair word is word (L >> 3) * 4 + ((L >> 2) & 1) * 2 + (L & 1) (lanes L, L + 2 share it), its
  // bytes stored rotated right by 4 (L & 7) = lo_a & 31: the rotation amount is lo_a itself (no extra register)
  const uint32_t lo_b = (uint32_t)(wg * WGS_PIECE + 8192 + wp * 192 + 128 + ((lane >> 3) * 4 + ((lane >> 2) & 1) * 2 + (lane & 1)) * 4);
#else
  const uint32_t lo_s = (uint32_t)(wg * WGS_PIECE + 8192 + (wp * 32 + lane) * 8);
#endif
  const int seq_end = seq + (s1 - s0);
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS;  // (== seq % WGS_NX)
    const uint32_t wph = (uint32_t)(seq / WGS_NS) & 1u;
    wgs_wait(S.bars + BW_F + ws, wph, 3000000);
    const uint32_t sb = ring_s + (uint32_t)ws * (uint32_t)UNIT_BYTES;  // uniform
#define R3W_CODES(LG) r3w_lds128(sb + lo_c + (uint32_t)((LG) * 2048))
    wgs_wait(S.bars + BX_F + ws, wph, 4000000);
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(ws * (WGS_XS >> 4));
    // codes and scales one 4-step group at a time (fewer live registers)
    uint4 cwn = R3W_CODES(0);
    // KPERM3: K is permuted inside the stage so that step j of every load group is scale block 4 t + j for this lane:
    // the 4 scale pairs ([j][h] bytes) come from one 8-byte load per stage and are built once per stage
#if OKC_T4_SC6
    // T4 SC6: per warp [lane][A] then [pair word][B] (192 B). A = steps 0 (bits 4..9 | 20..25), 1 (10..15 | 26..31) +
    // step 2's low nibbles (0..3 | 16..19); a B byte = step 3 (bits 0..5) + step 2's top 2 bits (6..7), R3-W layout below
    const uint32_t t4sa = r3w_lds32(sb + lo_a);
    const uint32_t t4sw = r3w_lds32(sb + lo_b);
    // R3-W: one rotation puts this lane's two bytes of its pair word at bits 4..11 | 20..27 (the packer stores them
    // rotated right by 4 (lane & 7)): step 3 is in place, step 2's top bits (byte bits 6..7) sit at 10..11 | 26..27
    const uint32_t t4sb = __funnelshift_l(t4sw, t4sw, lo_a);  // shf.l.wrap: lo_a & 31 = 4 (lane & 7)
#else
    const uint2 scs = r3w_lds64(sb + lo_s);
#endif
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
#if !OKC_T4_SC6
      const uint2 scg = scs;
#endif
      if (lg < 3) {
        cwn = R3W_CODES(lg + 1);
#if OKC_M3B_HARDW
      } else if (lane == (int)(cwg.x & p.zero)) {
#else
      } else if (lane == 0) {
#endif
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
#if OKC_PD_WDQ6
          dq4l2(q, r0, r1, r2, r3);  // pubdiff: WGS copy in layout L2
#else
          dq4(q, r0, r1, r2, r3);
#endif
          // scales stored [j][h] (rows g, g+8 of step j side by side): one PRMT + one IMAD build both rows' scales in
          // one bf16x2, and the multiplies broadcast its halves (HMUL2 .H0_H0 / .H1_H1): 2 instructions per k16 fewer
#if OKC_T4_SC6
          const uint32_t sgp = js == 0 ? ((t4sa & 0x03F003F0u) | t4kor)
                             : js == 1 ? (((t4sa >> 6) & 0x03F003F0u) | t4kor)
                             : js == 2 ? (((t4sa * 16u) & 0x00F000F0u) | (((t4sb >> 2) & 0x03000300u) | t4kor))
                                       : ((t4sb & 0x03F003F0u) | t4kor);
#elif OKC_T4_SC8U
          // T4 SC8U: the stage's 8 scale bytes per lane are [j >> 1][h][j & 1] (KPERM3 otherwise unchanged): step js's
          // (s_g, s_g8) pair is G0 / G1 of word js >> 1
          const uint32_t sw = js < 2 ? scg.x : scg.y;
          const uint32_t sgp = (js & 1) ? SC8U_G1(sw, t4k28, t4kor) : SC8U_G0(sw, k16c, t4kor);
#elif OKC_T4_WGSLUT
          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 16u;
          const uint32_t sgp = __byte_perm(S.lut[(sw >> sb) & 0xFFu], S.lut[(sw >> (sb + 8u)) & 0xFFu], 0x5410u);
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
          if constexpr (!FIRST) {  // the previous stage's last group just retired: its x slot is free
            if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(xrel) : "memory");
          }
        }
        // the previous segment's deferred work, behind group OKC_WGSFCI of the first stage (scout: CI 3 lets this WG's
        // own red.adds / epilogue stores drain a little longer before the count / release atomics: +0.5-1%)
        if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);
      }
    }
#undef R3W_CODES
    xrel = smem_u32(S.bars + BX_E + ws);  // released by the next stage (or the segment end)
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  while (seq != seq_end) stage(std::false_type{});
  wg_wait<0>();
  if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(xrel) : "memory");
  } else {  // phase B (the per-lane offsets of phase A's addressing spill at its flush peak)
  // R3-W: the same stage body with less per-stage vector bookkeeping (phase B: unconditional x release, rotated SC6 pair word). The weight and x rings
  // share the slot index and the fill parity (WGS_NS == WGS_NX).
  static_assert(WGS_NS == WGS_NX, "R3W: the weight and x rings share the slot index and parity");
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  uint32_t xrel = 0;  // shared address of the previous stage's x-empty barrier (set by every stage, phi-carried)
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
  const int seq_end = seq + (s1 - s0);
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS;  // (== seq % WGS_NX)
    const uint32_t wph = (uint32_t)(seq / WGS_NS) & 1u;
    wgs_wait(S.bars + BW_F + ws, wph, 3000000);
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
#define R3W_CODES(LG) (*reinterpret_cast<const uint4*>(pc + (((LG) * 4 + wp) * 32 + lane) * 16))
    wgs_wait(S.bars + BX_F + ws, wph, 4000000);
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(ws * (WGS_XS >> 4));
    // codes and scales one 4-step group at a time (fewer live registers)
    uint4 cwn = R3W_CODES(0);
    // KPERM3: K is permuted inside the stage so that step j of every load group is scale block 4 t + j for this lane:
    // the 4 scale pairs ([j][h] bytes) come from one 8-byte load per stage and are built once per stage
#if OKC_T4_SC6
    // T4 SC6: per warp [lane][A] then [pair word][B] (192 B). A = steps 0 (bits 4..9 | 20..25), 1 (10..15 | 26..31) +
    // step 2's low nibbles (0..3 | 16..19); a B byte = step 3 (bits 0..5) + step 2's top 2 bits (6..7), R3-W layout below
    const uint32_t t4sa = *reinterpret_cast<const uint32_t*>(pc + 8192 + wp * 192 + lane * 4);
    const uint32_t t4sw = *reinterpret_cast<const uint32_t*>(pc + 8192 + wp * 192 + 128 + ((lane >> 3) * 4 + ((lane >> 2) & 1) * 2 + (lane & 1)) * 4);
    // R3-W: one rotation puts this lane's two bytes of its pair word at bits 4..11 | 20..27 (the packer stores them
    // rotated right by 4 (lane & 7)): step 3 is in place, step 2's top bits (byte bits 6..7) sit at 10..11 | 26..27
    const uint32_t t4sb = __funnelshift_l(t4sw, t4sw, (uint32_t)lane * 4u);
#else
    const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#endif
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
#if !OKC_T4_SC6
      const uint2 scg = scs;
#endif
      if (lg < 3) {
        cwn = R3W_CODES(lg + 1);
#if OKC_M3B_HARDW
      } else if (lane == (int)(cwg.x & p.zero)) {
#else
      } else if (lane == 0) {
#endif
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
#if OKC_PD_WDQ6
          dq4l2(q, r0, r1, r2, r3);  // pubdiff: WGS copy in layout L2
#else
          dq4(q, r0, r1, r2, r3);
#endif
          // scales stored [j][h] (rows g, g+8 of step j side by side): one PRMT + one IMAD build both rows' scales in
          // one bf16x2, and the multiplies broadcast its halves (HMUL2 .H0_H0 / .H1_H1): 2 instructions per k16 fewer
#if OKC_T4_SC6
          const uint32_t sgp = js == 0 ? ((t4sa & 0x03F003F0u) | t4kor)
                             : js == 1 ? (((t4sa >> 6) & 0x03F003F0u) | t4kor)
                             : js == 2 ? (((t4sa * 16u) & 0x00F000F0u) | (((t4sb >> 2) & 0x03000300u) | t4kor))
                                       : ((t4sb & 0x03F003F0u) | t4kor);
#elif OKC_T4_SC8U
          // T4 SC8U: the stage's 8 scale bytes per lane are [j >> 1][h][j & 1] (KPERM3 otherwise unchanged): step js's
          // (s_g, s_g8) pair is G0 / G1 of word js >> 1
          const uint32_t sw = js < 2 ? scg.x : scg.y;
          const uint32_t sgp = (js & 1) ? SC8U_G1(sw, t4k28, t4kor) : SC8U_G0(sw, k16c, t4kor);
#elif OKC_T4_WGSLUT
          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 16u;
          const uint32_t sgp = __byte_perm(S.lut[(sw >> sb) & 0xFFu], S.lut[(sw >> (sb + 8u)) & 0xFFu], 0x5410u);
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
          if constexpr (!FIRST) {  // the previous stage's last group just retired: its x slot is free
            if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(xrel) : "memory");
          }
        }
        // the previous segment's deferred work, behind group OKC_WGSFCI of the first stage (scout: CI 3 lets this WG's
        // own red.adds / epilogue stores drain a little longer before the count / release atomics: +0.5-1%)
        if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);
      }
    }
#undef R3W_CODES
    xrel = smem_u32(S.bars + BX_E + ws);  // released by the next stage (or the segment end)
    ++seq;
  };
  stage(std::true_type{});
#pragma unroll 1
  while (seq != seq_end) stage(std::false_type{});
  wg_wait<0>();
  if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(xrel) : "memory");
  }
#else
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
#if OKC_T4_SC6
    // T4 SC6: per warp [lane][A] then [lane pair][B] (192 B). A = steps 0 (bits 4..9 | 20..25), 1 (10..15 | 26..31) +
    // step 2's low nibbles (0..3 | 16..19); B bytes p | 2 + p (lane parity p) = step 3 (bits 0..5) + step 2's top 2 bits
    // (6..7), so after >> 8p step 3 aligns with one IMAD.SHL and step 2 is a split pair
    const uint32_t t4sa = *reinterpret_cast<const uint32_t*>(pc + 8192 + wp * 192 + lane * 4);
    const uint32_t t4sb = *reinterpret_cast<const uint32_t*>(pc + 8192 + wp * 192 + 128 + (lane >> 1) * 4) >> ((lane & 1) * 8);
#else
    const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);
#endif
#pragma unroll
    for (int lg = 0; lg < 4; ++lg) {
      const uint4 cwg = cwn;
#if !OKC_T4_SC6
      const uint2 scg = scs;
#endif
      if (lg < 3) {
        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);
#if OKC_M3B_HARDW  // (merge M3b) free the slot once its last code load (cwg = the 4th) has landed (scales: used at lg 0)
      } else if (lane == (int)(cwg.x & p.zero)) {
#else
      } else if (lane == 0) {
#endif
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
#if OKC_PD_WDQ6
          dq4l2(q, r0, r1, r2, r3);  // pubdiff: WGS copy in layout L2
#else
          dq4(q, r0, r1, r2, r3);
#endif
          // scales stored [j][h] (rows g, g+8 of step j side by side): one PRMT + one IMAD build both rows' scales in
          // one bf16x2, and the multiplies broadcast its halves (HMUL2 .H0_H0 / .H1_H1): 2 instructions per k16 fewer
#if OKC_T4_SC6
          const uint32_t sgp = js == 0 ? ((t4sa & 0x03F003F0u) | t4kor)
                             : js == 1 ? (((t4sa >> 6) & 0x03F003F0u) | t4kor)
                             : js == 2 ? (((((t4sa * k16c) & 0x00F000F0u) | ((t4sb * t4k4) & ~0x00F000F0u)) & 0x03F003F0u) | t4kor)
                                       : (((t4sb * k16c) & 0x03F003F0u) | t4kor);
#elif OKC_T4_SC8U
          // T4 SC8U: the stage's 8 scale bytes per lane are [j >> 1][h][j & 1] (KPERM3 otherwise unchanged): step js's
          // (s_g, s_g8) pair is G0 / G1 of word js >> 1
          const uint32_t sw = js < 2 ? scg.x : scg.y;
          const uint32_t sgp = (js & 1) ? SC8U_G1(sw, t4k28, t4kor) : SC8U_G0(sw, k16c, t4kor);
#elif OKC_T4_WGSLUT
          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 16u;
          const uint32_t sgp = __byte_perm(S.lut[(sw >> sb) & 0xFFu], S.lut[(sw >> (sb + 8u)) & 0xFFu], 0x5410u);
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
#endif
  if (OKC_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }
#if OKC_R2C2_SLOTB
  if (PB && slot == -2) slot = *reinterpret_cast<volatile const int*>(&S.r2slot1);  // (after the stage waits)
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
#if OKC_R2C2_SLOTB
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : PB ? -2 : wgs_cta_of(S, PB, u << 4, wgs_G(S)));
#else
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, wgs_G(S)));
#endif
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
#if OKC_T3_RELK
    // whole phase-A unit u just finished (pd.kind 1): it is whole unit k of this CTA's range (whole units start at
    // g0 rounded up to 16 and run in order in [g0, sp) / [g0, g1)); publish every K units and at the last one
    if (!PB && pd.kind == 1) {
      const int a0 = S.wgr[0], a1 = S.wgr[1], sp = wgs_split(0, a0, a1);
      const int w0 = (a0 + 15) & ~15, we = (sp > a0 ? sp : a1) & ~15;   // whole units: [w0, we)
      const int k = (gs - w0) >> 4, nw = (we - w0) >> 4;
      const bool last = k == nw - 1;
#if OKC_R2C2_ROFF
      // R2c2 ROFF: hand the group to the release warp right after its last epilogue stores (no bar.sync, no fence here)
      if (last || (k % OKC_T3_RELK) == OKC_T3_RELK - 1) asm volatile("bar.arrive %0, 160;\n" ::"r"(11 + (WARP_IDX(TIDX) >> 2)) : "memory");
      pd.kind = 0;
#else
      if (last || (k % OKC_T3_RELK) == OKC_T3_RELK - 1) pd = WgsPend{6, u, -1, last ? (k % OKC_T3_RELK) + 1 : OKC_T3_RELK};
      else pd.kind = 0;
#endif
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
    accB += (uint32_t)wgs_costS(S, 1, S.jC[j]) << 8;
  }
  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;
  S.wtot = acc; S.wtotB = accB;
}
// stage at cost position x (phase pb), the stage whose cost interval holds x
__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;  // job: last j with prefix(j) <= x
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)wgs_costS(S, pb, S.jC[lo]);
  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  if (nj == 0) { g0 = g1 = 0; return; }  // robust fix: no local pair -> no stages (else reads a job that does not exist)
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}
// this CTA's stage ranges (stream-K over 256-row units x 16 stages), one thread: the producers stream the same
#if OKC_T5_HYB
// class split by cost over both phases: WGS CTAs [0, Gw) (stream-K over Gw), skinny CTAs [Gw, G) (contiguous unit
// ranges); identical in every CTA (same inputs, same float ops). One thread; needs S.wtot / S.wtotB. Zeroes the WGS
// ranges and sets this CTA's skinny ranges; returns Gw (merge M2b: factored out of wgs_ranges for OKC_T3_RNG)
__device__ __forceinline__ int t5_split(Smem& S, int nj) {
  const int G = gridDim.x, nH = S.nH, c = blockIdx.x;
  const float cw = (float)S.wtot + (float)S.wtotB;
#if OKC_T5_DYN
  const int pool = nH > 0 ? min(OKC_T5_DYN * G, nH * RB_B / 2) : 0;  // the tail pool, claimed by every CTA
#else
  const int pool = 0;
#endif
  S.hpool0 = nH * RB_B - pool; S.hpooln = pool;
  // skinny work in the split: the pool counts too unless the WGS CTAs also claim it (OKC_T5_DYNW)
  const float cs = (float)nH * 512.f * OKC_T5_CSKA + (float)(nH * RB_B - (OKC_T5_DYNW ? pool : 0)) * OKC_T5_CSKB;
  int Gw = nj == 0 ? 0 : nH == 0 ? G : __float2int_rn((float)G * cw / (cw + cs));
  if (nj > 0 && Gw < 1) Gw = 1;
  if (nH > 0 && Gw > G - 1) Gw = G - 1;
  S.hybG = Gw;
  S.wgr[0] = S.wgr[1] = S.wgr[2] = S.wgr[3] = 0;
  for (int k = 0; k < 8; ++k) S.hr[k] = 0;
  if (c >= Gw) {
    const int j = c - Gw, Gs = G - Gw;
    S.hj = j; S.hgs = Gs;
#pragma unroll
    for (int pb = 0; pb < 2; ++pb) {
      const int nT = pb ? S.hpool0 : nH * RB_A;  // static units of the phase; nT * Gs < 2^24: exact 32-bit
#if OKC_T5_RR
      const int lk = pb ? T5_LKB : T5_LKA, R = nT / (Gs << lk), r = nT - ((R * Gs) << lk);
      S.hr[4 * pb + 1] = R << lk;
      S.hr[4 * pb + 2] = ((R * Gs) << lk) + r * j / Gs;
      S.hr[4 * pb] = (R << lk) + r * (j + 1) / Gs - r * j / Gs;
#else
      S.hr[4 * pb + 2] = nT * j / Gs;
      S.hr[4 * pb] = nT * (j + 1) / Gs - S.hr[4 * pb + 2];
#endif
    }
  }
  return Gw;
}
#endif
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
#if OKC_T5_HYB
  const int Gw = t5_split(S, nj), c = blockIdx.x;
  if (c < Gw) {
    wgs_range(S, nj, 0, c, Gw, S.wgr[0], S.wgr[1]);
    wgs_range(S, nj, 1, c, Gw, S.wgr[2], S.wgr[3]);
  }
#else
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
#endif
}

#if OKC_T3_RNG
// wgs_ranges on the whole warp: warp scans give the per-job cost prefixes (bitwise the same sums as wgs_prefix: unsigned
// adds of the same terms), then lanes 0..3 search the four range ends at once ((pb, c) = (0, c), (0, c+1), (1, c),
// (1, c+1)) with wgs_stage_at, exactly as wgs_range does
__device__ __noinline__ void wgs_ranges_warp(const Params& p, Smem& S) {
  const int lane = TIDX & 31, nj = S.njF + S.njS;
  uint32_t carA = 0, carB = 0;
  for (int j0 = 0; j0 < nj; j0 += 32) {
    const int j = j0 + lane;
    const int cnt = j < nj ? S.jC[j] : 0;
#if OKC_R5B_TBM
    const uint32_t ca = j < nj ? (uint32_t)wgs_costS(S, 0, cnt) << 9 : 0u, cb = j < nj ? (uint32_t)wgs_costS(S, 1, cnt) << 8 : 0u;
#else
    const uint32_t ca = j < nj ? (uint32_t)wgs_cost(0, cnt) << 9 : 0u, cb = j < nj ? (uint32_t)wgs_costS(S, 1, cnt) << 8 : 0u;
#endif
    uint32_t ia = ca, ib = cb;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const uint32_t ta = __shfl_up_sync(0xffffffffu, ia, d), tb = __shfl_up_sync(0xffffffffu, ib, d);
      if (lane >= d) { ia += ta; ib += tb; }
    }
    if (j < nj) { S.wcp[j] = (int)(carA + ia - ca); S.wcpB[j] = (int)(carB + ib - cb); }
    carA += __shfl_sync(0xffffffffu, ia, 31);
    carB += __shfl_sync(0xffffffffu, ib, 31);
  }
  if (lane == 0) { S.wcp[nj] = (int)carA; S.wcpB[nj] = (int)carB; S.wtot = carA; S.wtotB = carB; }
  __syncwarp();
#if OKC_T5_HYB
  if (lane == 0) t5_split(S, nj);  // (merge M2b) T5 class split; the WGS CTAs' stream-K ranges below run over hybG CTAs
  __syncwarp();
  if (lane < 4 && (int)blockIdx.x < S.hybG) {
    const int pb = lane >> 1, c = (int)blockIdx.x + (lane & 1), G = S.hybG;
#else
  if (lane < 4) {
    const int pb = lane >> 1, c = (int)blockIdx.x + (lane & 1), G = (int)gridDim.x;
#endif
    const uint32_t tot = pb ? carB : carA;
    // no local pair (nj == 0): empty ranges (wgs_stage_at would read a job that does not exist)
    S.wgr[lane] = nj == 0 ? 0 : (c == G ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G));
  }
  __syncwarp();
}
#endif
// the CTA whose range holds stage s (the fixup slot of a split unit is the CTA holding its first stage)
__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_costS(S, pb, S.jC[j]);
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
#if OKC_WS && OKC_R2A_BAL
  if (PB) { v0 = S.wsr[2]; v1 = S.wsr[3]; }  // R2a BAL: the helper's ranges (cumulative A + B split)
#endif
#if OKC_R3K_ON
  if (PB) { v0 = S.wsr[2]; v1 = S.wsr[3]; }  // R3-K: 2 x the CTA's pair range
#endif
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
#if OKC_R2C2_ROFF
#if !OKC_T3_RELK
#error "OKC_R2C2_ROFF follows the OKC_T3_RELK groups"
#endif
#if OKC_R5B_FB
// (R5-b FB) this CTA's final-pass tokens at G < M <= 2G (see OKC_R5B_FB), one warp; FB 2: out of line (the code of
// moe_fused's warp roles sits ahead of the consumers' hot loop; never-executed code there costs time at every M)
#if OKC_R5B_FB == 2
__device__ __noinline__
#else
__device__ __forceinline__
#endif
void r5b_fb_rank(const Params& p, Smem& S) {
  const int lane = TIDX & 31;
    const int M = p.M, G = (int)gridDim.x, c = (int)blockIdx.x;
    int fa = -1, fb = -1;
    if (M > G && M <= 2 * G) {
      const int ns = 2 * G - M, rb = c < ns ? -1 : M - 1 - (c - ns);  // rank c, and rank rb when paired
      int cnt[9];
#pragma unroll
      for (int b = 0; b < 9; ++b) cnt[b] = 0;
#pragma unroll 1
      for (int t0 = 0; t0 < M; t0 += 32) {
        const int tk = t0 + lane;
        int r = -1;
        if (tk < M) {
          r = 0;
#pragma unroll
          for (int sl = 0; sl < 8; ++sl) r += S.pos[tk * 8 + sl] >= 0 ? 1 : 0;
        }
#pragma unroll
        for (int b = 0; b < 9; ++b) cnt[b] += __popc(__ballot_sync(0xffffffffu, r == b));
      }
      int base[9], run[9], acc = 0;
#pragma unroll
      for (int b = 8; b >= 0; --b) { base[b] = acc; acc += cnt[b]; run[b] = 0; }
#pragma unroll 1
      for (int t0 = 0; t0 < M; t0 += 32) {
        const int tk = t0 + lane;
        int r = -1;
        if (tk < M) {
          r = 0;
#pragma unroll
          for (int sl = 0; sl < 8; ++sl) r += S.pos[tk * 8 + sl] >= 0 ? 1 : 0;
        }
        int rk = -1;
#pragma unroll
        for (int b = 0; b < 9; ++b) {
          const unsigned m = __ballot_sync(0xffffffffu, r == b);
          if (r == b) rk = base[b] + run[b] + __popc(m & ((1u << lane) - 1u));
          run[b] += __popc(m);
        }
        if (rk == c) fa = tk;
        if (rb >= 0 && rk == rb) fb = tk;  // (rk == -1 on lanes past M)
      }
      fa = __reduce_max_sync(0xffffffffu, fa);
      fb = __reduce_max_sync(0xffffffffu, fb);
    }
    if (lane == 0) { S.forder[0] = fa; S.forder[1] = fb; }
}
#endif
// R2c2 ROFF: warp 18 publishes the phase-A whole-unit doneAs releases of the 4 warpgroups, group by group (the RELK
// groups of wgs_phase, recomputed from this CTA's range: whole units [w0, we), a group ends at k % RELK == RELK - 1 and
// at the last whole unit). Per group: bar.sync with each warpgroup's bar.arrive (issued right after the group's last
// epilogue stores; ids 11 + wg, 128 + 32 threads), then ONE fence.acq_rel.gpu and relaxed reds of 4 per unit (8 per
// stage pair) = the 4 warpgroups' RELK counts. The warpgroups never stall on a fence (a MEMBAR in warp 0 held its
// warpgroup at the next wgmma: ~0.9 us per release, on the A->B transition's critical path). Memory model: bar.arrive
// (release) / bar.sync (acquire) order the 128 threads' stores before this warp's fence at CTA scope; the fence and
// each relaxed red form a release pattern at GPU scope, read by the x producers' ld.acquire (as RELK's flush). Groups
// are >= RELK units (~30 us) apart, so a warpgroup never arrives twice on one barrier before this warp's sync.
__device__ __forceinline__ void r2c2_relwarp(const Params& p, Smem& S) {
  WS_JOIN();  // this CTA's stage ranges are ready
  const int lane = TIDX & 31;
  const int a0 = S.wgr[0], a1 = S.wgr[1], sp = wgs_split(0, a0, a1);
  const int w0 = (a0 + 15) & ~15, we = (sp > a0 ? sp : a1) & ~15;  // whole units: [w0, we)
  const int nw = (we - w0) >> 4;
#pragma unroll 1
  for (int k = 0; k < nw; ++k) {
    const bool last = k == nw - 1;
    if (!last && (k % OKC_T3_RELK) != OKC_T3_RELK - 1) continue;
    const int u = (w0 >> 4) + k, n = last ? (k % OKC_T3_RELK) + 1 : OKC_T3_RELK;
#pragma unroll
    for (int wg = 0; wg < 4; ++wg) asm volatile("bar.sync %0, 160;\n" ::"r"(11 + wg) : "memory");
    if (lane == 0) {
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#pragma unroll 1
      for (int v = u - n + 1; v <= u; ++v) {
        const int two = (!(v & 1) && v + 1 <= u) ? 2 : 1;
        asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;\n" ::"l"(p.doneAs + (v >> 5) * 16 + ((v & 31) >> 1)), "r"(4 * two) : "memory");
        v += two - 1;
      }
    }
    __syncwarp();
  }
#if OKC_R5B_FB
  r5b_fb_rank(p, S);
  asm volatile("bar.arrive 15, %0;\n" ::"n"(OKC_R5B_FB == 3 ? 64 : NT + 32) : "memory");  // (R5-b FB) the tokens are in S.forder[0..1]
#endif
}
#endif
#if OKC_R5B_FB && !OKC_R2C2_ROFF
#error "OKC_R5B_FB: the release warp (OKC_R2C2_ROFF) computes the tokens"
#endif
template <bool BIG>
__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {
  Smem& S = *reinterpret_cast<Smem*>(smem_raw);
  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
  const int tid = TIDX;
  DBG(0);
  if (tid == 0) R4HSS(3);
#if OKC_R5B_ST
  if (tid == 0) { for (int k = 0; k < 32; ++k) S.r5st[k] = 0ull; R5BS(3); }
#endif
  // programmatic dependent launch: everything below reads the previous kernel's outputs (routing, x) or writes
  // scratch, so wait for it here; without the launch attribute this returns at once
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if OKC_WS
#if OKC_R2A_PROD
#if OKC_R3K_ON
  if (tid >= NT + 32 + 32 * OKC_R2A_NH) { r3k_stager(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#elif OKC_R3K_W11  // dev probe: an idle 11th warp (joins the two WS barriers only)
  if (tid >= NT + 64) { WS_JOIN(); WS_JOIN(); return; }
#endif
  if (tid >= NT + 32 && tid < NT + 64) { ws_producer(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#endif
  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }
#endif
#if OKC_WGS
  if (tid >= NT) {
    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
#if OKC_T5_HYB
    else if (tid >= NT + 64) t5_helper(p, S, reinterpret_cast<unsigned char*>(xbuf));
#elif OKC_R2C2_ROFF
    else if (tid >= NT + 64) r2c2_relwarp(p, S);
#endif
    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));
    return;
  }
#endif
#if FAST1_ON
  // tiny build (M <= 8): every touched expert is one skinny job, in expert order, so this CTA's first units follow
  // from the touched-expert mask alone; the last warp issues them before routing, off the cold-start critical path
  if (tid >= NT - 32) {
    const int ln = tid & 31;
#if OKC_SPLIT && OKC_R3T_F1M
    // (R3-T F1M) every topk load first, p.wAu's constant line and lane 0's barrier inits in their shadow, then the
    // per-expert entry counts by one smem atomic per entry (ptxas: warp-aggregated ATOMS.POPC.INC; lane = local
    // expert, nloc <= 32) and M3a1's shuffle scan of the jobs per expert (ceil(c / 8))
    const int E8 = p.M * 8;
    int ev[OKC_R3T_F1M];
#pragma unroll
    for (int k = 0; k < OKC_R3T_F1M; ++k) ev[k] = ln + 32 * k < E8 ? __ldg(p.topk_ids + ln + 32 * k) : -1;
    const unsigned char* const f1w = p.wAu;
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(f1w));  // a real instruction: the LDC of p.wAu issues here
    if (ln == 0) {
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, (OKC_WSB && (!OKC_R2A_PROD || OKC_R2A_PROD == 3)) ? 1 : NW); mbar_init(S.wsre + k, 1); }
#if OKC_R2A_PROD == 3
      for (int k = 0; k < NRB; ++k) mbar_init(S.wsrfB + k, NW);
#endif
#if OKC_R3K_ON
      for (int k = 0; k < 4; ++k) mbar_init(S.r3kx + k, 1);
      mbar_init(&S.r3klo, OKC_R2A_NH);
      mbar_init(&S.r3kc, OKC_R2A_NH);
      mbar_init(&S.r3kh, OKC_R2A_NH);
      mbar_init(S.r3kxe, NW); mbar_init(S.r3kxe + 1, NW);
#endif
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    S.fcnt[ln] = 0;
    __syncwarp();
#pragma unroll
    for (int k = 0; k < OKC_R3T_F1M; ++k) {
      const int e = ev[k] - p.lo;
      if (ln + 32 * k < E8 && (unsigned)e < (unsigned)p.nloc) atomicAdd(&S.fcnt[e], 1);
    }
#pragma unroll 1
    for (int i = ln + 32 * OKC_R3T_F1M; i < E8; i += 32) {  // (larger M than the static loads cover: rolled)
      const int e = __ldg(p.topk_ids + i) - p.lo;
      if ((unsigned)e < (unsigned)p.nloc) atomicAdd(&S.fcnt[e], 1);
    }
    __syncwarp();
    int jincl = (S.fcnt[ln] + SK_T - 1) / SK_T;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jincl, d); if (ln >= d) jincl += v; }
    const int njob = __shfl_sync(0xffffffffu, jincl, 31);
#elif OKC_SPLIT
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
#endif
#if OKC_SPLIT
    const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);
    const float rG1 = __fdividef(1.f, (float)gridDim.x);
    const int v01 = muldiv_g(nS1, blockIdx.x, gridDim.x, rG1), v11 = muldiv_g(nS1, blockIdx.x + 1, gridDim.x, rG1);
    const int n1 = min(OKC_FAST1, v11 - v01);
    int fex[OKC_FAST1 > 0 ? OKC_FAST1 : 1];
#pragma unroll
    for (int i = 0; i < OKC_FAST1; ++i) {
#if OKC_R3K_ON
      const int jj = r3k_apos(v01, v11, i) >> RB_A_LOG;  // (R3-K order; n1 is warp-uniform)
#else
      const int jj = (v01 + i) >> RB_A_LOG;   // (n1 is warp-uniform: every lane runs the same ballots)
#endif
      fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;
    }
#if OKC_R3S_MIR
    int frot[OKC_FAST1 > 0 ? OKC_FAST1 : 1];  // R3-S MIR: phase-A rotation of each first unit's job (= route()'s)
    {
      const uint32_t st = r3s_step(njob, gridDim.x);
      const int jx = jincl - (S.fcnt[ln] + SK_T - 1) / SK_T;  // first job of expert ln
#pragma unroll
      for (int i = 0; i < OKC_FAST1; ++i) {
#if OKC_R3K_ON
        const int jj = r3k_apos(v01, v11, i) >> RB_A_LOG;  // (R3-K order, as fex)
#else
        const int jj = (v01 + i) >> RB_A_LOG;
#endif
        frot[i] = r3s_rot(st, jj - __shfl_sync(0xffffffffu, jx, fex[i])) & 0xFFFF;
      }
    }
#endif
#elif OKC_F1EARLY
    // the topk loads go out first (E <= 64 in the tiny builds: two per lane at most) and lane 0 initializes the
    // barriers while they are in flight (the inits used to wait behind the cold loads)
    uint32_t m = 0;
    const int E8 = p.M * 8;
    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;
#if OKC_R2B_F1
    const unsigned char* const f1w = p.wAu;  // (R2b F1) its constant-bank line is fetched while the topk loads fly
#if OKC_R2B_F1 >= 2
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(f1w));  // a real instruction: the LDC of p.wAu must issue here
#else
    asm volatile("" ::"l"(f1w));
#endif
#endif
    if (ln == 0) {
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, (OKC_WSB && (!OKC_R2A_PROD || OKC_R2A_PROD == 3)) ? 1 : NW); mbar_init(S.wsre + k, 1); }
#if OKC_R2A_PROD == 3
      for (int k = 0; k < NRB; ++k) mbar_init(S.wsrfB + k, NW);
#endif
#if OKC_R3K_ON
      for (int k = 0; k < 4; ++k) mbar_init(S.r3kx + k, 1);
      mbar_init(&S.r3klo, OKC_R2A_NH);
      mbar_init(&S.r3kc, OKC_R2A_NH);
      mbar_init(&S.r3kh, OKC_R2A_NH);
      mbar_init(S.r3kxe, NW); mbar_init(S.r3kxe + 1, NW);
#endif
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
    if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }
#if !OKC_R2B_F1  // (R2b F1: TINY / TINY2 only, M <= 8 -> E8 <= 64)
    for (int i = ln + 64; i < E8; i += 32) {  // (never in the tiny builds: M <= 8)
      const int e = __ldg(p.topk_ids + i) - p.lo;
      if (e >= 0 && e < p.nloc) m |= 1u << e;
    }
#endif
    m = __reduce_or_sync(0xffffffffu, m);
#endif
#if OKC_R2B_F1
#if OKC_SPLIT || !OKC_F1EARLY || SKDYN
#error "OKC_R2B_F1: TINY / TINY2 builds (F1EARLY, no SPLIT, no dynamic pool)"
#endif
    {  // every lane: this CTA's first units and their experts (lane e holds bit e of the mask and its rank)
      const int nS = __popc(m) * RB_A;
      const float rG = __fdividef(1.f, (float)gridDim.x);
      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
      const int n = min(OKC_FAST1, v1 - v0);
      const int rk = __popc(m & ((1u << ln) - 1u));
      const bool hb = ((m >> ln) & 1u) != 0u;
      int fe[OKC_FAST1];
#if OKC_R3K_ON
      int fpos[OKC_FAST1];
#pragma unroll
      for (int i = 0; i < OKC_FAST1; ++i) fpos[i] = r3k_apos(v0, v1, i);
#pragma unroll
      for (int i = 0; i < OKC_FAST1; ++i) fe[i] = __ffs(__ballot_sync(0xffffffffu, hb && rk == (fpos[i] >> RB_A_LOG))) - 1;
#else
#pragma unroll
      for (int i = 0; i < OKC_FAST1; ++i) fe[i] = __ffs(__ballot_sync(0xffffffffu, hb && rk == ((v0 + i) >> RB_A_LOG))) - 1;
#endif
      if (ln == 0) {
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#pragma unroll
        for (int i = 0; i < OKC_FAST1; ++i) {
          if (i < n) {
#if OKC_R3K_ON
            const unsigned char* src = f1w + ((size_t)fe[i] * RB_A + r3k_arb(fpos[i])) * (size_t)UNIT_BYTES;
#else
            const int v = v0 + i;
            const unsigned char* src = f1w + ((size_t)fe[i] * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;
#endif
            unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
                         ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");
          }
        }
        S.preissued = n > 0 ? n : 0;
#if OKC_T2_STAMP
        T2S(1);
#endif
      }
    }
    if (false) {
#else
    if (ln == 0) {
#endif
#if (OKC_SPLIT && !OKC_R3T_F1M) || !OKC_F1EARLY
      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);
      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);
      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, (OKC_WSB && (!OKC_R2A_PROD || OKC_R2A_PROD == 3)) ? 1 : NW); mbar_init(S.wsre + k, 1); }
#if OKC_R2A_PROD == 3
      for (int k = 0; k < NRB; ++k) mbar_init(S.wsrfB + k, NW);
#endif
#if OKC_R3K_ON
      for (int k = 0; k < 4; ++k) mbar_init(S.r3kx + k, 1);
      mbar_init(&S.r3klo, OKC_R2A_NH);
      mbar_init(&S.r3kc, OKC_R2A_NH);
      mbar_init(&S.r3kh, OKC_R2A_NH);
      mbar_init(S.r3kxe, NW); mbar_init(S.r3kxe + 1, NW);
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
#if OKC_R3K_ON
        const int pos_ = r3k_apos(v0, v11, i);  // (v & (RB_A - 1)) = the row block of the (even-rotated) position
        const int v = (pos_ & ~(RB_A - 1)) | r3k_arb(pos_ + R3K_FROT(i));
#elif OKC_R3S_MIR
        const int v = v0 + i + frot[i];  // (only v & (RB_A - 1) is used below: the rotated row block)
#else
        const int v = v0 + i;
#endif
        const int e = fex[i];
#else
      for (int i = 0; i < n; ++i) {
        const int v = v0 + i;
        const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);
#endif
#if OKC_SPLIT && OKC_R3T_F1M
        const unsigned char* src = f1w + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;
#else
        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;
#endif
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
  for (int i = tid; i < ((OKC_PRMTSC || OKC_T4_SC8U) ? 0 : 256); i += NT) {  // fp8 e4m3 code -> bf16x2(value * 2^64), computed (no global load)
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
#if OKC_T5_HYB
    for (int k = 0; k < T5_NRB; ++k) { mbar_init(S.hpf + k, NW); mbar_init(S.hpe + k, 1); }
#if OKC_R4H_NS
    for (int k = 0; k < T5_NS; ++k) { mbar_init(S.bars + T5_BF + k, 1); mbar_init(S.bars + T5_BE + k, NW); }
#endif
#if OKC_R4H_XPF
    S.hjr = 0;
    S.hjb = 0;
#endif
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
  if (tid == 0) R4HSS(0);
  if (tid == 0) R5BS(0);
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
    const int nA = S.njS * RB_A, nB = S.njS * RB_B;
    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
#if OKC_R2A_BAL == 1
    S.wsr[2] = muldiv_g(nA + nB, c, G, rG) - S.wsr[0]; S.wsr[3] = muldiv_g(nA + nB, c + 1, G, rG) - S.wsr[1];
#elif OKC_R2A_BAL == 2  // as 1, but a split point on a job boundary stays there (no extra phase-B job switch)
    {
      const int b0 = muldiv_g(nB, c, G, rG), w0 = muldiv_g(nA + nB, c, G, rG) - S.wsr[0];
      const int b1 = muldiv_g(nB, c + 1, G, rG), w1 = muldiv_g(nA + nB, c + 1, G, rG) - S.wsr[1];
      S.wsr[2] = (b0 & (RB_B - 1)) ? w0 : b0; S.wsr[3] = (b1 & (RB_B - 1)) ? w1 : b1;
    }
#elif OKC_R3K_ON
    (void)nB;
    S.wsr[2] = 2 * muldiv_g(S.njS * R3K_PPJ, c, G, rG); S.wsr[3] = 2 * muldiv_g(S.njS * R3K_PPJ, c + 1, G, rG);
#else
    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
#endif
  }
  WS_JOIN();
#endif
#if OKC_WGS
#if !OKC_R5B_JR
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
#elif OKC_R5B_JR == 3
  asm volatile("bar.sync 9, %0;\n" ::"n"(NT + 32) : "memory");  // (R5-b JR 3) the weights warp's S.jrow scan is done
#endif
  if (tid == 0) R5BS(14);
  // phase A's x into xA (this CTA's share of the rows), before the producers start: its x reads do not queue behind
  // every CTA's first weight stages
#if OKC_T5_HYB && OKC_R4H_SKE >= 2
  asm volatile("bar.sync 9, %0;\n" ::"n"(R4H_SKEN) : "memory");  // (R4-H SKE 2) the class split (S.hybG) is known
#endif
#if OKC_R2C1_G8
  r2c1_g8_gather(p, S);
#else
#if OKC_T5_HYB && OKC_T5_EARLY
  asm volatile("bar.sync 10, %0;\n" ::"n"(NT + 64) : "memory");  // the class split and the ranges are ready
  if ((int)blockIdx.x < S.hybG)
#endif
  wgs_gather(p, S);
#endif
  DBG(7);
  if (tid == 0) R4HSS(2);
  if (tid == 0) R5BS(2);
  WS_JOIN();
  DBG(6);
  if (tid == 0) R4HSS(4);
  if (tid == 0) R5BS(4);
  {
    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);
    int seq = 0;
#if OKC_T5_HYB
    if ((int)blockIdx.x >= S.hybG) {
      t5_consumer<false>(p, S, ring, 0);
    } else
#endif
    {
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    DBG(2);
    if (tid == 0) R4HST(1);
    if (tid == 0) R5BS(9);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
    DBG(3);
    if (tid == 0) R4HST(2);
    if (tid == 0) R5BS(10);
#if OKC_T5_HYB && OKC_T5_DYN && OKC_T5_DYNW
    t5_tail_wgs(p, S, ring, seq);  // the x ring is idle now: join the skinny phase-B tail
#endif
    }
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
#if OKC_WGS && OKC_T9_FIN
  CTA_SYNC();
  T9DBG(0);
  if (threadIdx.x == 0) R4HST2(13);
  if (threadIdx.x == 0) R5BS(11);
#if OKC_R4H_ST && OKC_T5_HYB
  if (threadIdx.x == 0 && p.dbg) {
    unsigned long long* d_ = p.dbg + (size_t)gridDim.x * 8 + 16 * blockIdx.x;
    d_[15] = (unsigned long long)S.hybG;
    if (OKC_R4H_ST == 2) { d_[7] = S.r4st[0]; d_[14] = S.r4st[1]; d_[6] = S.r4st[2]; d_[10] = S.r4st[3]; d_[11] = S.r4st[4];
                           d_[8] = S.r4st[5]; d_[9] = S.r4st[6]; }
  }
#endif
  // T9 tail: grid barrier + final pass. Items = (token, 8 columns), M x HD / 8 of them, a contiguous warp-aligned
  // range per CTA; a thread's items are HD / 8 apart (same columns of consecutive tokens). Warp 1 compacts every
  // token's local routes (pair row, topk weight; slot order) into the free ring while thread 0 runs the barrier.
  // OKC_T9_WARM: warps 2.. first run the final-pass loop dry (no global access) during the barrier wait, so that the
  // live pass runs from a warm instruction cache (cold, it cost ~2 us: f_pre 0.95 + run 1.8 vs 0.6 us warm).
  {
    constexpr int T9_IPT = HD / 8, T9_MAXT = 8, T9_KMAX = 2, T9_GP = 4;
    static_assert(NT == T9_IPT, "one token row per NT items");
    int t9_M = p.M, t9tid = threadIdx.x;
    unsigned char* t9base = reinterpret_cast<unsigned char*>(xbuf);
    // pinned here: nothing of this tail is computed (or CSE'd with values) before the phases, so no register stays live
    // across the main loops (an unpinned t9tid / xbuf made ptxas spill inside the phase loops)
    asm volatile("" : "+r"(t9_M), "+r"(t9tid), "+l"(t9base));
    const int t9_tot = t9_M * T9_IPT, G = gridDim.x;
    const int t9_per = (((t9_tot + G - 1) / G) + 31) & ~31;
    const int t9_i0 = min(t9_tot, (int)blockIdx.x * t9_per), t9_i1 = min(t9_tot, t9_i0 + t9_per);
    const int t9_tk0 = t9_i0 / T9_IPT;
#if OKC_R5B_FB == 3
    // (R5-b FB 3) warp 1 syncs with the release warp on barrier 15 before its route lists; every other warp reads the
    // tokens after the CTA barrier that follows the grid barrier (warp 1 takes part in it); no register copies
    const bool t9fb = t9_M > G && t9_M <= 2 * G;
#define R5B_FBA (S.forder[0])
#define R5B_FBB (S.forder[1])
#elif OKC_R5B_FB
    asm volatile("bar.sync 15, %0;\n" ::"n"(NT + 32) : "memory");  // (R5-b FB) the release warp published this CTA's tokens
    const bool t9fb = t9_M > G && t9_M <= 2 * G;
    const int fbA = S.forder[0], fbB = S.forder[1];
#define R5B_FBA fbA
#define R5B_FBB fbB
#endif
    int* t9n = reinterpret_cast<int*>(t9base);       // [T9_MAXT] local routes per token
    int* t9st = t9n + T9_MAXT;                     // [T9_MAXT] first entry of each token
    int* t9cnt = t9st + T9_MAXT;                   // [1] entries of this CTA
    int* t9q = t9cnt + 8;                          // [T9_MAXT * 8] entries: pair rows (token-major, slot order)
    float* t9w = reinterpret_cast<float*>(t9q + T9_MAXT * 8);  // [T9_MAXT * 8] topk weights
    float* t9s = t9w + T9_MAXT * 8;                // [T9_MAXT * 8] sums of squares (OKC_T9_SS == 2)
    float* t9y = reinterpret_cast<float*>(t9base + 4096);  // y staging, 64 KB: [GP x 16 B][NT]
    const int warp = t9tid >> 5;
    const int ib = t9_i0 + t9tid, col = (ib % T9_IPT) * 8;
    // dry pass: consumer warps 2.. after the CTA barrier (OKC_T9_WARM 1, 3) and / or the producer warps as soon as their
    // stage loops end (OKC_T9_WARM 2, 3: they jump here, run it once and exit; no smem / global writes)
    const bool t9prod = t9tid >= NT;
    if (t9prod) __syncwarp();  // (lanes 1..31 left the producer loops early)
    const int t9it0 = t9prod ? 0 : ((OKC_T9_WARM == 1 || OKC_T9_WARM == 3) && warp >= 2) ? 0 : 1;
#pragma unroll 1
    for (int t9it = t9it0; t9it < (t9prod ? 1 : 2); ++t9it) {
      int t9live = t9it;
      asm volatile("" : "+r"(t9live));  // opaque: one copy of the loop body serves the dry and the live pass
      if (t9live) {
#if OKC_R5B_FB
#if OKC_R5B_FB == 3
        if (warp == 1) asm volatile("bar.sync 15, 64;\n" ::: "memory");  // (R5-b FB 3) the release warp's tokens
#endif
        if (warp == 1 && (t9fb || t9_i1 > t9_i0)) {  // the ring is free: every phase-B stage of this CTA was consumed
          const int lane = t9tid & 31, ntk = t9fb ? (R5B_FBB >= 0 ? 2 : 1) : min(T9_MAXT, (t9_i1 - 1) / T9_IPT - t9_tk0 + 1);
          int carry = 0;
          for (int b = 0; b < ntk; b += 4) {
            const int lt = b + (lane >> 3), tk = t9fb ? (lt == 0 ? R5B_FBA : R5B_FBB) : t9_tk0 + lt, sl = lane & 7;
#else
        if (warp == 1 && t9_i1 > t9_i0) {  // the ring is free: every phase-B stage of this CTA was consumed
          const int lane = t9tid & 31, ntk = min(T9_MAXT, (t9_i1 - 1) / T9_IPT - t9_tk0 + 1);
          int carry = 0;
          for (int b = 0; b < ntk; b += 4) {
            const int lt = b + (lane >> 3), tk = t9_tk0 + lt, sl = lane & 7;
#endif
            const bool okt = lt < ntk;
            const int q = okt ? (int)S.pos[tk * 8 + sl] : -1;
            const float w = q >= 0 ? __ldg(p.topk_w + tk * 8 + sl) : 0.f;
            const unsigned m = __ballot_sync(0xffffffffu, q >= 0);
            const int e = carry + __popc(m & ((1u << lane) - 1u));  // lanes are token-major, slot-minor
            if (q >= 0) {
              t9q[e] = q;
              t9w[e] = w;
            }
            if (okt && sl == 0) { t9n[lt] = __popc(m >> lane & 0xFFu); t9st[lt] = e; }
            carry += __popc(m);
          }
          if (lane == 0) t9cnt[0] = carry;
        }
        if (t9tid == 0) {
          int* bc = p.ctr + 4 + (S.gen & 1);
#if OKC_R4H_GBA
          int old;
          asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
          asm volatile("atom.relaxed.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(bc) : "memory");
          if (old == (int)gridDim.x - 1) {
            atomicAdd(p.ctr + 3, 1);
            asm volatile("fence.acq_rel.gpu;\n" ::: "memory");  // (the last arriver: acquire side of every release)
          } else {
            while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
          }
#else
          __threadfence();
          const int old = atomicAdd(bc, 1);
          if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
          while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
#endif
        }
        T9DBG(1);
        CTA_SYNC();
        DBG(4);
        if (threadIdx.x == 0) R4HST2(12);
        if (threadIdx.x == 0) R5BS(12);
        T9DBG(2);
      }
      // phases A and B are over everywhere: zero the per-launch flags for the next launch, from the last CTAs (no
      // final items at the scored shapes); the dry pass runs the loop tests only
      {
        const int i0 = t9live ? (G - 1 - (int)blockIdx.x) * NT + t9tid : JMAX * 16;
        if (i0 < 2) p.ctr[i0] = 0;  // dynamic pool counters
        for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
        for (int i = i0; i < JMAX * (OKC_R2C1_G8 ? 4 : 1); i += G * NT) p.xready[i] = 0;
        for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
      }
      {
        // per block of 2 tokens of this CTA's range: every thread loads its 8 columns (c8) of each local route row of the
        // block (the CTA covers whole rows, NT x 8 == HD): routes 0..3 into registers, routes 4.. (rare: > 4 local routes
        // in the block) by cp.async into smem staging, all issued at once (one round trip for any route count).
        // Per-route sums of squares: warp shuffles, the 16 warp partials through smem (CTA barrier), warp 0 forms
        // w * rsqrt(ss / HD + eps) (second barrier); the weighted sum reads the same registers / staging. Only warps
        // owning output items (token, c8) of the CTA's range do the weighted sum; absent routes are skipped by
        // warp-uniform branches. The dry pass runs one masked block.
        float* red = reinterpret_cast<float*>(t9base + 2048);  // [NW][16] warp partials, then [16] route factors
        float* rr = red + NW * 16;
        unsigned char* stg = t9base + 4096;                   // staging: [route 4..15][NT] x (16 B bf16 | 32 B fp32)
        constexpr int T9_YB = OKC_T9_YBF16 ? 16 : 32;          // bytes of a thread's 8 columns of one row
        const int lane = t9tid & 31, c8 = t9tid * 8;
#if OKC_R5B_FB
        const int ntkl = t9fb ? (R5B_FBB >= 0 ? 2 : 1) : t9_i1 > t9_i0 ? min(T9_MAXT, (t9_i1 - 1) / T9_IPT - t9_tk0 + 1) : 0;
#else
        const int ntkl = t9_i1 > t9_i0 ? min(T9_MAXT, (t9_i1 - 1) / T9_IPT - t9_tk0 + 1) : 0;
#endif
        const int ntkb = t9live ? ntkl : 1;
        // OKC_T9_DSEC: in the dry pass each group of 4 warps runs one quarter of the block code (the sections fetch their
        // instruction lines in parallel; the whole dry pass took ~2.3 us, longer than the grid barrier); live: all
        // sections: 0 staging issue, 1 register loads, 2 register-route squares, 3 staged-route squares, 4 route factors,
        // 5 register-route weighted sum, 6 staged-route weighted sum + stores; DSEC 1: 4 groups of 4 warps, DSEC 2: 7
        // groups of 2 warps
        const int dsec = (!OKC_T9_DSEC || t9live) ? -1 : OKC_T9_DSEC == 2 ? min(6, max(0, (warp - 2) >> 1)) : min(3, max(0, (warp - 2) >> 2));
#define T9_SECG(K) (OKC_T9_DSEC == 2 ? (K) : ((K) < 2 ? 0 : (K) < 4 ? 1 : (K) == 4 ? 2 : 3))
#define T9_SEC(K) (dsec < 0 || dsec == T9_SECG(K))
#pragma unroll 1
        for (int t9x = 0; t9x <= (t9live ? OKC_T9_FINX : 0); ++t9x) {  // (dev: OKC_T9_FINX repeats the live pass)
        if (t9x == 1) { CTA_SYNC(); T9DBG(6); }
#pragma unroll 1
        for (int b = 0; b < ntkb; b += 2) {
          const int nA = t9live ? t9n[b & (T9_MAXT - 1)] : 0;
          const int nB = (t9live && b + 1 < ntkl) ? t9n[(b + 1) & (T9_MAXT - 1)] : 0;
          const int stA = t9st[b & (T9_MAXT - 1)], stB = t9st[(b + 1) & (T9_MAXT - 1)];
          const int P = t9live ? nA + nB : 5;  // (dry: run the register and the staging code once, loads masked)
          const char* ybase = reinterpret_cast<const char*>(p.ybuf) + (size_t)c8 * (T9_YB / 8);
#if OKC_T9_YBF16
          uint4 y0[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) y0[j] = make_uint4(0u, 0u, 0u, 0u);
#else
          float4 y0[4][2];
#pragma unroll
          for (int j = 0; j < 4; ++j) { y0[j][0] = make_float4(0.f, 0.f, 0.f, 0.f); y0[j][1] = y0[j][0]; }
#endif
          if (T9_SEC(0)) {
          // routes 4.. -> staging (cp.async; zero-filled when masked)
#pragma unroll 1
          for (int pp = 4; pp < (warp < NW ? P : 0); ++pp) {  // (producer warps: no smem writes, the ring is live)
            const bool v = t9live;
            const int q = v ? t9q[(pp < nA ? stA + pp : stB + pp - nA) & (T9_MAXT * 8 - 1)] : 0;
            const char* src = ybase + (size_t)q * HD * (T9_YB / 8);
            unsigned char* dst = stg + ((size_t)(pp - 4) * NT + t9tid) * T9_YB;
            cp_async16(dst, src, v);
            if (T9_YB == 32) cp_async16(dst + 16, src + 16, v);
          }
          }  // T9_SEC(0)
          cp_commit();
          if (T9_SEC(1)) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {  // routes 0..3 -> registers
            const bool v = t9live && j < P;
            const int q = v ? t9q[(j < nA ? stA + j : stB + j - nA) & (T9_MAXT * 8 - 1)] : 0;
#if OKC_T9_YBF16
            y0[j] = v ? __ldcg(reinterpret_cast<const uint4*>(ybase + (size_t)q * HD * 2)) : make_uint4(0u, 0u, 0u, 0u);
#else
            const float4* src = reinterpret_cast<const float4*>(ybase + (size_t)q * HD * 4);
            y0[j][0] = v ? __ldcg(src) : make_float4(0.f, 0.f, 0.f, 0.f);
            y0[j][1] = v ? __ldcg(src + 1) : make_float4(0.f, 0.f, 0.f, 0.f);
#endif
          }
          }  // T9_SEC(1)
          // a route's 8 values of this thread: T9_ROWR (routes 0..3, static J: registers), T9_ROWS (routes 4..: staging)
#if OKC_T9_YBF16
#define T9_UNPK(U, Y) do { const uint32_t w_[4] = {(U).x, (U).y, (U).z, (U).w}; \
    _Pragma("unroll") for (int i_ = 0; i_ < 4; ++i_) { const float2 f_ = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w_[i_])); \
      (Y)[2 * i_] = f_.x; (Y)[2 * i_ + 1] = f_.y; } } while (0)
#define T9_ROWR(J, Y) T9_UNPK(y0[J], Y)
#define T9_ROWS(J, Y) do { const uint4 u_ = *reinterpret_cast<const uint4*>(stg + ((size_t)((J) - 4) * NT + t9tid) * T9_YB); T9_UNPK(u_, Y); } while (0)
#else
#define T9_F8(A, B, Y) do { (Y)[0] = (A).x; (Y)[1] = (A).y; (Y)[2] = (A).z; (Y)[3] = (A).w; (Y)[4] = (B).x; (Y)[5] = (B).y; (Y)[6] = (B).z; (Y)[7] = (B).w; } while (0)
#define T9_ROWR(J, Y) T9_F8(y0[J][0], y0[J][1], Y)
#define T9_ROWS(J, Y) do { const float4* s_ = reinterpret_cast<const float4*>(stg + ((size_t)((J) - 4) * NT + t9tid) * T9_YB); \
    const float4 a_ = s_[0], b_ = s_[1]; T9_F8(a_, b_, Y); } while (0)
#endif
          if (T9_SEC(2)) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if (j < P) {  // warp-uniform
              float y[8];
              T9_ROWR(j, y);
              float sum = 0.f;
#pragma unroll
              for (int i = 0; i < 8; ++i) sum = fmaf(y[i], y[i], sum);
#pragma unroll
              for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
              if (lane == 0 && warp < NW) red[warp * 16 + j] = sum;
            }
          }
          }  // T9_SEC(2)
          cp_wait<0>();
          if (T9_SEC(3)) {
#pragma unroll 1
          for (int j = 4; j < P; ++j) {
            float y[8];
            T9_ROWS(j, y);
            float sum = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) sum = fmaf(y[i], y[i], sum);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (lane == 0 && warp < NW) red[warp * 16 + (j & 15)] = sum;
          }
          }  // T9_SEC(3)
          if (t9live) CTA_SYNC();
          if ((dsec < 0 ? warp == 0 : dsec == T9_SECG(4)) && lane < 16) {
            float ss = 0.f;
#pragma unroll
            for (int w = 0; w < NW; ++w) ss += red[w * 16 + lane];
            const int e = (lane < nA ? stA + lane : stB + lane - nA) & (T9_MAXT * 8 - 1);
            rr[lane] = lane < P ? t9w[e] * rsqrtf(ss * (1.f / HD) + 1e-8f) : 0.f;
          }
          if (t9live) { CTA_SYNC(); if (t9x == 0) T9DBG(4); }
#define T9_RR(J) rr[(J) & 15]
          // weighted sum: token A = routes [0, nA), token B = [nA, P); only warps that own output items
#if OKC_R5B_FB
          const int tkA = t9fb ? R5B_FBA : t9_tk0 + b, tkB = t9fb ? R5B_FBB : tkA + 1;
          const int itA = tkA * T9_IPT + t9tid, itB = itA + T9_IPT;
          const bool ownA = t9fb || (itA >= t9_i0 && itA < t9_i1), ownB = b + 1 < ntkl && (t9fb || (itB >= t9_i0 && itB < t9_i1));
#else
          const int tkA = t9_tk0 + b;
          const int itA = tkA * T9_IPT + t9tid, itB = itA + T9_IPT;
          const bool ownA = itA >= t9_i0 && itA < t9_i1, ownB = b + 1 < ntkl && itB >= t9_i0 && itB < t9_i1;
#endif
          if (dsec < 0 ? (t9live ? (ownA || ownB) : true) : (dsec == T9_SECG(5) || dsec == T9_SECG(6))) {
            float accA[8], accB[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) { accA[i] = 0.f; accB[i] = 0.f; }
            if (T9_SEC(5)) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              if (j < P) {  // warp-uniform
                float y[8];
                T9_ROWR(j, y);
                const float r = T9_RR(j);
                if (j < nA) {
#pragma unroll
                  for (int i = 0; i < 8; ++i) accA[i] = fmaf(r, y[i], accA[i]);
                } else {
#pragma unroll
                  for (int i = 0; i < 8; ++i) accB[i] = fmaf(r, y[i], accB[i]);
                }
              }
            }
            }  // T9_SEC(5)
            if (T9_SEC(6)) {
#pragma unroll 1
            for (int j = 4; j < P; ++j) {
              float y[8];
              T9_ROWS(j, y);
              const float r = T9_RR(j);
              if (j < nA) {
#pragma unroll
                for (int i = 0; i < 8; ++i) accA[i] = fmaf(r, y[i], accA[i]);
              } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) accB[i] = fmaf(r, y[i], accB[i]);
              }
            }
#undef T9_RR
#undef T9_SEC
#undef T9_SECG
#undef T9_ROWR
#undef T9_ROWS
#undef T9_UNPK
#undef T9_F8
            if (t9live && t9x == 0) T9DBG(5);
            uint4 oA, oB;
            uint32_t* owA = reinterpret_cast<uint32_t*>(&oA);
            uint32_t* owB = reinterpret_cast<uint32_t*>(&oB);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              __nv_bfloat162 va = __floats2bfloat162_rn(accA[2 * i], accA[2 * i + 1]);
              __nv_bfloat162 vb = __floats2bfloat162_rn(accB[2 * i], accB[2 * i + 1]);
              owA[i] = *reinterpret_cast<uint32_t*>(&va);
              owB[i] = *reinterpret_cast<uint32_t*>(&vb);
            }
            if (t9live && ownA) *reinterpret_cast<uint4*>(p.out + (size_t)tkA * HD + c8) = oA;
#if OKC_R5B_FB
            if (t9live && ownB) *reinterpret_cast<uint4*>(p.out + (size_t)tkB * HD + c8) = oB;
#else
            if (t9live && ownB) *reinterpret_cast<uint4*>(p.out + (size_t)(tkA + 1) * HD + c8) = oB;
#endif
            }  // T9_SEC(6)
          }
          if (t9live && b + 2 < ntkb) CTA_SYNC();  // red / rr / staging are rewritten by the next block
        }
        }
      }
    }
    T9DBG(3);
#if OKC_R5B_ST
    CTA_SYNC();
    if (threadIdx.x == 0) {
      R5BS(13);
      if (p.dbg) {
        unsigned long long* d_ = p.dbg + (size_t)gridDim.x * 8 + 32 * blockIdx.x;
        for (int k = 0; k < 32; ++k) d_[k] = S.r5st[k];
      }
    }
#endif
  }
#else
  CTA_SYNC();
  T9DBG(0);
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);
  }
  T9DBG(1);
  CTA_SYNC();
  DBG(4);
  // phases A and B are over everywhere: zero the per-launch flags for the next launch (this CTA's share)
  {
    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
    if (i0 < 2) p.ctr[i0] = 0;  // dynamic pool counters
    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
#if OKC_WGS
    for (int i = i0; i < JMAX * (OKC_R2C1_G8 ? 4 : 1); i += G * NT) p.xready[i] = 0;
    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;
#endif
  }
#endif
  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]
#if OKC_WGS && OKC_T9_FIN
  // (T9: the final pass ran in the tail block above)
#elif OKC_WGS && OKC_WGSFINSS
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
  size_t xb = (size_t)okc::NSF * okc::UNIT_BYTES + 2 * (size_t)okc::FT_T * okc::XP_FT * 2;
#if OKC_TINY && OKC_R2A_NOFAT  // a TINY build has no fat jobs (run_phase traps on them): only the ring (+ HSM tables)
  xb = OKC_R2A_HSM ? (size_t)OKC_NS * okc::UNIT_BYTES + (size_t)okc::HD * 2 + 256 : 0;
#endif
#if OKC_R3K_ON  // R3-K: the staged inter buffer after the ring
  xa += (size_t)okc::R3K_XSET;
#elif defined(OKC_R3K_XSMEM)  // dev probe: R3-K's extra dynamic smem without R3-K (L1 carve-out cost)
  xa += (size_t)OKC_R3K_XSMEM;
#endif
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
#if OKC_R3K_ON && OKC_R3K_W2P
  TORCH_CHECK(w.size() > 14, "R3-K W2P needs the permuted W2 unit copy w[14] (prepare with R3K W2P on)");
  p.wBk = (const unsigned char*)w[14].data_ptr();
#endif
  static bool attr = false;
  size_t sm = okc_smem_bytes();
#if OKC_R3K_ON
  TORCH_CHECK(sm <= 232448, "R3-K: dynamic smem ", sm, " > 227 KB");
  {  // a job has <= M tokens (SPLIT: <= SK_T); jobs <= nloc (SPLIT: + M); a CTA's pair range must lie in <= 2 jobs
    const int jt = OKC_SPLIT ? okc::SK_T : p.M, nj = (int)nloc + (OKC_SPLIT ? p.M : 0);
    TORCH_CHECK(jt <= okc::R3K_XR && nloc <= 32 && ((int64_t)nj * okc::R3K_PPJ + grid - 1) / grid <= okc::R3K_PPJ,
                "R3-K: job tokens <= R3K_XR, nloc <= 32, a CTA's pair range within two jobs");
  }
#endif
#if OKC_T5_HYB
  TORCH_CHECK(sm <= 232448, "T5 hybrid: dynamic smem ", sm, " > 227 KB");
#endif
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


def _r3k_any(key):
    """True if any band has R3-K key KEY on (R3K_OPTS with R3K_SET applied) together with ON."""
    bands = {b: dict(o) for b, o in R3K_OPTS.items()}
    for kv in filter(None, (t.strip() for t in str(R3K_SET).split(","))):
        k, v = kv.split("=", 1)
        b, kk = k.split(".", 1)
        for bb in (("TINY", "TINY2", "MID") if b == "ALL" else (b,)):
            bands.setdefault(bb, {})[kk] = int(v)
    return any(o.get("ON") and o.get(key) for o in bands.values())


def _t2_opts(band):
    """T2_OPTS[band] with the T2_SET overrides applied."""
    o = dict(T2_OPTS[band])
    for kv in filter(None, (t.strip() for t in str(T2_SET).split(","))):
        k, v = kv.split("=", 1)
        b, key = k.split(".", 1)
        if b in (band, "ALL"):
            o[key] = int(v)
    return o


def _t2_map(defines):
    """Apply the T2 per-band switches to a TINY / TINY2 / MID define tuple (others pass through unchanged)."""
    for band in ("TINY", "TINY2", "MID"):
        base = tuple(globals()[band + "_DEFINES"])
        if base and defines[:len(base)] == base:
            break
    else:
        return defines
    o = _t2_opts(band)
    d = [x for x in defines if not (band == "MID" and T2_MID_MAINSRC and x == "@helper0")]
    d = [f"-DOKC_NW={o['NW']}" if x.startswith("-DOKC_NW=") else x for x in d]
    for k, v in sorted(o.items()):  # X_NAME: set the base define -DOKC_NAME (replaced in place, else appended)
        if k.startswith("X_"):
            pre = f"-DOKC_{k[2:]}="
            d = [f"{pre}{v}" if x.startswith(pre) else x for x in d]
            if not any(x.startswith(pre) for x in d):
                d.append(f"{pre}{v}")
    d += [(f"-DOKC_{k}={v}" if k.startswith(("R2B_", "R3T_")) else f"-DOKC_T2_{k}={v}")
          for k, v in sorted(o.items()) if k != "NW" and not k.startswith("X_") and v]  # (R2b: R2B_<NAME> keys)
    r = dict(R2A_OPTS.get(band, {}))
    for kv in filter(None, (t.strip() for t in str(R2A_SET).split(","))):
        k, v = kv.split("=", 1)
        b, key = k.split(".", 1)
        if b in (band, "ALL"):
            r[key] = int(v)
    d += [f"-DOKC_R2A_{k}={v}" for k, v in sorted(r.items()) if v]
    r3s = dict(R3S_OPTS.get(band, {}))
    for kv in filter(None, (t.strip() for t in str(R3S_SET).split(","))):
        k, v = kv.split("=", 1)
        b, key = k.split(".", 1)
        if b in (band, "ALL"):
            r3s[key] = int(v)
    d += [f"-DOKC_R3S_{k}={v}" for k, v in sorted(r3s.items()) if v]
    if DACF_BANDS.get(band):
        d.append(f"-DOKC_DACF={int(DACF_BANDS[band])}")
    r3 = dict(R3K_OPTS.get(band, {}))
    for kv in filter(None, (t.strip() for t in str(R3K_SET).split(","))):
        k, v = kv.split("=", 1)
        b, key = k.split(".", 1)
        if b in (band, "ALL"):
            r3[key] = int(v)
    d += [f"-DOKC_R3K_{k}={v}" for k, v in sorted(r3.items()) if v]
    return tuple(d)


def _t2_modname(tag, arch, src):
    """load_inline module name: readable tag + source hash (two different sources never share a build directory).
    CPython truncates the PyInit_ symbol name at 200 characters, so long tags are replaced by their hash."""
    import hashlib
    h = hashlib.sha1(src.encode()).hexdigest()[:10]
    name = f"okc_moe_w4a16_v216x_{tag}_sm{arch}_{h}"
    if len(name) > 160:
        name = f"okc_moe_w4a16_{hashlib.sha1(tag.encode()).hexdigest()[:16]}_sm{arch}_{h}"
    assert len(name) < 190, name  # (merge M2b, T6) CPython looks PyInit_<name> up with <= 200 chars
    return name


def _m3b_hard(raw):
    """(merge M3b) skinny release hardening level of a TINY / TINY2 / MID define tuple (before _t2_map); 0 otherwise."""
    if not isinstance(M3B_HARD, dict):
        return int(M3B_HARD)
    for band in ("TINY", "TINY2", "MID"):
        base = tuple(globals()[band + "_DEFINES"])
        if base and raw[:len(base)] == base:
            return int(M3B_HARD.get(band, 0))
    return 0


def _ext(defines=None):
    """Compile (once per define tuple) and return the extension module."""
    raw = tuple(MAIN_DEFINES if defines is None else defines)
    defines = _t2_map(raw)
    if "@helper0" in defines:  # (merge M2a) the stale MID copy has neither T2's DQ6 decode nor T4's scale decode
        raise RuntimeError('ALT_SRCS["helper0"] predates T2 / T4: MID compiles CUDA_SRC (T2_MID_MAINSRC = 1)')
    if DQ7 and "-DOKC_DQ7=1" not in defines:
        defines = defines + ("-DOKC_DQ7=1",)
    if T2_DQ6 and "-DOKC_T2_DQ6=1" not in defines:  # every build: the unit-order copies are shared by all of them
        defines = defines + ("-DOKC_T2_DQ6=1",)
    hl = _m3b_hard(raw)
    if hl and "-DOKC_WS=1" in defines:  # (merge M3b) skinny ring-slot releases wait on every slot load
        defines = defines + (f"-DOKC_M3B_HARD={hl}",)
    if M3B_HARDH and "-DOKC_T5_HYB=1" in defines:  # (merge M3b) the same in the hybrid's skinny consumer
        defines = defines + (f"-DOKC_M3B_HARDH={int(M3B_HARDH)}",)
    if M3B_HARDW and "-DOKC_WGS=1" in defines:  # (merge M3b) the WGS weight ring's slot releases
        defines = defines + ("-DOKC_M3B_HARDW=1",)
    if M3B_OVR:  # (merge M3b) A/B arms only: "NAME=V,NAME2=" replaces (empty: drops) a -D define already in the tuple
        ov = dict(kv.split("=", 1) for kv in str(M3B_OVR).split(",") if kv)
        defines = tuple(d if d[2:].split("=")[0] not in ov else f"{d.split('=')[0]}={ov[d[2:].split('=')[0]]}"
                        for d in defines if not (d.startswith("-D") and ov.get(d[2:].split("=")[0], None) == ""))
    if PD_WDQ6 and "-DOKC_WGS=1" in defines and "-DOKC_PD_WDQ6=1" not in defines:  # pubdiff: WGS copies in L2
        defines = defines + ("-DOKC_PD_WDQ6=1",)
    if (R3W and "-DOKC_WGS=1" in defines and "-DOKC_R3W=1" not in defines
            and ("-DOKC_T5_HYB=1" not in defines or "-DOKC_T4_SC6=1" in defines)):  # R3-W (hybrid: SC6 only,
        defines = defines + ("-DOKC_R3W=1",)  # its SC8U / PRMT builds spilled 40 / 112 B with it vs 0 / 28 B)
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
            name=_t2_modname(tag, arch, src),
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


def _t4_sc8u_ok(*sfs):
    """T4 SC8U covers every e4m3 byte except NaN (0x7F / 0xFF)."""
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b & 0x7F) == 0x7F).any()):
            return False
    return True


def _t4_sc8u_encode(codes, sf):
    """T4 SC8U (lossless): packed E2M1 codes uint8 [R, K/2] + e4m3 scales [R, K/16] -> (codes', scale codes uint8).

    A nonzero |s| = 1.mmm x 2^E (E in [-9, 8], e4m3 subnormals normalized) becomes ((E + 9) << 3) | mmm, which the
    kernel turns into bf16(|s| x 2^106) with one shift and one LOP3. A negative scale flips the sign bit of its block's
    16 codes (E2M1 is sign-magnitude, so every product is unchanged); a zero scale zeroes its block's codes (scale code
    0). Every decoded weight e2m1' x |s| equals e2m1 x s exactly."""
    b = sf.contiguous().view(torch.uint8).to(torch.int32)
    mag = b & 0x7F
    ex, mt = mag >> 3, mag & 7
    p = (mt >= 2).to(torch.int32) + (mt >= 4).to(torch.int32)        # subnormal: leading bit of mt
    code = torch.where(ex == 0, (p << 3) | ((mt << (3 - p)) & 7), mag + 16)
    zero = mag == 0
    code = torch.where(zero, torch.zeros_like(code), code)
    neg = ((b & 0x80) != 0) & ~zero
    R = codes.shape[0]
    c = codes.contiguous().view(R, -1, 8)                             # 16 codes of a block = 8 bytes
    flip = (neg.to(torch.uint8) * 0x88).unsqueeze(-1)
    keep = ((~zero).to(torch.uint8) * 0xFF).unsqueeze(-1)
    c = (c ^ flip) & keep
    return c.view(R, -1).contiguous(), code.to(torch.uint8).contiguous()


def _t4_weights(weights, lo, cnt):
    """The local experts' codes and scales re-encoded for SC8U, indexable by expert id like the weights."""
    out = dict(weights)
    for name in ("w13", "w2"):
        enc = {e: _t4_sc8u_encode(weights[name][e], weights[name + "_sf"][e]) for e in range(lo, lo + cnt)}
        out[name] = {e: v[0] for e, v in enc.items()}
        out[name + "_sf"] = {e: v[1] for e, v in enc.items()}
    return out


def _t4_sc6_plan(weights, W, lo, cnt):
    """T4 SC6: {kind: {expert: (6-bit codes uint8 [R, K/16], e5min)}} from the SC8U codes, or None when some expert's
    nonzero scales span more than 8 exponents (zero-scale blocks have zero codes and do not count)."""
    plan = {}
    for name in ("w13", "w2"):
        plan[name] = {}
        for e in range(lo, lo + cnt):
            c8 = W[name + "_sf"][e].to(torch.int32)
            zero = (weights[name + "_sf"][e].contiguous().view(torch.uint8) & 0x7F) == 0
            e5 = c8 >> 3
            nz = ~zero
            lo5 = int(e5[nz].min()) if bool(nz.any()) else 0
            hi5 = int(e5[nz].max()) if bool(nz.any()) else 0
            if hi5 - lo5 > 7:
                return None
            c6 = torch.where(zero, torch.zeros_like(c8), ((e5 - lo5) << 3) | (c8 & 7))
            plan[name][e] = (c6.to(torch.uint8).contiguous(), lo5)
    return plan


def _t4_sc6_gs(gs, plan, lo):
    """gs x 2^e5min per expert (exact power-of-two scaling): the SC6 decode is the SC8U one x 2^-e5min."""
    sh = torch.tensor([float(plan[lo + i][1]) for i in range(gs.numel())], device=gs.device)
    return (gs.float() * torch.exp2(sh)).contiguous()


def _t4_pack_sc6_tiny(c6, rows):
    """6-bit codes [R0, K/16] -> per 16-row block 3,072 B: per warp w [lane][W0, W1] then [lane][W2] (see sc6_tiny)."""
    s = c6.index_select(0, rows).to(torch.int64)
    nb = s.shape[0] // 16
    s = s.view(nb, 2, 8, 8, 8, 4).permute(0, 3, 2, 5, 4, 1)          # rb, w, g, t, c, h

    def cc(c, h):
        return s[..., c, h]
    W0 = cc(0, 0) << 4 | cc(0, 1) << 20 | cc(1, 0) << 10 | cc(1, 1) << 26 | (cc(3, 0) & 15) | (cc(3, 1) & 15) << 16
    W1 = cc(4, 0) << 4 | cc(4, 1) << 20 | cc(5, 0) << 10 | cc(5, 1) << 26 | (cc(7, 0) & 15) | (cc(7, 1) & 15) << 16
    W2 = (cc(2, 0) << 4 | cc(2, 1) << 20 | cc(6, 0) << 10 | cc(6, 1) << 26 | (cc(3, 0) >> 4) | (cc(3, 1) >> 4) << 16
          | (cc(7, 0) >> 4) << 2 | (cc(7, 1) >> 4) << 18)
    words = torch.cat((torch.stack((W0, W1), -1).reshape(nb, 8, 64), W2.reshape(nb, 8, 32)), -1)
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
    return words.contiguous().view(torch.uint8).view(-1)


def _t4_pack_sc6_wgs(c6, rows):
    """6-bit codes [R0, K/16] (KPERM3 rows) -> [256-row unit][stage][warpgroup][768 B]: per warp [lane][A] then
    [lane pair][B] (see the WGS SC6 decode)."""
    s = c6.index_select(0, rows).to(torch.int64)
    nub = s.shape[0] // 256
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4).permute(0, 5, 1, 2, 4, 6, 7, 3)  # ub, st, q, warp, g, t, j, h

    def cc(j, h):
        return s[..., j, h]                                               # ub, st, q, warp, g, t
    A = cc(0, 0) << 4 | cc(0, 1) << 20 | cc(1, 0) << 10 | cc(1, 1) << 26 | (cc(2, 0) & 15) | (cc(2, 1) & 15) << 16
    L0 = (cc(3, 0) | (cc(2, 0) >> 4) << 6).reshape(nub, 16, 4, 4, 8, 2, 2)  # (t >> 1, parity)
    L1 = (cc(3, 1) | (cc(2, 1) >> 4) << 6).reshape(nub, 16, 4, 4, 8, 2, 2)
    B = L0[..., 0] | L0[..., 1] << 8 | L1[..., 0] << 16 | L1[..., 1] << 24
    if R3W:  # R3-W BLAY: lane L's bytes (L0 at 4..11, L1 at 20..27) rotated right by 4 (L & 7) into word
        # (L >> 3) * 4 + ((L >> 2) & 1) * 2 + (L & 1); lanes L and L + 2 use disjoint bits of one word
        lane = torch.arange(32, device=s.device)
        r = (lane & 7) * 4
        x = (L0.reshape(nub, 16, 4, 4, 32) << 4) | (L1.reshape(nub, 16, 4, 4, 32) << 20)
        c = ((x >> r) | (x << ((32 - r) % 32))) & 0xFFFFFFFF
        widx = (lane >> 3) * 4 + ((lane >> 2) & 1) * 2 + (lane & 1)
        B = torch.zeros(nub, 16, 4, 4, 16, dtype=torch.int64, device=s.device).index_add_(-1, widx, c)
    words = torch.cat((A.reshape(nub, 16, 4, 4, 32), B.reshape(nub, 16, 4, 4, 16)), -1)
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
    return words.contiguous().view(torch.uint8).view(nub, 16, 4, 768)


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

# T2 L-T2 (T2_DQ6): bit layout "L2" of the unit-order copies, whose decode (dq4u) is 6 ALU + 2 IMAD per word.
# (register R, upper half) -> stored bit of the code's (sign, e1, e0, m); micro/design_cuda/layout_verify_L2.py
T2_DQ6 = 1
# pubdiff PD_WDQ6: the WGS copies use layout L2 too (-DOKC_PD_WDQ6=1 on every -DOKC_WGS=1 build; see mk_pd.py)
# (merge M3b) every skinny ring-slot release waits on every load of its slot: -DOKC_M3B_HARD=M3B_HARD[band] on the TINY /
# TINY2 / MID builds (1: arrive predicated on the unit's accumulators, 2: on the AND of one register of every slot
# load, at the base position), -DOKC_M3B_HARDH=M3B_HARDH on the hybrid (1: accumulators,
# 2: its 6 loads, right after them, 3 / 4 / 5: its loads, after chunk 0 / 1 / 2)
M3B_HARD = {"TINY": 2, "TINY2": 1, "MID": 1}  # TINY: 2 (d1 / bs2 faster than 1), TINY2 / MID: 1 (tracks/merge/LOG.md); an int sets every band
M3B_HARDH = 3
R4H_OPTS = {'SKE': 1, 'HFN': 1, 'HSN': 1, 'RW': 1}  # (R4-H, tracks/r4h/LOG.md) {KEY: value} -> -DOKC_R4H_KEY=value on the hybrid build only; {} = M3d1
R5B_OPTS = {'GJ': 1, 'RT': 1, 'FB': 3, 'JR': 3, 'R4H_GBA': 1}  # (R5-b, tracks/r5b/LOG.md) {KEY: value} -> -DOKC_R5B_KEY=value on the MAIN (WGS) build only; {} = M3e
M3B_HARDW = 0  # (merge M3b) the same for the WGS weight ring (-DOKC_M3B_HARDW on every WGS build)
M3B_OVR = ""  # A/B arms only: "NAME=V,NAME2=" -> _ext replaces (empty: drops) those -D defines of every build
PD_WDQ6 = True
R3W = True  # R3-W: -DOKC_R3W=1 on every WGS build (MAIN + hybrid); the WGS SC6 pair words in the BLAY layout
_L2_LAY = {(0, 0): (15, 8, 7, 6), (0, 1): (31, 24, 23, 22), (1, 0): (12, 5, 4, 3), (1, 1): (28, 21, 20, 19),
           (2, 0): (9, 2, 1, 0), (2, 1): (25, 18, 17, 16), (3, 0): (27, 26, 30, 29), (3, 1): (11, 10, 14, 13)}
_POS6 = {(R, up, b): _L2_LAY[(R, up)][3 - b] for R in range(4) for up in range(2) for b in range(4)}
assert sorted(_POS6.values()) == list(range(32))


def _split_nibbles(codes, rows):
    """Packed uint8 codes (2 per byte) for the given rows -> (nibbles, R).

    nibbles is [R, K]: one 4-bit E2M1 code per entry, low nibble first.
    """
    c = codes.index_select(0, rows)
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
    return nib, c.shape[0]


def _scatter_code_bits(word, code, reg, up, pos=None):
    """OR one code's 4 bits into `word` at the positions for (reg, up)."""
    pos = _POS if pos is None else pos
    for b in range(4):
        word |= ((code >> b) & 1) << pos[(reg, up, b)]
    return word


def _pack_codes(codes, rows, pos=None):
    """codes uint8 [R0, K/2] (one expert), rows: LongTensor row order (R). Returns int32 words
    laid out [rb][w][c][g][t][s] (uint4 per lane per chunk). pos: bit layout (default _POS; T2_DQ6 copies: _POS6)."""
    nib, R = _split_nibbles(codes, rows)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4)  # rb, h, g, w, c, t, s, j
    n = n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)  # rb, w, c, g, t, s, h, j
    word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
    for Rg, (h, j0) in enumerate(_REG_HJ):
        for up in range(2):
            code = n[..., h, j0 + up]
            word = _scatter_code_bits(word, code, Rg, up, pos)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _pack_scales(sf, rows, t4=False):
    """sf fp8 [R0, K/16] -> bytes [rb][w][g][t][c][h] (t4: [rb][w][g][t][c >> 1][h][c & 1], the SC8U scale words)."""
    s = sf.view(torch.uint8).index_select(0, rows)
    R = s.shape[0]
    nb = R // 16
    if t4:
        s = s.view(nb, 2, 8, 8, 4, 2, 4)  # rb, h, g, w, cp, cl, t
        s = s.permute(0, 3, 2, 6, 4, 1, 5).contiguous()  # rb, w, g, t, cp, h, cl
        if not T4_ROT:
            return s.view(-1)
        q = s.to(torch.int64)  # OKC_T4_ROT word: s_g8(G1) >> 4 | s_g(G0) << 4 | s_g(G1) << 12 | s_g8(G0) << 20 | s_g8(G1) << 28
        w = (q[..., 1, 1] >> 4) | q[..., 0, 0] << 4 | q[..., 0, 1] << 12 | q[..., 1, 0] << 20 | (q[..., 1, 1] & 15) << 28
        w = torch.where(w >= 2 ** 31, w - 2 ** 32, w).to(torch.int32)
        return w.contiguous().view(torch.uint8).view(-1)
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
    s = scales.contiguous().view(nblk, -1)  # 4 KB (A1 / SC8U) or 3 KB (T4 SC6) of scales
    return torch.cat([c, s], dim=1).contiguous().view(-1)


def _pack_codes_nat(codes, rows, pos=None):
    pos = _PD_WPOS if pos is None else pos  # pubdiff PD_WDQ6: prepare() sets _PD_WPOS = _POS6 around the WGS copies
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
            word = _scatter_code_bits(word, code, Rg, up, pos)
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


_PD_WPOS = None  # pubdiff PD_WDQ6: bit layout of the WGS copies (None = _POS, DQ7), set only inside prepare()


def _wgs_copy(codes, sf, rows, t4=False):  # t4: 1 = SC8U scale words, 2 = SC6 (sf = 6-bit codes)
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
    if t4 == 2:
        s = _t4_pack_sc6_wgs(sf, rows)
    elif t4:  # T4 SC8U scale words: [j >> 1][h][j & 1] per lane
        s = s.view(nub, 4, 4, 2, 8, 16, 4, 2, 2)                      # ub, q, warp, h, g, st, t, jp, jl
        s = s.permute(0, 5, 1, 2, 4, 6, 7, 3, 8).contiguous().view(nub, 16, 4, 1024)
    else:
        s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)  # ub, st, q, warp, g, t, j, h (KPERM3)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


def _main_defines(sfx):
    """The MAIN variant's defines for this weight set: the WGS build needs
    the PRMT scale decode, so without it fall back to the mma.sync build."""
    if not sfx and "-DOKC_WGS=1" in tuple(MAIN_DEFINES):
        return MAIN_FALLBACK_DEFINES
    r5b = tuple(f"-DOKC_{k}={int(v)}" if k.startswith("R4H_") else f"-DOKC_R5B_{k}={int(v)}"
                for k, v in sorted(dict(R5B_OPTS).items()) if int(v))  # (R5-b) MAIN only
    return tuple(MAIN_DEFINES) + tuple(T9_DEFS) + r5b  # (merge M2b) T9's final pass / bf16 y in the WGS build


def _wgs_on():
    """True if any compiled variant uses the WGS (RS-wgmma) kernel, which
    needs the extra WGS weight copies in state["w"]."""
    return any("-DOKC_WGS=1" in tuple(d) for d in (MAIN_DEFINES, TINY_DEFINES, TINY2_DEFINES, MID_DEFINES))


def _build_all(mods):
    """Build every variant kernel_fn may pick, concurrently, before prepare()
    returns. Each load_inline call has its own build directory and file lock
    and runs nvcc / c++ in subprocesses, so the builds overlap: a cold
    prepare() costs about one build (MAIN, the longest, ~57 s on an H200 host)
    instead of the sum of four (~178 s). Sources, flags and the variant list
    are unchanged; a build error propagates as before. Peak host RAM of the
    four builds together is ~14.5 GB (one build ~4 GB)."""
    import concurrent.futures
    todo = [tuple(d) for d in mods]
    torch.cuda.get_device_capability()  # CUDA initialized on this thread before the workers query it
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(todo))) as ex:
        list(ex.map(_ext, todo))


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
    wAu, wBu = [], []   # codes of the unit-order copies (T2_DQ6: layout L2, else the same words as wA / wB)
    t4 = T4_SC8U and _t4_sc8u_ok(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    W = _t4_weights(weights, lo, cnt) if t4 else weights  # T4 SC8U: re-encoded codes / scale codes
    sc6 = _t4_sc6_plan(weights, W, lo, cnt) if t4 and T4_SC6 else None  # T4 SC6: 6-bit codes + window offsets
    for e in range(lo, lo + cnt):
        wA.append(_pack_codes(W["w13"][e], rowsA))
        sA.append(_pack_scales(W["w13_sf"][e], rowsA, t4))
        wB.append(_pack_codes(W["w2"][e], rowsB))
        sB.append(_pack_scales(W["w2_sf"][e], rowsB, t4))
        # (merge M2a) the L2 unit copies are packed from T4's re-encoded codes too: their scale words hold |s| codes
        wAu.append(_pack_codes(W["w13"][e], rowsA, _POS6) if T2_DQ6 else wA[-1])
        wBu.append(_pack_codes(W["w2"][e], rowsB, _POS6) if T2_DQ6 else wB[-1])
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
        "w": [torch.cat(wA), torch.cat(sA), weights["w13_gs"][lo:lo + cnt].contiguous().clone(),
              torch.cat(wB), torch.cat(sB), weights["w2_gs"][lo:lo + cnt].contiguous().clone(),
              lut.contiguous(), weights["post_norm_w"].contiguous().clone(),
              torch.cat([_fat_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_fat_order(a, b) for a, b in zip(wB, sB)]),
              torch.cat([_unit_order(a, b) for a, b in zip(wAu, sA)]), torch.cat([_unit_order(a, b) for a, b in zip(wBu, sB)])],
        "lo": lo, "cnt": cnt, "scratch": _make_scratch(dev),
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
    }
    global _PD_WPOS
    # pubdiff PD_WDQ6: layout L2 (the WGS kernel decodes with dq4l2) only when a WGS build will read these copies
    # (SC8U / SC6, or PRMT scales); the mma.sync fallback MAIN (no scale suffix) reads them as DQ7 (fat nat path)
    _PD_WPOS = _POS6 if PD_WDQ6 and (t4 or (PRMT_SCALES and _scales_prmt_exact(weights["w13_sf"][lo:lo + cnt],
                                                                              weights["w2_sf"][lo:lo + cnt]))) else None
    if _wgs_on():  # w[12], w[13]: the WGS copies (one more copy of the weights, laid out per 64-row unit)
        if sc6 is not None:  # T4 SC6: 768 B of scales per warpgroup stage
            state["w"].append(torch.cat([_wgs_copy(W["w13"][e], sc6["w13"][e][0], _kperm_rows(rowsA), 2) for e in range(lo, lo + cnt)]))
            state["w"].append(torch.cat([_wgs_copy(W["w2"][e], sc6["w2"][e][0], rowsB, 2) for e in range(lo, lo + cnt)]))
        else:
            state["w"].append(torch.cat([_wgs_copy(W["w13"][e], W["w13_sf"][e], _kperm_rows(rowsA), t4) for e in range(lo, lo + cnt)]))
            state["w"].append(torch.cat([_wgs_copy(W["w2"][e], W["w2_sf"][e], rowsB, t4) for e in range(lo, lo + cnt)]))
    _PD_WPOS = None
    del W
    prmt = PRMT_SCALES and _scales_prmt_exact(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    state["sfx"] = ("-DOKC_PRMTSC=1",) if prmt else ()
    if t4:
        state["sfx"] = ("-DOKC_T4_SC8U=1",) + tuple(T4_EXTRA)  # every band, any scale bytes: no LUT / mma.sync fallback
    if sc6 is not None:  # T4 SC6: unit copies with 3 KB of 6-bit scales; window offsets folded into the gs copies
        st_w = state["w"]
        st_w[2] = _t4_sc6_gs(st_w[2], sc6["w13"], lo)
        st_w[5] = _t4_sc6_gs(st_w[5], sc6["w2"], lo)
        pk = _t4_pack_sc6_tiny if T4_SC6T else (lambda c6, rows: _pack_scales(c6, rows, True))
        # (merge M2a) wAu / wBu: the DQ6 (L2) code layout of the unit copies
        st_w[10] = torch.cat([_unit_order(wAu[i], pk(sc6["w13"][lo + i][0], rowsA)) for i in range(cnt)])
        st_w[11] = torch.cat([_unit_order(wBu[i], pk(sc6["w2"][lo + i][0], rowsB)) for i in range(cnt)])
        state["sfx"] = ("-DOKC_T4_SC6=1",) + (("-DOKC_T4_SC6T=1",) if T4_SC6T else ()) + tuple(T4_EXTRA)
    if _r3k_any("W2P"):  # R3-K W2P: w[14] = w[11] permuted to (expert, pair, half) phase-B units
        assert len(state["w"]) == 14, "R3-K W2P: w[14] follows the WGS copies"
        w11 = state["w"][11].view(torch.uint8)
        ub = w11.numel() // (cnt * 256)
        hc, hs = 16384, (ub - 32768) // 2
        u = w11.view(cnt, 128, 2, ub)
        cod = u[..., :2 * hc].reshape(cnt, 128, 2, 2, hc).permute(0, 1, 3, 2, 4).reshape(cnt, 128, 2, 2 * hc)
        scl = u[..., 2 * hc:].reshape(cnt, 128, 2, 2, hs).permute(0, 1, 3, 2, 4).reshape(cnt, 128, 2, 2 * hs)
        state["w"].append(torch.cat([cod, scl], dim=-1).contiguous().view(-1))
    mods = [tuple(_main_defines(state["sfx"])) + state["sfx"]]
    for d in (TINY_DEFINES, TINY2_DEFINES, MID_DEFINES):
        if d and (state["sfx"] or "-DOKC_WGS=1" not in tuple(d)):  # the WGS build needs the PRMT scale decode
            mods.append(tuple(d) + state["sfx"])
    if T5_HYB and state["sfx"]:
        mods.append(_t5_defines(state["sfx"]))
    _build_all(mods)
    torch.cuda.synchronize()
    if DIAG:
        _diag(state, weights)
    return state


def _t5_defines(sfx):
    """The T5 hybrid MAIN variant's defines: the MAIN build's (T3 levers + T9_DEFS) minus T5_DROP, + -DOKC_T5_HYB=1 +
    T5_DEFINES + the scale suffix (merge M2b)."""
    drop = tuple("-D" + n.strip() + "=" for n in str(T5_DROP).split(",") if n.strip())
    base = tuple(d for d in tuple(MAIN_DEFINES) + tuple(T9_DEFS) if not d.startswith(drop or ("\x00",)))
    r4h = tuple(f"-DOKC_R4H_{k}={int(v)}" for k, v in sorted(dict(R4H_OPTS).items()) if int(v))  # (R4-H)
    return base + ("-DOKC_T5_HYB=1",) + tuple(T5_DEFINES) + r4h + tuple(sfx)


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
    if x.data_ptr() & 15:  # the kernel loads x 16 B at a time (an offset view gets an aligned copy)
        x = x.clone()
    M = x.shape[0]
    assert cfg["local_start"] == state["lo"] and cfg["local_count"] == state["cnt"]
    ids = data["topk_ids"].to(torch.int32).contiguous()
    if ids.data_ptr() & 15:  # the WGS routing loads topk_ids 16 B at a time (an offset view gets an aligned copy)
        ids = ids.clone()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=x.device)
    sfx = state.get("sfx", ())
    if T5_HYB and sfx and T5_HYB_MIN_M <= M <= T5_HYB_MAX_M:
        ext = _ext(_t5_defines(sfx))  # T5 hybrid MAIN window (checked first: T5_HYB_MIN_M may reach into the TINY bands)
    elif TINY_DEFINES and M <= TINY_MAX_M:
        ext = _ext(tuple(TINY_DEFINES) + sfx)
    elif TINY2_DEFINES and M <= TINY2_MAX_M and (sfx or "-DOKC_WGS=1" not in tuple(TINY2_DEFINES)):
        ext = _ext(tuple(TINY2_DEFINES) + sfx)  # (the WGS build needs the PRMT scale decode: else MID/MAIN)
    elif MID_DEFINES and M <= MID_MAX_M:
        ext = _ext(tuple(MID_DEFINES) + sfx)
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
ALT_SRCS["helper0"] = '\n// ---------------------------------------------------------------- roadmap\n// Compile-time knobs (the OKC_* values the host actually passes, plus\n// defaults for the rest) -> Params / Smem -> small helpers (dequant,\n// mma, mbarrier, L2 hints) -> route() -> skinny ring (two variants:\n// dynamic-pool SKDYN / static, see below) -> fat stream (cp.async +\n// mma.sync, wgmma variant) -> WS helper warp -> WGS (RS-wgmma,\n// producer/consumer) -> run_phase -> moe_fused -> C++ launcher okc_run.\n// v2: dead #if branches pruned for the only builds the host compiles\n// (MAIN / TINY / TINY2 / MID, each with and without -DOKC_PRMTSC=1, plus\n// the MAIN fallback; BW with no -D), sm_90a only; dead functions,\n// defines and BW switch cases removed. Taken-path code is unchanged.\n// muse_moe_w4a16 v2: one persistent kernel: routing prologue, GEMM1+SwiGLU, GEMM2+norm stats, final norm/sum.\n#include <cuda_bf16.h>\n#include <type_traits>\n#include <cuda_runtime.h>\n#include <stdint.h>\n#define OKC_DEBUG 0\n#define OKC_USE_TMA 1\n#ifndef OKC_NACC\n#define OKC_NACC 2\n#endif\n#define OKC_RLOAD 1  // routing: all topk_ids loads issued before the smem stores\n                     // OKC_FTSC2; the TINY builds measured -0.5%, so off by default)\n#define OKC_F1EARLY 1  // tiny builds: FAST1 warp issues its topk loads before lane 0\'s barrier inits\n#define OKC_WGSFINSS 1  // WGS: the final pass forms each route\'s sum of squares (the phase-B epilogue only writes y)\n#ifndef OKC_FINCOL\n#define OKC_FINCOL 1\n#endif\n#define OKC_WGMIN 9\n#define OKC_XPRE 1\n#define FAST1_ARCH 1\n#ifndef OKC_FAST1\n#define OKC_FAST1 3\n#endif\n#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY && FAST1_ARCH && OKC_USE_TMA)\n#ifndef OKC_CPFF\n#define OKC_CPFF 1\n#endif\n#ifndef OKC_FCOSTBB\n#define OKC_FCOSTBB OKC_FCOSTB\n#endif\n#define OKC_FCOSTSB OKC_FCOST\n#define OKC_DYN 1\n#ifndef OKC_DYNK\n#define OKC_DYNK 4\n#endif\n#define OKC_TDYN 0\n#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)\n#define OKC_FT_T 64\n#ifndef OKC_SPLIT\n#define OKC_SPLIT 0  // skinny-only build with experts of > SK_T tokens split into <= SK_T-token jobs (MID, Oct 26)\n#endif\n#ifndef OKC_TINY\n#define OKC_TINY 0\n#endif\n#ifndef OKC_NW\n#define OKC_NW 8\n#endif\n#ifndef OKC_EARLYN\n#define OKC_EARLYN 1\n#endif\n#define OKC_BIGM 64\n#define OKC_XPF 0\n#ifndef OKC_CPF\n#define OKC_CPF 1\n#endif\n#define OKC_FATSTATIC 1\n#define OKC_FCOST 40\n#ifndef OKC_FCOSTB\n#define OKC_FCOSTB 40\n#endif\n#ifndef OKC_WS\n#define OKC_WS 0  // tiny build: one extra helper warp issues the ring\'s TMA copies and runs every skinny epilogue\n#endif\n#define OKC_WGSX 0  // dev: 1 = WGS without the wgmma, 2 = WGS phases skipped\n#ifndef OKC_WGS\n#define OKC_WGS 0  // tiny build on RS-wgmma: 4 consumer warpgroups split K of 64-row units, plus a TMA producer warp\n#endif\n#define SILU_DIV(a, b) __fdividef((a), (b))\n#ifndef OKC_UWARP\n#define OKC_UWARP 1  // warp index through a shuffle, so ptxas can keep warp-derived values in uniform registers\n#endif\n#if OKC_UWARP\n#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)\n#else\n#define WARP_IDX(t) ((t) >> 5)\n#endif\n#ifndef OKC_PRMTSC\n#define OKC_PRMTSC 0\n#endif\n#ifndef OKC_FINPF\n#define OKC_FINPF 0   // skinny builds: final item\'s topk_w / pos before the barrier, ss + ybuf loads batched (Oct 26, bf16)\n#endif\n#define OKC_WSNR 4  // partial-sum buffers between the compute warps and the helper warp\n#define OKC_NOLOAD 0\n\nnamespace okc {\n\n#ifndef OKC_L2H\n#define OKC_L2H 1\n#endif\n#if OKC_L2H\n// L2 policies (CUTLASS CacheHintSm90): weights stream through once (evict first); inter and ybuf are re-read later in\n// the same call (evict last). Hints only: the math and the memory traffic\'s results are unchanged.\n#define L2H_SUFFIX ".L2::cache_hint"\n#define L2H_OPERAND ", %4"\n#define L2H_ARG , "l"(0x12F0000000000000ull)\n__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) {\n  asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;\\n" ::"l"(a), "h"(*reinterpret_cast<unsigned short*>(&v)), "l"(0x14F0000000000000ull) : "memory");\n}\n__device__ __forceinline__ void st_keep_f32(float* a, float v) {\n  asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\\n" ::"l"(a), "f"(v), "l"(0x14F0000000000000ull) : "memory");\n}\n#else\n#define L2H_SUFFIX ""\n#define L2H_OPERAND ""\n#define L2H_ARG\n__device__ __forceinline__ void st_keep_bf16(__nv_bfloat16* a, __nv_bfloat16 v) { *a = v; }\n__device__ __forceinline__ void st_keep_f32(float* a, float v) { *a = v; }\n#endif\n\nconstexpr int HD = 4096, ID = 4096;\nconstexpr int NW = OKC_NW, NT = NW * 32;\nconstexpr int NTL = NT + (OKC_WGS ? 64 : OKC_WS ? 32 : 0);  // + helper warp (WS) | weights and x producer warps (WGS)  // launched: NT compute threads (+ helper warp | WGS producer warp + epilogue warpgroup)\n#ifndef OKC_WSH0\n#define OKC_WSH0 0\n#endif\n#if OKC_WSH0\n#define TIDX ((int)((threadIdx.x + NT) % NTL))\n#else\n#define TIDX ((int)threadIdx.x)\n#endif\nconstexpr int NRB = OKC_WS ? OKC_WSNR : 2;   // cross-warp partial-sum buffers\n#if OKC_WS || OKC_WGS\n// CTA barrier over the NT compute threads only (the helper warp syncs with them through mbarriers and barrier 2)\n#define CTA_SYNC() asm volatile("bar.sync 1, %0;\\n" ::"n"(NT) : "memory")\n#define WS_JOIN() asm volatile("bar.sync 2, %0;\\n" ::"n"(NTL) : "memory")\n#else\n#define CTA_SYNC() __syncthreads()\n#endif\nconstexpr int NCH = 64 / NW;     // 64-K chunks per warp in a skinny unit (4096 / NW K per warp)\n#define OKC_SKT 8\nconstexpr int SK_T = OKC_SKT;   // max tokens of a skinny job (8: 1 n-tile; 16: 2 n-tiles via smem x)\nconstexpr int RED_W = OKC_SKT > 8 ? 8 : 4;\nstatic_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");\nconstexpr int FT_T = OKC_FT_T;   // max tokens of a fat job (longer jobs are split into chunks)\nconstexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;   // 16-row blocks\nconstexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;\nconstexpr int RB_A_LOG = 9, RB_B_LOG = 8;\nstatic_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");\nconstexpr int BFLAG = 1 << 30;  // uslot: a phase-B unit prefetched at the end of phase A\n// dynamic tail: the last pool units of a phase\'s skinny work are claimed at run time (OKC_DYNK per CTA)\n__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * OKC_DYNK; return SKDYN ? (d < nS ? d : nS) : 0; }\nstatic_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");\nstatic_assert(OKC_NSF <= 7 && OKC_NS <= 5, "barrier slots");   // 256-row blocks (fat units)\nconstexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;\nconstexpr int KS = 256;         // fat: K per x stage (4 chunks)\nconstexpr int XP_FT = KS + 8;   // fat x row pitch (bf16)\nconstexpr float TWO62 = 4.611686018427388e18f;\n\nstruct Params {\n  const uint4* wA; const uint4* sA; const float* gsA;\n  const uint4* wB; const uint4* sB; const float* gsB;\n  const uint32_t* lut; const __nv_bfloat16* normw;  // post_norm_w as given (bf16); 1 + w is formed in FP32 here\n  const unsigned char* wAf; const unsigned char* wBf;  // fat-order weight copies (36 KB per k-stage)\n  const unsigned char* wAu; const unsigned char* wBu;  // unit-contiguous copies (36 KB per 16-row block)\n  const unsigned char* wAn; const unsigned char* wBn;  // natural-k fat copies (wgmma path)\n  const unsigned char* wAs; const unsigned char* wBs;  // WGS copies: [256-row unit][stage][warpgroup][9 KB]\n  __nv_bfloat16* xA; __nv_bfloat16* xB;  // WGS: per job, per stage x / inter in wgmma B layout [stage][n8][k8][8][8]\n  int* xready;                           // WGS: per job, rows of xA written\n  int* doneAs;                           // WGS: per (job, phase-B stage), phase-A warpgroup epilogues done (8 = ready)\n  uint32_t zero;  // always 0 (opaque to the compiler)\n  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;\n  int M, lo, nloc;\n  int* ctr;        // [8]: 0 ctrA, 1 ctrB, 2 barrier, 3 exit\n  int* doneA;      // [JMAX]\n  __nv_bfloat16* inter;  // [EMAX, ID]\n  float* ybuf;     // [EMAX, HD]\n  float* ss;       // [EMAX] copy 0 of the per-token sums of squares (copy 1: ss1); a launch uses copy gen & 1\n  float* ss1;      // [EMAX]\n  __nv_bfloat16* out;\n  unsigned long long* dbg;\n};\n\nstruct Smem {\n  uint32_t lut[256];\n#if !OKC_WGS\n  float red[NRB][NW][32][RED_W];  // per-unit cross-warp partial sums\n#else\n  float red[1][1][1][RED_W];      // (the skinny paths that use it are not run in WGS builds)\n#endif\n#if OKC_WS\n  uint64_t wse[8], wsrf[8], wsre[8];  // WS: ring slot released by all compute warps / partials ready / buffer free\n  int wsr[4];                          // WS: this CTA\'s phase A and phase B unit ranges\n#endif\n#if OKC_WGS\n  uint64_t bars[24];  // WGS: 0..3 weights full, 4..7 weights empty, 8..15 x full, 16..23 x empty\n  int wglast[4];      // WGS: this warpgroup completed a split unit\n  int wcp[JMAX + 1];  // WGS: phase-A cost prefix per job\n  int wcpB[JMAX + 1]; // WGS: phase-B cost prefix per job\n  int jrow[JMAX + 1]; // WGS: first padded row of each job in xA / xB (rows padded to 8 per job)\n  uint32_t wtot;      // WGS: phase-A total cost\n  uint32_t wtotB;     // WGS: phase-B total cost\n#else\n  uint64_t bars[12];  // 0..4 skinny ring (NS <= 5), 5..11 fat ring (NSF <= 7)\n#endif\n#if OKC_WGS\n  int wgr[4];         // WGS: this CTA\'s phase A and phase B unit ranges\n#endif\n  int seq, fseq, preissued, preissuedB;\n  int fcnt[32];     // OKC_SPLIT: FAST1 per-expert entry counts (the preissue\'s job -> expert map)\n  void* xbuf_ptr;\n  int cnt[64], off[64];\n  int wc[NW][32];\n  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];\n  int njF, njS;\n  int gen;          // the grid barrier\'s generation at launch start (+1 per launch): picks this launch\'s ss copy\n  float* ssp;       // this launch\'s ss copy\n  int uslot[8];    // unit id per skinny ring slot (-1: none; BFLAG | v: phase-B unit prefetched in phase A)\n  int dync[JMAX];  // phase A: pool units this CTA processed, per job (credited to doneA at the end of phase A)\n  signed char eid[EMAX];\n  short ent[EMAX];   // sorted entries (token*8+slot) by expert\n  short pos[EMAX];   // entry -> pair position, -1 if not local\n};\n\n// floor(a * c / G) without an integer divide (per-launch code runs from a cold instruction cache, where the divide\n// subroutines cost ~1 us): a * c < 2^24, rG ~ 1 / G, then an exact +-1 fix-up\n__device__ __forceinline__ int muldiv_g(int a, int c, int G, float rG) {\n  const int p = a * c;\n  int q = __float2int_rz((float)p * rG);\n  if (q * G > p) --q;\n  else if ((q + 1) * G <= p) ++q;\n  return q;\n}\n__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {\n  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));\n  return *reinterpret_cast<uint32_t*>(&r);\n}\n// a x (b.lo, b.lo) and a x (b.hi, b.hi): the broadcast folds into the HMUL2 operand (.H0_H0 / .H1_H1)\n__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {\n  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));\n  return *reinterpret_cast<uint32_t*>(&r);\n}\n__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {\n  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));\n  return *reinterpret_cast<uint32_t*>(&r);\n}\n\n__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,\n                                         uint32_t b1) {\n  asm volatile(\n      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])\n      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));\n}\n__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {\n  uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);\n  int sz = valid ? 16 : 0;\n  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" ::"r"(s), "l"(gmem), "r"(sz));\n}\n__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\\n" ::); }\ntemplate <int N>\n__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\\n" ::"n"(N)); }\n__device__ __forceinline__ unsigned long long gtimer() {\n  unsigned long long t;\n  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));\n  return t;\n}\n#define DBG(k) do { if (OKC_DEBUG && TIDX == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)\nextern __shared__ __align__(16) unsigned char smem_raw[];\n__device__ __forceinline__ float* ss_cur();  // this launch\'s ss copy (defined after Smem users)\n__device__ __forceinline__ int ld_acquire(const int* p) {\n  int v;\n  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\\n" : "=r"(v) : "l"(p));\n  return v;\n}\n\n// Dequantize one 32-bit word (8 E2M1 codes) into the 4 bf16x2 A-fragment registers (values e2m1 * 2^-126).\n// Prepacked bit layout (see _pack_codes): r0 = q & M, r1 = rotr(q,6) & M, r2 = rotr(q,10) & M,\n// r3 = (rotl(q,4) & 0x81808180) | (rotr(q,4) & 0x00400040), M = 0x81C081C0.\n__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {\n  constexpr uint32_t M = 0x81C081C0u;\n  r0 = q & M;\n  r1 = __funnelshift_r(q, q, 6) & M;\n  r2 = __funnelshift_r(q, q, 10) & M;\n  // DQ7 bit layout (template DQ7 = True): 7 ALU + 2 IMAD.SHL per 8 weights. Register sources partition the word:\n  // r0 bits as stored, r1 = word << 4, r2 = rotl 10, r3 = word << 6 (6 bits) | rotl 14 (the two e1 bits)\n  r1 = (q * 16u) & M;\n  r2 = __funnelshift_l(q, q, 10) & M;\n  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);\n  return;\n  // bits kept by 0x81808180 never wrap, so the left rotate is a plain shift: as a multiply it runs on the FMA pipe\n  // (IMAD.SHL) instead of the ALU pipe the rest of the decode saturates\n  r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);\n}\n\n\n// ---------------------------------------------------------------- routing prologue (every CTA, identical result)\n__device__ void early_issue(const Params& p, Smem& S);\n__device__ void route(const Params& p, Smem& S) {\n  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);\n  const int E = p.M * 8;\n  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;\n  const int i0 = warp * CH, i1 = min(E, i0 + CH);\n  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;\n#if OKC_RLOAD && OKC_WGS  // (the small builds lose 1-2% with it: their E is at most 256)\n  {  // 16 B loads (E = 8 M; the launcher checks the alignment): one or two per thread, all issued before the stores\n    constexpr int LPT = (EMAX / 4 + NT - 1) / NT;\n    int4 ev[LPT];\n    const int E4 = E >> 2;\n#pragma unroll\n    for (int k = 0; k < LPT; ++k) {\n      const int i4 = tid + k * NT;\n      ev[k] = i4 < E4 ? __ldg(reinterpret_cast<const int4*>(p.topk_ids) + i4) : make_int4(0, 0, 0, 0);\n    }\n#pragma unroll\n    for (int k = 0; k < LPT; ++k) {\n      const int i4 = tid + k * NT;\n      if (i4 < E4) {\n        const int v[4] = {ev[k].x - p.lo, ev[k].y - p.lo, ev[k].z - p.lo, ev[k].w - p.lo};\n        char4 c;\n        c.x = (signed char)((v[0] >= 0 && v[0] < p.nloc) ? v[0] : -1);\n        c.y = (signed char)((v[1] >= 0 && v[1] < p.nloc) ? v[1] : -1);\n        c.z = (signed char)((v[2] >= 0 && v[2] < p.nloc) ? v[2] : -1);\n        c.w = (signed char)((v[3] >= 0 && v[3] < p.nloc) ? v[3] : -1);\n        *reinterpret_cast<char4*>(&S.eid[i4 * 4]) = c;\n      }\n    }\n  }\n#else\n#pragma unroll 8\n  for (int i = tid; i < E; i += NT) {\n    int e = __ldg(p.topk_ids + i) - p.lo;\n    S.eid[i] = (signed char)((e >= 0 && e < p.nloc) ? e : -1);\n  }\n#endif\n  CTA_SYNC();\n  for (int base = i0; base < i1; base += 32) {\n    const int i = base + lane;\n    const int e = (i < i1) ? (int)S.eid[i] : -1;\n    const unsigned peers = __match_any_sync(0xffffffffu, e);\n    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);\n  }\n  CTA_SYNC();\n  if (warp == 0) {\n    int c[NW];\n    int tot = 0;\n#pragma unroll\n    for (int w = 0; w < NW; ++w) { c[w] = (lane < p.nloc) ? S.wc[w][lane] : 0; tot += c[w]; }\n    int incl = tot;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, d); if (lane >= d) incl += v; }\n    int off = incl - tot;\n    S.cnt[lane] = tot;\n    S.off[lane] = off;\n    int o2 = off;\n#pragma unroll\n    for (int w = 0; w < NW; ++w) { S.wc[w][lane] = o2; o2 += c[w]; }\n    // jobs: fat (cnt > SK_T, chunks of FT_T) first, then skinny (0 < cnt <= SK_T); expert order within each\n#if OKC_SPLIT\n    static_assert(OKC_TINY, "OKC_SPLIT: skinny-only (tiny-style) build");\n    const int nfj = 0;\n    const int nsj = (tot + SK_T - 1) / SK_T;   // ceil(tot / 8) jobs of <= 8 tokens; a split expert re-streams its weights\n#else\n    const int nfj = tot > SK_T ? (tot + FT_T - 1) / FT_T : 0;\n    const int nsj = (tot > 0 && tot <= SK_T) ? 1 : 0;\n#endif\n    int fi = nfj, si = nsj;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      int v1 = __shfl_up_sync(0xffffffffu, fi, d), v2 = __shfl_up_sync(0xffffffffu, si, d);\n      if (lane >= d) { fi += v1; si += v2; }\n    }\n    const int nfTot = __shfl_sync(0xffffffffu, fi, 31), nsTot = __shfl_sync(0xffffffffu, si, 31);\n    int fj = fi - nfj, sj = nfTot + si - nsj;\n    for (int q = 0; q < nfj; ++q) {\n      S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);\n    }\n#if OKC_SPLIT\n    for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); }\n#else\n    if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }\n#endif\n    if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }\n    __syncwarp();\n#if !OKC_WGS  // (the WGS build has no fat queue)\n    // fat queue order: largest n-tile count first (LPT), stable by job index\n    int pos = 0;\n    for (int key = FT_T / 8; key >= 1; --key) {\n      for (int f0 = 0; f0 < nfTot; f0 += 32) {\n        const int f = f0 + lane;\n        const bool m = f < nfTot && ((S.jC[f] + 7) >> 3) == key;\n        const unsigned bal = __ballot_sync(0xffffffffu, m);\n        if (m) S.forder[pos + __popc(bal & ((1u << lane) - 1u))] = f;\n        pos += __popc(bal);\n      }\n    }\n#endif\n  }\n  CTA_SYNC();\n  early_issue(p, S);\n  for (int base = i0; base < i1; base += 32) {\n    const int i = base + lane;\n    const int e = (i < i1) ? (int)S.eid[i] : -1;\n    const unsigned peers = __match_any_sync(0xffffffffu, e);\n    if (e >= 0) {\n      const int q = S.wc[warp][e] + __popc(peers & ((1u << lane) - 1u));\n      S.ent[q] = (short)i;\n      S.pos[i] = (short)q;\n    } else if (i < i1) {\n      S.pos[i] = -1;\n    }\n    __syncwarp();\n    if (e >= 0 && lane == __ffs(peers) - 1) S.wc[warp][e] += __popc(peers);\n    __syncwarp();\n  }\n  CTA_SYNC();\n}\n\n// ---------------------------------------------------------------- epilogues (one 16-row block, tokens 2t,2t+1 of n-tile)\n// r[0..1] rows g (gate / out row n0), r[2..3] rows g+8 (up / out row n1), tokens tk0 = 2t, 2t+1 relative to tile\n__device__ __forceinline__ float probe_q(float v) {\n  return v;\n}\n__device__ __forceinline__ void epi_A(const Params& p, int pstart, int ntok, int tok0, int col, float gsc, const float* r) {\n#pragma unroll\n  for (int h = 0; h < 2; ++h) {\n    int tk = tok0 + h;\n    if (tk < ntok) {\n      float gt = r[h] * gsc, up = r[2 + h] * gsc;\n      float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;\n      st_keep_bf16(p.inter + ((size_t)(pstart + tk) * ID + col), __float2bfloat16(probe_q(v)));\n    }\n  }\n}\n// returns per-token partial sum of squares (2 values) for this lane\'s two tokens\n__device__ __forceinline__ void epi_B(const Params& p, int pstart, int ntok, int tok0, int n0, float gsc, const float* r,\n                                      float* sq) {\n  const float w0 = 1.f + __bfloat162float(p.normw[n0]), w1 = 1.f + __bfloat162float(p.normw[n0 + 8]);\n#pragma unroll\n  for (int h = 0; h < 2; ++h) {\n    int tk = tok0 + h;\n    float v0 = r[h] * gsc * w0, v1 = r[2 + h] * gsc * w1;\n    sq[h] = v0 * v0 + v1 * v1;\n    if (tk < ntok) {\n      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0), v0);\n      st_keep_f32(p.ybuf + ((size_t)(pstart + tk) * HD + n0 + 8), v1);\n    }\n  }\n}\n__device__ __forceinline__ void ss_reduce_add(const Params& p, int pstart, int ntok, int tok0, float* sq, int g) {\n#pragma unroll\n  for (int h = 0; h < 2; ++h) {\n    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 4);\n    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 8);\n    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 16);\n  }\n  if (g == 0) {\n#pragma unroll\n    for (int h = 0; h < 2; ++h)\n      if (tok0 + h < ntok) atomicAdd(&ss_cur()[pstart + tok0 + h], sq[h]);\n  }\n}\n\n\n\n// ---------------------------------------------------------------- skinny path: shared-memory weight ring\n// A unit = (job <= 16 tokens, 16-row block) x full K = 32 KB codes + 4 KB scales, contiguous in global memory.\n// Units of the CTA\'s range stream through OKC_NS smem slots (TMA bulk copies on sm_90).\n// All 8 warps work on the same unit, each on its own 512-K range, with x for that K range held in registers.\nconstexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;\n\n\n__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n#if OKC_PRMTSC\n// e4m3 scale byte b of `word` -> bf16x2(scale * 2^64) in both halves with one PRMT and one IMAD: (byte << 4) puts the\n// e4m3 exponent and mantissa into the bf16 fields, + 184 << 7 rebiases the exponent. Exact for positive normal bytes\n// 0x08..0x7E only; prepare() checks every scale byte and uses the LUT build otherwise.\n#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)\n// same, with the multiplier opaque to ptxas (k16 = 16 + p.zero): an IMAD on the FMA pipe instead of a LEA on the\n// ALU pipe, which the FP4 decode saturates\n#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)\n#endif\n__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(count));\n}\n__device__ __forceinline__ void mbar_arrive1(uint64_t* bar) {\n  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" ::"r"(smem_u32(bar)) : "memory");\n}\n__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {\n  asm volatile(\n      "{\\n .reg .pred p;\\n WAIT_%=:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra WAIT_%=;\\n}\\n"\n      ::"r"(smem_u32(bar)), "r"(parity) : "memory");\n}\n\ntemplate <bool PB>\n__device__ __forceinline__ void ring_issue(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {\n  const int rbs = PB ? RB_B : RB_A;\n  const int njF = S.njF;\n  const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;\n  const size_t blk = (size_t)S.jE[j] * rbs + rb;\n  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;  // [32 KB codes | 4 KB scales]\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"\n               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");\n}\n\ntemplate <bool PB>\n__device__ __forceinline__ void ring_issue_all(const Params& p, const Smem& S, int v, unsigned char* slot, uint64_t* bar) {\n  if (TIDX == 0) ring_issue<PB>(p, S, v, slot, bar);\n}\n\ntemplate <bool PB>\n__device__ __forceinline__ void load_x_regs(const Params& p, const Smem& S, int j, int lane, int warp,\n                                            uint4 (&x)[2 * NCH]) {\n  const int g = lane >> 2, t = lane & 3;\n  const int cnt = S.jC[j], st = S.jS[j];\n  {\n    const int r = g;\n    if (r < cnt) {\n      const __nv_bfloat16* row;\n      if (PB) row = p.inter + (size_t)(st + r) * ID;\n      else row = p.x + (size_t)(S.ent[st + r] >> 3) * HD;\n      const uint4* src = reinterpret_cast<const uint4*>(row + warp * (64 * NCH) + 16 * t);\n#pragma unroll\n      for (int c = 0; c < NCH; ++c) {\n        x[2 * c] = PB ? __ldcg(src + c * 8) : __ldg(src + c * 8);\n        x[2 * c + 1] = PB ? __ldcg(src + c * 8 + 1) : __ldg(src + c * 8 + 1);\n      }\n    } else {\n#pragma unroll\n      for (int c = 0; c < 2 * NCH; ++c) x[c] = make_uint4(0, 0, 0, 0);\n    }\n  }\n}\n\nconstexpr int X1P = 512 + 8;  // per-warp smem x rows for the 2nd n-tile (tokens 8..15), pitch in bf16\ntemplate <bool PB>\n__device__ __forceinline__ void load_x1_smem(const Params& p, const Smem& S, int j, int lane, int warp,\n                                             __nv_bfloat16* x1s) {\n  // warp-private: rows 8..15 of the job, K range [512*warp, +512): 8 rows x 64 uint4\n  const int cnt = S.jC[j], st = S.jS[j];\n  for (int i = lane; i < 8 * 64; i += 32) {\n    const int r = i >> 6, c = i & 63;\n    uint4 v = make_uint4(0, 0, 0, 0);\n    if (8 + r < cnt) {\n      const __nv_bfloat16* row = PB ? p.inter + (size_t)(st + 8 + r) * ID : p.x + (size_t)(S.ent[st + 8 + r] >> 3) * HD;\n      const uint4* src = reinterpret_cast<const uint4*>(row + warp * 512) + c;\n      v = PB ? __ldcg(src) : __ldg(src);\n    }\n    *reinterpret_cast<uint4*>(x1s + r * X1P + c * 8) = v;\n  }\n  __syncwarp();\n}\n\n// skinny_ring exists twice, deliberately: the SKDYN variant claims tail units\n// from a run-time atomic pool, the #else variant issues a fixed static\n// range. The bodies share most of their epilogue code, but the pool-claim\n// logic interleaves with the ring refill in ways a merge would risk\n// changing; keep them in sync by hand.\n#if SKDYN\ntemplate <bool PB>\n__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,\n                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {\n  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);\n  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)\n  (void)k16;\n  const int rbs = PB ? RB_B : RB_A;\n  const int njF = S.njF;\n  const int nU = v1 - v0;  // static units [v0, v1); the run-time pool [poolBase, nSall) follows\n  const int rsh = PB ? RB_B_LOG : RB_A_LOG;\n  const int seq0 = seq;\n  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes\n  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  // cross-phase prefill: with no fat jobs, phase A\'s last ring refills already fetch this CTA\'s first B units\n  int preB = 0;\n  const bool cpf = OKC_CPF && !PB && cpf_ok;\n  const int v0B = cB0, nB = cBn;\n  const int pre = PB ? S.preissuedB : S.preissued;\n  // thread 0 owns the unit source: static units first, then pool units claimed with one atomic in flight\n  int snext = v0 + pre, pend = -2, jdmin = 1 << 30, jdmax = -1;\n  bool exh = poolBase >= nSall;\n  int* pctr = p.ctr + (PB ? 1 : 0);\n  auto take = [&]() -> int {\n    if (snext < v1) return snext++;\n    if (exh) return -1;\n    const int cl = pend >= 0 ? pend : atomicAdd(pctr, 1);\n    const int v = poolBase + cl;\n    if (v >= nSall) { exh = true; pend = -2; return -1; }\n    pend = atomicAdd(pctr, 1);  // the next claim; its value is first needed at the next refill\n    if (!PB) {\n      const int jj = njF + (v >> rsh);\n      S.dync[jj] += 1;\n      jdmin = min(jdmin, jj); jdmax = max(jdmax, jj);\n    }\n    return v;\n  };\n  auto refill = [&](int sl) {\n    const int v = take();\n    if (v >= 0) { ring_issue<PB>(p, S, v, ring + sl * UNIT_BYTES, bars + sl); S.uslot[sl] = v; }\n    else if (cpf && preB < nB) {\n      ring_issue<true>(p, S, v0B + preB, ring + sl * UNIT_BYTES, bars + sl);\n      S.uslot[sl] = BFLAG | (v0B + preB);\n      ++preB;\n    } else {\n      S.uslot[sl] = -1;\n    }\n  };\n  if (tid == 0)\n    for (int i = pre; i < OKC_NS; ++i) {\n      const int sl = (seq0 + i) % OKC_NS;\n      if (i < nU) { ring_issue<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl); ++snext; }\n      else refill(sl);\n    }\n  if (nU < OKC_NS) CTA_SYNC();  // pool slots filled by the prologue: their unit ids must be visible\n  uint4 x0[2 * NCH];\n  int curj = -1;\n  bool two = false;\n  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;\n  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit\'s rows one unit ahead\n  float nwc0 = 0.f, nwc1 = 0.f;\n  const int egg = (tid & 31) >> 2;\n  if (PB && tid < 128) {\n    const int u0 = nU > 0 ? v0 : (S.uslot[seq0 % OKC_NS] & ~BFLAG);\n    const int rbq = (u0 < 0 ? 0 : u0) & (rbs - 1);\n    nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));\n  }\n  int nproc = 0;\n  for (int i = 0;; ++i) {\n    int v;\n    if (i < nU) {\n      v = v0 + i;  // static units: no slot lookup\n    } else {\n      v = S.uslot[(seq0 + i) % OKC_NS];\n      if (v < 0 || (!PB && (v & BFLAG))) break;  // pool exhausted (or phase B\'s prefetched units follow)\n      v &= ~BFLAG;\n    }\n    const int j = njF + (v >> rsh), rb = v & (rbs - 1);\n    float nwn0 = 0.f, nwn1 = 0.f;\n    int vn = -1;\n    if (PB) vn = i + 1 < nU ? v + 1 : S.uslot[(seq0 + i + 1) % OKC_NS];\n    if (PB && tid < 128 && vn >= 0) {\n      const int rbq = (vn & ~BFLAG) & (rbs - 1);\n      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));\n    }\n    if (j != curj) {\n      curj = j;\n      two = (OKC_SKT > 8) && S.jC[j] > 8;\n      if (PB) {\n        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }\n        __syncwarp();\n      }\n      load_x_regs<PB>(p, S, j, lane, warp, x0);\n      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);\n    }\n    const int sl = (seq0 + i) % OKC_NS;\n    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);\n    mbar_wait(bars + sl, par);\n    const unsigned char* slot = ring + sl * UNIT_BYTES;\n#if OKC_NW == 16\n    // a warp covers half of an 8-warp K slice: its 4 chunks\' scale bytes are 8 of the slice lane\'s 16\n    const uint2 sc2 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp >> 1) * 512 + lane * 16 + (warp & 1) * 8);\n    const uint4 sc = make_uint4(sc2.x, sc2.y, 0u, 0u);\n#else\n    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);\n#endif\n    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};\n    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);\n#pragma unroll\n    for (int c = 0; c < NCH; ++c) {\n      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);\n#if OKC_PRMTSC\n      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);\n      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);\n#define MULG(r) bmul2((r), sg)\n#define MULG8(r) bmul2((r), sg8)\n#else\n      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);\n      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];\n#define MULG(r) bmul2((r), sg)\n#define MULG8(r) bmul2((r), sg8)\n#endif\n      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};\n      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,\n                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};\n      if (!two) {\n#pragma unroll\n        for (int st = 0; st < 4; ++st) {\n          uint32_t r0, r1, r2, r3;\n          dq4(ww[st], r0, r1, r2, r3);\n          mma_bf16((st & 1) ? acc2 : acc, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);\n        }\n      } else {\n        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);\n        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);\n        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};\n#pragma unroll\n        for (int st = 0; st < 4; ++st) {\n          uint32_t r0, r1, r2, r3;\n          dq4(ww[st], r0, r1, r2, r3);\n          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);\n          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);\n          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);\n        }\n      }\n    }\n#undef MULG\n#undef MULG8\n    if (!two) { acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3]; }\n    float* rd = &S.red[i & 1][warp][lane][0];\n    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);\n    CTA_SYNC();  // slot sl fully consumed; partials visible\n    if (tid == 0) {\n      if (i + OKC_NS < nU) { ring_issue<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl); ++snext; }\n      else refill(sl);\n    }\n    if (tid < (two ? 128 : 64)) {\n      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;\n      const int gg = ln >> 2, tt = ln & 3;\n      float s0 = 0.f, s1 = 0.f;\n#pragma unroll\n      for (int ww = 0; ww < NW; ++ww) {\n        const float* q = &S.red[i & 1][ww][ln][nt * 4];\n        s0 += q[h];\n        s1 += q[2 + h];\n      }\n      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\n      const int tk = nt * 8 + 2 * tt + h;\n      if (!PB) {\n        if (tk < cnt) {\n          const float gsc = p.gsA[ce] * TWO62;\n          const float gt = s0 * gsc, up = s1 * gsc;\n          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));\n        }\n      } else {\n        const float gsc = p.gsB[ce] * TWO62;\n        const int n0 = rb * 16 + gg;\n        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;\n        float sq = v0f * v0f + v1f * v1f;\n        if (tk < cnt) {\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n        }\n        sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n      }\n    }\n    nwc0 = nwn0; nwc1 = nwn1;\n    ++nproc;\n  }\n  seq = seq0 + nproc;\n  if (!PB) {\n    __threadfence();\n    CTA_SYNC();\n    if (tid == 0) {\n      if (nU > 0) {\n        const int jf = njF + (v0 >> rsh), jl = njF + ((v1 - 1) >> rsh);\n        for (int jj = jf; jj <= jl; ++jj) {\n          const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);\n          atomicAdd(p.doneA + jj, b - a);\n        }\n      }\n      for (int jj = jdmin; jj <= jdmax; ++jj) {  // pool units\n        const int k = S.dync[jj];\n        if (k) { atomicAdd(p.doneA + jj, k); S.dync[jj] = 0; }\n      }\n    }\n  }\n  if (!PB && tid == 0) S.preissuedB = preB;\n  if (PB && tid == 0) S.preissuedB = 0;\n  CTA_SYNC();\n}\n#else  // static skinny_ring: fixed range, no run-time pool\ntemplate <bool PB>\n__device__ void skinny_ring(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq,\n                            __nv_bfloat16* x1base, bool cpf_ok, int cB0, int cBn, int nSall, int poolBase) {\n  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);\n  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)\n  (void)k16;\n  const int rbs = PB ? RB_B : RB_A;\n  const int njF = S.njF;\n  const int nU = v1 - v0;\n  if (nU <= 0) return;\n  const int seq0 = seq;\n  // order earlier generic-proxy accesses of this smem region (fat path) before async-proxy (TMA) writes\n  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  // cross-phase prefill: with no fat jobs, phase A\'s last ring refills already fetch this CTA\'s first B units\n  int preB = 0;\n  const bool cpf = OKC_CPF && !PB && cpf_ok;\n  const int v0B = cB0, nB = cBn;\n  const int pre = PB ? S.preissuedB : S.preissued;\n  for (int i = pre; i < OKC_NS; ++i) {\n    const int sl = (seq0 + i) % OKC_NS;\n    if (i < nU) ring_issue_all<PB>(p, S, v0 + i, ring + sl * UNIT_BYTES, bars + sl);\n    else if (cpf && i - nU < nB) { ring_issue_all<true>(p, S, v0B + (i - nU), ring + sl * UNIT_BYTES, bars + sl); ++preB; }\n  }\n  uint4 x0[2 * NCH];\n  int curj = -1;\n  bool two = false;\n  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;\n  // phase B epilogue: prefetch (1 + post_norm_w) of the next unit\'s rows one unit ahead\n  float nwc0 = 0.f, nwc1 = 0.f;\n  const int egg = (tid & 31) >> 2;\n  if (PB && tid < 128) { const int rbq = v0 % rbs; nwc0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwc1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8)); }\n  for (int i = 0; i < nU; ++i) {\n    const int v = v0 + i;\n    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;\n    float nwn0 = 0.f, nwn1 = 0.f;\n    if (PB && tid < 128 && i + 1 < nU) {\n      const int rbq = (v + 1) % rbs;\n      nwn0 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg)); nwn1 = 1.f + __bfloat162float(__ldg(p.normw + rbq * 16 + egg + 8));\n    }\n    if (j != curj) {\n      curj = j;\n      two = (OKC_SKT > 8) && S.jC[j] > 8;\n      if (PB) {\n        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }\n        __syncwarp();\n      }\n      load_x_regs<PB>(p, S, j, lane, warp, x0);\n      if (two) load_x1_smem<PB>(p, S, j, lane, warp, x1s);\n    }\n    const int sl = (seq0 + i) % OKC_NS;\n    const uint32_t par = (uint32_t)(((seq0 + i) / OKC_NS) & 1);\n    mbar_wait(bars + sl, par);\n    const unsigned char* slot = ring + sl * UNIT_BYTES;\n    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);\n    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};\n    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};\n    const __nv_bfloat16* x1r = x1s + (lane >> 2) * X1P + 16 * (lane & 3);\n#pragma unroll\n    for (int c = 0; c < NCH; ++c) {\n      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);\n#if OKC_PRMTSC\n      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);\n      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);\n#define MULG(r) bmul2((r), sg)\n#define MULG8(r) bmul2((r), sg8)\n#else\n      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);\n      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];\n#define MULG(r) bmul2((r), sg)\n#define MULG8(r) bmul2((r), sg8)\n#endif\n      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};\n      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,\n                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};\n      if (!two) {\n#pragma unroll\n        for (int st = 0; st < 4; ++st) {\n          uint32_t r0, r1, r2, r3;\n          dq4(ww[st], r0, r1, r2, r3);\n          mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, MULG(r0), MULG8(r1), MULG(r2), MULG8(r3), b[2 * st], b[2 * st + 1]);\n        }\n      } else {\n        const uint4 c0 = *reinterpret_cast<const uint4*>(x1r + c * 64);\n        const uint4 c1 = *reinterpret_cast<const uint4*>(x1r + c * 64 + 8);\n        const uint32_t bb[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};\n#pragma unroll\n        for (int st = 0; st < 4; ++st) {\n          uint32_t r0, r1, r2, r3;\n          dq4(ww[st], r0, r1, r2, r3);\n          const uint32_t a0 = MULG(r0), a1 = MULG8(r1), a2 = MULG(r2), a3 = MULG8(r3);\n          mma_bf16(acc, a0, a1, a2, a3, b[2 * st], b[2 * st + 1]);\n          mma_bf16(acc2, a0, a1, a2, a3, bb[2 * st], bb[2 * st + 1]);\n        }\n      }\n    }\n#undef MULG\n#undef MULG8\n    if (!two) {\n#pragma unroll\n      for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];\n    }\n    float* rd = &S.red[i & 1][warp][lane][0];\n    *reinterpret_cast<float4*>(rd) = make_float4(acc[0], acc[1], acc[2], acc[3]);\n    CTA_SYNC();  // slot sl fully consumed; partials visible\n    if (i + OKC_NS < nU) ring_issue_all<PB>(p, S, v + OKC_NS, ring + sl * UNIT_BYTES, bars + sl);\n    else if (cpf && i + OKC_NS - nU < nB) {\n      ring_issue_all<true>(p, S, v0B + (i + OKC_NS - nU), ring + sl * UNIT_BYTES, bars + sl);\n      ++preB;\n    }\n    if (tid < (two ? 128 : 64)) {\n      const int nt = tid >> 6, h = (tid >> 5) & 1, ln = tid & 31;\n      const int gg = ln >> 2, tt = ln & 3;\n      float s0 = 0.f, s1 = 0.f;\n#pragma unroll\n      for (int ww = 0; ww < NW; ++ww) {\n        const float* q = &S.red[i & 1][ww][ln][nt * 4];\n        s0 += q[h];\n        s1 += q[2 + h];\n      }\n      const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\n      const int tk = nt * 8 + 2 * tt + h;\n      if (!PB) {\n        if (tk < cnt) {\n          const float gsc = p.gsA[ce] * TWO62;\n          const float gt = s0 * gsc, up = s1 * gsc;\n          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));\n        }\n      } else {\n        const float gsc = p.gsB[ce] * TWO62;\n        const int n0 = rb * 16 + gg;\n        const float v0f = s0 * gsc * nwc0, v1f = s1 * gsc * nwc1;\n        float sq = v0f * v0f + v1f * v1f;\n        if (tk < cnt) {\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n        }\n        sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n      }\n    }\n    nwc0 = nwn0; nwc1 = nwn1;\n  }\n  seq = seq0 + nU;\n  if (!PB) {\n    __threadfence();\n    CTA_SYNC();\n    if (tid == 0) {\n      const int jf = njF + v0 / rbs, jl = njF + (v1 - 1) / rbs;\n      for (int jj = jf; jj <= jl; ++jj) {\n        const int a = max(v0, (jj - njF) * rbs), b = min(v1, (jj - njF + 1) * rbs);\n        atomicAdd(p.doneA + jj, b - a);\n      }\n    }\n  }\n  if (!PB && tid == 0) S.preissuedB = preB;\n  if (PB && tid == 0) S.preissuedB = 0;\n  CTA_SYNC();\n}\n#endif\n\n// ---------------------------------------------------------------- fat unit: CTA = 256 rows (warp = 2 x 16 rows) x full K, <=64 tokens\n// ---------------------------------------------------------------- fat unit through the smem ring\n// A fat unit is 256 rows x full K for <= 64 tokens. Its weights arrive in 16 k-stages of 36 KB (16 row blocks x\n// 4 chunks + their scales, contiguous in the fat-order copy) through slots 0..2 of the ring region; the x tile\n// for the stage is staged by cp.async into two buffers that live in slots 3..4.\nconstexpr int NSF = OKC_NSF;\ntemplate <bool PB>\n__device__ __forceinline__ void fat_issue(const Params& p, int e, int ub, int ks, unsigned char* slot, uint64_t* bar, bool nat = false) {\n  const int nub = PB ? UB_B : UB_A;\n  const unsigned char* src = (nat ? (PB ? p.wBn : p.wAn) : (PB ? p.wBf : p.wAf)) + (((size_t)e * nub + ub) * 16 + ks) * (size_t)UNIT_BYTES;\n  if (TIDX == 0) {\n    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");\n    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"\n                 ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");\n  }\n}\n\n// ---------------------------------------------------------------- fat units: one continuous stream per CTA\n// Units come from a dynamic queue; the next unit is claimed when the current one starts, so the ring keeps\n// streaming across unit boundaries (the refills of the last k-stages already fetch the next unit\'s weights).\n// ---------------------------------------------------------------- wgmma (sm90a): A from registers, B (x) from smem\n__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {  // K-major, 128 B swizzle, 8-row groups 1 KB apart\n  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62);\n}\n__device__ __forceinline__ uint64_t wg_desc(uint32_t saddr, uint32_t lbo, uint32_t sbo) {\n  return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32);\n}\n__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory"); }\n__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory"); }\ntemplate <int N>\n__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\\n" ::"n"(N) : "memory"); }\ntemplate <int NTT> struct WG;\ntemplate <> struct WG<1> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<2> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<3> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<4> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<5> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<6> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<7> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\ntemplate <> struct WG<8> {\n  static __device__ __forceinline__ void mma(float (&acc)[FT_T / 8][4], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint64_t desc) {\n    asm volatile(\n        "{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "\n        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\\n}\\n"\n        : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])\n        , "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3)\n        : "l"(desc));\n  }\n};\n\n// one 36 KB k-stage of a fat unit with wgmma: A = dequantized weights (natural k order) from registers, B = x tile from\n// shared memory in the K-major no-swizzle core-matrix layout [n8][k8][8 rows][16 B] (LBO 128 B along K, SBO 4 KB along N)\ntemplate <int NTT>\n__device__ __forceinline__ void fat_compute_wg(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,\n                                               int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4], uint32_t zero) {\n  // x stage: [kb 4][64 rows][128 B], 128 B swizzle (chunk c of row n at c ^ (n & 7)); k-step st of chunk cc reads\n  // k block cc at byte offset 32 st\n  const int g = lane >> 2;\n  const uint32_t xb = smem_u32(xs);\n  uint32_t A[2][8][4];  // [chunk parity][k-step x rb][fragment]; a set stays untouched until its group retired\n  uint32_t keep = 0;    // folds every fragment after its group retired, so ptxas keeps the registers live (no reuse)\n#pragma unroll\n  for (int cc = 0; cc < 4; ++cc) {\n    const int sb = cc & 1;\n    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);\n    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);\n    const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp * 4 + cc) * 8 + g) * 8);\n    const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (((warp + 8) * 4 + cc) * 8 + g) * 8);\n#pragma unroll\n    for (int st = 0; st < 4; ++st) {\n      // e4m3 -> bf16 without the LUT: bf16 bits (b << 4) hold value * 2^-120 (subnormal codes included), two exact\n      // multiplies by 2^92 give value * 2^64 like the LUT; rows g | g+8 travel as one bf16x2\n      const uint32_t K92 = 0x6D806D80u;  // bf16x2(2^92, 2^92)\n      const uint32_t p0 = bmul2(bmul2((__byte_perm(sc0.x, sc0.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);\n      const uint32_t p1 = bmul2(bmul2((__byte_perm(sc1.x, sc1.y, 0x0400u | st | ((st + 4) << 8)) & 0x00FF00FFu) << 4, K92), K92);\n      const uint32_t sg0 = __byte_perm(p0, p0, 0x1010u), sg80 = __byte_perm(p0, p0, 0x3232u);\n      const uint32_t sg1 = __byte_perm(p1, p1, 0x1010u), sg81 = __byte_perm(p1, p1, 0x3232u);\n#define FMG0(r) bmul2((r), sg0)\n#define FMG80(r) bmul2((r), sg80)\n#define FMG1(r) bmul2((r), sg1)\n#define FMG81(r) bmul2((r), sg81)\n      uint32_t r0, r1, r2, r3, q0, q1, q2, q3;\n      dq4((&w0.x)[st], r0, r1, r2, r3);\n      dq4((&w1.x)[st], q0, q1, q2, q3);\n      A[sb][2 * st][0] = FMG0(r0); A[sb][2 * st][1] = FMG80(r1);\n      A[sb][2 * st][2] = FMG0(r2); A[sb][2 * st][3] = FMG80(r3);\n      A[sb][2 * st + 1][0] = FMG1(q0); A[sb][2 * st + 1][1] = FMG81(q1);\n      A[sb][2 * st + 1][2] = FMG1(q2); A[sb][2 * st + 1][3] = FMG81(q3);\n#undef FMG0\n#undef FMG80\n#undef FMG1\n#undef FMG81\n    }\n    wg_fence();\n#pragma unroll\n    for (int st = 0; st < 4; ++st) {\n      const uint64_t dk = wg_desc_sw128(xb + cc * 8192 + st * 32);\n      WG<NTT>::mma(acc0, A[sb][2 * st][0], A[sb][2 * st][1], A[sb][2 * st][2], A[sb][2 * st][3], dk);\n      WG<NTT>::mma(acc1, A[sb][2 * st + 1][0], A[sb][2 * st + 1][1], A[sb][2 * st + 1][2], A[sb][2 * st + 1][3], dk);\n    }\n    wg_commit();\n    if (cc >= 1) {\n      wg_wait<1>();  // the previous chunk\'s group retired: its register set may be rewritten\n#pragma unroll\n      for (int k = 0; k < 8; ++k) keep ^= A[sb ^ 1][k][0] ^ A[sb ^ 1][k][1] ^ A[sb ^ 1][k][2] ^ A[sb ^ 1][k][3];\n    }\n  }\n  wg_wait<0>();\n#pragma unroll\n  for (int k = 0; k < 8; ++k) keep ^= A[1][k][0] ^ A[1][k][1] ^ A[1][k][2] ^ A[1][k][3];\n  acc0[0][0] += __uint_as_float(keep & zero);  // adds +0.0f\n}\n\n// one 36 KB k-stage of a fat unit: 2 row blocks per warp x NTT token tiles (exact tile count, no predicated MMAs)\ntemplate <int NTT>\n__device__ __forceinline__ void fat_compute(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,\n                                            int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4]) {\n  const int g = lane >> 2, t = lane & 3;\n  const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (warp * 32 + lane) * 8);\n#if OKC_NW == 8\n  const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp + 8) * 32 + lane) * 8);\n#endif\n#pragma unroll\n  for (int cc = 0; cc < 4; ++cc) {\n    const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);\n#if OKC_NW == 8\n    const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);\n#endif\n#if OKC_PRMTSC\n    const uint32_t sg0 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2), sg80 = SCD(cc < 2 ? sc0.x : sc0.y, (cc & 1) * 2 + 1);\n#if OKC_NW == 8\n    const uint32_t sg1 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2), sg81 = SCD(cc < 2 ? sc1.x : sc1.y, (cc & 1) * 2 + 1);\n#endif\n#else\n    const int sh = (cc & 1) * 16;\n    const uint32_t sw0 = (cc < 2 ? sc0.x : sc0.y) >> sh;\n    const uint32_t sw1 = (cc < 2 ? sc1.x : sc1.y) >> sh;\n    const uint32_t sg0 = S.lut[sw0 & 0xff], sg80 = S.lut[(sw0 >> 8) & 0xff];\n    const uint32_t sg1 = S.lut[sw1 & 0xff], sg81 = S.lut[(sw1 >> 8) & 0xff];\n#endif\n    const __nv_bfloat16* xr = xs + g * XP_FT + cc * 64 + 16 * t;\n#pragma unroll\n    for (int sp = 0; sp < 2; ++sp) {\n      uint32_t a0[2][4], a1[2][4];\n      (void)a1;\n#pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        const int s2 = 2 * sp + h;\n        uint32_t r0, r1, r2, r3;\n        dq4((&w0.x)[s2], r0, r1, r2, r3);\n        a0[h][0] = bmul2(r0, sg0); a0[h][1] = bmul2(r1, sg80); a0[h][2] = bmul2(r2, sg0); a0[h][3] = bmul2(r3, sg80);\n#if OKC_NW == 8\n        dq4((&w1.x)[s2], r0, r1, r2, r3);\n        a1[h][0] = bmul2(r0, sg1); a1[h][1] = bmul2(r1, sg81); a1[h][2] = bmul2(r2, sg1); a1[h][3] = bmul2(r3, sg81);\n#endif\n      }\n#pragma unroll\n      for (int nt = 0; nt < NTT; ++nt) {\n        const uint4 bv = *reinterpret_cast<const uint4*>(xr + nt * 8 * XP_FT + 8 * sp);\n        mma_bf16(acc0[nt], a0[0][0], a0[0][1], a0[0][2], a0[0][3], bv.x, bv.y);\n#if OKC_NW == 8\n        mma_bf16(acc1[nt], a1[0][0], a1[0][1], a1[0][2], a1[0][3], bv.x, bv.y);\n#endif\n        mma_bf16(acc0[nt], a0[1][0], a0[1][1], a0[1][2], a0[1][3], bv.z, bv.w);\n#if OKC_NW == 8\n        mma_bf16(acc1[nt], a1[1][0], a1[1][1], a1[1][2], a1[1][3], bv.z, bv.w);\n#endif\n      }\n    }\n  }\n}\n\ntemplate <bool PB, bool BIG>\n__device__ __forceinline__ void fat_stream(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {\n  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);\n  const int g = lane >> 2, t = lane & 3;\n  int* ctr = p.ctr + (PB ? 1 : 0);\n  unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);\n  uint64_t* fb = S.bars + 5;\n  __nv_bfloat16* xs0 = reinterpret_cast<__nv_bfloat16*>(ring + NSF * UNIT_BYTES);\n  constexpr int NKS = HD / KS;  // 16\n  int u = blockIdx.x;\n  (void)ctr;\n  if (u >= nF) return;\n  constexpr int UBS = PB ? UB_B : UB_A;  // == ubs, as a constant (shift instead of a divide)\n  (void)ubs;\n  auto job_of = [&](int uu, int& j, int& ub) { const int jq = uu / UBS; ub = uu - jq * UBS; j = S.forder[jq]; };\n  auto wait_A = [&](int j) {  // phase B: inter rows of job j complete\n    if (PB) {\n      if (tid == 0) { while (ld_acquire(p.doneA + j) < UB_A) __nanosleep(64); }\n      CTA_SYNC();\n    }\n  };\n  auto is_nat = [&](int j) { return BIG && OKC_WGMIN <= 8 && ((S.jC[j] + 7) >> 3) >= OKC_WGMIN; };\n  auto stage_x = [&](int j, int ks, int xsl) {\n    const int cnt = S.jC[j], st = S.jS[j];\n    const int ntl = (cnt + 7) >> 3;\n    const int nrow = ntl * 8;\n    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);\n    const int per = nrow * (KS / 8);\n    if (is_nat(j)) {\n      // 128 B swizzled K-major layout [kb 4][64 rows][128 B]: a warp copies one 512 B row (conflict-free)\n      unsigned char* xsb = reinterpret_cast<unsigned char*>(xs);\n      for (int i = tid; i < per; i += NT) {\n        const int r = i >> 5, ch = i & 31;\n        const bool v = r < cnt;\n        const __nv_bfloat16* src;\n        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + ch * 8;\n        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + ch * 8;\n        cp_async16(reinterpret_cast<__nv_bfloat16*>(xsb + (ch >> 3) * 8192 + r * 128 + (((ch & 7) ^ (r & 7)) << 4)), src, v);\n      }\n    } else {\n      for (int i = tid; i < per; i += NT) {\n        int r = i / (KS / 8), c = i - r * (KS / 8);\n        bool v = r < cnt;\n        const __nv_bfloat16* src;\n        if (PB) src = p.inter + (size_t)(st + (v ? r : 0)) * ID + ks * KS + c * 8;\n        else src = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + ks * KS + c * 8;\n        cp_async16(xs + r * XP_FT + c * 8, src, v);\n      }\n    }\n    cp_commit();\n  };\n  // BIG kernel: per-thread x staging addresses computed once per unit (a stage only adds its k offset)\n  const __nv_bfloat16* xsrc[8];\n  uint32_t xdst[8];\n  uint32_t xval = 0;\n  int xn = 0;\n  auto prep_x = [&](int j) {\n    const int cnt = S.jC[j], st = S.jS[j];\n    const int per = ((cnt + 7) >> 3) * 8 * (KS / 8);\n    xval = 0;\n    xn = per > tid ? min(8, (per - tid + NT - 1) / NT) : 0;\n#pragma unroll\n    for (int k = 0; k < 8; ++k) {\n      const int i = tid + k * NT;\n      const int r = i >> 5, c = i & 31;\n      const bool v = i < per && r < cnt;\n      if (PB) xsrc[k] = p.inter + (size_t)(st + (v ? r : 0)) * ID + c * 8;\n      else xsrc[k] = p.x + (size_t)(v ? (S.ent[st + r] >> 3) : 0) * HD + c * 8;\n      xdst[k] = r * XP_FT + c * 8;\n      if (v) xval |= 1u << k;\n    }\n  };\n  auto stage_xp = [&](int ks, int xsl) {\n    __nv_bfloat16* xs = xs0 + xsl * (FT_T * XP_FT);\n#pragma unroll\n    for (int k = 0; k < 8; ++k)\n      if (k < xn) cp_async16(xs + xdst[k], xsrc[k] + ks * KS, (xval >> k) & 1u);\n    cp_commit();\n  };\n  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  int f = S.fseq;  // ring position of the current unit\'s k-stage 0\n  int xq = 0;      // x stage parity counter\n  int j, ub;\n  job_of(u, j, ub);\n#pragma unroll\n  for (int k = 0; k < NSF; ++k) fat_issue<PB>(p, S.jE[j], ub, k, ring + ((f + k) % NSF) * UNIT_BYTES, fb + (f + k) % NSF, is_nat(j));\n  wait_A(j);\n  if (OKC_XPRE) { prep_x(j); stage_xp(0, 0); } else stage_x(j, 0, 0);\n  while (true) {\n    const int un = u + gridDim.x;\n    int jn = 0, ubn = 0;\n    if (un < nF) job_of(un, jn, ubn);\n    const int e = S.jE[j], cnt = S.jC[j], st = S.jS[j];\n    const int ntile = (cnt + 7) >> 3;\n    const int ntc = ntile;  // exact token-tile count (rows past cnt are zero-filled)\n    const bool nat = is_nat(j);\n    const int rb0 = ub * 16 + warp, rb1 = rb0 + 8;\n    float acc0[FT_T / 8][4], acc1[FT_T / 8][4];\n#pragma unroll\n    for (int i = 0; i < FT_T / 8; ++i)\n#pragma unroll\n      for (int k = 0; k < 4; ++k) { acc0[i][k] = 0.f; acc1[i][k] = 0.f; }\n    for (int ks = 0; ks < NKS; ++ks) {\n      if (OKC_XPRE) {\n        if (ks + 1 < NKS) stage_xp(ks + 1, (xq + 1) & 1);\n        else if (un < nF) { wait_A(jn); prep_x(jn); stage_xp(0, (xq + 1) & 1); }\n        else cp_commit();\n      } else {\n        if (ks + 1 < NKS) stage_x(j, ks + 1, (xq + 1) & 1);\n        else if (un < nF) { wait_A(jn); stage_x(jn, 0, (xq + 1) & 1); }\n        else cp_commit();\n      }\n      cp_wait<1>();\n      const int q = f + ks, sl = q % NSF;\n      mbar_wait(fb + sl, (uint32_t)((q / NSF) & 1));\n      if (nat) asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");  // cp.async x writes -> wgmma reads\n      CTA_SYNC();  // x stage visible to every warp\n      const unsigned char* slot = ring + sl * UNIT_BYTES;\n      const __nv_bfloat16* xs = xs0 + (xq & 1) * (FT_T * XP_FT);\n      if (nat) {\n        switch (ntc) {\n          case 1: fat_compute_wg<1>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 2: fat_compute_wg<2>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 3: fat_compute_wg<3>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 4: fat_compute_wg<4>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 5: fat_compute_wg<5>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 6: fat_compute_wg<6>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          case 7: fat_compute_wg<7>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n          default: fat_compute_wg<8>(S, slot, xs, warp, lane, acc0, acc1, p.zero); break;\n        }\n      } else {\n        switch (ntc) {\n          case 1: fat_compute<1>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 2: fat_compute<2>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 3: fat_compute<3>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 4: fat_compute<4>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 5: fat_compute<5>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 6: fat_compute<6>(S, slot, xs, warp, lane, acc0, acc1); break;\n          case 7: fat_compute<7>(S, slot, xs, warp, lane, acc0, acc1); break;\n          default: fat_compute<8>(S, slot, xs, warp, lane, acc0, acc1); break;\n        }\n      }\n      CTA_SYNC();  // slot sl and the x stage consumed\n      ++xq;\n      // refill: the stage NSF ahead, in this unit or the next one\n      const int kn = ks + NSF;\n      if (kn < NKS) fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl, nat);\n      else if (un < nF) fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl, is_nat(jn));\n    }\n    // epilogue of unit u (registers -> global)\n    const float gsc = (PB ? p.gsB[e] : p.gsA[e]) * TWO62;\n    if (!PB) {\n#pragma unroll\n      for (int nt = 0; nt < FT_T / 8; ++nt)\n        if (nt < ntile) {\n          epi_A(p, st, cnt, nt * 8 + 2 * t, rb0 * 8 + g, gsc, acc0[nt]);\n#if OKC_NW == 8\n          epi_A(p, st, cnt, nt * 8 + 2 * t, rb1 * 8 + g, gsc, acc1[nt]);\n#endif\n        }\n      __threadfence();\n      CTA_SYNC();\n      if (tid == 0) atomicAdd(p.doneA + j, 1);\n    } else {\n#pragma unroll\n      for (int nt = 0; nt < FT_T / 8; ++nt)\n        if (nt < ntile) {\n          float sq0[2], sq1[2];\n          epi_B(p, st, cnt, nt * 8 + 2 * t, rb0 * 16 + g, gsc, acc0[nt], sq0);\n#if OKC_NW == 8\n          epi_B(p, st, cnt, nt * 8 + 2 * t, rb1 * 16 + g, gsc, acc1[nt], sq1);\n          sq0[0] += sq1[0]; sq0[1] += sq1[1];\n#else\n          (void)sq1;\n#endif\n          ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g);\n        }\n    }\n    f += NKS;\n    if (un >= nF) break;\n    u = un; j = jn; ub = ubn;\n  }\n  cp_wait<0>();\n  asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n  if (tid == 0) S.fseq = f;\n  CTA_SYNC();\n}\n\ntemplate <bool PB>\n__device__ __noinline__ void fat_stream_ni(const Params& p, Smem& S, __nv_bfloat16* xbuf, int nF, int ubs) {\n  fat_stream<PB, false>(p, S, xbuf, nF, ubs);\n}\n\n\n\n// issue the phase-A skinny ring prologue as soon as the job table exists (before the positions pass)\n__device__ void early_issue(const Params& p, Smem& S) {\n#if FAST1_ON || OKC_WGS\n  return;  // the first units were issued at kernel start (FAST1), or the WGS producer warp owns the ring\n#endif\n  if (OKC_FATSTATIC && S.njF > 0) {  // fat units run first and own the ring region\n    if (TIDX == 0) S.preissued = 0;\n    return;\n  }\n  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);  // static part (the pool tail is claimed at run time)\n  const float rG = __fdividef(1.f, (float)gridDim.x);\n  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);\n  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);\n  // only the first unit, issued by the last warp so warp 0 (routing) is not held up; the ring prologue in\n  // skinny_ring issues the rest after routing, so every CTA\'s first unit is served ahead of the second ones\n  const int n = min(OKC_EARLYN, v1 - v0);\n  if (TIDX == NT - 32) {\n    asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n    for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }\n    S.preissued = n > 0 ? n : 0;\n  }\n}\n\n// skinny share [v0, v1) of CTA c when nF fat units go round robin first: every CTA ends at the same modeled cost\n#if OKC_WS\n// ---------------------------------------------------------------- warp-specialized skinny ring (tiny build)\n// The NW compute warps only wait for data, compute, release the slot and hand their partial sums over; the helper\n// warp (threads NT..NT+31) issues every TMA copy as soon as all compute warps released a slot and runs every unit\'s\n// epilogue, so no CTA-wide barrier sits in the per-unit loop.\n// the last WSBLK units keep their partial buffers until the compute warps\' own epilogues: WSBLK > WSNR deadlocks the\n// partial ring (tuner, Oct 26: every WSNR=2 / WSBLK=3 config hung)\nstatic_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");\n#define OKC_WSRF 0\n__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);\ntemplate <bool PB>\n__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {\n  const int tid = TIDX, lane = tid & 31, warp = WARP_IDX(tid);\n  const uint32_t k16 = 16u + p.zero;  // opaque 16 (scale decode IMAD)\n  (void)k16;\n  const int rbs = PB ? RB_B : RB_A;\n  const int njF = S.njF;\n  const int nU = v1 - v0;\n  const int seq0 = seq;\n  uint4 x0[2 * NCH];\n  int curj = -1;\n  float lgs = 0.f;                             // the last phase-B unit\'s epilogue constants (warp 0)\n  uint32_t lnw0 = 0u, lnw1 = 0u;                // (norm weights as raw bf16 bits)\n  for (int i = 0; i < nU; ++i) {\n    const int v = v0 + i;\n    const int j = njF + v / rbs;\n    if (PB && warp < OKC_WSBLK && i == nU - 1 - warp) {\n      const int rbl = v - (v / RB_B) * RB_B, n0l = rbl * 16 + (lane >> 2);\n      lgs = __ldg(p.gsB + S.jE[j]); lnw0 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l);\n      lnw1 = (uint32_t)__ldg(reinterpret_cast<const unsigned short*>(p.normw) + n0l + 8);\n    }\n    if (j != curj) {\n      curj = j;\n      if (PB) {\n        if (lane == 0) { while (ld_acquire(p.doneA + j) < RB_A) __nanosleep(64); }\n        __syncwarp();\n      }\n      load_x_regs<PB>(p, S, j, lane, warp, x0);\n    }\n    const int q = seq0 + i;\n    const int sl = q % OKC_NS;\n    mbar_wait(bars + sl, (uint32_t)((q / OKC_NS) & 1));\n    const unsigned char* slot = ring + sl * UNIT_BYTES;\n    const uint4 sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);\n    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};\n    float acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};\n#pragma unroll\n    for (int c = 0; c < NCH; ++c) {\n      const uint4 w = *reinterpret_cast<const uint4*>(slot + (warp * NCH + c) * 512 + lane * 16);\n#if OKC_PRMTSC\n      const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);\n      const uint32_t sg = SCDK(swd, (c & 1) * 2, k16), sg8 = SCDK(swd, (c & 1) * 2 + 1, k16);\n#else\n      const uint32_t sw = (c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w)) >> ((c & 1) * 16);\n      const uint32_t sg = S.lut[sw & 0xff], sg8 = S.lut[(sw >> 8) & 0xff];\n#endif\n      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};\n      const uint32_t b[8] = {x0[2 * c].x, x0[2 * c].y, x0[2 * c].z, x0[2 * c].w,\n                             x0[2 * c + 1].x, x0[2 * c + 1].y, x0[2 * c + 1].z, x0[2 * c + 1].w};\n#pragma unroll\n      for (int st = 0; st < 4; ++st) {\n        uint32_t r0, r1, r2, r3;\n        dq4(ww[st], r0, r1, r2, r3);\n        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);\n      }\n    }\n#pragma unroll\n    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];\n    // WSB: the compute warps keep the base loop\'s CTA barrier per unit (slot consumed + partials visible), thread 0\n    // refills the slot and hands the partial buffer to the helper warp, which runs every epilogue off this loop\n    const int bb = q % NRB;\n    mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));  // the helper has consumed this buffer\'s previous unit\n    *reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);\n    CTA_SYNC();\n    if (tid == 0) {\n      const int nA = S.wsr[1] - S.wsr[0], N = nA + (S.wsr[3] - S.wsr[2]);\n      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);\n      if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);   // WSBL: the last units stay with warps 0..K-1\n    }\n  }\n  if (PB && warp < OKC_WSBLK && warp < nU) {  // the CTA\'s last units: epilogues here, not behind the helper\'s queue\n    const int ul = nU - 1 - warp;\n    const int q = seq0 + ul, bb = q % NRB;\n    const int v = v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;\n    const int gg = lane >> 2, tt = lane & 3;\n    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int w = 0; w < NW; ++w) {\n      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);\n      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;\n    }\n    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\n    const int n0 = rb * 16 + gg;\n    const float gsc = lgs * TWO62;\n    const float nw0 = 1.f + __uint_as_float(lnw0 << 16), nw1 = 1.f + __uint_as_float(lnw1 << 16);\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const int tk = 2 * tt + h;\n      const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;\n      float sq = v0f * v0f + v1f * v1f;\n      if (tk < cnt) {\n        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n        st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n      }\n      sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n      sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n      sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n      if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n    }\n  }\n  seq = seq0 + nU;\n}\n\n__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring) {\n  const int sl = q % OKC_NS;\n  if (q < nA) ring_issue<false>(p, S, a0 + q, ring + sl * UNIT_BYTES, S.bars + sl);\n  else ring_issue<true>(p, S, b0 + (q - nA), ring + sl * UNIT_BYTES, S.bars + sl);\n}\n\n__device__ void ws_helper(const Params& p, Smem& S, unsigned char* ring) {\n  const int lane = TIDX & 31;\n  WS_JOIN();  // routing tables and this CTA\'s ranges are ready\n  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];\n  const int nA = a1 - a0, N = nA + (b1 - b0);\n  const int njF = S.njF;\n  if (lane == 0)\n    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);\n  const int gg = lane >> 2, tt = lane & 3;\n  const int Nh = (OKC_WSB && OKC_WSBL) ? N - min(OKC_WSBLK, b1 - b0) : N;\n  for (int q = 0; q < Nh; ++q) {\n    if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {  // unit q + NS goes into unit q\'s slot once every compute warp released it\n      mbar_wait(S.wse + q % OKC_NS, (uint32_t)((q / OKC_NS) & 1));\n      ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);\n    }\n    const bool PB = q >= nA;\n    const int v = PB ? b0 + (q - nA) : a0 + q;\n    const int rbs = PB ? RB_B : RB_A;\n    const int j = njF + v / rbs, rb = v - (v / rbs) * rbs;\n    const int bb = q % NRB;\n    mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));\n    float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int w = 0; w < NW; ++w) {\n      const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);\n      sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;\n    }\n    __syncwarp();\n    if (lane == 0) mbar_arrive1(S.wsre + bb);  // buffer free again\n    // sm: (row gg, token 2tt), (row gg, token 2tt+1), (row gg+8, token 2tt), (row gg+8, token 2tt+1)\n    const int cnt = S.jC[j], st = S.jS[j], ce = S.jE[j];\n    if (!PB) {\n      const float gsc = p.gsA[ce] * TWO62;\n#pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        const int tk = 2 * tt + h;\n        if (tk < cnt) {\n          const float gt = (h ? sm.y : sm.x) * gsc, up = (h ? sm.w : sm.z) * gsc;\n          st_keep_bf16(p.inter + ((size_t)(st + tk) * ID + rb * 8 + gg), __float2bfloat16(probe_q(SILU_DIV(gt, 1.f + __expf(-gt)) * up)));\n        }\n      }\n      if (q == nA - 1) {  // this CTA\'s phase A is done: credit its units to the jobs\' counters\n        __threadfence();\n        __syncwarp();\n        if (lane == 0) {\n          const int jf = njF + a0 / RB_A, jl = njF + (a1 - 1) / RB_A;\n          for (int jj = jf; jj <= jl; ++jj) {\n            const int a = max(a0, (jj - njF) * RB_A), b = min(a1, (jj - njF + 1) * RB_A);\n            atomicAdd(p.doneA + jj, b - a);\n          }\n        }\n      }\n    } else {\n      const float gsc = p.gsB[ce] * TWO62;\n      const int n0 = rb * 16 + gg;\n      const float nw0 = 1.f + __bfloat162float(p.normw[n0]), nw1 = 1.f + __bfloat162float(p.normw[n0 + 8]);\n#pragma unroll\n      for (int h = 0; h < 2; ++h) {\n        const int tk = 2 * tt + h;\n        const float v0f = (h ? sm.y : sm.x) * gsc * nw0, v1f = (h ? sm.w : sm.z) * gsc * nw1;\n        float sq = v0f * v0f + v1f * v1f;\n        if (tk < cnt) {\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0), v0f);\n          st_keep_f32(p.ybuf + ((size_t)(st + tk) * HD + n0 + 8), v1f);\n        }\n        sq += __shfl_xor_sync(0xffffffffu, sq, 4);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 8);\n        sq += __shfl_xor_sync(0xffffffffu, sq, 16);\n        if (gg == 0 && tk < cnt) atomicAdd(&ss_cur()[st + tk], sq);\n      }\n    }\n  }\n  __threadfence();\n  WS_JOIN();  // every epilogue store of this CTA is done before the grid barrier\n}\n#endif\n\ntemplate <bool BIG, bool PB>\n__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {\n  const float rG = __fdividef(1.f, (float)G);\n  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;\n  auto fcost = [](long long k) -> long long {\n    // phase-specific cost of one fat unit in skinny-unit equivalents (phase B\'s skinny units are slower, so its ratio is lower)\n    const int fc = BIG ? (PB ? OKC_FCOSTBB : OKC_FCOSTB) : (PB ? OKC_FCOSTSB : OKC_FCOST);\n    return k > 0 ? (long long)fc * k : 0;\n  };\n  const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);  // total cost = G x level\n  long long wA = T - (long long)G * fcost(q + 1); if (wA < 0) wA = 0;\n  long long wB = T - (long long)G * fcost(q); if (wB < 0) wB = 0;\n  auto W = [&](int cc) -> long long { return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB; };\n  const long long WG = W(G);\n  if (nF > 0 && WG > 0) {\n    // split point of CTA x: floor(nS * W(x) / WG) in float (one formula for both neighbours, so the shares tile [0, nS))\n    const float sc = __fdividef((float)nS, (float)WG);\n    auto split = [&](int x) -> int {\n      if (x >= G) return nS;\n      const int v = __float2int_rz((float)W(x) * sc);\n      return v < nS ? v : nS;\n    };\n    v0 = split(c); v1 = split(c + 1);\n  } else {\n    v0 = muldiv_g(nS, c, G, rG); v1 = muldiv_g(nS, c + 1, G, rG);\n  }\n}\n\n#if OKC_WGS\n// ---------------------------------------------------------------- WGS: RS-wgmma for every job (row split, stream-K)\n// Unit = (job, 256-row block): phase A 32 per job, phase B 16, each 16 stages of 256 K. Stage = 36 KB of weights,\n// for each warpgroup q its 64 rows: 8 KB codes [grp][warp][lane][4 words] (natural mma k order) + 1 KB scales\n// [grp][warp][g][h][j]; the stage\'s x slice (the job\'s token rows, rounded up to 8, x 256 K as wgmma B core matrices\n// [n8][32 k8][8 rows][16 B]) sits in its own ring. Warpgroup q accumulates its 64 rows over K with wgmma m64nNk16\n// (A = dequantized codes in registers, N = 8 * n-tiles) and runs its own epilogue (rows g / g + 8 are gate / up).\n// Work is split by cost-weighted stage ranges (stream-K): a unit cut between two CTAs adds its partial sums into a\n// global buffer (indexed by the CTA boundary) and the second contributor runs the epilogue.\n#define OKC_WGSNX 3                             // x ring slots\nconstexpr int WGS_NS = 3;                       // weight ring slots (36 KB; freed as soon as the codes are in registers)\nconstexpr int WGS_NX = OKC_WGSNX;               // x ring slots (freed when the stage\'s last wgmma retired)\nconstexpr int WGS_NT = FT_T / 8;                // max n-tiles of a job\nconstexpr int WGS_PIECE = 9216;                 // one warpgroup\'s weights in a stage\nconstexpr int WGS_XS = WGS_NT * 4096;           // an x slot: up to FT_T rows x 256 K\nconstexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;  // barrier indices\nstatic_assert(BX_E + WGS_NX <= 24, "WGS barriers");\nconstexpr int WGS_SLOTS = 160;                  // fixup slots per phase (>= grid + 1)\nconstexpr int WGS_FIXW = WGS_NT * 512;          // floats per (slot, warpgroup): [n-tile][128 threads][4]\nconstexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;  // + doneAs\n__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {\n  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;\n}\n__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {\n  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;\n}\n// per-stage cost by n-tiles (1..8), phase A and phase B (relative units, <= 255; fit on per-CTA phase times at\n// bs 96..256, t_fit2.py): tuner knobs OKC_WGSA / OKC_WGSB = 8 comma-separated values each\n#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207  // tuner combo_m798 on v182x (Oct 26: bs32 +0.45, bs128 +0.94, bs256 +0.17%)\n#define OKC_WGSB 100, 104, 115, 123, 132, 144, 156, 174\nconstexpr unsigned long long wgs_pack8(const int (&c)[8]) {\n  unsigned long long r = 0;\n  for (int i = 0; i < 8; ++i) r |= (unsigned long long)(c[i] & 255) << (8 * i);\n  return r;\n}\nconstexpr int WGS_CA[8] = {OKC_WGSA};\nconstexpr int WGS_CB[8] = {OKC_WGSB};\nconstexpr unsigned long long WGS_PA = wgs_pack8(WGS_CA), WGS_PB = wgs_pack8(WGS_CB);\nstatic_assert(WGS_CA[0] > 0 && WGS_CA[7] < 256 && WGS_CB[0] > 0 && WGS_CB[7] < 256, "WGS cost tables: 1..255");\n__device__ __forceinline__ int wgs_cost(int pb, int cnt) {\n  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);\n}\n#define OKC_WGSREORD 1  // WGS: phase A starts with the trailing partial unit (see wgs_split)\n#define OKC_GATHB 8  // WGS: x rows gathered per batch (loads first, then stores); 0 = one row at a time\n#define OKC_WGSPR 1  // WGS: the x producer warp computes the stage ranges while the consumers gather\n#define OKC_WGSDFIN 2  // WGS: stream-K split units finished by a designated share (see wgs_flush): bit0 phase A, bit1 phase B\n#define OKC_WGSFCI 3\n#define OKC_WGSGS 2  // WGS: k16 steps per wgmma commit group (4 serializes the N=16..32 variants at 96 registers: C7512)\n__device__ __forceinline__ void wgs_wait(uint64_t* bar, uint32_t parity, int tag) {\n  (void)tag;\n  mbar_wait(bar, parity);\n}\ntemplate <int NTT> struct WGSMMA;\ntemplate <> struct WGSMMA<1> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<2> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<3> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, %16, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<4> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<5> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, %24, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<6> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<7> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, %32, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\ntemplate <> struct WGSMMA<8> {\n  static __device__ __forceinline__ void mma0(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 0, 1, 1, 0;\\n"\n                 : "=f"(d[0][0]), "=f"(d[0][1]), "=f"(d[0][2]), "=f"(d[0][3]), "=f"(d[1][0]), "=f"(d[1][1]), "=f"(d[1][2]), "=f"(d[1][3]), "=f"(d[2][0]), "=f"(d[2][1]), "=f"(d[2][2]), "=f"(d[2][3]), "=f"(d[3][0]), "=f"(d[3][1]), "=f"(d[3][2]), "=f"(d[3][3]), "=f"(d[4][0]), "=f"(d[4][1]), "=f"(d[4][2]), "=f"(d[4][3]), "=f"(d[5][0]), "=f"(d[5][1]), "=f"(d[5][2]), "=f"(d[5][3]), "=f"(d[6][0]), "=f"(d[6][1]), "=f"(d[6][2]), "=f"(d[6][3]), "=f"(d[7][0]), "=f"(d[7][1]), "=f"(d[7][2]), "=f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n  static __device__ __forceinline__ void mma(float (&d)[WGS_NT][4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, 1, 1, 1, 0;\\n"\n                 : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));\n  }\n};\n// two producer warps: the weights warp streams every stage\'s 36 KB through the weight ring (TMA, lane 0), the x warp\n// gathers every stage\'s x slice into the x ring (cp.async) and, in phase B, first waits for the job\'s phase-A units;\n// so the weights run ahead by the whole ring even while x waits\n// Phase A runs a CTA\'s trailing partial unit FIRST, then the rest of its range in order: the CTA that holds a unit\'s\n// first stages otherwise reaches them last, finishes the unit (read back + epilogue) and pays it exposed at the phase\n// end. Returns where the first sub-range starts: [sp, g1) then [g0, sp) (sp == g0: no reordering). Phase B keeps the\n// order (its first stages wait for phase A\'s units in order).\n__device__ __forceinline__ int wgs_split(int pb, int g0, int g1) {\n  const int ue = ((g1 - 1) >> 4) << 4;  // first stage of the unit holding the range\'s last stage\n  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;\n}\n__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)\n__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {\n  WS_JOIN();  // routing tables and this CTA\'s stage ranges are ready\n  if ((TIDX & 31) != 0) return;\n  int ws = 0, n = 0;\n  uint32_t wph = 0;\n#pragma unroll 1\n  for (int pb = 0; pb < 2; ++pb) {\n    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);\n    const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job\n    const unsigned char* base = pb ? p.wBs : p.wAs;\n#pragma unroll 1\n    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {\n      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)\n      const int u = gs >> 4, st = gs & 15;\n      const int j = u >> ubl, ub = u & ((1 << ubl) - 1);\n      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);\n      uint64_t* bar = S.bars + BW_F + ws;\n      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_BYTES;\n      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");\n      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"\n                   ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");\n      if (++ws == WGS_NS) { ws = 0; wph ^= 1; }\n    }\n  }\n}\n// x producer: one bulk copy per stage (lane 0): the job\'s x slice for the stage is contiguous in xA (phase A, written\n// by every CTA\'s gather pass at the start) or xB (phase B, written by the phase-A epilogues), N_pad x 512 B\nconstexpr int WGS_XROWS = EMAX + 8 * JMAX;  // padded rows of all jobs, upper bound\n__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {\n  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the\n  // stage ranges while the consumers gather phase A\'s x\n  asm volatile("bar.sync 7, %0;\\n" ::"n"(NT + 32) : "memory");\n  if ((TIDX & 31) == 0) wgs_ranges(p, S);\n  __syncwarp();\n  WS_JOIN();  // routing tables and this CTA\'s stage ranges are ready\n  if ((TIDX & 31) != 0) return;\n  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;\n  int xs = 0, n = 0;\n  uint32_t xph = 0;\n#pragma unroll 1\n  for (int pb = 0; pb < 2; ++pb) {\n    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);\n    const int ubl = pb ? 4 : 5;\n    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;\n    int curj = -1, npad = 8;\n    const __nv_bfloat16* jb = xsrc;\n#pragma unroll 1\n    for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {\n      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)\n      const int u = gs >> 4, st = gs & 15;\n      const int j = u >> ubl;\n      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);\n      if (j != curj) {\n        curj = j;\n        npad = ((S.jC[j] + 7) >> 3) << 3;\n        jb = xsrc + (size_t)S.jrow[j] * HD;\n        if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < npad) __nanosleep(32); }  // every row gathered\n      }\n      // phase B stage st reads inter columns 256 st .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them\n      if (pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.doneAs + j * 16 + st) < 8) __nanosleep(32); }\n      uint64_t* bar = S.bars + BX_F + xs;\n      const uint32_t bytes = (uint32_t)npad * 512u;\n      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");\n      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"\n                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");\n      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }\n    }\n  }\n}\n// phase A\'s x gather (all consumer threads of every CTA, once, at the start): this CTA\'s share of the jobs\' padded rows\n// copied into xA\'s per-stage wgmma layout, then counted into xready (padding rows are counted, not written)\n__device__ void wgs_gather(const Params& p, Smem& S) {\n  const int tid = TIDX, nj = S.njF + S.njS;\n  const int R = S.jrow[nj];  // R * G < 2^24: exact float muldiv, no divide routine\n  const float rG = __fdividef(1.f, (float)gridDim.x);\n  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);\n  int j = 0;\n  // all of a batch\'s row loads first, then the stores: one x row at a time was one dependent HBM round trip per row\n  // (the next row\'s load could not move above the previous row\'s store: they may alias), 1.3-7 us at bs256\n  static_assert(NT * 8 == HD, "one 16 B chunk per thread per row");\n  constexpr int GB = OKC_GATHB;\n  for (int qb = q0; qb < q1; qb += GB) {\n    uint4 v[GB];\n    uint4* d[GB];\n#pragma unroll\n    for (int k = 0; k < GB; ++k) {\n      const int q = qb + k;\n      d[k] = nullptr;\n      if (q < q1) {\n        while (S.jrow[j + 1] <= q) ++j;\n        const int r = q - S.jrow[j], cnt = S.jC[j];\n        if (r < cnt) {\n          const int ntt = (cnt + 7) >> 3;\n          d[k] = reinterpret_cast<uint4*>(p.xA + (size_t)S.jrow[j] * HD) + ((((tid >> 5) * ntt + (r >> 3)) * 32 + (tid & 31)) * 8 + (r & 7));\n          v[k] = __ldg(reinterpret_cast<const uint4*>(p.x + (size_t)(S.ent[S.jS[j] + r] >> 3) * HD) + tid);\n        }\n      }\n    }\n#pragma unroll\n    for (int k = 0; k < GB; ++k)\n      if (d[k]) *d[k] = v[k];\n  }\n  CTA_SYNC();\n  if (tid == 0) {  // count this CTA\'s rows per job (release: the CTA\'s stores are ordered before by the barrier)\n    int jj = 0;\n    for (int q = q0; q < q1;) {\n      while (S.jrow[jj + 1] <= q) ++jj;\n      const int e = min(q1, S.jrow[jj + 1]);\n      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.xready + jj), "r"(e - q) : "memory");\n      q = e;\n    }\n  }\n}\n// Work left from the previous segment, done after the next segment\'s first wgmma group (so the stores and atomics it\n// waits for have long completed): kind 1 = release doneA for job j (phase A), kind 2 = add the stage count of a split\n// unit\'s share and, if that completes the unit, read the summed partials back and run its epilogue.\nstruct WgsPend { int kind, u, slot, nst; };\ntemplate <bool PB>\n__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {\n  const int lane = TIDX & 31, g = lane >> 2, t = lane & 3;\n  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];\n  if (!PB) {\n    // SwiGLU straight into xB (phase B\'s per-stage wgmma B layout) instead of row-major inter\n    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;\n    const float gsc = p.gsA[e] * TWO62;\n    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const int tk = nt * 8 + 2 * t + h;\n      if (tk < cnt) {\n        const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;\n        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;\n        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),\n                     __float2bfloat16(probe_q(v)));\n      }\n    }\n  } else {\n    // y rows only: the per-route sum of squares is formed by the final pass from these rows (no shuffles / atomics)\n    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;\n    const float gsc = p.gsB[e] * TWO62;\n    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const int tk = tok0 + h;\n      if (tk < cnt) {\n        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);\n        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);\n      }\n    }\n  }\n}\ntemplate <bool PB>\n__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {\n  if (pd.kind == 0) return;\n  const int tid = TIDX, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;\n  constexpr int UBL = PB ? 4 : 5;\n  const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);\n  asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");\n  if (pd.kind == 1) {\n    // release (cumulative over the warpgroup\'s epilogue stores ordered by the barrier); pairs with the producer\'s\n    // acquire. Unit ub wrote inter columns ub*128 .. +127: half of phase B stage ub / 2\n    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");\n    pd.kind = 0;\n    return;\n  }\n  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;\n  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;  // designated finisher in this phase\n  if constexpr (DF) {\n  // designated finisher (kind 3): the share processed last in time by construction (phase A: the one holding the\n  // unit\'s last stage, run early by the reorder; phase B: the one holding stage 0, at its CTA\'s end). The others just\n  // count with a fire-and-forget release (no atomic round trip, no drain wait); the finisher waits for their counts\n  if (pd.kind == 2) {\n    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(fc), "r"(pd.nst) : "memory");\n    pd.kind = 0;\n    return;\n  }\n  if (wt == 0) { while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32); }\n  asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");\n  pd.kind = 0;\n  } else {\n  if (wt == 0) {\n    int old;\n    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");\n    S.wglast[wg] = old + pd.nst == 16;\n  }\n  asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");\n  const bool last = S.wglast[wg];\n  pd.kind = 0;\n  if (!last) return;\n  }\n  asm volatile("fence.acq_rel.gpu;\\n" ::: "memory");\n  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;\n  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;\n  // two n-tiles\' loads in flight before their zeroing stores and epilogues (the scout): one at a time, each load\n  // waits behind the previous tile\'s stores (they may alias), ntt serialized L2 round trips under full HBM load\n  for (int nt0 = 0; nt0 < ntt; nt0 += 2) {\n    float4 v[2];\n#pragma unroll\n    for (int k = 0; k < 2; ++k)\n      if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));\n#pragma unroll\n    for (int k = 0; k < 2; ++k)\n      if (nt0 + k < ntt) {\n        *reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);\n        const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};\n        wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);\n      }\n  }\n  if (wt == 0) *fc = 0;\n  if (!PB) {\n    asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");\n    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");\n  }\n}\n// one segment (stages [s0, s1) of unit u) on NTT n-tiles: accumulate, then finish (whole unit) or hand off (split)\ntemplate <bool PB, int NTT>\n__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,\n                                        int& seq, WgsPend& pd) {\n  const int tid = TIDX, lane = tid & 31;\n  const int warp = WARP_IDX(tid);\n  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;\n  constexpr int UBL = PB ? 4 : 5;\n  const uint32_t k16c = 16u + p.zero;  // opaque 16: the scale decode\'s multiply stays an IMAD (FMA pipe)\n  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);\n  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)\n  // k16 steps per commit group: the whole function shares one register budget (96 at 544 threads) and ptxas\n  // serializes every wgmma if any pipeline does not fit (C7512), so the wide-N variants commit 2 steps at a time\n  constexpr int GS = OKC_WGSGS;\n  uint32_t af[2][GS][4];\n  int prev = -1;  // x slot the last committed group may still read\n  // slot-0 descriptor and code pointer, once per segment: a stage adds its slot\'s offset (the address field cannot\n  // carry: shared addresses >> 4 stay below 2^14) instead of rebuilding the descriptor (~8 uniform ops per stage)\n  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);\n  const unsigned char* pc0 = ring + wg * WGS_PIECE;\n  auto stage = [&](auto first) {\n    constexpr bool FIRST = decltype(first)::value;\n    const int ws = seq % WGS_NS, xs = seq % WGS_NX;\n    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);\n    const unsigned char* pc = pc0 + ws * UNIT_BYTES;\n    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);\n    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));\n    // codes and scales one 4-step group at a time (fewer live registers)\n    uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);\n    uint2 scn = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 8 + g) * 8);\n#pragma unroll\n    for (int lg = 0; lg < 4; ++lg) {\n      const uint4 cwg = cwn;\n      const uint2 scg = scn;\n      if (lg < 3) {\n        cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);\n        scn = *reinterpret_cast<const uint2*>(pc + 8192 + (((lg + 1) * 4 + wp) * 8 + g) * 8);\n      } else if (lane == 0) {\n        mbar_arrive1(S.bars + BW_E + ws);  // every code and scale of this stage is in registers: weights slot free\n      }\n#pragma unroll\n      for (int h = 0; h < 4 / GS; ++h) {\n        const int ci = lg * (4 / GS) + h;  // commit group index in the stage\n#pragma unroll\n        for (int jj = 0; jj < GS; ++jj) {\n          const int js = h * GS + jj;      // k16 step within the 4-step load group\n          const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;\n          uint32_t r0, r1, r2, r3;\n          dq4(q, r0, r1, r2, r3);\n          // scales stored [j][h] (rows g, g+8 of step j side by side): one PRMT + one IMAD build both rows\' scales in\n          // one bf16x2, and the multiplies broadcast its halves (HMUL2 .H0_H0 / .H1_H1): 2 instructions per k16 fewer\n          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;\n          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;\n          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);\n          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);\n        }\n        wg_fence();\n#pragma unroll\n        for (int jj = 0; jj < GS; ++jj) {\n          if (FIRST && ci == 0 && jj == 0)\n            WGSMMA<NTT>::mma0(d, af[0][0][0], af[0][0][1], af[0][0][2], af[0][0][3], xd);\n          else\n            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],\n                             xd + (uint64_t)((lg * 4 + h * GS + jj) * 16));\n        }\n        wg_commit();\n        wg_wait<1>();\n        if (ci == 0) {\n          if (prev >= 0) {  // the previous stage\'s last group just retired: its x slot is free\n            if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);\n            prev = -1;\n          }\n        }\n        // the previous segment\'s deferred work, behind group OKC_WGSFCI of the first stage (scout: CI 3 lets this WG\'s\n        // own red.adds / epilogue stores drain a little longer before the count / release atomics: +0.5-1%)\n        if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);\n      }\n    }\n    prev = xs;\n    ++seq;\n  };\n  stage(std::true_type{});\n#pragma unroll 1\n  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});\n  wg_wait<0>();\n  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);\n  if (OKC_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }\n  if (slot >= 0) {  // a share of a unit split between CTAs: add it now, count it later (deferred)\n    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;\n#pragma unroll\n    for (int nt = 0; nt < NTT; ++nt)\n      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\\n" ::"l"(fb + nt * 512), "f"(d[nt][0]), "f"(d[nt][1]),\n                   "f"(d[nt][2]), "f"(d[nt][3]) : "memory");\n    // kind 3: this share finishes the unit (designated finisher, OKC_WGSDFIN): phase A the share holding stage 15,\n    // phase B the one holding stage 0\n    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};\n    return;\n  }\n  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;\n#pragma unroll\n  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);\n  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred\n}\ntemplate <bool PB>\n__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {\n  // (__forceinline__: outlined by NVVM when it grows, a CALL that makes ptxas serialize every wgmma, C7510)\n  constexpr int UBL = PB ? 4 : 5;\n  WgsPend pd{0, 0, 0, 0};\n#pragma unroll 1\n  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {\n    if (gs >= ge) {  // [sp, g1) done: then [g0, sp); the bounds come back from smem (no extra live state)\n      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);\n      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;\n    }\n    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));\n    // a unit split between CTAs: its fixup slot is the CTA holding its first stage\n    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));\n    const int ntt = (S.jC[u >> UBL] + 7) >> 3;\n    switch (ntt) {\n      case 1: wgs_seg<PB, 1>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 2: wgs_seg<PB, 2>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 3: wgs_seg<PB, 3>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 4: wgs_seg<PB, 4>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 5: wgs_seg<PB, 5>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 6: wgs_seg<PB, 6>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      case 7: wgs_seg<PB, 7>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;\n    }\n    gs += s1 - s0;\n  }\n  wgs_flush<PB>(p, S, pd);\n}\n// cost-weighted stage ranges: per-stage cost by the job\'s n-tiles, a prefix per job and phase (S.wcp, S.wcpB)\n// all 32-bit (tot * c < 2^32: tot <= 136 jobs x 512 stages x 255 x 132): no 64-bit divide subroutine calls, which run\n// from a cold instruction cache at the start of every launch\n__device__ __forceinline__ void wgs_prefix(Smem& S, int nj) {\n  uint32_t acc = 0, accB = 0;\n  for (int j = 0; j < nj; ++j) {\n    S.wcp[j] = (int)acc; S.wcpB[j] = (int)accB;\n    acc += (uint32_t)wgs_cost(0, S.jC[j]) << 9;\n    accB += (uint32_t)wgs_cost(1, S.jC[j]) << 8;\n  }\n  S.wcp[nj] = (int)acc; S.wcpB[nj] = (int)accB;\n  S.wtot = acc; S.wtotB = accB;\n}\n// stage at cost position x (phase pb), the stage whose cost interval holds x\n__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {\n  const int* pre = pb ? S.wcpB : S.wcp;\n  int lo = 0, hi = nj;  // job: last j with prefix(j) <= x\n  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }\n  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);\n  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);\n}\n__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {\n  const uint32_t tot = pb ? S.wtotB : S.wtot;\n  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);\n  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);\n}\n// this CTA\'s stage ranges (stream-K over 256-row units x 16 stages), one thread: the producers stream the same\n__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {\n  const int nj = S.njF + S.njS;\n  wgs_prefix(S, nj);\n  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);\n  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);\n}\n// the CTA whose range holds stage s (the fixup slot of a split unit is the CTA holding its first stage)\n__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {\n  const uint32_t tot = pb ? S.wtotB : S.wtot;\n  const int j = s >> (9 - pb);\n  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);\n  // largest c with floor(tot * c / G) < xe\n  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);\n  if (c > G - 1) c = G - 1;\n  while (c + 1 < G && tot * (uint32_t)(c + 1) / (uint32_t)G < xe) ++c;\n  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;\n  return c;\n}\n#endif\n\ntemplate <bool PB, bool BIG>\n__device__ __forceinline__ void run_phase(const Params& p, Smem& S, __nv_bfloat16* xbuf) {\n  const int njF = S.njF, njS = S.njS;\n  const int ubs = PB ? UB_B : UB_A, rbs = PB ? RB_B : RB_A;\n  const int nS = njS * rbs, nF = njF * ubs;\n  // fat units first (round robin over CTAs), then a skinny share sized so every CTA carries the same cost\n#if OKC_TINY\n  if (nF > 0) __trap();  // tiny build (M <= 8): a job never has more than 8 tokens, so there are no fat units\n#else\n  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }\n#endif\n  const int G = gridDim.x, c = blockIdx.x;\n  int v0, v1;\n  const int nSs = nS - dyn_pool(nS, G);  // static skinny units; [nSs, nS) is the run-time pool\n  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);\n  // cross-phase prefill: a CTA without phase-B fat units starts phase B with its skinny share, so phase A\'s last ring\n  // refills already fetch those units (same split function as phase B uses)\n  int cB0 = 0, cBn = 0;\n  bool cpf = false;\n  if (!PB) {\n    const int nFB = njF * UB_B;\n    if (c >= nFB) {\n      int b1;\n      skinny_split<BIG, true>(njS * RB_B - dyn_pool(njS * RB_B, G), nFB, G, c, cB0, b1);\n      cBn = b1 - cB0;\n      cpf = OKC_CPFF || njF == 0;\n    }\n  }\n#if OKC_WS\n  (void)cpf; (void)cBn;\n  skinny_ring_ws<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq);\n#else\n  skinny_ring<PB>(p, S, v0, v1, reinterpret_cast<unsigned char*>(xbuf), S.bars, S.seq,\n                  reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<unsigned char*>(xbuf) + OKC_NS * UNIT_BYTES), cpf, cB0, cBn, nS, nSs);\n#endif\n}\n\n// a volatile shared load at every use: hoisted, the pointer would stay live across the accumulate loops (96-register\n// cap: spills)\n__device__ __forceinline__ float* ss_cur() {\n#if OKC_WGS\n  unsigned long long v;\n  asm volatile("ld.volatile.shared.u64 %0, [%1];\\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));\n  return reinterpret_cast<float*>(v);\n#else\n  return reinterpret_cast<const Smem*>(smem_raw)->ssp;  // the skinny / fat builds have registers to spare: let it hoist\n#endif\n}\ntemplate <bool BIG>\n__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {\n  Smem& S = *reinterpret_cast<Smem*>(smem_raw);\n  __nv_bfloat16* xbuf = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);\n  const int tid = TIDX;\n  DBG(0);\n  // programmatic dependent launch: everything below reads the previous kernel\'s outputs (routing, x) or writes\n  // scratch, so wait for it here; without the launch attribute this returns at once\n  asm volatile("griddepcontrol.wait;\\n" ::: "memory");\n#if OKC_WS\n  if (tid >= NT) { ws_helper(p, S, reinterpret_cast<unsigned char*>(xbuf)); return; }\n#endif\n#if OKC_WGS\n  if (tid >= NT) {\n    if (tid < NT + 32) wgs_wproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));\n    else wgs_xproducer(p, S, reinterpret_cast<unsigned char*>(xbuf));\n    return;\n  }\n#endif\n#if FAST1_ON\n  // tiny build (M <= 8): every touched expert is one skinny job, in expert order, so this CTA\'s first units follow\n  // from the touched-expert mask alone; the last warp issues them before routing, off the cold-start critical path\n  if (tid >= NT - 32) {\n    const int ln = tid & 31;\n#if OKC_SPLIT\n    // per-expert entry counts -> jobs per expert (ceil(c / 8)) -> inclusive prefix over experts (lane = expert)\n    S.fcnt[ln] = 0;\n    __syncwarp();\n    for (int i0 = 0; i0 < p.M * 8; i0 += 32) {\n      const int i = i0 + ln;\n      int e = -1;\n      if (i < p.M * 8) { e = __ldg(p.topk_ids + i) - p.lo; if (e < 0 || e >= p.nloc) e = -1; }\n      const unsigned peers = __match_any_sync(0xffffffffu, e);\n      if (e >= 0 && ln == __ffs(peers) - 1) atomicAdd(&S.fcnt[e], __popc(peers));\n    }\n    __syncwarp();\n    int jincl = (S.fcnt[ln] + SK_T - 1) / SK_T;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, jincl, d); if (ln >= d) jincl += v; }\n    const int njob = __shfl_sync(0xffffffffu, jincl, 31);\n    const int nS1 = njob * RB_A - dyn_pool(njob * RB_A, gridDim.x);\n    const float rG1 = __fdividef(1.f, (float)gridDim.x);\n    const int v01 = muldiv_g(nS1, blockIdx.x, gridDim.x, rG1), v11 = muldiv_g(nS1, blockIdx.x + 1, gridDim.x, rG1);\n    const int n1 = min(OKC_FAST1, v11 - v01);\n    int fex[OKC_FAST1 > 0 ? OKC_FAST1 : 1];\n#pragma unroll\n    for (int i = 0; i < OKC_FAST1; ++i) {\n      const int jj = (v01 + i) >> RB_A_LOG;   // (n1 is warp-uniform: every lane runs the same ballots)\n      fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;\n    }\n#elif OKC_F1EARLY\n    // the topk loads go out first (E <= 64 in the tiny builds: two per lane at most) and lane 0 initializes the\n    // barriers while they are in flight (the inits used to wait behind the cold loads)\n    uint32_t m = 0;\n    const int E8 = p.M * 8;\n    const int ev0 = ln < E8 ? __ldg(p.topk_ids + ln) : 0, ev1 = ln + 32 < E8 ? __ldg(p.topk_ids + ln + 32) : 0;\n    if (ln == 0) {\n      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);\n      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);\n      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }\n      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    }\n    if (ln < E8) { const int e = ev0 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }\n    if (ln + 32 < E8) { const int e = ev1 - p.lo; if (e >= 0 && e < p.nloc) m |= 1u << e; }\n    for (int i = ln + 64; i < E8; i += 32) {  // (never in the tiny builds: M <= 8)\n      const int e = __ldg(p.topk_ids + i) - p.lo;\n      if (e >= 0 && e < p.nloc) m |= 1u << e;\n    }\n    m = __reduce_or_sync(0xffffffffu, m);\n#endif\n    if (ln == 0) {\n#if OKC_SPLIT || !OKC_F1EARLY\n      for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);\n      for (int k = 0; k < OKC_NS; ++k) mbar_init(S.wse + k, NW);\n      for (int k = 0; k < NRB; ++k) { mbar_init(S.wsrf + k, OKC_WSB ? 1 : NW); mbar_init(S.wsre + k, 1); }\n      asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n#endif\n#if OKC_SPLIT\n      const int v0 = v01, n = n1;\n#else\n      const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);  // static part (pool tail claimed at run time)\n      const float rG = __fdividef(1.f, (float)gridDim.x);\n      const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);\n      const int n = min(OKC_FAST1, v1 - v0);\n#endif\n      asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");\n#if OKC_SPLIT\n#pragma unroll\n      for (int i = 0; i < OKC_FAST1; ++i) {\n        if (i >= n) break;\n        const int v = v0 + i;\n        const int e = fex[i];\n#else\n      for (int i = 0; i < n; ++i) {\n        const int v = v0 + i;\n        const int e = (int)__fns(m, 0, (v >> RB_A_LOG) + 1);\n#endif\n        const unsigned char* src = p.wAu + ((size_t)e * RB_A + (v & (RB_A - 1))) * (size_t)UNIT_BYTES;\n        unsigned char* slot = reinterpret_cast<unsigned char*>(xbuf) + i * UNIT_BYTES;\n        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(S.bars + i)), "r"(UNIT_BYTES) : "memory");\n        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"\n                     ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(S.bars + i)) L2H_ARG : "memory");\n      }\n      S.preissued = n > 0 ? n : 0;\n    }\n  }\n#endif\n  // pull every token row of x into L2 now (one 128 B line per thread-iteration); the skinny jobs read them later\n  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)\n    asm volatile("prefetch.global.L2 [%0];\\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));\n  for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {  // fp8 e4m3 code -> bf16x2(value * 2^64), computed (no global load)\n    const int sgn = i >> 7, ex = (i >> 3) & 15, mt = i & 7;\n    uint32_t b;\n    if (ex == 15 && mt == 7) {\n      b = 0xFFFFu;\n    } else {\n      float v = ex == 0 ? (float)mt * 0x1p-9f : (1.f + (float)mt * 0.125f) * __int_as_float((ex - 7 + 127) << 23);\n      v *= 0x1p64f;\n      b = __float_as_uint(sgn ? -v : v) >> 16;\n    }\n    S.lut[i] = b | (b << 16);\n  }\n  if (tid == 0) {\n#if !FAST1_ON\n#if OKC_WGS\n    // full slots (TMA tx), empty slots (one arrival per consumer warp), partials ready (every consumer thread),\n    // partial buffer free (the epilogue warpgroup)\n    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);\n#else\n    for (int k = 0; k < 12; ++k) mbar_init(S.bars + k, 1);\n#endif\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    S.preissued = 0;\n#endif\n    S.seq = 0;\n    S.fseq = 0;\n    S.preissuedB = 0;\n    S.xbuf_ptr = xbuf;\n    // the generation can only change at this launch\'s grid barrier, which every CTA reaches after this point\n    const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);  // launch generation (bumped at the barrier)\n    S.gen = gen;\n    S.ssp = (gen & 1) ? p.ss1 : p.ss;\n  }\n#if SKDYN\n  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;\n#endif\n  route(p, S);\n#if OKC_WGS && OKC_WGSPR\n  __threadfence_block();\n  asm volatile("bar.arrive 7, %0;\\n" ::"n"(NT + 32) : "memory");  // the x producer computes the stage ranges\n#endif\n  DBG(1);\n  {  // the previous launch\'s ss copy and barrier counter are the next launch\'s: zero them now (this CTA\'s share)\n    float* other = (S.gen & 1) ? p.ss : p.ss1;\n    for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;\n    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;\n  }\n#if OKC_WS\n  if (tid == 0) {  // this CTA\'s unit ranges for the helper warp (the same exact split run_phase uses: no fat jobs)\n    const int G = gridDim.x, c = blockIdx.x;\n    const float rG = __fdividef(1.f, (float)G);\n    const int nA = S.njS * RB_A, nB = S.njS * RB_B;\n    S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);\n    S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);\n  }\n  WS_JOIN();\n#endif\n#if OKC_WGS\n  if (tid < 32) {  // padded-row base of every job in xA / xB (warp scan)\n    const int nj = S.njF + S.njS;\n    int carry = 0;\n    for (int j0 = 0; j0 < nj; j0 += 32) {\n      const int j = j0 + tid;\n      const int v = j < nj ? (((S.jC[j] + 7) >> 3) << 3) : 0;\n      int incl = v;\n#pragma unroll\n      for (int d = 1; d < 32; d <<= 1) { const int t = __shfl_up_sync(0xffffffffu, incl, d); if (tid >= d) incl += t; }\n      if (j < nj) S.jrow[j] = carry + incl - v;\n      carry += __shfl_sync(0xffffffffu, incl, 31);\n    }\n    if (tid == 0) S.jrow[nj] = carry;\n  }\n  CTA_SYNC();\n  // phase A\'s x into xA (this CTA\'s share of the rows), before the producers start: its x reads do not queue behind\n  // every CTA\'s first weight stages\n  wgs_gather(p, S);\n  DBG(7);\n  WS_JOIN();\n  DBG(6);\n  {\n    unsigned char* ring = reinterpret_cast<unsigned char*>(xbuf);\n    int seq = 0;\n    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);\n    DBG(2);\n    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);\n    DBG(3);\n  }\n#else\n  run_phase<false, BIG>(p, S, xbuf);\n  DBG(2);\n  run_phase<true, BIG>(p, S, xbuf);\n  DBG(3);\n#endif\n#if OKC_WS\n  WS_JOIN();  // the helper\'s last epilogue stores are visible\n#endif\n  // programmatic dependent launch: the next kernel may start its own prologue now (its griddepcontrol.wait still\n  // waits for this whole grid to finish and its writes to be visible)\n  asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");\n  // grid barrier on this launch\'s counter (two, by generation: the other one was zeroed by this launch for the next);\n  // the last arriver bumps the generation, which no CTA of this launch reads again\n#if OKC_FINPF && OKC_FINCOL && !OKC_WGS\n  // the CTA\'s first final item: its routing (pos) and route weights are inputs, so they load before the barrier\n  constexpr int FSEGP = HD / (NT * 4);\n  const int itp = blockIdx.x;\n  const bool hasp = itp < p.M * FSEGP;\n  const int tkp = hasp ? itp / FSEGP : 0;\n  int qvp[8];\n  float wvp[8];\n#pragma unroll\n  for (int s = 0; s < 8; ++s) {\n    qvp[s] = hasp ? (int)S.pos[tkp * 8 + s] : -1;\n    wvp[s] = (qvp[s] >= 0) ? __ldg(p.topk_w + tkp * 8 + s) : 0.f;\n  }\n#endif\n  CTA_SYNC();\n  if (tid == 0) {\n    int* bc = p.ctr + 4 + (S.gen & 1);\n    __threadfence();\n    const int old = atomicAdd(bc, 1);\n    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);\n    while (ld_acquire(bc) < (int)gridDim.x) __nanosleep(64);\n  }\n  CTA_SYNC();\n  DBG(4);\n  // phases A and B are over everywhere: zero the per-launch flags for the next launch (this CTA\'s share)\n  {\n    const int G = gridDim.x, i0 = blockIdx.x * NT + tid;\n    if (i0 < 2) p.ctr[i0] = 0;  // dynamic pool counters\n    for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;\n#if OKC_WGS\n    for (int i = i0; i < JMAX; i += G * NT) p.xready[i] = 0;\n    for (int i = i0; i < JMAX * 16; i += G * NT) p.doneAs[i] = 0;\n#endif\n  }\n  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]\n#if OKC_WGS && OKC_WGSFINSS\n  // item = one token\'s whole row (thread = 8 columns): pass 1 sums each local route\'s y^2 over the row (warp\n  // shuffles, then the 16 warps\' partials through smem: the ring is free now), pass 2 re-reads the rows (L2 hits)\n  {\n    static_assert(HD == NT * 8, "8 columns per thread");\n    float* red = reinterpret_cast<float*>(xbuf);\n    const int lane = tid & 31, warp = WARP_IDX(tid);\n    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {\n      int qv[8];\n#pragma unroll\n      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];\n      float ps[8];\n#pragma unroll\n      for (int sl = 0; sl < 8; ++sl) {\n        ps[sl] = 0.f;\n        if (qv[sl] >= 0) {\n          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;\n          const float4 a = __ldcg(src), b = __ldcg(src + 1);\n          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;\n        }\n      }\n#pragma unroll\n      for (int sl = 0; sl < 8; ++sl)\n        if (qv[sl] >= 0) {  // uniform over the CTA (one token)\n#pragma unroll\n          for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);\n        }\n      if (lane == 0) {\n#pragma unroll\n        for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];\n      }\n      CTA_SYNC();\n      if (tid < 8) {\n        float tsum = 0.f;\n        for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];\n        red[NW * 8 + tid] = tsum;\n      }\n      CTA_SYNC();\n      float acc[8];\n#pragma unroll\n      for (int i = 0; i < 8; ++i) acc[i] = 0.f;\n#pragma unroll\n      for (int sl = 0; sl < 8; ++sl)\n        if (qv[sl] >= 0) {\n          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);\n          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;\n          const float4 a = __ldcg(src), b = __ldcg(src + 1);\n          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;\n          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;\n        }\n      uint4 o;\n      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);\n#pragma unroll\n      for (int i = 0; i < 4; ++i) {\n        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);\n        ow[i] = *reinterpret_cast<uint32_t*>(&v);\n      }\n      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;\n      CTA_SYNC();  // red is reused by the next token\n    }\n  }\n#elif OKC_FINCOL\n  // column-parallel: item = (token, 1024-column segment); thread = 4 columns\n  constexpr int FSEG = HD / (NT * 4);  // column segments per token (thread = 4 columns)\n  int it0 = blockIdx.x;\n  if (hasp) {   // first item: weights / positions from before the barrier; all 16 loads issued before the math\n    const int col = (itp % FSEG) * (NT * 4) + tid * 4;\n    float ssv[8];\n    float4 yv[8];\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      ssv[s] = qvp[s] >= 0 ? __ldcg(ss_cur() + qvp[s]) : 0.f;\n      yv[s] = qvp[s] >= 0 ? __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)qvp[s] * HD + col)) : make_float4(0.f, 0.f, 0.f, 0.f);\n    }\n    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      if (qvp[s] >= 0) {\n        const float r = wvp[s] * rsqrtf(ssv[s] * (1.f / HD) + 1e-8f);\n        acc.x += r * yv[s].x; acc.y += r * yv[s].y; acc.z += r * yv[s].z; acc.w += r * yv[s].w;\n      }\n    }\n    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);\n    uint2 o;\n    o.x = *reinterpret_cast<uint32_t*>(&o0);\n    o.y = *reinterpret_cast<uint32_t*>(&o1);\n    *reinterpret_cast<uint2*>(p.out + (size_t)tkp * HD + col) = o;\n  }\n  it0 += gridDim.x;\n  for (int it = it0; it < p.M * FSEG; it += gridDim.x) {\n    const int tk = it / FSEG, col = (it % FSEG) * (NT * 4) + tid * 4;\n    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      const int q = S.pos[tk * 8 + s];\n      if (q >= 0) {\n        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);\n        const float4 v = __ldcg(reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD + col));\n        acc.x += r * v.x; acc.y += r * v.y; acc.z += r * v.z; acc.w += r * v.w;\n      }\n    }\n    __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);\n    uint2 o;\n    o.x = *reinterpret_cast<uint32_t*>(&o0);\n    o.y = *reinterpret_cast<uint32_t*>(&o1);\n    *reinterpret_cast<uint2*>(p.out + (size_t)tk * HD + col) = o;\n  }\n#else\n  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {\n    float acc[16];\n#pragma unroll\n    for (int i = 0; i < 16; ++i) acc[i] = 0.f;\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      const int q = S.pos[tk * 8 + s];\n      if (q >= 0) {\n        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);\n        const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD) + tid * 4;\n#pragma unroll\n        for (int i = 0; i < 4; ++i) {\n          float4 v = __ldcg(src + i);\n          acc[4 * i] += r * v.x; acc[4 * i + 1] += r * v.y; acc[4 * i + 2] += r * v.z; acc[4 * i + 3] += r * v.w;\n        }\n      }\n    }\n    uint4 o[2];\n    uint32_t* ow = reinterpret_cast<uint32_t*>(o);\n#pragma unroll\n    for (int i = 0; i < 8; ++i) {\n      __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);\n      ow[i] = *reinterpret_cast<uint32_t*>(&v);\n    }\n    uint4* dst = reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 16);\n    dst[0] = o[0]; dst[1] = o[1];\n  }\n#endif\n  DBG(5);  // nothing to reset at exit: the flags were zeroed after the barrier, ss is double buffered\n}\n\n}  // namespace okc\n\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n\nstatic size_t okc_smem_bytes() {\n  size_t base = ((sizeof(okc::Smem) + 127) / 128) * 128;\n#if OKC_WGS\n  return base + (size_t)okc::WGS_NS * okc::UNIT_BYTES + (size_t)okc::WGS_NX * okc::WGS_XS;\n#endif\n  size_t xa = (size_t)OKC_NS * okc::UNIT_BYTES + (OKC_SKT > 8 ? (size_t)okc::NW * 8 * okc::X1P * 2 : 0);\n  size_t xb = (size_t)okc::NSF * okc::UNIT_BYTES + 2 * (size_t)okc::FT_T * okc::XP_FT * 2;\n  return base + (xa > xb ? xa : xb);\n}\n\nstatic int g_okc_pdl = 0;  // launch with programmatic stream serialization (PDL); off unless okc_set_pdl(1)\n\nvoid okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }\n\nvoid okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,\n             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {\n  okc::Params p;\n  p.wA = (const uint4*)w[0].data_ptr(); p.sA = (const uint4*)w[1].data_ptr(); p.gsA = (const float*)w[2].data_ptr();\n  p.wB = (const uint4*)w[3].data_ptr(); p.sB = (const uint4*)w[4].data_ptr(); p.gsB = (const float*)w[5].data_ptr();\n  p.lut = (const uint32_t*)w[6].data_ptr(); p.normw = (const __nv_bfloat16*)w[7].data_ptr();\n  p.wAf = (const unsigned char*)w[8].data_ptr(); p.wBf = (const unsigned char*)w[9].data_ptr();\n  p.wAu = (const unsigned char*)w[10].data_ptr(); p.wBu = (const unsigned char*)w[11].data_ptr();\n  if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }\n  else { p.wAn = p.wAf; p.wBn = p.wBf; }  // no natural copies: the wgmma path must stay off (OKC_WGMIN 9)\n#if OKC_WGS\n  TORCH_CHECK(w.size() > 13, "OKC_WGS needs the WGS weight copies (w[12], w[13])");\n  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)okc::EMAX + (size_t)okc::EMAX * okc::HD + okc::WGS_FIXF,\n              "OKC_WGS needs the stream-K fixup area after ybuf (scratch[1])");\n  p.wAs = (const unsigned char*)w[12].data_ptr(); p.wBs = (const unsigned char*)w[13].data_ptr();\n#else\n  p.wAs = nullptr; p.wBs = nullptr;\n#endif\n  p.zero = 0;\n  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();\n  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;\n#if OKC_WGS && OKC_RLOAD\n  TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");\n#endif\n  int* ib = (int*)scratch[0].data_ptr();\n  p.ctr = ib; p.doneA = ib + 8;\n  p.ss = (float*)scratch[1].data_ptr();\n  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + okc::EMAX, "scratch[0] needs the second ss copy");\n  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);\n  p.ybuf = p.ss + okc::EMAX;\n  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();\n#if OKC_WGS\n  TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)okc::EMAX + 2 * (size_t)okc::WGS_XROWS) * okc::HD,\n              "OKC_WGS needs xA / xB after inter (scratch[2])");\n  p.xA = p.inter + (size_t)okc::EMAX * okc::HD;\n  p.xB = p.xA + (size_t)okc::WGS_XROWS * okc::HD;\n  p.xready = ib + 8 + 512;\n  p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)okc::EMAX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) + 2 * okc::WGS_SLOTS * 4;\n#else\n  p.xA = p.xB = nullptr;\n  p.xready = nullptr;\n  p.doneAs = nullptr;\n#endif\n  p.out = (__nv_bfloat16*)out.data_ptr();\n  p.dbg = scratch.size() > 3 ? (unsigned long long*)scratch[3].data_ptr() : nullptr;\n  static bool attr = false;\n  size_t sm = okc_smem_bytes();\n  if (!attr) {\n    cudaError_t e0 = cudaFuncSetAttribute(okc::moe_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\n    cudaError_t e1 = cudaFuncSetAttribute(okc::moe_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\n    (void)e0; (void)e1;\n    attr = true;\n  }\n  cudaStream_t st = at::cuda::getCurrentCUDAStream();\n  // large batches run the variant with the fat path inlined (and wgmma); small ones keep it out of line, which\n  // leaves the skinny loop\'s code and registers as tuned\n  if (g_okc_pdl) {\n    cudaLaunchConfig_t cfg = {};\n    cfg.gridDim = dim3((unsigned)grid);\n    cfg.blockDim = dim3(okc::NTL);\n    cfg.dynamicSmemBytes = sm;\n    cfg.stream = st;\n    cudaLaunchAttribute at[1];\n    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n    at[0].val.programmaticStreamSerializationAllowed = 1;\n    cfg.attrs = at;\n    cfg.numAttrs = 1;\n    if (p.M >= OKC_BIGM) cudaLaunchKernelEx(&cfg, okc::moe_fused<true>, p);\n    else cudaLaunchKernelEx(&cfg, okc::moe_fused<false>, p);\n    return;\n  }\n  if (p.M >= OKC_BIGM) okc::moe_fused<true><<<(int)grid, okc::NTL, sm, st>>>(p);\n  else okc::moe_fused<false><<<(int)grid, okc::NTL, sm, st>>>(p);\n}\n\n\n'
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
