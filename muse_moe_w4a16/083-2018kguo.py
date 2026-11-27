# okc: problem=muse_moe_w4a16
"""moesmall-vj12 (Oct 29): vj11 + deterministic bs8 (5-8 tokens) moe_fused. Lab knobs for deterministic small-T reductions: VJ_DSS (moe_fused T <= 8: per-(route, 16-row block) sum-of-squares
slots added in a fixed order in the final pass, lib/vj_moe.py OKC_DSS) and EWG_PRS_DET (PRS T 9-16 split-K GEMM2: per-piece slices
added in K order by the post, lib/expert_wgs.py). Both replace self-zeroing float atomics; outputs are run-to-run bitwise stable.
moex-vj11 (Oct 28, winners): vj10 + lib EWG_WF (winmoe-f c2a: mode-0 8 buffers x 4 wgmmas per commit; ewg_post_l3<2> post from 129 tokens).
moex-vj10 (Oct 28, winners): vj9 + lib EWG_WA (winmoe-a sub_c1: per-tile G1->G2 counters at 65-128 tokens with empties first, wgmma n24/40/56 on the bs128/256 grid) + CUDA PDL post up to 256 tokens.
moex-vj9 (Oct 27, round 3): vj8 + vjeux moe_fused on the v5 8-op decode layout (lib/vj_moe.py OKC_DQ5, lab/moex/pipe: bs1 -1.2%, bs8 -2.5% paired).
moex-vj8 (Oct 27): moex + vjeux's TINY / TINY2 expert builds (lib/vj_moe.py, okc-2026@3fa2f6b, Apache-2.0, team vjeux)
at 1-8 tokens (paired vs moex: bs1 -1.5..-3.3%, bs8 -1.1..-1.8%; lab/moex/vj/h1, h2, f1); its builds run in a thread beside ours.
moe24 (lane-1027c): moe22 + EWG_FP lab knob (post folded into GEMM2). moe21 (lane-1026d): moe20 with PRS only through 16 tokens (EWG_PRS_MAX=16: at 17-32 tokens the decode layer's concentrated routing reads hot experts once on the grid path, decode-32 -5.5%) + EB1_UQ (bs1: OR-reduced local mask, distinct-slot weights; -2.5% instructions, bitwise equal). moe20 (lane-1026c): moe19c + fused persistent PRS also at 9-32 tokens (every expert's tokens in N = 8 chunks: EWG_PRS_BT=8, EWG_PRS_MAX=32; no GEMM2 split-K above 8 tokens, EWG_PRS_SK9=1) + EWG_PL=3 (lean producer loop outside PRS). moe19c (lane-1026b): moe18a on lib with the moe19 instruction diet (EWG_HP/LB/SR/PE=1, EWG_SU=2: lib defaults) + EWG_G=2. moe18a (lane-1026): moe17c + EWG_LX4=1 (one ldmatrix.x4 per 2 k16 steps for N = 8 mma.sync tiles). moe17c (lane-1103): moe15b on lib with EWG_PW=1 (one producer warp loops for N <= 16 tiles and in PRS; bs32 -3%, bs16 -2%, bs8 -2%). moe15b (lane-1101): moe14q on lib with the expert_bs1 PN template fix (default GEMM1 no longer spills; bs1 = moe13f's kernel). moe14q (lane-1031): moe14p + E4M3 v3 records at every token count (no bf16-scale records). moe14 (lane-1031): moe13p on lib with one v3 copy of A13/A2 (lib/expert_tiny ET_V3, default 1; ET_V3=0 = v2) and no ws_small copy. moe13 (lane-1030): moe12p + EWG_V3 (v3 fp4 bit layout) lab knob. moe12 (lane-1029): env-driven fused persistent lab bundle. moe11 (lane-1028): moe9 on lib with the EWG_PRS lab knob (persistent G1 at <= 8 tokens; off by default). MOE-5 lab composite: sub_moe4 (lib/expert_wgs.py; lab knobs via the environment). The EWG_SC / EWG_PERS archive is
lab/moe5/expert_wgs_lab.py (include it here instead of the lib file to rerun them)."""
# ---- begin lib/expert_wgs.py (bundled from okc/lib) ----
"""NVFP4 routed experts for 2-512 tokens (moe bs 8/16/32/128/256), H200: register-A wgmma with small token tiles, so each
weight is decoded once per <= 64-token tile of its expert (bs256: 1.05 decodes per weight vs 1.56 with 16-token tiles).

Used by: muse_moe_w4a16 (bs 32/128/256 via expert_nvfp4_wgs). Owner: moe lane (MOE-3). Built from lib/expert_ws.py
(prefill lane's warp-specialized register-A wgmma kernel, which runs 404 / 526 us at moe bs128 / 256: one CTA per SM,
wgmma.wait 1, tiles for 256 routes). Changes for few tokens per expert (bs256: 15.6 tokens per active expert, p90 31):
  * tile = <= 64 token slots of one expert, found in-kernel from expert_tiny's route counts with one load per lane and
    a warp prefix sum (a serial 32-load chain here cost ~35 us); wgmma N = 16/32/48/64 from the tile's real count;
  * 128-k stages; prepare() copies weights and bf16 scales so a (64-row group, 128-k stage) is one contiguous 4 KB +
    1 KB block (plain bulk copies, not strided TMA boxes); stage count per N from a 104 KB ring;
  * 2 CTAs per SM, setmaxnreg 40 (producer WG) / 96 (2 consumer WGs): with 80 registers ptxas serializes every wgmma
    (C7512, wait 0 after each) - check the build log (EWG_VERBOSE=1) after any change;
  * wgmma.wait NB-1 with NB = 4; the empty-barrier arrive is predicated inside one asm block (a divergent branch
    between wgmmas also serializes them);
  * same packed weights / route / post contract as lib/expert_grouped.py (inter rows e * M + p, y rows e * M + p).
Same v2 decode (11 int ops + 4 bf16 muls per 8 weights), bit-identical values to expert_grouped.
Measured (moe local judge, 6 inputs per shape, whole MoE, Oct 23): bs32 150 us (ws_small 161), bs128 195 (pipe2 250),
bs256 230 (pipe2 325). GEMM1 bs256 152 us at 73% DRAM, GEMM2 83 us at 68%, issue ~65%.
Rows are permuted in prepare (_ewg_perm) so SwiGLU / bf16x2 stores happen in registers (no smem epilogue; ~1%).
MOE-4 (Oct 23 late): wgmma N = 8 for tiles of <= 8 tokens (~2-3% per GEMM), 4 / 2 accumulator chains at N 16 / 32,
dispatch from 2 tokens (ties ws_small at bs 8/16). MOE-5: 9-64 tokens run 64-row CTAs (one consumer warpgroup,
3 CTAs/SM; ewg_gemm<NB, 2>) so the last wave's tail is half as long: bs16 -7%, bs32 -2%. Lab knobs, measured and left off (muse_moe_w4a16/BEAM.md K round 2):
EWG_PDL (GEMM2 early start, per-tile counters), EWG_S8 (e4m3 scales in the stream), EWG_SMALL (3 CTAs/SM build),
EWG_G (wgmmas per commit), EWG_DRY (dry runs), EWG_TRACE (per-CTA timeline, lab/moe4/trace.py).
Killed: persistent CTAs with the ring flowing across items (same register epilogue), slower
(bs256 291, bs128 239; muse_moe_w4a16/lab/moe3/expert_wgs_v3_persistent.py). Ring 104 vs 110 KB, NB 2/3/4: flat.
"""
# ---- begin lib/expert_ws.py (bundled from okc/lib) ----
"""NVFP4 routed experts for 128+ routes per active expert (prefill turns and first turns), H200: warp-specialized
register-A wgmma in CUDA.

Used by: muse_prefill_layer (all prefill shapes). Owner: prefill lane. Same packed weights as lib/expert_tiny.py
(v2 bit-scattered, from expert_tiny_prepare) plus bf16 block scales (expert_ws_prepare); same output contract as
lib/expert_wgmma.py (bf16 [T * top_k, H] per route; rows of non-local routes unwritten).

Design (prefill lab muse_prefill_layer/lab/ewv_v2.py and JOURNAL Oct 23):
  * Own routing (3 small kernels): local routes sorted by expert (compact), tiles of <= 256 routes of one expert
    (replaces moe_align_block_size: 15 / 32 / 146 us at 753 / 3012 / 16K tokens; it also sized the grid for 256
    experts, so most blocks were empty).
  * Transposed product acc[64 weight rows, routes] = W @ X^T: decoded weights are wgmma's register A operand.
  * CTA = 1 producer warpgroup + 2 consumer warpgroups (setmaxnreg 56 / 224). Producer: 8 lanes per activation row
    gather the tile's routes with cp.async (128B swizzle, the wgmma B layout); thread 0 loads the weight and scale
    tiles by TMA; one full mbarrier per stage (128 cp.async arrivals + 1 expect_tx), one empty mbarrier (8 warps).
  * Each consumer WG: 64 weight rows x the tile's routes. Gated GEMM1: WG0 gate rows, WG1 the same up rows;
    SwiGLU (fp32) in the epilogue through shared memory; writes h in sorted order, GEMM2 reads it there and
    scatters y per route.
  * Decode: the moe lane's v2 layout, 11 int ops + 4 bf16 muls per 8 weights; scale pairs via .H0_H0/.H1_H1.
  * wgmma N per tile from its real route count (32/64/128/192/256) and stage count per N (5..16 stages).
  * Small tiles take several 64-row weight blocks per warp (EWS_MODES[1]: 4 at <= 64 routes, 2 at <= 128): each
    warp interleaves independent decode -> wgmma chains instead of waiting on one (a lone N=32 block cost ~22 us,
    nearly as much as a full one). The routing scan writes one work item (tile << 8 | column block) per CTA.
  * PDL GEMM1 -> GEMM2: GEMM1 triggers its dependents at start, so GEMM2 CTAs take SMs freed by GEMM1's tail and
    each waits only for its own tile's GEMM1 items (per-tile counters; deadlock-free since PDL launches the
    secondary only after every primary CTA has started). Fills the 1.6-wave tail at turn 1.
  * Optional per-CTA timeline (trace=[None]*3, lib/ktrace.py rows: start/end, SM, item; marks 0 first stage landed,
    1 consumer 0 mainloop done, 2 epilogue start). Build with EWS_TRACE=1 or KTRACE=1 (-DKTRACE); off by default.
  * Producer row indices: all 16 loads issued together, divide by top_k as a shift (was 16 serialized L2 trips:
    GEMM1 prologue 8 -> ~3 us). MoE GEMMs (same-session --rr): turn 1 327 -> 320, turn 4 940 -> 901, 16K 4926 -> 4708 us.
  * GEMM1's per-tile done counter (PDL GEMM2 waits on it): CTA barrier + one red.release.gpu by the counting thread
    instead of a membar.gl in every consumer thread (EWS_RELF, default 1): MoE -0.4..-0.7% paired, bit-identical.
  * Consumers load the next stage's weight/scale words right after issuing a step's last wgmma, and the register
    split is producer 80 / consumers 208: together +2.6% / +2.6% / +3.0% at turn 1 / turn 4 / 16K (each alone: none).
  * GEMM2 tail split-K (EWS_SPLIT, default on; prefill lane Oct 26): items are ~uniform (~45 us), so the call ends with a
    wave-quantized GEMM2 tail. The routing scan computes r = (GEMM1 + GEMM2 items) % SMs on the device; when r <= SMs / 4
    its last 2r GEMM2 items run as half-K pairs (own template instances), the second finisher adds the other half's fp32
    accumulators (fixed-stride slots; a + b is order-free, so results are deterministic). Turn 1 sliding (672 items,
    r = 12): MoE -3.6%, layer -1.9% paired; other shapes r > SMs / 4: unchanged, bit-identical. fp32 sum order only.
  * Grids sized by _ews_item_bound (EWS_BOUND, default on): the most items any routing of T x top_k routes can give,
    no host sync (2522 vs 3584 CTAs at turn 1); fewer empty CTAs ahead of GEMM2's PDL launch: t1 full MoE -0.8%.
  * Default on (prefill lane Oct 26 s4, bit-identical): EWS_TINY, tiles of <= 8 / 16 / 24 routes at wgmma N 8 / 16 / 24
    (mode 2); EWS_N64NB1, the N 64 x 4-block instance single-buffers its A fragments (its NB 2 build spilled ~16 LDL per
    k-step per warp: 72 us items; basics SPILL flag). Layer paired vs both off: -0.44 / -0.25 / -0.35 / -0.40% t1s/t1f/t4s/t4f.
    Small-N items (N <= 32 x 4 blocks, ~45 us) are MMA (~20 us) + a ~17-26 us stream floor that do not overlap (EWS_ORC
    lab oracles); deeper fragment groups (EWS_SMALLNB=4) do nothing. EWS_LOOPG1 (EWS_LOOP on GEMM1 only): t1s +0.2%.
  * EWS_LOOP (lab, off): static-stride item loop at grid = bound / k; k = 2 unrolled compiles clean (no C75xx) and gets
    part of the exact-grid oracle (t1 full -1.8%) but t1 sliding +1%; rolled or k = 4, or with EWS_SPLIT: C7512.
Bit-identical to lib/expert_wgmma.py (except split items: fp32 summation order). Measured (our H200, official-style routing, GEMMs + routing, us): turn 1
(1352 / 1276 routes) 354 / 324 (previous version 360 / 367); turn 4 1041 / 1014 (1100 / 1056); first turn 16K
a tie within the bench's +-4% order noise (~5200). A fused persistent GEMM1+GEMM2 kernel with a dynamic queue was
slower (lab/ews_v5.py: wgmma serialized / spills at B32=4, and slower blocks even without). Needs CUDA 12.3+ (TMA, setmaxnreg), sm_90a; links -lcuda.
"""
# ---- begin lib/expert_tiny.py (bundled from okc/lib) ----
"""NVFP4 routed experts for very few tokens (1 per step; correct at any count), H200.

Used by: muse_moe_w4a16 (bs 1), muse_decode_layer (candidate for T = 1). Owner: decode-layer lane; kernel
from the moe lane (muse_moe_w4a16/lab/cuda_moe.py moe_gemm, layout 2 = its v4 submission at bs 1).
Shared with lib/expert_grouped.py: the repack, routing and post kernels (one expert_tiny_prepare(...)
state serves both; lib/expert_grouped.py's expert_nvfp4(...) picks the kernel by token count).

Weight layout (prepare, untimed, lossless: the same 4 bits per value, reordered): for expert e, 16-row
tile j, 64-wide K chunk c and lane l, one 16-byte group holds that lane's mma.m16n8k16 A fragments for
the chunk's four k16 steps (one 32-bit word per step). Inside a word each E2M1 code's 4 bits are
scattered to where its bf16 lane needs them ("v2", bit-scattered): fragment register r0 = q & mask,
r1 = (q << 3) & mask, r2/r3 = two shifts + two logic ops each -> 11 integer ops per 8 weights (Marlin's
fixed-position decode needs 15). Each decoded value is the e2m1 value * 2^-126 as bf16, exact.
Block scales stay one E4M3 byte each, stored per tile/chunk as [16 rows][4 groups]; a byte becomes the
bf16 pair scale * 2^100 with one prmt + one integer multiply-add (needs normal positive scales:
expert_tiny_supported). The epilogue multiplies by 2^26 * global scale.

Kernel (expert_tiny): work item = (active local expert, 16-row tile); the CTA's KS = 4 warps split K and
reduce through shared memory; next chunk's weights, scales and token fragments prefetched in registers.
Measured (moe problem, our H200, Oct 23): bs 1 total ~44 us (GEMMs ~35) vs SGLang 77 -> 1.81x; at bs 1
it beats the cp.async-staged kernel (lib/expert_grouped) and lean Marlin (56 us).
Kernels: route (Triton) -> GEMM1 + SwiGLU (CUDA) -> GEMM2 (CUDA) -> post-expert norm + weighted sum (Triton).
At exactly 1 token with E = 32, I = H = 4096, expert_tiny(...) dispatches to lib/expert_bs1.py (included below; 2 launches,
no glue; moe bs1 31.0 vs 40.5 us local judge). expert_tiny_prepare adds its state.
"""
import os

import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# ---- begin lib/expert_bs1.py (bundled from okc/lib) ----
"""NVFP4 routed experts for exactly 1 token (moe bs 1, decode layer T = 1), H200: 2 launches, no glue kernels.

Owner: moe lane (MOE-TINY). Kernel from muse_moe_w4a16/lab/tiny/t4_kernel.py (family J round 2 in BEAM.md).
Same packed weights as lib/expert_tiny.py (expert_tiny_prepare builds them; expert_bs1_prepare adds 2 tiny buffers).
- GEMM1+SwiGLU and GEMM2 are lib expert_tiny's math (mma.m16n8k16, weights as A in the v2 bit-scattered layout, K split
  over 8 warps, smem reduce) with less overhead per weight: the 64-k chunk loop is fully unrolled (K = 4096 at compile
  time, so every load is base + immediate), 2 chunks of register lookahead, x / the expert's inter row copied once per
  CTA into shared memory permuted so a lane's B words per chunk are 2 LDS.128, and the two block-scale pairs of a word
  built by ONE prmt + ONE imad (pair = (row g, row g+8)) with HMUL2's .H0_H0/.H1_H1 swizzle doing the duplication;
- routing read in-kernel from the 8 ids (no route launch); GEMM2 PDL-launched (its weights load before
  griddepcontrol.wait); post-norm + weighted sum fused into GEMM2: per-expert sum of squares by atomics in the epilogue,
  the last CTA to finish combines all experts' rows and resets the counters (no memset launch).
Measured (moe bs1, local judge, 6 fresh inputs): 30.97 us vs expert_tiny ks=8 40.5 (SGLang 79.9) -> 2.58x.
Needs E = 32 local experts, I = H = 4096, positive normal E4M3 scales (expert_tiny_supported).
"""
import os
import torch
from torch.utils.cpp_extension import load_inline
# ---- begin lib/ktrace.py (bundled from okc/lib) ----
"""ktrace: in-kernel timelines for CUDA and Triton kernels (lab tooling; compiled out by default).

Standalone (torch + numpy, Triton optional; nothing project-specific), so it can be lifted into its own repo with
lab/ktimeline.py, lab/kgraph.py, lab/ktrace_diff.py, lab/kpm.py, lab/kstalls.py and lab/ktrace_bench.py
(quickstart: lab/ktrace-README.md).

v1, per-block rows (generalizes the prefill lane's expert_ws stopwatch, which found turn 1's "small experts" were a
half-idle second wave). Every block writes one 16-slot row: [0] start, [1] end (%globaltimer ns), [2] SM id,
[3] tag (e.g. work-item id), [4..15] up to 12 phase marks. Same clock across SMs and kernels.
  CUDA (load_inline): prepend KTRACE_CUDA, add `unsigned long long* kt` to the kernel, compile with -DKTRACE only
  when tracing (otherwise every macro is empty):
      KT_BEGIN(kt, tag);  ...  KT_MARK(kt, 0);  ...  KT_MARK_IF(kt, 1, warp == 4);  ...  KT_END(kt);
  KT_END has a __syncthreads (every thread must reach it); warp-specialized kernels whose copy warps exit early call
  KT_END_ROLE(kt, leader_cond) once per role instead (barrier-free atomicMax: the row ends when the last role ends).
  Triton: kt_begin(kt, tag, KT) ... kt_mark(kt, 0, KT) ... kt_end(kt, KT)   (KT: tl.constexpr)
  Host: tr = KTrace(); fn(..., kt=tr.buf); print(tr.summary("gemm1", n_blocks, phases=[...]))

v2, per-warp / per-role tracks (same KTRACE_CUDA string, same -DKTRACE switch). One fixed-size stream per
(CTA, traced warp): a header (SM, CTA, warp, role), {clock64, globaltimer} pairs at open and close, then 16-byte
events {time, id:12 | kind:4 | aux:16 | payload:32} written by the warp's leader lane with one predicated store
(no atomics, no branch, no shared memory; events past `cap` are dropped and counted).
      kt_ctx c = KT_OPEN(kt, slot, role);           // slot < warps; pass nullptr for warps you don't trace
      // or KT_OPEN_FAST(kt, slot, role, warps, cap): constants instead of 3 header loads (cold-L2 DRAM trip)
      KT_WAIT(c, ID_FULL, stage, mbar_wait(...));   // a wait, attributed (one store, after the wait returns)
      KT_RANGE(c, ID_EPI, tile, epilogue(...));     // a range; or t0 = KT_T(c) ... KT_SPAN(c, id, payload, t0)
      KT_INSTANT(c, id, payload);  KT_RANGE_BEGIN/END, KT_WAIT_BEGIN/END (two-record forms);  KT_SYNC(c);
      KT_CLOSE(c);
  Boundary events by default. Inside hot loops use KT_LOOP_WAIT / KT_LOOP_RANGE / KT_LOOP_INSTANT / KT_LOOP_WAIT_SUM /
  KT_LOOP_SYNC: compiled in only with -DKTRACE_LOOP (env KTRACE=loop) because a loop hook costs 5-10% even when it never
  fires (codegen) - loop traces show structure, not timing. kt_cflags() / kt_suffix() give the flags and a build-name
  suffix for the current mode.
  Triton: kt2_open(kt, slot, role, KT) / kt2_event(kt, slot, k, id, kind, payload, KT) / kt2_close(kt, slot, n, KT).
  Host: r = KTraceV2(n_ctas, warps=3, cap=256, ids={0: "load"}, roles={0: "producer"}); fn(..., kt=r.buf)
        print(r.summary()); r.stats() (dict); r.perfetto_events(pid, origin_ns, offset_us)
  Time: boundary builds stamp %globaltimer (32 ns ticks, consistent across SMs within ~32 ns: safe cross-SM, no
  calibration). Loop builds (KTRACE=loop) stamp %clock64 (cycle resolution) and map it to ns per SM, piecewise
  through every open/close/KT_SYNC pair: SM clock64 rates differ by up to 0.4% between SMs at idle and the SM clock
  falls 1.98 -> 1.6-1.8 GHz inside heavy GEMMs, so cross-SM placement is only as good as the calibration points
  (held-out error 8-35 ns with KT_SYNC every few us; ~0.3 us with open/close only under DVFS; printed per region).
  Cost: ~16-20 ns per instant, ~29 ns per span per traced warp (lab/ktrace_bench.py); in-loop hooks 5-10% (codegen).
  Cheapest whole-role record (kernels with many short CTAs or many template copies): `unsigned t0 = KT_STAMP();` where
  the role starts, `if (traced_warp) KT_ROLE_SPAN(kt, slot, role, warps, cap, t0, id, payload);` where it ends, at
  kernel level (not inside per-shape templates), behind a warp-uniform branch. Measured on MoE's expert_wgs (round 3,
  paired cold graph replays, A/A floor +-0.2%): no records +0.1-0.7%, recording +1.2-1.5%; the same events inside
  the five per-width templates cost +1.4-2.3% with no records (executed instructions in every warp, +40% icache misses).

Launch instances: kt_region(name, ...) / kt_region_v1 hand out one buffer per launch within a call (instances
name#0, name#1, ... in launch order); kt_call_begin() starts a new call (lab/ktimeline.py calls it). Call kt_region
right before each launch; the first call must be eager (buffers are allocated then, never during graph capture).

Whole-call use: kt_region(name, n_ctas, ...) / kt_region_v1(name, n_blocks) return named buffers (None unless
KTRACE=1) kept in KTRACE_REGISTRY; lab/ktimeline.py captures the call as a CUDA graph like the judge, replays it
cold, and merges every region with every kernel's CUPTI launch envelope into one Perfetto timeline.
"""
import json
import os

import torch

SLOTS = 16
MARKS = SLOTS - 4

KTRACE_CUDA = r"""
#ifdef KTRACE
__device__ __forceinline__ unsigned long long kt_now() {
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ unsigned kt_smid() { unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); return s; }
__device__ __forceinline__ unsigned long long* kt_row(unsigned long long* kt) {
  return kt + 16ull * (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)); }
#define KT_T0_ (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0)
#define KT_BEGIN(kt, tag) do { if ((kt) && KT_T0_) { unsigned long long* _r = kt_row(kt); \
  _r[0] = kt_now(); _r[2] = kt_smid(); _r[3] = (unsigned long long)(tag); } } while (0)
#define KT_MARK_IF(kt, k, cond) do { if ((kt) && (cond)) { kt_row(kt)[4 + (k)] = kt_now(); } } while (0)
#define KT_MARK(kt, k) KT_MARK_IF(kt, k, KT_T0_)
// KT_END: only if EVERY thread of the block reaches it (it has a __syncthreads). Warp-specialized kernels whose
// producer/copy warps exit early use KT_END_ROLE instead: barrier-free, each role's leader (cond true on one lane)
// folds its finish time into the row with atomicMax, so the row ends when the last role ends.
#define KT_END(kt) do { __syncthreads(); if ((kt) && KT_T0_) { kt_row(kt)[1] = kt_now(); } } while (0)
#define KT_END_ROLE(kt, cond) do { if ((kt) && (cond)) { atomicMax(kt_row(kt) + 1, kt_now()); } } while (0)
#else
#define KT_END_ROLE(kt, cond) do {} while (0)
#define KT_BEGIN(kt, tag) do {} while (0)
#define KT_MARK_IF(kt, k, cond) do {} while (0)
#define KT_MARK(kt, k) do {} while (0)
#define KT_END(kt) do {} while (0)
#endif
"""
# v2: per-warp tracks. A region buffer (KTraceV2.buf) is [8-word header: magic, warps per CTA, cap, n_ctas, ...]
# then one fixed stream per (CTA, slot), each (4 + cap) 16-byte records:
#   rec 0 header {magic<<48 | timer<<40 | role<<32 | smid,  warp<<32 | cta}
#   rec 1 open  {clock64, globaltimer}     rec 2 close {clock64, globaltimer}     rec 3 {n events, cap}
#   rec 4.. events {time, id | kind<<12 | aux<<16 | payload<<32}   kind 0 instant 1 begin 2 end 3 wait-begin
#            4 wait-end 5 sync (payload = globaltimer low 32 bits) 6 range span 7 wait span (time = start,
#            aux = duration in timer units / 4, saturating at 0xFFFF: written once, after the span ends)
# time is %clock64 (sub-ns local resolution; the analyzer maps it to ns with a per-SM fit against the open/close
# globaltimer pairs) or %globaltimer when compiled with -DKTRACE_GLOBALTIMER. No atomics: each stream is owned by
# the one leader lane that opened it; events past cap are dropped and counted (rec 3 says how many).
KTRACE_CUDA_V2 = r"""
#ifdef KTRACE
// cur/end are byte addresses (integers, so a null context can advance harmlessly): an event is one compare, one
// 16-byte store and one add; the event count is recovered at close from how far cur moved (past end = dropped).
// Context = stream base address + event count (+ cap, a compile-time constant with KT_OPEN_FAST, so it folds away):
// 3 live registers across the traced code. A null context has cap 0, so every event's predicate is false.
struct kt_ctx { unsigned long long base; unsigned n, cap; };
__device__ __forceinline__ unsigned kt_laneid() { unsigned l; asm volatile("mov.u32 %0, %%laneid;" : "=r"(l)); return l; }
#ifdef KTRACE_TIMER_NOCLOBBER  // experiment: timer reads that don't order memory ops (cheaper, less pinned)
__device__ __forceinline__ unsigned long long kt_clk() {
  unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }
__device__ __forceinline__ unsigned long long kt_gt() {
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#else
__device__ __forceinline__ unsigned long long kt_clk() {
  unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) :: "memory"); return t; }
__device__ __forceinline__ unsigned long long kt_gt() {
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
#endif
// Timer reads WITHOUT a memory clobber (KT_STAMP): still volatile (never deleted or merged), but the compiler may move
// loads and stores across them. A clobbering read is a compiler barrier: placed where a kernel dispatches into its
// work, it blocked load hoisting and cost +0.5-0.9% on MoE's expert_wgs with no records (round 3).
__device__ __forceinline__ unsigned long long kt_clk_nc() {
  unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }
__device__ __forceinline__ unsigned long long kt_gt_nc() {
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void kt_st2(unsigned long long* p, unsigned long long a, unsigned long long b) {
  asm volatile("st.global.v2.u64 [%0], {%1, %2};" :: "l"(p), "l"(a), "l"(b) : "memory");  // .cs/.L1::no_allocate: same cost
}
__device__ __forceinline__ void kt_st2a(unsigned long long addr, unsigned long long a, unsigned long long b) {
  kt_st2(reinterpret_cast<unsigned long long*>(addr), a, b); }
// Predicated store (no branch, so the warp never diverges around an event): stores iff n < cap.
__device__ __forceinline__ void kt_st2p(unsigned long long addr, unsigned n, unsigned cap, unsigned long long a,
                                        unsigned long long b) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.lt.u32 p, %1, %2;\n\t@p st.global.v2.u64 [%0], {%3, %4};\n\t}"
               :: "l"(addr), "r"(n), "r"(cap), "l"(a), "l"(b) : "memory");
}
// Event timer: %globaltimer for boundary builds (32 ns ticks, consistent across SMs within ~32 ns: lab/msci R5; no
// calibration needed); %clock64 (cycle resolution, mapped to ns per SM through the calibration pairs) for in-loop
// builds (-DKTRACE_LOOP) or when forced with -DKTRACE_CLOCK64. -DKTRACE_GLOBALTIMER forces globaltimer.
#if defined(KTRACE_GLOBALTIMER) || (!defined(KTRACE_LOOP) && !defined(KTRACE_CLOCK64))
#define KT_TS() kt_gt()
#define KT_TS_NC() kt_gt_nc()
#define KT_TIMER_BIT 1ull
#else
#define KT_TS() kt_clk()
#define KT_TS_NC() kt_clk_nc()
#define KT_TIMER_BIT 0ull
#endif
// Open this warp's stream `slot` (< warps per CTA) with a role id; the lowest active lane becomes the leader and
// every other lane gets a null context (its KT_* calls are no-ops). Call before the warp diverges into roles.
// W, cap, nct < 0: read them from the region header (3 global loads: on a cold L2 that is a DRAM round trip, ~1 us
// before the warp's first real instruction). KT_OPEN_FAST passes them as constants instead (they must match
// kt_region's warps/cap; the decoder checks cap against the close record).
// late = 1 (KT_OPEN_AT): the stream opens now but its open time is t0, a KT_STAMP() taken where the role began; only
// the timer the build stamps is reconstructed (the other half of the open pair is written as 0 and not used to fit).
__device__ __forceinline__ kt_ctx kt2_open(unsigned long long* kt, unsigned slot, unsigned role, int W_ = -1, int cap_ = -1,
                                          long long nct_ = -1, int late = 0, unsigned t0 = 0u) {
  kt_ctx c; c.base = 0ull; c.n = 0u; c.cap = 0u;
  if (kt == nullptr) return c;
  if (kt_laneid() != (unsigned)(__ffs(__activemask()) - 1)) return c;
  unsigned W = W_ >= 0 ? (unsigned)W_ : (unsigned)kt[1], cap = cap_ >= 0 ? (unsigned)cap_ : (unsigned)kt[2];
  unsigned long long nct = nct_ >= 0 ? (unsigned long long)nct_ : (W_ >= 0 ? ~0ull : kt[3]);
  unsigned long long cta = blockIdx.x + (unsigned long long)gridDim.x * (blockIdx.y + (unsigned long long)gridDim.y * blockIdx.z);
  if (slot >= W || cta >= nct) return c;
  unsigned long long* p = kt + 8 + 2ull * (4ull + cap) * (cta * W + slot);
  c.base = reinterpret_cast<unsigned long long>(p); c.cap = cap;
  unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
  unsigned long long t = kt_clk(), g = kt_gt();
  if (late) {
    if (KT_TIMER_BIT) { g -= (unsigned)((unsigned)g - t0); t = 0ull; } else { t -= (unsigned)((unsigned)t - t0); g = 0ull; }
  }
  kt_st2(p, (0x4B54ull << 48) | ((unsigned long long)(late ? 1 : 0) << 41) | (KT_TIMER_BIT << 40)
         | ((unsigned long long)(role & 0xFF) << 32) | s, ((unsigned long long)(threadIdx.x >> 5) << 32) | (cta & 0xFFFFFFFFull));
  kt_st2(p + 2, t, g);
  return c;
}
__device__ __forceinline__ unsigned long long kt2_addr(const kt_ctx& c) { return c.base + 64ull + 16ull * c.n; }
__device__ __forceinline__ void kt2_ev(kt_ctx& c, unsigned id, unsigned kind, unsigned payload) {
  kt_st2p(kt2_addr(c), c.n, c.cap, KT_TS(), (unsigned long long)(id & 0xFFFu) | ((unsigned long long)(kind & 0xFu) << 12)
          | ((unsigned long long)payload << 32));
  c.n++;
}
// Span start for KT_SPAN / KT_WAIT_SPAN: the timer's low 32 bits (one register; spans are < 2 s). The record is one
// store after the span (start = end - duration), so nothing is stored in front of the barrier or wait being measured.
__device__ __forceinline__ unsigned kt2_t(const kt_ctx& c) { return (unsigned)KT_TS(); }
__device__ __forceinline__ void kt2_span(kt_ctx& c, unsigned id, unsigned kind, unsigned payload, unsigned t0) {
  const unsigned long long now = KT_TS();
  const unsigned dt = (unsigned)now - t0;
  // aux: bit 15 clear = duration / 4 timer units (< 131k cycles); set = duration / 1024 (to ~16 ms at 2 GHz)
  unsigned d = dt >> 2;
  if (d >= 0x8000u) { d = dt >> 10; d = 0x8000u | (d > 0x7FFFu ? 0x7FFFu : d); }
  kt_st2p(kt2_addr(c), c.n, c.cap, now - dt, (unsigned long long)(id & 0xFFFu) | ((unsigned long long)(kind & 0xFu) << 12)
          | ((unsigned long long)d << 16) | ((unsigned long long)payload << 32));
  c.n++;
}
// Extra {clock64, globaltimer-low} calibration point mid-stream (long kernels; tightens the clock fit).
__device__ __forceinline__ void kt2_sync(kt_ctx& c) {
  unsigned long long t = kt_clk(), g = kt_gt();
  kt_st2p(kt2_addr(c), c.n, c.cap, t, (5ull << 12) | ((g & 0xFFFFFFFFull) << 32));
  c.n++;
}
__device__ __forceinline__ void kt2_sum(kt_ctx& c, unsigned id, unsigned long long acc, unsigned long long cnt) {
  kt_st2p(kt2_addr(c), c.n, c.cap, acc, (unsigned long long)(id & 0xFFFu) | (8ull << 12) | ((cnt & 0xFFFFFFFFull) << 32));
  c.n++;
}
__device__ __forceinline__ void kt2_close(kt_ctx& c) {
  if (c.base) { unsigned long long t = kt_clk(), g = kt_gt();
    kt_st2a(c.base + 32ull, t, g); kt_st2a(c.base + 48ull, c.n, c.cap); }
}
// A whole stream in one call, at the end of a role: header, open (time t0 = an earlier KT_STAMP()), one span event
// [t0, now] (id, payload), close and count: one timer pair, five stores, nothing live but t0 before it.
__device__ __forceinline__ void kt2_role_span(unsigned long long* kt, unsigned slot, unsigned role, int W, int cap,
                                              unsigned t0, unsigned id, unsigned payload) {
  if (kt == nullptr || kt_laneid() != (unsigned)(__ffs(__activemask()) - 1)) return;
  const unsigned long long cta = blockIdx.x + (unsigned long long)gridDim.x * (blockIdx.y + (unsigned long long)gridDim.y * blockIdx.z);
  if (slot >= (unsigned)W) return;
  unsigned long long* p = kt + 8 + 2ull * (4ull + cap) * (cta * W + slot);
  unsigned s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
  const unsigned long long t = kt_clk(), g = kt_gt(), now = KT_TIMER_BIT ? g : t;
  const unsigned dt = (unsigned)now - t0;
  unsigned d = dt >> 2;
  if (d >= 0x8000u) { d = dt >> 10; d = 0x8000u | (d > 0x7FFFu ? 0x7FFFu : d); }
  kt_st2(p, (0x4B54ull << 48) | (1ull << 41) | (KT_TIMER_BIT << 40) | ((unsigned long long)(role & 0xFF) << 32) | s,
         ((unsigned long long)(threadIdx.x >> 5) << 32) | (cta & 0xFFFFFFFFull));
  kt_st2(p + 2, KT_TIMER_BIT ? 0ull : now - dt, KT_TIMER_BIT ? now - dt : 0ull);
  kt_st2(p + 4, t, g);
  kt_st2(p + 6, 1ull, (unsigned long long)cap);
  if (cap > 0) kt_st2(p + 8, now - dt, (unsigned long long)(id & 0xFFFu) | (6ull << 12) | ((unsigned long long)d << 16)
                                        | ((unsigned long long)payload << 32));
}
#define KT_OPEN(kt, slot, role) kt2_open((unsigned long long*)(kt), (slot), (role))
#define KT_OPEN_FAST(kt, slot, role, warps, cap) kt2_open((unsigned long long*)(kt), (slot), (role), (warps), (cap))
// Deferred open: a whole-role span that keeps ONE register live (no context) across the traced code, for kernels at
// their register limit or with many template copies: `unsigned t0 = KT_STAMP();` where the role starts, then where
// it ends `kt_ctx c = KT_OPEN_AT(kt, slot, role, warps, cap, t0); KT_SPAN(c, id, pl, t0); KT_CLOSE(c);`
#define KT_STAMP() ((unsigned)KT_TS_NC())
#define KT_OPEN_AT(kt, slot, role, warps, cap, t0) kt2_open((unsigned long long*)(kt), (slot), (role), (warps), (cap), -1, 1, (t0))
// Cheapest whole-role record (kernel-level hooks): `unsigned t0 = KT_STAMP();` ... role's code ...
// `if (traced_warp) KT_ROLE_SPAN(kt, slot, role, warps, cap, t0, id, payload);` - gate it with a WARP-UNIFORM condition
// (e.g. on the warp index and kt != nullptr) so untraced warps skip it in one branch: hooks that every warp of every
// CTA executes cost instructions even when they record nothing (round 3: +1.2% on MoE's expert_wgs).
#define KT_ROLE_SPAN(kt, slot, role, warps, cap, t0, id, pl) \
  kt2_role_span((unsigned long long*)(kt), (slot), (role), (warps), (cap), (t0), (id), (unsigned)(pl))
#define KT_CLOSE(c) kt2_close(c)
#define KT_INSTANT(c, id, pl) kt2_ev((c), (id), 0u, (unsigned)(pl))
#define KT_RANGE_BEGIN(c, id, pl) kt2_ev((c), (id), 1u, (unsigned)(pl))
#define KT_RANGE_END(c, id, pl) kt2_ev((c), (id), 2u, (unsigned)(pl))
#define KT_WAIT_BEGIN(c, id, pl) kt2_ev((c), (id), 3u, (unsigned)(pl))
#define KT_WAIT_END(c, id, pl) kt2_ev((c), (id), 4u, (unsigned)(pl))
#define KT_T(c) kt2_t(c)
#define KT_SPAN(c, id, pl, t0) kt2_span((c), (id), 6u, (unsigned)(pl), (t0))
#define KT_WAIT_SPAN(c, id, pl, t0) kt2_span((c), (id), 7u, (unsigned)(pl), (t0))
#define KT_RANGE(c, id, pl, stmt) do { unsigned _kt0 = KT_T(c); stmt; KT_SPAN(c, id, pl, _kt0); } while (0)
#define KT_WAIT(c, id, pl, stmt) do { unsigned _kt0 = KT_T(c); stmt; KT_WAIT_SPAN(c, id, pl, _kt0); } while (0)
#define KT_SYNC(c) kt2_sync(c)
// Cheapest wait attribution: accumulate a role's wait cycles in a register (no store per wait) and emit one record
// at the end. `unsigned long long w = 0, nw = 0;` ... KT_WAIT_SUM(w, nw, mbar_wait(...)); ... KT_EMIT_SUM(c, id, w, nw);
#define KT_WAIT_SUM(acc, cnt, stmt) do { unsigned long long _kt0 = kt_clk(); stmt; (acc) += kt_clk() - _kt0; (cnt)++; } while (0)
#define KT_EMIT_SUM(c, id, acc, cnt) kt2_sum((c), (id), (acc), (cnt))
#else
struct kt_ctx {};
#define KT_OPEN(kt, slot, role) (kt_ctx{})
#define KT_OPEN_FAST(kt, slot, role, warps, cap) (kt_ctx{})
#define KT_STAMP() 0u
#define KT_OPEN_AT(kt, slot, role, warps, cap, t0) (kt_ctx{})
#define KT_ROLE_SPAN(kt, slot, role, warps, cap, t0, id, pl) do {} while (0)
#define KT_CLOSE(c) do {} while (0)
#define KT_INSTANT(c, id, pl) do {} while (0)
#define KT_RANGE_BEGIN(c, id, pl) do {} while (0)
#define KT_RANGE_END(c, id, pl) do {} while (0)
#define KT_WAIT_BEGIN(c, id, pl) do {} while (0)
#define KT_WAIT_END(c, id, pl) do {} while (0)
#define KT_T(c) 0u
#define KT_SPAN(c, id, pl, t0) do {} while (0)
#define KT_WAIT_SPAN(c, id, pl, t0) do {} while (0)
#define KT_RANGE(c, id, pl, stmt) do { stmt; } while (0)
#define KT_WAIT(c, id, pl, stmt) do { stmt; } while (0)
#define KT_SYNC(c) do {} while (0)
#define KT_WAIT_SUM(acc, cnt, stmt) do { stmt; } while (0)
#define KT_EMIT_SUM(c, id, acc, cnt) do {} while (0)
#endif
// In-loop events are a separate opt-in build (-DKTRACE_LOOP, env KTRACE=loop): measured on a tuned wgmma kernel, a
// mainloop hook costs +9-10% even when it never fires (codegen), so loop traces show STRUCTURE (which wait, which
// stage, how often), not timing. Use KT_LOOP_* inside hot loops; they compile to the bare statement otherwise.
#if defined(KTRACE) && defined(KTRACE_LOOP)
#define KT_LOOP_WAIT(c, id, pl, stmt) KT_WAIT(c, id, pl, stmt)
#define KT_LOOP_RANGE(c, id, pl, stmt) KT_RANGE(c, id, pl, stmt)
#define KT_LOOP_INSTANT(c, id, pl) KT_INSTANT(c, id, pl)
#define KT_LOOP_WAIT_SUM(acc, cnt, stmt) KT_WAIT_SUM(acc, cnt, stmt)
#define KT_LOOP_SYNC(c) KT_SYNC(c)
#else
#define KT_LOOP_WAIT(c, id, pl, stmt) do { stmt; } while (0)
#define KT_LOOP_RANGE(c, id, pl, stmt) do { stmt; } while (0)
#define KT_LOOP_INSTANT(c, id, pl) do {} while (0)
#define KT_LOOP_WAIT_SUM(acc, cnt, stmt) do { stmt; } while (0)
#define KT_LOOP_SYNC(c) do {} while (0)
#endif
"""
KTRACE_CUDA_V1 = KTRACE_CUDA
KTRACE_CUDA = KTRACE_CUDA_V1 + KTRACE_CUDA_V2  # existing users get the v2 macros for free; both compile out by default


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _kt_now(dummy):
        return tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,r", [dummy], dtype=tl.int64,
                                         is_pure=False, pack=1)

    @triton.jit
    def _kt_smid(dummy):
        return tl.inline_asm_elementwise("mov.u32 $0, %smid;", "=r,r", [dummy], dtype=tl.int32, is_pure=False, pack=1)

    @triton.jit
    def _kt_rowptr(kt):
        pid = tl.program_id(0) + tl.num_programs(0) * (tl.program_id(1) + tl.num_programs(1) * tl.program_id(2))
        return kt + pid.to(tl.int64) * 16

    @triton.jit
    def kt_begin(kt, tag, KT: tl.constexpr):
        if KT:
            r = _kt_rowptr(kt)
            tl.store(r + 0, _kt_now(0))
            tl.store(r + 2, _kt_smid(0).to(tl.int64))
            tl.store(r + 3, tl.cast(tag, tl.int64))

    @triton.jit
    def kt_mark(kt, k, KT: tl.constexpr):
        if KT:
            tl.store(_kt_rowptr(kt) + 4 + k, _kt_now(0))

    @triton.jit
    def kt_end(kt, KT: tl.constexpr):
        if KT:
            tl.debug_barrier()
            tl.store(_kt_rowptr(kt) + 1, _kt_now(0))
    # ---- v2 (per-program streams; Triton has no warp-role API, so slot is usually 0) ----
    @triton.jit
    def _kt_clk(dummy):
        return tl.inline_asm_elementwise("mov.u64 $0, %clock64;", "=l,r", [dummy], dtype=tl.int64,
                                         is_pure=False, pack=1)

    @triton.jit
    def _kt2_stream(kt, slot):
        pid = tl.program_id(0) + tl.num_programs(0) * (tl.program_id(1) + tl.num_programs(1) * tl.program_id(2))
        w = tl.load(kt + 1)
        cap = tl.load(kt + 2)
        return kt + 8 + 2 * (4 + cap) * (pid.to(tl.int64) * w + slot), cap, pid

    @triton.jit
    def kt2_open(kt, slot, role, KT: tl.constexpr):
        if KT:
            p, cap, pid = _kt2_stream(kt, slot)
            t = _kt_clk(0)
            g = _kt_now(0)
            tl.store(p, (0x4B54 << 48) | (tl.cast(role, tl.int64) << 32) | _kt_smid(0).to(tl.int64))
            tl.store(p + 1, pid.to(tl.int64))
            tl.store(p + 2, t)
            tl.store(p + 3, g)

    @triton.jit
    def kt2_event(kt, slot, k, eid, kind, payload, KT: tl.constexpr):
        """Write event number k (a fixed slot you choose, e.g. 2*iteration + j); kinds as in the CUDA ABI."""
        if KT:
            p, cap, pid = _kt2_stream(kt, slot)
            if k < cap:
                t = _kt_clk(0)
                tl.store(p + 2 * (4 + k), t)
                tl.store(p + 2 * (4 + k) + 1, tl.cast(eid, tl.int64) | (tl.cast(kind, tl.int64) << 12)
                         | (tl.cast(payload, tl.int64) << 32))

    @triton.jit
    def kt2_now(KT: tl.constexpr):
        """clock64 for a later kt2_span (0 when tracing is off)."""
        if KT:
            return _kt_clk(0)
        else:
            return tl.full((), 0, tl.int64)

    @triton.jit
    def kt2_span(kt, slot, k, eid, payload, t0, KT: tl.constexpr):
        """Event k = a range span [t0, now] (kind 6), one record written after the span."""
        if KT:
            p, cap, pid = _kt2_stream(kt, slot)
            if k < cap:
                d = (_kt_clk(0) - t0) >> 2
                d = tl.minimum(d, 0xFFFF)
                tl.store(p + 2 * (4 + k), t0)
                tl.store(p + 2 * (4 + k) + 1, tl.cast(eid, tl.int64) | (6 << 12) | (d << 16)
                         | (tl.cast(payload, tl.int64) << 32))

    @triton.jit
    def kt2_close(kt, slot, n, KT: tl.constexpr):
        if KT:
            p, cap, pid = _kt2_stream(kt, slot)
            t = _kt_clk(0)
            g = _kt_now(0)
            tl.store(p + 4, t)
            tl.store(p + 5, g)
            tl.store(p + 6, tl.cast(n, tl.int64))
            tl.store(p + 7, cap)

except Exception:  # noqa: BLE001 — Triton optional for CUDA-only users
    pass


class _KTBanks:
    """Per-launch buffers (instances) shared by KTrace and KTraceV2. `buf` is the buffer of the latest claim();
    instances() gives one view per launch seen in a call."""
    MAX_INSTANCES = 64  # past this without kt_call_begin(), claims wrap around (and `wrapped` is set)

    def _init_banks(self, new):
        self._new, self._banks, self._next, self.used, self.wrapped = new, [new()], 0, 0, False
        self.buf, self.instance = self._banks[0], 0

    def claim(self):
        k = self._next
        if k >= self.MAX_INSTANCES:
            k, self.wrapped = k % self.MAX_INSTANCES, True
        while k >= len(self._banks):
            if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(f"ktrace region {getattr(self, 'name', '?')}: launch #{k} first seen during CUDA-graph "
                                   "capture; run the call once eagerly first (after kt_call_begin())")
            self._banks.append(self._new())
        self._next += 1
        self.used = max(self.used, min(self._next, self.MAX_INSTANCES))
        self.buf, self.instance = self._banks[k], k
        return self.buf

    def instances(self):
        """One shallow copy per launch instance used, each with its own `buf` (and `instance` index)."""
        import copy
        out = []
        for k in range(max(1, self.used)):
            v = copy.copy(self)
            v.buf, v.instance = self._banks[k], k
            out.append(v)
        return out

    def reset_all(self):
        for b in self._banks:
            self._zero(b)


class KTrace(_KTBanks):
    def __init__(self, max_blocks=1 << 16, device="cuda"):
        _KTBanks._init_banks(self, lambda: torch.zeros(max_blocks * SLOTS, dtype=torch.int64, device=device))
        self.max_blocks = max_blocks

    def view(self, n_blocks, offset=0):
        """Rows for n_blocks blocks starting at block `offset` (use offsets when several kernels share the buffer)."""
        return self.buf[offset * SLOTS:(offset + n_blocks) * SLOTS].view(n_blocks, SLOTS).cpu()

    def clear(self):
        self.reset_all()

    @staticmethod
    def _zero(b):
        b.zero_()

    def summary(self, name, n_blocks, phases=(), offset=0, t_origin=None, n_sms=132):
        a = self.view(n_blocks, offset)
        a = a[a[:, 0] > 0]
        if not len(a):
            return f"{name}: no trace rows (compiled without KTRACE / KT=False?)"
        s, e, sm = a[:, 0], a[:, 1], a[:, 2]
        t0 = int(s.min()) if t_origin is None else t_origin
        span = (int(e.max()) - int(s.min())) / 1e3
        # Several blocks can be resident on one SM: merge each SM's intervals before measuring busy/idle.
        per_sm = {}
        for i in range(len(a)):
            per_sm.setdefault(int(sm[i]), []).append((int(s[i]), int(e[i])))
        busy, idle_gaps, last, conc = 0.0, [], {}, []
        for k, iv in per_sm.items():
            iv.sort()
            cur_s, cur_e = iv[0]
            for bs, be in iv[1:]:
                if bs > cur_e:
                    busy += cur_e - cur_s
                    idle_gaps.append((bs - cur_e) / 1e3)
                    cur_s, cur_e = bs, be
                else:
                    cur_e = max(cur_e, be)
            busy += cur_e - cur_s
            last[k] = cur_e
            # peak concurrency on this SM
            pts = sorted([(x, 1) for x, _ in iv] + [(y, -1) for _, y in iv])
            c = m = 0
            for _, d in pts:
                c += d
                m = max(m, c)
            conc.append(m)
        busy /= 1e3
        fin = sorted((v - int(s.min())) / 1e3 for v in last.values())
        q = lambda p: fin[min(len(fin) - 1, int(p * (len(fin) - 1)))]
        out = [f"{name}: start +{(int(s.min()) - t0) / 1e3:.1f} us  span {span:.1f} us  blocks {len(a)} on {len(last)} SMs"
               f"  SM busy {100 * busy / (n_sms * span):.0f}%  SM finish p0/p50/p90/p100 {q(0):.1f}/{q(.5):.1f}/{q(.9):.1f}/{q(1):.1f} us"
               f"  blocks resident per SM (peak) median {sorted(conc)[len(conc) // 2]}"]
        dur = (e - s).float() / 1e3
        out.append(f"   block duration mean {dur.mean():.2f} min {dur.min():.2f} max {dur.max():.2f} us")
        prev = s
        for k, label in enumerate(phases):
            m = a[:, 4 + k]
            ok = m > 0
            if ok.any():
                d = (m[ok] - prev[ok]).float() / 1e3
                out.append(f"   phase '{label}': mean {d.mean():.2f} us (max {d.max():.2f}) after previous mark")
                prev = torch.where(ok, m, prev)
        if len(phases):
            ok = (prev > 0) & (e > 0)
            out.append(f"   tail after last mark: mean {((e[ok] - prev[ok]).float() / 1e3).mean():.2f} us")
        if idle_gaps:
            g = sorted(idle_gaps)
            out.append(f"   SM idle gaps (no block resident): n {len(g)} median {g[len(g) // 2]:.2f} max {g[-1]:.2f} us"
                       f"  (≈ {len(a) / max(1, len(last)):.2f} blocks per SM over the kernel)")
        else:
            out.append(f"   no idle gaps on any SM (≈ {len(a) / max(1, len(last)):.2f} blocks per SM over the kernel)")
        return "\n".join(out)

    def perfetto(self, kernels, phases=None):
        """Chrome/Perfetto trace: one process per kernel, one track per (SM, co-resident lane), one slice per block,
        sub-slices per phase. kernels: [(name, n_blocks[, offset])]; all share the earliest start as time zero."""
        t0 = None
        for name, n, *rest in kernels:
            a = self.view(n, rest[0] if rest else 0)
            a = a[a[:, 0] > 0]
            if len(a) and (t0 is None or int(a[:, 0].min()) < t0):
                t0 = int(a[:, 0].min())
        ev = []
        for pid, (name, n, *rest) in enumerate(kernels):
            ev += kt_v1_perfetto_events(self, name, n, pid + 1, t0 or 0, 0.0, (phases or {}).get(name, []),
                                        rest[0] if rest else 0)
        return {"traceEvents": ev, "displayTimeUnit": "us"}

    def emit_perfetto(self, filename, kernels, phases=None):
        """Print the trace between markers; lab/h200.py saves it to lab/traces/<filename> on the Mac."""
        print(f"@@FILE {filename}")
        print(json.dumps(self.perfetto(kernels, phases)))
        print("@@ENDFILE")


# ----------------------------------------------------------------------------------------------------------------
# v2 host side: regions, decode + clock calibration, stats, Perfetto events, and a registry for whole-call timelines.
# ----------------------------------------------------------------------------------------------------------------

KT2_MAGIC = 0x4B54
KT2_HDR = 8
KT_KINDS = {0: "instant", 1: "begin", 2: "end", 3: "wait-begin", 4: "wait-end", 5: "sync", 6: "range span", 7: "wait span",
            8: "wait sum"}
KT_DEFAULT_GHZ = 1.98  # only used when a region has too few calibration points to fit the clock itself

KTRACE_REGISTRY = {}  # name -> KTrace / KTraceV2 created through kt_region / kt_region_v1 (whole-call tools read this)


def kt_enabled():
    """Tracing is opt-in: KTRACE=1 (boundary events) or KTRACE=loop (also in-loop events: structure, not timing).
    Kernels compile with kt_cflags() and must put the mode in their build name (e.g. name + kt_suffix())."""
    return os.environ.get("KTRACE", "0") not in ("", "0")


def kt_loop():
    return os.environ.get("KTRACE", "0") == "loop"


def kt_cflags():
    """nvcc flags for the current mode: [] / ["-DKTRACE"] / ["-DKTRACE", "-DKTRACE_LOOP"]."""
    return (["-DKTRACE"] + (["-DKTRACE_LOOP"] if kt_loop() else [])) if kt_enabled() else []


def kt_suffix():
    return ("_ktl" if kt_loop() else "_kt") if kt_enabled() else ""


def kt_region(name, n_ctas, warps=4, cap=64, ids=None, roles=None, device="cuda"):
    """A named v2 buffer for ONE launch; None when tracing is off. Call it once per launch, right before the launch,
    and pass `r.buf` (or a null pointer when None) to the kernel: a kernel launched k times in one call gets k
    separate buffers (instances 0..k-1, in launch order), so later launches never overwrite earlier ones.
    kt_call_begin() marks the start of a call (lab/ktimeline.py does it); buffers are allocated on first use, which
    must be an eager call before CUDA-graph capture. ids/roles name event ids and role ids for reports."""
    if not kt_enabled():
        return None
    r = KTRACE_REGISTRY.get(name)
    if r is None or not isinstance(r, KTraceV2) or r.n_ctas < n_ctas or r.warps != warps or r.cap != cap:
        r = KTRACE_REGISTRY[name] = KTraceV2(n_ctas, warps, cap, device=device, name=name, ids=ids, roles=roles)
    r.claim()
    return r


def kt_region_v1(name, n_blocks, phases=(), device="cuda"):
    """A named v1 (per-block row) buffer for one launch (instances as in kt_region); None when tracing is off."""
    if not kt_enabled():
        return None
    r = KTRACE_REGISTRY.get(name)
    if r is None or not isinstance(r, KTrace) or r.max_blocks < n_blocks:
        r = KTRACE_REGISTRY[name] = KTrace(max_blocks=n_blocks, device=device)
        r.name, r.phases = name, list(phases)
    r.claim()
    return r


def kt_call_begin():
    """Start of one call of the traced code: the next kt_region(name) is instance 0 of `name` again."""
    for r in KTRACE_REGISTRY.values():
        r._next = 0


def _kt_np():
    import numpy as np
    return np


class _KTClock:
    """clock64 -> globaltimer ns per SM, piecewise linear through every calibration point.

    Why not one line per SM: under load the SM clock moves (our H200 boosts to 1.98 GHz idle but ran 1.71-1.75 GHz
    inside the prefill MoE GEMMs), and a straight-line fit then misplaces events by up to ~1 us. Points closer than
    `merge` cycles are averaged (beats globaltimer's 32 ns ticks); between points we interpolate; outside them we
    extend with the SM's own end-segment rate (or the chip median rate when an SM has one point)."""

    def __init__(self, points, default_ghz=KT_DEFAULT_GHZ, merge=2000):
        np = _kt_np()
        self.np, self.maps, rates, lin_res, loo = np, {}, [], [], []
        for sm, pts in points.items():
            pts = sorted(pts)
            cs, gs, cur = [], [], [pts[0]]
            for p in pts[1:] + [None]:
                if p is not None and p[0] - cur[0][0] < merge:
                    cur.append(p)
                    continue
                cs.append(sum(x[0] for x in cur) / len(cur))
                gs.append(sum(x[1] for x in cur) / len(cur))
                cur = [p]
            c, g = np.array(cs, dtype=np.float64), np.array(gs, dtype=np.float64)
            self.maps[sm] = [c, g, None, None]
            if len(c) >= 2 and c[-1] - c[0] >= 20000:
                rates.append((g[-1] - g[0]) / (c[-1] - c[0]))
                A = np.vstack([c - c.mean(), np.ones_like(c)]).T
                coef = np.linalg.lstsq(A, g, rcond=None)[0]
                lin_res.extend((g - A @ coef).tolist())
                for k in range(1, len(c) - 1):  # leave-one-out: predict point k from its neighbours
                    f = (c[k] - c[k - 1]) / (c[k + 1] - c[k - 1])
                    loo.append(g[k] - (g[k - 1] + f * (g[k + 1] - g[k - 1])))
        self.med = float(np.median(rates)) if rates else 1.0 / default_ghz
        seg = []
        for sm, m in self.maps.items():
            c, g = m[0], m[1]
            if len(c) >= 2:
                m[2] = (g[1] - g[0]) / max(c[1] - c[0], 1.0)
                m[3] = (g[-1] - g[-2]) / max(c[-1] - c[-2], 1.0)
                seg.extend(((g[1:] - g[:-1]) / np.maximum(c[1:] - c[:-1], 1.0)).tolist())
            else:
                m[2] = m[3] = self.med
        r = np.array(loo) if loo else None
        lr = np.array(lin_res) if lin_res else np.zeros(1)
        gh = sorted(1.0 / v for v in rates)
        sg = sorted(1.0 / v for v in seg if v > 0)
        self.info = dict(ghz=1.0 / self.med, fitted=bool(rates), sms=len(points), sms_fitted=len(rates),
                         validated=r is not None and len(r) >= 3,
                         sms_unvalidated=sum(1 for m in self.maps.values() if len(m[0]) < 3),
                         points=sum(len(v) for v in points.values()),
                         ghz_min=gh[0] if gh else None, ghz_max=gh[-1] if gh else None,
                         seg_ghz_p05=sg[len(sg) // 20] if sg else None, seg_ghz_p95=sg[-1 - len(sg) // 20] if sg else None,
                         linear_rms_ns=float(np.sqrt((lr ** 2).mean())),
                         loo_rms_ns=float(np.sqrt((r ** 2).mean())) if r is not None else None,
                         loo_p99_ns=float(np.percentile(np.abs(r), 99)) if r is not None else None,
                         rms_ns=float(np.sqrt((r ** 2).mean())) if r is not None else float(np.sqrt((lr ** 2).mean())),
                         max_ns=float(np.abs(r).max()) if r is not None else float(np.abs(lr).max()))

    def __call__(self, sm, cyc):
        np = self.np
        c, g, s0, s1 = self.maps[sm]
        x = np.asarray(cyc, dtype=np.float64)
        y = np.interp(x, c, g)
        y = np.where(x < c[0], g[0] + (x - c[0]) * s0, y)
        y = np.where(x > c[-1], g[-1] + (x - c[-1]) * s1, y)
        return y if y.ndim else float(y)


def _kt_fit_clock(points, default_ghz=KT_DEFAULT_GHZ):
    """-> (clock(sm, cycles) -> ns after the region's base, info dict). See _KTClock."""
    k = _KTClock(points, default_ghz)
    return k, k.info


class KTraceV2(_KTBanks):
    """Per-warp (or per-role) event streams: begin/end ranges, waits, instants, each with a 32-bit payload.

    CUDA: `kt_ctx c = KT_OPEN(kt, slot, role);` in each traced warp (slot < warps), then KT_RANGE_BEGIN/END,
    KT_WAIT_BEGIN/END (or KT_WAIT(c, id, payload, stmt)), KT_INSTANT, optional KT_SYNC, and KT_CLOSE(c).
    Triton: kt2_open / kt2_event(kt, slot, k, id, kind, payload) / kt2_close with KT: tl.constexpr.
    """

    def __init__(self, n_ctas, warps=4, cap=64, device="cuda", name="kernel", ids=None, roles=None):
        self.n_ctas, self.warps, self.cap, self.name = n_ctas, warps, cap, name
        self.ids, self.roles = dict(ids or {}), dict(roles or {})
        self.rec = 4 + cap

        def new():
            b = torch.zeros(KT2_HDR + 2 * self.rec * n_ctas * warps, dtype=torch.int64, device=device)
            b[:4] = torch.tensor([KT2_MAGIC, warps, cap, n_ctas], dtype=torch.int64)
            return b
        self._init_banks(new)

    def reset(self):
        self.reset_all()

    @staticmethod
    def _zero(b):
        b[KT2_HDR:].zero_()

    def id_name(self, i):
        return self.ids.get(i, f"ev{i}")

    def role_name(self, r):
        return self.roles.get(r, f"role{r}")

    def decode(self, default_ghz=KT_DEFAULT_GHZ):
        """-> dict(base_ns, clock, streams=[dict(sm, cta, warp, slot, role, t_open, t_close, n, dropped,
        ranges=[(id, t0, t1, payload)], waits=[...], instants=[(id, t, payload)])]); times in ns after base_ns."""
        np = _kt_np()
        a = self.buf.cpu().numpy()
        st = a[KT2_HDR:].reshape(-1, self.rec, 2)
        h = st[:, 0, 0]
        valid = np.nonzero((h >> 48) == KT2_MAGIC)[0]
        out = dict(name=self.name, streams=[], base_ns=0, clock=None)
        if not len(valid):
            return out
        g_all = np.concatenate([st[valid, 1, 1], st[valid, 2, 1]])  # late opens (KT_OPEN_AT) carry no globaltimer
        g_all = g_all[g_all > 0]
        if not len(g_all):
            return out
        base = int(g_all.min())
        out["base_ns"] = base
        timer_global = bool(((h[valid] >> 40) & 1).any())
        points = {}
        raw = []
        for i in valid.tolist():
            s = st[i]
            sm = int(s[0, 0] & 0xFFFFFFFF)
            late = bool((s[0, 0] >> 41) & 1)
            c_open, g_o = int(s[1, 0]), int(s[1, 1])
            pts = points.setdefault(sm, [])
            c_ref = c_open
            closed = s[2, 0] != 0
            if not late:
                pts.append((c_open, g_o - base))
            elif closed:
                g_o = int(s[2, 1])  # reference for KT_SYNC's low 32 bits
            if closed:
                pts.append((int(s[2, 0]), int(s[2, 1]) - base))
            ev = s[4:4 + min(int(s[3, 0]), self.cap)] if s[2, 0] != 0 else s[4:]  # closed: trust the published count
            ev = ev[ev[:, 0] != 0]
            for t, w in ev.tolist():
                if (w >> 12) & 0xF == 5:  # sync: clock64 + globaltimer low 32 bits
                    lo = (w >> 32) & 0xFFFFFFFF
                    g = (g_o & ~0xFFFFFFFF) | lo
                    if not late and g < g_o:
                        g += 1 << 32
                    elif late and g > g_o:
                        g -= 1 << 32
                    pts.append((t, g - base))
            raw.append((i, sm, s, ev, closed, c_ref))
        if timer_global:
            info = dict(ghz=None, fitted=False, points=0, rms_ns=0.0, max_ns=0.0, sms=len(points), timer="globaltimer")
            # integer subtraction first: a ~1.7e18 ns float64 only resolves 256 ns
            conv = lambda sm, t: (np.asarray(t, dtype=np.int64) - base).astype(np.float64)
        else:
            conv, info = _kt_fit_clock(points, default_ghz)
            info["timer"] = "clock64"
        out["clock"] = info
        for i, sm, s, ev, closed, _ in raw:
            role = int((s[0, 0] >> 32) & 0xFF)
            d = dict(sm=sm, cta=int(s[0, 1] & 0xFFFFFFFF), warp=int(s[0, 1] >> 32), slot=i % self.warps, role=role,
                     t_open=float(conv(sm, int(s[1, 1 if timer_global else 0]))),
                     t_close=float(conv(sm, int(s[2, 1 if timer_global else 0]))) if closed else None,
                     n=int(s[3, 0]) if closed else len(ev), ranges=[], waits=[], instants=[], unmatched=0)
            d["dropped"] = max(0, d["n"] - self.cap)
            if closed and int(s[3, 1]) != self.cap:
                raise ValueError(f"{self.name}: kernel used cap {int(s[3, 1])} but the region has cap {self.cap} "
                                 f"(KT_OPEN_FAST constants must match kt_region)")
            stacks = {}
            last_t = d["t_open"]
            w = ev[:, 1]
            kinds, eids = ((w >> 12) & 0xF).tolist(), (w & 0xFFF).tolist()
            pls, aux = ((w >> 32) & 0xFFFFFFFF).tolist(), ((w >> 16) & 0xFFFF)
            dur_units = np.where(aux & 0x8000, (aux & 0x7FFF) * 1024, aux * 4)  # see kt2_span's aux encoding
            tn_all = np.atleast_1d(conv(sm, ev[:, 0])).tolist()
            t1_all = np.atleast_1d(conv(sm, ev[:, 0] + dur_units)).tolist()
            d["saturated"] = int((aux == 0xFFFF).sum())
            d["wait_sums"] = []
            raw_c = ev[:, 0].tolist()
            if closed and not timer_global and s[2, 0] > s[1, 0]:
                rate = (float(conv(sm, int(s[2, 0]))) - float(conv(sm, int(s[1, 0])))) / float(s[2, 0] - s[1, 0])
            else:
                rate = 1.0 if timer_global else 1.0 / default_ghz
            for kind, eid, pl, tn, t1, rc in zip(kinds, eids, pls, tn_all, t1_all, raw_c):
                if kind == 8:  # KT_EMIT_SUM: total wait cycles (time slot) over pl waits
                    d["wait_sums"].append((eid, rc * rate, pl))
                    continue
                if kind in (6, 7):
                    last_t = max(last_t, t1)
                    (d["ranges"] if kind == 6 else d["waits"]).append((eid, tn, t1, pl))
                    continue
                last_t = max(last_t, tn)
                if kind == 0:
                    d["instants"].append((eid, tn, pl))
                elif kind in (1, 3):
                    stacks.setdefault((kind, eid), []).append((tn, pl))
                elif kind in (2, 4):
                    stk = stacks.get((kind - 1, eid))
                    if stk:
                        t0, pl0 = stk.pop()
                        (d["ranges"] if kind == 2 else d["waits"]).append((eid, t0, tn, pl0))
                    else:
                        d["unmatched"] += 1
            end = d["t_close"] if d["t_close"] is not None else last_t
            for (kind, eid), stk in stacks.items():  # still open at close: cut at close, count as unmatched
                for t0, pl0 in stk:
                    (d["ranges"] if kind == 1 else d["waits"]).append((eid, t0, end, pl0))
                    d["unmatched"] += 1
            if d["t_close"] is None:
                d["t_close"] = last_t
            out["streams"].append(d)
        out["streams"].sort(key=lambda d: (d["sm"], d["cta"], d["slot"]))
        return out

    def stats(self, dec=None):
        """Machine-readable summary (what ktimeline/ktrace_diff consume)."""
        dec = dec or self.decode()
        ss = dec["streams"]
        if not ss:
            return dict(name=self.name, kind="v2", streams=0)
        t0 = min(d["t_open"] for d in ss)
        t1 = max(d["t_close"] for d in ss)
        roles = {}
        for d in ss:
            R = roles.setdefault(self.role_name(d["role"]), dict(streams=0, life=0.0, ranges={}, waits={}, instants={},
                                                                 first_open=[], last_close=[]))
            life = d["t_close"] - d["t_open"]
            R["streams"] += 1
            R["life"] += life
            R["first_open"].append(d["t_open"] - t0)
            R["last_close"].append(d["t_close"] - t0)
            for key, lst in (("ranges", d["ranges"]), ("waits", d["waits"])):
                for eid, a, b, _ in lst:
                    e = R[key].setdefault(self.id_name(eid), [0, 0.0, 0.0])
                    e[0] += 1
                    e[1] += b - a
                    e[2] = max(e[2], b - a)
            for eid, tot, cnt in d.get("wait_sums", []):  # summed waits: count and total only (no max)
                if not cnt:
                    continue
                e = R["waits"].setdefault(self.id_name(eid) + " (sum)", [0, 0.0, 0.0])
                e[0] += cnt
                e[1] += tot
            for eid, t, _ in d["instants"]:
                e = R["instants"].setdefault(self.id_name(eid), [0, 0.0])
                e[0] += 1
                e[1] += t - d["t_open"]
        out_roles = {}
        for rn, R in roles.items():
            n, life = R["streams"], max(R["life"], 1e-9)
            fo, lc = sorted(R["first_open"]), sorted(R["last_close"])
            out_roles[rn] = dict(
                streams=n, life_mean_us=life / n / 1e3, open_p50_us=fo[n // 2] / 1e3, close_p50_us=lc[n // 2] / 1e3,
                close_max_us=lc[-1] / 1e3,
                ranges={k: dict(n=v[0], mean_us=v[1] / v[0] / 1e3, max_us=v[2] / 1e3, share=v[1] / life)
                        for k, v in R["ranges"].items()},
                waits={k: dict(n=v[0], mean_us=v[1] / max(v[0], 1) / 1e3, max_us=v[2] / 1e3, share=v[1] / life)
                       for k, v in R["waits"].items()},
                wait_share=sum(v[1] for v in R["waits"].values()) / life,
                instants={k: dict(n=v[0], after_open_us=v[1] / v[0] / 1e3) for k, v in R["instants"].items()})
        return dict(name=self.name, kind="v2", streams=len(ss), ctas=len({d["cta"] for d in ss}),
                    sms=len({d["sm"] for d in ss}), span_us=(t1 - t0) / 1e3, clock=dec["clock"],
                    dropped=sum(d["dropped"] for d in ss), unmatched=sum(d["unmatched"] for d in ss),
                    saturated=sum(d.get("saturated", 0) for d in ss), roles=out_roles)

    def summary(self, dec=None):
        st = self.stats(dec)
        if not st["streams"]:
            return f"{self.name}: no v2 streams (compiled without -DKTRACE, or the kernel never called KT_OPEN)"
        c = st["clock"]
        clk = (f"clock64 at {c['ghz_min']:.3f}-{c['ghz_max']:.3f} GHz (SM means; segments p5-p95 {c['seg_ghz_p05'] or 0:.3f}-"
               f"{c['seg_ghz_p95'] or 0:.3f}), mapped through {c['points']} calibration pts: "
               + (f"held-out error rms {c['loo_rms_ns']:.0f} ns (p99 {c['loo_p99_ns']:.0f}); one straight line per SM would be "
                  f"off by rms {c['linear_rms_ns']:.0f} ns" if c.get("validated") else
                  "placement UNVALIDATED (no interior calibration points: a clock change between open and close moves "
                  "events by up to half the stream's life x the change; add KT_LOOP_SYNC)")
               + (f"; {c['sms_unvalidated']} of {c['sms']} SMs have <3 points" if c.get("sms_unvalidated") else "")
               if c["timer"] == "clock64" and c["fitted"] else
               f"clock64 UNFITTED (assumed {c['ghz']:.2f} GHz; add KT_SYNC or longer streams)" if c["timer"] == "clock64"
               else "globaltimer")
        out = [f"{self.name}: {st['streams']} streams on {st['ctas']} CTAs / {st['sms']} SMs  span {st['span_us']:.2f} us"
               f"  [{clk}]" + (f"  DROPPED {st['dropped']} events (raise cap)" if st["dropped"] else "")
               + (f"  unmatched begin/end {st['unmatched']}" if st["unmatched"] else "")
               + (f"  SATURATED {st['saturated']} spans (longer than the 15-bit x 1024 encoding: ~16 ms of cycles)"
                  if st.get("saturated") else "")]
        for rn, R in st["roles"].items():
            out.append(f"  role {rn}: {R['streams']} streams, life mean {R['life_mean_us']:.2f} us, open p50 +"
                       f"{R['open_p50_us']:.2f}, close p50/max +{R['close_p50_us']:.2f}/{R['close_max_us']:.2f} us,"
                       f" waiting {100 * R['wait_share']:.0f}% of life")
            for k, v in sorted(R["ranges"].items(), key=lambda kv: -kv[1]["share"]):
                out.append(f"     range {k:<18} n {v['n']:6d}  mean {v['mean_us']:8.3f} us  max {v['max_us']:8.3f}"
                           f"  {100 * v['share']:5.1f}% of life")
            for k, v in sorted(R["waits"].items(), key=lambda kv: -kv[1]["share"]):
                out.append(f"     wait  {k:<18} n {v['n']:6d}  mean {v['mean_us']:8.3f} us  max {v['max_us']:8.3f}"
                           f"  {100 * v['share']:5.1f}% of life")
            for k, v in R["instants"].items():
                out.append(f"     mark  {k:<18} n {v['n']:6d}  mean +{v['after_open_us']:.3f} us after open")
        return "\n".join(out)

    def perfetto_events(self, pid, origin_ns=None, offset_us=0.0, dec=None, max_streams=None):
        """Chrome-JSON events on integer pid; one track per stream named 'SM.. cta.. w.. role'. Times are
        (globaltimer ns - origin_ns)/1e3 + offset_us, so several regions/kernels share one timeline."""
        dec = dec or self.decode()
        base = dec["base_ns"]
        org = base if origin_ns is None else origin_ns
        us = lambda t: (base - org + t) / 1e3 + offset_us
        ev = [dict(name="process_name", ph="M", pid=pid, args=dict(name=self.name))]
        for k, d in enumerate(dec["streams"][:max_streams]):
            tid = k + 1
            ev.append(dict(name="thread_name", ph="M", pid=pid, tid=tid,
                           args=dict(name=f"SM{d['sm']:03d} cta{d['cta']} w{d['warp']} {self.role_name(d['role'])}")))
            ev.append(dict(name="thread_sort_index", ph="M", pid=pid, tid=tid, args=dict(sort_index=tid)))
            ev.append(dict(name=self.role_name(d["role"]), ph="X", pid=pid, tid=tid, ts=us(d["t_open"]),
                           dur=max(0.001, (d["t_close"] - d["t_open"]) / 1e3), args=dict(cta=d["cta"], sm=d["sm"])))
            for eid, a, b, pl in sorted(d["ranges"], key=lambda r: (r[1], -r[2])):
                ev.append(dict(name=self.id_name(eid), ph="X", pid=pid, tid=tid, ts=us(a), dur=max(0.001, (b - a) / 1e3),
                               args=dict(payload=pl)))
            for eid, a, b, pl in d["waits"]:
                ev.append(dict(name="wait " + self.id_name(eid), ph="X", pid=pid, tid=tid, ts=us(a),
                               dur=max(0.001, (b - a) / 1e3), cname="terrible", args=dict(payload=pl)))
            for eid, t, pl in d["instants"]:
                ev.append(dict(name=self.id_name(eid), ph="i", s="t", pid=pid, tid=tid, ts=us(t), args=dict(payload=pl)))
        return ev

    def span_ns(self, dec=None):
        """(first open, last close) in absolute globaltimer ns, for aligning with kernel envelopes."""
        dec = dec or self.decode()
        ss = dec["streams"]
        if not ss:
            return None
        b = dec["base_ns"]  # integer ns: a float at ~1.7e18 ns only resolves 256 ns
        return b + int(round(min(d["t_open"] for d in ss))), b + int(round(max(d["t_close"] for d in ss)))


def kt_v1_stats(tr, n_blocks, phases=(), offset=0, n_sms=132):
    """Machine-readable twin of KTrace.summary (span, busy, finish spread, waves, phases, idle gaps)."""
    a = tr.view(n_blocks, offset)
    a = a[a[:, 0] > 0]
    if not len(a):
        return dict(kind="v1", blocks=0)
    s, e, sm = a[:, 0].tolist(), a[:, 1].tolist(), a[:, 2].tolist()
    e = [max(x, y) for x, y in zip(s, e)]
    t0, t1 = min(s), max(e)
    span = max(1, t1 - t0)
    per_sm = {}
    for i in range(len(s)):
        per_sm.setdefault(sm[i], []).append((s[i], e[i]))
    busy, last, conc, cnt = 0, {}, [], {}
    for k, iv in per_sm.items():
        iv.sort()
        cnt[k] = len(iv)
        cs, ce = iv[0]
        for bs, be in iv[1:]:
            if bs > ce:
                busy += ce - cs
                cs, ce = bs, be
            else:
                ce = max(ce, be)
        busy += ce - cs
        last[k] = ce
        pts = sorted([(x, 1) for x, _ in iv] + [(y, -1) for _, y in iv])
        c = m = 0
        for _, d in pts:
            c += d
            m = max(m, c)
        conc.append(m)
    fin = sorted((v - t0) / 1e3 for v in last.values())
    q = lambda p: fin[min(len(fin) - 1, int(p * (len(fin) - 1)))]
    per = sorted(cnt.values())
    resident = sorted(conc)[len(conc) // 2]
    dur = [(y - x) / 1e3 for x, y in zip(s, e)]
    ph = []
    prev = list(s)
    marks = a[:, 4:].tolist()
    for k, label in enumerate(phases):
        ds = [(marks[i][k] - prev[i]) / 1e3 for i in range(len(s)) if marks[i][k] > 0]
        for i in range(len(s)):
            if marks[i][k] > 0:
                prev[i] = marks[i][k]
        if ds:
            ph.append(dict(name=label, mean_us=sum(ds) / len(ds), max_us=max(ds)))
    tail = [(e[i] - prev[i]) / 1e3 for i in range(len(s))] if phases else []
    return dict(kind="v1", blocks=len(s), sms=len(last), n_sms=n_sms, span_us=span / 1e3, t0_ns=t0, t1_ns=t1,
                busy=busy / (n_sms * span), finish_p0=q(0), finish_p50=q(.5), finish_p90=q(.9), finish_p100=q(1),
                resident=resident, blocks_per_sm_min=per[0], blocks_per_sm_max=per[-1],
                waves=len(s) / max(1, n_sms * resident), dur_mean_us=sum(dur) / len(dur), dur_max_us=max(dur),
                dur_min_us=min(dur), phases=ph, tail_mean_us=sum(tail) / len(tail) if tail else None)


def kt_v1_perfetto_events(tr, name, n_blocks, pid, origin_ns, offset_us=0.0, phases=(), offset=0):
    """v1 rows as integer-pid Chrome events on a shared timeline (one track per SM)."""
    a = tr.view(n_blocks, offset)
    us = lambda t: (t - origin_ns) / 1e3 + offset_us
    ev = [dict(name="process_name", ph="M", pid=pid, args=dict(name=name))]
    rows = sorted((r for r in a.tolist() if r[0] > 0), key=lambda r: (r[2], r[0]))
    lanes, seen = {}, set()  # blocks co-resident on one SM get separate lanes so slices nest properly
    for row in rows:
        ts, te, sm, tag = row[0], max(row[1], row[0]), row[2], row[3]
        ends = lanes.setdefault(sm, [])
        lane = next((i for i, x in enumerate(ends) if x <= ts), None)
        if lane is None:
            lane = len(ends)
            ends.append(te)
        ends[lane] = te
        tid = sm * 16 + lane + 1
        if tid not in seen:
            seen.add(tid)
            ev.append(dict(name="thread_name", ph="M", pid=pid, tid=tid, args=dict(name=f"SM{sm:03d}.{lane}")))
            ev.append(dict(name="thread_sort_index", ph="M", pid=pid, tid=tid, args=dict(sort_index=tid)))
        ev.append(dict(name=f"{name}#{tag}", ph="X", pid=pid, tid=tid, ts=us(ts), dur=max(0.001, (te - ts) / 1e3)))
        prev = ts
        for k in range(MARKS):
            m = row[4 + k]
            if m > 0:
                ev.append(dict(name=phases[k] if k < len(phases) else f"mark{k}", ph="X", pid=pid, tid=tid,
                               ts=us(prev), dur=max(0.001, (m - prev) / 1e3)))
                prev = m
    return ev


def _selfcheck():
    """Trace a Triton and a CUDA kernel; print summaries and emit a Perfetto file."""
    import triton
    import triton.language as tl
    from torch.utils.cpp_extension import load_inline

    @triton.jit
    def _work(x, y, n, kt, KT: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        kt_begin(kt, pid, KT)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        v = tl.load(x + offs, mask=offs < n)
        kt_mark(kt, 0, KT)
        tl.store(y + offs, v * 2, mask=offs < n)
        kt_end(kt, KT)

    n = 1 << 26
    x = torch.randn(n, device="cuda"); y = torch.empty_like(x)
    tr = KTrace()
    grid = triton.cdiv(n, 4096)
    _work[(grid,)](x, y, n, tr.buf, KT=True, BLOCK=4096)
    torch.cuda.synchronize()
    assert torch.allclose(y, 2 * x)
    print(tr.summary("triton_scale", grid, phases=["load done"]))

    src = KTRACE_CUDA + r"""
__global__ void k(const float* x, float* y, long n, unsigned long long* kt) {
  KT_BEGIN(kt, blockIdx.x);
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  float v = 0; for (long j = i; j < n; j += (long)gridDim.x * blockDim.x) v += x[j];
  KT_MARK(kt, 0);
  y[i] = v;
  KT_END(kt);
}
void run(torch::Tensor x, torch::Tensor y, torch::Tensor kt, int blocks) {
  k<<<blocks, 256>>>(x.data_ptr<float>(), y.data_ptr<float>(), x.numel(), (unsigned long long*)kt.data_ptr<long>());
}
"""
    mod = load_inline("ktrace_selfcheck", cpp_sources="void run(torch::Tensor, torch::Tensor, torch::Tensor, int);",
                      cuda_sources=src, functions=["run"], extra_cuda_cflags=["-DKTRACE", "-O3"], verbose=False)
    tr2 = KTrace()
    blocks = 132 * 4
    y2 = torch.empty(blocks * 256, device="cuda")
    mod.run(x, y2, tr2.buf, blocks)
    torch.cuda.synchronize()
    print(tr2.summary("cuda_reduce", blocks, phases=["loop done"]))
    tr.emit_perfetto("ktrace_selfcheck_triton.json", [("triton_scale", grid)], {"triton_scale": ["load done"]})
    print("ktrace self-check ok")


_KT_SELFTEST_CUDA = r"""
// Granularity: one thread per CTA reads a timer back to back and stores every reading.
__global__ void kt_gran(unsigned long long* g, unsigned long long* c, int n) {
  if (threadIdx.x) return;
  unsigned long long* gg = g + (long)blockIdx.x * n; unsigned long long* cc = c + (long)blockIdx.x * n;
  for (int i = 0; i < n; i++) {
    unsigned long long a, b;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(a) :: "memory");
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(b) :: "memory");
    gg[i] = a; cc[i] = b;
  }
}
// A toy warp-specialized pipeline: warp 0 'producer' loads a chunk to smem per iteration, warps 1..3 'consumer'
// do math on it; both sides wait on a __syncthreads (the wait is attributed with KT_WAIT); KT_SYNC every
// `sync_every` iterations gives extra clock/globaltimer pairs for validating the clock fit.
#ifdef KT_PIPE_BEGIN_END  // the two-record form (a store in front of the barrier) for comparison
#define PIPE_WAIT(c, id, pl, stmt) do { KT_WAIT_BEGIN(c, id, pl); stmt; KT_WAIT_END(c, id, pl); } while (0)
#define PIPE_B(c, id, pl) KT_RANGE_BEGIN(c, id, pl)
#define PIPE_E(c, id, pl, t0) KT_RANGE_END(c, id, pl)
#else
#define PIPE_WAIT(c, id, pl, stmt) KT_WAIT(c, id, pl, stmt)
#define PIPE_B(c, id, pl) do {} while (0)
#define PIPE_E(c, id, pl, t0) KT_SPAN(c, id, pl, t0)
#endif
__global__ void kt_pipe(const float* x, float* y, int iters, int spin, int sync_every, unsigned long long* kt) {
  __shared__ float buf[256];
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  kt_ctx c = KT_OPEN(kt, warp, warp == 0 ? 0 : 1);
  float acc = 0.f;
  for (int it = 0; it < iters; it++) {
    if (warp == 0) {
      unsigned t0 = KT_T(c); PIPE_B(c, 0, it);
      for (int j = lane; j < 256; j += 32) buf[j] = x[((long)blockIdx.x * iters + it) * 256 + j];
      PIPE_E(c, 0, it, t0);
    }
    PIPE_WAIT(c, 1, it, __syncthreads());
    if (warp > 0) {
      unsigned t0 = KT_T(c); PIPE_B(c, 2, it);
      float v = buf[threadIdx.x - 32];
      for (int s = 0; s < spin; s++) v = v * 0.999f + 0.001f;
      acc += v;
      PIPE_E(c, 2, it, t0);
    }
    if (sync_every && it % sync_every == 0) KT_SYNC(c);
    PIPE_WAIT(c, 3, it, __syncthreads());
  }
  KT_INSTANT(c, 4, 0);
  y[(long)blockIdx.x * blockDim.x + threadIdx.x] = acc;
  KT_CLOSE(c);
}
// Cost per event: one warp leader records n back-to-back instants.
__global__ void kt_cost(int n, unsigned long long* kt, float* y) {
  kt_ctx c = KT_OPEN(kt, threadIdx.x >> 5, 0);
  float v = threadIdx.x;
  for (int i = 0; i < n; i++) { KT_INSTANT(c, 0, i); v = v * 1.0001f + 1.f; }
  KT_CLOSE(c);
  y[blockIdx.x * blockDim.x + threadIdx.x] = v;
}
void kt_st_gran(torch::Tensor g, torch::Tensor c, int blocks, int n) {
  kt_gran<<<blocks, 32>>>((unsigned long long*)g.data_ptr<long>(), (unsigned long long*)c.data_ptr<long>(), n); }
void kt_st_pipe(torch::Tensor x, torch::Tensor y, int blocks, int iters, int spin, int sync_every, torch::Tensor kt) {
  kt_pipe<<<blocks, 128>>>(x.data_ptr<float>(), y.data_ptr<float>(), iters, spin, sync_every,
                           kt.numel() ? (unsigned long long*)kt.data_ptr<long>() : nullptr); }
void kt_st_cost(int blocks, int n, torch::Tensor kt, torch::Tensor y) {
  kt_cost<<<blocks, 128>>>(n, kt.numel() ? (unsigned long long*)kt.data_ptr<long>() : nullptr, y.data_ptr<float>()); }
"""


def _selfcheck_v2(flags=(), tag=""):
    """v2 on the GPU: timer granularity, clock64 fit validated on held-out sync points, a role pipeline with waits,
    instrumentation cost per event, perturbation (instrumented vs compiled-out, alternating), Perfetto file."""
    import statistics
    from torch.utils.cpp_extension import load_inline
    decl = ("void kt_st_gran(torch::Tensor, torch::Tensor, int, int); void kt_st_pipe(torch::Tensor, torch::Tensor, int, int, int, int,"
            " torch::Tensor); void kt_st_cost(int, int, torch::Tensor, torch::Tensor);")
    on = load_inline("ktrace_v2_selftest_on" + tag, cpp_sources=decl, cuda_sources=KTRACE_CUDA + _KT_SELFTEST_CUDA,
                     functions=["kt_st_gran", "kt_st_pipe", "kt_st_cost"],
                     extra_cuda_cflags=["-DKTRACE", "-O3", *(flags or ["-DKTRACE_CLOCK64"])],
                     verbose=False)
    print(f"[v2] variant flags: {' '.join(flags) or '(defaults)'}")
    off = load_inline("ktrace_v2_selftest_off", cpp_sources=decl, cuda_sources=KTRACE_CUDA + _KT_SELFTEST_CUDA,
                      functions=["kt_st_gran", "kt_st_pipe", "kt_st_cost"], extra_cuda_cflags=["-O3"], verbose=False)
    np = _kt_np()
    # 1. granularity
    n, B = 4096, 132
    g = torch.zeros(B * n, dtype=torch.int64, device="cuda"); c = torch.zeros_like(g)
    on.kt_st_gran(g, c, B, n); torch.cuda.synchronize()
    G, C = g.view(B, n).cpu().numpy(), c.view(B, n).cpu().numpy()
    dg, dc = np.diff(G, axis=1), np.diff(C, axis=1)
    steps = dg[dg > 0]
    u, cnt = np.unique(steps, return_counts=True)
    top = sorted(zip(cnt.tolist(), u.tolist()), reverse=True)[:4]
    print(f"[v2] globaltimer: back-to-back reads advance {100 * (dg > 0).mean():.1f}% of the time; nonzero steps "
          f"(ns: count) {', '.join(f'{v}: {k}' for k, v in top)}; min {steps.min()} ns")
    ghz = (C[:, -1] - C[:, 0]) / np.maximum(1, G[:, -1] - G[:, 0])
    print(f"[v2] clock64: back-to-back read cost median {np.median(dc):.0f} cycles; rate over {(G[0, -1] - G[0, 0]) / 1e3:.1f}"
          f" us = {np.median(ghz):.4f} GHz (min {ghz.min():.4f} max {ghz.max():.4f} across SMs)")
    # 2. pipeline + clock fit validated on held-out syncs
    blocks, iters, spin = 132 * 2, 64, 200
    x = torch.randn(blocks * iters * 256, device="cuda"); y = torch.empty(blocks * 128, device="cuda")
    r = KTraceV2(blocks, warps=4, cap=16 + iters * 7, name="kt_pipe", ids={0: "load", 1: "bar1", 2: "math", 3: "bar2",
                                                                      4: "done"}, roles={0: "producer", 1: "consumer"})
    on.kt_st_pipe(x, y, blocks, iters, spin, 8, r.buf); torch.cuda.synchronize()
    dec = r.decode()
    print(r.summary(dec))
    a = r.buf.cpu().numpy()[KT2_HDR:].reshape(-1, r.rec, 2)
    base = dec["base_ns"]
    pts, held = {}, []
    for s in a:
        if (s[0, 0] >> 48) != KT2_MAGIC:
            continue
        sm = int(s[0, 0] & 0xFFFFFFFF)
        pts.setdefault(sm, []).extend([(int(s[1, 0]), int(s[1, 1]) - base), (int(s[2, 0]), int(s[2, 1]) - base)])
        for t, w in s[4:].tolist():
            if t and (w >> 12) & 0xF == 5:
                gl = (int(s[1, 1]) & ~0xFFFFFFFF) | ((w >> 32) & 0xFFFFFFFF)
                held.append((sm, t, gl - base + (1 << 32 if gl < int(s[1, 1]) else 0)))
    clk, info = _kt_fit_clock(pts)
    err = np.array([gl - clk(sm, t) for sm, t, gl in held])
    print(f"[v2] clock fit on open/close only: {info['ghz']:.4f} GHz, fit rms {info['rms_ns']:.1f} ns; held-out "
          f"{len(err)} sync points: error mean {err.mean():+.1f} ns, rms {np.sqrt((err ** 2).mean()):.1f}, "
          f"p99 |err| {np.percentile(np.abs(err), 99):.1f} ns")
    # 3. cost per event + perturbation, alternating instrumented / compiled-out
    yc = torch.empty(132 * 128, device="cuda")
    rc = KTraceV2(132, warps=4, cap=1024, name="kt_cost")
    none = torch.empty(0, dtype=torch.int64, device="cuda")
    ev = lambda: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))

    def t(fn):
        s0, s1 = ev(); s0.record(); fn(); s1.record(); s1.synchronize(); return s0.elapsed_time(s1) * 1e3

    for f in (lambda: on.kt_st_cost(132, 1000, rc.buf, yc), lambda: off.kt_st_cost(132, 1000, none, yc)):
        f()
    ton, toff = [], []
    for k in range(20):
        pair = [(ton, lambda: on.kt_st_cost(132, 1000, rc.buf, yc)), (toff, lambda: off.kt_st_cost(132, 1000, none, yc))]
        for lst, f in (pair if k % 2 else pair[::-1]):
            lst.append(t(f))
    d = statistics.median(ton) - statistics.median(toff)
    print(f"[v2] cost: 1000 instants per warp leader: {statistics.median(ton):.2f} vs {statistics.median(toff):.2f} us "
          f"compiled out -> ~{d * 1e3 / 1000:.1f} ns per event (issue cost, 4 leaders per SM)")
    pon, poff = [], []
    for k in range(20):
        pair = [(pon, lambda: on.kt_st_pipe(x, y, blocks, iters, spin, 0, r.buf)), (poff, lambda: off.kt_st_pipe(x, y, blocks, iters, spin, 0, none))]
        for lst, f in (pair if k % 2 else pair[::-1]):
            lst.append(t(f))
    mo, mf = statistics.median(pon), statistics.median(poff)
    print(f"[v2] perturbation on kt_pipe ({iters} iters x 6 events per warp): instrumented {mo:.2f} us vs compiled out "
          f"{mf:.2f} us ({100 * (mo / mf - 1):+.1f}%), alternating 20+20")
    on.kt_st_pipe(x, y, blocks, iters, spin, 8, r.buf); torch.cuda.synchronize()
    if tag:
        return
    print("@@FILE ktrace_v2_selftest.json")
    print(json.dumps({"traceEvents": r.perfetto_events(1, max_streams=64), "displayTimeUnit": "us"}))
    print("@@ENDFILE")
    print("ktrace v2 self-check ok")


def _selfcheck_triton_v2():
    """Triton v2 helpers: one stream per program, a span per loop iteration via fixed slots."""
    import triton
    import triton.language as tl

    @triton.jit
    def _t2(x, y, n, kt, KT: tl.constexpr, BLOCK: tl.constexpr, ITERS: tl.constexpr):
        pid = tl.program_id(0)
        kt2_open(kt, 0, 0, KT)
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for i in range(ITERS):
            t0 = kt2_now(KT)
            offs = (pid * ITERS + i) * BLOCK + tl.arange(0, BLOCK)
            acc += tl.load(x + offs, mask=offs < n, other=0.0)
            kt2_span(kt, 0, i, 1, i, t0, KT)
        tl.store(y + pid * BLOCK + tl.arange(0, BLOCK), acc)
        kt2_close(kt, 0, ITERS, KT)

    P, B, IT = 264, 1024, 16
    x = torch.randn(P * IT * B, device="cuda"); y = torch.empty(P * B, device="cuda")
    r = KTraceV2(P, warps=1, cap=IT, name="triton_v2", ids={1: "load+add"}, roles={0: "program"})
    _t2[(P,)](x, y, x.numel(), r.buf, KT=True, BLOCK=B, ITERS=IT)
    torch.cuda.synchronize()
    st = r.stats()
    assert st["streams"] == P and st["roles"]["program"]["ranges"]["load+add"]["n"] == P * IT, st
    print(r.summary())
    print("ktrace triton v2 self-check ok")


def _selfcheck_decode():
    """CPU-only: synthetic streams with a drifting SM clock (1.98 -> 1.70 GHz) and 32 ns globaltimer ticks; decode
    must place spans within ~40 ns of the truth and recover payloads, roles and drops."""
    import math
    np = _kt_np()
    r = KTraceV2(64, warps=2, cap=40, device="cpu", name="synthetic", ids={1: "work"}, roles={0: "a", 1: "b"})
    a = r.buf.numpy()
    st = a[KT2_HDR:].reshape(-1, r.rec, 2)
    g0 = 1_700_000_000_000_000_000
    worst = 0.0
    truth = []
    for cta in range(64):
        sm = cta % 8
        ghz = lambda t: 1.98 - 0.28 * t / 200e3  # SM clock falls over 200 us
        cyc = lambda t: 1e12 * (sm + 1) + 1.98 * t - 0.28 * t * t / 400e3  # integral of ghz (cycles at time t ns)
        for slot in range(2):
            i = cta * 2 + slot
            t_open = 1000.0 * cta + 37 * slot
            st[i, 0] = [(KT2_MAGIC << 48) | (slot << 32) | sm, (slot << 32) | cta]
            q = lambda t: g0 + 32 * math.floor(t / 32)
            st[i, 1] = [int(cyc(t_open)), q(t_open)]
            n = 45 if cta == 3 else 30  # cta 3 overflows its 40-slot cap
            t = t_open + 50
            for k in range(min(n, r.cap)):
                d = 300.0 + 10 * k
                c0, c1 = int(cyc(t)), int(cyc(t + d))
                aux = min(0xFFFF, (c1 - c0) >> 2)
                st[i, 4 + k] = [c0, 1 | (6 << 12) | (aux << 16) | (k << 32)]
                truth.append((cta, slot, k, t, t + d))
                t += d + 100
            t_close = t
            st[i, 2] = [int(cyc(t_close)), q(t_close)]
            st[i, 3] = [n, r.cap]
    dec = r.decode()
    base = dec["base_ns"]
    by = {(d["cta"], d["slot"]): d for d in dec["streams"]}
    for cta, slot, k, t0, t1 in truth:
        e = by[(cta, slot)]["ranges"][k]
        assert e[3] == k
        off = g0 - base  # (int arithmetic first: a 1.7e18 ns float has 256 ns resolution)
        worst = max(worst, abs(e[1] - (off + t0)), abs(e[2] - (off + t1)))
    stt = r.stats(dec)
    print(f"[decode] {len(truth)} synthetic spans: worst placement error {worst:.0f} ns; dropped {stt['dropped']} "
          f"(expect 10); clock {dec['clock']['ghz_min']:.3f}-{dec['clock']['ghz_max']:.3f} GHz, held-out rms "
          f"{dec['clock']['loo_rms_ns']:.0f} ns, straight-line rms {dec['clock']['linear_rms_ns']:.0f} ns")
    assert stt["dropped"] == 10 and worst < 80, worst
    # late opens (KT_OPEN_AT, globaltimer build): the open time comes from the stamp, no clock pair is needed
    r2 = KTraceV2(2, warps=1, cap=4, device="cpu", name="late", ids={1: "role"})
    s2 = r2.buf.numpy()[KT2_HDR:].reshape(-1, r2.rec, 2)
    for cta, (t_open, t_close) in enumerate(((1000, 51000), (2000, 9000))):
        s2[cta, 0] = [(KT2_MAGIC << 48) | (1 << 41) | (1 << 40) | cta, cta]
        s2[cta, 1] = [0, g0 + t_open]
        s2[cta, 2] = [123456789, g0 + t_close + 64]
        s2[cta, 3] = [1, r2.cap]
        d = (t_close - t_open) >> 2
        s2[cta, 4] = [g0 + t_open, 1 | (6 << 12) | (d << 16) | (cta << 32)]
    d2 = r2.decode()
    assert [round(x["t_open"]) for x in d2["streams"]] == [0, 1000], d2["streams"]
    assert abs(d2["streams"][0]["ranges"][0][2] - 50000) < 1, d2["streams"][0]["ranges"]
    # launch instances: each kt_region-style claim gets its own buffer; kt_call_begin-style reset reuses them
    r3 = KTraceV2(1, warps=1, cap=1, device="cpu", name="inst")
    bufs = [r3.claim().data_ptr() for _ in range(3)]
    r3._next = 0
    assert len(set(bufs)) == 3 and r3.claim().data_ptr() == bufs[0] and len(r3.instances()) == 3
    # red-team checks (redteam-ktrace.md 6/7): a 200 us span is not clipped; a mid-stream clock step without interior
    # calibration points is flagged UNVALIDATED, and KT_SYNC points every 2 us bring the error back under 50 ns
    for ghz in (1.75, 1.98):
        r4 = KTraceV2(1, warps=1, cap=2, device="cpu", name="long", ids={1: "long"})
        s4 = r4.buf.numpy()[KT2_HDR:].reshape(-1, r4.rec, 2)
        c0, dt = 10 ** 9, int(200e3 * ghz)
        s4[0, 0] = [(KT2_MAGIC << 48), 0]
        s4[0, 1] = [c0, g0]
        s4[0, 2] = [c0 + dt + 100, g0 + int((dt + 100) / ghz)]
        s4[0, 3] = [1, r4.cap]
        d = dt >> 2
        if d >= 0x8000:
            d = 0x8000 | min(0x7FFF, dt >> 10)
        s4[0, 4] = [c0, 1 | (6 << 12) | (d << 16)]
        e4 = r4.decode()["streams"][0]["ranges"][0]
        assert abs((e4[2] - e4[1]) - 200e3) < 1000, (ghz, e4)
    for sync_every in (None, 2000.0):
        r5 = KTraceV2(1, warps=1, cap=200, device="cpu", name="step", ids={1: "x"})
        s5 = r5.buf.numpy()[KT2_HDR:].reshape(-1, r5.rec, 2)
        cyc = lambda t: int(1.98 * t) if t < 100e3 else int(1.98 * 100e3 + 1.70 * (t - 100e3))  # step at 100 us
        s5[0, 0] = [(KT2_MAGIC << 48), 0]
        s5[0, 1] = [cyc(0) + 10 ** 9, g0]
        s5[0, 2] = [cyc(200e3) + 10 ** 9, g0 + int(200e3)]
        k = 0
        s5[0, 4 + k] = [cyc(100e3) + 10 ** 9, 1 | (0 << 12)]
        k += 1
        if sync_every:
            t = sync_every
            while t < 200e3 and k < r5.cap:
                s5[0, 4 + k] = [cyc(t) + 10 ** 9, (5 << 12) | (((g0 + int(t)) & 0xFFFFFFFF) << 32)]
                k, t = k + 1, t + sync_every
        s5[0, 3] = [k, r5.cap]
        d5 = r5.decode()
        err = abs(d5["streams"][0]["instants"][0][1] - 100e3)
        if sync_every is None:
            assert not d5["clock"]["validated"] and err > 1000, (err, d5["clock"])
            assert "UNVALIDATED" in r5.summary(d5)
        else:
            assert d5["clock"]["validated"] and err < 50, (err, d5["clock"])
    print("ktrace decode self-check ok (incl. late opens, launch instances, 200 us spans, clock-step validation)")


if __name__ == "__main__":
    import sys
    if "v1" in sys.argv[1:] or not sys.argv[1:]:
        _selfcheck()
    if "decode" in sys.argv[1:] or not sys.argv[1:]:
        _selfcheck_decode()
    if "triton" in sys.argv[1:] or not sys.argv[1:]:
        _selfcheck_triton_v2()
    if "v2" in sys.argv[1:] or not sys.argv[1:]:
        _selfcheck_v2()
    if "variants" in sys.argv[1:]:  # store flavours and the two-record wait form, for overhead comparisons
        for k, fl in enumerate([("-DKT_PIPE_BEGIN_END", "-DKTRACE_CLOCK64"), ("-DKTRACE_GLOBALTIMER",)]):
            _selfcheck_v2(fl, f"_v{k}")
# ---- end lib/ktrace.py ----

_EB1_CUDA = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>
#ifndef MINB
#define MINB 4
#endif
#ifndef EB1_SWZ
#define EB1_SWZ 1
#endif
#ifndef EB1_BAL
#define EB1_BAL 0
#endif
#ifndef EB1_FENCE
#define EB1_FENCE 1   // 0 = __threadfence before/after the completion counter (2.1-2.3 us each on the last CTA)
#endif
#ifndef EB1_WARMC
#define EB1_WARMC 0   // lab: the first N GEMM2 CTAs run the combine once (no stores) to warm the I-cache. KILLED: +4 us at N=132, +14 at 528
#endif
#ifndef EB1_NORED
#define EB1_NORED 0  // lab timing probe (wrong output): 1 = skip the cross-warp K reduce in both GEMMs, 2 = GEMM2 only
#endif
#ifndef EB1_CH
#define EB1_CH 2     // independent accumulator chains per warp (k16 steps alternate): bs1 -2.2% (MOE-5 paired, 2 runs)
#endif
#ifndef EB1_DC
#define EB1_DC 0    // lab: 1 = distributed combine in GEMM2 (every CTA spins until all GEMM2 CTAs arrived, then combines one
                    // 8-element chunk; ctr[1] counts the combines, its last arriver resets). Requires all GEMM2 CTAs
                    // co-resident (grid = 4/SM = capacity); PDL dependents are released only after the spin.
#endif
#ifndef EB1_FG
#define EB1_FG 0    // lab: 1 = GEMM2 warps wait on per-(expert, 512-K slice) GEMM1 counters (ctr[2 + e*8 + s]) instead of the
                    // global PDL gate, so GEMM2 starts on finished experts during GEMM1's second round (requires ks2 = 8)
#endif
#ifndef EB1_BS
#define EB1_BS 0    // lab, KILLED (+11..+21% paired; +13% even spill-free at MINB 3, lab/moe15/bs_m3_ab_1101n.txt): GEMM1 warps take the first EB1_BS chunks of each item's K slice from shared memory, filled by ONE bulk
                    // copy per operand at item start (lane 0, mbarrier complete_tx); chunks EB1_BS.. keep the D-deep register
                    // pipeline, preloaded at item start too. Bet (lab/moe15/items_dry_1101j.txt): math-only 9.2 / loads-only 11.1
                    // / full 14-15.5 us at n2; starved warps (SM issue priority) stop requesting when their 2 register chunks land
#endif
#ifndef EB1_NOSCB
#define EB1_NOSCB 0  // lab what-if, wrong output (lane-1102)
#endif
#ifndef EB1_DRY
#define EB1_DRY 0   // lab: 1 = loads only (no decode/mma), 2 = math only (no weight loads)
#endif
#if EB1_DRY == 2
#define EB1_LDW(p) make_uint4(wk.x ^ (uint32_t)(size_t)(p), wk.y, wk.z, wk.w)
#define EB1_LDS(p) (wk.x ^ (uint32_t)(size_t)(p))
#else
#define EB1_LDW(p) (*(p))
#define EB1_LDS(p) (*(p))
#endif

__device__ __forceinline__ uint32_t eb1_bmul2(uint32_t a, uint32_t b) {
  uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ uint32_t eb1_scale(uint32_t w, int s) {
  uint32_t p; uint32_t sel = 0x4040u | (uint32_t)s | ((uint32_t)s << 8);
  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(p) : "r"(w), "r"(sel));
  return p * 16u + 0x6E006E00u;
}
__device__ __forceinline__ void eb1_mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#ifndef EB1_UQ
#define EB1_UQ 0    // moe21: 1 = distinct top-k ids (trusted producer): OR-reduce mask + direct slot weights
#endif
#ifndef EB1_V3
#define EB1_V3 0    // 1 = v3 fp4 bit layout (A13v3 / A2v3, _EB1_V3_POS): 4 shifts + 5 LOP3 per 8 weights instead of 5 + 6
#endif
// v3 decode (lib/expert_wgs.py frag EWG_V3): the four masked words, before the scale multiply
#ifndef EB1_V5
#define EB1_V5 0
#endif
__device__ __forceinline__ void eb1_v3(uint32_t q, uint32_t* m) {
  if (EB1_V5) {  // v5 layout (_V5_POS): 1 rotate + 1 shift + 1 IMAD + 5 LOP3 (register 3 = three carry-free copies)
    const uint32_t x6 = __funnelshift_l(q, q, 6);
    m[0] = q & 0x81C081C0u; m[1] = (q << 3) & 0x81C081C0u; m[2] = x6 & 0x81C081C0u; m[3] = ((x6 & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
    return;
  }
  const uint32_t t2 = q << 2, t6 = q << 6, r6 = q >> 6, r12 = __funnelshift_l(q, q, 12);
  m[0] = q & 0x81C081C0u; m[1] = (t2 & 0x80C080C0u) | (r6 & 0x01000100u); m[2] = t6 & 0x81C081C0u; m[3] = r12 & 0x81C081C0u;
}
__device__ __forceinline__ void eb1_frag2(uint32_t q, uint32_t sg, uint32_t sg8, uint32_t* a) {
  if (EB1_V3) {
    uint32_t m[4]; eb1_v3(q, m);
    a[0] = eb1_bmul2(m[0], sg); a[1] = eb1_bmul2(m[1], sg8); a[2] = eb1_bmul2(m[2], sg); a[3] = eb1_bmul2(m[3], sg8);
    return;
  }
  a[0] = eb1_bmul2(q & 0x81C081C0u, sg);
  a[1] = eb1_bmul2((q << 3) & 0x81C081C0u, sg8);
  a[2] = eb1_bmul2(((q << 6) & 0x01C001C0u) | ((q << 1) & 0x80008000u), sg);
  a[3] = eb1_bmul2(((q >> 3) & 0x01C001C0u) | ((q << 2) & 0x80008000u), sg8);
}
__device__ __forceinline__ void eb1_pf(const void* p) { asm volatile("prefetch.global.L2 [%0];" :: "l"(p)); }
// same values as eb1_frag2(q, eb1_scale(s0, s), eb1_scale(s8, s)), cheaper: one prmt + one imad build the pair
// (scale row g, scale row g+8) and HMUL2's .H0_H0 / .H1_H1 operand swizzle duplicates each half (13 vs 15 ops / 8 weights)
__device__ __forceinline__ __nv_bfloat162 eb1_u2b(uint32_t v) { return *reinterpret_cast<__nv_bfloat162*>(&v); }
__device__ __forceinline__ uint32_t eb1_b2u(__nv_bfloat162 v) { return *reinterpret_cast<uint32_t*>(&v); }
__device__ __forceinline__ void eb1_frag2s(uint32_t q, uint32_t s0, uint32_t s8, int s, uint32_t* a) {
  // bytes: s0[s], 0, s8[s], 0 (a zero byte = nibble 8|s: byte s's sign bit replicated, 0 for positive scales)
  uint32_t p; const uint32_t sel = (uint32_t)s | ((8u | s) << 4) | ((uint32_t)(s + 4) << 8) | ((8u | s) << 12);
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(p) : "r"(s0), "r"(s8), "r"(sel));
#if EB1_NOSCB  // lab what-if (WRONG output): no scale build (PRMT + LEA per 8 weights), the bound for pre-expanded bf16 scale pairs
  const __nv_bfloat162 pp = eb1_u2b((s & 1) ? s8 : s0);
#else
  const __nv_bfloat162 pp = eb1_u2b(p * 16u + 0x6E006E00u);
#endif
  const __nv_bfloat162 lo = __low2bfloat162(pp), hi = __high2bfloat162(pp);
  if (EB1_V3) {
    uint32_t m[4]; eb1_v3(q, m);
    a[0] = eb1_b2u(__hmul2(eb1_u2b(m[0]), lo)); a[1] = eb1_b2u(__hmul2(eb1_u2b(m[1]), hi));
    a[2] = eb1_b2u(__hmul2(eb1_u2b(m[2]), lo)); a[3] = eb1_b2u(__hmul2(eb1_u2b(m[3]), hi));
    return;
  }
  a[0] = eb1_b2u(__hmul2(eb1_u2b(q & 0x81C081C0u), lo));
  a[1] = eb1_b2u(__hmul2(eb1_u2b((q << 3) & 0x81C081C0u), hi));
  a[2] = eb1_b2u(__hmul2(eb1_u2b(((q << 6) & 0x01C001C0u) | ((q << 1) & 0x80008000u)), lo));
  a[3] = eb1_b2u(__hmul2(eb1_u2b(((q >> 3) & 0x01C001C0u) | ((q << 2) & 0x80008000u)), hi));
}
__device__ __forceinline__ float eb1_bf(float v) { return __bfloat162float(__float2bfloat16(v)); }


// Post-norm + weighted sum of <= 4 experts' rows, one round of independent L2 loads (y rows, sums of squares, norm
// weights) then math. noinline: every GEMM2 CTA runs it once with st = false when it starts (it then waits for GEMM1 anyway), so the last
// CTA finds this code in its SM's instruction cache (cold, it cost ~1.5 us of instruction fetch on the tail).
__device__ __noinline__ void eb1_combine(const __nv_bfloat16* out, const float* ss, const float* nw, __nv_bfloat16* fin,
                                         const int* ce, const float* cw, int nexp, int N, float eps, bool st) {
  const int t0 = threadIdx.x, t1 = threadIdx.x + blockDim.x;
  uint4 v0[4], v1[4];
  float sv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) if (i < nexp) {
    const uint4* yr = reinterpret_cast<const uint4*>(out + (size_t)ce[i] * N);
    v0[i] = __ldcg(yr + t0); v1[i] = __ldcg(yr + t1); sv[i] = __ldcg(ss + ce[i]);
  }
  const float4* nw4 = reinterpret_cast<const float4*>(nw);
  const float4 a0 = nw4[2 * t0], a1 = nw4[2 * t0 + 1], b0 = nw4[2 * t1], b1 = nw4[2 * t1 + 1];
  const float na[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  const float nb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
  float oa[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, ob[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 4; ++i) if (i < nexp) {
    const __nv_bfloat16* ya = reinterpret_cast<const __nv_bfloat16*>(&v0[i]);
    const __nv_bfloat16* yb = reinterpret_cast<const __nv_bfloat16*>(&v1[i]);
    const float wr = cw[i], rr = rsqrtf(sv[i] / N + eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      oa[k] += wr * eb1_bf(__bfloat162float(ya[k]) * na[k]) * rr;
      ob[k] += wr * eb1_bf(__bfloat162float(yb[k]) * nb[k]) * rr;
    }
  }
  uint4 pa, pb;
  __nv_bfloat16* qa = reinterpret_cast<__nv_bfloat16*>(&pa);
  __nv_bfloat16* qb = reinterpret_cast<__nv_bfloat16*>(&pb);
#pragma unroll
  for (int k = 0; k < 8; ++k) { qa[k] = __float2bfloat16(oa[k]); qb[k] = __float2bfloat16(ob[k]); }
  if (st) { reinterpret_cast<uint4*>(fin)[t0] = pa; reinterpret_cast<uint4*>(fin)[t1] = pb; }
}

// one 8-element chunk c of the final row (same math as eb1_combine's per-thread part)
__device__ __forceinline__ void eb1_combine1(const __nv_bfloat16* out, const float* ss, const float* nw, __nv_bfloat16* fin,
                                             const int* ce, const float* cw, int nexp, int N, float eps, int c) {
  uint4 v[4]; float sv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) if (i < nexp) {
    v[i] = __ldcg(reinterpret_cast<const uint4*>(out + (size_t)ce[i] * N) + c); sv[i] = __ldcg(ss + ce[i]);
  }
  const float4* nw4 = reinterpret_cast<const float4*>(nw);
  const float4 a0 = nw4[2 * c], a1 = nw4[2 * c + 1];
  const float na[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  float oa[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 4; ++i) if (i < nexp) {
    const __nv_bfloat16* ya = reinterpret_cast<const __nv_bfloat16*>(&v[i]);
    const float wr = cw[i], rr = rsqrtf(sv[i] / N + eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) oa[k] += wr * eb1_bf(__bfloat162float(ya[k]) * na[k]) * rr;
  }
  uint4 pa; __nv_bfloat16* qa = reinterpret_cast<__nv_bfloat16*>(&pa);
#pragma unroll
  for (int k = 0; k < 8; ++k) qa[k] = __float2bfloat16(oa[k]);
  reinterpret_cast<uint4*>(fin)[c] = pa;
}

template <bool GATED, int KS, int CPW, int D, bool PN>
__global__ void __launch_bounds__(KS * 32, MINB * 8 / KS) eb1_gemm(
    const __nv_bfloat16* __restrict__ B,   // GATED: x [1, K]; else inter [32, K] (row = expert)
    const int* __restrict__ ids, const float* __restrict__ wts,  // [8] each
    const uint4* __restrict__ A, const uint32_t* __restrict__ S, const float* __restrict__ gs,
    __nv_bfloat16* __restrict__ out,       // GATED: inter [32, N]; else y [32, N]
    const float* __restrict__ nw, float* __restrict__ ss, unsigned* __restrict__ ctr,
    __nv_bfloat16* __restrict__ fin,       // [N] final output (GEMM2)
    int N, int pdl, float eps, unsigned long long* kt,
    const __nv_bfloat16* __restrict__ pw) {  // GATED pre-norm (decode layer): x raw, B = bf16(x * rsqrt(mean x^2 + eps) * pw)

  // K = 64 * CPW * KS (compile time): the chunk loop is fully unrolled, so every weight/scale/x address is
  // base + immediate. D chunks of lookahead in registers. x (or the expert's inter row) sits in shared memory
  // permuted so that lane q4's 8 B-fragment words of a chunk are 2 LDS.128.
  constexpr int K = 64 * CPW * KS, chunks = 64 * CPW * KS / 64;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, q4 = lane & 3;
  const int tiles = N / 16;
  const int ROWT = GATED ? 2 * tiles : tiles;
  KT_BEGIN(kt, blockIdx.x);
  int kti = 0;
  // let PDL dependents launch at once: GEMM2 after GEMM1, and after GEMM2 a consumer's PDL kernel (decode_layer's
  // unpooler) can preload its weights. No-op without PDL dependents.
  if (GATED || !EB1_DC) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  int idv = lane < 8 ? ids[lane] : -1;
#if EB1_UQ
  // EB1_UQ (moe21): the local-expert mask by one warp OR-reduction (exact for any ids) instead of 8 shuffles
  const unsigned act = __reduce_or_sync(0xffffffffu, (idv >= 0 && idv < 32) ? 1u << idv : 0u);
#else
  unsigned act = 0;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    int e = __shfl_sync(0xffffffffu, idv, s);
    if (e >= 0 && e < 32) act |= 1u << e;
  }
#endif
  const int nitems = __popc(act) * tiles;
  __shared__ float red[KS - 1][GATED ? 2 : 1][2][32];
  __shared__ __align__(16) uint32_t xs[K / 2];
  __shared__ int last;
  __shared__ float cw[8], cr[8];
  __shared__ int ce[8];
#if EB1_UQ
  // EB1_UQ (moe21): top-k ids are distinct (the trusted router / topk producer only), so each local expert's weight is
  // one slot's: that slot writes it at its expert's rank in act directly (no duplicate-sum shuffle loop)
  if (!GATED && warp == 0 && lane < 8 && idv >= 0 && idv < 32) {
    const int r = __popc(act & ((1u << idv) - 1u));
    ce[r] = idv; cw[r] = wts[lane];
  }
  if (false) {
#else
  if (!GATED && warp == 0) {  // combine inputs that don't depend on GEMM2 (expert ids, routing weights), off the tail
#endif
    const int nexp = __popc(act);
    int e = 0; float w = 0.f;
    if (lane < nexp) {
      unsigned mm = act; for (int i = 0; i < lane; ++i) mm &= mm - 1;
      e = __ffs(mm) - 1;
    }
    const float wv = lane < 8 ? wts[lane] : 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int es = __shfl_sync(0xffffffffu, idv, s);
      const float ws = __shfl_sync(0xffffffffu, wv, s);
      if (es == e) w += ws;
    }
    if (lane < nexp) { ce[lane] = e; cw[lane] = w; }
  }
#if EB1_WARMC
#define EB1_WARM() do { if (!GATED && blockIdx.x < EB1_WARMC && __popc(act) <= 4 && N / 8 == 2 * (int)blockDim.x) { __syncthreads(); \
    eb1_combine(out, ss, nw, fin, ce, cw, __popc(act), N, eps, false); } } while (0)
#else
#define EB1_WARM() do {} while (0)
#endif
  EB1_WARM();  // before any weight load is in flight (a call with live load registers spills them: 2x slower)
  // pre-norm is a template parameter (PN): as a runtime flag its registers stayed live across the unrolled chunk loop and
  // the default GEMM1 lost ~3.5 us (decode lane bisect, muse_decode_layer/lab/prof/bis.txt). KS = 8 only (the norm kernel's
  // 8 warps; the host asserts it). With PN, eps is the pre-norm eps (GEMM1 has no other use for it).
  static_assert(!PN || (GATED && KS == 8), "pre-norm: GEMM1 with 8 warps only");
  constexpr bool pn = PN;
  bool waited = (GATED && !pn) || !pdl;
  // pre-norm (KS = 8: 256 threads = the separate Triton norm kernel's 8 warps): thread t holds x / w elements 8t..8t+7
  // and 2048+8t..+7 (16 B each), the Triton layout, so its sum of squares runs in that kernel's exact order
  __shared__ float pnr[8];
  // xs word of this thread's i-th pre-norm word (x / w elements as above), in the permuted B layout
  auto pn_idx = [&](int i) {
    const int w = (i < 4 ? 4 * threadIdx.x : 1024 + 4 * threadIdx.x) + (i & 3);
    const int k = 2 * w, c = k >> 6, kk = k & 63, s = kk >> 4, r16 = kk & 15;
    return ((c * 4 + ((r16 & 7) >> 1)) * 8) + s * 2 + (r16 >> 3);
  };
  if (pn) {  // the norm weight is not produced upstream: load it before the wait, parked in this thread's own xs words
    // (not registers: live across the weight preloads they spilled 64 B)
    const uint4 pwl = reinterpret_cast<const uint4*>(pw)[threadIdx.x], pwh = reinterpret_cast<const uint4*>(pw)[256 + threadIdx.x];
    const uint32_t ww[8] = {pwl.x, pwl.y, pwl.z, pwl.w, pwh.x, pwh.y, pwh.z, pwh.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) xs[pn_idx(i)] = ww[i];
  }
  int xrow = -1;
#if EB1_DRY == 2
  const uint4 wk = A[lane];
#endif
  constexpr int NB = GATED ? (EB1_BS < CPW ? EB1_BS : CPW) : 0;
  extern __shared__ __align__(128) uint8_t eb1_dyn[];
  __shared__ __align__(8) unsigned long long eb1_mb[KS];
  // per warp: W [NB][32] uint4 | U [NB][32] uint4 | SG [NB][16] u32 | SU [NB][16] u32
  // addresses recomputed at each use (warp from threadIdx): kept live, they spilled the 64-register budget (88 B stack)
#define EB1_WSM (eb1_dyn + (threadIdx.x >> 5) * NB * 1152)
#define EB1_MB ((uint32_t)__cvta_generic_to_shared(&eb1_mb[threadIdx.x >> 5]))
  if (NB && lane == 0) {
    const uint32_t mb = EB1_MB;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(mb));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (NB) __syncwarp();
  // balanced rounds: as few rounds of items as the grid allows, spread over just enough CTAs (the rest skip to the end)
  const int rounds = (nitems + gridDim.x - 1) / gridDim.x;
  const int G = EB1_BAL && rounds > 0 ? (nitems + rounds - 1) / rounds : gridDim.x;
  for (int item = blockIdx.x < G ? blockIdx.x : nitems; item < nitems; item += G) {
    int a_idx = item / tiles, j = item % tiles;
    unsigned m = act; for (int i = 0; i < a_idx; ++i) m &= m - 1;
    const int e = __ffs(m) - 1;
    const float scale = gs[e] * 67108864.0f;  // 2^26
    const uint4* Ag = A + (((size_t)e * ROWT + j) * chunks + warp * CPW) * 32 + lane;
    const uint4* Au = A + (((size_t)e * ROWT + j + tiles) * chunks + warp * CPW) * 32 + lane;
    const uint32_t* Sg = S + (((size_t)e * ROWT + j) * chunks + warp * CPW) * 16 + g;
    const uint32_t* Su = S + (((size_t)e * ROWT + j + tiles) * chunks + warp * CPW) * 16 + g;
    if (NB && lane == 0) {  // one bulk copy per operand: this warp's first NB chunks (contiguous: chunk stride 512 B / 64 B)
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // earlier generic reads of wsm before the async writes
      const uint32_t d0 = (uint32_t)__cvta_generic_to_shared(EB1_WSM), mb = EB1_MB;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(mb), "r"(NB * 1152) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(d0), "l"(Ag - lane), "r"(NB * 512), "r"(mb) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(d0 + NB * 512), "l"(Au - lane), "r"(NB * 512), "r"(mb) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(d0 + NB * 1024), "l"(Sg - g), "r"(NB * 64), "r"(mb) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(d0 + NB * 1088), "l"(Su - g), "r"(NB * 64), "r"(mb) : "memory");
    }
    uint4 W[D], U[D];
    uint32_t SG[D][2], SU[D][2];
#pragma unroll
    for (int c = NB; c < NB + D; ++c) if (c < CPW) {
      const int sl = (c - NB) % D;
      W[sl] = EB1_LDW(Ag + c * 32); SG[sl][0] = EB1_LDS(Sg + c * 16); SG[sl][1] = EB1_LDS(Sg + c * 16 + 8);
      if (GATED) { U[sl] = EB1_LDW(Au + c * 32); SU[sl][0] = EB1_LDS(Su + c * 16); SU[sl][1] = EB1_LDS(Su + c * 16 + 8); }
    }
#if EB1_FG
    if (!GATED) {  // per-warp gate: this warp's K slice = GEMM1 tiles [32 * warp, 32 * warp + 32) of expert e
      if (e != xrow) {
        const unsigned* cp = ctr + 2 + e * 8 + warp;
        unsigned v;
        do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cp) : "memory"); } while (v < 32u);
        const uint32_t* src = reinterpret_cast<const uint32_t*>(B + (size_t)e * K);
        for (int w = warp * CPW * 32 + lane; w < (warp + 1) * CPW * 32; w += 32) {
          int k = 2 * w, c = k >> 6, kk = k & 63, s = kk >> 4, r16 = kk & 15;
          xs[((c * 4 + ((r16 & 7) >> 1)) * 8) + s * 2 + (r16 >> 3)] = __ldcg(src + w);
        }
        __syncwarp();
        xrow = e;
        KT_MARK_IF(kt, 2 + warp, lane == 0);  // trace: this warp's gate passed + K slice staged (marks 2..9, GEMM2 only)
      }
      waited = true;
    }
#endif
    if (!waited) { asm volatile("griddepcontrol.wait;" ::: "memory"); waited = true; KT_MARK(kt, 0); }
    const int r = GATED ? 0 : e;
    if (pn && r != xrow) {  // pre-norm: sum of squares of x over the CTA, then the permuted copy of bf16(x * r * w)
      __syncthreads();
      const uint4 xl = reinterpret_cast<const uint4*>(B)[threadIdx.x], xh = reinterpret_cast<const uint4*>(B)[256 + threadIdx.x];
      float rr = 1.f;
      if (!(eps < 0.f)) {  // lab what-if (pre_eps < 0, WRONG output): no reduction, r = 1
        // Triton's order (its PTX): pairs fma(x0, x0, x1 * x1), pair tree, xor butterfly 16..1, then warp sums
        // [(s0+s4)+(s2+s6)]+[(s1+s5)+(s3+s7)]; rsqrt.approx.ftz(sum / 4096 + eps)
        const uint32_t wv[8] = {xl.x, xl.y, xl.z, xl.w, xh.x, xh.y, xh.z, xh.w};
        float pq[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv[j]));
          pq[j] = __fmaf_rn(f.x, f.x, __fmul_rn(f.y, f.y));
        }
        float sq = (__fadd_rn(pq[0], pq[1]) + __fadd_rn(pq[2], pq[3])) + (__fadd_rn(pq[4], pq[5]) + __fadd_rn(pq[6], pq[7]));
#pragma unroll
        for (int o = 16; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0) pnr[warp] = sq;
        __syncthreads();
        const float tot = ((pnr[0] + pnr[4]) + (pnr[2] + pnr[6])) + ((pnr[1] + pnr[5]) + (pnr[3] + pnr[7]));
        rr = rsqrtf(tot / 4096.f + eps);
      }
      const uint32_t xw[8] = {xl.x, xl.y, xl.z, xl.w, xh.x, xh.y, xh.z, xh.w};
#pragma unroll
      for (int i = 0; i < 8; ++i) {  // each thread rewrites only its own parked words: no barrier needed for the w reads
        const uint32_t wwi = xs[pn_idx(i)];
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xw[i]));
        const float2 h = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wwi));
        const __nv_bfloat162 o = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(f.x, rr), h.x), __fmul_rn(__fmul_rn(f.y, rr), h.y));
        xs[pn_idx(i)] = *reinterpret_cast<const uint32_t*>(&o);
      }
      __syncthreads();
      xrow = r;
    }
    if (r != xrow) {  // permuted copy of the B row: word w (k = 2w) -> ((c*4 + q)*8 + s*2 + hi)
      __syncthreads();
      const uint32_t* src = reinterpret_cast<const uint32_t*>(B + (size_t)r * K);
      for (int w = threadIdx.x; w < K / 2; w += KS * 32) {
        int k = 2 * w, c = k >> 6, kk = k & 63, s = kk >> 4, r16 = kk & 15;
        xs[((c * 4 + ((r16 & 7) >> 1)) * 8) + s * 2 + (r16 >> 3)] = src[w];
      }
      __syncthreads();
      xrow = r;
    }
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, acu[4] = {0.f, 0.f, 0.f, 0.f};
    float acc2[4] = {0.f, 0.f, 0.f, 0.f}, acu2[4] = {0.f, 0.f, 0.f, 0.f};
    const uint4* xv = reinterpret_cast<const uint4*>(xs) + (warp * CPW * 4 + q4) * 2;
#pragma unroll
    for (int c = 0; c < CPW; ++c) {
      const int sl = c < NB ? 0 : (c - NB) % D;
      uint4 wg, wu;
      uint32_t sg0, sg8, su0, su8;
      if (c < NB) {
        if (c == 0) {
          asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
                       :: "r"(EB1_MB), "r"(kti & 1) : "memory");
        }
        wg = reinterpret_cast<const uint4*>(EB1_WSM)[c * 32 + lane];
        wu = reinterpret_cast<const uint4*>(EB1_WSM + NB * 512)[c * 32 + lane];
        const uint32_t* ss = reinterpret_cast<const uint32_t*>(EB1_WSM + NB * 1024);
        sg0 = ss[c * 16 + g]; sg8 = ss[c * 16 + g + 8]; su0 = ss[NB * 16 + c * 16 + g]; su8 = ss[NB * 16 + c * 16 + g + 8];
      } else {
        wg = W[sl]; wu = U[sl]; sg0 = SG[sl][0]; sg8 = SG[sl][1]; su0 = SU[sl][0]; su8 = SU[sl][1];
      }
      if (c >= NB && c + D < CPW) {
        W[sl] = EB1_LDW(Ag + (c + D) * 32); SG[sl][0] = EB1_LDS(Sg + (c + D) * 16); SG[sl][1] = EB1_LDS(Sg + (c + D) * 16 + 8);
        if (GATED) { U[sl] = EB1_LDW(Au + (c + D) * 32); SU[sl][0] = EB1_LDS(Su + (c + D) * 16); SU[sl][1] = EB1_LDS(Su + (c + D) * 16 + 8); }
      }
      const uint4 x0 = xv[c * 8], x1 = xv[c * 8 + 1];
      const uint32_t bw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
      const uint32_t wgs[4] = {wg.x, wg.y, wg.z, wg.w};
      const uint32_t wus[4] = {wu.x, wu.y, wu.z, wu.w};
#if EB1_DRY == 1
      acc[0] += __uint_as_float((wgs[0] ^ wgs[1] ^ wgs[2] ^ wgs[3] ^ sg0 ^ sg8 ^ wus[0] ^ wus[1] ^ wus[2] ^ wus[3] ^ su0 ^ su8 ^ bw[0]) & 0x3fffffu);
#else
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        uint32_t a[4];
#if EB1_SWZ
        eb1_frag2s(wgs[s], sg0, sg8, s, a);
#else
        eb1_frag2(wgs[s], eb1_scale(sg0, s), eb1_scale(sg8, s), a);
#endif
        eb1_mma(EB1_CH == 2 && (s & 1) ? acc2 : acc, a, bw[2 * s], bw[2 * s + 1]);
        if (GATED) {
#if EB1_SWZ
          eb1_frag2s(wus[s], su0, su8, s, a);
#else
          eb1_frag2(wus[s], eb1_scale(su0, s), eb1_scale(su8, s), a);
#endif
          eb1_mma(EB1_CH == 2 && (s & 1) ? acu2 : acu, a, bw[2 * s], bw[2 * s + 1]);
        }
      }
#endif
    }
    if (EB1_CH == 2) {
#pragma unroll
      for (int i = 0; i < 4; ++i) { acc[i] += acc2[i]; acu[i] += acu2[i]; }
    }
    constexpr bool kRed = !(EB1_NORED == 1 || (EB1_NORED == 2 && !GATED));
    if (kRed && warp > 0) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        red[warp - 1][0][i][lane] = acc[2 * i];
        if (GATED) red[warp - 1][GATED ? 1 : 0][i][lane] = acu[2 * i];
      }
    }
    if (kRed) __syncthreads();
    if (warp == 0) {
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int w = 0; w < (kRed ? KS - 1 : 0); ++w) {
          acc[2 * i] += red[w][0][i][lane];
          if (GATED) acu[2 * i] += red[w][GATED ? 1 : 0][i][lane];
        }
      float s2 = 0.f;
      if (q4 == 0) {
#pragma unroll
        for (int i = 0; i < 4; i += 2) {
          int row = j * 16 + g + (i >> 1) * 8;
          if (GATED) {
            float gv = eb1_bf(acc[i] * scale), uv = eb1_bf(acu[i] * scale);
            out[(size_t)e * N + row] = __float2bfloat16(gv / (1.f + __expf(-gv)) * uv);
          } else {
            __nv_bfloat16 yb = __float2bfloat16(acc[i] * scale);
            out[(size_t)e * N + row] = yb;
            float yy = eb1_bf(__bfloat162float(yb) * nw[row]);
            s2 += yy * yy;
          }
        }
      }
      if (!GATED) {
        s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
        s2 += __shfl_xor_sync(0xffffffffu, s2, 8);
        s2 += __shfl_xor_sync(0xffffffffu, s2, 16);
        if (lane == 0) atomicAdd(ss + e, s2);
      }
    }
    if (kRed) __syncthreads();
#if EB1_FG
    if (GATED && threadIdx.x == 0) {  // inter rows of tile j are written (ordered by the bar.sync above): count its slice
      static_assert(!EB1_FG || EB1_NORED == 0, "EB1_FG needs the reduce barrier");
      asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(ctr + 2 + e * 8 + j / 32) : "memory");
    }
#endif
    ++kti; KT_MARK_IF(kt, kti < 7 ? kti : 7, threadIdx.x == 0);
  }
  if (GATED) { KT_END(kt); return; }
  if (!waited && !EB1_FG) asm volatile("griddepcontrol.wait;" ::: "memory");
  if (threadIdx.x == 0) {
#if EB1_FENCE == 0
    __threadfence();
    last = atomicAdd(ctr, 1u) == gridDim.x - 1;
#else  // one acq_rel atomic: releases this CTA's y / ss writes (ordered before it by the bar.sync above), acquires the others'
    unsigned old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(ctr) : "memory");
    last = old == gridDim.x - 1;
#endif
  }
  __syncthreads();
#if EB1_DC
  if (__popc(act) <= 4 && N / 8 == 2 * (int)blockDim.x) {
    if (threadIdx.x == 0) {
      unsigned v;
      do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ctr) : "memory"); if (v < gridDim.x) __nanosleep(32); } while (v < gridDim.x);
    }
    __syncthreads();
    KT_MARK(kt, 10);
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // every GEMM2 CTA is resident and done: safe now
    for (int c = blockIdx.x + threadIdx.x * gridDim.x; c < N / 8; c += gridDim.x * blockDim.x)
      eb1_combine1(out, ss, nw, fin, ce, cw, __popc(act), N, eps, c);
    __syncthreads();
    if (threadIdx.x == 0) {
      unsigned old;
      asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(ctr + 1) : "memory");
      if (old == gridDim.x - 1) { for (int i = 0; i < 32; ++i) ss[i] = 0.f; ctr[0] = 0u; ctr[1] = 0u; }
    }
#if EB1_FG
    // every GEMM2 CTA passed its gates (all arrived on ctr[0]); CTA c clears slice counter c
    if (threadIdx.x == 0) for (int i = blockIdx.x; i < 256; i += gridDim.x) ctr[2 + i] = 0u;
#endif
    KT_END(kt);
    return;
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  if (!last) { KT_END(kt); return; }
  KT_MARK(kt, 8);
#ifdef EB1_NOCOMB
  if (threadIdx.x == 0) *ctr = 0u;
  return;
#endif
#if EB1_FENCE == 0
  __threadfence();
#endif
  const int nexp = __popc(act);
  if (nexp <= 4 && N / 8 == 2 * (int)blockDim.x) {
    eb1_combine(out, ss, nw, fin, ce, cw, nexp, N, eps, true);
    __syncthreads();
    if (threadIdx.x < 32) ss[threadIdx.x] = 0.f;
    if (EB1_FG) for (int i = threadIdx.x; i < 256; i += blockDim.x) ctr[2 + i] = 0u;
    if (threadIdx.x == 0) *ctr = 0u;
    KT_END(kt);
    return;
  }
  if (warp == 0 && lane < nexp) {  // lane i: i-th active expert, its routing weight and norm factor
    unsigned mm = act; for (int i = 0; i < lane; ++i) mm &= mm - 1;
    int e = __ffs(mm) - 1;
    float w = 0.f;
#pragma unroll
    for (int s = 0; s < 8; ++s) if (ids[s] == e) w += wts[s];
    ce[lane] = e; cw[lane] = w; cr[lane] = rsqrtf(__ldcg(ss + e) / N + eps);
  }
  __syncthreads();
  for (int t = threadIdx.x; t < N / 8; t += blockDim.x) {
    uint4 v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) if (i < nexp) v[i] = __ldcg(reinterpret_cast<const uint4*>(out + (size_t)ce[i] * N) + t);
    const float4 n0 = reinterpret_cast<const float4*>(nw)[2 * t], n1 = reinterpret_cast<const float4*>(nw)[2 * t + 1];
    const float nn[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
    float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 8; ++i) if (i < nexp) {
      const __nv_bfloat16* yv = reinterpret_cast<const __nv_bfloat16*>(&v[i]);
      const float wr = cw[i], rr = cr[i];
#pragma unroll
      for (int k = 0; k < 8; ++k) o[k] += wr * eb1_bf(__bfloat162float(yv[k]) * nn[k]) * rr;
    }
    uint4 pk;
    __nv_bfloat16* pb = reinterpret_cast<__nv_bfloat16*>(&pk);
#pragma unroll
    for (int k = 0; k < 8; ++k) pb[k] = __float2bfloat16(o[k]);
    reinterpret_cast<uint4*>(fin)[t] = pk;
  }
  __syncthreads();
  if (threadIdx.x < 32) ss[threadIdx.x] = 0.f;
  if (EB1_FG) for (int i = threadIdx.x; i < 256; i += blockDim.x) ctr[2 + i] = 0u;
  if (threadIdx.x == 0) *ctr = 0u;
  KT_END(kt);
}

template <bool GATED, int KS, int D, bool PN>
void eb1_run(torch::Tensor B, torch::Tensor ids, torch::Tensor wts, torch::Tensor A, torch::Tensor S, torch::Tensor gs,
            torch::Tensor out, torch::Tensor nw, torch::Tensor ss, torch::Tensor ctr, torch::Tensor fin,
            int N, int grid, int pdl, float eps, unsigned long long* kt, const __nv_bfloat16* pw) {
  cudaLaunchConfig_t cfg = {};
  const int dyn = GATED ? (EB1_BS < 64 / KS ? EB1_BS : 64 / KS) * 1152 * KS : 0;
  static bool attr_set = false;
  if (dyn && !attr_set) {
    cudaFuncSetAttribute(eb1_gemm<GATED, KS, 4096 / 64 / KS, D, PN>, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn);
    cudaFuncSetAttribute(eb1_gemm<GATED, KS, 4096 / 64 / KS, D, PN>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr_set = true;
  }
  cfg.gridDim = dim3(grid); cfg.blockDim = dim3(KS * 32); cfg.dynamicSmemBytes = dyn;
  cfg.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = ((!GATED || pw) && pdl) ? 1 : 0;  // GATED + pre-norm: PDL after the pooler
  cudaLaunchKernelEx(&cfg, eb1_gemm<GATED, KS, 4096 / 64 / KS, D, PN>, (const __nv_bfloat16*)B.data_ptr(), ids.data_ptr<int>(),
      wts.data_ptr<float>(), (const uint4*)A.data_ptr(), (const uint32_t*)S.data_ptr(), gs.data_ptr<float>(),
      (__nv_bfloat16*)out.data_ptr(), nw.data_ptr<float>(), ss.data_ptr<float>(), (unsigned*)ctr.data_ptr<int>(),
      (__nv_bfloat16*)fin.data_ptr(), N, pdl, eps, kt, pw);
}

void eb1_launch(torch::Tensor B, torch::Tensor ids, torch::Tensor wts, torch::Tensor A, torch::Tensor S, torch::Tensor gs,
               torch::Tensor out, torch::Tensor nw, torch::Tensor ss, torch::Tensor ctr, torch::Tensor fin,
               int64_t N, int64_t K, bool gated, int64_t grid, int64_t ks, int64_t d, int64_t pdl, double eps,
               torch::Tensor kt, int64_t kt_off, torch::Tensor pw) {
  const __nv_bfloat16* pwp = pw.numel() ? (const __nv_bfloat16*)pw.data_ptr() : nullptr;
  unsigned long long* ktp = kt.numel() ? (unsigned long long*)kt.data_ptr<int64_t>() + 16 * kt_off : nullptr;
  TORCH_CHECK(K == 4096 && N % 16 == 0, "t4: K = 4096");
#define R(G, KS, DD) eb1_run<G, KS, DD, false>(B, ids, wts, A, S, gs, out, nw, ss, ctr, fin, (int)N, (int)grid, (int)pdl, (float)eps, ktp, pwp)
#define RD(G, KS) do { if (d == 1) R(G, KS, 1); else if (d == 4) R(G, KS, 4); else if (d == 3 && KS == 8) R(G, 8, 3); else R(G, KS, 2); } while (0)
  if (gated && pwp) { TORCH_CHECK(ks == 8, "pre-norm: ks1 = 8");
    if (d == 1) eb1_run<true, 8, 1, true>(B, ids, wts, A, S, gs, out, nw, ss, ctr, fin, (int)N, (int)grid, (int)pdl, (float)eps, ktp, pwp);
    else if (d == 4) eb1_run<true, 8, 4, true>(B, ids, wts, A, S, gs, out, nw, ss, ctr, fin, (int)N, (int)grid, (int)pdl, (float)eps, ktp, pwp);
    else eb1_run<true, 8, 2, true>(B, ids, wts, A, S, gs, out, nw, ss, ctr, fin, (int)N, (int)grid, (int)pdl, (float)eps, ktp, pwp); }
  else if (gated) { if (ks == 16) RD(true, 16); else if (ks == 4) RD(true, 4); else RD(true, 8); }
  else       { if (ks == 16) RD(false, 16); else if (ks == 4) RD(false, 4); else RD(false, 8); }
#undef RD
#undef R
}
"""

_EB1_MOD = None
_EB1_KT = os.environ.get("EB1_KTRACE") == "1"  # lab: compile in lib/ktrace marks (never ship)
_EB1_NOKT = None
_EB1_FLAGS = os.environ.get("EB1_FLAGS", "").replace(",", " ").split()  # lab only: extra -D flags, space or comma separated (e.g. -DEB1_DRY=2)
_EB1_D = tuple(int(v) for v in os.environ["EB1_D"].split(",")) if os.environ.get("EB1_D") else None  # lab: "d1,d2" override
_EB1_V3 = int(os.environ.get("EB1_V3", "1"))  # lane-1030: v3 fp4 bit layout (own A13v3 / A2v3 copies, bit-permuted from v2)
# v3: register r's (sign, e1, e0, m0) bit for the low element, high element at +16 mod 32 (same table as lib/expert_wgs.py
# _EWG_V3_POS; v2 is lib/expert_tiny.py _ET_V2_POS)
_EB1_V2_POS = [(15, 8, 7, 6), (12, 5, 4, 3), (14, 2, 1, 0), (13, 11, 10, 9)]
_EB1_V3_POS = [(15, 8, 7, 6), (13, 14, 5, 4), (9, 2, 1, 0), (3, 28, 27, 26)]
# moex-decode: v5 fp4 bit layout, 8 int ops per 8 weights (1 rotate, 1 shift, 1 IMAD, 5 LOP3) instead of v3's 9.
# Register r = ((sign, e1, e0, m0) of the low element, same of the high element); register 3 = ((rotl(q, 6) &
# 0x001B001B) * 0x1084) & 0x81C081C0 (three carry-free copies). Exhaustively checked over all 2^32 words
# (lab/moex/decode/v5chk.c): equal to v3 on the same 8 codes.
_V5_POS = [((15, 8, 7, 6), (31, 24, 23, 22)), ((12, 5, 4, 3), (28, 21, 20, 19)), ((9, 2, 1, 0), (25, 18, 17, 16)),
           ((29, 27, 26, 30), (13, 11, 10, 14))]
# v5b (EWG_V5=2, lab): rotl 10 + rotl 13 + IMAD on q itself (register 3 does not wait on a rotate; 2 SHF on ALU)
_V5B_POS = [((15, 8, 7, 6), (31, 24, 23, 22)), ((5, 30, 29, 28), (21, 14, 13, 12)), ((2, 27, 26, 25), (18, 11, 10, 9)),
            ((3, 1, 0, 4), (19, 17, 16, 20))]
_EB1_V5 = int(os.environ.get("EB1_V5", "0"))  # moex-decode: expert_bs1 reads A13 / A2 in the v5 layout (layout 5)
_EB1_MINB = int(os.environ.get("EB1_MINB", "4"))  # CTAs per SM the kernel is register-bounded for (4: 64 regs); grid = 132 * this (env: lab only)


def _eb1_ext():
    global _EB1_MOD
    if _EB1_MOD is None:
        _EB1_MOD = load_inline(
            "okc_expert_bs1_v4" + ("_v5" if _EB1_V5 else "") + f"_m{_EB1_MINB}" + ("_kt" if _EB1_KT else "") + ("_v3" if _EB1_V3 else "") + "".join("_" + f.strip("-D").replace("=", "") for f in _EB1_FLAGS),
            cpp_sources="void eb1_launch(torch::Tensor B, torch::Tensor ids, torch::Tensor wts, torch::Tensor A, "
                        "torch::Tensor S, torch::Tensor gs, torch::Tensor out, torch::Tensor nw, torch::Tensor ss, "
                        "torch::Tensor ctr, torch::Tensor fin, int64_t N, int64_t K, bool gated, int64_t grid, "
                        "int64_t ks, int64_t d, int64_t pdl, double eps, torch::Tensor kt, int64_t kt_off, torch::Tensor pw);",
            cuda_sources=KTRACE_CUDA + _EB1_CUDA, functions=["eb1_launch"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", f"-DMINB={_EB1_MINB}", f"-DEB1_V3={_EB1_V3}", f"-DEB1_V5={_EB1_V5}"] + (["-DKTRACE"] if _EB1_KT else []) + _EB1_FLAGS,
            verbose=False)
    return _EB1_MOD


_EB1_NOPW = {}


def _EB1_NOKT_PW(x):  # empty bf16 tensor = pre-norm off
    t = _EB1_NOPW.get(x.device)
    if t is None:
        t = _EB1_NOPW[x.device] = torch.empty(0, dtype=torch.bfloat16, device=x.device)
    return t


def expert_bs1_supported(st):
    return st.get("E") == 32 and st.get("I") == 4096 and st.get("H") == 4096 and (st.get("layout") == 2 or (st.get("layout") == 3 and _EB1_V3 and not _EB1_V5) or (st.get("layout") == 5 and _EB1_V5))


def expert_bs1_prepare(st):
    """Adds the kernel's two persistent counters to an expert_tiny_prepare(...) state (zero between calls)."""
    dev = st["A13"].device
    st["bs1"] = {"ss": torch.zeros(32, dtype=torch.float32, device=dev), "ctr": torch.zeros(2 + 256, dtype=torch.int32, device=dev)}
    if _EB1_V3 and st["layout"] == 2:  # v2 state (ET_V3=0): own v3 copies; a v3 state (lib/expert_tiny ET_V3=1) is read as is
        st["A13v3"], st["A2v3"] = _eb1_to_v3(st["A13"]), _eb1_to_v3(st["A2"])
    _eb1_ext()


def _eb1_to_v3(a):
    """v2 packed weights (int32, any shape) -> the same weights in the v3 bit layout (a fixed permutation of each word's bits)."""
    src, dst = [], []
    for r in range(4):
        for b in range(4):
            for h in (0, 16):
                src.append(_EB1_V2_POS[r][b] + h)
                dst.append((_EB1_V3_POS[r][b] + h) % 32)
    assert sorted(src) == list(range(32)) and sorted(dst) == list(range(32))
    out = torch.empty_like(a)
    for i in range(a.shape[0]):  # per expert: bounded temporaries
        w = a[i].to(torch.int64) & 0xFFFFFFFF
        o = torch.zeros_like(w)
        for sp, dp in zip(src, dst):
            o |= ((w >> sp) & 1) << dp
        out[i] = (o - (o >= 2 ** 31).to(torch.int64) * 2 ** 32).to(torch.int32)
    return out


def expert_bs1(x, local_ids, weights, st, eps=1e-8, ks1=8, ks2=8, d1=2, d2=2, kt=None, pre_w=None, pre_eps=None, **_unused):
    """x bf16 [1, H]; local_ids int32 [1, 8] (local expert index; -1 or >= 32 if not here); weights fp32 [1, 8].
    Returns bf16 [1, H] = sum over local slots of w * rmsnorm(expert(x) * (1 + post_norm_w)).
    pre_w (decode layer, EB1 pre-norm): x is the RAW pooler output and pre_w the bf16 [H] effective (1 + w) pre-expert norm
    weight; GEMM1 is PDL-launched after x's producer, streams its first weights, waits, and normalizes x itself
    (bf16(x * rsqrt(mean(x^2) + pre_eps) * pre_w), the separate norm kernel's math). The routing ids must be complete
    before GEMM1 starts (a full edge, e.g. a side-stream join)."""
    assert x.shape[0] == 1 and expert_bs1_supported(st)
    I, H = st["I"], st["H"]
    s = st["bs1"]
    ext = _eb1_ext()
    if _EB1_D: d1, d2 = _EB1_D
    assert ks2 == 8 or "-DEB1_FG=1" not in _EB1_FLAGS, "EB1_FG: GEMM2 warps own 512-K slices (ks2 = 8)"
    g1, g2 = 132 * _EB1_MINB * 8 // ks1, 132 * _EB1_MINB * 8 // ks2
    inter = torch.empty((32, I), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((32, H), dtype=torch.bfloat16, device=x.device)
    out = torch.empty_like(x)
    global _EB1_NOKT
    if kt is None:
        if _EB1_NOKT is None or _EB1_NOKT.device != x.device:
            _EB1_NOKT = torch.empty(0, dtype=torch.int64, device=x.device)
        kt = _EB1_NOKT
    A13, A2 = (st["A13v3"], st["A2v3"]) if (_EB1_V3 and st["layout"] == 2) else (st["A13"], st["A2"])
    pn = pre_w is not None
    assert not pn or (pre_eps is not None and pre_w.dtype == torch.bfloat16 and pre_w.numel() == H and ks1 == 8)
    ext.eb1_launch(x, local_ids, weights, A13, st["S13"], st["gs13"], inter, st["norm_w32"], s["ss"], s["ctr"], out,
                   I, H, True, g1, ks1, d1, 1, pre_eps if pn else eps, kt, 0, pre_w if pn else _EB1_NOKT_PW(x))
    ext.eb1_launch(inter, local_ids, weights, A2, st["S2"], st["gs2"], y, st["norm_w32"], s["ss"], s["ctr"], out,
                   H, I, False, g2, ks2, d2, 1, eps, kt, g1, _EB1_NOKT_PW(x))
    return out


if __name__ == "__main__" and __file__.endswith("expert_bs1.py"):  # self-check on a GPU: python lib/expert_bs1.py
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import expert_tiny as _et
    _orig = _et.expert_tiny_prepare
    def _prep(*a, **k):
        st = _orig(*a, **k)
        expert_bs1_prepare(st)
        return st
    _et.expert_tiny_prepare = _prep
    for _ in range(3):  # repeated calls: the counters must reset themselves
        _et._et_selfcheck(expert_bs1, M=1, H=4096, I=4096)
# ---- end lib/expert_bs1.py ----

_ET_CUDA = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>

__device__ __forceinline__ uint32_t et_bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
// scale byte s of word w -> bf16 pair (scale * 2^100, twice)
__device__ __forceinline__ uint32_t et_scale(uint32_t w, int s) {
  uint32_t p;
  uint32_t sel = 0x4040u | (uint32_t)s | ((uint32_t)s << 8);
  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(p) : "r"(w), "r"(sel));
  return p * 16u + 0x6E006E00u;
}
__device__ __forceinline__ void et_mma(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// v2 layout: r0 bits (15 s, 8 e1, 7 e0, 6 m0) -> q & mask; r1 (12, 5, 4, 3) -> (q << 3) & mask;
// r2 sign 14, mag (2, 1, 0); r3 sign 13, mag (11, 10, 9) (each mask doubled for the high half, +16).
#ifndef ET_V3
#define ET_V3 0
#endif
// ET_V3 = 1: v3 layout (_ET_V3_POS): 4 shifts + 5 LOP3 per 8 weights instead of 5 + 6, same fragment values
__device__ __forceinline__ void et_frag2(uint32_t q, uint32_t sg, uint32_t sg8, uint32_t* a) {
  if (ET_V3) {
    const uint32_t t2 = q << 2, t6 = q << 6, r6 = q >> 6, r12 = __funnelshift_l(q, q, 12);
    a[0] = et_bmul2(q & 0x81C081C0u, sg);
    a[1] = et_bmul2((t2 & 0x80C080C0u) | (r6 & 0x01000100u), sg8);
    a[2] = et_bmul2(t6 & 0x81C081C0u, sg);
    a[3] = et_bmul2(r12 & 0x81C081C0u, sg8);
    return;
  }
  a[0] = et_bmul2(q & 0x81C081C0u, sg);
  a[1] = et_bmul2((q << 3) & 0x81C081C0u, sg8);
  a[2] = et_bmul2(((q << 6) & 0x01C001C0u) | ((q << 1) & 0x80008000u), sg);
  a[3] = et_bmul2(((q >> 3) & 0x01C001C0u) | ((q << 2) & 0x80008000u), sg8);
}

template <int TN, bool GATED, int KS>
__global__ void __launch_bounds__(KS * 32) et_gemm(
    const __nv_bfloat16* __restrict__ B,      // activations: rows of K bf16
    const int* __restrict__ tok,              // [NL, CAP] row of B for expert e's i-th token (GATED); else e*CAP+i
    const int* __restrict__ cnt,              // [NL]
    const uint4* __restrict__ A,              // packed weights [NL][ROWS/16][K/64][32] uint4
    const uint32_t* __restrict__ S,           // packed scales  [NL][ROWS/16][K/64][16 rows] uint32 (4 groups)
    const float* __restrict__ gs,             // [NL] global scales
    __nv_bfloat16* __restrict__ out,          // [NL*CAP, N]
    int CAP, int N, int K) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, q4 = lane & 3;
  const int tiles = N / 16;
  const int chunks = K / 64;
  const int ROWT = GATED ? 2 * tiles : tiles;
  int my_cnt = cnt[lane];
  unsigned act = __ballot_sync(0xffffffffu, my_cnt > 0);
  int nact = __popc(act);
  __shared__ float red[KS - 1][GATED ? 2 : 1][TN][4][32];
  for (int item = blockIdx.x; item < nact * tiles; item += gridDim.x) {
    int a_idx = item / tiles, j = item % tiles;
    unsigned m = act; for (int i = 0; i < a_idx; ++i) m &= m - 1;
    int e = __ffs(m) - 1;
    int ce = __shfl_sync(0xffffffffu, my_cnt, e);
    float scale = gs[e] * 67108864.0f;  // 2^26
    const uint4* Ag = A + (((size_t)e * ROWT + j) * chunks) * 32 + lane;
    const uint4* Au = A + (((size_t)e * ROWT + j + tiles) * chunks) * 32 + lane;
    const uint32_t* Sg = S + (((size_t)e * ROWT + j) * chunks) * 16;
    const uint32_t* Su = S + (((size_t)e * ROWT + j + tiles) * chunks) * 16;
    const int c0 = warp * (chunks / KS), c1 = c0 + chunks / KS;
    for (int t0 = 0; t0 < ce; t0 += 8 * TN) {
      const __nv_bfloat16* brow[TN];
      bool bok[TN];
#pragma unroll
      for (int t = 0; t < TN; ++t) {
        int i = t0 + t * 8 + g;
        bok[t] = i < ce;
        int r = bok[t] ? (GATED ? tok[e * CAP + i] : e * CAP + i) : 0;
        brow[t] = B + (size_t)r * K + 2 * q4;
      }
      float acc[TN][4], acu[TN][4];
#pragma unroll
      for (int t = 0; t < TN; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[t][i] = 0.f; acu[t][i] = 0.f; }
      uint4 wg = Ag[(size_t)c0 * 32], wu;
      uint32_t sg0 = Sg[c0 * 16 + g], sg8 = Sg[c0 * 16 + g + 8], su0 = 0, su8 = 0;
      if (GATED) { wu = Au[(size_t)c0 * 32]; su0 = Su[c0 * 16 + g]; su8 = Su[c0 * 16 + g + 8]; }
      uint32_t bb[TN][4][2];
#pragma unroll
      for (int t = 0; t < TN; ++t)
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const __nv_bfloat16* p = brow[t] + c0 * 64 + s * 16;
          bb[t][s][0] = bok[t] ? *reinterpret_cast<const uint32_t*>(p) : 0u;
          bb[t][s][1] = bok[t] ? *reinterpret_cast<const uint32_t*>(p + 8) : 0u;
        }
      for (int c = c0; c < c1; ++c) {
        int cn = c + 1 < c1 ? c + 1 : c;
        uint4 nwg = Ag[(size_t)cn * 32], nwu;
        uint32_t nsg0 = Sg[cn * 16 + g], nsg8 = Sg[cn * 16 + g + 8], nsu0 = 0, nsu8 = 0;
        if (GATED) { nwu = Au[(size_t)cn * 32]; nsu0 = Su[cn * 16 + g]; nsu8 = Su[cn * 16 + g + 8]; }
        uint32_t nbb[TN][4][2];
#pragma unroll
        for (int t = 0; t < TN; ++t)
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const __nv_bfloat16* p = brow[t] + cn * 64 + s * 16;
            nbb[t][s][0] = bok[t] ? *reinterpret_cast<const uint32_t*>(p) : 0u;
            nbb[t][s][1] = bok[t] ? *reinterpret_cast<const uint32_t*>(p + 8) : 0u;
          }
        const uint32_t wgs[4] = {wg.x, wg.y, wg.z, wg.w};
        uint32_t wus[4] = {0, 0, 0, 0};
        if (GATED) { wus[0] = wu.x; wus[1] = wu.y; wus[2] = wu.z; wus[3] = wu.w; }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          uint32_t a[4];
          et_frag2(wgs[s], et_scale(sg0, s), et_scale(sg8, s), a);
#pragma unroll
          for (int t = 0; t < TN; ++t) et_mma(acc[t], a, bb[t][s][0], bb[t][s][1]);
          if (GATED) {
            et_frag2(wus[s], et_scale(su0, s), et_scale(su8, s), a);
#pragma unroll
            for (int t = 0; t < TN; ++t) et_mma(acu[t], a, bb[t][s][0], bb[t][s][1]);
          }
        }
        wg = nwg; sg0 = nsg0; sg8 = nsg8;
        if (GATED) { wu = nwu; su0 = nsu0; su8 = nsu8; }
#pragma unroll
        for (int t = 0; t < TN; ++t)
#pragma unroll
          for (int s = 0; s < 4; ++s) { bb[t][s][0] = nbb[t][s][0]; bb[t][s][1] = nbb[t][s][1]; }
      }
      if (warp > 0) {
#pragma unroll
        for (int t = 0; t < TN; ++t)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            red[warp - 1][0][t][i][lane] = acc[t][i];
            if (GATED) red[warp - 1][GATED ? 1 : 0][t][i][lane] = acu[t][i];
          }
      }
      __syncthreads();
      if (warp == 0) {
#pragma unroll
        for (int t = 0; t < TN; ++t) {
#pragma unroll
          for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int w = 0; w < KS - 1; ++w) {
              acc[t][i] += red[w][0][t][i][lane];
              if (GATED) acu[t][i] += red[w][GATED ? 1 : 0][t][i][lane];
            }
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            int tokn = t0 + t * 8 + 2 * q4 + (i & 1);
            int row = j * 16 + g + (i >> 1) * 8;
            if (tokn < ce) {
              float v;
              if (GATED) {
                float gv = __bfloat162float(__float2bfloat16(acc[t][i] * scale));
                float uv = __bfloat162float(__float2bfloat16(acu[t][i] * scale));
                v = gv / (1.f + __expf(-gv)) * uv;
              } else {
                v = acc[t][i] * scale;
              }
              out[(size_t)(e * CAP + tokn) * N + row] = __float2bfloat16(v);
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

void et_launch(torch::Tensor B, torch::Tensor tok, torch::Tensor cnt, torch::Tensor A, torch::Tensor S,
               torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t K, int64_t tn, bool gated,
               int64_t grid, int64_t ks) {
  auto st = c10::cuda::getCurrentCUDAStream();
  TORCH_CHECK(K % (64 * ks) == 0 && N % 16 == 0, "expert_tiny: K must split into 64-wide chunks per warp");
#define L(TN, G, KS) et_gemm<TN, G, KS><<<grid, KS * 32, 0, st>>>( \
      (const __nv_bfloat16*)B.data_ptr(), tok.data_ptr<int>(), cnt.data_ptr<int>(), \
      (const uint4*)A.data_ptr(), (const uint32_t*)S.data_ptr(), gs.data_ptr<float>(), \
      (__nv_bfloat16*)out.data_ptr(), (int)CAP, (int)N, (int)K)
#define LK(TN, G) do { if (ks == 8) L(TN, G, 8); else if (ks == 2) L(TN, G, 2); else L(TN, G, 4); } while (0)
  if (gated) { if (tn == 1) LK(1, true); else if (tn == 2) LK(2, true); else LK(4, true); }
  else       { if (tn == 1) LK(1, false); else if (tn == 2) LK(2, false); else LK(4, false); }
#undef LK
#undef L
}
"""

_ET_MOD = None


def _et_ext():
    global _ET_MOD
    if _ET_MOD is None:
        _ET_MOD = load_inline(
            "okc_expert_tiny_v2" + ("_v3" if _ET_V3 else ""),
            cpp_sources="void et_launch(torch::Tensor B, torch::Tensor tok, torch::Tensor cnt, torch::Tensor A, "
                        "torch::Tensor S, torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t K, "
                        "int64_t tn, bool gated, int64_t grid, int64_t ks);",
            cuda_sources=_ET_CUDA, functions=["et_launch"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", f"-DET_V3={_ET_V3}"],
            verbose=False)
    return _ET_MOD


# ---------------------------------------------------------------- repack (once, untimed)
# lane l = 4g + q holds, per k16 step, a0..a7 = (row, kk): (g,2q) (g,2q+1) (g+8,2q) (g+8,2q+1)
# (g,2q+8) (g,2q+9) (g+8,2q+8) (g+8,2q+9); fragment register r = elements (a_2r, a_2r+1).
# v2: register r's (sign, e1, e0, m0) bits sit at _ET_V2_POS[r] (+16 for the high element).
_ET_V2_POS = [(15, 8, 7, 6), (12, 5, 4, 3), (14, 2, 1, 0), (13, 11, 10, 9)]
# v3 (lane-1031, one copy of the weights): the layout expert_bs1 and expert_wgs's E4M3 records decode with 4 shifts +
# 5 LOP3 per 8 weights. ET_V3 = 1 (default): expert_tiny_prepare packs A13 / A2 in v3 (st["layout"] = 3) and every
# reader of them (expert_tiny, expert_bs1, expert_grouped, expert_ws_small, expert_ws, expert_ps, expert_sk) compiles
# its v3 decode (-DET_V3=1); ET_V3=0 restores v2 everywhere. Same fragment values either way (bit-identical outputs).
_ET_V3 = int(os.environ.get("ET_V3", "1"))
_ET_V3_POS = [(15, 8, 7, 6), (13, 14, 5, 4), (9, 2, 1, 0), (3, 28, 27, 26)]
_ET_EAGER = 1  # 1: expert_tiny_prepare builds the et module eagerly (old behavior); 0 (moex/found): only on first use
_ET_POS = _V5_POS if _EB1_V5 else _ET_V3_POS if _ET_V3 else _ET_V2_POS
_ET_LAYOUT = 5 if _EB1_V5 else 3 if _ET_V3 else 2  # 5: only expert_bs1 reads A13 / A2


def _et_lane_index(device):
    ri, ki = [], []
    for l in range(32):
        g, q = l // 4, l % 4
        ri.append([g, g, g + 8, g + 8, g, g, g + 8, g + 8])
        ki.append([2 * q, 2 * q + 1, 2 * q, 2 * q + 1, 2 * q + 8, 2 * q + 9, 2 * q + 8, 2 * q + 9])
    return torch.tensor(ri, device=device), torch.tensor(ki, device=device)


def _et_pack_weights(w, pos=None):
    """uint8 [E, R, K/2] -> int32 [E, R/16, K/64, 32 lanes, 4 steps]: the same bits, bit-scattered (v2; pos: another
    per-register (sign, e1, e0, m0) bit table for the low element, the high element at +16 mod 32; default _ET_POS)."""
    pos = pos or _ET_POS
    E, R, K2 = w.shape
    K = 2 * K2
    ri, ki = _et_lane_index(w.device)
    out = torch.empty((E, R // 16, K // 64, 32, 4), dtype=torch.int32, device=w.device)
    for e in range(E):
        p = w[e]
        codes = torch.stack((p & 15, p >> 4), dim=-1).reshape(R // 16, 16, K // 64, 4, 16).permute(0, 2, 3, 1, 4)
        v = codes[:, :, :, ri, ki].to(torch.int64)  # [j, c, s, 32, 8]: elements a0..a7
        word = torch.zeros(v.shape[:-1], dtype=torch.int64, device=w.device)
        for el in range(8):
            r, half = el // 2, (el % 2) * 16
            c = v[..., el]
            pr = pos[r][el % 2] if isinstance(pos[r][0], tuple) else tuple((x + half) % 32 for x in pos[r])  # v5: explicit hi
            for b, ps in zip((3, 2, 1, 0), pr):  # sign, e1, e0, m0
                word |= ((c >> b) & 1) << ps
        word = word - (word >= 2 ** 31).to(torch.int64) * 2 ** 32
        out[e] = word.to(torch.int32).permute(0, 1, 3, 2)
    return out


def _et_pack_scales(sf):
    """e4m3 [E, R, K/16] -> uint8 [E, R/16, K/64, 16 rows, 4 groups] (one int32 per row)."""
    E, R, KG = sf.shape
    return sf.view(torch.uint8).reshape(E, R // 16, 16, KG // 4, 4).permute(0, 1, 3, 2, 4).contiguous()


def expert_tiny_supported(w13_sf, w2_sf):
    """The prmt scale trick needs normal, positive E4M3 block scales."""
    for sf in (w13_sf, w2_sf):
        b = sf.view(torch.uint8)
        if not (bool(((b & 0x80) == 0).all()) and bool(((b & 0x78) != 0).all())):
            return False
    return True


def expert_tiny_prepare(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w):
    """This GPU's experts (w13 uint8 [E, 2I, H/2] gate rows then up rows, w2 uint8 [E, H, I/2], E4M3 block
    scales per 16, FP32 global scales [E]) and the post-expert norm weight (applied as 1 + w).
    Serves expert_tiny and lib/expert_grouped.py (expert_grouped, expert_nvfp4)."""
    st = {"E": w13.shape[0], "I": w13.shape[1] // 2, "H": w2.shape[1], "layout": _ET_LAYOUT,
          "A13": _et_pack_weights(w13), "S13": _et_pack_scales(w13_sf), "gs13": w13_gs.float().contiguous(),
          "A2": _et_pack_weights(w2), "S2": _et_pack_scales(w2_sf), "gs2": w2_gs.float().contiguous(),
          "norm_w32": post_norm_w.float() + 1.0}
    if "expert_bs1_prepare" in globals() and expert_bs1_supported(st):  # bundled with lib/expert_bs1.py
        expert_bs1_prepare(st)
    if _ET_EAGER:
        _et_ext()
    return st


# ---------------------------------------------------------------- Triton glue
@triton.jit
def _et_route(ids_ptr, tok_ptr, cnt_ptr, pos_ptr, M8, CAP, NL: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    valid = offs < M8
    ids = tl.load(ids_ptr + offs, mask=valid, other=-1)
    hit = valid & (ids == e)
    p = tl.cumsum(hit.to(tl.int32), 0) - 1
    tl.store(tok_ptr + e * CAP + p, offs // 8, mask=hit)
    tl.store(pos_ptr + offs, e * CAP + p, mask=hit)
    if e == 0:
        tl.store(pos_ptr + offs, -1, mask=valid & ((ids < 0) | (ids >= NL)))
    tl.store(cnt_ptr + e, tl.sum(hit.to(tl.int32), 0))


@triton.jit
def _et_post(y_ptr, pos_ptr, wts_ptr, nw_ptr, out_ptr, H: tl.constexpr, EPS):
    t = tl.program_id(0)
    cols = tl.arange(0, H)
    nw = tl.load(nw_ptr + cols)
    acc = tl.zeros((H,), dtype=tl.float32)
    for s in range(8):
        p = tl.load(pos_ptr + t * 8 + s)
        if p >= 0:
            y = tl.load(y_ptr + p.to(tl.int64) * H + cols).to(tl.float32) * nw
            y = y.to(tl.bfloat16).to(tl.float32)
            r = tl.rsqrt(tl.sum(y * y, 0) / H + EPS)
            acc += tl.load(wts_ptr + t * 8 + s) * y * r
    tl.store(out_ptr + t * H + cols, acc.to(tl.bfloat16))


def _et_routes(local_ids, M, E):
    dev = local_ids.device
    tok = torch.empty((E, M), dtype=torch.int32, device=dev)
    cnt = torch.empty((E,), dtype=torch.int32, device=dev)
    pos = torch.empty((M * 8,), dtype=torch.int32, device=dev)
    _et_route[(E,)](local_ids, tok, cnt, pos, M * 8, M, NL=E, BLOCK=triton.next_power_of_2(M * 8), num_warps=4)
    return tok, cnt, pos


def expert_tiny(x, local_ids, weights, st, grid=792, tn=None, ks=None, eps=1e-8, **_unused):
    """x bf16 [T, H]; local_ids int32 [T, 8] (this GPU's expert index; -1 or >= E if not here); weights fp32
    [T, 8]. Returns bf16 [T, H] = sum over local slots of w * rmsnorm(expert(x) * (1 + post_norm_w)).
    Fastest at T = 1; for more tokens use lib/expert_grouped.py (expert_nvfp4 picks)."""
    M, H = x.shape
    I, E = st["I"], st["E"]
    assert E == 32, "the kernel's active-expert prefix is one warp wide"
    assert st.get("layout") != 5 or (M == 1 and "bs1" in st and ks is None and tn is None), "layout 5 (EB1_V5): only expert_bs1 reads A13 / A2"
    if M == 1 and "bs1" in st and ks is None and tn is None:  # lib/expert_bs1.py: 31 vs 40.5 us at moe bs1
        return expert_bs1(x, local_ids, weights, st, eps=eps)
    dev = x.device
    tok, cnt, pos = _et_routes(local_ids, M, E)
    tn = tn or (1 if M <= 8 else 2 if M <= 32 else 4)
    # 8 warps split K at 1 token (moe bs1 local judge, 6 fresh inputs: 40.5 vs 44.5 us with 4 warps)
    ks = ks or (8 if M == 1 else 4)
    ext = _et_ext()
    inter = torch.empty((E * M, I), dtype=torch.bfloat16, device=dev)
    ext.et_launch(x, tok, cnt, st["A13"], st["S13"], st["gs13"], inter, M, I, H, tn, True, grid, ks)
    y = torch.empty((E * M, H), dtype=torch.bfloat16, device=dev)
    ext.et_launch(inter, tok, cnt, st["A2"], st["S2"], st["gs2"], y, M, H, I, tn, False, grid, ks)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    _et_post[(M,)](y, pos, weights, st["norm_w32"], out, H=H, EPS=eps, num_warps=8)
    return out


def _et_selfcheck(fn, M=96, H=512, I=512, **kw):
    """Shared self-check: random NVFP4 experts vs an FP32 reference (rel L2 < 1.5e-2)."""
    import math
    torch.manual_seed(0)
    E = 32
    def rnd(rows, k):
        w = torch.randint(0, 256, (E, rows, k // 2), dtype=torch.uint8, device="cuda")
        sf = torch.exp2(7 + 0.4 * torch.randn(E, rows, k // 16, device="cuda")).clamp(8, 448).to(torch.float8_e4m3fn)
        return w, sf, torch.full((E,), 1 / math.sqrt(8.6 * 128 * 128 * k), device="cuda")
    w13, s13, g13 = rnd(2 * I, H)
    w2, s2, g2 = rnd(H, I)
    pw = 0.1 * torch.randn(H, device="cuda").to(torch.bfloat16)
    st = expert_tiny_prepare(w13, s13, g13, w2, s2, g2, pw)
    x = torch.randn(M, H, device="cuda").to(torch.bfloat16)
    ids = torch.stack([torch.randperm(64, device="cuda")[:8] for _ in range(M)]).int()  # half the slots elsewhere
    ids[: M // 2, 0] = 3  # a hot expert
    wts = torch.softmax(torch.randn(M, 8, device="cuda"), -1)
    out = fn(x, ids, wts, st, **kw).float()
    grid = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    def deq(p, sf, gs):
        c = torch.stack((p & 15, p >> 4), -1).flatten(-2).long()
        v = grid[c & 7] * torch.where(c >= 8, -1.0, 1.0)
        return (v.view(*v.shape[:-1], -1, 16) * (sf.float() * gs).unsqueeze(-1)).flatten(-2)
    ref = torch.zeros(M, H, device="cuda")
    for e in range(E):
        t, s = (ids == e).nonzero(as_tuple=True)
        if len(t) == 0:
            continue
        h = x[t].float() @ deq(w13[e], s13[e], g13[e]).T
        y = (torch.nn.functional.silu(h[:, :I]) * h[:, I:]) @ deq(w2[e], s2[e], g2[e]).T
        y = y * (1 + pw.float())
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8)
        ref.index_add_(0, t, y * wts[t, s].unsqueeze(1))
    err = float((out - ref).norm() / ref.norm())
    print(f"{fn.__name__} self-check M={M} {kw}: rel L2 {err:.2e}", flush=True)
    assert err < 1.5e-2
    return err


if __name__ == "__main__" and __file__.endswith("expert_tiny.py"):  # self-check on a GPU: python lib/expert_tiny.py
    for m in (1, 5, 40):
        _et_selfcheck(expert_tiny, M=m)
# ---- end lib/expert_tiny.py ----
import os

import torch
from torch.utils.cpp_extension import load_inline

if "KTRACE_CUDA" not in globals():  # run from lib/ unbundled: import it
    from ktrace import KTRACE_CUDA, kt_enabled  # noqa: F401


def _ews_wgmma_asm(n, sd=False):
    """wgmma m64nNk16 register-A asm body. sd=False (shared with lib/expert_wgs, expert_rr): scale-d 1; sd=True: the
    caller's `int sd` (expert_ws's EWS_SCD wrappers)."""
    nacc = n // 2
    regs = ", ".join(f"%{i}" for i in range(nacc))
    a = ", ".join(f"%{nacc + i}" for i in range(4))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nacc))
    return (f'asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nacc + 5}, 0;\\n'
            f'wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{{a}}}, %{nacc + 4}, p, 1, 1, 0;\\n}}\\n"'
            f' : {outs} : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"({"sd" if sd else 1}));')


# weight blocks per warp for tiles of <= 32 / <= 64 / <= 128 routes (larger tiles: 1)
EWS_MODES = [(1, 1, 1), (4, 4, 2), (4, 4, 2, 1), (4, 4, 2, 2)]  # optional 4th: FINE 1 = also wgmma N 208 / 112, 2 = every multiple of 16 (lane-1024 red-team #1)
EWS_MODE = 1
EWS_ORDER = 0
EWS_PDL = 1
def _ews_modes_src():
    out = []
    for i, md in enumerate(EWS_MODES):
        b32, b64, b128 = md[:3]
        fine = md[3] if len(md) > 3 else 0
        out.append(f"if (mode == {i}) {{ if (gated) go(ewv_gemm<true, 2, {b32}, {b64}, {b128}, {fine}>); "
                   f"else go(ewv_gemm<false, 2, {b32}, {b64}, {b128}, {fine}>); return; }}")
    return "\n  ".join(out) + '\n  TORCH_CHECK(false, "expert_ws: bad mode");'


_EWS_CUDA = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
#define DEV __device__ __forceinline__
KTRACE_SRC
DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
DEV void keep(const uint32_t* a) { asm volatile("" :: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3])); }
DEV void fence_acc(float* d) {
#pragma unroll
  for (int i = 0; i < 64; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
DEV void mbar_init(uint32_t bar, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(n)); }
DEV void mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_inval(uint32_t bar) { asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(bar) : "memory"); }
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory"); }
DEV bool mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok;
}
DEV void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
               :: "r"(bar), "r"(parity) : "memory");
}
DEV void tma2(uint32_t dst, const CUtensorMap* m, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(dst), "l"((uint64_t)m), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV void tma3(uint32_t dst, const CUtensorMap* m, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"
               :: "r"(dst), "l"((uint64_t)m), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
#ifndef EWS_L2EF  // 1: weight / scale TMA loads of a partial tile (< 256 routes: its expert's last tile) carry an L2
#define EWS_L2EF 0  // evict_first hint (their last use), so they do not push out the weights of an expert with tiles to come
#endif               // 2 (lab): full tiles' loads evict_last (an expert's later tiles reuse them)
DEV void tma3h(uint32_t dst, const CUtensorMap* m, int c0, int c1, int c2, uint32_t bar, uint64_t pol) {  // + L2 cache hint
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
               :: "r"(dst), "l"((uint64_t)m), "r"(c0), "r"(c1), "r"(c2), "r"(bar), "l"(pol) : "memory");
}
DEV uint64_t l2_policy(bool first) {  // evict_first (last use of these bytes) or evict_normal (EWS_L2EF 2: evict_last)
  uint64_t p;
  if (first) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  else if (EWS_L2EF == 2) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  else asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
DEV uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
DEV uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}
DEV uint32_t hm(uint32_t a, __nv_bfloat162 s) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), s);
  return *reinterpret_cast<uint32_t*>(&r);
}
// v2 bit-scattered word -> the 4 A-fragment registers (e2m1 * scale * 2^-26, exact); sg: row g, sg8: row g+8.
#ifndef ET_V3
#define ET_V3 0
#endif
#ifndef EWS_RELF  // prefill lane Oct 25: GEMM1 -> GEMM2 tile counter by one release (paired MoE -0.4..-0.7%, bit-identical)
#define EWS_RELF 1
#endif
#ifndef EWS_SPLIT  // 1: GEMM2 items flagged by the routing scan run half of K each; last arriver adds the fp32 halves
#define EWS_SPLIT 1
#endif
#ifndef EWS_SPLITK  // pieces per split GEMM2 item (2: K halves; 4: K quarters); piece index in item bits 5-6, nb in 0-4
#define EWS_SPLITK 2
#endif
#ifndef EWS_EIDX  // 1: GEMM2 epilogue loads its route rows' output indices into smem once (one parallel load) instead of
#define EWS_EIDX 1  // a dependent global load per 16-byte store batch in the scatter loop
#endif
#ifndef EWS_G2NOIDX  // 1: GEMM2 producer rows are row0 + r (sorted positions) with no sorted[] load: every sorted entry
#define EWS_G2NOIDX 1  // is a local route index (< num_valid), so the load only re-checked validity
#endif
#ifndef EWS_PFTM  // 1: thread 0 prefetches the 6 weight / scale tensor maps at kernel entry (prefetch.tensormap)
#define EWS_PFTM 0
#endif
#ifndef EWS_SCD  // 1: first k-step wgmma with scale-d 0 instead of zeroing the accumulators
#define EWS_SCD 0
#endif
#ifndef EWS_LOOP  // k > 0: grid = ceil(grid bound / k); CTA b runs items b + i * gridDim.x (i < k, unrolled; EWS_ROLL: any i)
#define EWS_LOOP 0
#endif
#ifndef EWS_ROLL
#define EWS_ROLL 0
#endif
#ifndef EWS_TINY  // 1: mode-2 tiles of <= 8 / 16 / 24 routes run wgmma N 8 / 16 / 24 instead of 32 (same items, same blocks)
#define EWS_TINY 1
#endif
#ifndef EWS_N64NB1  // 1: the N 64 x 4-block instance single-buffers its A fragments (its NB 2 build spills in the mainloop)
#define EWS_N64NB1 1
#endif
#ifndef EWS_KK2  // 1: wgmma N <= 32, NBLK > 1, NB 4 instances (EWS_SMALLNB=4) fence / commit / wait once per 2 k16 steps
#define EWS_KK2 0
#endif
#ifndef EWS_SMALLNB  // k > 0: instances with wgmma N <= 32 keep k A-fragment groups in flight (wait_group k - 1) instead of 2
#define EWS_SMALLNB 0
#endif
#ifndef EWS_ORC  // lab-only oracles (WRONG results): N <= 32: 1 skip decode, 2 skip wgmma; every class: 4 decode 1 of 4 k16 steps, 8 skip wgmma
#define EWS_ORC 0
#endif
#ifndef EWS_LOOPG1  // 1: EWS_LOOP applies to GEMM1 (gated) only; GEMM2 keeps one item per CTA (and its split instances)
#define EWS_LOOPG1 0
#endif
#ifndef EWS_PREG  // register split, producer WG / consumer WGs: 128 PREG + 256 CREG <= 65536
#define EWS_PREG 80
#endif
#ifndef EWS_CREG
#define EWS_CREG 208
#endif
#ifndef EWS_CHAIN  // 1: persistent CTAs (grid = SMs), static stride over class-sorted items (scan order 1), each role a
#define EWS_CHAIN 0  // fall-through chain of per-class loops (one register-A instance per back-edge: R1 of
#endif               // lab/research/ptxas-wgmma-loops.md); ring + phases continue across a class's items, the producer
                     // runs ahead into item j+1 while consumers finish j (staging stages gated by an epilogue barrier)
#ifndef EWS_CHAINBG
#define EWS_CHAINBG 0
#endif
#ifndef EWS_CTICK  // EWS_CHAIN: 1 = producer thread 0 claims items by ticket (gridDim.x + atomicAdd; GEMM1 nitems[2],
#define EWS_CTICK 1  // GEMM2 ctl[0], both zeroed by the routing) and publishes each id through a 4-slot smem ring with
#endif               // its own mbarriers; 0 = static stride. Tickets increase, so a CTA's widths still never go back up.
#if EWS_CHAIN  // smem past the barriers (16 full + 16 empty + epilogue-done): the ring may own the end of PIPE
#define EWS_SIDX_OFF (PIPE + 512)
#define EWS_FLAG_OFF (PIPE + 2560)
#else
#define EWS_SIDX_OFF (PIPE - 2048)
#define EWS_FLAG_OFF (PIPE - 16)
#endif
#if EWS_LOOP  // KTRACE rows are per CTA: exact only while each CTA runs one item (the bounded grids)
#define EWS_LOOP_ON 1
#else
#define EWS_LOOP_ON 0
#endif
DEV void frag(uint32_t q, __nv_bfloat162 sg, __nv_bfloat162 sg8, uint32_t* a) {
  if (ET_V3) {  // v3 layout (lib/expert_tiny.py _ET_V3_POS): 4 shifts + 5 LOP3 per 8 weights, same values
    const uint32_t t2 = q << 2, t6 = q << 6, r6 = q >> 6, r12 = __funnelshift_l(q, q, 12);
    a[0] = hm(q & 0x81C081C0u, sg); a[1] = hm((t2 & 0x80C080C0u) | (r6 & 0x01000100u), sg8);
    a[2] = hm(t6 & 0x81C081C0u, sg); a[3] = hm(r12 & 0x81C081C0u, sg8);
    return;
  }
  a[0] = hm(q & 0x81C081C0u, sg);
  a[1] = hm((q << 3) & 0x81C081C0u, sg8);
  a[2] = hm(((q << 6) & 0x01C001C0u) | ((q << 1) & 0x80008000u), sg);
  a[3] = hm(((q >> 3) & 0x01C001C0u) | ((q << 2) & 0x80008000u), sg8);
}
DEV void wgmma256(float* d, const uint32_t* a, uint64_t desc, int sd) {
  WGMMA256
}
DEV void wgmma240(float* d, const uint32_t* a, uint64_t desc, int sd) {
  WGMMA240
}
DEV void wgmma224(float* d, const uint32_t* a, uint64_t desc, int sd) {
  WGMMA224
}
DEV void wgmma208(float* d, const uint32_t* a, uint64_t desc, int sd) {
  WGMMA208
}
DEV void wgmma192(float* d, const uint32_t* a, uint64_t desc, int sd) {
  WGMMA192
}
DEV void wgmma176(float* d, const uint32_t* a, uint64_t desc, int sd) {
  WGMMA176
}
DEV void wgmma160(float* d, const uint32_t* a, uint64_t desc, int sd) {
  WGMMA160
}
DEV void wgmma144(float* d, const uint32_t* a, uint64_t desc, int sd) {
  WGMMA144
}
DEV void wgmma128(float* d, const uint32_t* a, uint64_t desc, int sd) {
  WGMMA128
}
DEV void wgmma112(float* d, const uint32_t* a, uint64_t desc, int sd) {
  WGMMA112
}
DEV void wgmma96(float* d, const uint32_t* a, uint64_t desc, int sd) {
  WGMMA96
}
DEV void wgmma80(float* d, const uint32_t* a, uint64_t desc, int sd) {
  WGMMA80
}
DEV void wgmma64(float* d, const uint32_t* a, uint64_t desc, int sd) {
  WGMMA64
}
DEV void wgmma48(float* d, const uint32_t* a, uint64_t desc, int sd) {
  WGMMA48
}
DEV void wgmma32(float* d, const uint32_t* a, uint64_t desc, int sd) {
  WGMMA32
}
DEV void wgmma24(float* d, const uint32_t* a, uint64_t desc, int sd) {
  WGMMA24
}
DEV void wgmma16(float* d, const uint32_t* a, uint64_t desc, int sd) {
  WGMMA16
}
DEV void wgmma8(float* d, const uint32_t* a, uint64_t desc, int sd) {
  WGMMA8
}
template <int NN> DEV void wgmma(float* d, const uint32_t* a, uint64_t desc, int sd) {
  if (NN == 256) wgmma256(d, a, desc, sd); else if (NN == 240) wgmma240(d, a, desc, sd); else if (NN == 224) wgmma224(d, a, desc, sd); else if (NN == 208) wgmma208(d, a, desc, sd); else if (NN == 192) wgmma192(d, a, desc, sd); else if (NN == 176) wgmma176(d, a, desc, sd); else if (NN == 160) wgmma160(d, a, desc, sd); else if (NN == 144) wgmma144(d, a, desc, sd); else if (NN == 128) wgmma128(d, a, desc, sd); else if (NN == 112) wgmma112(d, a, desc, sd); else if (NN == 96) wgmma96(d, a, desc, sd); else if (NN == 80) wgmma80(d, a, desc, sd); else if (NN == 64) wgmma64(d, a, desc, sd); else if (NN == 48) wgmma48(d, a, desc, sd); else if (NN == 32) wgmma32(d, a, desc, sd); else if (NN == 24) wgmma24(d, a, desc, sd); else if (NN == 16) wgmma16(d, a, desc, sd); else if (NN == 8) wgmma8(d, a, desc, sd);
}
DEV uint64_t bdesc(uint32_t addr) {  // K-major, 128B swizzle, SBO 1024
  return (uint64_t)((addr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
DEV uint32_t word(uint4 w, int k) { return k == 0 ? w.x : k == 1 ? w.y : k == 2 ? w.z : w.w; }
DEV __nv_bfloat162 dup(uint2 s, int k) {
  uint32_t x = k < 2 ? s.x : s.y;
  __nv_bfloat162 b = *reinterpret_cast<__nv_bfloat162*>(&x);
  return (k & 1) ? __high2bfloat162(b) : __low2bfloat162(b);
}

constexpr int BM = 256;           // routes per tile (sorted, compact per expert)
constexpr int PIPE = 192 * 1024;  // pipeline smem; barriers follow
// A CTA = 2 consumer WGs x NBLK blocks of 64 weight rows x NN routes. NBLK > 1 only for small tiles: more independent
// decode -> wgmma chains per warp (a lone 64-row block at N <= 64 waits on its own decode latency).
template <int NN, int NBLK> struct Geo {
  static constexpr int XS = NN * 128;            // activation rows x 64 bf16 (128B swizzle)
  static constexpr int WSZ = 8 * 512 * NBLK;     // weights: [2 WGs][NBLK][4 warps][32 lanes x 16 B]
  static constexpr int SSZ = 8 * 128 * NBLK;     // scales:  [2 WGs][NBLK][4 warps][16 rows x 8 B]
  static constexpr int STAGE = XS + WSZ + SSZ;   // multiple of 1024
  static constexpr int S0 = PIPE / STAGE;
  static constexpr int STAGES = S0 > 16 ? 16 : S0;
};
// weight blocks per warp by tile size (host + device; must match the template dispatch in ewv_gemm)
__host__ __device__ inline int nblk_of(int n, int b32, int b64, int b128) {
  return n > 128 ? 1 : n > 64 ? b128 : n > 32 ? b64 : b32;
}

template <int N> DEV void fence_accn(float* d) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
DEV void cp16(uint32_t dst, const void* src, uint32_t n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
DEV void cp_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(bar) : "memory"); }

DEV int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}

struct Args {
  const __nv_bfloat16* X;  // GEMM1: activations by token; GEMM2: hs by sorted row
  const int* sorted; float gsc; int row0, e, jw0, jw1, NK, K, num_valid, a_div, nval;  // a_div 0: row = sorted position
  unsigned long long* trace;
  int* done;  // PDL GEMM1 -> GEMM2: per-tile count of finished GEMM1 items (null: off)
  int tile;
  int kc0, half, slot;  // EWS_SPLIT: first k-step, K half (0/1) and partial slot of a split GEMM2 item
#if EWS_XTMA
  const CUtensorMap* tmx;  // activation tensor map (sorted rows)
#endif
};
#ifndef EWS_XTMA  // EWS_CHAIN, N 256 class: the activation tile (sorted rows row0.., contiguous) by one 2D TMA per stage
#define EWS_XTMA 0  // instead of 2048 cp.async per stage (the chain's mainloop is producer-bound: EWS_ORC 16 oracle, s12).
#endif              // 1: GEMM2 (h is in sorted order); 2: GEMM1 too (the host gathers x into sorted order: ews_xgather)
#ifndef EWS_AEPI  // EWS_CHAIN: 1 = consumers only stage the output tile (see AePend / aepi_store below)
#define EWS_AEPI 0
#endif
template <bool GATED, int NN> __host__ __device__ constexpr bool ews_xt() { return EWS_XTMA && NN == 256 && (!GATED || EWS_XTMA >= 2); }
// EWS_AEPI 1: only the TMA-fed classes (a cp.async-fed producer has no slack: N256 GEMM1 main +2.3 us, s12); 4: every class
template <bool GATED, int NN> __host__ __device__ constexpr bool ews_ae() { return EWS_AEPI == 4 || (EWS_AEPI == 1 && ews_xt<GATED, NN>()); }
// EWS_CHAIN: ring position carried across one class's items (per thread, both roles; n / eph / ne producer only)
struct Ring { int st, n; uint32_t ph, eph; bool ne; int w; };  // w: EWS_ROTW staging window (first stage) of the last item
#ifndef EWS_AEPI  // EWS_CHAIN: 1 = consumers only stage the output tile, record it (AePend) and arrive the epilogue barrier;
#define EWS_AEPI 0  // the PRODUCER warpgroup copies staging -> global (and releases GEMM1's tile counter) at the point it
#endif              // used to wait for the epilogue, so consumers start the next item's MMA ~1.3-2 us earlier (s12)
#ifndef EWS_STANH  // 1: GEMM1 SiLU as x * (0.5 + 0.5 tanh(x / 2)): one MUFU per output instead of ex2 + rcp (approx: |err| <=
#define EWS_STANH 0  // ~2^-12 |x|, below bf16 rounding of the product)
#endif
struct AePend { __nv_bfloat16* out; int* done; const int* sorted; int N, n0, row0, n, tile; };
#define EWS_PEND_OFF (EWS_FLAG_OFF + 16)
// EWS_AEPI: producer side of the epilogue (all 128 producer threads, after the epilogue barrier's wait): staged tile ->
// global rows, then (GEMM1) one release of the tile's done counter. ROTW 0: the staging tile is at the ring's start.
#ifndef EWS_AEPI_NI  // 1: aepi_store out of line (keeps its address math out of the producer loop's registers)
#define EWS_AEPI_NI 0
#endif
template <bool GATED, int NN, int NBLK>
__device__ __forceinline__ void aepi_copy(uint8_t* smem, int p) {
  constexpr int OC = (GATED ? 64 : 128) * NBLK, LD = OC + 8, CPR = OC / 8, RPP = 128 / CPR;  // rows per pass
  const AePend* pd = (const AePend*)(smem + EWS_PEND_OFF);
  const int n = pd->n, N = pd->N, row0 = pd->row0, ch = p % CPR;
  __nv_bfloat16* out = pd->out + pd->n0 + ch * 8;
  const char* src = (const char*)smem + ch * 16;
  const int* sidx = (const int*)(smem + EWS_SIDX_OFF);
#pragma unroll 2
  for (int row = p / CPR; row < n; row += RPP) {
    const int r = GATED ? row0 + row : (EWS_EIDX ? sidx[row] : pd->sorted[row0 + row]);
    *(uint4*)(out + (size_t)r * N) = *(const uint4*)(src + row * (LD * 2));
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // staging reads before the ring's async refills
  asm volatile("bar.sync 3, 128;\n" ::: "memory");
  if (GATED && p == 0 && pd->done)
    asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(pd->done + pd->tile) : "memory");
}
template <bool GATED, int NN, int NBLK> __device__ __noinline__ void aepi_store_ni(uint8_t* smem, int p) {
  aepi_copy<GATED, NN, NBLK>(smem, p);
}
template <bool GATED, int NN, int NBLK> DEV void aepi_store(uint8_t* smem, int p) {
  if constexpr (EWS_AEPI_NI) aepi_store_ni<GATED, NN, NBLK>(smem, p); else aepi_copy<GATED, NN, NBLK>(smem, p);
}
#ifndef EWS_ROTW  // EWS_CHAIN: 1 = the epilogue stages through the SST ring stages the producer reaches LAST from the item's
#define EWS_ROTW 0  // end position (window [st - SST, st), else the top window) instead of fixed stages [0, SST): the producer
#endif              // runs further into the next item before it must wait for the epilogue (N256 GEMM1: 1.2 -> 2.8 free stages)
template <int STAGES, int SST> DEV int ews_win(int st) { return EWS_ROTW ? (st >= SST ? st - SST : STAGES - SST) : 0; }
DEV void ews_bars_init(uint32_t full0, uint32_t empty0, bool inval) {
  for (int j = 0; j < 16; ++j) {
    if (inval) { mbar_inval(full0 + 8 * j); mbar_inval(empty0 + 8 * j); }
    mbar_init(full0 + 8 * j, 129); mbar_init(empty0 + 8 * j, 8);
  }
  if (inval) mbar_inval(empty0 + 128);
  mbar_init(empty0 + 128, 1);  // epilogue done (staging smem free), one arrival per item
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

// Producer warpgroup: 8 lanes per activation row (16 B each, 128B swizzle), 16 rows per warpgroup pass; thread 0
// also loads the weights and scales by TMA. One full barrier per stage: 128 cp.async arrivals + 1 expect_tx arrival.
template <int NN, int NBLK, bool SPLIT, bool GATED, bool CONT = false, int SST = 0>
DEV void producer(const Args& a, const CUtensorMap* tmW, const CUtensorMap* tmS, uint32_t sbase, uint32_t full0,
                  uint32_t empty0, int p, Ring* rg = nullptr, uint8_t* smem = nullptr) {
  using G = Geo<NN, NBLK>;
  static_assert(!(CONT && ews_ae<GATED, NN>() && EWS_ROTW), "expert_ws: EWS_AEPI stages at the ring's start (EWS_ROTW 0)");
  constexpr int RP = (NN + 15) / 16;  // rows per thread (N 8 / 24: the last pass covers 8 rows)
  const int ch = p & 7, r0 = p >> 3;
  // All index loads in flight at once, then a shift: the earlier branchy load -> divide form compiled into 16
  // serialized L2 round trips (~5 us of every GEMM1 block's 8 us prologue; ktrace marks, Oct 24).
  int rows[RP], tk[RP];
#pragma unroll
  for (int i = 0; i < RP; ++i) {
    const int r = r0 + 16 * i;
    tk[i] = (EWS_G2NOIDX && !GATED) ? 0 : __ldg(a.sorted + a.row0 + (r < a.nval ? r : 0));
  }
  const int sh = __ffs(a.a_div) - 1;  // a_div: 0 (row = sorted position) or top_k, a power of two
#pragma unroll
  for (int i = 0; i < RP; ++i) {
    const int r = r0 + 16 * i;
    const int tok = r < a.nval ? tk[i] : a.num_valid;
    rows[i] = tok < a.num_valid ? (a.a_div ? tok >> sh : a.row0 + r) : -1;
  }
  const __nv_bfloat16* xb = a.X + ch * 8;
  const uint32_t swz = ((ch ^ (r0 & 7)) << 4) + r0 * 128;  // r0 + 16 i keeps (r & 7) = (r0 & 7)
  int st = 0;
  uint32_t ph = 0;
  bool ne = false;  // CONT: the previous item's epilogue may still use the staging stages [0, SST)
  if constexpr (CONT) { st = rg->st; ph = rg->ph; ne = rg->ne; }
  const int kc0 = SPLIT ? a.kc0 : 0;
  const uint64_t pol = EWS_L2EF ? l2_policy(a.nval < 256) : 0;  // EWS_L2EF: a partial tile is its expert's last
  uint32_t ro[CONT ? RP : 1], vm = 0;  // CONT: byte offset of each row's first chunk (< 4 GB: rows x K x 2) + valid mask
  const char* xc = (const char*)xb;
  if constexpr (CONT) {
#pragma unroll
    for (int i = 0; i < RP; ++i) {
      ro[i] = (uint32_t)(rows[i] < 0 ? 0 : rows[i]) * (uint32_t)(a.K * 2) + (uint32_t)kc0 * 128u;
      vm |= (rows[i] >= 0 ? 1u : 0u) << i;
    }
  }
  for (int c = 0; c < a.NK; ++c) {
    if (CONT ? (rg->n + c >= G::STAGES) : (c >= G::STAGES)) mbar_wait(empty0 + 8 * st, ph ^ 1);
    if constexpr (CONT) {
      if (ne && (unsigned)(st - rg->w) < (unsigned)SST) {
        mbar_wait(empty0 + 128, rg->eph); ne = false;
        if constexpr (ews_ae<GATED, NN>()) aepi_store<GATED, NN, NBLK>(smem, p);
      }
    }
    const uint32_t b = sbase + st * G::STAGE, bar = full0 + 8 * st;
    constexpr bool XT = CONT && ews_xt<GATED, NN>();  // rows past nval: other tiles' rows (unused columns)
    if (p == 0) {
      mbar_expect(bar, G::WSZ + G::SSZ + (XT ? G::XS : 0));
#if EWS_XTMA
      if constexpr (XT) tma2(b, a.tmx, (c + kc0) * 64, a.row0, bar);
#endif
      if constexpr (EWS_L2EF) {
        tma3h(b + G::XS, tmW, 0, c + kc0, a.jw0, bar, pol);
        tma3h(b + G::XS + G::WSZ / 2, tmW, 0, c + kc0, a.jw1, bar, pol);
        tma3h(b + G::XS + G::WSZ, tmS, 0, c + kc0, a.jw0, bar, pol);
        tma3h(b + G::XS + G::WSZ + G::SSZ / 2, tmS, 0, c + kc0, a.jw1, bar, pol);
      } else {
      tma3(b + G::XS, tmW, 0, c + kc0, a.jw0, bar);
      tma3(b + G::XS + G::WSZ / 2, tmW, 0, c + kc0, a.jw1, bar);
      tma3(b + G::XS + G::WSZ, tmS, 0, c + kc0, a.jw0, bar);
      tma3(b + G::XS + G::WSZ + G::SSZ / 2, tmS, 0, c + kc0, a.jw1, bar);
      }
    }
    if (XT || (CONT && (EWS_ORC & 16)) || (CONT && (EWS_ORC & 32) && (c & 1))) {  // XT: TMA above; lab oracles: 16 no
      // activation copies, 32 copies on even k-stages only (half the activation bytes: a 2-CTA multicast pair's bound) (wrong results): no activation copies (producer-bound test)
    } else if constexpr (CONT) {  // hoisted per-item byte offsets: one add per row per stage (the chain's live loop state
#pragma unroll                // otherwise makes ptxas rebuild 16 64-bit row addresses every stage: +40 instrs, starved MMA)
      for (int i = 0; i < RP; ++i) {
        if (NN % 16 && r0 + 16 * i >= NN) continue;
        cp16(b + swz + i * 16 * 128, xc + ro[i] + c * 128, (vm >> i) & 1 ? 16 : 0);
      }
    } else {
#pragma unroll
    for (int i = 0; i < RP; ++i) {
      if (NN % 16 && r0 + 16 * i >= NN) continue;  // no such B row (wgmma N 8 / 24)
      const int row = rows[i];
      cp16(b + swz + i * 16 * 128, xb + (size_t)(row < 0 ? 0 : row) * a.K + (c + kc0) * 64, row < 0 ? 0 : 16);
    }
    }
    cp_arrive(bar);
    if (c == 0) KT_MARK_IF(a.trace, 4, p == 0);  // mark 4: first stage's loads issued (index loads returned)
    if (++st == G::STAGES) { st = 0; ph ^= 1; }
  }
  if constexpr (CONT) {  // keep the epilogue barrier's phases in step: never more than one item behind
    if (ne) {
      mbar_wait(empty0 + 128, rg->eph);
      if constexpr (ews_ae<GATED, NN>()) aepi_store<GATED, NN, NBLK>(smem, p);
    }
    if (rg->ne) rg->eph ^= 1;
    rg->st = st; rg->ph = ph; rg->n += a.NK; rg->ne = true; rg->w = ews_win<G::STAGES, SST>(st);
  }
}

// acc[k * NN/2 + 4 jn + i]: weight row 64 k + 16 v + g + 8 (i >> 1) of this WG's NBLK x 64 rows, route 8 jn + 2 q + (i & 1)
template <int NN, int NBLK, int NB, bool CONT = false>
DEV void consumer(float* acc, uint32_t sbase, uint32_t full0, uint32_t empty0, int lane, int g, int NK, uint32_t wo,
                     uint32_t so, Ring* rg = nullptr) {
  using G = Geo<NN, NBLK>;
  constexpr int AC = NN / 2;
  static_assert(4 % NB == 0, "expert_ws: fragment groups index kk % NB (4 k16 steps per stage)");
  constexpr bool K2 = EWS_KK2 && NB == 4 && NBLK > 1 && NN <= 32;  // template-time choice (needs EWS_SMALLNB 4)
  uint32_t fa[NB][NBLK][4];
  uint4 w[NBLK];
  uint2 s0[NBLK], s8[NBLK];
  const uint32_t wso = G::XS + wo, sso = G::XS + so + g * 8;
  int st = 0;
  uint32_t ph = 0;
  if constexpr (CONT) { st = rg->st; ph = rg->ph; }
  const uint32_t b0 = sbase + st * G::STAGE;
  mbar_wait(full0 + 8 * st, ph);
#pragma unroll
  for (int k = 0; k < NBLK; ++k) {
    w[k] = lds128(b0 + wso + k * 2048);
    s0[k] = lds64(b0 + sso + k * 512);
    s8[k] = lds64(b0 + sso + k * 512 + 64);
  }
#pragma unroll 1
  for (int s = 0; s < NK; ++s) {
    if (s >= 2 && lane == 0)
      mbar_arrive(empty0 + 8 * (CONT ? (st + G::STAGES - 2) % G::STAGES : (s - 2) % G::STAGES));
    const uint32_t b = sbase + st * G::STAGE;
    const int nst = st + 1 == G::STAGES ? 0 : st + 1;
    const uint32_t nph = st + 1 == G::STAGES ? ph ^ 1 : ph;
    const uint32_t nb = sbase + nst * G::STAGE;
    uint4 wn[NBLK];
    uint2 s0n[NBLK], s8n[NBLK];
    if constexpr (K2) {  // EWS_KK2: two k16 steps per wgmma fence / commit / wait (half the warpgroup syncs per stage)
#pragma unroll
      for (int kp = 0; kp < 4; kp += 2) {
#pragma unroll
        for (int k = 0; k < NBLK; ++k) {
          frag(word(w[k], kp), dup(s0[k], kp), dup(s8[k], kp), fa[kp][k]);
          frag(word(w[k], kp + 1), dup(s0[k], kp + 1), dup(s8[k], kp + 1), fa[kp + 1][k]);
        }
        wg_fence();
        fence_accn<NBLK * AC>(acc);
        const uint64_t d0 = bdesc(b + kp * 32), d1 = bdesc(b + (kp + 1) * 32);
        const int sd = (EWS_SCD && kp == 0) ? (s > 0) : 1;
#pragma unroll
        for (int k = 0; k < NBLK; ++k) wgmma<NN>(acc + k * AC, fa[kp][k], d0, sd);
#pragma unroll
        for (int k = 0; k < NBLK; ++k) wgmma<NN>(acc + k * AC, fa[kp + 1][k], d1, 1);
        wg_commit();
        if (kp == 2) {
          if (s + 1 < NK) mbar_wait(full0 + 8 * nst, nph);
#pragma unroll
          for (int k = 0; k < NBLK; ++k) {
            wn[k] = lds128(nb + wso + k * 2048);
            s0n[k] = lds64(nb + sso + k * 512);
            s8n[k] = lds64(nb + sso + k * 512 + 64);
          }
        }
        wg_wait<1>();
        fence_accn<NBLK * AC>(acc);
#pragma unroll
        for (int k = 0; k < NBLK; ++k) { keep(fa[(kp + 2) % 4][k]); keep(fa[(kp + 3) % 4][k]); }
      }
    } else {
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
      for (int k = 0; k < NBLK; ++k) {
        if ((EWS_ORC & 1) && NN <= 32) {  // lab oracle (wrong results): no decode on small-N instances
          const uint32_t q = word(w[k], kk); fa[kk % NB][k][0] = q; fa[kk % NB][k][1] = q ^ 1; fa[kk % NB][k][2] = q ^ 2; fa[kk % NB][k][3] = q ^ 3;
        } else if ((EWS_ORC & 4) && kk > 0) {  // lab oracle (wrong results), every class: decode once per stage, reuse
          if (kk % NB) {                       // kk 0's real fragment for kk 1..3 (MMA work and operand values unchanged)
#pragma unroll
            for (int i = 0; i < 4; ++i) fa[kk % NB][k][i] = fa[0][k][i];
          }
        } else frag(word(w[k], kk), dup(s0[k], kk), dup(s8[k], kk), fa[kk % NB][k]);
      }
      wg_fence();
      fence_accn<NBLK * AC>(acc);
      const uint64_t d = bdesc(b + kk * 32);
      const int sd = (EWS_SCD && kk == 0) ? (s > 0) : 1;  // EWS_SCD: scale-d 0 on the first k-step (no acc init)
#pragma unroll
      for (int k = 0; k < NBLK; ++k) {
        if (((EWS_ORC & 2) && NN <= 32) || (EWS_ORC & 8)) keep(fa[kk % NB][k]);  // lab oracle: no MMA (8: every class)
        else wgmma<NN>(acc + k * AC, fa[kk % NB][k], d, sd);
      }
      wg_commit();
      if (kk == 3) {
        if (s + 1 < NK) mbar_wait(full0 + 8 * nst, nph);
#pragma unroll
        for (int k = 0; k < NBLK; ++k) {  // (last step: harmless re-read of a landed stage)
          wn[k] = lds128(nb + wso + k * 2048);
          s0n[k] = lds64(nb + sso + k * 512);
          s8n[k] = lds64(nb + sso + k * 512 + 64);
        }
      }
      wg_wait<NB - 1>();
      fence_accn<NBLK * AC>(acc);
#pragma unroll
      for (int k = 0; k < NBLK; ++k) keep(fa[(kk + 1) % NB][k]);
    }
    }
#pragma unroll
    for (int k = 0; k < NBLK; ++k) { w[k] = wn[k]; s0[k] = s0n[k]; s8[k] = s8n[k]; }
    st = nst; ph = nph;
  }
  wg_wait<0>();
  fence_accn<NBLK * AC>(acc);
#pragma unroll
  for (int i = 0; i < NB; ++i)
#pragma unroll
    for (int k = 0; k < NBLK; ++k) keep(fa[i][k]);
  if constexpr (CONT) {  // release this item's last two stages (the one-item build never reuses them)
    if (lane == 0) {
      if (NK >= 2) mbar_arrive(empty0 + 8 * ((st + G::STAGES - 2) % G::STAGES));
      mbar_arrive(empty0 + 8 * ((st + G::STAGES - 1) % G::STAGES));
    }
    rg->st = st; rg->ph = ph;
  }
}

template <bool GATED, int NN, int NBLK, bool AE = false>
DEV void epilogue(float* acc, uint8_t* smem, const Args& a, __nv_bfloat16* out, int N, int n0, int nvalid, int t,
                  int wg, int v, int g, int q4, int soff = 0) {
  constexpr int AC = NN / 2;
  constexpr int OC = (GATED ? 64 : 128) * NBLK;  // output columns of this CTA
  constexpr int LD = OC + 8;
  __nv_bfloat16* ost = (__nv_bfloat16*)(smem + soff);  // staging tile (EWS_ROTW: a rotating ring window)
  int* sidx = (int*)(smem + EWS_SIDX_OFF);  // EWS_EIDX: output row of each of the tile's <= 256 routes (past the staging tile)
  if (EWS_EIDX && !GATED && t < nvalid) sidx[t] = a.sorted[a.row0 + t];
  if (GATED) {
    // W13 rows are permuted (expert_ws_prepare): each 16-row block = 8 gate rows then their 8 up rows, so this
    // thread's i = 0/1 (row g) and i = 2/3 (row g + 8) are the gate and up values of one output column.
#pragma unroll
    for (int k = 0; k < NBLK; ++k)
#pragma unroll
      for (int jn = 0; jn < NN / 8; ++jn)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int tok = 8 * jn + 2 * q4 + i, col = 32 * NBLK * wg + 32 * k + 8 * v + g;
          const float x0 = acc[k * AC + 4 * jn + i] * a.gsc, u = acc[k * AC + 4 * jn + i + 2] * a.gsc;
          if constexpr (EWS_STANH) {
            float th;
            asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(0.5f * x0));
            ost[tok * LD + col] = __float2bfloat16(x0 * fmaf(0.5f, th, 0.5f) * u);
          } else {
          ost[tok * LD + col] = __float2bfloat16(x0 * (1.0f / (1.0f + __expf(-x0))) * u);
          }
        }
  } else {
#pragma unroll
    for (int k = 0; k < NBLK; ++k)
#pragma unroll
      for (int jn = 0; jn < NN / 8; ++jn)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          int tok = 8 * jn + 2 * q4 + (i & 1), rr = 64 * k + 16 * v + g + 8 * (i >> 1);
          ost[tok * LD + 64 * NBLK * wg + rr] = __float2bfloat16(acc[k * AC + 4 * jn + i] * a.gsc);
        }
  }
  if constexpr (AE) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // staging writes before the ring's refills
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
  KT_MARK_IF(a.trace, 5, t == 0);  // mark 5: staging tile written
  if constexpr (AE) return;  // EWS_AEPI: the producer copies the staged tile out (aepi_store)
  constexpr int CPR = OC / 8;
#pragma unroll 4
  for (int idx = t; idx < nvalid * CPR; idx += 256) {
    int row = idx / CPR, ch = idx % CPR;
    size_t r = GATED ? (size_t)a.row0 + row : (size_t)(EWS_EIDX ? sidx[row] : a.sorted[a.row0 + row]);
    *(uint4*)(out + r * N + n0 + ch * 8) = *(const uint4*)(ost + row * LD + ch * 8);
  }
  KT_MARK_IF(a.trace, 6, t == 0);  // mark 6: thread 0's output stores issued
}

// ROLE 0: both roles (setmaxnreg here); 1: producer only, 2: consumers only (EWS_LOOP: setmaxnreg once per CTA)
// CONT (EWS_CHAIN): the ring continues from *rg; SST = ring stages the epilogue's staging tile overlaps.
template <bool GATED, int NN, int NBLK, int NB, int ROLE = 0, bool SPLIT = false, bool CONT = false>
DEV void run(Args& a, const CUtensorMap* tmW, const CUtensorMap* tmS, uint8_t* smem, uint32_t sbase,
             uint32_t full0, uint32_t empty0, __nv_bfloat16* out, int N, int R, int nb, float4* ws, int* scnt,
             Ring* rg = nullptr) {
  constexpr int SST = (NN * ((GATED ? 64 : 128) * NBLK + 8) * 2 + Geo<NN, NBLK>::STAGE - 1) / Geo<NN, NBLK>::STAGE;
  const int t = threadIdx.x;
  const int n0 = nb * (GATED ? 64 : 128) * NBLK, RT = R / 16;
  a.jw0 = a.e * RT + (GATED ? 2 * n0 : n0) / 16;  // gated: 2 permuted W13 rows (gate, up) per output column
  a.jw1 = a.jw0 + 4 * NBLK;
  if (t < 128) {
    if (ROLE == 0) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(EWS_PREG));  // 80 / 208 (with the next-stage prefetch: +2.6-3%)
    if (ROLE != 2) producer<NN, NBLK, SPLIT, GATED, CONT, SST>(a, tmW, tmS, sbase, full0, empty0, t, rg, smem);
    return;
  }
  if (ROLE == 1) return;
  if (ROLE == 0) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(EWS_CREG));
  const int ct = t - 128, warp = ct >> 5, lane = ct & 31, wg = warp >> 2, v = warp & 3, g = lane >> 2, q4 = lane & 3;
  float acc[NBLK * NN / 2];
  if (!EWS_SCD) {
#pragma unroll
    for (int i = 0; i < NBLK * NN / 2; ++i) acc[i] = 0.f;
  }
#ifdef KTRACE
  if (a.trace && ct == 0) mbar_wait(full0 + 8 * (CONT ? rg->st : 0), CONT ? rg->ph : 0);  // mark 0: first stage landed
  KT_MARK_IF(a.trace, 0, ct == 0);
#endif
  consumer<NN, NBLK, NB, CONT>(acc, sbase, full0, empty0, lane, g, a.NK, (wg * NBLK * 4 + v) * 512 + lane * 16,
                         Geo<NN, NBLK>::WSZ + (wg * NBLK * 4 + v) * 128, rg);
  KT_MARK_IF(a.trace, 1, ct == 0);  // mark 1: consumer 0's mainloop done
  asm volatile("bar.sync 1, 256;\n" ::: "memory");  // every MMA has read its smem (the producer is done writing)
  KT_MARK_IF(a.trace, 2, ct == 0);  // mark 2: every consumer's mainloop done (epilogue starts)
#if EWS_SPLIT
  if (SPLIT) {  // split item: publish this half's fp32 accumulators; the second finisher adds both
    constexpr int C4 = NBLK * NN / 8;  // float4 per thread
    static_assert(C4 <= 32, "expert_ws split: partial slot holds <= 128 floats per thread");
    float4* mine = ws + (size_t)(EWS_SPLITK * a.slot + a.half) * 32 * 256 + ct;  // fixed stride: items of any size share ws
#pragma unroll
    for (int j = 0; j < C4; ++j) mine[j * 256] = make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]);
    __threadfence();
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    volatile int* flag = (volatile int*)(smem + EWS_FLAG_OFF);
    if (ct == 0) *flag = atomicAdd(scnt + a.slot, 1);
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    if (*flag < EWS_SPLITK - 1) {  // not the last finisher: the last one writes the output
#ifdef KTRACE
      if (a.trace && ct == 0) kt_row(a.trace)[1] = kt_now();
#endif
      if (CONT) {  // every consumer has read *flag before the next item's split may rewrite it
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
        if (ct == 0) {
          if (ews_ae<GATED, NN>()) ((AePend*)(smem + EWS_PEND_OFF))->n = 0;  // nothing to store for this piece
          mbar_arrive(empty0 + 128);
        }
      }
      return;
    }
    __threadfence();
#if EWS_SPLITK == 2
    const float4* other = ws + (size_t)(2 * a.slot + 1 - a.half) * 32 * 256 + ct;
#pragma unroll
    for (int j = 0; j < C4; ++j) {
      const float4 o = __ldcg(other + j * 256);
      acc[4 * j] += o.x; acc[4 * j + 1] += o.y; acc[4 * j + 2] += o.z; acc[4 * j + 3] += o.w;
    }
#else  // pieces summed in piece order (deterministic whichever piece arrives last): ((p0 + p1) + p2) + ...
    const float4* base = ws + (size_t)EWS_SPLITK * a.slot * 32 * 256 + ct;
#pragma unroll
    for (int j = 0; j < C4; ++j) {
      float4 sm = a.half == 0 ? make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]) : __ldcg(base + j * 256);
#pragma unroll
      for (int q = 1; q < EWS_SPLITK; ++q) {
        const float4 o = q == a.half ? make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3])
                                     : __ldcg(base + (size_t)q * 32 * 256 + j * 256);
        sm.x += o.x; sm.y += o.y; sm.z += o.z; sm.w += o.w;
      }
      acc[4 * j] = sm.x; acc[4 * j + 1] = sm.y; acc[4 * j + 2] = sm.z; acc[4 * j + 3] = sm.w;
    }
#endif
  }
#endif
  epilogue<GATED, NN, NBLK, CONT && ews_ae<GATED, NN>()>(acc, smem, a, out, N, n0, a.nval, ct, wg, v, g, q4,
                            CONT ? ews_win<Geo<NN, NBLK>::STAGES, SST>(rg->st) * Geo<NN, NBLK>::STAGE : 0);
  if constexpr (CONT && ews_ae<GATED, NN>()) {  // record the staged tile for the producer's copy-out, then on to the next item
    if (ct == 0) {
      *(AePend*)(smem + EWS_PEND_OFF) = AePend{out, GATED ? a.done : nullptr, a.sorted, N, n0, a.row0, a.nval, a.tile};
      mbar_arrive(empty0 + 128);
    }
#ifdef KTRACE
    if (a.trace && ct == 0) kt_row(a.trace)[1] = kt_now();
#endif
    return;
  }
  if (GATED && a.done) {
#if EWS_RELF  // CTA barrier, then one cumulative release by the counting thread (CUTLASS GenericBarrier::arrive_inc)
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    if (ct == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(a.done + a.tile) : "memory");
#else  // every consumer thread fenced (256 membar.gl per item: 1.3% of GEMM1 stall samples)
    __threadfence();
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    if (ct == 0) atomicAdd(a.done + a.tile, 1);
#endif
  }
#ifdef KTRACE  // end stamp after both consumer WGs (KT_END's __syncthreads would wait on the exited producer)
  if (a.trace) {
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    if (ct == 0) kt_row(a.trace)[1] = kt_now();
  }
#endif
  if (CONT) {  // staging tile read by every consumer: the producer may refill the stages it overlaps
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    if (ct == 0) mbar_arrive(empty0 + 128);
  }
}

struct Maps {
  CUtensorMap w[3], s[3];
#if EWS_XTMA
  CUtensorMap x;
#endif
};  // x: GEMM2 activations (h, sorted rows) 2D bf16, box 64 x 256, 128B swizzle

// EWS_CHAIN: the instance N EWS_DISPATCH picks for a tile of v routes (must mirror it exactly)
template <int FINE> DEV int ews_nn(int v) {
  if (FINE == 2) { const int c = (v + 15) >> 4; return c >= 16 ? 256 : c >= 3 ? 16 * c : 32; }
  if ((FINE == 3 || (FINE == 1 && EWS_TINY)) && v <= 24) return v > 16 ? 24 : v > 8 ? 16 : 8;
  if (FINE && v > 192) return v > 208 ? 256 : 208;
  if (v > 192) return 256;
  if (v > 128) return 192;
  if (FINE && v > 64) return v > 112 ? 128 : 112;
  if (v > 64) return 128;
  if (v > 32) return 64;
  return 32;
}
template <int FINE, int NN> __host__ __device__ constexpr bool ews_has() {  // instances EWS_DISPATCH can pick
  if (FINE == 2) return NN >= 32 && NN % 16 == 0;
  return NN == 256 || NN == 192 || NN == 128 || NN == 64 || NN == 32 || (FINE && (NN == 208 || NN == 112)) ||
         ((FINE == 3 || (FINE == 1 && EWS_TINY)) && (NN == 24 || NN == 16 || NN == 8));
}  // box of 4 / 8 / 16 16-row blocks (NBLK 1 / 2 / 4)

template <bool GATED, int NB, int B32, int B64, int B128, int FINE>
__global__ void __launch_bounds__(384, 1) ewv_gemm(
    const __grid_constant__ Maps tm, const __nv_bfloat16* X, const int* __restrict__ sorted,
    const int4* __restrict__ tl, const int* __restrict__ items, const int* __restrict__ nitems,
    const float* __restrict__ gs, __nv_bfloat16* __restrict__ out, int num_valid, int a_div, int N, int R, int K,
    unsigned long long* __restrict__ trace, int* done, float4* ws, int* scnt) {
  if (GATED && done) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#if EWS_PFTM
  if (threadIdx.x == 0)
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      asm volatile("prefetch.tensormap [%0];\n" :: "l"((uint64_t)&tm.w[i]) : "memory");
      asm volatile("prefetch.tensormap [%0];\n" :: "l"((uint64_t)&tm.s[i]) : "memory");
    }
#endif
  const int nit = *nitems;
  if ((int)blockIdx.x >= nit) return;
  extern __shared__ __align__(16) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = (1024 - (raw & 1023)) & 1023;
  uint8_t* smem = smem_raw + pad;
  const uint32_t sbase = raw + pad;
  const uint32_t full0 = sbase + PIPE, empty0 = full0 + 8 * 16;
  const int t = threadIdx.x;
#define EWS_DISPATCH(RUN)                                                                                               \
  if (FINE == 2) {                                                                                                     \
    switch ((nv + 15) >> 4) {                                                                                          \
      case 16: RUN(256, 1); break; case 15: RUN(240, 1); break; case 14: RUN(224, 1); break;                           \
      case 13: RUN(208, 1); break; case 12: RUN(192, 1); break; case 11: RUN(176, 1); break;                           \
      case 10: RUN(160, 1); break; case 9: RUN(144, 1); break; case 8: RUN(128, B128); break;                          \
      case 7: RUN(112, B128); break; case 6: RUN(96, B128); break; case 5: RUN(80, B128); break;                       \
      case 4: RUN(64, B64); break; case 3: RUN(48, B64); break; default: RUN(32, B32); break;                          \
    }                                                                                                                  \
  }                                                                                                                    \
  else if ((FINE == 3 || (FINE == 1 && EWS_TINY)) && nv <= 24) { if (nv > 16) RUN(24, B32); else if (nv > 8) RUN(16, B32); else RUN(8, B32); } \
  else if (FINE && nv > 192) { if (nv > 208) RUN(256, 1); else RUN(208, 1); }                                          \
  else if (nv > 192) RUN(256, 1);                                                                                      \
  else if (nv > 128) RUN(192, 1);                                                                                      \
  else if (FINE && nv > 64) { if (nv > 112) RUN(128, B128); else RUN(112, B128); }                                     \
  else if (nv > 64) RUN(128, B128);                                                                                    \
  else if (nv > 32) RUN(64, B64);                                                                                      \
  else RUN(32, B32);
#define EWS_HEAD(IDX)                                                                                                   \
  const int item = items[IDX];                                                                                         \
  const int4 tile = tl[item >> 8]; /* (expert, first sorted position, routes) */                                       \
  const int nb = item & ((!GATED && (item & 128)) ? 31 : 63), e = tile.x, nv = tile.z; /* split: bits 5-6 piece, 7 split */
#if EWS_XTMA
#define EWS_SET_TMX a.tmx = &tm.x;
#else
#define EWS_SET_TMX
#endif
#define EWS_ARGS Args a{X, sorted, gs[e] * 67108864.0f, tile.y, e, 0, 0, K / 64, K, num_valid, a_div, nv, trace, done, item >> 8, \
                       0, -1, 0};                                                                                    \
  EWS_SET_TMX                                                                                                       \
  if (EWS_SPLIT && !GATED && (item & 128)) {  /* split entries are the last 2 x nitems[2] items, halves adjacent */    \
    a.NK /= EWS_SPLITK; a.half = (item >> 5) & 3; a.kc0 = a.half * a.NK; a.slot = (IDXV - (nit - EWS_SPLITK * nitems[2])) / EWS_SPLITK; \
  }
#define EWS_RUNS(NN, NBLK, ROLE, SP) run<GATED, NN, NBLK, ((NN) == 64 && (NBLK) == 4 && EWS_N64NB1) ? 1 : ((NN) <= 32 && EWS_SMALLNB) ? EWS_SMALLNB : NB, ROLE, SP>(a, &tm.w[NBLK == 4 ? 2 : NBLK - 1],               \
                                    &tm.s[NBLK == 4 ? 2 : NBLK - 1], smem, sbase, full0, empty0, out, N, R, nb, ws, scnt)
#if EWS_SPLIT  /* split items: their own instances (no runtime flag inside the hot non-split instance) */
#define EWS_RUNR(NN, NBLK, ROLE) do { if (!GATED && a.half >= 0) EWS_RUNS(NN, NBLK, ROLE, !GATED); else EWS_RUNS(NN, NBLK, ROLE, false); } while (0)
#else
#define EWS_RUNR(NN, NBLK, ROLE) EWS_RUNS(NN, NBLK, ROLE, false)
#endif
#if EWS_CHAIN
  // Persistent CTAs, static stride over items sorted by instance class (ews_scan order 1, largest N first, so a CTA's
  // classes never go back up). Each role: one setmaxnreg, then a switch whose cases fall through into per-class while
  // loops: every back-edge reaches one register-A instance (two with EWS_SPLIT: split / whole), which ptxas keeps
  // pipelined. Within a class the ring and phases continue (the producer runs ahead into the next item); a class
  // change drains and re-initializes the barriers (two role-wide syncs, so no waiter sees a re-initialized barrier).
  static_assert(!EWS_LOOP, "expert_ws: EWS_CHAIN replaces EWS_LOOP");
  const uint32_t ibar = empty0 + 136;  // 4 item-id mbarriers (count 1), never re-initialized
  volatile int* islot = (volatile int*)(smem + PIPE + 320);
  int* cnt = !EWS_CTICK ? nullptr : GATED ? const_cast<int*>(nitems) + 2 : done ? done - 1 : nullptr;
  if (t == 0) {
    for (int j = 0; j < 4; ++j) mbar_init(ibar + 8 * j, 1);
    ews_bars_init(full0, empty0, false);
  }
  __syncthreads();
  int idx = blockIdx.x, ic = 0, jj = 0;
  bool any = false;
  Ring r{0, 0, 0u, 0u, false, 0};
  const int nn0 = ews_nn<FINE>(tl[items[idx] >> 8].z);
#ifdef KTRACE
#define EWS_CTR if (trace) a.trace = trace + 16ull * (idx - blockIdx.x);  /* one row per item */
#else
#define EWS_CTR
#endif
#define EWS_RUNSC(NN, NBLK, ROLE, SP) run<GATED, NN, NBLK, ((NN) == 64 && (NBLK) == 4 && EWS_N64NB1) ? 1 : ((NN) <= 32 && EWS_SMALLNB) ? EWS_SMALLNB : NB, ROLE, SP, true>( \
      a, &tm.w[NBLK == 4 ? 2 : NBLK - 1], &tm.s[NBLK == 4 ? 2 : NBLK - 1], smem, sbase, full0, empty0, out, N, R, nb, ws, scnt, &r)
#if EWS_SPLIT
#define EWS_RUNC(NN, NBLK, ROLE) do { if (!GATED && a.half >= 0) EWS_RUNSC(NN, NBLK, ROLE, !GATED); else EWS_RUNSC(NN, NBLK, ROLE, false); } while (0)
#else
#define EWS_RUNC(NN, NBLK, ROLE) EWS_RUNSC(NN, NBLK, ROLE, false)
#endif
#define EWS_NEXT_1 {                                                                                                   \
    if (cnt) {                                                                                                        \
      if (t == 0) { islot[jj & 3] = (int)gridDim.x + atomicAdd(cnt, 1); mbar_arrive(ibar + 8 * (jj & 3)); }          \
      mbar_wait(ibar + 8 * (jj & 3), (jj >> 2) & 1); idx = islot[jj & 3];                                              \
    } else idx += gridDim.x;                                                                                          \
    ++jj; }
#define EWS_NEXT_2 {                                                                                                  \
    if (cnt) { mbar_wait(ibar + 8 * (jj & 3), (jj >> 2) & 1); idx = islot[jj & 3]; } else idx += gridDim.x;           \
    ++jj; }
#define EWS_CSTAGE(NN_, NBLK_, ROLE_, SYNC_, PRE_)                                                                    \
  case NN_:                                                                                                           \
    if constexpr (ews_has<FINE, NN_>()) {                                                                             \
    r = Ring{0, 0, 0u, 0u, false, 0}; ic = 0;                                                                             \
    _Pragma("unroll 1") while (idx < nit && ews_nn<FINE>(tl[items[idx] >> 8].z) == NN_) {                             \
      EWS_HEAD(idx)                                                                                                   \
      const int IDXV = idx;                                                                                           \
      EWS_ARGS                                                                                                        \
      EWS_CTR                                                                                                         \
      if (ic == 0 && any) { SYNC_ }                                                                                   \
      any = true; ++ic;                                                                                               \
      PRE_                                                                                                            \
      EWS_RUNC(NN_, NBLK_, ROLE_);                                                                                    \
      EWS_NEXT_##ROLE_                                                                                                \
    }                                                                                                                 \
    EWS_FLUSH_##ROLE_(NN_, NBLK_)                                                                                     \
    }
#if EWS_AEPI  /* producer: copy out the class's last staged tile before the class change / exit */
#define EWS_FLUSH_1(NN_, NBLK_) if (ews_ae<GATED, NN_>() && r.ne) { mbar_wait(empty0 + 128, r.eph); aepi_store<GATED, NN_, NBLK_>(smem, t); r.ne = false; }
#else
#define EWS_FLUSH_1(NN_, NBLK_)
#endif
#define EWS_FLUSH_2(NN_, NBLK_)
#define EWS_CHAIN_SWITCH(ROLE_, SYNC_, PRE_)                                                                          \
  switch (nn0) {                                                                                                      \
    EWS_CSTAGE(256, 1, ROLE_, SYNC_, PRE_) EWS_CSTAGE(240, 1, ROLE_, SYNC_, PRE_) EWS_CSTAGE(224, 1, ROLE_, SYNC_, PRE_) \
    EWS_CSTAGE(208, 1, ROLE_, SYNC_, PRE_) EWS_CSTAGE(192, 1, ROLE_, SYNC_, PRE_) EWS_CSTAGE(176, 1, ROLE_, SYNC_, PRE_) \
    EWS_CSTAGE(160, 1, ROLE_, SYNC_, PRE_) EWS_CSTAGE(144, 1, ROLE_, SYNC_, PRE_)                                       \
    EWS_CSTAGE(128, B128, ROLE_, SYNC_, PRE_) EWS_CSTAGE(112, B128, ROLE_, SYNC_, PRE_)                                 \
    EWS_CSTAGE(96, B128, ROLE_, SYNC_, PRE_) EWS_CSTAGE(80, B128, ROLE_, SYNC_, PRE_)                                   \
    EWS_CSTAGE(64, B64, ROLE_, SYNC_, PRE_) EWS_CSTAGE(48, B64, ROLE_, SYNC_, PRE_)                                     \
    EWS_CSTAGE(32, B32, ROLE_, SYNC_, PRE_) EWS_CSTAGE(24, B32, ROLE_, SYNC_, PRE_)                                     \
    EWS_CSTAGE(16, B32, ROLE_, SYNC_, PRE_) EWS_CSTAGE(8, B32, ROLE_, SYNC_, PRE_)                                      \
    default: break;                                                                                                   \
  }
  if (t < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(EWS_PREG));
    // per item: start stamp; GEMM2 (PDL) waits for its tile's GEMM1 items before loading its rows
    EWS_CHAIN_SWITCH(1,
      asm volatile("bar.sync 2, 384;\n" ::: "memory"); asm volatile("bar.sync 2, 384;\n" ::: "memory");,
      KT_BEGIN(a.trace, item);
      if (!GATED && done) {
        if (t == 0) while (ld_acquire(done + (item >> 8)) < tile.w) __nanosleep(128);
        asm volatile("bar.sync 3, 128;\n" ::: "memory");
      }
      KT_MARK_IF(a.trace, 3, t == 0);)
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(EWS_CREG));
  EWS_CHAIN_SWITCH(2,
    asm volatile("bar.sync 2, 384;\n" ::: "memory");
    if (t == 128) ews_bars_init(full0, empty0, true);
    asm volatile("bar.sync 2, 384;\n" ::: "memory");, )
#undef EWS_CHAIN_SWITCH
#undef EWS_NEXT_1
#undef EWS_NEXT_2
#undef EWS_FLUSH_1
#undef EWS_FLUSH_2
#undef EWS_CSTAGE
#undef EWS_RUNC
#undef EWS_RUNSC
#undef EWS_CTR
#else
  constexpr bool LOOPED = EWS_LOOP_ON && (GATED || !EWS_LOOPG1);
  if constexpr (LOOPED) {
  // Static-stride item loop (no claims, no smem state): grid = ceil(bound / EWS_LOOP), so on the usual routings each
  // CTA still runs one item and the static bound's empty CTAs are gone. Each role runs its own loop after one
  // setmaxnreg (one loop over both roles: C7507 + C7512). Barriers re-initialized per item; roles meet at barrier 2.
  KT_BEGIN(trace, items[blockIdx.x]);
#define EWS_RUN1(NN, NBLK) EWS_RUNR(NN, NBLK, 1)
#define EWS_RUN2(NN, NBLK) EWS_RUNR(NN, NBLK, 2)
#if EWS_ROLL
#define EWS_ITERS 0x7fffffff
#define EWS_UNR _Pragma("unroll 1")
#else
#define EWS_ITERS EWS_LOOP
#define EWS_UNR _Pragma("unroll")
#endif
  if (t < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(EWS_PREG));
    EWS_UNR
    for (int i = 0; i < EWS_ITERS; ++i) {
      const int idx = blockIdx.x + i * gridDim.x;
      if (idx >= nit) break;
      asm volatile("bar.sync 2, 384;\n" ::: "memory");  // barriers (re)initialized, previous item's staging read
      EWS_HEAD(idx)
      const int IDXV = idx;
      EWS_ARGS
      EWS_DISPATCH(EWS_RUN1)
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(EWS_CREG));
  EWS_UNR
  for (int i = 0; i < EWS_ITERS; ++i) {
    const int idx = blockIdx.x + i * gridDim.x;
    if (idx >= nit) break;
    EWS_HEAD(idx)
    if (i > 0) {  // every consumer is past the previous epilogue (its staging smem is the next item's ring)
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync 1, 256;\n" ::: "memory");
    }
    if (t == 128) {
      if (i > 0)
        for (int j = 0; j < 16; ++j) { mbar_inval(full0 + 8 * j); mbar_inval(empty0 + 8 * j); }
      for (int j = 0; j < 16; ++j) { mbar_init(full0 + 8 * j, 129); mbar_init(empty0 + 8 * j, 8); }
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      if (!GATED && done)  // GEMM2 launched early (PDL): wait for this tile's GEMM1 items only
        while (ld_acquire(done + (item >> 8)) < tile.w) __nanosleep(128);
      KT_MARK_IF(trace, 3, true);  // mark 3: PDL wait over
    }
    asm volatile("bar.sync 2, 384;\n" ::: "memory");
    const int IDXV = idx;
    EWS_ARGS
    EWS_DISPATCH(EWS_RUN2)
  }
#undef EWS_RUN1
#undef EWS_RUN2
#undef EWS_ITERS
#undef EWS_UNR
  } else {
  KT_BEGIN(trace, items[blockIdx.x]);
  EWS_HEAD(blockIdx.x)
  if (t == 0) {
    for (int i = 0; i < 16; ++i) { mbar_init(full0 + 8 * i, 129); mbar_init(empty0 + 8 * i, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (!GATED && done)  // GEMM2 launched early (PDL): wait for this tile's GEMM1 items only
      while (ld_acquire(done + (item >> 8)) < tile.w) __nanosleep(128);
    KT_MARK_IF(trace, 3, true);  // mark 3: PDL wait over
  }
  __syncthreads();
  const int IDXV = blockIdx.x;
  EWS_ARGS
#define EWS_RUN(NN, NBLK) EWS_RUNR(NN, NBLK, 0)
  EWS_DISPATCH(EWS_RUN)
#undef EWS_RUN
  }
#endif  // EWS_CHAIN
#undef EWS_DISPATCH
#undef EWS_HEAD
#undef EWS_ARGS
#undef EWS_RUNR
#undef EWS_RUNS
}

static CUtensorMap tmap(void* p, CUtensorMapDataType dt, int rank, const uint64_t* dims, const uint64_t* strides,
                        const uint32_t* box, CUtensorMapSwizzle sw) {
  CUtensorMap m;
  uint32_t es[3] = {1, 1, 1};
  CUresult r = cuTensorMapEncodeTiled(&m, dt, rank, p, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
                                      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
  return m;
}

// Routing in 3 small kernels (G blocks of RCH routes): local routes sorted by expert (compact), tiles
// (expert, first position, routes) of <= 256 routes, and per GEMM a work-item list (tile << 8 | column block).
// Order within an expert is arbitrary (each route's result is independent of it). Per-block shared histograms keep
// the atomics on hot experts short.
constexpr int RCH = 2048;
#ifndef EWS_SCANP  // 1: ews_scan without serial global-latency chains (16K first turn: one thread per expert walked 64
#define EWS_SCANP 2  // chunk counts in global memory, and the item lists were written one tile at a time: 63 us); 2: ews_scan2
#endif
constexpr int MAXT = 1024;  // tiles (routes / 256 + experts)
__global__ void __launch_bounds__(256) ews_hist(const int* __restrict__ ids, int M8, int E, int* __restrict__ bc) {
  __shared__ int h[64];
  const int t = threadIdx.x, c = blockIdx.x;
  if (t < 64) h[t] = 0;
  __syncthreads();
  for (int i = c * RCH + t; i < min(M8, (c + 1) * RCH); i += 256) {
    const int e = ids[i];
    if (e >= 0 && e < E) atomicAdd(&h[e], 1);
  }
  __syncthreads();
  if (t < E) bc[c * 64 + t] = h[t];
}
__host__ __device__ inline int cls_of(int n) { return n > 192 ? 0 : n > 128 ? 1 : n > 64 ? 2 : n > 32 ? 3 : 4; }
// order 0: items by tile (expert order); 1: tiles by route count, largest first (so wgmma N never goes back up).
__global__ void __launch_bounds__(256) ews_scan(int G, int E, int I, int H, int b32, int b64, int b128, int order, int split,
                                                int* __restrict__ bc, int4* __restrict__ tiles,
                                                int* __restrict__ items1, int* __restrict__ items2,
                                                int* __restrict__ nitems, int* __restrict__ ctl) {
  __shared__ int tot[64], off[65], tb[65], io1[MAXT + 1], io2[MAXT + 1], nn1[MAXT], nn2[MAXT], ssp[2], ordl[MAXT], nrs[MAXT];
  const int e = threadIdx.x;
  int run = 0;
#if EWS_SCANP
  __shared__ int sbc[64 * 64];  // chunk counts staged once, in parallel (G <= 64: up to 131072 routes)
  const bool fast = G <= 64;
  if (fast) {
    for (int i = e; i < G * 64; i += 256) sbc[i] = bc[i];
    __syncthreads();
    if (e < E)
      for (int c = 0; c < G; ++c) { const int v = sbc[c * 64 + e]; sbc[c * 64 + e] = run; run += v; }  // exclusive
  } else
#endif
  if (e < E)
    for (int c = 0; c < G; ++c) { const int v = bc[c * 64 + e]; bc[c * 64 + e] = run; run += v; }  // exclusive
  if (e < 64) tot[e] = e < E ? run : 0;
  __syncthreads();
  if (e == 0) {
    int o = 0, to = 0;
    for (int k = 0; k < E; ++k) { off[k] = o; o += tot[k]; tb[k] = to; to += (tot[k] + 255) / 256; }
    off[E] = o; tb[E] = to;
    if (EWS_XTMA >= 2) nitems[4] = o;  // local routes (ews_xgather)
    int i1 = 0, i2 = 0;
    for (int k = 0; k < E; ++k)
        for (int j = 0; j * 256 < tot[k]; ++j) {
          const int nr = min(256, tot[k] - 256 * j);
          const int nb = nblk_of(nr, b32, b64, b128), tl = tb[k] + j;
          ordl[tl] = tl; nrs[tl] = order == 2 ? min(256, tot[k]) : nr;  // rank key (order 1: route count; 2 (lab): the expert's first tile, so an expert's tiles stay contiguous)
          io1[tl] = i1; nn1[tl] = I / (64 * nb); i1 += nn1[tl];
          io2[tl] = i2; nn2[tl] = H / (128 * nb); i2 += nn2[tl];
        }
    // split >= 0: that many; split = -SMs (auto): the last wave holds r = (i1 + i2) % SMs uniform (~45 us) items; when
    // r <= SMs / 4 the tail is mostly idle, so the last 2r GEMM2 items run as half-K pairs (t1 sliding r = 12: -3.7%)
    const int r_ = split < 0 ? (i1 + i2) % (-split) : 0;
    const int sp = split >= 0 ? min(split, i2) : (r_ <= (-split) / 4 ? min(2 * r_, i2) : 0);  // EWS_SPLIT: the last sp GEMM2 items (dispatched last) -> 2 half-K entries each
    nitems[0] = i1; nitems[1] = i2 + (EWS_SPLITK - 1) * sp; nitems[2] = 0; nitems[3] = sp;
    ssp[0] = sp; ssp[1] = i2 - sp;
    io1[to] = i1; io2[to] = i2;  // sentinels (order 0: item offsets increase with the tile index)
  }
  __syncthreads();
  if (order) {  // order 1: tiles by route count, largest first (EWS_CHAIN: a CTA's instance width never goes back up)
    const int nt_ = tb[E];
    int rk[4], o1[4], o2[4];  // nt <= MAXT = 4 x 256
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int me_t = e + 256 * q;
      rk[q] = o1[q] = o2[q] = 0;
      if (me_t >= nt_) continue;
      const int me = nrs[me_t];
      for (int u = 0; u < nt_; ++u)
        if (nrs[u] > me || (nrs[u] == me && u < me_t)) { ++rk[q]; o1[q] += nn1[u]; o2[q] += nn2[u]; }
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 4; ++q)
      if (e + 256 * q < nt_) { ordl[rk[q]] = e + 256 * q; io1[e + 256 * q] = o1[q]; io2[e + 256 * q] = o2[q]; }
    __syncthreads();
  }
#if EWS_SCANP
  if (fast)
    for (int i = e; i < G * 64; i += 256) { if ((i & 63) < E) bc[i] = sbc[i] + off[i & 63]; }
#endif
  if (e < E) {
#if EWS_SCANP
    if (!fast)
#endif
    for (int c = 0; c < G; ++c) bc[c * 64 + e] += off[e];
    for (int k = 0; k * 256 < tot[e]; ++k)
      tiles[tb[e] + k] = make_int4(e, off[e] + 256 * k, min(256, tot[e] - 256 * k), nn1[tb[e] + k]);
  }
  const int nt = tb[E], sp = ssp[0], s0 = ssp[1];
  if (ctl)
    for (int j = e; j <= nt; j += 256) ctl[j] = 0;  // [0] work counter, [1 + tile] GEMM1 items done
  if (ctl && sp)
    for (int j = e; j < sp; j += 256) ctl[1 + MAXT + j] = 0;  // EWS_SPLIT arrival counters
#if EWS_SCANP
  {  // flattened: item g -> its tile by binary search over the offsets in visiting order (as lib/prefill_glue pg_route)
    for (int g = e; g < io1[nt]; g += 256) {
      int lo = 0, hi = nt - 1;
      while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (io1[ordl[mid]] <= g) lo = mid; else hi = mid - 1; }
      items1[g] = (ordl[lo] << 8) | (g - io1[ordl[lo]]);
    }
    for (int g = e; g < io2[nt]; g += 256) {
      int lo = 0, hi = nt - 1;
      while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (io2[ordl[mid]] <= g) lo = mid; else hi = mid - 1; }
      const int v = (ordl[lo] << 8) | (g - io2[ordl[lo]]);
      if (g < s0) items2[g] = v;
      else for (int q = 0; q < EWS_SPLITK; ++q) items2[s0 + EWS_SPLITK * (g - s0) + q] = v | 128 | (q << 5);
    }
    return;
  }
#endif
  for (int tl = 0; tl < nt; ++tl) {
    for (int j = e; j < nn1[tl]; j += 256) items1[io1[tl] + j] = (tl << 8) | j;
    for (int j = e; j < nn2[tl]; j += 256) {
      const int gi = io2[tl] + j;
      if (gi < s0) items2[gi] = (tl << 8) | j;
      else for (int q = 0; q < EWS_SPLITK; ++q) items2[s0 + EWS_SPLITK * (gi - s0) + q] = (tl << 8) | 128 | (q << 5) | j;
    }
  }
}
// EWS_SCANP 2 (prefill s11): ews_scan with no single-thread loops (16K first turn: ews_scan 49 us in order 0, 60 in
// order 1, s11_scan_bench). Per-expert chunk scans by warp shuffles, per-expert tile records by one thread per expert
// (64-wide warp scans for the offsets), item lists written per tile by a warp. Same outputs as ews_scan (G <= 64).
DEV int ews_wscan64(int* a, int lane) {  // warp 0: in-place exclusive scan of a[0..64); returns the total
  const int v0 = a[lane], v1 = a[lane + 32];
  int x0 = v0, x1 = v1;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int y0 = __shfl_up_sync(~0u, x0, d), y1 = __shfl_up_sync(~0u, x1, d);
    if (lane >= d) { x0 += y0; x1 += y1; }
  }
  const int s0 = __shfl_sync(~0u, x0, 31), tot = s0 + __shfl_sync(~0u, x1, 31);
  a[lane] = x0 - v0; a[lane + 32] = s0 + x1 - v1;
  return tot;
}
__global__ void __launch_bounds__(256) ews_scan2(int G, int E, int I, int H, int b32, int b64, int b128, int order, int split,
                                                 int* __restrict__ bc, int4* __restrict__ tiles,
                                                 int* __restrict__ items1, int* __restrict__ items2,
                                                 int* __restrict__ nitems, int* __restrict__ ctl) {
  __shared__ int sbc[64 * 64], tot[64], off[65], tb[65], t1[65], t2[65], io1[MAXT + 1], io2[MAXT + 1], nn1[MAXT], nn2[MAXT],
      key[MAXT], ssp[3];
  const int t = threadIdx.x, lane = t & 31, w = t >> 5;
  for (int i = t; i < G * 64; i += 256) sbc[i] = bc[i];
  __syncthreads();
  for (int e = w; e < E; e += 8) {  // per expert: exclusive scan of its G <= 64 chunk counts (two 32-lane halves)
    const int v0 = lane < G ? sbc[lane * 64 + e] : 0, v1 = lane + 32 < G ? sbc[(lane + 32) * 64 + e] : 0;
    int x0 = v0, x1 = v1;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int y0 = __shfl_up_sync(~0u, x0, d), y1 = __shfl_up_sync(~0u, x1, d);
      if (lane >= d) { x0 += y0; x1 += y1; }
    }
    const int s0 = __shfl_sync(~0u, x0, 31);
    if (lane < G) sbc[lane * 64 + e] = x0 - v0;
    if (lane + 32 < G) sbc[(lane + 32) * 64 + e] = s0 + x1 - v1;
    if (lane == 31) tot[e] = s0 + x1;
  }
  __syncthreads();
  if (t < 64) {  // per expert: routes, tiles, GEMM1 / GEMM2 items (summed by the warp-0 scans below)
    int nt_ = 0, n1 = 0, n2 = 0;
    const int c = t < E ? tot[t] : 0;
    for (int j = 0; j * 256 < c; ++j) {
      const int nb = nblk_of(min(256, c - 256 * j), b32, b64, b128);
      ++nt_; n1 += I / (64 * nb); n2 += H / (128 * nb);
    }
    off[t] = c; tb[t] = nt_; t1[t] = n1; t2[t] = n2;
  }
  __syncthreads();
  if (w == 0) {
    const int ro = ews_wscan64(off, lane), rt = ews_wscan64(tb, lane), r1 = ews_wscan64(t1, lane), r2 = ews_wscan64(t2, lane);
    if (lane == 0) {
      off[64] = ro; tb[64] = rt; t1[64] = r1; t2[64] = r2;
      // split: as ews_scan (the last wave's r uniform items; r <= SMs / 4 -> the last 2r GEMM2 items as half-K pieces)
      const int r_ = split < 0 ? (r1 + r2) % (-split) : 0;
      const int sp = split >= 0 ? min(split, r2) : (r_ <= (-split) / 4 ? min(2 * r_, r2) : 0);
      nitems[0] = r1; nitems[1] = r2 + (EWS_SPLITK - 1) * sp; nitems[2] = 0; nitems[3] = sp;
      if (EWS_XTMA >= 2) nitems[4] = ro;  // local routes (ews_xgather)
      ssp[0] = sp; ssp[1] = r2 - sp; ssp[2] = rt;
      io1[rt] = r1; io2[rt] = r2;  // sentinels
    }
  }
  __syncthreads();
  if (t < E) {  // this expert's tile records (expert order)
    const int c = tot[t];
    int i1 = t1[t], i2 = t2[t];
    for (int j = 0; j * 256 < c; ++j) {
      const int nr = min(256, c - 256 * j), nb = nblk_of(nr, b32, b64, b128), tl = tb[t] + j;
      key[tl] = order == 2 ? min(256, c) : (order == 3 && nr == 256) ? 511 - (c & 255) : nr;  // 3: full tiles by remainder asc
      nn1[tl] = I / (64 * nb); nn2[tl] = H / (128 * nb); io1[tl] = i1; io2[tl] = i2; i1 += nn1[tl]; i2 += nn2[tl];
      tiles[tl] = make_int4(t, off[t] + 256 * j, nr, nn1[tl]);
    }
  }
  __syncthreads();
  const int nt = ssp[2], sp = ssp[0], s0 = ssp[1];
  if (order == 1 || order == 3) {  // tiles by key (1..511), largest first, ties by tile index: a stable counting sort.
    // Order 1: key = route count. Order 3: full tiles keyed 511 - their expert's remainder, so the experts whose
    // remainder tiles run first (largest) close the full-width class (their weights still in L2 when the remainder runs).
    // Items per tile are a function of the key here, so a tile's offset = items of every larger key + (earlier
    // same-key tiles) x its own items.
    __shared__ int b1[512], b2[512], cb[512];
    b1[t] = b1[t + 256] = 0; b2[t] = b2[t + 256] = 0; cb[t] = cb[t + 256] = 0;
    __syncthreads();
    for (int tl = t; tl < nt; tl += 256) { atomicAdd(&b1[key[tl] - 1], nn1[tl]); atomicAdd(&b2[key[tl] - 1], nn2[tl]); }
    __syncthreads();
    if (w == 0) {  // exclusive suffix sums over keys (descending): lane L owns bins 16L .. 16L + 15
      int x1 = 0, x2 = 0;
#pragma unroll
      for (int i = 0; i < 16; ++i) { x1 += b1[16 * lane + i]; x2 += b2[16 * lane + i]; }
      int y1 = x1, y2 = x2;  // inclusive scan from lane 31 down
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int z1 = __shfl_down_sync(~0u, y1, d), z2 = __shfl_down_sync(~0u, y2, d);
        if (lane + d < 32) { y1 += z1; y2 += z2; }
      }
      int a1 = y1 - x1, a2 = y2 - x2;  // items of keys above this lane's bins
#pragma unroll
      for (int i = 15; i >= 0; --i) {
        const int v1 = b1[16 * lane + i], v2 = b2[16 * lane + i];
        b1[16 * lane + i] = a1; b2[16 * lane + i] = a2; a1 += v1; a2 += v2;
      }
      __syncwarp();
      for (int u0 = 0; u0 < nt; u0 += 32) {  // ties in tile order, 32 tiles at a time
        const int u = u0 + lane, k = u < nt ? key[u] - 1 : -1 - lane;
        const unsigned mk = __match_any_sync(~0u, k);
        const int prior = __popc(mk & ((1u << lane) - 1));
        if (u < nt) { const int c = cb[k] + prior; io1[u] = b1[k] + c * nn1[u]; io2[u] = b2[k] + c * nn2[u]; }
        __syncwarp();
        if (u < nt && lane == 31 - __clz(mk)) cb[k] += __popc(mk);
        __syncwarp();
      }
    }
    __syncthreads();
  } else if (order) {  // 2 (lab): by the expert's first tile (as ews_scan)
    int o1[4], o2[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int me_t = t + 256 * q;
      o1[q] = o2[q] = 0;
      if (me_t >= nt) continue;
      const int me = key[me_t];
      for (int u = 0; u < nt; ++u)
        if (key[u] > me || (key[u] == me && u < me_t)) { o1[q] += nn1[u]; o2[q] += nn2[u]; }
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 4; ++q)
      if (t + 256 * q < nt) { io1[t + 256 * q] = o1[q]; io2[t + 256 * q] = o2[q]; }
    __syncthreads();
  }
  for (int i = t; i < G * 64; i += 256) { if ((i & 63) < E) bc[i] = sbc[i] + off[i & 63]; }
  if (ctl)
    for (int j = t; j <= nt; j += 256) ctl[j] = 0;  // [0] work counter, [1 + tile] GEMM1 items done
  if (ctl && sp)
    for (int j = t; j < sp; j += 256) ctl[1 + MAXT + j] = 0;  // EWS_SPLIT arrival counters
  for (int tl = w; tl < nt; tl += 8) {  // item lists: a warp per tile, at the tile's offset in visiting order
    const int a1 = io1[tl], a2 = io2[tl], m1 = nn1[tl], m2 = nn2[tl];
    for (int j = lane; j < m1; j += 32) items1[a1 + j] = (tl << 8) | j;
    for (int j = lane; j < m2; j += 32) {
      const int gi = a2 + j;
      if (gi < s0) items2[gi] = (tl << 8) | j;
      else for (int q = 0; q < EWS_SPLITK; ++q) items2[s0 + EWS_SPLITK * (gi - s0) + q] = (tl << 8) | 128 | (q << 5) | j;
    }
  }
}
__global__ void __launch_bounds__(256) ews_scatter(const int* __restrict__ ids, int M8, int E,
                                                   const int* __restrict__ bc, int* __restrict__ sorted) {
  __shared__ int cur[64];
  const int t = threadIdx.x, c = blockIdx.x;
  if (t < E) cur[t] = bc[c * 64 + t];
  __syncthreads();
  for (int i = c * RCH + t; i < min(M8, (c + 1) * RCH); i += 256) {
    const int e = ids[i];
    if (e >= 0 && e < E) sorted[atomicAdd(&cur[e], 1)] = i;
  }
}

// EWS_XTMA 2: x rows into sorted order (xs[p] = x[sorted[p] >> sh], p < nitems[4] local routes), so GEMM1's
// activation tiles are contiguous rows (one TMA box per stage). A warp per row, 16 B per lane.
__global__ void __launch_bounds__(256) ews_xgather(const __nv_bfloat16* __restrict__ x, const int* __restrict__ sorted,
                                                   const int* __restrict__ nitems, int K, int sh, __nv_bfloat16* __restrict__ xs) {
  const int n = nitems[4], c16 = K / 8, lane = threadIdx.x & 31, nw = gridDim.x * 8;
  for (int p = (blockIdx.x * 256 + threadIdx.x) >> 5; p < n; p += nw) {
    const uint4* src = (const uint4*)(x + (size_t)(sorted[p] >> sh) * K);
    uint4* dst = (uint4*)(xs + (size_t)p * K);
#pragma unroll 4
    for (int c = lane; c < c16; c += 32) dst[c] = __ldg(src + c);
  }
}
void ews_xgather_launch(torch::Tensor x, torch::Tensor sorted, torch::Tensor nitems, int64_t top_k, torch::Tensor xs) {
  TORCH_CHECK(nitems.numel() >= 5 && x.size(1) % 256 == 0 && (top_k & (top_k - 1)) == 0, "ews_xgather: bad args");
  int sms = 0, dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  const int rows = (int)sorted.numel(), grid = std::max(1, std::min((rows + 7) / 8, 8 * sms));
  ews_xgather<<<grid, 256, 0, c10::cuda::getCurrentCUDAStream()>>>((const __nv_bfloat16*)x.data_ptr(), sorted.data_ptr<int>(),
      nitems.data_ptr<int>(), (int)x.size(1), __builtin_ctz((unsigned)top_k), (__nv_bfloat16*)xs.data_ptr());
}

void ews_route_launch(torch::Tensor ids, int64_t E, int64_t I, int64_t H, int64_t b32, int64_t b64, int64_t b128, int64_t order,
                      int64_t split, torch::Tensor sorted, torch::Tensor tiles, torch::Tensor items1, torch::Tensor items2,
                      torch::Tensor nitems, torch::Tensor bc, torch::Tensor ctl) {
  auto st = c10::cuda::getCurrentCUDAStream();
  const int M8 = ids.numel(), G = (M8 + RCH - 1) / RCH;
  TORCH_CHECK(tiles.size(0) <= MAXT && E <= 64, "expert_ws: too many tiles/experts");
  ews_hist<<<G, 256, 0, st>>>(ids.data_ptr<int>(), M8, (int)E, bc.data_ptr<int>());
  TORCH_CHECK(!split || (ctl.numel() >= 1 + MAXT + (split > 0 ? split : 2 * (-split / 4)) && I / 64 <= 64 && H / 128 <= 32 && (I / 64) % EWS_SPLITK == 0), "expert_ws: split needs ctl room");
  if (EWS_SCANP == 2 && G <= 64)
    ews_scan2<<<1, 256, 0, st>>>(G, (int)E, (int)I, (int)H, (int)b32, (int)b64, (int)b128, (int)order, (int)split, bc.data_ptr<int>(),
                                 (int4*)tiles.data_ptr(), items1.data_ptr<int>(), items2.data_ptr<int>(),
                                 nitems.data_ptr<int>(), ctl.numel() ? ctl.data_ptr<int>() : nullptr);
  else
  ews_scan<<<1, 256, 0, st>>>(G, (int)E, (int)I, (int)H, (int)b32, (int)b64, (int)b128, (int)order, (int)split, bc.data_ptr<int>(),
                              (int4*)tiles.data_ptr(), items1.data_ptr<int>(), items2.data_ptr<int>(),
                              nitems.data_ptr<int>(), ctl.numel() ? ctl.data_ptr<int>() : nullptr);
  ews_scatter<<<G, 256, 0, st>>>(ids.data_ptr<int>(), M8, (int)E, bc.data_ptr<int>(), sorted.data_ptr<int>());
}

void ewv_launch(torch::Tensor X, torch::Tensor sorted, torch::Tensor tl, torch::Tensor items, torch::Tensor nitems,
                torch::Tensor A, torch::Tensor S, torch::Tensor gs, torch::Tensor out, int64_t num_valid, int64_t a_div,
                int64_t N, int64_t R, bool gated, int64_t mode, torch::Tensor trace, torch::Tensor ctl, torch::Tensor ws) {
  auto st = c10::cuda::getCurrentCUDAStream();
  const int K = X.size(1), NK = K / 64;
  TORCH_CHECK((a_div & (a_div - 1)) == 0, "expert_ws: top_k must be a power of two");
  const int E = A.size(0);
  Maps m;
  for (int i = 0; i < 3; ++i) {
    uint64_t wd[3] = {128, (uint64_t)NK, (uint64_t)E * (R / 16)}, wstr[2] = {512, (uint64_t)NK * 512};
    uint32_t wb[3] = {128, 1, (uint32_t)(4 << i)};
    m.w[i] = tmap(A.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, wd, wstr, wb, CU_TENSOR_MAP_SWIZZLE_NONE);
    uint64_t sd[3] = {32, (uint64_t)NK, (uint64_t)E * (R / 16)}, sstr[2] = {128, (uint64_t)NK * 128};
    uint32_t sbx[3] = {32, 1, (uint32_t)(4 << i)};
    m.s[i] = tmap(S.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT32, 3, sd, sstr, sbx, CU_TENSOR_MAP_SWIZZLE_NONE);
  }
  if (EWS_XTMA) {
#if EWS_XTMA
    uint64_t xd[2] = {(uint64_t)K, (uint64_t)X.size(0)}, xs[1] = {(uint64_t)K * 2};
    uint32_t xb[2] = {64, 256};
    m.x = tmap(X.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, xd, xs, xb, CU_TENSOR_MAP_SWIZZLE_128B);
#endif
  }
  int smem = EWS_CHAIN ? EWS_FLAG_OFF + (EWS_AEPI ? 64 : 16) + 1024 : PIPE + 1024 + 16 * 16;
  const bool looped = EWS_LOOP_ON && (gated || !EWS_LOOPG1);
  int grid = looped ? ((int)items.size(0) + (EWS_LOOP_ON ? EWS_LOOP : 1) - 1) / (EWS_LOOP_ON ? EWS_LOOP : 1) : (int)items.size(0);  // items: bound-sized view
  TORCH_CHECK(!EWS_CHAIN || (uint64_t)X.numel() * 2 < (1ull << 32), "expert_ws EWS_CHAIN: 32-bit producer row offsets");
  TORCH_CHECK(!(gated && EWS_CHAIN && EWS_XTMA >= 2) || a_div == 0, "expert_ws EWS_XTMA 2: GEMM1 takes the sorted copy (ews_xgather)");
  TORCH_CHECK(!(EWS_CHAIN && EWS_AEPI) || NK / EWS_SPLITK >= 16, "expert_ws EWS_AEPI: every item must cycle the whole ring");
  if (EWS_CHAIN) {  // persistent: one CTA per SM (192 KB ring), static stride over the items
    int dev = 0, sms = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    sms = sms / EWS_CHAIN > 1 ? sms / EWS_CHAIN : 1;  // lab: EWS_CHAIN = k > 1 runs SMs / k CTAs (more items per CTA)
    if (!EWS_CHAINBG) grid = grid < sms ? grid : sms;  // lab: EWS_CHAINBG=1 keeps the bound grid (~one item per CTA)
  }
  int* done = ctl.numel() ? ctl.data_ptr<int>() + 1 : nullptr;
  int* scnt = ctl.numel() > 1 + MAXT ? ctl.data_ptr<int>() + 1 + MAXT : nullptr;
  float4* wsp = ws.numel() ? (float4*)ws.data_ptr() : nullptr;
  auto go = [&](auto kern) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = smem; cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = (!gated && done) ? 1 : 0;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, m, (const __nv_bfloat16*)X.data_ptr(), (const int*)sorted.data_ptr<int>(),
                                      (const int4*)tl.data_ptr(), (const int*)items.data_ptr<int>(),
                                      (const int*)nitems.data_ptr<int>(), (const float*)gs.data_ptr<float>(),
                                      (__nv_bfloat16*)out.data_ptr(), (int)num_valid, (int)a_div, (int)N, (int)R, K,
                                      trace.numel() ? (unsigned long long*)trace.data_ptr() : (unsigned long long*)nullptr,
                                      done, wsp, scnt));
  };
  EWS_MODES
}

""".replace("WGMMA256", _ews_wgmma_asm(256, True)).replace("WGMMA240", _ews_wgmma_asm(240, True)).replace("WGMMA224", _ews_wgmma_asm(224, True)).replace("WGMMA208", _ews_wgmma_asm(208, True)).replace("WGMMA192", _ews_wgmma_asm(192, True)).replace("WGMMA176", _ews_wgmma_asm(176, True)).replace("WGMMA160", _ews_wgmma_asm(160, True)).replace("WGMMA144", _ews_wgmma_asm(144, True)).replace("WGMMA128", _ews_wgmma_asm(128, True)).replace("WGMMA112", _ews_wgmma_asm(112, True)).replace("WGMMA96", _ews_wgmma_asm(96, True)).replace("WGMMA80", _ews_wgmma_asm(80, True)).replace("WGMMA64", _ews_wgmma_asm(64, True)).replace("WGMMA48", _ews_wgmma_asm(48, True)).replace("WGMMA32", _ews_wgmma_asm(32, True)).replace("WGMMA24", _ews_wgmma_asm(24, True)).replace("WGMMA16", _ews_wgmma_asm(16, True)).replace("WGMMA8", _ews_wgmma_asm(8, True)).replace("EWS_MODES", _ews_modes_src()).replace("KTRACE_SRC", KTRACE_CUDA)

EWS_SPLIT_S = -1  # EWS_SPLIT build: GEMM2 items (the last dispatched) split in K halves; -1: auto (routing scan)


def _ews_split_arg():
    """(scan argument, max split items for buffer sizes): auto passes -SMs; at most 2 x SMs / 4 items split."""
    if EWS_SPLIT_S >= 0:
        return EWS_SPLIT_S, EWS_SPLIT_S
    global _EWS_SMS
    if _EWS_SMS is None:
        _EWS_SMS = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    return -_EWS_SMS, 2 * (_EWS_SMS // 4)


_EWS_SMS = None


EWS_CHAIN_MIN_ROUTES = 0  # EWS_CHAIN builds: calls with fewer routes run the one-item build (EWS_DEFS minus EWS_CHAIN*,
# order 0); 0 = the chain everywhere. Prefill s10: the chain won 1.0-1.6% at 16K, -0.5% turn-4 full, lost +1.4% turn-1 full.


def _ews_use_chain(routes=None):
    """True when this call runs the EWS_CHAIN build (routes None: the build itself)"""
    return bool(next((int(d.split("=")[1]) for d in EWS_DEFS if d.startswith("EWS_CHAIN=")), 0)) and not (
        routes is not None and EWS_CHAIN_MIN_ROUTES and routes < EWS_CHAIN_MIN_ROUTES)


EWS_ORDREM = 0  # 1: class order 3 = order 1 with the full tiles ordered by their expert's remainder, smallest first (lib
# routing scans ews_scan2 / pg_route): the remainders that run first follow their experts' last full tiles


def _ews_order(routes=None):
    """routing item order forced by the lab defs: 1 (3 with EWS_ORDREM) for EWS_CHAIN / EWS_ORD1 (tiles by route count),
    2 for EWS_ORD2 (lab, one-item builds only: experts by first-tile size, each expert's tiles contiguous), else None"""
    return 2 if "EWS_ORD2=1" in EWS_DEFS else (3 if EWS_ORDREM else 1) if (_ews_use_chain(routes) or "EWS_ORD1=1" in EWS_DEFS) else None


def _ews_chain():
    """EWS_CHAIN build (lab -D in EWS_DEFS): persistent class-chained CTAs, which need the class-sorted item order.
    Lab: EWS_ORD1=1 in EWS_DEFS sorts items that way for the one-item build too (truthy return, no kernel change)."""
    return next((int(d.split("=")[1]) for d in EWS_DEFS if d.startswith("EWS_CHAIN=")), 0) or "EWS_ORD1=1" in EWS_DEFS


def _ews_splitk():
    """pieces per split GEMM2 item: the build's EWS_SPLITK (lab -D in EWS_DEFS), default 2 (K halves)"""
    return next((int(d.split("=")[1]) for d in EWS_DEFS if d.startswith("EWS_SPLITK=")), 2)


EWS_BOUND = 1  # 1: grids sized by _ews_item_bound (no host sync) instead of max_tiles x items per full tile


def _ews_item_bound(routes, E, per_full, b32, b64, b128):
    """Most work items any routing of `routes` local routes over E experts can produce. An expert with c = 256 j + r
    routes gives per_full * j + per_full / nblk(r) items (r > 0), i.e. per_full * c / 256 + (per_full / nblk(r) -
    per_full * r / 256): the excess is largest at the smallest r of each nblk class (1, 33, 65, 129), so the sum over
    experts is at most per_full * routes / 256 + E * max excess. Turn 1 (6024 routes, 32 experts): 2522 vs 3584."""
    exc = max(256 * per_full // nb - per_full * r for r, nb in ((1, b32), (33, b64), (65, b128), (129, 1)))
    return (per_full * routes + E * exc) // 256


_EWS_MOD = None
_EWS_MOD_ONE = None  # EWS_CHAIN_MIN_ROUTES: the one-item build for small calls
EWS_DEFS = []  # lab: extra compile-time -D variants (e.g. ["EWS_RELF=0"]); each set gets its own module name


def _ews_ext(routes=None):
    """the expert_ws module for a call of `routes` routes (None: the EWS_DEFS build; starts the one-item build too when
    EWS_CHAIN_MIN_ROUTES splits calls, so prepare() compiles both in parallel)"""
    global _EWS_MOD, _EWS_MOD_ONE
    chain = _ews_use_chain()
    if chain and EWS_CHAIN_MIN_ROUTES and (_EWS_MOD_ONE is None and (routes is None or not _ews_use_chain(routes))):
        _EWS_MOD_ONE = _ews_build([d for d in EWS_DEFS if not d.startswith("EWS_CHAIN")])
    if chain and routes is not None and not _ews_use_chain(routes):
        return _EWS_MOD_ONE
    if _EWS_MOD is None:
        _EWS_MOD = _ews_build(EWS_DEFS)
    return _EWS_MOD


def _ews_build(defs):
    tr = os.environ.get("EWS_TRACE", "0") not in ("", "0") or kt_enabled()  # lib/ktrace.py timeline build; KTRACE=0 is off
    return load_inline(
        "okc_expert_ws_v4f" + ("_v3" if _ET_V3 else "") + ("_tr" if tr else "") + "".join("_" + d.replace("=", "") for d in defs),
        cpp_sources="void ewv_launch(torch::Tensor X, torch::Tensor sorted, torch::Tensor tl, torch::Tensor items, "
        "torch::Tensor nitems, torch::Tensor A, torch::Tensor S, torch::Tensor gs, torch::Tensor out, "
        "int64_t num_valid, int64_t a_div, int64_t N, int64_t R, bool gated, int64_t mode, torch::Tensor trace, torch::Tensor ctl, torch::Tensor ws);\n"
        "void ews_route_launch(torch::Tensor ids, int64_t E, int64_t I, int64_t H, int64_t b32, int64_t b64, "
        "int64_t b128, int64_t order, int64_t split, torch::Tensor sorted, torch::Tensor tiles, torch::Tensor items1, torch::Tensor items2, "
        "torch::Tensor nitems, torch::Tensor bc, torch::Tensor ctl);\n"
        "void ews_xgather_launch(torch::Tensor x, torch::Tensor sorted, torch::Tensor nitems, int64_t top_k, torch::Tensor xs);",
        cuda_sources=_EWS_CUDA, functions=["ewv_launch", "ews_route_launch", "ews_xgather_launch"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", f"-DET_V3={_ET_V3}"] + (["-DKTRACE"] if tr else []) + [f"-D{d}" for d in defs]
        + (["-Xptxas", "-v"] if os.environ.get("EW_VERBOSE") else []),
        extra_ldflags=["-lcuda"], verbose=bool(os.environ.get("EW_VERBOSE")))


def _ews_scales(sf):
    """e4m3 [E, R, K/16] -> bf16 (scale * 2^100, exact) [E, R/16, K/64, 16 rows, 4 groups]."""
    E, R, KG = sf.shape
    s = (sf.view(torch.float8_e4m3fn).float() * 2.0 ** 100).to(torch.bfloat16)
    return s.reshape(E, R // 16, 16, KG // 4, 4).permute(0, 1, 3, 2, 4).contiguous()


def _ews_w13_perm(R, device):
    """Row order for W13 [gate I rows; up I rows]: 16-row block b = gate rows 8b..8b+7, then up rows 8b..8b+7."""
    I = R // 2
    j = torch.arange(R, device=device)
    b, r = j // 16, j % 16
    return torch.where(r < 8, 8 * b + r, I + 8 * b + r - 8)


def expert_ws_prepare(et_state, w13_sf, w2_sf, w13=None):
    """et_state from expert_tiny_prepare(...) (v2 weights, fp32 global scales); w*_sf the raw E4M3 block scales;
    w13 the raw uint8 [E, 2I, H/2] gate/up weights (repacked here with rows permuted so SwiGLU stays in registers)."""
    assert w13 is not None, "expert_ws_prepare needs the raw w13 (permuted repack for register-local SwiGLU)"
    perm = _ews_w13_perm(w13.shape[1], w13.device)
    assert et_state["layout"] == _ET_LAYOUT, "A2 is shared with expert_tiny_prepare: one bit layout (lib/expert_tiny _ET_V3)"
    st = {"A13": _et_pack_weights(w13[:, perm].contiguous()), "A2": et_state["A2"],
          "S13": _ews_scales(w13_sf[:, perm].contiguous()), "S2": _ews_scales(w2_sf),
          "gs13": et_state["gs13"], "gs2": et_state["gs2"], "none": torch.empty(0, dtype=torch.int32, device=w13_sf.device)}
    _ews_ext()
    return st


def _ews_xtma():
    return next((int(d.split("=")[1]) for d in EWS_DEFS if d.startswith("EWS_XTMA=")), 0)


def _ews_xsorted(m, x, sorted_, nitems, top_k, routes):
    """GEMM1 input: EWS_XTMA 2 chain builds read x gathered into sorted order (a_div 0), else x by token (a_div top_k)"""
    if _ews_xtma() >= 2 and _ews_use_chain(routes):
        if "EWS_ORC=64" in EWS_DEFS:  # lab oracle (wrong results): GEMM1 TMA rows straight from x, no gather cost
            return x, 0
        xs = torch.empty((sorted_.numel(), x.shape[1]), device=x.device, dtype=x.dtype)
        m.ews_xgather_launch(x, sorted_, nitems, top_k, xs)
        return xs, 0
    return x, top_k


def expert_ws(x, local_ids, st, top_k=8, align_experts=256, mode=None, trace=None, order=None, pdl=None):
    """x bf16 [T, H]; local_ids int32 [T, top_k] (-1 = not on this GPU). Returns bf16 [T * top_k, H] per route."""
    T, K = x.shape
    m = _ews_ext(T * top_k)
    mode = EWS_MODE if mode is None else mode
    order = EWS_ORDER if order is None else order
    if _ews_order(T * top_k):  # EWS_CHAIN: each CTA's item sequence must never go back up in instance width (order 1: by route count)
        order = _ews_order(T * top_k)
    pdl = EWS_PDL if pdl is None else pdl
    E = st["A13"].shape[0]
    I = st["A13"].shape[1] * 16 // 2
    H = st["A2"].shape[1] * 16
    routes = T * top_k
    dev = x.device
    max_tiles = (routes + 255) // 256 + E  # sum_e ceil(c_e / 256) <= routes / 256 + E
    sorted_ = torch.empty(routes, dtype=torch.int32, device=dev)
    tiles = torch.empty((max_tiles, 4), dtype=torch.int32, device=dev)
    items1 = torch.empty(max_tiles * (I // 64), dtype=torch.int32, device=dev)
    sarg, sp = _ews_split_arg()
    items2 = torch.empty(max_tiles * (H // 128) + (_ews_splitk() - 1) * sp, dtype=torch.int32, device=dev)
    nitems = torch.empty(5, dtype=torch.int32, device=dev)  # [n1, n2 (+ split pieces), 0, split GEMM2 items, local routes]
    bc = torch.empty(((routes + 2047) // 2048, 64), dtype=torch.int32, device=dev)
    ctl = torch.empty((1 + 1024 + sp if sp else max_tiles + 1) if pdl else 0, dtype=torch.int32, device=dev)
    assert pdl or not sp, "expert_ws: EWS_SPLIT_S needs pdl (counters live in ctl)"
    ws_ = torch.empty(sp * _ews_splitk() * 256 * 128 if sp else 0, dtype=torch.float32, device=dev)  # fp32 pieces, <= 128 per thread
    m.ews_route_launch(local_ids, E, I, H, *EWS_MODES[mode][:3], order, sarg, sorted_, tiles, items1, items2, nitems, bc, ctl)
    if trace is not None:
        trace[0] = torch.zeros(items1.numel() * 16, dtype=torch.int64, device=dev)  # lib/ktrace.py rows
        trace[1] = torch.zeros(items2.numel() * 16, dtype=torch.int64, device=dev)
        trace[2] = (tiles, nitems)
    tr = trace if trace is not None else (st["none"], st["none"])
    g1, g2 = items1, items2  # grid = the view's length (EWS_LOOP: / EWS_LOOP)
    if EWS_BOUND:
        b = EWS_MODES[mode][:3]
        g1 = items1[:min(items1.numel(), _ews_item_bound(routes, E, I // 64, *b))]
        g2 = items2[:min(items2.numel(), _ews_item_bound(routes, E, H // 128, *b) + (_ews_splitk() - 1) * sp)]
    hs = torch.empty((routes, I), device=dev, dtype=torch.bfloat16)
    x1, d1 = _ews_xsorted(m, x, sorted_, nitems, top_k, routes)
    m.ewv_launch(x1, sorted_, tiles, g1, nitems[0:1], st["A13"], st["S13"], st["gs13"], hs, routes, d1, I,
                 2 * I, True, mode, tr[0], ctl, ws_)
    y = torch.empty((routes, H), device=dev, dtype=torch.bfloat16)
    m.ewv_launch(hs, sorted_, tiles, g2, nitems[1:2], st["A2"], st["S2"], st["gs2"], y, routes, 0, H, H, False,
                 mode, tr[1], ctl, ws_)
    return y


def _ews_selfcheck(M=600, H=4096, I=4096):
    """Random NVFP4 experts with skewed routing vs an FP32 reference, per route (rel L2 < 1e-2)."""
    import math
    torch.manual_seed(0)
    E = 32
    def rnd(rows, k):
        w = torch.randint(0, 256, (E, rows, k // 2), dtype=torch.uint8, device="cuda")
        sf = torch.exp2(7 + 0.4 * torch.randn(E, rows, k // 16, device="cuda")).clamp(8, 448).to(torch.float8_e4m3fn)
        return w, sf, torch.full((E,), 1 / math.sqrt(8.6 * 128 * 128 * k), device="cuda")
    w13, s13, g13 = rnd(2 * I, H)
    w2, s2, g2 = rnd(H, I)
    et = expert_tiny_prepare(w13, s13, g13, w2, s2, g2, torch.zeros(H, device="cuda", dtype=torch.bfloat16))
    st = expert_ws_prepare(et, s13, s2, w13)
    x = torch.randn(M, H, device="cuda").to(torch.bfloat16)
    ids = torch.stack([torch.randperm(64, device="cuda")[:8] for _ in range(M)]).int()  # half the slots elsewhere
    ids[: M // 2, 0] = 3  # a hot expert (300 routes: a full tile and a partial one)
    ids[: 40, 1] = 5
    local = torch.where(ids < E, ids, torch.full_like(ids, -1))
    y = expert_ws(x, local, st).float().view(M, 8, H)
    grid = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    def deq(p, sf, gs):
        c = torch.stack((p & 15, p >> 4), -1).flatten(-2).long()
        v = grid[c & 7] * torch.where(c >= 8, -1.0, 1.0)
        return (v.view(*v.shape[:-1], -1, 16) * (sf.float() * gs).unsqueeze(-1)).flatten(-2)
    num = den = 0.0
    for e in range(E):
        t, s = (local == e).nonzero(as_tuple=True)
        if len(t) == 0:
            continue
        h = x[t].float() @ deq(w13[e], s13[e], g13[e]).T
        r = (torch.nn.functional.silu(h[:, :I]) * h[:, I:]).bfloat16().float() @ deq(w2[e], s2[e], g2[e]).T
        num += float((y[t, s] - r).pow(2).sum()); den += float(r.pow(2).sum())
    err = math.sqrt(num / den)
    print(f"expert_ws self-check M={M}: rel L2 {err:.2e}", flush=True)
    assert err < 1e-2
    return err


if __name__ == "__main__":  # self-check on a GPU: python lib/expert_ws.py (after bundling the include)
    for m in (100, 600):
        _ews_selfcheck(M=m)


# ---- end lib/expert_ws.py ----
# ---- begin lib/expert_ws_small.py (bundled from okc/lib) ----
"""NVFP4 routed experts, 2-32 tokens: warp-specialized bulk-copy kernel (moe lane, Oct 23), H200.

Used by: muse_moe_w4a16 (bs 8-32); candidate for muse_decode_layer at T = 8..32. Owner: moe lane.
Builds on lib/expert_grouped.py + lib/expert_tiny.py (same v2 weights, route, post). Call
expert_tiny_prepare(...), then expert_ws_small_prepare(st) once (adds a per-row-group copy of the weights,
+~0.8 GB for 32 experts), then expert_ws_small(...) or expert_nvfp4_ws(...) per call.

Kernel: per CTA 4 consumer warps (one 16-row tile each: decode + mma only), 1 copy warp (one lane issues
one bulk async copy of the whole stage's weights (8 KB gated) + one of its scales, lanes issue one 256-B
copy per token row), 1 scale warp (turns each landed stage's E4M3 bytes into bf16 pairs in smem). The
mbarrier ring (3 stages, 128-wide K) runs continuously across a CTA's work items. GEMM2 is launched with
programmatic dependent launch: its first stages of weights stream during GEMM1's tail.
Consumer K-loop: 322 SASS instructions per 128-k stage (2.5 per weight) vs 408 (3.2) in expert_grouped.
Lesson: one bulk copy per 1 KB tile (24 per stage) left copies queueing (dry-run 3.9 TB/s, ~5 us
effective latency); contiguous per-stage blocks (2 copies + token rows) fixed it.
Measured (moe problem, our H200, local judge, whole MoE us): bs8 ~99, bs16 ~108, bs32 ~183
(expert_grouped: 99.5 / 117 / 192). At 128/256 tokens it loses (267 / 356 vs 250 / 325): use expert_grouped.
"""
# ---- begin lib/expert_grouped.py (bundled from okc/lib) ----
"""NVFP4 routed experts for 2+ tokens (bs 8-256 decode/verify; prefill turns), H200.

Used by: muse_moe_w4a16 (bs 8-256: its v4 submission), muse_prefill_layer (cold experts, <= ~1K routes).
Owner: moe lane. Same packed weights (v2, bit-scattered), routing and post kernels as lib/expert_tiny.py:
call expert_tiny_prepare(...) once, then expert_grouped(...) or expert_nvfp4(...) (picks by token count:
expert_tiny at 1 token, this kernel above) per call.

Kernel ("pipe2"): CTA = 4 warps on 4 consecutive 16-row tiles of one expert, full K. Work items are
(expert, row group, token group of 8*TN), ordered so one row group's token groups run on adjacent CTAs
(the weight tile is re-read from L2, not HBM). Each pipeline stage (cp.async, STAGES deep) holds a
128-wide K slice: every warp's A fragments (gate and up), their scale words and the [8*TN tokens][128 k]
activation slice (rows padded by 16 B so ldmatrix.x4 is bank-conflict free). Each warp converts its
16 rows' scale bytes to bf16 pairs once per 64-k sub-chunk into shared memory (not once per lane).
Copy sources advance by pointer increments.

Measured (moe problem, our H200, Oct 23, both GEMMs + glue, local judge us): bs8 ~103, bs16 ~103, bs32 ~168,
bs128 ~263, bs256 ~384 (lean Marlin: 107 / 125 / 207 / 316 / 456). Instruction-issue bound: ~3.4
instructions per weight (decode + scale ~1.9, copy / address / loop ~1.0-1.5).
"""
import torch
from torch.utils.cpp_extension import load_inline

_EG_CUDA = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>

__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
// scale byte s of word w -> bf16 pair (scale * 2^100, twice)
__device__ __forceinline__ uint32_t scale_pair(uint32_t w, int s) {
  uint32_t p;
  uint32_t sel = 0x4040u | (uint32_t)s | ((uint32_t)s << 8);
  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(p) : "r"(w), "r"(sel));
  return p * 16u + 0x6E006E00u;
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// v2 bit-scattered layout (see lib/expert_tiny.py)
#ifndef ET_V3
#define ET_V3 0
#endif
__device__ __forceinline__ void frag2(uint32_t q, uint32_t sg, uint32_t sg8, uint32_t* a) {
  if (ET_V3) {  // v3 layout (lib/expert_tiny.py _ET_V3_POS): 4 shifts + 5 LOP3 per 8 weights, same values
    const uint32_t t2 = q << 2, t6 = q << 6, r6 = q >> 6, r12 = __funnelshift_l(q, q, 12);
    a[0] = bmul2(q & 0x81C081C0u, sg); a[1] = bmul2((t2 & 0x80C080C0u) | (r6 & 0x01000100u), sg8);
    a[2] = bmul2(t6 & 0x81C081C0u, sg); a[3] = bmul2(r12 & 0x81C081C0u, sg8);
    return;
  }
  a[0] = bmul2(q & 0x81C081C0u, sg);
  a[1] = bmul2((q << 3) & 0x81C081C0u, sg8);
  a[2] = bmul2(((q << 6) & 0x01C001C0u) | ((q << 1) & 0x80008000u), sg);
  a[3] = bmul2(((q >> 3) & 0x01C001C0u) | ((q << 2) & 0x80008000u), sg8);
}
__device__ __forceinline__ void ldsm4(unsigned addr, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

template <int TN, bool GATED, int WARPS, int STAGES, int SUB>
__global__ void __launch_bounds__(WARPS * 32) eg_gemm(
    const __nv_bfloat16* __restrict__ B, const int* __restrict__ tok, const int* __restrict__ cnt,
    const uint4* __restrict__ A, const uint32_t* __restrict__ S, const float* __restrict__ gs,
    __nv_bfloat16* __restrict__ out, int CAP, int N, int K) {
  constexpr int NT = 8 * TN, ROWB = SUB * 128 + 16, NG = GATED ? 2 : 1;
  constexpr int A_BYTES = WARPS * NG * SUB * 32 * 16, S_BYTES = WARPS * NG * SUB * 16 * 4, B_BYTES = NT * ROWB;
  constexpr int STAGE = A_BYTES + S_BYTES + B_BYTES;
  constexpr int NTH = WARPS * 32;
  extern __shared__ __align__(16) unsigned char smem[];
  __shared__ int stok[NT];
  __shared__ uint4 spair[WARPS][NG][16];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tid = threadIdx.x;
  const int g = lane >> 2, q4 = lane & 3;
  const int tiles = N / 16, groups = tiles / WARPS, chunks64 = K / 64, chunks = K / (64 * SUB);
  const int ROWT = GATED ? 2 * tiles : tiles;
  int my_cnt = cnt[lane];
  int my_ng = (my_cnt + NT - 1) / NT;
  int my_w = my_ng * groups, incl = my_w;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
  const int total = __shfl_sync(0xffffffffu, incl, 31);
  const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem);
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    int e = __ffs(__ballot_sync(0xffffffffu, incl > item)) - 1;
    int base = __shfl_sync(0xffffffffu, incl - my_w, e);
    int ng = __shfl_sync(0xffffffffu, my_ng, e);
    int ce = __shfl_sync(0xffffffffu, my_cnt, e);
    int local = item - base, grp = local / ng, t0 = (local % ng) * NT;
    float scale = gs[e] * 67108864.0f;
    const int j0 = grp * WARPS;
    __syncthreads();
    for (int i = tid; i < NT; i += NTH) {
      int ti = t0 + i;
      stok[i] = ti < ce ? (GATED ? tok[e * CAP + ti] : e * CAP + ti) : -1;
    }
    __syncthreads();
    constexpr int AP = WARPS * NG * SUB * 32 / NTH;
    constexpr int SPC = WARPS * NG * SUB * 4;
    constexpr int BPR = SUB * 8;
    constexpr int BP = (NT * BPR + NTH - 1) / NTH;
    const uint4* a_src[AP]; unsigned a_dst[AP];
#pragma unroll
    for (int i = 0; i < AP; ++i) {
      int p = tid + i * NTH;
      int l = p % 32, sub = (p / 32) % SUB, h = (p / (32 * SUB)) % NG, w = p / (32 * SUB * NG);
      a_src[i] = A + (((size_t)e * ROWT + j0 + w + h * tiles) * chunks64 + sub) * 32 + l;
      a_dst[i] = p * 16;
    }
    const bool s_on = tid < SPC;
    const uint32_t* s_src = S;
    if (s_on) {
      int piece = tid % 4, sub = (tid / 4) % SUB, h = (tid / (4 * SUB)) % NG, w = tid / (4 * SUB * NG);
      s_src = S + (((size_t)e * ROWT + j0 + w + h * tiles) * chunks64 + sub) * 16 + piece * 4;
    }
    const __nv_bfloat16* b_src[BP]; unsigned b_dst[BP]; int b_n[BP];
#pragma unroll
    for (int i = 0; i < BP; ++i) {
      int p = tid + i * NTH;
      int r = p / BPR, piece = p % BPR;
      int row = p < NT * BPR ? stok[r] : -1;
      b_n[i] = p < NT * BPR ? (row >= 0 ? 16 : 0) : -1;
      b_src[i] = B + (size_t)(row < 0 ? 0 : row) * K + piece * 8;
      b_dst[i] = A_BYTES + S_BYTES + r * ROWB + piece * 16;
    }
    auto stage = [&](int c, int slot) {
      if (c < chunks) {
        unsigned st = sbase + slot * STAGE;
#pragma unroll
        for (int i = 0; i < AP; ++i)
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(st + a_dst[i]), "l"(a_src[i]));
        if (s_on)
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(st + A_BYTES + tid * 16), "l"(s_src));
#pragma unroll
        for (int i = 0; i < BP; ++i)
          if (b_n[i] >= 0)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(st + b_dst[i]), "l"(b_src[i]), "r"(b_n[i]));
#pragma unroll
        for (int i = 0; i < AP; ++i) a_src[i] += SUB * 32;
        s_src += SUB * 16;
#pragma unroll
        for (int i = 0; i < BP; ++i) b_src[i] += SUB * 64;
      }
      asm volatile("cp.async.commit_group;");
    };
    float acc[TN][4], acu[TN][4];
#pragma unroll
    for (int t = 0; t < TN; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) { acc[t][i] = 0.f; acu[t][i] = 0.f; }
#pragma unroll
    for (int c = 0; c < STAGES - 1; ++c) stage(c, c);
    int rd = 0, wr = STAGES - 1;
    for (int c = 0; c < chunks; ++c) {
      asm volatile("cp.async.wait_group %0;" :: "n"(STAGES - 2));
      __syncthreads();
      stage(c + STAGES - 1, wr);
      wr = wr + 1 == STAGES ? 0 : wr + 1;
      const unsigned char* st = smem + rd * STAGE;
      const unsigned bbase = sbase + rd * STAGE + A_BYTES + S_BYTES;
      rd = rd + 1 == STAGES ? 0 : rd + 1;
#pragma unroll
      for (int sub = 0; sub < SUB; ++sub) {
        const uint4 wg = reinterpret_cast<const uint4*>(st)[((warp * NG + 0) * SUB + sub) * 32 + lane];
        uint4 wu = wg;
        if (GATED) wu = reinterpret_cast<const uint4*>(st)[((warp * NG + 1) * SUB + sub) * 32 + lane];
        const uint32_t* sw = reinterpret_cast<const uint32_t*>(st + A_BYTES);
        if (NG == 2 || lane < 16) {
          const int h = NG == 2 ? (lane >> 4) : 0, r = lane & 15;
          const uint32_t w = sw[((warp * NG + h) * SUB + sub) * 16 + r];
          spair[warp][h][r] = make_uint4(scale_pair(w, 0), scale_pair(w, 1), scale_pair(w, 2), scale_pair(w, 3));
        }
        __syncwarp();
        const uint4 pg = spair[warp][0][g], pg8 = spair[warp][0][g + 8];
        uint4 pu = pg, pu8 = pg8;
        if (GATED) { pu = spair[warp][1][g]; pu8 = spair[warp][1][g + 8]; }
        __syncwarp();
        const uint32_t wgs[4] = {wg.x, wg.y, wg.z, wg.w}, wus[4] = {wu.x, wu.y, wu.z, wu.w};
        const uint32_t sgs[4] = {pg.x, pg.y, pg.z, pg.w}, sg8s[4] = {pg8.x, pg8.y, pg8.z, pg8.w};
        const uint32_t sus[4] = {pu.x, pu.y, pu.z, pu.w}, su8s[4] = {pu8.x, pu8.y, pu8.z, pu8.w};
#pragma unroll
        for (int sp = 0; sp < 2; ++sp) {
          uint32_t a0[4], a1[4], u0[4], u1[4];
          frag2(wgs[2 * sp], sgs[2 * sp], sg8s[2 * sp], a0);
          frag2(wgs[2 * sp + 1], sgs[2 * sp + 1], sg8s[2 * sp + 1], a1);
          if (GATED) {
            frag2(wus[2 * sp], sus[2 * sp], su8s[2 * sp], u0);
            frag2(wus[2 * sp + 1], sus[2 * sp + 1], su8s[2 * sp + 1], u1);
          }
#pragma unroll
          for (int t = 0; t < TN; ++t) {
            if (t0 + t * 8 < ce) {
              int mi = lane >> 3, r = lane & 7;
              uint32_t b[4];
              ldsm4(bbase + (t * 8 + r) * ROWB + (sub * 64 + sp * 32 + mi * 8) * 2, b);
              mma16816(acc[t], a0, b[0], b[1]);
              mma16816(acc[t], a1, b[2], b[3]);
              if (GATED) { mma16816(acu[t], u0, b[0], b[1]); mma16816(acu[t], u1, b[2], b[3]); }
            }
          }
        }
      }
    }
    asm volatile("cp.async.wait_group 0;");
    const int j = j0 + warp;
#pragma unroll
    for (int t = 0; t < TN; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int tokn = t0 + t * 8 + 2 * q4 + (i & 1);
        int row = j * 16 + g + (i >> 1) * 8;
        if (tokn < ce) {
          float v;
          if (GATED) {
            float gv = __bfloat162float(__float2bfloat16(acc[t][i] * scale));
            float uv = __bfloat162float(__float2bfloat16(acu[t][i] * scale));
            v = gv / (1.f + __expf(-gv)) * uv;
          } else {
            v = acc[t][i] * scale;
          }
          out[(size_t)(e * CAP + tokn) * N + row] = __float2bfloat16(v);
        }
      }
  }
}

template <int TN, bool G, int ST>
static void eg_run(torch::Tensor& B, torch::Tensor& tok, torch::Tensor& cnt, torch::Tensor& A, torch::Tensor& S,
                   torch::Tensor& gs, torch::Tensor& out, int CAP, int N, int K, int grid) {
  constexpr int W = 4, SB = 2, NG = G ? 2 : 1;
  constexpr int STAGE = W * NG * SB * 32 * 16 + W * NG * SB * 16 * 4 + 8 * TN * (SB * 128 + 16);
  constexpr int SM = STAGE * ST;
  auto f = eg_gemm<TN, G, W, ST, SB>;
  cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
  f<<<grid, W * 32, SM, c10::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)B.data_ptr(), tok.data_ptr<int>(), cnt.data_ptr<int>(),
      (const uint4*)A.data_ptr(), (const uint32_t*)S.data_ptr(), gs.data_ptr<float>(),
      (__nv_bfloat16*)out.data_ptr(), CAP, N, K);
}

void eg_launch(torch::Tensor B, torch::Tensor tok, torch::Tensor cnt, torch::Tensor A, torch::Tensor S,
               torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t K, int64_t tn, bool gated,
               int64_t grid, int64_t stages) {
  TORCH_CHECK(K % 128 == 0 && N % 64 == 0, "expert_grouped: K % 128 and N % 64 must be 0");
#define R(TN, G, ST) eg_run<TN, G, ST>(B, tok, cnt, A, S, gs, out, (int)CAP, (int)N, (int)K, (int)grid)
#define T2(G, ST) do { if (tn == 1) R(1, G, ST); else if (tn == 2) R(2, G, ST); else R(4, G, ST); } while (0)
  if (gated) { if (stages == 4) T2(true, 4); else T2(true, 3); }
  else       { if (stages == 4) T2(false, 4); else T2(false, 3); }
#undef R
#undef T2
}
"""

_eg_mod = None


def _eg_ext():
    global _eg_mod
    if _eg_mod is None:
        decl = ("void eg_launch(torch::Tensor B, torch::Tensor tok, torch::Tensor cnt, torch::Tensor A, torch::Tensor S, "
                "torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t K, int64_t tn, bool gated, "
                "int64_t grid, int64_t stages);")
        _eg_mod = load_inline("okc_expert_grouped_v2" + ("_v3" if _ET_V3 else ""), cpp_sources=decl, cuda_sources=_EG_CUDA, functions=["eg_launch"],
                              extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", f"-DET_V3={_ET_V3}"])
    return _eg_mod


def expert_grouped(x, local_ids, weights, st, grid=1320, tn=None, warps=4, stages=3, eps=1e-8):
    """Same contract as expert_tiny: x bf16 [T, H]; local_ids int32 [T, 8] (this GPU's expert index; -1 or
    >= E if not here); weights fp32 [T, 8]; st from expert_tiny_prepare. Returns bf16 [T, H].
    tn = 8-token tiles per work item (default 1 up to 32 tokens, else 2); warps is fixed at 4."""
    assert warps == 4 and st.get("layout") == _ET_LAYOUT, "expert_grouped: 4 warps, weights from expert_tiny_prepare"
    M, H = x.shape
    I, E = st["I"], st["E"]
    assert E == 32, "the kernel's active-expert prefix is one warp wide"
    dev = x.device
    tok, cnt, pos = _et_routes(local_ids, M, E)
    tn = tn or (1 if M <= 32 else 2)
    ext = _eg_ext()
    inter = torch.empty((E * M, I), dtype=torch.bfloat16, device=dev)
    ext.eg_launch(x, tok, cnt, st["A13"], st["S13"], st["gs13"], inter, M, I, H, tn, True, grid, stages)
    y = torch.empty((E * M, H), dtype=torch.bfloat16, device=dev)
    ext.eg_launch(inter, tok, cnt, st["A2"], st["S2"], st["gs2"], y, M, H, I, tn, False, grid, stages)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    _et_post[(M,)](y, pos, weights, st["norm_w32"], out, H=H, EPS=eps, num_warps=8)
    return out


def expert_nvfp4(x, local_ids, weights, st, eps=1e-8):
    """The moe lane's best kernel per token count (a shape, so graph-safe): expert_tiny at 1 token,
    expert_grouped above (= muse_moe_w4a16 v4)."""
    if x.shape[0] <= 1:
        return expert_tiny(x, local_ids, weights, st, eps=eps)
    return expert_grouped(x, local_ids, weights, st, eps=eps)


if __name__ == "__main__":  # self-check on a GPU: python lib/expert_grouped.py (after bundling the include)
    for m in (2, 33, 96):
        _et_selfcheck(expert_grouped, M=m)
    _et_selfcheck(expert_grouped, M=96, tn=4)
    _et_selfcheck(expert_nvfp4, M=1)
# ---- end lib/expert_grouped.py ----
import torch
from torch.utils.cpp_extension import load_inline

_WS_CUDA = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>

__device__ __forceinline__ uint32_t bmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ uint32_t scale_pair(uint32_t w, int s) {
  uint32_t p;
  uint32_t sel = 0x4040u | (uint32_t)s | ((uint32_t)s << 8);
  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(p) : "r"(w), "r"(sel));
  return p * 16u + 0x6E006E00u;
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#ifndef ET_V3
#define ET_V3 0
#endif
__device__ __forceinline__ void frag2(uint32_t q, uint32_t sg, uint32_t sg8, uint32_t* a) {
  if (ET_V3) {  // v3 layout (lib/expert_tiny.py _ET_V3_POS): 4 shifts + 5 LOP3 per 8 weights, same values
    const uint32_t t2 = q << 2, t6 = q << 6, r6 = q >> 6, r12 = __funnelshift_l(q, q, 12);
    a[0] = bmul2(q & 0x81C081C0u, sg); a[1] = bmul2((t2 & 0x80C080C0u) | (r6 & 0x01000100u), sg8);
    a[2] = bmul2(t6 & 0x81C081C0u, sg); a[3] = bmul2(r12 & 0x81C081C0u, sg8);
    return;
  }
  a[0] = bmul2(q & 0x81C081C0u, sg);
  a[1] = bmul2((q << 3) & 0x81C081C0u, sg8);
  a[2] = bmul2(((q << 6) & 0x01C001C0u) | ((q << 1) & 0x80008000u), sg);
  a[3] = bmul2(((q >> 3) & 0x01C001C0u) | ((q << 2) & 0x80008000u), sg8);
}
__device__ __forceinline__ void ldsm4(unsigned addr, uint32_t* r) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mbar_init(uint32_t bar, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(n));
}
__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}"
               :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}

template <int TN, bool GATED, int WARPS, int STAGES>
__global__ void __launch_bounds__((WARPS + 2) * 32) ws_gemm(
    const __nv_bfloat16* __restrict__ B, const int* __restrict__ tok, const int* __restrict__ cnt,
    const uint4* __restrict__ A, const uint32_t* __restrict__ S, const float* __restrict__ gs,
    __nv_bfloat16* __restrict__ out, int CAP, int N, int K, int dry, int pdl) {
  // warps 0..WARPS-1 consume (decode + mma), warp WARPS issues bulk copies, warp WARPS+1 turns each
  // landed stage's scale bytes into bf16 pairs (so consumers only issue independent shared loads).
  constexpr int NT = 8 * TN, SUB = 2, ROWB = SUB * 128 + 16, NG = GATED ? 2 : 1;
  constexpr int A_TILE = SUB * 512, S_TILE = SUB * 64, NSW = WARPS * NG * SUB * 16;
  constexpr int A_BYTES = WARPS * NG * A_TILE, S_BYTES = WARPS * NG * S_TILE, P_BYTES = NSW * 16, B_BYTES = NT * ROWB;
  constexpr int STAGE = A_BYTES + S_BYTES + P_BYTES + B_BYTES;
  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ __align__(8) uint64_t full[STAGES], ready[STAGES], empty[STAGES];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, q4 = lane & 3;
  const int tiles = N / 16, groups = tiles / WARPS, chunks64 = K / 64, chunks = K / 128;
  const int ROWT = GATED ? 2 * tiles : tiles;
  const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem);
  const unsigned fb = (unsigned)__cvta_generic_to_shared(full), rb = (unsigned)__cvta_generic_to_shared(ready),
                 eb = (unsigned)__cvta_generic_to_shared(empty);
  if (GATED && pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES; ++s) { mbar_init(fb + 8 * s, 1); mbar_init(rb + 8 * s, 1); mbar_init(eb + 8 * s, WARPS); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  int my_cnt = cnt[lane];
  int my_ng = (my_cnt + NT - 1) / NT;
  int my_w = my_ng * groups, incl = my_w;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += v; }
  const int total = __shfl_sync(0xffffffffu, incl, 31);

  if (warp == WARPS + 1) {  // ---------------- scale-pair warp
    int nst = 0;
    for (int item = blockIdx.x; item < total; item += gridDim.x) nst += chunks;
    for (int it = 0; it < nst; ++it) {
      const int slot = it % STAGES;
      mbar_wait(fb + 8 * slot, (it / STAGES) & 1);
      const uint32_t* sw = reinterpret_cast<const uint32_t*>(smem + slot * STAGE + A_BYTES);
      uint4* pp = reinterpret_cast<uint4*>(smem + slot * STAGE + A_BYTES + S_BYTES);
#pragma unroll
      for (int i = lane; i < NSW; i += 32) {
        const uint32_t w = sw[i];
        pp[i] = make_uint4(scale_pair(w, 0), scale_pair(w, 1), scale_pair(w, 2), scale_pair(w, 3));
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(rb + 8 * slot);
    }
    return;
  }
  if (warp == WARPS) {  // ---------------- copy warp
    int it = 0;
    for (int item = blockIdx.x; item < total; item += gridDim.x) {
      int e = __ffs(__ballot_sync(0xffffffffu, incl > item)) - 1;
      int base = __shfl_sync(0xffffffffu, incl - my_w, e);
      int ng = __shfl_sync(0xffffffffu, my_ng, e);
      int ce = __shfl_sync(0xffffffffu, my_cnt, e);
      int local = item - base, grp = local / ng, t0 = (local % ng) * NT;
      const int nvalid = min(NT, ce - t0);
      const int j0 = grp * WARPS;
      // contiguous per-(expert, row group) layout: one stage = one A_BYTES block + one S_BYTES block
      const char* a_src = reinterpret_cast<const char*>(A) + ((size_t)e * groups + grp) * chunks * A_BYTES;
      const char* s_src = reinterpret_cast<const char*>(S) + ((size_t)e * groups + grp) * chunks * S_BYTES;
      const char* b_src = nullptr;
      if (lane < nvalid) {
        int ti = t0 + lane;
        int r = GATED ? tok[e * CAP + ti] : e * CAP + ti;
        b_src = reinterpret_cast<const char*>(B + (size_t)r * K);
      }
      const uint32_t bytes = A_BYTES + S_BYTES + nvalid * 256;
      // PDL: the first item's first stages of weights + scales do not depend on the previous kernel; issue
      // them, then wait for it before any activation copy.
      const int pre = (!GATED && pdl && it == 0) ? min(STAGES, chunks) : 0;
      for (int c = 0; c < pre; ++c) {
        const uint32_t bar = fb + 8 * c, st = sbase + c * STAGE;
        if (lane == 0) {
          mbar_expect(bar, bytes);
          bulk_g2s(st, a_src + (size_t)c * A_BYTES, A_BYTES, bar);
          bulk_g2s(st + A_BYTES, s_src + (size_t)c * S_BYTES, S_BYTES, bar);
        }
      }
      if (!GATED && pdl && it == 0) asm volatile("griddepcontrol.wait;" ::: "memory");
      __syncwarp();
      for (int c = 0; c < chunks; ++c, ++it) {
        const int slot = it % STAGES;
        const uint32_t bar = fb + 8 * slot;
        const uint32_t st = sbase + slot * STAGE;
        if (c >= pre) {
          if (it >= STAGES) mbar_wait(eb + 8 * slot, ((it / STAGES) - 1) & 1);
          if (lane == 0) mbar_expect(bar, bytes);
          __syncwarp();
          if (lane == 0) bulk_g2s(st, a_src + (size_t)c * A_BYTES, A_BYTES, bar);
          if (lane == 1) bulk_g2s(st + A_BYTES, s_src + (size_t)c * S_BYTES, S_BYTES, bar);
        }
        if (lane < nvalid) bulk_g2s(st + A_BYTES + S_BYTES + P_BYTES + lane * ROWB, b_src + (size_t)c * 256, 256, bar);
      }
    }
    return;
  }

  // ---------------- consumer warps
  int it = 0;
  const int mi = lane >> 3, r8 = lane & 7;
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    int e = __ffs(__ballot_sync(0xffffffffu, incl > item)) - 1;
    int base = __shfl_sync(0xffffffffu, incl - my_w, e);
    int ng = __shfl_sync(0xffffffffu, my_ng, e);
    int ce = __shfl_sync(0xffffffffu, my_cnt, e);
    int local = item - base, grp = local / ng, t0 = (local % ng) * NT;
    const float scale = gs[e] * 67108864.0f;
    const int j = grp * WARPS + warp;
    // two accumulator sets (even / odd k16 steps) halve the dependent HMMA chain per stage
    float acc[TN][4], acu[TN][4], acc2[TN][4], acu2[TN][4];
#pragma unroll
    for (int t = 0; t < TN; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) { acc[t][i] = 0.f; acu[t][i] = 0.f; acc2[t][i] = 0.f; acu2[t][i] = 0.f; }
    for (int c = 0; c < chunks; ++c, ++it) {
      const int slot = it % STAGES;
      const uint32_t par = (it / STAGES) & 1;
      mbar_wait(rb + 8 * slot, par);
      mbar_wait(fb + 8 * slot, par);
      if (dry) { __syncwarp(); if (lane == 0) mbar_arrive(eb + 8 * slot); continue; }
      const unsigned char* st = smem + slot * STAGE;
      const uint4* wa = reinterpret_cast<const uint4*>(st) + (warp * NG * SUB) * 32 + lane;
      const uint4* pa = reinterpret_cast<const uint4*>(st + A_BYTES + S_BYTES) + (warp * NG * SUB) * 16 + g;
      const unsigned bbase = sbase + slot * STAGE + A_BYTES + S_BYTES + P_BYTES + r8 * ROWB + mi * 16;
      uint4 W4[NG][SUB], P0[NG][SUB], P8[NG][SUB];
#pragma unroll
      for (int h = 0; h < NG; ++h)
#pragma unroll
        for (int sub = 0; sub < SUB; ++sub) {
          W4[h][sub] = wa[(h * SUB + sub) * 32];
          P0[h][sub] = pa[(h * SUB + sub) * 16];
          P8[h][sub] = pa[(h * SUB + sub) * 16 + 8];
        }
#pragma unroll
      for (int sub = 0; sub < SUB; ++sub) {
        const uint32_t wgs[4] = {W4[0][sub].x, W4[0][sub].y, W4[0][sub].z, W4[0][sub].w};
        const uint32_t sgs[4] = {P0[0][sub].x, P0[0][sub].y, P0[0][sub].z, P0[0][sub].w};
        const uint32_t sg8s[4] = {P8[0][sub].x, P8[0][sub].y, P8[0][sub].z, P8[0][sub].w};
        const int hu = NG - 1;
        const uint32_t wus[4] = {W4[hu][sub].x, W4[hu][sub].y, W4[hu][sub].z, W4[hu][sub].w};
        const uint32_t sus[4] = {P0[hu][sub].x, P0[hu][sub].y, P0[hu][sub].z, P0[hu][sub].w};
        const uint32_t su8s[4] = {P8[hu][sub].x, P8[hu][sub].y, P8[hu][sub].z, P8[hu][sub].w};
#pragma unroll
        for (int sp = 0; sp < 2; ++sp) {
          uint32_t a0[4], a1[4], u0[4], u1[4];
          frag2(wgs[2 * sp], sgs[2 * sp], sg8s[2 * sp], a0);
          frag2(wgs[2 * sp + 1], sgs[2 * sp + 1], sg8s[2 * sp + 1], a1);
          if (GATED) {
            frag2(wus[2 * sp], sus[2 * sp], su8s[2 * sp], u0);
            frag2(wus[2 * sp + 1], sus[2 * sp + 1], su8s[2 * sp + 1], u1);
          }
#pragma unroll
          for (int t = 0; t < TN; ++t) {
            if (TN == 1 || t0 + t * 8 < ce) {
              uint32_t b[4];
              ldsm4(bbase + t * 8 * ROWB + (sub * 64 + sp * 32) * 2, b);
              mma16816(acc[t], a0, b[0], b[1]);
              mma16816(acc2[t], a1, b[2], b[3]);
              if (GATED) { mma16816(acu[t], u0, b[0], b[1]); mma16816(acu2[t], u1, b[2], b[3]); }
            }
          }
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(eb + 8 * slot);
    }
#pragma unroll
    for (int t = 0; t < TN; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) { acc[t][i] += acc2[t][i]; acu[t][i] += acu2[t][i]; }
#pragma unroll
    for (int t = 0; t < TN; ++t)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int tokn = t0 + t * 8 + 2 * q4 + (i & 1);
        int row = j * 16 + g + (i >> 1) * 8;
        if (tokn < ce) {
          float v;
          if (GATED) {
            float gv = __bfloat162float(__float2bfloat16(acc[t][i] * scale));
            float uv = __bfloat162float(__float2bfloat16(acu[t][i] * scale));
            v = gv / (1.f + __expf(-gv)) * uv;
          } else {
            v = acc[t][i] * scale;
          }
          out[(size_t)(e * CAP + tokn) * N + row] = __float2bfloat16(v);
        }
      }
  }
}

static int ws_dry = 0, ws_pdl = 1;
void ws_set_dry(int64_t d) { ws_dry = (int)(d & 1); ws_pdl = (d & 2) ? 0 : 1; }
template <int TN, bool G, int W, int ST>
static void ws_run(torch::Tensor& B, torch::Tensor& tok, torch::Tensor& cnt, torch::Tensor& A, torch::Tensor& S,
                   torch::Tensor& gs, torch::Tensor& out, int CAP, int N, int K, int grid) {
  constexpr int NG = G ? 2 : 1;
  constexpr int STAGE = W * NG * 1024 + W * NG * 128 + W * NG * 512 + 8 * TN * 272;
  constexpr int SM = STAGE * ST;
  auto f = ws_gemm<TN, G, W, ST>;
  cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid); cfg.blockDim = dim3((W + 2) * 32); cfg.dynamicSmemBytes = SM;
  cfg.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  const int pdl = ws_pdl;  // GEMM1 triggers early; GEMM2 (launched with the attribute) overlaps its tail
  cfg.attrs = attr; cfg.numAttrs = (!G && pdl) ? 1 : 0;
  cudaLaunchKernelEx(&cfg, f, (const __nv_bfloat16*)B.data_ptr(), (const int*)tok.data_ptr<int>(),
      (const int*)cnt.data_ptr<int>(), (const uint4*)A.data_ptr(), (const uint32_t*)S.data_ptr(),
      (const float*)gs.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), CAP, N, K, ws_dry, pdl);
}

void ws_launch(torch::Tensor B, torch::Tensor tok, torch::Tensor cnt, torch::Tensor A, torch::Tensor S,
               torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t K, int64_t tn, bool gated,
               int64_t grid, int64_t stages, int64_t warps) {
  TORCH_CHECK(K % 128 == 0 && N % (16 * warps) == 0, "ws: K % 128 and N % 64 must be 0");
#define R(TN, G, W, ST) ws_run<TN, G, W, ST>(B, tok, cnt, A, S, gs, out, (int)CAP, (int)N, (int)K, (int)grid)
#define T2(G, W, ST) do { if (tn == 1) R(1, G, W, ST); else if (tn == 2) R(2, G, W, ST); else R(4, G, W, ST); } while (0)
#define S2(G, W) do { if (stages == 3) T2(G, W, 3); else if (stages == 6) T2(G, W, 6); else T2(G, W, 4); } while (0)
#define W2(G) S2(G, 4)
  if (gated) W2(true); else W2(false);
#undef R
#undef T2
#undef S2
#undef W2
}
"""

_ws_mod = None


def _ws_ext():
    global _ws_mod
    if _ws_mod is None:
        decl = ("void ws_launch(torch::Tensor B, torch::Tensor tok, torch::Tensor cnt, torch::Tensor A, torch::Tensor S, "
                "torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t K, int64_t tn, bool gated, "
                "int64_t grid, int64_t stages, int64_t warps);\nvoid ws_set_dry(int64_t d);")
        _ws_mod = load_inline("okc_expert_ws_small" + ("_v3" if _ET_V3 else ""), cpp_sources=decl, cuda_sources=_WS_CUDA, functions=["ws_launch", "ws_set_dry"],
                              extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", f"-DET_V3={_ET_V3}"])
    return _ws_mod


def expert_ws_small_prepare(st):
    """Adds the per-(expert, 4-tile row group) contiguous weight/scale copies the ws kernel streams."""
    for name, ng in (("13", 2), ("2", 1)):
        A, S = st["A" + name], st["S" + name]  # int32 [E, ROWT, K/64, 32, 4], uint8 [E, ROWT, K/64, 16, 4]
        E, ROWT, C64 = A.shape[:3]
        G = ROWT // ng // 4
        st["Aw" + name] = A.view(E, ng, G, 4, C64 // 2, 2, 32, 4).permute(0, 2, 4, 3, 1, 5, 6, 7).contiguous()
        st["Sw" + name] = S.view(E, ng, G, 4, C64 // 2, 2, 16, 4).permute(0, 2, 4, 3, 1, 5, 6, 7).contiguous()
    _ws_ext()
    return st


def expert_ws_small(x, local_ids, weights, st, grid=2640, tn=None, stages=3, eps=1e-8):
    """Same contract as expert_grouped (st from expert_tiny_prepare + expert_ws_small_prepare)."""
    M, H = x.shape
    I, E = st["I"], st["E"]
    assert E == 32 and "Aw13" in st, "expert_ws_small: 32 local experts, call expert_ws_small_prepare(st) first"
    dev = x.device
    tok, cnt, pos = _et_routes(local_ids, M, E)
    tn = tn or (1 if M <= 32 else 2)
    ext = _ws_ext()
    inter = torch.empty((E * M, I), dtype=torch.bfloat16, device=dev)
    ext.ws_launch(x, tok, cnt, st["Aw13"], st["Sw13"], st["gs13"], inter, M, I, H, tn, True, grid, stages, 4)
    y = torch.empty((E * M, H), dtype=torch.bfloat16, device=dev)
    ext.ws_launch(inter, tok, cnt, st["Aw2"], st["Sw2"], st["gs2"], y, M, H, I, tn, False, grid, stages, 4)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    _et_post[(M,)](y, pos, weights, st["norm_w32"], out, H=H, EPS=eps, num_warps=8)
    return out


def expert_nvfp4_ws(x, local_ids, weights, st, eps=1e-8):
    """Best moe-lane kernel per token count (shape-only branch): tiny at 1, ws at 2-32, grouped above."""
    M = x.shape[0]
    if M <= 1:
        return expert_tiny(x, local_ids, weights, st, eps=eps)
    if M <= 32:
        return expert_ws_small(x, local_ids, weights, st, eps=eps)
    return expert_grouped(x, local_ids, weights, st, eps=eps)


def _ws_selfcheck_fn(x, ids, w, st, **kw):
    if "Aw13" not in st:
        expert_ws_small_prepare(st)
    return expert_ws_small(x, ids, w, st, **kw)


if __name__ == "__main__":  # self-check on a GPU: python lib/expert_ws_small.py (after bundling the includes)
    for m in (2, 9, 32, 96):
        _et_selfcheck(_ws_selfcheck_fn, M=m)
# ---- end lib/expert_ws_small.py ----
import os

import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

_EWG_CUDA = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>
#include <stdint.h>
#define DEV __device__ __forceinline__

DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
// EWG_TIE (lab, FlashInfer b8fc135c _w4a16_fence_operand): tied read-write fence pinning decoded A registers ahead of
// the dependent register-A wgmma
DEV void tie(uint32_t* a) { asm volatile("" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])); }
DEV void keep(const uint32_t* a) { asm volatile("" :: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3])); }
template <int NA> DEV void fence_acc(float* d) {
#pragma unroll
  for (int i = 0; i < NA; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
DEV void mbar_init(uint32_t bar, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(n)); }
DEV void mbar_expect(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
// predicated arrive with no branch: a divergent branch between wgmmas makes ptxas serialize them (wait 0)
DEV void mbar_arrive_if(uint32_t bar, bool c) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %1, 0;\n @p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n"
               :: "r"(bar), "r"((uint32_t)c) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory"); }
DEV bool mbar_test(uint32_t bar, uint32_t parity) {  // non-blocking: has this phase completed?
  uint32_t r;
  asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(bar), "r"(parity) : "memory");
  return r != 0;
}
DEV void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n"
               :: "r"(bar), "r"(parity) : "memory");
}
DEV void tma2(uint32_t dst, const CUtensorMap* m, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(dst), "l"((uint64_t)m), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV void tma3(uint32_t dst, const CUtensorMap* m, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"
               :: "r"(dst), "l"((uint64_t)m), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
DEV uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
DEV uint4 ldg_nc(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a));
  return v;
}
DEV uint32_t hm(uint32_t a, __nv_bfloat162 s) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), s);
  return *reinterpret_cast<uint32_t*>(&r);
}
DEV void frag(uint32_t q, __nv_bfloat162 sg, __nv_bfloat162 sg8, uint32_t* a, uint32_t kmh = 67108864u) {
  if (EWG_DRY == 3) { a[0] = q; a[1] = q >> 1; a[2] = q >> 2; a[3] = q >> 3; return; }  // lab: no decode
  if (EWG_V5 == 2) {  // lab v5b layout (_V5B_POS): 2 rotates + 1 IMAD + 5 LOP3
    a[0] = hm(q & 0x81C081C0u, sg);
    a[1] = hm(__funnelshift_l(q, q, 10) & 0x81C081C0u, sg8);
    a[2] = hm(__funnelshift_l(q, q, 13) & 0x81C081C0u, sg);
    a[3] = hm(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, sg8);
    return;
  }
  if (EWG_V5) {  // moex-decode v5 layout (_V5_POS): 1 rotate + 1 shift + 1 IMAD + 5 LOP3 (register 3 = three carry-free copies)
    const uint32_t x6 = __funnelshift_l(q, q, 6);
    a[0] = hm(q & 0x81C081C0u, sg);
    a[1] = hm((q << 3) & 0x81C081C0u, sg8);
    a[2] = hm(x6 & 0x81C081C0u, sg);
    a[3] = hm(((x6 & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, sg8);
    return;
  }
  if (EWG_V3) {  // v3 bit layout (_EWG_V3_POS): 4 shifts (2 left = IMAD, 1 right, 1 rotate) + 5 LOP3 instead of 5 + 6
    uint32_t r6;  // EWG_V3 >= 2: q >> 6 as mul.hi (IMAD.HI, FMA pipe) instead of SHF.R (ALU pipe)
    if (EWG_V3 >= 2) asm("mul.hi.u32 %0, %1, %2;" : "=r"(r6) : "r"(q), "r"(kmh)); else r6 = q >> 6;  // kmh = 2^26, opaque
    const uint32_t t2 = q << 2, t6 = q << 6, r12 = __funnelshift_l(q, q, 12);
    a[0] = hm(q & 0x81C081C0u, sg);
    a[1] = hm((t2 & 0x80C080C0u) | (r6 & 0x01000100u), sg8);
    a[2] = hm(t6 & 0x81C081C0u, sg);
    a[3] = hm(r12 & 0x81C081C0u, sg8);
    return;
  }
  a[0] = hm(q & 0x81C081C0u, sg);
  a[1] = hm((q << 3) & 0x81C081C0u, sg8);
  a[2] = hm(((q << 6) & 0x01C001C0u) | ((q << 1) & 0x80008000u), sg);
  a[3] = hm(((q >> 3) & 0x01C001C0u) | ((q << 2) & 0x80008000u), sg8);
}
DEV void wgmma64(float* d, const uint32_t* a, uint64_t desc) { WGMMA64 }
DEV void wgmma48(float* d, const uint32_t* a, uint64_t desc) { WGMMA48 }
DEV void wgmma32(float* d, const uint32_t* a, uint64_t desc) { WGMMA32 }
DEV void wgmma16(float* d, const uint32_t* a, uint64_t desc) { WGMMA16 }
DEV void wgmma8(float* d, const uint32_t* a, uint64_t desc) { WGMMA8 }
#if EWG_WA  // winmoe-a (Oct 28): padded-width instances for 17-24 / 33-40 / 49-56 token tiles
DEV void wgmma56(float* d, const uint32_t* a, uint64_t desc) { WGMMA56 }
DEV void wgmma40(float* d, const uint32_t* a, uint64_t desc) { WGMMA40 }
DEV void wgmma24(float* d, const uint32_t* a, uint64_t desc) { WGMMA24 }
#endif
template <int NN> DEV void wgmma(float* d, const uint32_t* a, uint64_t desc) {
#if EWG_WA
  if (NN == 64) wgmma64(d, a, desc); else if (NN == 56) wgmma56(d, a, desc); else if (NN == 48) wgmma48(d, a, desc);
  else if (NN == 40) wgmma40(d, a, desc); else if (NN == 24) wgmma24(d, a, desc);
#else
  if (NN == 64) wgmma64(d, a, desc); else if (NN == 48) wgmma48(d, a, desc);
#endif
  else if (NN == 32) wgmma32(d, a, desc); else if (NN == 16) wgmma16(d, a, desc); else wgmma8(d, a, desc);
}
DEV uint64_t bdesc(uint32_t addr) {  // K-major, 128B swizzle, SBO 1024
  return (uint64_t)((addr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
DEV uint32_t s8(uint32_t w, uint32_t sel, uint32_t k16 = 16u) {
  uint32_t p;
  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(p) : "r"(w), "r"(sel));
  if (EWG_V3 >= 3) {  // lab: IMAD (FMA pipe) instead of LEA (ALU pipe)
    uint32_t r;
    asm("mad.lo.u32 %0, %1, %2, 1845521920;" : "=r"(r) : "r"(p), "r"(k16));  // k16 = 16, opaque
    return r;
  }
  return p * 16u + 0x6E006E00u;
}
DEV uint2 s8pair(uint32_t w, uint32_t k16 = 16u) { return make_uint2(s8(w, 0x4140, k16), s8(w, 0x4342, k16)); }
// EWG_SR (moe19): prepare() stores each scale word as rotl([s0 s2 s1 s3], 4), so (s0, s1) already sit at bits 4-11 / 20-27
// and (s2, s3) one rotate away: mask + bias in one LOP3 (bias 0x7000 = exponent 224: scale * 2^104, gsc * 2^22).
// 3 instructions per word instead of 4 (2 PRMT + 2 LEA); positive normal scales (expert_tiny_supported), values exact.
DEV uint2 s8r(uint32_t w, uint32_t m) {  // m = 0x0FF00FF0 in a register (opaque): one LOP3 (w & m) | imm, not two
  return make_uint2((w & m) | 0x70007000u, (__funnelshift_r(w, w, 8) & m) | 0x70007000u);
}
DEV uint32_t word(uint4 w, int k) { return k == 0 ? w.x : k == 1 ? w.y : k == 2 ? w.z : w.w; }
DEV __nv_bfloat162 dup(uint2 s, int k) {
  uint32_t x = k < 2 ? s.x : s.y;
  __nv_bfloat162 b = *reinterpret_cast<__nv_bfloat162*>(&x);
  return (k & 1) ? __high2bfloat162(b) : __low2bfloat162(b);
}
DEV void cp16(uint32_t dst, const void* src, uint32_t n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n) : "memory");
}
template <int OFF> DEV void cp16o(uint32_t dst, const void* src, uint32_t n) {  // moe20: [src + OFF] in the instruction
  asm volatile("cp.async.cg.shared.global [%0], [%1+%3], 16, %2;\n" :: "r"(dst), "l"(src), "r"(n), "n"(OFF) : "memory");
}
DEV void cp_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(bar) : "memory"); }

DEV uint64_t evf_pol() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
// EWG_HP (moe19): hp = the producer's policy, created once before its stage loop (else rebuilt per copy: 6 uniform instrs)
DEV void bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t hp) {
#if EWG_EVF  // lab: weights are read once per call -> L2 evict_first (keeps activations / inter / y resident)
  const uint64_t pol = EWG_HP ? hp : evf_pol();
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
#else
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
#endif
}
DEV uint32_t opaque(uint32_t x) { asm volatile("mov.b32 %0, %0;" : "+r"(x)); return x; }
// moe19: a value ptxas cannot fold or re-derive (opaque()'s mov is seen through): x + (%dynamic_smem_size >> 31), = x
DEV uint32_t opq(uint32_t x) {
  uint32_t ds;
  asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(ds));
  return x + (ds >> 31);
}
DEV int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
#ifdef EWG_TRACE  // lab only (muse_moe_w4a16/lab/moe4/trace.py): per-CTA globaltimer timeline
__device__ unsigned long long ewg_tr[2][8192][14];  // start, first stage, main end, end, smid, active, clock64 start / end,
// consumer warp 0 full-wait clock64 sum, producer thread 0 empty-wait clock64 sum (in-loop: structure, not timing),
// globaltimer at: kernel entry, after the init __syncthreads, consumer after setmaxnreg.inc, producer after setmaxnreg.dec
DEV unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define TR(i, v) ewg_tr[a.gated][a.tri][i] = (v)
// EWG_PRS item trace (lab/moe12/prs_items.py): per ticket item: [0] producer first-stage issue (after its empty wait),
// [1] producer last-stage issue, [2] consumer first stage ready, [3] consumer end (after the epilogue), [4] cta | j << 16,
// [5] producer piece start (before the done poll / first empty wait)
__device__ unsigned long long ewg_it[8192][8];
// per item, first 8 stages: [0][c] producer before its empty wait, [1][c] after it (issue), [2][c] consumer full ready
__device__ unsigned long long ewg_st[8192][3][8];
#else
#define TR(i, v)
#endif

#if EWG_RPROBE
__device__ float ewg_rp[1024 * 4096];
#endif
constexpr int BT = 64;            // token slots per tile
constexpr int BTP = EWG_PRS_BT;   // EWG_PRS tiles (moe20: 8 = every expert's tokens in N = 8 chunks, so PRS is exact at any count)
constexpr int GW = 4096;          // one 64-row group's weights per 128-k stage: [4 tiles][2 halves][32 lanes x 16 B]
#if EWG_S8 || EWG_SD
constexpr int GS = 512;           // its E4M3 block scales: [4 tiles][8 g][half 0 rows g, g + 8; half 1 rows g, g + 8][4 groups]
#else
constexpr int GS = 1024;          // its bf16 scale pairs: [4 tiles][2 halves][16 rows x 4 groups]
#endif
// EWG_SD: scales not in the bulk stream; each consumer thread loads its own 16 E4M3 bytes per stage from global,
// two stages ahead in registers, and converts them (no scale bytes in smem)
constexpr int GSM = EWG_SD ? 0 : GS;
// EWG_ORB (lab oracle, WRONG output): global records / bulk copies EWG_ORB bytes shorter per 64-row group (scale-byte
// compression's byte saving without its decode cost; smem offsets unchanged)
constexpr int GRB = GW + GS - EWG_ORB;
// two builds: V = 0 (any count; N 8-64, EWG_CTAS CTAs per SM) and V = 1 (<= 32 tokens: N <= 32 only, so fewer
// registers and smem per CTA and EWG_CTAS_S CTAs per SM)
// V = 2 (EWG_W1): one consumer warpgroup per CTA (64-row items, half the work per CTA, EWG_CTAS_W CTAs per SM), so
// the last wave's tail is half as long
template <int V> struct Cfg {
  static constexpr int PIPE = V == 2 ? EWG_PIPE_W : V ? EWG_PIPE_S : EWG_PIPE;
  static constexpr int CTAS = V == 2 ? EWG_CTAS_W : V ? EWG_CTAS_S : EWG_CTAS;
  static constexpr int PREG = V == 2 ? EWG_PREG_W : V ? EWG_PREG_S : EWG_PREG;
  static constexpr int CREG = V == 2 ? EWG_CREG_W : V ? EWG_CREG_S : EWG_CREG;
  static constexpr int WG = V == 2 ? 1 : 2;     // consumer warpgroups = 64-row groups per CTA
  static constexpr bool WIDE = V != 1;          // N 48 / 64 builds
};
template <int NN, int V> struct Geo {
  static constexpr int PIPE = Cfg<V>::PIPE;
  static constexpr int XH = (NN < 16 ? NN : (NN + 15) / 16 * 16) * 128;  // one 64-k half of the activation rows (128B swizzle); rows padded to 16 (EWG_WA widths)
  static constexpr int XS = 2 * XH;
  static constexpr int WG = Cfg<V>::WG;
  static constexpr int STAGE = (XS + WG * GW + WG * GSM + 1023) / 1024 * 1024;  // B (128B swizzle) needs 1 KB-aligned stages (E4M3 one-WG records are 4.5 KB)
  static constexpr int S0 = PIPE / STAGE;
  static constexpr int S1 = S0 > 12 ? 12 : S0;
  // EWG_SU 2 (moe19): an odd ring of >= 7 stages drops one so EWG_SU groups stages in pairs
  static constexpr int STAGES = (EWG_SU == 2 && S1 >= 7 && (S1 & 1)) ? S1 - 1 : S1;
};

struct Args {
  const __nv_bfloat16* X; const int* tok; const uint8_t* W0; const uint8_t* W1; const uint8_t* S0; const uint8_t* S1;
  int slot0, NK, K, gated;
  int* done;  // PDL GEMM1 -> GEMM2: per-tile count of finished GEMM1 column blocks (null: off)
  int tile, need;  // this CTA's tile; GEMM1 column blocks per tile
  int tri;   // trace record index (EWG_TRACE)
  const uint8_t* wbase; const CUtensorMap* wmap;  // EWG_TMA: packed records as a [rows, 1 KB] tensor map
  int pdlw;  // EWG_PDL2 (GEMM2 launched early, no counters): 1 = wait for GEMM1 before the first copy, 2 = prefetch the first ring of weights, then wait
#if EWG_SSQ
  float* ssq; const float* ssq_nw;  // EWG_SSQ (moe18): GEMM2 epilogue writes per-16-feature sums of squares (null: off)
#endif
  int ew;  // EWG_EAW (moex/prol): this CTA's first ew stages' weight copies were issued in ewg_body
  int ts_sk, ts_slot;  // EWG_TS (moe23): this CTA is one of ts_sk K pieces of a split item (0 = whole item); its scratch slot
};
#if EWG_TS
// EWG_TS (moe23 lab, mode 2 grid): tail split. The real items (tile x column block) past the last full wave of
// EWG_TS_SL slots are split into sk <= EWG_TS K pieces (sk = largest power of 2 with rem * sk <= slots), so the partial
// last wave becomes one wave of short pieces instead of a few full-life CTAs. Pieces red.add their fp32 accumulators
// into ewg_ts_ws[gated][slot]; the last arriver (counter) reads the sum back, zeroes the slot and runs the normal epilogue.
// The scratch is module-global: two streams must not run this GEMM at once (same rule as EWG_PDL's ctl).
__device__ float ewg_ts_ws[2][EWG_TS_SL][32 * 128];
__device__ int ewg_ts_cnt[2][EWG_TS_SL];
#endif
// EWG_SSQ (moe18 lab, compile-time): GEMM2's epilogue writes ssq[row][f / 16] = sum over its 16 output features f of
// bf16(bf16(y) * nw[f])^2, so the post-norm kernel (_ewg_post_ss) needs no full-row reduction and can split H across CTAs
#if EWG_SSQ
#define SSQ_P , float* __restrict__ ssq, const float* __restrict__ ssq_nw
#define SSQ_A , ssq, ssq_nw
#else
#define SSQ_P
#define SSQ_A
#endif

template <int NN, int V, int PWN = 4, int RN = 0, bool EWB = false>  // RN (moe22): ring stage geometry width (0 = NN); EWB (moex/prol): EWG_EAW prefix
DEV void producer(const Args& a, uint32_t sbase, uint32_t full0, uint32_t empty0, int p, int nvalid, int gc0 = 0,
                  int* claim = nullptr, int* claim_out = nullptr, unsigned long long* its = nullptr, int prei = 0) {
  // prei (EWG_PRS_WF): this item's first prei stages already have their weight copies issued (ring position gc0)
  // gc0 (EWG_PRS): stages this CTA issued before this item (the ring flows across items; 0 = fresh ring)
  using G = Geo<(RN ? RN : NN), V>;
  static_assert(PWN == 4 || NN <= 16, "EWG_PW: N <= 16 tiles only");
  constexpr int RP = NN < 16 ? 1 : (NN + 15) / 16;  // N = 8: threads of rows 8-15 copy nothing (ceil for EWG_WA N 24/40/56)
  const int ch = p & 7, r0 = p >> 3;
  const __nv_bfloat16* src[RP];
  uint32_t n[RP];
#pragma unroll
  for (int i = 0; i < RP; ++i) {
    const int r = r0 + 16 * i;
    const bool ok = r < nvalid && r < NN;
    const int row = ok ? (a.gated ? a.tok[a.slot0 + r] : a.slot0 + r) : 0;
    src[i] = a.X + (size_t)row * a.K + ch * 8;
    n[i] = ok ? 16 : 0;
  }
  const uint32_t swz = ((ch ^ (r0 & 7)) << 4) + r0 * 128;
  // EWG_PW (lab): PWN < 4 producer warps run the loop; lane p also copies for virtual threads p + 32 * PWN * j
  constexpr int VP = 4 / PWN;
  const __nv_bfloat16* vsrc[VP > 1 ? VP : 1];
  uint32_t vn[VP > 1 ? VP : 1], vswz[VP > 1 ? VP : 1];
  if constexpr (VP > 1) {
#pragma unroll
    for (int j = 0; j < VP; ++j) {
      const int q = p + 32 * PWN * j, qch = q & 7, qr = q >> 3;
      const bool ok = qr < nvalid && qr < NN;
      const int row = ok ? (a.gated ? a.tok[a.slot0 + qr] : a.slot0 + qr) : 0;
      vsrc[j] = a.X + (size_t)row * a.K + qch * 8;
      vn[j] = ok ? 16 : 0;
      vswz[j] = ((qch ^ (qr & 7)) << 4) + qr * 128;
    }
  }
  const uint8_t *w0 = a.W0, *w1 = a.W1, *s0 = a.S0, *s1 = a.S1;
  const uint64_t hp = (EWG_HP && EWG_EVF) ? evf_pol() : 0;
  // GEMM2 launched early (PDL): the first ring's weights stream before this tile's GEMM1 outputs are ready
  // EWG_W1R (moe20): GEMM1 (1: and GEMM2, 2) issues its first ring of weight copies before the activation copies,
  // so the weight stream does not wait behind the tok[] loads that the activation addresses need
  const bool early = (((a.done && EWG_PDLPF) || a.pdlw == 2) && !a.gated) || (EWG_W1R && a.gated && gc0 == 0 && prei == 0)
                     || (EWG_W1R >= 2 && !a.gated && !a.done && gc0 == 0 && prei == 0);
  // EWG_PDLPRE (moe18 lab, Cohere one-stage prefix): only the first EWG_PDLPRE stages before the wait (0 = the whole ring)
  const int pre = early ? min(EWG_PDLPRE > 0 ? EWG_PDLPRE : G::STAGES, a.NK) : prei;
  for (int c = 0; c < (early ? pre : 0); ++c) {
    if (p == 0 && EWG_PACK) {
      const uint32_t br = full0 + 8 * c, bb = sbase + c * G::STAGE;
      mbar_expect(br, G::WG * GRB);
      bulk(bb + G::XS, w0, G::WG * GRB, br, hp);
    } else if (p == 0) {
      const uint32_t br = full0 + 8 * c, bb = sbase + c * G::STAGE;
      mbar_expect(br, G::WG * (GW + GSM));
      bulk(bb + G::XS, w0, GW, br, hp);
      if (G::WG == 2) bulk(bb + G::XS + GW, w1, GW, br, hp);
      if (!EWG_SD) bulk(bb + G::XS + G::WG * GW, s0, GS, br, hp);
      if (!EWG_SD && G::WG == 2) bulk(bb + G::XS + 2 * GW + GS, s1, GS, br, hp);
    }
    if (EWG_PACK) w0 += 2 * GRB; else { w0 += GW; w1 += GW; s0 += GS; s1 += GS; }
  }
  if (!early && EWG_PACK) w0 += prei * 2 * GRB;  // EWG_PRS_WF: those stages' weights are already issued
  if (!a.gated && a.pdlw) asm volatile("griddepcontrol.wait;\n" ::: "memory");  // GEMM1's inter is complete
  if (a.done && !a.gated) {  // EWG_PDL: wait for this tile's GEMM1 column blocks only
    if (p == 0) {
      while (ld_acquire(a.done + a.tile) < a.need) __nanosleep(64);
      // last GEMM2 CTA of the tile to get here resets both counters for the next call
      if (atomicAdd(a.done + 65536 + a.tile, 1) == (int)gridDim.x - 1) { a.done[a.tile] = 0; a.done[65536 + a.tile] = 0; }
    }
    asm volatile("bar.sync 2, %0;\n" :: "n"(32 * PWN) : "memory");  // the producer warps that run (winmoe-a: was 128, hung with PWN = 1)
  }
#ifndef EWG_TRACE
  // EWG_PL (moe20): one-warp producer (PWN = 1) with nothing issued ahead (pre == 0): the stage loop in groups of U
  // stages (U divides the ring, like EWG_SU), so ring addresses / phase flip / wrap test run once per group; the weight
  // copy is issued by elect.sync inside one asm block (no ptxas ELECT/VOTEU retry loop around UBLKCP); no c >= pre test
  if constexpr (EWG_PL && EWG_SU && EWG_EVF && (PWN == 1 || EWG_PL >= 2) && EWG_PACK && !EWG_TMA && EWG_DRY == 0 && EWG_PRS_WF != 5) {
    constexpr int U = G::STAGES % 4 == 0 ? 4 : G::STAGES % 2 == 0 ? 2 : 1;
    if ((pre == 0 || (EWB && !early && gc0 == 0 && pre % U == 0 && pre <= G::STAGES)) && (EWG_PL != 3 || !claim)) {  // EWG_PL 3 = 2 outside EWG_PRS
#if EWG_EAW
      // moex/prol: the first `pre` stages' weights were issued in ewg_body; their activation copies only (first lap: no
      // empty waits), then the lean loop from stage `pre`
      if constexpr (EWB) for (int c = 0; c < pre; ++c) {
        const uint32_t bq = sbase + c * G::STAGE, fq = full0 + 8 * c;
        if constexpr (VP > 1) {
#pragma unroll
          for (int j = 0; j < VP; ++j)
            if (32 * PWN * j < 8 * NN) { cp16(bq + vswz[j], vsrc[j], vn[j]); cp16(bq + G::XH + vswz[j], vsrc[j] + 64, vn[j]); vsrc[j] += 128; }
        } else if (NN >= 16 || r0 < NN) {
#pragma unroll
          for (int i = 0; i < RP; ++i) { cp16(bq + swz + i * 16 * 128, src[i], n[i]); cp16(bq + G::XH + swz + i * 16 * 128, src[i] + 64, n[i]); src[i] += 128; }
        }
        cp_arrive(fq);
      }
#endif
      constexpr uint32_t REC = G::WG * GRB, RST = 2 * GRB;  // copy size; record stride (group pairs interleave)
      const uint64_t pol = evf_pol();
      int st0 = (gc0 + pre) % G::STAGES;
      uint32_t ph = ((gc0 + pre) / G::STAGES) & 1, bb = sbase + st0 * G::STAGE, fb = full0 + 8 * st0;
      const uint32_t blast = sbase + (G::STAGES - U) * G::STAGE;
      const int tgt = claim ? (a.NK > EWG_PRS_CL ? a.NK - EWG_PRS_CL : 0) : -1;
      const uint8_t* w = w0;
#pragma unroll 1
      for (int c0 = pre; c0 < a.NK; c0 += U) {
        auto stage = [&](auto uc) {  // one stage; u a compile-time constant (immediate copy offsets)
          constexpr int u = decltype(uc)::value;
          const uint32_t fbu = fb + 8 * u, bu = bb + u * G::STAGE;
          mbar_wait(fbu + 8 * 12, ph ^ 1);  // empty0 = full0 + 96
          if (claim && p == 0 && c0 + u == tgt) *claim_out = atomicAdd(claim, 1);  // EWG_PRS: next item's ticket
          if (PWN == 1 || p < 32)  // EWG_PL 2: 4 producer warps (N >= 32 tiles), warp 0 issues the weights
          asm volatile("{\n .reg .pred P;\n elect.sync _|P, 0xffffffff;\n"
                       " @P mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %2;\n"
                       " @P cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%1], [%3], %2, [%0], %4;\n}\n"
                       :: "r"(fbu), "r"(bu + G::XS), "n"(REC), "l"(w + u * RST), "l"(pol) : "memory");
          if constexpr (VP > 1) {
#pragma unroll
            for (int j = 0; j < VP; ++j)
              if (32 * PWN * j < 8 * NN) {
                cp16o<256 * u>(bu + vswz[j], vsrc[j], vn[j]);
                cp16o<256 * u + 128>(bu + G::XH + vswz[j], vsrc[j], vn[j]);
              }
          } else if (NN >= 16 || r0 < NN) {
#pragma unroll
            for (int i = 0; i < RP; ++i) {
              cp16o<256 * u>(bu + swz + i * 16 * 128, src[i], n[i]);
              cp16o<256 * u + 128>(bu + G::XH + swz + i * 16 * 128, src[i], n[i]);
            }
          }
          cp_arrive(fbu);
        };
        stage(std::integral_constant<int, 0>{});
        if constexpr (U > 1) stage(std::integral_constant<int, 1>{});
        if constexpr (U > 2) { stage(std::integral_constant<int, 2>{}); stage(std::integral_constant<int, 3>{}); }
        w += U * RST;
        // row pointers advanced opaquely to LLVM: else LSR turns them into one shared offset added per copy
        auto adv = [](const __nv_bfloat16*& r) {
          uint64_t q = (uint64_t)r;
          asm("add.s64 %0, %0, %1;" : "+l"(q) : "n"(U * 256));
          r = (const __nv_bfloat16*)q;
        };
        if constexpr (VP > 1) {
#pragma unroll
          for (int j = 0; j < VP; ++j) if (32 * PWN * j < 8 * NN) adv(vsrc[j]);
        } else {
#pragma unroll
          for (int i = 0; i < RP; ++i) adv(src[i]);
        }
        const bool wr = bb == blast;
        bb = wr ? sbase : bb + U * G::STAGE; fb = wr ? full0 : fb + 8 * U; ph ^= (uint32_t)wr;
      }
      return;
    }
  }
#endif
  int st = gc0 % G::STAGES;
  uint32_t ph = (gc0 / G::STAGES) & 1, b = sbase + st * G::STAGE, bar = full0 + 8 * st;
  for (int c = 0; c < a.NK; ++c) {
#ifdef EWG_TRACE
    const unsigned long long k_pre = gtime();
    if (gc0 + c >= G::STAGES) { const unsigned long long k0 = clock64(); mbar_wait(empty0 + 8 * st, ph ^ 1); if (p == 0 && !its) TR(9, ewg_tr[a.gated][a.tri][9] + (clock64() - k0)); }
#else
    // EWG_PE: no first-lap test: waiting on parity ph ^ 1 = 1 of a barrier still in phase 0 returns at once (CUTLASS's
    // producer start state)
    if (EWG_PE || gc0 + c >= G::STAGES) mbar_wait(empty0 + 8 * st, ph ^ 1);
#endif
#ifdef EWG_TRACE
    if (its && p == 0 && (c == 0 || c == a.NK - 1)) its[c == 0 ? 0 : 1] = gtime();
    if (its && p == 0 && c < 8) { unsigned long long* sts = (unsigned long long*)ewg_st[its - &ewg_it[0][0] >= 0 ? (its - &ewg_it[0][0]) / 8 : 0]; sts[8 + c] = gtime(); sts[c] = k_pre; }
#endif
    if (claim && p == 0 && c == (a.NK > EWG_PRS_CL ? a.NK - EWG_PRS_CL : 0)) *claim_out = atomicAdd(claim, 1);  // EWG_PRS: next item's ticket
    if (c >= pre) {
      if (p == 0 && (EWG_DRY == 2 || EWG_DRY == 5)) mbar_expect(bar, 0);
      if (p == 0 && EWG_DRY != 2 && EWG_DRY != 5 && EWG_PACK) {  // one bulk copy: [W g0 | S g0 | W g1 | S g1] of this stage
        mbar_expect(bar, G::WG * GRB);
        if (EWG_TMA) tma2(b + G::XS, a.wmap, 0, (int)((w0 - a.wbase) >> 10), bar);
        else bulk(b + G::XS, w0, G::WG * GRB, bar, hp);
      } else
      if (p == 0 && EWG_DRY != 2 && EWG_DRY != 5) {
        mbar_expect(bar, G::WG * (GW + GSM));
        bulk(b + G::XS, w0, GW, bar, hp);
        if (G::WG == 2) bulk(b + G::XS + GW, w1, GW, bar, hp);
        if (!EWG_SD) bulk(b + G::XS + G::WG * GW, s0, GS, bar, hp);
        if (!EWG_SD && G::WG == 2) bulk(b + G::XS + 2 * GW + GS, s1, GS, bar, hp);
      }
      if (EWG_PACK) w0 += 2 * GRB; else { w0 += GW; w1 += GW; s0 += GS; s1 += GS; }
    }
    if constexpr (VP > 1) {
      if (EWG_DRY != 5) {
#pragma unroll
        for (int j = 0; j < VP; ++j) {
          if (32 * PWN * j < 8 * NN) {  // virtual threads of rows >= NN copy nothing (compile-time per j)
            cp16(b + vswz[j], vsrc[j], vn[j]);
            cp16(b + G::XH + vswz[j], vsrc[j] + 64, vn[j]);
            vsrc[j] += 128;
          }
        }
      }
    } else
    if (EWG_DRY != 5 && !(EWG_PRS_WF == 5 && claim) && (NN >= 16 || r0 < NN)) {  // EWG_DRY 5 (lab): no activation copies either (true math-only); EWG_PRS_WF 5: none in the persistent kernel (what-if)
#pragma unroll
    for (int i = 0; i < RP; ++i) {
      cp16(b + swz + i * 16 * 128, src[i], n[i]);
      cp16(b + G::XH + swz + i * 16 * 128, src[i] + 64, n[i]);
      src[i] += 128;
    }
    }
    cp_arrive(bar);
    if (++st == G::STAGES) { st = 0; ph ^= 1; b = sbase; bar = full0; } else { b += G::STAGE; bar += 8; }
  }
}

template <int NN> struct Chains { static constexpr int C = NN == 8 ? EWG_NC16 : NN == 16 ? EWG_NC16 : NN <= 32 ? EWG_NC32 : NN <= 48 ? EWG_NC48 : EWG_NC64; };
// MS16 (moe20, EWG_PRS_N = 16): N = 16 as two mma.sync n8 per decoded A fragment; 2 chains x 2 n-blocks in flight
template <int NN, bool MS16> struct NCh { static constexpr int C = MS16 ? 2 : Chains<NN>::C; };

// acc holds NC independent accumulator sets (wgmma k-steps alternate between them, so consecutive wgmmas don't wait
// on each other's accumulators); summed into set 0 at the end
template <int NN, int NB, int V, bool MS16 = false, int RN = 0>  // RN (moe22): ring stage geometry width (0 = NN)
DEV void consumer(float* acc, uint32_t sbase, uint32_t full0, uint32_t empty0, int lane, int g, int NK, uint32_t wo,
                  uint32_t so, const uint8_t* sp, unsigned long long* kwo = nullptr, int gc0 = 0, bool rel = false,
                  unsigned long long* cts = nullptr) {
  // gc0 / rel (EWG_PRS): ring position carried across items; rel = release this item's last stage at the end
  using G = Geo<(RN ? RN : NN), V>;
  constexpr int NC = NCh<NN, MS16>::C;
  constexpr int NA = NN / 2;
  static_assert(!MS16 || NN == 16, "MS16: N = 16 only");
  uint32_t fa[NB][4];
  uint32_t bx4[4] = {0u, 0u, 0u, 0u};  // EWG_LX4: B fragments of two k16 steps
  uint32_t bx4h[4] = {0u, 0u, 0u, 0u};  // MS16: token rows 8-15
  static_assert(!MS16 || (EWG_LX4 && EWG_LB), "MS16 needs EWG_LX4 + EWG_LB");
  // EWG_V3 >= 2: constants ptxas cannot fold keep IMAD.HI / IMAD (FMA pipe) from becoming SHF / LEA
  uint32_t kmh = 67108864u, k16 = 16u;
  if (EWG_V3 >= 2) {  // %dynamic_smem_size < 2^31: (ds >> 31) == 0, unknown to ptxas
    uint32_t ds;
    asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(ds));
    kmh += ds >> 31; k16 += ds >> 31;
  }
  int st = gc0 % G::STAGES, pst = 0;
  uint32_t ph = (gc0 / G::STAGES) & 1, bg = sbase + st * G::STAGE;
  // EWG_SU (moe19): the stage loop runs in groups of U stages (U = 4 or 2 dividing the ring; NK and gc0 multiples of 4,
  // checked on the host), so inside a group the stage / barrier addresses are compile-time offsets and the wrap test,
  // phase flip and address selects run once per group
  constexpr int U = (EWG_SU && EWG_LB && !EWG_PF && !EWG_PAIR && !EWG_SD && EWG_DRY != 1 && EWG_HW == 0)
                        ? (G::STAGES % 4 == 0 ? 4 : G::STAGES % 2 == 0 ? 2 : 1) : 1;
  // EWG_LB (moe19): ring state = (b, fb = this stage's full barrier, ph); the previous stage's empty barrier is
  // pfb + 96 (empty0 = full0 + 8 * 12), so a stage costs one compare + selects instead of index / address rebuilds
  uint32_t fb = full0 + 8 * st, pfb = fb;
  const uint32_t blast = sbase + (G::STAGES - U) * G::STAGE;
  // EWG_LB: N = 8 ldmatrix.x4 per-thread offsets for even kk = 0 / 2 (ch = 2 kk + c, c < 4: (4 + c) ^ rw = (c ^ rw) ^ 4)
  const int lrw = lane & 7, lc = (lane >> 3) & 3;
  const uint32_t lo0 = opq(lrw * 128 + ((lc ^ lrw) << 4)), lo2 = opq(lrw * 128 + (((lc ^ lrw) ^ 4) << 4));
  const uint32_t srm = EWG_SR ? opq(0x0FF00FF0u) : 0u;  // EWG_SR mask (a register: LOP3 takes one immediate)
#if EWG_SD
  uint4 q0 = ldg_nc(sp), q1 = ldg_nc(sp + (NK > 1 ? GS : 0));
#endif
#if EWG_PF  // lab: the next stage's weights / scales are waited for and loaded into registers during this stage
  mbar_wait(full0, 0);
  uint4 pw0 = lds128(sbase + wo), pw1 = lds128(sbase + wo + 512);
  uint2 pa0 = lds64(so + sbase + g * 8), pa8 = lds64(so + sbase + (g + 8) * 8);
  uint2 pc0 = lds64(so + sbase + 128 + g * 8), pc8 = lds64(so + sbase + 128 + (g + 8) * 8);
  bool pre = true;  // EWG_PF 2: this stage's words are already in pw / pa / pc
#endif
#if !EWG_PF  // EWG_PAIR (lab): odd stages' words, loaded at the top of the even stage (one fixed load point per pair)
  uint4 pw0 = make_uint4(0, 0, 0, 0), pw1 = pw0;
  uint2 pa0 = make_uint2(0, 0), pa8 = pa0, pc0 = pa0, pc8 = pa0;
#endif
#pragma unroll (EWG_UNR / U > 0 ? EWG_UNR / U : 1)
  for (int s0 = 0; s0 < NK; s0 += U)
#pragma unroll
  for (int u = 0; u < U; ++u) {
    const int s = s0 + u;
    const uint32_t b = bg + u * G::STAGE, fbu = fb + 8 * u;
#if EWG_PF
    const bool wrap = st + 1 == G::STAGES;
    const uint32_t nb_ = wrap ? sbase : b + G::STAGE, nfull = wrap ? full0 : full0 + 8 * (st + 1), nph = wrap ? ph ^ 1 : ph;
#else
#ifdef EWG_TRACE
    const unsigned long long kq0 = clock64();
#endif
    if (!(EWG_DRY == 5 && EWG_HW == 1 && (s & 1)) && !(EWG_PAIR && (s & 1))) mbar_wait(EWG_LB ? fbu : full0 + 8 * st, ph);
#ifdef EWG_TRACE
    if (kwo) *kwo += clock64() - kq0;
    if (cts && s < 8 && lane == 0 && g == 0) cts[s] = gtime();
#endif  // EWG_HW 1 (lab, DRY 5 only): wait every 2nd stage
#if EWG_PAIR
    if (!(s & 1) && s + 1 < NK) {  // EWG_PAIR: wait for the odd stage too and load its words now
      const bool wrap = st + 1 == G::STAGES;
      const uint32_t nb_ = wrap ? sbase : b + G::STAGE;
      mbar_wait(wrap ? full0 : full0 + 8 * (st + 1), wrap ? ph ^ 1 : ph);
      pw0 = lds128(nb_ + wo); pw1 = lds128(nb_ + wo + 512);
      pa0 = lds64(so + nb_ + g * 8); pa8 = lds64(so + nb_ + (g + 8) * 8);
      pc0 = lds64(so + nb_ + 128 + g * 8); pc8 = lds64(so + nb_ + 128 + (g + 8) * 8);
    }
#endif
#endif
    if (EWG_DRY == 1) {
      mbar_arrive_if(EWG_LB ? fb + 96 : empty0 + 8 * st, lane == 0);
      if (EWG_LB) { const bool w = bg == blast; bg = w ? sbase : bg + G::STAGE; fb = w ? full0 : fb + 8; ph ^= (uint32_t)w; }
      else if (++st == G::STAGES) { st = 0; ph ^= 1; bg = sbase; } else { bg += G::STAGE; }
      continue;
    }
#if EWG_PF
    if (EWG_PF == 2 && !pre) {  // the speculative prefetch missed: wait and load at the top, as without EWG_PF
      mbar_wait(full0 + 8 * st, ph);
      pw0 = lds128(b + wo); pw1 = lds128(b + wo + 512);
      pa0 = lds64(so + b + g * 8); pa8 = lds64(so + b + (g + 8) * 8);
      pc0 = lds64(so + b + 128 + g * 8); pc8 = lds64(so + b + 128 + (g + 8) * 8);
    }
    const uint4 w0 = pw0, w1 = pw1;
    const uint2 a0 = pa0, a8 = pa8, c0 = pc0, c8 = pc8;
#else
    const uint4 w0 = (EWG_PAIR && (s & 1)) ? pw0 : (EWG_HW == 2) ? make_uint4(wo, wo * 3, wo * 5, s) : lds128(b + wo);  // EWG_HW 2: no LDS
    const uint4 w1 = (EWG_PAIR && (s & 1)) ? pw1 : (EWG_HW == 2) ? make_uint4(wo * 7, s, wo, wo) : lds128(b + wo + 512);
#endif
#if EWG_PF
#elif EWG_SD
    const uint4 sq = q0;
    q0 = q1;
    q1 = ldg_nc(sp + GS * min(s + 2, NK - 1));
    const uint2 a0 = s8pair(sq.x), a8 = s8pair(sq.y), c0 = s8pair(sq.z), c8 = s8pair(sq.w);
#elif EWG_S8
    // 4 E4M3 scales per word -> bf16 pairs (scale * 2^100, exact: one prmt + one multiply-add per pair; needs normal
    // positive scales, expert_tiny_supported)
    const uint4 sq = lds128(so + b + g * 16);
    const uint2 a0 = EWG_SR ? s8r(sq.x, srm) : s8pair(sq.x, k16), a8 = EWG_SR ? s8r(sq.y, srm) : s8pair(sq.y, k16);
    const uint2 c0 = EWG_SR ? s8r(sq.z, srm) : s8pair(sq.z, k16), c8 = EWG_SR ? s8r(sq.w, srm) : s8pair(sq.w, k16);
#elif EWG_SC2  // lab (Machete-style thread-contiguous scales): rows g, g + 8 of a half adjacent -> 2 LDS.128, not 4 LDS.64
    const uint4 s0 = lds128(so + b + g * 16), s1 = lds128(so + b + 128 + g * 16);
    const uint2 a0 = make_uint2(s0.x, s0.y), a8 = make_uint2(s0.z, s0.w), c0 = make_uint2(s1.x, s1.y), c8 = make_uint2(s1.z, s1.w);
#else
    const bool nl = EWG_HW == 2, od = EWG_PAIR && (s & 1);
    const uint2 a0 = od ? pa0 : nl ? make_uint2(0x3F803F80u, s) : lds64(so + b + g * 8), a8 = od ? pa8 : nl ? make_uint2(s, 0x3F803F80u) : lds64(so + b + (g + 8) * 8);
    const uint2 c0 = od ? pc0 : nl ? make_uint2(0x3F803F81u, s) : lds64(so + b + 128 + g * 8), c8 = od ? pc8 : nl ? make_uint2(s, 0x3F803F82u) : lds64(so + b + 128 + (g + 8) * 8);
#endif
    const uint64_t d0 = bdesc(b);  // + 2 per 32 B of K, + XH per half
    // EWG_G wgmmas per commit group (fewer fence / commit / wait instructions), NB / EWG_G groups in flight
    constexpr int GR = NB == 8 ? 4 : EWG_G, NG = NB / GR;  // NB = 8 (EWG_WF): 4 wgmmas per commit group
#pragma unroll
    for (int jg = 0; jg < 8 / GR; ++jg) {
#pragma unroll
      for (int u = 0; u < GR; ++u) {
        const int j = jg * GR + u, h = j >> 2, kk = j & 3;
        frag(word(h ? w1 : w0, kk), dup(h ? c0 : a0, kk), dup(h ? c8 : a8, kk), fa[j % NB], kmh);
        if (EWG_TIE) tie(fa[j % NB]);
      }
      if constexpr ((EWG_MS && NN == 8) || MS16) {  // EWG_MS (lab): per-warp mma.sync m16n8k16 (same A / D fragments as the
        // wgmma m64n8 warp slice), B = this warp's 8 token rows x k16 by ldmatrix from the 128B-swizzled stage
#pragma unroll
        for (int u = 0; u < GR; ++u) {
          const int j = jg * GR + u, h = j >> 2, kk = j & 3, rw = lane & 7;
          uint32_t b0, b1;
          if (EWG_LX4) {  // moe18: one ldmatrix.x4 per 2 k16 steps (even kk loads kk and kk + 1; odd kk reuses)
            if (!(kk & 1)) {
              const int ch = 2 * kk + ((lane >> 3) & 3);
              asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                           : "=r"(bx4[0]), "=r"(bx4[1]), "=r"(bx4[2]), "=r"(bx4[3])
                           : "r"(EWG_LB ? b + (kk ? lo2 : lo0) + h * G::XH : b + h * G::XH + rw * 128 + ((ch ^ rw) << 4)));
              if constexpr (MS16)  // token rows 8-15: same swizzle (r & 7), 8 rows of 128 B further
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(bx4h[0]), "=r"(bx4h[1]), "=r"(bx4h[2]), "=r"(bx4h[3])
                             : "r"(b + (kk ? lo2 : lo0) + h * G::XH + 1024));
            }
            b0 = bx4[2 * (kk & 1)]; b1 = bx4[2 * (kk & 1) + 1];
          } else {
            const int ch = 2 * kk + ((lane >> 3) & 1);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(b0), "=r"(b1)
                         : "r"(b + h * G::XH + rw * 128 + ((ch ^ rw) << 4)));
          }
          float* d = acc + (j % NC) * NA;
          const uint32_t* q = fa[j % NB];
          asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                       : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(b0), "r"(b1));
          if constexpr (MS16) {
            const uint32_t b2 = bx4h[2 * (kk & 1)], b3 = bx4h[2 * (kk & 1) + 1];
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]), "r"(b2), "r"(b3));
          }
        }
      } else {
      wg_fence();
      fence_acc<NC * NA>(acc);
#pragma unroll
      for (int u = 0; u < GR; ++u) {
        const int j = jg * GR + u, h = j >> 2, kk = j & 3;
        if (EWG_DRY == 4) { acc[0] += __uint_as_float(fa[j % NB][0] ^ fa[j % NB][1] ^ fa[j % NB][2] ^ fa[j % NB][3]); }
        else wgmma<NN>(acc + (j % NC) * NA, fa[j % NB], d0 + h * (G::XH >> 4) + 2 * kk);
      }
      wg_commit();
      wg_wait<NG - 1>();
      fence_acc<NC * NA>(acc);
      }
#pragma unroll
      for (int u = 0; u < GR; ++u) keep(fa[((jg + 1) * GR + u) % NB]);
      if (jg == NG - 1) mbar_arrive_if(EWG_LB ? pfb + 96 : empty0 + 8 * pst, s > 0 && lane == 0);  // every wgmma of step s-1 is done
#if EWG_PF
      if (EWG_PF == 2 && jg == EWG_PFJ / GR) {  // non-blocking: prefetch the next stage only if it has landed
        pre = s + 1 < NK && __all_sync(0xffffffffu, mbar_test(nfull, nph));
        if (pre) {
          pw0 = lds128(nb_ + wo); pw1 = lds128(nb_ + wo + 512);
          pa0 = lds64(so + nb_ + g * 8); pa8 = lds64(so + nb_ + (g + 8) * 8);
          pc0 = lds64(so + nb_ + 128 + g * 8); pc8 = lds64(so + nb_ + 128 + (g + 8) * 8);
        }
      }
      if (EWG_PF == 1 && jg == EWG_PFJ / GR && s + 1 < NK) {
        mbar_wait(nfull, nph);
        pw0 = lds128(nb_ + wo); pw1 = lds128(nb_ + wo + 512);
        pa0 = lds64(so + nb_ + g * 8); pa8 = lds64(so + nb_ + (g + 8) * 8);
        pc0 = lds64(so + nb_ + 128 + g * 8); pc8 = lds64(so + nb_ + 128 + (g + 8) * 8);
      }
#endif
    }
    pst = st;
    pfb = fbu;
    if (u == U - 1) {
      if (EWG_LB) { const bool w = bg == blast; bg = w ? sbase : bg + U * G::STAGE; fb = w ? full0 : fb + 8 * U; ph ^= (uint32_t)w; }
      else if (++st == G::STAGES) { st = 0; ph ^= 1; bg = sbase; } else { bg += G::STAGE; }
    }
  }
  wg_wait<0>();
  fence_acc<NC * NA>(acc);
#pragma unroll
  for (int i = 0; i < NB; ++i) keep(fa[i]);
  if (rel) mbar_arrive_if(EWG_LB ? pfb + 96 : empty0 + 8 * pst, lane == 0);  // EWG_PRS: the next item reuses this slot
#pragma unroll
  for (int c = 1; c < NC; ++c)
#pragma unroll
    for (int i = 0; i < NA; ++i) acc[i] += acc[c * NA + i];
}


// EWG_COOP (lab, 64-row CTAs only): no producer warpgroup. The consumer threads issue every 16-byte cp.async of a stage
// themselves (Chord's g2s pipeline: commit one group per stage, cp.async.wait_group<STAGES-2>, proxy fence, barrier);
// a slot is refilled as soon as this warpgroup's wgmmas that read it have retired. No full/empty mbarriers.
template <int NN, int NB, int V>
DEV void consumer_coop(float* acc, const Args& a, uint32_t sbase, int ct, int lane, int g, int nvalid, uint32_t wo,
                       uint32_t so) {
  using G = Geo<NN, V>;
  static_assert(Cfg<V>::WG == 1, "EWG_COOP: one consumer warpgroup per CTA");
  constexpr int NC = Chains<NN>::C, NA = NN / 2, T = 128;
  constexpr int CW = (GW + GS) / 16, NWC = (CW + T - 1) / T;        // weight + scale chunks of a stage
  constexpr int CX = NN * 16, NXC = (CX + T - 1) / T;               // activation chunks (NN rows x 256 B)
  constexpr int ST = G::STAGES;
  static_assert(ST >= 2, "EWG_COOP needs >= 2 stages");
  const uint8_t* wsrc[NWC];
  uint32_t wdst[NWC];
#pragma unroll
  for (int i = 0; i < NWC; ++i) {
    const int c = ct + i * T;
    wsrc[i] = c < GW / 16 ? a.W0 + 16 * c : a.S0 + 16 * (c - GW / 16);
    wdst[i] = G::XS + 16 * c;
  }
  const __nv_bfloat16* xsrc[NXC];
  uint32_t xdst[NXC], xn[NXC];
#pragma unroll
  for (int i = 0; i < NXC; ++i) {
    const int x = ct + i * T, r = x >> 4, h = (x >> 3) & 1, ch = x & 7;
    const bool ok = x < CX && r < nvalid;
    const int row = ok ? (a.gated ? a.tok[a.slot0 + r] : a.slot0 + r) : 0;
    xsrc[i] = a.X + (size_t)row * a.K + h * 64 + ch * 8;
    xdst[i] = h * G::XH + (((ch ^ (r & 7)) << 4) + r * 128);
    xn[i] = ok ? 16 : 0;
  }
  auto issue = [&](int f) {  // stage f into slot f % ST
    const uint32_t b = sbase + (f % ST) * G::STAGE;
#pragma unroll
    for (int i = 0; i < NWC; ++i)
      if (CW % T == 0 || ct + i * T < CW) {
        const int c = ct + i * T;
        cp16(b + wdst[i], wsrc[i] + (size_t)f * (c < GW / 16 ? GW : GS), 16);
      }
#pragma unroll
    for (int i = 0; i < NXC; ++i)
      if (CX % T == 0 || ct + i * T < CX) cp16(b + xdst[i], xsrc[i] + (size_t)f * 128, xn[i]);
  };
  auto commit = [] { asm volatile("cp.async.commit_group;\n" ::: "memory"); };
  for (int f = 0; f < ST; ++f) { if (f < a.NK) issue(f); commit(); }
  uint32_t fa[NB][4];
#pragma unroll EWG_UNR
  for (int s = 0; s < a.NK; ++s) {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(ST - 2) : "memory");
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
    const uint32_t b = sbase + (s % ST) * G::STAGE;
    const uint4 w0 = lds128(b + wo), w1 = lds128(b + wo + 512);
    const uint2 a0 = lds64(so + b + g * 8), a8 = lds64(so + b + (g + 8) * 8);
    const uint2 c0 = lds64(so + b + 128 + g * 8), c8 = lds64(so + b + 128 + (g + 8) * 8);
    const uint64_t d0 = bdesc(b);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int h = j >> 2, kk = j & 3;
      frag(word(h ? w1 : w0, kk), dup(h ? c0 : a0, kk), dup(h ? c8 : a8, kk), fa[j % NB]);
      wg_fence();
      fence_acc<NC * NA>(acc);
      wgmma<NN>(acc + (j % NC) * NA, fa[j % NB], d0 + h * (G::XH >> 4) + 2 * kk);
      wg_commit();
      wg_wait<NB - 1>();
      fence_acc<NC * NA>(acc);
      keep(fa[(j + 1) % NB]);
      if (j == NB - 1) {  // every wgmma of stage s - 1 has retired: refill its slot
        if (s >= 1 && s - 1 + ST < a.NK) issue(s - 1 + ST);
        commit();
      }
    }
  }
  wg_wait<0>();
  fence_acc<NC * NA>(acc);
#pragma unroll
  for (int i = 0; i < NB; ++i) keep(fa[i]);
#pragma unroll
  for (int c = 1; c < NC; ++c)
#pragma unroll
    for (int i = 0; i < NA; ++i) acc[i] += acc[c * NA + i];
}

// epilogue straight from registers (rows permuted in prepare: gated row g = gate, g + 8 = up of feature
// n0 + 32 wg + 8 v + g; W2 rows g, g + 8 = output features n0 + 64 wg + 16 v + 2 g, + 1)
template <int NN>
DEV void epi(const float* acc, const Args& a, float gsc, __nv_bfloat16* out, int N, int n0, int nvalid, int wg, int v,
             int g, int q4) {
#pragma unroll
  for (int jn = 0; jn < NN / 8; ++jn)
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int tk = 8 * jn + 2 * q4 + u;
      if (tk < nvalid) {
        const float x0 = acc[4 * jn + u] * gsc, x1 = acc[4 * jn + 2 + u] * gsc;
        if (a.gated) {
          const float hh = x0 * (1.0f / (1.0f + __expf(-x0))) * x1;
          out[(size_t)(a.slot0 + tk) * N + n0 + 32 * wg + 8 * v + g] = __float2bfloat16(hh);
        } else {
          *(__nv_bfloat162*)(out + (size_t)(a.slot0 + tk) * N + n0 + 64 * wg + 16 * v + 2 * g) =
              __floats2bfloat162_rn(x0, x1);
        }
      }
    }
}
#if EWG_SSQ
// EWG_SSQ (moe18): GEMM2 per-16-feature sums of squares of bf16(bf16(y) * nw) for _ewg_post_ss (a separate function so
// epi's text stays the decode lane's EWG_RSN anchor)
template <int NN>
DEV void ssq_epi(const float* acc, const Args& a, float gsc, int N, int n0, int nvalid, int wg, int v, int g, int q4,
                 float2 nwp) {
#pragma unroll
  for (int jn = 0; jn < NN / 8; ++jn)
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int tk = 8 * jn + 2 * q4 + u;
      if (!a.gated && a.ssq) {  // warp-uniform; every lane shuffles
        const int f = n0 + 64 * wg + 16 * v + 2 * g;
        float q = 0.f;
        if (tk < nvalid) {
          const __nv_bfloat162 yb = __floats2bfloat162_rn(acc[4 * jn + u] * gsc, acc[4 * jn + 2 + u] * gsc);
          const float q0 = __bfloat162float(__float2bfloat16_rn(__low2float(yb) * nwp.x));
          const float q1 = __bfloat162float(__float2bfloat16_rn(__high2float(yb) * nwp.y));
          q = q0 * q0 + q1 * q1;
        }
        q += __shfl_xor_sync(0xffffffffu, q, 4);
        q += __shfl_xor_sync(0xffffffffu, q, 8);
        q += __shfl_xor_sync(0xffffffffu, q, 16);
        if (g == 0 && tk < nvalid) a.ssq[(size_t)(a.slot0 + tk) * (N / 16) + (f >> 4)] = q;
      }
    }
}
#endif

// EWG_FP (moe24): GEMM2 (its own kernel instance, ewg_gemm_fp: GEMM1 and every other instance compile unchanged)
// writes y (bf16, as before) plus per-16-feature sums of squares of bf16(y * nw), then releases one arrival per row on
// a per-token counter. The post (ewg_post_fp) is launched as GEMM2's PDL dependent, so its CTAs take SM slots as GEMM2's
// last wave drains; each waits (acquire) until its token has npairs x column-block arrivals, then runs _ewg_post's math
// for one column chunk. Deadlock-free: PDL admits the dependent only after every GEMM2 CTA has started.
struct FoldArgs { float* ssq; const float* nw; const int* pos; const float* wts; __nv_bfloat16* out; float eps; };
__device__ int ewg_fp_cnt[1024];
__device__ int ewg_fp_fin[1024];
template <int NN, int V, int FP>
DEV void fold_epi(const float* acc, const Args& a, float gsc, const __nv_bfloat16* y, int N, int n0, int nvalid, int wg,
                  int v, int g, int q4, float2 nwp, const FoldArgs& f, int ct) {
  constexpr int NT = 128 * Cfg<V>::WG;
  if constexpr (FP == 1)
#pragma unroll
  for (int jn = 0; jn < NN / 8; ++jn)
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int tk = 8 * jn + 2 * q4 + u;
      const int ff = n0 + 64 * wg + 16 * v + 2 * g;
      float q = 0.f;
      if (tk < nvalid) {
        const __nv_bfloat162 yb = __floats2bfloat162_rn(acc[4 * jn + u] * gsc, acc[4 * jn + 2 + u] * gsc);
        const float q0 = __bfloat162float(__float2bfloat16_rn(__low2float(yb) * nwp.x));
        const float q1 = __bfloat162float(__float2bfloat16_rn(__high2float(yb) * nwp.y));
        q = q0 * q0 + q1 * q1;
      }
      q += __shfl_xor_sync(0xffffffffu, q, 4);
      q += __shfl_xor_sync(0xffffffffu, q, 8);
      q += __shfl_xor_sync(0xffffffffu, q, 16);
      if (g == 0 && tk < nvalid) f.ssq[(size_t)(a.slot0 + tk) * (N / 16) + (ff >> 4)] = q;
    }
  if (EWG_FP_T == 0) return;  // lab: no arrivals (the post must then run after GEMM2: EWG_FP_PDL=0)
  if (EWG_FP_T == 2) __threadfence();  // EWG_FP_T 1: the barrier + each row thread's release cover the CTA's writes (cutlass arrive_inc)
  asm volatile("bar.sync 1, %0;\n" :: "n"(NT) : "memory");
  if (ct < nvalid) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(ewg_fp_cnt + a.tok[a.slot0 + ct]) : "memory");
}

template <int NN, int NB, int V, int PW = EWG_PW, int FP = 0>  // PW: producer warps for N <= 16 tiles (EWGPWSPLIT: 0-instances); FP: EWG_FP fold
DEV void run(const Args& a, float gsc, uint8_t* smem, uint32_t sbase, uint32_t full0, uint32_t empty0,
             __nv_bfloat16* out, int N, int n0, int nvalid, const FoldArgs* fpa = nullptr) {
  const int t = threadIdx.x;
  if (t < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(Cfg<V>::PREG));
#ifdef EWG_TRACE
    if (t == 0) TR(13, gtime());
#endif
    constexpr int PWN = (PW && NN <= 16) ? PW : 4;  // EWG_PW (lab): producer warps running the stage loop
    if (!(EWG_COOP && V == 2) && t < 32 * PWN) producer<NN, V, PWN, 0, (EWG_EAW > 0)>(a, sbase, full0, empty0, t, nvalid, 0, nullptr, nullptr, nullptr, EWG_EAW ? a.ew : 0);
    // EWG_TRIG (lab): GEMM1 admits its PDL dependent only once this CTA has ISSUED its last weight copy
    // (tie-pilot-qxw's PDL megakernel rule: trigger after issue, successor prefetches weights, then waits)
    if (EWG_TRIG && a.gated && t == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(Cfg<V>::CREG));  // 128 x P + 256 x C <= 384 x 80 (2 CTAs per SM)
#ifdef EWG_TRACE
  if (t == 128) TR(12, gtime());
#endif
  const int ct = t - 128, warp = ct >> 5, lane = ct & 31, wg = warp >> 2, v = warp & 3, g = lane >> 2, q4 = lane & 3;
  float acc[Chains<NN>::C * NN / 2];
#pragma unroll
  for (int i = 0; i < Chains<NN>::C * NN / 2; ++i) acc[i] = 0.f;
  float2 fnw = make_float2(0.f, 0.f);
  if constexpr (FP == 1) fnw = __ldg((const float2*)(fpa->nw + n0 + 64 * wg + 16 * v + 2 * g));  // before the main loop
#if EWG_SSQ  // this thread's 2 norm weights, loaded before the main loop (an epilogue load is a cold round trip per CTA)
  const float2 nwp = (!a.gated && a.ssq) ? __ldg((const float2*)(a.ssq_nw + n0 + 64 * wg + 16 * v + 2 * g)) : make_float2(0.f, 0.f);
#endif
#ifdef EWG_TRACE
  if (ct == 0 && !(EWG_COOP && V == 2)) { mbar_wait(full0, 0); TR(1, gtime()); }
#endif
  // warp (wg, v): weights at XS + wg * GW + v * 1024 + half * 512 + lane * 16; scales XS + 2 GW + wg * GS + v * 256
  if constexpr (EWG_COOP && V == 2)
    consumer_coop<NN, NB, V>(acc, a, opaque(sbase), ct, lane, g, nvalid, Geo<NN, V>::XS + wg * GW + v * 1024 + lane * 16,
                             Geo<NN, V>::XS + Cfg<V>::WG * GW + wg * GS + v * (GS / 4));
  else
  consumer<NN, NB, V>(acc, opaque(sbase), full0, empty0, lane, g, a.NK,
                   EWG_PACK ? Geo<NN, V>::XS + wg * (GW + GS) + v * 1024 + lane * 16 : Geo<NN, V>::XS + wg * GW + v * 1024 + lane * 16,
                   EWG_PACK ? Geo<NN, V>::XS + wg * (GW + GS) + GW + v * (GS / 4)
                            : Geo<NN, V>::XS + Cfg<V>::WG * GW + wg * GS + v * (GS / 4), (wg ? a.S1 : a.S0) + v * 128 + g * 16
#ifdef EWG_TRACE
                   , ct == 0 ? &ewg_tr[a.gated][a.tri][8] : nullptr
#endif
                   );
#ifdef EWG_TRACE
  if (ct == 0) TR(2, gtime());
#endif
#if EWG_TS
  if (a.ts_sk > 1) {  // one K piece of a split item: add the partial sums; the last piece to arrive runs the epilogue
    __shared__ int ts_last;
    float* ws = ewg_ts_ws[a.gated][a.ts_slot] + ct;
#pragma unroll
    for (int j = 0; j < NN / 2; ++j) asm volatile("red.global.add.f32 [%0], %1;" :: "l"(ws + 128 * j), "f"(acc[j]) : "memory");
    __threadfence();
    asm volatile("bar.sync 1, %0;\n" :: "n"(128 * Cfg<V>::WG) : "memory");
    if (ct == 0) ts_last = atomicAdd(&ewg_ts_cnt[a.gated][a.ts_slot], 1) == a.ts_sk - 1;
    asm volatile("bar.sync 1, %0;\n" :: "n"(128 * Cfg<V>::WG) : "memory");
    if (!ts_last) return;
    __threadfence();
#pragma unroll
    for (int j = 0; j < NN / 2; ++j) { acc[j] = __ldcg(ws + 128 * j); __stcg(ws + 128 * j, 0.f); }
    if (ct == 0) ewg_ts_cnt[a.gated][a.ts_slot] = 0;
  }
#endif
  epi<NN>(acc, a, gsc, out, N, n0, nvalid, wg, v, g, q4);
  if constexpr (FP != 0) fold_epi<NN, V, FP>(acc, a, gsc, out, N, n0, nvalid, wg, v, g, q4, fnw, *fpa, ct);
#if EWG_SSQ
  ssq_epi<NN>(acc, a, gsc, N, n0, nvalid, wg, v, g, q4, nwp);
#endif
#if EWG_RPROBE  // lab kill test (cohort-2 #1): the fused slice-owner's fp32 red.add of each token's full H row, no W2 work
  if (a.gated) {
    for (int i = ct; i < nvalid * 1024; i += 128 * Cfg<V>::WG) {
      const int tk = i >> 10, c4 = i & 1023;
      float* d = ewg_rp + ((size_t)((a.slot0 + tk) & 1023) * 4096 + c4 * 4);
      asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(d), "f"(0.f), "f"(0.f), "f"(0.f), "f"(0.f) : "memory");
    }
  }
#endif
  if (a.gated && a.done) {
#if EWG_RELF  // decode lane Oct 25 (prefill's EWS_RELF): CTA barrier, then one cumulative release by the counting thread
    asm volatile("bar.sync 1, %0;\n" :: "n"(128 * Cfg<V>::WG) : "memory");
    if (ct == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\n" :: "l"(a.done + a.tile) : "memory");
#else  // every consumer thread fenced
    __threadfence();
    asm volatile("bar.sync 1, %0;\n" :: "n"(128 * Cfg<V>::WG) : "memory");
    if (ct == 0) atomicAdd(a.done + a.tile, 1);
#endif
  }
#ifdef EWG_TRACE
  if (ct == 0) { TR(3, gtime()); TR(7, clock64()); }
#endif
}

// EWG_CPB (moe20): one CTA runs CPB adjacent column blocks of its tile back to back; the copy ring and its phases carry
// across them (as in EWG_PRS), so only the first block pays the CTA prologue + first-stage latency. Grid x / CPB.
template <int NN, int NB, int V, int PW, int CPB>
DEV void run2(const Args& a0, const uint8_t* Wc, int gb, float gsc, uint32_t sbase, uint32_t full0, uint32_t empty0,
              __nv_bfloat16* out, int N, int nb0, int cols, int nvalid) {
  const int t = threadIdx.x;
  if (t < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(Cfg<V>::PREG));
    constexpr int PWN = (PW && NN <= 16) ? PW : 4;
    if (t < 32 * PWN) {
#pragma unroll
      for (int k = 0; k < CPB; ++k) {
        Args a = a0;
        const int g0 = gb + Cfg<V>::WG * (nb0 + k);
        a.W0 = Wc + (((size_t)(g0 >> 1) * a.NK) * 2 + (g0 & 1)) * GRB;
        producer<NN, V, PWN>(a, sbase, full0, empty0, t, nvalid, k * a0.NK);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(Cfg<V>::CREG));
  const int ct = t - 128, warp = ct >> 5, lane = ct & 31, wg = warp >> 2, v = warp & 3, g = lane >> 2, q4 = lane & 3;
  const uint32_t wo = Geo<NN, V>::XS + wg * (GW + GS) + v * 1024 + lane * 16, so = Geo<NN, V>::XS + wg * (GW + GS) + GW + v * (GS / 4);
#pragma unroll
  for (int k = 0; k < CPB; ++k) {
    float acc[Chains<NN>::C * NN / 2];
#pragma unroll
    for (int i = 0; i < Chains<NN>::C * NN / 2; ++i) acc[i] = 0.f;
    consumer<NN, NB, V>(acc, opaque(sbase), full0, empty0, lane, g, a0.NK, wo, so, a0.S0, nullptr, k * a0.NK, k < CPB - 1);
    epi<NN>(acc, a0, gsc, out, N, (nb0 + k) * cols, nvalid, wg, v, g, q4);
  }
}

#if EWG_EAW  // moex/prol: thread 0 issues the first EWG_EAW stages' weight records (one bulk copy each) right after the
// barrier init, so the weight stream's DRAM latency overlaps __syncthreads, setmaxnreg and the tok -> activation chain
template <int NN, int V> DEV int ew_issue(uint32_t sbase, uint32_t full0, const uint8_t* w) {
  using G = Geo<NN, V>;
  constexpr int P = EWG_EAW < G::STAGES ? EWG_EAW : G::STAGES;
  const uint64_t pol = evf_pol();
#pragma unroll
  for (int i = 0; i < P; ++i) {
    mbar_expect(full0 + 8 * i, G::WG * GRB);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                 :: "r"(sbase + i * G::STAGE + G::XS), "l"(w + i * 2 * GRB), "n"(G::WG * GRB), "r"(full0 + 8 * i), "l"(pol) : "memory");
  }
  return P;
}
template <int NN, int V> constexpr int ew_p() { return EWG_EAW < Geo<NN, V>::STAGES ? EWG_EAW : Geo<NN, V>::STAGES; }
template <int V> DEV int ew_cnt(int nvalid) {
#if EWG_WA
  if constexpr (V == 0) {
    if (nvalid > 56) return ew_p<64, V>(); if (nvalid > 48) return ew_p<56, V>(); if (nvalid > 40) return ew_p<48, V>();
    if (nvalid > 32) return ew_p<40, V>(); if (nvalid > 24) return ew_p<32, V>(); if (nvalid > 16) return ew_p<24, V>();
    if (nvalid > 8) return ew_p<16, V>(); return ew_p<8, V>();
  }
#endif
  if (V == 1 && EWG_S_N8) return ew_p<8, V>();
  if (Cfg<V>::WIDE && nvalid > 48) return ew_p<Cfg<V>::WIDE ? 64 : 32, V>();
  if (Cfg<V>::WIDE && nvalid > 32) return ew_p<Cfg<V>::WIDE ? 48 : 32, V>();
  if (nvalid > 16) return ew_p<32, V>();
  if (!EWG_N8 || nvalid > 8) return ew_p<16, V>();
  return ew_p<8, V>();
}
#endif
// one (tile, column block) item of GEMM1 (gated) or GEMM2 (ewg_gemm: from blockIdx)
template <int NB, int V, int PW = EWG_PW, int FP = 0>
DEV void ewg_body(const __nv_bfloat16* X, const int* __restrict__ tok, const int* __restrict__ cnt,
                  const uint8_t* __restrict__ Wc, const uint8_t* __restrict__ Sc, const float* __restrict__ gs,
                  __nv_bfloat16* __restrict__ out, int CAP, int N, int R, int K, int NL, int gated, int* done, int need,
                  int pdlw, const int tile_in, const int bx_in, const int tri, const CUtensorMap* wmap SSQ_P,
                  const FoldArgs* fpa = nullptr) {
  int tile = tile_in, bx = bx_in;
  // one load per lane + a warp prefix sum (NL <= 32), so every warp finds its tile without a dependent load chain
#if EWG_TB && !defined(EWG_TRACE) && !EWG_L2N && !EWG_SPIN
  // EWG_TB (moe20): warp 0 alone finds this CTA's tile (prefix sum over the experts' tile counts) and inits the 12
  // barrier pairs one per lane; the tile goes to the other warps through smem across the CTA barrier that the init
  // needs anyway (else all 8 warps of every CTA, empty ones included, ran the scan)
  extern __shared__ __align__(16) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = (1024 - (raw & 1023)) & 1023;
  uint8_t* smem = smem_raw + pad;
  const uint32_t sbase = raw + pad;
  const uint32_t full0 = sbase + Cfg<V>::PIPE, empty0 = full0 + 8 * 12;
  volatile int* tb = (volatile int*)(smem + Cfg<V>::PIPE + 192);
  const int t = threadIdx.x;
  if (t < 32) {
    const int ln = t;
    const int n = ln < NL ? cnt[ln] : 0, nt = (n + BT - 1) / BT;
    int inc = nt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(0xffffffffu, inc, o);
      if (ln >= o) inc += y;
    }
    const unsigned hit = __ballot_sync(0xffffffffu, inc > tile);
    const int e_ = __ffs(hit) - 1;
    const int c0_ = (tile - __shfl_sync(0xffffffffu, inc - nt, e_ & 31)) * BT, n_e = __shfl_sync(0xffffffffu, n, e_ & 31);
    const int nv_ = min(BT, n_e - c0_);
    if (ln == 0) { tb[0] = e_; tb[1] = c0_; tb[2] = nv_; }
    if (hit && ln < 12) {
      const int pwn = (PW && (nv_ <= 16 || (V == 1 && EWG_S_N8))) ? PW : 4;  // EWG_PW (lab): see run()
      mbar_init(full0 + 8 * ln, 32 * pwn + 1); mbar_init(empty0 + 8 * ln, 4 * Cfg<V>::WG);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
  }
  __syncthreads();
  const int e = tb[0], c0 = tb[1], nvalid = tb[2];
  if (e < 0) return;
  const int cols = (gated ? 32 : 64) * Cfg<V>::WG;
  const int n0 = bx * cols, RG = R / 64, NK = K / 128;
#else
  const int ln = threadIdx.x & 31;
#ifdef EWG_TRACE
  const unsigned long long tr_entry = gtime();
#endif
  const int n = ln < NL ? cnt[ln] : 0, nt = (n + BT - 1) / BT;
  int inc = nt;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, inc, o);
    if (ln >= o) inc += y;
  }
#if EWG_TS
  int ts_sk = 0, ts_slot = 0, ts_kp = 0;
  if (V == 2) {  // real items in order; the last partial wave's items as sk K pieces each; the rest exit
    const int CB = gridDim.x, C = __shfl_sync(0xffffffffu, inc, 31) * CB, lin = blockIdx.y * gridDim.x + blockIdx.x;
    const int rem = C % EWG_TS_SL, full = C - rem;
    int sk = 1;  // EWG_TS_W1 (lab): split only past this many full waves (1: a lone partial wave stays whole)
    while (sk < EWG_TS && rem * sk * 2 <= EWG_TS_SL && full >= EWG_TS_W1 * EWG_TS_SL) sk *= 2;
    if (full + rem * sk > (int)(gridDim.x * gridDim.y)) sk = 1;  // the launched grid holds no extra blocks: never lose a piece
    int item = lin;
    if (lin >= full + rem * sk) item = 1 << 30;
    else if (lin >= full) {
      item = full + (lin - full) / sk;
      if (sk > 1) { ts_sk = sk; ts_kp = (lin - full) % sk; ts_slot = item - full; }
    }
    tile = item >= C ? 1 << 30 : item / CB; bx = item % CB;
  }
#endif
#if EWG_WA  // G1 empty tiles first under the per-tile counters: a PDL dependent launches only once every G1 block started
  if (gated && done) { const int T_ = __shfl_sync(0xffffffffu, inc, 31); tile -= (int)gridDim.y - T_; if (tile < 0) tile = 1 << 30; }
#endif
  const unsigned hit = __ballot_sync(0xffffffffu, inc > tile);
#ifdef EWG_TRACE
  if (threadIdx.x == 0) {
    uint32_t sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    ewg_tr[gated][tri][0] = gtime();
    ewg_tr[gated][tri][8] = 0; ewg_tr[gated][tri][9] = 0; ewg_tr[gated][tri][10] = tr_entry;
    ewg_tr[gated][tri][6] = clock64();
    ewg_tr[gated][tri][4] = sm;
    ewg_tr[gated][tri][5] = hit ? 1 : 0;
  }
#endif
#if EWG_L2N  // lab: warm L2 with the first EWG_L2N stages of the CTA that will most likely take this slot next
  // (linear block index + resident CTAs per GPU), so its first stage lands from L2, not DRAM (a hint: any SM may run it)
  {
    const int lin = blockIdx.y * gridDim.x + blockIdx.x + Cfg<V>::CTAS * 132, ty = lin / gridDim.x, tx = lin % gridDim.x;
    const unsigned hit2 = __ballot_sync(0xffffffffu, inc > ty);
    if (threadIdx.x == 0 && hit2 && ty < (int)gridDim.y) {
      const int e2 = __ffs(hit2) - 1, g2 = e2 * (R / 64) + Cfg<V>::WG * tx, nk = K / 128;
      const uint8_t* p2 = Wc + (((size_t)(g2 >> 1) * nk) * 2) * GRB;
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(p2), "r"((uint32_t)(min(EWG_L2N, nk) * 2 * GRB)) : "memory");
    }
  }
#endif
  if (!hit) return;
#if EWG_SPIN  // lab what-if: every real CTA's prologue made EWG_SPIN ns longer (d wall / d prologue)
  { unsigned long long t0, t1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0)); do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1)); } while (t1 - t0 < EWG_SPIN); }
#endif
  const int e = __ffs(hit) - 1;
  const int c0 = (tile - __shfl_sync(0xffffffffu, inc - nt, e)) * BT, n_e = __shfl_sync(0xffffffffu, n, e);
  const int nvalid = min(BT, n_e - c0);
  const int cols = (gated ? 32 : 64) * Cfg<V>::WG;
  extern __shared__ __align__(16) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t pad = (1024 - (raw & 1023)) & 1023;
  uint8_t* smem = smem_raw + pad;
  const uint32_t sbase = raw + pad;
  const uint32_t full0 = sbase + Cfg<V>::PIPE, empty0 = full0 + 8 * 12;
  const int t = threadIdx.x, n0 = bx * cols, RG = R / 64, NK = K / 128;
#if EWG_EAW
  // not with GEMM2's own early ring (pdlw 2 / EWG_PDLPF), split pieces (EWG_TS) or multi-block CTAs (EWG_CPB)
  const bool ew_on = EWG_PACK && !EWG_TMA && !EWG_TS && EWG_CPB <= 1 && EWG_DRY == 0 && ((EWG_EAG & 1) ? true : !gated)
                     && ((EWG_EAG & 2) ? true : gated) && (gated || (pdlw != 2 && !(done && EWG_PDLPF)));
#endif
  if (t == 0) {
    const int pwn = (PW && (nvalid <= 16 || (V == 1 && EWG_S_N8))) ? PW : 4;  // EWG_PW (lab): see run()
    for (int i = 0; i < 12; ++i) { mbar_init(full0 + 8 * i, 32 * pwn + 1); mbar_init(empty0 + 8 * i, 4 * Cfg<V>::WG); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#if EWG_EAW
    if (ew_on) {
      const int g0_ = e * (R / 64) + Cfg<V>::WG * bx;
      const uint8_t* w_ = Wc + (((size_t)(g0_ >> 1) * (K / 128)) * 2 + (g0_ & 1)) * GRB;
#if EWG_WA
      if constexpr (V == 0) {
        if (nvalid > 56) (void)ew_issue<64, V>(sbase, full0, w_); else if (nvalid > 48) (void)ew_issue<56, V>(sbase, full0, w_);
        else if (nvalid > 40) (void)ew_issue<48, V>(sbase, full0, w_); else if (nvalid > 32) (void)ew_issue<40, V>(sbase, full0, w_);
        else if (nvalid > 24) (void)ew_issue<32, V>(sbase, full0, w_); else if (nvalid > 16) (void)ew_issue<24, V>(sbase, full0, w_);
        else if (nvalid > 8) (void)ew_issue<16, V>(sbase, full0, w_); else (void)ew_issue<8, V>(sbase, full0, w_);
      } else
#endif
      if (V == 1 && EWG_S_N8) (void)ew_issue<8, V>(sbase, full0, w_);
      else if (Cfg<V>::WIDE && nvalid > 48) (void)ew_issue<Cfg<V>::WIDE ? 64 : 32, V>(sbase, full0, w_);
      else if (Cfg<V>::WIDE && nvalid > 32) (void)ew_issue<Cfg<V>::WIDE ? 48 : 32, V>(sbase, full0, w_);
      else if (nvalid > 16) (void)ew_issue<32, V>(sbase, full0, w_);
      else if (!EWG_N8 || nvalid > 8) (void)ew_issue<16, V>(sbase, full0, w_);
      else (void)ew_issue<8, V>(sbase, full0, w_);
    }
#endif
  }
  __syncthreads();
#ifdef EWG_TRACE
  if (t == 0) ewg_tr[gated][tri][11] = gtime();
#endif
#endif
  const int g0 = e * RG + Cfg<V>::WG * bx, g1 = g0 + 1;  // rows permuted in prepare (_ewg_perm)
  // EWG_PACK: Wc is [group pair][stage][2 groups][W 4 KB | S 1 KB]; W0 = this CTA's first group's record of stage 0
  const uint8_t* pk = Wc + (((size_t)(g0 >> 1) * NK) * 2 + (g0 & 1)) * GRB;
  Args a{X, tok, EWG_PACK ? pk : Wc + (size_t)g0 * NK * GW, Wc + (size_t)g1 * NK * GW, Sc + (size_t)g0 * NK * GS,
         Sc + (size_t)g1 * NK * GS, e * CAP + c0, NK, K, gated, done, tile, need, tri, Wc, wmap, pdlw};
#if EWG_SSQ
  a.ssq = ssq; a.ssq_nw = ssq_nw;
#endif
#if EWG_TS
  if (ts_sk > 1) {
    const int nk = NK / ts_sk;
    a.NK = nk; a.W0 += (size_t)ts_kp * nk * 2 * GRB; a.X += (size_t)ts_kp * nk * 128; a.ts_sk = ts_sk; a.ts_slot = ts_slot;
  }
#endif
#if EWG_EAW
  a.ew = ew_on ? ew_cnt<V>(nvalid) : 0;  // the same count thread 0 issued (compile-time per tile width)
#endif
  const float gsc = gs[e] * (EWG_SR ? 4194304.0f : 67108864.0f);
#if EWG_CPB > 1 && EWG_PACK && !EWG_PDL && !EWG_SSQ && !EWG_COOP && !EWG_RPROBE && !defined(EWG_TRACE)
#define EWG_RUN(NN) run2<NN, NB, V, PW, EWG_CPB>(a, Wc, e * RG, gsc, sbase, full0, empty0, out, N, bx * EWG_CPB, cols, nvalid)
#else
#define EWG_RUN(NN) run<NN, NB, V, PW, FP>(a, gsc, smem, sbase, full0, empty0, out, N, n0, nvalid, fpa)
#endif
#if EWG_WA
  if constexpr (V == 0) {
    if (nvalid > 56) EWG_RUN(64); else if (nvalid > 48) EWG_RUN(56); else if (nvalid > 40) EWG_RUN(48);
    else if (nvalid > 32) EWG_RUN(40); else if (nvalid > 24) EWG_RUN(32); else if (nvalid > 16) EWG_RUN(24);
    else if (nvalid > 8) EWG_RUN(16); else EWG_RUN(8);
  } else
#endif
  if (V == 1 && EWG_S_N8) EWG_RUN(8);  // small build for <= 8 tokens: N = 8 only (fewer registers)
  else if (Cfg<V>::WIDE && nvalid > 48) EWG_RUN(Cfg<V>::WIDE ? 64 : 32);
  else if (Cfg<V>::WIDE && nvalid > 32) EWG_RUN(Cfg<V>::WIDE ? 48 : 32);
  else if (nvalid > 16) EWG_RUN(32);
  else if (!EWG_N8 || nvalid > 8) EWG_RUN(16);
  else EWG_RUN(8);
#undef EWG_RUN
}

template <int NB, int V>
__global__ void __launch_bounds__(128 * (1 + Cfg<V>::WG), Cfg<V>::CTAS) ewg_gemm(
    const __nv_bfloat16* X, const int* __restrict__ tok, const int* __restrict__ cnt, const uint8_t* __restrict__ Wc,
    const uint8_t* __restrict__ Sc, const float* __restrict__ gs, __nv_bfloat16* __restrict__ out, int CAP, int N,
    int R, int K, int NL, int gated, int* done, int need, int pdlw, const __grid_constant__ CUtensorMap wmap SSQ_P) {
  // EWG_RP (moe24): GEMM1 is the CUDA route kernel's PDL dependent; wait for the routes before anything reads them
  // (and before admitting GEMM2, whose prologue reads cnt)
  if (EWG_RP && gated) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  // let PDL dependents launch at once (GEMM2 after GEMM1; after GEMM2, a consumer's PDL kernel such as decode_layer's
  // unpooler can preload its weights). No-op without PDL dependents.
  if (!(EWG_TRIG && gated)) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  // EWG_REV (lab): tile index counted down, so the worst-case grid's empty tiles (high indices) are the FIRST blocks
  // the scheduler issues and exit at once, instead of trailing the real ones and holding back GEMM2's PDL launch
  ewg_body<NB, V>(X, tok, cnt, Wc, Sc, gs, out, CAP, N, R, K, NL, gated, done, need, pdlw,
                  EWG_REV ? (int)(gridDim.y - 1 - blockIdx.y) : (int)blockIdx.y, blockIdx.x,
                  blockIdx.y * gridDim.x + blockIdx.x, &wmap SSQ_A);
}

#if EWGPWSPLIT
// EWG_PW_MIN_T (decode lane, Oct 25): the same kernel with PW = 0 (all 4 producer warps), picked per call by token count
template <int NB, int V>
__global__ void __launch_bounds__(128 * (1 + Cfg<V>::WG), Cfg<V>::CTAS) ewg_gemm_pw0(
    const __nv_bfloat16* X, const int* __restrict__ tok, const int* __restrict__ cnt, const uint8_t* __restrict__ Wc,
    const uint8_t* __restrict__ Sc, const float* __restrict__ gs, __nv_bfloat16* __restrict__ out, int CAP, int N,
    int R, int K, int NL, int gated, int* done, int need, int pdlw, const __grid_constant__ CUtensorMap wmap SSQ_P) {
  if (!(EWG_TRIG && gated)) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  ewg_body<NB, V, 0>(X, tok, cnt, Wc, Sc, gs, out, CAP, N, R, K, NL, gated, done, need, pdlw,
                     EWG_REV ? (int)(gridDim.y - 1 - blockIdx.y) : (int)blockIdx.y, blockIdx.x,
                     blockIdx.y * gridDim.x + blockIdx.x, &wmap SSQ_A);
}
#endif

// EWGPDET (env EWG_PRS_DET, moesmall): PRS split-K GEMM2 slices in ewg_y32 rows [ks * EWGPD_ROWS + split-tile row] (spl <= 128 tokens)
constexpr int EWGPD_ROWS = 128;
#if EWG_SKX
// EWG_SKX (moesmall, Oct 29): stream-K expert GEMM for calls whose tiles are all <= 8 tokens (mode-0 geometry, N = 8).
// The real work (tiles x column blocks x 128-k stages, in that order) is cut into G equal shares of 4-stage quanta, one
// per CTA (G = 2 per SM, all resident): every SM streams the same bytes, with no partial second wave. A CTA runs its
// share as up to 3 segments (column-block pieces) with the copy ring carried across them (as EWG_CPB / PRS). A column
// block split between CTAs: each piece stores its fp32 partial sums (per consumer thread: the 4 values epi reads) in
// its CTA's head / tail slot; the last piece to arrive (per-block counter) adds every piece IN K ORDER (fixed order, so
// the result does not depend on which CTA finished last) and runs the normal epilogue. No float atomics, no zeroing of
// float scratch; the counters are reset by their last arriver. Module-global scratch: one stream per module.
constexpr int EWGSK_GMAX = 264;
__device__ float4 ewgsk_ws[EWGSK_GMAX][2][256];  // [cta][0 = head piece, 1 = tail piece][consumer thread]
__device__ int ewgsk_cnt[2][4096];               // [gated][tile * CB + cb] arrivals of split column blocks
#ifdef EWG_TRACE  // lab: [gated][cta]: [0] entry, [1] first stage landed (consumer), [2 + j] end of segment j < 4 (nk << 56 |
// gtime), [6] end, [7] smid, [8] segments, [9] byte j = nk | last-arriver << 7
__device__ unsigned long long ewgsk_tr[2][EWGSK_GMAX][10];
#endif

DEV int ewgsk_q0(int c, int UQ, int G) { return (int)(((long long)UQ * c) / G); }
DEV int ewgsk_cta(int q, int UQ, int G) {  // the CTA whose quanta [q0(c), q0(c + 1)) hold quantum q
  int c = (int)(((long long)q * G) / UQ);
  while (c + 1 < G && ewgsk_q0(c + 1, UQ, G) <= q) ++c;
  while (c > 0 && ewgsk_q0(c, UQ, G) > q) --c;
  return c;
}

template <int NB>
__global__ void __launch_bounds__(384, 2) ewg_sk(
    const __nv_bfloat16* X, const int* __restrict__ tok, const int* __restrict__ cnt, const uint8_t* __restrict__ Wc,
    const float* __restrict__ gs, __nv_bfloat16* __restrict__ out, int CAP, int N, int R, int K, int NL, int gated,
    int pdlw) {
  constexpr int V = 0, NN = 8, Q = 4;
  if (EWG_RP && gated) asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  const int ln = threadIdx.x & 31;
  const int n = ln < NL ? cnt[ln] : 0, nt = (n + BT - 1) / BT;
  int inc = nt;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, inc, o);
    if (ln >= o) inc += y;
  }
  const int NTL = __shfl_sync(0xffffffffu, inc, 31);
  const int cols = (gated ? 32 : 64) * Cfg<V>::WG, CB = N / cols, NK = K / 128, RG = R / 64, QB = NK / Q;
  const int UQ = NTL * CB * QB, G = gridDim.x, c = blockIdx.x;
  // one wave of whole blocks fits: one block per CTA (no pieces); else G equal shares
  const bool ob = NTL * CB <= G;
  const int qa = ob ? c * QB : ewgsk_q0(c, UQ, G), qb = ob ? (c < NTL * CB ? qa + QB : qa) : ewgsk_q0(c + 1, UQ, G);
  if (qa >= qb) return;  // fewer quanta than CTAs: nothing here
#ifdef EWG_TRACE
  if (threadIdx.x == 0) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); ewgsk_tr[gated][c][0] = gtime(); ewgsk_tr[gated][c][7] = sm_; }
#endif
  extern __shared__ __align__(16) uint8_t smem_raw[];
  __shared__ int sk_last;
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t sbase = raw + ((1024 - (raw & 1023)) & 1023);
  const uint32_t full0 = sbase + Cfg<V>::PIPE, empty0 = full0 + 8 * 12;
  const int t = threadIdx.x;
  if (t == 0) {
    for (int i = 0; i < 12; ++i) { mbar_init(full0 + 8 * i, 32 * 4 + 1); mbar_init(empty0 + 8 * i, 4 * Cfg<V>::WG); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  const int u0 = qa * Q, u1 = qb * Q, BS = CB * NK;  // this CTA's stages; stages per tile
  // segment of stage u: tile, column block, first k stage, stage count (ends at the block's end or the share's end)
#define EWGSK_SEG                                                                                                  \
    const int tile = u / BS, cb = (u - tile * BS) / NK, k0 = u - tile * BS - cb * NK, nk = min(NK - k0, u1 - u);   \
    const unsigned hit = __ballot_sync(0xffffffffu, inc > tile);                                                    \
    const int e = __ffs(hit) - 1;                                                                                    \
    const int c0 = (tile - __shfl_sync(0xffffffffu, inc - nt, e)) * BT, n_e = __shfl_sync(0xffffffffu, n, e);       \
    const int nvalid = min(BT, n_e - c0);                                                                            \
    const int g0 = e * RG + Cfg<V>::WG * cb;                                                                         \
    const uint8_t* pk = Wc + (((size_t)(g0 >> 1) * NK) * 2 + (g0 & 1) + 2 * k0) * GRB;                              \
    Args a{X + k0 * 128, tok, pk, pk, nullptr, nullptr, e * CAP + c0, nk, K, gated, nullptr, tile, 0, c, Wc, nullptr, pdlw};
  if (t < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(Cfg<V>::PREG));
    int gc = 0;
#pragma unroll 1
    for (int u = u0; u < u1;) {
      EWGSK_SEG
#if EWG_EAW
      a.ew = 0;
#endif
      producer<NN, V, 4>(a, sbase, full0, empty0, t, nvalid, gc);
      gc += nk; u += nk;
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(Cfg<V>::CREG));
  const int ct = t - 128, warp = ct >> 5, lane = ct & 31, wg = warp >> 2, v = warp & 3, g = lane >> 2, q4 = lane & 3;
  const uint32_t wo = Geo<NN, V>::XS + wg * (GW + GS) + v * 1024 + lane * 16, so = Geo<NN, V>::XS + wg * (GW + GS) + GW + v * (GS / 4);
  int gc = 0;
  int pu[2] = {-1, -1}, arr[2] = {0, 0};  // split pieces: segment start (head, tail); ct 0: arrivals before this one
#pragma unroll 1
  for (int u = u0; u < u1;) {
    EWGSK_SEG
    const float gsc = gs[e] * (EWG_SR ? 4194304.0f : 67108864.0f);  // loaded before the main loop (latency hidden)
    float acc[Chains<NN>::C * NN / 2];
#pragma unroll
    for (int i = 0; i < Chains<NN>::C * NN / 2; ++i) acc[i] = 0.f;
#ifdef EWG_TRACE
    if (ct == 0 && u == u0) { mbar_wait(full0, 0); ewgsk_tr[gated][c][1] = gtime(); }
#endif
    consumer<NN, NB, V>(acc, opaque(sbase), full0, empty0, lane, g, nk, wo, so, nullptr, nullptr, gc, u + nk < u1);
    if (nk == NK) {
      epi<NN>(acc, a, gsc, out, N, cb * cols, nvalid, wg, v, g, q4);
    } else {  // a piece of a split column block: store it; count the arrival now, act on the count at the CTA's end
      const int slot = u == u0 ? 0 : 1;  // the share's first segment (head) or its last (tail)
      __stcg(&ewgsk_ws[c][slot][ct], make_float4(acc[0], acc[1], acc[2], acc[3]));
      asm volatile("bar.sync 1, 256;\n" ::: "memory");  // the CTA's piece stores happen before ct 0's release (cumulative)
      if (ct == 0) { __threadfence(); arr[slot] = atomicAdd(&ewgsk_cnt[gated][tile * CB + cb], 1); }
      pu[slot] = u;
    }
#ifdef EWG_TRACE
    { const int j_ = (u - u0 == 0) ? 0 : (int)ewgsk_tr[gated][c][8];
      if (ct == 0 && j_ < 4) { ewgsk_tr[gated][c][2 + j_] = gtime();
        ewgsk_tr[gated][c][9] = (j_ ? ewgsk_tr[gated][c][9] : 0ull) | ((unsigned long long)nk << (8 * j_)); }
      if (ct == 0) ewgsk_tr[gated][c][8] = j_ + 1; }
#endif
    gc += nk; u += nk;
  }
  if (pu[0] >= 0 || pu[1] >= 0) {  // the last piece of a block to arrive adds every piece in K order and runs the epilogue
#pragma unroll 1
    for (int sl = 0; sl < 2; ++sl) {
      if (pu[sl] < 0) continue;
      const int u = pu[sl];
      EWGSK_SEG
      const int gcb = tile * CB + cb, ub = gcb * NK;
      const int cf = ewgsk_cta(ub / Q, UQ, G), cl = ewgsk_cta((ub + NK) / Q - 1, UQ, G);
      asm volatile("bar.sync 1, 256;\n" ::: "memory");
      if (ct == 0) sk_last = arr[sl] == cl - cf;
      asm volatile("bar.sync 1, 256;\n" ::: "memory");
      if (sk_last) {
        __threadfence();
        float acc[Chains<NN>::C * NN / 2];
        float4 s4 = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int j = cf; j <= cl; ++j) {  // K order: the sum does not depend on which piece arrived last
          const float4 p4 = __ldcg(&ewgsk_ws[j][(j == cf && ewgsk_q0(cf, UQ, G) * Q < ub) ? 1 : 0][ct]);
          s4.x += p4.x; s4.y += p4.y; s4.z += p4.z; s4.w += p4.w;
        }
        acc[0] = s4.x; acc[1] = s4.y; acc[2] = s4.z; acc[3] = s4.w;
        epi<NN>(acc, a, gs[e] * (EWG_SR ? 4194304.0f : 67108864.0f), out, N, cb * cols, nvalid, wg, v, g, q4);
        if (ct == 0) ewgsk_cnt[gated][gcb] = 0;
#ifdef EWG_TRACE
        if (ct == 0) ewgsk_tr[gated][c][9] |= 128ull << (8 * (sl == 0 ? 0 : min(3, (int)ewgsk_tr[gated][c][8] - 1)));
#endif
      }
    }
  }
#ifdef EWG_TRACE
  if (ct == 0) ewgsk_tr[gated][c][6] = gtime();
#endif
#undef EWGSK_SEG
}

void ewg_launch_sk(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor gs,
                   torch::Tensor out, int64_t CAP, int64_t N, int64_t R, bool gated, int64_t pdlw, int64_t grid) {
  auto st = c10::cuda::getCurrentCUDAStream();
  const int K = X.size(1), E = cnt.size(0);
  TORCH_CHECK(grid <= EWGSK_GMAX && (K / 128) % 4 == 0 && E <= 32, "ewg_launch_sk: grid / K / E out of range");
  const int smem = EWG_PIPE + 1024 + 16 * 12;
  auto kern = ewg_sk<(EWG_WF ? 8 : 4)>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = ((!gated && pdlw) || (gated && EWG_RP)) ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)X.data_ptr(), (const int*)tok.data_ptr<int>(),
                                    (const int*)cnt.data_ptr<int>(), (const uint8_t*)Wc.data_ptr(),
                                    (const float*)gs.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (int)CAP, (int)N,
                                    (int)R, K, E, (int)gated, (int)pdlw));
}
torch::Tensor ewg_sk_trace() {
#ifdef EWG_TRACE
  auto t = torch::empty({2, EWGSK_GMAX, 10}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), ewgsk_tr, sizeof(ewgsk_tr));
  return t;
#else
  return torch::empty({0}, torch::dtype(torch::kInt64));
#endif
}
#else
torch::Tensor ewg_sk_trace() { return torch::empty({0}, torch::dtype(torch::kInt64)); }
void ewg_launch_sk(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor gs,
                   torch::Tensor out, int64_t CAP, int64_t N, int64_t R, bool gated, int64_t pdlw, int64_t grid) {
  TORCH_CHECK(false, "ewg_launch_sk needs an EWG_SKX build");
}
#endif

static void ewg_launch_impl(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc,
                torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, bool gated, int64_t nbuf,
                int64_t tiles, torch::Tensor ctl, int64_t need, int64_t mode, int64_t pdlw, torch::Tensor wmap,
                int64_t pw0, float* ssq, const float* ssq_nw) {  // mode: 0 default, 1 small, 2 one WG; pw0: the PW = 0 instances (EWGPWSPLIT builds)
  CUtensorMap map;
  memcpy(&map, wmap.data_ptr(), sizeof(map));
  auto st = c10::cuda::getCurrentCUDAStream();
  const int K = X.size(1);
  const int E = cnt.size(0);
  TORCH_CHECK(!EWG_SU || (K / 128) % 4 == 0, "EWG_SU: K / 128 must be a multiple of 4");
  int smem = (mode == 2 ? EWG_PIPE_W : mode ? EWG_PIPE_S : EWG_PIPE) + 1024 + 16 * 12;
  const int wg = mode == 2 ? 1 : 2;
  const int cbx = N / ((gated ? 32 : 64) * wg) / EWG_CPB;
  // EWG_TS (moe23): tail pieces need up to EWG_TS_SL more blocks than the real items
  dim3 grid(cbx, tiles);  // EWG_CPB: column blocks per CTA (run2); EWG_TS pieces fit in the worst-case grid's empty blocks or are not split
  int* done = ctl.numel() ? ctl.data_ptr<int>() : nullptr;
  auto go = [&](auto kern) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid; cfg.blockDim = dim3(128 * (1 + wg)); cfg.dynamicSmemBytes = smem; cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = ((!gated && (done || pdlw)) || (gated && EWG_RP)) ? 1 : 0;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)X.data_ptr(), (const int*)tok.data_ptr<int>(),
                                      (const int*)cnt.data_ptr<int>(), (const uint8_t*)Wc.data_ptr(),
                                      (const uint8_t*)Sc.data_ptr(), (const float*)gs.data_ptr<float>(),
                                      (__nv_bfloat16*)out.data_ptr(), (int)CAP, (int)N, (int)R, K, E, (int)gated, done,
                                      (int)need, (int)pdlw, map SSQ_A));
  };
#if EWGPWSPLIT
  if (pw0) {
    if (mode == 2) { if (nbuf == 4) go(ewg_gemm_pw0<4, 2>); else if (nbuf == 3) go(ewg_gemm_pw0<3, 2>); else go(ewg_gemm_pw0<2, 2>); }
    else if (mode == 1) { if (nbuf == 4) go(ewg_gemm_pw0<4, 1>); else if (nbuf == 3) go(ewg_gemm_pw0<3, 1>); else go(ewg_gemm_pw0<2, 1>); }
    else if (nbuf == 4) go(ewg_gemm_pw0<(EWG_WF ? 8 : 4), 0>); else if (nbuf == 3) go(ewg_gemm_pw0<3, 0>); else go(ewg_gemm_pw0<2, 0>);
    return;
  }
#else
  TORCH_CHECK(!pw0, "expert_wgs: pw0 needs an EWG_PW_MIN_T build");
#endif
  if (mode == 2) { if (nbuf == 4) go(ewg_gemm<4, 2>); else if (nbuf == 3) go(ewg_gemm<3, 2>); else go(ewg_gemm<2, 2>); }
  else if (mode == 1) { if (nbuf == 4) go(ewg_gemm<4, 1>); else if (nbuf == 3) go(ewg_gemm<3, 1>); else go(ewg_gemm<2, 1>); }
  else if (nbuf == 4) go(ewg_gemm<(EWG_WF ? 8 : 4), 0>); else if (nbuf == 3) go(ewg_gemm<3, 0>); else go(ewg_gemm<2, 0>);
}

void ewg_launch_pw(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc,
                torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, bool gated, int64_t nbuf,
                int64_t tiles, torch::Tensor ctl, int64_t need, int64_t mode, int64_t pdlw, torch::Tensor wmap,
                int64_t pw0) {
  ewg_launch_impl(X, tok, cnt, Wc, Sc, gs, out, CAP, N, R, gated, nbuf, tiles, ctl, need, mode, pdlw, wmap, pw0, nullptr, nullptr);
}

// EWG_SSQ (moe18): ewg_launch_pw + the GEMM2 sum-of-squares buffer ssq [rows, N / 16] and the norm weight nw [N] (fp32)
void ewg_launch_ss(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc,
                torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, bool gated, int64_t nbuf,
                int64_t tiles, torch::Tensor ctl, int64_t need, int64_t mode, int64_t pdlw, torch::Tensor wmap,
                int64_t pw0, torch::Tensor ssq, torch::Tensor nw) {
  TORCH_CHECK(EWG_SSQ, "ewg_launch_ss needs an EWG_SSQ build");
  ewg_launch_impl(X, tok, cnt, Wc, Sc, gs, out, CAP, N, R, gated, nbuf, tiles, ctl, need, mode, pdlw, wmap, pw0,
                  ssq.data_ptr<float>(), nw.data_ptr<float>());
}

void ewg_launch(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc,
                torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, bool gated, int64_t nbuf,
                int64_t tiles, torch::Tensor ctl, int64_t need, int64_t mode, int64_t pdlw, torch::Tensor wmap) {
  ewg_launch_pw(X, tok, cnt, Wc, Sc, gs, out, CAP, N, R, gated, nbuf, tiles, ctl, need, mode, pdlw, wmap, 0);
}

// EWG_RP (moe24): _et_route in CUDA (same outputs: tok [E, CAP], cnt [E], pos [M * 8]) that admits its PDL dependent
// (GEMM1 / PRS) at once, so their launch and CTA setup overlap the routing. CTA e ranks expert e's routes in id order.
__global__ void __launch_bounds__(1024) ewg_route_k(const int* __restrict__ ids, int* __restrict__ tok, int* __restrict__ cnt,
                                                    int* __restrict__ pos, int M8, int CAP, int NL) {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  __shared__ int wsum[32];
  const int e = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  int base = 0;
  for (int i0 = 0; i0 < M8; i0 += blockDim.x) {
    const int i = i0 + threadIdx.x;
    const int id = i < M8 ? ids[i] : -1;
    const bool hit = id == e;
    const unsigned b = __ballot_sync(0xffffffffu, hit);
    if (lane == 0) wsum[warp] = __popc(b);
    __syncthreads();
    int off = base, tot = 0;
    for (int w = 0; w < nw; ++w) { const int v = wsum[w]; tot += v; if (w < warp) off += v; }
    if (hit) { const int p = off + __popc(b & ((1u << lane) - 1)); tok[e * CAP + p] = i >> 3; pos[i] = e * CAP + p; }
    if (e == 0 && i < M8 && (id < 0 || id >= NL)) pos[i] = -1;
    base += tot;
    __syncthreads();
  }
  if (threadIdx.x == 0) cnt[e] = base;
}

void ewg_route(torch::Tensor ids, torch::Tensor tok, torch::Tensor cnt, torch::Tensor pos) {
  const int M8 = ids.numel(), E = cnt.size(0), CAP = tok.size(1);
  const int th = M8 >= 1024 ? 1024 : (M8 + 31) / 32 * 32;
  ewg_route_k<<<E, th, 0, c10::cuda::getCurrentCUDAStream()>>>(ids.data_ptr<int>(), tok.data_ptr<int>(), cnt.data_ptr<int>(),
                                                              pos.data_ptr<int>(), M8, CAP, E);
  C10_CUDA_CHECK(cudaGetLastError());
}

#if EWG_FP
#if EWG_FP_TR  // lab: post CTA phase stamps (globaltimer): entry, after wait, after loads, before store, after store
__device__ unsigned long long ewg_fp_tr[1024][5];
#define FPTR(i) if (tid == 0) { unsigned long long tt; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tt)); ewg_fp_tr[t][i] = tt; }
#else
#define FPTR(i)
#endif
// EWG_FP=2 post: one CTA of 4096 / CPT threads per token, launched as GEMM2's PDL dependent; pos / weights / nw load
// before griddepcontrol.wait, then one round of y loads (all local routes at once), per-route sums of squares (shuffles +
// smem), weighted sum, bf16 store. Same math as _ewg_post (z = bf16(y * nw); r = rsqrt(sum z^2 / H + eps)).
template <int CPT, int F32 = 0>  // F32 (PRS split-K GEMM2): y is the fp32 sum y32, rounded to bf16 first (as _ewg_post32)
__global__ void __launch_bounds__(4096 / CPT) ewg_post_g(const __grid_constant__ FoldArgs f, const void* __restrict__ yp,
                                                          const int* __restrict__ cntp, int spl, int nl, int cap) {
  // F32 2 (MIX): y bf16, f.ssq = y32; rows >= thr (first row of the first split tile, from cnt as ewg_prs) from y32
  int thr = 0x7fffffff;
#if EWGPDET
  int tbx = 0, tsx = 0;  // this lane's expert's first tile; the first split tile
#endif
  if constexpr (F32 == 2) {
    const int ln = threadIdx.x & 31, n = ln < nl ? cntp[ln] : 0, nt = (n + 7) / 8;
    int inc = nt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y_ = __shfl_up_sync(0xffffffffu, inc, o); if (ln >= o) inc += y_; }
    const int NTL = __shfl_sync(0xffffffffu, inc, 31), NSP = spl < 0 ? NTL : min(NTL, (spl + 31) / 32), ts = NTL - NSP;
    const unsigned h = __ballot_sync(0xffffffffu, inc > ts);
    if (h) { const int e = __ffs(h) - 1; thr = e * cap + (ts - __shfl_sync(0xffffffffu, inc - nt, e)) * 8; }
#if EWGPDET
    tbx = inc - nt; tsx = ts;
#endif
  }
  const __nv_bfloat16* y = (const __nv_bfloat16*)yp;
  constexpr int N = 4096, NW = N / CPT / 32;
  using V = typename std::conditional<CPT == 4, uint2, uint4>::type;
  constexpr int NV = CPT == 4 ? 1 : CPT / 8;  // vector loads per route row
  __shared__ float red[NW][8];
  const int t = blockIdx.x, tid = threadIdx.x, c = tid * CPT, warp = tid >> 5, lane = tid & 31;
  float nw[CPT];
#pragma unroll
  for (int j = 0; j < CPT; j += 4) { const float4 w4 = __ldg((const float4*)(f.nw + c + j)); nw[j] = w4.x; nw[j + 1] = w4.y; nw[j + 2] = w4.z; nw[j + 3] = w4.w; }
  int ps[8];
  float wt[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) { ps[s] = f.pos[t * 8 + s]; wt[s] = f.wts[t * 8 + s]; }
  const int tid_ = tid;
  { const int tid = tid_; FPTR(0) }
#if EWGPOSTLD  // decode layer (decx integ): let the post's own PDL dependent (the layer's unpooler) start preloading now
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  { const int tid = tid_; FPTR(1) }
  V yv[8][NV];
  if constexpr (F32 == 2) {
#pragma unroll
    for (int s = 0; s < 8; ++s)
      if (ps[s] >= thr) {
        __nv_bfloat162* yb = (__nv_bfloat162*)&yv[s][0];
#if EWGPDET  // the split row's EWG_PRS_SK9 K slices, added in K order (deterministic; no atomics, no zeroing)
        const int e_ = ps[s] / cap, r_ = ps[s] - e_ * cap;
        const int ci = (__shfl_sync(0xffffffffu, tbx, e_) + r_ / 8 - tsx) * 8 + (r_ & 7);
#pragma unroll
        for (int k = 0; k < CPT / 4; ++k) {
          float4 v4 = __ldcg((const float4*)((const float*)f.ssq + (size_t)ci * N + c) + k);
#pragma unroll
          for (int ks = 1; ks < EWG_PRS_SK9; ++ks) {
            const float4 w4 = __ldcg((const float4*)((const float*)f.ssq + ((size_t)ks * EWGPD_ROWS + ci) * N + c) + k);
            v4.x += w4.x; v4.y += w4.y; v4.z += w4.z; v4.w += w4.w;
          }
#else
#pragma unroll
        for (int k = 0; k < CPT / 4; ++k) {
          const float4 v4 = __ldcg((const float4*)((const float*)f.ssq + (size_t)ps[s] * N + c) + k);
#endif
          yb[2 * k] = __floats2bfloat162_rn(v4.x, v4.y); yb[2 * k + 1] = __floats2bfloat162_rn(v4.z, v4.w);
        }
      } else if (ps[s] >= 0) {
#pragma unroll
        for (int k = 0; k < NV; ++k) yv[s][k] = __ldcg((const V*)(y + (size_t)ps[s] * N + c) + k);
      }
  } else if constexpr (F32) {
#pragma unroll
    for (int s = 0; s < 8; ++s)
      if (ps[s] >= 0) {
        __nv_bfloat162* yb = (__nv_bfloat162*)&yv[s][0];
#pragma unroll
        for (int k = 0; k < CPT / 4; ++k) {
          const float4 v4 = __ldcg((const float4*)((const float*)yp + (size_t)ps[s] * N + c) + k);
          yb[2 * k] = __floats2bfloat162_rn(v4.x, v4.y); yb[2 * k + 1] = __floats2bfloat162_rn(v4.z, v4.w);
        }
      }
  } else {
#pragma unroll
    for (int s = 0; s < 8; ++s)
      if (ps[s] >= 0)
#pragma unroll
        for (int k = 0; k < NV; ++k) yv[s][k] = __ldcg((const V*)(y + (size_t)ps[s] * N + c) + k);
  }
  float z[8][CPT], q[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    q[s] = 0.f;
    if (ps[s] >= 0) {
      const __nv_bfloat16* yh = (const __nv_bfloat16*)&yv[s][0];
#pragma unroll
      for (int j = 0; j < CPT; ++j) {
        z[s][j] = __bfloat162float(__float2bfloat16_rn(__bfloat162float(yh[j]) * nw[j]));
        q[s] += z[s][j] * z[s][j];
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) q[s] += __shfl_xor_sync(0xffffffffu, q[s], o);
      if (lane == 0) red[warp][s] = q[s];
    }
  }
  __syncthreads();
  float o[CPT];
#pragma unroll
  for (int j = 0; j < CPT; ++j) o[j] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s)
    if (ps[s] >= 0) {
      float qs = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) qs += red[w][s];
      const float r = wt[s] * rsqrtf(qs / N + f.eps);
#pragma unroll
      for (int j = 0; j < CPT; ++j) o[j] += z[s][j] * r;
    }
  V ov[NV];
  __nv_bfloat162* oh = (__nv_bfloat162*)&ov[0];
#pragma unroll
  for (int j = 0; j < CPT / 2; ++j) oh[j] = __floats2bfloat162_rn(o[2 * j], o[2 * j + 1]);
#pragma unroll
  for (int k = 0; k < NV; ++k) ((V*)(f.out + (size_t)t * N + c))[k] = ov[k];
#if EWG_FP_TR
  __syncthreads(); __threadfence();
#endif
  { const int tid = tid_; FPTR(4) }
}

// winmoe-f (Oct 28): ewg_post_g<8> twin keeping z as bf16 in y's registers (2 CTAs/SM at MINB 2), bitwise equal
template <int MINB>
__global__ void __launch_bounds__(512, MINB) ewg_post_l3(const __grid_constant__ FoldArgs f, const void* __restrict__ yp) {
  const __nv_bfloat16* y = (const __nv_bfloat16*)yp;
  constexpr int N = 4096, CPT = 8, NW = 16;
  __shared__ float red[NW][8];
  const int t = blockIdx.x, tid = threadIdx.x, c = tid * CPT, warp = tid >> 5, lane = tid & 31;
  const float4 w0 = __ldg((const float4*)(f.nw + c)), w1 = __ldg((const float4*)(f.nw + c + 4));
  int ps[8];
  float wt[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) { ps[s] = f.pos[t * 8 + s]; wt[s] = f.wts[t * 8 + s]; }
  FPTR(0)
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  FPTR(1)
  uint4 yv[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) yv[s] = ps[s] >= 0 ? __ldcg((const uint4*)(y + (size_t)ps[s] * N + c)) : make_uint4(0, 0, 0, 0);
  const float nw[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (ps[s] >= 0) {
      __nv_bfloat16* yh = (__nv_bfloat16*)&yv[s];
      float q = 0.f;
#pragma unroll
      for (int j = 0; j < CPT; ++j) {
        const __nv_bfloat16 zb = __float2bfloat16_rn(__bfloat162float(yh[j]) * nw[j]);
        const float z = __bfloat162float(zb);
        q += z * z;
        yh[j] = zb;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
      if (lane == 0) red[warp][s] = q;
    }
  }
  __syncthreads();
  float o[CPT];
#pragma unroll
  for (int j = 0; j < CPT; ++j) o[j] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s)
    if (ps[s] >= 0) {
      float qs = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) qs += red[w][s];
      const float r = wt[s] * rsqrtf(qs / N + f.eps);
      const __nv_bfloat16* zh = (const __nv_bfloat16*)&yv[s];
#pragma unroll
      for (int j = 0; j < CPT; ++j) o[j] += __bfloat162float(zh[j]) * r;
    }
  uint4 ov;
  __nv_bfloat162* oh = (__nv_bfloat162*)&ov;
#pragma unroll
  for (int j = 0; j < CPT / 2; ++j) oh[j] = __floats2bfloat162_rn(o[2 * j], o[2 * j + 1]);
  *(uint4*)(f.out + (size_t)t * N + c) = ov;
#if EWG_FP_TR
  __syncthreads(); __threadfence();
#endif
  FPTR(4)
}
torch::Tensor ewg_fp_trace() {
#if EWG_FP_TR
  auto o = torch::empty({1024, 5}, torch::dtype(torch::kInt64));
  cudaMemcpyFromSymbol(o.data_ptr(), ewg_fp_tr, sizeof(ewg_fp_tr));
  return o;
#else
  return torch::empty({0}, torch::dtype(torch::kInt64));
#endif
}
void ewg_post_gdc(torch::Tensor y, torch::Tensor nw, torch::Tensor pos, torch::Tensor wts, torch::Tensor fout, double eps, int64_t cpt) {
  const bool f32 = y.scalar_type() == torch::kFloat32;
  TORCH_CHECK(fout.size(1) == 4096 && (!f32 || cpt == 8), "ewg_post_gdc: H 4096; fp32 y with cpt 8");
  FoldArgs fp{nullptr, nw.data_ptr<float>(), pos.data_ptr<int>(), wts.data_ptr<float>(), (__nv_bfloat16*)fout.data_ptr(), (float)eps};
  cudaLaunchConfig_t pc = {};
  pc.gridDim = dim3(fout.size(0)); pc.blockDim = dim3(4096 / cpt); pc.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  pc.attrs = at; pc.numAttrs = 1;
  const void* yp = y.data_ptr();
  if (f32) C10_CUDA_CHECK(cudaLaunchKernelEx(&pc, ewg_post_g<8, 1>, fp, yp, (const int*)nullptr, 0, 0, 0));
  else if (cpt == 4) C10_CUDA_CHECK(cudaLaunchKernelEx(&pc, ewg_post_g<4>, fp, yp, (const int*)nullptr, 0, 0, 0));
  else if (cpt == 16) C10_CUDA_CHECK(cudaLaunchKernelEx(&pc, ewg_post_g<16>, fp, yp, (const int*)nullptr, 0, 0, 0));
  else if (cpt == 8) C10_CUDA_CHECK(cudaLaunchKernelEx(&pc, ewg_post_g<8>, fp, yp, (const int*)nullptr, 0, 0, 0));
  else if (cpt == 201) { pc.blockDim = dim3(512); C10_CUDA_CHECK(cudaLaunchKernelEx(&pc, ewg_post_l3<1>, fp, yp)); }
  else if (cpt == 202) { pc.blockDim = dim3(512); C10_CUDA_CHECK(cudaLaunchKernelEx(&pc, ewg_post_l3<2>, fp, yp)); }
  else TORCH_CHECK(false, "ewg_post_gdc: cpt 4, 8 or 16");
}
void ewg_post_gdm(torch::Tensor y, torch::Tensor y32, torch::Tensor cnt, int64_t spl, torch::Tensor nw, torch::Tensor pos, torch::Tensor wts, torch::Tensor fout, double eps) {
  FoldArgs fp{y32.data_ptr<float>(), nw.data_ptr<float>(), pos.data_ptr<int>(), wts.data_ptr<float>(), (__nv_bfloat16*)fout.data_ptr(), (float)eps};
  cudaLaunchConfig_t pc = {};
  pc.gridDim = dim3(fout.size(0)); pc.blockDim = dim3(4096 / 8); pc.stream = c10::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  pc.attrs = at; pc.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&pc, ewg_post_g<8, 2>, fp, (const void*)y.data_ptr(), (const int*)cnt.data_ptr<int>(), (int)spl, (int)cnt.size(0), (int)fout.size(0)));
}
#else
void ewg_post_gdm(torch::Tensor y, torch::Tensor y32, torch::Tensor cnt, int64_t spl, torch::Tensor nw, torch::Tensor pos, torch::Tensor wts, torch::Tensor fout, double eps) { TORCH_CHECK(false, "EWG_FP build"); }
torch::Tensor ewg_fp_trace() { return torch::empty({0}, torch::dtype(torch::kInt64)); }
void ewg_post_gdc(torch::Tensor y, torch::Tensor nw, torch::Tensor pos, torch::Tensor wts, torch::Tensor fout, double eps, int64_t cpt) {
  TORCH_CHECK(false, "ewg_post_gdc needs an EWG_FP build");
}
#endif
#if EWG_FP == 1  // moe24 lab, measured and killed (BEAM moe24): GEMM2 arrival tickets + counter-gated posts

// EWG_FP post: CTA (token t, column chunk) of _ewg_post's math, launched as GEMM2's PDL dependent (no griddepcontrol.wait:
// it waits on its own token's arrivals instead). The chunk's last CTA to finish resets the token's counters.
__global__ void __launch_bounds__(256) ewg_post_fp(const __grid_constant__ FoldArgs f, const __nv_bfloat16* __restrict__ y,
                                                   int N, int CB) {
  __shared__ float rs[8];
  __shared__ int ps[8];
  const int t = blockIdx.x, tid = threadIdx.x, c = (blockIdx.y * blockDim.x + tid) * 8;
  const float4 w0 = __ldg((const float4*)(f.nw + c)), w1 = __ldg((const float4*)(f.nw + c + 4));
  int p = -1;
  if (tid < 8) { p = f.pos[t * 8 + tid]; ps[tid] = p; }
  const int np = __syncthreads_count(tid < 8 && p >= 0);
  if (EWG_FP_T && tid == 0 && np) {
    const int target = np * CB;
    int v;
    while (true) {
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ewg_fp_cnt + t) : "memory");
      if (v >= target) break;
      __nanosleep(32);
    }
  }
  __syncthreads();
  const int warp = tid >> 5, lane = tid & 31, G = N / 16;
  for (int s = warp; s < 8; s += blockDim.x >> 5) {
    const int q_p = ps[s];
    float q = 0.f;
    if (q_p >= 0)
      for (int k = lane * 4; k < G; k += 128) {
        const float4 z = __ldcg((const float4*)(f.ssq + (size_t)q_p * G + k));
        q += (z.x + z.y) + (z.z + z.w);
      }
#pragma unroll
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    if (lane == 0) rs[s] = q_p >= 0 ? f.wts[t * 8 + s] * rsqrtf(q / N + f.eps) : 0.f;
  }
  __syncthreads();
  uint4 yv[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) yv[s] = ps[s] >= 0 ? __ldcg((const uint4*)(y + (size_t)ps[s] * N + c)) : make_uint4(0, 0, 0, 0);
  const float nw8[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
  float o[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) o[j] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const __nv_bfloat16* yh = (const __nv_bfloat16*)&yv[s];
    const float r = rs[s];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] += __bfloat162float(__float2bfloat16_rn(__bfloat162float(yh[j]) * nw8[j])) * r;
  }
  uint4 ov;
  __nv_bfloat162* oh = (__nv_bfloat162*)&ov;
#pragma unroll
  for (int j = 0; j < 4; ++j) oh[j] = __floats2bfloat162_rn(o[2 * j], o[2 * j + 1]);
  *(uint4*)(f.out + (size_t)t * N + c) = ov;
  if (EWG_FP_T && np) {
    __syncthreads();
    if (tid == 0 && atomicAdd(ewg_fp_fin + t, 1) == (int)gridDim.y - 1) { ewg_fp_fin[t] = 0; ewg_fp_cnt[t] = 0; }
  }
}

// EWG_FP_C=1: one 512-thread CTA per token (8 features per thread), full rows, so no GEMM2 sums of squares (ewg_gemm_fp<2>
// only releases arrivals). After the ticket: one round of loads (all 8 route rows at once), z = bf16(y * nw), per-route
// sums of squares by warp shuffles + smem, then the weighted sum. pos / weights / nw load before the wait.
template <int GDC>  // GDC 1 (EWG_FP=2): plain GEMM2, no tickets; the post waits with griddepcontrol.wait (PDL) after its loads
__global__ void __launch_bounds__(512) ewg_post_fp1(const __grid_constant__ FoldArgs f, const __nv_bfloat16* __restrict__ y,
                                                    int CB) {
  constexpr int N = 4096;
  __shared__ float red[16][8];
  const int t = blockIdx.x, tid = threadIdx.x, c = tid * 8, warp = tid >> 5, lane = tid & 31;
  const float4 w0 = __ldg((const float4*)(f.nw + c)), w1 = __ldg((const float4*)(f.nw + c + 4));
  int ps[8];
  float wt[8];
  int np = 0;
#pragma unroll
  for (int s = 0; s < 8; ++s) { ps[s] = f.pos[t * 8 + s]; wt[s] = f.wts[t * 8 + s]; np += ps[s] >= 0; }
  FPTR(0)
  if (GDC) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
  } else {
    if (EWG_FP_T && tid == 0 && np) {
      const int target = np * CB;
      int v;
      while (true) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ewg_fp_cnt + t) : "memory");
        if (v >= target) break;
        __nanosleep(32);
      }
    }
    __syncthreads();
  }
  FPTR(1)
  uint4 yv[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) yv[s] = ps[s] >= 0 ? __ldcg((const uint4*)(y + (size_t)ps[s] * N + c)) : make_uint4(0, 0, 0, 0);
#if EWG_FP_TR
  if (tid == 0) { unsigned k = yv[0].x ^ yv[7].w; asm volatile("" :: "r"(k)); }
#endif
  FPTR(2)
  const float nw8[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
  float z[8][8], q[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {  // block-uniform branches: only this token's local routes cost math
    q[s] = 0.f;
    if (ps[s] >= 0) {
      const __nv_bfloat16* yh = (const __nv_bfloat16*)&yv[s];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        z[s][j] = __bfloat162float(__float2bfloat16_rn(__bfloat162float(yh[j]) * nw8[j]));
        q[s] += z[s][j] * z[s][j];
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) q[s] += __shfl_xor_sync(0xffffffffu, q[s], o);
    }
  }
  if (lane < 8) {
    float qq = q[0];
#pragma unroll
    for (int s = 1; s < 8; ++s) if (lane == s) qq = q[s];
    red[warp][lane] = qq;
  }
  __syncthreads();
  float o[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) o[j] = 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s)
    if (ps[s] >= 0) {
      float qs = 0.f;
#pragma unroll
      for (int w = 0; w < 16; ++w) qs += red[w][s];
      const float r = wt[s] * rsqrtf(qs / N + f.eps);
#pragma unroll
      for (int j = 0; j < 8; ++j) o[j] += z[s][j] * r;
    }
  uint4 ov;
  __nv_bfloat162* oh = (__nv_bfloat162*)&ov;
#pragma unroll
  for (int j = 0; j < 4; ++j) oh[j] = __floats2bfloat162_rn(o[2 * j], o[2 * j + 1]);
  FPTR(3)
  *(uint4*)(f.out + (size_t)t * N + c) = ov;
#if EWG_FP_TR
  __syncthreads(); __threadfence();
#endif
  FPTR(4)
  if (!GDC && EWG_FP_T && tid == 0 && np) ewg_fp_cnt[t] = 0;  // every thread has passed the wait (the __syncthreads above)
}
// EWG_FP (moe24): GEMM2 (mode 2, NB 4) with the post kernel folded in (fold_epi). The grid has one extra tile row; its
// first CTA writes zero rows for tokens with no local pair (after GEMM1, so it never races an earlier kernel's reads).
template <int FP>
__global__ void __launch_bounds__(128 * (1 + Cfg<2>::WG), Cfg<2>::CTAS) ewg_gemm_fp(
    const __nv_bfloat16* X, const int* __restrict__ tok, const int* __restrict__ cnt, const uint8_t* __restrict__ Wc,
    const uint8_t* __restrict__ Sc, const float* __restrict__ gs, __nv_bfloat16* __restrict__ out, int CAP, int N,
    int R, int K, int NL, int gated, int* done, int need, int pdlw, const __grid_constant__ CUtensorMap wmap,
    const __grid_constant__ FoldArgs fp, int M) {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  ewg_body<4, 2, EWG_PW, FP>(X, tok, cnt, Wc, Sc, gs, out, CAP, N, R, K, NL, gated, done, need, pdlw, (int)blockIdx.y,
                            blockIdx.x, blockIdx.y * gridDim.x + blockIdx.x, &wmap, &fp);
}

void ewg_launch_fp(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc,
                   torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, int64_t nbuf, int64_t tiles,
                   int64_t pdlw, torch::Tensor wmap, torch::Tensor ssq, torch::Tensor nw, torch::Tensor pos,
                   torch::Tensor wts, torch::Tensor fout, double eps, int64_t pchunks, int64_t ppdl) {
  TORCH_CHECK(nbuf == 4 && !EWG_SSQ && !EWG_TS && EWG_CPB == 1 && fout.size(0) <= 1024 && N == 4096, "ewg_launch_fp: unsupported build");
  CUtensorMap map;
  memcpy(&map, wmap.data_ptr(), sizeof(map));
  FoldArgs fp{ssq.data_ptr<float>(), nw.data_ptr<float>(), pos.data_ptr<int>(), wts.data_ptr<float>(),
              (__nv_bfloat16*)fout.data_ptr(), (float)eps};
  auto st = c10::cuda::getCurrentCUDAStream();
  const int K = X.size(1), E = cnt.size(0), smem = EWG_PIPE_W + 1024 + 16 * 12;
  auto kern = pchunks == 1 ? ewg_gemm_fp<2> : ewg_gemm_fp<1>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 64, tiles); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = pdlw ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)X.data_ptr(), (const int*)tok.data_ptr<int>(),
                                    (const int*)cnt.data_ptr<int>(), (const uint8_t*)Wc.data_ptr(),
                                    (const uint8_t*)Sc.data_ptr(), (const float*)gs.data_ptr<float>(),
                                    (__nv_bfloat16*)out.data_ptr(), (int)CAP, (int)N, (int)R, K, E, 0, (int*)nullptr,
                                    0, (int)pdlw, map, fp, (int)fout.size(0)));
  cudaLaunchConfig_t pc = {};
  pc.gridDim = dim3(fout.size(0), pchunks); pc.blockDim = dim3(N / 8 / pchunks); pc.stream = st;
  at[0].val.programmaticStreamSerializationAllowed = ppdl ? 1 : 0;
  pc.attrs = at; pc.numAttrs = 1;
  if (pchunks == 1) C10_CUDA_CHECK(cudaLaunchKernelEx(&pc, ewg_post_fp1<0>, fp, (const __nv_bfloat16*)out.data_ptr(), (int)N / 64));
  else C10_CUDA_CHECK(cudaLaunchKernelEx(&pc, ewg_post_fp, fp, (const __nv_bfloat16*)out.data_ptr(), (int)N, (int)(N / 64)));
}


#else
void ewg_launch_fp(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc,
                   torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, int64_t nbuf, int64_t tiles,
                   int64_t pdlw, torch::Tensor wmap, torch::Tensor ssq, torch::Tensor nw, torch::Tensor pos,
                   torch::Tensor wts, torch::Tensor fout, double eps, int64_t pchunks, int64_t ppdl) {
  TORCH_CHECK(false, "ewg_launch_fp needs an EWG_FP build");
}
#endif

#if EWG_PRS
// EWG_PRS (lab, lane-1028): persistent GEMM1 for <= 8 tokens (every tile is N = 8): gridDim.x CTAs (EWG_CTAS per SM),
// the copy ring flows across (tile, column block) items (producer and consumers carry the stage counter), so only a
// CTA's first item pays the prologue + first-stage latency. Epilogue per item from registers.
// EWG_PRS 1: items dealt round-robin (static). 2: first item = blockIdx.x, then the producer claims the next item from
// a global ticket once it has issued the current item's copies, and hands it to the consumers through smem (itq,
// published by the first stage's full barrier); -1 = no more items (an empty stage completes the barrier). The last
// CTA to finish resets the ticket for the next call.
// BTW (moe22, EWG_PRS_BT9): token slots per tile for this call; 16 = tiles of <= 16 tokens in a 16-row ring, items of
// 9-16 tokens as wgmma N = 16 (one decode per weight for experts holding 9-16 tokens), <= 8 as mma.sync N = 8
template <int NB, int SKT, int BTW = EWG_PRS_BT>  // SKT: GEMM2 split-K ways (moe20: picked per call, SKT / SKT9)
__global__ void __launch_bounds__(384, EWG_CTAS) ewg_prs(
    const __nv_bfloat16* X, const int* __restrict__ tok, const int* __restrict__ cnt, const uint8_t* __restrict__ Wc,
    const uint8_t* __restrict__ Sc, const float* __restrict__ gs, __nv_bfloat16* __restrict__ out, int CAP, int N,
    int R, int K, int NL, int* tk, const uint8_t* __restrict__ Wc2, const float* __restrict__ gs2,
    __nv_bfloat16* __restrict__ out2, int N2, int* done, float* __restrict__ y32, int spl, int etk) {
  // EWG_PRS 3: GEMM2 items follow GEMM1's in the same ticket stream and ring (X2 = out, K2 = N, R2 = N2); a GEMM2
  // item waits for its tile's CB GEMM1 items (done[tile]); every item is claimed (no co-residency assumption)
  if (EWG_RP) asm volatile("griddepcontrol.wait;\n" ::: "memory");  // EWG_RP (moe24): the route kernel's PDL dependent
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  int tk0 = 0;  // moex/prs ETK: the first ticket's atomic in flight under the cnt load, scan and mbarrier init
  if (etk && threadIdx.x == 0) tk0 = atomicAdd(tk, 1);
  const int ln = threadIdx.x & 31;
  const int n = ln < NL ? cnt[ln] : 0, nt = (n + BTW - 1) / BTW;
  int inc = nt;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, inc, o);
    if (ln >= o) inc += y;
  }
  const int CB = N / 64, RG = R / 64, NK = K / 128;
  const int NTL = __shfl_sync(0xffffffffu, inc, 31), T1 = NTL * CB, CB2 = N2 / 128;
  // EWG_PRS_SK (SKT): GEMM2 items of the last EWG_PRS_SKT tiles (0 = all) split K ways (fp32 red.add into y32; the tail)
  // moex/prs: spl = whole GEMM2 items at the end of the list to split (rounded up to tiles; < 0 = all)
  const int NSP = SKT == 1 || spl < 0 ? NTL : min(NTL, (spl + CB2 - 1) / CB2), NWH = (NTL - NSP) * CB2;
  const int T = EWG_PRS == 3 ? T1 + NWH + NSP * CB2 * SKT : T1;
  if (EWG_PRS == 3 && SKT > 1 && blockIdx.x == 0 && threadIdx.x < 32) {  // moex/prs MIX: first y32 row for the post
    const int ts_ = NTL - NSP;  // first split tile; rows e * CAP + slot ascend with the tile order
    const unsigned h_ = __ballot_sync(0xffffffffu, inc > ts_);
    int thr_ = 0x7fffffff;
    if (h_) { const int e_ = __ffs(h_) - 1; thr_ = e_ * CAP + (ts_ - __shfl_sync(0xffffffffu, inc - nt, e_)) * BTW; }
    (void)thr_;
  }
  if (!etk && (int)blockIdx.x >= T) {  // ETK: a CTA holding a ticket runs the normal loop (ticket >= T: no items)
    if (EWG_PRS >= 2 && threadIdx.x == 0 && atomicAdd(tk + 1, 1) == (int)gridDim.x - 1) {
      tk[0] = 0; tk[1] = 0;
      if (EWG_PRS == 3) for (int i = 0; i < NTL; ++i) done[i] = 0;
    }
    return;
  }
  extern __shared__ __align__(16) uint8_t smem_raw[];
  const uint32_t raw = smem_u32(smem_raw);
  const uint32_t sbase = raw + ((1024 - (raw & 1023)) & 1023);
  const uint32_t full0 = sbase + Cfg<0>::PIPE, empty0 = full0 + 8 * 12;
  volatile int* itq = (volatile int*)(smem_raw + (sbase - raw) + Cfg<0>::PIPE + 192);  // [4] item queue + [2] broadcast
  const int t = threadIdx.x;
  constexpr int PWP = EWG_PW ? EWG_PW : 4;  // EWG_PW (lab): producer warps running the item loop (every item is N = 8)
  if (t == 0) {
    for (int i = 0; i < 12; ++i) { mbar_init(full0 + 8 * i, 32 * PWP + 1); mbar_init(empty0 + 8 * i, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (etk) itq[5] = tk0;
  }
  __syncthreads();
  constexpr int PN = EWG_PRS_N;  // moe20: PRS item width (16: mma.sync n8 x 2 per decoded A fragment)
  constexpr int RNW = BTW > 8 ? 16 : PN;  // moe22: ring geometry (BTW 16: every stage holds 16 activation rows)
  static_assert(BTW <= 8 || (BTW == 16 && PN == 8 && SKT == 1), "EWG_PRS_BT9 16: N = 8 items, no GEMM2 split-K");
  using G8 = Geo<RNW, 0>;
// EWG_IOR (moe21): item order chunk-fastest inside each expert (consecutive tickets = one column block's chunks),
// so an expert with > BTP tokens streams each weight stage from DRAM about once (L2 merges the concurrent misses)
#if EWG_IOR
#define PRS_TC_                                                                                                    \
    const unsigned hio_ = __ballot_sync(0xffffffffu, inc * cbn > ii);                                              \
    const int eio_ = __ffs(hio_) - 1;                                                                              \
    const int ntE_ = __shfl_sync(0xffffffffu, nt, eio_), tbE_ = __shfl_sync(0xffffffffu, inc, eio_) - ntE_;        \
    const int jio_ = ii - tbE_ * cbn;                                                                              \
    const int cb = jio_ / ntE_, tile = tbE_ + (jio_ - cb * ntE_);
#else
#define PRS_TC_ const int tile = ii / cbn, cb = ii - tile * cbn;
#endif
#define PRS_ITEM_                                                                                                  \
    const bool g2 = EWG_PRS == 3 && it >= T1;                                                                      \
    const int r2_ = it - T1, sp = g2 && r2_ >= NWH;                                                                \
    const int cbn = g2 ? CB2 : CB, ii = !g2 ? it : sp ? NWH + (r2_ - NWH) / SKT : r2_;                      \
    const int ks = sp ? (r2_ - NWH) % SKT : 0;                                                              \
    PRS_TC_                                                                                                        \
    const unsigned hit = __ballot_sync(0xffffffffu, inc > tile);                                                   \
    const int e = __ffs(hit) - 1;                                                                                  \
    const int c0 = (tile - __shfl_sync(0xffffffffu, inc - nt, e)) * BTW, n_e = __shfl_sync(0xffffffffu, n, e);      \
    const int nvalid = min(BTW, n_e - c0);                                                                          \
    const int g0 = e * (g2 ? N2 / 64 : RG) + 2 * cb, nk = g2 ? N / 128 / (sp ? SKT : 1) : NK;                            \
    const uint8_t* pk = (g2 ? Wc2 : Wc) + (((size_t)(g0 >> 1) * (g2 ? N / 128 : NK)) * 2 + 2 * ks * nk) * GRB; \
    Args a{g2 ? out + ks * nk * 128 : X, tok, pk, pk, Sc, Sc, e * CAP + c0, nk, g2 ? N : K, g2 ? 0 : 1, nullptr, tile, 0,          \
           (int)blockIdx.x, Wc, nullptr, 0};
  if (t < 128) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(Cfg<0>::PREG));
    if (t >= 32 * PWP) return;
#ifdef EWG_TRACE
    if (t == 0) ewg_tr[1][blockIdx.x][9] = 0;
#endif
    int it = blockIdx.x;
    int a_nk = NK, nclaim = 0;
    unsigned long long tdm = 0;  // EWG_PRS_DM: GEMM1-complete tiles seen by this CTA
    if (EWG_PRS == 3) {
      if (!etk) {
        if (t == 0) itq[5] = atomicAdd(tk, 1);
        asm volatile("bar.sync 2, %0;\n" :: "n"(32 * PWP) : "memory");
      }
      it = itq[5];
    }
#pragma unroll 1
    for (int gc = 0, j = 0;; gc += a_nk, ++j) {
      if (EWG_PRS >= 2 && t == 0) itq[j & 3] = it < T ? it : -1;  // published by this item's first full barrier
      if (it >= T) {
        if (EWG_PRS >= 2) {  // empty stage: completes the full barrier the consumers wait on next
          const int st = gc % G8::STAGES;
          if (gc >= G8::STAGES) mbar_wait(empty0 + 8 * st, ((gc / G8::STAGES) & 1) ^ 1);
          mbar_arrive(full0 + 8 * st);
          if (t == 0) {
            mbar_arrive(full0 + 8 * st);
            if (EWG_PRS == 2 && atomicAdd(tk + 1, 1) == (int)gridDim.x - 1) { tk[0] = 0; tk[1] = 0; }  // every claim is done
          }
        }
        break;
      }
      {
#ifdef EWG_TRACE
        if (t == 0 && it < 8192) ewg_it[it][5] = gtime();
#endif
        PRS_ITEM_
        a_nk = nk;
        int prei = 0;
        if (g2 && (EWG_PRS_WF == 1 || EWG_PRS_WF == 2 || EWG_PRS_WF == 4)) {  // EWG_PRS_WF: issue this piece's weight
          // copies (independent of GEMM1) before the done poll, so the poll's round trip overlaps them; the activations
          // follow once the tile's GEMM1 items are done. 4: only the stages whose slot is already free (no blocking)
          prei = min(nk, G8::STAGES);
          if (t == 0) {
            int st = gc % G8::STAGES;
            uint32_t ph = (gc / G8::STAGES) & 1;
            const uint8_t* w = pk;
            for (int c = 0; c < prei; ++c) {
              if (EWG_PRS_WF == 4 && gc + c >= G8::STAGES && !mbar_test(empty0 + 8 * st, ph ^ 1)) { prei = c; break; }
              if (gc + c >= G8::STAGES) mbar_wait(empty0 + 8 * st, ph ^ 1);
              const uint32_t br = full0 + 8 * st;
              mbar_expect(br, 2 * GRB);
              bulk(sbase + st * G8::STAGE + G8::XS, w, 2 * GRB, br, evf_pol());
              w += 2 * GRB;
              if (++st == G8::STAGES) { st = 0; ph ^= 1; }
            }
            if (EWG_PRS_WF == 4) itq[6] = prei;
          }
        }
        if (g2 && EWG_PRS_WF != 2 && EWG_PRS_WF != 3) {  // this tile's GEMM1 items are all claimed (tickets are in order) and never wait: no deadlock
#ifdef EWG_TRACE
          const unsigned long long w0_ = gtime();
#endif
          // tiles this CTA already saw complete are not polled again (one L2 round trip under full DRAM load)
          if (t == 0 && !(EWG_PRS_DM && tile < 64 && ((tdm >> tile) & 1))) {
            while (ld_acquire(done + tile) < CB) __nanosleep(64);
            if (tile < 64) tdm |= 1ull << tile;
          }
#ifdef EWG_TRACE
          if (t == 0) ewg_tr[1][blockIdx.x][11] += gtime() - w0_;
          if (t == 0 && it < 8192) ewg_it[it][6] = gtime();
#endif
          asm volatile("bar.sync 2, %0;\n" :: "n"(32 * PWP) : "memory");
#ifdef EWG_TRACE
          if (t == 0 && it < 8192) ewg_it[it][7] = gtime();
#endif
        }
        if (g2 && EWG_PRS_WF == 4) prei = itq[6];  // after the poll's bar.sync; rewritten only after the piece's handoff barrier
#ifdef EWG_TRACE
        unsigned long long* its_ = it < 8192 ? ewg_it[it] : nullptr;
#else
        unsigned long long* its_ = nullptr;
#endif
        if constexpr (BTW > 8) {  // moe22: item class by its token count (one wgmma instance in the loop: N = 16)
          if (nvalid > 8) producer<16, 0, PWP, RNW>(a, sbase, full0, empty0, t, nvalid, gc, (EWG_PRS >= 2 && EWG_PRS_CL) ? tk : nullptr, &nclaim, its_, prei);
          else producer<8, 0, PWP, RNW>(a, sbase, full0, empty0, t, nvalid, gc, (EWG_PRS >= 2 && EWG_PRS_CL) ? tk : nullptr, &nclaim, its_, prei);
        } else
        producer<PN, 0, PWP>(a, sbase, full0, empty0, t, nvalid, gc, (EWG_PRS >= 2 && EWG_PRS_CL) ? tk : nullptr, &nclaim, its_, prei);
      }
      if (EWG_PRS >= 2) {
#ifdef EWG_TRACE
        const unsigned long long c0_ = gtime();
#endif
        if (t == 0) itq[4 + (j & 1)] = (EWG_PRS_CL ? nclaim : atomicAdd(tk, 1)) + (EWG_PRS == 3 ? 0 : (int)gridDim.x);
#ifdef EWG_TRACE
        if (t == 0) { (void)*(volatile int*)&itq[4 + (j & 1)]; ewg_tr[1][blockIdx.x][10] += gtime() - c0_; }
#endif
        asm volatile("bar.sync 2, %0;\n" :: "n"(32 * PWP) : "memory");
        it = itq[4 + (j & 1)];
      } else {
        it += gridDim.x;
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(Cfg<0>::CREG));
  const int ct = t - 128, warp = ct >> 5, lane = ct & 31, wg = warp >> 2, v = warp & 3, g = lane >> 2, q4 = lane & 3;
#ifdef EWG_TRACE  // lab (prs_trace.py): ewg_tr[1][blockIdx.x]: [0] consumer start, [1 + j] end of item j, [12] smid, [13] items
  if (ct == 0) { ewg_tr[1][blockIdx.x][0] = gtime(); ewg_tr[1][blockIdx.x][11] = 0; ewg_tr[1][blockIdx.x][10] = 0; ewg_tr[1][blockIdx.x][8] = 0; uint32_t sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); ewg_tr[1][blockIdx.x][12] = sm; }
#endif
  int it = blockIdx.x, a_nk = NK;
#pragma unroll 1
  for (int gc = 0, j = 0;; gc += a_nk, ++j) {
    if (EWG_PRS >= 2) {
#ifdef EWG_TRACE
      const unsigned long long q0_ = gtime();
#endif
      mbar_wait(full0 + 8 * (gc % G8::STAGES), (gc / G8::STAGES) & 1);
#ifdef EWG_TRACE
      if (ct == 0 && j > 0) ewg_tr[1][blockIdx.x][8] += gtime() - q0_;  // consumer idle at item starts (not the first)
#endif
      it = itq[j & 3];
      if (it < 0) break;
#ifdef EWG_TRACE
      if (ct == 0 && it < 8192) { ewg_it[it][2] = gtime(); ewg_it[it][4] = blockIdx.x | ((unsigned long long)j << 16); }
#endif
    } else if (it >= T) break;
    PRS_ITEM_
    constexpr int ACN = BTW > 8 ? NCh<16, false>::C * 8 : NCh<PN, PN == 16>::C * PN / 2;
    float acc[ACN];
#pragma unroll
    for (int i = 0; i < ACN; ++i) acc[i] = 0.f;
    a_nk = nk;
#ifdef EWG_TRACE
#define PRS_CTS_ (ct == 0 && it < 8192) ? ewg_st[it][2] : nullptr
#else
#define PRS_CTS_ nullptr
#endif
    if constexpr (BTW > 8) {
      if (nvalid > 8)
        consumer<16, NB, 0, false, RNW>(acc, opaque(sbase), full0, empty0, lane, g, nk, G8::XS + wg * (GW + GS) + v * 1024 + lane * 16,
                                        G8::XS + wg * (GW + GS) + GW + v * (GS / 4), Sc, nullptr, gc, true, PRS_CTS_);
      else
        consumer<8, NB, 0, false, RNW>(acc, opaque(sbase), full0, empty0, lane, g, nk, G8::XS + wg * (GW + GS) + v * 1024 + lane * 16,
                                       G8::XS + wg * (GW + GS) + GW + v * (GS / 4), Sc, nullptr, gc, true, PRS_CTS_);
    } else
    consumer<PN, NB, 0, PN == 16>(acc, opaque(sbase), full0, empty0, lane, g, nk, G8::XS + wg * (GW + GS) + v * 1024 + lane * 16,
                       G8::XS + wg * (GW + GS) + GW + v * (GS / 4), Sc, nullptr, gc, true, PRS_CTS_);
#undef PRS_CTS_
    if (g2 && SKT > 1 && sp) {  // MIX: only split pieces; fp32 into y32 (zeroed by the tile's GEMM1 items; post rounds to bf16): split
      const float gsc2 = gs2[e] * (EWG_SR ? 4194304.0f : 67108864.0f);  // pieces add, whole items store
#pragma unroll
      for (int u = 0; u < PN / 4; ++u) {  // u: n8 block (u >> 1) and column (u & 1)
        const int tk = 8 * (u >> 1) + 2 * q4 + (u & 1);
        if (tk < nvalid) {
#if EWGPDET  // moesmall: each K piece stores its own slice [ks][split-tile row]; the post adds the slices in K order
          float* yp = y32 + ((size_t)ks * EWGPD_ROWS + (tile - (NTL - NSP)) * BTW + tk) * N2 + cb * 128 + 64 * wg + 16 * v + 2 * g;
          const int ia = 4 * (u >> 1) + (u & 1);
          *(float2*)yp = make_float2(acc[ia] * gsc2, acc[ia + 2] * gsc2);
#else
          float* yp = y32 + (size_t)(a.slot0 + tk) * N2 + cb * 128 + 64 * wg + 16 * v + 2 * g;
          const int ia = 4 * (u >> 1) + (u & 1);
          if (sp) { atomicAdd(yp, acc[ia] * gsc2); atomicAdd(yp + 1, acc[ia + 2] * gsc2); }
          else *(float2*)yp = make_float2(acc[ia] * gsc2, acc[ia + 2] * gsc2);
#endif
        }
      }
    } else if constexpr (BTW > 8) {  // moe22: wide items' epilogue by class
      const float gsc_ = (g2 ? gs2[e] : gs[e]) * (EWG_SR ? 4194304.0f : 67108864.0f);
      __nv_bfloat16* o_ = g2 ? out2 : out;
      const int n_ = g2 ? N2 : N, c_ = g2 ? cb * 128 : cb * 64;
      if (nvalid > 8) epi<16>(acc, a, gsc_, o_, n_, c_, nvalid, wg, v, g, q4);
      else epi<8>(acc, a, gsc_, o_, n_, c_, nvalid, wg, v, g, q4);
    } else if (g2) epi<PN>(acc, a, gs2[e] * (EWG_SR ? 4194304.0f : 67108864.0f), out2, N2, cb * 128, nvalid, wg, v, g, q4);
    else epi<PN>(acc, a, gs[e] * (EWG_SR ? 4194304.0f : 67108864.0f), out, N, cb * 64, nvalid, wg, v, g, q4);
    if (EWG_PRS == 3 && !g2) {  // publish this GEMM1 item to the tile's GEMM2 items
      if (!EWGPDET && SKT > 1 && tile >= NTL - NSP && ct < 16 * PN && (ct >> 4) < nvalid)  // MIX: split tiles only; zero this tile's y32 columns cb * 64 .. + 63 first
        *(float4*)(y32 + (size_t)(a.slot0 + (ct >> 4)) * N2 + cb * 64 + (ct & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (!EWG_PRS_F1) __threadfence();
      asm volatile("bar.sync 1, 256;\n" ::: "memory");
      // EWG_PRS_F1: one cumulative gpu fence after the CTA barrier (the cooperative-groups grid-sync pattern)
      if (ct == 0) { if (EWG_PRS_F1) __threadfence(); atomicAdd(done + tile, 1); }
    }
#ifdef EWG_TRACE
    if (ct == 0 && j < 7) ewg_tr[1][blockIdx.x][1 + j] = gtime() | ((unsigned long long)g2 << 62);
    if (ct == 0 && it < 8192) ewg_it[it][3] = gtime();
    if (ct == 0) ewg_tr[1][blockIdx.x][13] = j + 1;
#endif
    if (EWG_PRS < 2) it += gridDim.x;
  }
  // EWG_PRS 3: the last CTA's consumers to finish reset the ticket and the tile counters (every claim, every done read
  // and every done increment of every CTA happened before its consumers exit)
  if (EWG_PRS == 3 && ct == 0 && atomicAdd(tk + 1, 1) == (int)gridDim.x - 1) {
    tk[0] = 0; tk[1] = 0;
    for (int i = 0; i < NTL; ++i) done[i] = 0;
  }
#undef PRS_ITEM_
#undef PRS_TC_
}

void ewg_prs_launch(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc,
                    torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, int64_t nbuf, int64_t grid,
                    torch::Tensor tk, torch::Tensor Wc2, torch::Tensor gs2, torch::Tensor out2, torch::Tensor done,
                    torch::Tensor y32, int64_t spl, int64_t etk) {
  const int sk = CAP <= 8 ? EWG_PRS_SK : EWG_PRS_SK9;  // moe20: G2 split-K ways by token count (CAP = M)
  auto st = c10::cuda::getCurrentCUDAStream();
  const int smem = EWG_PIPE + 1024 + 16 * 12 + 64;
  TORCH_CHECK(!EWG_SU || ((X.size(1) / 128) % 4 == 0 && (out.size(1) / 128 / sk) % 4 == 0),
              "EWG_SU: every item's stage count must be a multiple of 4");
  auto go = [&](auto kern) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((int)grid); cfg.blockDim = dim3(384); cfg.dynamicSmemBytes = smem; cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = EWG_RP ? 1 : 0;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const __nv_bfloat16*)X.data_ptr(), (const int*)tok.data_ptr<int>(),
        (const int*)cnt.data_ptr<int>(), (const uint8_t*)Wc.data_ptr(), (const uint8_t*)Sc.data_ptr(),
        (const float*)gs.data_ptr<float>(), (__nv_bfloat16*)out.data_ptr(), (int)CAP, (int)N, (int)R, (int)X.size(1),
        (int)cnt.size(0), tk.data_ptr<int>(), (const uint8_t*)Wc2.data_ptr(), (const float*)gs2.data_ptr<float>(),
        (__nv_bfloat16*)out2.data_ptr(), (int)out2.size(1), done.data_ptr<int>(), y32.data_ptr<float>(), (int)spl, (int)etk));
  };
  if (CAP > 8 && EWG_PRS_BT9 != EWG_PRS_BT) {  // moe22: wide tiles above 8 tokens (nbuf 4 only: one more instance)
    TORCH_CHECK(nbuf == 4, "EWG_PRS_BT9: nbuf 4 only");
    go(ewg_prs<4, EWG_PRS_SK9, EWG_PRS_BT9>);
  } else
  if (sk == EWG_PRS_SK) { if (nbuf == 4) go(ewg_prs<4, EWG_PRS_SK>); else if (nbuf == 3) go(ewg_prs<3, EWG_PRS_SK>); else go(ewg_prs<2, EWG_PRS_SK>); }
  else { if (nbuf == 4) go(ewg_prs<4, EWG_PRS_SK9>); else if (nbuf == 3) go(ewg_prs<3, EWG_PRS_SK9>); else go(ewg_prs<2, EWG_PRS_SK9>); }
}
#else
void ewg_prs_launch(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc,
                    torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, int64_t nbuf, int64_t grid,
                    torch::Tensor tk, torch::Tensor Wc2, torch::Tensor gs2, torch::Tensor out2, torch::Tensor done,
                    torch::Tensor y32, int64_t spl, int64_t etk) {
  TORCH_CHECK(false, "built without EWG_PRS");
}
#endif

// EWG_TMA: a 2D tensor map over a packed weight buffer viewed as [bytes / 1 KB rows, 256 x u32], box = box_rows rows
torch::Tensor ewg_make_map(torch::Tensor buf, int64_t box_rows, int64_t promo) {
  auto out = torch::zeros({(int64_t)sizeof(CUtensorMap)}, torch::dtype(torch::kUInt8));
  CUtensorMap* m = reinterpret_cast<CUtensorMap*>(out.data_ptr());
  const cuuint64_t rows = buf.numel() * buf.element_size() / 1024;
  cuuint64_t gdim[2] = {256, rows}, gstride[1] = {1024};
  cuuint32_t box[2] = {256, (cuuint32_t)box_rows}, es[2] = {1, 1};
  const CUtensorMapL2promotion pr = promo == 1 ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B
                                  : promo == 2 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE;
  CUresult r = cuTensorMapEncodeTiled(m, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, buf.data_ptr(), gdim, gstride, box, es,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, pr,
                                      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "ewg_make_map: cuTensorMapEncodeTiled failed ", (int)r);
  return out;
}

torch::Tensor ewg_trace() {
#ifdef EWG_TRACE
  auto t = torch::empty({2, 8192, 14}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), ewg_tr, sizeof(ewg_tr));
  return t;
#else
  return torch::empty({0}, torch::dtype(torch::kInt64));
#endif
}

torch::Tensor ewg_items() {
#ifdef EWG_TRACE
  auto t = torch::empty({8192, 8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), ewg_it, sizeof(ewg_it));
  return t;
#else
  return torch::empty({0}, torch::dtype(torch::kInt64));
#endif
}

torch::Tensor ewg_stages() {
#ifdef EWG_TRACE
  auto t = torch::empty({8192, 3, 8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), ewg_st, sizeof(ewg_st));
  return t;
#else
  return torch::empty({0}, torch::dtype(torch::kInt64));
#endif
}

std::vector<int64_t> ewg_attrs() {
  cudaFuncAttributes f, w;
  cudaFuncGetAttributes(&f, ewg_gemm<4, 0>);
  cudaFuncGetAttributes(&w, ewg_gemm<4, 2>);
  return {f.numRegs, (int64_t)f.localSizeBytes, w.numRegs, (int64_t)w.localSizeBytes};
}
"""

_EWG_PIPE = int(os.environ.get("EWG_PIPE", str(104 * 1024)))
_EWG_CTAS = int(os.environ.get("EWG_CTAS", "2"))
_EWG_NB = int(os.environ.get("EWG_NB", "4"))
_EWG_PREG = int(os.environ.get("EWG_PREG", "40"))
_EWG_CREG = int(os.environ.get("EWG_CREG", "96"))
# <= _EWG_SMALL tokens: N <= 32 build with its own budgets (3 CTAs per SM: 3 x (128 x 24 + 256 x 72) <= 64K regs)
_EWG_SMALL = int(os.environ.get("EWG_SMALL", "0"))
_EWG_PIPE_S = int(os.environ.get("EWG_PIPE_S", str(72 * 1024)))
_EWG_CTAS_S = int(os.environ.get("EWG_CTAS_S", "3"))
_EWG_PREG_S = int(os.environ.get("EWG_PREG_S", "24"))
_EWG_CREG_S = int(os.environ.get("EWG_CREG_S", "72"))
# _EWG_W1_MIN.._EWG_W1 tokens: one consumer warpgroup per CTA (64-row items), EWG_CTAS_W CTAs per SM (80 regs:
# 128 x 32 + 128 x 128). MOE-5 paired graph A/B: bs16 118.5 -> 110.5 us, bs32 166.1 -> 162.5; bs8 +2% (stays off),
# bs128 / 256 worse (+0.5 / +4%; 2 stages at N64)
_EWG_W1 = int(os.environ.get("EWG_W1", "64"))
_EWG_W1_MIN = int(os.environ.get("EWG_W1_MIN", "9"))
_EWG_W1_2 = int(os.environ.get("EWG_W1_2", "0"))  # lab: GEMM2 also uses 64-row CTAs up to this many tokens
# GEMM2 launched early by PDL, no counters: its CTAs land in GEMM1's tail, do their setup, then griddepcontrol.wait.
# 1 = setup only (MOE-5 paired A/B: bs16 -1.6%, bs32 -2.6%, bs128 -1.0%, bs256 -0.6%); 2 = also prefetch the first
# ring of weights (flat: steals GEMM1's bandwidth, like EWG_PDL)
_EWG_PDL2 = int(os.environ.get("EWG_PDL2", "1"))
_EWG_PIPE_W = int(os.environ.get("EWG_PIPE_W", "54272"))  # moe22: 4 one-WG CTAs per SM (53 KB rings; was 72 KB x 3)
_EWG_CTAS_W = int(os.environ.get("EWG_CTAS_W", "4"))  # moe22: decode routing T=16 grid -5.0/-5.2%, T=32 -0.5..-1.0%, MoE bs32 -1.0% avg (lab/moe22/o1-o3)
_EWG_PREG_W = int(os.environ.get("EWG_PREG_W", "32"))
_EWG_CREG_W = int(os.environ.get("EWG_CREG_W", "96"))  # moe22: (32 + 96) x 128 x 4 CTAs = the register file
_EWG_S_N8 = int(os.environ.get("EWG_S_N8", "0"))  # lab: the small build compiles only wgmma N = 8 (needs EWG_SMALL <= 8)
_EWG_PF = int(os.environ.get("EWG_PF", "0"))  # lab: next-stage register prefetch (prefill's #21); PFJ = after which wgmma
_EWG_PFJ = int(os.environ.get("EWG_PFJ", "5"))
_EWG_SD = int(os.environ.get("EWG_SD", "0"))  # lab: E4M3 scales loaded by each consumer thread from global (no smem)
_EWG_S8 = int(os.environ.get("EWG_S8", "0"))  # E4M3 scales in the stream (converted in registers) instead of bf16
_EWG_N8 = int(os.environ.get("EWG_N8", "1"))  # tiles of <= 8 tokens use wgmma N = 8
_EWG_NC = [int(c) for c in os.environ.get("EWG_NC", "4211")]  # accumulator chains for N = 16 / 32 / 48 / 64
_EWG_PDLPF = int(os.environ.get("EWG_PDLPF", "0"))  # EWG_PDL: also prefetch the first ring of weights before the wait
_EWG_PDL = int(os.environ.get("EWG_PDL", "0"))  # GEMM2 launched early, waits per tile (prefill's 360 -> 324 us)
_EWG_RELF = int(os.environ.get("EWG_RELF", "0"))  # EWG_PDL GEMM1 done counter: 1 = one red.release after the CTA barrier (compile-time)
_EWG_NOCTL = torch.empty(0, dtype=torch.int32)
_EWG_G = int(os.environ.get("EWG_G", "1"))  # wgmmas per commit group
_EWG_UNR = int(os.environ.get("EWG_UNR", "4"))  # K-loop unroll (MOE-5 paired, read flush: 4 vs 1 bs32 -3.4%, others 0 to -0.6%)
_EWG_EVF = int(os.environ.get("EWG_EVF", "1"))  # weights' bulk copies with an L2 evict_first policy: bs32 -1.3%, bs256 -1.0%, others 0 (cp.async .L2::cache_hint
# with evict_last on activations faulted: illegal instruction)
_EWG_DRY = int(os.environ.get("EWG_DRY", "0"))  # lab only: 1 = no math (copies only), 2 = no weight copies, 5 = no copies at all
# weights + bf16 scales of a (64-row group pair, 128-k stage) in one record [W g0 | S g0 | W g1 | S g1], one bulk copy per
# stage instead of 4 (MOE-5 paired, 12 reps: bs16 -1.3%, bs32 -3.3%, bs128 -5.6%, bs256 -3.2%)
_EWG_PACK = int(os.environ.get("EWG_PACK", "1"))
_EWG_TMA = int(os.environ.get("EWG_TMA", "0"))  # lab: packed records by tensor-map TMA; L2 promotion 1 = 256 B, 2 = 128 B, 3 = none
_EWG_NOMAP = torch.zeros(128, dtype=torch.uint8)
_EWG_RPROBE = int(os.environ.get("EWG_RPROBE", "0"))  # lab kill test: slice-owner fusion's atomics volume in GEMM1
_EWG_PACK_PREP = int(os.environ.get("EWG_PACK_PREP", "0"))  # lab: prepare the packed copy even when EWG_PACK=0 (A/B)
_EWG_COOP = int(os.environ.get("EWG_COOP", "0"))  # lab: cooperative cp.async delivery, no producer WG (64-row CTAs)
_EWG_MS = int(os.environ.get("EWG_MS", "0"))
_EWG_MS16 = int(os.environ.get("EWG_MS16", "0"))  # decx s20 cons: N = 16 tiles as two mma.sync n8 per fragment (PRS's MS16): 1 = every
# V, 2 = mode-1 (V = 1) instances only. Not bitwise vs wgmma N = 16 (max |d| 5e-7 of max). With EWG_MS_S8 + layer2 DL_EWS1="9:16":
# d16s GEMM1 45.4 -> 42.2 us (muse_decode_layer/lab/prof/s20/cons/c4, c7). Source patched only when on (default module unchanged)
_EWG_MS_S8 = int(os.environ.get("EWG_MS_S8", "0"))  # mma.sync N=8 consumer in the E4M3 (<= EWG_S8_MAX tokens) module only  # lab: mma.sync m16n8k16 consumer for N = 8 tiles (math-only bench: -20% vs wgmma)
_EWG_SC2 = int(os.environ.get("EWG_SC2", "0"))  # lab: scale rows g, g+8 adjacent (2 LDS.128 per stage)
_EWG_TIE = int(os.environ.get("EWG_TIE", "0"))  # lab: tied fence on decoded A before wgmma.fence
_EWG_TCAP = int(os.environ.get("EWG_TCAP", "0"))  # lab: grid tiles capped (upper bound of a device-sized grid; not correct)
_EWG_REV = int(os.environ.get("EWG_REV", "0"))  # lab: empty worst-case tiles scheduled first
_EWG_PAIR = int(os.environ.get("EWG_PAIR", "0"))  # lab: wait 2 stages and load both stages' words at one point
_EWG_HW = int(os.environ.get("EWG_HW", "0"))  # lab ablations: 1 = full wait every 2nd stage (DRY=5 only), 2 = no weight/scale LDS (wrong output)
_EWG_L2N = int(os.environ.get("EWG_L2N", "0"))  # lab: L2 prefetch of the likely next CTA's first N stages (ramp hiding)
_EWG_SPIN = int(os.environ.get("EWG_SPIN", "0"))  # lab what-if: ns of spin added to every real CTA's prologue
_EWG_TRIG = int(os.environ.get("EWG_TRIG", "0"))  # lab: GEMM1's PDL trigger after its producer's last copy issue (not at start)
_EWG_PRS_MAX = int(os.environ.get("EWG_PRS_MAX", "8"))  # moe18 lab: PRS up to this many tokens (> 8 is an oracle: every tile must be <= 8 tokens)
_EWG_PRS = int(os.environ.get("EWG_PRS", "0"))  # lab: persistent GEMM1 (ring across items) for <= 8 tokens; 1 = round-robin deal, 2 = dynamic ticket
_EWG_PRS_CL = int(os.environ.get("EWG_PRS_CL", "0"))  # lab: claim the next item this many stages before the item's last copy (0 = after it)
_EWG_PRS_SK = int(os.environ.get("EWG_PRS_SK", "1"))  # lab (EWG_PRS 3): GEMM2 items split K this many ways (1/2/4/8)
_EWG_PRS_SKT = int(os.environ.get("EWG_PRS_SKT", "0"))  # retired (moex/prs): the kernel ignores it; use _PRS_SPL8 / _PRS_SPL9
_PRS_SPL8, _PRS_SPL9, _PRS_ETK = -1, -1, 0  # moex/prs (EWG_PRS 3, split K > 1): split only the last spl GEMM2 items at <= 8 / > 8 tokens (< 0 = all, the old behavior; >= 0 needs the CUDA MIX post, EWG_FP=2); ETK: first ticket under the scan
_EWG_PRS_DM = int(os.environ.get("EWG_PRS_DM", "1"))  # lab: cache completed tiles (skip the done poll)
_EWG_PRS_P32 = int(os.environ.get("EWG_PRS_P32", "0"))  # lab: post32 warps; 0 = serial rows (8 warps), else masked rows with this many warps
_EWG_PRS_F1 = int(os.environ.get("EWG_PRS_F1", "1"))  # lab: G1 publish with one fence (thread 0) instead of all threads
_EWG_PRS_WF = int(os.environ.get("EWG_PRS_WF", "0"))  # lab (lane-1029): G2 pieces issue their weight copies before the done poll; 2 = no poll (WRONG output, timing what-if)
_EWG_PRS_SK9 = int(os.environ.get("EWG_PRS_SK9", "0")) or _EWG_PRS_SK  # moe20: PRS G2 split-K above 8 tokens
_EWG_PRS_N = int(os.environ.get("EWG_PRS_N", "8"))  # moe20: PRS item width 8 or 16 (16: two mma.sync n8 per decoded fragment)
_EWG_PRS_BT = int(os.environ.get("EWG_PRS_BT", "64"))
_EWG_PRS_BT9 = int(os.environ.get("EWG_PRS_BT9", "0"))  # moe22: PRS tile width above 8 tokens (16: N = 16 wgmma items for 9-16-token tiles; 0 = EWG_PRS_BT)  # moe20: PRS token slots per tile (8: exact above 8 tokens per expert)
_EWG_PRS_GRID = int(os.environ.get("EWG_PRS_GRID", "0"))  # lab: persistent grid size (0 = EWG_CTAS x SMs)
_EWG_V3 = int(os.environ.get("EWG_V3", "1"))  # lane-1030: v3 fp4 bit layout in the E4M3 (s8) records + decode (paired: bs8 -1.2..-2.9%, bs16 -2.5..-2.8%, bs32 -2.1..-4.1%; 2 = IMAD.HI for the right shift, 3 = + IMAD scales: slower)
# v3: register r's (sign, e1, e0, m0) bits for the low element (high at +16 mod 32); see frag() EWG_V3
_EWG_V3_POS = [(15, 8, 7, 6), (13, 14, 5, 4), (9, 2, 1, 0), (3, 28, 27, 26)]
_EWG_V5 = int(os.environ.get("EWG_V5", "1"))  # moex-decode: v5 fp4 layout in the E4M3 (s8) records + frag
_EWG_V3_BF = int(os.environ.get("EWG_V3_BF", "0"))  # lab (lane-1031): v3 in the bf16-scale records (bs128 / 256 module) too
# lane-1103: producer warps running the stage loop for N <= 16 tiles and in EWG_PRS (0 = all 4). One warp issues the stage's
# bulk copy and every activation cp.async; the other three only spun on the empty barrier and arrived (20% of all issued
# instructions at bs32, lab/moe17/inst_lines_b32_1103e.txt). Paired ab2: bs32 -2.6..-3.3%, bs16 -2.0..-2.3%, bs8 -1.5..-2.6%,
# bs128 -0.7..-2.2%, bs256 flat; outputs bit-identical. Off under EWG_PDL (its named barrier needs all 4 warps).
_EWG_PW = int(os.environ.get("EWG_PW", "1"))
# EWG_WA (winmoe-a, Oct 28): wide n24/40/56 + G1->G2 per-tile counters only for mode-0 calls of _EWG_PDL_MIN..MAX tokens
# (needs _EWG_PDL = 1; one-warp producer kept: the counter wait's barrier now counts the warps that run). Bundle
# win/sub_c1.py: bs128 -1.6%, bs256 -0.8% fresh-paired, bit-identical. Default off.
_EWG_WA = int(os.environ.get("EWG_WA", "0"))
_EWG_PDL_MIN = int(os.environ.get("EWG_PDL_MIN", "65"))
_EWG_PDL_MAX = int(os.environ.get("EWG_PDL_MAX", "128"))
_EWG_PW = 0 if _EWG_PDL and not _EWG_WA else _EWG_PW
# decode lane (Oct 25): below this many tokens the call uses PW = 0 instances (compiled only when > 0; default 0 = PW at
# every T, the build unchanged). In the decode layer EWG_PW loses at T = 8/16 and wins at T >= 32 (prof/v40b.txt).
_EWG_PW_MIN_T = int(os.environ.get("EWG_PW_MIN_T", "0")) if _EWG_PW else 0
# moe18 (lane-1026): N = 8 mma.sync B fragments by one ldmatrix.x4 per 2 k16 steps instead of an x2 per step (default on: paired
# bs8 -1.0..-1.8%, bs32 -0.6..-1.1%, bs128 -0.4..-2.1%, bs256 -1.3..-1.5%, bs16 -1.3..+2.0%; outputs bit-identical; moe18/a1_lx4.txt)
_EWG_LX4 = int(os.environ.get("EWG_LX4", "1"))
_EWG_SSQ_MAX = int(os.environ.get("EWG_SSQ_MAX", "64"))  # moe18: EWG_SSQ only up to this many tokens (bs256: post_ss 5.1 vs _et_post 4.8 us)
_EWG_SSQ = int(os.environ.get("EWG_SSQ", "0"))  # moe18 lab: GEMM2 epilogue sums of squares + column-split post (_ewg_post_ss); value = H chunks per token
_EWG_PDLPRE = int(os.environ.get("EWG_PDLPRE", "0"))  # moe18 lab: with EWG_PDL2=2, GEMM2 issues only this many weight stages before griddepcontrol.wait
# moe19 (lane-1026b) instruction diet, all default on (paired vs off, moe19/a2_ab.txt: bs8 -5.0%, bs16 -1.0%, bs32 -1.7%,
# bs128 -2.3%, bs256 -2.9%; outputs bit-identical; census bs32 22.69 -> 21.32 instr/MMA, bs8 23.07 -> 20.26, bs256 -> 22.43).
# Compile-time (module name): EWG_HP = createpolicy once per producer (not per copy);
# EWG_LB = consumer ring state as (stage base, full-barrier address, phase) + precomputed N = 8 ldmatrix offsets;
# EWG_SR = E4M3 scale words stored rotated in the WSg8 records (s8 module only; 3 instead of 4 instrs per scale word)
_EWG_HP = int(os.environ.get("EWG_HP", "1"))
_EWG_LB = int(os.environ.get("EWG_LB", "1"))
_EWG_SR = int(os.environ.get("EWG_SR", "1"))
_EWG_TS = int(os.environ.get("EWG_TS", "0"))  # moe23 lab: mode-2 grid tail split, max K pieces per item of the last partial wave (0 = off)
_EWG_TS_SL = int(os.environ.get("EWG_TS_SL", "528"))
_EWG_FP = int(os.environ.get("EWG_FP", "0"))  # moe24 lab: post kernel folded into GEMM2's epilogue (mode-2 grid, own instance ewg_gemm_fp)
_EWG_FP_T = int(os.environ.get("EWG_FP_T", "1"))  # moe24: GEMM2 arrivals: 0 none (lab), 1 barrier + row release, 2 + __threadfence per thread
_EWG_POST_LD = int(os.environ.get("EWG_POST_LD", "0"))  # EWG_FP=2 post triggers its PDL dependent before its wait (decode layer)
_EWG_FP_TR = int(os.environ.get("EWG_FP_TR", "0"))  # moe24 lab: post CTA phase stamps (ewg_fp_trace)
_EWG_WF = int(os.environ.get("EWG_WF", "0"))  # winmoe-f: mode-0 8 buffers x 4 wgmmas per commit (bs256 -0.6%, bitwise)
_EWG_WF_PL = int(os.environ.get("EWG_WF_PL", "0"))  # winmoe-f: post code 201/202 (ewg_post_l3<1/2>) from _EWG_WF_PL_MIN tokens; 0 = off
_EWG_WF_PL_MIN = int(os.environ.get("EWG_WF_PL_MIN", "129"))
_EWG_FP_CPT = int(os.environ.get("EWG_FP_CPT", "8"))  # moe24 EWG_FP=2: features per post thread (4: 1024 threads, 8: 512, 0: ewg_post_fp1)
_EWG_FP_MAX = int(os.environ.get("EWG_FP_MAX", "1024"))  # moe24 EWG_FP=2: PDL post up to this many tokens
_EWG_FP_C = int(os.environ.get("EWG_FP_C", "4"))  # moe24: post CTAs per token (column chunks)
_EWG_FP_PDL = int(os.environ.get("EWG_FP_PDL", "1"))  # moe24: post launched as GEMM2's PDL dependent (0: after it, still counter-gated)
_EWG_RP = int(os.environ.get("EWG_RP", "0"))  # moe24: CUDA route kernel, GEMM1 / PRS launched as its PDL dependents
_EWG_NOROUTE = int(os.environ.get("EWG_NOROUTE", "0"))  # moe24 lab ORACLE: route kernel out of the graph (cached per input)
_EWG_NOPOST = int(os.environ.get("EWG_NOPOST", "0"))  # moe24 lab ORACLE (wrong output): no post kernel at all
_EWG_TS_W1 = int(os.environ.get("EWG_TS_W1", "0"))  # moe23 lab: split only when at least this many full waves precede the tail  # moe23 lab: grid slots the tail split fills (4 CTAs x 132 SMs)
_EWG_SU = int(os.environ.get("EWG_SU", "2"))  # moe19: consumer stage groups (1 = U dividing the ring, 2 = also odd rings >= 7 -> even)
_EWG_PE = int(os.environ.get("EWG_PE", "1"))  # moe19: producer waits on every stage's empty barrier (no first-lap test)
_EWG_EAW = int(os.environ.get("EWG_EAW", "4"))  # moex/prol: first EAW stages' weights issued right after the barrier init
_EWG_EAG = int(os.environ.get("EWG_EAG", "3"))  # 1 GEMM1, 2 GEMM2, 3 both
_EWG_W1R = int(os.environ.get("EWG_W1R", "0"))  # moe20: first ring of weight copies before the activation copies
_EWG_PRS_DET = int(os.environ.get("EWG_PRS_DET", "0"))  # moesmall: PRS split-K slices + fixed-order sum in the post (no float atomics)
_EWG_SKX = int(os.environ.get("EWG_SKX", "0"))  # moesmall: stream-K ewg_sk (ewg_launch_sk) compiled in (lab; off = default source)
_EWG_CPB = int(os.environ.get("EWG_CPB", "1"))  # moe20: column blocks per CTA, ring carried across them (1 = off)
_EWG_TB = int(os.environ.get("EWG_TB", "0"))  # moe20: warp 0 finds the tile + inits barriers, smem broadcast
_EWG_IOR = int(os.environ.get("EWG_IOR", "0"))  # moe21: PRS items chunk-fastest per expert
_EWG_ORB = int(os.environ.get("EWG_ORB", "0"))  # lab oracle (wrong output): records EWG_ORB bytes shorter per group
_EWG_PL = int(os.environ.get("EWG_PL", "0"))  # moe20: lean one-warp producer loop (U-stage groups, elect.sync bulk issue)
# (an elect.sync issue of the bulk copy was tried: the source pointer left the uniform datapath, R2UR per stage: flat)
_EWG_TRACE = bool(os.environ.get("EWG_TRACE"))  # lab only: per-CTA timeline (ewg_trace())
_EWG_MOD = None
_EWG_MODS = {}
# E4M3 block scales in the packed record (9 KB instead of 10 KB per stage) for batches of <= EWG_S8_MAX tokens: both
# record formats are prepared and one module per format is built (paired, ab2: bs8 -2.2%, bs16 -2.8%, bs32 0, bs128 +2.2%)
_EWG_S8_MAX = int(os.environ.get("EWG_S8_MAX", "0"))
_EWG_S8_ALL = 1 << 16  # EWG_S8_MAX at or above this: E4M3 records only (lane-1031, v3: bs128 -3.4..-4.8%, bs256 -1.2..-2.2% vs bf16 v2 records)


# EWG_RSN (decode lane s8): _ewg_ext(s8, rsn=(inv_H, eps)) builds a separate module whose GEMM1 (gated) epilogue scales
# each token's accumulators by rsqrt(ss[token] * inv_H + eps), ss = the token's sum of squares written by X's producer
# (X = y * w, unnormalized), so the pre-expert RMSNorm needs no launch of its own; ss pointer set by ewg_set_rsn(ptr).
# Patched into the source text only for that build: the default module's source and build are byte-identical.
_EWG_RSN_ANCHORS = (
    ("struct Args {\n", "__device__ const float* ewg_rsn_ss;\nstruct Args {\n"),
    ("""             int g, int q4) {
#pragma unroll
  for (int jn = 0; jn < NN / 8; ++jn)""", """             int g, int q4) {
  float rsn[NN / 4];  // every token's scale gathered first: independent loads in flight together, ahead of the stores
#pragma unroll
  for (int i = 0; i < NN / 4; ++i) {
    const int tk = 8 * (i >> 1) + 2 * q4 + (i & 1);
    rsn[i] = 1.f;
    if (a.gated && tk < nvalid) rsn[i] = __ldcg(ewg_rsn_ss + __ldg(a.tok + a.slot0 + tk));
  }
#pragma unroll
  for (int i = 0; i < NN / 4; ++i) rsn[i] = a.gated ? rsqrtf(rsn[i] * EWG_RSN_INVH + EWG_RSN_EPS) : 1.f;
#pragma unroll
  for (int jn = 0; jn < NN / 8; ++jn)"""),
    ("const float x0 = acc[4 * jn + u] * gsc, x1 = acc[4 * jn + 2 + u] * gsc;",
     "const float x0 = acc[4 * jn + u] * gsc * rsn[2 * jn + u], x1 = acc[4 * jn + 2 + u] * gsc * rsn[2 * jn + u];"),
)
_EWG_RSN_TAIL = """
void ewg_set_rsn(int64_t p) {
  const float* q = reinterpret_cast<const float*>(p);
  cudaMemcpyToSymbol(ewg_rsn_ss, &q, sizeof(q));
}
"""


def _ewg_src(s8, rsn=None, over=None, src=None):
    """_EWG_CUDA (or src: a text built from it, lib/expert_stream.py) with every EWG_* knob substituted, exactly as
    _ewg_ext builds its module. over (lab, expert_stream): {knob: value} overriding a knob's value."""
    ms = 1 if (_EWG_MS or (s8 and _EWG_MS_S8)) else 0
    v3 = _EWG_V3 if s8 else _EWG_V3_BF
    sr = _EWG_SR if (s8 and not _EWG_S8) else 0  # the rotated scale words live only in the WSg8 records
    src = _EWG_CUDA if src is None else src
    if (over or {}).get("EWG_DRY") in (6, 7):  # lab combos (decx s20), patched only into such builds: 6 = DRY 5 + DRY 3
        # (no copies, no decode), 7 = DRY 5 + DRY 4 (no copies, no wgmma)
        for a, b, n in (("EWG_DRY == 5", "EWG_DRY >= 5", 2), ("EWG_DRY != 5", "EWG_DRY < 5", 4),
                        ("(EWG_DRY == 3)", "(EWG_DRY == 3 || EWG_DRY == 6)", 1), ("(EWG_DRY == 4)", "(EWG_DRY == 4 || EWG_DRY == 7)", 1)):
            assert src.count(a) == n, f"expert_wgs EWG_DRY {over['EWG_DRY']} anchor moved: {a!r}"
            src = src.replace(a, b)
    ms16 = (over or {}).get("EWG_MS16", _EWG_MS16)
    if ms16:  # EWG_MS16: ewg's N = 16 tiles as two mma.sync n8 per decoded fragment (MS16, as PRS N = 16 items); 2 = V 1 only
        a = "  consumer<NN, NB, V>(acc, opaque(sbase), full0, empty0, lane, g, a.NK,"
        assert src.count(a) == 1, "expert_wgs EWG_MS16 anchor moved"
        src = src.replace(a, "  consumer<NN, NB, V, " + ("(NN == 16)" if ms16 == 1 else "(NN == 16 && V == 1)")
                          + ">(acc, opaque(sbase), full0, empty0, lane, g, a.NK,")
    if (over or {}).get("EWG_N16"):  # lab (decx s20 cons): V = 2 (mode 2) builds compile only N = 8 / 16 tiles, so 5 CTAs/SM
        # fit the launch bound (no N 32-64 wgmma). VALID ONLY for calls of <= 16 tokens (the caller picks by T)
        for a, b in (("  else if (Cfg<V>::WIDE && nvalid > 48) EWG_RUN", "  else if (V != 2 && Cfg<V>::WIDE && nvalid > 48) EWG_RUN"),
                     ("  else if (Cfg<V>::WIDE && nvalid > 32) EWG_RUN", "  else if (V != 2 && Cfg<V>::WIDE && nvalid > 32) EWG_RUN"),
                     ("  else if (nvalid > 16) EWG_RUN(32);", "  else if (V != 2 && nvalid > 16) EWG_RUN(32);")):
            assert src.count(a) == 1, f"expert_wgs EWG_N16 anchor moved: {a!r}"
            src = src.replace(a, b)
    if (over or {}).get("EWG_NBQ"):  # lab (decx s20 cons): mode-2 calls with nbuf 4 run ewg_gemm<EWG_NBQ, 2> (e.g. 8 A slots,
        # 4 commit groups in flight); patched only into such builds
        for a in ("go(ewg_gemm_pw0<4, 2>)", "go(ewg_gemm<4, 2>)"):
            assert src.count(a) == 1, f"expert_wgs EWG_NBQ anchor moved: {a!r}"
            src = src.replace(a, a.replace("<4, 2>", f"<{int(over['EWG_NBQ'])}, 2>"))
    if rsn is not None:
        for a, b in _EWG_RSN_ANCHORS:
            assert src.count(a) == 1, f"expert_wgs EWG_RSN anchor moved: {a[:60]!r}"
            src = src.replace(a, b)
        src = (f"#define EWG_RSN_INVH {float(rsn[0])!r}f\n#define EWG_RSN_EPS {float(rsn[1])!r}f\n" + src
               + _EWG_RSN_TAIL)
    for n in ((64, 56, 48, 40, 32, 24, 16, 8) if _EWG_WA else (64, 48, 32, 16, 8)):
        src = src.replace(f"WGMMA{n}", _ews_wgmma_asm(n))
    for k, v in (("EWG_PIPE_W", _EWG_PIPE_W), ("EWG_CTAS_W", _EWG_CTAS_W), ("EWG_PREG_W", _EWG_PREG_W),
                 ("EWG_CREG_W", _EWG_CREG_W), ("EWG_PIPE_S", _EWG_PIPE_S), ("EWG_CTAS_S", _EWG_CTAS_S), ("EWG_PREG_S", _EWG_PREG_S),
                 ("EWG_CREG_S", _EWG_CREG_S), ("EWG_PIPE", _EWG_PIPE), ("EWG_CTAS", _EWG_CTAS),
                 ("EWG_PREG", _EWG_PREG), ("EWG_CREG", _EWG_CREG), ("EWG_S_N8", _EWG_S_N8), ("EWG_N8", _EWG_N8), ("EWG_S8", s8), ("EWG_SD", _EWG_SD), ("EWG_EVF", _EWG_EVF), ("EWG_PFJ", _EWG_PFJ), ("EWG_PDLPF", _EWG_PDLPF), ("EWG_COOP", _EWG_COOP), ("EWG_PACK", _EWG_PACK), ("EWG_RPROBE", _EWG_RPROBE), ("EWG_TMA", _EWG_TMA),
                 ("EWG_TRIG", _EWG_TRIG), ("EWG_PRS_CL", _EWG_PRS_CL), ("EWG_PRS_SKT", _EWG_PRS_SKT), ("EWG_PRS_BT9", _EWG_PRS_BT9 or _EWG_PRS_BT), ("EWG_PRS_BT", _EWG_PRS_BT), ("EWG_PRS_N", _EWG_PRS_N), ("EWG_PRS_DM", _EWG_PRS_DM), ("EWG_PRS_F1", _EWG_PRS_F1), ("EWG_PRS_SK9", _EWG_PRS_SK9), ("EWG_PRS_SK", _EWG_PRS_SK), ("EWG_PRS_WF", _EWG_PRS_WF), ("EWG_PRS", _EWG_PRS), ("EWG_L2N", _EWG_L2N), ("EWG_SPIN", _EWG_SPIN), ("EWG_HW", _EWG_HW), ("EWG_PAIR", _EWG_PAIR), ("EWG_REV", _EWG_REV), ("EWG_TIE", _EWG_TIE), ("EWG_SC2", _EWG_SC2), ("EWG_MS", ms), ("EWG_PF", _EWG_PF), ("EWG_V3", v3), ("EWG_V5", _EWG_V5 if s8 else 0), ("EWG_PW", _EWG_PW), ("EWG_RELF", _EWG_RELF), ("EWG_WA", _EWG_WA), ("EWG_WF", _EWG_WF), ("EWG_LX4", _EWG_LX4), ("EWG_PDLPRE", _EWG_PDLPRE), ("EWG_SSQ", _EWG_SSQ), ("EWG_HP", _EWG_HP), ("EWG_LB", _EWG_LB), ("EWG_SR", sr), ("EWG_PE", _EWG_PE), ("EWG_PL", _EWG_PL), ("EWG_TB", _EWG_TB), ("EWG_CPB", _EWG_CPB), ("EWG_SKX", _EWG_SKX), ("EWGPDET", _EWG_PRS_DET), ("EWG_W1R", _EWG_W1R), ("EWG_ORB", _EWG_ORB), ("EWG_IOR", _EWG_IOR), ("EWG_SU", _EWG_SU), ("EWG_TS_SL", _EWG_TS_SL), ("EWG_TS_W1", _EWG_TS_W1), ("EWG_TS", _EWG_TS), ("EWG_FP_TR", _EWG_FP_TR), ("EWG_RP", _EWG_RP), ("EWG_FP_T", _EWG_FP_T), ("EWG_FP", _EWG_FP), ("EWG_EAW", _EWG_EAW), ("EWG_EAG", _EWG_EAG), ("EWGPWSPLIT", int(_EWG_PW_MIN_T > 0)), ("EWGPOSTLD", _EWG_POST_LD)):
        src = src.replace(k, str(over.get(k, v) if over else v))
    for n, c in zip((16, 32, 48, 64), _EWG_NC):
        src = src.replace(f"EWG_NC{n}", str(c))
    o = over or {}
    src = (src.replace("EWG_DRY", str(o.get("EWG_DRY", _EWG_DRY))).replace("EWG_G", str(o.get("EWG_G", _EWG_G)))
           .replace("EWG_UNR", str(o.get("EWG_UNR", _EWG_UNR))))
    return src


def _ewg_short(name):
    """Extension names over ~200 chars fail to import ("module does not define PyInit"): long lab-knob names keep a
    readable head plus a hash of the whole name (names up to 180 chars, i.e. every shipped build, are unchanged)."""
    if len(name) <= 180:
        return name
    import hashlib
    return name[:100] + "_h" + hashlib.sha1(name.encode()).hexdigest()[:16]


def _ewg_ext(s8=None, rsn=None):
    global _EWG_MOD
    s8 = _EWG_S8 if s8 is None else s8
    ms = 1 if (_EWG_MS or (s8 and _EWG_MS_S8)) else 0
    v3 = _EWG_V3 if s8 else _EWG_V3_BF
    sr = _EWG_SR if (s8 and not _EWG_S8) else 0  # the rotated scale words live only in the WSg8 records
    key = s8 if rsn is None else (s8, "rsn", rsn)
    if key not in _EWG_MODS:
        src = _ewg_src(s8, rsn)
        mod = load_inline(
            _ewg_short(
            ({1: "v5_", 2: "v5b_"}.get(_EWG_V5, "") if s8 else "") + ("ewgw_" if _EWG_WA or _EWG_WF else "okc_expert_wgs_v3_") + f"p{_EWG_PIPE}_c{_EWG_CTAS}_r{_EWG_PREG}_{_EWG_CREG}_s{_EWG_PIPE_S}_{_EWG_CTAS_S}_"
            f"{_EWG_PREG_S}_{_EWG_CREG_S}_n8{_EWG_N8}{_EWG_S_N8}_s8{s8}{_EWG_SD}_ev{_EWG_EVF}_pf{_EWG_PF}{_EWG_PFJ}{_EWG_PDLPF}_co{_EWG_COOP}{_EWG_PACK}{_EWG_RPROBE}{_EWG_TMA}_w{_EWG_PIPE_W}_{_EWG_CTAS_W}_{_EWG_PREG_W}_{_EWG_CREG_W}_nc{''.join(map(str, _EWG_NC))}_g{_EWG_G}u{_EWG_UNR}" + (f"_tg{_EWG_TRIG}" if _EWG_TRIG else "") + (f"_bt{_EWG_PRS_BT}" if _EWG_PRS_BT != 64 else "") + (f"_bt9{_EWG_PRS_BT9}" if _EWG_PRS_BT9 and _EWG_PRS_BT9 != _EWG_PRS_BT else "") + (f"_pn{_EWG_PRS_N}" if _EWG_PRS_N != 8 else "") + (f"_sk9{_EWG_PRS_SK9}" if _EWG_PRS_SK9 != _EWG_PRS_SK else "") + (f"_prs{_EWG_PRS}c{_EWG_PRS_CL}k{_EWG_PRS_SK}t{_EWG_PRS_SKT}d{_EWG_PRS_DM}f{_EWG_PRS_F1}w{_EWG_PRS_WF}" if _EWG_PRS else "") + (f"_l2n{_EWG_L2N}" if _EWG_L2N else "") + (f"_sp{_EWG_SPIN}" if _EWG_SPIN else "") + (f"_hw{_EWG_HW}" if _EWG_HW else "") + (f"_pr{_EWG_PAIR}" if _EWG_PAIR else "") + (f"_rv{_EWG_REV}" if _EWG_REV else "") + (f"_ti{_EWG_TIE}" if _EWG_TIE else "") + (f"_sc{_EWG_SC2}" if _EWG_SC2 else "") + (f"_ms{ms}" if ms else "") + (f"_v3{_EWG_V3}" if v3 else "") + (f"_dry{_EWG_DRY}" if _EWG_DRY else "") + (f"_pw{_EWG_PW}" if _EWG_PW else "") + (f"_pwm{_EWG_PW_MIN_T}" if _EWG_PW_MIN_T else "") + (f"_relf{_EWG_RELF}" if _EWG_RELF else "") + (f"_lx{_EWG_LX4}" if _EWG_LX4 else "") + (f"_pp{_EWG_PDLPRE}" if _EWG_PDLPRE else "") + (f"_ssq{_EWG_SSQ}" if _EWG_SSQ else "") + (f"_ts{_EWG_TS}_{_EWG_TS_SL}_{_EWG_TS_W1}" if _EWG_TS else "") + (f"_fp{_EWG_FP}t{_EWG_FP_T}" if _EWG_FP else "") + ("_pld" if _EWG_POST_LD else "") + ("_fptr" if _EWG_FP_TR else "") + (f"_rp{_EWG_RP}" if _EWG_RP else "")
            + (f"_hp{_EWG_HP}" if _EWG_HP else "") + (f"_lb{_EWG_LB}" if _EWG_LB else "") + (f"_sr{sr}" if sr else "") + (f"_pe{_EWG_PE}" if _EWG_PE else "") + (f"_su{_EWG_SU}" if _EWG_SU else "") + (f"_pl{_EWG_PL}" if _EWG_PL else "") + (f"_tb{_EWG_TB}" if _EWG_TB else "") + (f"_cpb{_EWG_CPB}" if _EWG_CPB > 1 else "") + (f"_w1r{_EWG_W1R}" if _EWG_W1R else "") + (f"_orb{_EWG_ORB}" if _EWG_ORB else "") + (f"_io{_EWG_IOR}" if _EWG_IOR else "")
            + (f"_eaw{_EWG_EAW}g{_EWG_EAG}b" if _EWG_EAW else "") + ("_tr" if _EWG_TRACE else "") + (f"_ms16{_EWG_MS16}" if _EWG_MS16 else "") + ("_wa1" if _EWG_WA else "") + ("_wf1" if _EWG_WF else "") + ("_skx%d" % _EWG_SKX if _EWG_SKX else "") + ("_pdet" if _EWG_PRS_DET else "") + "_mxprs3" + ("" if rsn is None else f"_rsn{hash(rsn) & 0xffffff:x}")),
            cpp_sources="void ewg_launch(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, "
            "torch::Tensor Sc, torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, bool gated, "
            "int64_t nbuf, int64_t tiles, torch::Tensor ctl, int64_t need, int64_t mode, int64_t pdlw, torch::Tensor wmap);\nstd::vector<int64_t> ewg_attrs();\n"
            "void ewg_launch_pw(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc, torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, bool gated, "
            "int64_t nbuf, int64_t tiles, torch::Tensor ctl, int64_t need, int64_t mode, int64_t pdlw, torch::Tensor wmap, int64_t pw0);\n"
            "void ewg_launch_ss(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc, torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, bool gated, "
            "int64_t nbuf, int64_t tiles, torch::Tensor ctl, int64_t need, int64_t mode, int64_t pdlw, torch::Tensor wmap, int64_t pw0, torch::Tensor ssq, torch::Tensor nw);\n"
            "void ewg_launch_fp(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc, torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, "
            "int64_t nbuf, int64_t tiles, int64_t pdlw, torch::Tensor wmap, torch::Tensor ssq, torch::Tensor nw, torch::Tensor pos, torch::Tensor wts, torch::Tensor fout, double eps, int64_t pchunks, int64_t ppdl);\n"
            "torch::Tensor ewg_fp_trace();\nvoid ewg_route(torch::Tensor ids, torch::Tensor tok, torch::Tensor cnt, torch::Tensor pos);\n"
            "void ewg_post_gdc(torch::Tensor y, torch::Tensor nw, torch::Tensor pos, torch::Tensor wts, torch::Tensor fout, double eps, int64_t cpt);\n"
            "void ewg_post_gdm(torch::Tensor y, torch::Tensor y32, torch::Tensor cnt, int64_t spl, torch::Tensor nw, torch::Tensor pos, torch::Tensor wts, torch::Tensor fout, double eps);\n"
            "void ewg_prs_launch(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor Sc, "
            "torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, int64_t nbuf, int64_t grid, torch::Tensor tk, "
            "torch::Tensor Wc2, torch::Tensor gs2, torch::Tensor out2, torch::Tensor done, torch::Tensor y32, int64_t spl, int64_t etk);\ntorch::Tensor ewg_trace();\ntorch::Tensor ewg_items();\ntorch::Tensor ewg_stages();\n"
            "torch::Tensor ewg_make_map(torch::Tensor buf, int64_t box_rows, int64_t promo);\n"
            "void ewg_launch_sk(torch::Tensor X, torch::Tensor tok, torch::Tensor cnt, torch::Tensor Wc, torch::Tensor gs, torch::Tensor out, int64_t CAP, int64_t N, int64_t R, bool gated, int64_t pdlw, int64_t grid);\ntorch::Tensor ewg_sk_trace();"
            + ("" if rsn is None else "\nvoid ewg_set_rsn(int64_t p);"),
            cuda_sources=src, functions=["ewg_launch", "ewg_launch_pw", "ewg_launch_ss", "ewg_launch_fp", "ewg_post_gdc", "ewg_post_gdm", "ewg_fp_trace", "ewg_route", "ewg_attrs", "ewg_trace", "ewg_items", "ewg_stages", "ewg_make_map", "ewg_prs_launch", "ewg_launch_sk", "ewg_sk_trace"]
            + ([] if rsn is None else ["ewg_set_rsn"]),
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"]
            + (["-DEWG_TRACE"] if _EWG_TRACE else []),
            extra_ldflags=["-lcuda"], verbose=bool(os.environ.get("EWG_VERBOSE")))
        print("expert_wgs regs/local bytes:", mod.ewg_attrs(), flush=True)
        _EWG_MODS[key] = mod
        if s8 == _EWG_S8 and rsn is None:
            _EWG_MOD = mod
    return _EWG_MODS[key]


def _ewg_group(a, k_chunks_per_row):
    """[E, R/16, K/64, *tail] (one 16-row tile x 64-k chunk per entry) -> [E, R/64, K/128, 4 tiles, 2 halves, *tail]:
    a 64-row group's 128-k stage is one contiguous block (lossless reorder)."""
    E, RT, KC = a.shape[:3]
    tail = a.shape[3:]
    v = a.view(E, RT // 4, 4, KC // 2, 2, *tail)
    return v.permute(0, 1, 3, 2, 4, *range(5, 5 + len(tail))).contiguous()


def _ewg_perm(R, gated, device):
    """Row order of the packed copy. Gated (w13, R = 2I): in each 16-row tile, row r < 8 is the gate row and r + 8 the
    up row of feature 32 G + 8 v + r (G = 64-row group, v = tile in it), so one thread holds both halves of SwiGLU.
    W2 (R = H): rows r and r + 8 are output features 64 G + 16 v + 2 r and + 1 (bf16x2 stores)."""
    P = torch.arange(R, device=device)
    G, v, r = P // 64, (P % 64) // 16, P % 16
    if gated:
        f = 32 * G + 8 * v + r % 8
        return torch.where(r < 8, f, R // 2 + f)
    return 64 * G + 16 * v + 2 * (r % 8) + r // 8


def expert_wgs_prepare(et_state, w13, w13_sf, w2, w2_sf):
    """Adds per-(expert, 64-row group, 128-k stage) contiguous copies of the v2 weights and bf16 block scales, rows
    permuted (_ewg_perm; lossless), to an expert_tiny_prepare state (in place) and builds the kernel.
    _EWG_S8_MAX >= _EWG_S8_ALL: every token count reads the E4M3 records (WSg8*), so the bf16-scale weight records
    (Wg* / WSg*) are not built: one copy of the weights for expert_wgs."""
    s8_all = bool(_EWG_S8_MAX >= _EWG_S8_ALL and _EWG_PACK and not (_EWG_S8 or _EWG_SD or _EWG_SC2))
    for n, w, sf, gated in (("13", w13, w13_sf, True), ("2", w2, w2_sf, False)):
        perm = _ewg_perm(w.shape[1], gated, w.device)
        E_, RG, NK = w.shape[0], w.shape[1] // 64, w.shape[2] * 2 // 128
        if not s8_all:
            et_state["Wg" + n] = _ewg_group(_et_pack_weights(w[:, perm].contiguous(), _EWG_V3_POS if _EWG_V3_BF else _ET_V2_POS), None)
        if _EWG_S8 or _EWG_SD:  # [.., 4 tiles, 2 halves, 16 rows (rhi, g), 4] -> [.., 4 tiles, g, half, rhi, 4]
            sg = _ewg_group(_et_pack_scales(sf[:, perm].contiguous()), None)
            sg = sg.view(*sg.shape[:4], 2, 2, 8, 4).permute(0, 1, 2, 3, 6, 4, 5, 7).contiguous()
        else:
            sg = _ewg_group(_ews_scales(sf[:, perm].contiguous()), None)
        et_state["Sg" + n] = sg
        if (_EWG_PACK or _EWG_PACK_PREP) and not s8_all:  # [E, RG/2, NK, 2 groups, 4 KB W | 1 KB S] (one bulk copy per stage)
            Wg, E_ = et_state["Wg" + n], w.shape[0]
            RG, NK = w.shape[1] // 64, w.shape[2] * 2 // 128
            wv = Wg.contiguous().reshape(-1).view(torch.uint8).reshape(E_, RG // 2, 2, NK, 4096)
            sv = sg.contiguous().reshape(-1).view(torch.uint8).reshape(E_, RG // 2, 2, NK, 512 if _EWG_S8 else 1024)
            if _EWG_SC2:  # [4 tiles, 2 halves, 16 rows, 8 B]: rows ordered g, g + 8 (thread-contiguous pairs)
                p16 = torch.tensor([r // 2 + 8 * (r % 2) for r in range(16)], device=sv.device)
                sv = sv.reshape(E_, RG // 2, 2, NK, 4, 2, 16, 8)[:, :, :, :, :, :, p16].reshape(E_, RG // 2, 2, NK, 1024)
            et_state["WSg" + n] = torch.cat((wv, sv), -1).permute(0, 1, 3, 2, 4).contiguous()
            if _EWG_PACK and not _EWG_PACK_PREP:  # the kernel reads only the packed copy (Sg stays: small, kept for EWG_SD)
                et_state["Wg" + n] = et_state["WSg" + n]
        if _EWG_S8_MAX and _EWG_PACK and not (_EWG_S8 or _EWG_SD or _EWG_SC2):  # second record format: E4M3 scales
            s8g = _ewg_group(_et_pack_scales(sf[:, perm].contiguous()), None)
            s8g = s8g.view(*s8g.shape[:4], 2, 2, 8, 4).permute(0, 1, 2, 3, 6, 4, 5, 7).contiguous()
            wv = _ewg_group(_et_pack_weights(w[:, perm].contiguous(), _V5B_POS if _EWG_V5 == 2 else _V5_POS if _EWG_V5 else _EWG_V3_POS if _EWG_V3 else _ET_V2_POS), None).reshape(-1).view(torch.uint8)
            wv = wv.reshape(E_, RG // 2, 2, NK, 4096)
            sv = s8g.reshape(-1).view(torch.uint8).reshape(E_, RG // 2, 2, NK, 512)
            if _EWG_SR:  # EWG_SR: each 4-scale word [s0 s1 s2 s3] -> rotl([s0 s2 s1 s3], 4) (lossless bit permutation)
                q = sv.reshape(-1, 4)[:, [0, 2, 1, 3]].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
                q = ((q << 4) | (q >> 28)) & 0xFFFFFFFF
                sv = torch.where(q >= 2 ** 31, q - 2 ** 32, q).to(torch.int32).view(torch.uint8).reshape(sv.shape)
            et_state["WSg8" + n] = torch.cat((wv, sv), -1).permute(0, 1, 3, 2, 4).contiguous()
    # PDL GEMM1 -> GEMM2 per-tile counters [done | GEMM2 arrivals], zero between calls (GEMM2 resets them)
    et_state["ewg_v5"] = _EWG_V5 if "WSg813" in et_state else 0  # v5 bit layout in WSg8: readers other than expert_wgs must refuse it
    et_state["ewg_sr"] = _EWG_SR  # EWG_SR records: readers of WSg8 scales other than expert_wgs must refuse them
    assert not (_EWG_SR and (_EWG_S8 or _EWG_SD)), "EWG_SR: WSg8 records only"
    et_state["ewg_ctl"] = torch.zeros(2 * 65536, dtype=torch.int32, device=w13.device)
    if _EWG_WA:  # mode-0 G1 -> G2 tile counters (512 KB)
        et_state["ewg_ctl_pdl"] = torch.zeros(2 * 65536, dtype=torch.int32, device=w13.device)
    et_state["ewg_tk"] = torch.zeros(2, dtype=torch.int32, device=w13.device)  # EWG_PRS 2: [item ticket, CTAs done]
    if _EWG_PRS == 3 and max(_EWG_PRS_SK, _EWG_PRS_SK9) > 1:  # split GEMM2 partial sums, rows e * M + slot for M <= 8; zero between calls
        et_state["ewg_y32"] = torch.empty((w13.shape[0] * max(8, _EWG_PRS_MAX), w2.shape[1]), dtype=torch.float32, device=w13.device)
    if not ("WSg813" in et_state and _EWG_S8_MAX >= 65536):  # found: the s8=0 module is dead when every M reads WSg8
        _ewg_ext()
    if "WSg813" in et_state:
        _ewg_ext(1)
    return et_state


def expert_wgs(x, local_ids, weights, st, eps=1e-8, nbuf=None):
    """Same contract as lib/expert_grouped.py expert_grouped: x bf16 [T, H]; local_ids int32 [T, 8] (local expert
    index; -1 or >= E if not here); weights fp32 [T, 8]. Returns bf16 [T, H]."""
    M, H = x.shape
    I, E = st["I"], st["E"]
    s8 = 1 if (M <= _EWG_S8_MAX and "WSg813" in st) else _EWG_S8
    m = _ewg_ext(s8)
    nb = nbuf or _EWG_NB
    assert E <= 32, "expert_wgs: the tile lookup is one warp wide"
    if _EWG_NOROUTE:  # lab ORACLE: routes computed at warm-up and reused (the route kernel leaves the graph)
        k = ("noroute", local_ids.data_ptr(), M)
        if k not in st: st[k] = _et_routes(local_ids, M, E)
        tok, cnt, pos = st[k]
    elif _EWG_RP:
        tok = torch.empty((E, M), dtype=torch.int32, device=x.device)
        cnt = torch.empty((E,), dtype=torch.int32, device=x.device)
        pos = torch.empty((M * 8,), dtype=torch.int32, device=x.device)
        m.ewg_route(local_ids, tok, cnt, pos)
    else:
        tok, cnt, pos = _et_routes(local_ids, M, E)
    tiles = (M * 8 + 63) // 64 + E  # worst case over routings: sum_e ceil(n_e / 64) <= routes / 64 + E
    if _EWG_TCAP: tiles = min(tiles, _EWG_TCAP)  # lab bound ONLY (wrong when a routing has more tiles): price of the empty CTAs
    inter = torch.empty((E * M, I), dtype=torch.bfloat16, device=x.device)
    assert not (_EWG_PF and (_EWG_SD or _EWG_S8 or _EWG_DRY)), "EWG_PF: bf16-scale path only"
    assert not (_EWG_S_N8 and _EWG_SMALL > 8)
    mode = 2 if _EWG_W1_MIN <= M <= _EWG_W1 else 1 if M <= _EWG_SMALL else 0
    mode2 = 2 if _EWG_W1_MIN <= M <= max(_EWG_W1, _EWG_W1_2) else mode
    if _EWG_WA:
        pdl = bool(_EWG_PDL) and mode == 0 and mode2 == 0 and _EWG_PDL_MIN <= M <= _EWG_PDL_MAX
        ctl = st["ewg_ctl_pdl"] if pdl else _EWG_NOCTL
    else:
        pdl = bool(_EWG_PDL)
        ctl = st["ewg_ctl"] if pdl else _EWG_NOCTL
    assert not (pdl and mode != mode2), "EWG_PDL: both GEMMs in one CTA geometry"
    assert tiles <= 65536
    y = torch.empty((E * M, H), dtype=torch.bfloat16, device=x.device)
    need = I // (32 if mode == 2 else 64)  # GEMM1 column blocks per tile (EWG_PDL per-tile readiness)
    assert not (_EWG_PACK and (_EWG_SD or _EWG_COOP)), "EWG_PACK: no EWG_SD / EWG_COOP"
    assert _EWG_CPB == 1 or (_EWG_PACK and not (_EWG_PDL or _EWG_SSQ or _EWG_COOP or _EWG_RPROBE or _EWG_TRACE)), "EWG_CPB: run2 only"
    assert not (_EWG_SC2 and _EWG_S8)
    if s8 and not _EWG_S8:
        W13, W2 = st["WSg813"], st["WSg82"]
    else:
        W13, W2 = (st["WSg13"], st["WSg2"]) if _EWG_PACK else (st["Wg13"], st["Wg2"])
    assert not _EWG_TMA or _EWG_PACK
    assert not _EWG_TS or (_EWG_PACK and _EWG_CPB == 1 and not (_EWG_PDL or _EWG_SSQ or _EWG_TB or _EWG_REV or _EWG_COOP or _EWG_TRACE or _EWG_SD)), "EWG_TS: plain packed grid only"
    if _EWG_TMA:
        rows = 5 if mode == 2 else 10
        k1, k2 = f"map13_{rows}_{_EWG_TMA}", f"map2_{rows}_{_EWG_TMA}"
        if k1 not in st:
            st[k1] = m.ewg_make_map(W13, rows, _EWG_TMA)
            st[k2] = m.ewg_make_map(W2, rows, _EWG_TMA)
        map1, map2 = st[k1], st[k2]
    else:
        map1 = map2 = _EWG_NOMAP
    prs = _EWG_PRS and M <= _EWG_PRS_MAX and not pdl  # PRS_MAX > 8 needs EWG_PRS_BT <= 8 (N = 8 chunks)
    bt9 = _EWG_PRS_BT9 or _EWG_PRS_BT
    assert not prs or (M <= _EWG_PRS_N or (_EWG_PRS_BT if M <= 8 else bt9) <= _EWG_PRS_N
                       or (M > 8 and bt9 == 16 and _EWG_PRS_N == 8 and _EWG_PRS_SK9 == 1)), "EWG_PRS: EWG_PRS_BT must be <= EWG_PRS_N above that many tokens"
    if prs and _EWG_PRS == 3 and (_EWG_PRS_SK if M <= 8 else _EWG_PRS_SK9) > 1:
        assert not _EWG_PRS_DET or (_EWG_PRS_SK == _EWG_PRS_SK9 and 0 <= (_PRS_SPL8 if M <= 8 else _PRS_SPL9) <= 128
                                    and _EWG_PRS_SK9 * 128 <= st["ewg_y32"].shape[0]), "EWG_PRS_DET: slices must fit ewg_y32"
        # moex/prs MIX: with spl >= 0 only the last spl GEMM2 items go fp32 into y32 and the rest stay bf16 in y; only the
        # CUDA post (ewg_post_gdm) reads both. The Triton y32 posts would read unwritten rows (NaN at bs16 with EWG_FP=0).
        assert not _EWG_PRS_SKT, "EWG_PRS_SKT is retired: set _PRS_SPL8 / _PRS_SPL9"
        assert (_PRS_SPL8 if M <= 8 else _PRS_SPL9) < 0 or (_EWG_FP == 2 and H == 4096 and M <= _EWG_FP_MAX), \
            "PRS split rows (_PRS_SPL8/_PRS_SPL9 >= 0) need the CUDA MIX post: EWG_FP=2, H 4096, M <= EWG_FP_MAX"
    if prs:  # lab: persistent GEMM1 (all tiles N = 8); EWG_PRS 3: GEMM2 inside it too
        assert _EWG_PACK and not (_EWG_TMA or _EWG_SD)
        nsm = torch.cuda.get_device_properties(x.device).multi_processor_count
        m.ewg_prs_launch(x, tok, cnt, W13, st["Sg13"], st["gs13"], inter, M, I, 2 * I, nb,
                         min(tiles * (I // 64), _EWG_PRS_GRID or _EWG_CTAS * nsm), st["ewg_tk"], W2, st["gs2"], y,
                         st["ewg_ctl"], st.get("ewg_y32", _EWG_NOY32), _PRS_SPL8 if M <= 8 else _PRS_SPL9, _PRS_ETK)
    else:
        m.ewg_launch_pw(x, tok, cnt, W13, st["Sg13"], st["gs13"], inter, M, I, 2 * I, True, nb, tiles, ctl, need, mode, _EWG_PDL2 if not pdl else 0, map1, int(M < _EWG_PW_MIN_T))
    ssq = None
    assert _EWG_FP_T or not _EWG_FP_PDL, "EWG_FP_T=0 needs EWG_FP_PDL=0"
    if _EWG_FP == 1 and not prs and mode2 == 2 and not pdl and not M < _EWG_PW_MIN_T:
        # moe24 EWG_FP: GEMM2 with the post folded into its epilogue (no post kernel)
        out = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
        ssq = torch.empty((E * M, H // 16), dtype=torch.float32, device=x.device)
        m.ewg_launch_fp(inter, tok, cnt, W2, st["Sg2"], st["gs2"], y, M, H, H, nb, tiles, _EWG_PDL2, map2, ssq,
                        st["norm_w32"], pos, weights, out, eps, _EWG_FP_C, _EWG_FP_PDL)
        return out
    if not (prs and _EWG_PRS == 3):
        if _EWG_SSQ and not prs and M <= _EWG_SSQ_MAX:  # moe18: GEMM2 also writes per-16-feature sums of squares for the column-split post
            ssq = torch.empty((E * M, H // 16), dtype=torch.float32, device=x.device)
            m.ewg_launch_ss(inter, tok, cnt, W2, st["Sg2"], st["gs2"], y, M, H, H, False, nb, tiles, ctl, need, mode2, _EWG_PDL2 if not pdl else 0, map2, int(M < _EWG_PW_MIN_T), ssq, st["norm_w32"])
        else:
            m.ewg_launch_pw(inter, tok, cnt, W2, st["Sg2"], st["gs2"], y, M, H, H, False, nb, tiles, ctl, need, mode2, _EWG_PDL2 if not pdl else 0, map2, int(M < _EWG_PW_MIN_T))
    out = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
    if _EWG_NOPOST:
        return out
    if _EWG_FP == 2 and H == 4096 and M <= _EWG_FP_MAX:  # moe24: CUDA post as the expert kernel's PDL dependent
        f32 = prs and _EWG_PRS == 3 and (_EWG_PRS_SK if M <= 8 else _EWG_PRS_SK9) > 1
        if f32:  # moex/prs MIX
            m.ewg_post_gdm(y, st["ewg_y32"], cnt, _PRS_SPL8 if M <= 8 else _PRS_SPL9, st["norm_w32"], pos, weights, out, eps)
        else:
            m.ewg_post_gdc(y, st["norm_w32"], pos, weights, out, eps, _EWG_WF_PL if _EWG_WF_PL and M >= _EWG_WF_PL_MIN and _EWG_FP_CPT == 8 else _EWG_FP_CPT)
        return out
    if prs and _EWG_PRS == 3 and (_EWG_PRS_SK if M <= 8 else _EWG_PRS_SK9) > 1:
        if _EWG_PRS_P32:
            _ewg_post32m[(M,)](st["ewg_y32"], pos, weights, st["norm_w32"], out, H=H, EPS=eps, num_warps=_EWG_PRS_P32)
        else:
            _ewg_post32[(M,)](st["ewg_y32"], pos, weights, st["norm_w32"], out, H=H, EPS=eps, num_warps=8)
        return out
    if ssq is not None:
        C = _EWG_SSQ
        _ewg_post_ss[(M, C)](y, pos, weights, st["norm_w32"], ssq, out, H=H, CH=H // C, EPS=eps, num_warps=4 if H // C <= 1024 else 8)
    elif _EWG_POST and _EWG_POST_MIN <= M <= _EWG_POST_MAX:
        _ewg_post[(M,)](y, pos, weights, st["norm_w32"], out, H=H, EPS=eps, num_warps=_EWG_POST)
    else:
        _et_post[(M,)](y, pos, weights, st["norm_w32"], out, H=H, EPS=eps, num_warps=8)
    return out


_EWG_NOY32 = torch.empty(0, dtype=torch.float32)


@triton.jit
def _ewg_post32(y_ptr, pos_ptr, wts_ptr, nw_ptr, out_ptr, H: tl.constexpr, EPS):
    """_et_post on fp32 GEMM2 partial sums (EWG_PRS_SK): y = bf16(sum) first, then the same math. (GEMM1 items zero
    y32 before GEMM2 adds into it; zeroing here raced with the load.)"""
    t = tl.program_id(0)
    cols = tl.arange(0, H)
    nw = tl.load(nw_ptr + cols)
    acc = tl.zeros((H,), dtype=tl.float32)
    for s in range(8):
        p = tl.load(pos_ptr + t * 8 + s)
        if p >= 0:
            y = tl.load(y_ptr + p.to(tl.int64) * H + cols).to(tl.bfloat16).to(tl.float32) * nw
            y = y.to(tl.bfloat16).to(tl.float32)
            r = tl.rsqrt(tl.sum(y * y, 0) / H + EPS)
            acc += tl.load(wts_ptr + t * 8 + s) * y * r
    tl.store(out_ptr + t * H + cols, acc.to(tl.bfloat16))


@triton.jit
def _ewg_post32m(y_ptr, pos_ptr, wts_ptr, nw_ptr, out_ptr, H: tl.constexpr, EPS):
    """_ewg_post32 with the 8 route rows loaded together (masked), as _ewg_post."""
    t = tl.program_id(0)
    cols = tl.arange(0, H)
    nw = tl.load(nw_ptr + cols)
    s = tl.arange(0, 8)
    p = tl.load(pos_ptr + t * 8 + s)
    ok = p >= 0
    w = tl.load(wts_ptr + t * 8 + s)
    y = tl.load(y_ptr + tl.where(ok, p, 0).to(tl.int64)[:, None] * H + cols[None, :], mask=ok[:, None], other=0.0)
    y = (y.to(tl.bfloat16).to(tl.float32) * nw[None, :]).to(tl.bfloat16).to(tl.float32)
    r = tl.rsqrt(tl.sum(y * y, 1) / H + EPS)
    acc = tl.sum(y * tl.where(ok, w * r, 0.0)[:, None], 0)
    tl.store(out_ptr + t * H + cols, acc.to(tl.bfloat16))


@triton.jit
def _ewg_post(y_ptr, pos_ptr, wts_ptr, nw_ptr, out_ptr, H: tl.constexpr, EPS):
    """Same math as expert_tiny's _et_post (out = sum_s w_s * rmsnorm(bf16(y_s * nw))), but the 8 route rows load
    together (masked) instead of one data-dependent branch after another."""
    t = tl.program_id(0)
    cols = tl.arange(0, H)
    nw = tl.load(nw_ptr + cols)
    s = tl.arange(0, 8)
    p = tl.load(pos_ptr + t * 8 + s)
    ok = p >= 0
    w = tl.load(wts_ptr + t * 8 + s)
    y = tl.load(y_ptr + tl.where(ok, p, 0).to(tl.int64)[:, None] * H + cols[None, :], mask=ok[:, None], other=0.0)
    y = (y.to(tl.float32) * nw[None, :]).to(tl.bfloat16).to(tl.float32)
    r = tl.rsqrt(tl.sum(y * y, 1) / H + EPS)
    acc = tl.sum(y * tl.where(ok, w * r, 0.0)[:, None], 0)
    tl.store(out_ptr + t * H + cols, acc.to(tl.bfloat16))


@triton.jit
def _ewg_post_ss(y_ptr, pos_ptr, wts_ptr, nw_ptr, ss_ptr, out_ptr, H: tl.constexpr, CH: tl.constexpr, EPS):
    """moe18 (EWG_SSQ): _ewg_post's math for columns [c * CH, (c + 1) * CH) of token t; each row's sum of squares comes
    from GEMM2's epilogue (ss [rows, H / 16]: per-16-feature sums of bf16(bf16(y) * nw)^2), so H splits across CTAs."""
    t = tl.program_id(0)
    c = tl.program_id(1)
    s = tl.arange(0, 8)
    p = tl.load(pos_ptr + t * 8 + s)
    ok = p >= 0
    w = tl.load(wts_ptr + t * 8 + s)
    pp = tl.where(ok, p, 0).to(tl.int64)
    G: tl.constexpr = H // 16
    gi = tl.arange(0, G)
    ss = tl.sum(tl.load(ss_ptr + pp[:, None] * G + gi[None, :], mask=ok[:, None], other=0.0), 1)
    r = tl.rsqrt(ss / H + EPS)
    cols = c * CH + tl.arange(0, CH)
    nw = tl.load(nw_ptr + cols)
    y = tl.load(y_ptr + pp[:, None] * H + cols[None, :], mask=ok[:, None], other=0.0)
    y = (y.to(tl.float32) * nw[None, :]).to(tl.bfloat16).to(tl.float32)
    acc = tl.sum(y * tl.where(ok, w * r, 0.0)[:, None], 0)
    tl.store(out_ptr + t * H + cols, acc.to(tl.bfloat16))


# _ewg_post (16 warps) for _EWG_POST_MIN.._EWG_POST_MAX tokens, else expert_tiny's _et_post. MOE-5 paired: bs32 -1.8%;
# bs8 / 16 / 128 flat, bs256 +1-2%
_EWG_POST = int(os.environ.get("EWG_POST", "16"))
_EWG_POST_MIN = int(os.environ.get("EWG_POST_MIN", "17"))
_EWG_POST_MAX = int(os.environ.get("EWG_POST_MAX", "64"))
_EWG_BS1_WGS = int(os.environ.get("EWG_BS1_WGS", "0"))  # lab: 1 token through expert_wgs (bulk-copy ring) instead of expert_bs1
_EWG_MIN_TOKENS = int(os.environ.get("EWG_MIN_TOKENS", "2"))  # with N = 8 tiles: bs8 95.7 vs ws_small 96.0, bs16 109.2 vs 108.5 (tie), bs32 148 vs 161


def expert_nvfp4_wgs_prepare(st, w13, w13_sf, w2, w2_sf):
    """st from expert_tiny_prepare (this GPU's 32 experts); adds what expert_ws_small and expert_wgs need."""
    if _EWG_MIN_TOKENS > 2:  # expert_ws_small serves 2 <= M < _EWG_MIN_TOKENS only: no copy (768 MB at E = 32) otherwise
        expert_ws_small_prepare(st)
    return expert_wgs_prepare(st, w13, w13_sf, w2, w2_sf)


def expert_nvfp4_wgs(x, local_ids, weights, st, eps=1e-8):
    """The moe lane's best kernel per token count (shape-only branch, graph-safe): expert_tiny at 1 token,
    expert_ws_small below _EWG_MIN_TOKENS, expert_wgs (decode once per <= 64-token tile) from there."""
    M = x.shape[0]
    if M <= 1 and not _EWG_BS1_WGS:
        return expert_tiny(x, local_ids, weights, st, eps=eps)
    if M < _EWG_MIN_TOKENS:
        return expert_ws_small(x, local_ids, weights, st, eps=eps)
    return expert_wgs(x, local_ids, weights, st, eps=eps)
# ---- end lib/expert_wgs.py ----
_EWG_G = int(os.environ.get("EWG_G", "2"))  # moe19: 2 wgmmas per fence/commit/wait (bs128 -0.4..-1.8%, bs256 -0.6..-1.3%; bs32 flat)
_EWG_PRS = int(os.environ.get("EWG_PRS", "3"))  # lab (moe12): fused persistent G1+G2 by default
_EWG_PRS_CL = int(os.environ.get("EWG_PRS_CL", "12"))
_EWG_PRS_SK = int(os.environ.get("EWG_PRS_SK", "4"))
_PRS_SPL8, _PRS_SPL9, _PRS_ETK = -1, 64, 0  # moex/prs runtime knobs (mk.py)
_EWG_PRS_SK9 = int(os.environ.get("EWG_PRS_SK9", "4"))  # moe20: PRS GEMM2 split-K above 8 tokens: none (vs SK2: bs16 -2.7, bs32 -0.6/-1.4%; bs8 keeps 4)
_EWG_PRS_BT = int(os.environ.get("EWG_PRS_BT", "8"))  # moe20: PRS tiles of <= 8 tokens (exact at any count; heavy experts take several items)
_EWG_PRS_MAX = int(os.environ.get("EWG_PRS_MAX", "16"))  # moe21: 32 lost decode-layer routing at T=32 (-5.5% grid, abd d1/d2)
_EWG_PL = int(os.environ.get("EWG_PL", "3"))  # moe20: lean producer loop outside PRS (bs128/256 -0.1..-1.3%, bit-identical)
_EWG_FP = int(os.environ.get("EWG_FP", "2"))  # moe24: CUDA post launched as the expert kernel's PDL dependent (d16/d32 -1.6%, bs8 -1.7, bs16 -2.0, bs32 -0.5, bs128 -1.1%)
_EWG_FP_MAX = int(os.environ.get("EWG_FP_MAX", "256"))  # vj10: CUDA PDL post at bs256 too (winmoe-a, -0.27% on c1)
_EWG_WA = int(os.environ.get("EWG_WA", "1"))  # vj10: lib EWG_WA (see lib _EWG_WA)
_EWG_WF = int(os.environ.get("EWG_WF", "1"))  # vj11: lib EWG_WF
_EWG_WF_PL = int(os.environ.get("EWG_WF_PL", "202"))  # vj11: ewg_post_l3<2> from _EWG_WF_PL_MIN (129) tokens
_EWG_PRS_DET = int(os.environ.get("EWG_PRS_DET", "0"))  # moesmall: PRS split-K slices + fixed-order post (lib _EWG_PRS_DET); bs16 +1.1..1.3% fresh-paired: off
_EWG_PDL = int(os.environ.get("EWG_PDL", "1"))  # vj10: per-tile counters, gated per call by EWG_WA to 65..128 tokens
_EWG_RELF = int(os.environ.get("EWG_RELF", "1"))  # vj10: one red.release per G1 CTA (as c1)
_EWG_S8_MAX = int(os.environ.get("EWG_S8_MAX", "65536"))  # lane-1031: E4M3 v3 records at every token count (one wgs copy); before: up to 32 tokens (lane-1024: bs8 -1.4..-2.1%, bs16 -2.6..-3.2%, 3 recaptures)
_EWG_UNR = int(os.environ.get("EWG_UNR", "2"))  # moex/knobs: K-loop unroll 2 (paired: bs32 -1.5%, decode32 -1.1%, bs128 -0.4%, bs256 0; r3.txt)
_ET_EAGER = 0  # moex/found: the eager expert_tiny module is never launched here (bs1 = expert_bs1, T >= 2 = expert_wgs)
_EWG_MS_S8 = 1  # mma.sync m16n8k16 consumer for N = 8 tiles in that module (lane-1024: with E4M3 at bs32 -3.3%, bs16 -2.0%, bs8 -1.3%)
_EB1_FLAGS = _EB1_FLAGS + ["-DEB1_FG=1", "-DEB1_DC=1", "-DEB1_UQ=1"]  # moe21 EB1_UQ: top-k ids distinct (task: distinct top-8)  # bs1: GEMM2 per-slice gates on GEMM1 counters + distributed combine (lane-1026: judge-style -5..-7%)
from typing import TypedDict

import torch


class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2]
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H]


def _mx_prepare(weights):
    sl = slice(0, 32)
    if not expert_tiny_supported(weights["w13_sf"][sl], weights["w2_sf"][sl]):
        raise RuntimeError("block scales outside the prmt trick's range")
    st = expert_tiny_prepare(weights["w13"][sl], weights["w13_sf"][sl], weights["w13_gs"][sl], weights["w2"][sl],
                             weights["w2_sf"][sl], weights["w2_gs"][sl], weights["post_norm_w"])
    expert_nvfp4_wgs_prepare(st, weights["w13"][sl], weights["w13_sf"][sl], weights["w2"][sl], weights["w2_sf"][sl])
    torch.cuda.synchronize()
    return st


def _mx_kernel_fn(data, state):
    return expert_nvfp4_wgs(data["hidden_states"], data["topk_ids"], data["topk_weights"], state)

# ---- begin lib/vj_moe.py (bundled from okc/lib) ----
# lib/vj_moe.py: vjeux's muse_moe_w4a16.py (https://github.com/vjeux/okc-2026/blob/3fa2f6b/muse_moe_w4a16.py, sha256 fadb138dcf234f2d).
# Copyright (c) 2026 vjeux (team vjeux), licensed under the Apache License, Version 2.0
# (http://www.apache.org/licenses/LICENSE-2.0). Regenerate: python3 lab/vjeux/mk_lib.py moe
# Modified by okc only by prefixing the 49 top-level names it defines with `_vjm_` (lab/vjeux/mk_lib.py), so it bundles beside our kernels; the okc problem tag line is dropped.
# moex/pipe (Oct 27): plus OKC_DQ5 / _vjm_DQ5 (v5 8-op decode layout, VJ_DQ5=1 default); mk_lib regeneration drops it, re-apply.
"""Routed experts (NVFP4 W4A16 MoE) as one persistent CUDA kernel plus two tiny ones.

route_kernel builds the per-expert token lists on device; moe_main streams each touched expert's
prepacked NVFP4 weights once (GEMM1 + SwiGLU, then GEMM2 + scaled output + sum of squares for the
post-expert RMSNorm); final_kernel applies the norm and the routing weights and sums per token.
Weights are only repacked (bit/byte permutations), never requantized.
"""

from typing import TypedDict

import os

import torch
from torch.utils.cpp_extension import load_inline


class _vjm_Weights(TypedDict):
    w13: torch.Tensor
    w13_sf: torch.Tensor
    w13_gs: torch.Tensor
    w2: torch.Tensor
    w2_sf: torch.Tensor
    w2_gs: torch.Tensor
    post_norm_w: torch.Tensor


class _vjm_Config(TypedDict):
    bs: int
    d_hidden: int
    d_expert: int
    n_experts: int
    local_start: int
    local_count: int
    top_k: int
    sharding: str


class _vjm_Inputs(TypedDict):
    hidden_states: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    config: _vjm_Config


_vjm_CUDA_SRC = r'''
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
#ifndef OKC_DQ5
#define OKC_DQ5 0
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
#ifndef OKC_DSS
#define OKC_DSS 0
#endif
// OKC_DSS (moesmall, Oct 29): deterministic per-route sums of squares. Each (route, 16-row block) partial is STORED in its
// own slot (ybuf rows 64.., free in the <= 8-token builds that use this), and the final pass adds a route's 256 slots in
// a fixed order (lane tree, then warps in order) instead of reading a float-atomic sum whose order varied per launch.
#if OKC_DSS
#define SS_PUT(p_, route, rb_, v_) __stcg((p_).ybuf + (size_t)64 * HD + (size_t)(route) * RB_B + (rb_), (v_))
#else
#define SS_PUT(p_, route, rb_, v_) atomicAdd(&ss_cur()[route], (v_))
#endif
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
#if OKC_DQ5
  // moex/pipe: v5 layout (_V5_POS, lab/moex/decode): 1 rotate + 5 LOP3 (ALU) + IMAD.SHL + IMAD (FMA) = 8 per 8 weights
  // vs DQ7's 7 ALU + 2 IMAD.SHL; the loop's ALU demand was ~96% of its issue demand (lab/moex/pipe/NOTES.md)
  {
    const uint32_t x6 = __funnelshift_l(q, q, 6);
    r1 = (q << 3) & M;
    r2 = x6 & M;
    r3 = ((x6 & 0x001B001Bu) * 0x1084u) & M;
    return;
  }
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
__device__ __forceinline__ void ss_reduce_add(const Params& p, int pstart, int ntok, int tok0, float* sq, int g, int rb0_,
                                              int rb1_) {  // rb1_ >= 0: sq also holds row block rb1_ (its DSS slot gets 0)
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 4);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 8);
    sq[h] += __shfl_xor_sync(0xffffffffu, sq[h], 16);
  }
  if (g == 0) {
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (tok0 + h < ntok) {
        SS_PUT(p, pstart + tok0 + h, rb0_, sq[h]);
        if (OKC_DSS && rb1_ >= 0) SS_PUT(p, pstart + tok0 + h, rb1_ < 0 ? 0 : rb1_, 0.f);
      }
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
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)UNIT_BYTES;  // [32 KB codes | 4 KB scales]
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && OKC_USE_TMA
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(UNIT_BYTES) : "memory");
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\n"
               ::"r"(smem_u32(slot)), "l"(src), "r"(UNIT_BYTES), "r"(smem_u32(bar)) L2H_ARG : "memory");
#else
  for (int i = threadIdx.x; i < UNIT_BYTES / 16; i += NT)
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
#if OKC_DSS
#error "OKC_DSS: the BEPI epilogue is not converted"
#endif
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
#if OKC_DSS
#error "OKC_DSS: the EPI4 two-warp epilogue is not converted"
#endif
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
        if (gg == 0 && tk < cnt) SS_PUT(p, st + tk, rb, sq);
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
#if OKC_DSS
#error "OKC_DSS: the BEPI epilogue is not converted"
#endif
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
#if OKC_DSS
#error "OKC_DSS: the EPI4 two-warp epilogue is not converted"
#endif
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
        if (gg == 0 && tk < cnt) SS_PUT(p, st + tk, rb, sq);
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
#if OKC_NW == 8
          ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g, rb0, rb1);
#else
          ss_reduce_add(p, st, cnt, nt * 8 + 2 * t, sq0, g, rb0, -1);
#endif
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
#if OKC_NW == 16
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
#if OKC_PRMTSC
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
        aa[0] += __uint_as_float(bmul2(r0, sg) ^ b[2 * st]); aa[1] += __uint_as_float(bmul2(r1, sg8) ^ b[2 * st + 1]);
        aa[2] += __uint_as_float(bmul2(r2, sg)); aa[3] += __uint_as_float(bmul2(r3, sg8));
#elif OKC_NACC == 4
        mma_bf16(st == 0 ? acc : st == 1 ? acc2 : st == 2 ? acc3 : acc4, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
#else
        mma_bf16((st & 1) ? acc2 : acc, bmul2(r0, sg), bmul2(r1, sg8), bmul2(r2, sg), bmul2(r3, sg8), b[2 * st], b[2 * st + 1]);
#endif
      }
    }
#if OKC_NACC == 4 && !OKC_XNOMMA
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] += acc2[k] + acc3[k] + acc4[k];
#else
    acc[0] += acc2[0]; acc[1] += acc2[1]; acc[2] += acc2[2]; acc[3] += acc2[3];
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
      if (q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, S.wsr[0], S.wsr[2], ring);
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
      if (gg == 0 && tk < cnt) SS_PUT(p, st + tk, rb, sq);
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
        if (gg == 0 && tk < cnt) SS_PUT(p, st + tk, rb, sq);
      }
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
#ifndef OKC_WGSNX
#define OKC_WGSNX 3                             // x ring slots
#endif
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
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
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
#if OKC_WGSPR
  // the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the
  // stage ranges while the consumers gather phase A's x
  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
#endif
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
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
    ss_reduce_add(p, jst, cnt, nt * 8 + 2 * t, sq, g, r16, -1);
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
  constexpr int GS = OKC_WGSGS;
  uint32_t af[2][GS][4];
  int prev = -1;  // x slot the last committed group may still read
#if OKC_WGSDESC0
  // slot-0 descriptor and code pointer, once per segment: a stage adds its slot's offset (the address field cannot
  // carry: shared addresses >> 4 stay below 2^14) instead of rebuilding the descriptor (~8 uniform ops per stage)
  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;
#endif
  auto stage = [&](auto first) {
    constexpr bool FIRST = decltype(first)::value;
    const int ws = seq % WGS_NS, xs = seq % WGS_NX;
    wgs_wait(S.bars + BW_F + ws, (uint32_t)(seq / WGS_NS) & 1u, 3000000 + seq);
#if OKC_WGSDESC0
    const unsigned char* pc = pc0 + ws * UNIT_BYTES;
#else
    const unsigned char* pc = ring + ws * UNIT_BYTES + wg * WGS_PIECE;
#endif
    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);
#if OKC_WGSDESC0
    const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));
#else
    const uint64_t xd = wg_desc(xring_s + xs * WGS_XS, 128, 4096);
#endif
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
#if OKC_WGSSC2
          // scales stored [j][h] (rows g, g+8 of step j side by side): one PRMT + one IMAD build both rows' scales in
          // one bf16x2, and the multiplies broadcast its halves (HMUL2 .H0_H0 / .H1_H1): 2 instructions per k16 fewer
          const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;
          const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;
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
#if OKC_DSS
// OKC_DSS final pass: thread t of the NT final-pass threads loads slot t of each of 8 routes; lane tree, then the warps
// in order: the same sum every launch (q < 0: no route)
__device__ __forceinline__ void dss_sum8(const Params& p, const int* q, float* ssv, float* red) {
  static_assert(NT == RB_B && NT == NW * 32, "OKC_DSS: one slot per final-pass thread");
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float v[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) v[s] = q[s] >= 0 ? __ldcg(p.ybuf + (size_t)64 * HD + (size_t)q[s] * RB_B + tid) : 0.f;
#pragma unroll
  for (int s = 0; s < 8; ++s)
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v[s] += __shfl_xor_sync(0xffffffffu, v[s], o);
  if (lane == 0)
#pragma unroll
    for (int s = 0; s < 8; ++s) red[warp * 8 + s] = v[s];
  CTA_SYNC();
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    float a = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) a += red[w * 8 + s];
    ssv[s] = a;
  }
  CTA_SYNC();  // red is reused by the next item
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
#if OKC_WS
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
  wgs_gather(p, S);
#if !OKC_WGSFIT
  DBG(7);
#endif
#if !OKC_WGSPR
  if (tid == 0) wgs_ranges(p, S);
#endif
  WS_JOIN();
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
#if OKC_DSS
    dss_sum8(p, qvp, ssv, reinterpret_cast<float*>(xbuf));
#endif
#pragma unroll
    for (int s = 0; s < 8; ++s) {
#if !OKC_DSS
      ssv[s] = qvp[s] >= 0 ? __ldcg(ss_cur() + qvp[s]) : 0.f;
#endif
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
#if OKC_DSS
    float ssd8[8];
    {
      int qq[8];
#pragma unroll
      for (int s = 0; s < 8; ++s) qq[s] = S.pos[tk * 8 + s];
      dss_sum8(p, qq, ssd8, reinterpret_cast<float*>(xbuf));
    }
#endif
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = S.pos[tk * 8 + s];
      if (q >= 0) {
#if OKC_DSS
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(ssd8[s] * (1.f / HD) + 1e-8f);
#else
        const float r = p.topk_w[tk * 8 + s] * rsqrtf(__ldcg(ss_cur() + q) * (1.f / HD) + 1e-8f);
#endif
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
#if OKC_DSS
#error "OKC_DSS: needs the column final pass (OKC_FINCOL)"
#endif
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

_vjm_BW_SRC = r'''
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

_vjm_CPP_SRC = r'''
#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
'''
# Programmatic dependent launch for embedders whose graph runs this kernel right after other kernels (the kernel
# waits on griddepcontrol.wait before touching their outputs). Off here: one launch per call gains nothing.
_vjm_PDL = False
# Scale decode with PRMT + IMAD instead of the smem LUT; exact only when every block-scale byte of the local experts
# is a positive normal e4m3 value (0x08..0x7E). prepare() checks the actual weights and keeps the LUT build otherwise.
_vjm_PRMT_SCALES = True


def _vjm__scales_prmt_exact(*sfs):
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True

_vjm__EXTS = {}
_vjm_MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1")          # compile-time variant used by kernel_fn
# M <= TINY_MAX_M runs a skinny-only build with 16 warps per CTA (a job never has more than M tokens, so no fat units)
_vjm_TINY_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_EPI4=0", "-DOKC_FAST1=2", "-DOKC_L2H=0", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1", "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2", "-DOKC_FINPF=1")  # bf16 WSB at NW=8 + WSBL tail (Oct 26: bs1 +2.5% / +3.5%)
_vjm_TINY_MAX_M = 4
# TINY_MAX_M < M <= TINY2_MAX_M runs a second skinny-only build (empty: skipped); TINY2_MAX_M must stay <= 8
_vjm_TINY2_DEFINES = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=1', '-DOKC_FINPF=1')  # bf16 WSB (Oct 26: bs8 +2.0..2.5%)
_vjm_TINY2_MAX_M = 8
# TINY_MAX_M < M <= MID_MAX_M runs MID_DEFINES (empty: the main module)
_vjm_MID_DEFINES = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_SPLIT=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=2', '-DOKC_FINPF=1')  # bf16 split-job MID (Oct 26): tiny-style, experts > 8 tokens split
_vjm_MID_MAX_M = 16  # M 17..63 runs on the WGS MAIN build (v179: faster than the v122c MID kernel at bs32)
_vjm_DIAG = False               # prepare() prints an H200 timing/diagnostic table (untimed; for development only)
_vjm_DIAG_VARIANTS = {}         # name -> defines, timed in diag mode
_vjm_DIAG_BW = False            # also run the bandwidth microbenchmarks
_vjm_DIAG_BW_MODES = (5, 8, 12, 16) + tuple(range(17, 25))


_vjm_ALT_SRCS = {}
_vjm_MAIN_NS = 3


def _vjm__ext(defines=None):
    defines = tuple(_vjm_MAIN_DEFINES if defines is None else defines)
    if _vjm_DQ7 and "-DOKC_DQ7=1" not in defines:
        defines = defines + ("-DOKC_DQ7=1",)
    if _vjm_DQ5 and "-DOKC_DQ5=1" not in defines:
        defines = defines + ("-DOKC_DQ5=1",)
    if defines not in _vjm__EXTS:
        src = _vjm_CUDA_SRC
        defs = [d for d in defines if not d.startswith("@")]
        if torch.cuda.get_device_capability()[0] < 9:  # small-smem dev GPUs: keep the ring at 1 slot
            defs = [d for d in defs if not d.startswith("-DOKC_NS=") and not d.startswith("-DOKC_NSF=")]
        for d in defines:
            if d.startswith("@"):
                src = _vjm_ALT_SRCS[d[1:]]
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        tag = "_".join(d.replace("=", "").replace("-D", "").replace("@", "src").lower() for d in defines) or "main"
        _vjm__EXTS[defines] = load_inline(
            name=f"okc_moe_w4a16_v216x_{tag}_sm{arch}",
            cpp_sources=_vjm_CPP_SRC,
            cuda_sources=src,
            functions=["okc_run", "okc_set_pdl"],
            extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo",
                               *([] if any(d.startswith("-DOKC_NS=") for d in defs) else [f"-DOKC_NS={_vjm_MAIN_NS if major >= 9 else 1}"]),
                               f"-DOKC_FNST={4 if major >= 9 else 3}",
                               *([] if any(d.startswith("-DOKC_NSF=") for d in defs) else [f"-DOKC_NSF={3 if major >= 9 else 1}"]), *defs],
            verbose=False,
        )
        _vjm__EXTS[defines].okc_set_pdl(1 if _vjm_PDL else 0)
    return _vjm__EXTS[defines]


# Bit layout of a 32-bit word holding 8 E2M1 codes for one MMA k-step of one lane: register R (0..3) is
# (h, j0) = (0,0) (1,0) (0,2) (1,2): rows g+8h, k = base + 4s + j0 (+1 for the upper bf16). Code bits (m, e0, e1, s)
# land at output bits (6, 7, 8, 15) (+16 for the upper half) after the per-register rotation used by dq4().
_vjm__REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]


# DQ7: a bit layout whose decode is 7 ALU ops + 2 IMAD.SHL per 8 weights (the kernel gets -DOKC_DQ7=1)
_vjm_DQ7 = True
# moex/pipe DQ5: the v5 layout (lab/moex/decode _V5_POS; 8 ops, one fewer ALU op per word than DQ7); exhaustive check
# lab/moex/pipe/dq5chk.c. _V5_POS[R][up] = stored positions of (s, e1, e0, m).
_vjm_DQ5 = int(os.environ.get("VJ_DQ5", "1"))
_vjm__V5_POS = [((15, 8, 7, 6), (31, 24, 23, 22)), ((12, 5, 4, 3), (28, 21, 20, 19)), ((9, 2, 1, 0), (25, 18, 17, 16)),
                ((29, 27, 26, 30), (13, 11, 10, 14))]


def _vjm__stored_pos():
    if _vjm_DQ5:
        pos = {(R, up, b): _vjm__V5_POS[R][up][3 - b] for R in range(4) for up in range(2) for b in range(4)}
        assert sorted(pos.values()) == list(range(32))
        return pos
    pos = {}
    for R in range(4):
        for up in range(2):
            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}  # code bit -> output bit
            for b, o in outb.items():
                if _vjm_DQ7:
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


_vjm__POS = _vjm__stored_pos()


def _vjm__pack_codes(codes, rows):
    """codes uint8 [R0, K/2] (one expert), rows: LongTensor row order (R). Returns int32 words
    laid out [rb][w][c][g][t][s] (uint4 per lane per chunk)."""
    c = codes.index_select(0, rows)
    R = c.shape[0]
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, -1)  # [R, K]
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4)  # rb, h, g, w, c, t, s, j
    n = n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)  # rb, w, c, g, t, s, h, j
    word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
    for Rg, (h, j0) in enumerate(_vjm__REG_HJ):
        for up in range(2):
            code = n[..., h, j0 + up]
            for b in range(4):
                word |= ((code >> b) & 1) << _vjm__POS[(Rg, up, b)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _vjm__pack_scales(sf, rows):
    """sf fp8 [R0, K/16] -> bytes [rb][w][g][t][c][h]."""
    s = sf.view(torch.uint8).index_select(0, rows)
    R = s.shape[0]
    nb = R // 16
    s = s.view(nb, 2, 8, 8, 8, 4)  # rb, h, g, w, c, t
    s = s.permute(0, 3, 2, 5, 4, 1)  # rb, w, g, t, c, h
    return s.contiguous().view(-1)


def _vjm__fat_order(codes, scales):
    """Packed per-expert codes (int32 [rb][w][c][lane][4]) and scales (uint8 [rb][w][lane][c][h]) -> fat order:
    [ub (256-row unit)][ks (16 k-stages of 256)][32 KB codes [rb16][cc][lane][16 B] + 4 KB scales [rb16][lane][cc][h]]."""
    nub = codes.numel() // (16 * 8 * 8 * 32 * 4)
    c = codes.view(nub, 16, 8, 2, 4, 32, 4).permute(0, 2, 3, 1, 4, 5, 6).contiguous()
    c = c.view(torch.uint8).view(nub, 16, 32768)
    s = scales.view(nub, 16, 8, 32, 2, 4, 2).permute(0, 2, 4, 1, 3, 5, 6).contiguous().view(nub, 16, 4096)
    return torch.cat([c, s], dim=2).contiguous().view(-1)


def _vjm__unit_order(codes, scales):
    """Per 16-row block: its 32 KB of codes followed by its 4 KB of scales (one TMA copy per skinny unit)."""
    nblk = codes.numel() // (8 * 8 * 32 * 4)
    c = codes.contiguous().view(torch.uint8).view(nblk, 32768)
    s = scales.contiguous().view(nblk, 4096)
    return torch.cat([c, s], dim=1).contiguous().view(-1)


def _vjm__pack_codes_nat(codes, rows):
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
                word |= ((code >> b) & 1) << _vjm__POS[(Rg, up, b)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _vjm__wgs_copy(codes, sf, rows):
    """WGS copy (RS-wgmma tiny band, moe -DOKC_WGS=1): [256-row unit][stage (16)][warpgroup q (4)][9216 B]. Warpgroup q
    owns rows 64q..64q+63 of the unit; stage st holds k16 steps st*16 + (0..15): codes [grp (4)][warp (4)][lane (32)]
    [4 words] (word (grp, j) = k16 step st*16 + grp*4 + j, natural mma k order), then scales [grp][warp][g][j][h] (the kernel's OKC_WGSSC2 layout)."""
    wn = _vjm__pack_codes_nat(codes, rows)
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
_vjm_MAIN_FALLBACK_DEFINES = ("-DOKC_CPF=0", "-DOKC_CPFF=0", "-DOKC_DYNK=7", "-DOKC_EARLYN=2", "-DOKC_EPI4=0", "-DOKC_FCOSTB=35",
                         "-DOKC_FCOSTBB=36", "-DOKC_FINCOL=0", "-DOKC_FPF=5")


def _vjm__main_defines(sfx):
    if not sfx and "-DOKC_WGS=1" in tuple(_vjm_MAIN_DEFINES):
        return _vjm_MAIN_FALLBACK_DEFINES
    return _vjm_MAIN_DEFINES


def _vjm__wgs_on():
    return any("-DOKC_WGS=1" in tuple(d) for d in (_vjm_MAIN_DEFINES, _vjm_TINY_DEFINES, _vjm_TINY2_DEFINES, _vjm_MID_DEFINES))


def _vjm_prepare(weights):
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
        wA.append(_vjm__pack_codes(weights["w13"][e], rowsA))
        sA.append(_vjm__pack_scales(weights["w13_sf"][e], rowsA))
        wB.append(_vjm__pack_codes(weights["w2"][e], rowsB))
        sB.append(_vjm__pack_scales(weights["w2_sf"][e], rowsB))
    lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()
           * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    lut = (lut | (lut << 16)).to(torch.int32)
    state = {
        "w": [torch.cat(wA), torch.cat(sA), weights["w13_gs"][lo:lo + cnt].contiguous(),
              torch.cat(wB), torch.cat(sB), weights["w2_gs"][lo:lo + cnt].contiguous(),
              lut.contiguous(), weights["post_norm_w"].contiguous(),  # bf16 as given; the kernel forms 1 + w in FP32
              torch.cat([_vjm__fat_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_vjm__fat_order(a, b) for a, b in zip(wB, sB)]),
              torch.cat([_vjm__unit_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_vjm__unit_order(a, b) for a, b in zip(wB, sB)])],
        "lo": lo, "cnt": cnt, "scratch": _vjm__make_scratch(dev),
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
    }
    if _vjm__wgs_on():  # w[12], w[13]: the WGS copies (one more copy of the weights, laid out per 64-row unit)
        state["w"].append(torch.cat([_vjm__wgs_copy(weights["w13"][e], weights["w13_sf"][e], rowsA) for e in range(lo, lo + cnt)]))
        state["w"].append(torch.cat([_vjm__wgs_copy(weights["w2"][e], weights["w2_sf"][e], rowsB) for e in range(lo, lo + cnt)]))
    prmt = _vjm_PRMT_SCALES and _vjm__scales_prmt_exact(weights["w13_sf"][lo:lo + cnt], weights["w2_sf"][lo:lo + cnt])
    state["sfx"] = ("-DOKC_PRMTSC=1",) if prmt else ()
    mods = [tuple(_vjm__main_defines(state["sfx"])) + state["sfx"]]
    for d in (_vjm_TINY_DEFINES, _vjm_TINY2_DEFINES, _vjm_MID_DEFINES):
        if d and (state["sfx"] or "-DOKC_WGS=1" not in tuple(d)):  # the WGS build needs the PRMT scale decode
            mods.append(tuple(d) + state["sfx"])
    for d in mods:
        _vjm__ext(d)
    torch.cuda.synchronize()
    if _vjm_DIAG:
        _vjm__diag(state, weights)
    return state


_vjm_MMAX = 384
_vjm_EMAX = _vjm_MMAX * 8
_vjm_JMAX = 32 + _vjm_EMAX // 64 + 8


_vjm_WGS_FIXF = 2 * 160 * 4 * 4096 + 2 * 160 * 4 + 136 * 16   # moe WGS_FIXF: stream-K fixups + doneAs after ybuf (zero between calls)
_vjm_WGS_XROWS = _vjm_EMAX + 8 * (32 + _vjm_EMAX // 32 + 8)  # >= moe WGS_XROWS for FT_T >= 32


def _vjm__make_scratch(dev):
    return [torch.zeros(8 + 1024 + _vjm_EMAX, dtype=torch.int32, device=dev),  # counters + doneA (>= any build's JMAX) + ss copy 1
            torch.zeros(_vjm_EMAX + _vjm_EMAX * 4096 + _vjm_WGS_FIXF, dtype=torch.float32, device=dev),
            torch.zeros((_vjm_EMAX + 2 * _vjm_WGS_XROWS) * 4096, dtype=torch.bfloat16, device=dev)]  # inter, then WGS xA / xB


def _vjm_kernel_fn(data, state):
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
    if _vjm_TINY_DEFINES and M <= _vjm_TINY_MAX_M:
        ext = _vjm__ext(tuple(_vjm_TINY_DEFINES) + sfx)
    elif _vjm_TINY2_DEFINES and M <= _vjm_TINY2_MAX_M and (sfx or "-DOKC_WGS=1" not in tuple(_vjm_TINY2_DEFINES)):
        ext = _vjm__ext(tuple(_vjm_TINY2_DEFINES) + sfx)  # (the WGS build needs the PRMT scale decode: else MID/MAIN)
    elif _vjm_MID_DEFINES and M <= _vjm_MID_MAX_M:
        ext = _vjm__ext(tuple(_vjm_MID_DEFINES) + sfx)
    else:
        ext = _vjm__ext(tuple(_vjm__main_defines(sfx)) + sfx)
    for m0 in range(0, M, _vjm_MMAX):
        m1 = min(M, m0 + _vjm_MMAX)
        ext.okc_run(state["w"], state["scratch"], x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1],
                    state["lo"], state["cnt"], state["grid"])
    return out


# ---------------------------------------------------------------------------------------------- diagnostics
def _vjm__gen_input(bs, seed, dev):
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


def _vjm__time_graph(fn, reps=40):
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


def _vjm__diag_bw(state):
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major == 9 else "")
    ext = load_inline(name=f"okc_bw_v216x_sm{arch}", cpp_sources="#include <torch/extension.h>\nvoid bw_run(torch::Tensor src, torch::Tensor out, int64_t mode, int64_t grid);",
                      cuda_sources=_vjm_BW_SRC, functions=["bw_run"],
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
    for mode in _vjm_DIAG_BW_MODES:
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


def _vjm__diag(state, weights):
    import time
    dev = weights["w13"].device
    t0 = time.time()
    if _vjm_DIAG_BW:
        try:
            _vjm__diag_bw(state)
        except Exception as ex:  # diagnostics must never break the run
            print(f"[diag-bw] failed: {ex}", flush=True)
    shapes = [1, 16, 32, 8, 128, 256]
    variants = {"main": tuple(_vjm_MAIN_DEFINES)}
    variants.update(_vjm_DIAG_VARIANTS)
    # compile the variants concurrently (separate extension dirs; nvcc runs in subprocesses)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_vjm__ext, [d for d in variants.values() if tuple(d) not in _vjm__EXTS]))
    print(f"[diag] compiled {len(variants)} variants in {time.time() - t0:.0f}s", flush=True)
    lines = []
    for bs in shapes:
        d = _vjm__gen_input(bs, 1234 + bs, dev)
        ids = d["topk_ids"]
        touched = int(torch.unique(ids[(ids >= 0) & (ids < 32)]).numel())
        row = [f"bs={bs:3d} touched={touched:2d}"]
        for name, defs in variants.items():
            ext = _vjm__ext(defs)
            x = d["hidden_states"]
            idt = ids.to(torch.int32).contiguous()
            tw = d["topk_weights"].float().contiguous()
            out = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)

            def fn():
                ext.okc_run(state["w"], state["scratch"], x, idt, tw, out, 0, 32, state["grid"])

            med, mn = _vjm__time_graph(fn)
            row.append(f"{name}: {med:7.1f}us ({touched * 28.31 / med:4.2f} TB/s)")
        lines.append("  ".join(row))
        print("[diag] " + lines[-1], flush=True)
    # timeline of the main variant with debug timestamps
    for dbgname in [k for k, v in variants.items() if "-DOKC_DEBUG=1" in v]:
        ext = _vjm__ext(variants[dbgname])
        G = state["grid"]
        dbg = torch.zeros(G * 8 + G * 8 * 4, dtype=torch.int64, device=dev)
        sc = list(state["scratch"]) + [dbg]
        names = ["start", "routed", "A done", "B done", "barrier", "final"]
        for bs in shapes:
            d = _vjm__gen_input(bs, 1234 + bs, dev)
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
            print(f"[diag] timeline {dbgname} bs={bs}: " + "  ".join(parts), flush=True)
    print(f"[diag] total {time.time() - t0:.0f}s", flush=True)
# ---- end lib/vj_moe.py ----
import concurrent.futures as _vj_cf
_VJ_MAX = int(os.environ.get("VJ_MAX", "8"))  # tokens <= this run vjeux's TINY (<= 4) / TINY2 (<= 8) build
_VJ_DSS = int(os.environ.get("VJ_DSS", "5"))  # moesmall: OKC_DSS in the builds for this many tokens and up (<= 8; 0 off).
# Fresh-paired (moesmall m2): bs8 tie (0.996 / 1.002 rev), bs1 +1.3..1.8% (the fixed-order final pass on 4 items) -> bs1 keeps atomics


def _vj_defs(sfx, M):
    return tuple(_vjm_TINY_DEFINES if M <= _vjm_TINY_MAX_M else _vjm_TINY2_DEFINES) + sfx + (("-DOKC_DSS=1",) if _VJ_DSS and M >= _VJ_DSS else ())


def _vj_state(weights):
    """vjeux's prepare (lib/vj_moe.py) without the WGS weight copy and without building the modules we don't call."""
    dev = weights["w13"].device
    lo, cnt = 0, 32
    I = weights["w13"].shape[1] // 2
    H = weights["w2"].shape[1]
    assert I == 4096 and H == 4096
    rb = torch.arange(I // 8, device=dev)
    g = torch.arange(8, device=dev)
    rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rowsB = torch.arange(H, device=dev)
    wA, sA, wB, sB = [], [], [], []
    for e in range(lo, lo + cnt):
        wA.append(_vjm__pack_codes(weights["w13"][e], rowsA))
        sA.append(_vjm__pack_scales(weights["w13_sf"][e], rowsA))
        wB.append(_vjm__pack_codes(weights["w2"][e], rowsB))
        sB.append(_vjm__pack_scales(weights["w2_sf"][e], rowsB))
    lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()
           * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    lut = (lut | (lut << 16)).to(torch.int32)
    return {
        "w": [torch.cat(wA), torch.cat(sA), weights["w13_gs"][lo:lo + cnt].contiguous(),
              torch.cat(wB), torch.cat(sB), weights["w2_gs"][lo:lo + cnt].contiguous(),
              lut.contiguous(), weights["post_norm_w"].contiguous(),
              torch.cat([_vjm__fat_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_vjm__fat_order(a, b) for a, b in zip(wB, sB)]),
              torch.cat([_vjm__unit_order(a, b) for a, b in zip(wA, sA)]), torch.cat([_vjm__unit_order(a, b) for a, b in zip(wB, sB)])],
        "lo": lo, "cnt": cnt, "scratch": _vjm__make_scratch(dev),
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
    }


def prepare(weights):
    sl = slice(0, 32)
    prmt = _vjm__scales_prmt_exact(weights["w13_sf"][sl], weights["w2_sf"][sl])
    sfx = ("-DOKC_PRMTSC=1",) if prmt else ()
    defs = sorted({_vj_defs(sfx, m) for m in range(1, _VJ_MAX + 1)})
    pool = _vj_cf.ThreadPoolExecutor(max(1, len(defs)))
    futs = [pool.submit(_vjm__ext, d) for d in defs]  # vjeux's builds compile while ours do
    st = _mx_prepare(weights)
    if _VJ_MAX > 0:
        vst = _vj_state(weights)
        vst["sfx"] = sfx
        st["vj"] = vst
    for f in futs:
        f.result()
    pool.shutdown()
    torch.cuda.synchronize()
    return st


def kernel_fn(data, state):
    M = data["hidden_states"].shape[0]
    if M <= _VJ_MAX:
        v = state["vj"]
        x = data["hidden_states"].contiguous()
        ids = data["topk_ids"].to(torch.int32).contiguous()
        if ids.data_ptr() & 15:
            ids = ids.clone()
        tw = data["topk_weights"].to(torch.float32).contiguous()
        out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
        _vjm__ext(_vj_defs(v["sfx"], M)).okc_run(v["w"], v["scratch"], x, ids, tw, out, v["lo"], v["cnt"], v["grid"])
        return out
    return _mx_kernel_fn(data, state)
