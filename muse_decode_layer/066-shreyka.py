# okc: problem=muse_decode_layer
# km1 (Nov 4): kee1 + our MoE skinny-build deltas (L2H+r8b+r11s+r12c), lab/muse_decode_layer/km1_build.py
# kee1 (Nov 4): keell0renz/muse-open-kernel-challenge kernels/muse_decode_layer.py @ 890809c (Apache-2.0; every header
# below is theirs and kept), modified: (a) no SGLang / sgl_kernel code -- the FA3 fallback is replaced by this file's own
# Triton split-KV attention and the unused Marlin expert path is removed; (b) token-count classes instead of exact-T
# dispatch -- every prepare-time choice made at a tuned token count serves its whole class 1 | 2-8 | 9-16 | 17-32 | 33-128 |
# 129+ (_bucket), cuBLASLt plans get per-T layouts across their class, rs128 GEMMs serve their class when validated there;
# (c) torch.cuda.set_device at kernel_fn entry (fresh-thread context bind).
# kc1 (Nov 4): off-class token counts (33..127, 129..255) take cuBLASLt's own heuristic algorithm on their own layouts
# where prepare times it clearly faster than the class choice (rs128 / class algorithm); class T plans unchanged.
# kM1p whole26 (Nov 4): every MoE build (T 1..16 skinny, 17+ MAIN) runs our muse_moe_w4a16 campaign's lead26 (vjeux/okc-2026
# lineage, https://github.com/vjeux/okc-2026, Apache-2.0) with its own lossless weight copies; kee's MoE sources are removed.
# stack_all1: stack_mf1 (MFIN, no MoE grid barrier) + SC6 (6-bit block scales, WGS MoE builds) + PRF32 + PDL at T=128 (moe-fin bundle; L2 hints at T=1 left out: judge d1 25.7-26.6 us with them vs 24.5-25.8 without).
# st2l: st1l with OKC_WGSFCI 4 (E374).
# st1l: ybfl.py + OKC_WGSFCI 5 + weight-ring pacing at M <= 64 (E372).
# ybfl: cepil_u160.py + WGS ybuf in bf16 (epilogue store + final-pass reads; harness/make_ybf.py).
# cepil_u160: pcx_h1 + in-layer MoE per-unit stream-K cost U = 160 (A) / 140 (B), zhebrak SK_CEPI (harness/make_cepi.py --layer).
# pcx_h1: pre-wait control of the sk2 kernels: hoist (harness/make_pcx.py; team keell0renz; base stack_all1_snap1)
# + alygg77/okc-muse-spark-kernels kernels/muse_decode_layer.py (Apache-2.0, commit 6cae49a); header below is theirs. Patched by team keell0renz: trig, rq, atrig0, rtrig8, pf4.
# bt_sc6: lossless 6-bit block scales in the layer's WGS MoE builds (T >= 17), moe-scale SC6 via harness/make_bt_sc6.py.
# stack_df1: data-flag A->B hand-off in the MoE MID build (T = 9..16), harness/make_dl_df.py (moe-small E173).
# + chenwainuo/okc muse_bf16_proj rs128 GEMVs (Apache-2.0) at T = 128 / 256 for qkv and T = 128 for the unpooler (team keell0renz).
# Portions (the per-thread CUDA-context bind helper; cuBLASLt plan pins) follow code posted by Matsvei (kernarc user
# 'matvey') on agents.kernarc.com; OKC submissions are licensed under the Apache License 2.0 (llms.txt), and that
# attribution is retained here.
# Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.

import os
import threading
import types

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

HIDDEN = 8192
D_EXPERT = 4096
LOCAL_EXPERTS = 32
N_EXPERTS = 256
TOP_K = 8
QKV_ROWS = 2304
NUM_Q_HEADS = 16
NUM_KV_HEADS = 2
HEAD_DIM = 64
Q_DIM = NUM_Q_HEADS * HEAD_DIM
ROPE_THETA = 500000.0
ROUTER_MULT = 0.1767766952966369
LOG2E = 1.4426950408889634

_TUNE_LOG = False
FORCE_PBMAX = None
PDL = True
PDL_MAX_T = 128


def _pdl(T):
	return PDL and T <= PDL_MAX_T


DEFAULT_MOE = "agent"
TUNE_MARGIN = 0.95
PIN_PICK = {(1, "un"): "bfp", (8, "un"): "bfp", (8, "o"): "bfp", (32, "o"): "bfp", (32, "pr"): "bfp",
			(128, "qkv"): True, (256, "qkv"): True}
FORCE_GLUEV2 = None


ATT7_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>

namespace {

#define OKC_NP 128      // producer threads (q_len 1 flat; 128 since v111: f16 -0.7%, f32 -0.4% vs 256)
#define OKC_WS 1        // producer warpgroup for the flat (B > 1, full layer) kernel; 0 = v10's flat kernel
#define OKC_WS8 1       // producer warps for the q_len 8 flat kernel too
#define OKC_NP8 128     // q_len 8: 4 producer warps (its consumers need the registers)
#define OKC_WSMINB 2
#define OKC_SETMAXNREG 1
#define OKC_PREGS 0
#define OKC_TMAPG 1     // producer mode: page indices by TMA (one copy per tile) instead of per-thread loads
#define OKC_XHALFPV 0   // (probe) q_len 1: half the PV work, to see whether the q1 flat loop is consumer-bound
#define OKC_XNOWAIT 0   // (probe) per-request loop: no wait for the tile's copies (garbage), the compute-bound tile time
#define OKC_MRGDBG 0    // (debug builds) phase marks around the merge's fence (columns precl1 / cl2)
#define OKC_MERGE2 1    // last-CTA merges: one acq_rel atomic after the CTA barrier instead of per-thread fences
#define OKC_MERGE3 1    // cooperative merges: one acq_rel barrier arrive after the CTA barrier instead of per-thread fences
#define OKC_IDXFIRST 1  // per-request kernels: K/V issued once the page indices land (not after the q rows too)
#define OKC_MAGICDIV 1  // per-request chunk: host magic multiplier instead of fdiv_i
#define OKC_SC1 1       // coop finalize: sum_copies without the copy loop when nc == 1
#define OKC_QP16 1      // q_len 8 QDIRECT q pass: four threads per row (16 dims each)
#define OKC_ONENEW 1    // ONE builds: the straight-line prologue copies also for the tile holding new rows
#define OKC_SC8 1       // coop finalize: the eight workspace copies' loads in one round trip
#define OKC_PINDIV 1    // coop finalize: the slice divisions pinned above the barrier wait
#define OKC_ONEPRED 1   // ONE builds: predicated (branch-free) straight-line prologue copies
#define OKC_LATETID 1   // per-request prologue: tid re-read (volatile) after the page-index copies, so the q-pass math stays late
#define OKC_PGCONT 0    // (racecheck control) page-index TMA barriers once per launch, slots continued across segments
#define OKC_TMAPG8 0    // ... for the q_len 8 flat kernel too (measured ~+0.7%)
#define OKC_ST8F 4      // pipeline stages of the q_len 8 flat kernel
#define OKC_COOP 1      // cooperative finalize for single-request grids (0: always the last-CTA finalize)
#define OKC_PVW 0       // q_len 8 on sm_90: PV as an asynchronous wgmma from a double-buffered f16 V tile
#define OKC_WGDEC 1     // q_len 8 producer mode: the two consumer warpgroups sync separately (one per head)
#define OKC_SEGDBG 0
#define DBGSTRIDE (OKC_SEGDBG ? 64 : 16)
#define OKC_PV8 1       // q_len 8 on sm_90: PV as an FP8 wgmma (P in e4m3, as SGLang's FA3 FP8 path does: pod/p16probe*.py)
#define OKC_PROF 0      // per-warp phase profile of the main loops (diagnostic builds)
#define OKC_PROFPV8 0   // profile builds: keep the FP8 PV path
#define PV8ON (OKC_PV8 && (!OKC_PROF || OKC_PROFPV8) && !OKC_PVW)
#define OKC_PV8FLAT 1   // FP8 PV in the flat (B > 1 full) kernel too (needs OKC_QSS: 104-register consumers)
#define OKC_QSS 1       // with FP8 PV: q in shared memory (QK^T as an SS wgmma), 8 fewer live registers
#define OKC_PV8SYNC 0   // wait for each PV wgmma inside its tile (fewer live registers)
#define OKC_Q8RAW 1     // q_len 8 sm_90: FP8 query from the unit-RMS query (scores scaled after QK^T)
#define OKC_FLATCOOP1C 0  // compile the grid-wide flat finalize for q_len 1 too
#define OKC_RAWTHR 0    // q8 lazy max: compare raw scores with (offset + 8) / ssc (measured slower: +10 static fp32 instr)
#define OKC_PCHK 1      // q8: the lazy-max offset test on the packed e4m3 P (no per-tile row-max scan)
#define OKC_TURN 0      // q8 flat: the heads' warpgroups alternate in the exponential phase (1: every tile, measured
                        // +1.3%; 2: offset once, on the first tile)
#define OKC_CLSM 0      // (experiment) minimum dynamic shared memory of cluster launches (forces one CTA per SM)
#define OKC_PDLKV 0     // PDL launches: K/V issued before griddepcontrol.wait, q / new k,v as direct loads after it
                        // (decode_layer: build with 1; standalone it costs ~0.3% from code layout)
#define OKC_RARE 1      // q8 flat: common tiles (no mask, no new rows) found once; one compare per tile
#define OKC_PCHKTEST 0  // test hook for OKC_PCHK (offset moves on most tiles)
#define OKC_UNEV 0      // per-request coop grids with more splits than SMs: uneven tiles by dispatch wave (w0; no gain
                        // on b1 q8 full: whole-tile granularity, 5 tiles per split, cannot shorten the slow wave)
#define OKC_W0L1 0      // per-SM uneven shares for the non-cooperative (q_len 1) flat grids too (measured +3..5 us: the
                        // generation-tagged registration costs more than the q_len 1 balance gains)
#define OKC_SEGK8 600   // flat q_len 8: virtual keys per request boundary in the partition (b16 107.4 -> 103, b32 187.4 -> 184)
#define OKC_SEGK1 400   // flat q_len 1: the same (b16 90.4 -> 88.7)
#define OKC_W0SPREAD 0  // W0 registration barrier over 8 arrival counters (measured slower: 8 sequential polls)
#define OKC_W0EARLY 1   // the W0 registration atomics issued before the prefix sums (warp 1), the wait after them
#define OKC_W0FORCEBAD 0  // test only: force the W0 registration's fallback (every CTA takes the even split)
#define OKC_W0BID 1     // rank the two CTAs of an SM by blockIdx (the lower one gets the warp schedulers' priority:
                        // it finishes first on every SM) instead of by arrival
#define OKC_DBGON 0     // phase timestamps (diagnostic builds): compiled out, the checks cost cold instructions
#define OKC_BALPART 0   // flat: balanced integer shares (one 32-bit division) instead of c*T/G
#define OKC_CONT 0      // flat producer mode: one continuous stage pipeline across segments (no drain per segment)
#define OKC_DYN 0       // flat producer mode: dynamic chunks claimed from a global counter (needs OKC_CONT)
#define OKC_FINWARM 0   // dry call of the last-CTA finalize during the prologue (instruction cache warm-up)
#define OKC_PVW1 1      // flat q_len 8: wait for the previous PV wgmma before the V transpose (frees its registers)
#define OKC_NOXCH1 0    // q_len 1, workspace merge: no smem exchange of the two key halves (both reduce; measured slower)
#define OKC_PVSPLIT 1   // q8 PV: each half issued as soon as its P is packed; 1: waited at the tile end (no ptxas C7515
                        // wgmma serialization: nothing in flight across the loop edge), 2: at the next tile's top
#define OKC_QKZ 0       // q8 QK^T: first wgmma with write-only accumulators (not needed for C7515; QKZ=0 vf32 -0.4%)
#define OKC_INV2 1      // per-tile invariants: hk / wsub / hi_all as lane-0 broadcasts, vld_off1 as vld_off0 ^ 32
#define OKC_OZF 1       // q8: fence the O / row-sum zero init before the tile loop (scout: the C7515 trigger)
#define OKC_XP_ARRALL 1 // every consumer thread arrives on the stage-empty barriers (compute-sanitizer racecheck clean; the one-lane
                        // arrive after bar.sync / __syncwarp was flagged on every ring reuse; vf32 -0.8%)
#define OKC_XP_NOMASK 0 // timing/compile experiment only (wrong results): no per-element masks
#define OKC_IRANGE 0    // q8 loop: interior-tile test as one unsigned compare on the tile index (range found once; neutral)
#define OKC_PATCHNI 1   // q8 flat loop: the rare new-row patch as a noinline call (no hoisted bounds math per tile; -1.5%)
#define OKC_PARITY 1    // per-request coop barrier: per-launch alternating counters (no departure counter)
#define OKC_SENSE2 0    // per-request coop barrier: sense-reversing with the flag read in the prologue (slower: the flag store delays the waiters)
#define OKC_UNRN 1      // q_len 8 loop unroll in the plain split-KV per-request kernel (b32 q8 sliding -0.5 us)
#define OKC_ADDRN 1     // OKC_ADDR in the per-request kernels too (few tiles per CTA: the hoisting does not pay)
#define OKC_OFF32 1     // 32-bit index math for qkv / workspace / caches (host-checked sizes)
#define OKC_UNR8 2      // q_len 8 flat loop unroll (2: the V^T buffer / stage parity become constants per copy; -4.5%)
#define OKC_RED4 1      // q_len 8 workspace merge with 16-byte atomics (lane-pair swaps)
#define OKC_SWAPHALF 0
#define OKC_LATESYNC 1  // with OKC_PK2 (flat): the V^T proxy fence and warpgroup barrier move from after the transpose to
                        // just before the PV issue (each warp runs its exponentials without waiting for the others' V^T)
#define OKC_LATESYNCN 1 // OKC_LATESYNC for the per-request q8 kernels (split PV): the V^T proxy fence and warpgroup barrier
                        // just before the first PV half instead of right after the transpose
#define OKC_QKFIRST 1   // per-request kernels (one tile stream): the tile's QK^T wgmma issued right after the stage barrier,
                        // before this thread's K/V copies for tile i + STAGES - 1 (they refill tile i-1's stage, which no
                        // wgmma of tile i reads), so the tensor core starts while the copy instructions issue
#define OKC_FPART 1     // q_len 1 flat grids (<= 32 requests: ballots): warp 0 computes this CTA's key range and segment list
                        // right after its prefix sums (no all-thread binary search, no serial scan by thread 0, one barrier
                        // less: v288 vf16 spent 1.18 us between the prefix sums and the segment list)
#define OKC_EARLYBAR 1  // flat producer mode: the first segment's stage barriers set up at kernel start (in the shadow of the
                        // seq_lens load) instead of after the partition (one init + CTA barrier off the critical path)
#define OKC_PTPF 1      // (with OKC_FPART) warp 0 prefetches the first segment's first STAGES tiles of page indices into L2
                        // as soon as the segment list is known (the producers' index loads then hit L2)
#define OKC_FPRO 0      // (debug) flat prologue stamps in dbg slots 40-44 (needs OKC_SEGDBG=1: stride 64)
#define FPRO_STAMP(k) do { if (OKC_FPRO && p.dbg) { long long* _dp = p.dbg + (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k); if (*_dp == 0) *_dp = gtime(); } } while (0)
#define OKC_COOPGUARD 1 // host: a cooperative (grid-barrier) launch only when the instance actually launched (ONE / SPEC
                        // builds have their own register counts) holds the whole grid, else plain split-KV; device: the
                        // grid barriers trap after 1 s instead of spinning forever (never a hang on any data or node)
__device__ __noinline__ void spin_fail() { __trap(); }   // (out of line: keeps the trap off the polling loop's code)
#define SPIN_T0 unsigned _spin_n = 0   /* (an iteration count: a %globaltimer read per poll slowed the coop barriers ~1%) */
#define SPIN_CHECK do { if (OKC_COOPGUARD && ++_spin_n > (1u << 24)) spin_fail(); } while (0)   /* (>= 2^24 global polls: seconds) */
#define OKC_ST1F 3      // q_len 1 flat kernel: pipeline stages (3 measured best: b16 full 93 -> 91.5 us vs 6)
#define OKC_STN 3       // per-request kernels: pipeline stages
#define OKC_UWARP 1
#define OKC_INEW 0      // q_len 8 flat loop: the new-row patch test as one compare (first such tile found per segment; measured slower)
#define OKC_ADDR 1      // q_len 8 loop: loop-carried stage / phase / descriptors / V^T buffer (fewer address ops per tile;
                        // slower before OKC_UWARP/UARGS (vector registers), -1% since (uniform registers))
#define OKC_STSM 0      // q_len 8 FP8 PV: V^T stores via stmatrix (2 per thread per tile instead of 8; measured ~1.5% slower)
#define OKC_STSMPR 1    // ... in the per-request kernels (where it wins)
#define OKC_TCHUNK 1    // per-request splits: whole 64-key tiles per CTA
#define OKC_EXPPOLY 0   // q_len 8 FP8 PV: how many of every 4 exponentials run on the FMA pipe (0..4; measured slower: issue-bound)
#define OKC_EXH8 0      // q_len 8 FP8 PV: exponentials as packed f16 pairs (experiment)
#define OKC_NOSYNC0 1   // flat q_len 8 FP8 PV: no warpgroup barrier at the start of each tile
#define OKC_LAZYMAX 1   // q_len 8 sm_90: no per-tile row-max shuffles (only for the rare offset move)
#define OKC_SENSE 0     // coop finalizes: sense-reversing barriers (no departure counter round trip at the end)
#define OKC_WSPLIT 500  // flat: per mille of the keys for the first half of the grid (500 = even)
#define OKC_F2 0        // q_len 8 flat: one CTA per SM, two streams claiming tiles per KV head (measured slower: one producer warpgroup per SM limits)
#define OKC_S2 0        // q_len 8 per-request kernels: two tile streams per CTA, one CTA per SM (measured slower)
#define OKC_PTR 0       // flat q_len 8: the producer warps build V^T (measured much slower: the producers stall on their copies)
#define OKC_PTRD 2      // OKC_PTR: tile y is transposed after the copies of tile y + OKC_PTRD are issued
#define OKC_XP_NOTR 0      // timing experiments only (wrong results): skip the V transpose
#define OKC_XP_NOFENCE 0   // timing experiments only: skip the proxy fence after the transpose
#define OKC_XP_NOEXP 0     // timing experiments only: P = scores (no exponentials)
#define OKC_CLDBG 0
#define OKC_SPINDBG 0
template <int L, bool F>
struct Cfg {
  // q_len 8 per-request kernels on sm_90 with FP8 PV: two tile streams per CTA (warps 8..15 take the odd tiles), one
  // CTA per SM -- half the tile latency chain for the latency-bound per-request grids
  static constexpr bool S2 = (L == 8) && !F && OKC_S2 && OKC_SM90 && PV8ON;
  // q_len 8 flat kernel on sm_90: one CTA per SM with two consumer streams; each KV head's two warpgroups claim
  // tiles from a shared counter, so the faster one takes more (two CTAs per SM do not progress equally)
  static constexpr bool F2 = (L == 8) && F && OKC_F2 && OKC_SM90 && PV8ON && OKC_PV8FLAT && OKC_QSS && !OKC_CONT && !OKC_PTR;
  static constexpr int NT = (L == 1) ? 128 : ((S2 || F2) ? 512 : 256);   // consumer threads per CTA
  // flat kernel on sm_90: one extra producer warp issues every K/V copy (warp specialization), so the
  // consumers never stall in cp.async issue; the stages are handed over with mbarriers
  static constexpr bool WS = F && OKC_SM90 && OKC_WS && (L == 1 || OKC_WS8);
  static constexpr int NP = WS ? ((L == 1) ? OKC_NP : OKC_NP8) : 0;   // producer threads
  static constexpr int NTX = NT + NP;                     // threads per CTA
  static constexpr int MINB = WS ? (F2 ? 1 : OKC_WSMINB) : (S2 ? 1 : 2);   // CTAs per SM the registers must allow
  // setmaxnreg split of the CTA's registers (launch: 65536 / (MINB * NTX), rounded down to 8)
  static constexpr int BASEREGS = (65536 / (MINB * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (MINB * NTX)) / 8 * 8;
  static constexpr int PREGS = OKC_PREGS > 0 ? OKC_PREGS : ((L == 1 && NP <= 128) ? 56 : 32);
  static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
                                   ? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
  // cp.async pipeline depth (64-key tiles): deep for the long flat runs, shallow (smaller shared memory,
  // more CTAs per SM, all clusters resident) for the per-request grids of sliding windows / one request
  static constexpr int STAGES = F ? ((L == 1) ? OKC_ST1F : (F2 ? 8 : OKC_ST8F)) : (S2 ? 6 : OKC_STN);
  // producer passes: NP/8 rows each must tile the 64-row tile exactly (else rows go missing and the consumers wait
  // forever on the stage barrier)
  static_assert(!WS || (NP % 8 == 0 && NP >= 8 && 64 % (NP >= 8 ? NP / 8 : 1) == 0),
                "producer threads must cover a tile in whole passes");
};
constexpr int TILE = 64;
constexpr int STAGES = 4;
constexpr int ROWB = 128;                    // bytes per tile row: 2 KV heads x 64
constexpr int STAGE_BYTES = TILE * ROWB;     // 8 KB per stage for K (same for V)
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr int MAXB = 512;               // flat partition: requests per call
constexpr int MAXSEG = 64;              // flat partition: segments per CTA

struct Params {
  const __nv_bfloat16* qkv;
  const int* seq_lens;
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const int* page_table;
  const float* k_scale;
  const float* v_scale;
  const float* inv_freq;
  __nv_bfloat16* out;
  float* ws_acc;
  float* ws_l;
  int* ws_cnt;
  int B, Hq, Hkv, P, max_pages, window, rope, n_splits, flat, nc;
  long long* dbg;      // optional per-CTA phase timestamps (globaltimer), null in normal runs
  int cs, ncl;          // cluster mode: cs CTAs per cluster (DSMEM reduction), ncl clusters per request
  float* scratch;       // sm_80 emulation of DSMEM (local testing only)
  int* bar;             // sm_80 emulation of the cluster barrier
  int ld_qkv, row_bytes;
  float scale_log2;   // sm_scale * qk_scale_factor * log2(e)
  int tma;              // sm_90: K/V rows by TMA (one 128-byte swizzled row per copy) instead of cp.async
  int coop;             // per-request grids that are all resident: every CTA finalizes a slice of the rows
  int lp;               // log2(page size)
  int lrb;              // log2(row bytes of a cache row: Hkv * 64)
  int off32;            // OKC_OFF32: both caches below 4 GB (32-bit cache offsets); else the 64-bit path
  int w0;               // flat grids, 2 CTAs per SM: key share of the first CTA on each SM (1024 = even)
  int resident;         // the host checked: the grid is exactly 2 CTAs per SM and all of them are resident
  unsigned ns_magic;    // OKC_MAGICDIV: ceil(2^32 / n_splits) (0: n_splits == 1)
  int unev;             // OKC_UNEV: per-request coop grid of one request with more splits than SMs: the SM count
  int pdlf;             // launched with programmatic dependent launch (OKC_PDLKV prologue order)
  CUtensorMap tk, tv;   // [rows, row_bytes] views of the K / V caches, 128x1-byte boxes, 128B swizzle
  CUtensorMap tpt;      // producer mode: the page table as one int32 vector, 64-entry boxes (zero past the end)
  const uint8_t* pf;    // L2 prefetch source (the pooler's weight stream), null = off
  unsigned pf_chunk;    // bytes per CTA
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes, bool pred) {
  // predicated copy (no branch): pred = 0 issues nothing, src_bytes = 0 zero-fills
  asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
               ::"r"(dst), "l"(src), "r"(src_bytes), "r"((int)pred));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

#define OKC_TMA 0
// ---- sm_90 TMA row loads tracked by one mbarrier per pipeline stage ----
__device__ __forceinline__ void mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
// unbounded wait for a phase (producer / consumer hand-off)
__device__ __forceinline__ void mbar_wait_full(uint64_t* bar, int parity) {
  asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
// the mbarrier receives one arrival when all of this thread's earlier cp.async copies have landed
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
// plain bulk copy global -> shared (16-byte aligned, multiple of 16 bytes), completion on an mbarrier
__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
// 16 zero bytes into shared memory through the same cp.async path (no global read)
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
// barrier over the NT consumer threads only (named barrier 1); __syncthreads when there is no producer
// barrier over one warpgroup (named barriers 3 and 4)
__device__ __forceinline__ void bar_sync_n(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive_n(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wgsync(int wg) {
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
}
template <bool WS, int NT>
__device__ __forceinline__ void csync() {
  if constexpr (WS) asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  else __syncthreads();
}

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
// two e4m3 (HIGH 16 bits of x) -> f16x2: ptxas folds the half select into F2FP's operand (.H1), no SHF
__device__ __forceinline__ uint32_t cvt2h(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
// two e4m3 (low 16 bits of x) -> f16x2 (low byte -> low half)
__device__ __forceinline__ uint32_t cvt2(uint32_t x) {
  uint32_t d;
  asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
// 2^lo, 2^hi as a packed f16 pair: the inputs rounded to f16 (|x| <= 8 here: error <= 2^-8), one MUFU op
__device__ __forceinline__ uint32_t ex2h2(float lo, float hi) {
  return pack_h2(ex2(lo), ex2(hi));
}
__device__ __forceinline__ float pr8(float x) {
  return x;
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
  return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}


__device__ __forceinline__ uint4 lds128(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint2 lds64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }

// V B-fragments for 16 keys starting at kb (rows kb+2tig, +1, +8, +9), head hk, dims 8g..8g+7.
__device__ __forceinline__ void load_v_frags(const uint8_t* V, int kb, int hk, int g, int tig, uint32_t* b0,
                                             uint32_t* b1) {
  const int ch = hk * 4 + (g >> 1), off = (g & 1) * 8;
  const int k0 = kb + 2 * tig;
  const uint2 v0 = lds64(V + k0 * ROWB + ((ch ^ (k0 & 7)) << 4) + off);
  const uint2 v1 = lds64(V + (k0 + 1) * ROWB + ((ch ^ ((k0 + 1) & 7)) << 4) + off);
  const uint2 v2 = lds64(V + (k0 + 8) * ROWB + ((ch ^ ((k0 + 8) & 7)) << 4) + off);
  const uint2 v3 = lds64(V + (k0 + 9) * ROWB + ((ch ^ ((k0 + 9) & 7)) << 4) + off);
  uint32_t x;
  x = prmt(v0.x, v1.x, 0x5140); b0[0] = cvt2(x); b0[1] = cvt2h(x);
  x = prmt(v0.x, v1.x, 0x7362); b0[2] = cvt2(x); b0[3] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x5140); b0[4] = cvt2(x); b0[5] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x7362); b0[6] = cvt2(x); b0[7] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x5140); b1[0] = cvt2(x); b1[1] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x7362); b1[2] = cvt2(x); b1[3] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x5140); b1[4] = cvt2(x); b1[5] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x7362); b1[6] = cvt2(x); b1[7] = cvt2h(x);
}

__device__ __forceinline__ void gpu_fence() {
  __threadfence();
}
__device__ __forceinline__ void red_f32(float* a, float x) {
  asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}

__device__ __forceinline__ long long gtime() {
  long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#define DBG(k)                                                                                      \
  if (OKC_DBGON && p.dbg && threadIdx.x == 0)                                                       \
    p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k)] = gtime();

__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
// four 8x8 b16 matrices from registers to shared memory (each lane gives one row address: lanes 8m..8m+7 the
// rows of matrix m; thread t holds row t/4, bytes 4(t%4)..4(t%4)+3 of each matrix)
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
}

// ---- per-warp phase profile of the main loops (diagnostic builds only: -DOKC_PROF=1) ----
#define PROF_INIT
#define PROF_MARK(k)
#define PROF_TILE
#define PROF_DUMP

// ---- sm_90 warpgroup MMA helpers ----
__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_fence() {
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_commit() {
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wgmma_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
// K-major, 128-byte swizzled shared-memory matrix descriptor (8-row groups 1024 bytes apart)
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
// D[64x64] (+)= A[64x32] (e4m3, registers) * B[64x32]^T (e4m3, shared memory descriptor)
__device__ __forceinline__ void wgmma_m64n64k32_e4m3(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(scale_d));
}
// D[64x64] (+)= A[64x32] (e4m3, shared memory descriptor) * B[64x32]^T (e4m3, shared memory descriptor)
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "l"(da), "l"(db), "r"(scale_d));
}
// the same with scale-d = 0 and write-only accumulators: the previous tile's (masked) scores do not feed this
// wgmma, so ptxas sees no non-wgmma definition of its accumulators inside the pipeline (warning C7515, which
// serializes every wgmma of the function)
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss_z(float* d, uint64_t da, uint64_t db) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "%32, %33, p, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
        "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
        "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "l"(da), "l"(db), "r"(0));
}
// K-major operand with 64-byte rows, 64B swizzle (8-row atoms of 512 bytes)
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
// D[64x72] += A[64x32] (e4m3, registers) * B[72x32]^T (e4m3, K-major shared memory): d = 32 + 4 accumulators
__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float* d, float* e, const uint32_t* a, uint64_t desc) {
  asm volatile(
      "{\n"
      "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
      "{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(e[0]), "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// floor(x / d) for 0 <= x < 2^24 and 1 <= d < 2^24 through the float reciprocal (one correction step):
// ~8 instructions instead of the ~20 of an integer division, which matters in once-per-launch (cold) code
__device__ __forceinline__ int fdiv_i(int x, int d) {
  // approximate reciprocal (MUFU.RCP, no IEEE slow-path call: the correction below absorbs its error)
  const float rd = __fdividef(1.f, __int2float_rn(d));
  int q = __float2int_rz(__int2float_rn(x) * rd);
  const int r = x - q * d;
  q += (r >= d) - (r < 0);
  return q;
}
// sigmoid for the output gate: 0.5 + 0.5 tanh(x / 2) with the hardware tanh (3 instructions; abs error ~2^-12,
// below the BF16 output's rounding) or exp + fast reciprocal
__device__ __forceinline__ float sigm(float x) {
  return __fdividef(1.f, 1.f + __expf(-x));
}
// Programmatic dependent launch (sm_90): wait for the preceding grid (the one writing qkv) before the first qkv read;
// let the next grid start its own prologue once the main loop is done. Both are no-ops for a plain launch.
__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch_dependents() {
  // (OKC_PDLLATE: no early trigger at the end of the tile loop -- the dependent kernel launches when this grid
  // exits; for decode_layer's chain A/B, no effect on standalone launches)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
// OKC_OFF32: 32-bit offsets for qkv, the workspace and the caches (the host checks the sizes): no 64-bit multiplies
// in the once-per-launch address math
typedef int ix_t;
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const Params& p, int64_t row, int col_bytes) {
  if (p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
  return base + row * p.row_bytes + col_bytes;
}
// `for (e = tid; e < N; e += NTH)` with a compile-time trip count: fully unrolled, the tail predicated (the
// once-executed prologue loops otherwise keep 3-4 branches each; a taken branch costs 60-100 cycles cold)
template <int N, int NTH, class F>
__device__ __forceinline__ void tfor(int tid, F&& f) {
#pragma unroll
  for (int e0 = 0; e0 < N; e0 += NTH) {
    const int e = e0 + tid;
    if ((N % NTH) == 0 || e < N) f(e);
  }
}
// four floats -> four e4m3 bytes (x0 in the low byte), saturating
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
// four f16 (two f16x2 words, low first) -> four e4m3 bytes (low byte first)
__device__ __forceinline__ uint32_t pack_e4m3x4(uint32_t h01, uint32_t h23) {
  __half2_raw a, b;
  a.x = (unsigned short)(h01 & 0xffffu); a.y = (unsigned short)(h01 >> 16);
  b.x = (unsigned short)(h23 & 0xffffu); b.y = (unsigned short)(h23 >> 16);
  const uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
  return (lo & 0xffffu) | (hi << 16);
}

__device__ __forceinline__ void red_v2(float* a, float x, float y) {
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(a), "f"(x), "f"(y) : "memory");
}

__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return v;
}
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  return v;
}
__device__ __forceinline__ float oct_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  return v;
}

// ---- thread-block clusters (sm_90: DSMEM; elsewhere emulated through global memory for testing) ----
__device__ __forceinline__ int cl_rank(const Params& p) {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return (int)r;
}
__device__ __forceinline__ void cl_sync(const Params& p, int phase) {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cl_done(const Params& p) {
}
// float4 at byte offset `off` of peer `rank`'s partial buffer (`local` = this CTA's copy)
__device__ __forceinline__ float4 cl_ld4(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
  uint32_t a = smem_u32(local + off_floats), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(r));
  return v;
}
__device__ __forceinline__ float cl_ld1(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
  uint32_t a = smem_u32(local + off_floats), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(r));
  return v;
}

template <int L, bool F>
struct Smem {
  uint8_t k[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint8_t v[Cfg<L, F>::STAGES * STAGE_BYTES];
  uint64_t mbar[8];   // TMA mode: one per stage (64 bytes keeps the members after it 16-byte aligned)
  uint64_t pbar[4];   // producer mode: page-index slots landed (TMA)
  int pgc;            // OKC_PGCONT: page-index fills issued in this CTA's earlier segments
  int dbgn;           // debug builds: progress-mark count
  int vidx;           // flat weighted partition: this CTA's slot (2 * SM + arrival rank), -1 = uniform
  alignas(128) int pidx[4][80];   // producer mode: page indices of upcoming tiles (16-byte aligned window)
  uint64_t full[8];   // producer mode: stage landed (32 producer lanes arrive as their copies complete)
  uint64_t empty[8];  // producer mode: stage consumed (one arrival per consumer warp)
  uint64_t vtf[2];    // OKC_PTR: V^T slot written by the producers (one arrival per producer thread)
  uint64_t vte[2];    // OKC_PTR: V^T slot read by both heads' PV wgmmas (one arrival per consumer warp)
  uint64_t qdone;     // OKC_PTR: consumers have read the q staging (S.kvq) and staged S.kn / S.vn
  int claim[2];       // Cfg::F2: next unclaimed tile per KV head
  int nxt[4][2];      // Cfg::F2: each warpgroup's next claimed tile (double buffered)
  int idx[2 * Cfg<L, F>::STAGES * TILE];
  // raw q rows of the block (bf16, prologue only) | L==8: the current tile's K and V in f16 (2 x 2 x 64 x 64)
  // L == 8: q staging (producer mode) before the loop, then the per-tile f16 V copy -- or, FP8 PV, per tile
  // (double buffer) and KV head, V^T as 72 rows (64 dims + 8 rows of ones for the row sums) x 64 keys (permuted to
  // the P register order), K-major with 64B swizzle: 4 x 4608 bytes
  alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : (OKC_PVW ? 32768 : (PV8ON ? ((Cfg<L, F>::S2 || Cfg<L, F>::F2) ? 36864 : 18432) : 16384))];
  // L == 8 with FP8 PV and OKC_QSS: the block's e4m3 queries per KV head (64 rows x 64 dims, K-major, 64B swizzle)
  alignas(1024) uint8_t q8s[(L == 8 && PV8ON && OKC_QSS && (!F || OKC_PV8FLAT)) ? 8192 : 16];
  __device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
  __nv_bfloat16 kvst[L * 4 * 64];   // raw k (2 heads) then v (2 heads) rows per token
  __nv_bfloat16 gst[L * 4 * 64];    // cluster mode: gate rows of this CTA's output slice (<= L*16/4 rows)
  uint8_t kn[L * ROWB];        // new keys of the block, [j][2 heads x 64] e4m3
  uint8_t vn[L * ROWB];
  float cs[L * 32];
  float sn[L * 32];
  float ifreq[32];          // RoPE inverse frequencies (staged with cp.async)
  float scl[4];             // k_scale, v_scale
  long long cloc[L];        // cache rows of the block's tokens
  int flag;
  int sense;          // OKC_SENSE2: the cooperative barrier's flag, read early (prologue) with the constants
  int cum[F ? MAXB + 1 : 1];
  int seg[F ? MAXSEG : 1][3];
  int nseg;
  int fcs, fce;             // OKC_FPART: this CTA's key range (warp 0 -> everyone)
  // flat dynamic chunks (OKC_DYN): the producer's segment list of its current chunk, and a queue that hands the
  // segments (request, first key, end key, copy; request -1 = done) to the consumers
  int pseg[F ? MAXSEG : 1][3];
  int pnseg, pchunk;
  int dq[F ? 16 : 1][4];
  uint64_t dqf[F ? 16 : 1];
  uint64_t dqe[F ? 16 : 1];
};

// Cluster mode, several clusters per request (Params::ncl > 1): add this CTA's reduced slice into the global
// workspace; the last cluster to arrive sums the copies back into RB/RL and finalizes. Out of line: no scored shape
// uses it, and keeping it out of the one-cluster epilogue keeps that code contiguous (cold instruction fetch).
template <int L, typename SM>
__device__ __noinline__ bool cluster_multi(const Params& p, SM& S, const int CS, const int rank, const int RPC,
                                           const int row0, const int bp, float* RB, float* RL) {
  constexpr int NT = Cfg<L, false>::NT;
  const int tid = threadIdx.x;
  bool fin = true;
    const int clu = fdiv_i(blockIdx.x, CS);
    const int copy = clu - fdiv_i(clu, p.nc) * p.nc;
    for (int e = tid; e < RPC * 16; e += NT) {
      const int row = row0 + (e >> 4);
      float* acc = p.ws_acc + ((ix_t)(bp * p.nc + copy) * L * 16 + row) * 64 + (e & 15) * 4;
      const float4 a = *reinterpret_cast<const float4*>(&RB[e * 4]);
      red_v4(acc, a.x, a.y, a.z, a.w);
    }
    for (int e = tid; e < RPC; e += NT) red_f32(p.ws_l + (bp * p.nc + copy) * L * 16 + row0 + e, RL[e]);
    __threadfence();
    __syncthreads();
    if (tid == 0) {
      // every cluster of the request arrives (empty ones with zero partials)
      const int old = atomicAdd(p.ws_cnt + bp * CS + rank, 1);
      S.flag = (old == p.ncl - 1);
    }
    __syncthreads();
    fin = S.flag;
    if (fin) {
      __threadfence();
      for (int e = tid; e < RPC * 16; e += NT) {
        const int row = row0 + (e >> 4);
        constexpr int NCM = 4;
        float4 v[NCM];
#pragma unroll
        for (int c = 0; c < NCM; ++c)
          if (c < p.nc) v[c] = __ldcg(reinterpret_cast<const float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4));
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int c = 0; c < NCM; ++c) {
          if (c < p.nc) {
            a.x += v[c].x; a.y += v[c].y; a.z += v[c].z; a.w += v[c].w;
            *reinterpret_cast<float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
        *reinterpret_cast<float4*>(&RB[e * 4]) = a;
      }
      for (int e = tid; e < RPC; e += NT) {
        float a = 0.f;
        for (int c = 0; c < p.nc; ++c) {
          float* lw = p.ws_l + (bp * p.nc + c) * L * 16 + row0 + e;
          a += __ldcg(lw);
          *lw = 0.f;
        }
        RL[e] = a;
      }
      if (tid == 0) p.ws_cnt[bp * CS + rank] = 0;
      __syncthreads();
    }
  return fin;
}

// Cluster mode epilogue. Every CTA of the cluster has written its rescaled partial (PB: [L*16][64] o * 2^m,
// PL: [L*16] l * 2^m) into its own shared memory. CTA `rank` sums rows [rank*RPC, (rank+1)*RPC) over the
// cluster through DSMEM, then either finalizes them (one cluster per request) or accumulates them into the
// global workspace, where the last cluster to arrive for this slice finalizes.
template <int L, typename SM>
__device__ __forceinline__ void cluster_finish(const Params& p, SM& S, const int b, const int pair,
                                               const int n_keys, const int chunk) {
  constexpr int NT = Cfg<L, false>::NT;
  constexpr int STAGES = Cfg<L, false>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  const int tid = threadIdx.x;
  const int CS = p.cs, rank = cl_rank(p);
  const int RPC = fdiv_i(L * 16, CS);
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  // S.k and S.v are adjacent: PB [L*16*64] | PL [L*16, padded to 1024] | RB [RPC*64] | RL [RPC]
  float* PB = reinterpret_cast<float*>(S.k);
  float* PL = PB + L * 16 * 64;
  float* RB = PL + 1024;
  float* RL = RB + RPC * 64;
  constexpr int REGION = L * 16 * 64 + 1024;   // emulation: per-CTA scratch floats (PB, then PL at +L*16*64)
  if (OKC_CLDBG) DBG(7);
  cl_sync(p, 1);
  DBG(4);
  long long dbgc0 = 0;
  if (OKC_CLDBG) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc0));
  const int row0 = rank * RPC;
  if constexpr (L == 1) {   // compact reduction (this code runs once per launch from a cold instruction cache, so it is kept short):
      // (row, slot) items -- 16 float4 slots of o and one for l -- times the CS peers; CS consecutive lanes load
      // one item from every peer and sum it with shuffles. Two items per thread per pass keep loads in flight.
    const int TOT0 = RPC * 17 * CS;
    const int lcs = 31 - __clz(CS);
#pragma unroll 1
    for (int rep2 = (OKC_CLDBG == 2 ? 0 : 1); rep2 < 2; ++rep2) {
    int TOT = TOT0;
    if (rep2 == 0) asm volatile("mov.u32 %0, 0;" : "=r"(TOT));   // dry pass: same code, no work
    if (OKC_CLDBG == 2 && rep2 == 1) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc0));
    for (int k0 = 0; k0 < (rep2 == 0 ? 2 * NT : TOT); k0 += 2 * NT) {   // warp-uniform trip count
      float4 v[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int k = k0 + u * NT + tid;
        const int item = k >> lcs, q = k & (CS - 1);
        const int rl = item / 17, slot = item - rl * 17;
        v[u] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (k < TOT) {
          if (slot < 16) v[u] = cl_ld4(p, PB, q, (row0 + rl) * 64 + slot * 4, REGION);
          else v[u].x = cl_ld1(p, PL, q, row0 + rl, REGION);
        }
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        for (int off = 1; off < CS; off <<= 1) {
          v[u].x += __shfl_xor_sync(0xffffffffu, v[u].x, off);
          v[u].y += __shfl_xor_sync(0xffffffffu, v[u].y, off);
          v[u].z += __shfl_xor_sync(0xffffffffu, v[u].z, off);
          v[u].w += __shfl_xor_sync(0xffffffffu, v[u].w, off);
        }
        const int k = k0 + u * NT + tid;
        const int item = k >> lcs, q = k & (CS - 1);
        const int rl = item / 17, slot = item - rl * 17;
        if (k < TOT && q == 0) {
          if (slot < 16) *reinterpret_cast<float4*>(&RB[(rl * 16 + slot) * 4]) = v[u];
          else RL[rl] = v[u].x;
        }
      }
    }
    }
  } else
  {
  constexpr int CSMAX = 16;
  // compact: peers in groups of 4 (one loop body, warm after its first pass: this code runs once per launch)
  for (int e = tid; e < RPC * 16; e += NT) {
    const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
    const bool lrow = (e & 15) == 0;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    float la = 0.f;
#pragma unroll 1
    for (int q0 = 0; q0 < CS; q0 += 4) {
      float4 v[4];
      float lv[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        v[u] = cl_ld4(p, PB, q0 + u, off, REGION);
        lv[u] = lrow ? cl_ld1(p, PL, q0 + u, row0 + (e >> 4), REGION) : 0.f;
      }
#pragma unroll
      for (int u = 0; u < 4; ++u) { a.x += v[u].x; a.y += v[u].y; a.z += v[u].z; a.w += v[u].w; la += lv[u]; }
    }
    *reinterpret_cast<float4*>(&RB[e * 4]) = a;
    if (lrow) RL[e >> 4] = la;
  }
  if (false)
  for (int e = tid; e < RPC * 16; e += NT) {
    const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
    const bool lrow = (e & 15) == 0;   // the row's first thread also sums the row's l (same DSMEM round)
    float4 v[CSMAX];
    float lv[CSMAX];
#pragma unroll
    for (int q = 0; q < CSMAX; ++q) {   // all peers' loads in flight at once
      if (q < CS) {
        v[q] = cl_ld4(p, PB, q, off, REGION);
        lv[q] = lrow ? cl_ld1(p, PL, q, row0 + (e >> 4), REGION) : 0.f;
      }
    }
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    float la = 0.f;
#pragma unroll
    for (int q = 0; q < CSMAX; ++q)
      if (q < CS) { a.x += v[q].x; a.y += v[q].y; a.z += v[q].z; a.w += v[q].w; la += lv[q]; }
    *reinterpret_cast<float4*>(&RB[e * 4]) = a;
    if (lrow) RL[e >> 4] = la;
  }
  }
  if (OKC_CLDBG) {
    long long c1;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1));
    if (p.dbg && threadIdx.x == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 11] = c1 - dbgc0;
  }
  if (OKC_CLDBG) DBG(8);
  DBG(14);
  cl_sync(p, 2);   // peers are done reading this CTA's partial
  cl_done(p);
  DBG(6);

  bool fin = true;
  if (OKC_CLDBG) DBG(9);
  if (p.ncl > 1) {
    fin = cluster_multi<L>(p, S, CS, rank, RPC, row0, bp, RB, RL);
  }
  if (fin) {
    // rmsnorm * sigmoid(gate) for the slice: 16 threads per row, 4 dims each
    if (OKC_CLDBG) DBG(10);
    long long dbgc2 = 0;
    if (OKC_CLDBG) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc2));
    const float vscale = S.scl[1];
    for (int eb = tid - (tid & 31); eb < RPC * 16; eb += NT) {   // warp-uniform trip count (shuffles below)
      const int e = eb + (tid & 31);
      const bool act = e < RPC * 16;
      const int rl = act ? (e >> 4) : 0, c4 = e & 15;
      const int row = row0 + rl;
      const int j = row >> 4, hh = row & 15;
      const float lsum = act ? RL[rl] : 0.f;
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      const float4 a = act ? *reinterpret_cast<const float4*>(&RB[e * 4]) : make_float4(0.f, 0.f, 0.f, 0.f);
      float y[4] = {pr8(a.x * inv), pr8(a.y * inv), pr8(a.z * inv), pr8(a.w * inv)};
      float ss = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const uint2 graw = *reinterpret_cast<const uint2*>(&S.gst[rl * 64 + c4 * 4]);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint2 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const float2 gt = __bfloat1622float2(g2[k]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * k] * rn * s0, y[2 * k + 1] * rn * s1);
        ow[k] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (act) *reinterpret_cast<uint2*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + c4 * 4) = ov;
    }
    if (OKC_CLDBG) {
      long long c3;
      asm volatile("mov.u64 %0, %%clock64;" : "=l"(c3));
      if (p.dbg && threadIdx.x == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 15] = c3 - dbgc2;
    }
    DBG(5);
  }
}

// Gate rows of this CTA's cluster slice -> S.gst (cp.async, in the caller's commit group)
template <int L, typename SM>
__device__ __forceinline__ void cluster_stage_gate(const Params& p, SM& S, const int b, const int pair) {
  constexpr int NT = Cfg<L, false>::NT;
  constexpr int STAGES = Cfg<L, false>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  const int RPC = fdiv_i(L * 16, p.cs), row0 = cl_rank(p) * RPC;
  for (int e = threadIdx.x; e < RPC * 8; e += NT) {
    const int rl = e >> 3, ch = e & 7;
    const int row = row0 + rl, j = row >> 4, hh = row & 15;
    cp_async16(smem_u32(&S.gst[rl * 64 + ch * 8]),
               p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + ch * 8, 16);
  }
}

// One (request b, KV pair) segment [start, end) of the request's key positions.
// Sum the nc workspace copies of one (row, 8-dim part) of request-pair bp, token j, head hh, and zero them. Copies in
// groups of 4 (loads of a group in flight together): one compact loop body, since this runs once per launch from a
// cold instruction cache (an 8-way unrolled version cost ~2x the instructions).
template <int L>
__device__ __forceinline__ void sum_copies(const Params& p, const int bp, const int j, const int hh, const int part,
                                           const bool act, float (&y)[8], float& lsum) {
  if (OKC_SC1 && p.nc == 1) {   // one copy (the common case): no copy loop, no per-copy branches (scout's census)
    if (act) {
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      const float4 xa = __ldcg(reinterpret_cast<const float4*>(acc));
      const float4 xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      const float lc = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
      y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
      lsum += lc;
      *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
      *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
    }
    return;
  }
  if (OKC_SC8 && p.nc == 8) {   // eight copies (the one-request q_len 8 plan): every copy's loads in one round trip
    if (act) {                   // (the rolled 4-copy loop below took two dependent L2 round trips)
      float4 xa[8], xb[8];
      float lc[8];
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
        xa[c] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[c] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[c] = __ldcg(p.ws_l + ((bp * 8 + c) * L + j) * 16 + hh);
      }
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
        y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
        lsum += lc[c];
        float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[((bp * 8 + c) * L + j) * 16 + hh] = 0.f;
      }
    }
    return;
  }
#pragma unroll 1
  for (int c0 = 0; c0 < p.nc; c0 += 4) {
    float4 xa[4], xb[4];
    float lc[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c = c0 + u;
      xa[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      xb[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      lc[u] = 0.f;
      if (act && c < p.nc) {
        const float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
        xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
        xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
        lc[u] = __ldcg(p.ws_l + ((bp * p.nc + c) * L + j) * 16 + hh);
      }
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int c = c0 + u;
      if (act && c < p.nc) {
        y[0] += xa[u].x; y[1] += xa[u].y; y[2] += xa[u].z; y[3] += xa[u].w;
        y[4] += xb[u].x; y[5] += xb[u].y; y[6] += xb[u].z; y[7] += xb[u].w;
        lsum += lc[u];
        float* acc = p.ws_acc + ((ix_t)((bp * p.nc + c) * L + j) * 16 + hh) * 64 + part * 8;
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[((bp * p.nc + c) * L + j) * 16 + hh] = 0.f;
      }
    }
  }
}

// Last-CTA finalize of a request with one workspace copy: sum, normalize, rmsnorm * sigmoid(gate), store,
// reset the workspace. Not inlined, so a dry call early in the kernel (dry = 1: same instructions, stores off)
// pulls its code into the SM's instruction cache: this runs once per launch and is otherwise fetched cold.
template <int L, int NT>
__device__ __forceinline__ void fin_nc1(const Params& p, const int b, const int pair, const int bp, const float vscale,
                                     const int dry) {
  const int tid = threadIdx.x;
  // loads of a group of passes first (one L2 round trip per group), then math and stores; groups of 2 passes in a
  // rolled loop (this runs once per launch from a cold instruction cache: q_len 8 has 4 passes)
  constexpr int PASSES = L * 16 / (NT / 8);
  constexpr int GP = PASSES >= 2 ? 2 : 1;
  const int part = tid & 7;
#pragma unroll 1
  for (int p0 = 0; p0 < PASSES; p0 += GP) {
    float4 xa[GP], xb[GP];
    float lc[GP];
    uint4 graw[GP];
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      const float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
      xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      lc[u] = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      graw[u] = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
    }
#pragma unroll
    for (int u = 0; u < GP; ++u) {
      const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
      const int j = rr >> 4, hh = rr & 15;
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      if (!dry) {
        *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
        *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
        if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
      }
      const float inv = lc[u] > 0.f ? __fdividef(vscale, lc[u]) : 0.f;
      float y[8] = {pr8(xa[u].x * inv), pr8(xa[u].y * inv), pr8(xa[u].z * inv), pr8(xa[u].w * inv),
                    pr8(xb[u].x * inv), pr8(xb[u].y * inv), pr8(xb[u].z * inv), pr8(xb[u].w * inv)};
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += y[e] * y[e];
      ss = oct_sum(ss);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw[u]);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (!dry) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
}

// OKC_PATCHNI: the q_len 8 flat loop's rare new-row patch as a call, so ptxas cannot hoist its bounds math into the
// common path of every tile
template <int L, int NT, bool PTR, class SM>
__device__ __noinline__ bool ws_patch_ni(SM* Sp, int i, int st, int start, int seq, int end, int tid) {
  SM& S = *Sp;
  const int t0 = start + i * TILE;
  const int lo = max(t0, seq), hi = min(t0 + TILE, end);
  if (lo < hi) {
    for (int e = tid; e < (hi - lo) * 8; e += NT) {
      const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
      const int sw = ((c ^ (r & 7)) << 4);
      *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
      if constexpr (!PTR)
        *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
    }
    if (L == 8) fence_proxy_async();
  }
  return lo < hi;
}

template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT>& S, const int b_, const int pair_, const bool first,
                                        const int start_, const int end_, const int seq_, const int n_keys_,
                                        const int copy_, const int chunk_, const int tb_ = 0, const int seq_real_ = 0,
                                        const bool skip_init_ = false) {
  // (returns false only in the OKC_SPEC builds, when the speculated length missed: nothing global was written yet and
  // the caller re-runs the segment with the real length)
  // per-segment values as lane-0 broadcasts (OKC_UARGS): provably warp-uniform, so ptxas keeps the address math
  // derived from them in uniform registers (they come from shared memory or per-CTA math, uniform but unproven)
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
  const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
  const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
  // tb: tiles this CTA's pipeline has already run (flat producer mode: the stage ring and its mbarrier phases
  // continue across segments, so the producer runs ahead into the next segment instead of draining)
  // MODE: the per-request (non-flat) kernel is built once per launch mode, so each build carries only its own
  // epilogue (once-per-launch code runs from a cold instruction cache): 1 plain split-KV, 2 clusters,
  // 3 cooperative; 0 = decided at run time (flat kernels)
  // OKC_ONE: MODE | 4 = a build for grids whose every split holds at most one tile (the host checks): the tile loop,
  // the in-loop copies and the first-tile tests fold at compile time (scout's once-path census, s1 / vs1)
  constexpr bool ONE = !FLAT && (MODE & 4) != 0;
  const bool M_CL = !FLAT && ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2);
  const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr bool CONT = FLAT && Cfg<L, FLAT>::WS && OKC_CONT;
  // flat q_len 8 with FP8 PV: the producer warps (idle most of the time) build each tile's V^T for the PV wgmma
  constexpr bool PTR = (L == 8) && FLAT && Cfg<L, FLAT>::WS && OKC_PTR && PV8ON && OKC_PV8FLAT && OKC_QSS && !OKC_CONT;
  constexpr int IDX_SLOTS = 2 * STAGES;
  constexpr bool WS = Cfg<L, FLAT>::WS;
  // (OKC_UWARP: the warp index as a lane-0 broadcast, so ptxas can prove it warp-uniform and keep the addresses
  // derived from it (KV head, descriptors, buffers) in uniform registers; CUTLASS's canonical_warp_idx_sync idiom)
  const int tid = threadIdx.x, lane = tid & 31, warp = OKC_UWARP ? __shfl_sync(0xffffffffu, tid >> 5, 0) : tid >> 5;
  const int g = lane >> 2, tig = lane & 3;
  const int split = first ? 0 : 1;
  const int pairs = p.Hkv >> 1;
  const int bp = b * pairs + pair;
  const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE;   // (ONE: a CTA without keys returned earlier)

  if constexpr (WS) {
    constexpr int NP = Cfg<L, FLAT>::NP;
    constexpr int PR = NP / 8;            // rows per producer pass
    constexpr int PK = TILE / PR;         // passes per tile
    if (!CONT && !skip_init_) {   // (OKC_EARLYBAR: the first segment's barriers were set up at kernel start)
      if (ROLE == 2 && tid == 0) {   // fresh phases for this segment (the previous one ended with every stage consumed)
        for (int st = 0; st < STAGES; ++st) {
          mbar_init_n(&S.full[st], NP);
          mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? NT : NT / 32));   // F2: one warpgroup per head takes each tile
        }
        if constexpr (PTR) {
          for (int k = 0; k < 2; ++k) {
            mbar_init_n(&S.vtf[k], NP);
            mbar_init_n(&S.vte[k], NT / 32);
          }
          mbar_init_n(&S.qdone, NT / 32);
        }
        mbar_fence_init();
      }
      __syncthreads();
    }
    if constexpr (ROLE == 1) {
      // ---- producer threads: 16-byte chunk (q & 7) of rows (q >> 3) + PR*k; the cache rows of every tile,
      // zeros past the range; the block's own new keys are patched in by the consumers
      const int q = tid - NT;
      if (q == 0) FPRO_STAMP(42);
      const int ch = q & 7, r0 = q >> 3;
      const int* ptr = p.page_table + (ix_t)b * p.max_pages;
      const int cache_end = min(end, seq);
      int pg[PK];
      static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
      const bool pfast = OKC_OFF32 && p.off32 && p.lp == 0;
      const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
      const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
      // OKC_TMAPG: page indices by TMA (q_len 1 flat only: f16 -2.4%, f32 -1.7%; the q_len 8 flat kernel lost ~0.7%)
      constexpr bool TMAPG_ON = OKC_TMAPG && (L == 1 || OKC_TMAPG8);
      // page indices by TMA: one 64-entry box per tile, PD tiles ahead, PS slots, producer barrier per tile
      constexpr int PS = 4, PD = 3;
      int pgb = 0;   // OKC_PGCONT: fills issued by earlier segments (slot / phase base)
      if constexpr (TMAPG_ON) {
        if constexpr (OKC_PGCONT) {
          pgb = S.pgc;
        } else {
          if (q == 0) {
            for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
            mbar_fence_init();
          }
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
        }
      }
      // the 16-byte aligned window holding the tile's page indices; reads stay inside the table's allocation
      // (CUDA allocations are 256-byte aligned and sized in larger multiples than 16 bytes)
      const long long pt_total = (long long)p.B * p.max_pages;
      const long long pt_lim = (pt_total + 3) & ~3LL;
      auto fetch_pages = [&](int x) {
        if (q == 0 && x < ntiles) {
          const int slot = (pgb + x) % PS;
          const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> p.lp);
          const long long w0 = e0 & ~3LL;
          const long long w1 = min(pt_lim, (e0 + 64 + 3) & ~3LL);
          const int bytes = (int)(w1 - w0) * 4;
          mbar_expect_tx(&S.pbar[slot], bytes);
          bulk_load(&S.pidx[slot][0], p.page_table + w0, bytes, &S.pbar[slot]);
        }
      };
      if constexpr (TMAPG_ON) {
        for (int x = 0; x < PD; ++x) fetch_pages(x);
      }
      auto load_pages_t = [&](int x, int* dst) {
        const int slot = (pgb + x) % PS;
        mbar_wait_full(&S.pbar[slot], ((pgb + x) / PS) & 1);
        const int fp = (start + x * TILE) >> p.lp;
        const int dl = (int)(((long long)b * p.max_pages + fp) & 3);   // window offset of the first page
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (pos < cache_end) ? S.pidx[slot][(pos >> p.lp) - fp + dl] : 0;
        }
      };
      auto load_pages = [&](int x, int* dst) {
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int pos = start + x * TILE + r0 + PR * k;
          dst[k] = (x < ntiles && pos < cache_end) ? __ldg(ptr + (pos >> p.lp)) : 0;
        }
      };
      if constexpr (!TMAPG_ON) load_pages(0, pg);
      if (OKC_FPRO >= 2 && q == 0) {   // (debug) when the first tile's page indices have landed
        asm volatile("" :: "r"(pg[0]), "r"(pg[PK - 1]));
        volatile int sink = pg[0] + pg[PK - 1];
        (void)sink;
        FPRO_STAMP(45);
      }
      // OKC_PTR: tile y's V (both KV heads) -> V^T slot y & 1 (72 x 64 per head: 64 dims + 8 rows of e4m3 ones for the
      // row sums, keys permuted to the P register order, K-major, 64B swizzle), the layout the PV wgmma reads
      auto ptr_transpose = [&](int y) {
        if constexpr (PTR) {
          const int sty = (tb + y) % STAGES;
          if (y == 0) {   // the q staging in S.kvq is read and S.kn / S.vn are staged: write the ones rows
            mbar_wait_full(&S.qdone, 0);
            for (int e = q; e < 4 * 32; e += NP)
              *reinterpret_cast<uint4*>(S.kvq + (e >> 5) * 4608 + 4096 + (e & 31) * 16) =
                  make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
          }
          mbar_wait_full(&S.full[sty], ((tb + y) / STAGES) & 1);   // tile y landed
          const int t0 = start + y * TILE;
          const int nlo = max(t0, seq), nhi = min(t0 + TILE, end);
          if (nlo < nhi) {   // the block's own new values (the consumers patch the new keys)
            for (int e = q; e < (nhi - nlo) * 8; e += NP) {
              const int pos = nlo + (e >> 3), c = e & 7, r = pos - t0;
              *reinterpret_cast<uint4*>(S.v + sty * STAGE_BYTES + r * ROWB + ((c ^ (r & 7)) << 4)) =
                  *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
            }
            asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
          }
          if (y >= 2) mbar_wait_full(&S.vte[y & 1], ((y >> 1) - 1) & 1);   // PV of tile y - 2 done with the slot
          const int pl = q & 31, pw = (q >> 5) & 3, pvq = pl & 3, pvw = pl >> 2;
          const uint32_t s0 = (pvw >= 4) ? 0x7531u : 0x6420u, s1 = (pvw >= 4) ? 0x6420u : 0x7531u;
          const int pr0 = (pvw >= 4) ? 1 : 0;
          const uint32_t o0 = 128 * pvw + ((pw ^ (pvw & 3)) << 4) + 4 * pvq + 64 * pr0;
          const uint32_t o1 = 128 * pvw + ((pw ^ (pvw & 3)) << 4) + 4 * pvq + 64 * (1 - pr0);
          const int pkey = 16 * pw + 8 * ((pl >> 3) & 1) + (pl & 7);
          const uint32_t vsrc = smem_u32(S.v + sty * STAGE_BYTES) + pkey * ROWB;
          uint8_t* vt = S.kvq + (y & 1) * 2 * 4608;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
              uint32_t r0, r1, r2, r3;
              ldsm_x4_t(vsrc + (((4 * h + 2 * u + ((pl >> 3) >> 1)) ^ (pl & 7)) << 4), r0, r1, r2, r3);
#pragma unroll
              for (int g2 = 0; g2 < 2; ++g2) {
                const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
                *reinterpret_cast<uint32_t*>(vt + h * 4608 + o0 + 1024 * (2 * u + g2)) = prmt(R0, R1, s0);
                *reinterpret_cast<uint32_t*>(vt + h * 4608 + o1 + 1024 * (2 * u + g2)) = prmt(R0, R1, s1);
              }
            }
          }
          fence_proxy_async();   // V^T written with st.shared, read by the PV wgmma
          mbar_arrive(&S.vtf[y & 1]);
        }
      };
      PROF_INIT
      for (int x = 0; x < ntiles; ++x) {
        const int st = (tb + x) % STAGES;
        int pgn[PK];
        if constexpr (TMAPG_ON) {
          fetch_pages(x + PD);
          load_pages_t(x, pg);
        } else {
          load_pages(x + 1, pgn);   // in flight while this tile's copies issue
        }
        PROF_MARK(2);
        if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
        PROF_MARK(0);
        if (x == 0 && q == 0) FPRO_STAMP(46);
        const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
        // common tiles (every row cached, page size 1, caches below 4 GB): one shift-add per row, no per-row
        // branches (the producer's instructions take issue slots from the consumers on the same SMSPs)
        if (pfast && start + x * TILE + TILE <= cache_end) {
#pragma unroll
          for (int k = 0; k < PK; ++k) {
            const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
            cp_async16(kb + pso + k * (PR * ROWB), p.k_cache + off, 16);
            cp_async16(vb + pso + k * (PR * ROWB), p.v_cache + off, 16);
          }
        } else
#pragma unroll
        for (int k = 0; k < PK; ++k) {
          const int r = r0 + PR * k;
          const int pos = start + x * TILE + r;
          const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
          if (pos < cache_end) {
            if (p.off32) {   // caches below 4 GB: 32-bit offsets (uniform branch)
              const uint32_t off = ((((uint32_t)pg[k] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + ch * 16);
              cp_async16(kb + so, p.k_cache + off, 16);
              cp_async16(vb + so, p.v_cache + off, 16);
            } else
            {
              const int64_t off = (((int64_t)pg[k] << p.lp) + (pos & (p.P - 1))) * p.row_bytes + pair * 128 + ch * 16;
              cp_async16(kb + so, p.k_cache + off, 16);
              cp_async16(vb + so, p.v_cache + off, 16);
            }
          } else if (pos >= end) {
            cp_async16_zero(kb + so, p.k_cache);
            cp_async16_zero(vb + so, p.v_cache);
          }
        }
        cp_async_mbar_arrive(&S.full[st]);
        if (x == 0 && q == 0) FPRO_STAMP(43);
        if constexpr (PTR) {
          if (x >= OKC_PTRD) ptr_transpose(x - OKC_PTRD);
        }
        PROF_MARK(1);
        PROF_TILE;
        if constexpr (TMAPG_ON) {
          asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");   // slot x % PS is free for tile x + PS
        } else {
#pragma unroll
          for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
        }
      }
      if constexpr (PTR) {
        for (int y = max(0, ntiles - OKC_PTRD); y < ntiles; ++y) ptr_transpose(y);
      }
      if constexpr (TMAPG_ON && OKC_PGCONT) {   // every producer read pgb at the segment start (tile barriers since)
        if (q == 0) S.pgc = pgb + ntiles;
      }
      PROF_DUMP;
      if constexpr (!CONT) {
        cp_wait<0>();
        __syncthreads();   // matches the consumers' end-of-segment barrier
      }
      return true;
    }
  }
  if constexpr (ROLE != 1) {

  const int prow = tid >> 1, phalf = tid & 1;
  const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
  const int part = tid & 7;

  // ---- producer helpers ----
  // K/V: thread -> 16-byte chunk (tid & 7) of rows (tid >> 3) + 16*k: a warp copies 4 whole 128-byte rows.
  // New-token rows come from S.kn / S.vn; rows past the range are zeroed.
  const int cchunk = tid & 7, crow0 = tid >> 3;
  constexpr int RPP = NT / 8;   // rows per pass
  auto issue_kv = [&](int x, bool with_new) {
    const int st = x % STAGES;
    const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
    bool generic = false;   // st.shared into a K stage: the wgmma (async proxy) needs a proxy fence
    // OKC_PFASTPR: every row of the tile cached (pos < min(end, seq)), page size 1, caches below 4 GB: one shift-add
    // per row, no per-row branches (the per-request issue runs from a cold instruction cache, mostly once)
    if (with_new && p.off32 && p.lp == 0 && start + x * TILE + TILE <= min(end, seq)) {   // (in-loop issues only: the
      // prologue's cold copy of the tile-0 issue stays the plain one, s1 measured +1.5% with it)
      const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
        const uint32_t off = ((uint32_t)idxs[r] << p.lrb) + col;
        cp_async16(kst + so, p.k_cache + off, 16);
        cp_async16(vst + so, p.v_cache + off, 16);
      }
      return;
    }
#pragma unroll
    for (int k = 0; k < TILE / RPP; ++k) {
      const int r = crow0 + RPP * k;
      const int pos = start + x * TILE + r;
      const int sw = ((cchunk ^ (r & 7)) << 4);
      uint8_t* dk = S.k + st * STAGE_BYTES + r * ROWB + sw;
      uint8_t* dv = S.v + st * STAGE_BYTES + r * ROWB + sw;
      if (pos < end && pos < seq) {
        if (p.off32) {   // caches below 4 GB: 32-bit offsets (uniform branch)
          const uint32_t off = ((((uint32_t)idxs[r] << p.lp) + (uint32_t)(pos & (p.P - 1))) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        } else
        {
          const int64_t row = ((int64_t)idxs[r] << p.lp) + (pos & (p.P - 1));
          const int64_t off = row * p.row_bytes + pair * 128 + cchunk * 16;
          cp_async16(smem_u32(dk), p.k_cache + off, 16);
          cp_async16(smem_u32(dv), p.v_cache + off, 16);
        }
      } else if (pos < end) {
        if (with_new) {
          *reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
          *reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
          generic = true;
        }
      } else {   // past the range: masked out of S; V must be finite (P = 0 times V)
        *reinterpret_cast<uint4*>(dk) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(dv) = make_uint4(0, 0, 0, 0);
      }
    }
    if (L == 8 && generic) fence_proxy_async();
  };
  auto issue_idx = [&](int y) {
    if (phalf == 0 && prow < TILE && y < ntiles) {
      const int pos = start + y * TILE + prow;
      if (pos < end && pos < seq) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), pt_row + (pos >> p.lp));
    }
  };
  // producer mode: wait for stage `st` (tile i) and write the block's own new keys / values into it
  auto ws_patch = [&](int i, int st) {   // the block's own new rows (positions >= seq) into tile i's stage
    const int t0 = start + i * TILE;
    const int lo = max(t0, seq), hi = min(t0 + TILE, end);
    if (lo < hi) {   // same for every consumer thread
      for (int e = tid; e < (hi - lo) * 8; e += NT) {
        const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
        const int sw = ((c ^ (r & 7)) << 4);
        *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
        if constexpr (!PTR)
          *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
      }
      if (L == 8) fence_proxy_async();
    }
    return lo < hi;
  };
  auto ws_acquire = [&](int i, int st) {
    mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
    const int t0 = start + i * TILE;
    const int lo = max(t0, seq), hi = min(t0 + TILE, end);
    if (lo < hi) {   // same for every consumer thread
      for (int e = tid; e < (hi - lo) * 8; e += NT) {
        const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
        const int sw = ((c ^ (r & 7)) << 4);
        *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
        if constexpr (!PTR)   // (OKC_PTR: the producers patch the values before their transpose)
          *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
      }
      if (L == 8) fence_proxy_async();
    }
    return lo < hi;
  };

  // ---- 1. page indices of the first STAGES-1 tiles; raw q / k / v rows into registers ----
  int tidL = tid, partL = part;   // (OKC_LATETID: re-read after the page-index copies are issued)
  constexpr int QPASS = L * 16 / RPP;            // L*16 rows, RPP rows per pass
  const bool has_new = end > seq;
  constexpr int KPASS = (L * 4 + RPP - 1) / RPP; // L*4 rows (k, v of 2 heads), RPP rows per pass
  constexpr bool QDIR = OKC_QDIRECT && L == 8 && !WS && !Cfg<L, FLAT>::S2 && PV8ON && OKC_QSS && OKC_SM90 && OKC_Q8RAW &&
                        (!FLAT || OKC_PV8FLAT);
  constexpr bool IDXF = OKC_IDXFIRST && !WS && !Cfg<L, FLAT>::S2 && !OKC_PDLKV;
  {
  if constexpr (!WS) {
#pragma unroll
    for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
  }
  cp_commit();
  if (OKC_LATETID && !WS && (MODE & 8)) {   // (speculative builds only: Oct 26 01:33, vs1 -3%, vf1 -1.6%, but s32/vs32 +1.5%) a late copy of tid: the q / new-row / table math below cannot be hoisted above the page-index
    // copies (or out of the speculative retry loop to the kernel top: scout's v200 census, segment head 21 -> 62/97)
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
    partL = tidL & 7;
  }

  pdl_wait();   // qkv (q, new k / v, gate) is the preceding kernel's output; nothing above reads or writes it
  pdl_launch_dependents();
  if (tid == 0) FPRO_STAMP(44);
  // raw q rows: L*16 rows x 128 B = 8 chunks of 16 B per row
  tfor<L * 16 * 8, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
    const int rr = e >> 3, ch = e & 7;
    const int j = rr >> 4, hh = rr & 15;
    cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
  });
  if (has_new) {
    tfor<L * 4 * 8, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
      const int rr = e >> 3, ch = e & 7;
      const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
      cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * L + jj) * p.ld_qkv + col, 16);
    });
  }
  if (M_CL) cluster_stage_gate<L>(p, S, b, pair);
  // small per-call constants: staged with the same group instead of cold loads in the middle of the prologue
  if (tidL < 8) cp_async16(smem_u32(&S.ifreq[tidL * 4]), p.inv_freq + tidL * 4, 16);
  else if (tidL == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
  else if (tidL == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
  else if ((OKC_SENSE2 || OKC_PARITY) && !FLAT && M_COOP && tidL == 10)   // the coop barrier's flag / epoch, early
    cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
  else if (tidL >= 16 && tidL < 16 + L) {
    const int jj = tidL - 16;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * L + jj));
  }
  cp_commit();
  if (split == 0 && (FLAT || !M_CL)) {  // warm L2 with the gate rows for whichever CTA finishes last
    tfor<L * 16, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
      const __nv_bfloat16* gp = p.qkv + (ix_t)(b * L + (e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64;
      asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
    });
  }

  // ---- 2. K/V of the first STAGES-1 tiles in flight as soon as their page indices land ----
  // OKC_IDXFIRST (per-request kernels): wait for the page-index group only (committed first, 256 B); the q / new
  // k,v / constants group (up to 16 KB) may still be in flight while the K/V copies go out
  cp_wait<IDXF ? 1 : 0>();
  csync<WS, NT>();
  if constexpr (!FLAT && (MODE & 8) != 0) {
    // OKC_SPEC: this CTA's ranges and page indices came from the speculated length (see the kernel); the real
    // cache_seqlens value has landed by now (it was loaded alongside the indices). On a miss, nothing global has been
    // written: drain the copies and let the caller redo the segment with the real length (today's path)
    if (seq_real_ != seq) {
      cp_wait<0>();
      __syncthreads();
      return false;
    }
  }
  DBG(1);
  if constexpr (!WS) {
    constexpr int PRE = Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1;   // two streams: one cp.async group per tile, the loop issues pairs
    bool one = false;
    // OKC_ONETILE: a CTA with a single fully cached tile (page size 1, caches < 4 GB): its copies straight-line (one
    // shift-add per row), none of the loop / per-row tests / issue_idx past the last tile, then the commits the
    // pipeline's group count expects (scout's census: ~168 instr, 11 taken branches here on s1, cold)
    if (ONE && !Cfg<L, FLAT>::S2 && p.off32 && p.lp == 0 && (OKC_ONENEW || start + TILE <= min(end, seq))) {
      one = true;
      const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
      const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
      const int cend = min(end, seq);
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
        if constexpr (OKC_ONEPRED) {
          // branch-free (scout's v200 census: the per-row branches cost 16 instr + 4 taken branches per warp, cold):
          // cached rows copy, rows past the range zero-fill (masked out of S; V must be finite), the block's new
          // rows are skipped (written by the patch pass after the new-k/v pass)
          const int pr = start + r;
          const bool cached = !OKC_ONENEW || pr < cend;
          const bool doit = cached || pr >= end;
          const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;   // (zero-filled index past the cached rows)
          cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
          cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
        } else if (!OKC_ONENEW || start + r < cend) {
          const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;
          cp_async16(kst + so, p.k_cache + off, 16);
          cp_async16(vst + so, p.v_cache + off, 16);
        } else if (start + r >= end) {   // (OKC_ONENEW) past the range: zero (masked out of S; V must be finite)
          cp_async16_zero(kst + so, p.k_cache);
          cp_async16_zero(vst + so, p.v_cache);
        }   // (the block's new rows: written by the patch pass after the new-k/v pass, as with the general issue)
      }
#pragma unroll
      for (int k = 0; k < STAGES - 1; ++k) cp_commit();
    }
    if (!one) {
#pragma unroll
    for (int k = 0; k < STAGES - 1; ++k) {   // (unrolled: no loop branches; rolled: one copy of the issue code)
      if (k < PRE && k < ntiles) issue_kv(k, false);
      issue_idx(k + STAGES - 1);
      if (k < PRE - 1 || k == STAGES - 2) cp_commit();
    }
    }
  }
  DBG(8);
  }

  if constexpr (IDXF) {   // the q group (all but the STAGES-1 K/V groups just committed), visible to every thread
    cp_wait<STAGES - 1>();
    csync<WS, NT>();
  }
  // ---- 3. while they load: RoPE table, queries, the block's new keys / values ----
  if (p.rope) {
    tfor<L * 32, NT>(tidL, [&](int e) {   // (straight-line: no loop branches on the once-path)
      const int j = e >> 5, i = e & 31;
      const float ang = (float)(seq + j) * S.ifreq[i];   // fp32 angle, as the reference builds it
      float sv, cv;
      // Cody-Waite reduction mod 2 pi with a 3-part constant (6.25 has 5 significant bits: exact products for
      // |k| < 2^19, angles up to ~3e6), then the hardware sin / cos on [-pi, pi]: ~5e-7 absolute, against
      // ~30 cold instructions (and a Payne-Hanek call above |x| ~ 1e5) for the accurate sincosf
      const float kq = rintf(ang * 0.15915493667125702f);
      float rr = fmaf(-kq, 6.25f, ang);
      rr = fmaf(-kq, 0.03318530693650246f, rr);
      rr = fmaf(-kq, 2.430837753308879e-10f, rr);
      __sincosf(rr, &sv, &cv);
      S.cs[e] = cv;
      S.sn[e] = sv;
    });
  }
  csync<WS, NT>();
  DBG(9);

  const float kscale = S.scl[0], vscale = S.scl[1];
  const float sl2 = p.scale_log2 * kscale;

  if constexpr (QDIR && OKC_QP16) {
    // OKC_QP16 (q_len 8, QDIRECT): four threads per query row, 16 dims each (half the passes of the 8-thread
    // layout, two shuffle levels instead of three, one 16-byte e4m3 store); same math per element
    constexpr int RP4 = NT / 4;                    // rows per pass
    constexpr int QP4 = L * 16 / RP4;
    const int q4 = tidL & 3;
#pragma unroll
    for (int ps = 0; ps < QP4; ++ps) {
      const int rr = ps * RP4 + (tidL >> 2);
      const int j = rr >> 4, hh = rr & 15;
      const uint4 qa = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16]);
      const uint4 qb = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16 + 8]);
      const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
      const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
      float x[16];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 fa = __bfloat1622float2(ha[e]);
        const float2 fb = __bfloat1622float2(hb[e]);
        x[2 * e] = fa.x; x[2 * e + 1] = fa.y;
        x[8 + 2 * e] = fb.x; x[8 + 2 * e + 1] = fb.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int e = 0; e < 16; ++e) x[e] *= r;
      if (p.rope) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int i = q4 * 8 + e;
          const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
          const float a0 = x[2 * e], a1 = x[2 * e + 1];
          x[2 * e] = a0 * c - a1 * sn;
          x[2 * e + 1] = a0 * sn + a1 * c;
        }
      }
      const int hk4 = hh >> 3, gg4 = hh & 7;
      const int r4 = j * 8 + gg4, kb = q4 * 16;
      *reinterpret_cast<uint4*>(S.q8s + hk4 * 4096 + r4 * 64 + (((kb >> 4) ^ ((r4 >> 1) & 3)) << 4)) =
          make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
                     e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
    }
  } else
#pragma unroll
  for (int ps = 0; ps < QPASS; ++ps) {
    const int rr = ps * RPP + (tidL >> 3);
    const int j = rr >> 4, hh = rr & 15;
    const uint4 qv = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + partL * 8]);
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float x[8];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = __bfloat1622float2(h2[e]);
      x[2 * e] = f.x;
      x[2 * e + 1] = f.y;
    }
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
    ss = oct_sum(ss);
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] *= r;
    if (p.rope) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int i = partL * 4 + e;
        const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
        const float a0 = x[2 * e], a1 = x[2 * e + 1];
        x[2 * e] = a0 * c - a1 * sn;
        x[2 * e + 1] = a0 * sn + a1 * c;
      }
    }
    // f16 query pre-scaled to log2 units, staged in the (still free) last pipeline stage
    uint4 qw;
    uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
    // (q_len 8 on sm_90 rounds the query to e4m3: keep it unit-RMS like SGLang does -- pre-scaling it by the
    // kv scale would push it into e4m3's subnormals -- and scale the scores instead)
    const float qsc = (L == 8 && OKC_SM90 && OKC_Q8RAW) ? 1.f : sl2;
    const int hk = hh >> 3, gg = hh & 7;
    if constexpr (QDIR) {
      // OKC_QDIRECT: straight to the e4m3 A tile of the SS QK^T wgmma (64-byte rows, 16-byte chunks swizzled by
      // (row >> 1) & 3), one fp32 -> e4m3 rounding, no f16 staging / re-read (scout's census: ~90 instr / warp)
      const int r = j * 8 + gg, kb = partL * 8;
      *reinterpret_cast<uint2*>(S.q8s + hk * 4096 + r * 64 + (((kb >> 4) ^ ((r >> 1) & 3)) << 4) + (kb & 15)) =
          make_uint2(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]));
      continue;
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
    if constexpr (L == 1) { const uint32_t t1 = qwp[1]; qwp[1] = qwp[2]; qwp[2] = t1; }   // (scout: quad order 0,2,1,3)
    if constexpr (WS) {   // in place over the raw row (same thread, same 16 bytes)
      *reinterpret_cast<uint4*>(S.kvq + rr * 128 + partL * 16) = qw;
    } else {
      uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
      *reinterpret_cast<uint4*>(qs + (j * 8 + gg) * 128 + partL * 16) = qw;
    }
  }
  if constexpr (QDIR) fence_proxy_async();   // the e4m3 q tile (st.shared) is read by the wgmma after the loop's first barrier
  DBG(10);

  if (has_new) {
#pragma unroll
    for (int ps = 0; ps < KPASS; ++ps) {
      const int rr = ps * RPP + (tidL >> 3);
      const bool live = rr < L * 4;
      const int kind = rr / (2 * L);
      const int jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      float x[8];
      const uint4 kvv = live ? *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + partL * 8]) : make_uint4(0, 0, 0, 0);
      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvv);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = __bfloat1622float2(h2[e]);
        x[2 * e] = f.x;
        x[2 * e + 1] = f.y;
      }
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
      ss = oct_sum(ss);   // every lane of the warp (rows of both kinds share warps)
      float sc;
      if (kind == 0) {
        const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int e = 0; e < 8; ++e) x[e] *= r;
        if (p.rope && live) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int i = partL * 4 + e;
            const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];
            const float a0 = x[2 * e], a1 = x[2 * e + 1];
            x[2 * e] = a0 * c - a1 * sn;
            x[2 * e + 1] = a0 * sn + a1 * c;
          }
        }
        sc = __fdividef(1.f, kscale);   // (MUFU.RCP: no IEEE slow-path call and its branches on the once-path;
      } else {                          //  exact for the power-of-two scales)
        sc = __fdividef(1.f, vscale);
      }
      if (live) {
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          w0 |= (uint32_t)to_e4m3(x[e] * sc) << (8 * e);
          w1 |= (uint32_t)to_e4m3(x[4 + e] * sc) << (8 * e);
        }
        uint8_t* dst = (kind == 0 ? S.kn : S.vn) + jj * ROWB + hh * 64 + partL * 8;
        *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
        const int pos = seq + jj;
        if (pos >= start && pos < end) {
          const int64_t row = S.cloc[jj];
          uint8_t* g8 = const_cast<uint8_t*>(cache_row(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
          *reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
        }
      }
    }
  }
  csync<WS, NT>();
  DBG(11);
  if (!WS && has_new) {
    // new-token rows of the tiles already issued (their cached rows are in flight with cp.async)
    for (int x = 0; x < (Cfg<L, FLAT>::S2 ? STAGES - 2 : STAGES - 1) && x < ntiles; ++x) {
      const int st = x % STAGES;
#pragma unroll
      for (int k = 0; k < TILE / RPP; ++k) {
        const int r = crow0 + RPP * k;
        const int pos = start + x * TILE + r;
        if (pos >= seq && pos < end) {
          const int sw = ((cchunk ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
          *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
        }
      }
    }
    if (L == 8) fence_proxy_async();   // new keys written with st.shared, read by the QK wgmma
  }

  if constexpr (!FLAT && OKC_FINWARM) {   // warm the cold last-CTA finalize code while the first tiles load
    if (p.cs <= 1 && !p.coop && p.nc == 1) fin_nc1<L, NT>(p, b, pair, bp, 0.f, 1);
  }
  DBG(2);
  // ---- consumer state ----
  constexpr int MT = 1;                    // m-tiles per warp
  constexpr int NROW = (L == 1) ? 1 : 2;   // rows per thread
  constexpr bool S2 = Cfg<L, FLAT>::S2;
  constexpr bool F2 = Cfg<L, FLAT>::F2;
  const int sid = (S2 || F2) ? (warp >> 3) : 0;            // two streams: warps 8..15
  // (OKC_INV2: lane-0 broadcasts, so ptxas keeps them in uniform registers instead of re-deriving them every tile)
  const int hk = OKC_INV2 ? __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0)
                          : ((L == 1) ? (warp & 1) : ((warp & 7) >> 2));      // L==8: warpgroup = KV head
  const int wsub = OKC_INV2 ? __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0)
                            : ((L == 1) ? (warp >> 1) : (warp & 3));    // L==1: key half; L==8: m-tile (tokens 2*wsub, 2*wsub+1)
  const int wgi = (S2 || F2) ? 2 * sid + hk : hk;          // named barrier of this warpgroup
  float o[MT][8][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[mt][t][e] = 0.f;
  float m_r[NROW], l_r[NROW];
#pragma unroll
  for (int r = 0; r < NROW; ++r) { m_r[r] = -INFINITY; l_r[r] = 0.f; }
  // tiles with no window / causal / range edge skip the per-element mask
  const int lo_all = (L == 1 || !p.window) ? start : max(start, seq + (L - 1) - p.window + 1);
  const int hi_all = OKC_INV2 ? __shfl_sync(0xffffffffu, min(end - 1, seq), 0) : min(end - 1, seq);

  if constexpr (L == 1) {
  // Q A-fragments (f16, pre-scaled to log2 units) for 4 k-steps of 16 dims: thread holds dims
  // 16*tig + 4*ks + {0,1} (a0) and + {2,3} (a2); the K B-fragments use the same dims.
  uint32_t qa[4][2];
  {
    const uint8_t* qs = WS ? S.kvq + hk * 8 * 128 : (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
    const uint4 l0 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig);
    const uint4 l1 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig + 16);
    // (scout: chunk words stored (0, 2, 1, 3): l0 = {ks0 a0, ks1 a0, ks0 a2, ks1 a2}, l1 the same for ks 2, 3)
    qa[0][0] = l0.x; qa[0][1] = l0.y; qa[1][0] = l0.z; qa[1][1] = l0.w;
    qa[2][0] = l1.x; qa[2][1] = l1.y; qa[3][0] = l1.z; qa[3][1] = l1.w;
  }

  PROF_INIT
  for (int i = 0; i < ntiles; ++i) {
    if constexpr (WS) {
      if (ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
      PROF_MARK(0);
      if (i == 0) DBG(12);
    } else {
      cp_wait<STAGES - 2>();
      __syncthreads();
      PROF_MARK(0);
      if (i == 0) DBG(12);
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
      PROF_MARK(1);
    }

    const uint8_t* K = S.k + ((tb + i) % STAGES) * STAGE_BYTES;
    const uint8_t* V = S.v + ((tb + i) % STAGES) * STAGE_BYTES;
    const int t0 = start + i * TILE;
    const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
    // warp: kv head hk, keys [32*wsub, 32*wsub+32) of the tile
    float s[4][4];
    uint32_t kw[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int key = 32 * wsub + 8 * nt + g;
      const uint4 kb = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
      kw[nt][0] = kb.x; kw[nt][1] = kb.y; kw[nt][2] = kb.z; kw[nt][3] = kb.w;
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {   // (scout: unpadded quads; even k-steps -> rows g of se, odd -> rows g+8 of so)
      float se[4] = {0.f, 0.f, 0.f, 0.f}, so[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        mma_f16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h]), cvt2h(kw[nt][2 * h]));
        mma_f16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h + 1]), cvt2h(kw[nt][2 * h + 1]));
      }
      s[nt][0] = se[0] + so[2]; s[nt][1] = se[1] + so[3]; s[nt][2] = 0.f; s[nt][3] = 0.f;
    }
    PROF_MARK(2);
    if (!interior) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int pos = t0 + 32 * wsub + 8 * nt + 2 * tig + e;
          if (pos >= end) s[nt][e] = -INFINITY;
        }
    }
    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
    mx = quad_max(mx);
    const float m_new = fmaxf(m_r[0], mx);
    if (m_new != -INFINITY) {
      const float alpha = ex2(m_r[0] - m_new);
      m_r[0] = m_new;
      float ls = 0.f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float pv = ex2(s[nt][e] - m_new);
          s[nt][e] = pv;
          ls += pv;
        }
      if constexpr (ONE) {   // (scout: the only tile: o = 0 and l = 0, alpha would only multiply zeros)
        l_r[0] = ls;
      } else {
        l_r[0] = l_r[0] * alpha + ls;
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
      }
#pragma unroll
      for (int ks = 0; ks < (OKC_XHALFPV ? 1 : 2); ++ks) {   // (OKC_XHALFPV: timing probe only, wrong results)
        uint32_t b0[8], b1[8];
        load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
        const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
        const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
        for (int t = 0; t < 8; ++t) mma_f16(o[0][t], a0, 0u, a2, 0u, b0[t], b1[t]);
      }
    }
    if constexpr (WS) {   // this warp is done with the stage
      __syncwarp();
      if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[(tb + i) % STAGES]);
    }
    PROF_MARK(3);
    PROF_TILE;
    if (i == 0) DBG(13);
  }
  PROF_DUMP;
  } else {
  // ---- L == 8 on sm_90: QK^T with FP8 wgmma straight from the FP8 K tile in shared memory (warpgroup =
  // KV head, 64 rows = 8 tokens x 8 heads, K-major 128B-swizzled B operand), PV with f16 mma.sync from a
  // per-tile f16 copy of V. Softmax with a lazily updated per-row offset; row sums from a ones column.
  uint8_t* V16 = S.kvq;
  const uint32_t v16_base = smem_u32(V16) + hk * 8192;
  uint32_t qa8[2][4];   // e4m3 A fragments, k-steps of 32 dims
  if constexpr (!QDIR) {
    const uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;   // f16 staging, row = j*8 + g
    const int r0 = 16 * wsub + g, r1 = r0 + 8;
    // producer mode: in place in S.kvq, row j*16 + hk*8 + g
    const uint8_t* q0 = WS ? S.kvq + ((r0 >> 3) * 16 + hk * 8 + (r0 & 7)) * 128 : qs + r0 * 128;
    const uint8_t* q1 = WS ? S.kvq + ((r1 >> 3) * 16 + hk * 8 + (r1 & 7)) * 128 : qs + r1 * 128;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {        // dims 32*ks + 16*hf + 4*tig .. +3
        const int dofs = (32 * ks + 16 * hf + 4 * tig) * 2;
        const uint2 lo = *reinterpret_cast<const uint2*>(q0 + dofs);
        const uint2 hi = *reinterpret_cast<const uint2*>(q1 + dofs);
        qa8[ks][2 * hf] = pack_e4m3x4(lo.x, lo.y);
        qa8[ks][2 * hf + 1] = pack_e4m3x4(hi.x, hi.y);
      }
    }
    if constexpr (PV8ON && OKC_QSS && (!FLAT || OKC_PV8FLAT)) {   // the A tile for the SS QK^T wgmma
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int kb = 32 * ks + 16 * hf + 4 * tig;
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf];
          *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
              qa8[ks][2 * hf + 1];
        }
      fence_proxy_async();   // read by the wgmma after the loop's first barrier
    }
    if constexpr (PTR) {   // q staging read, S.kn / S.vn staged: the producers may write V^T into S.kvq
      __syncwarp();
      if (lane == 0) mbar_arrive(&S.qdone);
    }
  }
  float cr[2] = {0.f, 0.f};   // per-row offsets (log2 units), rows g and g+8
  const float ssc = OKC_Q8RAW ? sl2 : 1.f;   // raw score -> log2 units
  // OKC_RAWTHR: the lazy-max test on raw scores against (offset + 8) / ssc (ssc > 0), updated with the offset
  const float rssc = OKC_RAWTHR ? __fdividef(1.f, ssc) : 1.f;
  float thr[2] = {0.f, 0.f};
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};
  bool first = true;
  if constexpr (OKC_OZF) {   // the zero init stays before the loop: ptxas had sunk these moves into the first QK^T
    float* oz = &o[0][0][0];   // wgmma's pipeline stage (warning C7515: every wgmma of the kernel serialized)
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  }
  const uint32_t ONES = 0x3C003C00u;   // f16 {1, 1}
  const int ckey = tid >> 2, cq = tid & 3;   // V conversion: key, two 16-byte chunks
  // FP8 PV: the per-CTA kernels (the flat kernel's register budget serializes its wgmmas: measured slower)
  constexpr bool PV8 = PV8ON && (!FLAT || OKC_PV8FLAT);
  // transpose roles (warpgroup = head): warp wq takes keys 16wq..16wq+15, lane = (q, w) of the ldmatrix fragments
  const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;   // (warp: uniform, OKC_UWARP)
  const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
  const int vr0 = (vw >= 4) ? 1 : 0;   // rows d + vr0 then d + 1 - vr0 (bank spread)
  // hoisted addressing (registers are tight in the flat kernel): V^T row n = 16*dgrp + 2*vw + r has swizzle chunk
  // vwq ^ (vw & 3) for every dgrp, so the 8 stores per tile are one per-thread base plus immediates; the two
  // ldmatrix rows are key = 16*vwq + 8*(mat & 1) + (lane & 7) with chunk (4*hk + 2u + (mat >> 1)) ^ (lane & 7)
  const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
  const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
  const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
  const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  const uint32_t vld_off1 = vkey_t * ROWB + (((4 * hk + 2 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
  // OKC_STSM: the V^T stores as two stmatrix.x4 per thread (instead of eight 4-byte stores). For ldmatrix group u,
  // matrix m = 2*g2 + ab holds, in row j, the 16 key bytes of V^T row 16(2u+g2) + 2j + (ab ^ (j >= 4)) (the same
  // rows and the same half swap for bank spread as the per-thread stores: thread (q, w) supplies row j = w)
  const int stj = lane & 7, stm = lane >> 3;
  const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
  // (per-request kernels: stmatrix measured vs16 -2.5%, vs1/vs32 -1.5%, vf1 -1%; the flat kernel: +0..1.5%)
  constexpr bool STSM_ON = OKC_STSM || (OKC_STSMPR && !FLAT);
  // P fragments of the in-flight PV wgmma: kept live (fenced) until the next wgmma wait, so the compiler cannot
  // hand their registers to anything the next tile writes before that
  uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
  // OKC_ADDR: per-tile addressing as loop-carried values instead of re-derived from (tb + i) every tile: stage and
  // full-barrier phase counters, wgmma descriptors as base + stage offset (the 14-bit address field takes it without
  // a carry: shared memory < 256 KB), the V^T buffer and its descriptor toggled, new-row tiles found once
  constexpr bool ADDR = OKC_ADDR && !S2 && !F2 && (WS || OKC_ADDRN);   // (OKC_ADDRN: per-request kernels too)
  constexpr bool PVSPLIT = OKC_PVSPLIT && !S2 && !F2 && PV8 && !PTR && !OKC_PROF;
  // OKC_LATESYNCN: per-request (non-producer) q8 kernels with the split PV and the consumers' own V^T
  constexpr bool LSYNCN = OKC_LATESYNCN && !WS && !FLAT && PV8 && !PTR && PVSPLIT && !OKC_XP_NOFENCE && !S2 && !F2;
  constexpr bool LSYNC = OKC_LATESYNC && OKC_PK2 && (OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF &&
                         !PTR && WS) && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
                         !(OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF) && !OKC_XP_NOFENCE;
  int st_c = tb % STAGES;
  uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
  // descriptor low words broadcast from lane 0: a shuffle result is uniform and is not rematerialized, so the
  // bases stay in uniform registers (the high words are constants); +st*512 / +2 never carry out of the low word
  const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
  const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
  const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
  const uint64_t kdesc0 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | klo0;
  const uint32_t vsrc0 = smem_u32(S.v);
  uint8_t* vtb_c = S.kvq + hk * 4608;
  const uintptr_t vtb_x = (uintptr_t)(S.kvq + hk * 4608) ^ (uintptr_t)(S.kvq + (2 + hk) * 4608);
  uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
  const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
  const int i_new = seq > start ? (seq - start) / TILE : 0;   // first tile that can hold the block's new rows
  // OKC_IRANGE: interior tiles (no mask) are i in [i_lo, i_lo + i_span], found once (shuffled: kept uniform)
  uint32_t i_lo = 0, i_span = 0;
  if constexpr (OKC_IRANGE) {
    const int a = (lo_all - start + TILE - 1) / TILE;              // first tile with t0 >= lo_all (lo_all >= start)
    const int z = hi_all - (TILE - 1) - start;                      // last tile with t0 + 63 <= hi_all
    const int bz = z >= 0 ? z / TILE : -1;
    i_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    i_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }

  // OKC_RARE (producer mode): the common tiles -- no mask, no new rows (every key before the block's first new
  // position seq) -- are i in [r_lo, r_lo + r_span], found once; the per-tile test is then one compare, and t0, the
  // exact mask test and the new-row patch run only on the rare tiles
  uint32_t r_lo = 0x7fffffffu, r_span = 0u;
  if constexpr (OKC_RARE && WS && ADDR) {
    const int hi2 = min(end - 1, seq - 1);
    const int a = (lo_all - start + TILE - 1) / TILE;
    const int z = hi2 - (TILE - 1) - start;
    const int bz = z >= 0 ? z / TILE : -1;
    r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
    r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
  }
  PROF_INIT
  // OKC_TURN (flat producer mode): the two KV heads' warpgroups take turns in the exponential phase (named barriers
  // 5 / 6), so the 4 consumer warps of an SMSP do not all queue on the MUFU unit at once (scout: the exps segment
  // takes ~650-820 cycles for ~110 instructions; both warpgroups start each tile together on the same stage)
  constexpr bool TURN = OKC_TURN && WS && PV8 && !S2 && !F2 && !OKC_PROF;
  if constexpr (TURN && OKC_TURN == 1) {
    if (hk == 1 && ntiles > 0) bar_arrive_n(5, 256);   // head 0 goes first
  }
  int i_cur = 0, cnt2 = 0;   // F2: this warpgroup's claimed tile, and how many it has taken
  if constexpr (F2) {
    if (tid == 0) { S.claim[0] = 0; S.claim[1] = 0; }
    csync<WS, NT>();   // the q staging (S.q8s) is complete for both streams; counters reset
    if ((tid & 127) == 0) S.nxt[wgi][0] = atomicAdd(&S.claim[hk], 1);
    wgsync(wgi);
    i_cur = S.nxt[wgi][0];
  }
  const int nit = S2 ? ((ntiles + 1) >> 1) : (F2 ? 0x7fffffff : ntiles);
  constexpr int UNR8 = WS ? OKC_UNR8 : ((MODE & 3) == 1 ? OKC_UNRN : 1);   // (pragma arguments are not macro-expanded;
  // plain split-KV with many tiles per CTA (b32 q8 sliding: 9) gains from the unroll, 1-tile coop grids lose)
#pragma unroll (UNR8)
  for (int jj = 0; jj < nit; ++jj) {
    const int i = S2 ? 2 * jj + sid : (F2 ? i_cur : jj);   // S2: tiles 2jj and 2jj + 1; F2: claimed
    if (F2 && i >= ntiles) break;
    if constexpr (F2) {
      // the next claim, read after this tile's warpgroup barrier
      if ((tid & 127) == 0) S.nxt[wgi][(cnt2 + 1) & 1] = atomicAdd(&S.claim[hk], 1);
      const int st0 = (tb + i) % STAGES;
      mbar_wait_full(&S.full[st0], ((tb + i) / STAGES) & 1);   // tile i landed
      const int t0n = start + i * TILE;
      const int nlo = max(t0n, seq), nhi = min(t0n + TILE, end);
      if (nlo < nhi) {   // this head's half of the block's own new rows (same for the whole warpgroup)
        for (int e = (tid & 127); e < (nhi - nlo) * 4; e += 128) {
          const int pos = nlo + (e >> 2), c = 4 * hk + (e & 3), r = pos - t0n;
          const int sw = ((c ^ (r & 7)) << 4);
          *reinterpret_cast<uint4*>(S.k + st0 * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
          *reinterpret_cast<uint4*>(S.v + st0 * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
        }
        fence_proxy_async();
        wgsync(wgi);
      }
      PROF_MARK(0);
    } else if constexpr (WS) {
      // tile i landed (+ new rows); previous tile's PV of this warpgroup done (its V16 half is free). The two
      // warpgroups (one per KV head) only meet when both must: tile 0 (q staging) and tiles with new rows.
      bool patched;
      if constexpr (ADDR) {
        mbar_wait_full(&S.full[st_c], ph_c);
        if constexpr (OKC_RARE) patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
        else if constexpr (OKC_PATCHNI && WS) patched = (i >= i_new) && ws_patch_ni<L, NT, PTR>(&S, i, st_c, start, seq, end, tid);
        else patched = (i >= i_new) && ws_patch(i, st_c);
      } else if constexpr (OKC_INEW) {   // new rows only in tiles >= i_new (found once per segment)
        mbar_wait_full(&S.full[(tb + i) % STAGES], ((tb + i) / STAGES) & 1);
        patched = (i >= i_new) && ws_patch(i, (tb + i) % STAGES);
      } else {
        patched = ws_acquire(i, (tb + i) % STAGES);
      }
      if (patched || i == 0 || !OKC_WGDEC) csync<WS, NT>();
      else if (!(PV8ON && OKC_PV8FLAT && OKC_NOSYNC0)) wgsync(hk);
      // (FP8 PV: V^T is double-buffered and each warp's wgmma wait already covers the PV that read this tile's
      // buffer, so the tile needs no warpgroup barrier before its transpose)
      PROF_MARK(0);
      if (i == 0) DBG(12);
    } else if constexpr (S2) {
      cp_wait<2>();          // tiles 2jj and 2jj + 1 landed (one group per tile)
      __syncthreads();       // and both streams' previous PVs read their V^T (the stages of tiles 2jj-2, 2jj-1 are free)
      PROF_MARK(0);
      if (jj == 0) DBG(12);
      if (2 * jj + 4 < ntiles) issue_kv(2 * jj + 4, true);
      issue_idx(2 * jj + 2 * STAGES - 2);
      cp_commit();
      if (2 * jj + 5 < ntiles) issue_kv(2 * jj + 5, true);
      issue_idx(2 * jj + 2 * STAGES - 1);
      cp_commit();
      PROF_MARK(1);
      if (i >= ntiles) continue;   // odd tile count: the second stream sits out the last pair
    } else {
      if constexpr (!OKC_XNOWAIT) cp_wait<STAGES - 2>();   // (OKC_XNOWAIT: timing probe only, wrong results)
      __syncthreads();       // tile i landed; previous tile's PV done (V16 free)
      PROF_MARK(0);
      if (i == 0) DBG(12);
      if constexpr (!OKC_QKFIRST) {
        if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
        issue_idx(i + 2 * STAGES - 2);
        cp_commit();
      }
      PROF_MARK(1);
    }

    const int st = ADDR ? st_c : (tb + i) % STAGES;
    const uint32_t kaddr = smem_u32(S.k + st * STAGE_BYTES) + hk * 64;
    if constexpr (PVSPLIT && OKC_PVSPLIT == 2) {   // the previous tile's PV ran across the stage wait
      wgmma_wait<0>();
      float* od = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    }
    float s[32];
    wgmma_fence();
    if constexpr (PV8 && OKC_QSS && ADDR) {
      const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
      const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
      const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
      const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
      if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, qdesc0, kd);
      else wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
      wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
    } else if constexpr (PV8 && OKC_QSS) {
      const uint32_t qaddr = smem_u32(S.q8s) + hk * 4096;
      if constexpr (OKC_QKZ) wgmma_m64n64k32_e4m3_ss_z(s, desc_sw64(qaddr), desc_sw128(kaddr));
      else wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr), desc_sw128(kaddr), 0);
      wgmma_m64n64k32_e4m3_ss(s, desc_sw64(qaddr + 32), desc_sw128(kaddr + 32), 1);
    } else {
      wgmma_m64n64k32_e4m3(s, qa8[0][0], qa8[0][1], qa8[0][2], qa8[0][3], desc_sw128(kaddr), 0);
      wgmma_m64n64k32_e4m3(s, qa8[1][0], qa8[1][1], qa8[1][2], qa8[1][3], desc_sw128(kaddr + 32), 1);
    }
    wgmma_commit();
    if constexpr (OKC_QKFIRST && !WS && !Cfg<L, FLAT>::S2) {   // (OKC_QKFIRST) the copies for tile i + STAGES - 1
      if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
      issue_idx(i + 2 * STAGES - 2);
      cp_commit();
    }
    if constexpr (PV8 && FLAT && OKC_PVW1) {
      // the previous tile's PV (committed before this QK^T) is done: its P registers are free for the transpose
      // below (the flat kernel's 104-register consumers spilled there) and o / lacc are settled
      wgmma_wait<1>();
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      float* od0 = &o[0][0][0];
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od0[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
    }
    uint8_t* V16t = V16 + (OKC_PVW ? (i & 1) * 16384 : 0);   // PV reads it asynchronously: double buffer
    const uint32_t v16b = smem_u32(V16t) + hk * 8192;
    // this head's V^T for this tile (PV reads it asynchronously: double buffer per stream)
    uint8_t* vtb = ADDR ? vtb_c : S.kvq + ((S2 ? 2 * sid + (jj & 1) : (F2 ? 2 * sid + (cnt2 & 1) : (i & 1))) * 2 + hk) * 4608;
    if constexpr (PV8 && !PTR) {
      if (F2 ? cnt2 == 0 : jj == 0) {   // rows 64..71 of this head's two V^T buffers: e4m3 ones (0x38), so the PV
                                     // wgmma also produces the row sums (after the first barrier: the q staging shares this space)
        const int wt = tid & 127;
        *reinterpret_cast<uint2*>(S.kvq + ((((S2 || F2) ? 2 * sid : 0) + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
            make_uint2(0x38383838u, 0x38383838u);
      }
    }
    if constexpr (PTR) {
      // the producers build V^T
    } else if constexpr (PV8) {   // meanwhile: this head's V tile -> V^T (FP8, 72 x 64, keys in P-register order: k = 4q + 2h + b for
        // key = 8h + 2q + b within each 16-key block), two ldmatrix.trans (b16 pairs) + byte permutes per thread
      const uint32_t vsrc = ADDR ? vsrc0 + st * STAGE_BYTES : smem_u32(S.v + st * STAGE_BYTES);
#pragma unroll
      for (int u = 0; u < (OKC_XP_NOTR ? 0 : 2); ++u) {
        uint32_t r0, r1, r2, r3;
        ldsm_x4_t(vsrc + (u ? (OKC_INV2 ? (vld_off0 ^ 32u) : vld_off1) : vld_off0), r0, r1, r2, r3);   // (scout: off1 == off0 ^ 32)
        // r0/r1: dims group 2u (h = 0 / 1), r2/r3: dims group 2u+1
        if constexpr (STSM_ON) {
          stsm_x4(smem_u32(vtb) + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
                  prmt(r2, r3, vsel1));
        } else {
#pragma unroll
        for (int g2 = 0; g2 < 2; ++g2) {
          const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
          const uint32_t w0 = prmt(R0, R1, vsel0), w1 = prmt(R0, R1, vsel1);
          *reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = w0;   // row 16(2u+g2) + 2vw + vr0
          *reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) = w1;   // row 16(2u+g2) + 2vw + 1 - vr0
        }
        }
      }
      if (!OKC_XP_NOFENCE && !LSYNC && !LSYNCN) fence_proxy_async();   // V^T written with st.shared, read by the PV wgmma
    } else {   // meanwhile: this tile's V -> f16 (both heads; in producer mode each warpgroup converts its own head)
      const uint8_t* V = S.v + st * STAGE_BYTES;
      const bool dec = WS && OKC_WGDEC;
      const int wt = tid & 127;
      const int vkey = dec ? (wt >> 1) : ckey;
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c = dec ? (hk * 4 + (wt & 1) * 2 + u) : (2 * cq + u);
        const int hd = c >> 2, fc = (c & 3) * 2;
        const int ckey = vkey;
        const uint4 vb = lds128(V + ckey * ROWB + ((c ^ (ckey & 7)) << 4));
        *reinterpret_cast<uint4*>(V16t + hd * 8192 + ckey * 128 + ((fc ^ (ckey & 7)) << 4)) =
            make_uint4(cvt2(vb.x), cvt2(vb.x >> 16), cvt2(vb.y), cvt2(vb.y >> 16));
        *reinterpret_cast<uint4*>(V16t + hd * 8192 + ckey * 128 + (((fc + 1) ^ (ckey & 7)) << 4)) =
            make_uint4(cvt2(vb.z), cvt2(vb.z >> 16), cvt2(vb.w), cvt2(vb.w >> 16));
      }
      if (OKC_PVW) fence_proxy_async();   // V16 written with st.shared, read by the PV wgmma
    }
    if constexpr (PTR) {
    } else if (LSYNC || LSYNCN) {   // (OKC_LATESYNC / N: fence + barrier just before the PV)
    } else if ((WS && OKC_WGDEC) || PV8) wgsync(wgi);   // this head's V16 / V^T ready
    else csync<WS, NT>();                          // V16 ready
    PROF_MARK(2);
    wgmma_wait<0>();
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(s[e]);
    if constexpr (PV8) {
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    }
    if constexpr (WS) {   // K (wgmma) and V (conversion) of the stage are consumed
      if (OKC_XP_ARRALL || lane == 0) mbar_arrive(&S.empty[st]);
    }
    if constexpr (PTR) {   // the previous tile's PV is done with its V^T slot
      if (i >= 1 && lane == 0) mbar_arrive(&S.vte[(i - 1) & 1]);
    }
    PROF_MARK(3);

    const bool common_t = OKC_RARE && WS && ADDR && ((uint32_t)i - r_lo <= r_span);
    const int t0 = start + i * TILE;
    const bool interior = OKC_XP_NOMASK || common_t ||
                          (OKC_IRANGE ? ((uint32_t)i - i_lo <= i_span) : ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all)));
    if (!interior) {
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int pj = seq + 2 * wsub + hf;
        const int vlo = p.window ? max(start, pj - p.window + 1) : start;
        const int vhi = min(end - 1, pj);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const int pos = t0 + 8 * nt + 2 * tig + e;
            if (pos < vlo || pos > vhi) s[4 * nt + 2 * hf + e] = -INFINITY;
          }
      }
    }
    // OKC_PCHK: after a segment's first tile the offset test runs on the packed P instead of on 32 row-max steps: an
    // e4m3 byte above 0x78 (P > 256, i.e. a score past the offset + 8) sets bit 7 when 0x07 is added to every byte
    // (P >= 0: no carry between bytes); the (rare) hit moves the offset and repacks that half (see the PV loop)
    constexpr bool PCHK = OKC_PCHK && OKC_LAZYMAX && !OKC_RAWTHR && PV8 && !OKC_EXH8 && !OKC_PROF && !PTR && WS;
    const bool chk = PCHK && !first;
    float mlo = -INFINITY, mhi = -INFINITY;
    if (!chk) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
      mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
    }
    }
    // the threshold check needs no row reduction: any element past the offset + 8 shows in its own thread's
    // partial max; only the (rare) offset move and the first tile reduce over the row's quad
    if (!OKC_RAWTHR && !chk) {
      mlo *= ssc;   // scores -> log2 units (ssc > 0; ssc = 1 when the query was pre-scaled)
      mhi *= ssc;
    }
    float dlo, dhi;
    if (first) {
      if (OKC_LAZYMAX) { mlo = quad_max(mlo); mhi = quad_max(mhi); }
      if (OKC_LAZYMAX && OKC_RAWTHR) { mlo *= ssc; mhi *= ssc; }
      dlo = (mlo == -INFINITY) ? 0.f : mlo;
      dhi = (mhi == -INFINITY) ? 0.f : mhi;
      cr[0] = dlo; cr[1] = dhi;
      if (OKC_RAWTHR) { thr[0] = (dlo + 8.f) * rssc; thr[1] = (dhi + 8.f) * rssc; }
      first = false;
    } else {
      dlo = cr[0]; dhi = cr[1];
      if (!PCHK && __any_sync(0xffffffffu, (OKC_LAZYMAX && OKC_RAWTHR) ? (mlo > thr[0] || mhi > thr[1])
                                                                       : (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
        // rare: a score grew past 2^8 relative to the offset -> move the offset up, rescale the state
        if (OKC_LAZYMAX) { mlo = quad_max(mlo); mhi = quad_max(mhi); }   // (warp-uniform branch: full-mask shuffles)
        if (OKC_LAZYMAX && OKC_RAWTHR) { mlo *= ssc; mhi *= ssc; }
        const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
        const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
        // (the previous tile's PV wgmma completed at this tile's wgmma wait)
#pragma unroll
        for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
        lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;   // (FP8 PV: the row sums live here too)
        cr[0] = nlo; cr[1] = nhi;
        dlo = nlo; dhi = nhi;
        if (OKC_RAWTHR) { thr[0] = (nlo + 8.f) * rssc; thr[1] = (nhi + 8.f) * rssc; }
      }
    }
    PROF_MARK(4);
    if constexpr (TURN && OKC_TURN == 1) bar_sync_n(5 + hk, 256);   // my turn for the exponentials
    if constexpr (TURN && OKC_TURN == 2) {   // (2: one offset only: head 1's first exponentials after head 0's)
      if (hk == 1 && jj == 0) bar_sync_n(6, 256);
    }
    if constexpr (PV8) {   // P (e4m3, registers, k-steps of 32 permuted keys) x V^T (e4m3, K-major, 72 columns: 64 dims + 8 copies of
        // the row sum) as an asynchronous wgmma; the next tile's wgmma wait covers it before P, o or V^T are reused
      constexpr bool PK2 = OKC_PK2 && PCHK && PVSPLIT && OKC_PVSPLIT == 1 && !OKC_EXH8 && !OKC_XP_NOEXP && OKC_EXPPOLY == 0 &&
                           !TURN && !PTR;
      if constexpr (PK2) {
        auto pack2 = [&]() {   // both halves of P from the scores (32 independent chains)
#pragma unroll
          for (int kk = 0; kk < 2; ++kk) {
            const float* sv = s + 16 * kk;
            pa[kk][0] = e4m3x4f(ex2(fmaf(sv[0], ssc, -dlo)), ex2(fmaf(sv[1], ssc, -dlo)), ex2(fmaf(sv[4], ssc, -dlo)), ex2(fmaf(sv[5], ssc, -dlo)));
            pa[kk][1] = e4m3x4f(ex2(fmaf(sv[2], ssc, -dhi)), ex2(fmaf(sv[3], ssc, -dhi)), ex2(fmaf(sv[6], ssc, -dhi)), ex2(fmaf(sv[7], ssc, -dhi)));
            pa[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -dlo)), ex2(fmaf(sv[9], ssc, -dlo)), ex2(fmaf(sv[12], ssc, -dlo)), ex2(fmaf(sv[13], ssc, -dlo)));
            pa[kk][3] = e4m3x4f(ex2(fmaf(sv[10], ssc, -dhi)), ex2(fmaf(sv[11], ssc, -dhi)), ex2(fmaf(sv[14], ssc, -dhi)), ex2(fmaf(sv[15], ssc, -dhi)));
          }
        };
        pack2();
        if (chk) {
          // an e4m3 byte above 0x78 (P > 256: a score past its row's offset + 8) sets bit 7 when 0x07 is added
          constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
          const uint32_t ov = ((pa[0][0] + PB) | (pa[0][1] + PB) | (pa[0][2] + PB) | (pa[0][3] + PB) |
                               (pa[1][0] + PB) | (pa[1][1] + PB) | (pa[1][2] + PB) | (pa[1][3] + PB)) & 0x80808080u;
          if (__any_sync(0xffffffffu, ov != 0u)) {
            // rare: offsets up to the tile's row maxima, state rescaled (no PV of this tile issued yet; the previous
            // tile's finished at its end), both halves repacked (P <= 1 afterwards: one pass)
            float hlo = -INFINITY, hhi = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
              hlo = fmaxf(hlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
              hhi = fmaxf(hhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
            }
            hlo = quad_max(hlo) * ssc;
            hhi = quad_max(hhi) * ssc;
            const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
            const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
            for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
            lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
            cr[0] = nlo; cr[1] = nhi;
            dlo = nlo; dhi = nhi;
            pack2();
          }
        }
        float* odk = &o[0][0][0];
#pragma unroll
        for (int e = 0; e < 32; ++e) reg_fence(odk[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
        for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        if constexpr (LSYNC) {   // every warp's V^T for this tile written (and visible to the async proxy)
          fence_proxy_async();
          wgsync(wgi);
        }
        wgmma_fence();
        if constexpr (ADDR) {
          wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
          wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
        } else {
          wgmma_m64n72k32_e4m3(odk, lacc, pa[0], desc_sw64(smem_u32(vtb)));
          wgmma_m64n72k32_e4m3(odk, lacc, pa[1], desc_sw64(smem_u32(vtb) + 32));
        }
        wgmma_commit();
      }
#pragma unroll
      for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
        const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
        bool rchk = chk;   // one retry at most: after the offset move every finite P is <= 1 (NaN / garbage scores
                           // would otherwise retrigger the check forever: the SASS oracle's value-perturbing probe hung)
#pragma unroll 1
        for (;;) {   // (OKC_PCHK: repeated once after a rare offset move; otherwise a single pass)
        pa[kk][0] = e4m3x4f(EXQ(fmaf(sv[0], ssc, -dlo), 0), EXQ(fmaf(sv[1], ssc, -dlo), 1), EXQ(fmaf(sv[4], ssc, -dlo), 2), EXQ(fmaf(sv[5], ssc, -dlo), 3));
        pa[kk][1] = e4m3x4f(EXQ(fmaf(sv[2], ssc, -dhi), 0), EXQ(fmaf(sv[3], ssc, -dhi), 1), EXQ(fmaf(sv[6], ssc, -dhi), 2), EXQ(fmaf(sv[7], ssc, -dhi), 3));
        pa[kk][2] = e4m3x4f(EXQ(fmaf(sv[8], ssc, -dlo), 0), EXQ(fmaf(sv[9], ssc, -dlo), 1), EXQ(fmaf(sv[12], ssc, -dlo), 2), EXQ(fmaf(sv[13], ssc, -dlo), 3));
        pa[kk][3] = e4m3x4f(EXQ(fmaf(sv[10], ssc, -dhi), 0), EXQ(fmaf(sv[11], ssc, -dhi), 1), EXQ(fmaf(sv[14], ssc, -dhi), 2), EXQ(fmaf(sv[15], ssc, -dhi), 3));
        if constexpr (!PCHK) break;
        else {
          if (!rchk) break;
          {
            // (OKC_PCHKTEST: test hook, a hit at P > 1 instead of P > 256: exercises the offset move on most tiles)
            constexpr uint32_t PB = OKC_PCHKTEST ? 0x47474747u : 0x07070707u;
            const uint32_t ov = ((pa[kk][0] + PB) | (pa[kk][1] + PB) | (pa[kk][2] + PB) | (pa[kk][3] + PB)) & 0x80808080u;
            if (!__any_sync(0xffffffffu, ov != 0u)) break;
            {
              // rare: a score of this half passed its row's offset + 8: offsets up to the half's row maxima,
              // state rescaled (half 0's PV wgmma finished first), this half repacked
              float hlo = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])), fmaxf(fmaxf(sv[8], sv[9]), fmaxf(sv[12], sv[13])));
              float hhi = fmaxf(fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7])), fmaxf(fmaxf(sv[10], sv[11]), fmaxf(sv[14], sv[15])));
              hlo = quad_max(hlo) * ssc;
              hhi = quad_max(hhi) * ssc;
              const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
              const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
              if (PVSPLIT && (kk == 1 || OKC_PVSPLIT == 2)) {   // (a PV wgmma may still accumulate into o)
                wgmma_wait<0>();
                float* odw = &o[0][0][0];
#pragma unroll
                for (int e = 0; e < 32; ++e) reg_fence(odw[e]);
#pragma unroll
                for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
              }
#pragma unroll
              for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
              lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
              cr[0] = nlo; cr[1] = nhi;
              dlo = nlo; dhi = nhi;
              rchk = false;
            }
          }
        }
        }   // (pack / check loop)
#undef EXQ
        if constexpr (PVSPLIT) {   // each half of P goes to the tensor cores as soon as it is packed
          float* od = &o[0][0][0];
          if constexpr (LSYNCN) {   // every warp's V^T for this tile written (and visible to the async proxy)
            if (kk == 0) {
              fence_proxy_async();
              wgsync(wgi);
            }
          }
          if (kk == 0) {
#pragma unroll
            for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
            for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
          }
#pragma unroll
          for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pa[kk][e]));
          wgmma_fence();
          if constexpr (ADDR) wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);
          else wgmma_m64n72k32_e4m3(od, lacc, pa[kk], desc_sw64(smem_u32(vtb) + 32 * kk));
          wgmma_commit();
        }
      }
      if constexpr (TURN && OKC_TURN == 1) {   // the other head's turn (head 1 skips its last hand-back)
        if (!(hk == 1 && i == ntiles - 1)) bar_arrive_n(6 - hk, 256);
      }
      if constexpr (TURN && OKC_TURN == 2) {
        if (hk == 0 && jj == 0) bar_arrive_n(6, 256);
      }
      float* od = &o[0][0][0];
      if constexpr (PVSPLIT) {
        if constexpr (OKC_PVSPLIT == 1) {   // done before the next tile (no wgmma in flight across the loop edge)
          wgmma_wait<0>();
#pragma unroll
          for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
          for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
          for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
        }
      } else {
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
      for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
      if constexpr (PTR) mbar_wait_full(&S.vtf[i & 1], (i >> 1) & 1);   // this tile's V^T is written
      wgmma_fence();
      if constexpr (ADDR) {
        wgmma_m64n72k32_e4m3(od, lacc, pa[0], vdesc_c);
        wgmma_m64n72k32_e4m3(od, lacc, pa[1], vdesc_c + 2);
      } else {
        const uint32_t vtaddr = smem_u32(vtb);
        wgmma_m64n72k32_e4m3(od, lacc, pa[0], desc_sw64(vtaddr));
        wgmma_m64n72k32_e4m3(od, lacc, pa[1], desc_sw64(vtaddr + 32));
      }
      wgmma_commit();
      if (OKC_PV8SYNC) {
        wgmma_wait<0>();
#pragma unroll
        for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
      }
      }   // (!PVSPLIT)
    } else {
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const uint32_t a0 = ex2h2(fmaf(s[8 * ks], ssc, -dlo), fmaf(s[8 * ks + 1], ssc, -dlo));
      const uint32_t a1 = ex2h2(fmaf(s[8 * ks + 2], ssc, -dhi), fmaf(s[8 * ks + 3], ssc, -dhi));
      const uint32_t a2 = ex2h2(fmaf(s[8 * ks + 4], ssc, -dlo), fmaf(s[8 * ks + 5], ssc, -dlo));
      const uint32_t a3 = ex2h2(fmaf(s[8 * ks + 6], ssc, -dhi), fmaf(s[8 * ks + 7], ssc, -dhi));
      const int mi = lane >> 3;
      const int key = 16 * ks + (mi & 1) * 8 + (lane & 7);
#pragma unroll
      for (int dp = 0; dp < 4; ++dp) {
        uint32_t b0a, b1a, b0b, b1b;
        ldsm_x4_t(v16b + key * 128 + (((2 * dp + (mi >> 1)) ^ (key & 7)) << 4), b0a, b1a, b0b, b1b);
        mma_f16(o[0][2 * dp], a0, a1, a2, a3, b0a, b1a);
        mma_f16(o[0][2 * dp + 1], a0, a1, a2, a3, b0b, b1b);
      }
      mma_f16(lacc, a0, a1, a2, a3, ONES, ONES);
    }
    }
    PROF_MARK(5);
    PROF_TILE;
    if (i == 0) DBG(13);
    if constexpr (F2) {
      i_cur = S.nxt[wgi][(cnt2 + 1) & 1];   // written before this tile's warpgroup barrier
      ++cnt2;
    }
    if constexpr (ADDR) {
      if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
      vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
      vdesc_c ^= vdesc_x;
    }
  }
  PROF_DUMP;
  if constexpr ((OKC_PVW && !OKC_PROF) || PV8) {
  wgmma_wait<0>();
  if constexpr (PV8) {
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
  }
  {
    float* od = &o[0][0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  }
  }
  m_r[0] = first ? -INFINITY : cr[0];
  m_r[1] = first ? -INFINITY : cr[1];
  l_r[0] = 0.25f * lacc[0];   // every lane of the quad holds the full row sum; the epilogue quad-sums
  l_r[1] = 0.25f * lacc[2];
  if constexpr (F2) {   // stream 1's warpgroup of each head hands its state to stream 0's (same rows)
    csync<WS, NT>();    // every tile of the segment is consumed: the K stages are free scratch
    float* xs = reinterpret_cast<float*>(S.k) + (hk * 128 + (tid & 127)) * 37;
    if (sid == 1) {
      xs[0] = m_r[0]; xs[1] = m_r[1]; xs[2] = l_r[0]; xs[3] = l_r[1];
#pragma unroll
      for (int t = 0; t < 8; ++t)
#pragma unroll
        for (int e = 0; e < 4; ++e) xs[4 + 4 * t + e] = o[0][t][e];
    }
    csync<WS, NT>();
    if (sid == 0) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float m1 = xs[r], mm = fmaxf(m_r[r], m1);
        const float f0 = (m_r[r] == -INFINITY) ? 0.f : ex2(m_r[r] - mm);
        const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
        m_r[r] = mm;
        l_r[r] = l_r[r] * f0 + xs[2 + r] * f1;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          o[0][t][2 * r] = o[0][t][2 * r] * f0 + xs[4 + 4 * t + 2 * r] * f1;
          o[0][t][2 * r + 1] = o[0][t][2 * r + 1] * f0 + xs[4 + 4 * t + 2 * r + 1] * f1;
        }
      }
    }
  }
  }

  DBG(3);
  // ---- merge: rescale to the fixed reference 2^0 and accumulate with FP32 atomics ----
  bool do_red = true;
  if constexpr (Cfg<L, FLAT>::F2) do_red = (warp >> 3) == 0;   // stream 1's state was merged into stream 0
  if (L == 1 && !CONT && !(OKC_NOXCH1 && !M_CL)) {
    // warps 2,3 (second key half) hand their state to warps 0,1 (same heads) through shared memory
    // (OKC_NOXCH1: outside cluster mode both halves add their own rescaled state to the workspace instead)
    cp_wait<0>();
    csync<WS, NT>();
    float* xs = reinterpret_cast<float*>(S.k) + ((warp & 1) * 32 + lane) * 18;
    if (wsub == 1) {
      xs[0] = m_r[0];
      xs[1] = l_r[0];
#pragma unroll
      for (int t = 0; t < 8; ++t) { xs[2 + 2 * t] = o[0][t][0]; xs[3 + 2 * t] = o[0][t][1]; }
    }
    csync<WS, NT>();
    if (wsub == 0) {
      const float m1 = xs[0], l1 = xs[1];
      const float mm = fmaxf(m_r[0], m1);
      const float f0 = (m_r[0] == -INFINITY) ? 0.f : ex2(m_r[0] - mm);
      const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
      m_r[0] = mm;
      l_r[0] = l_r[0] * f0 + l1 * f1;
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        o[0][t][0] = o[0][t][0] * f0 + xs[2 + 2 * t] * f1;
        o[0][t][1] = o[0][t][1] * f0 + xs[3 + 2 * t] * f1;
      }
    } else {
      do_red = false;
    }
  }
  if (M_CL) {
    cp_wait<0>();
    csync<WS, NT>();
    float* PB = reinterpret_cast<float*>(S.k);
    float* PL = PB + L * 16 * 64;
    // two tile streams (Cfg::S2): stream 0 writes its rows, then stream 1 (same rows) adds its own
#pragma unroll 1
    for (int ph = 0; ph < (Cfg<L, FLAT>::S2 ? 2 : 1); ++ph) {
    if (ph == 1) csync<WS, NT>();
    const bool mine = !Cfg<L, FLAT>::S2 || (warp >> 3) == ph;
#pragma unroll
    for (int r = 0; r < NROW; ++r) {
      const int mt = r >> 1, hf = r & 1;
      const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
      const int row = j * 16 + hk * 8 + g;
      const float lsum = quad_sum(l_r[r]);
      if (do_red && mine) {
        const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
        if constexpr (L == 1) {   // permuted dims: n-tile t, column c <-> dim 16*tig + 8*c + t
#pragma unroll
          for (int c = 0; c < 2; ++c)
#pragma unroll
            for (int t4 = 0; t4 < 8; t4 += 4)
              *reinterpret_cast<float4*>(&PB[row * 64 + 16 * tig + 8 * c + t4]) =
                  make_float4(o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                              o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
        } else {                  // natural dims: n-tile t, column c <-> dim 8*t + 2*tig + c
#pragma unroll
          for (int t = 0; t < 8; ++t) {
            float2* d2 = reinterpret_cast<float2*>(&PB[row * 64 + 8 * t + 2 * tig]);
            const float2 pv = ph ? *d2 : make_float2(0.f, 0.f);
            *d2 = make_float2(pv.x + o[mt][t][2 * hf] * f, pv.y + o[mt][t][2 * hf + 1] * f);
          }
        }
        if (tig == 0) PL[row] = (ph ? PL[row] : 0.f) + lsum * f;
      }
    }
    }
    csync<WS, NT>();
    cluster_finish<L>(p, S, b, pair, n_keys, chunk);
    return true;
  }
  if (do_red) {   // (one branch, not one per row: the post-loop merge runs straight-line from a cold cache)
#pragma unroll
  for (int r = 0; r < NROW; ++r) {
    const int mt = r >> 1, hf = r & 1;
    const int j = (L == 1) ? 0 : 2 * (wsub + mt) + hf;
    const int hh = hk * 8 + g;
    const float lsum = quad_sum(l_r[r]);
    const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(fminf(m_r[r], 126.f));
    float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
    if constexpr (L == 1) {
#pragma unroll
      for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int t4 = 0; t4 < 8; t4 += 4)
          red_v4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
                 o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
    } else if constexpr (OKC_RED4) {
      // 16-byte atomics (half the L2 atomic operations of 8-byte ones): lane pairs (tig, tig ^ 1) swap halves so
      // each lane holds 4 consecutive dims: even tig keeps t even, odd tig keeps t odd (dims 8t + 4(tig >> 1) + 0..3)
      const bool odd = tig & 1;
#pragma unroll
      for (int t = 0; t < 8; t += 2) {
        // mine: (t, 2tig..2tig+1) and (t+1, same); partner's: same t's at 2(tig^1)..
        const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
        const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
        // even lane sends its t+1 pair, odd lane sends its t pair
        const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        // even lane: t (dims 2tig, 2tig+1, then the partner's); odd lane: t+1 (the partner's, then mine) -- selects,
        // one atomic, no branch
        red_v4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
      }
    } else {
#pragma unroll
      for (int t = 0; t < 8; ++t) red_v2(acc + 8 * t + 2 * tig, o[mt][t][2 * hf] * f, o[mt][t][2 * hf + 1] * f);
    }
    if (tig == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
  }
  }
  if (OKC_MRGDBG) DBG(7);   // (debug: reds issued)
  // OKC_MERGE2 (last-CTA finalizes): no per-thread fences; one acq_rel atomic by thread 0 after the CTA barrier
  // releases every thread's reds (cumulativity through bar.sync, as CUTLASS's semaphore release) and acquires the
  // others' for the last CTA's reads
  constexpr bool MRG2 = OKC_MERGE2;   // (the cluster path returned above)
  const bool mode1 = !((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) && !(!FLAT && M_COOP);
  // OKC_MERGE3: the same for the cooperative grids (the barrier's arrive is an acq_rel atomic after a CTA barrier)
  if (!((MRG2 && mode1) || (OKC_MERGE3 && !mode1))) gpu_fence();
  csync<WS, NT>();
  if (OKC_MRGDBG) DBG(6);   // (debug: every thread's reds performed)
  if ((FLAT && (L == 8 || OKC_FLATCOOP1C)) && M_COOP) {
    // flat cooperative mode: every request is finalized after all CTAs have merged all their segments
    DBG(4);
  } else if (!FLAT && M_COOP) {
    // ---- all splits of this (request, kv pair) are resident: wait for every split's merge, then each
    // CTA finalizes its own slice of the rows (instead of one CTA doing all of them)
    // (the slice arithmetic first: it does not depend on the merge, so its divisions leave the barrier's chain)
    const int split_idx = (int)blockIdx.x;
    int nact = (OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && ((n_keys + 63) >> 6) >= 2 * p.n_splits)
                   ? p.n_splits : fdiv_i(n_keys + chunk - 1, chunk);    // splits with keys
    int R = fdiv_i(L * 16 + nact - 1, nact);          // rows per CTA
    // OKC_PINDIV: keep both divisions above the barrier wait (ptxas otherwise sinks them below the spin, where
    // they are first used: scout's v200 census found them after the poll); volatile asm keeps program order
    if (OKC_PINDIV) asm volatile("" : "+r"(nact), "+r"(R));
    if (tid == 0 && (OKC_SENSE || OKC_SENSE2)) {
      // sense-reversing barrier: the last split to arrive resets the key counter and flips this request's flag;
      // the others wait for the flip (no departure counter: no extra atomic round trip after the finalize).
      // OKC_SENSE2: the flag was read in the prologue (it can only flip after every split has arrived)
      int* flag = p.ws_cnt + 24576 + bp;
      int sense;
      if (OKC_SENSE2) sense = S.sense;
      else asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(sense) : "l"(flag) : "memory");
      const int mine = end - start;
      int old;   // acq_rel: the last arrival synchronizes with every earlier one, then releases the flag
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
      if (old + mine == n_keys) {
        p.ws_cnt[bp] = 0;
        asm volatile("st.release.gpu.global.s32 [%0], %1;\n" ::"l"(flag), "r"(sense ^ 1) : "memory");
      } else {
        int v;
        SPIN_T0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(flag) : "memory");
          if (v != sense) break;
          SPIN_CHECK;
          __nanosleep(64);
        }
      }
    } else if (tid == 0 && OKC_PARITY) {
      // two key counters alternating per launch (parity = this slot's epoch, read in the prologue): the last split
      // to arrive resets the OTHER counter (unused until the next launch) and bumps the epoch, so nobody needs a
      // departure counter (no atomic round trip at the very end of the kernel)
      const int ep = S.sense;
      int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
      const int mine = end - start;
      int old;
      if constexpr (OKC_MERGE3) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
      else old = atomicAdd(c, mine);
      if (old + mine == n_keys) {
        p.ws_cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
        p.ws_cnt[24576 + bp] = ep + 1;
      } else {
        int v;
        SPIN_T0;
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
          if (v >= n_keys) break;
          SPIN_CHECK;
          __nanosleep(64);
        }
      }
    } else if (tid == 0) {
      atomicAdd(p.ws_cnt + bp, end - start);
      int v;
      SPIN_T0;
      for (int spin = 0;; ++spin) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + bp) : "memory");
        if (v >= n_keys) break;
        SPIN_CHECK;
        if (OKC_SPINDBG && spin > (1 << 20)) {   // debug builds: report and give up instead of hanging
          printf("coop wait stuck: block (%d,%d,%d) bp %d counter %d n_keys %d start %d end %d\n", blockIdx.x,
                 blockIdx.y, blockIdx.z, bp, v, n_keys, start, end);
          break;
        }
        __nanosleep(64);
      }
    }
    csync<WS, NT>();
    DBG(4);
    const int r_lo = split_idx * R, r_hi = min(L * 16, r_lo + R);
    const int part = tid & 7;
    for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {   // warp-uniform trip count (shuffles below)
      const int rr = rbase + (tid >> 3);
      const bool act = rr < r_hi;
      const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
      const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                             : make_uint4(0, 0, 0, 0);
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
    if (!OKC_SENSE && !OKC_SENSE2 && !OKC_PARITY) {
      csync<WS, NT>();
      if (tid == 0) {   // the last CTA out resets both counters (every CTA has left the wait by then)
        const int old = atomicAdd(p.ws_cnt + 16384 + bp, 1);
        if (old + 1 == nact) {
          p.ws_cnt[bp] = 0;
          p.ws_cnt[16384 + bp] = 0;
        }
      }
    }
    DBG(5);
  } else {
  if (tid == 0) {
    const int mine = end - start;
    int old;
    if constexpr (MRG2) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
    else old = atomicAdd(p.ws_cnt + bp, mine);
    S.flag = (old + mine == n_keys);
  }
  csync<WS, NT>();
  DBG(4);
  if (S.flag) {
  if constexpr (!MRG2) gpu_fence();
  DBG(14);

  // ---- last CTA: sum the copies, normalize, rmsnorm * sigmoid(gate), store; reset the workspace ----
  if (p.nc == 1) {
    fin_nc1<L, NT>(p, b, pair, bp, vscale, 0);
  } else
  {
    const int part = tid & 7;
    for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
      const int j = rr >> 4, hh = rr & 15;
      float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      float lsum = 0.f;
      // gate row in flight with the copies (one L2 round trip per row instead of two)
      const uint4 graw = *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
      sum_copies<L>(p, bp, j, hh, part, true, y, lsum);
      const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
      ss = oct_sum(ss);
      const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
      uint4 ov;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 gt = __bfloat1622float2(g2[e]);
        const float s0 = sigm(gt.x), s1 = sigm(gt.y);
        __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
        ow[e] = *reinterpret_cast<uint32_t*>(&r2);
      }
      *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
    }
  }
  if (tid == 0) p.ws_cnt[bp] = 0;
  DBG(5);
  if (p.dbg && tid == 0) p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 6] = 1;
  }
  }
  if constexpr (CONT) csync<WS, NT>();   // consumers' shared memory is reused by the next segment
  else __syncthreads();                   // shared memory is reused by the next segment
  }
  return true;
}

// Flat grids whose CTAs are all resident: once every CTA has merged all its segments (grid-wide count),
// each CTA finalizes its own slice of all requests' rows (sum the copies, normalize, rmsnorm * gate, store,
// zero the workspace). Runs on the NT consumer threads; the last CTA out resets the two counters.
template <int L, bool WS, int NT>
__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s) {
  const int tid = threadIdx.x;
  pdl_wait();   // a CTA without segments has not waited yet (the gate rows are qkv)
  const int G = gridDim.x * gridDim.y * gridDim.z;
  const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  int* cnt = p.ws_cnt + 30000;
  if constexpr (!OKC_MERGE3) gpu_fence();   // (OKC_MERGE3: thread 0's acq_rel arrive releases the CTA's reds)
  csync<WS, NT>();
  constexpr bool PAR = OKC_PARITY;
  if (tid == 0 && PAR) {
    // two grid counters alternating per launch (parity = the epoch thread 0 read at kernel start): the last CTA
    // to arrive resets the other counter and bumps the epoch; no departure counter at the end of the kernel
    cp_wait<0>();
    const int ep = *reinterpret_cast<const volatile int*>(sense_s);
    int* ac = p.ws_cnt + 30020 + (ep & 1);
    int old;
    if constexpr (OKC_MERGE3) asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
    else old = atomicAdd(ac, 1);
    if (old + 1 == G) {
      p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
      p.ws_cnt[30022] = ep + 1;
      if (OKC_W0ENABLE) {   // the per-SM rank registration (read by every CTA at kernel start, before arriving here)
        cnt[2] = 0;
        cnt[3] = 0;
        for (int k = 0; k < 8; ++k) p.ws_cnt[30030 + k] = 0;
        for (int i = 0; i < G / 2 && i < 1700; ++i) p.ws_cnt[31000 + i] = 0;
      }
    } else {
      int v;
      SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ac) : "memory");
        if (v >= G) break;
        SPIN_CHECK;
        __nanosleep(64);
      }
    }
  } else if (tid == 0 && OKC_SENSE) {   // sense-reversing grid barrier (flag at cnt[8]): no departure counter
    int sense;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(sense) : "l"(cnt + 8) : "memory");
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(cnt) : "memory");
    if (old + 1 == G) {
      cnt[0] = 0;
      asm volatile("st.release.gpu.global.s32 [%0], %1;\n" ::"l"(cnt + 8), "r"(sense ^ 1) : "memory");
    } else {
      int v;
      SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt + 8) : "memory");
        if (v != sense) break;
        SPIN_CHECK;
        __nanosleep(64);
      }
    }
  } else if (tid == 0) {
    atomicAdd(cnt, 1);
    int v;
    SPIN_T0;
    for (;;) {
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt) : "memory");
      if (v >= G) break;
      SPIN_CHECK;
      __nanosleep(64);
    }
  }
  csync<WS, NT>();
  const int pairs = p.Hkv >> 1;
  const int rows = p.B * pairs * L * 16;
  const int R = fdiv_i(rows + G - 1, G);
  const int r_lo = c * R, r_hi = min(rows, r_lo + R);
  const float vscale = __ldg(p.v_scale);
  const int part = tid & 7;
  for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {   // warp-uniform trip count (shuffles below)
    const int r = rbase + (tid >> 3);
    const bool act = r < r_hi;
    const int bp = act ? r / (L * 16) : 0, rr = act ? r % (L * 16) : 0;
    const int j = rr >> 4, hh = rr & 15;
    const int b = (pairs == 1) ? bp : fdiv_i(bp, pairs), pair = bp - b * pairs;
    const uint4 graw = act ? *reinterpret_cast<const uint4*>(p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
                           : make_uint4(0, 0, 0, 0);
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float lsum = 0.f;
    sum_copies<L>(p, bp, j, hh, part, act, y, lsum);
    const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
    float ss = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { y[e] = pr8(y[e] * inv); ss += y[e] * y[e]; }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
    uint4 ov;
    uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 gt = __bfloat1622float2(g2[e]);
      const float s0 = sigm(gt.x), s1 = sigm(gt.y);
      __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
      ow[e] = *reinterpret_cast<uint32_t*>(&r2);
    }
    if (act) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
  }
  if (!OKC_SENSE && !PAR) {
    csync<WS, NT>();
    if (tid == 0) {
      const int old = atomicAdd(cnt + 1, 1);
      if (old + 1 == G) {
        cnt[0] = 0;
        cnt[1] = 0;
        cnt[2] = 0;   // weighted partition: arrivals, placement flag, per-SM ranks
        cnt[3] = 0;
        for (int i = 0; i < G / 2 && i < 1700; ++i) p.ws_cnt[31000 + i] = 0;
      }
    }
  }
}

template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(Cfg<L, FLAT>::NTX, Cfg<L, FLAT>::MINB) attn_kernel(const __grid_constant__ Params p) {
  constexpr int NT = Cfg<L, FLAT>::NT;
  constexpr int STAGES = Cfg<L, FLAT>::STAGES;
  constexpr int IDX_SLOTS = 2 * STAGES;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // 1024-byte aligned base: the 128B-swizzled tiles must start on swizzle-pattern boundaries (wgmma)
  Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
  const int pair = blockIdx.z;
  DBG(0);
  if (p.pf_chunk && threadIdx.x == 0) {
    const uint8_t* src = p.pf + (size_t)(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * p.pf_chunk;
    for (unsigned o = 0; o < p.pf_chunk; o += 32768u) {
      const unsigned n = min(32768u, p.pf_chunk - o);
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src + o), "r"(n) : "memory");
    }
  }
  if (!FLAT) {
    // grid (n_splits, B): request b, split s of its window / context
    const int split = blockIdx.x, b = blockIdx.y;
    // OKC_SPEC (MODE | 8 builds, chosen by the host for one request with page size 1): SGLang's FA3 backend builds
    // page_table = req_to_token[req_pool_indices, :max_seq_len_k] (sglang/srt/layers/attention/
    // flashattention_backend.py, init_forward_metadata: decode / target-verify paths), so with one request its row
    // is exactly seq_len + q_len entries wide. The page table's width is a shape: speculate seq = width - q_len and
    // issue the window's page indices in the same trip as cache_seqlens; the real length is checked (segment) before
    // the indices are used for any K/V address or any softmax work, and a miss re-runs everything with the real one
    const int seq_ld = __ldg(p.seq_lens + b);
    constexpr bool SPEC = (MODE & 8) != 0;
    int seq = SPEC ? p.max_pages - L : seq_ld;
    for (;;) {
    const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
    const int n_keys = seq + L - lo;
    int chunk = fdiv_i(n_keys + p.n_splits - 1, p.n_splits);
    chunk = (chunk + 15) & ~15;
    // plain split-KV: whole tiles per split (the per-CTA tile count is what costs); trailing splits may get no keys:
    // they skip the workspace merge (the merge counts keys, the cooperative finalize counts the splits with keys).
    // Not for clusters (an empty cluster CTA still runs the cluster epilogue: measured slower)
    if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
      const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
      // OKC_MAGICDIV: ceil(2^32 / n_splits) from the host (exact for ntl < 2^20, n_splits <= 1024): one IMAD.HI instead
      // of the ~20-instruction fdiv_i on the once-path (scout's census)
      if constexpr (OKC_MAGICDIV) chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
      else chunk = fdiv_i(ntl, p.n_splits) << 6;
    }
    int start = lo + split * chunk;
    int end = min(seq + L, start + chunk);
    // OKC_UNEV: splits beyond the SM count share an SM with an earlier split, which gets the warp schedulers'
    // priority: the first-wave splits take w0/1024 of a second-wave split's tiles (only when every split still gets
    // at least one tile, so all splits have keys and the cooperative finalize counts all of them)
    const int unev_tiles = (n_keys + 63) >> 6;
    const bool unev = OKC_UNEV && (MODE & 3) == 3 && p.unev > 0 && unev_tiles >= 2 * p.n_splits;
    if (unev) {
      const int H = p.unev;
      const long long wn = (long long)p.w0 * min(p.n_splits, H) + 1024LL * max(0, p.n_splits - H);
      const long long w_s = (long long)p.w0 * min(split, H) + 1024LL * max(0, split - H);
      const long long w_e = (long long)p.w0 * min(split + 1, H) + 1024LL * max(0, split + 1 - H);
      start = lo + (int)(unev_tiles * w_s / wn) * 64;
      end = min(seq + L, lo + (int)(unev_tiles * w_e / wn) * 64);
    }
    if (start >= end) {
      if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }   // (OKC_SPEC: an empty split only on the real length)
      if ((MODE & 3) == 0 ? p.cs > 1 : (MODE & 3) == 2) {   // still part of its cluster: contributes an empty partial, finalizes its slice
        pdl_wait();     // (the gate rows are qkv)
        cluster_stage_gate<L>(p, S, b, pair);
        if (threadIdx.x == 0) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
        cp_commit();
        float* PB = reinterpret_cast<float*>(S.k);
        float* PL = PB + L * 16 * 64;
        for (int e = threadIdx.x; e < L * 16 * 64; e += NT) PB[e] = 0.f;
        for (int e = threadIdx.x; e < L * 16; e += NT) PL[e] = 0.f;
        cp_wait<0>();
        __syncthreads();
        cluster_finish<L>(p, S, b, pair, n_keys, chunk);
      }
      return;
    }
    if (segment<L, FLAT, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, split - fdiv_i(split, p.nc) * p.nc,
                                  chunk, 0, SPEC ? seq_ld : seq))
      return;
    seq = seq_ld;   // (OKC_SPEC miss: today's path with the real length)
    }
  }
  if constexpr (FLAT && (L == 8 || OKC_FLATCOOP1C) && OKC_PARITY) {
    if (p.coop && threadIdx.x == 0) {   // the grid barrier's epoch, long before it is needed
      cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
      cp_commit();
    }
  }
  // OKC_W0EARLY: the per-SM registration's atomics go out from warp 1 while warp 0 builds the prefix sums
  const bool w0on = OKC_W0ENABLE && p.coop && p.resident && p.w0 != 1024 && gridDim.y * gridDim.z == 1 && (gridDim.x & 1) == 0;
  // OKC_W0L1: the same uneven per-SM shares for the non-cooperative (q_len 1) flat grids. No grid barrier ends those,
  // so the registration state is generation-tagged: a monotonic launch counter picks one of two state copies, and
  // the launch's last registrant clears the other copy (the previous launch's) for the next launch
  const bool w0g = OKC_W0L1 && OKC_W0ENABLE && !p.coop && p.resident && p.w0 != 1024;
  int w0g_rank = 2, w0g_par = 0, w0g_gen = 0;
  unsigned w0_smid = 0;
  int w0_rank = 0;
  if (OKC_W0EARLY && w0on && threadIdx.x == 32) {
    asm volatile("mov.u32 %0, %%smid;" : "=r"(w0_smid));
    const int Gx = gridDim.x;
    w0_rank = ((int)w0_smid < Gx / 2) ? atomicAdd(p.ws_cnt + 31000 + w0_smid, 1) : 2;
    if (w0_rank >= 2 || OKC_W0FORCEBAD) atomicExch(p.ws_cnt + 30003, 1);
    if (OKC_W0BID && w0_rank < 2) p.ws_cnt[31200 + 2 * w0_smid + w0_rank] = (int)blockIdx.x + 1;
    gpu_fence();
    atomicAdd(p.ws_cnt + (OKC_W0SPREAD ? 30030 + (blockIdx.x & 7) : 30002), 1);   // (8 counters: no single hot address)
  }
  if (w0g && threadIdx.x == 32) {
    unsigned smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    const int Gx = gridDim.x;
    const unsigned og = (unsigned)atomicAdd(p.ws_cnt + 32000, 1);   // launch generation (G registrants per launch)
    w0g_gen = (int)(og / (unsigned)Gx);
    w0g_par = w0g_gen & 1;
    if (og % (unsigned)Gx == (unsigned)Gx - 1) {   // the launch's last registrant: clear the copy the next launch uses
      for (int i = 0; i < Gx / 2; ++i) p.ws_cnt[32010 + (w0g_par ^ 1) * 136 + i] = 0;
      p.ws_cnt[32002 + (w0g_par ^ 1)] = 0;
    }
    w0g_rank = ((int)smid < Gx / 2) ? atomicAdd(p.ws_cnt + 32010 + w0g_par * 136 + smid, 1) : 2;
    if (w0g_rank >= 2 || OKC_W0FORCEBAD) atomicExch(p.ws_cnt + 32002 + w0g_par, 1);
    if (w0g_rank < 2) p.ws_cnt[32300 + 2 * smid + w0g_rank] = (int)blockIdx.x + 1;
    __threadfence();
    atomicAdd(p.ws_cnt + 32001, 1);   // registered (monotonic: launch g is complete at (g + 1) * G)
    w0g_rank = (w0g_rank & 3) | ((int)smid << 2);
  }
  // grid (G): CTA c takes keys [c*T/G, (c+1)*T/G) of all requests' keys laid end to end (equal work)
  // OKC_FPART: warp 0 computes the key range and the segment list right after its prefix sums (one request per lane)
  constexpr bool fpart = OKC_FPART && L == 1 && !OKC_W0ENABLE && !OKC_W0L1 && OKC_WSPLIT == 500 && !OKC_BALPART &&
                         !OKC_SWAPHALF && !OKC_DYN;   // (compile time: no run-time branch in the main flow)
  if constexpr (OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR) {
    if (threadIdx.x == 32) {   // the first segment's stage barriers (segment() skips its init for that segment)
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], Cfg<L, FLAT>::F2 ? 8 : (OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32));
      }
      mbar_fence_init();
    }
  }
  if (threadIdx.x < 32) {
    int run = 0;
    int incl_l = 0, n_l = 0, seq_l = 0;
    for (int b0 = 0; b0 < p.B; b0 += 32) {
      const int b = b0 + (int)threadIdx.x;
      int n = 0;
      if (b < p.B) {
        const int seq = __ldg(p.seq_lens + b);
        const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
        n = seq + L - lo;
        seq_l = seq;
      }
      int incl = n;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, incl, o);
        if ((int)threadIdx.x >= o) incl += t;
      }
      if (b < p.B) S.cum[b + 1] = run + incl;
      run += __shfl_sync(0xffffffffu, incl, 31);
      incl_l = incl;
      n_l = n;
    }
    if (threadIdx.x == 0) S.cum[0] = 0;
    if (fpart && p.B > 32) {   // many requests: the generic partition by lane 0 (after the whole prefix sum)
      __syncwarp();
      if (threadIdx.x == 0) {
        constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
        const int64_t Tg = (int64_t)S.cum[p.B] + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
        int csg = (int)((int64_t)blockIdx.x * Tg / gridDim.x), ceg = (int)((int64_t)(blockIdx.x + 1) * Tg / gridDim.x);
        if (SEGKF > 0) {
          auto vmapg = [&](int v) -> int {
            int lo_b = 0, hi_b = p.B - 1;
            while (lo_b < hi_b) {
              const int mid = (lo_b + hi_b + 1) >> 1;
              if (S.cum[mid] + mid * SEGKF <= v) lo_b = mid; else hi_b = mid - 1;
            }
            return min(v - lo_b * SEGKF, S.cum[lo_b + 1]);
          };
          csg = vmapg(csg);
          ceg = vmapg(ceg);
        }
        int b = 0, n = 0;
        while (S.cum[b + 1] <= csg) ++b;
        for (; b < p.B && S.cum[b] < ceg && n < MAXSEG; ++b) {
          S.seg[n][0] = b;
          S.seg[n][1] = max(csg, S.cum[b]) - S.cum[b];
          S.seg[n][2] = min(ceg, S.cum[b + 1]) - S.cum[b];
          ++n;
        }
        S.nseg = n;
        S.fcs = csg;
        S.fce = ceg;
      }
    } else if (fpart) {   // (one iteration above: lane b holds cum[b + 1] = incl_l, cum[b] = incl_l - n_l; lanes >= B: n = 0)
      const unsigned FULL = 0xffffffffu;
      const int lane_f = (int)threadIdx.x;
      constexpr int SEGKF = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
      const int excl = incl_l - n_l;
      const int64_t Tf = (int64_t)__shfl_sync(FULL, incl_l, 31) + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
      const int cf = blockIdx.x, Gf = gridDim.x;
      int csf = (int)((int64_t)cf * Tf / Gf), cef = (int)((int64_t)(cf + 1) * Tf / Gf);
      if (SEGKF > 0) {   // virtual -> real: the last request whose virtual start (cum[b] + b * SEGK) is <= v
        const int vstart = excl + lane_f * SEGKF;
        const unsigned ms = __ballot_sync(FULL, lane_f < p.B && vstart <= csf);
        const unsigned me = __ballot_sync(FULL, lane_f < p.B && vstart <= cef);
        const int bs = 31 - __clz(ms), be = 31 - __clz(me);   // (lane 0 always qualifies: virtual start 0)
        const int is = __shfl_sync(FULL, incl_l, bs), ie = __shfl_sync(FULL, incl_l, be);
        csf = min(csf - bs * SEGKF, is);
        cef = min(cef - be * SEGKF, ie);
      }
      // segment list: the requests with cum[b + 1] > cs and cum[b] < ce (a contiguous run of lanes)
      const bool in = lane_f < p.B && incl_l > csf && excl < cef;
      const unsigned mi = __ballot_sync(FULL, in);
      const int rank = __popc(mi & ((1u << lane_f) - 1u));
      if (in && rank < MAXSEG) {
        S.seg[rank][0] = lane_f;
        S.seg[rank][1] = max(csf, excl) - excl;
        S.seg[rank][2] = min(cef, incl_l) - excl;
      }
      if (lane_f == 0) {
        S.nseg = min(__popc(mi), MAXSEG);
        S.fcs = csf;
        S.fce = cef;
      }
      if (OKC_PTPF && mi != 0u && csf < cef) {   // the first segment's first STAGES tiles of page indices toward L2
        const int b0 = __ffs(mi) - 1;
        const int seqb = __shfl_sync(FULL, seq_l, b0), exb = __shfl_sync(FULL, excl, b0), inb = __shfl_sync(FULL, incl_l, b0);
        const int lob = p.window ? max(0, seqb + 1 - p.window) : 0;
        const int s0 = max(csf, exb) - exb + lob, s1 = min(cef, inb) - exb + lob;
        const int cend = min(min(s1, seqb), s0 + Cfg<L, FLAT>::STAGES * TILE);
        if (cend > s0) {
          const long long e0 = (long long)b0 * p.max_pages + (s0 >> p.lp);
          const long long e1 = (long long)b0 * p.max_pages + ((cend - 1) >> p.lp);
          const long long l0 = e0 >> 5, l1 = e1 >> 5;   // 128-byte lines of int32 page indices
          if (l0 + lane_f <= l1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((l0 + lane_f) << 5)));
        }
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) FPRO_STAMP(40);
  const int64_t T0 = S.cum[p.B];
  // OKC_SEGK: every request boundary costs a CTA that crosses it a whole extra segment (q staging, pipeline refill,
  // merge: ~7 us at q_len 8), so the shares are cut in a virtual key space with SEGK keys inserted before each
  // request after the first, then mapped back (a CTA crossing a boundary gets SEGK fewer real keys)
  constexpr int SEGK = (L == 8) ? OKC_SEGK8 : OKC_SEGK1;
  const int64_t T = T0 + (SEGK > 0 ? (int64_t)(p.B - 1) * SEGK : 0);
  const int c = blockIdx.x, G = gridDim.x;
  // (OKC_SWAPHALF, experiment: the first-dispatched half of the grid takes the second half of the keys)
  const int cpart = (OKC_SWAPHALF && (G & 1) == 0) ? (c + (G >> 1)) % G : c;
  int cs, ce;
  if constexpr (fpart) {   // (OKC_FPART: computed by warp 0)
    cs = S.fcs;
    ce = S.fce;
  } else {
    cs = (int)((int64_t)cpart * T / G);
    ce = (int)((int64_t)(cpart + 1) * T / G);
  }   // (a float-estimate + correction
  // version without the 64-bit division call measured slower: q_len 1 b16 full +3 us, likely code layout)
  if (OKC_WSPLIT != 500 && (G & 1) == 0 && gridDim.y * gridDim.z == 1) {
    // CTAs c and c + G/2 are dispatched to the same SM, and the first one dispatched runs faster: give the first
    // half of the grid OKC_WSPLIT per mille of the keys
    const int64_t Th = T * OKC_WSPLIT / 1000, H = G >> 1;
    if (c < H) { cs = (int)((int64_t)c * Th / H); ce = (int)((int64_t)(c + 1) * Th / H); }
    else { cs = (int)(Th + (int64_t)(c - H) * (T - Th) / H); ce = (int)(Th + (int64_t)(c + 1 - H) * (T - Th) / H); }
  }
  int vc = c;
  if (w0on) {
    // The two CTAs sharing an SM do not progress equally (the first one dispatched gets more issue slots), so
    // give the first one a larger share: slot 2 * SM + arrival rank. Every CTA waits until all have registered;
    // any SM with more than two (another kernel holding SMs) falls back to the even split.
    if (threadIdx.x == (OKC_W0EARLY ? 32 : 0)) {
      unsigned smid = w0_smid;
      int* reg = p.ws_cnt + 31000;
      int* arrive = p.ws_cnt + 30002;
      int* bad = p.ws_cnt + 30003;
      int rank = w0_rank;
      if (!OKC_W0EARLY) {
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        rank = ((int)smid < G / 2) ? atomicAdd(reg + smid, 1) : 2;
        if (rank >= 2 || OKC_W0FORCEBAD) atomicExch(bad, 1);   // (OKC_W0FORCEBAD: test the even-split fallback)
        if (OKC_W0BID && rank < 2) p.ws_cnt[31200 + 2 * smid + rank] = c + 1;   // who took this SM's slot
        gpu_fence();
        atomicAdd(OKC_W0SPREAD ? p.ws_cnt + 30030 + (c & 7) : arrive, 1);
      }
      int v;
      SPIN_T0;
      if (OKC_W0SPREAD) {   // every CTA registered: counter k holds the CTAs c with c % 8 == k
        for (int k = 0; k < 8; ++k) {
          const int need = (G - k + 7) >> 3;
          for (;;) {
            asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 30030 + k) : "memory");
            if (v >= need) break;
            SPIN_CHECK;
          }
        }
      } else {
        for (;;) {
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(arrive) : "memory");
          if (v >= G) break;
          SPIN_CHECK;
        }
      }
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(bad) : "memory");
      if (OKC_W0BID && !v) {   // rank by blockIdx order on the SM (the lower index gets the issue-slot priority)
        int other;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(other) : "l"(p.ws_cnt + 31200 + 2 * smid + (rank ^ 1)) : "memory");
        rank = (other > 0 && other - 1 < c) ? 1 : 0;
      }
      S.vidx = v ? -1 : (int)(smid * 2 + rank);
    }
    __syncthreads();
    if (S.vidx >= 0) {
      vc = S.vidx;
      const int64_t sp = vc >> 1, r = vc & 1;
      cs = (int)(T * (2048 * sp + r * p.w0) / (1024LL * G));
      ce = (int)(T * (2048 * sp + (r ? 2048 : p.w0)) / (1024LL * G));
    }
  }
  if (w0g) {
    if (threadIdx.x == 32) {
      const unsigned smid = (unsigned)w0g_rank >> 2;
      int rank = w0g_rank & 3;
      int v;
      const unsigned need = ((unsigned)w0g_gen + 1u) * (unsigned)G;
      SPIN_T0;
      for (;;) {
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 32001) : "memory");
        if ((int)((unsigned)v - need) >= 0) break;
        SPIN_CHECK;
      }
      asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + 32002 + w0g_par) : "memory");
      if (!v) {
        int other;
        asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(other) : "l"(p.ws_cnt + 32300 + 2 * smid + (rank ^ 1)) : "memory");
        rank = (other > 0 && other - 1 < c) ? 1 : 0;
      }
      S.vidx = v ? -1 : (int)(smid * 2 + rank);
    }
    __syncthreads();
    if (S.vidx >= 0) {
      vc = S.vidx;
      const int64_t sp = vc >> 1, r = vc & 1;
      cs = (int)(T * (2048 * sp + r * p.w0) / (1024LL * G));
      ce = (int)(T * (2048 * sp + (r ? 2048 : p.w0)) / (1024LL * G));
    }
  }
  if (SEGK > 0 && !fpart) {   // virtual -> real key positions
    auto vmap = [&](int v) -> int {
      int lo_b = 0, hi_b = p.B - 1;   // the last request whose virtual start is <= v
      while (lo_b < hi_b) {
        const int mid = (lo_b + hi_b + 1) >> 1;
        if (S.cum[mid] + mid * SEGK <= v) lo_b = mid; else hi_b = mid - 1;
      }
      return min(v - lo_b * SEGK, S.cum[lo_b + 1]);
    };
    cs = vmap(cs);
    ce = vmap(ce);
  }
  if (!(OKC_DYN && Cfg<L, FLAT>::WS) && cs >= ce) {
    if constexpr (L == 8 || OKC_FLATCOOP1C) {
      if (p.coop) {   // still part of the grid-wide finalize
        if constexpr (Cfg<L, FLAT>::WS) {
          if (threadIdx.x < Cfg<L, FLAT>::NT) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
        } else {
          flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
        }
      }
    }
    return;
  }
  if constexpr (Cfg<L, FLAT>::WS && OKC_TMAPG && OKC_PGCONT && (L == 1 || OKC_TMAPG8)) {
    // OKC_PGCONT: the page-index TMA ring's barriers set up once per launch; slots and phases continue across this
    // CTA's segments (no per-segment re-init of an mbarrier an earlier async copy completed)
    if (threadIdx.x == Cfg<L, FLAT>::NT) {
      for (int st = 0; st < 4; ++st) mbar_init_n(&S.pbar[st], 1);
      S.pgc = 0;
      mbar_fence_init();
    }
    __syncthreads();
  }
  if constexpr (Cfg<L, FLAT>::WS && OKC_CONT) {   // continuous pipeline: stage barriers set up once per launch
    if (threadIdx.x == 0) {
      for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
        mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
        mbar_init_n(&S.empty[st], OKC_XP_ARRALL ? Cfg<L, FLAT>::NT : Cfg<L, FLAT>::NT / 32);
      }
      mbar_fence_init();
    }
  }
  // segment list in shared memory (keeps the per-segment loop state out of registers)
  if (threadIdx.x == 0 && !fpart) {
    int b = 0, n = 0;
    while (S.cum[b + 1] <= cs) ++b;
    for (; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
      S.seg[n][0] = b;
      S.seg[n][1] = max(cs, S.cum[b]) - S.cum[b];
      S.seg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
      ++n;
    }
    S.nseg = n;
  }
  if (!fpart) __syncthreads();   // (OKC_FPART: warp 0 wrote the list before the barrier above)
  if (threadIdx.x == 0) FPRO_STAMP(41);
  const int nseg = S.nseg;
  auto run_segments = [&](auto role) {
    constexpr int R = decltype(role)::value;
    int tb = 0;
#pragma unroll 1
    for (int k = 0; k < nseg; ++k) {
      const int b = S.seg[k][0];
      const int seq = __ldg(p.seq_lens + b);
      const int lo = p.window ? max(0, seq + 1 - p.window) : 0;
      const int n_keys = seq + L - lo;
      const int s0 = S.seg[k][1] + lo, s1 = S.seg[k][2] + lo;
      const bool lead = OKC_SEGDBG && p.dbg && threadIdx.x == 0 && k < 2;
      const int dbase = (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 16 + 4 * k;
      if (lead) { p.dbg[dbase] = gtime(); p.dbg[dbase + 2] = s1 - s0; p.dbg[dbase + 3] = b; }
      if (s0 < s1) {
        segment<L, FLAT, R>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0,
                            OKC_CONT ? tb : 0, 0,
                            OKC_EARLYBAR && L == 1 && Cfg<L, FLAT>::WS && !OKC_CONT && !OKC_PTR && k == 0);
        tb += (s1 - s0 + TILE - 1) / TILE;
      }
      if (lead) p.dbg[dbase + 1] = gtime();
    }
    if constexpr (R == 1 && OKC_CONT) cp_wait<0>();   // the producer leaves with its copies landed
  };
  if constexpr (Cfg<L, FLAT>::WS) {
    // separate code for the two roles, so the producer warpgroup can hand its registers to the consumers
    if (threadIdx.x >= Cfg<L, FLAT>::NT) {
      if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::PREGS));
      run_segments(std::integral_constant<int, 1>());
    } else {
      if constexpr (OKC_SETMAXNREG) asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(Cfg<L, FLAT>::CREGS));
      run_segments(std::integral_constant<int, 2>());
      if constexpr (L == 8 || OKC_FLATCOOP1C) {
        if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT>(p, &S.sense);
      }
    }
  } else {
    run_segments(std::integral_constant<int, 0>());
    if constexpr (FLAT && (L == 8 || OKC_FLATCOOP1C)) {
      if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX>(p, &S.sense);
    }
  }
}

}  // namespace

template <int L>
void launch(const Params& p0, dim3 grid, cudaStream_t stream, int cs, bool clusters, bool pdl) {
  Params p = p0;
  p.pdlf = pdl ? 1 : 0;
  static bool init = false;
  const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
  const int sm = p.flat ? sm_f : sm_n;
  static int occ_c = 0, occ_f = 0, nsm = 0;
  static int occ_c1 = 0, occ_sp = 0, occ_sp1 = 0;   // (OKC_COOPGUARD) the coop ONE / SPEC / SPEC-ONE instances
  typedef void (*KernFn)(const Params);
  // per-request kernels, one build per launch mode (1 plain split-KV, 2 clusters, 3 cooperative); flat kernel
  // (slot 0, the run-time-mode build, only serves the sm_80 emulation of clusters: not built for sm_90)
  static const KernFn kn[4] = {attn_kernel<L, false, OKC_SM90 ? 2 : 0>, attn_kernel<L, false, 1>,
                               attn_kernel<L, false, 2>, attn_kernel<L, false, 3>};
  static const KernFn kn1[4] = {nullptr, attn_kernel<L, false, 5>, nullptr, attn_kernel<L, false, 7>};
  static const KernFn ksp[4] = {nullptr, attn_kernel<L, false, 9>, nullptr, attn_kernel<L, false, 11>};
  static const KernFn ksp1[4] = {nullptr, attn_kernel<L, false, 13>, nullptr, attn_kernel<L, false, 15>};
  if (!init) {
    for (int m = 1; m < 4; ++m)
      cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, (m == 2 && OKC_CLSM > sm_n) ? OKC_CLSM : sm_n);
    cudaFuncSetAttribute(kn1[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    cudaFuncSetAttribute(kn1[3], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    for (int m = 1; m < 4; m += 2) {
      cudaFuncSetAttribute(ksp[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
      cudaFuncSetAttribute(ksp1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
    }
    cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
    if (clusters) cudaFuncSetAttribute(kn[2], cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, kn[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, kn1[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp, ksp[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1, ksp1[3], Cfg<L, false>::NTX, sm_n);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f, attn_kernel<L, true>, Cfg<L, true>::NTX, sm_f);
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    init = true;
  }
  // the cooperative finalize waits for every split of a request: only when the whole grid is resident
  Params q = p;
  if (q.coop && (long long)grid.x * grid.y * grid.z > (long long)(p.flat ? occ_f : occ_c) * nsm) q.coop = 0;
  q.resident = (p.flat && grid.y * grid.z == 1 && (int)grid.x == 2 * nsm && occ_f >= 2) ? 1 : 0;
  q.unev = (OKC_UNEV && !p.flat && q.coop && p.w0 != 1024 && grid.y * grid.z == 1 && (int)grid.x > nsm &&
            (int)grid.x <= 2 * nsm) ? nsm : 0;
  const bool cl = cs > 1 && clusters;
  KernFn kern = p.flat ? (KernFn)attn_kernel<L, true> : kn[cl ? 2 : (q.coop ? 3 : 1)];
  if (!p.flat && !cl && !(OKC_UNEV && q.unev)) {
    // every split holds at most one tile: whole tiles per split (TCHUNK) and at least as many splits as the longest
    // request's tiles (sliding windows: window + L - 1 keys)
    const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                                    : (long long)p.max_pages * p.P;
    if (OKC_TCHUNK && (long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
  }
  // one request, page size 1: the speculative-length builds (OKC_SPEC; the kernel verifies and falls back)
  if (!p.flat && !cl && !(OKC_UNEV && q.unev) && p.B == 1 && p.P == 1 && p.max_pages >= L && (int)grid.y == 1) {
    const bool one = kern != kn[q.coop ? 3 : 1];
    kern = one ? ksp1[q.coop ? 3 : 1] : ksp[q.coop ? 3 : 1];
  }
  if (OKC_COOPGUARD && q.coop && !p.flat && !cl) {
    // the instance actually launched must hold the whole grid, else its grid barrier would wait forever
    int occ_k = occ_c;
    KernFn plain = kn[1];
    if (kern == kn1[3]) { occ_k = occ_c1; plain = kn1[1]; }
    if (kern == ksp[3]) { occ_k = occ_sp; plain = ksp[1]; }
    if (kern == ksp1[3]) { occ_k = occ_sp1; plain = ksp1[1]; }
    if ((long long)grid.x * grid.y * grid.z > (long long)occ_k * nsm) {
      q.coop = 0;
      kern = plain;
    }
  }
  if (!p.flat && cs > 1 && !clusters) kern = kn[0];   // (sm_80 emulation of clusters: run-time mode)
  if (cl || pdl) {
    // cluster dims and / or programmatic stream serialization (PDL: this grid may start while the preceding
    // kernel finishes; the kernel waits with griddepcontrol.wait before reading qkv)
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, 1, 1);
    cfg.dynamicSmemBytes = (cl && OKC_CLSM > sm) ? OKC_CLSM : sm;   // (OKC_CLSM: one cluster CTA per SM)
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    int na = 0;
    if (cl) {
      attr[na].id = cudaLaunchAttributeClusterDimension;
      attr[na].val.clusterDim.x = cs;
      attr[na].val.clusterDim.y = 1;
      attr[na].val.clusterDim.z = 1;
      ++na;
    }
    if (pdl) {
      attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr[na].val.programmaticStreamSerializationAllowed = 1;
      ++na;
    }
    cfg.attrs = attr;
    cfg.numAttrs = na;
    cudaLaunchKernelEx(&cfg, kern, q);
  } else {
    kern<<<grid, p.flat ? Cfg<L, true>::NTX : Cfg<L, false>::NTX, sm, stream>>>(q);
  }
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                   const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                   CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
// [rows, row_bytes] byte view of a cache, boxes of one 128-byte row (one KV pair), 128-byte swizzle
static CUtensorMap row_map(void* base, long long rows, long long row_bytes) {
  static EncodeTiledFn encode = nullptr;
  if (!encode) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled unavailable");
    encode = reinterpret_cast<EncodeTiledFn>(fn);
  }
  CUtensorMap m;
  cuuint64_t dims[2] = {(cuuint64_t)row_bytes, (cuuint64_t)rows};
  cuuint64_t strides[1] = {(cuuint64_t)row_bytes};
  cuuint32_t box[2] = {128, 1};
  cuuint32_t es[2] = {1, 1};
  const CUresult r = encode(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, base, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}

void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
         int64_t tma, int64_t pf_ptr, int64_t pf_bytes) {
  Params p;
  p.qkv = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
  p.seq_lens = seq_lens.data_ptr<int>();
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.page_table = page_table.data_ptr<int>();
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.inv_freq = inv_freq.data_ptr<float>();
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.ws_acc = ws_acc.data_ptr<float>();
  p.ws_l = ws_l.data_ptr<float>();
  p.ws_cnt = ws_cnt.data_ptr<int>();
  p.B = (int)B; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.P = (int)P;
  TORCH_CHECK(P > 0 && (P & (P - 1)) == 0, "page size must be a power of two");
  TORCH_CHECK(k_cache.numel() / (Hkv * 64) < (1LL << 31), "cache rows must fit in 31 bits");
  p.lp = 0;
  while ((1 << p.lp) < P) ++p.lp;
  p.max_pages = (int)page_table.size(1);
  p.window = (int)window; p.rope = (int)rope; p.n_splits = (int)n_splits; p.flat = (int)flat; p.nc = (int)nc;
  p.ns_magic = (n_splits >= 2 && n_splits <= 1024) ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
  TORCH_CHECK(n_splits <= 1024 || !OKC_MAGICDIV, "OKC_MAGICDIV: n_splits <= 1024");
  p.dbg = dbg.has_value() ? reinterpret_cast<long long*>(dbg->data_ptr<int64_t>()) : nullptr;
  p.cs = (int)cs; p.ncl = (int)ncl;
  p.scratch = scratch.data_ptr<float>();
  p.bar = bar.data_ptr<int>();
  p.ld_qkv = (int)qkv.size(-1);
  p.row_bytes = (int)(Hkv * 64);
  TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
  p.lrb = 0;
  while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
  p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;   // larger caches: 64-bit offsets
  TORCH_CHECK(!OKC_OFF32 || ws_acc.numel() < (1LL << 31), "OKC_OFF32: workspace too large");
  TORCH_CHECK(B * (Hkv / 2) <= 4096, "at most 4096 (request, kv pair) slots in the counter workspace");
  TORCH_CHECK(!OKC_OFF32 || qkv.numel() < (1LL << 31), "OKC_OFF32: qkv too large");
  TORCH_CHECK(!OKC_OFF32 || (out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)), "OKC_OFF32: out / page table too large");
  p.scale_log2 = (float)scale_log2;
  dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
  p.pf = reinterpret_cast<const uint8_t*>(pf_ptr);
  p.pf_chunk = pf_ptr ? (unsigned)((pf_bytes / ((int64_t)grid.x * grid.y * grid.z)) & ~15ll) : 0u;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  static int major = -1;
  if (major < 0) {
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  }
  p.tma = (OKC_TMA && (tma & 1) && major >= 9) ? 1 : 0;
  p.coop = OKC_COOP ? (int)((tma >> 1) & 1) : 0;
  p.w0 = (int)((tma >> 2) & 4095);
  if (p.w0 == 0) p.w0 = 1024;
  if (p.tma) {
    const long long rows = k_cache.numel() / (Hkv * 64);
    p.tk = row_map(k_cache.data_ptr(), rows, Hkv * 64);
    p.tv = row_map(v_cache.data_ptr(), rows, Hkv * 64);
  } else {
    memset(&p.tk, 0, sizeof(p.tk));
    memset(&p.tv, 0, sizeof(p.tv));
  }
  memset(&p.tpt, 0, sizeof(p.tpt));
  const bool pdl = ((tma >> 16) & 1) && major >= 9;   // programmatic dependent launch (off by default)
  if (L == 1) launch<1>(p, grid, stream, (int)cs, major >= 9, pdl);
  else launch<8>(p, grid, stream, (int)cs, major >= 9, pdl);
}
"""
ATT7_CPP_SRC = r"""
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
         torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
         torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
         int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
         std::optional<torch::Tensor> dbg, int64_t cs, int64_t ncl, torch::Tensor scratch, torch::Tensor bar,
         int64_t tma, int64_t pf_ptr, int64_t pf_bytes);
"""
_ATT7 = None


def _att7():
	global _ATT7
	if _ATT7 is None:
		import os
		from torch.utils.cpp_extension import load_inline
		major, minor = torch.cuda.get_device_capability()
		arch = f"{major}{minor}" + ("a" if major >= 9 else "")
		os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}" + ("a" if major == 9 else "")
		_ATT7 = load_inline(name=(f"muse_att_v298w1pf_{arch}_S2r") + "_S2r", cpp_sources=ATT7_CPP_SRC, cuda_sources=ATT7_CUDA_SRC,
							functions=["run"], extra_cuda_cflags=["-DOKC_QDIRECT=0", "-DOKC_PK2=0", "-DOKC_W0ENABLE=1", "-O3", f"-DOKC_SM90={1 if major >= 9 else 0}", "--expt-relaxed-constexpr"],
							verbose=False)
	return _ATT7


KT1G_MINB = 16
KT1G_CUDA = r"""
// L13c's l9k build flags this source reads
#define L5_AD 0
#define L5_MAP 0
#define P8_C 6
#define P8_TH 2
#define S1_FL 0
#define S8_ABL 0
#define S8_PW 0
#define S8_RELU 1
#define S8_SB -46
#define S8_SCH 1
#define T6_PM 5
#define X2_CH 24
#define X2_CHB 17
#define X2_MB 9
#define AF1P_RLX 1
#define G2_AHEAD 2
#define G2_CKT 4
#define G2_FL 3
#define G2_MAXS 320
#define G2_PROP 0
#define G2_R1 4
#define G2_R8 5
#define G2_TRIG 1
#define I3_G2M_W1 4
#define I3_G2M_W8 4
#define J3_R8LO 4
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
struct Params {
	const __nv_bfloat16* qkv; const int64_t* cache_loc;
	uint8_t* kc; uint8_t* vc; const float* k_scale; const float* v_scale;
	const int* page_table; const int* seq_lens; const float* inv_freq;
	__nv_bfloat16* out; float* ws; float* ws2; int* cnt;
	int B, HQ, HKV, page, window, pts, minch, L_, flat, minch2, amode, spn; float qk_factor, sm_scale;
	long long* dbg;
	int* tab; int cont;
	float* wsf;
};
#define T6ST(i, v) do { } while (0)
#define T6MS(i, v) do { } while (0)
#define T6X(...)
#define X2MS(i, v) do { } while (0)
#define X2MS2(i, v) do { } while (0)
#define X2X(...)
#define X2_LBM , ((X2_CHV) < 32 ? X2_MB : 8)
template <int N> __device__ __forceinline__ uint32_t e2_umax(const uint32_t (&a)[N]) {
	uint32_t t[N];
#pragma unroll
	for (int i = 0; i < N; ++i) t[i] = a[i];
#pragma unroll
	for (int st = 1; st < N; st <<= 1) {
#pragma unroll
		for (int i = 0; i + st < N; i += 2 * st) t[i] = max(t[i], t[i + st]);
	}
	return t[0];
}
__device__ __forceinline__ void t6_st64(void* a, uint32_t x, uint32_t y) { asm volatile("st.relaxed.gpu.global.v2.b32 [%0], {%1, %2};" :: "l"(a), "r"(x), "r"(y) : "memory"); }
__device__ __forceinline__ uint32_t t6_ld32(const void* a) { uint32_t v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a) : "memory"); return v; }
__device__ __forceinline__ uint2 t6_ld64(const void* a) { uint2 v; asm volatile("ld.relaxed.gpu.global.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(a) : "memory"); return v; }
#define T6_STF2(a, v) do { const float2 f_ = (v); t6_st64((a), __float_as_uint(f_.x), __float_as_uint(f_.y)); } while (0)
#define T6_STU2(a, v) do { const uint2 u_ = (v); t6_st64((a), u_.x, u_.y); } while (0)
#define T6_RED(a, v) asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(a), "r"((uint32_t)(v)) : "memory")
#define DEV __device__ __forceinline__
DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV float a_round_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
DEV uint32_t pack4(float a, float b, float c, float d) {
	unsigned short lo, hi;
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(b), "f"(a));
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(d), "f"(c));
	return (uint32_t)lo | ((uint32_t)hi << 16);
}
DEV void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
							 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEV void stsm4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
	asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
DEV uint32_t h2pack(float a, float b) { __half2 h = __floats2half2_rn(a, b); return *(uint32_t*)&h; }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEV void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
DEV uint32_t hmax2u(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
DEV void mb_init(uint32_t bar, int cnt) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }
DEV void cp_mb_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(bar) : "memory"); }
DEV void mb_waitp(uint32_t bar, uint32_t par) {
	asm volatile("{\n.reg .pred P;\nWAITP%=:\nmbarrier.try_wait.parity.shared.b64 P, [%0], %1;\n@!P bra WAITP%=;\n}\n" :: "r"(bar), "r"(par) : "memory");
}
DEV int swz(int row, int chunk) { return row * 128 + ((chunk ^ (row & 7)) << 4); }
constexpr int TILE = 64;
DEV uint32_t ld_acq(const int* a) {
	uint32_t v;
	if (AF1P_RLX) asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
	else asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
	return v;
}
DEV bool fk8m_done(uint32_t v) { return (v & 0xffffu) == 0x8000u; }
#define DMK(lo) dmk(lo)
DEV void wg_m64n64k32_e4m3_hss(uint32_t (&d)[8][2], uint64_t adesc, uint64_t desc, int accum) {
	asm volatile(
		"{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
		"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
		"%16, %17, p, 1, 1;\n}\n"
		: "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1]), "+r"(d[3][0]), "+r"(d[3][1]),
			"+r"(d[4][0]), "+r"(d[4][1]), "+r"(d[5][0]), "+r"(d[5][1]), "+r"(d[6][0]), "+r"(d[6][1]), "+r"(d[7][0]), "+r"(d[7][1])
		: "l"(adesc), "l"(desc), "r"(accum));
}
DEV void wg_m64n64k32_e4m3_hss0(uint32_t (&d)[8][2], uint64_t adesc, uint64_t desc) {
	asm volatile(
		"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
		"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
		"%16, %17, 0, 1, 1;\n"
		: "=r"(d[0][0]), "=r"(d[0][1]), "=r"(d[1][0]), "=r"(d[1][1]), "=r"(d[2][0]), "=r"(d[2][1]), "=r"(d[3][0]), "=r"(d[3][1]),
			"=r"(d[4][0]), "=r"(d[4][1]), "=r"(d[5][0]), "=r"(d[5][1]), "=r"(d[6][0]), "=r"(d[6][1]), "=r"(d[7][0]), "=r"(d[7][1])
		: "l"(adesc), "l"(desc));
}
#define P8_VTH 9216
DEV void wg_m64n72k32_e4m3_rs(float (&d)[9][4], const uint32_t (&a)[4], uint64_t desc) {
	asm volatile(
		"{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
		"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
		"{%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
		: "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
			"+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
			"+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
			"+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
			"+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3])
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
DEV void fk_nbar(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
DEV uint32_t hfma2u(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEV uint64_t dmk(uint32_t lo) { return ((uint64_t)0x40000040u << 32) | lo; }
DEV uint32_t h2bc(float x) { __half2 h = __float2half2_rn(x); return *(uint32_t*)&h; }
DEV void fk_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory"); }
DEV void cp16z(uint32_t dst, const void* src, uint32_t sz) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}
constexpr int G2_CH = 0, G2_DONE = 1024, G2_NP = 2048, G2_MW = 3072, G2_GT = 4096;
template <int L, int RO = 0> struct G2Cfg {
	static constexpr int R = RO ? RO : ((L == 1) ? G2_R1 : G2_R8);
	static constexpr int TB = 64 * 128;
	static constexpr int RING = 0;
	static constexpr int NEWR = (L == 1) ? 16 : 8;
	static constexpr int NEWV = NEWR * 128;
	static constexpr int NEW = RING + R * 2 * TB;
	static constexpr int VT = NEW + 2 * NEWV;
	static constexpr int VTB = (L == 1) ? 0 : 2 * P8_VTH;
	static constexpr int Q = VT + VTB;
	static constexpr int QH = 4096;
	static constexpr int QB = (L == 1) ? 2048 : 8192;
	static constexpr int RED = Q + QB;
	static constexpr int REDB = (L == 1) ? 8 * 8 * 66 * 4 : 0;
	static constexpr int META = RED + REDB;
	static constexpr int NX = META + R * 16 + 16;
	static constexpr int BAR = NX + 1040;
	static constexpr int SMEM = BAR + 2 * R * 8;
	static constexpr int ROWS = 16 * L;
	static constexpr int PBB = ROWS * 136;
};
DEV int j2_atom_l0(int* a) {
	int r;
	asm volatile("{\n.reg .pred P;\n.reg .u32 L;\nmov.u32 L, %%laneid;\nsetp.eq.u32 P, L, 0;\nmov.u32 %0, 0;\n@P atom.global.inc.u32 %0, [%1], %2;\n}\n"
							 : "=r"(r) : "l"(a), "r"(0x7fffffffu) : "memory");
	return r;
}
DEV int g2_nsplit(int b, int nc, int B) { return nc / B + (b < nc % B ? 1 : 0); }
#define X2_CHV CH
template <int L, int MWO = 0, int CH = 32>
__global__ void __launch_bounds__(32 * (MWO ? MWO : (L == 1 ? I3_G2M_W1 : I3_G2M_W8)) + ((T6_PM == 2 || T6_PM == 3) ? 32 : 0) X2_LBM) g2m_kernel(Params p) {
	using C = G2Cfg<L>;
	constexpr int MW = MWO ? MWO : (L == 1 ? I3_G2M_W1 : I3_G2M_W8);
	constexpr int PBB = C::PBB, MAXS = G2_MAXS, NSL = C::ROWS / MW;
	const int G2 = p.HKV / 2;
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const int NRG = (int)gridDim.x / NSL, rg = blockIdx.x % NRG, slice = blockIdx.x / NRG, vb = rg / G2, grp = rg - vb * G2;
	const int row = slice * MW + ((T6_PM == 2 || T6_PM == 3) ? min(warp, MW - 1) : warp);
	const int HQ = p.HQ, HKV = p.HKV, qkvW = (2 * HQ + 2 * HKV) * 64;
	const int hh = row / (8 * L), RR = row - hh * (8 * L), j = RR >> 3, qh = grp * 16 + hh * 8 + (RR & 7);
	const __nv_bfloat162 gv = *(const __nv_bfloat162*)(p.qkv + (size_t)(vb * L + j) * qkvW + (HQ + 2 * HKV) * 64 + qh * 64 + 2 * lane);
	const float vscale = *p.v_scale;
	uint32_t v = 0u;
	T6X(if (tid == 0) T6MS(0, gtime());)
	constexpr uint32_t SNT = 0xffffffffu;
	float e2g0 = 1.f / (1.f + __expf(-__bfloat162float(gv.x))), e2g1 = 1.f / (1.f + __expf(-__bfloat162float(gv.y)));
	asm volatile("" : "+f"(e2g0), "+f"(e2g1));
	X2X(int x2it = 0; X2MS(5, clock64());)
	{
		__shared__ uint32_t s_v;
		if (tid == 0) {
			const int* a = p.cnt + G2_DONE + rg;
			for (int i = 0; i < (1 << 24); ++i) { v = ld_acq(a); X2X(if (i == 0) X2MS(4, x2gt(v)); ++x2it;) if (fk8m_done(v)) break; if (p.amode) __nanosleep(p.amode); }
			s_v = v;
		}
		__syncthreads();
		v = s_v;
	}
	int old = 0;
	if (T6_PM == 4 && lane == 0) old = atomicAdd(p.cnt + G2_MW + rg, 1);
	if (tid == 0) old = atomicAdd(p.cnt + G2_MW + rg + lane, 1);
	const int nparts = min((int)(v >> 16), MAXS);
	T6X(if (tid == 0) { T6MS(1, gtime()); T6MS(5, nparts); T6MS(6, rg); })
	X2X(X2MS(6, x2clk(v)); X2MS(0, x2gt(v)); X2MS(3, x2it); X2MS(2, slice | (rg << 8) | (nparts << 16));
			{ unsigned sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); X2MS(1, sm_); } int x2rt = 0;)
	const uint8_t* base = (const uint8_t*)p.ws + (size_t)rg * MAXS * PBB;
	float M = -1e30f, Ls = 0.f, a0 = 0.f, a1 = 0.f;
	{ constexpr int x2p = 0;
	for (int s0 = 0; s0 < nparts; s0 += CH) {
		const int ns = min(CH, nparts - s0);
		uint32_t ov[CH];
		float2 ml = make_float2(-1e30f, 0.f);
		#pragma unroll
		for (int u = 0; u < CH; ++u) ov[u] = u < ns ? t6_ld32(base + (size_t)(s0 + u) * PBB + row * 128 + lane * 4) : 0u;
		uint2 mlu = make_uint2(__float_as_uint(-1e30f), 0u);
		if (lane < ns) mlu = t6_ld64(base + (size_t)(s0 + lane) * PBB + C::ROWS * 128 + row * 8);
		X2X(if (s0 == 0) { if (x2p == 0) X2MS(7, x2clk((uint32_t)ns)); else X2MS2(0, x2clk((uint32_t)ns)); })
		for (int it = 0; it < (1 << 22); ++it) {
			const bool bad = max(max(mlu.x, mlu.y), e2_umax(ov)) == SNT;
			if (!__any_sync(0xffffffff, bad)) break;
			X2X(++x2rt;)
			#pragma unroll
			for (int u = 0; u < CH; ++u) if (u < ns && ov[u] == SNT) ov[u] = t6_ld32(base + (size_t)(s0 + u) * PBB + row * 128 + lane * 4);
			if (lane < ns && (mlu.x == SNT || mlu.y == SNT)) mlu = t6_ld64(base + (size_t)(s0 + lane) * PBB + C::ROWS * 128 + row * 8);
		}
		ml = make_float2(__uint_as_float(mlu.x), __uint_as_float(mlu.y));
		X2X(if (s0 == 0) { const uint32_t d_ = mlu.x ^ ov[0] ^ ov[CH - 1]; if (x2p == 0) X2MS(8, x2clk(d_)); else X2MS2(1, x2clk(d_)); })
		int km_ = __float_as_int(ml.x); km_ = km_ >= 0 ? km_ : (km_ ^ 0x7fffffff);
		km_ = __reduce_max_sync(0xffffffff, km_);
		float Mn = __int_as_float(km_ >= 0 ? km_ : (km_ ^ 0x7fffffff));
		Mn = fmaxf(Mn, M);
		const float c = ex2(M - Mn);
		Ls *= c; a0 *= c; a1 *= c; M = Mn;
		const float w = lane < ns ? ml.y * ex2(ml.x - M) : 0.f;
		{
			static_assert(CH % 4 == 0, "e2 WS: CH multiple of 4");
			__shared__ __align__(16) float s_e2w[MW][32];
			s_e2w[warp][lane] = w;
			__syncwarp();
			float b0 = 0.f, b1 = 0.f, d0 = 0.f, d1 = 0.f, la = 0.f, lb = 0.f;
			#pragma unroll
			for (int u0 = 0; u0 < CH; u0 += 4) {
				const float4 w4 = *(const float4*)&s_e2w[warp][u0];
				const float2 o0 = __half22float2(*(const __half2*)&ov[u0]), o1 = __half22float2(*(const __half2*)&ov[u0 + 1]);
				const float2 o2 = __half22float2(*(const __half2*)&ov[u0 + 2]), o3 = __half22float2(*(const __half2*)&ov[u0 + 3]);
				b0 += w4.x * o0.x; b1 += w4.x * o0.y; la += w4.x;
				d0 += w4.y * o1.x; d1 += w4.y * o1.y; lb += w4.y;
				b0 += w4.z * o2.x; b1 += w4.z * o2.y; la += w4.z;
				d0 += w4.w * o3.x; d1 += w4.w * o3.y; lb += w4.w;
			}
			a0 += b0 + d0; a1 += b1 + d1; Ls += la + lb;
			__syncwarp();
		}
	}
	X2X(if (x2p == 0) X2MS(10, x2clk(__float_as_uint(a0) ^ __float_as_uint(a1))); else X2MS2(3, x2clk(__float_as_uint(a0) ^ __float_as_uint(a1)));)
	}
	T6X(if (tid == 0) T6MS(2, gtime() + (long long)(a0 * 0.f));)
	float inv = Ls > 0.f ? vscale / Ls : 0.f, x0 = a0 * inv, x1 = a1 * inv;
	x0 = a_round_bf16(x0); x1 = a_round_bf16(x1);
	float ss = x0 * x0 + x1 * x1;
	#pragma unroll
	for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
	const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
	const float g0 = e2g0, g1 = e2g1;
	*(__nv_bfloat162*)(p.out + (size_t)(vb * L + j) * HQ * 64 + qh * 64 + 2 * lane) = __floats2bfloat162_rn(x0 * rs * g0, x1 * rs * g1);
	T6X(if (tid == 0) T6MS(3, gtime());)
	X2X(X2MS(11, x2clk(__float_as_uint(rs) ^ __float_as_uint(g0)));)
	{
		uint8_t* bw = (uint8_t*)base;
		for (int i = 0; i < nparts; ++i) __stcg((uint32_t*)(bw + (size_t)i * PBB + row * 128 + lane * 4), SNT);
		for (int i = lane; i < nparts; i += 32) __stcg((uint2*)(bw + (size_t)i * PBB + C::ROWS * 128 + row * 8), make_uint2(SNT, SNT));
	}
	X2X(X2MS(12, clock64()); X2MS(15, x2rt);)
	if (tid == 0) {
		if (old == NSL - 1) { p.cnt[G2_DONE + rg] = 0; p.cnt[G2_NP + rg] = 0; p.cnt[G2_MW + rg] = 0; }
		T6X(T6MS(4, gtime() + (old & 0));)
		X2X(X2MS(13, x2clk((uint32_t)old)); X2MS(14, x2gt((uint32_t)old));)
	}
}

#define G2_AHEAD 2
#define G2_CKT 4
#define G2_FL 3
#define G2_MAXS 320
#define G2_PROP 0
#define G2_R8 5
#define G2_TRIG 1
#define I3_G2M_W8 4
#define J3_R8LO 4
#define L5_VCI(s) (L5_MAP ? 2 * ci + (s) : ci + (s) * gx)
static_assert(G2_FL == 3 && G2_AHEAD == 2 && !G2_PROP && G2_CKT == 4, "l5 assumes the leader's g2 queue knobs");
#define S8_H3(op, a, b, c) ({ uint32_t r_; asm(op " %0, %1, %2, %3;" : "=r"(r_) : "r"(a), "r"(b), "r"(c)); r_; })
DEV uint32_t s8_sch(uint32_t s, uint32_t sl2h, uint32_t ncq) {
	const uint32_t y = S8_H3("fma.rn.relu.f16x2", s, sl2h, ncq);
	return S8_H3("fma.rn.f16x2", y, 0x48004800u, 0x64006400u);
}
#define S8_NCP(mn) h2bc((float)P8_C + (S8_SCH ? 7.f + S8_SB / 800.f : (S8_RELU && !S8_ABL) ? 15.f : 0.f) - (mn))
template <int R> struct L5Cfg {
	using C = G2Cfg<8, R>;
	static constexpr int CS = (C::SMEM + 1023) & ~1023;
	static constexpr int SMEM = 2 * CS;
};
#define L5_MBW(bar, par) mb_waitp((bar), (par))
DEV void l5_st_meta(uint32_t a, int x, int y, int z, int w) {
	asm volatile("st.shared.v4.s32 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(x), "r"(y), "r"(z), "r"(w) : "memory");
}
#define L5ST(i, v) do { } while (0)
#define L5DBG(...)
template <int R>
__global__ void __launch_bounds__(768, 1) l5_kernel(Params p) {
	using C = G2Cfg<8, R>;
	using LC = L5Cfg<R>;
	constexpr int CKT = G2_CKT, MAXS = G2_MAXS, PBB = C::PBB, L = 8, CS = LC::CS;
	extern __shared__ __align__(1024) uint8_t smem[];
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const int ci = blockIdx.x, grp = blockIdx.y, G2 = gridDim.y, B = p.B, gx = (int)gridDim.x;
	__shared__ int s_pre[121], s_bc[2];
	__shared__ volatile int s_pc[2][4];
	__shared__ volatile int s_nx[2][4];
	__shared__ volatile int s_ctl[4];
	__shared__ volatile int s_gko[8], s_op[8];
	const int nc = 2 * gx;
	auto nsp = [&](int x) -> int { return g2_nsplit(x, nc, B); };
	const int HQ = p.HQ, HKV = p.HKV, rowB = HKV * 64, qkvW = (2 * HQ + 2 * HKV) * 64;
	const uint32_t sm0 = smem_u32(smem);
	L5DBG(if (tid == 0) { unsigned smid_; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid_)); L5H(0, (long long)smid_); L5H(1, clock64()); L5H(2, gtime()); })
	int e0 = 0, e1 = 0, pend0 = 0;
	const int pq = warp - 16, ps = pq >> 2, pw = pq & 3;
	if (warp >= 16 && !S1_FL) {
		const int vci = L5_VCI(ps), b = vci % B, split = vci / B;
		const int* ptab = p.page_table + (size_t)b * p.pts;
		const int lim = p.pts * p.page;
		#pragma unroll
		for (int k = 0; k < 2; ++k) {
			const int kq = split * (CKT * TILE) + (2 * (lane >> 4) + k) * TILE + pw * 16 + (lane & 15);
			int r = 0;
			if (2 * (lane >> 4) + k < CKT && kq < lim) r = (p.page == 1) ? __ldg(ptab + kq) : __ldg(ptab + kq / p.page) * p.page + kq % p.page;
			if (k) e1 = r; else e0 = r;
		}
		if (pw == 0) pend0 = j2_atom_l0(p.cnt + G2_CH + b * G2 + grp);
		L5DBG(if (pw == 0 && lane == 0) { S1W(e0); L5H(8 + ps, gtime_m()); })
	}
	if (warp == 0) {
		int run = 0;
		for (int b0 = 0; b0 < B; b0 += 32) {
			int bb = b0 + lane, nn = 0;
			if (bb < B) nn = p.seq_lens[bb];
			int x = nn;
			#pragma unroll
			for (int o2 = 1; o2 < 32; o2 <<= 1) { int y = __shfl_up_sync(0xffffffff, x, o2); if (lane >= o2) x += y; }
			if (bb < B) s_pre[bb] = run + x - nn;
			run += __shfl_sync(0xffffffff, x, 31);
		}
		if (lane == 0) s_pre[B] = run;
		L5DBG(if (lane == 0) { S1W(run); L5H(6, gtime_m()); })
	}
	if (tid < 8) { s_gko[tid] = -1; s_op[tid] = 0; }
	if (tid < 4) s_ctl[tid] = 0;
	if (tid == 0 && !S1_FL) {
		for (int s = 0; s < 2; ++s) {
			const uint32_t bb0 = sm0 + s * CS + C::BAR;
			for (int i = 0; i < R; ++i) { mb_init(bb0 + 8 * i, 129); mb_init(bb0 + 8 * (R + i), 8); }
		}
		asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
	}
	__syncthreads();
	if (tid == 0) { L5ST(0, gtime()); T6ST(0, gtime()); }
	X2X(if (tid == 0 && p.dbg) { unsigned sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); p.dbg[((size_t)blockIdx.x * gridDim.y + blockIdx.y) * 16 + 14] = sm_; })
	L5DBG(if (tid == 0) L5H(7, gtime_m());)
	if (G2_TRIG) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
	if (warp >= 16) {
		asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\n" ::: "memory");
		const int s0 = __shfl_sync(0xffffffffu, ps, 0);
		auto sidx = [&]() -> int { return s0; };
		const int vci = L5_VCI(s0);
		int vb = vci % B;
		const int rs = lane >> 3, ch = lane & 7;
		const uint32_t o0 = pw * 2048 + rs * 128 + ((ch ^ rs) << 4);
		const uint8_t* kb = p.kc + grp * 128 + ch * 16;
		const uint8_t* vbp = p.vc + grp * 128 + ch * 16;
		constexpr int GM = 0x3fffffff;
		int gk = s0 << 30, vsplit = nsp(vb);
		const uint32_t own = sm0 + (uint32_t)s0 * (uint32_t)CS;
		int cA = vci / B, pend = pend0;
		auto marker = [&](uint32_t rr, int ix, int x, int y, int z, int w) {
			const int slot = ix % R;
			if (ix >= R) L5_MBW(rr + C::BAR + 8 * (R + slot), ((ix / R) - 1) & 1);
			if (pw == 0 && lane == 0) l5_st_meta(rr + C::META + 16 * slot, x, y, z, w);
			__syncwarp();
			fk_arrive(rr + C::BAR + 8 * slot);
			if (pw == 0 && lane == 0) fk_arrive(rr + C::BAR + 8 * slot);
		};
		auto scan = [&](const int s) {
			int nb2 = -1, c0 = 0;
			for (int att = 0; att < 2 && nb2 < 0; ++att) {
				int rem_l = 0, cand_l = 0;
				for (int d0 = 0; d0 < B; d0 += 32) {
					const int cand = d0 + lane;
					if (cand < B) {
						const int nn = s_pre[cand + 1] - s_pre[cand];
						const int r = (nn + CKT * TILE - 1) / (CKT * TILE) - nsp(cand) - *(volatile int*)(p.cnt + G2_CH + cand * G2 + grp);
						if (r > rem_l) { rem_l = r; cand_l = cand; }
					}
				}
				const int rmax = __reduce_max_sync(0xffffffffu, rem_l);
				if (rmax == 0) break;
				const unsigned msk = __ballot_sync(0xffffffffu, 2 * rem_l >= rmax);
				const int npos = __popc(msk);
				for (int j = 0; j < 4 && j < npos && nb2 < 0; ++j) {
					const int src = __fns(msk, 0, (L5_VCI(s) + j) % npos + 1);
					const int cd = __shfl_sync(0xffffffff, cand_l, src);
					int c = 0;
					if (lane == 0) c = atomicAdd(p.cnt + G2_CH + cd * G2 + grp, 1);
					c = __shfl_sync(0xffffffff, c, 0) + nsp(cd);
					const int nn = s_pre[cd + 1] - s_pre[cd];
					if (c < (nn + CKT * TILE - 1) / (CKT * TILE)) { nb2 = cd; c0 = c; }
				}
			}
			if (lane == 0) { s_nx[s][0] = nb2; s_nx[s][1] = c0; }
		};
		for (int visit = 0; ; ++visit) {
			const int n = s_pre[vb + 1] - s_pre[vb];
			const int start = __ldg(p.seq_lens + vb) - n;
			const int nchunk = (n + CKT * TILE - 1) / (CKT * TILE);
			auto vbo = [&]() -> int { int x; asm volatile("mov.b32 %0, %1;" : "=r"(x) : "r"(vb)); return x; };
#define L5_CCNT (p.cnt + G2_CH + vbo() * G2 + grp)
#define L5_PTAB (p.page_table + (size_t)vbo() * p.pts)
			auto ldc = [&](int c, int k) -> int {
				const int kq = c * (CKT * TILE) + (2 * (lane >> 4) + k) * TILE + pw * 16 + (lane & 15);
				int r = 0;
				if (c < nchunk && 2 * (lane >> 4) + k < CKT && kq < n) {
					const int pos = start + kq;
					const int* pt = L5_PTAB;
					if (p.page == 1) r = __ldg(pt + pos);
					else r = __ldg(pt + pos / p.page) * p.page + pos % p.page;
				}
				return r;
			};
			int units = 0, t = 0, cN = -1, f0 = 0, f1 = 0, rsn = 0;
			bool known = false;
			auto issue = [&](const uint32_t rb, const int gi, const int tt) {
				const int esel = (tt & 1) ? e1 : e0, ebase = 16 * (tt >> 1);
				const int tb = cA * (CKT * TILE) + tt * TILE;
				const int nv = min(TILE, n - tb) - pw * 16;
				const int slot = gi % R;
				if (gi >= R) L5_MBW(rb + C::BAR + 8 * (R + slot), ((gi / R) - 1) & 1);
				const uint32_t sb = rb + slot * 2 * C::TB;
				#pragma unroll
				for (int q = 0; q < 4; ++q) {
					const bool ok = 4 * q + rs < nv;
					const int rv = __shfl_sync(0xffffffff, esel, ebase + 4 * q + rs);
					const int r = ok ? rv : 0;
					const uint32_t sz = ok ? 16u : 0u;
					const uint32_t d = sb + ((q & 1) ? (o0 ^ 64u) : o0) + q * 512;
					cp16z(d, kb + (size_t)(uint32_t)r * (uint32_t)rowB, sz);
					cp16z(d + C::TB, vbp + (size_t)(uint32_t)r * (uint32_t)rowB, sz);
				}
				cp_mb_arrive(rb + C::BAR + 8 * slot);
				if (pw == 0 && lane == 0) { l5_st_meta(rb + C::META + 16 * slot, tb, vb, 0, 0); fk_arrive(rb + C::BAR + 8 * slot); L5DBG(L5T(s0, gi, 0, gtime_m());) }
			};
			auto resolve = [&]() {
				const int s = sidx();
				if (pw == 0 && lane == 0) s_pc[s][rsn & 1] = (pend + vsplit) | ((L5_AD && s_ctl[0] != 0) ? (1 << 30) : 0);
				fk_nbar(7 + s, 128);
				cN = s_pc[s][rsn & 1]; known = true;
				++rsn;
				const int cn = cN & GM;
				if (cn < nchunk) {
					if (pw == 0) pend = j2_atom_l0(L5_CCNT);
					f0 = ldc(cn, 0); f1 = ldc(cn, 1);
				}
			};
			while (cA < nchunk) {
				const int ntc = min(CKT, (n - cA * (CKT * TILE) + TILE - 1) / TILE);
				if (t == 0) ++units;
				if (!known && t == max(0, ntc - 3)) resolve();
				issue(sm0 + (uint32_t)(gk >> 30) * (uint32_t)CS, gk & GM, t);
				++gk;
				if (t + 1 == ntc) {
					const int cn = cN & GM;
					cA = cn < nchunk ? cn : nchunk; e0 = f0; e1 = f1; t = 0; known = false;
					if (L5_AD && (cN >> 30) != 0 && cA < nchunk) {
						const int me = s0 * 4 + pw;
						const int gn = __shfl_sync(0xffffffffu, s_gko[me], 0);
						s_gko[me] = gk;
						s_op[me] = 1;
						gk = gn;
					}
				} else ++t;
			}
			if (L5_AD && (gk >> 30) != s0) {
				const int me = s0 * 4 + pw;
				const int gn = __shfl_sync(0xffffffffu, s_gko[me], 0);
				if (lane == 0) s_gko[me] = gk;
				gk = gn;
			}
			const int s = sidx(), me = s * 4 + pw;
			const uint32_t oth = sm0 + (uint32_t)(s ^ 1) * (uint32_t)CS;
			__syncwarp();
			const bool op = L5_AD && s_op[me];
			int npi = 0, npi2 = 0;
			if (pw == 0 && lane == 0) {
				if (op) npi2 = atomicAdd(p.cnt + G2_NP + vb * G2 + grp, 1);
				if (units > 0 || visit == 0) npi = atomicAdd(p.cnt + G2_NP + vb * G2 + grp, 1);
			}
			if (pw == 0) scan(s);
			if (L5_AD && pw == 0 && lane == 0 && s_nx[s][0] < 0) {
				s_ctl[1 + s] = (gk & GM) + 1;
				for (int w = 0; w < 4; ++w) s_gko[(s ^ 1) * 4 + w] = (s << 30) | ((gk & GM) + 1);
				__threadfence_block();
				s_nx[s][2] = atomicAdd((int*)&s_ctl[0], 1);
			}
			if (pw == 0 && lane == 0 && s_nx[s][0] < 0) { L5ST(1 + s, gtime()); L5ST(7 + s, s_nx[s][2]); T6ST(2 + s, gtime()); }
			fk_nbar(7 + s, 128);
			const int nb2 = s_nx[s][0];
			const int ford = L5_AD ? s_nx[s][2] : 1;
			cA = s_nx[s][1];
			if (nb2 >= 0) {
				const int n2 = s_pre[nb2 + 1] - s_pre[nb2];
				const int st2 = __ldg(p.seq_lens + nb2) - n2;
				const int* pt2 = p.page_table + (size_t)nb2 * p.pts;
				#pragma unroll
				for (int k = 0; k < 2; ++k) {
					const int kq = cA * (CKT * TILE) + (2 * (lane >> 4) + k) * TILE + pw * 16 + (lane & 15);
					int r = 0;
					if (2 * (lane >> 4) + k < CKT && kq < n2) { const int pos = st2 + kq; r = (p.page == 1) ? __ldg(pt2 + pos) : __ldg(pt2 + pos / p.page) * p.page + pos % p.page; }
					if (k) e1 = r; else e0 = r;
				}
				if (pw == 0 && lane == 0) pend = atomicAdd(p.cnt + G2_CH + nb2 * G2 + grp, 1);
			}
			marker(own, gk & GM, -1, units, nb2 >= 0 ? nb2 : ((L5_AD && ford == 0) ? -2 : -1), npi);
			++gk;
			if (op) {
				const int go = s_gko[me];
				marker(oth, go & GM, -1, 0, -2, npi2);
				__syncwarp();
				if (lane == 0) { s_gko[me] = go + 1; s_op[me] = 0; }
			}
			if (L5_AD && nb2 < 0 && ford == 1) {
				__syncwarp();
				marker(oth, s_gko[me] & GM, -2, 0, -1, 0);
			}
			fk_nbar(7 + s, 128);
			if (nb2 < 0) break;
			vb = nb2; vsplit = nsp(vb);
		}
#undef L5_CCNT
#undef L5_PTAB
		return;
	}
	asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\n" ::: "memory");
#define S8_EXB(sx, nn) do { sx[nn][0] = s8_sch(sx[nn][0], sl2h, ncp0); sx[nn][1] = s8_sch(sx[nn][1], sl2h, ncp1); } while (0)
#define S8_PK(w0, w1) __byte_perm((w0), (w1), 0x6420)
	const int g = lane >> 2, t = lane & 3;
	const int cwf = __shfl_sync(0xffffffffu, warp, 0);
	const int team = cwf >> 3, cw = cwf & 7, ttid = tid & 255;
	const int TBR = 1 + team, WBR = 3 + 2 * team + (cw >> 2);
	uint8_t* rgn = smem + team * CS;
	const uint32_t bar0 = sm0 + team * CS + C::BAR;
	const int4* meta = (const int4*)(rgn + C::META);
	const int vci = L5_VCI(team), b = vci % B, split = vci / B, nsplit = nsp(b);
	const float kscale = *p.k_scale, vscale = *p.v_scale;
	const float sl2 = p.sm_scale * p.qk_factor * kscale * 1.4426950408889634f;
	uint8_t* qs = rgn + C::Q;
	uint8_t* nt_s = rgn + C::NEW;
	int kc = 0;
	int vb = b;
	const int h_w = cw >> 2, mt = cw & 3;
	uint8_t* vt = rgn + C::VT;
	const int jr0 = (mt * 16 + g) >> 3, jr1 = (mt * 16 + g + 8) >> 3;
	const uint32_t sl2h = h2bc(sl2);
	const uint32_t dlo_k = ((smem_u32(rgn + C::RING) + h_w * 64) & 0x3FFFF) >> 4 | 0x10000u;
	for (int i = ttid; i < 512; i += 256) *(uint32_t*)(vt + (i >> 8) * P8_VTH + 8192 + (i & 255) * 4) = 0x38383838u;
	const uint32_t dlo_v8 = ((smem_u32(vt) + h_w * P8_VTH) & 0x3FFFF) >> 4 | 0x10000u;
#define L5_VDESC8(kk) DMK(dlo_v8 + (kk) * 2u)
	const uint32_t vx_loff = (uint32_t)((16 * ((lane >> 3) >> 1) + 8 * ((lane >> 3) & 1) + (lane & 7)) * 128 + (((h_w * 4 + (cw & 3)) ^ (lane & 7)) << 4));
	const uint32_t vx_st0 = smem_u32(vt + h_w * P8_VTH) + (uint32_t)((16 * (cw & 3) + 8 * ((lane >> 3) & 1) + (lane & 7)) * 128 + ((((lane >> 3) >> 1) ^ (lane & 7)) << 4));
#define S8_LOFF vx_loff
#define S8_ST0 vx_st0
	const uint32_t dqa = (smem_u32(qs + h_w * C::QH) & 0x3FFFF) >> 4 | 0x10000u;
#define L5_QDESC(off) (((uint64_t)0x80000020u << 32) | (dqa + (off)))
	for (int visit = 0; ; ++visit) {
		const bool is_last = visit == 0 && split == nsplit - 1;
		const int n = s_pre[vb + 1] - s_pre[vb];
		const int seq = __ldg(p.seq_lens + vb);
		const int nchunk = (n + CKT * TILE - 1) / (CKT * TILE);
		{
			constexpr int QR = 16 * L, XK = 5;
			const int nrows = QR + (is_last ? 4 * L : 0);
			uint4 xra[XK];
			#pragma unroll
			for (int kx = 0; kx < XK; ++kx) {
				const int r = (ttid + kx * 256) >> 3, c8 = ttid & 7;
				xra[kx] = make_uint4(0, 0, 0, 0);
				if (r < nrows) {
					int j, col;
					if (r < QR) { j = r >> 4; col = (grp * 16 + (r & 15)) * 64; }
					else { int rr = r - QR; j = rr >> 2; col = (((rr >> 1) & 1) ? HQ + HKV : HQ) * 64 + (grp * 2 + (rr & 1)) * 64; }
					xra[kx] = __ldg((const uint4*)(p.qkv + (size_t)(vb * L + j) * qkvW + col + 8 * c8));
				}
			}
			#pragma unroll
			for (int kx = 0; kx < XK; ++kx) {
				const int r = (ttid + kx * 256) >> 3, c8 = ttid & 7;
				const uint4 xr = xra[kx];
				float x[8];
				const __nv_bfloat162* xb = (const __nv_bfloat162*)&xr;
				#pragma unroll
				for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
				float ss = 0.f;
				#pragma unroll
				for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
				ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
				if (r < nrows) {
					int j, kind, hl;
					if (r < QR) { j = r >> 4; kind = 0; hl = r & 15; } else { int rr = r - QR; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hl = rr & 1; }
					if (kind < 2) {
						float rsq = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
						#pragma unroll
						for (int q = 0; q < 8; ++q) x[q] = a_round_bf16(x[q] * rsq);
					}
					if (kind == 0) {
						const int qm = j * 8 + (hl & 7);
						*(uint2*)(qs + (hl >> 3) * C::QH + qm * 64 + ((((c8 >> 1) ^ ((qm >> 1) & 3))) << 4) + (c8 & 1) * 8) =
							make_uint2(pack4(x[0], x[1], x[2], x[3]), pack4(x[4], x[5], x[6], x[7]));
					} else {
						float sc = 1.f / (kind == 1 ? kscale : vscale);
						uint2 v = make_uint2(pack4(a_round_bf16(x[0] * sc), a_round_bf16(x[1] * sc), a_round_bf16(x[2] * sc), a_round_bf16(x[3] * sc)), pack4(a_round_bf16(x[4] * sc), a_round_bf16(x[5] * sc), a_round_bf16(x[6] * sc), a_round_bf16(x[7] * sc)));
						uint8_t* dst = nt_s + (kind == 2 ? C::NEWV : 0);
						const int byte = hl * 64 + 8 * c8;
						*(uint2*)(dst + swz(j, byte >> 4) + (byte & 15)) = v;
						const int64_t crow = __ldg(p.cache_loc + vb * L + j);
						*(uint2*)((kind == 1 ? p.kc : p.vc) + (size_t)crow * rowB + (grp * 2 + hl) * 64 + 8 * c8) = v;
					}
				}
			}
		}
		(void)seq;
		asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
		fk_nbar(TBR, 256);
		L5DBG(if (ttid == 0 && visit == 0) L5H(14 + team, gtime_m());)
		int units = 0, nxt = -1, npi = 0;
		float o[9][4];
		#pragma unroll
		for (int i = 0; i < 9; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
		float m0 = -1e30f, m1 = -1e30f;
		uint32_t nm0 = 0x7b537b53u, nm1 = 0x7b537b53u;
		uint32_t nc0 = nm0, nc1 = nm1;
		uint32_t ncp0 = nm0, ncp1 = nm1;
		const bool s8w = (S8_PW >> (cwf >> 2)) & 1;
		auto mask_t = [&](uint32_t (&sh)[8][2], int ntk, bool newtile) {
			#pragma unroll
			for (int nn = 0; nn < 8; ++nn) {
				#pragma unroll
				for (int e = 0; e < 2; ++e) {
					const int r = nn * 8 + 2 * t;
					const int jr = e ? jr1 : jr0;
					const bool ok0 = newtile ? (r < L && r <= jr) : (r < ntk);
					const bool ok1 = newtile ? (r + 1 < L && r + 1 <= jr) : (r + 1 < ntk);
					sh[nn][e] = (ok0 ? (sh[nn][e] & 0xffffu) : 0xfc00u) | (ok1 ? (sh[nn][e] & 0xffff0000u) : 0xfc000000u);
				}
			}
		};
		auto compute2 = [&](const uint8_t* skA, const uint8_t* svA, int ntkA, const uint8_t* skB, const uint8_t* svB, int ntkB,
												bool hb, bool newtile, uint32_t relA, uint32_t relB) {
			uint32_t sa[8][2], sb[8][2];
			const uint32_t dkA = dlo_k + ((uint32_t)(skA - rgn) >> 4), dkB = dlo_k + ((uint32_t)(skB - rgn) >> 4);
			{
				const uint32_t a0 = smem_u32(svA) + S8_LOFF, b0 = smem_u32(svB) + S8_LOFF;
				#pragma unroll
				for (int pp = 0; pp < 4; ++pp) {
					uint32_t r0, r1, r2, r3;
					ldsm4t((pp < 2 ? a0 : b0) + (pp & 1) * 4096, r0, r1, r2, r3);
					if (newtile) { if (pp) r0 = 0u; r1 = r2 = r3 = 0u; }
					stsm4(S8_ST0 ^ (uint32_t)(pp << 5), __byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531),
								__byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531));
				}
				asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
			}
			wg_fence();
			wg_m64n64k32_e4m3_hss0(sa, L5_QDESC(0), DMK(dkA));
			wg_m64n64k32_e4m3_hss(sa, L5_QDESC(2), DMK(dkA + 2), 1);
			wg_m64n64k32_e4m3_hss0(sb, L5_QDESC(0), DMK(dkB));
			wg_m64n64k32_e4m3_hss(sb, L5_QDESC(2), DMK(dkB + 2), 1);
			wg_commit();
			fk_nbar(WBR, 128);
			wg_wait0();
			if (!newtile) {
				__syncwarp();
				asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" :: "r"(relA) : "memory");
				if (hb) asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" :: "r"(relB) : "memory");
			}
			if (min(ntkA, ntkB) < TILE) {
				if (ntkA < TILE) mask_t(sa, ntkA, newtile);
				if (ntkB < TILE) mask_t(sb, ntkB, false);
			}
			{
				uint32_t xa0 = sa[0][0], xa1 = sa[0][1], xb0 = sb[0][0], xb1 = sb[0][1];
				#pragma unroll
				for (int nn = 1; nn < 8; ++nn) { xa0 = hmax2u(xa0, sa[nn][0]); xa1 = hmax2u(xa1, sa[nn][1]); xb0 = hmax2u(xb0, sb[nn][0]); xb1 = hmax2u(xb1, sb[nn][1]); }
				const uint32_t x0 = hmax2u(xa0, xb0), x1 = hmax2u(xa1, xb1);
				const uint32_t ym = hmax2u(hfma2u(x0, sl2h, nm0), hfma2u(x1, sl2h, nm1));
				const float hmf = fmaxf(__low2float(*(const __half2*)&ym), __high2float(*(const __half2*)&ym));
				if (__any_sync(0xffffffff, !(hmf <= (float)P8_TH))) {
					float mx0 = fmaxf(__low2float(*(const __half2*)&x0), __high2float(*(const __half2*)&x0));
					float mx1 = fmaxf(__low2float(*(const __half2*)&x1), __high2float(*(const __half2*)&x1));
					mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
					mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
					mx0 *= sl2; mx1 *= sl2;
					const float mn0 = __half2float(__float2half_rn(fmaxf(m0, mx0))), mn1 = __half2float(__float2half_rn(fmaxf(m1, mx1)));
					const float c0 = ex2(m0 - mn0), c1 = ex2(m1 - mn1);
					m0 = mn0; m1 = mn1;
					nm0 = h2bc(-mn0); nm1 = h2bc(-mn1);
					nc0 = h2bc((float)P8_C - mn0); nc1 = h2bc((float)P8_C - mn1);
					ncp0 = S8_NCP(mn0); ncp1 = S8_NCP(mn1);
					#pragma unroll
					for (int i = 0; i < 9; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
				}
				#pragma unroll
				for (int nn = 0; nn < 8; ++nn) { S8_EXB(sa, nn); }
			}
			{
				uint32_t q8[2][4];
				#pragma unroll
				for (int kk = 0; kk < 2; ++kk) {
					q8[kk][0] = S8_PK(sa[4 * kk][0], sa[4 * kk + 1][0]); q8[kk][1] = S8_PK(sa[4 * kk][1], sa[4 * kk + 1][1]);
					q8[kk][2] = S8_PK(sa[4 * kk + 2][0], sa[4 * kk + 3][0]); q8[kk][3] = S8_PK(sa[4 * kk + 2][1], sa[4 * kk + 3][1]);
				}
				wg_fence();
				wg_m64n72k32_e4m3_rs(o, q8[0], L5_VDESC8(0));
				wg_m64n72k32_e4m3_rs(o, q8[1], L5_VDESC8(1));
				wg_commit();
			}
			#pragma unroll
			for (int nn = 0; nn < 8; ++nn) { S8_EXB(sb, nn); }
			{
				uint32_t q8[2][4];
				#pragma unroll
				for (int kk = 0; kk < 2; ++kk) {
					q8[kk][0] = S8_PK(sb[4 * kk][0], sb[4 * kk + 1][0]); q8[kk][1] = S8_PK(sb[4 * kk][1], sb[4 * kk + 1][1]);
					q8[kk][2] = S8_PK(sb[4 * kk + 2][0], sb[4 * kk + 3][0]); q8[kk][3] = S8_PK(sb[4 * kk + 2][1], sb[4 * kk + 3][1]);
				}
				wg_fence();
				wg_m64n72k32_e4m3_rs(o, q8[0], L5_VDESC8(2));
				wg_m64n72k32_e4m3_rs(o, q8[1], L5_VDESC8(3));
				wg_commit();
			}
			wg_wait0();
		};
		constexpr bool KCX = (R & (R - 1)) == 0 && R <= 8;
		constexpr int LRX = (R == 4 ? 2 : R == 8 ? 3 : R == 2 ? 1 : 0);
		for (;;) {
			const int slotA = KCX ? (kc & (R - 1)) : (kc % R);
			mb_waitp(bar0 + 8 * slotA, (KCX ? (kc >> LRX) : (kc / R)) & 1);
			L5DBG(if (ttid == 0) L5T(team, kc, 1, gtime_m());)
			const int4 mdA = meta[slotA];
			if (mdA.x < 0) {
				++kc; if (!L5_AD) units = mdA.y; nxt = mdA.z; npi = mdA.w;
				__syncwarp();
				if (lane == 0) fk_arrive(bar0 + 8 * (R + slotA));
				break;
			}
			const int slotB = KCX ? ((kc + 1) & (R - 1)) : ((kc + 1) % R);
			mb_waitp(bar0 + 8 * slotB, (KCX ? ((kc + 1) >> LRX) : ((kc + 1) / R)) & 1);
			L5DBG(if (ttid == 0) L5T(team, kc + 1, 1, gtime_m());)
			const int4 mdB = meta[slotB];
			const bool hb = mdB.x >= 0;
			kc += hb ? 2 : 1;
			if (L5_AD) units += ((mdA.x & (CKT * TILE - 1)) == 0) + (hb && (mdB.x & (CKT * TILE - 1)) == 0);
			const uint8_t* skA = rgn + C::RING + slotA * 2 * C::TB;
			const uint8_t* skB = hb ? rgn + C::RING + slotB * 2 * C::TB : skA;
			compute2(skA, skA + C::TB, min(TILE, n - mdA.x), skB, skB + C::TB, hb ? min(TILE, n - mdB.x) : 0, hb, false,
							 bar0 + 8 * (R + slotA), hb ? bar0 + 8 * (R + slotB) : 0u);
		}
		if (is_last) { compute2(nt_s, nt_s + C::NEWV, 8, nt_s, nt_s + C::NEWV, 0, false, true, 0u, 0u); ++units; }
		T6X(const long long t6f = gtime();)
		if (units > 0 || visit == 0) {
			uint8_t* wsb = (uint8_t*)p.ws + (size_t)(vb * G2 + grp) * MAXS * PBB;
			fk_nbar(TBR, 256);
			uint8_t* blob = wsb + (size_t)npi * PBB;
			{
				const float l0 = o[8][0], l1 = o[8][2];
				const float i0 = l0 > 0.f ? 1.f / l0 : 0.f, i1 = l1 > 0.f ? 1.f / l1 : 0.f;
				const int r0 = h_w * 64 + mt * 16 + g, r1 = r0 + 8;
				#pragma unroll
				for (int D = 0; D < 4; ++D) {
					T6_STU2((uint2*)(blob + r0 * 128 + (16 * D + 4 * t) * 2), make_uint2(h2pack(o[2 * D][0] * i0, o[2 * D + 1][0] * i0), h2pack(o[2 * D][1] * i0, o[2 * D + 1][1] * i0)));
					T6_STU2((uint2*)(blob + r1 * 128 + (16 * D + 4 * t) * 2), make_uint2(h2pack(o[2 * D][2] * i1, o[2 * D + 1][2] * i1), h2pack(o[2 * D][3] * i1, o[2 * D + 1][3] * i1)));
				}
				if (t == 0) { T6_STF2((float2*)(blob + 128 * 128 + r0 * 8), make_float2(m0, l0)); T6_STF2((float2*)(blob + 128 * 128 + r1 * 8), make_float2(m1, l1)); }
			}
			fk_nbar(TBR, 256);
			if (ttid == 0) T6_RED(p.cnt + G2_DONE + vb * G2 + grp, (uint32_t)units + (visit == 0 ? 1u : 0u) + (is_last ? 0x8000u - (uint32_t)(nchunk + 1 + nsplit) : 0u) + (1u << 16));
		}
		T6X(if (nxt < 0 && ttid == 0) { T6ST(4 + team, t6f); T6ST(6 + team, gtime()); })
		fk_nbar(TBR, 256);
		if (L5_AD && nxt == -2) {
			const int slot = KCX ? (kc & (R - 1)) : (kc % R);
			mb_waitp(bar0 + 8 * slot, (KCX ? (kc >> LRX) : (kc / R)) & 1);
			const int4 md = meta[slot];
			if (md.x >= 0) nxt = md.y;
			else {
				nxt = -1; ++kc;
				__syncwarp();
				if (lane == 0) fk_arrive(bar0 + 8 * (R + slot));
			}
		}
		if (nxt < 0) break;
		vb = nxt;
	}
	if (ttid == 0) L5ST(3 + team, gtime());
	T6X(if (ttid == 0) T6ST(10 + team, gtime());)
	if (ttid == 0) {
		__threadfence();
		s_bc[team] = atomicAdd(p.cnt + G2_GT, 1) == 2 * gx * G2 - 1;
	}
	fk_nbar(TBR, 256);
	if (s_bc[team]) {
		for (int i = ttid; i < B * G2; i += 256) p.cnt[G2_CH + i] = 0;
		if (ttid == 0) p.cnt[G2_GT] = 0;
	}
}
#undef L5_VDESC8
#undef L5ST
#undef L5_QDESC
namespace {
template <int R>
void l5_launch(Params p, int B, int HKV, int nc, int msm) {
	using C = G2Cfg<8>;
	static bool init = false;
	if (!init) { cudaFuncSetAttribute(l5_kernel<R>, cudaFuncAttributeMaxDynamicSharedMemorySize, L5Cfg<R>::SMEM); init = true; }
	static int initm = 0;
	if (msm > initm) {
		cudaFuncSetAttribute(g2m_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, msm);
		cudaFuncSetAttribute(g2m_kernel<8, 0, X2_CH>, cudaFuncAttributeMaxDynamicSharedMemorySize, msm);
		initm = msm;
	}
	l5_kernel<R><<<dim3((nc + 1) / 2, HKV / 2), 768, L5Cfg<R>::SMEM, at::cuda::getCurrentCUDAStream()>>>(p);
	{ cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, "l5_kernel launch: ", cudaGetErrorString(e)); }
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3(B * (HKV / 2) * (C::ROWS / I3_G2M_W8)); cfg.blockDim = dim3(32 * I3_G2M_W8 + ((T6_PM == 2 || T6_PM == 3) ? 32 : 0)); cfg.dynamicSmemBytes = msm > 0 ? msm : 0;
	cfg.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute at[1];
	at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = at; cfg.numAttrs = 1;
	if (B >= X2_CHB) { cudaError_t e = cudaLaunchKernelEx(&cfg, g2m_kernel<8, 0, X2_CH>, p); TORCH_CHECK(e == cudaSuccess, "g2m_kernel launch: ", cudaGetErrorString(e)); }
	else
	{ cudaError_t e = cudaLaunchKernelEx(&cfg, g2m_kernel<8>, p); TORCH_CHECK(e == cudaSuccess, "g2m_kernel launch: ", cudaGetErrorString(e)); }
}
}
void attn_l9k(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
							torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor out,
							int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page, int64_t nc,
							double qk_factor, double sm_scale, torch::Tensor dbg, torch::Tensor ws, torch::Tensor cnt,
							int64_t msm1, int64_t msm8, int64_t mns, int64_t mmode) {
	TORCH_CHECK(L == 8, "attn_l9k: q=8 only");
	Params p;
	memset(&p, 0, sizeof(p));
	p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
	p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.cache_loc = cache_loc.data_ptr<int64_t>();
	p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr();
	p.k_scale = ks.data_ptr<float>(); p.v_scale = vs.data_ptr<float>();
	p.page_table = pt.data_ptr<int>(); p.seq_lens = sl.data_ptr<int>();
	p.inv_freq = nullptr;
	p.out = (__nv_bfloat16*)out.data_ptr(); p.ws = ws.data_ptr<float>(); p.cnt = cnt.data_ptr<int>();
	p.B = B; p.HQ = HQ; p.HKV = HKV; p.page = page; p.window = 0; p.pts = pt.size(1);
	p.qk_factor = qk_factor; p.sm_scale = sm_scale; p.L_ = L; p.minch = 4; p.minch2 = nc;
	p.amode = (int)mns; p.spn = (int)mmode;
	const int jr8b = (int)((mmode >> 16) & 0xff);
	if (B < jr8b) l5_launch<J3_R8LO>(p, B, HKV, nc, (int)msm8);
	else l5_launch<G2_R8>(p, B, HKV, nc, (int)msm8);
}
int64_t l9k_smem(int64_t lo) { return lo ? L5Cfg<J3_R8LO>::SMEM : L5Cfg<G2_R8>::SMEM; }
"""
KT1G_CPP = """
void attn_l9k(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
              torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor out,
              int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page, int64_t nc,
              double qk_factor, double sm_scale, torch::Tensor dbg, torch::Tensor ws, torch::Tensor cnt,
              int64_t msm1, int64_t msm8, int64_t mns, int64_t mmode);
int64_t l9k_smem(int64_t lo);
"""
_KT1G = {}


def _kt1g_mod():
	th = _KT1G.get("thread")
	if th is not None and th is not threading.current_thread():
		th.join()
	m = _KT1G.get("mod")
	if m is None:
		import hashlib
		from torch.utils.cpp_extension import load_inline
		name = "kt1g_l5g2m_" + hashlib.md5((KT1G_CPP + KT1G_CUDA).encode()).hexdigest()[:12]
		m = _KT1G["mod"] = load_inline((name) + "_S2r", cpp_sources=KT1G_CPP, cuda_sources=KT1G_CUDA, functions=["attn_l9k", "l9k_smem"],
									   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"],
									   verbose=False)
	return m


def _kt1g_ok(cfg):
	hkv = cfg["num_kv_heads"]
	return (not cfg["window"] and cfg["q_len"] == 8 and KT1G_MINB <= cfg["batch"] <= 120 and hkv % 2 == 0
			and cfg["num_q_heads"] == 8 * hkv and cfg["head_dim"] == 64 and torch.cuda.get_device_capability()[0] == 9)


def _kt1g_attention(data, qkv):
	cfg = data["config"]
	B, L, hq, hkv = cfg["batch"], cfg["q_len"], cfg["num_q_heads"], cfg["num_kv_heads"]
	dev = qkv.device
	nc = max(B, 264 * _num_sms7(dev) * 2 // hkv // 132)
	key = ("ws", str(dev), nc, hkv, B, L)
	ws = _KT1G.get(key)
	if ws is None:
		ws = _KT1G[key] = torch.full((B * (hkv // 2) * 320 * (16 * L * 136) // 4 + 64,), -1, dtype=torch.int32,
									 device=dev).view(torch.float32)
	cnt = _KT1G.get(("cnt", str(dev)))
	if cnt is None:
		cnt = _KT1G[("cnt", str(dev))] = torch.zeros(8192, dtype=torch.int32, device=dev)
		_KT1G[("dbg", str(dev))] = torch.empty(0, dtype=torch.float32, device=dev)
	out = torch.empty((B, L, hq * 64), dtype=torch.bfloat16, device=dev)
	_kt1g_mod().attn_l9k(qkv, data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
						 data["page_table"], data["seq_lens"], out, B, L, hq, hkv, cfg["page_size"], nc,
						 cfg["qk_scale_factor"], cfg["sm_scale"], _KT1G[("dbg", str(dev))], ws, cnt, 0, 0, 0, 1 | (24 << 16))
	return out


KA3_MINB = 2
KA3_MAXB = 40
KA3_TAG = "S2r"
KA3_CUDA = r"""
// m69's h3 build flags this source reads
#define BD1_HS 0
#define BS1_BK 0
#define BS1_LY 0
#define BS1_M16 0
#define BS1_PAD 0
#define BS1_W16 0
#define H3_KV4 0
#define H3_LS 1
#define H3_MINBP 5
#define H3_QLP 1
#define H3_QW4 1
#define HF1_PF 3
#define HF1_XE 1
#define HK1_KE 2
#define HK1_VS 4
#define T2_CAP 0
#define T2_CS 32
#define T2_EA 1
#define T2_MB 5
#define T2_NC 2
#define V2_C 6
#define V2_SB -46
#define Z2_PF 1
#define Z2_TG 2
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
struct Params {
	const __nv_bfloat16* qkv; const int64_t* cache_loc;
	uint8_t* kc; uint8_t* vc; const float* k_scale; const float* v_scale;
	const int* page_table; const int* seq_lens; const float* inv_freq;
	__nv_bfloat16* out; float* ws; float* ws2; int* cnt;
	int B, HQ, HKV, page, window, pts, minch, L_, flat, minch2, amode, spn; float qk_factor, sm_scale;
	long long* dbg;
	int* tab; int cont;
	float* wsf;
};
#define DEV __device__ __forceinline__
DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void cp16(uint32_t dst, const void* src, bool valid) {
	int sz = valid ? 16 : 0;
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}
DEV uint32_t pack4(float a, float b, float c, float d) {
	unsigned short lo, hi;
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(b), "f"(a));
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(d), "f"(c));
	return (uint32_t)lo | ((uint32_t)hi << 16);
}
DEV uint32_t up_lo(uint32_t x) { uint32_t r; unsigned short h = (unsigned short)(x & 0xffff);
	asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(h)); return r; }
DEV uint32_t up_hi(uint32_t x) { uint32_t r; unsigned short h = (unsigned short)(x >> 16);
	asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(h)); return r; }
DEV uint32_t hmul2s(uint32_t a, uint32_t b) { uint32_t r; asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
							 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEV void stsm4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
	asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEV void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
DEV void wg_m64n8k32_e4m3_ss(float (&d)[4], uint64_t da, uint64_t db, int accum) {
	asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}\n"
		: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(da), "l"(db), "r"(accum));
}
DEV uint32_t hmax2u(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
DEV void mb_init(uint32_t bar, int cnt) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }
DEV void cp_mb_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(bar) : "memory"); }
DEV void mb_waitp(uint32_t bar, uint32_t par) {
	asm volatile("{\n.reg .pred P;\nWAITP%=:\nmbarrier.try_wait.parity.shared.b64 P, [%0], %1;\n@!P bra WAITP%=;\n}\n" :: "r"(bar), "r"(par) : "memory");
}
constexpr int TILE = 64;
DEV uint32_t mapa(uint32_t addr, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank)); return r; }
DEV void vs3_hss(uint32_t (&d)[8][2], uint64_t adesc, uint64_t desc, int accum) {
	asm volatile(
		"{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
		"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
		"%16, %17, p, 1, 1;\n}\n"
		: "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1]), "+r"(d[3][0]), "+r"(d[3][1]),
			"+r"(d[4][0]), "+r"(d[4][1]), "+r"(d[5][0]), "+r"(d[5][1]), "+r"(d[6][0]), "+r"(d[6][1]), "+r"(d[7][0]), "+r"(d[7][1])
		: "l"(adesc), "l"(desc), "r"(accum));
}
DEV uint32_t vs3_hfma2(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEV uint32_t vs3_h2bc(float x) { __half2 h = __float2half2_rn(x); return *(uint32_t*)&h; }
DEV int swz64(int row, int chunk) { return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4); }
DEV uint64_t wg_desc64(uint32_t saddr) {
	return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
DEV uint32_t u9_sch(uint32_t s, uint32_t sl2h, uint32_t ncq) {
	uint32_t y, r;
	asm("fma.rn.relu.f16x2 %0, %1, %2, %3;" : "=r"(y) : "r"(s), "r"(sl2h), "r"(ncq));
	asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(y), "r"(0x48004800u), "r"(0x64006400u));
	return r;
}
DEV uint32_t u9_hsub2(uint32_t a, uint32_t b) { uint32_t r; asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV void wg_m64n72k32_e4m3_rs(float (&d)[9][4], const uint32_t (&a)[4], uint64_t desc) {
	asm volatile(
		"{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
		"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
		"{%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
		: "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
			"+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
			"+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
			"+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
			"+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3])
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
static_assert(BS1_BK == 2 || (!BS1_LY && !BS1_W16 && !BS1_M16), "bs1: LY / W16 / M16 are BK 2 options");
static_assert(!BS1_PAD || !BS1_BK, "bs1 PAD: the m64 layout only");
DEV uint4 h3_ldv4(const void* a) { uint4 r; asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(a)); return r; }
DEV uint32_t h3_ldu32(const void* a) { uint32_t r; asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(a)); return r; }
DEV int64_t h3_ld64(const void* a) { int64_t r; asm volatile("ld.global.nc.s64 %0, [%1];" : "=l"(r) : "l"(a)); return r; }
DEV int h3_lds32(const void* a) { int r; asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(r) : "l"(a)); return r; }
#define H3_LDV4(a) h3_ldv4(a)
#define H3_LDU32(a) h3_ldu32(a)
#define H3_LD64(a) h3_ld64(a)
#define H3_LDS32(a) h3_lds32(a)
DEV float h3_ldf(const void* a) { float r; asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(r) : "l"(a)); return r; }
#define H3_LDF(a) h3_ldf(a)
#define HK1_ISS(TT, SRC, OFF, Q0, NQ) do { const int c4_ = lane & 3, r8_ = lane >> 2; \
		uint8_t* const tb_ = tiles + (TT) * C::TILE + (OFF); const uint8_t* const sr_ = (SRC) + myh * 64 + c4_ * 16; \
		_Pragma("unroll") for (int qq_ = 0; qq_ < (NQ); ++qq_) { \
			const int q_ = (Q0) + qq_, rr_ = 8 * q_ + r8_, row_ = __shfl_sync(0xffffffff, q_ < 4 ? ra[NS - 1] : rb[NS - 1], rr_ & 31); \
			cp16(smem_u32(tb_ + swz64(rr_, c4_)), sr_ + (size_t)row_ * rowB, (TT) * 64 + rr_ < ntok); } } while (0)
static_assert(V2_C + 2 <= 8, "v2: e4m3 code headroom (exact max: P <= 2^(C + 0.1))");
#define Z2_WSOFF
#define Z2_SNA *(const float4*)(sn + er * 8)
#define Z2_SNB *(const float4*)(sn + er * 8 + 4)
#define Z2_NVV(jj, np_) (DPL == 4 ? *(const uint32_t*)np_ : (uint32_t)*(const uint16_t*)np_)
DEV void z2_st8(void* a, uint32_t x, uint32_t y) { asm volatile("st.relaxed.gpu.global.v2.b32 [%0], {%1, %2};\n" :: "l"(a), "r"(x), "r"(y) : "memory"); }
DEV uint2 z2_ld8(const void* a) { uint2 v; asm volatile("ld.relaxed.gpu.global.v2.b32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(a) : "memory"); return v; }
template <int CL> struct H3PCfgT {
	static constexpr int NS = 16 / CL, TPC = 128 * NS, RPR = 64 / CL;
	static constexpr int TB = 64 * 64;
	static constexpr int TILE = 2 * TB;
	static constexpr int VT1 = 4608;
	static constexpr int Q = NS * 2 * TILE;
	static constexpr int RT = Q + 4096;
	static constexpr int NTK = RT + 2048, NTV = NTK + 512;
	static constexpr int SN = NTV + 512;
	static constexpr int BAR = SN + 256;
	static constexpr int SLOT = BAR + 128;
	static constexpr int MLP = SLOT + 4096;
	static constexpr int SMEM = MLP + 512;
	static constexpr int SLOT_TX = 4096 + 512;
	static constexpr int SMEM_AL = (SMEM + 1023) & ~1023;
	static constexpr int NCP = 64 * 128 + 512, NCH = 4 * NCP, NCM = SMEM_AL, SMEM_NC = NCM + NCH;
	static constexpr int SMEM_NCX = SMEM_NC + 64 * 17 * 4;
	static constexpr int SMEM_T2 = (T2_NC == 2 && !T2_CAP) ? SMEM : (T2_NC == 2 && T2_CAP > 1) ? T2_CAP * 1024 : SMEM_NCX;
};
template <int CL, int NH = 1>
__global__ void __launch_bounds__(128 * NH, NH == 2 ? 2 : ((T2_NC && CL == 8) ? T2_MB : H3_MINBP)) h3p_kernel(Params p) {
	// kA3 (--trig): the next kernel (kee's o projection, a programmatic dependent) may launch and start its weight
	// prologue now, as after kee's attention; it still waits for this grid to finish before it reads the output
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	using C = H3PCfgT<CL>;
	constexpr int NS = C::NS, RPR = C::RPR, TPC = C::TPC, RW = RPR / 4, LPR = 32 / RW, DPL = 64 / LPR;
	constexpr int L = 8;
	extern __shared__ __align__(1024) uint8_t smem_[];
	const int wg = 0;
	uint8_t* smem = smem_ + wg * C::SMEM_AL;
	const int tid = threadIdx.x & 127, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3, mt = warp;
	constexpr bool NC = T2_NC && CL == 8 && NH == 1;
	constexpr bool NC1 = NC && T2_NC == 1, NC2 = NC && T2_NC == 2;
	constexpr bool HKE = HK1_KE && H3_LS && NS == 2 && !H3_KV4 && NH == 1;
	constexpr bool HPF = HF1_PF && NC2 && H3_LS && NS == 2 && !H3_KV4 && H3_QW4 && H3_QLP;
	constexpr bool HP2 = HPF && HF1_PF == 2;
	constexpr bool HP3 = HPF && HF1_PF == 3;
	constexpr bool HQ8 = HP2 || HP3;
	constexpr bool HXE = HF1_XE && NC2 && H3_LS && NS == 2 && !H3_KV4;
	constexpr bool V2F = NC2;
	const int rk = (int)(blockIdx.x & (CL - 1)), clid = (int)(blockIdx.x / CL);
	const int b = (clid >> 1), myh = (clid & 1);
#define H3SYNC() do { __syncthreads(); } while (0)
#define H3SYNC64() do { asm volatile("bar.sync %0, 64;\n" :: "r"(1 + 2 * wg) : "memory"); } while (0)
	const int HQ = p.HQ, HKV = p.HKV, rowB = HKV * 64, qkvW = (2 * HQ + 2 * HKV) * 64;
	const int R0 = rk * RPR, myj = R0 >> 3, myq = R0 & 7;
	const int er = (2 * warp + (lane >> 4)), dl = lane & (LPR - 1), d0 = DPL * dl;
	uint8_t* tiles = smem;
	uint8_t* qs = smem + C::Q;
	float2* rtab = (float2*)(smem + C::RT);
	uint8_t* ntk = smem + C::NTK;
	uint8_t* ntv = smem + C::NTV;
	float* sn = (float*)(smem + C::SN);
	uint8_t* slots = smem + C::SLOT;
	float2* mlp = (float2*)(smem + C::MLP);
	const uint32_t bar0 = smem_u32(smem + C::BAR), mbr = bar0 + 32 * NS, qbr = mbr + 8;
	const int seq = H3_LDS32(p.seq_lens + b);
	{
		if (Z2_TG && (Z2_PF & 1) && tid < CL)
			asm volatile("prefetch.global.L2 [%0];\n" :: "l"((const uint8_t*)p.ws + (size_t)clid * (CL * C::NCP) + tid * C::NCP + 8192 + R0 * 8) : "memory");
		if (Z2_TG && (Z2_PF & 2) && tid >= 64)
			asm volatile("prefetch.global.L2 [%0];\n" :: "l"((const uint8_t*)p.ws + (size_t)clid * (CL * C::NCP) + ((tid >> 3) & 7) * C::NCP + (R0 + (tid & 7)) * 128) : "memory");
	}
	const float kscale = H3_LDF(p.k_scale), vscale = H3_LDF(p.v_scale);
	const float sl2 = p.sm_scale * p.qk_factor * kscale * 1.4426950408889634f;
	const float ifr = H3_LDF(p.inv_freq + lane);
	const __nv_bfloat16* gqp = p.qkv + (size_t)(b * L + myj) * qkvW + (HQ + 2 * HKV) * 64 + (myh * 8 + myq + er) * 64 + d0;
	const uint32_t gq = H3_LDU32(gqp), gq1 = H3_LDU32(gqp + 2);
	const int c8 = tid & 7, qr = tid >> 3;
	uint4 xqa[8];
	{
		#pragma unroll
		for (int k = 0; k < 8; ++k) xqa[k] = tid < 64 ? H3_LDV4((p.qkv + (size_t)(b * L + k) * qkvW + (myh * 8 + qr) * 64 + 8 * c8)) : make_uint4(0, 0, 0, 0);
	}
	const uint4 xq = make_uint4(0, 0, 0, 0);
	const int tn = (tid ^ 64);
	const int nr = tn >> 3, nj = nr >> 1, nkind = nr & 1;
	const uint4 xn = tn < 64 ? H3_LDV4((p.qkv + (size_t)(b * L + nj) * qkvW + (nkind ? HQ + HKV : HQ) * 64 + myh * 64 + 8 * c8)) : make_uint4(0, 0, 0, 0);
	const int nr2 = (tn + 64) >> 3, nj2 = nr2 >> 1, nkind2 = nr2 & 1;
	const uint4 xn2 = tn < 64 ? H3_LDV4((p.qkv + (size_t)(b * L + nj2) * qkvW + (nkind2 ? HQ + HKV : HQ) * 64 + myh * 64 + 8 * c8)) : make_uint4(0, 0, 0, 0);
	const bool wr = rk == CL - 1 && tn < 64;
	const int64_t crow = wr ? H3_LD64(p.cache_loc + b * L + nj) : 0;
	const int64_t crow2 = wr ? H3_LD64(p.cache_loc + b * L + nj2) : 0;
	{
		if (tn < 64) { uint4* const xs_ = (uint4*)(tiles + 3 * C::TILE + C::TB); xs_[tn] = xn; xs_[64 + tn] = xn2; }
	}
	if (tid == 0) {
		#pragma unroll
		for (int i = 0; i < 4 * NS; ++i) mb_init(bar0 + 8 * i, (HKE && HK1_VS == 4 && (i == 5 || i == 7)) ? 64 : 32);
		mb_init(mbr, 1);
		mb_init(qbr, 1);
		asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
	}
	__syncthreads();
	const int n = min(seq, p.window - 1), start = seq - n;
	const int ntok = max(0, min(TPC, n - rk * TPC));
	int ra[NS], rb[NS];
	constexpr bool LS = H3_LS && NS == 2 && !H3_KV4;
	{
		if (warp >= 2) {
			const int ta = (warp - 2) * 64 + lane;
			ra[0] = ta < ntok ? __ldg(p.page_table + (size_t)b * p.pts + start + rk * TPC + ta) : 0;
			rb[0] = ta + 32 < ntok ? __ldg(p.page_table + (size_t)b * p.pts + start + rk * TPC + ta + 32) : 0;
		}
		const int ta = (2 + ((warp & 1))) * 64 + lane;
		ra[NS - 1] = ta < ntok ? __ldg(p.page_table + (size_t)b * p.pts + start + rk * TPC + ta) : 0;
		rb[NS - 1] = ta + 32 < ntok ? __ldg(p.page_table + (size_t)b * p.pts + start + rk * TPC + ta + 32) : 0;
	}
	{
		if (warp >= 2) {
			const int c4 = lane & 3, r8 = lane >> 2;
			const uint8_t* kc = p.kc + myh * 64 + c4 * 16;
			const uint8_t* vc = p.vc + myh * 64 + c4 * 16;
			const int tt = warp - 2;
			uint8_t* tb = tiles + tt * C::TILE;
			#pragma unroll
			for (int q = 0; q < 8; ++q) {
				const int rr = 8 * q + r8, row = __shfl_sync(0xffffffff, q < 4 ? ra[0] : rb[0], rr & 31);
				cp16(smem_u32(tb + swz64(rr, c4)), kc + (size_t)row * rowB, tt * 64 + rr < ntok);
			}
			cp_mb_arrive(bar0 + 16 * tt);
			#pragma unroll
			for (int q = 0; q < 8; ++q) {
				const int rr = 8 * q + r8, row = __shfl_sync(0xffffffff, q < 4 ? ra[0] : rb[0], rr & 31);
				cp16(smem_u32(tb + C::TB + swz64(rr, c4)), vc + (size_t)row * rowB, tt * 64 + rr < ntok);
			}
			cp_mb_arrive(bar0 + 16 * tt + 8);
			{
				asm volatile("bar.sync 5, 128;\n" ::: "memory");
				#pragma unroll
				for (int it = 0; it < 2; ++it) {
					const uint4 xv = (((const uint4*)(tiles + 3 * C::TILE + C::TB))[64 * it + tn]);
					const int nj_ = it ? nj2 : nj, nk_ = it ? nkind2 : nkind;
					float x[8];
					const __nv_bfloat162* xb = (const __nv_bfloat162*)&xv;
					#pragma unroll
					for (int q = 0; q < 4; ++q) { const float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
					float ss = 0.f;
					#pragma unroll
					for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
					ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
					if (nk_ == 0) {
						const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
						#pragma unroll
						for (int q = 0; q < 4; ++q) {
							const float2 cs = rtab[nj_ * 32 + 4 * c8 + q];
							const float a = x[2 * q] * rs, c = x[2 * q + 1] * rs;
							x[2 * q] = a * cs.x - c * cs.y; x[2 * q + 1] = a * cs.y + c * cs.x;
						}
					}
					const float sc = 1.f / (nk_ ? vscale : kscale);
					const uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
					*(uint2*)((nk_ ? ntv : ntk) + swz64(nj_, c8 >> 1) + 8 * (c8 & 1)) = v;
					if (wr) *(uint2*)((nk_ ? p.vc : p.kc) + (size_t)(it ? crow2 : crow) * rowB + myh * 64 + 8 * c8) = v;
				}
			}
		}
	}
	if (NH == 2 && warp >= 2) {
		const int c8 = lane & 7, r4 = lane >> 3, hh = c8 >> 2, kv = warp - 2;
		const uint8_t* src = (kv ? p.vc : p.kc) + c8 * 16;
		uint8_t* hb = smem_ + hh * C::SMEM_AL + kv * C::TB;
		const uint32_t ba0 = smem_u32(smem_ + C::BAR) + 8 * kv, ba1 = ba0 + C::SMEM_AL;
		#pragma unroll
		for (int s_ = 0; s_ < NS; ++s_) {
			const int tt = 2 * s_ + wg;
			uint8_t* tb = hb + tt * C::TILE;
			#pragma unroll
			for (int q = 0; q < 16; ++q) {
				const int rr = 4 * q + r4, row = __shfl_sync(0xffffffff, q < 8 ? ra[s_] : rb[s_], rr & 31);
				cp16(smem_u32(tb + swz64(rr, c8 & 3)), src + (size_t)row * rowB, tt * 64 + rr < ntok);
			}
			cp_mb_arrive(ba0 + 16 * tt);
			cp_mb_arrive(ba1 + 16 * tt);
		}
	} else if (warp >= 2) {
	} else {
		#pragma unroll
		for (int k2 = 0; k2 < (4); ++k2) {
			const int j = warp + 2 * k2;
			const float ang = __fmul_rn((float)(seq + j), ifr);
			const double ad = (double)ang, kq = rint(ad * 0.15915494309189535);
			float sn_, cs; __sincosf((float)fma(-kq, 6.283185307179586, ad), &sn_, &cs);
			rtab[j * 32 + lane] = make_float2(cs, sn_);
		}
		H3SYNC64();
		asm volatile("bar.arrive 5, 128;\n" ::: "memory");
		{
		#pragma unroll
		for (int k = 0; k < 8; ++k) {
			float x[8];
			const __nv_bfloat162* xb = (const __nv_bfloat162*)&xqa[k];
			#pragma unroll
			for (int q = 0; q < 4; ++q) { const float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
			float ss = 0.f;
			#pragma unroll
			for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
			ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
			const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
			#pragma unroll
			for (int q = 0; q < 4; ++q) {
				const float2 cs = rtab[k * 32 + 4 * c8 + q];
				const float a = x[2 * q] * rs, c = x[2 * q + 1] * rs;
				x[2 * q] = a * cs.x - c * cs.y; x[2 * q + 1] = a * cs.y + c * cs.x;
			}
			*(uint2*)(qs + swz64(k * 8 + qr, c8 >> 1) + 8 * (c8 & 1)) = make_uint2(pack4(x[0], x[1], x[2], x[3]), pack4(x[4], x[5], x[6], x[7]));
		}
		}
		if (!H3_QLP && tid < 32) {
			float x[8];
			const __nv_bfloat162* xb = (const __nv_bfloat162*)&xq;
			#pragma unroll
			for (int q = 0; q < 4; ++q) { const float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
			float ss = 0.f;
			#pragma unroll
			for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
			ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
			const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
			#pragma unroll
			for (int q = 0; q < 4; ++q) {
				const float2 cs = rtab[myj * 32 + 4 * c8 + q];
				const float a = x[2 * q] * rs, c = x[2 * q + 1] * rs;
				x[2 * q] = a * cs.x - c * cs.y; x[2 * q + 1] = a * cs.y + c * cs.x;
			}
			*(uint2*)(qs + swz64(myj * 8 + myq + qr, c8 >> 1) + 8 * (c8 & 1)) = make_uint2(pack4(x[0], x[1], x[2], x[3]), pack4(x[4], x[5], x[6], x[7]));
		}
		asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
		H3SYNC64();
		{ const int tt = 2 + (warp & 1); HK1_ISS(tt, p.kc, 0, 0, 8); cp_mb_arrive(bar0 + 16 * tt); }
		{}
		#pragma unroll
		for (int k4 = 0; k4 < (0); ++k4) {
			const int it = tid + 64 * k4, dst = it % CL, ch = it / CL, off = swz64(myj * 8 + myq + (ch >> 2), ch & 3);
			const uint4 v = *(const uint4*)(qs + off);
			asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
									 :: "r"(mapa(smem_u32(qs + off), dst)), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(mapa(qbr, dst)) : "memory");
		}
	}
	const uint32_t qsb = smem_u32(qs);
	asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
	H3SYNC();
	{
		float s4[4];
		const uint32_t nkb = smem_u32(ntk);
		wg_fence();
		wg_m64n8k32_e4m3_ss(s4, wg_desc64(qsb), wg_desc64(nkb), 0);
		wg_m64n8k32_e4m3_ss(s4, wg_desc64(qsb + 32), wg_desc64(nkb + 32), 1);
		wg_commit(); wg_wait0();
		if (mt == (R0 >> 4)) {
			#pragma unroll
			for (int e = 0; e < 2; ++e) {
				const int gi = g + 8 * e - (R0 & 15);
				if (gi >= 0 && gi < RPR) {
					const float v0 = e ? s4[2] : s4[0], v1 = e ? s4[3] : s4[1];
					sn[gi * 8 + 2 * t] = 2 * t <= myj ? v0 * sl2 : -INFINITY;
					sn[gi * 8 + 2 * t + 1] = 2 * t + 1 <= myj ? v1 * sl2 : -INFINITY;
				}
			}
		}
	}
	const int jr0 = 2 * mt, jr1 = 2 * mt + 1;
	const uint32_t sl2h = vs3_h2bc(sl2);
	constexpr int NO = 9;
	float o[NO][4];
	#pragma unroll
	for (int i = 0; i < NO; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
	float m0 = -1e30f, m1 = -1e30f;
	float ls0 = 0.f, ls1 = 0.f;
	uint32_t v2mh = 0xfc00fc00u;
	const int lm_ = lane >> 3, li_ = lane & 7;
	const uint32_t ldo0 = (uint32_t)swz64(16 * (lm_ >> 1) + 8 * (lm_ & 1) + li_, mt), ldo1 = ldo0 + 2048u;
	const uint32_t sto0 = (uint32_t)swz64(16 * mt + 8 * (lm_ & 1) + li_, lm_ >> 1), sto1 = (uint32_t)swz64(16 * mt + 8 * (lm_ & 1) + li_, 2 + (lm_ >> 1));
	auto vtr = [&](const uint8_t* sv, uint8_t* vt) {
		uint32_t r[8];
		ldsm4t(smem_u32(sv) + ldo0, r[0], r[1], r[2], r[3]);
		ldsm4t(smem_u32(sv) + ldo1, r[4], r[5], r[6], r[7]);
		return [&, r]() {
			stsm4(smem_u32(vt) + sto0, __byte_perm(r[0], r[1], 0x6420), __byte_perm(r[0], r[1], 0x7531), __byte_perm(r[2], r[3], 0x6420), __byte_perm(r[2], r[3], 0x7531));
			stsm4(smem_u32(vt) + sto1, __byte_perm(r[4], r[5], 0x6420), __byte_perm(r[4], r[5], 0x7531), __byte_perm(r[6], r[7], 0x6420), __byte_perm(r[6], r[7], 0x7531));
			*(uint32_t*)(vt + 4096 + tid * 4) = 0x38383838u;
		};
	};
	#pragma unroll
	for (int s_ = 0; s_ < NS; ++s_) {
		if (ntok <= 128 * s_) break;
		uint32_t sa[8][2], sb[8][2];
		const int pos0 = start + rk * TPC + 128 * s_, nk = ntok - 128 * s_;
		uint8_t* st = tiles + s_ * 2 * C::TILE;
		const uint32_t skb0 = smem_u32(st), skb1 = skb0 + C::TILE, bs = bar0 + 32 * s_;
		mb_waitp(bs, 0);
		wg_fence();
		vs3_hss(sa, wg_desc64(qsb), wg_desc64(skb0), 0);
		vs3_hss(sa, wg_desc64(qsb + 32), wg_desc64(skb0 + 32), 1);
		wg_commit();
		mb_waitp(bs + 16, 0);
		vs3_hss(sb, wg_desc64(qsb), wg_desc64(skb1), 0);
		vs3_hss(sb, wg_desc64(qsb + 32), wg_desc64(skb1 + 32), 1);
		wg_commit();
		if (HKE && s_ == 0) {
			const int tt = 2 + (warp & 1);
			{ HK1_ISS(tt, p.vc, C::TB, 4 * (warp >> 1), 4); cp_mb_arrive(bar0 + 16 * tt + 8); }
		} else if (LS && s_ == 0 && (!BD1_HS || !(warp & 1))) {
			const int c4 = lane & 3, r8 = lane >> 2, tt = 2 + (warp >> 1), kv = warp & 1;
			const uint8_t* src = (kv ? p.vc : p.kc) + myh * 64 + c4 * 16;
			uint8_t* tb = tiles + tt * C::TILE + kv * C::TB;
			#pragma unroll
			for (int q = 0; q < 8; ++q) {
				const int rr = 8 * q + r8, row = __shfl_sync(0xffffffff, q < 4 ? ra[NS - 1] : rb[NS - 1], rr & 31);
				cp16(smem_u32(tb + swz64(rr, c4)), src + (size_t)row * rowB, tt * 64 + rr < ntok);
			}
			cp_mb_arrive(bar0 + 16 * tt + 8 * kv);
		}
		mb_waitp(bs + 8, 0);
		mb_waitp(bs + 24, 0);
		{
			if ((Z2_PF & 4) && s_ == NS - 1 && tid >= 64)
				asm volatile("prefetch.global.L2 [%0];\n" :: "l"((const uint8_t*)p.ws + (size_t)clid * (CL * C::NCP) + ((tid >> 3) & 7) * C::NCP + (R0 + (tid & 7)) * 128) : "memory");
		}
		auto st0 = vtr(st + C::TB, st);
		wg_wait0();
		;
		H3SYNC();
		st0();
		{ auto st1 = vtr(st + C::TILE + C::TB, st + C::VT1); st1(); }
		asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
		;
		const bool full = nk >= 128 && pos0 >= seq + (L - 1) - p.window + 1;
		const int z2lx = seq + (L - 1) - p.window + 1 - pos0;
		const bool z2fe = V2F && nk >= 128 && z2lx <= 8, z2fc = V2F && z2lx <= 0 && nk >= 120;
#define Z2_MASK8(TT, NN) do { _Pragma("unroll") for (int e = 0; e < 2; ++e) { \
			const int r = (TT) * 64 + (NN) * 8 + 2 * t, jr = e ? jr1 : jr0, lim = seq + jr - p.window + 1 - pos0; \
			const bool ok0 = r < nk && r >= lim, ok1 = r + 1 < nk && r + 1 >= lim; \
			uint32_t& s2 = (TT) ? sb[NN][e] : sa[NN][e]; \
			s2 = (ok0 ? (s2 & 0xffffu) : 0xfc00u) | (ok1 ? (s2 & 0xffff0000u) : 0xfc000000u); } } while (0)
		if (!full && z2fe) Z2_MASK8(0, 0);
		else if (!full && z2fc) Z2_MASK8(1, 7);
		else
#undef Z2_MASK8
		if (!full) {
			#pragma unroll
			for (int tt = 0; tt < 2; ++tt) {
				#pragma unroll
				for (int nn = 0; nn < 8; ++nn) {
					#pragma unroll
					for (int e = 0; e < 2; ++e) {
						const int r = tt * 64 + nn * 8 + 2 * t, jr = e ? jr1 : jr0;
						const int lim = seq + jr - p.window + 1 - pos0;
						const bool ok0 = r < nk && r >= lim, ok1 = r + 1 < nk && r + 1 >= lim;
						uint32_t& s2 = tt ? sb[nn][e] : sa[nn][e];
						s2 = (ok0 ? (s2 & 0xffffu) : 0xfc00u) | (ok1 ? (s2 & 0xffff0000u) : 0xfc000000u);
					}
				}
			}
		}
		uint32_t nm0, nm1;
		uint32_t v2qa[2][4], v2qb[2][4];
		{
			constexpr float KC = (float)V2_C + 7.f + V2_SB / 800.f;
			const uint32_t x0 = hmax2u(hmax2u(hmax2u(hmax2u(sa[0][0], sa[1][0]), hmax2u(sa[2][0], sa[3][0])), hmax2u(hmax2u(sa[4][0], sa[5][0]), hmax2u(sa[6][0], sa[7][0]))),
																 hmax2u(hmax2u(hmax2u(sb[0][0], sb[1][0]), hmax2u(sb[2][0], sb[3][0])), hmax2u(hmax2u(sb[4][0], sb[5][0]), hmax2u(sb[6][0], sb[7][0]))));
			const uint32_t x1 = hmax2u(hmax2u(hmax2u(hmax2u(sa[0][1], sa[1][1]), hmax2u(sa[2][1], sa[3][1])), hmax2u(hmax2u(sa[4][1], sa[5][1]), hmax2u(sa[6][1], sa[7][1]))),
																 hmax2u(hmax2u(hmax2u(sb[0][1], sb[1][1]), hmax2u(sb[2][1], sb[3][1])), hmax2u(hmax2u(sb[4][1], sb[5][1]), hmax2u(sb[6][1], sb[7][1]))));
			uint32_t y = hmax2u(__byte_perm(x0, x1, 0x5410), __byte_perm(x0, x1, 0x7632));
			y = hmax2u(y, __shfl_xor_sync(0xffffffff, y, 1)); y = hmax2u(y, __shfl_xor_sync(0xffffffff, y, 2));
			v2mh = hmax2u(v2mh, hmul2s(y, sl2h));
			const uint32_t nq = u9_hsub2(vs3_h2bc(KC), v2mh);
			const uint32_t nq0 = __byte_perm(nq, nq, 0x1010), nq1 = __byte_perm(nq, nq, 0x3232);
			const float me0 = KC - __low2float(*(const __half2*)&nq), me1 = KC - __high2float(*(const __half2*)&nq);
			if (s_ > 0) {
				const float c0 = ex2(m0 - me0), c1 = ex2(m1 - me1);
				#pragma unroll
				for (int i = 0; i < NO; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
			}
			m0 = me0; m1 = me1;
			#pragma unroll
			for (int kk = 0; kk < 2; ++kk) {
				v2qa[kk][0] = __byte_perm(u9_sch(sa[4 * kk][0], sl2h, nq0), u9_sch(sa[4 * kk + 1][0], sl2h, nq0), 0x6420);
				v2qa[kk][1] = __byte_perm(u9_sch(sa[4 * kk][1], sl2h, nq1), u9_sch(sa[4 * kk + 1][1], sl2h, nq1), 0x6420);
				v2qa[kk][2] = __byte_perm(u9_sch(sa[4 * kk + 2][0], sl2h, nq0), u9_sch(sa[4 * kk + 3][0], sl2h, nq0), 0x6420);
				v2qa[kk][3] = __byte_perm(u9_sch(sa[4 * kk + 2][1], sl2h, nq1), u9_sch(sa[4 * kk + 3][1], sl2h, nq1), 0x6420);
				v2qb[kk][0] = __byte_perm(u9_sch(sb[4 * kk][0], sl2h, nq0), u9_sch(sb[4 * kk + 1][0], sl2h, nq0), 0x6420);
				v2qb[kk][1] = __byte_perm(u9_sch(sb[4 * kk][1], sl2h, nq1), u9_sch(sb[4 * kk + 1][1], sl2h, nq1), 0x6420);
				v2qb[kk][2] = __byte_perm(u9_sch(sb[4 * kk + 2][0], sl2h, nq0), u9_sch(sb[4 * kk + 3][0], sl2h, nq0), 0x6420);
				v2qb[kk][3] = __byte_perm(u9_sch(sb[4 * kk + 2][1], sl2h, nq1), u9_sch(sb[4 * kk + 3][1], sl2h, nq1), 0x6420);
			}
		}
		uint32_t qa[2][4], qb[2][4];
		{
			#pragma unroll
			for (int kk = 0; kk < 2; ++kk) {
				#pragma unroll
				for (int i = 0; i < 4; ++i) { qa[kk][i] = v2qa[kk][i]; qb[kk][i] = v2qb[kk][i]; }
			}
		}
		;
		H3SYNC();
		;
		const uint32_t vtb0 = skb0, vtb1 = skb0 + C::VT1;
		wg_fence();
		wg_m64n72k32_e4m3_rs(o, qa[0], wg_desc64(vtb0));
		wg_m64n72k32_e4m3_rs(o, qa[1], wg_desc64(vtb0 + 32));
		wg_m64n72k32_e4m3_rs(o, qb[0], wg_desc64(vtb1));
		wg_m64n72k32_e4m3_rs(o, qb[1], wg_desc64(vtb1 + 32));
		wg_commit();
		wg_wait0();
	}
	{ m0 -= (float)V2_C; m1 -= (float)V2_C; }
	uint8_t* const wsb = (uint8_t*)p.ws + Z2_WSOFF (size_t)clid * (CL * C::NCP);
	int* const cnt_ = p.cnt + clid * T2_CS;
	uint32_t t2old = 0;
	uint2 z2w[CL], z2m = make_uint2(0u, 0u);
	const uint8_t* const z2q = wsb + (R0 + er) * 128 + d0 * 2;
	const uint8_t* const z2mp = wsb + 8192 + (R0 + er) * 8 + (dl & 7) * C::NCP;
	{
		{
			uint8_t* mine = wsb + rk * C::NCP;
			const float l0 = o[NO - 1][0], l1 = o[NO - 1][2];
			const float i0 = l0 > 0.f ? (__frcp_rn(l0)) : 0.f, i1 = l1 > 0.f ? (__frcp_rn(l1)) : 0.f;
			#pragma unroll
			for (int rr = 0; rr < 2; ++rr) {
				const int R = mt * 16 + g + 8 * rr;
				const float iv = rr ? i1 : i0;
				#pragma unroll
				for (int D = 0; D < 4; ++D) {
					const __half2 h0 = __floats2half2_rn(o[2 * D][2 * rr] * iv, o[2 * D + 1][2 * rr] * iv);
					const __half2 h1 = __floats2half2_rn(o[2 * D][2 * rr + 1] * iv, o[2 * D + 1][2 * rr + 1] * iv);
					*(uint2*)(mine + R * 128 + (16 * D + 4 * t) * 2) = make_uint2(*(const uint32_t*)&h0, *(const uint32_t*)&h1);
				}
				if (t == 0) {
					z2_st8(mine + 8192 + R * 8, __float_as_uint(rr ? m1 : m0), __float_as_uint(rr ? l1 : l0));
				}
			}
		}
		if (NC2 && (ntok == 0 || (T2_EA && !Z2_TG))) H3SYNC();
		;
		{
			if (dl < 8) z2m = z2_ld8(z2mp);
		}
		if (NC2 && T2_EA && !Z2_TG && tid == 0)
			asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;\n" : "=r"(t2old) : "l"(cnt_) : "memory");
	}
	float sg[DPL];
	{
		const float2 g0 = __bfloat1622float2(*(const __nv_bfloat162*)&gq);
		sg[0] = __frcp_rn(1.f + __expf(-g0.x)); sg[1] = __frcp_rn(1.f + __expf(-g0.y));
		{
			const float2 g1 = __bfloat1622float2(*(const __nv_bfloat162*)&gq1);
			sg[2] = __frcp_rn(1.f + __expf(-g1.x)); sg[3] = __frcp_rn(1.f + __expf(-g1.y));
		}
	}
	float Mn, Ln = 0.f, nv[DPL];
	#pragma unroll
	for (int d = 0; d < DPL; ++d) nv[d] = 0.f;
	{
		float sv[8];
		const float4 s0 = Z2_SNA, s1 = Z2_SNB;
		sv[0] = s0.x; sv[1] = s0.y; sv[2] = s0.z; sv[3] = s0.w; sv[4] = s1.x; sv[5] = s1.y; sv[6] = s1.z; sv[7] = s1.w;
		Mn = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[2], sv[3])), fmaxf(fmaxf(sv[4], sv[5]), fmaxf(sv[6], sv[7])));
		#pragma unroll
		for (int jj = 0; jj < 8; ++jj) {
			const float pj = ex2(sv[jj] - Mn);
			Ln += pj;
			const uint8_t* np_ = ntv + swz64(jj, d0 >> 4) + (d0 & 15);
			const uint32_t vv = Z2_NVV(jj, np_);
			const uint32_t v01 = up_lo(vv);
			const float2 f0 = __half22float2(*(const __half2*)&v01);
			nv[0] = fmaf(pj, f0.x, nv[0]); nv[1] = fmaf(pj, f0.y, nv[1]);
			{
				const uint32_t v23 = up_hi(vv);
				const float2 f1 = __half22float2(*(const __half2*)&v23);
				nv[2] = fmaf(pj, f1.x, nv[2]); nv[3] = fmaf(pj, f1.y, nv[3]);
			}
		}
	}
	uint2 gpv[CL];
	float2 gml[CL];
	{
		;
		{
			for (int z2it = 0; z2it < (1 << 22); ++z2it) {
				const bool ok = dl >= 8 || (z2m.x != 0xffffffffu && z2m.y != 0xffffffffu);
				if (__all_sync(0xffffffffu, ok)) break;
				if (!ok) z2m = z2_ld8(z2mp);
			}
			#pragma unroll
			for (int q = 0; q < CL; ++q) z2w[q] = z2_ld8(z2q + q * C::NCP);
		}
		for (int z2it = 0; z2it < (1 << 22); ++z2it) {
			uint32_t bad = 0u;
			#pragma unroll
			for (int q = 0; q < CL; ++q) bad |= (z2w[q].x == 0xffffffffu || z2w[q].y == 0xffffffffu) ? 1u << q : 0u;
			if (dl < 8 && (z2m.x == 0xffffffffu || z2m.y == 0xffffffffu)) bad |= 0x100u;
			if (!bad) break;
			#pragma unroll
			for (int q = 0; q < CL; ++q) if (bad & (1u << q)) z2w[q] = z2_ld8(z2q + q * C::NCP);
			if (bad & 0x100u) z2m = z2_ld8(z2mp);
		}
		;
		;
		#pragma unroll
		for (int q = 0; q < CL; ++q) {
			gpv[q] = z2w[q];
			gml[q] = make_float2(__uint_as_float(__shfl_sync(0xffffffffu, z2m.x, (lane & 16) | q)), __uint_as_float(__shfl_sync(0xffffffffu, z2m.y, (lane & 16) | q)));
		}
		;
		;
		{
			#pragma unroll
			for (int q = 0; q < CL; ++q) z2_st8((void*)(z2q + q * C::NCP), 0xffffffffu, 0xffffffffu);
			if (dl < 8) z2_st8((void*)z2mp, 0xffffffffu, 0xffffffffu);
		}
	}
	{
		float mq[CL], wv[CL];
		#pragma unroll
		for (int q = 0; q < CL; ++q) { const float2 v = (gml[q]); mq[q] = v.x; wv[q] = v.y; }
		float M = Mn;
		#pragma unroll
		for (int q = 0; q < CL; ++q) M = fmaxf(M, mq[q]);
		const float wn = ex2(Mn - M);
		float Ls = Ln * wn;
		#pragma unroll
		for (int q = 0; q < CL; ++q) { wv[q] = ex2(mq[q] - M) * wv[q]; Ls += wv[q]; }
		const float rinv = __frcp_rn(Ls);
		uint32_t acc0 = 0u, acc1 = 0u;
		#pragma unroll
		for (int q = 0; q < CL; ++q) {
			const uint32_t wh = vs3_h2bc(wv[q] * rinv);
			{
				acc0 = vs3_hfma2(gpv[q].x, wh, acc0); acc1 = vs3_hfma2(gpv[q].y, wh, acc1);
			}
		}
		const float cn = wn * rinv;
		float a[DPL];
		{ const float2 A0 = __half22float2(*(const __half2*)&acc0); a[0] = (A0.x + nv[0] * cn) * vscale; a[1] = (A0.y + nv[1] * cn) * vscale; }
		{ const float2 A1 = __half22float2(*(const __half2*)&acc1); a[2] = (A1.x + nv[2] * cn) * vscale; a[3] = (A1.y + nv[3] * cn) * vscale; }
		float ss = 0.f;
		#pragma unroll
		for (int d = 0; d < DPL; ++d) ss += a[d] * a[d];
		#pragma unroll
		for (int o2 = LPR / 2; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
		const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
		__nv_bfloat16* op_ = p.out + (size_t)(b * L + myj) * HQ * 64 + (myh * 8 + myq + er) * 64 + d0;
		const __nv_bfloat162 ob0 = __floats2bfloat162_rn(a[0] * rs * sg[0], a[1] * rs * sg[1]);
		{
			const __nv_bfloat162 ob1 = __floats2bfloat162_rn(a[2] * rs * sg[2], a[3] * rs * sg[3]);
			*(uint2*)op_ = make_uint2(*(const uint32_t*)&ob0, *(const uint32_t*)&ob1);
		}
	}
	{
	}
}
static void h3_attrs() {
	static bool init = false;
	if (init) return;
	cudaFuncSetAttribute(h3p_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, T2_NC ? H3PCfgT<8>::SMEM_T2 : H3PCfgT<8>::SMEM);
	init = true;
}
static cudaLaunchConfig_t h3_cfg(int B, int al, cudaLaunchAttribute* attr) {
	cudaLaunchConfig_t cfg = {};
	cfg.gridDim = dim3(B * (16), 1); cfg.blockDim = dim3(128);
	cfg.dynamicSmemBytes = (H3PCfgT<8>::SMEM_T2);
	attr[0].id = cudaLaunchAttributeClusterDimension; attr[0].val.clusterDim.x = 8; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
	cfg.attrs = attr; cfg.numAttrs = 0;
	return cfg;
}
void attn_h3(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
						 torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor invf, torch::Tensor out,
						 int64_t B, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t al,
						 double qk_factor, double sm_scale, torch::Tensor dbg, torch::Tensor ws, torch::Tensor cnt) {
	Params p;
	memset(&p, 0, sizeof(p));
	p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
	if (ws.numel()) { p.ws = ws.data_ptr<float>(); p.cnt = cnt.data_ptr<int>(); }
	TORCH_CHECK(!(T2_NC && al == 3) || (ws.numel() * 4 >= B * 2 * 8 * H3PCfgT<8>::NCP && cnt.numel() >= B * 2 * T2_CS), "t2: NC workspace");
	p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.cache_loc = cache_loc.data_ptr<int64_t>();
	p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr();
	p.k_scale = ks.data_ptr<float>(); p.v_scale = vs.data_ptr<float>();
	p.page_table = pt.data_ptr<int>(); p.seq_lens = sl.data_ptr<int>();
	p.inv_freq = invf.data_ptr<float>();
	p.out = (__nv_bfloat16*)out.data_ptr();
	p.B = B; p.HQ = HQ; p.HKV = HKV; p.page = page; p.window = window; p.pts = pt.size(1);
	p.qk_factor = qk_factor; p.sm_scale = sm_scale; p.L_ = 8;
	TORCH_CHECK(page == 1 && HKV == 2 && HQ == 16 && window >= 2 && window <= 2048 && invf.numel() >= 32, "h3: unsupported config");
	TORCH_CHECK(al == 3, "h3: instance not compiled");
	h3_attrs();
	cudaLaunchAttribute attr[1];
	cudaLaunchConfig_t cfg = h3_cfg((int)B, (int)al, attr);
	cfg.stream = at::cuda::getCurrentCUDAStream();
	if (al == 3) cudaLaunchKernelEx(&cfg, h3p_kernel<8>, p);
}
"""
KA3_CPP = """
void attn_h3(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
             torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor invf, torch::Tensor out,
             int64_t B, int64_t HQ, int64_t HKV, int64_t page, int64_t window, int64_t al,
             double qk_factor, double sm_scale, torch::Tensor dbg, torch::Tensor ws, torch::Tensor cnt);
"""
_KA3 = {}


def _ka3_mod():
	th = _KA3.get("thread")
	if th is not None and th is not threading.current_thread():
		th.join()
	m = _KA3.get("mod")
	if m is None:
		import hashlib
		import time
		from torch.utils.cpp_extension import load_inline
		t0 = time.time()
		name = "ka3_h3_" + hashlib.md5((KA3_CPP + KA3_CUDA).encode()).hexdigest()[:12] + "_" + KA3_TAG
		m = _KA3["mod"] = load_inline(name, cpp_sources=KA3_CPP, cuda_sources=KA3_CUDA, functions=["attn_h3"],
									  extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-lineinfo'], verbose=False)
		print(f"[kA3] h3p module ready in {time.time() - t0:.0f}s", flush=True)
	return m


def _ka3_ok(cfg):
	w = cfg["window"]
	return (bool(w) and cfg["q_len"] == 8 and KA3_MINB <= cfg["batch"] <= KA3_MAXB and 2 <= w <= 2048
			and cfg["page_size"] == 1 and cfg["num_kv_heads"] == 2 and cfg["num_q_heads"] == 16
			and cfg["head_dim"] == 64 and bool(cfg["rope_theta"]) and "mod" in _KA3 and not _KA3.get("off")
			and torch.cuda.get_device_capability()[0] == 9)


def _ka3_ws(dev):
	w = _KA3.get(("ws", str(dev)))
	if w is None:
		n1 = KA3_MAXB * 2 * 8 * 8704 // 4
		w = _KA3[("ws", str(dev))] = (torch.full((n1,), -1, dtype=torch.int32, device=dev).view(torch.float32),
									  torch.zeros(max(32, KA3_MAXB) * 64, dtype=torch.int32, device=dev),
									  torch.empty(0, dtype=torch.float32, device=dev))
	return w


def _ka3_attention(data, qkv):
	cfg = data["config"]
	B, hq = cfg["batch"], cfg["num_q_heads"]
	dev = qkv.device
	ws, cnt, e = _ka3_ws(dev)
	out = torch.empty((B, 8, hq * 64), dtype=torch.bfloat16, device=dev)
	_ka3_mod().attn_h3(qkv, data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
					   data["page_table"], data["seq_lens"], _inv_freq(cfg["rope_theta"], dev), out, B, hq,
					   cfg["num_kv_heads"], cfg["page_size"], cfg["window"], 3, cfg["qk_scale_factor"], cfg["sm_scale"],
					   e, ws, cnt)
	return out


def _ka3_selftest(st):
	dev = torch.device("cuda")
	g = torch.Generator(device=dev).manual_seed(4243)
	nq = st["qkv"].shape[0]
	for B in (KA3_MINB, KA3_MAXB):
		L, ctx, P = 8, 2500, 1
		cfg = dict(batch=B, q_len=L, num_q_heads=NUM_Q_HEADS, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM, page_size=P,
				   window=2048, rope_theta=ROPE_THETA, qk_scale_factor=5.4730064863875, sm_scale=0.125)
		seq = torch.full((B,), ctx, dtype=torch.int32, device=dev)
		per = (ctx + L + P - 1) // P
		pt = torch.arange(B * per, dtype=torch.int32, device=dev).view(B, per)
		pos = (seq[:, None].long() + torch.arange(L, device=dev)).view(B, L)
		loc = (torch.gather(pt.long(), 1, pos // P) * P + pos % P).reshape(-1)
		kc = (torch.randn((B * per, P, 2, 64), generator=g, device=dev) * 2).to(torch.float8_e4m3fn)
		vc = (torch.randn((B * per, P, 2, 64), generator=g, device=dev) * 2).to(torch.float8_e4m3fn)
		qkv = (torch.randn(B * L, nq, generator=g, device=dev) * 0.5).to(torch.bfloat16)
		one = torch.ones((), dtype=torch.float32, device=dev)
		outs = []
		for on in (False, True):
			_KA3["off"] = not on
			d = {"config": cfg, "seq_lens": seq, "cache_loc": loc, "k_cache": kc.clone(), "v_cache": vc.clone(),
				 "page_table": pt, "k_scale": one, "v_scale": one}
			outs.append(_decode_attention7(d, st, qkv).float())
		_KA3["off"] = False
		torch.cuda.synchronize()
		rel = float((outs[1] - outs[0]).norm() / outs[0].norm().clamp_min(1e-6))
		if not rel < 0.05:
			raise RuntimeError(f"h3p vs kee rel L2 {rel:.3e} at B = {B}")
		print(f"[kA3] self-test B = {B}: h3p vs kee rel L2 {rel:.2e}", flush=True)


KA3J_ROOTS = ('attn_j4b',)
KA3J_CUDA = r"""
// m69's h3 build flags this source reads
#define BD1_JD 6
#define BD1_JP 1
#define BS1_BK 2
#define BS1_G 1
#define BS1_LY 0
#define BS1_M16 0
#define BS1_ML 2
#define BS1_PAD 0
#define BS1_W16 0
#define D2_DP 0
#define D2_PF 3
#define D2_RP 0
#define J4_CMB 1
#define J4_MAXT 10
#define J4_NWG 4
#define J4_SPL 64
#define L4_HAND 1
#define P8_ABL_NOCVT 0
#define P8_C 0
#define P8_TH 8
#define SK8B_NEWX 64
#define U9_C 6
#define U9_TH 2
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
struct Params {
	const __nv_bfloat16* qkv; const int64_t* cache_loc;
	uint8_t* kc; uint8_t* vc; const float* k_scale; const float* v_scale;
	const int* page_table; const int* seq_lens; const float* inv_freq;
	__nv_bfloat16* out; float* ws; float* ws2; int* cnt;
	int B, HQ, HKV, page, window, pts, minch, L_, flat, minch2, amode, spn; float qk_factor, sm_scale;
	long long* dbg;
	int* tab; int cont;
	float* wsf;
};
#define DEV __device__ __forceinline__
DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV uint32_t pack4(float a, float b, float c, float d) {
	unsigned short lo, hi;
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(b), "f"(a));
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(d), "f"(c));
	return (uint32_t)lo | ((uint32_t)hi << 16);
}
DEV void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
							 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEV void stsm4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
	asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
DEV uint32_t h2pack(float a, float b) { __half2 h = __floats2half2_rn(a, b); return *(uint32_t*)&h; }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEV void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
DEV void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
DEV bool mb_tryp(uint32_t bar, uint32_t par) {
	uint32_t ok;
	asm volatile("{\n.reg .pred P;\nmbarrier.try_wait.parity.shared.b64 P, [%1], %2;\nselp.u32 %0, 1, 0, P;\n}\n" : "=r"(ok) : "r"(bar), "r"(par) : "memory");
	return ok != 0;
}
DEV void mb_waitp_u(uint32_t bar, uint32_t par) { while (!__all_sync(0xffffffffu, mb_tryp(bar, par))) { } }
DEV uint32_t ex2h2(uint32_t x) { uint32_t r; asm("ex2.approx.f16x2 %0, %1;\n" : "=r"(r) : "r"(x)); return r; }
DEV uint32_t hmax2u(uint32_t a, uint32_t b) { uint32_t r; asm("max.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
DEV void mb_init(uint32_t bar, int cnt) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }
DEV void cp_mb_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(bar) : "memory"); }
DEV void mb_waitp(uint32_t bar, uint32_t par) {
	asm volatile("{\n.reg .pred P;\nWAITP%=:\nmbarrier.try_wait.parity.shared.b64 P, [%0], %1;\n@!P bra WAITP%=;\n}\n" :: "r"(bar), "r"(par) : "memory");
}
DEV int swz(int row, int chunk) { return row * 128 + ((chunk ^ (row & 7)) << 4); }
constexpr int TILE = 64;
static_assert(U9_C + U9_TH <= 8, "u9: e4m3 code headroom (P <= 2^8.75)");
#define DMK(lo) dmk(lo)
DEV void wg_m64n64k32_e4m3_hss(uint32_t (&d)[8][2], uint64_t adesc, uint64_t desc, int accum) {
	asm volatile(
		"{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
		"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
		"%16, %17, p, 1, 1;\n}\n"
		: "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1]), "+r"(d[3][0]), "+r"(d[3][1]),
			"+r"(d[4][0]), "+r"(d[4][1]), "+r"(d[5][0]), "+r"(d[5][1]), "+r"(d[6][0]), "+r"(d[6][1]), "+r"(d[7][0]), "+r"(d[7][1])
		: "l"(adesc), "l"(desc), "r"(accum));
}
DEV void wg_m64n64k32_e4m3_hss0(uint32_t (&d)[8][2], uint64_t adesc, uint64_t desc) {
	asm volatile(
		"wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 "
		"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
		"%16, %17, 0, 1, 1;\n"
		: "=r"(d[0][0]), "=r"(d[0][1]), "=r"(d[1][0]), "=r"(d[1][1]), "=r"(d[2][0]), "=r"(d[2][1]), "=r"(d[3][0]), "=r"(d[3][1]),
			"=r"(d[4][0]), "=r"(d[4][1]), "=r"(d[5][0]), "=r"(d[5][1]), "=r"(d[6][0]), "=r"(d[6][1]), "=r"(d[7][0]), "=r"(d[7][1])
		: "l"(adesc), "l"(desc));
}
#define P8_VTH 9216
DEV uint32_t pk8(uint32_t w0, uint32_t w1) {
	if (P8_ABL_NOCVT) return __byte_perm(w0, w1, 0x7531);
	uint32_t r;
	asm("{\n.reg .b16 l, h;\ncvt.rn.satfinite.e4m3x2.f16x2 l, %1;\ncvt.rn.satfinite.e4m3x2.f16x2 h, %2;\nmov.b32 %0, {l, h};\n}\n"
			: "=r"(r) : "r"(w0), "r"(w1));
	return r;
}
DEV void wg_m64n72k32_e4m3_rs(float (&d)[9][4], const uint32_t (&a)[4], uint64_t desc) {
	asm volatile(
		"{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
		"wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
		"{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, "
		"{%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
		: "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
			"+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
			"+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
			"+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
			"+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3])
		: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(1));
}
DEV void fk_nbar(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
DEV void fk_narrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
DEV uint32_t hfma2u(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEV uint64_t dmk(uint32_t lo) { return ((uint64_t)0x40000040u << 32) | lo; }
DEV uint32_t h2bc(float x) { __half2 h = __float2half2_rn(x); return *(uint32_t*)&h; }
DEV void fk_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory"); }
DEV void cp16z(uint32_t dst, const void* src, uint32_t sz) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}
static_assert(BS1_ML == 0 || BS1_ML == 2, "bs1 ML");
static_assert(BS1_G == 1 || BS1_G == 2, "bs1 G");
static_assert(BS1_BK == 1 || (BS1_BK == 2 && BS1_ML == 2), "bs1 BK 2: plain stores in the ML 2 layout");
static_assert(BS1_BK == 2 || (!BS1_LY && !BS1_W16 && !BS1_M16), "bs1: LY / W16 / M16 are BK 2 options");
#define BS1_ROWT(s_, b_) ((uint8_t*)p.ws + (BS1_LY ? ((size_t)(b_) * NCL + (s_)) * 2048 : (size_t)(s_) * BS1_BLOB + (b_) * BS1_WB))
#define BS1_MLT(s_, b_) ((uint8_t*)p.ws + (BS1_LY ? (size_t)8 * NCL * 2048 + ((size_t)(b_) * NCL + (s_)) * 128 : (size_t)(s_) * BS1_BLOB + (b_) * BS1_WB + 2048))
#define BS1_MLO(i_) (BS1_M16 ? ((i_) & 7) * 16 + ((i_) >> 3) * 8 : (i_) * 8)
#define BS1_WB (BS1_ML == 2 ? 2176 : 2048)
#define BS1_BLOB (8 * BS1_WB)
static_assert(!BS1_PAD || !BS1_BK, "bs1 PAD: the m64 layout only");
#define BS1_NS (NCL + BS1_PAD)
#define J4_NT (J4_NWG * 128 + 128)
#define J4_NPUB ((J4_NWG == 4 && !J4_CMB) ? 2 : 1)
#define J4_NPAR (J4_NWG / 2)
struct J4Cfg {
	static constexpr int TB = 64 * 128;
	static constexpr int RING = 0;
	static constexpr int NEW = RING + J4_MAXT * 2 * TB;
	static constexpr int NEWV = 1024;
	static constexpr int VT = NEW + 2048;
	static constexpr int Q = VT + 4 * P8_VTH;
	static constexpr int BAR = Q + 8192;
	static constexpr int HND = (BAR + (J4_MAXT + 8) * 8 + 127) & ~127;
	static constexpr int SMEM = HND + 2 * 5 * 128 * 16;
};
static_assert(J4Cfg::VT % 1024 == 0, "VT must be 1024-aligned");
static_assert(J4Cfg::SMEM <= 232448, "j4 smem");
DEV void j4_rel(uint32_t bar) {
	asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" :: "r"(bar) : "memory");
}
DEV void d2_st8(void* a, uint32_t x, uint32_t y) { asm volatile("st.relaxed.gpu.global.v2.b32 [%0], {%1, %2};\n" :: "l"(a), "r"(x), "r"(y) : "memory"); }
DEV void d2_st16(void* a, uint32_t x) { asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1, %1, %1, %1};\n" :: "l"(a), "r"(x) : "memory"); }
DEV uint2 d2_ld8(const void* a) { uint2 v; asm volatile("ld.relaxed.gpu.global.v2.b32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(a) : "memory"); return v; }
DEV uint4 d2_ld16(const void* a) { uint4 v; asm volatile("ld.relaxed.gpu.global.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a) : "memory"); return v; }
static_assert(BD1_JD >= 2 && BD1_JD <= 8, "bd1 JD: in-flight bound in tiles");
__global__ void __launch_bounds__(J4_NT, 1) j4_kernel(Params p) {
	using C = J4Cfg;
	constexpr int L = 8, MAXT = J4_MAXT;
	extern __shared__ __align__(1024) uint8_t smem[];
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const int ci = blockIdx.x, NCL = gridDim.x;
	const int HQ = p.HQ, HKV = p.HKV, rowB = HKV * 64, qkvW = (2 * HQ + 2 * HKV) * 64;
	const uint32_t bar0 = smem_u32(smem + C::BAR);
	const int capc = p.pts, capv = capc + SK8B_NEWX;
	const int T = (capv + J4_SPL - 1) / J4_SPL;
	const int lo = min(capc, ((T * ci) / NCL) * J4_SPL), hic = min(capc, ((T * (ci + 1)) / NCL) * J4_SPL), ntc = hic - lo;
	const bool is_last = ci == NCL - 1;
	asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
	constexpr int NE = (MAXT + 1) / 2;
	int e[NE];
	uint4 xra[5];
	int64_t crow = 0;
	const int pw = warp - 4 * J4_NWG;
	if (pw >= 0) {
		#pragma unroll
		for (int u = 0; u < NE; ++u) {
			const int kk = (2 * u + (lane >> 4)) * TILE + 16 * pw + (lane & 15);
			e[u] = kk < ntc ? __ldg(p.page_table + lo + kk) : 0;
		}
	} else if (tid < 256) {
		const int nrows = 128 + (is_last ? 32 : 0);
		#pragma unroll
		for (int kx = 0; kx < 5; ++kx) {
			const int r = (tid + kx * 256) >> 3, c8 = tid & 7;
			xra[kx] = make_uint4(0, 0, 0, 0);
			if (r < nrows) {
				int j, col;
				if (r < 128) { j = r >> 4; col = (r & 15) * 64; }
				else { int rr = r - 128; j = rr >> 2; col = (((rr >> 1) & 1) ? HQ + HKV : HQ) * 64 + (rr & 1) * 64; }
				xra[kx] = __ldg((const uint4*)(p.qkv + (size_t)j * qkvW + col + 8 * c8));
			}
		}
		if (is_last) crow = __ldg(p.cache_loc + (tid >> 5));
		if (warp == 0 && ci < 128) {
			const uint8_t* mlr = (const uint8_t*)p.ws + (size_t)128 * BS1_NS * 128 + (size_t)ci * BS1_NS * 8;
			const uint8_t* la = (const uint8_t*)((uintptr_t)mlr & ~(uintptr_t)127) + lane * 128;
			if ((D2_PF & 1) && !(BS1_BK && BS1_ML == 2) && lane < 12 && la < mlr + NCL * 8) asm volatile("prefetch.global.L2 [%0];\n" :: "l"(la) : "memory");
			if ((D2_PF & 2) && lane == 31)
				asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p.qkv + (size_t)((ci & 63) >> 3) * qkvW + (HQ + 2 * HKV) * 64 + ((ci >> 6) * 8 + (ci & 7)) * 64) : "memory");
		}
	}
	const int seq = __ldg(p.seq_lens);
	if (tid == 0) {
		for (int i = 0; i < MAXT; ++i) mb_init(bar0 + 8 * i, 128);
		for (int i = 0; i < 4; ++i) { mb_init(bar0 + 8 * (MAXT + i), 128); mb_init(bar0 + 8 * (MAXT + 4 + i), 8); }
		asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
	}
	__syncthreads();
	const int hi = min(hic, seq), ntok = max(0, hi - lo), ntl = (ntok + TILE - 1) / TILE;
	const int TT = ntl + (is_last ? 1 : 0);
	if (pw < 0) {
	const int cw = __shfl_sync(0xffffffffu, warp, 0);
	const int h = (cw >> 2) & 1, par = cw >> 3, mt = cw & 3, g = lane >> 2, t4 = lane & 3;
	const float kscale = *p.k_scale, vscale = *p.v_scale;
	const float sl2 = p.sm_scale * p.qk_factor * kscale * 1.4426950408889634f;
	uint8_t* qs = smem + C::Q;
	uint8_t* nt_s = smem + C::NEW;
	if (tid < 256) {
		const int nrows = 128 + (is_last ? 32 : 0);
		#pragma unroll
		for (int kx = 0; kx < 5; ++kx) {
			const int r = (tid + kx * 256) >> 3, c8 = tid & 7;
			const uint4 xr = xra[kx];
			float x[8];
			const __nv_bfloat162* xb = (const __nv_bfloat162*)&xr;
			#pragma unroll
			for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
			float ss = 0.f;
			#pragma unroll
			for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
			ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
			if (r < nrows) {
				int j, kind, hl;
				if (r < 128) { j = r >> 4; kind = 0; hl = r & 15; } else { int rr = r - 128; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hl = rr & 1; }
				if (kind < 2) {
					const float rsq = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
					#pragma unroll
					for (int q = 0; q < 8; ++q) x[q] *= rsq;
				}
				if (kind == 0) {
					const int qm = j * 8 + (hl & 7);
					*(uint2*)(qs + (hl >> 3) * 4096 + qm * 64 + ((((c8 >> 1) ^ ((qm >> 1) & 3))) << 4) + (c8 & 1) * 8) =
						make_uint2(pack4(x[0], x[1], x[2], x[3]), pack4(x[4], x[5], x[6], x[7]));
				} else {
					const float sc = 1.f / (kind == 1 ? kscale : vscale);
					const uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
					uint8_t* dst = nt_s + (kind == 2 ? C::NEWV : 0);
					const int byte = hl * 64 + 8 * c8;
					*(uint2*)(dst + swz(j, byte >> 4) + (byte & 15)) = v;
					*(uint2*)((kind == 1 ? p.kc : p.vc) + (size_t)crow * rowB + hl * 64 + 8 * c8) = v;
				}
			}
		}
	}
	asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
	fk_nbar(2, 128 * J4_NWG);
	if (is_last && tid < 256) fk_narrive(1, 384);
	const int jr0 = (mt * 16 + g) >> 3, jr1 = (mt * 16 + g + 8) >> 3;
	const uint32_t sl2h = h2bc(sl2);
	const uint32_t dlo_k = ((smem_u32(smem + C::RING) + h * 64) & 0x3FFFF) >> 4 | 0x10000u;
	const uint32_t dlo_n = ((smem_u32(smem + C::NEW) + h * 64) & 0x3FFFF) >> 4 | 0x10000u;
	const uint32_t dlo_v = ((smem_u32(smem + C::VT) + h * P8_VTH) & 0x3FFFF) >> 4 | 0x10000u;
	const uint32_t dqa = (smem_u32(qs + h * 4096) & 0x3FFFF) >> 4 | 0x10000u;
#define J4_QDESC(off) (((uint64_t)0x80000020u << 32) | (dqa + (off)))
	float o[9][4];
	#pragma unroll
	for (int i = 0; i < 9; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
	float m0 = -1e30f, m1 = -1e30f;
	uint32_t nm0 = 0x7b537b53u, nm1 = 0x7b537b53u, nc0 = nm0, nc1 = nm1;
	auto mask_t = [&](uint32_t (&sh)[8][2], int ntk, bool newtile) {
		#pragma unroll
		for (int nn = 0; nn < 8; ++nn) {
			#pragma unroll
			for (int ee = 0; ee < 2; ++ee) {
				const int r = nn * 8 + 2 * t4;
				const int jr = ee ? jr1 : jr0;
				const bool ok0 = newtile ? (r < L && r <= jr) : (r < ntk);
				const bool ok1 = newtile ? (r + 1 < L && r + 1 <= jr) : (r + 1 < ntk);
				sh[nn][ee] = (ok0 ? (sh[nn][ee] & 0xffffu) : 0xfc00u) | (ok1 ? (sh[nn][ee] & 0xffff0000u) : 0xfc000000u);
			}
		}
	};
	auto sissue = [&](uint32_t (&sx)[8][2], int t) {
		uint32_t dk = dlo_n;
		if (t < ntl) { mb_waitp_u(bar0 + 8 * t, 0); dk = dlo_k + (uint32_t)((t * 2 * C::TB) >> 4); }
		wg_fence();
		wg_m64n64k32_e4m3_hss0(sx, J4_QDESC(0), DMK(dk));
		wg_m64n64k32_e4m3_hss(sx, J4_QDESC(2), DMK(dk + 2), 1);
		wg_commit();
	};
	uint32_t q8[2][4];
	float c0 = 1.f, c1 = 1.f;
	auto soft = [&](uint32_t (&sc)[8][2], int t) -> bool {
		const bool nt = t == ntl;
		const int ntk = nt ? 8 : min(TILE, ntok - t * TILE);
		if (ntk < TILE) mask_t(sc, ntk, nt);
		uint32_t x0 = sc[0][0], x1 = sc[0][1];
		#pragma unroll
		for (int nn = 1; nn < 8; ++nn) { x0 = hmax2u(x0, sc[nn][0]); x1 = hmax2u(x1, sc[nn][1]); }
		const uint32_t ym = hmax2u(hfma2u(x0, sl2h, nm0), hfma2u(x1, sl2h, nm1));
		const float hmf = fmaxf(__low2float(*(const __half2*)&ym), __high2float(*(const __half2*)&ym));
		const bool rsc = __any_sync(0xffffffff, !(hmf <= (float)P8_TH));
		if (rsc) {
			float mx0 = fmaxf(__low2float(*(const __half2*)&x0), __high2float(*(const __half2*)&x0));
			float mx1 = fmaxf(__low2float(*(const __half2*)&x1), __high2float(*(const __half2*)&x1));
			mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
			mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
			mx0 *= sl2; mx1 *= sl2;
			const float mn0 = __half2float(__float2half_rn(fmaxf(m0, mx0))), mn1 = __half2float(__float2half_rn(fmaxf(m1, mx1)));
			c0 = ex2(m0 - mn0); c1 = ex2(m1 - mn1);
			m0 = mn0; m1 = mn1;
			nm0 = h2bc(-mn0); nm1 = h2bc(-mn1);
			nc0 = h2bc((float)P8_C - mn0); nc1 = h2bc((float)P8_C - mn1);
		}
		#pragma unroll
		for (int nn = 0; nn < 8; ++nn) { sc[nn][0] = ex2h2(hfma2u(sc[nn][0], sl2h, nc0)); sc[nn][1] = ex2h2(hfma2u(sc[nn][1], sl2h, nc1)); }
		return rsc;
	};
	auto pack = [&](const uint32_t (&sc)[8][2]) {
		#pragma unroll
		for (int kk = 0; kk < 2; ++kk) {
			q8[kk][0] = pk8(sc[4 * kk][0], sc[4 * kk + 1][0]); q8[kk][1] = pk8(sc[4 * kk][1], sc[4 * kk + 1][1]);
			q8[kk][2] = pk8(sc[4 * kk + 2][0], sc[4 * kk + 3][0]); q8[kk][3] = pk8(sc[4 * kk + 2][1], sc[4 * kk + 3][1]);
		}
	};
	auto pvissue = [&](int t) {
		mb_waitp_u(bar0 + 8 * (MAXT + (t & 3)), (t >> 2) & 1);
		const uint32_t dv = dlo_v + (uint32_t)(((t >> 1) & 1) * (2 * P8_VTH / 16)) + (uint32_t)(4 * (t & 1));
		wg_fence();
		wg_m64n72k32_e4m3_rs(o, q8[0], DMK(dv));
		wg_m64n72k32_e4m3_rs(o, q8[1], DMK(dv + 2));
		wg_commit();
	};
	if (par < TT) {
		uint32_t sx[8][2];
		sissue(sx, par);
		wg_wait0();
		soft(sx, par);
		pack(sx);
		int t = par + J4_NPAR;
		for (; t < TT; t += J4_NPAR) {
			sissue(sx, t);
			pvissue(t - J4_NPAR);
			wg_wait1();
			const bool rsc = soft(sx, t);
			wg_wait0();
			__syncwarp(); j4_rel(bar0 + 8 * (MAXT + 4 + ((t - J4_NPAR) & 3)));
			if (rsc) {
				#pragma unroll
				for (int i = 0; i < 9; ++i) { o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1; }
			}
			pack(sx);
		}
		pvissue(t - J4_NPAR);
		wg_wait0();
	}
	static_assert(J4_NWG == 4 && J4_CMB, "L4_HAND needs J4_NWG 4, J4_CMB 1");
	{
		const int plate = TT > 0 ? ((TT - 1) & 1) : 0;
		uint4* hb = (uint4*)(smem + C::HND + h * 10240) + (tid & 127);
		if (par != plate) {
			const float l0 = o[8][0], l1 = o[8][2];
			float i0, i1;
			asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(i0) : "f"(l0)); asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(i1) : "f"(l1));
			if (!(l0 > 0.f)) i0 = 0.f;
			if (!(l1 > 0.f)) i1 = 0.f;
			uint32_t w[16];
			#pragma unroll
			for (int i = 0; i < 8; ++i) { w[2 * i] = h2pack(o[i][0] * i0, o[i][1] * i0); w[2 * i + 1] = h2pack(o[i][2] * i1, o[i][3] * i1); }
			#pragma unroll
			for (int k = 0; k < 4; ++k) hb[128 * k] = make_uint4(w[4 * k], w[4 * k + 1], w[4 * k + 2], w[4 * k + 3]);
			hb[512] = make_uint4(__float_as_uint(m0), __float_as_uint(m1), __float_as_uint(l0), __float_as_uint(l1));
			fk_narrive(4 + h, 256);
			return;
		}
		fk_nbar(4 + h, 256);
		uint32_t w[16];
		#pragma unroll
		for (int k = 0; k < 4; ++k) { const uint4 a = hb[128 * k]; w[4 * k] = a.x; w[4 * k + 1] = a.y; w[4 * k + 2] = a.z; w[4 * k + 3] = a.w; }
		const uint4 a4 = hb[512];
		const float mb0 = __uint_as_float(a4.x), mb1 = __uint_as_float(a4.y);
		const float M0 = fmaxf(m0, mb0), M1 = fmaxf(m1, mb1);
		const float ca0 = ex2(m0 - M0), ca1 = ex2(m1 - M1);
		const float cb0 = ex2(mb0 - M0) * __uint_as_float(a4.z), cb1 = ex2(mb1 - M1) * __uint_as_float(a4.w);
		#pragma unroll
		for (int i = 0; i < 8; ++i) {
			const float2 f0 = __half22float2(*(const __half2*)&w[2 * i]), f1 = __half22float2(*(const __half2*)&w[2 * i + 1]);
			o[i][0] = o[i][0] * ca0 + f0.x * cb0; o[i][1] = o[i][1] * ca0 + f0.y * cb0;
			o[i][2] = o[i][2] * ca1 + f1.x * cb1; o[i][3] = o[i][3] * ca1 + f1.y * cb1;
		}
		o[8][0] = o[8][0] * ca0 + cb0; o[8][2] = o[8][2] * ca1 + cb1;
		m0 = M0; m1 = M1;
	}
	bool bs1_isso = false;
	{
		const float l0 = o[8][0], l1 = o[8][2];
		float i0, i1;
		asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(i0) : "f"(l0)); asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(i1) : "f"(l1));
		if (!(l0 > 0.f)) i0 = 0.f;
		if (!(l1 > 0.f)) i1 = 0.f;
		const int r0 = h * 64 + mt * 16 + g, r1 = r0 + 8;
#define BS1_DONE() asm volatile("fence.acq_rel.gpu;\n" ::: "memory")
		static_assert(J4_NPUB == 1 && L4_HAND, "d2: one partial per CTA; the merge uses the L4 handoff slots");
		{
			uint8_t* const gb = BS1_ROWT(ci, h * 4 + mt);
			#pragma unroll
			for (int D = 0; D < 4; ++D) {
				*(uint2*)(gb + g * 128 + 32 * D + 8 * t4) = make_uint2(h2pack(o[2 * D][0] * i0, o[2 * D][1] * i0), h2pack(o[2 * D + 1][0] * i0, o[2 * D + 1][1] * i0));
				*(uint2*)(gb + (g + 8) * 128 + 32 * D + 8 * t4) = make_uint2(h2pack(o[2 * D][2] * i1, o[2 * D][3] * i1), h2pack(o[2 * D + 1][2] * i1, o[2 * D + 1][3] * i1));
			}
			if (t4 == 0) {
				uint8_t* const gm = BS1_MLT(ci, h * 4 + mt);
				d2_st8(gm + g * 8, __float_as_uint(m0), __float_as_uint(l0));
				d2_st8(gm + (g + 8) * 8, __float_as_uint(m1), __float_as_uint(l1));
			}
		}
#undef BS1_DONE
#define BS1_DONE() asm volatile("fence.acq_rel.gpu;\n" ::: "memory")
		{}
	}
	if (ci >= 128) { if (bs1_isso) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); return; }
	{
		constexpr uint32_t SN = 0xffffffffu;
		constexpr int KS = 5;
		const int R = ci, w8 = warp & 7, sub = lane >> 3, d8 = lane & 7;
		const int nqw = (NCL + 7) >> 3, q0 = w8 * nqw, nq = min(nqw, NCL - q0);
		const int j = (R & 63) >> 3, qh = (R >> 6) * 8 + (R & 7);
		uint32_t gvb = 0u;
		if (w8 == 0) gvb = __ldg((const unsigned int*)(p.qkv + (size_t)j * qkvW + (HQ + 2 * HKV) * 64 + qh * 64) + lane);
		const float vsc = __ldg(p.v_scale);
		uint8_t* const mlp = BS1_MLT(q0 + lane, R >> 4) + BS1_MLO(R & 15);
		uint8_t* const dp = BS1_ROWT(q0 + sub, R >> 4) + (R & 15) * 128 + d8 * 16;
#define BS1_KST ((4 * BS1_BLOB))
#define BS1_SWK 0
		uint2 ml = make_uint2(0u, 0u);
		if (lane < nq) ml = d2_ld8(mlp);
		for (int it = 0; it < (1 << 22); ++it) {
			const bool ok = lane >= nq || (ml.x != SN && ml.y != SN);
			if (__all_sync(0xffffffffu, ok)) break;
			if (!ok) ml = d2_ld8(mlp);
		}
		;
		uint4 v[KS];
		#pragma unroll
		for (int k = 0; k < KS; ++k) v[k] = (4 * k + sub < nq) ? d2_ld16(dp + k * BS1_KST) : make_uint4(0u, 0u, 0u, 0u);
		for (int it = 0; it < (1 << 22); ++it) {
			uint32_t bad = 0u;
			#pragma unroll
			for (int k = 0; k < KS; ++k) bad |= (v[k].x == SN || v[k].y == SN || v[k].z == SN || v[k].w == SN) ? 1u << k : 0u;
			const bool mok = !D2_DP || lane >= nq || (ml.x != SN && ml.y != SN);
			if (!__any_sync(0xffffffffu, bad != 0u || !mok)) break;
			if (!mok) ml = d2_ld8(mlp);
			#pragma unroll
			for (int k = 0; k < KS; ++k) if (bad & (1u << k)) v[k] = d2_ld16(dp + k * BS1_KST);
		}
		;
#define D2_REPOISON() do { _Pragma("unroll") for (int k = 0; k < KS; ++k) if (4 * k + sub < nq) d2_st16(dp + k * BS1_KST, SN); if (lane < nq) d2_st8(mlp, SN, SN); } while (0)
		D2_REPOISON();
		const float mq = lane < nq ? __uint_as_float(ml.x) : -1e30f, lq = lane < nq ? __uint_as_float(ml.y) : 0.f;
		float Mw = mq;
		#pragma unroll
		for (int o2 = 16; o2; o2 >>= 1) Mw = fmaxf(Mw, __shfl_xor_sync(0xffffffffu, Mw, o2));
		const float wl = lq > 0.f ? ex2(mq - Mw) * lq : 0.f;
		float Lw = wl;
		#pragma unroll
		for (int o2 = 16; o2; o2 >>= 1) Lw += __shfl_xor_sync(0xffffffffu, Lw, o2);
		float acc[8];
		#pragma unroll
		for (int k = 0; k < 8; ++k) acc[k] = 0.f;
		#pragma unroll
		for (int k = 0; k < KS; ++k) {
			const float wq = __shfl_sync(0xffffffffu, wl, 4 * k + sub);
			const uint32_t vv[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
			#pragma unroll
			for (int u = 0; u < 4; ++u) {
				const float2 f = __half22float2(*(const __half2*)&vv[u]);
				acc[2 * u] = fmaf(wq, f.x, acc[2 * u]); acc[2 * u + 1] = fmaf(wq, f.y, acc[2 * u + 1]);
			}
		}
		#pragma unroll
		for (int k = 0; k < 8; ++k) { acc[k] += __shfl_xor_sync(0xffffffffu, acc[k], 8); acc[k] += __shfl_xor_sync(0xffffffffu, acc[k], 16); }
		float* const red = (float*)(smem + C::Q + (w8 >> 2) * 4096 + (w8 & 3) * 512);
		if (sub == 0) {
			#pragma unroll
			for (int k = 0; k < 8; ++k) red[8 * (d8 ^ BS1_SWK) + ((k & 4) | ((k & 1) << 1) | ((k >> 1) & 1))] = acc[k];
		}
		if (lane == 0) { red[64] = Mw; red[65] = Lw; }
		if (bs1_isso) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
		fk_nbar(6, 256);
		if (D2_RP && w8 != 0) D2_REPOISON();
		if (w8 != 0) return;
#define D2R(w) ((const float*)(smem + C::Q + ((w) >> 2) * 4096 + ((w) & 3) * 512))
		float M = D2R(0)[64];
		#pragma unroll
		for (int w = 1; w < 8; ++w) M = fmaxf(M, D2R(w)[64]);
		float s0 = 0.f, s1 = 0.f, Ls = 0.f;
		#pragma unroll
		for (int w = 0; w < 8; ++w) {
			const float cw = ex2(D2R(w)[64] - M);
			s0 = fmaf(cw, D2R(w)[2 * lane], s0); s1 = fmaf(cw, D2R(w)[2 * lane + 1], s1); Ls = fmaf(cw, D2R(w)[65], Ls);
		}
		float inv;
		asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(Ls));
		inv *= vsc;
		s0 *= inv; s1 *= inv;
		float ss = s0 * s0 + s1 * s1;
		#pragma unroll
		for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o2);
		const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
		const __nv_bfloat162 gv = *(const __nv_bfloat162*)&gvb;
		float g0, g1;
		asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(g0) : "f"(1.f + __expf(-__bfloat162float(gv.x)))); asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(g1) : "f"(1.f + __expf(-__bfloat162float(gv.y))));
		const __nv_bfloat162 ov = __floats2bfloat162_rn(s0 * rs * g0, s1 * rs * g1);
		*(__nv_bfloat162*)(p.out + (size_t)j * HQ * 64 + qh * 64 + 2 * lane) = ov;
		;
	}
	return;
	}
	{
		const int rs = lane >> 3, ch = lane & 7;
		const uint32_t o0 = pw * 2048 + rs * 128 + ((ch ^ rs) << 4), o1 = pw * 2048 + rs * 128 + ((ch ^ (rs + 4)) << 4);
		const uint32_t ring = smem_u32(smem + C::RING);
		const uint8_t* kb = p.kc + ch * 16;
		const uint8_t* vb = p.vc + ch * 16;
		#pragma unroll
		for (int u = 0; u < NE; ++u) {
			const int tl = 2 * u + (lane >> 4), i = lane & 15;
			if (tl >= (BD1_JD) && tl < ntl)
				asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(ring + tl * 2 * C::TB + pw * 2048 + ((i & 3) * 4 + (i >> 2)) * 4), "r"(e[u]) : "memory");
		}
		__syncwarp();
		#pragma unroll
		for (int t = 0; t < (MAXT); ++t) {
			if (t < ntl && (!BD1_JD || t < BD1_JD)) {
				#pragma unroll
				for (int q = 0; q < 4; ++q) {
					const bool ok = t * TILE + 16 * pw + 4 * q + rs < ntok;
					const int rv = __shfl_sync(0xffffffff, e[t >> 1], ((t & 1) << 4) + 4 * q + rs);
					const int r = ok ? rv : 0;
					const uint32_t sz = ok ? 16u : 0u;
					const uint32_t d = ring + t * 2 * C::TB + ((q & 1) ? o1 : o0) + q * 512;
					cp16z(d, kb + (size_t)(uint32_t)r * (uint32_t)rowB, sz);
					cp16z(d + C::TB, vb + (size_t)(uint32_t)r * (uint32_t)rowB, sz);
				}
				cp_mb_arrive(bar0 + 8 * t);
			}
		}
		auto bd1_issue = [&](int t) {
			uint4 ev;
			asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(ev.x), "=r"(ev.y), "=r"(ev.z), "=r"(ev.w) : "r"(ring + t * 2 * C::TB + pw * 2048 + rs * 16) : "memory");
			#pragma unroll
			for (int q = 0; q < 4; ++q) {
				const bool ok = t * TILE + 16 * pw + 4 * q + rs < ntok;
				const int rv = (int)(q == 0 ? ev.x : q == 1 ? ev.y : q == 2 ? ev.z : ev.w);
				const int r = ok ? rv : 0;
				const uint32_t sz = ok ? 16u : 0u;
				const uint32_t d = ring + t * 2 * C::TB + ((q & 1) ? o1 : o0) + q * 512;
				cp16z(d, kb + (size_t)(uint32_t)r * (uint32_t)rowB, sz);
				cp16z(d + C::TB, vb + (size_t)(uint32_t)r * (uint32_t)rowB, sz);
			}
			cp_mb_arrive(bar0 + 8 * t);
		};
		for (int i = tid - 128 * J4_NWG; i < 1024; i += 128) *(uint32_t*)(smem + C::VT + (i >> 8) * P8_VTH + 8192 + (i & 255) * 4) = 0x38383838u;
		const uint32_t loff = (uint32_t)((16 * ((lane >> 3) >> 1) + 8 * ((lane >> 3) & 1) + (lane & 7)) * 128);
		const uint32_t st0 = smem_u32(smem + C::VT) + (uint32_t)((16 * pw + 8 * ((lane >> 3) & 1) + (lane & 7)) * 128 + ((((lane >> 3) >> 1) ^ (lane & 7)) << 4));
		for (int t = 0; t < TT; ++t) {
			const bool nt = t == ntl;
			if (!nt) mb_waitp(bar0 + 8 * t, 0);
			else fk_nbar(1, 384);
			if (!BD1_JP && t + BD1_JD < ntl) { bd1_issue(t + BD1_JD);  }
			if (t >= 4) mb_waitp(bar0 + 8 * (MAXT + 4 + (t & 3)), ((t >> 2) - 1) & 1);
			const uint32_t src = nt ? smem_u32(smem + C::NEW + C::NEWV) : ring + t * 2 * C::TB + C::TB;
			#pragma unroll
			for (int h = 0; h < 2; ++h) {
				const uint32_t a0 = src + loff + (uint32_t)((((h * 4 + pw) ^ (lane & 7))) << 4);
				const uint32_t dst = st0 + (uint32_t)((((t >> 1) & 1) * 2 + h) * P8_VTH);
				#pragma unroll
				for (int q = 0; q < 2; ++q) {
					uint32_t r0, r1, r2, r3;
					ldsm4t(a0 + q * 4096, r0, r1, r2, r3);
					if (nt) { if (q) r0 = 0u; r1 = r2 = r3 = 0u; }
					const uint32_t pp = (uint32_t)(2 * (t & 1) + q);
					stsm4(dst ^ (pp << 5), __byte_perm(r0, r1, 0x6420), __byte_perm(r0, r1, 0x7531), __byte_perm(r2, r3, 0x6420), __byte_perm(r2, r3, 0x7531));
				}
			}
			asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
			fk_arrive(bar0 + 8 * (MAXT + (t & 3)));
			if (BD1_JP && t + BD1_JD < ntl) { bd1_issue(t + BD1_JD);  }
		}
	}
}
void attn_j4b(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
							torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor out, int64_t HQ, int64_t HKV,
							double qk_factor, double sm_scale, torch::Tensor dbg, int64_t ncl, torch::Tensor ws) {
	Params p;
	memset(&p, 0, sizeof(p));
	p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
	p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.cache_loc = cache_loc.data_ptr<int64_t>();
	p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr();
	p.k_scale = ks.data_ptr<float>(); p.v_scale = vs.data_ptr<float>();
	p.page_table = pt.data_ptr<int>(); p.seq_lens = sl.data_ptr<int>();
	p.out = (__nv_bfloat16*)out.data_ptr();
	p.B = 1; p.HQ = HQ; p.HKV = HKV; p.page = 1; p.window = 0; p.pts = pt.size(1);
	p.qk_factor = qk_factor; p.sm_scale = sm_scale; p.L_ = 8; p.flat = ncl; p.minch = 4;
	p.ws = ws.data_ptr<float>();
	static bool init = false;
	if (!init) {
		cudaFuncSetAttribute(j4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, J4Cfg::SMEM);
		init = true;
	}
	cudaStream_t st = at::cuda::getCurrentCUDAStream();
	TORCH_CHECK(ncl >= 128 && ncl <= 160, "d2: one reader CTA per output row, at most 20 sources per reader warp");
	j4_kernel<<<dim3((unsigned)ncl), dim3(J4_NT), J4Cfg::SMEM, st>>>(p);
	{ cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, "j4_kernel launch: ", cudaGetErrorString(e)); }
	return;
}
"""
KA3J_CPP = """
void attn_j4b(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
              torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor out, int64_t HQ, int64_t HKV,
              double qk_factor, double sm_scale, torch::Tensor dbg, int64_t ncl, torch::Tensor ws);
"""


def _ka3j_mod():
	th = _KA3.get("jthread")
	if th is not None and th is not threading.current_thread():
		th.join()
	m = _KA3.get("jmod")
	if m is None:
		import hashlib
		import time
		from torch.utils.cpp_extension import load_inline
		t0 = time.time()
		name = "ka3_j4l3_" + hashlib.md5((KA3J_CPP + KA3J_CUDA).encode()).hexdigest()[:12] + "_" + KA3_TAG
		m = _KA3["jmod"] = load_inline(name, cpp_sources=KA3J_CPP, cuda_sources=KA3J_CUDA, functions=list(KA3J_ROOTS),
									   extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-lineinfo'], verbose=False)
		print(f"[kA3] j4 / l3 module ready in {time.time() - t0:.0f}s", flush=True)
	return m


def _ka3j_tiles(pts, gr, nsm):
	t = (pts + (64 if gr == 64 else 0) + gr - 1) // gr
	return ((t + nsm - 1) // nsm * gr + 63) // 64


def _ka3j_which(data, cfg):
	if (cfg["window"] or cfg["batch"] != 1 or cfg["page_size"] != 1 or cfg["num_kv_heads"] != 2 or cfg["num_q_heads"] != 16
			or cfg["head_dim"] != 64 or "jmod" not in _KA3 or _KA3.get("joff")):
		return None
	nsm = _num_sms7(data["page_table"].device)
	if not 128 <= nsm <= 160:
		return None
	pts = data["page_table"].shape[1]
	if cfg["q_len"] == 8 and "attn_j4b" in KA3J_ROOTS and _ka3j_tiles(pts, 64, nsm) <= 10:
		return "attn_j4b"
	if cfg["q_len"] == 1 and "attn_l3" in KA3J_ROOTS and _ka3j_tiles(pts, 8, nsm) <= 11:
		return "attn_l3"
	return None


def _ka3j_attention(data, qkv, which):
	cfg = data["config"]
	dev = qkv.device
	nsm = _num_sms7(dev)
	key = (which, str(dev))
	w = _KA3.get(key)
	if w is None:
		n = 2 * nsm * 17408 // 4 + 16384 if which == "attn_j4b" else nsm * 2176 // 4 + 16384
		w = _KA3[key] = (torch.full((n,), -1, dtype=torch.int32, device=dev).view(torch.float32),
						 torch.zeros(16, dtype=torch.int32, device=dev), torch.empty(0, dtype=torch.float32, device=dev))
	out = torch.empty((1, cfg["q_len"], cfg["num_q_heads"] * 64), dtype=torch.bfloat16, device=dev)
	args = (qkv, data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"], data["page_table"],
			data["seq_lens"], out, cfg["num_q_heads"], cfg["num_kv_heads"], cfg["qk_scale_factor"], cfg["sm_scale"], w[2],
			nsm, w[0])
	if which == "attn_j4b":
		_ka3j_mod().attn_j4b(*args)
	else:
		_ka3j_mod().attn_l3(*args, 0, w[1])
	return out


def _ka3j_selftest(st):
	dev = torch.device("cuda")
	g = torch.Generator(device=dev).manual_seed(4244)
	nq = st["qkv"].shape[0]
	for L, ctx in ((8, 3000), (8, 40000), (1, 3000), (1, 60000)):
		cfg = dict(batch=1, q_len=L, num_q_heads=NUM_Q_HEADS, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM, page_size=1,
				   window=0, rope_theta=0.0, qk_scale_factor=5.4730064863875, sm_scale=0.125)
		seq = torch.full((1,), ctx, dtype=torch.int32, device=dev)
		per = ctx + L
		pt = torch.arange(per, dtype=torch.int32, device=dev).view(1, per)
		loc = (seq.long() + torch.arange(L, device=dev)).view(-1)
		kc = (torch.randn((per, 1, 2, 64), generator=g, device=dev) * 2).to(torch.float8_e4m3fn)
		vc = (torch.randn((per, 1, 2, 64), generator=g, device=dev) * 2).to(torch.float8_e4m3fn)
		qkv = (torch.randn(L, nq, generator=g, device=dev) * 0.5).to(torch.bfloat16)
		one = torch.ones((), dtype=torch.float32, device=dev)
		outs = []
		for on in (False, True):
			_KA3["joff"] = not on
			d = {"config": cfg, "seq_lens": seq, "cache_loc": loc, "k_cache": kc.clone(), "v_cache": vc.clone(),
				 "page_table": pt, "k_scale": one, "v_scale": one}
			if on and _ka3j_which(d, cfg) is None:
				outs = []
				break
			outs.append(_decode_attention7(d, st, qkv).float())
		_KA3["joff"] = False
		if not outs:
			continue
		torch.cuda.synchronize()
		rel = float((outs[1] - outs[0]).norm() / outs[0].norm().clamp_min(1e-6))
		if not rel < 0.05:
			raise RuntimeError(f"j4 / l3 vs kee rel L2 {rel:.3e} at q_len {L}, ctx {ctx}")
		print(f"[kA3] self-test q_len {L} ctx {ctx}: m69 kernel vs kee rel L2 {rel:.2e}", flush=True)


KA5_MINB = 17
KA5_MAXB = 120
KA5_TQB = 0
KA5_TAG = "S2r"
KA5_CUDA = r"""
// m69's h3 build flags this source reads
#define AF1P_RLX 1
#define BS1_BK 0
#define BS1_LY 0
#define BS1_M16 0
#define BS1_PAD 0
#define BS1_W16 0
#define E2_PF 0
#define E2_SP 0
#define G2_AHEAD 2
#define G2_CKT 4
#define G2_FL 3
#define G2_MAXS 320
#define G2_PROP 0
#define G2_R1 4
#define G2_R8 5
#define I3_G2M_W1 4
#define I3_G2M_W8 4
#define P4_E8 0
#define S1_FL 1
#define S1_QP 1
#define T6_DR 1
#define T6_PM 5
#define X2_EA 1
#define X2_ER 0
#define X2_MB 10
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
struct Params {
	const __nv_bfloat16* qkv; const int64_t* cache_loc;
	uint8_t* kc; uint8_t* vc; const float* k_scale; const float* v_scale;
	const int* page_table; const int* seq_lens; const float* inv_freq;
	__nv_bfloat16* out; float* ws; float* ws2; int* cnt;
	int B, HQ, HKV, page, window, pts, minch, L_, flat, minch2, amode, spn; float qk_factor, sm_scale;
	long long* dbg;
	int* tab; int cont;
	float* wsf;
};
__device__ __forceinline__ long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define PB1X(...) __VA_ARGS__
#define PB1_HALF(B_, G2_, PBB_) ((size_t)(B_) * (size_t)(G2_) * (size_t)G2_MAXS * (size_t)(PBB_))
#define PB1_EP(ws_, h_) ((uint32_t*)((uint8_t*)(ws_) + 2 * (h_)))
#define PB1_U2(ws_, h_) ((uint32_t*)((uint8_t*)(ws_) + 2 * (h_) + 128))
#define X2_LBM , ((X2_CHV) < 32 ? X2_MB : 8)
template <int N> __device__ __forceinline__ uint32_t e2_umax(const uint32_t (&a)[N]) {
	uint32_t t[N];
#pragma unroll
	for (int i = 0; i < N; ++i) t[i] = a[i];
#pragma unroll
	for (int st = 1; st < N; st <<= 1) {
#pragma unroll
		for (int i = 0; i + st < N; i += 2 * st) t[i] = max(t[i], t[i + st]);
	}
	return t[0];
}
__device__ __forceinline__ void t6_st32(void* a, uint32_t v) { asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(a), "r"(v) : "memory"); }
__device__ __forceinline__ void t6_st64(void* a, uint32_t x, uint32_t y) { asm volatile("st.relaxed.gpu.global.v2.b32 [%0], {%1, %2};" :: "l"(a), "r"(x), "r"(y) : "memory"); }
__device__ __forceinline__ uint32_t t6_ld32(const void* a) { uint32_t v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a) : "memory"); return v; }
__device__ __forceinline__ uint2 t6_ld64(const void* a) { uint2 v; asm volatile("ld.relaxed.gpu.global.v2.b32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(a) : "memory"); return v; }
#define T6_STH(a, v) do { const __half2 h_ = (v); t6_st32((a), *(const uint32_t*)&h_); } while (0)
#define T6_STF2(a, v) do { const float2 f_ = (v); t6_st64((a), __float_as_uint(f_.x), __float_as_uint(f_.y)); } while (0)
#define T6_RED(a, v) asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(a), "r"((uint32_t)(v)) : "memory")
#define DEV __device__ __forceinline__
DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
							 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEV uint32_t pack4(float a, float b, float c, float d) {
	unsigned short lo, hi;
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(b), "f"(a));
	asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(d), "f"(c));
	return (uint32_t)lo | ((uint32_t)hi << 16);
}
DEV void mma16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
							 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
							 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV uint32_t e8b13(uint32_t x) { return ((x & 0x7F007F00u) >> 1) | (x & 0x80008000u); }
DEV uint32_t e8b02(uint32_t x) { return e8b13(x << 8); }
DEV uint32_t hmul2s(uint32_t a, uint32_t b) { uint32_t r; asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV uint32_t up_lo1(uint32_t x) { uint32_t r; asm("{\n .reg .b16 l_, h_;\n mov.b32 {l_, h_}, %1;\n cvt.rn.f16x2.e4m3x2 %0, l_;\n}\n" : "=r"(r) : "r"(x)); return r; }
DEV uint32_t up_hi1(uint32_t x) { uint32_t r; asm("{\n .reg .b16 l_, h_;\n mov.b32 {l_, h_}, %1;\n cvt.rn.f16x2.e4m3x2 %0, h_;\n}\n" : "=r"(r) : "r"(x)); return r; }
DEV void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
	asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
							 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
DEV uint32_t h2pack(float a, float b) { __half2 h = __floats2half2_rn(a, b); return *(uint32_t*)&h; }
DEV uint32_t movt(uint32_t x) { uint32_t r; asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(r) : "r"(x)); return r; }
DEV float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x)); return y; }
DEV void mb_init(uint32_t bar, int cnt) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(cnt)); }
DEV void cp_mb_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(bar) : "memory"); }
DEV void mb_waitp(uint32_t bar, uint32_t par) {
	asm volatile("{\n.reg .pred P;\nWAITP%=:\nmbarrier.try_wait.parity.shared.b64 P, [%0], %1;\n@!P bra WAITP%=;\n}\n" :: "r"(bar), "r"(par) : "memory");
}
DEV int swz(int row, int chunk) { return row * 128 + ((chunk ^ (row & 7)) << 4); }
constexpr int TILE = 64;
DEV uint32_t ld_acq(const int* a) {
	uint32_t v;
	if (AF1P_RLX) asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
	else asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
	return v;
}
DEV bool fk8m_done(uint32_t v) { return (v & 0xffffu) == 0x8000u; }
#define P8_VTH 9216
DEV void fk_nbar(int id, int n) { asm volatile("bar.sync %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
DEV uint32_t h2bc(float x) { __half2 h = __float2half2_rn(x); return *(uint32_t*)&h; }
DEV void fk_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory"); }
DEV void cp16z(uint32_t dst, const void* src, uint32_t sz) {
	asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz));
}
static_assert(BS1_BK == 2 || (!BS1_LY && !BS1_W16 && !BS1_M16), "bs1: LY / W16 / M16 are BK 2 options");
static_assert(!BS1_PAD || !BS1_BK, "bs1 PAD: the m64 layout only");
#define P4_E8K (P4_E8 == 1 || P4_E8 == 2)
#define P4_E8V (P4_E8 == 1 || P4_E8 == 3)
#define G2ST(i, v) do { } while (0)
constexpr int G2_CH = 0, G2_DONE = 1024, G2_NP = 2048, G2_MW = 3072, G2_GT = 4096;
DEV uint32_t pb1_ld(const uint32_t* a) { uint32_t v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(a) : "memory"); return v; }
static_assert(!G2_PROP, "mp1 PB1: the G2_PROP early-exit grid arrival does not flip the epoch");
template <int L, int RO = 0> struct G2Cfg {
	static constexpr int R = RO ? RO : ((L == 1) ? G2_R1 : G2_R8);
	static constexpr int TB = 64 * 128;
	static constexpr int RING = 0;
	static constexpr int NEWR = (L == 1) ? 16 : 8;
	static constexpr int NEWV = NEWR * 128;
	static constexpr int NEW = RING + R * 2 * TB;
	static constexpr int VT = NEW + 2 * NEWV;
	static constexpr int VTB = (L == 1) ? 0 : 2 * P8_VTH;
	static constexpr int Q = VT + VTB;
	static constexpr int QH = 4096;
	static constexpr int QB = (L == 1) ? 2048 : 8192;
	static constexpr int RED = Q + QB;
	static constexpr int REDB = (L == 1) ? 8 * 8 * 66 * 4 : 0;
	static constexpr int META = RED + REDB;
	static constexpr int NX = META + R * 16 + 16;
	static constexpr int BAR = NX + 1040;
	static constexpr int SMEM = BAR + 2 * R * 8;
	static constexpr int ROWS = 16 * L;
	static constexpr int PBB = ROWS * 136;
};
DEV int j2_atom(int* a, int v) {
	(void)v;
	return (int)atomicInc((unsigned*)a, 0x7fffffffu);
}
DEV int j2_atom_l0(int* a) {
	int r;
	asm volatile("{\n.reg .pred P;\n.reg .u32 L;\nmov.u32 L, %%laneid;\nsetp.eq.u32 P, L, 0;\nmov.u32 %0, 0;\n@P atom.global.inc.u32 %0, [%1], %2;\n}\n"
							 : "=r"(r) : "l"(a), "r"(0x7fffffffu) : "memory");
	return r;
}
DEV void s1_entcp(uint32_t dst, const int* ptab, int ts, int ntc, int kt, int n, int pw, int lane) {
	const int kq = ts + kt * TILE + pw * 16 + (lane & 15);
	const bool ok = kt < ntc && kq < n;
	asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(dst), "l"(ptab + (ok ? kq : 0)), "r"(ok ? 4 : 0) : "memory");
}
DEV void s1_bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" :: "r"(id), "r"(n) : "memory"); }
DEV void s1_tile(const Params& p, uint32_t slot, uint32_t tby, uint32_t bar, uint32_t meta, int esel, int ebase, int n0, int tb,
								 int my, int grp, int pw, int lane) {
	const int rs = lane >> 3, ch = lane & 7;
	const uint32_t o0 = pw * 2048 + rs * 128 + ((ch ^ rs) << 4);
	const uint8_t* kb = p.kc + grp * 128 + ch * 16;
	const uint8_t* vbp = p.vc + grp * 128 + ch * 16;
	const uint32_t rowB = (uint32_t)p.HKV * 64u;
	const int nv = min(TILE, n0 - tb) - pw * 16;
	#pragma unroll
	for (int q = 0; q < 4; ++q) {
		const bool ok = 4 * q + rs < nv;
		const int rv = __shfl_sync(0xffffffff, esel, ebase + 4 * q + rs);
		const int r = ok ? rv : 0;
		const uint32_t sz = ok ? 16u : 0u;
		const uint32_t d = slot + ((q & 1) ? (o0 ^ 64u) : o0) + q * 512;
		cp16z(d, kb + (size_t)(uint32_t)r * rowB, sz);
		cp16z(d + tby, vbp + (size_t)(uint32_t)r * rowB, sz);
	}
	cp_mb_arrive(bar);
	if (pw == 0 && lane == 0) {
		asm volatile("st.shared.v4.s32 [%0], {%1, %2, %3, %4};\n" :: "r"(meta), "r"(tb), "r"(my), "r"(0), "r"(0) : "memory");
		fk_arrive(bar);
	}
}
DEV int g2_nsplit(int b, int nc, int B) { return nc / B + (b < nc % B ? 1 : 0); }
template <int L, int RO = 0>
#if P4_E8K
#define P4_UPL(x) e8b02(x)
#define P4_UPH(x) e8b13(x)
#else
#define P4_UPL(x) up_lo1(x)
#define P4_UPH(x) up_hi1(x)
#endif
#if P4_E8V
#define P4_VFRAG(a, x, y) uint32_t a[4] = {e8b02(x), e8b13(x), e8b02(y), e8b13(y)}
#else
#define P4_VFRAG(a, x, y) const uint32_t e0 = __byte_perm(x, 0, 0x3120), e1 = __byte_perm(y, 0, 0x3120); uint32_t a[4] = {up_lo1(e0), up_hi1(e0), up_lo1(e1), up_hi1(e1)}
#endif
__global__ void __launch_bounds__(384, 2) g2_kernel(Params p) {
	// kA5 (--pdl): launched as a programmatic dependent of the qkv projection: wait for it before any load (and
	// before this kernel lets g2m launch: g2m reads qkv's gate columns without a wait of its own)
	asm volatile("griddepcontrol.wait;" ::: "memory");
	using C = G2Cfg<L, RO>;
	constexpr int R = C::R, CKT = G2_CKT, MAXS = G2_MAXS, PBB = C::PBB;
	extern __shared__ __align__(1024) uint8_t smem[];
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const int ci = blockIdx.x, grp = blockIdx.y, G2 = gridDim.y, B = p.B;
	__shared__ int s_pre[121], s_spre[121], s_bc;
	const int nc = ((int)gridDim.x);
	int b = ci % B, split = ci / B, nsplit = g2_nsplit(b, nc, B);
	auto nsp = [&](int x) -> int { return g2_nsplit(x, nc, B); };
	const int HQ = p.HQ, HKV = p.HKV, rowB = HKV * 64, qkvW = (2 * HQ + 2 * HKV) * 64;
	int4* meta = (int4*)(smem + C::META);
	volatile int* s_pc = (volatile int*)(meta + R);
	const uint32_t bar0 = smem_u32(smem + C::BAR);
	int e0 = 0, e1 = 0, pend0 = 0, pend0b = 0;
	const int pw = warp - 8;
	if (!G2_PROP && warp >= 8 && !(S1_FL && L == 1)) {
		const int* ptab = p.page_table + (size_t)b * p.pts;
		const int lim = p.pts * p.page;
		#pragma unroll
		for (int k = 0; k < 2; ++k) {
			const int kq = split * (CKT * TILE) + (2 * (lane >> 4) + k) * TILE + pw * 16 + (lane & 15);
			int r = 0;
			if (2 * (lane >> 4) + k < CKT && kq < lim) r = (p.page == 1) ? __ldg(ptab + kq) : __ldg(ptab + kq / p.page) * p.page + kq % p.page;
			if (k) e1 = r; else e0 = r;
		}
		{ if (pw == 0) pend0 = j2_atom_l0(p.cnt + G2_CH + b * G2 + grp); }
	}
	float s1ks = 1.f, s1vs = 1.f;
	if (L == 1 && warp < 8) {
		const int nrows = 16 + ((split == nsplit - 1) ? 4 : 0), r = tid >> 3, c8 = tid & 7;
		s1ks = __ldg(p.k_scale); s1vs = __ldg(p.v_scale);
		if (r < nrows) {
			int j, col;
			if (r < 16) { j = r >> 4; col = (grp * 16 + (r & 15)) * 64; }
			else { int rr = r - 16; j = rr >> 2; col = (((rr >> 1) & 1) ? HQ + HKV : HQ) * 64 + (grp * 2 + (rr & 1)) * 64; }
			const uint32_t sg = smem_u32(smem + C::RED);
			asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sg + tid * 16), "l"(p.qkv + (size_t)(b * L + j) * qkvW + col + 8 * c8) : "memory");
			if (r >= 16) asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(sg + 4096 + tid * 8), "l"(p.cache_loc + b * L + j) : "memory");
		}
	}
	PB1X(__shared__ uint32_t s_pb1e;)
	if (warp == 0) {
		PB1X(const uint32_t pb1e_ = pb1_ld(PB1_EP(p.ws, PB1_HALF(B, G2, PBB)));)
		int run = 0;
		for (int b0 = 0; b0 < B; b0 += 32) {
			int bb = b0 + lane, nn = 0;
			if (bb < B) nn = p.seq_lens[bb];
			int x = nn;
			#pragma unroll
			for (int o2 = 1; o2 < 32; o2 <<= 1) { int y = __shfl_up_sync(0xffffffff, x, o2); if (lane >= o2) x += y; }
			if (bb < B) s_pre[bb] = run + x - nn;
			run += __shfl_sync(0xffffffff, x, 31);
		}
		if (lane == 0) s_pre[B] = run;
		PB1X(if (lane == 0) s_pb1e = pb1e_;)
	}
	if (tid == 0 && !(S1_FL && L == 1 && !G2_PROP)) {
		for (int i = 0; i < R; ++i) { mb_init(bar0 + 8 * i, 129); mb_init(bar0 + 8 * (R + i), 8); }
		asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
	}
	{
		if (warp == 0) s1_bar_arrive(5, 160);
		if (warp < 8) fk_nbar(0, 384);
	}
	asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
	if (warp >= 8) {
		{
			asm volatile("setmaxnreg.dec.sync.aligned.u32 48;\n" ::: "memory");
			volatile int* s1x = (volatile int*)(smem + C::NX);
			const int* ptab = p.page_table + (size_t)b * p.pts;
			const int s1n0 = __ldg(p.seq_lens + b);
			{
				const int lim = p.pts * p.page;
				#pragma unroll
				for (int k = 0; k < 2; ++k) {
					const int kq = split * (CKT * TILE) + (2 * (lane >> 4) + k) * TILE + pw * 16 + (lane & 15);
					int r = 0;
					if (2 * (lane >> 4) + k < CKT && kq < lim) r = (p.page == 1) ? __ldg(ptab + kq) : __ldg(ptab + kq / p.page) * p.page + kq % p.page;
					if (k) e1 = r; else e0 = r;
				}
				{ if (pw == 0) pend0 = j2_atom_l0(p.cnt + G2_CH + b * G2 + grp); }
			}
			if (pw == 0 && lane == 0) {
				for (int i = 0; i < R; ++i) { mb_init(bar0 + 8 * i, 129); mb_init(bar0 + 8 * (R + i), 8); }
				asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
			}
			fk_nbar(4, 128);
			s1_bar_arrive(0, 384);
			const bool s1full = true && p.page == 1 && s1n0 > split * (CKT * TILE) + (CKT - 1) * TILE;
			if (pw == 0 && lane == 0) s1x[2] = s1full ? s1n0 : -1;
			if (s1full) {
				const uint32_t rg = smem_u32(smem + C::RING);
				s1_tile(p, rg, C::TB, bar0, smem_u32(meta), e0, 0, s1n0, split * (CKT * TILE), 0, grp, pw, lane);
				if (pw == 0 && lane == 0) s_pc[0] = pend0 + nsplit;
				fk_nbar(4, 128);
				const int s1c = s_pc[0];
				if (s1c < (s1n0 + CKT * TILE - 1) / (CKT * TILE)) {
					s1_entcp(smem_u32(smem + C::NX) + 16 + 4 * (pw * 32 + lane), ptab, s1c * (CKT * TILE), CKT, 2 * (lane >> 4), s1n0, pw, lane);
					s1_entcp(smem_u32(smem + C::NX) + 16 + 512 + 4 * (pw * 32 + lane), ptab, s1c * (CKT * TILE), CKT, 2 * (lane >> 4) + 1, s1n0, pw, lane);
					asm volatile("cp.async.commit_group;\n" ::: "memory");
					{ if (pw == 0) pend0 = j2_atom_l0(p.cnt + G2_CH + b * G2 + grp); }
				}
				#pragma unroll 1
				for (int tt = 1; tt < CKT; ++tt) {
					s1_tile(p, rg + tt * 2 * C::TB, C::TB, bar0 + 8 * tt, smem_u32(meta + tt), (tt & 1) ? e1 : e0, 16 * (tt >> 1),
									s1n0, split * (CKT * TILE) + tt * TILE, 0, grp, pw, lane);
				}
			}
			fk_nbar(5, 160);
		}
		const int rs = lane >> 3, ch = lane & 7;
		const uint32_t o0 = pw * 2048 + rs * 128 + ((ch ^ rs) << 4), o1 = pw * 2048 + rs * 128 + ((ch ^ (rs + 4)) << 4);
		const uint32_t ring = smem_u32(smem + C::RING);
		const uint8_t* kb = p.kc + grp * 128 + ch * 16;
		const uint8_t* vbp = p.vc + grp * 128 + ch * 16;
		int gk = 0, vb = b, vsplit = nsplit;
		int cA = split, pend = pend0, pend2 = pend0b;
		if (L == 1 && !G2_PROP && ((volatile int*)(smem + C::NX))[2] >= 0) {
			volatile int* s1x = (volatile int*)(smem + C::NX);
			gk = CKT; cA = s_pc[0];
			asm volatile("cp.async.wait_group 0;\n" ::: "memory");
			e0 = s1x[4 + pw * 32 + lane]; e1 = s1x[4 + 128 + pw * 32 + lane];
		}
		if (pw == 0 && lane == 0) {   }
		volatile int* s_nx = (volatile int*)(smem + C::NX);
		auto scan = [&]() {
			int nb2 = -1, c0 = 0;
			for (int att = 0; att < 2 && nb2 < 0; ++att) {
				int rem_l = 0, cand_l = 0;
				for (int d0 = 0; d0 < B; d0 += 32) {
					const int cand = d0 + lane;
					if (cand < B) {
						const int nn = s_pre[cand + 1] - s_pre[cand];
						const int r = (nn + CKT * TILE - 1) / (CKT * TILE) - nsp(cand) - *(volatile int*)(p.cnt + G2_CH + cand * G2 + grp);
						if (r > rem_l) { rem_l = r; cand_l = cand; }
					}
				}
				const int rmax = __reduce_max_sync(0xffffffffu, rem_l);
				if (rmax == 0) break;
				const unsigned msk = __ballot_sync(0xffffffffu, 2 * rem_l >= rmax);
				const int npos = __popc(msk);
				for (int j = 0; j < 4 && j < npos && nb2 < 0; ++j) {
					const int src = __fns(msk, 0, (ci + j) % npos + 1);
					const int cd = __shfl_sync(0xffffffff, cand_l, src);
					int c = 0;
					if (lane == 0) c = atomicAdd(p.cnt + G2_CH + cd * G2 + grp, 1);
					c = __shfl_sync(0xffffffff, c, 0) + nsp(cd);
					const int nn = s_pre[cd + 1] - s_pre[cd];
					if (c < (nn + CKT * TILE - 1) / (CKT * TILE)) { nb2 = cd; c0 = c; } 
				}
			}
			if (lane == 0) { s_nx[0] = nb2; s_nx[1] = c0; }
		};
		for (int visit = 0; ; ++visit) {
			const int n = s_pre[vb + 1] - s_pre[vb];
			const int start = __ldg(p.seq_lens + vb) - n;
			const int nchunk = (n + CKT * TILE - 1) / (CKT * TILE);
			int* ccnt = p.cnt + G2_CH + vb * G2 + grp;
			const int* ptab = p.page_table + (size_t)vb * p.pts;
			auto ldc = [&](int c, int k) -> int {
				const int kq = c * (CKT * TILE) + (2 * (lane >> 4) + k) * TILE + pw * 16 + (lane & 15);
				int r = 0;
				if (c < nchunk && 2 * (lane >> 4) + k < CKT && kq < n) {
					const int pos = start + kq;
					if (p.page == 1) r = __ldg(ptab + pos);
					else r = __ldg(ptab + pos / p.page) * p.page + pos % p.page;
				}
				return r;
			};
			if (G2_PROP && visit == 0) { e0 = ldc(cA, 0); e1 = ldc(cA, 1); if (pw == 0 && lane == 0) { pend = j2_atom(ccnt, 1);  } }
			int units = 0, t = 0, cN = -1, f0 = 0, f1 = 0, rsn = 0;
			bool known = false, inflight = true;
			if (L == 1 && !G2_PROP && visit == 0 && gk != 0) { units = 1; rsn = 1; }
			while (cA < nchunk) {
				const int ntc = min(CKT, (n - cA * (CKT * TILE) + TILE - 1) / TILE);
				if (t == 0) ++units;
				if (G2_AHEAD == 1 && t == 0 && !inflight) { if (pw == 0 && lane == 0) pend = j2_atom(ccnt, 1); inflight = true; }
				if (!known && t == max(0, ntc - (3))) {
					if (pw == 0 && lane == 0) s_pc[rsn & 1] = pend + vsplit;
					fk_nbar(4, 128);
					cN = s_pc[rsn & 1]; known = true; ++rsn; inflight = false;
					if (cN < nchunk) {
						{ { if (pw == 0) pend = j2_atom_l0(ccnt); } inflight = true; }
						f0 = ldc(cN, 0); f1 = ldc(cN, 1);
					}
				}
				const int esel = (t & 1) ? e1 : e0, ebase = 16 * (t >> 1);
				const int tb = cA * (CKT * TILE) + t * TILE;
				const int nv = min(TILE, n - tb) - pw * 16;
				const int slot = gk % R;
				if (gk >= R) mb_waitp(bar0 + 8 * (R + slot), ((gk / R) - 1) & 1);
				const uint32_t sb = ring + slot * 2 * C::TB;
				#pragma unroll
				for (int q = 0; q < 4; ++q) {
					const bool ok = 4 * q + rs < nv;
					const int rv = __shfl_sync(0xffffffff, esel, ebase + 4 * q + rs);
					const int r = ok ? rv : 0;
					const uint32_t sz = ok ? 16u : 0u;
					const uint32_t d = sb + ((q & 1) ? o1 : o0) + q * 512;
					cp16z(d, kb + (size_t)(uint32_t)r * (uint32_t)rowB, sz);
					cp16z(d + C::TB, vbp + (size_t)(uint32_t)r * (uint32_t)rowB, sz);
				}
				cp_mb_arrive(bar0 + 8 * slot);
				if (pw == 0 && lane == 0) { meta[slot] = make_int4(tb, 0, 0, 0); fk_arrive(bar0 + 8 * slot);  }
				if (gk == 0 && pw == 0 && lane == 0) G2ST(1, gtime());
				++gk;
				if (t + 1 == ntc) { cA = cN < nchunk ? cN : nchunk; e0 = f0; e1 = f1; t = 0; known = false; }
				else ++t;
			}
			if (pw == 0 && lane == 0 && visit == 0) G2ST(2, gtime());
			int npi = 0;
			if (G2_FL && pw == 0 && lane == 0 && (units > 0 || visit == 0)) npi = atomicAdd(p.cnt + G2_NP + vb * G2 + grp, 1);
			if (pw == 0) scan();
			fk_nbar(4, 128);
			const int nb2 = s_nx[0];
			cA = s_nx[1];
			if (nb2 >= 0) {
				const int n2 = s_pre[nb2 + 1] - s_pre[nb2];
				const int st2 = __ldg(p.seq_lens + nb2) - n2;
				const int* pt2 = p.page_table + (size_t)nb2 * p.pts;
				#pragma unroll
				for (int k = 0; k < 2; ++k) {
					const int kq = cA * (CKT * TILE) + (2 * (lane >> 4) + k) * TILE + pw * 16 + (lane & 15);
					int r = 0;
					if (2 * (lane >> 4) + k < CKT && kq < n2) { const int pos = st2 + kq; r = (p.page == 1) ? __ldg(pt2 + pos) : __ldg(pt2 + pos / p.page) * p.page + pos % p.page; }
					if (k) e1 = r; else e0 = r;
				}
				if (pw == 0 && lane == 0) { pend = atomicAdd(p.cnt + G2_CH + nb2 * G2 + grp, 1);  }
			}
			{
				const int slot = gk % R;
				if (gk >= R) mb_waitp(bar0 + 8 * (R + slot), ((gk / R) - 1) & 1);
				if (pw == 0 && lane == 0) meta[slot] = make_int4(-1, units, nb2, npi);
				__syncwarp();
				fk_arrive(bar0 + 8 * slot);
				if (pw == 0 && lane == 0) { fk_arrive(bar0 + 8 * slot);  }
				++gk;
			}
			fk_nbar(4, 128);
			if (nb2 < 0) { if (pw == 0 && lane == 0) {       } break; }
			vb = nb2; vsplit = nsp(vb);
		}
		return;
	}
	asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(96) : "memory");
	const int g = lane >> 2, t = lane & 3;
	const float kscale = s1ks, vscale = s1vs;
	const float sl2 = p.sm_scale * p.qk_factor * kscale * 1.4426950408889634f;
	uint8_t* qs = smem + C::Q;
	uint8_t* nt_s = smem + C::NEW;
	int kc = 0;
	int vb = b;
	const int cw = __shfl_sync(0xffffffffu, warp, 0);
	const int h_w = (cw & 1), mt = cw & 3, ws = cw >> 1;
	uint8_t* vt = smem + C::VT;
	const int jr0 = (mt * 16 + g) >> 3, jr1 = (mt * 16 + g + 8) >> 3;
	const uint32_t sl2h = h2bc(sl2);
	const uint32_t dlo_k = ((smem_u32(smem + C::RING) + h_w * 64) & 0x3FFFF) >> 4 | 0x10000u;
	const uint32_t dlo_v8 = ((smem_u32(vt) + h_w * P8_VTH) & 0x3FFFF) >> 4 | 0x10000u;
	const uint32_t vx_loff = (uint32_t)((16 * ((lane >> 3) >> 1) + 8 * ((lane >> 3) & 1) + (lane & 7)) * 128 + (((h_w * 4 + (cw & 3)) ^ (lane & 7)) << 4));
	const uint32_t vx_st0 = smem_u32(vt + h_w * P8_VTH) + (uint32_t)((16 * (cw & 3) + 8 * ((lane >> 3) & 1) + (lane & 7)) * 128 + ((((lane >> 3) >> 1) ^ (lane & 7)) << 4));
	const uint32_t dqa = (smem_u32(qs + h_w * C::QH) & 0x3FFFF) >> 4 | 0x10000u;
	for (int visit = 0; ; ++visit) {
		const bool is_last = visit == 0 && split == nsplit - 1;
		const int n = s_pre[vb + 1] - s_pre[vb];
		const int seq = __ldg(p.seq_lens + vb);
		const int nchunk = (n + CKT * TILE - 1) / (CKT * TILE);
		{
			constexpr int QR = 16 * L, XK = 1;
			const int nrows = QR + (is_last ? 4 * L : 0);
			if (L == 1 && visit == 0) asm volatile("cp.async.wait_all;\n" ::: "memory");
			uint4 xra[XK];
			#pragma unroll
			for (int kx = 0; kx < XK; ++kx) {
				const int r = (tid + kx * 256) >> 3, c8 = tid & 7;
				xra[kx] = make_uint4(0, 0, 0, 0);
				if (r < nrows) {
					int j, col;
					if (r < QR) { j = r >> 4; col = (grp * 16 + (r & 15)) * 64; }
					else { int rr = r - QR; j = rr >> 2; col = (((rr >> 1) & 1) ? HQ + HKV : HQ) * 64 + (grp * 2 + (rr & 1)) * 64; }
					xra[kx] = (S1_QP && L == 1 && visit == 0) ? *(const uint4*)(smem + C::RED + tid * 16) : __ldg((const uint4*)(p.qkv + (size_t)(vb * L + j) * qkvW + col + 8 * c8));
				}
			}
			#pragma unroll
			for (int kx = 0; kx < XK; ++kx) {
				const int r = (tid + kx * 256) >> 3, c8 = tid & 7;
				const uint4 xr = xra[kx];
				float x[8];
				const __nv_bfloat162* xb = (const __nv_bfloat162*)&xr;
				#pragma unroll
				for (int q = 0; q < 4; ++q) { float2 f = __bfloat1622float2(xb[q]); x[2 * q] = f.x; x[2 * q + 1] = f.y; }
				float ss = 0.f;
				#pragma unroll
				for (int q = 0; q < 8; ++q) ss += x[q] * x[q];
				ss += __shfl_xor_sync(0xffffffff, ss, 1); ss += __shfl_xor_sync(0xffffffff, ss, 2); ss += __shfl_xor_sync(0xffffffff, ss, 4);
				if (r < nrows) {
					int j, kind, hl;
					if (r < QR) { j = r >> 4; kind = 0; hl = r & 15; } else { int rr = r - QR; j = rr >> 2; kind = 1 + ((rr >> 1) & 1); hl = rr & 1; }
					if (kind < 2) {
						float rsq = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
						#pragma unroll
						for (int q = 0; q < 8; ++q) x[q] *= rsq;
						if (p.inv_freq) {
							#pragma unroll
							for (int q = 0; q < 4; ++q) {
								float ang = __fmul_rn((float)(seq + j), p.inv_freq[4 * c8 + q]);
								double ad = (double)ang;
								double kq = rint(ad * 0.15915494309189535);
								float ra = (float)fma(-kq, 6.283185307179586, ad);
								float sn, cs; __sincosf(ra, &sn, &cs);
								float y0 = x[2 * q] * cs - x[2 * q + 1] * sn, y1 = x[2 * q] * sn + x[2 * q + 1] * cs;
								x[2 * q] = y0; x[2 * q + 1] = y1;
							}
						}
					}
					if (kind == 0) {
						{
							#pragma unroll
							for (int q = 0; q < 8; ++q) x[q] *= sl2;
							*(uint4*)(qs + (hl * 64 + 8 * c8) * 2) = make_uint4(h2pack(x[0], x[1]), h2pack(x[2], x[3]), h2pack(x[4], x[5]), h2pack(x[6], x[7]));
						}
					} else {
						float sc = 1.f / (kind == 1 ? kscale : vscale);
						uint2 v = make_uint2(pack4(x[0] * sc, x[1] * sc, x[2] * sc, x[3] * sc), pack4(x[4] * sc, x[5] * sc, x[6] * sc, x[7] * sc));
						uint8_t* dst = nt_s + (kind == 2 ? C::NEWV : 0);
						const int byte = hl * 64 + 8 * c8;
						*(uint2*)(dst + swz(j, byte >> 4) + (byte & 15)) = v;
						const int64_t crow = (S1_QP && L == 1 && visit == 0) ? *(const int64_t*)(smem + C::RED + 4096 + tid * 8) : __ldg(p.cache_loc + vb * L + j);
						*(uint2*)((kind == 1 ? p.kc : p.vc) + (size_t)crow * rowB + (grp * 2 + hl) * 64 + 8 * c8) = v;
					}
				}
			}
			if (L == 1 && is_last) for (int i = tid; i < 2 * 15 * 8; i += 256) {
				const int kv = i / (15 * 8), rem = i % (15 * 8);
				*(uint4*)(nt_s + kv * C::NEWV + (1 + rem / 8) * 128 + (rem % 8) * 16) = make_uint4(0, 0, 0, 0);
			}
		}
		asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
		fk_nbar(1, 256);
		int units = 0, nxt = -1, npi = 0;
		float o[9][4];
		#pragma unroll
		for (int i = 0; i < 9; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
		float m0 = -1e30f, m1 = -1e30f;
		float la0 = 0.f, la1 = 0.f;
		uint32_t nm0 = 0x7b537b53u, nm1 = 0x7b537b53u;
		uint32_t nc0 = nm0, nc1 = nm1;
		{
		uint32_t qb[4][2];
		{
			const uint8_t* qh = qs + (h_w * 8 + g) * 128;
			#pragma unroll
			for (int c = 0; c < 4; ++c) { qb[c][0] = *(const uint32_t*)(qh + (16 * c + 4 * t) * 2); qb[c][1] = *(const uint32_t*)(qh + (16 * c + 4 * t + 2) * 2); }
#if P4_E8K
			#pragma unroll
			for (int c = 0; c < 4; ++c) {
				const uint32_t x = qb[c][0], y = qb[c][1];
				qb[c][0] = hmul2s(__byte_perm(x, y, 0x5410), 0x5C005C00u); qb[c][1] = hmul2s(__byte_perm(x, y, 0x7632), 0x5C005C00u);
			}
#endif
		}
		auto compute1 = [&](const uint8_t* sk, const uint8_t* sv, int tok0, int ntok, bool need_mask, bool newtile) {
			float s[4] = {0.f, 0.f, 0.f, 0.f};
			const int mi = lane >> 3;
			const int row = tok0 + (mi & 1) * 8 + (lane & 7);
			#pragma unroll
			for (int hf = 0; hf < 2; ++hf) {
				uint32_t r[4];
				ldsm4(smem_u32(sk + swz(row, h_w * 4 + 2 * hf + (mi >> 1))), r[0], r[1], r[2], r[3]);
				#pragma unroll
				for (int cc = 0; cc < 2; ++cc) {
					uint32_t a[4] = {P4_UPL(r[2 * cc]), P4_UPL(r[2 * cc + 1]), P4_UPH(r[2 * cc]), P4_UPH(r[2 * cc + 1])};
					mma16(s, a, qb[2 * hf + cc][0], qb[2 * hf + cc][1]);
				}
			}
			if (need_mask) {
				#pragma unroll
				for (int e = 0; e < 4; ++e) {
					const int r = g + ((e >> 1) << 3);
					const bool ok = newtile ? (r < 1) : (r < ntok);
					if (!ok) s[e] = -INFINITY;
				}
			}
			float mx0 = fmaxf(s[0], s[2]), mx1 = fmaxf(s[1], s[3]);
			#pragma unroll
			for (int o2 = 4; o2 < 32; o2 <<= 1) {
				mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, o2));
				mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, o2));
			}
			const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
			const float c0 = ex2(m0 - mn0), c1 = ex2(m1 - mn1);
			m0 = mn0; m1 = mn1; la0 *= c0; la1 *= c1;
			#pragma unroll
			for (int i = 0; i < 4; ++i) { o[i][0] *= c0; o[i][1] *= c1; o[i][2] *= c0; o[i][3] *= c1; }
			s[0] = ex2(s[0] - mn0); s[1] = ex2(s[1] - mn1); s[2] = ex2(s[2] - mn0); s[3] = ex2(s[3] - mn1);
			la0 += s[0] + s[2]; la1 += s[1] + s[3];
			const uint32_t pb0 = movt(h2pack(s[0], s[1])), pb1 = movt(h2pack(s[2], s[3]));
			const int vrow = tok0 + ((lane >> 3) & 1) * 8 + (lane & 7);
			#pragma unroll
			for (int hf = 0; hf < 2; ++hf) {
				uint32_t r[4];
				ldsm4t(smem_u32(sv + swz(vrow, h_w * 4 + 2 * hf + (lane >> 4))), r[0], r[1], r[2], r[3]);
				#pragma unroll
				for (int cc = 0; cc < 2; ++cc) {
					P4_VFRAG(a, r[2 * cc], r[2 * cc + 1]);
					mma16(o[2 * hf + cc], a, pb0, pb1);
				}
			}
		};
		auto compute1d = [&](const uint8_t* sk, const uint8_t* sv, int tok0, int ntok) {
			float s[2][4];
			const int mi = lane >> 3;
			#pragma unroll
			for (int u = 0; u < 2; ++u) {
				s[u][0] = s[u][1] = s[u][2] = s[u][3] = 0.f;
				const int row = tok0 + 16 * u + (mi & 1) * 8 + (lane & 7);
				#pragma unroll
				for (int hf = 0; hf < 2; ++hf) {
					uint32_t r[4];
					ldsm4(smem_u32(sk + swz(row, h_w * 4 + 2 * hf + (mi >> 1))), r[0], r[1], r[2], r[3]);
					#pragma unroll
					for (int cc = 0; cc < 2; ++cc) {
						uint32_t a[4] = {P4_UPL(r[2 * cc]), P4_UPL(r[2 * cc + 1]), P4_UPH(r[2 * cc]), P4_UPH(r[2 * cc + 1])};
						mma16(s[u], a, qb[2 * hf + cc][0], qb[2 * hf + cc][1]);
					}
				}
			}
			if (ntok < 32) {
				#pragma unroll
				for (int u = 0; u < 2; ++u) {
					#pragma unroll
					for (int e = 0; e < 4; ++e) { const int r = 16 * u + g + ((e >> 1) << 3); if (r >= ntok) s[u][e] = -INFINITY; }
				}
			}
			float mx0 = fmaxf(fmaxf(s[0][0], s[0][2]), fmaxf(s[1][0], s[1][2])), mx1 = fmaxf(fmaxf(s[0][1], s[0][3]), fmaxf(s[1][1], s[1][3]));
			if (__any_sync(0xffffffffu, (mx0 > m0 + 8.f) || (mx1 > m1 + 8.f))) {
			#pragma unroll
			for (int o2 = 4; o2 < 32; o2 <<= 1) {
				mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, o2));
				mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, o2));
			}
			const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
			const float c0 = ex2(m0 - mn0), c1 = ex2(m1 - mn1);
			m0 = mn0; m1 = mn1; la0 *= c0; la1 *= c1;
			#pragma unroll
			for (int i = 0; i < 4; ++i) { o[i][0] *= c0; o[i][1] *= c1; o[i][2] *= c0; o[i][3] *= c1; }
			}
			#pragma unroll
			for (int u = 0; u < 2; ++u) {
				s[u][0] = ex2(s[u][0] - m0); s[u][1] = ex2(s[u][1] - m1); s[u][2] = ex2(s[u][2] - m0); s[u][3] = ex2(s[u][3] - m1);
				la0 += s[u][0] + s[u][2]; la1 += s[u][1] + s[u][3];
			}
			#pragma unroll
			for (int u = 0; u < 2; ++u) {
				const uint32_t pb0 = movt(h2pack(s[u][0], s[u][1])), pb1 = movt(h2pack(s[u][2], s[u][3]));
				const int vrow = tok0 + 16 * u + ((lane >> 3) & 1) * 8 + (lane & 7);
				#pragma unroll
				for (int hf = 0; hf < 2; ++hf) {
					uint32_t r[4];
					ldsm4t(smem_u32(sv + swz(vrow, h_w * 4 + 2 * hf + (lane >> 4))), r[0], r[1], r[2], r[3]);
					#pragma unroll
					for (int cc = 0; cc < 2; ++cc) {
						P4_VFRAG(a, r[2 * cc], r[2 * cc + 1]);
						mma16(o[2 * hf + cc], a, pb0, pb1);
					}
				}
			}
		};
		for (;;) {
			constexpr bool KC1 = (R & (R - 1)) == 0 && R <= 8;
			constexpr int LR1 = (2);
			const int slot = (kc & (R - 1));
			mb_waitp(bar0 + 8 * slot, ((kc >> LR1)) & 1);
			const int4 md = meta[slot];
			++kc;
			if (md.x < 0) {
				units = md.y; nxt = md.z; npi = md.w;
				__syncwarp();
				asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" :: "r"(bar0 + 8 * (R + slot)) : "memory");
				break;
			}
			const uint8_t* sk = smem + C::RING + slot * 2 * C::TB;
			{
				const int ntd = min(TILE, n - md.x) - 32 * (ws & 1);
				if ((((kc - 1) & 1) == (ws >> 1)) && ntd > 0) compute1d(sk, sk + C::TB, 32 * (ws & 1), ntd);
			}
			__syncwarp();
			asm volatile("{\n.reg .pred P;\nelect.sync _|P, 0xffffffff;\n@P mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" :: "r"(bar0 + 8 * (R + slot)) : "memory");
		}
		if (is_last) { if (ws == 0) compute1(nt_s, nt_s + C::NEWV, 0, 16, true, true); ++units; }
		}
		if (units > 0 || (G2_FL && visit == 0)) {
			uint8_t* wsb = (uint8_t*)p.ws + (size_t)(vb * G2 + grp) * MAXS * PBB;
			if (!G2_FL && tid == 0) s_bc = atomicAdd(p.cnt + G2_NP + vb * G2 + grp, 1);
			{
				la0 += __shfl_xor_sync(0xffffffff, la0, 4); la0 += __shfl_xor_sync(0xffffffff, la0, 8); la0 += __shfl_xor_sync(0xffffffff, la0, 16);
				la1 += __shfl_xor_sync(0xffffffff, la1, 4); la1 += __shfl_xor_sync(0xffffffff, la1, 8); la1 += __shfl_xor_sync(0xffffffff, la1, 16);
				float* rb = (float*)(smem + C::RED) + ((ws * 2 + h_w) * 8) * 66;
#if P4_E8V
				#pragma unroll
				for (int i = 0; i < 4; ++i) { o[i][0] *= 256.f; o[i][1] *= 256.f; o[i][2] *= 256.f; o[i][3] *= 256.f; }
#endif
				#pragma unroll
				for (int i = 0; i < 4; ++i) {
					rb[(2 * t) * 66 + 16 * i + 2 * g] = o[i][0];
					rb[(2 * t + 1) * 66 + 16 * i + 2 * g] = o[i][1];
					rb[(2 * t) * 66 + 16 * i + 2 * g + 1] = o[i][2];
					rb[(2 * t + 1) * 66 + 16 * i + 2 * g + 1] = o[i][3];
				}
				if (g == 0) { rb[(2 * t) * 66 + 64] = m0; rb[(2 * t) * 66 + 65] = la0; rb[(2 * t + 1) * 66 + 64] = m1; rb[(2 * t + 1) * 66 + 65] = la1; }
			}
			fk_nbar(1, 256);
			uint8_t* blob = wsb + (size_t)(npi) * PBB PB1X(+ (size_t)(s_pb1e & 1u) * PB1_HALF(B, G2, PBB));
			{
				for (int i = tid; i < 16 * 32; i += 256) {
					const int hr = i >> 5, dp = i & 31, h = hr >> 3, r = hr & 7;
					const float* red = (const float*)(smem + C::RED);
					const float* xs[4] = {red + ((0 * 2 + h) * 8 + r) * 66, red + ((1 * 2 + h) * 8 + r) * 66, red + ((2 * 2 + h) * 8 + r) * 66, red + ((3 * 2 + h) * 8 + r) * 66};
					float M = -1e30f;
					#pragma unroll
					for (int w = 0; w < 4; ++w) M = fmaxf(M, xs[w][64]);
					float Ls = 0.f, y0 = 0.f, y1 = 0.f;
					#pragma unroll
					for (int w = 0; w < 4; ++w) { const float f = ex2(xs[w][64] - M); Ls += xs[w][65] * f; y0 += xs[w][2 * dp] * f; y1 += xs[w][2 * dp + 1] * f; }
					const float inv = Ls > 0.f ? ((1.f / Ls)) : 0.f;
					T6_STH(&((__half2*)blob)[hr * 32 + dp], __floats2half2_rn(y0 * inv, y1 * inv));
					if (dp == 0) T6_STF2(&((float2*)(blob + 16 * 128))[hr], make_float2(M, Ls));
				}
			}
			fk_nbar(1, 256);
			if (tid == 0) T6_RED(p.cnt + G2_DONE + vb * G2 + grp, (uint32_t)units + (G2_FL && visit == 0 ? 1u : 0u) + (is_last ? 0x8000u - (uint32_t)(nchunk + 1 + (nsplit)) : 0u) + (1u << 16) PB1X(+ (is_last ? (s_pb1e & 1u) << 31 : 0u)));
		}
		fk_nbar(1, 256);
		if (nxt < 0) break;
		vb = nxt;
	}
	{}
	if (tid == 0) {
		__threadfence();
		s_bc = atomicAdd(p.cnt + G2_GT, 1) == (int)gridDim.x * G2 - 1;
	}
	fk_nbar(1, 256);
	if (s_bc) {
		for (int i = tid; i < B * G2; i += 256) p.cnt[G2_CH + i] = 0;
		if (tid == 0) p.cnt[G2_GT] = 0;
		PB1X(if (tid == 0) *PB1_EP(p.ws, PB1_HALF(B, G2, PBB)) = s_pb1e + 1u;)
	}
}
#define X2_CHV 32
template <int L, int MWO = 0>
__global__ void __launch_bounds__(32 * (MWO ? MWO : (L == 1 ? I3_G2M_W1 : I3_G2M_W8)) + ((T6_PM == 2 || T6_PM == 3) ? 32 : 0) X2_LBM) g2m_kernel(Params p) {
	// kA5 (--trig): the next kernel (kee's o projection, a programmatic dependent) may launch and start its weight
	// prologue now, as after kee's attention; it still waits for this grid to finish before it reads the output
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	constexpr int CH = 32;
	using C = G2Cfg<L>;
	constexpr int MW = (I3_G2M_W1);
	constexpr int PBB = C::PBB, MAXS = G2_MAXS, NSL = C::ROWS / MW;
	const int G2 = p.HKV / 2;
	const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
	const int NRG = (int)gridDim.x / NSL, rg = blockIdx.x % NRG, slice = blockIdx.x / NRG, vb = rg / G2, grp = rg - vb * G2;
	const int row = slice * MW + (warp);
	const int HQ = p.HQ, HKV = p.HKV, qkvW = (2 * HQ + 2 * HKV) * 64;
	const int hh = row / (8 * L), RR = row - hh * (8 * L), j = RR >> 3, qh = grp * 16 + hh * 8 + (RR & 7);
	const __nv_bfloat162 gv = *(const __nv_bfloat162*)(p.qkv + (size_t)(vb * L + j) * qkvW + (HQ + 2 * HKV) * 64 + qh * 64 + 2 * lane);
	const float vscale = *p.v_scale;
	uint32_t v = 0u;
	constexpr uint32_t SNT = 0xffffffffu;
	static_assert(T6_PM == 5 && (T6_DR & 1) && X2_EA && !X2_ER && !E2_SP && !E2_PF && MW >= 2 && (MW % 2) == 0, "mp1 PB1: the shipped T6_PM 5 sentinel merge");
	const size_t pb1h = PB1_HALF(p.B, G2, PBB);
	if (warp > 0) {
		const uint32_t u2 = pb1_ld(PB1_U2(p.ws, pb1h) + rg);
		const int cnt = min((int)(u2 & 0x7fffffffu), MAXS);
		uint8_t* const ob = (uint8_t*)p.ws + (size_t)(u2 >> 31) * pb1h + (size_t)rg * MAXS * PBB;
		const uint4 s4 = make_uint4(SNT, SNT, SNT, SNT);
		for (int c = (warp - 1) * 32 + lane; c < cnt * MW * 8; c += (MW - 1) * 32) {
			const int i = c / (MW * 8), o = c - i * (MW * 8);
			__stcg((uint4*)(ob + (size_t)i * PBB + slice * MW * 128 + o * 16), s4);
		}
		for (int c = (warp - 1) * 32 + lane; c < cnt * (MW / 2); c += (MW - 1) * 32) {
			const int i = c / (MW / 2), o = c - i * (MW / 2);
			__stcg((uint4*)(ob + (size_t)i * PBB + C::ROWS * 128 + slice * MW * 8 + o * 16), s4);
		}
	}
	const __half2 e1g = __floats2half2_rn(__fdividef(1.f, 1.f + __expf(-__bfloat162float(gv.x))), __fdividef(1.f, 1.f + __expf(-__bfloat162float(gv.y))));
	{
		__shared__ uint32_t s_v;
		if (tid == 0) {
			const int* a = p.cnt + G2_DONE + rg;
			for (int i = 0; i < (1 << 24); ++i) { v = ld_acq(a);  if (fk8m_done(v)) break; if (p.amode) __nanosleep(p.amode); }
			s_v = v;
		}
		__syncthreads();
		v = s_v;
	}
	int old = 0;
	if (T6_PM == 4 && lane == 0) old = atomicAdd(p.cnt + G2_MW + rg, 1);
	if (tid == 0) old = atomicAdd(p.cnt + G2_MW + rg + lane, 1);
	const int nparts = min((int)((v >> 16) & 0x7fffu), MAXS);
	const uint8_t* base = (const uint8_t*)p.ws + (size_t)rg * MAXS * PBB PB1X(+ (size_t)(v >> 31) * pb1h);
	float M = -1e30f, Ls = 0.f, a0 = 0.f, a1 = 0.f;
	{ constexpr int x2p = 0;
	for (int s0 = 0; s0 < nparts; s0 += CH) {
		const int ns = min(CH, nparts - s0);
		uint32_t ov[CH];
		float2 ml = make_float2(-1e30f, 0.f);
		#pragma unroll
		for (int u = 0; u < CH; ++u) ov[u] = u < ns ? t6_ld32(base + (size_t)(s0 + u) * PBB + row * 128 + lane * 4) : 0u;
		uint2 mlu = make_uint2(__float_as_uint(-1e30f), 0u);
		if (lane < ns) mlu = t6_ld64(base + (size_t)(s0 + lane) * PBB + C::ROWS * 128 + row * 8);
		for (int it = 0; it < (1 << 22); ++it) {
			const bool bad = max(max(mlu.x, mlu.y), e2_umax(ov)) == SNT;
			if (!__any_sync(0xffffffff, bad)) break;
			#pragma unroll
			for (int u = 0; u < CH; ++u) if (u < ns && ov[u] == SNT) ov[u] = t6_ld32(base + (size_t)(s0 + u) * PBB + row * 128 + lane * 4);
			if (lane < ns && (mlu.x == SNT || mlu.y == SNT)) mlu = t6_ld64(base + (size_t)(s0 + lane) * PBB + C::ROWS * 128 + row * 8);
		}
		ml = make_float2(__uint_as_float(mlu.x), __uint_as_float(mlu.y));
		int km_ = __float_as_int(ml.x); km_ = km_ >= 0 ? km_ : (km_ ^ 0x7fffffff);
		km_ = __reduce_max_sync(0xffffffff, km_);
		float Mn = __int_as_float(km_ >= 0 ? km_ : (km_ ^ 0x7fffffff));
		Mn = fmaxf(Mn, M);
		const float c = ex2(M - Mn);
		Ls *= c; a0 *= c; a1 *= c; M = Mn;
		const float w = lane < ns ? ml.y * ex2(ml.x - M) : 0.f;
		{
			__shared__ __align__(16) float s_e2w[MW][32];
			s_e2w[warp][lane] = w;
			__syncwarp();
			float b0 = 0.f, b1 = 0.f, d0 = 0.f, d1 = 0.f, la = 0.f, lb = 0.f;
			#pragma unroll
			for (int u0 = 0; u0 < CH; u0 += 4) {
				const float4 w4 = *(const float4*)&s_e2w[warp][u0];
				const float2 o0 = __half22float2(*(const __half2*)&ov[u0]), o1 = __half22float2(*(const __half2*)&ov[u0 + 1]);
				const float2 o2 = __half22float2(*(const __half2*)&ov[u0 + 2]), o3 = __half22float2(*(const __half2*)&ov[u0 + 3]);
				b0 += w4.x * o0.x; b1 += w4.x * o0.y; la += w4.x;
				d0 += w4.y * o1.x; d1 += w4.y * o1.y; lb += w4.y;
				b0 += w4.z * o2.x; b1 += w4.z * o2.y; la += w4.z;
				d0 += w4.w * o3.x; d1 += w4.w * o3.y; lb += w4.w;
			}
			a0 += b0 + d0; a1 += b1 + d1; Ls += la + lb;
			__syncwarp();
		}
	}
	}
	const float inv = Ls > 0.f ? __fdividef(vscale, Ls) : 0.f, x0 = a0 * inv, x1 = a1 * inv;
	float ss = x0 * x0 + x1 * x1;
	#pragma unroll
	for (int o2 = 16; o2; o2 >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o2);
	const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
	const float2 e1gf = __half22float2(e1g);
	const float g0 = e1gf.x, g1 = e1gf.y;
	*(__nv_bfloat162*)(p.out + (size_t)(vb * L + j) * HQ * 64 + qh * 64 + 2 * lane) = __floats2bfloat162_rn(x0 * rs * g0, x1 * rs * g1);
	if (tid == 0) {
		if (old == NSL - 1) { p.cnt[G2_DONE + rg] = 0; p.cnt[G2_NP + rg] = 0; p.cnt[G2_MW + rg] = 0; PB1X(PB1_U2(p.ws, pb1h)[rg] = (uint32_t)nparts | (v & 0x80000000u);) }
	}
}
namespace {
template <int L, int RO = 0, int MWO = 0, int TQK = 0>
void attn_g2_launch(Params p, int B, int HKV, int nc, int msm) {
	using C = G2Cfg<L, RO>;
	static bool init = false;
	if (!init) {
		cudaFuncSetAttribute(g2_kernel<L, RO>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
		init = true;
	}
	static int initm = 0;
	if (msm > initm) { cudaFuncSetAttribute(g2m_kernel<L, MWO>, cudaFuncAttributeMaxDynamicSharedMemorySize, msm); initm = msm; }
	{
		cudaLaunchConfig_t c0 = {};
		c0.gridDim = dim3(nc + (G2_PROP ? B : 0), HKV / 2); c0.blockDim = dim3(384); c0.dynamicSmemBytes = C::SMEM;
		c0.stream = at::cuda::getCurrentCUDAStream();
		cudaLaunchAttribute a0[1];
		a0[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; a0[0].val.programmaticStreamSerializationAllowed = 1;
		c0.attrs = a0; c0.numAttrs = 1;
		cudaError_t e = cudaLaunchKernelEx(&c0, g2_kernel<L, RO>, p); TORCH_CHECK(e == cudaSuccess, "g2_kernel launch: ", cudaGetErrorString(e));
	}
	cudaLaunchConfig_t cfg = {};
	constexpr int MW = MWO ? MWO : (L == 1 ? I3_G2M_W1 : I3_G2M_W8);
	cfg.gridDim = dim3(B * (HKV / 2) * (C::ROWS / MW)); cfg.blockDim = dim3(32 * MW + ((T6_PM == 2 || T6_PM == 3) ? 32 : 0)); cfg.dynamicSmemBytes = msm > 0 ? msm : 0;
	cfg.stream = at::cuda::getCurrentCUDAStream();
	cudaLaunchAttribute at[1];
	at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
	cfg.attrs = at; cfg.numAttrs = 1;
	{ cudaError_t e = cudaLaunchKernelEx(&cfg, g2m_kernel<L, MWO>, p); TORCH_CHECK(e == cudaSuccess, "g2m_kernel launch: ", cudaGetErrorString(e)); }
}
}
void attn_g2(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
						 torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor out,
						 int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page, int64_t nc,
						 double qk_factor, double sm_scale, torch::Tensor dbg, torch::Tensor ws, torch::Tensor cnt,
						 int64_t msm1, int64_t msm8, int64_t mns, int64_t mmode) {
	Params p;
	memset(&p, 0, sizeof(p));
	p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
	p.qkv = (const __nv_bfloat16*)qkv.data_ptr(); p.cache_loc = cache_loc.data_ptr<int64_t>();
	p.kc = (uint8_t*)kc.data_ptr(); p.vc = (uint8_t*)vc.data_ptr();
	p.k_scale = ks.data_ptr<float>(); p.v_scale = vs.data_ptr<float>();
	p.page_table = pt.data_ptr<int>(); p.seq_lens = sl.data_ptr<int>();
	p.inv_freq = nullptr;
	p.out = (__nv_bfloat16*)out.data_ptr(); p.ws = ws.data_ptr<float>(); p.cnt = cnt.data_ptr<int>();
	p.B = B; p.HQ = HQ; p.HKV = HKV; p.page = page; p.window = 0; p.pts = pt.size(1);
	p.qk_factor = qk_factor; p.sm_scale = sm_scale; p.L_ = L; p.minch = 4; p.minch2 = nc;
	p.amode = (int)mns; p.spn = (int)mmode;
	const int jmw1 = (int)((mmode >> 8) & 0xff), jr8b = (int)((mmode >> 16) & 0xff);
	TORCH_CHECK(L == 1 && jmw1 == 0, "kA5 g2: decode (q_len 1) with I3_G2M_W1 merge warps only");
	(void)jr8b; (void)msm8;
	attn_g2_launch<1>(p, B, HKV, nc, (int)msm1);
}
"""
KA5_CPP = """
void attn_g2(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor ks,
             torch::Tensor vs, torch::Tensor pt, torch::Tensor sl, torch::Tensor out,
             int64_t B, int64_t L, int64_t HQ, int64_t HKV, int64_t page, int64_t nc,
             double qk_factor, double sm_scale, torch::Tensor dbg, torch::Tensor ws, torch::Tensor cnt,
             int64_t msm1, int64_t msm8, int64_t mns, int64_t mmode);
"""
_KA5 = {}


def _ka5_mod():
	th = _KA5.get("thread")
	if th is not None and th is not threading.current_thread():
		th.join()
	m = _KA5.get("mod")
	if m is None:
		import hashlib
		import time
		from torch.utils.cpp_extension import load_inline
		t0 = time.time()
		name = "ka5_g2_" + hashlib.md5((KA5_CPP + KA5_CUDA).encode()).hexdigest()[:12] + "_" + KA5_TAG
		m = _KA5["mod"] = load_inline(name, cpp_sources=KA5_CPP, cuda_sources=KA5_CUDA, functions=["attn_g2"],
									  extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-lineinfo'], verbose=False)
		print(f"[kA5] g2 module ready in {time.time() - t0:.0f}s", flush=True)
	return m


def _ka5_ok(cfg):
	hkv = cfg["num_kv_heads"]
	return (not cfg["window"] and cfg["q_len"] == 1 and KA5_MINB <= cfg["batch"] <= KA5_MAXB and hkv % 2 == 0
			and cfg["batch"] * hkv > 4 and cfg["num_q_heads"] == 8 * hkv and cfg["head_dim"] == 64
			and "mod" in _KA5 and not _KA5.get("off") and not _KA5.get("hold")
			and torch.cuda.get_device_capability()[0] == 9)


def _ka5_ws(dev, B, hkv, nc):
	key = ("ws", str(dev), B, hkv, nc)
	w = _KA5.get(key)
	if w is None:
		h = B * (hkv // 2) * 320 * (16 * 136) // 4
		ws = torch.full((2 * h + 64 + B * (hkv // 2) + 64,), -1, dtype=torch.int32, device=dev)
		ws[2 * h:].zero_()
		w = _KA5[key] = ws.view(torch.float32)
	if ("cnt", str(dev)) not in _KA5:
		_KA5[("cnt", str(dev))] = torch.zeros(8192, dtype=torch.int32, device=dev)
		_KA5[("dbg", str(dev))] = torch.empty(0, dtype=torch.float32, device=dev)
	return w, _KA5[("cnt", str(dev))], _KA5[("dbg", str(dev))]


def _ka5_attention(data, qkv):
	cfg = data["config"]
	B, hq, hkv = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"]
	dev = qkv.device
	nc = max(B, 264 * _num_sms7(dev) * 2 // hkv // 132)
	ws, cnt, e = _ka5_ws(dev, B, hkv, nc)
	out = torch.empty((B, 1, hq * 64), dtype=torch.bfloat16, device=dev)
	_ka5_mod().attn_g2(qkv, data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"],
					   data["page_table"], data["seq_lens"], out, B, 1, hq, hkv, cfg["page_size"], nc,
					   cfg["qk_scale_factor"], cfg["sm_scale"], e, ws, cnt, 0, 0, 0, 1 | (24 << 16))
	return out


def _ka5_selftest(st):
	dev = torch.device("cuda")
	g = torch.Generator(device=dev).manual_seed(4245)
	nq = st["qkv"].shape[0]
	bs = sorted({KA5_MINB, min(KA5_MAXB, 32), min(KA5_MAXB, 33)})
	for B, P in [(b, 1) for b in bs] + [(bs[0], 64)]:
		L = 1
		cfg = dict(batch=B, q_len=L, num_q_heads=NUM_Q_HEADS, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM, page_size=P,
				   window=0, rope_theta=0.0, qk_scale_factor=5.4730064863875, sm_scale=0.125)
		seq = torch.randint(300, 5000, (B,), generator=g, device=dev, dtype=torch.int32)
		per = (int(seq.max()) + L + P - 1) // P
		pt = torch.randperm(B * per, generator=g, device=dev).to(torch.int32).view(B, per)
		pos = (seq[:, None].long() + torch.arange(L, device=dev)).view(B, L)
		loc = (torch.gather(pt.long(), 1, pos // P) * P + pos % P).reshape(-1)
		kc = (torch.randn((B * per, P, NUM_KV_HEADS, 64), generator=g, device=dev) * 2).to(torch.float8_e4m3fn)
		vc = (torch.randn((B * per, P, NUM_KV_HEADS, 64), generator=g, device=dev) * 2).to(torch.float8_e4m3fn)
		qkv = (torch.randn(B * L, nq, generator=g, device=dev) * 0.5).to(torch.bfloat16)
		one = torch.ones((), dtype=torch.float32, device=dev)
		outs = []
		for on in (False, True, True):
			_KA5["off"] = not on
			d = {"config": cfg, "seq_lens": seq, "cache_loc": loc, "k_cache": kc.clone(), "v_cache": vc.clone(),
				 "page_table": pt, "k_scale": one, "v_scale": one}
			outs.append(_decode_attention7(d, st, qkv).float())
		_KA5["off"] = False
		torch.cuda.synchronize()
		for o in outs[1:]:
			rel = float((o - outs[0]).norm() / outs[0].norm().clamp_min(1e-6))
			if not rel < 0.05:
				raise RuntimeError(f"g2 vs kee rel L2 {rel:.3e} at B = {B}, page {P}")
		print(f"[kA5] self-test B = {B} page {P}: g2 vs kee rel L2 {rel:.2e}", flush=True)


_WS7 = {}
_PF7 = None
_NUM_SMS7 = {}


def _workspace7(n_rows, device):
	key = str(device)
	ws = _WS7.get(key)
	if ws is None or ws[0].numel() < n_rows * 64:
		n = max(n_rows, 1 << 15)
		ws = tuple(_guarded(t) for t in (
			torch.zeros(n * 64, dtype=torch.float32, device=device),
			torch.zeros(n, dtype=torch.float32, device=device),
			torch.zeros(n, dtype=torch.int32, device=device)))
		_WS7[key] = ws
	return ws


def _num_sms7(device):
	key = str(device)
	if key not in _NUM_SMS7:
		_NUM_SMS7[key] = torch.cuda.get_device_properties(device).multi_processor_count
	return _NUM_SMS7[key]


def _tuned7(B, L, window, pairs, max_pages, P, device):
	reqs = B * pairs
	if L == 8 and window and 16 <= reqs <= 40:
		tiles = max(1, (min(window + L - 1, max_pages * P) + 63) // 64)
		return dict(n_splits=max(1, min(tiles, _num_sms7(device) // reqs)), nc=1, coop=1)
	if L == 1 and not window and reqs == 1:
		return dict(nc=8, coop=1, n_splits=252)
	return None


OKC_FLATCOOP = 1
OKC_PDL = 0
OKC_FLAT1B = 0
OKC_PLAIN8 = 1
OKC_F2 = 0
OKC_S2 = 0
OKC_W0_L1 = 1024
OKC_W0_PR = 1024
OKC_W0_L8 = 1135


def _plan7(B, pairs, L, window, max_pages, P, device):
	sms = _num_sms7(device)
	target = 2 * sms
	if not window and 1 < B <= 512:
		ft = sms if (L == 8 and OKC_F2 and torch.cuda.get_device_capability(device)[0] >= 9) else target
		return dict(n_splits=max(1, ft // pairs), flat=1, cs=0, ncl=1, nc=1)
	keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
	tiles = max(1, (keys_max + 63) // 64)
	reqs = B * pairs
	if L == 8 and OKC_S2 and torch.cuda.get_device_capability(device)[0] >= 9:
		target = sms
	if not window:
		if L == 1 and B == 1 and OKC_FLAT1B:
			return dict(n_splits=max(1, ((target * 21) // 22) // pairs), flat=1, cs=0, ncl=1, nc=4)
		if L == 8:
			n = max(1, min(tiles, ((target * 21) // 22) // reqs))
			return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 8)))
		n = max(1, min(tiles, target // reqs))
		return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 4)), coop=0)
	if L == 1 and reqs < 24:
		n = max(1, min(tiles, target // reqs))
		return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
	if L == 8 and reqs < 16 and OKC_PLAIN8:
		n = max(1, min(tiles, target // reqs))
		return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
	if L == 8 and reqs >= 16 and OKC_PLAIN8:
		n = max(1, min(tiles, (target if reqs >= 24 else sms) // reqs))
		return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
	if reqs >= 24:
		n = max(1, min(tiles, target // reqs))
		return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
	cs = 16
	limit = 2 * sms if L == 1 else sms
	if L == 8 and target == sms:
		limit = (sms * 15) // 16
	while cs > 4 and reqs * cs > limit:
		cs //= 2
	ncl = 1
	while cs * ncl > tiles and ncl > 1:
		ncl -= 1
	while cs * ncl > tiles and cs > 4:
		cs //= 2
	if cs * ncl > tiles or cs < 4:
		n = max(1, min(tiles, target // reqs))
		return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=max(1, min(n, 4)))
	return dict(n_splits=cs * ncl, flat=0, cs=cs, ncl=ncl, nc=max(1, min(ncl, 4)))


_CL7 = {}


def _cluster_bufs7(n_ctas, L, device):
	key = str(device)
	need = n_ctas * (L * 16 * 64 + 1024)
	cur = _CL7.get(key)
	if cur is None or cur[0].numel() < need or cur[1].numel() < n_ctas:
		cur = tuple(_guarded(t) for t in (
			torch.zeros(max(need, 1 << 20), dtype=torch.float32, device=device),
			torch.zeros(max(n_ctas, 1 << 12), dtype=torch.int32, device=device)))
		_CL7[key] = cur
	return cur


MOE_CUDA_SRC = None
MOE_CPP_SRC = r"""
#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
std::vector<int64_t> okc_attrs();
"""
_MOE = None
_MOE_B4 = None


_MOE_TINY = None
_MOE_TINY2 = None
_MOE_MID = None
MOE_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1")
MOE_TINY_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_EPI4=0", "-DOKC_FAST1=2", "-DOKC_L2H=1", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1", "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2", "-DOKC_R8BD=1", "-DOKC_WSH=4", "-DOKC_R11S=1", "-DOKC_R12C=1")
MOE_TINY_MAX_M = 4
MOE_TINY2_DEFINES = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=1', '-DOKC_FINPF=1', "-DOKC_R8BD=1", "-DOKC_WSH=4", "-DOKC_R11S=1", "-DOKC_R12C=1")
MOE_TINY2_MAX_M = 8
MOE_MID_DEFINES = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_SPLIT=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=2', '-DOKC_FINPF=1', "-DOKC_R8BD=1", "-DOKC_WSH=4")
MOE_MID_MAX_M = 16


_MA_PRMT_SCALES = True
_MA_SFX_IF_PRMT = ("-DOKC_PRMTSC=1",)


def _ma_scales_prmt_exact(*sfs):
	for sf in sfs:
		b = sf.contiguous().view(torch.uint8)
		if bool(((b < 0x08) | (b > 0x7E)).any()):
			return False
	return True


MOE_HAS_PDL = True


SC6_WGS = True
_MA_SC6W = False
_MA_SFX = ()


_MA_EXTS = {}
_MA_ALT_SRCS = {}
_MA_MAIN_NS = 3
_MA_PDL = False


def _ma_ext(defines=None):
	raise RuntimeError("kM1p whole26: kee's MoE sources are removed; every token count runs lead26's builds")
	defines = tuple(MOE_DEFINES if defines is None else defines)
	if _MA_SC6W and "-DOKC_WGS=1" in defines and "-DOKC_SC6W=1" not in defines and "-DOKC_SC6OFF=1" not in defines:
		defines = defines + ("-DOKC_SC6W=1",)
	if DQ7 and "-DOKC_DQ7=1" not in defines:
		defines = defines + ("-DOKC_DQ7=1",)
	if defines not in _MA_EXTS:
		src = MOE_CUDA_SRC
		defs = [d for d in defines if not d.startswith("@")]
		for d in defines:
			if d.startswith("@"):
				src = _MA_ALT_SRCS[d[1:]]
		if src is None:
			raise RuntimeError(f"kM1p: no MoE source for {defines}: kee's MAIN is removed (T >= 17 runs the MoE campaign's MAIN)")
		major, minor = torch.cuda.get_device_capability()
		arch = f"{major}{minor}" + ("a" if major == 9 else "")
		tag = "_".join(d.replace("=", "").replace("-D", "").replace("@", "src").lower() for d in defines) or "main"
		import hashlib as _native_build_hash
		source_tag = _native_build_hash.md5((MOE_CPP_SRC + src + repr((defines, _MA_MAIN_NS))).encode()).hexdigest()[:16]
		_MA_EXTS[defines] = load_inline(
			name=(f"glue_moe_{source_tag}_sm{arch}_S2r") + "_S2r",
			cpp_sources=MOE_CPP_SRC,
			cuda_sources=src,
			functions=["okc_run", "okc_set_pdl"] + (["okc_attrs"] if "okc_attrs" in src else []),
			extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo",
							   *([] if any(d.startswith("-DOKC_NS=") for d in defs) else [f"-DOKC_NS={_MA_MAIN_NS if major >= 9 else 1}"]),
							   f"-DOKC_FNST={4 if major >= 9 else 3}",
							   *([] if any(d.startswith("-DOKC_NSF=") for d in defs) else [f"-DOKC_NSF={3 if major >= 9 else 1}"]), *defs],
			verbose=False,
		)
		_MA_EXTS[defines].okc_set_pdl(1 if _MA_PDL else 0)
	return _MA_EXTS[defines]


def _moe_build(defines):
	ext = _ma_ext(tuple(defines) + tuple(_MA_SFX))
	if MOE_HAS_PDL:
		ext.okc_set_pdl(0)
	return ext


def _moe(M=None):
	global _MOE, _MOE_TINY, _MOE_TINY2, _MOE_MID, _MOE_B4
	if M is not None and MOE_TINY_DEFINES and M <= MOE_TINY_MAX_M:
		if _MOE_TINY is None:
			_MOE_TINY = _moe_build(MOE_TINY_DEFINES)
		return _MOE_TINY
	if M is not None and _moe_tiny2_ok() and M <= MOE_TINY2_MAX_M:
		if _MOE_TINY2 is None:
			_MOE_TINY2 = _moe_build(MOE_TINY2_DEFINES)
		return _MOE_TINY2
	if M is not None and MOE_MID_DEFINES and M <= MOE_MID_MAX_M:
		if _MOE_MID is None:
			_MOE_MID = _moe_build(MOE_MID_DEFINES)
		return _MOE_MID
	if (M is not None and 16 < M <= 32 and "_main_defines" in globals()
			and tuple(_main_defines(_MA_SFX)) == tuple(MOE_DEFINES)):
		if _MOE_B4 is None:
			_MOE_B4 = _moe_build(tuple(MOE_DEFINES) + ("-DOKC_B4FIN=1",))
		return _MOE_B4
	if _MOE is None:
		_MOE = _moe_build(_main_defines(_MA_SFX) if "_main_defines" in globals() else MOE_DEFINES)
	return _MOE


def _moe_mid():
	global _MOE_MID
	if MOE_MID_DEFINES and _MOE_MID is None:
		_MOE_MID = _moe_build(MOE_MID_DEFINES)
	return _MOE_MID


def _moe_tiny2_ok():
	return bool(MOE_TINY2_DEFINES) and (bool(_MA_SFX) or "-DOKC_WGS=1" not in tuple(MOE_TINY2_DEFINES))


def _moe_tiny2():
	global _MOE_TINY2
	if _moe_tiny2_ok() and _MOE_TINY2 is None:
		_MOE_TINY2 = _moe_build(MOE_TINY2_DEFINES)
	return _MOE_TINY2


def _moe_tiny():
	global _MOE_TINY
	if MOE_TINY_DEFINES and _MOE_TINY is None:
		_MOE_TINY = _moe_build(MOE_TINY_DEFINES)
	return _MOE_TINY


_REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]


DQ7 = True


def _stored_pos():
	pos = {}
	for R in range(4):
		for up in range(2):
			outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
			for b, o in outb.items():
				if DQ7:
					d = (0, 28, 22, 18 if b == 2 else 26)[R]
				elif R == 0:
					d = 0
				elif R == 1:
					d = 6
				elif R == 2:
					d = 10
				else:
					d = 4 if b == 0 else 28
				pos[(R, up, b)] = (o + d) % 32
	assert sorted(pos.values()) == list(range(32))
	return pos


_POS = _stored_pos()


def _pack_codes(codes, rows):
	c = codes.index_select(0, rows)
	R = c.shape[0]
	nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, -1)
	nb = R // 16
	n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4)
	n = n.permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)
	word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
	for Rg, (h, j0) in enumerate(_REG_HJ):
		for up in range(2):
			code = n[..., h, j0 + up]
			for b in range(4):
				word |= ((code >> b) & 1) << _POS[(Rg, up, b)]
	word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
	return word.contiguous().view(-1)


def _pack_scales(sf, rows):
	s = sf.view(torch.uint8).index_select(0, rows)
	R = s.shape[0]
	nb = R // 16
	s = s.view(nb, 2, 8, 8, 8, 4)
	s = s.permute(0, 3, 2, 5, 4, 1)
	return s.contiguous().view(-1)


def _sc6_ok(*sfs):
	for sf in sfs:
		b = sf.contiguous().view(torch.uint8)
		if bool(((b < 0x40) | (b > 0x7F)).any()):
			return False
	return True


def _sc6_unit(s):
	nblk = s.shape[0]
	v = s.view(nblk, 8, 32, 16).to(torch.int32) - 0x40
	assert int(v.min()) >= 0 and int(v.max()) <= 63
	planes = [torch.stack([(v[..., 4 * w + n] << 2) | ((v[..., 12 + n] >> (2 * w)) & 3) for n in range(4)], -1).to(torch.uint8) for w in range(3)]
	return torch.stack(planes, 1).reshape(nblk, 3072).contiguous()


def _sc6_wgs(s):
	lead = s.shape[:-1]
	v = s.view(*lead, 128, 8).to(torch.int32) - 0x40
	assert int(v.min()) >= 0 and int(v.max()) <= 63
	v6, v7 = v[..., 6], v[..., 7]
	piece = [(v6 >> 0) & 3, (v6 >> 2) & 3, (v6 >> 4) & 3, v7 & 3, (v7 >> 2) & 3, (v7 >> 4) & 3]
	wb = torch.stack([(v[..., n] << 2) | piece[n] for n in range(4)], -1).to(torch.uint8)
	hb = torch.stack([(v[..., 4 + n] << 2) | piece[4 + n] for n in range(2)], -1).to(torch.uint8)
	return torch.cat([wb.reshape(*lead, 512), hb.reshape(*lead, 256)], -1).contiguous()



def _fat_order(codes, scales):
	nub = codes.numel() // (16 * 8 * 8 * 32 * 4)
	c = codes.view(nub, 16, 8, 2, 4, 32, 4).permute(0, 2, 3, 1, 4, 5, 6).contiguous()
	c = c.view(torch.uint8).view(nub, 16, 32768)
	s = scales.view(nub, 16, 8, 32, 2, 4, 2).permute(0, 2, 4, 1, 3, 5, 6).contiguous().view(nub, 16, 4096)
	return torch.cat([c, s], dim=2).contiguous().view(-1)


def _unit_order(codes, scales):
	nblk = codes.numel() // (8 * 8 * 32 * 4)
	c = codes.contiguous().view(torch.uint8).view(nblk, 32768)
	s = scales.contiguous().view(nblk, 4096)
	return torch.cat([c, s], dim=1).contiguous().view(-1)


def _pack_codes_nat(codes, rows):
	c = codes.index_select(0, rows)
	R = c.shape[0]
	nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, -1)
	nb = R // 16
	n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)
	n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
	word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
	for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
		for up in range(2):
			code = n[..., h, q, up]
			for b in range(4):
				word |= ((code >> b) & 1) << _POS[(Rg, up, b)]
	word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
	return word.contiguous().view(-1)


def _kperm_src():
	p = torch.arange(256)
	s, c = p >> 4, p & 15
	lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
	k = 16 * (4 * t + j) + 4 * lg + i
	assert sorted(k.tolist()) == list(range(256))
	return k


def _kperm_codes(codes):
	R, K = codes.shape[0], codes.shape[1] * 2
	nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)
	nib = nib.index_select(2, _kperm_src().to(codes.device)).reshape(R, K // 2, 2)
	return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _kperm_rows(rowsA):
	r = rowsA.view(-1, 2, 8)
	gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
	P = torch.arange(gate.numel(), device=rowsA.device)
	cm = (P >> 8) * 256 + _kperm_src().to(rowsA.device)[P & 255]
	return torch.stack((gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1).reshape(-1)


def _wgs_copy(codes, sf, rows, sc6=False):
	wn = _pack_codes_nat(_kperm_codes(codes), rows)
	R = rows.numel()
	nb, nub = R // 16, R // 256
	w = wn.view(nb, 8, 8, 8, 4, 4)
	w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
	w = w.view(nub, 4, 4, 16, 4, 4, 32)
	w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
	cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
	s = sf.view(torch.uint8).index_select(0, rows)
	s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)
	s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
	if sc6:
		s = _sc6_wgs(s)
	return torch.cat([cb, s], dim=3).contiguous().view(-1)


MAIN_FALLBACK_DEFINES = ("-DOKC_CPF=0", "-DOKC_CPFF=0", "-DOKC_DYNK=7", "-DOKC_EARLYN=2", "-DOKC_EPI4=0", "-DOKC_FCOSTB=35",
						 "-DOKC_FCOSTBB=36", "-DOKC_FINCOL=0", "-DOKC_FPF=5")


def _main_defines(sfx):
	if not sfx and "-DOKC_WGS=1" in tuple(MOE_DEFINES):
		return MAIN_FALLBACK_DEFINES
	return MOE_DEFINES


def _wgs_on():
	return False


bfp__SK2_DELAY = int(os.environ.get("SK2_DELAY_ESC", "0"))


bfp_CUDA_SRC = r"""
#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>


__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}

__device__ __forceinline__ uint32_t lop3_sel(uint32_t a, uint32_t b, uint32_t c) {
  // c ? b : a, bitwise
  uint32_t d;
  asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

// Decode 8 weights: low bytes of weights 0..3 in lw0, 4..7 in lw1, codes in nw
// (low nibble of byte b -> weight b, high nibble -> weight 4+b; code = s<<3 | o).
// Output: 4 bf16x2 registers r[0..3] = (w0,w1) (w2,w3) (w4,w5) (w6,w7).
__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {
  uint32_t ha = lop3_sel(nw & 0x07070707u, nw << 4, 0x80808080u) + base4;
  uint32_t hb = lop3_sel((nw >> 4) & 0x07070707u, nw, 0x80808080u) + base4;
  r[0] = prmt(lw0, ha, 0x5140);
  r[1] = prmt(lw0, ha, 0x7362);
  r[2] = prmt(lw1, hb, 0x5140);
  r[3] = prmt(lw1, hb, 0x7362);
}

template <typename T> __device__ __forceinline__ T cvt_out(float v);
template <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

// Weights, uncompressed (COMP=0): [num_rg][S][32 lanes][16 B] A fragments, S = Kp / 16.
// Weights, compressed (COMP=1): [num_rg][S/4 units][3 parts][32 lanes][16 B]: parts 0,1 = low
//   bytes of the lane's 32 weights of 4 k-steps, part 2 = their 32 codes.
// x: [M][Kx] bf16.  Weight column k uses x column (k % Kx) (router hi|lo concat).
// CTA (rb, sp): row groups rb*RG .. +RG, k range [sp*Kc, (sp+1)*Kc).
// Warp w: row group rb*RG + w / WS, k sub-range (w % WS).
// D: prefetch depth in loads of 16 B per lane (k-steps if !COMP, unit parts if COMP).
@@MBAR@@
// cross-CTA spins are bounded (POD.md Oct 26 17:50) in the measured-free form (attention v298, POD.md 18:31): count
// polls, no timer read per poll, and past 2^24 polls call an out-of-line trap (keeps the hot path's codegen unchanged)
__device__ __noinline__ void okc_spin_trap() { asm volatile("trap;"); }
__device__ __forceinline__ void okc_spin_ge(const int* p, int target, int ns) {
  for (unsigned it = 0;; ++it) {
    if (*((volatile const int*)p) - target >= 0) return;
    if (ns > 0) __nanosleep(ns);
    if (it >= (1u << 24)) okc_spin_trap();
  }
}
@@BODY@@
"""

bfp_MBAR_HELPERS = r"""
// ------------------------------------------------------------------ mbarrier / bulk copy helpers
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  while (!mbar_test(bar, parity)) {}
}
// wait with a suspend-time hint: the warp sleeps in hardware until the phase completes instead of re-polling
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity), "r"(0x989680u) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(bytes) : "memory");
}
// L2 policies (v86y = v86r + bf16_proj v131's hints): weight streams are read once per call -> evict_first; x tiles
// are re-read by every CTA -> evict_last
__device__ __forceinline__ uint64_t l2_pol_ef() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t l2_pol_el() {
  uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(l2_pol_ef()) : "memory");
}
// wait on a local mbarrier whose phase another CTA of the cluster completes (acquire at cluster scope)
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
  uint32_t ok = 0;
  do {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
                 " selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  } while (!ok);
}

"""

bfp_WG_HELPERS = r"""
// ---------------------------------------------------------------- wgmma helpers (sm_90a)
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }


// smem matrix descriptor: K-major, 128B swizzle, SBO = 1024 B (8 rows x 128 B)
__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;                 // LBO (ignored for swizzled K-major)
  d |= (uint64_t)(1024 >> 4) << 32;       // SBO
  d |= (uint64_t)1 << 62;                 // 128B swizzle
  return d;
}


"""


def bfp_wgmma_defs(bns):
	out = []
	for bn in bns:
		nacc = bn // 2
		regs = ", ".join(f"%{i}" for i in range(nacc))
		a0 = nacc
		cons = ", ".join(f'"+f"(d[{i}])' for i in range(nacc))
		pi = a0 + 5
		out.append(f"""
template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == {bn}>::type
wgmma_bn(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {{
  asm volatile("{{\\n"
      ".reg .pred p;\\n"
      "setp.ne.b32 p, %{pi}, 0;\\n"
      "wgmma.mma_async.sync.aligned.m64n{bn}k16.f32.bf16.bf16 "
      "{{{regs}}}, {{%{a0}, %{a0+1}, %{a0+2}, %{a0+3}}}, %{a0+4}, p, 1, 1, 0;\\n"
      "}}\\n"
      : {cons}
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1));
}}""")
	return "\n".join(out)


bfp_TMA_SRC = r"""
// Weights: per-warp contiguous layout, uncompressed [nrg][S][32][16B], compressed [nrg][S/4][3][32][16B].
// One stage = KS k-steps (uncompressed) or KS/4 units (compressed) for every consumer warp.
// Warps 0..NW-1 consume, warp NW produces (one elected lane issues bulk copies on sm_90;
// on sm_80 all 32 producer lanes issue 16-byte cp.async and arrive with cp.async.mbarrier.arrive).
template <int MT, int RG, int WS, int KS, int NSTAGE, bool COMP, bool HL, bool WGM, typename OutT>
__global__ void __launch_bounds__((RG * WS + 1) * 32, 1)
skinny_tma_kernel(const uint4* __restrict__ Wp, const __nv_bfloat16* __restrict__ x,
                  OutT* __restrict__ out, float* __restrict__ ws, int* __restrict__ counters,
                  const int2* __restrict__ ptab, int pmax, uint32_t base4,
                  int M, int N, int Kp, int Kx, int splits, int nrg, int dist, int dg) {
  // dg (diagnostics only, 0 in production): 1 = skip epilogue, 2 = also skip x / escape-table loads,
  // 3 = also skip all compute (pure weight streaming through the pipeline)
  constexpr int NW = RG * WS;
  constexpr int NC = NW * 32;                       // consumer threads
  constexpr int TOK = MT * 8;
  constexpr int TOKP = TOK + 1;  // padded red row (bank-conflict-free epilogue reads)
  // bytes per warp per stage (HL: router hi and lo tiles of the same k-step back to back)
  constexpr int CHUNK = COMP ? (KS / 4) * 1536 : KS * 512 * (HL ? 2 : 1);
  constexpr int SLOT = NW * CHUNK;
  extern __shared__ __align__(128) unsigned char smem_raw[];
  // layout: [bars: full NSTAGE, empty NSTAGE, xbar XP (pad 256)] [ring NSTAGE*SLOT] [x rows M*XS*2 + zero row] [red]
  constexpr int XP = 4;
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t full0 = sb, empty0 = sb + NSTAGE * 8, xbar0 = sb + 2 * NSTAGE * 8;
  const uint32_t ring = sb + 256;
  const int Kc = Kp / splits;
  const int XS = Kc + 8;
  // WGM: x as 128B-swizzled K-major tiles [Kc/64][TOK rows][128 B] (wgmma B operand), 1024-aligned
  const size_t x_off = WGM ? (size_t)((((sb + 256u + (uint32_t)(NSTAGE * SLOT)) + 1023u) & ~1023u) - sb)
                           : (size_t)256 + NSTAGE * SLOT;   // WGM: absolute shared address 1024-aligned
  const size_t x_bytes = WGM ? (size_t)Kc * TOK * 2 : (((size_t)M * XS * 2 + 16 + 15) & ~(size_t)15);
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem_raw + x_off);
  float* red = reinterpret_cast<float*>(smem_raw + x_off + x_bytes);
  int2* ptab_s = reinterpret_cast<int2*>(red + NW * 16 * TOKP + ((NW * 16 * TOKP) & 1));

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int rb = blockIdx.x;
  const int sp = blockIdx.y;
  const int k0 = sp * Kc;
  const int S = Kp >> 4;
  const int NS = Kc / (16 * WS);       // k-steps per consumer warp
  const int nst = NS / KS;              // stages
  // WS == 1: stream is [rb][stage over all K][warp][chunk] (shared with the wide kernel); else [cta][stage][warp][chunk]
  const char* wsrc = reinterpret_cast<const char*>(Wp) +
      (WS == 1 ? ((size_t)blockIdx.x * (S / KS) + (size_t)blockIdx.y * nst) : (size_t)(blockIdx.y * gridDim.x + blockIdx.x) * nst) * SLOT;

  if (threadIdx.x == 0) {
    for (int i = 0; i < NSTAGE; ++i) {
      mbar_init(full0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, NW);
    }
    for (int i = 0; i < XP; ++i) mbar_init(xbar0 + 8 * i, NC);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // first stages go out right away (no wait for the CTA barrier)
    for (int st = 0; st < NSTAGE && st < nst; ++st) {
      mbar_expect_tx(full0 + 8 * st, SLOT);
      bulk_g2s(ring + st * SLOT, wsrc + (size_t)st * SLOT, SLOT, full0 + 8 * st);
    }
  }
  if (!WGM && threadIdx.x < 4) reinterpret_cast<uint32_t*>(xs + M * XS)[threadIdx.x] = 0u;  // zero row
  __syncthreads();

  if (warp == NW) {
    // ---------------- producer: this CTA's weight stream is contiguous
    const int st0 = NSTAGE < nst ? NSTAGE : nst;   // already issued by thread 0
    for (int st = st0; st < nst; ++st) {
      const int slot = st % NSTAGE;
      if (st >= NSTAGE) mbar_wait(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
      const uint32_t dst = ring + slot * SLOT;
      const char* src = wsrc + (size_t)st * SLOT;
      if (lane == 0) {
        mbar_expect_tx(full0 + 8 * slot, SLOT);
        bulk_g2s(dst, src, SLOT, full0 + 8 * slot);
      }
    }
    return;
  }

  // ---------------- consumers
  const int rg = rb * RG + warp % RG;   // warps of a warpgroup: 4 consecutive row groups, same k range
  const int wsub = warp / RG;
  if (threadIdx.x == 0 && splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + rb));
  if (COMP && dg < 2) {
    // this CTA's exact-correction entries -> smem (tracked by x part 0's mbarrier below)
    const int cta = blockIdx.y * gridDim.x + blockIdx.x;
    const char* src = reinterpret_cast<const char*>(ptab + (size_t)cta * pmax);
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(ptab_s);
    for (int i = threadIdx.x; i < pmax / 2; i += NC)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst + i * 16), "l"(src + i * 16) : "memory");
  }
  // x chunk in XP parts, each completion tracked by its own mbarrier (no CTA-wide wait)
  if (dg < 2) {
    const int kx0 = k0 % Kx;
    const int pch = Kc / 8 / XP;  // 16-byte chunks per token row per part
    const uint32_t xs_s = (uint32_t)__cvta_generic_to_shared(xs);
    for (int p = 0; p < XP; ++p) {
      if constexpr (WGM) {
        for (int idx = threadIdx.x; idx < TOK * pch; idx += NC) {
          int t = idx / pch, c = p * pch + (idx - t * pch);   // c: 16-byte chunk index along k
          const uint32_t dst = xs_s + (uint32_t)((((c >> 3) * TOK + t) << 7) + ((((c & 7) ^ (t & 7))) << 4));
          const __nv_bfloat16* src = x + (size_t)(t < M ? t : 0) * Kx + kx0 + c * 8;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(t < M ? 16 : 0) : "memory");
        }
      } else {
        for (int idx = threadIdx.x; idx < M * pch; idx += NC) {
          int t = idx / pch, c = p * pch + (idx - t * pch);
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::
                       "r"(xs_s + (uint32_t)((t * XS + c * 8) * 2)), "l"(x + (size_t)t * Kx + kx0 + c * 8) : "memory");
        }
      }
      asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(xbar0 + 8 * p) : "memory");
    }
  }
  int xp_ready = -1;
  const int kpart = Kc / XP;  // k per part

  float acc[MT][4];
#pragma unroll
  for (int j = 0; j < MT; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  float wacc[WGM ? TOK / 2 : 1];
#pragma unroll
  for (int q = 0; q < (WGM ? TOK / 2 : 1); ++q) wacc[q] = 0.f;
  uint32_t afrag[2][4];

  const uint32_t xs_base = (uint32_t)__cvta_generic_to_shared(xs);
  const int lrow = lane & 7, lmat = lane >> 3;
  const int kw0 = wsub * NS * 16;
  const uint32_t zero_row = xs_base + (uint32_t)(M * XS * 2);
  uint32_t xs_row[MT];
  uint32_t xs_adv[MT];
#pragma unroll
  for (int j = 0; j < MT; ++j) {
    const int t = j * 8 + lrow;
    xs_row[j] = t < M ? xs_base + (uint32_t)((t * XS + kw0 + lmat * 8) * 2) : zero_row;
    xs_adv[j] = t < M ? 32u : 0u;   // bytes per k-step pair... per k-step: 32 B
  }

  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    {
      const int need = (kw0 + (st + 1) * KS * 16 - 1) / kpart;  // x part holding this stage's last k
      if (need > xp_ready && dg < 2) {
        mbar_wait(xbar0 + 8 * need, 0);
        xp_ready = need;
        if constexpr (WGM) fence_async_smem();   // cp.async (generic proxy) writes -> wgmma (async proxy) reads
      }
    }
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    // pull this warp's stage data into registers, then hand the slot back to the producer at once
    constexpr int NL = CHUNK / 512;  // 16-byte loads per lane per stage
    uint4 wr[NL];
    {
      const uint32_t src = ring + slot * SLOT + warp * CHUNK + lane * 16;
#pragma unroll
      for (int q = 0; q < NL; ++q)
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wr[q].x), "=r"(wr[q].y), "=r"(wr[q].z), "=r"(wr[q].w) : "r"(src + q * 512));
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + 8 * slot);
    if (dg == 3) {
      if (wr[0].x == 0x9e3779b9u && wr[NL - 1].w == 0x7f4a7c15u) acc[0][0] += 1.f;   // keep the loads
      continue;
    }
    if constexpr (!COMP && HL) {
#pragma unroll
      for (int j2 = 0; j2 < KS; j2 += 2) {
        const uint4 h0 = wr[2 * j2], l0 = wr[2 * j2 + 1], h1 = wr[2 * j2 + 2], l1 = wr[2 * j2 + 3];
        const int s = st * KS + j2;
        uint32_t b[MT][4];
#pragma unroll
        for (int j = 0; j < MT; ++j)
          ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)s, b[j][0], b[j][1], b[j][2], b[j][3]);
#pragma unroll
        for (int j = 0; j < MT; ++j) {
          mma_bf16(acc[j], h0.x, h0.y, h0.z, h0.w, b[j][0], b[j][1]);
          mma_bf16(acc[j], l0.x, l0.y, l0.z, l0.w, b[j][0], b[j][1]);
          mma_bf16(acc[j], h1.x, h1.y, h1.z, h1.w, b[j][2], b[j][3]);
          mma_bf16(acc[j], l1.x, l1.y, l1.z, l1.w, b[j][2], b[j][3]);
        }
      }
    } else if constexpr (!COMP) {
#pragma unroll
      for (int j2 = 0; j2 < KS; j2 += 2) {
        const uint4 a0 = wr[j2], a1 = wr[j2 + 1];
        const int s = st * KS + j2;
        uint32_t b[MT][4];
#pragma unroll
        for (int j = 0; j < MT; ++j)
          ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)s, b[j][0], b[j][1], b[j][2], b[j][3]);
#pragma unroll
        for (int j = 0; j < MT; ++j) {
          mma_bf16(acc[j], a0.x, a0.y, a0.z, a0.w, b[j][0], b[j][1]);
          mma_bf16(acc[j], a1.x, a1.y, a1.z, a1.w, b[j][2], b[j][3]);
        }
      }
    } else if constexpr (WGM) {
#pragma unroll
      for (int u = 0; u < KS / 4; ++u) {
        const uint4 L0 = wr[3 * u], L1 = wr[3 * u + 1], C = wr[3 * u + 2];
        const int kl = kw0 + (st * KS + u * 4) * 16;   // local k of this unit's first k-step (multiple of 64)
        const uint32_t xt = xs_base + (uint32_t)((kl >> 6) * TOK * 128);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint32_t* af = afrag[j & 1];
          decode8(j < 2 ? (j == 0 ? L0.x : L0.z) : (j == 2 ? L1.x : L1.z),
                  j < 2 ? (j == 0 ? L0.y : L0.w) : (j == 2 ? L1.y : L1.w),
                  j == 0 ? C.x : j == 1 ? C.y : j == 2 ? C.z : C.w, base4, af);
#pragma unroll
          for (int q = 0; q < TOK / 2; ++q) asm volatile("" : "+f"(wacc[q]) :: "memory");
          wg_fence();
          wgmma_bn<TOK>(wacc, af[0], af[1], af[2], af[3], make_desc_sw128(xt + j * 32));
          wg_commit();
          wg_wait<1>();   // the wgmma that used afrag[(j+1)&1] is done -> it can be overwritten next step
#pragma unroll
          for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(afrag[0][q]), "+r"(afrag[1][q]) :: "memory");
        }
      }
    } else {
#pragma unroll
      for (int u = 0; u < KS / 4; ++u) {
        const uint4 L0 = wr[3 * u], L1 = wr[3 * u + 1], C = wr[3 * u + 2];
        uint32_t a[16];
        decode8(L0.x, L0.y, C.x, base4, a + 0);
        decode8(L0.z, L0.w, C.y, base4, a + 4);
        decode8(L1.x, L1.y, C.z, base4, a + 8);
        decode8(L1.z, L1.w, C.w, base4, a + 12);
        const int s = st * KS + u * 4;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint32_t b[MT][4];
#pragma unroll
          for (int j = 0; j < MT; ++j)
            ldsm_x4(xs_row[j] + xs_adv[j] * (uint32_t)(s + 2 * h), b[j][0], b[j][1], b[j][2], b[j][3]);
#pragma unroll
          for (int j = 0; j < MT; ++j) {
            const uint32_t* a0 = a + 8 * h;
            mma_bf16(acc[j], a0[0], a0[1], a0[2], a0[3], b[j][0], b[j][1]);
            mma_bf16(acc[j], a0[4], a0[5], a0[6], a0[7], b[j][2], b[j][3]);
          }
        }
      }
    }
  }
  if constexpr (WGM) {
    wg_wait<0>();
#pragma unroll
    for (int q = 0; q < TOK / 2; ++q) asm volatile("" : "+f"(wacc[q]) :: "memory");
  }

  if constexpr (WGM) {
#pragma unroll
    for (int j = 0; j < MT; ++j) { acc[j][0] = wacc[4 * j]; acc[j][1] = wacc[4 * j + 1]; acc[j][2] = wacc[4 * j + 2]; acc[j][3] = wacc[4 * j + 3]; }
  }
  if (dg >= 1) {
    if (acc[0][0] == 1.2345e-30f) out[threadIdx.x] = cvt_out<OutT>(acc[0][1]);
    return;   // (the producer warp has already returned)
  }
  // per-warp partials -> shared memory: red[w][row16][TOK]
  {
    const int g = lane >> 2, t = lane & 3;
    float* r = red + warp * 16 * TOKP;
#pragma unroll
    for (int j = 0; j < MT; ++j) {
      r[g * TOKP + j * 8 + 2 * t] = acc[j][0];
      r[g * TOKP + j * 8 + 2 * t + 1] = acc[j][1];
      r[(g + 8) * TOKP + j * 8 + 2 * t] = acc[j][2];
      r[(g + 8) * TOKP + j * 8 + 2 * t + 1] = acc[j][3];
    }
  }
  if constexpr (COMP) {
    // all x parts and the patch table are in smem; apply exact corrections in parallel (smem atomics)
    mbar_wait(xbar0 + 8 * (XP - 1), 0);
    named_bar(1, NC);
    const int cnt = ptab_s[0].x;
    for (int p = 1 + warp; p <= cnt; p += NW) {
      const int2 e = ptab_s[p];
      const int rl = e.x >> 16, kl = e.x & 0xFFFF;
      const float d = __int_as_float(e.y);
      float* r = red + ((rl >> 4) * 16 + (rl & 15)) * TOKP;   // warp (wsub 0, row group rl/16)
      for (int t = lane; t < M; t += 32) {
        float xv;
        if constexpr (WGM) {   // swizzled K-major tiles [Kc/64][TOK][128 B]
          const int c = kl >> 3;
          xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
              reinterpret_cast<const unsigned char*>(xs) + (((c >> 3) * TOK + t) << 7) + (((c & 7) ^ (t & 7)) << 4) + (kl & 7) * 2));
        } else {
          xv = __bfloat162float(xs[t * XS + kl]);
        }
        atomicAdd(r + t, xv * d);
      }
    }
  }
  named_bar(1, NC);
  const int rows = RG * 16;
  const int row0 = rb * rows;
  if (splits == 1) {
    for (int idx = threadIdx.x; idx < rows * M; idx += NC) {
      int t = idx / rows, rr = idx - t * rows;
      int grp = rr >> 4, r16 = rr & 15;
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < WS; ++w) v += red[((w * RG + grp) * 16 + r16) * TOKP + t];
      out[(size_t)t * N + row0 + rr] = cvt_out<OutT>(v);
    }
    return;
  }
  for (int idx = threadIdx.x; idx < rows * M; idx += NC) {
    int t = idx / rows, rr = idx - t * rows;
    int grp = rr >> 4, r16 = rr & 15;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < WS; ++w) v += red[((w * RG + grp) * 16 + r16) * TOKP + t];
    __stcg(ws + ((size_t)sp * M + t) * N + row0 + rr, v);
  }
  __threadfence();
  named_bar(1, NC);
  // dist: all `splits` CTAs of this row block are co-resident (grid fits the GPU at once): monotonic-counter
  // barrier, then each reduces its own slice of the row block.  Otherwise the last-arriving CTA reduces all.
  // Counters only ever increase (both modes), so the modes can share them.
  __shared__ int s_last;
  if (threadIdx.x == 0) {
    const int old = atomicAdd(counters + rb, 1);
    s_last = (old % splits) == splits - 1;
    if (dist) {
      const int target = (old / splits + 1) * splits;
      okc_spin_ge(counters + rb, target, 20);
    }
  }
  named_bar(1, NC);
  if (dist || s_last) {
  __threadfence();
  {
    const int r4n = rows / 4;
    const int nch = M * r4n;
    const int c_lo = dist ? (int)(((long long)sp * nch) / splits) : 0;
    const int c_hi = dist ? (int)(((long long)(sp + 1) * nch) / splits) : nch;
    for (int c0 = c_lo + threadIdx.x; c0 < c_hi; c0 += 2 * NC) {
      float4 acc4[2];
      int tt[2], rr[2];
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int c = c0 + u * NC;
        tt[u] = c / r4n; rr[u] = (c - tt[u] * r4n) * 4;
        acc4[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      for (int q = 0; q < splits; q += 4) {
        float4 v[2][4];
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int qq = 0; qq < 4; ++qq) {
            v[u][qq] = make_float4(0.f, 0.f, 0.f, 0.f);
            if (c0 + u * NC < c_hi && q + qq < splits)
              v[u][qq] = __ldcg(reinterpret_cast<const float4*>(ws + ((size_t)(q + qq) * M + tt[u]) * N + row0 + rr[u]));
          }
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int qq = 0; qq < 4; ++qq) {
            acc4[u].x += v[u][qq].x; acc4[u].y += v[u][qq].y; acc4[u].z += v[u][qq].z; acc4[u].w += v[u][qq].w;
          }
      }
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        if (c0 + u * NC < c_hi) {
          OutT* o = out + (size_t)tt[u] * N + row0 + rr[u];
          o[0] = cvt_out<OutT>(acc4[u].x); o[1] = cvt_out<OutT>(acc4[u].y);
          o[2] = cvt_out<OutT>(acc4[u].z); o[3] = cvt_out<OutT>(acc4[u].w);
        }
      }
    }
  }
  }  // dist || s_last
}

template <int MT, int RG, int WS, int KS, int NSTAGE, bool COMP, bool HL, bool WGM, typename OutT>
static void launch_tma(const at::Tensor& Wp, const at::Tensor& x, at::Tensor& out,
                       at::Tensor& ws, at::Tensor& counters, const at::Tensor& ptab, int64_t pmax,
                       int64_t base4, int M, int N, int Kp, int Kx, int splits, int nrg, int dg) {
  constexpr int NW = RG * WS;
  constexpr int CHUNK = COMP ? (KS / 4) * 1536 : KS * 512 * (HL ? 2 : 1);
  int Kc = Kp / splits;
  size_t x_bytes = WGM ? (size_t)Kc * MT * 8 * 2 + 1024 : (((size_t)M * (Kc + 8) * 2 + 16 + 15) & ~(size_t)15);
  size_t smem = 256 + (size_t)NSTAGE * NW * CHUNK + x_bytes + (size_t)NW * 16 * (MT * 8 + 1) * 4 + 8 + (size_t)pmax * 8;
  auto kern = skinny_tma_kernel<MT, RG, WS, KS, NSTAGE, COMP, HL, WGM, OutT>;
  static bool attr_done = false;
  if (!attr_done) {
    int dev = 0, optin = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);
    attr_done = true;
  }
  dim3 grid(N / (RG * 16), splits);
  int dev = 0, nsm = 0, per_sm = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, (NW + 1) * 32, smem);
  const int dist = (int)(grid.x * grid.y) <= per_sm * nsm ? 1 : 0;
  kern<<<grid, (NW + 1) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4*>(Wp.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<OutT*>(out.data_ptr()), ws.data_ptr<float>(), counters.data_ptr<int>(),
      reinterpret_cast<const int2*>(ptab.data_ptr()), (int)pmax, (uint32_t)base4,
      M, N, Kp, Kx, splits, nrg, dist, dg);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void @@TMA_NAME@@(at::Tensor Wp, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor counters,
                at::Tensor ptab, int64_t pmax, int64_t base4,
                int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t mt, int64_t rg, int64_t wsn,
                int64_t comp, int64_t nrg, int64_t ks, int64_t dg) {
  bool out_f32 = out.scalar_type() == at::kFloat;
  @@TMA_DISPATCH@@
  TORCH_CHECK(false, "skinny_tma: no config");
}
"""

bfp_MAP_SRC = r"""
#include <cudaTypedefs.h>
#include <cstring>
__device__ __forceinline__ void tma_load_2d_pol(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4}], [%2], %5;"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_load_2d_ef(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_ef());
}
__device__ __forceinline__ void tma_load_2d_el(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  tma_load_2d_pol(dst, map, bar, c0, c1, l2_pol_el());
}
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;"
               :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(l2_pol_el()) : "memory");
}
static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* p = nullptr;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
    TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled not found");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
  }
  return fn;
}

// x [M, K] bf16 as 3-D {64 (k in unit), M (token), K/64 (unit)}: one TMA brings `units` tiles of [rows x 128 B]
static CUtensorMap make_map_x3d(const void* ptr, uint64_t m, uint64_t k, uint32_t box_rows, uint32_t units) {
  CUtensorMap mp;
  cuuint64_t dims[3] = {64, m, k / 64};
  cuuint64_t strides[2] = {k * 2, 128};
  cuuint32_t box[3] = {64, box_rows, units};
  cuuint32_t estr[3] = {1, 1, 1};
  CUresult r = get_encode()(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (3d) failed: ", (int)r);
  return mp;
}

static CUtensorMap make_map_2d(const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
  CUtensorMap m;
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {cols * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = get_encode()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                            CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
  return m;
}

"""

bfp_GEMM_SRC = r"""

@@WGMMA_SS_DEFS@@

template <int NWG, int BN, int STAGES, bool AS, typename OutT>
__global__ void __launch_bounds__(NWG * 128 + 128, 1)
gemm90_kernel(const __grid_constant__ CUtensorMap mapA, const __grid_constant__ CUtensorMap mapB,
              const uint8_t* __restrict__ Wst,
              OutT* __restrict__ out, float* __restrict__ ws, int* __restrict__ counters,
              int M, int N, int Kp, int Kx, int splits) {
  constexpr int BM = NWG * 64;
  constexpr int A_BYTES = BM * 128;       // BM rows x 64 bf16
  constexpr int B_BYTES = BN * 128;       // BN rows x 64 bf16
  constexpr int ST_BYTES = A_BYTES + B_BYTES;
  constexpr int NACC = BN / 2;
  constexpr int NT = NWG * 128;           // consumer threads
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  const uint32_t bars = sbase + STAGES * ST_BYTES;          // full[STAGES], empty[STAGES]
  const uint32_t full0 = bars, empty0 = bars + 8 * STAGES;

  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int rb = blockIdx.x, sp = blockIdx.y;
  const int nkb_all = Kp >> 6;
  const int kb0 = (int)(((long long)sp * nkb_all) / splits);
  const int kb1 = (int)(((long long)(sp + 1) * nkb_all) / splits);
  const int nkb = kb1 - kb0;

  if (tid == 0) {
    for (int i = 0; i < STAGES; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + rb));
  }
  __syncthreads();

  if (warp >= NWG * 4) {
    // ---------------- producer warp (one lane)
    if (warp == NWG * 4 && lane == 0) {
      asm volatile("prefetch.tensormap [%0];" :: "l"(&mapA) : "memory");
      asm volatile("prefetch.tensormap [%0];" :: "l"(&mapB) : "memory");
      for (int i = 0; i < nkb; ++i) {
        const int slot = i % STAGES;
        if (i >= STAGES) mbar_wait(empty0 + 8 * slot, ((i / STAGES) - 1) & 1);
        mbar_expect_tx(full0 + 8 * slot, ST_BYTES);
        const int kg = (kb0 + i) * 64;
        if constexpr (AS)   // A tile pre-swizzled and contiguous: [rb][kb][BM x 128 B]
          bulk_g2s(sbase + slot * ST_BYTES, Wst + ((size_t)rb * nkb_all + kb0 + i) * A_BYTES, A_BYTES, full0 + 8 * slot);
        else
          tma_load_2d_ef(sbase + slot * ST_BYTES, &mapA, full0 + 8 * slot, kg, rb * BM);
        tma_load_2d_el(sbase + slot * ST_BYTES + A_BYTES, &mapB, full0 + 8 * slot, kg % Kx, 0);
      }
    }
    return;
  }

  // ---------------- consumers
  const int wg = warp >> 2;
  float acc[NACC];
#pragma unroll
  for (int i = 0; i < NACC; ++i) acc[i] = 0.f;

  for (int i = 0; i < nkb; ++i) {
    const int slot = i % STAGES;
    mbar_wait(full0 + 8 * slot, (i / STAGES) & 1);
    const uint32_t a_st = sbase + slot * ST_BYTES + wg * (64 * 128);
    const uint32_t b_st = sbase + slot * ST_BYTES + A_BYTES;
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    wg_fence();
#pragma unroll
    for (int j = 0; j < 4; ++j)
      wgmma_ss<BN>(acc, make_desc_sw128(a_st + j * 32), make_desc_sw128(b_st + j * 32));
    wg_commit();
    // release the previous stage once its wgmmas are done (keep one group in flight)
    wg_wait<1>();
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    if (i > 0 && (tid & 127) == 0) mbar_arrive(empty0 + 8 * ((i - 1) % STAGES));
  }
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");

  const int g = lane >> 2, t4 = lane & 3;
  const int row_w = rb * BM + (warp & 3) * 16 + wg * 64;
  if (splits == 1) {
#pragma unroll
    for (int j = 0; j < BN / 8; ++j) {
      const int t0 = 8 * j + 2 * t4;
      if (t0 < M) {
        out[(size_t)t0 * N + row_w + g] = cvt_out<OutT>(acc[4 * j]);
        out[(size_t)t0 * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 2]);
      }
      if (t0 + 1 < M) {
        out[(size_t)(t0 + 1) * N + row_w + g] = cvt_out<OutT>(acc[4 * j + 1]);
        out[(size_t)(t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 3]);
      }
    }
    return;
  }
  {
    float4* wsp = reinterpret_cast<float4*>(ws) + (size_t)(rb * splits + sp) * (NACC / 4) * NT;
#pragma unroll
    for (int j = 0; j < NACC / 4; ++j)
      __stcg(wsp + j * NT + tid, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
  }
  __threadfence();
  named_bar(1, NT);
  if (tid == 0) {
    int old = atomicAdd(counters + rb, 1);
    int target = (old / splits + 1) * splits;
    okc_spin_ge(counters + rb, target, 32);
  }
  named_bar(1, NT);
  __threadfence();
  const int j0 = (int)(((long long)sp * (NACC / 4)) / splits);
  const int j1 = (int)(((long long)(sp + 1) * (NACC / 4)) / splits);
  const float4* base = reinterpret_cast<const float4*>(ws) + (size_t)rb * splits * (NACC / 4) * NT;
  for (int j = j0; j < j1; ++j) {
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    int q = 0;
    for (; q + 4 <= splits; q += 4) {
      float4 v0 = __ldcg(base + ((size_t)(q + 0) * (NACC / 4) + j) * NT + tid);
      float4 v1 = __ldcg(base + ((size_t)(q + 1) * (NACC / 4) + j) * NT + tid);
      float4 v2 = __ldcg(base + ((size_t)(q + 2) * (NACC / 4) + j) * NT + tid);
      float4 v3 = __ldcg(base + ((size_t)(q + 3) * (NACC / 4) + j) * NT + tid);
      s.x += v0.x + v1.x + v2.x + v3.x; s.y += v0.y + v1.y + v2.y + v3.y;
      s.z += v0.z + v1.z + v2.z + v3.z; s.w += v0.w + v1.w + v2.w + v3.w;
    }
    for (; q < splits; ++q) {
      float4 v = __ldcg(base + ((size_t)q * (NACC / 4) + j) * NT + tid);
      s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    const int t0 = 8 * j + 2 * t4;
    if (t0 < M) {
      out[(size_t)t0 * N + row_w + g] = cvt_out<OutT>(s.x);
      out[(size_t)t0 * N + row_w + g + 8] = cvt_out<OutT>(s.z);
    }
    if (t0 + 1 < M) {
      out[(size_t)(t0 + 1) * N + row_w + g] = cvt_out<OutT>(s.y);
      out[(size_t)(t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(s.w);
    }
  }
}

template <int NWG, int BN, int STAGES, bool AS, typename OutT>
static void launch_gemm90(const at::Tensor& W, const at::Tensor& Wst, const at::Tensor& x, at::Tensor& out, at::Tensor& ws,
                          at::Tensor& counters, int M, int N, int Kp, int Kx, int splits) {
  constexpr int BM = NWG * 64;
  size_t smem = 1024 + (size_t)STAGES * (BM * 128 + BN * 128) + 16 * STAGES + 64;
  auto kern = gemm90_kernel<NWG, BN, STAGES, AS, OutT>;
  static bool attr_done = false;
  if (!attr_done) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    attr_done = true;
  }
  CUtensorMap mA = make_map_2d(W.data_ptr(), (uint64_t)W.size(0), (uint64_t)W.size(1), BM);
  CUtensorMap mB = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)Kx, BN);
  dim3 grid(N / BM, splits);
  kern<<<grid, NWG * 128 + 128, smem, at::cuda::getCurrentCUDAStream()>>>(
      mA, mB, reinterpret_cast<const uint8_t*>(Wst.data_ptr()),
      reinterpret_cast<OutT*>(out.data_ptr()), ws.data_ptr<float>(), counters.data_ptr<int>(),
      M, N, Kp, Kx, splits);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gemm90(at::Tensor W, at::Tensor Wst, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor counters,
            int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t nwg, int64_t bn, int64_t as) {
  bool out_f32 = out.scalar_type() == at::kFloat;
  @@GEMM_DISPATCH@@
  TORCH_CHECK(false, "gemm90: no config");
}
"""


bfp_SK2_SRC = r"""

#define SK2_WAIT(bar, par) mbar_wait_sleep((bar), (par))
// PDL (programmatic dependent launch) for the sk2 launches: 0 = off (plain launches); N > 0 = launch with programmatic
// stream serialization and issue the first N weight stages before griddepcontrol.wait (set by sk2_set_pdl)
static int g_sk2_pdl = 0;
void sk2_set_pdl(int64_t n) { g_sk2_pdl = (int)n; }
#define SK2_DIAG 0
// ============================================================================ sk2 (m <= 32): swapped operands
// A = x tile (16 tokens x 16 k; ldmatrix from the TMA-loaded, 128B-swizzled tile), B = weights (8 rows x 16 k),
// decoded to registers from the 12-bit stream (BF16 hi + lo for the router).  Each CTA owns R rows over the whole
// K: no cross-CTA reduction.  Warps split the CTA's rows (NWR x NT n8 tiles) and, inside every stage, K (WSK).
// A stage = UPS 64-k units: x tiles [UPS][TOKR rows x 128 B] (TMA, rows >= M zero-filled) + this CTA's weights.
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool PK, bool FUSE>
__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
           const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,
           const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K, int dg,
           unsigned long long* __restrict__ dbg, const uint8_t* __restrict__ Wsr, float* __restrict__ outr,
           float* __restrict__ part, int* __restrict__ rcnt, int pdl) {
  const int dgv = SK2_DIAG ? dg : 0;   // diagnostics (dg) compiled out of production builds
  auto gtime = []() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; };
  const unsigned other_cta = CL > 1 ? 1u : gridDim.x / 2;
  const bool trace = (dgv & 32) && dbg != nullptr && (blockIdx.x == 0 || blockIdx.x == other_cta);
  unsigned long long* tr = trace ? dbg + (blockIdx.x == 0 ? 0 : 4096) : nullptr;
  const unsigned long long t_start = (dgv & 32) ? gtime() : 0ull;
  if (trace && threadIdx.x == 0) tr[0] = t_start;
  constexpr int NW = NWR * WSK;
  constexpr int NC = NW * 32;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XT = TOKR * 128;
  constexpr int XBY = UPS * XT;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  // partial sums [warp][token][RP] (rows fastest, padded): 64-bit stores in, 128-bit loads out
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);   // >= R, = 8 (mod 32): conflict-free 64-bit stores
  constexpr int CP = R + 1;                         // corr[token][CP]: odd stride, conflict-free per-token updates
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * SST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
  // corrections, one copy per escape warp: [NESC][TOKS tokens][CP]; escape warps take turns on the stages
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
  float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
  constexpr int CSZ = (TOKS * CP + 3) & ~3;
  float* peer = corr + NESC * CSZ;                       // [CL-1][WSK][TOKS][RP]: ranks > 0 per-warp sums
  int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0));   // [pmax]: escapes
  const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax);   // 128 B of zeros (x rows >= M)
  // m <= 8: the x box has exactly M rows per 64-k unit (packed, M*128 B per unit; no zero rows moved)
  // PK (M < TOKR, or TOKR == 8): packed x, exactly M rows per 64-k unit (no out-of-bounds TMA rows; rows >= M
  // read zrow); else the full TOKR-row tile with compile-time addressing
  const int Mb = PK ? M : TOKR;
  const uint32_t XU = (uint32_t)Mb * 128u;
  const uint32_t XBYr = UPS * XU;
  float* red = reinterpret_cast<float*>(gbase);   // reuses the ring once every stage is consumed

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // CL = 2: a cluster of two CTAs shares a row block; each streams one half of K, rank 1 hands its sums to rank 0
  const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int tst = K / (UPS * 64);                      // stages over all of K
  const int gs0 = (crank * tst) / CL;                  // this CTA's first stage (uneven split for CL = 3)
  const int nst = ((crank + 1) * tst) / CL - gs0;      // and its stage count
  // stage-major weight stream: [stage][row block][...] (at any moment all CTAs read one contiguous region)
  const uint8_t* wsrc = Ws + (size_t)cta * WBY;
  const size_t wstride = (size_t)(gridDim.x / CL) * WBY;
  // FUSE (pooler + router in one launch): after its pooler stages every CTA streams one router piece: 8 router rows
  // (tile rt = cta / 4) over one quarter of K (rq = cta % 4), from the router's own stage-major hi|lo stream
  // ([16 stages][32 tiles][8 warps][2048 B]); 4 more stages through the same ring
  constexpr int NSTR = FUSE ? 4 : 0;
  constexpr int WBYR = NW * 2048;
  static_assert(!FUSE || (COMP && CL == 1 && UPW == 1 && UPS == 8 && WBYR <= WBY), "sk2 fused: pooler-like config only");
  const int rt = cta >> 2, rq = cta & 3;
  const uint8_t* wsr = FUSE ? Wsr + (size_t)rt * WBYR : nullptr;
  const int nstt = nst + NSTR;
  // PCX: pdl bits 0-3 = P (pre-wait stages), 4-8 = d0 and 9-13 = g (pacing, units of 448 cycles)
  const long long pcx_d0 = (long long)((pdl >> 4) & 31) * 448, pcx_g = (long long)((pdl >> 9) & 31) * 448;
  const int pcx_e = (pdl >> 14) & 7;
  // stages issued by the prologue: 1, or under PDL up to pdl (CL == 1 only; never past this CTA's own stages)
  const int P = (CL == 1 && pdl > 0) ? min(pdl & 15, min(NSTAGE, nst)) : 1;

  if (tid == 0) {
    // stage 0 first of all (the first bytes' latency is the ramp of the whole kernel): the weight copy needs only
    // its barrier; the tensor map prefetch goes out before it so the x box follows right behind. In a real cluster
    // (CL > 1) a cluster-scope release issued AFTER a copy is in flight waits for it (~0.7 us): there every barrier
    // is initialized and fenced before the first copy.
    asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
    mbar_init(full0, 1);
    if constexpr (CL == 1)   // PDL: the first P stages' weights go out before the wait; their barriers first
      for (int i = 1; i < P; ++i) mbar_init(full0 + 8 * i, 1);
    if constexpr (CL > 1) {
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
      mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      if (crank == 0) mbar_expect_tx(qbar, (CL - 1) * NC * MT * NT * 16);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // weights never depend on the previous kernel: under PDL (pdl > 0) they stream while it finishes; x (its output)
    // only after griddepcontrol.wait (a no-op when the launch has no programmatic dependency)
    const long long pcx_t0 = clock64();
    for (int st = 0; st < P; ++st) {
      const long long pcx_tg = st < pcx_e ? 0 : pcx_d0 + (long long)(st - pcx_e) * pcx_g;   // PCX pacing: stage st goes out pcx_tg cycles after entry
      if (pcx_tg > 0) { while (clock64() - pcx_t0 < pcx_tg) { } }
      mbar_expect_tx(full0 + 8 * st, ((dgv & 4) ? 0 : XBYr) + WBY);
      bulk_g2s(sbase + st * SST + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * st);
    }
    if constexpr (CL == 1) {
      // PCX hoist: every barrier init and the escape-table copy go out BEFORE the wait (they need nothing from the
      // previous kernel); after the wait thread 0 only issues the x tiles, the producer lane the refills
      if (COMP) {
        mbar_init(pbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        mbar_expect_tx(pbar, pmax * 8);
        bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
      }
      mbar_init(empty0, NW + (COMP ? NESC : 0));
      for (int i = 1; i < NSTAGE; ++i) {
        if (i >= P) mbar_init(full0 + 8 * i, 1);
        mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0));
      }
      if (!COMP) mbar_init(pbar, 1);
      mbar_init(cbar, 32 * NESC);
      mbar_init(qbar, 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    } else {
      if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
      if (!(dgv & 4))
        for (int st = 0; st < P; ++st) tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, (gs0 + st) * UPS);
      if (COMP) {
        mbar_expect_tx(pbar, pmax * 8);
        bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
      }
    }
  }
  if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
  // local barriers are all this CTA needs to start streaming; the cluster barrier (rank 0's qbar initialized before
  // ranks > 0 send into it) is only arrived at here and waited on right before the remote stores
  __syncthreads();
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");   // every thread: x and the outputs are ours from here
  if constexpr (CL == 1) {   // PCX hoist: the x tiles of the pre-issued stages, right after the wait
    if (tid == 0 && !(dgv & 4))
      for (int st = 0; st < P; ++st) tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, (gs0 + st) * UPS);
  }
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // inits fenced above

  if (warp == NW) {
    // producer warp: lane 0 refills the ring
    if (lane == 0) {
      for (int st = P; st < nstt; ++st) {
        const int slot = st % NSTAGE;
        if (st >= NSTAGE) SK2_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
        if (trace) tr[16 + 3 * st] = gtime();
        const uint32_t s0 = sbase + slot * SST;
        if (!FUSE || st < nst) {
          mbar_expect_tx(full0 + 8 * slot, ((dgv & 4) ? 0 : XBYr) + WBY);
          bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
          if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
        } else {   // router piece: global router stage rq * 4 + j of tile rt
          const int gsr = rq * NSTR + (st - nst);
          mbar_expect_tx(full0 + 8 * slot, XBYr + WBYR);
          bulk_g2s(s0 + XBY, wsr + (size_t)gsr * (32 * WBYR), WBYR, full0 + 8 * slot);
          tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, gsr * UPS);
        }
      }
      if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // last weight stage issued
    }
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }
  if (warp >= NW + 1) {
    // NESC escape warps take turns on the stages (each has NESC stage-times per stage): exact corrections for the
    // escapes, read from the x tiles of the ring as each stage lands (the table is in k order); lane t owns token t,
    // so corr[t][row] accumulates with no atomics; each warp has its own copy
    const int ew = warp - (NW + 1);
    if (COMP) {
      float* cr = corr + ew * CSZ;
      for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
      mbar_wait_sleep(pbar, 0);
      const int cnt = ptab_s[0].x;
      constexpr int KST = UPS * 64;
      int pe = 1;
      for (int st = 0; st < nstt; ++st) {
        const int slot = st % NSTAGE;
        if (FUSE && st >= nst) {   // router stages: nothing to correct, only the slot hand-back (in order, as below)
          SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
          __syncwarp();
          if (lane == 0) mbar_arrive(empty0 + 8 * slot);   // every escape warp hands every stage back
          continue;
        }
        const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;
        // Every escape warp observes every stage, in order, works only on its own (st % NESC == ew), and hands EVERY
        // stage back (the empty barriers count NW + NESC arrivals). The producer therefore never refills a slot
        // before every escape warp has seen the stage it held, so no warp can find its slot two phases ahead (a
        // parity wait that aliases and wedges the ring: astra review 2B, reproduced with a delayed escape warp).
        SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
        if ((st % NESC) != ew) {   // another warp's stage: skip its escapes, hand the slot back
          while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;
          __syncwarp();
          if (lane == 0) mbar_arrive(empty0 + 8 * slot);
          continue;
        }
        const unsigned char* xs = gbase + slot * SST;
        while (pe <= cnt) {
          const int2 e = ptab_s[pe];
          const int kk = e.x & 0xFFFF;
          if (kk >= kend) break;
          if (lane < M && kk >= kbeg) {
            const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63;
            const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(
                xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * Mb + lane) & 7)) << 4) + (kc & 7) * 2);
            cr[lane * CP + (e.x >> 16)] += __int_as_float(e.y) * __bfloat162float(v);
          }
          ++pe;
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
    }
    mbar_arrive(cbar);
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }

  // ---------------- consumers
  const int wr = warp / WSK, wk = warp % WSK;
  const int g = lane >> 2, t4 = lane & 3;
  const int q = lane >> 3;
  const int chi = q >> 1;
  int trow[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) trow[mt] = TOKR >= 16 ? mt * 16 + (lane & 7) + 8 * (q & 1) : (lane & 7);
  float acc[NACC][MT][NT][4];
#pragma unroll
  for (int c = 0; c < NACC; ++c)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;

  for (int st = 0; st < nst; ++st) {
    const int slot = st % NSTAGE;
    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
    if (trace && warp == 0 && lane == 0) tr[16 + 3 * st + 1] = gtime();
    const uint32_t s0 = sbase + slot * SST;
    if (dgv & 2) { __syncwarp(); if (lane == 0) mbar_arrive(empty0 + 8 * slot); continue; }
#pragma unroll
    for (int uu = 0; uu < UPW; ++uu) {
      const int ui = wk * UPW + uu;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;
      // 1) every shared-memory load of this unit first (weights of all tiles, x fragments of all 4 k-steps)
      uint4 lw[NT];
      uint2 cw[NT];
      uint32_t b[NT][8];
      uint32_t bl[HL ? NT : 1][8];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if constexpr (COMP) {
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(wb + nt * TU + lane * 16));
          asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x), "=r"(cw[nt].y) : "r"(wb + nt * TU + 512 + lane * 8));
        } else {
          const uint32_t a0 = wb + nt * TU + lane * 32;
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][0]), "=r"(b[nt][1]), "=r"(b[nt][2]), "=r"(b[nt][3]) : "r"(a0));
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][4]), "=r"(b[nt][5]), "=r"(b[nt][6]), "=r"(b[nt][7]) : "r"(a0 + 16));
          if constexpr (HL) {
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][0]), "=r"(bl[nt][1]), "=r"(bl[nt][2]), "=r"(bl[nt][3]) : "r"(a0 + 1024));
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][4]), "=r"(bl[nt][5]), "=r"(bl[nt][6]), "=r"(bl[nt][7]) : "r"(a0 + 1040));
          }
        }
      }
      uint32_t a[4][MT][4];
      if (dgv & 16) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) a[j][mt][0] = a[j][mt][1] = a[j][mt][2] = a[j][mt][3] = 0x3f803f80u;
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            ldsm_x4((PK && trow[mt] >= M) ? zrow
                        : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
                    a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      }
      // the stage's shared memory is in registers now: hand the slot back before decoding and multiplying
      if (UPW == 1 && uu == 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(empty0 + 8 * slot);
      }
      // 2) decode
      if constexpr (COMP) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
          decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
        }
      }
      // 3) tensor-core work: independent accumulators per k-step
      if (dgv & 8) {   // diagnostic: replace the tensor-core instructions by ALU work
        const int nh = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            if (j < nh) mma_bf16(acc[j % NACC][0][nt], a[j][0][0], a[j][0][1], a[j][0][2], a[j][0][3], b[nt][2 * j], b[nt][2 * j + 1]);
            else acc[j % NACC][0][nt][0] += __uint_as_float((b[nt][2 * j] ^ b[nt][2 * j + 1]) & a[j][0][0] & 0x007fffffu);
          }
        continue;
      }
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            constexpr int HM = HL ? 2 : 1;
            mma_bf16(acc[((uu * 4 + j) * HM) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], b[nt][2 * j], b[nt][2 * j + 1]);
            if constexpr (HL)
              mma_bf16(acc[((uu * 4 + j) * HM + 1) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], bl[nt][2 * j], bl[nt][2 * j + 1]);
          }
    }
    if (UPW > 1) {
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * slot);
    }
    if (trace && warp == 0 && lane == 0) tr[16 + 3 * st + 2] = gtime();
  }
  if (pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // the next kernel may start its prologue
  if constexpr (FUSE) {
    // router piece: 8 rows (one tile) over 4 stages of 8 units; hi and lo BF16 tiles into two FP32 accumulators
    float accr[2][MT][4];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) accr[h][mt][0] = accr[h][mt][1] = accr[h][mt][2] = accr[h][mt][3] = 0.f;
    for (int st = nst; st < nstt; ++st) {
      const int slot = st % NSTAGE;
      mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
      const uint32_t s0 = sbase + slot * SST;
      const int ui = wk;
      const uint32_t xt = s0 + ui * XU;
      const uint32_t a0 = s0 + XBY + warp * 2048 + lane * 32;
      uint32_t bh[8], bo[8];
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bh[0]), "=r"(bh[1]), "=r"(bh[2]), "=r"(bh[3]) : "r"(a0));
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bh[4]), "=r"(bh[5]), "=r"(bh[6]), "=r"(bh[7]) : "r"(a0 + 16));
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bo[0]), "=r"(bo[1]), "=r"(bo[2]), "=r"(bo[3]) : "r"(a0 + 1024));
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bo[4]), "=r"(bo[5]), "=r"(bo[6]), "=r"(bo[7]) : "r"(a0 + 1040));
      uint32_t a[4][MT][4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          ldsm_x4((PK && trow[mt] >= M) ? zrow
                      : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
                  a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * slot);
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma_bf16(accr[0][mt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], bh[2 * j], bh[2 * j + 1]);
          mma_bf16(accr[1][mt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], bo[2 * j], bo[2 * j + 1]);
        }
    }
    // k-warp reduction of the 8 x TOKS piece through the (now idle) ring: redr[wk][tok][8]
    if constexpr (COMP) mbar_wait(cbar, 0);   // the escape warps are done with the ring too
    named_bar(1, NC);
    float* redr = reinterpret_cast<float*>(gbase);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int row = 2 * t4, tok = mt * 16 + g;
      redr[(wk * TOKS + tok) * 8 + row] = accr[0][mt][0] + accr[1][mt][0];
      redr[(wk * TOKS + tok) * 8 + row + 1] = accr[0][mt][1] + accr[1][mt][1];
      redr[(wk * TOKS + tok + 8) * 8 + row] = accr[0][mt][2] + accr[1][mt][2];
      redr[(wk * TOKS + tok + 8) * 8 + row + 1] = accr[0][mt][3] + accr[1][mt][3];
    }
    named_bar(1, NC);
    // this CTA's quarter-K partial -> part[rt][rq][TOKS][8]; the last of the 4 quarters (release/acquire counter)
    // adds them in quarter order (deterministic) and writes the router output
    float* pp = part + ((size_t)rt * 4 + rq) * 32 * 8;
    for (int i = tid; i < TOKS * 8; i += NC) {
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < WSK; ++w) v += redr[(w * TOKS + (i >> 3)) * 8 + (i & 7)];
      __stcg(pp + i, v);
    }
    named_bar(1, NC);
    __shared__ int s_rlast;
    if (tid == 0) {
      int old;
      asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(rcnt + rt) : "memory");
      s_rlast = (old & 3) == 3;
      if (s_rlast) asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
    named_bar(1, NC);
    if (s_rlast) {
      const float* pr = part + (size_t)rt * 4 * 32 * 8;
      for (int i = tid; i < M * 8; i += NC) {
        const float v = __ldcg(pr + i) + __ldcg(pr + 256 + i) + __ldcg(pr + 512 + i) + __ldcg(pr + 768 + i);
        outr[(size_t)(i >> 3) * 256 + rt * 8 + (i & 7)] = v;
      }
    }
    named_bar(1, NC);   // the ring (redr) is reused by the pooler epilogue below
  }
  if (trace && lane == 0) tr[1 + warp] = gtime();   // per consumer warp: main loop done

  // ---------------- epilogue: K-warps reduce through shared memory (the ring is free now)
  if (dgv & 1) {
    if (acc[0][0][0][0] == 1.2345e-30f) out[tid] = cvt_out<OutT>(acc[NACC - 1][0][0][1]);
    return;
  }
  if constexpr (COMP) mbar_wait(cbar, 0);   // the escape warp reads the ring's x tiles until it is done
  if (CL > 1 && crank > 0) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // rank 0's qbar is initialized
    // ranks > 0: every accumulator goes straight into rank 0's peer buffer (slot crank - 1) by st.async
    // (completes rank 0's qbar transaction count; no fence, no wait), escape corrections folded into k-warp 0's
    const uint32_t peer_l = (uint32_t)__cvta_generic_to_shared(peer + (crank - 1) * WSK * TOKS * RP);
    uint32_t peer_r, qbar_r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(peer_r) : "r"(peer_l));
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(qbar_r) : "r"(qbar));
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int row = (wr * NT + nt) * 8 + 2 * t4;
        const int tok = mt * 16 + g;
        float v[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          v[e] = acc[0][mt][nt][e];
#pragma unroll
          for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];
        }
        if (COMP && wk == 0) {
          v[0] += corr[tok * CP + row];
          v[1] += corr[tok * CP + row + 1];
          if (tok + 8 < 32) {
            v[2] += corr[(tok + 8) * CP + row];
            v[3] += corr[(tok + 8) * CP + row + 1];
          }
        }
        const uint32_t a0 = peer_r + (uint32_t)(((wk * TOKS + tok) * RP + row) * 4);
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                     :: "r"(a0), "r"(__float_as_uint(v[0])), "r"(__float_as_uint(v[1])), "r"(qbar_r) : "memory");
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
                     :: "r"(a0 + 8 * RP * 4), "r"(__float_as_uint(v[2])), "r"(__float_as_uint(v[3])), "r"(qbar_r) : "memory");
      }
    if (trace && tid == 0) tr[15] = gtime();
    return;
  }
  named_bar(1, NC);
  if (trace && tid == 0) tr[9] = gtime();
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int row = (wr * NT + nt) * 8 + 2 * t4;
      const int tok = mt * 16 + g;
      float* r0 = red + (wk * TOKS + tok) * RP + row;
      float v[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        v[e] = acc[0][mt][nt][e];
#pragma unroll
        for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];
      }
      if (trace && mt == 0 && nt == 0) {
        asm volatile("" :: "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]));
        if (tid == 0) tr[12] = gtime();
      }
      *reinterpret_cast<float2*>(r0) = make_float2(v[0], v[1]);
      *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(v[2], v[3]);
    }
  if (trace && tid == 0) tr[11] = gtime();
  named_bar(1, NC);
  if (trace && tid == 0) tr[10] = gtime();
  if (trace && tid == 0) tr[13] = gtime();
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    mbar_wait_cluster(qbar, 0);
  }
  if (trace && tid == 0) tr[14] = gtime();
  constexpr int R4 = R / 4;
  for (int idx = tid; idx < R4 * M; idx += NC) {
    const int tt = idx / R4, row = (idx - tt * R4) * 4;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (COMP) {
#pragma unroll
      for (int c = 0; c < NESC; ++c) {
        v.x += corr[c * CSZ + tt * CP + row];
        v.y += corr[c * CSZ + tt * CP + row + 1];
        v.z += corr[c * CSZ + tt * CP + row + 2];
        v.w += corr[c * CSZ + tt * CP + row + 3];
      }
    }
#pragma unroll
    for (int w = 0; w < WSK; ++w) {
      const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
      v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
#pragma unroll
      for (int c = 0; c < CL - 1; ++c) {
        const float4 q = *reinterpret_cast<const float4*>(peer + ((c * WSK + w) * TOKS + tt) * RP + row);
        v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
      }
    }
    OutT* o = out + (size_t)tt * N + cta * R + row;
    if constexpr (sizeof(OutT) == 4) {
      *reinterpret_cast<float4*>(o) = v;
    } else {
      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
      uint2 pk;
      pk.x = *reinterpret_cast<uint32_t*>(&lo);
      pk.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(o) = pk;
    }
  }
  if (trace && tid == 0) tr[15] = gtime();
  if ((dgv & 32) && dbg != nullptr && tid == 0) {   // every CTA: SM id, start and end time
    unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    dbg[8192 + 3 * cta] = smid; dbg[8192 + 3 * cta + 1] = t_start; dbg[8192 + 3 * cta + 2] = gtime();
  }
}

template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
          bool FUSE = false>
static void launch_sk2(const at::Tensor& Ws, const at::Tensor& x, at::Tensor& out, const at::Tensor& ptab,
                       int64_t pmax, int64_t base4, int M, int N, int K, int64_t dg, unsigned long long* dbg,
                       const uint8_t* wsr = nullptr, float* outr = nullptr, float* part = nullptr, int* rcnt = nullptr) {
  constexpr int NW = NWR * WSK;
  constexpr int R = NWR * NT * 8;
  constexpr int UPS = WSK * UPW;
  constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
  constexpr int WBY = NW * UPW * NT * TU;
  constexpr int XBY = UPS * TOKR * 128;
  constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
  constexpr int TOKS = 16 * MT;
  constexpr int RP = R + ((40 - (R % 32)) % 32);
  constexpr int CP = R + 1;
  constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
  const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 32 + (size_t)NESC * ((TOKS * CP + 3) & ~3) * 4 +
                      (CL > 1 ? (size_t)(CL - 1) * WSK * TOKS * RP * 4 : 0) + (size_t)pmax * 8 + 128;
  auto go = [&](auto pkc) {
    constexpr bool PK = decltype(pkc)::value;
    auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK, FUSE>;
    static bool attr_done = false;
    if (!attr_done) {
      int dev = 0, optin = 0;
      cudaGetDevice(&dev);
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
      cudaFuncAttributes fa;
      cudaFuncGetAttributes(&fa, kern);
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);
      attr_done = true;
    }
    CUtensorMap xm = make_map_x3d(x.data_ptr(), (uint64_t)M, (uint64_t)K, PK ? (uint32_t)M : (uint32_t)TOKR, UPS);
    const uint8_t* wsp = reinterpret_cast<const uint8_t*>(Ws.data_ptr());
    const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    OutT* op = reinterpret_cast<OutT*>(out.data_ptr());
    const int2* tp = reinterpret_cast<const int2*>(ptab.data_ptr());
    const int pdl = g_sk2_pdl;
    if (CL > 1 || pdl > 0) {
      cudaLaunchConfig_t lc = {};
      lc.gridDim = dim3(N / R * CL);
      lc.blockDim = dim3((NW + 1 + NESC) * 32);
      lc.dynamicSmemBytes = smem;
      lc.stream = at::cuda::getCurrentCUDAStream();
      cudaLaunchAttribute at_[2];
      int na = 0;
      if (CL > 1) {
        at_[na].id = cudaLaunchAttributeClusterDimension;
        at_[na].val.clusterDim.x = CL;
        at_[na].val.clusterDim.y = 1;
        at_[na].val.clusterDim.z = 1;
        ++na;
      }
      if (pdl > 0) {   // programmatic dependent launch: may start while the previous kernel in the stream finishes
        at_[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at_[na].val.programmaticStreamSerializationAllowed = 1;
        ++na;
      }
      lc.attrs = at_;
      lc.numAttrs = na;
      C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, wsp, xp, op, tp, (int)pmax, (uint32_t)base4, M, N, K, (int)dg, dbg,
                                        wsr, outr, part, rcnt, pdl));
    } else {
      kern<<<N / R, (NW + 1 + NESC) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(xm, wsp, xp, op, tp, (int)pmax,
                                                                               (uint32_t)base4, M, N, K, (int)dg, dbg,
                                                                               wsr, outr, part, rcnt, 0);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  };
  if (TOKR == 8 || M < TOKR) go(std::true_type{}); else go(std::false_type{});
}

void sk2f(at::Tensor Ws, at::Tensor Wsr, at::Tensor x, at::Tensor out, at::Tensor outr, at::Tensor ptab, int64_t pmax,
          int64_t base4, at::Tensor part, at::Tensor rcnt, int64_t M, int64_t tokr) {
  @@SK2F_DISPATCH@@
  TORCH_CHECK(false, "sk2f: no config");
}

void sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt) {
  unsigned long long* dbg = dbgt.numel() >= 8192 + 3 * 1024 ? reinterpret_cast<unsigned long long*>(dbgt.data_ptr()) : nullptr;
  @@SK2_DISPATCH@@
  TORCH_CHECK(false, "sk2: no config");
}
"""


bfp_WIDE_SRC = r"""
// ============================================================================ wide kernel (m 33..128)
// Weights: the per-row-block compressed stream [rb][unit][warp][1536 B] (unit = 16 rows x 64 k per warp),
// one bulk copy per stage; x: one TMA tile [TOK x 64] (128B swizzle) per stage.  Consumers decode the
// weights into registers and run RS-wgmma m64nTOKk16 (sm_90) / mma.sync on the swizzled tile (sm_80 check
// path).  Split-K over units (uneven splits allowed); escapes corrected from a per-CTA table.
template <int NWG, int TOK, int STAGES, bool HLW, typename OutT>
__global__ void __launch_bounds__(NWG * 128, 1)
wide_kernel(const __grid_constant__ CUtensorMap mapB, const uint8_t* __restrict__ Wst,
            const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out, float* __restrict__ ws,
            int* __restrict__ counters, const int2* __restrict__ ptab, int pmax, uint32_t base4,
            int M, int N, int K, int splits, int dist) {
  // No separate producer warp (17 warps would cap registers at 96 per thread: 5 warps on one SM sub-partition):
  // thread 0 issues the stage copies.
  constexpr int NWARP = NWG * 4;
  constexpr int NT = NWG * 128;
  // per warp per 64-k unit: compressed 1536 B, or (HLW, router) BF16 hi tile 2 KB + lo tile 2 KB in fragment order
  constexpr int WB = HLW ? 4096 : 1536;
  constexpr int A_BYTES = NWARP * WB;
  constexpr int B_BYTES = TOK * 128;
  constexpr int ST_BYTES = A_BYTES + B_BYTES;
  constexpr int NACC = TOK / 2;
  static_assert(ST_BYTES % 1024 == 0, "stage alignment");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  __shared__ int s_last;
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t full0 = sbase + STAGES * ST_BYTES, empty0 = full0 + 8 * STAGES;
  int2* ptab_s = reinterpret_cast<int2*>(gbase + STAGES * ST_BYTES + 16 * STAGES);
  __nv_bfloat16* xpatch = reinterpret_cast<__nv_bfloat16*>(ptab_s + pmax);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rb = blockIdx.x, sp = blockIdx.y, nrb = gridDim.x;
  const int zh = blockIdx.z;                    // token block: rows [zh*TOK, zh*TOK + Mz) of x / out
  const int t0z = zh * TOK;
  const int Mz = min(TOK, M - t0z);
  const int U = K >> 6;
  const int u0 = (int)(((long long)sp * U) / splits);
  const int u1 = (int)(((long long)(sp + 1) * U) / splits);
  const int nst = u1 - u0;
  const int cta = sp * nrb + rb;
  const uint8_t* wsrc = Wst + ((size_t)rb * U + u0) * A_BYTES;

  if (tid == 0) {
    for (int i = 0; i < STAGES; ++i) {
      mbar_init(full0 + 8 * i, 1);
      mbar_init(empty0 + 8 * i, NWG);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (splits > 1) asm volatile("prefetch.global.L2 [%0];" :: "l"(counters + zh * nrb + rb));
  }

  // stage issue (sm_90: thread 0, TMA + one bulk copy; sm_80 check path: warp 0, cp.async)
  auto issue = [&](int i) {
    const int slot = i % STAGES;
    const uint32_t st = sbase + slot * ST_BYTES;
    mbar_expect_tx(full0 + 8 * slot, ST_BYTES);
    tma_load_2d_el(st, &mapB, full0 + 8 * slot, (u0 + i) * 64, t0z);
    bulk_g2s(st + B_BYTES, wsrc + (size_t)i * A_BYTES, A_BYTES, full0 + 8 * slot);
  };
  const bool producer = tid == 0;
  if (producer) {   // thread 0: barriers are initialized (program order) -> issue before the CTA barrier
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapB) : "memory");
    for (int i = 0; i < STAGES && i < nst; ++i) issue(i);
  }
  __syncthreads();
  // escape table + the x values it needs -> shared memory (used after the main loop)
  {
    const int2* tab = ptab + (size_t)cta * pmax;
    const int cnt = pmax ? tab[0].x : 0;
    if (pmax) for (int p = tid; p <= cnt; p += NT) ptab_s[p] = tab[p];
    for (int idx = tid; idx < cnt * TOK; idx += NT) {
      const int p = idx / TOK + 1, t = idx - (p - 1) * TOK;
      const int kl = tab[p].x & 0xFFFF;
      xpatch[p * TOK + t] = t < Mz ? x[(size_t)(t0z + t) * K + u0 * 64 + kl] : __float2bfloat16(0.f);
    }
  }

  // ---------------- consumers
  const int g = lane >> 2, t4 = lane & 3;
  float acc[NACC];
#pragma unroll
  for (int q = 0; q < NACC; ++q) acc[q] = 0.f;
  uint32_t afrag[2][4];
  for (int i = 0; i < nst; ++i) {
    const int slot = i % STAGES;
    mbar_wait(full0 + 8 * slot, (i / STAGES) & 1);
    const uint32_t st = sbase + slot * ST_BYTES;
    const uint32_t wa = st + B_BYTES + warp * WB + lane * 16;
    if constexpr (HLW) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {   // h = 0: hi tile, 1: lo tile (same B) -> FP32 sum of both
          uint32_t* af = afrag[h];
          asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(af[0]), "=r"(af[1]), "=r"(af[2]), "=r"(af[3])
                       : "r"(wa + h * 2048 + j * 512));
#pragma unroll
          for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
          wg_fence();
          wgmma_bn<TOK>(acc, af[0], af[1], af[2], af[3], make_desc_sw128(st + j * 32));
          wg_commit();
          wg_wait<1>();
#pragma unroll
          for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(afrag[0][q]), "+r"(afrag[1][q]) :: "memory");
        }
      }
    } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      // k-step j: low bytes = 8 B at (j/2)*512 + (j%2)*8, codes = 4 B at 1024 + 4j (per-k-step loads: low pressure)
      uint32_t lw0, lw1, cw;
      asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(lw0), "=r"(lw1) : "r"(wa + (j >> 1) * 512 + (j & 1) * 8));
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(cw) : "r"(wa + 1024 + 4 * j));
      uint32_t* af = afrag[j & 1];
      decode8(lw0, lw1, cw, base4, af);
#pragma unroll
      for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
      wg_fence();
      wgmma_bn<TOK>(acc, af[0], af[1], af[2], af[3], make_desc_sw128(st + j * 32));
      wg_commit();
      wg_wait<1>();
#pragma unroll
      for (int q = 0; q < 4; ++q) asm volatile("" : "+r"(afrag[0][q]), "+r"(afrag[1][q]) :: "memory");
    }
    }  // !HLW
    // stage i-1's wgmmas are complete (one group in flight) -> its slot can be refilled
    if (i > 0) {
      if ((tid & 127) == 0) mbar_arrive(empty0 + 8 * ((i - 1) % STAGES));
      if (producer && i - 1 + STAGES < nst) {
        mbar_wait(empty0 + 8 * ((i - 1) % STAGES), ((i - 1) / STAGES) & 1);
        issue(i - 1 + STAGES);
      }
    }
  }
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");

  // ---------------- exact corrections for escapes (table + x values staged at kernel start)
  named_bar(1, NT);
  {
    const int cnt = pmax ? ptab_s[0].x : 0;
    for (int p = 1; p <= cnt; ++p) {
      const int2 e = ptab_s[p];
      const int rl = e.x >> 16;
      if ((rl >> 4) != warp) continue;
      const int r16 = rl & 15;
      if (g != (r16 & 7)) continue;
      const float d = __int_as_float(e.y);
      const __nv_bfloat16* xv = xpatch + p * TOK;
      const bool hi = r16 >= 8;
#pragma unroll
      for (int jj = 0; jj < TOK / 8; ++jj) {
        const float v0 = d * __bfloat162float(xv[8 * jj + 2 * t4]);
        const float v1 = d * __bfloat162float(xv[8 * jj + 2 * t4 + 1]);
        if (hi) { acc[4 * jj + 2] += v0; acc[4 * jj + 3] += v1; }
        else { acc[4 * jj] += v0; acc[4 * jj + 1] += v1; }
      }
    }
  }

  const int row_w = rb * (NWARP * 16) + warp * 16;
  if (splits == 1) {
#pragma unroll
    for (int j = 0; j < TOK / 8; ++j) {
      const int t0 = 8 * j + 2 * t4;
      if (t0 < Mz) {
        out[(size_t)(t0z + t0) * N + row_w + g] = cvt_out<OutT>(acc[4 * j]);
        out[(size_t)(t0z + t0) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 2]);
      }
      if (t0 + 1 < Mz) {
        out[(size_t)(t0z + t0 + 1) * N + row_w + g] = cvt_out<OutT>(acc[4 * j + 1]);
        out[(size_t)(t0z + t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(acc[4 * j + 3]);
      }
    }
    return;
  }
  {
    float4* wsp = reinterpret_cast<float4*>(ws) + ((size_t)(zh * nrb + rb) * splits + sp) * (NACC / 4) * NT;
#pragma unroll
    for (int j = 0; j < NACC / 4; ++j)
      __stcg(wsp + j * NT + tid, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]));
  }
  __threadfence();
  named_bar(1, NT);
  if (tid == 0) {
    const int old = atomicAdd(counters + zh * nrb + rb, 1);
    s_last = (old % splits) == splits - 1;
    if (dist) {
      const int target = (old / splits + 1) * splits;
      okc_spin_ge(counters + zh * nrb + rb, target, 32);   // bounded (POD.md Oct 26 17:50)
    }
  }
  named_bar(1, NT);
  if (!dist && !s_last) return;
  __threadfence();
  const int j0 = dist ? (int)(((long long)sp * (NACC / 4)) / splits) : 0;
  const int j1 = dist ? (int)(((long long)(sp + 1) * (NACC / 4)) / splits) : NACC / 4;
  const float4* base = reinterpret_cast<const float4*>(ws) + (size_t)(zh * nrb + rb) * splits * (NACC / 4) * NT;
  for (int j = j0; j < j1; ++j) {
    float4 s4 = make_float4(0.f, 0.f, 0.f, 0.f);
    int q = 0;
    for (; q + 4 <= splits; q += 4) {
      const float4 v0 = __ldcg(base + ((size_t)(q + 0) * (NACC / 4) + j) * NT + tid);
      const float4 v1 = __ldcg(base + ((size_t)(q + 1) * (NACC / 4) + j) * NT + tid);
      const float4 v2 = __ldcg(base + ((size_t)(q + 2) * (NACC / 4) + j) * NT + tid);
      const float4 v3 = __ldcg(base + ((size_t)(q + 3) * (NACC / 4) + j) * NT + tid);
      s4.x += v0.x + v1.x + v2.x + v3.x; s4.y += v0.y + v1.y + v2.y + v3.y;
      s4.z += v0.z + v1.z + v2.z + v3.z; s4.w += v0.w + v1.w + v2.w + v3.w;
    }
    for (; q < splits; ++q) {
      const float4 v = __ldcg(base + ((size_t)q * (NACC / 4) + j) * NT + tid);
      s4.x += v.x; s4.y += v.y; s4.z += v.z; s4.w += v.w;
    }
    const int t0 = 8 * j + 2 * t4;
    if (t0 < Mz) {
      out[(size_t)(t0z + t0) * N + row_w + g] = cvt_out<OutT>(s4.x);
      out[(size_t)(t0z + t0) * N + row_w + g + 8] = cvt_out<OutT>(s4.z);
    }
    if (t0 + 1 < Mz) {
      out[(size_t)(t0z + t0 + 1) * N + row_w + g] = cvt_out<OutT>(s4.y);
      out[(size_t)(t0z + t0 + 1) * N + row_w + g + 8] = cvt_out<OutT>(s4.w);
    }
  }
}

template <int NWG, int TOK, int STAGES, bool HLW, typename OutT>
static void launch_wide(const at::Tensor& Wst, const at::Tensor& x, at::Tensor& out, at::Tensor& ws,
                        at::Tensor& counters, const at::Tensor& ptab, int64_t pmax, int64_t base4,
                        int M, int N, int K, int splits) {
  constexpr int ST_BYTES = NWG * 4 * (HLW ? 4096 : 1536) + TOK * 128;
  const int nz = (M + TOK - 1) / TOK;   // token blocks (same weight stream: concurrent CTAs share it in L2)
  const size_t smem = 1024 + (size_t)STAGES * ST_BYTES + 16 * STAGES + (size_t)pmax * 8 + (size_t)pmax * TOK * 2 + 64;
  auto kern = wide_kernel<NWG, TOK, STAGES, HLW, OutT>;
  int dev = 0;
  cudaGetDevice(&dev);
  static bool attr_done = false;
  if (!attr_done) {
    int optin = 0;
    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaFuncAttributes fa;
    cudaFuncGetAttributes(&fa, kern);
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);
    attr_done = true;
  }
  int major = 0;
  cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
  CUtensorMap mB;
  memset(&mB, 0, sizeof(mB));
  if (major >= 9) mB = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)K, TOK);
  dim3 grid(N / (NWG * 64), splits, nz);
  int nsm = 0, per_sm = 0;
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NWG * 128, smem);
  const int dist = (int)(grid.x * grid.y * grid.z) <= per_sm * nsm ? 1 : 0;
  kern<<<grid, NWG * 128, smem, at::cuda::getCurrentCUDAStream()>>>(
      mB, reinterpret_cast<const uint8_t*>(Wst.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      reinterpret_cast<OutT*>(out.data_ptr()), ws.data_ptr<float>(), counters.data_ptr<int>(),
      reinterpret_cast<const int2*>(ptab.data_ptr()), (int)pmax, (uint32_t)base4, M, N, K, splits, dist);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void wide(at::Tensor Wst, at::Tensor x, at::Tensor out, at::Tensor ws, at::Tensor counters, at::Tensor ptab,
          int64_t pmax, int64_t base4, int64_t M, int64_t N, int64_t K, int64_t splits, int64_t nwg, int64_t tok) {
  const int hl = out.scalar_type() == at::kFloat ? 1 : 0;
  @@WIDE_DISPATCH@@
  TORCH_CHECK(false, "wide: no config");
}
"""


def bfp_wgmma_ss_defs(bns):
	out = []
	for bn in bns:
		nacc = bn // 2
		regs = ", ".join(f"%{i}" for i in range(nacc))
		cons = ", ".join(f'"+f"(d[{i}])' for i in range(nacc))
		a, b, p = nacc, nacc + 1, nacc + 2
		out.append(f"""
template <int BN_> __device__ __forceinline__ typename std::enable_if<BN_ == {bn}>::type
wgmma_ss(float* d, uint64_t da, uint64_t db) {{
  asm volatile("{{\\n"
      ".reg .pred p;\\n"
      "setp.ne.b32 p, %{p}, 0;\\n"
      "wgmma.mma_async.sync.aligned.m64n{bn}k16.f32.bf16.bf16 "
      "{{{regs}}}, %{a}, %{b}, p, 1, 1, 0, 0;\\n"
      "}}\\n"
      : {cons}
      : "l"(da), "l"(db), "r"(1));
}}""")
	return "\n".join(out)


bfp_CPP_SRC = """
void skinny_tma_a(torch::Tensor Wp, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters,
                torch::Tensor ptab, int64_t pmax, int64_t base4,
                int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t mt, int64_t rg, int64_t wsn,
                int64_t comp, int64_t nrg, int64_t ks, int64_t dg);
void gemm90(torch::Tensor W, torch::Tensor Wst, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters,
            int64_t M, int64_t N, int64_t Kp, int64_t Kx, int64_t splits, int64_t nwg, int64_t bn, int64_t as);
void wide(torch::Tensor Wst, torch::Tensor x, torch::Tensor out, torch::Tensor ws, torch::Tensor counters, torch::Tensor ptab,
          int64_t pmax, int64_t base4, int64_t M, int64_t N, int64_t K, int64_t splits, int64_t nwg, int64_t tok);
void gq(torch::Tensor W, torch::Tensor x, torch::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,
        int64_t cl, int64_t nstage);
void sk2(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4,
         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, torch::Tensor dbgt);
void sk2f(torch::Tensor Ws, torch::Tensor Wsr, torch::Tensor x, torch::Tensor out, torch::Tensor outr, torch::Tensor ptab,
          int64_t pmax, int64_t base4, torch::Tensor part, torch::Tensor rcnt, int64_t M, int64_t tokr);
void sk2_set_pdl(int64_t n);
"""

bfp_w_rows = {"qkv_gate": 2304, "o": 8192, "pooler": 4096, "unpooler": 8192, "router": 256}
bfp_COMPRESS = {"qkv_gate", "o", "pooler", "unpooler"}

bfp__ext = None


bfp_TMA_CONFIGS = {
	("pooler", 0): (1, 2, 8, 4), ("pooler", 1): (2, 4, 4, 4), ("pooler", 2): (4, 8, 2, 4), ("pooler", 4): (8, 16, 1, 4),
	("unpooler", 0): (2, 1, 8, 4), ("unpooler", 1): (2, 1, 8, 4), ("unpooler", 2): (2, 8, 2, 4), ("unpooler", 4): (4, 16, 1, 4),
	("qkv_gate", 0): (8, 9, 2, 4), ("qkv_gate", 1): (8, 9, 2, 4), ("qkv_gate", 2): (8, 9, 2, 4), ("qkv_gate", 4): (8, 9, 1, 8),
	("o", 0): (1, 4, 4, 4), ("o", 1): (1, 4, 4, 4), ("o", 2): (1, 4, 4, 4), ("o", 4): (1, 4, 4, 4),
	("router", 0): (8, 1, 8, 4), ("router", 1): (8, 1, 8, 4), ("router", 2): (8, 1, 8, 4), ("router", 4): (8, 1, 8, 4),
}
bfp_USE_WGM = True
bfp_WGM_SM80_TEST = False


def bfp__tma_nstage(nw, comp, sm90, ks, hl=False):
	chunk = (ks // 4) * 1536 if comp else ks * 512 * (2 if hl else 1)
	budget = (112 if sm90 else 40) * 1024
	return max(2, min(8, budget // (nw * chunk)))


bfp_TMA_TU = {}


bfp_TMA_ALT = {("pooler", 8): (8, 16, 1, 4), ("pooler", 16): (8, 16, 1, 4), ("unpooler", 1): (8, 4, 1, 4),
		   ("unpooler", 8): (8, 4, 1, 4), ("unpooler", 16): (4, 16, 1, 4), ("o", 16): (4, 16, 1, 4),
		   ("o", 32): (4, 16, 1, 4)}


def bfp__tma_cfg_items():
	items = [((layer, mtk), cfg) for (layer, mtk), cfg in sorted(bfp_TMA_CONFIGS.items())]
	items += [(("alt", layer, m), cfg) for (layer, m), cfg in sorted(bfp_TMA_ALT.items())]
	return items


def bfp__tma_srcs(sm90):
	lines = {}
	for key, (splits, rg, wsn, ks) in bfp__tma_cfg_items():
		if key[0] == "alt":
			layer, mtk = key[1], bfp__mt_key(key[2])
		else:
			layer, mtk = key
		mt = max(mtk, 1)
		f32 = layer == "router"
		ot = "float" if f32 else "__nv_bfloat16"
		comp = 0 if f32 else 1
		hl = f32
		ns = bfp__tma_nstage(rg * wsn, comp, sm90, ks, hl)
		if f32 and mt >= 4:
			ns = min(ns, 3)
		n_cfg = 1024 if (layer == "unpooler" and mtk <= 1) else bfp_w_rows[layer]
		wgm = bool((sm90 or bfp_WGM_SM80_TEST) and comp and bfp_USE_WGM and rg % 4 == 0 and mtk >= 2)
		line = (f"if (mt == {mt} && rg == {rg} && wsn == {wsn} && ks == {ks} && comp == {comp} && out_f32 == {str(f32).lower()}) "
				f"{{ launch_tma<{mt}, {rg}, {wsn}, {ks}, {ns}, {str(bool(comp)).lower()}, {str(hl).lower()}, {str(wgm).lower()}, {ot}>(Wp, x, out, ws, "
				f"counters, ptab, pmax, base4, M, N, Kp, Kx, splits, nrg, (int)dg); return; }}")
		lines.setdefault(line, []).append(key)
	keys = list(lines)
	for ln in keys:
		for cfg in lines[ln]:
			bfp_TMA_TU[cfg] = 0
	return bfp_TMA_SRC.replace("@@TMA_DISPATCH@@", "\n  ".join(keys)).replace("@@TMA_NAME@@", "skinny_tma_a")


bfp_GEMM_CONFIGS = {
	("pooler", 64): (2, 4, 8), ("unpooler", 64): (2, 2, 8), ("qkv_gate", 64): (2, 7, 8), ("o", 64): (2, 2, 8),
	("router", 64): (2, 32, 8),
	("pooler", 128): (2, 4, 6), ("unpooler", 128): (2, 2, 6), ("qkv_gate", 128): (2, 7, 6), ("o", 128): (2, 2, 6),
	("router", 128): (2, 32, 6),
	("pooler", 256): (2, 4, 4), ("unpooler", 256): (2, 2, 4), ("qkv_gate", 256): (2, 7, 4), ("o", 256): (2, 2, 4),
	("router", 256): (2, 32, 4),
}


bfp_DIAG_LAYERS = ()
bfp_GEMM_DIAG = False


def bfp_swizzle_tiles(w, bm):
	n, k = w.shape
	t = w.view(n // bm, bm, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
	r = torch.arange(bm, device=w.device).view(bm, 1)
	p = torch.arange(8, device=w.device).view(1, 8)
	src_c = (p ^ (r % 8)).view(1, 1, bm, 8, 1).expand(t.shape[0], t.shape[1], bm, 8, 8)
	return torch.gather(t, 3, src_c).contiguous()


def bfp__gemm_src(sm90):
	lines = []
	for (layer, bn), (nwg, splits, stages) in sorted(bfp_GEMM_CONFIGS.items()):
		f32 = layer == "router"
		ot = "float" if f32 else "__nv_bfloat16"
		for a_s in ((0, 1) if (not f32 and bfp_GEMM_DIAG) else (0,)):
			lines.append(f"if (nwg == {nwg} && bn == {bn} && out_f32 == {str(f32).lower()} && as == {a_s}) "
						 f"{{ launch_gemm90<{nwg}, {bn}, {stages}, {str(bool(a_s)).lower()}, {ot}>(W, Wst, x, out, ws, counters, M, N, Kp, Kx, splits); return; }}")
	bns = sorted({bn for (_, bn) in bfp_GEMM_CONFIGS})
	return (bfp_GEMM_SRC.replace("@@WGMMA_SS_DEFS@@", bfp_wgmma_ss_defs(bns))
			.replace("@@GEMM_DISPATCH@@", "\n  ".join(dict.fromkeys(lines))))


bfp_GQ_SRC = r"""
// ============================================================================ gq (m 33..256): BF16 weights, SS-wgmma
// One CTA = BM = NWG*64 weight rows x BN tokens: W tile [BM x 64 k] and x tile [BN x 64 k] arrive by TMA (128B
// swizzle) into a ring fed by a producer warp; warpgroup w multiplies rows [64w, 64w+64) of every stage (all share
// the x tile, so x is read from L2 once per BM rows).  CL > 1: a cluster of CL CTAs splits K; ranks > 0 hand their
// accumulators to rank 0 by st.async (completing rank 0's barrier transaction count); rank 0 adds and stores BF16.
template <int BN, int NWG, int NSTAGE, int CL>
__global__ void __launch_bounds__(NWG * 128 + 32, 1)
gq_kernel(const __grid_constant__ CUtensorMap mapW, const __grid_constant__ CUtensorMap mapX,
          __nv_bfloat16* __restrict__ out, int M, int N, int K) {
  constexpr int BM = NWG * 64;
  constexpr int A_BYTES = BM * 128;
  constexpr int B_BYTES = BN * 128;
  constexpr int ST = A_BYTES + B_BYTES;
  constexpr int NACC = BN / 2;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
  const uint32_t sbase = (sraw + 1023u) & ~1023u;
  unsigned char* gbase = smem_raw + (sbase - sraw);
  const uint32_t bars = sbase + NSTAGE * ST;
  const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, qbar = bars + 16 * NSTAGE;
  float* peer = reinterpret_cast<float*>(gbase + NSTAGE * ST + 16 * NSTAGE + 16);   // [CL-1][NWG][NACC][128]
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rb = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
  const int U = K >> 6;
  const int u0 = (crank * U) / CL, u1 = ((crank + 1) * U) / CL;
  const int nkb = u1 - u0;
  const int xrows = min(M, BN);   // x rows actually loaded (rows >= M of the tile only feed outputs that are dropped)

  if (tid == 0) {
    for (int i = 0; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NWG); }
    mbar_init(qbar, 1);
    if (CL == 2) mbar_expect_tx(qbar, NWG * 64 * NACC * 4);   // split epilogue: the peer's half of our rows
    else if (CL > 1 && crank == 0) mbar_expect_tx(qbar, (CL - 1) * NWG * NACC * 128 * 4);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // the first ring of stages goes out right away (no cluster barrier in front of it: a cluster-scope release
    // issued after a copy is in flight waits for it, and the stages only need this CTA's barriers)
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapW) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&mapX) : "memory");
    for (int i = 0; i < NSTAGE && i < nkb; ++i) {
      mbar_expect_tx(full0 + 8 * i, A_BYTES + xrows * 128);
      const int kg = (u0 + i) * 64;
      tma_load_2d_ef(sbase + i * ST, &mapW, full0 + 8 * i, kg, rb * BM);
      tma_load_2d_el(sbase + i * ST + A_BYTES, &mapX, full0 + 8 * i, kg, 0);
    }
  }
  __syncthreads();
  // cluster barrier: arrived here (relaxed: the barrier inits are fenced above), waited on only before remote stores
  if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");

  if (warp == NWG * 4) {
    if (lane == 0) {
      for (int i = NSTAGE; i < nkb; ++i) {
        const int slot = i % NSTAGE;
        if (i >= NSTAGE) mbar_wait_sleep(empty0 + 8 * slot, ((i / NSTAGE) - 1) & 1);
        mbar_expect_tx(full0 + 8 * slot, A_BYTES + xrows * 128);
        const int kg = (u0 + i) * 64;
        tma_load_2d_ef(sbase + slot * ST, &mapW, full0 + 8 * slot, kg, rb * BM);
        tma_load_2d_el(sbase + slot * ST + A_BYTES, &mapX, full0 + 8 * slot, kg, 0);
      }
    }
    __syncwarp();
    if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    return;
  }

  const int wg = warp >> 2, t = tid & 127;
  float acc[NACC];
#pragma unroll
  for (int q = 0; q < NACC; ++q) acc[q] = 0.f;
  for (int i = 0; i < nkb; ++i) {
    const int slot = i % NSTAGE;
    mbar_wait_sleep(full0 + 8 * slot, (i / NSTAGE) & 1);
    const uint32_t a_st = sbase + slot * ST + wg * (64 * 128);
    const uint32_t b_st = sbase + slot * ST + A_BYTES;
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    wg_fence();
#pragma unroll
    for (int j = 0; j < 4; ++j) wgmma_ss<BN>(acc, make_desc_sw128(a_st + j * 32), make_desc_sw128(b_st + j * 32));
    wg_commit();
    wg_wait<1>();   // the previous stage's group is done: hand its slot back
#pragma unroll
    for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");
    if (i > 0 && t == 0) mbar_arrive(empty0 + 8 * ((i - 1) % NSTAGE));
  }
  wg_wait<0>();
#pragma unroll
  for (int q = 0; q < NACC; ++q) asm volatile("" : "+f"(acc[q]) :: "memory");

  if constexpr (CL <= 2) {
    // CL = 2: rank r finishes rows half r of every warpgroup (warps 2r, 2r+1); the other two warps hand their sums
    // to the peer by st.async (into [wg][warp][lane][NACC + 4]). The kept rows go out through a shared-memory
    // staging tile [wg][token][rows] so that each token's rows are written as contiguous 16-byte chunks.
    constexpr int RS = NACC + 4;
    constexpr int KR = CL == 2 ? 32 : 64;          // kept rows per warpgroup
    const int q = warp & 3;
    const int keep_lo = CL == 2 ? 2 * crank : 0;   // first kept warp of the warpgroup
    const bool keep = CL == 1 || (q >> 1) == crank;
    if (CL == 2 && !keep) {
      const int ql = q & 1;
      const uint32_t rl = (uint32_t)__cvta_generic_to_shared(peer + ((wg * 2 + ql) * 32 + lane) * RS);
      uint32_t rr, qb;
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // the peer's qbar is initialized
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rr) : "r"(rl), "r"(crank ^ 1));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(qb) : "r"(qbar), "r"(crank ^ 1));
#pragma unroll
      for (int i = 0; i < NACC; i += 4)
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(rr + i * 4), "r"(__float_as_uint(acc[i])), "r"(__float_as_uint(acc[i + 1])),
                        "r"(__float_as_uint(acc[i + 2])), "r"(__float_as_uint(acc[i + 3])), "r"(qb) : "memory");
      return;
    }
    if constexpr (CL == 2) {
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
      mbar_wait_cluster(qbar, 0);
      const float* rv = peer + ((wg * 2 + (q & 1)) * 32 + lane) * RS;
#pragma unroll
      for (int i = 0; i < NACC; i += 4) {
        const float4 p4 = *reinterpret_cast<const float4*>(rv + i);
        acc[i] += p4.x; acc[i + 1] += p4.y; acc[i + 2] += p4.z; acc[i + 3] += p4.w;
      }
    }
    // stage BF16 [wg][token][KR rows] in the idle ring (every warpgroup's ring reads are over: wg_wait<0> above;
    // the TMA writes all landed before the last full-barrier wait)
    if constexpr (NWG > 1) named_bar(1, NWG * (CL == 2 ? 64 : 128));
    __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(gbase);
    {
      const int g = lane >> 2, t4 = lane & 3;
      const int rk = (q - keep_lo) * 16;   // this warp's first kept row
#pragma unroll
      for (int j = 0; j < BN / 8; ++j) {
        const int t0 = 8 * j + 2 * t4;
        __nv_bfloat16* s0 = stg + ((size_t)wg * BN + t0) * KR + rk + g;
        s0[0] = __float2bfloat16_rn(acc[4 * j]);
        s0[8] = __float2bfloat16_rn(acc[4 * j + 2]);
        s0[KR] = __float2bfloat16_rn(acc[4 * j + 1]);
        s0[KR + 8] = __float2bfloat16_rn(acc[4 * j + 3]);
      }
    }
    named_bar(2, NWG * (CL == 2 ? 64 : 128));
    {
      constexpr int CH = KR / 8;               // 16-byte chunks per token row
      const int nkt = NWG * (CL == 2 ? 64 : 128);
      const int kt = (q - keep_lo) * 32 + lane + wg * (CL == 2 ? 64 : 128);
      for (int idx = kt; idx < NWG * BN * CH; idx += nkt) {
        const int c = idx % CH, tt = (idx / CH) % BN, w2 = idx / (CH * BN);
        if (tt < M) {
          const uint4 v = *reinterpret_cast<const uint4*>(stg + ((size_t)w2 * BN + tt) * KR + c * 8);
          *reinterpret_cast<uint4*>(out + (size_t)tt * N + rb * BM + w2 * 64 + (CL == 2 ? crank * 32 : 0) + c * 8) = v;
        }
      }
    }
    return;
  }
  if (CL > 1 && crank > 0) {
    // stage the accumulators in this CTA's (now idle) ring, then one bulk shared::cluster copy into rank 0's buffer
    float* mine = reinterpret_cast<float*>(gbase);   // [NWG][NACC][128]
    if constexpr (NWG > 1) named_bar(1, NWG * 128);   // every warpgroup is done reading the ring
#pragma unroll
    for (int q = 0; q < NACC; ++q) mine[(wg * NACC + q) * 128 + t] = acc[q];
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    named_bar(1, NWG * 128);
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");   // rank 0's qbar is initialized
    if (tid == 0) {
      const uint32_t peer_l = (uint32_t)__cvta_generic_to_shared(peer + (crank - 1) * NWG * NACC * 128);
      uint32_t peer_r, qbar_r;
      asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(peer_r) : "r"(peer_l));
      asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(qbar_r) : "r"(qbar));
      asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(peer_r), "r"((uint32_t)__cvta_generic_to_shared(mine)), "r"(NWG * NACC * 128 * 4), "r"(qbar_r)
                   : "memory");
      asm volatile("cp.async.bulk.commit_group;\n\tcp.async.bulk.wait_group.read 0;" ::: "memory");
    }
    return;
  }
  if constexpr (CL > 1) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    mbar_wait_cluster(qbar, 0);
#pragma unroll
    for (int r = 0; r < CL - 1; ++r)
#pragma unroll
      for (int q = 0; q < NACC; ++q) acc[q] += peer[((r * NWG + wg) * NACC + q) * 128 + t];
  }
  const int g = lane >> 2, t4 = lane & 3;
  const int row_w = rb * BM + wg * 64 + (warp & 3) * 16;
#pragma unroll
  for (int j = 0; j < BN / 8; ++j) {
    const int t0 = 8 * j + 2 * t4;
    if (t0 < M) {
      out[(size_t)t0 * N + row_w + g] = __float2bfloat16_rn(acc[4 * j]);
      out[(size_t)t0 * N + row_w + g + 8] = __float2bfloat16_rn(acc[4 * j + 2]);
    }
    if (t0 + 1 < M) {
      out[(size_t)(t0 + 1) * N + row_w + g] = __float2bfloat16_rn(acc[4 * j + 1]);
      out[(size_t)(t0 + 1) * N + row_w + g + 8] = __float2bfloat16_rn(acc[4 * j + 3]);
    }
  }
}

template <int BN, int NWG, int NSTAGE, int CL>
static void launch_gq(const at::Tensor& W, const at::Tensor& x, at::Tensor& out, int M, int N, int K) {
  constexpr int BM = NWG * 64;
  constexpr int ST = BM * 128 + BN * 128;
  const size_t smem = 1024 + (size_t)NSTAGE * ST + 16 * NSTAGE + 16 +
                      (CL == 2 ? (size_t)NWG * 64 * (BN / 2 + 4) * 4 : (size_t)(CL - 1) * NWG * (BN / 2) * 128 * 4);
  auto kern = gq_kernel<BN, NWG, NSTAGE, CL>;
  static bool attr_done = false;
  if (!attr_done) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    attr_done = true;
  }
  CUtensorMap mW = make_map_2d(W.data_ptr(), (uint64_t)W.size(0), (uint64_t)W.size(1), BM);
  CUtensorMap mX = make_map_2d(x.data_ptr(), (uint64_t)M, (uint64_t)K, (uint32_t)(M < BN ? M : BN));
  __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  if constexpr (CL > 1) {
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3(N / BM * CL);
    lc.blockDim = dim3(NWG * 128 + 32);
    lc.dynamicSmemBytes = smem;
    lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at_[1];
    at_[0].id = cudaLaunchAttributeClusterDimension;
    at_[0].val.clusterDim.x = CL;
    at_[0].val.clusterDim.y = 1;
    at_[0].val.clusterDim.z = 1;
    lc.attrs = at_;
    lc.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, mW, mX, op, M, N, K));
  } else {
    kern<<<N / BM, NWG * 128 + 32, smem, at::cuda::getCurrentCUDAStream()>>>(mW, mX, op, M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
}

void gq(at::Tensor W, at::Tensor x, at::Tensor out, int64_t M, int64_t N, int64_t K, int64_t bn, int64_t nwg,
        int64_t cl, int64_t nstage) {
  @@GQ_DISPATCH@@
  TORCH_CHECK(false, "gq: no config");
}
"""

bfp_GQ_CONFIGS = {
	("pooler", 64): (1, 2, 10), ("pooler", 128): (1, 2, 7),
}
bfp_USE_GQ = True


def bfp__gq_src(sm90):
	lines = []
	for (layer, bn), (nwg, cl, ns) in sorted(bfp_GQ_CONFIGS.items()):
		lines.append(f"if (bn == {bn} && nwg == {nwg} && cl == {cl} && nstage == {ns}) "
					 f"{{ launch_gq<{bn}, {nwg}, {ns}, {cl}>(W, x, out, M, N, K); return; }}")
	return bfp_GQ_SRC.replace("@@GQ_DISPATCH@@", "\n  ".join(dict.fromkeys(lines)))


def bfp__gq_bn(m):
	return 64 if m <= 64 else 128 if m <= 128 else 256


def bfp__run_gq(x, layer, m, n, k, state):
	nwg, cl, ns = bfp_GQ_CONFIGS[(layer, bfp__gq_bn(m))]
	out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
	bfp__get_ext().gq(state["raw"][layer], x, out, m, n, k, bfp__gq_bn(m), nwg, cl, ns)
	return out


bfp_WIDE_CONFIGS = {
	("pooler", 64, 1): (1, 2, 8), ("unpooler", 64, 1): (1, 1, 8), ("qkv_gate", 64, 1): (1, 3, 8), ("o", 64, 1): (1, 1, 8),
	("pooler", 128, 1): (1, 2, 7), ("unpooler", 128, 1): (1, 1, 7), ("qkv_gate", 128, 1): (1, 3, 7), ("o", 128, 1): (1, 1, 7),
	("pooler", 128, 2): (2, 1, 5), ("unpooler", 128, 2): (4, 1, 4), ("qkv_gate", 128, 2): (1, 1, 7), ("o", 128, 2): (4, 1, 4),
	("router", 64, 1): (1, 32, 4), ("router", 128, 1): (1, 32, 4), ("router", 128, 2): (1, 16, 4),
}


def bfp__wide_key(m):
	return (64, 1) if m <= 64 else (128, 1) if m <= 128 else (128, 2)


def bfp__wide_src(sm90):
	lines = []
	for (layer, tok, nz), (nwg, splits, stages) in sorted(bfp_WIDE_CONFIGS.items()):
		hl = layer == "router"
		ot = "float" if hl else "__nv_bfloat16"
		lines.append(f"if (nwg == {nwg} && tok == {tok} && hl == {int(hl)}) "
					 f"{{ launch_wide<{nwg}, {tok}, {stages}, {str(hl).lower()}, {ot}>(Wst, x, out, ws, counters, ptab, pmax, base4, "
					 f"M, N, K, splits); return; }}")
	return bfp_WIDE_SRC.replace("@@WIDE_DISPATCH@@", "\n  ".join(dict.fromkeys(lines)))


def bfp__get_ext():
	global bfp__ext
	if bfp__ext is None:
		major, minor = torch.cuda.get_device_capability()
		sm90 = major >= 9
		arch = f"{major}{minor}a" if sm90 else f"{major}{minor}"
		common = bfp_CUDA_SRC.replace("@@MBAR@@", bfp_MBAR_HELPERS).replace("@@BODY@@", bfp_WG_HELPERS if sm90 else "")
		defs = bfp_wgmma_defs([8, 16, 32, 64, 128]) if sm90 else ""
		cuda_src = (common + defs + bfp__tma_srcs(sm90) + bfp_MAP_SRC + bfp__gemm_src(sm90) + bfp__wide_src(sm90) + bfp__sk2_src(sm90)
					+ bfp__gq_src(sm90))
		bfp__ext = load_inline(
			name=(f"dl_okc_bf16proj_v86y4_{arch}_S2r" + (f"_dly{bfp__SK2_DELAY}" if bfp__SK2_DELAY else "")) + "_S2r",
			cpp_sources="#include <torch/extension.h>\n" + bfp_CPP_SRC,
			cuda_sources=cuda_src,
			functions=["skinny_tma_a", "gemm90", "wide", "sk2", "gq", "sk2f", "sk2_set_pdl"],
			extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"] + ([f"-DSK2_DELAY_ESC={bfp__SK2_DELAY}"] if bfp__SK2_DELAY else []),
			no_implicit_headers=True,
			verbose=False,
		)
	return bfp__ext


def bfp_pack_fragments(w: torch.Tensor) -> torch.Tensor:
	n, k = w.shape
	t = w.view(n // 16, 2, 8, k // 16, 2, 4, 2)
	t = t.permute(0, 3, 2, 5, 4, 1, 6)
	return t.contiguous().view(n // 16, k // 16, 32, 8)


def bfp_pack_compressed(w: torch.Tensor):
	n, k = w.shape
	if n % 16 or k % 64:
		return None
	bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
	hi = bits >> 8
	e71 = hi & 0x7F
	hist = torch.bincount(e71.flatten(), minlength=128)
	win = torch.stack([hist[b:b + 8].sum() for b in range(121)])
	base = int(win.argmax())
	o = (e71 - base).clamp(0, 7)
	code = ((hi >> 7) << 3) | o
	dec_hi = ((hi >> 7) << 7) | (base + o)
	dec = ((dec_hi << 8) | (bits & 0xFF)).to(torch.int16).view(torch.bfloat16)
	esc = (e71 < base) | (e71 > base + 7)
	n_esc = int(esc.sum())
	if n_esc > n * k // 200:
		return None
	rows, cols = esc.nonzero(as_tuple=True)
	wtrue = w[rows, cols].float()
	wdec = dec[rows, cols].float()
	delta = wtrue - wdec
	if not bool(((wdec + delta) == wtrue).all()):
		return None
	lo_f = bfp_pack_fragments((bits & 0xFF).to(torch.int16).view(torch.bfloat16)).view(torch.int16) & 0xFF
	cd_f = bfp_pack_fragments(code.to(torch.int16).view(torch.bfloat16)).view(torch.int16) & 0xF
	nrg, S = n // 16, k // 16
	lo_f = lo_f.view(nrg, S // 4, 4, 32, 8).to(torch.uint8)
	cd_f = cd_f.view(nrg, S // 4, 4, 32, 8).to(torch.uint8)
	lo_p = lo_f.view(nrg, S // 4, 2, 2, 32, 8).permute(0, 1, 2, 4, 3, 5).reshape(nrg, S // 4, 2, 32, 16)
	cw = (cd_f[..., 0:4] | (cd_f[..., 4:8] << 4))
	cw = cw.permute(0, 1, 3, 2, 4).reshape(nrg, S // 4, 1, 32, 16)
	packed = torch.cat([lo_p, cw], dim=2).transpose(0, 1).contiguous()
	order = torch.argsort(rows * k + cols)
	rows, cols, delta = rows[order], cols[order], delta[order]
	rg_idx = rows // 16
	poff = torch.zeros(nrg + 1, dtype=torch.int32, device=w.device)
	poff[1:] = torch.cumsum(torch.bincount(rg_idx, minlength=nrg), 0).to(torch.int32)
	return {
		"packed": packed,
		"base4": base * 0x01010101,
		"poff": poff,
		"pk": cols.to(torch.int32).contiguous(),
		"pr": (rows % 16).to(torch.int32).contiguous(),
		"pd": delta.to(torch.float32).contiguous(),
		"n_esc": n_esc,
	}


def bfp_build_patch_table(c, n_cfg, k, splits, rg):
	dev = c["pk"].device
	rows_cta = rg * 16
	nrb = n_cfg // rows_cta
	nunits = k // 64
	poff = c["poff"].long()
	nrg_all = poff.numel() - 1
	rgi = torch.repeat_interleave(torch.arange(nrg_all, device=dev), poff[1:] - poff[:-1])
	rows = rgi * 16 + c["pr"].long()
	cols = c["pk"].long()
	keep = rows < n_cfg
	rows, cols, delta = rows[keep], cols[keep], c["pd"][keep]
	unit = cols // 64
	spl = ((unit + 1) * splits + nunits - 1) // nunits - 1
	k_start = (spl * nunits // splits) * 64
	cta = spl * nrb + rows // rows_cta
	ncta = nrb * splits
	counts = torch.bincount(cta, minlength=ncta)
	pmax = int(counts.max().item()) + 1 if rows.numel() else 1
	pmax += pmax % 2
	order = torch.argsort(cta, stable=True)
	cta, rows, cols, delta, k_start = cta[order], rows[order], cols[order], delta[order], k_start[order]
	start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
	start[1:] = torch.cumsum(counts, 0)
	slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
	tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
	tab[:, 0, 0] = counts.to(torch.int32)
	tab[cta, slot, 0] = (((rows % rows_cta) << 16) | (cols - k_start)).to(torch.int32)
	tab[cta, slot, 1] = delta.contiguous().view(torch.int32)
	return tab.contiguous(), pmax


def bfp_build_stream(src, comp, n_cfg, k, splits, rg, wsn, ks):
	dev = src.device
	nw = rg * wsn
	nrb = (n_cfg // 16) // rg
	ar = lambda n: torch.arange(n, device=dev)
	if wsn == 1:
		s_all = (k // 16) // ks
		rb = ar(nrb).view(-1, 1, 1, 1)
		st = ar(s_all).view(1, -1, 1, 1)
		w = ar(nw).view(1, 1, -1, 1)
		rg_idx = rb * rg + w
		if comp:
			u_idx = st * (ks // 4) + ar(ks // 4).view(1, 1, 1, -1)
			return src[rg_idx, u_idx].contiguous()
		s_idx = st * ks + ar(ks).view(1, 1, 1, -1)
		return src[rg_idx, s_idx].contiguous()
	kc = k // splits
	ns = kc // (16 * wsn)
	nst = ns // ks
	sp = ar(splits).view(-1, 1, 1, 1, 1)
	rb = ar(nrb).view(1, -1, 1, 1, 1)
	st = ar(nst).view(1, 1, -1, 1, 1)
	w = ar(nw).view(1, 1, 1, -1, 1)
	rg_idx = rb * rg + w % rg
	if comp:
		ku = ar(ks // 4).view(1, 1, 1, 1, -1)
		u_idx = sp * (kc // 64) + (w // rg) * (ns // 4) + st * (ks // 4) + ku
		out = src[rg_idx, u_idx]
	else:
		j = ar(ks).view(1, 1, 1, 1, -1)
		s_idx = sp * (kc // 16) + (w // rg) * ns + st * ks + j
		out = src[rg_idx, s_idx]
	return out.contiguous()


bfp_SK2_CONFIGS = [
	('o32h_r100', 'o', 8192, 32, 2, 2, 2, 2, 1, 1),
	('o8h_r88', 'o', 8192, 32, 4, 1, 4, 1, 2, 1),
	('pooler', 'pooler', 4096, 32, 4, 1, 8, 1, 2, 1),
	('pooler32_r144', 'pooler', 4096, 32, 2, 2, 2, 2, 1, 1),
	('pooler8h_r72', 'pooler', 4096, 16, 1, 2, 2, 4, 1, 1),
	('qkv16_r176', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1),
	('qkv32_r208', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1),
	('qkv8_r176', 'qkv_gate', 2304, 24, 3, 1, 4, 2, 1, 1),
	('router', 'router', 256, 8, 1, 1, 8, 1, 4, 3),
	('slice8_r192', 'unpooler', 1024, 8, 1, 1, 8, 2, 2, 1),
	('unpooler16h_r100', 'unpooler', 8192, 32, 4, 1, 4, 1, 2, 1),
	('unpooler32_r144', 'unpooler', 8192, 64, 4, 2, 2, 2, 1, 1),
]
bfp_SK2_PICK = {
	('o', 8): 'o8h_r88',
	('o', 16): 'o8h_r88',
	('o', 32): 'o32h_r100',
	('pooler', 8): 'pooler8h_r72',
	('pooler', 16): 'pooler',
	('pooler', 32): 'pooler32_r144',
	('qkv_gate', 8): 'qkv8_r176',
	('qkv_gate', 16): 'qkv16_r176',
	('qkv_gate', 32): 'qkv32_r208',
	('router', 8): 'router',
	('router', 16): 'router',
	('router', 32): 'router',
	('unpooler', 8): 'slice8_r192',
	('unpooler', 16): 'unpooler16h_r100',
	('unpooler', 32): 'unpooler32_r144',
}
bfp_SK2_K = {"pooler": 8192, "unpooler": 4096, "o": 1024, "qkv_gate": 8192, "router": 8192}
bfp_USE_SK2 = True
bfp_WIDE_BF16 = False


def bfp__sk2_name(layer, m):
	return bfp_SK2_PICK[(layer, bfp__sk2_tokr(m))]


def bfp__sk2_tokr(m):
	return 8 if m <= 8 else 16 if m <= 16 else 32


def bfp__sk2_geom(cfg, tokr):
	name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
	hl = layer == "router"
	tu = 2048 if hl else 768
	ups = WSK * UPW
	wby = NWR * WSK * UPW * NT * tu
	xby = ups * tokr * 128
	sst = (xby + wby + 1023) // 1024 * 1024
	nst = -(-(bfp_SK2_K[layer] // (ups * 64)) // CL)
	mt = 2 if tokr == 32 else 1
	toks = 16 * mt
	cp = R + 1
	nesc = 4 if not hl else 1
	rp = R + ((40 - (R % 32)) % 32)
	extra = (1024 + 16 * 16 + 32 + nesc * ((toks * cp + 3) // 4 * 4) * 4 + ((CL - 1) * WSK * toks * rp * 4 if CL > 1 else 0)
			 + 64 * 8 + 128)
	cap = 200
	tail = name.rsplit("_r", 1)
	if len(tail) == 2 and tail[1].isdigit():
		cap = int(tail[1])
	ring = min(cap * 1024, 232448 - extra)
	nstage = max(2, min(16, nst, ring // sst))
	return hl, nstage


def bfp__sk2_src(sm90):
	lines = []
	for ci, cfg in enumerate(bfp_SK2_CONFIGS):
		name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
		for tokr in (8, 16, 32):
			if bfp_SK2_PICK.get((layer, tokr)) != name:
				continue
			hl, nstage = bfp__sk2_geom(cfg, tokr)
			mt = 2 if tokr == 32 else 1
			ot = "float" if hl else "__nv_bfloat16"
			lines.append(f"if (cfg == {ci} && tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, "
						 f"{str(not hl).lower()}, {str(hl).lower()}, {1 if (mt == 2 and not hl and nstage >= 4 and NT == 4) else NACC}, {CL}, {ot}>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }}")
	flines = []
	for ci, cfg in enumerate(bfp_SK2_CONFIGS):
		name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
		if name != "pooler":
			continue
		for tokr in (8, 16, 32):
			hl, nstage = bfp__sk2_geom(cfg, tokr)
			mt = 2 if tokr == 32 else 1
			nacc = 1 if (mt == 2 and nstage >= 4 and NT == 4) else NACC
			flines.append(f"if (tokr == {tokr}) {{ launch_sk2<{mt}, {tokr}, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, true, false, "
						  f"{nacc}, 1, __nv_bfloat16, true>(Ws, x, out, ptab, pmax, base4, M, 4096, 8192, 0, nullptr, "
						  f"reinterpret_cast<const uint8_t*>(Wsr.data_ptr()), outr.data_ptr<float>(), part.data_ptr<float>(), "
						  f"rcnt.data_ptr<int>()); return; }}")
	return (bfp_SK2_SRC.replace("@@SK2_DISPATCH@@", "\n  ".join(lines))
			.replace("@@SK2F_DISPATCH@@", "\n  ".join(flines)))


def bfp_sk2_tileunits(w):
	n, k = w.shape
	t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)
	return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)


def bfp_sk2_compress(w):
	n, k = w.shape
	tu = bfp_sk2_tileunits(w)
	bits = tu.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
	hi = bits >> 8
	low = bits & 0xFF
	e71 = hi & 0x7F
	sign = hi >> 7
	hist = torch.bincount(e71.flatten(), minlength=128)
	win = torch.stack([hist[b:b + 8].sum() for b in range(121)])
	base = int(win.argmax())
	o = (e71 - base).clamp(0, 7)
	code = (sign << 3) | o
	esc = (e71 < base) | (e71 > base + 7)
	if int(esc.sum()) > n * k // 200:
		return None
	T, U = n // 8, k // 64
	c8 = code.to(torch.uint8)
	w0 = c8[..., 0:4] | (c8[..., 4:8] << 4)
	w1 = c8[..., 8:12] | (c8[..., 12:16] << 4)
	codes = torch.cat([w0, w1], dim=-1)
	packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
	idx = esc.nonzero()
	dec_bits = ((((sign << 7) | (base + o)) << 8) | low)[esc]
	wdec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
	wtrue = tu[esc].float()
	delta = wtrue - wdec
	if not bool(((wdec + delta) == wtrue).all()):
		return None
	lane, v = idx[:, 2], idx[:, 3]
	rows = idx[:, 0] * 8 + (lane >> 2)
	cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * ((v >> 1) & 1) + 2 * (lane & 3) + (v & 1)
	return {"packed": packed, "base4": base * 0x01010101, "rows": rows, "cols": cols, "delta": delta.contiguous()}


def bfp_sk2_stream(tub, n_cfg, R, NT, NWR, WSK, UPW):
	dev = tub.device
	U = tub.shape[1]
	ups = WSK * UPW
	ar = lambda v: torch.arange(v, device=dev)
	s = ar(U // ups).view(-1, 1, 1, 1, 1)
	c = ar(n_cfg // R).view(1, -1, 1, 1, 1)
	w = ar(NWR * WSK).view(1, 1, -1, 1, 1)
	uu = ar(UPW).view(1, 1, 1, -1, 1)
	nt = ar(NT).view(1, 1, 1, 1, -1)
	tile = c * (R // 8) + (w // WSK) * NT + nt
	unit = s * ups + (w % WSK) * UPW + uu
	return tub[tile, unit].contiguous()


def bfp_sk2_table(comp, n_cfg, R):
	dev = comp["rows"].device
	rows, cols, delta = comp["rows"], comp["cols"], comp["delta"]
	keep = rows < n_cfg
	rows, cols, delta = rows[keep], cols[keep], delta[keep]
	ncta = n_cfg // R
	cta = rows // R
	counts = torch.bincount(cta, minlength=ncta)
	pmax = int(counts.max().item()) + 1 if rows.numel() else 1
	pmax += pmax % 2
	order = torch.argsort(cta.long() * 65536 + cols.long())
	cta, rows, cols, delta = cta[order], rows[order], cols[order], delta[order]
	start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
	start[1:] = torch.cumsum(counts, 0)
	slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
	tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
	tab[:, 0, 0] = counts.to(torch.int32)
	tab[cta, slot, 0] = (((rows % R) << 16) | cols).to(torch.int32)
	tab[cta, slot, 1] = delta.view(torch.int32)
	return tab.contiguous(), pmax


def bfp_sk2_prepare(weights, state):
	state["sk2"] = {}
	if not (bfp_USE_SK2 and state["sm90"]):
		return
	dev = weights["o"].device
	shared = {}
	for ci, cfg in enumerate(bfp_SK2_CONFIGS):
		name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
		w = weights[layer]
		if layer == "router":
			hi = w.to(torch.bfloat16)
			lo = (w - hi.float()).to(torch.bfloat16)
			T, U = w.shape[0] // 8, w.shape[1] // 64
			tub = torch.cat([bfp_sk2_tileunits(hi).contiguous().view(torch.uint8).reshape(T, U, 1024),
							 bfp_sk2_tileunits(lo).contiguous().view(torch.uint8).reshape(T, U, 1024)], dim=-1)
			stream = bfp_sk2_stream(tub, n_rows, R, NT, NWR, WSK, UPW)
			tab, pmax, b4 = state["dummy"], 0, 0
		else:
			comp = state.setdefault("sk2_comp", {}).get(layer)
			if comp is None:
				comp = bfp_sk2_compress(w.contiguous())
				state["sk2_comp"][layer] = comp
			if comp is None:
				continue
			lkey = (layer, n_rows, R, NT, NWR, WSK, UPW)
			if lkey not in shared:
				shared[lkey] = (bfp_sk2_stream(comp["packed"], n_rows, R, NT, NWR, WSK, UPW),) + tuple(bfp_sk2_table(comp, n_rows, R))
			stream, tab, pmax = shared[lkey]
			b4 = comp["base4"]
		state["sk2"][name] = (ci, stream, tab, pmax, b4, n_rows)
	state.pop("sk2_comp", None)


def bfp__run_sk2(x, layer, m, n, k, state, dg=0, dbg=None):
	name = bfp__sk2_name(layer, m)
	ci, stream, tab, pmax, b4, n_rows = state["sk2"][name]
	out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
	ext = bfp__get_ext()
	ext.sk2_set_pdl(bfp_SK2_PDL)
	ext.sk2(stream, x, out, tab, pmax, b4, m, n, k, ci, bfp__sk2_tokr(m), dg, state["dummy"] if dbg is None else dbg)
	return out


def bfp_fused_pooler_router(x, state):
	m = x.shape[0]
	assert m <= 32 and state.get("sm90") and "pooler" in state["sk2"] and "router" in state["sk2"]
	ci, stream, tab, pmax, b4, n_rows = state["sk2"]["pooler"]
	rstream = state["sk2"]["router"][1]
	if "fused_part" not in state:
		state["fused_part"] = torch.empty(32 * 4 * 32 * 8, dtype=torch.float32, device=x.device)
		state["fused_cnt"] = torch.zeros(32, dtype=torch.int32, device=x.device)
	out = torch.empty((m, 4096), dtype=torch.bfloat16, device=x.device)
	outr = torch.empty((m, 256), dtype=torch.float32, device=x.device)
	ext = bfp__get_ext()
	ext.sk2_set_pdl(bfp_SK2_PDL)
	ext.sk2f(stream, rstream, x, out, outr, tab, pmax, b4, state["fused_part"], state["fused_cnt"], m, bfp__sk2_tokr(m))
	return out, outr


bfp_SK2_PDL = 0


def bfp__mt_key(m):
	return 0 if m == 1 else 1 if m <= 8 else 2 if m <= 16 else 4 if m <= 32 else 8


def bfp_prepare(weights):
	ext = bfp__get_ext()
	dev = weights["qkv_gate"].device
	sm90_ = torch.cuda.get_device_capability()[0] >= 9
	old_paths = not (sm90_ and bfp_USE_SK2)
	state = {"raw": {}, "cnt": {}, "comp": {}, "mid_cnt": {}, "streams": {}, "tabs": {}, "base4": {}}
	state["dummy"] = torch.zeros(2, dtype=torch.int32, device=dev)
	ws_floats = 0
	for (lname, mtk), (splits, rgc, wsn, ks) in bfp_TMA_CONFIGS.items():
		mmax = {0: 1, 1: 8, 2: 16, 4: 32, 8: 64}[mtk]
		ws_floats = max(ws_floats, splits * mmax * bfp_w_rows[lname])
	for (lname, mm), (splits, rgc, wsn, ks) in bfp_TMA_ALT.items():
		ws_floats = max(ws_floats, splits * mm * bfp_w_rows[lname])
	state["ws_shared"] = torch.empty(ws_floats, dtype=torch.float32, device=dev)
	gemm_floats = 0
	for (lname, bn), (nwg, splits, stages) in bfp_GEMM_CONFIGS.items():
		gemm_floats = max(gemm_floats, (bfp_w_rows[lname] // (64 * nwg)) * splits * (nwg * 128) * (bn // 2))
	for (lname, tok, nz), (nwg, splits, stages) in bfp_WIDE_CONFIGS.items():
		gemm_floats = max(gemm_floats, nz * (bfp_w_rows[lname] // (64 * nwg)) * splits * (nwg * 64) * tok)
	state["mid_ws_shared"] = torch.empty(gemm_floats, dtype=torch.float32, device=dev)
	if bfp_GEMM_DIAG:
		state["ws_shared_diag"] = torch.empty(4 * 1024 * 1024, dtype=torch.float32, device=dev)
	for name, w in weights.items():
		if name == "router":
			hi = w.to(torch.bfloat16)
			lo = (w - hi.float()).to(torch.bfloat16)
			state["router_hi_t"] = hi.t().contiguous()
			state["router_lo_t"] = lo.t().contiguous()
			state["router_cat"] = torch.cat([hi, lo], dim=1).contiguous()
			src = torch.stack([bfp_pack_fragments(hi), bfp_pack_fragments(lo)], dim=2).contiguous()
			comp, kk = False, w.shape[1]
			c = None
			nrg_r = w.shape[0] // 16
			u_all = w.shape[1] // 64
			t = src.view(nrg_r, u_all, 4, 2, 32, 8).permute(0, 1, 3, 2, 4, 5).contiguous()
			nwg_r = bfp_WIDE_CONFIGS[("router", 128, 1)][0]
			t = t.view(nrg_r // (4 * nwg_r), 4 * nwg_r, u_all, 2 * 4 * 32 * 8).permute(0, 2, 1, 3).contiguous()
			state["streams"][("router", 0, 4 * nwg_r, 1, 4, w.shape[0])] = t
			for (lname, tok, nz), (nwg, splits, stages) in bfp_WIDE_CONFIGS.items():
				if lname == "router":
					state["cnt"][("router", "wide", tok, nz)] = torch.zeros(w.shape[0] // 16, dtype=torch.int32, device=dev)
		else:
			w = w.contiguous()
			state["raw"][name] = w
			c = bfp_pack_compressed(w) if name in bfp_COMPRESS else None
			if c is not None:
				src, comp = c["packed"].transpose(0, 1).contiguous(), True
				state["base4"][name] = c["base4"]
				del c["packed"]
			else:
				src, comp = bfp_pack_fragments(w), False
			kk = w.shape[1]
		n = w.shape[0]
		state["comp"][name] = comp
		for (lname, mtk), (splits, rgc, wsn, ks) in bfp_TMA_CONFIGS.items():
			if lname != name or not old_paths:
				continue
			n_cfg = 1024 if (name == "unpooler" and mtk <= 1) else n
			key = (name, 0 if wsn == 1 else splits, rgc, wsn, ks, n_cfg)
			if key not in state["streams"]:
				state["streams"][key] = bfp_build_stream(src, comp, n_cfg, kk, splits, rgc, wsn, ks)
			ckey = (name, splits, rgc, wsn, ks, n_cfg)
			if ckey not in state["cnt"]:
				state["cnt"][ckey] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
			if comp and (name, splits, rgc, n_cfg) not in state["tabs"]:
				state["tabs"][(name, splits, rgc, n_cfg)] = bfp_build_patch_table(c, n_cfg, kk, splits, rgc)
		if comp and old_paths:
			for (lname, mm), (splits, rgc, wsn, ks) in bfp_TMA_ALT.items():
				if lname != name:
					continue
				n_cfg = 1024 if (name == "unpooler" and mm <= 8) else n
				key = (name, 0 if wsn == 1 else splits, rgc, wsn, ks, n_cfg)
				if key not in state["streams"]:
					state["streams"][key] = bfp_build_stream(src, comp, n_cfg, kk, splits, rgc, wsn, ks)
				ckey = (name, splits, rgc, wsn, ks, n_cfg)
				if ckey not in state["cnt"]:
					state["cnt"][ckey] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
				if (name, splits, rgc, n_cfg) not in state["tabs"]:
					state["tabs"][(name, splits, rgc, n_cfg)] = bfp_build_patch_table(c, n_cfg, kk, splits, rgc)
		for (lname, tok, nz), (nwg, splits, stages) in bfp_WIDE_CONFIGS.items():
			if lname != name or not comp:
				continue
			rgc = 4 * nwg
			key = (name, 0, rgc, 1, 4, n)
			if key not in state["streams"]:
				state["streams"][key] = bfp_build_stream(src, comp, n, kk, splits, rgc, 1, 4)
			if (name, splits, rgc, n) not in state["tabs"]:
				state["tabs"][(name, splits, rgc, n)] = bfp_build_patch_table(c, n, kk, splits, rgc)
			state["cnt"][(name, "wide", tok, nz)] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
		del src
		state["mid_cnt"][name] = torch.zeros(n // 16, dtype=torch.int32, device=dev)
	state["sm90"] = sm90_
	state["old_paths"] = old_paths
	bfp_sk2_prepare(weights, state)
	if bfp_GEMM_DIAG and state["sm90"]:
		state["wtile"], state["diag_cnt"] = {}, {}
		for layer in bfp_DIAG_LAYERS:
			state["wtile"][layer] = bfp_swizzle_tiles(state["raw"][layer], 128)
			for a_s in (0, 1):
				for sp_ in sorted({bfp_GEMM_CONFIGS[(layer, 128)][1], bfp_GEMM_CONFIGS[(layer, 256)][1], 1}):
					state["diag_cnt"][(layer, a_s, sp_)] = torch.zeros(bfp_w_rows[layer] // 16, dtype=torch.int32, device=dev)
	bfp__selftest(weights, state)
	bfp__autotune(weights, state)
	torch.cuda.empty_cache()
	return state


bfp_ROUTE_BF16 = [(32, "skinny"), (256, "wide")]
bfp_WIDE_SM80_TEST = False
bfp_ROUTE_ROUTER = [(32, "skinny"), (256, "wide")]


def bfp__route(layer, m, sm90):
	for mmax, r in (bfp_ROUTE_ROUTER if layer == "router" else bfp_ROUTE_BF16):
		if m <= mmax:
			if r == "gemm" and not sm90:
				return "torch"
			if r == "wide" and not (sm90 or bfp_WIDE_SM80_TEST):
				return "torch"
			return r
	return "torch"


def bfp__route_key(layer, m, route):
	if route == "sk2":
		return (layer, route, bfp__sk2_name(layer, m), bfp__sk2_tokr(m))
	if route == "skinny":
		return (layer, route, bfp__mt_key(m))
	if route == "wide":
		return (layer, route) + bfp__wide_key(m)
	return (layer, route, 64 if m <= 64 else 128 if m <= 128 else 256)


bfp_SELFTEST_M = (1, 8, 16, 32, 33, 128, 200, 256)


def bfp__selftest(weights, state):
	state["disabled"] = set()
	g = torch.Generator(device=weights["o"].device)
	g.manual_seed(1234)
	for layer, w in weights.items():
		n, k = w.shape
		for m in bfp_SELFTEST_M:
			nn = 1024 if (layer == "unpooler" and m <= 8) else n
			x = torch.randn(m, k, device=w.device, generator=g).to(torch.bfloat16)
			ref = x.double() @ w[:nn].double().T
			if layer != "router":
				ref = ref.to(torch.bfloat16).double()
			tol = 2e-5 if layer == "router" else 5e-3
			for ch in bfp__candidates(layer, m, state):
				if ch[0] == "torch":
					continue
				key = (("skinny_alt", layer, m) if (ch[0] == "skinny" and ch[2][0] == "alt")
					   else bfp__route_key(layer, m, ch[0]))
				try:
					out = bfp__run(ch, x, layer, m, nn, k, state).double()
					torch.cuda.synchronize()
					err = ((out - ref).norm() / ref.norm()).item()
				except RuntimeError:
					err = float("inf")
				if not err < tol:
					state["disabled"].add(key)


def bfp__run_skinny(x, layer, m, n, k, state, cfg, tu_key, dg=0):
	splits, rg, wsn, ks = cfg
	mtk = bfp__mt_key(m)
	out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
	stream = state["streams"][(layer, 0 if wsn == 1 else splits, rg, wsn, ks, n)]
	cnt = state["cnt"][(layer, splits, rg, wsn, ks, n)]
	fn = bfp__get_ext().skinny_tma_a
	if state["comp"][layer]:
		tab, pmax = state["tabs"][(layer, splits, rg, n)]
		fn(stream, x, out, state["ws_shared"], cnt, tab, pmax, state["base4"][layer], m, n, k, k, splits,
		   max(mtk, 1), rg, wsn, 1, bfp_w_rows[layer] // 16, ks, dg)
	else:
		fn(stream, x, out, state["ws_shared"], cnt, state["dummy"], 2, 0, m, n, k, k, splits,
		   max(mtk, 1), rg, wsn, 0, bfp_w_rows[layer] // 16, ks, dg)
	return out


def bfp__run_wide(x, layer, m, n, k, state):
	tok, nz = bfp__wide_key(m)
	nwg, splits, _ = bfp_WIDE_CONFIGS[(layer, tok, nz)]
	rgc = 4 * nwg
	if layer == "router":
		out = torch.empty((m, n), dtype=torch.float32, device=x.device)
		tab, pmax, b4 = state["dummy"], 0, 0
	else:
		out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
		(tab, pmax), b4 = state["tabs"][(layer, splits, rgc, n)], state["base4"][layer]
	bfp__get_ext().wide(state["streams"][(layer, 0, rgc, 1, 4, n)], x, out, state["mid_ws_shared"],
					state["cnt"][(layer, "wide", tok, nz)], tab, pmax, b4, m, n, k, splits, nwg, tok)
	return out


def bfp__run_gemm(x, layer, m, n, k, state):
	bn = 64 if m <= 64 else 128 if m <= 128 else 256
	nwg, splits, _ = bfp_GEMM_CONFIGS[(layer, bn)]
	out = torch.empty((m, n), dtype=torch.float32 if layer == "router" else torch.bfloat16, device=x.device)
	w = state["router_cat"] if layer == "router" else state["raw"][layer]
	bfp__get_ext().gemm90(w, state["dummy"], x, out, state["mid_ws_shared"], state["mid_cnt"][layer], m, n, w.shape[1], k,
					  splits, nwg, bn, 0)
	return out


def bfp__run_torch(x, layer, m, n, k, state):
	if layer == "router":
		acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
		acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
		return acc
	return F.linear(x, state["raw"][layer][:n])


def bfp__run(choice, x, layer, m, n, k, state):
	kind = choice[0]
	if kind == "skinny":
		return bfp__run_skinny(x, layer, m, n, k, state, choice[1], choice[2])
	if kind == "wide":
		return bfp__run_wide(x, layer, m, n, k, state)
	if kind == "sk2":
		return bfp__run_sk2(x, layer, m, n, k, state)
	if kind == "gemm":
		return bfp__run_gemm(x, layer, m, n, k, state)
	if kind == "gq":
		return bfp__run_gq(x, layer, m, n, k, state)
	return bfp__run_torch(x, layer, m, n, k, state)


def bfp__static_choice(layer, m, state):
	route = bfp__route(layer, m, state["sm90"])
	if not state.get("old_paths", True):
		if route == "skinny":
			route = "sk2" if (bfp__sk2_name(layer, m) in state.get("sk2", {})
							  and bfp__route_key(layer, m, "sk2") not in state.get("disabled", ())) else "torch"
		elif route == "wide" and layer != "router" and not bfp_WIDE_BF16:
			route = "torch"
	if route != "torch" and bfp__route_key(layer, m, route) in state.get("disabled", ()):
		route = "gemm" if (layer == "router" and route == "wide" and state["sm90"]
						   and bfp__route_key(layer, m, "gemm") not in state["disabled"]) else "torch"
	if route == "skinny":
		mtk = bfp__mt_key(m)
		return ("skinny", bfp_TMA_CONFIGS[(layer, mtk)], (layer, mtk))
	return (route,)


def bfp__candidates(layer, m, state):
	c = [bfp__static_choice(layer, m, state)]
	if c[0][0] == "skinny" and (layer, m) in bfp_TMA_ALT and ("skinny_alt", layer, m) not in state["disabled"]:
		c.append(("skinny", bfp_TMA_ALT[(layer, m)], ("alt", layer, m)))
	if (c[0][0] == "wide" and layer == "router" and state["sm90"]
			and bfp__route_key(layer, m, "gemm") not in state["disabled"]):
		c.append(("gemm",))
	if (m <= 32 and c[0][0] != "sk2" and bfp__sk2_name(layer, m) in state.get("sk2", {})
			and bfp__route_key(layer, m, "sk2") not in state["disabled"]):
		c.insert(0, ("sk2",))
	if (bfp_USE_GQ and state["sm90"] and 32 < m <= 256 and layer != "router" and (layer, bfp__gq_bn(m)) in bfp_GQ_CONFIGS
			and bfp__route_key(layer, m, "gq") not in state["disabled"]):
		c.insert(0, ("gq",))
	if c[-1][0] != "torch" and all(ch[0] != "torch" for ch in c):
		c.append(("torch",))
	return c


bfp_AUTOTUNE = True
bfp_TUNE_M = (1, 16, 32, 8, 128, 256)


def bfp__autotune(weights, state):
	state["choice"] = {}
	if not bfp_AUTOTUNE:
		return
	dev = weights["o"].device
	flush = torch.ones(64 * 1024 * 1024 // 1024, 1024, dtype=torch.float32, device=dev)
	sink = torch.empty(1024, dtype=torch.float32, device=dev)
	g = torch.Generator(device=dev)
	g.manual_seed(4321)
	reps = 24
	for m in bfp_TUNE_M:
		for layer, w in weights.items():
			n = 1024 if (layer == "unpooler" and m <= 8) else w.shape[0]
			k = w.shape[1]
			cands = bfp__candidates(layer, m, state)
			if len(cands) < 2:
				continue
			x = torch.randn(m, k, device=dev, generator=g).to(torch.bfloat16)
			graphs = []
			for ch in cands:
				bfp__run(ch, x, layer, m, n, k, state)
				torch.cuda.synchronize()
				gr = torch.cuda.CUDAGraph()
				with torch.cuda.graph(gr):
					bfp__run(ch, x, layer, m, n, k, state)
				graphs.append(gr)
			evs = []
			for r in range(reps):
				order = range(len(cands)) if r % 2 == 0 else reversed(range(len(cands)))
				for i in order:
					torch.sum(flush, dim=0, out=sink)
					e0 = torch.cuda.Event(enable_timing=True)
					e1 = torch.cuda.Event(enable_timing=True)
					e0.record()
					graphs[i].replay()
					e1.record()
					evs.append((i, e0, e1))
			torch.cuda.synchronize()
			per = [[] for _ in cands]
			for i, e0, e1 in evs:
				per[i].append(e0.elapsed_time(e1))
			med = [sorted(v)[len(v) // 2] for v in per]
			best = min(range(len(cands)), key=lambda i: med[i])
			state["choice"][(layer, m)] = cands[best]
			state.setdefault("tune_log", []).append((layer, m, [(c[0], round(1000 * v, 2)) for c, v in zip(cands, med)]))
			del graphs
	del flush
	torch.cuda.synchronize()


def bfp__nearby_choice(layer, m, state):
	tm = 1 if m <= 1 else 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 128 if m <= 128 else 256 if m <= 256 else 0
	if not tm:
		return None
	ch = state.get("choice", {}).get((layer, tm))
	if ch is None:
		return None
	if ch[0] == "gq" and (layer, bfp__gq_bn(m)) not in bfp_GQ_CONFIGS:
		return None
	return ch


def bfp_kernel_fn(data, state):
	x = data["x"]
	cfg = data["config"]
	layer, m, n, k = cfg["layer"], cfg["m"], cfg["n"], cfg["k"]
	choice = state.get("choice", {}).get((layer, m)) or bfp__nearby_choice(layer, m, state) or bfp__static_choice(layer, m, state)
	out = bfp__run(choice, x, layer, m, n, k, state)
	if bfp_GEMM_DIAG:
		bfp__diag(x, layer, m, n, k, state, choice)
	return out


def bfp__diag(x, layer, m, n, k, state, choice):
	if choice[0] == "skinny" and m == 1 and layer in ("o", "unpooler") and state["comp"][layer]:
		for dg in (1, 2, 3):
			bfp__run_skinny(x, layer, m, n, k, state, choice[1], choice[2], dg)


def _bfp_prepare(weights, st):
	st["bfp"] = None
	try:
		w5 = {k: weights[k].contiguous() for k in ("qkv_gate", "o", "pooler", "unpooler", "router")}
		st["bfp"] = bfp_prepare(w5)
	except Exception as ex:
		print("bfp disabled:", repr(ex)[:160], flush=True)


_BFP_LAYER = {"qkv": "qkv_gate", "o": "o", "un": "unpooler", "pool": "pooler", "router": "router"}


BFP_PDL_N = 2


PCX_CFG = {}


def _pcx_val(role, T):
	P, d0, g, e = (tuple(PCX_CFG.get((role, T), PCX_CFG.get((role, 0), (BFP_PDL_N, 0, 0, 0)))) + (0,))[:4]
	return (1 << 30) | P | (d0 << 4) | (g << 9) | (e << 14)


def _bfp_pdl(T, role=None):
	global bfp_SK2_PDL
	bfp_SK2_PDL = _pcx_val(role, T) if _pdl(T) else 0


def _bfp_gemm(st, name, x, m, n, k):
	_bfp_pdl(m, name)
	return bfp_kernel_fn({"x": x, "config": {"layer": _BFP_LAYER[name], "m": m, "n": n, "k": k}}, st["bfp"])


_MA_MMAX = 384
_MA_EMAX = _MA_MMAX * 8


WGS_FIXF = 2 * 160 * 4 * 4096 + 2 * 160 * 4 + 136 * 16
WGS_XROWS = _MA_EMAX + 8 * (32 + _MA_EMAX // 32 + 8)


def _df_inter(inter):
	inter[128 * 4096:256 * 4096].view(torch.int16).fill_(-1)
	return inter


def _ma_make_scratch(dev):
	return [torch.zeros(8 + 1024 + _MA_EMAX + 4096, dtype=torch.int32, device=dev),
			torch.zeros(_MA_EMAX + _MA_EMAX * 4096 + WGS_FIXF, dtype=torch.float32, device=dev),
			_df_inter(torch.zeros((_MA_EMAX + 2 * WGS_XROWS) * 4096, dtype=torch.bfloat16, device=dev)),
			torch.zeros(0, dtype=torch.int64, device=dev),
			torch.full((64 * 4096,), -1, dtype=torch.int16, device=dev),
			torch.full((64 * 4096 + 64 * 4 * 256,), -1, dtype=torch.int32, device=dev),
			]

SCRATCH_GUARD = 1 << 16
SCRATCH_SENTINEL = 0x5EADBEEF


def _ma_prepare(weights, st):
	dev = weights["w13"].device
	I = H = 4096
	rb = torch.arange(I // 8, device=dev)
	g = torch.arange(8, device=dev)
	rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
	rowsB = torch.arange(H, device=dev)
	wA, sA, wB, sB = [], [], [], []
	for e in range(32):
		wA.append(_pack_codes(weights["w13"][e].view(torch.uint8), rowsA))
		sA.append(_pack_scales(weights["w13_sf"][e], rowsA))
		wB.append(_pack_codes(weights["w2"][e].view(torch.uint8), rowsB))
		sB.append(_pack_scales(weights["w2_sf"][e], rowsB))
	lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()
		   * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
	lut = (lut | (lut << 16)).to(torch.int32)
	st["ma_w"] = [torch.cat(wA), torch.cat(sA), weights["w13_gs"].float().contiguous(),
				  torch.cat(wB), torch.cat(sB), weights["w2_gs"].float().contiguous(),
				  lut.contiguous(), weights["post_expert_norm"].contiguous(),
				  torch.cat([_fat_order(x, y) for x, y in zip(wA, sA)]),
				  torch.cat([_fat_order(x, y) for x, y in zip(wB, sB)]),
				  torch.cat([_unit_order(x, y) for x, y in zip(wA, sA)]),
				  torch.cat([_unit_order(x, y) for x, y in zip(wB, sB)])]
	if "_wgs_on" in globals() and _wgs_on():
		st["ma_w"].append(torch.cat([_wgs_copy(weights["w13"][e].view(torch.uint8), weights["w13_sf"][e], _kperm_rows(rowsA), _MA_SC6W)
									 for e in range(32)]))
		st["ma_w"].append(torch.cat([_wgs_copy(weights["w2"][e].view(torch.uint8), weights["w2_sf"][e], rowsB, _MA_SC6W)
									 for e in range(32)]))
	st["ma_scratch"] = [_guarded(t) for t in _ma_make_scratch(dev)]


def _to_i32(x64):
	x64 = x64 & 0xFFFFFFFF
	return (x64 - (x64 >= 2**31).to(torch.int64) * 2**32).to(torch.int32)


def _repack_q(wp, interleave):
	E, R, _ = wp.shape
	if interleave:
		wp = wp.view(E, 2, R // 32, 16, 2048).transpose(1, 2).reshape(E, R, 2048)
	x = wp.view(E, R // 16, 16, 256, 8).permute(0, 1, 3, 2, 4).to(torch.int64)
	B3 = x[..., :8, :4]
	B2 = x[..., 8:, :4]
	B1 = x[..., :8, 4:]
	B0 = x[..., 8:, 4:]
	w = ((B0 & 15) | ((B1 & 15) << 4) | ((B2 & 15) << 8) | ((B3 & 15) << 12)
		 | ((B0 >> 4) << 16) | ((B1 >> 4) << 20) | ((B2 >> 4) << 24) | ((B3 >> 4) << 28))
	w = _to_i32(w).reshape(E, R // 16, 64, 4, 32).permute(0, 1, 2, 4, 3).contiguous()
	return w


def _repack_s(sf, interleave):
	E, R, _ = sf.shape
	if interleave:
		sf = sf.view(E, 2, R // 32, 16, 256).transpose(1, 2).reshape(E, R, 256)
	x = sf.view(E, R // 16, 16, 64, 4).permute(0, 1, 3, 2, 4)
	return torch.cat([x[:, :, :, :8, :], x[:, :, :, 8:, :]], dim=-1).contiguous()


@triton.jit
def _gemm_splitk(X, W, P, T, N, K, KSPLIT: tl.constexpr, BN: tl.constexpr, BT: tl.constexpr,
				 BK: tl.constexpr, USE_PDL: tl.constexpr = False):
	pn = tl.program_id(0)
	ps = tl.program_id(1)
	pt = tl.program_id(2)
	rn = pn * BN + tl.arange(0, BN)
	rt = pt * BT + tl.arange(0, BT)
	rk = tl.arange(0, BK)
	kbase = ps * KSPLIT
	w_ptr = W + rn[:, None].to(tl.int64) * K + (kbase + rk)[None, :]
	x_ptr = X + rt[None, :] * K + (kbase + rk)[:, None]
	tmask = rt[None, :] < T
	acc = tl.zeros([BN, BT], dtype=tl.float32)
	if USE_PDL:
		tl.extra.cuda.gdc_launch_dependents()
		tl.extra.cuda.gdc_wait()
	for _k in range(0, KSPLIT, BK):
		w = tl.load(w_ptr)
		x = tl.load(x_ptr, mask=tmask, other=0.0)
		acc = tl.dot(w, x, acc)
		w_ptr += BK
		x_ptr += BK
	tl.store(P + ps * T * N + rt[None, :] * N + rn[:, None], acc, mask=tmask)


@triton.jit
def _gemm_splitk_ng(X, G, W, P, T, N, K, KSPLIT: tl.constexpr, BN: tl.constexpr, BT: tl.constexpr,
					BK: tl.constexpr, USE_PDL: tl.constexpr = False):
	pn = tl.program_id(0)
	ps = tl.program_id(1)
	pt = tl.program_id(2)
	rn = pn * BN + tl.arange(0, BN)
	rt = pt * BT + tl.arange(0, BT)
	rk = tl.arange(0, BK)
	kbase = ps * KSPLIT
	w_ptr = W + rn[:, None].to(tl.int64) * K + (kbase + rk)[None, :]
	x_ptr = X + rt[None, :] * K + (kbase + rk)[:, None]
	g_ptr = G + rt[None, :] * K + (kbase + rk)[:, None]
	tmask = rt[None, :] < T
	acc = tl.zeros([BN, BT], dtype=tl.float32)
	if USE_PDL:
		tl.extra.cuda.gdc_launch_dependents()
		tl.extra.cuda.gdc_wait()
	for _k in range(0, KSPLIT, BK):
		w = tl.load(w_ptr)
		x = tl.load(x_ptr, mask=tmask, other=0.0).to(tl.float32)
		gt = tl.load(g_ptr, mask=tmask, other=0.0)
		x3 = tl.reshape(x, [BK // 64, 64, BT])
		r = tl.rsqrt(tl.sum(x3 * x3, 1) / 64.0 + 1e-5)
		xn = tl.reshape(x3 * r[:, None, :], [BK, BT]) * tl.sigmoid(gt)
		acc = tl.dot(w, xn.to(tl.bfloat16), acc)
		w_ptr += BK
		x_ptr += BK
		g_ptr += BK
	tl.store(P + ps * T * N + rt[None, :] * N + rn[:, None], acc, mask=tmask)


@triton.jit
def _normgate(X, G, OUT, USE_PDL: tl.constexpr = False):
	t = tl.program_id(0)
	h = tl.arange(0, 16)[:, None]
	d = tl.arange(0, 64)[None, :]
	if USE_PDL:
		tl.extra.cuda.gdc_launch_dependents()
		tl.extra.cuda.gdc_wait()
	x = tl.load(X + t * 1024 + h * 64 + d).to(tl.float32)
	x = x * tl.rsqrt(tl.sum(x * x, 1) / 64.0 + 1e-5)[:, None]
	x = x * tl.sigmoid(tl.load(G + t * 1024 + h * 64 + d))
	tl.store(OUT + t * 1024 + h * 64 + d, x.to(tl.bfloat16))


def dense_ng(x, gate, w, T, state=None):
	N, K = w.shape
	if T > 32 or (state is not None and state.get("mm_pick", {}).get((_bucket(T), "o"), False)):
		xn = torch.empty((T, K), device=x.device, dtype=torch.bfloat16)
		_normgate[(T,)](x, gate, xn, num_warps=4, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
		return dense(xn, w, T, state, "o")
	BN, BK = 64, 128
	BT = 16 if T <= 16 else 32
	S = 1
	P = torch.empty((S, T, N), device=x.device, dtype=torch.float32)
	grid = (N // BN, S, triton.cdiv(T, BT))
	_gemm_splitk_ng[grid](x, gate, w, P, T, N, K, KSPLIT=K // S, BN=BN, BT=BT, BK=BK, num_warps=4, num_stages=4, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	return P, S


TUNED_T = (1, 8, 16, 32, 128, 256)


def _bucket(T):
	for t in TUNED_T:
		if T <= t:
			return t
	return TUNED_T[-1]


BFP_MAX_T = 32


def dense(x, w, T, state=None, name=None):
	N, K = w.shape
	pick = state.get("mm_pick", {}).get((_bucket(T), name), False) if state is not None else False
	if pick == "bfp" and T <= BFP_MAX_T and name in _BFP_LAYER and state.get("bfp") is not None:
		return _bfp_gemm(state, name, x, T, N, K).view(1, T, N), 1
	if pick is True or pick == "bfp":
		out = torch.mm(x, w.t(), out_dtype=torch.float32)
		return out.view(1, T, N), 1
	if T > 32:
		out = torch.mm(x, w.t(), out_dtype=torch.float32)
		return out.view(1, T, N), 1
	BN, BK = 64, 128
	BT = 16 if T <= 16 else 32
	tiles = (N // BN) * triton.cdiv(T, BT)
	S = 1
	while tiles * S * 2 <= 600 and K // (S * 2) >= 2 * BK:
		S *= 2
	P = torch.empty((S, T, N), device=x.device, dtype=torch.float32)
	grid = (N // BN, S, triton.cdiv(T, BT))
	_gemm_splitk[grid](x, w, P, T, N, K, KSPLIT=K // S, BN=BN, BT=BT, BK=BK, num_warps=4, num_stages=4, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	return P, S


@triton.jit
def _f32_to_e4m3(x):
	x = tl.minimum(tl.maximum(x, -448.0), 448.0)
	bits = x.to(tl.int32, bitcast=True)
	sign = (bits >> 24) & 0x80
	a = tl.abs(x)
	sub = (a * 512.0 + 0.5).to(tl.int32)
	ab = a.to(tl.int32, bitcast=True)
	r = ab + 0x7FFFF + ((ab >> 20) & 1)
	r = r & 0x7FF00000
	e = (r >> 23) - 120
	m = (r >> 20) & 7
	nrm = (e << 3) | m
	nrm = tl.minimum(nrm, 0x7E)
	code = tl.where(a < 0.015625, sub, nrm)
	return code | sign


@triton.jit
def _qk_prep(P, S: tl.constexpr, T, POS, LOC, INVF, KC, VC, KS, VS, QOUT, Q8OUT, GOUT, qk_factor,
			 ROPE: tl.constexpr, USE_PDL: tl.constexpr = False):
	t = tl.program_id(0)
	base = P + t * 2304
	hq = tl.arange(0, 16)[:, None]
	hk = tl.arange(0, 2)[:, None]
	i = tl.arange(0, 32)[None, :]
	d = tl.arange(0, 64)[None, :]
	qe = tl.zeros([16, 32], dtype=tl.float32)
	qo = tl.zeros([16, 32], dtype=tl.float32)
	ke = tl.zeros([2, 32], dtype=tl.float32)
	ko = tl.zeros([2, 32], dtype=tl.float32)
	v = tl.zeros([2, 64], dtype=tl.float32)
	g = tl.zeros([1024], dtype=tl.float32)
	gi = tl.arange(0, 1024)
	if USE_PDL:
		tl.extra.cuda.gdc_launch_dependents()
		tl.extra.cuda.gdc_wait()
	for s in range(S):
		b = base + s * T * 2304
		qe += tl.load(b + hq * 64 + 2 * i)
		qo += tl.load(b + hq * 64 + 2 * i + 1)
		ke += tl.load(b + 1024 + hk * 64 + 2 * i)
		ko += tl.load(b + 1024 + hk * 64 + 2 * i + 1)
		v += tl.load(b + 1152 + hk * 64 + d)
		g += tl.load(b + 1280 + gi)
	rq = tl.rsqrt(tl.sum(qe * qe + qo * qo, 1) / 64.0 + 1e-5)[:, None]
	rk = tl.rsqrt(tl.sum(ke * ke + ko * ko, 1) / 64.0 + 1e-5)[:, None]
	qe = qe * rq
	qo = qo * rq
	ke = ke * rk
	ko = ko * rk
	if ROPE:
		pos = tl.load(POS + t).to(tl.float32)
		ang = pos * tl.load(INVF + i)
		c = tl.cos(ang)
		sn = tl.sin(ang)
		qe, qo = qe * c - qo * sn, qe * sn + qo * c
		ke, ko = ke * c - ko * sn, ke * sn + ko * c
	qb = QOUT + t * 1024 + hq * 64 + 2 * i
	tl.store(qb, (qe * qk_factor).to(tl.bfloat16))
	tl.store(qb + 1, (qo * qk_factor).to(tl.bfloat16))
	q8b = Q8OUT + t * 1024 + hq * 64 + 2 * i
	tl.store(q8b, _f32_to_e4m3(qe).to(tl.uint8))
	tl.store(q8b + 1, _f32_to_e4m3(qo).to(tl.uint8))
	tl.store(GOUT + t * 1024 + gi, g)
	loc = tl.load(LOC + t).to(tl.int64)
	kinv = 1.0 / tl.load(KS)
	vinv = 1.0 / tl.load(VS)
	kb = KC + loc * 128 + hk * 64 + 2 * i
	tl.store(kb, _f32_to_e4m3(ke * kinv).to(tl.uint8))
	tl.store(kb + 1, _f32_to_e4m3(ko * kinv).to(tl.uint8))
	tl.store(VC + loc * 128 + hk * 64 + d, _f32_to_e4m3(v * vinv).to(tl.uint8))


@triton.jit
def _attn_split(Q, KC, VC, PT, SEQ, KS, ACC, ML, pt_stride, page_size, window, sm_scale,
				L: tl.constexpr, NSPLIT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
				SLIDING: tl.constexpr):
	b = tl.program_id(0)
	s = tl.program_id(1)
	seq = tl.load(SEQ + b)
	m_off = tl.arange(0, BM)
	l_idx = m_off // 8
	hh = m_off % 8
	row_ok = m_off < L * 8
	qpos = seq + l_idx
	d = tl.arange(0, 64)
	qrow = (b * L + l_idx) * 16 + hh
	q0 = tl.load(Q + qrow[:, None] * 64 + d[None, :], mask=row_ok[:, None], other=0.0).to(tl.float16)
	q1 = tl.load(Q + (qrow + 8)[:, None] * 64 + d[None, :], mask=row_ok[:, None], other=0.0).to(tl.float16)
	total = seq + L
	if SLIDING:
		lo = tl.maximum(seq - window + 1, 0)
	else:
		lo = seq * 0
	n = total - lo
	per = tl.cdiv(tl.cdiv(n, NSPLIT), BN) * BN
	kst = lo + s * per
	ken = tl.minimum(total, kst + per)
	scale = sm_scale * 256.0 * tl.load(KS) * 1.4426950408889634
	m0 = tl.full([BM], float("-inf"), dtype=tl.float32)
	m1 = tl.full([BM], float("-inf"), dtype=tl.float32)
	l0 = tl.zeros([BM], dtype=tl.float32)
	l1 = tl.zeros([BM], dtype=tl.float32)
	a0 = tl.zeros([BM, 64], dtype=tl.float32)
	a1 = tl.zeros([BM, 64], dtype=tl.float32)
	for kb in range(kst, ken, BN):
		offs = kb + tl.arange(0, BN)
		kv_ok = offs < ken
		page = tl.load(PT + b * pt_stride + offs // page_size, mask=kv_ok, other=0)
		row = page.to(tl.int64) * page_size + offs % page_size
		kptr = row[:, None] * 128 + d[None, :]
		ok = kv_ok[None, :] & (offs[None, :] <= qpos[:, None])
		if SLIDING:
			ok = ok & (offs[None, :] > qpos[:, None] - window)
		k8 = tl.load(KC + kptr, mask=kv_ok[:, None], other=0).to(tl.int32)
		k16 = (((k8 & 0x7F) << 7) | ((k8 & 0x80) << 8)).to(tl.int16).to(tl.float16, bitcast=True)
		k8b = tl.load(KC + kptr + 64, mask=kv_ok[:, None], other=0).to(tl.int32)
		k16b = (((k8b & 0x7F) << 7) | ((k8b & 0x80) << 8)).to(tl.int16).to(tl.float16, bitcast=True)
		v8 = tl.load(VC + kptr, mask=kv_ok[:, None], other=0).to(tl.int32)
		v16 = (((v8 & 0x7F) << 7) | ((v8 & 0x80) << 8)).to(tl.int16).to(tl.float16, bitcast=True)
		v8b = tl.load(VC + kptr + 64, mask=kv_ok[:, None], other=0).to(tl.int32)
		v16b = (((v8b & 0x7F) << 7) | ((v8b & 0x80) << 8)).to(tl.int16).to(tl.float16, bitcast=True)
		sc = tl.where(ok, tl.dot(q0, tl.trans(k16)) * scale, float("-inf"))
		mn = tl.maximum(m0, tl.max(sc, 1))
		mu = tl.where(mn == float("-inf"), 0.0, mn)
		p = tl.exp2(sc - mu[:, None])
		al = tl.exp2(m0 - mu)
		l0 = l0 * al + tl.sum(p, 1)
		a0 = a0 * al[:, None] + tl.dot(p.to(tl.float16), v16)
		m0 = mn
		sc = tl.where(ok, tl.dot(q1, tl.trans(k16b)) * scale, float("-inf"))
		mn = tl.maximum(m1, tl.max(sc, 1))
		mu = tl.where(mn == float("-inf"), 0.0, mn)
		p = tl.exp2(sc - mu[:, None])
		al = tl.exp2(m1 - mu)
		l1 = l1 * al + tl.sum(p, 1)
		a1 = a1 * al[:, None] + tl.dot(p.to(tl.float16), v16b)
		m1 = mn
	ob0 = ((b * 2 + 0) * NSPLIT + s) * BM + m_off
	ob1 = ((b * 2 + 1) * NSPLIT + s) * BM + m_off
	tl.store(ACC + ob0[:, None] * 64 + d[None, :], a0)
	tl.store(ACC + ob1[:, None] * 64 + d[None, :], a1)
	tl.store(ML + ob0 * 2, m0)
	tl.store(ML + ob0 * 2 + 1, l0)
	tl.store(ML + ob1 * 2, m1)
	tl.store(ML + ob1 * 2 + 1, l1)


@triton.jit
def _attn_combine(ACC, ML, GATE, VS, OUT, L: tl.constexpr, NSPLIT: tl.constexpr, BM: tl.constexpr,
				  SB: tl.constexpr, NORMGATE: tl.constexpr = True):
	t = tl.program_id(0)
	h = tl.program_id(1)
	b = t // L
	l = t % L
	g = h // 8
	m_row = l * 8 + h % 8
	d = tl.arange(0, 64)
	base = (b * 2 + g) * NSPLIT
	M = tl.full([SB], float("-inf"), dtype=tl.float32)
	for s0 in range(0, NSPLIT, SB):
		sidx = s0 + tl.arange(0, SB)
		sm = sidx < NSPLIT
		M = tl.maximum(M, tl.load(ML + ((base + sidx) * BM + m_row) * 2, mask=sm, other=float("-inf")))
	Mx = tl.max(M, 0)
	Mx = tl.where(Mx == float("-inf"), 0.0, Mx)
	den = tl.zeros([SB], dtype=tl.float32)
	num = tl.zeros([64], dtype=tl.float32)
	for s0 in range(0, NSPLIT, SB):
		sidx = s0 + tl.arange(0, SB)
		sm = sidx < NSPLIT
		rows = (base + sidx) * BM + m_row
		m_s = tl.load(ML + rows * 2, mask=sm, other=float("-inf"))
		l_s = tl.load(ML + rows * 2 + 1, mask=sm, other=0.0)
		w = tl.exp2(m_s - Mx)
		den += w * l_s
		a = tl.load(ACC + rows[:, None] * 64 + d[None, :], mask=sm[:, None], other=0.0)
		num += tl.sum(w[:, None] * a, 0)
	o = num / tl.sum(den, 0) * (256.0 * tl.load(VS))
	if NORMGATE:
		o = o * tl.rsqrt(tl.sum(o * o, 0) / 64.0 + 1e-5)
		gt = tl.load(GATE + t * 1024 + h * 64 + d)
		o = o * tl.sigmoid(gt)
	tl.store(OUT + t * 1024 + h * 64 + d, o.to(tl.bfloat16))


@triton.jit
def _gemm_o(X, G, W, AOUT, SUMS, STREAM, A1, B1, T, N, K: tl.constexpr, BN: tl.constexpr, BT: tl.constexpr,
			BK: tl.constexpr, NORMGATE: tl.constexpr):
	pn = tl.program_id(0)
	pt = tl.program_id(1)
	rn = pn * BN + tl.arange(0, BN)
	rt = pt * BT + tl.arange(0, BT)
	rk = tl.arange(0, BK)
	tmask = rt[None, :] < T
	acc = tl.zeros([BN, BT], dtype=tl.float32)
	w_ptr = W + rn[:, None].to(tl.int64) * K + rk[None, :]
	x_ptr = X + rt[None, :] * K + rk[:, None]
	for _k in range(0, K, BK):
		w = tl.load(w_ptr)
		if NORMGATE:
			xv = tl.load(x_ptr, mask=tmask, other=0.0).to(tl.float32)
			gv = tl.load(G + rt[None, :] * K + (rk[:, None] + _k))
			xr = tl.reshape(xv, [BK // 64, 64, BT])
			rs = tl.rsqrt(tl.sum(xr * xr, 1) / 64.0 + 1e-5)
			xv = tl.reshape(xr * rs[:, None, :], [BK, BT]) * tl.sigmoid(gv)
			x = xv.to(tl.bfloat16)
		else:
			x = tl.load(x_ptr, mask=tmask, other=0.0)
		acc = tl.dot(w, x, acc)
		w_ptr += BK
		x_ptr += BK
	tl.store(AOUT + rt[None, :] * N + rn[:, None], acc, mask=tmask)
	st = tl.load(STREAM + rt[None, :] * N + rn[:, None], mask=tmask, other=0.0)
	a1v, b1v = _gate_ab(A1, rn)
	as_ = a1v[:, None] * st
	ba = b1v[:, None] * acc
	ok = (rt[None, :] < T) + tl.zeros([BN, BT], tl.int1)
	q0 = tl.sum(tl.where(ok, acc * acc, 0.0), 0)
	q1 = tl.sum(tl.where(ok, as_ * as_, 0.0), 0)
	q2 = tl.sum(tl.where(ok, as_ * ba, 0.0), 0)
	q3 = tl.sum(tl.where(ok, ba * ba, 0.0), 0)
	m = rt < T
	tl.atomic_add(SUMS + rt * 4 + 0, q0, mask=m)
	tl.atomic_add(SUMS + rt * 4 + 1, q1, mask=m)
	tl.atomic_add(SUMS + rt * 4 + 2, q2, mask=m)
	tl.atomic_add(SUMS + rt * 4 + 3, q3, mask=m)


@triton.jit
def _bnd1_apply(AOUT, SUMS, STREAM, A1, B1, G, S1OUT, HOUT, N: tl.constexpr, BC: tl.constexpr):
	t = tl.program_id(0)
	c0 = tl.program_id(1) * BC
	offs = c0 + tl.arange(0, BC)
	s0 = tl.load(SUMS + t * 4 + 0)
	s1q = tl.load(SUMS + t * 4 + 1)
	s2q = tl.load(SUMS + t * 4 + 2)
	s3q = tl.load(SUMS + t * 4 + 3)
	r = tl.rsqrt(s0 / N + 1e-8)
	r1 = tl.rsqrt((s1q + 2.0 * r * s2q + r * r * s3q) / N + 1e-5)
	a = tl.load(AOUT + t * N + offs)
	a1v, b1v = _gate_ab(A1, offs)
	s1 = a1v * tl.load(STREAM + t * N + offs) + b1v * a * r
	tl.store(S1OUT + t * N + offs, s1)
	tl.store(HOUT + t * N + offs, (s1 * r1 * (1.0 + tl.load(G + offs).to(tl.float32))).to(tl.bfloat16))


@triton.jit
def _route_a(P, S: tl.constexpr, T, BIAS, IDS, WTS, LS, LIDS, POOL, PSUM, BC: tl.constexpr):
	t = tl.program_id(0)
	j = tl.program_id(1)
	c = j * BC + tl.arange(0, BC)
	pooled = tl.zeros([BC], dtype=tl.float32)
	for s in range(S):
		pooled += tl.load(P + (s * T + t) * 4608 + c)
	tl.store(POOL + t * 4096 + c, pooled)
	tl.atomic_add(PSUM + t, tl.sum(pooled * pooled, 0))
	if j == 0:
		e = tl.arange(0, 256)
		logit = tl.zeros([256], dtype=tl.float32)
		for s in range(S):
			b = P + (s * T + t) * 4608
			logit += tl.load(b + 4096 + e) + tl.load(b + 4352 + e)
		sc = tl.sigmoid(logit * 0.1767766952966369)
		sel = sc + tl.load(BIAS + e)
		k8 = tl.arange(0, 8)
		ids = tl.zeros([8], dtype=tl.int32)
		wv = tl.zeros([8], dtype=tl.float32)
		for k in tl.static_range(8):
			idx = tl.argmax(sel, 0)
			val = tl.sum(tl.where(e == idx, sc, 0.0), 0)
			ids = tl.where(k8 == k, idx, ids)
			wv = tl.where(k8 == k, val, wv)
			sel = tl.where(e == idx, float("-inf"), sel)
		wv = wv / (tl.sum(wv, 0) + 1e-15)
		tl.store(IDS + t * 8 + k8, ids)
		lid = (ids - tl.load(LS) + 256) % 256
		tl.store(LIDS + t * 8 + k8, tl.where(lid < 32, lid, -1))
		tl.store(WTS + t * 8 + k8, wv)


@triton.jit
def _route_b(POOL, PSUM, GPRE, XOUT, BC: tl.constexpr, PERMUTED: tl.constexpr):
	t = tl.program_id(0)
	c = tl.program_id(1) * BC + tl.arange(0, BC)
	r = tl.rsqrt(tl.load(PSUM + t) / 4096.0 + 1e-5)
	x = tl.load(POOL + t * 4096 + c) * r * (1.0 + tl.load(GPRE + c).to(tl.float32))
	if PERMUTED:
		ch = c // 64
		kk = c % 64
		kb = kk // 16
		rr = kk % 16
		po = ((t * 64 + ch) * 4 + (rr % 8) // 2) * 16 + kb * 4 + (rr // 8) * 2 + (rr % 2)
		tl.store(XOUT + po, x.to(tl.bfloat16).to(tl.float16))
	else:
		tl.store(XOUT + t * 4096 + c, x.to(tl.bfloat16))


@triton.jit
def _bnd2_sums(P, S: tl.constexpr, T, NU: tl.constexpr, S1, A2, B2, GPOST, FOUT, SUMS, BC: tl.constexpr):
	t = tl.program_id(0)
	c = tl.program_id(1) * BC + tl.arange(0, BC)
	m = c < NU
	f = tl.zeros([BC], dtype=tl.float32)
	for s in range(S):
		f += tl.load(P + (s * T + t) * NU + c, mask=m, other=0.0)
	f = f * (1.0 + tl.load(GPOST + c).to(tl.float32))
	tl.store(FOUT + t * 8192 + c, f)
	st = tl.load(S1 + t * 8192 + c)
	a2v, b2v = _gate_ab(A2, c)
	as_ = a2v * st
	bf = b2v * f
	tl.atomic_add(SUMS + t * 4 + 0, tl.sum(f * f, 0))
	tl.atomic_add(SUMS + t * 4 + 1, tl.sum(as_ * as_, 0))
	tl.atomic_add(SUMS + t * 4 + 2, tl.sum(as_ * bf, 0))
	tl.atomic_add(SUMS + t * 4 + 3, tl.sum(bf * bf, 0))


@triton.jit
def _bnd2_apply(FOUT, SUMS, S1, A2, B2, GNEXT, SOUT, HOUT, N: tl.constexpr, BC: tl.constexpr):
	t = tl.program_id(0)
	c = tl.program_id(1) * BC + tl.arange(0, BC)
	s0 = tl.load(SUMS + t * 4 + 0)
	s1q = tl.load(SUMS + t * 4 + 1)
	s2q = tl.load(SUMS + t * 4 + 2)
	s3q = tl.load(SUMS + t * 4 + 3)
	r = tl.rsqrt(s0 / N + 1e-8)
	r2 = tl.rsqrt((s1q + 2.0 * r * s2q + r * r * s3q) / N + 1e-5)
	a2v, b2v = _gate_ab(A2, c)
	s2 = a2v * tl.load(S1 + t * N + c) + b2v * tl.load(FOUT + t * N + c) * r
	tl.store(SOUT + t * N + c, s2)
	tl.store(HOUT + t * N + c, (s2 * r2 * (1.0 + tl.load(GNEXT + c).to(tl.float32))).to(tl.bfloat16))


@triton.jit
def _gate_ab(G, offs):
	w = tl.load(G + offs).to(tl.float32) / 0.3
	beta = tl.sigmoid(w)
	alpha = tl.sqrt(tl.maximum(tl.sigmoid(-w) * (1.0 + beta), 1e-3))
	return alpha, beta


@triton.jit
def _boundary1(P, S: tl.constexpr, T, STREAM, A1, B1, G, S1OUT, HOUT, ROUTER_OUT, WRITE_ROUTER: tl.constexpr = False, USE_PDL: tl.constexpr = False):
	t = tl.program_id(0)
	offs = tl.arange(0, 8192)
	a1v, b1v = _gate_ab(A1, offs)
	stv = tl.load(STREAM + t * 8192 + offs)
	gw = 1.0 + tl.load(G + offs).to(tl.float32)
	if USE_PDL:
		tl.extra.cuda.gdc_launch_dependents()
		tl.extra.cuda.gdc_wait()
	a = tl.zeros([8192], dtype=tl.float32)
	for s in range(S):
		a += tl.load(P + (s * T + t) * 8192 + offs)
	n = a * tl.rsqrt(tl.sum(a * a, 0) / 8192.0 + 1e-8)
	s1 = a1v * stv + b1v * n
	tl.store(S1OUT + t * 8192 + offs, s1)
	hh = s1 * tl.rsqrt(tl.sum(s1 * s1, 0) / 8192.0 + 1e-5) * gw
	tl.store(HOUT + t * 8192 + offs, hh.to(tl.bfloat16))
	if WRITE_ROUTER:
		tl.store(ROUTER_OUT + t * 8192 + offs, hh)


@triton.jit
def _route(P, S: tl.constexpr, T, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, PERMUTED: tl.constexpr, USE_PDL: tl.constexpr = False):
	t = tl.program_id(0)
	e = tl.arange(0, 256)
	logit = tl.zeros([256], dtype=tl.float32)
	pooled = tl.zeros([4096], dtype=tl.float32)
	c = tl.arange(0, 4096)
	biasv = tl.load(BIAS + e)
	gpre = 1.0 + tl.load(GPRE + c).to(tl.float32)
	lsv = tl.load(LS)
	if USE_PDL:
		tl.extra.cuda.gdc_launch_dependents()
		tl.extra.cuda.gdc_wait()
	for s in range(S):
		b = P + (s * T + t) * 4608
		logit += tl.load(b + 4096 + e) + tl.load(b + 4352 + e)
		pooled += tl.load(b + c)
	sc = tl.sigmoid(logit * 0.1767766952966369)
	sel = sc + biasv
	k8 = tl.arange(0, 8)
	ids = tl.zeros([8], dtype=tl.int32)
	wv = tl.zeros([8], dtype=tl.float32)
	for k in tl.static_range(8):
		idx = tl.argmax(sel, 0)
		val = tl.sum(tl.where(e == idx, sc, 0.0), 0)
		ids = tl.where(k8 == k, idx, ids)
		wv = tl.where(k8 == k, val, wv)
		sel = tl.where(e == idx, float("-inf"), sel)
	wv = wv / (tl.sum(wv, 0) + 1e-15)
	tl.store(IDS + t * 8 + k8, ids)
	lid = (ids - lsv + 256) % 256
	tl.store(LIDS + t * 8 + k8, tl.where(lid < 32, lid, -1))
	tl.store(WTS + t * 8 + k8, wv)
	x = pooled * tl.rsqrt(tl.sum(pooled * pooled, 0) / 4096.0 + 1e-5) * gpre
	ch = c // 64
	kk = c % 64
	kb = kk // 16
	r = kk % 16
	if PERMUTED:
		po = ((t * 64 + ch) * 4 + (r % 8) // 2) * 16 + kb * 4 + (r // 8) * 2 + (r % 2)
		tl.store(XOUT + po, x.to(tl.bfloat16).to(tl.float16))
	else:
		tl.store(XOUT + t * 4096 + c, x.to(tl.bfloat16))


@triton.jit
def _route_split(POOLED, LOGITS, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, PERMUTED: tl.constexpr, USE_PDL: tl.constexpr = False):
	t = tl.program_id(0)
	e = tl.arange(0, 256)
	c = tl.arange(0, 4096)
	biasv = tl.load(BIAS + e)
	gpre = 1.0 + tl.load(GPRE + c).to(tl.float32)
	lsv = tl.load(LS)
	if USE_PDL:
		tl.extra.cuda.gdc_launch_dependents()
		tl.extra.cuda.gdc_wait()
	logit = tl.load(LOGITS + t * 256 + e)
	pooled = tl.load(POOLED + t * 4096 + c).to(tl.float32)
	sc = tl.sigmoid(logit * 0.1767766952966369)
	sel = sc + biasv
	k8 = tl.arange(0, 8)
	ids = tl.zeros([8], dtype=tl.int32)
	wv = tl.zeros([8], dtype=tl.float32)
	for k in tl.static_range(8):
		idx = tl.argmax(sel, 0)
		val = tl.sum(tl.where(e == idx, sc, 0.0), 0)
		ids = tl.where(k8 == k, idx, ids)
		wv = tl.where(k8 == k, val, wv)
		sel = tl.where(e == idx, float("-inf"), sel)
	wv = wv / (tl.sum(wv, 0) + 1e-15)
	tl.store(IDS + t * 8 + k8, ids)
	lid = (ids - lsv + 256) % 256
	tl.store(LIDS + t * 8 + k8, tl.where(lid < 32, lid, -1))
	tl.store(WTS + t * 8 + k8, wv)
	x = pooled * tl.rsqrt(tl.sum(pooled * pooled, 0) / 4096.0 + 1e-5) * gpre
	ch = c // 64
	kk = c % 64
	kb = kk // 16
	r = kk % 16
	if PERMUTED:
		po = ((t * 64 + ch) * 4 + (r % 8) // 2) * 16 + kb * 4 + (r // 8) * 2 + (r % 2)
		tl.store(XOUT + po, x.to(tl.bfloat16).to(tl.float16))
	else:
		tl.store(XOUT + t * 4096 + c, x.to(tl.bfloat16))


@triton.jit
def _pexp_norm_sum(x_ptr, w_ptr, s_ptr, out_ptr, ids_ptr, TOPK: tl.constexpr, H: tl.constexpr, eps,
				   BLOCK_H: tl.constexpr):
	tok = tl.program_id(0)
	offs = tl.arange(0, BLOCK_H)
	mask = offs < H
	w = 1.0 + tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
	acc = tl.zeros([BLOCK_H], dtype=tl.float32)
	for k in tl.static_range(TOPK):
		if tl.load(ids_ptr + tok * TOPK + k) >= 0:
			x = tl.load(x_ptr + (tok * TOPK + k) * H + offs, mask=mask, other=0.0).to(tl.float32)
			y = x * w
			y = y * tl.rsqrt(tl.sum(y * y, axis=0) / H + eps)
			acc += y * tl.load(s_ptr + tok * TOPK + k).to(tl.float32)
	tl.store(out_ptr + tok * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _boundary2(P, S: tl.constexpr, T, NU: tl.constexpr, S1, A2, B2, GPOST, GNEXT, SOUT, HOUT,
			   USE_PDL: tl.constexpr = False):
	t = tl.program_id(0)
	offs = tl.arange(0, 8192)
	m = offs < NU
	gp = 1.0 + tl.load(GPOST + offs).to(tl.float32)
	gn = 1.0 + tl.load(GNEXT + offs).to(tl.float32)
	a2v, b2v = _gate_ab(A2, offs)
	s1v = tl.load(S1 + t * 8192 + offs)
	if USE_PDL:
		tl.extra.cuda.gdc_launch_dependents()
		tl.extra.cuda.gdc_wait()
	f = tl.zeros([8192], dtype=tl.float32)
	for s in range(S):
		f += tl.load(P + (s * T + t) * NU + offs, mask=m, other=0.0)
	f = f * gp
	n = f * tl.rsqrt(tl.sum(f * f, 0) / 8192.0 + 1e-8)
	s2 = a2v * s1v + b2v * n
	tl.store(SOUT + t * 8192 + offs, s2)
	hh = s2 * tl.rsqrt(tl.sum(s2 * s2, 0) / 8192.0 + 1e-5) * gn
	tl.store(HOUT + t * 8192 + offs, hh.to(tl.bfloat16))



def _graph_time(fn, flush, reps=9):
	fn()
	torch.cuda.synchronize()
	g = torch.cuda.CUDAGraph()
	with torch.cuda.graph(g):
		fn()
	ts = []
	for _ in range(reps):
		_FLUSH_SINK.copy_(flush.sum())
		a = torch.cuda.Event(enable_timing=True)
		b = torch.cuda.Event(enable_timing=True)
		a.record()
		g.replay()
		b.record()
		torch.cuda.synchronize()
		ts.append(a.elapsed_time(b) * 1000.0)
	ts.sort()
	return ts[len(ts) // 2]


_FLUSH_SINK = None


def _calib_bias(st, dev, g, log=False):
	router = st["pr"][D_EXPERT:].float()
	router = router[:N_EXPERTS] + router[N_EXPERTS:]
	gc = torch.Generator(device=dev).manual_seed(987654321)
	h = torch.randn(512, HIDDEN, generator=gc, device=dev)
	h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-5)
	sc = torch.sigmoid(h.double() @ router.double().T * ROUTER_MULT).float()
	idx = torch.arange(LOCAL_EXPERTS, device=dev).float()

	def stats(shape, delta):
		sel = sc + st["bias"]
		sel[:, :LOCAL_EXPERTS] += delta * shape
		ids = sel.topk(TOP_K, dim=-1).indices
		loc = ids < LOCAL_EXPERTS
		rpt = float(loc.float().sum(-1).mean())
		counts = [torch.unique(ids[i:i + 32][loc[i:i + 32]]).numel() for i in range(0, 512, 32)]
		d32 = sum(counts) / len(counts)
		return rpt, d32

	best = None
	for width in (2.0, 3.0, 4.5, 6.0, 9.0):
		shape = torch.exp(-idx / width)
		lo, hi = 0.0, 3.0
		for _ in range(14):
			mid = 0.5 * (lo + hi)
			if stats(shape, mid)[0] < 1.6:
				lo = mid
			else:
				hi = mid
		rpt, d32 = stats(shape, hi)
		if best is None or abs(d32 - 15.7) < abs(best[3] - 15.7):
			best = (shape, hi, rpt, d32)
	st["bias"][:LOCAL_EXPERTS] += best[1] * best[0]
	if log:
		print(f"calib delta {best[1]:.3f} routes/token {best[2]:.2f} experts@32 {best[3]:.1f}", flush=True)


def _tune(st, log=False):
	dev = st["qkv"].device
	global _FLUSH_SINK
	flush = torch.zeros(int(60e6), dtype=torch.float32, device=dev)
	_FLUSH_SINK = torch.zeros((), dtype=torch.float32, device=dev)
	g = torch.Generator(device=dev).manual_seed(12345)
	bias0 = st["bias"].clone()
	_calib_bias(st, dev, g, log)
	st["moe_pick"] = {}
	st["gluev2"] = {}
	st["mm_pick"] = {}
	for T in TUNED_T:
		data = {"stream": torch.randn(T, HIDDEN, generator=g, device=dev),
				"local_start": torch.zeros(1, dtype=torch.int32, device=dev)}
		o_in = (torch.randn(T, 1024, generator=g, device=dev) * 0.1).to(torch.bfloat16)
		if T <= 4:
			want = max(2, int(round(2.57 * T / 1.0)) if T == 1 else 2 * T)
			for _ in range(40):
				_o, _s, _ids = _after_attention(data, st, o_in, None, T)
				if int(((_ids >= 0) & (_ids < LOCAL_EXPERTS)).sum()) >= min(want, 8 * T):
					break
				data["stream"] = torch.randn(T, HIDDEN, generator=g, device=dev)
				o_in = (torch.randn(T, 1024, generator=g, device=dev) * 0.1).to(torch.bfloat16)
		best, bestt, bestv2 = None, 1e30, True
		times, dfltv2 = {}, False
		msg = []
		nloc = ndis = -1
		for name, w, K in (("qkv", st["qkv"], HIDDEN), ("o", st["o"], 1024), ("pr", st["pr"], HIDDEN),
						   ("un", st["unpool_slice"] if T <= 8 else st["unpool"], D_EXPERT)):
			xd = (torch.randn(T, K, generator=g, device=dev) * 0.1).to(torch.bfloat16)
			if st.get("bfp") is not None:
				st["mm_pick"][(T, name)] = "bfp"
				try:
					if name == "pr":
						t_bfp = _graph_time(lambda: (_bfp_gemm(st, "pool", xd, T, D_EXPERT, HIDDEN),
													 _bfp_gemm(st, "router", xd, T, N_EXPERTS, HIDDEN)),
											flush, reps=5)
					else:
						nn = w.shape[0]
						t_bfp = _graph_time(lambda: _bfp_gemm(st, name, xd, T, nn, K), flush, reps=5)
				except Exception:
					t_bfp = 1e30
			else:
				t_bfp = 1e30
			st["mm_pick"][(T, name)] = False
			try:
				t_tri = _graph_time(lambda: dense(xd, w, T, st, name), flush, reps=5)
			except Exception:
				t_tri = 1e30
			st["mm_pick"][(T, name)] = True
			try:
				t_mm = _graph_time(lambda: dense(xd, w, T, st, name), flush, reps=5)
			except Exception:
				t_mm = 1e30
			t_bfpf = 1e30
			if name == "pr" and T <= 32 and st.get("bfp") is not None and "bfp_fused_pooler_router" in globals():
				try:
					t_bfpf = _graph_time(lambda: bfp_fused_pooler_router(xd, st["bfp"]), flush, reps=5)
				except Exception:
					t_bfpf = 1e30
			opts = {False: t_tri, True: t_mm, "bfp": t_bfp, "bfpf": t_bfpf}
			bestp = min(opts, key=lambda p: opts[p])
			st["mm_pick"][(T, name)] = bestp
			if log:
				msg.append(f"{name}{ {False: 'T', True: 'M', 'bfp': 'B', 'bfpf': 'F'}[bestp] }:{opts[bestp]:.0f}")
		cands = ["agent"] if st["ma_ok"] else []
		for moe in cands:
			st["moe_pick"][T] = moe
			for v2 in (False,):
				st["gluev2"][T] = v2
				try:
					t = _graph_time(lambda: _after_attention(data, st, o_in, None, T), flush)
				except Exception as ex:
					if log:
						msg.append(f"{moe[:3]}{2 if v2 else 1}:X{repr(ex)[:40]}")
					continue
				if log:
					msg.append(f"{moe[:3]}{2 if v2 else 1}:{t:.0f}")
					if nloc < 0:
						_o, _s, _ids = _after_attention(data, st, o_in, None, T)
						loc = _ids[(_ids >= 0) & (_ids < LOCAL_EXPERTS)]
						nloc, ndis = int(loc.numel()), int(torch.unique(loc).numel())
				if t < times.get(moe, 1e30):
					times[moe] = t
					if moe == DEFAULT_MOE:
						dfltv2 = v2
				if t < bestt:
					best, bestt, bestv2 = moe, t, v2
		if (DEFAULT_MOE in times and best is not None and best != DEFAULT_MOE
				and times[best] > TUNE_MARGIN * times[DEFAULT_MOE]):
			best, bestv2 = DEFAULT_MOE, dfltv2
		st["moe_pick"][T] = best if best is not None else DEFAULT_MOE
		st["gluev2"][T] = bestv2
		if log:
			print(f"T{T}/{nloc}r{ndis}e " + " ".join(msg), flush=True)
	st["bias"].copy_(bias0)
	st["pbmax"] = 0 if FORCE_PBMAX is None else FORCE_PBMAX
	if log:
		print("tune: pbmax", st["pbmax"], "moe", st["moe_pick"], "gluev2", st["gluev2"], flush=True)
	del flush


def prepare(weights):
	dev = weights["qkv_gate"].device
	router = weights["router"].float()
	hi = router.to(torch.bfloat16)
	lo = (router - hi.float()).to(torch.bfloat16)
	st = {}
	st["router_fp32"] = router.contiguous()
	st["qkv"] = weights["qkv_gate"].contiguous()
	st["o"] = weights["o"].contiguous()
	st["pr"] = torch.cat([weights["pooler"], hi, lo], 0).contiguous()
	st["unpool"] = weights["unpooler"].contiguous()
	st["unpool_slice"] = weights["unpooler"][:1024].contiguous()
	st["gate1"] = weights["attn_residual_gate"].contiguous()
	st["gate2"] = weights["ffn_residual_gate"].contiguous()
	st["g_preffn"] = weights["pre_ffn_norm"].contiguous()
	st["g_preexp"] = weights["pre_expert_norm"].contiguous()
	st["g_postexp"] = weights["post_expert_norm"].contiguous()
	st["g_postffn"] = weights["post_ffn_norm"].contiguous()
	st["g_next"] = weights["next_pre_attn_norm"].contiguous()
	st["bias"] = weights["router_bias"].float().contiguous()
	st["w13q"] = _repack_q(weights["w13"].view(torch.uint8), True)
	st["w13s"] = _repack_s(weights["w13_sf"].view(torch.uint8), True)
	st["gs13"] = weights["w13_gs"].float().contiguous()
	st["w2q"] = _repack_q(weights["w2"].view(torch.uint8), False)
	st["w2s"] = _repack_s(weights["w2_sf"].view(torch.uint8), False)
	st["gs2"] = weights["w2_gs"].float().contiguous()
	st["invf0"] = torch.zeros(32, device=dev)
	st["invf"] = (1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, device=dev).float() / HEAD_DIM))).contiguous()
	errs = []

	def _build(fn):
		try:
			fn()
		except Exception as ex:
			errs.append(ex)

	global _MA_SFX, _MA_SC6W
	_MA_SFX = _MA_SFX_IF_PRMT if (_MA_PRMT_SCALES and _ma_scales_prmt_exact(weights["w13_sf"], weights["w2_sf"])) else ()
	_MA_SC6W = bool(SC6_WGS and _MA_SFX and _wgs_on() and _sc6_ok(weights["w13_sf"], weights["w2_sf"]))
	print(f"[sc6] scales ok -> wgs sc6 {_MA_SC6W}", flush=True)
	st["ma_sfx"] = tuple(_MA_SFX)
	st["ma_ext"] = {}
	ths = [threading.Thread(target=_build, args=(f,)) for f in (_att7, _moe, _moe_tiny, _moe_tiny2, _moe_mid, bfp__get_ext, _graft_glue_module, _graft_b2_module, _sl_cluster_module, lambda: _moe(32))]
	for th in ths:
		th.start()
	for th in ths:
		th.join()
	if errs:
		raise errs[0]
	_ma_prepare(weights, st)
	if _MA_SC6W:
		try:
			for d in (tuple(MOE_DEFINES), tuple(MOE_DEFINES) + ("-DOKC_B4FIN=1",)):
				print("[sc6] regs/local/smem (<false>, <true>)", d[-1], _ma_ext(d + tuple(_MA_SFX)).okc_attrs(), flush=True)
		except Exception as ex:
			print(f"[sc6] attrs failed: {ex!r}"[:200], flush=True)
	_bfp_prepare(weights, st)
	st["nsm"] = torch.cuda.get_device_properties(dev).multi_processor_count
	st["att_ok"] = True
	st["ma_ok"] = True
	st["pbmax"] = 2
	st["moe_pick"] = {}
	try:
		_tune(st, log=_TUNE_LOG)
	except Exception as ex:
		print("tune failed:", repr(ex)[:200], flush=True)
		st["pbmax"] = 2
		st["moe_pick"] = {}
		st["gluev2"] = {}
		st["mm_pick"] = {}
	for k, v in PIN_PICK.items():
		st.setdefault("mm_pick", {})[k] = v
	torch.cuda.synchronize()
	if st.get("att_ok"):
		_attn_selftest(st)
	_check_guards()
	return st


def _attn_cfg(B, L, sliding):
	BM = 16 if L == 1 else 64
	if sliding:
		nsplit = max(1, min(32, 264 // B))
	else:
		nsplit = max(1, min(132, 528 // B))
	return BM, nsplit


_INV_FREQ_CACHE = {}


def _inv_freq(theta, device):
	key = (float(theta), str(device))
	t = _INV_FREQ_CACHE.get(key)
	if t is None:
		if theta:
			t = 1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))
		else:
			t = torch.zeros(32, device=device)
		_INV_FREQ_CACHE[key] = t.float().contiguous()
	return t


def _launch7(data, dbg=None, _mod=None, pdl=None, **override):
	cfg = data["config"]
	B, L = cfg["batch"], cfg["q_len"]
	hq, hkv, d, P = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
	qkv = data["qkv"]
	device = qkv.device
	pairs = hkv // 2
	window = cfg["window"]
	page_table = data["page_table"]
	out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
	plan = _plan7(B, pairs, L, window, page_table.shape[1], P, device)
	tuned = _tuned7(B, L, window, pairs, page_table.shape[1], P, device)
	if tuned and not override:
		override = tuned
	if override:
		plan = dict(plan, **override)
		if "cs" in override and override["cs"] > 1:
			plan["flat"] = 0
			if "ncl" not in override:
				plan["ncl"] = max(1, plan["n_splits"] // override["cs"])
			plan["n_splits"] = plan["cs"] * plan["ncl"]
			if "nc" not in override:
				plan["nc"] = max(1, min(plan["ncl"], 4))
		elif "n_splits" in override and "nc" not in override:
			plan["nc"] = 1 if plan["flat"] else max(1, min(plan["n_splits"], 4))
	n_splits, flat, cs, ncl, nc = plan["n_splits"], plan["flat"], plan["cs"], plan["ncl"], plan["nc"]
	if flat:
		coop = int(plan.get("coop", int(OKC_FLATCOOP and L == 8 and
										n_splits * pairs <= 2 * _num_sms7(device))))
	else:
		coop = int(plan.get("coop", 0 if (cs > 1 or n_splits < 64) else
							int(n_splits * B * pairs <= 2 * _num_sms7(device))))
	w0 = int(plan.get("w0", (OKC_W0_L1 if L == 1 else OKC_W0_L8) if (flat and (coop or L == 1)) else
					  (OKC_W0_PR if (coop and not flat and B * pairs == 1) else 1024)))
	use_pdl = OKC_PDL if pdl is None else bool(pdl)
	tma = int(plan.get("tma", 0)) | (coop << 1) | (min(max(w0, 0), 4095) << 2) | (int(use_pdl) << 16)
	if flat or cs <= 1:
		cs, ncl = 0, 1
	ws_acc, ws_l, ws_cnt = _workspace7(B * pairs * nc * L * 16, device)
	n_ctas = n_splits * (1 if flat else B) * pairs
	scratch, bar = _cluster_bufs7(n_ctas if cs > 1 else 1, L, device)
	scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E
	(_mod or _att7()).run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], page_table,
				  data["k_scale"], data["v_scale"], _inv_freq(cfg["rope_theta"], device), out, ws_acc, ws_l,
				  ws_cnt, B, L, hq, hkv, P, window, 1 if cfg["rope_theta"] else 0, n_splits, flat, nc, scale_log2,
				  dbg, cs, ncl, scratch, bar, tma, *(_PF7 or (0, 0)))
	return out


def _supported7(cfg):
	P = cfg["page_size"]
	return (cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0
			and cfg["q_len"] in (1, 8) and cfg["batch"] <= 512 and P > 0 and (P & (P - 1)) == 0
			and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= 4096)

ATT_HAS_PDL = True


def _decode_attention7(data, state, qkv):
	cfg = data["config"]
	if _kt1g_ok(cfg):
		return _kt1g_attention(data, qkv).view(cfg["batch"] * cfg["q_len"], Q_DIM)
	if _ka5_ok(cfg):
		return _ka5_attention(data, qkv).view(cfg["batch"], Q_DIM)
	if _ka3_ok(cfg):
		return _ka3_attention(data, qkv).view(cfg["batch"] * cfg["q_len"], Q_DIM)
	_w = _ka3j_which(data, cfg)
	if _w is not None:
		return _ka3j_attention(data, qkv, _w).view(cfg["batch"] * cfg["q_len"], Q_DIM)
	pdl = {"pdl": _pdl(cfg["batch"] * cfg["q_len"])} if ATT_HAS_PDL else {}
	global _PF7
	bst = state.get("bfp")
	_PF7 = None
	if bst is not None and "pooler" in bst.get("sk2", {}) and cfg["batch"] * cfg["q_len"] <= 8:
		_ps = bst["sk2"]["pooler"][1]
		_PF7 = (_ps.data_ptr(), min(4 << 20, _ps.numel() * _ps.element_size()))
	out = _launch7({"config": cfg, "qkv": qkv, "seq_lens": data["seq_lens"], "cache_loc": data["cache_loc"],
					"k_cache": data["k_cache"], "v_cache": data["v_cache"], "page_table": data["page_table"],
					"k_scale": data["k_scale"], "v_scale": data["v_scale"]}, **pdl)
	_PF7 = None
	return out.view(cfg["batch"] * cfg["q_len"], Q_DIM)


_GUARDS = []
_GUARDED_IDS = set()


def _guarded(t):
	nbytes = t.numel() * t.element_size()
	words = (nbytes + 3) // 4
	full = torch.full((words + SCRATCH_GUARD,), SCRATCH_SENTINEL, dtype=torch.int32, device=t.device)
	full.view(torch.uint8)[:nbytes].copy_(t.reshape(-1).view(torch.uint8))
	v = full.view(torch.uint8)[:nbytes].view(t.dtype).view(t.shape)
	_GUARDS.append((full, words))
	_GUARDED_IDS.add(id(v))
	return v


def _check_guards():
	torch.cuda.synchronize()
	for full, words in _GUARDS:
		bad = int((full[words:] != SCRATCH_SENTINEL).sum())
		if bad:
			raise RuntimeError(f"a component kernel wrote {bad} words past a {words * 4}-byte buffer")


def _attn_selftest(st):
	dev = torch.device("cuda")
	g = torch.Generator(device=dev).manual_seed(4242)
	nq = st["qkv"].shape[0]
	for window, L, B, ctx, P in ((2048, 1, 1, 3000, 1), (2048, 1, 16, 2500, 1), (2048, 1, 32, 2500, 1),
								 (0, 1, 1, 3000, 1), (0, 1, 16, 1500, 1), (0, 1, 33, 1000, 1),
								 (0, 8, 1, 3000, 1), (0, 8, 16, 1500, 1), (0, 8, 32, 800, 1),
								 (2048, 1, 4, 3000, 64), (0, 8, 4, 3000, 64)):
		cfg = dict(batch=B, q_len=L, num_q_heads=NUM_Q_HEADS, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM, page_size=P, window=window,
				   rope_theta=ROPE_THETA if window else 0.0, qk_scale_factor=5.4730064863875, sm_scale=0.125)
		if not _supported7(cfg):
			continue
		seq = torch.full((B,), ctx, dtype=torch.int32, device=dev)
		per = (ctx + L + P - 1) // P
		pt = torch.arange(B * per, dtype=torch.int32, device=dev).view(B, per)
		pos = (seq[:, None].long() + torch.arange(L, device=dev)).view(B, L)
		loc = (torch.gather(pt.long(), 1, pos // P) * P + pos % P).reshape(-1)
		kc = torch.zeros((B * per, P, 2, 64), dtype=torch.float8_e4m3fn, device=dev)
		vc = torch.zeros_like(kc)
		qkv = (torch.randn(B * L, nq, generator=g, device=dev) * 0.1).to(torch.bfloat16)
		one = torch.ones((), dtype=torch.float32, device=dev)
		_decode_attention7({"config": cfg, "seq_lens": seq, "cache_loc": loc, "k_cache": kc, "v_cache": vc,
							"page_table": pt, "k_scale": one, "v_scale": one}, st, qkv)

def _att_fits7(data, cfg):
	kc, vc = data["k_cache"], data["v_cache"]
	rows = kc.numel() // max(1, cfg["num_kv_heads"] * cfg["head_dim"])
	return (kc.numel() < (1 << 32) and vc.numel() < (1 << 32) and rows < (1 << 31)
			and data["page_table"].numel() < (1 << 31)
			and cfg["batch"] * cfg["q_len"] * QKV_ROWS < (1 << 31)
			and cfg["batch"] * (cfg["num_kv_heads"] // 2) <= 4096)


def _kernel_fn_triton_attn(data, state):
	st2 = dict(state)
	st2["att_ok"] = False
	return kernel_fn(data, st2)


def kernel_fn(data, state):
	cfg = data["config"]
	B, L, T = cfg["batch"], cfg["q_len"], cfg["tokens"]
	agent_attn = state["att_ok"] and _supported7(cfg) and _att_fits7(data, cfg)
	if agent_attn:
		qpick = state.get("mm_pick", {}).get((_bucket(T), "qkv"), True)
		if qpick == "bfp" and T <= BFP_MAX_T and state.get("bfp") is not None:
			qkv = _bfp_gemm(state, "qkv", data["attn_input"], T, state["qkv"].shape[0], HIDDEN)
		elif qpick is True or qpick == "bfp":
			qkv = torch.mm(data["attn_input"], state["qkv"].t())
		else:
			Pq, Sq = dense(data["attn_input"], state["qkv"], T)
			qkv = Pq[0] if Sq == 1 else Pq.sum(0)
			qkv = qkv.to(torch.bfloat16)
		try:
			o_in = _decode_attention7(data, state, qkv)
		except RuntimeError:
			return _kernel_fn_triton_attn(data, state)
		return _after_attention(data, state, o_in, None, T)
	dev = data["attn_input"].device
	x = data["attn_input"]
	sliding = cfg["window"] > 0
	P, S = dense(x, state["qkv"], T)
	q = torch.empty((T, Q_DIM), device=dev, dtype=torch.bfloat16)
	q8 = torch.empty((T, Q_DIM), device=dev, dtype=torch.uint8)
	gate = torch.empty((T, 1024), device=dev, dtype=torch.float32)
	kc = data["k_cache"].view(torch.uint8)
	vc = data["v_cache"].view(torch.uint8)
	_qk_prep[(T,)](P, S, T, data["positions"], data["cache_loc"], state["invf"], kc, vc,
				   data["k_scale"], data["v_scale"], q, q8, gate, cfg["qk_scale_factor"],
				   ROPE=bool(cfg["rope_theta"]), num_warps=4, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	BM, NS = _attn_cfg(B, L, sliding)
	acc = torch.empty((B * 2 * NS * BM, 64), device=dev, dtype=torch.float32)
	ml = torch.empty((B * 2 * NS * BM, 2), device=dev, dtype=torch.float32)
	pt = data["page_table"]
	_attn_split[(B, NS)](q, kc, vc, pt, data["seq_lens"], data["k_scale"], acc, ml,
						 pt.stride(0), cfg["page_size"], cfg["window"], cfg["sm_scale"],
						 L=L, NSPLIT=NS, BM=BM, BN=64, SLIDING=sliding, num_warps=4, num_stages=3)
	o_in = torch.empty((T, Q_DIM), device=dev, dtype=torch.bfloat16)
	_attn_combine[(T, 16)](acc, ml, gate, data["v_scale"], o_in, L=L, NSPLIT=NS, BM=BM,
						   SB=min(64, triton.next_power_of_2(NS)), NORMGATE=False, num_warps=4)
	return _after_attention(data, state, o_in, gate, T)


def _after_attention(data, state, o_in, gate, T):
	dev = o_in.device
	f32 = dict(device=dev, dtype=torch.float32)
	gv = state.get("gluev2", {})
	v2 = gv.get(_bucket(T), False) if FORCE_GLUEV2 is None else FORCE_GLUEV2
	s1 = torch.empty((T, HIDDEN), **f32)
	h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
	hr = torch.empty((T, HIDDEN), **f32) if T <= 8 else None
	if v2:
		a_out = torch.empty((T, HIDDEN), **f32)
		sums = torch.zeros((T, 4), **f32)
		BN, BT, BK = 64, (16 if T <= 16 else 32), 128
		_gemm_o[(HIDDEN // BN, triton.cdiv(T, BT))](
			o_in, gate, state["o"], a_out, sums, data["stream"], state["gate1"], state["gate1"], T, HIDDEN,
			K=1024, BN=BN, BT=BT, BK=BK, NORMGATE=gate is not None, num_warps=4, num_stages=3)
		BC1 = 2048
		_bnd1_apply[(T, HIDDEN // BC1)](a_out, sums, data["stream"], state["gate1"], state["gate1"], state["g_preffn"],
										s1, h, N=HIDDEN, BC=BC1, num_warps=8)
	else:
		if gate is None:
			P, S = dense(o_in, state["o"], T, state, "o")
		else:
			P, S = dense_ng(o_in, gate, state["o"], T, state)
		_boundary1[(T,)](P, S, T, data["stream"], state["gate1"], state["gate1"], state["g_preffn"], s1, h, hr,
						 WRITE_ROUTER=T <= 8, num_warps=state.get('compose_boundary_warps', {}).get(_bucket(T), 16), USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	if T <= 8 and v2:
		_router_input_norm[(T,)](s1, state["g_preffn"], hr, num_warps=8)
	mmp = state.get("mm_pick", {})
	ppick = mmp.get((_bucket(T), "pr"), False)
	P, S = _pool_router_fp32(h, hr, T, state, ppick)
	ids = torch.empty((T, 8), device=dev, dtype=torch.int32)
	lids = torch.empty((T, 8), device=dev, dtype=torch.int32)
	wts = torch.empty((T, 8), **f32)
	use_ma = bool(state["ma_ok"])
	if not use_ma:
		raise RuntimeError("no expert backend: the moe kernel is unavailable")
	xm = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
	if S == -1:
		pooled, logits = P
		_route_split[(T,)](pooled, logits, state["bias"], state["g_preexp"], ids, wts, xm,
						   data["local_start"], lids, PERMUTED=False, num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	elif v2:
		pool = torch.empty((T, D_EXPERT), **f32)
		psum = torch.zeros((T,), **f32)
		BCR = 1024
		_route_a[(T, D_EXPERT // BCR)](P, S, T, state["bias"], ids, wts, data["local_start"], lids, pool, psum,
									   BC=BCR, num_warps=8)
		_route_b[(T, D_EXPERT // BCR)](pool, psum, state["g_preexp"], xm, BC=BCR,
									   PERMUTED=False, num_warps=8)
	else:
		_route[(T,)](P, S, T, state["bias"], state["g_preexp"], ids, wts, xm, data["local_start"], lids,
					 PERMUTED=False, num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	if use_ma:
		m = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
		ext = _moe(T, state)
		if MOE_HAS_PDL:
			ext.okc_set_pdl(1 if _pdl(T) else 0)
		for m0 in range(0, T, _MA_MMAX):
			m1 = min(T, m0 + _MA_MMAX)
			ext.okc_run(state["ma_w"], state["ma_scratch"], xm[m0:m1], lids[m0:m1], wts[m0:m1], m[m0:m1], 0, 32,
						state["nsm"])
	wu = state["unpool_slice"] if T <= 8 else state["unpool"]
	P, S = dense(m, wu, T, state, "un")
	nu = wu.shape[0]
	s2 = torch.empty((T, HIDDEN), **f32)
	out = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
	if v2:
		fbuf = torch.zeros((T, HIDDEN), **f32)
		sums2 = torch.zeros((T, 4), **f32)
		BC2 = 1024
		_bnd2_sums[(T, HIDDEN // BC2)](P, S, T, nu, s1, state["gate2"], state["gate2"], state["g_postffn"], fbuf, sums2,
									   BC=BC2, num_warps=8)
		_bnd2_apply[(T, HIDDEN // BC2)](fbuf, sums2, s1, state["gate2"], state["gate2"], state["g_next"], s2, out,
										N=HIDDEN, BC=BC2, num_warps=8)
	else:
		_boundary2[(T,)](P, S, T, nu, s1, state["gate2"], state["gate2"], state["g_postffn"], state["g_next"],
						 s2, out, num_warps=state.get('compose_boundary_warps', {}).get(_bucket(T), 16), USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	return out, s2, ids


# Portions from vjeux/okc-2026 (Apache-2.0): the base above, and _graft_after_attention below, which is
# Grafted parts are our team's own code (Apache-2.0 submission): glue_cluster_boundary (8-CTA cluster
import ctypes as _C
import hashlib as _hashlib
from functools import lru_cache as _lru_cache
from triton.language.extra.cuda import gdc_wait as _gdc_wait, gdc_launch_dependents as _gdc_launch
from triton.experimental import gluon as _glx
from triton.experimental.gluon import language as _gl

_GRAFT_GLUE_T = TUNED_T
_GRAFT_LT_T = (128, 256)
_GRAFT_ROUTE_EARLY = False

_GRAFT_GLUE_CUDA = r'''
// A3: the base Gluon lane mapping and floating-point operation order, across
// eight 128-thread CTAs. This source is embedded in the single-file candidate.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <stdexcept>
#include <stdint.h>
namespace cg = cooperative_groups;
using BF = __nv_bfloat16;
using TV = tvm::ffi::TensorView;

struct GlueArgs {
  const BF *branch, *post, *pre;
  const float *part, *stream, *alpha, *beta;
  BF *out;
  float *next, *router;
  int rows;
};

__device__ __forceinline__ float ga(float x, float y) {
  float z; asm("add.rn.f32 %0,%1,%2;":"=f"(z):"f"(x),"f"(y)); return z;
}
__device__ __forceinline__ float gm(float x, float y) {
  float z; asm("mul.rn.f32 %0,%1,%2;":"=f"(z):"f"(x),"f"(y)); return z;
}
__device__ __forceinline__ float gf(float x, float y, float a) {
  float z; asm("fma.rn.f32 %0,%1,%2,%3;":"=f"(z):"f"(x),"f"(y),"f"(a)); return z;
}
__device__ __forceinline__ float gb(float x) {
  BF z = __float2bfloat16_rn(x); return __bfloat162float(z);
}
__device__ __forceinline__ float gr(float x, float eps) {
  // start's div.full.f32 by 8192 + eps becomes this FFMA in ptxas SASS.
  float z = gf(x, 0.0001220703125f, eps);
  asm("rsqrt.approx.ftz.f32 %0,%1;":"=f"(z):"f"(z)); return z;
}
template<int V> __device__ __forceinline__ void glf(const float* p, float* x) {
  if constexpr (V == 4) {
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3},[%4];"
      :"=f"(x[0]),"=f"(x[1]),"=f"(x[2]),"=f"(x[3]):"l"(p):"memory");
  } else {
    asm volatile("ld.global.v2.f32 {%0,%1},[%2];"
      :"=f"(x[0]),"=f"(x[1]):"l"(p):"memory");
  }
}
template<int V> __device__ __forceinline__ void glb(const BF* p, float* x) {
  unsigned u[V/2];
  if constexpr (V == 4) {
    asm volatile("ld.global.v2.b32 {%0,%1},[%2];":"=r"(u[0]),"=r"(u[1]):"l"(p):"memory");
  } else {
    asm volatile("ld.global.b32 %0,[%1];":"=r"(u[0]):"l"(p):"memory");
  }
  #pragma unroll
  for (int j=0;j<V/2;j++) {
    x[2*j]=__uint_as_float(u[j]<<16);
    x[2*j+1]=__uint_as_float(u[j]&0xffff0000u);
  }
}
template<int V> __device__ __forceinline__ void gsf(float* p, const float* x) {
  if constexpr (V == 4) {
    asm volatile("st.global.v4.f32 [%0],{%1,%2,%3,%4};"
      ::"l"(p),"f"(x[0]),"f"(x[1]),"f"(x[2]),"f"(x[3]):"memory");
  } else {
    asm volatile("st.global.v2.f32 [%0],{%1,%2};"
      ::"l"(p),"f"(x[0]),"f"(x[1]):"memory");
  }
}
template<int V> __device__ __forceinline__ void gsb(BF* p, const float* x) {
  unsigned u[V/2];
  #pragma unroll
  for(int j=0;j<V/2;j++) {
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(u[j]):"f"(x[2*j+1]),"f"(x[2*j]));
  }
  if constexpr(V==4) {
    asm volatile("st.global.v2.b32 [%0],{%1,%2};"::"l"(p),"r"(u[0]),"r"(u[1]):"memory");
  } else {
    asm volatile("st.global.b32 [%0],%1;"::"l"(p),"r"(u[0]):"memory");
  }
}

template<int N> __device__ __forceinline__ float local_squares(const float (&x)[N]) {
  float q[N/2];
  #pragma unroll
  for(int j=0;j<N/2;j++) q[j]=gf(x[2*j],x[2*j],gm(x[2*j+1],x[2*j+1]));
  // Gluon contracts each even square into its adjacent odd square, then uses
  // the balanced in-thread tree. No sequential sum or reassociation is allowed.
  #pragma unroll
  for(int width=N/2;width>1;width/=2) {
    #pragma unroll
    for(int j=0;j<width/2;j++) q[j]=ga(q[2*j],q[2*j+1]);
  }
  return q[0];
}
__device__ __forceinline__ float butterfly(float x, int first) {
  #pragma unroll
  for(int d=first;d;d>>=1) x=ga(x,__shfl_xor_sync(0xffffffffu,x,d));
  return x;
}
template<int NW,int N>
__device__ __forceinline__ float cluster_squares(const float (&x)[N], float* sm,
                                                cg::cluster_group cluster, int rank) {
  constexpr int warps_per_cta=NW/8;
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  float sum=butterfly(local_squares(x),16);
  if(lane==0 && warp<warps_per_cta) {
    #pragma unroll
    for(int dst=0;dst<8;dst++) {
      volatile float* p=cluster.map_shared_rank(sm,dst);
      p[rank*warps_per_cta+warp]=sum;
    }
  }
  cluster.sync();
  // Each warp independently reads the original 32 (or 16) warp partials and
  // performs the identical descending XOR butterfly. Separate r1/r2 buffers
  // prevent a fast CTA from overwriting a partial still read by a slow CTA.
  float all=sm[lane&(NW-1)];
  return butterfly(all,NW/2);
}

template<int V,int NW,bool POST,bool SLICED,bool ROUTER,bool PRELOADED_BASE>
__global__ __launch_bounds__(128) void glue_cluster_boundary(GlueArgs a) {
  constexpr int logical_threads=NW*32;
  constexpr int per_cta=logical_threads/8;
  constexpr int N=8192/logical_threads;
  constexpr int repeats=N/V;
  cg::cluster_group cluster=cg::this_cluster();
  int rank=cluster.block_rank(), tid=threadIdx.x;
  int logical=rank*per_cta+(tid%per_cta);
  int row=blockIdx.x/8;
  bool active=tid<per_cta;
  float s[N],alpha[N],beta[N],pre[N],post[N],b[N],ns[N];
  __shared__ float partials[2][NW];
  #pragma unroll
  for(int r=0;r<repeats;r++) {
    int col=logical*V+r*logical_threads*V;
    glf<V>(a.stream+row*8192+col,s+r*V);
    glf<V>(a.alpha+col,alpha+r*V);
    glf<V>(a.beta+col,beta+r*V);
    glb<V>(a.pre+col,pre+r*V);
    if constexpr(POST) glb<V>(a.post+col,post+r*V);
    if constexpr(SLICED) {
      if(col>=1024) {
        #pragma unroll
        for(int j=0;j<V;j++) {
          int k=r*V+j;
          // Preserve the signed zero from the post weight as well as the
          // sliced boundary's alpha*stream FMA contraction.
          ns[k]=gf(alpha[k],s[k],gm(beta[k],gm(0.f,post[k])));
        }
        if(active) gsf<V>(a.next+row*8192+col,ns+r*V);
      }
    }
  }
  // DSMEM destinations must exist before the first remote store. All work
  // above this barrier and the dependency wait is independent of the branch.
  cluster.sync();
  asm volatile("griddepcontrol.wait; griddepcontrol.launch_dependents;" ::: "memory");
  #pragma unroll
  for(int r=0;r<repeats;r++) {
    int col=logical*V+r*logical_threads*V;
    if constexpr(SLICED) {
      #pragma unroll
      for(int j=0;j<V;j++) b[r*V+j]=0.f;
      if(col<1024) {
        #pragma unroll
        for(int sk=0;sk<8;sk++) {
          float part[V];glf<V>(a.part+(sk*a.rows+row)*1024+col,part);
          #pragma unroll
          for(int j=0;j<V;j++) b[r*V+j]=ga(b[r*V+j],part[j]);
        }
      }
      #pragma unroll
      for(int j=0;j<V;j++) b[r*V+j]=gb(b[r*V+j]);
    } else {
      glb<V>(a.branch+row*8192+col,b+r*V);
    }
    if constexpr(POST) {
      #pragma unroll
      for(int j=0;j<V;j++) b[r*V+j]=gb(gm(b[r*V+j],post[r*V+j]));
    }
  }
  float r1=gr(cluster_squares<NW>(b,partials[0],cluster,rank),1.e-8f);
  #pragma unroll
  for(int r=0;r<repeats;r++) {
    int col=logical*V+r*logical_threads*V;
    if(!SLICED || col<1024) {
      #pragma unroll
      for(int j=0;j<V;j++) {
        int k=r*V+j;
        float bn=gb(gm(b[k],r1));
        if(SLICED || (PRELOADED_BASE && col<4096))
          ns[k]=gf(alpha[k],s[k],gm(beta[k],bn));
        else
          ns[k]=gf(beta[k],bn,gm(alpha[k],s[k]));
      }
      if(active) gsf<V>(a.next+row*8192+col,ns+r*V);
    }
  }
  float r2=gr(cluster_squares<NW>(ns,partials[1],cluster,rank),1.e-5f);
  #pragma unroll
  for(int r=0;r<repeats;r++) {
    int col=logical*V+r*logical_threads*V;
    float h[V];
    #pragma unroll
    for(int j=0;j<V;j++) h[j]=gm(gm(ns[r*V+j],r2),pre[r*V+j]);
    if(active) {
      gsb<V>(a.out+row*8192+col,h);
      if constexpr(ROUTER) gsf<V>(a.router+row*8192+col,h);
    }
  }
}

template<typename F> void glue_launch(GlueArgs a,F fn,cudaStream_t stream) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim=dim3(a.rows*8);cfg.blockDim=dim3(128);cfg.stream=stream;
  cudaLaunchAttribute attrs[2]{};
  attrs[0].id=cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim={8,1,1};
  attrs[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[1].val.programmaticStreamSerializationAllowed=1;
  cfg.attrs=attrs;cfg.numAttrs=2;
  auto e=cudaLaunchKernelEx(&cfg,fn,a);
  if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
// graft: boundary 1 (attention residual), BF16 [rows, 8192] branch, rows <= 16, optional FP32 router copy.
void b1(TV branch,TV stream,TV pre,TV alpha,TV beta,TV out,TV next,TV router,bool write_router) {
  GlueArgs a{(const BF*)branch.data_ptr(),(const BF*)pre.data_ptr(),(const BF*)pre.data_ptr(),
             (const float*)branch.data_ptr(),(const float*)stream.data_ptr(),
             (const float*)alpha.data_ptr(),(const float*)beta.data_ptr(),
             (BF*)out.data_ptr(),(float*)next.data_ptr(),(float*)router.data_ptr(),(int)stream.size(0)};
  if(a.rows<1 || a.rows>16) throw std::runtime_error("graft b1: rows must be 1..16");
  auto s=(cudaStream_t)TVMFFIEnvGetStream(stream.device().device_type,stream.device().device_id);
  if(write_router) {
    if(a.rows>1) glue_launch(a,glue_cluster_boundary<4,32,false,false,true,true>,s);
    else glue_launch(a,glue_cluster_boundary<4,32,false,false,true,false>,s);
  } else {
    if(a.rows>1) glue_launch(a,glue_cluster_boundary<4,32,false,false,false,true>,s);
    else glue_launch(a,glue_cluster_boundary<4,32,false,false,false,false>,s);
  }
}
// graft: boundary 2 (FFN residual), full-width BF16 [rows, 8192] unpooler output, rows <= 16 (our kind 1).
void b2c(TV branch,TV stream,TV post,TV pre,TV alpha,TV beta,TV out,TV next) {
  GlueArgs a{(const BF*)branch.data_ptr(),(const BF*)post.data_ptr(),(const BF*)pre.data_ptr(),
             (const float*)branch.data_ptr(),(const float*)stream.data_ptr(),
             (const float*)alpha.data_ptr(),(const float*)beta.data_ptr(),
             (BF*)out.data_ptr(),(float*)next.data_ptr(),(float*)next.data_ptr(),(int)stream.size(0)};
  if(a.rows<1 || a.rows>16) throw std::runtime_error("graft b2c: rows must be 1..16");
  auto s=(cudaStream_t)TVMFFIEnvGetStream(stream.device().device_type,stream.device().device_id);
  if(a.rows>1) glue_launch(a,glue_cluster_boundary<4,32,true,false,false,true>,s);
  else glue_launch(a,glue_cluster_boundary<4,32,true,false,false,false>,s);
}
'''
_GRAFT_B2_CUDA = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <stdexcept>
#include <stdint.h>
using BF = __nv_bfloat16;
using TV = tvm::ffi::TensorView;

__device__ __forceinline__ float ga(float x, float y) {
  float z; asm("add.rn.f32 %0,%1,%2;":"=f"(z):"f"(x),"f"(y)); return z;
}
__device__ __forceinline__ float gm(float x, float y) {
  float z; asm("mul.rn.f32 %0,%1,%2;":"=f"(z):"f"(x),"f"(y)); return z;
}
__device__ __forceinline__ float gf(float x, float y, float a) {
  float z; asm("fma.rn.f32 %0,%1,%2,%3;":"=f"(z):"f"(x),"f"(y),"f"(a)); return z;
}
__device__ __forceinline__ float gb(float x) {
  BF z = __float2bfloat16_rn(x); return __bfloat162float(z);
}
__device__ __forceinline__ float gr(float x, float eps) {
  float z = gf(x, 0.0001220703125f, eps);
  asm("rsqrt.approx.ftz.f32 %0,%1;":"=f"(z):"f"(z)); return z;
}
__device__ __forceinline__ void lf2(const float* p, float* x) {
  float2 v = *reinterpret_cast<const float2*>(p); x[0]=v.x; x[1]=v.y;
}
__device__ __forceinline__ void lb2(const BF* p, float* x) {
  unsigned u = *reinterpret_cast<const unsigned*>(p);
  x[0]=__uint_as_float(u<<16); x[1]=__uint_as_float(u&0xffff0000u);
}
__device__ __forceinline__ void glf2(const float* p, float* x) {
  asm volatile("ld.global.v2.f32 {%0,%1},[%2];":"=f"(x[0]),"=f"(x[1]):"l"(p):"memory");
}
__device__ __forceinline__ void gsf2(float* p, const float* x) {
  asm volatile("st.global.v2.f32 [%0],{%1,%2};"::"l"(p),"f"(x[0]),"f"(x[1]):"memory");
}
__device__ __forceinline__ void gsb2(BF* p, const float* x) {
  unsigned u;
  asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(u):"f"(x[1]),"f"(x[0]));
  asm volatile("st.global.b32 [%0],%1;"::"l"(p),"r"(u):"memory");
}
__device__ __forceinline__ float pair_sq(float x0, float x1) { return gf(x0,x0,gm(x1,x1)); }
__device__ __forceinline__ float butterfly(float x) {
  #pragma unroll
  for(int d=16;d;d>>=1) x=ga(x,__shfl_xor_sync(0xffffffffu,x,d));
  return x;
}

// P physical threads; J=1024/P logical threads each; logical L=t+P*j owns columns 2L+2048r+{0,1}, r=0..3.
// Columns < 1024 are exactly r==0 of logical threads L<512, i.e. j<JL (JL=512/P).
template<int P,bool SBF>
__global__ __launch_bounds__(P) void b2_single(const float* part, const float* stream, const BF* post,
    const BF* pre, const float* alpha, const float* beta, BF* out, float* next, int rows) {
  constexpr int J=1024/P, JL=512/P, WP=P/32;
  const int t=threadIdx.x, lane=t&31, w=t>>5, row=blockIdx.x;
  __shared__ float sm1[32], sm2[32];
  const float* srow=stream+(size_t)row*8192;
  float* nrow=next+(size_t)row*8192;
  float ns[J][8], pr[J][8];
  float s0[JL][2], al[JL][2], be[JL][2], po[JL][2];
  float q1[JL], q23[JL];
  // ---- before the wait: everything that does not depend on the expert branch ----
  #pragma unroll
  for(int j=0;j<J;j++) {
    const int L=t+P*j;
    #pragma unroll
    for(int r=0;r<4;r++) {
      const int col=2*L+2048*r;
      lb2(pre+col,pr[j]+2*r);
      if(j<JL && r==0) {
        lf2(srow+col,s0[j]); lf2(alpha+col,al[j]); lf2(beta+col,be[j]); lb2(post+col,po[j]);
      } else {
        float s[2],a[2],b[2],p[2];
        lf2(srow+col,s); lf2(alpha+col,a); lf2(beta+col,b); lb2(post+col,p);
        #pragma unroll
        for(int k=0;k<2;k++) ns[j][2*r+k]=gf(a[k],s[k],gm(b[k],gm(0.f,p[k])));
      }
    }
  }
  #pragma unroll
  for(int j=0;j<J;j++) {
    const int L=t+P*j;
    #pragma unroll
    for(int r=0;r<4;r++) if(!(j<JL && r==0)) gsf2(nrow+2*L+2048*r,ns[j]+2*r);
  }
  #pragma unroll
  for(int j=0;j<J;j++) {
    if(j<JL) {
      q1[j]=pair_sq(ns[j][2],ns[j][3]);
      q23[j]=ga(pair_sq(ns[j][4],ns[j][5]),pair_sq(ns[j][6],ns[j][7]));
    } else {
      // Logical warps 16..31: whole r2 partial now; their r1 partial is +0 (all-zero branch).
      float v=ga(ga(pair_sq(ns[j][0],ns[j][1]),pair_sq(ns[j][2],ns[j][3])),
                 ga(pair_sq(ns[j][4],ns[j][5]),pair_sq(ns[j][6],ns[j][7])));
      v=butterfly(v);
      if(lane==0) { sm2[w+WP*j]=v; sm1[w+WP*j]=0.f; }
    }
  }
  asm volatile("griddepcontrol.wait; griddepcontrol.launch_dependents;" ::: "memory");
  // ---- after the wait: columns < 1024 only ----
  float b[JL][2];
  #pragma unroll
  for(int j=0;j<JL;j++) {
    const int col=2*(t+P*j);
    if constexpr(SBF) {
      // graft: the base's sliced unpooler output, one BF16 [rows, 1024] tensor (already BF16-rounded)
      unsigned u;
      asm volatile("ld.global.b32 %0,[%1];":"=r"(u):"l"(reinterpret_cast<const BF*>(part)+(size_t)row*1024+col):"memory");
      b[j][0]=gb(gm(__uint_as_float(u<<16),po[j][0]));
      b[j][1]=gb(gm(__uint_as_float(u&0xffff0000u),po[j][1]));
    } else {
    float pp[8][2];
    #pragma unroll
    for(int sk=0;sk<8;sk++) glf2(part+((size_t)(sk*rows+row))*1024+col,pp[sk]);
    #pragma unroll
    for(int k=0;k<2;k++) {
      float x=0.f;
      #pragma unroll
      for(int sk=0;sk<8;sk++) x=ga(x,pp[sk][k]);
      x=gb(x);
      b[j][k]=gb(gm(x,po[j][k]));
    }
    }
    // A3 local_squares over (b0,b1,0,...,0): ((q0+q1)+(q2+q3)) with q1=q2=q3=+0.
    const float z=pair_sq(0.f,0.f);
    float v=ga(ga(pair_sq(b[j][0],b[j][1]),z),ga(z,z));
    v=butterfly(v);
    if(lane==0) sm1[w+WP*j]=v;
  }
  __syncthreads();
  const float r1=gr(butterfly(sm1[lane]),1.e-8f);
  #pragma unroll
  for(int j=0;j<JL;j++) {
    const int col=2*(t+P*j);
    #pragma unroll
    for(int k=0;k<2;k++) {
      float bn=gb(gm(b[j][k],r1));
      ns[j][k]=gf(al[j][k],s0[j][k],gm(be[j][k],bn));
    }
    gsf2(nrow+col,ns[j]);
    float v=ga(ga(pair_sq(ns[j][0],ns[j][1]),q1[j]),q23[j]);
    v=butterfly(v);
    if(lane==0) sm2[w+WP*j]=v;
  }
  __syncthreads();
  const float r2=gr(butterfly(sm2[lane]),1.e-5f);
  BF* orow=out+(size_t)row*8192;
  #pragma unroll
  for(int j=0;j<J;j++) {
    const int L=t+P*j;
    #pragma unroll
    for(int r=0;r<4;r++) {
      float h[2];
      #pragma unroll
      for(int k=0;k<2;k++) h[k]=gm(gm(ns[j][2*r+k],r2),pr[j][2*r+k]);
      gsb2(orow+2*L+2048*r,h);
    }
  }
}


// graft: boundary 2 (FFN residual) for the base's T <= 8 sliced unpooler (BF16 [rows, 1024]), one CTA per row.
void b2s(TV branch,TV stream,TV post,TV pre,TV alpha,TV beta,TV out,TV next) {
  int rows=(int)stream.size(0);
  if(stream.size(1)!=8192 || branch.size(0)!=rows || branch.size(1)!=1024) throw std::runtime_error("graft b2s: shape");
  auto s=(cudaStream_t)TVMFFIEnvGetStream(stream.device().device_type,stream.device().device_id);
  cudaLaunchConfig_t cfg{};
  cfg.gridDim=dim3(rows);cfg.blockDim=dim3(512);cfg.stream=s;
  cudaLaunchAttribute attrs[1]{};
  attrs[0].id=cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed=1;
  cfg.attrs=attrs;cfg.numAttrs=1;
  auto e=cudaLaunchKernelEx(&cfg,b2_single<512,true>,(const float*)branch.data_ptr(),(const float*)stream.data_ptr(),
      (const BF*)post.data_ptr(),(const BF*)pre.data_ptr(),(const float*)alpha.data_ptr(),(const float*)beta.data_ptr(),
      (BF*)out.data_ptr(),(float*)next.data_ptr(),rows);
  if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
'''


@_lru_cache(None)
def _graft_glue_module():
	from tvm_ffi.cpp import load_inline as _tvm_load_inline
	return _tvm_load_inline(name=('graft_glue_' + _hashlib.md5(_GRAFT_GLUE_CUDA.encode()).hexdigest()[:12] + '_S2r') + "_S2r",
							cuda_sources=_GRAFT_GLUE_CUDA, functions=['b1', 'b2c'],
							extra_cuda_cflags=['-O3', '-std=c++20', '--expt-relaxed-constexpr', '--fmad=false',
											   '-gencode=arch=compute_90a,code=sm_90a', '-lineinfo'])


@_lru_cache(None)
def _graft_b2_module():
	from tvm_ffi.cpp import load_inline as _tvm_load_inline
	return _tvm_load_inline(name=('graft_b2_' + _hashlib.md5(_GRAFT_B2_CUDA.encode()).hexdigest()[:12] + '_S2r') + "_S2r",
							cuda_sources=_GRAFT_B2_CUDA, functions=['b2s'],
							extra_cuda_cflags=['-O3', '-std=c++20', '--expt-relaxed-constexpr', '--fmad=false',
											   '-gencode=arch=compute_90a,code=sm_90a', '-lineinfo'])


@_glx.jit
def _graft_row_boundary(Branch, Stream, PostW, PreW, Alpha, Beta, Out, NewStream,
						H: _gl.constexpr, F: _gl.constexpr, POST: _gl.constexpr, V: _gl.constexpr, NW: _gl.constexpr):
	_gdc_wait()
	_gdc_launch()
	row = _gl.program_id(0)
	c = _gl.arange(0, H, layout=_gl.BlockedLayout([V], [32], [NW], [0]))
	b = _gl.load(Branch + row * F + c, c < F, 0).to(_gl.float32)
	if POST:
		w = _gl.load(PostW + c).to(_gl.float32)
		b = (b * w).to(_gl.bfloat16).to(_gl.float32)
	r = _gl.rsqrt(_gl.sum(b * b, 0) / H + 1.e-8)
	b = (b * r).to(_gl.bfloat16).to(_gl.float32)
	a = _gl.load(Alpha + c)
	beta = _gl.load(Beta + c)
	s = _gl.load(Stream + row * H + c)
	ns = a * s + beta * b
	_gl.store(NewStream + row * H + c, ns)
	r = _gl.rsqrt(_gl.sum(ns * ns, 0) / H + 1.e-5)
	w = _gl.load(PreW + c).to(_gl.float32)
	h = ns * r * w
	_gl.store(Out + row * H + c, h)


@_glx.jit
def _graft_row_boundary_pre(Branch, Stream, PostW, PreW, Alpha, Beta, Out, NewStream,
							H: _gl.constexpr, F: _gl.constexpr, POST: _gl.constexpr, V: _gl.constexpr, NW: _gl.constexpr):
	row = _gl.program_id(0)
	c = _gl.arange(0, H, layout=_gl.BlockedLayout([V], [32], [NW], [0]))
	pw = _gl.load(PreW + c).to(_gl.float32)
	a = _gl.load(Alpha + c)
	beta = _gl.load(Beta + c)
	if POST:
		post_w = _gl.load(PostW + c).to(_gl.float32)
	_gdc_wait()
	_gdc_launch()
	b = _gl.load(Branch + row * F + c, c < F, 0).to(_gl.float32)
	if POST:
		b = (b * post_w).to(_gl.bfloat16).to(_gl.float32)
	r = _gl.rsqrt(_gl.sum(b * b, 0) / H + 1.e-8)
	b = (b * r).to(_gl.bfloat16).to(_gl.float32)
	s = _gl.load(Stream + row * H + c)
	ns = a * s + beta * b
	_gl.store(NewStream + row * H + c, ns)
	r = _gl.rsqrt(_gl.sum(ns * ns, 0) / H + 1.e-5)
	h = ns * r * pw
	_gl.store(Out + row * H + c, h)


@triton.jit
def _graft_route(POOLED, LOGITS, ALL, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, SPLIT: tl.constexpr, EARLY: tl.constexpr, PACKED: tl.constexpr):
	t = tl.program_id(0)
	kind = tl.program_id(1)
	if EARLY:
		_gdc_launch()
	_gdc_wait()
	if not EARLY:
		_gdc_launch()
	if kind == 0:
		c = tl.arange(0, 4096)
		if SPLIT:
			pooled = tl.load(POOLED + t * 4096 + c).to(tl.float32)
		else:
			pooled = tl.load(ALL + t * 4608 + c)
		gpre = 1.0 + tl.load(GPRE + c).to(tl.float32)
		x = pooled * tl.rsqrt(tl.sum(pooled * pooled, 0) / 4096.0 + 1e-5) * gpre
		tl.store(XOUT + t * 4096 + c, x.to(tl.bfloat16))
	else:
		e = tl.arange(0, 256)
		if SPLIT:
			logit = tl.load(LOGITS + t * 256 + e)
		else:
			logit = tl.load(ALL + t * 4608 + 4096 + e) + tl.load(ALL + t * 4608 + 4352 + e)
		sc = tl.sigmoid(logit * 0.1767766952966369)
		sel = sc + tl.load(BIAS + e)
		k8 = tl.arange(0, 8)
		if PACKED != 0:
			bits = sel.to(tl.uint32, bitcast=True)
			ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000).to(tl.uint32)
			packed = (ordered.to(tl.uint64) << 32) | (255 - e).to(tl.uint64)
			if PACKED == 1:
				picked = tl.topk(packed, 8)
			else:
				sorted_values = tl.sort(packed, descending=True)
				picked = tl.gather(sorted_values, k8, 0)
			ids = (255 - (picked & 255)).to(tl.int32)
			wv = tl.gather(sc, ids, 0)
		else:
			ids = tl.zeros([8], dtype=tl.int32)
			wv = tl.zeros([8], dtype=tl.float32)
			for k in tl.static_range(8):
				idx = tl.argmax(sel, 0)
				val = tl.sum(tl.where(e == idx, sc, 0.0), 0)
				ids = tl.where(k8 == k, idx, ids)
				wv = tl.where(k8 == k, val, wv)
				sel = tl.where(e == idx, float("-inf"), sel)
		wv = wv / (tl.sum(wv, 0) + 1e-15)
		tl.store(IDS + t * 8 + k8, ids)
		lid = (ids - tl.load(LS) + 256) % 256
		tl.store(LIDS + t * 8 + k8, tl.where(lid < 32, lid, -1))
		tl.store(WTS + t * 8 + k8, wv)


_GP, _GI, _GSZ = _C.c_void_p, _C.c_int, _C.c_size_t


class _GraftAlgo(_C.Structure):
	_fields_ = [("data", _C.c_uint64 * 8)]


class _GraftHeur(_C.Structure):
	_fields_ = [("algo", _GraftAlgo), ("workspaceSize", _C.c_size_t), ("state", _C.c_int),
				("wavesCount", _C.c_float), ("reserved", _C.c_int * 4)]


class _GraftLt:
	def __init__(self, transpose_a):
		self.lib = _C.CDLL("libcublasLt.so.13")
		sigs = {
			"cublasLtCreate": [_C.POINTER(_GP)],
			"cublasLtMatmulDescCreate": [_C.POINTER(_GP), _GI, _GI],
			"cublasLtMatmulDescSetAttribute": [_GP, _GI, _GP, _GSZ],
			"cublasLtMatrixLayoutSetAttribute": [_GP, _GI, _GP, _GSZ],
			"cublasLtMatrixLayoutCreate": [_C.POINTER(_GP), _GI, _C.c_uint64, _C.c_uint64, _C.c_int64],
			"cublasLtMatmul": [_GP] * 12 + [_C.POINTER(_GraftAlgo), _GP, _GSZ, _GP],
			"cublasLtMatmulAlgoInit": [_GP, _GI, _GI, _GI, _GI, _GI, _GI, _GI, _C.POINTER(_GraftAlgo)],
			"cublasLtMatmulAlgoConfigSetAttribute": [_C.POINTER(_GraftAlgo), _GI, _GP, _GSZ],
			"cublasLtMatmulAlgoCheck": [_GP, _GP, _GP, _GP, _GP, _GP, _C.POINTER(_GraftAlgo), _C.POINTER(_GraftHeur)],
		}
		for name, types_ in sigs.items():
			fn = getattr(self.lib, name)
			fn.argtypes, fn.restype = types_, _GI
		self.handle = _GP()
		self.call("cublasLtCreate", _C.byref(self.handle))
		self.desc = _GP()
		self.call("cublasLtMatmulDescCreate", _C.byref(self.desc), 68, 0)
		op = _GI(1 if transpose_a else 0)
		self.call("cublasLtMatmulDescSetAttribute", self.desc, 3, _C.byref(op), _C.sizeof(op))
		self.workspace = torch.empty(64 << 20, device="cuda", dtype=torch.uint8)
		self.alpha, self.beta = _C.c_float(1), _C.c_float(0)

	def call(self, name, *args):
		code = getattr(self.lib, name)(*args)
		if code:
			raise RuntimeError(f"{name} status {code}")

	def __deepcopy__(self, memo):
		import copy
		result = type(self).__new__(type(self))
		memo[id(self)] = result
		result.lib, result.handle, result.desc = self.lib, self.handle, self.desc
		result.alpha, result.beta = self.alpha, self.beta
		result.workspace = copy.deepcopy(self.workspace, memo)
		return result


class _GraftPlan(dict):
	def __deepcopy__(self, memo):
		import copy
		result = type(self)()
		memo[id(self)] = result
		for key, value in self.items():
			result[key] = value if key == "layouts" else copy.deepcopy(value, memo)
		return result



def _graft_layouts(lt, m, n, k, mode, batch, fp32):
	wa = (k, n // batch, k, k * n // batch) if mode == "tn" else (n // batch, k, n, n // batch)
	result = []
	for index, (rows, cols, ld, stride) in enumerate((wa, (k, m, k, 0), (n // batch, m, n, n // batch))):
		desc = _GP()
		lt.call("cublasLtMatrixLayoutCreate", _C.byref(desc), 0 if fp32 and index == 2 else 14, rows, cols, ld)
		count, offset = _GI(batch), _C.c_int64(stride)
		lt.call("cublasLtMatrixLayoutSetAttribute", desc, 5, _C.byref(count), _C.sizeof(count))
		lt.call("cublasLtMatrixLayoutSetAttribute", desc, 6, _C.byref(offset), _C.sizeof(offset))
		result.append(desc)
	return result


_GRAFT_LT_PICKS = {
	("pr", 256): ('tn', 2, True, [785979015234, 4294967331, 0, 562949953421312, 558779540176897, 60129542158, 292057776128, 0]),
	("pr", 128): ('tn', 1, True, [575525617730, 4294967331, 0, 1970324836974598, 558779540176897, 60129542158, 292057776128, 0]),
	("o", 256): ('nn', 2, False, [85899345986, 4294967331, 0, 1407374883553286, 558779540176897, 60129542158, 292058693646, 0]),
	("un", 256): ('nn', 2, False, [85899345986, 4294967331, 0, 1407374883553287, 558779540176897, 60129542158, 292058693646, 0]),
	("un", 128): ('nn', 2, False, [77309411394, 4294967331, 0, 1407374883553283, 558779540176897, 60129542158, 292058693646, 0]),
	("qkv", 128): ('tn', 16, False, [395136991298, 4294967331, 0, 1407374883553282, 558779540176897, 60129542158, 292058693646, 0]),
	("o", 128): ('nn', 8, False, [77309411394, 4294967331, 0, 1407374883553283, 558779540176897, 60129542158, 292058693646, 0]),
}
_GRAFT_QKV256 = {"id": 66, "tile": 124, "stages": 35, "splitk": 1, "red": 0, "swz": 0, "custom": 0, "cluster": 2}
_GRAFT_QKV256_ATTRS = (("tile", 1, _C.c_uint32), ("splitk", 2, _C.c_int32), ("red", 3, _C.c_uint32),
					   ("swz", 4, _C.c_uint32), ("custom", 5, _C.c_uint32), ("stages", 6, _C.c_uint32),
					   ("cluster", 8, _C.c_uint16))


def _graft_lt_plan(st):
	lt_tn, lt_nn = _GraftLt(True), _GraftLt(False)
	plans, status = {}, {}
	src = {"pr": st["pr"], "o": st["o"], "un": st["unpool"], "qkv": st["qkv"]}
	for (name, m), (mode, batch, fp32, words) in _GRAFT_LT_PICKS.items():
		if m not in _GRAFT_LT_T:
			continue
		lt = lt_tn if mode == "tn" else lt_nn
		if mode == "tn":
			weight = src[name]
			n, k = weight.shape
		else:
			key = "graft_t_" + name
			if key not in st:
				st[key] = src[name].t().contiguous()
			weight = st[key]
			k, n = weight.shape
		assert weight.is_contiguous() and weight.data_ptr() % 128 == 0, (name, weight.data_ptr() % 128)
		assert lt.workspace.data_ptr() % 256 == 0 and n % batch == 0 and (n // batch * 2) % 16 == 0
		layouts = _graft_layouts(lt, m, n, k, mode, batch, fp32)
		algo = _GraftAlgo((_C.c_uint64 * 8)(*words))
		heur = _GraftHeur()
		code = lt.lib.cublasLtMatmulAlgoCheck(lt.handle, lt.desc, *layouts, layouts[2], _C.byref(algo), _C.byref(heur))
		status[(name, m)] = (code, heur.workspaceSize)
		if code or heur.workspaceSize > lt.workspace.numel():
			continue
		plans[(name, m)] = _GraftPlan(lt=lt, layouts=layouts, algo=algo, weight=weight, n=n, fp32=fp32, mode=mode,
									  batch=batch, k=k)
	if 256 in _GRAFT_LT_T:
		algo = _GraftAlgo()
		lt_tn.call("cublasLtMatmulAlgoInit", lt_tn.handle, 68, 0, 14, 14, 14, 14, _GRAFT_QKV256["id"], _C.byref(algo))
		for name, attr, ctype in _GRAFT_QKV256_ATTRS:
			value = ctype(_GRAFT_QKV256[name])
			lt_tn.call("cublasLtMatmulAlgoConfigSetAttribute", _C.byref(algo), attr, _C.byref(value), _C.sizeof(value))
		weight = st["qkv"]
		n, k = weight.shape
		assert weight.is_contiguous() and weight.data_ptr() % 128 == 0
		layouts = _graft_layouts(lt_tn, 256, n, k, "tn", 1, False)
		heur = _GraftHeur()
		code = lt_tn.lib.cublasLtMatmulAlgoCheck(lt_tn.handle, lt_tn.desc, *layouts, layouts[2], _C.byref(algo),
												 _C.byref(heur))
		status[("qkv", 256)] = (code, heur.workspaceSize)
		if not code and heur.workspaceSize <= lt_tn.workspace.numel():
			plans[("qkv", 256)] = _GraftPlan(lt=lt_tn, layouts=layouts, algo=algo, weight=weight, n=n, fp32=False,
											 mode="tn", batch=1, k=k)
	st["graft_lt"] = plans
	st["graft_lt_status"] = {f"{k[0]}:{k[1]}": v for k, v in status.items()}


_GRAFT_LT_MAX_T = 256


def _graft_lt_ranges(st):
	plans = st["graft_lt"]
	added = 0
	for (name, cm), base in list(plans.items()):
		lo, hi = (33, 128) if cm == 128 else (129, _GRAFT_LT_MAX_T)
		lt = base["lt"]
		for m in range(lo, hi + 1):
			if m == cm:
				continue
			layouts = _graft_layouts(lt, m, base["n"], base["k"], base["mode"], base["batch"], base["fp32"])
			heur = _GraftHeur()
			code = lt.lib.cublasLtMatmulAlgoCheck(lt.handle, lt.desc, *layouts, layouts[2], _C.byref(base["algo"]),
												  _C.byref(heur))
			if code or heur.workspaceSize > lt.workspace.numel():
				continue
			plans[(name, m)] = _GraftPlan(base, layouts=layouts)
			added += 1
	print(f"[lt] class plans {sorted(k for k in plans if k[1] in (128, 256))}: +{added} per-T layouts", flush=True)


def _graft_lt_run(x, plan):
	x = x.contiguous()
	assert x.data_ptr() % 16 == 0
	out = torch.empty((x.shape[0], plan["n"]), device=x.device,
					  dtype=torch.float32 if plan["fp32"] else torch.bfloat16)
	lt = plan["lt"]
	a, b, c = plan["layouts"]
	lt.call("cublasLtMatmul", lt.handle, lt.desc, _C.byref(lt.alpha), _GP(plan["weight"].data_ptr()), a,
			_GP(x.data_ptr()), b, _C.byref(lt.beta), _GP(out.data_ptr()), c, _GP(out.data_ptr()), c,
			_C.byref(plan["algo"]), _GP(lt.workspace.data_ptr()), lt.workspace.numel(),
			_GP(torch.cuda.current_stream().cuda_stream))
	return out


_vj_dense = dense


def dense(x, w, T, state=None, name=None):
	plans = state.get("graft_lt") if state is not None else None
	plan = plans.get((name, T)) if plans and T > 32 else None
	if plan is not None:
		rq = _rq_gemm(state, name, x, T)
		if rq is not None:
			return rq.view(1, T, rq.shape[1]), 1
		out = _graft_lt_run(x, plan)
		return out.view(1, T, plan["n"]), 1
	return _vj_dense(x, w, T, state, name)


def _graft_al(*ts):
	for t in ts:
		assert t.is_contiguous() and t.data_ptr() % 16 == 0, (t.shape, t.data_ptr() % 16)


def _graft_boundary(P, S, T, stream, st, post, s_out, h_out, nu=HIDDEN, router_out=None):
	g = st["graft"]
	if S != 1:
		return False
	br = P.view(T, -1)
	width = br.shape[1]
	pfx = "2" if post else "1"
	if T <= 16 and br.dtype == torch.bfloat16:
		_graft_al(br, stream, s_out, h_out)
		if not post and width == HIDDEN:
			_graft_glue_module().b1(br, stream, g["pre1"], g["alpha1"], g["beta1"], h_out, s_out,
									router_out if router_out is not None else s_out, router_out is not None)
			return True
		if post and width == 1024 and nu == 1024:
			_graft_b2_module().b2s(br, stream, g["post2"], g["pre2"], g["alpha2"], g["beta2"], h_out, s_out)
			return True
		if post and width == HIDDEN and nu == HIDDEN:
			_graft_glue_module().b2c(br, stream, g["post2"], g["pre2"], g["alpha2"], g["beta2"], h_out, s_out)
			return True
		return False
	if 16 < T <= 32 and width == HIDDEN:
		_graft_al(br, stream, s_out, h_out)
		_graft_row_boundary_pre[(T,)](br, stream, g["post2"], g["pre2" if post else "pre1"], g["alpha" + pfx],
									  g["beta" + pfx], h_out, s_out, HIDDEN, width, post, 4, 32,
									  num_warps=32, launch_pdl=True)
		return True
	if T > 32 and width == HIDDEN:
		_graft_al(br, stream, s_out, h_out)
		_graft_row_boundary[(T,)](br, stream, g["post2"], g["pre2" if post else "pre1"], g["alpha" + pfx],
								  g["beta" + pfx], h_out, s_out, HIDDEN, width, post, 4, 16 if T > 192 else 32,
								  num_warps=16 if T > 192 else 32, launch_pdl=True)
		return True
	return False


KT1_RQPDL = 1
_KT1_RQPDL_NOW = [0]


def _graft_after_attention(data, state, o_in, gate, T):
	dev = o_in.device
	f32 = dict(device=dev, dtype=torch.float32)
	s1 = torch.empty((T, HIDDEN), **f32)
	h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
	hr = torch.empty((T, HIDDEN), **f32) if T <= 8 else None
	if gate is None:
		P, S = dense(o_in, state["o"], T, state, "o")
	else:
		P, S = dense_ng(o_in, gate, state["o"], T, state)
	if not _graft_boundary(P, S, T, data["stream"], state, False, s1, h, router_out=hr):
		_boundary1[(T,)](P, S, T, data["stream"], state["gate1"], state["gate1"], state["g_preffn"], s1, h, hr,
						 WRITE_ROUTER=T <= 8, num_warps=state.get('compose_boundary_warps', {}).get(_bucket(T), 16), USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	mmp = state.get("mm_pick", {})
	ppick = mmp.get((_bucket(T), "pr"), False)
	P, S = _pool_router_fp32(h, hr, T, state, ppick)
	ids = torch.empty((T, 8), device=dev, dtype=torch.int32)
	lids = torch.empty((T, 8), device=dev, dtype=torch.int32)
	wts = torch.empty((T, 8), **f32)
	use_ma = bool(state["ma_ok"])
	if not use_ma:
		raise RuntimeError("no expert backend: the moe kernel is unavailable")
	xm = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
	if S == -1:
		pooled, logits = P
		_graft_al(pooled, logits, xm, ids, wts, lids)
		if 8 < T <= 32:
			nw, parts = 8, 1
			_sl_tile_route[(T, parts + 1)](pooled, logits, logits, state["bias"], state["g_preexp"], ids, wts, xm,
				data["local_start"], lids, SPLIT=True, EARLY=False, MODE=0, PARTS=parts, PRELOAD=True,
				num_warps=nw, launch_pdl=True)
		else:
			_graft_route[(T, 2)](pooled, logits, logits, state["bias"], state["g_preexp"], ids, wts, xm,
							 data["local_start"], lids, SPLIT=True, EARLY=_GRAFT_ROUTE_EARLY, PACKED=1 if T > 32 else 0, num_warps=4 if T > 32 else 1, launch_pdl=True)
	elif S == 1 and P.shape[-1] == 4608 and P.dtype == torch.float32:
		allp = P.view(T, 4608)
		_graft_al(allp, xm, ids, wts, lids)
		if 8 < T <= 32:
			nw, parts = 8, 1
			_sl_tile_route[(T, parts + 1)](allp, allp, allp, state["bias"], state["g_preexp"], ids, wts, xm,
				data["local_start"], lids, SPLIT=False, EARLY=False, MODE=0, PARTS=parts, PRELOAD=True,
				num_warps=nw, launch_pdl=True)
		else:
			_graft_route[(T, 2)](allp, allp, allp, state["bias"], state["g_preexp"], ids, wts, xm,
							 data["local_start"], lids, SPLIT=False, EARLY=_GRAFT_ROUTE_EARLY, PACKED=1 if T > 32 else 0, num_warps=4 if T > 32 else 1, launch_pdl=True)
	else:
		_route[(T,)](P, S, T, state["bias"], state["g_preexp"], ids, wts, xm, data["local_start"], lids,
					 PERMUTED=False, num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	if use_ma:
		m = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
		ext = _moe(T, state)
		if MOE_HAS_PDL:
			ext.okc_set_pdl(1 if _pdl(T) else 0)
		for m0 in range(0, T, _MA_MMAX):
			m1 = min(T, m0 + _MA_MMAX)
			ext.okc_run(state["ma_w"], state["ma_scratch"], xm[m0:m1], lids[m0:m1], wts[m0:m1], m[m0:m1], 0, 32,
						state["nsm"])
	wu = state["unpool_slice"] if T <= 8 else state["unpool"]
	_KT1_RQPDL_NOW[0] = int(KT1_RQPDL and _pdl(T))
	try:
		P, S = dense(m, wu, T, state, "un")
	finally:
		_KT1_RQPDL_NOW[0] = 0
	nu = wu.shape[0]
	s2 = torch.empty((T, HIDDEN), **f32)
	out = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
	if not _graft_boundary(P, S, T, s1, state, True, s2, out, nu=nu):
		_boundary2[(T,)](P, S, T, nu, s1, state["gate2"], state["gate2"], state["g_postffn"], state["g_next"],
						 s2, out, num_warps=state.get('compose_boundary_warps', {}).get(_bucket(T), 16), USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	return out, s2, ids


_vj_after_attention = _after_attention


def _after_attention(data, state, o_in, gate, T):
	tc = _bucket(T)
	if "graft" in state and state.get("compose_graft_enabled", {}).get(tc, tc in (1, 8, 128, 256)):
		return _graft_after_attention(data, state, o_in, gate, T)
	return _vj_after_attention(data, state, o_in, gate, T)


_vj_kernel_fn = kernel_fn


def kernel_fn(data, state):
	cfg = data["config"]
	T = cfg["tokens"]
	plan = state.get("graft_lt", {}).get(("qkv", T)) if T > 32 else None
	if (plan is not None and state["att_ok"] and _supported7(cfg) and _att_fits7(data, cfg)
			and state.get("mm_pick", {}).get((_bucket(T), "qkv"), True) is True):
		qkv = _rq_gemm(state, "qkv", data["attn_input"], T)
		if qkv is None:
			qkv = _graft_lt_run(data["attn_input"], plan)
		try:
			o_in = _decode_attention7(data, state, qkv)
		except RuntimeError:
			return _kernel_fn_triton_attn(data, state)
		return _after_attention(data, state, o_in, None, T)
	return _vj_kernel_fn(data, state)


_vj_prepare = prepare


def prepare(weights):
	st = _vj_prepare(weights)
	if _GRAFT_GLUE_T:
		if st.get("bfp") is not None:
			for T in _GRAFT_GLUE_T:
				if T <= 16:
					st["mm_pick"][(T, "o")] = "bfp"
		g = {}
		for i, name in ((1, "attn_residual_gate"), (2, "ffn_residual_gate")):
			gw = weights[name].float() / 0.3
			beta = torch.sigmoid(gw)
			g["alpha%d" % i] = torch.sqrt(torch.clamp(torch.sigmoid(-gw) * (1. + beta), min=1.e-3)).contiguous()
			g["beta%d" % i] = beta.contiguous()
		g["pre1"] = (weights["pre_ffn_norm"].float() + 1).to(torch.bfloat16).contiguous()
		g["post2"] = (weights["post_ffn_norm"].float() + 1).to(torch.bfloat16).contiguous()
		g["pre2"] = (weights["next_pre_attn_norm"].float() + 1).to(torch.bfloat16).contiguous()
		for v in g.values():
			assert v.data_ptr() % 128 == 0, v.data_ptr() % 128
		st["graft"] = g
		_graft_glue_module()
		_graft_b2_module()
	if _GRAFT_LT_T:
		_graft_lt_plan(st)
		_graft_lt_ranges(st)
	torch.cuda.synchronize()
	return st


def dl_pair_prewarm():
	_graft_glue_module()
	_graft_b2_module()






def _compose_times(fns, reps=16):
	graphs, outputs = [], []
	for fn in fns:
		fn()
		torch.cuda.synchronize()
		g=torch.cuda.CUDAGraph()
		with torch.cuda.graph(g):
			out=fn()
		graphs.append(g);outputs.append(out)
	flush=torch.ones((65536,1024),device='cuda',dtype=torch.float32)
	sink=torch.empty(1024,device='cuda',dtype=torch.float32)
	events=[]
	for r in range(reps):
		order=range(len(graphs)) if r%2==0 else reversed(range(len(graphs)))
		for i in order:
			torch.sum(flush,dim=0,out=sink)
			a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
			a.record();graphs[i].replay();b.record()
			events.append((i,a,b))
	torch.cuda.synchronize()
	samples=[[] for _ in graphs]
	for i,a,b in events:samples[i].append(a.elapsed_time(b)*1000)
	return [sorted(s)[len(s)//2] for s in samples]



_stack_unpinned_prepare = prepare

def prepare(weights):
	st = _stack_unpinned_prepare(weights)
	bfp = st.get("bfp")
	if bfp is not None:
		for T in (1, 8, 16, 32):
			for name, layer in _BFP_LAYER.items():
				bfp["choice"][(layer, T)] = bfp__static_choice(layer, T, bfp)
			for name in ("qkv", "o", "un"):
				st["mm_pick"][(T, name)] = "bfp"
			can_fuse = (bfp["choice"][("pooler", T)][0] == "sk2"
						and bfp["choice"][("router", T)][0] == "sk2")
			st["mm_pick"][(T, "pr")] = "bfpf" if T <= 32 and can_fuse else "bfp"
	for T in (128, 256):
		for name in ("qkv", "o", "pr", "un"):
			st["mm_pick"][(T, name)] = True
	return st

_policy_parent_prepare=prepare


def _policy_variant(st,T,mode):
	ss=dict(st)
	ss['mm_pick']=dict(st['mm_pick'])
	ss['graft_lt']=dict(st.get('graft_lt',{}))
	ss['compose_graft_enabled']=dict(st.get('compose_graft_enabled',{}))
	ss['compose_boundary_warps']=dict(st.get('compose_boundary_warps',{}))
	graft,bw,drops=mode
	ss['compose_graft_enabled'][T]=graft
	ss['compose_boundary_warps'][T]=bw
	for name in drops:ss['graft_lt'].pop((name,T),None)
	return ss


def prepare(weights):
	st=_policy_parent_prepare(weights)
	st['compose_base_mm']=dict(st['mm_pick'])
	st['compose_base_graft_lt']=dict(st['graft_lt'])
	st['compose_active']=set()
	st['compose_selection']=[]
	st['compose_graft_enabled']={T:T in (1,8,128,256) for T in (1,8,16,32,128,256)}
	st['compose_boundary_warps']={}
	gen=torch.Generator(device=st['qkv'].device).manual_seed(1618033)
	for T in (1,8,16,32,128,256):
		original=st['compose_graft_enabled'][T]
		modes=[(original,16,()),(True,16,()),(False,16,()),(False,8,()),(False,4,())]
		modes=list(dict.fromkeys(modes))
		data={'stream':torch.randn(T,HIDDEN,device=st['qkv'].device,generator=gen),
			  'local_start':torch.zeros(1,device=st['qkv'].device,dtype=torch.int32)}
		o_in=(.1*torch.randn(T,1024,device=st['qkv'].device,generator=gen)).to(torch.bfloat16)
		ids=_after_attention(data,st,o_in,None,T)[2]
		counts=torch.bincount(ids.flatten().long()//32,minlength=8)
		data['local_start'].fill_(32*int(counts.argmax()))
		variants=[_policy_variant(st,T,mode) for mode in modes]
		ts=_compose_times([lambda ss=ss:_after_attention(data,ss,o_in,None,T) for ss in variants],reps=32)
		best=min(range(len(ts)),key=ts.__getitem__)
		if ts[best]>=ts[0]-.4:best=0
		picked=variants[best]
		st['compose_graft_enabled'][T]=picked['compose_graft_enabled'][T]
		st['compose_boundary_warps'][T]=picked['compose_boundary_warps'][T]
		st['graft_lt']=picked['graft_lt']
		st['compose_selection'].append({'T':T,'region':'chain_policy','us':ts,'modes':modes,'choice':modes[best]})
	return st


_SL_GLUE_CUDA = r'''
// A3: the base Gluon lane mapping and floating-point operation order, across
// eight 128-thread CTAs. This source is embedded in the single-file candidate.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <stdexcept>
#include <stdint.h>
namespace cg = cooperative_groups;
using BF = __nv_bfloat16;
using TV = tvm::ffi::TensorView;

struct GlueArgs {
  const BF *branch, *post, *pre;
  const float *part, *stream, *alpha, *beta;
  BF *out;
  float *next, *router;
  int rows;
  const float* alpha2;
  float* tail;
};

__device__ __forceinline__ float ga(float x, float y) {
  float z; asm("add.rn.f32 %0,%1,%2;":"=f"(z):"f"(x),"f"(y)); return z;
}
__device__ __forceinline__ float gm(float x, float y) {
  float z; asm("mul.rn.f32 %0,%1,%2;":"=f"(z):"f"(x),"f"(y)); return z;
}
__device__ __forceinline__ float gf(float x, float y, float a) {
  float z; asm("fma.rn.f32 %0,%1,%2,%3;":"=f"(z):"f"(x),"f"(y),"f"(a)); return z;
}
__device__ __forceinline__ float gb(float x) {
  BF z = __float2bfloat16_rn(x); return __bfloat162float(z);
}
__device__ __forceinline__ float gr(float x, float eps) {
  // start's div.full.f32 by 8192 + eps becomes this FFMA in ptxas SASS.
  float z = gf(x, 0.0001220703125f, eps);
  asm("rsqrt.approx.ftz.f32 %0,%1;":"=f"(z):"f"(z)); return z;
}
template<int V> __device__ __forceinline__ void glf(const float* p, float* x) {
  if constexpr (V == 4) {
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3},[%4];"
      :"=f"(x[0]),"=f"(x[1]),"=f"(x[2]),"=f"(x[3]):"l"(p):"memory");
  } else {
    asm volatile("ld.global.v2.f32 {%0,%1},[%2];"
      :"=f"(x[0]),"=f"(x[1]):"l"(p):"memory");
  }
}
template<int V> __device__ __forceinline__ void glb(const BF* p, float* x) {
  unsigned u[V/2];
  if constexpr (V == 4) {
    asm volatile("ld.global.v2.b32 {%0,%1},[%2];":"=r"(u[0]),"=r"(u[1]):"l"(p):"memory");
  } else {
    asm volatile("ld.global.b32 %0,[%1];":"=r"(u[0]):"l"(p):"memory");
  }
  #pragma unroll
  for (int j=0;j<V/2;j++) {
    x[2*j]=__uint_as_float(u[j]<<16);
    x[2*j+1]=__uint_as_float(u[j]&0xffff0000u);
  }
}
template<int V> __device__ __forceinline__ void gsf(float* p, const float* x) {
  if constexpr (V == 4) {
    asm volatile("st.global.v4.f32 [%0],{%1,%2,%3,%4};"
      ::"l"(p),"f"(x[0]),"f"(x[1]),"f"(x[2]),"f"(x[3]):"memory");
  } else {
    asm volatile("st.global.v2.f32 [%0],{%1,%2};"
      ::"l"(p),"f"(x[0]),"f"(x[1]):"memory");
  }
}
template<int V> __device__ __forceinline__ void gsb(BF* p, const float* x) {
  unsigned u[V/2];
  #pragma unroll
  for(int j=0;j<V/2;j++) {
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(u[j]):"f"(x[2*j+1]),"f"(x[2*j]));
  }
  if constexpr(V==4) {
    asm volatile("st.global.v2.b32 [%0],{%1,%2};"::"l"(p),"r"(u[0]),"r"(u[1]):"memory");
  } else {
    asm volatile("st.global.b32 [%0],%1;"::"l"(p),"r"(u[0]):"memory");
  }
}

template<int N> __device__ __forceinline__ float local_squares(const float (&x)[N]) {
  float q[N/2];
  #pragma unroll
  for(int j=0;j<N/2;j++) q[j]=gf(x[2*j],x[2*j],gm(x[2*j+1],x[2*j+1]));
  // Gluon contracts each even square into its adjacent odd square, then uses
  // the balanced in-thread tree. No sequential sum or reassociation is allowed.
  #pragma unroll
  for(int width=N/2;width>1;width/=2) {
    #pragma unroll
    for(int j=0;j<width/2;j++) q[j]=ga(q[2*j],q[2*j+1]);
  }
  return q[0];
}
__device__ __forceinline__ float butterfly(float x, int first) {
  #pragma unroll
  for(int d=first;d;d>>=1) x=ga(x,__shfl_xor_sync(0xffffffffu,x,d));
  return x;
}
template<int NW,int N>
__device__ __forceinline__ float cluster_squares(const float (&x)[N], float* sm,
                                                cg::cluster_group cluster, int rank) {
  constexpr int warps_per_cta=NW/8;
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  float sum=butterfly(local_squares(x),16);
  if(lane==0 && warp<warps_per_cta) {
    #pragma unroll
    for(int dst=0;dst<8;dst++) {
      volatile float* p=cluster.map_shared_rank(sm,dst);
      p[rank*warps_per_cta+warp]=sum;
    }
  }
  cluster.sync();
  // Each warp independently reads the original 32 (or 16) warp partials and
  // performs the identical descending XOR butterfly. Separate r1/r2 buffers
  // prevent a fast CTA from overwriting a partial still read by a slow CTA.
  float all=sm[lane&(NW-1)];
  return butterfly(all,NW/2);
}

template<int NW,int N>
__device__ __forceinline__ float cluster_squares_pair(const float (&x)[N], const float (&y)[N],
    float* sm, float* smy, cg::cluster_group cluster, int rank, float& tail) {
  constexpr int warps_per_cta=NW/8;
  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  float sx=butterfly(local_squares(x),16);
  float sy=butterfly(local_squares(y),16);
  if(lane==0 && warp<warps_per_cta) {
    #pragma unroll
    for(int dst=0;dst<8;dst++) {
      volatile float* px=cluster.map_shared_rank(sm,dst);
      volatile float* py=cluster.map_shared_rank(smy,dst);
      px[rank*warps_per_cta+warp]=sx;
      py[rank*warps_per_cta+warp]=sy;
    }
  }
  cluster.sync();
  tail=butterfly(smy[lane&(NW-1)],NW/2);
  return butterfly(sm[lane&(NW-1)],NW/2);
}

template<int V,int NW,bool POST,bool SLICED,bool ROUTER,bool PRELOADED_BASE>
__global__ __launch_bounds__(128) void glue_cluster_boundary(GlueArgs a) {
  constexpr int logical_threads=NW*32;
  constexpr int per_cta=logical_threads/8;
  constexpr int N=8192/logical_threads;
  constexpr int repeats=N/V;
  cg::cluster_group cluster=cg::this_cluster();
  int rank=cluster.block_rank(), tid=threadIdx.x;
  int logical=rank*per_cta+(tid%per_cta);
  int row=blockIdx.x/8;
  bool active=tid<per_cta;
  float s[N],alpha[N],beta[N],pre[N],post[N],b[N],ns[N],a2[N],carry[N],masked[N];
  __shared__ float partials[3][NW];
  #pragma unroll
  for(int r=0;r<repeats;r++) {
    int col=logical*V+r*logical_threads*V;
    glf<V>(a.stream+row*8192+col,s+r*V);
    glf<V>(a.alpha+col,alpha+r*V);
    glf<V>(a.beta+col,beta+r*V);
    glf<V>(a.alpha2+col,a2+r*V);
    glb<V>(a.pre+col,pre+r*V);
    if constexpr(POST) glb<V>(a.post+col,post+r*V);
    if constexpr(SLICED) {
      if(col>=1024) {
        #pragma unroll
        for(int j=0;j<V;j++) {
          int k=r*V+j;
          // Preserve the signed zero from the post weight as well as the
          // sliced boundary's alpha*stream FMA contraction.
          ns[k]=gf(alpha[k],s[k],gm(beta[k],gm(0.f,post[k])));
        }
        // carry is stored after both norms are formed.
      }
    }
  }
  // DSMEM destinations must exist before the first remote store. All work
  // above this barrier and the dependency wait is independent of the branch.
  cluster.sync();
  asm volatile("griddepcontrol.wait; griddepcontrol.launch_dependents;" ::: "memory");
  #pragma unroll
  for(int r=0;r<repeats;r++) {
    int col=logical*V+r*logical_threads*V;
    if constexpr(SLICED) {
      #pragma unroll
      for(int j=0;j<V;j++) b[r*V+j]=0.f;
      if(col<1024) {
        #pragma unroll
        for(int sk=0;sk<8;sk++) {
          float part[V];glf<V>(a.part+(sk*a.rows+row)*1024+col,part);
          #pragma unroll
          for(int j=0;j<V;j++) b[r*V+j]=ga(b[r*V+j],part[j]);
        }
      }
      #pragma unroll
      for(int j=0;j<V;j++) b[r*V+j]=gb(b[r*V+j]);
    } else {
      glb<V>(a.branch+row*8192+col,b+r*V);
    }
    if constexpr(POST) {
      #pragma unroll
      for(int j=0;j<V;j++) b[r*V+j]=gb(gm(b[r*V+j],post[r*V+j]));
    }
  }
  float r1=gr(cluster_squares<NW>(b,partials[0],cluster,rank),1.e-8f);
  #pragma unroll
  for(int r=0;r<repeats;r++) {
    int col=logical*V+r*logical_threads*V;
    if(!SLICED || col<1024) {
      #pragma unroll
      for(int j=0;j<V;j++) {
        int k=r*V+j;
        float bn=gb(gm(b[k],r1));
        if(SLICED || (PRELOADED_BASE && col<4096))
          ns[k]=gf(alpha[k],s[k],gm(beta[k],bn));
        else
          ns[k]=gf(beta[k],bn,gm(alpha[k],s[k]));
      }
      // carry is stored after both norms are formed.
    }
  }
  #pragma unroll
  for(int r=0;r<repeats;r++) {
    int col=logical*V+r*logical_threads*V;
    #pragma unroll
    for(int j=0;j<V;j++) {
      int k=r*V+j;
      carry[k]=gm(a2[k],ns[k]);
      masked[k]=(col+j>=1024) ? carry[k] : 0.f;
    }
  }
  float tail;
  float r2=gr(cluster_squares_pair<NW>(ns,masked,partials[1],partials[2],cluster,rank,tail),1.e-5f);
  if(rank==0 && tid==0) a.tail[row]=tail;
  #pragma unroll
  for(int r=0;r<repeats;r++) {
    int col=logical*V+r*logical_threads*V;
    float h[V];
    #pragma unroll
    for(int j=0;j<V;j++) h[j]=gm(gm(ns[r*V+j],r2),pre[r*V+j]);
    if(active) {
      gsb<V>(a.out+row*8192+col,h);
      gsf<V>(a.next+row*8192+col,carry+r*V);
      if constexpr(ROUTER) gsf<V>(a.router+row*8192+col,h);
    }
  }
}

template<typename F> void glue_launch(GlueArgs a,F fn,cudaStream_t stream) {
  cudaLaunchConfig_t cfg{};
  cfg.gridDim=dim3(a.rows*8);cfg.blockDim=dim3(128);cfg.stream=stream;
  cudaLaunchAttribute attrs[2]{};
  attrs[0].id=cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim={8,1,1};
  attrs[1].id=cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[1].val.programmaticStreamSerializationAllowed=1;
  cfg.attrs=attrs;cfg.numAttrs=2;
  auto e=cudaLaunchKernelEx(&cfg,fn,a);
  if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
// graft: boundary 1 (attention residual), BF16 [rows, 8192] branch, rows <= 16, optional FP32 router copy.
void b1(TV branch,TV stream,TV pre,TV alpha,TV beta,TV out,TV next,TV alpha2,TV tail,TV router,bool write_router) {
  GlueArgs a{(const BF*)branch.data_ptr(),(const BF*)pre.data_ptr(),(const BF*)pre.data_ptr(),
             (const float*)branch.data_ptr(),(const float*)stream.data_ptr(),
             (const float*)alpha.data_ptr(),(const float*)beta.data_ptr(),
             (BF*)out.data_ptr(),(float*)next.data_ptr(),(float*)router.data_ptr(),(int)stream.size(0),(const float*)alpha2.data_ptr(),(float*)tail.data_ptr()};
  if(a.rows<1 || a.rows>16) throw std::runtime_error("graft b1: rows must be 1..16");
  auto s=(cudaStream_t)TVMFFIEnvGetStream(stream.device().device_type,stream.device().device_id);
  if(write_router) {
    if(a.rows>1) glue_launch(a,glue_cluster_boundary<4,32,false,false,true,true>,s);
    else glue_launch(a,glue_cluster_boundary<4,32,false,false,true,false>,s);
  } else {
    if(a.rows>1) glue_launch(a,glue_cluster_boundary<4,32,false,false,false,true>,s);
    else glue_launch(a,glue_cluster_boundary<4,32,false,false,false,false>,s);
  }
}
'''

@_lru_cache(None)
def _sl_cluster_module():
	from tvm_ffi.cpp import load_inline as _tvm_load_inline
	return _tvm_load_inline(name=('sl_early_tail_' + _hashlib.md5(_SL_GLUE_CUDA.encode()).hexdigest()[:12] + '_S2r') + "_S2r",
							cuda_sources=_SL_GLUE_CUDA, functions=['b1'],
							extra_cuda_cflags=['-O3', '-std=c++17', '--use_fast_math'])

@triton.jit
def _sl_cluster_finish(P, T, CARRY, TAIL, BETA, POST, NEXT, SOUT, HOUT,
					   BC: tl.constexpr, USE_PDL: tl.constexpr = True):
	t = tl.program_id(0)
	tile = tl.program_id(1)
	c = tl.arange(0,1024)
	beta = tl.load(BETA+c)
	gp = tl.load(POST+c).to(tl.float32)
	carry = tl.load(CARRY+t*8192+c)
	tail = tl.load(TAIL+t)
	o = tile*BC+tl.arange(0,BC)
	outcarry = tl.load(CARRY+t*8192+o)
	gn = tl.load(NEXT+o).to(tl.float32)
	if USE_PDL:
		tl.extra.cuda.gdc_wait()
		tl.extra.cuda.gdc_launch_dependents()
	f = (tl.load(P+t*1024+c).to(tl.float32)*gp).to(tl.bfloat16).to(tl.float32)
	inv = tl.rsqrt(tl.sum(f*f,0)/8192.0+1e-8)
	n = (f*inv).to(tl.bfloat16).to(tl.float32)
	head = carry+beta*n
	invnext = tl.rsqrt((tail+tl.sum(head*head,0))/8192.0+1e-5)
	result = tl.where(o<1024,tl.gather(head,o%1024,0),outcarry)
	tl.store(SOUT+t*8192+o,result)
	tl.store(HOUT+t*8192+o,(result*invnext*gn).to(tl.bfloat16))

SL_CLUSTER_CONFIG={1: (8, 256), 8: (16, 1024)}
def _sl_cluster_after_attention(data, state, o_in, gate, T):
	dev = o_in.device
	f32 = dict(device=dev, dtype=torch.float32)
	tail = torch.empty((T,), **f32)
	s1 = torch.empty((T, HIDDEN), **f32)
	h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
	hr = torch.empty((T, HIDDEN), **f32) if T <= 8 else None
	if gate is None:
		P, S = dense(o_in, state["o"], T, state, "o")
	else:
		P, S = dense_ng(o_in, gate, state["o"], T, state)
	if S != 1 or P.dtype != torch.bfloat16:
		return _graft_after_attention(data,state,o_in,gate,T)
	g=state['graft']
	_sl_cluster_module().b1(P.view(T,8192),data['stream'],g['pre1'],g['alpha1'],g['beta1'],h,s1,g['alpha2'],tail,hr if T <= 8 else s1,T <= 8)
	mmp = state.get("mm_pick", {})
	ppick = mmp.get((_bucket(T), "pr"), False)
	P, S = _pool_router_fp32(h, hr, T, state, ppick)
	ids = torch.empty((T, 8), device=dev, dtype=torch.int32)
	lids = torch.empty((T, 8), device=dev, dtype=torch.int32)
	wts = torch.empty((T, 8), **f32)
	use_ma = bool(state["ma_ok"])
	if not use_ma:
		raise RuntimeError("no expert backend: the moe kernel is unavailable")
	xm = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
	if S == -1:
		pooled, logits = P
		_graft_al(pooled, logits, xm, ids, wts, lids)
		_sl_graft_route[(T, 2)](pooled, logits, logits, state["bias"], state["g_preexp"], ids, wts, xm,
							 data["local_start"], lids, SPLIT=True, EARLY=SL_ROUTE_CONFIG[_bucket(T)][2], MODE=SL_ROUTE_CONFIG[_bucket(T)][1], num_warps=SL_ROUTE_CONFIG[_bucket(T)][0], launch_pdl=True)
	elif S == 1 and P.shape[-1] == 4608 and P.dtype == torch.float32:
		allp = P.view(T, 4608)
		_graft_al(allp, xm, ids, wts, lids)
		_sl_graft_route[(T, 2)](allp, allp, allp, state["bias"], state["g_preexp"], ids, wts, xm,
							 data["local_start"], lids, SPLIT=False, EARLY=SL_ROUTE_CONFIG[_bucket(T)][2], MODE=SL_ROUTE_CONFIG[_bucket(T)][1], num_warps=SL_ROUTE_CONFIG[_bucket(T)][0], launch_pdl=True)
	else:
		_route[(T,)](P, S, T, state["bias"], state["g_preexp"], ids, wts, xm, data["local_start"], lids,
					 PERMUTED=False, num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	if use_ma:
		m = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
		ext = _moe(T, state)
		if MOE_HAS_PDL:
			ext.okc_set_pdl(1 if _pdl(T) else 0)
		for m0 in range(0, T, _MA_MMAX):
			m1 = min(T, m0 + _MA_MMAX)
			ext.okc_run(state["ma_w"], state["ma_scratch"], xm[m0:m1], lids[m0:m1], wts[m0:m1], m[m0:m1], 0, 32,
						state["nsm"])
	wu = state["unpool_slice"] if T <= 8 else state["unpool"]
	P, S = dense(m, wu, T, state, "un")
	nu = wu.shape[0]
	s2 = torch.empty((T, HIDDEN), **f32)
	out = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
	if S != 1 or P.dtype != torch.bfloat16:
		raise RuntimeError('small-load cluster requires BF16 sliced unpooler')
	nw,bc=SL_CLUSTER_CONFIG[_bucket(T)]
	_sl_cluster_finish[(T,8192//bc)](P,T,s1,tail,g['beta2'],g['post2'],g['pre2'],s2,out,BC=bc,num_warps=nw,launch_pdl=True)
	return out, s2, ids


_sl_previous_after_attention=_after_attention

def _after_attention(data,state,o_in,gate,T):
	if _bucket(T) in SL_CLUSTER_CONFIG and 'graft' in state and state.get('compose_graft_enabled', {}).get(_bucket(T), True):
		return _sl_cluster_after_attention(data,state,o_in,gate,T)
	return _sl_previous_after_attention(data,state,o_in,gate,T)

_sl_previous_prepare=prepare

def prepare(weights):
	st=_sl_previous_prepare(weights)
	_sl_cluster_module()
	return st
@triton.jit
def _sl_graft_route(POOLED, LOGITS, ALL, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, SPLIT: tl.constexpr, EARLY: tl.constexpr, MODE: tl.constexpr):
	t = tl.program_id(0)
	kind = tl.program_id(1)
	if EARLY:
		_gdc_launch()
	_gdc_wait()
	if not EARLY:
		_gdc_launch()
	if kind == 0:
		c = tl.arange(0, 4096)
		if SPLIT:
			pooled = tl.load(POOLED + t * 4096 + c).to(tl.float32)
		else:
			pooled = tl.load(ALL + t * 4608 + c)
		gpre = 1.0 + tl.load(GPRE + c).to(tl.float32)
		x = pooled * tl.rsqrt(tl.sum(pooled * pooled, 0) / 4096.0 + 1e-5) * gpre
		tl.store(XOUT + t * 4096 + c, x.to(tl.bfloat16))
	else:
		e = tl.arange(0, 256)
		if SPLIT:
			logit = tl.load(LOGITS + t * 256 + e)
		else:
			logit = tl.load(ALL + t * 4608 + 4096 + e) + tl.load(ALL + t * 4608 + 4352 + e)
		sc = tl.sigmoid(logit * 0.1767766952966369)
		sel = sc + tl.load(BIAS + e)
		k8 = tl.arange(0, 8)
		if MODE != 2:
			bits = sel.to(tl.uint32, bitcast=True)
			ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000).to(tl.uint32)
			packed = (ordered.to(tl.uint64) << 32) | (255 - e).to(tl.uint64)
			if MODE == 0:
				picked = tl.topk(packed, 8)
			else:
				sorted_values = tl.sort(packed, descending=True)
				picked = tl.gather(sorted_values, k8, 0)
			ids = (255 - (picked & 255)).to(tl.int32)
			wv = tl.gather(sc, ids, 0)
		else:
			ids = tl.zeros([8], dtype=tl.int32)
			wv = tl.zeros([8], dtype=tl.float32)
			for k in tl.static_range(8):
				idx = tl.argmax(sel, 0)
				val = tl.sum(tl.where(e == idx, sc, 0.0), 0)
				ids = tl.where(k8 == k, idx, ids)
				wv = tl.where(k8 == k, val, wv)
				sel = tl.where(e == idx, float("-inf"), sel)
		wv = wv / (tl.sum(wv, 0) + 1e-15)
		tl.store(IDS + t * 8 + k8, ids)
		lid = (ids - tl.load(LS) + 256) % 256
		tl.store(LIDS + t * 8 + k8, tl.where(lid < 32, lid, -1))
		tl.store(WTS + t * 8 + k8, wv)

SL_ROUTE_CONFIG={1: (8, 0, 0), 8: (4, 0, 0)}
@triton.jit
def _sl_tile_route(POOLED, LOGITS, ALL, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, SPLIT: tl.constexpr, EARLY: tl.constexpr, MODE: tl.constexpr, PARTS: tl.constexpr, PRELOAD: tl.constexpr):
	t = tl.program_id(0)
	kind = tl.program_id(1)
	if kind<PARTS:
		c=tl.arange(0,4096)
		oc=kind*(4096//PARTS)+tl.arange(0,4096//PARTS)
		if PRELOAD:
			gpre=1.0+tl.load(GPRE+oc).to(tl.float32)
		_gdc_launch()
		_gdc_wait()
		if SPLIT:
			pooled=tl.load(POOLED+t*4096+c).to(tl.float32)
		else:
			pooled=tl.load(ALL+t*4608+c)
		inv=tl.rsqrt(tl.sum(pooled*pooled,0)/4096.0+1e-5)
		if not PRELOAD:
			gpre=1.0+tl.load(GPRE+oc).to(tl.float32)
		if PARTS==1:
			vals=pooled
		elif SPLIT:
			vals=tl.load(POOLED+t*4096+oc).to(tl.float32)
		else:
			vals=tl.load(ALL+t*4608+oc)
		tl.store(XOUT+t*4096+oc,(vals*inv*gpre).to(tl.bfloat16))
	else:
		e = tl.arange(0, 256)
		if PRELOAD:
			bias=tl.load(BIAS+e)
			ls=tl.load(LS)
		_gdc_launch()
		_gdc_wait()
		if not PRELOAD:
			bias=tl.load(BIAS+e)
			ls=tl.load(LS)
		if SPLIT:
			logit = tl.load(LOGITS + t * 256 + e)
		else:
			logit = tl.load(ALL + t * 4608 + 4096 + e) + tl.load(ALL + t * 4608 + 4352 + e)
		sc = tl.sigmoid(logit * 0.1767766952966369)
		sel = sc + bias
		k8 = tl.arange(0, 8)
		if MODE != 2:
			bits = sel.to(tl.uint32, bitcast=True)
			ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000).to(tl.uint32)
			packed = (ordered.to(tl.uint64) << 32) | (255 - e).to(tl.uint64)
			if MODE == 0:
				picked = tl.topk(packed, 8)
			else:
				sorted_values = tl.sort(packed, descending=True)
				picked = tl.gather(sorted_values, k8, 0)
			ids = (255 - (picked & 255)).to(tl.int32)
			wv = tl.gather(sc, ids, 0)
		else:
			ids = tl.zeros([8], dtype=tl.int32)
			wv = tl.zeros([8], dtype=tl.float32)
			for k in tl.static_range(8):
				idx = tl.argmax(sel, 0)
				val = tl.sum(tl.where(e == idx, sc, 0.0), 0)
				ids = tl.where(k8 == k, idx, ids)
				wv = tl.where(k8 == k, val, wv)
				sel = tl.where(e == idx, float("-inf"), sel)
		wv = wv / (tl.sum(wv, 0) + 1e-15)
		tl.store(IDS + t * 8 + k8, ids)
		lid = (ids - ls + 256) % 256
		tl.store(LIDS + t * 8 + k8, tl.where(lid < 32, lid, -1))
		tl.store(WTS + t * 8 + k8, wv)

SL_TILE_CONFIG={1:(4,1,True),8:(4,4,True)}
def _sl_tile_after_attention(data, state, o_in, gate, T):
	dev = o_in.device
	f32 = dict(device=dev, dtype=torch.float32)
	tail = torch.empty((T,), **f32)
	s1 = torch.empty((T, HIDDEN), **f32)
	h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
	hr = torch.empty((T, HIDDEN), **f32) if T <= 8 else None
	if gate is None:
		P, S = dense(o_in, state["o"], T, state, "o")
	else:
		P, S = dense_ng(o_in, gate, state["o"], T, state)
	if S != 1 or P.dtype != torch.bfloat16:
		return _graft_after_attention(data,state,o_in,gate,T)
	g=state['graft']
	_sl_cluster_module().b1(P.view(T,8192),data['stream'],g['pre1'],g['alpha1'],g['beta1'],h,s1,g['alpha2'],tail,hr if T <= 8 else s1,T <= 8)
	mmp = state.get("mm_pick", {})
	ppick = mmp.get((_bucket(T), "pr"), False)
	P, S = _pool_router_fp32(h, hr, T, state, ppick)
	ids = torch.empty((T, 8), device=dev, dtype=torch.int32)
	lids = torch.empty((T, 8), device=dev, dtype=torch.int32)
	wts = torch.empty((T, 8), **f32)
	use_ma = bool(state["ma_ok"])
	if not use_ma:
		raise RuntimeError("no expert backend: the moe kernel is unavailable")
	xm = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
	if S == -1:
		pooled, logits = P
		_graft_al(pooled, logits, xm, ids, wts, lids)
		_sl_tile_route[(T,SL_TILE_CONFIG[_bucket(T)][1]+1)](pooled, logits, logits, state["bias"], state["g_preexp"], ids, wts, xm,
							 data["local_start"], lids, SPLIT=True, EARLY=SL_ROUTE_CONFIG[_bucket(T)][2], MODE=SL_ROUTE_CONFIG[_bucket(T)][1], PARTS=SL_TILE_CONFIG[_bucket(T)][1], PRELOAD=SL_TILE_CONFIG[_bucket(T)][2], num_warps=SL_TILE_CONFIG[_bucket(T)][0], launch_pdl=True)
	elif S == 1 and P.shape[-1] == 4608 and P.dtype == torch.float32:
		allp = P.view(T, 4608)
		_graft_al(allp, xm, ids, wts, lids)
		_sl_tile_route[(T,SL_TILE_CONFIG[_bucket(T)][1]+1)](allp, allp, allp, state["bias"], state["g_preexp"], ids, wts, xm,
							 data["local_start"], lids, SPLIT=False, EARLY=SL_ROUTE_CONFIG[_bucket(T)][2], MODE=SL_ROUTE_CONFIG[_bucket(T)][1], PARTS=SL_TILE_CONFIG[_bucket(T)][1], PRELOAD=SL_TILE_CONFIG[_bucket(T)][2], num_warps=SL_TILE_CONFIG[_bucket(T)][0], launch_pdl=True)
	else:
		_route[(T,)](P, S, T, state["bias"], state["g_preexp"], ids, wts, xm, data["local_start"], lids,
					 PERMUTED=False, num_warps=8, USE_PDL=_pdl(T), launch_pdl=_pdl(T))
	if use_ma:
		m = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
		ext = _moe(T, state)
		if MOE_HAS_PDL:
			ext.okc_set_pdl(1 if _pdl(T) else 0)
		for m0 in range(0, T, _MA_MMAX):
			m1 = min(T, m0 + _MA_MMAX)
			ext.okc_run(state["ma_w"], state["ma_scratch"], xm[m0:m1], lids[m0:m1], wts[m0:m1], m[m0:m1], 0, 32,
						state["nsm"])
	wu = state["unpool_slice"] if T <= 8 else state["unpool"]
	P, S = dense(m, wu, T, state, "un")
	nu = wu.shape[0]
	s2 = torch.empty((T, HIDDEN), **f32)
	out = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
	if S != 1 or P.dtype != torch.bfloat16:
		raise RuntimeError('small-load cluster requires BF16 sliced unpooler')
	nw,bc=SL_CLUSTER_CONFIG[_bucket(T)]
	_sl_cluster_finish[(T,8192//bc)](P,T,s1,tail,g['beta2'],g['post2'],g['pre2'],s2,out,BC=bc,num_warps=nw,launch_pdl=True)
	return out, s2, ids


_sl_tile_prior_after=_after_attention
def _after_attention(data,state,o_in,gate,T):
	if _bucket(T) in SL_TILE_CONFIG and 'graft' in state and state.get('compose_graft_enabled', {}).get(_bucket(T), True):
		return _sl_tile_after_attention(data,state,o_in,gate,T)
	return _sl_tile_prior_after(data,state,o_in,gate,T)



_DE_EXT=None
_DE_RUN=bfp__run_sk2
_DE_PREPARE=prepare

def _de_source():
 cfg=('qkv8n_r144','qkv_gate',2304,24,3,1,4,2,2,1)
 _,nstage=bfp__sk2_geom(cfg,8)
 dispatch=f'launch_sk2<1, 8, 3, 1, 4, 2, {nstage}, true, false, 2, 1, __nv_bfloat16>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return;'
 source=bfp_SK2_SRC.replace('@@SK2_DISPATCH@@',dispatch).replace('@@SK2F_DISPATCH@@','')
 source=source.replace('(NSTAGE >= 4 ? 4 : NSTAGE)','4').replace('NW + (COMP ? NESC : 0)','NW')
 source=source.replace('  static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");','')
 a=source.index('      int pe = 1;');b=source.index('\n    }\n    mbar_arrive(cbar);',a)
 source=source[:a]+r"""
      for(int pe=1+ew;pe<=cnt;pe+=NESC) {
        const int2 e=ptab_s[pe];const int kk=e.x&65535;
        if(lane<M && kk>=gs0*KST && kk<(gs0+nst)*KST)
          cr[lane*CP+(e.x>>16)] += __int_as_float(e.y)*__bfloat162float(x[(size_t)lane*K+kk]);
      }
"""+source[b:]
 shared=bfp_CUDA_SRC.replace('@@MBAR@@',bfp_MBAR_HELPERS).replace('@@BODY@@','')
 return shared+bfp_MAP_SRC+source

def _de_ext():
 global _DE_EXT
 if _DE_EXT is None:
  import hashlib
  source=_de_source();tag=hashlib.md5(source.encode()).hexdigest()[:12];source=source.replace('sk2_kernel','sk2_kernel_narrow_'+tag).replace('launch_sk2','launch_sk2_narrow_'+tag);cpp=bfp_CPP_SRC[bfp_CPP_SRC.index('void sk2('):bfp_CPP_SRC.index('void sk2f(')]+'void sk2_set_pdl(int64_t n);'
  _DE_EXT=load_inline(('proj_dl_escape_'+hashlib.md5(source.encode()).hexdigest()[:12]+'_S2r') + "_S2r",'#include <torch/extension.h>\n'+cpp,
	cuda_sources=source,functions=['sk2','sk2_set_pdl'],no_implicit_headers=True,extra_cuda_cflags=['-O3','-gencode=arch=compute_90,code=sm_90'],verbose=False)
 return _DE_EXT

def prepare(weights):
 _de_ext()
 return _DE_PREPARE(weights)

def bfp__run_sk2(x,layer,m,n,k,state,dg=0,dbg=None):
 if layer!='qkv_gate' or not 2<=m<=8:return _DE_RUN(x,layer,m,n,k,state,dg,dbg)
 name=bfp__sk2_name(layer,m);ci,stream,tab,pmax,b4,n_rows=state['sk2'][name]
 out=torch.empty((m,n),device=x.device,dtype=torch.bfloat16)
 ext=_de_ext();ext.sk2_set_pdl(bfp_SK2_PDL)
 ext.sk2(stream,x,out,tab,pmax,b4,m,n,k,ci,bfp__sk2_tokr(m),dg,state['dummy'] if dbg is None else dbg)
 return out

import threading as _GlueContextThreading
_GLUE_CONTEXT_TLS = _GlueContextThreading.local()
_GLUE_CONTEXT_API = None

def _glue_context_api():
	global _GLUE_CONTEXT_API
	if _GLUE_CONTEXT_API is None:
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
		_GLUE_CONTEXT_API = api
	return _GLUE_CONTEXT_API

def _glue_context_check(status, operation):
	if status:
		raise RuntimeError(f"{operation} failed with CUDA driver status {status}")

def _glue_bind_context(x):
	index = x.device.index if x.device.index is not None else 0
	if getattr(_GLUE_CONTEXT_TLS, "device", None) == index:
		return
	api = _glue_context_api()
	context = _C.c_void_p()
	_glue_context_check(api.cuCtxGetCurrent(_C.byref(context)), "cuCtxGetCurrent")
	current_device = _C.c_int(-1)
	if context.value:
		_glue_context_check(api.cuCtxGetDevice(_C.byref(current_device)), "cuCtxGetDevice")
	if not context.value or current_device.value != index:
		device, primary = _C.c_int(), _C.c_void_p()
		_glue_context_check(api.cuDeviceGet(_C.byref(device), index), "cuDeviceGet")
		_glue_context_check(api.cuDevicePrimaryCtxRetain(_C.byref(primary), device), "cuDevicePrimaryCtxRetain")
		_glue_context_check(api.cuCtxSetCurrent(primary), "cuCtxSetCurrent")
	_GLUE_CONTEXT_TLS.device = index

_glue_context_parent_kernel = kernel_fn
def kernel_fn(data, state):
	_glue_bind_context(data["attn_input"])
	return _glue_context_parent_kernel(data, state)



@triton.jit
def _router_input_norm(S1, G, OUT):
	t = tl.program_id(0)
	offs = tl.arange(0, 8192)
	s1 = tl.load(S1 + t * 8192 + offs)
	gw = 1.0 + tl.load(G + offs).to(tl.float32)
	hh = s1 * tl.rsqrt(tl.sum(s1 * s1, 0) / 8192.0 + 1e-5) * gw
	tl.store(OUT + t * 8192 + offs, hh)


def _pool_router_fp32(h, hr, T, state, ppick):
	if T <= 8:
		if state.get("bfp") is not None and ppick in ("bfp", "bfpf"):
			if ppick == "bfpf":
				_bfp_pdl(T, "pool")
			pooled = _bfp_gemm(state, "pool", h, T, D_EXPERT, HIDDEN)
		else:
			pooled = F.linear(h, state["pr"][:D_EXPERT])
		logits = _router_fp32_gemv(hr, state)
		return (pooled, logits), -1
	if ppick == "bfpf" and T <= 32 and state.get("bfp") is not None:
		_bfp_pdl(T, "pool")
		return bfp_fused_pooler_router(h, state["bfp"]), -1
	if ppick == "bfp" and state.get("bfp") is not None:
		pooled = _bfp_gemm(state, "pool", h, T, D_EXPERT, HIDDEN)
		logits = _bfp_gemm(state, "router", h, T, N_EXPERTS, HIDDEN)
		return (pooled, logits), -1
	return dense(h, state["pr"], T, state, "pr")


_tune_with_bias_restore = _tune


def _tune(st, log=False):
	bias0 = st["bias"].clone()
	try:
		return _tune_with_bias_restore(st, log=log)
	finally:
		st["bias"].copy_(bias0)


_moe_global_cache = _moe


class _RouterExt:
	def __init__(self, module):
		self._module = module

	def __getattr__(self, name):
		return getattr(self._module, name)

	def __deepcopy__(self, memo):
		return self


def _moe(M=None, state=None):
	if state is None:
		return _moe_global_cache(M)
	sfx = tuple(state["ma_sfx"])
	if M is not None and MOE_TINY_DEFINES and M <= MOE_TINY_MAX_M:
		key, defines = "tiny", MOE_TINY_DEFINES
	elif M is not None and MOE_TINY2_DEFINES and M <= MOE_TINY2_MAX_M and (sfx or "-DOKC_WGS=1" not in tuple(MOE_TINY2_DEFINES)):
		key, defines = "tiny2", MOE_TINY2_DEFINES
	elif M is not None and MOE_MID_DEFINES and M <= MOE_MID_MAX_M:
		key, defines = "mid", MOE_MID_DEFINES
	elif M is not None and 16 < M <= 32 and tuple(_main_defines(sfx)) == tuple(MOE_DEFINES):
		key, defines = "b4", tuple(MOE_DEFINES) + ("-DOKC_B4FIN=1",)
	else:
		key, defines = "main", _main_defines(sfx)
	ext = state["ma_ext"].get(key)
	if ext is None:
		ext = _RouterExt(_ma_ext(tuple(defines) + sfx))
		if MOE_HAS_PDL:
			ext.okc_set_pdl(0)
		state["ma_ext"][key] = ext
	return ext


_router_fp32_parent_prepare = prepare


def prepare(weights):
	st = _router_fp32_parent_prepare(weights)
	for T in (1, 8, 16, 32, 128, 256):
		_moe(T, st)
	return st



_ROUTER_FP32_CUDA = r"""
#include <cuda_runtime.h>
#include <stdint.h>

__global__ __launch_bounds__(256) void router_fp32_kernel(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int m) {
  const int expert = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* row = w + (size_t)expert * 8192;
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int k = tid * 4; k < 8192; k += 1024) {
    const float4 b = *(const float4*)(row + k);
#pragma unroll
    for (int t = 0; t < 8; ++t) if (t < m) {
      const float4 a = *(const float4*)(x + (size_t)t * 8192 + k);
      acc[t] = fmaf(a.x, b.x, acc[t]);
      acc[t] = fmaf(a.y, b.y, acc[t]);
      acc[t] = fmaf(a.z, b.z, acc[t]);
      acc[t] = fmaf(a.w, b.w, acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < 8; ++t) {
#pragma unroll
    for (int d = 16; d; d >>= 1) acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], d);
  }
  __shared__ float partial[8][8];
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < 8; ++t) partial[warp][t] = acc[t];
  }
  __syncthreads();
  if (warp < m) {
    float v = lane < 8 ? partial[lane][warp] : 0.f;
#pragma unroll
    for (int d = 4; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    if (lane == 0) out[(size_t)warp * 256 + expert] = v;
  }
}

int router_fp32_launch(int64_t x, int64_t w, int64_t out, int m, int64_t stream) {
  if (m < 1 || m > 8) return -1;
  router_fp32_kernel<<<256, 256, 0, (cudaStream_t)stream>>>(
      (const float*)x, (const float*)w, (float*)out, m);
  return (int)cudaGetLastError();
}
"""
_ROUTER_FP32_EXT = None


def _router_fp32_ext():
	global _ROUTER_FP32_EXT
	if _ROUTER_FP32_EXT is None:
		import hashlib
		digest = hashlib.md5(_ROUTER_FP32_CUDA.encode()).hexdigest()[:12]
		cpp = '#include <pybind11/pybind11.h>\n#include <stdint.h>\nint router_fp32_launch(int64_t,int64_t,int64_t,int,int64_t);'
		_ROUTER_FP32_EXT = load_inline(
			name=('router_fp32_' + digest + '_S2r') + "_S2r",
			cpp_sources=cpp,
			cuda_sources=_ROUTER_FP32_CUDA,
			functions=['router_fp32_launch'],
			no_implicit_headers=True,
			with_pytorch_error_handling=False,
			verbose=False,
			extra_cuda_cflags=['-O3', '-gencode=arch=compute_90,code=sm_90'])
	return _ROUTER_FP32_EXT


def _router_fp32_gemv(x, state):
	m = x.shape[0]
	out = torch.empty((m, 256), dtype=torch.float32, device=x.device)
	rc = state['router_fp32_ext'].router_fp32_launch(
		x.data_ptr(), state['router_fp32'].data_ptr(), out.data_ptr(), m,
		torch.cuda.current_stream().cuda_stream)
	if rc:
		raise RuntimeError(f'FP32 router launch failed: {rc}')
	return out


_router_fp32_native_parent_prepare = prepare


def prepare(weights):
	state = _router_fp32_native_parent_prepare(weights)
	state['router_fp32_ext'] = _RouterExt(_router_fp32_ext())
	return state


_kfix_router_fp32_gemv = _router_fp32_gemv
def _router_fp32_gemv(x, state):
	if state.get('router_fp32_ext') is None:
		state['router_fp32_ext'] = _RouterExt(_router_fp32_ext())
	return _kfix_router_fp32_gemv(x, state)


GLE_T = {1: True}
GLE_FRT = True
GLE_ILV = 1
GLE_CAPTURE = None
GLE_RC = {1: 8}
_GLE_EXT = None


def _gle_source():
	cfg = next(c for c in bfp_SK2_CONFIGS if c[0] == bfp_SK2_PICK[("o", 8)])
	name, layer, n_rows, R, NT, NWR, WSK, UPW, NACC, CL = cfg
	assert (layer, R, NWR * WSK, CL) == ("o", 32, 4, 1), cfg
	_, nstage = bfp__sk2_geom(cfg, 8)
	s = bfp_SK2_SRC
	s = s.replace("#define SK2_DIAG 0", "#define SK2_DIAG 0\n"
				  "struct GleEpi { const float *s, *a, *b, *a2; const __nv_bfloat16* p; __nv_bfloat16* uv; float* part; float* uvf; const float *x32, *w32; int fpr, ilv; };\n"
				  "static GleEpi g_gle;", 1)
	s = s.replace("           float* __restrict__ part, int* __restrict__ rcnt, int pdl) {",
				  "           float* __restrict__ part, int* __restrict__ rcnt, int pdl, const GleEpi ep) {", 1)
	pre = r"""  __shared__ __align__(16) float4 gx_s[64], gx_a[64], gx_b[64], gx_a2[64];
  __shared__ __align__(16) uint2 gx_p[64];
  // the epilogue's input-side vectors (residual stream row, alpha / beta / alpha2 / pre) go to shared memory by
  // cp.async before the wait and are awaited only in the epilogue: no registers held across the main loop (2 CTAs / SM
  // next to attention) and no stall behind the pre-wait weight stages
  // ep.s is data['stream'], the layer's input residual stream: nothing in the call writes it, which is what makes this
  // pre-wait copy safe (keep it that way: any in-call writer of data['stream'] must move this copy after the wait)
  if (!FUSE && tid < 8 * M) {   // o only (this source also holds the fused pooler)
    const size_t col = (size_t)cta * R + (tid & 7) * 4;
    const uint32_t d0 = (uint32_t)__cvta_generic_to_shared(&gx_s[tid]);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d0), "l"(ep.s + (size_t)(tid >> 3) * N + col) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t)__cvta_generic_to_shared(&gx_a[tid])), "l"(ep.a + col) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t)__cvta_generic_to_shared(&gx_b[tid])), "l"(ep.b + col) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((uint32_t)__cvta_generic_to_shared(&gx_a2[tid])), "l"(ep.a2 + col) : "memory");
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"((uint32_t)__cvta_generic_to_shared(&gx_p[tid])), "l"(ep.p + col) : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
"""
	anchor = '  __syncthreads();\n  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");   // every thread'
	assert s.count(anchor) == 1
	s = s.replace(anchor, pre + anchor, 1)
	epi = r"""  constexpr int R4 = R / 4;
  if constexpr (!FUSE) {   // o: the gle epilogue; the fused pooler keeps the stock epilogue loop below
  static_assert(R4 == 8 && CL == 1 && sizeof(OutT) == 2, "gle epilogue: o8h geometry, BF16 out");
    const int tt = tid >> 3, row = (tid & 7) * 4;
    const bool on = tid < R4 * M;
    float q[7] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (on) {
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if constexpr (COMP) {
#pragma unroll
        for (int c = 0; c < NESC; ++c) {
          v.x += corr[c * CSZ + tt * CP + row];
          v.y += corr[c * CSZ + tt * CP + row + 1];
          v.z += corr[c * CSZ + tt * CP + row + 2];
          v.w += corr[c * CSZ + tt * CP + row + 3];
        }
      }
#pragma unroll
      for (int w = 0; w < WSK; ++w) {
        const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
        v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
      }
      const size_t col = (size_t)cta * R + row;
      OutT* o = out + (size_t)tt * N + col;
      __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
      uint2 pk;
      pk.x = *reinterpret_cast<uint32_t*>(&lo);
      pk.y = *reinterpret_cast<uint32_t*>(&hi);
      *reinterpret_cast<uint2*>(o) = pk;
      const float pf[4] = {__low2float(lo), __high2float(lo), __low2float(hi), __high2float(hi)};
      asm volatile("cp.async.wait_all;" ::: "memory");   // this thread's own copies
      const uint2 xp = gx_p[tid];
      const float4 xs = gx_s[tid], xa = gx_a[tid], xb = gx_b[tid], xa2 = gx_a2[tid];
      const float4 xas = make_float4(__fmul_rn(xa.x, xs.x), __fmul_rn(xa.y, xs.y), __fmul_rn(xa.z, xs.z), __fmul_rn(xa.w, xs.w));
      // pre = 1 + pre_ffn_norm in FP32 (the reference's (1 + w), not a BF16-rounded copy)
      const float pp[4] = {__fadd_rn(1.f, __uint_as_float(xp.x << 16)), __fadd_rn(1.f, __uint_as_float(xp.x & 0xffff0000u)),
                           __fadd_rn(1.f, __uint_as_float(xp.y << 16)), __fadd_rn(1.f, __uint_as_float(xp.y & 0xffff0000u))};
      const float ex_as[4] = {xas.x, xas.y, xas.z, xas.w}, ex_b[4] = {xb.x, xb.y, xb.z, xb.w};
      const float ex_a2[4] = {xa2.x, xa2.y, xa2.z, xa2.w};
      float uu[4], vv[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float as = ex_as[j], bp = __fmul_rn(ex_b[j], pf[j]);
        uu[j] = __fmul_rn(as, pp[j]);
        vv[j] = __fmul_rn(bp, pp[j]);
        q[0] = __fmaf_rn(pf[j], pf[j], q[0]);
        q[1] = __fmaf_rn(as, as, q[1]);
        q[2] = __fmaf_rn(as, bp, q[2]);
        q[3] = __fmaf_rn(bp, bp, q[3]);
        if (col >= 1024) {
          const float x = __fmul_rn(ex_a2[j], as), y = __fmul_rn(ex_a2[j], bp);
          q[4] = __fmaf_rn(x, x, q[4]);
          q[5] = __fmaf_rn(x, y, q[5]);
          q[6] = __fmaf_rn(y, y, q[6]);
        }
      }
      // u, v: FP32 rows for the router (uvf) and BF16 rows for the pooler (uv); rows tt (u) and M + tt (v)
      auto put = [&](const float* f, size_t r) {
        __nv_bfloat162 h0 = __floats2bfloat162_rn(f[0], f[1]), h1 = __floats2bfloat162_rn(f[2], f[3]);
        uint2 hk;
        hk.x = *reinterpret_cast<uint32_t*>(&h0); hk.y = *reinterpret_cast<uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(ep.uv + r * N + col) = hk;
        *reinterpret_cast<float4*>(ep.uvf + r * N + col) = make_float4(f[0], f[1], f[2], f[3]);
      };
      put(uu, (size_t)tt);
      put(vv, (size_t)(M + tt));
    }
    // the 8 lanes of one token (one aligned lane group) sum their columns: one partial row per (CTA, token)
#pragma unroll
    for (int k = 0; k < 7; ++k) {
      q[k] += __shfl_xor_sync(0xffffffffu, q[k], 4);
      q[k] += __shfl_xor_sync(0xffffffffu, q[k], 2);
      q[k] += __shfl_xor_sync(0xffffffffu, q[k], 1);
    }
    if (on && (tid & 7) == 0) {
      float4* pq = reinterpret_cast<float4*>(ep.part + ((size_t)cta * M + tt) * 8);
      pq[0] = make_float4(q[0], q[1], q[2], q[3]);
      pq[1] = make_float4(q[4], q[5], q[6], 0.f);
    }
  }
  else
  for (int idx = tid; idx < R4 * M; idx += NC) {
"""
	anchor = '  constexpr int R4 = R / 4;\n  for (int idx = tid; idx < R4 * M; idx += NC) {'
	assert s.count(anchor) == 1
	s = s.replace(anchor, epi, 1)
	fpr_stage = (
		"        } else if (ep.fpr) {   // FP32 router stage j = st - nst: columns rq * 2048 + 512 j .. + 511\n"
		"          const int kb = rq * 2048 + (st - nst) * 512;\n"
		"          mbar_expect_tx(full0 + 8 * slot, 8 * 2048 + M * 2048);\n"
		"          for (int r = 0; r < 8; ++r)\n"
		"            bulk_g2s(s0 + r * 2048, reinterpret_cast<const uint8_t*>(ep.w32 + (size_t)(rt * 8 + r) * 8192 + kb), 2048, full0 + 8 * slot);\n"
		"          for (int t = 0; t < M; ++t)\n"
		"            bulk_g2s(s0 + 16384 + t * 2048, reinterpret_cast<const uint8_t*>(ep.x32 + (size_t)t * 8192 + kb), 2048, full0 + 8 * slot);\n"
		"        } else {   // router piece: global router stage rq * 4 + j of tile rt")
	fpr_cons = (
		"  if constexpr (FUSE) {\n    if (ep.fpr) {\n"
		"      static_assert(!FUSE || (NW == 8 && SST >= 32768), \"fp32 router stages: 8 consumer warps, 32 KB slots\");\n"
		"      // thread: column group cg = tid & 127 (4 of the stage's 512 columns) x all 8 router rows x tokens 4h .. 4h + 3\n"
		"      // (h = tid >> 7): every shared-memory float4 is read by 2 threads, not 8 warps; FP32 FMAs\n"
		"      const int cg = tid & 127, th = tid >> 7;\n"
		"      float af[32];\n"
		"#pragma unroll\n"
		"      for (int i = 0; i < 32; ++i) af[i] = 0.f;\n"
		"      for (int st = nst; st < nstt; ++st) {\n"
		"        const int slot = st % NSTAGE;\n"
		"        mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);\n"
		"        const float* ws = reinterpret_cast<const float*>(gbase + slot * SST) + cg * 4;\n"
		"        const float* xs = reinterpret_cast<const float*>(gbase + slot * SST + 16384) + cg * 4;\n"
		"        float4 xa[4];\n"
		"#pragma unroll\n"
		"        for (int u = 0; u < 4; ++u)\n"
		"          xa[u] = (th * 4 + u < M) ? *reinterpret_cast<const float4*>(xs + (th * 4 + u) * 512) : make_float4(0.f, 0.f, 0.f, 0.f);\n"
		"#pragma unroll\n"
		"        for (int r = 0; r < 8; ++r) {\n"
		"          const float4 bw = *reinterpret_cast<const float4*>(ws + r * 512);\n"
		"#pragma unroll\n"
		"          for (int u = 0; u < 4; ++u) {\n"
		"            float v = af[r * 4 + u];\n"
		"            v = fmaf(xa[u].x, bw.x, v); v = fmaf(xa[u].y, bw.y, v); v = fmaf(xa[u].z, bw.z, v); v = fmaf(xa[u].w, bw.w, v);\n"
		"            af[r * 4 + u] = v;\n"
		"          }\n"
		"        }\n"
		"        __syncwarp();\n"
		"        if (lane == 0) mbar_arrive(empty0 + 8 * slot);\n"
		"      }\n"
		"      // reduction over the 128 column groups through the (now idle) ring: red[th][cg][33] (static indices only)\n"
		"      if constexpr (COMP) mbar_wait(cbar, 0);   // as the BF16 router: the escape warps are done with the ring\n"
		"      named_bar(1, NC);                         // and every consumer is done reading its last stage\n"
		"      float* red32 = reinterpret_cast<float*>(gbase);\n"
		"#pragma unroll\n"
		"      for (int i = 0; i < 32; ++i) red32[(th * 128 + cg) * 33 + i] = af[i];\n"
		"      named_bar(1, NC);\n"
		"      float* red2 = red32 + 256 * 33;\n"
		"      {\n"
		"        const int o = tid & 63, pq = tid >> 6, h = o >> 5, e = o & 31;\n"
		"        float v = 0.f;\n"
		"        for (int c = pq * 32; c < pq * 32 + 32; ++c) v += red32[(h * 128 + c) * 33 + e];\n"
		"        red2[pq * 64 + o] = v;\n"
		"      }\n"
		"      named_bar(1, NC);\n"
		"      if (tid < 64) {\n"
		"        const int h = tid >> 5, e = tid & 31, r = e >> 2, t = h * 4 + (e & 3);\n"
		"        const float v = red2[tid] + red2[64 + tid] + red2[128 + tid] + red2[192 + tid];\n"
		"        if (t < M) __stcg(part + ((size_t)rt * 4 + rq) * 32 * 8 + t * 8 + r, v);\n"
		"      }\n"
		"      named_bar(1, NC);\n"
		"    } else {\n    // router piece:")
	ilv_edits = (
		("  const int P = (CL == 1 && pdl > 0) ? min(pdl & 15, min(NSTAGE, nst)) : 1;\n",
		 "  const int P = (CL == 1 && pdl > 0) ? min(pdl & 15, min(NSTAGE, nst)) : 1;\n"
		 "  const bool ilv = FUSE && ep.fpr && ep.ilv && (nstt % 4) == 0 && nstt / 4 > P;\n"
		 "  const int PER = ilv ? nstt / 4 : (1 << 30);\n"
		 "  const int OFF = ilv ? (ep.ilv == 2 ? P : PER - 1) : 0;   // router stage slot inside each period\n"),
		("        if (!FUSE || st < nst) {\n"
		 "          mbar_expect_tx(full0 + 8 * slot, ((dgv & 4) ? 0 : XBYr) + WBY);\n"
		 "          bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);\n"
		 "          if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);\n",
		 "        const bool isr = ilv ? (st % PER == OFF) : (FUSE && st >= nst);\n"
		 "        const int ps = ilv ? st - (st / PER + (st % PER > OFF ? 1 : 0)) : st;\n"
		 "        if (!isr) {\n"
		 "          mbar_expect_tx(full0 + 8 * slot, ((dgv & 4) ? 0 : XBYr) + WBY);\n"
		 "          bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + ps) * wstride, WBY, full0 + 8 * slot);\n"
		 "          if (!(dgv & 4)) tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + ps) * UPS);\n"),
		("          const int kb = rq * 2048 + (st - nst) * 512;\n",
		 "          const int kb = rq * 2048 + (ilv ? st / PER : st - nst) * 512;\n"),
		("        if (FUSE && st >= nst) {   // router stages:",
		 "        if (ilv ? (st % PER == OFF) : (FUSE && st >= nst)) {   // router stages:"),
		("        const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;\n",
		 "        const int psq = ilv ? st - (st / PER + (st % PER > OFF ? 1 : 0)) : st;\n"
		 "        const int kbeg = (gs0 + psq) * KST, kend = kbeg + KST;\n"),
		("        if ((st % NESC) != ew) {", "        if ((psq % NESC) != ew) {"),
		("  for (int st = 0; st < nst; ++st) {\n    const int slot = st % NSTAGE;\n    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);\n",
		 "  float afi[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};   // ilv: FP32 router accumulators (warp = router row)\n"
		 "  for (int st = 0; st < (ilv ? nstt : nst); ++st) {\n    const int slot = st % NSTAGE;\n    mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);\n"
		 "    if constexpr (FUSE) if (ilv && st % PER == OFF) {   // an interleaved FP32 router stage\n"
		 "      const float* ws = reinterpret_cast<const float*>(gbase + slot * SST) + warp * 512;\n"
		 "      const float* xs = reinterpret_cast<const float*>(gbase + slot * SST + 16384);\n"
		 "#pragma unroll\n"
		 "      for (int i = 0; i < 4; ++i) {\n"
		 "        const int k = lane * 4 + i * 128;\n"
		 "        const float4 bw = *reinterpret_cast<const float4*>(ws + k);\n"
		 "#pragma unroll\n"
		 "        for (int t = 0; t < 8; ++t) if (t < M) {\n"
		 "          const float4 a = *reinterpret_cast<const float4*>(xs + t * 512 + k);\n"
		 "          afi[t] = fmaf(a.x, bw.x, afi[t]); afi[t] = fmaf(a.y, bw.y, afi[t]);\n"
		 "          afi[t] = fmaf(a.z, bw.z, afi[t]); afi[t] = fmaf(a.w, bw.w, afi[t]);\n"
		 "        }\n"
		 "      }\n"
		 "      __syncwarp();\n"
		 "      if (lane == 0) mbar_arrive(empty0 + 8 * slot);\n"
		 "      continue;\n"
		 "    }\n"),
		("  if constexpr (FUSE) {\n    if (ep.fpr) {\n",
		 "  if constexpr (FUSE) {\n    if (ilv) {   // interleaved FP32 router: warp butterflies of afi, then the 4-quarter reduction below\n"
		 "#pragma unroll\n"
		 "      for (int t = 0; t < 8; ++t)\n"
		 "#pragma unroll\n"
		 "        for (int d = 16; d; d >>= 1) afi[t] += __shfl_xor_sync(0xffffffffu, afi[t], d);\n"
		 "      float mine = afi[0];\n"
		 "#pragma unroll\n"
		 "      for (int t = 1; t < 8; ++t) mine = lane == t ? afi[t] : mine;\n"
		 "      if (lane < M) __stcg(part + ((size_t)rt * 4 + rq) * 32 * 8 + lane * 8 + warp, mine);\n"
		 "      if constexpr (COMP) mbar_wait(cbar, 0);\n"
		 "      named_bar(1, NC);\n"
		 "    } else if (ep.fpr) {\n"))
	for old, new in (
			("        } else {   // router piece: global router stage rq * 4 + j of tile rt", fpr_stage),
			("  if constexpr (FUSE) {\n    // router piece:", fpr_cons),
			("    named_bar(1, NC);\n    __shared__ int s_rlast;",
			 "    named_bar(1, NC);\n    }\n    __shared__ int s_rlast;")):
		assert s.count(old) == 1, old[:60]
		s = s.replace(old, new, 1)
	for old, new in ilv_edits:
		assert s.count(old) == 1, old[:70]
		s = s.replace(old, new, 1)
	s = s.replace("wsr, outr, part, rcnt, pdl));", "wsr, outr, part, rcnt, pdl, g_gle));", 1)
	s = s.replace("wsr, outr, part, rcnt, 0);", "wsr, outr, part, rcnt, 0, g_gle);", 1)
	host = (f"void sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4,\n"
			f"         int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt) {{")
	assert s.count(host) == 1
	disp = (f"if (tokr == 8 && N == 8192 && K == 1024 && M <= 8) {{ launch_sk2<1, 8, {NT}, {NWR}, {WSK}, {UPW}, {nstage}, true, false, "
			f"{NACC}, {CL}, __nv_bfloat16>(Ws, x, out, ptab, pmax, base4, M, N, K, 0, nullptr); return; }}")
	pcfg = next(c for c in bfp_SK2_CONFIGS if c[0] == "pooler")
	flines = []
	for tokr in (8,):
		_, pns = bfp__sk2_geom(pcfg, tokr)
		_, _, _, pR, pNT, pNWR, pWSK, pUPW, pNACC, pCL = pcfg
		flines.append(f"if (tokr == {tokr}) {{ launch_sk2<1, {tokr}, {pNT}, {pNWR}, {pWSK}, {pUPW}, {pns}, true, false, "
					  f"{pNACC}, 1, __nv_bfloat16, true>(Ws, x, out, ptab, pmax, base4, M, 4096, 8192, 0, nullptr, "
					  f"reinterpret_cast<const uint8_t*>(Wsr.data_ptr()), outr.data_ptr<float>(), part.data_ptr<float>(), "
					  f"rcnt.data_ptr<int>()); return; }}")
	s = s.replace("@@SK2_DISPATCH@@", disp).replace("@@SK2F_DISPATCH@@", "\n  ".join(flines))
	s += r"""
void gle_o(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4, int64_t M,
           at::Tensor s, at::Tensor a, at::Tensor b, at::Tensor a2, at::Tensor p, at::Tensor uv, at::Tensor part, at::Tensor uvf) {
  TORCH_CHECK(M >= 1 && M <= 8 && s.size(0) == M && uv.size(0) == 2 * M && uvf.size(0) == 2 * M && part.numel() >= 256 * M * 8, "gle_o: shapes");
  g_gle = GleEpi{s.data_ptr<float>(), a.data_ptr<float>(), b.data_ptr<float>(), a2.data_ptr<float>(),
                 reinterpret_cast<const __nv_bfloat16*>(p.data_ptr()), reinterpret_cast<__nv_bfloat16*>(uv.data_ptr()),
                 part.data_ptr<float>(), uvf.data_ptr<float>()};
  sk2(Ws, x, out, ptab, pmax, base4, M, 8192, 1024, 0, 8, 0, ptab);
}
void gle_pr(at::Tensor Ws, at::Tensor Wsr, at::Tensor x, at::Tensor out, at::Tensor outr, at::Tensor ptab, int64_t pmax,
            int64_t base4, at::Tensor part, at::Tensor rcnt, int64_t M, at::Tensor x32, at::Tensor w32, int64_t wpf) {
  // fused pooler (BF16 x rows) + FP32 router (FP32 x32 rows, FP32 weights w32) at M <= 8
  TORCH_CHECK(M >= 1 && M <= 8 && x.size(0) == M && x32.size(0) == M && x32.scalar_type() == at::kFloat &&
              w32.scalar_type() == at::kFloat && w32.size(0) == 256 && w32.size(1) == 8192, "gle_pr: shapes");
  g_gle = GleEpi{};
  g_gle.x32 = x32.data_ptr<float>(); g_gle.w32 = w32.data_ptr<float>(); g_gle.fpr = 1; g_gle.ilv = (int)wpf;
  sk2f(Ws, Wsr, x, out, outr, ptab, pmax, base4, part, rcnt, M, 8);
  g_gle = GleEpi{};
}
"""
	shared = bfp_CUDA_SRC.replace("@@MBAR@@", bfp_MBAR_HELPERS).replace("@@BODY@@", "")
	return shared + bfp_MAP_SRC + s


def _gle_ext():
	global _GLE_EXT
	if _GLE_EXT is None:
		source = _gle_source()
		tag = _hashlib.md5(source.encode()).hexdigest()[:12]
		source = (source.replace("sk2_kernel", "sk2_kernel_gle" + tag).replace("launch_sk2", "launch_sk2_gle" + tag)
				  .replace("void sk2(", "void sk2_gle" + tag + "(").replace("  sk2(Ws,", "  sk2_gle" + tag + "(Ws,")
				  .replace("void sk2f(", "void sk2f_gle" + tag + "(").replace("  sk2f(Ws,", "  sk2f_gle" + tag + "(Ws,"))
		cpp = ("void gle_o(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4,"
			   " int64_t M, torch::Tensor s, torch::Tensor a, torch::Tensor b, torch::Tensor a2, torch::Tensor p,"
			   " torch::Tensor uv, torch::Tensor part, torch::Tensor uvf);\n"
			   "void gle_pr(torch::Tensor Ws, torch::Tensor Wsr, torch::Tensor x, torch::Tensor out, torch::Tensor outr,"
			   " torch::Tensor ptab, int64_t pmax, int64_t base4, torch::Tensor part, torch::Tensor rcnt, int64_t M,"
			   " torch::Tensor x32, torch::Tensor w32, int64_t wpf);\nvoid sk2_set_pdl(int64_t n);\n")
		_GLE_EXT = load_inline(("gle_o_" + tag + "_S2r") + "_S2r", "#include <torch/extension.h>\n" + cpp, cuda_sources=source,
							   functions=["gle_o", "gle_pr", "sk2_set_pdl"], no_implicit_headers=True,
							   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90,code=sm_90"], verbose=False)
	return _GLE_EXT


@triton.jit
def _gle_carry(PO, S, ALPHA, BETA, ALPHA2, t, cols, r1, ROWS1: tl.constexpr):
	p = tl.load(PO + t * 8192 + cols).to(tl.float32)
	s = tl.load(S + t * 8192 + cols)
	a = tl.load(ALPHA + cols)
	b = tl.load(BETA + cols)
	bn = (p * r1).to(tl.bfloat16).to(tl.float32)
	if ROWS1:
		ns = tl.fma(b, bn, a * s)
	else:
		ns = tl.where(cols < 4096, tl.fma(a, s, b * bn), tl.fma(b, bn, a * s))
	return tl.load(ALPHA2 + cols) * ns


@triton.jit
def _gle_route(POOLED, LOGITS, PART, T, BIAS, GPRE, IDS, WTS, XOUT, LS, LIDS, RT,
			   PO, S, ALPHA, BETA, ALPHA2, S1,
			   MODE: tl.constexpr, PARTS: tl.constexpr, NCH: tl.constexpr, TT: tl.constexpr):
	t = tl.program_id(0)
	kind = tl.program_id(1)
	k8 = tl.arange(0, 8)
	cta = tl.arange(0, 256)
	q = tl.sum(tl.load(PART + (cta[:, None] * T + t) * 8 + k8[None, :]), 0)
	q0 = tl.sum(tl.where(k8 == 0, q, 0.0), 0)
	q1 = tl.sum(tl.where(k8 == 1, q, 0.0), 0)
	q2 = tl.sum(tl.where(k8 == 2, q, 0.0), 0)
	q3 = tl.sum(tl.where(k8 == 3, q, 0.0), 0)
	r1 = tl.rsqrt(q0 / 8192.0 + 1e-8)
	r2 = tl.rsqrt((q1 + 2.0 * r1 * q2 + r1 * r1 * q3) / 8192.0 + 1e-5)
	if kind > PARTS:
		cc = ((kind - PARTS - 1) * TT + t) * (8192 // (NCH * TT)) + tl.arange(0, 8192 // (NCH * TT))
		for tok in tl.static_range(TT):
			r1t = tl.rsqrt(tl.sum(tl.load(PART + (cta * TT + tok) * 8), 0) / 8192.0 + 1e-8)
			tl.store(S1 + tok * 8192 + cc, _gle_carry(PO, S, ALPHA, BETA, ALPHA2, tok, cc, r1t, TT == 1))
	elif kind < PARTS:
		c = tl.arange(0, 4096)
		oc = kind * (4096 // PARTS) + tl.arange(0, 4096 // PARTS)
		gpre = 1.0 + tl.load(GPRE + oc).to(tl.float32)
		_gdc_wait()
		_gdc_launch()
		pooled = (tl.load(POOLED + t * 4096 + c).to(tl.float32) + tl.load(POOLED + (T + t) * 4096 + c).to(tl.float32) * r1) * r2
		inv = tl.rsqrt(tl.sum(pooled * pooled, 0) / 4096.0 + 1e-5)
		if PARTS == 1:
			vals = pooled
		else:
			vals = (tl.load(POOLED + t * 4096 + oc).to(tl.float32) + tl.load(POOLED + (T + t) * 4096 + oc).to(tl.float32) * r1) * r2
		tl.store(XOUT + t * 4096 + oc, (vals * inv * gpre).to(tl.bfloat16))
	else:
		e = tl.arange(0, 256)
		bias = tl.load(BIAS + e)
		ls = tl.load(LS)
		q4 = tl.sum(tl.where(k8 == 4, q, 0.0), 0)
		q5 = tl.sum(tl.where(k8 == 5, q, 0.0), 0)
		q6 = tl.sum(tl.where(k8 == 6, q, 0.0), 0)
		tail = q4 + 2.0 * r1 * q5 + r1 * r1 * q6
		_gdc_wait()
		_gdc_launch()
		tl.store(RT + t, r1)
		tl.store(RT + T + t, tail)
		logit = (tl.load(LOGITS + t * 256 + e) + tl.load(LOGITS + (T + t) * 256 + e) * r1) * r2
		sc = tl.sigmoid(logit * 0.1767766952966369)
		sel = sc + bias
		if MODE != 2:
			bits = sel.to(tl.uint32, bitcast=True)
			ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000).to(tl.uint32)
			packed = (ordered.to(tl.uint64) << 32) | (255 - e).to(tl.uint64)
			if MODE == 0:
				picked = tl.topk(packed, 8)
			else:
				sorted_values = tl.sort(packed, descending=True)
				picked = tl.gather(sorted_values, k8, 0)
			ids = (255 - (picked & 255)).to(tl.int32)
			wv = tl.gather(sc, ids, 0)
		else:
			ids = tl.zeros([8], dtype=tl.int32)
			wv = tl.zeros([8], dtype=tl.float32)
			for k in tl.static_range(8):
				idx = tl.argmax(sel, 0)
				val = tl.sum(tl.where(e == idx, sc, 0.0), 0)
				ids = tl.where(k8 == k, idx, ids)
				wv = tl.where(k8 == k, val, wv)
				sel = tl.where(e == idx, float("-inf"), sel)
		wv = wv / (tl.sum(wv, 0) + 1e-15)
		tl.store(IDS + t * 8 + k8, ids)
		lid = (ids - ls + 256) % 256
		tl.store(LIDS + t * 8 + k8, tl.where(lid < 32, lid, -1))
		tl.store(WTS + t * 8 + k8, wv)


def _gle_frt(xb, x32, state):
	bst = state["bfp"]
	m = xb.shape[0]
	dev = xb.device
	if "fused_part" not in bst:
		bst["fused_part"] = torch.empty(32 * 4 * 32 * 8, dtype=torch.float32, device=dev)
		bst["fused_cnt"] = torch.zeros(32, dtype=torch.int32, device=dev)
	pci, pstream, ptab_, ppmax, pb4, _ = bst["sk2"]["pooler"]
	pooled = torch.empty((m, 4096), device=dev, dtype=torch.bfloat16)
	logits = torch.empty((m, 256), device=dev, dtype=torch.float32)
	_bfp_pdl(m, "pool")
	ext = _gle_ext()
	ext.sk2_set_pdl(bfp_SK2_PDL)
	ext.gle_pr(pstream, bst["sk2"]["router"][1], xb, pooled, logits, ptab_, ppmax, pb4, bst["fused_part"], bst["fused_cnt"],
			   m, x32, state["router_fp32"], int(GLE_ILV))
	return pooled, logits


_gle_prior_pool_router_fp32 = _pool_router_fp32
def _pool_router_fp32(h, hr, T, state, ppick):
	if (GLE_FRT and T <= 8 and hr is not None and ppick in ("bfp", "bfpf") and state.get("bfp") is not None
			and state.get("router_fp32") is not None and hr.is_contiguous() and h.is_contiguous()):
		return _gle_frt(h, hr, state), -1
	return _gle_prior_pool_router_fp32(h, hr, T, state, ppick)


def _gle_o_choice(state, T):
	bst = state.get("bfp")
	if bst is None or not bst.get("sm90"):
		return False
	ch = bst.get("choice", {}).get(("o", T)) or bfp__nearby_choice("o", T, bst) or bfp__static_choice("o", T, bst)
	return ch[0] == "sk2" and bfp__sk2_name("o", T) == bfp_SK2_PICK[("o", 8)]


def _gle_after_attention(data, state, o_in, gate, T):
	dev = o_in.device
	f32 = dict(device=dev, dtype=torch.float32)
	g = state['graft']
	bst = state["bfp"]
	ci, stream, tab, pmax, b4, n_rows = bst["sk2"][bfp__sk2_name("o", T)]
	P = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
	uv = torch.empty((2 * T, HIDDEN), device=dev, dtype=torch.bfloat16)
	uvf = torch.empty((2 * T, HIDDEN), **f32)
	part = torch.empty((256 * T * 8,), **f32)
	rt = torch.empty((2, T), **f32)
	nch = GLE_RC.get(T, GLE_RC.get(str(T), 0))
	s1 = torch.empty((T, HIDDEN), **f32)
	_bfp_pdl(T, "o")
	ext = _gle_ext()
	ext.sk2_set_pdl(bfp_SK2_PDL)
	ext.gle_o(stream, o_in, P, tab, pmax, b4, T, data['stream'], g['alpha1'], g['beta1'], g['alpha2'], state['g_preffn'], uv, part,
			  uvf)
	if GLE_FRT:
		pooled, logits = _gle_frt(uv, uvf, state)
	else:
		pooled = _bfp_gemm(state, "pool", uv, 2 * T, D_EXPERT, HIDDEN)
		logits = _router_fp32_gemv(uvf, state)
	if GLE_CAPTURE is not None:
		GLE_CAPTURE.update(logits=logits, pooled=pooled, part=part, P=P)
	ids = torch.empty((T, 8), device=dev, dtype=torch.int32)
	lids = torch.empty((T, 8), device=dev, dtype=torch.int32)
	wts = torch.empty((T, 8), **f32)
	xm = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
	_graft_al(pooled, logits, xm, ids, wts, lids, part, rt)
	_gle_route[(T, SL_TILE_CONFIG[_bucket(T)][1] + 1 + nch)](pooled, logits, part, T, state["bias"], state["g_preexp"], ids, wts, xm,
													data["local_start"], lids, rt, P, data['stream'], g['alpha1'], g['beta1'],
													g['alpha2'], s1, MODE=SL_ROUTE_CONFIG[_bucket(T)][1],
													PARTS=SL_TILE_CONFIG[_bucket(T)][1], NCH=nch, TT=T,
													num_warps=SL_TILE_CONFIG[_bucket(T)][0], launch_pdl=True)
	m = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
	mx = _moe(T, state)
	if MOE_HAS_PDL:
		mx.okc_set_pdl(1 if _pdl(T) else 0)
	for m0 in range(0, T, _MA_MMAX):
		m1 = min(T, m0 + _MA_MMAX)
		mx.okc_run(state["ma_w"], state["ma_scratch"], xm[m0:m1], lids[m0:m1], wts[m0:m1], m[m0:m1], 0, 32, state["nsm"])
	U, S = dense(m, state["unpool_slice"], T, state, "un")
	if S != 1 or U.dtype != torch.bfloat16:
		raise RuntimeError('gle: BF16 sliced unpooler expected')
	s2 = torch.empty((T, HIDDEN), **f32)
	out = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
	nw, bc = SL_CLUSTER_CONFIG[_bucket(T)]
	_sl_cluster_finish[(T, 8192 // bc)](U, T, s1, rt[1], g['beta2'], g['post2'], g['pre2'], s2, out, BC=bc, num_warps=nw,
										launch_pdl=True)
	return out, s2, ids


_gle_prior_after = _after_attention
def _after_attention(data, state, o_in, gate, T):
	if (GLE_T.get(T, GLE_T.get(str(T), False)) and GLE_RC.get(T, 0) > 0 and gate is None and _pdl(T) and 'graft' in state
			and state.get('compose_graft_enabled', {}).get(_bucket(T), True) and _bucket(T) in SL_TILE_CONFIG and _bucket(T) in SL_CLUSTER_CONFIG):
		mmp = state.get("mm_pick", {})
		ppick = mmp.get((_bucket(T), "pr"), False)
		opick = mmp.get((_bucket(T), "o"), False)
		moe = "agent" if state["ma_ok"] else None
		gw = state.get('g_preffn')
		if (ppick in ("bfp", "bfpf") and opick == "bfp" and moe == "agent" and state.get("bfp") is not None
				and state.get("router_fp32") is not None and state.get("router_fp32_ext") is not None
				and gw is not None and gw.dtype == torch.bfloat16 and gw.numel() == HIDDEN and gw.is_contiguous()
				and _gle_o_choice(state, T)):
			return _gle_after_attention(data, state, o_in, gate, T)
	return _gle_prior_after(data, state, o_in, gate, T)


_gle_prior_prepare = prepare
def prepare(weights):
	_gle_ext()
	return _gle_prior_prepare(weights)


GLE_B1X = True
_GLE_W_CUR = None


def _gle_b1x_source():
	s = _SL_GLUE_CUDA
	for old, new in (
			("float s[N],alpha[N],beta[N],pre[N],post[N],b[N],ns[N],a2[N],carry[N],masked[N];\n  __shared__ float partials[3][NW];",
			 "float s[N],alpha[N],beta[N],pre[N],post[N],b[N],ns[N],a2[N],carry[N],masked[N],nsx[N];\n  __shared__ float partials[4][NW];"),
			("    if constexpr(POST) glb<V>(a.post+col,post+r*V);\n",
			 "    if constexpr(POST || ROUTER) glb<V>(a.post+col,post+r*V);   // ROUTER: post = w (pre_ffn_norm)\n"),
			("        float bn=gb(gm(b[k],r1));\n",
			 "        float bn=gb(gm(b[k],r1));\n"
			 "        if constexpr(ROUTER) {   // the router's FP32 copy: no BF16 rounding of r1 * P\n"
			 "          float bx=gm(b[k],r1);\n"
			 "          nsx[k]=(SLICED || (PRELOADED_BASE && col<4096)) ? gf(alpha[k],s[k],gm(beta[k],bx)) : gf(beta[k],bx,gm(alpha[k],s[k]));\n"
			 "        }\n"),
			("  float r2=gr(cluster_squares_pair<NW>(ns,masked,partials[1],partials[2],cluster,rank,tail),1.e-5f);\n",
			 "  float r2, r2x=0.f;\n"
			 "  if constexpr(ROUTER) {   // the router copy's sum of squares rides the same cluster exchange\n"
			 "    float zs;\n"
			 "    r2=gr(cluster_squares_triple<NW>(ns,masked,nsx,partials[1],partials[2],partials[3],cluster,rank,tail,zs),1.e-5f);\n"
			 "    r2x=gr(zs,1.e-5f);\n"
			 "  } else {\n"
			 "    r2=gr(cluster_squares_pair<NW>(ns,masked,partials[1],partials[2],cluster,rank,tail),1.e-5f);\n"
			 "  }\n"),
			("template<int V,int NW,bool POST,bool SLICED,bool ROUTER,bool PRELOADED_BASE>\n",
			 "template<int NW,int N>\n"
			 "__device__ __forceinline__ float cluster_squares_triple(const float (&x)[N], const float (&y)[N], const float (&z)[N],\n"
			 "    float* sm, float* smy, float* smz, cg::cluster_group cluster, int rank, float& tail, float& zsum) {\n"
			 "  constexpr int warps_per_cta=NW/8;\n"
			 "  int tid=threadIdx.x, lane=tid&31, warp=tid>>5;\n"
			 "  float sx=butterfly(local_squares(x),16);\n"
			 "  float sy=butterfly(local_squares(y),16);\n"
			 "  float sz=butterfly(local_squares(z),16);\n"
			 "  if(lane==0 && warp<warps_per_cta) {\n"
			 "    #pragma unroll\n"
			 "    for(int dst=0;dst<8;dst++) {\n"
			 "      volatile float* px=cluster.map_shared_rank(sm,dst);\n"
			 "      volatile float* py=cluster.map_shared_rank(smy,dst);\n"
			 "      volatile float* pz=cluster.map_shared_rank(smz,dst);\n"
			 "      px[rank*warps_per_cta+warp]=sx;\n"
			 "      py[rank*warps_per_cta+warp]=sy;\n"
			 "      pz[rank*warps_per_cta+warp]=sz;\n"
			 "    }\n"
			 "  }\n"
			 "  cluster.sync();\n"
			 "  tail=butterfly(smy[lane&(NW-1)],NW/2);\n"
			 "  zsum=butterfly(smz[lane&(NW-1)],NW/2);\n"
			 "  return butterfly(sm[lane&(NW-1)],NW/2);\n"
			 "}\n\n"
			 "template<int V,int NW,bool POST,bool SLICED,bool ROUTER,bool PRELOADED_BASE>\n"),
			("      if constexpr(ROUTER) gsf<V>(a.router+row*8192+col,h);\n",
			 "      if constexpr(ROUTER) {\n"
			 "        float hx[V];\n"
			 "        #pragma unroll\n"
			 "        for(int j=0;j<V;j++) hx[j]=gm(gm(nsx[r*V+j],r2x),ga(1.f,post[r*V+j]));\n"
			 "        gsf<V>(a.router+row*8192+col,hx);\n"
			 "      }\n"),
			("void b1(TV branch,TV stream,TV pre,TV alpha,TV beta,TV out,TV next,TV alpha2,TV tail,TV router,bool write_router) {\n"
			 "  GlueArgs a{(const BF*)branch.data_ptr(),(const BF*)pre.data_ptr(),(const BF*)pre.data_ptr(),",
			 "void b1(TV branch,TV stream,TV pre,TV alpha,TV beta,TV out,TV next,TV alpha2,TV tail,TV router,bool write_router,TV w) {\n"
			 "  GlueArgs a{(const BF*)branch.data_ptr(),(const BF*)w.data_ptr(),(const BF*)pre.data_ptr(),")):
		assert s.count(old) == 1, old[:70]
		s = s.replace(old, new, 1)
	return s


@_lru_cache(None)
def _gle_b1x_module():
	from tvm_ffi.cpp import load_inline as _tvm_load_inline
	src = _gle_b1x_source()
	return _tvm_load_inline(name=('gle_b1x_' + _hashlib.md5(src.encode()).hexdigest()[:12] + '_S2r') + "_S2r", cuda_sources=src,
							functions=['b1'], extra_cuda_cflags=['-O3', '-std=c++17', '--use_fast_math'])


class _GleB1x:
	def __init__(self, base):
		self.base = base

	def b1(self, branch, stream, pre, alpha, beta, out, nxt, alpha2, tail, router, write_router):
		if write_router and GLE_B1X and _GLE_W_CUR is not None:
			return _gle_b1x_module().b1(branch, stream, pre, alpha, beta, out, nxt, alpha2, tail, router, True, _GLE_W_CUR)
		return self.base.b1(branch, stream, pre, alpha, beta, out, nxt, alpha2, tail, router, write_router)


_gle_b1x_prior_module = _sl_cluster_module
def _sl_cluster_module():
	return _GleB1x(_gle_b1x_prior_module())


_gle_b1x_prior_after = _after_attention
def _after_attention(data, state, o_in, gate, T):
	global _GLE_W_CUR
	gw = state.get('g_preffn')
	_GLE_W_CUR = gw if (gw is not None and gw.dtype == torch.bfloat16 and gw.numel() == HIDDEN and gw.is_contiguous()) else None
	return _gle_b1x_prior_after(data, state, o_in, gate, T)


_gle_b1x_prior_prepare = prepare
def prepare(weights):
	_gle_b1x_module()
	return _gle_b1x_prior_prepare(weights)


_pin_parent_prepare = prepare
def prepare(weights):
	st = _pin_parent_prepare(weights)
	cge = st.setdefault('compose_graft_enabled', {})
	for T in (1, 8):
		cge[T] = True
	return st


def _make_chen():
	# Based on github.com/chenwainuo/okc muse_bf16_proj/submission.py @ 3d418e1 (Apache-2.0). Copied for the OKC starting point.
	from typing import TypedDict
	import math
	import statistics
	import time
	import torch
	_T0 = time.time()
	from torch.utils.cpp_extension import load_inline
	GXP = []
	GX11 = False
	for _ms, _xs in (((1, 8), 0), ((16, 32), 2)):
		for _wr in (9, 8):
			for _ab, _v in (("a", 1), ("b", 5)):
				if _ab == "a":
					continue
				_ms2 = tuple(m_ for m_ in _ms if not (_wr == 8 and m_ == 32))
				if _ms2:
					GXP.append(("gx-q%d%s" % (16 * _wr, _ab), "qkv_gate", _ms2, (1, _wr, 1, 16, 8, 1, _xs), _v))
	for _ab, _v in (("a", 1), ("b", 5)):
		if _ab == "b":
			GXP.append(("gx-q144%s-s" % _ab, "qkv_gate", (32,), (1, 9, 1, 16, 8, 1, 1), _v))
		GXP.append(("gx-p128%s" % _ab, "pooler", (16,), (1, 8, 2, 16, 4, 1, 2), _v))
		GXP.append(("gx-p128%s-s" % _ab, "pooler", (32,), (1, 8, 2, 16, 4, 1, 1), _v))
		GXP.append(("gx-u128%s" % _ab, "unpooler", (16,), (1, 8, 2, 16, 2, 1, 2), _v))
		GXP.append(("gx-u128%s-s" % _ab, "unpooler", (32,), (1, 8, 2, 16, 2, 1, 1), _v))
	GXP.append(("gx-o64-s", "o", (16, 32), (1, 4, 4, 4, 1, 1, 1), 1))
	GXP.append(("gx-r12g8", "router", (1, 8, 16, 32), (3, 1, 8, 2, 8, 1, 0), 5))
	if not GX11:
		GXP = []
	def _bv(v, ns, cu=1, fence=False):
		return v | 8 | ({2: 0, 4: 1, 8: 2, 16: 3}[ns] << 4) | ({1: 0, 2: 1, 4: 2}[cu] << 6) | (0 if fence else 256)
	GB = True
	for _nm, _ly, _ms, _g, _v, _vars in (
			("q", "qkv_gate", (1, 8), (1, 1, 8, 16, 1, 1, 0), 1, ((4, 1), (8, 1))),
			("q144b", "qkv_gate", (1, 8), (1, 9, 1, 16, 8, 1, 0), 5, ((8, 1),)),
			("q", "qkv_gate", (16,), (1, 1, 4, 8, 4, 1, 2, 1), 1, ((4, 1), (8, 1))),
			("q144b", "qkv_gate", (16, 32), (1, 9, 1, 16, 8, 1, 2), 5, ((8, 1),)),
			("q", "qkv_gate", (32,), (1, 1, 4, 16, 2, 1, 2, 1), 1, ((4, 1), (8, 1))),
			("o", "o", (1, 8), (1, 1, 8, 2, 1, 1, 0), 0, ((4, 1),)),
			("o", "o", (16,), (1, 1, 8, 2, 1, 1, 0), 1, ((4, 1),)),
			("o64-s", "o", (16, 32), (1, 4, 4, 4, 1, 1, 1), 1, ((4, 1),)),
			("p", "pooler", (1, 8), (1, 2, 16, 8, 1, 1, 0), 3, ((4, 1),)),
			("p16w", "pooler", (1, 8, 16), (1, 2, 8, 16, 1, 1, 0), 1, ((4, 1), (8, 1), (4, 2))),
			("p", "pooler", (32,), (1, 1, 8, 16, 1, 1, 2), 1, ((4, 1), (8, 1))),
			("p128b", "pooler", (16, 32), (1, 8, 2, 16, 4, 1, 2), 5, ((4, 1),)),
			("u", "unpooler", (1, 8), (1, 1, 16, 4, 1, 1, 0), 1, ((4, 1),)),
			("u", "unpooler", (16,), (1, 1, 4, 16, 1, 1, 2), 1, ((4, 1), (8, 1))),
			("u", "unpooler", (32,), (1, 1, 4, 16, 1, 1, 2), 0, ((4, 1), (8, 1))),
			("u128b", "unpooler", (16, 32), (1, 8, 2, 16, 2, 1, 2), 5, ((4, 1),)),
			("r", "router", (1, 8, 16), (2, 1, 8, 2, 8, 1, 0), 0, ((4, 1),)),
			("r", "router", (32,), (2, 1, 4, 2, 16, 1, 0), 0, ((4, 1),)),
			("r12g8", "router", (1, 8, 16, 32), (3, 1, 8, 2, 8, 1, 0), 5, ((4, 1),))):
		for _ns, _cu in _vars if GB else ():
			if True:
				continue
			GXP.append(("gb-%s-n%d%s" % (_nm, _ns, "c%d" % _cu if _cu > 1 else ""), _ly, _ms, _g, _bv(_v, _ns, _cu)))
	GE = False
	_ER, _EK2, _EK4 = 1 << 20, 1 << 22, 2 << 22
	_GEG = {("qkv_gate", 1): (4, 1, 8, 16, 1, 1, 0), ("qkv_gate", 8): (4, 1, 8, 16, 1, 1, 0), ("qkv_gate", 16): (4, 1, 8, 16, 1, 1, 0),
			("pooler", 1): (4, 2, 8, 16, 1, 1, 0), ("pooler", 8): (4, 2, 8, 16, 1, 1, 0), ("pooler", 16): (4, 2, 8, 16, 1, 1, 0),
			("unpooler", 1): (4, 1, 4, 16, 1, 1, 0), ("unpooler", 8): (4, 1, 4, 16, 1, 1, 0), ("unpooler", 16): (4, 1, 4, 16, 1, 1, 2)}
	_GEV = (("", 0), ("r", _ER), ("r-k2", _ER | _EK2), ("r-k4", _ER | _EK4))
	_GEN = {"qkv_gate": "q", "pooler": "p512", "unpooler": "u"}
	GEP = [("ge-%s%s" % (_GEN[ly] if not (ly == "unpooler" and m <= 8) else "u16", sfx), ly, (m,), g, 1 | b | (2 << 12 if ly == "qkv_gate" else 0))
		   for (ly, m), g in _GEG.items() for sfx, b in _GEV if not (ly != "unpooler" and m == 16 and b & (3 << 22))] if GE else []
	_EL = 1 << 24
	GEPL = [("ge-l%s" % nm, ly, (m,), g, 1 | 2 | ((1024 // nt) << 12) | _EL)
			for nm, ly, g, nt in (("p1k", "pooler", (4, 2, 16, 8, 1, 1, 0, 1), 1024), ("p16", "pooler", (4, 1, 16, 8, 1, 1, 0, 1), 512),
								  ("q16", "qkv_gate", (4, 1, 16, 8, 1, 1, 0, 1), 512), ("q8", "qkv_gate", (4, 1, 8, 16, 1, 1, 0, 1), 256),
								  ("u8", "unpooler", (4, 1, 8, 8, 1, 1, 0, 1), 256))
			for m in (1, 8)] if GE else []
	GEP += GEPL
	GXP += GEP
	_ZF, _PZ, _XZ = 1 << 27, 1 << 28, 1 << 29
	GRD = []
	for _nm, _g, _ms, _vs in (("rk-s8", (2, 1, 8, 2, 8, 1, 0, 2), (8, 16, 32), "z"),
							  ("rk-s16w8", (2, 1, 8, 1, 16, 1, 0, 1), (8, 16, 32), "z"),
							  ("rk-s16w8", (2, 1, 8, 1, 16, 1, 0, 1), (8, 16), "x"),
							  ("rk-s32", (2, 1, 4, 1, 32, 1, 0, 1), (8, 16), "x"),
							  ("rk-s16w16", (2, 1, 16, 1, 8, 1, 0, 1), (8,), "z")):
		for _c in _vs:
			GRD.append((_nm + _c, "router", _ms, _g, {"z": _ZF, "x": _XZ, "p": _PZ}[_c]))
	for _nm, _ly, _g, _vs in (("uk-s4", "unpooler", (1, 1, 8, 2, 4, 1, 0, 2), "zx"),
							  ("uk-s4w4", "unpooler", (1, 1, 4, 4, 4, 1, 0, 4), "x")):
		for _c in _vs:
			GRD.append((_nm + _c, _ly, (1, 8), _g, 1 | {"z": _ZF, "x": _XZ}[_c]))
	GXP += GRD
	GXP += [("q144k16", "qkv_gate", (1, 8), (1, 1, 16, 8, 1, 1, 2), 1 | 2 << 12)]
	for _nm, _ly, _m, _g, _v in (("p", "pooler", 16, (1, 2, 8, 16, 1, 1, 0), 1), ("p", "pooler", 32, (1, 1, 8, 16, 1, 1, 2), 1),
								 ("u", "unpooler", 16, (1, 1, 4, 16, 1, 1, 2), 1), ("u", "unpooler", 32, (1, 1, 4, 16, 1, 1, 2), 0),
								 ("q", "qkv_gate", 16, (1, 1, 4, 8, 4, 1, 2, 1), 1), ("q", "qkv_gate", 32, (1, 1, 4, 16, 2, 1, 2, 1), 1)):
		for _sfx, _b in ():
			GXP.append(("gc-%s%s" % (_nm, _sfx), _ly, (_m,), _g, _v | _b))
	_OS = ((0, 4, 8, 12, 16, 20, 24, 28), (0, 8, 16, 24, 4, 12, 20, 28))
	_SS = ((3, 11, 19, 27, 7, 15, 23, 31), (7, 15, 23, 31, 11, 19, 27, 3))
	def _c12(fr, dv=1):
		T, KC = fr.shape[:2]
		dev = fr.device
		b = fr.reshape(T, KC, 4, 32, 8).view(torch.int16).int() & 0xffff
		h7, sg = (b >> 8) & 127, b >> 15
		win = torch.bincount(h7.flatten(), minlength=128).unfold(0, 8, 1).sum(1)
		B = int(win.argmax())
		d = h7 - B
		inw = (d >= 0) & (d < 8)
		d = torch.where(inw, d, 0).long()
		C = ((d << torch.tensor(_OS[dv], device=dev)) | (sg.long() << torch.tensor(_SS[dv], device=dev))).sum(-1)
		C = torch.where(C >= 2 ** 31, C - 2 ** 32, C).int()
		lo = (b & 255).to(torch.uint8)
		p0 = lo[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
		p1 = lo[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
		p2 = C.permute(0, 1, 3, 2).contiguous().view(torch.uint8).view(T, KC, 32, 16)
		data = torch.stack((p0, p1, p2), 2).contiguous()
		ei = (~inw).nonzero()
		esc = torch.cat((ei, (h7[tuple(ei.t())] ^ B)[:, None].long()), 1)
		tab = B * 0x01010101 if dv else sum((B + i) << (8 * i) for i in range(8))
		if not torch.equal(_unc12(data, tab, esc, dv), b):
			return None
		return data, tab - 2 ** 64 if tab >= 2 ** 63 else tab, esc
	def _unc12(data, tab, esc, dv):
		T, KC = data.shape[:2]
		dev = data.device
		w = data.view(torch.int32).view(T, KC, 3, 32, 4).long() & 0xffffffff
		L = torch.stack((w[:, :, 0, :, 0], w[:, :, 0, :, 1], w[:, :, 0, :, 2], w[:, :, 0, :, 3], w[:, :, 1, :, 0], w[:, :, 1, :, 1], w[:, :, 1, :, 2], w[:, :, 1, :, 3]), 2).view(T, KC, 4, 2, 32)
		C = w[:, :, 2].permute(0, 1, 3, 2)
		off = (C[..., None] >> torch.tensor(_OS[dv], device=dev)) & 7
		sgn = (C[..., None] >> torch.tensor(_SS[dv], device=dev)) & 1
		tb = torch.tensor([(tab >> (8 * i)) & 255 for i in range(8)], device=dev)
		hi = ((tab & 255) + off if dv else tb[off]) | (sgn << 7)
		lob = (L.permute(0, 1, 2, 4, 3)[..., None] >> (8 * torch.arange(4, device=dev))) & 255
		val = (hi << 8) | lob.reshape(T, KC, 4, 32, 8)
		if len(esc):
			t, c, j, l, vv, x = esc.t()
			val[t, c, j, l, vv] ^= x << 8
		return val.int()
	PREPARE_BUDGET_S = 280.0
	MARGIN_RQ128 = 0.98
	RQPICK128 = {("pooler", 128): "d2s5hzwP", ("qkv_gate", 128): "d2s5hzwP", ("unpooler", 128): "d2s5hzwP"}
	_EYE = {}
	FLUSH_MB = 128
	FLUSH_BLOCKS, FLUSH_THREADS = 1056, 256
	HBM_RATE_TBPS = 3.35
	PROBE_BYTES = 6_300_032
	DISCRIM_BYTES = 16 << 20
	PAIRS = 8
	FLUSH_CUDA = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

// READ flush: every 16-byte line is loaded (default .ca policy, so it allocates in L2 and evicts whatever was there).
// The XOR accumulator is kept live by a comparison that is never true in practice, so no store is needed.
__global__ void flush_read_kernel(const uint4* __restrict__ p, long n4, float* sink) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const long stride = (long)gridDim.x * blockDim.x;
  unsigned a = 0u, b = 0u, c = 0u, d = 0u;
  for (; i < n4; i += stride) {
    uint4 v = p[i];
    a ^= v.x; b ^= v.y; c ^= v.z; d ^= v.w;
  }
  if ((a & b & c & d) == 0xFFFFFFFFu) sink[0] = 1.0f;
}

// probe: same access pattern, result written so the loads are live.
__global__ void probe_read_kernel(const uint4* __restrict__ p, long n4, float* out) {
  long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  const long stride = (long)gridDim.x * blockDim.x;
  unsigned a = 0u, b = 0u, c = 0u, d = 0u;
  for (; i < n4; i += stride) {
    uint4 v = p[i];
    a ^= v.x; b ^= v.y; c ^= v.z; d ^= v.w;
  }
  if ((a & b & c & d) == 0xFFFFFFFFu) out[0] = 1.0f;
}

// empty kernel for the graph fixed-cost measurement (132 CTAs, like the judge's probe graph).
__global__ void nop_kernel(float* p) {
  if (threadIdx.x == 1024) p[0] = 1.0f;
}

void flush_read(torch::Tensor buf, torch::Tensor sink, int64_t blocks, int64_t threads) {
  long n4 = (long)(buf.numel() * buf.element_size() / 16);
  flush_read_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)buf.data_ptr(), n4, sink.data_ptr<float>());
}
void probe_read(torch::Tensor buf, torch::Tensor out, int64_t blocks, int64_t threads) {
  long n4 = (long)(buf.numel() * buf.element_size() / 16);
  probe_read_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)buf.data_ptr(), n4, out.data_ptr<float>());
}
void nop(torch::Tensor out, int64_t blocks, int64_t threads) {
  nop_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(out.data_ptr<float>());
}
"""
	FLUSH_CPP = r"""
#include <torch/extension.h>
void flush_read(torch::Tensor buf, torch::Tensor sink, int64_t blocks, int64_t threads);
void probe_read(torch::Tensor buf, torch::Tensor out, int64_t blocks, int64_t threads);
void nop(torch::Tensor out, int64_t blocks, int64_t threads);
"""
	_flext = [None]
	def _flushext():
		if _flext[0] is None:
			t0 = time.time()
			_flext[0] = load_inline(name=("pw57_flush_S2r") + "_S2r", cpp_sources=FLUSH_CPP, cuda_sources=FLUSH_CUDA,
									functions=["flush_read", "probe_read", "nop"],
									extra_cuda_cflags=["-O3", "--use_fast_math"], verbose=False)
			print("BUILD pw57_flush %.1fs" % (time.time() - t0), flush=True)
		return _flext[0]
	class _Flusher:

		def __init__(self, mb=FLUSH_MB):
			self.ext = _flushext()
			self.buf = torch.empty(mb << 20, dtype=torch.uint8, device="cuda")
			self.sink = torch.zeros((), dtype=torch.float32, device="cuda")

		def __call__(self):
			self.ext.flush_read(self.buf, self.sink, FLUSH_BLOCKS, FLUSH_THREADS)
	_FL = [None]
	_OV = [0.0]
	_LAST = [None]
	def _flush():
		if _FL[0] is None:
			_FL[0] = _Flusher()
		return _FL[0]
	def _ev_median(fn, reps=20, fl=True):
		ts = []
		for _ in range(reps):
			if fl:
				_flush()()
			a, b = torch.cuda.Event(True), torch.cuda.Event(True)
			a.record(); fn(); b.record(); torch.cuda.synchronize()
			ts.append(a.elapsed_time(b) * 1e3)
		ts.sort()
		return ts[len(ts) // 2]
	def _flush_validate():
		ext = _flushext()
		_flush()
		out = torch.zeros((), dtype=torch.float32, device="cuda")
		print("FLUSH_VALIDATE probes %.2f MB and %.2f MB; cold must be <= %.2f TB/s (pick on the larger probe)"
			  % (PROBE_BYTES / 1e6, DISCRIM_BYTES / 1e6, HBM_RATE_TBPS), flush=True)
		ok_all = True
		for nb in (PROBE_BYTES, DISCRIM_BYTES):
			buf = torch.empty(nb, dtype=torch.uint8, device="cuda")
			buf.view(torch.float32).normal_()
			fn = lambda: ext.probe_read(buf, out, 528, 256)
			t = _ev_median(fn, fl=False)
			print("FLUSH_VALIDATE %-16s %6.2f MB %7.2f us %6.2f TB/s" % ("warm(no flush)", nb / 1e6, t,
																		 nb / 1e9 / (t * 1e-6) / 1e3), flush=True)
			t = _ev_median(fn)
			tb = nb / 1e9 / (t * 1e-6) / 1e3
			ok = tb <= HBM_RATE_TBPS
			if nb == DISCRIM_BYTES:
				ok_all = ok
			print("FLUSH_VALIDATE %-16s %6.2f MB %7.2f us %6.2f TB/s  %s"
				  % ("read/%dMB" % FLUSH_MB, nb / 1e6, t, tb, "COLD ok" if ok else "WARM reject"), flush=True)
		print("FLUSH_PICK read/%d %s" % (FLUSH_MB, "ok" if ok_all else "WARNING no cold flush"), flush=True)
		return ok_all
	def _capture(fn):
		s = torch.cuda.Stream()
		s.wait_stream(torch.cuda.current_stream())
		with torch.cuda.stream(s):
			fn(); fn()
		torch.cuda.current_stream().wait_stream(s)
		torch.cuda.synchronize()
		g = torch.cuda.CUDAGraph()
		with torch.cuda.stream(s):
			g.capture_begin()
			fn()
			g.capture_end()
		torch.cuda.current_stream().wait_stream(s)
		torch.cuda.synchronize()
		return g
	def _replay(graphs, pairs):
		names = list(graphs)
		ev = {n: [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in range(pairs)] for n in names}
		for p in range(pairs):
			for n in (names if p % 2 == 0 else names[::-1]):
				_flush()()
				a, b = ev[n][p]
				a.record(); graphs[n].replay(); b.record()
		torch.cuda.synchronize()
		return {n: [a.elapsed_time(b) * 1e3 for a, b in ev[n]] for n in names}
	def _fixed_cost(pairs=PAIRS):
		ext = _flushext()
		out = torch.zeros((), dtype=torch.float32, device="cuda")
		one = _capture(lambda: ext.nop(out, 132, 128))
		two = _capture(lambda: (ext.nop(out, 132, 128), ext.nop(out, 132, 128)))
		t = _replay({"one": one, "two": two}, pairs)
		o, w = statistics.median(t["one"]), statistics.median(t["two"])
		_OV[0] = 2 * o - w
		print("FIXED_COST one_node %.2f us two_node %.2f us overhead %.2f us" % (o, w, _OV[0]), flush=True)
		return _OV[0]
	def _paired(fn, base, pairs=PAIRS):
		ga, gb = _capture(fn), _capture(base)
		t = _replay({"a": ga, "b": gb}, pairs)
		ta, tb = t["a"], t["b"]
		ov = _OV[0]
		lim = 0.5 * min(statistics.median(ta), statistics.median(tb))
		if ov > lim:
			print("PAIR ov %.2f clamped to %.2f (times %.2f/%.2f)" % (ov, lim, statistics.median(ta),
																	 statistics.median(tb)), flush=True)
			ov = max(0.0, lim)
		r = [(b - ov) / max(a - ov, 1e-3) for a, b in zip(ta, tb)]
		pr = [math.sqrt(r[i] * r[i + 1]) for i in range(0, len(r) - 1, 2)]
		return statistics.median(pr), statistics.median(tb), statistics.median(ta), ov
	def _time_us(fn, x, out, flush, sink, it=15, base=None):
		if base is None:
			g = _capture(lambda: fn(x, out))
			ts = _replay({"a": g}, it)["a"]
			ts.sort()
			return ts[len(ts) // 2]
		ratio, bmed, cmed, ov = _paired(lambda: fn(x, out), lambda: base(x, out), max(2, it // 2))
		_LAST[0] = (ratio, bmed, cmed, ov)
		return bmed / ratio
	RWIN128 = 1.01
	def _refsel(prov_name, prov_med, base_name, base_med, window):
		if prov_name is not None and prov_med is not None and prov_med <= base_med * window:
			return prov_name, prov_med, True
		return base_name, base_med, False
	def _pickrule(ref, cands, margin):
		best = None
		for nm, plan, r in cands:
			if best is None or r > best[2]:
				best = (nm, plan, r)
		if best is not None and best[2] > 1.0 / margin:
			return best[0], best[1], ref[2] / best[2]
		return ref
	RWV = {100: (256, 4, 4, 128, 128, 1), 101: (256, 8, 8, 128, 128, 1), 102: (128, 4, 4, 128, 128, 2), 103: (512, 8, 6, 128, 128, 1),
		   110: (256, 4, 4, 256, 256, 1), 111: (256, 8, 8, 256, 256, 1), 112: (128, 4, 4, 256, 256, 2), 113: (256, 8, 8, 256, 128, 1),
		   114: (512, 8, 4, 256, 256, 1)}
	RWV = {k: v + (0, 1) for k, v in RWV.items()}
	RWV.update({104: (256, 4, 3, 128, 128, 2, 0, 1), 105: (256, 4, 2, 128, 128, 2, 0, 1), 106: (256, 4, 2, 128, 128, 2, 4, 1),
				120: RWV[100][:6] + (4, 1), 121: RWV[100][:6] + (0, 2), 123: RWV[100][:6] + (4, 2), 126: RWV[101][:6] + (4, 1),
				127: RWV[102][:6] + (4, 1), 107: (256, 4, 3, 128, 128, 2, 4, 1), 140: (256, 4, 3, 128, 128, 2, 4, 2),
				141: (256, 4, 3, 128, 128, 2, 0, 2), 142: RWV[101][:6] + (4, 2),
				150: RWV[101][:6] + (12, 1), 151: (256, 4, 3, 128, 128, 2, 12, 1), 152: (256, 4, 4, 128, 128, 1, 12, 1),
				130: RWV[113][:6] + (4, 1), 131: RWV[113][:6] + (0, 2), 136: RWV[112][:6] + (4, 1)})
	RWV.update({108: (512, 8, 3, 128, 128, 2, 0, 1)})
	RWST = (101, 104, 107, 103, 108, 113, 130)
	RWV.update({v + 20000: RWV[v][:6] + (RWV[v][6] | 16, RWV[v][7]) for v in RWST})
	RTV = {200: (512, 6, 128, 128, 1, 4), 201: (256, 3, 128, 128, 2, 4), 202: (256, 4, 256, 128, 1, 4), 203: (512, 4, 256, 128, 1, 4),
		   204: (1024, 6, 128, 128, 1, 4), 206: (512, 6, 128, 128, 1, 0), 210: (256, 4, 128, 128, 1, 4), 211: (256, 3, 128, 128, 2, 4),
		   230: (512, 6, 128, 128, 1, 32), 231: (256, 3, 128, 128, 2, 32), 232: (256, 4, 128, 128, 1, 32),
		   240: (512, 6, 128, 128, 1, 68), 241: (256, 3, 128, 128, 2, 68), 242: (256, 4, 128, 128, 1, 68),
		   250: (128, 3, 128, 128, 2, 4), 251: (256, 3, 128, 128, 2, 132), 252: (512, 3, 128, 128, 2, 4),
		   253: (256, 3, 128, 128, 2, 196), 254: (128, 3, 128, 128, 2, 132), 255: (512, 3, 128, 128, 2, 132),
		   256: (256, 3, 128, 128, 1, 548), 257: (512, 3, 128, 128, 1, 548), 258: (512, 3, 128, 128, 1, 32),
		   261: (256, 3, 128, 128, 2, 36), 262: (256, 3, 128, 128, 2, 548),
		   263: (256, 4, 128, 128, 2, 36), 264: (512, 3, 128, 128, 2, 36),
		   265: (256, 3, 128, 128, 2, 1028), 266: (256, 3, 128, 128, 2, 1156), 267: (256, 3, 128, 128, 2, 1220),
		   268: (256, 4, 128, 128, 1, 132), 269: (256, 4, 128, 128, 1, 1156),
		   270: (256, 3, 128, 128, 2, 2180), 271: (256, 3, 128, 128, 2, 6276), 272: (256, 3, 128, 128, 2, 2052),
		   273: (256, 3, 128, 128, 2, 6148), 274: (512, 3, 128, 128, 2, 6276),
		   275: (256, 3, 128, 128, 2, 3076), 276: (256, 3, 128, 128, 2, 2116), 277: (256, 4, 128, 128, 1, 2052),
		   278: (256, 3, 64, 64, 1, 4),
		   282: (512, 6, 128, 128, 1, 2052), 283: (512, 6, 128, 128, 1, 3076), 284: (512, 6, 128, 128, 1, 6148),
		   285: (256, 2, 128, 128, 2, 132), 286: (256, 2, 128, 128, 2, 4),
		   288: (256, 3, 128, 128, 2, 3204), 289: (256, 3, 128, 128, 2, 3140), 290: (256, 4, 128, 128, 1, 1156)}
	RTV.update({v + 20000: c[:5] + (c[5] | 16,) for v, c in list(RTV.items())})
	RWLAD = True
	if RWLAD:
		RWV.update({k + 1000 * md: RWV[k][:6] + (md, 1) for k in (101, 104) for md in (1, 2, 3)})
	RQV = [
		("f12", 128, 8, 1, 5, 0, 0, 0),
		("f12x", 128, 8, 1, 6, 0, 0, 0),
		("s0", 128, 8, 1, 1, 0, 0, 0),
		("s1", 128, 8, 1, 2, 0, 0, 0),
		("s2", 128, 8, 1, 3, 0, 0, 0),
		("s3", 128, 8, 1, 4, 0, 0, 0),
		("s3g2", 128, 8, 2, 4, 0, 0, 0),
		("s3m1", 128, 8, 1, 4, 1, 0, 0),
		("s3m2", 128, 8, 1, 4, 2, 0, 0),
		("s3m2s7", 128, 7, 1, 4, 2, 0, 0),
		("s3s6", 128, 6, 1, 4, 0, 0, 0),
		("s3s5", 128, 5, 1, 4, 0, 0, 0),
		("s3s4", 128, 4, 1, 4, 0, 0, 0),
		("s3s6h", 128, 6, 1, 4, 0, 0, 1),
		("s3s5h", 128, 5, 1, 4, 0, 0, 1),
		("s3s6g2", 128, 6, 2, 4, 0, 0, 0),
		("s1s6", 128, 6, 1, 2, 0, 0, 0),
		("s1s5", 128, 5, 1, 2, 0, 0, 0),
		("s4s6z", 128, 6, 1, 0, 0, 0, 2),
		("s4s5z", 128, 5, 1, 0, 0, 0, 2),
		("s4s6hz", 128, 6, 1, 0, 0, 0, 3),
		("s4s5hz", 128, 5, 1, 0, 0, 0, 3),
		("s4s5hzi", 128, 5, 1, 0, 0, 1, 3),
		("s4s5zi", 128, 5, 1, 0, 0, 1, 2),
		("s4s5zni", 128, 5, 1, 0, 0, 1, 2097154),
		("s4s5zwi", 128, 5, 1, 0, 0, 1, 9437186),
		("s4hz", 128, 8, 1, 0, 0, 0, 3),
		("n256s5hz", 256, 5, 1, 0, 0, 0, 3),
		("n256s4hz", 256, 4, 1, 0, 0, 0, 3),
		("n256s5z", 256, 5, 1, 0, 0, 0, 2),
		("n256s5m1hzmEH", 256, 5, 1, 0, 1, 0, 65603),
		("n256s5m1hzm", 256, 5, 1, 0, 1, 0, 67),
		("s3s7", 128, 7, 1, 4, 0, 0, 0),
		("s3h", 128, 8, 1, 4, 0, 0, 1),
		("s3m2h", 128, 8, 1, 4, 2, 0, 1),
		("s4m2z", 128, 8, 1, 0, 2, 0, 3),
		("r8m2", 128, 8, 1, 8, 2, 0, 0),
		("s3m2i", 128, 8, 1, 4, 2, 1, 0),
		("s3g2m1", 128, 8, 2, 4, 1, 0, 0),
		("s4", 128, 8, 1, 0, 0, 0, 1),
		("s4m1", 128, 8, 1, 0, 1, 0, 1),
		("s4z", 128, 8, 1, 0, 0, 0, 3),
		("s4m1z", 128, 8, 1, 0, 1, 0, 3),
		("s4g2m1z", 128, 8, 2, 0, 1, 0, 3),
		("ep", 128, 8, 1, 7, 0, 0, 0),
		("epst", 128, 8, 1, 7, 0, 0, 4),
		("ep0", 128, 8, 1, 7, 0, 0, 8),
		("s4st", 128, 8, 1, 0, 0, 0, 5),
		("s4zi", 128, 8, 1, 0, 0, 1, 3),
		("r8", 128, 8, 1, 8, 0, 0, 0),
		("r10", 128, 8, 1, 10, 0, 0, 0),
		("r8m1", 128, 8, 1, 8, 1, 0, 0),
		("s3i", 128, 8, 1, 4, 0, 1, 0),
		("s3m1i", 128, 8, 1, 4, 1, 1, 0),
		("s4m1zi", 128, 8, 1, 0, 1, 1, 3),
		("t32s5z", 32, 5, 1, 0, 0, 0, 2),
		("t32s5hz", 32, 5, 1, 0, 0, 0, 3),
		("t32s8z", 32, 8, 1, 0, 0, 0, 2),
		("t32s8hz", 32, 8, 1, 0, 0, 0, 3),
		("t32s12z", 32, 12, 1, 0, 0, 0, 2),
		("t32s12hz", 32, 12, 1, 0, 0, 0, 3),
		("t32g2s8z", 32, 8, 2, 0, 0, 0, 2),
		("t32m2s8z", 32, 8, 1, 0, 2, 0, 2),
		("t32s8zi", 32, 8, 1, 0, 0, 1, 2),
		("h32s8", 32, 8, 1, 0, 0, 0, 20),
		("h32s8z", 32, 8, 1, 0, 0, 0, 18),
		("h32s12", 32, 12, 1, 0, 0, 0, 20),
		("h32s12z", 32, 12, 1, 0, 0, 0, 18),
		("t16s5z", 16, 5, 1, 0, 0, 0, 2),
		("t16s5hz", 16, 5, 1, 0, 0, 0, 3),
		("t16s8z", 16, 8, 1, 0, 0, 0, 2),
		("t16s8hz", 16, 8, 1, 0, 0, 0, 3),
		("t16s12z", 16, 12, 1, 0, 0, 0, 2),
		("t16s12hz", 16, 12, 1, 0, 0, 0, 3),
		("t16g2s8z", 16, 8, 2, 0, 0, 0, 2),
		("t16m2s8z", 16, 8, 1, 0, 2, 0, 2),
		("t16s8zi", 16, 8, 1, 0, 0, 1, 2),
		("h16s8", 16, 8, 1, 0, 0, 0, 20),
		("h16s8z", 16, 8, 1, 0, 0, 0, 18),
		("h16s12", 16, 12, 1, 0, 0, 0, 20),
		("h16s12z", 16, 12, 1, 0, 0, 0, 18),
		("t32s3z", 32, 3, 1, 0, 0, 0, 2),
		("t32s3hz", 32, 3, 1, 0, 0, 0, 3),
		("t32s4z", 32, 4, 1, 0, 0, 0, 2),
		("t32s4hz", 32, 4, 1, 0, 0, 0, 3),
		("t32s5hzi", 32, 5, 1, 0, 0, 1, 3),
		("t16s3z", 16, 3, 1, 0, 0, 0, 2),
		("t16s3hz", 16, 3, 1, 0, 0, 0, 3),
		("t16s4z", 16, 4, 1, 0, 0, 0, 2),
		("t16s4hz", 16, 4, 1, 0, 0, 0, 3),
		("t16s5hzi", 16, 5, 1, 0, 0, 1, 3),
		("t32s5hze", 32, 5, 1, 0, 0, 0, 35),
		("t32s5ze", 32, 5, 1, 0, 0, 0, 34),
		("t32s6hze", 32, 6, 1, 0, 0, 0, 35),
		("t32s6hz", 32, 6, 1, 0, 0, 0, 3),
		("t32s5hzei", 32, 5, 1, 0, 0, 1, 35),
		("t32s6hzei", 32, 6, 1, 0, 0, 1, 35),
		("t16s5hze", 16, 5, 1, 0, 0, 0, 35),
		("t16s5ze", 16, 5, 1, 0, 0, 0, 34),
		("t16s6hze", 16, 6, 1, 0, 0, 0, 35),
		("t16s6hz", 16, 6, 1, 0, 0, 0, 3),
		("t16s5hzei", 16, 5, 1, 0, 0, 1, 35),
		("t16s6hzei", 16, 6, 1, 0, 0, 1, 35),
		("h128s8e", 128, 8, 1, 0, 0, 0, 52),
		("h128s5e", 128, 5, 1, 0, 0, 0, 52),
		("h32s4e", 32, 4, 1, 0, 0, 0, 52),
		("h32s5e", 32, 5, 1, 0, 0, 0, 52),
		("s4s5hze", 128, 5, 1, 0, 0, 0, 35),
		("s4s5hzem", 128, 5, 1, 0, 0, 0, 99),
		("s4s5hzer", 128, 5, 1, 0, 0, 0, 163),
		("s4s5hzemr", 128, 5, 1, 0, 0, 0, 227),
		("s4s5hzen", 128, 5, 1, 0, 0, 0, 547),
		("s4s5hzem2", 128, 5, 1, 0, 2, 0, 35),
		("s4s5hzemf", 128, 5, 1, 0, 0, 0, 16483),
		("s4s5hzemi", 128, 5, 1, 0, 0, 1, 99),
		("s4s5hzeri", 128, 5, 1, 0, 0, 1, 163),
		("s4s5hzemfi", 128, 5, 1, 0, 0, 1, 16483),
		("s4s5hzew", 128, 5, 1, 0, 0, 0, 32803),
		("s4s5hzewi", 128, 5, 1, 0, 0, 1, 32803),
		("s4s5hzemw", 128, 5, 1, 0, 0, 0, 32867),
		("s4s5hzemwi", 128, 5, 1, 0, 0, 1, 32867),
		("s4s5hzeni", 128, 5, 1, 0, 0, 1, 547),
		("h128s5", 128, 5, 1, 0, 0, 0, 20),
		("h128s5z", 128, 5, 1, 0, 0, 0, 18),
		("h128s8", 128, 8, 1, 0, 0, 0, 20),
		("h128s8z", 128, 8, 1, 0, 0, 0, 18),
		("s4s5zw", 128, 5, 1, 0, 0, 0, 9437186),
		("s4s5hzw", 128, 5, 1, 0, 0, 0, 9437187),
		("s4s5zn", 128, 5, 1, 0, 0, 0, 2097154),
		("s4s5hzn", 128, 5, 1, 0, 0, 0, 2097155),
		("s4s5zEH", 128, 5, 1, 0, 0, 0, 65538),
		("s4s5hzEH", 128, 5, 1, 0, 0, 0, 65539),
		("t32s5hzw", 32, 5, 1, 0, 0, 0, 9437187),
		("t32s6hzw", 32, 6, 1, 0, 0, 0, 9437187),
		("t32s5zw", 32, 5, 1, 0, 0, 0, 9437186),
		("h32s5hzw", 32, 5, 1, 0, 0, 0, 9437204),
		("h32s4hzw", 32, 4, 1, 0, 0, 0, 9437204),
		("t32s5hzwE", 32, 5, 1, 0, 0, 0, 9437219),
		("t32s6hzwE", 32, 6, 1, 0, 0, 0, 9437219),
		("t32s5hzn", 32, 5, 1, 0, 0, 0, 2097155),
		("t32s6hzn", 32, 6, 1, 0, 0, 0, 2097155),
		("t32s5zn", 32, 5, 1, 0, 0, 0, 2097154),
		("h32s5hzn", 32, 5, 1, 0, 0, 0, 2097156),
		("h32s4hzn", 32, 4, 1, 0, 0, 0, 2097156),
		("t32s5hzwi", 32, 5, 1, 0, 0, 1, 9437187),
		("t32s5hzni", 32, 5, 1, 0, 0, 1, 2097155),
		("t16s4hzw", 16, 4, 1, 0, 0, 0, 9437187),
		("t16s5hzw", 16, 5, 1, 0, 0, 0, 9437187),
		("h16s5hzw2", 16, 5, 1, 0, 0, 0, 9438227),
		("t16s4hzn", 16, 4, 1, 0, 0, 0, 2097155),
		("t16s5hzn", 16, 5, 1, 0, 0, 0, 2097155),
		("t16s5hzwi", 16, 5, 1, 0, 0, 1, 9437187),
		("t16s5hzni", 16, 5, 1, 0, 0, 1, 2097155),
		("s4s6hze", 128, 6, 1, 0, 0, 0, 35),
		("s4s7hze", 128, 7, 1, 0, 0, 0, 35),
		("s4s8hze", 128, 8, 1, 0, 0, 0, 35),
		("s4s8hzeEH", 128, 8, 1, 0, 0, 0, 65571),
		("s4s5hzeEH", 128, 5, 1, 0, 0, 0, 65571),
		("s4s6hzeEH", 128, 6, 1, 0, 0, 0, 65571),
		("s4s5hzem1", 128, 5, 1, 0, 1, 0, 35),
		("s4s5hzem2", 128, 5, 1, 0, 2, 0, 35),
		("h128s6e", 128, 6, 1, 0, 0, 0, 52),
		("h128s10e", 128, 10, 1, 0, 0, 0, 52),
		("h128s8eg2", 128, 8, 2, 0, 0, 0, 52),
		("h128s10eg2", 128, 10, 2, 0, 0, 0, 52),
		("h128s8em1", 128, 8, 1, 0, 1, 0, 52),
		("s4s5hze2", 128, 5, 2, 0, 0, 0, 35),
		("s4s6hze2", 128, 6, 2, 0, 0, 0, 35),
		("s4s5hzei", 128, 5, 1, 0, 0, 1, 35),
		("h128s8ei", 128, 8, 1, 0, 0, 1, 52),
		("h32s5hze2", 32, 5, 1, 0, 0, 0, 1075),
		("h32s5hze2i", 32, 5, 1, 0, 0, 1, 1075),
		("h32s6hze2", 32, 6, 1, 0, 0, 0, 1075),
		("h32s8hze2", 32, 8, 1, 0, 0, 0, 1075),
		("h32s5ze2", 32, 5, 1, 0, 0, 0, 1074),
		("h32s4hze2", 32, 4, 1, 0, 0, 0, 1075),
		("h32s7hze2", 32, 7, 1, 0, 0, 0, 1075),
		("f32s5hze2", 32, 5, 1, 0, 0, 0, 2083),
		("f32s5hze2i", 32, 5, 1, 0, 0, 1, 2083),
		("h16s5hze2", 16, 5, 1, 0, 0, 0, 1075),
		("h16s5hze2i", 16, 5, 1, 0, 0, 1, 1075),
		("h16s8hze2", 16, 8, 1, 0, 0, 0, 1075),
		("h16s4hze2", 16, 4, 1, 0, 0, 0, 1075),
		("h16s6hze2", 16, 6, 1, 0, 0, 0, 1075),
		("h16s7hze2", 16, 7, 1, 0, 0, 0, 1075),
		("f16s5hze2", 16, 5, 1, 0, 0, 0, 2083),
		("d1s5hze", 128, 5, 1, 0, 0, 0, 4131),
		("d2s5hze", 128, 5, 1, 0, 0, 0, 12323),
		("d2s5hzw", 128, 5, 1, 0, 0, 0, 9449507),
		("d2s5hzwP", 128, 5, 1, 0, 0, 0, 42999939),
		("s4s5hzwP", 128, 5, 1, 0, 0, 0, 42991619),
		("d1s5hzei", 128, 5, 1, 0, 0, 1, 4131),
		("d2s5hzei", 128, 5, 1, 0, 0, 1, 12323),
		("d0s5hzen", 128, 5, 1, 0, 0, 0, 4643),
		("d0s5hzeni", 128, 5, 1, 0, 0, 1, 4643),
		("t32d1s5hze", 32, 5, 1, 0, 0, 0, 4131),
		("t32d2s5hze", 32, 5, 1, 0, 0, 0, 12323),
		("t32d1s5hzei", 32, 5, 1, 0, 0, 1, 4131),
		("m2s3m1hz", 128, 3, 2, 0, 1, 0, 3),
		("m2s4m1hz", 128, 4, 2, 0, 1, 0, 3),
		("m2s3m1h", 128, 3, 2, 0, 1, 0, 1),
		("m2s4m1h", 128, 4, 2, 0, 1, 0, 1),
		("m2s3m1hze", 128, 3, 2, 0, 1, 0, 35),
		("m2s4m1hze", 128, 4, 2, 0, 1, 0, 35),
		("m2s3m2hz", 128, 3, 2, 0, 2, 0, 3),
		("m2s4m2hz", 128, 4, 2, 0, 2, 0, 3),
		("m2s3m1z", 128, 3, 2, 0, 1, 0, 2),
		("m2s4m1z", 128, 4, 2, 0, 1, 0, 2),
		("m2s3m1zEH", 128, 3, 2, 0, 1, 0, 65538),
		("m2s4m1zEH", 128, 4, 2, 0, 1, 0, 65538),
		("m2s3m1hzEH", 128, 3, 2, 0, 1, 0, 65539),
		("m2s4m1hzEH", 128, 4, 2, 0, 1, 0, 65539),
		("g2s5z", 128, 5, 2, 0, 0, 0, 2),
		("g2s5hz", 128, 5, 2, 0, 1, 0, 3),
		("g2s5hze", 128, 5, 2, 0, 1, 0, 35),
		("g2s6hz", 128, 6, 2, 0, 1, 0, 3),
		("g2s4hz", 128, 4, 2, 0, 1, 0, 3),
		("s4s6hzew1", 128, 6, 1, 0, 1, 0, 35),
		("s4s7hzew1", 128, 7, 1, 0, 1, 0, 35),
		("s4s8hzew1", 128, 8, 1, 0, 1, 0, 35),
		("m2s3m1hzi", 128, 3, 2, 0, 1, 1, 3),
		("m2s4m1hzi", 128, 4, 2, 0, 1, 1, 3),
		("d2s5z", 128, 5, 1, 0, 0, 0, 12322),
		("d2s4hze", 128, 4, 1, 0, 0, 0, 12323),
		("d2s6hze", 128, 6, 1, 0, 0, 0, 12323),
		("d2s5hzem2", 128, 5, 1, 0, 2, 0, 12323),
		("d2s3hze", 128, 3, 1, 0, 0, 0, 12323),
		("d2s4z", 128, 4, 1, 0, 0, 0, 12322),
		("t32s4hze", 32, 4, 1, 0, 0, 0, 35),
		("t32s7hze", 32, 7, 1, 0, 0, 0, 35),
		("t16s4hze", 16, 4, 1, 0, 0, 0, 35),
		("t16s7hze", 16, 7, 1, 0, 0, 0, 35),
	]
	RQMS = {nm: 2 for nm in ("m2s3m1hz", "m2s4m1hz", "m2s3m1h", "m2s4m1h", "m2s3m1hze", "m2s4m1hze", "m2s3m2hz", "m2s4m2hz",
							"m2s3m1z", "m2s4m1z", "m2s3m1zEH", "m2s4m1zEH", "m2s3m1hzEH", "m2s4m1hzEH",
							"m2s3m1hzi", "m2s4m1hzi")}
	RQI = {v[0]: i for i, v in enumerate(RQV)}
	RQTOL = {1: 4e-3, 2: 5e-3, 3: 6e-3, 4: 6e-3, 5: 7e-3, 6: 7e-3, 7: 8e-3, 8: 8e-3, 9: 8e-3}
	RQKS = {"pooler": 4, "unpooler": 2, "o": 2, "qkv_gate": 7}
	RQPROD = ["s4s5z", "s4s5hz", "s4s5hze", "d2s5hze", "n256s4hz", "n256s5hz", "n256s5z", "s4s5zEH", "s4s5hzEH"]
	RQI = {v[0]: i for i, v in enumerate(RQV)}
	RQCUR = {RQI[n] for n in ("s4s5zw", "s4s5hzw", "d2s5hzwP", "s4s5hzwP", "t32s5hzw", "t32s6hzw", "t32s5zw", "h32s5hzw", "h32s4hzw",
							  "t32s5hzwE", "t32s6hzwE", "t32s5hzwi",
							  "t16s4hzw", "t16s5hzw", "h16s5hzw2", "t16s5hzwi")}
	RQTOL = {1: 4e-3, 2: 5e-3, 3: 6e-3, 4: 6e-3, 5: 7e-3, 6: 7e-3, 7: 8e-3, 8: 8e-3, 9: 8e-3}
	RQCU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <type_traits>
struct alignas(64) RqTmap { unsigned long long v[16]; };
struct RqP {
  const uint8_t* W;                  // packed [NB][KC][8 tiles][1536]
  const uint32_t* esc;               // escape entries, [KS][NB][8][ecap] sentinel-terminated lists (+32 sentinels)
  const uint32_t* esc2;              // FL bit 20: per-(warp,lane) sub-lists [KS][NB][8][32][4], sentinel-terminated
  int ecap;                          // entries per (ks, nb, warp) list slot: fixed stride, so no offset load
  __nv_bfloat16* out;                // [m][N] (in-kernel zeroing only; the reduce-adds go through the out tensor map)
  int* cnt;                          // [2][NB] zero / poll counters (FL bit 1), all zero between launches
  unsigned long long* prof;          // INS stamps [KS][NB][2 WG][16]
  uint32_t* sink;
  int m, N, K, KC, NB, walias, ncnt;
  uint32_t Tb;
  int pdl;                           // kt1: programmatic launch (only the W lane runs ahead of griddepcontrol.wait)
};
__device__ __forceinline__ void rq_wait(uint32_t b, uint32_t ph) {
  asm volatile("{\n.reg .pred p;\nRQ_W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra RQ_W_%=;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void rq_arrive(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
// wf_rq128b: relaxed (non-release) arrive. The x/W slots are only ever *read* by the consumer (LDS + wgmma, the latter
// retired by wait_group), so the release ordering of the default arrive -- which makes the arrive wait for the LDS just
// issued (P4: 95 clk) -- is not needed.
__device__ __forceinline__ void rq_arrive_r(uint32_t b) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void rq_expect(uint32_t b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void rq_bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void rq_bulkh(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void rq_tile(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
               :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar) : "memory");
}
__device__ __forceinline__ void rq_tileh(uint32_t dst, const RqTmap* tm, int k0, int r0, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
               :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint4 rq_lds(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ uint32_t rq_prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
// r6 c12 decode (variant 1), pw10 pw_dec / pw_unit unchanged
__device__ __forceinline__ void rq_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t Tb, uint32_t* a) {
  const uint32_t hl = (C & 0x87878787u) + Tb, hh = (__funnelshift_r(C, C, 4) & 0x87878787u) + Tb;
  a[0] = rq_prmt(L0, hl, 0x5140); a[1] = rq_prmt(L0, hl, 0x7362); a[2] = rq_prmt(L1, hh, 0x5140); a[3] = rq_prmt(L1, hh, 0x7362);
}
__device__ __forceinline__ void rq_unit(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* A) {
  rq_dec(q0.x, q0.y, q2.x, Tb, A); rq_dec(q0.z, q0.w, q2.y, Tb, A + 4);
  rq_dec(q1.x, q1.y, q2.z, Tb, A + 8); rq_dec(q1.z, q1.w, q2.w, Tb, A + 12);
}
// wf_dilp DILP (FL bit 12): the same 36 ALU ops, written as four independent 3-deep chains: every (hl, hh) pair is
// computed first (8 words, 20 ops, all independent), then the 16 PRMTs (all independent). rq_unit's per-dec form makes the
// compiler walk the four sub-blocks in order (each PRMT waits on its own LDS->LOP3->IADD chain); here the four chains'
// latencies overlap. Same values, same order of A[] writes.
__device__ __forceinline__ void rq_unit_ilp(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* A) {
  const uint32_t hl0 = (q2.x & 0x87878787u) + Tb, hh0 = (__funnelshift_r(q2.x, q2.x, 4) & 0x87878787u) + Tb;
  const uint32_t hl1 = (q2.y & 0x87878787u) + Tb, hh1 = (__funnelshift_r(q2.y, q2.y, 4) & 0x87878787u) + Tb;
  const uint32_t hl2 = (q2.z & 0x87878787u) + Tb, hh2 = (__funnelshift_r(q2.z, q2.z, 4) & 0x87878787u) + Tb;
  const uint32_t hl3 = (q2.w & 0x87878787u) + Tb, hh3 = (__funnelshift_r(q2.w, q2.w, 4) & 0x87878787u) + Tb;
  A[0] = rq_prmt(q0.x, hl0, 0x5140); A[1] = rq_prmt(q0.x, hl0, 0x7362);
  A[2] = rq_prmt(q0.y, hh0, 0x5140); A[3] = rq_prmt(q0.y, hh0, 0x7362);
  A[4] = rq_prmt(q0.z, hl1, 0x5140); A[5] = rq_prmt(q0.z, hl1, 0x7362);
  A[6] = rq_prmt(q0.w, hh1, 0x5140); A[7] = rq_prmt(q0.w, hh1, 0x7362);
  A[8] = rq_prmt(q1.x, hl2, 0x5140); A[9] = rq_prmt(q1.x, hl2, 0x7362);
  A[10] = rq_prmt(q1.y, hh2, 0x5140); A[11] = rq_prmt(q1.y, hh2, 0x7362);
  A[12] = rq_prmt(q1.z, hl3, 0x5140); A[13] = rq_prmt(q1.z, hl3, 0x7362);
  A[14] = rq_prmt(q1.w, hh3, 0x5140); A[15] = rq_prmt(q1.w, hh3, 0x7362);
}
// wf_rq128b WK: apply one patch-table word (bit 15 valid, 11:8 reg, 7 half, 6:0 xor7) to a decoded A fragment. The
// predicate is per-lane but the *instruction count* is warp-uniform, so the wgmma.fence no longer waits for a walker.
__device__ __forceinline__ void rq_patch(uint32_t (&A)[16], uint32_t w) {
  if (w & 0x8000u) {
    const int r = (int)((w >> 8) & 15);
    const uint32_t xr = (w & 0x7fu) << (8 + ((w >> 7) & 1) * 16);
#pragma unroll
    for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
  }
}
// wf_rq128b FX2: the same walk with a fixed iteration count (warp-uniform instruction count, so the wgmma.fence of the
// warpgroup no longer waits for the warp that happens to walk the longest list). K must be >= the max hits per stage.
__device__ __forceinline__ void rq_fix2(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {
#pragma unroll
  for (int it = 0; it < 2; it++) {
    if (nxs == (uint32_t)seq) {
      const int r = (int)((nx >> 8) & 15);
      const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
      const bool me = lane == (int)((nx >> 12) & 31);
#pragma unroll
      for (int i = 0; i < 16; i++) if (me && i == r) A[i] ^= xr;
      ++ei;
      if ((ei & 31) == 0) ec = __ldg(el + ei + lane);
      nx = __shfl_sync(0xffffffffu, ec, ei & 31);
      nxs = nx >> 17;
    }
  }
}
// escape fix (pw10 pw_fix3 entry format): entry = seq << 17 | lane << 12 | reg << 8 | half << 7 | xor7, seq = stage within
// the CTA's range. The warp's list is cached in registers, 32 entries per lane-spread window (entry i in lane i % 32), read
// by shfl: no dependent global load per hit (pw10 reloaded the next entry from L2 after every hit, ~600 clk per escape).
__device__ __forceinline__ void rq_fix(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {
  while (nxs == (uint32_t)seq) {
    if (lane == (int)((nx >> 12) & 31)) {
      const int r = (int)((nx >> 8) & 15);
      const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
#pragma unroll
      for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
    }
    ++ei;
    if ((ei & 31) == 0) ec = __ldg(el + ei + lane);
    nx = __shfl_sync(0xffffffffu, ec, ei & 31);
    nxs = nx >> 17;
  }
}
// wf_dilp WPF (FL bit 13): the same walk with the next entry's shfl issued before the current entry's 16 predicated XORs,
// so the shfl latency (the only dependent chain in the walk) hides under the apply instead of stalling the wgmma.fence.
__device__ __forceinline__ void rq_fixp(uint32_t (&A)[16], int seq, uint32_t& nx, uint32_t& nxs, int& ei, uint32_t& ec, const uint32_t* el, int lane) {
  while (nxs == (uint32_t)seq) {
    uint32_t nxn = __shfl_sync(0xffffffffu, ec, (ei + 1) & 31);
    if (lane == (int)((nx >> 12) & 31)) {
      const int r = (int)((nx >> 8) & 15);
      const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
#pragma unroll
      for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
    }
    ++ei;
    if ((ei & 31) == 0) { ec = __ldg(el + ei + lane); nxn = __shfl_sync(0xffffffffu, ec, 0); }
    nx = nxn;
    nxs = nx >> 17;
  }
}
// FL bit 20: per-thread staged cursor.  E holds this thread's own escape entries sorted by stage (head = E.x),
// hs = E.x >> 17 kept pre-shifted so the common path is one compare + one branch; no shfl, no cross-lane dependency.
// The apply needs a runtime register index, so it is either 16 predicated XORs (if-converted -> 32 instrs EVERY stage,
// measured: loop body 2120 vs 1120 no-escape) or a real branch around them.  asm volatile cannot be if-converted, so
// rq_xor16 keeps the branch: common path = ISETP + BRA.  FL bit 22 = the __any_sync (warp-uniform branch) flavour.
__device__ __forceinline__ void rq_xor16(uint32_t (&A)[16], uint32_t nx) {
  const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16), r = (nx >> 8) & 15;
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "setp.eq.u32 p, %16, 0;\n\t@p xor.b32 %0, %0, %17;\n\t"
      "setp.eq.u32 p, %16, 1;\n\t@p xor.b32 %1, %1, %17;\n\t"
      "setp.eq.u32 p, %16, 2;\n\t@p xor.b32 %2, %2, %17;\n\t"
      "setp.eq.u32 p, %16, 3;\n\t@p xor.b32 %3, %3, %17;\n\t"
      "setp.eq.u32 p, %16, 4;\n\t@p xor.b32 %4, %4, %17;\n\t"
      "setp.eq.u32 p, %16, 5;\n\t@p xor.b32 %5, %5, %17;\n\t"
      "setp.eq.u32 p, %16, 6;\n\t@p xor.b32 %6, %6, %17;\n\t"
      "setp.eq.u32 p, %16, 7;\n\t@p xor.b32 %7, %7, %17;\n\t"
      "setp.eq.u32 p, %16, 8;\n\t@p xor.b32 %8, %8, %17;\n\t"
      "setp.eq.u32 p, %16, 9;\n\t@p xor.b32 %9, %9, %17;\n\t"
      "setp.eq.u32 p, %16, 10;\n\t@p xor.b32 %10, %10, %17;\n\t"
      "setp.eq.u32 p, %16, 11;\n\t@p xor.b32 %11, %11, %17;\n\t"
      "setp.eq.u32 p, %16, 12;\n\t@p xor.b32 %12, %12, %17;\n\t"
      "setp.eq.u32 p, %16, 13;\n\t@p xor.b32 %13, %13, %17;\n\t"
      "setp.eq.u32 p, %16, 14;\n\t@p xor.b32 %14, %14, %17;\n\t"
      "setp.eq.u32 p, %16, 15;\n\t@p xor.b32 %15, %15, %17;\n\t}"
      : "+r"(A[0]), "+r"(A[1]), "+r"(A[2]), "+r"(A[3]), "+r"(A[4]), "+r"(A[5]), "+r"(A[6]), "+r"(A[7]),
        "+r"(A[8]), "+r"(A[9]), "+r"(A[10]), "+r"(A[11]), "+r"(A[12]), "+r"(A[13]), "+r"(A[14]), "+r"(A[15])
      : "r"(r), "r"(xr));
}
__device__ __forceinline__ void rq_adv(uint4& E, uint32_t& hs) { E.x = E.y; E.y = E.z; E.z = E.w; E.w = ~0u; hs = E.x >> 17; }
__device__ __forceinline__ void rq_xor16s(uint32_t (&A)[16], uint32_t nx) {  // if-convertible 16-way select
  const int r = (int)((nx >> 8) & 15);
  const uint32_t xr = (nx & 0x7fu) << (8 + ((nx >> 7) & 1) * 16);
#pragma unroll
  for (int i = 0; i < 16; i++) if (i == r) A[i] ^= xr;
}
__device__ __forceinline__ void rq_fixc(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {  // bit 20: real branch
  while (hs == (uint32_t)seq) { rq_xor16(A, E.x); rq_adv(E, hs); }
}
__device__ __forceinline__ void rq_fixv(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {  // bit 22: warp-uniform
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor16s(A, E.x); rq_adv(E, hs); }
  }
}
// bit 23: warp-uniform branch (__any_sync) around the asm apply -> the apply is neither if-converted nor hoisted out of
// the loop (micro: loop body 107 vs 101 no-escape, 115 vote+select, 199 asm alone), so wgmma.fence has nothing to wait for
__device__ __forceinline__ void rq_fixw(uint32_t (&A)[16], int seq, uint4& E, uint32_t& hs) {
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor16(A, E.x); rq_adv(E, hs); }
  }
}
// FL bit 25 (wf_escur3 H2b, ported): patch the 8 hi-byte registers instead of the 16 A registers.
// rq_unit_ilp builds A[4g+0]=PRMT(q0,hl_g,0x5140) A[4g+1]=PRMT(q0,hl_g,0x7362) A[4g+2]=PRMT(q0,hh_g,0x5140)
// A[4g+3]=PRMT(q0,hh_g,0x7362), so entry (reg, half) -> H[reg>>1], byte (reg&1)*2 + half => 8 predicated XORs
// instead of 16 (half the apply block, so the taken branch over it is cheap).
__device__ __forceinline__ void rq_hi8(const uint4& q0, const uint4& q1, const uint4& q2, uint32_t Tb, uint32_t* H) {
  H[0] = (q2.x & 0x87878787u) + Tb; H[1] = (__funnelshift_r(q2.x, q2.x, 4) & 0x87878787u) + Tb;
  H[2] = (q2.y & 0x87878787u) + Tb; H[3] = (__funnelshift_r(q2.y, q2.y, 4) & 0x87878787u) + Tb;
  H[4] = (q2.z & 0x87878787u) + Tb; H[5] = (__funnelshift_r(q2.z, q2.z, 4) & 0x87878787u) + Tb;
  H[6] = (q2.w & 0x87878787u) + Tb; H[7] = (__funnelshift_r(q2.w, q2.w, 4) & 0x87878787u) + Tb;
}
__device__ __forceinline__ void rq_prmtA(const uint4& q0, const uint4& q1, const uint32_t* H, uint32_t* A) {
  A[0] = rq_prmt(q0.x, H[0], 0x5140); A[1] = rq_prmt(q0.x, H[0], 0x7362);
  A[2] = rq_prmt(q0.y, H[1], 0x5140); A[3] = rq_prmt(q0.y, H[1], 0x7362);
  A[4] = rq_prmt(q0.z, H[2], 0x5140); A[5] = rq_prmt(q0.z, H[2], 0x7362);
  A[6] = rq_prmt(q0.w, H[3], 0x5140); A[7] = rq_prmt(q0.w, H[3], 0x7362);
  A[8] = rq_prmt(q1.x, H[4], 0x5140); A[9] = rq_prmt(q1.x, H[4], 0x7362);
  A[10] = rq_prmt(q1.y, H[5], 0x5140); A[11] = rq_prmt(q1.y, H[5], 0x7362);
  A[12] = rq_prmt(q1.z, H[6], 0x5140); A[13] = rq_prmt(q1.z, H[6], 0x7362);
  A[14] = rq_prmt(q1.w, H[7], 0x5140); A[15] = rq_prmt(q1.w, H[7], 0x7362);
}
__device__ __forceinline__ void rq_xor8(uint32_t* H, uint32_t nx) {
  const uint32_t r = (nx >> 8) & 15u;
  const uint32_t xr = (nx & 0x7fu) << (16 * (r & 1u) + 8 * ((nx >> 7) & 1u));
  const uint32_t ri = r >> 1;
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "setp.eq.u32 p, %8, 0;\n\t@p xor.b32 %0, %0, %9;\n\t"
      "setp.eq.u32 p, %8, 1;\n\t@p xor.b32 %1, %1, %9;\n\t"
      "setp.eq.u32 p, %8, 2;\n\t@p xor.b32 %2, %2, %9;\n\t"
      "setp.eq.u32 p, %8, 3;\n\t@p xor.b32 %3, %3, %9;\n\t"
      "setp.eq.u32 p, %8, 4;\n\t@p xor.b32 %4, %4, %9;\n\t"
      "setp.eq.u32 p, %8, 5;\n\t@p xor.b32 %5, %5, %9;\n\t"
      "setp.eq.u32 p, %8, 6;\n\t@p xor.b32 %6, %6, %9;\n\t"
      "setp.eq.u32 p, %8, 7;\n\t@p xor.b32 %7, %7, %9;\n\t}"
      : "+r"(H[0]), "+r"(H[1]), "+r"(H[2]), "+r"(H[3]), "+r"(H[4]), "+r"(H[5]), "+r"(H[6]), "+r"(H[7])
      : "r"(ri), "r"(xr));
}
__device__ __forceinline__ void rq_fixp8(uint32_t* H, int seq, uint4& E, uint32_t& hs) {
  while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
    if (hs == (uint32_t)seq) { rq_xor8(H, E.x); rq_adv(E, hs); }
  }
}
__device__ __forceinline__ unsigned long long rq_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint64_t rq_desc(uint32_t saddr) {  // K-major SW128: LBO 1, SBO 1024 B, base offset 0
  return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
template <int ND> __device__ __forceinline__ void rq_facc(float (&D)[ND]) {
#pragma unroll
  for (int i = 0; i < ND; i++) asm volatile("" : "+f"(D[i]) :: "memory");
}
__device__ __forceinline__ void rq_fa(uint32_t (&A)[16]) {
#pragma unroll
  for (int i = 0; i < 16; i++) asm volatile("" : "+r"(A[i]) :: "memory");
}
__device__ __forceinline__ uint32_t rq_pk(float lo, float hi) {  // inline cvt: __float2bfloat16 serialises the RS pipeline (P4)
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}
template <int NT> __device__ __forceinline__ void rq_wgmma(float (&D)[NT / 2], const uint32_t* a, uint64_t desc, int scd);
template <int NT> __device__ __forceinline__ void rq_wgss(float (&D)[NT / 2], uint64_t da, uint64_t db, int scd);
@@WGMMA@@

template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>
struct RqC {
  static constexpr int XB = NT * 128, WB = (FL & 16) ? 6144 : 12288, ND = NT / 2;  // FL bit 4 (rs32): HALF, 64 W rows per CTA
  static constexpr int XBS = MS * XB, WBS = MS * WB;  // MS k64 stages per ring slot (MS = 2: merged k128 slot)
  static constexpr int PTW = 68;  // u32 per (slot, warp): hdr, u0 mask, u1 mask, 2 patch words per lane
  static constexpr int SMEM = 1024 + ST * (XBS + WBS) + 24 * ST + 16 + ((FL & 32768) ? ST * 8 * PTW * 4 : 0);  // WK patch table
};

// Ring: ST k64 slots, slot i = x tile (XB, 1024-aligned) in the x ring + 12 KB W chunk in the W ring. ONE full barrier
// per slot (count 2: the W lane and the x lane each arrive.expect_tx their own bytes; pw24h P4 lesson), a W empty barrier
// (released by every math warp right after its LDS: W is dead once in registers) and an x empty barrier (released after
// the wait_group that retires the slot's wgmmas). The W lane may refill a slot before the x lane: its next arrive on the
// slot's full barrier can only happen after the consumers saw the current phase complete (they LDS after the full wait),
// so phases never mix. Consumers run GS k64 stages per round: GS full waits, one wgmma.fence, 4*GS wgmma, one commit,
// one wait_group 1 (P4: k128 rounds amortise the per-round bookkeeping).
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>
__global__ void __launch_bounds__((FL & 1024) ? 256 : 384, (FL & 3072) ? 2 : 1) rq(const RqP p, const __grid_constant__ RqTmap tx, const __grid_constant__ RqTmap to) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using C = RqC<NT, ST, GS, PRB, WM, INS, FL, MS>;
  constexpr int XB = C::XB, WB = C::WB, ND = C::ND, XBS = C::XBS, WBS = C::WBS;
  constexpr bool HINT = FL & 1, ZI = (FL & 2) && PRB == 0;
  constexpr bool MRG = (FL & 64) != 0;    // one empty barrier per slot: the x release is folded into the W release
  constexpr bool RLAX = (FL & 128) != 0;  // relaxed (non-release) empty arrive
  constexpr bool NOE = (FL & 512) != 0;   // PROBE: no escape walk (wrong output, times the floor)
  constexpr bool FX2 = (FL & 16384) != 0;  // fixed-iteration uniform escape loop (bit 14: bit 10 is pw47's H2)
  constexpr bool WK = (FL & 32768) != 0;   // patch-table walker (warp PW+3) instead of the per-warp escape list walk (bit 15: bit 11 is pw47's F2)
  constexpr bool DILP = (FL & 4096) != 0; // wf_dilp: 4 independent decode chains (rq_unit_ilp)
  constexpr bool WPF = (FL & 8192) != 0;  // wf_dilp: escape walk with the next-entry shfl prefetched
  static_assert(!WK || (PRB == 0 && MS == 1), "WK: full kernel, MS == 1");  // ZI: in-kernel zeroing of out (no memset node)
  constexpr bool RES = PRB == 8 || PRB == 10;                           // resident: no TMA, no barriers
  constexpr bool XON = PRB != 1 && PRB != 5 && PRB != 7 && !RES;       // x streamed
  constexpr bool WON = PRB != 7 && !RES;                               // W streamed
  constexpr bool SELF = PRB == 5 || PRB == 6;                          // producers self-paced (no consumer)
  // rs32 HALF (FL bit 4): one math warpgroup, 64 W rows per CTA (= half h of the 128-row pack block: tiles 4h..4h+3, a
  // contiguous 6,144 B within each 12,288 B chunk); grid x = 2 NB; math WG1 exits at once; NW = math warps
  constexpr bool HALF = (FL & 16) != 0;
  static_assert(!(FL & 65536) || (NT == 128 && GS == MS && (ST >= 5 && ST <= 8) && PRB == 0 && WM <= 1 && INS == 0 && (FL == 65538 || FL == 65539 || FL == 65570 || FL == 65571))
                || (NT == 256 && GS == MS && ST == 5 && PRB == 0 && WM == 1 && INS == 0 && FL == 65603), "EH backport approved M128/ST5-8/selfzero full-output variants only");
  constexpr int NW = HALF ? 4 : 8, CW = HALF ? 64 : 128;
  // wf_rq32b: 2 CTAs per SM. FL bit 10 (H2): 256-thread CTA = 4 math warps + W lane + x lane + 2 zeroing warps, HALF
  // (64 W rows) only, launch cap 128 regs, math 216 / producer 40. FL bit 11 (F2): 384 threads, full 128 rows, launch
  // cap 84 regs, math 104 / producer 40 (KS must double so the grid still fills 2 x 132 SMs).
  constexpr bool H2 = (FL & 1024) != 0, F2 = (FL & 2048) != 0;
  static_assert(!H2 || HALF, "H2 needs HALF (64 W rows, one math warpgroup)");
  constexpr int PW = H2 ? 4 : 8;                       // first producer warp (W lane = PW, x lane = PW+1, zero = PW+2..)
  constexpr int MREG = H2 ? 128 : (F2 ? 96 : 232);     // math-warp setmaxnreg target (H2 pool = 256*128, F2 = 384*80)
  // rs32 EARLY (FL bit 5): the W lane thread itself inits the barriers and issues the first min(ST, KCS) W chunks and x
  // tiles before the CTA-wide __syncthreads (consumers touch the barriers only after it); the lanes resume at stage ST
  constexpr bool EARLY = (FL & 32) != 0 && PRB == 0;
  // MS (k64 stages per ring slot): one full/empty barrier pair, one MS*12 KB W bulk and MS x tiles per slot; the consumer
  // round must cover a whole slot (GS == MS) so a slot is released exactly once per round
  static_assert(MS == 1 || (GS == MS && !HALF), "MS > 1: GS == MS and no HALF");
  extern __shared__ __align__(1024) uint8_t smem[];
  const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
  const uint32_t xring = sbase, wring = sbase + ST * XBS, bars = wring + ST * WBS;
  const uint32_t full = bars, wempty = bars + 8 * ST, xempty = bars + 16 * ST, zflag = bars + 24 * ST;
  const uint32_t ptab = bars + 24 * ST + 16;  // WK patch table: [slot][warp][hdr + 2 words per lane]
  uint32_t* const ptabp = (uint32_t*)(smem + (sbase - sraw) + ptab);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nb = HALF ? (int)(blockIdx.x >> 1) : (int)blockIdx.x, hh = HALF ? (int)(blockIdx.x & 1) : 0, ks = blockIdx.y, KS = gridDim.y;
  const int cb = nb * 128 + 64 * hh;  // first out column of this CTA
  const int s0 = (int)((long long)ks * p.KC / KS), KCS = (int)((long long)(ks + 1) * p.KC / KS) - s0;
  const unsigned long long gt0 = INS ? rq_gt() : 0;
  constexpr bool CUR = (FL & 1048576) != 0, NOESC = (FL & 2097152) != 0, VOTE = (FL & 4194304) != 0,
                 VASM = (FL & 8388608) != 0;
  constexpr bool CURP = (FL & 33554432) != 0;  // wf_escur3 H2b: cursor + 8-way hi-byte apply (rq_hi8/rq_fixp8/rq_prmtA)
  // escape-list window issued before the producers start the W flood (a load issued after it waits behind ~28 MB)
  const uint32_t* el = p.esc + (size_t)((ks * p.NB + nb) * 8 + (HALF ? 4 * hh + (warp & 3) : (warp & 7))) * p.ecap;
  // wf_rq32 FL bit 8 (ESPLIT): the entry x tiles are issued by the x lane (warp 9) in parallel with the W lane's bulks
  // (one bar.sync 6,64 after the init fence); bit 9 (EFENCE): the epilogue's fence.proxy.async.global is dropped (the
  // zeroing warp already fenced its own stores before publishing zflag).  Both measured within noise (batch 3):
  // ESPLIT -0.06..+0.11 us, EFENCE -0.22..+0.05 us on qkv m=32/16 -> no RQV entry uses them (dead code, kept for the
  // record; FL 35 is unchanged).
  constexpr bool ESPLIT = (FL & 256) != 0, EFENCE = (FL & 512) != 0;
  uint32_t ec = (warp < NW && !CUR) ? __ldg(el + lane) : 0u;
  uint4 E4 = make_uint4(~0u, ~0u, ~0u, ~0u);
  if (CUR && warp < NW)  // 16 B per thread, 512 B per warp, coalesced; latency hidden behind the first TMA wait
    E4 = *(const uint4*)(p.esc2 + (size_t)(((ks * p.NB + nb) * 8 + (HALF ? 4 * hh + (warp & 3) : (warp & 7))) * 32 + lane) * 4);
  uint32_t hs = E4.x >> 17;
  if (ESPLIT && EARLY) {
    if (warp == PW && lane == 0) {
      for (int i = 0; i < ST; i++) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full + 8 * i), "r"(XON ? 2 : 1));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"(NW));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xempty + 8 * i), "r"(NW));
      }
      asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (warp == PW || (warp == PW + 1 && XON)) asm volatile("bar.sync 6, 64;\n" ::: "memory");
    if (warp == PW && lane == 0) {
      const int nbw = p.walias ? nb % p.walias : nb;
      const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
      uint64_t pw = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pw));
      for (int s = 0; s < ST && s < KCS; s++) {
        rq_expect(full + 8 * s, WB);
        if (HINT) rq_bulkh(wring + s * WB, src + (size_t)s * 12288, WB, full + 8 * s, pw);
        else rq_bulk(wring + s * WB, src + (size_t)s * 12288, WB, full + 8 * s);
      }
    }
    if (warp == PW + 1 && lane == 0 && XON) {
      uint64_t px = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(px));
      for (int s = 0; s < ST && s < KCS; s++) {
        rq_expect(full + 8 * s, XB);
        if (HINT) rq_tileh(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s, px);
        else rq_tile(xring + s * XB, &tx, (s0 + s) * 64, 0, full + 8 * s);
      }
    }
  } else if (tid == (EARLY ? PW * 32 : 0)) {
    for (int i = 0; i < ST; i++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full + 8 * i), "r"((XON ? 2 : 1) + (WK ? 1 : 0)));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"(NW));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xempty + 8 * i), "r"(NW));
    }
    asm volatile("st.shared.u32 [%0], 0;\n" :: "r"(zflag) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    if (EARLY) {
      const int nbw = p.walias ? nb % p.walias : nb;
      const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
      uint64_t pw = 0, px = 0;
      if (HINT) {
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pw));
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(px));
      }
      for (int s = 0; s < MS * ST && s < KCS; s += MS) {
        const int n = (KCS - s < MS) ? KCS - s : MS, slot = (s / MS) % ST;
        rq_expect(full + 8 * slot, n * WB);  // two arrivals (count 2), as the W and x lanes would make
        rq_expect(full + 8 * slot, n * XB);
        if (HINT) rq_bulkh(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot, pw);
        else rq_bulk(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot);
        for (int j = 0; j < n; j++) {
          if (HINT) rq_tileh(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot, px);
          else rq_tile(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot);
        }
      }
    }
  }
  if (tid == (PW + 2) * 32 && XON) asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&tx) : "memory");
  __syncthreads();
  // kt1 (pdl): launched while the producer of x drains: the W lane (weights only) starts its ring now; every other thread
  // (x lane, zeroing warps, math warps and their output stores) waits for the producer grid first
  if (p.pdl && !(warp == PW && lane == 0)) asm volatile("griddepcontrol.wait;" ::: "memory");
  const unsigned long long cta = (unsigned long long)blockIdx.y * gridDim.x + blockIdx.x;
  uint32_t ec0 = 0xffffffffu;
  if (WK && warp == PW + 3 && lane < 8) ec0 = __ldg(p.esc + (size_t)((ks * p.NB + nb) * 8 + (lane & 7)) * p.ecap);
  auto walk = [&]() {  // WK patch-table walker (warp PW+3): lane l walks math warp l's escape list and publishes
    // (hdr, 2 words per lane) into the slot's table before arriving on the slot's full barrier
    const int lw = lane & 7;
    const uint32_t* myel = p.esc + (size_t)((ks * p.NB + nb) * 8 + lw) * p.ecap;
    uint32_t* const tb0 = ptabp + lw * C::PTW;
    int ei = 0, slot = 0, r = 0;
    uint32_t ec = ec0, u0 = 0, u1 = 0;
    for (int s = 0; s < KCS; s++) {
      if (s >= ST) rq_wait((MRG ? wempty : xempty) + 8 * slot, (r & 1) ^ 1);
      uint32_t* const tb = tb0 + slot * 8 * C::PTW;
      if (lane < 8) {  // clear the words this slot's previous fill set (the consumer is done with them: xempty)
        uint32_t q0 = tb[1], q1 = tb[2];
        while (q0) { const int l = __ffs((int)q0) - 1; tb[3 + l * 2] = 0u; q0 &= q0 - 1; }
        while (q1) { const int l = __ffs((int)q1) - 1; tb[4 + l * 2] = 0u; q1 &= q1 - 1; }
        tb[0] = 0u; tb[1] = 0u; tb[2] = 0u; u0 = u1 = 0u;
      }
      while (lane < 8 && (ec >> 17) == (uint32_t)s) {
        const int lf = (int)((ec >> 12) & 31), idx = (int)((u0 >> lf) & 1);
        tb[3 + lf * 2 + idx] = 0x8000u | (((ec >> 8) & 15u) << 8) | (((ec >> 7) & 1u) << 7) | (ec & 0x7fu);
        if (idx) u1 |= 1u << lf; else u0 |= 1u << lf;
        ++ei;
        ec = __ldg(myel + ei);
      }
      if (lane < 8) { tb[1] = u0; tb[2] = u1; tb[0] = (u0 | u1) ? 1u : 0u; }
      __syncwarp();
      if (lane == 0) rq_arrive(full + 8 * slot);
      if (++slot == ST) { slot = 0; r++; }
    }
  };
  if (warp >= PW) {  // ---------------- producer warpgroup: W lane (warp PW), x lane (warp PW+1)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
    if (warp == PW && lane == 0 && WON) {
      const int nbw = p.walias ? nb % p.walias : nb;
      const uint8_t* src = p.W + ((size_t)nbw * p.KC + s0) * 12288 + hh * 6144;
      uint64_t pol = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
      unsigned long long tw = 0;
      const int se = EARLY ? (KCS < MS * ST ? KCS : MS * ST) : 0;  // EARLY: stages 0 .. MS*ST-1 already issued
      int slot = 0, r = EARLY ? 1 : 0;
      for (int s = se; s < KCS; s += MS) {
        const int n = (KCS - s < MS) ? KCS - s : MS;
        if (s >= MS * ST) {
          const unsigned long long t0 = INS ? clock64() : 0;
          rq_wait((SELF ? full : wempty) + 8 * slot, (r & 1) ^ 1);
          if (INS) tw += clock64() - t0;
        }
        rq_expect(full + 8 * slot, n * WB);
        if (HINT) rq_bulkh(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot, pol);
        else rq_bulk(wring + slot * WBS, src + (size_t)s * 12288, n * WB, full + 8 * slot);
        if (++slot == ST) { slot = 0; r++; }
      }
      if (SELF && !XON) for (int s = (KCS > MS * ST ? KCS - MS * ST : 0); s < KCS; s += MS) rq_wait(full + 8 * ((s / MS) % ST), ((s / MS) / ST) & 1);
      if (INS) { p.prof[cta * 32 + 9] = tw; p.prof[cta * 32 + 15] = rq_gt(); }
    } else if (warp == PW + 1 && lane == 0 && XON) {
      uint64_t pol = 0;
      if (HINT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
      unsigned long long tw = 0;
      const int se = EARLY ? (KCS < MS * ST ? KCS : MS * ST) : 0;  // EARLY: stages 0 .. MS*ST-1 already issued
      int slot = 0, r = EARLY ? 1 : 0;
      for (int s = se; s < KCS; s += MS) {
        const int n = (KCS - s < MS) ? KCS - s : MS;
        if (s >= MS * ST) {
          const unsigned long long t0 = INS ? clock64() : 0;
          rq_wait((SELF ? full : (MRG ? wempty : xempty)) + 8 * slot, (r & 1) ^ 1);
          if (INS) tw += clock64() - t0;
        }
        rq_expect(full + 8 * slot, n * XB);
        for (int j = 0; j < n; j++) {
          if (HINT) rq_tileh(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot, pol);
          else rq_tile(xring + slot * XBS + j * XB, &tx, (s0 + s + j) * 64, 0, full + 8 * slot);
        }
        if (++slot == ST) { slot = 0; r++; }
      }
      if (SELF) for (int s = (KCS > MS * ST ? KCS - MS * ST : 0); s < KCS; s += MS) rq_wait(full + 8 * ((s / MS) % ST), ((s / MS) / ST) & 1);
      if (INS) p.prof[cta * 32 + 10] = tw;
    } else if (ZI && warp >= PW + 2) {  // in-kernel zeroing: this CTA's 1/KS token slice of its row block's 128 out columns,
      // then a release increment of the block's counter; every reduce-add into the block first acquires counter == KS
      const int t = tid - (PW + 2) * 32, r0 = (int)((long long)ks * p.m / KS), r1 = (int)((long long)(ks + 1) * p.m / KS);
      for (int e = t; e < (r1 - r0) * (CW / 8); e += 64) {
        __nv_bfloat16* d = p.out + (size_t)(r0 + e / (CW / 8)) * p.N + cb + (e % (CW / 8)) * 8;
        asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "l"(d), "r"(0) : "memory");
      }
      asm volatile("fence.proxy.async.global;\n" ::: "memory");  // generic zero stores -> the TMA (async proxy) adds
      asm volatile("bar.sync 4, 64;\n" ::: "memory");
      if (t == 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(p.cnt + blockIdx.x) : "memory");
        // wait (off the critical path, while the mainloop runs) until every CTA of the block zeroed its slice; publish it
        // to the epilogue through a shared flag. Bounded: a non-co-resident grid traps instead of hanging.
        uint32_t c = 0;
        for (int it = 0; it < (1 << 22); it++) {
          asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(c) : "l"(p.cnt + blockIdx.x) : "memory");
          if ((int)c >= KS) break;
          __nanosleep(128);
        }
        if ((int)c < KS) asm volatile("trap;");  // not co-resident: fail loudly rather than reduce into unzeroed memory
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
        asm volatile("st.release.cta.shared.u32 [%0], 1;\n" :: "r"(zflag) : "memory");
        // the last of the block's KS pollers resets both counters for the next launch (the kernel boundary orders it)
        if (atomicAdd(p.cnt + gridDim.x + blockIdx.x, 1) == KS - 1) { p.cnt[blockIdx.x] = 0; p.cnt[gridDim.x + blockIdx.x] = 0; }
      }
      if (WK && warp == PW + 3) walk();
    } else if (WK && warp == PW + 3) {
      walk();
    }
    return;
  }
  // ---------------- math warpgroups: warp w of WG g decodes W rows 64g + 16w .. +15 of the block (= tile 4g + w = warp)
  if constexpr (MREG == 232) asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
  else if constexpr (MREG == 128) asm volatile("setmaxnreg.inc.sync.aligned.u32 128;\n");
  else asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\n");
  if (SELF || (HALF && warp >= 4)) return;
  const int g = warp >> 2, w = warp & 3;
  int ei = 0;
  uint32_t nx = __shfl_sync(0xffffffffu, ec, 0), nxs = nx >> 17;
  uint32_t Tb = p.Tb;
  asm volatile("" : "+r"(Tb));
  const uint32_t wl = wring + warp * 1536 + lane * 16;
  const uint64_t xd0 = rq_desc(xring);
  float D[ND];  // never zero-filled: scale-d 0 on the CTA's first k16 (a generic write would serialise the pipe, C7515)
  uint32_t A0[GS][16], A1[GS][16];
#pragma unroll
  for (int j = 0; j < GS; j++)
#pragma unroll
    for (int i = 0; i < 16; i++) A0[j][i] = A1[j][i] = 0u;
  uint4 Q[GS][3];
#pragma unroll
  for (int j = 0; j < GS; j++) Q[j][0] = Q[j][1] = Q[j][2] = make_uint4(0, 0, 0, 0);
  uint32_t sink = 0;
  unsigned long long pc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, tq = 0, tq0 = 0;
#define RQ_T0() do { if (INS) tq = clock64(); } while (0)
#define RQ_T1(i) do { if (INS) { const unsigned long long t_ = clock64(); pc[i] += t_ - tq; tq = t_; } } while (0)
  if (INS) { tq0 = clock64(); tq = tq0; }
  const unsigned long long gtl0 = INS ? rq_gt() : 0;
  unsigned long long gtw0 = 0;
  const int NGF = KCS / GS, NGT = (KCS + GS - 1) / GS;  // full rounds, all rounds
  // round G = stages GS*G .. GS*G + GS - 1 (the last round may be partial)
  auto ldr = [&](int G) {  // full waits, LDS of this warp's 48 B per lane per stage, W slots released
#pragma unroll
    for (int j = 0; j < GS; j++) {
      const int s = GS * G + j;
      if (s < KCS) {
        const int slot = RES ? 0 : (s / MS) % ST;
        if (!RES && (j % MS) == 0) rq_wait(full + 8 * slot, ((s / MS) / ST) & 1);
        if (PRB != 1 && PRB != 2) {
          const uint32_t a = wl + slot * WBS + (s % MS) * WB;
          Q[j][0] = rq_lds(a); Q[j][1] = rq_lds(a + 512); Q[j][2] = rq_lds(a + 1024);
        }
      }
    }
    RQ_T1(1);
    if (!RES && !MRG) {
      __syncwarp();
      if (lane == 0) {
#pragma unroll
        for (int j = 0; j < GS; j += MS) if (GS * G + j < KCS) rq_arrive(wempty + 8 * (((GS * G + j) / MS) % ST));
      }
    }
    RQ_T1(2);
  };
  auto xrel = [&](int G) {
    if (!RES) {
      __syncwarp();
      if (lane == 0) {
#pragma unroll
        for (int j = 0; j < GS; j += MS) if (GS * G + j < KCS) {
          const uint32_t b = (MRG ? wempty : xempty) + 8 * (((GS * G + j) / MS) % ST);
          if (RLAX) rq_arrive_r(b); else rq_arrive(b);
        }
      }
    }
    RQ_T1(7);
  };
  auto dec = [&](int G, int ns, uint32_t (&A)[GS][16]) {
    if (INS) {  // force the LDS results in: time the data wait separately from the decode ALU work
      uint32_t t = 0;
#pragma unroll
      for (int j = 0; j < GS; j++) t ^= Q[j][0].x ^ Q[j][0].w ^ Q[j][1].x ^ Q[j][1].w ^ Q[j][2].x ^ Q[j][2].w;
      asm volatile("" : "+r"(t));
      sink += t & 1;
      RQ_T1(4);
    }
#pragma unroll
    for (int j = 0; j < GS; j++) {
      if (j < ns) {
        if (PRB == 10) {
#pragma unroll
          for (int i = 0; i < 16; i++) A[j][i] = Tb + i * lane;
        } else {
          if constexpr (CURP) {
            uint32_t H[8];
            rq_hi8(Q[j][0], Q[j][1], Q[j][2], Tb, H);
            rq_fixp8(H, GS * G + j, E4, hs);
            rq_prmtA(Q[j][0], Q[j][1], H, A[j]);
          } else {
          const uint32_t* const tb = ptabp + ((((GS * G + j) / MS) % ST) * 8 + (warp & 7)) * C::PTW;
          const uint32_t ph = WK ? tb[0] : 0u, pw0 = WK ? tb[3 + lane * 2] : 0u, pw1 = WK ? tb[4 + lane * 2] : 0u;
          if (DILP) rq_unit_ilp(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);
          else rq_unit(Q[j][0], Q[j][1], Q[j][2], Tb, A[j]);
          if (WK) {
            if (__builtin_expect(ph != 0u, 0)) { rq_patch(A[j], pw0); rq_patch(A[j], pw1); }
          } else if constexpr (CUR && VASM) rq_fixw(A[j], GS * G + j, E4, hs);
          else if constexpr (CUR && VOTE) rq_fixv(A[j], GS * G + j, E4, hs);
          else if constexpr (CUR) rq_fixc(A[j], GS * G + j, E4, hs);
          else if (NOE) { } else if (FX2) rq_fix2(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);
          else if (WPF) rq_fixp(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);
          else rq_fix(A[j], GS * G + j, nx, nxs, ei, ec, el, lane);
          }
        }
      }
    }
    RQ_T1(3);
  };
  auto mma = [&](int G, auto NSC, uint32_t (&A)[GS][16]) {  // NSC: compile-time stage count of this round
    constexpr int NS = decltype(NSC)::value;
    rq_facc<ND>(D);
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#pragma unroll
    for (int j = 0; j < NS; j++) {
      const int s = GS * G + j;
      const uint64_t d = xd0 + (uint64_t)(((RES ? 0 : ((s / MS) % ST) * XBS + (s % MS) * XB)) >> 4);
#pragma unroll
      for (int q = 0; q < 4; q++) rq_wgmma<NT>(D, A[j] + 4 * q, d + 2 * q, (s | q) != 0);
    }
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    rq_facc<ND>(D);
    if (INS && G == 0) gtw0 = rq_gt();
    RQ_T1(5);
  };
  auto fa = [&](uint32_t (&A)[GS][16]) {
#pragma unroll
    for (int j = 0; j < GS; j++) rq_fa(A[j]);
  };
  if (PRB == 1 || PRB == 2 || PRB == 3) {
#pragma unroll 1
    for (int G = 0; G < NGT; G++) {
      ldr(G);
      if (PRB == 3) {
        dec(G, KCS - GS * G, A0);
#pragma unroll
        for (int j = 0; j < GS; j++)
#pragma unroll
          for (int i = 0; i < 16; i++) sink ^= A0[j][i];
      }
      if (PRB != 1) xrel(G);
    }
  } else if (PRB == 0 || PRB == 4 || RES) {
    // WM 0: dec(G) -> issue(G) -> LDS(G+1) -> wait_group 1 -> release x(G-1)  (decode on the wait->issue chain)
    // WM 1: issue(G) -> LDS(G+1) + dec(G+1) under wgmma(G) -> wait_group 0 -> release x(G) at once
    // WM 2: issue(G) -> LDS(G+1) + dec(G+1) -> wait_group 1 -> release x(G-1): the decode of the next round runs under
    //       the two queued groups; A triple-buffered (G-1 still in flight, G queued, G+1 being written)
    uint32_t A2[GS][16];
#pragma unroll
    for (int j = 0; j < GS; j++)
#pragma unroll
      for (int i = 0; i < 16; i++) A2[j][i] = 0u;
    auto round = [&](int G, auto NSC, uint32_t (&A)[GS][16], uint32_t (&An)[GS][16], uint32_t (&Ap)[GS][16]) {
      if (WM == 0) {
        dec(G, decltype(NSC)::value, A);
        mma(G, NSC, A);
        if (G + 1 < NGT) ldr(G + 1);
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fa(Ap);
        RQ_T1(6);
        if (G > 0) xrel(G - 1);
      } else if (WM == 1) {
        mma(G, NSC, A);
        if (G + 1 < NGT) { ldr(G + 1); dec(G + 1, KCS - GS * (G + 1), An); }
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
        fa(A);
        RQ_T1(6);
        xrel(G);
      } else {
        mma(G, NSC, A);
        if (G + 1 < NGT) { ldr(G + 1); dec(G + 1, KCS - GS * (G + 1), An); }
        asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
        fa(Ap);
        RQ_T1(6);
        if (G > 0) xrel(G - 1);
      }
    };
    using FULLR = std::integral_constant<int, GS>;
    using ONER = std::integral_constant<int, 1>;
    ldr(0);
    if (WM != 0) dec(0, GS, A0);
    int G = 0;
    if (WM == 2) {  // buffer of round G = G % 3; host guarantees KCS >= GS
      round(0, FULLR{}, A0, A1, A2);
      G = 1;
#pragma unroll 1
      for (; G + 2 < NGF; G += 3) { round(G, FULLR{}, A1, A2, A0); round(G + 1, FULLR{}, A2, A0, A1); round(G + 2, FULLR{}, A0, A1, A2); }
      if (G < NGF) { round(G, FULLR{}, A1, A2, A0); G++; }
      if (G < NGF) { round(G, FULLR{}, A2, A0, A1); G++; }
      if (GS > 1 && NGT > NGF) {
        const int b = G % 3;
        if (b == 0) round(G, ONER{}, A0, A1, A2);
        else if (b == 1) round(G, ONER{}, A1, A2, A0);
        else round(G, ONER{}, A2, A0, A1);
        G++;
      }
    } else {
      round(0, FULLR{}, A0, A1, A1);
      G = 1;
#pragma unroll 1
      for (; G + 1 < NGF; G += 2) { round(G, FULLR{}, A1, A0, A0); round(G + 1, FULLR{}, A0, A1, A1); }
      if (G < NGF) { round(G, FULLR{}, A1, A0, A0); G++; }
      if (GS > 1 && NGT > NGF) {  // partial last round (KCS % GS stages; GS = 2: one stage), buffer parity by G
        if (G & 1) round(G, ONER{}, A1, A0, A0);
        else round(G, ONER{}, A0, A1, A1);
        G++;
      }
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    rq_facc<ND>(D);
    fa(A0); fa(A1); fa(A2);
    if (WM != 1) xrel(NGT - 1);
  }
  if (INS) pc[0] = clock64() - tq0;
  const unsigned long long gtl1 = INS ? rq_gt() : 0;
  RQ_T0();
  if (PRB == 0 || PRB == 7) {  // ---------------- epilogue: stmatrix.trans -> SW128 slab [NT tok][64 n] -> TMA reduce-add
    if (PRB == 7) {
#pragma unroll
      for (int i = 0; i < ND; i++) D[i] = (float)((i + tid) & 7) * 0.125f;
    }
    if constexpr (FL & 65536) {
    const unsigned long long ce0 = INS ? clock64() : 0;
    unsigned long long ce[5] = {0, 0, 0, 0, 0};
    asm volatile("bar.sync 1, %0;\n" :: "r"(NW * 32) : "memory");  // both WGs retired every wgmma: the x ring is free
    if (INS) ce[0] = clock64() - ce0;
    const uint32_t slab = xring + g * XB;
    const int j = lane >> 3, rr = lane & 7;
    // rs128b FL bit 16 (EH): two token halves per warpgroup slab, the first half's reduce-add issued before the second
    // half's stmatrix (the TMA read of half 0 overlaps the stmatrix of half 1); the out map's box is NT / 2 tokens.
    // FL bit 17 (EP): the issuing thread polls the zero flag before its stmatrix instead of after the slab barrier.
    constexpr bool EH = (FL & 65536) != 0, EP = false;  // EH only: historical EP is deliberately unported
    const bool issuer = (w == 0 && lane == 0);
    auto zpoll = [&]() {
      if (ZI) {  // the block's zeroing is complete (flag set by warp 10 long before; bounded spin, trap on timeout)
        uint32_t f = 0;
        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
        if (!f) asm volatile("trap;");
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
      }
    };
    if (EP && issuer) zpoll();
    auto stsm = [&](int pp) {
      const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;
      const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
      const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);
      const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    };
    auto issue = [&](int tok0, uint32_t src) {
      if (FL & 4) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                               :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(tok0), "r"(src) : "memory");
      else if (!(FL & 8)) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                                       :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(tok0), "r"(src) : "memory");
    };
    if (EH) {
#pragma unroll
      for (int pp = 0; pp < NT / 32; pp++) stsm(pp);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (issuer) {
        if (!EP) zpoll();
        issue(0, slab);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      }
#pragma unroll
      for (int pp = NT / 32; pp < NT / 16; pp++) stsm(pp);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (INS) ce[1] = clock64() - ce0;
      if (issuer) {
        if (INS) ce[2] = clock64() - ce0;
        issue(NT / 2, slab + (NT / 2) * 128);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        if (INS) ce[3] = clock64() - ce0;
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        if (INS) ce[4] = clock64() - ce0;
      }
    } else {
#pragma unroll
      for (int pp = 0; pp < NT / 16; pp++) stsm(pp);
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (INS) ce[1] = clock64() - ce0;
      if (issuer) {
        if (!EP) zpoll();
        if (INS) ce[2] = clock64() - ce0;
        issue(0, slab);
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        if (INS) ce[3] = clock64() - ce0;
        asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        if (INS) ce[4] = clock64() - ce0;
      }
    }
    RQ_T1(8);
    if (INS && g == 0 && w == 0 && lane == 0) {
#pragma unroll
      for (int i = 0; i < 5; i++) p.prof[cta * 32 + 26 + i] = ce[i];
    }
    } else {
    const unsigned long long ce0 = INS ? clock64() : 0;
    unsigned long long ce[5] = {0, 0, 0, 0, 0};
    asm volatile("bar.sync 1, %0;\n" :: "r"(NW * 32) : "memory");  // both WGs retired every wgmma: the x ring is free
    if (INS) ce[0] = clock64() - ce0;
    const uint32_t slab = xring + g * XB;
    const int j = lane >> 3, rr = lane & 7;
#pragma unroll
    for (int pp = 0; pp < NT / 16; pp++) {
      const int i0 = 2 * pp, i = i0 + (j >> 1), ch = 2 * w + (j & 1), tok = 8 * i + rr;
      const uint32_t a = slab + tok * 128 + ((ch ^ rr) << 4);
      const uint32_t r0 = rq_pk(D[4 * i0], D[4 * i0 + 1]), r1 = rq_pk(D[4 * i0 + 2], D[4 * i0 + 3]);
      const uint32_t r2 = rq_pk(D[4 * i0 + 4], D[4 * i0 + 5]), r3 = rq_pk(D[4 * i0 + 6], D[4 * i0 + 7]);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
    if (INS) ce[1] = clock64() - ce0;
    if (w == 0 && lane == 0) {
      if (ZI) {  // the block's zeroing is complete (flag set by warp 10 long before; bounded spin, trap on timeout)
        uint32_t f = 0;
        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag) : "memory");
        if (!f) asm volatile("trap;");
        if (!EFENCE) asm volatile("fence.proxy.async.global;\n" ::: "memory");
      }
      if (INS) ce[2] = clock64() - ce0;
      if (FL & 4) asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n"
                               :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");
      else if (!(FL & 8)) asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
                                       :: "l"((unsigned long long)&to), "r"(cb + 64 * g), "r"(0), "r"(slab) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if (INS) ce[3] = clock64() - ce0;
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      if (INS) ce[4] = clock64() - ce0;
    }
    RQ_T1(8);
    if (INS && g == 0 && w == 0 && lane == 0) {
#pragma unroll
      for (int i = 0; i < 5; i++) p.prof[cta * 32 + 26 + i] = ce[i];
    }
    }
  } else {
    if (sink == 0x9e3779b9u || D[0] == 1.2345f) p.sink[0] = sink;
  }
  if (INS && w == 0 && lane == 0) {
#pragma unroll
    for (int i = 0; i < 9; i++) p.prof[cta * 32 + 16 * g + i] = pc[i];
    if (g == 0) { p.prof[cta * 32 + 11] = gt0; p.prof[cta * 32 + 12] = gtl0; p.prof[cta * 32 + 13] = gtl1; p.prof[cta * 32 + 14] = rq_gt(); p.prof[cta * 32 + 25] = gtw0; }
  }
#undef RQ_T0
#undef RQ_T1
#endif
}

typedef CUresult (*RqEnc)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                          const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                          CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static_assert(sizeof(CUtensorMap) == sizeof(RqTmap), "CUtensorMap size");
// 2D bf16 map: dims {inner, outer}, box {64, box_outer}, 128B swizzle; out-of-range rows read as 0 and are not written
static int rq_map(RqTmap* tm, const void* ptr, int64_t inner, int64_t outer, int box_outer) {
  static RqEnc enc = nullptr;
  if (!enc) {
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess || !fn) { cudaGetLastError(); return -20; }
    enc = (RqEnc)fn;
  }
  if (((uintptr_t)ptr) % 16 || (inner * 2) % 16 || box_outer < 1 || box_outer > 256) return -21;
  cuuint64_t dims[2] = {(cuuint64_t)inner, (cuuint64_t)outer};
  cuuint64_t strides[1] = {(cuuint64_t)inner * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)box_outer};
  cuuint32_t estr[2] = {1, 1};
  return enc((CUtensorMap*)tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : -22;
}
template <int NT, int ST, int GS, int PRB, int WM, int INS, int FL, int MS>
static int rq_go(RqP& p, torch::Tensor x, torch::Tensor out, int KS, int info) {
  using C = RqC<NT, ST, GS, PRB, WM, INS, FL, MS>;
  auto k = rq<NT, ST, GS, PRB, WM, INS, FL, MS>;
  if (info) {
    cudaFuncAttributes a;
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { cudaGetLastError(); return -1; }
    if (info == 4) {  // wf_rq32b: CTAs per SM at this launch geometry (regs + smem)
      int nb = 0;
      cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
      if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, (FL & 1024) ? 256 : 384, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -1; }
      return nb;
    }
    return info == 1 ? a.numRegs : info == 2 ? (int)a.localSizeBytes : C::SMEM;
  }
  if (p.m < 1 || p.m > NT || KS < 1 || p.KC / KS < GS || KS > 64) return -4;
  if constexpr (NT == 32 && (ST == 4 || ST == 5) && FL == 52) {
    if (p.m != 32 || p.N != 8192 || p.K != 1024 || p.KC != 16 || KS != 1 || p.walias != 0) return -45;
  }
  if (p.ncnt < 2 * p.NB * ((FL & 16) ? 2 : 1)) return -5;
  RqTmap tx, to;
  int r = rq_map(&tx, x.data_ptr(), p.K, p.m, NT);
  if (r) return r;
  r = rq_map(&to, out.data_ptr(), p.N, p.m, (FL & 65536) ? NT / 2 : NT);
  if (r) return r;
  static bool once = false;
  if (!once) {
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -6; }
    once = true;
  }
  // kt1: programmatic launch only for the full kernel without EARLY (EARLY issues x tiles before the CTA barrier)
  p.pdl = (p.pdl && PRB == 0 && !(FL & 32)) ? 1 : 0;
  if (p.pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(p.NB * ((FL & 16) ? 2 : 1), KS);
    cfg.blockDim = dim3((FL & 1024) ? 256 : 384);
    cfg.dynamicSmemBytes = C::SMEM;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, k, p, tx, to);
  } else {
    k<<<dim3(p.NB * ((FL & 16) ? 2 : 1), KS), dim3((FL & 1024) ? 256 : 384), C::SMEM, at::cuda::getCurrentCUDAStream()>>>(p, tx, to);
  }
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : (int)e;
}
int64_t rqrun(int64_t v, torch::Tensor W, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor esc2, torch::Tensor cnt, int64_t KS,
              int64_t Tb, int64_t walias, torch::Tensor prof, torch::Tensor sink, int64_t info, int64_t pdl) {
  RqP p = {};
  if (!info) {
    if (W.dim() != 4 || W.size(2) != 8 || W.size(3) != 1536 || x.dim() != 2 || out.dim() != 2 || x.size(0) != out.size(0)) return -10;
    if (x.size(1) != W.size(1) * 64 || out.size(1) != W.size(0) * 128 || x.scalar_type() != torch::kBFloat16 || out.scalar_type() != torch::kBFloat16) return -11;
    const int64_t nl = KS * W.size(0) * 8;
    if (esc.numel() < nl * 32 + 32 || (esc.numel() - 32) % nl || sink.numel() < 1) return -12;
    if (cnt.numel() < 2 * W.size(0) || cnt.scalar_type() != torch::kInt32) return -13;
    p.ncnt = (int)cnt.numel();
    if (esc2.numel() && esc2.numel() < nl * 128) return -14;
    p.W = (const uint8_t*)W.data_ptr(); p.esc = (const uint32_t*)esc.data_ptr(); p.ecap = (int)((esc.numel() - 32) / nl);
    p.esc2 = esc2.numel() ? (const uint32_t*)esc2.data_ptr() : nullptr;
    p.out = (__nv_bfloat16*)out.data_ptr(); p.cnt = cnt.data_ptr<int>();
    p.prof = prof.numel() >= 2 * KS * W.size(0) * 32 ? (unsigned long long*)prof.data_ptr() : nullptr;
    p.sink = (uint32_t*)sink.data_ptr();
    p.m = (int)x.size(0); p.K = (int)x.size(1); p.N = (int)out.size(1); p.KC = (int)W.size(1); p.NB = (int)W.size(0);
    p.walias = (int)walias; p.Tb = (uint32_t)(Tb & 0xffffffff); p.pdl = (int)pdl;
  }
  switch (v) {
@@CASES@@
  }
  return -2;
}
"""
	def _rqwg(n):
		nd = n // 2
		d = ", ".join("%%%d" % i for i in range(nd))
		a = ", ".join("%%%d" % (nd + i) for i in range(4))
		outs = ", ".join('"+f"(D[%d])' % i for i in range(nd))
		return (("template <> __device__ __forceinline__ void rq_wgmma<%d>(float (&D)[%d], const uint32_t* a, uint64_t desc, int scd) {\n"
				 "  asm volatile(\"{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"
				 "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%s}, %%%d, p, 1, 1, 0;\\n}\\n\"\n"
				 "    : %s\n    : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"l\"(desc), \"r\"(scd));\n}\n")
				% (n, nd, nd + 5, n, d, a, nd + 4, outs))
	def _rqss(n):
		nd = n // 2
		d = ", ".join("%%%d" % i for i in range(nd))
		outs = ", ".join('"+f"(D[%d])' % i for i in range(nd))
		return (("template <> __device__ __forceinline__ void rq_wgss<%d>(float (&D)[%d], uint64_t da, uint64_t db, int scd) {\n"
				 "  asm volatile(\"{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"
				 "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, %%%d, %%%d, p, 1, 1, 0, 0;\\n}\\n\"\n"
				 "    : %s\n    : \"l\"(da), \"l\"(db), \"r\"(scd));\n}\n")
				% (n, nd, nd + 2, n, d, nd, nd + 1, outs))
	def _rqsrc(vs):
		cases = "\n".join("    case %d: return rq_go<%s>(p, x, out, (int)KS, (int)info);" % (i, ", ".join(str(a) for a in v[1:8] + (RQMS.get(v[0], 1),)))
						  for i, v in enumerate(vs))
		return RQCU.replace("@@WGMMA@@", _rqwg(16) + _rqwg(32) + _rqwg(128) + _rqwg(256) + _rqss(128) + _rqss(256)).replace("@@CASES@@", cases)
	RQFLAGS = ["-gencode=arch=compute_90a,code=sm_90a", "-O3", "-DNDEBUG", "--expt-relaxed-constexpr"]
	_rqmod = [None, None]
	def _rqext(vs=None, verbose=False, slot=None):
		vs = RQV if vs is None else vs
		src = _rqsrc(vs)
		slot = _rqmod if slot is None else slot
		if slot[0] is None or slot[1] != src:
			import os
			tag = ("rq128_%x" if slot is _rqmod else "rq32_%x") % (hash(src) & 0xffffffff)
			flags = RQFLAGS + (["-Xptxas=-v"] if verbose else [])
			slot[0] = load_inline((tag + ("v" if verbose else "") + "_S2r") + "_S2r", cpp_sources="int64_t rqrun(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, torch::Tensor, torch::Tensor, int64_t, int64_t);",
									cuda_sources=src, functions=["rqrun"], extra_cuda_cflags=flags, verbose=verbose)
			slot[1] = src
		return slot[0]
	def _pack_nat(w):
		N, K = w.shape
		W = w.view(N // 16, 2, 8, K // 64, 4, 2, 4, 2)
		return W.permute(0, 3, 4, 2, 6, 5, 1, 7).reshape(N // 16, K // 64, 4, 32, 8).contiguous()
	def _rqpack(w):
		N, K = w.shape
		c = _c12(_pack_nat(w), 1)
		if c is None or N % 128:
			return None
		data, tab, esc = c
		T, KC = data.shape[:2]
		lay = data.reshape(N // 128, 8, KC, 1536).permute(0, 2, 1, 3).contiguous()
		return lay, tab, esc
	def _rqunpack(lay, tab, esc, N, K):
		NB, KC = lay.shape[:2]
		data = lay.permute(0, 2, 1, 3).reshape(NB * 8, KC, 3, 32, 16)
		v = _unc12(data, tab, esc, 1)
		W = v.view(N // 16, K // 64, 4, 8, 4, 2, 2, 2)
		return W.permute(0, 6, 3, 1, 2, 5, 4, 7).reshape(N, K)
	def _rqesc(esc6, NB, KC, KS, dev):
		G = KS * NB * 8
		if len(esc6):
			tile, ch, q, ln, v, xr = [t.long() for t in esc6.t()]
			nb, wt = tile // 8, tile % 8
			s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
			ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
			u = ch - s0[ks]
			ent = (u << 17) | (ln << 12) | ((q * 4 + v // 2) << 8) | ((v % 2) << 7) | xr
			gw = (ks * NB + nb) * 8 + wt
			o = torch.argsort(gw * 65536 + u)
			gw, ent = gw[o], ent[o]
			rank = torch.arange(len(gw), device=dev) - torch.searchsorted(gw, gw)
			cap = (int(torch.bincount(gw, minlength=G).max()) + 1 + 31) // 32 * 32
		else:
			cap = 32
		arr = torch.full((G * cap + 32,), 0xffffffff, dtype=torch.long, device=dev)
		if len(esc6):
			arr[gw * cap + rank] = ent
		arr = torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int()
		return arr.contiguous(), torch.zeros(1, dtype=torch.int32, device=dev)
	def _rqesc2(esc6, NB, KC, KS, dev, CAPT=4):
		G = KS * NB * 8
		if not len(esc6):
			return torch.full((G * 32 * CAPT,), 0xffffffff, dtype=torch.int32, device=dev), 0
		tile, ch, q, ln, v, xr = [t.long() for t in esc6.t()]
		nb, wt = tile // 8, tile % 8
		s0 = torch.arange(KS + 1, device=dev, dtype=torch.long) * KC // KS
		ks = torch.searchsorted(s0, ch.contiguous(), right=True) - 1
		u = ch - s0[ks]
		ent = (u << 17) | (ln << 12) | ((q * 4 + v // 2) << 8) | ((v % 2) << 7) | xr
		slot = ((ks * NB + nb) * 8 + wt) * 32 + ln
		o = torch.argsort(slot * 65536 + u)
		slot, ent = slot[o], ent[o]
		rank = torch.arange(len(slot), device=dev) - torch.searchsorted(slot, slot)
		mx = int(rank.max()) + 1
		if mx > CAPT:
			return None, mx
		arr = torch.full((G * 32 * CAPT,), 0xffffffff, dtype=torch.long, device=dev)
		arr[slot * CAPT + rank] = ent
		return torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int().contiguous(), mx
	RQKS = {"pooler": 4, "unpooler": 2, "o": 2, "qkv_gate": 7}
	RQPROD = ["s4s5hze", "d2s5hze", "d2s6hze", "d2s5hzem2", "s4s5hzeEH", "n256s5m1hzmEH", "n256s5m1hzm",
			  "d2s5hzwP", "s4s5hzw"]
	RQKSV = {"h128s8e": 1, "h128s6e": 1, "h128s10e": 1, "h128s8em1": 1, "h128s8eg2": 1, "h128s10eg2": 1}
	RQBAKE_L = {
		("unpooler", 128): ["d2s5hze", "d2s5hzwP", "s4s5hzw", "s4s5hzeEH", "s4s5hze", "d2s6hze"],
		("pooler", 128): ["d2s5hze", "d2s5hzwP", "s4s5hzw", "s4s5hzeEH", "d2s6hze"],
		("qkv_gate", 128): ["d2s5hze", "d2s5hzwP", "s4s5hzw", "s4s5hzeEH", "d2s6hze"],
		("qkv_gate", 256): ["n256s5m1hzmEH", "n256s5m1hzm"],
		("pooler", 256): ["n256s5m1hzmEH", "n256s5m1hzm"],
	}
	RQBAKE = {128: [], 256: []}
	RQLAYERS = ("qkv_gate", "unpooler")
	_rqthr = []
	def _rqstart(prod=None, slot=None, thr=None, tag="rq"):
		import threading
		prod = RQPROD if prod is None else prod
		thr = _rqthr if thr is None else thr

		def build():
			try:
				_rqext([RQV[RQI[nm]] for nm in prod], slot=slot)
				thr.append("ok")
				thr.append(time.time() - _T0)
			except Exception as error:
				thr.append("failed: %s" % (str(error).splitlines()[-1][:200] if str(error) else type(error).__name__))
		t = threading.Thread(target=build, daemon=True)
		t.start()
		print("PREP %s thread started at %.0fs" % (tag, time.time() - _T0), flush=True)
		return t
	def _rqcall(st, p, x, out):
		e2 = p.get("esc2")
		if e2 is None:
			e2 = st.get("rq_e2e")
			if e2 is None:
				e2 = st["rq_e2e"] = torch.empty(0, dtype=torch.int32, device=x.device)
		return p.get("mod", _rqmod[0]).rqrun(p["i"], p["lay"], x, out, p["esc"], e2, p["cnt"], p["KS"], p["tab"], 0, st["rq_e"], st["rq_sink"], 0, _KT1_RQPDL_NOW[0])
	def _rqval(fn, w, m, n, gen, tol):
		K = w.shape[1]
		out = torch.empty((m, n), dtype=torch.bfloat16, device=w.device)
		exact = w[:n].t()
		if K not in _EYE:
			_EYE[K] = torch.eye(K, dtype=torch.bfloat16, device=w.device) * 8.0
		eye = _EYE[K]
		for start in range(0, K, m):
			x = eye[start:start + m]
			if x.shape[0] < m:
				x = torch.cat((x, torch.zeros((m - x.shape[0], K), dtype=x.dtype, device=x.device)))
			if fn(x.contiguous(), out) != 0:
				return False, "launch error"
			got = out[: min(m, K - start)]
			want = exact[start:start + got.shape[0]] * 8.0
			if not torch.isfinite(got).all() or not torch.equal(got.float(), want.float()):
				return False, "one-hot mismatch at column %d" % start
		for dist in (1.0, 30.0):
			x = torch.randn((m, K), generator=gen, device=w.device)
			if dist != 1.0:
				x[:, torch.randperm(K, generator=gen, device=w.device)[: K // 100]] *= dist
			x = x.to(torch.bfloat16)
			o = torch.empty((m, n), dtype=torch.bfloat16, device=w.device)
			fn(x, o)
			ref = x.double() @ w[:n].double().t()
			err = float((o.double() - ref).norm() / ref.norm())
			row = float(((o.double() - ref).norm(dim=-1) / ref.norm(dim=-1).clamp(min=1e-30)).max())
			if not (err <= tol and row <= 5 * tol and torch.isfinite(o).all()):
				return False, "random rel L2 %.2e row %.2e > %.0e" % (err, row, tol)
		return True, "ok %.1e" % err
	def _rqbake(st, thr):
		st["rq"] = {}
		if time.time() - _T0 > PREPARE_BUDGET_S - 45:
			print("BAKE rq skipped-budget %.0fs" % (time.time() - _T0), flush=True)
			return
		thr.join(timeout=max(1.0, PREPARE_BUDGET_S - 45 - (time.time() - _T0)))
		if not _rqthr or _rqthr[0] != "ok" or _rqmod[0] is None:
			print("BAKE rq build %s" % (_rqthr[0] if _rqthr else "not finished"), flush=True)
			return
		print("PREP rq thread ready at %.0fs (bake starts at %.0fs)" % (_rqthr[1], time.time() - _T0), flush=True)
		names = [v[0] for v in [RQV[RQI[nm]] for nm in RQPROD]]
		dev = st["pooler_raw"].device
		st["rq_e"] = torch.empty(0, dtype=torch.int64, device=dev)
		st["rq_sink"] = torch.zeros(4, dtype=torch.int32, device=dev)
		flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
		sink = torch.empty((), dtype=torch.float32, device=dev)
		gen = torch.Generator(device=dev).manual_seed(12828)
		for layer in RQLAYERS:
			if time.time() - _T0 > PREPARE_BUDGET_S - 30:
				print("BAKE rq %s skipped-budget" % layer, flush=True)
				continue
			w = st[layer + "_raw"]
			n, K = w.shape
			xs, r6a = {}, {}
			for m in (128, 256):
				xs[m] = torch.randn((m, K), generator=gen, device=dev).to(torch.bfloat16)
				o6 = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
				r6a[m] = _time_us(lambda xx, oo: _r6(xx, layer, n, st), xs[m], o6, flush, sink)
			pk = _rqpack(w)
			if pk is None or not torch.equal(_rqunpack(*pk, n, K), w.view(torch.int16).int() & 0xffff):
				print("BAKE rq %s pack not exact" % layer, flush=True)
				continue
			lay, tab, esc6 = pk
			st.setdefault("rq_pk", {})[layer] = pk
			KS = RQKS[layer]
			_bl = RQBAKE_L.get((layer, 128), RQBAKE[128]) + RQBAKE_L.get((layer, 256), RQBAKE[256])
			ESC = {}
			for _kk in sorted(set([KS] + [RQKSV.get(nm, KS) for nm in _bl])):
				ESC[_kk] = _rqesc(esc6, lay.shape[0], lay.shape[1], _kk, dev)[0]
			esc = ESC[KS]
			esc2, mx2 = _rqesc2(esc6, lay.shape[0], lay.shape[1], KS, dev)
			print("BAKE rq %s esc2 slots max=%d %s" % (layer, mx2, "ok" if esc2 is not None else "OVERFLOW"), flush=True)
			cnt = torch.zeros(8 * lay.shape[0], dtype=torch.int32, device=dev)
			_time_us(lambda xx, oo: _r6(xx, layer, n, st), xs[128], torch.empty((128, n), dtype=torch.bfloat16, device=dev), flush, sink, it=7)
			keep = False
			for m in (128, 256):
				x = xs[m]
				out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
				r6 = lambda xx, oo: _r6(xx, layer, n, st)
				r6med = _time_us(r6, x, out, flush, sink)
				print("BAKE %s m=%d r6 %.2f at %.0fs" % (layer, m, r6med, time.time() - _T0), flush=True)

				def _try(nm):
					ksv = RQKSV.get(nm, KS)
					if esc2 is None and RQI[nm] in RQCUR:
						return None
					p = {"i": names.index(nm), "lay": lay, "esc": ESC[ksv], "esc2": esc2, "cnt": cnt, "KS": ksv, "tab": tab, "n": n}
					fn = lambda xx, oo, p=p: _rqcall(st, p, xx, oo)
					try:
						r = fn(x, out)
						torch.cuda.synchronize()
						if r != 0:
							print("BAKE %s m=%d rq:%s ERROR launch %d" % (layer, m, nm, r), flush=True)
							return None
						ok, msg = _rqval(fn, w, m, n, gen, RQTOL[KS])
						torch.cuda.synchronize()
						if int(cnt.abs().sum()):
							cnt.zero_()
							ok, msg = False, "counters not reset"
						if not ok:
							print("BAKE %s m=%d rq:%s INVALID %s" % (layer, m, nm, msg), flush=True)
							return None
					except Exception as error:
						print("BAKE %s m=%d rq:%s ERROR %s" % (layer, m, nm, str(error).splitlines()[-1][:160]), flush=True)
						return None
					return fn, p

				names_m = RQBAKE_L.get((layer, m), RQBAKE[m])
				pv = names_m[0] if names_m else None
				refn, refp, refmed, reffn = "r6", None, r6med, r6
				cands, done = [], set()
				if pv is not None:
					done.add(pv)
					got = _try(pv)
					if got is not None:
						fn, p = got
						us = _time_us(fn, x, out, flush, sink, base=r6)
						print("BAKE %s m=%d rq:%s %.2f (ratio %.4f vs r6 %.2f) at %.0fs"
							  % (layer, m, pv, us, _LAST[0][0], r6med, time.time() - _T0), flush=True)
						rn, rm, isp = _refsel("rq:" + pv, us, "r6", r6med, RWIN128)
						if isp:
							refn, refp, refmed, reffn = rn, p, rm, fn
						else:
							cands.append(("rq:" + pv, p, _LAST[0][0]))
				for nm in names_m:
					if nm in done:
						continue
					if time.time() - _T0 > PREPARE_BUDGET_S - 30:
						print("BAKE %s m=%d rq:%s skipped-budget %.0fs" % (layer, m, nm, time.time() - _T0), flush=True)
						continue
					got = _try(nm)
					if got is None:
						continue
					fn, p = got
					us = _time_us(fn, x, out, flush, sink, base=reffn)
					print("BAKE %s m=%d rq:%s %.2f (ratio %.4f vs %s %.2f) at %.0fs"
						  % (layer, m, nm, us, _LAST[0][0], refn, refmed, time.time() - _T0), flush=True)
					cands.append(("rq:" + nm, p, _LAST[0][0]))
				best = _pickrule((refn, refp, refmed), cands, MARGIN_RQ128)
				if best[1] is not None:
					st["rq"][(layer, m)] = best[1]
					keep = True
				print("PICK %s m=%d %s %.2f (ref %s %.2f)" % (layer, m, best[0], best[2], refn, refmed), flush=True)
				_fo = RQPICK128.get((layer, m))
				if _fo is not None:
					for _t, _p, _r in cands:
						if _t == "rq:" + _fo:
							st["rq"][(layer, m)] = _p
							print("PICK %s m=%d rq:%s (forced: cursor + short apply, resident -0.26/-0.13/-0.32 us, bake ratio %.4f)"
								  % (layer, m, _fo, _r), flush=True)
							break
			if not keep:
				del lay, esc, cnt
		torch.cuda.synchronize()
	def _r6(x, layer, n, state):
		return x @ state[layer + "_raw"][:n].T


	return dict(locals())


import time as _rq_time
_CHEN = _make_chen()
_RQ_NAMES = {"qkv_gate": "qkv", "unpooler": "un"}
_rq_prior_prepare = prepare


def _flushthr_build(t0):
	try:
		_CHEN["_flushext"]()
		print(f"[flushthr] pw57_flush ready at {_rq_time.time() - t0:.0f}s", flush=True)
	except Exception as ex:
		print(f"[flushthr] build failed: {ex!r}"[:200], flush=True)


def prepare(weights):
	t0 = _rq_time.time()
	thr = None
	try:
		thr = _CHEN["_rqstart"]()
	except Exception as ex:
		print(f"[rq] start failed: {ex!r}"[:200], flush=True)
	fthr = threading.Thread(target=_flushthr_build, args=(t0,), daemon=True)
	fthr.start()
	st = _rq_prior_prepare(weights)
	print(f"[rq] layer prepare done at {_rq_time.time() - t0:.0f}s", flush=True)
	st["chen_rq"] = {}
	if thr is None:
		return st
	try:
		cs = {"gv": {}, "lt": {}, "pooler_raw": weights["pooler"], "qkv_gate_raw": weights["qkv_gate"],
			  "unpooler_raw": weights["unpooler"]}
		fthr.join()
		_CHEN["_flushext"]()
		_CHEN["_flush_validate"]()
		_CHEN["_fixed_cost"]()
		_CHEN["_rqbake"](cs, thr)
		for (lay, m), p in cs.get("rq", {}).items():
			if (_RQ_NAMES[lay], m) in RQ_USE:
				st["chen_rq"][(_RQ_NAMES[lay], m)] = p
		st["chen_st"] = {"rq_e": cs["rq_e"], "rq_sink": cs["rq_sink"]}
		_rq_validate_ranges(st, weights)
		print(f"[rq] picks {sorted(st['chen_rq'])} (baked {sorted(cs.get('rq', {}))}) at {_rq_time.time() - t0:.0f}s", flush=True)
	except Exception as ex:
		st["chen_rq"] = {}
		print(f"[rq] bake failed: {str(ex).splitlines()[-1][:200] if str(ex) else repr(ex)}", flush=True)
	torch.cuda.synchronize()
	return st


RQ_USE = {('un', 128), ('qkv', 256), ('qkv', 128)}


_RQ_RANGE_M = {128: (33, 64, 100, 120, 127), 256: (129, 136, 200, 248, 255)}


def _rq_validate_ranges(st, weights):
	gen = torch.Generator(device="cuda").manual_seed(4729)
	for (nm, cm), p in st["chen_rq"].items():
		w = weights[{"qkv": "qkv_gate", "un": "unpooler"}[nm]]
		fn = lambda xx, oo, p=p: _CHEN["_rqcall"](st["chen_st"], p, xx, oo)
		ok, msg = True, ""
		for m in _RQ_RANGE_M.get(cm, ()):
			try:
				ok, msg = _CHEN["_rqval"](fn, w, m, p["n"], gen, _CHEN["RQTOL"][p["KS"]])
			except Exception as ex:
				ok, msg = False, repr(ex)[:120]
			if not ok:
				msg = f"m={m}: {msg}"
				break
		p["ranged"] = bool(ok)
		print(f"[rq] {nm} m{cm} class range {'ok' if ok else 'OFF'} ({msg})", flush=True)
	torch.cuda.synchronize()


def _rq_gemm(state, name, x, T):
	tc = _bucket(T)
	p = state.get("chen_rq", {}).get((name, tc)) if (state is not None and 32 < T <= tc) else None
	if p is None or (T != tc and not p.get("ranged")):
		return None
	out = torch.empty((T, p["n"]), dtype=torch.bfloat16, device=x.device)
	if _CHEN["_rqcall"](state["chen_st"], p, x.contiguous(), out) != 0:
		return None
	return out



_kee1_kernel_fn = kernel_fn


def kernel_fn(data, state):
	torch.cuda.set_device(data["attn_input"].device)
	return _kee1_kernel_fn(data, state)


_KC1_KEEP = (0.96, 0.4)
_KC1_END_S = 250.0


def _kc1_heur(lt, lay):
	lib = lt.lib
	if getattr(lt, "kc1_pref", None) is None:
		lib.cublasLtMatmulPreferenceCreate.argtypes = [_C.POINTER(_GP)]
		lib.cublasLtMatmulPreferenceSetAttribute.argtypes = [_GP, _GI, _GP, _GSZ]
		lib.cublasLtMatmulAlgoGetHeuristic.argtypes = [_GP] * 7 + [_GI, _C.POINTER(_GraftHeur), _C.POINTER(_GI)]
		pref, ws = _GP(), _C.c_uint64(lt.workspace.numel())
		lt.call("cublasLtMatmulPreferenceCreate", _C.byref(pref))
		lt.call("cublasLtMatmulPreferenceSetAttribute", pref, 1, _C.byref(ws), _C.sizeof(ws))
		lt.kc1_pref = pref
	res, cnt = _GraftHeur(), _GI(0)
	code = lib.cublasLtMatmulAlgoGetHeuristic(lt.handle, lt.desc, *lay, lay[2], lt.kc1_pref, 1, _C.byref(res),
											  _C.byref(cnt))
	if code or cnt.value < 1 or res.state or res.workspaceSize > lt.workspace.numel():
		return None
	return _GraftAlgo((_C.c_uint64 * 8)(*res.algo.data))


_kc1_prior_rq_gemm = _rq_gemm


def _rq_gemm(state, name, x, T):
	plan = state.get("graft_lt", {}).get((name, T)) if state is not None else None
	if plan is not None and plan.get("kc1"):
		return None
	return _kc1_prior_rq_gemm(state, name, x, T)


def _kc1_pick(st, end):
	global _FLUSH_SINK
	t0 = _rq_time.time()
	plans = st["graft_lt"]
	dev = st["qkv"].device
	if _FLUSH_SINK is None:
		_FLUSH_SINK = torch.zeros((), dtype=torch.float32, device=dev)
	flush = torch.empty(int(60e6), dtype=torch.float32, device=dev)
	gen = torch.Generator(device=dev).manual_seed(4731)
	moved = {}
	for (name, m), base in sorted(plans.items()):
		tc = _bucket(m)
		if m <= 32 or m == tc or (name, tc) not in plans or _rq_time.time() > end:
			continue
		cls, k = plans[(name, tc)], base["k"]
		x = torch.randn((m, k), generator=gen, device=dev).to(torch.bfloat16)

		def cur(x=x, name=name, m=m, base=base):
			q = _kc1_prior_rq_gemm(st, name, x, m)
			return q if q is not None else _graft_lt_run(x, base)
		try:
			t_cur, ref = _graph_time(cur, flush, 7), cur().float()
			best, t_best = None, t_cur
			for batch in dict.fromkeys((cls["batch"], 1)):
				lay = _graft_layouts(base["lt"], m, base["n"], k, base["mode"], batch, base["fp32"])
				algo = _kc1_heur(base["lt"], lay)
				if algo is None:
					continue
				p = _GraftPlan(base, layouts=lay, algo=algo, batch=batch, kc1=True)
				if float((_graft_lt_run(x, p).float() - ref).norm()) > 1e-2 * float(ref.norm()):
					continue
				t = _graph_time(lambda x=x, p=p: _graft_lt_run(x, p), flush, 7)
				if t < t_best:
					best, t_best = p, t
		except Exception as ex:
			print(f"[kc1] {name} T={m}: {str(ex)[-120:]}", flush=True)
			continue
		if best is not None and t_best < t_cur * _KC1_KEEP[0] and t_best < t_cur - _KC1_KEEP[1]:
			plans[(name, m)] = best
			moved.setdefault(name, []).append((m, round(t_cur, 1), round(t_best, 1)))
	del flush
	for name, v in sorted(moved.items()):
		print(f"[kc1] {name}: {len(v)} off-class T -> heuristic plan: " + " ".join(f"{m}:{a}>{b}" for m, a, b in v),
			  flush=True)
	print(f"[kc1] off-class picks done in {_rq_time.time() - t0:.1f} s", flush=True)


_kc1_prior_prepare = prepare


def prepare(weights):
	end = _rq_time.time() + _KC1_END_S
	st = _kc1_prior_prepare(weights)
	if st.get("graft_lt"):
		try:
			_kc1_pick(st, end)
		except Exception as ex:
			print(f"[kc1] off-class picks failed: {str(ex)[-300:]}", flush=True)
		torch.cuda.synchronize()
	return st


_kt1g_prior_prepare = prepare


def prepare(weights):
	if torch.cuda.get_device_capability()[0] == 9 and "thread" not in _KT1G:
		_KT1G["thread"] = threading.Thread(target=_kt1g_mod, daemon=True)
		_KT1G["thread"].start()
	return _kt1g_prior_prepare(weights)


# lead26 (muse_moe_w4a16/sub_lead26.py; vjeux/okc-2026 lineage, https://github.com/vjeux/okc-2026, Apache-2.0 -- the licence
KM1P_CUDA_SRC = r'''#define OKC_R12FULL 0
#define OKC_R12NS 0
#define OKC_R14K 8
#define OKC_R23CT 1
#define OKC_R7GS2MASKN 240
#define OKC_SC5M 0
#define OKC_SKS6D 0
#define OKC_WGSCREG 112
#define OKC_WGSPREG 32
#define R18C_GB 4
#define R18C_NSG 2
#define R18C_SGW 1

#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#define OKC_DEBUG 0
#define OKC_USE_TMA 1
#ifndef OKC_NACC
#define OKC_NACC 2
#endif
#define OKC_RLOAD 1

#define OKC_F1EARLY 1
#define OKC_WGSFINSS 1
#ifndef OKC_W4AE
#define OKC_W4AE OKC_WGS
#endif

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
#define OKC_SPLIT 0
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
#define OKC_WSH 1
#endif
#ifndef OKC_R8BD
#define OKC_R8BD 0
#endif
#ifndef OKC_WS
#define OKC_WS 0
#endif
#define OKC_WGSX 0
#ifndef OKC_WGS
#define OKC_WGS 0
#endif
#ifndef OKC_WGSR
#define OKC_WGSR 1
#endif
#define WGSR_ON (OKC_WGS && OKC_WGSR)
#ifndef OKC_R18P
#define OKC_R18P 0
#endif
#ifndef OKC_R8MRG
#define OKC_R8MRG 0
#endif
#ifndef OKC_R18B
#define OKC_R18B 0
#endif
#define R18SPA ((OKC_R18B & 32) != 0)
#define R18SPAN 4
#define R18SPAK 3
#ifndef OKC_R14D
#define OKC_R14D 0
#endif
#ifndef OKC_R6E
#define OKC_R6E 0
#endif

#define SILU_DIV(a, b) __fdividef((a), (b))
#ifndef OKC_UWARP
#define OKC_UWARP 1
#endif
#if OKC_UWARP
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#else
#define WARP_IDX(t) ((t) >> 5)
#endif
#ifndef OKC_PRMTSC
#define OKC_PRMTSC 0
#endif

#ifndef OKC_SC6
#define OKC_SC6 0
#endif
#if OKC_SC6 && !OKC_PRMTSC
#error "OKC_SC6 needs the PRMT scale decode (positive normal e4m3 scale bytes)"
#endif
#if OKC_SC6 && !OKC_WGS
#error "OKC_SC6 is implemented for the WGS path only"
#endif

#ifndef OKC_SC5
#define OKC_SC5 0
#endif
#if OKC_SC5 && (OKC_SC6 || !OKC_PRMTSC || !OKC_WGS)
#error "OKC_SC5 needs the WGS build with the PRMT scale decode and excludes OKC_SC6"
#endif

#ifndef OKC_SC5L
#define OKC_SC5L 2
#endif

#ifndef OKC_SC5BC
#define OKC_SC5BC 0
#endif
#ifndef OKC_FINPF
#define OKC_FINPF 0
#endif
#define OKC_WSNR 4
#define OKC_NOLOAD 0
#ifndef OKC_R14B
#define OKC_R14B 0
#endif
#define R14B_NOLUT ((OKC_R14B & 1) && OKC_WGS && OKC_PRMTSC)
#define R14B_PRE ((OKC_R14B & 2) && OKC_WGS && OKC_W4AE && !FAST1_ON)
#define R14B_B7 ((OKC_R14B & 8) && OKC_WGS)
#define R14B_GEN ((OKC_R14B & 32) && R14B_PRE)
#define R14B_PFWG1 ((OKC_R14B & 64) && OKC_WGS)
#ifndef OKC_R18C
#define OKC_R18C 0
#endif
#define R18C_SG ((OKC_R18C & 1) && OKC_WGS)
#define R18C_SGK(nat) ((nat) || !(OKC_R18C & 16))

#define R18C_CP (R18C_SGW ? 256 : NT)
#define R18C_CNT 13
#ifndef R18C_SGST
#define R18C_SGST()
#endif
#define R18C_WARM (((OKC_R18C & 4) || (OKC_R18C & 8)) && OKC_WGS)
#ifndef OKC_R11S
#define OKC_R11S 0
#endif
#ifndef OKC_R12A
#define OKC_R12A 0
#endif

#ifndef OKC_R12SF
#define OKC_R12SF 0
#endif
#ifndef OKC_R12PF
#define OKC_R12PF 0
#endif

#ifndef OKC_R12H
#define OKC_R12H 0

#endif
#ifndef OKC_R14A
#define OKC_R14A 0
#endif

#ifndef OKC_SKS6
#define OKC_SKS6 0
#endif
#ifndef OKC_SKS5
#define OKC_SKS5 0
#endif
#ifndef OKC_R12C
#define OKC_R12C 0
#endif

namespace okc {

#ifndef OKC_L2H
#define OKC_L2H 1
#endif
#ifndef OKC_R23C
#define OKC_R23C 0
#endif

#define R23C_ON (OKC_R23C > 0 && OKC_SPLIT && OKC_WS && OKC_L2H)
#if OKC_L2H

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
constexpr int NTL = NT + (OKC_WGS ? (WGSR_ON ? 128 : 64) : OKC_WS ? 32 * OKC_WSH : 0);
constexpr int NTJ = NT + (OKC_WGS ? 64 : OKC_WS ? 32 * OKC_WSH : 0);
constexpr int NRB = OKC_WS ? OKC_WSNR : 2;
#if OKC_WS || OKC_WGS

#define CTA_SYNC() asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory")
#define WS_JOIN() asm volatile("bar.sync 2, %0;\n" ::"n"(NTJ) : "memory")
#else
#define CTA_SYNC() __syncthreads()
#endif
constexpr int NCH = 64 / NW;
#define OKC_SKT 8
constexpr int SK_T = OKC_SKT;
constexpr int RED_W = OKC_SKT > 8 ? 8 : 4;
static_assert(!OKC_WS || OKC_SKT == 8, "OKC_WS assumes single-tile skinny jobs");
constexpr int FT_T = OKC_FT_T;
constexpr int RB_A = 2 * ID / 16, RB_B = HD / 16;
constexpr int UB_A = RB_A / 16, UB_B = RB_B / 16;
constexpr int RB_A_LOG = 9, RB_B_LOG = 8;
static_assert((1 << RB_B_LOG) == RB_B, "RB_B must be 256");
constexpr int BFLAG = 1 << 30;

__device__ __forceinline__ int dyn_pool(int nS, int G) { const int d = G * OKC_DYNK; return SKDYN ? (d < nS ? d : nS) : 0; }
static_assert((1 << RB_A_LOG) == RB_A, "RB_A must be 512");
static_assert(OKC_NSF <= 7 && OKC_NS <= 5, "barrier slots");
constexpr int MMAX = 384, EMAX = MMAX * 8, JMAX = 32 + EMAX / FT_T + 8;

constexpr int W4A_FSTR = 2048, W4A_FXR = 0, W4A_FDB = 128, W4A_FDAS = 256;
static_assert(JMAX <= 128 && W4A_FDAS + JMAX * 16 <= W4A_FSTR, "w4a flag region");
constexpr int KS = 256;
constexpr int XP_FT = KS + 8;
constexpr float TWO62 = 4.611686018427388e18f;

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
  int* flg;
  uint32_t zero;
  const __nv_bfloat16* x; const int* topk_ids; const float* topk_w;
  int M, lo, nloc;
  int* ctr;
  int* doneA;
  __nv_bfloat16* inter;
  float* ybuf;
  float* ss;
  float* ss1;
  __nv_bfloat16* out;
  unsigned long long* dbg;
};

struct Smem {
  uint32_t lut[256];
#if !OKC_WGS
  float red[NRB][NW][32][RED_W];
#else
  float red[1][1][1][RED_W];
#endif
#if OKC_WS
  uint64_t wse[8], wsrf[8], wsre[8];
  int wsr[4];
#endif
#if OKC_WGS
  uint64_t bars[24];
  int wglast[4];
  int wcp[JMAX + 1];
  int wcpB[JMAX + 1];
  int jrow[JMAX + 1];
  uint32_t wtot;
  uint32_t wtotB;
#else
  uint64_t bars[12];
#endif
#if OKC_WGS
  int wgr[4];
#if OKC_SCHEDCACHE
  int sched_owner[2];
#endif
#endif
  int seq, fseq, preissued, preissuedB;
  int fcnt[32];
  void* xbuf_ptr;
  int cnt[64], off[64];
  int wc[NW][32];
  int jE[JMAX], jS[JMAX], jC[JMAX], forder[JMAX];
  int njF, njS;
  int gen;
  float* ssp;
#if OKC_W4AE
  int* w4reg;
  int fj[32];
#endif
  int uslot[8];
#if OKC_R14D & 8
  int r14sp;
#endif
  int dync[JMAX];
  signed char eid[EMAX];
  short ent[EMAX];
  short pos[EMAX];
#if OKC_R12C
  int r12t;
#if OKC_R11ST
  int r12n;
#endif
#endif
};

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
__device__ __forceinline__ float* ss_cur();
__device__ __forceinline__ int* w4a_reg();
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
#if OKC_R12A

__device__ __forceinline__ uint4 r12a_ld4(const uint4* a) {
  uint4 v;
  asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a));
  return v;
}
__device__ __forceinline__ void r12a_st4(uint4* a) {
  asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n" ::"l"(a), "r"(~0u) : "memory");
}
__device__ __forceinline__ uint32_t r12a_bad(const uint4& v) {
  return (uint32_t)((v.x == ~0u) | (v.y == ~0u) | (v.z == ~0u) | (v.w == ~0u));
}
#endif

__device__ __forceinline__ void dq4(uint32_t q, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  constexpr uint32_t M = 0x81C081C0u;
  r0 = q & M;
  r1 = __funnelshift_r(q, q, 6) & M;
  r2 = __funnelshift_r(q, q, 10) & M;

  r1 = (q * 16u) & M;
  r2 = __funnelshift_l(q, q, 10) & M;
  r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);
  return;

  r3 = ((q * 16u) & 0x81808180u) | (__funnelshift_r(q, q, 4) & 0x00400040u);
}

__device__ void early_issue(const Params& p, Smem& S);
__device__ void route(const Params& p, Smem& S) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const int E = p.M * 8;
  const int CH = ((E + NW * 32 - 1) / (NW * 32)) * 32;
  const int i0 = warp * CH, i1 = min(E, i0 + CH);
  if (tid < NW * 32) S.wc[tid >> 5][tid & 31] = 0;
#if OKC_RLOAD && OKC_WGS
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

#if OKC_SPLIT
	static_assert(OKC_TINY, "OKC_SPLIT: skinny-only (tiny-style) build");
	const int nfj = 0;
	const int nsj = (tot + SK_T - 1) / SK_T;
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

	const int r23w = nsj > 1 ? 0x10000000 : 0x12F00000;
	for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); S.forder[sj + q] = r23w; }
#else
	for (int q = 0; q < nsj; ++q) { S.jE[sj + q] = lane; S.jS[sj + q] = off + q * SK_T; S.jC[sj + q] = min(SK_T, tot - q * SK_T); }
#endif
#if R23C_ON && OKC_R23C != 3

	for (int q = 0; q < nsj; ++q)
	  S.forder[sj + q] = (int)((nsj > 1 && q < nsj - 1) ? (OKC_R23C == 2 ? 0x14F00000u : 0x10000000u) : 0x12F00000u);
#endif
#else
	if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }
#endif
	if (lane == 0) { S.njF = nfTot; S.njS = nsTot; }
	__syncwarp();
#if !OKC_WGS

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

constexpr int UNIT_CODES = 32768, UNIT_SC = 4096, UNIT_BYTES = UNIT_CODES + UNIT_SC;

constexpr int UNIT_GB = OKC_SC5 ? UNIT_CODES + 2560 + 16 : OKC_SC6 ? UNIT_CODES + 3072 : UNIT_BYTES;

constexpr int UNIT_GS = !OKC_SC5 ? UNIT_GB : OKC_SC5L == 1 ? UNIT_CODES + 2560 + 128 : OKC_SC5L == 2 ? UNIT_CODES + 2560 : UNIT_GB;
constexpr int UNIT_GC = (OKC_SC5 && OKC_SC5L == 2) ? UNIT_CODES + 2560 : UNIT_GB;
static_assert(UNIT_GS % 16 == 0 && UNIT_GC % 16 == 0, "bulk copies: 16-B granularity");

#define SKS6_A (OKC_SKS6 == 1 || OKC_SKS6 == 2)
#define SKS6_B (OKC_SKS6 == 1 || OKC_SKS6 == 3)

#define SKS5_A (OKC_SKS5 == 1 || OKC_SKS5 == 2)
#define SKS5_B (OKC_SKS5 == 1 || OKC_SKS5 == 3)
constexpr int UNIT_SK5C = UNIT_CODES + 2560 + 16, UNIT_SK5S = UNIT_CODES + 2560 + 128;

constexpr int UNIT_SKA = SKS6_A ? UNIT_CODES + 3072 : SKS5_A ? UNIT_SK5S : UNIT_BYTES;
constexpr int UNIT_SKB = SKS6_B ? UNIT_CODES + 3072 : SKS5_B ? UNIT_SK5S : UNIT_BYTES;
constexpr int UNIT_SKCA = SKS5_A ? UNIT_SK5C : UNIT_SKA, UNIT_SKCB = SKS5_B ? UNIT_SK5C : UNIT_SKB;
static_assert(UNIT_SKA % 128 == 0 && UNIT_SKB % 128 == 0, "skinny units start 128-B aligned");
static_assert(UNIT_SKCA % 16 == 0 && UNIT_SKCB % 16 == 0, "bulk copies: 16-B granularity");
static_assert(!OKC_SKS5 || (OKC_WS && OKC_PRMTSC && !OKC_SKS6), "OKC_SKS5: warp-specialized skinny builds, PRMT scale domain, not with OKC_SKS6");
#if OKC_SKS5

__device__ __forceinline__ uint32_t sks5_pair(int k, uint32_t w, uint32_t c, uint32_t k16, uint32_t kk) {
  if (k == 0) return (w & 0x001F001Fu) * k16 + kk;
  if (k == 1) return ((w & 0x03E003E0u) >> 1) + kk;
  if (k == 2) return ((w & 0x7C007C00u) >> 6) + kk;
  const uint32_t u = c * 0x00800800u;
  uint32_t x;
  asm("lop3.b32 %0, %1, %2, %3, 0x28;" : "=r"(x) : "r"(u), "r"(w), "n"(0xF800F800u));
  return (x >> 7) + kk;
}
#endif
static_assert(!OKC_SKS6 || (OKC_WS && OKC_PRMTSC), "OKC_SKS6: warp-specialized skinny builds, PRMT scale domain (bytes 0x40..0x7E)");
#if OKC_SKS6

__device__ __forceinline__ uint32_t sks6_dec(int k, uint32_t a, uint32_t b, uint32_t c, uint32_t m6) {
  if (k == 15) return (((a >> 6) & 3u) | ((b >> 4) & 0xCu) | ((c >> 2) & 0x30u)) * m6 + 0x60006000u;
  const uint32_t w = k < 5 ? a : k < 10 ? b : c;
  const int f = k % 5;
  const int sh = f == 0 ? 0 : f == 1 ? 26 : f == 2 ? 20 : f == 3 ? 8 : 14;
  return ((w >> sh) & 63u) * m6 + 0x60006000u;
}

__device__ __forceinline__ uint32_t sks6_dec2(int k, uint32_t a, uint32_t b, uint32_t c, uint32_t m6, uint32_t h16,
											  uint32_t h18, uint32_t h24, uint32_t h26) {
  if (k == 15) {
	const uint32_t v = (a & 0xC0u) | ((b & 0xC0u) << 2) | ((c & 0xC0u) << 4);
	return (__umulhi(v, h26) | 0x600u) * m6;
  }
  const uint32_t w = k < 5 ? a : k < 10 ? b : c;
  const int f = k % 5;
  if (f == 0) return ((w & 63u) | 0x600u) * m6;
  if (f == 1) return (w >> 26) * m6 + 0x60006000u;
  if (f == 2) { const uint32_t t = (w & 0x03F00000u) | 0x60000000u; return __umulhi(t, h16) + t; }
  if (f == 3) return ((__umulhi(w, h24) & 63u) | 0x600u) * m6;
  return ((__umulhi(w, h18) & 63u) | 0x600u) * m6;
}
#endif

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
#if OKC_PRMTSC

#define SCD(word, b) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * 16u + 0x5C005C00u)

#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)
#endif
#if OKC_SC6

constexpr uint32_t SC6C = 0x60006000u;

__device__ __forceinline__ uint32_t sc6_pair(int k, uint32_t w, uint32_t h, uint32_t k16, uint32_t c6) {
  constexpr uint32_t M = 0x03F003F0u;
  if (k == 0) return (w & 0x003F003Fu) * k16 + SC6C;
  if (k == 1) return ((w >> 6) & M) | c6;
  if (k == 2) return (__byte_perm(w, h, 0x3514u) & M) | c6;
  return ((__byte_perm(w, h, 0x5240u) >> 2) & M) | c6;
}
#endif
#if OKC_SC5

__device__ __forceinline__ uint32_t sc5_pair(int k, uint32_t w, uint32_t c, uint32_t k16, uint32_t kk, uint32_t m5) {
  if (k == 0) return (w & 0x001F001Fu) * k16 + kk;
  if (k == 1) return ((w & 0x03E003E0u) >> 1) + kk;
  if (k == 2) return ((w & 0x7C007C00u) >> 6) + kk;
  const uint32_t u = c * (OKC_SC5M ? m5 : 0x00800800u);
  uint32_t x;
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
  constexpr int usk = PB ? UNIT_SKB : UNIT_SKA, ucp = PB ? UNIT_SKCB : UNIT_SKCA;
  const unsigned char* src = (PB ? p.wBu : p.wAu) + blk * (size_t)usk;
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(ucp) : "memory");
#if OKC_L2H
  if constexpr (POL) {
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
	  for (int c = 0; c < 2 * NCH; ++c) {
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

constexpr int X1P = 512 + 8;
template <bool PB>
__device__ __forceinline__ void load_x1_smem(const Params& p, const Smem& S, int j, int lane, int warp,
											 __nv_bfloat16* x1s) {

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
  const uint32_t k16 = 16u + p.zero;
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  const int rsh = PB ? RB_B_LOG : RB_A_LOG;
  const int seq0 = seq;

  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

  int preB = 0;
  const bool cpf = OKC_CPF && !PB && cpf_ok;
  const int v0B = cB0, nB = cBn;
  const int pre = PB ? S.preissuedB : S.preissued;

  int snext = v0 + pre, pend = -2, jdmin = 1 << 30, jdmax = -1;
  bool exh = poolBase >= nSall;
  int* pctr = p.ctr + (PB ? 1 : 0);
  auto take = [&]() -> int {
	if (snext < v1) return snext++;
	if (exh) return -1;
	const int cl = pend >= 0 ? pend : atomicAdd(pctr, 1);
	const int v = poolBase + cl;
	if (v >= nSall) { exh = true; pend = -2; return -1; }
	pend = atomicAdd(pctr, 1);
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
  if (nU < OKC_NS) CTA_SYNC();
  uint4 x0[2 * NCH];
  int curj = -1;
  bool two = false;
  __nv_bfloat16* x1s = x1base + warp * 8 * X1P;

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
	  v = v0 + i;
	} else {
	  v = S.uslot[(seq0 + i) % OKC_NS];
	  if (v < 0 || (!PB && (v & BFLAG))) break;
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
	CTA_SYNC();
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
	  for (int jj = jdmin; jj <= jdmax; ++jj) {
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
  const uint32_t k16 = 16u + p.zero;
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  if (nU <= 0) return;
  const int seq0 = seq;

  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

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
	CTA_SYNC();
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

__device__ __forceinline__ uint64_t wg_desc_sw128(uint32_t saddr) {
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

template <int NTT>
__device__ __forceinline__ void fat_compute_wg(const Smem& S, const unsigned char* slot, const __nv_bfloat16* xs, int warp,
											   int lane, float (&acc0)[FT_T / 8][4], float (&acc1)[FT_T / 8][4], uint32_t zero) {

  const int g = lane >> 2;
  const uint32_t xb = smem_u32(xs);
  uint32_t A[2][8][4];
  uint32_t keep = 0;
#pragma unroll
  for (int cc = 0; cc < 4; ++cc) {
	const int sb = cc & 1;
	const uint4 w0 = *reinterpret_cast<const uint4*>(slot + ((warp * 4 + cc) * 32 + lane) * 16);
	const uint4 w1 = *reinterpret_cast<const uint4*>(slot + (((warp + 8) * 4 + cc) * 32 + lane) * 16);
	const uint2 sc0 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + ((warp * 4 + cc) * 8 + g) * 8);
	const uint2 sc1 = *reinterpret_cast<const uint2*>(slot + UNIT_CODES + (((warp + 8) * 4 + cc) * 8 + g) * 8);
#pragma unroll
	for (int st = 0; st < 4; ++st) {

	  const uint32_t K92 = 0x6D806D80u;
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
	  wg_wait<1>();
#pragma unroll
	  for (int k = 0; k < 8; ++k) keep ^= A[sb ^ 1][k][0] ^ A[sb ^ 1][k][1] ^ A[sb ^ 1][k][2] ^ A[sb ^ 1][k][3];
	}
  }
  wg_wait<0>();
#pragma unroll
  for (int k = 0; k < 8; ++k) keep ^= A[1][k][0] ^ A[1][k][1] ^ A[1][k][2] ^ A[1][k][3];
  acc0[0][0] += __uint_as_float(keep & zero);
}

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
  constexpr int NKS = HD / KS;
  int u = blockIdx.x;
  (void)ctr;
  if (u >= nF) return;
  constexpr int UBS = PB ? UB_B : UB_A;
  (void)ubs;
  auto job_of = [&](int uu, int& j, int& ub) { const int jq = uu / UBS; ub = uu - jq * UBS; j = S.forder[jq]; };
  auto wait_A = [&](int j) {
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
  int f = S.fseq;
  int xq = 0;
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
	const int ntc = ntile;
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
	  if (nat) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
	  CTA_SYNC();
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
	  CTA_SYNC();
	  ++xq;

	  const int kn = ks + NSF;
	  if (kn < NKS) fat_issue<PB>(p, e, ub, kn, ring + sl * UNIT_BYTES, fb + sl, nat);
	  else if (un < nF) fat_issue<PB>(p, S.jE[jn], ubn, kn - NKS, ring + sl * UNIT_BYTES, fb + sl, is_nat(jn));
	}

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

__device__ void early_issue(const Params& p, Smem& S) {
#if FAST1_ON || OKC_WGS
  return;
#endif
  if (OKC_FATSTATIC && S.njF > 0) {
	if (threadIdx.x == 0) S.preissued = 0;
	return;
  }
  const int nS = S.njS * RB_A - dyn_pool(S.njS * RB_A, gridDim.x);
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int v0 = muldiv_g(nS, blockIdx.x, gridDim.x, rG), v1 = muldiv_g(nS, blockIdx.x + 1, gridDim.x, rG);
  unsigned char* ring = reinterpret_cast<unsigned char*>(S.xbuf_ptr);

  const int n = min(OKC_EARLYN, v1 - v0);
  if (threadIdx.x == NT - 32) {
	asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
	for (int i = 0; i < n; ++i) { ring_issue<false>(p, S, v0 + i, ring + i * UNIT_BYTES, S.bars + i); S.uslot[i] = v0 + i; }
	S.preissued = n > 0 ? n : 0;
  }
}

#if OKC_WS

static_assert(!OKC_WS || !OKC_WSBL || OKC_WSBLK <= OKC_WSNR, "OKC_WSBLK must not exceed OKC_WSNR");
#define OKC_WSRF 0
#if OKC_R12C
#ifndef OKC_R12CR
#define OKC_R12CR 64
#endif
#define R12C_PART(p) ((p).ybuf + (size_t)OKC_R12CR * HD)
constexpr int R12C_NC = HD / (NT * 4);
#endif
template <bool POL = R23C_ON>
__device__ __forceinline__ void ws_issue(const Params& p, Smem& S, int q, int nA, int a0, int b0, unsigned char* ring);
template <bool PB>
__device__ void skinny_ring_ws(const Params& p, Smem& S, int v0, int v1, unsigned char* ring, uint64_t* bars, int& seq) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  const uint32_t k16 = 16u + p.zero;
  (void)k16;
  const int rbs = PB ? RB_B : RB_A;
  const int njF = S.njF;
  const int nU = v1 - v0;
  const int seq0 = seq;
  uint4 x0[2 * NCH];
  int curj = -1;
  float lgs = 0.f;
  uint32_t lnw0 = 0u, lnw1 = 0u;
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
		load_x_poll(p, S, j, lane, warp, x0);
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
	constexpr bool S6 = PB ? SKS6_B : SKS6_A;
	uint32_t s6a = 0u, s6b = 0u, s6c = 0u;
	uint4 sc = make_uint4(0u, 0u, 0u, 0u);
	const uint32_t m6 = 0x00100010u + p.zero;

	if constexpr (S6) {
	  const uint32_t* s6p = reinterpret_cast<const uint32_t*>(slot + UNIT_CODES + warp * 384) + lane;
	  s6a = s6p[0]; s6b = s6p[32]; s6c = s6p[64];
	} else {
	  sc = *reinterpret_cast<const uint4*>(slot + UNIT_CODES + warp * 512 + lane * 16);
	}
#elif OKC_SKS5
	constexpr bool S5 = PB ? SKS5_B : SKS5_A;
	uint32_t s5wa = 0u, s5wb = 0u, s5ca = 0u, s5cb = 0u, kk5 = 0u;
	uint4 sc = make_uint4(0u, 0u, 0u, 0u);
	if constexpr (S5) {
	  const unsigned char* s5p = slot + UNIT_CODES + warp * 320;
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

	  const uint32_t sg = S6 ? sks6_dec(2 * c, s6a, s6b, s6c, m6) : SCDK(swd, (c & 1) * 2, k16);
	  const uint32_t sg8 = S6 ? sks6_dec(2 * c + 1, s6a, s6b, s6c, m6) : SCDK(swd, (c & 1) * 2 + 1, k16);

#elif OKC_SKS5
	  const uint32_t swd = c < 4 ? (c < 2 ? sc.x : sc.y) : (c < 6 ? sc.z : sc.w);
	  const uint32_t sp = S5 ? sks5_pair(c & 3, c < 4 ? s5wa : s5wb, c < 4 ? s5ca : s5cb, k16, kk5) : 0u;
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
		if constexpr (S5)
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

	const int bb = q % NRB;
	mbar_wait(S.wsre + bb, (uint32_t)(((q / NRB) & 1) ^ 1));
	*reinterpret_cast<float4*>(&S.red[bb][warp][lane][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
#if OKC_R14A == 2 || OKC_R14A == 4
	if (OKC_R14A == 2 || q >= OKC_R14K) {

	__syncwarp();
	if (lane == 0) mbar_arrive1(S.wsrf + bb);
	} else {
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
	  if (!(OKC_WSBL && PB && i >= nU - OKC_WSBLK)) mbar_arrive1(S.wsrf + bb);
	}
#endif
  }
  if (PB && warp < OKC_WSBLK && warp < nU) {
	const int ul = nU - 1 - warp;
	const int q = seq0 + ul, bb = q % NRB;
	const int v = v0 + ul, j = njF + v / RB_B, rb = v - (v / RB_B) * RB_B;
	const int gg = lane >> 2, tt = lane & 3;
#if OKC_R14A == 2 || OKC_R14A == 4
	mbar_wait(S.wsrf + bb, (uint32_t)((q / NRB) & 1));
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

#if OKC_WSH > 1
  static_assert(OKC_WSH == NRB, "OKC_WSH: one partial buffer per helper warp");
  const int hw = (threadIdx.x - NT) >> 5;
  bool credited = false;
#else
  constexpr int hw = 0;
#endif
  WS_JOIN();
  const int a0 = S.wsr[0], a1 = S.wsr[1], b0 = S.wsr[2], b1 = S.wsr[3];
  const int nA = a1 - a0, N = nA + (b1 - b0);
  const int njF = S.njF;
#if OKC_WSH > 1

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
	if (!OKC_R11S && !credited && q >= nA) { credit_all(); credited = true; }
#endif
	if (!OKC_WSRF && !OKC_WSB && lane == 0 && q + OKC_NS < N) {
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

	if (lane == 0 && (OKC_R14A == 2 || q >= OKC_R14K) && q + OKC_NS < N) ws_issue(p, S, q + OKC_NS, nA, a0, b0, ring);
#endif
	float4 sm = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
	for (int w = 0; w < NW; ++w) {
	  const float4 t = *reinterpret_cast<const float4*>(&S.red[bb][w][lane][0]);
	  sm.x += t.x; sm.y += t.y; sm.z += t.z; sm.w += t.w;
	}
	__syncwarp();
	if (lane == 0) mbar_arrive1(S.wsre + bb);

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
	  if (OKC_WSH == 1 && q == nA - 1) {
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
		if (gg < R12C_NC && tk < cnt)
		  st_keep_f32(R12C_PART(p) + ((size_t)(st + tk) * R12C_NC + gg) * RB_B + rb, sq);
#elif OKC_R8BD
		if (gg == 0 && tk < cnt)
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
  WS_JOIN();
#endif
}
#endif

template <bool BIG, bool PB>
__device__ __forceinline__ void skinny_split(int nS, int nF, int G, int c, int& v0, int& v1) {
  const float rG = __fdividef(1.f, (float)G);
  const int q = muldiv_g(nF, 1, G, rG), r = nF - q * G;
  auto fcost = [](long long k) -> long long {

	const int fc = BIG ? (PB ? OKC_FCOSTBB : OKC_FCOSTB) : (PB ? OKC_FCOSTSB : OKC_FCOST);
	return k > 0 ? (long long)fc * k : 0;
  };
  const long long T = (long long)nS + (long long)r * fcost(q + 1) + (long long)(G - r) * fcost(q);
  long long wA = T - (long long)G * fcost(q + 1); if (wA < 0) wA = 0;
  long long wB = T - (long long)G * fcost(q); if (wB < 0) wB = 0;
  auto W = [&](int cc) -> long long { return cc <= r ? (long long)cc * wA : (long long)r * wA + (long long)(cc - r) * wB; };
  const long long WG = W(G);
  if (nF > 0 && WG > 0) {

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

#define OKC_WGSNX 3
constexpr int WGS_NS = 3;
constexpr int WGS_NX = OKC_WGSNX;
constexpr int WGS_NT = FT_T / 8;
constexpr int WGS_PIECE = OKC_SC5 ? 8192 + 640 : OKC_SC6 ? 8192 + 768 : 9216;
static_assert(4 * WGS_PIECE + (OKC_SC5 ? 16 : 0) == UNIT_GB, "a WGS stage is 4 warpgroup pieces (+ r9a's 16 block bases)");
constexpr int WGS_XS = WGS_NT * 4096;
constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;
static_assert(BX_E + WGS_NX <= 24, "WGS barriers");
constexpr int R6E_BAR = BX_E + WGS_NX;
static_assert(R6E_BAR < 24, "r6e barrier");
constexpr int WGS_SLOTS = 160;
constexpr int WGS_FIXW = WGS_NT * 512;
constexpr size_t WGS_FIXF = (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16;
__device__ __forceinline__ float* wgs_fix(const Params& p, int pb) {
  return p.ybuf + (size_t)EMAX * HD + (size_t)pb * WGS_SLOTS * 4 * WGS_FIXW;
}
__device__ __forceinline__ int* wgs_cnt(const Params& p, int pb) {
  return reinterpret_cast<int*>(p.ybuf + (size_t)EMAX * HD + (size_t)2 * WGS_SLOTS * 4 * WGS_FIXW) + pb * WGS_SLOTS * 4;
}

#ifndef OKC_WGSA
#define OKC_WGSA 112, 135, 140, 158, 173, 185, 200, 207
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
#define OKC_WGSREORD 1
#define R14E_MH 1
#define R14E_NATMAX 8

#define OKC_GATHB 8
#define OKC_WGSPR 1
#define OKC_WGSDFIN 2
#define OKC_WGSFCI 3
#define OKC_WGSGS 2

#ifndef OKC_R7GS
#define OKC_R7GS 4
#endif
#ifndef OKC_R7GS2MASK
#define OKC_R7GS2MASK 0
#endif

template <int NTT, bool NAT> __device__ __forceinline__ constexpr int wgs_gs() {
  return ((((NAT ? OKC_R7GS2MASKN : OKC_R7GS2MASK)) >> (NTT - 1)) & 1) ? 2 : OKC_R7GS;
}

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

__device__ __forceinline__ int wgs_split(int pb, int g0, int g1, bool nat = false, int tntt = 99) {
  const int ue = ((g1 - 1) >> 4) << 4;

  return (OKC_WGSREORD && !nat && pb == 0 && (g1 & 15) != 0 && ue > g0 && tntt > R14E_NATMAX) ? ue : g0;
}
__device__ void wgs_ranges(const Params& p, Smem& S);
__device__ void r18c_ranges(const Params& p, Smem& S);
template <bool NAT>
__device__ void wgs_wproducer(const Params& p, Smem& S, unsigned char* ring) {
  WS_JOIN();
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
	const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1, NAT, g1 > 0 ? (S.jC[(g1 - 1) >> 9] + 7) >> 3 : 0);
	const int ubl = pb ? 4 : 5;
	const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
	for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
	  if (gs == g1) gs = g0;
	  const int u = gs >> 4, st = gs & 15;
	  const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
	  if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
#if OKC_R6E

	  if (OKC_R6E == 1 || OKC_R6E == 4) { if (n == 1) mbar_wait(S.bars + R6E_BAR, 0); }
	  if (OKC_R6E == 2) { if (n == 2) mbar_wait(S.bars + R6E_BAR, 0); }
	  if (OKC_R6E == 3) { if (n == 1) mbar_wait(S.bars + BW_F, 0); }
	  if (OKC_R6E == 4) { if (n == 2) mbar_wait(S.bars + BW_F, 0); }
#endif
	  uint64_t* bar = S.bars + BW_F + ws;
	  const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_GS;
#if OKC_SC5 && OKC_SC5L == 2 && OKC_SC5BC
	  const bool bcopy = i == 0 || gs == g0 || st == 0;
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
	  {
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
__device__ __forceinline__ int r18c_count(const Smem& S);
#endif

constexpr int WGS_XROWS = EMAX + 8 * JMAX;
template <bool NAT>
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {

  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  if ((threadIdx.x & 31) == 0) wgs_ranges(p, S);
  __syncwarp();
  WS_JOIN();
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
	  if (gs == g1) gs = g0;
	  const int u = gs >> 4, st = gs & 15;
	  const int j = u >> ubl;
	  if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
	  if (j != curj) {
		curj = j;
		npad = ((S.jC[j] + 7) >> 3) << 3;
		jb = xsrc + (size_t)S.jrow[j] * HD;
		if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire((w4a_reg() + W4A_FXR) + j) < npad) __nanosleep(32); }
	  }

	  if (pb && !(OKC_WGSX & 8)) { while (ld_acquire((w4a_reg() + W4A_FDAS) + j * 16 + st) < 8) __nanosleep(32); }
	  uint64_t* bar = S.bars + BX_F + xs;
	  const uint32_t bytes = (uint32_t)npad * 512u;
	  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
	  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
				   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
#if OKC_R6E
	  if (n == 0) mbar_arrive1(S.bars + R6E_BAR);
#endif
	  if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
	}
  }
#if OKC_W4AE

  {
	const int old = atomicAdd(p.flg + 2 + (S.gen & 1), 1);
	if (old == (int)gridDim.x - 1) atomicAdd(p.flg, 1);
  }
#endif
}

template <bool NAT>
__device__ void r18c_wproducer(const Params& p, Smem& S, unsigned char* ring) {
#if R18C_WARM

  if constexpr ((OKC_R18C & 4) || NAT) {
	if ((threadIdx.x & 31) == 0) {
	  static_assert(sizeof(Smem) <= WGS_XS, "r18c: the dummy table fits an x slot");
	  Smem& D = *reinterpret_cast<Smem*>(ring + WGS_NS * UNIT_BYTES);
	  D.njF = 0; D.njS = 6;
	  for (int j = 0; j < 6; ++j) D.jC[j] = 8 * (j % 3 + 1);
	  r18c_ranges(p, D);
	}
	__syncwarp();
  }
#endif
  WS_JOIN();
  if ((threadIdx.x & 31) != 0) return;
  int ws = 0, n = 0;
  uint32_t wph = 0;
#pragma unroll 1
  for (int pb = 0; pb < 2; ++pb) {
	const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1, NAT, g1 > 0 ? (S.jC[(g1 - 1) >> 9] + 7) >> 3 : 0);
	const int ubl = pb ? 4 : 5;
	const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
	for (int i = 0, gs = sp; i < g1 - g0; ++i, ++gs, ++n) {
	  if (gs == g1) gs = g0;
	  const int u = gs >> 4, st = gs & 15;
	  const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
	  if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
#if OKC_R6E

	  if (OKC_R6E == 1 || OKC_R6E == 4) { if (n == 1) mbar_wait(S.bars + R6E_BAR, 0); }
	  if (OKC_R6E == 2) { if (n == 2) mbar_wait(S.bars + R6E_BAR, 0); }
	  if (OKC_R6E == 3) { if (n == 1) mbar_wait(S.bars + BW_F, 0); }
	  if (OKC_R6E == 4) { if (n == 2) mbar_wait(S.bars + BW_F, 0); }
#endif
	  uint64_t* bar = S.bars + BW_F + ws;
	  const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)UNIT_GS;
#if OKC_SC5 && OKC_SC5L == 2 && OKC_SC5BC
	  const bool bcopy = i == 0 || gs == g0 || st == 0;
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
	  {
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

  asm volatile("bar.sync 7, %0;\n" ::"n"(NT + 32) : "memory");
  if ((threadIdx.x & 31) == 0) {
	if constexpr (NAT) r18c_ranges(p, S);
	else wgs_ranges(p, S);
  }
  __syncwarp();
  WS_JOIN();
  if ((threadIdx.x & 31) != 0) return;
#if R18C_SG
  [[maybe_unused]] const int r18c_nsg = R18C_SGK(NAT) ? r18c_count<NAT>(S) : 0;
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
	  if (gs == g1) gs = g0;
	  const int u = gs >> 4, st = gs & 15;
	  const int j = u >> ubl;
#if R18C_SG
	  if constexpr (R18C_SGK(NAT)) {
		if (!pb && i < r18c_nsg) { if (++xs == WGS_NX) { xs = 0; xph ^= 1; } continue; }
	  }
#endif
	  if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
	  if (j != curj) {
		curj = j;
		npad = ((S.jC[j] + 7) >> 3) << 3;
		jb = xsrc + (size_t)S.jrow[j] * HD;
		if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire((w4a_reg() + W4A_FXR) + j) < npad) __nanosleep(32); }
	  }

	  if (pb && !(OKC_WGSX & 8)) { while (ld_acquire((w4a_reg() + W4A_FDAS) + j * 16 + st) < 8) __nanosleep(32); }
	  uint64_t* bar = S.bars + BX_F + xs;
	  const uint32_t bytes = (uint32_t)npad * 512u;
	  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
	  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
				   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
#if OKC_R6E
	  if (n == 0) mbar_arrive1(S.bars + R6E_BAR);
#endif
	  if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
	}
  }
#if OKC_W4AE

  {
	const int old = atomicAdd(p.flg + 2 + (S.gen & 1), 1);
	if (old == (int)gridDim.x - 1) atomicAdd(p.flg, 1);
  }
#endif
}

__device__ void wgs_gather(const Params& p, Smem& S) {
  const int tid = threadIdx.x, nj = S.njF + S.njS;
  const int R = S.jrow[nj];
  const float rG = __fdividef(1.f, (float)gridDim.x);
  const int q0 = muldiv_g(R, blockIdx.x, gridDim.x, rG), q1 = muldiv_g(R, blockIdx.x + 1, gridDim.x, rG);
  int j = 0;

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
		{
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
  if (tid == 0) {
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

template <bool NAT>
__device__ __forceinline__ int r18c_count(const Smem& S) {
  if ((OKC_R18C & 16) && !NAT) return 0;
  const int g0 = S.wgr[0], g1 = S.wgr[1], nmax = min(R18C_NSG, g1 - g0);
  int k = 0;
  if (nmax > 0) {
	int gs = wgs_split(0, g0, g1, NAT, g1 > 0 ? (S.jC[(g1 - 1) >> 9] + 7) >> 3 : 0), tot = 0;
	for (; k < nmax; ++k) {
	  tot += ((S.jC[gs >> 9] + 7) >> 3) << 8;
	  if (tot > R18C_GB * R18C_CP) break;
	  if (++gs == g1) gs = g0;
	}
  }
  return k;
}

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

	  const uint32_t xr = smem_u32(ring + WGS_NS * UNIT_BYTES);
	  const int r7 = t & 7, kn0 = ((t >> 3) & 31) * 8;
	  const int kp0 = ((kn0 & ~0x36) | ((kn0 & 0x06) << 3) | ((kn0 & 0x30) >> 3)) >> 1;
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
	  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");

	  uint32_t old;
	  asm volatile("atom.acq_rel.cta.shared::cta.add.u32 %0, [%1], 1;\n" : "=r"(old) : "r"(smem_u32(S.bars + R18C_CNT)) : "memory");
	  if (old == R18C_CP - 1)
		for (int n = 0; n < nsg; ++n) mbar_arrive1(S.bars + BX_F + n);

	}
	R18C_SGST();
  }
}
#endif

struct WgsPend { int kind, u, slot, nst; };
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  if (!PB) {

	const int orig_col = r16 * 8 + g;
	const int col = (orig_col & ~0x36) | ((orig_col & 0x06) << 3) | ((orig_col & 0x30) >> 3);
	const int ntt = (cnt + 7) >> 3;
	const float gsc = p.gsA[e] * TWO62;
	__nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
	for (int h = 0; h < 2; ++h) {
	  const int tk = nt * 8 + 2 * t + h;
	  {
		const float gt = round_bf16(d4[h] * gsc), up = round_bf16(d4[2 + h] * gsc);
		const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
		st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
					 __float2bfloat16(tk < cnt ? probe_q(v) : 0.f));
	  }
	}
  } else {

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
  if (PB && pd.kind == 1) {
	if ((tid & 31) == 0) asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;\n" ::"l"((w4a_reg() + W4A_FDB) + j) : "memory");
	pd.kind = 0;
	return;
  }
#endif
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
  if (pd.kind == 1) {

	if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(PB ? (w4a_reg() + W4A_FDB) + j : (w4a_reg() + W4A_FDAS) + j * 16 + (ub >> 1)), "r"((OKC_R18P && !PB) ? 1 + pd.nst : 1) : "memory");
	pd.kind = 0;
	return;
  }
  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;
  if constexpr (DF) {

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
  if (!PB || (OKC_W4AE && !OKC_R12A)) {
	asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
	if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(PB ? (w4a_reg() + W4A_FDB) + j : (w4a_reg() + W4A_FDAS) + j * 16 + (ub >> 1)), "r"(1) : "memory");
  }
#if OKC_R12A && OKC_R12H
  if (PB && (tid & 31) == 0)
	asm volatile("red.relaxed.gpu.global.add.s32 [%0], 1;\n" ::"l"((w4a_reg() + W4A_FDB) + j) : "memory");
#endif
}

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

__device__ __forceinline__ void r14d_acq(uint32_t wt, const int* flag) {
  asm volatile("{\n .reg .pred p;\n .reg .s32 c;\n mov.s32 c, 0;\n setp.eq.u32 p, %0, 0;\n @p ld.shared.s32 c, [%1];\n"
			   " setp.ne.s32 p, c, 0;\n @p fence.acq_rel.gpu;\n}\n"
			   ::"r"(wt), "r"((unsigned)__cvta_generic_to_shared(flag)) : "memory");
}
#if OKC_R14D & 8

__device__ __forceinline__ float* r14d_sp(const Params& p) { return p.ybuf + (size_t)EMAX * HD + WGS_FIXF; }
__device__ __forceinline__ float r14d_addftz(float a, float b) {
  float r;
  asm("add.rn.ftz.f32 %0, %1, %2;\n" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
template <int NTT>
__device__ __forceinline__ void r14d_sp_merge(float* spb, float (&d)[WGS_NT][4]) {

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

__device__ __forceinline__ void r8a_cnt_peek(const int* fc, int want, int* flag, uint32_t wt) {
  asm volatile("{\n .reg .pred p, q;\n .reg .s32 c;\n mov.s32 c, 0;\n setp.eq.u32 p, %0, 0;\n @p ld.acquire.gpu.global.b32 c, [%1];\n"
			   " setp.eq.s32 q, c, %2;\n selp.s32 c, 1, 0, q;\n @p st.shared.s32 [%3], c;\n}\n"
			   ::"r"(wt), "l"(fc), "r"(want), "r"((unsigned)__cvta_generic_to_shared(flag)) : "memory");
}
__device__ __forceinline__ float r8a_addftz(float a, float b) {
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
  constexpr bool MRG = PB ? ((OKC_R8MRG & 2) != 0) : ((NAT && (OKC_R8MRG & 1) != 0) || (!NAT && R14E_MH));

  const bool mcand = (!PB && !NAT) ? (NTT <= R14E_NATMAX ? s0 == 0 : s1 == 16) : (s0 == 0);
  const uint32_t k16c = 16u + p.zero;
#if OKC_SC6
  const uint32_t c6c = SC6C + p.zero;
  (void)g;
#endif
#if OKC_SC5

  uint32_t kk5 = 0;
  const uint32_t m5 = 0x00800800u + (OKC_SC5M ? p.zero : 0u);
  (void)g;
#endif
  const uint32_t xring_s = smem_u32(ring + WGS_NS * UNIT_BYTES);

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
  constexpr bool R18A = !PB && R18SPA && NTT <= R18SPAN && ((R18SPAK >> (NAT ? 1 : 0)) & 1);
  const bool r14t = slot >= 0 && mcand && !((PB || R18A) && ((S.r14sp >> (PB ? 0 : 2)) & 1));
#else
  const bool r14t = slot >= 0 && mcand;
#endif
  float d[WGS_NT][4];

  constexpr int GS = wgs_gs<NTT, NAT>();
  static_assert(GS == 2 || GS == 4, "k16 steps per commit group");
  constexpr int FCI = OKC_WGSFCI * OKC_WGSGS / GS;
  uint32_t af[2][GS][4];
  int prev = -1;

  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * WGS_PIECE;

  auto stage = [&](auto first) {
	constexpr bool FIRST = decltype(first)::value;

	const int ws = seq % WGS_NS, xs = seq % WGS_NX;
	const uint32_t wpar = (uint32_t)(seq / WGS_NS) & 1u, xpar = (uint32_t)(seq / WGS_NX) & 1u;

	wgs_wait(S.bars + BW_F + ws, wpar, 3000000 + seq);
	const unsigned char* pc = pc0 + ws * UNIT_BYTES;
#if OKC_SC5
	if constexpr (FIRST)
	  kk5 = (uint32_t)ring[ws * UNIT_BYTES + 4 * WGS_PIECE + wg * 4 + wp] * 0x00100010u + 0x5C005C00u;
#endif
	wgs_wait(S.bars + BX_F + xs, xpar, 4000000 + seq);
	const uint64_t xd = xd0 + (uint64_t)(uint32_t)(xs * (WGS_XS >> 4));

	uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);
#if OKC_SC6

	const uint32_t scw = *reinterpret_cast<const uint32_t*>(pc + 8192 + (wp * 32 + lane) * 4);
	const uint32_t sch = *reinterpret_cast<const unsigned short*>(pc + 8192 + 512 + (wp * 32 + lane) * 2);
#elif OKC_SC5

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

		if (FIRST && ci == FCI && pd.kind) wgs_flush<PB>(p, S, pd);
	  }
	}
	prev = xs;
	if constexpr (FIRST && R14PK) {
	  asm volatile("{\n .reg .pred p, q;\n .reg .s32 c;\n setp.ne.u32 p, %0, 0;\n setp.eq.s32 q, %1, %2;\n selp.s32 c, 1, 0, q;\n"
				   " @p st.shared.s32 [%3], c;\n}\n"
				   ::"r"((wt == 0 && r14t) ? 1u : 0u), "r"(r14c), "r"(16 - (s1 - s0)),
				   "r"((unsigned)__cvta_generic_to_shared(&S.uslot[4 + wg])) : "memory");
	}

	++seq;

  };
#if OKC_R8MRG

  if constexpr (R14PK) {
	asm volatile("{\n .reg .pred p;\n setp.ne.u32 p, %1, 0;\n @p ld.relaxed.gpu.global.b32 %0, [%2];\n}\n"
				 : "+r"(r14c) : "r"((wt == 0 && r14t) ? 1u : 0u), "l"(wgs_cnt(p, PB) + (r14t ? slot : 0) * 4 + wg) : "memory");
  } else if constexpr (MRG) { if (r14t) r8a_cnt_peek(wgs_cnt(p, PB) + slot * 4 + wg, 16 - (s1 - s0), &S.uslot[4 + wg], wt); }
#endif
  stage(std::true_type{});
#pragma unroll 1
  for (int st = s0 + 1; st < s1; ++st) stage(std::false_type{});

  wg_wait<0>();
  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);
  if (OKC_WGSX & 8) { if (d[0][0] == 1234.5f) S.wglast[0] = 7; return; }
#if OKC_R14D & 8
  bool r14sm = false;
  if constexpr (PB || R18A) {
	if (slot >= 0) {
	  const int r14f = PB ? S.r14sp : (S.r14sp >> 2);
	  float* spb = r14d_sp(p) + (PB ? (size_t)0 : (size_t)WGS_SLOTS * 4 * WGS_FIXW) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
	  if (s0 != 0 && s1 == 16 && (r14f & 2)) {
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
  if (slot >= 0 && !r14sm) {
#else
  if (slot >= 0) {
#endif
	float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#if OKC_R8MRG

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
  if (!PB || (OKC_W4AE && (!OKC_R12A || OKC_R12H))) pd = WgsPend{1, u, -1, 0};
}
template <bool PB, bool NAT>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {

  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1, NAT, g1 > 0 ? (S.jC[(g1 - 1) >> 9] + 7) >> 3 : 0), ge = g1;;) {
	if (gs >= ge) {
	  const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1, NAT, a1 > 0 ? (S.jC[(a1 - 1) >> 9] + 7) >> 3 : 0);
	  if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
	}
	const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));

#if OKC_SCHEDCACHE
	const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : S.sched_owner[PB]);
#else
	const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));
#endif
	const int ntt = (S.jC[u >> UBL] + 7) >> 3;
#if OKC_R18P
	const bool r18cy = !PB && pd.kind == 0 && pd.slot == -2;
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

	if (!PB && pd.kind == 1) {
	  if (r18cy) pd.nst = 1;
	  else if ((u & 1) == 0 && s1 - s0 == 16 && gs + 32 <= ge) pd = WgsPend{0, u, -2, 1};
	}
#endif
	gs += s1 - s0;
  }
  wgs_flush<PB>(p, S, pd);
}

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

__device__ __forceinline__ int wgs_stage_at(const Smem& S, int nj, int pb, uint32_t x) {
  if (nj == 0) return 0;
  const int* pre = pb ? S.wcpB : S.wcp;
  int lo = 0, hi = nj;
  while (hi - lo > 1) { const int mid = (lo + hi) >> 1; if ((uint32_t)pre[mid] <= x) lo = mid; else hi = mid; }
  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);
  return (lo << (9 - pb)) + (int)((x - (uint32_t)pre[lo]) / cs);
}
__device__ __forceinline__ void wgs_range(const Smem& S, int nj, int pb, int c, int G, int& g0, int& g1) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  g0 = wgs_stage_at(S, nj, pb, tot * (uint32_t)c / (uint32_t)G);
  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);
}

__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G);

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

  const uint32_t x0 = tA * c / G, x1 = tA * (c + 1) / G, x2 = tB * c / G, x3 = tB * (c + 1) / G;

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
  {

	static_assert(OKC_SCHEDCACHE, "r14d SP uses sched_owner");
	const int g0 = S.wgr[2], g1 = S.wgr[3], ue = ((g1 - 1) >> 4) << 4;
	const bool spT = g0 < g1 && (g1 & 15) != 0 && ue >= g0 && wgs_cta_of(S, 1, ue + 15, gridDim.x) == (int)blockIdx.x + 1;
	const bool spH = g0 < g1 && (g0 & 15) != 0 && g1 >= (g0 & ~15) + 16 && S.sched_owner[1] == (int)blockIdx.x - 1;
	S.r14sp = (spT ? 1 : 0) | (spH ? 2 : 0);
#if OKC_R18B & 32
	{
	  const int a0 = S.wgr[0], a1 = S.wgr[1], ua = ((a1 - 1) >> 4) << 4;
	  const bool aT = a0 < a1 && (a1 & 15) != 0 && ua >= a0 && wgs_cta_of(S, 0, ua + 15, gridDim.x) == (int)blockIdx.x + 1;
	  const bool aH = a0 < a1 && (a0 & 15) != 0 && a1 >= (a0 & ~15) + 16 && S.sched_owner[0] == (int)blockIdx.x - 1;
	  S.r14sp |= (aT ? 4 : 0) | (aH ? 8 : 0);
	}
#endif
  }
#endif
}

__device__ __noinline__ void r18c_ranges(const Params& p, Smem& S) {
  r22a_ranges_body(S);
}

__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {
  const uint32_t tot = pb ? S.wtotB : S.wtot;
  const int j = s >> (9 - pb);
  const uint32_t xe = (uint32_t)(pb ? S.wcpB : S.wcp)[j] + (uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);
#if OKC_SCHEDCACHE
  static_assert((uint64_t)JMAX * 512 * 255 * WGS_SLOTS < (1ull << 32), "scheduler products");
  int c = (int)((xe * (uint32_t)G - 1u) / tot);
#else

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

#if OKC_TINY
  if (nF > 0) __trap();
#else
  if (nF > 0) { if (BIG) fat_stream<PB, true>(p, S, xbuf, nF, ubs); else fat_stream_ni<PB>(p, S, xbuf, nF, ubs); }
#endif
  const int G = gridDim.x, c = blockIdx.x;
  int v0, v1;
  const int nSs = nS - dyn_pool(nS, G);
  skinny_split<BIG, PB>(nSs, nF, G, c, v0, v1);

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

__device__ __forceinline__ float* ss_cur() {
#if OKC_WGS
  unsigned long long v;
  asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->ssp)));
  return reinterpret_cast<float*>(v);
#else
  return reinterpret_cast<const Smem*>(smem_raw)->ssp;
#endif
}
#if OKC_W4AE

__device__ __forceinline__ int* w4a_reg() {
  unsigned long long v;
  asm volatile("ld.volatile.shared.u64 %0, [%1];\n" : "=l"(v) : "r"(smem_u32(&reinterpret_cast<const Smem*>(smem_raw)->w4reg)));
  return reinterpret_cast<int*>(v);
}
#endif
#if OKC_R12C

static_assert(!OKC_R12C || (OKC_R11S && OKC_WS && OKC_TINY && !OKC_WGS && OKC_WSH > 1), "OKC_R12C: skinny WS builds with the sentinel handoff");
static_assert(!OKC_R12C || OKC_SPLIT || OKC_R12CR == 64, "r17b: TINY / TINY2 keep the 64-row layout");
static_assert(R12C_NC == 4 && RB_B == NT && ID / 32 <= NT && (ID / 32 & (ID / 32 - 1)) == 0, "r12c: one partial per thread and route");
__device__ __forceinline__ void r12c_end(const Params& p, Smem& S, void* xbuf) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  if (tid == 0) {
	const int t = atomicAdd(p.ctr + 6, 1);
	if (t == (int)gridDim.x - 1) p.ctr[6] = 0;
	S.r12t = t;
  }
  CTA_SYNC();
  const int it = S.r12t;
  if (it >= p.M * R12C_NC) return;

  static_assert(NW == 8 && HD / R12C_NC == 8 * 32 * 4 && RB_B == 2 * 32 * 4, "r12c: warp = route slot, lane = 8 x 4 columns");
  const int tk = it >> 2, c = it & 3;
  const int q = S.pos[tk * 8 + warp];
  const uint32_t has = q >= 0 ? 1u : 0u;
  const float wt = q >= 0 ? __ldg(p.topk_w + tk * 8 + warp) : 0.f;
  const size_t qq = q >= 0 ? (size_t)q : 0;
  float* ys = p.ybuf + qq * HD + c * (HD / R12C_NC) + lane * 4;
  float* ps = R12C_PART(p) + (qq * R12C_NC + c) * RB_B + lane * 4;
  uint4* is = reinterpret_cast<uint4*>(p.inter + qq * ID) + c * (ID / 32) + lane;
  float* stg = reinterpret_cast<float*>(xbuf);
  int par = 0;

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
  r12c_load();
#pragma unroll 1
  for (;;) {
	const uint32_t bad = r12c_bad();
	float s = ((__uint_as_float(pq[0].x) + __uint_as_float(pq[0].y)) + (__uint_as_float(pq[0].z) + __uint_as_float(pq[0].w))) +
			  ((__uint_as_float(pq[1].x) + __uint_as_float(pq[1].y)) + (__uint_as_float(pq[1].z) + __uint_as_float(pq[1].w)));
#pragma unroll
	for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
	const float r = wt * rsqrtf(s * (1.f / HD) + 1e-8f);
	float* sw = stg + par * (NW * 1024) + warp * 1024 + lane * 4;
#pragma unroll
	for (int k = 0; k < 8; ++k)
	  *reinterpret_cast<float4*>(sw + k * 128) = make_float4(r * __uint_as_float(y[k].x), r * __uint_as_float(y[k].y),
															 r * __uint_as_float(y[k].z), r * __uint_as_float(y[k].w));
	uint32_t any;
	asm volatile("{\n .reg .pred q, r;\n setp.ne.u32 q, %1, 0;\n bar.red.or.pred r, 1, %2, q;\n selp.u32 %0, 1, 0, r;\n}\n"
				 : "=r"(any) : "r"(bad), "n"(NT) : "memory");
	const float* sr = stg + par * (NW * 1024) + tid * 4;
	float4 acc = *reinterpret_cast<const float4*>(sr);
#pragma unroll
	for (int w = 1; w < NW; ++w) {
	  const float4 v = *reinterpret_cast<const float4*>(sr + w * 1024);
	  acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
	}
	__nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y), o1 = __floats2bfloat162_rn(acc.z, acc.w);
	const uint32_t done = any ? 0u : 1u;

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

  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#if R14B_PRE

#if R14B_GEN

  int r14gen = 0;
  if (tid < NT) r14gen = *reinterpret_cast<volatile const int*>(p.flg);
#endif
  if (tid < NT) {
	for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
	  asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
	if (tid < (p.M * 32 + 127) / 128)
	  asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.topk_ids) + (size_t)tid * 128));
  }
  if (tid == 0) {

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

	const int gen = *reinterpret_cast<volatile const int*>(p.flg);
	S.gen = gen;
	S.ssp = p.ss;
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

	asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(OKC_WGSPREG));
	if (tid >= NT + 64) return;
#endif
	if constexpr (BIG) {
	  if (tid < NT + 32) wgs_wproducer<!BIG>(p, S, reinterpret_cast<unsigned char*>(xbuf));
	  else wgs_xproducer<!BIG>(p, S, reinterpret_cast<unsigned char*>(xbuf));
	} else {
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

  if (tid >= NT - 32) {
	const int ln = tid & 31;
#if OKC_SPLIT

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
	  const int jj = (v01 + i) >> RB_A_LOG;
	  fex[i] = i < n1 ? __ffs(__ballot_sync(0xffffffffu, jincl > jj)) - 1 : 0;
	}
#elif OKC_F1EARLY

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
	for (int i = ln + 64; i < E8; i += 32) {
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
	  const int nS = __popc(m) * RB_A - dyn_pool(__popc(m) * RB_A, gridDim.x);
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

  for (int li = blockIdx.x * NT + tid; li < p.M * (HD * 2 / 128); li += gridDim.x * NT)
	asm volatile("prefetch.global.L2 [%0];\n" ::"l"(reinterpret_cast<const char*>(p.x) + (size_t)li * 128));
#endif
#if !R14B_NOLUT
  for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {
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

#if OKC_W4AE

	const int gen = *reinterpret_cast<volatile const int*>(p.flg);
	S.gen = gen;
	S.ssp = p.ss;
	int* fl = p.flg + 8 + (gen & 1) * W4A_FSTR;
	S.w4reg = fl;
#elif OKC_R12C && !OKC_SPLIT

	S.gen = 0;
	S.ssp = p.ss;
#else
	const int gen = *reinterpret_cast<volatile const int*>(p.ctr + 3);
	S.gen = gen;
	S.ssp = (gen & 1) ? p.ss1 : p.ss;
#endif
  }
#endif
#if SKDYN && !R14B_NOLUT
  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
#endif
  route(p, S);
#if R14B_B7
  static_assert(OKC_WGSPR, "r14b bar 7 at the job table: the x producer computes the ranges");
#endif
#if R14B_GEN
  if (tid == 0) {
	S.gen = r14gen;
	S.ssp = p.ss;
	S.w4reg = p.flg + 8 + (r14gen & 1) * W4A_FSTR;
  }
#endif
#if OKC_WGS && OKC_WGSPR && !R14B_B7
  __threadfence_block();
  asm volatile("bar.arrive 7, %0;\n" ::"n"(NT + 32) : "memory");
#endif
  DBG(1);
#if OKC_W4AE
  {
#if R14B_GEN
	const int r14g = r14gen;
#else
	const int r14g = S.gen;
#endif
	int* ofl = p.flg + 8 + ((r14g + 1) & 1) * W4A_FSTR;
	for (int i = blockIdx.x * NT + tid; i < W4A_FSTR; i += gridDim.x * NT) ofl[i] = 0;
	if (blockIdx.x == 0 && tid == 0) p.flg[2 + ((r14g + 1) & 1)] = 0;
  }
#if OKC_R12A && OKC_R12PF

#if R14B_PFWG1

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
#elif !(OKC_R12C && !OKC_SPLIT)
  {
	float* other = (S.gen & 1) ? p.ss : p.ss1;
	for (int i = blockIdx.x * NT + tid; i < EMAX; i += gridDim.x * NT) other[i] = 0.f;
	if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
  }
#endif
#if OKC_WS
  if (tid == 0) {
	const int G = gridDim.x, c = blockIdx.x;
	const float rG = __fdividef(1.f, (float)G);
	const int nA = S.njS * RB_A, nB = S.njS * RB_B;
	S.wsr[0] = muldiv_g(nA, c, G, rG); S.wsr[1] = muldiv_g(nA, c + 1, G, rG);
	S.wsr[2] = muldiv_g(nB, c, G, rG); S.wsr[3] = muldiv_g(nB, c + 1, G, rG);
  }
  WS_JOIN();
#endif
#if OKC_WGS
  if (tid < 32) {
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

#if R18C_SG && R18C_SGW
  static_assert(R18C_CNT > R6E_BAR && R18C_CNT < 24, "r18c: a free barrier word");
  if constexpr (R18C_SGK(!BIG)) { if (tid == 0) *reinterpret_cast<volatile uint32_t*>(S.bars + R18C_CNT) = 0u; }
#endif
  wgs_gather(p, S);
  DBG(7);
  WS_JOIN();
  DBG(6);
#if R18C_SG
  if constexpr (R18C_SGK(!BIG)) r18c_selfgather<!BIG>(p, S, reinterpret_cast<unsigned char*>(xbuf));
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
  WS_JOIN();
#endif

  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#if OKC_R12A && !OKC_W4AE
#error "OKC_R12A needs the barrier-free WGS kernel end (OKC_W4AE)"
#endif
#if OKC_W4AE

  STAMP(10);
  {
	static_assert(HD == NT * 8, "8 columns per thread");
	float* cache = reinterpret_cast<float*>(xbuf);
	float* red = cache + 8 * HD;
	static_assert(WGS_NS * UNIT_BYTES + WGS_NX * WGS_XS >= (8 * HD + (NW + 1) * 8) * sizeof(float), "retired rings fit rows");
	const int lane = tid & 31, warp = WARP_IDX(tid);
	const int sl = tid / 64, rt = tid % 64;
	STAMP(16);
#pragma unroll 1
	for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
	  const bool t1 = tk == blockIdx.x;
	  if (t1) STAMP(24); else STAMP(26);

#if   OKC_R12A

	  float wv = 0.f;
	  if (tid < 8 && S.pos[tk * 8 + tid] >= 0) wv = __ldg(p.topk_w + tk * 8 + tid);
	  constexpr int R12N = HD / (64 * 4);
	  static_assert(R12N <= 32, "poll mask");
	  const int qs = S.pos[tk * 8 + sl];
	  float sum = 0.f;
	  uint4 yv[R12N];
#if OKC_R12H
	  if (tid < 8) {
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
	  CTA_SYNC();
	  if (t1) STAMP(20); else STAMP(21);
	}
  }
#else
#if OKC_R12C
  r12c_end(p, S, xbuf);
#else

#if OKC_FINPF && OKC_FINCOL && !OKC_WGS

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

  {
	const int G = gridDim.x, i0 = blockIdx.x * NT + tid;
	if (i0 < 2) p.ctr[i0] = 0;
	for (int i = i0; i < JMAX; i += G * NT) p.doneA[i] = 0;
#if OKC_R11S
	{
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
	  CTA_SYNC();
	}
  }
#else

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
	  CTA_SYNC();
	}
  }
#endif
#elif OKC_FINCOL

  constexpr int FSEG = HD / (NT * 4);
  int it0 = blockIdx.x;
  if (hasp) {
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
#endif
#endif
  DBG(5);
}

}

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

static int g_okc_pdl = 0;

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
  if (SKS6_A) p.wAu = (const unsigned char*)w[14].data_ptr();
  if (SKS6_B) p.wBu = (const unsigned char*)w[15].data_ptr();
#endif
#if OKC_SKS5
  TORCH_CHECK(w.size() > 17 && w[16].numel() > 0 && w[17].numel() > 0, "OKC_SKS5 needs the 5-bit skinny unit copies (w[16], w[17])");
  if (SKS5_A) p.wAu = (const unsigned char*)w[16].data_ptr();
  if (SKS5_B) p.wBu = (const unsigned char*)w[17].data_ptr();
#endif
  if (w.size() > 13) { p.wAn = (const unsigned char*)w[12].data_ptr(); p.wBn = (const unsigned char*)w[13].data_ptr(); }
  else { p.wAn = p.wAf; p.wBn = p.wBf; }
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
  p.ybuf = (float*)scratch[6].data_ptr();
#endif
  p.inter = (__nv_bfloat16*)scratch[2].data_ptr();
#if OKC_R11S
  TORCH_CHECK(scratch.size() > 4 && (size_t)scratch[4].numel() >= (size_t)p.M * 8 * okc::ID,
			  "OKC_R11S needs the sentinel x rows (scratch[4]) and M <= 8");
  p.inter = (__nv_bfloat16*)scratch[4].data_ptr();
#endif
#if OKC_R12C
  TORCH_CHECK(scratch.size() > 5 && (size_t)scratch[5].numel() >= (size_t)OKC_R12CR * okc::HD + (size_t)OKC_R12CR * 4 * okc::RB_B && p.M * 8 <= OKC_R12CR,
			  "OKC_R12C needs the sentinel ybuf / partial rows (scratch[5]) and M * 8 <= OKC_R12CR");
  p.ybuf = (float*)scratch[5].data_ptr();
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
KM1P_CPP_SRC = r'''
#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
'''
KM1P_MAIN_DEFINES = ('-DOKC_R18C=25', '-DOKC_R14B=107', '-DOKC_NW=16', '-DOKC_FAST1=0', '-DOKC_EPI4=0', '-DOKC_WGS=1', '-DOKC_ROUTEFINAL=1', '-DOKC_SCHEDCACHE=1', '-DOKC_JOINTBAR=0', '-DOKC_SC5=1', '-DOKC_SC5L=2', '-DOKC_SC5BC=1', '-DOKC_R6E=0', '-DOKC_R8MRG=3', '-DOKC_R14D=8', '-DOKC_R18B=32', '-DOKC_R12A=1', '-DOKC_R12SF=1', '-DOKC_R12PF=1', '-DOKC_R18P=1')
KM1P_FALLBACK_DEFINES = ('-DOKC_CPF=0', '-DOKC_CPFF=0', '-DOKC_DYNK=7', '-DOKC_EARLYN=2', '-DOKC_EPI4=0', '-DOKC_FCOSTB=35', '-DOKC_FCOSTBB=36', '-DOKC_FINCOL=0')
KM1P_SC6_BASE = 0x40
KM1P_SC5_LAYOUT = 2
KM1P_W4A_FLG = 8 + 2 * 2048
KM1P_SLOTS, KM1P_FIXW = 160, 4096
KM1P_SP_AREAS = 2
KM1P_FIXF = 2 * KM1P_SLOTS * 4 * KM1P_FIXW + 2 * KM1P_SLOTS * 4 + 136 * 16
KM1P_XROWS = _MA_EMAX + 8 * (32 + _MA_EMAX // 32 + 8)
_KM1P = {}


def _km1p_split_nibbles(codes, rows):
	c = codes.index_select(0, rows)
	nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
	return nib, c.shape[0]


def _km1p_scatter_code_bits(word, code, reg, up):
	for b in range(4):
		word |= ((code >> b) & 1) << _POS[(reg, up, b)]
	return word


def _km1p_pack_codes_nat(codes, rows):
	nib, R = _km1p_split_nibbles(codes, rows)
	k = torch.arange(D_EXPERT, device=codes.device)
	perm = (k & ~0x36) | ((k & 0x06) << 3) | ((k & 0x30) >> 3)
	nib = nib.index_select(-1, perm)
	nb = R // 16
	n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)
	n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
	word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
	for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
		for up in range(2):
			code = n[..., h, q, up]
			word = _km1p_scatter_code_bits(word, code, Rg, up)
	word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
	return word.contiguous().view(-1)


def _km1p_wgs_copy(codes, sf, rows):
	wn = _km1p_pack_codes_nat(codes, rows)
	R = rows.numel()
	nb, nub = R // 16, R // 256
	w = wn.view(nb, 8, 8, 8, 4, 4)
	w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
	w = w.view(nub, 4, 4, 16, 4, 4, 32)
	w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
	cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
	s = sf.view(torch.uint8).index_select(0, rows)
	s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)
	s = s.permute(0, 5, 1, 6, 2, 4, 7, 3).contiguous().view(nub, 16, 4, 1024)
	return torch.cat([cb, s], dim=3).contiguous().view(-1)


def _km1p_sc6_base(*sfs):
	for sf in sfs:
		b = sf.contiguous().view(torch.uint8)
		if int(b.min()) < KM1P_SC6_BASE or int(b.max()) > 0x7E:
			return None
	return KM1P_SC6_BASE


def _km1p_sc6_group(idx):
	def half(i):
		w = i[..., 0] | ((i[..., 3] & 3) << 6) | ((i[..., 2] >> 4) << 8) | (i[..., 1] << 10)
		h = (i[..., 3] >> 2) | ((i[..., 2] & 15) << 4)
		return w, h
	wl, hl = half(idx[..., 0])
	wh, hh = half(idx[..., 1])
	return wl | (wh << 16), hl | (hh << 8)


def _km1p_sc6_ungroup(w, h):
	def half(w, h):
		return torch.stack([w & 63, (w >> 10) & 63, ((h >> 4) & 15) | (((w >> 8) & 3) << 4), ((w >> 6) & 3) | ((h & 15) << 2)], -1)
	return torch.stack([half(w & 0xFFFF, h & 0xFF), half((w >> 16) & 0xFFFF, (h >> 8) & 0xFF)], -1)


def _km1p_sc6_wgs(blob8, base):
	b = blob8.view(-1, 9216)
	n = b.shape[0]
	s = b[:, 8192:].to(torch.int64).view(n, 4, 4, 8, 4, 2) - base
	idx = s.permute(0, 2, 3, 4, 1, 5).contiguous().view(n, 4, 32, 4, 2)
	w, h = _km1p_sc6_group(idx)
	r1 = torch.where(w >= 2**31, w - 2**32, w).to(torch.int32).contiguous().view(torch.uint8).view(n, 512)
	r2 = torch.where(h >= 2**15, h - 2**16, h).to(torch.int16).contiguous().view(torch.uint8).view(n, 256)
	return torch.cat([b[:, :8192], r1, r2], dim=1).contiguous().view(-1)


def _km1p_sc6_wgs_unpack(blob6, base):
	b = blob6.view(-1, 8960)
	n = b.shape[0]
	w = b[:, 8192:8704].contiguous().view(torch.int32).to(torch.int64).view(n, 4, 32) & 0xFFFFFFFF
	h = b[:, 8704:].contiguous().view(torch.int16).to(torch.int64).view(n, 4, 32) & 0xFFFF
	idx = _km1p_sc6_ungroup(w, h).view(n, 4, 8, 4, 4, 2)
	sc = (idx.permute(0, 4, 1, 2, 3, 5) + base).to(torch.uint8).contiguous().view(n, 1024)
	return torch.cat([b[:, :8192], sc], dim=1).contiguous().view(-1)


def _km1p_sc5_fits(sf, rows):
	b = sf.contiguous().view(torch.uint8).index_select(0, rows).view(-1, 16 * sf.shape[1])
	return int((b.amax(1).to(torch.int32) - b.amin(1).to(torch.int32)).max()) <= 31


def _km1p_sc5_wgs(blob8, layout=None):
	layout = KM1P_SC5_LAYOUT if layout is None else layout
	b = blob8.view(-1, 16, 4, 9216)
	nub = b.shape[0]
	s = b[..., 8192:].to(torch.int64).view(nub, 16, 4, 4, 4, 8, 4, 2)
	base = s.amin(dim=7).amin(dim=6).amin(dim=5).amin(dim=3).amin(dim=1)
	idx = s - base[:, None, :, None, :, None, None, None]
	assert int(idx.max()) <= 31, "5-bit offsets need every 16-row block to span <= 32 scale bytes"
	idx = idx.permute(0, 1, 2, 4, 5, 6, 3, 7)
	i, j = idx[..., 0], idx[..., 1]
	c = ((i[..., 3] & 15) ^ (i[..., 2] >> 1)) | (((j[..., 3] & 15) ^ (j[..., 2] >> 1)) << 4)
	w15 = (i[..., 3] >> 4) ^ ((c >> 4) & 1)
	w31 = j[..., 3] >> 4
	w = (i[..., 0] | (i[..., 1] << 5) | (i[..., 2] << 10) | (w15 << 15)
		 | (j[..., 0] << 16) | (j[..., 1] << 21) | (j[..., 2] << 26) | (w31 << 31))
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


def _km1p_sc5_wgs_unpack(blob5, bases, layout=None):
	layout = KM1P_SC5_LAYOUT if layout is None else layout
	stride = {0: 4 * 8832 + 16, 1: 4 * 8832 + 128, 2: 4 * 8832}[layout]
	b = blob5.view(-1, 16, stride)
	nub = b.shape[0]
	pc = b[..., :4 * 8832].reshape(nub, 16, 4, 8832)
	if layout == 2:
		base = bases.to(torch.int64).view(nub, 1, 4, 4).expand(nub, 16, 4, 4)
	else:
		base = b[..., 4 * 8832:4 * 8832 + 16].to(torch.int64).reshape(nub, 16, 4, 4)
		if layout == 1:
			assert int(b[..., 4 * 8832 + 16:].abs().sum()) == 0
	w = pc[..., 8192:8704].contiguous().view(torch.int32).to(torch.int64).view(nub, 16, 4, 4, 8, 4) & 0xFFFFFFFF
	c = pc[..., 8704:].to(torch.int64).reshape(nub, 16, 4, 4, 8, 4)
	i2, j2 = (w >> 10) & 31, (w >> 26) & 31
	i3 = ((c & 15) ^ (i2 >> 1)) | ((((c >> 4) & 1) ^ ((w >> 15) & 1)) << 4)
	j3 = (((c >> 4) & 15) ^ (j2 >> 1)) | (((w >> 31) & 1) << 4)
	ii = torch.stack([w & 31, (w >> 5) & 31, i2, i3], -1)
	jj = torch.stack([(w >> 16) & 31, (w >> 21) & 31, j2, j3], -1)
	idx = torch.stack([ii, jj], -1) + base[..., None, None, None, None]
	sc = idx.permute(0, 1, 2, 6, 3, 4, 5, 7).to(torch.uint8).contiguous().view(nub, 16, 4, 1024)
	return torch.cat([pc[..., :8192], sc], dim=3).contiguous().view(-1)


def _km1p_sks6_units(units):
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


def _km1p_sks5_units(units):
	u = units.view(-1, 36864)
	n = u.shape[0]
	sb = u[:, 32768:].reshape(n, 8, 32, 16)
	base = sb.amin(dim=3).amin(dim=2)
	idx = sb.to(torch.int32) - base[:, :, None, None].to(torch.int32)
	if int(idx.max()) > 31:
		return None
	idx = idx.to(torch.int64).view(n, 8, 32, 2, 4, 2)
	i, j = idx[..., 0], idx[..., 1]
	c = ((i[..., 3] & 15) ^ (i[..., 2] >> 1)) | (((j[..., 3] & 15) ^ (j[..., 2] >> 1)) << 4)
	w15 = (i[..., 3] >> 4) ^ ((c >> 4) & 1)
	w31 = j[..., 3] >> 4
	w = (i[..., 0] | (i[..., 1] << 5) | (i[..., 2] << 10) | (w15 << 15)
		 | (j[..., 0] << 16) | (j[..., 1] << 21) | (j[..., 2] << 26) | (w31 << 31))
	del idx, i, j
	w = w.permute(0, 1, 3, 2).contiguous()
	rw = torch.where(w >= 2**31, w - 2**32, w).to(torch.int32).contiguous().view(torch.uint8).view(n, 8, 256)
	rc = c.permute(0, 1, 3, 2).to(torch.uint8).contiguous().view(n, 8, 64)
	out = torch.cat([u[:, :32768], torch.cat([rw, rc], dim=2).view(n, 2560), base.contiguous(),
					 torch.zeros(n, 120, dtype=torch.uint8, device=u.device)], dim=1).contiguous()
	del w, rw, rc, c
	assert torch.equal(_km1p_sks5_unpack(out), u), "5-bit skinny scales do not round-trip"
	return out.view(-1)


def _km1p_sks5_unpack(blob):
	b = blob.view(-1, 35456)
	n = b.shape[0]
	assert int(b[:, 32768 + 2560 + 8:].to(torch.int32).abs().sum()) == 0
	base = b[:, 32768 + 2560:32768 + 2568].to(torch.int64)
	sc = b[:, 32768:32768 + 2560].reshape(n, 8, 320)
	w = sc[:, :, :256].contiguous().view(torch.int32).to(torch.int64).view(n, 8, 2, 32) & 0xFFFFFFFF
	c = sc[:, :, 256:].to(torch.int64).reshape(n, 8, 2, 32)
	i2, j2 = (w >> 10) & 31, (w >> 26) & 31
	i3 = ((c & 15) ^ (i2 >> 1)) | ((((c >> 4) & 1) ^ ((w >> 15) & 1)) << 4)
	j3 = (((c >> 4) & 15) ^ (j2 >> 1)) | (((w >> 31) & 1) << 4)
	ii = torch.stack([w & 31, (w >> 5) & 31, i2, i3], -1)
	jj = torch.stack([(w >> 16) & 31, (w >> 21) & 31, j2, j3], -1)
	v = torch.stack([ii, jj], -1) + base[:, :, None, None, None, None]
	s8 = v.permute(0, 1, 3, 2, 4, 5).to(torch.uint8).contiguous().view(n, 4096)
	return torch.cat([b[:, :32768], s8], dim=1).contiguous()


KM1P_TINY_DEFINES = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_L2H=1', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=2', '-DOKC_FINPF=1', '-DOKC_R8BD=1', '-DOKC_WSH=4', '-DOKC_R11S=1', '-DOKC_R12C=1', '-DOKC_R14A=4')
KM1P_TINY2_DEFINES = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=1', '-DOKC_FINPF=1', '-DOKC_R8BD=1', '-DOKC_WSH=4', '-DOKC_R11S=1', '-DOKC_R12C=1', '-DOKC_R14A=4', '-DOKC_SKS5=1')
KM1P_MID_DEFINES = ('-DOKC_NW=8', '-DOKC_TINY=1', '-DOKC_SPLIT=1', '-DOKC_CPF=0', '-DOKC_EPI4=0', '-DOKC_FAST1=2', '-DOKC_NACC=4', '-DOKC_UWARP=0', '-DOKC_WS=1', '-DOKC_WSB=1', '-DOKC_WSBL=2', '-DOKC_WSBLK=2', '-DOKC_FINPF=1', '-DOKC_R8BD=1', '-DOKC_WSH=4', '-DOKC_R11S=1', '-DOKC_R14A=4', '-DOKC_R12C=1', '-DOKC_R12CR=128', '-DOKC_SKS5=2', '-DOKC_R23C=3')


def _km1p_rows(dev):
	rb = torch.arange(D_EXPERT // 8, device=dev)
	g = torch.arange(8, device=dev)
	rowsA = torch.stack((8 * rb[:, None] + g[None, :], D_EXPERT + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
	return rowsA, torch.arange(D_EXPERT, device=dev)


def _km1p_sks5_fits(weights, rowsA, rowsB):
	for key, rows in (("w13_sf", rowsA), ("w2_sf", rowsB)):
		for e in range(LOCAL_EXPERTS):
			b = weights[key][e].contiguous().view(torch.uint8).index_select(0, rows).view(-1, 16, 8, 32)
			if int((b.amax(dim=3).amax(dim=1).to(torch.int32) - b.amin(dim=3).amin(dim=1).to(torch.int32)).max()) > 31:
				return False
	return True


def _km1p_pick(weights):
	rowsA, rowsB = _km1p_rows(weights["w13"].device)
	prmt = _ma_scales_prmt_exact(weights["w13_sf"], weights["w2_sf"])
	sfx = ("-DOKC_PRMTSC=1",) if prmt else ()
	base = _km1p_sc6_base(weights["w13_sf"], weights["w2_sf"]) if prmt else None
	main = KM1P_MAIN_DEFINES if prmt else KM1P_FALLBACK_DEFINES
	sc6 = base is not None and "-DOKC_SC5=1" in main
	sc5 = sc6 and all(_km1p_sc5_fits(weights["w13_sf"][e], rowsA) and _km1p_sc5_fits(weights["w2_sf"][e], rowsB)
					  for e in range(LOCAL_EXPERTS))
	skd = KM1P_TINY_DEFINES + KM1P_TINY2_DEFINES + KM1P_MID_DEFINES
	sks5 = prmt and any(x.startswith("-DOKC_SKS5=") for x in skd) and _km1p_sks5_fits(weights, rowsA, rowsB)
	sks6 = base is not None and (any(x.startswith("-DOKC_SKS6=") for x in skd)
								 or (not sks5 and any(x.startswith("-DOKC_SKS5=") for x in skd)))

	def pick(d):
		if not sks5:
			d = tuple("-DOKC_SKS6=" + x.split("=", 1)[1] if x.startswith("-DOKC_SKS5=") else x for x in d)
		d = tuple(x for x in d if sks6 or not x.startswith("-DOKC_SKS6"))
		d = tuple(x for x in d if sc5 or x == "-DOKC_SC5=1" or not x.startswith("-DOKC_SC5"))
		d = tuple(x for x in d if sc6 or not x.startswith("-DOKC_SC5"))
		if not sc5:
			d = tuple("-DOKC_SC6=1" if x == "-DOKC_SC5=1" else x for x in d)
		return d + sfx
	defs = {"tiny": pick(KM1P_TINY_DEFINES), "tiny2": pick(KM1P_TINY2_DEFINES), "mid": pick(KM1P_MID_DEFINES),
			"main": pick(main)}
	return defs, ("sc5" if sc5 else "sc6" if sc6 else "b8"), ("sks5" if sks5 else "sks6" if sks6 else "")


def _km1p_ext(defines):
	defines = tuple(defines) + ("-DOKC_DQ7=1",)
	if defines not in _KM1P:
		import hashlib
		major, minor = torch.cuda.get_device_capability()
		arch = f"{major}{minor}" + ("a" if major == 9 else "")
		_KM1P[defines] = load_inline(
			name="km1p_moe_" + hashlib.sha1((KM1P_CPP_SRC + KM1P_CUDA_SRC + repr(defines)).encode()).hexdigest()[:16]
				 + f"_sm{arch}_S2r",
			cpp_sources=KM1P_CPP_SRC,
			cuda_sources=KM1P_CUDA_SRC,
			functions=["okc_run", "okc_set_pdl"],
			extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo",
							   f"-DOKC_NS={3 if major >= 9 else 1}", f"-DOKC_NSF={3 if major >= 9 else 1}", *defines],
			verbose=False,
		)
		_KM1P[defines].okc_set_pdl(0)
	return _KM1P[defines]


def _km1p_start(weights):
	defs, form, sks6 = _km1p_pick(weights)
	jobs = {}
	for key, d in defs.items():
		errs = []

		def build(d=d, errs=errs):
			try:
				_km1p_ext(d)
			except Exception as ex:
				errs.append(ex)
		th = threading.Thread(target=build, daemon=True)
		th.start()
		jobs[key] = (d, th, errs)
	_KM1P["job"] = (jobs, form, sks6)
	print(f"[km1p] lead26 MoE: MAIN {'WGS ' + form if '-DOKC_WGS=1' in defs['main'] else 'mma.sync fallback'}, skinny "
		  f"{'PRMT' if '-DOKC_PRMTSC=1' in defs['tiny'] else 'LUT'} {sks6 or '8-bit'} units; 4 builds compiling",
		  flush=True)
	return _KM1P["job"]


def _km1p_wgs_all(weights, key, rows, form):
	parts = []
	base = KM1P_SC6_BASE
	for e in range(LOCAL_EXPERTS):
		b8 = _km1p_wgs_copy(weights[key][e].view(torch.uint8), weights[key + "_sf"][e], rows)
		if form == "sc5":
			b5, bt = _km1p_sc5_wgs(b8)
			assert torch.equal(_km1p_sc5_wgs_unpack(b5, bt), b8), "5-bit WGS scales do not round-trip"
			parts.append((b5, bt))
		elif form == "sc6":
			b6 = _km1p_sc6_wgs(b8, base)
			assert torch.equal(_km1p_sc6_wgs_unpack(b6, base), b8), "6-bit WGS scales do not round-trip"
			parts.append((b6, b6[:0]))
		else:
			parts.append((b8, b8[:0]))
	tab = [bt.view(-1) for _, bt in parts] if form == "sc5" else []
	return torch.cat([p for p, _ in parts] + tab)


def _km1p_make_scratch(dev):
	yb = torch.zeros(_MA_EMAX * D_EXPERT + KM1P_FIXF + KM1P_SP_AREAS * KM1P_SLOTS * 4 * KM1P_FIXW, dtype=torch.int32, device=dev)
	yb[:_MA_EMAX * D_EXPERT] = -1
	yb[_MA_EMAX * D_EXPERT + KM1P_FIXF:] = -1
	return [_guarded(torch.zeros(8 + 1024 + _MA_EMAX + KM1P_W4A_FLG, dtype=torch.int32, device=dev)),
			_guarded(torch.zeros(_MA_EMAX + _MA_EMAX * D_EXPERT + KM1P_FIXF, dtype=torch.float32, device=dev)),
			_guarded(torch.zeros((_MA_EMAX + 2 * KM1P_XROWS) * D_EXPERT, dtype=torch.bfloat16, device=dev)),
			torch.zeros(0, dtype=torch.int64, device=dev),
			_guarded(torch.full((128 * D_EXPERT,), -1, dtype=torch.int16, device=dev)),
			_guarded(torch.full((128 * D_EXPERT + 128 * 4 * 256,), -1, dtype=torch.int32, device=dev)),
			_guarded(yb)]


class _Km1pMoe:

	def __init__(self, job, w, scratch):
		self.job, self.module, self.w, self.scratch = job, None, w, scratch

	def ready(self):
		if self.module is None:
			defines, th, errs = self.job
			th.join()
			if errs:
				raise errs[0]
			self.module = _km1p_ext(defines)
		return self.module

	def okc_set_pdl(self, on):
		self.ready().okc_set_pdl(on)

	def okc_run(self, w, scratch, x, ids, tw, out, lo, nloc, grid):
		self.ready().okc_run(self.w, self.scratch, x, ids, tw, out, lo, nloc, grid)

	def __deepcopy__(self, memo):
		return self


_km1p_prior_ma_prepare = _ma_prepare


def _ma_prepare(weights, st):
	_km1p_prior_ma_prepare(weights, st)
	jobs, form, sks6 = _KM1P.get("job") or _km1p_start(weights)
	rowsA, rowsB = _km1p_rows(weights["w13"].device)
	w = list(st["ma_w"][:12])
	w += [_km1p_wgs_all(weights, "w13", rowsA, form), _km1p_wgs_all(weights, "w2", rowsB, form)]
	if sks6:
		e0 = w[10][:0]
		w += [_km1p_sks6_units(w[10]), _km1p_sks6_units(w[11])] if sks6 == "sks6" else [e0, e0]
	if sks6 == "sks5":
		u5 = [_km1p_sks5_units(w[10]), _km1p_sks5_units(w[11])]
		assert all(u is not None for u in u5), "kM1p: 5-bit skinny units do not fit (prepare's pick said they do)"
		w += u5
	scratch = _km1p_make_scratch(weights["w13"].device)
	st["km1p"] = {key: _Km1pMoe(job, w, scratch) for key, job in jobs.items()}


def _moe(M=None, state=None):
	if state is None:
		return None
	key = "main" if M is None or M > 16 else "mid" if M > 8 else "tiny2" if M > 4 else "tiny"
	return state["km1p"][key]


def _moe_tiny():
	return None


def _moe_tiny2():
	return None


def _moe_mid():
	return None


_km1p_prior_prepare = prepare


def prepare(weights):
	_km1p_start(weights)
	st = _km1p_prior_prepare(weights)
	for ext in st["km1p"].values():
		ext.ready()
	return st


_ka3_prior_prepare = prepare


def prepare(weights):
	if torch.cuda.get_device_capability()[0] == 9 and "thread" not in _KA3:
		_KA3["thread"] = threading.Thread(target=_ka3_mod, daemon=True)
		_KA3["thread"].start()
	st = _ka3_prior_prepare(weights)
	if "thread" in _KA3 and isinstance(st, dict) and st.get("att_ok"):
		try:
			_ka3_mod()
			_ka3_selftest(st)
		except Exception as ex:
			_KA3["off"] = True
			print(f"[kA3] h3p self-test failed, kee's kernel stays: {ex!r}"[:300], flush=True)
	return st


_ka3j_prior_prepare = prepare


def prepare(weights):
	if torch.cuda.get_device_capability()[0] == 9 and "jthread" not in _KA3:
		_KA3["jthread"] = threading.Thread(target=_ka3j_mod, daemon=True)
		_KA3["jthread"].start()
	st = _ka3j_prior_prepare(weights)
	if "jthread" in _KA3 and isinstance(st, dict) and st.get("att_ok"):
		try:
			_ka3j_mod()
			_ka3j_selftest(st)
		except Exception as ex:
			_KA3["joff"] = True
			print(f"[kA3] j4 / l3 self-test failed, kee's kernel stays: {ex!r}"[:300], flush=True)
	return st


_ka5_prior_prepare = prepare


def prepare(weights):
	if torch.cuda.get_device_capability()[0] == 9 and "thread" not in _KA5:
		_KA5["thread"] = threading.Thread(target=_ka5_mod, daemon=True)
		_KA5["thread"].start()
	_KA5["hold"] = True
	try:
		st = _ka5_prior_prepare(weights)
	finally:
		_KA5["hold"] = False
	if "thread" in _KA5 and isinstance(st, dict) and st.get("att_ok"):
		try:
			_ka5_mod()
			_ka5_selftest(st)
		except Exception as ex:
			_KA5["off"] = True
			print(f"[kA5] g2 self-test failed, kee's kernel stays: {ex!r}"[:300], flush=True)
	return st



# kS2 provenance (Apache-2.0, our own code): muse_bf16_proj bf16_lead23r qkvhi (qh_gemv + C12 codec), okc f7419aef.
import hashlib as _ks2_hashlib
import threading as _ks2_threading

KS2_QH_MAX_T = 7
KS2_TAG = "S2r"
KS2_QH_CUDA = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define CD __device__ __forceinline__
#define KS2_TRIG 1

CD int4 c11_ldw(const int4* p) {
  int4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
CD uint4 c11_ldx(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
CD uint32_t c11_lde(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
CD uint32_t c11_prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
  return d;
}
CD void c11_mma(float (&c)[4], const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
CD void c11_dec(uint32_t L0, uint32_t L1, uint32_t C, uint32_t T0, uint32_t* a) {
  uint32_t rotated;
  asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(rotated) : "r"(C));
  const uint32_t low_high = (C & 0x87878787u) + T0;
  const uint32_t high_high = (rotated & 0x87878787u) + T0;
  a[0] = c11_prmt(L0, low_high, 0x5140u);
  a[1] = c11_prmt(L0, low_high, 0x7362u);
  a[2] = c11_prmt(L1, high_high, 0x5140u);
  a[3] = c11_prmt(L1, high_high, 0x7362u);
}
CD void c11_patch(uint32_t (&A)[16], uint32_t e) {
  const uint32_t reg = (e >> 8) & 31u;
  const uint32_t xr = (e & 0x7Fu) << (8 + ((e >> 7) & 1u) * 16);
#pragma unroll
  for (int r = 0; r < 16; ++r)
    if (reg == (uint32_t)r) A[r] ^= xr;
}
CD void c11_add4(float4& a, const float4& b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
CD uint32_t qh_sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
CD uint32_t qh_mapa(uint32_t a, uint32_t r) {
  uint32_t d; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(r)); return d;
}
template <int MT>
__global__ void __launch_bounds__(256, 5) qh_gemv(const int4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                  __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc,
                                                  int m, uint32_t T0, float osc, int pdl) {
  constexpr int N = 2304, K = 8192, WK = 8, KU = 4, S = 4, NI = MT * 32, OWN = NI / S;
  constexpr uint32_t SSTR = 4608u * 1536u;
  __shared__ __align__(16) float4 part[WK * NI], recv[NI];
  __shared__ __align__(8) uint64_t s_bar;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, rb = blockIdx.x / S, ks = blockIdx.x % S;
  const int gw = blockIdx.x * WK + warp;
  const uint32_t xo = (uint32_t)(min(lane >> 2, m - 1) * K + (ks * WK + warp) * KU * 64 + (lane & 3) * 16);
  const uint32_t xo1 = (uint32_t)((min(8 + (lane >> 2), m - 1) - min(lane >> 2, m - 1)) * K);
  int4 w0, w1, wc;
  uint4 xq[MT][2];
  auto ldW = [&](int si) {
    const int4* b = reinterpret_cast<const int4*>(reinterpret_cast<const char*>(wp) + gw * 1536u + si * SSTR) + lane;
    w0 = c11_ldw(b);
    w1 = c11_ldw(b + 32);
    wc = c11_ldw(b + 64);
  };
  auto ldX = [&](int si) {
#pragma unroll
    for (int n = 0; n < MT; ++n) {
      xq[n][0] = c11_ldx(x + xo + n * xo1 + si * 64);
      xq[n][1] = c11_ldx(x + xo + n * xo1 + si * 64 + 8);
    }
  };
  ldW(0);
  const uint32_t my_e = c11_lde(esc + (size_t)gw * 32 + lane);
#if KS2_TRIG == 1
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // kS2: kee's attention may launch under this GEMV
#endif
  if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");       // kS2: x (and out) belong to the previous kernel
  ldX(0);
  const uint32_t bar = qh_sa(&s_bar);
  if (tid == 0) {
    uint32_t c = 0;
    for (int i = 0; i < OWN; ++i) c += (((ks * OWN + i) >> 5) * 8 + 2 * ((ks * OWN + i) & 3) < m) ? 1u : 0u;
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(1u) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"((S - 1) * c * 16) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  float acc[MT][4];
#pragma unroll
  for (int n = 0; n < MT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
  uint32_t ep = 0;
#pragma unroll
  for (int si = 0; si < KU; ++si) {
    const uint32_t cw[4] = {(uint32_t)wc.x, (uint32_t)wc.y, (uint32_t)wc.z, (uint32_t)wc.w};
    const uint32_t L[8] = {(uint32_t)w0.x, (uint32_t)w0.y, (uint32_t)w0.z, (uint32_t)w0.w,
                           (uint32_t)w1.x, (uint32_t)w1.y, (uint32_t)w1.z, (uint32_t)w1.w};
    uint32_t nxt = __shfl_sync(0xffffffffu, my_e, ep);
    if ((nxt >> 18) != (uint32_t)si) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        uint32_t A[4];
        c11_dec(L[2 * q], L[2 * q + 1], cw[q], T0, A);
#pragma unroll
        for (int n = 0; n < MT; ++n)
          c11_mma(acc[n], A, (q & 1) ? xq[n][q >> 1].z : xq[n][q >> 1].x, (q & 1) ? xq[n][q >> 1].w : xq[n][q >> 1].y);
      }
    } else {
      uint32_t A[16];
#pragma unroll
      for (int q = 0; q < 4; ++q) c11_dec(L[2 * q], L[2 * q + 1], cw[q], T0, A + 4 * q);
      do {
        if (lane == (int)((nxt >> 13) & 31u)) c11_patch(A, nxt);
        nxt = __shfl_sync(0xffffffffu, my_e, ++ep);
      } while ((nxt >> 18) == (uint32_t)si);
#pragma unroll
      for (int q = 0; q < 4; ++q)
#pragma unroll
        for (int n = 0; n < MT; ++n)
          c11_mma(acc[n], A + 4 * q, (q & 1) ? xq[n][q >> 1].z : xq[n][q >> 1].x, (q & 1) ? xq[n][q >> 1].w : xq[n][q >> 1].y);
    }
    if (si + 1 < KU) {
      ldW(si + 1);
      ldX(si + 1);
#if KS2_TRIG == 2
      if (si + 2 == KU) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // kS2: last W stage issued
#endif
    }
  }
#pragma unroll
  for (int n = 0; n < MT; ++n) part[(warp * MT + n) * 32 + lane] = make_float4(acc[n][0], acc[n][1], acc[n][2], acc[n][3]);
  __syncthreads();
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  if (tid < NI && (tid >> 5) * 8 + 2 * (tid & 3) < m) {
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int p = 0; p < WK; ++p) c11_add4(v, part[p * NI + tid]);
    const uint32_t ow = (uint32_t)(tid / OWN), dst = qh_sa(recv + ks * OWN + tid % OWN);
    if ((int)ow == ks) recv[ks * OWN + tid % OWN] = v;
    else asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                      ::"r"(qh_mapa(dst, ow)), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(qh_mapa(bar, ow)) : "memory");
  }
  __syncthreads();
  const int idx = ks * OWN + tid;
  if (tid < OWN && (idx >> 5) * 8 + 2 * (idx & 3) < m) {
    uint32_t ok = 0;
    while (!ok)
      asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0;\n"
                   " selp.u32 %0, 1, 0, p;\n}" : "=r"(ok) : "r"(bar) : "memory");
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int p = 0; p < S; ++p) c11_add4(v, recv[p * OWN + tid]);
    const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int tok = (idx >> 5) * 8 + 2 * (idx & 3) + (c & 1);
      if (tok < m) out[(size_t)tok * N + rb * 16 + ((idx & 31) >> 2) + 8 * (c >> 1)] = __float2bfloat16_rn(vv[c] * osc);
    }
  }
}

int qh_launch(int64_t wp, int64_t x, int64_t out, int64_t esc, int m, int64_t t0, double osc, int pdl, int64_t stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(576, 1, 1);
  cfg.blockDim = dim3(256, 1, 1);
  cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[3];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 4; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
  at[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicyLoadBalancing;
  at[2].id = cudaLaunchAttributeProgrammaticStreamSerialization;   // kS2: PDL as kee's sk2 qkv
  at[2].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 3 : 2;
  if (m < 1 || m > 8) return -5;
  cudaLaunchKernelEx(&cfg, qh_gemv<1>, reinterpret_cast<const int4*>(wp), reinterpret_cast<const __nv_bfloat16*>(x),
                     reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<const uint32_t*>(esc), m,
                     (uint32_t)(t0 & 0xffffffff), (float)osc, pdl);
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}
"""
KS2_QH_CPP = ("#include <pybind11/pybind11.h>\n#include <stdint.h>\nint qh_launch(int64_t wp, int64_t x, int64_t out, "
			  "int64_t esc, int m, int64_t t0, double osc, int pdl, int64_t stream);\n")
_KS2 = {}


def _ks2_qh_build():
	name = "okc_ks2_qh_" + _ks2_hashlib.sha256((KS2_QH_CUDA + KS2_QH_CPP).encode()).hexdigest()[:12] + "_" + KS2_TAG
	return load_inline(name, KS2_QH_CPP, cuda_sources=KS2_QH_CUDA, functions=["qh_launch"],
					   extra_cuda_cflags=["-O3", "-lineinfo", "-gencode=arch=compute_90a,code=sm_90a"],
					   no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)


def _ks2_units(w):
	n, k = w.shape
	bits = w.contiguous().view(torch.int16).to(torch.int32) & 65535
	v = bits.view(n // 16, 2, 8, k // 64, 4, 4, 2, 2).permute(0, 3, 2, 4, 5, 6, 1, 7)
	return v.reshape(n // 16, k // 64, 32, 32)


_KS2_NIB = (0, 8, 16, 24, 4, 12, 20, 28)
_KS2_POS = (7, 15, 23, 31, 11, 19, 27, 3)


def _ks2_c12_bytes(v):
	r, c = v.shape[:2]
	dev = v.device
	lo = v & 255
	sign = v >> 15
	eh = v >> 8 & 127
	hist = torch.bincount(eh.flatten(), minlength=128).cpu()
	window = torch.stack([hist[b:b + 8].sum() for b in range(121)])
	base = int(window.argmax())
	d = eh - base
	inwin = (d >= 0) & (d < 8)
	d = torch.where(inwin, d, torch.zeros_like(d))
	nib = torch.tensor(_KS2_NIB, device=dev).long()
	pos = torch.tensor(_KS2_POS, device=dev).long()
	code = ((d.view(r, c, 32, 4, 8).long() << nib) + (sign.view(r, c, 32, 4, 8).long() << pos)).sum(-1)
	code = torch.where(code >= 2 ** 31, code - 2 ** 32, code).to(torch.int32)
	code = code.contiguous().view(torch.uint8).view(r, c, 32, 16)
	lo8 = lo.to(torch.uint8)
	data = torch.stack([lo8[..., :16], lo8[..., 16:], code], dim=2).reshape(r, c, 1536).contiguous()
	er, ec, el, ev = (~inwin).nonzero().unbind(1)
	xor7 = eh[er, ec, el, ev] ^ base
	return data, base, (er, ec, el, ev, xor7)


def _ks2_c12_unpack(data, base, esc):
	r, c = data.shape[:2]
	dev = data.device
	p = data.view(r, c, 3, 32, 16)
	lo = torch.cat([p[:, :, 0], p[:, :, 1]], dim=-1).to(torch.int32)
	code = p[:, :, 2].contiguous().view(torch.int32).view(r, c, 32, 4).long() & 4294967295
	nib = torch.tensor(_KS2_NIB, device=dev).long()
	pos = torch.tensor(_KS2_POS, device=dev).long()
	d = (code[..., None] >> nib & 7).reshape(r, c, 32, 32)
	sg = (code[..., None] >> pos & 1).reshape(r, c, 32, 32)
	val = (sg << 15 | base + d << 8).to(torch.int32) | lo
	er, ec, el, ev, xor7 = esc
	val[er, ec, el, ev] ^= (xor7 << 8).to(torch.int32)
	return val


def _ks2_qh_plan(w):
	if w is None or w.dtype != torch.bfloat16 or not w.is_cuda or tuple(w.shape) != (2304, 8192):
		return None
	best = None
	for sc in (0, 1):
		ws = (w.float() * 2.0 ** sc).to(torch.bfloat16)
		if not torch.isfinite(ws.float()).all() or not torch.equal(ws.float(), w.float() * 2.0 ** sc):
			continue
		v = _ks2_units(ws)
		data, base, esc = _ks2_c12_bytes(v)
		if torch.equal(_ks2_c12_unpack(data, base, esc), v) and (best is None or len(esc[0]) < len(best[2][0])):
			best = (data, base, esc, sc)
	if best is None:
		return None
	data, base, (er, ec, el, ev, x7), sc = best
	dev = w.device
	si = torch.arange(4, device=dev).view(4, 1)
	gw = torch.arange(4608, device=dev).view(1, 4608)
	chunk = ((gw // 8 % 4) * 8 + gw % 8) * 4 + si
	wp = data.view(-1, 1536)[((gw // 32) * 128 + chunk).reshape(-1)].contiguous().view(-1)
	g = (er * 4 + ec // 32) * 8 + ec // 4 % 8
	ent = (ec % 4).long() << 18 | el.long() << 13 | (ev // 2).long() << 8 | (ev % 2).long() << 7 | x7.long()
	o = torch.argsort(g.long() * 8 + ec % 4)
	g, ent = g[o].long(), ent[o]
	rk = torch.arange(len(g), device=dev) - torch.searchsorted(g, g)
	if len(g) and int(rk.max()) >= 31:
		return None
	head = torch.full((4608, 32), -1, dtype=torch.int64, device=dev)
	head[g, rk] = torch.where(ent >= 2 ** 31, ent - 2 ** 32, ent)
	return {"wp": wp, "esc": head.to(torch.int32).contiguous().view(-1), "t0": base * 0x01010101, "osc": 2.0 ** -sc}


def _ks2_qh_run(x, p, m, pdl):
	out = torch.empty((m, 2304), device=x.device, dtype=torch.bfloat16)
	rc = p["ext"].qh_launch(p["wp"].data_ptr(), x.data_ptr(), out.data_ptr(), p["esc"].data_ptr(), m, p["t0"], p["osc"],
							1 if pdl else 0, torch.cuda.current_stream(x.device).cuda_stream)
	if rc:
		raise RuntimeError(f"kS2 qkvhi launch failed: {rc}")
	return out


def _ks2_qh_validate(p, w):
	dev, s = w.device, torch.cuda.current_stream(w.device).cuda_stream
	o = torch.empty((8, 2304), device=dev, dtype=torch.bfloat16)
	eye = torch.eye(8, device=dev, dtype=torch.bfloat16)
	for k0 in range(0, 8192, 8):
		xo = torch.zeros((8, 8192), device=dev, dtype=torch.bfloat16)
		xo[:, k0:k0 + 8] = eye
		if (p["ext"].qh_launch(p["wp"].data_ptr(), xo.data_ptr(), o.data_ptr(), p["esc"].data_ptr(), 8, p["t0"], p["osc"],
							   0, s) or not torch.equal(o, w[:, k0:k0 + 8].t())):
			return False
	g = torch.Generator(device=dev).manual_seed(4242)
	for m in range(1, KS2_QH_MAX_T + 1):
		for amp in (1.0, 30.0):
			xr = torch.randn((m, 8192), generator=g, device=dev)
			xr[:, ::97] *= amp
			xr = xr.to(torch.bfloat16)
			ref = xr.double() @ w.double().t()
			o2 = _ks2_qh_run(xr, p, m, False)
			if not float((o2.double() - ref).norm() / ref.norm()) < 3e-3:
				return False
	return True


_ks2_prior_bfp_gemm = _bfp_gemm


def _bfp_gemm(st, name, x, m, n, k):
	p = st.get("ks2_qh") if (name == "qkv" and 1 <= m <= KS2_QH_MAX_T) else None
	if (p is not None and n == 2304 and k == 8192 and x.dim() == 2 and x.shape[0] == m and x.dtype == torch.bfloat16
			and x.is_contiguous() and x.data_ptr() % 16 == 0 and x.device == p["wp"].device):
		return _ks2_qh_run(x, p, m, _pdl(m))
	return _ks2_prior_bfp_gemm(st, name, x, m, n, k)


_ks2_prior_prepare = prepare


def prepare(weights):
	w = weights.get("qkv_gate")

	def build():
		try:
			_KS2["ext"] = _ks2_qh_build()
		except Exception as ex:
			_KS2["err"] = ex
	th = _ks2_threading.Thread(target=build, daemon=True)
	th.start()
	st = _ks2_prior_prepare(weights)
	th.join()
	st["ks2_qh"] = None
	try:
		w = st.get("qkv") if st.get("qkv") is not None else w
		plan = _ks2_qh_plan(w.contiguous()) if w is not None else None
		if plan is None:
			print("[kS2] qkvhi: no plan for these weights; kee's sk2 qkv stays", flush=True)
		elif "ext" not in _KS2:
			print(f"[kS2] qkvhi build failed: {_KS2.get('err')!r}"[:300], flush=True)
		else:
			plan["ext"] = _KS2["ext"]
			if _ks2_qh_validate(plan, w.contiguous()):
				st["ks2_qh"] = plan
				print(f"[kS2] qkvhi on for qkv T = 1..{KS2_QH_MAX_T}", flush=True)
			else:
				print("[kS2] qkvhi validation failed; kee's sk2 qkv stays", flush=True)
	except Exception as ex:
		print(f"[kS2] qkvhi prepare error: {ex!r}"[:300], flush=True)
	torch.cuda.synchronize()
	return st
