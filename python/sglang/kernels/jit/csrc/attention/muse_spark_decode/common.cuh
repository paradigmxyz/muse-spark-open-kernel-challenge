// Shared pieces of the MuseSpark fused decode attention: build flags, launch geometry, shared-memory layout,
// PTX helpers, cluster and workspace merges.
// Portions derived from Apache-2.0 licensed submissions, notices retained:
//   alygg77/okc-muse-spark-kernels kernels/muse_decode_layer.py (commit 6cae49a), submitted by alygg77 under the
//   Apache License 2.0 with this notice retained; patched by team keell0renz;
//   keell0renz/muse-open-kernel-challenge kernels/muse_decode_layer.py (commit 8e30e1b), Apache-2.0;
//   Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the
//   Apache License 2.0.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <algorithm>
#include <cstring>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <type_traits>

namespace {

// Hopper (sm_90a) builds the wgmma paths; other targets build the q_len 1 mma.sync path only.
#if defined(SGL_CUDA_ARCH) && SGL_CUDA_ARCH == 900
#define OKC_SM90 1
#else
#define OKC_SM90 0
#endif
#define OKC_QDIRECT 1  // q_len 8: e4m3 queries straight into the QK^T wgmma's A tile
#define OKC_PK2 1
#define OKC_W0ENABLE 0
#define OKC_NP 128   // producer threads (q_len 1 flat; 128 since v111: f16 -0.7%, f32 -0.4% vs 256)
#define OKC_WS 1     // producer warpgroup for the flat (B > 1, full layer) kernel; 0 = v10's flat kernel
#define OKC_WS8 1    // producer warps for the q_len 8 flat kernel too
#define OKC_NP8 128  // q_len 8: 4 producer warps (its consumers need the registers)
#define OKC_WSMINB 2
#define OKC_SETMAXNREG 1
#define OKC_PREGS 0
#define OKC_TMAPG 1    // producer mode: page indices by TMA (one copy per tile) instead of per-thread loads
#define OKC_XHALFPV 0  // (probe) q_len 1: half the PV work, to see whether the q1 flat loop is consumer-bound
#define OKC_XNOWAIT 0  // (probe) per-request loop: no wait for the tile's copies (garbage), the compute-bound tile time
#define OKC_MRGDBG 0   // (debug builds) phase marks around the merge's fence (columns precl1 / cl2)
#define OKC_MERGE2 1   // last-CTA merges: one acq_rel atomic after the CTA barrier instead of per-thread fences
#define OKC_MERGE3 \
  1  // cooperative merges: one acq_rel barrier arrive after the CTA barrier instead of per-thread fences
#define OKC_IDXFIRST 1  // per-request kernels: K/V issued once the page indices land (not after the q rows too)
#define OKC_MAGICDIV 1  // per-request chunk: host magic multiplier instead of fdiv_i
#define OKC_SC1 1       // coop finalize: sum_copies without the copy loop when nc == 1
#define OKC_QP16 1      // q_len 8 QDIRECT q pass: four threads per row (16 dims each)
#define OKC_ONENEW 1    // ONE builds: the straight-line prologue copies also for the tile holding new rows
#define OKC_SC8 1       // coop finalize: the eight workspace copies' loads in one round trip
#define OKC_PINDIV 1    // coop finalize: the slice divisions pinned above the barrier wait
#define OKC_ONEPRED 1   // ONE builds: predicated (branch-free) straight-line prologue copies
#define OKC_LATETID \
  1  // per-request prologue: tid re-read (volatile) after the page-index copies, so the q-pass math stays late
#define OKC_PGCONT 0  // (racecheck control) page-index TMA barriers once per launch, slots continued across segments
#define OKC_TMAPG8 0  // ... for the q_len 8 flat kernel too (measured ~+0.7%)
#define OKC_ST8F 4    // pipeline stages of the q_len 8 flat kernel
#define OKC_COOP 0    // cooperative finalize for single-request grids (0: always the last-CTA finalize)
#define OKC_PVW 0     // q_len 8 on sm_90: PV as an asynchronous wgmma from a double-buffered f16 V tile
#define OKC_WGDEC 1   // q_len 8 producer mode: the two consumer warpgroups sync separately (one per head)
#define OKC_SEGDBG 0
#define DBGSTRIDE (OKC_SEGDBG ? 64 : 16)
#define OKC_PV8 1   // q_len 8 on sm_90: PV as an FP8 wgmma (P in e4m3, as SGLang's FA3 FP8 path does: pod/p16probe*.py)
#define OKC_PROF 0  // per-warp phase profile of the main loops (diagnostic builds)
#define OKC_PROFPV8 0  // profile builds: keep the FP8 PV path
#define PV8ON (OKC_PV8 && (!OKC_PROF || OKC_PROFPV8) && !OKC_PVW)
#define OKC_PV8FLAT 1     // FP8 PV in the flat (B > 1 full) kernel too (needs OKC_QSS: 104-register consumers)
#define OKC_QSS 1         // with FP8 PV: q in shared memory (QK^T as an SS wgmma), 8 fewer live registers
#define OKC_PV8SYNC 0     // wait for each PV wgmma inside its tile (fewer live registers)
#define OKC_Q8RAW 1       // q_len 8 sm_90: FP8 query from the unit-RMS query (scores scaled after QK^T)
#define OKC_FLATCOOP1C 0  // compile the grid-wide flat finalize for q_len 1 too
#define OKC_RAWTHR \
  0                 // q8 lazy max: compare raw scores with (offset + 8) / ssc (measured slower: +10 static fp32 instr)
#define OKC_PCHK 1  // q8: the lazy-max offset test on the packed e4m3 P (no per-tile row-max scan)
#define OKC_TURN \
  0                 // q8 flat: the heads' warpgroups alternate in the exponential phase (1: every tile, measured
                    // +1.3%; 2: offset once, on the first tile)
#define OKC_CLSM 0  // (experiment) minimum dynamic shared memory of cluster launches (forces one CTA per SM)
#define OKC_PDLKV \
  0                     // PDL launches: K/V issued before griddepcontrol.wait, q / new k,v as direct loads after it
                        // (decode_layer: build with 1; standalone it costs ~0.3% from code layout)
#define OKC_RARE 1      // q8 flat: common tiles (no mask, no new rows) found once; one compare per tile
#define OKC_PCHKTEST 0  // test hook for OKC_PCHK (offset moves on most tiles)
#define OKC_UNEV \
  0  // per-request coop grids with more splits than SMs: uneven tiles by dispatch wave (w0; no gain
     // on b1 q8 full: whole-tile granularity, 5 tiles per split, cannot shorten the slow wave)
#define OKC_W0L1 \
  0  // per-SM uneven shares for the non-cooperative (q_len 1) flat grids too (measured +3..5 us: the
     // generation-tagged registration costs more than the q_len 1 balance gains)
#define OKC_SEGK8 \
  600  // flat q_len 8: virtual keys per request boundary in the partition (b16 107.4 -> 103, b32 187.4 -> 184)
#define OKC_SEGK1 400     // flat q_len 1: the same (b16 90.4 -> 88.7)
#define OKC_W0SPREAD 0    // W0 registration barrier over 8 arrival counters (measured slower: 8 sequential polls)
#define OKC_W0EARLY 1     // the W0 registration atomics issued before the prefix sums (warp 1), the wait after them
#define OKC_W0FORCEBAD 0  // test only: force the W0 registration's fallback (every CTA takes the even split)
#define OKC_W0BID \
  1                    // rank the two CTAs of an SM by blockIdx (the lower one gets the warp schedulers' priority:
                       // it finishes first on every SM) instead of by arrival
#define OKC_DBGON 0    // phase timestamps (diagnostic builds): compiled out, the checks cost cold instructions
#define OKC_BALPART 0  // flat: balanced integer shares (one 32-bit division) instead of c*T/G
#define OKC_CONT 0     // flat producer mode: one continuous stage pipeline across segments (no drain per segment)
#define OKC_DYN 0      // flat producer mode: dynamic chunks claimed from a global counter (needs OKC_CONT)
#define OKC_FINWARM 0  // dry call of the last-CTA finalize during the prologue (instruction cache warm-up)
#define OKC_PVW1 1     // flat q_len 8: wait for the previous PV wgmma before the V transpose (frees its registers)
#define OKC_NOXCH1 0  // q_len 1, workspace merge: no smem exchange of the two key halves (both reduce; measured slower)
#define OKC_PVSPLIT \
  1                 // q8 PV: each half issued as soon as its P is packed; 1: waited at the tile end (no ptxas C7515
                    // wgmma serialization: nothing in flight across the loop edge), 2: at the next tile's top
#define OKC_QKZ 0   // q8 QK^T: first wgmma with write-only accumulators (not needed for C7515; QKZ=0 vf32 -0.4%)
#define OKC_INV2 1  // per-tile invariants: hk / wsub / hi_all as lane-0 broadcasts, vld_off1 as vld_off0 ^ 32
#define OKC_OZF 1   // q8: fence the O / row-sum zero init before the tile loop (scout: the C7515 trigger)
#define OKC_XP_ARRALL \
  1  // every consumer thread arrives on the stage-empty barriers (compute-sanitizer racecheck clean; the one-lane
     // arrive after bar.sync / __syncwarp was flagged on every ring reuse; vf32 -0.8%)
#define OKC_XP_NOMASK 0  // timing/compile experiment only (wrong results): no per-element masks
#define OKC_IRANGE \
  0  // q8 loop: interior-tile test as one unsigned compare on the tile index (range found once; neutral)
#define OKC_PATCHNI \
  1  // q8 flat loop: the rare new-row patch as a noinline call (no hoisted bounds math per tile; -1.5%)
#define OKC_PARITY 1  // per-request coop barrier: per-launch alternating counters (no departure counter)
#define OKC_SENSE2 \
  0  // per-request coop barrier: sense-reversing with the flag read in the prologue (slower: the flag store delays the
     // waiters)
#define OKC_UNRN 1   // q_len 8 loop unroll in the plain split-KV per-request kernel (b32 q8 sliding -0.5 us)
#define OKC_ADDRN 1  // OKC_ADDR in the per-request kernels too (few tiles per CTA: the hoisting does not pay)
#define OKC_OFF32 1  // 32-bit index math for qkv / workspace / caches (host-checked sizes)
#define OKC_UNR8 2   // q_len 8 flat loop unroll (2: the V^T buffer / stage parity become constants per copy; -4.5%)
#define OKC_RED4 1   // q_len 8 workspace merge with 16-byte atomics (lane-pair swaps)
#define OKC_SWAPHALF 0
#define OKC_LATESYNC \
  1  // with OKC_PK2 (flat): the V^T proxy fence and warpgroup barrier move from after the transpose to
     // just before the PV issue (each warp runs its exponentials without waiting for the others' V^T)
#define OKC_LATESYNCN \
  1  // OKC_LATESYNC for the per-request q8 kernels (split PV): the V^T proxy fence and warpgroup barrier
     // just before the first PV half instead of right after the transpose
#define OKC_QKFIRST \
  1  // per-request kernels (one tile stream): the tile's QK^T wgmma issued right after the stage barrier,
     // before this thread's K/V copies for tile i + STAGES - 1 (they refill tile i-1's stage, which no
     // wgmma of tile i reads), so the tensor core starts while the copy instructions issue
#define OKC_FPART \
  1  // q_len 1 flat grids (<= 32 requests: ballots): warp 0 computes this CTA's key range and segment list
     // right after its prefix sums (no all-thread binary search, no serial scan by thread 0, one barrier
     // less: v288 vf16 spent 1.18 us between the prefix sums and the segment list)
#define OKC_EARLYBAR \
  1  // flat producer mode: the first segment's stage barriers set up at kernel start (in the shadow of the
     // seq_lens load) instead of after the partition (one init + CTA barrier off the critical path)
#define OKC_PTPF \
  1                 // (with OKC_FPART) warp 0 prefetches the first segment's first STAGES tiles of page indices into L2
                    // as soon as the segment list is known (the producers' index loads then hit L2)
#define OKC_FPRO 0  // (debug) flat prologue stamps in dbg slots 40-44 (needs OKC_SEGDBG=1: stride 64)
#define FPRO_STAMP(k)                                                                                              \
  do {                                                                                                             \
    if (OKC_FPRO && p.dbg) {                                                                                       \
      long long* _dp = p.dbg + (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k); \
      if (*_dp == 0) *_dp = gtime();                                                                               \
    }                                                                                                              \
  } while (0)
#define OKC_COOPGUARD \
  1  // host: a cooperative (grid-barrier) launch only when the instance actually launched (ONE / SPEC
     // builds have their own register counts) holds the whole grid, else plain split-KV; device: the
     // grid barriers trap after 1 s instead of spinning forever (never a hang on any data or node)
__device__ __noinline__ void spin_fail() {
  __trap();
}  // (out of line: keeps the trap off the polling loop's code)
#define SPIN_T0 \
  unsigned _spin_n = 0 /* (an iteration count: a %globaltimer read per poll slowed the coop barriers ~1%) */
#define SPIN_CHECK                                            \
  do {                                                        \
    if (OKC_COOPGUARD && ++_spin_n > (1u << 24)) spin_fail(); \
  } while (0) /* (>= 2^24 global polls: seconds) */
#define OKC_ST1F 3  // q_len 1 flat kernel: pipeline stages (3 measured best: b16 full 93 -> 91.5 us vs 6)
#define OKC_STN 3   // per-request kernels: pipeline stages
#define OKC_UWARP 1
#define OKC_INEW \
  0  // q_len 8 flat loop: the new-row patch test as one compare (first such tile found per segment; measured slower)
#define OKC_ADDR \
  1  // q_len 8 loop: loop-carried stage / phase / descriptors / V^T buffer (fewer address ops per tile;
     // slower before OKC_UWARP/UARGS (vector registers), -1% since (uniform registers))
#define OKC_STSM \
  0  // q_len 8 FP8 PV: V^T stores via stmatrix (2 per thread per tile instead of 8; measured ~1.5% slower)
#define OKC_STSMPR 1  // ... in the per-request kernels (where it wins)
#define OKC_TCHUNK 1  // per-request splits: whole 64-key tiles per CTA
#define OKC_EXPPOLY \
  0  // q_len 8 FP8 PV: how many of every 4 exponentials run on the FMA pipe (0..4; measured slower: issue-bound)
#define OKC_EXH8 0      // q_len 8 FP8 PV: exponentials as packed f16 pairs (experiment)
#define OKC_NOSYNC0 1   // flat q_len 8 FP8 PV: no warpgroup barrier at the start of each tile
#define OKC_LAZYMAX 1   // q_len 8 sm_90: no per-tile row-max shuffles (only for the rare offset move)
#define OKC_SENSE 0     // coop finalizes: sense-reversing barriers (no departure counter round trip at the end)
#define OKC_WSPLIT 500  // flat: per mille of the keys for the first half of the grid (500 = even)
#define OKC_F2 \
  0  // q_len 8 flat: one CTA per SM, two streams claiming tiles per KV head (measured slower: one producer warpgroup
     // per SM limits)
#define OKC_S2 0  // q_len 8 per-request kernels: two tile streams per CTA, one CTA per SM (measured slower)
#define OKC_PTR \
  0  // flat q_len 8: the producer warps build V^T (measured much slower: the producers stall on their copies)
#define OKC_PTRD 2        // OKC_PTR: tile y is transposed after the copies of tile y + OKC_PTRD are issued
#define OKC_XP_NOTR 0     // timing experiments only (wrong results): skip the V transpose
#define OKC_XP_NOFENCE 0  // timing experiments only: skip the proxy fence after the transpose
#define OKC_XP_NOEXP 0    // timing experiments only: P = scores (no exponentials)
#define OKC_CLDBG 0
#define OKC_SPINDBG 0
template <int L, bool F>
struct Cfg {
  // q_len 8 per-request kernels on sm_90 with FP8 PV: two tile streams per CTA (warps 8..15 take the odd tiles), one
  // CTA per SM -- half the tile latency chain for the latency-bound per-request grids
  static constexpr bool S2 = (L == 8) && !F && OKC_S2 && OKC_SM90 && PV8ON;
  // q_len 8 flat kernel on sm_90: one CTA per SM with two consumer streams; each KV head's two warpgroups claim
  // tiles from a shared counter, so the faster one takes more (two CTAs per SM do not progress equally)
  static constexpr bool F2 =
      (L == 8) && F && OKC_F2 && OKC_SM90 && PV8ON && OKC_PV8FLAT && OKC_QSS && !OKC_CONT && !OKC_PTR;
  static constexpr int NT = (L == 1) ? 128 : ((S2 || F2) ? 512 : 256);  // consumer threads per CTA
  // flat kernel on sm_90: one extra producer warp issues every K/V copy (warp specialization), so the
  // consumers never stall in cp.async issue; the stages are handed over with mbarriers
  static constexpr bool WS = F && OKC_SM90 && OKC_WS && (L == 1 || OKC_WS8);
  static constexpr int NP = WS ? ((L == 1) ? OKC_NP : OKC_NP8) : 0;       // producer threads
  static constexpr int NTX = NT + NP;                                     // threads per CTA
  static constexpr int MINB = WS ? (F2 ? 1 : OKC_WSMINB) : (S2 ? 1 : 2);  // CTAs per SM the registers must allow
  // setmaxnreg split of the CTA's registers (launch: 65536 / (MINB * NTX), rounded down to 8)
  static constexpr int BASEREGS = (65536 / (MINB * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (MINB * NTX)) / 8 * 8;
  static constexpr int PREGS = OKC_PREGS > 0 ? OKC_PREGS : ((L == 1 && NP <= 128) ? 56 : 32);
  static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
                                   ? 248
                                   : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
  // cp.async pipeline depth (64-key tiles): deep for the long flat runs, shallow (smaller shared memory,
  // more CTAs per SM, all clusters resident) for the per-request grids of sliding windows / one request
  static constexpr int STAGES = F ? ((L == 1) ? OKC_ST1F : (F2 ? 8 : OKC_ST8F)) : (S2 ? 6 : OKC_STN);
  // producer passes: NP/8 rows each must tile the 64-row tile exactly (else rows go missing and the consumers wait
  // forever on the stage barrier)
  static_assert(
      !WS || (NP % 8 == 0 && NP >= 8 && 64 % (NP >= 8 ? NP / 8 : 1) == 0),
      "producer threads must cover a tile in whole passes");
};
constexpr int TILE = 64;
constexpr int STAGES = 4;
constexpr int ROWB = 128;                 // bytes per tile row: 2 KV heads x 64
constexpr int STAGE_BYTES = TILE * ROWB;  // 8 KB per stage for K (same for V)
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr int MAXB = 512;   // flat partition: requests per call
constexpr int MAXSEG = 64;  // flat partition: segments per CTA

struct Params {
  const __nv_bfloat16* qkv;
  const int* seq_lens;  // cache_seqlens: cached tokens plus this block's L
  const int64_t* cache_loc;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const int* page_table;
  const float* k_scale;
  const float* v_scale;
  const float* cos_sin;      // [max_pos, 64] fp32 RoPE table: cos then sin (the model's cos_sin_cache)
  const int64_t* positions;  // [B * L] RoPE position of each new token
  __nv_bfloat16* out;
  float* ws_acc;
  float* ws_l;
  int* ws_cnt;
  int B, Hq, Hkv, P, max_pages, window, rope, n_splits, flat, nc;
  long long* dbg;  // optional per-CTA phase timestamps (globaltimer), null in normal runs
  int cs, ncl;     // cluster mode: cs CTAs per cluster (DSMEM reduction), ncl clusters per request
  int ld_qkv, row_bytes;
  float scale_log2;    // sm_scale * qk_scale_factor * log2(e)
  int tma;             // sm_90: K/V rows by TMA (one 128-byte swizzled row per copy) instead of cp.async
  int coop;            // per-request grids that are all resident: every CTA finalizes a slice of the rows
  int lp;              // log2(page size)
  int lrb;             // log2(row bytes of a cache row: Hkv * 64)
  int off32;           // OKC_OFF32: both caches below 4 GB (32-bit cache offsets); else the 64-bit path
  int w0;              // flat grids, 2 CTAs per SM: key share of the first CTA on each SM (1024 = even)
  int resident;        // the host checked: the grid is exactly 2 CTAs per SM and all of them are resident
  unsigned ns_magic;   // OKC_MAGICDIV: ceil(2^32 / n_splits) (0: n_splits == 1)
  int unev;            // OKC_UNEV: per-request coop grid of one request with more splits than SMs: the SM count
  int pdlf;            // launched with programmatic dependent launch (OKC_PDLKV prologue order)
  CUtensorMap tk, tv;  // [rows, row_bytes] views of the K / V caches, 128x1-byte boxes, 128B swizzle
  CUtensorMap tpt;     // producer mode: the page table as one int32 vector, 64-entry boxes (zero past the end)
  const uint8_t* pf;   // L2 prefetch source (the pooler's weight stream), null = off
  unsigned pf_chunk;   // bytes per CTA
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes, bool pred) {
  // predicated copy (no branch): pred = 0 issues nothing, src_bytes = 0 zero-fills
  asm volatile(
      "{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n" ::"r"(dst),
      "l"(src),
      "r"(src_bytes),
      "r"((int)pred));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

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
  asm volatile(
      "{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n" ::"r"(
          smem_u32(bar)),
      "r"(parity)
      : "memory");
}
// the mbarrier receives one arrival when all of this thread's earlier cp.async copies have landed
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
// plain bulk copy global -> shared (16-byte aligned, multiple of 16 bytes), completion on an mbarrier
__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(smem_u32(dst)),
      "l"(src),
      "r"(bytes),
      "r"(smem_u32(bar))
      : "memory");
}
// 16 zero bytes into shared memory through the same cp.async path (no global read)
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
// barrier over the NT consumer threads only (named barrier 1); __syncthreads when there is no producer
// barrier over one warpgroup (named barriers 3 and 4)
__device__ __forceinline__ void bar_sync_n(int id, int n) {
  asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_arrive_n(int id, int n) {
  asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void wgsync(int wg) {
  asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
}
template <bool WS, int NT>
__device__ __forceinline__ void csync() {
  if constexpr (WS)
    asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
  else
    __syncthreads();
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
// BF16 rounding where SGLang keeps a BF16 tensor (normalized q / k, the attention output)
__device__ __forceinline__ float bf16r(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}
// the attention output before the gated RMSNorm: FA3 writes it in BF16
__device__ __forceinline__ float pr8(float x) {
  return bf16r(x);
}
// two floats -> e4m3 (as FA3's FP8 query) -> exact f16 pair, low first
__device__ __forceinline__ uint32_t pack_h2_e4m3(float lo, float hi) {
  uint16_t e;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(e) : "f"(lo), "f"(hi));
  uint32_t d;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(d) : "h"(e));
  return d;
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
  return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ void
mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 lds128(const uint8_t* p) {
  return *reinterpret_cast<const uint4*>(p);
}
__device__ __forceinline__ uint2 lds64(const uint8_t* p) {
  return *reinterpret_cast<const uint2*>(p);
}

// V B-fragments for 16 keys starting at kb (rows kb+2tig, +1, +8, +9), head hk, dims 8g..8g+7.
__device__ __forceinline__ void
load_v_frags(const uint8_t* V, int kb, int hk, int g, int tig, uint32_t* b0, uint32_t* b1) {
  const int ch = hk * 4 + (g >> 1), off = (g & 1) * 8;
  const int k0 = kb + 2 * tig;
  const uint2 v0 = lds64(V + k0 * ROWB + ((ch ^ (k0 & 7)) << 4) + off);
  const uint2 v1 = lds64(V + (k0 + 1) * ROWB + ((ch ^ ((k0 + 1) & 7)) << 4) + off);
  const uint2 v2 = lds64(V + (k0 + 8) * ROWB + ((ch ^ ((k0 + 8) & 7)) << 4) + off);
  const uint2 v3 = lds64(V + (k0 + 9) * ROWB + ((ch ^ ((k0 + 9) & 7)) << 4) + off);
  uint32_t x;
  x = prmt(v0.x, v1.x, 0x5140);
  b0[0] = cvt2(x);
  b0[1] = cvt2h(x);
  x = prmt(v0.x, v1.x, 0x7362);
  b0[2] = cvt2(x);
  b0[3] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x5140);
  b0[4] = cvt2(x);
  b0[5] = cvt2h(x);
  x = prmt(v0.y, v1.y, 0x7362);
  b0[6] = cvt2(x);
  b0[7] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x5140);
  b1[0] = cvt2(x);
  b1[1] = cvt2h(x);
  x = prmt(v2.x, v3.x, 0x7362);
  b1[2] = cvt2(x);
  b1[3] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x5140);
  b1[4] = cvt2(x);
  b1[5] = cvt2h(x);
  x = prmt(v2.y, v3.y, 0x7362);
  b1[6] = cvt2(x);
  b1[7] = cvt2h(x);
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
#define DBG(k)                                \
  if (OKC_DBGON && p.dbg && threadIdx.x == 0) \
    p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + (k)] = gtime();

__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
// four 8x8 b16 matrices from registers to shared memory (each lane gives one row address: lanes 8m..8m+7 the
// rows of matrix m; thread t holds row t/4, bytes 4(t%4)..4(t%4)+3 of each matrix)
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile(
      "stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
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
__device__ __forceinline__ void reg_fence(float& r) {
  asm volatile("" : "+f"(r)::"memory");
}
// K-major, 128-byte swizzled shared-memory matrix descriptor (8-row groups 1024 bytes apart)
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
// D[64x64] (+)= A[64x32] (e4m3, registers) * B[64x32]^T (e4m3, shared memory descriptor)
__device__ __forceinline__ void
wgmma_m64n64k32_e4m3(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
      "{%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31])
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
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31])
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
      : "=f"(d[0]),
        "=f"(d[1]),
        "=f"(d[2]),
        "=f"(d[3]),
        "=f"(d[4]),
        "=f"(d[5]),
        "=f"(d[6]),
        "=f"(d[7]),
        "=f"(d[8]),
        "=f"(d[9]),
        "=f"(d[10]),
        "=f"(d[11]),
        "=f"(d[12]),
        "=f"(d[13]),
        "=f"(d[14]),
        "=f"(d[15]),
        "=f"(d[16]),
        "=f"(d[17]),
        "=f"(d[18]),
        "=f"(d[19]),
        "=f"(d[20]),
        "=f"(d[21]),
        "=f"(d[22]),
        "=f"(d[23]),
        "=f"(d[24]),
        "=f"(d[25]),
        "=f"(d[26]),
        "=f"(d[27]),
        "=f"(d[28]),
        "=f"(d[29]),
        "=f"(d[30]),
        "=f"(d[31])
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
      : "+f"(d[0]),
        "+f"(d[1]),
        "+f"(d[2]),
        "+f"(d[3]),
        "+f"(d[4]),
        "+f"(d[5]),
        "+f"(d[6]),
        "+f"(d[7]),
        "+f"(d[8]),
        "+f"(d[9]),
        "+f"(d[10]),
        "+f"(d[11]),
        "+f"(d[12]),
        "+f"(d[13]),
        "+f"(d[14]),
        "+f"(d[15]),
        "+f"(d[16]),
        "+f"(d[17]),
        "+f"(d[18]),
        "+f"(d[19]),
        "+f"(d[20]),
        "+f"(d[21]),
        "+f"(d[22]),
        "+f"(d[23]),
        "+f"(d[24]),
        "+f"(d[25]),
        "+f"(d[26]),
        "+f"(d[27]),
        "+f"(d[28]),
        "+f"(d[29]),
        "+f"(d[30]),
        "+f"(d[31]),
        "+f"(e[0]),
        "+f"(e[1]),
        "+f"(e[2]),
        "+f"(e[3])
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
  a.x = (unsigned short)(h01 & 0xffffu);
  a.y = (unsigned short)(h01 >> 16);
  b.x = (unsigned short)(h23 & 0xffffu);
  b.y = (unsigned short)(h23 >> 16);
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
__device__ __forceinline__ void cl_done(const Params& p) {}
// float4 at byte offset `off` of peer `rank`'s partial buffer (`local` = this CTA's copy)
__device__ __forceinline__ float4
cl_ld4(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
  uint32_t a = smem_u32(local + off_floats), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(r));
  return v;
}
__device__ __forceinline__ float
cl_ld1(const Params& p, const float* local, int rank, int off_floats, int region_floats) {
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
  uint64_t mbar[8];              // TMA mode: one per stage (64 bytes keeps the members after it 16-byte aligned)
  uint64_t pbar[4];              // producer mode: page-index slots landed (TMA)
  int pgc;                       // OKC_PGCONT: page-index fills issued in this CTA's earlier segments
  int dbgn;                      // debug builds: progress-mark count
  int vidx;                      // flat weighted partition: this CTA's slot (2 * SM + arrival rank), -1 = uniform
  alignas(128) int pidx[4][80];  // producer mode: page indices of upcoming tiles (16-byte aligned window)
  uint64_t full[8];              // producer mode: stage landed (32 producer lanes arrive as their copies complete)
  uint64_t empty[8];             // producer mode: stage consumed (one arrival per consumer warp)
  uint64_t vtf[2];               // OKC_PTR: V^T slot written by the producers (one arrival per producer thread)
  uint64_t vte[2];               // OKC_PTR: V^T slot read by both heads' PV wgmmas (one arrival per consumer warp)
  uint64_t qdone;                // OKC_PTR: consumers have read the q staging (S.kvq) and staged S.kn / S.vn
  int claim[2];                  // Cfg::F2: next unclaimed tile per KV head
  int nxt[4][2];                 // Cfg::F2: each warpgroup's next claimed tile (double buffered)
  int idx[2 * Cfg<L, F>::STAGES * TILE];
  // raw q rows of the block (bf16, prologue only) | L==8: the current tile's K and V in f16 (2 x 2 x 64 x 64)
  // L == 8: q staging (producer mode) before the loop, then the per-tile f16 V copy -- or, FP8 PV, per tile
  // (double buffer) and KV head, V^T as 72 rows (64 dims + 8 rows of ones for the row sums) x 64 keys (permuted to
  // the P register order), K-major with 64B swizzle: 4 x 4608 bytes
  alignas(1024) uint8_t
      kvq[(L == 1) ? L * 16 * 64 * 2
                   : (OKC_PVW ? 32768 : (PV8ON ? ((Cfg<L, F>::S2 || Cfg<L, F>::F2) ? 36864 : 18432) : 16384))];
  // L == 8 with FP8 PV and OKC_QSS: the block's e4m3 queries per KV head (64 rows x 64 dims, K-major, 64B swizzle)
  alignas(1024) uint8_t q8s[(L == 8 && PV8ON && OKC_QSS && (!F || OKC_PV8FLAT)) ? 8192 : 16];
  __device__ __forceinline__ __nv_bfloat16* qst() {
    return reinterpret_cast<__nv_bfloat16*>(kvq);
  }
  __nv_bfloat16 kvst[L * 4 * 64];  // raw k (2 heads) then v (2 heads) rows per token
  __nv_bfloat16 gst[L * 4 * 64];   // cluster mode: gate rows of this CTA's output slice (<= L*16/4 rows)
  uint8_t kn[L * ROWB];            // new keys of the block, [j][2 heads x 64] e4m3
  uint8_t vn[L * ROWB];
  float cs[L * 32];
  float sn[L * 32];
  float scl[4];       // k_scale, v_scale
  long long cloc[L];  // cache rows of the block's tokens
  int flag;
  int sense;  // OKC_SENSE2: the cooperative barrier's flag, read early (prologue) with the constants
  int cum[F ? MAXB + 1 : 1];
  int seg[F ? MAXSEG : 1][3];
  int nseg;
  int fcs, fce;  // OKC_FPART: this CTA's key range (warp 0 -> everyone)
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
__device__ __noinline__ bool cluster_multi(
    const Params& p,
    SM& S,
    const int CS,
    const int rank,
    const int RPC,
    const int row0,
    const int bp,
    float* RB,
    float* RL) {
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
  for (int e = tid; e < RPC; e += NT)
    red_f32(p.ws_l + (bp * p.nc + copy) * L * 16 + row0 + e, RL[e]);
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
        if (c < p.nc)
          v[c] = __ldcg(
              reinterpret_cast<const float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4));
      float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int c = 0; c < NCM; ++c) {
        if (c < p.nc) {
          a.x += v[c].x;
          a.y += v[c].y;
          a.z += v[c].z;
          a.w += v[c].w;
          *reinterpret_cast<float4*>(p.ws_acc + ((ix_t)(bp * p.nc + c) * L * 16 + row) * 64 + (e & 15) * 4) =
              make_float4(0.f, 0.f, 0.f, 0.f);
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
__device__ __forceinline__ void
cluster_finish(const Params& p, SM& S, const int b, const int pair, const int n_keys, const int chunk) {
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
  constexpr int REGION = L * 16 * 64 + 1024;  // emulation: per-CTA scratch floats (PB, then PL at +L*16*64)
  if (OKC_CLDBG) DBG(7);
  cl_sync(p, 1);
  DBG(4);
  long long dbgc0 = 0;
  if (OKC_CLDBG) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc0));
  const int row0 = rank * RPC;
  if constexpr (L == 1) {  // compact reduction (this code runs once per launch from a cold instruction cache, so it is
                           // kept short):
    // (row, slot) items -- 16 float4 slots of o and one for l -- times the CS peers; CS consecutive lanes load
    // one item from every peer and sum it with shuffles. Two items per thread per pass keep loads in flight.
    const int TOT0 = RPC * 17 * CS;
    const int lcs = 31 - __clz(CS);
#pragma unroll 1
    for (int rep2 = (OKC_CLDBG == 2 ? 0 : 1); rep2 < 2; ++rep2) {
      int TOT = TOT0;
      if (rep2 == 0) asm volatile("mov.u32 %0, 0;" : "=r"(TOT));  // dry pass: same code, no work
      if (OKC_CLDBG == 2 && rep2 == 1) asm volatile("mov.u64 %0, %%clock64;" : "=l"(dbgc0));
      for (int k0 = 0; k0 < (rep2 == 0 ? 2 * NT : TOT); k0 += 2 * NT) {  // warp-uniform trip count
        float4 v[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const int k = k0 + u * NT + tid;
          const int item = k >> lcs, q = k & (CS - 1);
          const int rl = item / 17, slot = item - rl * 17;
          v[u] = make_float4(0.f, 0.f, 0.f, 0.f);
          if (k < TOT) {
            if (slot < 16)
              v[u] = cl_ld4(p, PB, q, (row0 + rl) * 64 + slot * 4, REGION);
            else
              v[u].x = cl_ld1(p, PL, q, row0 + rl, REGION);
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
            if (slot < 16)
              *reinterpret_cast<float4*>(&RB[(rl * 16 + slot) * 4]) = v[u];
            else
              RL[rl] = v[u].x;
          }
        }
      }
    }
  } else {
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
        for (int u = 0; u < 4; ++u) {
          a.x += v[u].x;
          a.y += v[u].y;
          a.z += v[u].z;
          a.w += v[u].w;
          la += lv[u];
        }
      }
      *reinterpret_cast<float4*>(&RB[e * 4]) = a;
      if (lrow) RL[e >> 4] = la;
    }
    if (false)
      for (int e = tid; e < RPC * 16; e += NT) {
        const int off = (row0 + (e >> 4)) * 64 + (e & 15) * 4;
        const bool lrow = (e & 15) == 0;  // the row's first thread also sums the row's l (same DSMEM round)
        float4 v[CSMAX];
        float lv[CSMAX];
#pragma unroll
        for (int q = 0; q < CSMAX; ++q) {  // all peers' loads in flight at once
          if (q < CS) {
            v[q] = cl_ld4(p, PB, q, off, REGION);
            lv[q] = lrow ? cl_ld1(p, PL, q, row0 + (e >> 4), REGION) : 0.f;
          }
        }
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
        float la = 0.f;
#pragma unroll
        for (int q = 0; q < CSMAX; ++q)
          if (q < CS) {
            a.x += v[q].x;
            a.y += v[q].y;
            a.z += v[q].z;
            a.w += v[q].w;
            la += lv[q];
          }
        *reinterpret_cast<float4*>(&RB[e * 4]) = a;
        if (lrow) RL[e >> 4] = la;
      }
  }
  if (OKC_CLDBG) {
    long long c1;
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1));
    if (p.dbg && threadIdx.x == 0)
      p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 11] = c1 - dbgc0;
  }
  if (OKC_CLDBG) DBG(8);
  DBG(14);
  cl_sync(p, 2);  // peers are done reading this CTA's partial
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
    for (int eb = tid - (tid & 31); eb < RPC * 16; eb += NT) {  // warp-uniform trip count (shuffles below)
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
      if (p.dbg && threadIdx.x == 0)
        p.dbg[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * DBGSTRIDE + 15] = c3 - dbgc2;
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
    cp_async16(
        smem_u32(&S.gst[rl * 64 + ch * 8]),
        p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + ch * 8,
        16);
  }
}

// One (request b, KV pair) segment [start, end) of the request's key positions.
// Sum the nc workspace copies of one (row, 8-dim part) of request-pair bp, token j, head hh, and zero them. Copies in
// groups of 4 (loads of a group in flight together): one compact loop body, since this runs once per launch from a
// cold instruction cache (an 8-way unrolled version cost ~2x the instructions).
template <int L>
__device__ __forceinline__ void sum_copies(
    const Params& p,
    const int bp,
    const int j,
    const int hh,
    const int part,
    const bool act,
    float (&y)[8],
    float& lsum) {
  if (OKC_SC1 && p.nc == 1) {  // one copy (the common case): no copy loop, no per-copy branches (scout's census)
    if (act) {
      float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
      const float4 xa = __ldcg(reinterpret_cast<const float4*>(acc));
      const float4 xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
      const float lc = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
      y[0] += xa.x;
      y[1] += xa.y;
      y[2] += xa.z;
      y[3] += xa.w;
      y[4] += xb.x;
      y[5] += xb.y;
      y[6] += xb.z;
      y[7] += xb.w;
      lsum += lc;
      *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
      *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
      if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
    }
    return;
  }
  if (OKC_SC8 && p.nc == 8) {  // eight copies (the one-request q_len 8 plan): every copy's loads in one round trip
    if (act) {                 // (the rolled 4-copy loop below took two dependent L2 round trips)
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
        y[0] += xa[c].x;
        y[1] += xa[c].y;
        y[2] += xa[c].z;
        y[3] += xa[c].w;
        y[4] += xb[c].x;
        y[5] += xb[c].y;
        y[6] += xb[c].z;
        y[7] += xb[c].w;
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
        y[0] += xa[u].x;
        y[1] += xa[u].y;
        y[2] += xa[u].z;
        y[3] += xa[u].w;
        y[4] += xb[u].x;
        y[5] += xb[u].y;
        y[6] += xb[u].z;
        y[7] += xb[u].w;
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
__device__ __forceinline__ void
fin_nc1(const Params& p, const int b, const int pair, const int bp, const float vscale, const int dry) {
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
      graw[u] = *reinterpret_cast<const uint4*>(
          p.qkv + (ix_t)(b * L + j) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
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
      float y[8] = {
          pr8(xa[u].x * inv),
          pr8(xa[u].y * inv),
          pr8(xa[u].z * inv),
          pr8(xa[u].w * inv),
          pr8(xb[u].x * inv),
          pr8(xb[u].y * inv),
          pr8(xb[u].z * inv),
          pr8(xb[u].w * inv)};
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e)
        ss += y[e] * y[e];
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
      if (!dry)
        *reinterpret_cast<uint4*>(p.out + (ix_t)(b * L + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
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
      *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) =
          *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
      if constexpr (!PTR)
        *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) =
            *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
    }
    if (L == 8) fence_proxy_async();
  }
  return lo < hi;
}

}  // namespace
